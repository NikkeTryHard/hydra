#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/arch/gh200/detail/gh200_event_gru_common.cuh"
#include "v72/arch/gh200/detail/gh200_ptx.cuh"
#include "v72/common/event_gru_detail.cuh"

namespace hydra3::v72::gh200 {
namespace {

namespace ptx = hydra3::v72::gh200::detail;
using namespace hydra3::v72::detail;
using namespace hydra3::v72::gh200::event_gru_detail;

constexpr int kConvFwdWarps = 8;
constexpr int kConvFwdThreads = kConvFwdWarps * 32;  // 256 (1 warp = 1 game, 4 ch/lane)

// Stage 1 (Fwd): Length-bucketed warp-vectorized (float4/uint2) SMEM-resident factored embeddings
// (33 KiB) + 2-layer causal DWConv1d(k=5, MUFU.TANH SiLU) -> BF16 c2_act [T, B, D].
// Also converts W_x_bf16 via float4->uint2 and zeroes only the 34 face-mean slots of out_tokens_2d
// (saving 46.2 MB/call vs zeroing all 78 slots; rec_fwd writes/zeroes the remaining 44 slots once).
__global__ void __launch_bounds__(kConvFwdThreads, 2) v72_event_conv_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws,
    Bf16* __restrict__ wx_bf16,
    const std::int32_t* __restrict__ len_perm
) {
    alignas(16) __shared__ float s_emb[kEventEmbTotalRows][kDim];  // 33,792 B (0 bank conf)
    alignas(16) __shared__ float s_dw[12][kDim];  // 6,144 B (dw1_w[0..4],b, dw2_w[0..4],b)
    alignas(16) __shared__ U32 s_ev_pack[kConvFwdWarps][kMaxLen];  // 3,072 B -> 42.0 KiB total

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d4 = lane * 4;

    // Coalesced float4 -> uint2 staging of W_x[128, 384] BF16 for cuBLAS GemmEx.
    constexpr int kWx4 = (kDim * k3) / 4;
    const int stride_w4 = static_cast<int>(gridDim.x) * kConvFwdThreads;
    for (int idx4 = static_cast<int>(blockIdx.x) * kConvFwdThreads + tid; idx4 < kWx4;
         idx4 += stride_w4) {
        const float4 x4 = __ldg(reinterpret_cast<const float4*>(w.gru_wx) + idx4);
        reinterpret_cast<uint2*>(wx_bf16)[idx4] =
            make_uint2(pack_bf16x2_gh200(x4.x, x4.y), pack_bf16x2_gh200(x4.z, x4.w));
    }

    // Load 100% of emb_table[66, 128] and dw1/dw2 weights into SMEM once per CTA.
    for (int i = tid; i < kEventEmbTotalRows * 32; i += kConvFwdThreads) {
        const int row = i >> 5;
        const int c4 = (i & 31) * 4;
        *reinterpret_cast<float4*>(&s_emb[row][c4]) =
            __ldg(reinterpret_cast<const float4*>(w.emb_table + static_cast<Sz>(row) * kDim + c4));
    }
    if (tid < 5 * 32) {
        const int row = tid >> 5;
        const int c4 = (tid & 31) * 4;
        *reinterpret_cast<float4*>(&s_dw[row][c4]) =
            __ldg(reinterpret_cast<const float4*>(w.dw1_w + row * kDim + c4));
        *reinterpret_cast<float4*>(&s_dw[6 + row][c4]) =
            __ldg(reinterpret_cast<const float4*>(w.dw2_w + row * kDim + c4));
    }
    if (tid < 32) {
        *reinterpret_cast<float4*>(&s_dw[5][tid * 4]) =
            __ldg(reinterpret_cast<const float4*>(w.dw1_b + tid * 4));
        *reinterpret_cast<float4*>(&s_dw[11][tid * 4]) =
            __ldg(reinterpret_cast<const float4*>(w.dw2_b + tid * 4));
    }
    __syncthreads();

    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz b_stride = static_cast<Sz>(cfg.batch) * kDim;
    Bf16* c2_bf16 = reinterpret_cast<Bf16*>(ws.c2_act);
    const bool save_cache = (v.cache_x0 != nullptr);
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);
    const uint2 zu2 = make_uint2(0U, 0U);

    const int slot_stride = static_cast<int>(gridDim.x) * kConvFwdWarps;
    for (int slot = static_cast<int>(blockIdx.x) * kConvFwdWarps + warp; slot < cfg.batch;
         slot += slot_stride) {
        const int b = (len_perm != nullptr) ? __ldg(len_perm + slot) : slot;
        const int len_raw = (v.event_lens != nullptr) ? __ldg(v.event_lens + b) : cfg.max_len;
        const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
        const Sz ev_base = static_cast<Sz>(b) * ev_stride;
        const Sz bd = static_cast<Sz>(b) * kDim + d4;

        // Zero only the 34 face-mean slots (accumulated via red.global.v4.f32.add in rec_fwd).
        float* out_b = v.out_tokens_2d + static_cast<Sz>(b) * kToks * 2U * kDim + d4;
#pragma unroll 4
        for (int tok = 0; tok < 34; ++tok) {
            ptx::st_global_v4_u32(out_b + tok * 2 * kDim, zu4);
        }

        for (int t = lane; t < len; t += 32) {
            s_ev_pack[warp][t] =
                pack_conv_ev_gh200(__ldg(v.events_u32 + ev_base + static_cast<Sz>(t)));
        }
        __syncwarp();

        float4 r1_0 = z4;
        float4 r1_1 = z4;
        float4 r1_2 = z4;
        float4 r1_3 = z4;
        float4 r2_0 = z4;
        float4 r2_1 = z4;
        float4 r2_2 = z4;
        float4 r2_3 = z4;

        for (int t = 0; t < len; ++t) {
            const U32 pk = s_ev_pack[warp][t];
            float4 x0 = z4;
            if (pk != 0U) {
                const int r_seat = kOffSeat + static_cast<int>((pk >> 1U) & 3U);
                const int r_kind = kOffKind + static_cast<int>((pk >> 3U) & 15U);
                const int r_tile = kOffTile + static_cast<int>((pk >> 7U) & 63U);
                const int r_turn = kOffTurn + static_cast<int>((pk >> 13U) & 7U);
                const int r_pr = kOffPostRii + static_cast<int>((pk >> 16U) & 1U);
                const int r_cg = kOffChiGeom + static_cast<int>((pk >> 17U) & 3U);
                const float4 e0 = *reinterpret_cast<const float4*>(&s_emb[r_seat][d4]);
                const float4 e1 = *reinterpret_cast<const float4*>(&s_emb[r_kind][d4]);
                const float4 e2 = *reinterpret_cast<const float4*>(&s_emb[r_tile][d4]);
                const float4 e3 = *reinterpret_cast<const float4*>(&s_emb[r_turn][d4]);
                const float4 e4 = *reinterpret_cast<const float4*>(&s_emb[r_pr][d4]);
                const float4 e5 = *reinterpret_cast<const float4*>(&s_emb[r_cg][d4]);
                x0 = make_float4(
                    e0.x + e1.x + e2.x + e3.x + e4.x + e5.x,
                    e0.y + e1.y + e2.y + e3.y + e4.y + e5.y,
                    e0.z + e1.z + e2.z + e3.z + e4.z + e5.z,
                    e0.w + e1.w + e2.w + e3.w + e4.w + e5.w
                );
            }

            const float4 w10 = *reinterpret_cast<const float4*>(&s_dw[0][d4]);
            const float4 w11 = *reinterpret_cast<const float4*>(&s_dw[1][d4]);
            const float4 w12 = *reinterpret_cast<const float4*>(&s_dw[2][d4]);
            const float4 w13 = *reinterpret_cast<const float4*>(&s_dw[3][d4]);
            const float4 w14 = *reinterpret_cast<const float4*>(&s_dw[4][d4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&s_dw[5][d4]);
            const float4 p1 = make_float4(
                fmaf(
                    w14.x,
                    x0.x,
                    fmaf(
                        w13.x,
                        r1_3.x,
                        fmaf(w12.x, r1_2.x, fmaf(w11.x, r1_1.x, fmaf(w10.x, r1_0.x, b1.x)))
                    )
                ),
                fmaf(
                    w14.y,
                    x0.y,
                    fmaf(
                        w13.y,
                        r1_3.y,
                        fmaf(w12.y, r1_2.y, fmaf(w11.y, r1_1.y, fmaf(w10.y, r1_0.y, b1.y)))
                    )
                ),
                fmaf(
                    w14.z,
                    x0.z,
                    fmaf(
                        w13.z,
                        r1_3.z,
                        fmaf(w12.z, r1_2.z, fmaf(w11.z, r1_1.z, fmaf(w10.z, r1_0.z, b1.z)))
                    )
                ),
                fmaf(
                    w14.w,
                    x0.w,
                    fmaf(
                        w13.w,
                        r1_3.w,
                        fmaf(w12.w, r1_2.w, fmaf(w11.w, r1_1.w, fmaf(w10.w, r1_0.w, b1.w)))
                    )
                )
            );
            r1_0 = r1_1;
            r1_1 = r1_2;
            r1_2 = r1_3;
            r1_3 = x0;

            const float4 c1 = make_float4(
                fast_silu_gh200(p1.x),
                fast_silu_gh200(p1.y),
                fast_silu_gh200(p1.z),
                fast_silu_gh200(p1.w)
            );

            const float4 w20 = *reinterpret_cast<const float4*>(&s_dw[6][d4]);
            const float4 w21 = *reinterpret_cast<const float4*>(&s_dw[7][d4]);
            const float4 w22 = *reinterpret_cast<const float4*>(&s_dw[8][d4]);
            const float4 w23 = *reinterpret_cast<const float4*>(&s_dw[9][d4]);
            const float4 w24 = *reinterpret_cast<const float4*>(&s_dw[10][d4]);
            const float4 b2 = *reinterpret_cast<const float4*>(&s_dw[11][d4]);
            const float4 p2 = make_float4(
                fmaf(
                    w24.x,
                    c1.x,
                    fmaf(
                        w23.x,
                        r2_3.x,
                        fmaf(w22.x, r2_2.x, fmaf(w21.x, r2_1.x, fmaf(w20.x, r2_0.x, b2.x)))
                    )
                ),
                fmaf(
                    w24.y,
                    c1.y,
                    fmaf(
                        w23.y,
                        r2_3.y,
                        fmaf(w22.y, r2_2.y, fmaf(w21.y, r2_1.y, fmaf(w20.y, r2_0.y, b2.y)))
                    )
                ),
                fmaf(
                    w24.z,
                    c1.z,
                    fmaf(
                        w23.z,
                        r2_3.z,
                        fmaf(w22.z, r2_2.z, fmaf(w21.z, r2_1.z, fmaf(w20.z, r2_0.z, b2.z)))
                    )
                ),
                fmaf(
                    w24.w,
                    c1.w,
                    fmaf(
                        w23.w,
                        r2_3.w,
                        fmaf(w22.w, r2_2.w, fmaf(w21.w, r2_1.w, fmaf(w20.w, r2_0.w, b2.w)))
                    )
                )
            );
            r2_0 = r2_1;
            r2_1 = r2_2;
            r2_2 = r2_3;
            r2_3 = c1;

            const Sz dst = static_cast<Sz>(t) * b_stride + bd;
            *reinterpret_cast<uint2*>(c2_bf16 + dst) = make_uint2(
                pack_bf16x2_gh200(fast_silu_gh200(p2.x), fast_silu_gh200(p2.y)),
                pack_bf16x2_gh200(fast_silu_gh200(p2.z), fast_silu_gh200(p2.w))
            );
            if (save_cache) {
                st_global_f4_gh200(v.cache_x0 + dst, x0);
                st_global_f4_gh200(v.cache_c1 + dst, p1);
                st_global_f4_gh200(v.cache_c2 + dst, p2);
            }
        }
        for (int t = len; t < cfg.max_len; ++t) {
            const Sz dst = static_cast<Sz>(t) * b_stride + bd;
            *reinterpret_cast<uint2*>(c2_bf16 + dst) = zu2;
        }
    }
}

static_assert(kMaxLen <= 127, "cnt and last store counts/indices in int8_t");

// Single-CTA (< 4 us) CUDA-Graph-safe descending counting sort for B <= 8192 (0 global atomics!).
__global__ void __launch_bounds__(256, 1) v72_event_len_sort_single_cta_gh200_kernel(
    const std::int32_t* __restrict__ event_lens,
    std::int32_t* __restrict__ len_perm,
    int batch,
    int max_len
) {
    __shared__ std::int32_t s_hist[128];
    __shared__ std::int32_t s_off[128];
    __shared__ std::int32_t s_wtot[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int hi = (max_len < 127) ? max_len : 127;
    if (tid < 128) {
        s_hist[tid] = 0;
    }
    __syncthreads();

    for (int b = tid; b < batch; b += 256) {
        const int lr = __ldg(event_lens + b);
        const int l = (lr < 0) ? 0 : ((lr > hi) ? hi : lr);
        atomicAdd(&s_hist[l], 1);
    }
    __syncthreads();

    std::int32_t exc = 0;
    if (tid < 128) {
        const int val = s_hist[127 - tid];
        int inc = val;
        const int lane = tid & 31;
#pragma unroll
        for (unsigned int d = 1U; d < 32U; d <<= 1U) {
            const int up = __shfl_up_sync(0xFFFFFFFFU, inc, d);
            if (static_cast<unsigned int>(lane) >= d) {
                inc += up;
            }
        }
        exc = inc - val;
        if (lane == 31) {
            s_wtot[tid >> 5] = inc;
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int w = tid >> 5;
        int w_off = 0;
        if (w > 0) {
            w_off += s_wtot[0];
        }
        if (w > 1) {
            w_off += s_wtot[1];
        }
        if (w > 2) {
            w_off += s_wtot[2];
        }
        s_off[127 - tid] = exc + w_off;
    }
    __syncthreads();

    for (int b = tid; b < batch; b += 256) {
        const int lr = __ldg(event_lens + b);
        const int l = (lr < 0) ? 0 : ((lr > hi) ? hi : lr);
        const int slot = atomicAdd(&s_off[l], 1);
        len_perm[slot] = b;
    }
}

// Multi-CTA fallback counting sort for B > 8192 using preallocated ws.len_hist[128].
__global__ void __launch_bounds__(256, 4) v72_event_len_hist_gh200_kernel(
    const std::int32_t* __restrict__ event_lens,
    std::int32_t* __restrict__ len_hist,
    int batch,
    int max_len
) {
    __shared__ std::int32_t s_hist[128];
    const int tid = static_cast<int>(threadIdx.x);
    const int hi = (max_len < 127) ? max_len : 127;
    if (tid < 128) {
        s_hist[tid] = 0;
    }
    __syncthreads();
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int b = static_cast<int>(blockIdx.x) * 256 + tid; b < batch; b += stride) {
        const int lr = __ldg(event_lens + b);
        const int l = (lr < 0) ? 0 : ((lr > hi) ? hi : lr);
        atomicAdd(&s_hist[l], 1);
    }
    __syncthreads();
    if (tid < 128 && s_hist[tid] != 0) {
        atomicAdd(&len_hist[tid], s_hist[tid]);
    }
}

__global__ void __launch_bounds__(128, 1) v72_event_len_scan_gh200_kernel(
    std::int32_t* __restrict__ len_hist
) {
    __shared__ std::int32_t s_wtot[4];
    const int tid = static_cast<int>(threadIdx.x);
    const int val = len_hist[127 - tid];
    int inc = val;
    const int lane = tid & 31;
#pragma unroll
    for (unsigned int d = 1U; d < 32U; d <<= 1U) {
        const int up = __shfl_up_sync(0xFFFFFFFFU, inc, d);
        if (static_cast<unsigned int>(lane) >= d) {
            inc += up;
        }
    }
    const int exc = inc - val;
    if (lane == 31) {
        s_wtot[tid >> 5] = inc;
    }
    __syncthreads();
    const int w = tid >> 5;
    int w_off = 0;
    if (w > 0) {
        w_off += s_wtot[0];
    }
    if (w > 1) {
        w_off += s_wtot[1];
    }
    if (w > 2) {
        w_off += s_wtot[2];
    }
    len_hist[127 - tid] = exc + w_off;
}

__global__ void __launch_bounds__(256, 4) v72_event_len_scatter_gh200_kernel(
    const std::int32_t* __restrict__ event_lens,
    std::int32_t* __restrict__ len_off,
    std::int32_t* __restrict__ len_perm,
    int batch,
    int max_len
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int hi = (max_len < 127) ? max_len : 127;
    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int b = static_cast<int>(blockIdx.x) * 256 + tid; b < batch; b += stride) {
        const int lr = __ldg(event_lens + b);
        const int l = (lr < 0) ? 0 : ((lr > hi) ? hi : lr);
        const int slot = atomicAdd(&len_off[l], 1);
        len_perm[slot] = b;
    }
}

struct alignas(16) FwdDynSmem {
    union {
        alignas(16) float stage[16][k3 + 4];  // 24,832 B (16-row coalesced W_h staging)

        struct {
            alignas(16) float uh[kRecGames][k3 + 4];  // 24,832 B (388%32==4 -> 0 bank conf)
            alignas(16) float seat_sum[kRecGames][4][kDim];  // 32,768 B
        } run;
    } u;  // 57,600 B

    alignas(16) U32 h_bf2[kRecGames][68];  // 4,352 B (68%32==4 -> 0 bank conf)
    alignas(16) float inv_cnt[kRecGames][40];  // 2,560 B
    alignas(16) std::uint16_t ev_dec[kRecGames][kMaxLen];  // 3,072 B
    alignas(16) std::int8_t cnt[kRecGames][40];  // 640 B
    alignas(16) std::int8_t last[kRecGames][40];  // 640 B
    alignas(16) float br[kDim];  // 512 B
    alignas(16) float bz[kDim];  // 512 B
    alignas(16) float bn[kDim];  // 512 B
    alignas(16) float bhn[kDim];  // 512 B
    int len[kRecGames];  // 64 B
    int max_t;  // 4 B
};

constexpr std::size_t kFwdDynSmemBytes = sizeof(FwdDynSmem);
static_assert(
    kFwdDynSmemBytes <= 73728U,
    "FwdDynSmem fits in <72 KiB (leaves 156 KiB L1 on GH200)"
);

__device__ __forceinline__ void fwd_zero_unwritten_out_gh200(bool ok, float* out_b) noexcept {
    if (!ok) {
        return;
    }
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);
    for (int tok = 0; tok < 34; ++tok) {
        ptx::st_global_v4_u32(out_b + tok * 2 * kDim + kDim, zu4);
    }
    for (int tok = 34; tok < kToks; ++tok) {
        ptx::st_global_v4_u32(out_b + tok * 2 * kDim, zu4);
        ptx::st_global_v4_u32(out_b + tok * 2 * kDim + kDim, zu4);
    }
}

struct FwdStepCtx {
    int t;
    int lane;
    int d4;
    Sz b_sz;
    bool save_cache;
    float4 br4;
    float4 bz4;
    float4 bn4;
    float4 bhn4;
    float* cache_h;
    float* cache_gates;
};

__device__ __forceinline__ void fwd_step_game_gh200(
    FwdDynSmem& sm,
    const FwdStepCtx& ctx,
    int g_idx,
    bool active,
    int b_me,
    float* out_b,
    uint2 xr_u,
    uint2 xz_u,
    uint2 xn_u,
    std::uint16_t ev_dec,
    int last38,
    float4& hv,
    float4& tok38_sum
) noexcept {
    if (!active) {
        *reinterpret_cast<uint2*>(&sm.h_bf2[g_idx][ctx.lane * 2]) = make_uint2(0U, 0U);
        return;
    }
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const float2 xr0 = unpack_bf16x2_gh200(xr_u.x);
    const float2 xr1 = unpack_bf16x2_gh200(xr_u.y);
    const float2 xz0 = unpack_bf16x2_gh200(xz_u.x);
    const float2 xz1 = unpack_bf16x2_gh200(xz_u.y);
    const float2 xn0 = unpack_bf16x2_gh200(xn_u.x);
    const float2 xn1 = unpack_bf16x2_gh200(xn_u.y);
    const float4 ur =
        (ctx.t > 0) ? *reinterpret_cast<const float4*>(&sm.u.run.uh[g_idx][ctx.d4]) : z4;
    const float4 uz =
        (ctx.t > 0) ? *reinterpret_cast<const float4*>(&sm.u.run.uh[g_idx][kDim + ctx.d4]) : z4;
    const float4 un =
        (ctx.t > 0) ? *reinterpret_cast<const float4*>(&sm.u.run.uh[g_idx][2 * kDim + ctx.d4]) : z4;

    const float4 rv = make_float4(
        fast_sigmoid_gh200(ctx.br4.x + xr0.x + ur.x),
        fast_sigmoid_gh200(ctx.br4.y + xr0.y + ur.y),
        fast_sigmoid_gh200(ctx.br4.z + xr1.x + ur.z),
        fast_sigmoid_gh200(ctx.br4.w + xr1.y + ur.w)
    );
    const float4 zv = make_float4(
        fast_sigmoid_gh200(ctx.bz4.x + xz0.x + uz.x),
        fast_sigmoid_gh200(ctx.bz4.y + xz0.y + uz.y),
        fast_sigmoid_gh200(ctx.bz4.z + xz1.x + uz.z),
        fast_sigmoid_gh200(ctx.bz4.w + xz1.y + uz.w)
    );
    const float4 nv = make_float4(
        fast_tanh_gh200(fmaf(rv.x, ctx.bhn4.x + un.x, ctx.bn4.x + xn0.x)),
        fast_tanh_gh200(fmaf(rv.y, ctx.bhn4.y + un.y, ctx.bn4.y + xn0.y)),
        fast_tanh_gh200(fmaf(rv.z, ctx.bhn4.z + un.z, ctx.bn4.z + xn1.x)),
        fast_tanh_gh200(fmaf(rv.w, ctx.bhn4.w + un.w, ctx.bn4.w + xn1.y))
    );
    hv = make_float4(
        fmaf(1.0F - zv.x, nv.x, zv.x * hv.x),
        fmaf(1.0F - zv.y, nv.y, zv.y * hv.y),
        fmaf(1.0F - zv.z, nv.z, zv.z * hv.z),
        fmaf(1.0F - zv.w, nv.w, zv.w * hv.w)
    );

    *reinterpret_cast<uint2*>(&sm.h_bf2[g_idx][ctx.lane * 2]) =
        make_uint2(pack_bf16x2_gh200(hv.x, hv.y), pack_bf16x2_gh200(hv.z, hv.w));

    if (ctx.save_cache) {
        const Sz tb = static_cast<Sz>(ctx.t) * ctx.b_sz + static_cast<Sz>(b_me);
        st_global_f4_gh200(ctx.cache_h + tb * kDim + ctx.d4, hv);
        float* cg_dst = ctx.cache_gates + tb * k3;
        st_global_f4_gh200(cg_dst + ctx.d4, rv);
        st_global_f4_gh200(cg_dst + kDim + ctx.d4, zv);
        st_global_f4_gh200(cg_dst + 2 * kDim + ctx.d4, nv);
    }
    if (ev_dec != 0U) {
        const int face = static_cast<int>(ev_dec >> 4U);
        if (face < 34) {
            const float inv_c = sm.inv_cnt[g_idx][face];
            ptx::red_global_add_v4_f32(
                out_b + face * 2 * kDim,
                hv.x * inv_c,
                hv.y * inv_c,
                hv.z * inv_c,
                hv.w * inv_c
            );
            if (ctx.t == static_cast<int>(sm.last[g_idx][face])) {
                st_global_f4_gh200(out_b + face * 2 * kDim + kDim, hv);
            }
        }
        if ((ev_dec & 2U) != 0U) {
            const int rs = static_cast<int>((ev_dec >> 2U) & 3U);
            const float4 cur =
                *reinterpret_cast<const float4*>(&sm.u.run.seat_sum[g_idx][rs][ctx.d4]);
            *reinterpret_cast<float4*>(&sm.u.run.seat_sum[g_idx][rs][ctx.d4]) =
                make_float4(cur.x + hv.x, cur.y + hv.y, cur.z + hv.z, cur.w + hv.w);
            if (ctx.t == static_cast<int>(sm.last[g_idx][34 + rs])) {
                st_global_f4_gh200(out_b + (34 + rs) * 2 * kDim + kDim, hv);
            }
        }
        tok38_sum = make_float4(
            tok38_sum.x + hv.x,
            tok38_sum.y + hv.y,
            tok38_sum.z + hv.z,
            tok38_sum.w + hv.w
        );
        if (ctx.t == last38) {
            st_global_f4_gh200(out_b + 38 * 2 * kDim + kDim, hv);
        }
    }
}

__device__ __forceinline__ void fwd_finalize_game_gh200(
    const FwdDynSmem& sm,
    int d4,
    int g_idx,
    bool ok,
    float* out_b,
    float4 tok38_sum
) noexcept {
    if (!ok) {
        return;
    }
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);
    for (int face = 0; face < 34; ++face) {
        if (sm.cnt[g_idx][face] == 0) {
            ptx::st_global_v4_u32(out_b + face * 2 * kDim + kDim, zu4);
        }
    }
#pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        if (sm.cnt[g_idx][34 + rs] > 0) {
            const float inv_c = sm.inv_cnt[g_idx][34 + rs];
            const float4 s4 = *reinterpret_cast<const float4*>(&sm.u.run.seat_sum[g_idx][rs][d4]);
            st_global_f4_gh200(
                out_b + (34 + rs) * 2 * kDim,
                make_float4(s4.x * inv_c, s4.y * inv_c, s4.z * inv_c, s4.w * inv_c)
            );
        } else {
            ptx::st_global_v4_u32(out_b + (34 + rs) * 2 * kDim, zu4);
            ptx::st_global_v4_u32(out_b + (34 + rs) * 2 * kDim + kDim, zu4);
        }
    }
    if (sm.cnt[g_idx][38] > 0) {
        const float inv_c38 = sm.inv_cnt[g_idx][38];
        st_global_f4_gh200(
            out_b + 38 * 2 * kDim,
            make_float4(
                tok38_sum.x * inv_c38,
                tok38_sum.y * inv_c38,
                tok38_sum.z * inv_c38,
                tok38_sum.w * inv_c38
            )
        );
    } else {
        ptx::st_global_v4_u32(out_b + 38 * 2 * kDim, zu4);
        ptx::st_global_v4_u32(out_b + 38 * 2 * kDim + kDim, zu4);
    }
}

// Persistent single-launch 16-game/CTA (8 warps = 2 adjacent length-sorted games/warp) BF16-MMA
// Event-GRU Forward: 128 CTAs at B=2048 = 0.97 single wave on 132 GH200 SMs! Keeps 100% of
// W_h[128, 384] pinned in 96 registers (0 dyn_wh SMEM reads!), reuses W_h across two N=8 m16n8k16
// passes (games 0..7 and 8..15), uses fire-and-forget red.global.v4.f32.add for face scatter
// (0 RMW load stalls!), single-MUFU tanh/sigmoid, bank-conflict-free float4 SMEM reads, and STACK:0.
__global__ void __launch_bounds__(kRecThreads, 1) v72_event_gru_rec_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws,
    const std::int32_t* __restrict__ len_perm
) {
    extern __shared__ uint4 dyn_smem_raw[];
    auto& sm = *reinterpret_cast<FwdDynSmem*>(dyn_smem_raw);

    const int b0 = static_cast<int>(blockIdx.x) * kRecGames;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;  // 0..31 (4 channels/lane)
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;  // 0..3
    const int g_a = warp * 2;  // 0, 2, ..., 14
    const int g_b = g_a + 1;  // 1, 3, ..., 15
    const int d4 = lane * 4;  // 0, 4, ..., 124

    const int slot_a = b0 + g_a;
    const int slot_b = b0 + g_b;
    const bool valid_a = (slot_a < cfg.batch);
    const bool valid_b = (slot_b < cfg.batch);
    const int b_me_a = valid_a ? ((len_perm != nullptr) ? __ldg(len_perm + slot_a) : slot_a) : 0;
    const int b_me_b = valid_b ? ((len_perm != nullptr) ? __ldg(len_perm + slot_b) : slot_b) : 0;

    if (tid < kDim) {
        sm.br[tid] = w.gru_bx[tid] + w.gru_bh[tid];
        sm.bz[tid] = w.gru_bx[kDim + tid] + w.gru_bh[kDim + tid];
        sm.bn[tid] = w.gru_bx[2 * kDim + tid];
        sm.bhn[tid] = w.gru_bh[2 * kDim + tid];
    }

    int my_len_a = 0;
    if (valid_a) {
        const int lr = (v.event_lens != nullptr) ? __ldg(v.event_lens + b_me_a) : cfg.max_len;
        my_len_a = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    int my_len_b = 0;
    if (valid_b) {
        const int lr = (v.event_lens != nullptr) ? __ldg(v.event_lens + b_me_b) : cfg.max_len;
        my_len_b = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    if (lane == 0) {
        sm.len[g_a] = my_len_a;
        sm.len[g_b] = my_len_b;
    }
    for (int tok = lane; tok < kToks; tok += 32) {
        sm.cnt[g_a][tok] = 0;
        sm.last[g_a][tok] = -1;
        sm.cnt[g_b][tok] = 0;
        sm.last[g_b][tok] = -1;
    }

    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    if (valid_a) {
        const Sz ev_base_a = static_cast<Sz>(b_me_a) * ev_stride;
        for (int t = lane; t < my_len_a; t += 32) {
            sm.ev_dec[g_a][t] =
                encode_rec_ev_gh200(__ldg(v.events_u32 + ev_base_a + static_cast<Sz>(t)));
        }
    }
    if (valid_b) {
        const Sz ev_base_b = static_cast<Sz>(b_me_b) * ev_stride;
        for (int t = lane; t < my_len_b; t += 32) {
            sm.ev_dec[g_b][t] =
                encode_rec_ev_gh200(__ldg(v.events_u32 + ev_base_b + static_cast<Sz>(t)));
        }
    }
    __syncwarp();

    // 2-lane SIMD prescan: lane 0 scans g_a and lane 1 scans g_b concurrently.
    if (lane < 2) {
        const int g_scan = (lane == 0) ? g_a : g_b;
        const bool ok_scan = (lane == 0) ? valid_a : valid_b;
        const int len_scan = (lane == 0) ? my_len_a : my_len_b;
        if (ok_scan) {
            for (int t = 0; t < len_scan; ++t) {
                const std::uint16_t dec = sm.ev_dec[g_scan][t];
                if (dec == 0U) {
                    continue;
                }
                const int face = static_cast<int>(dec >> 4U);
                if (face < 34) {
                    sm.cnt[g_scan][face] = static_cast<std::int8_t>(sm.cnt[g_scan][face] + 1);
                    sm.last[g_scan][face] = static_cast<std::int8_t>(t);
                }
                if ((dec & 2U) != 0U) {
                    const int rs = static_cast<int>((dec >> 2U) & 3U);
                    sm.cnt[g_scan][34 + rs] = static_cast<std::int8_t>(sm.cnt[g_scan][34 + rs] + 1);
                    sm.last[g_scan][34 + rs] = static_cast<std::int8_t>(t);
                }
                sm.cnt[g_scan][38] = static_cast<std::int8_t>(sm.cnt[g_scan][38] + 1);
                sm.last[g_scan][38] = static_cast<std::int8_t>(t);
            }
        }
    }
    __syncwarp();

    for (int tok = lane; tok < kToks; tok += 32) {
        const int ca = static_cast<int>(sm.cnt[g_a][tok]);
        const int cb = static_cast<int>(sm.cnt[g_b][tok]);
        sm.inv_cnt[g_a][tok] = (ca > 0) ? (1.0F / static_cast<float>(ca)) : 0.0F;
        sm.inv_cnt[g_b][tok] = (cb > 0) ? (1.0F / static_cast<float>(cb)) : 0.0F;
    }

    const Sz b_sz = static_cast<Sz>(cfg.batch);
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);
    const bool save_cache = (v.cache_h != nullptr);
    if (save_cache) {
        if (valid_a) {
            for (int t = my_len_a; t < cfg.max_len; ++t) {
                const Sz tb = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me_a);
                ptx::st_global_v4_u32(v.cache_h + tb * kDim + d4, zu4);
            }
        }
        if (valid_b) {
            for (int t = my_len_b; t < cfg.max_len; ++t) {
                const Sz tb = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me_b);
                ptx::st_global_v4_u32(v.cache_h + tb * kDim + d4, zu4);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int mt = 0;
#pragma unroll
        for (int i = 0; i < kRecGames; ++i) {
            if (sm.len[i] > mt) {
                mt = sm.len[i];
            }
        }
        sm.max_t = mt;
    }
    __syncthreads();

    float* out_b_a =
        valid_a ? (v.out_tokens_2d + static_cast<Sz>(b_me_a) * kToks * 2U * kDim + d4) : nullptr;
    float* out_b_b =
        valid_b ? (v.out_tokens_2d + static_cast<Sz>(b_me_b) * kToks * 2U * kDim + d4) : nullptr;

    const int max_t = sm.max_t;
    if (max_t <= 0) {
        fwd_zero_unwritten_out_gh200(valid_a, out_b_a);
        fwd_zero_unwritten_out_gh200(valid_b, out_b_b);
        return;
    }

    const Bf16* x_gates_bf16 = reinterpret_cast<const Bf16*>(ws.x_gates);
    if (valid_a && my_len_a > 0) {
        const Sz tb3_a = static_cast<Sz>(b_me_a) * k3;
        ptx::prefetch_global_l1(x_gates_bf16 + tb3_a + d4);
        ptx::prefetch_global_l1(x_gates_bf16 + tb3_a + kDim + d4);
        ptx::prefetch_global_l1(x_gates_bf16 + tb3_a + 2 * kDim + d4);
    }
    if (valid_b && my_len_b > 0) {
        const Sz tb3_b = static_cast<Sz>(b_me_b) * k3;
        ptx::prefetch_global_l1(x_gates_bf16 + tb3_b + d4);
        ptx::prefetch_global_l1(x_gates_bf16 + tb3_b + kDim + d4);
        ptx::prefetch_global_l1(x_gates_bf16 + tb3_b + 2 * kDim + d4);
    }

    // Coalesced float4 staging of 100% of W_h[128, 384] in 8x 16-row tiles -> 96 regs (0 SMEM!).
    U32 w_reg[3][8][4];
    const int n_warp = warp * 48;
    const int k_lo = tig * 2;
    const int k_hi = k_lo + 8;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const float4* src4 =
            reinterpret_cast<const float4*>(w.gru_wh + static_cast<Sz>(ks * 16) * k3);
#pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int idx4 = tid + it * kRecThreads;  // 0..1535 exact (16 rows x 96 float4)
            const int r = idx4 / 96;
            const int c4 = idx4 - r * 96;
            *reinterpret_cast<float4*>(&sm.u.stage[r][c4 * 4]) = __ldg(src4 + idx4);
        }
        __syncthreads();
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            const int col0 = n_warp + mt * 16 + gid;
            const int col1 = col0 + 8;
            w_reg[mt][ks][0] =
                pack_bf16x2_gh200(sm.u.stage[k_lo][col0], sm.u.stage[k_lo + 1][col0]);
            w_reg[mt][ks][1] =
                pack_bf16x2_gh200(sm.u.stage[k_lo][col1], sm.u.stage[k_lo + 1][col1]);
            w_reg[mt][ks][2] =
                pack_bf16x2_gh200(sm.u.stage[k_hi][col0], sm.u.stage[k_hi + 1][col0]);
            w_reg[mt][ks][3] =
                pack_bf16x2_gh200(sm.u.stage[k_hi][col1], sm.u.stage[k_hi + 1][col1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        *reinterpret_cast<float4*>(&sm.u.run.seat_sum[g_a][rs][d4]) = z4;
        *reinterpret_cast<float4*>(&sm.u.run.seat_sum[g_b][rs][d4]) = z4;
    }
    __syncthreads();

    const int last38_a = valid_a ? static_cast<int>(sm.last[g_a][38]) : -1;
    const int last38_b = valid_b ? static_cast<int>(sm.last[g_b][38]) : -1;

    float4 ha = z4;
    float4 hb = z4;
    float4 tok38_a = z4;
    float4 tok38_b = z4;

    for (int t = 0; t < max_t; ++t) {
        const bool active_a = valid_a && (t < my_len_a);
        const bool active_b = valid_b && (t < my_len_b);
        uint2 xr_a = make_uint2(0U, 0U);
        uint2 xz_a = make_uint2(0U, 0U);
        uint2 xn_a = make_uint2(0U, 0U);
        uint2 xr_b = make_uint2(0U, 0U);
        uint2 xz_b = make_uint2(0U, 0U);
        uint2 xn_b = make_uint2(0U, 0U);
        std::uint16_t ev_a = 0U;
        std::uint16_t ev_b = 0U;
        if (active_a) {
            const Sz tb3 = (static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me_a)) * k3;
            xr_a = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + d4));
            xz_a = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + kDim + d4));
            xn_a = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + 2 * kDim + d4));
            ev_a = sm.ev_dec[g_a][t];
        }
        if (active_b) {
            const Sz tb3 = (static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me_b)) * k3;
            xr_b = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + d4));
            xz_b = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + kDim + d4));
            xn_b = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + 2 * kDim + d4));
            ev_b = sm.ev_dec[g_b][t];
        }

        if (t > 0) {
            float c0a[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c1a[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c2a[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c0b[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c1b[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c2b[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k2 = ks * 8 + tig;
                const U32 ba_lo = sm.h_bf2[gid][k2];
                const U32 ba_hi = sm.h_bf2[gid][k2 + 4];
                const U32 bb_lo = sm.h_bf2[8 + gid][k2];
                const U32 bb_hi = sm.h_bf2[8 + gid][k2 + 4];
                mma_m16n8k16_bf16_gh200(
                    c0a[0],
                    c0a[1],
                    c0a[2],
                    c0a[3],
                    w_reg[0][ks][0],
                    w_reg[0][ks][1],
                    w_reg[0][ks][2],
                    w_reg[0][ks][3],
                    ba_lo,
                    ba_hi
                );
                mma_m16n8k16_bf16_gh200(
                    c0b[0],
                    c0b[1],
                    c0b[2],
                    c0b[3],
                    w_reg[0][ks][0],
                    w_reg[0][ks][1],
                    w_reg[0][ks][2],
                    w_reg[0][ks][3],
                    bb_lo,
                    bb_hi
                );
                mma_m16n8k16_bf16_gh200(
                    c1a[0],
                    c1a[1],
                    c1a[2],
                    c1a[3],
                    w_reg[1][ks][0],
                    w_reg[1][ks][1],
                    w_reg[1][ks][2],
                    w_reg[1][ks][3],
                    ba_lo,
                    ba_hi
                );
                mma_m16n8k16_bf16_gh200(
                    c1b[0],
                    c1b[1],
                    c1b[2],
                    c1b[3],
                    w_reg[1][ks][0],
                    w_reg[1][ks][1],
                    w_reg[1][ks][2],
                    w_reg[1][ks][3],
                    bb_lo,
                    bb_hi
                );
                mma_m16n8k16_bf16_gh200(
                    c2a[0],
                    c2a[1],
                    c2a[2],
                    c2a[3],
                    w_reg[2][ks][0],
                    w_reg[2][ks][1],
                    w_reg[2][ks][2],
                    w_reg[2][ks][3],
                    ba_lo,
                    ba_hi
                );
                mma_m16n8k16_bf16_gh200(
                    c2b[0],
                    c2b[1],
                    c2b[2],
                    c2b[3],
                    w_reg[2][ks][0],
                    w_reg[2][ks][1],
                    w_reg[2][ks][2],
                    w_reg[2][ks][3],
                    bb_lo,
                    bb_hi
                );
            }
            const int b_row_a = tig * 2;  // 0, 2, 4, 6 (games 0..7)
            const int b_row_b = 8 + b_row_a;  // 8, 10, 12, 14 (games 8..15)
            const int col0 = n_warp + gid;
            sm.u.run.uh[b_row_a][col0] = c0a[0];
            sm.u.run.uh[b_row_a + 1][col0] = c0a[1];
            sm.u.run.uh[b_row_a][col0 + 8] = c0a[2];
            sm.u.run.uh[b_row_a + 1][col0 + 8] = c0a[3];
            sm.u.run.uh[b_row_a][col0 + 16] = c1a[0];
            sm.u.run.uh[b_row_a + 1][col0 + 16] = c1a[1];
            sm.u.run.uh[b_row_a][col0 + 24] = c1a[2];
            sm.u.run.uh[b_row_a + 1][col0 + 24] = c1a[3];
            sm.u.run.uh[b_row_a][col0 + 32] = c2a[0];
            sm.u.run.uh[b_row_a + 1][col0 + 32] = c2a[1];
            sm.u.run.uh[b_row_a][col0 + 40] = c2a[2];
            sm.u.run.uh[b_row_a + 1][col0 + 40] = c2a[3];

            sm.u.run.uh[b_row_b][col0] = c0b[0];
            sm.u.run.uh[b_row_b + 1][col0] = c0b[1];
            sm.u.run.uh[b_row_b][col0 + 8] = c0b[2];
            sm.u.run.uh[b_row_b + 1][col0 + 8] = c0b[3];
            sm.u.run.uh[b_row_b][col0 + 16] = c1b[0];
            sm.u.run.uh[b_row_b + 1][col0 + 16] = c1b[1];
            sm.u.run.uh[b_row_b][col0 + 24] = c1b[2];
            sm.u.run.uh[b_row_b + 1][col0 + 24] = c1b[3];
            sm.u.run.uh[b_row_b][col0 + 32] = c2b[0];
            sm.u.run.uh[b_row_b + 1][col0 + 32] = c2b[1];
            sm.u.run.uh[b_row_b][col0 + 40] = c2b[2];
            sm.u.run.uh[b_row_b + 1][col0 + 40] = c2b[3];
            __syncthreads();
        }

        const FwdStepCtx sctx{
            t,
            lane,
            d4,
            b_sz,
            save_cache,
            *reinterpret_cast<const float4*>(&sm.br[d4]),
            *reinterpret_cast<const float4*>(&sm.bz[d4]),
            *reinterpret_cast<const float4*>(&sm.bn[d4]),
            *reinterpret_cast<const float4*>(&sm.bhn[d4]),
            v.cache_h,
            v.cache_gates
        };
        fwd_step_game_gh200(
            sm,
            sctx,
            g_a,
            active_a,
            b_me_a,
            out_b_a,
            xr_a,
            xz_a,
            xn_a,
            ev_a,
            last38_a,
            ha,
            tok38_a
        );
        fwd_step_game_gh200(
            sm,
            sctx,
            g_b,
            active_b,
            b_me_b,
            out_b_b,
            xr_b,
            xz_b,
            xn_b,
            ev_b,
            last38_b,
            hb,
            tok38_b
        );

        if (t + 1 < max_t) {
            __syncthreads();
        }
    }

    fwd_finalize_game_gh200(sm, d4, g_a, valid_a, out_b_a, tok38_a);
    fwd_finalize_game_gh200(sm, d4, g_b, valid_b, out_b_b, tok38_b);
}

void ensure_event_gru_rec_fwd_smem_gh200(cudaStream_t stream) {
    static std::atomic<std::uint64_t> done_mask{0ULL};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        return;
    }
    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(dev);
    if ((done_mask.load(std::memory_order_relaxed) & bit) != 0ULL) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    const cudaError_t e_dyn = cudaFuncSetAttribute(
        v72_event_gru_rec_fwd_gh200_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kFwdDynSmemBytes)
    );
    check_cuda(e_dyn, "v72_event_gru_rec_fwd_gh200_smem");
    if (e_dyn == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
    }
}

}  // namespace

namespace event_gru_detail {

const std::int32_t* maybe_sort_event_lens_gh200(
    const EventGruConfig& cfg,
    const std::int32_t* event_lens,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (event_lens == nullptr || ws.len_perm == nullptr || ws.len_hist == nullptr ||
        cfg.batch <= 0) {
        return nullptr;
    }
    if (cfg.batch <= 8192) {
        v72_event_len_sort_single_cta_gh200_kernel<<<1U, 256U, 0U, stream>>>(
            event_lens,
            ws.len_perm,
            cfg.batch,
            cfg.max_len
        );
        check_cuda(cudaGetLastError(), "v72_event_len_sort_single_cta_gh200");
        return ws.len_perm;
    }
    check_cuda(
        cudaMemsetAsync(ws.len_hist, 0, 128U * sizeof(std::int32_t), stream),
        "v72_event_len_hist_zero"
    );
    const int need = (cfg.batch + 255) / 256;
    const unsigned int blocks = static_cast<unsigned int>((need < 528) ? need : 528);
    v72_event_len_hist_gh200_kernel<<<blocks, 256U, 0U, stream>>>(
        event_lens,
        ws.len_hist,
        cfg.batch,
        cfg.max_len
    );
    v72_event_len_scan_gh200_kernel<<<1U, 128U, 0U, stream>>>(ws.len_hist);
    v72_event_len_scatter_gh200_kernel<<<blocks, 256U, 0U, stream>>>(
        event_lens,
        ws.len_hist,
        ws.len_perm,
        cfg.batch,
        cfg.max_len
    );
    check_cuda(cudaGetLastError(), "v72_event_len_sort_multi_cta_gh200");
    return ws.len_perm;
}

}  // namespace event_gru_detail

void launch_v72_event_gru_fwd_gh200(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruFwdViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len <= 0 || cfg.max_len > kMaxLen) {
        throw std::invalid_argument(
            "event_gru_fwd_gh200 requires dim=128, conv_k=5, 1<=max_len<=96"
        );
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_fwd_gh200_stream");

    const int m = cfg.batch * cfg.max_len;
    const Sz md = static_cast<Sz>(m) * kDim;
    const Bf16* c2_bf16 = reinterpret_cast<const Bf16*>(ws.c2_act);
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    ScopedStreamBf16 tmp_w{};
    Bf16* wx_bf16 = nullptr;
    if (eg_ws_fits_bf16_weights(cfg)) {
        wx_bf16 = xg_bf16 + 3U * md;
    } else {
        tmp_w.alloc(static_cast<Sz>(kDim * k3), stream);
        wx_bf16 = tmp_w.ptr;
    }

    const std::int32_t* len_perm = maybe_sort_event_lens_gh200(cfg, v.event_lens, ws, stream);

    const unsigned int need_conv =
        static_cast<unsigned int>((cfg.batch + kConvFwdWarps - 1) / kConvFwdWarps);
    const unsigned int conv_blocks = (need_conv < 528U) ? need_conv : 528U;
    v72_event_conv_fwd_gh200_kernel<<<conv_blocks, kConvFwdThreads, 0U, stream>>>(
        cfg,
        w,
        v,
        ws,
        wx_bf16,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_conv_fwd_gh200");

    const float alpha = 1.0F;
    const float beta = 0.0F;
    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            k3,
            m,
            kDim,
            &alpha,
            wx_bf16,
            CUDA_R_16BF,
            k3,
            c2_bf16,
            CUDA_R_16BF,
            kDim,
            &beta,
            xg_bf16,
            CUDA_R_16BF,
            k3,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_fwd_gh200_wx_bf16"
    );

    ensure_event_gru_rec_fwd_smem_gh200(stream);
    const unsigned int rec_blocks =
        static_cast<unsigned int>((cfg.batch + kRecGames - 1) / kRecGames);
    v72_event_gru_rec_fwd_gh200_kernel<<<rec_blocks, kRecThreads, kFwdDynSmemBytes, stream>>>(
        cfg,
        w,
        v,
        ws,
        len_perm
    );
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_fwd_gh200");
}

}  // namespace hydra3::v72::gh200
