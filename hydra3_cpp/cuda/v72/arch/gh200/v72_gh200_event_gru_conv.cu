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
#include "v72_gh200_event_gru_detail.cuh"

namespace hydra3::v72::gh200 {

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

}  // namespace hydra3::v72::gh200
