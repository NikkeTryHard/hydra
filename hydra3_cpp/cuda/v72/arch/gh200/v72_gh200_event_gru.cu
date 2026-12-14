#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "v72/common/event_gru_detail.cuh"

namespace hydra3::v72::gh200 {
namespace {

using namespace hydra3::v72::detail;
using Sz = std::size_t;
using U32 = std::uint32_t;

constexpr int k3 = 3 * kDim;  // 384
constexpr int kRecFwdWarps = 12;
constexpr int kRecFwdThreads =
    kRecFwdWarps * 32;  // 384 (2 M-tiles/warp, 8 games/CTA -> 128..256 CTAs!)
constexpr int kRecBwdWarps = 8;
constexpr int kRecBwdThreads =
    kRecBwdWarps * 32;  // 256 (1 M-tile/warp, 8 games/CTA -> 128..256 CTAs!)

__device__ __forceinline__ U32 pack_bf16x2_gh200(float a, float b) noexcept {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const U32*>(&h);
}

__device__ __forceinline__ void mma_m16n8k16_bf16_gh200(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    U32 a0,
    U32 a1,
    U32 a2,
    U32 a3,
    U32 b0,
    U32 b1
) noexcept {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Stage 1 (Fwd): Factored embeddings + 2-layer causal DWConv1d(k=5, SiLU) -> [T, B, D].
// Also zeroes out_tokens_2d (skips unused ws.h_cur and ws.tok_cnt DRAM traffic).
__global__ void __launch_bounds__(kDim, 4) v72_event_conv_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }

    const int len_raw = (v.event_lens != nullptr) ? v.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz ev_base = static_cast<Sz>(b) * ev_stride;
    const Sz b_stride = static_cast<Sz>(cfg.batch) * kDim;
    const Sz bd = static_cast<Sz>(b) * kDim + d;

    float* out_b = v.out_tokens_2d + static_cast<Sz>(b) * kToks * 2U * kDim;
    for (int tok = 0; tok < kToks; ++tok) {
        out_b[tok * 2 * kDim + d] = 0.0F;
        out_b[tok * 2 * kDim + kDim + d] = 0.0F;
    }

    const float dw1_w0 = w.dw1_w[0 * kDim + d];
    const float dw1_w1 = w.dw1_w[1 * kDim + d];
    const float dw1_w2 = w.dw1_w[2 * kDim + d];
    const float dw1_w3 = w.dw1_w[3 * kDim + d];
    const float dw1_w4 = w.dw1_w[4 * kDim + d];
    const float dw1_b = w.dw1_b[d];

    const float dw2_w0 = w.dw2_w[0 * kDim + d];
    const float dw2_w1 = w.dw2_w[1 * kDim + d];
    const float dw2_w2 = w.dw2_w[2 * kDim + d];
    const float dw2_w3 = w.dw2_w[3 * kDim + d];
    const float dw2_w4 = w.dw2_w[4 * kDim + d];
    const float dw2_b = w.dw2_b[d];

    float r1_0 = 0.0F;
    float r1_1 = 0.0F;
    float r1_2 = 0.0F;
    float r1_3 = 0.0F;
    float r2_0 = 0.0F;
    float r2_1 = 0.0F;
    float r2_2 = 0.0F;
    float r2_3 = 0.0F;

    const bool save_cache = (v.cache_x0 != nullptr);
    for (int t = 0; t < cfg.max_len; ++t) {
        const Sz dst = static_cast<Sz>(t) * b_stride + bd;
        if (t >= len) {
            ws.c2_act[dst] = 0.0F;
            continue;
        }
        int rs = 0;
        int kd = 0;
        int t37 = 37;
        int pr = 0;
        int tb = 0;
        int cg = 0;
        unpack_event(v.events_u32[ev_base + static_cast<Sz>(t)], rs, kd, t37, pr, tb, cg);
        const float x0 = load_event_emb(w.emb_table, rs, kd, t37, pr, tb, cg, d);
        const float p1 =
            dw1_b + dw1_w0 * r1_0 + dw1_w1 * r1_1 + dw1_w2 * r1_2 + dw1_w3 * r1_3 + dw1_w4 * x0;
        r1_0 = r1_1;
        r1_1 = r1_2;
        r1_2 = r1_3;
        r1_3 = x0;

        const float c1 = siluf_fast(p1);
        const float p2 =
            dw2_b + dw2_w0 * r2_0 + dw2_w1 * r2_1 + dw2_w2 * r2_2 + dw2_w3 * r2_3 + dw2_w4 * c1;
        r2_0 = r2_1;
        r2_1 = r2_2;
        r2_2 = r2_3;
        r2_3 = c1;

        ws.c2_act[dst] = siluf_fast(p2);
        if (save_cache) {
            v.cache_x0[dst] = x0;
            v.cache_c1[dst] = p1;
            v.cache_c2[dst] = p2;
        }
    }
}

// Persistent single-launch Transposed N=8 BF16-MMA Event-GRU Forward Recurrence + Scatter + Mean.
// Uses U^T = W_h^T[384, 128] @ H^T[128, 8] -> 100% full m16n8k16 lanes, 8 games/CTA (128 CTAs @
// B=1024, 256 CTAs @ B=2048 saturating all 132 GH200 SMs!), 64 weight regs/thread, STACK: 0.
__global__ void __launch_bounds__(kRecFwdThreads, 1) v72_event_gru_rec_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws
) {
    alignas(16) __shared__ U32 s_h_bf2[8][66];  // 2.1 KB
    alignas(16) __shared__ float s_uh[16][k3 + 4];  // 24.8 KB (16 rows for W_h staging -> 8 rows U)
    alignas(16) __shared__ float s_br[kDim];
    alignas(16) __shared__ float s_bz[kDim];
    alignas(16) __shared__ float s_bn[kDim];
    alignas(16) __shared__ float s_bhn[kDim];
    __shared__ std::int32_t s_cnt[8][40];  // 1.28 KB
    __shared__ int s_len[8];
    __shared__ int s_max_t;

    const int b0 = static_cast<int>(blockIdx.x) * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..11
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;  // 0..3

    if (tid < kDim) {
        s_br[tid] = w.gru_bx[tid] + w.gru_bh[tid];
        s_bz[tid] = w.gru_bx[kDim + tid] + w.gru_bh[kDim + tid];
        s_bn[tid] = w.gru_bx[2 * kDim + tid];
        s_bhn[tid] = w.gru_bh[2 * kDim + tid];
    }
    const bool is_game_warp = (warp < 8);
    const int b_me = b0 + warp;
    const bool valid_b = is_game_warp && (b_me < cfg.batch);
    int my_len = 0;
    if (is_game_warp) {
        for (int tok = lane; tok < kToks; tok += 32) {
            s_cnt[warp][tok] = 0;
        }
        if (valid_b) {
            const int lr = (v.event_lens != nullptr) ? v.event_lens[b_me] : cfg.max_len;
            my_len = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
        }
        if (lane == 0) {
            s_len[warp] = my_len;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int mt = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (s_len[i] > mt) {
                mt = s_len[i];
            }
        }
        s_max_t = mt;
    }
    __syncthreads();
    const int max_t = s_max_t;
    if (max_t <= 0) {
        return;
    }

    // Coalesced float4 load of W_h[128, 384] in 8 tiles of [16, 384] -> 2 M-tiles/warp (64 regs)!
    U32 w_reg[2][8][4];
    const int n_warp = warp * 32;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const float4* src4 =
            reinterpret_cast<const float4*>(w.gru_wh + static_cast<Sz>(ks * 16) * k3);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = tid + it * kRecFwdThreads;  // 0..1535 exact!
            const int r = idx4 / 96;
            const int c4 = idx4 - r * 96;
            *reinterpret_cast<float4*>(&s_uh[r][c4 * 4]) = __ldg(src4 + idx4);
        }
        __syncthreads();
        const int k_lo = tig * 2;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int col0 = n_warp + mt * 16 + gid;
            const int col1 = col0 + 8;
            w_reg[mt][ks][0] = pack_bf16x2_gh200(s_uh[k_lo][col0], s_uh[k_lo + 1][col0]);
            w_reg[mt][ks][1] = pack_bf16x2_gh200(s_uh[k_lo][col1], s_uh[k_lo + 1][col1]);
            w_reg[mt][ks][2] = pack_bf16x2_gh200(s_uh[k_lo + 8][col0], s_uh[k_lo + 9][col0]);
            w_reg[mt][ks][3] = pack_bf16x2_gh200(s_uh[k_lo + 8][col1], s_uh[k_lo + 9][col1]);
        }
        __syncthreads();
    }

    const int d4 = lane * 4;
    const Sz b_sz = static_cast<Sz>(cfg.batch);
    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz ev_base = static_cast<Sz>(b_me) * ev_stride;
    float* out_b =
        valid_b ? (v.out_tokens_2d + static_cast<Sz>(b_me) * kToks * 2U * kDim + d4) : nullptr;
    const bool save_cache = (v.cache_h != nullptr);
    float h_cur[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float4 tok38_sum = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

    for (int t = 0; t < max_t; ++t) {
        const bool active = valid_b && (t < my_len);
        float4 xr4{};
        float4 xz4{};
        float4 xn4{};
        U32 ev_u32 = 0U;
        const Sz tb = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me);
        if (active) {
            const float* xg = ws.x_gates + tb * k3;
            xr4 = *reinterpret_cast<const float4*>(xg + d4);
            xz4 = *reinterpret_cast<const float4*>(xg + kDim + d4);
            xn4 = *reinterpret_cast<const float4*>(xg + 2 * kDim + d4);
            ev_u32 = __ldg(v.events_u32 + ev_base + static_cast<Sz>(t));
        }

        if (t > 0) {
            float c0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int k2 = ks * 8 + tig;
                const U32 b_lo = s_h_bf2[gid][k2];
                const U32 b_hi = s_h_bf2[gid][k2 + 4];
                mma_m16n8k16_bf16_gh200(
                    c0[0],
                    c0[1],
                    c0[2],
                    c0[3],
                    w_reg[0][ks][0],
                    w_reg[0][ks][1],
                    w_reg[0][ks][2],
                    w_reg[0][ks][3],
                    b_lo,
                    b_hi
                );
                mma_m16n8k16_bf16_gh200(
                    c1[0],
                    c1[1],
                    c1[2],
                    c1[3],
                    w_reg[1][ks][0],
                    w_reg[1][ks][1],
                    w_reg[1][ks][2],
                    w_reg[1][ks][3],
                    b_lo,
                    b_hi
                );
            }
            const int n0 = n_warp + gid;
            const int b_row = tig * 2;
            s_uh[b_row][n0] = c0[0];
            s_uh[b_row + 1][n0] = c0[1];
            s_uh[b_row][n0 + 8] = c0[2];
            s_uh[b_row + 1][n0 + 8] = c0[3];
            s_uh[b_row][n0 + 16] = c1[0];
            s_uh[b_row + 1][n0 + 16] = c1[1];
            s_uh[b_row][n0 + 24] = c1[2];
            s_uh[b_row + 1][n0 + 24] = c1[3];
            __syncthreads();
        }

        if (active) {
            const float4 br4 = *reinterpret_cast<const float4*>(&s_br[d4]);
            const float4 bz4 = *reinterpret_cast<const float4*>(&s_bz[d4]);
            const float4 bn4 = *reinterpret_cast<const float4*>(&s_bn[d4]);
            const float4 bhn4 = *reinterpret_cast<const float4*>(&s_bhn[d4]);
            float4 ur4{};
            float4 uz4{};
            float4 un4{};
            if (t > 0) {
                ur4 = *reinterpret_cast<const float4*>(&s_uh[warp][d4]);
                uz4 = *reinterpret_cast<const float4*>(&s_uh[warp][kDim + d4]);
                un4 = *reinterpret_cast<const float4*>(&s_uh[warp][2 * kDim + d4]);
            }

            float r4[4];
            float z4[4];
            float n4[4];
            const float xr[4] = {xr4.x, xr4.y, xr4.z, xr4.w};
            const float xz[4] = {xz4.x, xz4.y, xz4.z, xz4.w};
            const float xn[4] = {xn4.x, xn4.y, xn4.z, xn4.w};
            const float ur[4] = {ur4.x, ur4.y, ur4.z, ur4.w};
            const float uz[4] = {uz4.x, uz4.y, uz4.z, uz4.w};
            const float un[4] = {un4.x, un4.y, un4.z, un4.w};
            const float br[4] = {br4.x, br4.y, br4.z, br4.w};
            const float bz[4] = {bz4.x, bz4.y, bz4.z, bz4.w};
            const float bn[4] = {bn4.x, bn4.y, bn4.z, bn4.w};
            const float bhn[4] = {bhn4.x, bhn4.y, bhn4.z, bhn4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                r4[i] = sigmoidf_fast(br[i] + xr[i] + ur[i]);
                z4[i] = sigmoidf_fast(bz[i] + xz[i] + uz[i]);
                n4[i] = tanhf(bn[i] + xn[i] + r4[i] * (bhn[i] + un[i]));
                h_cur[i] = (1.0F - z4[i]) * n4[i] + z4[i] * h_cur[i];
            }
            s_h_bf2[warp][lane * 2] = pack_bf16x2_gh200(h_cur[0], h_cur[1]);
            s_h_bf2[warp][lane * 2 + 1] = pack_bf16x2_gh200(h_cur[2], h_cur[3]);

            const float4 hv = make_float4(h_cur[0], h_cur[1], h_cur[2], h_cur[3]);
            if (save_cache) {
                *reinterpret_cast<float4*>(v.cache_h + tb * kDim + d4) = hv;
                float* cg_dst = v.cache_gates + tb * k3;
                *reinterpret_cast<float4*>(cg_dst + d4) = make_float4(r4[0], r4[1], r4[2], r4[3]);
                *reinterpret_cast<float4*>(cg_dst + kDim + d4) =
                    make_float4(z4[0], z4[1], z4[2], z4[3]);
                *reinterpret_cast<float4*>(cg_dst + 2 * kDim + d4) =
                    make_float4(n4[0], n4[1], n4[2], n4[3]);
            }

            int rs = 0;
            int kd = 0;
            int t37 = 37;
            int pr = 0;
            int tbi = 0;
            int cg = 0;
            unpack_event(ev_u32, rs, kd, t37, pr, tbi, cg);
            if (kd != 0) {
                auto accum_tok = [&](int tok) {
                    auto* dst_sum = reinterpret_cast<float4*>(out_b + tok * 2 * kDim);
                    auto* dst_last = reinterpret_cast<float4*>(out_b + tok * 2 * kDim + kDim);
                    const float4 prev = *dst_sum;
                    *dst_sum =
                        make_float4(prev.x + hv.x, prev.y + hv.y, prev.z + hv.z, prev.w + hv.w);
                    *dst_last = hv;
                    if (lane == 0) {
                        s_cnt[warp][tok] += 1;
                    }
                };
                const int face = tile37_to_face(static_cast<U32>(t37));
                if (face >= 0) {
                    accum_tok(face);
                }
                if (kd <= 8) {
                    accum_tok(34 + rs);
                }
                tok38_sum = make_float4(
                    tok38_sum.x + hv.x,
                    tok38_sum.y + hv.y,
                    tok38_sum.z + hv.z,
                    tok38_sum.w + hv.w
                );
                *reinterpret_cast<float4*>(out_b + 38 * 2 * kDim + kDim) = hv;
                if (lane == 0) {
                    s_cnt[warp][38] += 1;
                }
            }
        } else if (is_game_warp) {
            s_h_bf2[warp][lane * 2] = 0U;
            s_h_bf2[warp][lane * 2 + 1] = 0U;
        }
        __syncthreads();
    }

    if (valid_b) {
        for (int tok = 0; tok < kToks - 1; ++tok) {
            const int c = s_cnt[warp][tok];
            if (c > 1) {
                const float inv_c = 1.0F / static_cast<float>(c);
                auto* dst = reinterpret_cast<float4*>(out_b + tok * 2 * kDim);
                const float4 v4 = *dst;
                *dst = make_float4(v4.x * inv_c, v4.y * inv_c, v4.z * inv_c, v4.w * inv_c);
            }
        }
        const int c38 = s_cnt[warp][38];
        if (c38 > 0) {
            const float inv_c38 = 1.0F / static_cast<float>(c38);
            *reinterpret_cast<float4*>(out_b + 38 * 2 * kDim) = make_float4(
                tok38_sum.x * inv_c38,
                tok38_sum.y * inv_c38,
                tok38_sum.z * inv_c38,
                tok38_sum.w * inv_c38
            );
        }
    }
}

// Persistent single-launch Transposed N=8 BF16-MMA Event-GRU Backward Recurrence + Prescan.
// Uses dH_add^T = W_h[128, 384] @ d_pre_h^T[384, 8] -> 8 warps (256 threads), 8 games/CTA
// (128 CTAs @ B=1024, 256 CTAs @ B=2048 saturating all 132 GH200 SMs!), STACK: 0.
__global__ void __launch_bounds__(kRecBwdThreads, 1) v72_event_gru_rec_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws
) {
    alignas(16) __shared__ U32 s_dph_bf2[8][k3 / 2 + 2];  // 6.2 KB
    alignas(16) __shared__ float s_dh_add[8][kDim + 4];  // 4.2 KB
    alignas(16) __shared__ float s_ba[8][4][kDim];  // 16.4 KB (saves 16 regs/thread -> REG<=120!)
    __shared__ std::int32_t s_cnt[8][40];  // 1.28 KB
    __shared__ std::int32_t s_last[8][40];  // 1.28 KB
    alignas(16) __shared__ float s_bhn[kDim];  // 0.5 KB (total ~29.9 KB <= 48 KB!)
    __shared__ int s_len[8];
    __shared__ int s_max_t;

    const int b0 = static_cast<int>(blockIdx.x) * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 (1 warp per game AND 1 M-tile of W_h!)
    const int lane = tid & 31;  // 0..31
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;  // 0..3
    const int d4 = lane * 4;

    if (tid < kDim) {
        s_bhn[tid] = w.gru_bh[2 * kDim + tid];
    }
    for (int tok = lane; tok < kToks; tok += 32) {
        s_cnt[warp][tok] = 0;
        s_last[warp][tok] = -1;
    }
    const float4 z4_init = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    *reinterpret_cast<float4*>(&s_ba[warp][0][d4]) = z4_init;
    *reinterpret_cast<float4*>(&s_ba[warp][1][d4]) = z4_init;
    *reinterpret_cast<float4*>(&s_ba[warp][2][d4]) = z4_init;
    *reinterpret_cast<float4*>(&s_ba[warp][3][d4]) = z4_init;

    const int b_me = b0 + warp;
    const bool valid_b = (b_me < cfg.batch);
    int my_len = 0;
    if (valid_b) {
        const int lr = (g.event_lens != nullptr) ? g.event_lens[b_me] : cfg.max_len;
        my_len = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    if (lane == 0) {
        s_len[warp] = my_len;
    }
    __syncthreads();

    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    if (lane == 0 && valid_b) {
        const Sz ev_base = static_cast<Sz>(b_me) * ev_stride;
        for (int t = 0; t < my_len; ++t) {
            int rs = 0;
            int kd = 0;
            int t37 = 37;
            int pr = 0;
            int tbi = 0;
            int cg = 0;
            unpack_event(g.events_u32[ev_base + static_cast<Sz>(t)], rs, kd, t37, pr, tbi, cg);
            if (kd == 0) {
                continue;
            }
            const int face = tile37_to_face(static_cast<U32>(t37));
            if (face >= 0) {
                s_cnt[warp][face] += 1;
                s_last[warp][face] = t;
            }
            if (kd <= 8) {
                s_cnt[warp][34 + rs] += 1;
                s_last[warp][34 + rs] = t;
            }
            s_cnt[warp][38] += 1;
            s_last[warp][38] = t;
        }
    }
    if (tid == 0) {
        int mt = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (s_len[i] > mt) {
                mt = s_len[i];
            }
        }
        s_max_t = mt;
    }

    const Sz b_sz = static_cast<Sz>(cfg.batch);
    if (valid_b) {
        for (int t = my_len; t < cfg.max_len; ++t) {
            const Sz tb3 = (static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me)) * k3;
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + d4) = z4_init;
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + kDim + d4) = z4_init;
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + 2 * kDim + d4) = z4_init;
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + d4) = z4_init;
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + kDim + d4) = z4_init;
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + 2 * kDim + d4) = z4_init;
        }
    }
    __syncthreads();

    const int max_t = s_max_t;
    if (max_t <= 0) {
        if (valid_b) {
            float* ba = ws.bias_acc + static_cast<Sz>(b_me) * 4U * kDim;
            *reinterpret_cast<float4*>(ba + d4) = z4_init;
            *reinterpret_cast<float4*>(ba + kDim + d4) = z4_init;
            *reinterpret_cast<float4*>(ba + 2 * kDim + d4) = z4_init;
            *reinterpret_cast<float4*>(ba + 3 * kDim + d4) = z4_init;
        }
        return;
    }

    // Load W_h[128, 384] as A (16x16 tiles, 1 M-tile/warp, 24 K-steps -> 96 regs/thread)!
    U32 wt_reg[24][4];
    const int n_base = warp * 16;
    const float* wh_r0 = w.gru_wh + static_cast<Sz>(n_base + gid) * k3;
    const float* wh_r1 = w.gru_wh + static_cast<Sz>(n_base + gid + 8) * k3;
#pragma unroll
    for (int ks = 0; ks < 24; ++ks) {
        const int k0 = ks * 16 + tig * 2;
        const float2 p00 = *reinterpret_cast<const float2*>(wh_r0 + k0);
        const float2 p10 = *reinterpret_cast<const float2*>(wh_r1 + k0);
        const float2 p01 = *reinterpret_cast<const float2*>(wh_r0 + k0 + 8);
        const float2 p11 = *reinterpret_cast<const float2*>(wh_r1 + k0 + 8);
        wt_reg[ks][0] = pack_bf16x2_gh200(p00.x, p00.y);
        wt_reg[ks][1] = pack_bf16x2_gh200(p10.x, p10.y);
        wt_reg[ks][2] = pack_bf16x2_gh200(p01.x, p01.y);
        wt_reg[ks][3] = pack_bf16x2_gh200(p11.x, p11.y);
    }

    const Sz ev_base = static_cast<Sz>(b_me) * ev_stride;
    const float* dout_b =
        valid_b ? (g.d_out_tokens_2d + static_cast<Sz>(b_me) * kToks * 2U * kDim + d4) : nullptr;
    const float4 bhn4 = *reinterpret_cast<const float4*>(&s_bhn[d4]);
    const float bhn[4] = {bhn4.x, bhn4.y, bhn4.z, bhn4.w};

    float4 dm38_scaled = z4_init;
    const int last38 = valid_b ? s_last[warp][38] : -1;
    if (valid_b && s_cnt[warp][38] > 0) {
        const float inv_c38 = 1.0F / static_cast<float>(s_cnt[warp][38]);
        const float4 dm38 = *reinterpret_cast<const float4*>(dout_b + 38 * 2 * kDim);
        dm38_scaled =
            make_float4(dm38.x * inv_c38, dm38.y * inv_c38, dm38.z * inv_c38, dm38.w * inv_c38);
    }

    float dh_cur[4] = {0.0F, 0.0F, 0.0F, 0.0F};

    for (int t = max_t - 1; t >= 0; --t) {
        const bool active = valid_b && (t < my_len);
        if (active) {
            const Sz tb = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me);
            const Sz tb3 = tb * k3;

            int rs = 0;
            int kd = 0;
            int t37 = 37;
            int pr = 0;
            int tbi = 0;
            int cg = 0;
            unpack_event(
                __ldg(g.events_u32 + ev_base + static_cast<Sz>(t)),
                rs,
                kd,
                t37,
                pr,
                tbi,
                cg
            );
            if (kd != 0) {
                auto add_tok_grad = [&](int tok) {
                    const float inv_c = 1.0F / static_cast<float>(s_cnt[warp][tok]);
                    const float4 dm = *reinterpret_cast<const float4*>(dout_b + tok * 2 * kDim);
                    dh_cur[0] += dm.x * inv_c;
                    dh_cur[1] += dm.y * inv_c;
                    dh_cur[2] += dm.z * inv_c;
                    dh_cur[3] += dm.w * inv_c;
                    if (s_last[warp][tok] == t) {
                        const float4 dl =
                            *reinterpret_cast<const float4*>(dout_b + tok * 2 * kDim + kDim);
                        dh_cur[0] += dl.x;
                        dh_cur[1] += dl.y;
                        dh_cur[2] += dl.z;
                        dh_cur[3] += dl.w;
                    }
                };
                const int face = tile37_to_face(static_cast<U32>(t37));
                if (face >= 0) {
                    add_tok_grad(face);
                }
                if (kd <= 8) {
                    add_tok_grad(34 + rs);
                }
                dh_cur[0] += dm38_scaled.x;
                dh_cur[1] += dm38_scaled.y;
                dh_cur[2] += dm38_scaled.z;
                dh_cur[3] += dm38_scaled.w;
                if (last38 == t) {
                    const float4 dl38 =
                        *reinterpret_cast<const float4*>(dout_b + 38 * 2 * kDim + kDim);
                    dh_cur[0] += dl38.x;
                    dh_cur[1] += dl38.y;
                    dh_cur[2] += dl38.z;
                    dh_cur[3] += dl38.w;
                }
            }

            const float4 rv4 = *reinterpret_cast<const float4*>(g.cache_gates + tb3 + d4);
            const float4 zv4 = *reinterpret_cast<const float4*>(g.cache_gates + tb3 + kDim + d4);
            const float4 nv4 =
                *reinterpret_cast<const float4*>(g.cache_gates + tb3 + 2 * kDim + d4);
            float4 hp4 = z4_init;
            float4 nh4 = z4_init;
            if (t > 0) {
                const Sz tb_prev = static_cast<Sz>(t - 1) * b_sz + static_cast<Sz>(b_me);
                hp4 = *reinterpret_cast<const float4*>(g.cache_h + tb_prev * kDim + d4);
                nh4 = *reinterpret_cast<const float4*>(ws.nh_or_dc2 + tb * kDim + d4);
            }

            const float rv[4] = {rv4.x, rv4.y, rv4.z, rv4.w};
            const float zv[4] = {zv4.x, zv4.y, zv4.z, zv4.w};
            const float nv[4] = {nv4.x, nv4.y, nv4.z, nv4.w};
            const float hp[4] = {hp4.x, hp4.y, hp4.z, hp4.w};
            const float nh[4] = {nh4.x, nh4.y, nh4.z, nh4.w};
            float dpr[4];
            float dpz[4];
            float dpn[4];
            float dpnh[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float dh = dh_cur[i];
                const float dn = dh * (1.0F - zv[i]);
                const float dz = dh * (hp[i] - nv[i]);
                dpn[i] = dn * (1.0F - nv[i] * nv[i]);
                const float dr = dpn[i] * (bhn[i] + nh[i]);
                dpr[i] = dr * rv[i] * (1.0F - rv[i]);
                dpz[i] = dz * zv[i] * (1.0F - zv[i]);
                dpnh[i] = dpn[i] * rv[i];
                dh_cur[i] = dh * zv[i];
            }

            auto accum_ba4 = [&](int slot, const float v4[4]) {
                float4 cur = *reinterpret_cast<const float4*>(&s_ba[warp][slot][d4]);
                cur.x += v4[0];
                cur.y += v4[1];
                cur.z += v4[2];
                cur.w += v4[3];
                *reinterpret_cast<float4*>(&s_ba[warp][slot][d4]) = cur;
            };
            accum_ba4(0, dpr);
            accum_ba4(1, dpz);
            accum_ba4(2, dpn);
            accum_ba4(3, dpnh);

            *reinterpret_cast<float4*>(ws.x_gates + tb3 + d4) =
                make_float4(dpr[0], dpr[1], dpr[2], dpr[3]);
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + kDim + d4) =
                make_float4(dpz[0], dpz[1], dpz[2], dpz[3]);
            *reinterpret_cast<float4*>(ws.x_gates + tb3 + 2 * kDim + d4) =
                make_float4(dpn[0], dpn[1], dpn[2], dpn[3]);
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + d4) =
                make_float4(dpr[0], dpr[1], dpr[2], dpr[3]);
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + kDim + d4) =
                make_float4(dpz[0], dpz[1], dpz[2], dpz[3]);
            *reinterpret_cast<float4*>(ws.d_pre_h + tb3 + 2 * kDim + d4) =
                make_float4(dpnh[0], dpnh[1], dpnh[2], dpnh[3]);

            s_dph_bf2[warp][lane * 2] = pack_bf16x2_gh200(dpr[0], dpr[1]);
            s_dph_bf2[warp][lane * 2 + 1] = pack_bf16x2_gh200(dpr[2], dpr[3]);
            s_dph_bf2[warp][64 + lane * 2] = pack_bf16x2_gh200(dpz[0], dpz[1]);
            s_dph_bf2[warp][64 + lane * 2 + 1] = pack_bf16x2_gh200(dpz[2], dpz[3]);
            s_dph_bf2[warp][128 + lane * 2] = pack_bf16x2_gh200(dpnh[0], dpnh[1]);
            s_dph_bf2[warp][128 + lane * 2 + 1] = pack_bf16x2_gh200(dpnh[2], dpnh[3]);
        } else {
            s_dph_bf2[warp][lane * 2] = 0U;
            s_dph_bf2[warp][lane * 2 + 1] = 0U;
            s_dph_bf2[warp][64 + lane * 2] = 0U;
            s_dph_bf2[warp][64 + lane * 2 + 1] = 0U;
            s_dph_bf2[warp][128 + lane * 2] = 0U;
            s_dph_bf2[warp][128 + lane * 2 + 1] = 0U;
        }

        if (t > 0) {
            __syncthreads();
            float c[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < 24; ++ks) {
                const int k2 = ks * 8 + tig;
                const U32 b_lo = s_dph_bf2[gid][k2];
                const U32 b_hi = s_dph_bf2[gid][k2 + 4];
                mma_m16n8k16_bf16_gh200(
                    c[0],
                    c[1],
                    c[2],
                    c[3],
                    wt_reg[ks][0],
                    wt_reg[ks][1],
                    wt_reg[ks][2],
                    wt_reg[ks][3],
                    b_lo,
                    b_hi
                );
            }
            const int b_row = tig * 2;
            const int n0 = n_base + gid;
            s_dh_add[b_row][n0] = c[0];
            s_dh_add[b_row + 1][n0] = c[1];
            s_dh_add[b_row][n0 + 8] = c[2];
            s_dh_add[b_row + 1][n0 + 8] = c[3];
            __syncthreads();
            if (active) {
                const float4 da = *reinterpret_cast<const float4*>(&s_dh_add[warp][d4]);
                dh_cur[0] += da.x;
                dh_cur[1] += da.y;
                dh_cur[2] += da.z;
                dh_cur[3] += da.w;
            }
        }
    }

    if (valid_b) {
        float* ba = ws.bias_acc + static_cast<Sz>(b_me) * 4U * kDim;
        *reinterpret_cast<float4*>(ba + d4) = *reinterpret_cast<const float4*>(&s_ba[warp][0][d4]);
        *reinterpret_cast<float4*>(ba + kDim + d4) =
            *reinterpret_cast<const float4*>(&s_ba[warp][1][d4]);
        *reinterpret_cast<float4*>(ba + 2 * kDim + d4) =
            *reinterpret_cast<const float4*>(&s_ba[warp][2][d4]);
        *reinterpret_cast<float4*>(ba + 3 * kDim + d4) =
            *reinterpret_cast<const float4*>(&s_ba[warp][3][d4]);
    }
}

__global__ void __launch_bounds__(256, 4) v72_event_bias_reduce_bwd_gh200_kernel(
    EventGruConfig cfg,
    const float* __restrict__ bias_acc,
    float* __restrict__ d_gru_bx,
    float* __restrict__ d_gru_bh
) {
    const int col = static_cast<int>(blockIdx.x);
    if (col >= 4 * kDim) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    float sum = 0.0F;
    for (int b = tid; b < cfg.batch; b += 256) {
        sum += bias_acc[static_cast<Sz>(b) * 4U * kDim + col];
    }
    __shared__ float s_red[256];
    s_red[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_red[tid] += s_red[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (col < 2 * kDim) {
            d_gru_bx[col] += s_red[0];
            d_gru_bh[col] += s_red[0];
        } else if (col < 3 * kDim) {
            d_gru_bx[col] += s_red[0];
        } else {
            d_gru_bh[col - kDim] += s_red[0];
        }
    }
}

__global__ void __launch_bounds__(kDim, 4) v72_event_conv_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    const float* __restrict__ d_c2_act
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }

    constexpr int kHotRows =
        kEventEmbSeat + kEventEmbKind + kEventEmbTurn + kEventEmbPostRii + kEventEmbChiGeom;
    __shared__ float s_hot[kHotRows][kDim];
    for (int row = 0; row < kHotRows; ++row) {
        s_hot[row][d] = 0.0F;
    }

    const int len_raw = (g.event_lens != nullptr) ? g.event_lens[b] : cfg.max_len;
    const int len = (len_raw < 0) ? 0 : ((len_raw > cfg.max_len) ? cfg.max_len : len_raw);
    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz ev_base = static_cast<Sz>(b) * ev_stride;
    const Sz b_stride = static_cast<Sz>(cfg.batch) * kDim;
    const Sz bd = static_cast<Sz>(b) * kDim + d;

    const float dw1_w0 = w.dw1_w[0 * kDim + d];
    const float dw1_w1 = w.dw1_w[1 * kDim + d];
    const float dw1_w2 = w.dw1_w[2 * kDim + d];
    const float dw1_w3 = w.dw1_w[3 * kDim + d];
    const float dw1_w4 = w.dw1_w[4 * kDim + d];
    const float dw2_w0 = w.dw2_w[0 * kDim + d];
    const float dw2_w1 = w.dw2_w[1 * kDim + d];
    const float dw2_w2 = w.dw2_w[2 * kDim + d];
    const float dw2_w3 = w.dw2_w[3 * kDim + d];
    const float dw2_w4 = w.dw2_w[4 * kDim + d];

    float dp2_0 = 0.0F;
    float dp2_1 = 0.0F;
    float dp2_2 = 0.0F;
    float dp2_3 = 0.0F;
    float dp2_4 = 0.0F;
    float dp1_0 = 0.0F;
    float dp1_1 = 0.0F;
    float dp1_2 = 0.0F;
    float dp1_3 = 0.0F;
    float dp1_4 = 0.0F;

    float acc_dw1_w0 = 0.0F;
    float acc_dw1_w1 = 0.0F;
    float acc_dw1_w2 = 0.0F;
    float acc_dw1_w3 = 0.0F;
    float acc_dw1_w4 = 0.0F;
    float acc_dw2_w0 = 0.0F;
    float acc_dw2_w1 = 0.0F;
    float acc_dw2_w2 = 0.0F;
    float acc_dw2_w3 = 0.0F;
    float acc_dw2_w4 = 0.0F;
    float acc_dw1_b = 0.0F;
    float acc_dw2_b = 0.0F;

    for (int t = len - 1; t >= 0; --t) {
        const Sz td = static_cast<Sz>(t) * b_stride + bd;
        const float p2 = g.cache_c2[td];
        const float p1 = g.cache_c1[td];
        const float x0 = g.cache_x0[td];
        const float dc2 = d_c2_act[td];

        const float dp2 = dc2 * dsilu_from_x(p2);
        acc_dw2_b += dp2;
        dp2_4 = dp2_3;
        dp2_3 = dp2_2;
        dp2_2 = dp2_1;
        dp2_1 = dp2_0;
        dp2_0 = dp2;

        const float c1 = siluf_fast(p1);
        acc_dw2_w4 += c1 * dp2_0;
        acc_dw2_w3 += c1 * dp2_1;
        acc_dw2_w2 += c1 * dp2_2;
        acc_dw2_w1 += c1 * dp2_3;
        acc_dw2_w0 += c1 * dp2_4;

        const float dc1 =
            dw2_w4 * dp2_0 + dw2_w3 * dp2_1 + dw2_w2 * dp2_2 + dw2_w1 * dp2_3 + dw2_w0 * dp2_4;
        const float dp1 = dc1 * dsilu_from_x(p1);
        acc_dw1_b += dp1;
        dp1_4 = dp1_3;
        dp1_3 = dp1_2;
        dp1_2 = dp1_1;
        dp1_1 = dp1_0;
        dp1_0 = dp1;

        acc_dw1_w4 += x0 * dp1_0;
        acc_dw1_w3 += x0 * dp1_1;
        acc_dw1_w2 += x0 * dp1_2;
        acc_dw1_w1 += x0 * dp1_3;
        acc_dw1_w0 += x0 * dp1_4;

        const float dx0 =
            dw1_w4 * dp1_0 + dw1_w3 * dp1_1 + dw1_w2 * dp1_2 + dw1_w1 * dp1_3 + dw1_w0 * dp1_4;

        int rs = 0;
        int kd = 0;
        int t37 = 37;
        int pr = 0;
        int tb = 0;
        int cg = 0;
        unpack_event(g.events_u32[ev_base + static_cast<Sz>(t)], rs, kd, t37, pr, tb, cg);
        if (kd != 0) {
            s_hot[rs][d] += dx0;
            s_hot[4 + kd][d] += dx0;
            s_hot[14 + tb][d] += dx0;
            s_hot[22 + pr][d] += dx0;
            s_hot[24 + cg][d] += dx0;
            atomicAdd(&g.d_emb_table[(kOffTile + t37) * kDim + d], dx0);
        }
    }

    atomicAdd(&g.d_dw1_w[0 * kDim + d], acc_dw1_w0);
    atomicAdd(&g.d_dw1_w[1 * kDim + d], acc_dw1_w1);
    atomicAdd(&g.d_dw1_w[2 * kDim + d], acc_dw1_w2);
    atomicAdd(&g.d_dw1_w[3 * kDim + d], acc_dw1_w3);
    atomicAdd(&g.d_dw1_w[4 * kDim + d], acc_dw1_w4);
    atomicAdd(&g.d_dw2_w[0 * kDim + d], acc_dw2_w0);
    atomicAdd(&g.d_dw2_w[1 * kDim + d], acc_dw2_w1);
    atomicAdd(&g.d_dw2_w[2 * kDim + d], acc_dw2_w2);
    atomicAdd(&g.d_dw2_w[3 * kDim + d], acc_dw2_w3);
    atomicAdd(&g.d_dw2_w[4 * kDim + d], acc_dw2_w4);
    atomicAdd(&g.d_dw1_b[d], acc_dw1_b);
    atomicAdd(&g.d_dw2_b[d], acc_dw2_b);

    for (int r = 0; r < 14; ++r) {
        if (s_hot[r][d] != 0.0F) {
            atomicAdd(&g.d_emb_table[r * kDim + d], s_hot[r][d]);
        }
    }
    for (int r = 0; r < 14; ++r) {
        if (s_hot[14 + r][d] != 0.0F) {
            atomicAdd(&g.d_emb_table[(kOffTurn + r) * kDim + d], s_hot[14 + r][d]);
        }
    }
}

}  // namespace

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
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len > kMaxLen) {
        throw std::invalid_argument("event_gru_fwd_gh200 requires dim=128, conv_k=5, max_len<=72");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_fwd_gh200_stream");

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_conv_fwd_gh200_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws);
    check_cuda(cudaGetLastError(), "v72_event_conv_fwd_gh200");

    const int m = cfg.batch * cfg.max_len;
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
            w.gru_wx,
            CUDA_R_32F,
            k3,
            ws.c2_act,
            CUDA_R_32F,
            kDim,
            &beta,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_fwd_gh200_wx"
    );

    const unsigned int rec_blocks = static_cast<unsigned int>((cfg.batch + 7) / 8);
    v72_event_gru_rec_fwd_gh200_kernel<<<rec_blocks, kRecFwdThreads, 0U, stream>>>(cfg, w, v, ws);
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_fwd_gh200");
}

void launch_v72_event_gru_bwd_gh200(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
) {
    if (cfg.batch <= 0) {
        return;
    }
    if (cfg.dim != kDim || cfg.conv_k != kConvK || cfg.max_len > kMaxLen) {
        throw std::invalid_argument("event_gru_bwd_gh200 requires dim=128, conv_k=5, max_len<=72");
    }
    check_cublas(cublasSetStream(cublas, stream), "event_gru_bwd_gh200_stream");

    const int m = cfg.batch * cfg.max_len;
    const int m_prev = cfg.batch * (cfg.max_len - 1);
    const Sz bd = static_cast<Sz>(cfg.batch) * kDim;
    const float alpha = 1.0F;
    const float beta_one = 1.0F;
    const float beta_zero = 0.0F;

    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                kDim,
                m_prev,
                kDim,
                &alpha,
                w.gru_wh + 2 * kDim,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_zero,
                ws.nh_or_dc2 + bd,
                CUDA_R_32F,
                kDim,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_nh"
        );
    }

    const unsigned int rec_blocks = static_cast<unsigned int>((cfg.batch + 7) / 8);
    v72_event_gru_rec_bwd_gh200_kernel<<<rec_blocks, kRecBwdThreads, 0U, stream>>>(cfg, w, v, ws);
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_bwd_gh200");

    v72_event_bias_reduce_bwd_gh200_kernel<<<
        static_cast<unsigned int>(4 * kDim),
        256U,
        0U,
        stream>>>(cfg, ws.bias_acc, v.d_gru_bx, v.d_gru_bh);

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            k3,
            kDim,
            m,
            &alpha,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            ws.c2_act,
            CUDA_R_32F,
            kDim,
            &beta_one,
            v.d_gru_wx,
            CUDA_R_32F,
            k3,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dwx"
    );

    if (m_prev > 0) {
        check_cublas(
            cublasGemmEx(
                cublas,
                CUBLAS_OP_N,
                CUBLAS_OP_T,
                k3,
                kDim,
                m_prev,
                &alpha,
                ws.d_pre_h + static_cast<Sz>(cfg.batch) * k3,
                CUDA_R_32F,
                k3,
                v.cache_h,
                CUDA_R_32F,
                kDim,
                &beta_one,
                v.d_gru_wh,
                CUDA_R_32F,
                k3,
                CUBLAS_COMPUTE_32F_FAST_TF32,
                CUBLAS_GEMM_DEFAULT
            ),
            "v72_event_gru_bwd_gh200_dwh"
        );
    }

    check_cublas(
        cublasGemmEx(
            cublas,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            kDim,
            m,
            k3,
            &alpha,
            w.gru_wx,
            CUDA_R_32F,
            k3,
            ws.x_gates,
            CUDA_R_32F,
            k3,
            &beta_zero,
            ws.nh_or_dc2,
            CUDA_R_32F,
            kDim,
            CUBLAS_COMPUTE_32F_FAST_TF32,
            CUBLAS_GEMM_DEFAULT
        ),
        "v72_event_gru_bwd_gh200_dc2"
    );

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_conv_bwd_gh200_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws.nh_or_dc2);
    check_cuda(cudaGetLastError(), "v72_event_conv_bwd_gh200");
}

}  // namespace hydra3::v72::gh200
