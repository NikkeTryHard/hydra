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

// Stage 1 (Fwd): Factored embeddings + 2-layer causal DWConv1d(k=5, SiLU) -> [T, B, D].
// Also zeroes out_tokens_2d, writes BF16 c2_act, and stages W_x_bf16 for WGMMA!
__global__ void __launch_bounds__(kDim, 4) v72_event_conv_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws,
    Bf16* __restrict__ wx_bf16
) {
    const int b = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    if (b >= cfg.batch || d >= kDim) {
        return;
    }

    const int stride_w = static_cast<int>(gridDim.x) * kDim;
    for (int idx = b * kDim + d; idx < kDim * k3; idx += stride_w) {
        wx_bf16[idx] = __float2bfloat16(w.gru_wx[idx]);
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

    Bf16* c2_bf16 = reinterpret_cast<Bf16*>(ws.c2_act);
    const bool save_cache = (v.cache_x0 != nullptr);
    for (int t = 0; t < cfg.max_len; ++t) {
        const Sz dst = static_cast<Sz>(t) * b_stride + bd;
        if (t >= len) {
            c2_bf16[dst] = __float2bfloat16(0.0F);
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

        const float c2_val = siluf_fast(p2);
        c2_bf16[dst] = __float2bfloat16(c2_val);
        if (save_cache) {
            v.cache_x0[dst] = x0;
            v.cache_c1[dst] = p1;
            v.cache_c2[dst] = p2;
        }
    }
}

constexpr int kGamesPerCta = 8;  // 8 games/CTA -> 100% of m16n8k16 N=8 TensorCore columns active!
constexpr int kFwdRegKsHopper = 2;  // 24 weight regs -> <=112 regs, 72 KiB dyn SMEM -> 2 CTAs/SM
constexpr int kFwdRegKsFallback = 3;  // 36 weight regs, 60 KiB dyn SMEM -> 95.4 KiB <= 99 KiB

template <int kRegKs>
constexpr std::size_t fwd_dyn_smem_bytes() noexcept {
    return static_cast<std::size_t>((8 - kRegKs) * kRecWarps * 3 * 32) * sizeof(uint4);
}

// Persistent single-launch 8-game/CTA (8 warps = 1 warp/game, 4 channels/lane = float4/uint2)
// BF16-MMA Event-GRU Forward filling 100% of m16n8k16 N=8 TensorCore lanes (0 wasted columns!).
// Halves CTAs (512 -> 256 at B=2048 = exact 1 wave of 2 CTAs/SM on 132 Hopper SMs!), keeps 100%
// of W_h[128, 384] resident (2 K-steps in regs + 6 K-steps in conflict-free uint4 dyn SMEM on
// Hopper -> 107.4 KiB SMEM/CTA = 2 CTAs/SM at 100% carveout; 3+5 on non-Hopper <= 99 KiB),
// stride-68 s_h_bf2 (68%32==4 -> 0 bank conflicts!), and STACK: 0!
template <int kRegKs>
__global__ void
__launch_bounds__(kRecThreads, (kRegKs == kFwdRegKsHopper) ? 2 : 1) v72_event_gru_rec_fwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruFwdViews v,
    EventGruWorkspace ws
) {
    constexpr int kSmemKs = 8 - kRegKs;
    extern __shared__ uint4 dyn_wh_fwd[];  // [kSmemKs][kRecWarps][3][32]

    union FwdReuse {
        alignas(16) U32 ev_raw[kGamesPerCta][kMaxLen];
        alignas(16) float stage[8][k3 + 4];

        struct {
            alignas(16) float uh[kGamesPerCta][k3 + 4];
            alignas(16) float seat_sum[kGamesPerCta][4][kDim];
        } run;
    };

    __shared__ FwdReuse sm;
    alignas(16) __shared__ U32 s_h_bf2[kGamesPerCta][68];  // stride 68%32==4 -> 0 bank conflicts!
    alignas(16) __shared__ float s_inv_cnt[kGamesPerCta][40];
    alignas(16) __shared__ std::uint16_t s_ev_dec[kGamesPerCta][kMaxLen];
    __shared__ std::int8_t s_cnt[kGamesPerCta][40];
    __shared__ std::int8_t s_last[kGamesPerCta][40];
    alignas(16) __shared__ float s_br[kDim];
    alignas(16) __shared__ float s_bz[kDim];
    alignas(16) __shared__ float s_bn[kDim];
    alignas(16) __shared__ float s_bhn[kDim];
    __shared__ int s_len[kGamesPerCta];
    __shared__ int s_max_t;

    const int b0 = static_cast<int>(blockIdx.x) * kGamesPerCta;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 (1 warp per game!)
    const int lane = tid & 31;  // 0..31 (4 channels per lane!)
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;  // 0..3
    const int g_idx = warp;  // 0..7
    const int d4 = lane * 4;  // 0, 4, ..., 124
    const int b_me = b0 + g_idx;
    const bool valid_b = (b_me < cfg.batch);

    if (tid < kDim) {
        s_br[tid] = w.gru_bx[tid] + w.gru_bh[tid];
        s_bz[tid] = w.gru_bx[kDim + tid] + w.gru_bh[kDim + tid];
        s_bn[tid] = w.gru_bx[2 * kDim + tid];
        s_bhn[tid] = w.gru_bh[2 * kDim + tid];
    }
    int my_len = 0;
    if (valid_b) {
        const int lr = (v.event_lens != nullptr) ? v.event_lens[b_me] : cfg.max_len;
        my_len = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    const Sz ev_stride = static_cast<Sz>((cfg.event_stride > 0) ? cfg.event_stride : cfg.max_len);
    const Sz ev_base = static_cast<Sz>(b_me) * ev_stride;
    if (lane == 0) {
        s_len[g_idx] = my_len;
    }
    for (int tok = lane; tok < kToks; tok += 32) {
        s_cnt[g_idx][tok] = 0;
        s_last[g_idx][tok] = -1;
    }
    if (valid_b) {
        for (int t = lane; t < my_len; t += 32) {
            sm.ev_raw[g_idx][t] = __ldg(v.events_u32 + ev_base + static_cast<Sz>(t));
        }
    }
    __syncwarp();
    if (lane == 0 && valid_b) {
        for (int t = 0; t < my_len; ++t) {
            const std::uint16_t dec = encode_rec_ev_gh200(sm.ev_raw[g_idx][t]);
            s_ev_dec[g_idx][t] = dec;
            if (dec == 0U) {
                continue;
            }
            const int face = static_cast<int>(dec >> 4U);
            if (face < 34) {
                s_cnt[g_idx][face] = static_cast<std::int8_t>(s_cnt[g_idx][face] + 1);
                s_last[g_idx][face] = static_cast<std::int8_t>(t);
            }
            if ((dec & 2U) != 0U) {
                const int rs = static_cast<int>((dec >> 2U) & 3U);
                s_cnt[g_idx][34 + rs] = static_cast<std::int8_t>(s_cnt[g_idx][34 + rs] + 1);
                s_last[g_idx][34 + rs] = static_cast<std::int8_t>(t);
            }
            s_cnt[g_idx][38] = static_cast<std::int8_t>(s_cnt[g_idx][38] + 1);
            s_last[g_idx][38] = static_cast<std::int8_t>(t);
        }
    }
    __syncwarp();
    for (int tok = lane; tok < kToks; tok += 32) {
        const int c = static_cast<int>(s_cnt[g_idx][tok]);
        s_inv_cnt[g_idx][tok] = (c > 0) ? (1.0F / static_cast<float>(c)) : 0.0F;
    }

    // Zero inactive cache_h tail [my_len, max_len) before max_t <= 0 early exit so backward
    // BF16-cast & cublasGemmEx never multiply stale/uninit NaN * 0.0F into d_gru_wh.
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if (valid_b && v.cache_h != nullptr) {
        const Sz b_sz_tail = static_cast<Sz>(cfg.batch);
        for (int t = my_len; t < cfg.max_len; ++t) {
            const Sz tb = static_cast<Sz>(t) * b_sz_tail + static_cast<Sz>(b_me);
            *reinterpret_cast<float4*>(v.cache_h + tb * kDim + d4) = z4;
        }
    }
    __syncthreads();
    if (tid == 0) {
        int mt = 0;
#pragma unroll
        for (int i = 0; i < kGamesPerCta; ++i) {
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

    // Coalesced float4 staging of W_h[128, 384] -> kRegKs K-steps in regs + kSmemKs in uint4 SMEM.
    U32 w_reg[3][kRegKs][4];
    const int n_warp = warp * 48;
    const int k_lo = tig * 2;
    auto stage_wh_8rows = [&](int row_base) {
        const float4* src4 =
            reinterpret_cast<const float4*>(w.gru_wh + static_cast<Sz>(row_base) * k3);
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx4 = tid + it * kRecThreads;  // 0..767 exact
            const int r = idx4 / 96;
            const int c4 = idx4 - r * 96;
            *reinterpret_cast<float4*>(&sm.stage[r][c4 * 4]) = __ldg(src4 + idx4);
        }
        __syncthreads();
    };
#pragma unroll
    for (int ks = 0; ks < kRegKs; ++ks) {
        stage_wh_8rows(ks * 16);
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            const int col0 = n_warp + mt * 16 + gid;
            const int col1 = col0 + 8;
            w_reg[mt][ks][0] = pack_bf16x2_gh200(sm.stage[k_lo][col0], sm.stage[k_lo + 1][col0]);
            w_reg[mt][ks][1] = pack_bf16x2_gh200(sm.stage[k_lo][col1], sm.stage[k_lo + 1][col1]);
        }
        __syncthreads();
        stage_wh_8rows(ks * 16 + 8);
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            const int col0 = n_warp + mt * 16 + gid;
            const int col1 = col0 + 8;
            w_reg[mt][ks][2] = pack_bf16x2_gh200(sm.stage[k_lo][col0], sm.stage[k_lo + 1][col0]);
            w_reg[mt][ks][3] = pack_bf16x2_gh200(sm.stage[k_lo][col1], sm.stage[k_lo + 1][col1]);
        }
        __syncthreads();
    }
#pragma unroll 1
    for (int ts = 0; ts < kSmemKs; ++ts) {
        const int ks = kRegKs + ts;
        U32 lo0[3];
        U32 lo1[3];
        stage_wh_8rows(ks * 16);
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            const int col0 = n_warp + mt * 16 + gid;
            const int col1 = col0 + 8;
            lo0[mt] = pack_bf16x2_gh200(sm.stage[k_lo][col0], sm.stage[k_lo + 1][col0]);
            lo1[mt] = pack_bf16x2_gh200(sm.stage[k_lo][col1], sm.stage[k_lo + 1][col1]);
        }
        __syncthreads();
        stage_wh_8rows(ks * 16 + 8);
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
            const int col0 = n_warp + mt * 16 + gid;
            const int col1 = col0 + 8;
            const U32 hi0 = pack_bf16x2_gh200(sm.stage[k_lo][col0], sm.stage[k_lo + 1][col0]);
            const U32 hi1 = pack_bf16x2_gh200(sm.stage[k_lo][col1], sm.stage[k_lo + 1][col1]);
            dyn_wh_fwd[((ts * kRecWarps + warp) * 3 + mt) * 32 + lane] =
                make_uint4(lo0[mt], lo1[mt], hi0, hi1);
        }
        __syncthreads();
    }

#pragma unroll
    for (int rs = 0; rs < 4; ++rs) {
        *reinterpret_cast<float4*>(&sm.run.seat_sum[g_idx][rs][d4]) = z4;
    }
    __syncthreads();

    const Sz b_sz = static_cast<Sz>(cfg.batch);
    float* out_b =
        valid_b ? (v.out_tokens_2d + static_cast<Sz>(b_me) * kToks * 2U * kDim + d4) : nullptr;
    const Bf16* x_gates_bf16 = reinterpret_cast<const Bf16*>(ws.x_gates);
    const bool save_cache = (v.cache_h != nullptr);
    const int last38 = valid_b ? static_cast<int>(s_last[g_idx][38]) : -1;

    float h0 = 0.0F;
    float h1 = 0.0F;
    float h2 = 0.0F;
    float h3 = 0.0F;
    float4 tok38_sum = z4;
    std::uint64_t seen_face_mask = 0ULL;

    for (int t = 0; t < max_t; ++t) {
        const bool active = valid_b && (t < my_len);
        uint2 xr_u = make_uint2(0U, 0U);
        uint2 xz_u = make_uint2(0U, 0U);
        uint2 xn_u = make_uint2(0U, 0U);
        std::uint16_t ev_dec = 0U;
        if (active) {
            const Sz tb3 = (static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me)) * k3;
            xr_u = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + d4));
            xz_u = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + kDim + d4));
            xn_u = __ldg(reinterpret_cast<const uint2*>(x_gates_bf16 + tb3 + 2 * kDim + d4));
            ev_dec = s_ev_dec[g_idx][t];
            if (t > 0 && ev_dec != 0U) {
                const int face_p = static_cast<int>(ev_dec >> 4U);
                if (face_p < 34 &&
                    (seen_face_mask & (std::uint64_t{1U} << static_cast<unsigned int>(face_p))) !=
                        0ULL) {
                    ptx::prefetch_global_l1(out_b + face_p * 2 * kDim);
                }
            }
        }
        if (t > 0) {
            float c0[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c1[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float c2[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < kRegKs; ++ks) {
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
                mma_m16n8k16_bf16_gh200(
                    c2[0],
                    c2[1],
                    c2[2],
                    c2[3],
                    w_reg[2][ks][0],
                    w_reg[2][ks][1],
                    w_reg[2][ks][2],
                    w_reg[2][ks][3],
                    b_lo,
                    b_hi
                );
            }
#pragma unroll 1
            for (int ts = 0; ts < kSmemKs; ++ts) {
                const int k2 = (kRegKs + ts) * 8 + tig;
                const U32 b_lo = s_h_bf2[gid][k2];
                const U32 b_hi = s_h_bf2[gid][k2 + 4];
                const int base = (ts * kRecWarps + warp) * 3;
                const uint4 w0 = dyn_wh_fwd[(base + 0) * 32 + lane];
                mma_m16n8k16_bf16_gh200(
                    c0[0],
                    c0[1],
                    c0[2],
                    c0[3],
                    w0.x,
                    w0.y,
                    w0.z,
                    w0.w,
                    b_lo,
                    b_hi
                );
                const uint4 w1 = dyn_wh_fwd[(base + 1) * 32 + lane];
                mma_m16n8k16_bf16_gh200(
                    c1[0],
                    c1[1],
                    c1[2],
                    c1[3],
                    w1.x,
                    w1.y,
                    w1.z,
                    w1.w,
                    b_lo,
                    b_hi
                );
                const uint4 w2 = dyn_wh_fwd[(base + 2) * 32 + lane];
                mma_m16n8k16_bf16_gh200(
                    c2[0],
                    c2[1],
                    c2[2],
                    c2[3],
                    w2.x,
                    w2.y,
                    w2.z,
                    w2.w,
                    b_lo,
                    b_hi
                );
            }
            const int b_row = tig * 2;  // 0, 2, 4, 6 -> all 8 games (0..7) active!
            const int col0 = n_warp + gid;
            sm.run.uh[b_row][col0] = c0[0];
            sm.run.uh[b_row + 1][col0] = c0[1];
            sm.run.uh[b_row][col0 + 8] = c0[2];
            sm.run.uh[b_row + 1][col0 + 8] = c0[3];
            sm.run.uh[b_row][col0 + 16] = c1[0];
            sm.run.uh[b_row + 1][col0 + 16] = c1[1];
            sm.run.uh[b_row][col0 + 24] = c1[2];
            sm.run.uh[b_row + 1][col0 + 24] = c1[3];
            sm.run.uh[b_row][col0 + 32] = c2[0];
            sm.run.uh[b_row + 1][col0 + 32] = c2[1];
            sm.run.uh[b_row][col0 + 40] = c2[2];
            sm.run.uh[b_row + 1][col0 + 40] = c2[3];
            __syncthreads();
        }
        if (active) {
            const float2 z2 = make_float2(0.0F, 0.0F);
            const auto step_pair = [&](int off,
                                       U32 xr_p,
                                       U32 xz_p,
                                       U32 xn_p,
                                       float& ha,
                                       float& hb,
                                       float2& ro,
                                       float2& zo,
                                       float2& no) {
                const float2 xr = unpack_bf16x2_gh200(xr_p);
                const float2 xz = unpack_bf16x2_gh200(xz_p);
                const float2 xn = unpack_bf16x2_gh200(xn_p);
                const float2 br2 = *reinterpret_cast<const float2*>(&s_br[off]);
                const float2 bz2 = *reinterpret_cast<const float2*>(&s_bz[off]);
                const float2 bn2 = *reinterpret_cast<const float2*>(&s_bn[off]);
                const float2 bhn2 = *reinterpret_cast<const float2*>(&s_bhn[off]);
                const float2 ur =
                    (t > 0) ? *reinterpret_cast<const float2*>(&sm.run.uh[g_idx][off]) : z2;
                const float2 uz =
                    (t > 0) ? *reinterpret_cast<const float2*>(&sm.run.uh[g_idx][kDim + off]) : z2;
                const float2 un = (t > 0)
                    ? *reinterpret_cast<const float2*>(&sm.run.uh[g_idx][2 * kDim + off])
                    : z2;
                ro = make_float2(
                    sigmoidf_fast(br2.x + xr.x + ur.x),
                    sigmoidf_fast(br2.y + xr.y + ur.y)
                );
                zo = make_float2(
                    sigmoidf_fast(bz2.x + xz.x + uz.x),
                    sigmoidf_fast(bz2.y + xz.y + uz.y)
                );
                no = make_float2(
                    tanhf(bn2.x + xn.x + ro.x * (bhn2.x + un.x)),
                    tanhf(bn2.y + xn.y + ro.y * (bhn2.y + un.y))
                );
                ha = fmaf(1.0F - zo.x, no.x, zo.x * ha);
                hb = fmaf(1.0F - zo.y, no.y, zo.y * hb);
            };

            float2 r_lo{};
            float2 z_lo{};
            float2 n_lo{};
            float2 r_hi{};
            float2 z_hi{};
            float2 n_hi{};
            step_pair(d4, xr_u.x, xz_u.x, xn_u.x, h0, h1, r_lo, z_lo, n_lo);
            step_pair(d4 + 2, xr_u.y, xz_u.y, xn_u.y, h2, h3, r_hi, z_hi, n_hi);

            *reinterpret_cast<uint2*>(&s_h_bf2[g_idx][lane * 2]) =
                make_uint2(pack_bf16x2_gh200(h0, h1), pack_bf16x2_gh200(h2, h3));

            const float4 hv = make_float4(h0, h1, h2, h3);
            if (save_cache) {
                const Sz tb = static_cast<Sz>(t) * b_sz + static_cast<Sz>(b_me);
                *reinterpret_cast<float4*>(v.cache_h + tb * kDim + d4) = hv;
                float* cg_dst = v.cache_gates + tb * k3;
                *reinterpret_cast<float4*>(cg_dst + d4) =
                    make_float4(r_lo.x, r_lo.y, r_hi.x, r_hi.y);
                *reinterpret_cast<float4*>(cg_dst + kDim + d4) =
                    make_float4(z_lo.x, z_lo.y, z_hi.x, z_hi.y);
                *reinterpret_cast<float4*>(cg_dst + 2 * kDim + d4) =
                    make_float4(n_lo.x, n_lo.y, n_hi.x, n_hi.y);
            }
            if (ev_dec != 0U) {
                const int face = static_cast<int>(ev_dec >> 4U);
                if (face < 34) {
                    const float inv_c = s_inv_cnt[g_idx][face];
                    const float4 sc =
                        make_float4(hv.x * inv_c, hv.y * inv_c, hv.z * inv_c, hv.w * inv_c);
                    auto* dst_sum = reinterpret_cast<float4*>(out_b + face * 2 * kDim);
                    const std::uint64_t bit = std::uint64_t{1U} << static_cast<unsigned int>(face);
                    if ((seen_face_mask & bit) == 0ULL) {
                        *dst_sum = sc;
                        seen_face_mask |= bit;
                    } else {
                        const float4 prev = *dst_sum;
                        *dst_sum =
                            make_float4(prev.x + sc.x, prev.y + sc.y, prev.z + sc.z, prev.w + sc.w);
                    }
                    if (t == static_cast<int>(s_last[g_idx][face])) {
                        *reinterpret_cast<float4*>(out_b + face * 2 * kDim + kDim) = hv;
                    }
                }
                if ((ev_dec & 2U) != 0U) {
                    const int rs = static_cast<int>((ev_dec >> 2U) & 3U);
                    const float4 cur =
                        *reinterpret_cast<const float4*>(&sm.run.seat_sum[g_idx][rs][d4]);
                    *reinterpret_cast<float4*>(&sm.run.seat_sum[g_idx][rs][d4]) =
                        make_float4(cur.x + hv.x, cur.y + hv.y, cur.z + hv.z, cur.w + hv.w);
                    if (t == static_cast<int>(s_last[g_idx][34 + rs])) {
                        *reinterpret_cast<float4*>(out_b + (34 + rs) * 2 * kDim + kDim) = hv;
                    }
                }
                tok38_sum = make_float4(
                    tok38_sum.x + hv.x,
                    tok38_sum.y + hv.y,
                    tok38_sum.z + hv.z,
                    tok38_sum.w + hv.w
                );
                if (t == last38) {
                    *reinterpret_cast<float4*>(out_b + 38 * 2 * kDim + kDim) = hv;
                }
            }
        } else {
            *reinterpret_cast<uint2*>(&s_h_bf2[g_idx][lane * 2]) = make_uint2(0U, 0U);
        }
        if (t + 1 < max_t) {
            __syncthreads();
        }
    }
    if (valid_b) {
#pragma unroll
        for (int rs = 0; rs < 4; ++rs) {
            if (s_cnt[g_idx][34 + rs] > 0) {
                const float inv_c = s_inv_cnt[g_idx][34 + rs];
                const float4 s4 = *reinterpret_cast<const float4*>(&sm.run.seat_sum[g_idx][rs][d4]);
                *reinterpret_cast<float4*>(out_b + (34 + rs) * 2 * kDim) =
                    make_float4(s4.x * inv_c, s4.y * inv_c, s4.z * inv_c, s4.w * inv_c);
            }
        }
        if (s_cnt[g_idx][38] > 0) {
            const float inv_c38 = s_inv_cnt[g_idx][38];
            *reinterpret_cast<float4*>(out_b + 38 * 2 * kDim) = make_float4(
                tok38_sum.x * inv_c38,
                tok38_sum.y * inv_c38,
                tok38_sum.z * inv_c38,
                tok38_sum.w * inv_c38
            );
        }
    }
}

template <int kRegKs>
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
        v72_event_gru_rec_fwd_gh200_kernel<kRegKs>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(fwd_dyn_smem_bytes<kRegKs>())
    );
    check_cuda(e_dyn, "v72_event_gru_rec_fwd_gh200_smem");
    const cudaError_t e_carve = cudaFuncSetAttribute(
        v72_event_gru_rec_fwd_gh200_kernel<kRegKs>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100
    );
    if (e_carve != cudaSuccess) {
        (void)cudaGetLastError();
    }
    if (e_dyn == cudaSuccess && e_carve == cudaSuccess) {
        done_mask.fetch_or(bit, std::memory_order_relaxed);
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

    const unsigned int grid_b = static_cast<unsigned int>(cfg.batch);
    v72_event_conv_fwd_gh200_kernel<<<grid_b, kDim, 0U, stream>>>(cfg, w, v, ws, wx_bf16);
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

    const unsigned int rec_blocks =
        static_cast<unsigned int>((cfg.batch + kGamesPerCta - 1) / kGamesPerCta);
    if (ptx::query_cur_is_hopper()) {
        ensure_event_gru_rec_fwd_smem_gh200<kFwdRegKsHopper>(stream);
        v72_event_gru_rec_fwd_gh200_kernel<kFwdRegKsHopper>
            <<<rec_blocks, kRecThreads, fwd_dyn_smem_bytes<kFwdRegKsHopper>(), stream>>>(
                cfg,
                w,
                v,
                ws
            );
    } else {
        ensure_event_gru_rec_fwd_smem_gh200<kFwdRegKsFallback>(stream);
        v72_event_gru_rec_fwd_gh200_kernel<kFwdRegKsFallback>
            <<<rec_blocks, kRecThreads, fwd_dyn_smem_bytes<kFwdRegKsFallback>(), stream>>>(
                cfg,
                w,
                v,
                ws
            );
    }
    check_cuda(cudaGetLastError(), "v72_event_gru_rec_fwd_gh200");
}

}  // namespace hydra3::v72::gh200
