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

}  // namespace hydra3::v72::gh200
