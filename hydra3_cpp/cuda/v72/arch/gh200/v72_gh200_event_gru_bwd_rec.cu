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
#include "v72_gh200_event_gru_bwd_detail.cuh"

namespace hydra3::v72::gh200 {

// Persistent single-launch 16-game/CTA (8 warps = 2 adjacent length-sorted games/warp) BF16-MMA
// Event-GRU Backward + Prescan + CTA-reduced bias_acc: 128 CTAs at B=2048 = 0.97 single wave on
// 132 GH200 SMs! Keeps 100% of W_h[128, 384] pinned in 96 registers (0 dyn_wh SMEM reads!), reuses
// W_h across two N=8 m16n8k16 passes (games 0..7 and 8..15), shares warp bias accumulators across
// both games (-16 regs), writes 16x fewer bias_acc rows, and preserves STACK: 0!
__global__ void __launch_bounds__(kRecThreads, 1) v72_event_gru_rec_bwd_gh200_kernel(
    EventGruConfig cfg,
    EventGruWeights w,
    EventGruGradViews g,
    EventGruWorkspace ws,
    const Bf16* __restrict__ wh_bf16,
    const std::int32_t* __restrict__ len_perm
) {
    extern __shared__ uint4 dyn_smem_raw[];
    auto& sm = *reinterpret_cast<BwdDynSmem*>(dyn_smem_raw);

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
    const float4 z4 = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const uint4 zu4 = make_uint4(0U, 0U, 0U, 0U);

    if (tid < kDim) {
        sm.bhn[tid] = w.gru_bh[2 * kDim + tid];
    }

    int my_len_a = 0;
    if (valid_a) {
        const int lr = (g.event_lens != nullptr) ? __ldg(g.event_lens + b_me_a) : cfg.max_len;
        my_len_a = (lr < 0) ? 0 : ((lr > cfg.max_len) ? cfg.max_len : lr);
    }
    int my_len_b = 0;
    if (valid_b) {
        const int lr = (g.event_lens != nullptr) ? __ldg(g.event_lens + b_me_b) : cfg.max_len;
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
                encode_rec_ev_gh200(__ldg(g.events_u32 + ev_base_a + static_cast<Sz>(t)));
        }
    }
    if (valid_b) {
        const Sz ev_base_b = static_cast<Sz>(b_me_b) * ev_stride;
        for (int t = lane; t < my_len_b; t += 32) {
            sm.ev_dec[g_b][t] =
                encode_rec_ev_gh200(__ldg(g.events_u32 + ev_base_b + static_cast<Sz>(t)));
        }
    }
    __syncwarp();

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
    Bf16* xg_bf16 = reinterpret_cast<Bf16*>(ws.x_gates);
    Bf16* dph_bf16 = reinterpret_cast<Bf16*>(ws.d_pre_h);
    const Bf16* nh_bf16 = reinterpret_cast<const Bf16*>(ws.nh_or_dc2);

    bwd_zero_tail_gates_gh200(valid_a, b_me_a, my_len_a, cfg.max_len, b_sz, d4, xg_bf16, dph_bf16);
    bwd_zero_tail_gates_gh200(valid_b, b_me_b, my_len_b, cfg.max_len, b_sz, d4, xg_bf16, dph_bf16);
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

    const int max_t = sm.max_t;
    if (max_t <= 0) {
        if (warp < 4) {
            ptx::st_global_v4_u32(
                ws.bias_acc + (static_cast<Sz>(blockIdx.x) * 4U + static_cast<Sz>(warp)) * kDim +
                    d4,
                zu4
            );
        }
        return;
    }

    const float* dout_b_a =
        valid_a ? (g.d_out_tokens_2d + static_cast<Sz>(b_me_a) * kToks * 2U * kDim + d4) : nullptr;
    const float* dout_b_b =
        valid_b ? (g.d_out_tokens_2d + static_cast<Sz>(b_me_b) * kToks * 2U * kDim + d4) : nullptr;

    bwd_prefetch_step_gh200(
        sm,
        g,
        nh_bf16,
        b_sz,
        d4,
        g_a,
        valid_a,
        b_me_a,
        my_len_a,
        dout_b_a,
        max_t - 1
    );
    bwd_prefetch_step_gh200(
        sm,
        g,
        nh_bf16,
        b_sz,
        d4,
        g_b,
        valid_b,
        b_me_b,
        my_len_b,
        dout_b_b,
        max_t - 1
    );

    // Load 100% of W_h[128, 384] BF16 directly into 96 registers (0 dyn_wh SMEM reads!).
    U32 wt_reg[24][4];
    const int n_base = warp * 16;
    const U32* wh_u32_r0 =
        reinterpret_cast<const U32*>(wh_bf16 + static_cast<Sz>(n_base + gid) * k3);
    const U32* wh_u32_r1 =
        reinterpret_cast<const U32*>(wh_bf16 + static_cast<Sz>(n_base + gid + 8) * k3);
#pragma unroll
    for (int ks = 0; ks < 24; ++ks) {
        const int k2 = ks * 8 + tig;
        wt_reg[ks][0] = __ldg(wh_u32_r0 + k2);
        wt_reg[ks][1] = __ldg(wh_u32_r1 + k2);
        wt_reg[ks][2] = __ldg(wh_u32_r0 + k2 + 4);
        wt_reg[ks][3] = __ldg(wh_u32_r1 + k2 + 4);
    }

    bwd_preload_dm_gh200(sm, d4, g_a, valid_a, dout_b_a);
    bwd_preload_dm_gh200(sm, d4, g_b, valid_b, dout_b_b);

    const int last38_a = valid_a ? static_cast<int>(sm.last[g_a][38]) : -1;
    const int last38_b = valid_b ? static_cast<int>(sm.last[g_b][38]) : -1;

    float4 dh_a = z4;
    float4 dh_b = z4;
    float4 ba0 = z4;
    float4 ba1 = z4;
    float4 ba2 = z4;
    float4 ba3 = z4;
    const int u2_idx = lane * 2;

    for (int t = max_t - 1; t >= 0; --t) {
        const bool active_a = valid_a && (t < my_len_a);
        const bool active_b = valid_b && (t < my_len_b);
        const BwdStepCtx bctx{
            t,
            d4,
            u2_idx,
            b_sz,
            *reinterpret_cast<const float4*>(&sm.bhn[d4]),
            g.cache_gates,
            g.cache_h,
            nh_bf16,
            xg_bf16,
            dph_bf16
        };
        bwd_step_game_gh200(
            sm,
            bctx,
            g_a,
            active_a,
            b_me_a,
            dout_b_a,
            last38_a,
            dh_a,
            ba0,
            ba1,
            ba2,
            ba3
        );
        bwd_step_game_gh200(
            sm,
            bctx,
            g_b,
            active_b,
            b_me_b,
            dout_b_b,
            last38_b,
            dh_b,
            ba0,
            ba1,
            ba2,
            ba3
        );

        if (t > 0) {
            bwd_prefetch_step_gh200(
                sm,
                g,
                nh_bf16,
                b_sz,
                d4,
                g_a,
                valid_a,
                b_me_a,
                my_len_a,
                dout_b_a,
                t - 1
            );
            bwd_prefetch_step_gh200(
                sm,
                g,
                nh_bf16,
                b_sz,
                d4,
                g_b,
                valid_b,
                b_me_b,
                my_len_b,
                dout_b_b,
                t - 1
            );
            __syncthreads();

            float ca[4] = {0.0F, 0.0F, 0.0F, 0.0F};
            float cb[4] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
            for (int ks = 0; ks < 24; ++ks) {
                const int k2 = ks * 8 + tig;
                const U32 ba_lo = sm.dph_bf2[gid][k2];
                const U32 ba_hi = sm.dph_bf2[gid][k2 + 4];
                const U32 bb_lo = sm.dph_bf2[8 + gid][k2];
                const U32 bb_hi = sm.dph_bf2[8 + gid][k2 + 4];
                mma_m16n8k16_bf16_gh200(
                    ca[0],
                    ca[1],
                    ca[2],
                    ca[3],
                    wt_reg[ks][0],
                    wt_reg[ks][1],
                    wt_reg[ks][2],
                    wt_reg[ks][3],
                    ba_lo,
                    ba_hi
                );
                mma_m16n8k16_bf16_gh200(
                    cb[0],
                    cb[1],
                    cb[2],
                    cb[3],
                    wt_reg[ks][0],
                    wt_reg[ks][1],
                    wt_reg[ks][2],
                    wt_reg[ks][3],
                    bb_lo,
                    bb_hi
                );
            }
            const int b_row_a = tig * 2;  // 0, 2, 4, 6 (games 0..7)
            const int b_row_b = 8 + b_row_a;  // 8, 10, 12, 14 (games 8..15)
            const int n0 = n_base + gid;
            sm.dh_add[b_row_a][n0] = ca[0];
            sm.dh_add[b_row_a + 1][n0] = ca[1];
            sm.dh_add[b_row_a][n0 + 8] = ca[2];
            sm.dh_add[b_row_a + 1][n0 + 8] = ca[3];
            sm.dh_add[b_row_b][n0] = cb[0];
            sm.dh_add[b_row_b + 1][n0] = cb[1];
            sm.dh_add[b_row_b][n0 + 8] = cb[2];
            sm.dh_add[b_row_b + 1][n0 + 8] = cb[3];
            __syncthreads();

            if (active_a) {
                const float4 da = *reinterpret_cast<const float4*>(&sm.dh_add[g_a][d4]);
                dh_a.x += da.x;
                dh_a.y += da.y;
                dh_a.z += da.z;
                dh_a.w += da.w;
            }
            if (active_b) {
                const float4 db = *reinterpret_cast<const float4*>(&sm.dh_add[g_b][d4]);
                dh_b.x += db.x;
                dh_b.y += db.y;
                dh_b.z += db.z;
                dh_b.w += db.w;
            }
        }
    }

    // Reduce ba0..ba3 across the 8 warps in SMEM (reusing dead sm.dm_seat[0..7][0..3]) so
    // bias_acc holds 1 row per CTA (16x less HBM traffic than per-game bias_acc).
    __syncthreads();
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][0][d4]) = ba0;
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][1][d4]) = ba1;
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][2][d4]) = ba2;
    *reinterpret_cast<float4*>(&sm.dm_seat[warp][3][d4]) = ba3;
    __syncthreads();
    if (warp < 4) {
        float4 s = z4;
#pragma unroll
        for (int w_idx = 0; w_idx < kRecWarps; ++w_idx) {
            const float4 v4 = *reinterpret_cast<const float4*>(&sm.dm_seat[w_idx][warp][d4]);
            s.x += v4.x;
            s.y += v4.y;
            s.z += v4.z;
            s.w += v4.w;
        }
        st_global_f4_gh200(
            ws.bias_acc + (static_cast<Sz>(blockIdx.x) * 4U + static_cast<Sz>(warp)) * kDim + d4,
            s
        );
    }
}

}  // namespace hydra3::v72::gh200
