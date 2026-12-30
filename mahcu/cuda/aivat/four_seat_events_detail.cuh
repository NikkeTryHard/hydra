// Shared four-seat post-step scratch layout and kyoku/kan event helpers.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../fast_state.hpp"
#include "basic_detail.cuh"
#include "config_detail.cuh"
#include "mahcu/aivat.hpp"
#include "visible_detail.cuh"

namespace mahcu::aivat_detail {

struct alignas(16) Aivat4WarpSmem {
    u64 nonfur_cw[kPlayers];
    float base_u7d[kPlayers];
    float base_umr[kPlayers];
    float lev[kPlayers];
    float sh_val[kPlayers];
    float dr_val[kPlayers];
    float obs[kPlayers][4];
    u8 hero[kPlayers];
    u8 prev_n_kan[kPlayers];
};

static_assert(sizeof(Aivat4WarpSmem) % 16U == 0U, "Aivat4WarpSmem 16B alignment");

__device__ __forceinline__ void process_four_seat_kyoku_and_kan_events(
    fast::DeviceBatch batch,
    Tables tables,
    AivatLaneState* states_4b,
    int stride,
    Aivat4WarpSmem& sw,
    const fast::ColdMeta& cm,
    int g,
    int lane,
    int actor,
    int oya,
    int last_draw,
    int target,
    int n_kan_doras,
    u32 dm,
    u32 deal_key,
    u32 new_kyoku_mask,
    u32 new_kan_mask
) noexcept {
    const std::size_t stride_u = static_cast<std::size_t>(stride);
    const std::size_t g_u = static_cast<std::size_t>(g);

    // 1) Kyoku-start exact S_4 seat-permutation contrast (computed ONCE for all 4 seats).
    if (new_kyoku_mask != 0U) {
        float sh_val_seat = 0.0F;
        float dora_seat = 0.0F;
        if (lane < kPlayers) {
            u32 hm = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + lane)];
            u32 hp = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + lane)];
            u32 hs = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + lane)];
            u32 hz = batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + lane)];
            if (lane == actor && last_draw >= 0 && target < 0) {
                swar_sub_tile37(hm, hp, hs, hz, last_draw);
            }
            const int sh_init = shanten_swar_fast(tables, hm, hp, hs, hz);
            sh_val_seat = expf(-0.55F * static_cast<float>(sh_init));
            int dc = __popc((hz >> 21U) & 7U);
            const int d0 = static_cast<int>(cm.dora_indicators[0]);
            if (d0 >= 0) {
                dc += swar_face_cnt(hm, hp, hs, hz, dora_next_face(to_tile_type(d0)));
            }
            dora_seat = static_cast<float>(dc);
            sw.sh_val[lane] = sh_val_seat;
            sw.dr_val[lane] = dora_seat;
        }
        const float sh_all = __shfl_sync(kFullMask, sh_val_seat, 0) +
            __shfl_sync(kFullMask, sh_val_seat, 1) + __shfl_sync(kFullMask, sh_val_seat, 2) +
            __shfl_sync(kFullMask, sh_val_seat, 3);
        const float dr_all = __shfl_sync(kFullMask, dora_seat, 0) +
            __shfl_sync(kFullMask, dora_seat, 1) + __shfl_sync(kFullMask, dora_seat, 2) +
            __shfl_sync(kFullMask, dora_seat, 3);
        __syncwarp();
        if (lane < kPlayers && ((new_kyoku_mask >> static_cast<u32>(lane)) & 1U) != 0U) {
            const int hero_l = static_cast<int>(sw.hero[lane]);
            const float deal_mult = sw.lev[lane] * ((hero_l == oya) ? 1.25F : 1.0F);
            AivatLaneState& av_l = states_4b[static_cast<std::size_t>(lane) * stride_u + g_u];
            av_l.accum[kAivatDealShanten] += (0.25F * sh_all - sw.sh_val[hero_l]) * deal_mult;
            av_l.accum[kAivatDealDora] += (0.25F * dr_all - sw.dr_val[hero_l]) * deal_mult;
            av_l.last_deal_key = deal_key;
            av_l.last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
    }

    // 2) Kan-dora flip exact zero-mean control variate (shared unseen pool across all 4 seats).
    if (new_kan_mask != 0U) {
        int min_prev = kMaxDoraIndicators;
#pragma unroll
        for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
            if (((new_kan_mask >> static_cast<u32>(s_idx)) & 1U) != 0U) {
                const int pk = static_cast<int>(sw.prev_n_kan[s_idx]);
                if (pk < min_prev) {
                    min_prev = pk;
                }
            }
        }
        const int end_d =
            (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
        for (int kd = min_prev + 1; kd < end_d; ++kd) {
            const int cur_nd = kd + 1;
            const int obs_di = static_cast<int>(cm.dora_indicators[kd]);
            const int obs_f_k = (obs_di >= 0) ? to_tile_type(obs_di) : -1;
            auto pre_unseen_k = [&](int face_k) -> int {
                int u = 4 - compute_visible_face_cnt(batch, cm, g, dm, cur_nd, face_k);
                if (face_k == obs_f_k)
                    ++u;
                return (u > 0) ? u : 0;
            };
            auto diff_from_cnts = [](int hc, int tot) -> float {
                return static_cast<float>(hc) - static_cast<float>(tot - hc) * (1.0F / 3.0F);
            };
            const int u_k0 = pre_unseen_k(lane);
            const int df_k0 = dora_next_face(lane);
            const int c0_0 = player_full_face_cnt(batch, g, 0, df_k0);
            const int c0_1 = player_full_face_cnt(batch, g, 1, df_k0);
            const int c0_2 = player_full_face_cnt(batch, g, 2, df_k0);
            const int c0_3 = player_full_face_cnt(batch, g, 3, df_k0);
            const int c0_tot = c0_0 + c0_1 + c0_2 + c0_3;
            const float fk0 = static_cast<float>(u_k0);
            float num_h0 = fk0 * diff_from_cnts(c0_0, c0_tot);
            float num_h1 = fk0 * diff_from_cnts(c0_1, c0_tot);
            float num_h2 = fk0 * diff_from_cnts(c0_2, c0_tot);
            float num_h3 = fk0 * diff_from_cnts(c0_3, c0_tot);
            int u_loc = u_k0;
            if (lane < 2) {
                const int f2 = 32 + lane;
                const int u2 = pre_unseen_k(f2);
                u_loc += u2;
                const int df_k1 = dora_next_face(f2);
                const int c1_0 = player_full_face_cnt(batch, g, 0, df_k1);
                const int c1_1 = player_full_face_cnt(batch, g, 1, df_k1);
                const int c1_2 = player_full_face_cnt(batch, g, 2, df_k1);
                const int c1_3 = player_full_face_cnt(batch, g, 3, df_k1);
                const int c1_tot = c1_0 + c1_1 + c1_2 + c1_3;
                const float fk1 = static_cast<float>(u2);
                num_h0 += fk1 * diff_from_cnts(c1_0, c1_tot);
                num_h1 += fk1 * diff_from_cnts(c1_1, c1_tot);
                num_h2 += fk1 * diff_from_cnts(c1_2, c1_tot);
                num_h3 += fk1 * diff_from_cnts(c1_3, c1_tot);
            }
            const int tot_u = warp_sum_i32(u_loc);
            const float exp_h0 = warp_sum_f32(num_h0);
            const float exp_h1 = warp_sum_f32(num_h1);
            const float exp_h2 = warp_sum_f32(num_h2);
            const float exp_h3 = warp_sum_f32(num_h3);
            if (lane < kPlayers && tot_u > 0 && obs_f_k >= 0 &&
                ((new_kan_mask >> static_cast<u32>(lane)) & 1U) != 0U &&
                kd > static_cast<int>(sw.prev_n_kan[lane])) {
                const int hero_l = static_cast<int>(sw.hero[lane]);
                const float exp_num_l = (hero_l == 0)
                    ? exp_h0
                    : ((hero_l == 1) ? exp_h1 : ((hero_l == 2) ? exp_h2 : exp_h3));
                const float exp_v = exp_num_l / static_cast<float>(tot_u);
                const int obs_df = dora_next_face(obs_f_k);
                const int hc_o = player_full_face_cnt(batch, g, hero_l, obs_df);
                int oc_o = 0;
#pragma unroll
                for (int q = 0; q < kPlayers; ++q) {
                    if (q != hero_l) {
                        oc_o += player_full_face_cnt(batch, g, q, obs_df);
                    }
                }
                const float obs_v =
                    static_cast<float>(hc_o) - static_cast<float>(oc_o) * (1.0F / 3.0F);
                AivatLaneState& av_l = states_4b[static_cast<std::size_t>(lane) * stride_u + g_u];
                av_l.accum[kAivatKanDora] += (exp_v - obs_v) * sw.lev[lane];
            }
        }
        if (lane < kPlayers && ((new_kan_mask >> static_cast<u32>(lane)) & 1U) != 0U) {
            states_4b[static_cast<std::size_t>(lane) * stride_u + g_u].last_n_kan_doras =
                static_cast<u8>(n_kan_doras);
        }
    }
}

}  // namespace mahcu::aivat_detail
