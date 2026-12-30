// Opt-in VR-3 AIVAT-28 extra-eight channel accumulation kernel and API.
#include <cuda_runtime.h>

#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "api_util.cuh"
#include "basic_detail.cuh"
#include "config_detail.cuh"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "v28_basic_detail.cuh"
#include "v28_mlp_detail.cuh"
#include "visible_detail.cuh"

namespace mahcu::aivat_detail {
namespace {

struct AivatV28Extra8KernelArgs {
    fast::DeviceBatch batch;
    Tables tables;
    const float* MAHCU_RESTRICT d_vgrp_weights;
    float* MAHCU_RESTRICT d_out;
    AivatV28LaneKey* MAHCU_RESTRICT d_lane_keys_opt;
    const u8* MAHCU_RESTRICT d_hero_seats_opt;
    const u8* MAHCU_RESTRICT d_valid_b_opt;
    float u4_per_seat[4][4];
    int out_stride;
    int out_channel_offset;
    int round_limit;
    int target_score;
    int sudden_death_rounds;
    u8 num_seats;
    u8 flags;
};

__global__ void __launch_bounds__(kBlockThreads, 2) aivat_v28_accumulate_extra8_kernel(
    AivatV28Extra8KernelArgs a
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
    if (g >= a.batch.games) {
        return;
    }

    const bool do_accum = (a.flags & kV28FlagAccumulate) != 0U;
    const bool valid = (a.d_valid_b_opt == nullptr) || (a.d_valid_b_opt[g] != 0U);
    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    const bool terminated = ((rp >> 28U) & 1U) != 0U;

    auto zero_out_if_overwrite = [&]() {
        if (do_accum) {
            return;
        }
        const std::size_t g_u = static_cast<std::size_t>(g);
        const std::size_t str_u = static_cast<std::size_t>(a.out_stride);
        const std::size_t off_u = static_cast<std::size_t>(a.out_channel_offset);
        if (a.num_seats == 1U) {
            if (lane < kAivatV28ExtraChannels) {
                a.d_out[g_u * str_u + off_u + static_cast<std::size_t>(lane)] = 0.0F;
            }
        } else {
            const int s_w = lane >> 3;
            const int c_w = lane & 7;
            const std::size_t gs_u = g_u * 4U + static_cast<std::size_t>(s_w);
            a.d_out[gs_u * str_u + off_u + static_cast<std::size_t>(c_w)] = 0.0F;
        }
    };

    if (!valid || terminated) {
        zero_out_if_overwrite();
        return;
    }

    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 dm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
    const fast::ColdMeta& cm = a.batch.cold[g];

    const int actor = static_cast<int>((f1 >> 8U) & 3U);
    const int oya = static_cast<int>((f1 >> 10U) & 3U);
    const int last_draw = static_cast<int>((f1 >> 15U) & 63U) - 1;
    const int target = static_cast<int>((f1 >> 21U) & 63U) - 1;
    const bool draw_next = ((f1 >> 27U) & 1U) != 0U;
    const bool is_haitei = ((f1 >> 30U) & 1U) != 0U;
    const int n_kan_doras = static_cast<int>((rp >> 24U) & 7U);
    const int n_dora =
        (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
    const u32 deal_key = (cm.deal << 8U) | (static_cast<u32>(cm.round) & 0xFFU);
    const u32 draw_key = ((cm.deal & 0xFFFFU) << 16U) | (rp & 0xFFFFU);

    bool new_kyoku = false;
    bool is_new_draw =
        (!draw_next) && (target < 0) && (last_draw >= 0) && (last_draw < kTileTypesWithRed);
    if (a.d_lane_keys_opt != nullptr) {
        const AivatV28LaneKey prev_k = a.d_lane_keys_opt[g];
        new_kyoku = (deal_key != prev_k.last_deal_key);
        is_new_draw = is_new_draw && (draw_key != prev_k.last_draw_key);
    }
    if (!new_kyoku && !is_new_draw) {
        zero_out_if_overwrite();
        return;
    }

    __shared__ AivatV28WarpSmem s_v28[kWarpsPerBlock];
    AivatV28WarpSmem& sw = s_v28[warp_in_blk];

    // Copy u4_per_seat via compile-time constant indices so ptxas emits direct param loads (STACK: 0).
    if (lane == 0) {
#pragma unroll
        for (int si = 0; si < kPlayers; ++si) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                sw.u4[si][ri] = a.u4_per_seat[si][ri];
            }
        }
    }
    sw.out_ch[lane >> 3][lane & 7] = 0.0F;
    if (lane < kPlayers) {
        sw.vshift_exp[lane] = 0.0F;
        sw.vshift_obs[lane] = 0.0F;
    }
    __syncwarp();

    const int round_i = static_cast<int>(cm.round);
    const int honba_i = cm.honba;
    const int kyotaku_i = static_cast<int>(cm.kyotaku);
    const Sc4 sc100{cm.score[0], cm.score[1], cm.score[2], cm.score[3]};
    const Sc4 sc_pts{cm.score[0] * 100, cm.score[1] * 100, cm.score[2] * 100, cm.score[3] * 100};
    const Sc4 iw_raw{
        static_cast<int>(cm.init_wind[0]),
        static_cast<int>(cm.init_wind[1]),
        static_cast<int>(cm.init_wind[2]),
        static_cast<int>(cm.init_wind[3])
    };
    const Sc4 iw4 = h3grp2_sanitize_iw_dev(iw_raw);

    // Compute Plackett-Luce baseline u4 utility + legacy 7d leverage (matching legacy 20ch).
    if (lane < kPlayers) {
        const Util3 bu = eval_score_util_gpu(sc100, iw4, round_i, oya, false, lane);
        Sc4 sc_hi = sc100;
        sc4_add(sc_hi, 0, (0 == lane) ? 80 : ((0 == oya) ? -40 : -20));
        sc4_add(sc_hi, 1, (1 == lane) ? 80 : ((1 == oya) ? -40 : -20));
        sc4_add(sc_hi, 2, (2 == lane) ? 80 : ((2 == oya) ? -40 : -20));
        sc4_add(sc_hi, 3, (3 == lane) ? 80 : ((3 == oya) ? -40 : -20));
        const Util3 hu = eval_score_util_gpu(sc_hi, iw4, round_i, oya, lane == oya, lane);
        sw.lev_pl[lane] = fminf(6.0F, fmaxf(0.25F, (hu.u7d - bu.u7d) * 0.04F));
        sw.base_pl[lane] = eval_score_util_u4_gpu(
            sc100,
            iw4,
            round_i,
            oya,
            false,
            lane,
            sw.u4[lane][0],
            sw.u4[lane][1],
            sw.u4[lane][2],
            sw.u4[lane][3]
        );
    }
    __syncwarp();

// Compute exact V_grp base utility + +-8000 pt finite-difference Jacobian leverage lev_vgrp[0..3]
// in a single non-unrolled loop so eval_vgrp_state_warp has minimal code/register footprint.
#pragma unroll 1
    for (int q = 0; q < 9; ++q) {
        Sc4 sc_q = sc_pts;
        int hb_q = honba_i;
        int ky_q = kyotaku_i;
        bool post_q = false;
        bool dc_q = false;
        if (q >= 1 && q <= 4) {
            const int s_q = q - 1;
            post_q = true;
            dc_q = (s_q == oya);
            hb_q = dc_q ? (honba_i + 1) : 0;
            ky_q = 0;
            sc4_add(sc_q, s_q, 8000);
            if (s_q == oya) {
                for (int p_q = 0; p_q < kPlayers; ++p_q) {
                    if (p_q != s_q) {
                        sc4_add(sc_q, p_q, (p_q == ((s_q + 1) & 3)) ? -2600 : -2700);
                    }
                }
            } else {
                for (int p_q = 0; p_q < kPlayers; ++p_q) {
                    if (p_q != s_q) {
                        sc4_add(sc_q, p_q, (p_q == oya) ? -4000 : -2000);
                    }
                }
            }
        } else if (q >= 5) {
            const int s_q = q - 5;
            post_q = true;
            dc_q = false;
            hb_q = 0;
            ky_q = 0;
            sc4_add(sc_q, s_q, -8000);
            for (int p_q = 0; p_q < kPlayers; ++p_q) {
                if (p_q != s_q) {
                    sc4_add(sc_q, p_q, (p_q == ((s_q + 1) & 3)) ? 2600 : 2700);
                }
            }
        }
        float u0_q = 0.0F;
        float u1_q = 0.0F;
        float u2_q = 0.0F;
        float u3_q = 0.0F;
        eval_vgrp_state_warp(
            a.d_vgrp_weights,
            sc_q,
            iw4,
            oya,
            round_i,
            hb_q,
            ky_q,
            post_q,
            dc_q,
            a.round_limit,
            a.target_score,
            a.sudden_death_rounds,
            a.flags,
            false,
            sw,
            lane,
            u0_q,
            u1_q,
            u2_q,
            u3_q
        );
        if (lane == 0) {
            if (q == 0) {
                sw.base_vgrp[0] = u0_q;
                sw.base_vgrp[1] = u1_q;
                sw.base_vgrp[2] = u2_q;
                sw.base_vgrp[3] = u3_q;
            } else if (q <= 4) {
                const int s_q = q - 1;
                sw.v_plus[s_q] =
                    (s_q == 0) ? u0_q : ((s_q == 1) ? u1_q : ((s_q == 2) ? u2_q : u3_q));
            } else {
                const int s_q = q - 5;
                const float vm =
                    (s_q == 0) ? u0_q : ((s_q == 1) ? u1_q : ((s_q == 2) ? u2_q : u3_q));
                const float diff = sw.v_plus[s_q] - vm;
                const float half_d = (diff > 0.0F) ? (0.5F * diff) : 0.0F;
                const float u_span = fmaxf(1.0e-4F, sw.u4[s_q][0] - sw.u4[s_q][3]);
                sw.lev_vgrp[s_q] = fminf(8.0F, fmaxf(0.25F, half_d * (9.0F / u_span)));
            }
        }
    }
    __syncwarp();

    const int pw_h = round_i / 4;
    const int pw_tile = 27 + (pw_h & 3);

    // 1) Kyoku-start exact S_4 opening-deal ukeire contrast + VGRP leverage shift (DealUkeire, VgrpShift)
    if (new_kyoku) {
#pragma unroll 1
        for (int p_s = 0; p_s < kPlayers; ++p_s) {
            u32 hm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + p_s)];
            u32 hp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + p_s)];
            u32 hs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + p_s)];
            u32 hz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + p_s)];
            if (p_s == actor && last_draw >= 0 && target < 0) {
                swar_sub_tile37(hm, hp, hs, hz, last_draw);
            }
            int sh_init = 0;
            int yk_pairs = 0;
            if (lane == 0) {
                sh_init = shanten_swar_fast(a.tables, hm, hp, hs, hz);
                const int sw_p = 27 + (static_cast<int>(cm.seat_wind[p_s]) & 3);
                yk_pairs = (swar_face_cnt(hm, hp, hs, hz, 31) >= 2 ? 1 : 0) +
                    (swar_face_cnt(hm, hp, hs, hz, 32) >= 2 ? 1 : 0) +
                    (swar_face_cnt(hm, hp, hs, hz, 33) >= 2 ? 1 : 0) +
                    (swar_face_cnt(hm, hp, hs, hz, pw_tile) >= 2 ? 1 : 0);
                if (swar_face_cnt(hm, hp, hs, hz, sw_p) >= 2) {
                    ++yk_pairs;
                }
            }
            sh_init = __shfl_sync(kFullMask, sh_init, 0);
            int uk_loc = 0;
            if (sh_init > 0) {
                auto chk_uk = [&](int f_u) {
                    const int c_u = swar_face_cnt(hm, hp, hs, hz, f_u);
                    if (c_u < 4) {
                        u32 tm = hm;
                        u32 tp = hp;
                        u32 ts = hs;
                        u32 tz = hz;
                        swar_add_face(tm, tp, ts, tz, f_u, 1);
                        if (shanten_swar_fast(a.tables, tm, tp, ts, tz) < sh_init) {
                            uk_loc += (4 - c_u);
                        }
                    }
                };
                chk_uk(lane);
                if (lane < 2) {
                    chk_uk(32 + lane);
                }
            }
            const int uk13 = warp_sum_i32(uk_loc);
            if (lane == 0) {
                sw.sh_val[p_s] = expf(-0.55F * static_cast<float>(sh_init));
                sw.uk_val[p_s] =
                    log1pf(static_cast<float>(uk13)) + 0.35F * static_cast<float>(yk_pairs);
            }
        }
        __syncwarp();
        if (lane < kPlayers) {
            const float sh_all = sw.sh_val[0] + sw.sh_val[1] + sw.sh_val[2] + sw.sh_val[3];
            const float uk_all = sw.uk_val[0] + sw.uk_val[1] + sw.uk_val[2] + sw.uk_val[3];
            const float oya_m = (lane == oya) ? 1.25F : 1.0F;
            sw.out_ch[lane][kAivatV28DealUkeire] +=
                (0.25F * uk_all - sw.uk_val[lane]) * sw.lev_vgrp[lane] * oya_m;
            sw.out_ch[lane][kAivatV28VgrpShift] +=
                (0.25F * sh_all - sw.sh_val[lane]) * (sw.lev_vgrp[lane] - sw.lev_pl[lane]) * oya_m;
        }
        __syncwarp();
    }

    // 2) Post-draw VR-3 extra channels (strictly zero-mean over exact 37-tile unseen pool U_k!)
    if (is_new_draw) {
        const bool use_red = (a.flags & kV28FlagUseRed) != 0U;
        const int obs_f = to_tile_type(last_draw);
        u32 ahm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + actor)];
        u32 ahp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + actor)];
        u32 ahs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + actor)];
        u32 ahz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + actor)];
        swar_sub_tile37(ahm, ahp, ahs, ahz, last_draw);

        const int vis0 = compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, lane);
        const int up0 = (4 - vis0 > 0) ? (4 - vis0) : 0;
        const int u0 = up0 + ((lane == obs_f) ? 1 : 0);
        int u1 = 0;
        if (lane < 2) {
            const int f2 = 32 + lane;
            const int vis1 = compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, f2);
            const int up1 = (4 - vis1 > 0) ? (4 - vis1) : 0;
            u1 = up1 + ((f2 == obs_f) ? 1 : 0);
        }
        sw.uface[lane] = static_cast<u8>(u0);
        if (lane < 2) {
            sw.uface[32 + lane] = static_cast<u8>(u1);
        }
        const u32 seen_red_mask =
            use_red ? compute_seen_red_mask_warp(a.batch, cm, g, dm, n_dora, lane) : 0U;
        const int up_4 = __shfl_sync(kFullMask, up0, 4);
        const int up_13 = __shfl_sync(kFullMask, up0, 13);
        const int up_22 = __shfl_sync(kFullMask, up0, 22);
        const int n_unseen = warp_sum_i32(u0 + u1);
        __syncwarp();
        if (n_unseen > 0) {
            const float inv_n = 1.0F / static_cast<float>(n_unseen);
            int sh0 = 0;
            int actor_dora_pre = 0;
            u32 actor_meld_flags = 0U;
            if (lane == 0) {
                sh0 = shanten_swar_fast(a.tables, ahm, ahp, ahs, ahz);
                actor_dora_pre = __popc((ahz >> 21U) & 7U);
                const int amc0 = static_cast<int>((ahz >> 24U) & 7U);
                const int sw_a0 = 27 + (static_cast<int>(cm.seat_wind[actor]) & 3);
                for (int m_i = 0; m_i < amc0 && m_i < kMaxMelds; ++m_i) {
                    const u16 mw = a.batch.melds[fast::aosoa_idx(g, 16, actor * 4 + m_i)];
                    if (meld_is_empty(mw)) {
                        continue;
                    }
                    if (meld_contains_red(mw)) {
                        ++actor_dora_pre;
                    }
                    const int tgt = meld_target_type(mw);
                    if (meld_is_chi(mw)) {
                        const int lo = tgt - chi_index(meld_action(mw));
                        actor_meld_flags |= 1U << static_cast<u32>(lo / 9);
                        if ((lo % 9) == 0 || (lo % 9) == 6) {
                            actor_meld_flags |= 8U;
                        }
                    } else if (tgt < 27) {
                        actor_meld_flags |= 1U << static_cast<u32>(tgt / 9);
                        if ((tgt % 9) == 0 || (tgt % 9) == 8) {
                            actor_meld_flags |= 8U;
                        }
                    } else {
                        actor_meld_flags |= 8U;
                        if (tgt >= 31 || tgt == pw_tile || tgt == sw_a0) {
                            actor_meld_flags |= 16U;
                        }
                    }
                }
                for (int d_i = 0; d_i < n_dora && d_i < kMaxDoraIndicators; ++d_i) {
                    const int di = static_cast<int>(cm.dora_indicators[d_i]);
                    if (di >= 0) {
                        const int df = dora_next_face(to_tile_type(di));
                        actor_dora_pre += swar_face_cnt(ahm, ahp, ahs, ahz, df) +
                            player_meld_face_cnt(a.batch, g, actor, ahz, df);
                    }
                }
            }
            sh0 = __shfl_sync(kFullMask, sh0, 0);
            actor_dora_pre = __shfl_sync(kFullMask, actor_dora_pre, 0);
            actor_meld_flags = __shfl_sync(kFullMask, actor_meld_flags, 0);

            const int amc = static_cast<int>((ahz >> 24U) & 7U);
            const bool actor_closed = ((f0 >> static_cast<u32>(24 + actor)) & 1U) != 0U;
            const bool actor_rii = ((f0 >> static_cast<u32>(actor)) & 1U) != 0U;
            const int sw_actor_h = static_cast<int>(cm.seat_wind[actor]) & 3;
            const int sw_tile = 27 + sw_actor_h;
            const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
            const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
            const int rem_wall = (next_ix > last_ix) ? (next_ix - last_ix) : 0;
            const float wall_w = fminf(1.25F, 0.35F + 0.015F * static_cast<float>(rem_wall));
            const float actor_val_w =
                (1.0F + 0.25F * fminf(4.0F, static_cast<float>(actor_dora_pre)) +
                 (actor_closed ? 0.30F : 0.0F)) *
                ((actor == oya) ? 1.35F : 1.0F) * wall_w;
            const float actor_val_w_all = (sh0 >= 1) ? actor_val_w
                                                     : ((1.0F + (actor_closed ? 0.30F : 0.0F)) *
                                                        ((actor == oya) ? 1.35F : 1.0F) * wall_w);

            const u32 hi_mw =
                a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHiMasksAndYaku)];
            auto seat_cw_mask = [&](int p_seat) -> u64 {
                const u64 lo = static_cast<u64>(
                    a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + p_seat)]
                );
                const u64 hi = static_cast<u64>((hi_mw >> static_cast<u32>(p_seat * 2)) & 3U);
                return lo | (hi << 32U);
            };
            const u64 actor_cw = seat_cw_mask(actor);
            u64 opp_nonfur_cw = 0ULL;
#pragma unroll
            for (int q = 0; q < kPlayers; ++q) {
                u64 q_nf = 0ULL;
                if (q != actor) {
                    const u64 qcw = seat_cw_mask(q);
                    if (qcw != 0ULL) {
                        const bool q_fur = (((f0 >> static_cast<u32>(16 + q)) & 1U) != 0U) ||
                            (((f0 >> static_cast<u32>(20 + q)) & 1U) != 0U);
                        if (!q_fur) {
                            opp_nonfur_cw |= qcw;
                            q_nf = qcw;
                        }
                    }
                }
                if (lane == 0) {
                    sw.nonfur_cw[q] = q_nf;
                }
            }
            __syncwarp();

            // C1) Red-5 draw luck over exact 37-tile unseen pool U_k
            float base_d_red5 = 0.0F;
            if (use_red) {
                const u32 unseen_red = 7U & ~seen_red_mask;
                const bool obs_is_red = (last_draw >= kTileTypes);
                const int r_unseen = (((unseen_red & 1U) != 0U && up_4 > 0) ? 1 : 0) +
                    (((unseen_red & 2U) != 0U && up_13 > 0) ? 1 : 0) +
                    (((unseen_red & 4U) != 0U && up_22 > 0) ? 1 : 0) + (obs_is_red ? 1 : 0);
                if (r_unseen > 0 || obs_is_red) {
                    base_d_red5 =
                        (static_cast<float>(r_unseen) * inv_n - (obs_is_red ? 1.0F : 0.0F)) *
                        actor_val_w_all;
                }
            }

            // C2 + C3 + shanten-imp (for VgrpShift leverage delta): single warp sweep over 34 faces
            float exp_imp = 0.0F;
            float obs_imp = 0.0F;
            float exp_dk = 0.0F;
            float obs_dk = 0.0F;
            float exp_uk = 0.0F;
            float obs_uk = 0.0F;
            float exp_ww = 0.0F;
            float obs_ww = 0.0F;

            int base_waits = 0;
            if (sh0 == 0 && !actor_rii) {
                u64 cw_scan = actor_cw;
                while (cw_scan != 0ULL) {
                    const int wf = fast::ctz64(cw_scan);
                    cw_scan &= cw_scan - 1ULL;
                    base_waits += static_cast<int>(sw.uface[wf]);
                }
            }

            auto eval_face_extra = [&](int f_cur, int u_cnt) {
                if (u_cnt <= 0 && f_cur != obs_f) {
                    return;
                }
                const float pf = static_cast<float>(u_cnt) * inv_n;
                const bool is_obs = (f_cur == obs_f);
                const int pc = swar_face_cnt(ahm, ahp, ahs, ahz, f_cur);

                bool improves = false;
                if (sh0 >= 1 && pc < 4) {
                    u32 tm = ahm;
                    u32 tp = ahp;
                    u32 ts = ahs;
                    u32 tz = ahz;
                    swar_add_face(tm, tp, ts, tz, f_cur, 1);
                    if (shanten_swar_fast(a.tables, tm, tp, ts, tz) < sh0) {
                        improves = true;
                        float w_imp =
                            1.0F + 0.45F * static_cast<float>(omote_dora_mult(cm, n_dora, f_cur));
                        if (sh0 == 1) {
                            const bool has_th = ((actor_meld_flags & 8U) != 0U) ||
                                ((tz & 0x001FFFFFU) != 0U) || ((tm & 0x07000007U) != 0U) ||
                                ((tp & 0x07000007U) != 0U) || ((ts & 0x07000007U) != 0U);
                            if (!has_th) {
                                w_imp += 0.25F;
                            }
                            const u32 sm = (actor_meld_flags & 7U) |
                                (((tm & 0x07FFFFFFU) != 0U) ? 1U : 0U) |
                                (((tp & 0x07FFFFFFU) != 0U) ? 2U : 0U) |
                                (((ts & 0x07FFFFFFU) != 0U) ? 4U : 0U);
                            if (__popc(sm) == 1) {
                                w_imp +=
                                    (((tz & 0x001FFFFFU) == 0U && (actor_meld_flags & 8U) == 0U)
                                         ? 0.90F
                                         : 0.55F);
                            }
                            const bool yk = ((actor_meld_flags & 16U) != 0U) ||
                                (((tz >> 12U) & 7U) >= 3U) || (((tz >> 15U) & 7U) >= 3U) ||
                                (((tz >> 18U) & 7U) >= 3U) ||
                                (((tz >> static_cast<u32>(pw_h * 3)) & 7U) >= 3U) ||
                                (((tz >> static_cast<u32>(sw_actor_h * 3)) & 7U) >= 3U);
                            if (yk) {
                                w_imp += 0.30F;
                            }
                            if (f_cur < 27) {
                                const int rk_f = f_cur % 9;
                                if (rk_f >= 2 && rk_f <= 6) {
                                    w_imp += 0.10F;
                                }
                            }
                        }
                        if (u_cnt > 0) {
                            exp_imp += pf * w_imp;
                        }
                        if (is_obs) {
                            obs_imp += w_imp;
                        }
                    }
                }

                // C2) Shanten-neutral omote dora keep
                const bool is_sh_neutral = (sh0 >= 1)
                    ? (!improves)
                    : (((actor_cw >> static_cast<u32>(f_cur)) & 1ULL) == 0ULL);
                if (is_sh_neutral) {
                    const int om = omote_dora_mult(cm, n_dora, f_cur);
                    if (om > 0) {
                        const float wf = static_cast<float>(om);
                        if (u_cnt > 0) {
                            exp_dk += pf * wf;
                        }
                        if (is_obs) {
                            obs_dk += wf;
                        }
                    }
                }

                // C3) Shanten-neutral ukeire / shape connectivity upgrade (sh0 >= 1)
                if (sh0 >= 1 && !improves && pc < 4) {
                    float sc = 0.0F;
                    if (f_cur < 27) {
                        const int r = f_cur % 9;
                        if (r >= 1 && swar_face_cnt(ahm, ahp, ahs, ahz, f_cur - 1) > 0) {
                            const int ext = ((r >= 2) ? static_cast<int>(sw.uface[f_cur - 2]) : 0) +
                                ((r <= 7) ? static_cast<int>(sw.uface[f_cur + 1]) : 0);
                            sc += static_cast<float>(ext) * ((r >= 2 && r <= 7) ? 0.12F : 0.05F);
                        }
                        if (r <= 7 && swar_face_cnt(ahm, ahp, ahs, ahz, f_cur + 1) > 0) {
                            const int ext = ((r >= 1) ? static_cast<int>(sw.uface[f_cur - 1]) : 0) +
                                ((r <= 6) ? static_cast<int>(sw.uface[f_cur + 2]) : 0);
                            sc += static_cast<float>(ext) * ((r >= 1 && r <= 6) ? 0.12F : 0.05F);
                        }
                        if (r >= 2 && swar_face_cnt(ahm, ahp, ahs, ahz, f_cur - 2) > 0 &&
                            swar_face_cnt(ahm, ahp, ahs, ahz, f_cur - 1) == 0) {
                            sc += static_cast<float>(sw.uface[f_cur - 1]) * 0.06F;
                        }
                        if (r <= 6 && swar_face_cnt(ahm, ahp, ahs, ahz, f_cur + 2) > 0 &&
                            swar_face_cnt(ahm, ahp, ahs, ahz, f_cur + 1) == 0) {
                            sc += static_cast<float>(sw.uface[f_cur + 1]) * 0.06F;
                        }
                        if (pc == 1 || pc == 2) {
                            const int rem_c = u_cnt - 1;
                            if (rem_c > 0) {
                                sc += static_cast<float>(rem_c) * 0.08F;
                            }
                        }
                        if (sc > 2.5F) {
                            sc = 2.5F;
                        }
                    } else if (pc == 1 || pc == 2) {
                        const int rem_c = u_cnt - 1;
                        if (rem_c > 0) {
                            const bool is_yk =
                                (f_cur >= 31) || (f_cur == pw_tile) || (f_cur == sw_tile);
                            sc = static_cast<float>(rem_c) * (is_yk ? 0.25F : 0.10F);
                        }
                    }
                    if (sc > 0.0F) {
                        if (u_cnt > 0) {
                            exp_uk += pf * sc;
                        }
                        if (is_obs) {
                            obs_uk += sc;
                        }
                    }
                }

                // C4) Tenpai wait-width upgrade on non-winning draw (sh0 == 0 && !actor_rii)
                if (sh0 == 0 && !actor_rii && pc < 4 &&
                    (((actor_cw >> static_cast<u32>(f_cur)) & 1ULL) == 0ULL)) {
                    const int best_w = compute_tenpai_best_wait_width_gpu(
                        a.tables,
                        ahm,
                        ahp,
                        ahs,
                        ahz,
                        amc,
                        sw.uface,
                        f_cur
                    );
                    const int gain = best_w - base_waits;
                    if (gain > 0) {
                        const float phi = static_cast<float>(gain) * 0.25F;
                        if (u_cnt > 0) {
                            exp_ww += pf * phi;
                        }
                        if (is_obs) {
                            obs_ww += phi;
                        }
                    }
                }
            };

#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                if (pass == 1 && lane >= 2) {
                    break;
                }
                eval_face_extra((pass == 0) ? lane : (32 + lane), (pass == 0) ? u0 : u1);
            }

            const float base_d_imp =
                (sh0 >= 1) ? (warp_sum_f32(exp_imp - obs_imp) * actor_val_w) : 0.0F;
            const float base_d_dora_keep = warp_sum_f32(exp_dk - obs_dk) * actor_val_w_all;
            const float base_d_ukeire =
                (sh0 >= 1) ? (warp_sum_f32(exp_uk - obs_uk) * actor_val_w_all) : 0.0F;
            const float base_d_wait_w =
                (sh0 == 0 && !actor_rii) ? (warp_sum_f32(exp_ww - obs_ww) * actor_val_w_all) : 0.0F;

            // C5) Defensive genbutsu & suji/dead-honor replenishment vs active Riichi opponents
            float base_d_safe = 0.0F;
            float base_d_suji = 0.0F;
            if (!actor_rii) {
                u32 rii_opp_bits = 0U;
#pragma unroll
                for (int o_i = 0; o_i < 3; ++o_i) {
                    const int op = (actor + 1 + o_i) & 3;
                    if (((f0 >> static_cast<u32>(op)) & 1U) != 0U) {
                        rii_opp_bits |= 1U << static_cast<u32>(o_i);
                    }
                }
                if (rii_opp_bits != 0U) {
                    if (lane < kPlayers) {
                        const int dc_p = static_cast<int>((dm >> static_cast<u32>(lane * 5)) & 31U);
                        u64 odisc = 0ULL;
                        int rslot = 999;
                        for (int ri_i = 0; ri_i < dc_p && ri_i < kMaxRiverTiles; ++ri_i) {
                            const u16 rv = a.batch.river[fast::aosoa_idx(g, 96, lane * 24 + ri_i)];
                            const int rt = river_tile(rv);
                            if (rt >= 0 && rt < kTileTypesWithRed) {
                                odisc |= 1ULL << static_cast<u32>(to_tile_type(rt));
                            }
                            if (river_is_riichi(rv) && rslot == 999) {
                                rslot = ri_i;
                            }
                        }
                        sw.own_disc[lane] = odisc;
                        sw.rii_slot[lane] = rslot;
                    }
                    __syncwarp();
                    if (lane < 3) {
                        const int op = (actor + 1 + lane) & 3;
                        u64 gmask = sw.own_disc[op];
                        if ((((f0 >> static_cast<u32>(op)) & 1U) != 0U) &&
                            (sw.rii_slot[op] < 999)) {
                            const int op_off = (op - oya + 4) & 3;
                            for (int p_i = 0; p_i < kPlayers; ++p_i) {
                                if (p_i == op) {
                                    continue;
                                }
                                const int p_off = (p_i - oya + 4) & 3;
                                const int start =
                                    (p_off > op_off) ? sw.rii_slot[op] : (sw.rii_slot[op] + 1);
                                const int dc_p =
                                    static_cast<int>((dm >> static_cast<u32>(p_i * 5)) & 31U);
                                for (int ri_i = start; ri_i < dc_p && ri_i < kMaxRiverTiles;
                                     ++ri_i) {
                                    const int rt = river_tile(
                                        a.batch.river[fast::aosoa_idx(g, 96, p_i * 24 + ri_i)]
                                    );
                                    if (rt >= 0 && rt < kTileTypesWithRed) {
                                        gmask |= 1ULL << static_cast<u32>(to_tile_type(rt));
                                    }
                                }
                            }
                        }
                        sw.genb[lane] = gmask;
                    }
                    __syncwarp();

                    u64 genb_all = (1ULL << 34U) - 1ULL;
#pragma unroll
                    for (int o_i = 0; o_i < 3; ++o_i) {
                        if (((rii_opp_bits >> static_cast<u32>(o_i)) & 1U) != 0U) {
                            genb_all &= sw.genb[o_i];
                        }
                    }
                    int genb_hand_loc = (((genb_all >> static_cast<u32>(lane)) & 1ULL) != 0ULL)
                        ? swar_face_cnt(ahm, ahp, ahs, ahz, lane)
                        : 0;
                    if (lane < 2) {
                        const int f2 = 32 + lane;
                        if (((genb_all >> static_cast<u32>(f2)) & 1ULL) != 0ULL) {
                            genb_hand_loc += swar_face_cnt(ahm, ahp, ahs, ahz, f2);
                        }
                    }
                    const int n_genb_in_hand = warp_sum_i32(genb_hand_loc);
                    const float inv_safe_denom = 1.0F / (1.0F + static_cast<float>(n_genb_in_hand));

                    float exp_sf = 0.0F;
                    float obs_sf = 0.0F;
                    float exp_sj = 0.0F;
                    float obs_sj = 0.0F;
                    auto eval_safe_face = [&](int f_s, int u_cnt) {
                        if (u_cnt <= 0 && f_s != obs_f) {
                            return;
                        }
                        const u64 fbit = 1ULL << static_cast<u32>(f_s);
                        if ((genb_all & fbit) != 0ULL) {
                            if (u_cnt > 0) {
                                exp_sf += static_cast<float>(u_cnt) * inv_n;
                            }
                            if (f_s == obs_f) {
                                obs_sf += 1.0F;
                            }
                        } else {
                            bool semi_safe = false;
                            if (f_s >= 27) {
                                semi_safe = (u_cnt <= 1);
                            } else {
                                semi_safe = true;
#pragma unroll
                                for (int o_i = 0; o_i < 3; ++o_i) {
                                    if (((rii_opp_bits >> static_cast<u32>(o_i)) & 1U) != 0U) {
                                        if (((sw.genb[o_i] & fbit) == 0ULL) &&
                                            !is_suji_to_mask_dev(sw.genb[o_i], f_s)) {
                                            semi_safe = false;
                                        }
                                    }
                                }
                            }
                            if (semi_safe) {
                                if (u_cnt > 0) {
                                    exp_sj += static_cast<float>(u_cnt) * inv_n;
                                }
                                if (f_s == obs_f) {
                                    obs_sj += 1.0F;
                                }
                            }
                        }
                    };
#pragma unroll 1
                    for (int pass = 0; pass < 2; ++pass) {
                        if (pass == 1 && lane >= 2) {
                            break;
                        }
                        eval_safe_face((pass == 0) ? lane : (32 + lane), (pass == 0) ? u0 : u1);
                    }
                    base_d_safe = warp_sum_f32(exp_sf - obs_sf) * inv_safe_denom;
                    base_d_suji = warp_sum_f32(exp_sj - obs_sj) * inv_safe_denom;
                }
            }

            // C6) Exact zero-mean H3GRP2 V_grp vs Plackett-Luce post-win baseline shift
            if (a.d_vgrp_weights != nullptr) {
                const u64 unseen_lo =
                    static_cast<u64>(__ballot_sync(kFullMask, (u0 > 0) || (lane == obs_f)));
                const u64 unseen_hi = static_cast<u64>(
                    __ballot_sync(kFullMask, (lane < 2) && ((u1 > 0) || ((32 + lane) == obs_f))) &
                    3U
                );
                const u64 unseen_or_obs = unseen_lo | (unseen_hi << 32U);
                u64 win_cand_mask =
                    (((sh0 == 0) ? actor_cw : 0ULL) | opp_nonfur_cw) & unseen_or_obs;
#pragma unroll 1
                while (win_cand_mask != 0ULL) {
                    const int f_w = fast::ctz64(win_cand_mask);
                    win_cand_mask &= win_cand_mask - 1ULL;
                    const int u_w = static_cast<int>(sw.uface[f_w]);
                    const float pf_w = static_cast<float>(u_w) * inv_n;
                    const bool is_obs_w = (f_w == obs_f);
                    const bool is_ts_w =
                        (sh0 == 0) && (((actor_cw >> static_cast<u32>(f_w)) & 1ULL) != 0ULL);

                    u32 ronners_mask = 0U;
                    int first_ron_q = -1;
                    if (!is_ts_w) {
#pragma unroll
                        for (int off_r = 1; off_r <= 3; ++off_r) {
                            const int q_r = (actor + off_r) & 3;
                            if (((sw.nonfur_cw[q_r] >> static_cast<u32>(f_w)) & 1ULL) != 0ULL) {
                                ronners_mask |= 1U << static_cast<u32>(q_r);
                                if (first_ron_q < 0) {
                                    first_ron_q = q_r;
                                }
                            }
                        }
                    }

                    const int n_iter = is_ts_w ? 1 : 3;
#pragma unroll 1
                    for (int it = 0; it < n_iter; ++it) {
                        const int score_p = is_ts_w ? actor : ((actor + 1 + it) & 3);
                        if (!is_ts_w &&
                            (((ronners_mask >> static_cast<u32>(score_p)) & 1U) == 0U)) {
                            continue;
                        }
                        int bp = 0;
                        if (lane == 0) {
                            const u32 shm = is_ts_w ? ahm
                                                    : a.batch.hot[fast::aosoa_idx(
                                                          g,
                                                          fast::kHotWords,
                                                          fast::kHandM0 + score_p
                                                      )];
                            const u32 shp = is_ts_w ? ahp
                                                    : a.batch.hot[fast::aosoa_idx(
                                                          g,
                                                          fast::kHotWords,
                                                          fast::kHandP0 + score_p
                                                      )];
                            const u32 shs = is_ts_w ? ahs
                                                    : a.batch.hot[fast::aosoa_idx(
                                                          g,
                                                          fast::kHotWords,
                                                          fast::kHandS0 + score_p
                                                      )];
                            const u32 shz = is_ts_w ? ahz
                                                    : a.batch.hot[fast::aosoa_idx(
                                                          g,
                                                          fast::kHotWords,
                                                          fast::kHandZ0 + score_p
                                                      )];
                            const bool sr = ((f0 >> static_cast<u32>(score_p)) & 1U) != 0U;
                            const bool sdr = ((f0 >> static_cast<u32>(8 + score_p)) & 1U) != 0U;
                            const bool sip = ((f0 >> static_cast<u32>(12 + score_p)) & 1U) != 0U;
                            bp = exact_swar_yaku_bp_no_ura(
                                a.batch,
                                a.tables,
                                cm,
                                g,
                                score_p,
                                shm,
                                shp,
                                shs,
                                shz,
                                f_w,
                                is_ts_w,
                                n_dora,
                                sr,
                                sdr,
                                sip,
                                is_haitei
                            );
                        }
                        bp = __shfl_sync(kFullMask, bp, 0);
                        if (bp <= 0) {
                            continue;
                        }
                        const Sc4 sc_w100 =
                            apply_win_sc100(sc100, score_p, actor, oya, honba_i, kyotaku_i, bp);
                        const Sc4 sc_wpts{
                            sc_w100.v0 * 100,
                            sc_w100.v1 * 100,
                            sc_w100.v2 * 100,
                            sc_w100.v3 * 100
                        };
                        const bool dlr_cont = (score_p == oya);
                        const int nxt_hb = dlr_cont ? (honba_i + 1) : 0;
                        float uv0 = 0.0F;
                        float uv1 = 0.0F;
                        float uv2 = 0.0F;
                        float uv3 = 0.0F;
                        eval_vgrp_state_warp(
                            a.d_vgrp_weights,
                            sc_wpts,
                            iw4,
                            oya,
                            round_i,
                            nxt_hb,
                            0,
                            true,
                            dlr_cont,
                            a.round_limit,
                            a.target_score,
                            a.sudden_death_rounds,
                            a.flags,
                            false,
                            sw,
                            lane,
                            uv0,
                            uv1,
                            uv2,
                            uv3
                        );
                        if (lane < kPlayers) {
                            bool apply_s = false;
                            if (is_ts_w) {
                                apply_s = true;
                            } else if (actor_rii) {
                                apply_s = (lane == score_p) ||
                                    ((score_p == first_ron_q) &&
                                     ((lane == actor) ||
                                      (((ronners_mask >> static_cast<u32>(lane)) & 1U) == 0U)));
                            } else {
                                apply_s = (lane == score_p) ||
                                    ((score_p == first_ron_q) && (lane == actor));
                            }
                            if (apply_s) {
                                const float uv_l = (lane == 0)
                                    ? uv0
                                    : ((lane == 1) ? uv1 : ((lane == 2) ? uv2 : uv3));
                                const float upl_l = eval_score_util_u4_gpu(
                                    sc_w100,
                                    iw4,
                                    round_i,
                                    oya,
                                    dlr_cont,
                                    lane,
                                    sw.u4[lane][0],
                                    sw.u4[lane][1],
                                    sw.u4[lane][2],
                                    sw.u4[lane][3]
                                );
                                const float d_shift =
                                    (uv_l - sw.base_vgrp[lane]) - (upl_l - sw.base_pl[lane]);
                                if (u_w > 0) {
                                    sw.vshift_exp[lane] += pf_w * d_shift;
                                }
                                if (is_obs_w) {
                                    sw.vshift_obs[lane] += d_shift;
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
            }

            if (lane < kPlayers) {
                const float seat_sign = (lane == actor) ? 1.0F : (-1.0F / 3.0F);
                const float lh = sw.lev_vgrp[lane] * seat_sign;
                sw.out_ch[lane][kAivatV28Red5] += base_d_red5 * lh;
                sw.out_ch[lane][kAivatV28SafeDraw] += base_d_safe * lh;
                sw.out_ch[lane][kAivatV28SujiSafeDraw] += base_d_suji * lh;
                sw.out_ch[lane][kAivatV28DoraKeep] += base_d_dora_keep * lh;
                sw.out_ch[lane][kAivatV28UkeireImp] += base_d_ukeire * lh;
                sw.out_ch[lane][kAivatV28WaitWidth] += base_d_wait_w * lh;
                sw.out_ch[lane][kAivatV28VgrpShift] +=
                    base_d_imp * seat_sign * (sw.lev_vgrp[lane] - sw.lev_pl[lane]) +
                    (sw.vshift_exp[lane] - sw.vshift_obs[lane]);
            }
            __syncwarp();
        }
    }

    // 3) Commit extra-8 outputs & update optional dedup keys.
    const std::size_t g_u = static_cast<std::size_t>(g);
    const std::size_t str_u = static_cast<std::size_t>(a.out_stride);
    const std::size_t off_u = static_cast<std::size_t>(a.out_channel_offset);
    if (a.num_seats == 1U) {
        const int hero0 =
            (a.d_hero_seats_opt != nullptr) ? static_cast<int>(a.d_hero_seats_opt[g] & 3U) : actor;
        if (lane < kAivatV28ExtraChannels) {
            const std::size_t idx = g_u * str_u + off_u + static_cast<std::size_t>(lane);
            const float val = sw.out_ch[hero0][lane];
            if (do_accum) {
                a.d_out[idx] += val;
            } else {
                a.d_out[idx] = val;
            }
        }
    } else {
        const int s_w = lane >> 3;
        const int c_w = lane & 7;
        const std::size_t gs_u = g_u * 4U + static_cast<std::size_t>(s_w);
        const std::size_t idx = gs_u * str_u + off_u + static_cast<std::size_t>(c_w);
        const float val = sw.out_ch[s_w][c_w];
        if (do_accum) {
            a.d_out[idx] += val;
        } else {
            a.d_out[idx] = val;
        }
    }

    if (lane == 0 && a.d_lane_keys_opt != nullptr) {
        AivatV28LaneKey& k_out = a.d_lane_keys_opt[g];
        if (new_kyoku) {
            k_out.last_deal_key = deal_key;
        }
        if (is_new_draw) {
            k_out.last_draw_key = draw_key;
        }
    }
}

}  // namespace
}  // namespace mahcu::aivat_detail

namespace mahcu {

void aivat_v28_accumulate_extra8_async(
    const CudaBatch& batch,
    const AivatV28AccumExtra8Desc& desc,
    void* cuda_stream
) {
    if (!desc.config.enable_v28 || desc.d_out == nullptr) {
        return;
    }
    if (desc.num_seats != 1 && desc.num_seats != kPlayers) {
        throw std::invalid_argument("aivat_v28_accumulate_extra8_async: num_seats must be 1 or 4");
    }
    if (desc.out_channel_offset < 0 ||
        desc.out_stride < desc.out_channel_offset + kAivatV28ExtraChannels) {
        throw std::invalid_argument(
            "aivat_v28_accumulate_extra8_async: invalid out_stride / out_channel_offset"
        );
    }
    fast::DeviceBatch fb{};
    Tables tables{};
    batch.get_fast_device_handles(&fb, &tables);
    const unsigned int blocks = (static_cast<unsigned int>(fb.games) +
                                 static_cast<unsigned int>(aivat_detail::kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(aivat_detail::kWarpsPerBlock);
    if (blocks == 0U) {
        return;
    }
    aivat_detail::AivatV28Extra8KernelArgs kargs{};
    kargs.batch = fb;
    kargs.tables = tables;
    kargs.d_vgrp_weights =
        (desc.config.vgrp_weights != nullptr) ? desc.config.vgrp_weights->device_ptr() : nullptr;
    kargs.d_out = desc.d_out;
    kargs.d_lane_keys_opt = desc.d_lane_keys_opt;
    kargs.d_hero_seats_opt = desc.d_hero_seats_opt;
    kargs.d_valid_b_opt = desc.d_valid_b_opt;
    std::memcpy(kargs.u4_per_seat, desc.config.u4_per_seat, sizeof(kargs.u4_per_seat));
    kargs.out_stride = desc.out_stride;
    kargs.out_channel_offset = desc.out_channel_offset;
    kargs.round_limit = (desc.config.round_limit >= 0) ? desc.config.round_limit : 0;
    kargs.target_score = desc.config.target_score;
    kargs.sudden_death_rounds =
        (desc.config.sudden_death_rounds >= 0) ? desc.config.sudden_death_rounds : 0;
    kargs.num_seats = static_cast<u8>(desc.num_seats);
    kargs.flags = static_cast<u8>(
        (desc.config.use_red_fives ? aivat_detail::kV28FlagUseRed : 0U) |
        (desc.config.west_round_enabled ? aivat_detail::kV28FlagWestRound : 0U) |
        (desc.config.agariyame_enabled ? aivat_detail::kV28FlagAgariyame : 0U) |
        (desc.config.tobi_enabled ? aivat_detail::kV28FlagTobi : 0U) |
        (desc.accumulate ? aivat_detail::kV28FlagAccumulate : 0U)
    );
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    aivat_detail::
        aivat_v28_accumulate_extra8_kernel<<<blocks, aivat_detail::kBlockThreads, 0U, stream>>>(
            kargs
        );
    check_aivat_launch("aivat_v28_accumulate_extra8_kernel");
}

}  // namespace mahcu
