// Fused four-seat post-step Tier-0++ AIVAT kernel and launcher.
#include <cuda_runtime.h>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "basic_detail.cuh"
#include "config_detail.cuh"
#include "four_seat_events_detail.cuh"
#include "mahcu/aivat.hpp"
#include "visible_detail.cuh"

namespace mahcu::aivat_detail {
namespace {

struct AivatPostStep4SeatArgs {
    fast::DeviceBatch batch;
    Tables tables;
    AivatLaneState* states_4b;
    int stride;
};

__global__ void __launch_bounds__(kBlockThreads, 2) aivat_observe_post_step_4seat_kernel(
    AivatPostStep4SeatArgs a
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
    if (g >= a.batch.games)
        return;

    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 28U) & 1U) != 0U)
        return;  // game terminated

    __shared__ Aivat4WarpSmem s_meta[kWarpsPerBlock];
    __shared__ float s_exp[kWarpsPerBlock][kPlayers][4][32];
    Aivat4WarpSmem& sw = s_meta[warp_in_blk];

    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 dm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
    const fast::ColdMeta& cm = a.batch.cold[g];
    const std::size_t stride_u = static_cast<std::size_t>(a.stride);
    const std::size_t g_u = static_cast<std::size_t>(g);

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

    const Sc4 sc100{cm.score[0], cm.score[1], cm.score[2], cm.score[3]};
    const Sc4 iw4{
        static_cast<int>(cm.init_wind[0]),
        static_cast<int>(cm.init_wind[1]),
        static_cast<int>(cm.init_wind[2]),
        static_cast<int>(cm.init_wind[3])
    };

    bool lane_new_kyoku = false;
    bool lane_new_kan = false;
    bool lane_new_draw = false;
    if (lane < kPlayers) {
        const AivatLaneState& av_l = a.states_4b[static_cast<std::size_t>(lane) * stride_u + g_u];
        const int hero_l = static_cast<int>(av_l.hero_seat & 3U);
        const int prev_k = static_cast<int>(av_l.last_n_kan_doras);
        lane_new_kyoku = (deal_key != av_l.last_deal_key);
        lane_new_kan = (!lane_new_kyoku) && (n_kan_doras > prev_k);
        lane_new_draw =
            (!draw_next) && (target < 0) && (last_draw >= 0) && (draw_key != av_l.last_draw_key);
        sw.hero[lane] = static_cast<u8>(hero_l);
        sw.prev_n_kan[lane] = static_cast<u8>(prev_k);
        if (lane_new_kyoku || lane_new_kan || lane_new_draw) {
            const Util3 base_u =
                eval_score_util_gpu(sc100, iw4, static_cast<int>(cm.round), oya, false, hero_l);
            Sc4 sc_hi = sc100;
            sc4_add(sc_hi, 0, (0 == hero_l) ? 80 : ((0 == oya) ? -40 : -20));
            sc4_add(sc_hi, 1, (1 == hero_l) ? 80 : ((1 == oya) ? -40 : -20));
            sc4_add(sc_hi, 2, (2 == hero_l) ? 80 : ((2 == oya) ? -40 : -20));
            sc4_add(sc_hi, 3, (3 == hero_l) ? 80 : ((3 == oya) ? -40 : -20));
            const Util3 hi_u = eval_score_util_gpu(
                sc_hi,
                iw4,
                static_cast<int>(cm.round),
                oya,
                hero_l == oya,
                hero_l
            );
            sw.base_u7d[lane] = base_u.u7d;
            sw.base_umr[lane] = base_u.umr;
            sw.lev[lane] = fminf(6.0F, fmaxf(0.25F, (hi_u.u7d - base_u.u7d) * 0.04F));
        }
    }
    const u32 new_kyoku_mask = __ballot_sync(kFullMask, lane_new_kyoku) & 0xFU;
    const u32 new_kan_mask = __ballot_sync(kFullMask, lane_new_kan) & 0xFU;
    const u32 new_draw_mask = __ballot_sync(kFullMask, lane_new_draw) & 0xFU;
    if ((new_kyoku_mask | new_kan_mask | new_draw_mask) == 0U) {
        return;
    }
    __syncwarp();

    process_four_seat_kyoku_and_kan_events(
        a.batch,
        a.tables,
        a.states_4b,
        a.stride,
        sw,
        cm,
        g,
        lane,
        actor,
        oya,
        last_draw,
        target,
        n_kan_doras,
        dm,
        deal_key,
        new_kyoku_mask,
        new_kan_mask
    );

    // 3) Post-draw exact zero-mean Luck Ledger (all actor/unseen/shanten/yaku work done ONCE!).
    if (new_draw_mask == 0U)
        return;

    const int obs_f = to_tile_type(last_draw);
    const int obs_lane = (obs_f >= 0 && obs_f < kTileTypes) ? (obs_f & 31) : -1;
    u32 ahm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + actor)];
    u32 ahp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + actor)];
    u32 ahs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + actor)];
    u32 ahz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + actor)];
    swar_sub_tile37(ahm, ahp, ahs, ahz, last_draw);

    auto pre_draw_u = [&](int face_d) -> int {
        int u = 4 - compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, face_d);
        if (face_d == obs_f)
            ++u;
        return (u > 0) ? u : 0;
    };
    const int u0 = pre_draw_u(lane);
    const int u1 = (lane < 2) ? pre_draw_u(32 + lane) : 0;
    const int n_unseen = warp_sum_i32(u0 + u1);
    if (n_unseen <= 0) {
        if (lane < kPlayers && ((new_draw_mask >> static_cast<u32>(lane)) & 1U) != 0U) {
            a.states_4b[static_cast<std::size_t>(lane) * stride_u + g_u].last_draw_key = draw_key;
        }
        return;
    }
    const float inv_n = 1.0F / static_cast<float>(n_unseen);

    int sh0 = 0;
    int actor_dora_pre = 0;
    u32 actor_meld_flags = 0U;
    if (lane == 0) {
        sh0 = shanten_swar_fast(a.tables, ahm, ahp, ahs, ahz);
        actor_dora_pre = __popc((ahz >> 21U) & 7U);
        const int amc = static_cast<int>((ahz >> 24U) & 7U);
        const int pw = 27 + (static_cast<int>(cm.round) / 4);
        const int sw_a = 27 + static_cast<int>(cm.seat_wind[actor]);
        for (int m = 0; m < amc && m < kMaxMelds; ++m) {
            const u16 mw = a.batch.melds[fast::aosoa_idx(g, 16, actor * 4 + m)];
            if (meld_is_empty(mw))
                continue;
            if (meld_contains_red(mw))
                ++actor_dora_pre;
            const int tgt = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = tgt - chi_index(meld_action(mw));
                actor_meld_flags |= (1U << static_cast<u32>(lo / 9));
                if ((lo % 9) == 0 || (lo % 9) == 6)
                    actor_meld_flags |= 8U;
            } else if (tgt < 27) {
                actor_meld_flags |= (1U << static_cast<u32>(tgt / 9));
                if ((tgt % 9) == 0 || (tgt % 9) == 8)
                    actor_meld_flags |= 8U;
            } else {
                actor_meld_flags |= 8U;
                if (tgt >= 31 || tgt == pw || tgt == sw_a)
                    actor_meld_flags |= 16U;
            }
        }
        for (int d = 0; d < n_dora && d < kMaxDoraIndicators; ++d) {
            const int di = static_cast<int>(cm.dora_indicators[d]);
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

    const bool actor_closed = ((f0 >> static_cast<u32>(24 + actor)) & 1U) != 0U;
    const int next_ix = static_cast<int>(static_cast<i8>(rp & 0xFFU));
    const int last_ix = static_cast<int>(static_cast<i8>((rp >> 8U) & 0xFFU));
    const int rem_wall = (next_ix > last_ix) ? (next_ix - last_ix) : 0;
    const float wall_w = fminf(1.25F, 0.35F + 0.015F * static_cast<float>(rem_wall));
    const float actor_val_w = (1.0F + 0.25F * fminf(4.0F, static_cast<float>(actor_dora_pre)) +
                               (actor_closed ? 0.30F : 0.0F)) *
        ((actor == oya) ? 1.35F : 1.0F) * wall_w;

    const u32 hi_mw = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHiMasksAndYaku)];
    auto seat_cw_mask = [&](int p_seat) -> u64 {
        const u64 lo = static_cast<u64>(
            a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + p_seat)]
        );
        const u64 hi = static_cast<u64>((hi_mw >> static_cast<u32>(p_seat * 2)) & 3U);
        return lo | (hi << 32U);
    };
    const u64 actor_cw = seat_cw_mask(actor);
    u64 opp_nonfur_cw = 0ULL;
    bool any_opp_tp = false;
#pragma unroll
    for (int q = 0; q < kPlayers; ++q) {
        u64 q_nf = 0ULL;
        if (q != actor) {
            const u64 qcw = seat_cw_mask(q);
            if (qcw != 0ULL) {
                any_opp_tp = true;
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

    const bool actor_rii = ((f0 >> static_cast<u32>(actor)) & 1U) != 0U;
    const int pw_h = static_cast<int>(cm.round) / 4;
    const int sw_actor_h = static_cast<int>(cm.seat_wind[actor]);
    const bool need_ts = (sh0 == 0);
    const bool need_c2 = (opp_nonfur_cw != 0ULL) && (actor_rii || any_opp_tp);
    const bool need_c3 = actor_rii && (opp_nonfur_cw != 0ULL);

    if (need_ts) {
#pragma unroll
        for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
            s_exp[warp_in_blk][s_idx][0][lane] = 0.0F;
            s_exp[warp_in_blk][s_idx][1][lane] = 0.0F;
        }
        if (lane < 8) {
            sw.obs[lane >> 1][lane & 1] = 0.0F;
        }
    }
    if (need_c2) {
#pragma unroll
        for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
            s_exp[warp_in_blk][s_idx][2][lane] = 0.0F;
        }
        if (lane < kPlayers) {
            sw.obs[lane][2] = 0.0F;
        }
    }
    if (need_c3) {
#pragma unroll
        for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
            s_exp[warp_in_blk][s_idx][3][lane] = 0.0F;
        }
        if (lane < kPlayers) {
            sw.obs[lane][3] = 0.0F;
        }
    }
    __syncwarp();

    float exp_imp = 0.0F;
    float obs_imp = 0.0F;
    auto eval_face = [&](int f_cur, int u_cnt) {
        if (u_cnt <= 0 && f_cur != obs_f) {
            return;
        }
        const float pf = static_cast<float>(u_cnt) * inv_n;
        const bool is_obs = (f_cur == obs_f);
        const bool is_ts_win =
            (sh0 == 0) && (((actor_cw >> static_cast<u32>(f_cur)) & 1ULL) != 0ULL);

        // A) Seat-independent shanten improvement (computed ONCE for all 4 seats!).
        if (sh0 >= 1 && swar_face_cnt(ahm, ahp, ahs, ahz, f_cur) < 4) {
            u32 tm = ahm, tp = ahp, ts = ahs, tz = ahz;
            swar_add_face(tm, tp, ts, tz, f_cur, 1);
            const int sh1 = shanten_swar_fast(a.tables, tm, tp, ts, tz);
            if (sh1 < sh0) {
                float w = 1.0F + 0.45F * static_cast<float>(omote_dora_mult(cm, n_dora, f_cur));
                if (sh0 == 1) {
                    const bool has_th = ((actor_meld_flags & 8U) != 0U) ||
                        ((tz & 0x001FFFFFU) != 0U) || ((tm & 0x07000007U) != 0U) ||
                        ((tp & 0x07000007U) != 0U) || ((ts & 0x07000007U) != 0U);
                    if (!has_th)
                        w += 0.25F;
                    const u32 sm = (actor_meld_flags & 7U) |
                        (((tm & 0x07FFFFFFU) != 0U) ? 1U : 0U) |
                        (((tp & 0x07FFFFFFU) != 0U) ? 2U : 0U) |
                        (((ts & 0x07FFFFFFU) != 0U) ? 4U : 0U);
                    if (__popc(sm) == 1) {
                        w +=
                            (((tz & 0x001FFFFFU) == 0U && (actor_meld_flags & 8U) == 0U) ? 0.90F
                                                                                         : 0.55F);
                    }
                    const bool yk = ((actor_meld_flags & 16U) != 0U) ||
                        (((tz >> 12U) & 7U) >= 3U) || (((tz >> 15U) & 7U) >= 3U) ||
                        (((tz >> 18U) & 7U) >= 3U) ||
                        (((tz >> static_cast<u32>(pw_h * 3)) & 7U) >= 3U) ||
                        (((tz >> static_cast<u32>(sw_actor_h * 3)) & 7U) >= 3U);
                    if (yk)
                        w += 0.30F;
                    if (f_cur < 27) {
                        const int r = f_cur % 9;
                        if (r >= 2 && r <= 6)
                            w += 0.10F;
                    }
                }
                if (u_cnt > 0)
                    exp_imp += pf * w;
                if (is_obs)
                    obs_imp += w;
            }
        }

        // B) Unified single-site exact MahJax yaku+fu scoring (1 inlined copy -> STACK: 0!).
        const bool do_ts = is_ts_win;
        const bool do_ron =
            (!is_ts_win) && (((opp_nonfur_cw >> static_cast<u32>(f_cur)) & 1ULL) != 0ULL);
        if (do_ts || do_ron) {
            u32 ronners_mask = 0U;
            int first_ron_q = -1;
            if (do_ron) {
#pragma unroll
                for (int off = 1; off <= 3; ++off) {
                    const int q = (actor + off) & 3;
                    if (((sw.nonfur_cw[q] >> static_cast<u32>(f_cur)) & 1ULL) != 0ULL) {
                        ronners_mask |= (1U << static_cast<u32>(q));
                        if (first_ron_q < 0) {
                            first_ron_q = q;
                        }
                    }
                }
            }
            const int n_iter = do_ts ? 1 : 3;
#pragma unroll 1
            for (int it = 0; it < n_iter; ++it) {
                const int score_p = do_ts ? actor : ((actor + 1 + it) & 3);
                if (do_ron && (((ronners_mask >> static_cast<u32>(score_p)) & 1U) == 0U)) {
                    continue;
                }
                const u32 shm = do_ts
                    ? ahm
                    : a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + score_p)];
                const u32 shp = do_ts
                    ? ahp
                    : a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + score_p)];
                const u32 shs = do_ts
                    ? ahs
                    : a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + score_p)];
                const u32 shz = do_ts
                    ? ahz
                    : a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + score_p)];
                const bool sr = ((f0 >> static_cast<u32>(score_p)) & 1U) != 0U;
                const bool sdr = ((f0 >> static_cast<u32>(8 + score_p)) & 1U) != 0U;
                const bool sip = ((f0 >> static_cast<u32>(12 + score_p)) & 1U) != 0U;
                const int bp = exact_swar_yaku_bp_no_ura(
                    a.batch,
                    a.tables,
                    cm,
                    g,
                    score_p,
                    shm,
                    shp,
                    shs,
                    shz,
                    f_cur,
                    do_ts,
                    n_dora,
                    sr,
                    sdr,
                    sip,
                    is_haitei
                );
                if (bp > 0) {
                    const Sc4 sc_w = apply_win_sc100(
                        sc100,
                        score_p,
                        actor,
                        oya,
                        cm.honba,
                        static_cast<int>(cm.kyotaku),
                        bp
                    );
                    const bool dlr_cont = (score_p == oya);
                    const bool is_first = (score_p == first_ron_q);
#pragma unroll 1
                    for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
                        if (((new_draw_mask >> static_cast<u32>(s_idx)) & 1U) == 0U) {
                            continue;
                        }
                        const int hs = static_cast<int>(sw.hero[s_idx]);
                        int mode = 0;  // 1: tsumo, 2: ch2 (fdi_s/fdi_h/dng), 3: ch3 (fdi_o)
                        if (do_ts) {
                            mode = 1;
                        } else if (actor_rii) {
                            if (hs == score_p || (is_first && hs == actor)) {
                                mode = 2;
                            } else if (
                                is_first && (((ronners_mask >> static_cast<u32>(hs)) & 1U) == 0U)
                            ) {
                                mode = 3;
                            }
                        } else if (hs == score_p || (is_first && hs == actor)) {
                            mode = 2;
                        }
                        if (mode != 0) {
                            const Util3 du = eval_score_util_gpu(
                                sc_w,
                                iw4,
                                static_cast<int>(cm.round),
                                oya,
                                dlr_cont,
                                hs
                            );
                            const float d7 = du.u7d - sw.base_u7d[s_idx];
                            if (mode == 1) {
                                const float dm_r = du.umr - sw.base_umr[s_idx];
                                if (u_cnt > 0) {
                                    s_exp[warp_in_blk][s_idx][0][lane] += pf * d7;
                                    s_exp[warp_in_blk][s_idx][1][lane] += pf * dm_r;
                                }
                                if (is_obs) {
                                    sw.obs[s_idx][0] += d7;
                                    sw.obs[s_idx][1] += dm_r;
                                }
                            } else if (mode == 2) {
                                if (u_cnt > 0) {
                                    s_exp[warp_in_blk][s_idx][2][lane] += pf * d7;
                                }
                                if (is_obs) {
                                    sw.obs[s_idx][2] += d7;
                                }
                            } else {
                                if (u_cnt > 0) {
                                    s_exp[warp_in_blk][s_idx][3][lane] += pf * d7;
                                }
                                if (is_obs) {
                                    sw.obs[s_idx][3] += d7;
                                }
                            }
                        }
                    }
                }
            }
        }
    };

#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && lane >= 2)
            break;
        eval_face((pass == 0) ? lane : (32 + lane), (pass == 0) ? u0 : u1);
    }

    const float d_imp_raw = (sh0 >= 1) ? warp_sum_f32(exp_imp - obs_imp) : 0.0F;
    float my_ts7 = 0.0F;
    float my_tsm = 0.0F;
    float my_c2 = 0.0F;
    float my_c3 = 0.0F;
    if (need_ts) {
#pragma unroll
        for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
            const float e0 = s_exp[warp_in_blk][s_idx][0][lane];
            const float o0 = (lane == obs_lane) ? sw.obs[s_idx][0] : 0.0F;
            const float r0 = warp_sum_f32(e0 - o0);
            const float e1 = s_exp[warp_in_blk][s_idx][1][lane];
            const float o1 = (lane == obs_lane) ? sw.obs[s_idx][1] : 0.0F;
            const float r1 = warp_sum_f32(e1 - o1);
            if (lane == s_idx) {
                my_ts7 = r0;
                my_tsm = r1;
            }
        }
    }
    if (need_c2) {
#pragma unroll
        for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
            const float e2 = s_exp[warp_in_blk][s_idx][2][lane];
            const float o2 = (lane == obs_lane) ? sw.obs[s_idx][2] : 0.0F;
            const float r2 = warp_sum_f32(e2 - o2);
            if (lane == s_idx) {
                my_c2 = r2;
            }
        }
    }
    if (need_c3) {
#pragma unroll
        for (int s_idx = 0; s_idx < kPlayers; ++s_idx) {
            const float e3 = s_exp[warp_in_blk][s_idx][3][lane];
            const float o3 = (lane == obs_lane) ? sw.obs[s_idx][3] : 0.0F;
            const float r3 = warp_sum_f32(e3 - o3);
            if (lane == s_idx) {
                my_c3 = r3;
            }
        }
    }

    if (lane < kPlayers && ((new_draw_mask >> static_cast<u32>(lane)) & 1U) != 0U) {
        const int hero_l = static_cast<int>(sw.hero[lane]);
        AivatLaneState& av_l = a.states_4b[static_cast<std::size_t>(lane) * stride_u + g_u];
        if (sh0 == 0) {
            if (actor == hero_l) {
                av_l.accum[kAivatOwnTsumo7d] += my_ts7;
                av_l.accum[kAivatOwnTsumoMr] += my_tsm;
            } else {
                av_l.accum[kAivatOppTsumo7d] += my_ts7;
                av_l.accum[kAivatOppTsumoMr] += my_tsm;
            }
        } else {
            const float d_imp = (d_imp_raw * sw.lev[lane]) * actor_val_w;
            if (actor == hero_l) {
                if (sh0 == 1)
                    av_l.accum[kAivatOwnImp1] += d_imp;
                else if (sh0 == 2)
                    av_l.accum[kAivatOwnImp2] += d_imp;
                else
                    av_l.accum[kAivatOwnImp3] += d_imp;
            } else {
                if (sh0 == 1)
                    av_l.accum[kAivatOppImp1] += d_imp;
                else if (sh0 == 2)
                    av_l.accum[kAivatOppImp2] += d_imp;
            }
        }
        if (actor_rii) {
            if (actor == hero_l) {
                av_l.accum[kAivatOwnForcedDi] += my_c2;
            } else {
                av_l.accum[kAivatOppForcedToSelf] += my_c2;
                av_l.accum[kAivatOppForcedToOther] += my_c3;
            }
        } else if (actor == hero_l) {
            av_l.accum[kAivatOwnDrawnDanger] += my_c2;
        } else {
            av_l.accum[kAivatOppDrawnChance] += my_c2;
        }
        av_l.last_draw_key = draw_key;
    }
}

}  // namespace

void launch_aivat_observe_post_step_4seat(
    fast::DeviceBatch batch,
    Tables tables,
    AivatLaneState* d_states_4b,
    int stride,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    if (blocks == 0U)
        return;
    aivat_observe_post_step_4seat_kernel<<<blocks, kBlockThreads, 0U, stream>>>(
        {batch, tables, d_states_4b, stride}
    );
}

}  // namespace mahcu::aivat_detail
