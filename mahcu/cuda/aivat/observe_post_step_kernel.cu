// Post-step Tier-0++ AIVAT accumulation kernel and launcher.
#include <cuda_runtime.h>

#include "../aivat_launch.hpp"
#include "../fast_state.hpp"
#include "basic_detail.cuh"
#include "config_detail.cuh"
#include "mahcu/aivat.hpp"
#include "visible_detail.cuh"

namespace mahcu::aivat_detail {
namespace {

struct AivatPostStepArgs {
    fast::DeviceBatch batch;
    Tables tables;
    AivatLaneState* states;
};

// 1 warp (32 threads) per game -> zero stack arrays (STACK: 0), exact Factorization-A Tier-0++ AIVAT!
__global__ void __launch_bounds__(kBlockThreads, 2) aivat_observe_post_step_kernel(
    AivatPostStepArgs a
) {
    const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_in_blk;
    if (g >= a.batch.games)
        return;

    const u32 rp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kRoundPack)];
    if (((rp >> 28U) & 1U) != 0U)
        return;  // game terminated

    const u32 f0 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags0)];
    const u32 f1 = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kFlags1)];
    const u32 dm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kDiscAndMeta)];
    const fast::ColdMeta& cm = a.batch.cold[g];
    AivatLaneState& av = a.states[g];

    const int hero = static_cast<int>(av.hero_seat & 3U);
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
    const Util3 base_u =
        eval_score_util_gpu(sc100, iw4, static_cast<int>(cm.round), oya, false, hero);
    Sc4 sc_hi = sc100;
    sc4_add(sc_hi, 0, (0 == hero) ? 80 : ((0 == oya) ? -40 : -20));
    sc4_add(sc_hi, 1, (1 == hero) ? 80 : ((1 == oya) ? -40 : -20));
    sc4_add(sc_hi, 2, (2 == hero) ? 80 : ((2 == oya) ? -40 : -20));
    sc4_add(sc_hi, 3, (3 == hero) ? 80 : ((3 == oya) ? -40 : -20));
    const Util3 hi_u =
        eval_score_util_gpu(sc_hi, iw4, static_cast<int>(cm.round), oya, hero == oya, hero);
    const float lev = fminf(6.0F, fmaxf(0.25F, (hi_u.u7d - base_u.u7d) * 0.04F));

    // 1) Kyoku-start exact S_4 seat-permutation contrast (fires once per kyoku).
    // Strictly seat-blind hand evaluations averaged over all 24 permutations of (H_0..H_3) ->
    // exact pathwise zero sum, scaled outside by G^- measurable leverage & dealer factor.
    const bool new_kyoku = (deal_key != av.last_deal_key);
    if (new_kyoku) {
        float sh_val_seat = 0.0F;
        float dora_seat = 0.0F;
        if (lane < 4) {
            u32 hm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + lane)];
            u32 hp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + lane)];
            u32 hs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + lane)];
            u32 hz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + lane)];
            // On kyoku start, dealer (actor == oya) already drew last_draw -> subtract for 13-tile deal!
            if (lane == actor && last_draw >= 0 && target < 0) {
                swar_sub_tile37(hm, hp, hs, hz, last_draw);
            }
            const int sh_init = shanten_swar_fast(a.tables, hm, hp, hs, hz);
            // Convex opening speed value (fast 0/1/2-shanten deals dominate kyoku EV)
            sh_val_seat = expf(-0.55F * static_cast<float>(sh_init));
            int dc = __popc((hz >> 21U) & 7U);
            const int d0 = static_cast<int>(cm.dora_indicators[0]);
            if (d0 >= 0) {
                dc += swar_face_cnt(hm, hp, hs, hz, dora_next_face(to_tile_type(d0)));
            }
            dora_seat = static_cast<float>(dc);
        }
        const float sh_h = __shfl_sync(kFullMask, sh_val_seat, hero);
        const float sh_all = __shfl_sync(kFullMask, sh_val_seat, 0) +
            __shfl_sync(kFullMask, sh_val_seat, 1) + __shfl_sync(kFullMask, sh_val_seat, 2) +
            __shfl_sync(kFullMask, sh_val_seat, 3);
        const float dr_h = __shfl_sync(kFullMask, dora_seat, hero);
        const float dr_all = __shfl_sync(kFullMask, dora_seat, 0) +
            __shfl_sync(kFullMask, dora_seat, 1) + __shfl_sync(kFullMask, dora_seat, 2) +
            __shfl_sync(kFullMask, dora_seat, 3);
        if (lane == 0) {
            const float deal_mult = lev * ((hero == oya) ? 1.25F : 1.0F);
            av.accum[kAivatDealShanten] += (0.25F * sh_all - sh_h) * deal_mult;
            av.accum[kAivatDealDora] += (0.25F * dr_all - dr_h) * deal_mult;
            av.last_deal_key = deal_key;
            av.last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
    }

    // 2) Kan-dora flip exact zero-mean control variate (loop handles +2 simultaneous flips!)
    const int prev_n_kan = static_cast<int>(av.last_n_kan_doras);
    const bool new_kan_dora = (!new_kyoku) && (n_kan_doras > prev_n_kan);
    if (new_kan_dora) {
        auto net_dora_diff = [&](int ind_f) -> float {
            const int df = dora_next_face(ind_f);
            const int hc = player_full_face_cnt(a.batch, g, hero, df);
            int oc = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q != hero)
                    oc += player_full_face_cnt(a.batch, g, q, df);
            }
            return static_cast<float>(hc) - static_cast<float>(oc) * (1.0F / 3.0F);
        };
        const int end_d =
            (1 + n_kan_doras <= kMaxDoraIndicators) ? (1 + n_kan_doras) : kMaxDoraIndicators;
        for (int kd = prev_n_kan + 1; kd < end_d; ++kd) {
            const int cur_nd = kd + 1;
            const int obs_di = static_cast<int>(cm.dora_indicators[kd]);
            const int obs_f = (obs_di >= 0) ? to_tile_type(obs_di) : -1;
            auto pre_unseen = [&](int f) -> int {
                int u = 4 - compute_visible_face_cnt(a.batch, cm, g, dm, cur_nd, f);
                if (f == obs_f)
                    ++u;
                return (u > 0) ? u : 0;
            };
            int u_loc = pre_unseen(lane);
            float num_loc = static_cast<float>(u_loc) * net_dora_diff(lane);
            if (lane < 2) {
                const int f2 = 32 + lane;
                const int u2 = pre_unseen(f2);
                u_loc += u2;
                num_loc += static_cast<float>(u2) * net_dora_diff(f2);
            }
            const int tot_u = warp_sum_i32(u_loc);
            const float exp_num = warp_sum_f32(num_loc);
            if (lane == 0 && tot_u > 0 && obs_f >= 0) {
                const float exp_v = exp_num / static_cast<float>(tot_u);
                const float obs_v = net_dora_diff(obs_f);
                av.accum[kAivatKanDora] += (exp_v - obs_v) * lev;
            }
        }
        if (lane == 0) {
            av.last_n_kan_doras = static_cast<u8>(n_kan_doras);
        }
    }

    // 3) Post-draw exact zero-mean Luck Ledger (fires strictly once per unique wall/rinshan draw!)
    const bool is_new_draw =
        (!draw_next) && (target < 0) && (last_draw >= 0) && (draw_key != av.last_draw_key);
    if (!is_new_draw)
        return;

    const int obs_f = to_tile_type(last_draw);
    // Exact pre-draw 13-tile hand of actor (subtract last_draw!)
    u32 ahm = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + actor)];
    u32 ahp = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + actor)];
    u32 ahs = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + actor)];
    u32 ahz = a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandZ0 + actor)];
    swar_sub_tile37(ahm, ahp, ahs, ahz, last_draw);

    // Exact pre-draw unseen pool count per face (Factorization A: zero deck/ura reads!)
    auto pre_draw_u = [&](int f) -> int {
        int u = 4 - compute_visible_face_cnt(a.batch, cm, g, dm, n_dora, f);
        if (f == obs_f)
            ++u;
        return (u > 0) ? u : 0;
    };
    const int u0 = pre_draw_u(lane);
    const int u1 = (lane < 2) ? pre_draw_u(32 + lane) : 0;
    const int n_unseen = warp_sum_i32(u0 + u1);
    if (n_unseen <= 0) {
        if (lane == 0)
            av.last_draw_key = draw_key;
        return;
    }
    const float inv_n = 1.0F / static_cast<float>(n_unseen);

    // Pre-draw shanten & G^- hand-value metadata of actor (computed once on lane 0 and broadcast!)
    int sh0 = 0;
    int actor_dora_pre = 0;
    u32 actor_meld_flags = 0U;  // bits 0..2: suits, bit 3: term/hon, bit 4: yakuhai meld
    if (lane == 0) {
        sh0 = shanten_swar_fast(a.tables, ahm, ahp, ahs, ahz);
        actor_dora_pre = __popc((ahz >> 21U) & 7U);
        const int amc = static_cast<int>((ahz >> 24U) & 7U);
        const int pw = 27 + (static_cast<int>(cm.round) / 4);
        const int sw = 27 + static_cast<int>(cm.seat_wind[actor]);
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
                if (tgt >= 31 || tgt == pw || tgt == sw)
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
    auto seat_cw_mask = [&](int p) -> u64 {
        const u64 lo = static_cast<u64>(
            a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kCanWinLo0 + p)]
        );
        const u64 hi = static_cast<u64>((hi_mw >> static_cast<u32>(p * 2)) & 3U);
        return lo | (hi << 32U);
    };
    const u64 actor_cw = seat_cw_mask(actor);
    u64 opp_nonfur_cw = 0ULL;
    u64 hero_nonfur_cw = 0ULL;
    bool any_opp_tp = false;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q == actor)
            continue;
        const u64 qcw = seat_cw_mask(q);
        if (qcw != 0ULL) {
            any_opp_tp = true;
            const bool q_fur = (((f0 >> static_cast<u32>(16 + q)) & 1U) != 0U) ||
                (((f0 >> static_cast<u32>(20 + q)) & 1U) != 0U);
            if (!q_fur) {
                opp_nonfur_cw |= qcw;
                if (q == hero)
                    hero_nonfur_cw = qcw;
            }
        }
    }

    const bool actor_rii = ((f0 >> static_cast<u32>(actor)) & 1U) != 0U;
    const int pw_h = static_cast<int>(cm.round) / 4;
    const int sw_actor_h = static_cast<int>(cm.seat_wind[actor]);

    // Evaluate face `f` contributions in warp registers (lane evaluates `lane`, plus `32+lane` if lane<2)
    float exp_ts7 = 0.0F, obs_ts7 = 0.0F;
    float exp_tsm = 0.0F, obs_tsm = 0.0F;
    float exp_imp = 0.0F, obs_imp = 0.0F;
    float exp_fdi_s = 0.0F, obs_fdi_s = 0.0F;
    float exp_fdi_h = 0.0F, obs_fdi_h = 0.0F;
    float exp_fdi_o = 0.0F, obs_fdi_o = 0.0F;
    float exp_dng = 0.0F, obs_dng = 0.0F;

    auto eval_face = [&](int f, int u_cnt) {
        if (u_cnt <= 0 && f != obs_f) {
            return;
        }
        const float pf = static_cast<float>(u_cnt) * inv_n;
        const bool is_obs = (f == obs_f);
        const bool is_ts_win = (sh0 == 0) && (((actor_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL);

        // A) Continuous value/dora/wait-quality shanten improvement for sh0 >= 1
        if (sh0 >= 1 && swar_face_cnt(ahm, ahp, ahs, ahz, f) < 4) {
            u32 tm = ahm, tp = ahp, ts = ahs, tz = ahz;
            swar_add_face(tm, tp, ts, tz, f, 1);
            const int sh1 = shanten_swar_fast(a.tables, tm, tp, ts, tz);
            if (sh1 < sh0) {
                float w = 1.0F + 0.45F * static_cast<float>(omote_dora_mult(cm, n_dora, f));
                if (sh0 == 1) {
                    // 1-shanten -> tenpai shape/yaku quality signal (zero extra memory loads!)
                    const bool has_th = ((actor_meld_flags & 8U) != 0U) ||
                        ((tz & 0x001FFFFFU) != 0U) || ((tm & 0x07000007U) != 0U) ||
                        ((tp & 0x07000007U) != 0U) || ((ts & 0x07000007U) != 0U);
                    if (!has_th)
                        w += 0.25F;  // tanyao-compatible tenpai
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
                    if (f < 27) {
                        const int r = f % 9;
                        if (r >= 2 && r <= 6)
                            w += 0.10F;  // higher ryanmen/middle-tile connectivity
                    }
                }
                if (u_cnt > 0)
                    exp_imp += pf * w;
                if (is_obs)
                    obs_imp += w;
            }
        }

        // B) Unified single-site exact MahJax yaku+fu scoring for:
        //    score_kind = 1: Tsumo win (sh0 == 0 && actor_cw has f)
        //    score_kind = 2: Forced Ron deal-in (actor_rii && !is_ts_win && opp_nonfur_cw has f)
        //    score_kind = 3: Continuous non-riichi Ron risk / opp drawn chance (!actor_rii)
        int score_kind = 0;
        int score_p = -1;
        bool score_hero_ron = false;
        if (is_ts_win) {
            score_kind = 1;
            score_p = actor;
        } else if (actor_rii && (((opp_nonfur_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL)) {
            int ron_q = -1;
#pragma unroll
            for (int off = 1; off <= 3; ++off) {
                const int q = (actor + off) & 3;
                const bool q_fur = (((f0 >> static_cast<u32>(16 + q)) & 1U) != 0U) ||
                    (((f0 >> static_cast<u32>(20 + q)) & 1U) != 0U);
                if (!q_fur && (((seat_cw_mask(q) >> static_cast<u32>(f)) & 1ULL) != 0ULL)) {
                    if (ron_q < 0)
                        ron_q = q;
                    if (q == hero) {
                        score_hero_ron = true;
                        ron_q = hero;  // In double-ron, directly evaluate hero's Ron payoff!
                    }
                }
            }
            if (ron_q >= 0) {
                score_kind = 2;
                score_p = ron_q;
            }
        } else if (!actor_rii) {
            if (actor == hero && any_opp_tp &&
                (((opp_nonfur_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL)) {
#pragma unroll
                for (int off = 1; off <= 3; ++off) {
                    const int q = (actor + off) & 3;
                    const bool q_fur = (((f0 >> static_cast<u32>(16 + q)) & 1U) != 0U) ||
                        (((f0 >> static_cast<u32>(20 + q)) & 1U) != 0U);
                    if (!q_fur && (((seat_cw_mask(q) >> static_cast<u32>(f)) & 1ULL) != 0ULL)) {
                        score_p = q;
                        score_kind = 3;
                        break;
                    }
                }
            } else if (
                actor != hero && (((hero_nonfur_cw >> static_cast<u32>(f)) & 1ULL) != 0ULL)
            ) {
                score_p = hero;
                score_kind = 3;
            }
        }

        if (score_kind != 0) {
            const bool sc_tsumo = (score_kind == 1);
            const u32 shm = sc_tsumo
                ? ahm
                : a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandM0 + score_p)];
            const u32 shp = sc_tsumo
                ? ahp
                : a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandP0 + score_p)];
            const u32 shs = sc_tsumo
                ? ahs
                : a.batch.hot[fast::aosoa_idx(g, fast::kHotWords, fast::kHandS0 + score_p)];
            const u32 shz = sc_tsumo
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
                f,
                sc_tsumo,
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
                const Util3 du = eval_score_util_gpu(
                    sc_w,
                    iw4,
                    static_cast<int>(cm.round),
                    oya,
                    score_p == oya,
                    hero
                );
                const float d7 = du.u7d - base_u.u7d;
                if (score_kind == 1) {
                    const float dm_r = du.umr - base_u.umr;
                    if (u_cnt > 0) {
                        exp_ts7 += pf * d7;
                        exp_tsm += pf * dm_r;
                    }
                    if (is_obs) {
                        obs_ts7 += d7;
                        obs_tsm += dm_r;
                    }
                } else if (score_kind == 2) {
                    if (actor == hero) {
                        if (u_cnt > 0)
                            exp_fdi_s += pf * d7;
                        if (is_obs)
                            obs_fdi_s += d7;
                    } else if (score_hero_ron) {
                        if (u_cnt > 0)
                            exp_fdi_h += pf * d7;
                        if (is_obs)
                            obs_fdi_h += d7;
                    } else {
                        if (u_cnt > 0)
                            exp_fdi_o += pf * d7;
                        if (is_obs)
                            obs_fdi_o += d7;
                    }
                } else {
                    // Continuous Ron utility delta for non-riichi drawn danger / opp drawn chance
                    if (u_cnt > 0)
                        exp_dng += pf * d7;
                    if (is_obs)
                        obs_dng += d7;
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

    const float d_ts7 = warp_sum_f32(exp_ts7 - obs_ts7);
    const float d_tsm = warp_sum_f32(exp_tsm - obs_tsm);
    const float d_imp = warp_sum_f32(exp_imp - obs_imp) * lev * actor_val_w;
    const float d_fdi_s = warp_sum_f32(exp_fdi_s - obs_fdi_s);
    const float d_fdi_h = warp_sum_f32(exp_fdi_h - obs_fdi_h);
    const float d_fdi_o = warp_sum_f32(exp_fdi_o - obs_fdi_o);
    const float d_dng = warp_sum_f32(exp_dng - obs_dng);

    if (lane == 0) {
        if (sh0 == 0) {
            if (actor == hero) {
                av.accum[kAivatOwnTsumo7d] += d_ts7;
                av.accum[kAivatOwnTsumoMr] += d_tsm;
            } else {
                av.accum[kAivatOppTsumo7d] += d_ts7;
                av.accum[kAivatOppTsumoMr] += d_tsm;
            }
        } else if (actor == hero) {
            if (sh0 == 1)
                av.accum[kAivatOwnImp1] += d_imp;
            else if (sh0 == 2)
                av.accum[kAivatOwnImp2] += d_imp;
            else
                av.accum[kAivatOwnImp3] += d_imp;
        } else {
            if (sh0 == 1)
                av.accum[kAivatOppImp1] += d_imp;
            else if (sh0 == 2)
                av.accum[kAivatOppImp2] += d_imp;
        }
        if (actor_rii) {
            av.accum[kAivatOwnForcedDi] += d_fdi_s;
            av.accum[kAivatOppForcedToSelf] += d_fdi_h;
            av.accum[kAivatOppForcedToOther] += d_fdi_o;
        } else if (actor == hero) {
            av.accum[kAivatOwnDrawnDanger] += d_dng;
        } else {
            av.accum[kAivatOppDrawnChance] += d_dng;
        }
        av.last_draw_key = draw_key;
    }
}

}  // namespace

void launch_aivat_observe_post_step(
    fast::DeviceBatch batch,
    Tables tables,
    AivatLaneState* d_states,
    cudaStream_t stream
) {
    const unsigned int blocks =
        (static_cast<unsigned int>(batch.games) + static_cast<unsigned int>(kWarpsPerBlock) - 1U) /
        static_cast<unsigned int>(kWarpsPerBlock);
    if (blocks == 0U)
        return;
    aivat_observe_post_step_kernel<<<blocks, kBlockThreads, 0U, stream>>>(
        {batch, tables, d_states}
    );
}

}  // namespace mahcu::aivat_detail
