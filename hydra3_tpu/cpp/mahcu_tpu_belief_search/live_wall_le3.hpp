#pragma once

#include "endgame_le3_action.hpp"

namespace hydra3::tpu_host {

// namespace lw3_detail

struct LiveWallLe3BatchResult {
    int G = 0;
    int K = 0;
    AlignedSlab<u8> is_active;  // [G] 1 iff live_wall <= 3 && !terminated
    AlignedSlab<i32> live_wall;  // [G]
    AlignedSlab<float> action_util;  // [G, K, 32] exact per-world utility for each legal slot
    AlignedSlab<float> mean_util;  // [G, 32] world-averaged utility over valid worlds
    AlignedSlab<float> action_delta;  // [G, 32] mean_util[g, a] - base_u[g]
    AlignedSlab<i32> best_cand_idx;  // [G] argmax over legal candidates
    AlignedSlab<u8> keiten_tenpai_mask;  // [G, 32] 1 iff candidate leaves Hero
    // tenpai for Keiten
};

// Exact liveWall <= 3 Haitei / Houtei / Keiten / Haitei-Zurashi Solver:
//   - live_wall == 0 discard turns: exact analytical conditional Houtei-Ron (+1
//   han) +
//     conditional Ryuukyoku Keiten (3000-pt split, renchan, tobi, West/Oorasu
//     H3GRP2).
//   - live_wall in {1, 2, 3} (or call/claim turns at live_wall == 0): exact
//   determinized
//     MahCu multi-seat draw/discard/Haitei (+1 han)/Haitei-Zurashi resolution
//     to kyoku end using the loaded H3GRP2 v2 oracle (at most 1 draw per seat,
//     0 compounding horizon error!).
inline LiveWallLe3BatchResult eval_live_wall_le3_batch(
    BeliefSearchPool& sp,
    const State* roots,
    int G,
    const u8* worlds_g_k_4x37,
    const u8* world_valid_g_k,
    int K,
    u64 seed = 0ULL,
    const float payoff[4] = kDefaultPayoffPl120
) {
    if (G < 0 || K < 0) {
        throw std::invalid_argument("eval_live_wall_le3_batch: G and K must be >= 0");
    }
    if (G > 0 && roots == nullptr) {
        throw std::invalid_argument("eval_live_wall_le3_batch: null roots");
    }
    if (G > 0 && K > 0 && worlds_g_k_4x37 == nullptr) {
        throw std::invalid_argument("eval_live_wall_le3_batch: null worlds_4x37");
    }
    LiveWallLe3BatchResult out{};
    out.G = G;
    out.K = K;
    if (G == 0) {
        return out;
    }
    const auto gu_tot = static_cast<std::size_t>(G);
    const auto ku = static_cast<std::size_t>(K);
    out.is_active.allocate(gu_tot);
    out.live_wall.allocate(gu_tot);
    out.action_util.allocate(gu_tot * std::max<std::size_t>(1U, ku) * 32U);
    out.mean_util.allocate(gu_tot * 32U);
    out.action_delta.allocate(gu_tot * 32U);
    out.best_cand_idx.allocate(gu_tot);
    out.keiten_tenpai_mask.allocate(gu_tot * 32U);
    std::memset(out.is_active.ptr, 0, gu_tot);
    std::memset(
        out.action_util.ptr,
        0,
        gu_tot * std::max<std::size_t>(1U, ku) * 32U * sizeof(float)
    );
    std::memset(out.mean_util.ptr, 0, gu_tot * 32U * sizeof(float));
    std::memset(out.action_delta.ptr, 0, gu_tot * 32U * sizeof(float));
    std::memset(out.keiten_tenpai_mask.ptr, 0, gu_tot * 32U);

    const Tables& tables = sp.tables();
    const RuleConfig& rules = sp.rules();
    const H3Grp2Mlp& vgrp = sp.vgrp();
    const float* pf = (payoff != nullptr) ? payoff : kDefaultPayoffPl120;
    EngineConfig ecfg{};
    ecfg.rules = rules;
    ecfg.fused_riichi = true;
    ecfg.crn_round_wall_key = true;
    ecfg.per_seat_draw_queues = true;

    auto solve_root = [&](int g) {
        const auto gu = static_cast<std::size_t>(g);
        const State& root = roots[g];
        const int lw = vr2_detail::compute_live_wall(root);
        out.live_wall.ptr[gu] = lw;
        out.best_cand_idx.ptr[gu] = 0;
        if (root.terminated || lw > 3 || K <= 0) {
            return;
        }
        out.is_active.ptr[gu] = 1U;
        const int hero = root.current_player & 3;
        const int dlr = root.round.dealer & 3;
        const int rnd = root.round.round;
        const int hb = root.round.honba;
        const int kyo = root.round.kyotaku;
        const AgariCertRuleParams cr_g = agari_cert_rules_from_rule_config(
            rules,
            static_cast<int>(root.round.round_limit),
            kTargetScore * 100
        );
        u8 iw[4];
        for (int p = 0; p < 4; ++p) {
            iw[p] = static_cast<u8>(root.round.init_wind[p] & 3);
        }
        const float base_u = vgrp.eval_state(root, pf, cr_g).util[hero];

        // Extract exact legal candidate ordering matching desc_bk /
        // cand_action_id_bk.
        i8 d_tmp[125 * 16];
        const int lc = clamp_int(encode_action_descriptors_v71(root, 0ULL, nullptr, d_tmp), 0, 32);
        if (lc <= 0) {
            return;
        }
        int cand_aids[32];
        u8 hero_h34[34];
        for (int f = 0; f < 34; ++f) {
            hero_h34[f] = static_cast<u8>(std::max<i8>(0, root.players.hand[hero][f]));
        }
        const int hero_mc = static_cast<int>(root.players.meld_counts[hero]);
        for (int a = 0; a < lc; ++a) {
            const int aid = static_cast<int>(static_cast<u8>(d_tmp[a * 16]));
            cand_aids[a] = aid;
            int disc_t = -1;
            if (is_discard_action(aid)) {
                disc_t = aid;
            } else if (aid == kActionTsumogiri && root.round.last_draw >= 0) {
                disc_t = static_cast<int>(root.round.last_draw);
            } else if (is_fused_riichi_action(aid)) {
                const int inner = fused_riichi_discard_action(aid);
                disc_t =
                    (inner == kActionTsumogiri) ? static_cast<int>(root.round.last_draw) : inner;
            }
            if (disc_t >= 0 && disc_t < kTileTypesWithRed) {
                const int df = to_tile_type(disc_t);
                if (df >= 0 && df < 34 && hero_h34[df] > 0U) {
                    --hero_h34[df];
                    const bool ten =
                        (belief_detail::tenpai_mask_u8(tables, hero_h34, hero_mc) != 0ULL);
                    ++hero_h34[df];
                    out.keiten_tenpai_mask.ptr[gu * 32U + static_cast<std::size_t>(a)] =
                        ten ? 1U : 0U;
                }
            }
        }

        int nv = 0;
        if (world_valid_g_k != nullptr) {
            for (int k = 0; k < K; ++k) {
                nv += (world_valid_g_k[gu * ku + static_cast<std::size_t>(k)] != 0U) ? 1 : 0;
            }
        }
        const bool filt = (world_valid_g_k != nullptr && nv > 0);
        const u64 g_seed = seed + static_cast<u64>(g) * 0xBF58476D1CE4E5B9ULL;
        const bool analytical_lw0 = (lw == 0 && root.round.target < 0);

        float sum_u[32] = {};
        int cnt_valid = 0;
        for (int k = 0; k < K; ++k) {
            const std::size_t wk = gu * ku + static_cast<std::size_t>(k);
            const bool is_v = (!filt || world_valid_g_k[wk] != 0U);
            float* dst_wk = out.action_util.ptr + wk * 32U;
            if (!is_v) {
                for (int a = 0; a < lc; ++a) {
                    dst_wk[a] = base_u;
                }
                continue;
            }
            ++cnt_valid;
            const u64 wseed = splitmix64(g_seed ^ (static_cast<u64>(k) * 0x9E3779B97F4A7C15ULL));
            State st_k = root;
            inject_world_into_state_cpu(
                tables,
                rules,
                st_k,
                hero,
                worlds_g_k_4x37 + wk * 148U,
                wseed,
                false
            );

            if (analytical_lw0) {
                // Exact analytical live_wall == 0: conditional Houtei-Ron (+1 han) +
                // conditional Ryuukyoku Keiten across all 3 opponents (including
                // furiten Keiten payments!).
                i8 ind[kMaxDoraIndicators], ura[kMaxDoraIndicators], drows[2][kTileTypes] = {};
                dora_indicators_for_state(st_k, ind, ura);
                dora_rows(rules, ind, ura, drows);
                u64 rm[3] = {};
                u64 yak_m[3] = {};
                i32 p100[3][34] = {}, p100r[3][3] = {}, yak_fan[3][34] = {};
                int opp_ten_bits = 0;
                for (int o = 0; o < 3; ++o) {
                    const int op = (hero + 1 + o) & 3;
                    bool op_ten = false;
                    for (int f = 0; f < 34; ++f) {
                        if (st_k.players.can_win[op][f]) {
                            op_ten = true;
                            break;
                        }
                    }
                    if (op_ten) {
                        opp_ten_bits |= (1 << op);
                    }
                    if (is_furiten(st_k.players, op)) {
                        continue;
                    }
                    const bool rii = st_k.players.riichi[op];
                    const bool dr = st_k.players.double_riichi[op];
                    const bool ipp = st_k.players.ippatsu[op] && rii;
                    const bool op_dlr = (op == dlr);
                    i8 dora[kTileTypes];
                    select_dora(drows, rii, dora);
                    for (int t = 0; t < 34; ++t) {
                        if (!st_k.players.can_win[op][t]) {
                            continue;
                        }
                        const YakuValue yv = belief_detail::eval_seat_yaku(
                            tables,
                            rules,
                            st_k,
                            op,
                            st_k.players.hand_with_red[op],
                            t,
                            true,
                            dora
                        );
                        const bool yak = (yv.has_yaku && yv.fu == 0);
                        const i32 fu = yak ? 0 : ((yv.fu > 0) ? yv.fu : 30);
                        const i32 fan = yv.fan + (yak ? 0 : (ipp + dr + 1));  // Houtei +1 han!
                        p100[o][t] =
                            win_score(yaku_score(fan, fu, rules.enable_kiriage_mangan), op_dlr);
                        rm[o] |= 1ULL << static_cast<u32>(t);
                        if (yak) {
                            yak_m[o] |= 1ULL << static_cast<u32>(t);
                            yak_fan[o][t] = fan;
                        }
                        if (const int sr = belief_detail::red_suit(t); sr >= 0) {
                            const i32 fr = yak ? fan : (fan + (rules.use_red_fives ? 1 : 0));
                            p100r[o][sr] =
                                win_score(yaku_score(fr, fu, rules.enable_kiriage_mangan), op_dlr);
                        }
                    }
                }
                for (int a = 0; a < lc; ++a) {
                    const int aid = cand_aids[a];
                    float u_val = base_u;
                    int disc_t = -1;
                    if (is_discard_action(aid)) {
                        disc_t = aid;
                    } else if (aid == kActionTsumogiri && root.round.last_draw >= 0) {
                        disc_t = static_cast<int>(root.round.last_draw);
                    }
                    if (disc_t >= 0 && disc_t < kTileTypesWithRed) {
                        const int f = to_tile_type(disc_t);
                        const bool is_r5 = (disc_t >= 34);
                        const int sr = belief_detail::red_suit(f);
                        const u64 bit = 1ULL << static_cast<u32>(f);
                        const int nw = ((rm[0] & bit) != 0ULL) + ((rm[1] & bit) != 0ULL) +
                            ((rm[2] & bit) != 0ULL);
                        if (nw > 0) {
                            i32 sc[4];
                            for (int p = 0; p < 4; ++p) {
                                sc[p] = root.round.score[p] * 100;
                            }
                            if (nw >= 3 && rules.allow_double_ron &&
                                rules.enable_special_abortive_draw &&
                                rules.enable_triple_ron_abort) {
                                u_val = vgrp.eval_mlp_only(sc, iw, rnd, hb + 1, kyo, pf, cr_g)
                                            .util[hero];
                            } else {
                                bool first = true;
                                bool dw = false;
                                for (int o = 0; o < 3; ++o) {
                                    if ((rm[o] & bit) == 0ULL) {
                                        continue;
                                    }
                                    const int op = (hero + 1 + o) & 3;
                                    const int score_pts =
                                        (is_r5 && sr >= 0 ? p100r[o][sr] : p100[o][f]) * 100;
                                    const int hb_pts =
                                        (first || rules.multi_ron_all_honba) ? hb * 300 : 0;
                                    const int kyo_pts = first ? kyo * 1000 : 0;
                                    const bool is_yak = ((yak_m[o] & bit) != 0ULL);
                                    (void)belief_detail::apply_analytical_ron_payment(
                                        st_k,
                                        rules,
                                        op,
                                        hero,
                                        dlr,
                                        score_pts,
                                        hb_pts,
                                        kyo_pts,
                                        is_yak,
                                        is_yak ? yak_fan[o][f] : 0,
                                        sc
                                    );
                                    dw = dw || (op == dlr);
                                    first = false;
                                    if (!rules.allow_double_ron) {
                                        break;
                                    }
                                }
                                u_val = vgrp.eval_post_kyoku(
                                                sc,
                                                iw,
                                                dlr,
                                                rnd,
                                                dw,
                                                dw ? (hb + 1) : 0,
                                                0,
                                                pf,
                                                cr_g
                                )
                                            .util[hero];
                            }
                        } else {
                            // Exact conditional Nagashi Mangan / Keiten Ryuukyoku!
                            const bool h_ten =
                                out.keiten_tenpai_mask
                                    .ptr[gu * 32U + static_cast<std::size_t>(a)] != 0U;
                            const int full_m = opp_ten_bits | (h_ten ? (1 << hero) : 0);
                            i32 sc[4];
                            for (int p = 0; p < 4; ++p) {
                                sc[p] = root.round.score[p] * 100;
                            }
                            bool nag_flags[kPlayers];
                            bool any_nag = false;
                            for (int p = 0; p < kPlayers; ++p) {
                                bool nf = root.players.has_nagashi_mangan[p];
                                if (p == hero) {
                                    nf = nf && mahcu::is_terminal_or_honor(f);
                                }
                                nag_flags[p] = nf;
                                if (rules.enable_nagashi_mangan && nf) {
                                    any_nag = true;
                                }
                            }
                            if (any_nag) {
                                for (int w = 0; w < kPlayers; ++w) {
                                    if (!nag_flags[w]) {
                                        continue;
                                    }
                                    i32 pay100[kPlayers] = {};
                                    mahcu::tsumo_payments(
                                        w,
                                        dlr,
                                        mahcu::yaku_score(5, 30),
                                        0,
                                        pay100
                                    );
                                    for (int p = 0; p < kPlayers; ++p) {
                                        sc[p] += pay100[p] * 100;
                                    }
                                }
                            } else {
                                const int n_ten = std::popcount(static_cast<unsigned>(full_m));
                                if (n_ten > 0 && n_ten < 4) {
                                    const int gain = 3000 / n_ten;
                                    const int loss = 3000 / (4 - n_ten);
                                    for (int p = 0; p < 4; ++p) {
                                        sc[p] += (((full_m >> p) & 1) != 0) ? gain : -loss;
                                    }
                                }
                            }
                            const bool dlr_ten = (((full_m >> dlr) & 1) != 0);
                            u_val = vgrp.eval_post_kyoku(
                                            sc,
                                            iw,
                                            dlr,
                                            rnd,
                                            dlr_ten,
                                            hb + 1,
                                            kyo,
                                            pf,
                                            cr_g
                            )
                                        .util[hero];
                        }
                    } else {
                        // Haitei Tsumo (+1 han) or self-kan fallback via exact MahCu step!
                        State st_a = st_k;
                        u64 cseed = splitmix64(wseed ^ 0xC0271E5EEDULL);
                        u32 deal = 1U;
                        step_with_seed(tables, st_a, aid, cseed, deal, ecfg);
                        u_val = vgrp.eval_state(st_a, pf, cr_g).util[hero];
                    }
                    dst_wk[a] = u_val;
                    sum_u[a] += u_val;
                }
            } else {
                // Exact live_wall in {1, 2, 3} (or live_wall == 0 claim/call): resolve
                // every legal candidate action through MahCu's exact engine to kyoku
                // termination!
                for (int a = 0; a < lc; ++a) {
                    State st_a = st_k;
                    u64 cseed = splitmix64(wseed ^ 0xC0271E5EEDULL);
                    u32 deal = 1U;
                    const int pr = st_a.round.round;
                    const int ph = st_a.round.honba;
                    const int plw = vr2_detail::compute_live_wall(st_a);
                    step_with_seed(tables, st_a, cand_aids[a], cseed, deal, ecfg);
                    bool ended_k = vr2_detail::detect_kyoku_boundary(
                        st_a.terminated,
                        pr,
                        ph,
                        plw,
                        st_a.round.round,
                        st_a.round.honba,
                        vr2_detail::compute_live_wall(st_a)
                    );
                    for (int step_i = 0; step_i < 64 && !ended_k; ++step_i) {
                        const int act_m = lw3_detail::choose_endgame_le3_action(tables, st_a);
                        const int pr_m = st_a.round.round;
                        const int ph_m = st_a.round.honba;
                        const int plw_m = vr2_detail::compute_live_wall(st_a);
                        step_with_seed(tables, st_a, act_m, cseed, deal, ecfg);
                        ended_k = vr2_detail::detect_kyoku_boundary(
                            st_a.terminated,
                            pr_m,
                            ph_m,
                            plw_m,
                            st_a.round.round,
                            st_a.round.honba,
                            vr2_detail::compute_live_wall(st_a)
                        );
                    }
                    const AgariCertRuleParams lane_cr = agari_cert_rules_from_rule_config(
                        rules,
                        static_cast<int>(st_a.round.round_limit),
                        kTargetScore * 100
                    );
                    const float u_val = vgrp.eval_state(st_a, pf, lane_cr).util[hero];
                    dst_wk[a] = u_val;
                    sum_u[a] += u_val;
                }
            }
        }
        const float inv_v = 1.0F / static_cast<float>(std::max(1, cnt_valid));
        int best_a = 0;
        float best_u = -1.0e30F;
        for (int a = 0; a < lc; ++a) {
            const float mu = sum_u[a] * inv_v;
            out.mean_util.ptr[gu * 32U + static_cast<std::size_t>(a)] = mu;
            out.action_delta.ptr[gu * 32U + static_cast<std::size_t>(a)] = mu - base_u;
            if (mu > best_u) {
                best_u = mu;
                best_a = a;
            }
        }
        out.best_cand_idx.ptr[gu] = best_a;
    };

    if (G >= 4) {
        sp.pool().parallel_for_dynamic(G, 1, [&](int lo, int hi) {
            for (int g = lo; g < hi; ++g) {
                solve_root(g);
            }
        });
    } else {
        for (int g = 0; g < G; ++g) {
            solve_root(g);
        }
    }
    return out;
}

}  // namespace hydra3::tpu_host
