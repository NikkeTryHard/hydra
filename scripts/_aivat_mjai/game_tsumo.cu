#include "encode_priv.cuh"
#include "types.cuh"
#include "util.cuh"

namespace hydra3::aivat {

void GameCtx::on_tsumo(const std::string& ln) {
    const int actor = json_get_int(ln, "actor", 0);
    const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
    if (actor < 0 || actor >= 4 || pai < 0 || pai >= 37 || n_unseen <= 0)
        return;

    // Pre-draw exact state (100% G^- measurable BEFORE seeing `pai`!)
    update_can_win_all();
    int u34[34] = {};
    for (int f = 0; f < 34; ++f)
        u34[f] = unseen37[f];
    u34[4] += unseen37[34];
    u34[13] += unseen37[35];
    u34[22] += unseen37[36];
    const double inv_n = 1.0 / static_cast<double>(n_unseen);

    int h34_pre[34];
    for (int f = 0; f < 34; ++f)
        h34_pre[f] = static_cast<int>(st.players.hand[actor][f]);
    const int mc = static_cast<int>(st.players.meld_counts[actor]);
    const int sh0 = mahcu::v71_detail::shanten_shapes_v71(
        tables,
        h34_pre,
        mc,
        nullptr,
        nullptr,
        nullptr
    );
    const bool is_haitei_draw = (!after_kan_draw && wall_rem == 1);
    const bool is_tenhou_draw =
        (pure_first_turn[actor] && !any_call_this_kyoku && actor == oya && !after_kan_draw);
    const bool is_chiihou_draw =
        (pure_first_turn[actor] && !any_call_this_kyoku && actor != oya && !after_kan_draw);
    const int pai_f = tile_to_face(pai);

    // Pre-draw check: is any opponent tenpai (and non-furiten)?
    bool any_opp_tenpai = false;
    bool opp_nonfur_wait[34] = {};
    bool hero_nonfur_wait[34] = {};
    for (int q = 0; q < 4; ++q) {
        if (q == actor)
            continue;
        const bool q_fur =
            st.players.furiten_by_discard[q] || st.players.furiten_by_pass[q];
        for (int f = 0; f < 34; ++f) {
            if (st.players.can_win[q][f]) {
                any_opp_tenpai = true;
                if (!q_fur) {
                    opp_nonfur_wait[f] = true;
                    if (q == hero)
                        hero_nonfur_wait[f] = true;
                }
            }
        }
    }

    // Tier-0B Exact Analytical Draw Luck Ledger (strictly 34-face redness-invariant except red5 handled cleanly via exact 37-tile loop for tsumo/forced_di!)
    // 1) Tsumo luck (when actor is tenpai: sh0 == 0)
    if (sh0 == 0) {
        double exp_ts_7d = 0.0, obs_ts_7d = 0.0;
        double exp_ts_mr = 0.0, obs_ts_mr = 0.0;
        for (int t = 0; t < 37; ++t) {
            const int cnt = unseen37[t];
            if (cnt <= 0 && t != pai)
                continue;
            const int f = tile_to_face(t);
            if (!st.players.can_win[actor][f])
                continue;
            int han = 0, fu = 0;
            bool is_ym = false;
            if (!eval_hand_no_ura(
                    actor,
                    t,
                    true,
                    st.players.riichi[actor],
                    st.players.double_riichi[actor],
                    st.players.ippatsu[actor],
                    after_kan_draw,
                    false,
                    is_haitei_draw,
                    false,
                    is_tenhou_draw,
                    is_chiihou_draw,
                    han,
                    fu,
                    is_ym
                )) {
                continue;
            }
            const int bp = mahcu::yaku_score(han, is_ym ? 0 : fu, false);
            const auto sc_w =
                apply_single_win_scores(cur_scores, actor, actor, oya, honba, kyotaku, bp);
            const Util4 du = eval_post_kyoku_util(
                                 grp,
                                 grand_kyoku,
                                 oya,
                                 honba,
                                 (actor == oya),
                                 0,
                                 sc_w,
                                 hero
                             ) -
                kyoku_base_u;
            if (cnt > 0) {
                const double p_t = static_cast<double>(cnt) * inv_n;
                exp_ts_7d += p_t * du.u7d;
                exp_ts_mr += p_t * du.umr;
            }
            if (t == pai) {
                obs_ts_7d = du.u7d;
                obs_ts_mr = du.umr;
            }
        }
        if (actor == hero) {
            rec.l_own_tsumo_7d += (exp_ts_7d - obs_ts_7d);
            rec.l_own_tsumo_mr += (exp_ts_mr - obs_ts_mr);
        } else {
            rec.l_opp_tsumo_7d += (exp_ts_7d - obs_ts_7d);
            rec.l_opp_tsumo_mr += (exp_ts_mr - obs_ts_mr);
        }
    }

    // 2) Shanten-improvement luck (when sh0 >= 1)
    if (sh0 >= 1) {
        double exp_imp = 0.0;
        double obs_imp = 0.0;
        for (int f = 0; f < 34; ++f) {
            const int cnt = u34[f];
            if (cnt <= 0 && f != pai_f)
                continue;
            ++h34_pre[f];
            const int sh1 = mahcu::v71_detail::shanten_shapes_v71(
                tables,
                h34_pre,
                mc,
                nullptr,
                nullptr,
                nullptr
            );
            --h34_pre[f];
            const double imp = (sh1 < sh0) ? 1.0 : 0.0;
            if (cnt > 0)
                exp_imp += (static_cast<double>(cnt) * inv_n) * imp;
            if (f == pai_f)
                obs_imp = imp;
        }
        const double delta_imp = (exp_imp - obs_imp) * kyoku_grp_lev;
        if (actor == hero) {
            if (sh0 == 1)
                rec.l_own_imp1 += delta_imp;
            else if (sh0 == 2)
                rec.l_own_imp2 += delta_imp;
            else
                rec.l_own_imp3 += delta_imp;
        } else {
            if (sh0 == 1)
                rec.l_opp_imp1 += delta_imp;
            else if (sh0 == 2)
                rec.l_opp_imp2 += delta_imp;
        }
    }

    // 3) Forced riichi-tsumogiri deal-in luck vs non-riichi danger/chance draw luck
    if (st.players.riichi[actor]) {
        // If actor is in riichi and doesn't tsumo `t`, forced tsumogiri deals into any non-furiten waiting opp!
        double exp_fdi_self = 0.0, obs_fdi_self = 0.0;
        double exp_fdi_toself = 0.0, obs_fdi_toself = 0.0;
        double exp_fdi_toother = 0.0, obs_fdi_toother = 0.0;
        for (int t = 0; t < 37; ++t) {
            const int cnt = unseen37[t];
            if (cnt <= 0 && t != pai)
                continue;
            const int f = tile_to_face(t);
            if (st.players.can_win[actor][f])
                continue;  // actor tsumos instead of discarding
            if (!opp_nonfur_wait[f])
                continue;

            // Compute exact deal-in delta (head-bump order from actor)
            std::array<int, 4> sc_r = cur_scores;
            bool any_ron = false;
            bool hero_won_ron = false;
            bool dealer_cont = false;
            bool gave_sticks = false;
            for (int off = 1; off <= 3; ++off) {
                const int q = (actor + off) & 3;
                const bool q_fur =
                    st.players.furiten_by_discard[q] || st.players.furiten_by_pass[q];
                if (q_fur || !st.players.can_win[q][f])
                    continue;
                int han = 0, fu = 0;
                bool is_ym = false;
                if (!eval_hand_no_ura(
                        q,
                        t,
                        false,
                        st.players.riichi[q],
                        st.players.double_riichi[q],
                        st.players.ippatsu[q],
                        false,
                        false,
                        false,
                        is_haitei_draw,
                        false,
                        false,
                        han,
                        fu,
                        is_ym
                    )) {
                    continue;
                }
                const int bp = mahcu::yaku_score(han, is_ym ? 0 : fu, false);
                const int mult = (q == oya) ? 6 : 4;
                const int hb_pay = gave_sticks ? 0 : (300 * honba);
                const int ky_pay = gave_sticks ? 0 : (1000 * kyotaku);
                const int pay = ceil100(bp * mult) + hb_pay;
                sc_r[actor] -= pay;
                sc_r[q] += pay + ky_pay;
                gave_sticks = true;
                any_ron = true;
                if (q == hero)
                    hero_won_ron = true;
                if (q == oya)
                    dealer_cont = true;
            }
            if (!any_ron)
                continue;
            const Util4 du = eval_post_kyoku_util(
                                 grp,
                                 grand_kyoku,
                                 oya,
                                 honba,
                                 dealer_cont,
                                 0,
                                 sc_r,
                                 hero
                             ) -
                kyoku_base_u;
            const double p_t = static_cast<double>(cnt) * inv_n;
            if (actor == hero) {
                if (cnt > 0)
                    exp_fdi_self += p_t * du.u7d;
                if (t == pai)
                    obs_fdi_self = du.u7d;
            } else if (hero_won_ron) {
                if (cnt > 0)
                    exp_fdi_toself += p_t * du.u7d;
                if (t == pai)
                    obs_fdi_toself = du.u7d;
            } else {
                if (cnt > 0)
                    exp_fdi_toother += p_t * du.u7d;
                if (t == pai)
                    obs_fdi_toother = du.u7d;
            }
        }
        rec.l_own_forced_di_7d += (exp_fdi_self - obs_fdi_self);
        rec.l_opp_forced_to_self_7d += (exp_fdi_toself - obs_fdi_toself);
        rec.l_opp_forced_to_other_7d += (exp_fdi_toother - obs_fdi_toother);
    } else {
        // Non-riichi drawn danger (for hero) / opp drawn hero-wait chance (for opp)
        if (actor == hero && any_opp_tenpai) {
            double exp_d = 0.0;
            for (int f = 0; f < 34; ++f) {
                if (opp_nonfur_wait[f] && u34[f] > 0) {
                    exp_d += static_cast<double>(u34[f]) * inv_n;
                }
            }
            const double obs_d = opp_nonfur_wait[pai_f] ? 1.0 : 0.0;
            rec.l_own_drawn_danger += (exp_d - obs_d) * kyoku_grp_lev;
        } else if (actor != hero) {
            double exp_c = 0.0;
            for (int f = 0; f < 34; ++f) {
                if (hero_nonfur_wait[f] && u34[f] > 0) {
                    exp_c += static_cast<double>(u34[f]) * inv_n;
                }
            }
            const double obs_c = hero_nonfur_wait[pai_f] ? 1.0 : 0.0;
            rec.l_opp_drawn_chance += (exp_c - obs_c) * kyoku_grp_lev;
        }
    }

    // Tier-1B: Pre-Draw-Gated Stratified GPU PrivQCritic Draw AIVAT!
    // Gate S = (drawer is tenpai || (drawer is in riichi && any opp is tenpai)) (100% G^- measurable!)
    const bool draw_gate =
        collect_privq && (sh0 == 0 || (st.players.riichi[actor] && any_opp_tenpai));
    if (draw_gate) {
        ++rec.privq_draw_events;
        // Partition exact 37-tile unseen pool into Critical Stratum C_h vs Brick Stratum B_h
        bool is_crit[37] = {};
        int brick_tiles[37] = {};
        int brick_cnts[37] = {};
        int n_brick_types = 0;
        int brick_total = 0;
        for (int t = 0; t < 37; ++t) {
            if (unseen37[t] <= 0)
                continue;
            const int f = tile_to_face(t);
            const bool crit = (sh0 == 0 && st.players.can_win[actor][f]) ||
                (st.players.riichi[actor] && opp_nonfur_wait[f]);
            if (crit) {
                is_crit[t] = true;
            } else {
                brick_tiles[n_brick_types] = t;
                brick_cnts[n_brick_types] = unseen37[t];
                ++n_brick_types;
                brick_total += unseen37[t];
            }
        }
        const int post_wall_rem = std::max(0, after_kan_draw ? wall_rem : (wall_rem - 1));
        const int hero_rel = (hero - actor + 4) & 3;
        std::array<U32, mahcu::kMaxEventsV72> ev_actor{};
        encode_ev_for_actor(actor, ev_actor);

        auto queue_post_draw = [&](int cand_t37, double w) {
            mahcu::State pst = st;
            pst.current_player = static_cast<mahcu::i8>(actor);
            pst.round.last_draw = static_cast<mahcu::i8>(cand_t37);
            ++pst.players.hand_with_red[actor][cand_t37];
            ++pst.players.hand[actor][tile_to_face(cand_t37)];
            int pu37[37];
            std::memcpy(pu37, unseen37, sizeof(pu37));
            if (pu37[cand_t37] > 0)
                --pu37[cand_t37];
            PrivQJobItem it{};
            it.game_idx = chunk_game_idx;
            it.kind = 1;
            it.hero_rel = hero_rel;
            it.weight = w;
            it.ev_len = ev_len;
            it.evs = ev_actor;
            encode_priv_tokens_factorA(
                tables,
                pst,
                pu37,
                std::max(0, n_unseen - 1),
                post_wall_rem,
                it.tok.data()
            );
            jobs.push_back(std::move(it));
        };

        // 1) Realized draw (weight = -1.0)
        queue_post_draw(pai, -1.0);
        // 2) Exact Critical Stratum
        for (int t = 0; t < 37; ++t) {
            if (is_crit[t] && unseen37[t] > 0) {
                queue_post_draw(t, static_cast<double>(unseen37[t]) * inv_n);
            }
        }
        // 3) Brick Stratum: K_B independent Philox samples from p(. | B_h)
        if (brick_total > 0 && k_brick > 0) {
            const double p_brick = static_cast<double>(brick_total) * inv_n;
            const double w_b = p_brick / static_cast<double>(k_brick);
            for (int kb = 0; kb < k_brick; ++kb) {
                int pick =
                    static_cast<int>(splitmix64(rng) % static_cast<U64>(brick_total));
                int chosen_t = brick_tiles[0];
                for (int bi = 0; bi < n_brick_types; ++bi) {
                    if (pick < brick_cnts[bi]) {
                        chosen_t = brick_tiles[bi];
                        break;
                    }
                    pick -= brick_cnts[bi];
                }
                queue_post_draw(chosen_t, w_b);
            }
        }
    }

    // Now apply the actual draw to state & unseen pool
    if (unseen37[pai] > 0) {
        --unseen37[pai];
        --n_unseen;
    }
    if (!after_kan_draw && wall_rem > 0) {
        --wall_rem;
    }
    add_hand(actor, pai);
    st.current_player = static_cast<mahcu::i8>(actor);
    st.round.last_draw = static_cast<mahcu::i8>(pai);
    prev_was_kakan = false;

    // Check kyuushu kyuuhai availability for style telemetry (pure first turn)
    if (pure_first_turn[actor] && !any_call_this_kyoku && !after_kan_draw) {
        int yao_kinds = 0;
        constexpr int kOrph[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
        for (int f : kOrph) {
            if (st.players.hand[actor][f] > 0)
                ++yao_kinds;
        }
        if (yao_kinds >= 9) {
            if (actor == hero)
                ++rec.chal_style.kyuushu_avail;
            else
                ++rec.champ_style.kyuushu_avail;
        }
    }
}

}  // namespace hydra3::aivat
