#pragma once

namespace hydra3::tpu_ext {
namespace detail {
inline EncodeStats encode_state_into_row(
    const mahcu::State& st,
    const mahcu::Tables& tables,
    const RowWritePointers& dst,
    ThreadScratch& sc_ws,
    bool force_encode_trivial
) noexcept {
    EncodeStats stats{};

    // Step 0: Fast trivial bypass check (unless caller forces full encoding for parity inspection).
    if (!force_encode_trivial) {
        int qa = -1;
        if (check_trivial_fast(st, qa)) {
            stats.is_trivial = true;
            stats.quick_action = qa;
            return stats;
        }
    }

    const int self = static_cast<int>(st.current_player) & 3;
    const int dealer = static_cast<int>(st.round.dealer) & 3;
    const int last_p = static_cast<int>(st.round.last_player);
    const int last_draw = static_cast<int>(st.round.last_draw);
    const int target = static_cast<int>(st.round.target);
    const int next_ix = static_cast<int>(static_cast<i8>(st.round.next_deck_ix));
    const int last_ix = static_cast<int>(st.round.last_deck_ix);
    const int round_step = static_cast<int>(st.round.round_step);
    const int n_kan_doras = mahcu::clamp_int(static_cast<int>(st.round.n_kan_doras), 0, 7);
    const int n_ind = std::min(1 + n_kan_doras, mahcu::kMaxDoraIndicators);
    const bool robbing =
        (st.round.kan_declared || st.round.can_robbing_kan) && (st.round.target >= 0);
    const bool after_kan = st.round.can_after_kan;

    EpsParsedState ps{};
    ps.self_seat = static_cast<u8>(self);
    ps.rel_dealer = static_cast<u8>((dealer - self + 4) & 3);
    const int kyoku_clamped = mahcu::clamp_int(static_cast<int>(st.round.round), 0, 11);
    ps.kyoku = static_cast<u8>(kyoku_clamped);
    ps.round_wind = static_cast<u8>(kyoku_clamped / 4);
    ps.honba = static_cast<u8>(mahcu::clamp_int(st.round.honba, 0, 16));
    ps.kyotaku = static_cast<u8>(mahcu::clamp_int(static_cast<int>(st.round.kyotaku), 0, 16));
    ps.remaining_wall = static_cast<u8>(mahcu::clamp_int(next_ix - last_ix + 1, 0, 70));
    ps.n_ind = static_cast<u8>(n_ind);
    ps.last_draw_t37 = static_cast<i8>(last_draw);

    extract_env_mask(st, ps.em0, ps.em1, ps.em2);

    for (int f = 0; f < 34; ++f) {
        ps.hand[f] = static_cast<u8>(std::max<int>(0, static_cast<int>(st.players.hand[self][f])));
        ps.visible[f] = 0U;
        ps.dora_mult[f] = 0U;
    }
    ps.hand_aka_mask = static_cast<u8>(
        ((st.players.hand_with_red[self][34] > 0) ? 1U : 0U) |
        ((st.players.hand_with_red[self][35] > 0) ? 2U : 0U) |
        ((st.players.hand_with_red[self][36] > 0) ? 4U : 0U)
    );

    u8 riichi_lvl[4] = {};
    for (int r = 0; r < 4; ++r) {
        const int abs_p = (self + r) & 3;
        ps.scores[r] = st.round.score[abs_p] * 100;
        ps.abs_seat[r] = static_cast<u8>(st.round.init_wind[abs_p] & 3);
        const bool r_acc = st.players.riichi[abs_p];
        const bool r_decl = (target >= 0) && st.players.riichi_declared[abs_p];
        const bool r_dbl = st.players.double_riichi[abs_p];
        riichi_lvl[r] = (r_acc || r_decl) ? (r_dbl ? 2U : 1U) : 0U;
    }
    ps.self_riichi = riichi_lvl[0];
    ps.self_ippatsu = st.players.ippatsu[self] ? 1U : 0U;
    ps.temp_furiten = st.players.furiten_by_pass[self] ? 1U : 0U;

    u8 ind_t37[5] = {0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU};
    u8 ind_aka_mask = 0U;
    for (int d = 0; d < n_ind; ++d) {
        const int di = static_cast<int>(st.round.dora_indicators[d]);
        ind_t37[d] = (di >= 0 && di < 37) ? static_cast<u8>(di) : 0xFFU;
        if (di >= 0 && di < 37) {
            const int df = mahcu::to_tile_type(di);
            ++ps.visible[df];
            ++ps.dora_mult[eps_dora_next(df)];
            if (di >= 34) {
                ind_aka_mask |= static_cast<u8>(1U << static_cast<u32>(di - 34));
            }
        }
    }

    EpsHistoryOut hist{};
    eps_parse_history(
        st,
        ps,
        sc_ws,
        dst,
        stats,
        riichi_lvl,
        ind_t37,
        ind_aka_mask,
        self,
        round_step,
        n_ind,
        hist
    );
    int& E = hist.E;
    const int E_stored = hist.E_stored;
    int& n_raw = hist.n_raw;
    int& n_kans_total = hist.n_kans_total;
    int& discarded_seat_mask = hist.discarded_seat_mask;
    auto& kan_kind_list = hist.kan_kind_list;
    // Decision kind & last event fields (includes Slice-B Kokushi Ankan Chankan last_kan_kind fix!)
    const bool can_disc_turn = (target < 0);
    if (can_disc_turn) {
        if (last_draw >= 0) {
            ps.decision_kind = 0U;  // TURN
            ps.last_ev_kind = 1U;  // DRAW
            ps.last_ev_seat = 0;
            ps.last_ev_tile = static_cast<i8>(mahcu::to_tile_type(last_draw));
            ps.last_ev_aka = (last_draw >= 34) ? 1U : 0U;
            ps.last_ev_rinshan = after_kan ? 1U : 0U;
            ps.last_kan_kind = 0U;
        } else {
            ps.decision_kind = 3U;  // POST_CALL_DAHAI
            ps.last_ev_kind = 0U;
            ps.last_ev_seat = -1;
            ps.last_ev_tile = -1;
            ps.last_ev_aka = 0U;
            ps.last_ev_rinshan = 0U;
            ps.last_kan_kind = 0U;
        }
    } else {
        ps.decision_kind = robbing ? 2U : 1U;  // CHANKAN vs RESPONSE
        ps.last_ev_kind = robbing ? 3U : 2U;  // KAN_ATTEMPT vs DISCARD
        ps.last_ev_seat = (last_p >= 0) ? static_cast<i8>((last_p - self + 4) & 3) : -1;
        ps.last_ev_tile = static_cast<i8>(mahcu::to_tile_type(target));
        ps.last_ev_aka = (target >= 34) ? 1U : 0U;
        ps.last_ev_rinshan = 0U;
        if (robbing) {
            const u8 lk = (n_kans_total > 0) ? kan_kind_list[n_kans_total - 1]
                                             : ((n_raw > 0) ? sc_ws.raw[n_raw - 1].kind : 5U);
            ps.last_kan_kind = (lk == 4U) ? 1U : ((lk == 3U) ? 3U : 2U);
        } else {
            ps.last_kan_kind = 0U;
        }
    }

    // Current 13-tile waits / ukeire
    int h_sum = 0;
    for (int f = 0; f < 34; ++f) {
        h_sum += static_cast<int>(ps.hand[f]);
    }
    const bool is_13 = (h_sum + static_cast<int>(ps.meld_cnt) * 3 == 13);
    u8 fixed_self[34] = {};
    for (int mi = 0; mi < static_cast<int>(ps.meld_cnt); ++mi) {
        const int f = static_cast<int>(ps.meld_base[mi]);
        if (ps.meld_kind[mi] == 0U) {
            ++fixed_self[f];
            ++fixed_self[f + 1];
            ++fixed_self[f + 2];
        } else {
            fixed_self[f] = static_cast<u8>(fixed_self[f] + ((ps.meld_kind[mi] == 1U) ? 3U : 4U));
        }
    }
    u8 cur_wait[34] = {};
    u8 cur_ukeire[34] = {};
    bool fur_disc = false;
    ShantenBaseCpu self_sb{};
    const int self_len_div3 = 4 - static_cast<int>(ps.meld_cnt);
    if (is_13 ||
        (ps.decision_kind == 0U && mask_bit(ps.em0, ps.em1, ps.em2, mahcu::kActionRiichi))) {
        init_shanten_base_cpu(tables, ps.hand, self_len_div3, self_sb);
    }
    if (is_13) {
        const int cur_sh_13 = self_sb.full.min_sh;
        for (int f = 0; f < 34; ++f) {
            if (static_cast<int>(ps.hand[f]) + static_cast<int>(fixed_self[f]) >= 4) {
                continue;
            }
            const int nsh = shanten_inc_1tile_cpu(
                tables,
                self_sb,
                f,
                static_cast<int>(ps.hand[f]),
                1,
                self_len_div3
            );
            if (nsh < cur_sh_13) {
                cur_ukeire[f] = 1U;
                if (cur_sh_13 == 0 && nsh == -1) {
                    cur_wait[f] = 1U;
                    if (((ps.own_river_mask >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                        fur_disc = true;
                    }
                }
            }
        }
    }

    // Write ROUND token (21 cats + 1 scalar + relation_attr[0])
    const int w_dl = static_cast<int>(ps.remaining_wall) - ((ps.decision_kind == 2U) ? 1 : 0);
    const int ahead = (ps.decision_kind == 1U || ps.decision_kind == 2U)
        ? ((4 - static_cast<int>(ps.last_ev_seat)) & 3)
        : 4;
    const int draws_left = (w_dl < ahead) ? 0 : ((w_dl - ahead) / 4 + 1);
    const bool west_poss =
        (ps.kyoku >= 7U && ps.kyoku < 11U && ps.scores[0] < 30000 && ps.scores[1] < 30000 &&
         ps.scores[2] < 30000 && ps.scores[3] < 30000);
    i32* rc = dst.round_cat;
    rc[0] = static_cast<i32>(ps.decision_kind) + 1;
    rc[1] = static_cast<i32>(ps.round_wind) + 1;
    rc[2] = static_cast<i32>(ps.kyoku) + 1;
    rc[3] = static_cast<i32>(ps.honba);
    rc[4] = static_cast<i32>(ps.kyotaku);
    rc[5] = mahcu::clamp_int(draws_left, 0, 18);
    rc[6] = mahcu::clamp_int(n_kans_total, 0, 4);
    rc[7] = (ps.remaining_wall == 0U) ? 1 : 0;
    rc[8] = (discarded_seat_mask != 0xF) ? 1 : 0;
    rc[9] = static_cast<i32>(ps.call_made);
    rc[10] = west_poss ? 1 : 0;
    rc[11] = fur_disc ? 1 : 0;
    rc[12] = (ps.temp_furiten != 0U && ps.self_riichi == 0U) ? 1 : 0;
    rc[13] = (ps.temp_furiten != 0U && ps.self_riichi != 0U) ? 1 : 0;
    rc[14] = static_cast<i32>(ps.last_ev_kind);
    rc[15] = (ps.last_ev_seat >= 0) ? (static_cast<i32>(ps.last_ev_seat) + 1) : 0;
    rc[16] = (ps.last_ev_tile >= 0) ? (static_cast<i32>(ps.canon_tile[ps.last_ev_tile]) + 1) : 0;
    rc[17] = static_cast<i32>(ps.last_ev_aka);
    rc[18] = static_cast<i32>(ps.last_ev_rinshan);
    rc[19] = static_cast<i32>(ps.last_kan_kind);
    rc[20] = (n_ind - 1 < n_kans_total) ? 1 : 0;
    dst.round_scalar[0] = bf16_pre(static_cast<float>(ps.remaining_wall) / 70.0F);

    std::memset(sc_ws.rel_attr[0], 0, kEpsRelAttrW * sizeof(i32));
    sc_ws.rel_attr[0][2] = E + 1;
    eps_encode_seat_tile_and_rel(
        ps,
        dst,
        sc_ws,
        hist,
        E_stored,
        E,
        st,
        self,
        riichi_lvl,
        cur_wait,
        cur_ukeire
    );
    EpsActionOut act{};
    if (eps_build_actions(
            ps,
            tables,
            dst,
            sc_ws,
            stats,
            self_sb,
            self_len_div3,
            force_encode_trivial,
            act
        )) {
        return stats;
    }
    const int n_act = act.n_act;
    const int n_trans = act.n_trans;
    const int n_trans_stored = act.n_trans_stored;
    const int n_act_stored = act.n_act_stored;
    const auto& win_exact = act.win_exact;

    eps_encode_transition_features(ps, tables, dst, sc_ws, act);
    // Step 4: ACTION_COLUMN, ACTION_EXACT, cand_mahcu_actions, and exact FP64 RulePrior
    int n_disc = 0;
    int n_call = 0;
    double q_max = -1.0e30;
    for (int ai = 0; ai < n_act; ++ai) {
        const LegalAct& la = sc_ws.legal[ai];
        if (ai < n_act_stored) {
            i32* col = dst.action_col + static_cast<std::size_t>(ai) * kEpsActionColW;
            const int tf = std::min(static_cast<int>(la.t_first), std::max(0, n_trans_stored - 1));
            const int tc_lim =
                std::min(static_cast<int>(la.t_cnt), std::max(0, n_trans_stored - tf));
            col[0] = 0;
            col[1] = static_cast<i32>(tf);
            col[2] = static_cast<i32>(tc_lim);
            col[3] = static_cast<i32>(la.role);
            col[4] =
                (static_cast<int>(la.base_act) < n_act_stored) ? static_cast<i32>(la.base_act) : -1;
            col[5] = std::min(static_cast<int>(la.rep), std::max(0, n_act_stored - 1));
            dst.cand_mahcu_actions[ai] = static_cast<i32>(la.mahcu_id);

            float* ae = dst.action_exact + static_cast<std::size_t>(ai) * kEpsActionExactW;
            if (la.kind == 7U || la.kind == 8U) {
                for (int k = 0; k < 10; ++k) {
                    ae[k] = win_exact[k];
                }
            } else if (la.kind == 6U) {
                const int rep = static_cast<int>(la.rep);
                for (int k = 0; k < 6; ++k) {
                    ae[k] = sc_ws.riichi_delta[rep][k];
                }
                for (int k = 6; k < 10; ++k) {
                    ae[k] = 0.0F;
                }
            } else {
                for (int k = 0; k < 10; ++k) {
                    ae[k] = 0.0F;
                }
            }
        }
        if (la.kind == 0U || la.kind == 6U) {
            ++n_disc;
            const int ft =
                std::min(static_cast<int>(sc_ws.legal[la.rep].t_first), std::max(0, n_trans - 1));
            const float sh_f = eps_unnorm_sh(static_cast<int>(sc_ws.sh_min[ft]));
            const float uk_f = eps_unnorm_uk(static_cast<int>(sc_ws.live_uk[ft]));
            const double q = -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
            if (q > q_max) {
                q_max = q;
            }
        } else if (la.kind == 1U || la.kind == 2U) {
            ++n_call;
        }
    }

    double exp_disc_sum = 0.0;
    if (n_disc >= 2) {
        for (int ai = 0; ai < n_act; ++ai) {
            const LegalAct& la = sc_ws.legal[ai];
            if (la.kind == 0U || la.kind == 6U) {
                const int ft = std::min(
                    static_cast<int>(sc_ws.legal[la.rep].t_first),
                    std::max(0, n_trans - 1)
                );
                const float sh_f = eps_unnorm_sh(static_cast<int>(sc_ws.sh_min[ft]));
                const float uk_f = eps_unnorm_uk(static_cast<int>(sc_ws.live_uk[ft]));
                const double q =
                    -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                exp_disc_sum += std::exp(q - q_max);
            }
        }
    }
    const double norm = (n_disc >= 2)
        ? (q_max + std::log(exp_disc_sum + 1.0e-300) - std::log(static_cast<double>(n_disc)))
        : 0.0;
    const bool single_grp = (n_disc == n_act) || (n_call == n_act);
    const double disc_shift =
        (!single_grp && n_disc > 0) ? std::log(static_cast<double>(n_disc)) : 0.0;
    const double call_shift =
        (!single_grp && n_call > 0) ? std::log(static_cast<double>(n_call)) : 0.0;

    auto z_of = [&](int ai) noexcept -> double {
        const LegalAct& la = sc_ws.legal[ai];
        double z = 0.0;
        if (la.kind == 0U || la.kind == 6U) {
            if (n_disc >= 2) {
                const int ft = std::min(
                    static_cast<int>(sc_ws.legal[la.rep].t_first),
                    std::max(0, n_trans - 1)
                );
                const float sh_f = eps_unnorm_sh(static_cast<int>(sc_ws.sh_min[ft]));
                const float uk_f = eps_unnorm_uk(static_cast<int>(sc_ws.live_uk[ft]));
                const double q =
                    -4.0 * static_cast<double>(sh_f) + 0.05 * static_cast<double>(uk_f);
                z = q - norm;
            }
            z -= disc_shift;
        } else if (la.kind == 1U || la.kind == 2U) {
            z -= call_shift;
        }
        return z;
    };

    double z_max = -1.0e30;
    for (int ai = 0; ai < n_act; ++ai) {
        const double z = z_of(ai);
        if (z > z_max) {
            z_max = z;
        }
    }
    double w_sum = 0.0;
    for (int ai = 0; ai < n_act; ++ai) {
        w_sum += std::exp(z_of(ai) - z_max);
    }
    for (int ai = 0; ai < n_act_stored; ++ai) {
        const float p = static_cast<float>(std::exp(z_of(ai) - z_max) / w_sum);
        dst.prior[ai] = (p > FLT_MIN) ? p : FLT_MIN;
    }

    if (n_act_stored < dst.max_act) {
        const std::size_t rem_a = static_cast<std::size_t>(dst.max_act - n_act_stored);
        const std::size_t off_a = static_cast<std::size_t>(n_act_stored);
        std::memset(
            dst.action_col + off_a * kEpsActionColW,
            0,
            rem_a * kEpsActionColW * sizeof(i32)
        );
        std::memset(
            dst.action_exact + off_a * kEpsActionExactW,
            0,
            rem_a * kEpsActionExactW * sizeof(float)
        );
        std::memset(dst.prior + off_a, 0, rem_a * sizeof(float));
        std::fill_n(dst.cand_mahcu_actions + off_a, rem_a, -1);
    }

    return stats;
}

inline RowWritePointers make_batch_slot_ptrs(EpsilonBatchBuffers& out, int slot) noexcept {
    const std::size_t s = static_cast<std::size_t>(slot);
    const std::size_t E = static_cast<std::size_t>(out.max_ev);
    const std::size_t S = static_cast<std::size_t>(kEpsFixed + out.max_ev);
    const std::size_t T = static_cast<std::size_t>(out.max_tr);
    const std::size_t A = static_cast<std::size_t>(out.max_act);

    RowWritePointers p{};
    p.round_cat = out.round_cat.data() + s * kEpsRoundCatW;
    p.round_scalar = out.round_scalar.data() + s;
    p.seat_cat = out.seat_cat.data() + s * 4U * kEpsSeatCatW;
    p.seat_scalar = out.seat_scalar.data() + s * 4U * kEpsSeatScalarW;
    p.tile_cat = out.tile_cat.data() + s * 34U * kEpsTileCatW;
    p.event_cat = (E > 0U) ? (out.event_cat.data() + s * E * kEpsEventCatW) : nullptr;
    p.event_scalar = (E > 0U) ? (out.event_scalar.data() + s * E) : nullptr;
    p.emit_rel_attr_only = out.rel_attr_only;
    p.rel_codes = out.rel_attr_only ? nullptr : (out.rel_codes.data() + s * S * S * 2U);
    p.rel_attr = out.rel_attr_only ? (out.rel_attr.data() + s * S * kEpsRelAttrW) : nullptr;
    p.trans_cat = out.trans_cat.data() + s * T * kEpsTransCatW;
    p.trans_scalar = out.trans_scalar.data() + s * T * kEpsTransScalarW;
    p.trans_code = out.trans_code.data() + s * T * kEpsFixed;
    p.discard_exact = out.discard_exact.data() + s * T * kEpsDiscardExactW;
    p.action_col = out.action_col.data() + s * A * kEpsActionColW;
    p.action_exact = out.action_exact.data() + s * A * kEpsActionExactW;
    p.prior = out.prior.data() + s * A;
    p.cand_mahcu_actions = out.cand_mahcu_actions.data() + s * A;
    p.max_ev = out.max_ev;
    p.max_tr = out.max_tr;
    p.max_act = out.max_act;
    p.rel_stride = kEpsFixed + out.max_ev;
    return p;
}
}  // namespace detail
}  // namespace hydra3::tpu_ext
