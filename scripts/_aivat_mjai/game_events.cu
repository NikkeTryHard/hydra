#include "types.cuh"
#include "util.cuh"

namespace hydra3::aivat {

void GameCtx::on_reach(const std::string& ln) {
    const int actor = json_get_int(ln, "actor", 0);
    if (actor >= 0 && actor < 4) {
        pending_riichi[actor] = true;
        st.players.riichi_declared[actor] = true;
    }
}

void GameCtx::on_dahai(const std::string& ln) {
    const int actor = json_get_int(ln, "actor", 0);
    const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
    const bool tsumogiri = json_get_bool(ln, "tsumogiri", false);
    if (actor >= 0 && actor < 4 && pai >= 0 && pai < 37) {
        sub_hand(actor, pai);
        const int f = tile_to_face(pai);
        discarded_face[actor][f] = true;
        temp_furiten[actor] = false;  // own discard clears temporary same-turn furiten
        // Check if any OTHER waiting player passed on this discard -> update temp/riichi furiten
        // (Wait: if someone rons, hora fires next; if not, anyone waiting on f becomes furiten!)
        const bool is_rii_disc = pending_riichi[actor];
        if (st.players.discard_counts[actor] < mahcu::kMaxRiverTiles) {
            st.players.river[actor][st.players.discard_counts[actor]++] =
                mahcu::river_pack_discard(pai, tsumogiri, is_rii_disc);
        }
        if (st.players.ippatsu[actor] && !is_rii_disc) {
            st.players.ippatsu[actor] = false;
        }
        pure_first_turn[actor] = false;
        after_kan_draw = false;
        prev_was_kakan = false;
        last_discard_tile = pai;
        ++turn_count;
        push_ev(
            actor,
            is_rii_disc ? mahcu::kPubEvRiichi
                        : (tsumogiri ? mahcu::kPubEvDiscTsumo : mahcu::kPubEvDiscTed),
            pai,
            0
        );
        // Update pass-furiten for other seats waiting on `f` (cleared on their own discard unless riichi)
        update_can_win_all();
        for (int q = 0; q < 4; ++q) {
            if (q == actor)
                continue;
            if (st.players.can_win[q][f]) {
                temp_furiten[q] = true;
                if (st.players.riichi[q])
                    riichi_furiten[q] = true;
            }
        }
    }
}

void GameCtx::on_reach_accepted(const std::string& ln) {
    const int actor = json_get_int(ln, "actor", 0);
    if (actor >= 0 && actor < 4) {
        pending_riichi[actor] = false;
        st.players.riichi[actor] = true;
        riichi_in_kyoku[actor] = true;
        st.players.ippatsu[actor] = true;
        if (!any_call_this_kyoku && st.players.discard_counts[actor] == 1) {
            st.players.double_riichi[actor] = true;
        }
        cur_scores[actor] -= 1000;
        ++kyotaku;
        st.round.score[actor] = cur_scores[actor] / 100;
        st.round.kyotaku = static_cast<mahcu::i8>(kyotaku);
        kyoku_base_u = eval_grp_util(grp, grand_kyoku, honba, kyotaku, cur_scores, hero);
    }
}

void GameCtx::on_call(std::string_view typ, const std::string& ln) {
    const int actor = json_get_int(ln, "actor", 0);
    const int target = json_get_int(ln, "target", 0);
    const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
    const auto consumed = json_get_tile_array(ln, "consumed");
    if (actor >= 0 && actor < 4 && pai >= 0 && pai < 37) {
        for (int ct : consumed)
            sub_hand(actor, ct);
        st.players.is_hand_concealed[actor] = false;
        called_in_kyoku[actor] = true;
        any_call_this_kyoku = true;
        for (int p = 0; p < 4; ++p)
            st.players.ippatsu[p] = false;

        bool has_red = mahcu::is_red_tile(pai);
        int lo = tile_to_face(pai);
        for (int ct : consumed) {
            if (mahcu::is_red_tile(ct))
                has_red = true;
            lo = std::min(lo, tile_to_face(ct));
        }
        const int src = (target - actor + 4) & 3;
        int act_id = mahcu::kActionPon;
        U32 ev_kind = mahcu::kPubEvPon;
        if (typ == "chi") {
            const int idx = std::clamp(tile_to_face(pai) - lo, 0, 2);
            act_id = (idx == 0)
                ? (has_red ? mahcu::kActionChiLRed : mahcu::kActionChiL)
                : (idx == 1 ? (has_red ? mahcu::kActionChiMRed : mahcu::kActionChiM)
                            : (has_red ? mahcu::kActionChiRRed : mahcu::kActionChiR));
            ev_kind = mahcu::kPubEvChi;
        } else if (typ == "pon") {
            act_id = has_red ? mahcu::kActionPonRed : mahcu::kActionPon;
            ev_kind = mahcu::kPubEvPon;
        } else {
            act_id = mahcu::kActionOpenKan;
            ev_kind = mahcu::kPubEvDaiminkan;
            after_kan_draw = true;
        }
        if (st.players.meld_counts[actor] < mahcu::kMaxMelds) {
            st.players.melds[actor][st.players.meld_counts[actor]++] =
                mahcu::meld_make(act_id, pai, src);
        }
        if (target >= 0 && target < 4 && st.players.discard_counts[target] > 0) {
            const int d_ix = st.players.discard_counts[target] - 1;
            st.players.river[target][d_ix] =
                static_cast<U16>(st.players.river[target][d_ix] | mahcu::kRiverGrayBit);
        }
        push_ev(actor, ev_kind, pai, lo);
    }
}

void GameCtx::on_ankan(const std::string& ln) {
    const int actor = json_get_int(ln, "actor", 0);
    const auto consumed = json_get_tile_array(ln, "consumed");
    if (actor >= 0 && actor < 4 && !consumed.empty()) {
        for (int ct : consumed)
            sub_hand(actor, ct);
        const int f = tile_to_face(consumed[0]);
        any_call_this_kyoku = true;
        for (int p = 0; p < 4; ++p)
            st.players.ippatsu[p] = false;
        if (st.players.meld_counts[actor] < mahcu::kMaxMelds) {
            st.players.melds[actor][st.players.meld_counts[actor]++] =
                mahcu::meld_make(37 + f, consumed[0], 0);
        }
        after_kan_draw = true;
        push_ev(actor, mahcu::kPubEvAnkan, consumed[0], f);
    }
}

void GameCtx::on_kakan(const std::string& ln) {
    const int actor = json_get_int(ln, "actor", 0);
    const int pai = parse_mjai_tile(json_get_str(ln, "pai"));
    if (actor >= 0 && actor < 4 && pai >= 0 && pai < 37) {
        sub_hand(actor, pai);
        const int f = tile_to_face(pai);
        any_call_this_kyoku = true;
        for (int p = 0; p < 4; ++p)
            st.players.ippatsu[p] = false;
        for (int m = 0; m < st.players.meld_counts[actor]; ++m) {
            const U16 mw = st.players.melds[actor][m];
            if (mahcu::meld_is_pon(mw) && mahcu::meld_target_type(mw) == f) {
                const int src = mahcu::meld_src(mw);
                st.players.melds[actor][m] = mahcu::meld_make(37 + f, pai, src);
                break;
            }
        }
        after_kan_draw = true;
        prev_was_kakan = true;
        last_discard_tile = pai;
        push_ev(actor, mahcu::kPubEvKakan, pai, f);
    }
}

void GameCtx::on_dora(const std::string& ln) {
    const int dm = parse_mjai_tile(json_get_str(ln, "dora_marker"));
    if (dm >= 0 && dm < 37 && n_unseen > 0) {
        // Tier-0B Exact Kan-Dora Flip Luck (E - obs over exact pre-reveal unseen34!)
        int u34[34] = {};
        for (int f = 0; f < 34; ++f)
            u34[f] = unseen37[f];
        u34[4] += unseen37[34];
        u34[13] += unseen37[35];
        u34[22] += unseen37[36];
        const double inv_n = 1.0 / static_cast<double>(n_unseen);

        int full34[4][34];
        for (int p = 0; p < 4; ++p)
            get_full_hand34(st, p, full34[p]);
        double exp_self = 0.0, exp_opp = 0.0;
        for (int ind = 0; ind < 34; ++ind) {
            if (u34[ind] <= 0)
                continue;
            const double pr = static_cast<double>(u34[ind]) * inv_n;
            const int df = dora_next_face(ind);
            exp_self += pr * static_cast<double>(full34[hero][df]);
            exp_opp += pr *
                static_cast<double>(
                           full34[(hero + 1) & 3][df] + full34[(hero + 2) & 3][df] +
                           full34[(hero + 3) & 3][df]
                );
        }
        const int obs_df = dora_next_face(tile_to_face(dm));
        const double obs_self = static_cast<double>(full34[hero][obs_df]);
        const double obs_opp = static_cast<double>(
            full34[(hero + 1) & 3][obs_df] + full34[(hero + 2) & 3][obs_df] +
            full34[(hero + 3) & 3][obs_df]
        );
        rec.l_dora_self += (exp_self - obs_self) * kyoku_grp_lev;
        rec.l_dora_opp += (exp_opp - obs_opp) * kyoku_grp_lev;

        if (unseen37[dm] > 0) {
            --unseen37[dm];
            --n_unseen;
        }
        if (n_dora_ind < mahcu::kMaxDoraIndicators) {
            st.round.dora_indicators[n_dora_ind++] = static_cast<mahcu::i8>(dm);
            st.round.n_kan_doras = static_cast<mahcu::i8>(std::max(0, n_dora_ind - 1));
        }
        push_ev(0, mahcu::kPubEvDoraReveal, dm, 0);
    }
}

void GameCtx::on_hora(const std::string& ln) {
    HoraEvent he{};
    he.actor = json_get_int(ln, "actor", 0);
    he.target = json_get_int(ln, "target", he.actor);
    const auto dvec = json_get_int_array(ln, "deltas");
    if (dvec.size() == 4U) {
        for (int p = 0; p < 4; ++p)
            he.deltas[p] = dvec[static_cast<Sz>(p)];
    }
    he.ura_markers = json_get_tile_array(ln, "ura_markers");
    const bool is_ts = (he.actor == he.target);
    he.win_tile = is_ts ? static_cast<int>(st.round.last_draw) : last_discard_tile;
    he.is_chankan = (!is_ts && prev_was_kakan);
    he.is_rinshan = (is_ts && after_kan_draw);
    he.is_haitei = (is_ts && !after_kan_draw && wall_rem == 0);
    he.is_houtei = (!is_ts && !prev_was_kakan && wall_rem == 0);
    he.is_tenhou =
        (is_ts && pure_first_turn[he.actor] && !any_call_this_kyoku && he.actor == oya &&
         !after_kan_draw);
    he.is_chiihou =
        (is_ts && pure_first_turn[he.actor] && !any_call_this_kyoku && he.actor != oya &&
         !after_kan_draw);
    pending_horas.push_back(std::move(he));
}

void GameCtx::on_ryukyoku(const std::string& ln) {
    kyoku_had_ryukyoku = true;
    const auto dvec = json_get_int_array(ln, "deltas");
    if (dvec.size() == 4U) {
        for (int p = 0; p < 4; ++p)
            ryukyoku_deltas[p] = dvec[static_cast<Sz>(p)];
    }
    // Detect kyuushu kyuuhai (never miscount suufon_renda!)
    const auto reason = json_get_str(ln, "reason");
    const bool is_kyuushu_reason =
        (reason == "kyuushu_kyuuhai" || reason == "kyushu_kyuhai");
    const bool is_other_known_abort = (!reason.empty() && !is_kyuushu_reason);
    if (is_kyuushu_reason ||
        (!is_other_known_abort && wall_rem >= 66 && !any_call_this_kyoku &&
         ryukyoku_deltas[0] == 0 && ryukyoku_deltas[1] == 0 && ryukyoku_deltas[2] == 0 &&
         ryukyoku_deltas[3] == 0)) {
        const int act = static_cast<int>(st.current_player);
        if (act == hero)
            ++rec.chal_style.kyuushu_taken;
        else
            ++rec.champ_style.kyuushu_taken;
    }
}

void GameCtx::on_end_kyoku() {
    // Update cur_scores after flushing kyoku
    std::array<int, 4> d_tot = ryukyoku_deltas;
    for (const auto& h : pending_horas) {
        for (int p = 0; p < 4; ++p)
            d_tot[p] += h.deltas[p];
    }
    flush_kyoku();
    for (int p = 0; p < 4; ++p)
        cur_scores[p] += d_tot[p];
}

void GameCtx::on_end_game() {
    flush_kyoku();
}

}  // namespace hydra3::aivat
