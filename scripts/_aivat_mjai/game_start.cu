#include "encode_priv.cuh"
#include "types.cuh"
#include "util.cuh"

namespace hydra3::aivat {

void GameCtx::on_start_kyoku(const std::string& ln) {
    flush_kyoku();
    mahcu::reset_state(st);
    const auto bak = json_get_str(ln, "bakaze");
    const int wind_idx = (bak == "S") ? 1 : (bak == "W" ? 2 : 0);
    const int kyoku_1 = json_get_int(ln, "kyoku", 1);
    grand_kyoku = wind_idx * 4 + (kyoku_1 - 1);
    honba = json_get_int(ln, "honba", 0);
    kyotaku = json_get_int(ln, "kyotaku", 0);
    oya = json_get_int(ln, "oya", 0);
    const auto sc_vec = json_get_int_array(ln, "scores");
    if (sc_vec.size() == 4U) {
        for (int p = 0; p < 4; ++p) {
            cur_scores[p] = sc_vec[static_cast<Sz>(p)];
            start_scores[p] = sc_vec[static_cast<Sz>(p)];
            st.round.score[p] = cur_scores[p] / 100;
        }
    }
    st.round.round = static_cast<mahcu::i8>(grand_kyoku);
    st.round.honba = honba;
    st.round.kyotaku = static_cast<mahcu::i8>(kyotaku);
    st.round.dealer = static_cast<mahcu::i8>(oya);
    for (int p = 0; p < 4; ++p) {
        st.round.init_wind[p] = static_cast<mahcu::i8>(p);
        st.round.seat_wind[p] = static_cast<mahcu::i8>((p - oya + 4) & 3);
        st.players.is_hand_concealed[p] = true;
        pure_first_turn[p] = true;
        pending_riichi[p] = false;
        called_in_kyoku[p] = false;
        riichi_in_kyoku[p] = false;
        temp_furiten[p] = false;
        riichi_furiten[p] = false;
        for (int f = 0; f < 34; ++f)
            discarded_face[p][f] = false;
    }
    any_call_this_kyoku = false;
    after_kan_draw = false;
    prev_was_kakan = false;
    last_discard_tile = -1;
    turn_count = 0;
    ev_len = 0;
    pending_horas.clear();
    kyoku_had_ryukyoku = false;
    ryukyoku_deltas = {0, 0, 0, 0};

    // Initialize exact 136-tile unseen pool
    for (int f = 0; f < 34; ++f)
        unseen37[f] = 4;
    unseen37[4] = 3;
    unseen37[13] = 3;
    unseen37[22] = 3;
    unseen37[34] = 1;
    unseen37[35] = 1;
    unseen37[36] = 1;
    n_unseen = 136;
    wall_rem = 70;

    const int dora0 = parse_mjai_tile(json_get_str(ln, "dora_marker"));
    n_dora_ind = 0;
    if (dora0 >= 0 && dora0 < 37) {
        st.round.dora_indicators[0] = static_cast<mahcu::i8>(dora0);
        n_dora_ind = 1;
        if (unseen37[dora0] > 0) {
            --unseen37[dora0];
            --n_unseen;
        }
        push_ev(0, mahcu::kPubEvDoraReveal, dora0, 0);
    }
    st.round.n_kan_doras = 0;

    const auto tehais = json_get_tehais(ln);
    for (int p = 0; p < 4; ++p) {
        for (int t : tehais[static_cast<Sz>(p)]) {
            if (t >= 0 && t < 37) {
                add_hand(p, t);
                if (unseen37[t] > 0) {
                    --unseen37[t];
                    --n_unseen;
                }
            }
        }
    }
    st.current_player = static_cast<mahcu::i8>(oya);
    in_kyoku = true;
    ++rec.kyokus;

    kyoku_grp_lev = compute_grp_leverage();
    kyoku_base_u = eval_grp_util(grp, grand_kyoku, honba, kyotaku, cur_scores, hero);

    // Tier-0B Exact Uniform-Deal Seat-Exchangeable Contrast (E[.] == 0 identically!)
    const int d0_next = (dora0 >= 0) ? dora_next_face(tile_to_face(dora0)) : -1;
    double sh_seat[4] = {};
    double dora_seat[4] = {};
    for (int p = 0; p < 4; ++p) {
        int c34[34];
        for (int f = 0; f < 34; ++f)
            c34[f] = static_cast<int>(st.players.hand[p][f]);
        sh_seat[p] = static_cast<double>(
            mahcu::v71_detail::shanten_shapes_v71(tables, c34, 0, nullptr, nullptr, nullptr)
        );
        int dc = static_cast<int>(st.players.hand_with_red[p][34]) +
            static_cast<int>(st.players.hand_with_red[p][35]) +
            static_cast<int>(st.players.hand_with_red[p][36]);
        if (d0_next >= 0)
            dc += c34[d0_next];
        dora_seat[p] = static_cast<double>(dc);
    }
    const double opp_sh_avg =
        (sh_seat[(hero + 1) & 3] + sh_seat[(hero + 2) & 3] + sh_seat[(hero + 3) & 3]) / 3.0;
    const double opp_dora_avg = (dora_seat[(hero + 1) & 3] + dora_seat[(hero + 2) & 3] +
                                 dora_seat[(hero + 3) & 3]) /
        3.0;
    // Sign convention: E - obs (higher hero shanten = unlucky -> positive credit; higher hero dora = lucky -> negative)
    rec.l_deal_sh_diff += (sh_seat[hero] - opp_sh_avg);
    rec.l_deal_dora_diff += (opp_dora_avg - dora_seat[hero]);
    rec.l_deal_sh_grp += (sh_seat[hero] - opp_sh_avg) * kyoku_grp_lev;
    rec.l_deal_dora_grp += (opp_dora_avg - dora_seat[hero]) * kyoku_grp_lev;

    // Tier-1A: Queue Frozen GPU PrivQCritic Kyoku-Start Deal AIVAT (1 realized + K phantom deals!)
    if (collect_privq && k_deal > 0) {
        ++rec.privq_deal_events;
        const int hero_rel = (hero - oya + 4) & 3;
        // 1) Realized deal (weight = -1.0)
        {
            PrivQJobItem it{};
            it.game_idx = chunk_game_idx;
            it.kind = 0;
            it.hero_rel = hero_rel;
            it.weight = -1.0;
            it.ev_len = 1;
            encode_ev_for_actor(oya, it.evs);
            encode_priv_tokens_factorA(tables, st, unseen37, n_unseen, 70, it.tok.data());
            jobs.push_back(std::move(it));
        }
        // 2) K uniform Philox-shuffled phantom deals (weight = +1/K each)
        std::array<int, 136> full_deck{};
        {
            int idx = 0;
            for (int f = 0; f < 34; ++f) {
                const int cnt = (f == 4 || f == 13 || f == 22) ? 3 : 4;
                for (int c = 0; c < cnt; ++c)
                    full_deck[static_cast<Sz>(idx++)] = f;
            }
            full_deck[static_cast<Sz>(idx++)] = 34;
            full_deck[static_cast<Sz>(idx++)] = 35;
            full_deck[static_cast<Sz>(idx++)] = 36;
        }
        const double w_ph = 1.0 / static_cast<double>(k_deal);
        for (int k = 0; k < k_deal; ++k) {
            // Partial Fisher-Yates for first 53 tiles (4*13 hands + 1 dora0)
            for (int i = 0; i < 53; ++i) {
                const Sz j =
                    static_cast<Sz>(i) + (splitmix64(rng) % (136U - static_cast<Sz>(i)));
                std::swap(full_deck[static_cast<Sz>(i)], full_deck[j]);
            }
            mahcu::State pst = st;
            std::memset(pst.players.hand, 0, sizeof(pst.players.hand));
            std::memset(pst.players.hand_with_red, 0, sizeof(pst.players.hand_with_red));
            int pu37[37] = {};
            for (int f = 0; f < 34; ++f)
                pu37[f] = 4;
            pu37[4] = 3;
            pu37[13] = 3;
            pu37[22] = 3;
            pu37[34] = 1;
            pu37[35] = 1;
            pu37[36] = 1;
            int pos = 0;
            for (int p = 0; p < 4; ++p) {
                for (int c = 0; c < 13; ++c) {
                    const int t = full_deck[static_cast<Sz>(pos++)];
                    ++pst.players.hand_with_red[p][t];
                    ++pst.players.hand[p][tile_to_face(t)];
                    --pu37[t];
                }
            }
            const int pd0 = full_deck[static_cast<Sz>(pos++)];
            pst.round.dora_indicators[0] = static_cast<mahcu::i8>(pd0);
            --pu37[pd0];

            PrivQJobItem it{};
            it.game_idx = chunk_game_idx;
            it.kind = 0;
            it.hero_rel = hero_rel;
            it.weight = w_ph;
            it.ev_len = 1;
            it.evs.fill(0U);
            it.evs[0] = std::bit_cast<U32>(mahcu::v72_detail::make_pub_event(
                static_cast<U32>((0 - oya + 4) & 3),
                mahcu::kPubEvDoraReveal,
                static_cast<U32>(pd0),
                0U,
                0U,
                0U
            ));
            encode_priv_tokens_factorA(tables, pst, pu37, 83, 70, it.tok.data());
            jobs.push_back(std::move(it));
        }
    }
}

}  // namespace hydra3::aivat
