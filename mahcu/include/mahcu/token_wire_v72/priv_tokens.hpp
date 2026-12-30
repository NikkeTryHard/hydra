#pragma once

namespace mahcu {

// Encodes stem-privileged [39, 144] tokens = [39, 128] public + 16 privileged columns (cols 128..143).
// Strictly unordered wall multiset only (never ordered deck, per Baisero & Amato arXiv:2105.11674).
inline void encode_priv_tokens_v72(
    const Tables& tables,
    const State& state,
    const RuleConfig& rules,
    const V72EncodeMeta& meta,
    u16* out_priv_bf16
) noexcept {
    using namespace token_wire_detail;
    using namespace v71_detail;

    u16 pub128[kTokenFloatsV72];
    encode_actor_tokens_v72(tables, state, rules, meta, false, pub128, nullptr);
    std::memset(out_priv_bf16, 0, static_cast<std::size_t>(kPrivTokenFloatsV72) * sizeof(u16));
    for (int row = 0; row < kTokenCountV72; ++row) {
        std::memcpy(
            out_priv_bf16 + static_cast<std::size_t>(row) * kPrivTokenWidthV72,
            pub128 + static_cast<std::size_t>(row) * kTokenWidthV72,
            static_cast<std::size_t>(kTokenWidthV72) * sizeof(u16)
        );
    }

    auto put = [&](int row, int col, float v) {
        out_priv_bf16[row * kPrivTokenWidthV72 + col] = float_to_bfloat16_bits(v);
    };

    const int actor = static_cast<int>(state.current_player);
    const bool fact_a = meta.privq_factorization_a;
    const int ld = static_cast<int>(state.round.last_deck_ix);
    const int nd = static_cast<int>(state.round.next_deck_ix);
    const int wall_rem = clamp_int(nd - ld + 1, 0, 70);
    const int n_kan_doras = static_cast<int>(state.round.n_kan_doras);
    const int n_dora = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    // Unordered wall multiset counts (never order-dependent!).
    // When privq_factorization_a is enabled (VR-1B), emit strictly the unified unseen wall pool U
    // (live wall + unseen dead wall, excluding revealed omote dora & drawn rinshan tiles) so the
    // live-vs-dead wall partition is never leaked.
    int wall_bag[kTileTypes] = {};
    int wall_red5 = 0;
    if (fact_a) {
        int total_kans = 0;
        for (int p = 0; p < kPlayers; ++p) {
            total_kans += static_cast<int>(state.players.n_kan[p]);
        }
        if (total_kans > kMaxKansPerRound) {
            total_kans = kMaxKansPerRound;
        }
        u32 unseen_red_mask = 0U;
        const int raw_hi = (state.round.per_seat_queues != 0U) ? kFirstDrawIndex : nd;
        const int hi_c = (raw_hi < kPhysicalTiles) ? raw_hi : (kPhysicalTiles - 1);
        for (int ix = 0; ix <= hi_c; ++ix) {
            if (!deck_slot_is_unseen(ix, hi_c, n_kan_doras, total_kans, rules.enable_kan_dora)) {
                continue;
            }
            const int tile = static_cast<int>(state.round.deck[ix]);
            if (tile >= 0 && tile < kTileTypesWithRed) {
                ++wall_bag[to_tile_type(tile)];
                if (is_red_tile(tile)) {
                    unseen_red_mask |= static_cast<u32>(1U << static_cast<u32>(tile - 34));
                }
            }
        }
        wall_red5 = ((unseen_red_mask & 1U) ? 1 : 0) + ((unseen_red_mask & 2U) ? 1 : 0) +
            ((unseen_red_mask & 4U) ? 1 : 0);
    } else {
        const int hi_ix = (state.round.per_seat_queues != 0U)
            ? kFirstDrawIndex
            : ((nd < kPhysicalTiles) ? nd : (kPhysicalTiles - 1));
        const int lo_ix = (ld > 0) ? ld : 0;
        int live_left = wall_rem;
        for (int ix = hi_ix; ix >= lo_ix && live_left > 0; --ix) {
            const int tile = static_cast<int>(state.round.deck[ix]);
            if (tile >= 0 && tile < kTileTypesWithRed) {
                ++wall_bag[to_tile_type(tile)];
                if (is_red_tile(tile)) {
                    ++wall_red5;
                }
                --live_left;
            }
        }
    }

    // Dora & optional Ura-dora tile counts (VR-1B Factorization-A strips face-down ura-dora!).
    int dora_mult[kTileTypes] = {};
    int ura_mult[kTileTypes] = {};
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            ++dora_mult[v72_detail::dora_next_face(to_tile_type(di))];
        }
        if (!fact_a) {
            const int ui = static_cast<int>(state.round.ura_dora_indicators[d]);
            if (ui >= 0 && ui < kTileTypesWithRed) {
                ++ura_mult[v72_detail::dora_next_face(to_tile_type(ui))];
            }
        }
    }

    // Extract opponent waits & tenpai via v7.1 exact belief helper.
    BeliefTargetsV71 bel{};
    extract_belief_targets_v71(state, bel, &tables);

    // Precompute per-opponent summary stats first so tile col 124 and Hero/Match rows can read them.
    int opp_sh_arr[3] = {};
    int opp_dora_arr[3] = {};
    int opp_red_arr[3] = {};
    int opp_ura_arr[3] = {};
    int opp_wait_live_arr[3] = {};
    bool opp_fur_arr[3] = {};
    bool opp_tenpai_arr[3] = {};
    int hero_deal_in_to_opp[3] = {};
    int total_opp_tenpai = 0;
    int n_opps_iishanten = 0;
    int n_opps_dama_tenpai = 0;
    bool any_opp_furiten_tenpai = false;
    int sum_opp_dora_plus_red = 0;
    int max_opp_dora_plus_red = 0;
    int min_opp_shanten = 14;
    int sum_opp_live_waits = 0;
    int sum_opp_red5 = 0;

    const bool use_red = rules.use_red_fives;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) % kPlayers;
        int cnt34[kTileTypes];
        int red_cnt = 0;
        int opp_dora = 0;
        int ura_cnt = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            cnt34[f] = static_cast<int>(state.players.hand[op][f]);
            opp_dora += cnt34[f] * dora_mult[f];
            ura_cnt += cnt34[f] * ura_mult[f];
        }
        for (int r = 34; r < kTileTypesWithRed; ++r) {
            red_cnt += static_cast<int>(state.players.hand_with_red[op][r]);
        }
        const int op_mc = static_cast<int>(state.players.meld_counts[op]);
        for (int m = 0; m < op_mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[op][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                opp_dora += dora_mult[lo] + dora_mult[lo + 1] + dora_mult[lo + 2];
                ura_cnt += ura_mult[lo] + ura_mult[lo + 1] + ura_mult[lo + 2];
            } else if (tf >= 0 && tf < kTileTypes) {
                const int mult = meld_is_kan(mw) ? 4 : 3;
                opp_dora += mult * dora_mult[tf];
                ura_cnt += mult * ura_mult[tf];
            }
            if (use_red && meld_contains_red(mw)) {
                ++red_cnt;
            }
        }
        int sn = 8;
        int sp = 8;
        int so = 8;
        const int opp_sh = shanten_shapes_v71(
            tables,
            cnt34,
            static_cast<int>(state.players.meld_counts[op]),
            &sn,
            &sp,
            &so
        );
        const bool tenpai = bel.b2a_tenpai[o] != 0U;
        const bool fur = is_furiten(state.players, op);
        int opp_wait_live = 0;
        int deal_in_o = 0;
        for (int f = 0; f < kTileTypes; ++f) {
            if (((bel.b2b_waits[o] >> static_cast<u32>(f)) & 1ULL) != 0ULL) {
                opp_wait_live += wall_bag[f];
                if (!fur) {
                    deal_in_o += static_cast<int>(state.players.hand[actor][f]);
                }
            }
        }
        opp_sh_arr[o] = opp_sh;
        opp_dora_arr[o] = opp_dora;
        opp_red_arr[o] = red_cnt;
        opp_ura_arr[o] = ura_cnt;
        opp_wait_live_arr[o] = opp_wait_live;
        opp_fur_arr[o] = fur;
        opp_tenpai_arr[o] = tenpai;
        hero_deal_in_to_opp[o] = deal_in_o;

        if (tenpai) {
            ++total_opp_tenpai;
            if (!state.players.riichi[op] && state.players.is_hand_concealed[op]) {
                ++n_opps_dama_tenpai;
            }
            if (fur) {
                any_opp_furiten_tenpai = true;
            }
        }
        if (opp_sh == 1) {
            ++n_opps_iishanten;
        }
        const int dr = opp_dora + red_cnt;
        sum_opp_dora_plus_red += dr;
        if (dr > max_opp_dora_plus_red) {
            max_opp_dora_plus_red = dr;
        }
        if (opp_sh < min_opp_shanten) {
            min_opp_shanten = opp_sh;
        }
        sum_opp_live_waits += opp_wait_live;
        sum_opp_red5 += red_cnt;
    }

    // Tile rows 0..33: privileged extra cols kP+0..kP+15 (cols 128..143).
    constexpr int kP = kTokenWidthV72;
    int hero_deal_in_cnt = 0;
    int hero_nonfuriten_deal_in_cnt = 0;
    for (int f = 0; f < kTileTypes; ++f) {
        bool any_opp_wait = false;
        bool any_nf_danger = false;
        bool any_rii_wait = false;
        bool any_dama_wait = false;
        int max_dora_wait = 0;
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) % kPlayers;
            put(f, kP + o, static_cast<float>(state.players.hand[op][f]) * 0.25F);
            const bool w = ((bel.b2b_waits[o] >> static_cast<u32>(f)) & 1ULL) != 0ULL;
            put(f, kP + 4 + o, w ? 1.0F : 0.0F);
            const bool nfd = w && !opp_fur_arr[o];
            put(f, kP + 8 + o, nfd ? 1.0F : 0.0F);
            if (w) {
                any_opp_wait = true;
                if (state.players.riichi[op]) {
                    any_rii_wait = true;
                } else if (state.players.is_hand_concealed[op]) {
                    any_dama_wait = true;
                }
            }
            if (nfd) {
                any_nf_danger = true;
                const int dr = opp_dora_arr[o] + opp_red_arr[o];
                if (dr > max_dora_wait) {
                    max_dora_wait = dr;
                }
            }
        }
        put(f, kP + 3, static_cast<float>(wall_bag[f]) * 0.25F);
        put(f, kP + 7, static_cast<float>(ura_mult[f]) * 0.25F);
        put(f, kP + 11, any_nf_danger ? 1.0F : 0.0F);
        put(f, kP + 12, clampf(static_cast<float>(max_dora_wait) * 0.125F, 0.0F, 1.0F));
        put(f, kP + 13, any_rii_wait ? 1.0F : 0.0F);
        put(f, kP + 14, any_dama_wait ? 1.0F : 0.0F);
        if (any_opp_wait) {
            hero_deal_in_cnt += static_cast<int>(state.players.hand[actor][f]);
        }
        if (any_nf_danger) {
            hero_nonfuriten_deal_in_cnt += static_cast<int>(state.players.hand[actor][f]);
        }
    }

    // Opponent seat rows 35..37: cols kP+0..kP+15 (cols 128..143).
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) % kPlayers;
        const int row = 35 + o;
        put(row, kP + 0, clampf(fdiv_exact(static_cast<float>(opp_sh_arr[o]), 7.0F), 0.0F, 1.0F));
        put(row,
            kP + 1,
            clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F));
        put(row, kP + 2, opp_tenpai_arr[o] ? 1.0F : 0.0F);
        put(row, kP + 3, opp_fur_arr[o] ? 1.0F : 0.0F);
        put(row, kP + 4, clampf(fdiv_exact(static_cast<float>(opp_red_arr[o]), 3.0F), 0.0F, 1.0F));
        put(row, kP + 5, clampf(static_cast<float>(opp_dora_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row, kP + 6, clampf(static_cast<float>(opp_ura_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row,
            kP + 7,
            clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
        put(row,
            kP + 8,
            clampf(fdiv_exact(static_cast<float>(hero_deal_in_to_opp[o]), 14.0F), 0.0F, 1.0F));
        put(row, kP + 9, opp_sh_arr[o] == 1 ? 1.0F : 0.0F);
        put(row,
            kP + 10,
            (opp_tenpai_arr[o] && !state.players.riichi[op] && state.players.is_hand_concealed[op])
                ? 1.0F
                : 0.0F);
        put(row,
            kP + 11,
            clampf(static_cast<float>(opp_dora_arr[o] + opp_red_arr[o]) * 0.125F, 0.0F, 1.0F));
        put(row,
            kP + 12,
            !opp_fur_arr[o]
                ? clampf(static_cast<float>(opp_wait_live_arr[o]) * (1.0F / 32.0F), 0.0F, 1.0F)
                : 0.0F);
    }

    // Hero seat row 34 & Match row 38: cols kP+0..kP+15 (cols 128..143).
    put(34, kP + 0, clampf(fdiv_exact(static_cast<float>(hero_deal_in_cnt), 14.0F), 0.0F, 1.0F));
    put(34, kP + 4, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(34, kP + 8, hero_nonfuriten_deal_in_cnt > 0 ? 1.0F : 0.0F);
    put(34, kP + 9, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(34, kP + 10, clampf(static_cast<float>(sum_opp_dora_plus_red) * 0.125F, 0.0F, 1.0F));
    put(34,
        kP + 11,
        clampf(fdiv_exact(static_cast<float>(max_opp_dora_plus_red), 6.0F), 0.0F, 1.0F));
    put(34, kP + 12, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(34, kP + 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);

    put(38, kP + 0, clampf(fdiv_exact(static_cast<float>(wall_red5), 3.0F), 0.0F, 1.0F));
    put(38, kP + 1, fdiv_exact(static_cast<float>(total_opp_tenpai), 3.0F));
    put(38, kP + 2, fdiv_exact(static_cast<float>(wall_rem), 70.0F));
    put(38, kP + 8, clampf(fdiv_exact(static_cast<float>(min_opp_shanten), 7.0F), 0.0F, 1.0F));
    put(38, kP + 9, clampf(static_cast<float>(sum_opp_live_waits) * (1.0F / 32.0F), 0.0F, 1.0F));
    put(38, kP + 10, clampf(fdiv_exact(static_cast<float>(sum_opp_red5), 3.0F), 0.0F, 1.0F));
    put(38, kP + 11, fdiv_exact(static_cast<float>(n_opps_dama_tenpai), 3.0F));
    put(38, kP + 12, fdiv_exact(static_cast<float>(n_opps_iishanten), 3.0F));
    put(38, kP + 13, any_opp_furiten_tenpai ? 1.0F : 0.0F);
}

}  // namespace mahcu
