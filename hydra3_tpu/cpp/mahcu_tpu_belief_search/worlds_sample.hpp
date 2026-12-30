#pragma once

#include "belief_world_sample.hpp"

namespace hydra3::tpu_host {

// namespace belief_detail

struct SampledWorldsResult {
    int K = 0, riichi_mask = 0;
    std::vector<u8> worlds_4x37, world_valid;
    std::vector<i8> sampled_waits;
    int unseen_37[37] = {}, zone_sz[4] = {};
};

inline SampledWorldsResult sample_conserved_worlds_b1_b2(
    const Tables& tables,
    const State& state,
    const float* b1_4x37,
    const float* b2_3x34,
    int K,
    u64 seed,
    float defensive_temp = 1.35F,
    int defensive_count = 0,
    const RuleConfig& rules = RuleConfig::tenhou_houou(),
    bool enable_non_riichi_shanten_match = true,
    float b2_logit_bias = 0.0F,
    bool constructive_tenpai = false,
    bool b2_is_nwm = false
) {
    if (K < 0) {
        throw std::invalid_argument("sample_conserved_worlds_b1_b2: K must be >= 0");
    }
    SampledWorldsResult out{};
    out.K = K;
    out.worlds_4x37.assign(static_cast<std::size_t>(K) * 148U, 0U);
    out.world_valid.assign(static_cast<std::size_t>(K), 1U);
    out.sampled_waits.assign(static_cast<std::size_t>(K) * 3U, static_cast<i8>(-1));
    belief_detail::BeliefGameMeta meta{};
    belief_detail::build_belief_game_meta(state, rules, nullptr, nullptr, meta);
    if (K > 0) {
        belief_detail::hoist_belief_game_meta_caches(
            meta,
            b1_4x37,
            b2_3x34,
            b2_logit_bias,
            b2_is_nwm
        );
    }
    std::memcpy(out.unseen_37, meta.unseen_37, sizeof(out.unseen_37));
    std::memcpy(out.zone_sz, meta.zone_sz, sizeof(out.zone_sz));
    out.riichi_mask = meta.riichi_mask;
    const int def_n = (defensive_count < 0)
        ? ((K >= 4)
               ? clamp_int(static_cast<int>(std::lround(static_cast<float>(K) * 0.15F)), 1, K - 1)
               : 0)
        : clamp_int(defensive_count, 0, K);
    const float def_inv_t = 1.0F / std::max(defensive_temp, 1.0e-3F);
    const u8 rmask_u8 = static_cast<u8>(meta.riichi_mask & 7);

    for (int kw = 0; kw < K; ++kw) {
        const bool is_def = (kw >= K - def_n);
        u8 w4[4][37] = {};
        u8 constructed_mask = 0U;
        belief_detail::sample_one_conserved_world_raw(
            meta,
            b1_4x37,
            b2_3x34,
            seed,
            kw,
            is_def,
            def_inv_t,
            b2_logit_bias,
            w4,
            out.sampled_waits.data() + static_cast<std::size_t>(kw) * 3U,
            &tables,
            constructive_tenpai,
            b2_is_nwm,
            &state,
            &rules,
            &constructed_mask
        );
        const bool all_riichi_constructed =
            (rmask_u8 == 0U) || ((constructed_mask & rmask_u8) == rmask_u8);
        if (all_riichi_constructed) {
            out.world_valid[static_cast<std::size_t>(kw)] = 1U;
        } else {
            u8 mutated_opp_mask = 0U;
            out.world_valid[static_cast<std::size_t>(kw)] = belief_detail::repair_riichi_world_swar(
                                                                tables,
                                                                w4,
                                                                meta.riichi_mask,
                                                                meta.genb,
                                                                seed,
                                                                kw,
                                                                b1_4x37,
                                                                b2_3x34,
                                                                0.35F,
                                                                0.65F,
                                                                b2_logit_bias,
                                                                b2_is_nwm,
                                                                &mutated_opp_mask
                                                            )
                ? 1U
                : 0U;
            constructed_mask &= static_cast<u8>(~mutated_opp_mask);
        }
        if (enable_non_riichi_shanten_match) {
            belief_detail::refine_non_riichi_shanten_swar(
                tables,
                w4,
                meta,
                b1_4x37,
                b2_3x34,
                seed,
                kw,
                is_def,
                b2_logit_bias,
                &state,
                &rules,
                b2_is_nwm,
                constructed_mask
            );
        }
        std::memcpy(out.worlds_4x37.data() + static_cast<std::size_t>(kw) * 148U, w4, 148U);
    }
    return out;
}

inline bool inject_world_into_state_cpu(
    const Tables& tables,
    const RuleConfig& rules,
    State& s,
    int hero_seat,
    const u8* w4x37,
    u64 wall_seed,
    bool enable_per_seat_queues = true
) noexcept {
    const int hero = hero_seat & 3, tgt = s.round.target;
    const bool has_tgt = (tgt >= 0 && tgt < kTileTypesWithRed), kan_decl = s.round.kan_declared;

    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        const u8* src = w4x37 + static_cast<std::size_t>(rel - 1) * 37U;
        std::memset(s.players.hand[opp], 0, kTileTypes);
        std::memset(s.players.hand_with_red[opp], 0, kTileTypesWithRed);
        std::fill_n(s.players.hand_ids[opp], kMaxHandTiles, static_cast<i8>(-1));
        for (int t = 0, idp = 0; t < kTileTypesWithRed; ++t) {
            s.players.hand_with_red[opp][t] = static_cast<i8>(src[t]);
            s.players.hand[opp][to_tile_type(t)] =
                static_cast<i8>(s.players.hand[opp][to_tile_type(t)] + src[t]);
            for (int j = 0; j < src[t] && idp < kMaxHandTiles; ++j) {
                s.players.hand_ids[opp][idp++] = static_cast<i8>(t);
            }
        }
        hand_can_win_all(tables, s.players.hand_with_red[opp], s.players.can_win[opp]);
        u64 rmask = 0ULL;
        for (int i = 0; i < std::min<int>(s.players.discard_counts[opp], kMaxRiverTiles); ++i) {
            const u16 e = s.players.river[opp][i];
            if (e != kEmptyRiver) {
                rmask |=
                    1ULL << static_cast<u32>(to_tile_type(static_cast<int>(e & kRiverTileMask)));
            }
        }
        belief_detail::for_each_river_overflow_discard(s, opp, [&](int t, bool /*claimed*/) {
            rmask |= 1ULL << static_cast<u32>(to_tile_type(t));
        });
        const u64 pr_disc = belief_detail::compute_opp_pass_furiten_mask(s, opp);
        s.players.furiten_by_discard[opp] = s.players.furiten_by_pass[opp] = false;
        for (int f = 0; f < kTileTypes; ++f) {
            if (s.players.can_win[opp][f]) {
                s.players.furiten_by_discard[opp] |=
                    (((rmask >> static_cast<u32>(f)) & 1ULL) != 0ULL);
                s.players.furiten_by_pass[opp] |=
                    (((pr_disc >> static_cast<u32>(f)) & 1ULL) != 0ULL);
            }
        }
    }
    // Scrub hidden Double-Ron decisions & pre-computed Ron payouts/ura-dora
    // across all 4 seats.
    for (int p = 0; p < kPlayers; ++p) {
        s.pending_winners[p] = false;
        s.pending_rewards[p] = 0.0F;
    }

    int tot_kan = 0;
    for (int p = 0; p < kPlayers; ++p) {
        tot_kan += s.players.n_kan[p];
    }
    tot_kan = std::min(tot_kan, kMaxKansPerRound);
    const int n_kan_doras = static_cast<int>(s.round.n_kan_doras);
    const int n_ind = revealed_omote_dora_count(n_kan_doras, rules.enable_kan_dora);
    const int next_ix = clamp_int(s.round.next_deck_ix, -1, kPhysicalTiles - 1);
    const bool psq = (s.round.per_seat_queues != 0U);
    const int hi_c = psq ? kFirstDrawIndex : next_ix;
    int slots[kPhysicalTiles], n_sl = 0;
    bool uix_in_slots[kMaxDoraIndicators] = {};
    for (int d = 0; d <= hi_c; ++d) {
        const bool drn =
            psq && d >= kDeadWallTiles && static_cast<u8>(s.round.deck[d]) == kDrawnDeckSentinel;
        if (!drn && deck_slot_is_unseen(d, hi_c, n_kan_doras, tot_kan, rules.enable_kan_dora)) {
            if ((d & 1) == 0 && d < kFirstDoraIndicatorIndex) {
                const int ui = (kFirstDoraIndicatorIndex - 1 - d) >> 1;
                if (ui >= 0 && ui < n_ind && ui < kMaxDoraIndicators) {
                    uix_in_slots[ui] = true;
                }
            }
            slots[n_sl++] = d;
        }
    }
    const u8* wbag = w4x37 + 111U;
    int wr = 0;
    for (int t = 0; t < kTileTypesWithRed && wr < n_sl; ++t) {
        for (int j = 0; j < wbag[t] && wr < n_sl; ++j) {
            s.round.deck[slots[wr++]] = static_cast<i8>(t);
        }
    }
    // Scrub every unwritten unseen slot so true root.round.deck tiles can never
    // survive.
    for (int i = wr; i < n_sl; ++i) {
        s.round.deck[slots[i]] = static_cast<i8>(-1);
    }
    const bool wall_complete = (wr == n_sl);
    WallRng rng = wall_rng_init(wall_seed, 0U);
    for (int i = wr - 1; i > 0; --i) {
        std::swap(
            s.round.deck[slots[i]],
            s.round.deck[slots[rng_below(rng, static_cast<u32>(i + 1))]]
        );
    }
    for (int i = 0; i < kMaxDoraIndicators; ++i) {
        const int uix = kFirstDoraIndicatorIndex - 1 - 2 * i;
        s.round.ura_dora_indicators[i] =
            (wall_complete && i < n_ind && rules.enable_ura_dora && uix >= 0 && uix_in_slots[i])
            ? s.round.deck[uix]
            : static_cast<i8>(-1);
    }
    if (enable_per_seat_queues && !psq && next_ix >= kDeadWallTiles - 1 &&
        next_ix <= kFirstDrawIndex) {
        for (int ix = next_ix + 1; ix <= kFirstDrawIndex; ++ix) {
            s.round.deck[ix] = static_cast<i8>(kDrawnDeckSentinel);
        }
        const int d = kFirstDrawIndex - next_ix, dlr = s.round.dealer & 3;
        for (int p = 0; p < kPlayers; ++p) {
            s.round.seat_draw_cnt[p] = static_cast<u8>((d - ((p - dlr) & 3) + 3) >> 2);
        }
        s.round.per_seat_queues = 1U;
    }

    i8 ind[kMaxDoraIndicators], ura[kMaxDoraIndicators], drows[2][kTileTypes] = {};
    dora_indicators_for_state(s, ind, ura);
    dora_rows(rules, ind, ura, drows);
    auto set_yk = [&](int seat, int col, int tile, bool is_ron) {
        i8 dora[kTileTypes], h37[kTileTypesWithRed];
        select_dora(drows, s.players.riichi[seat], dora);
        std::memcpy(h37, s.players.hand_with_red[seat], kTileTypesWithRed);
        if (seat == hero && !is_ron && col == kWinCurrentTile && tile >= 0 && tile < 37 &&
            h37[tile] > 0) {
            --h37[tile];
        }
        const YakuValue yv =
            belief_detail::eval_seat_yaku(tables, rules, s, seat, h37, tile, is_ron, dora);
        s.players.has_yaku[seat][col] = yv.has_yaku;
        s.players.fan[seat][col] = yv.fan;
        s.players.fu[seat][col] = yv.fu;
    };
    for (int p = 0; p < kPlayers; ++p) {
        s.players.has_yaku[p][0] = s.players.has_yaku[p][1] = false;
        s.players.fan[p][0] = s.players.fan[p][1] = s.players.fu[p][0] = s.players.fu[p][1] = 0;
        if (p != hero) {
            clear_mask(s.players.legal_action_mask[p]);
        }
    }
    if (s.legal_action_mask[kActionTsumo] != 0U && s.round.last_draw >= 0) {
        set_yk(hero, kWinCurrentTile, s.round.last_draw, false);
    } else if (s.legal_action_mask[kActionRon] != 0U && has_tgt) {
        set_yk(hero, kWinCurrentTile, tgt, true);
    }
    const int last_p = s.round.last_player;
    if (!has_tgt || last_p < 0 || last_p >= kPlayers) {
        return wall_complete;
    }
    const int dist_h = (hero - last_p + 4) & 3, left_p = (last_p + 1) & 3, tt = to_tile_type(tgt);
    const bool h_ron = s.legal_action_mask[kActionRon] != 0U;
    const bool h_pon = s.legal_action_mask[kActionPon] || s.legal_action_mask[kActionPonRed] ||
        s.legal_action_mask[kActionOpenKan];
    const bool special_abort_block = rules.enable_special_abortive_draw &&
        (mahcu::is_four_wind_draw(s) || mahcu::is_four_kan_draw(s));
    bool is_ankan = false;
    if (kan_decl) {
        for (int m = 0; m < std::min<int>(s.players.meld_counts[last_p], kMaxMelds); ++m) {
            const u16 mw = s.players.melds[last_p][m];
            is_ankan |=
                (!meld_is_empty(mw) && meld_target_type(mw) == tt && meld_is_closed_kan(mw));
        }
    }
    for (int rel = 1; rel <= 3; ++rel) {
        const int opp = (hero + rel) & 3;
        if (opp == last_p) {
            continue;
        }
        bool ank_ok = true;
        if (is_ankan) {
            u8 h34[34];
            belief_detail::fold34(w4x37 + static_cast<std::size_t>(rel - 1) * 37U, h34);
            ank_ok = rules.enable_kokushi_ankan_chankan && s.players.meld_counts[opp] == 0 &&
                ((belief_detail::kokushi_mask(h34) >> static_cast<u32>(tt)) & 1ULL) != 0ULL;
        }
        const bool ron_open = h_ron && (((opp - last_p + 4) & 3) > dist_h);
        if (s.players.can_win[opp][tt] && !is_furiten(s.players, opp) && ank_ok) {
            if (ron_open) {
                set_yk(opp, kWinCurrentTile, tgt, true);
                if (s.players.has_yaku[opp][kWinCurrentTile] || s.round.is_haitei || kan_decl) {
                    s.players.legal_action_mask[opp][kActionRon] = 1U;
                } else {
                    s.players.furiten_by_pass[opp] = true;
                }
            } else {
                s.players.furiten_by_pass[opp] = true;
            }
        }
        if (!kan_decl && !s.round.is_haitei && !live_wall_is_empty(s) && !special_abort_block &&
            !s.players.riichi[opp]) {
            u8 tmp[kMaxActions];
            if (h_ron && !h_pon) {
                mask_for_pon_open_kan(s.players.hand_with_red[opp], tgt, kan_limit_reached(s), tmp);
                s.players.legal_action_mask[opp][kActionPon] = tmp[kActionPon];
                s.players.legal_action_mask[opp][kActionPonRed] = tmp[kActionPonRed];
                s.players.legal_action_mask[opp][kActionOpenKan] = tmp[kActionOpenKan];
            }
            if ((h_ron || h_pon) && opp == left_p) {
                mask_for_chi(s.players.hand_with_red[opp], tgt, tmp);
                for (int a = kActionChiL; a <= kActionChiRRed; ++a) {
                    s.players.legal_action_mask[opp][a] = tmp[a];
                }
            }
        }
    }
    if (!kan_decl && !live_wall_is_empty(s)) {
        const int dix = (s.round.per_seat_queues != 0U) ? peek_seat_draw_ix(
                                                              s.round.deck,
                                                              s.round.seat_draw_cnt,
                                                              s.round.dealer & 3,
                                                              left_p,
                                                              s.round.last_deck_ix
                                                          )
                                                        : next_ix;
        const int nt =
            (dix >= 0 && dix < kPhysicalTiles) ? static_cast<int>(s.round.deck[dix]) : -1;
        if (nt >= 0 && nt < 37 && s.players.can_win[left_p][to_tile_type(nt)]) {
            set_yk(left_p, kWinNextDraw, nt, false);
        }
    } else if (kan_decl && tot_kan < kMaxKansPerRound) {
        // P1-09: Rebuild kan declarer's kWinNextDraw against THIS world's injected
        // Rinshan tile and post-pass kan-dora/ura-dora flips (matching rules.hpp
        // kan()/pass()/draw_rinshan()).
        const int rix = kRinshanIndex + tot_kan;
        const int rt =
            (rix >= 0 && rix < kPhysicalTiles) ? static_cast<int>(s.round.deck[rix]) : -1;
        const bool rin_cw = (rt >= 0 && rt < kTileTypesWithRed) &&
            ((last_p != hero) ? s.players.can_win[last_p][to_tile_type(rt)]
                              : hand_can_ron(tables, s.players.hand_with_red[last_p], rt));
        if (rin_cw) {
            i8 dora[kTileTypes];
            select_dora(drows, s.players.riichi[last_p], dora);
            if (rules.enable_kan_dora) {
                const int n_kd = static_cast<int>(s.round.n_kan_doras);
                const int extra_kd = ((n_kd < tot_kan) ? 1 : 0) + (is_ankan ? 1 : 0);
                for (int step = 1; step <= extra_kd; ++step) {
                    const int dk = n_kd + step;
                    if (dk < kMaxDoraIndicators) {
                        const int kdix = kFirstDoraIndicatorIndex - 2 * dk;
                        if (kdix >= 1 && kdix < kPhysicalTiles) {
                            const int kind = static_cast<int>(s.round.deck[kdix]);
                            if (kind >= 0 && kind < kTileTypesWithRed) {
                                dora[dora_of_indicator(to_tile_type(kind))] += 1;
                            }
                            if (s.players.riichi[last_p] && rules.enable_ura_dora) {
                                const int kura = static_cast<int>(s.round.deck[kdix - 1]);
                                if (kura >= 0 && kura < kTileTypesWithRed) {
                                    dora[dora_of_indicator(to_tile_type(kura))] += 1;
                                }
                            }
                        }
                    }
                }
            }
            const YakuValue yv = belief_detail::eval_seat_yaku(
                tables,
                rules,
                s,
                last_p,
                s.players.hand_with_red[last_p],
                rt,
                false,
                dora
            );
            s.players.has_yaku[last_p][kWinNextDraw] = yv.has_yaku;
            s.players.fan[last_p][kWinNextDraw] = yv.fan;
            s.players.fu[last_p][kWinNextDraw] = yv.fu;
        }
    }
    return wall_complete;
}

}  // namespace hydra3::tpu_host
