#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mahcu/wire_v72/encode_context.hpp"

namespace mahcu {

inline void v72_encode_base_tokens(V72EncodeContext& c) {
    using namespace token_wire_detail;
    using namespace v71_detail;

    encode_actor_tokens_v71(
        *c.tables,
        *c.state,
        *c.rules,
        c.public_view,
        c.base64,
        c.shanten_out_opt
    );
    std::memset(c.out_bf16, 0, static_cast<std::size_t>(kTokenFloatsV72) * sizeof(u16));
    for (int row = 0; row < kTokenCountV72; ++row) {
        std::memcpy(
            c.out_bf16 + static_cast<std::size_t>(row) * kTokenWidthV72,
            c.base64 + static_cast<std::size_t>(row) * kTokenWidthV71,
            static_cast<std::size_t>(kTokenWidthV71) * sizeof(u16)
        );
    }
}

inline void v72_encode_history_and_rivers(V72EncodeContext& c) {
    using namespace token_wire_detail;
    using namespace v71_detail;

    const State& state = *c.state;
    const int actor = c.actor = static_cast<int>(state.current_player);
    const int dealer = c.dealer = static_cast<int>(state.round.dealer);
    const int round_idx = c.round_idx = static_cast<int>(state.round.round);
    c.round_wind = (round_idx / 4) % 4;
    const int n_dora = c.n_dora =
        clamp_int(1 + static_cast<int>(state.round.n_kan_doras), 1, kMaxDoraIndicators);
    const int rstep = c.rstep =
        clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);

    // Precompute seen[0..33], hero_is_tenpai_now from v7.1 base tokens (respects public_view!).
    auto& seen = c.seen;
    auto& hero_is_tenpai_now = c.hero_is_tenpai_now;
    hero_is_tenpai_now = false;
    const u16 bf_sh0 = c.bf_sh0 = float_to_bfloat16_bits(1.0F);
    c.bf_sh1 = float_to_bfloat16_bits(fdiv_exact(6.0F, 7.0F));
    for (int f = 0; f < kTileTypes; ++f) {
        const u16* r71 = c.base64 + f * kTokenWidthV71;
        seen[f] = static_cast<int>(v72_detail::bf16_bits_to_float(r71[4]) * 4.0F + 0.5F);
        if (r71[16] != 0U || r71[18] == bf_sh0) {
            hero_is_tenpai_now = true;
        }
    }

    auto& dora_mask = c.dora_mask;
    dora_mask = 0ULL;
    for (int d = 0; d < n_dora; ++d) {
        const int di = static_cast<int>(state.round.dora_indicators[d]);
        if (di >= 0 && di < kTileTypesWithRed) {
            dora_mask |= 1ULL << static_cast<u32>(v72_detail::dora_next_face(to_tile_type(di)));
        }
    }

    // Precompute per-player river analytics (strictly public!).
    auto& opp_disc_cnt = c.opp_disc_cnt;
    auto& opp_first_slot = c.opp_first_slot;
    auto& opp_post_riichi_ted = c.opp_post_riichi_ted;
    auto& opp_post_riichi_tsumo = c.opp_post_riichi_tsumo;
    auto& opp_disc_red5 = c.opp_disc_red5;
    auto& opp_post_call_disc = c.opp_post_call_disc;
    auto& opp_riichi_decl_face = c.opp_riichi_decl_face;
    auto& uncalled_pon_cnt = c.uncalled_pon_cnt;
    auto& uncalled_chi_cnt = c.uncalled_chi_cnt;
    auto& uncalled_recency = c.uncalled_recency;

    for (int r = 0; r < 3; ++r) {
        for (int f = 0; f < kTileTypes; ++f) {
            opp_first_slot[r][f] = -1;
        }
    }

    // Single backward scan of action_history[0..rstep-1]:
    // PASSED_THIS_CYCLE[0..2], riichi_step[0..3], post_riichi_disc[0..3],
    // post_call_tsumogiri_streak[0..3], has_pf_ted[0..3], pf_ted_mask[0..3],
    // and exact per-seat causal first_pr_slot[0..3] (captures same-turn ippatsu
    // pushes and Pon/Chi-desynchronized rivers; B-2a).
    int r_idx[kPlayers] = {
        static_cast<int>(state.players.discard_counts[0]),
        static_cast<int>(state.players.discard_counts[1]),
        static_cast<int>(state.players.discard_counts[2]),
        static_cast<int>(state.players.discard_counts[3])
    };
    u32 passed_done = 0U;
    auto& passed_mask = c.passed_mask;
    u64 seen_discs = 0ULL;
    auto& riichi_step = c.riichi_step;
    auto& post_riichi_disc = c.post_riichi_disc;
    u8 seen_call[kPlayers] = {0U, 0U, 0U, 0U};
    u8 streak_done[kPlayers] = {0U, 0U, 0U, 0U};
    auto& pc_tsumo_streak = c.pc_tsumo_streak;
    auto& has_pf_ted = c.has_pf_ted;
    auto& pf_ted_mask = c.pf_ted_mask;
    int first_pr_slot[kPlayers] = {999, 999, 999, 999};
    bool found_hist_riichi = false;

    const bool claim_disc_win =
        (state.round.target >= 0 && !state.round.kan_declared && state.round.last_player >= 0 &&
         state.round.last_player < kPlayers);
    const int claim_last_p = claim_disc_win ? static_cast<int>(state.round.last_player) : -1;
    const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;

    for (int stp = rstep - 1; stp >= 0; --stp) {
        const int a = static_cast<int>(state.round.action_history[0][stp]);
        if (a < 0 || a >= kPlayers) {
            continue;
        }
        const int act = static_cast<int>(state.round.action_history[1][stp]) & 0x7F;
        const int tg = static_cast<int>(state.round.action_history[2][stp]);
        const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
        const bool is_call =
            (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
        if (is_disc) {
            int tile = -1;
            bool is_tsumo = (tg == 1 || act == kActionTsumogiri);
            if (r_idx[a] > 0) {
                --r_idx[a];
                if (r_idx[a] < kMaxRiverTiles) {
                    const u16 rv = state.players.river[a][r_idx[a]];
                    tile = river_tile(rv);
                    if (tile >= 0) {
                        is_tsumo = river_is_tsumogiri(rv);
                    }
                }
            }
            if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                tile = act;
            }
            const bool is_live_claim_disc =
                claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            if (tile >= 0 && tile < kTileTypesWithRed) {
                const int face = to_tile_type(tile);
                const u64 fbit = 1ULL << static_cast<u32>(face);
                for (int o = 0; o < 3; ++o) {
                    if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                        if (is_live_claim_disc) {
                            const int op = (actor + 1 + o) & 3;
                            const int dist_op = (op - claim_last_p) & 3;
                            if (dist_op > 0 && dist_op < claim_dist_actor) {
                                passed_mask[o] |= fbit;
                            }
                        } else {
                            passed_mask[o] |= fbit;
                        }
                    }
                }
                if (!is_live_claim_disc) {
                    seen_discs |= fbit;
                }
                if (seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (streak_done[a] == 0U) {
                            ++pc_tsumo_streak[a];
                        }
                    } else {
                        streak_done[a] = 1U;
                        has_pf_ted[a] = 1U;
                        pf_ted_mask[a] |= fbit;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                const int o_a = (a - actor + 3) & 3;
                passed_done |= 1U << static_cast<u32>(o_a);
            }
            seen_call[a] = 1U;
            streak_done[a] = 1U;
        } else if (act == kActionRiichi) {
            if (riichi_step[a] < 0) {
                riichi_step[a] = stp;
                post_riichi_disc[a] = seen_discs;
            }
            found_hist_riichi = true;
            for (int q = 0; q < kPlayers; ++q) {
                first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
            }
        }
    }
    if (!found_hist_riichi) {
        int best_rt = 999;
        int best_off = kPlayers;
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (dealer + off) % kPlayers;
            const int dc = static_cast<int>(state.players.discard_counts[p]);
            for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                if (river_is_riichi(state.players.river[p][s])) {
                    if (s < best_rt) {
                        best_rt = s;
                        best_off = off;
                    }
                    break;
                }
            }
        }
        if (best_rt < 999) {
            for (int off = 0; off < kPlayers; ++off) {
                const int p = (dealer + off) % kPlayers;
                first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
            }
        }
    }

    // Per-opponent river scan + strictly public Uncalled-Tile Exposure.
    auto& seat_tsumo_streak = c.seat_tsumo_streak;
    auto& seat_post_call_streak = c.seat_post_call_streak;
    auto& seat_post_riichi_push = c.seat_post_riichi_push;
    auto& seat_red5_disc_cnt = c.seat_red5_disc_cnt;
    auto& own_disc_mask = c.own_disc_mask;
    auto& riichi_disc_slot = c.riichi_disc_slot;
    auto& suit_disc_cnt = c.suit_disc_cnt;
    auto& early_soto_mask = c.early_soto_mask;
    auto& open_mc = c.open_mc;

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int p = (actor + rel) % kPlayers;
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++open_mc[p];
            }
        }
        int last_ted = -1;
        for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            const bool rii = river_is_riichi(rv);
            const bool red = is_red_tile(tile);
            const bool called = river_is_called_away(rv);
            own_disc_mask[p] |= 1ULL << static_cast<u32>(f);
            ++suit_disc_cnt[p][f < 27 ? (f / 9) : 3];
            if (rii) {
                riichi_disc_slot[p] = s;
            }
            if (!tsumo) {
                last_ted = s;
            }
            if (red) {
                ++seat_red5_disc_cnt[p];
            }
            if (s >= first_pr_slot[p] && !tsumo) {
                ++seat_post_riichi_push[p];
            }

            if (rel >= 1) {
                const int o = rel - 1;
                ++opp_disc_cnt[o][f];
                if (opp_first_slot[o][f] < 0) {
                    opp_first_slot[o][f] = s;
                }
                if (s < 6 && f < 27 && (state.players.riichi[p] || open_mc[p] >= 2)) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2 || rd == 3) {
                        for (int rr = 0; rr < rd; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    } else if (rd == 5 || rd == 6) {
                        for (int rr = rd + 1; rr <= 8; ++rr) {
                            early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    }
                }
                if (s >= first_pr_slot[p]) {
                    if (tsumo) {
                        ++opp_post_riichi_tsumo[o][f];
                    } else {
                        ++opp_post_riichi_ted[o][f];
                    }
                }
                if (red) {
                    opp_disc_red5[o][f] = 1U;
                }
                if (rii) {
                    opp_riichi_decl_face[o] = f;
                }
                if (mc > 0 && s + 4 >= dc) {
                    opp_post_call_disc[o][f] = 1U;
                }
            }

            // Strictly public Uncalled-Tile Exposure: if this discard was NOT called away,
            // every other opponent who was NOT in Riichi could publicly have Pon'd it,
            // and shimocha (p+1)%4 could publicly have Chi'd it (if suited).
            if (!called) {
                const float rec = clampf(1.0F - static_cast<float>(dc - 1 - s) / 18.0F, 0.0F, 1.0F);
                const int shimo = (p + 1) % kPlayers;
                for (int orel = 1; orel < kPlayers; ++orel) {
                    const int op = (actor + orel) % kPlayers;
                    if (op == p || state.players.riichi[op]) {
                        continue;
                    }
                    ++uncalled_pon_cnt[orel - 1][f];
                    if (rec > uncalled_recency[orel - 1][f]) {
                        uncalled_recency[orel - 1][f] = rec;
                    }
                    if (op == shimo && f < 27) {
                        ++uncalled_chi_cnt[orel - 1][f];
                    }
                }
            }
        }
        seat_tsumo_streak[p] = (last_ted < 0) ? dc : (dc - 1 - last_ted);
        seat_post_call_streak[p] = (mc > 0) ? seat_tsumo_streak[p] : 0;
    }

    for (int p = 0; p < kPlayers; ++p) {
        if (open_mc[p] == 0) {
            pc_tsumo_streak[p] = 0;
            has_pf_ted[p] = 0U;
            pf_ted_mask[p] = 0ULL;
        }
    }

    auto& genbutsu_full = c.genbutsu_full;
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        genbutsu_full[o] = own_disc_mask[op] |
            (state.players.riichi[op] ? post_riichi_disc[op] : 0ULL) | passed_mask[o];
    }
}

}  // namespace mahcu
