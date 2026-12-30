#pragma once
#include "config.hpp"

namespace hydra3::tpu_host {

namespace tok_packed_detail {

inline float flt(int v) noexcept {
    return static_cast<float>(v);
}

inline u16 bf16(float v) noexcept {
    return token_wire_detail::float_to_bfloat16_bits(v);
}

inline u16 bf16_b(bool cond) noexcept {
    return cond ? kBf16One : kBf16Zero;
}

inline u32 bit_u(bool cond, u32 shift) noexcept {
    return cond ? (1U << shift) : 0U;
}

inline u32 suji_code(u64 genbutsu_mask, int face) noexcept {
    if (face >= 27) {
        return 0U;
    }
    const int r = face % 9;
    const int b = face - r;
    if (r <= 2) {
        return ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 2U : 0U;
    }
    if (r >= 6) {
        return ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 2U : 0U;
    }
    const u32 lo = ((genbutsu_mask >> static_cast<u32>(b + r - 3)) & 1ULL) != 0ULL ? 1U : 0U;
    const u32 hi = ((genbutsu_mask >> static_cast<u32>(b + r + 3)) & 1ULL) != 0ULL ? 1U : 0U;
    return lo + hi;
}

inline u32 adj_kabe_q4(int f, const int seen[kTileTypes]) noexcept {
    if (f < 0 || f >= kTileTypes) {
        return 0U;
    }
    if (f >= 27) {
        return (seen[f] >= 3) ? 4U : ((seen[f] == 2) ? 2U : 0U);
    }
    const int r = f % 9;
    int n_sh = 0;
    int sum_sc = 0;
    if (r >= 2) {
        ++n_sh;
        const int s1 = seen[f - 2];
        const int s2 = seen[f - 1];
        sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
    }
    if (r <= 6) {
        ++n_sh;
        const int s1 = seen[f + 1];
        const int s2 = seen[f + 2];
        sum_sc += (s1 >= 4 || s2 >= 4) ? 2 : ((s1 >= 3 || s2 >= 3) ? 1 : 0);
    }
    return static_cast<u32>((n_sh == 1) ? (sum_sc * 2) : sum_sc);
}

inline u32 col108_code(float d) noexcept {
    if (d <= 0.0F) {
        return 0U;
    }
    if (d < 0.20F) {
        return 1U;
    }
    if (d < 0.375F) {
        return 2U;
    }
    return (d < 0.75F) ? 3U : 4U;
}

inline u32 turn_recency_code(int dcnt, u8 slot) noexcept {
    if (slot == 0xFFU) {
        return 0U;
    }
    return static_cast<u32>(clamp_int(dcnt - 1 - static_cast<int>(slot), 0, 31) + 1);
}

inline float unpack_recency_turn_f32(u32 code) noexcept {
    if (code == 0U) {
        return 0.0F;
    }
    const u32 age = (code - 1U) & 31U;
    float v = 1.0F;
    for (int b = 0; b < 5; ++b) {
        if (((age >> static_cast<u32>(b)) & 1U) != 0U) {
            v *= std::bit_cast<float>(kRecencyTurnExpBits[static_cast<std::size_t>(b)]);
        }
    }
    return v;
}

inline float unpack_recency_step_f32(u32 code) noexcept {
    if (code == 0U) {
        return 0.0F;
    }
    const u32 age = (code - 1U) & 255U;
    float v = 1.0F;
    for (int b = 0; b < 8; ++b) {
        if (((age >> static_cast<u32>(b)) & 1U) != 0U) {
            v *= std::bit_cast<float>(kRecencyStepExpBits[static_cast<std::size_t>(b)]);
        }
    }
    return v;
}

struct RiverHistPacked {
    int rstep = 0;
    u64 passed_mask[3] = {};
    u64 post_riichi_disc[kPlayers] = {};
    int riichi_step[kPlayers] = {-1, -1, -1, -1};
    int pc_tsumo_streak[kPlayers] = {};
    u8 has_pf_ted[kPlayers] = {};
    u64 pf_ted_mask[kPlayers] = {};
    int first_pr_slot[kPlayers] = {999, 999, 999, 999};
    int opp_disc_cnt[3][kTileTypes] = {};
    int opp_first_slot[3][kTileTypes] = {};
    int opp_post_riichi_ted[3][kTileTypes] = {};
    int opp_post_riichi_tsumo[3][kTileTypes] = {};
    u8 opp_disc_red5[3][kTileTypes] = {};
    u8 opp_post_call_disc[3][kTileTypes] = {};
    int opp_riichi_decl_face[3] = {-1, -1, -1};
    int uncalled_pon_cnt[3][kTileTypes] = {};
    int uncalled_chi_cnt[3][kTileTypes] = {};
    int uncalled_rec_i[3][kTileTypes] = {};
    int seat_tsumo_streak[kPlayers] = {};
    int seat_post_call_streak[kPlayers] = {};
    int seat_post_riichi_push[kPlayers] = {};
    int seat_red5_disc_cnt[kPlayers] = {};
    int open_mc[kPlayers] = {};
    u64 early_soto_mask = 0ULL;
    u64 genbutsu_full[3] = {};
    u32 active_threat_mask = 0U;
};

inline void scan_action_history(const State& state, int actor, RiverHistPacked& rh) noexcept {
    const int dealer = static_cast<int>(state.round.dealer);
    rh.rstep = clamp_int(static_cast<int>(state.round.round_step), 0, kActionHistoryLength);
    int r_idx[kPlayers] = {
        static_cast<int>(state.players.discard_counts[0]),
        static_cast<int>(state.players.discard_counts[1]),
        static_cast<int>(state.players.discard_counts[2]),
        static_cast<int>(state.players.discard_counts[3]),
    };
    u32 passed_done = 0U;
    u64 seen_discs = 0ULL;
    u8 seen_call[kPlayers] = {};
    u8 streak_done[kPlayers] = {};
    bool found_hist_riichi = false;
    const bool claim_win = state.round.target >= 0 && !state.round.kan_declared &&
        state.round.last_player >= 0 && state.round.last_player < kPlayers;
    const int claim_p = claim_win ? static_cast<int>(state.round.last_player) : -1;
    const int claim_dist = claim_win ? ((actor - claim_p) & 3) : 0;

    for (int stp = rh.rstep - 1; stp >= 0; --stp) {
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
            const bool live_claim = claim_win && (stp == rh.rstep - 1) && (a == claim_p);
            if (a != actor) {
                passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
            }
            if (tile >= 0 && tile < kTileTypesWithRed) {
                const u64 fbit = 1ULL << static_cast<u32>(to_tile_type(tile));
                for (int o = 0; o < 3; ++o) {
                    if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                        const int d_op = (((actor + 1 + o) & 3) - claim_p) & 3;
                        if (!live_claim || (d_op > 0 && d_op < claim_dist)) {
                            rh.passed_mask[o] |= fbit;
                        }
                    }
                }
                if (!live_claim) {
                    seen_discs |= fbit;
                }
                if (seen_call[a] == 0U) {
                    if (is_tsumo) {
                        if (streak_done[a] == 0U) {
                            ++rh.pc_tsumo_streak[a];
                        }
                    } else {
                        streak_done[a] = 1U;
                        rh.has_pf_ted[a] = 1U;
                        rh.pf_ted_mask[a] |= fbit;
                    }
                }
            }
        } else if (is_call) {
            if (a != actor) {
                passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
            }
            seen_call[a] = 1U;
            streak_done[a] = 1U;
        } else if (act == kActionRiichi) {
            if (rh.riichi_step[a] < 0) {
                rh.riichi_step[a] = stp;
                rh.post_riichi_disc[a] = seen_discs;
            }
            found_hist_riichi = true;
            for (int q = 0; q < kPlayers; ++q) {
                rh.first_pr_slot[q] = r_idx[q] + ((q == a) ? 1 : 0);
            }
        }
    }
    if (!found_hist_riichi) {
        int best_rt = 999;
        int best_off = kPlayers;
        for (int off = 0; off < kPlayers; ++off) {
            const int p = (dealer + off) & 3;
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
                const int p = (dealer + off) & 3;
                rh.first_pr_slot[p] = (off > best_off) ? best_rt : (best_rt + 1);
            }
        }
    }
}

inline void scan_rivers_packed(
    const State& state,
    const v71_detail::ContextV71& ctx,
    RiverHistPacked& rh
) noexcept {
    const int actor = ctx.actor;
    for (int o = 0; o < 3; ++o) {
        std::fill_n(rh.opp_first_slot[o], kTileTypes, -1);
    }
    scan_action_history(state, actor, rh);

    for (int rel = 0; rel < kPlayers; ++rel) {
        const int p = (actor + rel) & 3;
        const int dc = static_cast<int>(state.players.discard_counts[p]);
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                ++rh.open_mc[p];
            }
        }
        const bool soto_th = (rel >= 1) && (state.players.riichi[p] || rh.open_mc[p] >= 2);
        int last_ted = -1;
        for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
            const u16 rv = state.players.river[p][s];
            const int tile = river_tile(rv);
            if (tile < 0) {
                continue;
            }
            const int f = to_tile_type(tile);
            const bool tsumo = river_is_tsumogiri(rv);
            if (!tsumo) {
                last_ted = s;
            }
            if (is_red_tile(tile)) {
                ++rh.seat_red5_disc_cnt[p];
            }
            if (s >= rh.first_pr_slot[p] && !tsumo) {
                ++rh.seat_post_riichi_push[p];
            }
            if (rel >= 1) {
                const int o = rel - 1;
                ++rh.opp_disc_cnt[o][f];
                if (rh.opp_first_slot[o][f] < 0) {
                    rh.opp_first_slot[o][f] = s;
                }
                if (s >= rh.first_pr_slot[p]) {
                    ++(tsumo ? rh.opp_post_riichi_tsumo[o][f] : rh.opp_post_riichi_ted[o][f]);
                }
                if (is_red_tile(tile)) {
                    rh.opp_disc_red5[o][f] = 1U;
                }
                if (river_is_riichi(rv)) {
                    rh.opp_riichi_decl_face[o] = f;
                }
                if (mc > 0 && s + 4 >= dc) {
                    rh.opp_post_call_disc[o][f] = 1U;
                }
                if (soto_th && s < 6 && f < 27) {
                    const int rd = f % 9;
                    const int base = f - rd;
                    if (rd == 2 || rd == 3) {
                        for (int rr = 0; rr < rd; ++rr) {
                            rh.early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    } else if (rd == 5 || rd == 6) {
                        for (int rr = rd + 1; rr <= 8; ++rr) {
                            rh.early_soto_mask |= 1ULL << static_cast<u32>(base + rr);
                        }
                    }
                }
            }
            if (!river_is_called_away(rv)) {
                const int rec_i = clamp_int(18 - (dc - 1 - s), 0, 18);
                const int shimo = (p + 1) & 3;
                for (int orel = 1; orel < kPlayers; ++orel) {
                    const int op = (actor + orel) & 3;
                    if (op == p || state.players.riichi[op]) {
                        continue;
                    }
                    ++rh.uncalled_pon_cnt[orel - 1][f];
                    if (rec_i > rh.uncalled_rec_i[orel - 1][f]) {
                        rh.uncalled_rec_i[orel - 1][f] = rec_i;
                    }
                    if (op == shimo && f < 27) {
                        ++rh.uncalled_chi_cnt[orel - 1][f];
                    }
                }
            }
        }
        rh.seat_tsumo_streak[p] = (last_ted < 0) ? dc : (dc - 1 - last_ted);
        rh.seat_post_call_streak[p] = (mc > 0) ? rh.seat_tsumo_streak[p] : 0;
    }

    for (int p = 0; p < kPlayers; ++p) {
        if (rh.open_mc[p] == 0) {
            rh.pc_tsumo_streak[p] = 0;
            rh.has_pf_ted[p] = 0U;
            rh.pf_ted_mask[p] = 0ULL;
        }
    }
    for (int o = 0; o < 3; ++o) {
        const int op = (actor + 1 + o) & 3;
        rh.genbutsu_full[o] = ctx.own_disc_mask[op] |
            (state.players.riichi[op] ? rh.post_riichi_disc[op] : 0ULL) | rh.passed_mask[o];
        if (state.players.riichi[op] || rh.open_mc[op] >= 2) {
            rh.active_threat_mask |= 1U << static_cast<u32>(o);
        }
    }
}

struct TilePassOut {
    bool hero_is_tenpai_now = false;
    u64 tenpai_disc_mask = 0ULL;
    u64 own_wait_mask = 0ULL;
    float tile_danger34[kTileTypes] = {};
    float opp_danger[3][kTileTypes] = {};
};

}  // namespace tok_packed_detail

}  // namespace hydra3::tpu_host
