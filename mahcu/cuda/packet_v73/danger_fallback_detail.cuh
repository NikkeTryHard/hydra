// Shared fallback max-danger computation when token extensions are disabled.
#pragma once

#include "cand_types_detail.cuh"
#include "common_detail.cuh"
#include "shanten_detail.cuh"

namespace mahcu::cuda_detail {

// Fallback max_danger_1meld[0..33] computation when out_tok_ext_bf16 == nullptr.
template <bool kFromFast>
__device__ __forceinline__ void compute_max_danger_fallback_warp(
    const fast::DeviceBatch& batch,
    const State* states,
    int game,
    int actor,
    int target,
    int last_player,
    u8 kan_declared,
    const int* live_or_unseen,
    DangerFallbackTmpV73& dt,
    float* out_max_danger,
    int lane
) noexcept {
    if (lane < 3) {
        dt.passed_mask[lane] = 0ULL;
        dt.genbutsu[lane] = 0ULL;
    }
    if (lane < kPlayers) {
        dt.own_disc[lane] = 0ULL;
        dt.post_rii[lane] = 0ULL;
        dt.open_mc[lane] = 0U;
        if constexpr (kFromFast) {
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            const u32 dm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kDiscAndMeta)];
            const u32 hz = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + lane)];
            dt.riichi[lane] = static_cast<u8>((f0 >> static_cast<u32>(lane)) & 1U);
            dt.dc[lane] = static_cast<u8>((dm >> static_cast<u32>(lane * 5)) & 31U);
            const int mcp = static_cast<int>((hz >> 24U) & 7U);
            int omc = 0;
            for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                const u16 mw = batch.melds[fast::aosoa_idx(game, 16, lane * kMaxMelds + m)];
                if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                    ++omc;
                }
            }
            dt.open_mc[lane] = static_cast<u8>(omc);
            u64 om = 0ULL;
            for (int s = 0; s < static_cast<int>(dt.dc[lane]) && s < kMaxRiverTiles; ++s) {
                const u16 rv = batch.river[fast::aosoa_idx(game, 96, lane * kMaxRiverTiles + s)];
                const int t = river_tile(rv);
                if (t >= 0) {
                    om |= 1ULL << static_cast<u32>(to_tile_type(t));
                }
            }
            dt.own_disc[lane] = om;
        } else {
            const State& st = states[game];
            dt.riichi[lane] = st.players.riichi[lane] ? 1U : 0U;
            dt.dc[lane] = static_cast<u8>(st.players.discard_counts[lane]);
            const int mcp = static_cast<int>(st.players.meld_counts[lane]);
            int omc = 0;
            for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                const u16 mw = st.players.melds[lane][m];
                if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                    ++omc;
                }
            }
            dt.open_mc[lane] = static_cast<u8>(omc);
            u64 om = 0ULL;
            for (int s = 0; s < static_cast<int>(dt.dc[lane]) && s < kMaxRiverTiles; ++s) {
                const u16 rv = st.players.river[lane][s];
                const int t = river_tile(rv);
                if (t >= 0) {
                    om |= 1ULL << static_cast<u32>(to_tile_type(t));
                }
            }
            dt.own_disc[lane] = om;
        }
        dt.r_idx[lane] = dt.dc[lane];
    }
    __syncwarp();

    if (lane == 0) {
        int rstep = 0;
        if constexpr (kFromFast) {
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            rstep = clamp_int(static_cast<int>((rp >> 16U) & 0xFFU), 0, kActionHistoryLength);
        } else {
            rstep =
                clamp_int(static_cast<int>(states[game].round.round_step), 0, kActionHistoryLength);
        }
        u32 passed_done = 0U;
        u64 seen_discs = 0ULL;
        const bool claim_disc_win =
            (target >= 0 && kan_declared == 0U && last_player >= 0 && last_player < kPlayers);
        const int claim_last_p = claim_disc_win ? last_player : -1;
        const int claim_dist_actor = claim_disc_win ? ((actor - claim_last_p) & 3) : 0;
        for (int stp = rstep - 1; stp >= 0; --stp) {
            int a = 0;
            int act = 0;
            int tg = -1;
            load_hist_entry_v73<kFromFast>(batch, states, game, stp, a, act, tg);
            if (a < 0 || a >= kPlayers) {
                continue;
            }
            const bool is_disc = (act >= 0 && act < kTileTypesWithRed) || act == kActionTsumogiri;
            const bool is_call =
                (act >= kActionPon && act <= kActionChiRRed) || is_self_kan_action(act);
            if (is_disc) {
                int tile = -1;
                if (dt.r_idx[a] > 0U) {
                    const u8 slot = static_cast<u8>(dt.r_idx[a] - 1U);
                    dt.r_idx[a] = slot;
                    if (static_cast<int>(slot) < kMaxRiverTiles) {
                        u16 rv = kEmptyRiver;
                        if constexpr (kFromFast) {
                            rv = batch.river[fast::aosoa_idx(
                                game,
                                96,
                                a * kMaxRiverTiles + static_cast<int>(slot)
                            )];
                        } else {
                            rv = states[game].players.river[a][slot];
                        }
                        tile = river_tile(rv);
                    }
                }
                if (tile < 0 && act >= 0 && act < kTileTypesWithRed) {
                    tile = act;
                }
                const bool is_live_claim_disc =
                    claim_disc_win && (stp == rstep - 1) && (a == claim_last_p);
                if (a != actor) {
                    passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
                }
                if (tile >= 0 && tile < kTileTypesWithRed) {
                    const u64 fbit = 1ULL << static_cast<u32>(to_tile_type(tile));
#pragma unroll
                    for (int o = 0; o < 3; ++o) {
                        if (((passed_done >> static_cast<u32>(o)) & 1U) == 0U) {
                            if (is_live_claim_disc) {
                                const int op = (actor + 1 + o) & 3;
                                const int dist_op = (op - claim_last_p) & 3;
                                if (dist_op > 0 && dist_op < claim_dist_actor) {
                                    dt.passed_mask[o] |= fbit;
                                }
                            } else {
                                dt.passed_mask[o] |= fbit;
                            }
                        }
                    }
                    if (!is_live_claim_disc) {
                        seen_discs |= fbit;
                    }
                }
            } else if (is_call) {
                if (a != actor) {
                    passed_done |= 1U << static_cast<u32>((a - actor + 3) & 3);
                }
            } else if (act == kActionRiichi) {
                if (dt.post_rii[a] == 0ULL) {
                    dt.post_rii[a] = seen_discs;
                }
            }
        }
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            dt.genbutsu[o] = dt.own_disc[op] | ((dt.riichi[op] != 0U) ? dt.post_rii[op] : 0ULL) |
                dt.passed_mask[o];
        }
    }
    __syncwarp();

    for (int f = lane; f < kTileTypes; f += 32) {
        const int sf = clamp_int(4 - live_or_unseen[f], 0, 4);
        float max_d1 = 0.0F;
#pragma unroll
        for (int o = 0; o < 3; ++o) {
            const int op = (actor + 1 + o) & 3;
            if (dt.riichi[op] == 0U && dt.open_mc[op] == 0U) {
                continue;
            }
            const float d_o = v73_detail::tile_danger_1opp(f, dt.genbutsu[o], sf);
            if (d_o > max_d1) {
                max_d1 = d_o;
            }
        }
        out_max_danger[f] = max_d1;
    }
    __syncwarp();
}

}  // namespace mahcu::cuda_detail
