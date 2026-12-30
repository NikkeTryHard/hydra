// Warp-cooperative hero seen-count and dora-multiplier loader.
#pragma once

#include "common_detail.cuh"
#include "priv_scratch_detail.cuh"

namespace mahcu::cuda_detail {

// Shared warp-cooperative loader for hero hand37, cur_melds, omote_dora, live_or_unseen,
// own_disc_mask_actor, and n_opp_threat. Computes exact seen[0..33] directly from state/batch
// so standalone callers never depend on pre-populated tok_v72_pub_bf16[f, 4].
template <bool kFromFast>
__device__ __forceinline__ void load_hero_seen_and_dora_warp(
    const fast::DeviceBatch& batch,
    const State* states,
    int game,
    int actor,
    const i8* base_h37,
    u32* seen_u32_tmp,
    int* out_live_or_unseen,
    i8* out_omote_dora,
    int& out_unseen_total,
    u64& out_own_disc_actor,
    int& out_n_opp_threat,
    int lane
) noexcept {
    for (int f = lane; f < kTileTypes; f += 32) {
        out_omote_dora[f] = 0;
        seen_u32_tmp[f] = 0U;
    }
    __syncwarp();

    if constexpr (kFromFast) {
        (void)states;
        if (lane == 0) {
            const fast::ColdMeta& cm = batch.cold[game];
            const u32 rp = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kRoundPack)];
            const int n_d =
                clamp_int(1 + static_cast<int>((rp >> 24U) & 7U), 1, kMaxDoraIndicators);
            for (int d = 0; d < n_d; ++d) {
                const int di = static_cast<int>(cm.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int dif = to_tile_type(di);
                    const int df = v72_detail::dora_next_face(dif);
                    out_omote_dora[df] = static_cast<i8>(out_omote_dora[df] + 1);
                    atomicAdd(&seen_u32_tmp[dif], 1U);
                }
            }
            const u32 f0 = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kFlags0)];
            int nt = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                const bool rii = ((f0 >> static_cast<u32>(op)) & 1U) != 0U;
                int omc = 0;
                const u32 hz_p =
                    batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + op)];
                const int mcp = static_cast<int>((hz_p >> 24U) & 7U);
                for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                    const u16 mw = batch.melds[fast::aosoa_idx(game, 16, op * kMaxMelds + m)];
                    if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                        ++omc;
                    }
                }
                if (rii || omc >= 2) {
                    ++nt;
                }
            }
            out_n_opp_threat = nt;
        }
        const u32 dm = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kDiscAndMeta)];
        u64 my_riv = 0ULL;
        const int dc_act = static_cast<int>((dm >> static_cast<u32>(actor * 5)) & 31U);
        if (lane < dc_act && lane < kMaxRiverTiles) {
            const u16 rv = batch.river[fast::aosoa_idx(game, 96, actor * kMaxRiverTiles + lane)];
            const int t = river_tile(rv);
            if (t >= 0) {
                my_riv = 1ULL << static_cast<u32>(to_tile_type(t));
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            my_riv |= __shfl_xor_sync(kFullWarpMask, my_riv, off);
        }
        if (lane == 0) {
            out_own_disc_actor = my_riv;
        }
        if (lane < kPlayers * kMaxMelds) {
            const int p = lane >> 2;
            const int m = lane & 3;
            const u32 hz_p = batch.hot[fast::aosoa_idx(game, fast::kHotWords, fast::kHandZ0 + p)];
            if (m < static_cast<int>((hz_p >> 24U) & 7U)) {
                const u16 mw = batch.melds[fast::aosoa_idx(game, 16, lane)];
                if (!meld_is_empty(mw)) {
                    const int tf = meld_target_type(mw);
                    if (meld_is_chi(mw)) {
                        const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                        atomicAdd(&seen_u32_tmp[lo], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 1], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 2], 1U);
                    } else if (tf >= 0 && tf < kTileTypes) {
                        atomicAdd(&seen_u32_tmp[tf], meld_is_kan(mw) ? 4U : 3U);
                    }
                }
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>((dm >> static_cast<u32>(p * 5)) & 31U)) {
                const u16 rv = batch.river[fast::aosoa_idx(game, 96, i)];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int t = river_tile(rv);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        atomicAdd(&seen_u32_tmp[to_tile_type(t)], 1U);
                    }
                }
            }
        }
    } else {
        (void)batch;
        const State& st = states[game];
        if (lane == 0) {
            const int n_d =
                clamp_int(1 + static_cast<int>(st.round.n_kan_doras), 1, kMaxDoraIndicators);
            for (int d = 0; d < n_d; ++d) {
                const int di = static_cast<int>(st.round.dora_indicators[d]);
                if (di >= 0 && di < kTileTypesWithRed) {
                    const int dif = to_tile_type(di);
                    const int df = v72_detail::dora_next_face(dif);
                    out_omote_dora[df] = static_cast<i8>(out_omote_dora[df] + 1);
                    atomicAdd(&seen_u32_tmp[dif], 1U);
                }
            }
            int nt = 0;
            for (int o = 0; o < 3; ++o) {
                const int op = (actor + 1 + o) & 3;
                int omc = 0;
                const int mcp = static_cast<int>(st.players.meld_counts[op]);
                for (int m = 0; m < mcp && m < kMaxMelds; ++m) {
                    const u16 mw = st.players.melds[op][m];
                    if (!meld_is_empty(mw) && !meld_is_closed_kan(mw)) {
                        ++omc;
                    }
                }
                if (st.players.riichi[op] || omc >= 2) {
                    ++nt;
                }
            }
            out_n_opp_threat = nt;
        }
        u64 my_riv = 0ULL;
        const int dc_act = static_cast<int>(st.players.discard_counts[actor]);
        if (lane < dc_act && lane < kMaxRiverTiles) {
            const u16 rv = st.players.river[actor][lane];
            const int t = river_tile(rv);
            if (t >= 0) {
                my_riv = 1ULL << static_cast<u32>(to_tile_type(t));
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            my_riv |= __shfl_xor_sync(kFullWarpMask, my_riv, off);
        }
        if (lane == 0) {
            out_own_disc_actor = my_riv;
        }
        if (lane < kPlayers * kMaxMelds) {
            const int p = lane >> 2;
            const int m = lane & 3;
            if (m < static_cast<int>(st.players.meld_counts[p])) {
                const u16 mw = st.players.melds[p][m];
                if (!meld_is_empty(mw)) {
                    const int tf = meld_target_type(mw);
                    if (meld_is_chi(mw)) {
                        const int lo = clamp_int(tf - chi_index(meld_action(mw)), 0, 31);
                        atomicAdd(&seen_u32_tmp[lo], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 1], 1U);
                        atomicAdd(&seen_u32_tmp[lo + 2], 1U);
                    } else if (tf >= 0 && tf < kTileTypes) {
                        atomicAdd(&seen_u32_tmp[tf], meld_is_kan(mw) ? 4U : 3U);
                    }
                }
            }
        }
        for (int i = lane; i < kPlayers * kMaxRiverTiles; i += 32) {
            const int p = i / kMaxRiverTiles;
            const int s = i - p * kMaxRiverTiles;
            if (s < static_cast<int>(st.players.discard_counts[p])) {
                const u16 rv = st.players.river[p][s];
                if (rv != kEmptyRiver && !river_is_called_away(rv)) {
                    const int t = river_tile(rv);
                    if (t >= 0 && t < kTileTypesWithRed) {
                        atomicAdd(&seen_u32_tmp[to_tile_type(t)], 1U);
                    }
                }
            }
        }
    }
    __syncwarp();

    int u_sum = 0;
    for (int f = lane; f < kTileTypes; f += 32) {
        const int sf =
            static_cast<int>(seen_u32_tmp[f]) + stage2b_detail::h37_face_cnt(base_h37, f);
        const int lv = clamp_int(4 - clamp_int(sf, 0, 4), 0, 4);
        out_live_or_unseen[f] = lv;
        u_sum += lv;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        u_sum += __shfl_xor_sync(kFullWarpMask, u_sum, off);
    }
    if (lane == 0) {
        out_unseen_total = u_sum;
    }
    __syncwarp();
}

}  // namespace mahcu::cuda_detail
