#pragma once

namespace mahcu {

// Strictly public Ryuuiisou Guard (§2.4.5, B-2c): before applying any S_3
// permutation moving Souzu, inspect ONLY hero's hand + public melds + public
// rivers (NEVER hidden opponent hands) so S_3 canonicalization cannot leak
// opponent hidden hands. Restricts to the 2x m<->p subgroup when hero holds
// >= 6 green tiles (hand + melds), or any opponent displays >= 6 green tiles
// in public melds or a pure-green open meld (>= 3 green, 0 non-green melds)
// with >= 6 exclusively non-green river discards.
MAHCU_HD inline bool v72_s3_full_perm_allowed(const State& state) noexcept {
    const int actor = clamp_int(static_cast<int>(state.current_player), 0, kPlayers - 1);
    for (int p = 0; p < kPlayers; ++p) {
        int meld_green = 0;
        int meld_non_green = 0;
        const int mc = static_cast<int>(state.players.meld_counts[p]);
        for (int m = 0; m < mc && m < kMaxMelds; ++m) {
            const u16 mw = state.players.melds[p][m];
            if (meld_is_empty(mw)) {
                continue;
            }
            const int tf = meld_target_type(mw);
            if (meld_is_chi(mw)) {
                const int idx = chi_index(meld_action(mw));
                const int lo = clamp_int(tf - idx, 0, 31);
                for (int k = 0; k < 3; ++k) {
                    if (v72_detail::is_green_face(lo + k)) {
                        ++meld_green;
                    } else {
                        ++meld_non_green;
                    }
                }
            } else {
                const int mult = meld_is_kan(mw) ? 4 : 3;
                if (v72_detail::is_green_face(tf)) {
                    meld_green += mult;
                } else {
                    meld_non_green += mult;
                }
            }
        }
        if (p == actor) {
            int hero_green = meld_green;
            for (int f = 0; f < kTileTypes; ++f) {
                if (v72_detail::is_green_face(f)) {
                    hero_green += static_cast<int>(state.players.hand[actor][f]);
                }
            }
            if (hero_green >= 6) {
                return false;
            }
        } else {
            if (meld_green >= 6) {
                return false;
            }
            if (meld_green >= 3 && meld_non_green == 0) {
                int river_green = 0;
                int river_non_green = 0;
                const int dc = static_cast<int>(state.players.discard_counts[p]);
                for (int s = 0; s < dc && s < kMaxRiverTiles; ++s) {
                    const int tile = river_tile(state.players.river[p][s]);
                    if (tile < 0) {
                        continue;
                    }
                    if (v72_detail::is_green_face(to_tile_type(tile))) {
                        ++river_green;
                    } else {
                        ++river_non_green;
                    }
                }
                if (river_green == 0 && river_non_green >= 6) {
                    return false;
                }
            }
        }
    }
    return true;
}

}  // namespace mahcu
