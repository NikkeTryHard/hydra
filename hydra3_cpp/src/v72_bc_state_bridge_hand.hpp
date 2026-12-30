#pragma once

#ifdef HYDRA3_HAS_BC_RUST

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "hydra3/hydra3_bc.h"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/unseen_pool.hpp"

namespace hydra3::v72::bc_bridge_detail {

constexpr std::size_t kMaxBridgeEvents = 224U;

[[nodiscard]] inline mahcu::u16 pack_bc_meld(
    int seat,
    std::uint8_t kind,
    const std::uint8_t faces[4],
    const std::uint8_t red[4],
    std::int8_t called_slot,
    std::uint8_t source_abs
) noexcept {
    const int src = (source_abs < 4U) ? ((static_cast<int>(source_abs) + 4 - seat) & 3) : 0;
    const auto other_red3 = [&](int cs) noexcept -> bool {
        return (cs != 0 && red[0] != 0U) || (cs != 1 && red[1] != 0U) || (cs != 2 && red[2] != 0U);
    };
    if (kind == 4U) {
        const int cs = std::clamp<int>(called_slot, 0, 2);
        const int tf = std::clamp<int>(faces[cs], 0, mahcu::kTileTypes - 1);
        const int act = mahcu::kActionChiL + 2 * cs + (other_red3(cs) ? 1 : 0);
        return mahcu::meld_make(
            act,
            (red[cs] != 0U) ? mahcu::to_red(tf) : tf,
            (src == 0) ? 3 : src
        );
    }
    if (kind == 5U) {
        const int cs = std::clamp<int>(called_slot, 0, 2);
        const int tf = std::clamp<int>(faces[0], 0, mahcu::kTileTypes - 1);
        const int act = other_red3(cs) ? mahcu::kActionPonRed : mahcu::kActionPon;
        return mahcu::meld_make(
            act,
            (red[cs] != 0U) ? mahcu::to_red(tf) : tf,
            (src == 0) ? 1 : src
        );
    }
    if (kind == 6U) {
        const int cs = std::clamp<int>(called_slot, 0, 3);
        const int tf = std::clamp<int>(faces[0], 0, mahcu::kTileTypes - 1);
        return mahcu::meld_make(
            mahcu::kActionOpenKan,
            (red[cs] != 0U) ? mahcu::to_red(tf) : tf,
            (src == 0) ? 1 : src
        );
    }
    if (kind == 7U) {
        const int tf = std::clamp<int>(faces[0], 0, mahcu::kTileTypes - 1);
        return mahcu::meld_make(mahcu::kTileTypesWithRed + tf, tf, 0);
    }
    if (kind == 8U) {
        const int tf = std::clamp<int>(faces[0], 0, mahcu::kTileTypes - 1);
        return mahcu::meld_make(mahcu::kTileTypesWithRed + tf, tf, (src == 0) ? 1 : src);
    }
    return mahcu::kEmptyMeld;
}

[[nodiscard]] inline bool suit_is_pure_melds(const int c[9]) noexcept {
    int a[9];
    std::memcpy(a, c, sizeof(a));
    for (int i = 0; i < 7; ++i) {
        const int rem = a[i] % 3;
        if (rem != 0) {
            if (a[i + 1] < rem || a[i + 2] < rem) {
                return false;
            }
            a[i + 1] -= rem;
            a[i + 2] -= rem;
        }
    }
    return (a[7] % 3 == 0) && (a[8] % 3 == 0);
}

[[nodiscard]] inline bool suit_is_complete(const int c[9], int sum) noexcept {
    const int rem = sum % 3;
    if (rem == 0) {
        return suit_is_pure_melds(c);
    }
    if (rem == 2) {
        int a[9];
        std::memcpy(a, c, sizeof(a));
        for (int p = 0; p < 9; ++p) {
            if (a[p] >= 2) {
                a[p] -= 2;
                const bool ok = suit_is_pure_melds(a);
                a[p] += 2;
                if (ok) {
                    return true;
                }
            }
        }
    }
    return false;
}

inline void compute_can_win34(
    const mahcu::i8 hand34[mahcu::kTileTypes],
    bool out34[mahcu::kTileTypes]
) noexcept {
    std::fill_n(out34, mahcu::kTileTypes, false);

    int counts[mahcu::kTileTypes];
    int total_tiles = 0;
    for (int tile = 0; tile < mahcu::kTileTypes; ++tile) {
        const int v = std::max(0, static_cast<int>(hand34[tile]));
        counts[tile] = v;
        total_tiles += v;
    }
    if ((total_tiles % 3) != 1) {
        return;
    }

    int sums[3] = {0, 0, 0};
    int base_heads = 0;
    int guaranteed_bad_suits = 0;
    for (int suit = 0; suit < 3; ++suit) {
        int s = 0;
        for (int rank = 0; rank < 9; ++rank) {
            s += counts[suit * 9 + rank];
        }
        sums[suit] = s;
        const int rem = s % 3;
        base_heads += (rem == 2) ? 1 : 0;
        guaranteed_bad_suits += (rem == 1) ? 1 : 0;
    }

    bool honors_ok[7];
    int bad_honors = 0;
    for (int honor = 0; honor < 7; ++honor) {
        const int c = counts[27 + honor];
        honors_ok[honor] = (c != 1 && c != 4);
        bad_honors += honors_ok[honor] ? 0 : 1;
        base_heads += (c == 2) ? 1 : 0;
    }

    int pair_count = 0;
    int orphan_sum = 0;
    int orphan_missing = 0;
    for (int type = 0; type < mahcu::kTileTypes; ++type) {
        const int c = counts[type];
        pair_count += (c == 2) ? 1 : 0;
        if (mahcu::is_terminal_or_honor(type)) {
            orphan_sum += c;
            orphan_missing += (c == 0) ? 1 : 0;
        }
    }

    const bool seven_pairs_possible = (total_tiles == 13) && (pair_count >= 6);
    const bool orphans_possible =
        (total_tiles == 13) && (orphan_missing <= 1) && (orphan_sum >= 13) && (orphan_sum <= 14);
    bool std_possible = (guaranteed_bad_suits + bad_honors <= 1) && (base_heads <= 2);

    bool suit_melds[3] = {false, false, false};
    if (std_possible) {
        int bad_suits = 0;
        for (int suit = 0; suit < 3; ++suit) {
            if ((sums[suit] % 3) != 1) {
                suit_melds[suit] = suit_is_complete(&counts[suit * 9], sums[suit]);
            }
            bad_suits += suit_melds[suit] ? 0 : 1;
        }
        std_possible = (bad_suits + bad_honors <= 1);
    }

    if (!std_possible && !seven_pairs_possible && !orphans_possible) {
        return;
    }

    const bool all_honors_ok = (bad_honors == 0);
    const bool other_suits[3] = {
        suit_melds[1] && suit_melds[2],
        suit_melds[0] && suit_melds[2],
        suit_melds[0] && suit_melds[1],
    };

    for (int tile = 0; tile < mahcu::kTileTypes; ++tile) {
        if (counts[tile] >= 4) {
            continue;
        }
        bool standard = false;
        if (std_possible) {
            if (tile < 27) {
                const int suit = tile / 9;
                const int heads = base_heads - ((sums[suit] % 3 == 2) ? 1 : 0) +
                    (((sums[suit] + 1) % 3 == 2) ? 1 : 0);
                if (other_suits[suit] && all_honors_ok && heads == 1 &&
                    ((sums[suit] + 1) % 3) != 1) {
                    counts[tile] += 1;
                    standard = suit_is_complete(&counts[suit * 9], sums[suit] + 1);
                    counts[tile] -= 1;
                }
            } else {
                const int honor = tile - 27;
                const int c = counts[tile];
                const int heads = base_heads - ((c == 2) ? 1 : 0) + ((c == 1) ? 1 : 0);
                const bool other_honors_ok = (bad_honors == (honors_ok[honor] ? 0 : 1));
                standard = other_honors_ok && c != 0 && c != 3 && heads == 1 && suit_melds[0] &&
                    suit_melds[1] && suit_melds[2];
            }
        }

        const bool seven_pairs = seven_pairs_possible &&
            ((pair_count - ((counts[tile] == 2) ? 1 : 0) + ((counts[tile] == 1) ? 1 : 0)) == 7);
        const bool is_orphan = mahcu::is_terminal_or_honor(tile);
        const bool missing_ok =
            (orphan_missing == 0) || (orphan_missing == 1 && is_orphan && counts[tile] == 0);
        const bool orphans_ok =
            orphans_possible && missing_ok && ((orphan_sum + (is_orphan ? 1 : 0)) == 14);
        out34[tile] = standard || seven_pairs || orphans_ok;
    }
}

[[nodiscard]] inline std::uint16_t find_kakan_pon_pos_fallback(
    const H3MjaiPublicState& pub,
    int p,
    int m
) noexcept {
    const int kf = std::clamp<int>(pub.meld_faces[p][m][0], 0, mahcu::kTileTypes - 1);
    const int src_p = static_cast<int>(pub.meld_source_abs[p][m]) & 3;
    const int srl = std::clamp<int>(pub.river_len[src_p], 0, mahcu::kMaxRiverTiles);
    for (int r = srl - 1; r >= 0; --r) {
        const bool is_gray = (pub.river_flags[src_p][r] & 4U) != 0U;
        const int tf = mahcu::to_tile_type(
            std::clamp<int>(pub.river_tile37[src_p][r], 0, mahcu::kTileTypesWithRed - 1)
        );
        if (is_gray && tf == kf && pub.river_pos[src_p][r] <= pub.meld_call_pos[p][m]) {
            return pub.river_pos[src_p][r];
        }
    }
    return pub.meld_call_pos[p][m];
}

inline void populate_players_public(
    const H3BcV72RawDecision& raw,
    mahcu::State& st,
    int& total_kans
) noexcept {
    const H3MjaiPublicState& pub = raw.pub;
    total_kans = 0;

    for (int p = 0; p < mahcu::kPlayers; ++p) {
        st.round.score[p] = static_cast<mahcu::i32>(pub.scores[p] / 100);
        st.round.init_wind[p] = static_cast<mahcu::i8>(pub.init_wind[p] & 3U);
        st.round.seat_wind[p] = static_cast<mahcu::i8>(pub.seat_wind[p] & 3U);
        st.players.riichi[p] = (pub.riichi_accepted[p] != 0U);
        st.players.riichi_declared[p] = (pub.riichi_declared[p] != 0U);
        st.players.double_riichi[p] = (pub.double_riichi[p] != 0U);
        st.players.ippatsu[p] = (pub.ippatsu[p] != 0U);
        st.players.furiten_by_discard[p] = (pub.furiten_by_discard[p] != 0U);
        st.players.furiten_by_pass[p] = (pub.furiten_by_pass[p] != 0U);
        st.players.n_kan[p] = static_cast<mahcu::i8>(pub.n_kan[p]);
        total_kans += std::clamp<int>(pub.n_kan[p], 0, mahcu::kMaxKansPerRound);

        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        st.players.meld_counts[p] = static_cast<mahcu::i8>(ml);
        bool concealed = true;
        std::memset(st.players.pon[p], 0, sizeof(st.players.pon[p]));
        for (int s = 0; s < ml; ++s) {
            const mahcu::u16 mw = pack_bc_meld(
                p,
                pub.meld_kind[p][s],
                pub.meld_faces[p][s],
                pub.meld_red[p][s],
                pub.meld_called_slot[p][s],
                pub.meld_source_abs[p][s]
            );
            st.players.melds[p][s] = mw;
            if (pub.meld_kind[p][s] != 7U) {
                concealed = false;
            }
            if (!mahcu::meld_is_empty(mw) && mahcu::meld_is_pon(mw)) {
                const int tf = mahcu::meld_target_type(mw);
                const int src = mahcu::meld_src(mw);
                if (tf >= 0 && tf < mahcu::kTileTypes) {
                    st.players.pon[p][tf] = static_cast<mahcu::u8>((src << 2) | (s & 3));
                }
            }
        }
        st.players.is_hand_concealed[p] = concealed;

        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        st.players.discard_counts[p] = static_cast<mahcu::i8>(rl);
        bool nagashi = true;
        for (int r = 0; r < rl; ++r) {
            const int t37 =
                std::clamp<int>(pub.river_tile37[p][r], 0, mahcu::kTileTypesWithRed - 1);
            const std::uint8_t fl = pub.river_flags[p][r];
            const bool is_tg = (fl & 1U) != 0U;
            const bool is_rii = (fl & 2U) != 0U;
            const bool is_gray = (fl & 4U) != 0U;
            mahcu::u16 packed = mahcu::river_pack_discard(t37, is_tg, is_rii);
            if (is_gray) {
                packed = static_cast<mahcu::u16>(packed | mahcu::kRiverGrayBit);
            }
            st.players.river[p][r] = packed;
            if (is_gray || !mahcu::is_terminal_or_honor(mahcu::to_tile_type(t37))) {
                nagashi = false;
            }
        }
        st.players.has_nagashi_mangan[p] = nagashi;
    }

    // Back-annotate claimed (gray) river entries with caller distance and meld type.
    for (int caller = 0; caller < mahcu::kPlayers; ++caller) {
        const int ml = std::clamp<int>(pub.meld_len[caller], 0, mahcu::kMaxMelds);
        for (int s = 0; s < ml; ++s) {
            const std::uint8_t kind = pub.meld_kind[caller][s];
            const std::uint8_t src_abs = pub.meld_source_abs[caller][s];
            if (src_abs >= 4U || (kind != 4U && kind != 5U && kind != 6U && kind != 8U)) {
                continue;
            }
            const int cs =
                (kind == 4U) ? std::clamp<int>(pub.meld_called_slot[caller][s], 0, 2) : 0;
            const int tgt_face =
                std::clamp<int>(pub.meld_faces[caller][s][cs], 0, mahcu::kTileTypes - 1);
            const int act = (kind == 4U)
                ? (mahcu::kActionChiL + 2 * cs)
                : ((kind == 6U) ? mahcu::kActionOpenKan : mahcu::kActionPon);
            const int src_rel = (static_cast<int>(src_abs) + 4 - caller) & 3;
            const int rl = std::clamp<int>(pub.river_len[src_abs], 0, mahcu::kMaxRiverTiles);
            const std::uint16_t call_pos_limit = (kind == 8U && raw.pon_pos[caller][s] >= 0)
                ? static_cast<std::uint16_t>(raw.pon_pos[caller][s])
                : pub.meld_call_pos[caller][s];
            for (int r = rl - 1; r >= 0; --r) {
                const mahcu::u16 e = st.players.river[src_abs][r];
                if ((e & mahcu::kRiverGrayBit) == 0U ||
                    ((e >> mahcu::kRiverMeldTypeShift) & 7U) != 0U) {
                    continue;
                }
                const int rt = static_cast<int>(e & mahcu::kRiverTileMask);
                if (mahcu::to_tile_type(rt) == tgt_face &&
                    (call_pos_limit == 0U || pub.river_pos[src_abs][r] <= call_pos_limit)) {
                    st.players.river[src_abs][r] = mahcu::river_mark_claimed(e, act, src_rel);
                    break;
                }
            }
        }
    }
}

}  // namespace hydra3::v72::bc_bridge_detail

#endif
