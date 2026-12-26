#include "v72_bc_state_bridge.hpp"

#ifdef HYDRA3_HAS_BC_RUST

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/unseen_pool.hpp"

namespace hydra3::v72 {
namespace {

constexpr std::size_t kMaxBridgeEvents = 224U;

[[nodiscard]] mahcu::u16 pack_bc_meld(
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

[[nodiscard]] bool suit_is_pure_melds(const int c[9]) noexcept {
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

[[nodiscard]] bool suit_is_complete(const int c[9], int sum) noexcept {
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

void compute_can_win34(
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

[[nodiscard]] std::uint16_t find_kakan_pon_pos_fallback(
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

void populate_players_public(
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

void fold_hand34(mahcu::PlayerState& players, int p) noexcept {
    for (int f = 0; f < mahcu::kTileTypes; ++f) {
        players.hand[p][f] = players.hand_with_red[p][f];
    }
    players.hand[p][4] = static_cast<mahcu::i8>(players.hand[p][4] + players.hand_with_red[p][34]);
    players.hand[p][13] =
        static_cast<mahcu::i8>(players.hand[p][13] + players.hand_with_red[p][35]);
    players.hand[p][22] =
        static_cast<mahcu::i8>(players.hand[p][22] + players.hand_with_red[p][36]);
}

void populate_omniscient_hands_and_waits(
    const H3BcV72RawDecision& raw,
    int hero,
    mahcu::State& st
) noexcept {
    const H3MjaiPublicState& pub = raw.pub;
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            st.players.hand_with_red[p][t] = static_cast<mahcu::i8>(raw.all_hands_with_red[p][t]);
        }
        fold_hand34(st.players, p);

        mahcu::i8 h34[mahcu::kTileTypes];
        int tot = 0;
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            h34[f] = st.players.hand[p][f];
            tot += static_cast<int>(h34[f]);
        }
        if (p == hero && (tot % 3) == 2 && pub.last_draw >= 0 &&
            pub.last_draw < mahcu::kTileTypesWithRed) {
            const int ldf = mahcu::to_tile_type(static_cast<int>(pub.last_draw));
            if (h34[ldf] > 0) {
                h34[ldf] = static_cast<mahcu::i8>(h34[ldf] - 1);
            }
        }
        compute_can_win34(h34, st.players.can_win[p]);
    }
}

void populate_unseen_pool_and_dora(
    const H3BcV72RawDecision& raw,
    int total_kans,
    mahcu::State& st
) noexcept {
    const H3MjaiPublicState& pub = raw.pub;

    int unseen[mahcu::kTileTypesWithRed];
    std::fill_n(unseen, mahcu::kTileTypes, mahcu::kCopiesPerTile);
    unseen[4] = 3;
    unseen[13] = 3;
    unseen[22] = 3;
    unseen[34] = 1;
    unseen[35] = 1;
    unseen[36] = 1;

    for (int p = 0; p < mahcu::kPlayers; ++p) {
        for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
            unseen[t] -= static_cast<int>(raw.all_hands_with_red[p][t]);
        }
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            if ((pub.river_flags[p][r] & 4U) != 0U) {
                continue;
            }
            const int t37 =
                std::clamp<int>(pub.river_tile37[p][r], 0, mahcu::kTileTypesWithRed - 1);
            unseen[t37] -= 1;
        }
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int m = 0; m < ml; ++m) {
            const std::uint8_t kind = pub.meld_kind[p][m];
            if (kind < 4U || kind > 8U) {
                continue;
            }
            const int cnt = (kind == 4U || kind == 5U) ? 3 : 4;
            for (int k = 0; k < cnt; ++k) {
                const int f = std::clamp<int>(pub.meld_faces[p][m][k], 0, mahcu::kTileTypes - 1);
                const int t37 = (pub.meld_red[p][m][k] != 0U) ? mahcu::to_red(f) : f;
                unseen[t37] -= 1;
            }
        }
    }

    const int raw_dlen = std::clamp<int>(pub.dora_len, 0, mahcu::kMaxDoraIndicators);
    for (int i = 0; i < raw_dlen; ++i) {
        const int di = static_cast<int>(pub.dora[i]);
        if (di >= 0 && di < mahcu::kTileTypesWithRed) {
            unseen[di] -= 1;
        }
    }
    for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
        unseen[t] = std::max(0, unseen[t]);
    }
    std::fill_n(st.round.deck, mahcu::kPhysicalTiles, static_cast<mahcu::i8>(-1));

    const int dlen = std::max(1, raw_dlen);
    st.round.n_kan_doras = static_cast<mahcu::i8>(std::max(0, dlen - 1));
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        const int di = (i < raw_dlen) ? static_cast<int>(pub.dora[i]) : -1;
        st.round.dora_indicators[i] = static_cast<mahcu::i8>(di);
        st.round.ura_dora_indicators[i] = -1;
        if (i < raw_dlen && di >= 0 && di < mahcu::kTileTypesWithRed) {
            const int dix = mahcu::kFirstDoraIndicatorIndex - 2 * i;
            if (dix >= 0 && dix < mahcu::kPhysicalTiles) {
                st.round.deck[dix] = static_cast<mahcu::i8>(di);
            }
        }
    }

    const int capped_kans = std::clamp(total_kans, 0, mahcu::kMaxKansPerRound);
    const int last_ix = mahcu::kDeadWallTiles + capped_kans;
    const int next_ix = std::clamp(
        last_ix + static_cast<int>(pub.live_wall) - 1,
        mahcu::kDeadWallTiles - 1,
        mahcu::kPhysicalTiles - 1
    );
    st.round.last_deck_ix = static_cast<mahcu::i8>(last_ix);
    st.round.next_deck_ix = static_cast<mahcu::i32>(next_ix);

    const int hi_ix = std::min(next_ix, mahcu::kPhysicalTiles - 1);
    const int n_kan_doras = static_cast<int>(st.round.n_kan_doras);
    int cur_t = 0;
    for (int ix = 0; ix <= hi_ix; ++ix) {
        if (!mahcu::deck_slot_is_unseen(ix, hi_ix, n_kan_doras, capped_kans, true)) {
            continue;
        }
        while (cur_t < mahcu::kTileTypesWithRed && unseen[cur_t] <= 0) {
            ++cur_t;
        }
        if (cur_t >= mahcu::kTileTypesWithRed) {
            break;
        }
        st.round.deck[ix] = static_cast<mahcu::i8>(cur_t);
        --unseen[cur_t];
    }
}

void reconstruct_action_history_v72(const H3BcV72RawDecision& raw, mahcu::State& st) noexcept {
    struct HistEvV72 {
        std::uint16_t pos = 0U;
        std::uint8_t ord = 0U;  // 0=riichi, 1=discard, 2=meld/orig_pon, 3=kakan
        std::int8_t player = 0;
        std::int8_t action = 0;
        std::int8_t tsumo = -1;
    };

    const H3MjaiPublicState& pub = raw.pub;
    std::array<HistEvV72, kMaxBridgeEvents> evs{};
    std::size_t n_evs = 0U;
    auto push_ev = [&](std::uint16_t pos, std::uint8_t ord, int p, int act, int tsumo) noexcept {
        if (n_evs < evs.size()) {
            evs[n_evs++] = {
                pos,
                ord,
                static_cast<std::int8_t>(p),
                static_cast<std::int8_t>(act),
                static_cast<std::int8_t>(tsumo)
            };
        }
    };

    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            const std::uint8_t fl = pub.river_flags[p][r];
            const std::uint16_t hp_pos = pub.river_pos[p][r];
            if ((fl & 2U) != 0U) {
                push_ev(hp_pos, 0U, p, mahcu::kActionRiichi, -1);
            }
            const int t37 =
                std::clamp<int>(pub.river_tile37[p][r], 0, mahcu::kTileTypesWithRed - 1);
            push_ev(hp_pos, 1U, p, t37, ((fl & 1U) != 0U) ? 1 : 0);
        }
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int m = 0; m < ml; ++m) {
            const mahcu::u16 mw = st.players.melds[p][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int mact = mahcu::meld_action(mw);
            if (pub.meld_kind[p][m] == 8U) {
                const bool has_exact_pon = (raw.pon_pos[p][m] >= 0);
                const std::uint16_t orig_pos = has_exact_pon
                    ? static_cast<std::uint16_t>(raw.pon_pos[p][m])
                    : find_kakan_pon_pos_fallback(pub, p, m);
                const bool has_red =
                    has_exact_pon ? (raw.pon_has_red[p][m] != 0U) : mahcu::meld_contains_red(mw);
                push_ev(orig_pos, 2U, p, has_red ? mahcu::kActionPonRed : mahcu::kActionPon, -1);
                push_ev(pub.meld_call_pos[p][m], 3U, p, mact, -1);
            } else {
                push_ev(pub.meld_call_pos[p][m], 2U, p, mact, -1);
            }
        }
    }

    std::sort(
        evs.begin(),
        evs.begin() + static_cast<std::ptrdiff_t>(n_evs),
        [](const HistEvV72& a, const HistEvV72& b) noexcept {
            return (a.pos != b.pos) ? (a.pos < b.pos) : (a.ord < b.ord);
        }
    );

    const auto cap = static_cast<std::size_t>(mahcu::kActionHistoryLength);
    const std::size_t n_hist = std::min(n_evs, cap);
    st.round.round_step = static_cast<mahcu::i32>(n_hist);
    st.round.history_overflow = (n_evs > cap);
    for (std::size_t i = 0U; i < n_hist; ++i) {
        st.round.action_history[0][i] = evs[i].player;
        st.round.action_history[1][i] = evs[i].action;
        st.round.action_history[2][i] = evs[i].tsumo;
    }
}

}  // namespace

void v72_bc_raw_to_mahcu_state(
    const H3BcV72RawDecision& raw,
    mahcu::State& st_out,
    const mahcu::Tables* tables,
    const mahcu::RuleConfig& rules
) {
    mahcu::reset_state(st_out);
    const H3MjaiPublicState& pub = raw.pub;
    const int hero = static_cast<int>(pub.seat) & 3;

    st_out.current_player = static_cast<mahcu::i8>(hero);
    st_out.round.round = static_cast<mahcu::i8>(pub.round_index);
    st_out.round.round_limit = 7;
    st_out.round.dealer = static_cast<mahcu::i8>(pub.dealer & 3U);
    st_out.round.honba = static_cast<mahcu::i32>(pub.honba);
    st_out.round.kyotaku = static_cast<mahcu::i8>(pub.kyotaku);
    st_out.round.last_draw = static_cast<mahcu::i8>(pub.last_draw);
    st_out.round.last_player = static_cast<mahcu::i8>(pub.last_player);
    st_out.round.target = static_cast<mahcu::i8>(pub.target_tile);
    st_out.round.kan_declared = (pub.kan_declared != 0U);
    st_out.round.can_after_kan = (pub.is_after_kan != 0U);
    st_out.round.can_robbing_kan = (pub.is_chankan != 0U);
    st_out.round.is_haitei = (pub.live_wall == 0U && pub.is_after_kan == 0U);

    int total_kans = 0;
    populate_players_public(raw, st_out, total_kans);
    populate_omniscient_hands_and_waits(raw, hero, st_out);
    populate_unseen_pool_and_dora(raw, total_kans, st_out);
    reconstruct_action_history_v72(raw, st_out);

    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st_out.legal_action_mask[a] = pub.legal_mask[a];
        st_out.players.legal_action_mask[hero][a] = pub.legal_mask[a];
    }
    if (tables != nullptr) {
        populate_offered_win_yaku_for_hero(*tables, rules, st_out);
    }
}

}  // namespace hydra3::v72

#endif
