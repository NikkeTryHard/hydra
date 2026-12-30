#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#include "cli_mjai_v72_internal.hpp"
#include "hydra3/v71/mjai_rung1_bridge.hpp"
#include "v72_bc_state_bridge.hpp"

namespace hydra3::v72::mjai_v72_detail {

#ifdef HYDRA3_HAS_BC_RUST

SlotPonHist::SlotPonHist() {
    reset();
}

void SlotPonHist::reset() noexcept {
    for (int p = 0; p < 4; ++p) {
        for (int f = 0; f < 34; ++f) {
            pon_pos[p][f] = 0xFFFFU;
            pon_has_red[p][f] = 2U;
        }
    }
}

void SlotPonHist::observe_pub(const H3MjaiPublicState& pub) noexcept {
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int m = 0; m < ml; ++m) {
            if (pub.meld_kind[p][m] != 5U) {  // Only Pon needs original call history & red-5
                continue;
            }
            const int f = std::clamp<int>(pub.meld_faces[p][m][0], 0, 33);
            if (pon_pos[p][f] != 0xFFFFU) {
                continue;
            }
            pon_pos[p][f] = pub.meld_call_pos[p][m];
            const int cs = std::clamp<int>(pub.meld_called_slot[p][m], 0, 2);
            const bool hand_red = (cs != 0 && pub.meld_red[p][m][0] != 0U) ||
                (cs != 1 && pub.meld_red[p][m][1] != 0U) ||
                (cs != 2 && pub.meld_red[p][m][2] != 0U);
            pon_has_red[p][f] = hand_red ? 1U : 0U;
        }
    }
}

std::uint16_t find_kakan_pon_pos(
    const H3MjaiPublicState& pub,
    const SlotPonHist* pon_hist_opt,
    int p,
    int m
) noexcept {
    const int kf = std::clamp<int>(pub.meld_faces[p][m][0], 0, 33);
    if (pon_hist_opt != nullptr && pon_hist_opt->pon_pos[p][kf] != 0xFFFFU) {
        return pon_hist_opt->pon_pos[p][kf];
    }
    // Fallback when Pon and Kakan arrived in the same batch: scan backwards to locate the most
    // recent called gray copy of face kf (avoiding collision with an earlier Chi'd copy!).
    const int src_p = static_cast<int>(pub.meld_source_abs[p][m]) & 3;
    const int srl = std::clamp<int>(pub.river_len[src_p], 0, mahcu::kMaxRiverTiles);
    for (int r = srl - 1; r >= 0; --r) {
        const bool is_gray = (pub.river_flags[src_p][r] & 4U) != 0U;
        const int tf = mahcu::to_tile_type(std::clamp<int>(pub.river_tile37[src_p][r], 0, 36));
        if (is_gray && tf == kf && pub.river_pos[src_p][r] <= pub.meld_call_pos[p][m]) {
            return pub.river_pos[src_p][r];
        }
    }
    return pub.meld_call_pos[p][m];
}

bool detect_safetensors_privq_fact_a(const std::string& path) noexcept {
    try {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs.is_open()) {
            return false;
        }
        std::uint64_t hdr_len = 0ULL;
        ifs.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (!ifs.good() || hdr_len == 0ULL || hdr_len > (16ULL << 20U)) {
            return false;
        }
        std::string hdr(static_cast<std::size_t>(hdr_len), '\0');
        ifs.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
        if (!ifs.good()) {
            return false;
        }
        const std::size_t kpos = hdr.find("\"privq_factorization_a\"");
        if (kpos == std::string::npos) {
            return false;
        }
        const std::size_t colon = hdr.find(':', kpos + 23U);
        if (colon == std::string::npos) {
            return false;
        }
        const std::size_t vbeg = hdr.find_first_not_of(" \t\r\n\"", colon + 1U);
        if (vbeg == std::string::npos) {
            return false;
        }
        return (hdr.compare(vbeg, 4U, "true") == 0) || (hdr.compare(vbeg, 1U, "1") == 0);
    } catch (...) {
        return false;
    }
}

// v7.2-isolated live MJAI -> MahCu public-state bridge preserving exact chronological melds
// (including Pon -> Kakan two-event chronology!) alongside discards & Riichi in `action_history`
// without modifying v7.1 behavior.
mahcu::State mahcu_state_from_mjai_public_v72(
    const H3MjaiPublicState& pub,
    const mahcu::Tables& tables,
    const SlotPonHist* pon_hist_opt,
    const mahcu::RuleConfig& rules
) noexcept {
    mahcu::State st = hydra3::v71::mahcu_state_from_mjai_public(pub, tables);

    // v7.2-only state hygiene: recompute has_nagashi_mangan from actual river (never leave
    // reset_state's default 1s active in live search!) and fix st.players.pon[p][f] packing.
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        std::memset(st.players.pon[p], 0, sizeof(st.players.pon[p]));
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int s = 0; s < ml; ++s) {
            const mahcu::u16 mw = st.players.melds[p][s];
            if (!mahcu::meld_is_empty(mw) && mahcu::meld_is_pon(mw)) {
                const int tf = mahcu::meld_target_type(mw);
                const int src = mahcu::meld_src(mw);
                if (tf >= 0 && tf < mahcu::kTileTypes) {
                    st.players.pon[p][tf] = static_cast<mahcu::u8>((src << 2) | (s & 3));
                }
            }
        }
        bool nagashi = true;
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            const int tf = mahcu::to_tile_type(
                std::clamp<int>(pub.river_tile37[p][r], 0, mahcu::kTileTypesWithRed - 1)
            );
            const bool is_gray = (pub.river_flags[p][r] & 4U) != 0U;
            if (is_gray || !mahcu::is_terminal_or_honor(tf)) {
                nagashi = false;
                break;
            }
        }
        st.players.has_nagashi_mangan[p] = nagashi ? 1 : 0;
    }

    struct HistEvV72 {
        std::uint16_t pos = 0U;
        std::uint8_t ord = 0U;  // 0=riichi, 1=discard, 2=meld
        std::int8_t player = 0;
        std::int8_t action = 0;
        std::int8_t tsumo = -1;
    };

    std::vector<HistEvV72> evs;
    evs.reserve(128U);
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        for (int r = 0; r < rl; ++r) {
            const std::uint8_t fl = pub.river_flags[p][r];
            const std::uint16_t hp_pos = pub.river_pos[p][r];
            if ((fl & 2U) != 0U) {
                evs.push_back(
                    {hp_pos,
                     0U,
                     static_cast<std::int8_t>(p),
                     static_cast<std::int8_t>(mahcu::kActionRiichi),
                     -1}
                );
            }
            evs.push_back({
                hp_pos,
                1U,
                static_cast<std::int8_t>(p),
                static_cast<std::int8_t>(pub.river_tile37[p][r]),
                static_cast<std::int8_t>((fl & 1U) != 0U ? 1 : 0),
            });
        }
        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        for (int m = 0; m < ml; ++m) {
            const mahcu::u16 mw = st.players.melds[p][m];
            if (mahcu::meld_is_empty(mw)) {
                continue;
            }
            const int mact = mahcu::meld_action(mw);
            if (pub.meld_kind[p][m] == 8U) {  // Kakan: emit original Pon event + Kakan upgrade!
                const std::uint16_t orig_pos = find_kakan_pon_pos(pub, pon_hist_opt, p, m);
                const int kf = std::clamp<int>(pub.meld_faces[p][m][0], 0, 33);
                const bool has_red =
                    (pon_hist_opt != nullptr && pon_hist_opt->pon_has_red[p][kf] != 2U)
                    ? (pon_hist_opt->pon_has_red[p][kf] != 0U)
                    : mahcu::meld_contains_red(mw);
                const auto pon_act =
                    static_cast<std::int8_t>(has_red ? mahcu::kActionPonRed : mahcu::kActionPon);
                evs.push_back({orig_pos, 2U, static_cast<std::int8_t>(p), pon_act, -1});
                evs.push_back(
                    {pub.meld_call_pos[p][m],
                     3U,
                     static_cast<std::int8_t>(p),
                     static_cast<std::int8_t>(mact),
                     -1}
                );
            } else {
                evs.push_back(
                    {pub.meld_call_pos[p][m],
                     2U,
                     static_cast<std::int8_t>(p),
                     static_cast<std::int8_t>(mact),
                     -1}
                );
            }
        }
    }
    std::ranges::sort(evs, [](const HistEvV72& a, const HistEvV72& b) {
        return (a.pos != b.pos) ? (a.pos < b.pos) : (a.ord < b.ord);
    });
    const int n_hist = std::min<int>(static_cast<int>(evs.size()), mahcu::kActionHistoryLength);
    st.round.round_step = n_hist;
    for (int i = 0; i < n_hist; ++i) {
        const auto ui = static_cast<std::size_t>(i);
        st.round.action_history[0][i] = evs[ui].player;
        st.round.action_history[1][i] = evs[ui].action;
        st.round.action_history[2][i] = evs[ui].tsumo;
    }
    populate_offered_win_yaku_for_hero(tables, rules, st);
    return st;
}

#endif  // HYDRA3_HAS_BC_RUST

}  // namespace hydra3::v72::mjai_v72_detail
