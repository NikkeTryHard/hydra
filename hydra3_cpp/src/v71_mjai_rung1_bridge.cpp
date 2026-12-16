#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/v71/mjai_rung1_bridge.hpp"
#include "mahcu/action.hpp"
#include "mahcu/common.hpp"
#include "mahcu/hand.hpp"
#include "mahcu/meld.hpp"
#include "mahcu/river.hpp"
#include "mahcu/swar_hand.hpp"

namespace hydra3::v71 {
namespace {

std::string_view need_val(
    const std::vector<std::string>& args,
    std::size_t& idx,
    std::string_view fl
) {
    if (idx + 1U >= args.size()) {
        throw std::invalid_argument("missing value for " + std::string(fl));
    }
    return args[++idx];
}

int parse_int(std::string_view sv, std::string_view fl) {
    int out = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), out);
    if (ec != std::errc{} || ptr != sv.data() + sv.size()) {
        throw std::invalid_argument(
            "invalid integer for " + std::string(fl) + ": " + std::string(sv)
        );
    }
    return out;
}

float parse_flt(std::string_view sv, std::string_view fl) {
    try {
        std::size_t used = 0U;
        const std::string s(sv);
        const float v = std::stof(s, &used);
        if (used != s.size()) {
            throw std::invalid_argument("trailing chars");
        }
        return v;
    } catch (...) {
        throw std::invalid_argument(
            "invalid float for " + std::string(fl) + ": " + std::string(sv)
        );
    }
}

void append_csv_paths(std::string_view csv, std::vector<std::string>& out) {
    std::size_t pos = 0U;
    while (pos < csv.size()) {
        const std::size_t comma = csv.find(',', pos);
        const std::string_view tok =
            (comma == std::string_view::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!tok.empty()) {
            out.emplace_back(tok);
        }
        if (comma == std::string_view::npos) {
            break;
        }
        pos = comma + 1U;
    }
}

#ifdef HYDRA3_HAS_BC_RUST
[[nodiscard]] mahcu::u16 pack_mjai_meld(
    int seat,
    std::uint8_t kind,
    const std::uint8_t faces[4],
    const std::uint8_t red[4],
    std::int8_t called_slot,
    std::uint8_t source_abs
) noexcept {
    const int src = (source_abs < 4U) ? ((static_cast<int>(source_abs) + 4 - seat) & 3) : 0;
    if (kind == 4U) {  // Chi
        const int cs = std::clamp<int>(called_slot, 0, 2);
        const int tf = std::clamp<int>(faces[cs], 0, 33);
        const bool tgt_red = (red[cs] != 0U);
        bool hand_red = false;
        for (int k = 0; k < 3; ++k) {
            if (k != cs && red[k] != 0U) {
                hand_red = true;
            }
        }
        int act = mahcu::kActionChiL;
        if (cs == 0) {
            act = hand_red ? mahcu::kActionChiLRed : mahcu::kActionChiL;
        } else if (cs == 1) {
            act = hand_red ? mahcu::kActionChiMRed : mahcu::kActionChiM;
        } else {
            act = hand_red ? mahcu::kActionChiRRed : mahcu::kActionChiR;
        }
        const int tgt = tgt_red ? mahcu::to_red(tf) : tf;
        return mahcu::meld_make(act, tgt, (src == 0) ? 3 : src);
    }
    if (kind == 5U) {  // Pon
        const int cs = std::clamp<int>(called_slot, 0, 2);
        const int tf = std::clamp<int>(faces[0], 0, 33);
        const bool tgt_red = (red[cs] != 0U);
        bool hand_red = false;
        for (int k = 0; k < 3; ++k) {
            if (k != cs && red[k] != 0U) {
                hand_red = true;
            }
        }
        const int act = hand_red ? mahcu::kActionPonRed : mahcu::kActionPon;
        const int tgt = tgt_red ? mahcu::to_red(tf) : tf;
        return mahcu::meld_make(act, tgt, (src == 0) ? 1 : src);
    }
    if (kind == 6U) {  // Daiminkan
        const int cs = std::clamp<int>(called_slot, 0, 3);
        const int tf = std::clamp<int>(faces[0], 0, 33);
        const bool tgt_red = (red[cs] != 0U);
        return mahcu::meld_make(
            mahcu::kActionOpenKan,
            tgt_red ? mahcu::to_red(tf) : tf,
            (src == 0) ? 1 : src
        );
    }
    if (kind == 7U) {  // Ankan
        const int tf = std::clamp<int>(faces[0], 0, 33);
        return mahcu::meld_make(mahcu::kTileTypesWithRed + tf, tf, 0);
    }
    if (kind == 8U) {  // Kakan
        const int tf = std::clamp<int>(faces[0], 0, 33);
        const bool any_red = (red[0] != 0U || red[1] != 0U || red[2] != 0U || red[3] != 0U);
        return mahcu::meld_make(
            mahcu::kTileTypesWithRed + tf,
            any_red ? mahcu::to_red(tf) : tf,
            (src == 0) ? 1 : src
        );
    }
    return mahcu::kEmptyMeld;
}
#endif

}  // namespace

bool parse_mjai_rung1_flag(
    const std::vector<std::string>& args,
    std::size_t& idx,
    V71Rung1SearchConfig& cfg,
    std::string& priv_ckpt_out
) {
    const std::string_view a = args[idx];
    if (a == "--rung1-search") {
        cfg.enabled = true;
    } else if (a == "--priv-ckpt") {
        priv_ckpt_out = std::string(need_val(args, idx, a));
    } else if (a == "--vrpo-q-ckpt") {
        cfg.vrpo_q_ckpt = std::string(need_val(args, idx, a));
    } else if (a == "--search-vrpo-weight") {
        cfg.vrpo_q_weight = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-plies") {
        cfg.max_orbit_plies = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-hero-turns") {
        cfg.search_hero_turns = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-s2-hero-turns") {
        cfg.stage2_hero_turns = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-s2-plies") {
        cfg.stage2_max_plies = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-anytime-rounds") {
        cfg.anytime_rounds = std::max(1, parse_int(need_val(args, idx, a), a));
    } else if (a == "--search-budget-ms") {
        cfg.budget_ms = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sir-mix") {
        cfg.sir_prior_mix = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-magnet-ckpt") {
        cfg.magnet_ckpt = std::string(need_val(args, idx, a));
    } else if (a == "--search-magnet-alpha") {
        cfg.magnet_alpha = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-risk-beta") {
        cfg.risk_beta = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sepot-styles") {
        cfg.enable_sepot_styles = true;
    } else if (a == "--search-crn-opp-groups") {
        cfg.crn_opp_groups = true;
    } else if (a == "--search-sepot-bias") {
        cfg.sepot_bias = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-s1-multi-opp") {
        cfg.stage1_multi_opp = true;
    } else if (a == "--search-sh-plies") {
        cfg.stage1_max_plies = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-abd-hero-matrix") {
        cfg.enable_abd_hero_matrix = true;
    } else if (a == "--search-riichi-exact-settle") {
        cfg.riichi_exact_settle = true;
    } else if (a == "--search-no-riichi-upgrade") {
        cfg.no_riichi_upgrade = true;
    } else if (a == "--search-minimax-opp-tol") {
        cfg.minimax_opp_tol = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-mixed-opp-seats") {
        cfg.mixed_opp_seats = true;
    } else if (a == "--search-hero-cont-ckpts") {
        append_csv_paths(need_val(args, idx, a), cfg.hero_cont_ckpts);
    } else if (a == "--search-obscuro-purify") {
        cfg.obscuro_purify = true;
    } else if (a == "--search-opp-ckpts") {
        append_csv_paths(need_val(args, idx, a), cfg.opp_ckpts);
    } else if (a == "--search-exact-endgame-wall") {
        cfg.exact_endgame_wall = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-sh-worlds") {
        cfg.stage1_worlds = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-sh-cands") {
        cfg.stage1_candidates = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-sh-z") {
        cfg.stage1_ucb_z = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sh-gap") {
        cfg.stage1_logit_gap = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-sir-riichi") {
        cfg.enable_sir_riichi = true;
    } else if (a == "--search-sir-tedashi") {
        cfg.enable_sir_tedashi = true;
    } else if (a == "--search-mcmc-steps") {
        cfg.mcmc_steps = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-mcmc-tedashi") {
        cfg.mcmc_tedashi = true;
    } else if (a == "--search-mcmc-anchor") {
        cfg.mcmc_anchor_frac = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-riichi-only") {
        cfg.riichi_only = true;
    } else if (a == "--search-public-leaf-blend") {
        cfg.public_leaf_blend = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-opp-temp") {
        cfg.rollout_opp_temp = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-tactical-only") {
        cfg.tactical_only = true;
    } else if (a == "--search-worlds") {
        cfg.num_worlds = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-cands") {
        cfg.max_candidates = parse_int(need_val(args, idx, a), a);
    } else if (a == "--search-voi") {
        cfg.voi_z_thresh = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-tau") {
        cfg.tau_search = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-margin") {
        cfg.sparta_margin_pt = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-z") {
        cfg.sparta_z = parse_flt(need_val(args, idx, a), a);
    } else if (a == "--search-no-rollout") {
        cfg.enable_1orbit_rollout = false;
    } else if (a == "--search-no-sashikomi") {
        cfg.enable_oorasu_sashikomi = false;
    } else {
        return false;
    }
    return true;
}

#ifdef HYDRA3_HAS_BC_RUST
mahcu::State mahcu_state_from_mjai_public(
    const H3MjaiPublicState& pub,
    const mahcu::Tables& tables
) noexcept {
    mahcu::State st{};
    mahcu::reset_state(st);
    const int hero = static_cast<int>(pub.seat) & 3;
    st.current_player = static_cast<mahcu::i8>(hero);
    st.round.round = static_cast<mahcu::i8>(pub.round_index);
    st.round.round_limit = 7;
    st.round.dealer = static_cast<mahcu::i8>(pub.dealer & 3U);
    st.round.honba = static_cast<mahcu::i32>(pub.honba);
    st.round.kyotaku = static_cast<mahcu::i8>(pub.kyotaku);
    st.round.last_draw = static_cast<mahcu::i8>(pub.last_draw);
    st.round.last_player = static_cast<mahcu::i8>(pub.last_player);
    st.round.target = static_cast<mahcu::i8>(pub.target_tile);
    st.round.kan_declared = (pub.kan_declared != 0U);
    st.round.can_after_kan = (pub.is_after_kan != 0U);
    st.round.can_robbing_kan = (pub.is_chankan != 0U);
    st.round.is_haitei = (pub.live_wall == 0U && pub.is_after_kan == 0U);

    int total_kans = 0;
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
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            st.players.pon[p][f] = pub.pon_count[p][f];
        }

        const int ml = std::clamp<int>(pub.meld_len[p], 0, mahcu::kMaxMelds);
        st.players.meld_counts[p] = static_cast<mahcu::i8>(ml);
        bool concealed = true;
        for (int s = 0; s < ml; ++s) {
            st.players.melds[p][s] = pack_mjai_meld(
                p,
                pub.meld_kind[p][s],
                pub.meld_faces[p][s],
                pub.meld_red[p][s],
                pub.meld_called_slot[p][s],
                pub.meld_source_abs[p][s]
            );
            if (pub.meld_kind[p][s] != 7U) {  // Ankan stays concealed
                concealed = false;
            }
        }
        st.players.is_hand_concealed[p] = concealed;

        const int rl = std::clamp<int>(pub.river_len[p], 0, mahcu::kMaxRiverTiles);
        st.players.discard_counts[p] = static_cast<mahcu::i8>(rl);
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
        }
    }

    // Back-annotate claimed (gray) river entries with caller distance and meld type
    // so token_wire_v71.hpp matches claimed discards for Tile col 55 (meld_called_tsumo).
    for (int caller = 0; caller < mahcu::kPlayers; ++caller) {
        const int ml = std::clamp<int>(pub.meld_len[caller], 0, mahcu::kMaxMelds);
        for (int s = 0; s < ml; ++s) {
            const std::uint8_t kind = pub.meld_kind[caller][s];
            const std::uint8_t src_abs = pub.meld_source_abs[caller][s];
            if (src_abs >= 4U || (kind != 4U && kind != 5U && kind != 6U && kind != 8U)) {
                continue;
            }
            int act = 0;
            int tgt_face = 0;
            if (kind == 4U) {
                const int cs = std::clamp<int>(pub.meld_called_slot[caller][s], 0, 2);
                tgt_face = std::clamp<int>(pub.meld_faces[caller][s][cs], 0, 33);
                act = (cs == 0) ? mahcu::kActionChiL
                                : ((cs == 1) ? mahcu::kActionChiM : mahcu::kActionChiR);
            } else if (kind == 5U || kind == 8U) {
                tgt_face = std::clamp<int>(pub.meld_faces[caller][s][0], 0, 33);
                act = mahcu::kActionPon;
            } else {
                tgt_face = std::clamp<int>(pub.meld_faces[caller][s][0], 0, 33);
                act = mahcu::kActionOpenKan;
            }
            const int src_rel = (static_cast<int>(src_abs) + 4 - caller) & 3;
            const int rl = std::clamp<int>(pub.river_len[src_abs], 0, mahcu::kMaxRiverTiles);
            for (int r = rl - 1; r >= 0; --r) {
                const mahcu::u16 e = st.players.river[src_abs][r];
                if ((e & mahcu::kRiverGrayBit) == 0U ||
                    ((e >> mahcu::kRiverMeldTypeShift) & 7U) != 0U) {
                    continue;
                }
                const int rt = static_cast<int>(e & mahcu::kRiverTileMask);
                if (mahcu::to_tile_type(rt) == tgt_face) {
                    st.players.river[src_abs][r] = mahcu::river_mark_claimed(e, act, src_rel);
                    break;
                }
            }
        }
    }

    // Hero private hand + exact can_win mask.
    for (int t = 0; t < mahcu::kTileTypesWithRed; ++t) {
        st.players.hand_with_red[hero][t] = static_cast<mahcu::i8>(pub.hero_hand_with_red[t]);
    }
    mahcu::set_hand34(st.players, hero);
    {
        mahcu::u32 hm = 0U;
        mahcu::u32 hp = 0U;
        mahcu::u32 hs = 0U;
        mahcu::u32 hz = 0U;
        int tot = 0;
        (void)mahcu::swar::pack_hand37(st.players.hand_with_red[hero], hm, hp, hs, hz, tot);
        hz |= (static_cast<mahcu::u32>(st.players.meld_counts[hero] & 7) << 24U) |
            (static_cast<mahcu::u32>(st.players.n_kan[hero] & 7) << 27U);
        const mahcu::u64 cw = mahcu::swar::fast_can_win_mask(tables, hm, hp, hs, hz);
        for (int f = 0; f < mahcu::kTileTypes; ++f) {
            st.players.can_win[hero][f] = ((cw >> static_cast<unsigned int>(f)) & 1ULL) != 0ULL;
        }
    }

    // Dora indicators + exact live/dead wall index conservation.
    const int dlen = std::clamp<int>(pub.dora_len, 1, mahcu::kMaxDoraIndicators);
    st.round.n_kan_doras = static_cast<mahcu::i8>(std::max(0, dlen - 1));
    for (int i = 0; i < mahcu::kMaxDoraIndicators; ++i) {
        st.round.dora_indicators[i] = (i < dlen) ? static_cast<mahcu::i8>(pub.dora[i]) : -1;
        if (i < dlen && pub.dora[i] >= 0) {
            const int dix = mahcu::kFirstDoraIndicatorIndex - 2 * i;
            if (dix >= 0 && dix < mahcu::kPhysicalTiles) {
                st.round.deck[dix] = static_cast<mahcu::i8>(pub.dora[i]);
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

    // Reconstruct chronological discard + Riichi action history for exact post-Riichi genbutsu.
    struct HistEv {
        std::uint16_t pos = 0U;
        std::uint8_t ord = 0U;  // 0=riichi, 1=discard
        std::int8_t player = 0;
        std::int8_t action = 0;
        std::int8_t tsumo = -1;
    };

    std::vector<HistEv> evs;
    evs.reserve(100U);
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
    }
    std::ranges::sort(evs, [](const HistEv& a, const HistEv& b) {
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

    for (int a = 0; a < mahcu::kMaxActions; ++a) {
        st.legal_action_mask[a] = pub.legal_mask[a];
        st.players.legal_action_mask[hero][a] = pub.legal_mask[a];
    }
    return st;
}
#endif

}  // namespace hydra3::v71
