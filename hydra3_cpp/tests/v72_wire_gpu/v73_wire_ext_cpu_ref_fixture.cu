#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "v73_wire_ext_cpu_ref.hpp"
#include "v73_wire_ext_cpu_ref_builder.hpp"
#include "v73_wire_ext_helpers.hpp"

std::vector<mahcu::State> build_v73_fixture_states(const mahcu::TableSet& ts) {
    constexpr int kGames = 10;
    const mahcu::RuleConfig rules{};
    const mahcu::EngineConfig ecfg{};
    std::vector<mahcu::State> h_states(kGames);
    std::mt19937 rng(20261222);
    auto set_hand_v73 = [&ts](mahcu::State& s, int p, const std::vector<int>& tiles37) {
        set_hand_v73_with_ts(ts, s, p, tiles37);
    };

    // Games 0..3: played mid-round states with diverse Riichi/calls.
    for (int g = 0; g < 4; ++g) {
        mahcu::u8 deck_order[mahcu::kPhysicalTiles];
        for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
            deck_order[i] = static_cast<mahcu::u8>(i);
        }
        std::shuffle(deck_order, deck_order + mahcu::kPhysicalTiles, rng);
        mahcu::PreparedRound prep{};
        mahcu::prepare_round_assets(ts.view, rules, deck_order, prep);
        auto& st = h_states[static_cast<std::size_t>(g)];
        mahcu::reset_with_dealer(ts.view, st, g & 3, prep, ecfg);
        const int steps = 12 + g * 9;
        for (int s = 0; s < steps && !st.terminated && !st.round.terminated_round; ++s) {
            std::vector<int> leg;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (st.legal_action_mask[a] != 0U) {
                    leg.push_back(a);
                }
            }
            if (leg.empty()) {
                break;
            }
            mahcu::step(ts.view, st, leg[rng() % leg.size()], prep, ecfg);
        }
    }
    for (int g = 4; g < kGames; ++g) {
        mahcu::reset_state(h_states[static_cast<std::size_t>(g)]);
        h_states[static_cast<std::size_t>(g)].round.dora_indicators[0] = 27;
        for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
            h_states[static_cast<std::size_t>(g)].round.deck[i] = static_cast<mahcu::i8>(i % 34);
        }
    }

    // Game 4: 14 disconnected simples -> clamp_yaku_dist_to_shanten_v73 MUST clamp tanyao > 0!
    {
        auto& s = h_states[4];
        s.current_player = 0;
        s.round.dealer = 0;
        set_hand_v73(s, 0, {1, 1, 3, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 25});
        for (int f : {1, 3, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25}) {
            s.legal_action_mask[f] = 1;
            s.players.legal_action_mask[0][f] = 1;
        }
    }
    // Game 5: 14-tile concealed tenpai discard (Dama-vs-Riichi EV in tok_ext + cand_feat).
    {
        auto& s = h_states[5];
        s.current_player = 0;
        s.round.dealer = 1;
        s.round.round = 5;
        set_hand_v73(s, 0, {0, 1, 2, 3, 4, 5, 9, 10, 11, 17, 17, 24, 26, 30});
        set_hand_v73(s, 1, {1, 2, 3, 4, 5, 6, 12, 13, 14, 20, 21, 22, 27});
        s.players.riichi[1] = true;
        s.legal_action_mask[30] = 1;
        s.legal_action_mask[mahcu::kActionRiichi] = 1;
        s.players.legal_action_mask[0][30] = 1;
        s.players.legal_action_mask[0][mahcu::kActionRiichi] = 1;
    }
    // Game 6: 13-tile claim turn (Pon + ChiRRed + Pass) -> target delta=+1 in tok_ext[5, 7..14]!
    {
        auto& s = h_states[6];
        s.current_player = 0;
        s.round.dealer = 1;
        s.round.last_player = 3;
        s.round.target = 5;  // 6m
        set_hand_v73(s, 0, {3, 34, 5, 5, 10, 11, 12, 19, 20, 21, 24, 24, 16});
        set_hand_v73(s, 2, {1, 2, 3, 10, 11, 12, 19, 20, 21, 24, 24, 31, 31});
        s.players.river[3][0] = mahcu::river_pack_discard(5, false, false);
        s.players.discard_counts[3] = 1;
        s.legal_action_mask[mahcu::kActionPon] = 1;
        s.legal_action_mask[mahcu::kActionChiRRed] = 1;
        s.legal_action_mask[mahcu::kActionPass] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPon] = 1;
        s.players.legal_action_mask[0][mahcu::kActionChiRRed] = 1;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1;
    }
    // Game 7: Trap #4 tied honor meld + Traps #1/#2/#3 S3-C stress state.
    {
        auto& s = h_states[7];
        s.current_player = 0;
        s.round.dealer = 0;
        set_hand_v73(s, 0, {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 27, 30});
        for (int t : {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 30}) {
            s.legal_action_mask[t] = 1;
            s.players.legal_action_mask[0][t] = 1;
        }
        s.players.melds[1][0] = mahcu::meld_make(mahcu::kActionPon, 31, 0);  // Pon Haku (honor)
        s.players.meld_counts[1] = 1;
        s.players.is_hand_concealed[1] = false;
        const int sou_discs[4] = {18, 20, 24, 26};
        for (int i = 0; i < 4; ++i) {
            s.players.river[1][i] = mahcu::river_pack_discard(sou_discs[i], false, false);
        }
        s.players.discard_counts[1] = 4;
        s.players.melds[2][0] = mahcu::meld_make(mahcu::kActionPon, 13, 0);  // Pon 5p (suited)
        s.players.meld_counts[2] = 1;
        s.players.is_hand_concealed[2] = false;
        s.players.river[2][0] = mahcu::river_pack_discard(0, false, false);
        s.players.river[2][1] = mahcu::river_pack_discard(18, false, false);
        s.players.discard_counts[2] = 2;
        set_hand_v73(s, 3, {1, 2, 3, 4, 5, 6, 12, 13, 14, 20, 21, 22, 32});
    }
    // Game 8: Long round (> 72 events) exercising T=96 event buffer!
    {
        auto& s = h_states[8];
        s.current_player = 0;
        s.round.dealer = 0;
        set_hand_v73(s, 0, {0, 1, 2, 4, 5, 11, 12, 13, 19, 20, 21, 27, 27, 30});
        s.legal_action_mask[30] = 1;
        s.players.legal_action_mask[0][30] = 1;
        for (int stp = 0; stp < 82; ++stp) {
            const int p = stp & 3;
            const int tile = stp % 34;
            s.round.action_history[0][stp] = static_cast<mahcu::i8>(p);
            s.round.action_history[1][stp] = static_cast<mahcu::i8>(tile);
            s.round.action_history[2][stp] = 0;
            const int slot = static_cast<int>(s.players.discard_counts[p]);
            if (slot < mahcu::kMaxRiverTiles) {
                s.players.river[p][slot] = mahcu::river_pack_discard(tile, false, false);
                s.players.discard_counts[p] = static_cast<mahcu::i8>(slot + 1);
            }
        }
        s.round.round_step = 82;
    }
    // Game 9: Terminated state -> hand-private tok_ext & cand_feat must stay strictly 0.
    {
        h_states[9] = h_states[6];
        h_states[9].terminated = true;
    }
    return h_states;
}

V73CpuRefs build_v73_cpu_refs(
    const mahcu::TableSet& ts,
    const std::vector<mahcu::State>& h_states
) {
    constexpr int kGames = 10;
    const mahcu::RuleConfig rules{};
    const mahcu::V72EncodeMeta meta{};
    V73CpuRefs refs;
    refs.tok72.resize(kGames);
    refs.ext.resize(kGames);
    refs.cf.resize(kGames);
    refs.ropp.resize(kGames);
    refs.rtile.resize(kGames);
    refs.ev96.resize(kGames);
    refs.ev_len.assign(kGames, 0);
    refs.desc_dense.assign(static_cast<std::size_t>(kGames) * 125U * 16U, -1);
    refs.offsets.assign(kGames, 0U);
    refs.lc.assign(kGames, 0U);
    for (int g = 0; g < kGames; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        std::vector<mahcu::i8> d_g;
        V73CpuRefBuilder builder;
        builder.compute(
            ts,
            h_states[gu],
            rules,
            meta,
            mahcu::kMaxEventsV73,
            true,
            refs.tok72[gu],
            refs.ext[gu],
            refs.cf[gu],
            refs.ropp[gu],
            refs.rtile[gu],
            refs.ev96[gu],
            refs.ev_len[gu],
            d_g
        );
        std::memcpy(refs.desc_dense.data() + gu * 125U * 16U, d_g.data(), 125U * 16U);
        refs.offsets[gu] = static_cast<std::uint32_t>(refs.desc_compact.size() / 16U);
        std::uint8_t cnt_g = 0U;
        for (int act = 0; act < mahcu::kNumActionsV71; ++act) {
            if (d_g[static_cast<std::size_t>(act) * 16U] >= 0) {
                refs.desc_compact.insert(
                    refs.desc_compact.end(),
                    d_g.begin() + static_cast<std::ptrdiff_t>(act * 16),
                    d_g.begin() + static_cast<std::ptrdiff_t>((act + 1) * 16)
                );
                ++cnt_g;
            }
        }
        refs.lc[gu] = cnt_g;
    }
    return refs;
}
