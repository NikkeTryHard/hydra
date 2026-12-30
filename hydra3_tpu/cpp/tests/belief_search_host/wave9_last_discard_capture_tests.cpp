#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool verify_wave9_last_discard_capture(const std::string& tables_dir) {
    // Part 24a: Live ExtEvalPool capture/invalidation for non-Riichi last-discard (valid==2U):
    //   - captures valid==2U on non-Riichi tedashi & tsumogiri discards (0 leaks)
    //   - preserves valid==2U across kActionPass
    //   - clears valid==2U -> 0U on Pon / Chi / Ankan / OpenKan
    //   - recaptures valid==2U with last_draw==-1 & kSnapFlagAfterCall on post-Pon/Chi discard
    //   - NEVER overwrites frozen valid==1U Riichi snapshot on subsequent post-Riichi discards
    //   - clears valid==2U on kyoku end even when riichi_snap_mask == 0U
    {
        hydra3::tpu_ext::ExtEvalPool
            ext(tables_dir, 8, 1, 2, "v72", false, false, kWireVersionV72, kWireVersionV72);
        ext.reset_ext_eval(0x24A001ULL, 32, false, true, false, "v72");
        const std::vector<int> b8 = {8};
        ext.prepare_cohort_initial(0, b8, b8);

        auto step_one_lane = [&](int lane, int act) {
            auto& cm = ext.cohort_mut(0);
            for (int g = 0; g < 8; ++g) {
                cm.lane_alive[static_cast<std::size_t>(g)] = (g == lane) ? 1U : 0U;
            }
            cm.n_hero = 0;
            cm.n_opp = 0;
            cm.hero_nn_lanes.clear();
            cm.lane_action[static_cast<std::size_t>(lane)] = act;
            ext.step_and_prepare_indexed(
                0,
                hydra3::tpu_ext::ExtOppKind::kV72,
                nullptr,
                0,
                nullptr,
                0,
                b8,
                b8
            );
        };

        auto check_zero_leak = [](const State& sc, int opp, const char* tag) -> bool {
            for (int f = 0; f < kTileTypes; ++f) {
                if (sc.players.hand[opp][f] != 0 || sc.players.can_win[opp][f]) {
                    std::fprintf(stderr, "FAIL[24a-%s]: hand/can_win leak\n", tag);
                    return false;
                }
            }
            if (sc.round.deck[0] != 0 || sc.round.ura_dora_indicators[0] != -1) {
                std::fprintf(stderr, "FAIL[24a-%s]: deck/ura leak\n", tag);
                return false;
            }
            return true;
        };

        const auto& coh = ext.cohort(0);

        // Lane 0: tedashi -> pass -> Pon clear -> post-Pon recapture (last_draw==-1) -> kyoku end.
        const int opp0 = (coh.lane_seat[0] + 3) & 3;
        const auto opp0_u = static_cast<std::size_t>(opp0);
        const u8 opp0_bit = static_cast<u8>(1U << static_cast<unsigned int>(opp0));
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            st.current_player = static_cast<i8>(opp0);
            st.round.target = -1;
            st.round.last_draw = 0;
            st.round.next_deck_ix = kFirstDrawIndex - 12;
            st.round.kan_declared = false;
            st.round.is_abortive_draw_normal = false;
            std::memset(st.players.can_win, 0, sizeof(st.players.can_win));
            st.players.riichi[opp0] = false;
            st.players.riichi_declared[opp0] = false;
            st.players.is_hand_concealed[opp0] = true;
            st.players.meld_counts[opp0] = 0;
            st.players.n_kan[opp0] = 0;
            i8 h0[kTileTypesWithRed] = {};
            const int h0_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 31, 31, 8};
            for (int t : h0_t) {
                ++h0[t];
            }
            set_player_hand(st.players, opp0, h0);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            for (int f = 0; f < kTileTypesWithRed; ++f) {
                st.legal_action_mask[f] = (h0[f] > 0) ? 1U : 0U;
            }
            st.legal_action_mask[0] = 0U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
            cm.clear_riichi_snaps_lane(0U);
        }
        step_one_lane(0, 8);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[0][opp0_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 8U ||
                sl.is_tsumogiri != 0U || sl.pad != 0U || sl.state.round.last_draw != -1 ||
                (coh.riichi_snap_mask[0] & opp0_bit) != 0U ||
                (coh.last_disc_snap_mask[0] & opp0_bit) == 0U ||
                !check_zero_leak(sl.state, opp0, "tedashi")) {
                std::fprintf(
                    stderr,
                    "FAIL[24a]: non-Riichi tedashi capture mismatch (v=%u d=%u tg=%u pad=%u "
                    "ld=%d)\n",
                    static_cast<unsigned>(sl.valid),
                    static_cast<unsigned>(sl.d_tile37),
                    static_cast<unsigned>(sl.is_tsumogiri),
                    static_cast<unsigned>(sl.pad),
                    static_cast<int>(sl.state.round.last_draw)
                );
                return false;
            }
        }

        // kActionPass must NOT touch valid == 2U slot.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            const int last_p = (opp0 + 3) & 3;
            st.current_player = static_cast<i8>(opp0);
            st.round.target = 31;
            st.round.last_player = static_cast<i8>(last_p);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.round.is_abortive_draw_normal = false;
            std::memset(st.pending_winners, 0, sizeof(st.pending_winners));
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionPon] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(0, kActionPass);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[0][opp0_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 8U ||
                sl.is_tsumogiri != 0U || sl.pad != 0U ||
                (coh.last_disc_snap_mask[0] & opp0_bit) == 0U) {
                std::fprintf(stderr, "FAIL[24a]: kActionPass corrupted valid==2U slot\n");
                return false;
            }
        }

        // Pon must clear valid 2U -> 0U, leaving opp0 at post-Pon discard with last_draw == -1.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            const int last_p = (opp0 + 3) & 3;
            st.current_player = static_cast<i8>(opp0);
            st.round.target = 31;
            st.round.last_player = static_cast<i8>(last_p);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.round.next_deck_ix = kFirstDrawIndex - 14;
            st.players.meld_counts[opp0] = 0;
            st.players.river[last_p][0] = river_pack_discard(31, false, false);
            st.players.discard_counts[last_p] = 1;
            i8 h13[kTileTypesWithRed] = {};
            const int h13_t[13] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 31, 31};
            for (int t : h13_t) {
                ++h13[t];
            }
            set_player_hand(st.players, opp0, h13);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionPon] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(0, kActionPon);
        if (coh.riichi_snaps[0][opp0_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[0] & opp0_bit) != 0U ||
            coh.states[0].current_player != static_cast<i8>(opp0) ||
            coh.states[0].round.last_draw != -1 || coh.states[0].players.meld_counts[opp0] != 1) {
            std::fprintf(stderr, "FAIL[24a]: Pon did not clear valid==2U or enter post-Pon node\n");
            return false;
        }

        // Immediate post-Pon discard recaptures valid==2U with last_draw==-1 & kSnapFlagAfterCall.
        step_one_lane(0, 27);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[0][opp0_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 27U ||
                sl.is_tsumogiri != 0U || sl.pad != hydra3::tpu::kSnapFlagAfterCall ||
                sl.state.round.last_draw != -1 || sl.state.players.meld_counts[opp0] != 1 ||
                !meld_is_pon(sl.state.players.melds[opp0][0]) ||
                !check_zero_leak(sl.state, opp0, "post-pon")) {
                std::fprintf(
                    stderr,
                    "FAIL[24a]: post-Pon recapture mismatch (v=%u d=%u tg=%u pad=%u ld=%d mc=%d)\n",
                    static_cast<unsigned>(sl.valid),
                    static_cast<unsigned>(sl.d_tile37),
                    static_cast<unsigned>(sl.is_tsumogiri),
                    static_cast<unsigned>(sl.pad),
                    static_cast<int>(sl.state.round.last_draw),
                    static_cast<int>(sl.state.players.meld_counts[opp0])
                );
                return false;
            }
        }

        // Kyoku end must clear valid==2U even when riichi_snap_mask == 0U!
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[0];
            st.current_player = static_cast<i8>(opp0);
            st.round.target = -1;
            st.round.last_draw = 27;
            i8 h11[kTileTypesWithRed] = {};
            const int h11_t[11] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27};
            for (int t : h11_t) {
                ++h11[t];
            }
            set_player_hand(st.players, opp0, h11);
            st.players.can_win[opp0][27] = true;
            st.players.has_yaku[opp0][kWinCurrentTile] = true;
            st.players.fan[opp0][kWinCurrentTile] = 1;
            st.players.fu[opp0][kWinCurrentTile] = 30;
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionTsumo] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp0], st.legal_action_mask, kMaxActions);
        }
        if (coh.riichi_snap_mask[0] != 0U || coh.last_disc_snap_mask[0] == 0U) {
            std::fprintf(stderr, "FAIL[24a]: unexpected mask before kyoku end\n");
            return false;
        }
        step_one_lane(0, kActionTsumo);
        if (coh.riichi_snaps[0][opp0_u].valid != hydra3::tpu::kSnapEmpty ||
            coh.last_disc_snap_mask[0] != 0U || coh.riichi_snap_mask[0] != 0U) {
            std::fprintf(stderr, "FAIL[24a]: kyoku end did not clear valid==2U snap\n");
            return false;
        }

        // Lane 1: tsumogiri red-5 -> Chi clear -> post-Chi recapture -> Ankan clear -> OpenKan clear.
        const int opp1 = (coh.lane_seat[1] + 3) & 3;
        const auto opp1_u = static_cast<std::size_t>(opp1);
        const u8 opp1_bit = static_cast<u8>(1U << static_cast<unsigned int>(opp1));
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            st.current_player = static_cast<i8>(opp1);
            st.round.target = -1;
            st.round.last_draw = 35;  // red 5p
            st.round.next_deck_ix = kFirstDrawIndex - 12;
            std::memset(st.players.can_win, 0, sizeof(st.players.can_win));
            st.players.riichi[opp1] = false;
            st.players.riichi_declared[opp1] = false;
            st.players.meld_counts[opp1] = 0;
            st.players.n_kan[opp1] = 0;
            i8 h1[kTileTypesWithRed] = {};
            const int h1_t[14] = {4, 5, 6, 12, 13, 14, 24, 25, 26, 27, 27, 28, 28, 35};
            for (int t : h1_t) {
                ++h1[t];
            }
            set_player_hand(st.players, opp1, h1);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
            cm.clear_riichi_snaps_lane(1U);
        }
        step_one_lane(1, kActionTsumogiri);
        {
            const RiichiSnapSlot& sl = coh.riichi_snaps[1][opp1_u];
            if (sl.valid != hydra3::tpu::kSnapLastDiscard || sl.d_tile37 != 35U ||
                sl.is_tsumogiri != 1U || sl.pad != 0U || sl.state.round.last_draw != 35 ||
                !check_zero_leak(sl.state, opp1, "tsumogiri-red5")) {
                std::fprintf(stderr, "FAIL[24a]: non-Riichi tsumogiri red-5 capture mismatch\n");
                return false;
            }
        }
        // Chi clears valid==2U -> post-Chi discard recaptures with last_draw==-1 & kSnapFlagAfterCall.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            const int kamicha = (opp1 + 3) & 3;
            st.current_player = static_cast<i8>(opp1);
            st.round.target = 3;  // 4m
            st.round.last_player = static_cast<i8>(kamicha);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.players.meld_counts[opp1] = 0;
            st.players.river[kamicha][0] = river_pack_discard(3, false, false);
            st.players.discard_counts[kamicha] = 1;
            i8 h13[kTileTypesWithRed] = {};
            const int h13_t[13] = {3, 4, 5, 6, 12, 13, 14, 24, 25, 26, 27, 28, 28};
            for (int t : h13_t) {
                ++h13[t];
            }
            set_player_hand(st.players, opp1, h13);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionChiL] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, kActionChiL);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[1] & opp1_bit) != 0U || coh.states[1].round.last_draw != -1 ||
            coh.states[1].legal_action_mask[3] != 0U || coh.states[1].legal_action_mask[6] != 0U) {
            std::fprintf(stderr, "FAIL[24a]: Chi did not clear valid==2U or enforce kuikae\n");
            return false;
        }
        step_one_lane(1, 27);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapLastDiscard ||
            coh.riichi_snaps[1][opp1_u].d_tile37 != 27U ||
            coh.riichi_snaps[1][opp1_u].pad != hydra3::tpu::kSnapFlagAfterCall ||
            coh.riichi_snaps[1][opp1_u].state.round.last_draw != -1) {
            std::fprintf(stderr, "FAIL[24a]: post-Chi recapture mismatch\n");
            return false;
        }
        // Self-Kan (Ankan) clears valid==2U.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            st.current_player = static_cast<i8>(opp1);
            st.round.target = -1;
            st.round.last_draw = 28;
            st.round.next_deck_ix = kFirstDrawIndex - 16;
            st.players.meld_counts[opp1] = 0;
            std::memset(st.players.pon, 0, sizeof(st.players.pon));
            for (int p = 0; p < kPlayers; ++p) {
                st.players.n_kan[p] = 0;
            }
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 28, 28, 28, 28, 31};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp1, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kTileTypesWithRed + 28] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, kTileTypesWithRed + 28);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[1] & opp1_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: non-Riichi Ankan did not clear valid==2U\n");
            return false;
        }
        // Recapture valid==2U, then OpenKan must clear valid==2U.
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            st.current_player = static_cast<i8>(opp1);
            st.round.target = -1;
            st.round.last_draw = 31;
            st.round.next_deck_ix = kFirstDrawIndex - 16;
            st.players.meld_counts[opp1] = 0;
            std::memset(st.players.pon, 0, sizeof(st.players.pon));
            for (int p = 0; p < kPlayers; ++p) {
                st.players.n_kan[p] = 0;
            }
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 29, 29, 29, 31, 8};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp1, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[8] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, 8);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapLastDiscard) {
            std::fprintf(stderr, "FAIL[24a]: pre-OpenKan valid==2U capture failed\n");
            return false;
        }
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[1];
            const int last_p = (opp1 + 3) & 3;
            st.current_player = static_cast<i8>(opp1);
            st.round.target = 29;
            st.round.last_player = static_cast<i8>(last_p);
            st.round.last_draw = -1;
            st.round.kan_declared = false;
            st.round.next_deck_ix = kFirstDrawIndex - 16;
            st.players.river[last_p][0] = river_pack_discard(29, false, false);
            st.players.discard_counts[last_p] = 1;
            i8 h13[kTileTypesWithRed] = {};
            const int h13_t[13] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 29, 29, 29, 31};
            for (int t : h13_t) {
                ++h13[t];
            }
            set_player_hand(st.players, opp1, h13);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionOpenKan] = 1U;
            st.legal_action_mask[kActionPass] = 1U;
            std::memcpy(st.players.legal_action_mask[opp1], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(1, kActionOpenKan);
        if (coh.riichi_snaps[1][opp1_u].valid != hydra3::tpu::kSnapEmpty ||
            (coh.last_disc_snap_mask[1] & opp1_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: OpenKan did not clear valid==2U\n");
            return false;
        }

        // Lane 2: frozen valid==1U Riichi snapshot is NEVER overwritten by later discards!
        const int opp2 = (coh.lane_seat[2] + 3) & 3;
        const auto opp2_u = static_cast<std::size_t>(opp2);
        const u8 opp2_bit = static_cast<u8>(1U << static_cast<unsigned int>(opp2));
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[2];
            st.current_player = static_cast<i8>(opp2);
            st.round.target = -1;
            st.round.last_draw = 0;
            st.round.score[opp2] = 250;
            st.round.next_deck_ix = kFirstDrawIndex - 12;
            std::memset(st.players.can_win, 0, sizeof(st.players.can_win));
            st.players.riichi[opp2] = false;
            st.players.riichi_declared[opp2] = false;
            st.players.is_hand_concealed[opp2] = true;
            st.players.meld_counts[opp2] = 0;
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 8};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp2, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[8] = 1U;
            st.legal_action_mask[kActionTsumogiri] = 1U;
            st.legal_action_mask[kActionRiichi] = 1U;
            std::memcpy(st.players.legal_action_mask[opp2], st.legal_action_mask, kMaxActions);
            cm.clear_riichi_snaps_lane(2U);
        }
        step_one_lane(2, kActionRiichiDiscardFirst + 8);
        if (coh.riichi_snaps[2][opp2_u].valid != hydra3::tpu::kSnapRiichi ||
            coh.riichi_snaps[2][opp2_u].d_tile37 != 8U ||
            (coh.riichi_snap_mask[2] & opp2_bit) == 0U ||
            (coh.last_disc_snap_mask[2] & opp2_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: frozen Riichi capture failed on lane 2\n");
            return false;
        }
        // Subsequent post-Riichi tsumogiri discard of 17 (9p) must NEVER overwrite valid==1U!
        {
            auto& cm = ext.cohort_mut(0);
            State& st = cm.states[2];
            st.current_player = static_cast<i8>(opp2);
            st.round.target = -1;
            st.round.last_draw = 17;
            st.players.riichi[opp2] = true;
            i8 h14[kTileTypesWithRed] = {};
            const int h14_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 17};
            for (int t : h14_t) {
                ++h14[t];
            }
            set_player_hand(st.players, opp2, h14);
            clear_mask(st.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st.players.legal_action_mask[p]);
            }
            st.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st.players.legal_action_mask[opp2], st.legal_action_mask, kMaxActions);
        }
        step_one_lane(2, kActionTsumogiri);
        if (coh.riichi_snaps[2][opp2_u].valid != hydra3::tpu::kSnapRiichi ||
            coh.riichi_snaps[2][opp2_u].d_tile37 != 8U ||
            coh.riichi_snaps[2][opp2_u].is_tsumogiri != 0U ||
            coh.riichi_snaps[2][opp2_u].pad != 0U || (coh.riichi_snap_mask[2] & opp2_bit) == 0U ||
            (coh.last_disc_snap_mask[2] & opp2_bit) != 0U) {
            std::fprintf(stderr, "FAIL[24a]: subsequent post-Riichi discard overwrote valid==1U\n");
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
