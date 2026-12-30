#include <memory>

#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

namespace {

__attribute__((noinline)) std::unique_ptr<hydra3::tpu_ext::ExtEvalPool> make_riichi_ext_pool(
    const std::string& tables_dir
) {
    return std::make_unique<hydra3::tpu_ext::ExtEvalPool>(
        tables_dir,
        8,
        1,
        2,
        "v72",
        false,
        false,
        kWireVersionV72,
        kWireVersionV72
    );
}

}  // namespace

bool verify_riichi_snap_scrub_zero_leak(const std::string& tables_dir) {
    // Part 22a: scrub_riichi_snap_state zero-leak invariants (tedashi & tsumogiri).
    {
        BeliefSearchPool sp_init(tables_dir, 16, 2);
        const Tables& tb = sp_init.tables();
        const RuleConfig rules = sp_init.rules();
        EngineConfig ecfg{};
        ecfg.rules = rules;
        ecfg.fused_riichi = true;
        State dirty{};
        u32 deal = 0U;
        reset_with_seed(tb, dirty, 0x22A001ULL, deal, ecfg);
        dirty.round.last_draw = 17;  // 9p sentinel
        dirty.players.river[1][0] = river_pack_discard(0, false, false);
        dirty.players.discard_counts[1] = 1;
        for (int p = 0; p < kPlayers; ++p) {
            dirty.players.can_win[p][p] = true;
            dirty.players.has_yaku[p][0] = true;
            dirty.players.has_yaku[p][1] = true;
            dirty.players.fan[p][0] = 3;
            dirty.players.fan[p][1] = 4;
            dirty.players.fu[p][0] = 30;
            dirty.players.fu[p][1] = 40;
            dirty.players.furiten_by_discard[p] = true;
            dirty.players.furiten_by_pass[p] = true;
            dirty.players.legal_action_mask[p][0] = 1U;
            dirty.players.hand_ids[p][0] = 7;
        }
        dirty.legal_action_mask[0] = 1U;
        dirty.round.ura_dora_indicators[0] = 27;

        auto verify_scrubbed =
            [&](const State& sc, int exp_actor, i8 exp_last_draw, const char* tg) -> bool {
            if (sc.current_player != static_cast<i8>(exp_actor) ||
                sc.round.last_draw != exp_last_draw) {
                std::fprintf(
                    stderr,
                    "FAIL[22a-%s]: actor/last_draw mismatch (%d vs %d, %d vs %d)\n",
                    tg,
                    static_cast<int>(sc.current_player),
                    exp_actor,
                    static_cast<int>(sc.round.last_draw),
                    static_cast<int>(exp_last_draw)
                );
                return false;
            }
            for (int i = 0; i < kPhysicalTiles; ++i) {
                if (sc.round.deck[i] != 0) {
                    std::fprintf(stderr, "FAIL[22a-%s]: deck leak at %d\n", tg, i);
                    return false;
                }
            }
            for (int i = 0; i < kMaxDoraIndicators; ++i) {
                if (sc.round.ura_dora_indicators[i] != -1) {
                    std::fprintf(stderr, "FAIL[22a-%s]: ura leak at %d\n", tg, i);
                    return false;
                }
            }
            for (int a = 0; a < kMaxActions; ++a) {
                if (sc.legal_action_mask[a] != 0U) {
                    std::fprintf(stderr, "FAIL[22a-%s]: env legal mask leak\n", tg);
                    return false;
                }
            }
            for (int p = 0; p < kPlayers; ++p) {
                for (int f = 0; f < kTileTypes; ++f) {
                    if (sc.players.hand[p][f] != 0 || sc.players.can_win[p][f]) {
                        std::fprintf(stderr, "FAIL[22a-%s]: hand/can_win leak p=%d\n", tg, p);
                        return false;
                    }
                }
                for (int t = 0; t < kTileTypesWithRed; ++t) {
                    if (sc.players.hand_with_red[p][t] != 0) {
                        std::fprintf(stderr, "FAIL[22a-%s]: hand_with_red leak p=%d\n", tg, p);
                        return false;
                    }
                }
                for (int i = 0; i < kMaxHandTiles; ++i) {
                    if (sc.players.hand_ids[p][i] != -1) {
                        std::fprintf(stderr, "FAIL[22a-%s]: hand_ids leak p=%d\n", tg, p);
                        return false;
                    }
                }
                for (int a = 0; a < kMaxActions; ++a) {
                    if (sc.players.legal_action_mask[p][a] != 0U) {
                        std::fprintf(stderr, "FAIL[22a-%s]: player mask leak p=%d\n", tg, p);
                        return false;
                    }
                }
                if (sc.players.has_yaku[p][0] || sc.players.has_yaku[p][1] ||
                    sc.players.fan[p][0] != 0 || sc.players.fan[p][1] != 0 ||
                    sc.players.fu[p][0] != 0 || sc.players.fu[p][1] != 0 ||
                    sc.players.furiten_by_discard[p] || sc.players.furiten_by_pass[p]) {
                    std::fprintf(stderr, "FAIL[22a-%s]: yaku/furiten leak p=%d\n", tg, p);
                    return false;
                }
            }
            // Public fields preserved.
            if (sc.players.discard_counts[1] != 1 ||
                sc.players.river[1][0] != dirty.players.river[1][0] ||
                sc.round.dora_indicators[0] != dirty.round.dora_indicators[0]) {
                std::fprintf(stderr, "FAIL[22a-%s]: public river/dora corrupted\n", tg);
                return false;
            }
            return true;
        };

        State s_ted = dirty;
        scrub_riichi_snap_state(s_ted, 2, 4, false);
        if (!verify_scrubbed(s_ted, 2, static_cast<i8>(-1), "tedashi")) {
            return false;
        }
        State s_tg = dirty;
        scrub_riichi_snap_state(s_tg, 3, 35, true);
        if (!verify_scrubbed(s_tg, 3, static_cast<i8>(35), "tsumogiri")) {
            return false;
        }
    }
    return true;
}

bool verify_ext_eval_riichi_transitions(const std::string& tables_dir) {
    // Part 22b: Live ExtEvalPool deterministic transitions (black tedashi, red-5 tedashi,
    // tsumogiri, legacy 2-step kActionRiichi, post-Riichi ankan invalidation, kyoku clear,
    // and get_hero_riichi_snaps) + live gameplay capture into K=64 SWAR worlds.
    {
        auto ext_holder = make_riichi_ext_pool(tables_dir);
        auto& ext = *ext_holder;
        ext.reset_ext_eval(0x22B001ULL, 32, false, true, false, "v72");
        const std::vector<int> b8 = {8};
        ext.prepare_cohort_initial(0, b8, b8);

        auto setup_pre_riichi_lane =
            [&](int lane, const int tiles14[14], int last_draw_t, int& out_opp_seat) {
                auto& coh = ext.cohort_mut(0);
                const int hero_seat = coh.lane_seat[static_cast<std::size_t>(lane)];
                const int opp = (hero_seat + 3) & 3;
                out_opp_seat = opp;
                State& st = coh.states[static_cast<std::size_t>(lane)];
                st.current_player = static_cast<i8>(opp);
                st.round.target = -1;
                st.round.last_draw = static_cast<i8>(last_draw_t);
                st.round.score[opp] = 250;
                st.round.next_deck_ix = kFirstDrawIndex - 12;
                st.players.riichi[opp] = false;
                st.players.riichi_declared[opp] = false;
                st.players.is_hand_concealed[opp] = true;
                st.players.meld_counts[opp] = 0;
                st.players.n_kan[opp] = 0;
                i8 h37[kTileTypesWithRed] = {};
                for (int i = 0; i < 14; ++i) {
                    ++h37[tiles14[i]];
                }
                set_player_hand(st.players, opp, h37);
                clear_mask(st.legal_action_mask);
                for (int p = 0; p < kPlayers; ++p) {
                    clear_mask(st.players.legal_action_mask[p]);
                }
                for (int f = 0; f < kTileTypesWithRed; ++f) {
                    st.legal_action_mask[f] = (h37[f] > 0) ? 1U : 0U;
                }
                st.legal_action_mask[last_draw_t] = (h37[last_draw_t] >= 2) ? 1U : 0U;
                st.legal_action_mask[kActionTsumogiri] = 1U;
                st.legal_action_mask[kActionRiichi] = 1U;
                std::memcpy(st.players.legal_action_mask[opp], st.legal_action_mask, kMaxActions);
                coh.clear_riichi_snaps_lane(static_cast<std::size_t>(lane));
            };

        auto find_cand_idx = [](const i32* cands, int nl, int want_act) -> int {
            for (int i = 0; i < nl && i < 32; ++i) {
                if (cands[i] == want_act) {
                    return i;
                }
            }
            return -1;
        };

        // Lane 0: black tedashi Riichi (discard 9m = 8, last_draw = 1m = 0)
        // Lane 1: red-5 tedashi Riichi (discard red 5m = 34, last_draw = 1m = 0)
        // Lane 2: tsumogiri Riichi (last_draw = red 5p = 35, act = kActionRiichiTsumogiri = 124)
        // Lane 3: tsumogiri Riichi -> post-Riichi ankan of East (27) invalidates snap (1 -> 0)
        // Lane 4: legacy 2-step kActionRiichi (72) -> discard 9m (8)
        // Hand base (13 tiles tenpai): 123m 456p 789s 27,27,27 (EEE) + 31 (Haku) -> waits on Haku!
        const int h_l0[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 8};
        const int h_l1[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 34};
        const int h_l2[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 35};
        int opp0 = 0, opp1 = 0, opp2 = 0, opp3 = 0, opp4 = 0;
        setup_pre_riichi_lane(0, h_l0, 0, opp0);
        setup_pre_riichi_lane(1, h_l1, 0, opp1);
        setup_pre_riichi_lane(2, h_l2, 35, opp2);
        setup_pre_riichi_lane(3, h_l2, 35, opp3);
        setup_pre_riichi_lane(4, h_l0, 0, opp4);
        ext.prepare_cohort_initial(0, b8, b8);

        const auto& coh = ext.cohort(0);
        std::vector<i32> h_acts(static_cast<std::size_t>(std::max(1, coh.n_hero)), 0);
        std::vector<i32> o_acts(static_cast<std::size_t>(std::max(1, coh.n_opp)), 0);
        for (int os = 0; os < coh.n_opp; ++os) {
            const int g = coh.opp_nn_lanes[static_cast<std::size_t>(os)];
            const i32* cands = coh.opp_v72_cand_actions.data() + static_cast<std::size_t>(os) * 32U;
            const int nl = coh.opp_v72_legal_counts.ptr[os];
            int want = -1;
            if (g == 0) {
                want = kActionRiichiDiscardFirst + 8;
            } else if (g == 1) {
                want = kActionRiichiDiscardFirst + 34;
            } else if (g == 2 || g == 3) {
                want = kActionRiichiTsumogiri;
            }
            if (want >= 0) {
                const int ci = find_cand_idx(cands, nl, want);
                if (ci < 0) {
                    std::fprintf(stderr, "FAIL[22b]: lane %d missing fused riichi %d\n", g, want);
                    return false;
                }
                o_acts[static_cast<std::size_t>(os)] = ci;
            }
        }
        // Step lanes 0..3 via public step_and_prepare_indexed; lane 4 will be tested via 2-step.
        ext.step_and_prepare_indexed(
            0,
            hydra3::tpu_ext::ExtOppKind::kV72,
            h_acts.data(),
            coh.n_hero,
            o_acts.data(),
            coh.n_opp,
            b8,
            b8
        );

        auto check_snap =
            [&](int lane, int opp, u8 exp_v, u8 exp_d, u8 exp_tg, i8 exp_ld, const char* tag)
            -> bool {
            const auto& c = ext.cohort(0);
            const auto lu = static_cast<std::size_t>(lane);
            const RiichiSnapSlot& sl = c.riichi_snaps[lu][static_cast<std::size_t>(opp)];
            const u8 bit = static_cast<u8>(1U << static_cast<unsigned int>(opp));
            const bool bit_set = (c.riichi_snap_mask[lu] & bit) != 0U;
            if (sl.valid != exp_v || (exp_v != 0U) != bit_set) {
                std::fprintf(
                    stderr,
                    "FAIL[22b-%s]: valid=%u mask=0x%02x opp=%d\n",
                    tag,
                    static_cast<unsigned>(sl.valid),
                    static_cast<unsigned>(c.riichi_snap_mask[lu]),
                    opp
                );
                return false;
            }
            if (exp_v != 0U) {
                if (sl.d_tile37 != exp_d || sl.is_tsumogiri != exp_tg ||
                    sl.state.round.last_draw != exp_ld || sl.state.players.hand[opp][0] != 0 ||
                    sl.state.round.deck[0] != 0 || sl.state.round.ura_dora_indicators[0] != -1) {
                    std::fprintf(
                        stderr,
                        "FAIL[22b-%s]: d=%u(exp %u) tg=%u(exp %u) ld=%d(exp %d)\n",
                        tag,
                        static_cast<unsigned>(sl.d_tile37),
                        static_cast<unsigned>(exp_d),
                        static_cast<unsigned>(sl.is_tsumogiri),
                        static_cast<unsigned>(exp_tg),
                        static_cast<int>(sl.state.round.last_draw),
                        static_cast<int>(exp_ld)
                    );
                    return false;
                }
            }
            return true;
        };

        if (!check_snap(0, opp0, 1U, 8U, 0U, -1, "black-tedashi") ||
            !check_snap(1, opp1, 1U, 34U, 0U, -1, "red5-tedashi") ||
            !check_snap(2, opp2, 1U, 35U, 1U, 35, "tsumogiri-red5") ||
            !check_snap(3, opp3, 1U, 35U, 1U, 35, "pre-ankan")) {
            return false;
        }

        // Verify get_hero_riichi_snaps on hero lanes (guaranteed non-empty since kamicha discarded)
        // plus out_of_range bounds check.
        if (coh.n_hero <= 0) {
            std::fprintf(stderr, "FAIL[22b]: expected n_hero > 0 after kamicha Riichi\n");
            return false;
        }
        {
            std::vector<i32> h_slots(static_cast<std::size_t>(coh.n_hero));
            for (int i = 0; i < coh.n_hero; ++i) {
                h_slots[static_cast<std::size_t>(i)] = i;
            }
            constexpr std::size_t kSB = sizeof(RiichiSnapSlot);
            std::vector<u8> sb(static_cast<std::size_t>(coh.n_hero) * 4U * kSB, 0xAAU);
            std::vector<u8> sm(static_cast<std::size_t>(coh.n_hero), 0xAAU);
            ext.get_hero_riichi_snaps(0, h_slots.data(), coh.n_hero, sb.data(), sm.data());
            bool saw_nonzero_mask = false;
            for (int i = 0; i < coh.n_hero; ++i) {
                const int lane = coh.hero_nn_lanes[static_cast<std::size_t>(i)];
                if (sm[static_cast<std::size_t>(i)] != 0U) {
                    saw_nonzero_mask = true;
                }
                if (sm[static_cast<std::size_t>(i)] !=
                        coh.riichi_snap_mask[static_cast<std::size_t>(lane)] ||
                    std::memcmp(
                        sb.data() + static_cast<std::size_t>(i) * 4U * kSB,
                        coh.riichi_snaps[static_cast<std::size_t>(lane)].data(),
                        4U * kSB
                    ) != 0) {
                    std::fprintf(stderr, "FAIL[22b]: get_hero_riichi_snaps mismatch\n");
                    return false;
                }
            }
            if (!saw_nonzero_mask) {
                std::fprintf(stderr, "FAIL[22b]: get_hero_riichi_snaps saw all-zero snap_mask\n");
                return false;
            }
            bool threw = false;
            try {
                const i32 bad[1] = {coh.n_hero};
                ext.get_hero_riichi_snaps(0, bad, 1, sb.data(), sm.data());
            } catch (const std::out_of_range&) {
                threw = true;
            }
            if (!threw) {
                std::fprintf(stderr, "FAIL[22b]: get_hero_riichi_snaps did not bounds-check\n");
                return false;
            }
        }

        // Now trigger post-Riichi Ankan on Lane 3 (opp3 draws 4th East = 27 and self-kans 27),
        // AND trigger kyoku boundary Tsumo on Lane 2 (opp2 draws Haku = 31 and calls kActionTsumo).
        {
            auto& cm = ext.cohort_mut(0);
            // Lane 3: opp3 in Riichi with 4x East (27) -> legal self-kan action (37 + 27 = 64).
            State& st3 = cm.states[3];
            st3.current_player = static_cast<i8>(opp3);
            st3.round.target = -1;
            st3.players.riichi[opp3] = true;
            i8 h3[kTileTypesWithRed] = {};
            const int h3_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 27, 31};
            for (int t : h3_t) {
                ++h3[t];
            }
            set_player_hand(st3.players, opp3, h3);
            st3.round.last_draw = 27;
            clear_mask(st3.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st3.players.legal_action_mask[p]);
            }
            st3.legal_action_mask[kActionTsumogiri] = 1U;
            st3.legal_action_mask[kTileTypesWithRed + 27] = 1U;
            std::memcpy(st3.players.legal_action_mask[opp3], st3.legal_action_mask, kMaxActions);

            // Lane 2: opp2 in Riichi draws winning Haku (31) -> kActionTsumo ends kyoku!
            State& st2 = cm.states[2];
            st2.current_player = static_cast<i8>(opp2);
            st2.round.target = -1;
            st2.players.riichi[opp2] = true;
            i8 h2[kTileTypesWithRed] = {};
            const int h2_t[14] = {0, 1, 2, 12, 13, 14, 24, 25, 26, 27, 27, 27, 31, 31};
            for (int t : h2_t) {
                ++h2[t];
            }
            set_player_hand(st2.players, opp2, h2);
            st2.round.last_draw = 31;
            st2.players.can_win[opp2][31] = true;
            st2.players.has_yaku[opp2][kWinCurrentTile] = true;
            st2.players.fan[opp2][kWinCurrentTile] = 2;
            st2.players.fu[opp2][kWinCurrentTile] = 30;
            clear_mask(st2.legal_action_mask);
            for (int p = 0; p < kPlayers; ++p) {
                clear_mask(st2.players.legal_action_mask[p]);
            }
            st2.legal_action_mask[kActionTsumo] = 1U;
            st2.legal_action_mask[kActionTsumogiri] = 1U;
            std::memcpy(st2.players.legal_action_mask[opp2], st2.legal_action_mask, kMaxActions);
        }
        ext.prepare_cohort_initial(0, b8, b8);
        h_acts.assign(static_cast<std::size_t>(std::max(1, coh.n_hero)), 0);
        o_acts.assign(static_cast<std::size_t>(std::max(1, coh.n_opp)), 0);
        for (int os = 0; os < coh.n_opp; ++os) {
            const int g = coh.opp_nn_lanes[static_cast<std::size_t>(os)];
            const i32* cands = coh.opp_v72_cand_actions.data() + static_cast<std::size_t>(os) * 32U;
            const int nl = coh.opp_v72_legal_counts.ptr[os];
            if (g == 3) {
                const int ci = find_cand_idx(cands, nl, kTileTypesWithRed + 27);
                if (ci < 0) {
                    std::fprintf(stderr, "FAIL[22b]: lane 3 missing post-riichi ankan\n");
                    return false;
                }
                o_acts[static_cast<std::size_t>(os)] = ci;
            } else if (g == 2) {
                const int ci = find_cand_idx(cands, nl, kActionTsumo);
                if (ci < 0) {
                    std::fprintf(stderr, "FAIL[22b]: lane 2 missing kActionTsumo\n");
                    return false;
                }
                o_acts[static_cast<std::size_t>(os)] = ci;
            }
        }
        ext.step_and_prepare_indexed(
            0,
            hydra3::tpu_ext::ExtOppKind::kV72,
            h_acts.data(),
            coh.n_hero,
            o_acts.data(),
            coh.n_opp,
            b8,
            b8
        );
        if (!check_snap(3, opp3, 0U, 0U, 0U, 0, "post-riichi-ankan-inval")) {
            return false;
        }
        if (coh.riichi_snap_mask[2] != 0U || coh.riichi_pending_mask[2] != 0U ||
            coh.riichi_snaps[2][static_cast<std::size_t>(opp2)].valid != 0U) {
            std::fprintf(stderr, "FAIL[22b]: kyoku boundary did not clear lane 2 snaps\n");
            return false;
        }

        // Legacy 2-step kActionRiichi (72) -> discard 9m (8) on Lane 4 via direct lane_action.
        setup_pre_riichi_lane(4, h_l0, 0, opp4);
        {
            auto& cm = ext.cohort_mut(0);
            for (int g = 0; g < 8; ++g) {
                cm.lane_alive[static_cast<std::size_t>(g)] = (g == 4) ? 1U : 0U;
            }
            cm.n_hero = 0;
            cm.n_opp = 0;
            cm.hero_nn_lanes.clear();
            cm.lane_action[4] = kActionRiichi;
        }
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
        if ((coh.riichi_pending_mask[4] & static_cast<u8>(1U << static_cast<unsigned>(opp4))) ==
                0U ||
            coh.riichi_snaps[4][static_cast<std::size_t>(opp4)].valid != 0U) {
            std::fprintf(stderr, "FAIL[22b]: legacy 2-step kActionRiichi did not arm pending\n");
            return false;
        }
        {
            auto& cm = ext.cohort_mut(0);
            for (int g = 0; g < 8; ++g) {
                cm.lane_alive[static_cast<std::size_t>(g)] = (g == 4) ? 1U : 0U;
            }
            cm.n_hero = 0;
            cm.n_opp = 0;
            cm.hero_nn_lanes.clear();
            cm.lane_action[4] = 8;
        }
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
        if (!check_snap(4, opp4, 1U, 8U, 0U, -1, "legacy-2step-riichi") ||
            coh.riichi_pending_mask[4] != 0U) {
            return false;
        }
    }
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
