#include "tests/belief_search_host/host_tests.hpp"

namespace hydra3_tpu_tests::belief_search_host {

bool test_south4_west_exact_playout(const std::string& tables_dir) {
    BeliefSearchPool sp(tables_dir, 64, 4);
    const H3Grp2Mlp vgrp = make_test_vgrp();
    sp.set_vgrp(vgrp);
    const Tables& tables = sp.tables();
    const RuleConfig rules = sp.rules();

    auto make_midround_tsumo_root =
        [&](int round_num, int dealer, const i32 sc100[4], int honba, int kyotaku, u64 seed)
        -> State {
        EngineConfig ecfg_lin{};
        ecfg_lin.rules = rules;
        ecfg_lin.per_seat_draw_queues = false;
        WallSlot wslot{};
        prepare_next_wall(tables, rules, seed, 1U, wslot);
        State st{};
        reset_with_dealer(tables, st, 0, wslot.round, ecfg_lin);
        st.current_player = 0;
        st.round.dealer = static_cast<i8>(dealer);
        for (int p = 0; p < kPlayers; ++p) {
            st.round.seat_wind[p] = static_cast<i8>((p - dealer + kPlayers) % kPlayers);
            st.round.score[p] = sc100[p];
        }
        st.round.round = static_cast<i8>(round_num);
        st.round.round_limit = 7;
        st.round.honba = honba;
        st.round.kyotaku = static_cast<i8>(kyotaku);
        // 4 non-claimed discards + 5 live draws (next_deck_ix=78) => not first turn (no Tenhou).
        const int disc4[4] = {0, 8, 9, 17};
        for (int p = 0; p < kPlayers; ++p) {
            st.players.river[p][0] = river_pack_discard(disc4[p], false, false);
            st.players.discard_counts[p] = 1;
        }
        st.round.next_deck_ix = kFirstDrawIndex - 5;
        st.round.dora_indicators[0] = 27;  // East -> dora South (not in Tanyao hand)
        st.round.deck[kFirstDoraIndicatorIndex] = 27;
        // Clean closed Tanyao Tsumo (2 han 30 fu: 500/1000 non-dealer or 1000-all dealer).
        i8 h37[kTileTypesWithRed] = {};
        const int tiles14[14] = {1, 2, 3, 4, 5, 6, 10, 11, 12, 23, 24, 25, 16, 16};
        for (int t : tiles14) {
            ++h37[t];
        }
        set_player_hand(st.players, 0, h37);
        st.round.last_draw = 16;
        st.players.riichi[0] = false;
        st.players.is_hand_concealed[0] = true;
        clear_mask(st.legal_action_mask);
        clear_mask(st.players.legal_action_mask[0]);
        st.legal_action_mask[kActionTsumo] = 1U;
        st.players.legal_action_mask[0][kActionTsumo] = 1U;
        return st;
    };

    auto verify_exact_terminal_ranks = [&](const SearchSlotBank& bk, int K, const char* tag) {
        for (int l = 0; l < K; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            const State& s = bk.states[lu];
            if (bk.active.ptr[lu] != 0U || bk.latched.ptr[lu] == 0U ||
                bk.latched_term.ptr[lu] == 0U || !s.terminated) {
                std::fprintf(
                    stderr,
                    "FAIL[20-%s]: lane=%d did not terminate cleanly (act=%u lat=%u term=%u)\n",
                    tag,
                    l,
                    static_cast<unsigned>(bk.active.ptr[lu]),
                    static_cast<unsigned>(bk.latched.ptr[lu]),
                    static_cast<unsigned>(bk.latched_term.ptr[lu])
                );
                return false;
            }
            const int hero = bk.root_seat.ptr[lu] & 3;
            u8 iw[4];
            i32 sc_pts[4];
            for (int p = 0; p < kPlayers; ++p) {
                iw[p] = static_cast<u8>(s.round.init_wind[p] & 3);
                sc_pts[p] = s.round.score[p] * 100;
            }
            const int exp_rk = agari_compute_rank(
                sc_pts[0],
                sc_pts[1],
                sc_pts[2],
                sc_pts[3],
                agari_pack_init_wind(iw),
                hero
            );
            if (!approx(bk.leaf_util.ptr[lu], kDefaultPayoffPl120[exp_rk], 1.0e-7F)) {
                std::fprintf(
                    stderr,
                    "FAIL[20-%s]: lane=%d terminal util=%.6f expected %.6f (rk=%d)\n",
                    tag,
                    l,
                    bk.leaf_util.ptr[lu],
                    kDefaultPayoffPl120[exp_rk],
                    exp_rk
                );
                return false;
            }
            for (int r = 0; r < 4; ++r) {
                const float want = (r == exp_rk) ? 1.0F : 0.0F;
                if (!approx(
                        bk.leaf_rank4.ptr[lu * 4U + static_cast<std::size_t>(r)],
                        want,
                        1e-7F
                    )) {
                    std::fprintf(
                        stderr,
                        "FAIL[20-%s]: lane=%d terminal rank4[%d] not exact 1-hot\n",
                        tag,
                        l,
                        r
                    );
                    return false;
                }
            }
        }
        return true;
    };

    auto pick_fast_finish = [](const i32* aids, int lc) -> int {
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionTsumo || aids[c] == kActionRon) {
                return c;
            }
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionPass) {
                return c;
            }
        }
        for (int c = 0; c < lc && c < 32; ++c) {
            if (aids[c] == kActionTsumogiri) {
                return c;
            }
        }
        return 0;
    };

    constexpr int K = 8;

    // 20a: South-4 dealer renchan Tsumo (dealer not 1st, <30k) MUST continue playing South-4
    // honba 1 instead of latching, and play all the way to exact s.terminated == true.
    {
        const i32 sc_s4_ren[4] = {200, 290, 260, 250};
        const State root = make_midround_tsumo_root(7, 0, sc_s4_ren, 0, 0, 0x20A001ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            K,
            0x20A100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = K;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20A200ULL;

        const int act0 = sp.load_stage2_wave(0, in, K);
        const int act1 = sp.load_stage2_wave(1, in, K);
        const auto& bk0 = sp.slot_bank(0);
        const auto& bk1 = sp.slot_bank(1);
        if (act0 != K || act1 != K) {
            std::fprintf(stderr, "FAIL[20a]: South-4 renchan latched early (act=%d)\n", act0);
            return false;
        }
        for (int l = 0; l < K; ++l) {
            const State& s = bk0.states[static_cast<std::size_t>(l)];
            if (bk0.active.ptr[l] != 1U || bk0.latched.ptr[l] != 0U || s.terminated ||
                s.round.round != 7 || s.round.honba != 1 || s.round.dealer != 0 ||
                vr2_detail::compute_live_wall(s) != 69) {
                std::fprintf(
                    stderr,
                    "FAIL[20a]: lane=%d bad post-renchan state (rnd=%d hb=%d dlr=%d lw=%d)\n",
                    l,
                    static_cast<int>(s.round.round),
                    s.round.honba,
                    static_cast<int>(s.round.dealer),
                    vr2_detail::compute_live_wall(s)
                );
                return false;
            }
        }

        // Roll both Slot 0 (step_wave) and Slot 1 (step_wave_and_pack_pub) to exact termination.
        const int buckets[2] = {4, 8};
        int n0 = act0;
        int n1 = act1;
        std::vector<i32> a0(K, 0);
        std::vector<i32> a1;
        int waves = 0;
        while (n0 > 0 && waves < 1500) {
            for (int l = 0; l < K; ++l) {
                if (bk0.active.ptr[l] != 0U) {
                    a0[static_cast<std::size_t>(l)] = pick_fast_finish(
                        bk0.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U,
                        bk0.legal_counts.ptr[l]
                    );
                } else {
                    a0[static_cast<std::size_t>(l)] = 0;
                }
            }
            const int nc = bk1.n_compacted;
            a1.assign(static_cast<std::size_t>(std::max(bk1.active_pub_bucket, nc)), 0);
            const FlatPartBuffer& fb1 = *bk1.cur_pub_buf;
            const auto* lc1 = reinterpret_cast<const i32*>(
                fb1.flat_u32.ptr + fb1.layout.meta_i32.start +
                static_cast<std::size_t>(fb1.layout.b_maj)
            );
            for (int i = 0; i < nc; ++i) {
                const int orig = bk1.compact_mode ? bk1.active_orig_idx.ptr[i] : i;
                if (bk1.active.ptr[orig] != 0U) {
                    a1[static_cast<std::size_t>(i)] = pick_fast_finish(
                        bk1.cand_action_id_bk.ptr + static_cast<std::size_t>(orig) * 32U,
                        lc1[static_cast<std::size_t>(i)]
                    );
                }
            }
            n0 = sp.step_wave(0, a0.data(), true);
            n1 = sp.step_wave_and_pack_pub(
                       1,
                       a1.data(),
                       static_cast<int>(a1.size()),
                       true,
                       buckets,
                       2
            )
                     .n_active;
            if (n0 != n1) {
                std::fprintf(stderr, "FAIL[20a]: wave=%d step_wave vs fused mismatch\n", waves);
                return false;
            }
            ++waves;
        }
        if (n0 != 0 || !verify_exact_terminal_ranks(bk0, K, "20a-s0") ||
            !verify_exact_terminal_ranks(bk1, K, "20a-s1")) {
            return false;
        }
        for (int l = 0; l < K; ++l) {
            const auto lu = static_cast<std::size_t>(l);
            if (std::memcmp(&bk0.leaf_util.ptr[lu], &bk1.leaf_util.ptr[lu], sizeof(float)) != 0 ||
                std::memcmp(
                    bk0.leaf_rank4.ptr + lu * 4U,
                    bk1.leaf_rank4.ptr + lu * 4U,
                    4U * sizeof(float)
                ) != 0) {
                std::fprintf(stderr, "FAIL[20a]: Slot 0 vs Slot 1 mismatch lane=%d\n", l);
                return false;
            }
        }
    }

    // 20b: South-4 legal kActionKyuushu MUST continue South-4 with honba+1 (NOT latch).
    {
        const i32 sc_ky[4] = {240, 260, 250, 250};
        State root = make_midround_tsumo_root(7, 0, sc_ky, 2, 1, 0x20B001ULL);
        trigger_special_abortive_draw(root);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            4,
            0x20B100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_ky[1] = {kActionKyuushu};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 4;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_ky;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20B200ULL;

        const int act = sp.load_stage2_wave(0, in, 4);
        const auto& bk = sp.slot_bank(0);
        if (act != 4) {
            std::fprintf(stderr, "FAIL[20b]: South-4 Kyuushu latched early (act=%d)\n", act);
            return false;
        }
        for (int l = 0; l < 4; ++l) {
            const State& s = bk.states[static_cast<std::size_t>(l)];
            if (bk.active.ptr[l] != 1U || bk.latched.ptr[l] != 0U || s.terminated ||
                s.round.round != 7 || s.round.honba != 3 || s.round.kyotaku != 1 ||
                vr2_detail::compute_live_wall(s) != 69) {
                std::fprintf(stderr, "FAIL[20b]: South-4 Kyuushu state mismatch lane=%d\n", l);
                return false;
            }
        }
    }

    // 20c: South-4 non-dealer Tsumo with all scores < 30,000 enters West-1 (round==8) and plays
    // out to exact hanchan termination (s.terminated == true, exact 1-hot ranks).
    {
        const i32 sc_west[4] = {220, 260, 260, 260};
        const State root = make_midround_tsumo_root(7, 1, sc_west, 0, 0, 0x20C001ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            K,
            0x20C100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = K;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20C200ULL;

        int n_act = sp.load_stage2_wave(0, in, K);
        const auto& bk = sp.slot_bank(0);
        if (n_act != K) {
            std::fprintf(stderr, "FAIL[20c]: South-4 -> West-1 latched early (act=%d)\n", n_act);
            return false;
        }
        for (int l = 0; l < K; ++l) {
            const State& s = bk.states[static_cast<std::size_t>(l)];
            if (bk.active.ptr[l] != 1U || bk.latched.ptr[l] != 0U || s.terminated ||
                s.round.round != 8 || s.round.dealer != 2 || s.round.honba != 0 ||
                vr2_detail::compute_live_wall(s) != 69) {
                std::fprintf(
                    stderr,
                    "FAIL[20c]: lane=%d did not enter West-1 cleanly (rnd=%d dlr=%d hb=%d lw=%d)\n",
                    l,
                    static_cast<int>(s.round.round),
                    static_cast<int>(s.round.dealer),
                    s.round.honba,
                    vr2_detail::compute_live_wall(s)
                );
                return false;
            }
        }
        std::vector<i32> acts(K, 0);
        int waves = 0;
        while (n_act > 0 && waves < 1500) {
            for (int l = 0; l < K; ++l) {
                acts[static_cast<std::size_t>(l)] = (bk.active.ptr[l] != 0U)
                    ? pick_fast_finish(
                          bk.cand_action_id_bk.ptr + static_cast<std::size_t>(l) * 32U,
                          bk.legal_counts.ptr[l]
                      )
                    : 0;
            }
            n_act = sp.step_wave(0, acts.data(), true);
            ++waves;
        }
        if (n_act != 0 || !verify_exact_terminal_ranks(bk, K, "20c-west")) {
            return false;
        }
    }

    // 20d: Control — South-3 (round == 6 < round_limit == 7) dealer renchan & Kyuushu MUST still
    // latch immediately at kyoku end without dealing a next wall.
    {
        const i32 sc_s3[4] = {200, 290, 260, 250};
        const State r_ren = make_midround_tsumo_root(6, 0, sc_s3, 0, 0, 0x20D001ULL);
        const auto sw_ren = sample_conserved_worlds_b1_b2(
            tables,
            r_ren,
            nullptr,
            nullptr,
            4,
            0x20D100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in_ren{};
        in_ren.root_states = &r_ren;
        in_ren.G = 1;
        in_ren.m = 1;
        in_ren.K = 4;
        in_ren.worlds_g_k_4x37 = sw_ren.worlds_4x37.data();
        in_ren.cand_actions_g_m = cand_tsumo;
        in_ren.world_valid_g_k = sw_ren.world_valid.data();
        in_ren.wave_seed = 0x20D200ULL;
        const int act_ren = sp.load_stage2_wave(0, in_ren, 4);
        const auto& bk0 = sp.slot_bank(0);
        if (act_ren != 0) {
            std::fprintf(stderr, "FAIL[20d]: South-3 renchan did not latch (act=%d)\n", act_ren);
            return false;
        }
        for (int l = 0; l < 4; ++l) {
            const State& s = bk0.states[static_cast<std::size_t>(l)];
            if (bk0.latched.ptr[l] != 1U || bk0.latched_term.ptr[l] != 0U || s.terminated ||
                s.round.round != 6 || s.round.honba != 1) {
                std::fprintf(stderr, "FAIL[20d]: South-3 renchan latch metadata mismatch\n");
                return false;
            }
        }

        State r_ky = make_midround_tsumo_root(6, 0, sc_s3, 1, 2, 0x20D301ULL);
        trigger_special_abortive_draw(r_ky);
        const auto sw_ky = sample_conserved_worlds_b1_b2(
            tables,
            r_ky,
            nullptr,
            nullptr,
            4,
            0x20D400ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_ky[1] = {kActionKyuushu};
        Stage2WaveInput in_ky{};
        in_ky.root_states = &r_ky;
        in_ky.G = 1;
        in_ky.m = 1;
        in_ky.K = 4;
        in_ky.worlds_g_k_4x37 = sw_ky.worlds_4x37.data();
        in_ky.cand_actions_g_m = cand_ky;
        in_ky.world_valid_g_k = sw_ky.world_valid.data();
        in_ky.wave_seed = 0x20D500ULL;
        const int act_ky = sp.load_stage2_wave(0, in_ky, 4);
        if (act_ky != 0) {
            std::fprintf(stderr, "FAIL[20d]: South-3 Kyuushu did not latch (act=%d)\n", act_ky);
            return false;
        }
        for (int l = 0; l < 4; ++l) {
            const State& s = bk0.states[static_cast<std::size_t>(l)];
            if (bk0.latched.ptr[l] != 1U || bk0.latched_term.ptr[l] != 0U || s.terminated ||
                s.round.round != 6 || s.round.honba != 2 || s.round.kyotaku != 2) {
                std::fprintf(stderr, "FAIL[20d]: South-3 Kyuushu latch metadata mismatch\n");
                return false;
            }
        }
    }

    // 20e: South-4 immediate termination (non-dealer win pushing top >= 30,000) latches at ply 0
    // with exact 1-hot terminal rank payoff.
    {
        const i32 sc_end[4] = {290, 260, 230, 220};
        const State root = make_midround_tsumo_root(7, 1, sc_end, 0, 0, 0x20E001ULL);
        const auto sw = sample_conserved_worlds_b1_b2(
            tables,
            root,
            nullptr,
            nullptr,
            4,
            0x20E100ULL,
            1.35F,
            0,
            rules
        );
        const i32 cand_tsumo[1] = {kActionTsumo};
        Stage2WaveInput in{};
        in.root_states = &root;
        in.G = 1;
        in.m = 1;
        in.K = 4;
        in.worlds_g_k_4x37 = sw.worlds_4x37.data();
        in.cand_actions_g_m = cand_tsumo;
        in.world_valid_g_k = sw.world_valid.data();
        in.wave_seed = 0x20E200ULL;
        const int act = sp.load_stage2_wave(0, in, 4);
        if (act != 0 || !verify_exact_terminal_ranks(sp.slot_bank(0), 4, "20e-s4end")) {
            return false;
        }
    }

    std::printf(
        "[TEST 20] Exact South-4 renchan, South-4 Kyuushu, West-1 sudden-death play-out to "
        "s.terminated (exact 1-hot ranks) + South-3 kyoku-latch control OK\n"
    );
    return true;
}

}  // namespace hydra3_tpu_tests::belief_search_host
