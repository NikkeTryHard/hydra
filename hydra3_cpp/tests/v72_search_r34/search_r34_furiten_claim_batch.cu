
#include "search_r34_test_support.hpp"

TEST(V72SearchR34, P0SearchSelfFuritenClaimPriorityAndAnkanChankan) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    const std::vector<int> pinfu_dora2_1p = {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11};
    auto reset_clean = [](mahcu::State& s, int cur_p, int dealer) {
        s.round.round = 0;
        s.round.dealer = static_cast<mahcu::i8>(dealer);
        s.round.honba = 0;
        s.round.kyotaku = 0;
        s.round.next_deck_ix = 50;
        s.round.last_deck_ix = 14;
        s.round.n_kan_doras = 0;
        s.round.dora_indicators[0] = 2;
        s.round.ura_dora_indicators[0] = 32;
        s.round.deck[mahcu::kFirstDoraIndicatorIndex] = 2;
        s.round.target = -1;
        s.round.last_draw = -1;
        s.round.kan_declared = 0;
        s.round.can_after_kan = 0;
        s.round.is_haitei = 0;
        s.round.round_step = 0;
        s.current_player = static_cast<mahcu::i8>(cur_p);
        for (int p = 0; p < 4; ++p) {
            s.round.score[p] = 250;
            s.round.init_wind[p] = static_cast<mahcu::i8>(p);
            s.round.seat_wind[p] = static_cast<mahcu::i8>((p - dealer + 4) & 3);
            s.players.riichi[p] = false;
            s.players.riichi_declared[p] = false;
            s.players.double_riichi[p] = false;
            s.players.ippatsu[p] = false;
            s.players.meld_counts[p] = 0;
            s.players.n_kan[p] = 0;
            s.players.discard_counts[p] = 0;
            s.players.is_hand_concealed[p] = true;
            s.players.furiten_by_discard[p] = false;
            s.players.furiten_by_pass[p] = false;
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                s.players.hand[p][f] = 0;
                s.players.can_win[p][f] = false;
            }
            for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                s.players.hand_with_red[p][f] = 0;
            }
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                s.players.legal_action_mask[p][a] = 0U;
            }
        }
    };

    // 1. P1.6 self-furiten fix: Seat 1 is in accepted Riichi waiting on 1p(9). Seat 3 discards
    //    1p(9) -> history[rstep-1] IS 1p(9), Hero (Seat 0, dist=1) is offered Ron.
    //    Seat 1 (dist=2 > 1) MUST NOT be self-furitened by the current unclaimed discard 1p(9)
    //    and MUST receive kActionRon!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72930ULL, false);
        wb.reset();
        mahcu::State s{};
        wb.download_states(&s);
        reset_clean(s, 3, 3);
        s.round.last_draw = 9;
        s.players.riichi[1] = true;
        // Seat 1 declared Riichi earlier on East(27); NO 1p was discarded before Seat 3's discard.
        s.round.round_step = 2;
        s.round.action_history[0][0] = 1;
        s.round.action_history[1][0] = mahcu::kActionRiichi;
        s.round.action_history[2][0] = -1;
        s.round.action_history[0][1] = 1;
        s.round.action_history[1][1] = 27;
        s.round.action_history[2][1] = 0;
        for (int f : pinfu_dora2_1p) {
            s.players.hand[0][f] += 1;
            s.players.hand_with_red[0][f] += 1;
        }
        s.players.can_win[0][9] = true;
        for (int f : {0, 2, 4, 6, 8, 13, 15, 17, 18, 22, 27, 29, 31}) {
            s.players.hand[1][f] += 1;
            s.players.hand_with_red[1][f] += 1;
            s.players.hand[2][f] += 1;
            s.players.hand_with_red[2][f] += 1;
        }
        for (int f : {9, 0, 2, 4, 6, 8, 14, 16, 18, 22, 27, 28, 30, 32}) {
            s.players.hand[3][f] += 1;
            s.players.hand_with_red[3][f] += 1;
        }
        s.players.legal_action_mask[3][9] = 1U;
        mahcu::sync_env_mask(s);
        wb.upload_states_async(&s, 1);

        const mahcu::i32 disc1p = 9;
        wb.step(&disc1p);

        std::vector<std::uint8_t> h_oh(3U * 34U, 0U), h_oa(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 0 = Seat 1 (Riichi!)
        }
        h_oh[1U * 34U + 30U] = 13U;
        h_oh[2U * 34U + 30U] = 13U;
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{};
        iv.opp_hands_3x34 = d_oh;
        iv.opp_aka_3x3 = d_oa;
        iv.hero_seat = 0;
        iv.num_worlds = 1;
        wb.inject_belief_worlds_async(iv, nullptr);

        mahcu::State post{};
        wb.download_states(&post);
        EXPECT_EQ(post.current_player, 0);
        EXPECT_FALSE(post.players.furiten_by_pass[1]);
        EXPECT_EQ(post.players.legal_action_mask[1][mahcu::kActionRon], 1U);
        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }

    // 2. Bug 1B elapsed claim priority:
    //    (a) Hero (Seat 1, dist=2 from Seat 3) is answering Ron; Seat 0 (dist=1 < 2) already passed
    //        -> injected Seat 0 waiting on 1p MUST NOT receive kActionRon!
    //    (b) Hero (Seat 0, left_p of Seat 3) is answering Chi-only -> injected Seat 1 (Ron hand)
    //        and Seat 2 (Pon pair) MUST NOT receive Ron or Pon!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72931ULL, false);
        wb.reset();
        std::vector<mahcu::State> sts(2);
        wb.download_states(sts.data());

        // Lane 0: Seat 3 discards 1p(9) -> Hero=Seat 1 (dist=2) is answering Ron; Seat 0 (dist=1) passed.
        reset_clean(sts[0], 1, 3);
        sts[0].round.last_player = 3;
        sts[0].round.target = 9;
        for (int f : pinfu_dora2_1p) {
            sts[0].players.hand[1][f] += 1;
            sts[0].players.hand_with_red[1][f] += 1;
        }
        sts[0].players.can_win[1][9] = true;
        sts[0].players.legal_action_mask[1][mahcu::kActionRon] = 1U;
        sts[0].players.legal_action_mask[1][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(sts[0]);

        // Lane 1: Seat 3 discards 1p(9) -> Hero=Seat 0 (left_p) is answering Chi-only!
        reset_clean(sts[1], 0, 3);
        sts[1].round.last_player = 3;
        sts[1].round.target = 9;
        for (int f : {10, 11, 0, 2, 4, 6, 8, 14, 16, 18, 22, 27, 28}) {
            sts[1].players.hand[0][f] += 1;
            sts[1].players.hand_with_red[0][f] += 1;
        }
        sts[1].players.legal_action_mask[0][mahcu::kActionChiL] = 1U;
        sts[1].players.legal_action_mask[0][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(sts[1]);
        wb.upload_states_async(sts.data(), 2);

        // Inject Lane 0 (hero=1): rel 2 = Seat 0 (dist=1 < 2) gets Ron hand; rel 0 = Seat 2 (dist=3 > 2) gets Ron hand!
        // Inject Lane 1 (hero=0): rel 0 = Seat 1 gets Ron hand; rel 1 = Seat 2 gets Pon pair of 1p!
        std::vector<std::uint8_t> h_oh0(3U * 34U, 0U), h_oa0(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh0[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // Seat 2 (dist=3 > 2 -> valid!)
            h_oh0[2U * 34U + static_cast<std::size_t>(f)] += 1U;  // Seat 0 (dist=1 < 2 -> elapsed!)
        }
        h_oh0[1U * 34U + 30U] = 13U;

        std::vector<std::uint8_t> h_oh1(3U * 34U, 0U), h_oa1(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh1[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // Seat 1 Ron (elapsed!)
        }
        h_oh1[1U * 34U + 9U] = 2U;  // Seat 2 Pon pair of 1p (elapsed!)
        h_oh1[1U * 34U + 30U] = 11U;
        h_oh1[2U * 34U + 30U] = 13U;

        // Run lane 0 (hero=1) and lane 1 (hero=0) separately via 1-game batches.
        mahcu::CudaBatch wb_a(tbl.view, ecfg, 1, 72932ULL, false);
        mahcu::CudaBatch wb_b(tbl.view, ecfg, 1, 72933ULL, false);
        wb_a.upload_states_async(&sts[0], 1);
        wb_b.upload_states_async(&sts[1], 1);

        std::uint8_t *d_oh0 = nullptr, *d_oa0 = nullptr, *d_oh1 = nullptr, *d_oa1 = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh0, h_oh0.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa0, h_oa0.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oh1, h_oh1.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa1, h_oa1.size()), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_oh0, h_oh0.data(), h_oh0.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_oa0, h_oa0.data(), h_oa0.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_oh1, h_oh1.data(), h_oh1.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_oa1, h_oa1.data(), h_oa1.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );

        mahcu::BeliefWorldInjectViews iva{d_oh0, d_oa0, nullptr, nullptr, nullptr, 1, 1};
        wb_a.inject_belief_worlds_async(iva, nullptr);
        mahcu::State pa{};
        wb_a.download_states(&pa);
        EXPECT_EQ(pa.players.legal_action_mask[0][mahcu::kActionRon], 0U);  // dist 1 < 2 elapsed!
        EXPECT_EQ(pa.players.legal_action_mask[2][mahcu::kActionRon], 1U);  // dist 3 > 2 allowed!

        mahcu::BeliefWorldInjectViews ivb{d_oh1, d_oa1, nullptr, nullptr, nullptr, 0, 1};
        wb_b.inject_belief_worlds_async(ivb, nullptr);
        mahcu::State pb{};
        wb_b.download_states(&pb);
        EXPECT_EQ(
            pb.players.legal_action_mask[1][mahcu::kActionRon],
            0U
        );  // Ron elapsed behind Chi
        EXPECT_EQ(
            pb.players.legal_action_mask[2][mahcu::kActionPon],
            0U
        );  // Pon elapsed behind Chi

        (void)cudaFree(d_oh0);
        (void)cudaFree(d_oa0);
        (void)cudaFree(d_oh1);
        (void)cudaFree(d_oa1);
    }

    // 3. Bug 1B Ankan Chankan: Seat 3 declares closed kan (Ankan) of 1m(0); Hero (Seat 0, dist=1)
    //    has Kokushi Chankan Ron. Injected Seat 1 (dist=2) holds a NON-Kokushi Pinfu wait on 1m
    //    -> MUST NOT receive Ron (and MUST NOT be marked furiten!); injected Seat 2 (dist=3) holds
    //    true 13-wait Kokushi -> MUST receive kActionRon!
    {
        mahcu::EngineConfig ecfg_kok{};
        ecfg_kok.rules = mahcu::RuleConfig::majsoul_throne();
        mahcu::CudaBatch wb(tbl.view, ecfg_kok, 1, 72934ULL, false);
        wb.reset();
        mahcu::State s{};
        wb.download_states(&s);
        reset_clean(s, 0, 3);
        s.round.last_player = 3;
        s.round.target = 0;  // 1m Ankan target
        s.round.kan_declared = 1;
        s.players.melds[3][0] =
            mahcu::meld_make(mahcu::kTileTypesWithRed + 0, 0, 0);  // closed kan!
        s.players.meld_counts[3] = 1;
        s.players.n_kan[3] = 1;
        // Hero (Seat 0): 13-wait Kokushi Chankan Ron on 1m.
        for (int f : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
            s.players.hand[0][f] += 1;
            s.players.hand_with_red[0][f] += 1;
            s.players.can_win[0][f] = true;
        }
        s.players.legal_action_mask[0][mahcu::kActionRon] = 1U;
        s.players.legal_action_mask[0][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(s);
        wb.upload_states_async(&s, 1);

        std::vector<std::uint8_t> h_oh(3U * 34U, 0U), h_oa(3U * 3U, 0U);
        // Seat 1 (rel 0, dist=2): standard Pinfu wait on 1m/4m (2m 3m + 3 sequences + pair 4p)
        for (int f : {1, 2, 12, 12, 19, 20, 21, 23, 24, 25, 5, 6, 7}) {
            h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;
        }
        // Seat 2 (rel 1, dist=3): true 13-wait Kokushi waiting on 1m!
        for (int f : {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}) {
            h_oh[1U * 34U + static_cast<std::size_t>(f)] += 1U;
        }
        h_oh[2U * 34U + 30U] = 10U;

        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{d_oh, d_oa, nullptr, nullptr, nullptr, 0, 1};
        wb.inject_belief_worlds_async(iv, nullptr);
        mahcu::State post{};
        wb.download_states(&post);
        EXPECT_EQ(post.players.legal_action_mask[1][mahcu::kActionRon], 0U);
        EXPECT_FALSE(post.players.furiten_by_pass[1]);
        EXPECT_EQ(post.players.legal_action_mask[2][mahcu::kActionRon], 1U);

        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }

    // 4. Bug 1B Triple-Ron preservation: Seat 3 discards 1p(9), Seat 0 (dist=1) already clicked Ron
    //    (pending_winners[0] == 1), Hero (Seat 1, dist=2) is deciding Double-Ron, and injected
    //    Seat 2 (dist=3 > 2) also holds a Ron hand on 1p -> Seat 2 MUST retain kActionRon!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72935ULL, false);
        wb.reset();
        mahcu::State s{};
        wb.download_states(&s);
        reset_clean(s, 1, 3);
        s.round.last_player = 3;
        s.round.target = 9;
        s.pending_winners[0] = true;  // Seat 0 already clicked Ron (post_ron == true)!
        for (int f : pinfu_dora2_1p) {
            s.players.hand[1][f] += 1;
            s.players.hand_with_red[1][f] += 1;
        }
        s.players.can_win[1][9] = true;
        s.players.legal_action_mask[1][mahcu::kActionRon] = 1U;
        s.players.legal_action_mask[1][mahcu::kActionPass] = 1U;
        mahcu::sync_env_mask(s);
        wb.upload_states_async(&s, 1);

        std::vector<std::uint8_t> h_oh(3U * 34U, 0U), h_oa(3U * 3U, 0U);
        for (int f : pinfu_dora2_1p) {
            h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 0 = Seat 2 (dist=3 > 2)
        }
        h_oh[1U * 34U + 30U] = 13U;
        h_oh[2U * 34U + 30U] = 13U;
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{d_oh, d_oa, nullptr, nullptr, nullptr, 1, 1};
        wb.inject_belief_worlds_async(iv, nullptr);
        mahcu::State post{};
        wb.download_states(&post);
        EXPECT_TRUE(post.pending_winners[0]);
        EXPECT_EQ(post.players.legal_action_mask[2][mahcu::kActionRon], 1U);
        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }
}

TEST(V72SearchR34, ConfirmationBatchSmallWorldsAndLanesNoUbOrOob) {
    // Regression test for V72-2: confirmation batch must never trigger std::clamp(lo > hi) UB
    // or GPU buffer OOB when max_worlds < 4 or max_rollout_lanes < 8.
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    qcfg.enable_dist_q_rank4 = true;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq, fast;
    hydra3::v72::BNetV72Params bnet;
    actor.allocate_and_init(acfg, 72910ULL, false);
    privq.allocate_and_init(qcfg, 72911ULL, false);
    bnet.allocate_and_init(bcfg, 72912ULL);
    fast.allocate_and_init(acfg, 72913ULL, false);

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, 72914ULL, false);
    batch.reset();
    mahcu::State st{};
    batch.download_states(&st);

    struct SmallCase {
        int max_w;
        int max_lanes;
        int max_expected_kc;
    };

    const SmallCase cases[3] = {
        {2, 4, 2},
        {3, 6, 3},
        {1, 2, 0},
    };
    for (const auto& tc : cases) {
        hydra3::v72::V72SearchR34Engine eng;
        eng.init(acfg, qcfg, bcfg, acfg, tbl, tc.max_w, tc.max_lanes);

        hydra3::v72::V72SearchR34Config scfg{};
        scfg.rung = hydra3::v72::V72Rung::Rung4FastHalving;
        scfg.num_worlds = tc.max_w;
        scfg.screen_worlds = tc.max_w;
        scfg.confirm_worlds = 8;
        scfg.rollout_depth = 1;
        scfg.init_shortlist = 4;
        scfg.voi_skip_prob = 1.01F;  // force full Rung-4 execution
        scfg.use_sparta_guard = true;
        scfg.sparta_z = 0.0F;

        const auto r = eng.search_state(actor, &privq, &bnet, &fast, st, scfg);
        EXPECT_GT(r.base.num_actions, 0);
        EXPECT_GE(r.base.best_idx, 0);
        EXPECT_LT(r.base.best_idx, r.base.num_actions);
        EXPECT_GE(r.base.best_mahcu_action, 0);
        EXPECT_TRUE(std::isfinite(r.base.v_god));
        EXPECT_TRUE(std::isfinite(r.confirm_eb_lower));
        EXPECT_LE(r.confirm_worlds_run, tc.max_expected_kc)
            << "max_w=" << tc.max_w << " max_lanes=" << tc.max_lanes;
    }
}
