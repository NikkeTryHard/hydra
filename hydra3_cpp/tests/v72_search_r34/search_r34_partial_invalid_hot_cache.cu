
#include "search_r34_test_support.hpp"

TEST(V72SearchR34, Bug2BPartialInvalidRiichiWorldsCompacted) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    // Construct an exact 136-tile state where all 3 opponents have declared Riichi and the
    // unseen wall bag is empty (row_sums = {4, 1, 1, 0}) with 6 unseen tiles {27x3, 28x2, 0x1}.
    // Because all 3 opponents are in Riichi and wall == 0, no repair swaps exist:
    //   - opp1 (1 tile, mc=4) & opp2 (1 tile, mc=4) are always valid tenpai;
    //   - opp0 (4 tiles of 6) is valid tenpai on 6/15 = 40% of samples and invalid on 60%!
    // Over K=64 worlds, 0 < riichi_invalid_worlds < K holds deterministically, and Bug 2B
    // compaction MUST forward K_eff = K - riichi_invalid_worlds into dealin34 and override_diag.
    mahcu::State st{};
    mahcu::reset_state(st);
    st.current_player = 0;
    st.round.round = 0;
    st.round.dealer = 0;
    st.round.next_deck_ix = 13;
    st.round.last_deck_ix = 14;
    st.round.n_kan_doras = 0;
    for (int p = 0; p < 4; ++p) {
        st.round.score[p] = 250;
        st.round.init_wind[p] = static_cast<mahcu::i8>(p);
        st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
        st.players.riichi[p] = (p != 0);
        st.players.is_hand_concealed[p] = (p == 0);
        st.players.meld_counts[p] = 0;
        st.players.discard_counts[p] = 0;
    }
    for (int d = 0; d < mahcu::kMaxDoraIndicators; ++d) {
        st.round.dora_indicators[d] = -1;
        st.round.ura_dora_indicators[d] = -1;
    }

    int rem[37]{};
    for (int f = 0; f < 37; ++f) {
        rem[f] = (f >= 34) ? 1 : ((f == 4 || f == 13 || f == 22) ? 3 : 4);
    }
    auto add_pon = [&](int p, int face) {
        const int slot = static_cast<int>(st.players.meld_counts[p]);
        st.players.melds[p][slot] = mahcu::meld_make(mahcu::kActionPon, face, 1);
        st.players.meld_counts[p] = static_cast<mahcu::i8>(slot + 1);
        rem[face] -= 3;
    };
    // 3 Pons on seat 1 (hsz=4), 4 Pons on seat 2 (hsz=1), 4 Pons on seat 3 (hsz=1) -> 33 tiles.
    for (int f : {1, 2, 3}) {
        add_pon(1, f);
    }
    for (int f : {5, 6, 7, 10}) {
        add_pon(2, f);
    }
    for (int f : {11, 12, 14, 15}) {
        add_pon(3, f);
    }
    // Reserve the 6 unseen tiles: 27x3, 28x2, 0x1.
    rem[27] -= 3;
    rem[28] -= 2;
    rem[0] -= 1;

    // Place 14 tiles into Hero's hand, 1 dora indicator, and 82 tiles into the 4 rivers.
    std::vector<int> vis_pool;
    vis_pool.reserve(97U);
    for (int f = 0; f < 37; ++f) {
        for (int c = 0; c < rem[f]; ++c) {
            vis_pool.push_back(f);
        }
    }
    ASSERT_EQ(vis_pool.size(), 97U);
    for (std::size_t i = 0U; i < 14U; ++i) {
        const int t = vis_pool[i];
        st.players.hand_with_red[0][t] += 1;
        st.players.hand[0][mahcu::to_tile_type(t)] += 1;
        st.players.legal_action_mask[0][t] = 1U;
    }
    st.round.dora_indicators[0] = static_cast<mahcu::i8>(vis_pool[14]);
    st.round.deck[mahcu::kFirstDoraIndicatorIndex] = static_cast<mahcu::i8>(vis_pool[14]);
    std::size_t rpos = 15U;
    const int river_lens[4] = {21, 21, 20, 20};
    for (int p = 0; p < 4; ++p) {
        st.players.discard_counts[p] = static_cast<mahcu::i8>(river_lens[p]);
        for (int i = 0; i < river_lens[p]; ++i) {
            st.players.river[p][i] = mahcu::river_pack_discard(vis_pool[rpos++], false, false);
        }
    }
    ASSERT_EQ(rpos, vis_pool.size());
    // Valid hidden placeholder hands matching the 6 unseen tiles (never read by public search).
    for (int t : {27, 27, 27, 28}) {
        st.players.hand[1][t] += 1;
        st.players.hand_with_red[1][t] += 1;
    }
    st.players.hand[2][28] = 1;
    st.players.hand_with_red[2][28] = 1;
    st.players.hand[3][0] = 1;
    st.players.hand_with_red[3][0] = 1;
    mahcu::sync_env_mask(st);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq, fast;
    hydra3::v72::BNetV72Params bnet;
    actor.allocate_and_init(acfg, 72860ULL, false);
    privq.allocate_and_init(qcfg, 72861ULL, false);
    bnet.allocate_and_init(bcfg, 72862ULL);
    fast.allocate_and_init(acfg, 72863ULL, false);

    constexpr int K = 64;
    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, K, 128);

    hydra3::v72::V72SearchR34Config cfg{};
    cfg.rung = hydra3::v72::V72Rung::Rung4FastHalving;
    cfg.num_worlds = K;
    cfg.init_shortlist = 4;
    cfg.rollout_depth = 2;
    cfg.voi_skip_prob = 1.01F;
    cfg.use_control_variate = true;
    cfg.rng_seed = 72864ULL;

    const auto r = eng.search_state(actor, &privq, &bnet, &fast, st, cfg);
    EXPECT_GT(r.base.riichi_invalid_worlds, 0);
    EXPECT_LT(r.base.riichi_invalid_worlds, K);
    const int k_eff = K - r.base.riichi_invalid_worlds;
    EXPECT_EQ(r.dealin34.world_count, static_cast<std::uint32_t>(k_eff));
    EXPECT_EQ(r.override_diag.worlds_valid, k_eff);
    EXPECT_EQ(r.override_diag.worlds_total, K);
    EXPECT_TRUE(std::isfinite(r.base.v_god));
    std::printf(
        "[Bug 2B Compaction] K=%d invalid=%d K_eff=%d dealin.world_count=%u diag.worlds_valid=%d\n",
        K,
        r.base.riichi_invalid_worlds,
        k_eff,
        r.dealin34.world_count,
        r.override_diag.worlds_valid
    );
}

TEST(V72SearchR34, Bug1AHotSteppedWinCacheAndBug1BInjectedOpponentRon) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;

    // 1. Bug 1A: Hot-stepped discard -> Hero Riichi Tsumo (leaves non-0xFFFF lookahead tiles in
    //    kHiMasksAndYaku + yaku_stale=1). After inject_belief_worlds_async rebuilds Hero's win
    //    cache from the sampled wall bag's ura-dora, download_states() MUST retain the rebuilt
    //    Hero fan/fu cache (7 han, 20 fu) without stale-lookahead overwrite!
    {
        mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72870ULL, false);
        wb.reset();
        mahcu::State st{};
        wb.download_states(&st);
        st.round.round = 0;
        st.round.dealer = 0;
        st.round.honba = 0;
        st.round.kyotaku = 1;
        st.round.next_deck_ix = 50;
        st.round.last_deck_ix = 14;
        st.round.n_kan_doras = 0;
        st.round.dora_indicators[0] = 33;  // Chun -> Haku(31) dora (0 in hero hand)
        st.round.ura_dora_indicators[0] = 32;  // root hidden ura = 0 in hero hand
        st.round.deck[mahcu::kFirstDoraIndicatorIndex] = 33;
        st.round.deck[mahcu::kFirstDoraIndicatorIndex - 1] = 32;
        st.round.deck[50] = 25;  // Seat 0 (Hero) will draw 8s (25) right after Seat 3 discards 9s!
        st.round.target = -1;
        st.round.last_draw = 26;
        st.round.kan_declared = 0;
        st.round.can_after_kan = 0;
        st.round.is_haitei = 0;
        st.current_player = 3;
        for (int p = 0; p < 4; ++p) {
            st.round.score[p] = 250;
            st.round.init_wind[p] = static_cast<mahcu::i8>(p);
            st.round.seat_wind[p] = static_cast<mahcu::i8>(p);
            st.players.riichi[p] = (p == 0);
            st.players.double_riichi[p] = false;
            st.players.ippatsu[p] = false;
            st.players.meld_counts[p] = 0;
            st.players.n_kan[p] = 0;
            st.players.discard_counts[p] = 1;
            st.players.is_hand_concealed[p] = true;
            st.players.furiten_by_discard[p] = false;
            st.players.furiten_by_pass[p] = false;
            for (int f = 0; f < mahcu::kTileTypes; ++f) {
                st.players.hand[p][f] = 0;
                st.players.can_win[p][f] = false;
            }
            for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                st.players.hand_with_red[p][f] = 0;
            }
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                st.players.legal_action_mask[p][a] = 0U;
            }
        }
        // Hero 13-tile Riichi hand waiting on 8s(25): 1m1m 2m3m4m 2p3p4p 2s3s4s 6s7s
        for (int f : {0, 0, 1, 2, 3, 10, 11, 12, 19, 20, 21, 23, 24}) {
            st.players.hand[0][f] += 1;
            st.players.hand_with_red[0][f] += 1;
        }
        st.players.can_win[0][25] = true;
        // Seat 3 holds 9s(26) + 13 non-conflicting tiles and discards 9s(26).
        for (int f : {26, 4, 6, 8, 9, 13, 15, 17, 18, 22, 27, 28, 29, 30}) {
            st.players.hand[3][f] += 1;
            st.players.hand_with_red[3][f] += 1;
        }
        for (int f : {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 27, 28}) {
            st.players.hand[1][f] += 1;
            st.players.hand_with_red[1][f] += 1;
            st.players.hand[2][f] += 1;
            st.players.hand_with_red[2][f] += 1;
        }
        st.players.legal_action_mask[3][26] = 1U;
        mahcu::sync_env_mask(st);
        wb.upload_states_async(&st, 1);

        // Hot-step Seat 3 discarding 9s(26) -> Hero draws 8s(25) with legal Tsumo!
        const mahcu::i32 disc9s = 26;
        wb.step(&disc9s);

        // Inject world with wall bag of 9m(8) -> sampled ura is 9m -> 1m x2 (+2 ura => 7 han 20 fu!)
        std::vector<std::uint8_t> h_oh(3U * 34U, 0U);
        std::vector<std::uint8_t> h_oa(3U * 3U, 0U);
        std::vector<std::uint8_t> h_wb(34U, 0U);
        std::vector<std::uint8_t> h_wa(3U, 0U);
        for (int r = 0; r < 3; ++r) {
            h_oh[static_cast<std::size_t>(r) * 34U + 30U] = 13U;
        }
        h_wb[8] = 50U;
        const std::uint64_t h_seed = 0x123456789ABCDEFULL;
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr, *d_wb = nullptr, *d_wa = nullptr;
        std::uint64_t* d_seed = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_wb, h_wb.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_wa, h_wa.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_seed, sizeof(h_seed)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_wb, h_wb.data(), h_wb.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_wa, h_wa.data(), h_wa.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_seed, &h_seed, sizeof(h_seed), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{};
        iv.opp_hands_3x34 = d_oh;
        iv.opp_aka_3x3 = d_oa;
        iv.wall_bag_34 = d_wb;
        iv.wall_aka_3 = d_wa;
        iv.world_seeds = d_seed;
        iv.hero_seat = 0;
        iv.num_worlds = 1;
        wb.inject_belief_worlds_async(iv, nullptr);

        mahcu::State post_inj{};
        wb.download_states(&post_inj);
        EXPECT_EQ(post_inj.current_player, 0);
        EXPECT_EQ(post_inj.legal_action_mask[mahcu::kActionTsumo], 1U);
        EXPECT_TRUE(post_inj.players.has_yaku[0][0]);
        EXPECT_EQ(post_inj.players.fan[0][0], 7);
        EXPECT_EQ(post_inj.players.fu[0][0], 20);

        const mahcu::i32 act_tsumo = mahcu::kActionTsumo;
        wb.step(&act_tsumo);
        mahcu::State post_win{};
        wb.download_states(&post_win);
        EXPECT_EQ(post_win.round.score[0], 440);

        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
        (void)cudaFree(d_wb);
        (void)cudaFree(d_wa);
        (void)cudaFree(d_seed);
    }

    // 2. Bug 1B: Hero claim turn (`tgt = 1p = 9` discarded by Seat 3) with injected Opponent
    //    (Seat 1) holding a legal Ron hand on `1p`:
    //      - Lane 0 (Hero chooses Ron)  -> Double Ron! Both Hero & Seat 1 win 3,900 from Seat 3!
    //      - Lane 1 (Hero chooses Pass) -> Seat 1 Rons 3,900 from Seat 3!
    {
        mahcu::CudaBatch wb2(tbl.view, ecfg, 2, 72871ULL, false);
        wb2.reset();
        std::vector<mahcu::State> sts(2);
        wb2.download_states(sts.data());
        const std::vector<int> pinfu_dora2_1p = {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11};
        for (int k = 0; k < 2; ++k) {
            auto& s = sts[static_cast<std::size_t>(k)];
            s.round.round = 0;
            s.round.dealer = 3;
            s.round.honba = 0;
            s.round.kyotaku = 0;
            s.round.next_deck_ix = 50;
            s.round.last_deck_ix = 14;
            s.round.n_kan_doras = 0;
            s.round.dora_indicators[0] = 2;  // 3m indicator -> 4m(3) is dora!
            s.round.ura_dora_indicators[0] = 32;
            s.round.deck[mahcu::kFirstDoraIndicatorIndex] = 2;
            s.round.target = -1;
            s.round.last_draw = 9;
            s.round.kan_declared = 0;
            s.round.can_after_kan = 0;
            s.round.is_haitei = 0;
            s.current_player = 3;
            for (int p = 0; p < 4; ++p) {
                s.round.score[p] = 250;
                s.round.init_wind[p] = static_cast<mahcu::i8>(p);
                s.round.seat_wind[p] = static_cast<mahcu::i8>((p - 3 + 4) & 3);
                s.players.riichi[p] = false;
                s.players.double_riichi[p] = false;
                s.players.ippatsu[p] = false;
                s.players.meld_counts[p] = 0;
                s.players.n_kan[p] = 0;
                s.players.discard_counts[p] = 1;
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
            // Hero (seat 0): Pinfu + 2 dora waiting on 1p(9) / 4p(12) -> 3,900 pts!
            for (int f : pinfu_dora2_1p) {
                s.players.hand[0][f] += 1;
                s.players.hand_with_red[0][f] += 1;
            }
            s.players.can_win[0][9] = true;
            s.players.can_win[0][12] = true;
            // Pre-injection opponents (seats 1 & 2) are NOT tenpai.
            for (int f : {0, 2, 4, 6, 8, 13, 15, 17, 18, 22, 27, 29, 31}) {
                s.players.hand[1][f] += 1;
                s.players.hand_with_red[1][f] += 1;
                s.players.hand[2][f] += 1;
                s.players.hand_with_red[2][f] += 1;
            }
            // Seat 3 holds 1p(9) + 13 non-winning tiles and discards 1p(9).
            for (int f : {9, 0, 2, 4, 6, 8, 14, 16, 18, 22, 27, 28, 30, 32}) {
                s.players.hand[3][f] += 1;
                s.players.hand_with_red[3][f] += 1;
            }
            s.players.legal_action_mask[3][9] = 1U;
            mahcu::sync_env_mask(s);
        }
        wb2.upload_states_async(sts.data(), 2);

        // Seat 3 discards 1p(9) -> Hero (Seat 0) is offered {Ron, Pass}; Seat 1 has NO Ron yet!
        const mahcu::i32 disc1p[2] = {9, 9};
        wb2.step(disc1p);

        // Inject Seat 1 (rel=1 from Hero=0) with Pinfu + 2 dora waiting on 1p(9)!
        std::vector<std::uint8_t> h_oh(2U * 3U * 34U, 0U);
        std::vector<std::uint8_t> h_oa(2U * 3U * 3U, 0U);
        for (int k = 0; k < 2; ++k) {
            for (int f : pinfu_dora2_1p) {
                h_oh[(static_cast<std::size_t>(k) * 3U + 0U) * 34U + static_cast<std::size_t>(f)] +=
                    1U;
            }
            h_oh[(static_cast<std::size_t>(k) * 3U + 1U) * 34U + 30U] = 13U;
            h_oh[(static_cast<std::size_t>(k) * 3U + 2U) * 34U + 30U] = 13U;
        }
        std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
        ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

        mahcu::BeliefWorldInjectViews iv{};
        iv.opp_hands_3x34 = d_oh;
        iv.opp_aka_3x3 = d_oa;
        iv.hero_seat = 0;
        iv.num_worlds = 2;
        wb2.inject_belief_worlds_async(iv, nullptr);

        std::vector<mahcu::State> after_inj(2);
        wb2.download_states(after_inj.data());
        for (int k = 0; k < 2; ++k) {
            EXPECT_EQ(after_inj[static_cast<std::size_t>(k)].current_player, 0);
            EXPECT_EQ(
                after_inj[static_cast<std::size_t>(k)]
                    .players.legal_action_mask[1][mahcu::kActionRon],
                1U
            );
            EXPECT_TRUE(after_inj[static_cast<std::size_t>(k)].players.has_yaku[1][0]);
            EXPECT_EQ(after_inj[static_cast<std::size_t>(k)].players.fan[1][0], 3);
            EXPECT_EQ(after_inj[static_cast<std::size_t>(k)].players.fu[1][0], 30);
        }

        // Step 1: Lane 0 Hero clicks Ron, Lane 1 Hero clicks Pass -> BOTH advance to Seat 1 Ron!
        const mahcu::i32 step1[2] = {mahcu::kActionRon, mahcu::kActionPass};
        wb2.step(step1);
        std::vector<mahcu::State> after_s1(2);
        wb2.download_states(after_s1.data());
        EXPECT_EQ(after_s1[0].current_player, 1);
        EXPECT_TRUE(after_s1[0].pending_winners[0]);
        EXPECT_EQ(after_s1[0].legal_action_mask[mahcu::kActionRon], 1U);
        EXPECT_EQ(after_s1[1].current_player, 1);
        EXPECT_FALSE(after_s1[1].pending_winners[0]);
        EXPECT_EQ(after_s1[1].legal_action_mask[mahcu::kActionRon], 1U);

        // Step 2: Seat 1 clicks Ron in both lanes -> Lane 0 Double Ron, Lane 1 Seat 1 Solo Ron!
        const mahcu::i32 step2[2] = {mahcu::kActionRon, mahcu::kActionRon};
        wb2.step(step2);
        std::vector<mahcu::State> after_s2(2);
        wb2.download_states(after_s2.data());
        // Lane 0 (Double Ron): Hero +3,900, Seat 1 +3,900, Seat 3 -7,800
        EXPECT_EQ(after_s2[0].round.score[0], 289);
        EXPECT_EQ(after_s2[0].round.score[1], 289);
        EXPECT_EQ(after_s2[0].round.score[2], 250);
        EXPECT_EQ(after_s2[0].round.score[3], 172);
        // Lane 1 (Hero Pass -> Opponent Ron): Hero 0, Seat 1 +3,900, Seat 3 -3,900
        EXPECT_EQ(after_s2[1].round.score[0], 250);
        EXPECT_EQ(after_s2[1].round.score[1], 289);
        EXPECT_EQ(after_s2[1].round.score[2], 250);
        EXPECT_EQ(after_s2[1].round.score[3], 211);

        (void)cudaFree(d_oh);
        (void)cudaFree(d_oa);
    }
}
