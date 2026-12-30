
#include "search_r34_test_support.hpp"

TEST(V72SearchR34, OorasuPerWorldExactUtilityDoubleRonConditionalHaiteiStratSeAndVoiSkip) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    qcfg.enable_dist_q_rank4 = true;
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, 32, 64);

    // 1. Frontier Round-1.5 EXACT South-4 Jensen's Inequality Counterexample:
    //    Scores: Leader(seat 0)=37,000, Hydra(seat 1)=30,000, Third(seat 2)=23,000, Fourth(seat 3)=10,000.
    //    World 0: seat 0 Rons 1p (face 9) for 3,900 -> Hydra=26,100 (2nd = +50 PL120).
    //    World 1: seat 0 Rons 1p (face 9) for 8,000 -> Hydra=22,000 (3rd = -10 PL120).
    //    Average payment is 5,950 (naive point-averaging yields 24,050 -> 2nd = +50 PL120!),
    //    whereas exact per-world utility averaging MUST yield (+50 + (-10)) / 2 = +20.0 PL120!
    {
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72801ULL, false);
        wb.reset();
        std::vector<mahcu::State> sts(2);
        wb.download_states(sts.data());
        for (int k = 0; k < 2; ++k) {
            auto& s = sts[static_cast<std::size_t>(k)];
            s.round.round = 7;  // South-4 Oorasu
            s.round.dealer = 3;
            s.round.honba = 0;
            s.round.kyotaku = 0;
            s.round.score[0] = 370;  // 37,000
            s.round.score[1] = 300;  // 30,000 (Hydra)
            s.round.score[2] = 230;  // 23,000
            s.round.score[3] = 100;  // 10,000
            for (int p = 0; p < 4; ++p) {
                s.round.init_wind[p] = static_cast<mahcu::i8>(p);
                s.round.seat_wind[p] = static_cast<mahcu::i8>((p - s.round.dealer + 4) & 3);
                s.players.riichi[p] = false;
                s.players.double_riichi[p] = false;
                s.players.ippatsu[p] = false;
                s.players.meld_counts[p] = 0;
                s.players.discard_counts[p] = 0;
                s.players.furiten_by_discard[p] = false;
                s.players.furiten_by_pass[p] = false;
                s.players.is_hand_concealed[p] = true;
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    s.players.hand[p][f] = 0;
                    s.players.can_win[p][f] = false;
                }
                for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                    s.players.hand_with_red[p][f] = 0;
                }
            }
            s.current_player = 1;
            s.round.dora_indicators[0] = 2;  // 3m indicator -> 4m (face 3) is dora!
            s.round.n_kan_doras = 0;
            for (int d = 1; d < mahcu::kMaxDoraIndicators; ++d) {
                s.round.dora_indicators[d] = -1;
            }
        }
        auto set_hand34 = [](mahcu::State& s, int p, const std::vector<int>& tiles) {
            for (int f : tiles) {
                s.players.hand[p][f] += 1;
                s.players.hand_with_red[p][f] += 1;
            }
        };
        // World 0: seat 0 holds Pinfu + 2 dora (4m x2), waiting on 1p/4p -> exact 3,900 on 1p!
        set_hand34(sts[0], 0, {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11});
        sts[0].players.can_win[0][9] = true;
        sts[0].players.can_win[0][12] = true;
        // World 1: seat 0 holds Pinfu + 4 dora (4m x4), waiting on 1p/4p -> exact 8,000 on 1p!
        set_hand34(sts[1], 0, {3, 3, 1, 2, 3, 2, 3, 4, 23, 24, 25, 10, 11});
        sts[1].players.can_win[0][9] = true;
        sts[1].players.can_win[0][12] = true;
        // Give seats 1, 2, 3 valid non-tenpai dummy hands so can_win_mask is 0 for them.
        for (int k = 0; k < 2; ++k) {
            set_hand34(
                sts[static_cast<std::size_t>(k)],
                1,
                {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 26, 27, 28}
            );
            set_hand34(
                sts[static_cast<std::size_t>(k)],
                2,
                {0, 3, 6, 8, 12, 14, 16, 18, 21, 24, 27, 29, 31}
            );
            set_hand34(
                sts[static_cast<std::size_t>(k)],
                3,
                {0, 4, 7, 11, 13, 16, 19, 22, 26, 28, 30, 32, 33}
            );
        }
        wb.upload_states_async(sts.data(), 2);
        // Refresh fast device wait masks via inject_belief_worlds OR direct table recompute:
        // upload_states initializes fast batch with exact can_win_mask for all 4 seats!
        mahcu::DealInTable34* d_di = nullptr;
        ASSERT_EQ(cudaMalloc(&d_di, sizeof(mahcu::DealInTable34)), cudaSuccess);
        const auto pv =
            hydra3::v72::v72_payoff_vec(hydra3::v72::V72UtilityMode::ArenaPlackettLuce, 8.5F);
        mahcu::OorasuDealInSpec oo_spec{};
        oo_spec.enabled = true;
        for (int r = 0; r < 4; ++r) {
            oo_spec.payoff[r] = pv.u[r];
        }
        wb.compute_analytical_dealin_table_async(1, 2, d_di, nullptr, &oo_spec);
        mahcu::DealInTable34 h_di{};
        ASSERT_EQ(cudaMemcpy(&h_di, d_di, sizeof(h_di), cudaMemcpyDeviceToHost), cudaSuccess);
        (void)cudaFree(d_di);

        EXPECT_EQ(h_di.oorasu_per_world_valid, 1U);
        EXPECT_NEAR(h_di.deal_in_prob[9], 1.0F, 1e-5F);
        EXPECT_NEAR(h_di.expected_ron_pts[9], 5950.0F, 1.0F);
        EXPECT_EQ(h_di.oorasu_ron_term_worlds[9], 2U);
        EXPECT_EQ(h_di.oorasu_ron_cont_worlds[9], 0U);

        hydra3::v72::V72OorasuState oo{};
        oo.scores[0] = 37000;
        oo.scores[1] = 30000;
        oo.scores[2] = 23000;
        oo.scores[3] = 10000;
        oo.hero_seat = 1U;
        oo.dealer = 3U;
        oo.round_num = 7U;
        oo.live_wall = 10U;
        hydra3::v72::V72SearchR34Config cfg{};
        cfg.rung = hydra3::v72::V72Rung::Rung3DealInOorasu;
        cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
        cfg.oorasu_tau = 0.0F;
        std::int8_t desc[16]{};
        fill_desc(desc, 9, mahcu::token_wire_detail::kKindDiscard, 9);
        const float qb[1] = {0.0F};
        const float pr[1] = {0.0F};
        const auto res = eng.eval_rung3_oorasu_direct(oo, h_di, qb, pr, desc, 1, cfg);
        // ArenaPlackettLuce payoff vec is {1.0, 0.6, 0.0, -1.2} = 1.2 * s_raw + 0.1, so
        // exact PL120 = (u_arena - 0.1) * 100.0: 2nd=+50, 3rd=-10 -> 50/50 avg = +20.00 PL120
        // (whereas buggy avg-points 5,950 stays 2nd -> +50.00 PL120, a 30 PL120 Jensen error!).
        const float exact_u = 0.5F * (pv.u[1] + pv.u[2]);
        const float pl120 = (res.q_r3[0] - 0.1F) * 100.0F;
        EXPECT_NEAR(res.q_r3[0], exact_u, 1.0e-5F);
        EXPECT_NEAR(pl120, 20.0F, 1.0e-2F);
        std::printf(
            "[Oorasu Jensen Fix] E[pts]=%.0f exact per-world u=%.3f PL120=%+.2f (expected +20.00, "
            "old buggy +50.00)\n",
            h_di.expected_ron_pts[9],
            res.q_r3[0],
            pl120
        );
    }

    // 2. Simultaneous Double-Ron Exact Score Transfer + Conditional Haitei Test:
    //    World 0: BOTH seat 0 (30k) AND seat 2 (22k) wait on 1p for 3,900 -> double-Ron (-7,800)
    //             drops Hydra (seat 1, 30k) to 22,200 < seat 2 (25,900) => 3rd (-10 PL120),
    //             whereas single-Ron would leave Hydra at 26,100 => 2nd (+50 PL120)!
    //    World 1: All 3 opponents NOTEN (mask=0) -> conditioned on NO Ron on 1p at Haitei,
    //             cond_no_ron_tenpai_mask_worlds[9] MUST have 100% weight on mask=0 (0 on mask=5)!
    {
        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72802ULL, false);
        wb.reset();
        std::vector<mahcu::State> sts(2);
        wb.download_states(sts.data());
        for (int k = 0; k < 2; ++k) {
            auto& s = sts[static_cast<std::size_t>(k)];
            s.round.round = 7;
            s.round.dealer = 3;
            s.round.honba = 0;
            s.round.kyotaku = 0;
            s.round.score[0] = 300;
            s.round.score[1] = 300;
            s.round.score[2] = 220;
            s.round.score[3] = 180;
            for (int p = 0; p < 4; ++p) {
                s.round.init_wind[p] = static_cast<mahcu::i8>(p);
                s.round.seat_wind[p] = static_cast<mahcu::i8>((p - s.round.dealer + 4) & 3);
                s.players.riichi[p] = false;
                s.players.double_riichi[p] = false;
                s.players.ippatsu[p] = false;
                s.players.meld_counts[p] = 0;
                s.players.discard_counts[p] = 0;
                s.players.furiten_by_discard[p] = false;
                s.players.furiten_by_pass[p] = false;
                s.players.is_hand_concealed[p] = true;
                for (int f = 0; f < mahcu::kTileTypes; ++f) {
                    s.players.hand[p][f] = 0;
                    s.players.can_win[p][f] = false;
                }
                for (int f = 0; f < mahcu::kTileTypesWithRed; ++f) {
                    s.players.hand_with_red[p][f] = 0;
                }
            }
            s.current_player = 1;
            s.round.dora_indicators[0] = 2;  // 4m is dora
            s.round.n_kan_doras = 0;
            for (int d = 1; d < mahcu::kMaxDoraIndicators; ++d) {
                s.round.dora_indicators[d] = -1;
            }
        }
        auto set_hand34 = [](mahcu::State& s, int p, const std::vector<int>& tiles) {
            for (int f : tiles) {
                s.players.hand[p][f] += 1;
                s.players.hand_with_red[p][f] += 1;
            }
        };
        // World 0: BOTH seat 0 and seat 2 hold Pinfu + 2 dora (4m x2) waiting on 1p -> 3,900 each!
        set_hand34(sts[0], 0, {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11});
        sts[0].players.can_win[0][9] = true;
        sts[0].players.can_win[0][12] = true;
        set_hand34(sts[0], 2, {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11});
        sts[0].players.can_win[2][9] = true;
        sts[0].players.can_win[2][12] = true;
        set_hand34(sts[0], 1, {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 26, 27, 28});
        set_hand34(sts[0], 3, {0, 4, 7, 11, 13, 16, 19, 22, 26, 28, 30, 32, 33});
        // World 1: ALL 3 opponents NOTEN!
        set_hand34(sts[1], 0, {0, 3, 6, 8, 12, 14, 16, 18, 21, 24, 27, 29, 31});
        set_hand34(sts[1], 1, {0, 2, 4, 6, 8, 9, 12, 15, 17, 18, 21, 26, 27, 28});
        set_hand34(sts[1], 2, {0, 3, 6, 8, 12, 14, 16, 18, 21, 24, 27, 29, 31});
        set_hand34(sts[1], 3, {0, 4, 7, 11, 13, 16, 19, 22, 26, 28, 30, 32, 33});
        wb.upload_states_async(sts.data(), 2);

        mahcu::DealInTable34* d_di = nullptr;
        ASSERT_EQ(cudaMalloc(&d_di, sizeof(mahcu::DealInTable34)), cudaSuccess);
        const auto pl_raw = hydra3::v72::v72_plackett_luce_raw_scores();
        mahcu::OorasuDealInSpec oo_spec{};
        oo_spec.enabled = true;
        for (int r = 0; r < 4; ++r) {
            oo_spec.payoff[r] = pl_raw.u[r];
        }
        wb.compute_analytical_dealin_table_async(1, 2, d_di, nullptr, &oo_spec);
        mahcu::DealInTable34 h_di{};
        ASSERT_EQ(cudaMemcpy(&h_di, d_di, sizeof(h_di), cudaMemcpyDeviceToHost), cudaSuccess);
        (void)cudaFree(d_di);

        // World 0 double-Ron: seat 0 (rel=2, bit 2) & seat 2 (rel=0, bit 0) => mask = 5!
        EXPECT_EQ(h_di.joint_tenpai_mask_worlds[5], 1U);
        EXPECT_EQ(h_di.joint_tenpai_mask_worlds[0], 1U);
        EXPECT_EQ(h_di.cond_no_ron_tenpai_mask_worlds[9][5], 0U);
        EXPECT_EQ(h_di.cond_no_ron_tenpai_mask_worlds[9][0], 1U);
        EXPECT_EQ(h_di.oorasu_ron_term_worlds[9], 1U);
        // Raw PL120 = s_raw * 120 = {+90, +50, -10, -130}: double-Ron drops Hydra to 3rd (-10)!
        EXPECT_NEAR(h_di.oorasu_ron_term_util_sum[9] * 120.0F, -10.0F, 1.0e-2F);
    }

    // 3. Stratified Paired SE Exact Limits (c=0 -> Neyman SE; mh==nh -> positive superpop SE!)
    {
        const double c_zero[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const double g_vals[8] = {1.0, 2.0, 3.0, 4.0, 0.1, 0.2, 0.3, 0.4};
        const int strat[8] = {1, 1, 1, 1, 0, 0, 0, 0};
        const int s_sub[4] = {0, 2, 4, 6};
        const double g_sub[4] = {1.0, 3.0, 0.1, 0.3};
        // Stratum 1: nh=4, mh=2, g={1,3} -> s2=2.0; Stratum 0: nh=4, mh=2, g={0.1,0.3} -> s2=0.02
        // Exact Neyman SE = sqrt(0.25*(2.0/2) + 0.25*(0.02/2)) = sqrt(0.2525)
        const double se_ney =
            hydra3::v72::v72_stratified_paired_se(c_zero, 8, strat, 2, s_sub, g_sub, 4);
        EXPECT_NEAR(se_ney, std::sqrt(0.2525), 1.0e-12);

        // Full rollout (mh == nh): SE MUST stay strictly positive (superpopulation SE, never 0!)
        const int s_all[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        const double se_full =
            hydra3::v72::v72_stratified_paired_se(g_vals, 8, strat, 2, s_all, g_vals, 8);
        EXPECT_GT(se_full, 0.10);

        // Strongly correlated control variate strictly shrinks subsampling SE vs c=0!
        const double se_cv =
            hydra3::v72::v72_stratified_paired_se(g_vals, 8, strat, 2, s_sub, g_sub, 4);
        EXPECT_LT(se_cv, se_ney);
    }

    // 4. High-Confidence VoI Shortcut MUST return exact 0-ply Actor decision (zero unconfirmed 1-ply override)
    {
        hydra3::v72::V72ModelParams actor, privq, fast;
        hydra3::v72::BNetV72Params bnet;
        actor.allocate_and_init(acfg, 72810ULL, false);
        privq.allocate_and_init(qcfg, 72811ULL, false);
        bnet.allocate_and_init(bcfg, 72812ULL);
        fast.allocate_and_init(acfg, 72813ULL, false);

        mahcu::EngineConfig ecfg{};
        ecfg.fused_riichi = true;
        mahcu::CudaBatch batch(tbl.view, ecfg, 1, 72814ULL, false);
        batch.reset();
        mahcu::State st{};
        batch.download_states(&st);

        hydra3::v72::V72SearchR34Config c0{};
        c0.rung = hydra3::v72::V72Rung::Rung0;
        const auto r0 = eng.search_state(actor, &privq, &bnet, &fast, st, c0);

        hydra3::v72::V72SearchR34Config c4_skip{};
        c4_skip.rung = hydra3::v72::V72Rung::Rung4FastHalving;
        c4_skip.num_worlds = 16;
        c4_skip.voi_skip_prob = 0.0F;  // force high-confidence VoI skip on non-Oorasu move!
        const auto r4s = eng.search_state(actor, &privq, &bnet, &fast, st, c4_skip);

        EXPECT_TRUE(r4s.voi_skipped);
        EXPECT_EQ(r4s.base.best_idx, r0.base.best_idx);
        EXPECT_EQ(r4s.base.best_mahcu_action, r0.base.best_mahcu_action);
        for (int i = 0; i < r0.base.num_actions; ++i) {
            EXPECT_NEAR(r4s.base.sigma_star[i], r0.base.sigma_star[i], 1.0e-6F);
        }
    }
}

TEST(V72SearchR34, P03InjectRebuildsHeroWinCacheZeroUraLeak) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    // Construct two identical public Hero-Riichi Tsumo states whose ONLY difference is the
    // hidden root ura-dora indicator & stale root fan/fu cache (0 ura vs 4 ura!).
    // After injecting identical sampled wall bags & world seeds, both worlds MUST produce
    // bit-identical Hero fan/fu caches AND bit-identical post-Tsumo settlement scores!
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch wb(tbl.view, ecfg, 2, 72850ULL, false);
    wb.reset();
    std::vector<mahcu::State> sts(2);
    wb.download_states(sts.data());

    // Hero = seat 0 (dealer), 14-tile Riichi Tsumo hand:
    //   1m 1m 2m 3m 4m 2p 3p 4p 2s 3s 4s 6s 7s 8s (last_draw = 8s = face 25)
    //   Omote dora indicator = 9z-style: 33 (Chun -> Haku dora, 0 omote dora in hand).
    const std::vector<int> hero_hand = {0, 0, 1, 2, 3, 10, 11, 12, 19, 20, 21, 23, 24, 25};
    for (int k = 0; k < 2; ++k) {
        auto& s = sts[static_cast<std::size_t>(k)];
        s.round.round = 0;
        s.round.dealer = 0;
        s.round.honba = 0;
        s.round.kyotaku = 1;
        s.round.next_deck_ix = 50;
        s.round.last_deck_ix = 14;
        s.round.n_kan_doras = 0;
        s.round.dora_indicators[0] = 33;  // Chun -> dora is 31 (Haku), 0 in hero hand
        for (int i = 1; i < mahcu::kMaxDoraIndicators; ++i) {
            s.round.dora_indicators[i] = -1;
            s.round.ura_dora_indicators[i] = -1;
        }
        s.round.deck[mahcu::kFirstDoraIndicatorIndex] = 33;
        s.round.last_draw = 25;  // 8s
        s.round.target = -1;
        s.round.kan_declared = 0;
        s.round.can_after_kan = 0;
        s.round.is_haitei = 0;
        s.current_player = 0;
        for (int p = 0; p < 4; ++p) {
            s.round.score[p] = 250;
            s.round.init_wind[p] = static_cast<mahcu::i8>(p);
            s.round.seat_wind[p] = static_cast<mahcu::i8>(p);
            s.players.riichi[p] = (p == 0);
            s.players.double_riichi[p] = false;
            s.players.ippatsu[p] = false;
            s.players.meld_counts[p] = 0;
            s.players.n_kan[p] = 0;
            s.players.discard_counts[p] = 1;
            s.players.is_hand_concealed[p] = true;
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
        for (int f : hero_hand) {
            s.players.hand[0][f] += 1;
            s.players.hand_with_red[0][f] += 1;
        }
        s.players.legal_action_mask[0][mahcu::kActionTsumo] = 1U;
        s.players.legal_action_mask[0][25] = 1U;
        mahcu::sync_env_mask(s);
    }
    // Deliberately inject DIFFERENT hidden root ura indicators AND stale root fan/fu caches!
    // World 0 root: ura = 32 (Hatsu -> Chun, 0 ura dora), stale fan = 3, fu = 30.
    sts[0].round.ura_dora_indicators[0] = 32;
    sts[0].round.deck[mahcu::kFirstDoraIndicatorIndex - 1] = 32;
    sts[0].players.has_yaku[0][0] = true;
    sts[0].players.fan[0][0] = 3;
    sts[0].players.fu[0][0] = 30;
    // World 1 root: ura = 8 (9m -> 1m, +2 ura dora!), stale fan = 9, fu = 20 (or 0 in live MJAI!).
    sts[1].round.ura_dora_indicators[0] = 8;
    sts[1].round.deck[mahcu::kFirstDoraIndicatorIndex - 1] = 8;
    sts[1].players.has_yaku[0][0] = false;
    sts[1].players.fan[0][0] = 0;
    sts[1].players.fu[0][0] = 0;
    wb.upload_states_async(sts.data(), 2);

    // Inject IDENTICAL wall bag (filled solely with 8 = 9m so sampled ura MUST be 9m -> 1m x2!)
    // and identical world seed for both lanes 0 and 1!
    std::vector<std::uint8_t> h_oh(2U * 3U * 34U, 0U);
    std::vector<std::uint8_t> h_oa(2U * 3U * 3U, 0U);
    std::vector<std::uint8_t> h_wb(2U * 34U, 0U);
    std::vector<std::uint8_t> h_wa(2U * 3U, 0U);
    for (int k = 0; k < 2; ++k) {
        // Put 13 tiles in each opponent hand (arbitrary non-winning) and fill unseen deck slots
        // with face 8 (9m) so whichever tile lands in deck[8] (ura_0) is deterministically 9m!
        for (int r = 0; r < 3; ++r) {
            h_oh[(static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(r)) * 34U + 30U] =
                13U;
        }
        // max_slots = (50 + 1) - 1 = 50 slots; supply 50 copies of face 8 (9m -> dora 1m!).
        h_wb[static_cast<std::size_t>(k) * 34U + 8U] = 50U;
    }
    const std::uint64_t h_seeds[2] = {0xCAFEBABE1234ULL, 0xCAFEBABE1234ULL};
    std::uint8_t *d_oh = nullptr, *d_oa = nullptr, *d_wb = nullptr, *d_wa = nullptr;
    std::uint64_t* d_seeds = nullptr;
    ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wb, h_wb.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wa, h_wa.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_seeds, sizeof(h_seeds)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wb, h_wb.data(), h_wb.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wa, h_wa.data(), h_wa.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_seeds, h_seeds, sizeof(h_seeds), cudaMemcpyHostToDevice), cudaSuccess);

    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_oh;
    iv.opp_aka_3x3 = d_oa;
    iv.wall_bag_34 = d_wb;
    iv.wall_aka_3 = d_wa;
    iv.world_seeds = d_seeds;
    iv.hero_seat = 0;
    iv.num_worlds = 2;
    wb.inject_belief_worlds_async(iv, nullptr);

    std::vector<mahcu::State> post_inj(2);
    wb.download_states(post_inj.data());

    // Exact yaku: Riichi (1) + Menzen Tsumo (1) + Pinfu (1) + Sanshoku 234 (2) + Ura 1m x2 (2) = 7 han, 20 fu!
    EXPECT_TRUE(post_inj[0].players.has_yaku[0][0]);
    EXPECT_TRUE(post_inj[1].players.has_yaku[0][0]);
    EXPECT_EQ(post_inj[0].players.fan[0][0], post_inj[1].players.fan[0][0]);
    EXPECT_EQ(post_inj[0].players.fu[0][0], post_inj[1].players.fu[0][0]);
    EXPECT_EQ(post_inj[0].players.fan[0][0], 7);
    EXPECT_EQ(post_inj[0].players.fu[0][0], 20);

    // Step immediate Tsumo in both worlds -> MUST produce bit-identical haneman scores!
    const mahcu::i32 acts[2] = {mahcu::kActionTsumo, mahcu::kActionTsumo};
    wb.step(acts);
    std::vector<mahcu::State> post_win(2);
    wb.download_states(post_win.data());
    for (int p = 0; p < 4; ++p) {
        EXPECT_EQ(post_win[0].round.score[p], post_win[1].round.score[p]);
    }
    // Dealer Haneman Tsumo (6,000 all = +18,000) + 1 kyotaku (+1,000) => 25,000 + 19,000 = 44,000 (440)!
    EXPECT_EQ(post_win[0].round.score[0], 440);

    (void)cudaFree(d_oh);
    (void)cudaFree(d_oa);
    (void)cudaFree(d_wb);
    (void)cudaFree(d_wa);
    (void)cudaFree(d_seeds);
}

TEST(V72SearchR34, PublicRiichiPassFuritenReconstructedInInjectedWorlds) {
    mahcu::TableSet tbl;
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    // Hero = seat 1.
    //   Seat 2 (rel 0): accepted Riichi, action_history shows seat 2 declared Riichi then seat 3
    //                   discarded 1p (face 9) AFTER that Riichi -> permanent public riichi pass-furiten!
    //   Seat 0 (rel 2): NOT in Riichi, root state had hidden furiten_by_pass = true -> MUST be cleared!
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch wb(tbl.view, ecfg, 1, 72851ULL, false);
    wb.reset();
    mahcu::State s{};
    wb.download_states(&s);
    s.current_player = 1;
    s.round.target = -1;
    s.round.round_step = 3;
    // action_history layout: [0][step] = actor, [1][step] = action, [2][step] = tsumogiri
    s.round.action_history[0][0] = 2;
    s.round.action_history[1][0] = mahcu::kActionRiichi;
    s.round.action_history[2][0] = -1;
    s.round.action_history[0][1] = 2;
    s.round.action_history[1][1] = 27;  // riichi declaration discard (East)
    s.round.action_history[2][1] = 0;
    s.round.action_history[0][2] = 3;
    s.round.action_history[1][2] = 9;  // post-riichi discard of 1p (face 9) by seat 3!
    s.round.action_history[2][2] = 0;
    for (int p = 0; p < 4; ++p) {
        s.players.riichi[p] = (p == 2);
        s.players.furiten_by_discard[p] = false;
        s.players.furiten_by_pass[p] = (p == 0);  // seat 0 has hidden non-riichi pass-furiten!
        s.players.meld_counts[p] = 0;
        s.players.discard_counts[p] = 0;
        s.players.is_hand_concealed[p] = true;
    }
    wb.upload_states_async(&s, 1);

    // Inject identical tenpai hand waiting on 1p (9) & 4p (12) into BOTH seat 2 (rel 0) and seat 0 (rel 2)!
    const std::vector<int> tenpai_1p4p = {3, 3, 19, 20, 21, 23, 24, 25, 5, 6, 7, 10, 11};
    std::vector<std::uint8_t> h_oh(3U * 34U, 0U);
    std::vector<std::uint8_t> h_oa(3U * 3U, 0U);
    for (int f : tenpai_1p4p) {
        h_oh[0U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 0 = seat 2 (Riichi!)
        h_oh[2U * 34U + static_cast<std::size_t>(f)] += 1U;  // rel 2 = seat 0 (Non-Riichi!)
    }
    h_oh[1U * 34U + 30U] = 13U;  // rel 1 = seat 3 (noten)

    std::uint8_t *d_oh = nullptr, *d_oa = nullptr;
    ASSERT_EQ(cudaMalloc(&d_oh, h_oh.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_oa, h_oa.size()), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oh, h_oh.data(), h_oh.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_oa, h_oa.data(), h_oa.size(), cudaMemcpyHostToDevice), cudaSuccess);

    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_oh;
    iv.opp_aka_3x3 = d_oa;
    iv.hero_seat = 1;
    iv.num_worlds = 1;
    wb.inject_belief_worlds_async(iv, nullptr);

    mahcu::State post{};
    wb.download_states(&post);
    EXPECT_TRUE(post.players.furiten_by_pass[2]);  // public permanent riichi pass-furiten restored!
    EXPECT_FALSE(post.players.furiten_by_pass[0]);  // hidden non-riichi pass-furiten cleared!

    mahcu::DealInTable34* d_di = nullptr;
    ASSERT_EQ(cudaMalloc(&d_di, sizeof(mahcu::DealInTable34)), cudaSuccess);
    wb.compute_analytical_dealin_table_async(1, 1, d_di, nullptr, nullptr);
    mahcu::DealInTable34 h_di{};
    ASSERT_EQ(cudaMemcpy(&h_di, d_di, sizeof(h_di), cudaMemcpyDeviceToHost), cudaSuccess);
    // Seat 2 (rel 0) is furiten -> opp_ron_prob[9][0] == 0! Seat 0 (rel 2) is NOT furiten -> 1!
    EXPECT_FLOAT_EQ(h_di.opp_ron_prob[9][0], 0.0F);
    EXPECT_FLOAT_EQ(h_di.opp_ron_prob[9][2], 1.0F);

    (void)cudaFree(d_oh);
    (void)cudaFree(d_oa);
    (void)cudaFree(d_di);
}
