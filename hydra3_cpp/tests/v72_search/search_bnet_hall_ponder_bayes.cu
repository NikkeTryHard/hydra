
#include "search_test_support.hpp"

TEST(V72SearchAndBNet, BNet14SubsetHallFeasibilityExact) {
    // Construct BOTH a 2-zone tight Hall trap (S = {0, 1}) AND a 3-zone tight Hall trap
    // (S = {0, 1, 2}) where EVERY singleton zone check passes, so the old 1-zone check fails
    // and violates hard forbids, while our exact 14-subset Hall lookahead yields 0 violations!
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = 64;
    bcfg.width = 64;
    bcfg.depth = 1;
    bcfg.heads = 1;
    bcfg.swiglu_ff = 128;

    constexpr int K = 128;
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72690});
    // Bias block-0 output strongly toward zone 2 (for 2-zone trap) / zone 3 (for 3-zone trap).
    std::vector<float> h_bout(16U, 0.0F);
    h_bout[0 * 4 + 2] = 12.0F;  // face 0 strongly pulled toward trap zone 2!
    h_bout[0 * 4 + 3] = 12.0F;  // and trap zone 3!
    ASSERT_EQ(
        cudaMemcpy(
            bnet.master_f32 + bnet.o_bout,
            h_bout.data(),
            h_bout.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    bnet.sync_bf16(nullptr);

    hydra3::v72::BNetV72Workspace ws;
    ws.allocate(bcfg, K);

    __nv_bfloat16* d_enc = nullptr;
    float *d_rows = nullptr, *d_cols = nullptr;
    std::uint8_t *d_fb = nullptr, *d_worlds = nullptr;
    ASSERT_EQ(cudaMalloc(&d_enc, 39U * static_cast<std::size_t>(bcfg.enc_width) * 2U), cudaSuccess);
    ASSERT_EQ(
        cudaMemset(d_enc, 0, 39U * static_cast<std::size_t>(bcfg.enc_width) * 2U),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_rows, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cols, 37U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fb, 148U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_worlds, static_cast<std::size_t>(K) * 148U), cudaSuccess);

    auto run_trap = [&](const char* label,
                        const float h_rows[4],
                        const float h_cols[37],
                        const std::uint8_t h_fb[148],
                        std::uint64_t seed) {
        ASSERT_EQ(cudaMemcpy(d_rows, h_rows, 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_cols, h_cols, 148U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_fb, h_fb, 148U, cudaMemcpyHostToDevice), cudaSuccess);

        hydra3::v72::BNetSampleInput in{};
        in.num_worlds = K;
        in.broadcast_single_state = true;
        in.enc_final_bf16 = d_enc;
        in.row_sums_4 = d_rows;
        in.col_sums_37 = d_cols;
        in.forbid_4x37_opt = d_fb;
        in.temperature = 1.0F;
        in.rng_seed = seed;
        in.worlds_out_4x37 = d_worlds;
        hydra3::v72::v72_bnet_sample_worlds(bnet, ws, in, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<std::uint8_t> hw(static_cast<std::size_t>(K) * 148U);
        ASSERT_EQ(cudaMemcpy(hw.data(), d_worlds, hw.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        int cons_errs = 0;
        int fb_viols = 0;
        for (int k = 0; k < K; ++k) {
            const auto* w = hw.data() + static_cast<std::size_t>(k) * 148U;
            for (int z = 0; z < 4; ++z) {
                int rs = 0;
                for (int f = 0; f < 37; ++f) {
                    rs += static_cast<int>(w[z * 37 + f]);
                    if (h_fb[z * 37 + f] != 0U && w[z * 37 + f] > 0U) {
                        ++fb_viols;
                    }
                }
                if (rs != static_cast<int>(h_rows[z] + 0.5F)) {
                    ++cons_errs;
                }
            }
            for (int f = 0; f < 37; ++f) {
                const int cs = static_cast<int>(w[0 * 37 + f]) + static_cast<int>(w[1 * 37 + f]) +
                    static_cast<int>(w[2 * 37 + f]) + static_cast<int>(w[3 * 37 + f]);
                if (cs != static_cast<int>(h_cols[f] + 0.5F)) {
                    ++cons_errs;
                }
            }
        }
        EXPECT_EQ(cons_errs, 0) << label;
        EXPECT_EQ(fb_viols, 0) << label;
    };

    // Case A: 2-zone tight Hall trap (S = {0, 1}):
    //   face 0 (1 copy): allowed {0, 1, 2} (forbid 3)
    //   face 1 (1 copy): allowed {0, 1}    (forbid 2, 3)
    //   face 2 (1 copy): allowed {2}       (forbid 0, 1, 3)
    //   rows = {1, 1, 1, 0}. All 4 singletons pass on face 0, yet picking zone 2 starves face 2!
    {
        const float h_rows[4] = {1.0F, 1.0F, 1.0F, 0.0F};
        float h_cols[37]{};
        h_cols[0] = 1.0F;
        h_cols[1] = 1.0F;
        h_cols[2] = 1.0F;
        std::uint8_t h_fb[148]{};
        for (int z = 0; z < 4; ++z) {
            for (int f = 3; f < 37; ++f) {
                h_fb[z * 37 + f] = 1U;
            }
        }
        h_fb[3 * 37 + 0] = 1U;
        h_fb[2 * 37 + 1] = 1U;
        h_fb[3 * 37 + 1] = 1U;
        h_fb[0 * 37 + 2] = 1U;
        h_fb[1 * 37 + 2] = 1U;
        h_fb[3 * 37 + 2] = 1U;
        run_trap("2-zone Hall trap S={0,1}", h_rows, h_cols, h_fb, 72691ULL);
    }

    // Case B: 3-zone tight Hall trap (S = {0, 1, 2}):
    //   face 0 (1 copy): allowed {0, 1, 2, 3}
    //   face 1 (2 copies): allowed {0, 1, 2} (forbid 3)
    //   face 2 (1 copy): allowed {3}         (forbid 0, 1, 2)
    //   rows = {1, 1, 1, 1}. Singletons & pairs pass on face 0, yet picking zone 3 starves face 2!
    {
        const float h_rows[4] = {1.0F, 1.0F, 1.0F, 1.0F};
        float h_cols[37]{};
        h_cols[0] = 1.0F;
        h_cols[1] = 2.0F;
        h_cols[2] = 1.0F;
        std::uint8_t h_fb[148]{};
        for (int z = 0; z < 4; ++z) {
            for (int f = 3; f < 37; ++f) {
                h_fb[z * 37 + f] = 1U;
            }
        }
        h_fb[3 * 37 + 1] = 1U;
        h_fb[0 * 37 + 2] = 1U;
        h_fb[1 * 37 + 2] = 1U;
        h_fb[2 * 37 + 2] = 1U;
        run_trap("3-zone Hall trap S={0,1,2}", h_rows, h_cols, h_fb, 72692ULL);
    }

    (void)cudaFree(d_enc);
    (void)cudaFree(d_rows);
    (void)cudaFree(d_cols);
    (void)cudaFree(d_fb);
    (void)cudaFree(d_worlds);
}

TEST(V72SearchAndBNet, PonderJobGenCancellationTsumogiriPriorityAndDrawGuard) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72710}, false);
    batch.reset();
    mahcu::State st{};
    batch.download_states(&st);

    // Construct a clean 13-tile hero hand with multiple pairs (Pon callable) while opp 1 is acting.
    mahcu::reset_state(st);
    const int hero = 0;
    const int opp = 1;
    st.current_player = static_cast<mahcu::i8>(opp);
    st.round.next_deck_ix = 50;
    st.round.last_deck_ix = 14;
    st.round.dora_indicators[0] = 2;
    mahcu::i8 h37[mahcu::kTileTypesWithRed]{};
    // 13-tile hand with pairs of 1m(0), 2p(10), 3s(20) and singles -> callable Pon on 0, 10, 20.
    h37[0] = 2;
    h37[10] = 2;
    h37[20] = 2;
    h37[3] = 1;
    h37[5] = 1;
    h37[14] = 1;
    h37[16] = 1;
    h37[23] = 1;
    h37[25] = 1;
    h37[27] = 1;
    mahcu::set_player_hand(st.players, hero, h37);

    // 1. Opponent turn: Priority-1 draws MUST be guarded off (0 draw cands); Priority-0 has both
    //    tsumogiri and tedashi variants with distinct hashes.
    const auto cands_non_rii = hydra3::v72::v72_build_ponder_candidates(st, hero, tbl.view, 12, 10);
    ASSERT_GE(cands_non_rii.size(), 2U);
    int n_p0 = 0, n_p1 = 0, n_tsu = 0, n_ted = 0;
    for (const auto& c : cands_non_rii) {
        if (c.priority == 0) {
            ++n_p0;
            if (c.is_tsumogiri) {
                ++n_tsu;
            } else {
                ++n_ted;
            }
        } else if (c.priority == 1) {
            ++n_p1;
        }
    }
    EXPECT_EQ(n_p1, 0);  // Draw ponder guarded off while opponent discard is pending!
    EXPECT_GT(n_tsu, 0);
    EXPECT_GT(n_ted, 0);
    EXPECT_EQ(n_p0, static_cast<int>(cands_non_rii.size()));

    // 2. When acting opponent is in Riichi, tsumogiri=true candidates MUST rank strictly first!
    st.players.riichi[opp] = true;
    const auto cands_rii = hydra3::v72::v72_build_ponder_candidates(st, hero, tbl.view, 6, 10);
    ASSERT_GE(cands_rii.size(), 3U);
    EXPECT_TRUE(cands_rii[0].is_tsumogiri);
    EXPECT_TRUE(cands_rii[1].is_tsumogiri);
    EXPECT_TRUE(cands_rii[2].is_tsumogiri);

    // 3. When hero's draw IS imminent (current_player == hero, target == -1), Priority-1 draws run!
    mahcu::State st_draw_imm = st;
    st_draw_imm.current_player = static_cast<mahcu::i8>(hero);
    st_draw_imm.round.target = -1;
    st_draw_imm.round.draw_next = true;
    const auto cands_imm =
        hydra3::v72::v72_build_ponder_candidates(st_draw_imm, hero, tbl.view, 0, 5);
    EXPECT_GT(cands_imm.size(), 0U);
    for (const auto& c : cands_imm) {
        EXPECT_EQ(c.priority, 1);
    }

    // 4. Monotonic job_gen_ cancellation safety under rapid start_ponder_async / search_or_hit!
    auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72711}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72712}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72713});

    hydra3::v72::V72PonderEngine ponder;
    ponder.init(acfg, qcfg, bcfg, acfg, tbl, 16, 16);

    hydra3::v72::V72PonderConfig pcfg{};
    pcfg.search.rung = hydra3::v72::V72Rung::Rung0;
    pcfg.search.num_worlds = 8;
    pcfg.max_callable_candidates = 6;
    pcfg.max_draw_candidates = 4;

    std::uint64_t prev_gen = ponder.current_job_gen();
    for (int it = 0; it < 20; ++it) {
        ponder.start_ponder_async(st, hero, &actor, &privq, &bnet, &actor, pcfg);
        const std::uint64_t g1 = ponder.current_job_gen();
        EXPECT_GT(g1, prev_gen);
        bool hit = false;
        const auto sr =
            ponder.search_or_hit(cands_rii[0].state, actor, &privq, &bnet, &actor, pcfg, &hit);
        EXPECT_GE(sr.base.best_mahcu_action, 0);
        const std::uint64_t g2 = ponder.current_job_gen();
        EXPECT_GT(g2, g1);
        prev_gen = g2;
    }
    ponder.shutdown();
}

TEST(V72SearchAndBNet, BayesAutoTemperBisectionMonotonicityAndEndToEndReweight) {
    // 1. Direct GPU verification of 1-warp 6-step bisection ESS auto-tempering.
    constexpr int K = 256;
    constexpr float kEssFloor = 0.45F;
    float *d_ll = nullptr, *d_w = nullptr, *d_m2 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_ll, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_w, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m2, 2U * sizeof(float)), cudaSuccess);

    std::vector<float> h_ll(K, 0.0F);
    std::vector<float> h_w(K, 0.0F);
    float h_m2[2]{};

    auto run_temper = [&](const std::vector<float>& ll_in) {
        ASSERT_EQ(
            cudaMemcpy(d_ll, ll_in.data(), K * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        hydra3::v72::v72_bayes_auto_temper_gpu(d_ll, K, kEssFloor, d_w, d_m2, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_w.data(), d_w, K * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(h_m2, d_m2, 2U * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    };

    // Case A: Uniform log-likelihood -> beta* == 1.0, ESS ratio == 1.0, uniform weights.
    run_temper(h_ll);
    EXPECT_FLOAT_EQ(h_m2[0], 1.0F);
    EXPECT_NEAR(h_m2[1], 1.0F, 1e-4F);
    float w_sum = 0.0F;
    for (int k = 0; k < K; ++k) {
        w_sum += h_w[static_cast<std::size_t>(k)];
        EXPECT_NEAR(h_w[static_cast<std::size_t>(k)], 1.0F / static_cast<float>(K), 1e-5F);
    }
    EXPECT_NEAR(w_sum, 1.0F, 1e-4F);

    // Case B: Extreme spike (1 high-likelihood world vs 255 low-likelihood worlds):
    //         beta* MUST bisect strictly < 1.0 and guarantee ESS(beta*) >= 0.45 * K!
    std::vector<float> h_spike(K, -50.0F);
    h_spike[0] = 0.0F;
    for (int k = 1; k < 32; ++k) {
        h_spike[static_cast<std::size_t>(k)] = -5.0F * static_cast<float>(k);
    }
    run_temper(h_spike);
    EXPECT_GE(h_m2[0], 0.0F);
    EXPECT_LT(h_m2[0], 1.0F);
    EXPECT_GE(h_m2[1], kEssFloor - 1e-4F);
    double sum_w = 0.0;
    double sum_w2 = 0.0;
    for (int k = 0; k < K; ++k) {
        const float wk = h_w[static_cast<std::size_t>(k)];
        EXPECT_TRUE(std::isfinite(wk));
        EXPECT_GE(wk, 0.0F);
        sum_w += static_cast<double>(wk);
        sum_w2 += static_cast<double>(wk) * static_cast<double>(wk);
    }
    EXPECT_NEAR(sum_w, 1.0, 1e-4);
    const double ess_cpu = 1.0 / std::max(sum_w2, 1e-30);
    EXPECT_GE(ess_cpu / static_cast<double>(K), static_cast<double>(kEssFloor) - 1e-4);
    EXPECT_NEAR(ess_cpu / static_cast<double>(K), static_cast<double>(h_m2[1]), 1e-3);

    // Monotonicity check across beta grid in [0, 1]: ESS(beta) strictly non-increasing!
    auto cpu_ess_ratio = [&](double beta) -> double {
        double lmax = *std::max_element(h_spike.begin(), h_spike.end());
        double se = 0.0;
        double se2 = 0.0;
        for (float v : h_spike) {
            const double e = std::exp(std::max(-80.0, beta * (static_cast<double>(v) - lmax)));
            se += e;
            se2 += e * e;
        }
        return (se * se / se2) / static_cast<double>(K);
    };
    double prev_ess = cpu_ess_ratio(0.0);
    for (double b : {0.02, 0.05, 0.1, 0.25, 0.5, 1.0}) {
        const double cur_ess = cpu_ess_ratio(b);
        EXPECT_LE(cur_ess, prev_ess + 1e-9);
        prev_ess = cur_ess;
    }

    (void)cudaFree(d_ll);
    (void)cudaFree(d_w);
    (void)cudaFree(d_m2);

    // 2. End-to-end V72SearchR34Engine::search_state smoke with enable_bayes_reweight = true.
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72720}, false);
    batch.reset();
    batch.self_play(16);
    mahcu::State root_st{};
    batch.download_states(&root_st);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72721}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72722}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72723});

    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, 64, 128);

    hydra3::v72::V72SearchR34Config cfg{};
    cfg.rung = hydra3::v72::V72Rung::Rung4FastHalving;
    cfg.num_worlds = 16;
    cfg.init_shortlist = 4;
    cfg.rollout_depth = 2;
    cfg.voi_skip_prob = 1.1F;
    cfg.enable_bayes_reweight = true;
    cfg.bayes_ess_floor = 0.45F;
    cfg.bayes_eps_opp = 0.05F;
    cfg.bayes_max_events = 3;
    cfg.rng_seed = 72725ULL;

    const auto res = eng.search_state(actor, &privq, &bnet, &actor, root_st, cfg);
    EXPECT_GE(res.base.best_mahcu_action, 0);
    EXPECT_GE(res.bayes_n_events, 1);
    EXPECT_LE(res.bayes_n_events, 3);
    EXPECT_GE(res.bayes_beta_star, 0.0F);
    EXPECT_LE(res.bayes_beta_star, 1.0F);
    EXPECT_GE(res.bayes_ess_ratio, 0.45F - 1e-3F);
    EXPECT_GE(res.bayes_ms, 0.0F);
    EXPECT_EQ(res.override_diag.bayes_n_events, res.bayes_n_events);
    EXPECT_FLOAT_EQ(res.override_diag.bayes_beta_star, res.bayes_beta_star);
    EXPECT_FLOAT_EQ(res.override_diag.bayes_ess_ratio, res.bayes_ess_ratio);
}
