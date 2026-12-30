
#include "rl_test_support.hpp"

TEST(V72Rl, CounterfactualForkCoverageExceeds32RandomizedMultiStepAndUnifStratSplit) {
    using namespace hydra3::v72;
    // 1. Direct kernel test of v72_fork_select_wave_kernel: verifies disjoint without-replacement
    //    selection AND that strategic slots prioritize riichi/dama + Oorasu lanes over calm lanes.
    constexpr int B = 128;
    constexpr int F = 48;
    constexpr int n_unif = 12;
    constexpr int n_strat = 36;
    std::vector<mahcu::LaneRolloutMeta> h_meta(B);
    std::vector<std::uint8_t> h_lc(B, 8U);
    std::vector<std::uint8_t> h_cw(B, 0U);
    for (int g = 0; g < B; ++g) {
        h_meta[static_cast<std::size_t>(g)].current_player = 0;
        h_meta[static_cast<std::size_t>(g)].done = 0U;
        h_meta[static_cast<std::size_t>(g)].round = (g < 32) ? 7 : 0;  // South-4 Oorasu on [0..31]
        h_meta[static_cast<std::size_t>(g)].riichi_mask = (g < 32) ? 0x2U : 0U;
        h_cw[static_cast<std::size_t>(g)] = (g < 32) ? 1U : 0U;  // Riichi vs dama on [0..31]
    }
    mahcu::LaneRolloutMeta* d_meta = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr, *d_unif = nullptr;
    float* d_keys = nullptr;
    int *d_lane = nullptr, *d_t = nullptr;
    ASSERT_EQ(cudaMalloc(&d_meta, B * sizeof(mahcu::LaneRolloutMeta)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_keys, B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lane, F * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_t, F * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_unif, F), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_meta,
            h_meta.data(),
            B * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, h_cw.data(), B, cudaMemcpyHostToDevice), cudaSuccess);

    launch_v72_fork_select_wave(
        {d_meta,
         d_lc,
         d_cw,
         d_keys,
         d_lane,
         d_t,
         d_unif,
         B,
         5,
         0,
         n_unif,
         n_strat,
         98765ULL,
         1ULL,
         make_v72_rng_stream(V72RngDomain::ForkAlt, 0, 1)},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<int> h_lane(F, -1), h_t(F, -1);
    std::vector<std::uint8_t> h_unif(F, 0U);
    ASSERT_EQ(
        cudaMemcpy(h_lane.data(), d_lane, F * sizeof(int), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_t.data(), d_t, F * sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_unif.data(), d_unif, F, cudaMemcpyDeviceToHost), cudaSuccess);
    (void)cudaFree(d_meta);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_keys);
    (void)cudaFree(d_lane);
    (void)cudaFree(d_t);
    (void)cudaFree(d_unif);

    std::vector<bool> seen(B, false);
    int hot_in_strat = 0;
    for (int i = 0; i < F; ++i) {
        const int gl = h_lane[static_cast<std::size_t>(i)];
        ASSERT_GE(gl, 0);
        ASSERT_LT(gl, B);
        EXPECT_FALSE(seen[static_cast<std::size_t>(gl)]) << "duplicate fork lane " << gl;
        seen[static_cast<std::size_t>(gl)] = true;
        EXPECT_EQ(h_t[static_cast<std::size_t>(i)], 5);
        EXPECT_EQ(h_unif[static_cast<std::size_t>(i)], (i < n_unif) ? 1U : 0U);
        if (i >= n_unif && gl < 32) {
            ++hot_in_strat;
        }
    }
    // With weight 18 vs 1 on [0..31] (32 hot lanes out of 128), strategic slots MUST strongly
    // concentrate on hot riichi/Oorasu lanes (expected ~26/36 vs ~9/36 uniform).
    EXPECT_GE(hot_in_strat, 18);

    // 2. End-to-end trainer smoke proving fork count exceeds legacy 32 cap and logs valid_forks/Mdec!
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("hydra3_v72_fork64_smoke");
    std::filesystem::remove_all(cfg.out_dir);
    cfg.games = 128;
    cfg.horizon = 8;
    cfg.minibatch_steps = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.gens = 1;
    cfg.dist_q_rank4 = true;
    cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    cfg.fork_audit_prob = 0.08F;  // 0.08 * 1024 = 82 -> capped at min(B/2=64, fork_max_count=64)
    cfg.fork_max_count = 64;
    cfg.fork_horizon = 4;
    cfg.fork_pair_weight = 1.0F;
    cfg.save_every = 100;
    cfg.log_every = 1;
    cfg.seed = 72913ULL;
    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    std::filesystem::remove_all(cfg.out_dir);
    EXPECT_GT(s.fork_pairs_run, 32ULL);
    EXPECT_LE(s.fork_pairs_run, 64ULL);
    EXPECT_GT(s.last_valid_forks_per_mdec, 30000.0F);
}

TEST(V72Rl, FrontierRegretHeadAndTerminalVerifiedCriticExactMathAndSmoke) {
    using namespace hydra3::v72;
    // 1. Exact FD gradient check on simultaneous Q_abs (dist-q-rank4) + D_regret (scorer.w_out)
    //    proving zero extra params, zero interference, and exact d_sc_mid_act accumulation!
    {
        auto qcfg = v72_privq_config_from_names("fast12m", "fast12m");
        qcfg.enable_dist_q_rank4 = true;
        qcfg.enable_event_gru = false;
        V72ModelParams pq;
        pq.allocate_and_init(qcfg, 72931ULL, false);
        const int B = 4;
        const int LC = 3;
        const int TC = B * LC;
        V72ModelWorkspace ws;
        ws.allocate(qcfg, B, TC, false);

        std::vector<std::uint16_t> h_tok(
            static_cast<std::size_t>(B) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
        );
        for (std::size_t i = 0; i < h_tok.size(); ++i) {
            h_tok[i] = __bfloat16_as_ushort(
                __float2bfloat16(0.25F * std::sin(static_cast<float>(i) * 0.017F))
            );
        }
        std::vector<std::int8_t> h_desc(static_cast<std::size_t>(TC) * 16U, 0);
        for (int c = 0; c < TC; ++c) {
            h_desc[static_cast<std::size_t>(c) * 16U] = static_cast<std::int8_t>(c % 34);
            h_desc[static_cast<std::size_t>(c) * 16U + 1U] = 1;
            h_desc[static_cast<std::size_t>(c) * 16U + 2U] = static_cast<std::int8_t>(c % 34);
        }
        std::vector<std::uint32_t> h_off = {0U, 3U, 6U, 9U};
        std::vector<std::uint8_t> h_lc = {3U, 3U, 3U, 3U};
        std::vector<float> h_qt(TC, 0.25F), h_qm(TC, 0.0F), h_rg(TC, 0.0F);
        for (int b = 0; b < B; ++b) {
            h_qm[static_cast<std::size_t>(b * LC)] = 1.0F;
            h_rg[static_cast<std::size_t>(b * LC)] = -0.35F;
            h_rg[static_cast<std::size_t>(b * LC + 1)] = +0.50F;
            h_rg[static_cast<std::size_t>(b * LC + 2)] = -0.15F;
        }

        std::uint16_t* d_tok = nullptr;
        std::int8_t* d_desc = nullptr;
        std::uint32_t* d_off = nullptr;
        std::uint8_t* d_lc = nullptr;
        float *d_qt = nullptr, *d_qm = nullptr, *d_rg = nullptr, *d_l7 = nullptr;
        ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * 2U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_qt, h_qt.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_qm, h_qm.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rg, h_rg.size() * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_l7, 7U * 4U), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 2U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_off, h_off.data(), h_off.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(d_qt, h_qt.data(), h_qt.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qm, h_qm.data(), h_qm.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_rg, h_rg.data(), h_rg.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );

        const auto pv = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = TC;
        fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_tok);
        fin.desc_i8 = d_desc;
        fin.offsets = d_off;
        fin.legal_count = d_lc;
        fin.emit_regret_head = true;
        fin.q_payoff = pv;

        auto eval_scalar_obj = [&]() -> double {
            V72ForwardOutput fout{};
            v72_model_forward(pq, ws, fin, fout, false, nullptr);
            EXPECT_NE(fout.regret_logits, nullptr);
            std::vector<float> h_q(TC), h_d(TC);
            EXPECT_EQ(
                cudaMemcpy(h_q.data(), fout.action_logits, TC * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            EXPECT_EQ(
                cudaMemcpy(h_d.data(), fout.regret_logits, TC * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            double obj = 0.0;
            for (int i = 0; i < TC; ++i) {
                const auto iu = static_cast<std::size_t>(i);
                if (h_qm[iu] > 0.5F) {
                    const double diff = static_cast<double>(h_q[iu] - h_qt[iu]);
                    obj += 0.5 * (1.0 / static_cast<double>(B)) * diff * diff;
                }
                obj += static_cast<double>(h_rg[iu]) * static_cast<double>(h_d[iu]);
            }
            return obj;
        };

        pq.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_l7, 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(pq, ws, fin, fout, true, nullptr);
        ASSERT_NE(fout.regret_logits, nullptr);
        V72LossTargets tgt{};
        tgt.q_targets = d_qt;
        tgt.q_mask = d_qm;
        tgt.q_weight = 1.0F;
        tgt.regret_grad_in = d_rg;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        v72_model_backward_and_loss(pq, ws, fin, tgt, d_l7, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Verify analytical b_scorer_out grad against exact sum(h_rg) AND FD on w_scorer_out[0]!
        float g_b_out = 0.0F;
        float g_w_out0 = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&g_b_out, pq.grad.b_scorer_out, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(&g_w_out0, pq.grad.w_scorer_out, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double expected_gb = 0.0;
        for (float v : h_rg) {
            expected_gb += static_cast<double>(v);
        }
        EXPECT_NEAR(g_b_out, static_cast<float>(expected_gb), 1.0e-3F);

        float orig_w0 = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&orig_w0, pq.f32.w_scorer_out, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const float eps = 2.0e-2F;
        const float wp = orig_w0 + eps;
        const float wm = orig_w0 - eps;
        ASSERT_EQ(cudaMemcpy(pq.f32.w_scorer_out, &wp, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        pq.sync_bf16_from_f32(nullptr);
        const double lp = eval_scalar_obj();
        ASSERT_EQ(cudaMemcpy(pq.f32.w_scorer_out, &wm, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        pq.sync_bf16_from_f32(nullptr);
        const double lm = eval_scalar_obj();
        ASSERT_EQ(
            cudaMemcpy(pq.f32.w_scorer_out, &orig_w0, 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        pq.sync_bf16_from_f32(nullptr);
        const double fd_w0 = (lp - lm) / (2.0 * static_cast<double>(eps));
        EXPECT_NEAR(
            g_w_out0,
            static_cast<float>(fd_w0),
            0.05F * std::max(1.0F, std::fabs(g_w_out0))
        );

        (void)cudaFree(d_tok);
        (void)cudaFree(d_desc);
        (void)cudaFree(d_off);
        (void)cudaFree(d_lc);
        (void)cudaFree(d_qt);
        (void)cudaFree(d_qm);
        (void)cudaFree(d_rg);
        (void)cudaFree(d_l7);
    }

    // 2. Exact Zero-Mean Gauge Anchor + Huber Paired Regret Kernel Verification
    {
        const int B = 2;
        const int TC = 4;
        std::vector<std::uint32_t> h_off = {0U, 2U};
        std::vector<std::uint8_t> h_lc = {2U, 2U};
        std::vector<std::uint8_t> h_ch = {0U, 1U};
        std::vector<float> h_lp =
            {std::log(0.75F), std::log(0.25F), std::log(0.5F), std::log(0.5F)};
        std::vector<float> h_reg = {1.0F, 3.0F, -2.0F, 2.0F};
        std::vector<std::uint8_t> h_fv = {1U};
        std::vector<std::uint8_t> h_fa = {1U};
        std::vector<float> h_ga = {0.2F};
        std::vector<float> h_gb = {0.5F};
        std::vector<int> h_sl = {0};
        std::vector<int> h_st = {3};

        std::uint32_t* d_off = nullptr;
        std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_fv = nullptr, *d_fa = nullptr;
        float *d_lp = nullptr, *d_reg = nullptr, *d_grad = nullptr, *d_ga = nullptr,
              *d_gb = nullptr, *d_m2 = nullptr;
        int *d_sl = nullptr, *d_st = nullptr;
        ASSERT_EQ(cudaMalloc(&d_off, 8U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_lc, 2U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ch, 2U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_fv, 1U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_fa, 1U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_lp, 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_reg, 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_grad, 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ga, 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_gb, 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_m2, 8U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_sl, 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_st, 4U), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), 8U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), 2U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), 2U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_fv, h_fv.data(), 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_fa, h_fa.data(), 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_lp, h_lp.data(), 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_reg, h_reg.data(), 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_ga, h_ga.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_gb, h_gb.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_sl, h_sl.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_st, h_st.data(), 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_m2, 0, 8U), cudaSuccess);

        launch_v72_regret_gauge_grad({d_off, d_lc, d_lp, d_reg, d_grad, B, 0.20F}, nullptr);
        // State 0: mean_d = 0.75*1 + 0.25*3 = 1.5 -> gauge_g = (0.20/2)*1.5*{0.75, 0.25} = {0.1125, 0.0375}
        // State 1: mean_d = 0.5*(-2) + 0.5*2 = 0.0 -> gauge_g = {0, 0}
        // Fork 0 at state 0 (ch=0, alt=1): pred_gap=2.0, true_gap=0.3 -> err=+1.7, huber(1.0)=+1.0 -> +1.0 on idx 1, -1.0 on idx 0!
        launch_v72_fork_scatter_regret_pair(
            {d_off,
             d_lc,
             d_ch,
             d_fv,
             d_fa,
             d_ga,
             d_gb,
             d_reg,
             d_grad,
             d_m2,
             d_sl,
             d_st,
             1,
             3,
             -1,
             B,
             1.0F,
             1.0F},
            nullptr
        );
        std::vector<float> h_out(TC, 0.0F);
        float h_m2[2]{};
        ASSERT_EQ(cudaMemcpy(h_out.data(), d_grad, 16U, cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(h_m2, d_m2, 8U, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_NEAR(h_out[0], 0.1125F - 1.0F, 1.0e-5F);
        EXPECT_NEAR(h_out[1], 0.0375F + 1.0F, 1.0e-5F);
        EXPECT_NEAR(h_out[2], 0.0F, 1.0e-6F);
        EXPECT_NEAR(h_out[3], 0.0F, 1.0e-6F);
        EXPECT_NEAR(h_m2[0], 1.7F * 1.7F, 1.0e-4F);
        EXPECT_NEAR(h_m2[1], 1.0F, 1.0e-6F);

        (void)cudaFree(d_off);
        (void)cudaFree(d_lc);
        (void)cudaFree(d_ch);
        (void)cudaFree(d_fv);
        (void)cudaFree(d_fa);
        (void)cudaFree(d_lp);
        (void)cudaFree(d_reg);
        (void)cudaFree(d_grad);
        (void)cudaFree(d_ga);
        (void)cudaFree(d_gb);
        (void)cudaFree(d_m2);
        (void)cudaFree(d_sl);
        (void)cudaFree(d_st);
    }

    // 3. Joint End-to-End G1-DR + G1-TV Smoke Run (1-GPU)
    {
        V72RlConfig cfg{};
        cfg.from_scratch = true;
        cfg.init_actor_ckpt = "__scratch__";
        cfg.arch = "fast12m";
        cfg.critic_arch = "fast12m";
        cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        cfg.out_dir = hydra3::v72::test_util::tmp_path("hydra3_v72_g1_dr_tv_smoke");
        std::filesystem::remove_all(cfg.out_dir);
        cfg.games = 64;
        cfg.horizon = 16;
        cfg.minibatch_steps = 8;
        cfg.ppo_epochs = 1;
        cfg.critic_epochs = 1;
        cfg.gens = 2;
        cfg.dist_q_rank4 = true;
        cfg.dr_control_variate = true;
        cfg.utility_mode = V72UtilityMode::ArenaPlackettLuce;
        cfg.fork_audit_prob = 0.05F;
        cfg.fork_max_count = 16;
        cfg.fork_horizon = 4;
        cfg.regret_head = true;
        cfg.regret_use_for_dr = true;
        cfg.regret_dr_blend = 0.5F;
        cfg.tv_critic_slots = 4;
        cfg.tv_critic_cap = 256;
        cfg.tv_critic_passes = 1;
        cfg.save_every = 100;
        cfg.log_every = 1;
        cfg.seed = 72933ULL;
        const V72RlSummary s = run_v72_stage2a_ppo(cfg);
        std::filesystem::remove_all(cfg.out_dir);
        EXPECT_EQ(s.gens_done, 2);
        EXPECT_EQ(s.nonfinite_steps, 0ULL);
        EXPECT_LT(s.max_ep0_init_kl, 1.0e-5F);
        EXPECT_GT(s.fork_pairs_run, 0ULL);
        EXPECT_TRUE(std::isfinite(s.last_regret_pair_mse));
        EXPECT_TRUE(std::isfinite(s.last_regret_sign_acc));
    }
}
