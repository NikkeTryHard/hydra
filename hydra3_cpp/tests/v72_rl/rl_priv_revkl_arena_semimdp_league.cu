
#include "rl_test_support.hpp"

TEST(V72Rl, CritiqueB5PrivilegedReverseKlCounterexample4013Vs5853) {
    // Exact reproduction of Critique Sec. 5 & Lean Theorem CF1:
    //   80% world w1: Q = (+1, 0), 20% world w2: Q = (-6, 0), uniform pi_old = (0.5, 0.5), tau = 1.0.
    //   True belief-pooled Reverse-KL minimizer: p*(0) = sigmoid(-0.4) = 0.40131234 (z0 = -0.4)!
    //   Old buggy Forward-KL mixture:           p_fwd(0) = 0.8*0.73106 + 0.2*0.00247 = 0.58534 (z0 = +0.34476)!
    constexpr int B = 10;
    constexpr int A = 2;
    constexpr int TC = B * A;
    std::vector<U32> offs(B);
    std::vector<std::uint8_t> lc(B, static_cast<std::uint8_t>(A));
    std::vector<float> old_lp(TC, -std::log(2.0F));
    std::vector<float> q_priv(TC, 0.0F);
    std::vector<float> crit(B, 1.0F);
    const std::vector<float> stats3 = {0.0F, 0.0F, static_cast<float>(B)};
    for (int g = 0; g < B; ++g) {
        offs[static_cast<std::size_t>(g)] = static_cast<U32>(g * A);
        q_priv[static_cast<std::size_t>(g * A)] = (g < 8) ? 1.0F : -6.0F;
        q_priv[static_cast<std::size_t>(g * A + 1)] = 0.0F;
    }

    U32* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float *d_l = nullptr, *d_old = nullptr, *d_q = nullptr, *d_cr = nullptr, *d_st = nullptr,
          *d_dl = nullptr;
    U32* d_cnt = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, B * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_old, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_q, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cr, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_st, 3U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, TC * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cnt, sizeof(U32)), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(d_off, offs.data(), B * sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_old, old_lp.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_q, q_priv.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cr, crit.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_st, stats3.data(), 3U * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    auto eval_sum_grad0 = [&](float z0) -> float {
        std::vector<float> logits(TC, 0.0F);
        for (int g = 0; g < B; ++g) {
            logits[static_cast<std::size_t>(g * A)] = z0;
        }
        EXPECT_EQ(cudaMemcpy(d_l, logits.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_EQ(cudaMemset(d_dl, 0, TC * 4U), cudaSuccess);
        EXPECT_EQ(cudaMemset(d_cnt, 0, sizeof(U32)), cudaSuccess);
        hydra3::v72::RlStage2BRevKlConfig scfg{};
        scfg.games = B;
        scfg.z_cut = -10.0F;  // select all 10 states
        scfg.inv_tau = 1.0F;
        scfg.weight_scale = 1.0F / static_cast<float>(B);
        scfg.fallback_stride = 1;
        hydra3::v72::RlStage2BRevKlViews sv{};
        sv.offsets = d_off;
        sv.legal_count = d_lc;
        sv.logits = d_l;
        sv.old_logp = d_old;
        sv.q_priv = d_q;
        sv.crit = d_cr;
        sv.stats3 = d_st;
        sv.d_logits_io = d_dl;
        sv.sd_count_out = d_cnt;
        hydra3::v72::launch_v72_stage2b_revkl_bwd(scfg, sv, nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> h_dl(TC);
        EXPECT_EQ(cudaMemcpy(h_dl.data(), d_dl, TC * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        float sum0 = 0.0F;
        for (int g = 0; g < B; ++g) {
            sum0 += h_dl[static_cast<std::size_t>(g * A)];
        }
        return sum0;
    };

    // 1. Stationary point is EXACTLY z0 = -0.4 (p*(0) = 40.1312%)!
    const float g_rev = eval_sum_grad0(-0.4F);
    EXPECT_NEAR(g_rev, 0.0F, 1.0e-5F);

    // 2. At Forward-KL mixture p = 58.534% (z0 = +0.34476), gradient is strictly POSITIVE
    //    (gradient descent pushes z0 DOWN from +0.34476 toward -0.4 -> 40.13%!)
    const double p_fwd = 0.8 / (1.0 + std::exp(-1.0)) + 0.2 / (1.0 + std::exp(6.0));
    const float z_fwd = static_cast<float>(std::log(p_fwd / (1.0 - p_fwd)));
    const float g_fwd = eval_sum_grad0(z_fwd);
    EXPECT_GT(g_fwd, 0.15F);
    std::printf(
        "[Critique B5 Reverse-KL vs Forward-KL] grad(p*=40.13%%)=%.2e | "
        "grad(p_fwd=58.53%%)=%+.4f\n",
        g_rev,
        g_fwd
    );

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_l);
    (void)cudaFree(d_old);
    (void)cudaFree(d_q);
    (void)cudaFree(d_cr);
    (void)cudaFree(d_st);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_cnt);
}

TEST(V72Rl, FrontierArenaPlackettLuceQBoostSparseContrastAndForkSmoke) {
    // 1. Arena Plackett-Luce decision reversal vs Tenhou lambda=8.5:
    //    Push adds +2% 1st and +1.5% 4th (at expense of 3rd):
    //      Tenhou(8.5): +0.02*(1.0) + 0.015*(-8.5/6) = -0.00125 (FOLD)
    //      Arena PL:    +0.02*(1.0) + 0.015*(-1.2)   = +0.00200 (PUSH!)
    const auto pv_ten = hydra3::v72::v72_payoff_vec(hydra3::v72::V72UtilityMode::TenhouUma, 8.5F);
    const auto pv_ar =
        hydra3::v72::v72_payoff_vec(hydra3::v72::V72UtilityMode::ArenaPlackettLuce, 8.5F);
    const double ev_ten = 0.02 * pv_ten.u[0] + 0.015 * pv_ten.u[3];
    const double ev_ar = 0.02 * pv_ar.u[0] + 0.015 * pv_ar.u[3];
    EXPECT_LT(ev_ten, 0.0);
    EXPECT_GT(ev_ar, 0.0);

    // 2. Theorem F2 Exact Unbiasedness of Sparse 1-Alt Counterfactual Contrast on GPU:
    //    3 actions, intentionally wrong critic C, nonuniform proposal q(b | A=0) = {q1=0.7, q2=0.3}.
    //    Exact expectation over b in {1, 2} of (critic_grad + sparse_contrast_bwd) == dense true grad!
    const float logits_h[3] = {0.4F, -0.2F, 0.1F};
    const float q_true[3] = {0.80F, -0.35F, 0.55F};
    const float c_wrong[3] = {0.10F, 0.40F, -0.20F};
    const float q_prob[2] = {0.70F, 0.30F};
    const std::uint8_t alts[2] = {1U, 2U};

    float pi[3];
    {
        const float mx = std::max({logits_h[0], logits_h[1], logits_h[2]});
        float sm = 0.0F;
        for (int k = 0; k < 3; ++k) {
            pi[k] = std::exp(logits_h[k] - mx);
            sm += pi[k];
        }
        for (int k = 0; k < 3; ++k) {
            pi[k] /= sm;
        }
    }
    double mean_q = 0.0;
    double mean_c = 0.0;
    for (int k = 0; k < 3; ++k) {
        mean_q += pi[k] * q_true[k];
        mean_c += pi[k] * c_wrong[k];
    }

    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_fv = nullptr, *d_alt = nullptr;
    float *d_l = nullptr, *d_qp = nullptr, *d_ga = nullptr, *d_gb = nullptr;
    float *d_ca = nullptr, *d_cb = nullptr, *d_dl = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fv, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_alt, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, 12U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qp, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ga, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_gb, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ca, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cb, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, 12U), cudaSuccess);

    const std::uint32_t h_off = 0U;
    const std::uint8_t h_lc = 3U;
    const std::uint8_t h_fv = 1U;
    ASSERT_EQ(cudaMemcpy(d_off, &h_off, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &h_lc, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fv, &h_fv, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_l, logits_h, 12U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ga, &q_true[0], 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ca, &c_wrong[0], 4U, cudaMemcpyHostToDevice), cudaSuccess);

    double exp_grad[3] = {0.0, 0.0, 0.0};
    for (int m = 0; m < 2; ++m) {
        const std::uint8_t ak = alts[m];
        const float qm = q_prob[m];
        ASSERT_EQ(cudaMemcpy(d_alt, &ak, 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_qp, &qm, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_gb, &q_true[ak], 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_cb, &c_wrong[ak], 4U, cudaMemcpyHostToDevice), cudaSuccess);
        float base_g[3];
        for (int k = 0; k < 3; ++k) {
            base_g[k] = static_cast<float>(-pi[k] * (c_wrong[k] - mean_c));
        }
        ASSERT_EQ(cudaMemcpy(d_dl, base_g, 12U, cudaMemcpyHostToDevice), cudaSuccess);
        hydra3::v72::launch_v72_sparse_contrast_bwd(
            {1, 0, 1.0F, 1.0F, 0.0F},  // clip_residual = 0.0 => exact unbiased
            {d_off, d_lc, d_l, d_fv, d_alt, d_qp, d_ga, d_gb, d_ca, d_cb, d_dl},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        float out_g[3]{};
        ASSERT_EQ(cudaMemcpy(out_g, d_dl, 12U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int k = 0; k < 3; ++k) {
            exp_grad[k] += static_cast<double>(qm) * static_cast<double>(out_g[k]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        const double true_g =
            -static_cast<double>(pi[k]) * (static_cast<double>(q_true[k]) - mean_q);
        EXPECT_NEAR(exp_grad[k], true_g, 1.0e-5) << "action " << k;
    }
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_fv);
    (void)cudaFree(d_alt);
    (void)cudaFree(d_l);
    (void)cudaFree(d_qp);
    (void)cudaFree(d_ga);
    (void)cudaFree(d_gb);
    (void)cudaFree(d_ca);
    (void)cudaFree(d_cb);
    (void)cudaFree(d_dl);

    // 3. End-to-end Stage 2A PPO with Arena mode + DistQRank4 + Q-Boost + Clean Shaping + Forks!
    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_frontier_rl_smoke");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 6;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 3;
    cfg.alpha_q_start = 0.25F;
    cfg.alpha_q_end = 0.50F;
    cfg.alpha_q_warmup_gens = 1;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.use_q_boost = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.fork_audit_prob = 0.15F;
    cfg.fork_horizon = 4;
    cfg.fork_apply_dr_contrast = true;
    cfg.bc_transfer_to_ema = true;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 72540ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_GT(sum.fork_pairs_run, 0ULL);
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_fork_gap_slope));
    EXPECT_TRUE(std::isfinite(sum.last_q_mse));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, SemiMdpActRank4BootstrapPopulatesAllFourSeatsAndPreservesTerminal) {
    constexpr int T = 8;
    constexpr int B = 3;
    std::vector<std::uint8_t> h_act(T * B, 0U);
    std::vector<std::uint8_t> h_val(T * B, 1U);
    std::vector<float> h_rew4(T * B * 4, 0.0F);
    std::vector<std::uint8_t> h_td(T * B, 0U);
    std::vector<std::uint8_t> h_kd(T * B, 0U);
    std::vector<std::uint8_t> h_trk(T * B * 4, 0U);
    std::vector<float> h_ve(T * B, 0.0F);
    std::vector<float> h_boot(B * 16, 0.25F);
    std::vector<float> h_vrk4(T * B * 4, 0.25F);

    const float sharp[4][4] = {
        {0.80F, 0.12F, 0.05F, 0.03F},
        {0.10F, 0.65F, 0.15F, 0.10F},
        {0.07F, 0.15F, 0.60F, 0.18F},
        {0.03F, 0.08F, 0.20F, 0.69F},
    };
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < B; ++g) {
            const int s = t & 3;
            h_act[static_cast<std::size_t>(t * B + g)] = static_cast<std::uint8_t>(s);
            for (int r = 0; r < 4; ++r) {
                h_vrk4[static_cast<std::size_t>((t * B + g) * 4 + r)] = sharp[s][r];
            }
        }
    }
    // Lane 0: non-terminal truncated horizon (no kyoku end) -> t=0..3 get all 4 seats sharp!
    // Lane 1: terminates at t=4 with ranks {3, 2, 1, 0} -> t=0..4 must keep exact one-hot!
    h_td[4 * B + 1] = 1U;
    h_kd[4 * B + 1] = 1U;
    h_trk[(4 * B + 1) * 4 + 0] = 3U;
    h_trk[(4 * B + 1) * 4 + 1] = 2U;
    h_trk[(4 * B + 1) * 4 + 2] = 1U;
    h_trk[(4 * B + 1) * 4 + 3] = 0U;
    // Lane 2: kyoku ends on final step t=7 -> pre-kyoku v_rk4_act must NOT overwrite post-kyoku boot!
    h_kd[7 * B + 2] = 1U;
    for (std::size_t s = 0U; s < 4U; ++s) {
        h_boot[(2U * 4U + s) * 4U + 0U] = 0.50F;
        h_boot[(2U * 4U + s) * 4U + 1U] = 0.20F;
        h_boot[(2U * 4U + s) * 4U + 2U] = 0.20F;
        h_boot[(2U * 4U + s) * 4U + 3U] = 0.10F;
    }

    auto mk = [](const auto& v) {
        using T_el = typename std::decay_t<decltype(v)>::value_type;
        T_el* p = nullptr;
        EXPECT_EQ(cudaMalloc(&p, v.size() * sizeof(T_el)), cudaSuccess);
        EXPECT_EQ(
            cudaMemcpy(p, v.data(), v.size() * sizeof(T_el), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        return p;
    };
    auto* d_act = mk(h_act);
    auto* d_val = mk(h_val);
    auto* d_rew4 = mk(h_rew4);
    auto* d_td = mk(h_td);
    auto* d_kd = mk(h_kd);
    auto* d_trk = mk(h_trk);
    auto* d_ve = mk(h_ve);
    auto* d_boot = mk(h_boot);
    auto* d_vrk4 = mk(h_vrk4);
    float *d_adv = nullptr, *d_ret = nullptr, *d_rk4_out = nullptr;
    ASSERT_EQ(cudaMalloc(&d_adv, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4_out, T * B * 16U * sizeof(float)), cudaSuccess);

    hydra3::v72::launch_v72_gae_4seat_semimdp(
        {T, B, 0.995F, 0.95F, 8.5F, hydra3::v72::V72UtilityMode::ArenaPlackettLuce, false},
        {d_act,
         d_val,
         d_rew4,
         nullptr,
         d_td,
         d_kd,
         d_trk,
         d_ve,
         d_boot,
         nullptr,
         d_adv,
         d_ret,
         d_rk4_out,
         nullptr,
         nullptr,
         nullptr,
         d_vrk4},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> h_rk4_out(T * B * 16U);
    ASSERT_EQ(
        cudaMemcpy(
            h_rk4_out.data(),
            d_rk4_out,
            h_rk4_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    // Lane 0: non-terminal truncated horizon -> MUST preserve post-horizon h_boot (0.25 uniform),
    //         NEVER clobbered by earlier in-horizon v_rk4_act[t_last] (which caused zero TD error)!
    for (std::size_t rel = 0U; rel < 4U; ++rel) {
        for (std::size_t r = 0U; r < 4U; ++r) {
            EXPECT_NEAR(h_rk4_out[(0U * B + 0U) * 16U + rel * 4U + r], 0.25F, 1.0e-6F);
        }
    }
    // Lane 1, t=0 (act=0): exact terminal one-hot ranks {3, 2, 1, 0}!
    for (std::size_t rel = 0U; rel < 4U; ++rel) {
        const std::size_t expected_r = 3U - rel;
        for (std::size_t r = 0U; r < 4U; ++r) {
            EXPECT_NEAR(
                h_rk4_out[(0U * B + 1U) * 16U + rel * 4U + r],
                (r == expected_r) ? 1.0F : 0.0F,
                1.0e-6F
            );
        }
    }
    // Lane 2, t=0: post-kyoku boot [0.50, 0.20, 0.20, 0.10] preserved untouched!
    for (std::size_t rel = 0U; rel < 4U; ++rel) {
        EXPECT_NEAR(h_rk4_out[(0U * B + 2U) * 16U + rel * 4U + 0U], 0.50F, 1.0e-6F);
    }

    (void)cudaFree(d_act);
    (void)cudaFree(d_val);
    (void)cudaFree(d_rew4);
    (void)cudaFree(d_td);
    (void)cudaFree(d_kd);
    (void)cudaFree(d_trk);
    (void)cudaFree(d_ve);
    (void)cudaFree(d_boot);
    (void)cudaFree(d_vrk4);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_ret);
    (void)cudaFree(d_rk4_out);
}

TEST(V72Rl, UnshackledBcDecayToZeroNashPgRefResetAndMixedSelfLeague) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_unshackled");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 2;
    cfg.actor_anchor_wd = 0.0F;
    cfg.kl_ema_beta = 0.04F;
    cfg.kl_bc_beta = 0.01F;
    cfg.bc_transfer_max = 1.0F;
    cfg.kl_bc_decay_gens = 2;
    cfg.ema_beta = 0.94F;
    cfg.ref_reset_every = 2;
    cfg.ent_scale = 2.0F;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.use_q_boost = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.league_ckpts = {"__self__", "__synthetic__"};
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 72541ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_NEAR(sum.last_eff_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_q_mse));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, PureZeroRlFromScratchSkipsBcAnchorAndEmitsRichTelemetry) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_pure_zero");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 6;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 3;
    cfg.actor_lr = 2.0e-4F;
    cfg.critic_lr = 2.0e-4F;
    cfg.lr_warmup_gens = 2;
    cfg.lr_min_ratio = 0.1F;
    cfg.actor_anchor_wd = 0.0F;
    cfg.kl_ema_beta = 0.04F;
    cfg.kl_bc_beta = 0.0F;
    cfg.ent_scale = 3.0F;
    cfg.ent_scale_end = 1.0F;
    cfg.ema_beta = 0.94F;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.use_q_boost = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.fork_audit_prob = 0.10F;
    cfg.fork_horizon = 4;
    cfg.fork_apply_dr_contrast = true;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.seed = 72542ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_FALSE(sum.bc_anchor_allocated);
    EXPECT_EQ(sum.nonfinite_steps, 0ULL);
    EXPECT_NEAR(sum.last_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_NEAR(sum.last_eff_kl_bc, 0.0F, 1.0e-6F);
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_clip_frac));
    EXPECT_TRUE(std::isfinite(sum.last_actor_grad_norm));
    EXPECT_TRUE(std::isfinite(sum.last_critic_grad_norm));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/metrics.jsonl"));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, MidEvalHandshakeSavesSnapshotAndResumesCleanly) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_mid_eval");
    cfg.arch = "fast12m";
    cfg.gens = 2;
    cfg.games = 16;
    cfg.horizon = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 2;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dist_q_rank4 = true;
    cfg.score_shaping_weight = 0.0F;
    cfg.log_every = 1;
    cfg.save_every = 0;
    cfg.eval_every = 1;
    cfg.seed = 72549ULL;

    std::filesystem::remove_all(cfg.out_dir);
    bool saw_req = false;
    bool saw_ckpt = false;
    std::atomic<bool> stop_watcher{false};
    std::thread watcher([&]() {
        const std::filesystem::path eval_dir = std::filesystem::path(cfg.out_dir) / "evals";
        const std::filesystem::path req_path = eval_dir / ".eval_req_gen0001";
        const std::filesystem::path done_path = eval_dir / ".eval_done_gen0001";
        const std::filesystem::path ckpt_path =
            std::filesystem::path(cfg.out_dir) / "actor.ema.gen0001.safetensors";
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(600);
        while (!stop_watcher.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
            if (std::filesystem::exists(req_path)) {
                saw_req = true;
                saw_ckpt = std::filesystem::exists(ckpt_path) &&
                    (std::filesystem::file_size(ckpt_path) > 1024U);
                std::ofstream f(done_path, std::ios::trunc);
                f << "ok\n";
                f.flush();
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });

    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    stop_watcher.store(true, std::memory_order_release);
    watcher.join();
    EXPECT_TRUE(saw_req);
    EXPECT_TRUE(saw_ckpt);
    EXPECT_EQ(sum.gens_done, 2);
    EXPECT_EQ(sum.nonfinite_steps, 0ULL);
    std::filesystem::remove_all(cfg.out_dir);
}
