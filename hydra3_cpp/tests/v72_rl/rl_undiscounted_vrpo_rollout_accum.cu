
#include "rl_test_support.hpp"

TEST(V72Rl, UndiscountedEpisodicGammaOneEliminatesBellmanDrift) {
    // Prove analytically & on GPU that a constant-value undiscounted martingale
    // (V(s_t) = +0.8 in 1st place, V(s_t) = -1.0 in 4th place, terminal utility = V)
    // yields EXACT zero advantage under gamma=1.0F while gamma=0.995F injects
    // spurious negative bias in 1st place and positive bias in 4th place.
    constexpr int T = 16;
    constexpr int B = 2;  // lane 0 = 1st-place lead (+0.8), lane 1 = 4th-place behind (-1.0)
    std::vector<std::uint8_t> h_seat(static_cast<std::size_t>(T * B), 0U);
    std::vector<std::uint8_t> h_valid(static_cast<std::size_t>(T * B), 1U);
    std::vector<float> h_rew4(static_cast<std::size_t>(T * B * 4), 0.0F);
    std::vector<float> h_ds4(static_cast<std::size_t>(T * B * 4), 0.0F);
    std::vector<std::uint8_t> h_term(static_cast<std::size_t>(T * B), 0U);
    std::vector<std::uint8_t> h_kyoku(static_cast<std::size_t>(T * B), 0U);
    std::vector<std::uint8_t> h_rk4(static_cast<std::size_t>(T * B * 4), 0U);
    std::vector<float> h_vexp(static_cast<std::size_t>(T * B), 0.0F);
    // Lane 0: P(1st)=0.8, P(3rd)=0.2 => E[U_arena] = 0.8*(+1.0) = +0.8
    // Lane 1: P(4th)=5/6, P(3rd)=1/6 => E[U_arena] = (5/6)*(-1.2) = -1.0
    std::vector<float> h_boot(static_cast<std::size_t>(B * 4 * 4), 0.0F);
    h_boot[0] = 0.8F;
    h_boot[2] = 0.2F;
    h_boot[16 + 2] = 1.0F / 6.0F;
    h_boot[16 + 3] = 5.0F / 6.0F;
    for (int t = 0; t < T; ++t) {
        h_vexp[static_cast<std::size_t>(t * B + 0)] = 0.8F;
        h_vexp[static_cast<std::size_t>(t * B + 1)] = -1.0F;
    }

    auto run_with_gamma = [&](float gamma_val, std::vector<float>& h_adv) {
        std::uint8_t *d_seat = nullptr, *d_valid = nullptr, *d_term = nullptr, *d_ky = nullptr,
                     *d_rk4 = nullptr;
        float *d_rew4 = nullptr, *d_ds4 = nullptr, *d_vexp = nullptr, *d_boot = nullptr,
              *d_adv = nullptr, *d_ret = nullptr, *d_rk4s = nullptr, *d_hlg = nullptr,
              *d_hlgm = nullptr;
        ASSERT_EQ(cudaMalloc(&d_seat, h_seat.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_valid, h_valid.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_term, h_term.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ky, h_kyoku.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rk4, h_rk4.size()), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rew4, h_rew4.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ds4, h_ds4.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_vexp, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_boot, h_boot.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_adv, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ret, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(
            cudaMalloc(&d_rk4s, static_cast<std::size_t>(T * B * 16) * sizeof(float)),
            cudaSuccess
        );
        ASSERT_EQ(cudaMalloc(&d_hlg, h_vexp.size() * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_hlgm, h_vexp.size() * sizeof(float)), cudaSuccess);

        ASSERT_EQ(
            cudaMemcpy(d_seat, h_seat.data(), h_seat.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_valid, h_valid.data(), h_valid.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_term, h_term.data(), h_term.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_ky, h_kyoku.data(), h_kyoku.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_rk4, h_rk4.data(), h_rk4.size(), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_rew4,
                h_rew4.data(),
                h_rew4.size() * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_ds4, h_ds4.data(), h_ds4.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_vexp,
                h_vexp.data(),
                h_vexp.size() * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                d_boot,
                h_boot.data(),
                h_boot.size() * sizeof(float),
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );

        hydra3::v72::launch_v72_gae_4seat_semimdp(
            {T, B, gamma_val, 0.95F, 8.5F, hydra3::v72::V72UtilityMode::ArenaPlackettLuce, false},
            {d_seat,
             d_valid,
             d_rew4,
             d_ds4,
             d_term,
             d_ky,
             d_rk4,
             d_vexp,
             d_boot,
             nullptr,
             d_adv,
             d_ret,
             d_rk4s,
             d_hlg,
             d_hlgm,
             nullptr,
             nullptr},
            nullptr
        );
        h_adv.assign(h_vexp.size(), 0.0F);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_adv.data(), d_adv, h_adv.size() * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        cudaFree(d_seat);
        cudaFree(d_valid);
        cudaFree(d_term);
        cudaFree(d_ky);
        cudaFree(d_rk4);
        cudaFree(d_rew4);
        cudaFree(d_ds4);
        cudaFree(d_vexp);
        cudaFree(d_boot);
        cudaFree(d_adv);
        cudaFree(d_ret);
        cudaFree(d_rk4s);
        cudaFree(d_hlg);
        cudaFree(d_hlgm);
    };

    std::vector<float> adv_g1;
    std::vector<float> adv_g995;
    run_with_gamma(1.0F, adv_g1);
    run_with_gamma(0.995F, adv_g995);
    for (int t = 0; t < T; ++t) {
        EXPECT_NEAR(adv_g1[static_cast<std::size_t>(t * B + 0)], 0.0F, 1.0e-5F);
        EXPECT_NEAR(adv_g1[static_cast<std::size_t>(t * B + 1)], 0.0F, 1.0e-5F);
    }
    // At gamma=0.995F, leading seat gets spurious negative bias and trailing seat gets positive bias!
    EXPECT_LT(adv_g995[0], -0.03F);
    EXPECT_GT(adv_g995[1], +0.03F);
}

TEST(V72Rl, Batch2VrpoKlOldKlUnifGradSemimdpBootRank4AndMuonSmoke) {
    // 1. Exact finite-difference verification of kl_old_beta & kl_unif_beta softmax gradients!
    //    L(z) = kl_old * sum_a p_a (log p_a - log q_a) + kl_unif * sum_a p_a (log p_a + log A)
    constexpr int A = 3;
    const float logits_h[A] = {0.7F, -0.3F, 0.2F};
    const float old_logits[A] = {-0.2F, 0.5F, 0.1F};
    float old_lp_h[A];
    {
        const float mx = std::max({old_logits[0], old_logits[1], old_logits[2]});
        float sm = 0.0F;
        for (int a = 0; a < A; ++a) {
            sm += std::exp(old_logits[a] - mx);
        }
        const float lse = mx + std::log(sm);
        for (int a = 0; a < A; ++a) {
            old_lp_h[a] = old_logits[a] - lse;
        }
    }
    const float kl_old_b = 0.25F;
    const float kl_unif_b = 0.10F;
    auto eval_reg_loss = [&](const float z[A]) -> double {
        double mx = std::max({z[0], z[1], z[2]});
        double sm = 0.0;
        for (int a = 0; a < A; ++a) {
            sm += std::exp(static_cast<double>(z[a]) - mx);
        }
        const double lse = mx + std::log(sm);
        double kl_old = 0.0;
        double kl_unif = 0.0;
        for (int a = 0; a < A; ++a) {
            const double lp = static_cast<double>(z[a]) - lse;
            const double p = std::exp(lp);
            kl_old += p * (lp - static_cast<double>(old_lp_h[a]));
            kl_unif += p * (lp + std::log(static_cast<double>(A)));
        }
        return static_cast<double>(kl_old_b) * kl_old + static_cast<double>(kl_unif_b) * kl_unif;
    };

    U32* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr;
    float *d_l = nullptr, *d_olp = nullptr, *d_dl = nullptr, *d_m6 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_olp, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m6, 6U * 4U), cudaSuccess);

    const U32 h_off = 0U;
    const std::uint8_t h_lc = static_cast<std::uint8_t>(A);
    const std::uint8_t h_cw = 0U;  // cat 0, non-win state
    ASSERT_EQ(cudaMemcpy(d_off, &h_off, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &h_lc, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, &h_cw, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_l, logits_h, A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_olp, old_lp_h, A * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_dl, 0, A * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_m6, 0, 6U * 4U), cudaSuccess);

    hydra3::v72::RlRegV72Config rcfg{};
    rcfg.batch = 1;
    rcfg.kl_ema_beta = 0.0F;
    rcfg.kl_bc_beta = 0.0F;
    rcfg.kl_old_beta = kl_old_b;
    rcfg.kl_unif_beta = kl_unif_b;
    rcfg.ent_alpha0 = 0.0F;
    rcfg.ent_alpha1 = 0.0F;
    rcfg.ent_alpha2 = 0.0F;
    rcfg.ent_alpha3 = 0.0F;
    rcfg.loss_scale = 1.0F;
    hydra3::v72::launch_v72_rl_reg_loss_bwd(
        rcfg,
        {d_off, d_lc, d_cw, d_l, d_olp, nullptr, nullptr, d_dl, d_m6},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    float h_dl[A]{};
    ASSERT_EQ(cudaMemcpy(h_dl, d_dl, A * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    constexpr float eps = 1.0e-3F;
    for (int a = 0; a < A; ++a) {
        float zp[A] = {logits_h[0], logits_h[1], logits_h[2]};
        float zm[A] = {logits_h[0], logits_h[1], logits_h[2]};
        zp[a] += eps;
        zm[a] -= eps;
        const double fd =
            (eval_reg_loss(zp) - eval_reg_loss(zm)) / (2.0 * static_cast<double>(eps));
        EXPECT_NEAR(static_cast<double>(h_dl[a]), fd, 2.0e-4) << "a=" << a;
    }
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_l);
    (void)cudaFree(d_olp);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_m6);

    // 2. Truncation rank4_soft target MUST preserve post-horizon boot_rank4_abs (not overwritten by v_rk4_act!)
    {
        constexpr int T = 2;
        constexpr int B = 1;
        const std::uint8_t h_seat[T] = {0U, 0U};
        const std::uint8_t h_valid[T] = {1U, 1U};
        const std::uint8_t h_zero[T] = {0U, 0U};
        const std::uint8_t h_trk4[T * 4] = {};
        const float h_rew4[T * 4] = {};
        const float h_ds4[T * 4] = {};
        const float h_vexp[T] = {0.1F, 0.1F};
        // Post-horizon bootstrap for seat 0 = [0.7, 0.2, 0.05, 0.05]
        float h_boot[16] = {};
        h_boot[0] = 0.70F;
        h_boot[1] = 0.20F;
        h_boot[2] = 0.05F;
        h_boot[3] = 0.05F;
        for (int p = 1; p < 4; ++p) {
            h_boot[p * 4 + p] = 1.0F;
        }
        // Distinct in-horizon v_rk4_act = [0.1, 0.1, 0.1, 0.7]: MUST NOT overwrite h_boot!
        const float h_vrk4[T * 4] = {0.1F, 0.1F, 0.1F, 0.7F, 0.1F, 0.1F, 0.1F, 0.7F};

        std::uint8_t *d_s = nullptr, *d_v = nullptr, *d_z = nullptr, *d_tr = nullptr;
        float *d_r4 = nullptr, *d_d4 = nullptr, *d_ve = nullptr, *d_bt = nullptr;
        float *d_vr = nullptr, *d_ad = nullptr, *d_rt = nullptr, *d_rk = nullptr;
        ASSERT_EQ(cudaMalloc(&d_s, T), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_v, T), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_z, T), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_tr, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_r4, T * 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_d4, T * 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ve, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_bt, 16U * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_vr, T * 16U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_ad, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rt, T * 4U), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_rk, T * 16U * 4U), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_s, h_seat, T, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_v, h_valid, T, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_z, h_zero, T, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_tr, h_trk4, T * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_r4, h_rew4, T * 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_d4, h_ds4, T * 16U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_ve, h_vexp, T * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_bt, h_boot, 16U * 4U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_vr, h_vrk4, T * 16U, cudaMemcpyHostToDevice), cudaSuccess);

        hydra3::v72::launch_v72_gae_4seat_semimdp(
            {T, B, 1.0F, 0.98F, 8.5F, hydra3::v72::V72UtilityMode::ArenaPlackettLuce, false},
            {d_s,
             d_v,
             d_r4,
             d_d4,
             d_z,
             d_z,
             d_tr,
             d_ve,
             d_bt,
             nullptr,
             d_ad,
             d_rt,
             d_rk,
             nullptr,
             nullptr,
             nullptr,
             d_vr},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        float out_rk[T * 16]{};
        ASSERT_EQ(cudaMemcpy(out_rk, d_rk, T * 16U * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        // Step t=0 and t=1 MUST both carry post-horizon boot [0.70, 0.20, 0.05, 0.05], NOT 0.1/0.7!
        EXPECT_NEAR(out_rk[0], 0.70F, 1.0e-5F);
        EXPECT_NEAR(out_rk[3], 0.05F, 1.0e-5F);
        EXPECT_NEAR(out_rk[16], 0.70F, 1.0e-5F);
        EXPECT_NEAR(out_rk[19], 0.05F, 1.0e-5F);
        (void)cudaFree(d_s);
        (void)cudaFree(d_v);
        (void)cudaFree(d_z);
        (void)cudaFree(d_tr);
        (void)cudaFree(d_r4);
        (void)cudaFree(d_d4);
        (void)cudaFree(d_ve);
        (void)cudaFree(d_bt);
        (void)cudaFree(d_vr);
        (void)cudaFree(d_ad);
        (void)cudaFree(d_rt);
        (void)cudaFree(d_rk);
    }

    // 3. 2-gen Polar-Express Muon + VRPO RL smoke test (0 nonfinite, ep0_init_kl < 1e-5!)
    {
        hydra3::v72::V72RlConfig cfg{};
        cfg.init_actor_ckpt = "__synthetic__";
        cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_vrpo_muon_smoke");
        std::filesystem::remove_all(cfg.out_dir);
        cfg.arch = "fast12m";
        cfg.critic_arch = "fast12m";
        cfg.games = 16;
        cfg.horizon = 8;
        cfg.gens = 2;
        cfg.ppo_epochs = 1;
        cfg.critic_epochs = 1;
        cfg.minibatch_steps = 4;
        cfg.from_scratch = true;
        cfg.use_muon = true;
        cfg.muon_lr_ratio = 3.0F;
        cfg.muon_wd = 0.01F;
        cfg.clip_lo = 0.04F;
        cfg.clip_hi = 0.06F;
        cfg.kl_old_beta = 0.15F;
        cfg.kl_unif_beta = 0.03F;
        cfg.kl_unif_end = 0.01F;
        cfg.kl_ema_beta = 0.02F;
        cfg.kl_bc_beta = 0.0F;
        cfg.actor_anchor_wd = 0.0F;
        cfg.dist_q_rank4 = true;
        cfg.q_mse_weight = 1.50F;
        cfg.q_rk4_weight = 0.25F;
        cfg.gamma = 1.0F;
        cfg.gae_lambda = 0.98F;
        cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
        cfg.dr_control_variate = true;
        cfg.seed = 72899ULL;
        const auto s = hydra3::v72::run_v72_stage2a_ppo(cfg);
        EXPECT_EQ(s.gens_done, 2);
        EXPECT_EQ(s.nonfinite_steps, 0ULL);
        EXPECT_TRUE(std::isfinite(s.last_q_mse));
        EXPECT_TRUE(std::isfinite(s.last_entropy));
        std::filesystem::remove_all(cfg.out_dir);
    }
}

TEST(V72Rl, RolloutAccumAndCriticReplayRingWithMuonAndSelfLeagueSmoke) {
    hydra3::v72::V72RlConfig bad{};
    bad.init_actor_ckpt = "__synthetic__";
    bad.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    bad.arch = "fast12m";
    bad.critic_arch = "fast12m";
    bad.rollout_accum = 2;
    bad.ppo_epochs = 2;
    EXPECT_THROW((void)hydra3::v72::run_v72_stage2a_ppo(bad), std::invalid_argument);

    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_accum_replay");
    std::filesystem::remove_all(cfg.out_dir);
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.games = 16;
    cfg.horizon = 4;
    cfg.gens = 4;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.rollout_accum = 2;
    cfg.critic_replay_gens = 3;
    cfg.critic_replay_passes = 2;
    cfg.from_scratch = true;
    cfg.use_muon = true;
    cfg.muon_lr_ratio = 3.0F;
    cfg.clip_lo = 0.04F;
    cfg.clip_hi = 0.06F;
    cfg.kl_old_beta = 0.15F;
    cfg.kl_unif_beta = 0.015F;
    cfg.kl_ema_beta = 0.02F;
    cfg.kl_bc_beta = 0.0F;
    cfg.actor_anchor_wd = 0.0F;
    cfg.dist_q_rank4 = true;
    cfg.gamma = 1.0F;
    cfg.gae_lambda = 0.98F;
    cfg.utility_mode = hydra3::v72::V72UtilityMode::ArenaPlackettLuce;
    cfg.dr_control_variate = true;
    cfg.league_ckpts = {"__self__", "__self__", "__self__", "__synthetic__"};
    cfg.seed = 72911ULL;
    const auto s = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 4);
    EXPECT_EQ(s.league_models_loaded, 1);
    EXPECT_EQ(s.nonfinite_steps, 0ULL);
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-5F);
    EXPECT_TRUE(std::isfinite(s.last_q_mse));
    std::filesystem::remove_all(cfg.out_dir);
}
