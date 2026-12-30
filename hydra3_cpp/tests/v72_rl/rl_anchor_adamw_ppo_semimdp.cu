#include "rl_test_support.hpp"

static double cpu_reg_loss(
    const std::vector<double>& logits,
    const std::vector<double>& ema_lp,
    const std::vector<double>& bc_lp,
    double kl_ema_b,
    double kl_bc_b,
    double ent_w
) {
    double mx = logits[0];
    for (double x : logits) {
        mx = std::max(mx, x);
    }
    double se = 0.0;
    for (double x : logits) {
        se += std::exp(x - mx);
    }
    const double lz = mx + std::log(se);
    double loss = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double lp = logits[i] - lz;
        const double p = std::exp(lp);
        loss += kl_ema_b * p * (lp - ema_lp[i]);
        loss += kl_bc_b * p * (lp - bc_lp[i]);
        loss += ent_w * p * lp;
    }
    return loss;
}

TEST(V72Rl, DualAnchorRevKlAndWinMaskedEntropyExactGradcheck) {
    constexpr int B = 4;
    const std::vector<std::uint8_t> lc = {6U, 10U, 5U, 1U};
    const std::vector<U32> offs = {0U, 6U, 16U, 21U};
    constexpr int TC = 22;
    // Decision 0: cat=0 discard; Decision 1: cat=1 win_legal (bit7=1 -> ent_w=0!); Decision 2: cat=2 meld; Decision 3: lc=1
    const std::vector<std::uint8_t> cat_win = {0U, 0x81U, 2U, 3U};

    std::mt19937 rng(7242);
    std::normal_distribution<float> nd(0.0F, 0.8F);
    std::vector<float> logits(TC), ema_lp(TC), bc_lp(TC);
    for (std::size_t g = 0U; g < static_cast<std::size_t>(B); ++g) {
        const std::size_t off = static_cast<std::size_t>(offs[g]);
        const std::size_t n = static_cast<std::size_t>(lc[g]);
        double se_e = 0.0, se_b = 0.0;
        std::vector<double> re(n), rb(n);
        for (std::size_t a = 0U; a < n; ++a) {
            logits[off + a] = nd(rng);
            re[a] = nd(rng);
            rb[a] = nd(rng);
            se_e += std::exp(re[a]);
            se_b += std::exp(rb[a]);
        }
        for (std::size_t a = 0U; a < n; ++a) {
            ema_lp[off + a] = static_cast<float>(re[a] - std::log(se_e));
            bc_lp[off + a] = static_cast<float>(rb[a] - std::log(se_b));
        }
    }

    U32* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr;
    float *d_l = nullptr, *d_ema = nullptr, *d_bc = nullptr, *d_dl = nullptr, *d_m6 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, B * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ema, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_bc, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m6, 6 * sizeof(float)), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(d_off, offs.data(), B * sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, cat_win.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_l, logits.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_ema, ema_lp.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_bc, bc_lp.data(), TC * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(d_dl, 0, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_m6, 0, 6 * sizeof(float)), cudaSuccess);

    hydra3::v72::RlRegV72Config cfg{};
    cfg.batch = B;
    cfg.kl_ema_beta = 0.25F;
    cfg.kl_bc_beta = 0.10F;
    cfg.ent_alpha0 = 0.05F;
    cfg.ent_alpha1 = 0.04F;
    cfg.ent_alpha2 = 0.08F;
    cfg.ent_alpha3 = 0.02F;
    cfg.loss_scale = 0.5F;
    hydra3::v72::launch_v72_rl_reg_loss_bwd(
        cfg,
        {d_off, d_lc, d_cw, d_l, d_ema, d_ema, d_bc, d_dl, d_m6},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_dl(TC);
    ASSERT_EQ(
        cudaMemcpy(h_dl.data(), d_dl, TC * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    const double eps = 1.0e-5;
    for (std::size_t g = 0U; g < static_cast<std::size_t>(B); ++g) {
        const std::size_t off = static_cast<std::size_t>(offs[g]);
        const std::size_t n = static_cast<std::size_t>(lc[g]);
        if (n <= 1U) {
            EXPECT_FLOAT_EQ(h_dl[off], 0.0F);
            continue;
        }
        const bool win = (cat_win[g] & 0x80U) != 0U;
        const int cat = static_cast<int>(cat_win[g] & 3U);
        const double ew =
            win ? 0.0 : (cat == 0 ? 0.05 : (cat == 1 ? 0.04 : (cat == 2 ? 0.08 : 0.02)));
        std::vector<double> ld(n), ed(n), bd(n);
        for (std::size_t a = 0U; a < n; ++a) {
            ld[a] = logits[off + a];
            ed[a] = ema_lp[off + a];
            bd[a] = bc_lp[off + a];
        }
        for (std::size_t a = 0U; a < n; ++a) {
            const double orig = ld[a];
            ld[a] = orig + eps;
            const double fp = cpu_reg_loss(ld, ed, bd, 0.25, 0.10, ew);
            ld[a] = orig - eps;
            const double fm = cpu_reg_loss(ld, ed, bd, 0.25, 0.10, ew);
            ld[a] = orig;
            const double fd = ((fp - fm) / (2.0 * eps)) * 0.5;
            EXPECT_NEAR(static_cast<double>(h_dl[off + a]), fd, 1.5e-5);
        }
    }

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_l);
    (void)cudaFree(d_ema);
    (void)cudaFree(d_bc);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_m6);
}

TEST(V72Rl, CautiousAdamWAnchorWeightDecayAndNonfiniteSkip) {
    constexpr std::size_t N = 16U;
    std::vector<float> w(N, 1.0F);
    std::vector<float> anc(N, 0.5F);
    std::vector<float> g(N, 0.0F);  // zero grad -> only anchor WD pulls w toward anc!
    std::vector<float> m(N, 0.0F), v(N, 0.0F);
    float *dw = nullptr, *danc = nullptr, *dg = nullptr, *dm = nullptr, *dv = nullptr;
    __nv_bfloat16* dbf = nullptr;
    U32* dnf = nullptr;
    ASSERT_EQ(cudaMalloc(&dw, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dbf, N * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&danc, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dg, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dm, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dv, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dnf, sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dw, w.data(), N * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(danc, anc.data(), N * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(dg, g.data(), N * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(dm, 0, N * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(dv, 0, N * 4U), cudaSuccess);
    U32 nf0 = 0U;
    ASSERT_EQ(cudaMemcpy(dnf, &nf0, sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);

    hydra3::v72::RlAdamWAnchorConfig cfg{};
    cfg.numel = N;
    cfg.lr = 0.1F;
    cfg.anchor_wd = 0.5F;
    cfg.max_grad_norm = 0.0F;
    hydra3::v72::launch_v72_rl_cautious_adamw_anchor(
        cfg,
        {dw, dbf, danc, dm, dv, dg, nullptr, dnf},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(w.data(), dw, N * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    // Expected: 1.0 - 0.1 * 0.5 * (1.0 - 0.5) = 0.975
    for (float val : w) {
        EXPECT_NEAR(val, 0.975F, 1.0e-6F);
    }

    // Nonfinite skip check
    U32 nf1 = 1U;
    ASSERT_EQ(cudaMemcpy(dnf, &nf1, sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    hydra3::v72::launch_v72_rl_cautious_adamw_anchor(
        cfg,
        {dw, dbf, danc, dm, dv, dg, nullptr, dnf},
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(w.data(), dw, N * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    for (float val : w) {
        EXPECT_NEAR(val, 0.975F, 1.0e-6F);
    }

    (void)cudaFree(dw);
    (void)cudaFree(dbf);
    (void)cudaFree(danc);
    (void)cudaFree(dg);
    (void)cudaFree(dm);
    (void)cudaFree(dv);
    (void)cudaFree(dnf);
}

TEST(V72Rl, EndToEndStage2aPpoSmokeZeroEp0InitKlAndCheckpoints) {
    hydra3::v72::V72RlConfig cfg{};
    cfg.init_actor_ckpt = "__synthetic__";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_smoke");
    cfg.arch = "fast12m";
    cfg.gens = 3;
    cfg.games = 32;
    cfg.horizon = 8;
    cfg.ppo_epochs = 2;
    cfg.critic_epochs = 2;
    cfg.minibatch_steps = 4;
    cfg.alpha_q_start = 0.0F;
    cfg.alpha_q_end = 0.50F;
    cfg.alpha_q_warmup_gens = 2;
    cfg.log_every = 1;
    cfg.save_every = 3;
    cfg.seed = 72999ULL;

    std::filesystem::remove_all(cfg.out_dir);
    const auto sum = hydra3::v72::run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(sum.gens_done, 3);
    EXPECT_EQ(sum.total_decisions, 3ULL * 32ULL * 8ULL);
    // Gate 0E / Gate 2A hard invariant: exact zero KL before first optimizer update
    EXPECT_LT(sum.max_ep0_init_kl, 1.0e-6F);
    EXPECT_TRUE(std::isfinite(sum.last_kl_ema));
    EXPECT_TRUE(std::isfinite(sum.last_kl_bc));
    EXPECT_TRUE(std::isfinite(sum.last_q_mse));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/actor.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(cfg.out_dir + "/privq.ema.safetensors"));
    std::filesystem::remove_all(cfg.out_dir);
}

TEST(V72Rl, CritiqueB1B2SemiMdpPassiveDealInAndTruncationBootstrap) {
    // Lane 0: boot seat0=[1,0,0,0] (u=+1.0), seat2=[0,0,0,1] (u=-8.5/6)
    // Lane 1: boot seat0=[0,0,1,0] (u=0.0) -> proves passive deal-in (-0.8) makes seat0 return NEGATIVE!
    constexpr int T = 4;
    constexpr int B = 2;
    const std::vector<std::uint8_t> actor_seat = {
        0U,
        0U,  // t=0: seat 0 acts
        1U,
        1U,  // t=1: seat 1 acts and deals in (seat 0 passively loses -0.8 / -8000 pts, kyoku ends!)
        0U,
        0U,  // t=2: seat 0 acts in kyoku 2 (truncated before end!)
        2U,
        2U,  // t=3: seat 2 acts in kyoku 2
    };
    const std::vector<std::uint8_t> valid(static_cast<std::size_t>(T * B), 1U);
    const std::vector<std::uint8_t> term_done(static_cast<std::size_t>(T * B), 0U);
    const std::vector<std::uint8_t> kyoku_done = {
        0U,
        0U,
        1U,
        1U,  // kyoku 1 completes at t=1!
        0U,
        0U,
        0U,
        0U,
    };
    std::vector<float> rewards4(static_cast<std::size_t>(T * B * 4), 0.0F);
    std::vector<float> ds4_pts(static_cast<std::size_t>(T * B * 4), 0.0F);
    for (int g = 0; g < B; ++g) {
        const std::size_t base =
            (1U * static_cast<std::size_t>(B) + static_cast<std::size_t>(g)) * 4U;
        rewards4[base + 0U] = -0.8F;
        rewards4[base + 1U] = -0.4F;
        rewards4[base + 2U] = 1.2F;
        ds4_pts[base + 0U] = -8000.0F;
        ds4_pts[base + 1U] = -4000.0F;
        ds4_pts[base + 2U] = 12000.0F;
        // Kyoku 2 (truncated) has riichi stick -1000 for seat 0 at t=2; MUST be masked out!
        const std::size_t b2 =
            (2U * static_cast<std::size_t>(B) + static_cast<std::size_t>(g)) * 4U;
        ds4_pts[b2 + 0U] = -1000.0F;
    }
    const std::vector<float> v_exp = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.2F,
        0.2F,
        0.1F,
        0.1F,
    };
    std::vector<float> boot_rank4(static_cast<std::size_t>(B * 16), 0.25F);
    // Lane 0: seat 0 = 1st (+1.0), seat 1 = 2nd (+0.5), seat 2 = 4th (-8.5/6), seat 3 = 3rd (0.0)
    boot_rank4[0] = 1.0F;
    boot_rank4[1] = 0.0F;
    boot_rank4[2] = 0.0F;
    boot_rank4[3] = 0.0F;
    boot_rank4[4] = 0.0F;
    boot_rank4[5] = 1.0F;
    boot_rank4[6] = 0.0F;
    boot_rank4[7] = 0.0F;
    boot_rank4[8] = 0.0F;
    boot_rank4[9] = 0.0F;
    boot_rank4[10] = 0.0F;
    boot_rank4[11] = 1.0F;
    boot_rank4[12] = 0.0F;
    boot_rank4[13] = 0.0F;
    boot_rank4[14] = 1.0F;
    boot_rank4[15] = 0.0F;
    // Lane 1: seat 0 = 3rd (0.0)
    boot_rank4[16] = 0.0F;
    boot_rank4[17] = 0.0F;
    boot_rank4[18] = 1.0F;
    boot_rank4[19] = 0.0F;

    std::uint8_t *d_act = nullptr, *d_val = nullptr, *d_td = nullptr, *d_kd = nullptr;
    float *d_r4 = nullptr, *d_ds4 = nullptr, *d_ve = nullptr, *d_boot = nullptr;
    float *d_adv = nullptr, *d_ret = nullptr, *d_rk4 = nullptr, *d_hlg = nullptr, *d_hlgm = nullptr;
    ASSERT_EQ(cudaMalloc(&d_act, actor_seat.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_val, valid.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_td, term_done.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_kd, kyoku_done.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_r4, rewards4.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ds4, ds4_pts.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ve, v_exp.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_boot, boot_rank4.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rk4, static_cast<std::size_t>(T * B * 16) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlgm, static_cast<std::size_t>(T * B) * 4U), cudaSuccess);

    ASSERT_EQ(
        cudaMemcpy(d_act, actor_seat.data(), actor_seat.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_val, valid.data(), valid.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_td, term_done.data(), term_done.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_kd, kyoku_done.data(), kyoku_done.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_r4, rewards4.data(), rewards4.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_ds4, ds4_pts.data(), ds4_pts.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_ve, v_exp.data(), v_exp.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_boot, boot_rank4.data(), boot_rank4.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );

    hydra3::v72::RlSeatGaeV72Config gcfg{};
    gcfg.horizon = T;
    gcfg.games = B;
    gcfg.gamma = 1.0F;
    gcfg.gae_lambda = 1.0F;
    gcfg.uma_lambda = 8.5F;
    hydra3::v72::RlSeatGaeV72Views gv{};
    gv.actor_seat_tb = d_act;
    gv.valid_tb = d_val;
    gv.rewards4_tb = d_r4;
    gv.ds4_pts_tb = d_ds4;
    gv.term_done_tb = d_td;
    gv.kyoku_done_tb = d_kd;
    gv.v_exp_tb = d_ve;
    gv.boot_rank4_abs_b = d_boot;
    gv.adv_out_tb = d_adv;
    gv.ret_out_tb = d_ret;
    gv.rank4_soft_out_tb = d_rk4;
    gv.hlgauss_pts_out_tb = d_hlg;
    gv.hlgauss_mask_out_tb = d_hlgm;
    hydra3::v72::launch_v72_gae_4seat_semimdp(gcfg, gv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_ret(T * B), h_hlg(T * B), h_hlgm(T * B), h_rk4(T * B * 16);
    ASSERT_EQ(
        cudaMemcpy(h_ret.data(), d_ret, h_ret.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_hlg.data(), d_hlg, h_hlg.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_hlgm.data(), d_hlgm, h_hlgm.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_rk4.data(), d_rk4, h_rk4.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    // Lane 0: seat 0 at t=0 gets passive -0.8 + bootstrap +1.0 = +0.2; seat 0 at t=2 gets +1.0!
    EXPECT_NEAR(h_ret[0 * B + 0], 0.2F, 1.0e-5F);
    EXPECT_NEAR(h_ret[2 * B + 0], 1.0F, 1.0e-5F);
    // Lane 0: seat 1 at t=1 gets -0.4 + bootstrap(+0.5) = +0.1!
    EXPECT_NEAR(h_ret[1 * B + 0], 0.1F, 1.0e-5F);
    // Lane 0: seat 2 at t=3 gets bootstrap (-8.5 / 6 = -1.416667)!
    EXPECT_NEAR(h_ret[3 * B + 0], -8.5F / 6.0F, 1.0e-5F);
    // Lane 1: seat 0 at t=0 with neutral bootstrap (0.0) gets EXACT passive deal-in -0.8 (strictly negative!)
    EXPECT_NEAR(h_ret[0 * B + 1], -0.8F, 1.0e-5F);

    // HL-Gauss masking: completed kyoku 1 (t=0,1) has mask=1 and exact -8000/-4000 pts; truncated kyoku 2 (t=2,3) has mask=0!
    EXPECT_FLOAT_EQ(h_hlgm[0 * B + 0], 1.0F);
    EXPECT_FLOAT_EQ(h_hlg[0 * B + 0], -8000.0F);
    EXPECT_FLOAT_EQ(h_hlgm[1 * B + 0], 1.0F);
    EXPECT_FLOAT_EQ(h_hlg[1 * B + 0], -4000.0F);
    EXPECT_FLOAT_EQ(h_hlgm[2 * B + 0], 0.0F);
    EXPECT_FLOAT_EQ(h_hlgm[3 * B + 0], 0.0F);

    // Relative-rotated soft rank4 target at t=3 (actor=seat 2, lane 0): rel 0 is seat 2 (4th -> [0,0,0,1])!
    const std::size_t off_t3_g0 = static_cast<std::size_t>((3 * B + 0) * 16);
    EXPECT_FLOAT_EQ(h_rk4[off_t3_g0 + 3U], 1.0F);
    // rel 2 is seat (2+2)&3 = seat 0 (1st -> [1,0,0,0])!
    EXPECT_FLOAT_EQ(h_rk4[off_t3_g0 + 8U + 0U], 1.0F);

    (void)cudaFree(d_act);
    (void)cudaFree(d_val);
    (void)cudaFree(d_td);
    (void)cudaFree(d_kd);
    (void)cudaFree(d_r4);
    (void)cudaFree(d_ds4);
    (void)cudaFree(d_ve);
    (void)cudaFree(d_boot);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_ret);
    (void)cudaFree(d_rk4);
    (void)cudaFree(d_hlg);
    (void)cudaFree(d_hlgm);
}
