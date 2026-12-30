
#include "rl_test_support.hpp"

TEST(V72Rl, G1CCautiousAdamWPhiMaskWdExclusionAndNonfiniteSkip) {
    using namespace hydra3::v72;
    // 1. Verify 128-element warp phi = 1 / max(mean(mask), 0.25), pad exclusion, WD mask
    //    (both byte wd_mask and packed 4-bit live_mask4_opt/wd_mask4_opt), and d_nonfinite skip.
    constexpr int kN = 128;
    std::vector<float> h_w(kN, 2.0F);
    std::vector<float> h_m(kN, 0.0F);
    std::vector<float> h_v(kN, 0.0F);
    std::vector<float> h_g(kN, 0.0F);
    std::vector<std::uint8_t> h_wd(kN, kRlAdamWdApply);
    // 32 lanes active (m*g > 0), 32 lanes opposite sign (m*g < 0), 32 lanes exempt WD, 32 lanes pad.
    // Valid lanes = 96; active = 32 -> mean_mask = 32/96 = 1/3 -> phi = 3.0!
    for (std::size_t i = 0U; i < 32U; ++i) {
        h_m[i] = 1.0F;
        h_v[i] = 1.0F;
        h_g[i] = 1.0F;
        h_wd[i] = kRlAdamWdApply;
    }
    for (std::size_t i = 32U; i < 64U; ++i) {
        h_m[i] = -10.0F;
        h_v[i] = 1.0F;
        h_g[i] = 1.0F;  // m_after < 0 while g > 0 => masked out!
        h_wd[i] = kRlAdamWdApply;
    }
    for (std::size_t i = 64U; i < 96U; ++i) {
        h_m[i] = 0.0F;
        h_v[i] = 0.0F;
        h_g[i] = 0.0F;  // dead / exempt row -> zero WD!
        h_wd[i] = kRlAdamWdExempt;
    }
    for (std::size_t i = 96U; i < 128U; ++i) {
        h_m[i] = 1.0F;
        h_v[i] = 1.0F;
        h_g[i] = 1.0F;
        h_wd[i] = kRlAdamPadMask;  // pad hole: untouched & excluded from phi denominator!
    }

    float *d_w = nullptr, *d_m = nullptr, *d_v = nullptr, *d_g = nullptr;
    std::uint8_t *d_wd = nullptr, *d_lm4 = nullptr, *d_wm4 = nullptr;
    std::uint32_t* d_nf = nullptr;
    ASSERT_EQ(cudaMalloc(&d_w, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_v, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_g, kN * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wd, kN), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lm4, kN / 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_wm4, kN / 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_nf, sizeof(std::uint32_t)), cudaSuccess);

    ASSERT_EQ(cudaMemcpy(d_w, h_w.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_m, h_m.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_v, h_v.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_g, h_g.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wd, h_wd.data(), kN, cudaMemcpyHostToDevice), cudaSuccess);
    std::uint32_t nf = 0U;
    ASSERT_EQ(cudaMemcpy(d_nf, &nf, 4U, cudaMemcpyHostToDevice), cudaSuccess);

    RlAdamWAnchorConfig cfg{};
    cfg.numel = kN;
    cfg.lr = 0.01F;
    cfg.beta1 = 0.9F;
    cfg.beta2 = 0.95F;
    cfg.eps = 1.0e-8F;
    cfg.anchor_wd = 0.1F;
    cfg.max_grad_norm = 0.0F;
    cfg.bc1_inv = 1.0F;
    cfg.bc2_inv = 1.0F;
    cfg.cautious_mask = true;
    cfg.cautious_wd = true;

    RlAdamWAnchorViews vw{};
    vw.param_f32 = d_w;
    vw.m_f32 = d_m;
    vw.v_f32 = d_v;
    vw.grad_f32 = d_g;
    vw.d_nonfinite = d_nf;
    vw.wd_mask = d_wd;
    launch_v72_rl_cautious_adamw_anchor(cfg, vw, nullptr);

    std::vector<float> out_w(kN, 0.0F);
    ASSERT_EQ(cudaMemcpy(out_w.data(), d_w, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    // Active lane 0: u = 1.0 / (1.0 + 1e-8) ~ 1.0, phi = 96/32 = 3.0, cautious_wd = 0.1 * 2.0 = 0.2
    // => w_new = 2.0 - 0.01 * (3.0 + 0.2) = 1.968!
    EXPECT_NEAR(out_w[0], 1.968F, 1.0e-4F);
    // Masked lane 32: u_eff = 0, cautious_wd (u_eff*w > 0 is false) => w unchanged!
    EXPECT_FLOAT_EQ(out_w[32], 2.0F);
    // Exempt/dead lane 64: zero grad + WD exempt => w unchanged!
    EXPECT_FLOAT_EQ(out_w[64], 2.0F);
    // Pad lane 96: untouched!
    EXPECT_FLOAT_EQ(out_w[96], 2.0F);

    // 2. Verify packed 4-bit live_mask4_opt / wd_mask4_opt matches byte wd_mask bit-for-bit!
    std::vector<std::uint8_t> h_lm4(kN / 4, 0U), h_wm4(kN / 4, 0U);
    for (std::size_t i = 0U; i < static_cast<std::size_t>(kN); ++i) {
        const auto bit = static_cast<std::uint8_t>(1U << (i & 3U));
        if ((h_wd[i] & kRlAdamPadMask) == 0U) {
            h_lm4[i >> 2U] |= bit;
            if ((h_wd[i] & kRlAdamWdApply) != 0U) {
                h_wm4[i >> 2U] |= bit;
            }
        }
    }
    ASSERT_EQ(cudaMemcpy(d_w, h_w.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_m, h_m.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_v, h_v.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lm4, h_lm4.data(), kN / 4, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_wm4, h_wm4.data(), kN / 4, cudaMemcpyHostToDevice), cudaSuccess);
    vw.wd_mask = nullptr;
    vw.live_mask4_opt = d_lm4;
    vw.wd_mask4_opt = d_wm4;
    launch_v72_rl_cautious_adamw_anchor(cfg, vw, nullptr);
    std::vector<float> out_w4(kN, 0.0F);
    ASSERT_EQ(cudaMemcpy(out_w4.data(), d_w, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    for (int i = 0; i < kN; ++i) {
        EXPECT_FLOAT_EQ(out_w4[i], out_w[i]) << "i=" << i;
    }

    // 3. Verify d_nonfinite != 0 skips BOTH weights AND moments!
    nf = 1U;
    ASSERT_EQ(cudaMemcpy(d_nf, &nf, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w, h_w.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_m, h_m.data(), kN * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    launch_v72_rl_cautious_adamw_anchor(cfg, vw, nullptr);
    std::vector<float> out_nf_w(kN, 0.0F), out_nf_m(kN, 0.0F);
    ASSERT_EQ(cudaMemcpy(out_nf_w.data(), d_w, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(out_nf_m.data(), d_m, kN * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_FLOAT_EQ(out_nf_w[0], h_w[0]);
    EXPECT_FLOAT_EQ(out_nf_m[0], h_m[0]);

    // 4. Verify v72_build_adam_wd_mask exempts norms/biases/attnres.q/loop_emb on real V72ModelParams!
    V72ModelParams mdl;
    mdl.allocate_and_init(v72_actor_config_from_name("fast12m"), 72111ULL, false);
    const std::vector<std::uint8_t> mask = v72_build_adam_wd_mask(mdl);
    ASSERT_EQ(mask.size(), mdl.total_numel);
    bool saw_apply = false, saw_exempt = false;
    for (const auto& sl : mdl.slices) {
        if (sl.numel == 0U) {
            continue;
        }
        if (sl.name.find("gamma") != std::string::npos || sl.name.rfind("attnres.q.", 0U) == 0U ||
            sl.name == "critic.pma_seeds") {
            EXPECT_EQ(mask[sl.offset], kRlAdamWdExempt) << sl.name;
            saw_exempt = true;
        }
        if (sl.name.find("w_qgkv") != std::string::npos || sl.name == "scorer.w_out") {
            EXPECT_EQ(mask[sl.offset], kRlAdamWdApply) << sl.name;
            saw_apply = true;
        }
    }
    EXPECT_TRUE(saw_apply);
    EXPECT_TRUE(saw_exempt);

    (void)cudaFree(d_w);
    (void)cudaFree(d_m);
    (void)cudaFree(d_v);
    (void)cudaFree(d_g);
    (void)cudaFree(d_wd);
    (void)cudaFree(d_lm4);
    (void)cudaFree(d_wm4);
    (void)cudaFree(d_nf);
}

TEST(V72Rl, HeldOutTvIsolationAndForkRegretScaling) {
    using namespace hydra3::v72;
    // 1. Verify 1/8 held-out lanes ((g&7)==0) get zero Online TD & Replay targets
    constexpr int T = 2;
    constexpr int B = 16;
    std::vector<float> h_rk4(T * B * 16, 0.25F);
    std::vector<float> h_hlg(T * B, 1.0F);
    float *d_rk4 = nullptr, *d_hlg = nullptr;
    ASSERT_EQ(cudaMalloc(&d_rk4, h_rk4.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hlg, h_hlg.size() * 4U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_rk4, h_rk4.data(), h_rk4.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_hlg, h_hlg.data(), h_hlg.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    launch_v72_mask_tv_heldout_critic_targets(T, B, d_rk4, d_hlg, nullptr);
    ASSERT_EQ(
        cudaMemcpy(h_rk4.data(), d_rk4, h_rk4.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_hlg.data(), d_hlg, h_hlg.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    for (int t = 0; t < T; ++t) {
        for (int g = 0; g < B; ++g) {
            const bool ho = ((g & 7) == 0);
            EXPECT_FLOAT_EQ(h_hlg[t * B + g], ho ? 0.0F : 1.0F);
            EXPECT_FLOAT_EQ(h_rk4[(t * B + g) * 16], ho ? 0.0F : 0.25F);
        }
    }

    // 2. Verify hero_mask in fork_select_wave restricts forks strictly to hero turns
    std::vector<mahcu::LaneRolloutMeta> h_meta(B);
    std::vector<std::uint8_t> h_lc(B, 3U), h_cw(B, 0U), h_hm(B, 0U);
    h_hm[3] = 1U;
    h_hm[11] = 1U;
    mahcu::LaneRolloutMeta* d_meta = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr, *d_hm = nullptr, *d_fu = nullptr;
    float* d_keys = nullptr;
    int *d_sl = nullptr, *d_st = nullptr;
    ASSERT_EQ(cudaMalloc(&d_meta, B * sizeof(mahcu::LaneRolloutMeta)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_hm, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_keys, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_sl, 4 * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_st, 4 * sizeof(int)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fu, 4), cudaSuccess);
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
    ASSERT_EQ(cudaMemcpy(d_hm, h_hm.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    RlForkSelectWaveArgs fwa{};
    fwa.meta_pre = d_meta;
    fwa.lc = d_lc;
    fwa.cat_win = d_cw;
    fwa.scratch_keys_b = d_keys;
    fwa.fork_src_lane = d_sl;
    fwa.fork_src_t = d_st;
    fwa.fork_is_unif = d_fu;
    fwa.games = B;
    fwa.cur_t = 0;
    fwa.n_unif = 2;
    fwa.n_strat = 2;
    fwa.rng_seed = 777ULL;
    fwa.rng_step = 1ULL;
    fwa.hero_mask = d_hm;
    launch_v72_fork_select_wave(fwa, nullptr);
    int h_sl[4]{};
    ASSERT_EQ(cudaMemcpy(h_sl, d_sl, sizeof(h_sl), cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_TRUE(h_sl[0] == 3 || h_sl[0] == 11);
    EXPECT_TRUE(h_sl[1] == 3 || h_sl[1] == 11);
    EXPECT_NE(h_sl[0], h_sl[1]);
    EXPECT_EQ(h_sl[2], -1);
    EXPECT_EQ(h_sl[3], -1);

    // 3. Verify 16x fork & regret pair gradient scaling with num_mb_critic AND held-out masking!
    std::vector<std::uint32_t> h_off(B);
    for (std::size_t g = 0U; g < static_cast<std::size_t>(B); ++g) {
        h_off[g] = static_cast<std::uint32_t>(g * 2U);
    }
    std::vector<std::uint8_t> h_lc2(B, 2U), h_ch(B, 0U), h_fv = {1U, 1U}, h_fa = {1U, 1U};
    std::vector<int> h_fsl = {0, 1}, h_fst = {0, 0};  // lane 0 = held-out, lane 1 = train!
    std::vector<float> h_ga = {0.0F, 0.0F}, h_gb = {1.0F, 1.0F}, h_pred(B * 2, 0.0F);
    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc2 = nullptr, *d_ch = nullptr, *d_fv = nullptr, *d_fa = nullptr;
    int *d_fsl = nullptr, *d_fst = nullptr;
    float *d_ga = nullptr, *d_gb = nullptr, *d_pred = nullptr, *d_rgrad = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc2, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fv, 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fa, 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fsl, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_fst, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ga, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_gb, 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_pred, B * 2 * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_rgrad, B * 2 * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc2, h_lc2.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fv, h_fv.data(), 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fa, h_fa.data(), 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fsl, h_fsl.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_fst, h_fst.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ga, h_ga.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_gb, h_gb.data(), 8, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_pred, 0, B * 2 * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_rgrad, 0, B * 2 * 4U), cudaSuccess);

    RlForkRegretPairArgs rpa{};
    rpa.offsets = d_off;
    rpa.lc = d_lc2;
    rpa.chosen_idx = d_ch;
    rpa.fork_valid = d_fv;
    rpa.fork_alt_idx = d_fa;
    rpa.fork_g_a = d_ga;
    rpa.fork_g_b = d_gb;
    rpa.regret_pred = d_pred;
    rpa.regret_grad_io = d_rgrad;
    rpa.fork_src_lane = d_fsl;
    rpa.fork_src_t = d_fst;
    rpa.num_forks = 2;
    rpa.cur_t0 = 0;
    rpa.games = B;
    rpa.regret_weight = 1.0F;
    rpa.huber_delta = 2.0F;
    rpa.num_mb_critic = 16;
    rpa.mask_tv_heldout = true;
    launch_v72_fork_scatter_regret_pair(rpa, nullptr);
    std::vector<float> h_rg(B * 2, 0.0F);
    ASSERT_EQ(cudaMemcpy(h_rg.data(), d_rgrad, B * 2 * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    // Held-out lane 0 skipped (0.0); train lane 1 scaled by num_mb_critic/num_forks = 16/2 = 8.0!
    EXPECT_FLOAT_EQ(h_rg[0], 0.0F);
    EXPECT_FLOAT_EQ(h_rg[1], 0.0F);
    EXPECT_NEAR(h_rg[2], +8.0F, 1.0e-5F);
    EXPECT_NEAR(h_rg[3], -8.0F, 1.0e-5F);

    (void)cudaFree(d_rk4);
    (void)cudaFree(d_hlg);
    (void)cudaFree(d_meta);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_hm);
    (void)cudaFree(d_keys);
    (void)cudaFree(d_sl);
    (void)cudaFree(d_st);
    (void)cudaFree(d_fu);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc2);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_fv);
    (void)cudaFree(d_fa);
    (void)cudaFree(d_fsl);
    (void)cudaFree(d_fst);
    (void)cudaFree(d_ga);
    (void)cudaFree(d_gb);
    (void)cudaFree(d_pred);
    (void)cudaFree(d_rgrad);
}

TEST(V72Rl, ForwardKlEmagnetAndDualClipMatchedDrExactMath) {
    using namespace hydra3::v72;
    // 1. Exact finite-difference gradcheck for Forward-KL EMAgnet: L = beta * KL(p_ema || p)
    constexpr int K = 5;
    const double z_cur[K] = {0.4, -0.7, 1.1, -0.2, 0.05};
    const double z_ema[K] = {-0.3, 0.8, 0.2, -0.5, 0.9};
    auto logsoftmax_host = [](const double z[K], double lp[K], double p[K]) {
        double mx = z[0];
        for (int a = 1; a < K; ++a)
            mx = std::max(mx, z[a]);
        double se = 0.0;
        for (int a = 0; a < K; ++a)
            se += std::exp(z[a] - mx);
        const double lz = mx + std::log(se);
        for (int a = 0; a < K; ++a) {
            lp[a] = z[a] - lz;
            p[a] = std::exp(lp[a]);
        }
    };
    double lp_ema[K]{}, p_ema[K]{};
    logsoftmax_host(z_ema, lp_ema, p_ema);
    auto eval_fwd_kl = [&](const double z[K], double beta) {
        double lp[K]{}, p[K]{};
        logsoftmax_host(z, lp, p);
        double kl = 0.0;
        for (int a = 0; a < K; ++a)
            kl += p_ema[a] * (lp_ema[a] - lp[a]);
        return beta * kl;
    };

    float h_z[K]{}, h_ema_lp[K]{}, h_dl[K]{}, h_m6[6]{};
    for (int a = 0; a < K; ++a) {
        h_z[a] = static_cast<float>(z_cur[a]);
        h_ema_lp[a] = static_cast<float>(lp_ema[a]);
    }
    std::uint32_t h_off = 0U;
    std::uint8_t h_lc = K, h_cw = 0x80U;  // win_legal=1 so entropy=0 -> isolates Forward-KL!
    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_cw = nullptr, *d_ch = nullptr;
    float *d_z = nullptr, *d_olp = nullptr, *d_elp = nullptr, *d_q = nullptr, *d_adv = nullptr,
          *d_dl = nullptr, *d_m6 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cw, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, 1U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_z, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_olp, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_elp, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_q, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_m6, 6U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_off, &h_off, 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &h_lc, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, &h_cw, 1U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_z, h_z, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_elp, h_ema_lp, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_dl, 0, K * 4U), cudaSuccess);
    ASSERT_EQ(cudaMemset(d_m6, 0, 6U * 4U), cudaSuccess);

    RlRegV72Config rcfg{};
    rcfg.batch = 1;
    rcfg.kl_ema_beta = 0.25F;
    rcfg.kl_bc_beta = 0.0F;
    rcfg.kl_ema_forward = true;
    rcfg.loss_scale = 1.0F;
    launch_v72_rl_reg_loss_bwd(
        rcfg,
        {d_off, d_lc, d_cw, d_z, nullptr, d_elp, nullptr, d_dl, d_m6, nullptr},
        nullptr
    );
    ASSERT_EQ(cudaMemcpy(h_dl, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_m6, d_m6, 6U * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_NEAR(h_m6[0], eval_fwd_kl(z_cur, 1.0), 1.0e-5);
    for (int a = 0; a < K; ++a) {
        double zp[K], zm[K];
        for (int j = 0; j < K; ++j) {
            zp[j] = z_cur[j];
            zm[j] = z_cur[j];
        }
        const double eps = 1.0e-4;
        zp[a] += eps;
        zm[a] -= eps;
        const double fd = (eval_fwd_kl(zp, 0.25) - eval_fwd_kl(zm, 0.25)) / (2.0 * eps);
        EXPECT_NEAR(h_dl[a], fd, 2.0e-4) << "a=" << a;
    }

    // 2. Exact zero-bias check of dual_clip-matched DR at extreme ratio (~4.5 > dual_clip=2.0!)
    //    AND kuba_baseline unconditionally disabled when dr_control_variate == true!
    const double z_old[K] = {-1.8, 0.4, 0.2, -0.3, 0.1};
    const double z_pol[K] =
        {+0.2, 0.1, -0.2, 0.0, -0.1};  // action 0 has ratio ~ 4.5 > dual_clip=2.0!
    double lp_old[K]{}, p_old[K]{};
    logsoftmax_host(z_old, lp_old, p_old);
    float h_olp[K]{}, h_zpol[K]{}, h_q[K] = {-0.9F, +0.4F, -0.2F, +0.8F, -0.3F};
    for (int a = 0; a < K; ++a) {
        h_olp[a] = static_cast<float>(lp_old[a]);
        h_zpol[a] = static_cast<float>(z_pol[a]);
    }
    ASSERT_EQ(cudaMemcpy(d_z, h_zpol, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_olp, h_olp, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_q, h_q, K * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    double exp_diff[K]{};
    for (int ch = 0; ch < K; ++ch) {
        const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
        const float adv_c = (ch == 0) ? -1.5F : 0.6F;  // triggers dual_clip when ch==0 & ratio>2!
        ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1U, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_adv, &adv_c, 4U, cudaMemcpyHostToDevice), cudaSuccess);

        AllActionsQPrivConfig c_dr{};
        c_dr.batch = 1;
        c_dr.alpha_q = 0.8F;
        c_dr.dual_clip = 2.0F;
        c_dr.dr_control_variate = true;
        c_dr.kuba_baseline = true;  // must be ignored under DR (R-02)!
        c_dr.adv_scale = 2.0F;
        launch_v72_all_actions_qpriv_loss(
            c_dr,
            {d_off,
             d_lc,
             d_ch,
             d_z,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cw,
             nullptr},
            nullptr
        );
        float g_dr[K]{};
        ASSERT_EQ(cudaMemcpy(g_dr, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);

        // Verify kuba_baseline=false produces BIT-IDENTICAL gradient under DR (R-02 proof!)
        c_dr.kuba_baseline = false;
        launch_v72_all_actions_qpriv_loss(
            c_dr,
            {d_off,
             d_lc,
             d_ch,
             d_z,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cw,
             nullptr},
            nullptr
        );
        float g_dr_nokuba[K]{};
        ASSERT_EQ(cudaMemcpy(g_dr_nokuba, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int a = 0; a < K; ++a) {
            EXPECT_FLOAT_EQ(g_dr[a], g_dr_nokuba[a]);
        }

        // Compare against alpha_q=0 baseline (pure PPO with dual_clip & same adv_scale)
        c_dr.alpha_q = 0.0F;
        launch_v72_all_actions_qpriv_loss(
            c_dr,
            {d_off,
             d_lc,
             d_ch,
             d_z,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cw,
             nullptr},
            nullptr
        );
        float g_base[K]{};
        ASSERT_EQ(cudaMemcpy(g_base, d_dl, K * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int a = 0; a < K; ++a) {
            exp_diff[a] += p_old[ch] * static_cast<double>(g_dr[a] - g_base[a]);
        }
    }
    for (int a = 0; a < K; ++a) {
        EXPECT_NEAR(exp_diff[a], 0.0, 1.0e-5) << "dual_clip DR bias on a=" << a;
    }

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_z);
    (void)cudaFree(d_olp);
    (void)cudaFree(d_elp);
    (void)cudaFree(d_q);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_m6);
}
