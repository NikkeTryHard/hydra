
#include "rl_test_support.hpp"

TEST(V72Rl, AllActionsLiveVpiKubaBaselineAndAdaptiveCstarMath) {
    using namespace hydra3::v72;
    constexpr int K = 3;
    // Sharp policy pi_old = {0.85, 0.10, 0.05}, shifted off-policy logits for live_vpi check
    const double p_old[K] = {0.85, 0.10, 0.05};
    const float h_old_lp[K] = {
        static_cast<float>(std::log(p_old[0])),
        static_cast<float>(std::log(p_old[1])),
        static_cast<float>(std::log(p_old[2])),
    };
    const float h_logits_off[K] = {1.2F, 0.4F, -0.8F};
    const float h_q[K] = {0.9F, -0.3F, -1.5F};
    const double v_exp_old = p_old[0] * h_q[0] + p_old[1] * h_q[1] + p_old[2] * h_q[2];

    U32* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_cat = nullptr;
    float *d_l = nullptr, *d_olp = nullptr, *d_q = nullptr, *d_adv = nullptr, *d_dl = nullptr;
    float* d_cs = nullptr;
    ASSERT_EQ(cudaMalloc(&d_off, sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, 1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, 1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cat, 1), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_l, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_olp, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_q, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dl, K * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cs, 8U * sizeof(float)), cudaSuccess);
    const U32 z0 = 0U;
    const std::uint8_t lc3 = 3U;
    const std::uint8_t cat2 = 2U;
    ASSERT_EQ(cudaMemcpy(d_off, &z0, sizeof(U32), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, &lc3, 1, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cat, &cat2, 1, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_olp, h_old_lp, K * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_q, h_q, K * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);

    // 1. Exact zero-bias check of DR CV term with live_vpi=true AND kuba_baseline=true off-policy!
    //    Set adv_td = 0 and verify E_{a ~ pi_old}[g_DR(a) - g_DAPO_only(a)] == 0!
    ASSERT_EQ(
        cudaMemcpy(d_l, h_logits_off, K * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    const float zf = 0.0F;
    ASSERT_EQ(cudaMemcpy(d_adv, &zf, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    for (int mode = 0; mode < 3; ++mode) {
        double exp_diff[K] = {0.0, 0.0, 0.0};
        for (int ch = 0; ch < K; ++ch) {
            const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
            ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1, cudaMemcpyHostToDevice), cudaSuccess);
            AllActionsQPrivConfig cfg_dr{};
            cfg_dr.batch = 1;
            cfg_dr.alpha_q = 1.0F;
            cfg_dr.dr_control_variate = true;
            cfg_dr.live_vpi = (mode == 0 || mode == 2);
            cfg_dr.kuba_baseline = (mode == 1 || mode == 2);
            launch_v72_all_actions_qpriv_loss(
                cfg_dr,
                {d_off,
                 d_lc,
                 d_ch,
                 d_l,
                 d_olp,
                 d_q,
                 d_adv,
                 d_dl,
                 nullptr,
                 nullptr,
                 nullptr,
                 d_cat,
                 nullptr},
                nullptr
            );
            float g_dr[K]{};
            ASSERT_EQ(
                cudaMemcpy(g_dr, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess
            );

            AllActionsQPrivConfig cfg_base = cfg_dr;
            cfg_base.alpha_q = 0.0F;
            launch_v72_all_actions_qpriv_loss(
                cfg_base,
                {d_off,
                 d_lc,
                 d_ch,
                 d_l,
                 d_olp,
                 d_q,
                 d_adv,
                 d_dl,
                 nullptr,
                 nullptr,
                 nullptr,
                 d_cat,
                 nullptr},
                nullptr
            );
            float g_base[K]{};
            ASSERT_EQ(
                cudaMemcpy(g_base, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            for (int a = 0; a < K; ++a) {
                exp_diff[a] += p_old[ch] * static_cast<double>(g_dr[a] - g_base[a]);
            }
        }
        for (int a = 0; a < K; ++a) {
            EXPECT_NEAR(exp_diff[a], 0.0, 1.0e-5) << "mode=" << mode << " a=" << a;
        }
    }

    // 2. Kuba baseline strict variance reduction check on-policy (alpha_q=0, adv_td = Q(ch) - v_exp)
    ASSERT_EQ(cudaMemcpy(d_l, h_old_lp, K * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    double var_std = 0.0;
    double var_kuba = 0.0;
    double mean_std[K] = {}, mean_kuba[K] = {};
    for (int ch = 0; ch < K; ++ch) {
        const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
        const float adv_c = static_cast<float>(h_q[ch] - v_exp_old);
        ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_adv, &adv_c, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        AllActionsQPrivConfig c0{};
        c0.batch = 1;
        c0.alpha_q = 0.0F;
        c0.dr_control_variate = false;
        c0.is_on_policy_ep0 = true;
        launch_v72_all_actions_qpriv_loss(
            c0,
            {d_off,
             d_lc,
             d_ch,
             d_l,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cat,
             nullptr},
            nullptr
        );
        float g0[K]{};
        ASSERT_EQ(cudaMemcpy(g0, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        c0.kuba_baseline = true;
        launch_v72_all_actions_qpriv_loss(
            c0,
            {d_off,
             d_lc,
             d_ch,
             d_l,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cat,
             nullptr},
            nullptr
        );
        float gk[K]{};
        ASSERT_EQ(cudaMemcpy(gk, d_dl, K * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        for (int a = 0; a < K; ++a) {
            mean_std[a] += p_old[ch] * g0[a];
            mean_kuba[a] += p_old[ch] * gk[a];
            var_std += p_old[ch] * static_cast<double>(g0[a]) * g0[a];
            var_kuba += p_old[ch] * static_cast<double>(gk[a]) * gk[a];
        }
    }
    for (int a = 0; a < K; ++a) {
        EXPECT_NEAR(mean_kuba[a], mean_std[a], 1.0e-5) << "Kuba bias on a=" << a;
    }
    EXPECT_LT(var_kuba, var_std * 0.90);

    // 3. Adaptive c* exact Cov/Var recovery: adv_td = 0.5 * (Q(ch) - v_exp_old) => c* == 0.50!
    double num_tot = 0.0;
    double den_tot = 0.0;
    for (int ch = 0; ch < K; ++ch) {
        const std::uint8_t ch_u8 = static_cast<std::uint8_t>(ch);
        const float adv_c = 0.5F * static_cast<float>(h_q[ch] - v_exp_old);
        ASSERT_EQ(cudaMemcpy(d_ch, &ch_u8, 1, cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_adv, &adv_c, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_cs, 0, 8U * sizeof(float)), cudaSuccess);
        AllActionsQPrivConfig cc{};
        cc.batch = 1;
        cc.alpha_q = 1.0F;
        cc.dr_control_variate = true;
        cc.adaptive_cstar = true;
        cc.cstar_cat[2] = 0.75F;
        launch_v72_all_actions_qpriv_loss(
            cc,
            {d_off,
             d_lc,
             d_ch,
             d_l,
             d_olp,
             d_q,
             d_adv,
             d_dl,
             nullptr,
             nullptr,
             nullptr,
             d_cat,
             d_cs},
            nullptr
        );
        float h_cs[8]{};
        ASSERT_EQ(cudaMemcpy(h_cs, d_cs, 8U * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        num_tot += p_old[ch] * static_cast<double>(h_cs[2]);
        den_tot += p_old[ch] * static_cast<double>(h_cs[6]);
    }
    ASSERT_GT(den_tot, 1.0e-6);
    EXPECT_NEAR(num_tot / den_tot, 0.5, 1.0e-4);

    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_cat);
    (void)cudaFree(d_l);
    (void)cudaFree(d_olp);
    (void)cudaFree(d_q);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_dl);
    (void)cudaFree(d_cs);
}

TEST(V72Rl, QBoost4SeatAllPlyAndCompatCkptAndFixQmseJacobian) {
    using namespace hydra3::v72;
    // Part A: 2-ply 4-seat Q-Boosting zero-variance cancellation across opponent move branches.
    // T=2, B=2 (lane 0: opp takes branch +1, lane 1: opp takes branch -1).
    constexpr int T = 2;
    constexpr int B = 2;
    const std::uint8_t h_act[T * B] = {0U, 0U, 1U, 1U};
    const std::uint8_t h_val[T * B] = {1U, 1U, 1U, 1U};
    const std::uint8_t h_term[T * B] = {0U, 0U, 1U, 1U};
    const std::uint8_t h_kdone[T * B] = {0U, 0U, 1U, 1U};
    const std::uint8_t h_trk[T * B * 4] = {0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 3, 2, 1, 0};
    // Terminal reward for seat 0 at t=1 is +1.0 in lane 0, -1.0 in lane 1 (zero mean opp noise!)
    const float h_rew4[T * B * 4] = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
        0.0F,
        -1.0F,
        0.0F,
        0.0F,
        0.0F,
    };
    const float h_vexp[T * B] = {0.0F, 0.0F, 0.0F, 0.0F};
    const float h_qch[T * B] = {0.0F, 0.0F, 0.0F, 0.0F};
    // At t=1, act=1 => rel=3 is abs seat (1+3)&3 = 0! Exact opp Q predicts +1.0 / -1.0 (mean 0).
    const float h_ve4[T * B * 4] = {
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0.0F,
        0,
        0,
        0,
        0.0F,
    };
    const float h_qc4[T * B * 4] = {
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1.0F,
        0,
        0,
        0,
        -1.0F,
    };

    std::uint8_t *d_act = nullptr, *d_val = nullptr, *d_term = nullptr, *d_kd = nullptr,
                 *d_trk = nullptr;
    float *d_r4 = nullptr, *d_ve = nullptr, *d_qc = nullptr, *d_ve4 = nullptr, *d_qc4 = nullptr,
          *d_adv = nullptr, *d_ret = nullptr;
    ASSERT_EQ(cudaMalloc(&d_act, sizeof(h_act)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_val, sizeof(h_val)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_term, sizeof(h_term)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_kd, sizeof(h_kdone)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_trk, sizeof(h_trk)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_r4, sizeof(h_rew4)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ve, sizeof(h_vexp)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qc, sizeof(h_qch)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ve4, sizeof(h_ve4)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qc4, sizeof(h_qc4)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_adv, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ret, T * B * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_act, h_act, sizeof(h_act), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_val, h_val, sizeof(h_val), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_term, h_term, sizeof(h_term), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_kd, h_kdone, sizeof(h_kdone), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_trk, h_trk, sizeof(h_trk), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_r4, h_rew4, sizeof(h_rew4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ve, h_vexp, sizeof(h_vexp), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qc, h_qch, sizeof(h_qch), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ve4, h_ve4, sizeof(h_ve4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qc4, h_qc4, sizeof(h_qc4), cudaMemcpyHostToDevice), cudaSuccess);

    launch_v72_gae_4seat_semimdp(
        {T, B, 1.0F, 1.0F, 8.5F, V72UtilityMode::ArenaPlackettLuce, true, true, 1.0F},
        {d_act, d_val, d_r4,    nullptr, d_term,  d_kd, d_trk,   d_ve,    nullptr, nullptr,
         d_adv, d_ret, nullptr, nullptr, nullptr, d_qc, nullptr, nullptr, d_ve4,   d_qc4},
        nullptr
    );
    float h_adv_out[T * B]{};
    ASSERT_EQ(cudaMemcpy(h_adv_out, d_adv, sizeof(h_adv_out), cudaMemcpyDeviceToHost), cudaSuccess);
    // Both lanes cancel opponent coin-flip variance completely: adv[0, 0] == adv[0, 1] == 0.0!
    EXPECT_NEAR(h_adv_out[0], 0.0F, 1.0e-5F);
    EXPECT_NEAR(h_adv_out[1], 0.0F, 1.0e-5F);

    (void)cudaFree(d_act);
    (void)cudaFree(d_val);
    (void)cudaFree(d_term);
    (void)cudaFree(d_kd);
    (void)cudaFree(d_trk);
    (void)cudaFree(d_r4);
    (void)cudaFree(d_ve);
    (void)cudaFree(d_qc);
    (void)cudaFree(d_ve4);
    (void)cudaFree(d_qc4);
    (void)cudaFree(d_adv);
    (void)cudaFree(d_ret);

    // Part B: Backwards-compatible load of older [4, W] PrivQ ckpt into qboost_4seat=true model
    // + forward/backward check with fix_qmse_jacobian=true!
    V72ModelConfig qcfg = v72_make_priv_qcritic_for(v72_fast_12m_config());
    qcfg.enable_dist_q_rank4 = true;
    V72ModelParams leg_q;
    leg_q.allocate_and_init(qcfg, 72801ULL, false, false);
    const std::string ckpt_path =
        hydra3::v72::test_util::tmp_path("hydra3_vr_qboost4_compat.safetensors");
    leg_q.save_safetensors(ckpt_path, false);

    V72ModelParams qb4_q;
    qb4_q.allocate_and_init(qcfg, 72802ULL, false, true);
    ASSERT_NO_THROW(qb4_q.load_safetensors(ckpt_path, false));
    std::filesystem::remove(ckpt_path);
    ASSERT_NE(qb4_q.f32.w_q_rank4_opp, nullptr);
    ASSERT_NE(qb4_q.f32.b_q_rank4_opp, nullptr);
    std::vector<float> h_wopp(static_cast<std::size_t>(12 * qcfg.width), 1.0F);
    ASSERT_EQ(
        cudaMemcpy(
            h_wopp.data(),
            qb4_q.f32.w_q_rank4_opp,
            h_wopp.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (float v : h_wopp) {
        EXPECT_EQ(v, 0.0F);
    }

    // Verify fix_qmse_jacobian produces strictly larger gradient on saturated rank4 logits!
    V72ModelWorkspace ws_q;
    ws_q.allocate(qcfg, 2, 8, false, true);
    const float sat_b[4] = {12.0F, 0.0F, 0.0F, 0.0F};  // p0 ~ 0.99998 (saturated softmax!)
    ASSERT_EQ(
        cudaMemcpy(qb4_q.f32.b_q_rank4, sat_b, sizeof(sat_b), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    qb4_q.sync_bf16_from_f32(nullptr);
    __nv_bfloat16* d_tok = nullptr;
    std::int8_t* d_desc = nullptr;
    U32* d_offs = nullptr;
    std::uint8_t* d_lcs = nullptr;
    float *d_qt = nullptr, *d_qm = nullptr, *d_qopp_t = nullptr;
    ASSERT_EQ(
        cudaMalloc(
            &d_tok,
            2U * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * sizeof(__nv_bfloat16)
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_desc, 4U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_offs, 2U * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lcs, 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qt, 4U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qm, 4U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qopp_t, 4U * 12U * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemset(
            d_tok,
            0,
            2U * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * sizeof(__nv_bfloat16)
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(d_desc, 0, 4U * 16U), cudaSuccess);
    const U32 offs2[2] = {0U, 2U};
    const std::uint8_t lc2[2] = {2U, 2U};
    const float qt4[4] = {-1.0F, -1.0F, -1.0F, -1.0F};
    const float qm4[4] = {1.0F, 1.0F, 1.0F, 1.0F};
    std::vector<float> qopp_t(4U * 12U, 0.25F);
    ASSERT_EQ(cudaMemcpy(d_offs, offs2, sizeof(offs2), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lcs, lc2, sizeof(lc2), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qt, qt4, sizeof(qt4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qm, qm4, sizeof(qm4), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_qopp_t, qopp_t.data(), qopp_t.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    V72ForwardInput fin{};
    fin.batch = 2;
    fin.total_cands = 4;
    fin.tokens_bf16 = d_tok;
    fin.desc_i8 = d_desc;
    fin.offsets = d_offs;
    fin.legal_count = d_lcs;
    fin.skip_value_head = true;
    fin.skip_belief_heads = true;
    V72ForwardOutput fout{};
    v72_model_forward(qb4_q, ws_q, fin, fout, true, nullptr);
    ASSERT_NE(fout.q_rank4_opp_logits, nullptr);
    ASSERT_NE(fout.action_q4_rel, nullptr);

    auto measure_b_grad_l2 = [&](bool fix_jac) -> float {
        qb4_q.zero_grad(nullptr);
        V72LossTargets lt{};
        lt.q_targets = d_qt;
        lt.q_mask = d_qm;
        lt.q_weight = 1.0F;
        lt.q_rank4_opp_soft_targets = d_qopp_t;
        lt.q_rank4_opp_mask = d_qm;
        lt.q_rank4_weight = 0.25F;
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        lt.fix_qmse_jacobian = fix_jac;
        v72_model_backward_and_loss(qb4_q, ws_q, fin, lt, nullptr, nullptr);
        float gb[4]{};
        EXPECT_EQ(
            cudaMemcpy(gb, qb4_q.grad.b_q_rank4, sizeof(gb), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        return std::sqrt(gb[0] * gb[0] + gb[1] * gb[1] + gb[2] * gb[2] + gb[3] * gb[3]);
    };
    const float gn_vanish = measure_b_grad_l2(false);
    const float gn_fixed = measure_b_grad_l2(true);
    EXPECT_LT(gn_vanish, 1.0e-3F);
    EXPECT_GT(gn_fixed, 0.1F);

    (void)cudaFree(d_tok);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_offs);
    (void)cudaFree(d_lcs);
    (void)cudaFree(d_qt);
    (void)cudaFree(d_qm);
    (void)cudaFree(d_qopp_t);
}

TEST(V72Rl, UnifiedTruncationHeadAndGradSnrBenchSmoke) {
    using namespace hydra3::v72;
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.games = 8;
    cfg.horizon = 4;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.alpha_q_end = 1.0F;
    cfg.privq_factorization_a = true;
    cfg.live_vpi = true;
    cfg.unify_trunc_head = true;
    cfg.qboost_4seat = true;
    cfg.adaptive_dr_cstar = true;
    cfg.kuba_baseline = true;
    cfg.fix_qmse_jacobian = true;
    cfg.bench_grad_snr = 2;
    cfg.seed = 72988ULL;

    const V72RlSummary s = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s.gens_done, 2);
    EXPECT_EQ(s.total_decisions, 2ULL * 8ULL * 4ULL);
    EXPECT_TRUE(std::isfinite(s.bench_snr_rho));
    EXPECT_TRUE(std::isfinite(s.bench_snr_b));
    EXPECT_TRUE(std::isfinite(s.bench_snr_per_sec));
    EXPECT_LT(s.max_ep0_init_kl, 1.0e-4F);
}
