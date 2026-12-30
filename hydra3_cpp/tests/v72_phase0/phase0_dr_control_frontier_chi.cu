
#include "phase0_test_support.hpp"

TEST(V72Phase0, DrControlVariateExactZeroBiasAndGradcheck) {
    using namespace hydra3::v72;
    // Frontier §4.2 exact zero-extra-forward DR proof:
    // For ANY arbitrary WRONG/ADVERSARIAL critic C(a) != Q_true(a) and ANY c = alpha_q in [0, 1],
    // E_{A ~ pi}[ dL_dr / dz ] == exact true policy gradient -pi_k * (Q_true[k] - E[Q_true]).
    constexpr std::size_t kA = 5U;
    const std::vector<float> logits = {0.9F, -0.4F, 0.2F, 1.3F, -0.7F};
    const std::vector<float> q_true = {0.42F, -0.85F, 0.15F, 0.77F, -0.31F};
    // Deliberately adversarial/inverted critic C != Q_true!
    const std::vector<float> q_bad = {-0.90F, 1.25F, -0.60F, -0.50F, 0.95F};

    double mx = logits[0];
    for (float x : logits) {
        mx = std::max(mx, static_cast<double>(x));
    }
    double se = 0.0;
    for (float x : logits) {
        se += std::exp(static_cast<double>(x) - mx);
    }
    const double lz = mx + std::log(se);
    std::vector<float> old_lp(kA);
    std::vector<double> pi(kA);
    double v_true = 0.0;
    double v_bad = 0.0;
    for (std::size_t a = 0U; a < kA; ++a) {
        old_lp[a] = static_cast<float>(static_cast<double>(logits[a]) - lz);
        pi[a] = std::exp(static_cast<double>(old_lp[a]));
        v_true += pi[a] * static_cast<double>(q_true[a]);
        v_bad += pi[a] * static_cast<double>(q_bad[a]);
    }

    // Batch B=kA rows, row r simulates choosing action A=r with true return adv_td = Q_true[r] - V_bad.
    std::vector<std::uint32_t> h_off(kA);
    std::vector<std::uint8_t> h_lc(kA, static_cast<std::uint8_t>(kA));
    std::vector<std::uint8_t> h_ch(kA);
    std::vector<float> h_logits(kA * kA);
    std::vector<float> h_old_lp(kA * kA);
    std::vector<float> h_q(kA * kA);
    std::vector<float> h_adv(kA);
    for (std::size_t r = 0U; r < kA; ++r) {
        h_off[r] = static_cast<std::uint32_t>(r * kA);
        h_ch[r] = static_cast<std::uint8_t>(r);
        h_adv[r] = static_cast<float>(static_cast<double>(q_true[r]) - v_bad);
        for (std::size_t a = 0U; a < kA; ++a) {
            h_logits[r * kA + a] = logits[a];
            h_old_lp[r * kA + a] = old_lp[a];
            h_q[r * kA + a] = q_bad[a];
        }
    }

    DevBuf<std::uint32_t> d_off(kA);
    DevBuf<std::uint8_t> d_lc(kA), d_ch(kA);
    DevBuf<float> d_logits(kA * kA), d_old_lp(kA * kA), d_q(kA * kA), d_adv(kA), d_dlogits(kA * kA),
        d_loss(2);
    d_off.copy_from(h_off);
    d_lc.copy_from(h_lc);
    d_ch.copy_from(h_ch);
    d_logits.copy_from(h_logits);
    d_old_lp.copy_from(h_old_lp);
    d_q.copy_from(h_q);
    d_adv.copy_from(h_adv);

    AllActionsQPrivViews v{
        d_off.ptr,
        d_lc.ptr,
        d_ch.ptr,
        d_logits.ptr,
        d_old_lp.ptr,
        d_q.ptr,
        d_adv.ptr,
        d_dlogits.ptr,
        d_loss.ptr
    };

    for (const float alpha_c : {0.0F, 0.35F, 0.50F, 1.0F}) {
        AllActionsQPrivConfig
            cfg{static_cast<int>(kA), alpha_c, 10.0F, 0.20F, 0.28F, 2.0F, 1.0F, true};
        launch_v72_all_actions_qpriv_loss(cfg, v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g = d_dlogits.copy_to();
        for (std::size_t k = 0U; k < kA; ++k) {
            double eg = 0.0;
            for (std::size_t r = 0U; r < kA; ++r) {
                eg += pi[r] * static_cast<double>(g[r * kA + k]);
            }
            const double exact = -pi[k] * (static_cast<double>(q_true[k]) - v_true);
            EXPECT_NEAR(eg, exact, 1.0e-5) << "alpha_c=" << alpha_c << " k=" << k;
        }
    }

    // Also verify legacy blend (dr_control_variate=false) IS biased under adversarial Q_bad!
    AllActionsQPrivConfig
        cfg_legacy{static_cast<int>(kA), 0.50F, 10.0F, 0.20F, 0.28F, 2.0F, 1.0F, false};
    launch_v72_all_actions_qpriv_loss(cfg_legacy, v, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto gl = d_dlogits.copy_to();
    double max_bias = 0.0;
    for (std::size_t k = 0U; k < kA; ++k) {
        double eg = 0.0;
        for (std::size_t r = 0U; r < kA; ++r) {
            eg += pi[r] * static_cast<double>(gl[r * kA + k]);
        }
        const double exact = -pi[k] * (static_cast<double>(q_true[k]) - v_true);
        max_bias = std::max(max_bias, std::fabs(eg - exact));
    }
    EXPECT_GT(max_bias, 0.10);

    // Off-policy clipped adversarial opposite-sign test:
    // Shift current logits strongly away from old_lp so ratios span [0.4, 2.3], triggering
    // lower clip, upper clip, AND dual-clip while q_bad has opposite sign from adv_td!
    // Exact coupled-clipping DR control variate MUST satisfy:
    //   E_{A ~ pi_old}[grad(L_DAPO + L_CV)] == E_{A ~ pi_old}[grad(L_DAPO)] for ALL alpha_c!
    const std::vector<float> logits_off = {1.75F, -1.25F, 0.70F, 0.45F, -0.05F};
    std::vector<float> h_logits_off(kA * kA);
    for (std::size_t r = 0U; r < kA; ++r) {
        for (std::size_t a = 0U; a < kA; ++a) {
            h_logits_off[r * kA + a] = logits_off[a];
        }
    }
    d_logits.copy_from(h_logits_off);
    AllActionsQPrivConfig
        cfg_dapo0{static_cast<int>(kA), 0.0F, 10.0F, 0.04F, 0.06F, 1.5F, 1.0F, true};
    launch_v72_all_actions_qpriv_loss(cfg_dapo0, v, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto g_base = d_dlogits.copy_to();
    std::array<double, kA> e_base{};
    for (std::size_t k = 0U; k < kA; ++k) {
        for (std::size_t r = 0U; r < kA; ++r) {
            e_base[k] += pi[r] * static_cast<double>(g_base[r * kA + k]);
        }
    }
    for (const float alpha_c : {0.35F, 0.70F, 1.0F}) {
        AllActionsQPrivConfig
            cfg_off{static_cast<int>(kA), alpha_c, 10.0F, 0.04F, 0.06F, 1.5F, 1.0F, true};
        launch_v72_all_actions_qpriv_loss(cfg_off, v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g_off = d_dlogits.copy_to();
        for (std::size_t k = 0U; k < kA; ++k) {
            double eg = 0.0;
            for (std::size_t r = 0U; r < kA; ++r) {
                eg += pi[r] * static_cast<double>(g_off[r * kA + k]);
            }
            EXPECT_NEAR(eg, e_base[k], 1.0e-5)
                << "off-policy clipped DR bias at alpha_c=" << alpha_c << " k=" << k;
        }
    }
    // Verify analytical VJP of coupled-clipping DR matches central finite differences off-policy!
    {
        AllActionsQPrivConfig
            cfg_fd{static_cast<int>(kA), 0.50F, 10.0F, 0.04F, 0.06F, 1.5F, 1.0F, true};
        d_logits.copy_from(h_logits_off);
        launch_v72_all_actions_qpriv_loss(cfg_fd, v, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto an_off = d_dlogits.copy_to();
        auto eval_dr = [&]() -> double {
            d_loss.zero();
            launch_v72_all_actions_qpriv_loss(cfg_fd, v, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ls = d_loss.copy_to();
            // [P1-2c]: ls[0] already includes w_q (cfg_fd.alpha_q).
            return static_cast<double>(ls[0]) + static_cast<double>(ls[1]);
        };
        const float eps = 5.0e-3F;
        for (std::size_t i = 0U; i < kA * kA; ++i) {
            const float orig = h_logits_off[i];
            h_logits_off[i] = orig + eps;
            d_logits.copy_from(h_logits_off);
            const double lp = eval_dr();
            h_logits_off[i] = orig - eps;
            d_logits.copy_from(h_logits_off);
            const double lm = eval_dr();
            h_logits_off[i] = orig;
            d_logits.copy_from(h_logits_off);
            const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
            const double denom = std::max(
                2.0e-3,
                std::max(std::fabs(fd), std::fabs(static_cast<double>(an_off[i])))
            );
            EXPECT_LT(std::fabs(fd - static_cast<double>(an_off[i])) / denom, 2.0e-2)
                << "off-policy DR FD mismatch i=" << i << " fd=" << fd << " an=" << an_off[i];
        }
    }
}

TEST(V72Phase0, FrontierChiGeometryDisambiguation) {
    using namespace hydra3::v72;
    // Same called tile 5m (face=4, kind=3=kPubEvChi) in three distinct sequences:
    //   batch 0: 345m (meld_lo=2 -> chi_geom=3)
    //   batch 1: 456m (meld_lo=3 -> chi_geom=2)
    //   batch 2: 567m (meld_lo=4 -> chi_geom=1)
    constexpr std::size_t B = 3U;
    constexpr std::size_t T = 4U;
    constexpr std::size_t D = static_cast<std::size_t>(kV72EventDim);
    constexpr std::size_t K = static_cast<std::size_t>(kV72EventConvKernel);

    std::mt19937 rng(72601);
    std::normal_distribution<float> nd(0.0F, 0.2F);
    auto rand_vec = [&](std::size_t n) {
        std::vector<float> v(n);
        for (float& x : v) {
            x = nd(rng);
        }
        return v;
    };
    const std::vector<float> h_emb = rand_vec(static_cast<std::size_t>(kEventEmbTotalRows) * D);
    const std::vector<float> h_dw1_w = rand_vec(K * D);
    const std::vector<float> h_dw1_b = rand_vec(D);
    const std::vector<float> h_dw2_w = rand_vec(K * D);
    const std::vector<float> h_dw2_b = rand_vec(D);
    const std::vector<float> h_wx = rand_vec(3U * D * D);
    const std::vector<float> h_wh = rand_vec(3U * D * D);
    const std::vector<float> h_bx = rand_vec(3U * D);
    const std::vector<float> h_bh = rand_vec(3U * D);

    std::vector<std::uint32_t> h_ev(B * T, 0U);
    const std::uint32_t meld_los[3] = {2U, 3U, 4U};
    for (std::size_t b = 0U; b < B; ++b) {
        // rel_seat=1, kind=3 (kPubEvChi), tile37=4 (5m), post_rii=0, turn_b=1, meld_lo in {2,3,4}
        h_ev[b * T + 0U] =
            1U | (mahcu::kPubEvChi << 2U) | (4U << 6U) | (1U << 13U) | (meld_los[b] << 16U);
    }
    const std::vector<std::int32_t> h_len = {1, 1, 1};

    DevBuf<float> d_emb(h_emb.size()), d_dw1_w(h_dw1_w.size()), d_dw1_b(h_dw1_b.size());
    DevBuf<float> d_dw2_w(h_dw2_w.size()), d_dw2_b(h_dw2_b.size());
    DevBuf<float> d_wx(h_wx.size()), d_wh(h_wh.size()), d_bx(h_bx.size()), d_bh(h_bh.size());
    d_emb.copy_from(h_emb);
    d_dw1_w.copy_from(h_dw1_w);
    d_dw1_b.copy_from(h_dw1_b);
    d_dw2_w.copy_from(h_dw2_w);
    d_dw2_b.copy_from(h_dw2_b);
    d_wx.copy_from(h_wx);
    d_wh.copy_from(h_wh);
    d_bx.copy_from(h_bx);
    d_bh.copy_from(h_bh);
    DevBuf<std::uint32_t> d_ev(h_ev.size());
    DevBuf<std::int32_t> d_len(h_len.size());
    d_ev.copy_from(h_ev);
    d_len.copy_from(h_len);

    const std::size_t out_n = B * 39U * 2U * D;
    const std::size_t seq_n = B * T * D;
    DevBuf<float> d_out(out_n), d_x0(seq_n), d_c1(seq_n), d_c2(seq_n), d_h(seq_n),
        d_gates(seq_n * 3U);

    cublasHandle_t cublas = nullptr;
    ASSERT_EQ(cublasCreate(&cublas), CUBLAS_STATUS_SUCCESS);
    EventGruConfig cfg{
        static_cast<int>(B),
        static_cast<int>(T),
        static_cast<int>(D),
        static_cast<int>(K),
        false
    };
    DevBuf<float> d_ws(v72_event_gru_workspace_floats(cfg, true));
    const EventGruWorkspace ws = bind_event_gru_workspace(d_ws.ptr, cfg, true);
    EventGruWeights w{
        d_emb.ptr,
        d_dw1_w.ptr,
        d_dw1_b.ptr,
        d_dw2_w.ptr,
        d_dw2_b.ptr,
        d_wx.ptr,
        d_wh.ptr,
        d_bx.ptr,
        d_bh.ptr
    };
    EventGruFwdViews
        fv{d_ev.ptr, d_len.ptr, d_out.ptr, d_x0.ptr, d_c1.ptr, d_c2.ptr, d_h.ptr, d_gates.ptr};
    launch_v72_event_gru_fwd(cublas, cfg, w, fv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto out = d_out.copy_to();

    auto diff_l1 = [&](const std::vector<float>& vec, std::size_t b0, std::size_t b1) {
        double s = 0.0;
        const std::size_t stride = 39U * 2U * D;
        for (std::size_t i = 0U; i < stride; ++i) {
            s += std::fabs(static_cast<double>(vec[b0 * stride + i] - vec[b1 * stride + i]));
        }
        return s;
    };
    EXPECT_GT(diff_l1(out, 0U, 1U), 0.1);
    EXPECT_GT(diff_l1(out, 1U, 2U), 0.1);
    EXPECT_GT(diff_l1(out, 0U, 2U), 0.1);

    // Backward: verify chi_geom rows 63, 64, 65 all receive non-zero gradients on kPubEvChi!
    std::vector<float> h_dout(out_n, 0.1F);
    DevBuf<float> d_dout(out_n);
    d_dout.copy_from(h_dout);
    DevBuf<float> g_emb(h_emb.size()), g_dw1_w(h_dw1_w.size()), g_dw1_b(h_dw1_b.size());
    DevBuf<float> g_dw2_w(h_dw2_w.size()), g_dw2_b(h_dw2_b.size());
    DevBuf<float> g_wx(h_wx.size()), g_wh(h_wh.size()), g_bx(h_bx.size()), g_bh(h_bh.size());
    EventGruGradViews gv{
        d_ev.ptr,
        d_len.ptr,
        d_dout.ptr,
        d_x0.ptr,
        d_c1.ptr,
        d_c2.ptr,
        d_h.ptr,
        d_gates.ptr,
        g_emb.ptr,
        g_dw1_w.ptr,
        g_dw1_b.ptr,
        g_dw2_w.ptr,
        g_dw2_b.ptr,
        g_wx.ptr,
        g_wh.ptr,
        g_bx.ptr,
        g_bh.ptr
    };
    launch_v72_event_gru_bwd(cublas, cfg, w, gv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ge = g_emb.copy_to();
    for (std::size_t row : {63U, 64U, 65U}) {
        double gn = 0.0;
        for (std::size_t d = 0U; d < D; ++d) {
            gn += std::fabs(static_cast<double>(ge[row * D + d]));
        }
        EXPECT_GT(gn, 1.0e-3) << "chi_geom row " << row;
    }

    // Negative check: kPubEvPon (4U) MUST NOT activate chi_geom rows 63..65 regardless of meld_lo!
    std::vector<std::uint32_t> h_ev_pon(B * T, 0U);
    for (std::size_t b = 0U; b < B; ++b) {
        h_ev_pon[b * T + 0U] =
            1U | (mahcu::kPubEvPon << 2U) | (4U << 6U) | (1U << 13U) | (meld_los[b] << 16U);
    }
    d_ev.copy_from(h_ev_pon);
    g_emb.zero();
    launch_v72_event_gru_fwd(cublas, cfg, w, fv, ws, nullptr);
    launch_v72_event_gru_bwd(cublas, cfg, w, gv, ws, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cublasDestroy(cublas);

    const auto out_pon = d_out.copy_to();
    EXPECT_EQ(diff_l1(out_pon, 0U, 1U), 0.0);
    EXPECT_EQ(diff_l1(out_pon, 1U, 2U), 0.0);
    const auto ge_pon = g_emb.copy_to();
    for (std::size_t row : {63U, 64U, 65U}) {
        double gn = 0.0;
        for (std::size_t d = 0U; d < D; ++d) {
            gn += std::fabs(static_cast<double>(ge_pon[row * D + d]));
        }
        EXPECT_EQ(gn, 0.0) << "Pon must not write chi_geom row " << row;
    }
}
