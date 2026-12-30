
#include "phase0_test_support.hpp"

TEST(V72Phase0, Wave4bHbspoV2BoundDrZeroBiasAndAbc2TvMask) {
    using namespace hydra3::v72;
    using Bf16 = __nv_bfloat16;

    // Part A: h_BSPO_v2 C^1 log-compressed d_h_dr exact <= 3|x| logit-grad bound on BOTH x > 0
    // and x < 0, C^1 continuity across r == r_max, non-zero bounded restoring gradient for
    // r > r_max, central FD check against loss_out, and exact r == 1.0 PPO equivalence.
    {
        const std::array<float, 2> x_vals = {1.7F, -1.7F};
        const std::array<float, 13> ratios = {
            0.05F,
            0.50F,
            0.85F,
            1.00F,
            1.08F,
            1.25F,
            1.60F,
            1.999F,
            2.000F,
            2.001F,
            2.05F,
            3.00F,
            8.00F
        };
        DevBuf<std::uint32_t> d_off(1U);
        DevBuf<std::uint8_t> d_lc(1U), d_ch(1U);
        DevBuf<float> d_logits(2U), d_old_lp(2U), d_q(2U), d_adv(1U), d_dl(2U), d_loss(2U);
        d_off.copy_from({0U});
        d_lc.copy_from({2U});
        d_ch.copy_from({0U});
        d_q.copy_from({0.0F, 0.0F});

        for (float x : x_vals) {
            d_adv.copy_from({x});
            float g_lp_1999 = 0.0F;
            float g_lp_2000 = 0.0F;
            float g_lp_2001 = 0.0F;
            for (float r_tgt : ratios) {
                // Use normalized p_old = [0.10, 0.90] so p_cur = r_tgt * 0.10 stays in (0, 1)
                // across all r_tgt in [0.05, 8.00]. Softmax VJP gives dL/dz_0 = (1 - p_cur) * dL/d(log pi_0).
                const float p_old0 = 0.10F;
                const float p_cur0 = r_tgt * p_old0;
                const float z0 = std::log(p_cur0);
                const float z1 = std::log(1.0F - p_cur0);
                const float old_lp0 = std::log(p_old0);
                const float old_lp1 = std::log(1.0F - p_old0);
                std::vector<float> h_z = {z0, z1};
                d_logits.copy_from(h_z);
                d_old_lp.copy_from({old_lp0, old_lp1});

                AllActionsQPrivConfig cfg{};
                cfg.batch = 1;
                cfg.alpha_q = 0.0F;
                cfg.clip_lo = 0.06F;
                cfg.clip_hi = 0.10F;
                cfg.dual_clip = 2.0F;
                cfg.dr_control_variate = false;
                cfg.use_hbspo = true;
                cfg.hbspo_eps_mult = 1.4F;
                cfg.hbspo_r_max = 2.0F;

                AllActionsQPrivViews vw{};
                vw.offsets = d_off.ptr;
                vw.legal_count = d_lc.ptr;
                vw.chosen_idx = d_ch.ptr;
                vw.logits = d_logits.ptr;
                vw.old_logp = d_old_lp.ptr;
                vw.q_priv = d_q.ptr;
                vw.adv_td_chosen = d_adv.ptr;
                vw.d_logits = d_dl.ptr;
                vw.loss_out = d_loss.ptr;

                d_loss.zero();
                launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                const auto g = d_dl.copy_to();

                // Recover exact dL/d(log pi_0) = dL/dz_0 / (1 - p_cur0).
                const float g_logp0 = g[0] / (1.0F - p_cur0);
                EXPECT_LE(std::fabs(g_logp0), 3.0F * std::fabs(x) + 1.0e-3F)
                    << "h_BSPO_v2 violated <= 3|x| bound for x=" << x << " r=" << r_tgt;
                if (std::fabs(r_tgt - 1.999F) < 1.0e-5F) {
                    g_lp_1999 = g_logp0;
                } else if (std::fabs(r_tgt - 2.000F) < 1.0e-5F) {
                    g_lp_2000 = g_logp0;
                } else if (std::fabs(r_tgt - 2.001F) < 1.0e-5F) {
                    g_lp_2001 = g_logp0;
                }
                if (r_tgt > 2.0005F) {
                    // C^1 log compression preserves smooth, non-zero, bounded restoring pullback
                    // dL/d(log pi) = -r_max * dh/dr_tilde = (0.5 if x>0 else 1.5) * r_max * |x|.
                    const float exp_g_lp =
                        ((x >= 0.0F) ? 0.5F : 1.5F) * cfg.hbspo_r_max * std::fabs(x);
                    EXPECT_GT(g_logp0, 0.0F)
                        << "restoring grad vanished for x=" << x << " r=" << r_tgt;
                    EXPECT_NEAR(g_logp0, exp_g_lp, 1.0e-4F)
                        << "C^1 pullback mismatch for x=" << x << " r=" << r_tgt;
                    EXPECT_NEAR(g[0], (1.0F - p_cur0) * exp_g_lp, 1.0e-4F);
                    EXPECT_NEAR(g[1], -g[0], 1.0e-5F);
                } else if (std::fabs(r_tgt - 1.0F) < 1.0e-5F) {
                    EXPECT_NEAR(g_logp0, -x, 1.0e-5F);
                }
                {
                    const float eps = 1.0e-3F;
                    d_logits.copy_from({z0 + eps, z1});
                    d_loss.zero();
                    launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    const float lp = d_loss.copy_to()[1];
                    d_logits.copy_from({z0 - eps, z1});
                    d_loss.zero();
                    launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    const float lm = d_loss.copy_to()[1];
                    const double fd = (static_cast<double>(lp) - static_cast<double>(lm)) /
                        (2.0 * static_cast<double>(eps));
                    EXPECT_NEAR(g[0], fd, 5.0e-3) << "FD mismatch x=" << x << " r=" << r_tgt;
                }
            }
            // C^1 continuity across r == r_max = 2.0 (zero cliff between 1.999, 2.000, and 2.001).
            EXPECT_NEAR(g_lp_2000, g_lp_1999, 5.0e-3F) << "C^1 left jump at r_max for x=" << x;
            EXPECT_NEAR(g_lp_2001, g_lp_2000, 1.0e-4F) << "C^1 right jump at r_max for x=" << x;
        }
    }

    // Part B: Exact off-policy DR-CV zero-bias cancellation under use_hbspo = true!
    {
        constexpr std::size_t kA = 4U;
        const std::vector<float> old_z = {1.1F, 0.2F, -0.8F, -1.7F};
        const std::vector<float> cur_z = {1.45F, -0.05F, -0.35F, -1.95F};  // r != 1 across actions
        const std::vector<float> q_true = {0.45F, -0.60F, 0.85F, -0.30F};
        const std::vector<float> q_bad = {-1.1F, 0.95F, -0.40F, 1.25F};

        double mx_o = old_z[0];
        for (float v : old_z) {
            mx_o = std::max(mx_o, static_cast<double>(v));
        }
        double se_o = 0.0;
        for (float v : old_z) {
            se_o += std::exp(static_cast<double>(v) - mx_o);
        }
        const double lz_o = mx_o + std::log(se_o);
        std::vector<float> old_lp(kA);
        std::vector<double> pi_old(kA);
        double v_bad = 0.0;
        for (std::size_t a = 0U; a < kA; ++a) {
            old_lp[a] = static_cast<float>(static_cast<double>(old_z[a]) - lz_o);
            pi_old[a] = std::exp(static_cast<double>(old_lp[a]));
            v_bad += pi_old[a] * static_cast<double>(q_bad[a]);
        }

        std::vector<std::uint32_t> h_off(kA);
        std::vector<std::uint8_t> h_lc(kA, static_cast<std::uint8_t>(kA));
        std::vector<std::uint8_t> h_ch(kA);
        std::vector<float> h_z(kA * kA), h_olp(kA * kA), h_q(kA * kA), h_adv(kA);
        for (std::size_t r = 0U; r < kA; ++r) {
            h_off[r] = static_cast<std::uint32_t>(r * kA);
            h_ch[r] = static_cast<std::uint8_t>(r);
            h_adv[r] = static_cast<float>(static_cast<double>(q_true[r]) - v_bad);
            for (std::size_t a = 0U; a < kA; ++a) {
                h_z[r * kA + a] = cur_z[a];
                h_olp[r * kA + a] = old_lp[a];
                h_q[r * kA + a] = q_bad[a];
            }
        }
        DevBuf<std::uint32_t> d_off(kA);
        DevBuf<std::uint8_t> d_lc(kA), d_ch(kA);
        DevBuf<float> d_z(kA * kA), d_olp(kA * kA), d_q(kA * kA), d_adv(kA), d_dl(kA * kA);
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_ch.copy_from(h_ch);
        d_z.copy_from(h_z);
        d_olp.copy_from(h_olp);
        d_q.copy_from(h_q);
        d_adv.copy_from(h_adv);

        auto run_dr = [&](float alpha_q) -> std::vector<double> {
            AllActionsQPrivConfig cfg{};
            cfg.batch = static_cast<int>(kA);
            cfg.alpha_q = alpha_q;
            cfg.adv_clip = 5.0F;
            cfg.clip_lo = 0.06F;
            cfg.clip_hi = 0.10F;
            cfg.dr_control_variate = true;
            cfg.use_hbspo = true;
            cfg.hbspo_eps_mult = 1.4F;
            cfg.hbspo_r_max = 2.0F;
            AllActionsQPrivViews vw{};
            vw.offsets = d_off.ptr;
            vw.legal_count = d_lc.ptr;
            vw.chosen_idx = d_ch.ptr;
            vw.logits = d_z.ptr;
            vw.old_logp = d_olp.ptr;
            vw.q_priv = d_q.ptr;
            vw.adv_td_chosen = d_adv.ptr;
            vw.d_logits = d_dl.ptr;
            launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto g = d_dl.copy_to();
            std::vector<double> eg(kA, 0.0);
            for (std::size_t k = 0U; k < kA; ++k) {
                for (std::size_t r = 0U; r < kA; ++r) {
                    eg[k] += pi_old[r] * static_cast<double>(g[r * kA + k]);
                }
            }
            return eg;
        };

        const auto eg_base = run_dr(0.0F);
        const auto eg_dr = run_dr(1.0F);
        for (std::size_t k = 0U; k < kA; ++k) {
            EXPECT_NEAR(eg_dr[k], eg_base[k], 1.0e-5) << "h_BSPO_v2 DR zero-bias failed k=" << k;
        }
    }

    // Part C: ABC-2 TV-lane & non-hero strict zero-mask check + ABC-1b distill FD gradcheck.
    {
        constexpr int kB = 4;
        std::vector<float> h_src(static_cast<std::size_t>(kB) * 16U, 0.0F);
        std::vector<Bf16> h_priv(static_cast<std::size_t>(kB) * 16U);
        // Row 0 & Row 3: valid hero rows; Row 1: zeroed TV held-out lane; Row 2: non-hero row.
        for (int s = 0; s < 4; ++s) {
            h_src[static_cast<std::size_t>(0 * 16 + s * 4 + (s & 3))] = 1.0F;
            h_src[static_cast<std::size_t>(2 * 16 + s * 4 + 0)] = 1.0F;
            h_src[static_cast<std::size_t>(3 * 16 + s * 4 + 1)] = 1.0F;
        }
        const std::array<float, 4> p_ref = {0.40F, 0.30F, 0.20F, 0.10F};
        for (int b = 0; b < kB; ++b) {
            for (int s = 0; s < 4; ++s) {
                for (int r = 0; r < 4; ++r) {
                    h_priv[static_cast<std::size_t>(b * 16 + s * 4 + r)] =
                        __float2bfloat16_rn(p_ref[static_cast<std::size_t>(r)]);
                }
            }
        }
        DevBuf<float> d_src(h_src.size()), d_dst(h_src.size());
        DevBuf<Bf16> d_priv(h_priv.size());
        DevBuf<std::uint8_t> d_hero(static_cast<std::size_t>(kB));
        d_src.copy_from(h_src);
        d_priv.copy_from(h_priv);
        d_hero.copy_from({1U, 1U, 0U, 1U});

        launch_v72_blend_actor_vh_rank4(
            {d_src.ptr, d_priv.ptr, d_hero.ptr, d_dst.ptr, kB, 0.5F},
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto out = d_dst.copy_to();
        for (int k = 0; k < 16; ++k) {
            // Row 1 (TV held-out, src sum == 0) & Row 2 (non-hero) MUST stay exact 0.0F!
            EXPECT_FLOAT_EQ(out[static_cast<std::size_t>(1 * 16 + k)], 0.0F);
            EXPECT_FLOAT_EQ(out[static_cast<std::size_t>(2 * 16 + k)], 0.0F);
        }
        // Row 0 seat 0: 0.5 * [1,0,0,0] + 0.5 * [0.4,0.3,0.2,0.1] = [0.7, 0.15, 0.10, 0.05]
        EXPECT_NEAR(out[0], 0.70F, 5.0e-3F);
        EXPECT_NEAR(out[1], 0.15F, 5.0e-3F);
        EXPECT_NEAR(out[2], 0.10F, 5.0e-3F);
        EXPECT_NEAR(out[3], 0.05F, 5.0e-3F);

        // ABC-1b distill kernel central FD check + non-hero zeroing.
        constexpr std::size_t kTC = 6U;
        DevBuf<std::uint32_t> d_off(2U);
        DevBuf<std::uint8_t> d_lc(2U), d_hm(2U);
        DevBuf<float> d_olp(kTC), d_z(kTC * 4U), d_dz(kTC * 4U), d_l2(2U);
        DevBuf<Bf16> d_qp_p(kTC * 4U);
        d_off.copy_from({0U, 4U});
        d_lc.copy_from({4U, 2U});
        d_hm.copy_from({1U, 0U});
        d_olp.copy_from({-0.3F, -1.6F, -3.5F, -5.0F, -0.7F, -0.7F});
        std::vector<float> h_z(kTC * 4U);
        std::vector<Bf16> h_qp_p(kTC * 4U);
        for (std::size_t i = 0U; i < kTC * 4U; ++i) {
            h_z[i] = 0.25F * std::sin(static_cast<float>(i) * 0.7F);
            h_qp_p[i] = __float2bfloat16_rn(p_ref[i & 3U]);
        }
        d_z.copy_from(h_z);
        d_qp_p.copy_from(h_qp_p);

        RlQPubRank4DistillBwdArgs qa{};
        qa.offsets = d_off.ptr;
        qa.legal_count = d_lc.ptr;
        qa.hero_mask = d_hm.ptr;
        qa.old_logp = d_olp.ptr;
        qa.actor_q_pub_logits = d_z.ptr;
        qa.priv_q_rk4_probs_bf16 = d_qp_p.ptr;
        qa.d_q_pub_out = d_dz.ptr;
        qa.loss_out2 = d_l2.ptr;
        qa.batch = 2;
        qa.weight = 0.25F;
        qa.p0 = 0.05F;
        qa.loss_scale = 0.5F;
        d_l2.zero();
        launch_v72_q_pub_rank4_distill_bwd(qa, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dz = d_dz.copy_to();
        for (std::size_t i = 16U; i < kTC * 4U; ++i) {
            EXPECT_FLOAT_EQ(dz[i], 0.0F);
        }
        const float eps = 2.0e-3F;
        for (std::size_t i = 0U; i < 16U; ++i) {
            const float orig = h_z[i];
            h_z[i] = orig + eps;
            d_z.copy_from(h_z);
            d_l2.zero();
            launch_v72_q_pub_rank4_distill_bwd(qa, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float lp = d_l2.copy_to()[0];
            h_z[i] = orig - eps;
            d_z.copy_from(h_z);
            d_l2.zero();
            launch_v72_q_pub_rank4_distill_bwd(qa, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const float lm = d_l2.copy_to()[0];
            h_z[i] = orig;
            d_z.copy_from(h_z);
            const double fd = (static_cast<double>(lp) - static_cast<double>(lm)) /
                (2.0 * static_cast<double>(eps));
            EXPECT_NEAR(dz[i], fd, 1.0e-3) << "Q_pub FD mismatch i=" << i;
        }
    }

    // Part D: Smooth GPA Eq. 12 displacement algebra + nonfinite freeze + primal x recovery.
    {
        constexpr std::size_t kN = 8U;
        const float mu_x = 0.9866F;
        const float mu_y = 0.65F;
        const std::vector<float> x0 = {1.0F, -2.0F, 0.5F, 3.0F, -1.5F, 0.25F, 4.0F, -0.75F};
        const std::vector<float> z0 = {0.4F, -1.2F, 0.9F, 2.1F, -0.8F, 0.60F, 3.2F, -1.10F};
        std::vector<float> y0(kN);
        std::vector<float> y_in(kN);
        const std::vector<float> d_in =
            {0.10F, -0.05F, 0.08F, -0.12F, 0.03F, -0.04F, 0.07F, -0.02F};
        for (std::size_t i = 0U; i < kN; ++i) {
            y0[i] = mu_y * x0[i] + (1.0F - mu_y) * z0[i];
            y_in[i] = y0[i] + d_in[i];
        }
        DevBuf<float> d_y(kN), d_z(kN), d_yold(kN), d_xrec(kN);
        DevBuf<std::uint32_t> d_nf(1U);
        d_y.copy_from(y_in);
        d_z.copy_from(z0);
        d_yold.copy_from(y0);
        d_nf.copy_from({0U});

        RlSmoothGpaEq12Args ga{};
        ga.y_f32 = d_y.ptr;
        ga.z_f32 = d_z.ptr;
        ga.y_old_f32 = d_yold.ptr;
        ga.nonfinite_dev_opt = d_nf.ptr;
        ga.total_numel = kN;
        ga.muon_numel = kN;
        ga.mu_x = mu_x;
        ga.mu_y = mu_y;
        ga.lr_muon = 1.0e-3F;
        ga.muon_wd = 0.01F;
        ga.use_muon = true;
        launch_v72_smooth_gpa_eq12(ga, nullptr);
        launch_v72_recover_gpa_primal_x({d_y.ptr, d_z.ptr, d_xrec.ptr, kN, mu_y}, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto z1 = d_z.copy_to();
        const auto y1 = d_y.copy_to();
        const auto x1 = d_xrec.copy_to();
        for (std::size_t i = 0U; i < kN; ++i) {
            const float dz = d_in[i] - ga.lr_muon * ga.muon_wd * z0[i];
            const float z_exp = z0[i] + dz;
            const float x_exp = mu_x * x0[i] + (1.0F - mu_x) * z_exp;
            const float y_exp = mu_y * x_exp + (1.0F - mu_y) * z_exp;
            EXPECT_NEAR(z1[i], z_exp, 1.0e-5F);
            EXPECT_NEAR(y1[i], y_exp, 1.0e-5F);
            EXPECT_NEAR(x1[i], x_exp, 1.0e-5F);
        }

        // Verify nonfinite freeze leaves both y and z bit-identical!
        d_nf.copy_from({1U});
        d_yold.copy_from(y1);
        launch_v72_smooth_gpa_eq12(ga, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto z2 = d_z.copy_to();
        const auto y2 = d_y.copy_to();
        for (std::size_t i = 0U; i < kN; ++i) {
            EXPECT_FLOAT_EQ(z2[i], z1[i]);
            EXPECT_FLOAT_EQ(y2[i], y1[i]);
        }
    }
}
