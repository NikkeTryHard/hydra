
#include "phase0_test_support.hpp"

TEST(V72Phase0, P11CertBottomWinMaskExemptionAndFwdKlAndDamaKl) {
    using namespace hydra3::v72;
    const std::uint16_t bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);

    // Part A: [P1-1] CertBottom Tsumo (tok[38, 114]) and still_4th_ends (tok[38, 116]) exempt
    // win_bit (0x80U) in launch_v72_logsoftmax_sample while normal wins stay win-masked.
    {
        constexpr int kB = 4;
        constexpr int kK = 3;
        constexpr std::size_t kTC = static_cast<std::size_t>(kB * kK);
        const std::vector<std::uint32_t> h_off = {0U, 3U, 6U, 9U};
        const std::vector<std::uint8_t> h_lc(kB, static_cast<std::uint8_t>(kK));
        const std::vector<float> h_logits(kTC, 0.0F);
        std::vector<std::int8_t> h_desc(kTC * 16U, 0);
        for (int b = 0; b < kB; ++b) {
            const std::size_t base = static_cast<std::size_t>(b * kK) * 16U;
            h_desc[base + 1U] = static_cast<std::int8_t>(
                (b == 2) ? mahcu::token_wire_detail::kKindRon : mahcu::token_wire_detail::kKindTsumo
            );
            h_desc[base + 16U + 1U] =
                static_cast<std::int8_t>(mahcu::token_wire_detail::kKindDiscard);
            h_desc[base + 32U + 1U] =
                static_cast<std::int8_t>(mahcu::token_wire_detail::kKindDiscard);
        }
        std::vector<std::uint16_t> h_tok(
            static_cast<std::size_t>(kB) * static_cast<std::size_t>(kV72PublicWireFloats),
            0U
        );
        const std::size_t stride = static_cast<std::size_t>(kV72PublicWireFloats);
        const std::size_t m38 = 38U * static_cast<std::size_t>(kV72PublicWireWidth);
        h_tok[1U * stride + m38 + 114U] = bf1;  // CertBottom Tsumo
        h_tok[2U * stride + m38 + 116U] = bf1;  // still_4th_ends
        h_tok[3U * stride + m38 + 114U] = bf1;  // tested with tok_pub_bf16_opt == nullptr

        DevBuf<std::uint32_t> d_off(kB);
        DevBuf<std::uint8_t> d_lc(kB), d_cw(kB);
        DevBuf<float> d_logits(kTC);
        DevBuf<std::int8_t> d_desc(kTC * 16U);
        DevBuf<std::uint16_t> d_tok(h_tok.size());
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_logits.copy_from(h_logits);
        d_desc.copy_from(h_desc);
        d_tok.copy_from(h_tok);

        RlSampleV72Views sv{};
        sv.logits = d_logits.ptr;
        sv.desc_i8 = d_desc.ptr;
        sv.offsets = d_off.ptr;
        sv.legal_count = d_lc.ptr;
        sv.cat_win_out = d_cw.ptr;
        sv.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
        launch_v72_logsoftmax_sample({kB, 0.0F, 0ULL, 1ULL, 0U}, sv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto cw = d_cw.copy_to();
        EXPECT_NE(cw[0] & 0x80U, 0U);
        EXPECT_EQ(cw[1] & 0x80U, 0U);
        EXPECT_EQ(cw[2] & 0x80U, 0U);
        EXPECT_EQ(cw[3] & 0x80U, 0U);

        sv.tok_pub_bf16_opt = nullptr;
        launch_v72_logsoftmax_sample({kB, 0.0F, 0ULL, 1ULL, 0U}, sv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto cw_legacy = d_cw.copy_to();
        EXPECT_NE(cw_legacy[3] & 0x80U, 0U);
    }

    // Part B: Win-masked Forward-KL KL(U || pi) exact analytical gradient + win-mask check.
    {
        constexpr int kB = 3;
        constexpr int kK = 4;
        constexpr std::size_t kTC = static_cast<std::size_t>(kB * kK);
        const std::vector<std::uint32_t> h_off = {0U, 4U, 8U};
        const std::vector<std::uint8_t> h_lc(kB, static_cast<std::uint8_t>(kK));
        const std::vector<std::uint8_t> h_cw = {0U, 0x81U, 0x82U};
        const std::vector<float> h_logits =
            {1.1F, -0.3F, 0.4F, -0.8F, 0.7F, 0.2F, -0.5F, 0.9F, -0.6F, 1.3F, 0.1F, -0.2F};
        std::vector<std::uint16_t> h_tok(
            static_cast<std::size_t>(kB) * static_cast<std::size_t>(kV72PublicWireFloats),
            0U
        );
        // Game 2 has win_bit=0x80U AND tok[38, 114]=1 -> defense-in-depth unmasks Forward-KL!
        h_tok
            [2U * static_cast<std::size_t>(kV72PublicWireFloats) +
             38U * static_cast<std::size_t>(kV72PublicWireWidth) + 114U] = bf1;

        DevBuf<std::uint32_t> d_off(kB);
        DevBuf<std::uint8_t> d_lc(kB), d_cw(kB);
        DevBuf<float> d_logits(kTC), d_dl(kTC);
        DevBuf<std::uint16_t> d_tok(h_tok.size());
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_cw.copy_from(h_cw);
        d_logits.copy_from(h_logits);
        d_tok.copy_from(h_tok);

        RlRegV72Config rc{};
        rc.batch = kB;
        rc.kl_ema_beta = 0.0F;
        rc.kl_bc_beta = 0.0F;
        rc.kl_old_beta = 0.0F;
        rc.kl_unif_beta = 0.0F;
        rc.ent_alpha0 = 0.0F;
        rc.ent_alpha1 = 0.0F;
        rc.ent_alpha2 = 0.0F;
        rc.ent_alpha3 = 0.0F;
        rc.kl_unif_fwd_w[0] = 0.012F;
        rc.kl_unif_fwd_w[1] = 0.020F;
        rc.kl_unif_fwd_w[2] = 0.030F;
        rc.loss_scale = 0.5F;

        RlRegV72Views rv{};
        rv.offsets = d_off.ptr;
        rv.legal_count = d_lc.ptr;
        rv.cat_win = d_cw.ptr;
        rv.logits = d_logits.ptr;
        rv.d_logits_io = d_dl.ptr;
        rv.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
        launch_v72_rl_reg_loss_bwd(rc, rv, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dl = d_dl.copy_to();

        auto check_game = [&](int g, float eff_w) {
            const std::size_t base = static_cast<std::size_t>(g * kK);
            double mx = h_logits[base];
            for (int a = 1; a < kK; ++a) {
                mx =
                    std::max(mx, static_cast<double>(h_logits[base + static_cast<std::size_t>(a)]));
            }
            double se = 0.0;
            for (int a = 0; a < kK; ++a) {
                se += std::exp(
                    static_cast<double>(h_logits[base + static_cast<std::size_t>(a)]) - mx
                );
            }
            for (int a = 0; a < kK; ++a) {
                const double p =
                    std::exp(
                        static_cast<double>(h_logits[base + static_cast<std::size_t>(a)]) - mx
                    ) /
                    se;
                const double exp_g =
                    static_cast<double>(eff_w) * (p - 1.0 / static_cast<double>(kK)) * 0.5;
                EXPECT_NEAR(dl[base + static_cast<std::size_t>(a)], exp_g, 1.0e-6)
                    << "g=" << g << " a=" << a;
            }
        };
        check_game(0, 0.012F);
        check_game(1, 0.0F);
        check_game(2, 0.030F);
    }

    // Part C: Conditional Tenpai Dama-vs-Riichi KL (two-sided + one-sided dama_yaku_live FD check).
    {
        constexpr int kK = 5;
        const std::vector<std::uint32_t> h_off = {0U};
        const std::vector<std::uint8_t> h_lc = {static_cast<std::uint8_t>(kK)};
        const std::vector<std::uint8_t> h_cw = {1U};
        std::vector<std::int8_t> h_desc(static_cast<std::size_t>(kK) * 16U, 0);
        auto set_desc = [&](int a, int kind, int face, int decl_rii) {
            const std::size_t row = static_cast<std::size_t>(a) * 16U;
            h_desc[row + 1U] = static_cast<std::int8_t>(kind);
            h_desc[row + 3U] = static_cast<std::int8_t>(face);
            h_desc[row + 6U] = static_cast<std::int8_t>(decl_rii);
        };
        set_desc(0, mahcu::token_wire_detail::kKindRiichiDiscard, 5, 1);
        set_desc(1, mahcu::token_wire_detail::kKindDiscard, 5, 0);
        set_desc(2, mahcu::token_wire_detail::kKindRiichiDiscard, 10, 1);
        set_desc(3, mahcu::token_wire_detail::kKindTsumogiri, 10, 0);
        set_desc(4, mahcu::token_wire_detail::kKindDiscard, 20, 0);  // junk fold

        std::vector<std::uint16_t> h_tok(static_cast<std::size_t>(kV72PublicWireFloats), 0U);
        // Only face 5 has dama_yaku_live >= 0.5; face 10 has 0.0.
        h_tok[5U * static_cast<std::size_t>(kV72PublicWireWidth) + 112U] = bf1;

        std::vector<float> h_logits = {1.2F, -0.5F, 0.8F, 0.1F, -0.9F};
        DevBuf<std::uint32_t> d_off(1);
        DevBuf<std::uint8_t> d_lc(1), d_cw(1);
        DevBuf<std::int8_t> d_desc(h_desc.size());
        DevBuf<std::uint16_t> d_tok(h_tok.size());
        DevBuf<float> d_logits(kK), d_dl(kK);
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_cw.copy_from(h_cw);
        d_desc.copy_from(h_desc);
        d_tok.copy_from(h_tok);
        d_logits.copy_from(h_logits);

        auto eval_rd_loss_host =
            [&](const std::vector<float>& z, bool one_sided, float p_t, float beta) {
                const auto lse2 = [](double a, double b) {
                    const double m = std::max(a, b);
                    return m + std::log(std::exp(a - m) + std::exp(b - m));
                };
                const double zd = one_sided ? static_cast<double>(z[1]) : lse2(z[1], z[3]);
                const double zr = one_sided ? static_cast<double>(z[0]) : lse2(z[0], z[2]);
                const double zdr = lse2(zd, zr);
                const double lpd = zd - zdr;
                const double lpr = zr - zdr;
                const double pt = static_cast<double>(p_t);
                const double loss = one_sided ? std::max(0.0, std::log(std::max(pt, 1.0e-6)) - lpd)
                                              : -(pt * lpd + (1.0 - pt) * lpr);
                return static_cast<double>(beta) * loss;
            };

        for (const bool one_sided : {false, true}) {
            RlRegV72Config rc{};
            rc.batch = 1;
            rc.kl_ema_beta = 0.0F;
            rc.kl_bc_beta = 0.0F;
            rc.ent_alpha0 = 0.0F;
            rc.ent_alpha1 = 0.0F;
            rc.ent_alpha2 = 0.0F;
            rc.ent_alpha3 = 0.0F;
            rc.kl_riichi_dama_beta = 0.25F;
            rc.p_dama_target = 0.35F;
            rc.kl_riichi_dama_one_sided = one_sided;
            rc.loss_scale = 1.0F;

            d_dl.zero();
            RlRegV72Views rv{};
            rv.offsets = d_off.ptr;
            rv.legal_count = d_lc.ptr;
            rv.cat_win = d_cw.ptr;
            rv.logits = d_logits.ptr;
            rv.d_logits_io = d_dl.ptr;
            rv.desc_i8_opt = d_desc.ptr;
            rv.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
            launch_v72_rl_reg_loss_bwd(rc, rv, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto an = d_dl.copy_to();
            EXPECT_FLOAT_EQ(an[4], 0.0F);
            if (one_sided) {
                EXPECT_FLOAT_EQ(an[2], 0.0F);
                EXPECT_FLOAT_EQ(an[3], 0.0F);
            }
            const float eps = 1.0e-3F;
            for (int a = 0; a < kK; ++a) {
                auto zp = h_logits;
                auto zm = h_logits;
                zp[static_cast<std::size_t>(a)] += eps;
                zm[static_cast<std::size_t>(a)] -= eps;
                const double fd = (eval_rd_loss_host(zp, one_sided, 0.35F, 0.25F) -
                                   eval_rd_loss_host(zm, one_sided, 0.35F, 0.25F)) /
                    (2.0 * static_cast<double>(eps));
                EXPECT_NEAR(an[static_cast<std::size_t>(a)], fd, 1.0e-4)
                    << "one_sided=" << one_sided << " a=" << a;
            }
        }
        // One-sided ReLU deadzone: when p_D > p_t (z[1] >> z[0]), all grads MUST be exact 0.0F!
        std::vector<float> h_dead = {0.0F, 2.0F, 0.8F, 0.1F, -0.9F};
        d_logits.copy_from(h_dead);
        d_dl.zero();
        RlRegV72Config rc_dead{};
        rc_dead.batch = 1;
        rc_dead.kl_ema_beta = 0.0F;
        rc_dead.kl_bc_beta = 0.0F;
        rc_dead.ent_alpha0 = 0.0F;
        rc_dead.ent_alpha1 = 0.0F;
        rc_dead.ent_alpha2 = 0.0F;
        rc_dead.ent_alpha3 = 0.0F;
        rc_dead.kl_riichi_dama_beta = 0.25F;
        rc_dead.p_dama_target = 0.35F;
        rc_dead.kl_riichi_dama_one_sided = true;
        rc_dead.loss_scale = 1.0F;
        RlRegV72Views rv_dead{};
        rv_dead.offsets = d_off.ptr;
        rv_dead.legal_count = d_lc.ptr;
        rv_dead.cat_win = d_cw.ptr;
        rv_dead.logits = d_logits.ptr;
        rv_dead.d_logits_io = d_dl.ptr;
        rv_dead.desc_i8_opt = d_desc.ptr;
        rv_dead.tok_pub_bf16_opt = reinterpret_cast<const __nv_bfloat16*>(d_tok.ptr);
        launch_v72_rl_reg_loss_bwd(rc_dead, rv_dead, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto dead_g = d_dl.copy_to();
        for (int a = 0; a < kK; ++a) {
            EXPECT_FLOAT_EQ(dead_g[static_cast<std::size_t>(a)], 0.0F);
        }
    }
}

TEST(V72Phase0, P12cDrPGateZeroBiasAndP14CriticEvHeroMask) {
    using namespace hydra3::v72;
    // Part A: [P1-2c] loss_out[0] * w_q + dr_p_gate_p0 exact zero bias & FD check.
    {
        constexpr std::size_t kA = 4U;
        const std::vector<float> logits = {1.5F, 0.2F, -1.2F, -2.4F};
        const std::vector<float> q_true = {0.3F, -0.7F, 0.9F, -0.4F};
        const std::vector<float> q_bad = {-0.8F, 1.1F, -0.5F, 1.3F};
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
        std::vector<std::uint32_t> h_off(kA);
        std::vector<std::uint8_t> h_lc(kA, static_cast<std::uint8_t>(kA));
        std::vector<std::uint8_t> h_ch(kA);
        std::vector<std::uint8_t> h_cw(kA, 2U);
        std::vector<float> h_logits(kA * kA), h_old_lp(kA * kA), h_q(kA * kA), h_adv(kA);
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
        DevBuf<std::uint8_t> d_lc(kA), d_ch(kA), d_cw(kA);
        DevBuf<float> d_logits(kA * kA), d_old_lp(kA * kA), d_q(kA * kA), d_adv(kA),
            d_dlogits(kA * kA), d_loss(2);
        d_off.copy_from(h_off);
        d_lc.copy_from(h_lc);
        d_ch.copy_from(h_ch);
        d_cw.copy_from(h_cw);
        d_logits.copy_from(h_logits);
        d_old_lp.copy_from(h_old_lp);
        d_q.copy_from(h_q);
        d_adv.copy_from(h_adv);

        AllActionsQPrivConfig cfg{};
        cfg.batch = static_cast<int>(kA);
        cfg.alpha_q = 1.0F;
        cfg.adv_clip = 10.0F;
        cfg.dr_control_variate = true;
        cfg.adaptive_cstar = true;
        cfg.cstar_cat[2] = 0.60F;
        cfg.dr_p_gate_p0 = 0.25F;
        AllActionsQPrivViews vw{};
        vw.offsets = d_off.ptr;
        vw.legal_count = d_lc.ptr;
        vw.chosen_idx = d_ch.ptr;
        vw.logits = d_logits.ptr;
        vw.old_logp = d_old_lp.ptr;
        vw.q_priv = d_q.ptr;
        vw.adv_td_chosen = d_adv.ptr;
        vw.d_logits = d_dlogits.ptr;
        vw.loss_out = d_loss.ptr;
        vw.cat_win = d_cw.ptr;

        launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g = d_dlogits.copy_to();
        for (std::size_t k = 0U; k < kA; ++k) {
            double eg = 0.0;
            for (std::size_t r = 0U; r < kA; ++r) {
                eg += pi[r] * static_cast<double>(g[r * kA + k]);
            }
            const double exact = -pi[k] * (static_cast<double>(q_true[k]) - v_true);
            EXPECT_NEAR(eg, exact, 1.0e-5) << "dr_p_gate_p0 bias k=" << k;
        }
        // Central FD check of weighted loss_out[0] + loss_out[1] under adaptive_cstar + dr_p_gate!
        auto eval_tot = [&]() -> double {
            d_loss.zero();
            launch_v72_all_actions_qpriv_loss(cfg, vw, nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ls = d_loss.copy_to();
            return static_cast<double>(ls[0]) + static_cast<double>(ls[1]);
        };
        const float eps = 2.0e-3F;
        for (std::size_t i = 0U; i < kA * kA; ++i) {
            const float orig = h_logits[i];
            h_logits[i] = orig + eps;
            d_logits.copy_from(h_logits);
            const double lp = eval_tot();
            h_logits[i] = orig - eps;
            d_logits.copy_from(h_logits);
            const double lm = eval_tot();
            h_logits[i] = orig;
            d_logits.copy_from(h_logits);
            const double fd = (lp - lm) / (2.0 * static_cast<double>(eps));
            EXPECT_NEAR(g[i], fd, 5.0e-3) << "i=" << i;
        }
    }

    // Part B: [P1-4] launch_v72_critic_ev_stats skips non-hero rows when hero_mask_opt != nullptr.
    {
        constexpr int kN = 4;
        const std::vector<float> h_pred = {1.0F, 999.0F, 3.0F, -999.0F};
        const std::vector<float> h_tgt = {1.0F, 0.0F, 3.0F, 0.0F};
        const std::vector<std::uint8_t> h_val = {1U, 1U, 1U, 1U};
        const std::vector<std::uint8_t> h_hero = {1U, 0U, 1U, 0U};
        DevBuf<float> d_pred(kN), d_tgt(kN);
        DevBuf<std::uint8_t> d_val(kN), d_hero(kN);
        DevBuf<double> d_st(6);
        d_pred.copy_from(h_pred);
        d_tgt.copy_from(h_tgt);
        d_val.copy_from(h_val);
        d_hero.copy_from(h_hero);
        launch_v72_critic_ev_stats(
            kN,
            d_pred.ptr,
            d_tgt.ptr,
            d_val.ptr,
            d_st.ptr,
            nullptr,
            d_hero.ptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto st = d_st.copy_to();
        EXPECT_DOUBLE_EQ(st[5], 2.0);
        EXPECT_DOUBLE_EQ(st[0], 4.0);
        EXPECT_DOUBLE_EQ(st[3], 0.0);
        EXPECT_DOUBLE_EQ(st[4], 0.0);
    }
}
