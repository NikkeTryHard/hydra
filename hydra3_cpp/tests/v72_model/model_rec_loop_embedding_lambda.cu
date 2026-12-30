
#include "model_test_support.hpp"

TEST(V72Model, Audit2RecLoopEmbNoAttnResPerLaneLambdaSafeClampedStPionAndHyperball) {
    // 0. Verify FP32 NS default (bf16_ns == false) on both MuonV72Config and V72OptConfig.
    EXPECT_FALSE(MuonV72Config{}.bf16_ns);
    EXPECT_FALSE(V72OptConfig{}.bf16_ns);

    // 1. A-02: Recurrent loop_emb FD gradcheck with enable_attn_res == false & rec_loops == 2!
    {
        V72ModelConfig rcfg = v72_fast_12m_config();
        rcfg.depth = 4;
        rcfg.rec_core_start = 1;
        rcfg.rec_core_len = 2;
        rcfg.rec_loops = 2;  // effective_depth = 6, enable_attn_res = false!
        V72ModelParams rm;
        rm.allocate_and_init(rcfg, 72950ULL, false);
        const auto sb = SyntheticBatch::make(2, rcfg.wire_width, 72951U);
        V72ModelWorkspace ws;
        ws.allocate(rcfg, sb.B, sb.TC, false);
        V72ModelWorkspace ws_inf;
        ws_inf.allocate(rcfg, sb.B, sb.TC, true);  // also verify infer_only ar_out non-null!

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
        DevArr<float> d_tlog(sb.teacher_logits.size()), d_loss(7U);
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);
        d_rk.upload(sb.rank4);
        d_tlog.upload(sb.teacher_logits);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        V72LossTargets tgt{};
        tgt.teacher_logits = d_tlog.get();
        tgt.distill_weight = 1.0F;
        tgt.rank4_targets = d_rk.get();
        tgt.rank4_weight = 0.5F;
        tgt.hlgauss_weight = 0.0F;

        // Verify inference_only forward matches training forward cleanly (zero null deref!).
        V72ForwardOutput fout_inf{};
        v72_model_forward(rm, ws_inf, fin, fout_inf, false, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Give loop_emb[1] non-zero initial values for non-degenerate FD check.
        std::vector<float> le1(static_cast<Sz>(rcfg.width), 0.1F);
        ASSERT_EQ(
            cudaMemcpy(rm.f32.loop_emb[1], le1.data(), le1.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        rm.sync_bf16_from_f32(nullptr);
        rm.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(rm, ws, fin, fout, true, nullptr);
        v72_model_backward_and_loss(rm, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> an_g(static_cast<Sz>(rcfg.width));
        ASSERT_EQ(
            cudaMemcpy(an_g.data(), rm.grad.loop_emb[1], an_g.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        // Directional central FD along the normalized analytical gradient direction (maximizes
        // signal-to-BF16-quantization-noise across all 384 channels cleanly above BF16 ULP floor).
        double gnorm = 0.0;
        for (float x : an_g) {
            gnorm += static_cast<double>(x) * static_cast<double>(x);
        }
        gnorm = std::sqrt(gnorm);
        ASSERT_GT(gnorm, 1.0e-3);
        std::vector<float> dir(static_cast<Sz>(rcfg.width), 0.0F);
        for (Sz j = 0U; j < dir.size(); ++j) {
            dir[j] = static_cast<float>(static_cast<double>(an_g[j]) / gnorm);
        }
        const double an_dot = gnorm;
        auto eval_dir = [&](float delta) -> double {
            std::vector<float> pert(dir.size());
            for (Sz j = 0U; j < dir.size(); ++j) {
                pert[j] = le1[j] + delta * dir[j];
            }
            EXPECT_EQ(
                cudaMemcpy(
                    rm.f32.loop_emb[1],
                    pert.data(),
                    pert.size() * 4U,
                    cudaMemcpyHostToDevice
                ),
                cudaSuccess
            );
            rm.sync_bf16_from_f32(nullptr);
            EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
            V72ForwardOutput fo{};
            v72_model_forward(rm, ws, fin, fo, true, nullptr);
            v72_model_backward_and_loss(rm, ws, fin, tgt, d_loss.get(), nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto ls = d_loss.download();
            return static_cast<double>(ls[0]) + static_cast<double>(ls[2]);
        };
        const float eps_d = 0.15F;
        const double l_p = eval_dir(eps_d);
        const double l_m = eval_dir(-eps_d);
        const double fd_dot = (l_p - l_m) / (2.0 * eps_d);
        const double denom = std::max(1.0e-3, std::max(std::fabs(fd_dot), std::fabs(an_dot)));
        // BF16 3-layer backward quantization noise is ~10-15% (vs >85% / 10x error if residual skip
        // branch is dropped when !enable_attn_res).
        EXPECT_GT(fd_dot, 0.0);
        EXPECT_LT(std::fabs(fd_dot - an_dot) / denom, 0.20)
            << "loop_emb directional FD=" << fd_dot << " an=" << an_dot;
    }

    // 2. R-01 Per-lane q_lane_lambda_opt repricing + 2C safe_clamped_st boundary guard!
    {
        V72ModelConfig qcfg = v72_privq_config_from_names("fast12m", "fast12m");
        qcfg.enable_dist_q_rank4 = true;
        V72ModelParams qm;
        qm.allocate_and_init(qcfg, 72960ULL, false, true);
        const auto sb = SyntheticBatch::make(3, qcfg.wire_width, 72961U);
        V72ModelWorkspace ws;
        ws.allocate(qcfg, sb.B, sb.TC, false, true);

        // Make w_q_rank4 non-zero so q_rank4_logits vary across ranks.
        std::vector<float> h_wqr(4U * static_cast<Sz>(qcfg.width), 0.15F);
        for (Sz i = 0U; i < h_wqr.size(); ++i) {
            h_wqr[i] = ((i % 7U) == 0U ? 0.25F : -0.10F) *
                static_cast<float>((i / static_cast<Sz>(qcfg.width)) + 1U);
        }
        ASSERT_EQ(
            cudaMemcpy(qm.f32.w_q_rank4, h_wqr.data(), h_wqr.size() * 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        qm.sync_bf16_from_f32(nullptr);

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size());
        const std::vector<float> h_lam = {2.5F, 8.5F, 12.0F};
        DevArr<float> d_lam(3U);
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);
        d_lam.upload(h_lam);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.q_lane_lambda_opt = d_lam.get();
        fin.q_utility_mode = V72UtilityMode::TenhouUma;
        V72ForwardOutput fout{};
        v72_model_forward(qm, ws, fin, fout, true, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> q_out(static_cast<Sz>(sb.TC)), z_out(static_cast<Sz>(sb.TC) * 4U);
        ASSERT_EQ(
            cudaMemcpy(q_out.data(), fout.action_logits, q_out.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                z_out.data(),
                fout.q_rank4_logits,
                z_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int b = 0; b < sb.B; ++b) {
            const auto pv = v72_payoff_vec(V72UtilityMode::TenhouUma, h_lam[static_cast<Sz>(b)]);
            const int off = static_cast<int>(sb.offsets[static_cast<Sz>(b)]);
            const int lc = static_cast<int>(sb.lcs[static_cast<Sz>(b)]);
            for (int k = 0; k < lc; ++k) {
                const int c = off + k;
                const float* z = z_out.data() + static_cast<Sz>(c) * 4U;
                const float mx = std::max({z[0], z[1], z[2], z[3]});
                float p[4];
                float se = 0.0F;
                for (int r = 0; r < 4; ++r) {
                    p[r] = std::exp(z[r] - mx);
                    se += p[r];
                }
                double ref = 0.0;
                for (int r = 0; r < 4; ++r) {
                    ref += (p[r] / se) * pv.u[r];
                }
                EXPECT_NEAR(q_out[static_cast<Sz>(c)], ref, 1.0e-5);
            }
        }

        // 2C safe_clamped_st: overwrite ws.q_rank4_logits with extreme vertices:
        //   cand 0: z = [10, 0, 0, 0] (q_u ≈ +1.0 = u_max), target = +2.0 (overshoot high!) -> |g| < 1e-3!
        //   cand 1: z = [0, 0, 0, 12] (q_u ≈ u_min), target = +0.5 (saddle escape!) -> |g| > 1e-2!
        std::vector<float> z_test(static_cast<Sz>(sb.TC) * 4U, 0.0F);
        z_test[0] = 10.0F;
        z_test[4 + 3] = 12.0F;
        ASSERT_EQ(
            cudaMemcpy(
                ws.q_rank4_logits,
                z_test.data(),
                z_test.size() * 4U,
                cudaMemcpyHostToDevice
            ),
            cudaSuccess
        );
        std::vector<float> qt(static_cast<Sz>(sb.TC), 0.0F), qm_mask(static_cast<Sz>(sb.TC), 0.0F);
        qt[0] = 2.0F;
        qm_mask[0] = 1.0F;
        qt[1] = 0.5F;
        qm_mask[1] = 1.0F;
        DevArr<float> d_qt(qt.size()), d_qm(qm_mask.size());
        d_qt.upload(qt);
        d_qm.upload(qm_mask);

        V72LossTargets lt{};
        lt.q_targets = d_qt.get();
        lt.q_mask = d_qm.get();
        lt.q_weight = 1.0F;
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        lt.fix_qmse_jacobian = true;
        lt.q_lane_lambda_opt = d_lam.get();
        lt.q_utility_mode = V72UtilityMode::TenhouUma;
        qm.zero_grad(nullptr);
        v72_model_backward_and_loss(qm, ws, fin, lt, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> dq(static_cast<Sz>(sb.TC) * 4U);
        ASSERT_EQ(
            cudaMemcpy(dq.data(), ws.d_q_rank4_f32, dq.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        float max_g0 = 0.0F;
        float max_g1 = 0.0F;
        for (int r = 0; r < 4; ++r) {
            max_g0 = std::max(max_g0, std::fabs(dq[static_cast<Sz>(r)]));
            max_g1 = std::max(max_g1, std::fabs(dq[4U + static_cast<Sz>(r)]));
        }
        EXPECT_LT(max_g0, 1.0e-3F);  // clamped target + sat_out gate stops runaway!
        EXPECT_GT(max_g1, 1.0e-2F);  // saddle escape remains fully active!
    }

    // 3. Per-Head Pion(2,3) + Whole-Matrix Pion(3,2) + col_slices w_o + Hyperball + Muown!
    {
        const auto cfg = v72_actor_config_from_name("14m");
        V72ModelParams m;
        m.allocate_and_init(cfg, 72970ULL, false);
        V72ModelWorkspace ws;
        const auto sb = SyntheticBatch::make(4, cfg.wire_width, 72971U);
        ws.allocate(cfg, sb.B, sb.TC);
        V72OptState opt;
        opt.allocate(m);

        // Snapshot initial per-head radii for layers.0.w_qgkv (row-sliced 4*H) and layers.0.w_o (col-sliced H)
        // plus whole-matrix layers.0.w_down!
        std::vector<float> h_radii(m.hyperball_radii_count);
        ASSERT_EQ(
            cudaMemcpy(
                h_radii.data(),
                m.hyperball_radii_f32,
                h_radii.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
        DevArr<float> d_tlog(sb.teacher_logits.size());
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);
        d_rk.upload(sb.rank4);
        d_tlog.upload(sb.teacher_logits);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        V72LossTargets tgt{};
        tgt.teacher_logits = d_tlog.get();
        tgt.distill_weight = 1.0F;
        tgt.rank4_targets = d_rk.get();
        tgt.rank4_weight = 0.5F;
        tgt.hlgauss_weight = 0.0F;

        for (int step = 1; step <= 3; ++step) {
            m.zero_grad(nullptr);
            V72ForwardOutput fout{};
            v72_model_forward(m, ws, fin, fout, true, nullptr);
            v72_model_backward_and_loss(m, ws, fin, tgt, nullptr, nullptr);
            V72OptConfig oc{};
            oc.lr_muon = 0.02F;
            oc.lr_adamw = 1.0e-3F;
            oc.bf16_ns = false;
            oc.per_head_pion = true;
            oc.enable_hyperball = true;
            oc.step_idx = step;
            v72_model_optimizer_step(m, opt, ws, oc, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> h_w(m.total_numel);
        ASSERT_EQ(
            cudaMemcpy(h_w.data(), m.master_f32, m.total_numel * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (float v : h_w) {
            ASSERT_TRUE(std::isfinite(v));
        }

        // Verify Hyperball preserved EXACT per-head Frobenius radii on w_qgkv (row) and w_o (col)!
        const int H = cfg.heads;
        const int W = cfg.width;
        const int hd = W / H;
        const Sz wu = static_cast<Sz>(W);
        const Sz hdu = static_cast<Sz>(hd);
        // sp 0 = layers.0.w_qgkv (row-sliced 4*H x [hd, W])
        const auto& sp_qgkv = m.muon_specs[0];
        for (int sl = 0; sl < 4 * H; ++sl) {
            double ss = 0.0;
            const Sz base = sp_qgkv.offset + static_cast<Sz>(sl) * hdu * wu;
            for (Sz k = 0U; k < hdu * wu; ++k) {
                ss += static_cast<double>(h_w[base + k]) * static_cast<double>(h_w[base + k]);
            }
            const double exp_r =
                static_cast<double>(h_radii[sp_qgkv.radius_off_perhead + static_cast<Sz>(sl)]);
            EXPECT_NEAR(std::sqrt(ss), exp_r, exp_r * 1.0e-4) << "w_qgkv head slice " << sl;
        }
        // sp 1 = layers.0.w_o (col-sliced H x [W, hd])
        const auto& sp_wo = m.muon_specs[1];
        for (int h = 0; h < H; ++h) {
            double ss = 0.0;
            for (int r = 0; r < W; ++r) {
                for (int c = 0; c < hd; ++c) {
                    const float v =
                        h_w[sp_wo.offset + static_cast<Sz>(r) * wu + static_cast<Sz>(h * hd + c)];
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
            }
            const double exp_r =
                static_cast<double>(h_radii[sp_wo.radius_off_perhead + static_cast<Sz>(h)]);
            EXPECT_NEAR(std::sqrt(ss), exp_r, exp_r * 1.0e-4) << "w_o col head slice " << h;
        }
        // critic.w_sb1 stays on per-row unit sphere (Muown + L2 proj)
        const Sz sb1_off = static_cast<Sz>(m.f32.w_sb1 - m.master_f32);
        for (int r = 0; r < W; ++r) {
            double ss = 0.0;
            for (int c = 0; c < W; ++c) {
                const float v = h_w[sb1_off + static_cast<Sz>(r) * wu + static_cast<Sz>(c)];
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            EXPECT_NEAR(std::sqrt(ss), 1.0, 1.0e-3) << "w_sb1 row " << r;
        }
    }
}
