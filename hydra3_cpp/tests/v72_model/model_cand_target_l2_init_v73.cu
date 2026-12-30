
#include "model_test_support.hpp"

TEST(V72Model, CandDirectCandTargetReadingTargetAndB2PosWeightFdGradcheck) {
    V72ModelConfig cfg = v72_actor_config_from_name("4m");
    cfg.enable_cand_direct = true;
    cfg.enable_cand_target = true;
    cfg.enable_reading_heads = true;
    V72ModelParams m;
    m.allocate_and_init(cfg, 73601ULL, false);

    // Seed non-zero weights on w_cand_direct, cand_target.w/b, reading.* for non-degenerate FD.
    std::mt19937 rng(73602U);
    std::normal_distribution<float> nd(0.0F, 0.25F);
    auto seed_buf = [&](float* dev_ptr, Sz n) {
        std::vector<float> h(n);
        for (auto& x : h) {
            x = nd(rng);
        }
        ASSERT_EQ(cudaMemcpy(dev_ptr, h.data(), n * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    };
    seed_buf(m.f32.w_cand_direct, 13U * 16U);
    seed_buf(m.f32.w_cand_target, 4U * static_cast<Sz>(cfg.width));
    seed_buf(m.f32.b_cand_target, 4U);
    seed_buf(m.f32.w_read_opp, 8U * static_cast<Sz>(cfg.width));
    seed_buf(m.f32.b_read_opp, 8U);
    seed_buf(m.f32.w_read_tile, 3U * static_cast<Sz>(cfg.width));
    seed_buf(m.f32.b_read_tile, 3U);
    m.sync_bf16_from_f32(nullptr);

    const auto sb = SyntheticBatch::make(3, cfg.wire_width, 73603U);
    std::vector<Bf16> h_cf(static_cast<Sz>(sb.TC) * 16U);
    for (auto& x : h_cf) {
        x = __float2bfloat16(nd(rng));
    }
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);

    DevArr<Bf16> d_tok(sb.tokens.size()), d_cf(h_cf.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    DevArr<float> d_tlog(sb.teacher_logits.size()), d_b2w(sb.b2_wait.size()), d_loss(7U);
    d_tok.upload(sb.tokens);
    d_cf.upload(h_cf);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_tlog.upload(sb.teacher_logits);
    d_b2w.upload(sb.b2_wait);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();

    // 1. CandDirect exact FP32 FD gradcheck via distill KL loss (slot 0).
    {
        V72LossTargets tgt{};
        tgt.teacher_logits = d_tlog.get();
        tgt.distill_temp = 1.5F;
        tgt.distill_weight = 1.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;

        m.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> g_cd(13U * 16U);
        ASSERT_EQ(
            cudaMemcpy(g_cd.data(), m.grad.w_cand_direct, g_cd.size() * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const int kind0 = static_cast<int>(sb.desc[1]);
        const Sz idx = static_cast<Sz>(kind0 * 16 + 3);
        float orig = 0.0F;
        ASSERT_EQ(
            cudaMemcpy(&orig, m.f32.w_cand_direct + idx, 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        const float eps = 1.0e-2F;
        auto eval_kl = [&](float val) -> double {
            EXPECT_EQ(
                cudaMemcpy(m.f32.w_cand_direct + idx, &val, 4U, cudaMemcpyHostToDevice),
                cudaSuccess
            );
            EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
            V72ForwardOutput f_tmp{};
            v72_model_forward(m, ws, fin, f_tmp, true, nullptr);
            v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return static_cast<double>(d_loss.download()[0]);
        };
        const double fd = (eval_kl(orig + eps) - eval_kl(orig - eps)) / (2.0 * eps);
        ASSERT_EQ(
            cudaMemcpy(m.f32.w_cand_direct + idx, &orig, 4U, cudaMemcpyHostToDevice),
            cudaSuccess
        );
        const double an = static_cast<double>(g_cd[idx]);
        EXPECT_NEAR(an, fd, std::max(1.0e-3, 1.0e-2 * std::fabs(fd)));
    }

    // 2. B2 pos_weight=4.0 exact FD gradcheck on belief.b_b2_wait.
    {
        V72LossTargets tgt{};
        tgt.distill_weight = 0.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_targets = d_b2w.get();
        tgt.b2_wait_weight = 1.0F;
        tgt.b2_danger_weight = 0.0F;
        tgt.b2_pos_weight = 4.0F;

        m.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        float g_b0 = 0.0F;
        ASSERT_EQ(cudaMemcpy(&g_b0, m.grad.b_b2_wait, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        float orig = 0.0F;
        ASSERT_EQ(cudaMemcpy(&orig, m.f32.b_b2_wait, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        const float eps = 1.0e-2F;
        auto eval_b2 = [&](float val) -> double {
            EXPECT_EQ(cudaMemcpy(m.f32.b_b2_wait, &val, 4U, cudaMemcpyHostToDevice), cudaSuccess);
            EXPECT_EQ(cudaMemset(d_loss.get(), 0, 7U * 4U), cudaSuccess);
            V72ForwardOutput f_tmp{};
            v72_model_forward(m, ws, fin, f_tmp, true, nullptr);
            v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return static_cast<double>(d_loss.download()[5]);
        };
        const double fd = (eval_b2(orig + eps) - eval_b2(orig - eps)) / (2.0 * eps);
        ASSERT_EQ(cudaMemcpy(m.f32.b_b2_wait, &orig, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        EXPECT_NEAR(static_cast<double>(g_b0), fd, std::max(1.0e-4, 5.0e-3 * std::fabs(fd)));
    }

    // 3. CandTarget & ReadingTarget exact analytical vs CPU-reference loss FD check.
    {
        std::vector<float> h_ct(static_cast<Sz>(sb.TC) * 4U, 0.0F);
        for (int c = 0; c < sb.TC; ++c) {
            h_ct[static_cast<Sz>(c) * 4U + 0U] = (c & 1) ? 1.0F : 0.0F;
            h_ct[static_cast<Sz>(c) * 4U + 1U] = ((c % 3) == 0) ? 1.0F : 0.0F;
            h_ct[static_cast<Sz>(c) * 4U + 2U] = ((c % 4) == 0) ? 1.0F : 0.0F;
            h_ct[static_cast<Sz>(c) * 4U + 3U] = (c & 1) ? 2.2F : -0.3F;  // tests >1 & <1 Huber!
        }
        std::vector<float> h_ropp(static_cast<Sz>(sb.B) * 3U * 8U, 0.0F);
        for (int r = 0; r < sb.B * 3; ++r) {
            auto* row = &h_ropp[static_cast<Sz>(r) * 8U];
            row[0] = (r & 1) ? 1.0F : 0.0F;
            row[1 + (r % 4)] = 1.0F;
            row[5] = ((r % 2) == 0) ? 1.0F : 0.0F;
            row[6] = 0.8F;
            row[7] = 0.05F;
        }
        std::vector<float> h_rtile(static_cast<Sz>(sb.B) * 34U * 3U, 0.0F);
        for (int r = 0; r < sb.B * 34; ++r) {
            auto* row = &h_rtile[static_cast<Sz>(r) * 3U];
            row[0] = ((r % 4) == 0) ? 0.9F : 0.1F;
            row[1] = ((r % 5) == 0) ? 1.0F : 0.0F;
            row[2] = ((r % 7) == 0) ? 1.0F : 0.0F;
        }
        DevArr<float> d_ct(h_ct.size()), d_ropp(h_ropp.size()), d_rtile(h_rtile.size());
        d_ct.upload(h_ct);
        d_ropp.upload(h_ropp);
        d_rtile.upload(h_rtile);

        V72LossTargets tgt{};
        tgt.distill_weight = 0.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;
        tgt.cand_target_targets = d_ct.get();
        tgt.cand_target_weight = 1.0F;
        tgt.read_opp_targets = d_ropp.get();
        tgt.read_tile_targets = d_rtile.get();
        tgt.read_target_weight = 1.0F;

        m.zero_grad(nullptr);
        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        v72_model_backward_and_loss(m, ws, fin, tgt, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        std::vector<float> ct_out(h_ct.size()), ro_out(h_ropp.size()), rt_out(h_rtile.size());
        ASSERT_EQ(
            cudaMemcpy(
                ct_out.data(),
                fo.cand_target_logits,
                ct_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                ro_out.data(),
                fo.read_opp_logits,
                ro_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                rt_out.data(),
                fo.read_tile_logits,
                rt_out.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        std::vector<float> g_ctb(4U), g_rob(8U), g_rtb(3U);
        ASSERT_EQ(
            cudaMemcpy(g_ctb.data(), m.grad.b_cand_target, 16U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(g_rob.data(), m.grad.b_read_opp, 32U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(g_rtb.data(), m.grad.b_read_tile, 12U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );

        // Exact analytical CPU verification for cand_target.b[0..3]
        double ref_ctb[4] = {};
        for (int c = 0; c < sb.TC; ++c) {
            const double sc = 0.25 / static_cast<double>(sb.TC);
            for (int k = 0; k < 3; ++k) {
                const double x = ct_out[static_cast<Sz>(c * 4 + k)];
                const double y = h_ct[static_cast<Sz>(c * 4 + k)];
                ref_ctb[k] += sc * ((1.0 / (1.0 + std::exp(-x))) - y);
            }
            const double d3 = ct_out[static_cast<Sz>(c * 4 + 3)] - h_ct[static_cast<Sz>(c * 4 + 3)];
            ref_ctb[3] += sc * (std::fabs(d3) > 1.0 ? std::copysign(1.0, d3) : d3);
        }
        for (int k = 0; k < 4; ++k) {
            EXPECT_NEAR(g_ctb[static_cast<Sz>(k)], ref_ctb[k], 1.0e-5)
                << "cand_target.b[" << k << "]";
        }

        // Exact analytical CPU verification for reading.b_opp_seat[0..7] & b_tile_dpts[0..2]
        double ref_rob[8] = {};
        const double sc_o = 1.0 / (8.0 * static_cast<double>(sb.B * 3));
        for (int r = 0; r < sb.B * 3; ++r) {
            const float* x = ro_out.data() + static_cast<Sz>(r * 8);
            const float* y = h_ropp.data() + static_cast<Sz>(r * 8);
            ref_rob[0] += sc_o * ((1.0 / (1.0 + std::exp(-x[0]))) - y[0]);
            const double mx = std::max({x[1], x[2], x[3], x[4]});
            double es[4];
            double esum = 0.0;
            for (int k = 0; k < 4; ++k) {
                es[k] = std::exp(x[1 + k] - mx);
                esum += es[k];
            }
            for (int k = 0; k < 4; ++k) {
                ref_rob[1 + k] += 0.25 * sc_o * (es[k] / esum - y[1 + k]);
            }
            ref_rob[5] += sc_o * ((1.0 / (1.0 + std::exp(-x[5]))) - y[5]);
            const double d6 = x[6] - y[6];
            const double d7 = x[7] - y[7];
            ref_rob[6] += 2.0 * sc_o * (std::fabs(d6) > 0.25 ? std::copysign(0.25, d6) : d6);
            ref_rob[7] += 2.0 * sc_o * (std::fabs(d7) > 0.25 ? std::copysign(0.25, d7) : d7);
        }
        for (int k = 0; k < 8; ++k) {
            EXPECT_NEAR(g_rob[static_cast<Sz>(k)], ref_rob[k], 1.0e-5) << "read_opp.b[" << k << "]";
        }

        double ref_rtb[3] = {};
        const double sc_t = 1.0 / (8.0 * static_cast<double>(sb.B * 34));
        for (int r = 0; r < sb.B * 34; ++r) {
            const float* x = rt_out.data() + static_cast<Sz>(r * 3);
            const float* y = h_rtile.data() + static_cast<Sz>(r * 3);
            const double wd = (y[1] > 0.5F || y[2] > 0.5F) ? 4.0 : 1.0;
            const double d0 = x[0] - y[0];
            ref_rtb[0] += 4.0 * wd * sc_t * (std::fabs(d0) > 0.25 ? std::copysign(0.25, d0) : d0);
            const double p1 = 1.0 / (1.0 + std::exp(-x[1]));
            const double p2 = 1.0 / (1.0 + std::exp(-x[2]));
            ref_rtb[1] += 0.5 * sc_t * (p1 * (1.0 + 3.0 * y[1]) - 4.0 * y[1]);
            ref_rtb[2] += 0.5 * sc_t * (p2 * (1.0 + 3.0 * y[2]) - 4.0 * y[2]);
        }
        for (int k = 0; k < 3; ++k) {
            EXPECT_NEAR(g_rtb[static_cast<Sz>(k)], ref_rtb[k], 1.0e-5)
                << "read_tile.b[" << k << "]";
        }
    }
}

TEST(V72Model, L2InitV73LrMultAndHuberQMse) {
    // 1. L2-Init snapshot/save/load + exact decay on Muon (non-sphere) & Region-B (WD lanes only)
    {
        const V72ModelConfig cfg = v72_actor_config_from_name("5m");
        V72ModelParams m;
        m.allocate_and_init(cfg, 73701ULL, false);
        m.snapshot_init_f32(nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_NE(m.init_f32, nullptr);

        const std::string init_path = hydra3::v72::test_util::tmp_path("test_v72_init.safetensors");
        m.save_init_safetensors(init_path);

        V72ModelParams m2;
        m2.allocate_and_init(cfg, 73702ULL, false);
        m2.load_init_safetensors(init_path);
        std::vector<float> hi1(m.total_numel), hi2(m2.total_numel);
        ASSERT_EQ(
            cudaMemcpy(hi1.data(), m.init_f32, m.total_numel * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(hi2.data(), m2.init_f32, m2.total_numel * 4U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        EXPECT_EQ(hi1, hi2);
        std::filesystem::remove(init_path);

        // Set master = init + 1.0 on specific elements, grad = 0, run step with l2_init_wd=0.2, wd=0.
        V72ModelWorkspace ws;
        ws.allocate(cfg, 2, 16, true);
        V72OptState opt;
        opt.allocate(m);
        m.zero_grad(nullptr);

        auto read_f = [&](const float* p) -> float {
            float v = 0.0F;
            EXPECT_EQ(cudaMemcpy(&v, p, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
            return v;
        };
        auto write_f = [&](float* p, float v) {
            EXPECT_EQ(cudaMemcpy(p, &v, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        };

        const float w_wo_init = read_f(m.init_f32 + (m.f32.layers[0].w_o - m.master_f32));
        const float w_stem_init = read_f(m.init_f32 + (m.f32.w_stem - m.master_f32));
        const float w_gam_init = read_f(m.init_f32 + (m.f32.gamma_stem - m.master_f32));
        const float w_sb1_row0 = read_f(m.f32.w_sb1);

        write_f(m.f32.layers[0].w_o, w_wo_init + 1.0F);
        write_f(m.f32.w_stem, w_stem_init + 1.0F);
        write_f(m.f32.gamma_stem, w_gam_init + 1.0F);

        V72OptConfig oc{};
        oc.lr_muon = 0.05F;
        oc.lr_adamw = 0.05F;
        oc.muon_wd = 0.0F;
        oc.adam_wd = 0.0F;
        oc.l2_init_wd = 0.2F;
        oc.max_grad_norm = 0.0F;
        oc.step_idx = 1;
        v72_model_optimizer_step(m, opt, ws, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        // Muon non-sphere (w_o): w_init + 1.0 - 0.05 * 0.2 * 1.0 = w_init + 0.99.
        EXPECT_NEAR(read_f(m.f32.layers[0].w_o), w_wo_init + 0.99F, 1.0e-5F);
        // Region-B WD lane (stem.w): w_init + 1.0 - 0.05 * 0.2 * 1.0 = w_init + 0.99.
        EXPECT_NEAR(read_f(m.f32.w_stem), w_stem_init + 0.99F, 1.0e-5F);
        // Region-B no-WD lane (stem.gamma): strictly exempt -> stays w_init + 1.0!
        EXPECT_FLOAT_EQ(read_f(m.f32.gamma_stem), w_gam_init + 1.0F);
        // SimBaV2 unit-sphere row (w_sb1): strictly exempt!
        EXPECT_NEAR(read_f(m.f32.w_sb1), w_sb1_row0, 1.0e-5F);
    }

    // 2. v73_new_layer_lr_mult (Region A + Region B) & event_gru_dw_lr_mult (non-hardcoded!).
    {
        const V72ModelConfig cfg = v72_actor_config_from_name("5m");
        V72ModelParams m;
        m.allocate_and_init(cfg, 73710ULL, false);
        V72ModelWorkspace ws;
        ws.allocate(cfg, 2, 16, true);
        V72OptState opt;
        opt.allocate(m);

        ASSERT_EQ(cudaMemset(m.master_f32, 0, m.total_numel * 4U), cudaSuccess);
        ASSERT_EQ(cudaMemset(m.grad_f32, 0, m.total_numel * 4U), cudaSuccess);
        const float one = 1.0F;
        for (float* gp :
             {m.grad.w_glob,
              m.grad.w_hero_seat,
              m.grad.w_stem,
              m.grad.w_stem_ext,
              m.grad.chi_geom_emb,
              m.grad.w_cand_feat,
              m.grad.eg_dw1_w,
              m.grad.eg_gru_wx}) {
            ASSERT_EQ(cudaMemcpy(gp, &one, 4U, cudaMemcpyHostToDevice), cudaSuccess);
        }

        V72OptConfig oc{};
        oc.lr_muon = 1.0e-3F;
        oc.lr_adamw = 1.0e-3F;
        oc.muon_wd = 0.0F;
        oc.adam_wd = 0.0F;
        oc.max_grad_norm = 0.0F;
        oc.event_gru_dw_lr_mult = 3.0F;
        oc.v73_new_layer_lr_mult = 4.5F;
        oc.step_idx = 1;
        v72_model_optimizer_step(m, opt, ws, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto read_f = [&](const float* p) -> float {
            float v = 0.0F;
            EXPECT_EQ(cudaMemcpy(&v, p, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
            return v;
        };
        const float dw_glob = std::fabs(read_f(m.f32.w_glob));
        const float dw_hero = std::fabs(read_f(m.f32.w_hero_seat));
        ASSERT_GT(dw_glob, 1.0e-5F);
        EXPECT_NEAR(dw_hero / dw_glob, 4.5F, 1.0e-3F);

        EXPECT_NEAR(read_f(m.f32.w_stem), -1.0e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.w_stem_ext), -4.5e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.chi_geom_emb), -4.5e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.w_cand_feat), -4.5e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.eg_dw1_w), -3.0e-3F, 1.0e-6F);
        EXPECT_NEAR(read_f(m.f32.eg_gru_wx), -1.0e-3F, 1.0e-6F);
    }

    // 3. Tier-A Huber q_huber_delta on BOTH scalar launch_v72_cand_mse_loss_bwd & DistQRank4 PrivQ.
    {
        // 3a. Scalar launch_v72_cand_mse_loss_bwd
        const std::vector<float> h_pred = {1.5F, -0.2F, -2.0F, 0.3F};
        const std::vector<float> h_tgt = {0.0F, 0.0F, 0.0F, 0.0F};
        DevArr<float> d_p(4U), d_t(4U), d_g(4U), d_l(1U);
        d_p.upload(h_pred);
        d_t.upload(h_tgt);
        launch_v72_cand_mse_loss_bwd(
            {4, 1.0F, 0.5F},
            d_p.get(),
            d_t.get(),
            nullptr,
            d_g.get(),
            d_l.get(),
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto g = d_g.download();
        const auto l = d_l.download();
        EXPECT_NEAR(g[0], 0.5F / 4.0F, 1.0e-6F);  // |1.5| > 0.5 -> +0.5/4
        EXPECT_NEAR(g[1], -0.2F / 4.0F, 1.0e-6F);  // |-0.2| <= 0.5 -> -0.2/4
        EXPECT_NEAR(g[2], -0.5F / 4.0F, 1.0e-6F);  // |-2.0| > 0.5 -> -0.5/4
        EXPECT_NEAR(g[3], 0.3F / 4.0F, 1.0e-6F);  // |0.3| <= 0.5 -> +0.3/4
        const float exp_l =
            (0.5F * (1.5F - 0.25F) + 0.5F * 0.04F + 0.5F * (2.0F - 0.25F) + 0.5F * 0.09F) / 4.0F;
        EXPECT_NEAR(l[0], exp_l, 1.0e-6F);

        // 3b. Distributional PrivQ DistQRank4 q_mse Huber(delta = 0.5)
        V72ModelConfig qcfg = v72_privq_config_from_names("5m", "5m");
        qcfg.enable_dist_q_rank4 = true;
        V72ModelParams qm;
        qm.allocate_and_init(qcfg, 73720ULL, false);
        const auto sb = SyntheticBatch::make(2, qcfg.wire_width, 73721U);
        V72ModelWorkspace wsq;
        wsq.allocate(qcfg, sb.B, sb.TC);

        DevArr<Bf16> d_tok(sb.tokens.size());
        DevArr<std::int8_t> d_desc(sb.desc.size());
        DevArr<std::uint32_t> d_off(sb.offsets.size());
        DevArr<std::uint8_t> d_lc(sb.lcs.size());
        d_tok.upload(sb.tokens);
        d_desc.upload(sb.desc);
        d_off.upload(sb.offsets);
        d_lc.upload(sb.lcs);

        V72ForwardInput fin{};
        fin.batch = sb.B;
        fin.total_cands = sb.TC;
        fin.tokens_bf16 = d_tok.get();
        fin.desc_i8 = d_desc.get();
        fin.offsets = d_off.get();
        fin.legal_count = d_lc.get();
        fin.q_payoff = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce);

        V72ForwardOutput fo{};
        v72_model_forward(qm, wsq, fin, fo, true, nullptr);
        // Zero q_rank4_logits => uniform p = [0.25]*4 => q_u = 0.25*(1+0.6+0-1.2) = +0.1.
        // Target = -1.2 => diff = +1.3 > delta=0.5 => clamped grad dq_u = +0.5 * scale!
        std::vector<float> h_qt(static_cast<Sz>(sb.TC), -1.2F);
        std::vector<float> h_qmask(static_cast<Sz>(sb.TC), 0.0F);
        h_qmask[0] = 1.0F;
        DevArr<float> d_qt(h_qt.size()), d_qm(h_qmask.size()), d_qloss(7U);
        d_qt.upload(h_qt);
        d_qm.upload(h_qmask);

        V72LossTargets lt{};
        lt.q_targets = d_qt.get();
        lt.q_mask = d_qm.get();
        lt.q_weight = 1.0F;
        lt.q_huber_delta = 0.5F;
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        qm.zero_grad(nullptr);
        v72_model_backward_and_loss(qm, wsq, fin, lt, d_qloss.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto ls = d_qloss.download();
        // diff = 0.1 - (-1.2) = 1.3; Huber(1.3, 0.5) = 0.5 * (1.3 - 0.25) = 0.525.
        EXPECT_NEAR(ls[5], 0.525F, 1.0e-5F);
        std::vector<float> dq(4U);
        ASSERT_EQ(
            cudaMemcpy(dq.data(), wsq.d_q_rank4_f32, 16U, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        // Exact softmax Jacobian at uniform p=0.25 with dq_u = +0.5: 0.5 * 0.25 * (u_r - 0.1).
        const auto pv = fin.q_payoff;
        for (int r = 0; r < 4; ++r) {
            EXPECT_NEAR(dq[static_cast<Sz>(r)], 0.5F * 0.25F * (pv.u[r] - 0.1F), 1.0e-5F);
        }
    }
}
