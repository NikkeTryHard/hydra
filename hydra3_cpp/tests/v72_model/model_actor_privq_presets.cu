#include "model_test_support.hpp"

TEST(V72Model, Actor54MForwardBackwardOverfitAndSafetensorsRoundtrip) {
    const auto cfg = v72_actor_54m_config();
    V72ModelParams model;
    model.allocate_and_init(cfg, 72001ULL, true);
    EXPECT_GT(model.total_numel, 48000000U);
    EXPECT_LT(model.total_numel, 56000000U);
    std::printf(
        "[v7.2-54M Actor] exact param count = %zu (muon=%zu, adamw=%zu)\n",
        model.total_numel,
        model.muon_numel,
        model.adamw_numel
    );

    const auto sb = SyntheticBatch::make(8, cfg.wire_width, 72002U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(model);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(sb.events.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk4(sb.rank4.size());
    DevArr<std::int32_t> d_evl(sb.ev_lens.size());
    DevArr<float> d_tlog(sb.teacher_logits.size()), d_hlg(sb.hlgauss.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_b2w(sb.b2_wait.size()), d_b2d(sb.b2_danger.size()), d_loss(7);

    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(sb.events);
    d_evl.upload(sb.ev_lens);
    d_tlog.upload(sb.teacher_logits);
    d_rk4.upload(sb.rank4);
    d_hlg.upload(sb.hlgauss);
    d_rs.upload(sb.row_sums);
    d_cs.upload(sb.col_sums);
    d_b1.upload(sb.b1_counts);
    d_b2w.upload(sb.b2_wait);
    d_b2d.upload(sb.b2_danger);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    fin.events_u32 = d_ev.get();
    fin.event_lens = d_evl.get();
    fin.event_seq_len = sb.T_ev;
    fin.cd1_row_sums_4 = d_rs.get();
    fin.cd1_col_sums_37 = d_cs.get();

    V72LossTargets tgt{};
    tgt.teacher_logits = d_tlog.get();
    tgt.distill_temp = 1.5F;
    tgt.distill_weight = 1.0F;
    tgt.rank4_targets = d_rk4.get();
    tgt.rank4_weight = 0.5F;
    tgt.hlgauss_targets = d_hlg.get();
    tgt.hlgauss_weight = 0.25F;
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 0.2F;
    tgt.b2_wait_targets = d_b2w.get();
    tgt.b2_wait_weight = 0.2F;
    tgt.b2_danger_targets = d_b2d.get();
    tgt.b2_danger_weight = 0.2F;

    float first_kl = 0.0F;
    float last_kl = 0.0F;
    float first_rk4 = 0.0F;
    float last_rk4 = 0.0F;
    for (int step = 1; step <= 18; ++step) {
        model.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(model, ws, fin, fout, true, nullptr);
        v72_model_backward_and_loss(model, ws, fin, tgt, d_loss.get(), nullptr);

        V72OptConfig ocfg{};
        ocfg.lr_muon = 3.0e-3F;
        ocfg.lr_adamw = 3.0e-3F;
        ocfg.step_idx = step;
        v72_model_optimizer_step(model, opt, ws, ocfg, nullptr);
        model.update_ema(0.99F, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto losses = d_loss.download();
        for (int i = 0; i < 7; ++i) {
            ASSERT_TRUE(std::isfinite(losses[static_cast<Sz>(i)])) << "nonfinite loss slot " << i;
        }
        if (step == 1) {
            first_kl = losses[0];
            first_rk4 = losses[2];
        }
        last_kl = losses[0];
        last_rk4 = losses[2];
    }
    std::printf(
        "[v7.2-54M overfit 12 steps] kl: %.4f -> %.4f | rk4: %.4f -> %.4f\n",
        first_kl,
        last_kl,
        first_rk4,
        last_rk4
    );
    EXPECT_LT(last_kl, first_kl * 0.5F);
    EXPECT_LT(last_rk4, first_rk4 * 0.6F);

    // Safetensors save & reload bit-exact check (sync deterministic RTN BF16 mirror before compare)
    const std::string ckpt_path = hydra3::v72::test_util::tmp_path("test_v72_54m.safetensors");
    model.save_safetensors(ckpt_path, false);
    model.sync_bf16_from_f32(nullptr);
    V72ModelParams reloaded;
    reloaded.allocate_and_init(cfg, 99999ULL, false);
    reloaded.load_safetensors(ckpt_path, false);

    V72ForwardOutput out_a{}, out_b{};
    v72_model_forward(model, ws, fin, out_a, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> logits_a(static_cast<Sz>(sb.TC));
    ASSERT_EQ(
        cudaMemcpy(
            logits_a.data(),
            out_a.action_logits,
            static_cast<Sz>(sb.TC) * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    v72_model_forward(reloaded, ws, fin, out_b, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> logits_b(static_cast<Sz>(sb.TC));
    ASSERT_EQ(
        cudaMemcpy(
            logits_b.data(),
            out_b.action_logits,
            static_cast<Sz>(sb.TC) * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (Sz i = 0U; i < logits_a.size(); ++i) {
        EXPECT_FLOAT_EQ(logits_a[i], logits_b[i]);
    }
    std::filesystem::remove(ckpt_path);
}

TEST(V72Model, PrivQCriticAndFast12MOverfit) {
    // 1. Privileged Q-Critic (wire_width=104, zero-init Q-head, linear Q outputs)
    const auto qcfg = v72_priv_qcritic_config();
    V72ModelParams qmodel;
    qmodel.allocate_and_init(qcfg, 72010ULL, false);
    std::printf("[v7.2-PrivQCritic] exact param count = %zu\n", qmodel.total_numel);

    const auto sb = SyntheticBatch::make(6, qcfg.wire_width, 72011U);
    V72ModelWorkspace ws;
    ws.allocate(qcfg, sb.B, sb.TC);
    V72OptState opt;
    opt.allocate(qmodel);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk4(sb.rank4.size());
    DevArr<float> d_qt(sb.q_targets.size()), d_loss(7);
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_rk4.upload(sb.rank4);
    d_qt.upload(sb.q_targets);

    V72ForwardInput fin{};
    fin.batch = sb.B;
    fin.total_cands = sb.TC;
    fin.tokens_bf16 = d_tok.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();

    V72LossTargets tgt{};
    tgt.q_targets = d_qt.get();
    tgt.q_weight = 1.0F;
    tgt.rank4_targets = d_rk4.get();
    tgt.rank4_weight = 0.5F;
    tgt.hlgauss_weight = 0.0F;

    float q0 = 0.0F, q1 = 0.0F;
    for (int step = 1; step <= 10; ++step) {
        qmodel.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(qmodel, ws, fin, fout, true, nullptr);
        if (step == 1) {
            // Verify zero-init Q-head emits exact 0.0 at init!
            std::vector<float> init_q(static_cast<Sz>(sb.TC));
            ASSERT_EQ(
                cudaMemcpy(
                    init_q.data(),
                    fout.action_logits,
                    static_cast<Sz>(sb.TC) * 4U,
                    cudaMemcpyDeviceToHost
                ),
                cudaSuccess
            );
            for (float v : init_q) {
                EXPECT_NEAR(v, 0.0F, 1.0e-6F);
            }
        }
        v72_model_backward_and_loss(qmodel, ws, fin, tgt, d_loss.get(), nullptr);
        V72OptConfig ocfg{};
        ocfg.lr_muon = 3.0e-3F;
        ocfg.lr_adamw = 3.0e-3F;
        ocfg.step_idx = step;
        v72_model_optimizer_step(qmodel, opt, ws, ocfg, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss.download();
        if (step == 1)
            q0 = ls[1];
        q1 = ls[1];
    }
    std::printf("[v7.2-PrivQCritic overfit 10 steps] q_mse: %.4f -> %.4f\n", q0, q1);
    EXPECT_LT(q1, q0 * 0.5F);

    // 2. v7.2-Fast 12M (AttnRes-free, W=384, D=6)
    const auto fcfg = v72_fast_12m_config();
    V72ModelParams fmodel;
    fmodel.allocate_and_init(fcfg, 72020ULL, false);
    std::printf("[v7.2-Fast 12M] exact param count = %zu\n", fmodel.total_numel);
    EXPECT_GT(fmodel.total_numel, 11000000U);
    EXPECT_LT(fmodel.total_numel, 16000000U);
}

TEST(V72Model, MinimalViable14MAndScaleUpPresets) {
    // Minimal-viable 14M Actor (AttnRes=true, W=384, D=6) + compact PrivQCritic + 21M scale-up
    const auto cfg14 = v72_actor_config_from_name("14m");
    const auto qcfg14 = v72_privq_config_from_names("auto", "14m");
    const auto cfg21 = v72_actor_config_from_name("21m");
    V72ModelParams m14;
    V72ModelParams q14;
    V72ModelParams m21;
    m14.allocate_and_init(cfg14, 72021ULL, true);
    q14.allocate_and_init(qcfg14, 72022ULL, false);
    m21.allocate_and_init(cfg21, 72023ULL, false);
    std::printf(
        "[v7.2 Presets] 14m=%zu privq14m=%zu 21m=%zu\n",
        m14.total_numel,
        q14.total_numel,
        m21.total_numel
    );
    EXPECT_GT(m14.total_numel, 13000000U);
    EXPECT_LT(m14.total_numel, 14500000U);
    EXPECT_GT(q14.total_numel, 13000000U);
    EXPECT_LT(q14.total_numel, 14500000U);
    EXPECT_GT(m21.total_numel, 20000000U);
    EXPECT_LT(m21.total_numel, 22000000U);

    // Verify 14m (W=384, D=6, AttnRes=true) full fwd + bwd + Muon/AdamW step
    const auto sb14 = SyntheticBatch::make(6, cfg14.wire_width, 72025U);
    V72ModelWorkspace ws14;
    ws14.allocate(cfg14, sb14.B, sb14.TC);
    V72OptState opt14;
    opt14.allocate(m14);

    DevArr<Bf16> d_tok14(sb14.tokens.size());
    DevArr<std::int8_t> d_desc14(sb14.desc.size());
    DevArr<std::uint32_t> d_off14(sb14.offsets.size());
    DevArr<std::uint8_t> d_lc14(sb14.lcs.size()), d_rk14(sb14.rank4.size());
    DevArr<float> d_tlog14(sb14.q_targets.size()), d_loss14(7);
    d_tok14.upload(sb14.tokens);
    d_desc14.upload(sb14.desc);
    d_off14.upload(sb14.offsets);
    d_lc14.upload(sb14.lcs);
    d_rk14.upload(sb14.rank4);
    d_tlog14.upload(sb14.q_targets);

    V72ForwardInput fin14{};
    fin14.batch = sb14.B;
    fin14.total_cands = sb14.TC;
    fin14.tokens_bf16 = d_tok14.get();
    fin14.desc_i8 = d_desc14.get();
    fin14.offsets = d_off14.get();
    fin14.legal_count = d_lc14.get();

    V72LossTargets tgt14{};
    tgt14.teacher_logits = d_tlog14.get();
    tgt14.distill_temp = 1.5F;
    tgt14.distill_weight = 1.0F;
    tgt14.rank4_targets = d_rk14.get();
    tgt14.rank4_weight = 0.25F;
    tgt14.hlgauss_weight = 0.0F;

    float p0 = 0.0F;
    float p1 = 0.0F;
    for (int step = 1; step <= 6; ++step) {
        m14.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss14.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout14{};
        v72_model_forward(m14, ws14, fin14, fout14, true, nullptr);
        v72_model_backward_and_loss(m14, ws14, fin14, tgt14, d_loss14.get(), nullptr);
        V72OptConfig ocfg14{};
        ocfg14.lr_muon = 3.0e-3F;
        ocfg14.lr_adamw = 1.0e-3F;
        ocfg14.step_idx = step;
        v72_model_optimizer_step(m14, opt14, ws14, ocfg14, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss14.download();
        if (step == 1) {
            p0 = ls[0];
        }
        p1 = ls[0];
    }
    EXPECT_TRUE(std::isfinite(p0));
    EXPECT_TRUE(std::isfinite(p1));
    EXPECT_LT(p1, p0);
}
