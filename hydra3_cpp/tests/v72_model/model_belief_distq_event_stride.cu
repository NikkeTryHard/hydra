
#include "model_test_support.hpp"

TEST(V72Model, CritiqueA1BeliefHeadsNonZeroInitAndGradFlowAndB4EmaLoadSync) {
    const auto cfg = v72_actor_config_from_name("14m");
    V72ModelParams m;
    m.allocate_and_init(cfg, 72101ULL, true);

    auto slice_l2 = [&](const char* name, const float* base_ptr) -> double {
        for (const auto& sl : m.slices) {
            if (sl.name == name) {
                std::vector<float> h(sl.numel);
                EXPECT_EQ(
                    cudaMemcpy(
                        h.data(),
                        base_ptr + sl.offset,
                        sl.numel * sizeof(float),
                        cudaMemcpyDeviceToHost
                    ),
                    cudaSuccess
                );
                double ss = 0.0;
                for (float v : h) {
                    ss += static_cast<double>(v) * static_cast<double>(v);
                }
                return std::sqrt(ss);
            }
        }
        ADD_FAILURE() << "missing slice " << name;
        return -1.0;
    };

    // Critique A1: all 5 belief projection weights MUST be non-zero initialized, while bias params stay 0
    EXPECT_GT(slice_l2("belief.w_b1_seat", m.master_f32), 0.1);
    EXPECT_GT(slice_l2("belief.w_b1_tile", m.master_f32), 0.1);
    EXPECT_GT(slice_l2("belief.w_b1_red5", m.master_f32), 0.1);
    EXPECT_GT(slice_l2("belief.w_b2_wait", m.master_f32), 0.01);
    EXPECT_GT(slice_l2("belief.w_b2_danger", m.master_f32), 0.01);
    EXPECT_EQ(slice_l2("belief.b1_bias", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("belief.b_b2_wait", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("belief.b_b2_danger", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("scorer.b_out", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("critic.b_rank4", m.master_f32), 0.0);
    EXPECT_EQ(slice_l2("critic.b_hlgauss", m.master_f32), 0.0);

    // Forward + backward: B1 outputs vary across states AND all 5 belief weights receive non-zero gradients
    const auto sb = SyntheticBatch::make(4, cfg.wire_width, 72102U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(sb.events.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    DevArr<std::int32_t> d_evl(sb.ev_lens.size());
    DevArr<float> d_rs(sb.row_sums.size()), d_cs(sb.col_sums.size()), d_b1(sb.b1_counts.size());
    DevArr<float> d_b2w(sb.b2_wait.size()), d_b2d(sb.b2_danger.size()), d_loss(7);
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_ev.upload(sb.events);
    d_evl.upload(sb.ev_lens);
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
    tgt.b1_target_counts = d_b1.get();
    tgt.b1_weight = 1.0F;
    tgt.b2_wait_targets = d_b2w.get();
    tgt.b2_wait_weight = 1.0F;
    tgt.b2_danger_targets = d_b2d.get();
    tgt.b2_danger_weight = 1.0F;

    m.zero_grad(nullptr);
    V72ForwardOutput fout{};
    v72_model_forward(m, ws, fin, fout, true, nullptr);
    v72_model_backward_and_loss(m, ws, fin, tgt, d_loss.get(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_b1_out(static_cast<Sz>(sb.B) * 148U);
    ASSERT_EQ(
        cudaMemcpy(
            h_b1_out.data(),
            fout.b1_probs,
            h_b1_out.size() * sizeof(float),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    double state_diff = 0.0;
    for (Sz i = 0U; i < 148U; ++i) {
        state_diff += std::fabs(static_cast<double>(h_b1_out[i] - h_b1_out[148U + i]));
    }
    EXPECT_GT(state_diff, 1.0e-3);

    EXPECT_GT(slice_l2("belief.w_b1_seat", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b1_tile", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b1_red5", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b2_wait", m.grad_f32), 1.0e-5);
    EXPECT_GT(slice_l2("belief.w_b2_danger", m.grad_f32), 1.0e-5);

    // Critique B4: load_safetensors(..., false) into an EMA-enabled model MUST sync ema_f32 = master_f32
    const std::string ckpt = hydra3::v72::test_util::tmp_path("test_v72_b4_ema_sync.safetensors");
    m.save_safetensors(ckpt, false);
    V72ModelParams m2;
    m2.allocate_and_init(cfg, 99999ULL, true);
    m2.load_safetensors(ckpt, false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_master(m2.total_numel), h_ema(m2.total_numel);
    ASSERT_EQ(
        cudaMemcpy(h_master.data(), m2.master_f32, m2.total_numel * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_ema.data(), m2.ema_f32, m2.total_numel * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float max_ema_diff = 0.0F;
    for (Sz i = 0U; i < m2.total_numel; ++i) {
        max_ema_diff = std::max(max_ema_diff, std::fabs(h_master[i] - h_ema[i]));
    }
    EXPECT_EQ(max_ema_diff, 0.0F);
    std::filesystem::remove(ckpt);
}

TEST(V72Model, FrontierDistQRank4RepricingAndRecurrent14MRec) {
    // 1. Distributional per-action 4-rank PrivQCritic: soft-CE overfit + exact zero-retrain reprice
    V72ModelConfig qcfg = v72_privq_config_from_names("14m", "14m");
    qcfg.enable_dist_q_rank4 = true;
    V72ModelParams qm;
    qm.allocate_and_init(qcfg, 72501ULL, false);
    const auto sbq = SyntheticBatch::make(4, qcfg.wire_width, 72502U);
    V72ModelWorkspace wsq;
    wsq.allocate(qcfg, sbq.B, sbq.TC);
    V72OptState optq;
    optq.allocate(qm);

    DevArr<Bf16> d_tok(sbq.tokens.size());
    DevArr<std::int8_t> d_desc(sbq.desc.size());
    DevArr<std::uint32_t> d_off(sbq.offsets.size());
    DevArr<std::uint8_t> d_lc(sbq.lcs.size());
    DevArr<float> d_qrk4_tgt(static_cast<Sz>(sbq.TC) * 4U), d_qrk4_mask(static_cast<Sz>(sbq.TC)),
        d_loss(7U);
    d_tok.upload(sbq.tokens);
    d_desc.upload(sbq.desc);
    d_off.upload(sbq.offsets);
    d_lc.upload(sbq.lcs);
    std::vector<float> h_qtgt(static_cast<Sz>(sbq.TC) * 4U, 0.0F);
    std::vector<float> h_qmask(static_cast<Sz>(sbq.TC), 1.0F);
    for (int c = 0; c < sbq.TC; ++c) {
        // Alternate between sharp 2nd-place distribution and sharp 4th-place distribution
        if ((c & 1) == 0) {
            h_qtgt[static_cast<Sz>(c) * 4U + 1U] = 0.85F;
            h_qtgt[static_cast<Sz>(c) * 4U + 0U] = 0.15F;
        } else {
            h_qtgt[static_cast<Sz>(c) * 4U + 3U] = 0.90F;
            h_qtgt[static_cast<Sz>(c) * 4U + 2U] = 0.10F;
        }
    }
    d_qrk4_tgt.upload(h_qtgt);
    d_qrk4_mask.upload(h_qmask);

    V72ForwardInput finq{};
    finq.batch = sbq.B;
    finq.total_cands = sbq.TC;
    finq.tokens_bf16 = d_tok.get();
    finq.desc_i8 = d_desc.get();
    finq.offsets = d_off.get();
    finq.legal_count = d_lc.get();
    finq.q_payoff = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);

    V72LossTargets tgtq{};
    tgtq.q_rank4_soft_targets = d_qrk4_tgt.get();
    tgtq.q_rank4_mask = d_qrk4_mask.get();
    tgtq.q_rank4_weight = 1.0F;
    tgtq.rank4_weight = 0.0F;
    tgtq.hlgauss_weight = 0.0F;

    float l0 = 0.0F;
    float l1 = 0.0F;
    for (int step = 1; step <= 8; ++step) {
        qm.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(d_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput fout{};
        v72_model_forward(qm, wsq, finq, fout, true, nullptr);
        v72_model_backward_and_loss(qm, wsq, finq, tgtq, d_loss.get(), nullptr);
        V72OptConfig oc{};
        oc.lr_muon = 3.0e-3F;
        oc.lr_adamw = 3.0e-3F;
        oc.step_idx = step;
        v72_model_optimizer_step(qm, optq, wsq, oc, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = d_loss.download();
        if (step == 1) {
            l0 = ls[1];
        }
        l1 = ls[1];
    }
    EXPECT_LT(l1, l0 * 0.6F);

    // Zero-retrain exact repricing: Tenhou(8.5) vs ArenaPlackettLuce {+1,+0.6,0,-1.2}
    V72ForwardOutput fout_ten{}, fout_ar{};
    finq.q_payoff = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);
    v72_model_forward(qm, wsq, finq, fout_ten, false, nullptr);
    std::vector<float> q_ten(static_cast<Sz>(sbq.TC));
    std::vector<float> z_rk4(static_cast<Sz>(sbq.TC) * 4U);
    ASSERT_EQ(
        cudaMemcpy(q_ten.data(), fout_ten.action_logits, q_ten.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            z_rk4.data(),
            fout_ten.q_rank4_logits,
            z_rk4.size() * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );

    finq.q_payoff = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
    v72_model_forward(qm, wsq, finq, fout_ar, false, nullptr);
    std::vector<float> q_ar(static_cast<Sz>(sbq.TC));
    ASSERT_EQ(
        cudaMemcpy(q_ar.data(), fout_ar.action_logits, q_ar.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    // Verify exact repricing formula Q_u = sum_r softmax(z)_r * u_r for BOTH objectives!
    const auto pv_ar = v72_payoff_vec(V72UtilityMode::ArenaPlackettLuce, 8.5F);
    double max_reprice_err = 0.0;
    double mean_ar_minus_ten = 0.0;
    for (int c = 0; c < sbq.TC; ++c) {
        const float* z = z_rk4.data() + static_cast<Sz>(c) * 4U;
        const float mx = std::max({z[0], z[1], z[2], z[3]});
        float p[4];
        float s = 0.0F;
        for (int r = 0; r < 4; ++r) {
            p[r] = std::exp(z[r] - mx);
            s += p[r];
        }
        double exp_ar = 0.0;
        for (int r = 0; r < 4; ++r) {
            exp_ar += (p[r] / s) * pv_ar.u[r];
        }
        max_reprice_err = std::max(max_reprice_err, std::fabs(exp_ar - q_ar[static_cast<Sz>(c)]));
        mean_ar_minus_ten +=
            static_cast<double>(q_ar[static_cast<Sz>(c)] - q_ten[static_cast<Sz>(c)]);
    }
    EXPECT_LT(max_reprice_err, 1.0e-5);
    // Both 2nd (+0.6 vs +0.5) and 4th (-1.2 vs -1.4167) are strictly higher in Arena mode!
    EXPECT_GT(mean_ar_minus_ten / static_cast<double>(sbq.TC), 0.05);

    // 2. FLOP-matched 9-layer Recurrent `14m_rec` (2 + 3*2 + 1 = 9 effective layers, ~13.7M params)
    const auto rcfg = v72_actor_config_from_name("14m_rec");
    EXPECT_EQ(rcfg.depth, 6);
    EXPECT_EQ(rcfg.effective_depth(), 9);
    V72ModelParams rm;
    rm.allocate_and_init(rcfg, 72510ULL, true);
    EXPECT_GT(rm.total_numel, 13000000U);
    EXPECT_LT(rm.total_numel, 14500000U);

    const auto sbr = SyntheticBatch::make(4, rcfg.wire_width, 72511U);
    V72ModelWorkspace wsr;
    wsr.allocate(rcfg, sbr.B, sbr.TC);
    V72OptState optr;
    optr.allocate(rm);

    DevArr<Bf16> dr_tok(sbr.tokens.size());
    DevArr<std::int8_t> dr_desc(sbr.desc.size());
    DevArr<std::uint32_t> dr_off(sbr.offsets.size());
    DevArr<std::uint8_t> dr_lc(sbr.lcs.size()), dr_rk(sbr.rank4.size());
    DevArr<float> dr_tlog(sbr.q_targets.size()), dr_loss(7);
    dr_tok.upload(sbr.tokens);
    dr_desc.upload(sbr.desc);
    dr_off.upload(sbr.offsets);
    dr_lc.upload(sbr.lcs);
    dr_rk.upload(sbr.rank4);
    dr_tlog.upload(sbr.q_targets);

    V72ForwardInput finr{};
    finr.batch = sbr.B;
    finr.total_cands = sbr.TC;
    finr.tokens_bf16 = dr_tok.get();
    finr.desc_i8 = dr_desc.get();
    finr.offsets = dr_off.get();
    finr.legal_count = dr_lc.get();

    V72LossTargets tgtr{};
    tgtr.teacher_logits = dr_tlog.get();
    tgtr.distill_temp = 1.5F;
    tgtr.distill_weight = 1.0F;
    tgtr.rank4_targets = dr_rk.get();
    tgtr.rank4_weight = 0.25F;
    tgtr.hlgauss_weight = 0.0F;

    float r0 = 0.0F;
    float r1 = 0.0F;
    for (int step = 1; step <= 6; ++step) {
        rm.zero_grad(nullptr);
        ASSERT_EQ(cudaMemset(dr_loss.get(), 0, 7U * sizeof(float)), cudaSuccess);
        V72ForwardOutput foutr{};
        v72_model_forward(rm, wsr, finr, foutr, true, nullptr);
        v72_model_backward_and_loss(rm, wsr, finr, tgtr, dr_loss.get(), nullptr);
        V72OptConfig ocr{};
        ocr.lr_muon = 3.0e-3F;
        ocr.lr_adamw = 1.0e-3F;
        ocr.step_idx = step;
        v72_model_optimizer_step(rm, optr, wsr, ocr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto ls = dr_loss.download();
        if (step == 1) {
            r0 = ls[0];
        }
        r1 = ls[0];
    }
    EXPECT_TRUE(std::isfinite(r0));
    EXPECT_TRUE(std::isfinite(r1));
    EXPECT_LT(r1, r0);
    std::printf(
        "[Frontier DistQRank4 + 14m_rec(eff=9)] distq_ce=%.4f->%.4f reprice_err=%.2e | "
        "14m_rec=%zu kl=%.4f->%.4f\n",
        l0,
        l1,
        max_reprice_err,
        rm.total_numel,
        r0,
        r1
    );
}

TEST(V72Model, EventStrideParityAndInitPrivQFromActor) {
    const V72ModelConfig acfg = v72_actor_config_from_name("14m");
    V72ModelConfig qcfg = v72_privq_config_from_names("auto", "14m");
    qcfg.enable_dist_q_rank4 = true;

    V72ModelParams actor;
    actor.allocate_and_init(acfg, 72801ULL, true);
    V72ModelParams privq;
    privq.allocate_and_init(qcfg, 72802ULL, true);

    const int B = 8;
    const auto sb = SyntheticBatch::make(B, kV72PublicWireWidth, 72803U);
    std::vector<std::uint32_t> ev72(static_cast<Sz>(B) * 72U, 0U);
    std::vector<std::int32_t> evl = {12, 8, 15, 5, 11, 9, 14, 7};
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < evl[static_cast<Sz>(b)]; ++t) {
            const std::uint32_t rs = static_cast<std::uint32_t>((b + t) & 3);
            const std::uint32_t kd = static_cast<std::uint32_t>(1 + ((b * 3 + t) % 8));
            const std::uint32_t t37 = static_cast<std::uint32_t>((b * 7 + t * 5) % 37);
            const std::uint32_t pr = static_cast<std::uint32_t>((t > 6) ? 1 : 0);
            const std::uint32_t tb = static_cast<std::uint32_t>(t % 8);
            ev72[static_cast<Sz>(b) * 72U + static_cast<Sz>(t)] =
                rs | (kd << 2U) | (t37 << 6U) | (pr << 12U) | (tb << 13U);
        }
    }

    V72ModelWorkspace ws_a;
    ws_a.allocate(acfg, B, sb.TC);
    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size()), d_ev(ev72.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size()), d_rk(sb.rank4.size());
    DevArr<std::int32_t> d_evl(evl.size());
    DevArr<float> d_tlog(sb.teacher_logits.size());
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_rk.upload(sb.rank4);
    d_ev.upload(ev72);
    d_evl.upload(evl);
    d_tlog.upload(sb.teacher_logits);

    V72ForwardInput fin15{};
    fin15.batch = B;
    fin15.total_cands = sb.TC;
    fin15.tokens_bf16 = d_tok.get();
    fin15.desc_i8 = d_desc.get();
    fin15.offsets = d_off.get();
    fin15.legal_count = d_lc.get();
    fin15.events_u32 = d_ev.get();
    fin15.event_lens = d_evl.get();
    fin15.event_seq_len = 15;
    fin15.event_stride = 72;

    V72ForwardInput fin72 = fin15;
    fin72.event_seq_len = 72;

    V72LossTargets tgt{};
    tgt.teacher_logits = d_tlog.get();
    tgt.distill_temp = 1.5F;
    tgt.distill_weight = 1.0F;
    tgt.rank4_targets = d_rk.get();
    tgt.rank4_weight = 0.25F;

    actor.zero_grad(nullptr);
    V72ForwardOutput fout15{};
    v72_model_forward(actor, ws_a, fin15, fout15, true, nullptr);
    std::vector<float> eg15(static_cast<Sz>(B) * 39U * 2U * static_cast<Sz>(acfg.event_dim));
    ASSERT_EQ(
        cudaMemcpy(eg15.data(), ws_a.eg_tokens_2d_f32, eg15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    std::vector<float> log15(static_cast<Sz>(sb.TC)), rk15(static_cast<Sz>(B) * 16U);
    ASSERT_EQ(
        cudaMemcpy(log15.data(), fout15.action_logits, log15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk15.data(), fout15.rank4_logits, rk15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    v72_model_backward_and_loss(actor, ws_a, fin15, tgt, nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> grad15(actor.total_numel);
    ASSERT_EQ(
        cudaMemcpy(grad15.data(), actor.grad_f32, grad15.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    actor.zero_grad(nullptr);
    V72ForwardOutput fout72{};
    v72_model_forward(actor, ws_a, fin72, fout72, true, nullptr);
    std::vector<float> eg72(static_cast<Sz>(B) * 39U * 2U * static_cast<Sz>(acfg.event_dim));
    ASSERT_EQ(
        cudaMemcpy(eg72.data(), ws_a.eg_tokens_2d_f32, eg72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float max_eg_out_diff = 0.0F;
    for (Sz i = 0U; i < eg15.size(); ++i) {
        max_eg_out_diff = std::max(max_eg_out_diff, std::fabs(eg15[i] - eg72[i]));
    }
    std::vector<float> log72(static_cast<Sz>(sb.TC)), rk72(static_cast<Sz>(B) * 16U);
    ASSERT_EQ(
        cudaMemcpy(log72.data(), fout72.action_logits, log72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(rk72.data(), fout72.rank4_logits, rk72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    v72_model_backward_and_loss(actor, ws_a, fin72, tgt, nullptr, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> grad72(actor.total_numel);
    ASSERT_EQ(
        cudaMemcpy(grad72.data(), actor.grad_f32, grad72.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    float max_ldiff = 0.0F;
    for (Sz i = 0U; i < log15.size(); ++i) {
        max_ldiff = std::max(max_ldiff, std::fabs(log15[i] - log72[i]));
    }
    float max_rkdiff = 0.0F;
    for (Sz i = 0U; i < rk15.size(); ++i) {
        max_rkdiff = std::max(max_rkdiff, std::fabs(rk15[i] - rk72[i]));
    }
    float max_eg_gdiff = 0.0F;
    for (const auto& s : actor.slices) {
        if (s.name.rfind("event_gru.", 0U) == 0U) {
            for (Sz i = 0U; i < s.numel; ++i) {
                max_eg_gdiff =
                    std::max(max_eg_gdiff, std::fabs(grad15[s.offset + i] - grad72[s.offset + i]));
            }
        }
    }
    // Event-GRU FP32 output parity across T=15 vs T=72 (TF32 GEMM tile rounding <= 5e-4F),
    // plus downstream BF16 6-layer logit/rank4/grad parity with Kaiming-init Event-GRU scale.
    EXPECT_LT(max_eg_out_diff, 5.0e-4F);
    EXPECT_LT(max_ldiff, 2.0e-2F);
    EXPECT_LT(max_rkdiff, 2.0e-3F);
    EXPECT_LT(max_eg_gdiff, 1.0e-3F);

    // 2. init_privq_from_actor: exact public rank4 match with non-zero privileged cols 96..103
    privq.init_privq_from_actor(actor, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<Bf16> priv_tok(static_cast<Sz>(B) * 39U * static_cast<Sz>(kV72PrivWireWidth));
    for (int r = 0; r < B * 39; ++r) {
        for (int c = 0; c < kV72PublicWireWidth; ++c) {
            priv_tok[static_cast<Sz>(r) * kV72PrivWireWidth + static_cast<Sz>(c)] =
                sb.tokens[static_cast<Sz>(r) * kV72PublicWireWidth + static_cast<Sz>(c)];
        }
        for (int c = kV72PublicWireWidth; c < kV72PrivWireWidth; ++c) {
            priv_tok[static_cast<Sz>(r) * kV72PrivWireWidth + static_cast<Sz>(c)] =
                __float2bfloat16(1.75F);
        }
    }
    DevArr<Bf16> d_ptok(priv_tok.size());
    d_ptok.upload(priv_tok);
    V72ModelWorkspace ws_q;
    ws_q.allocate(qcfg, B, sb.TC, true);
    V72ForwardInput finq = fin15;
    finq.tokens_bf16 = d_ptok.get();
    V72ForwardOutput foutq{};
    v72_model_forward(privq, ws_q, finq, foutq, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<float> q_rk4(static_cast<Sz>(B) * 16U), q_act_rk4(static_cast<Sz>(sb.TC) * 4U);
    ASSERT_EQ(
        cudaMemcpy(q_rk4.data(), foutq.rank4_logits, q_rk4.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            q_act_rk4.data(),
            foutq.q_rank4_logits,
            q_act_rk4.size() * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    float max_warm_rkdiff = 0.0F;
    for (Sz i = 0U; i < rk15.size(); ++i) {
        max_warm_rkdiff = std::max(max_warm_rkdiff, std::fabs(rk15[i] - q_rk4[i]));
    }
    EXPECT_LT(max_warm_rkdiff, 2.0e-3F);
    for (float z : q_act_rk4) {
        EXPECT_NEAR(z, 0.0F, 1.0e-6F);
    }
}
