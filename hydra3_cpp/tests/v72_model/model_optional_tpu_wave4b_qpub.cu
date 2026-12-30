
#include "model_test_support.hpp"

TEST(V72Model, OptionalTpuParityHook) {
    const char* bin_path = std::getenv("HYDRA3_TPU_PARITY_BIN");
    if (bin_path == nullptr || bin_path[0] == '\0') {
        GTEST_SKIP() << "Set HYDRA3_TPU_PARITY_BIN=<path> to run TPU-vs-CUDA 1-step parity check";
    }
    std::ifstream in(bin_path, std::ios::binary);
    ASSERT_TRUE(in.good()) << "cannot open " << bin_path;
    char magic[8] = {};
    in.read(magic, 8);
    ASSERT_EQ(std::memcmp(magic, "H3TPUP1\0", 8), 0);
    std::uint32_t ckpt_len = 0U;
    std::uint32_t b_u = 0U;
    std::uint32_t tc_u = 0U;
    std::uint32_t directed_u = 0U;
    std::uint32_t cand_direct_u = 0U;
    in.read(reinterpret_cast<char*>(&ckpt_len), 4);
    in.read(reinterpret_cast<char*>(&b_u), 4);
    in.read(reinterpret_cast<char*>(&tc_u), 4);
    in.read(reinterpret_cast<char*>(&directed_u), 4);
    in.read(reinterpret_cast<char*>(&cand_direct_u), 4);
    std::string ckpt_path(ckpt_len, '\0');
    in.read(ckpt_path.data(), static_cast<std::streamsize>(ckpt_len));

    V72ModelConfig cfg = v72_actor_config_from_name("5m");
    cfg.directed_graph_bias = (directed_u != 0U);
    cfg.enable_cand_direct = (cand_direct_u != 0U);
    V72ModelParams m;
    m.allocate_and_init(cfg, 42ULL, false);
    m.load_safetensors(ckpt_path, false);

    const int B = static_cast<int>(b_u);
    const int TC = static_cast<int>(tc_u);
    std::vector<Bf16> h_tok(static_cast<Sz>(B) * 39U * static_cast<Sz>(cfg.wire_width));
    std::vector<Bf16> h_ext(static_cast<Sz>(B) * 39U * 16U);
    std::vector<Bf16> h_cf(static_cast<Sz>(TC) * 16U);
    std::vector<std::int8_t> h_desc(static_cast<Sz>(TC) * 16U);
    std::vector<std::uint32_t> h_off(static_cast<Sz>(B));
    std::vector<std::uint8_t> h_lc(static_cast<Sz>(B));
    std::vector<float> h_ref(static_cast<Sz>(TC));
    in.read(reinterpret_cast<char*>(h_tok.data()), static_cast<std::streamsize>(h_tok.size() * 2U));
    in.read(reinterpret_cast<char*>(h_ext.data()), static_cast<std::streamsize>(h_ext.size() * 2U));
    in.read(reinterpret_cast<char*>(h_cf.data()), static_cast<std::streamsize>(h_cf.size() * 2U));
    in.read(reinterpret_cast<char*>(h_desc.data()), static_cast<std::streamsize>(h_desc.size()));
    in.read(reinterpret_cast<char*>(h_off.data()), static_cast<std::streamsize>(h_off.size() * 4U));
    in.read(reinterpret_cast<char*>(h_lc.data()), static_cast<std::streamsize>(h_lc.size()));
    in.read(reinterpret_cast<char*>(h_ref.data()), static_cast<std::streamsize>(h_ref.size() * 4U));
    ASSERT_TRUE(in.good());

    DevArr<Bf16> d_tok(h_tok.size()), d_ext(h_ext.size()), d_cf(h_cf.size());
    DevArr<std::int8_t> d_desc(h_desc.size());
    DevArr<std::uint32_t> d_off(h_off.size());
    DevArr<std::uint8_t> d_lc(h_lc.size());
    d_tok.upload(h_tok);
    d_ext.upload(h_ext);
    d_cf.upload(h_cf);
    d_desc.upload(h_desc);
    d_off.upload(h_off);
    d_lc.upload(h_lc);

    V72ModelWorkspace ws;
    ws.allocate(cfg, B, TC, true);
    V72ForwardInput fin{};
    fin.batch = B;
    fin.total_cands = TC;
    fin.tokens_bf16 = d_tok.get();
    fin.tok_ext_bf16 = d_ext.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();
    V72ForwardOutput fo{};
    v72_model_forward(m, ws, fin, fo, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_got(static_cast<Sz>(TC));
    ASSERT_EQ(
        cudaMemcpy(h_got.data(), fo.action_logits, h_got.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float max_diff = 0.0F;
    for (Sz i = 0U; i < h_got.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(h_got[i] - h_ref[i]));
    }
    EXPECT_LT(max_diff, 2.5e-2F);
}

TEST(V72Model, Wave4bAbc1bQPubRank4FwdBwdAndWroteDScMid) {
    V72ModelConfig cfg = v72_actor_config_from_name("5m_clean");
    cfg.enable_cand_target = true;
    cfg.enable_actor_q_pub_rank4 = true;

    V72ModelParams m;
    m.allocate_and_init(cfg, 74101ULL, false);
    ASSERT_NE(m.f32.w_q_pub_rank4, nullptr);
    ASSERT_NE(m.f32.b_q_pub_rank4, nullptr);
    ASSERT_NE(m.bf16.w_q_pub_rank4, nullptr);
    ASSERT_NE(m.grad.w_q_pub_rank4, nullptr);
    ASSERT_NE(m.grad.b_q_pub_rank4, nullptr);

    // 1. Exact TPU parameter key parity, Region-B placement, and zero-init verification.
    bool saw_w = false;
    bool saw_b = false;
    const Sz wu = static_cast<Sz>(cfg.width);
    for (const auto& sl : m.slices) {
        if (sl.name == "scorer.w_q_pub_rank4") {
            saw_w = true;
            EXPECT_GE(sl.offset, m.muon_numel);
            ASSERT_EQ(sl.shape.size(), 2U);
            EXPECT_EQ(sl.shape[0], 4U);
            EXPECT_EQ(sl.shape[1], wu);
            std::vector<float> hw(sl.numel, 1.0F);
            ASSERT_EQ(
                cudaMemcpy(hw.data(), m.f32.w_q_pub_rank4, sl.numel * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            for (float v : hw) {
                EXPECT_FLOAT_EQ(v, 0.0F);
            }
        } else if (sl.name == "scorer.b_q_pub_rank4") {
            saw_b = true;
            EXPECT_GE(sl.offset, m.muon_numel);
            ASSERT_EQ(sl.shape.size(), 1U);
            EXPECT_EQ(sl.shape[0], 4U);
            std::vector<float> hb(sl.numel, 1.0F);
            ASSERT_EQ(
                cudaMemcpy(hb.data(), m.f32.b_q_pub_rank4, sl.numel * 4U, cudaMemcpyDeviceToHost),
                cudaSuccess
            );
            for (float v : hb) {
                EXPECT_FLOAT_EQ(v, 0.0F);
            }
        }
    }
    EXPECT_TRUE(saw_w);
    EXPECT_TRUE(saw_b);

    // Populate non-zero deterministic weights for Q_pub_rank4 and CandTarget so backward
    // through both heads is non-trivial.
    std::vector<float> h_wq(4U * wu);
    std::vector<float> h_bq = {0.15F, -0.25F, 0.05F, 0.30F};
    std::vector<float> h_wct(4U * wu);
    for (Sz i = 0U; i < 4U * wu; ++i) {
        h_wq[i] = 0.08F * std::sin(static_cast<float>(i) * 0.13F + 0.5F);
        h_wct[i] = 0.07F * std::cos(static_cast<float>(i) * 0.17F - 0.3F);
    }
    ASSERT_EQ(
        cudaMemcpy(m.f32.w_q_pub_rank4, h_wq.data(), h_wq.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(m.f32.b_q_pub_rank4, h_bq.data(), h_bq.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(m.f32.w_cand_target, h_wct.data(), h_wct.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    m.sync_bf16_from_f32(nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto sb = SyntheticBatch::make(2, cfg.wire_width, 74102U);
    V72ModelWorkspace ws;
    ws.allocate(cfg, sb.B, sb.TC, false);

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<Bf16> d_ext(static_cast<Sz>(sb.B) * 39U * 16U);
    DevArr<Bf16> d_cf(static_cast<Sz>(sb.TC) * 16U);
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
    fin.tok_ext_bf16 = d_ext.get();
    fin.cand_feat_bf16 = d_cf.get();
    fin.desc_i8 = d_desc.get();
    fin.offsets = d_off.get();
    fin.legal_count = d_lc.get();

    // 2. Rollout/eval skip_q_pub_head == true => nullptr output (0.0 ms inference cost).
    fin.skip_q_pub_head = true;
    V72ForwardOutput fo_skip{};
    v72_model_forward(m, ws, fin, fo_skip, false, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(fo_skip.actor_q_pub_rank4_logits, nullptr);

    // 3. Forward with skip_q_pub_head == false matches manual sc_mid_act @ w_q_pub^T + b.
    fin.skip_q_pub_head = false;
    V72ForwardOutput fo{};
    v72_model_forward(m, ws, fin, fo, true, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_NE(fo.actor_q_pub_rank4_logits, nullptr);

    std::vector<Bf16> h_mid(static_cast<Sz>(sb.TC) * wu);
    std::vector<float> h_qpub(static_cast<Sz>(sb.TC) * 4U);
    ASSERT_EQ(
        cudaMemcpy(
            h_mid.data(),
            ws.sc_mid_act,
            h_mid.size() * sizeof(Bf16),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            h_qpub.data(),
            fo.actor_q_pub_rank4_logits,
            h_qpub.size() * 4U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int c = 0; c < sb.TC; ++c) {
        for (int r = 0; r < 4; ++r) {
            double ref = static_cast<double>(h_bq[static_cast<Sz>(r)]);
            for (Sz j = 0U; j < wu; ++j) {
                const float x = __bfloat162float(h_mid[static_cast<Sz>(c) * wu + j]);
                const float w_q =
                    __bfloat162float(__float2bfloat16_rn(h_wq[static_cast<Sz>(r) * wu + j]));
                ref += static_cast<double>(x) * static_cast<double>(w_q);
            }
            EXPECT_NEAR(h_qpub[static_cast<Sz>(c) * 4U + static_cast<Sz>(r)], ref, 2.5e-2);
        }
    }

    // 4. Mandatory Wave-3 #1 P0 fix: wrote_d_sc_mid = true after has_cand_target!
    // Run aux-only backward (has_main_scalar == false) with CandTarget-only, Q_pub-only,
    // and BOTH simultaneously; verify grad(both) == grad(CandTarget) + grad(Q_pub) on w_scorer_mid!
    std::vector<float> h_ct_tgt(static_cast<Sz>(sb.TC) * 4U, 0.25F);
    std::vector<float> h_ct_mask(static_cast<Sz>(sb.TC), 1.0F);
    std::vector<float> h_dqpub(static_cast<Sz>(sb.TC) * 4U);
    for (Sz i = 0U; i < h_dqpub.size(); ++i) {
        h_dqpub[i] = 0.05F * std::sin(static_cast<float>(i) * 0.31F + 0.2F);
    }
    DevArr<float> d_ct_tgt(h_ct_tgt.size()), d_ct_mask(h_ct_mask.size()), d_dqpub(h_dqpub.size()),
        d_loss7(7U);
    d_ct_tgt.upload(h_ct_tgt);
    d_ct_mask.upload(h_ct_mask);
    d_dqpub.upload(h_dqpub);

    auto run_bwd_and_read_mid = [&](bool en_ct, bool en_qp) -> std::vector<float> {
        V72LossTargets lt{};
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        lt.b1_weight = 0.0F;
        lt.b2_wait_weight = 0.0F;
        lt.b2_danger_weight = 0.0F;
        if (en_ct) {
            lt.cand_target_targets = d_ct_tgt.get();
            lt.cand_target_mask = d_ct_mask.get();
            lt.cand_target_weight = 1.0F;
        }
        if (en_qp) {
            lt.d_actor_q_pub_rank4_logits = d_dqpub.get();
        }
        m.zero_grad(nullptr);
        v72_model_backward_and_loss(m, ws, fin, lt, d_loss7.get(), nullptr);
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<float> g_mid(wu * wu);
        EXPECT_EQ(
            cudaMemcpy(
                g_mid.data(),
                m.grad.w_scorer_mid,
                g_mid.size() * 4U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        return g_mid;
    };

    const auto g_ct = run_bwd_and_read_mid(true, false);
    const auto g_qp = run_bwd_and_read_mid(false, true);
    const auto g_both = run_bwd_and_read_mid(true, true);

    float max_ct_abs = 0.0F;
    float max_qp_abs = 0.0F;
    float max_add_err = 0.0F;
    for (Sz i = 0U; i < g_both.size(); ++i) {
        max_ct_abs = std::max(max_ct_abs, std::fabs(g_ct[i]));
        max_qp_abs = std::max(max_qp_abs, std::fabs(g_qp[i]));
        max_add_err = std::max(max_add_err, std::fabs(g_both[i] - (g_ct[i] + g_qp[i])));
    }
    EXPECT_GT(max_ct_abs, 1.0e-4F);
    EXPECT_GT(max_qp_abs, 1.0e-4F);
    EXPECT_LT(max_add_err, 2.0e-3F);

    // Verify exact Q_pub bias gradient sum_c d_actor_q_pub_rank4_logits[c, r].
    std::vector<float> h_gbq(4U, 0.0F);
    ASSERT_EQ(
        cudaMemcpy(h_gbq.data(), m.grad.b_q_pub_rank4, 4U * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    for (int r = 0; r < 4; ++r) {
        double ref_b = 0.0;
        for (int c = 0; c < sb.TC; ++c) {
            ref_b += static_cast<double>(h_dqpub[static_cast<Sz>(c) * 4U + static_cast<Sz>(r)]);
        }
        EXPECT_NEAR(h_gbq[static_cast<Sz>(r)], ref_b, 1.0e-4);
    }

    // 5. ABC-2 HL-Gauss soft blend preserves hlgauss_mask == 0.0F rows with exact 0.0F gradient.
    std::vector<float> h_hlg_tgt(static_cast<Sz>(sb.B), 4000.0F);
    std::vector<float> h_hlg_mask(static_cast<Sz>(sb.B), 0.0F);
    h_hlg_mask[0] = 1.0F;
    // Row 1 is masked out (e.g., truncated kyoku / TV held-out / non-hero) with non-zero priv probs.
    std::vector<Bf16> h_priv_hlg(static_cast<Sz>(sb.B) * static_cast<Sz>(cfg.hl_gauss_bins));
    for (Sz i = 0U; i < h_priv_hlg.size(); ++i) {
        h_priv_hlg[i] = __float2bfloat16_rn(1.0F / static_cast<float>(cfg.hl_gauss_bins));
    }
    DevArr<float> d_ht(h_hlg_tgt.size()), d_hm(h_hlg_mask.size());
    DevArr<Bf16> d_ph(h_priv_hlg.size());
    d_ht.upload(h_hlg_tgt);
    d_hm.upload(h_hlg_mask);
    d_ph.upload(h_priv_hlg);

    V72LossTargets lt_hlg{};
    lt_hlg.rank4_weight = 0.0F;
    lt_hlg.b1_weight = 0.0F;
    lt_hlg.b2_wait_weight = 0.0F;
    lt_hlg.b2_danger_weight = 0.0F;
    lt_hlg.hlgauss_targets = d_ht.get();
    lt_hlg.hlgauss_mask = d_hm.get();
    lt_hlg.hlgauss_weight = 1.0F;
    lt_hlg.hlgauss_soft_blend_bf16 = d_ph.get();
    lt_hlg.hlgauss_soft_blend_beta = 0.5F;
    m.zero_grad(nullptr);
    v72_model_backward_and_loss(m, ws, fin, lt_hlg, d_loss7.get(), nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> h_dhlg(static_cast<Sz>(sb.B) * static_cast<Sz>(cfg.hl_gauss_bins));
    ASSERT_EQ(
        cudaMemcpy(h_dhlg.data(), ws.d_hlgauss_f32, h_dhlg.size() * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    float row0_norm = 0.0F;
    for (int k = 0; k < cfg.hl_gauss_bins; ++k) {
        row0_norm += std::fabs(h_dhlg[static_cast<Sz>(k)]);
        EXPECT_FLOAT_EQ(h_dhlg[static_cast<Sz>(cfg.hl_gauss_bins) + static_cast<Sz>(k)], 0.0F);
    }
    EXPECT_GT(row0_norm, 1.0e-5F);
}

TEST(V72Model, Batch256VsTwoBatch128BackwardGraphParity) {
    // Regression test for v72_bwd_run_or_capture_graph (B >= 256 enters graph_bwd.cu while
    // B = 128 runs direct subchunk backward). Using an unnormalized per-candidate gradient
    // ensures exact additivity grad(B=256) == grad(B=128 first half) + grad(B=128 second half),
    // catching any duplicate body_fn() execution (2x backbone gradients) immediately.
    V72ModelConfig cfg = v72_actor_config_from_name("5m_clean");
    cfg.enable_actor_q_pub_rank4 = true;

    V72ModelParams m;
    m.allocate_and_init(cfg, 74256ULL, false);
    const Sz wu = static_cast<Sz>(cfg.width);
    std::vector<float> h_wq(4U * wu);
    for (Sz i = 0U; i < h_wq.size(); ++i) {
        h_wq[i] = 0.06F * std::sin(static_cast<float>(i) * 0.19F + 0.4F);
    }
    ASSERT_EQ(
        cudaMemcpy(m.f32.w_q_pub_rank4, h_wq.data(), h_wq.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    m.sync_bf16_from_f32(nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    constexpr int kB = 256;
    constexpr int kHalf = 128;
    const auto sb = SyntheticBatch::make(kB, cfg.wire_width, 74257U);
    const int tc_half0 = static_cast<int>(sb.offsets[static_cast<Sz>(kHalf)]);
    const int tc_half1 = sb.TC - tc_half0;
    std::vector<float> h_dqpub(static_cast<Sz>(sb.TC) * 4U);
    for (Sz i = 0U; i < h_dqpub.size(); ++i) {
        h_dqpub[i] = 0.02F * std::sin(static_cast<float>(i) * 0.23F - 0.1F);
    }

    DevArr<Bf16> d_tok(sb.tokens.size());
    DevArr<Bf16> d_ext(static_cast<Sz>(kB) * 39U * 16U);
    DevArr<Bf16> d_cf(static_cast<Sz>(sb.TC) * 16U);
    DevArr<std::int8_t> d_desc(sb.desc.size());
    DevArr<std::uint32_t> d_off(sb.offsets.size());
    DevArr<std::uint8_t> d_lc(sb.lcs.size());
    DevArr<float> d_dqpub(h_dqpub.size());
    DevArr<float> d_loss7(7U);
    d_tok.upload(sb.tokens);
    d_desc.upload(sb.desc);
    d_off.upload(sb.offsets);
    d_lc.upload(sb.lcs);
    d_dqpub.upload(h_dqpub);

    std::vector<std::uint32_t> h_off1(static_cast<Sz>(kHalf));
    for (int i = 0; i < kHalf; ++i) {
        h_off1[static_cast<Sz>(i)] =
            sb.offsets[static_cast<Sz>(kHalf + i)] - static_cast<std::uint32_t>(tc_half0);
    }
    DevArr<std::uint32_t> d_off1(h_off1.size());
    d_off1.upload(h_off1);

    V72ModelWorkspace ws;
    ws.allocate(cfg, kB, sb.TC, false);

    auto run_slice = [&](int b_off,
                         int b_len,
                         int tc_off,
                         int tc_len,
                         const std::uint32_t* off_ptr,
                         bool zero_first) {
        V72ForwardInput fin{};
        fin.batch = b_len;
        fin.total_cands = tc_len;
        fin.tokens_bf16 =
            d_tok.get() + static_cast<Sz>(b_off) * 39U * static_cast<Sz>(cfg.wire_width);
        fin.tok_ext_bf16 = d_ext.get() + static_cast<Sz>(b_off) * 39U * 16U;
        fin.cand_feat_bf16 = d_cf.get() + static_cast<Sz>(tc_off) * 16U;
        fin.desc_i8 = d_desc.get() + static_cast<Sz>(tc_off) * 16U;
        fin.offsets = off_ptr;
        fin.legal_count = d_lc.get() + static_cast<Sz>(b_off);
        fin.skip_q_pub_head = false;

        V72ForwardOutput fo{};
        v72_model_forward(m, ws, fin, fo, true, nullptr);
        if (zero_first) {
            m.zero_grad(nullptr);
        }
        V72LossTargets lt{};
        lt.rank4_weight = 0.0F;
        lt.hlgauss_weight = 0.0F;
        lt.b1_weight = 0.0F;
        lt.b2_wait_weight = 0.0F;
        lt.b2_danger_weight = 0.0F;
        lt.d_actor_q_pub_rank4_logits = d_dqpub.get() + static_cast<Sz>(tc_off) * 4U;
        v72_model_backward_and_loss(m, ws, fin, lt, d_loss7.get(), nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    };

    auto read_grad = [&](const float* ptr, Sz n) -> std::vector<float> {
        std::vector<float> h(n);
        EXPECT_EQ(
            cudaMemcpy(h.data(), ptr, n * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        return h;
    };

    // Full B=256 pass (enters v72_bwd_run_or_capture_graph).
    run_slice(0, kB, 0, sb.TC, d_off.get(), true);
    const auto g256_qgkv = read_grad(m.grad.layers[0].w_qgkv, 4U * wu * wu);
    const auto g256_stem = read_grad(m.grad.gamma_stem, wu);

    // Split 2 x B=128 pass (direct subchunk path, never enters graph_bwd).
    run_slice(0, kHalf, 0, tc_half0, d_off.get(), true);
    run_slice(kHalf, kHalf, tc_half0, tc_half1, d_off1.get(), false);
    const auto g128_qgkv = read_grad(m.grad.layers[0].w_qgkv, 4U * wu * wu);
    const auto g128_stem = read_grad(m.grad.gamma_stem, wu);

    auto check_close = [](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0.0;
        double na = 0.0;
        double nb = 0.0;
        for (Sz i = 0U; i < a.size(); ++i) {
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        ASSERT_GT(na, 1.0e-8);
        ASSERT_GT(nb, 1.0e-8);
        const double ratio = std::sqrt(na / nb);
        const double cos_sim = dot / std::sqrt(na * nb);
        EXPECT_NEAR(ratio, 1.0, 2.0e-2);
        EXPECT_GT(cos_sim, 0.999);
    };
    check_close(g256_qgkv, g128_qgkv);
    check_close(g256_stem, g128_stem);
}
