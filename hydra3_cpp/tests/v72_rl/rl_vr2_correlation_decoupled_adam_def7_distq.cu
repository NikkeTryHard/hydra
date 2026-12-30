
#include "rl_test_support.hpp"

TEST(V72Rl, Vr2CorrelationCholeskyScoreWeightAndPartialEncode) {
    using namespace hydra3::v72;
    // 1. Scale-invariant 21x21 Correlation-Cholesky ridge recovers 40,000x variance-ratio channels
    //    AND |w| > 1.0 (e.g., TenhouUma 1.35) accurately without isotropic shrinkage collapse!
    constexpr int D = kV72Vr2RidgeDim;
    double gram[kV72Vr2GramDoubles]{};
    const double n_samples = 4000.0;
    // Channel 0: std = 1.0, w_true = +0.80
    // Channel 1: std = 0.005 (variance 40,000x smaller!), w_true = +1.35
    // Channel 20 (imag_deal): std = 0.4, w_true = -1.25 (corr 0.3 with ch 0)
    const double v0 = n_samples * 1.0;
    const double v1 = n_samples * (0.005 * 0.005);
    const double v20 = n_samples * (0.4 * 0.4);
    const double c0_20 = 0.3 * std::sqrt(v0 * v20);
    gram[0 * D + 0] = v0;
    gram[1 * D + 1] = v1;
    gram[20 * D + 20] = v20;
    gram[0 * D + 20] = c0_20;
    gram[20 * D + 0] = c0_20;
    const double wt0 = 0.80, wt1 = 1.35, wt20 = -1.25;
    gram[D * D + 0] = v0 * wt0 + c0_20 * wt20;
    gram[D * D + 1] = v1 * wt1;
    gram[D * D + 20] = c0_20 * wt0 + v20 * wt20;
    gram[D * D + D] = n_samples;

    float w_out[D]{};
    const float w_l2 = v72_solve_vr2_ridge_corr(gram, D, w_out, 4.0F, 0.002);
    EXPECT_GT(w_l2, 1.5F);
    EXPECT_NEAR(w_out[0], wt0, 0.01F);
    EXPECT_NEAR(w_out[1], wt1, 0.01F);  // old isotropic ridge gave ~0.006 instead of 1.35!
    EXPECT_NEAR(w_out[20], wt20, 0.01F);
    EXPECT_FLOAT_EQ(w_out[5], 0.0F);  // inactive channel stays exact 0.0!

    // 2. Verify VR2-2 score_wt_out (1 - sum p^2) + ES-02 slot_rng_keys_opt invariance!
    const int B = 3;
    std::vector<float> h_logits = {0.0F, 0.0F, 0.0F, 20.0F, -20.0F};
    std::vector<std::uint32_t> h_off = {0U, 1U, 3U};
    std::vector<std::uint8_t> h_lc = {1U, 2U, 2U};  // g=0 forced(0.0), g=1 unif(0.5), g=2 peak(~0)
    std::vector<std::uint64_t> h_keys_a = {111ULL, 222ULL, 333ULL};
    std::vector<std::uint32_t> h_steps_a = {7U, 8U, 9U};
    float *d_lg = nullptr, *d_sw = nullptr;
    std::uint32_t *d_off = nullptr, *d_st = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr;
    std::uint64_t* d_keys = nullptr;
    ASSERT_EQ(cudaMalloc(&d_lg, h_logits.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_sw, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, B * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_keys, B * 8U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_st, B * 4U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_lg, h_logits.data(), h_logits.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_keys, h_keys_a.data(), B * 8U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_st, h_steps_a.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);

    RlSampleV72Views sv{};
    sv.logits = d_lg;
    sv.offsets = d_off;
    sv.legal_count = d_lc;
    sv.chosen_idx_out = d_ch;
    sv.score_wt_out = d_sw;
    sv.slot_rng_keys_opt = d_keys;
    sv.slot_rng_steps_opt = d_st;
    launch_v72_logsoftmax_sample({B, 1.0F, 0ULL, 0ULL, 1U}, sv, nullptr);
    float h_sw[B]{};
    std::uint8_t h_ch_a[B]{};
    ASSERT_EQ(cudaMemcpy(h_sw, d_sw, B * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_ch_a, d_ch, B, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_FLOAT_EQ(h_sw[0], 0.0F);
    EXPECT_NEAR(h_sw[1], 0.5F, 1.0e-5F);
    EXPECT_LT(h_sw[2], 1.0e-5F);

    // Move lane 1's key/step to lane 0 (same logits/lc=2) -> must pick identical action!
    std::vector<float> h_logits_p = {0.0F, 0.0F, 0.0F, 20.0F, -20.0F};
    std::vector<std::uint32_t> h_off_p = {0U, 2U, 3U};
    std::vector<std::uint8_t> h_lc_p = {2U, 1U, 2U};
    std::vector<std::uint64_t> h_keys_p = {222ULL, 111ULL, 333ULL};
    std::vector<std::uint32_t> h_steps_p = {8U, 7U, 9U};
    ASSERT_EQ(
        cudaMemcpy(d_lg, h_logits_p.data(), h_logits_p.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off_p.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc_p.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_keys, h_keys_p.data(), B * 8U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_st, h_steps_p.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    launch_v72_logsoftmax_sample({B, 1.0F, 0ULL, 0ULL, 1U}, sv, nullptr);
    std::uint8_t h_ch_p[B]{};
    ASSERT_EQ(cudaMemcpy(h_ch_p, d_ch, B, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(h_ch_p[0], h_ch_a[1]);

    // 3. Verify partial-lane encode_packet_v72_dense_async(..., active_games_opt) bit-exact!
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    constexpr int kFullB = 16;
    constexpr int kActB = 5;
    mahcu::CudaBatch batch(tbl.view, ecfg, kFullB, 72555ULL, false);
    batch.reset_with_epoch_async(72555ULL, nullptr);
    std::uint16_t *d_t71 = nullptr, *d_pub_f = nullptr, *d_priv_f = nullptr, *d_pub_p = nullptr,
                  *d_priv_p = nullptr;
    std::int8_t* d_dd = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, kFullB * 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dd, kFullB * 125U * 16U), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(
            &d_pub_f,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(
            &d_priv_f,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(
            &d_pub_p,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(
            &d_priv_p,
            kFullB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U
        ),
        cudaSuccess
    );
    mahcu::PacketV72DenseViews vf{d_t71, d_dd, d_pub_f, nullptr, nullptr, d_priv_f};
    mahcu::PacketV72DenseViews vp{d_t71, d_dd, d_pub_p, nullptr, nullptr, d_priv_p};
    batch.encode_packet_v72_dense_async(vf, nullptr);
    batch.encode_packet_v72_dense_async(vp, nullptr, kActB);
    std::vector<std::uint16_t> hp_f(
        kActB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
    ),
        hp_p(kActB * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    ASSERT_EQ(
        cudaMemcpy(hp_f.data(), d_priv_f, hp_f.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(hp_p.data(), d_priv_p, hp_p.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    EXPECT_EQ(hp_f, hp_p);

    (void)cudaFree(d_lg);
    (void)cudaFree(d_sw);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_keys);
    (void)cudaFree(d_st);
    (void)cudaFree(d_t71);
    (void)cudaFree(d_dd);
    (void)cudaFree(d_pub_f);
    (void)cudaFree(d_priv_f);
    (void)cudaFree(d_pub_p);
    (void)cudaFree(d_priv_p);
}

TEST(V72Rl, DecoupledAdamWdLoss7TelemetryStartGenResumeAndBalancedLeague) {
    using namespace hydra3::v72;
    // 1. Verify balanced league table exact 25%/25%/25%/25% distribution!
    const std::vector<std::uint8_t> h_osm =
        v72_build_league_seat_table(64, 3, {0U, 1U, 2U}, true, 0.25F, 72001ULL);
    int table_hist[4]{};
    for (int g = 0; g < 64; ++g) {
        int n_opp = 0;
        for (int s = 0; s < 4; ++s) {
            if (h_osm[static_cast<std::size_t>(g) * 4U + static_cast<std::size_t>(s)] != 255U) {
                ++n_opp;
            }
        }
        ASSERT_GE(n_opp, 0);
        ASSERT_LE(n_opp, 3);
        ++table_hist[n_opp];
    }
    EXPECT_EQ(table_hist[0], 16);
    EXPECT_EQ(table_hist[1], 16);
    EXPECT_EQ(table_hist[2], 16);
    EXPECT_EQ(table_hist[3], 16);

    // 2. End-to-end 2-gen run + --start-gen 3 resume verifying live loss7, decoupled adam_wd,
    //    eval_ema_beta, critic_lr_exp, decay_clip, kl_ema_forward, TV overflow==0, & privq.ema save!
    const std::string out_dir = hydra3::v72::test_util::tmp_path("test_v72_rl_p0_e2e");
    std::error_code rm_ec;
    std::filesystem::remove_all(out_dir, rm_ec);
    V72RlConfig cfg{};
    cfg.from_scratch = true;
    cfg.init_actor_ckpt = "__scratch__";
    cfg.out_dir = out_dir;
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.arch = "fast12m";
    cfg.critic_arch = "fast12m";
    cfg.gens = 2;
    cfg.start_gen = 1;
    cfg.games = 16;
    cfg.horizon = 8;
    cfg.ppo_epochs = 1;
    cfg.critic_epochs = 1;
    cfg.minibatch_steps = 4;
    cfg.actor_anchor_wd = 0.0F;
    cfg.adam_wd = 0.02F;
    cfg.critic_lr_exp = 0.5F;
    cfg.lr_min_ratio = 0.2F;
    cfg.decay_clip = true;
    cfg.kl_ema_forward = true;
    cfg.eval_ema_beta = 0.99F;
    cfg.ema_beta = 0.90F;
    cfg.dist_q_rank4 = true;
    cfg.dr_control_variate = true;
    cfg.adaptive_dr_cstar = true;
    cfg.tv_critic_slots = 2;
    cfg.tv_critic_cap = 256;
    cfg.aivat_in_rl = true;
    cfg.imag_deal_m = 2;
    cfg.save_every = 1;
    cfg.seed = 72881ULL;

    const V72RlSummary s1 = run_v72_stage2a_ppo(cfg);
    EXPECT_EQ(s1.gens_done, 2);
    EXPECT_EQ(s1.nonfinite_steps, 0ULL);
    EXPECT_EQ(s1.tv_pend_overflow, 0ULL);
    EXPECT_GT(s1.last_actor_loss_b1, 0.0F);
    EXPECT_FLOAT_EQ(s1.last_actor_loss_rk4, 0.0F);
    EXPECT_GT(s1.last_actor_grad_norm_a, 0.0F);
    EXPECT_GT(s1.last_actor_grad_norm_b, 0.0F);
    EXPECT_GT(s1.last_critic_grad_norm_a, 0.0F);
    EXPECT_GT(s1.last_critic_grad_norm_b, 0.0F);
    EXPECT_TRUE(std::isfinite(s1.last_critic_ev));
    EXPECT_TRUE(std::isfinite(s1.last_critic_bias));
    EXPECT_GT(s1.last_actor_ema_rel_diff, 0.0F);
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/actor.eval_ema.safetensors"));
    EXPECT_TRUE(std::filesystem::exists(out_dir + "/privq.ema.safetensors"));

    // Seamless resume at --start-gen 3 --gens 3 loading actor.ema + privq.ema!
    V72RlConfig cfg2 = cfg;
    cfg2.from_scratch = false;
    cfg2.init_actor_ckpt = out_dir + "/actor.ema.safetensors";
    cfg2.init_privq_ckpt = out_dir + "/privq.ema.safetensors";
    cfg2.start_gen = 3;
    cfg2.gens = 3;
    const V72RlSummary s2 = run_v72_stage2a_ppo(cfg2);
    EXPECT_EQ(s2.gens_done, 3);
    EXPECT_EQ(s2.nonfinite_steps, 0ULL);
    EXPECT_LT(s2.max_ep0_init_kl, 1.0e-4F);

    std::ifstream mf(out_dir + "/metrics.jsonl");
    ASSERT_TRUE(mf.is_open());
    std::string line, last_line;
    int n_lines = 0;
    while (std::getline(mf, line)) {
        if (!line.empty()) {
            last_line = line;
            ++n_lines;
        }
    }
    EXPECT_EQ(n_lines, 3);
    EXPECT_NE(last_line.find("\"gen\":3"), std::string::npos);
    EXPECT_NE(last_line.find("\"actor/loss_b1\":"), std::string::npos);
    EXPECT_NE(last_line.find("\"tv_pend_overflow\":0"), std::string::npos);
    mf.close();
    std::filesystem::remove_all(out_dir, rm_ec);
}

TEST(V72Rl, V72Def7DistQRank4MaskedSlotNanSafety) {
    using namespace hydra3::v72;
    V72ModelConfig qcfg = v72_make_priv_qcritic_for(v72_fast_12m_config());
    qcfg.enable_dist_q_rank4 = true;
    qcfg.enable_event_gru = false;
    V72ModelParams privq;
    privq.allocate_and_init(qcfg, 72707ULL, false, true);

    constexpr int B = 4;
    const std::vector<std::uint8_t> h_lc = {3U, 4U, 2U, 3U};
    const std::vector<U32> h_off = {0U, 3U, 7U, 9U};
    constexpr int TC = 12;

    V72ModelWorkspace ws;
    ws.allocate(qcfg, B, TC, false, true);

    std::mt19937 rng(72709U);
    std::normal_distribution<float> nd(0.0F, 0.3F);
    std::vector<__nv_bfloat16> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72PrivWireFloats)
    );
    for (auto& x : h_tok) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<std::int8_t> h_desc(
        static_cast<std::size_t>(TC) * 16U,
        static_cast<std::int8_t>(-1)
    );
    for (int b = 0; b < B; ++b) {
        const U32 off = h_off[static_cast<std::size_t>(b)];
        const int lc = static_cast<int>(h_lc[static_cast<std::size_t>(b)]);
        for (int k = 0; k < lc; ++k) {
            std::int8_t* row =
                h_desc.data() + static_cast<std::size_t>(off + static_cast<U32>(k)) * 16U;
            row[0] = static_cast<std::int8_t>(k);
            row[1] = static_cast<std::int8_t>((b + k) % 13);
            row[2] = static_cast<std::int8_t>(k % 4);
            row[3] = static_cast<std::int8_t>((b * 3 + k) % 34);
            row[4] = static_cast<std::int8_t>(k & 1);
            row[7] = static_cast<std::int8_t>((k * 2) % 34);
            row[11] = 0;
        }
    }

    std::vector<float> h_mask(static_cast<std::size_t>(TC), 0.0F);
    std::vector<float> h_qt_clean(static_cast<std::size_t>(TC), 0.0F);
    std::vector<float> h_qrk4_clean(static_cast<std::size_t>(TC) * 4U, 0.0F);
    std::vector<float> h_qopp_clean(static_cast<std::size_t>(TC) * 12U, 0.0F);
    for (int b = 0; b < B; ++b) {
        const std::size_t c = static_cast<std::size_t>(h_off[static_cast<std::size_t>(b)]);
        h_mask[c] = 1.0F;
        h_qt_clean[c] = 0.25F * static_cast<float>(b - 1);
        h_qrk4_clean[c * 4U + 0U] = 0.40F;
        h_qrk4_clean[c * 4U + 1U] = 0.30F;
        h_qrk4_clean[c * 4U + 2U] = 0.20F;
        h_qrk4_clean[c * 4U + 3U] = 0.10F;
        for (int opp = 0; opp < 3; ++opp) {
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 0U] = 0.25F;
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 1U] = 0.25F;
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 2U] = 0.25F;
            h_qopp_clean[c * 12U + static_cast<std::size_t>(opp) * 4U + 3U] = 0.25F;
        }
    }

    // Poison all masked (mask == 0.0F) target slots with NaN and +Inf to prove V72-DEF-7 safety!
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    std::vector<float> h_qt_poison = h_qt_clean;
    std::vector<float> h_qrk4_poison = h_qrk4_clean;
    std::vector<float> h_qopp_poison = h_qopp_clean;
    for (std::size_t c = 0U; c < static_cast<std::size_t>(TC); ++c) {
        if (h_mask[c] > 0.0F) {
            continue;
        }
        h_qt_poison[c] = ((c & 1U) != 0U) ? qnan : pinf;
        for (std::size_t k = 0U; k < 4U; ++k) {
            h_qrk4_poison[c * 4U + k] = ((k & 1U) != 0U) ? pinf : qnan;
        }
        for (std::size_t k = 0U; k < 12U; ++k) {
            h_qopp_poison[c * 12U + k] = ((k & 1U) != 0U) ? qnan : pinf;
        }
    }

    __nv_bfloat16* d_tok = nullptr;
    std::int8_t* d_desc = nullptr;
    U32* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float *d_mask = nullptr, *d_qt = nullptr, *d_qrk4 = nullptr, *d_qopp = nullptr;
    float* d_loss7 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_mask, h_mask.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qt, h_qt_clean.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qrk4, h_qrk4_clean.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_qopp, h_qopp_clean.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_loss7, 7U * sizeof(float)), cudaSuccess);

    ASSERT_EQ(
        cudaMemcpy(
            d_tok,
            h_tok.data(),
            h_tok.size() * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(U32), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    auto run_bwd = [&](const std::vector<float>& qt,
                       const std::vector<float>& qrk4,
                       const std::vector<float>& qopp,
                       std::vector<float>& loss_out,
                       std::vector<float>& grad_out) {
        ASSERT_EQ(
            cudaMemcpy(d_qt, qt.data(), qt.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qrk4, qrk4.data(), qrk4.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_qopp, qopp.data(), qopp.size() * sizeof(float), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemset(d_loss7, 0, 7U * sizeof(float)), cudaSuccess);
        privq.zero_grad(nullptr);

        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = TC;
        fin.tokens_bf16 = d_tok;
        fin.desc_i8 = d_desc;
        fin.offsets = d_off;
        fin.legal_count = d_lc;
        V72ForwardOutput fout{};
        v72_model_forward(privq, ws, fin, fout, true, nullptr);

        V72LossTargets tgt{};
        tgt.q_targets = d_qt;
        tgt.q_mask = d_mask;
        tgt.q_weight = 1.5F;
        tgt.q_rank4_soft_targets = d_qrk4;
        tgt.q_rank4_mask = d_mask;
        tgt.q_rank4_weight = 0.25F;
        tgt.q_rank4_opp_soft_targets = d_qopp;
        tgt.q_rank4_opp_mask = d_mask;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;
        v72_model_backward_and_loss(privq, ws, fin, tgt, d_loss7, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        loss_out.assign(7U, 0.0F);
        grad_out.assign(privq.total_numel, 0.0F);
        ASSERT_EQ(
            cudaMemcpy(loss_out.data(), d_loss7, 7U * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                grad_out.data(),
                privq.grad_f32,
                privq.total_numel * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
    };

    std::vector<float> loss_clean, grad_clean, loss_poison, grad_poison;
    run_bwd(h_qt_clean, h_qrk4_clean, h_qopp_clean, loss_clean, grad_clean);
    run_bwd(h_qt_poison, h_qrk4_poison, h_qopp_poison, loss_poison, grad_poison);

    EXPECT_GT(loss_clean[1], 0.0F);
    for (std::size_t i = 0U; i < 7U; ++i) {
        EXPECT_TRUE(std::isfinite(loss_poison[i])) << "loss slot " << i;
        EXPECT_NEAR(loss_poison[i], loss_clean[i], 1.0e-5F) << "loss slot " << i;
    }
    float max_diff = 0.0F;
    for (std::size_t i = 0U; i < privq.total_numel; ++i) {
        ASSERT_TRUE(std::isfinite(grad_poison[i])) << "nonfinite grad at " << i;
        max_diff = std::max(max_diff, std::fabs(grad_poison[i] - grad_clean[i]));
    }
    EXPECT_LE(max_diff, 1.0e-5F);

    static_cast<void>(cudaFree(d_tok));
    static_cast<void>(cudaFree(d_desc));
    static_cast<void>(cudaFree(d_off));
    static_cast<void>(cudaFree(d_lc));
    static_cast<void>(cudaFree(d_mask));
    static_cast<void>(cudaFree(d_qt));
    static_cast<void>(cudaFree(d_qrk4));
    static_cast<void>(cudaFree(d_qopp));
    static_cast<void>(cudaFree(d_loss7));
}
