
#include "rl_test_support.hpp"

TEST(V72Rl, TvUniformTrainCaptureAndSlotsCap) {
    using namespace hydra3::v72;
    using namespace hydra3::v72::detail;
    // 1. Verify V72TerminalCriticRing::allocate respects slots_per_game and tv_batch_override.
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    {
        V72TerminalCriticRing ring;
        ring.allocate(128, 8, 128, 2048, false, false, stream, 6, 0, 512);
        EXPECT_TRUE(ring.enabled());
        EXPECT_EQ(ring.S, 128);
        EXPECT_GE(ring.train_pend_cap, 128 * 128);
        EXPECT_EQ(ring.pend_cap, ring.train_pend_cap + ring.calib_pend_cap);
        EXPECT_EQ(ring.batch_tv, 512);

        ring.allocate(128, 8, 32, 2048, false, false, stream, 6, 0, 0);
        EXPECT_EQ(ring.batch_tv, 128);

        ring.allocate(128, 8, 32, 2048, false, false, stream, 6, 0, 4096);
        EXPECT_EQ(ring.batch_tv, 2048);
        ring.release();
    }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);

    // 2. Verify uniform_train=true captures train lanes at ~c_tv independent of w_t skew.
    constexpr int B = 64;
    constexpr int kLc = 2;
    constexpr int kCands = B * kLc;
    constexpr int kPendCap = 8192;
    constexpr int kSteps = 60;
    constexpr float kCTv = 0.10F;

    std::vector<std::uint16_t> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72PrivWireFloats),
        0U
    );
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(kCands) * 16U, 0);
    std::vector<U32> h_off(static_cast<std::size_t>(B), 0U);
    std::vector<std::uint8_t> h_lc(static_cast<std::size_t>(B), static_cast<std::uint8_t>(kLc));
    std::vector<std::uint8_t> h_ch(static_cast<std::size_t>(B), 0U);
    std::vector<std::uint8_t> h_cw(static_cast<std::size_t>(B), 0U);
    std::vector<float> h_lp(static_cast<std::size_t>(kCands), -std::log(2.0F));
    std::vector<float> h_qp(static_cast<std::size_t>(kCands), 0.0F);
    std::vector<mahcu::LaneRolloutMeta> h_meta(static_cast<std::size_t>(B));

    for (int g = 0; g < B; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        h_off[gu] = static_cast<U32>(g * kLc);
        h_meta[gu].done = 0U;
        h_meta[gu].current_player = static_cast<std::uint8_t>(g & 3);
        h_meta[gu].riichi_mask = 0U;
        h_meta[gu].open_meld_mask = 0U;
        if (g < B / 2) {
            // Low-w_t half: discard in E1 -> w_t = 1.0
            h_cw[gu] = 0U;
            h_meta[gu].round = 0;
        } else {
            // High-w_t half: riichi choice in S3 -> w_t = min(1 + 7 + 5, 8) = 8.0
            h_cw[gu] = 1U;
            h_meta[gu].round = 6;
        }
    }

    auto mal = [](auto*& p, std::size_t n) {
        ASSERT_EQ(cudaMalloc(&p, n * sizeof(*p)), cudaSuccess);
        ASSERT_EQ(cudaMemset(p, 0, n * sizeof(*p)), cudaSuccess);
    };
    std::uint16_t *d_tok = nullptr, *d_ptok = nullptr;
    std::int8_t *d_desc = nullptr, *d_pdesc = nullptr;
    U32 *d_off = nullptr, *d_ovf = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_cw = nullptr, *d_pseat = nullptr;
    float *d_lp = nullptr, *d_qp = nullptr, *d_plam = nullptr;
    int *d_phead = nullptr, *d_pnext = nullptr, *d_fstack = nullptr, *d_ftop = nullptr;
    mahcu::LaneRolloutMeta* d_meta = nullptr;
    mal(d_tok, h_tok.size());
    mal(d_ptok, static_cast<std::size_t>(kPendCap) * static_cast<std::size_t>(kV72PrivWireFloats));
    mal(d_desc, h_desc.size());
    mal(d_pdesc, static_cast<std::size_t>(kPendCap) * 16U);
    mal(d_off, B);
    mal(d_ovf, 1U);
    mal(d_lc, B);
    mal(d_ch, B);
    mal(d_cw, B);
    mal(d_pseat, kPendCap);
    mal(d_lp, h_lp.size());
    mal(d_qp, h_qp.size());
    mal(d_plam, kPendCap);
    mal(d_phead, B);
    mal(d_pnext, kPendCap);
    mal(d_fstack, kPendCap);
    mal(d_ftop, 1U);
    mal(d_meta, B);

    ASSERT_EQ(
        cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 2U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_ch, h_ch.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_cw, h_cw.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lp, h_lp.data(), h_lp.size() * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_qp, h_qp.data(), h_qp.size() * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_meta,
            h_meta.data(),
            B * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );

    auto run_capture_counts = [&](bool uniform_train, int& low_cnt, int& high_cnt) {
        std::vector<int> init_head(B, -1);
        std::vector<int> init_next(kPendCap, -1);
        std::vector<int> init_stack(kPendCap, 0);
        std::iota(init_stack.begin(), init_stack.end(), 0);
        const int top_init = kPendCap;
        ASSERT_EQ(
            cudaMemcpy(d_phead, init_head.data(), B * sizeof(int), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_pnext, init_next.data(), kPendCap * sizeof(int), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(d_fstack, init_stack.data(), kPendCap * sizeof(int), cudaMemcpyHostToDevice),
            cudaSuccess
        );
        ASSERT_EQ(cudaMemcpy(d_ftop, &top_init, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemset(d_ovf, 0, sizeof(U32)), cudaSuccess);

        for (int step = 1; step <= kSteps; ++step) {
            RlTvCaptureArgs ca{};
            ca.tok_priv_b = d_tok;
            ca.desc_compact_c = d_desc;
            ca.offsets_b = d_off;
            ca.lc_b = d_lc;
            ca.chosen_idx_b = d_ch;
            ca.cat_win_b = d_cw;
            ca.beh_logp_c = d_lp;
            ca.q_priv_c = d_qp;
            ca.meta_pre_b = d_meta;
            ca.pend_tok_priv = d_ptok;
            ca.pend_desc16 = d_pdesc;
            ca.pend_seat = d_pseat;
            ca.pend_lambda = d_plam;
            ca.pend_head = d_phead;
            ca.pend_next = d_pnext;
            ca.free_stack = d_fstack;
            ca.d_free_top = d_ftop;
            ca.d_pend_overflow = d_ovf;
            ca.games = B;
            ca.pend_cap = kPendCap;
            ca.c_tv = kCTv;
            ca.p_calib = kCTv;
            ca.default_lambda = 8.5F;
            ca.rng_seed = 72991ULL;
            ca.rng_step = static_cast<std::uint64_t>(step);
            ca.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, 0, 0);
            ca.uniform_train = uniform_train;
            launch_v72_tv_capture_step(ca, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        U32 h_ovf = 0U;
        std::vector<int> h_head(B, -1);
        std::vector<int> h_next(kPendCap, -1);
        ASSERT_EQ(cudaMemcpy(&h_ovf, d_ovf, sizeof(U32), cudaMemcpyDeviceToHost), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(h_head.data(), d_phead, B * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(h_next.data(), d_pnext, kPendCap * sizeof(int), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        EXPECT_EQ(h_ovf, 0U);
        low_cnt = 0;
        high_cnt = 0;
        for (int g = 0; g < B; ++g) {
            if ((g & 7) == 0) {
                continue;  // held-out calibration lane
            }
            int c = 0;
            for (int cur = h_head[static_cast<std::size_t>(g)]; cur >= 0 && cur < kPendCap;
                 cur = h_next[static_cast<std::size_t>(cur)]) {
                ++c;
            }
            if (g < B / 2) {
                low_cnt += c;
            } else {
                high_cnt += c;
            }
        }
    };

    int low_skew = 0, high_skew = 0;
    run_capture_counts(false, low_skew, high_skew);
    EXPECT_GT(low_skew, 0);
    EXPECT_GT(high_skew, 3 * low_skew);

    int low_unif = 0, high_unif = 0;
    run_capture_counts(true, low_unif, high_unif);
    constexpr double kTrialsPerHalf = 28.0 * static_cast<double>(kSteps);
    const double r_low = static_cast<double>(low_unif) / kTrialsPerHalf;
    const double r_high = static_cast<double>(high_unif) / kTrialsPerHalf;
    EXPECT_NEAR(r_low, static_cast<double>(kCTv), 0.03);
    EXPECT_NEAR(r_high, static_cast<double>(kCTv), 0.03);
    EXPECT_NEAR(r_high / std::max(r_low, 1.0e-6), 1.0, 0.30);

    static_cast<void>(cudaFree(d_tok));
    static_cast<void>(cudaFree(d_ptok));
    static_cast<void>(cudaFree(d_desc));
    static_cast<void>(cudaFree(d_pdesc));
    static_cast<void>(cudaFree(d_off));
    static_cast<void>(cudaFree(d_ovf));
    static_cast<void>(cudaFree(d_lc));
    static_cast<void>(cudaFree(d_ch));
    static_cast<void>(cudaFree(d_cw));
    static_cast<void>(cudaFree(d_pseat));
    static_cast<void>(cudaFree(d_lp));
    static_cast<void>(cudaFree(d_qp));
    static_cast<void>(cudaFree(d_plam));
    static_cast<void>(cudaFree(d_phead));
    static_cast<void>(cudaFree(d_pnext));
    static_cast<void>(cudaFree(d_fstack));
    static_cast<void>(cudaFree(d_ftop));
    static_cast<void>(cudaFree(d_meta));
}

TEST(V72Rl, PureVHeadStateValueFromRk4) {
    using namespace hydra3::v72;
    constexpr int B = 16;
    std::vector<float> h_prk4(static_cast<std::size_t>(B) * 4U, 0.0F);
    std::vector<float> h_lam(static_cast<std::size_t>(B), 8.5F);
    static constexpr float kLams[5] = {2.5F, 7.4F, 8.5F, 10.0F, 12.0F};
    for (int i = 0; i < B; ++i) {
        const float a = 0.1F + 0.05F * static_cast<float>((i * 3) % 7);
        const float b = 0.15F + 0.04F * static_cast<float>((i * 5 + 1) % 6);
        const float c = 0.20F + 0.03F * static_cast<float>((i * 2 + 2) % 5);
        const float d = 0.12F + 0.06F * static_cast<float>((i + 3) % 4);
        const float s = a + b + c + d;
        const auto iu = static_cast<std::size_t>(i);
        h_prk4[iu * 4U + 0U] = a / s;
        h_prk4[iu * 4U + 1U] = b / s;
        h_prk4[iu * 4U + 2U] = c / s;
        h_prk4[iu * 4U + 3U] = d / s;
        h_lam[iu] = kLams[i % 5];
    }

    float *d_prk4 = nullptr, *d_lam = nullptr, *d_vout = nullptr;
    ASSERT_EQ(cudaMalloc(&d_prk4, h_prk4.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lam, h_lam.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_vout, static_cast<std::size_t>(B) * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_prk4, h_prk4.data(), h_prk4.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_lam, h_lam.data(), h_lam.size() * sizeof(float), cudaMemcpyHostToDevice),
        cudaSuccess
    );

    std::vector<float> h_vout(static_cast<std::size_t>(B), 0.0F);
    auto check_mode = [&](V72UtilityMode mode, bool use_lane_lam) {
        launch_v72_compute_v_state_from_rk4(
            B,
            d_prk4,
            use_lane_lam ? d_lam : nullptr,
            mode,
            8.5F,
            d_vout,
            nullptr
        );
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_EQ(
            cudaMemcpy(
                h_vout.data(),
                d_vout,
                static_cast<std::size_t>(B) * sizeof(float),
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );
        for (int i = 0; i < B; ++i) {
            const auto iu = static_cast<std::size_t>(i);
            const V72PayoffVec pv = use_lane_lam
                ? V72PayoffVec{{1.0F, 0.5F, 0.0F, -(h_lam[iu] / 6.0F)}}
                : v72_payoff_vec(mode, 8.5F);
            const float expected = h_prk4[iu * 4U + 0U] * pv.u[0] + h_prk4[iu * 4U + 1U] * pv.u[1] +
                h_prk4[iu * 4U + 2U] * pv.u[2] + h_prk4[iu * 4U + 3U] * pv.u[3];
            EXPECT_NEAR(h_vout[iu], expected, 1.0e-6F) << "i=" << i;
        }
    };

    check_mode(V72UtilityMode::ArenaPlackettLuce, false);
    check_mode(V72UtilityMode::TenhouUma, false);
    check_mode(V72UtilityMode::TenhouUma, true);

    static_cast<void>(cudaFree(d_prk4));
    static_cast<void>(cudaFree(d_lam));
    static_cast<void>(cudaFree(d_vout));
}

TEST(V72Rl, CandTargetStopGradBlocksScorerGrad) {
    using namespace hydra3::v72;
    V72ModelConfig acfg = v72_actor_4m_config();
    acfg.enable_event_gru = false;
    acfg.enable_cand_target = true;

    V72ModelParams actor;
    actor.allocate_and_init(acfg, 74101ULL, false);
    ASSERT_NE(actor.f32.w_cand_target, nullptr);
    ASSERT_NE(actor.grad.w_cand_target, nullptr);
    ASSERT_NE(actor.grad.w_scorer_mid, nullptr);
    ASSERT_NE(actor.grad.w_tile_prim, nullptr);

    // Seed non-zero weights on w_cand_target so stop_grad=false yields non-zero scorer grads.
    const std::size_t w_sz = static_cast<std::size_t>(acfg.width);
    const std::size_t ct_numel = static_cast<std::size_t>(kV73CandTargetDim) * w_sz;
    std::vector<float> h_wct(ct_numel, 0.0F);
    for (std::size_t i = 0U; i < ct_numel; ++i) {
        h_wct[i] = ((i & 1U) == 0U) ? 0.25F : -0.20F;
    }
    ASSERT_EQ(
        cudaMemcpy(
            actor.f32.w_cand_target,
            h_wct.data(),
            ct_numel * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    actor.sync_bf16_from_f32(nullptr);

    constexpr int B = 4;
    constexpr int kLc = 3;
    constexpr int TC = B * kLc;
    V72ModelWorkspace ws;
    ws.allocate(acfg, B, TC, false);

    std::mt19937 rng(74102U);
    std::normal_distribution<float> nd(0.0F, 0.35F);
    std::vector<__nv_bfloat16> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72PublicWireFloats)
    );
    std::vector<__nv_bfloat16> h_ext(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(kV72SeqLen * kV73TokExtCols)
    );
    std::vector<__nv_bfloat16> h_cf(
        static_cast<std::size_t>(TC) * static_cast<std::size_t>(kV73CandFeatCols)
    );
    for (auto& x : h_tok) {
        x = __float2bfloat16(nd(rng));
    }
    for (auto& x : h_ext) {
        x = __float2bfloat16(nd(rng));
    }
    for (auto& x : h_cf) {
        x = __float2bfloat16(nd(rng));
    }
    std::vector<U32> h_off(B, 0U);
    std::vector<std::uint8_t> h_lc(B, static_cast<std::uint8_t>(kLc));
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(TC) * 16U, -1);
    for (int b = 0; b < B; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<U32>(b * kLc);
        for (int k = 0; k < kLc; ++k) {
            std::int8_t* row = h_desc.data() + static_cast<std::size_t>(b * kLc + k) * 16U;
            row[0] = static_cast<std::int8_t>(k);
            row[1] = static_cast<std::int8_t>((b + k) % 13);
            row[2] = static_cast<std::int8_t>(k % 4);
            row[3] = static_cast<std::int8_t>((b * 5 + k) % 34);
            row[4] = static_cast<std::int8_t>(k & 1);
            row[7] = static_cast<std::int8_t>((k * 3) % 34);
            row[11] = 0;
        }
    }
    std::vector<float> h_ct_tgt(
        static_cast<std::size_t>(TC) * static_cast<std::size_t>(kV73CandTargetDim),
        0.0F
    );
    for (int c = 0; c < TC; ++c) {
        const auto cu = static_cast<std::size_t>(c);
        h_ct_tgt[cu * 4U + 0U] = ((c & 1) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[cu * 4U + 1U] = ((c % 3) == 0) ? 1.0F : 0.0F;
        h_ct_tgt[cu * 4U + 2U] = ((c % 4) == 1) ? 1.0F : 0.0F;
        h_ct_tgt[cu * 4U + 3U] = 0.5F * static_cast<float>((c % 5) - 2);
    }
    std::vector<float> h_ct_mask(static_cast<std::size_t>(TC), 1.0F);

    __nv_bfloat16 *d_tok = nullptr, *d_ext = nullptr, *d_cf = nullptr;
    std::int8_t* d_desc = nullptr;
    U32* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float *d_ct_tgt = nullptr, *d_ct_mask = nullptr;
    ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ext, h_ext.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_cf, h_cf.size() * sizeof(__nv_bfloat16)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * sizeof(U32)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ct_tgt, h_ct_tgt.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ct_mask, h_ct_mask.size() * sizeof(float)), cudaSuccess);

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
        cudaMemcpy(
            d_ext,
            h_ext.data(),
            h_ext.size() * sizeof(__nv_bfloat16),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_cf, h_cf.data(), h_cf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice),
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
        cudaMemcpy(
            d_ct_tgt,
            h_ct_tgt.data(),
            h_ct_tgt.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            d_ct_mask,
            h_ct_mask.data(),
            h_ct_mask.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );

    auto l2_norm_dev = [](const float* d_ptr, std::size_t n) -> float {
        std::vector<float> h(n, 0.0F);
        EXPECT_EQ(
            cudaMemcpy(h.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        double s = 0.0;
        for (float v : h) {
            EXPECT_TRUE(std::isfinite(v));
            s += static_cast<double>(v) * static_cast<double>(v);
        }
        return static_cast<float>(std::sqrt(s));
    };

    auto run_pass = [&](bool stop_grad, float& ct_norm, float& mid_norm, float& prim_norm) {
        actor.zero_grad(nullptr);
        V72ForwardInput fin{};
        fin.batch = B;
        fin.total_cands = TC;
        fin.tokens_bf16 = d_tok;
        fin.tok_ext_bf16 = d_ext;
        fin.cand_feat_bf16 = d_cf;
        fin.desc_i8 = d_desc;
        fin.offsets = d_off;
        fin.legal_count = d_lc;
        fin.skip_value_head = true;
        fin.skip_belief_heads = true;
        V72ForwardOutput fout{};
        v72_model_forward(actor, ws, fin, fout, true, nullptr);

        V72LossTargets tgt{};
        tgt.cand_target_targets = d_ct_tgt;
        tgt.cand_target_mask = d_ct_mask;
        tgt.cand_target_weight = 1.0F;
        tgt.cand_target_stop_grad = stop_grad;
        tgt.distill_weight = 0.0F;
        tgt.rank4_weight = 0.0F;
        tgt.hlgauss_weight = 0.0F;
        tgt.b1_weight = 0.0F;
        tgt.b2_wait_weight = 0.0F;
        tgt.b2_danger_weight = 0.0F;
        v72_model_backward_and_loss(actor, ws, fin, tgt, nullptr, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        ct_norm = l2_norm_dev(actor.grad.w_cand_target, ct_numel);
        mid_norm = l2_norm_dev(actor.grad.w_scorer_mid, w_sz * w_sz);
        prim_norm = l2_norm_dev(actor.grad.w_tile_prim, w_sz * w_sz);
    };

    float ct_no_sg = 0.0F, mid_no_sg = 0.0F, prim_no_sg = 0.0F;
    run_pass(false, ct_no_sg, mid_no_sg, prim_no_sg);
    EXPECT_GT(ct_no_sg, 1.0e-6F);
    EXPECT_GT(mid_no_sg, 1.0e-6F);
    EXPECT_GT(prim_no_sg, 1.0e-6F);

    float ct_sg = 0.0F, mid_sg = 0.0F, prim_sg = 0.0F;
    run_pass(true, ct_sg, mid_sg, prim_sg);
    EXPECT_GT(ct_sg, 1.0e-6F);
    EXPECT_NEAR(ct_sg, ct_no_sg, 1.0e-5F);
    EXPECT_FLOAT_EQ(mid_sg, 0.0F);
    EXPECT_FLOAT_EQ(prim_sg, 0.0F);

    static_cast<void>(cudaFree(d_tok));
    static_cast<void>(cudaFree(d_ext));
    static_cast<void>(cudaFree(d_cf));
    static_cast<void>(cudaFree(d_desc));
    static_cast<void>(cudaFree(d_off));
    static_cast<void>(cudaFree(d_lc));
    static_cast<void>(cudaFree(d_ct_tgt));
    static_cast<void>(cudaFree(d_ct_mask));
}
