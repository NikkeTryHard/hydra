
#include "rl_test_support.hpp"

TEST(V72Rl, TerminalVerifiedRingExactCaptureCommitAndGather) {
    using namespace hydra3::v72;
    // Direct deterministic proof of Lock-Free Flat-Pool + Split-Ring Bernoulli G1-TV:
    //   - Held-out lane 0 ((g&7)==0 / g==0 for B=4) routes STRICTLY to calib_ring (0% leak to train!)
    //   - Training lanes 1 & 2 route to train_ring with exact actor-relative rank4, Arena PL u,
    //     and per-lane lambda; freed pending pool slots return to free_stack (d_pend_overflow==0)!
    const int B = 4;
    const int pend_cap = 16;
    const int cap = 16;
    const int calib_cap = 8;
    const int batch_tv = 4;

    std::vector<std::uint16_t> h_tok(
        static_cast<std::size_t>(B) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats),
        0U
    );
    for (int g = 0; g < B; ++g) {
        h_tok
            [static_cast<std::size_t>(g) *
             static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)] =
                static_cast<std::uint16_t>(100 + g);
    }
    std::vector<std::int8_t> h_desc(static_cast<std::size_t>(B) * 2U * 16U, 0);
    for (int g = 0; g < B; ++g) {
        h_desc[(static_cast<std::size_t>(g) * 2U + 1U) * 16U] = static_cast<std::int8_t>(20 + g);
    }
    std::vector<std::uint32_t> h_off = {0U, 2U, 4U, 6U};
    std::vector<std::uint8_t> h_lc = {2U, 2U, 2U, 2U};
    std::vector<std::uint8_t> h_ch = {1U, 1U, 1U, 1U};
    std::vector<std::uint8_t> h_cw = {1U, 1U, 1U, 1U};
    std::vector<float> h_lp = {-0.1F, -2.0F, -0.1F, -2.0F, -0.1F, -2.0F, -0.1F, -2.0F};
    std::vector<float> h_qp = {-0.5F, +0.5F, -0.5F, +0.5F, -0.5F, +0.5F, -0.5F, +0.5F};
    std::vector<float> h_lam = {7.4F, 8.5F, 10.0F, 12.0F};
    std::vector<mahcu::LaneRolloutMeta> h_meta(B);
    for (int g = 0; g < B; ++g) {
        h_meta[static_cast<std::size_t>(g)].current_player = static_cast<std::int8_t>(g & 3);
        h_meta[static_cast<std::size_t>(g)].done = 0U;
    }
    // Lanes 0 (held-out calib), 1 (train), 2 (train) finish; lane 3 stays pending!
    std::vector<std::uint8_t> h_done = {1U, 1U, 1U, 0U};
    // Exact abs-seat final ranks:
    //   Lane 0 (actor_seat=0): abs ranks {1, 0, 2, 3} -> hero 0 is 2nd (rank 1 -> Arena PL u=+0.6)
    //   Lane 1 (actor_seat=1): abs ranks {3, 0, 2, 1} -> hero 1 is 1st (rank 0 -> u=+1.0), rel {0,2,1,3}
    //   Lane 2 (actor_seat=2): abs ranks {0, 1, 3, 2} -> hero 2 is 4th (rank 3 -> u=-1.2), rel {3,2,0,1}
    std::vector<std::uint8_t> h_rk_abs = {1, 0, 2, 3, 3, 0, 2, 1, 0, 1, 3, 2, 0, 1, 2, 3};

    std::uint16_t *d_tok = nullptr, *d_ptok = nullptr, *d_rtok = nullptr, *d_ctok = nullptr,
                  *d_otok = nullptr;
    std::int8_t *d_desc = nullptr, *d_pdesc = nullptr, *d_rdesc = nullptr, *d_cdesc = nullptr,
                *d_odesc = nullptr;
    std::uint32_t *d_off = nullptr, *d_cur = nullptr, *d_ccur = nullptr, *d_gv = nullptr,
                  *d_ovf = nullptr, *d_ooff = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr, *d_cw = nullptr, *d_pseat = nullptr,
                 *d_done = nullptr, *d_rkabs = nullptr, *d_rrk = nullptr, *d_crk = nullptr,
                 *d_olc = nullptr, *d_ork = nullptr;
    float *d_lp = nullptr, *d_qp = nullptr, *d_lam = nullptr, *d_plam = nullptr, *d_rlam = nullptr,
          *d_clam = nullptr, *d_olam = nullptr, *d_ru = nullptr, *d_cu = nullptr, *d_oqt = nullptr,
          *d_oqm = nullptr, *d_oqrk4 = nullptr;
    int *d_phead = nullptr, *d_pnext = nullptr, *d_fstack = nullptr, *d_ftop = nullptr;
    mahcu::LaneRolloutMeta* d_meta = nullptr;

    auto mal = [](auto*& p, std::size_t n) {
        ASSERT_EQ(cudaMalloc(&p, n * sizeof(*p)), cudaSuccess);
        ASSERT_EQ(cudaMemset(p, 0, n * sizeof(*p)), cudaSuccess);
    };
    mal(d_tok, h_tok.size());
    mal(d_ptok,
        static_cast<std::size_t>(pend_cap) *
            static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_rtok,
        static_cast<std::size_t>(cap) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_ctok,
        static_cast<std::size_t>(calib_cap) *
            static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_otok,
        static_cast<std::size_t>(batch_tv) *
            static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats));
    mal(d_desc, h_desc.size());
    mal(d_pdesc, static_cast<std::size_t>(pend_cap) * 16U);
    mal(d_rdesc, static_cast<std::size_t>(cap) * 16U);
    mal(d_cdesc, static_cast<std::size_t>(calib_cap) * 16U);
    mal(d_odesc, static_cast<std::size_t>(batch_tv) * 16U);
    mal(d_off, B);
    mal(d_cur, 1U);
    mal(d_ccur, 1U);
    mal(d_gv, 1U);
    mal(d_ovf, 1U);
    mal(d_ooff, batch_tv);
    mal(d_lc, B);
    mal(d_ch, B);
    mal(d_cw, B);
    mal(d_pseat, pend_cap);
    mal(d_done, B);
    mal(d_rkabs, B * 4U);
    mal(d_rrk, static_cast<std::size_t>(cap) * 4U);
    mal(d_crk, static_cast<std::size_t>(calib_cap) * 4U);
    mal(d_olc, batch_tv);
    mal(d_ork, batch_tv * 4U);
    mal(d_lp, h_lp.size());
    mal(d_qp, h_qp.size());
    mal(d_lam, B);
    mal(d_plam, pend_cap);
    mal(d_rlam, cap);
    mal(d_clam, calib_cap);
    mal(d_olam, batch_tv);
    mal(d_ru, cap);
    mal(d_cu, calib_cap);
    mal(d_oqt, batch_tv);
    mal(d_oqm, batch_tv);
    mal(d_oqrk4, batch_tv * 4U);
    mal(d_phead, B);
    mal(d_pnext, pend_cap);
    mal(d_fstack, pend_cap);
    mal(d_ftop, 1U);
    mal(d_meta, B);

    std::vector<int> init_head(B, -1);
    std::vector<int> init_next(pend_cap, -1);
    std::vector<int> init_stack(pend_cap, 0);
    std::iota(init_stack.begin(), init_stack.end(), 0);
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
    ASSERT_EQ(cudaMemcpy(d_lam, h_lam.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_meta,
            h_meta.data(),
            B * sizeof(mahcu::LaneRolloutMeta),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_done, h_done.data(), B, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_rkabs, h_rk_abs.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_phead, init_head.data(), B * sizeof(int), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_pnext, init_next.data(), pend_cap * sizeof(int), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_fstack, init_stack.data(), pend_cap * sizeof(int), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_ftop, &pend_cap, sizeof(int), cudaMemcpyHostToDevice), cudaSuccess);

    // Step 1: Deterministic p=1.0 Bernoulli capture twice per lane -> 2 slots per lane (8 total)!
    for (std::uint64_t step = 1ULL; step <= 2ULL; ++step) {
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
        ca.lane_lambda_b = d_lam;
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
        ca.pend_cap = pend_cap;
        ca.c_tv = 1.0F;
        ca.p_calib = 1.0F;
        ca.default_lambda = 8.5F;
        ca.rng_seed = 72941ULL;
        ca.rng_step = step;
        ca.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvCapture, 0, 0);
        launch_v72_tv_capture_step(ca, nullptr);
    }

    // Step 2: Commit completed lanes 0 (calib: 2 entries) and 1,2 (train: 4 entries)!
    RlTvCommitArgs com{};
    com.term_done_b = d_done;
    com.term_rank4_abs_b = d_rkabs;
    com.pend_tok_priv = d_ptok;
    com.pend_desc16 = d_pdesc;
    com.pend_seat = d_pseat;
    com.pend_lambda = d_plam;
    com.pend_head = d_phead;
    com.pend_next = d_pnext;
    com.free_stack = d_fstack;
    com.d_free_top = d_ftop;
    com.ring_tok_priv = d_rtok;
    com.ring_desc16 = d_rdesc;
    com.ring_rank4_rel = d_rrk;
    com.ring_hero_u = d_ru;
    com.ring_lambda = d_rlam;
    com.ring_write_cursor = d_cur;
    com.calib_tok_priv = d_ctok;
    com.calib_desc16 = d_cdesc;
    com.calib_rank4_rel = d_crk;
    com.calib_hero_u = d_cu;
    com.calib_lambda = d_clam;
    com.calib_write_cursor = d_ccur;
    com.gen_verified_cnt = d_gv;
    com.games = B;
    com.pend_cap = pend_cap;
    com.ring_cap = cap;
    com.calib_cap = calib_cap;
    com.uma_lambda = 8.5F;
    com.utility_mode = V72UtilityMode::ArenaPlackettLuce;
    com.has_multi_lambda = false;
    launch_v72_tv_commit_completed(com, nullptr);

    std::uint32_t h_cur = 0U, h_ccur = 0U, h_gv = 0U, h_ovf = 0U;
    int h_ftop = 0;
    std::vector<int> h_phead_post(B, -1);
    ASSERT_EQ(cudaMemcpy(&h_cur, d_cur, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_ccur, d_ccur, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_gv, d_gv, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_ovf, d_ovf, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_ftop, d_ftop, sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(h_phead_post.data(), d_phead, B * sizeof(int), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    EXPECT_EQ(h_cur, 4U);  // lanes 1 & 2 (2 each) ONLY
    EXPECT_EQ(h_ccur, 2U);  // held-out lane 0 (2 entries) ONLY -> 0.00% leakage!
    EXPECT_EQ(h_gv, 6U);
    EXPECT_EQ(h_ovf, 0U);
    EXPECT_EQ(h_ftop, pend_cap - 2);  // 6 freed back, 2 still pending on lane 3!
    EXPECT_EQ(h_phead_post[0], -1);
    EXPECT_EQ(h_phead_post[1], -1);
    EXPECT_EQ(h_phead_post[2], -1);
    EXPECT_GE(h_phead_post[3], 0);

    // Step 3: Direct O(1) gather from train_ring and verify exact ground-truth one-hot rank4 & PL u!
    RlTvGatherArgs ga{};
    ga.ring_tok_priv = d_rtok;
    ga.ring_desc16 = d_rdesc;
    ga.ring_rank4_rel = d_rrk;
    ga.ring_hero_u = d_ru;
    ga.ring_lambda = d_rlam;
    ga.out_tok_priv = d_otok;
    ga.out_desc16 = d_odesc;
    ga.out_offsets = d_ooff;
    ga.out_lc = d_olc;
    ga.out_rank4_hard = d_ork;
    ga.out_q_tgt = d_oqt;
    ga.out_q_mask = d_oqm;
    ga.out_q_rk4_soft = d_oqrk4;
    ga.out_lambda = d_olam;
    ga.batch_tv = batch_tv;
    ga.filled_verified = static_cast<int>(h_cur);
    ga.ring_cap = cap;
    ga.default_lambda = 8.5F;
    ga.rng_seed = 72941ULL;
    ga.rng_step = 3ULL;
    ga.rng_stream_id = make_v72_rng_stream(V72RngDomain::TvGather, 0, 0);
    launch_v72_tv_gather_minibatch(ga, nullptr);

    std::vector<std::uint16_t> h_otok(
        static_cast<std::size_t>(batch_tv) *
        static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
    );
    std::vector<std::int8_t> h_odesc(static_cast<std::size_t>(batch_tv) * 16U);
    std::vector<std::uint32_t> h_ooff(batch_tv);
    std::vector<std::uint8_t> h_olc(batch_tv), h_ork(batch_tv * 4U);
    std::vector<float> h_oqt(batch_tv), h_oqm(batch_tv), h_oqrk4(batch_tv * 4U);
    ASSERT_EQ(
        cudaMemcpy(h_otok.data(), d_otok, h_otok.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_odesc.data(), d_odesc, h_odesc.size(), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(h_ooff.data(), d_ooff, batch_tv * 4U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_olc.data(), d_olc, batch_tv, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_ork.data(), d_ork, batch_tv * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_oqt.data(), d_oqt, batch_tv * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_oqm.data(), d_oqm, batch_tv * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(h_oqrk4.data(), d_oqrk4, batch_tv * 16U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );

    for (int i = 0; i < batch_tv; ++i) {
        const auto iu = static_cast<std::size_t>(i);
        EXPECT_EQ(h_ooff[iu], static_cast<std::uint32_t>(i));
        EXPECT_EQ(h_olc[iu], 1U);
        EXPECT_FLOAT_EQ(h_oqm[iu], 1.0F);
        const std::uint16_t tag =
            h_otok[iu * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)];
        ASSERT_TRUE(tag == 101U || tag == 102U);  // NEVER held-out lane 0 (100)!
        if (tag == 101U) {
            EXPECT_EQ(h_odesc[iu * 16U], 21);
            EXPECT_NEAR(h_oqt[iu], 1.0F, 1.0e-6F);
            EXPECT_EQ(h_ork[iu * 4U + 0U], 0U);
            EXPECT_EQ(h_ork[iu * 4U + 1U], 2U);
            EXPECT_EQ(h_ork[iu * 4U + 2U], 1U);
            EXPECT_EQ(h_ork[iu * 4U + 3U], 3U);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 0U], 1.0F);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 3U], 0.0F);
        } else {
            EXPECT_EQ(h_odesc[iu * 16U], 22);
            EXPECT_NEAR(h_oqt[iu], -1.2F, 1.0e-6F);
            EXPECT_EQ(h_ork[iu * 4U + 0U], 3U);
            EXPECT_EQ(h_ork[iu * 4U + 1U], 2U);
            EXPECT_EQ(h_ork[iu * 4U + 2U], 0U);
            EXPECT_EQ(h_ork[iu * 4U + 3U], 1U);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 3U], 1.0F);
            EXPECT_FLOAT_EQ(h_oqrk4[iu * 4U + 0U], 0.0F);
        }
    }

    // Step 4: Verify calib_ring holds ONLY held-out lane 0 (tag 100, Arena PL 2nd = +0.6)!
    ga.ring_tok_priv = d_ctok;
    ga.ring_desc16 = d_cdesc;
    ga.ring_rank4_rel = d_crk;
    ga.ring_hero_u = d_cu;
    ga.ring_lambda = d_clam;
    ga.batch_tv = 2;
    ga.filled_verified = static_cast<int>(h_ccur);
    ga.ring_cap = calib_cap;
    launch_v72_tv_gather_minibatch(ga, nullptr);
    ASSERT_EQ(
        cudaMemcpy(
            h_otok.data(),
            d_otok,
            2U * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U,
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_oqt.data(), d_oqt, 2U * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    EXPECT_EQ(h_otok[0], 100U);
    EXPECT_NEAR(h_oqt[0], 0.6F, 1.0e-6F);

    (void)cudaFree(d_tok);
    (void)cudaFree(d_ptok);
    (void)cudaFree(d_rtok);
    (void)cudaFree(d_ctok);
    (void)cudaFree(d_otok);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_pdesc);
    (void)cudaFree(d_rdesc);
    (void)cudaFree(d_cdesc);
    (void)cudaFree(d_odesc);
    (void)cudaFree(d_off);
    (void)cudaFree(d_cur);
    (void)cudaFree(d_ccur);
    (void)cudaFree(d_gv);
    (void)cudaFree(d_ovf);
    (void)cudaFree(d_ooff);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_cw);
    (void)cudaFree(d_pseat);
    (void)cudaFree(d_done);
    (void)cudaFree(d_rkabs);
    (void)cudaFree(d_rrk);
    (void)cudaFree(d_crk);
    (void)cudaFree(d_olc);
    (void)cudaFree(d_ork);
    (void)cudaFree(d_lp);
    (void)cudaFree(d_qp);
    (void)cudaFree(d_lam);
    (void)cudaFree(d_plam);
    (void)cudaFree(d_rlam);
    (void)cudaFree(d_clam);
    (void)cudaFree(d_olam);
    (void)cudaFree(d_ru);
    (void)cudaFree(d_cu);
    (void)cudaFree(d_oqt);
    (void)cudaFree(d_oqm);
    (void)cudaFree(d_oqrk4);
    (void)cudaFree(d_phead);
    (void)cudaFree(d_pnext);
    (void)cudaFree(d_fstack);
    (void)cudaFree(d_ftop);
    (void)cudaFree(d_meta);
}

TEST(V72Rl, PhiloxOpenFloatNeverHitsOneOrZero) {
    using namespace hydra3::v72;
    const std::uint32_t edge_bits[] = {
        0U,
        1U,
        511U,
        512U,
        0x7FFFFFFFU,
        0x80000000U,
        0xFFFFFE00U,
        0xFFFFFFFEU,
        0xFFFFFFFFU,
    };
    for (std::uint32_t b : edge_bits) {
        const float u = philox_u01_open(b);
        EXPECT_GT(u, 0.0F) << "bits=" << b;
        EXPECT_LT(u, 1.0F) << "bits=" << b;
        const float gumbel = -std::log(-std::log(u));
        EXPECT_TRUE(std::isfinite(gumbel)) << "bits=" << b << " u=" << u;
    }
    // Verify extreme upper edge is strictly < 1.0f with exact 23-bit midpoint spacing (1 - 2^-24).
    EXPECT_LT(philox_u01_open(0xFFFFFFFFU), 1.0F);
    EXPECT_GT(philox_u01_open(0xFFFFFFFFU), 0.9999999F);
}

TEST(V72Rl, LogSoftmaxSampleTemperatureConsistency) {
    using namespace hydra3::v72;
    constexpr int B = 2;
    constexpr int TC = 6;
    const std::vector<std::uint32_t> h_off = {0U, 3U};
    const std::vector<std::uint8_t> h_lc = {3U, 3U};
    const std::vector<float> h_logits = {1.5F, -0.5F, 0.25F, -2.0F, 0.0F, 2.0F};
    std::vector<std::int8_t> h_desc(TC * 16U, 0);
    for (int i = 0; i < TC; ++i) {
        h_desc[static_cast<std::size_t>(i) * 16U] = static_cast<std::int8_t>(i);
    }

    float *d_l = nullptr, *d_lp = nullptr;
    std::int8_t* d_desc = nullptr;
    std::uint32_t* d_off = nullptr;
    std::uint8_t *d_lc = nullptr, *d_ch = nullptr;
    std::int32_t* d_aid = nullptr;
    ASSERT_EQ(cudaMalloc(&d_l, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lp, TC * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, B * sizeof(std::uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ch, B), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_aid, B * sizeof(std::int32_t)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_l, h_logits.data(), TC * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_off, h_off.data(), B * 4U, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), B, cudaMemcpyHostToDevice), cudaSuccess);

    for (float inv_t : {0.5F, 2.0F}) {
        RlSampleV72Config scfg{};
        scfg.batch = B;
        scfg.inv_temp = inv_t;
        scfg.rng_seed = 72999ULL;
        scfg.rng_step = 1ULL;
        scfg.rng_stream_id = make_v72_rng_stream(V72RngDomain::ActorRollout, 0, 0);
        launch_v72_logsoftmax_sample(
            scfg,
            {d_l, d_desc, d_off, d_lc, d_lp, d_ch, d_aid, nullptr, nullptr},
            nullptr
        );
        std::vector<float> h_lp(TC, 0.0F);
        ASSERT_EQ(cudaMemcpy(h_lp.data(), d_lp, TC * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
        for (int g = 0; g < B; ++g) {
            const int off = static_cast<int>(h_off[static_cast<std::size_t>(g)]);
            const int n = static_cast<int>(h_lc[static_cast<std::size_t>(g)]);
            double mx = -1.0e30;
            for (int a = 0; a < n; ++a) {
                const auto idx = static_cast<std::size_t>(off + a);
                mx = std::max(mx, static_cast<double>(h_logits[idx]) * static_cast<double>(inv_t));
            }
            double se = 0.0;
            for (int a = 0; a < n; ++a) {
                const auto idx = static_cast<std::size_t>(off + a);
                se +=
                    std::exp(static_cast<double>(h_logits[idx]) * static_cast<double>(inv_t) - mx);
            }
            const double lz = mx + std::log(se);
            for (int a = 0; a < n; ++a) {
                const auto idx = static_cast<std::size_t>(off + a);
                const double ref_lp =
                    static_cast<double>(h_logits[idx]) * static_cast<double>(inv_t) - lz;
                EXPECT_NEAR(static_cast<double>(h_lp[idx]), ref_lp, 1.0e-5);
            }
        }
    }

    (void)cudaFree(d_l);
    (void)cudaFree(d_lp);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_off);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_ch);
    (void)cudaFree(d_aid);
}
