#include "wire_gpu_test_support.hpp"

TEST(V72WireGpu, BitExactPublicEventsPrivAndB1Conservation) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    // Upload lookup tables to GPU for device shanten/wait helpers.
    DevBuf<mahcu::u32> d_shanten(ts.shanten.size());
    DevBuf<mahcu::u32> d_hand(ts.hand.size());
    DevBuf<mahcu::u8> d_suit_flags(ts.suit_flags.size());
    DevBuf<mahcu::u32> d_yaku(ts.yaku.size());
    d_shanten.copy_from(ts.shanten);
    d_hand.copy_from(ts.hand);
    d_suit_flags.copy_from(ts.suit_flags);
    d_yaku.copy_from(ts.yaku);
    mahcu::Tables dev_tables = ts.view;
    dev_tables.shanten = d_shanten.ptr;
    dev_tables.hand_bits = d_hand.ptr;
    dev_tables.suit_flags = d_suit_flags.ptr;
    dev_tables.yaku = d_yaku.ptr;

    constexpr int kGames = 64;
    const mahcu::RuleConfig rules{};
    const mahcu::EngineConfig ecfg{};
    mahcu::V72EncodeMeta meta{};
    meta.lambda_id = 2;
    meta.lambda_val = 8.5F;
    meta.rule_meta.era_year_norm = 0.0F;
    meta.rule_meta.lobby_skill_tier = 1.0F;

    std::vector<mahcu::State> h_states(kGames);
    std::vector<mahcu::u16> h_tok71(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV71);
    std::vector<mahcu::u16> ref_tok72(static_cast<std::size_t>(kGames) * mahcu::kTokenFloatsV72);
    std::vector<mahcu::u16> ref_priv72(
        static_cast<std::size_t>(kGames) * mahcu::kPrivTokenFloatsV72
    );
    std::vector<mahcu::u16> ref_priv72_fa(
        static_cast<std::size_t>(kGames) * mahcu::kPrivTokenFloatsV72
    );
    std::vector<mahcu::u32> ref_ev(static_cast<std::size_t>(kGames) * mahcu::kMaxEventsV72, 0U);
    std::vector<mahcu::i32> ref_ev_len(kGames, 0);

    mahcu::V72EncodeMeta meta_fa = meta;
    meta_fa.privq_factorization_a = true;

    std::mt19937 rng(20261210);
    for (int g = 0; g < kGames; ++g) {
        mahcu::u8 deck_order[mahcu::kPhysicalTiles];
        for (int i = 0; i < mahcu::kPhysicalTiles; ++i) {
            deck_order[i] = static_cast<mahcu::u8>(i);
        }
        std::shuffle(deck_order, deck_order + mahcu::kPhysicalTiles, rng);
        mahcu::PreparedRound prep{};
        mahcu::prepare_round_assets(ts.view, rules, deck_order, prep);
        mahcu::reset_with_dealer(ts.view, h_states[static_cast<std::size_t>(g)], g & 3, prep, ecfg);
        auto& st = h_states[static_cast<std::size_t>(g)];
        // Diversify round (East / South / Oorasu / West), honba, kyotaku, and scores.
        st.round.round = static_cast<mahcu::i8>(g % 9);
        st.round.honba = g % 4;
        st.round.kyotaku = static_cast<mahcu::i8>(g % 3);
        for (int p = 0; p < 4; ++p) {
            st.round.score[p] = 250 + ((g * 37 + p * 73) % 240) - 120;
        }

        const int steps = 5 + (g * 11) % 65;
        for (int s = 0; s < steps && !st.terminated && !st.round.terminated_round; ++s) {
            std::vector<int> leg;
            for (int a = 0; a < mahcu::kMaxActions; ++a) {
                if (st.legal_action_mask[a] != 0U) {
                    leg.push_back(a);
                }
            }
            if (leg.empty()) {
                break;
            }
            // Bias toward Riichi and calls on alternating games to exercise every feature path.
            int chosen = leg[rng() % leg.size()];
            if ((g & 1) != 0) {
                for (int a : leg) {
                    if (a == mahcu::kActionRiichi ||
                        (a >= mahcu::kActionPon && a <= mahcu::kActionChiRRed)) {
                        chosen = a;
                        break;
                    }
                }
            }
            mahcu::step(ts.view, st, chosen, prep, ecfg);
        }

        const auto gu = static_cast<std::size_t>(g);
        mahcu::encode_actor_tokens_v71(
            ts.view,
            st,
            rules,
            false,
            h_tok71.data() + gu * mahcu::kTokenFloatsV71,
            nullptr
        );
        mahcu::encode_actor_tokens_v72(
            ts.view,
            st,
            rules,
            meta,
            false,
            ref_tok72.data() + gu * mahcu::kTokenFloatsV72,
            nullptr
        );
        mahcu::encode_priv_tokens_v72(
            ts.view,
            st,
            rules,
            meta,
            ref_priv72.data() + gu * mahcu::kPrivTokenFloatsV72
        );
        mahcu::encode_priv_tokens_v72(
            ts.view,
            st,
            rules,
            meta_fa,
            ref_priv72_fa.data() + gu * mahcu::kPrivTokenFloatsV72
        );
        mahcu::PublicEventV72 ev_tmp[mahcu::kMaxEventsV72];
        ref_ev_len[gu] = mahcu::encode_public_events_v72(st, ev_tmp);
        std::memcpy(
            ref_ev.data() + gu * mahcu::kMaxEventsV72,
            ev_tmp,
            sizeof(mahcu::u32) * mahcu::kMaxEventsV72
        );
    }

    DevBuf<mahcu::State> d_states(kGames);
    DevBuf<mahcu::u16> d_tok71(h_tok71.size());
    DevBuf<mahcu::u16> d_tok72(ref_tok72.size());
    DevBuf<mahcu::u16> d_priv72(ref_priv72.size());
    DevBuf<mahcu::u32> d_ev(ref_ev.size());
    DevBuf<mahcu::i32> d_ev_len(kGames);
    DevBuf<float> d_b1(static_cast<std::size_t>(kGames) * 4U * 37U);
    DevBuf<float> d_b1_rs(static_cast<std::size_t>(kGames) * 4U);
    DevBuf<float> d_b1_cs(static_cast<std::size_t>(kGames) * 37U);
    d_states.copy_from(h_states);
    d_tok71.copy_from(h_tok71);

    mahcu::cuda_detail::PacketV72Config cfg{kGames, rules, meta};
    cfg.tables = dev_tables;
    mahcu::cuda_detail::PacketV72PublicViews pviews{
        d_tok71.ptr,
        d_tok72.ptr,
        d_ev.ptr,
        d_ev_len.ptr
    };
    mahcu::cuda_detail::launch_packet_v72_public_state(d_states.ptr, cfg, pviews, nullptr);

    mahcu::cuda_detail::PacketV72PrivViews
        priv_views{d_tok72.ptr, d_priv72.ptr, d_b1.ptr, d_b1_rs.ptr, d_b1_cs.ptr};
    mahcu::cuda_detail::launch_packet_v72_priv_state(
        d_states.ptr,
        dev_tables,
        cfg,
        priv_views,
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto got_tok72 = d_tok72.copy_to();
    const auto got_priv72 = d_priv72.copy_to();
    const auto got_ev = d_ev.copy_to();
    const auto got_ev_len = d_ev_len.copy_to();
    const auto got_b1 = d_b1.copy_to();
    const auto got_b1_rs = d_b1_rs.copy_to();
    const auto got_b1_cs = d_b1_cs.copy_to();

    int tok_mismatches = 0;
    for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
        if (got_tok72[i] != ref_tok72[i]) {
            if (tok_mismatches < 8) {
                const std::size_t g = i / mahcu::kTokenFloatsV72;
                const std::size_t rem = i % mahcu::kTokenFloatsV72;
                ADD_FAILURE() << "tok72 mismatch g=" << g << " r=" << (rem / mahcu::kTokenWidthV72)
                              << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                              << got_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
            }
            ++tok_mismatches;
        }
    }
    EXPECT_EQ(tok_mismatches, 0);

    int priv_mismatches = 0;
    for (std::size_t i = 0U; i < ref_priv72.size(); ++i) {
        if (got_priv72[i] != ref_priv72[i]) {
            if (priv_mismatches < 8) {
                const std::size_t g = i / mahcu::kPrivTokenFloatsV72;
                const std::size_t rem = i % mahcu::kPrivTokenFloatsV72;
                ADD_FAILURE() << "priv72 mismatch g=" << g
                              << " r=" << (rem / mahcu::kPrivTokenWidthV72)
                              << " c=" << (rem % mahcu::kPrivTokenWidthV72) << " got=0x" << std::hex
                              << got_priv72[i] << " ref=0x" << ref_priv72[i] << std::dec;
            }
            ++priv_mismatches;
        }
    }
    EXPECT_EQ(priv_mismatches, 0);
    EXPECT_EQ(got_ev_len, ref_ev_len);
    EXPECT_EQ(got_ev, ref_ev);

    // Also verify GPU Fast path (`CudaBatch::encode_packet_v72_dense_async`) bit-exact on all 64 games
    // for BOTH legacy priv and Factorization-A priv!
    {
        mahcu::CudaBatch batch(ts.view, ecfg, kGames, 72664ULL, false);
        batch.upload_states_async(h_states.data(), kGames, nullptr);
        DevBuf<mahcu::u16> df_t71(h_tok71.size());
        DevBuf<mahcu::u16> df_t72(ref_tok72.size());
        DevBuf<mahcu::u16> df_priv(ref_priv72.size());
        DevBuf<mahcu::u16> df_priv_fa(ref_priv72_fa.size());
        DevBuf<mahcu::i8> df_desc(static_cast<std::size_t>(kGames) * 125U * 16U);
        DevBuf<mahcu::u32> df_ev(ref_ev.size());
        DevBuf<mahcu::i32> df_evl(kGames);
        mahcu::PacketV72DenseViews dv{};
        dv.tok_v71_bf16 = df_t71.ptr;
        dv.desc_i8 = df_desc.ptr;
        dv.tok_v72_pub_bf16 = df_t72.ptr;
        dv.tok_v72_priv_bf16 = df_priv.ptr;
        dv.events_u32 = df_ev.ptr;
        dv.event_lens = df_evl.ptr;
        batch.encode_packet_v72_dense_async(dv, nullptr);
        {
            const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA guard(true);
            dv.tok_v72_priv_bf16 = df_priv_fa.ptr;
            batch.encode_packet_v72_dense_async(dv, nullptr);
        }
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto fast_tok72 = df_t72.copy_to();
        const auto fast_priv72 = df_priv.copy_to();
        const auto fast_priv72_fa = df_priv_fa.copy_to();
        int fast_pub_err = 0;
        for (std::size_t i = 0U; i < ref_tok72.size(); ++i) {
            if (fast_tok72[i] != ref_tok72[i]) {
                if (fast_pub_err < 8) {
                    const std::size_t g = i / mahcu::kTokenFloatsV72;
                    const std::size_t rem = i % mahcu::kTokenFloatsV72;
                    ADD_FAILURE() << "FAST tok72 mismatch g=" << g
                                  << " r=" << (rem / mahcu::kTokenWidthV72)
                                  << " c=" << (rem % mahcu::kTokenWidthV72) << " got=0x" << std::hex
                                  << fast_tok72[i] << " ref=0x" << ref_tok72[i] << std::dec;
                }
                ++fast_pub_err;
            }
        }
        EXPECT_EQ(fast_pub_err, 0);

        int fast_priv_err = 0;
        int fast_fa_err = 0;
        for (std::size_t i = 0U; i < ref_priv72.size(); ++i) {
            if (fast_priv72[i] != ref_priv72[i]) {
                if (fast_priv_err < 8) {
                    const std::size_t g = i / mahcu::kPrivTokenFloatsV72;
                    const std::size_t rem = i % mahcu::kPrivTokenFloatsV72;
                    ADD_FAILURE() << "FAST priv72 mismatch g=" << g
                                  << " r=" << (rem / mahcu::kPrivTokenWidthV72)
                                  << " c=" << (rem % mahcu::kPrivTokenWidthV72) << " got=0x"
                                  << std::hex << fast_priv72[i] << " ref=0x" << ref_priv72[i]
                                  << std::dec;
                }
                ++fast_priv_err;
            }
            if (fast_priv72_fa[i] != ref_priv72_fa[i]) {
                if (fast_fa_err < 8) {
                    const std::size_t g = i / mahcu::kPrivTokenFloatsV72;
                    const std::size_t rem = i % mahcu::kPrivTokenFloatsV72;
                    ADD_FAILURE() << "FAST priv72_fa mismatch g=" << g
                                  << " r=" << (rem / mahcu::kPrivTokenWidthV72)
                                  << " c=" << (rem % mahcu::kPrivTokenWidthV72) << " got=0x"
                                  << std::hex << fast_priv72_fa[i] << " ref=0x" << ref_priv72_fa[i]
                                  << std::dec;
                }
                ++fast_fa_err;
            }
        }
        EXPECT_EQ(fast_priv_err, 0);
        EXPECT_EQ(fast_fa_err, 0);
        EXPECT_EQ(df_evl.copy_to(), ref_ev_len);
        EXPECT_EQ(df_ev.copy_to(), ref_ev);
    }

    // Exact B1_CD1 row & column conservation on all 64 games!
    for (int g = 0; g < kGames; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        for (std::size_t z = 0U; z < 4U; ++z) {
            float rs = 0.0F;
            for (std::size_t f = 0U; f < 37U; ++f) {
                rs += got_b1[(gu * 4U + z) * 37U + f];
            }
            EXPECT_NEAR(rs, got_b1_rs[gu * 4U + z], 1.0e-5F) << "g=" << g << " z=" << z;
        }
        for (std::size_t f = 0U; f < 37U; ++f) {
            float cs = 0.0F;
            for (std::size_t z = 0U; z < 4U; ++z) {
                cs += got_b1[(gu * 4U + z) * 37U + f];
            }
            EXPECT_NEAR(cs, got_b1_cs[gu * 37U + f], 1.0e-5F) << "g=" << g << " f=" << f;
        }
    }
}

TEST(V72Opt, MuonV72OrthogonalizationQkvSlicesAndNonfiniteSkip) {
    using namespace hydra3::v72;
    cublasHandle_t cublas = nullptr;
    ASSERT_EQ(cublasCreate(&cublas), CUBLAS_STATUS_SUCCESS);

    constexpr int kR = 64;
    constexpr int kC = 128;
    constexpr int kSlices = 3;
    constexpr std::size_t kSliceElems = static_cast<std::size_t>(kR) * kC;
    constexpr std::size_t kTotalElems = kSliceElems * kSlices;

    std::mt19937 rng(20261210);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> h_w(kTotalElems, 0.0F);
    std::vector<float> h_g(kTotalElems);
    for (float& x : h_g) {
        x = nd(rng);
    }

    DevBuf<float> d_w(kTotalElems), d_g(kTotalElems), d_m(kTotalElems);
    DevBuf<float> d_scratch(v72_muon_scratch_floats(kR, kC, kSlices));
    DevBuf<std::uint32_t> d_nf(1);
    d_w.copy_from(h_w);
    d_g.copy_from(h_g);

    // 1. Verify BOTH BF16 TensorCore NS-5 (default fast path) AND exact FP32 NS-5!
    for (bool use_bf16 : {true, false}) {
        d_w.copy_from(h_w);
        std::vector<float> zero_m(kTotalElems, 0.0F);
        d_m.copy_from(zero_m);
        MuonV72Config cfg{};
        cfg.rows = kR;
        cfg.cols = kC;
        cfg.num_slices = kSlices;
        cfg.lr = 1.0F;
        cfg.beta1 = 0.0F;
        cfg.weight_decay = 0.0F;
        cfg.rms_scale = 0.2F;
        cfg.allow_tf32 = false;
        cfg.bf16_ns = use_bf16;
        MuonV72Views views{d_w.ptr, nullptr, d_g.ptr, d_m.ptr, d_scratch.ptr, nullptr, d_nf.ptr};
        launch_v72_muon_step(cublas, cfg, views, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto w_after = d_w.copy_to();
        const float eff_rms = cfg.rms_scale * std::sqrt(static_cast<float>(kC));
        for (int sl = 0; sl < kSlices; ++sl) {
            double diag_sum = 0.0;
            double off_sq = 0.0;
            const std::size_t base = static_cast<std::size_t>(sl) * kSliceElems;
            for (int i = 0; i < kR; ++i) {
                for (int j = 0; j < kR; ++j) {
                    double dot = 0.0;
                    for (int k = 0; k < kC; ++k) {
                        const auto ku = static_cast<std::size_t>(k);
                        const double ui = -static_cast<double>(
                                              w_after[base + static_cast<std::size_t>(i) * kC + ku]
                                          ) /
                            eff_rms;
                        const double uj = -static_cast<double>(
                                              w_after[base + static_cast<std::size_t>(j) * kC + ku]
                                          ) /
                            eff_rms;
                        dot += ui * uj;
                    }
                    if (i == j) {
                        diag_sum += dot;
                    } else {
                        off_sq += dot * dot;
                    }
                }
            }
            const double mean_diag = diag_sum / static_cast<double>(kR);
            const double rms_off = std::sqrt(off_sq / static_cast<double>(kR * (kR - 1)));
            EXPECT_GT(mean_diag, 0.70) << "bf16=" << use_bf16 << " slice=" << sl;
            EXPECT_LT(mean_diag, 1.25) << "bf16=" << use_bf16 << " slice=" << sl;
            EXPECT_LT(rms_off, 0.08) << "bf16=" << use_bf16 << " slice=" << sl;
        }
    }

    // 2. Nonfinite flag == 1 must leave weights & momentum 100% untouched!
    const auto w_before_nf = d_w.copy_to();
    std::vector<std::uint32_t> one = {1U};
    d_nf.copy_from(one);
    MuonV72Config nf_cfg{};
    nf_cfg.rows = kR;
    nf_cfg.cols = kC;
    nf_cfg.num_slices = kSlices;
    MuonV72Views nf_views{d_w.ptr, nullptr, d_g.ptr, d_m.ptr, d_scratch.ptr, nullptr, d_nf.ptr};
    launch_v72_muon_step(cublas, nf_cfg, nf_views, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(d_w.copy_to(), w_before_nf);

    cublasDestroy(cublas);
}
