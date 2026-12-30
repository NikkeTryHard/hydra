
#include "search_test_support.hpp"

TEST(V72SearchAndBNet, OpponentDoraFeatureParityAndDeclaredRiichiTenpaiLegality) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72650}, false);
    batch.reset();
    batch.self_play(12);

    // Download state, set explicit dora indicator 1m (dora = 2m, face 1), and mark opponents
    // rel=0 and rel=1 as declared riichi so BOTH dora parity AND multi-riichi legality are tested!
    mahcu::State st_cpu{};
    batch.download_states(&st_cpu);
    const int hero = static_cast<int>(st_cpu.current_player) & 3;
    const int opp0 = (hero + 1) & 3;
    const int opp1 = (hero + 2) & 3;
    st_cpu.round.dora_indicators[0] = 0;  // 1m indicator -> 2m (face 1) is omote dora!
    st_cpu.round.n_kan_doras = 0;
    st_cpu.players.riichi[opp0] = true;
    st_cpu.players.riichi[opp1] = true;
    batch.upload_states_async(&st_cpu, 1);

    std::uint16_t *d_t71 = nullptr, *d_t72 = nullptr, *d_tpriv_ref = nullptr;
    std::int8_t *d_dd = nullptr, *d_dc = nullptr;
    std::uint32_t* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    float *d_b1c = nullptr, *d_b1r = nullptr, *d_b1k = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_t72, static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMalloc(&d_tpriv_ref, static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats) * 2U),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_dd, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dc, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ev, 72U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1c, 148U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1r, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1k, 37U * 4U), cudaSuccess);

    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_t71;
    pv.desc_i8 = d_dd;
    pv.tok_v72_pub_bf16 = d_t72;
    pv.tok_v72_priv_bf16 = d_tpriv_ref;
    pv.events_u32 = d_ev;
    pv.event_lens = d_evl;
    pv.b1_cd1_4x37 = d_b1c;
    pv.b1_row_sums_4 = d_b1r;
    pv.b1_col_sums_37 = d_b1k;
    batch.encode_packet_v72_dense_async(pv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint16_t> h_t72(static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats));
    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    std::vector<float> h_rows(4U), h_cols(37U);
    ASSERT_EQ(
        cudaMemcpy(h_t72.data(), d_t72, h_t72.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_rows.data(), d_b1r, 16U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_cols.data(), d_b1k, 148U, cudaMemcpyDeviceToHost), cudaSuccess);

    // Confirm public token encodes declared riichi on rows 35 & 36 col 94 and dora_mult on col 7!
    EXPECT_GT(
        __bfloat162float(__ushort_as_bfloat16(h_t72[35U * hydra3::v72::kV72PublicWireWidth + 94U])),
        0.5F
    );
    EXPECT_GT(
        __bfloat162float(__ushort_as_bfloat16(h_t72[36U * hydra3::v72::kV72PublicWireWidth + 94U])),
        0.5F
    );
    std::vector<int> dora_mult(34U, 0);
    for (int f = 0; f < 34; ++f) {
        dora_mult[static_cast<std::size_t>(f)] = static_cast<int>(std::max(
            0.0F,
            __bfloat162float(__ushort_as_bfloat16(
                h_t72[static_cast<std::size_t>(f) * hydra3::v72::kV72PublicWireWidth + 7U]
            )) * 4.0F +
                0.5F
        ));
    }
    ASSERT_GE(dora_mult[1], 1);

    int legal_cnt = 0;
    for (int a = 0; a < 125; ++a) {
        if (h_dd[static_cast<std::size_t>(a) * 16U] >= 0) {
            h_dc.insert(
                h_dc.end(),
                h_dd.begin() + static_cast<std::ptrdiff_t>(a * 16),
                h_dd.begin() + static_cast<std::ptrdiff_t>((a + 1) * 16)
            );
            ++legal_cnt;
        }
    }
    ASSERT_GT(legal_cnt, 0);
    ASSERT_EQ(cudaMemcpy(d_dc, h_dc.data(), h_dc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72651}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72652}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72653});

    constexpr int K = 64;
    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, K);

    hydra3::v72::V72SearchStateInput st{};
    st.tok_v72_pub_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_t72);
    st.desc_i8 = d_dc;
    st.legal_count = legal_cnt;
    st.events_u32 = d_ev;
    st.event_len = h_evl;
    st.row_sums_4 = d_b1r;
    st.col_sums_37 = d_b1k;

    auto is_tenpai_cpu = [&](const std::uint8_t* w4_z) -> bool {
        mahcu::u32 hm = 0U, hp = 0U, hs = 0U, hz = 0U, sm = 0U, sp = 0U, ss = 0U;
        int tot = 0;
        int term_tot = 0;
        int term_pres = 0;
        int term_pairs = 0;
        for (int f = 0; f < 34; ++f) {
            const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
            const mahcu::u32 c = static_cast<mahcu::u32>(w4_z[f]) +
                ((rf >= 0) ? static_cast<mahcu::u32>(w4_z[rf]) : 0U);
            tot += static_cast<int>(c);
            if (f < 9) {
                hm |= c << static_cast<mahcu::u32>(f * 3);
                sm += c;
            } else if (f < 18) {
                hp |= c << static_cast<mahcu::u32>((f - 9) * 3);
                sp += c;
            } else if (f < 27) {
                hs |= c << static_cast<mahcu::u32>((f - 18) * 3);
                ss += c;
            } else {
                hz |= c << static_cast<mahcu::u32>((f - 27) * 3);
            }
            if (f == 0 || f == 8 || f == 9 || f == 17 || f == 18 || f == 26 || f >= 27) {
                term_tot += static_cast<int>(c);
                if (c > 0U) {
                    ++term_pres;
                    if (c == 2U) {
                        ++term_pairs;
                    }
                }
            }
        }
        const mahcu::u64 cw = mahcu::swar::fast_can_win_mask(
            tbl.view,
            hm | (sm << 27U),
            hp | (sp << 27U),
            hs | (ss << 27U),
            hz
        );
        const bool is_kokushi =
            (tot == 13 && term_tot == 13 &&
             (term_pres == 13 || (term_pres == 12 && term_pairs == 1)));
        return ((cw != 0ULL) || is_kokushi) && (tot % 3 == 1);
    };

    for (const auto mode :
         {hydra3::v72::V72SearchMode::Rung1B1, hydra3::v72::V72SearchMode::Rung2BNet}) {
        hydra3::v72::V72SearchConfig sc{mode, K, 0.25F, 0.0F, 1.0F, 72655ULL};
        (void)eng.search_decision(actor, &privq, &bnet, st, sc);

        std::vector<std::uint8_t> hw(static_cast<std::size_t>(K) * 148U);
        std::vector<std::uint16_t> hpriv(
            static_cast<std::size_t>(K) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
        );
        ASSERT_EQ(
            cudaMemcpy(hw.data(), eng.last_worlds_dev(), hw.size(), cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        ASSERT_EQ(
            cudaMemcpy(
                hpriv.data(),
                eng.last_tok_priv_dev(),
                hpriv.size() * 2U,
                cudaMemcpyDeviceToHost
            ),
            cudaSuccess
        );

        int cons_errs = 0;
        int tenpai_ok0 = 0;
        int tenpai_ok1 = 0;
        int dora_mismatch = 0;
        int dora_nonzero_seen = 0;
        int distinct_w0 = 0;
        for (int k = 0; k < K; ++k) {
            const auto* w = hw.data() + static_cast<std::size_t>(k) * 148U;
            if (k > 0 && std::memcmp(w, hw.data(), 37U) != 0) {
                ++distinct_w0;
            }
            for (int z = 0; z < 4; ++z) {
                int rs = 0;
                for (int f = 0; f < 37; ++f) {
                    rs += static_cast<int>(w[z * 37 + f]);
                }
                if (rs != static_cast<int>(h_rows[static_cast<std::size_t>(z)] + 0.5F)) {
                    ++cons_errs;
                }
            }
            for (int f = 0; f < 37; ++f) {
                const int cs = static_cast<int>(w[0 * 37 + f]) + static_cast<int>(w[1 * 37 + f]) +
                    static_cast<int>(w[2 * 37 + f]) + static_cast<int>(w[3 * 37 + f]);
                if (cs != static_cast<int>(h_cols[static_cast<std::size_t>(f)] + 0.5F)) {
                    ++cons_errs;
                }
            }
            if (is_tenpai_cpu(w + 0 * 37)) {
                ++tenpai_ok0;
            }
            if (is_tenpai_cpu(w + 1 * 37)) {
                ++tenpai_ok1;
            }
            // Verify priv col +5 == clamp01(opp_dora * 0.125F) (exact omote dora, NOT red_cnt!)
            for (int z = 0; z < 3; ++z) {
                int opp_dora = 0;
                for (int f = 0; f < 34; ++f) {
                    const int rf = (f == 4) ? 34 : ((f == 13) ? 35 : ((f == 22) ? 36 : -1));
                    const int cnt = static_cast<int>(w[z * 37 + f]) +
                        ((rf >= 0) ? static_cast<int>(w[z * 37 + rf]) : 0);
                    opp_dora += cnt * dora_mult[static_cast<std::size_t>(f)];
                }
                if (opp_dora > 0) {
                    ++dora_nonzero_seen;
                }
                const float exp_v = std::min(1.0F, static_cast<float>(opp_dora) * 0.125F);
                const float got_v = __bfloat162float(__ushort_as_bfloat16(
                    hpriv
                        [(static_cast<std::size_t>(k) * 39U + 35U + static_cast<std::size_t>(z)) *
                             static_cast<std::size_t>(hydra3::v72::kV72PrivWireWidth) +
                         static_cast<std::size_t>(hydra3::v72::kV72PublicWireWidth) + 5U]
                ));
                if (std::fabs(got_v - exp_v) > 1.0e-2F) {
                    ++dora_mismatch;
                }
            }
        }
        EXPECT_EQ(cons_errs, 0);
        EXPECT_EQ(tenpai_ok0, K);
        EXPECT_EQ(tenpai_ok1, K);
        EXPECT_EQ(dora_mismatch, 0);
        EXPECT_GT(dora_nonzero_seen, 0);
        EXPECT_GT(distinct_w0, K / 2);
    }

    (void)cudaFree(d_t71);
    (void)cudaFree(d_t72);
    (void)cudaFree(d_tpriv_ref);
    (void)cudaFree(d_dd);
    (void)cudaFree(d_dc);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
    (void)cudaFree(d_b1c);
    (void)cudaFree(d_b1r);
    (void)cudaFree(d_b1k);
}

TEST(V72SearchAndBNet, Bug2ARiichiValidationGateManzuRiverAndImpossibleHand) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72660}, false);
    batch.reset();
    batch.self_play(12);

    mahcu::State st_cpu{};
    batch.download_states(&st_cpu);
    const int hero = static_cast<int>(st_cpu.current_player) & 3;
    const int opp0 = (hero + 1) & 3;
    st_cpu.players.riichi[opp0] = true;
    st_cpu.players.meld_counts[opp0] = 0;
    // Populate opp0's river with >= 50% Manzu discards (4 Manzu out of 6 = 66.7%), so seat row col
    // 45 (`suit_disc_cnt[0] / dden`) >= 0.5F. Old buggy validation read col 45 as meld_count!
    st_cpu.players.discard_counts[opp0] = 6;
    const int manzu_river[6] = {0, 1, 2, 3, 27, 28};
    for (int i = 0; i < 6; ++i) {
        st_cpu.players.river[opp0][i] = mahcu::river_pack_discard(manzu_river[i], false, i == 5);
    }
    batch.upload_states_async(&st_cpu, 1);

    std::uint16_t *d_t71 = nullptr, *d_t72 = nullptr;
    std::int8_t *d_dd = nullptr, *d_dc = nullptr;
    std::uint32_t* d_ev = nullptr;
    std::int32_t* d_evl = nullptr;
    float *d_b1c = nullptr, *d_b1r = nullptr, *d_b1k = nullptr;
    float *d_imp_r = nullptr, *d_imp_k = nullptr;
    ASSERT_EQ(cudaMalloc(&d_t71, 39U * 64U * 2U), cudaSuccess);
    ASSERT_EQ(
        cudaMalloc(&d_t72, static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats) * 2U),
        cudaSuccess
    );
    ASSERT_EQ(cudaMalloc(&d_dd, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_dc, 125U * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_ev, 72U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1c, 148U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1r, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_b1k, 37U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_imp_r, 4U * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_imp_k, 37U * 4U), cudaSuccess);

    mahcu::PacketV72DenseViews pv{};
    pv.tok_v71_bf16 = d_t71;
    pv.desc_i8 = d_dd;
    pv.tok_v72_pub_bf16 = d_t72;
    pv.events_u32 = d_ev;
    pv.event_lens = d_evl;
    pv.b1_cd1_4x37 = d_b1c;
    pv.b1_row_sums_4 = d_b1r;
    pv.b1_col_sums_37 = d_b1k;
    batch.encode_packet_v72_dense_async(pv, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<std::uint16_t> h_t72(static_cast<std::size_t>(hydra3::v72::kV72PublicWireFloats));
    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    ASSERT_EQ(
        cudaMemcpy(h_t72.data(), d_t72, h_t72.size() * 2U, cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);

    // Confirm opp0 (row 35) has declared riichi (col 94 > 0.5) AND >= 50% Manzu river (col 45 >= 0.5)!
    EXPECT_GT(
        __bfloat162float(__ushort_as_bfloat16(h_t72[35U * hydra3::v72::kV72PublicWireWidth + 94U])),
        0.5F
    );
    EXPECT_GE(
        __bfloat162float(__ushort_as_bfloat16(h_t72[35U * hydra3::v72::kV72PublicWireWidth + 45U])),
        0.5F
    );

    int legal_cnt = 0;
    for (int a = 0; a < 125; ++a) {
        if (h_dd[static_cast<std::size_t>(a) * 16U] >= 0) {
            h_dc.insert(
                h_dc.end(),
                h_dd.begin() + static_cast<std::ptrdiff_t>(a * 16),
                h_dd.begin() + static_cast<std::ptrdiff_t>((a + 1) * 16)
            );
            ++legal_cnt;
        }
    }
    ASSERT_GT(legal_cnt, 0);
    ASSERT_EQ(cudaMemcpy(d_dc, h_dc.data(), h_dc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72661}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72662}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72663});

    constexpr int K = 64;
    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, K);

    hydra3::v72::V72SearchStateInput st{};
    st.tok_v72_pub_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_t72);
    st.desc_i8 = d_dc;
    st.legal_count = legal_cnt;
    st.events_u32 = d_ev;
    st.event_len = h_evl;
    st.row_sums_4 = d_b1r;
    st.col_sums_37 = d_b1k;

    // 1. Valid Manzu-heavy river riichi opponent: ALL K worlds MUST validate as legal tenpai (1U).
    std::vector<std::uint8_t> h_valid(static_cast<std::size_t>(K), 0U);
    for (const auto mode :
         {hydra3::v72::V72SearchMode::Rung1B1, hydra3::v72::V72SearchMode::Rung2BNet}) {
        hydra3::v72::V72SearchConfig sc{mode, K, 0.25F, 0.0F, 1.0F, 72665ULL};
        const auto res = eng.search_decision(actor, &privq, &bnet, st, sc);
        EXPECT_EQ(res.riichi_invalid_worlds, 0);
        ASSERT_EQ(
            cudaMemcpy(h_valid.data(), eng.last_world_valid_dev(), K, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int k = 0; k < K; ++k) {
            EXPECT_EQ(h_valid[static_cast<std::size_t>(k)], 1U);
        }
    }

    // 2. Mathematically impossible unseen pool for 13-tile riichi hand: 19 distinct non-terminal
    //    faces with max copy count 1 and suit step >= 2 -> zero pairs, zero sequences, zero
    //    triplets, max 7 honors (no kokushi). ALL K worlds MUST fail validation!
    const float h_imp_rows[4] = {13.0F, 1.0F, 1.0F, 4.0F};
    float h_imp_cols[37]{};
    const int isolated19[19] =
        {1, 3, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 27, 28, 29, 30, 31, 32, 33};
    for (int f : isolated19) {
        h_imp_cols[f] = 1.0F;
    }
    ASSERT_EQ(
        cudaMemcpy(d_imp_r, h_imp_rows, sizeof(h_imp_rows), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_imp_k, h_imp_cols, sizeof(h_imp_cols), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    hydra3::v72::V72SearchStateInput st_imp = st;
    st_imp.row_sums_4 = d_imp_r;
    st_imp.col_sums_37 = d_imp_k;
    for (const auto mode :
         {hydra3::v72::V72SearchMode::Rung1B1, hydra3::v72::V72SearchMode::Rung2BNet}) {
        hydra3::v72::V72SearchConfig sc{mode, K, 0.25F, 0.0F, 1.0F, 72669ULL};
        const auto res_imp = eng.search_decision(actor, &privq, &bnet, st_imp, sc);
        EXPECT_EQ(res_imp.riichi_invalid_worlds, K);
        ASSERT_EQ(
            cudaMemcpy(h_valid.data(), eng.last_world_valid_dev(), K, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
        for (int k = 0; k < K; ++k) {
            EXPECT_EQ(h_valid[static_cast<std::size_t>(k)], 0U);
        }
    }

    (void)cudaFree(d_t71);
    (void)cudaFree(d_t72);
    (void)cudaFree(d_dd);
    (void)cudaFree(d_dc);
    (void)cudaFree(d_ev);
    (void)cudaFree(d_evl);
    (void)cudaFree(d_b1c);
    (void)cudaFree(d_b1r);
    (void)cudaFree(d_b1k);
    (void)cudaFree(d_imp_r);
    (void)cudaFree(d_imp_k);
}
