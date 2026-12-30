
#include "search_test_support.hpp"

TEST(V72SearchAndBNet, AgariOrderCertifiedExactUraDpAndDoubleRonAsymmetry) {
    // 1. Exact 32-bit reachable-ura bitmask DP vs brute-force subset enumeration over U in {1..4}.
    int unseen[34]{};
    int hero_full[34]{};
    // Indicator face 0 (1m -> dora 2m=face 1): 2 unseen copies, hero holds 3 copies of 2m (w=3)
    unseen[0] = 2;
    hero_full[1] = 3;
    // Indicator face 9 (1p -> dora 2p=face 10): 1 unseen copy, hero holds 2 copies of 2p (w=2)
    unseen[9] = 1;
    hero_full[10] = 2;
    // Indicator face 18 (1s -> dora 2s=face 19): 0 unseen copies, hero holds 4 copies of 2s (impossible!)
    unseen[18] = 0;
    hero_full[19] = 4;
    // Indicator face 27 (East -> dora South=28): 3 unseen copies, hero holds 0 copies of South (w=0)
    unseen[27] = 3;
    hero_full[28] = 0;
    // Indicator face 31 (White -> dora Green=32): 1 unseen copy, hero holds 4 copies of Green (w=4)
    unseen[31] = 1;
    hero_full[32] = 4;

    // Build flat physical tile weights list (total 7 physical tiles) for brute force check.
    std::vector<int> phys_w;
    for (int f = 0; f < 34; ++f) {
        const int df = hydra3::v72::agari_dora_next_face(f);
        for (int c = 0; c < unseen[f]; ++c) {
            phys_w.push_back(hero_full[df]);
        }
    }
    const int n_phys = static_cast<int>(phys_w.size());
    ASSERT_EQ(n_phys, 7);
    for (int U = 1; U <= 5; ++U) {
        std::uint32_t brute_mask = 0U;
        for (int subset = 0; subset < (1 << n_phys); ++subset) {
            if (__builtin_popcount(static_cast<unsigned int>(subset)) != U) {
                continue;
            }
            int s = 0;
            for (int i = 0; i < n_phys; ++i) {
                if ((subset >> i) & 1) {
                    s += phys_w[static_cast<std::size_t>(i)];
                }
            }
            brute_mask |= (1U << static_cast<unsigned int>(s));
        }
        const std::uint32_t dp_mask =
            hydra3::v72::agari_reachable_ura_mask(unseen, hero_full, true, U);
        EXPECT_EQ(dp_mask, brute_mask) << "U=" << U;
    }
    // Non-riichi always returns bit 0 only (1U).
    EXPECT_EQ(hydra3::v72::agari_reachable_ura_mask(unseen, hero_full, false, 3), 1U);

    // 2. CERT_TOP (Tsumo + non-dealer Ron) and Tsumo-only CERT_BOTTOM (NEVER Ron!).
    hydra3::v72::AgariCertRuleParams rules{};
    hydra3::v72::AgariCertInput top_tsumo{};
    top_tsumo.scores[0] = 31000;
    top_tsumo.scores[1] = 28000;
    top_tsumo.scores[2] = 21000;
    top_tsumo.scores[3] = 20000;
    top_tsumo.hero_seat = 0;
    top_tsumo.dealer = 3;
    top_tsumo.round_num = 7;  // South-4 Oorasu
    top_tsumo.live_wall = 12;
    top_tsumo.is_tsumo = true;
    top_tsumo.base_han = 2;
    top_tsumo.base_fu = 30;
    top_tsumo.reachable_ura_mask = (1U << 0U) | (1U << 2U) | (1U << 4U);
    EXPECT_EQ(hydra3::v72::agari_certify_win(top_tsumo, rules), hydra3::v72::AgariCert::CertTop);

    // Non-dealer Ron with Double-Ron enabled stays conservative (None: Triple-Ron Sanchahou abort,
    // Double-Ron Kamicha head-bump, or Dealer-Ron renchan can override), while single-ron -> CertTop.
    hydra3::v72::AgariCertInput top_ron = top_tsumo;
    top_ron.is_tsumo = false;
    top_ron.ron_target_seat = 1;
    hydra3::v72::AgariCertRuleParams single_ron_rules = rules;
    single_ron_rules.allow_double_ron = false;
    EXPECT_EQ(hydra3::v72::agari_certify_win(top_ron, rules), hydra3::v72::AgariCert::None);
    EXPECT_EQ(
        hydra3::v72::agari_certify_win(top_ron, single_ron_rules),
        hydra3::v72::AgariCert::CertTop
    );

    // Dealer Ron with Double-Ron enabled stays conservative (None), with single-ron -> CertTop.
    hydra3::v72::AgariCertInput dlr_ron = top_ron;
    dlr_ron.dealer = 0;
    EXPECT_EQ(hydra3::v72::agari_certify_win(dlr_ron, rules), hydra3::v72::AgariCert::None);
    EXPECT_EQ(
        hydra3::v72::agari_certify_win(dlr_ron, single_ron_rules),
        hydra3::v72::AgariCert::CertTop
    );

    // Oorasu 4th place: hero=seat 0 has 10,000, 3rd has 24,000 (gap = 14,000).
    // Base 1 han 30 fu Tsumo (300/500 = +1,100) with max reachable ura = +1 (2 han 30 fu = +2,000):
    // EVERY reachable k in {0, 1} leaves hero in 4th and ends game -> CERT_BOTTOM on Tsumo!
    hydra3::v72::AgariCertInput bot_tsumo{};
    bot_tsumo.scores[0] = 10000;
    bot_tsumo.scores[1] = 36000;
    bot_tsumo.scores[2] = 30000;
    bot_tsumo.scores[3] = 24000;
    bot_tsumo.hero_seat = 0;
    bot_tsumo.dealer = 3;
    bot_tsumo.round_num = 7;
    bot_tsumo.live_wall = 15;
    bot_tsumo.is_tsumo = true;
    bot_tsumo.base_han = 1;
    bot_tsumo.base_fu = 30;
    bot_tsumo.reachable_ura_mask = (1U << 0U) | (1U << 1U);
    EXPECT_EQ(hydra3::v72::agari_certify_win(bot_tsumo, rules), hydra3::v72::AgariCert::CertBottom);

    // If +7 ura (baiman 4000/8000 -> +16,000, hero 26k vs dealer 16k!) IS reachable -> NOT CertBottom!
    hydra3::v72::AgariCertInput escape_tsumo = bot_tsumo;
    escape_tsumo.reachable_ura_mask |= (1U << 7U);
    EXPECT_EQ(hydra3::v72::agari_certify_win(escape_tsumo, rules), hydra3::v72::AgariCert::None);

    // Haitei (live_wall == 0): MUST NOT certify CertBottom!
    hydra3::v72::AgariCertInput haitei_tsumo = bot_tsumo;
    haitei_tsumo.live_wall = 0;
    EXPECT_EQ(hydra3::v72::agari_certify_win(haitei_tsumo, rules), hydra3::v72::AgariCert::None);

    // CRITICAL ASYMMETRY: Same 4th-place hand on Ron MUST NEVER certify CertBottom!
    hydra3::v72::AgariCertInput bot_ron = bot_tsumo;
    bot_ron.is_tsumo = false;
    bot_ron.ron_target_seat = 1;
    EXPECT_EQ(hydra3::v72::agari_certify_win(bot_ron, rules), hydra3::v72::AgariCert::None);

    // 3. End-to-end Rung-3 Oorasu kernel certification test (overrides adversarial prior!).
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;
    auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;
    hydra3::v72::V72SearchR34Engine eng;
    eng.init(acfg, qcfg, bcfg, acfg, tbl, 16, 32);

    hydra3::v72::V72OorasuState oo{};
    oo.scores[0] = 10000;
    oo.scores[1] = 36000;
    oo.scores[2] = 30000;
    oo.scores[3] = 24000;
    oo.hero_seat = 0;
    oo.dealer = 3;
    oo.round_num = 7;
    oo.live_wall = 15;
    oo.can_tsumo = 1U;
    oo.tsumo_basic_pts = 240;
    oo.tsumo_cert = static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertBottom);

    mahcu::DealInTable34 di{};
    std::int8_t desc[2 * 16]{};
    desc[0 * 16 + mahcu::token_wire_detail::kActionId] = mahcu::kActionTsumo;
    desc[0 * 16 + mahcu::token_wire_detail::kActionKind] = mahcu::token_wire_detail::kKindTsumo;
    desc[1 * 16 + mahcu::token_wire_detail::kActionId] = 0;
    desc[1 * 16 + mahcu::token_wire_detail::kActionKind] = mahcu::token_wire_detail::kKindDiscard;
    desc[1 * 16 + mahcu::token_wire_detail::kActionPrimaryFace] = 0;

    const float q_base[2] = {0.0F, -1.0F};
    const float adv_prior[2] = {10.0F, -10.0F};  // strongly prefers certified-4th Tsumo!
    hydra3::v72::V72SearchR34Config cfg{};
    cfg.enable_agari_certified = true;
    cfg.tau = 0.25F;
    const auto res_bot = eng.eval_rung3_oorasu_direct(oo, di, q_base, adv_prior, desc, 2, cfg);
    EXPECT_EQ(
        res_bot.agari_cert_applied,
        static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertBottom)
    );
    EXPECT_EQ(res_bot.base.best_idx, 1);  // Certified 4th-place Tsumo suppressed!
    EXPECT_FLOAT_EQ(res_bot.base.sigma_star[0], 0.0F);
    EXPECT_NEAR(res_bot.base.sigma_star[1], 1.0F, 1e-5F);

    oo.tsumo_cert = static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertTop);
    const float anti_prior[2] = {-10.0F, 10.0F};  // strongly prefers discard over CERT_TOP Tsumo!
    const auto res_top = eng.eval_rung3_oorasu_direct(oo, di, q_base, anti_prior, desc, 2, cfg);
    EXPECT_EQ(
        res_top.agari_cert_applied,
        static_cast<std::uint8_t>(hydra3::v72::AgariCert::CertTop)
    );
    EXPECT_EQ(res_top.base.best_idx, 0);  // CERT_TOP Tsumo strictly enforced!
    EXPECT_FLOAT_EQ(res_top.base.sigma_star[0], 1.0F);
    EXPECT_FLOAT_EQ(res_top.base.sigma_star[1], 0.0F);
}

TEST(V72SearchAndBNet, R4CompactDescSkipsDoneAndLatchedLanesWithoutOverflow) {
    constexpr int kLanes = 100;
    constexpr int kMaxA = 125;
    constexpr int kLivePerLane = 14;
    constexpr int kDonePerLane = 87;  // full reset mask on terminated lanes (> 64!)
    constexpr std::uint32_t kCapOld = static_cast<std::uint32_t>(kLanes) * 64U;

    std::vector<std::int8_t> h_dense(static_cast<std::size_t>(kLanes) * kMaxA * 16U, -1);
    std::vector<std::uint8_t> h_latch(static_cast<std::size_t>(kLanes), 0U);
    std::vector<std::uint8_t> h_done(static_cast<std::size_t>(kLanes), 0U);
    std::vector<std::int32_t> h_evl(static_cast<std::size_t>(kLanes), 12);

    // 90% of lanes done/latched with all 87 actions populated (would be 90*87=7830 > 6400 overflow!)
    for (int g = 0; g < kLanes; ++g) {
        const bool is_live = (g % 10 == 0);  // 10 live lanes: 0, 10, ..., 90
        if (!is_live) {
            if (g % 2 == 0) {
                h_latch[static_cast<std::size_t>(g)] = 1U;
            } else {
                h_done[static_cast<std::size_t>(g)] = 1U;
            }
            for (int a = 0; a < kDonePerLane; ++a) {
                h_dense[(static_cast<std::size_t>(g) * kMaxA + static_cast<std::size_t>(a)) * 16U] =
                    static_cast<std::int8_t>(a);
            }
        } else {
            for (int a = 0; a < kLivePerLane; ++a) {
                const std::size_t row =
                    (static_cast<std::size_t>(g) * kMaxA + static_cast<std::size_t>(a)) * 16U;
                h_dense[row + 0U] = static_cast<std::int8_t>(a + 1);
                h_dense[row + 3U] = static_cast<std::int8_t>(g);  // tag with lane id
            }
        }
    }

    std::int8_t *d_dense = nullptr, *d_compact = nullptr;
    std::int32_t* d_evl = nullptr;
    std::uint8_t *d_latch = nullptr, *d_done = nullptr, *d_lc = nullptr;
    std::uint32_t *d_offs = nullptr, *d_tc2 = nullptr;
    ASSERT_EQ(cudaMalloc(&d_dense, h_dense.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_compact, static_cast<std::size_t>(kCapOld) * 16U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_evl, h_evl.size() * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_latch, h_latch.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_done, h_done.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, kLanes), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_offs, kLanes * 4U), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_tc2, 8U), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(d_dense, h_dense.data(), h_dense.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_evl, h_evl.data(), h_evl.size() * 4U, cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_latch, h_latch.data(), h_latch.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_done, h_done.data(), h_done.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemset(d_tc2, 0, 8U), cudaSuccess);

    hydra3::v72::V72R4CompactDescParams p{};
    p.dense_desc = d_dense;
    p.ev_lens = d_evl;
    p.latch_done = d_latch;
    p.roll_done = d_done;
    p.compact_desc = d_compact;
    p.offsets_out = d_offs;
    p.lc_out = d_lc;
    p.d_tc2 = d_tc2;
    p.lanes = kLanes;
    p.cap_cands = kCapOld;
    hydra3::v72::v72_r4_compact_desc_run(p, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::uint32_t h_tc2[2]{};
    std::vector<std::uint8_t> h_lc(kLanes, 99U);
    std::vector<std::uint32_t> h_offs(kLanes, 9999U);
    std::vector<std::int8_t> h_compact(static_cast<std::size_t>(kCapOld) * 16U, -1);
    ASSERT_EQ(cudaMemcpy(h_tc2, d_tc2, 8U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_lc.data(), d_lc, kLanes, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_offs.data(), d_offs, kLanes * 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    const std::size_t copy_bytes =
        std::min<std::size_t>(static_cast<std::size_t>(h_tc2[0]) * 16U, h_compact.size());
    if (copy_bytes > 0U) {
        ASSERT_EQ(
            cudaMemcpy(h_compact.data(), d_compact, copy_bytes, cudaMemcpyDeviceToHost),
            cudaSuccess
        );
    }

    EXPECT_EQ(h_tc2[0], static_cast<std::uint32_t>(10 * kLivePerLane));
    EXPECT_EQ(h_tc2[1], 12U);
    for (int g = 0; g < kLanes; ++g) {
        const bool is_live = (g % 10 == 0);
        if (!is_live) {
            EXPECT_EQ(h_lc[static_cast<std::size_t>(g)], 0U);
            EXPECT_EQ(h_offs[static_cast<std::size_t>(g)], 0U);
        } else {
            EXPECT_EQ(h_lc[static_cast<std::size_t>(g)], static_cast<std::uint8_t>(kLivePerLane));
            const std::uint32_t off = h_offs[static_cast<std::size_t>(g)];
            for (int a = 0; a < kLivePerLane; ++a) {
                const std::size_t row =
                    (static_cast<std::size_t>(off) + static_cast<std::size_t>(a)) * 16U;
                EXPECT_EQ(h_compact[row + 0U], static_cast<std::int8_t>(a + 1));
                EXPECT_EQ(h_compact[row + 3U], static_cast<std::int8_t>(g));
            }
        }
    }

    (void)cudaFree(d_dense);
    (void)cudaFree(d_compact);
    (void)cudaFree(d_evl);
    (void)cudaFree(d_latch);
    (void)cudaFree(d_done);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_offs);
    (void)cudaFree(d_tc2);
}

TEST(V72SearchAndBNet, ValidCntZeroGracefulPriorFallbackAndFactorizationA) {
    mahcu::TableSet tbl{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, tbl, err)) << err;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tbl.view, ecfg, 1, std::uint64_t{72680}, false);
    batch.reset();
    batch.self_play(12);

    mahcu::State st_cpu{};
    batch.download_states(&st_cpu);
    const int hero = static_cast<int>(st_cpu.current_player) & 3;
    const int opp0 = (hero + 1) & 3;
    st_cpu.players.riichi[opp0] = true;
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

    std::vector<std::int8_t> h_dd(125U * 16U), h_dc;
    std::int32_t h_evl = 0;
    std::vector<float> h_rows(4U);
    ASSERT_EQ(cudaMemcpy(h_dd.data(), d_dd, h_dd.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(&h_evl, d_evl, 4U, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(h_rows.data(), d_b1r, 16U, cudaMemcpyDeviceToHost), cudaSuccess);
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
    ASSERT_GT(legal_cnt, 1);
    ASSERT_EQ(cudaMemcpy(d_dc, h_dc.data(), h_dc.size(), cudaMemcpyHostToDevice), cudaSuccess);

    const auto acfg = hydra3::v72::v72_fast_12m_config();
    auto qcfg = hydra3::v72::v72_privq_config_from_names("fast12m", "fast12m");
    hydra3::v72::BNetV72Config bcfg{};
    bcfg.enc_width = acfg.width;

    hydra3::v72::V72ModelParams actor, privq;
    actor.allocate_and_init(acfg, std::uint64_t{72681}, false);
    privq.allocate_and_init(qcfg, std::uint64_t{72682}, false);
    hydra3::v72::BNetV72Params bnet;
    bnet.allocate_and_init(bcfg, std::uint64_t{72683});

    constexpr int K = 32;
    hydra3::v72::V72SearchEngine eng;
    eng.init(acfg, qcfg, bcfg, tbl, K);

    // 1. valid_cnt == 0 graceful Rung-0 Actor prior fallback (zero NaNs, q_bar == 0, exact softmax).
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

    hydra3::v72::V72SearchStateInput st_imp{};
    st_imp.tok_v72_pub_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_t72);
    st_imp.desc_i8 = d_dc;
    st_imp.legal_count = legal_cnt;
    st_imp.events_u32 = d_ev;
    st_imp.event_len = h_evl;
    st_imp.row_sums_4 = d_imp_r;
    st_imp.col_sums_37 = d_imp_k;

    const hydra3::v72::V72SearchConfig
        c0{hydra3::v72::V72SearchMode::Rung0, 0, 0.25F, 0.0F, 1.0F, 1ULL};
    const auto r0 = eng.search_decision(actor, &privq, &bnet, st_imp, c0);
    const hydra3::v72::V72SearchConfig
        c2{hydra3::v72::V72SearchMode::Rung2BNet, K, 0.25F, 0.0F, 1.0F, 2ULL};
    const auto r2_imp = eng.search_decision(actor, &privq, &bnet, st_imp, c2);
    EXPECT_EQ(r2_imp.riichi_invalid_worlds, K);
    EXPECT_EQ(r2_imp.best_idx, r0.best_idx);
    EXPECT_EQ(r2_imp.best_mahcu_action, r0.best_mahcu_action);
    EXPECT_NEAR(r2_imp.jensen_gap, 0.0F, 1e-5F);
    for (int a = 0; a < legal_cnt; ++a) {
        EXPECT_TRUE(std::isfinite(r2_imp.sigma_star[a]));
        EXPECT_FLOAT_EQ(r2_imp.q_bar[a], 0.0F);
        EXPECT_NEAR(r2_imp.sigma_star[a], r0.sigma_star[a], 1e-5F);
    }

    // 2. VR-1B privq_factorization_a propagation into v72_search_inject_worlds_kernel:
    //    tile col 103 == 0, opp seat col 102 == 0, tile col 99 sum == full unseen wall pool U!
    hydra3::v72::V72SearchStateInput st_ok = st_imp;
    st_ok.row_sums_4 = d_b1r;
    st_ok.col_sums_37 = d_b1k;
    {
        const mahcu::cuda_detail::ScopedPacketV72PrivFactorizationA guard(true);
        (void)eng.search_decision(actor, &privq, &bnet, st_ok, c2);
    }
    const int unseen_wall_tot = static_cast<int>(h_rows[3] + 0.5F);
    std::vector<__nv_bfloat16> h_priv(
        static_cast<std::size_t>(K) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats)
    );
    ASSERT_EQ(
        cudaMemcpy(
            h_priv.data(),
            eng.last_tok_priv_dev(),
            h_priv.size() * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToHost
        ),
        cudaSuccess
    );
    for (int k = 0; k < K; ++k) {
        const auto* tp = h_priv.data() +
            static_cast<std::size_t>(k) * static_cast<std::size_t>(hydra3::v72::kV72PrivWireFloats);
        float wall_sum = 0.0F;
        for (int f = 0; f < 34; ++f) {
            EXPECT_FLOAT_EQ(
                __bfloat162float(
                    tp[f * hydra3::v72::kV72PrivWireWidth + hydra3::v72::kV72PublicWireWidth + 7]
                ),
                0.0F
            );
            wall_sum +=
                __bfloat162float(
                    tp[f * hydra3::v72::kV72PrivWireWidth + hydra3::v72::kV72PublicWireWidth + 3]
                ) *
                4.0F;
        }
        for (int z = 0; z < 3; ++z) {
            EXPECT_FLOAT_EQ(
                __bfloat162float(
                    tp[(35 + z) * hydra3::v72::kV72PrivWireWidth +
                       hydra3::v72::kV72PublicWireWidth + 6]
                ),
                0.0F
            );
        }
        EXPECT_NEAR(wall_sum, static_cast<float>(unseen_wall_tot), 0.5F);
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
