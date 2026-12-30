#include "eval_test_support.hpp"

TEST(V72Eval, ContinuousRefillBitExactParityWithWaveMode) {
    // Proves continuous quad-slot refill + active-lane compaction produces bit-for-bit identical
    // outcomes, quad PL120 vectors, and all 20 AIVAT channel z-scores vs locked wave mode!
    hydra3::v72::V72EvalConfig base{};
    base.cand_type = "v71";
    base.cand_ckpt = "__synthetic__";
    base.opp_type = "v71";
    base.opp_ckpt = "__synthetic__";
    base.cand_fp32 = true;
    base.opp_fp32 = true;
    base.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    base.games = 8;  // 4 games (1 quad) per direction -> 2 unified quads, refill at batch=4
    base.batch_games = 4;
    base.use_aivat = true;
    base.bidirectional = true;
    base.seed = 72901ULL;

    hydra3::v72::V72EvalConfig wave_cfg = base;
    wave_cfg.continuous_refill = false;
    const auto s_wave = hydra3::v72::run_v72_paired_eval(wave_cfg);

    hydra3::v72::V72EvalConfig cont_cfg = base;
    cont_cfg.continuous_refill = true;
    const auto s_cont = hydra3::v72::run_v72_paired_eval(cont_cfg);

    EXPECT_EQ(s_cont.games_completed, 8);
    EXPECT_EQ(s_cont.quads_completed, 2);
    EXPECT_EQ(s_cont.games_completed, s_wave.games_completed);
    EXPECT_EQ(s_cont.quads_completed, s_wave.quads_completed);
    EXPECT_DOUBLE_EQ(s_cont.arena_pl_raw, s_wave.arena_pl_raw);
    EXPECT_DOUBLE_EQ(s_cont.arena_pl_norm, s_wave.arena_pl_norm);
    EXPECT_DOUBLE_EQ(s_cont.mean_rank, s_wave.mean_rank);
    EXPECT_DOUBLE_EQ(s_cont.mean_score, s_wave.mean_score);
    EXPECT_DOUBLE_EQ(s_cont.pt_7d, s_wave.pt_7d);
    EXPECT_DOUBLE_EQ(s_cont.dir_1v3.arena_pl_raw, s_wave.dir_1v3.arena_pl_raw);
    EXPECT_DOUBLE_EQ(s_cont.dir_3v1_opp.arena_pl_raw, s_wave.dir_3v1_opp.arena_pl_raw);
    for (int r = 0; r < 4; ++r) {
        EXPECT_DOUBLE_EQ(s_cont.rank_rates[r], s_wave.rank_rates[r]);
    }
    ASSERT_EQ(s_cont.quad_pl120_net.size(), s_wave.quad_pl120_net.size());
    for (std::size_t q = 0U; q < s_wave.quad_pl120_net.size(); ++q) {
        EXPECT_DOUBLE_EQ(s_cont.quad_pl120_net[q], s_wave.quad_pl120_net[q]) << "quad=" << q;
        EXPECT_DOUBLE_EQ(s_cont.quad_raw_pl120_net[q], s_wave.quad_raw_pl120_net[q])
            << "raw quad=" << q;
    }
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        EXPECT_DOUBLE_EQ(s_cont.aivat_channel_z[c], s_wave.aivat_channel_z[c])
            << "aivat channel=" << c;
    }
}

TEST(V72Eval, ContinuousRefillV72Bf16ParityWithWaveMode) {
    // Also verify v7.2 fast12m (BF16+TF32) multi-wave continuous refill + AIVAT in a parallel
    // test case so CTest + CUDA MPS executes both v7.1 and v7.2 continuous-refill suites at t=0:
    // 1. 100% bit-exact continuous-mode self-repeatability (run 1 == run 2 after Fix 0.1!)
    // 2. Valid completion, simplex conservation, and finite AIVAT across wave vs continuous
    // 3. Bit-exact wave-vs-cont parity when shapes match (and on sm_90a where BF16 buckets match!)
    hydra3::v72::V72EvalConfig v72_base{};
    v72_base.cand_type = "v72";
    v72_base.cand_ckpt = "__synthetic__";
    v72_base.cand_arch = "fast12m";
    v72_base.opp_type = "v72";
    v72_base.opp_ckpt = "__synthetic__";
    v72_base.opp_arch = "fast12m";
    v72_base.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    v72_base.games = 16;  // 4 quads across batch_games=8 (2 quads/wave -> continuous refills!)
    v72_base.batch_games = 8;
    v72_base.use_aivat = true;
    v72_base.bidirectional = false;
    v72_base.seed = 72907ULL;

    v72_base.continuous_refill = false;
    const auto v72_wave = hydra3::v72::run_v72_paired_eval(v72_base);
    v72_base.continuous_refill = true;
    const auto v72_cont1 = hydra3::v72::run_v72_paired_eval(v72_base);
    const auto v72_cont2 = hydra3::v72::run_v72_paired_eval(v72_base);

    EXPECT_EQ(v72_wave.games_completed, 16);
    EXPECT_EQ(v72_wave.quads_completed, 4);
    EXPECT_EQ(v72_cont1.games_completed, 16);
    EXPECT_EQ(v72_cont1.quads_completed, 4);
    EXPECT_NEAR(
        v72_cont1.rank_rates[0] + v72_cont1.rank_rates[1] + v72_cont1.rank_rates[2] +
            v72_cont1.rank_rates[3],
        1.0,
        1.0e-12
    );
    EXPECT_GT(v72_cont1.mean_score, 10000.0);
    EXPECT_LT(v72_cont1.mean_score, 40000.0);
    // Strict bit-exact self-repeatability across identical continuous-refill runs on ALL GPUs!
    EXPECT_DOUBLE_EQ(v72_cont1.arena_pl_raw, v72_cont2.arena_pl_raw);
    EXPECT_DOUBLE_EQ(v72_cont1.mean_rank, v72_cont2.mean_rank);
    EXPECT_DOUBLE_EQ(v72_cont1.mean_score, v72_cont2.mean_score);
    ASSERT_EQ(v72_cont1.quad_pl120_net.size(), v72_cont2.quad_pl120_net.size());
    for (std::size_t q = 0U; q < v72_cont1.quad_pl120_net.size(); ++q) {
        EXPECT_DOUBLE_EQ(v72_cont1.quad_pl120_net[q], v72_cont2.quad_pl120_net[q])
            << "v72 quad=" << q;
    }
    for (int c = 0; c < mahcu::kAivatChannels; ++c) {
        EXPECT_TRUE(std::isfinite(v72_cont1.aivat_channel_z[c]));
        EXPECT_DOUBLE_EQ(v72_cont1.aivat_channel_z[c], v72_cont2.aivat_channel_z[c])
            << "v72 cont repeat aivat channel=" << c;
    }
    if (hydra3::v72::v72_require_gpu_target() == hydra3::v72::V72GpuTarget::Gh200) {
        EXPECT_DOUBLE_EQ(v72_cont1.arena_pl_raw, v72_wave.arena_pl_raw);
        EXPECT_DOUBLE_EQ(v72_cont1.mean_rank, v72_wave.mean_rank);
        EXPECT_DOUBLE_EQ(v72_cont1.mean_score, v72_wave.mean_score);
        for (int c = 0; c < mahcu::kAivatChannels; ++c) {
            EXPECT_DOUBLE_EQ(v72_cont1.aivat_channel_z[c], v72_wave.aivat_channel_z[c])
                << "v72 gh200 wave-vs-cont aivat channel=" << c;
        }
    }
    // Same-shape wave-vs-continuous bit-exactness on ALL GPUs (games == batch_games == 8)
    hydra3::v72::V72EvalConfig v72_same = v72_base;
    v72_same.games = 8;
    v72_same.batch_games = 8;
    v72_same.continuous_refill = false;
    const auto v72_same_w = hydra3::v72::run_v72_paired_eval(v72_same);
    v72_same.continuous_refill = true;
    const auto v72_same_c = hydra3::v72::run_v72_paired_eval(v72_same);
    EXPECT_DOUBLE_EQ(v72_same_c.arena_pl_raw, v72_same_w.arena_pl_raw);
    EXPECT_DOUBLE_EQ(v72_same_c.mean_score, v72_same_w.mean_score);
}

TEST(V72Eval, ContinuousRefillAndAivatResetSanitizerSmoke) {
    // Bounded single-refill + AIVAT-reset smoke so v72_eval_prepare_refill_kernel and
    // aivat_reset_kernel stay covered in <1s under default uncapped racecheck/initcheck/synccheck.
    EXPECT_NO_THROW(
        hydra3::v72::run_v72_eval_refill_aivat_sanitizer_smoke(HYDRA3_TEST_ASSETS_DIR, 72919ULL)
    );
}

#ifdef HYDRA3_HAS_BC_RUST
TEST(V72Eval, MjaiRequestIdLeadingZeroQuotedValidJson) {
    const std::string gpu_name =
        hydra3::v72::v72_gpu_target_name(hydra3::v72::v72_require_gpu_target());
    const std::string init_events =
        "[{\"type\":\"start_game\",\"id\":0},"
        "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"dora_marker\":\"5p\",\"kyoku\":1,"
        "\"honba\":0,\"kyotaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],"
        "\"tehais\":["
        "[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"1p\",\"2p\",\"3p\","
        "\"E\"],"
        "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"],"
        "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"],"
        "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"]]},"
        "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"E\"}]";
    const std::string script =
        "{\"op\":\"set_player_ids\",\"player_ids\":[0,0,0]}\n"
        "{\"op\":\"react_batch\",\"request_id\":\"00\",\"states\":["
        "{\"index\":0,\"player_id\":0,\"request_id\":\"0123\",\"events\":" +
        init_events +
        "},"
        "{\"index\":1,\"player_id\":0,\"request_id\":\"0\",\"events\":" +
        init_events +
        "},"
        "{\"index\":2,\"player_id\":0,\"request_id\":\"42\",\"events\":" +
        init_events +
        "}"
        "]}\n"
        "{\"op\":\"quit\"}\n";
    std::istringstream in(script);
    std::ostringstream out;
    const int rc = hydra3::v72::run_mjai_serve_v72_io(
        {"mjai-serve-v72",
         "--gpu",
         gpu_name,
         "--cand",
         "__synthetic__",
         "--arch",
         "fast12m",
         "--assets",
         HYDRA3_TEST_ASSETS_DIR,
         "--search-rung",
         "0"},
        in,
        out
    );
    EXPECT_EQ(rc, 0) << out.str();
    const std::string resp = out.str();
    EXPECT_EQ(resp.find("\"error\""), std::string::npos) << resp;
    // RFC-8259: leading-zero digit strings ("00", "0123") MUST remain quoted JSON strings,
    // while "0" and non-zero-led integers ("42") emit as valid JSON numbers.
    EXPECT_NE(resp.find("\"request_id\":\"00\""), std::string::npos) << resp;
    EXPECT_EQ(resp.find("\"request_id\":00"), std::string::npos) << resp;
    EXPECT_NE(resp.find("\"request_ids\":[\"0123\",0,42]"), std::string::npos) << resp;
    EXPECT_EQ(resp.find("\"request_ids\":[0123"), std::string::npos) << resp;
}
#endif

TEST(V72Eval, AgariCertified0PlyRc7KernelExactMasking) {
    using namespace hydra3::v72;
    const std::uint16_t bf1 = mahcu::token_wire_detail::float_to_bfloat16_bits(1.0F);
    constexpr int kSlots = 7;
    // Per-slot legal counts: [2, 2, 2, 2, 2, 3, 2] => total_cands = 15.
    const std::vector<std::uint8_t> h_lc = {2U, 2U, 2U, 2U, 2U, 3U, 2U};
    const std::vector<std::uint32_t> h_off = {0U, 2U, 4U, 6U, 8U, 10U, 13U};
    constexpr std::size_t kTC = 15U;

    std::vector<std::int8_t> h_desc(kTC * 16U, 0);
    auto set_kind = [&](std::size_t idx, int kind) {
        h_desc[idx * 16U + 1U] = static_cast<std::int8_t>(kind);
    };
    // Slot 0: normal turn (Tsumo + Discard, all flags 0)
    set_kind(0U, mahcu::token_wire_detail::kKindTsumo);
    set_kind(1U, mahcu::token_wire_detail::kKindDiscard);
    // Slot 1: cb_tsumo (Tsumo + Discard)
    set_kind(2U, mahcu::token_wire_detail::kKindTsumo);
    set_kind(3U, mahcu::token_wire_detail::kKindDiscard);
    // Slot 2: cb_ron non-Riichi & non-Haitei (Ron + Pass)
    set_kind(4U, mahcu::token_wire_detail::kKindRon);
    set_kind(5U, mahcu::token_wire_detail::kKindPass);
    // Slot 3: Riichi Ron guard (still_4th=1, hero_riichi=1 -> MUST NOT mask Ron!)
    set_kind(6U, mahcu::token_wire_detail::kKindRon);
    set_kind(7U, mahcu::token_wire_detail::kKindPass);
    // Slot 4: Haitei Ron guard (still_4th=1, is_haitei=1 -> MUST NOT mask Ron!)
    set_kind(8U, mahcu::token_wire_detail::kKindRon);
    set_kind(9U, mahcu::token_wire_detail::kKindPass);
    // Slot 5: CertTop (Tsumo + Discard + RiichiDiscard -> mask non-wins!)
    set_kind(10U, mahcu::token_wire_detail::kKindTsumo);
    set_kind(11U, mahcu::token_wire_detail::kKindDiscard);
    set_kind(12U, mahcu::token_wire_detail::kKindRiichiDiscard);
    // Slot 6: Empty-mask safety guard (cb_tsumo=1, ALL legal actions are Tsumo -> mask NOTHING!)
    set_kind(13U, mahcu::token_wire_detail::kKindTsumo);
    set_kind(14U, mahcu::token_wire_detail::kKindTsumo);

    constexpr std::size_t kStride = static_cast<std::size_t>(kV72PublicWireFloats);
    constexpr std::size_t kM38 = 38U * static_cast<std::size_t>(kV72PublicWireWidth);
    constexpr std::size_t kS34 = 34U * static_cast<std::size_t>(kV72PublicWireWidth);
    std::vector<std::uint16_t> h_tok(static_cast<std::size_t>(kSlots) * kStride, 0U);
    h_tok[1U * kStride + kM38 + 114U] = bf1;  // Slot 1: cb_tsumo
    h_tok[2U * kStride + kM38 + 116U] = bf1;  // Slot 2: cb_ron (non-Riichi, non-Haitei)
    h_tok[3U * kStride + kM38 + 116U] = bf1;  // Slot 3: still_4th + hero_riichi
    h_tok[3U * kStride + kS34 + 94U] = bf1;
    h_tok[4U * kStride + kM38 + 116U] = bf1;  // Slot 4: still_4th + is_haitei
    h_tok[4U * kStride + kM38 + 17U] = bf1;
    h_tok[5U * kStride + kM38 + 115U] = bf1;  // Slot 5: CertTop
    h_tok[6U * kStride + kM38 + 114U] = bf1;  // Slot 6: empty-mask guard

    const std::vector<float> h_logits_init = {
        3.0F,
        1.0F,
        4.0F,
        0.5F,
        5.0F,
        -0.5F,
        6.0F,
        0.2F,
        7.0F,
        0.3F,
        -2.0F,
        8.0F,
        9.0F,
        2.5F,
        1.5F
    };

    std::uint16_t* d_tok = nullptr;
    std::int8_t* d_desc = nullptr;
    std::uint32_t* d_off = nullptr;
    std::uint8_t* d_lc = nullptr;
    float* d_logits = nullptr;
    ASSERT_EQ(cudaMalloc(&d_tok, h_tok.size() * sizeof(std::uint16_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_desc, h_desc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_off, h_off.size() * sizeof(std::uint32_t)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_lc, h_lc.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_logits, h_logits_init.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_tok,
            h_tok.data(),
            h_tok.size() * sizeof(std::uint16_t),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        cudaSuccess
    );
    ASSERT_EQ(
        cudaMemcpy(
            d_off,
            h_off.data(),
            h_off.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );
    ASSERT_EQ(cudaMemcpy(d_lc, h_lc.data(), h_lc.size(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(
        cudaMemcpy(
            d_logits,
            h_logits_init.data(),
            h_logits_init.size() * sizeof(float),
            cudaMemcpyHostToDevice
        ),
        cudaSuccess
    );

    eval_detail::launch_v72_eval_apply_agari_cert_0ply(
        d_tok,
        d_desc,
        d_off,
        d_lc,
        d_logits,
        kSlots,
        nullptr
    );
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<float> out(kTC, 0.0F);
    ASSERT_EQ(
        cudaMemcpy(out.data(), d_logits, out.size() * sizeof(float), cudaMemcpyDeviceToHost),
        cudaSuccess
    );
    (void)cudaFree(d_logits);
    (void)cudaFree(d_lc);
    (void)cudaFree(d_off);
    (void)cudaFree(d_desc);
    (void)cudaFree(d_tok);

    // Slot 0: unchanged
    EXPECT_FLOAT_EQ(out[0], h_logits_init[0]);
    EXPECT_FLOAT_EQ(out[1], h_logits_init[1]);
    // Slot 1: Tsumo masked, Discard unchanged
    EXPECT_LT(out[2], -1.0e10F);
    EXPECT_FLOAT_EQ(out[3], h_logits_init[3]);
    // Slot 2: non-Riichi/non-Haitei Ron masked, Pass unchanged
    EXPECT_LT(out[4], -1.0e10F);
    EXPECT_FLOAT_EQ(out[5], h_logits_init[5]);
    // Slot 3: Riichi Ron MUST NOT be masked!
    EXPECT_FLOAT_EQ(out[6], h_logits_init[6]);
    EXPECT_FLOAT_EQ(out[7], h_logits_init[7]);
    // Slot 4: Haitei Ron MUST NOT be masked!
    EXPECT_FLOAT_EQ(out[8], h_logits_init[8]);
    EXPECT_FLOAT_EQ(out[9], h_logits_init[9]);
    // Slot 5: CertTop keeps Tsumo, masks Discard + RiichiDiscard
    EXPECT_FLOAT_EQ(out[10], h_logits_init[10]);
    EXPECT_LT(out[11], -1.0e10F);
    EXPECT_LT(out[12], -1.0e10F);
    // Slot 6: Empty-mask safety guard leaves all actions untouched
    EXPECT_FLOAT_EQ(out[13], h_logits_init[13]);
    EXPECT_FLOAT_EQ(out[14], h_logits_init[14]);
}

TEST(V72Eval, DualAgariReportAndV73Mini5mSmoke) {
    hydra3::v72::V72EvalConfig cfg{};
    cfg.cand_type = "v72";
    cfg.cand_ckpt = "__synthetic__";
    cfg.cand_arch = "5m";
    cfg.opp_type = "v72";
    cfg.opp_ckpt = "__synthetic__";
    cfg.opp_arch = "5m_clean";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.games = 4;
    cfg.batch_games = 4;
    cfg.dual_agari_report = true;
    cfg.seed = 72931ULL;

    const auto s = hydra3::v72::run_v72_paired_eval(cfg);
    EXPECT_EQ(s.games_completed, 4);
    EXPECT_EQ(s.quads_completed, 1);
    EXPECT_TRUE(s.dual_agari_reported);
    EXPECT_TRUE(std::isfinite(s.agari_cert_0ply_aivat_pl120));
    EXPECT_TRUE(std::isfinite(s.agari_cert_0ply_delta_pl120));
    EXPECT_GE(s.agari_cert_0ply_cb_share, 0.0);
    EXPECT_LE(s.agari_cert_0ply_cb_share, 1.0);
    EXPECT_NEAR(s.rank_rates[0] + s.rank_rates[1] + s.rank_rates[2] + s.rank_rates[3], 1.0, 1.0e-6);
}
