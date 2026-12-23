#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_eval.hpp"
#include "hydra3/v72/v72_eval_stats.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"
#include "hydra3/v72/v72_ponder.hpp"
#include "mahcu/token_wire.hpp"
#include "mahcu/token_wire_v72.hpp"

namespace hydra3::v72::eval_detail {
void launch_v72_eval_apply_agari_cert_0ply(
    const std::uint16_t* tok72_compact,
    const std::int8_t* desc_compact,
    const std::uint32_t* offsets,
    const std::uint8_t* lc,
    float* logits_io,
    int active_n,
    cudaStream_t stream
);
}  // namespace hydra3::v72::eval_detail

namespace {

TEST(V72Eval, SymmetricCrnV72VsV71AndV72VsV72Smoke) {
    // 1. v7.2-Fast vs v7.1 synthetic 4-seat CRN paired games
    hydra3::v72::V72EvalConfig c1{};
    c1.cand_ckpt = "__synthetic__";
    c1.opp_ckpt = "__synthetic__";
    c1.cand_arch = "fast12m";
    c1.opp_type = "v71";
    c1.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    c1.games = 8;
    c1.batch_games = 8;
    c1.seed = 72501ULL;
    const auto s1 = hydra3::v72::run_v72_paired_eval(c1);
    EXPECT_EQ(s1.games_completed, 8);
    EXPECT_EQ(s1.quads_completed, 2);
    EXPECT_GE(s1.mean_rank, 1.0);
    EXPECT_LE(s1.mean_rank, 4.0);
    // Critique B3 bonus fix: final_score must be in real Mahjong points (~25,000), NOT raw /100 (~250)!
    EXPECT_GT(s1.mean_score, 10000.0);
    EXPECT_LT(s1.mean_score, 40000.0);
    EXPECT_NEAR(
        s1.rank_rates[0] + s1.rank_rates[1] + s1.rank_rates[2] + s1.rank_rates[3],
        1.0,
        1.0e-6
    );
    EXPECT_GT(s1.games_per_sec, 0.0);

    // 2. Self-match symmetry check: identical v7.2-Fast vs v7.2-Fast on same seeds
    hydra3::v72::V72EvalConfig c2 = c1;
    c2.opp_type = "v72";
    c2.opp_arch = "fast12m";
    c2.seed = 72502ULL;
    const auto s2 = hydra3::v72::run_v72_paired_eval(c2);
    EXPECT_EQ(s2.games_completed, 8);
    EXPECT_GT(s2.mean_score, 10000.0);
    EXPECT_LT(s2.mean_score, 40000.0);
    EXPECT_NEAR(
        s2.rank_rates[0] + s2.rank_rates[1] + s2.rank_rates[2] + s2.rank_rates[3],
        1.0,
        1.0e-6
    );
}

TEST(V72Eval, CritiqueC5StrictCheckpointChecksAndLiveMjaiServeV72) {
    // 1. eval-v72 MUST fail fast on missing search checkpoints instead of silently using random weights!
    {
        hydra3::v72::V72EvalConfig bad{};
        bad.cand_ckpt = "__synthetic__";
        bad.opp_ckpt = "__synthetic__";
        bad.cand_arch = "fast12m";
        bad.opp_type = "v72";
        bad.opp_arch = "fast12m";
        bad.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        bad.games = 4;
        bad.batch_games = 4;
        bad.search_rung = 1;
        EXPECT_THROW((void)hydra3::v72::run_v72_paired_eval(bad), std::invalid_argument);
        bad.cand_privq_ckpt = "__synthetic__";
        bad.search_rung = 2;
        EXPECT_THROW((void)hydra3::v72::run_v72_paired_eval(bad), std::invalid_argument);
        bad.cand_bnet_ckpt = "__synthetic__";
        bad.search_rung = 4;
        EXPECT_THROW((void)hydra3::v72::run_v72_paired_eval(bad), std::invalid_argument);
    }

#ifdef HYDRA3_HAS_BC_RUST
    const std::string gpu_name =
        hydra3::v72::v72_gpu_target_name(hydra3::v72::v72_require_gpu_target());
    // 2. mjai-serve-v72 MUST fail fast on missing --gpu and missing search checkpoints!
    {
        std::istringstream empty_in("{\"op\":\"quit\"}\n");
        std::ostringstream out;
        EXPECT_THROW(
            (void)hydra3::v72::run_mjai_serve_v72_io(
                {"mjai-serve-v72",
                 "--cand",
                 "__synthetic__",
                 "--arch",
                 "fast12m",
                 "--assets",
                 HYDRA3_TEST_ASSETS_DIR},
                empty_in,
                out
            ),
            std::invalid_argument
        );
        EXPECT_THROW(
            (void)hydra3::v72::run_mjai_serve_v72_io(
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
                 "1"},
                empty_in,
                out
            ),
            std::invalid_argument
        );
        EXPECT_THROW(
            (void)hydra3::v72::run_mjai_serve_v72_io(
                {"mjai-serve-v72",
                 "--gpu",
                 gpu_name,
                 "--cand",
                 "__synthetic__",
                 "--arch",
                 "fast12m",
                 "--assets",
                 HYDRA3_TEST_ASSETS_DIR,
                 "--privq",
                 "__synthetic__",
                 "--search-rung",
                 "2"},
                empty_in,
                out
            ),
            std::invalid_argument
        );
        EXPECT_THROW(
            (void)hydra3::v72::run_mjai_serve_v72_io(
                {"mjai-serve-v72",
                 "--gpu",
                 gpu_name,
                 "--cand",
                 "__synthetic__",
                 "--arch",
                 "fast12m",
                 "--assets",
                 HYDRA3_TEST_ASSETS_DIR,
                 "--privq",
                 "__synthetic__",
                 "--bnet",
                 "__synthetic__",
                 "--search-rung",
                 "4"},
                empty_in,
                out
            ),
            std::invalid_argument
        );
    }

    // 3. End-to-end live mjai-serve-v72 session (Critique C5 P0 fix):
    //    (a) start_kyoku -> tsumo -> react_batch (discard decision)
    //    (b) opponent discards + mid-round Pon meld + hero tsumo -> react_batch (chronological meld + Rung-0!)
    //    (c) tenpai closed hand -> reach -> Step-2 fused-Riichi forced discard (lc == 1 short-circuit!)
    {
        const std::string script =
            "{\"op\":\"start_game\",\"index\":0,\"player_id\":0}\n"
            "{\"op\":\"react_batch\",\"states\":[{\"index\":0,\"player_id\":0,\"events\":["
            "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"dora_marker\":\"5p\",\"kyoku\":1,"
            "\"honba\":0,\"kyotaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],"
            "\"tehais\":[[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"2p\",\"3p\",\"4p\",\"6s\","
            "\"7s\",\"8s\",\"9s\"],"
            "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"],"
            "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"],"
            "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"]]},"
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9s\"}"
            "]}]}\n"
            "{\"op\":\"react_batch\",\"states\":[{\"index\":0,\"player_id\":0,\"events\":["
            "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9s\",\"tsumogiri\":true},"
            "{\"type\":\"tsumo\",\"actor\":1,\"pai\":\"?\"},"
            "{\"type\":\"dahai\",\"actor\":1,\"pai\":\"E\",\"tsumogiri\":false},"
            "{\"type\":\"pon\",\"actor\":2,\"target\":1,\"pai\":\"E\",\"consumed\":[\"E\",\"E\"]},"
            "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"9p\",\"tsumogiri\":false},"
            "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"?\"},"
            "{\"type\":\"dahai\",\"actor\":3,\"pai\":\"S\",\"tsumogiri\":true},"
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"E\"}"
            "]}]}\n"
            "{\"op\":\"react_batch\",\"states\":[{\"index\":0,\"player_id\":0,\"events\":["
            "{\"type\":\"reach\",\"actor\":0}"
            "]}]}\n"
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
        // Count reaction lines (3 react_batch calls => 3 "reactions" lines)
        std::size_t pos = 0U;
        int react_cnt = 0;
        while ((pos = resp.find("\"reactions\"", pos)) != std::string::npos) {
            ++react_cnt;
            pos += 11U;
        }
        EXPECT_EQ(react_cnt, 3) << resp;
    }

    // 4. Frontier Arena Plackett-Luce Eval Metrics + Bank-Aware RiichiDev Clock (`request_id`, `time`, `action_ack`)
    {
        hydra3::v72::V72EvalConfig ecfg{};
        ecfg.cand_ckpt = "__synthetic__";
        ecfg.opp_ckpt = "__synthetic__";
        ecfg.cand_arch = "fast12m";
        ecfg.opp_type = "v72";
        ecfg.opp_arch = "fast12m";
        ecfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        ecfg.games = 4;
        ecfg.batch_games = 4;
        ecfg.seed = 72590ULL;
        const auto es = hydra3::v72::run_v72_paired_eval(ecfg);
        const double exp_pln =
            1.0 * es.rank_rates[0] + 0.6 * es.rank_rates[1] - 1.2 * es.rank_rates[3];
        const double exp_plr = (3.0 / 4.0) * es.rank_rates[0] + (5.0 / 12.0) * es.rank_rates[1] -
            (1.0 / 12.0) * es.rank_rates[2] - (13.0 / 12.0) * es.rank_rates[3];
        EXPECT_NEAR(es.arena_pl_norm, exp_pln, 1.0e-9);
        EXPECT_NEAR(es.arena_pl_raw, exp_plr, 1.0e-9);
    }
    {
        const std::string script =
            "{\"op\":\"set_player_ids\",\"player_ids\":[0]}\n"
            "{\"op\":\"react_batch\",\"request_id\":\"batch-7\",\"states\":[{\"index\":0,\"player_"
            "id\":0,"
            "\"request_id\":\"req-42\",\"time\":{\"grace_ms\":3000,\"bank_ms\":15000,\"deadline_"
            "ms\":18000},"
            "\"events\":["
            "{\"type\":\"start_game\",\"id\":0},"
            "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"dora_marker\":\"5p\",\"kyoku\":1,"
            "\"honba\":0,\"kyotaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],"
            "\"tehais\":["
            "[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"1p\",\"2p\",\"3p\","
            "\"E\"],"
            "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"],"
            "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"],"
            "[\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\",\"?\"]]},"
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"E\"}]}]}\n"
            "{\"op\":\"action_ack\",\"elapsed_ms\":120,\"bank_consumed_ms\":0,\"bank_ms\":15000}\n"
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
             "--utility-mode",
             "arena",
             "--bank-aware",
             "--search-rung",
             "0"},
            in,
            out
        );
        EXPECT_EQ(rc, 0) << out.str();
        const std::string resp = out.str();
        EXPECT_EQ(resp.find("\"error\""), std::string::npos) << resp;
        EXPECT_NE(resp.find("\"request_ids\":[\"req-42\"]"), std::string::npos) << resp;
        EXPECT_NE(resp.find("\"request_id\":\"batch-7\""), std::string::npos) << resp;
        EXPECT_NE(resp.find("\"reserve_ms\":"), std::string::npos) << resp;
    }
#endif
}

TEST(V72Eval, BakedInGpuAivatZeroBiasBidirectionalAndStableDan) {
    // Self-match identical synthetic v7.2-Fast with baked-in GPU AIVAT + bidirectional 1v3/3v1.
    // 1. Small-N guard: 128g bidir (16 quads/dir < 64) MUST fall back cleanly to raw paired stats
    //    (preventing 20-channel 2-fold ridge overfit on 8 quads/fold!).
    hydra3::v72::V72EvalConfig cfg{};
    cfg.cand_type = "v72";
    cfg.cand_ckpt = "__synthetic__";
    cfg.cand_arch = "fast12m";
    cfg.opp_type = "v72";
    cfg.opp_ckpt = "__synthetic__";
    cfg.opp_arch = "fast12m";
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.games = 128;  // 64 games 1v3 (16 quads) + 64 games 3v1 (16 quads) -> below nq=64 threshold
    cfg.batch_games = 64;
    cfg.use_aivat = true;
    cfg.bidirectional = true;
    cfg.seed = 72701ULL;

    const auto s = hydra3::v72::run_v72_paired_eval(cfg);
    EXPECT_EQ(s.games_completed, 128);
    EXPECT_EQ(s.quads_completed, 32);
    EXPECT_TRUE(s.bidirectional);
    EXPECT_FALSE(s.aivat_applied);
    EXPECT_GE(s.aivat_active_channels, 8);
    EXPECT_LT(s.aivat_max_abs_z, 5.0);
    // Exact simplex preservation!
    EXPECT_NEAR(
        s.rank_rates[0] + s.rank_rates[1] + s.rank_rates[2] + s.rank_rates[3],
        1.0,
        1.0e-12
    );
    EXPECT_NEAR(
        s.dir_1v3.rank_rates[0] + s.dir_1v3.rank_rates[1] + s.dir_1v3.rank_rates[2] +
            s.dir_1v3.rank_rates[3],
        1.0,
        1.0e-12
    );
    EXPECT_TRUE(std::isfinite(s.dir_1v3.stable_dan_houou_se));
    EXPECT_TRUE(std::isfinite(s.dir_1v3.stable_dan_tokujou_se));
    EXPECT_TRUE(std::isfinite(s.dir_1v3.arena_pl_raw_se));
    EXPECT_TRUE(std::isfinite(s.pt_7d_se));
    EXPECT_TRUE(std::isfinite(s.pt_9d_se));

    // 2. Full AIVAT activation at nq = 64 quads/dir: verifies exact simplex preservation,
    //    bidirectional symmetry identity, and finite variance-reduced SEs.
    std::vector<hydra3::v72::QuadEvalRecord> mir(64U);
    for (std::size_t i = 0U; i < 64U; ++i) {
        mir[i].p[0] = (i % 2U == 0U) ? 0.5 : 0.0;
        mir[i].p[1] = 0.25;
        mir[i].p[2] = 0.25;
        mir[i].p[3] = (i % 2U == 0U) ? 0.0 : 0.5;
        mir[i].mean_score = 26000.0;
        mir[i].cv[0] = (i % 2U == 0U) ? 1.0 : -1.0;
    }
    const auto sym = hydra3::v72::combine_bidirectional_quads(mir, mir, 8.5, true);
    EXPECT_TRUE(sym.aivat_applied);
    EXPECT_NEAR(
        sym.rank_rates[0] + sym.rank_rates[1] + sym.rank_rates[2] + sym.rank_rates[3],
        1.0,
        1.0e-12
    );
    EXPECT_NEAR(sym.pt_7d, 0.0, 1.0e-12);
    EXPECT_NEAR(sym.pt_9d_rel, 0.0, 1.0e-12);
    EXPECT_NEAR(sym.mean_rank, 2.5, 1.0e-12);
    EXPECT_NEAR(sym.stable_dan_houou, 7.0, 1.0e-9);
    EXPECT_NEAR(sym.stable_dan_tokujou, 5.0, 1.0e-9);
}

TEST(V72Eval, Rung4PolicyPortfolioEvalZeroCrashSmoke) {
    // Regression test for Wave 2-1 search_primitives.cu compute_chi_claims_word +
    // v72_search.cu event_stride=72 fix.
    hydra3::v72::V72EvalConfig cfg{};
    cfg.cand_type = "v72";
    cfg.cand_ckpt = "__synthetic__";
    cfg.cand_arch = "fast12m";
    cfg.opp_type = "v72";
    cfg.opp_ckpt = "__synthetic__";
    cfg.opp_arch = "fast12m";
    cfg.cand_privq_ckpt = "__synthetic__";
    cfg.cand_bnet_ckpt = "__synthetic__";
    cfg.cand_fast_ckpt = "__synthetic__";
    cfg.search_rung = 4;
    cfg.search_worlds = 8;
    cfg.search_depth = 2;
    cfg.search_policy_portfolio = true;
    cfg.assets_dir = HYDRA3_TEST_ASSETS_DIR;
    cfg.games = 4;
    cfg.batch_games = 4;
    cfg.seed = 72709ULL;

    const auto s = hydra3::v72::run_v72_paired_eval(cfg);
    EXPECT_EQ(s.games_completed, 4);
    EXPECT_GE(s.mean_rank, 1.0);
    EXPECT_LE(s.mean_rank, 4.0);
}

TEST(V72Eval, Tier1EvalVrStatsSeedSaltHotellingAndAsympCs) {
    // 1. Independent 1v3 vs 3v1_opp quad seed salt (VR-1A fix)
    for (int q = 1; q <= 64; ++q) {
        const std::uint64_t s_1v3 = hydra3::v72::eval_quad_seed(81000ULL, q, false, true);
        const std::uint64_t s_3v1 = hydra3::v72::eval_quad_seed(81000ULL, q, true, true);
        const std::uint64_t s_leg_1 = hydra3::v72::eval_quad_seed(81000ULL, q, false, false);
        const std::uint64_t s_leg_3 = hydra3::v72::eval_quad_seed(81000ULL, q, true, false);
        EXPECT_NE(s_1v3, s_3v1);
        EXPECT_EQ(s_1v3, s_leg_1);
        EXPECT_EQ(s_leg_1, s_leg_3);
    }

    // 2. Exact Student-t 95% critical values & Anytime-Valid AsympCS enclosure
    EXPECT_NEAR(hydra3::v72::student_t_crit95(1.0), 12.706204736, 1.0e-6);
    EXPECT_NEAR(hydra3::v72::student_t_crit95(2.0), 4.302652730, 1.0e-6);
    EXPECT_NEAR(hydra3::v72::student_t_crit95(10.0), 2.228138852, 1.0e-6);
    EXPECT_NEAR(hydra3::v72::student_t_crit95(63.0), 1.998340542, 1.0e-6);
    EXPECT_NEAR(hydra3::v72::student_t_crit95(255.0), 1.969310570, 1.0e-6);
    EXPECT_NEAR(hydra3::v72::student_t_crit95(1.0e7), 1.959963985, 1.0e-6);
    for (const double q : {2.0, 4.0, 16.0, 64.0, 256.0, 1024.0}) {
        EXPECT_GE(
            hydra3::v72::asymp_cs95_multiplier(q),
            hydra3::v72::student_t_crit95(q - 1.0) - 1.0e-12
        );
    }

    // 3. K=8 ridge VR + Hotelling T^2 pass on zero-mean signal + AsympCS encloses Student-t CI
    std::mt19937_64 rng(20261215ULL);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::vector<hydra3::v72::QuadEvalRecord> clean_1v3(256U);
    std::vector<hydra3::v72::QuadEvalRecord> clean_3v1(256U);
    auto fill_synthetic = [&](std::vector<hydra3::v72::QuadEvalRecord>& dst, double edge) {
        for (auto& rec : dst) {
            const double z0 = n01(rng);
            const double z1 = n01(rng);
            const double eps = 0.25 * n01(rng);
            const double shift = std::clamp(0.18 * z0 - 0.12 * z1 + 0.08 * eps + edge, -0.22, 0.22);
            rec.p[0] = 0.25 + shift;
            rec.p[1] = 0.25;
            rec.p[2] = 0.25;
            rec.p[3] = 0.25 - shift;
            rec.mean_score = 25000.0 + 12000.0 * shift;
            rec.cv[0] = z0;
            rec.cv[1] = z1;
            for (int c = 2; c < mahcu::kAivatChannels; ++c) {
                rec.cv[c] = n01(rng);
            }
        }
    };
    fill_synthetic(clean_1v3, 0.04);
    fill_synthetic(clean_3v1, -0.04);

    hydra3::v72::EvalMetricsBlock s1{}, s3{};
    const auto net = hydra3::v72::combine_bidirectional_quads(
        clean_1v3,
        clean_3v1,
        8.5,
        true,
        &s1,
        &s3,
        nullptr,
        nullptr,
        true
    );
    EXPECT_TRUE(net.aivat_applied);
    EXPECT_EQ(net.aivat_k_folds, 8);
    EXPECT_GT(net.aivat_vr_factor, 2.5);
    EXPECT_GT(net.aivat_hotelling_p, 1.0e-4);
    EXPECT_LT(std::abs(net.aivat_hausman_z), 4.0);
    EXPECT_LE(net.arena_pl120_cs95_lo, 120.0 * net.arena_pl_raw_ci95_lo + 1.0e-9);
    EXPECT_GE(net.arena_pl120_cs95_hi, 120.0 * net.arena_pl_raw_ci95_hi - 1.0e-9);
    // Exact independent bidirectional SE identity: 0.5 * sqrt(se_1^2 + se_3^2)
    const double exp_indep_se = 0.5 *
        std::sqrt(s1.arena_pl_raw_se * s1.arena_pl_raw_se +
                  s3.arena_pl_raw_se * s3.arena_pl_raw_se);
    EXPECT_NEAR(net.arena_pl_raw_se, exp_indep_se, 1.0e-12);

    // 4. Hotelling T^2 bias circuit breaker MUST trip on injected bias and fall back to raw!
    auto biased = clean_1v3;
    for (auto& rec : biased) {
        rec.cv[5] += 0.65;  // ~10.4 sigma mean shift on channel 5
    }
    const auto b_res = hydra3::v72::summarize_eval_quads(biased, 8.5, true);
    EXPECT_FALSE(b_res.aivat_applied);
    EXPECT_EQ(b_res.aivat_k_folds, 0);
    EXPECT_LT(b_res.aivat_hotelling_p, 1.0e-4);
    EXPECT_NEAR(b_res.arena_pl_raw, b_res.raw_arena_pl_raw, 1.0e-12);
    EXPECT_NEAR(b_res.arena_pl_raw_se, b_res.raw_arena_pl_raw_se, 1.0e-12);
}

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

}  // namespace
