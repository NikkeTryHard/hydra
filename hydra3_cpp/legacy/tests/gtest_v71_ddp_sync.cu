#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "gtest_v71_ddp_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace {

using namespace hydra3;
using namespace hydra3::v71;
using namespace hydra3::v71::test_ddp;

TEST(V71Ddp, ActiveRowCriticCompactionBitExactParity) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test(false);
    cfg.enable_belief_heads = false;

    StreamGuard s_ref;
    StreamGuard s_cmp;
    constexpr int kB = 8;
    constexpr int kCandCap = 64;
    constexpr int kTotalCands = 48;
    constexpr int kCritCap = 4;

    const auto bt = static_cast<std::size_t>(kB) * static_cast<std::size_t>(kTokenCount);
    const auto tw = static_cast<std::size_t>(cfg.token_width);
    GpuArena tok(bt * tw * sizeof(float));
    GpuArena desc(static_cast<std::size_t>(kCandCap) * static_cast<std::size_t>(kActionWidth));
    GpuArena off(static_cast<std::size_t>(kB) * sizeof(std::uint32_t));
    GpuArena lc(static_cast<std::size_t>(kB));
    GpuArena d_logits(static_cast<std::size_t>(kCandCap) * sizeof(float));
    GpuArena d_val4(static_cast<std::size_t>(kB) * 4U * sizeof(float));
    GpuArena d_crit_idx(static_cast<std::size_t>(kCritCap) * sizeof(std::uint16_t));

    std::mt19937_64 rng(707ULL);
    std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
    std::vector<float> h_tok(bt * tw);
    for (float& x : h_tok) {
        x = dist(rng);
    }
    std::vector<std::int8_t> h_desc(
        static_cast<std::size_t>(kCandCap) * static_cast<std::size_t>(kActionWidth),
        0
    );
    for (int i = 0; i < kTotalCands; ++i) {
        const auto base = static_cast<std::size_t>(i) * static_cast<std::size_t>(kActionWidth);
        h_desc[base + 0U] = static_cast<std::int8_t>(i % 34);
        h_desc[base + 1U] = 1;
        h_desc[base + 2U] = 4;
        h_desc[base + 3U] = static_cast<std::int8_t>(i % 34);
        h_desc[base + 7U] = static_cast<std::int8_t>(i % 34);
        h_desc[base + 8U] = -1;
        h_desc[base + 9U] = -1;
        h_desc[base + 10U] = -1;
    }
    std::vector<std::uint32_t> h_off(kB);
    std::vector<std::uint8_t> h_lc(kB, 6U);
    for (int b = 0; b < kB; ++b) {
        h_off[static_cast<std::size_t>(b)] = static_cast<std::uint32_t>(b * 6);
    }
    std::vector<float> h_dl(kCandCap, 0.0F);
    for (int i = 0; i < kTotalCands; ++i) {
        h_dl[static_cast<std::size_t>(i)] = dist(rng) * 0.2F;
    }
    // Only rows {1, 4, 7} are active critic rows; rows {0, 2, 3, 5, 6} have exact 0 grad!
    const std::vector<std::uint16_t> h_cidx{1U, 4U, 7U, 0xFFFFU};
    std::vector<float> h_dv(static_cast<std::size_t>(kB) * 4U, 0.0F);
    for (int b : {1, 4, 7}) {
        for (int j = 0; j < 4; ++j) {
            h_dv[static_cast<std::size_t>(b) * 4U + static_cast<std::size_t>(j)] = dist(rng) * 0.3F;
        }
    }
    h2d(tok.at<float>(0U), h_tok, s_ref.s);
    h2d(desc.at<std::int8_t>(0U), h_desc, s_ref.s);
    h2d(off.at<std::uint32_t>(0U), h_off, s_ref.s);
    h2d(lc.at<std::uint8_t>(0U), h_lc, s_ref.s);
    h2d(d_logits.at<float>(0U), h_dl, s_ref.s);
    h2d(d_val4.at<float>(0U), h_dv, s_ref.s);
    h2d(d_crit_idx.at<std::uint16_t>(0U), h_cidx, s_ref.s);

    V71PolicyParams params(cfg, PrecisionMode::Bf16Sr);
    params.init_seeded(2026ULL, s_ref.s);
    params.sync_bf16_from_f32(false, 0ULL, 0U, s_ref.s);

    V71TrainWorkspace ws_ref(cfg, kB, kCandCap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws_cmp(cfg, kB, kCandCap, PrecisionMode::Bf16Sr, /*force_crit_compact=*/true);
    ASSERT_GE(ws_cmp.crit_compact_cap, kCritCap);
    V71OptimState opt_ref(params);
    V71OptimState opt_cmp(params);
    V71PolicyTrainer tr_ref(32U << 20U, false);
    V71PolicyTrainer tr_cmp(32U << 20U, false);

    for (const bool detach : {true, false}) {
        V71ForwardInputs in_ref{};
        in_ref.tokens_f32 = tok.at<float>(0U);
        in_ref.desc_i8 = desc.at<std::int8_t>(0U);
        in_ref.offsets = off.at<std::uint32_t>(0U);
        in_ref.legal_count = lc.at<std::uint8_t>(0U);
        in_ref.batch = kB;
        in_ref.total_cands = kTotalCands;
        in_ref.cand_cap = kCandCap;
        in_ref.run_value_hl = false;

        V71ForwardInputs in_cmp = in_ref;
        in_cmp.crit_active_idx = d_crit_idx.at<std::uint16_t>(0U);
        in_cmp.crit_active_count = 3;
        in_cmp.crit_batch_cap = kCritCap;

        V71BackwardGrads bg{};
        bg.d_logits = d_logits.at<float>(0U);
        bg.d_value_4c = d_val4.at<float>(0U);
        bg.detach_critic_enc = detach;
        bg.zero_grad_first = true;

        tr_ref.forward(params, ws_ref, in_ref, s_ref.s);
        tr_ref.backward(params, ws_ref, opt_ref, in_ref, bg, s_ref.s);
        cuda_check(
            cudaMemsetAsync(
                ws_cmp.value_4c,
                0,
                static_cast<std::size_t>(kB) * 4U * sizeof(float),
                s_cmp.s
            ),
            "zero ws_cmp.value_4c"
        );
        tr_cmp.forward(params, ws_cmp, in_cmp, s_cmp.s);
        tr_cmp.backward(params, ws_cmp, opt_cmp, in_cmp, bg, s_cmp.s);
        cuda_check(cudaStreamSynchronize(s_ref.s), "cc ref sync");
        cuda_check(cudaStreamSynchronize(s_cmp.s), "cc cmp sync");

        const auto v_ref = d2h(ws_ref.value_4c, static_cast<std::size_t>(kB) * 4U, s_ref.s);
        const auto v_cmp = d2h(ws_cmp.value_4c, static_cast<std::size_t>(kB) * 4U, s_cmp.s);
        for (int b : {1, 4, 7}) {
            for (int j = 0; j < 4; ++j) {
                const std::size_t idx =
                    static_cast<std::size_t>(b) * 4U + static_cast<std::size_t>(j);
                EXPECT_NEAR(v_ref[idx], v_cmp[idx], 1.0e-4F) << "detach=" << detach << " b=" << b;
            }
        }
        const auto g_ref = d2h(opt_ref.grad_base(), params.total_numel(), s_ref.s);
        const auto g_cmp = d2h(opt_cmp.grad_base(), params.total_numel(), s_cmp.s);
        float max_g = 0.0F;
        for (std::size_t i = 0U; i < g_ref.size(); ++i) {
            max_g = std::max(max_g, std::fabs(g_ref[i] - g_cmp[i]));
        }
        EXPECT_LT(max_g, 5.0e-4F) << "detach=" << detach;
    }
}

TEST(V71Ddp, EncoderStripTilingParityAndSplitStage) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test(false);
    cfg.enable_belief_heads = false;

    StreamGuard s_ref;
    StreamGuard s_strip;
    StreamGuard s_split;
    const SyntheticMicrobatch mb(cfg, 808ULL, s_ref.s);

    V71PolicyParams params(cfg, PrecisionMode::Bf16Sr);
    params.init_seeded(3033ULL, s_ref.s);
    params.sync_bf16_from_f32(false, 0ULL, 0U, s_ref.s);

    V71TrainWorkspace ws_ref(cfg, mb.batch, mb.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws_strip(cfg, mb.batch, mb.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws_split(cfg, mb.batch, mb.cand_cap, PrecisionMode::Bf16Sr);
    V71OptimState opt_ref(params);
    V71OptimState opt_strip(params);
    V71OptimState opt_split(params);
    V71PolicyTrainer tr_ref(32U << 20U, false);
    V71PolicyTrainer tr_strip(32U << 20U, false);
    V71PolicyTrainer tr_split(32U << 20U, false);

    struct StripEnvGuard {
        std::string prev;
        bool had_prev = false;

        StripEnvGuard() {
            if (const char* p = std::getenv("HYDRA3_H100_ENC_STRIP"); p != nullptr) {
                prev = p;
                had_prev = true;
            }
        }

        ~StripEnvGuard() {
            if (had_prev) {
                (void)setenv("HYDRA3_H100_ENC_STRIP", prev.c_str(), 1);
            } else {
                (void)unsetenv("HYDRA3_H100_ENC_STRIP");
            }
        }
    } env_guard;

    // Reference: unstriped (B = 4)
    (void)setenv("HYDRA3_H100_ENC_STRIP", "0", 1);
    tr_ref.forward(params, ws_ref, mb.fwd_in(), s_ref.s);
    EXPECT_EQ(ws_ref.h100_enc_strip_active, 0);
    tr_ref.backward(params, ws_ref, opt_ref, mb.fwd_in(), mb.bwd_grads(true), s_ref.s);

    // Strip-tiled unified (B = 4 -> 2 strips of B_strip = 2)
    (void)setenv("HYDRA3_H100_ENC_STRIP", "2", 1);
    tr_strip.forward(params, ws_strip, mb.fwd_in(), s_strip.s);
    tr_strip.backward(params, ws_strip, opt_strip, mb.fwd_in(), mb.bwd_grads(true), s_strip.s);

    // Strip-tiled stage-outer / strip-inner split backward (DDP 5-bucket path)
    const V71DdpStagePlan plan = make_v71_ddp_stage_plan(params);
    tr_split.forward(params, ws_split, mb.fwd_in(), s_split.s);
    const bool has_enc = tr_split.backward_heads(
        params,
        ws_split,
        opt_split,
        mb.fwd_in(),
        mb.bwd_grads(true),
        s_split.s
    );
    EXPECT_TRUE(has_enc);
    for (int st = 1; st < plan.num_stages; ++st) {
        tr_split.backward_encoder_range(
            params,
            ws_split,
            opt_split,
            mb.fwd_in(),
            plan.enc_ranges[static_cast<std::size_t>(st - 1)],
            s_split.s
        );
    }

    cuda_check(cudaStreamSynchronize(s_ref.s), "strip ref sync");
    cuda_check(cudaStreamSynchronize(s_strip.s), "strip uni sync");
    cuda_check(cudaStreamSynchronize(s_split.s), "strip split sync");

    const auto l_ref = d2h(ws_ref.logits, static_cast<std::size_t>(mb.total_cands), s_ref.s);
    const auto l_str = d2h(ws_strip.logits, static_cast<std::size_t>(mb.total_cands), s_strip.s);
    for (std::size_t i = 0U; i < l_ref.size(); ++i) {
        EXPECT_NEAR(l_ref[i], l_str[i], 2.0e-3F) << "logit i=" << i;
    }

    const auto g_ref = d2h(opt_ref.grad_base(), params.total_numel(), s_ref.s);
    const auto g_str = d2h(opt_strip.grad_base(), params.total_numel(), s_strip.s);
    const auto g_spl = d2h(opt_split.grad_base(), params.total_numel(), s_split.s);
    float max_rs = 0.0F;
    float max_sp = 0.0F;
    for (std::size_t i = 0U; i < g_ref.size(); ++i) {
        max_rs = std::max(max_rs, std::fabs(g_ref[i] - g_str[i]));
        max_sp = std::max(max_sp, std::fabs(g_ref[i] - g_spl[i]));
    }
    EXPECT_LT(max_rs, 2.0e-3F);
    EXPECT_LT(max_sp, 2.0e-3F);
}

TEST(V71DdpOpt, Depth8TailWeighted7BucketPlanPartition) {
    V71ModelConfig cfg = V71ModelConfig::v71_default_24m();
    V71PolicyParams params(cfg, PrecisionMode::Bf16Sr);
    const V71DdpStagePlan plan = make_v71_ddp_stage_plan(params);
    ASSERT_EQ(plan.num_stages, 8);
    // Stage 5: Block 0 FFN-only (7.34 MB, overlapped behind Block 0 Attn bwd).
    EXPECT_EQ(plan.enc_ranges[4].block_hi, 0);
    EXPECT_EQ(plan.enc_ranges[4].block_lo, 0);
    EXPECT_TRUE(plan.enc_ranges[4].run_ffn);
    EXPECT_FALSE(plan.enc_ranges[4].run_attn);
    EXPECT_FALSE(plan.enc_ranges[4].run_stem);
    // Stage 6: Block 0 Attn-only (5.24 MB).
    EXPECT_EQ(plan.enc_ranges[5].block_hi, 0);
    EXPECT_EQ(plan.enc_ranges[5].block_lo, 0);
    EXPECT_FALSE(plan.enc_ranges[5].run_ffn);
    EXPECT_TRUE(plan.enc_ranges[5].run_attn);
    EXPECT_FALSE(plan.enc_ranges[5].run_stem);
    // Stage 7 must be stem-only (block_hi=0, block_lo=1 so 0 block iterations run).
    EXPECT_EQ(plan.enc_ranges[6].block_hi, 0);
    EXPECT_EQ(plan.enc_ranges[6].block_lo, 1);
    EXPECT_FALSE(plan.enc_ranges[6].run_final_norm);
    EXPECT_TRUE(plan.enc_ranges[6].run_stem);
    ASSERT_EQ(plan.bucket_spans[7], 2);
    const std::size_t tail_bytes = (plan.buckets[7][0].numel + plan.buckets[7][1].numel) * 4U;
    EXPECT_LT(tail_bytes, std::size_t{300U} * 1024U);

    std::vector<std::pair<std::size_t, std::size_t>> intervals;
    for (int k = 0; k < plan.num_stages; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        ASSERT_GE(plan.bucket_spans[ku], 1);
        ASSERT_LE(plan.bucket_spans[ku], 2);
        for (int j = 0; j < plan.bucket_spans[ku]; ++j) {
            const auto& sp = plan.buckets[ku][static_cast<std::size_t>(j)];
            if (sp.numel > 0U) {
                intervals.emplace_back(sp.off_elems, sp.off_elems + sp.numel);
            }
        }
    }
    std::sort(intervals.begin(), intervals.end());
    ASSERT_FALSE(intervals.empty());
    EXPECT_EQ(intervals.front().first, 0U);
    for (std::size_t i = 1U; i < intervals.size(); ++i) {
        EXPECT_EQ(intervals[i - 1U].second, intervals[i].first);
    }
    EXPECT_EQ(intervals.back().second, params.total_numel());
}

#ifdef HYDRA3_HAS_BC_RUST
TEST(V71DdpOpt, BcEvalH100MultiGpuTwoRankBitExactParity) {
    struct TempDirGuard {
        std::filesystem::path dir;

        ~TempDirGuard() noexcept {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    };

    const TempDirGuard td{
        std::filesystem::temp_directory_path() /
        ("hydra3_v71_multi_bc_val_parity_" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))
    };
    std::error_code ec;
    std::filesystem::remove_all(td.dir, ec);
    std::filesystem::create_directories(td.dir / "tenhou-houou-2024");
    for (int g = 0; g < 17; ++g) {
        const std::string mjai =
            "{\"type\":\"start_game\"}\n"
            "{\"type\":\"start_kyoku\",\"bakaze\":\"E\",\"kyoku\":1,\"honba\":" +
            std::to_string(g % 4) +
            ",\"kyotaku\":0,\"oya\":0,\"scores\":[25000,25000,25000,25000],\"dora_marker\":\"1m\","
            "\"tehais\":["
            "[\"1m\",\"2m\",\"3m\",\"4m\",\"5m\",\"6m\",\"7m\",\"8m\",\"9m\",\"2p\",\"3p\",\"4p\","
            "\"5m\"],"
            "[\"1p\",\"2p\",\"3p\",\"4p\",\"5p\",\"6p\",\"7p\",\"8p\",\"9p\",\"1s\",\"2s\",\"3s\","
            "\"E\"],"
            "[\"9s\",\"9s\",\"1s\",\"2s\",\"3s\",\"4s\",\"5s\",\"6s\",\"7s\",\"8s\",\"E\",\"S\","
            "\"W\"],"
            "[\"1m\",\"2m\",\"3m\",\"4p\",\"5p\",\"6p\",\"7s\",\"8s\",\"9s\",\"N\",\"P\",\"F\","
            "\"C\"]"
            "]}\n"
            "{\"type\":\"tsumo\",\"actor\":0,\"pai\":\"9s\"}\n"
            "{\"type\":\"reach\",\"actor\":0}\n"
            "{\"type\":\"dahai\",\"actor\":0,\"pai\":\"9s\",\"tsumogiri\":true}\n"
            "{\"type\":\"reach_accepted\",\"actor\":0}\n"
            "{\"type\":\"pon\",\"actor\":2,\"target\":0,\"pai\":\"9s\",\"consumed\":[\"9s\",\"9s\"]"
            "}\n"
            "{\"type\":\"dahai\",\"actor\":2,\"pai\":\"W\",\"tsumogiri\":false}\n"
            "{\"type\":\"tsumo\",\"actor\":3,\"pai\":\"5m\"}\n"
            "{\"type\":\"dahai\",\"actor\":3,\"pai\":\"5m\",\"tsumogiri\":true}\n"
            "{\"type\":\"hora\",\"actor\":0,\"target\":3,\"pai\":\"5m\",\"deltas\":[3000,0,0,-2000]"
            "}\n"
            "{\"type\":\"end_kyoku\"}\n"
            "{\"type\":\"end_game\"}\n";
        std::ofstream f(
            td.dir / "tenhou-houou-2024" / ("game_" + std::to_string(g) + ".mjai.json"),
            std::ios::binary
        );
        f.write(mjai.data(), static_cast<std::streamsize>(mjai.size()));
    }

    H3BcManifestSummary msum{};
    const std::string dir_s = td.dir.string();
    std::unique_ptr<H3BcManifest, decltype(&h3_bc_manifest_free)> man(
        h3_bc_index_corpus(dir_s.c_str(), 42ULL, 16U, nullptr, &msum),
        h3_bc_manifest_free
    );
    ASSERT_NE(man.get(), nullptr) << h3_bc_last_error();
    ASSERT_EQ(msum.val_count, 16U);

    V71ModelConfig cfg{};
    cfg.width = 128;
    cfg.depth = 2;
    cfg.heads = 2;
    cfg.ff = 256;
    cfg.enable_belief_heads = true;

    StreamGuard st0;
    StreamGuard st1;
    V71PolicyParams params(cfg, PrecisionMode::Bf16Sr);
    params.init_seeded(777ULL, st0.s);
    cuda_check(cudaStreamSynchronize(st0.s), "mval test init sync");

    V71PolicyRunner run0(16U * 1024U * 1024U, false);
    V71PolicyRunner run1(16U * 1024U * 1024U, false);

    for (const PrecisionMode eval_prec : {PrecisionMode::Fp32, PrecisionMode::Bf16Sr}) {
        V71BcOptions opt{};
        opt.assets_dir = HYDRA3_TEST_ASSETS_DIR;
        opt.eval_precision = eval_prec;
        opt.seed = 1234ULL;
        opt.chunk_decisions = 16U;  // forces 3 chunks across 2 ranks
        opt.val_decisions = 48U;
        opt.num_workers = 1U;

        const std::array<const V71PolicyParams*, 1U> p1{&params};
        const std::array<V71PolicyRunner*, 1U> r1{&run0};
        const std::array<int, 1U> d1{0};
        const std::array<cudaStream_t, 1U> s1{st0.s};
        const V71BcEvalResult ref =
            run_v71_bc_validation_mjai_h100_multi_gpu(man.get(), p1, r1, d1, opt, s1);

        const std::array<const V71PolicyParams*, 2U> p2{&params, &params};
        const std::array<V71PolicyRunner*, 2U> r2{&run0, &run1};
        const std::array<int, 2U> d2{0, 0};
        const std::array<cudaStream_t, 2U> s2{st0.s, st1.s};
        const V71BcEvalResult got =
            run_v71_bc_validation_mjai_h100_multi_gpu(man.get(), p2, r2, d2, opt, s2);

        ASSERT_EQ(ref.decisions, 48U);
        EXPECT_EQ(got.decisions, ref.decisions);
        EXPECT_EQ(got.trainable, ref.trainable);
        EXPECT_EQ(got.discard_n, ref.discard_n);
        EXPECT_EQ(got.call_n, ref.call_n);
        EXPECT_EQ(got.riichi_n, ref.riichi_n);
        EXPECT_EQ(got.g1_dead_heads, ref.g1_dead_heads);

        constexpr double kTol = 1.0e-6;
        EXPECT_NEAR(got.ce_loss, ref.ce_loss, kTol);
        EXPECT_NEAR(got.top1_acc, ref.top1_acc, kTol);
        EXPECT_NEAR(got.top3_acc, ref.top3_acc, kTol);
        EXPECT_NEAR(got.entropy, ref.entropy, kTol);
        EXPECT_NEAR(got.discard_ce, ref.discard_ce, kTol);
        EXPECT_NEAR(got.discard_top1, ref.discard_top1, kTol);
        EXPECT_NEAR(got.call_ce, ref.call_ce, kTol);
        EXPECT_NEAR(got.call_f1, ref.call_f1, kTol);
        EXPECT_NEAR(got.riichi_ce, ref.riichi_ce, kTol);
        EXPECT_NEAR(got.riichi_f1, ref.riichi_f1, kTol);
        EXPECT_NEAR(got.value_loss, ref.value_loss, kTol);
        EXPECT_NEAR(got.value_brier, ref.value_brier, kTol);
        EXPECT_NEAR(got.value_top1, ref.value_top1, kTol);
        for (std::size_t c = 0U; c < 4U; ++c) {
            EXPECT_NEAR(got.value_p_mean[c], ref.value_p_mean[c], kTol);
        }
        EXPECT_NEAR(got.mean_conf, ref.mean_conf, kTol);
        EXPECT_NEAR(got.logit_std, ref.logit_std, kTol);
        EXPECT_NEAR(got.logit_max_abs, ref.logit_max_abs, kTol);
        EXPECT_NEAR(got.overconf, ref.overconf, kTol);
        EXPECT_NEAR(got.b1_loss, ref.b1_loss, kTol);
        EXPECT_NEAR(got.b2a_loss, ref.b2a_loss, kTol);
        EXPECT_NEAR(got.b2b_loss, ref.b2b_loss, kTol);
        EXPECT_NEAR(got.b3_hl_loss, ref.b3_hl_loss, kTol);
        EXPECT_NEAR(got.b3_cls_loss, ref.b3_cls_loss, kTol);
        EXPECT_NEAR(got.b2_tenpai_auroc, ref.b2_tenpai_auroc, kTol);
        EXPECT_NEAR(got.b3_hlgauss_ev, ref.b3_hlgauss_ev, kTol);
        EXPECT_NEAR(got.g1_min_head_std, ref.g1_min_head_std, kTol);
        EXPECT_NEAR(got.g1_min_head_mean, ref.g1_min_head_mean, kTol);
        EXPECT_NEAR(got.g1_max_head_mean, ref.g1_max_head_mean, kTol);
        EXPECT_NEAR(got.ln_gamma_min, ref.ln_gamma_min, kTol);
        EXPECT_NEAR(got.ln_gamma_max, ref.ln_gamma_max, kTol);
        EXPECT_NEAR(got.attnres_q_max_abs, ref.attnres_q_max_abs, kTol);
        EXPECT_NEAR(got.w2d_rms, ref.w2d_rms, kTol);
        EXPECT_NEAR(got.w2d_max_rms, ref.w2d_max_rms, kTol);
        EXPECT_NEAR(got.w2d_enc_l2, ref.w2d_enc_l2, kTol);
        EXPECT_NEAR(got.w2d_scorer_l2, ref.w2d_scorer_l2, kTol);
        EXPECT_NEAR(got.w2d_critic_l2, ref.w2d_critic_l2, kTol);
        EXPECT_NEAR(got.w2d_belief_l2, ref.w2d_belief_l2, kTol);
    }
}
#endif

TEST(V71DdpOpt, DmaRingAllReduceMultiBucketAndBroadcastParity) {
    for (const std::size_t world : {std::size_t{2U}, std::size_t{3U}, std::size_t{4U}}) {
        std::vector<int> devs(world, 0);
        V71DdpCollective coll;
        coll.init_test_dma_same_device(devs);
        ASSERT_TRUE(coll.is_initialized());
        ASSERT_TRUE(coll.uses_dma());
        ASSERT_FALSE(coll.uses_nccl());
        EXPECT_STREQ(coll.backend_name(), "dma_p2p");
        EXPECT_EQ(coll.world_size(), static_cast<int>(world));

        std::vector<StreamGuard> st_guards(world);
        std::vector<cudaStream_t> streams(world);
        for (std::size_t r = 0U; r < world; ++r) {
            streams[r] = st_guards[r].s;
        }

        // 1. Single-buffer AllReduce across edge sizes (< world, prime, unaligned, large).
        for (const std::size_t numel :
             {std::size_t{1U},
              std::size_t{3U},
              std::size_t{7U},
              std::size_t{13U},
              std::size_t{64U},
              std::size_t{1025U},
              std::size_t{65539U}}) {
            std::vector<GpuArena> arenas(world);
            std::vector<float*> ptrs(world, nullptr);
            std::vector<double> expected(numel, 0.0);
            for (std::size_t r = 0U; r < world; ++r) {
                arenas[r].allocate(numel * sizeof(float));
                ptrs[r] = arenas[r].at<float>(0U);
                std::vector<float> host(numel);
                for (std::size_t i = 0U; i < numel; ++i) {
                    const float v = static_cast<float>(r + 1U) * 0.25F +
                        static_cast<float>((i * 13U + r * 7U) % 97U) * 0.03125F - 1.0F;
                    host[i] = v;
                    expected[i] += static_cast<double>(v);
                }
                cuda_check(
                    cudaMemcpyAsync(
                        ptrs[r],
                        host.data(),
                        numel * sizeof(float),
                        cudaMemcpyHostToDevice,
                        streams[r]
                    ),
                    "dma test h2d"
                );
            }
            coll.allreduce_sum_f32(ptrs, numel, streams);
            std::vector<std::vector<float>> outs(world, std::vector<float>(numel));
            for (std::size_t r = 0U; r < world; ++r) {
                cuda_check(
                    cudaMemcpyAsync(
                        outs[r].data(),
                        ptrs[r],
                        numel * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        streams[r]
                    ),
                    "dma test d2h"
                );
                cuda_check(cudaStreamSynchronize(streams[r]), "dma test sync");
            }
            for (std::size_t i = 0U; i < numel; ++i) {
                const float ref0 = outs[0][i];
                EXPECT_NEAR(static_cast<double>(ref0), expected[i], 1.0e-5)
                    << "world=" << world << " numel=" << numel << " i=" << i;
                for (std::size_t r = 1U; r < world; ++r) {
                    EXPECT_EQ(outs[r][i], ref0)
                        << "rank mismatch world=" << world << " r=" << r << " i=" << i;
                }
            }
        }

        // 2. Back-to-back 7-stage multi-bucket AllReduce across 3 pipelined calls (no host sync).
        constexpr std::size_t kTotal = 65539U;
        const std::array<std::vector<V71DdpBucketSpec>, 7U> kStages{{
            {{55000U, kTotal - 55000U}},
            {{45000U, 10000U}},
            {{35000U, 10000U}},
            {{25000U, 10000U}},
            {{15000U, 10000U}},
            {{5000U, 10000U}},
            {{0U, 3001U}, {3001U, 1999U}},
        }};
        std::vector<GpuArena> b_arenas(world);
        std::vector<float*> b_ptrs(world, nullptr);
        std::vector<double> b_exp(kTotal, 0.0);
        for (std::size_t r = 0U; r < world; ++r) {
            b_arenas[r].allocate(kTotal * sizeof(float));
            b_ptrs[r] = b_arenas[r].at<float>(0U);
            std::vector<float> host(kTotal);
            for (std::size_t i = 0U; i < kTotal; ++i) {
                const float v = static_cast<float>(r + 1U) * 0.125F +
                    static_cast<float>((i + r * 3U) % 19U) * 0.0625F;
                host[i] = v;
                b_exp[i] += static_cast<double>(v);
            }
            cuda_check(
                cudaMemcpyAsync(
                    b_ptrs[r],
                    host.data(),
                    kTotal * sizeof(float),
                    cudaMemcpyHostToDevice,
                    streams[r]
                ),
                "dma bucket h2d"
            );
        }
        // Running 5 full in-place sum AllReduces without host sync exercises both kEventRing
        // and double-buffered kPackSlots wrap-around on the 2-span Stage-6 tail bucket.
        for (int iter = 0; iter < 5; ++iter) {
            for (const auto& sp : kStages) {
                coll.allreduce_bucket_sum_f32(b_ptrs, sp, streams);
            }
        }
        const double mult = std::pow(static_cast<double>(world), 4.0);
        std::vector<std::vector<float>> b_outs(world, std::vector<float>(kTotal));
        for (std::size_t r = 0U; r < world; ++r) {
            cuda_check(
                cudaMemcpyAsync(
                    b_outs[r].data(),
                    b_ptrs[r],
                    kTotal * sizeof(float),
                    cudaMemcpyDeviceToHost,
                    streams[r]
                ),
                "dma bucket d2h"
            );
            cuda_check(cudaStreamSynchronize(streams[r]), "dma bucket sync");
        }
        for (std::size_t i = 0U; i < kTotal; ++i) {
            const float ref0 = b_outs[0][i];
            EXPECT_NEAR(static_cast<double>(ref0), b_exp[i] * mult, 1.0e-3)
                << "bucket world=" << world << " i=" << i;
            for (std::size_t r = 1U; r < world; ++r) {
                EXPECT_EQ(b_outs[r][i], ref0)
                    << "bucket rank mismatch world=" << world << " r=" << r << " i=" << i;
            }
        }

        // 3. P2P Broadcast from root=0 and root=world-1.
        std::vector<void*> v_ptrs(world, nullptr);
        for (std::size_t r = 0U; r < world; ++r) {
            v_ptrs[r] = b_ptrs[r];
        }
        for (const int root : {0, static_cast<int>(world - 1U)}) {
            std::vector<float> src(kTotal);
            for (std::size_t i = 0U; i < kTotal; ++i) {
                src[i] = static_cast<float>(root + 1) * 1.5F + static_cast<float>(i % 251U) * 0.25F;
            }
            const auto ru = static_cast<std::size_t>(root);
            cuda_check(
                cudaMemcpyAsync(
                    b_ptrs[ru],
                    src.data(),
                    kTotal * sizeof(float),
                    cudaMemcpyHostToDevice,
                    streams[ru]
                ),
                "dma bc h2d"
            );
            coll.broadcast_bytes(v_ptrs, kTotal * sizeof(float), root, streams);
            for (std::size_t r = 0U; r < world; ++r) {
                std::vector<float> got(kTotal, 0.0F);
                cuda_check(
                    cudaMemcpyAsync(
                        got.data(),
                        b_ptrs[r],
                        kTotal * sizeof(float),
                        cudaMemcpyDeviceToHost,
                        streams[r]
                    ),
                    "dma bc d2h"
                );
                cuda_check(cudaStreamSynchronize(streams[r]), "dma bc sync");
                EXPECT_EQ(got, src)
                    << "bcast mismatch world=" << world << " root=" << root << " r=" << r;
            }
        }
    }
}

}  // namespace
