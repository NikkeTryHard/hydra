#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/checkpoint.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels.cuh"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"

namespace {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i8 = std::int8_t;
using hydra3::cuda_check;
using hydra3::GpuArena;

template <typename T>
void upload(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "bc_upgrade test upload"
        );
    }
}

template <typename T>
std::vector<T> download(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        cuda_check(
            cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost),
            "bc_upgrade test download"
        );
    }
    return out;
}

template <typename T>
GpuArena make_dev(const std::vector<T>& src) {
    GpuArena a(std::max<std::size_t>(src.size(), 1U) * sizeof(T));
    upload(a.at<T>(0U), src);
    return a;
}

TEST(BcUpgradeTest, RichBcEvalMetricsPerActionAndValueCalibration) {
    // Five decisions covering: forced move, discard turn (top-3 hit, not top-1),
    // call-vs-pass opportunity (TP call), riichi-vs-discard opportunity (FN riichi),
    // and post-riichi discard phase (excluded from riichi opp).
    constexpr int kBatch = 5;
    const std::vector<u8> h_lc{1U, 4U, 3U, 3U, 2U};
    const std::vector<u32> h_off{0U, 1U, 5U, 8U, 11U};
    const std::vector<u8> h_ch{0U, 2U, 1U, 2U, 0U};
    const std::vector<float> h_tgt{1.5f, 0.5f, -0.5f, -1.5f, 1.5f};

    constexpr int kTotalCand = 13;
    std::vector<i8> h_desc(static_cast<std::size_t>(kTotalCand) * hydra3::kActionWidth, 0);
    const std::array<i8, kTotalCand> kinds{
        1,  // dec 0 (forced): Discard
        1,
        1,
        2,
        1,  // dec 1 (discard): Discard, Tsumogiri
        0,
        4,
        5,  // dec 2 (call opp): Pass, Chi, Pon
        1,
        2,
        3,  // dec 3 (riichi opp): Discard, Tsumogiri, RiichiDiscard
        3,
        3  // dec 4 (riichi discard phase): RiichiDiscard only
    };
    for (int k = 0; k < kTotalCand; ++k) {
        h_desc[static_cast<std::size_t>(k) * hydra3::kActionWidth + 1U] =
            kinds[static_cast<std::size_t>(k)];
    }

    const std::vector<float> h_logits{
        0.0f,  // dec 0
        3.0f,
        2.0f,
        1.0f,
        0.0f,  // dec 1: chosen=2 -> rank 3 (top1=0, top3=1)
        0.0f,
        1.0f,
        2.0f,  // dec 2: true=Chi(4), pred=Pon(5) -> call TP
        3.0f,
        0.0f,
        1.0f,  // dec 3: true=Riichi(3), pred=Discard(1) -> riichi FN
        2.0f,
        1.0f  // dec 4: chosen=0 -> rank 1 (top1=1, top3=1)
    };
    const std::vector<float> h_vals{
        4.0f, 0.0f, 0.0f, 0.0f,  // cls 0, argmax 0 (hit)
        0.0f, 3.0f, 0.0f, 0.0f,  // cls 1, argmax 1 (hit)
        0.0f, 0.0f, 2.0f, 0.0f,  // cls 2, argmax 2 (hit)
        0.0f, 0.0f, 0.0f, 1.0f,  // cls 3, argmax 3 (hit)
        0.0f, 0.0f, 0.0f, 5.0f  // cls 0, argmax 3 (miss)
    };

    const GpuArena d_log = make_dev(h_logits);
    const GpuArena d_val = make_dev(h_vals);
    const GpuArena d_desc = make_dev(h_desc);
    const GpuArena d_off = make_dev(h_off);
    const GpuArena d_lc = make_dev(h_lc);
    const GpuArena d_ch = make_dev(h_ch);
    const GpuArena d_tgt = make_dev(h_tgt);
    GpuArena d_m29(hydra3::kernels::kBcRichMetricsCount * sizeof(double));
    d_m29.zero_async(nullptr);

    hydra3::kernels::launch_bc_eval_metrics_rich(
        d_log.at<float>(0U),
        d_val.at<float>(0U),
        d_desc.at<i8>(0U),
        d_off.at<u32>(0U),
        d_lc.at<u8>(0U),
        d_ch.at<u8>(0U),
        d_tgt.at<float>(0U),
        kBatch,
        4,
        d_m29.at<double>(0U),
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "rich bc eval sync");
    const auto m = download(d_m29.at<double>(0U), hydra3::kernels::kBcRichMetricsCount);

    EXPECT_DOUBLE_EQ(m[4], 4.0);  // trainable actor rows (dec 1..4)
    EXPECT_DOUBLE_EQ(m[1], 1.0);  // overall top1 hits (dec 4)
    EXPECT_DOUBLE_EQ(m[2], 4.0);  // overall top3 hits (dec 1,2,3,4)
    EXPECT_DOUBLE_EQ(m[8], 3.0);  // discard rows (dec 1, 3, 4)
    EXPECT_DOUBLE_EQ(m[14], 1.0);  // call rows (dec 2)
    EXPECT_DOUBLE_EQ(m[11], 1.0);  // call TP
    EXPECT_DOUBLE_EQ(m[12], 0.0);  // call FP
    EXPECT_DOUBLE_EQ(m[13], 0.0);  // call FN
    EXPECT_DOUBLE_EQ(m[20], 1.0);  // riichi rows (dec 3 only; dec 4 excluded)
    EXPECT_DOUBLE_EQ(m[17], 0.0);  // riichi TP
    EXPECT_DOUBLE_EQ(m[18], 0.0);  // riichi FP
    EXPECT_DOUBLE_EQ(m[19], 1.0);  // riichi FN
    EXPECT_DOUBLE_EQ(m[23], 4.0);  // value top1 hits (4 of 5)
    EXPECT_DOUBLE_EQ(m[28], 5.0);  // total rows
    const double p_sum = m[24] + m[25] + m[26] + m[27];
    EXPECT_NEAR(p_sum, 5.0, 1e-5);
    EXPECT_GT(m[0], 0.0);
    EXPECT_GT(m[21], 0.0);
}

TEST(BcUpgradeTest, GradAccumMatchesFullBatchUpdate) {
    hydra3::ModelConfig cfg{};
    cfg.width = 128;
    cfg.depth = 2;
    cfg.heads = 4;
    cfg.ff = 384;
    cfg.scorer = hydra3::ScorerKind::Edit;
    cfg.critic_classes = 4;
    cfg.gated_attn = true;
    cfg.attn_res = true;

    hydra3::PolicyParams p_full(cfg), p_acc(cfg);
    hydra3::init_policy_seeded(p_full, 31415ULL);
    hydra3::init_policy_seeded(p_acc, 31415ULL);
    hydra3::PolicyOptimState opt_full(p_full), opt_acc(p_acc);
    hydra3::PolicyTrainer tr_full(16U * 1024U * 1024U, false);
    hydra3::PolicyTrainer tr_acc(16U * 1024U * 1024U, false);

    constexpr int kDec = 32;
    constexpr int kLegal = 4;
    constexpr int kCand = kDec * kLegal;
    const std::size_t tok_elems =
        static_cast<std::size_t>(hydra3::kTokenCount * hydra3::kTokenWidth);
    std::vector<u16> h_tok(static_cast<std::size_t>(kDec) * tok_elems);
    for (std::size_t i = 0U; i < h_tok.size(); ++i) {
        const float v = 0.05f * static_cast<float>((i % 7U));
        const __nv_bfloat16 b = __float2bfloat16(v);
        std::uint16_t bits = 0U;
        std::memcpy(&bits, &b, sizeof(bits));
        h_tok[i] = bits;
    }
    std::vector<i8> h_desc(static_cast<std::size_t>(kCand) * hydra3::kActionWidth, 0);
    for (int a = 0; a < kCand; ++a) {
        const auto row = static_cast<std::size_t>(a) * hydra3::kActionWidth;
        h_desc[row + 0U] = static_cast<i8>(a % 34);
        h_desc[row + 1U] = static_cast<i8>((a % 2) + 1);
        h_desc[row + 2U] = 4;
        h_desc[row + 3U] = static_cast<i8>(a % 34);
    }
    std::vector<u32> h_off(kDec);
    std::vector<u8> h_lc(kDec, static_cast<u8>(kLegal));
    std::vector<u8> h_ch(kDec);
    std::vector<float> h_tgt(kDec);
    for (int d = 0; d < kDec; ++d) {
        h_off[static_cast<std::size_t>(d)] = static_cast<u32>(d * kLegal);
        h_ch[static_cast<std::size_t>(d)] = static_cast<u8>(d % kLegal);
        h_tgt[static_cast<std::size_t>(d)] = 1.5f - static_cast<float>(d % 4);
    }

    const GpuArena d_tok = make_dev(h_tok);
    const GpuArena d_desc = make_dev(h_desc);
    const GpuArena d_off = make_dev(h_off);
    const GpuArena d_lc = make_dev(h_lc);
    const GpuArena d_ch = make_dev(h_ch);
    const GpuArena d_tgt = make_dev(h_tgt);

    hydra3::kernels::ArchiveGatherSrc arch{};
    arch.tokens = d_tok.at<u16>(0U);
    arch.desc_i8 = d_desc.at<i8>(0U);
    arch.offsets = d_off.at<u32>(0U);
    arch.legal_count = d_lc.at<u8>(0U);
    arch.chosen_idx = d_ch.at<u8>(0U);
    arch.target = d_tgt.at<float>(0U);

    std::vector<u32> h_perm(kDec);
    std::iota(h_perm.begin(), h_perm.end(), 0U);
    const auto w_init = download(p_full.fp32_base(), p_full.total_numel());

    hydra3::PpoConfig ppo_cfg{};
    ppo_cfg.bc_mode = true;
    ppo_cfg.value_coef = 0.0f;
    ppo_cfg.train_value_in_bc = false;

    hydra3::OptimizerConfig opt_cfg_full{};
    opt_cfg_full.lr = 1e-3f;
    opt_cfg_full.grad_accum = 1;
    hydra3::GraphedMinibatchTrainer mb_full(cfg, 32, 512, false);
    const auto st_full = mb_full.run_epoch_bf16(
        p_full,
        opt_full,
        tr_full,
        arch,
        h_perm.data(),
        kDec,
        ppo_cfg,
        opt_cfg_full,
        nullptr,
        h_lc.data(),
        true
    );

    hydra3::OptimizerConfig opt_cfg_acc = opt_cfg_full;
    opt_cfg_acc.grad_accum = 2;
    hydra3::GraphedMinibatchTrainer mb_acc(cfg, 16, 256, false);
    const auto st_acc = mb_acc.run_epoch_bf16(
        p_acc,
        opt_acc,
        tr_acc,
        arch,
        h_perm.data(),
        kDec,
        ppo_cfg,
        opt_cfg_acc,
        nullptr,
        h_lc.data(),
        true
    );

    EXPECT_EQ(st_full.minibatches, 1);
    EXPECT_EQ(st_acc.minibatches, 1);
    EXPECT_EQ(st_full.opt_step, 1U);
    EXPECT_EQ(st_acc.opt_step, 1U);
    EXPECT_EQ(st_acc.nonfinite_skips, 0U);
    EXPECT_NEAR(st_acc.policy_loss, st_full.policy_loss, 1e-4);
    EXPECT_NEAR(st_acc.last_grad_norm, st_full.last_grad_norm, 1e-2f);

    const auto w_full = download(p_full.fp32_base(), p_full.total_numel());
    const auto w_acc = download(p_acc.fp32_base(), p_acc.total_numel());
    float max_step = 0.0f;
    float max_diff = 0.0f;
    for (std::size_t i = 0U; i < w_init.size(); ++i) {
        max_step = std::max(max_step, std::abs(w_full[i] - w_init[i]));
        max_diff = std::max(max_diff, std::abs(w_acc[i] - w_full[i]));
    }
    EXPECT_GT(max_step, 1e-4f);
    EXPECT_LT(max_diff, 5e-3f);
}

TEST(BcUpgradeTest, BcStateJsonBackwardCompatRoundTrip) {
    const auto legacy =
        hydra3::parse_bc_state_json(R"({"next_game_cursor":64728,"next_decision_offset":25})");
    EXPECT_EQ(legacy.next_game_cursor, 64728U);
    EXPECT_EQ(legacy.next_decision_offset, 25U);
    EXPECT_EQ(legacy.chunks_done, 0U);
    EXPECT_FALSE(legacy.has_best_val_ce);

    const hydra3::BcStateJson full_in{123456U, 42U, 0.53183312, 975U, true};
    const std::string encoded = hydra3::format_bc_state_json(full_in);
    const auto decoded = hydra3::parse_bc_state_json(encoded);
    EXPECT_EQ(decoded.next_game_cursor, full_in.next_game_cursor);
    EXPECT_EQ(decoded.next_decision_offset, full_in.next_decision_offset);
    EXPECT_EQ(decoded.chunks_done, full_in.chunks_done);
    EXPECT_TRUE(decoded.has_best_val_ce);
    EXPECT_NEAR(decoded.best_val_ce, full_in.best_val_ce, 1e-7);
}

TEST(BcUpgradeTest, PpoRolloutDiagCollect) {
    // 1 SP game (4 seats), 4 decisions:
    //   d0: forced draw (lc=1, kind=Pass) -> excluded from actor stats
    //   d1: call opp {Pass=0, Pon=5}, chosen=Pon(5)
    //   d2: riichi+kan opp {Discard=1, Riichi=3, Ankan=7}, chosen=Riichi(3)
    //   d3: discard turn {Discard=1, Tsumogiri=2}, chosen=Discard(1)
    const std::vector<u8> h_lc{1U, 2U, 3U, 2U};
    const std::vector<u32> h_off{0U, 1U, 3U, 6U};
    const std::vector<u8> h_ch{0U, 1U, 1U, 0U};
    const std::vector<u16> h_slot{0U, 0U, 0U, 0U};
    const std::vector<u8> h_seat{0U, 0U, 1U, 3U};

    std::vector<i8> h_desc(8U * hydra3::kActionWidth, 0);
    auto set_kind = [&](int row, i8 kind) {
        h_desc[static_cast<std::size_t>(row) * hydra3::kActionWidth + 1U] = kind;
    };
    set_kind(0, 0);  // d0 Pass
    set_kind(1, 0);  // d1 Pass
    set_kind(2, 5);  // d1 Pon (chosen)
    set_kind(3, 1);  // d2 Discard
    set_kind(4, 3);  // d2 RiichiDiscard (chosen)
    set_kind(5, 7);  // d2 Ankan
    set_kind(6, 1);  // d3 Discard (chosen)
    set_kind(7, 2);  // d3 Tsumogiri

    const std::vector<float> h_oval{1.5f, 1.0f, 0.5f, -2.0f};
    const std::vector<float> h_olp{-0.5f, -1.0f, -2.0f, -1.0f};
    const std::vector<float> h_anc{-0.5f, -12.0f, -1.0f, -1.0f};
    const std::vector<float> h_adv{0.0f, 0.6f, -0.3f, 0.0f};
    const std::vector<std::int32_t> h_sc{45000, 28000, 19000, -12000};
    const std::vector<u8> h_rk{1U, 2U, 3U, 4U};

    const GpuArena d_desc = make_dev(h_desc);
    const GpuArena d_off = make_dev(h_off);
    const GpuArena d_lc = make_dev(h_lc);
    const GpuArena d_ch = make_dev(h_ch);
    const GpuArena d_slot = make_dev(h_slot);
    const GpuArena d_seat = make_dev(h_seat);
    const GpuArena d_oval = make_dev(h_oval);
    const GpuArena d_olp = make_dev(h_olp);
    const GpuArena d_anc = make_dev(h_anc);
    const GpuArena d_adv = make_dev(h_adv);
    const GpuArena d_sc = make_dev(h_sc);
    const GpuArena d_rk = make_dev(h_rk);
    GpuArena d_scratch(hydra3::kernels::kAdvScratchDoubles * sizeof(double));
    d_scratch.zero_async(nullptr);

    hydra3::kernels::PpoRolloutDiagConfig cfg{};
    cfg.total_games = 1;
    cfg.sp_games = 1;
    cfg.num_dec = 4;
    cfg.critic_classes = 4;
    cfg.ppo_lambda = 12.0f;

    hydra3::kernels::PpoRolloutDiagViews views{};
    views.desc_i8 = d_desc.at<i8>(0U);
    views.offsets = d_off.at<u32>(0U);
    views.legal_count = d_lc.at<u8>(0U);
    views.chosen_idx = d_ch.at<u8>(0U);
    views.slot = d_slot.at<u16>(0U);
    views.seat = d_seat.at<u8>(0U);
    views.old_value = d_oval.at<float>(0U);
    views.old_logp = d_olp.at<float>(0U);
    views.anchor_logp = d_anc.at<float>(0U);
    views.adv = d_adv.at<float>(0U);
    views.scores4 = d_sc.at<std::int32_t>(0U);
    views.ranks4 = d_rk.at<u8>(0U);
    views.scratch_doubles = d_scratch.at<double>(0U);

    const auto stats = hydra3::kernels::launch_collect_ppo_rollout_diag(cfg, views, nullptr);
    EXPECT_EQ(stats.total_dec, 4U);
    EXPECT_EQ(stats.actor_dec, 3U);
    EXPECT_NEAR(stats.mean_legal_actions, 7.0 / 3.0, 1e-6);
    EXPECT_NEAR(stats.sp_dec_per_game, 4.0, 1e-6);
    EXPECT_NEAR(stats.act_pon_rate, 1.0 / 3.0, 1e-6);
    EXPECT_NEAR(stats.act_riichi_rate, 1.0 / 3.0, 1e-6);
    EXPECT_NEAR(stats.act_tedashi_rate, 1.0 / 3.0, 1e-6);
    EXPECT_EQ(stats.call_opps, 1U);
    EXPECT_EQ(stats.riichi_opps, 1U);
    EXPECT_EQ(stats.kan_opps, 1U);
    EXPECT_NEAR(stats.call_take_rate, 1.0, 1e-6);
    EXPECT_NEAR(stats.riichi_take_rate, 1.0, 1e-6);
    EXPECT_NEAR(stats.kan_take_rate, 0.0, 1e-6);
    EXPECT_NEAR(stats.adv_abs_mean, 0.3, 1e-5);
    EXPECT_NEAR(stats.adv_max_abs, 0.6, 1e-5);
    EXPECT_NEAR(stats.adv_frac_pos, 1.0 / 3.0, 1e-6);
    EXPECT_NEAR(stats.anchor_kl_abs_mean, 4.0, 1e-5);
    EXPECT_NEAR(stats.anchor_kl_max_abs, 11.0, 1e-5);
    EXPECT_NEAR(stats.anchor_kl_clip_frac, 1.0 / 3.0, 1e-6);
    EXPECT_NEAR(stats.anchor_kl_pos_frac, 1.0 / 3.0, 1e-6);
    EXPECT_NEAR(stats.sp_bust_rate, 0.25, 1e-6);
    EXPECT_NEAR(stats.sp_first_score_mean, 45000.0, 1e-4);
    EXPECT_NEAR(stats.sp_fourth_score_mean, -12000.0, 1e-4);
    EXPECT_NEAR(stats.critic_mse, 0.0625, 1e-5);
    EXPECT_NEAR(stats.critic_bias, 0.125, 1e-5);
}

TEST(BcUpgradeTest, PpoRolloutDiagRichSplitAndDefense) {
    // 2 SP games (8 seats), 6 decisions across East / South / South4+:
    //   d0: g0 s0 (rk1, u=+1.0), East(0),  rstart(1),   Discard/Tsumogiri{1,2} -> ch=2
    //   d1: g0 s3 (rk4, u=-2.0), East(2),  oppR(4),     Discard/Tsumogiri{1,2} -> ch=1 (aw=0)
    //   d2: g0 s1 (rk2, u=+0.5), South(4), rstart|oppR(5), Pass/Pon{0,5}      -> ch=0
    //   d3: g1 s2 (rk1, u=+1.0), South(5), 0,           Discard/Riichi{1,3}    -> ch=3
    //   d4: g1 s0 (rk2, u=+0.5), S4(7),    rstart(1),   Pass/Ron{0,9}          -> ch=9
    //   d5: g1 s1 (rk4, u=-2.0), S4(8),    oppR(4),     Pass/Tsumo{0,10}       -> ch=10
    const std::vector<u8> h_lc{2U, 2U, 2U, 2U, 2U, 2U};
    const std::vector<u32> h_off{0U, 2U, 4U, 6U, 8U, 10U};
    const std::vector<u8> h_ch{1U, 0U, 0U, 1U, 1U, 1U};
    const std::vector<u16> h_slot{0U, 0U, 0U, 1U, 1U, 1U};
    const std::vector<u8> h_seat{0U, 3U, 1U, 2U, 0U, 1U};
    const std::vector<u8> h_rid{0U, 2U, 4U, 5U, 7U, 8U};
    const std::vector<u8> h_sf{1U, 4U, 5U, 0U, 1U, 4U};

    std::vector<i8> h_desc(12U * hydra3::kActionWidth, 0);
    auto set_kind = [&](int row, i8 kind) {
        h_desc[static_cast<std::size_t>(row) * hydra3::kActionWidth + 1U] = kind;
    };
    set_kind(0, 1);
    set_kind(1, 2);
    set_kind(2, 1);
    set_kind(3, 2);
    set_kind(4, 0);
    set_kind(5, 5);
    set_kind(6, 1);
    set_kind(7, 3);
    set_kind(8, 0);
    set_kind(9, 9);
    set_kind(10, 0);
    set_kind(11, 10);

    const std::vector<float> h_oval{0.8f, -1.0f, 0.2f, 1.4f, 0.5f, -1.0f};
    const std::vector<float> h_olp{-0.5f, -1.5f, -0.4f, -1.2f, -0.2f, -0.3f};
    const std::vector<float> h_anc{-0.7f, -0.5f, -0.2f, -0.6f, -0.2f, -0.1f};
    const std::vector<float> h_adv{0.4f, -0.8f, 0.2f, -0.2f, 0.6f, -0.2f};
    const std::vector<float> h_aw{1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const std::vector<std::int32_t> h_sc{40000, 30000, 20000, 10000, 30000, 10000, 40000, 20000};
    const std::vector<u8> h_rk{1U, 2U, 3U, 4U, 2U, 4U, 1U, 3U};

    const GpuArena d_desc = make_dev(h_desc);
    const GpuArena d_off = make_dev(h_off);
    const GpuArena d_lc = make_dev(h_lc);
    const GpuArena d_ch = make_dev(h_ch);
    const GpuArena d_slot = make_dev(h_slot);
    const GpuArena d_seat = make_dev(h_seat);
    const GpuArena d_rid = make_dev(h_rid);
    const GpuArena d_sf = make_dev(h_sf);
    const GpuArena d_oval = make_dev(h_oval);
    const GpuArena d_olp = make_dev(h_olp);
    const GpuArena d_anc = make_dev(h_anc);
    const GpuArena d_adv = make_dev(h_adv);
    const GpuArena d_aw = make_dev(h_aw);
    const GpuArena d_sc = make_dev(h_sc);
    const GpuArena d_rk = make_dev(h_rk);
    GpuArena d_scratch(hydra3::kernels::kAdvScratchDoubles * sizeof(double));
    d_scratch.zero_async(nullptr);

    hydra3::kernels::PpoRolloutDiagConfig cfg{};
    cfg.total_games = 2;
    cfg.sp_games = 2;
    cfg.num_dec = 6;
    cfg.critic_classes = 4;
    cfg.ppo_lambda = 12.0f;

    hydra3::kernels::PpoRolloutDiagViews views{};
    views.desc_i8 = d_desc.at<i8>(0U);
    views.offsets = d_off.at<u32>(0U);
    views.legal_count = d_lc.at<u8>(0U);
    views.chosen_idx = d_ch.at<u8>(0U);
    views.slot = d_slot.at<u16>(0U);
    views.seat = d_seat.at<u8>(0U);
    views.round_id = d_rid.at<u8>(0U);
    views.step_flags = d_sf.at<u8>(0U);
    views.old_value = d_oval.at<float>(0U);
    views.old_logp = d_olp.at<float>(0U);
    views.anchor_logp = d_anc.at<float>(0U);
    views.adv = d_adv.at<float>(0U);
    views.actor_weight = d_aw.at<float>(0U);
    views.scores4 = d_sc.at<std::int32_t>(0U);
    views.ranks4 = d_rk.at<u8>(0U);
    views.scratch_doubles = d_scratch.at<double>(0U);

    const auto stats = hydra3::kernels::launch_collect_ppo_rollout_diag(cfg, views, nullptr);
    EXPECT_NEAR(stats.sp_win_rate, 2.0 / 12.0, 1e-6);
    EXPECT_NEAR(stats.sp_houjuu_rate, 1.0 / 12.0, 1e-6);
    EXPECT_NEAR(stats.sp_tsumo_rate, 1.0 / 12.0, 1e-6);
    EXPECT_NEAR(stats.sp_riichi_rate, 1.0 / 12.0, 1e-6);
    EXPECT_NEAR(stats.disc_entropy, 1.0, 1e-6);
    EXPECT_NEAR(stats.call_entropy, 0.4, 1e-5);
    EXPECT_NEAR(stats.riichi_entropy, 1.2, 1e-5);
    EXPECT_NEAR(stats.disc_anchor_kl, -0.4, 1e-5);
    EXPECT_NEAR(stats.disc_anchor_kl_abs, 0.6, 1e-5);
    EXPECT_NEAR(stats.call_anchor_kl, -0.2, 1e-5);
    EXPECT_NEAR(stats.call_anchor_kl_abs, 0.2, 1e-5);
    EXPECT_NEAR(stats.riichi_anchor_kl, -0.6, 1e-5);
    EXPECT_NEAR(stats.riichi_anchor_kl_abs, 0.6, 1e-5);
    EXPECT_EQ(stats.opp_riichi_dec, 3U);
    EXPECT_NEAR(stats.opp_riichi_call_take_rate, 0.0, 1e-6);
    EXPECT_NEAR(stats.opp_riichi_riichi_take_rate, 0.0, 1e-6);
    EXPECT_NEAR(stats.opp_riichi_tedashi_frac, 1.0, 1e-6);
    EXPECT_NEAR(stats.opp_riichi_anchor_kl_abs, 1.4 / 3.0, 1e-5);
    EXPECT_NEAR(stats.critic_ev_east, 1.0 - (0.52 / 2.25), 1e-5);
    EXPECT_NEAR(stats.critic_bias_east, 0.4, 1e-5);
    EXPECT_NEAR(stats.critic_ev_south, -1.0, 1e-5);
    EXPECT_NEAR(stats.critic_bias_south, 0.05, 1e-5);
    EXPECT_NEAR(stats.critic_ev_s4, 1.0 - (0.5 / 1.5625), 1e-5);
    EXPECT_NEAR(stats.critic_bias_s4, 0.5, 1e-5);
    EXPECT_NEAR(stats.adv_kept_mean, 0.16, 1e-5);
    EXPECT_NEAR(stats.adv_kept_std, 0.32, 1e-5);
}

}  // namespace
