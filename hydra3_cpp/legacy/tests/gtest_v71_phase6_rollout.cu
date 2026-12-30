#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "gtest_v71_phase6_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/shared_fwd_ws.hpp"

namespace {

using hydra3::cuda_check;
using namespace hydra3::v71;
using namespace hydra3::v71::test_phase6;

class CudaStreamGuard {
public:
    CudaStreamGuard() {
        cuda_check(
            cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
            "CudaStreamGuard create"
        );
    }

    ~CudaStreamGuard() {
        if (stream_ != nullptr) {
            (void)cudaStreamSynchronize(stream_);
            (void)cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    CudaStreamGuard(const CudaStreamGuard&) = delete;
    CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;
    CudaStreamGuard(CudaStreamGuard&&) = delete;
    CudaStreamGuard& operator=(CudaStreamGuard&&) = delete;

    [[nodiscard]] cudaStream_t get() const noexcept {
        return stream_;
    }

    void sync() const {
        cuda_check(cudaStreamSynchronize(stream_), "CudaStreamGuard sync");
    }

private:
    cudaStream_t stream_ = nullptr;
};

HostBatch make_priv_batch(int batch, int tw, int priv_dim, Rng& rng) {
    HostBatch hb{};
    hb.batch = batch;
    hb.total_cands = 0;
    hb.cand_cap = 0;
    hb.tokens = make_rand(rng, sz(batch * kTokenCount * tw), -0.35F, 0.35F);
    hb.priv_feats = make_rand(rng, sz(batch * priv_dim), -0.5F, 0.5F);
    return hb;
}

struct GpuPrivBatch {
    Df tok;
    Df priv;
    V71ForwardInputs in{};

    explicit GpuPrivBatch(const HostBatch& hb) : tok(hb.tokens), priv(hb.priv_feats) {
        in = {tok, nullptr, nullptr, nullptr, priv, hb.batch, 0, 0};
    }
};

}  // namespace

TEST(V71Phase6Rtx5070, VramBudgetUnder7p5GiBAndTwelveTiers) {
    ASSERT_EQ(kV71RolloutGraphTierCount, 12U);
    constexpr std::array<int, 12U> kExpectedBuckets =
        {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024};
    EXPECT_EQ(kV71RolloutGraphTiers, kExpectedBuckets);

    EXPECT_EQ(rollout_graph_tier_for_batch(-5), -1);
    EXPECT_EQ(rollout_graph_tier_for_batch(0), -1);
    EXPECT_EQ(rollout_graph_tier_for_batch(1), 0);
    EXPECT_EQ(rollout_graph_tier_for_batch(2), 1);
    EXPECT_EQ(rollout_graph_tier_for_batch(3), 2);
    EXPECT_EQ(rollout_graph_tier_for_batch(4), 2);
    EXPECT_EQ(rollout_graph_tier_for_batch(5), 3);
    EXPECT_EQ(rollout_graph_tier_for_batch(8), 3);
    EXPECT_EQ(rollout_graph_tier_for_batch(9), 4);
    EXPECT_EQ(rollout_graph_tier_for_batch(16), 4);
    EXPECT_EQ(rollout_graph_tier_for_batch(17), 5);
    EXPECT_EQ(rollout_graph_tier_for_batch(32), 5);
    EXPECT_EQ(rollout_graph_tier_for_batch(33), 6);
    EXPECT_EQ(rollout_graph_tier_for_batch(64), 6);
    EXPECT_EQ(rollout_graph_tier_for_batch(65), 7);
    EXPECT_EQ(rollout_graph_tier_for_batch(128), 7);
    EXPECT_EQ(rollout_graph_tier_for_batch(129), 8);
    EXPECT_EQ(rollout_graph_tier_for_batch(256), 8);
    EXPECT_EQ(rollout_graph_tier_for_batch(257), 9);
    EXPECT_EQ(rollout_graph_tier_for_batch(512), 9);
    EXPECT_EQ(rollout_graph_tier_for_batch(513), 10);
    EXPECT_EQ(rollout_graph_tier_for_batch(768), 10);
    EXPECT_EQ(rollout_graph_tier_for_batch(769), 11);
    EXPECT_EQ(rollout_graph_tier_for_batch(1024), 11);
    EXPECT_EQ(rollout_graph_tier_for_batch(1025), -1);

    for (int t = 0; t < static_cast<int>(kV71RolloutGraphTierCount); ++t) {
        const int b = rollout_graph_bucket_batch(t);
        EXPECT_EQ(b, kExpectedBuckets[sz(t)]);
        EXPECT_EQ(
            rollout_graph_bucket_cands(t),
            std::max(b * kV71GraphCandsPerDecision, kMaxLegalCandsV71)
        );
    }
    EXPECT_EQ(rollout_graph_bucket_batch(-1), 0);
    EXPECT_EQ(rollout_graph_bucket_batch(12), 0);
    EXPECT_EQ(rollout_graph_bucket_cands(-1), 0);
    EXPECT_EQ(rollout_graph_bucket_cands(12), 0);

    for (int batch = 1; batch <= 1024; ++batch) {
        const int tier = rollout_graph_tier_for_batch(batch);
        ASSERT_GE(tier, 0) << "batch=" << batch;
        ASSERT_LT(tier, static_cast<int>(kV71RolloutGraphTierCount)) << "batch=" << batch;
        EXPECT_LE(batch, rollout_graph_bucket_batch(tier)) << "batch=" << batch;
        if (tier > 0) {
            EXPECT_GT(batch, rollout_graph_bucket_batch(tier - 1)) << "batch=" << batch;
        }
    }

    const V71ModelConfig full_cfg = V71ModelConfig::v71_default_24m();
    EXPECT_EQ(full_cfg.width, 512);
    EXPECT_EQ(full_cfg.depth, 8);
    EXPECT_EQ(full_cfg.heads, 8);
    EXPECT_EQ(full_cfg.ff, 1408);

    const auto check_budget = [&](int roll_b, int train_mb, PrecisionMode prec, bool expect_fit) {
        const V71VramBudgetBreakdown est =
            estimate_v71_rtx5070_rl_vram(full_cfg, roll_b, train_mb, 4, prec);
        EXPECT_GT(est.param_sets_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.shared_fwd_ws_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.rollout_staging_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.train_ws_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.optim_state_bytes, 0U) << precision_mode_name(prec);
        EXPECT_GT(est.cublas_ws_bytes, 0U) << precision_mode_name(prec);
        EXPECT_EQ(
            est.total_bytes(),
            est.param_sets_bytes + est.shared_fwd_ws_bytes + est.rollout_staging_bytes +
                est.train_ws_bytes + est.optim_state_bytes + est.cublas_ws_bytes
        ) << precision_mode_name(prec);
        if (expect_fit) {
            EXPECT_LE(est.total_bytes(), kV71Rtx5070VramBudgetBytes) << precision_mode_name(prec);
            EXPECT_TRUE(est.within_rtx5070_budget()) << precision_mode_name(prec);
        } else {
            EXPECT_GT(est.total_bytes(), kV71Rtx5070VramBudgetBytes) << precision_mode_name(prec);
            EXPECT_FALSE(est.within_rtx5070_budget()) << precision_mode_name(prec);
        }
    };

    // Canonical RTX 5070 Stage-2 RL fits strictly <= 7.5 GiB (roll=1024, mb=64, ga=32;
    // or roll=512, mb=128, ga=16), while un-aliased (roll=1024, mb=256) honestly exceeds 7.5 GiB.
    check_budget(1024, 64, PrecisionMode::Bf16Sr, true);
    check_budget(1024, 64, PrecisionMode::Tf32, true);
    check_budget(512, 128, PrecisionMode::Bf16Sr, true);
    check_budget(512, 128, PrecisionMode::Tf32, true);
    check_budget(1024, 256, PrecisionMode::Bf16Sr, false);
}

TEST(V71Phase6Rtx5070, SharedForwardWorkspaceAliasingActorAndPrivCritic) {
    const V71ModelConfig actor_cfg = V71ModelConfig::v71_tiny_test(false);
    const V71ModelConfig priv_cfg = V71ModelConfig::v71_tiny_test(true);
    ASSERT_EQ(actor_cfg.width, priv_cfg.width);
    ASSERT_EQ(actor_cfg.depth, priv_cfg.depth);
    ASSERT_EQ(actor_cfg.heads, priv_cfg.heads);
    ASSERT_EQ(actor_cfg.ff, priv_cfg.ff);

    V71SharedForwardWorkspace shared_ws(
        actor_cfg,
        /*max_batch=*/8,
        /*max_cands=*/160,
        PrecisionMode::Fp32,
        /*support_priv_critic=*/true
    );
    EXPECT_EQ(shared_ws.max_batch(), 8);
    EXPECT_EQ(shared_ws.max_cands(), 160);
    EXPECT_EQ(shared_ws.precision(), PrecisionMode::Fp32);
    EXPECT_GT(shared_ws.workspace_bytes(), 0U);
    EXPECT_GT(shared_ws.staging_bytes(), 0U);
    EXPECT_EQ(shared_ws.total_bytes(), shared_ws.workspace_bytes() + shared_ws.staging_bytes());

    V71PolicyParams actor_params(actor_cfg, PrecisionMode::Fp32);
    V71PolicyParams priv_params(priv_cfg, PrecisionMode::Fp32);
    init_params_with_active_paths(actor_params, 6101ULL);
    init_params_with_active_paths(priv_params, 6102ULL);

    V71ForwardWorkspace actor_ref_ws(actor_cfg, 8, 160, PrecisionMode::Fp32);
    V71ForwardWorkspace priv_ref_ws(priv_cfg, 8, 0, PrecisionMode::Fp32);

    Rng rng(6103ULL);
    const HostBatch actor_hb = make_actor_batch(6, actor_cfg.token_width, 4, rng);
    const HostBatch priv_hb = make_priv_batch(7, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng);
    const GpuActorBatch actor_gb(actor_hb);
    const GpuPrivBatch priv_gb(priv_hb);

    V71PolicyRunner runner;

    Df ref_actor_log(sz(actor_hb.cand_cap));
    Df ref_actor_v4(sz(actor_hb.batch * actor_cfg.critic_classes));
    Df ref_actor_vhl(sz(actor_hb.batch * actor_cfg.hl_gauss_bins));
    runner.forward(
        actor_params,
        actor_ref_ws,
        actor_gb.in,
        {ref_actor_log, ref_actor_v4, ref_actor_vhl, nullptr},
        nullptr
    );

    Df ref_priv_v4(sz(priv_hb.batch * priv_cfg.critic_classes));
    Df ref_priv_vhl(sz(priv_hb.batch * priv_cfg.hl_gauss_bins));
    runner.forward(
        priv_params,
        priv_ref_ws,
        priv_gb.in,
        {nullptr, ref_priv_v4, ref_priv_vhl, nullptr},
        nullptr
    );
    sync_gpu();

    const Vf ref_actor_log_h = d2h<float>(ref_actor_log, ref_actor_log.n);
    const Vf ref_actor_v4_h = d2h<float>(ref_actor_v4, ref_actor_v4.n);
    const Vf ref_actor_vhl_h = d2h<float>(ref_actor_vhl, ref_actor_vhl.n);
    const Vf ref_priv_v4_h = d2h<float>(ref_priv_v4, ref_priv_v4.n);
    const Vf ref_priv_vhl_h = d2h<float>(ref_priv_vhl, ref_priv_vhl.n);
    EXPECT_GT(max_abs_value(ref_actor_log_h), 1.0e-5F);
    EXPECT_GT(max_abs_value(ref_actor_v4_h), 1.0e-5F);
    EXPECT_GT(max_abs_value(ref_priv_v4_h), 1.0e-5F);

    // 1. Actor on shared workspace.
    Df sh_actor_log1(sz(actor_hb.cand_cap));
    Df sh_actor_v4_1(sz(actor_hb.batch * actor_cfg.critic_classes));
    Df sh_actor_vhl1(sz(actor_hb.batch * actor_cfg.hl_gauss_bins));
    shared_ws.bind_for(actor_params);
    runner.forward(
        actor_params,
        shared_ws.workspace(),
        actor_gb.in,
        {sh_actor_log1, sh_actor_v4_1, sh_actor_vhl1, nullptr},
        nullptr
    );

    // 2. Priv critic aliasing the exact same shared workspace.
    Df sh_priv_v4(sz(priv_hb.batch * priv_cfg.critic_classes));
    Df sh_priv_vhl(sz(priv_hb.batch * priv_cfg.hl_gauss_bins));
    shared_ws.bind_for(priv_params);
    runner.forward(
        priv_params,
        shared_ws.workspace(),
        priv_gb.in,
        {nullptr, sh_priv_v4, sh_priv_vhl, nullptr},
        nullptr
    );

    // 3. Actor again after priv critic clobbered the aliased workspace.
    Df sh_actor_log2(sz(actor_hb.cand_cap));
    Df sh_actor_v4_2(sz(actor_hb.batch * actor_cfg.critic_classes));
    Df sh_actor_vhl2(sz(actor_hb.batch * actor_cfg.hl_gauss_bins));
    shared_ws.bind_for(actor_params);
    runner.forward(
        actor_params,
        shared_ws.workspace(),
        actor_gb.in,
        {sh_actor_log2, sh_actor_v4_2, sh_actor_vhl2, nullptr},
        nullptr
    );
    sync_gpu();

    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_log1, sh_actor_log1.n), ref_actor_log_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_v4_1, sh_actor_v4_1.n), ref_actor_v4_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_vhl1, sh_actor_vhl1.n), ref_actor_vhl_h), 0.0F);

    EXPECT_EQ(max_abs_diff(d2h<float>(sh_priv_v4, sh_priv_v4.n), ref_priv_v4_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_priv_vhl, sh_priv_vhl.n), ref_priv_vhl_h), 0.0F);

    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_log2, sh_actor_log2.n), ref_actor_log_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_v4_2, sh_actor_v4_2.n), ref_actor_v4_h), 0.0F);
    EXPECT_EQ(max_abs_diff(d2h<float>(sh_actor_vhl2, sh_actor_vhl2.n), ref_actor_vhl_h), 0.0F);
}

TEST(V71Phase6Rtx5070, TwelveTierRolloutGraphMatchesEagerExactAndFallbacks) {
    CudaStreamGuard stream;
    const V71ModelConfig actor_cfg = V71ModelConfig::v71_tiny_test(false);
    const V71ModelConfig priv_cfg = V71ModelConfig::v71_tiny_test(true);

    for (const PrecisionMode prec : {PrecisionMode::Fp32, PrecisionMode::Bf16Sr}) {
        const std::string tag = precision_mode_name(prec);
        const u64 seed_base = (prec == PrecisionMode::Fp32) ? 6200ULL : 6300ULL;

        V71PolicyParams actor_params(actor_cfg, prec);
        V71PolicyParams priv_params(priv_cfg, prec);
        init_params_with_active_paths(actor_params, seed_base + 1ULL);
        init_params_with_active_paths(priv_params, seed_base + 2ULL);

        V71SharedForwardWorkspace shared_ws(
            actor_cfg,
            /*max_batch=*/8,
            /*max_cands=*/160,
            prec,
            /*support_priv_critic=*/true
        );
        V71ForwardWorkspace actor_ref_ws(actor_cfg, 8, 160, prec);
        V71ForwardWorkspace priv_ref_ws(priv_cfg, 8, 0, prec);
        V71PolicyRunner runner;
        V71RolloutGraphRunner graph_runner(/*enable_graphs=*/true);

        Rng rng_a(seed_base + 10ULL);
        Rng rng_b(seed_base + 20ULL);
        Rng rng_c(seed_base + 30ULL);
        const HostBatch actor_hb3a = make_actor_batch(3, actor_cfg.token_width, 4, rng_a, 0);
        const HostBatch actor_hb3b = make_actor_batch(3, actor_cfg.token_width, 4, rng_b, 2);
        const HostBatch actor_hb5 = make_actor_batch(5, actor_cfg.token_width, 4, rng_c, 1);
        const GpuActorBatch actor_gb3a(actor_hb3a);
        const GpuActorBatch actor_gb3b(actor_hb3b);
        const GpuActorBatch actor_gb5(actor_hb5);

        const HostBatch priv_hb3a =
            make_priv_batch(3, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng_a);
        const HostBatch priv_hb3b =
            make_priv_batch(3, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng_b);
        const HostBatch priv_hb5 =
            make_priv_batch(5, priv_cfg.token_width, priv_cfg.priv_feat_dim, rng_c);
        const GpuPrivBatch priv_gb3a(priv_hb3a);
        const GpuPrivBatch priv_gb3b(priv_hb3b);
        const GpuPrivBatch priv_gb5(priv_hb5);

        auto run_and_check_actor = [&](const HostBatch& hb,
                                       const GpuActorBatch& gb,
                                       cudaStream_t exec_stream,
                                       const char* step_name) -> Vf {
            Df ref_log(sz(hb.cand_cap));
            Df ref_v4(sz(hb.batch * actor_cfg.critic_classes));
            Df ref_vhl(sz(hb.batch * actor_cfg.hl_gauss_bins));
            runner.forward(
                actor_params,
                actor_ref_ws,
                gb.in,
                {ref_log, ref_v4, ref_vhl, nullptr},
                nullptr
            );
            sync_gpu();

            Df gr_log(sz(hb.cand_cap));
            Df gr_v4(sz(hb.batch * actor_cfg.critic_classes));
            Df gr_vhl(sz(hb.batch * actor_cfg.hl_gauss_bins));
            graph_runner.forward(
                runner,
                actor_params,
                shared_ws,
                gb.in,
                {gr_log, gr_v4, gr_vhl, nullptr},
                exec_stream
            );
            if (exec_stream != nullptr) {
                cuda_check(cudaStreamSynchronize(exec_stream), "actor graph stream sync");
            } else {
                sync_gpu();
            }

            const Vf ref_log_h = d2h<float>(ref_log, ref_log.n);
            const Vf gr_log_h = d2h<float>(gr_log, gr_log.n);
            const Vf ref_v4_h = d2h<float>(ref_v4, ref_v4.n);
            const Vf gr_v4_h = d2h<float>(gr_v4, gr_v4.n);
            const Vf ref_vhl_h = d2h<float>(ref_vhl, ref_vhl.n);
            const Vf gr_vhl_h = d2h<float>(gr_vhl, gr_vhl.n);

            const auto [kl, max_prob_tv] = policy_kl_and_tv(ref_log_h, gr_log_h, hb.offsets, hb.lc);
            // Padded Bf16Sr buckets (e.g. M=117 -> M=156) can select a different cuBLASLt BF16
            // tile (~1 ULP BF16 rounding, KL ~1e-8), while Fp32 remains strictly < 1e-5 TV.
            const double tv_tol = (prec == PrecisionMode::Bf16Sr) ? 5.0e-4 : 1.0e-5;
            EXPECT_LT(max_prob_tv, tv_tol) << tag << " " << step_name << " kl=" << kl;
            EXPECT_LT(kl, 1.0e-6) << tag << " " << step_name << " tv=" << max_prob_tv;
            EXPECT_LT(max_abs_diff(ref_v4_h, gr_v4_h), 1.0e-4F) << tag << " " << step_name;
            EXPECT_LT(max_abs_diff(ref_vhl_h, gr_vhl_h), 1.0e-4F) << tag << " " << step_name;
            return gr_v4_h;
        };

        auto run_and_check_priv = [&](const HostBatch& hb,
                                      const GpuPrivBatch& gb,
                                      cudaStream_t exec_stream,
                                      const char* step_name) -> Vf {
            Df ref_v4(sz(hb.batch * priv_cfg.critic_classes));
            Df ref_vhl(sz(hb.batch * priv_cfg.hl_gauss_bins));
            runner.forward(
                priv_params,
                priv_ref_ws,
                gb.in,
                {nullptr, ref_v4, ref_vhl, nullptr},
                nullptr
            );
            sync_gpu();

            Df gr_v4(sz(hb.batch * priv_cfg.critic_classes));
            Df gr_vhl(sz(hb.batch * priv_cfg.hl_gauss_bins));
            graph_runner.forward(
                runner,
                priv_params,
                shared_ws,
                gb.in,
                {nullptr, gr_v4, gr_vhl, nullptr},
                exec_stream
            );
            if (exec_stream != nullptr) {
                cuda_check(cudaStreamSynchronize(exec_stream), "priv graph stream sync");
            } else {
                sync_gpu();
            }

            const Vf ref_v4_h = d2h<float>(ref_v4, ref_v4.n);
            const Vf gr_v4_h = d2h<float>(gr_v4, gr_v4.n);
            const Vf ref_vhl_h = d2h<float>(ref_vhl, ref_vhl.n);
            const Vf gr_vhl_h = d2h<float>(gr_vhl, gr_vhl.n);

            EXPECT_LT(max_abs_diff(ref_v4_h, gr_v4_h), 1.0e-4F) << tag << " " << step_name;
            EXPECT_LT(max_abs_diff(ref_vhl_h, gr_vhl_h), 1.0e-4F) << tag << " " << step_name;
            return gr_v4_h;
        };

        // Actor batch 3a -> tier 2 (bucket 4): first capture + first replay.
        const Vf actor_v4_3a =
            run_and_check_actor(actor_hb3a, actor_gb3a, stream.get(), "actor_3a");
        EXPECT_EQ(graph_runner.stats().graph_captures, 1ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 1ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 0ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;

        // Actor batch 3b (DIFFERENT buffers & data) -> hits tier 2 cache cleanly.
        const Vf actor_v4_3b =
            run_and_check_actor(actor_hb3b, actor_gb3b, stream.get(), "actor_3b");
        EXPECT_EQ(graph_runner.stats().graph_captures, 1ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 2ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 0ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;
        EXPECT_GT(max_abs_diff(actor_v4_3a, actor_v4_3b), 1.0e-4F) << tag;

        // Actor batch 5 -> tier 3 (bucket 8): increments captures cleanly.
        (void)run_and_check_actor(actor_hb5, actor_gb5, stream.get(), "actor_5");
        EXPECT_EQ(graph_runner.stats().graph_captures, 2ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 3ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 2U) << tag;

        // Priv critic batch 3a -> tier 2 (bucket 4) on the exact same shared_ws & graph_runner.
        const Vf priv_v4_3a = run_and_check_priv(priv_hb3a, priv_gb3a, stream.get(), "priv_3a");
        EXPECT_EQ(graph_runner.stats().graph_captures, 3ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 4ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 3U) << tag;

        // Priv critic batch 3b (DIFFERENT buffers & data) -> replays cached tier 2 priv graph.
        const Vf priv_v4_3b = run_and_check_priv(priv_hb3b, priv_gb3b, stream.get(), "priv_3b");
        EXPECT_EQ(graph_runner.stats().graph_captures, 3ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 5ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 3U) << tag;
        EXPECT_GT(max_abs_diff(priv_v4_3a, priv_v4_3b), 1.0e-4F) << tag;

        // Priv critic batch 5 -> tier 3 (bucket 8).
        (void)run_and_check_priv(priv_hb5, priv_gb5, stream.get(), "priv_5");
        EXPECT_EQ(graph_runner.stats().graph_captures, 4ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 6ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 4U) << tag;

        // Null-stream fallback: must increment eager_fallbacks and match eager outputs.
        (void)run_and_check_actor(actor_hb3a, actor_gb3a, nullptr, "actor_null_stream_fallback");
        EXPECT_EQ(graph_runner.stats().graph_captures, 4ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 1ULL) << tag;

        (void)run_and_check_priv(priv_hb3a, priv_gb3a, nullptr, "priv_null_stream_fallback");
        EXPECT_EQ(graph_runner.stats().graph_captures, 4ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().eager_fallbacks, 2ULL) << tag;

        // invalidate_all() clears cache and allows clean re-capture.
        graph_runner.invalidate_all();
        EXPECT_EQ(graph_runner.cached_graph_count(), 0U) << tag;

        (void)run_and_check_actor(actor_hb3a, actor_gb3a, stream.get(), "actor_3a_recapture");
        EXPECT_EQ(graph_runner.stats().graph_captures, 5ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 7ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;

        (void)run_and_check_priv(priv_hb3a, priv_gb3a, stream.get(), "priv_3a_recapture");
        EXPECT_EQ(graph_runner.stats().graph_captures, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 8ULL) << tag;
        EXPECT_EQ(graph_runner.cached_graph_count(), 2U) << tag;

        // invalidate_params(actor_params) evicts ONLY actor graphs, leaving priv cached.
        graph_runner.invalidate_params(actor_params);
        EXPECT_EQ(graph_runner.cached_graph_count(), 1U) << tag;
        (void)
            run_and_check_priv(priv_hb3a, priv_gb3a, stream.get(), "priv_3a_kept_after_actor_inv");
        EXPECT_EQ(graph_runner.stats().graph_captures, 6ULL) << tag;
        EXPECT_EQ(graph_runner.stats().graph_replays, 9ULL) << tag;

        // Non-aliased cand_cap > shared_ws.max_cands() with total_cands <= bucket still replays
        // graph.
        {
            const int big_cap = shared_ws.max_cands() + 64;
            Df big_log(sz(big_cap));
            Df big_v4(sz(actor_hb3a.batch * actor_cfg.critic_classes));
            Df big_vhl(sz(actor_hb3a.batch * actor_cfg.hl_gauss_bins));
            V71ForwardInputs big_in = actor_gb3a.in;
            big_in.cand_cap = big_cap;
            graph_runner.forward(
                runner,
                actor_params,
                shared_ws,
                big_in,
                {big_log, big_v4, big_vhl, nullptr},
                stream.get()
            );
            stream.sync();
            EXPECT_EQ(graph_runner.stats().graph_captures, 7ULL) << tag;
            EXPECT_EQ(graph_runner.stats().graph_replays, 10ULL) << tag;
            EXPECT_EQ(graph_runner.stats().eager_fallbacks, 2ULL) << tag;
            const Vf big_v4_h = d2h<float>(big_v4, big_v4.n);
            EXPECT_LT(max_abs_diff(actor_v4_3a, big_v4_h), 1.0e-4F) << tag;
        }

        // Requesting belief outputs must fall back to eager so b1/b2a/b2b are never dropped.
        {
            const std::size_t n_b1 = sz(actor_hb3a.batch) * 34U * 4U;
            const std::size_t n_b2a = sz(actor_hb3a.batch) * 3U;
            const std::size_t n_b2b = sz(actor_hb3a.batch) * 3U * 34U;
            Df ref_log(sz(actor_hb3a.cand_cap)), ref_b1(n_b1), ref_b2a(n_b2a), ref_b2b(n_b2b);
            Df gr_log(sz(actor_hb3a.cand_cap)), gr_b1(n_b1), gr_b2a(n_b2a), gr_b2b(n_b2b);
            runner.forward(
                actor_params,
                actor_ref_ws,
                actor_gb3a.in,
                {ref_log, nullptr, nullptr, nullptr, ref_b1, ref_b2a, ref_b2b},
                nullptr
            );
            sync_gpu();
            graph_runner.forward(
                runner,
                actor_params,
                shared_ws,
                actor_gb3a.in,
                {gr_log, nullptr, nullptr, nullptr, gr_b1, gr_b2a, gr_b2b},
                stream.get()
            );
            stream.sync();
            EXPECT_EQ(graph_runner.stats().eager_fallbacks, 3ULL) << tag;
            const Vf rb1 = d2h<float>(ref_b1, n_b1);
            const Vf rb2a = d2h<float>(ref_b2a, n_b2a);
            const Vf rb2b = d2h<float>(ref_b2b, n_b2b);
            EXPECT_GT(max_abs_value(rb1), 1.0e-5F) << tag;
            EXPECT_GT(max_abs_value(rb2a), 1.0e-5F) << tag;
            EXPECT_GT(max_abs_value(rb2b), 1.0e-5F) << tag;
            EXPECT_LT(max_abs_diff(rb1, d2h<float>(gr_b1, n_b1)), 1.0e-5F) << tag;
            EXPECT_LT(max_abs_diff(rb2a, d2h<float>(gr_b2a, n_b2a)), 1.0e-5F) << tag;
            EXPECT_LT(max_abs_diff(rb2b, d2h<float>(gr_b2b, n_b2b)), 1.0e-5F) << tag;
        }

        stream.sync();
    }
}
