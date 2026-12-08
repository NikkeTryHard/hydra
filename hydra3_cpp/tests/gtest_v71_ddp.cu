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
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "hydra3/hydra3_bc.h"
#endif

namespace hydra3::v71::detail {
void v71_bc_scale_f32_inplace(float* data, std::size_t numel, float scale, cudaStream_t s);
}

namespace {

using namespace hydra3;
using namespace hydra3::v71;
using Bf16 = __nv_bfloat16;

struct StreamGuard {
    cudaStream_t s = nullptr;

    StreamGuard() {
        cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "test stream");
    }

    ~StreamGuard() {
        if (s != nullptr) {
            (void)cudaStreamDestroy(s);
        }
    }

    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
};

template <typename T>
std::vector<T> d2h(const T* ptr, std::size_t n, cudaStream_t s) {
    std::vector<T> out(n);
    cuda_check(
        cudaMemcpyAsync(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost, s),
        "test d2h"
    );
    cuda_check(cudaStreamSynchronize(s), "test d2h sync");
    return out;
}

template <typename T>
void h2d(T* dst, const std::vector<T>& src, cudaStream_t s) {
    cuda_check(
        cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice, s),
        "test h2d"
    );
    cuda_check(cudaStreamSynchronize(s), "test h2d sync");
}

struct SyntheticMicrobatch {
    int batch = 4;
    int total_cands = 24;
    int cand_cap = 32;
    GpuArena tok;
    GpuArena desc;
    GpuArena off;
    GpuArena lc;
    GpuArena d_logits;
    GpuArena d_val4;

    SyntheticMicrobatch(const V71ModelConfig& cfg, std::uint64_t seed, cudaStream_t s) {
        const auto bt = static_cast<std::size_t>(batch) * static_cast<std::size_t>(kTokenCount);
        const auto tw = static_cast<std::size_t>(cfg.token_width);
        const auto cc = static_cast<std::size_t>(cand_cap);
        tok.allocate(bt * tw * sizeof(float));
        desc.allocate(cc * static_cast<std::size_t>(kActionWidth));
        off.allocate(static_cast<std::size_t>(batch) * sizeof(std::uint32_t));
        lc.allocate(static_cast<std::size_t>(batch));
        d_logits.allocate(cc * sizeof(float));
        d_val4.allocate(static_cast<std::size_t>(batch) * 4U * sizeof(float));

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
        std::vector<float> h_tok(bt * tw);
        for (float& x : h_tok) {
            x = dist(rng);
        }
        std::vector<std::int8_t> h_desc(cc * static_cast<std::size_t>(kActionWidth), 0);
        for (int i = 0; i < total_cands; ++i) {
            const auto base = static_cast<std::size_t>(i) * static_cast<std::size_t>(kActionWidth);
            h_desc[base + 0U] = static_cast<std::int8_t>(i % 34);
            h_desc[base + 1U] = 1;
            h_desc[base + 2U] = 4;
            h_desc[base + 3U] = static_cast<std::int8_t>(i % 34);
            h_desc[base + 7U] = static_cast<std::int8_t>(i % 34);
            for (std::size_t c = 8U; c <= 10U; ++c) {
                h_desc[base + c] = -1;
            }
        }
        std::vector<std::uint32_t> h_off{0U, 6U, 12U, 18U};
        std::vector<std::uint8_t> h_lc{6U, 6U, 6U, 6U};
        std::vector<float> h_dl(cc, 0.0F);
        for (int i = 0; i < total_cands; ++i) {
            h_dl[static_cast<std::size_t>(i)] = dist(rng) * 0.2F;
        }
        std::vector<float> h_dv(static_cast<std::size_t>(batch) * 4U);
        for (float& x : h_dv) {
            x = dist(rng) * 0.2F;
        }

        h2d(tok.at<float>(0U), h_tok, s);
        h2d(desc.at<std::int8_t>(0U), h_desc, s);
        h2d(off.at<std::uint32_t>(0U), h_off, s);
        h2d(lc.at<std::uint8_t>(0U), h_lc, s);
        h2d(d_logits.at<float>(0U), h_dl, s);
        h2d(d_val4.at<float>(0U), h_dv, s);
    }

    [[nodiscard]] V71ForwardInputs fwd_in() const noexcept {
        return {
            tok.at<float>(0U),
            desc.at<std::int8_t>(0U),
            off.at<std::uint32_t>(0U),
            lc.at<std::uint8_t>(0U),
            nullptr,
            batch,
            total_cands,
            cand_cap
        };
    }

    [[nodiscard]] V71BackwardGrads bwd_grads(bool zero_first) const noexcept {
        return {
            d_logits.at<float>(0U),
            d_val4.at<float>(0U),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            false,
            zero_first
        };
    }
};

TEST(V71Ddp, ProductionInitHardFailsWithoutNcclOrDistinctGpus) {
    V71DdpCollective coll;
    const std::array<int, 1> single{0};
    EXPECT_THROW(coll.init(single), std::invalid_argument);

    const std::array<int, 2> dup{0, 0};
    EXPECT_THROW(coll.init(dup), std::invalid_argument);

    // Explicit bad NCCL path must hard-fail immediately without falling back.
    const std::array<int, 2> pair{0, 1};
    EXPECT_THROW(coll.init(pair, "/nonexistent/hydra3_missing_nccl.so.999"), std::runtime_error);
    EXPECT_FALSE(coll.is_initialized());
}

TEST(V71Ddp, TestHostCollectiveAllReduceAndBroadcastExact) {
    V71DdpCollective coll;
    const std::array<int, 2> devs{0, 0};
    coll.init_test_host_only(devs);
    EXPECT_TRUE(coll.is_initialized());
    EXPECT_FALSE(coll.uses_nccl());
    EXPECT_EQ(coll.world_size(), 2);

    StreamGuard s0;
    StreamGuard s1;
    constexpr std::size_t kN = 1024U;
    GpuArena a0(kN * sizeof(float));
    GpuArena a1(kN * sizeof(float));
    std::vector<float> h0(kN);
    std::vector<float> h1(kN);
    for (std::size_t i = 0U; i < kN; ++i) {
        h0[i] = static_cast<float>(i) * 0.25F - 10.0F;
        h1[i] = static_cast<float>(kN - i) * 0.5F + 3.0F;
    }
    h2d(a0.at<float>(0U), h0, s0.s);
    h2d(a1.at<float>(0U), h1, s1.s);

    const std::array<float*, 2> bufs{a0.at<float>(0U), a1.at<float>(0U)};
    const std::array<cudaStream_t, 2> streams{s0.s, s1.s};
    coll.allreduce_sum_f32(bufs, kN, streams);

    const auto r0 = d2h(a0.at<float>(0U), kN, s0.s);
    const auto r1 = d2h(a1.at<float>(0U), kN, s1.s);
    for (std::size_t i = 0U; i < kN; ++i) {
        EXPECT_FLOAT_EQ(r0[i], h0[i] + h1[i]);
        EXPECT_FLOAT_EQ(r1[i], h0[i] + h1[i]);
    }

    h2d(a0.at<float>(0U), h0, s0.s);
    const std::array<void*, 2> bcast_bufs{a0.raw(), a1.raw()};
    coll.broadcast_bytes(bcast_bufs, kN * sizeof(float), 0, streams);
    const auto b1 = d2h(a1.at<float>(0U), kN, s1.s);
    EXPECT_EQ(b1, h0);
}

TEST(V71Ddp, TwoRankBf16SrStepMatchesSingleRankGradAccum2) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test(false);
    cfg.enable_belief_heads = false;

    StreamGuard s_ref;
    StreamGuard s0;
    StreamGuard s1;
    const SyntheticMicrobatch mb0(cfg, 101ULL, s_ref.s);
    const SyntheticMicrobatch mb1(cfg, 202ULL, s_ref.s);

    V71PolicyParams p_ref(cfg, PrecisionMode::Bf16Sr);
    V71PolicyParams p0(cfg, PrecisionMode::Bf16Sr);
    V71PolicyParams p1(cfg, PrecisionMode::Bf16Sr);
    p_ref.init_seeded(777ULL, s_ref.s);
    p_ref.sync_bf16_from_f32(false, 0ULL, 0U, s_ref.s);
    std::vector<float> init_w;
    p_ref.copy_f32_to_host(init_w, s_ref.s);
    p0.copy_f32_from_host(init_w, s0.s);
    p1.copy_f32_from_host(init_w, s1.s);
    p0.sync_bf16_from_f32(false, 0ULL, 0U, s0.s);
    p1.sync_bf16_from_f32(false, 0ULL, 0U, s1.s);

    V71OptimState opt_ref(p_ref);
    V71OptimState opt0(p0);
    V71OptimState opt1(p1);
    V71TrainWorkspace ws_ref(cfg, mb0.batch, mb0.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws0(cfg, mb0.batch, mb0.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws1(cfg, mb0.batch, mb0.cand_cap, PrecisionMode::Bf16Sr);
    V71PolicyTrainer tr_ref(32U << 20U, false);
    V71PolicyTrainer tr0(32U << 20U, false);
    V71PolicyTrainer tr1(32U << 20U, false);

    V71OptimConfig ocfg{};
    ocfg.kind = OptimizerKind::CautiousAdamW;
    ocfg.lr_enc = 3.0e-4F;
    ocfg.lr_scorer = 3.0e-4F;
    ocfg.lr_critic = 3.0e-4F;
    ocfg.sr_seed = 0x123456789ABCDEFULL;

    // 1-rank reference: grad_accum = 2 across mb0 + mb1.
    tr_ref.forward(p_ref, ws_ref, mb0.fwd_in(), s_ref.s);
    tr_ref.backward(p_ref, ws_ref, opt_ref, mb0.fwd_in(), mb0.bwd_grads(true), s_ref.s);
    tr_ref.forward(p_ref, ws_ref, mb1.fwd_in(), s_ref.s);
    tr_ref.backward(p_ref, ws_ref, opt_ref, mb1.fwd_in(), mb1.bwd_grads(false), s_ref.s);
    detail::v71_bc_scale_f32_inplace(opt_ref.grad_base(), p_ref.total_numel(), 0.5F, s_ref.s);
    tr_ref.optimizer_step(p_ref, opt_ref, ocfg, nullptr, s_ref.s);
    cuda_check(cudaStreamSynchronize(s_ref.s), "ref step sync");

    // 2-rank DDP: rank 0 runs mb0, rank 1 runs mb1 -> AllReduce sum -> scale 0.5 -> lockstep opt.
    V71DdpCollective coll;
    const std::array<int, 2> devs{0, 0};
    coll.init_test_host_only(devs);
    tr0.forward(p0, ws0, mb0.fwd_in(), s0.s);
    tr0.backward(p0, ws0, opt0, mb0.fwd_in(), mb0.bwd_grads(true), s0.s);
    tr1.forward(p1, ws1, mb1.fwd_in(), s1.s);
    tr1.backward(p1, ws1, opt1, mb1.fwd_in(), mb1.bwd_grads(true), s1.s);

    const std::array<float*, 2> gbufs{opt0.grad_base(), opt1.grad_base()};
    const std::array<cudaStream_t, 2> streams{s0.s, s1.s};
    coll.allreduce_sum_f32(gbufs, p0.total_numel(), streams);
    detail::v71_bc_scale_f32_inplace(opt0.grad_base(), p0.total_numel(), 0.5F, s0.s);
    detail::v71_bc_scale_f32_inplace(opt1.grad_base(), p1.total_numel(), 0.5F, s1.s);
    tr0.optimizer_step(p0, opt0, ocfg, nullptr, s0.s);
    tr1.optimizer_step(p1, opt1, ocfg, nullptr, s1.s);
    cuda_check(cudaStreamSynchronize(s0.s), "r0 step sync");
    cuda_check(cudaStreamSynchronize(s1.s), "r1 step sync");

    EXPECT_EQ(opt0.step(), opt_ref.step());
    EXPECT_EQ(opt1.step(), opt_ref.step());

    const auto gn_ref = d2h(opt_ref.grad_norm_sq(), 1U, s_ref.s)[0];
    const auto gn0 = d2h(opt0.grad_norm_sq(), 1U, s0.s)[0];
    const auto gn1 = d2h(opt1.grad_norm_sq(), 1U, s1.s)[0];
    EXPECT_NEAR(std::sqrt(gn0), std::sqrt(gn1), 1.0e-5F);
    EXPECT_NEAR(std::sqrt(gn0), std::sqrt(gn_ref), 1.0e-5F);

    std::vector<float> w_ref;
    std::vector<float> w0;
    std::vector<float> w1;
    p_ref.copy_f32_to_host(w_ref, s_ref.s);
    p0.copy_f32_to_host(w0, s0.s);
    p1.copy_f32_to_host(w1, s1.s);

    // Non-deterministic atomicAdd in grad_norm_sq can shift clip_scale by 1 FP32 ULP across ranks.
    float max_r01_diff = 0.0F;
    float max_ref_diff = 0.0F;
    for (std::size_t i = 0U; i < w_ref.size(); ++i) {
        max_r01_diff = std::max(max_r01_diff, std::fabs(w0[i] - w1[i]));
        max_ref_diff = std::max(max_ref_diff, std::fabs(w0[i] - w_ref[i]));
    }
    EXPECT_LT(max_r01_diff, 1.0e-6F);
    EXPECT_LT(max_ref_diff, 1.0e-6F);

    const auto bf0 = d2h(p0.bf16_base(), p0.total_numel(), s0.s);
    const auto bf1 = d2h(p1.bf16_base(), p1.total_numel(), s1.s);
    for (std::size_t i = 0U; i < bf0.size(); ++i) {
        const int u0 = static_cast<int>(__bfloat16_as_ushort(bf0[i]));
        const int u1 = static_cast<int>(__bfloat16_as_ushort(bf1[i]));
        const float f0 = __bfloat162float(bf0[i]);
        const float f1 = __bfloat162float(bf1[i]);
        const bool ok = (std::abs(u0 - u1) <= 1) || (std::fabs(f0 - f1) <= 1.0e-5F);
        EXPECT_TRUE(ok) << "i=" << i << " u0=" << u0 << " u1=" << u1 << " f0=" << f0
                        << " f1=" << f1;
    }

    // Periodic root-0 broadcast restores exact bit-identity across ranks.
    const std::array<void*, 2> f32_ptrs{p0.f32_base(), p1.f32_base()};
    const std::array<void*, 2> bf16_ptrs{p0.bf16_base(), p1.bf16_base()};
    coll.broadcast_bytes(f32_ptrs, p0.total_numel() * sizeof(float), 0, streams);
    coll.broadcast_bytes(bf16_ptrs, p0.total_numel() * sizeof(Bf16), 0, streams);
    p1.copy_f32_to_host(w1, s1.s);
    EXPECT_EQ(w0, w1);
    const auto bf1_synced = d2h(p1.bf16_base(), p1.total_numel(), s1.s);
    for (std::size_t i = 0U; i < bf0.size(); ++i) {
        EXPECT_EQ(__bfloat16_as_ushort(bf0[i]), __bfloat16_as_ushort(bf1_synced[i]));
    }
}

TEST(V71Ddp, SplitStagePlanAndBucketedAllReduceMatchesUnified) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test(false);
    cfg.enable_belief_heads = false;

    StreamGuard s_ref;
    StreamGuard s0;
    StreamGuard s1;
    const SyntheticMicrobatch mb0(cfg, 303ULL, s_ref.s);
    const SyntheticMicrobatch mb1(cfg, 404ULL, s_ref.s);

    V71PolicyParams p_ref(cfg, PrecisionMode::Bf16Sr);
    V71PolicyParams p0(cfg, PrecisionMode::Bf16Sr);
    V71PolicyParams p1(cfg, PrecisionMode::Bf16Sr);
    p_ref.init_seeded(999ULL, s_ref.s);
    p_ref.sync_bf16_from_f32(false, 0ULL, 0U, s_ref.s);
    std::vector<float> init_w;
    p_ref.copy_f32_to_host(init_w, s_ref.s);
    p0.copy_f32_from_host(init_w, s0.s);
    p1.copy_f32_from_host(init_w, s1.s);
    p0.sync_bf16_from_f32(false, 0ULL, 0U, s0.s);
    p1.sync_bf16_from_f32(false, 0ULL, 0U, s1.s);

    // Verify stage plan covers [0, total_numel) disjointly with zero gaps/overlaps.
    const V71DdpStagePlan plan = make_v71_ddp_stage_plan(p0);
    ASSERT_GE(plan.num_stages, 2);
    ASSERT_LE(plan.num_stages, static_cast<int>(kMaxDdpSplitStages));
    std::vector<std::pair<std::size_t, std::size_t>> intervals;
    for (int k = 0; k < plan.num_stages; ++k) {
        ASSERT_GE(plan.bucket_spans[static_cast<std::size_t>(k)], 1);
        ASSERT_LE(plan.bucket_spans[static_cast<std::size_t>(k)], 2);
        for (int j = 0; j < plan.bucket_spans[static_cast<std::size_t>(k)]; ++j) {
            const auto& sp = plan.buckets[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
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
    EXPECT_EQ(intervals.back().second, p0.total_numel());

    V71OptimState opt_ref(p_ref);
    V71OptimState opt0(p0);
    V71OptimState opt1(p1);
    V71TrainWorkspace ws_ref(cfg, mb0.batch, mb0.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws0(cfg, mb0.batch, mb0.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws1(cfg, mb0.batch, mb0.cand_cap, PrecisionMode::Bf16Sr);
    V71PolicyTrainer tr_ref(32U << 20U, false);
    V71PolicyTrainer tr0(32U << 20U, false);
    V71PolicyTrainer tr1(32U << 20U, false);

    V71OptimConfig ocfg{};
    ocfg.kind = OptimizerKind::CautiousAdamW;
    ocfg.lr_enc = 3.0e-4F;
    ocfg.lr_scorer = 3.0e-4F;
    ocfg.lr_critic = 3.0e-4F;
    ocfg.sr_seed = 0x123456789ABCDEFULL;
    ocfg.grad_scale = 0.5F;

    // 1-rank unified reference with fused grad_scale = 0.5F.
    tr_ref.forward(p_ref, ws_ref, mb0.fwd_in(), s_ref.s);
    tr_ref.backward(p_ref, ws_ref, opt_ref, mb0.fwd_in(), mb0.bwd_grads(true), s_ref.s);
    tr_ref.forward(p_ref, ws_ref, mb1.fwd_in(), s_ref.s);
    tr_ref.backward(p_ref, ws_ref, opt_ref, mb1.fwd_in(), mb1.bwd_grads(false), s_ref.s);
    tr_ref.optimizer_step(p_ref, opt_ref, ocfg, nullptr, s_ref.s);
    cuda_check(cudaStreamSynchronize(s_ref.s), "split ref sync");

    // 2-rank split-stage backward + bucketed AllReduce + fused grad_scale = 0.5F.
    V71DdpCollective coll;
    const std::array<int, 2> devs{0, 0};
    coll.init_test_host_only(devs);
    const std::array<float*, 2> gbufs{opt0.grad_base(), opt1.grad_base()};
    const std::array<cudaStream_t, 2> streams{s0.s, s1.s};

    tr0.forward(p0, ws0, mb0.fwd_in(), s0.s);
    tr1.forward(p1, ws1, mb1.fwd_in(), s1.s);
    const bool enc0 = tr0.backward_heads(p0, ws0, opt0, mb0.fwd_in(), mb0.bwd_grads(true), s0.s);
    const bool enc1 = tr1.backward_heads(p1, ws1, opt1, mb1.fwd_in(), mb1.bwd_grads(true), s1.s);
    EXPECT_TRUE(enc0);
    EXPECT_TRUE(enc1);

    auto launch_bucket = [&](int stage) {
        std::array<V71DdpBucketSpec, 2> specs{};
        const int nsp = plan.bucket_spans[static_cast<std::size_t>(stage)];
        for (int j = 0; j < nsp; ++j) {
            const auto& sp =
                plan.buckets[static_cast<std::size_t>(stage)][static_cast<std::size_t>(j)];
            specs[static_cast<std::size_t>(j)] = {sp.off_elems, sp.numel};
        }
        coll.allreduce_bucket_sum_f32(
            gbufs,
            std::span<const V71DdpBucketSpec>(specs.data(), static_cast<std::size_t>(nsp)),
            streams
        );
    };

    launch_bucket(0);
    for (int st = 1; st < plan.num_stages; ++st) {
        const auto& rng = plan.enc_ranges[static_cast<std::size_t>(st - 1)];
        tr0.backward_encoder_range(p0, ws0, opt0, mb0.fwd_in(), rng, s0.s);
        tr1.backward_encoder_range(p1, ws1, opt1, mb1.fwd_in(), rng, s1.s);
        launch_bucket(st);
    }

    tr0.optimizer_step(p0, opt0, ocfg, nullptr, s0.s);
    tr1.optimizer_step(p1, opt1, ocfg, nullptr, s1.s);
    cuda_check(cudaStreamSynchronize(s0.s), "split r0 sync");
    cuda_check(cudaStreamSynchronize(s1.s), "split r1 sync");

    std::vector<float> w_ref, w0, w1;
    p_ref.copy_f32_to_host(w_ref, s_ref.s);
    p0.copy_f32_to_host(w0, s0.s);
    p1.copy_f32_to_host(w1, s1.s);
    float max_r01 = 0.0F;
    float max_ref = 0.0F;
    for (std::size_t i = 0U; i < w_ref.size(); ++i) {
        max_r01 = std::max(max_r01, std::fabs(w0[i] - w1[i]));
        max_ref = std::max(max_ref, std::fabs(w0[i] - w_ref[i]));
    }
    EXPECT_LT(max_r01, 1.0e-6F);
    EXPECT_LT(max_ref, 1.0e-6F);
}

TEST(V71Ddp, H100GraphRunnerUnifiedAndSplitParity) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test(false);
    cfg.enable_belief_heads = false;

    StreamGuard s_eager;
    StreamGuard s_uni;
    StreamGuard s_split;
    const SyntheticMicrobatch mb(cfg, 505ULL, s_eager.s);

    V71PolicyParams params(cfg, PrecisionMode::Bf16Sr);
    params.init_seeded(1234ULL, s_eager.s);
    params.sync_bf16_from_f32(false, 0ULL, 0U, s_eager.s);

    V71OptimState opt_eager(params);
    V71OptimState opt_uni(params);
    V71OptimState opt_split(params);
    V71TrainWorkspace ws_eager(cfg, mb.batch, mb.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws_uni(cfg, mb.batch, mb.cand_cap, PrecisionMode::Bf16Sr);
    V71TrainWorkspace ws_split(cfg, mb.batch, mb.cand_cap, PrecisionMode::Bf16Sr);
    V71PolicyTrainer tr_eager(32U << 20U, false);
    V71PolicyTrainer tr_uni(32U << 20U, false);
    V71PolicyTrainer tr_split(32U << 20U, false);

    // Device targets for BC loss inside graph runner.
    GpuArena d_ch(static_cast<std::size_t>(mb.batch));
    GpuArena d_st4(static_cast<std::size_t>(mb.batch) * 4U * sizeof(float));
    GpuArena d_aw(static_cast<std::size_t>(mb.batch) * sizeof(float));
    GpuArena d_dl_e(static_cast<std::size_t>(mb.cand_cap) * sizeof(float));
    GpuArena d_dv_e(static_cast<std::size_t>(mb.batch) * 4U * sizeof(float));
    GpuArena d_ls_e(16U * sizeof(float));
    GpuArena d_dl_u(static_cast<std::size_t>(mb.cand_cap) * sizeof(float));
    GpuArena d_dv_u(static_cast<std::size_t>(mb.batch) * 4U * sizeof(float));
    GpuArena d_ls_u(16U * sizeof(float));
    GpuArena d_dl_s(static_cast<std::size_t>(mb.cand_cap) * sizeof(float));
    GpuArena d_dv_s(static_cast<std::size_t>(mb.batch) * 4U * sizeof(float));
    GpuArena d_ls_s(16U * sizeof(float));

    const std::vector<std::uint8_t> h_ch{0U, 2U, 1U, 3U};
    const std::vector<float> h_st4{
        0.5F,
        0.25F,
        0.15F,
        0.10F,
        0.10F,
        0.60F,
        0.20F,
        0.10F,
        0.25F,
        0.25F,
        0.25F,
        0.25F,
        0.05F,
        0.15F,
        0.30F,
        0.50F
    };
    const std::vector<float> h_aw{1.0F, 1.25F, 0.75F, 1.0F};
    h2d(d_ch.at<std::uint8_t>(0U), h_ch, s_eager.s);
    h2d(d_st4.at<float>(0U), h_st4, s_eager.s);
    h2d(d_aw.at<float>(0U), h_aw, s_eager.s);

    auto make_args = [&](V71PolicyTrainer& tr,
                         V71TrainWorkspace& ws,
                         V71OptimState& opt,
                         float* dl,
                         float* dv,
                         float* ls,
                         float label_sm) {
        V71BcGraphMicroArgs a{};
        a.params = &params;
        a.trainer = &tr;
        a.tws = &ws;
        a.optim = &opt;
        a.tok = mb.tok.at<float>(0U);
        a.desc = mb.desc.at<std::int8_t>(0U);
        a.off = mb.off.at<std::uint32_t>(0U);
        a.lc = mb.lc.at<std::uint8_t>(0U);
        a.ch = d_ch.at<std::uint8_t>(0U);
        a.st4 = d_st4.at<float>(0U);
        a.aw = d_aw.at<float>(0U);
        a.d_logits = dl;
        a.d_val4 = dv;
        a.d_losses = ls;
        a.batch = mb.batch;
        a.actual_cands = mb.total_cands;
        a.max_cands = mb.cand_cap;
        a.has_belief = false;
        a.zero_grad_first = true;
        a.value_coef = 0.5F;
        a.label_smoothing = label_sm;
        a.w_b1 = 0.0F;
        a.w_b2a = 0.0F;
        a.w_b2b = 0.0F;
        a.w_b3_hl = 0.0F;
        a.w_b3_cls = 0.0F;
        return a;
    };

    V71BcGraphRunnerH100 runner_uni;
    V71BcGraphRunnerH100 runner_split;
    const V71DdpStagePlan plan = make_v71_ddp_stage_plan(params);
    std::array<cudaEvent_t, kMaxDdpSplitStages> evs{};
    for (auto& ev : evs) {
        cuda_check(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "split test ev");
    }

    // Run 5 iterations (warmup + capture + dynamic label_smoothing replays) and compare gradients.
    const std::array<float, 5> lsm_seq{0.015F, 0.015F, 0.015F, 0.010F, 0.005F};
    for (const float lsm : lsm_seq) {
        // Eager reference
        cuda_check(cudaMemsetAsync(d_ls_e.raw(), 0, 16U * sizeof(float), s_eager.s), "ls_e");
        cuda_check(
            cudaMemsetAsync(
                d_dl_e.raw(),
                0,
                static_cast<std::size_t>(mb.cand_cap) * sizeof(float),
                s_eager.s
            ),
            "dl_e"
        );
        tr_eager.forward(params, ws_eager, mb.fwd_in(), s_eager.s);
        kernels::BcV71LossConfig lcfg{};
        lcfg.batch = mb.batch;
        lcfg.total_cands = mb.total_cands;
        lcfg.cand_cap = mb.cand_cap;
        lcfg.value_coef = 0.5F;
        lcfg.label_smoothing = lsm;
        lcfg.w_b1 = 0.0F;
        lcfg.w_b2a = 0.0F;
        lcfg.w_b2b = 0.0F;
        lcfg.w_b3_hl = 0.0F;
        lcfg.w_b3_cls = 0.0F;
        kernels::BcV71LossViews lv{};
        lv.logits = ws_eager.logits;
        lv.desc_i8 = mb.desc.at<std::int8_t>(0U);
        lv.offsets = mb.off.at<std::uint32_t>(0U);
        lv.legal_cnt = mb.lc.at<std::uint8_t>(0U);
        lv.chosen = d_ch.at<std::uint8_t>(0U);
        lv.actor_weight = d_aw.at<float>(0U);
        lv.value_4c = ws_eager.value_4c;
        lv.soft_target4 = d_st4.at<float>(0U);
        lv.d_logits = d_dl_e.at<float>(0U);
        lv.d_value_4c = d_dv_e.at<float>(0U);
        lv.d_losses_out = d_ls_e.at<float>(0U);
        kernels::launch_v71_bc_loss_bwd(lcfg, lv, s_eager.s);
        V71BackwardGrads bg{};
        bg.d_logits = d_dl_e.at<float>(0U);
        bg.d_value_4c = d_dv_e.at<float>(0U);
        bg.zero_grad_first = true;
        tr_eager.backward(params, ws_eager, opt_eager, mb.fwd_in(), bg, s_eager.s);

        // Unified H100 graph runner
        const auto au = make_args(
            tr_uni,
            ws_uni,
            opt_uni,
            d_dl_u.at<float>(0U),
            d_dv_u.at<float>(0U),
            d_ls_u.at<float>(0U),
            lsm
        );
        runner_uni.run_microbatch(au, s_uni.s);

        // Split H100 graph runner
        const auto as = make_args(
            tr_split,
            ws_split,
            opt_split,
            d_dl_s.at<float>(0U),
            d_dv_s.at<float>(0U),
            d_ls_s.at<float>(0U),
            lsm
        );
        runner_split.run_microbatch_split(as, plan, evs.data(), s_split.s);

        cuda_check(cudaStreamSynchronize(s_eager.s), "eager graph test sync");
        cuda_check(cudaStreamSynchronize(s_uni.s), "uni graph test sync");
        cuda_check(cudaStreamSynchronize(s_split.s), "split graph test sync");

        const auto ge = d2h(opt_eager.grad_base(), params.total_numel(), s_eager.s);
        const auto gu = d2h(opt_uni.grad_base(), params.total_numel(), s_uni.s);
        const auto gs = d2h(opt_split.grad_base(), params.total_numel(), s_split.s);
        float max_eu = 0.0F;
        float max_es = 0.0F;
        for (std::size_t i = 0U; i < ge.size(); ++i) {
            max_eu = std::max(max_eu, std::fabs(ge[i] - gu[i]));
            max_es = std::max(max_es, std::fabs(ge[i] - gs[i]));
        }
        EXPECT_LT(max_eu, 1.0e-4F) << "lsm=" << lsm;
        EXPECT_LT(max_es, 1.0e-4F) << "lsm=" << lsm;
    }

    EXPECT_GE(runner_uni.graph_replays(), 1U);
    EXPECT_GE(runner_split.graph_replays(), 1U);
    for (auto ev : evs) {
        (void)cudaEventDestroy(ev);
    }
}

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
