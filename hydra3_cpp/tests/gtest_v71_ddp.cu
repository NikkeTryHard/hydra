#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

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

}  // namespace
