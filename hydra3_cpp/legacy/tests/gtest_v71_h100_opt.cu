#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest_v71_h100_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace {

namespace vk = hydra3::v71::kernels;
using namespace hydra3::v71::test_h100;

TEST(V71H100Opt, GradNormAndCautiousAdamWParity) {
    constexpr Sz kN = 16387U;  // intentionally non-multiple-of-4 to test tail path
    const auto hp = rand_f32(kN, 701U, -1.5F, 2.0F);
    auto hg = rand_f32(kN, 702U, -0.5F, 0.5F);
    const Sz n_vec = kN & ~Sz{3U};
    for (Sz i = 0U; i + 4U <= n_vec; i += 64U) {
        hg[i] = 0.0F;
        hg[i + 1U] = 0.0F;
        hg[i + 2U] = 0.0F;
        hg[i + 3U] = 0.0F;
        if (i + 5U < n_vec) {
            hg[i + 5U] = 0.0F;  // mixed zero/active inside a float4
        }
    }
    const auto hm = rand_f32(kN, 703U, -0.2F, 0.2F);
    const auto hv = rand_f32(kN, 704U, 0.01F, 0.25F);
    const auto hpb = to_bf16(hp);
    std::vector<std::uint8_t> hgrp(kN);
    std::vector<std::uint8_t> hwd(kN);
    for (Sz i = 0U; i < kN; ++i) {
        hgrp[i] = static_cast<std::uint8_t>(i % 3U);
        hwd[i] = static_cast<std::uint8_t>((i / 3U) % 3U);
    }
    hwd[kN - 3U] = 0U;
    hwd[kN - 2U] = 1U;
    hwd[kN - 1U] = 2U;

    DevBuf<float> d_g(kN), d_p_ref(kN), d_m_ref(kN), d_v_ref(kN);
    DevBuf<float> d_p_h(kN), d_m_h(kN), d_v_h(kN);
    DevBuf<Bf16> d_pb_ref(kN), d_pb_h(kN);
    DevBuf<std::uint8_t> d_grp(kN), d_wd(kN);
    DevBuf<float> d_nsq_ref(1U), d_nsq_h(1U);
    DevBuf<std::uint32_t> d_nf_ref(1U), d_nf_h(1U);

    d_g.upload(hg);
    d_grp.upload(hgrp);
    d_wd.upload(hwd);
    d_nsq_ref.zero();
    d_nsq_h.zero();
    d_nf_ref.zero();
    d_nf_h.zero();

    vk::launch_v71_grad_norm_sq(d_g.ptr, kN, d_nsq_ref.ptr, d_nf_ref.ptr, nullptr);
    EXPECT_TRUE(
        vk::try_launch_v71_grad_norm_sq_h100(d_g.ptr, kN, d_nsq_h.ptr, d_nf_h.ptr, nullptr)
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "grad_norm sync");
    EXPECT_EQ(d_nf_h.download()[0], 0U);
    EXPECT_NEAR(d_nsq_ref.download()[0], d_nsq_h.download()[0], 1e-3F);

    vk::CautiousAdamWConfig cfg{};
    cfg.total_numel = kN;
    cfg.step = 7U;
    cfg.lr_enc = 4e-4F;
    cfg.lr_scorer = 2e-4F;
    cfg.lr_critic = 1e-4F;
    cfg.beta1 = 0.9F;
    cfg.beta2 = 0.98F;
    cfg.eps = 1e-8F;
    cfg.weight_decay = 0.01F;
    cfg.max_grad_norm = 1.0F;
    cfg.weight_decay_critic = 0.08F;
    cfg.norm_wd = 0.02F;
    const double bc1 =
        1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(cfg.step));
    const double bc2 =
        1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(cfg.step));
    const float bc1_inv = static_cast<float>(1.0 / bc1);
    const float bc2_inv = static_cast<float>(1.0 / bc2);

    vk::CautiousAdamWViews v_ref{};
    v_ref.param_f32 = d_p_ref.ptr;
    v_ref.param_bf16 = d_pb_ref.ptr;
    v_ref.grad_f32 = d_g.ptr;
    v_ref.m_f32 = d_m_ref.ptr;
    v_ref.v_f32 = d_v_ref.ptr;
    v_ref.apply_wd_mask = d_wd.ptr;
    v_ref.lr_group_id = d_grp.ptr;
    v_ref.grad_norm_sq = d_nsq_ref.ptr;
    v_ref.nonfinite_flag = d_nf_ref.ptr;

    vk::CautiousAdamWViews v_h = v_ref;
    v_h.param_f32 = d_p_h.ptr;
    v_h.param_bf16 = d_pb_h.ptr;
    v_h.m_f32 = d_m_h.ptr;
    v_h.v_f32 = d_v_h.ptr;
    v_h.nonfinite_flag = d_nf_h.ptr;

    auto run_parity = [&](bool use_cautious, bool use_cautious_wd) -> std::vector<float> {
        d_p_ref.upload(hp);
        d_p_h.upload(hp);
        d_m_ref.upload(hm);
        d_m_h.upload(hm);
        d_v_ref.upload(hv);
        d_v_h.upload(hv);
        d_pb_ref.upload(hpb);
        d_pb_h.upload(hpb);

        cfg.cautious = use_cautious;
        cfg.cautious_wd = use_cautious_wd;
        cfg.fair_cast_sr = false;
        v_h.grad_norm_sq = use_cautious ? d_nsq_ref.ptr : d_nsq_h.ptr;

        vk::launch_v71_cautious_adamw_step(cfg, v_ref, nullptr);
        EXPECT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(cfg, v_h, bc1_inv, bc2_inv, nullptr)
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "adamw parity sync");

        const auto p_ref = d_p_ref.download();
        const auto p_h = d_p_h.download();
        EXPECT_LE(max_abs_diff(p_ref, p_h), 1e-6F);
        EXPECT_LE(max_abs_diff(d_m_ref.download(), d_m_h.download()), 1e-6F);
        EXPECT_LE(max_abs_diff(d_v_ref.download(), d_v_h.download()), 1e-6F);
        EXPECT_LE(max_bf16_ulp_diff(d_pb_ref.download(), d_pb_h.download()), 1U);
        if (use_cautious) {
            for (Sz i = 0U; i < kN; ++i) {
                if (hg[i] == 0.0F) {
                    EXPECT_FLOAT_EQ(p_ref[i], hp[i]) << "ref zero-grad idx=" << i;
                    EXPECT_FLOAT_EQ(p_h[i], hp[i]) << "h100 zero-grad idx=" << i;
                }
            }
        }
        return p_h;
    };

    // Non-cautious RTN parity and cautious parity for both standard WD and legacy CWD.
    (void)run_parity(false, false);
    const auto p_std = run_parity(true, false);
    const auto p_cwd = run_parity(true, true);
    EXPECT_GT(max_abs_diff(p_std, p_cwd), 1e-7F);

    // Also exercise cautious + Fair Cast SR path on Hopper kernel (finite, <=1 ULP BF16 from w).
    d_p_h.upload(hp);
    d_m_h.upload(hm);
    d_v_h.upload(hv);
    d_pb_h.upload(hpb);
    v_h.grad_norm_sq = d_nsq_h.ptr;
    cfg.cautious = true;
    cfg.cautious_wd = false;
    cfg.fair_cast_sr = true;
    cfg.sr_seed = 0x123456789ABCDEF0ULL;
    EXPECT_TRUE(vk::try_launch_v71_cautious_adamw_step_h100(cfg, v_h, bc1_inv, bc2_inv, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "adamw cautious sr sync");
    const auto wp = d_p_h.download();
    const auto wb = from_bf16(d_pb_h.download());
    for (Sz i = 0U; i < kN; ++i) {
        ASSERT_TRUE(std::isfinite(wp[i]));
        ASSERT_TRUE(std::isfinite(wb[i]));
        EXPECT_LE(std::fabs(wp[i] - wb[i]), std::max(1e-2F, 0.02F * std::fabs(wp[i])));
        if (hg[i] == 0.0F) {
            EXPECT_FLOAT_EQ(wp[i], hp[i]);
        }
    }
}

TEST(V71H100Opt, CautiousAdamWPartialLaneFrozenZeroGradNoSrDrift) {
    // 64 float4 vectors = 256 params covering all 16 4-lane active/unchanged masks (0..15)
    // across both frozen (lr == 0) and zero-grad (grad == 0 under cautious) unchanged lanes.
    constexpr Sz kN = 256U;
    std::vector<float> hp(kN);
    std::vector<float> hg(kN, 0.0F);
    std::vector<float> hm(kN, 0.0F);
    std::vector<float> hv(kN, 0.01F);
    std::vector<std::uint8_t> hgrp(kN, 0U);
    std::vector<std::uint8_t> hwd(kN, 1U);
    std::vector<bool> expect_unchanged(kN, false);

    for (Sz v4 = 0U; v4 < (kN / 4U); ++v4) {
        const unsigned int mask = static_cast<unsigned int>(v4 & 15U);
        const bool use_frozen = ((v4 & 16U) != 0U);
        for (unsigned int lane = 0U; lane < 4U; ++lane) {
            const Sz idx = v4 * 4U + static_cast<Sz>(lane);
            // Midpoint between two BF16 values (1.0 + 0.5 ULP_bf16) maximizes SR drift probability.
            hp[idx] = 1.0F + 0.00390625F + static_cast<float>(lane) * 0.015625F;
            const bool active = ((mask & (1U << lane)) != 0U);
            if (active) {
                hgrp[idx] = 0U;
                hg[idx] = 0.25F;
                hm[idx] = 0.05F;
                expect_unchanged[idx] = false;
            } else if (use_frozen) {
                hgrp[idx] = 2U;  // lr_critic == 0.0F -> frozen even with non-zero grad
                hg[idx] = 0.75F;
                hm[idx] = 0.1F;
                expect_unchanged[idx] = true;
            } else {
                hgrp[idx] = 0U;
                hg[idx] = 0.0F;  // zero grad under cautious -> w_new == w_old
                hm[idx] = 0.05F;
                expect_unchanged[idx] = true;
            }
        }
    }
    const auto hpb_init = to_bf16(hp);

    DevBuf<float> d_p(kN), d_g(kN), d_m(kN), d_v(kN);
    DevBuf<Bf16> d_pb(kN);
    DevBuf<std::uint8_t> d_grp(kN), d_wd(kN);
    DevBuf<float> d_nsq(1U);
    DevBuf<std::uint32_t> d_nf(1U);

    d_p.upload(hp);
    d_g.upload(hg);
    d_m.upload(hm);
    d_v.upload(hv);
    d_pb.upload(hpb_init);
    d_grp.upload(hgrp);
    d_wd.upload(hwd);
    d_nsq.zero();
    d_nf.zero();
    EXPECT_TRUE(vk::try_launch_v71_grad_norm_sq_h100(d_g.ptr, kN, d_nsq.ptr, d_nf.ptr, nullptr));

    vk::CautiousAdamWConfig cfg{};
    cfg.total_numel = kN;
    cfg.lr_enc = 1.0e-2F;
    cfg.lr_scorer = 1.0e-2F;
    cfg.lr_critic = 0.0F;
    cfg.beta1 = 0.9F;
    cfg.beta2 = 0.98F;
    cfg.eps = 1.0e-8F;
    cfg.weight_decay = 0.01F;
    cfg.max_grad_norm = 10.0F;
    cfg.cautious = true;
    cfg.cautious_wd = false;
    cfg.fair_cast_sr = true;
    cfg.sr_seed = 0xCAFEBABE12345678ULL;

    vk::CautiousAdamWViews v{};
    v.param_f32 = d_p.ptr;
    v.param_bf16 = d_pb.ptr;
    v.grad_f32 = d_g.ptr;
    v.m_f32 = d_m.ptr;
    v.v_f32 = d_v.ptr;
    v.apply_wd_mask = d_wd.ptr;
    v.lr_group_id = d_grp.ptr;
    v.grad_norm_sq = d_nsq.ptr;
    v.nonfinite_flag = d_nf.ptr;

    for (std::uint32_t step = 1U; step <= 50U; ++step) {
        cfg.step = step;
        const double bc1 =
            1.0 - std::pow(static_cast<double>(cfg.beta1), static_cast<double>(step));
        const double bc2 =
            1.0 - std::pow(static_cast<double>(cfg.beta2), static_cast<double>(step));
        ASSERT_TRUE(
            vk::try_launch_v71_cautious_adamw_step_h100(
                cfg,
                v,
                static_cast<float>(1.0 / bc1),
                static_cast<float>(1.0 / bc2),
                nullptr
            )
        );
    }
    hydra3::cuda_check(cudaDeviceSynchronize(), "adamw partial-lane sr drift sync");

    const auto p_out = d_p.download();
    const auto pb_out = d_pb.download();
    std::size_t active_changed = 0U;
    for (Sz i = 0U; i < kN; ++i) {
        if (expect_unchanged[i]) {
            EXPECT_FLOAT_EQ(p_out[i], hp[i]) << "unchanged f32 idx=" << i;
            EXPECT_EQ(__bfloat16_as_ushort(pb_out[i]), __bfloat16_as_ushort(hpb_init[i]))
                << "unchanged bf16 drifted idx=" << i;
        } else {
            if (p_out[i] != hp[i]) {
                ++active_changed;
            }
        }
    }
    EXPECT_GT(active_changed, 0U);
}

TEST(V71H100Opt, GradScaleFusedOptimParity) {
    constexpr Sz kN = 16387U;
    constexpr float kGradScale = 0.25F;
    const auto hp = rand_f32(kN, 711U, -1.5F, 2.0F);
    auto hg = rand_f32(kN, 712U, -1.2F, 1.2F);
    for (Sz i = 0U; i < kN; i += 37U) {
        hg[i] = 0.0F;
    }
    std::vector<float> hg_scaled(kN);
    for (Sz i = 0U; i < kN; ++i) {
        hg_scaled[i] = hg[i] * kGradScale;
    }
    const auto hm = rand_f32(kN, 713U, -0.2F, 0.2F);
    const auto hv = rand_f32(kN, 714U, 0.01F, 0.25F);
    const auto hpb = to_bf16(hp);
    std::vector<std::uint8_t> hgrp(kN);
    std::vector<std::uint8_t> hwd(kN);
    for (Sz i = 0U; i < kN; ++i) {
        hgrp[i] = static_cast<std::uint8_t>(i % 3U);
        hwd[i] = static_cast<std::uint8_t>((i / 3U) % 3U);
    }

    DevBuf<float> d_g(kN), d_g_scaled(kN), d_p_ref(kN), d_m_ref(kN), d_v_ref(kN);
    DevBuf<float> d_p_h(kN), d_m_h(kN), d_v_h(kN);
    DevBuf<Bf16> d_pb_ref(kN), d_pb_h(kN);
    DevBuf<std::uint8_t> d_grp(kN), d_wd(kN);
    DevBuf<float> d_nsq_ref(1U), d_nsq_h(1U);
    DevBuf<std::uint32_t> d_nf_ref(1U), d_nf_h(1U);

    d_g.upload(hg);
    d_g_scaled.upload(hg_scaled);
    d_p_ref.upload(hp);
    d_p_h.upload(hp);
    d_m_ref.upload(hm);
    d_m_h.upload(hm);
    d_v_ref.upload(hv);
    d_v_h.upload(hv);
    d_pb_ref.upload(hpb);
    d_pb_h.upload(hpb);
    d_grp.upload(hgrp);
    d_wd.upload(hwd);
    d_nsq_ref.zero();
    d_nsq_h.zero();
    d_nf_ref.zero();
    d_nf_h.zero();

    vk::launch_v71_grad_norm_sq(d_g_scaled.ptr, kN, d_nsq_ref.ptr, d_nf_ref.ptr, nullptr, 1.0F);
    EXPECT_TRUE(
        vk::try_launch_v71_grad_norm_sq_h100(
            d_g.ptr,
            kN,
            d_nsq_h.ptr,
            d_nf_h.ptr,
            nullptr,
            kGradScale
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "grad_scale norm sync");
    EXPECT_EQ(d_nf_h.download()[0], 0U);
    EXPECT_NEAR(d_nsq_ref.download()[0], d_nsq_h.download()[0], 1e-3F);

    vk::CautiousAdamWConfig cfg_ref{};
    cfg_ref.total_numel = kN;
    cfg_ref.step = 9U;
    cfg_ref.lr_enc = 4e-4F;
    cfg_ref.lr_scorer = 2e-4F;
    cfg_ref.lr_critic = 1e-4F;
    cfg_ref.beta1 = 0.9F;
    cfg_ref.beta2 = 0.98F;
    cfg_ref.eps = 1e-8F;
    cfg_ref.weight_decay = 0.01F;
    cfg_ref.max_grad_norm = 0.5F;
    cfg_ref.weight_decay_critic = 0.08F;
    cfg_ref.norm_wd = 0.02F;
    cfg_ref.cautious = true;
    cfg_ref.cautious_wd = false;
    cfg_ref.fair_cast_sr = false;
    cfg_ref.grad_scale = 1.0F;

    vk::CautiousAdamWConfig cfg_h = cfg_ref;
    cfg_h.grad_scale = kGradScale;
    const double bc1 =
        1.0 - std::pow(static_cast<double>(cfg_ref.beta1), static_cast<double>(cfg_ref.step));
    const double bc2 =
        1.0 - std::pow(static_cast<double>(cfg_ref.beta2), static_cast<double>(cfg_ref.step));
    const float bc1_inv = static_cast<float>(1.0 / bc1);
    const float bc2_inv = static_cast<float>(1.0 / bc2);

    vk::CautiousAdamWViews v_ref{};
    v_ref.param_f32 = d_p_ref.ptr;
    v_ref.param_bf16 = d_pb_ref.ptr;
    v_ref.grad_f32 = d_g_scaled.ptr;
    v_ref.m_f32 = d_m_ref.ptr;
    v_ref.v_f32 = d_v_ref.ptr;
    v_ref.apply_wd_mask = d_wd.ptr;
    v_ref.lr_group_id = d_grp.ptr;
    v_ref.grad_norm_sq = d_nsq_ref.ptr;
    v_ref.nonfinite_flag = d_nf_ref.ptr;

    vk::CautiousAdamWViews v_h = v_ref;
    v_h.param_f32 = d_p_h.ptr;
    v_h.param_bf16 = d_pb_h.ptr;
    v_h.grad_f32 = d_g.ptr;
    v_h.m_f32 = d_m_h.ptr;
    v_h.v_f32 = d_v_h.ptr;
    v_h.grad_norm_sq = d_nsq_h.ptr;
    v_h.nonfinite_flag = d_nf_h.ptr;

    vk::launch_v71_cautious_adamw_step(cfg_ref, v_ref, nullptr);
    EXPECT_TRUE(vk::try_launch_v71_cautious_adamw_step_h100(cfg_h, v_h, bc1_inv, bc2_inv, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "grad_scale adamw sync");

    EXPECT_LE(max_abs_diff(d_p_ref.download(), d_p_h.download()), 2e-6F);
    EXPECT_LE(max_abs_diff(d_m_ref.download(), d_m_h.download()), 2e-6F);
    EXPECT_LE(max_abs_diff(d_v_ref.download(), d_v_h.download()), 2e-6F);
    EXPECT_LE(max_bf16_ulp_diff(d_pb_ref.download(), d_pb_h.download()), 1U);
}

}  // namespace
