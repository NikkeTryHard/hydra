#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "gtest_v71_h100_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/kernels.cuh"

namespace {

namespace vk = hydra3::v71::kernels;
using namespace hydra3::v71::test_h100;

TEST(V71H100Tf32, AttnG1FwdBwdParity) {
    for (const int b : {1, 8}) {
        constexpr int kS = 39;
        constexpr int kH = 8;
        constexpr int kD = 64;
        constexpr int kW = kH * kD;
        const int rows = b * kS;
        const Sz n_qk = static_cast<Sz>(rows) * static_cast<Sz>(kW);
        const Sz n_qgkv = 4U * n_qk;
        const Sz n_lse = static_cast<Sz>(b) * static_cast<Sz>(kH) * static_cast<Sz>(kS);
        const Sz n_hs = static_cast<Sz>(kH) * 4U;

        DevBuf<float> d_qn(n_qk), d_kn(n_qk), d_qgkv(n_qgkv), d_dout(n_qk);
        DevBuf<float> d_og_ref(n_qk), d_raw_ref(n_qk), d_lse_ref(n_lse), d_hs_ref(n_hs);
        DevBuf<float> d_og_h(n_qk), d_raw_h(n_qk), d_lse_h(n_lse), d_hs_h(n_hs);
        DevBuf<float> d_dq_ref(n_qk), d_dk_ref(n_qk), d_dqgkv_ref(n_qgkv);
        DevBuf<float> d_dq_h(n_qk), d_dk_h(n_qk), d_dqgkv_h(n_qgkv);

        d_qn.upload(rand_f32(n_qk, 2101U + static_cast<std::uint32_t>(b), -1.0F, 1.0F));
        d_kn.upload(rand_f32(n_qk, 2102U + static_cast<std::uint32_t>(b), -1.0F, 1.0F));
        d_qgkv.upload(rand_f32(n_qgkv, 2103U + static_cast<std::uint32_t>(b), -1.2F, 1.2F));
        d_dout.upload(rand_f32(n_qk, 2104U + static_cast<std::uint32_t>(b), -0.5F, 0.5F));
        d_hs_ref.zero();
        d_hs_h.zero();
        d_dqgkv_ref.zero();
        d_dqgkv_h.zero();

        const vk::AttnG1Config fcfg{b, kS, kH, kD, true};
        const vk::AttnG1FwdViews fv_ref{
            d_qn.ptr,
            d_kn.ptr,
            d_qgkv.ptr,
            d_og_ref.ptr,
            d_lse_ref.ptr,
            d_raw_ref.ptr,
            d_hs_ref.ptr
        };
        const vk::AttnG1FwdViews
            fv_h{d_qn.ptr, d_kn.ptr, d_qgkv.ptr, d_og_h.ptr, d_lse_h.ptr, d_raw_h.ptr, d_hs_h.ptr};
        vk::launch_v71_attn_g1_fwd(fcfg, fv_ref, nullptr);
        ASSERT_TRUE(vk::try_launch_v71_attn_g1_fwd_tf32_h100(fcfg, fv_h, nullptr));

        const vk::AttnG1Config bcfg{b, kS, kH, kD, false};
        const vk::AttnG1BwdViews bv_ref{
            d_qn.ptr,
            d_kn.ptr,
            d_qgkv.ptr,
            d_raw_ref.ptr,
            d_lse_ref.ptr,
            d_dout.ptr,
            d_dq_ref.ptr,
            d_dk_ref.ptr,
            d_dqgkv_ref.ptr
        };
        const vk::AttnG1BwdViews bv_h{
            d_qn.ptr,
            d_kn.ptr,
            d_qgkv.ptr,
            d_raw_h.ptr,
            d_lse_h.ptr,
            d_dout.ptr,
            d_dq_h.ptr,
            d_dk_h.ptr,
            d_dqgkv_h.ptr
        };
        vk::launch_v71_attn_g1_bwd(bcfg, bv_ref, nullptr);
        ASSERT_TRUE(vk::try_launch_v71_attn_g1_bwd_tf32_h100(bcfg, bv_h, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "tf32 attn parity sync");

        EXPECT_LE(max_abs_diff(d_og_ref.download(), d_og_h.download()), 3e-3F) << "b=" << b;
        EXPECT_LE(max_abs_diff(d_raw_ref.download(), d_raw_h.download()), 3e-3F) << "b=" << b;
        EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_h.download()), 3e-3F) << "b=" << b;
        EXPECT_LE(max_abs_diff(d_hs_ref.download(), d_hs_h.download()), 1e-2F) << "b=" << b;
        EXPECT_LE(max_abs_diff(d_dq_ref.download(), d_dq_h.download()), 5e-3F) << "b=" << b;
        EXPECT_LE(max_abs_diff(d_dk_ref.download(), d_dk_h.download()), 5e-3F) << "b=" << b;
        EXPECT_LE(max_abs_diff(d_dqgkv_ref.download(), d_dqgkv_h.download()), 5e-3F) << "b=" << b;
    }
}

TEST(V71H100Tf32, NormGeluQkRmsNormParity) {
    constexpr int kRows = 156;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    constexpr int kF = 1408;
    const Sz nw = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz nf = static_cast<Sz>(kRows) * static_cast<Sz>(kF);
    const Sz n_qgkv = 4U * nw;
    const Sz n_rs = static_cast<Sz>(kRows) * static_cast<Sz>(kH);

    // 1. RMSNorm forward (with and without gamma)
    {
        DevBuf<float> d_x(nw), d_g(kW);
        DevBuf<float> d_y_ref(nw), d_r_ref(kRows), d_y_h(nw), d_r_h(kRows);
        d_x.upload(rand_f32(nw, 2201U, -2.0F, 2.0F));
        d_g.upload(rand_f32(kW, 2202U, 0.5F, 1.5F));
        const vk::RmsNormConfig rc{kRows, kW, 1e-6F, false};
        for (const bool use_g : {true, false}) {
            const float* g = use_g ? d_g.ptr : nullptr;
            vk::launch_v71_rmsnorm_fwd(rc, {d_x.ptr, g, d_y_ref.ptr, d_r_ref.ptr}, nullptr);
            ASSERT_TRUE(
                vk::try_launch_v71_rmsnorm_fwd_f32_h100(
                    rc,
                    {d_x.ptr, g, d_y_h.ptr, d_r_h.ptr},
                    nullptr
                )
            );
            hydra3::cuda_check(cudaDeviceSynchronize(), "f32 rmsnorm fwd sync");
            EXPECT_LE(max_abs_diff(d_y_ref.download(), d_y_h.download()), 1e-5F);
            EXPECT_LE(max_abs_diff(d_r_ref.download(), d_r_h.download()), 1e-5F);
        }
    }

    // 2. GELU forward (with bias+pre_out and without)
    {
        DevBuf<float> d_x(nf), d_b(kF);
        DevBuf<float> d_y_ref(nf), d_p_ref(nf), d_y_h(nf), d_p_h(nf);
        d_x.upload(rand_f32(nf, 2203U, -4.0F, 4.0F));
        d_b.upload(rand_f32(kF, 2204U, -0.5F, 0.5F));
        for (const bool with_bp : {true, false}) {
            const vk::GeluErffConfig gc{kRows, kF, with_bp};
            const float* b = with_bp ? d_b.ptr : nullptr;
            vk::launch_v71_gelu_erff_fwd(
                gc,
                {d_x.ptr, b, d_y_ref.ptr, with_bp ? d_p_ref.ptr : nullptr, nullptr, nullptr},
                nullptr
            );
            ASSERT_TRUE(
                vk::try_launch_v71_gelu_erff_fwd_f32_h100(
                    gc,
                    {d_x.ptr, b, d_y_h.ptr, with_bp ? d_p_h.ptr : nullptr, nullptr, nullptr},
                    nullptr
                )
            );
            hydra3::cuda_check(cudaDeviceSynchronize(), "f32 gelu fwd sync");
            EXPECT_LE(max_abs_diff(d_y_ref.download(), d_y_h.download()), 1e-5F);
            if (with_bp) {
                EXPECT_LE(max_abs_diff(d_p_ref.download(), d_p_h.download()), 1e-6F);
            }
        }
    }

    // 3. QK-RMSNorm forward + backward
    {
        DevBuf<float> d_qgkv(n_qgkv), d_qg(kW), d_kg(kW), d_dqn(nw), d_dkn(nw);
        DevBuf<float> d_qn_ref(nw), d_kn_ref(nw), d_qrs_ref(n_rs), d_krs_ref(n_rs);
        DevBuf<float> d_qn_h(nw), d_kn_h(nw), d_qrs_h(n_rs), d_krs_h(n_rs);
        DevBuf<float> d_dqgkv_ref(n_qgkv), d_dqg_ref(kW), d_dkg_ref(kW);
        DevBuf<float> d_dqgkv_h(n_qgkv), d_dqg_h(kW), d_dkg_h(kW);

        d_qgkv.upload(rand_f32(n_qgkv, 2205U, -1.5F, 1.5F));
        d_qg.upload(rand_f32(kW, 2206U, 0.5F, 1.5F));
        d_kg.upload(rand_f32(kW, 2207U, 0.5F, 1.5F));
        d_dqn.upload(rand_f32(nw, 2208U, -0.5F, 0.5F));
        d_dkn.upload(rand_f32(nw, 2209U, -0.5F, 0.5F));
        d_dqgkv_ref.zero();
        d_dqgkv_h.zero();
        d_dqg_ref.zero();
        d_dkg_ref.zero();
        d_dqg_h.zero();
        d_dkg_h.zero();

        const vk::QkRmsNormConfig qkc{kRows, kH, kD, 4 * kW, 1e-6F};
        vk::launch_v71_qk_rmsnorm_fwd(
            qkc,
            {d_qgkv.ptr,
             d_qg.ptr,
             d_kg.ptr,
             d_qn_ref.ptr,
             d_kn_ref.ptr,
             d_qrs_ref.ptr,
             d_krs_ref.ptr},
            nullptr
        );
        ASSERT_TRUE(
            vk::try_launch_v71_qk_rmsnorm_fwd_f32_h100(
                qkc,
                {d_qgkv.ptr, d_qg.ptr, d_kg.ptr, d_qn_h.ptr, d_kn_h.ptr, d_qrs_h.ptr, d_krs_h.ptr},
                nullptr
            )
        );
        vk::launch_v71_qk_rmsnorm_bwd(
            qkc,
            {d_qgkv.ptr,
             d_qg.ptr,
             d_kg.ptr,
             d_qrs_ref.ptr,
             d_krs_ref.ptr,
             d_dqn.ptr,
             d_dkn.ptr,
             d_dqgkv_ref.ptr,
             d_dqg_ref.ptr,
             d_dkg_ref.ptr},
            nullptr
        );
        ASSERT_TRUE(
            vk::try_launch_v71_qk_rmsnorm_bwd_f32_h100(
                qkc,
                {d_qgkv.ptr,
                 d_qg.ptr,
                 d_kg.ptr,
                 d_qrs_h.ptr,
                 d_krs_h.ptr,
                 d_dqn.ptr,
                 d_dkn.ptr,
                 d_dqgkv_h.ptr,
                 d_dqg_h.ptr,
                 d_dkg_h.ptr},
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "f32 qk rmsnorm sync");

        EXPECT_LE(max_abs_diff(d_qn_ref.download(), d_qn_h.download()), 1e-5F);
        EXPECT_LE(max_abs_diff(d_kn_ref.download(), d_kn_h.download()), 1e-5F);
        EXPECT_LE(max_abs_diff(d_qrs_ref.download(), d_qrs_h.download()), 1e-5F);
        EXPECT_LE(max_abs_diff(d_krs_ref.download(), d_krs_h.download()), 1e-5F);
        EXPECT_LE(max_abs_diff(d_dqgkv_ref.download(), d_dqgkv_h.download()), 2e-5F);
        EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_h.download()), 5e-4F);
        EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_h.download()), 5e-4F);
    }
}

TEST(V71H100Tf32, FusedQkAttnG1FwdBwdParity) {
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    constexpr float kEps = 1.0e-6F;

    for (const int b : {1, 12, 130}) {
        const int rows = b * kS;
        const Sz n_qk = static_cast<Sz>(rows) * static_cast<Sz>(kW);
        const Sz n_qgkv = 4U * n_qk;
        const Sz n_rstd = static_cast<Sz>(rows) * static_cast<Sz>(kH);
        const Sz n_lse = static_cast<Sz>(b) * static_cast<Sz>(kH) * static_cast<Sz>(kS);
        const Sz n_hs = static_cast<Sz>(kH) * 4U;

        DevBuf<float> d_qgkv(n_qgkv), d_qg(kW), d_kg(kW), d_dout(n_qk);
        DevBuf<float> d_qn_ref(n_qk), d_kn_ref(n_qk), d_qrs_ref(n_rstd), d_krs_ref(n_rstd);
        DevBuf<float> d_og_ref(n_qk), d_raw_ref(n_qk), d_lse_ref(n_lse), d_hs_ref(n_hs);
        DevBuf<float> d_dqn_ref(n_qk), d_dkn_ref(n_qk), d_dqgkv_ref(n_qgkv);
        DevBuf<float> d_dqg_ref(kW), d_dkg_ref(kW);

        DevBuf<float> d_og_f(n_qk), d_raw_f(n_qk), d_lse_f(n_lse), d_hs_f(n_hs);
        DevBuf<float> d_qrs_f(n_rstd), d_krs_f(n_rstd);
        DevBuf<float> d_dqgkv_f(n_qgkv), d_dqg_f(kW), d_dkg_f(kW);
        DevBuf<float> d_dqgkv_nrs(n_qgkv), d_dqg_nrs(kW), d_dkg_nrs(kW);

        const auto seed = static_cast<std::uint32_t>(b * 17);
        d_qgkv.upload(rand_f32(n_qgkv, 5101U + seed, -1.2F, 1.2F));
        d_qg.upload(rand_f32(kW, 5102U + seed, 0.5F, 1.5F));
        d_kg.upload(rand_f32(kW, 5103U + seed, 0.5F, 1.5F));
        d_dout.upload(rand_f32(n_qk, 5104U + seed, -0.5F, 0.5F));
        d_hs_ref.zero();
        d_hs_f.zero();
        d_dqg_ref.zero();
        d_dkg_ref.zero();
        d_dqg_f.zero();
        d_dkg_f.zero();
        d_dqg_nrs.zero();
        d_dkg_nrs.zero();

        // Reference: unfused FP32 QK-RMSNorm + FP32 G1 Attention fwd & bwd.
        const vk::QkRmsNormConfig qk_cfg{rows, kH, kD, 4 * kW, kEps};
        vk::launch_v71_qk_rmsnorm_fwd(
            qk_cfg,
            {d_qgkv.ptr,
             d_qg.ptr,
             d_kg.ptr,
             d_qn_ref.ptr,
             d_kn_ref.ptr,
             d_qrs_ref.ptr,
             d_krs_ref.ptr},
            nullptr
        );
        const vk::AttnG1Config acfg{b, kS, kH, kD, true};
        vk::launch_v71_attn_g1_fwd(
            acfg,
            {d_qn_ref.ptr,
             d_kn_ref.ptr,
             d_qgkv.ptr,
             d_og_ref.ptr,
             d_lse_ref.ptr,
             d_raw_ref.ptr,
             d_hs_ref.ptr},
            nullptr
        );
        vk::launch_v71_attn_g1_bwd(
            {b, kS, kH, kD, false},
            {d_qn_ref.ptr,
             d_kn_ref.ptr,
             d_qgkv.ptr,
             d_raw_ref.ptr,
             d_lse_ref.ptr,
             d_dout.ptr,
             d_dqn_ref.ptr,
             d_dkn_ref.ptr,
             d_dqgkv_ref.ptr},
            nullptr
        );
        vk::launch_v71_qk_rmsnorm_bwd(
            qk_cfg,
            {d_qgkv.ptr,
             d_qg.ptr,
             d_kg.ptr,
             d_qrs_ref.ptr,
             d_krs_ref.ptr,
             d_dqn_ref.ptr,
             d_dkn_ref.ptr,
             d_dqgkv_ref.ptr,
             d_dqg_ref.ptr,
             d_dkg_ref.ptr},
            nullptr
        );

        // Fused TF32 QK-RMSNorm + G1 Attention fwd & bwd (both cached rstd & nullptr rstd).
        const vk::AttnG1FusedQkTf32Config fcfg{b, kS, kH, kD, kEps, true};
        ASSERT_TRUE(
            vk::try_launch_v71_attn_g1_fused_qk_fwd_tf32_h100(
                fcfg,
                {d_qgkv.ptr,
                 d_qg.ptr,
                 d_kg.ptr,
                 d_og_f.ptr,
                 d_lse_f.ptr,
                 d_raw_f.ptr,
                 d_qrs_f.ptr,
                 d_krs_f.ptr,
                 d_hs_f.ptr},
                nullptr
            )
        ) << "b="
          << b;
        ASSERT_TRUE(
            vk::try_launch_v71_attn_g1_fused_qk_bwd_tf32_h100(
                {b, kS, kH, kD, kEps, false},
                {d_qgkv.ptr,
                 d_qg.ptr,
                 d_kg.ptr,
                 d_qrs_f.ptr,
                 d_krs_f.ptr,
                 d_raw_f.ptr,
                 d_lse_f.ptr,
                 d_dout.ptr,
                 d_dqgkv_f.ptr,
                 d_dqg_f.ptr,
                 d_dkg_f.ptr},
                nullptr
            )
        ) << "b="
          << b;
        ASSERT_TRUE(
            vk::try_launch_v71_attn_g1_fused_qk_bwd_tf32_h100(
                {b, kS, kH, kD, kEps, false},
                {d_qgkv.ptr,
                 d_qg.ptr,
                 d_kg.ptr,
                 nullptr,
                 nullptr,
                 d_raw_f.ptr,
                 d_lse_f.ptr,
                 d_dout.ptr,
                 d_dqgkv_nrs.ptr,
                 d_dqg_nrs.ptr,
                 d_dkg_nrs.ptr},
                nullptr
            )
        ) << "b="
          << b;

        hydra3::cuda_check(cudaDeviceSynchronize(), "fused qk tf32 parity sync");
        EXPECT_LE(max_abs_diff(d_qrs_ref.download(), d_qrs_f.download()), 1e-5F) << "qrs b=" << b;
        EXPECT_LE(max_abs_diff(d_krs_ref.download(), d_krs_f.download()), 1e-5F) << "krs b=" << b;
        EXPECT_LE(max_abs_diff(d_og_ref.download(), d_og_f.download()), 2e-3F) << "og b=" << b;
        EXPECT_LE(max_abs_diff(d_raw_ref.download(), d_raw_f.download()), 2e-3F) << "raw b=" << b;
        EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_f.download()), 2e-3F) << "lse b=" << b;
        const float hs_tol = 1e-2F + 2e-3F * static_cast<float>(b);
        EXPECT_LE(max_abs_diff(d_hs_ref.download(), d_hs_f.download()), hs_tol) << "hs b=" << b;
        EXPECT_LE(max_abs_diff(d_dqgkv_ref.download(), d_dqgkv_f.download()), 3e-3F)
            << "dqgkv b=" << b;
        EXPECT_LE(max_abs_diff(d_dqgkv_ref.download(), d_dqgkv_nrs.download()), 3e-3F)
            << "dqgkv_nrs b=" << b;
        const float dgam_tol = 2e-2F * std::sqrt(static_cast<float>(b));
        EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_f.download()), dgam_tol)
            << "dqg b=" << b;
        EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_f.download()), dgam_tol)
            << "dkg b=" << b;
        EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_nrs.download()), dgam_tol)
            << "dqg_nrs b=" << b;
        EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_nrs.download()), dgam_tol)
            << "dkg_nrs b=" << b;
    }
}

TEST(V71H100Tf32, FusedQkG1AttnFwdFp32Parity) {
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    constexpr float kEps = 1.0e-6F;
    for (const int b : {1, 8, 64, 130}) {
        const std::size_t bt = static_cast<std::size_t>(b) * kS;
        const auto h_qgkv =
            rand_f32(bt * 4U * kW, 7079U + static_cast<std::uint32_t>(b), -0.45F, 0.45F);
        const auto h_qg = rand_f32(kW, 7179U + static_cast<std::uint32_t>(b), 0.5F, 1.5F);
        const auto h_kg = rand_f32(kW, 7279U + static_cast<std::uint32_t>(b), 0.5F, 1.5F);

        DevBuf<float> d_qgkv(bt * 4U * kW), d_qg(kW), d_kg(kW);
        d_qgkv.upload(h_qgkv);
        d_qg.upload(h_qg);
        d_kg.upload(h_kg);

        DevBuf<float> d_qn_ref(bt * kW), d_kn_ref(bt * kW), d_qrs_ref(bt * kH), d_krs_ref(bt * kH);
        DevBuf<float> d_og_ref(bt * kW), d_raw_ref(bt * kW), d_lse_ref(bt * kH), d_hs_ref(kH * 4U);
        DevBuf<float> d_qn_f(bt * kW), d_kn_f(bt * kW), d_qrs_f(bt * kH), d_krs_f(bt * kH);
        DevBuf<float> d_og_f(bt * kW), d_raw_f(bt * kW), d_lse_f(bt * kH), d_hs_f(kH * 4U);
        DevBuf<float> d_og_eval(bt * kW);
        d_hs_ref.zero();
        d_hs_f.zero();

        // Reference: unfused pure IEEE FP32 QK-RMSNorm + G1 Attention.
        const vk::QkRmsNormConfig qk_cfg{static_cast<int>(bt), kH, kD, 4 * kW, kEps};
        vk::launch_v71_qk_rmsnorm_fwd(
            qk_cfg,
            {d_qgkv.ptr,
             d_qg.ptr,
             d_kg.ptr,
             d_qn_ref.ptr,
             d_kn_ref.ptr,
             d_qrs_ref.ptr,
             d_krs_ref.ptr},
            nullptr
        );
        vk::launch_v71_attn_g1_fwd(
            {b, kS, kH, kD, true},
            {d_qn_ref.ptr,
             d_kn_ref.ptr,
             d_qgkv.ptr,
             d_og_ref.ptr,
             d_lse_ref.ptr,
             d_raw_ref.ptr,
             d_hs_ref.ptr},
            nullptr
        );

        // Hopper pure-IEEE-FP32 fused QK-RMSNorm + G1 Attention (train+health AND eval-only).
        const vk::AttnG1FusedQkTf32Config fcfg{b, kS, kH, kD, kEps, true};
        ASSERT_TRUE(
            vk::try_launch_v71_attn_g1_fused_qk_fwd_fp32_h100(
                fcfg,
                {d_qgkv.ptr,
                 d_qg.ptr,
                 d_kg.ptr,
                 d_og_f.ptr,
                 d_qn_f.ptr,
                 d_kn_f.ptr,
                 d_lse_f.ptr,
                 d_raw_f.ptr,
                 d_qrs_f.ptr,
                 d_krs_f.ptr,
                 d_hs_f.ptr},
                nullptr
            )
        ) << "b="
          << b;
        ASSERT_TRUE(
            vk::try_launch_v71_attn_g1_fused_qk_fwd_fp32_h100(
                {b, kS, kH, kD, kEps, false},
                {d_qgkv.ptr, d_qg.ptr, d_kg.ptr, d_og_eval.ptr},
                nullptr
            )
        ) << "eval b="
          << b;

        hydra3::cuda_check(cudaDeviceSynchronize(), "fused qk fp32 parity sync");
        EXPECT_LE(max_abs_diff(d_qn_ref.download(), d_qn_f.download()), 1e-5F) << "qn b=" << b;
        EXPECT_LE(max_abs_diff(d_kn_ref.download(), d_kn_f.download()), 1e-5F) << "kn b=" << b;
        EXPECT_LE(max_abs_diff(d_qrs_ref.download(), d_qrs_f.download()), 1e-5F) << "qrs b=" << b;
        EXPECT_LE(max_abs_diff(d_krs_ref.download(), d_krs_f.download()), 1e-5F) << "krs b=" << b;
        EXPECT_LE(max_abs_diff(d_og_ref.download(), d_og_f.download()), 2e-5F) << "og b=" << b;
        EXPECT_LE(max_abs_diff(d_og_ref.download(), d_og_eval.download()), 2e-5F)
            << "og_eval b=" << b;
        EXPECT_LE(max_abs_diff(d_raw_ref.download(), d_raw_f.download()), 2e-5F) << "raw b=" << b;
        EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_f.download()), 2e-5F) << "lse b=" << b;
        const float hs_tol = 1e-2F + 2e-3F * static_cast<float>(b);
        EXPECT_LE(max_abs_diff(d_hs_ref.download(), d_hs_f.download()), hs_tol) << "hs b=" << b;
    }
}

}  // namespace
