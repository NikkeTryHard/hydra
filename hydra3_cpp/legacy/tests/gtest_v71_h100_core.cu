#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest_v71_h100_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace {

namespace vk = hydra3::v71::kernels;
using namespace hydra3::v71::test_h100;

TEST(V71H100Opt, GeluFwdBwdParity) {
    constexpr int kRows = 128;
    constexpr int kF = 1408;
    const Sz n = static_cast<Sz>(kRows) * static_cast<Sz>(kF);
    const auto hx = rand_f32(n, 101U, -4.0F, 4.0F);
    const auto hb = rand_f32(kF, 102U, -0.5F, 0.5F);
    const auto hdy = rand_f32(n, 103U, -1.0F, 1.0F);
    const auto hxb = to_bf16(hx);
    const auto hdyb = to_bf16(hdy);

    DevBuf<Bf16> d_x(n), d_dy(n), d_y_ref(n), d_pre_ref(n), d_dx_ref(n);
    DevBuf<Bf16> d_y_h(n), d_pre_h(n), d_dx_h(n);
    DevBuf<float> d_b(kF), d_db_ref(kF), d_db_h(kF);
    d_x.upload(hxb);
    d_dy.upload(hdyb);
    d_b.upload(hb);
    d_db_ref.zero();
    d_db_h.zero();

    const vk::GeluErffConfig cfg{kRows, kF, true};
    vk::GeluBf16G4Views fv_ref{};
    fv_ref.x_bf16_in = d_x.ptr;
    fv_ref.bias = d_b.ptr;
    fv_ref.y_bf16_out = d_y_ref.ptr;
    fv_ref.pre_bf16_out = d_pre_ref.ptr;
    vk::launch_v71_gelu_erff_fwd_bf16_g4(cfg, fv_ref, nullptr);

    vk::GeluBf16G4Views fv_h = fv_ref;
    fv_h.y_bf16_out = d_y_h.ptr;
    fv_h.pre_bf16_out = d_pre_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_gelu_erff_fwd_bf16_h100(cfg, fv_h, nullptr));

    vk::GeluBf16G4Views bv_ref{};
    bv_ref.x_bf16_in = d_x.ptr;
    bv_ref.bias = d_b.ptr;
    bv_ref.dy_bf16 = d_dy.ptr;
    bv_ref.y_bf16_out = d_dx_ref.ptr;
    bv_ref.dbias = d_db_ref.ptr;
    vk::launch_v71_gelu_erff_bwd_bf16_g4(cfg, bv_ref, nullptr);

    vk::GeluBf16G4Views bv_h = bv_ref;
    bv_h.y_bf16_out = d_dx_h.ptr;
    bv_h.dbias = d_db_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_gelu_erff_bwd_bf16_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "gelu sync");

    EXPECT_EQ(max_bf16_ulp_diff(d_pre_ref.download(), d_pre_h.download()), 0U);
    EXPECT_LE(max_bf16_ulp_diff(d_y_ref.download(), d_y_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_dx_ref.download(), d_dx_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_db_ref.download(), d_db_h.download()), 1e-3F);
}

TEST(V71H100Opt, QkRmsNormBwdParity) {
    constexpr int kRows = 156;
    constexpr int kH = 8;
    constexpr int kHd = 64;
    constexpr int kW = kH * kHd;
    const Sz n_qgkv = static_cast<Sz>(kRows) * static_cast<Sz>(4 * kW);
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_dq(n_qk), d_dk(n_qk), d_out_ref(n_qgkv), d_out_h(n_qgkv);
    DevBuf<float> d_qg(kW), d_kg(kW), d_dqg_ref(kW), d_dkg_ref(kW), d_dqg_h(kW), d_dkg_h(kW);
    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 201U, -1.5F, 1.5F)));
    d_dq.upload(to_bf16(rand_f32(n_qk, 202U, -1.0F, 1.0F)));
    d_dk.upload(to_bf16(rand_f32(n_qk, 203U, -1.0F, 1.0F)));
    d_qg.upload(rand_f32(kW, 204U, 0.5F, 1.5F));
    d_kg.upload(rand_f32(kW, 205U, 0.5F, 1.5F));
    d_out_ref.zero();
    d_out_h.zero();
    d_dqg_ref.zero();
    d_dkg_ref.zero();
    d_dqg_h.zero();
    d_dkg_h.zero();

    const vk::QkRmsNormConfig cfg{kRows, kH, kHd, 4 * kW, 1e-6F};
    vk::QkRmsNormBf16G4BwdViews v_ref{};
    v_ref.qgkv_bf16 = d_qgkv.ptr;
    v_ref.dq_norm_bf16 = d_dq.ptr;
    v_ref.dk_norm_bf16 = d_dk.ptr;
    v_ref.q_gamma = d_qg.ptr;
    v_ref.k_gamma = d_kg.ptr;
    v_ref.dqgkv_bf16_out = d_out_ref.ptr;
    v_ref.dq_gamma = d_dqg_ref.ptr;
    v_ref.dk_gamma = d_dkg_ref.ptr;
    vk::launch_v71_qk_rmsnorm_bwd_bf16_g4(cfg, v_ref, nullptr);

    vk::QkRmsNormBf16G4BwdViews v_h = v_ref;
    v_h.dqgkv_bf16_out = d_out_h.ptr;
    v_h.dq_gamma = d_dqg_h.ptr;
    v_h.dk_gamma = d_dkg_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_qk_rmsnorm_bwd_bf16_h100(cfg, v_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "qk bwd sync");

    EXPECT_LE(max_abs_diff(from_bf16(d_out_ref.download()), from_bf16(d_out_h.download())), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_h.download()), 1e-3F);
    EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_h.download()), 1e-3F);
}

TEST(V71H100Opt, Pma4FwdBwdParity) {
    constexpr int kB = 16;
    constexpr int kT = 39;
    constexpr int kSeeds = 4;
    constexpr int kH = 8;
    constexpr int kHd = 64;
    constexpr int kW = kH * kHd;
    const Sz n_kv = static_cast<Sz>(kB) * static_cast<Sz>(kT) * static_cast<Sz>(kW);
    const Sz n_q = static_cast<Sz>(kSeeds) * static_cast<Sz>(kW);
    const Sz n_pool = static_cast<Sz>(kB) * static_cast<Sz>(kSeeds) * static_cast<Sz>(kW);
    const Sz n_prob =
        static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kSeeds) * static_cast<Sz>(kT);

    DevBuf<float> d_sq(n_q), d_kp(n_kv), d_vp(n_kv), d_dp(n_pool);
    DevBuf<float> d_pool_ref(n_pool), d_prob_ref(n_prob), d_pool_h(n_pool), d_prob_h(n_prob);
    DevBuf<float> d_dsq_ref(n_q), d_dk_ref(n_kv), d_dv_ref(n_kv);
    DevBuf<float> d_dsq_h(n_q), d_dk_h(n_kv), d_dv_h(n_kv);
    d_sq.upload(rand_f32(n_q, 301U, -1.0F, 1.0F));
    d_kp.upload(rand_f32(n_kv, 302U, -1.0F, 1.0F));
    d_vp.upload(rand_f32(n_kv, 303U, -1.0F, 1.0F));
    d_dp.upload(rand_f32(n_pool, 304U, -1.0F, 1.0F));
    d_dsq_ref.zero();
    d_dsq_h.zero();

    const vk::Pma4Config cfg{kB, kT, kSeeds, kH, kHd};
    vk::launch_v71_pma4_fwd(
        cfg,
        {d_sq.ptr, d_kp.ptr, d_vp.ptr, d_pool_ref.ptr, d_prob_ref.ptr},
        nullptr
    );
    EXPECT_TRUE(
        vk::try_launch_v71_pma4_fwd_h100(
            cfg,
            {d_sq.ptr, d_kp.ptr, d_vp.ptr, d_pool_h.ptr, d_prob_h.ptr},
            nullptr
        )
    );

    vk::launch_v71_pma4_bwd(
        cfg,
        {d_sq.ptr,
         d_kp.ptr,
         d_vp.ptr,
         d_prob_ref.ptr,
         d_dp.ptr,
         d_dsq_ref.ptr,
         d_dk_ref.ptr,
         d_dv_ref.ptr},
        nullptr
    );
    EXPECT_TRUE(
        vk::try_launch_v71_pma4_bwd_h100(
            cfg,
            {d_sq.ptr,
             d_kp.ptr,
             d_vp.ptr,
             d_prob_h.ptr,
             d_dp.ptr,
             d_dsq_h.ptr,
             d_dk_h.ptr,
             d_dv_h.ptr},
            nullptr
        )
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "pma4 sync");

    EXPECT_LE(max_abs_diff(d_prob_ref.download(), d_prob_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_pool_ref.download(), d_pool_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dk_ref.download(), d_dk_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dv_ref.download(), d_dv_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_dsq_ref.download(), d_dsq_h.download()), 1e-4F);
}

TEST(V71H100Opt, RmsNormFwdBwdParity) {
    constexpr int kRows = 156;
    constexpr int kW = 512;
    const Sz n = static_cast<Sz>(kRows) * static_cast<Sz>(kW);

    DevBuf<Bf16> d_x(n), d_dy(n), d_y_ref(n), d_y_h(n), d_dx_ref(n), d_dx_h(n);
    DevBuf<float> d_g(kW), d_rs_ref(kRows), d_rs_h(kRows), d_dg_ref(kW), d_dg_h(kW);
    DevBuf<float> d_dot_ref(kRows), d_dot_h(kRows);
    d_x.upload(to_bf16(rand_f32(n, 601U, -1.5F, 1.5F)));
    d_dy.upload(to_bf16(rand_f32(n, 602U, -1.0F, 1.0F)));
    d_g.upload(rand_f32(kW, 603U, 0.5F, 1.5F));
    d_dg_ref.zero();
    d_dg_h.zero();

    const vk::RmsNormConfig cfg{kRows, kW, 1e-6F, false};
    vk::RmsNormBf16G4FwdViews fv_ref{};
    fv_ref.x_bf16_in = d_x.ptr;
    fv_ref.gamma = d_g.ptr;
    fv_ref.y_bf16_out = d_y_ref.ptr;
    fv_ref.rstd_out = d_rs_ref.ptr;
    vk::launch_v71_rmsnorm_fwd_bf16_g4(cfg, fv_ref, nullptr);

    vk::RmsNormBf16G4FwdViews fv_h = fv_ref;
    fv_h.y_bf16_out = d_y_h.ptr;
    fv_h.rstd_out = d_rs_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_rmsnorm_fwd_bf16_h100(cfg, fv_h, nullptr));

    vk::RmsNormBf16G4BwdViews bv_ref{};
    bv_ref.x_bf16_in = d_x.ptr;
    bv_ref.dy_bf16_in = d_dy.ptr;
    bv_ref.gamma = d_g.ptr;
    bv_ref.rstd = d_rs_ref.ptr;
    bv_ref.dx_bf16 = d_dx_ref.ptr;
    bv_ref.dgamma = d_dg_ref.ptr;
    bv_ref.dot_dx_x_out = d_dot_ref.ptr;
    vk::launch_v71_rmsnorm_bwd_bf16_g4(cfg, bv_ref, nullptr);

    vk::RmsNormBf16G4BwdViews bv_h = bv_ref;
    bv_h.rstd = d_rs_h.ptr;
    bv_h.dx_bf16 = d_dx_h.ptr;
    bv_h.dgamma = d_dg_h.ptr;
    bv_h.dot_dx_x_out = d_dot_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_rmsnorm_bwd_bf16_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "rmsnorm sync");

    EXPECT_LE(max_bf16_ulp_diff(d_y_ref.download(), d_y_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_rs_ref.download(), d_rs_h.download()), 1e-5F);
    EXPECT_LE(max_bf16_ulp_diff(d_dx_ref.download(), d_dx_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_dot_ref.download(), d_dot_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(d_dg_ref.download(), d_dg_h.download()), 1e-3F);
}

TEST(V71H100Opt, QkRmsNormFwdParity) {
    constexpr int kRows = 156;
    constexpr int kH = 8;
    constexpr int kHd = 64;
    constexpr int kW = kH * kHd;
    const Sz n_qgkv = static_cast<Sz>(kRows) * static_cast<Sz>(4 * kW);
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_rs = static_cast<Sz>(kRows) * static_cast<Sz>(kH);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_qn_ref(n_qk), d_kn_ref(n_qk), d_qn_h(n_qk), d_kn_h(n_qk);
    DevBuf<float> d_qg(kW), d_kg(kW), d_qrs_ref(n_rs), d_krs_ref(n_rs), d_qrs_h(n_rs),
        d_krs_h(n_rs);
    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 801U, -1.5F, 1.5F)));
    d_qg.upload(rand_f32(kW, 802U, 0.5F, 1.5F));
    d_kg.upload(rand_f32(kW, 803U, 0.5F, 1.5F));

    const vk::QkRmsNormConfig cfg{kRows, kH, kHd, 4 * kW, 1e-6F};
    vk::QkRmsNormBf16G4FwdViews v_ref{};
    v_ref.qgkv_bf16 = d_qgkv.ptr;
    v_ref.q_gamma = d_qg.ptr;
    v_ref.k_gamma = d_kg.ptr;
    v_ref.q_norm_bf16 = d_qn_ref.ptr;
    v_ref.k_norm_bf16 = d_kn_ref.ptr;
    v_ref.q_rstd = d_qrs_ref.ptr;
    v_ref.k_rstd = d_krs_ref.ptr;
    vk::launch_v71_qk_rmsnorm_fwd_bf16_g4(cfg, v_ref, nullptr);

    vk::QkRmsNormBf16G4FwdViews v_h = v_ref;
    v_h.q_norm_bf16 = d_qn_h.ptr;
    v_h.k_norm_bf16 = d_kn_h.ptr;
    v_h.q_rstd = d_qrs_h.ptr;
    v_h.k_rstd = d_krs_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_qk_rmsnorm_fwd_bf16_h100(cfg, v_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "qk fwd sync");

    EXPECT_LE(max_bf16_ulp_diff(d_qn_ref.download(), d_qn_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_kn_ref.download(), d_kn_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_qrs_ref.download(), d_qrs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_krs_ref.download(), d_krs_h.download()), 1e-5F);
}

TEST(V71H100Opt, SimBaV2DualProjParity) {
    constexpr int kRows = 512;
    constexpr int kCols = 512;
    const Sz n = static_cast<Sz>(kRows) * static_cast<Sz>(kCols);
    auto hw1 = rand_f32(n, 1001U, -1.0F, 1.0F);
    auto hw2 = rand_f32(n, 1002U, -1.0F, 1.0F);
    auto hg1 = rand_f32(n, 1003U, -0.5F, 0.5F);
    auto hg2 = rand_f32(n, 1004U, -0.5F, 0.5F);
    // Make row 17 in w1 and row 33 in w2 exact zero-grad unit rows to verify bit-exact skip guard.
    for (int r : {17, 255}) {
        double ssq = 0.0;
        for (int c = 0; c < kCols; ++c) {
            const Sz idx = static_cast<Sz>(r) * static_cast<Sz>(kCols) + static_cast<Sz>(c);
            hg1[idx] = 0.0F;
            ssq += static_cast<double>(hw1[idx]) * static_cast<double>(hw1[idx]);
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ssq));
        for (int c = 0; c < kCols; ++c) {
            hw1[static_cast<Sz>(r) * static_cast<Sz>(kCols) + static_cast<Sz>(c)] *= inv;
        }
    }
    for (int c = 0; c < kCols; ++c) {
        hg2[static_cast<Sz>(33) * static_cast<Sz>(kCols) + static_cast<Sz>(c)] = 0.0F;
    }

    DevBuf<float> d_w1_ref(n), d_w2_ref(n), d_w1_h(n), d_w2_h(n), d_g1(n), d_g2(n);
    DevBuf<Bf16> d_b1_ref(n), d_b2_ref(n), d_b1_h(n), d_b2_h(n);
    DevBuf<std::uint32_t> d_nf(1U);
    d_w1_ref.upload(hw1);
    d_w1_h.upload(hw1);
    d_w2_ref.upload(hw2);
    d_w2_h.upload(hw2);
    d_b1_ref.upload(to_bf16(hw1));
    d_b1_h.upload(to_bf16(hw1));
    d_b2_ref.upload(to_bf16(hw2));
    d_b2_h.upload(to_bf16(hw2));
    d_g1.upload(hg1);
    d_g2.upload(hg2);
    d_nf.zero();

    const vk::SimBaV2WeightProjConfig scfg{kRows, kCols, 1e-6F};
    vk::launch_v71_simbav2_weight_l2_proj(
        scfg,
        {d_w1_ref.ptr, d_b1_ref.ptr, d_nf.ptr, d_g1.ptr},
        nullptr
    );
    vk::launch_v71_simbav2_weight_l2_proj(
        scfg,
        {d_w2_ref.ptr, d_b2_ref.ptr, d_nf.ptr, d_g2.ptr},
        nullptr
    );

    const vk::SimBaV2DualProjConfig dcfg{kRows, kCols, 1e-6F};
    const vk::SimBaV2DualProjViews
        dv{d_w1_h.ptr, d_b1_h.ptr, d_g1.ptr, d_w2_h.ptr, d_b2_h.ptr, d_g2.ptr, d_nf.ptr};
    EXPECT_TRUE(vk::try_launch_v71_simbav2_weight_l2_proj_dual_h100(dcfg, dv, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "simbav2 dual sync");

    EXPECT_LE(max_abs_diff(d_w1_ref.download(), d_w1_h.download()), 1e-6F);
    EXPECT_LE(max_abs_diff(d_w2_ref.download(), d_w2_h.download()), 1e-6F);
    EXPECT_LE(max_bf16_ulp_diff(d_b1_ref.download(), d_b1_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_b2_ref.download(), d_b2_h.download()), 1U);
}

}  // namespace
