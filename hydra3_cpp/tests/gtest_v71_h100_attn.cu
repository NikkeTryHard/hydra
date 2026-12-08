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
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace {

namespace vk = hydra3::v71::kernels;
using namespace hydra3::v71::test_h100;

TEST(V71H100Opt, AttnResFwdBwdParity) {
    constexpr int kRows = 156;
    constexpr int kW = 512;
    constexpr int kQ = 9;
    constexpr int kSrc = 3;
    const Sz n_bank = static_cast<Sz>(kQ) * static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_row = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_ar = static_cast<Sz>(kQ) * static_cast<Sz>(kRows) * static_cast<Sz>(kQ);
    const Sz n_mda = static_cast<Sz>(kQ) * static_cast<Sz>(kRows);
    const Sz n_coeff = static_cast<Sz>(kQ - kSrc) * static_cast<Sz>(kRows);

    DevBuf<Bf16> d_vb(n_bank), d_dyb(n_bank), d_px(n_row);
    DevBuf<Bf16> d_x_ref(n_row), d_ln_ref(n_row), d_x_h(n_row), d_ln_h(n_row);
    DevBuf<Bf16> d_dx_ref(n_row), d_dx_h(n_row), d_cf_ref(n_coeff), d_cf_h(n_coeff);
    DevBuf<float> d_qs(static_cast<Sz>(kQ) * static_cast<Sz>(kW)), d_g(kW);
    DevBuf<float> d_a_ref(static_cast<Sz>(kRows) * static_cast<Sz>(kQ)),
        d_r_ref(static_cast<Sz>(kRows) * static_cast<Sz>(kQ));
    DevBuf<float> d_a_h(static_cast<Sz>(kRows) * static_cast<Sz>(kQ)),
        d_r_h(static_cast<Sz>(kRows) * static_cast<Sz>(kQ));
    DevBuf<float> d_lrs_ref(kRows), d_lrs_h(kRows);
    DevBuf<float> d_ab(n_ar), d_rb(n_ar), d_mda(n_mda), d_dg_ref(kW), d_dg_h(kW);

    d_vb.upload(to_bf16(rand_f32(n_bank, 401U, -1.0F, 1.0F)));
    d_dyb.upload(to_bf16(rand_f32(n_bank, 402U, -0.5F, 0.5F)));
    d_px.upload(to_bf16(rand_f32(n_row, 403U, -1.0F, 1.0F)));
    d_qs.upload(rand_f32(static_cast<Sz>(kQ) * static_cast<Sz>(kW), 404U, -0.5F, 0.5F));
    d_g.upload(rand_f32(kW, 405U, 0.5F, 1.5F));
    d_ab.upload(rand_f32(n_ar, 406U, 0.05F, 0.3F));
    d_rb.upload(rand_f32(n_ar, 407U, 0.5F, 1.5F));
    d_mda.upload(rand_f32(n_mda, 408U, -0.5F, 0.5F));
    d_dg_ref.zero();
    d_dg_h.zero();

    const vk::SublayerAttnResConfig fcfg{kRows, kW, kQ, kQ, 1e-6F};
    vk::AttnResRmsNormBf16G4FwdViews fv_ref{};
    fv_ref.v_bank_bf16 = d_vb.ptr;
    fv_ref.query = d_qs.ptr;
    fv_ref.norm_gamma = d_g.ptr;
    fv_ref.x_in_bf16_out = d_x_ref.ptr;
    fv_ref.ln_bf16_out = d_ln_ref.ptr;
    fv_ref.ln_rstd_out = d_lrs_ref.ptr;
    fv_ref.alpha_out = d_a_ref.ptr;
    fv_ref.rstd_out = d_r_ref.ptr;
    vk::launch_v71_attnres_rmsnorm_fwd_bf16_g4(fcfg, fv_ref, nullptr);

    vk::AttnResRmsNormBf16G4FwdViews fv_h = fv_ref;
    fv_h.x_in_bf16_out = d_x_h.ptr;
    fv_h.ln_bf16_out = d_ln_h.ptr;
    fv_h.ln_rstd_out = d_lrs_h.ptr;
    fv_h.alpha_out = d_a_h.ptr;
    fv_h.rstd_out = d_r_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(fcfg, fv_h, 2, nullptr));

    vk::AttnResPullPostNormBf16G4BwdViews bv_ref{};
    bv_ref.v_bank_bf16 = d_vb.ptr;
    bv_ref.queries = d_qs.ptr;
    bv_ref.dy_bank_bf16 = d_dyb.ptr;
    bv_ref.alpha_bank = d_ab.ptr;
    bv_ref.rstd_bank = d_rb.ptr;
    bv_ref.mean_da_bank = d_mda.ptr;
    bv_ref.src_index = kSrc;
    bv_ref.total_queries = kQ;
    bv_ref.post_gamma = d_g.ptr;
    bv_ref.dx_bf16_out = d_dx_ref.ptr;
    bv_ref.dgamma_post = d_dg_ref.ptr;
    bv_ref.post_x_bf16_in = d_px.ptr;
    bv_ref.coeff_bf16_out = d_cf_ref.ptr;
    vk::launch_v71_attnres_pull_postnorm_bwd_bf16_g4(fcfg, bv_ref, nullptr);

    vk::AttnResPullPostNormBf16G4BwdViews bv_h = bv_ref;
    bv_h.dx_bf16_out = d_dx_h.ptr;
    bv_h.dgamma_post = d_dg_h.ptr;
    bv_h.coeff_bf16_out = d_cf_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(fcfg, bv_h, kQ, 2, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "attnres sync");

    EXPECT_LE(max_bf16_ulp_diff(d_x_ref.download(), d_x_h.download()), 1U);
    EXPECT_LE(max_bf16_ulp_diff(d_ln_ref.download(), d_ln_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_a_ref.download(), d_a_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_r_ref.download(), d_r_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_lrs_ref.download(), d_lrs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dx_ref.download()), from_bf16(d_dx_h.download())), 1e-3F);
    EXPECT_LE(max_bf16_ulp_diff(d_cf_ref.download(), d_cf_h.download()), 1U);
    EXPECT_LE(max_abs_diff(d_dg_ref.download(), d_dg_h.download()), 5e-3F);
}

TEST(V71H100Opt, AttnG1TcFwdBwdParity) {
    constexpr int kB = 8;
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    const Sz n_qk = static_cast<Sz>(kB) * static_cast<Sz>(kS) * static_cast<Sz>(kW);
    const Sz n_qgkv = 4U * n_qk;
    const Sz n_lse = static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kS);

    DevBuf<Bf16> d_q(n_qk), d_k(n_qk), d_qgkv(n_qgkv), d_do(n_qk);
    DevBuf<Bf16> d_og_ref(n_qk), d_raw_ref(n_qk), d_og_h(n_qk), d_raw_h(n_qk);
    DevBuf<Bf16> d_dq_ref(n_qk), d_dk_ref(n_qk), d_dgv_ref(n_qgkv);
    DevBuf<Bf16> d_dq_h(n_qk), d_dk_h(n_qk), d_dgv_h(n_qgkv);
    DevBuf<float> d_lse_ref(n_lse), d_lse_h(n_lse), d_st_ref(kH * 4), d_st_h(kH * 4);

    d_q.upload(to_bf16(rand_f32(n_qk, 501U, -1.0F, 1.0F)));
    d_k.upload(to_bf16(rand_f32(n_qk, 502U, -1.0F, 1.0F)));
    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 503U, -1.0F, 1.0F)));
    d_do.upload(to_bf16(rand_f32(n_qk, 504U, -0.5F, 0.5F)));
    d_dgv_ref.zero();
    d_dgv_h.zero();
    d_st_ref.zero();
    d_st_h.zero();

    const vk::AttnG1Config cfg{kB, kS, kH, kD, true};
    vk::AttnG1TcG4FwdViews fv_ref{};
    fv_ref.q_norm_bf16 = d_q.ptr;
    fv_ref.k_norm_bf16 = d_k.ptr;
    fv_ref.qgkv_bf16 = d_qgkv.ptr;
    fv_ref.out_gated_bf16 = d_og_ref.ptr;
    fv_ref.lse_out = d_lse_ref.ptr;
    fv_ref.attn_raw_bf16_out = d_raw_ref.ptr;
    fv_ref.g1_head_stats = d_st_ref.ptr;
    vk::launch_v71_attn_g1_fwd_tc_g4(cfg, fv_ref, nullptr);

    vk::AttnG1TcG4FwdViews fv_h = fv_ref;
    fv_h.out_gated_bf16 = d_og_h.ptr;
    fv_h.lse_out = d_lse_h.ptr;
    fv_h.attn_raw_bf16_out = d_raw_h.ptr;
    fv_h.g1_head_stats = d_st_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fwd_tc_h100(cfg, fv_h, nullptr));

    vk::AttnG1TcG4BwdViews bv_ref{};
    bv_ref.q_norm_bf16 = d_q.ptr;
    bv_ref.k_norm_bf16 = d_k.ptr;
    bv_ref.qgkv_bf16 = d_qgkv.ptr;
    bv_ref.attn_raw_bf16 = d_raw_ref.ptr;
    bv_ref.lse = d_lse_ref.ptr;
    bv_ref.d_out_gated_bf16 = d_do.ptr;
    bv_ref.dq_norm_bf16 = d_dq_ref.ptr;
    bv_ref.dk_norm_bf16 = d_dk_ref.ptr;
    bv_ref.dqgkv_gv_bf16_out = d_dgv_ref.ptr;
    vk::launch_v71_attn_g1_bwd_tc_g4(cfg, bv_ref, nullptr);

    vk::AttnG1TcG4BwdViews bv_h = bv_ref;
    bv_h.attn_raw_bf16 = d_raw_h.ptr;
    bv_h.lse = d_lse_h.ptr;
    bv_h.dq_norm_bf16 = d_dq_h.ptr;
    bv_h.dk_norm_bf16 = d_dk_h.ptr;
    bv_h.dqgkv_gv_bf16_out = d_dgv_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_bwd_tc_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "attn g1 sync");

    EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_h.download()), 1e-4F);
    EXPECT_LE(max_abs_diff(from_bf16(d_raw_ref.download()), from_bf16(d_raw_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_og_ref.download()), from_bf16(d_og_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(d_st_ref.download(), d_st_h.download()), 1e-2F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dq_ref.download()), from_bf16(d_dq_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dk_ref.download()), from_bf16(d_dk_h.download())), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_dgv_ref.download()), from_bf16(d_dgv_h.download())), 2e-3F);
}

TEST(V71H100Opt, FusedQkAttnG1FwdBwdParity) {
    constexpr int kB = 8;
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    constexpr int kRows = kB * kS;
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_qgkv = 4U * n_qk;
    const Sz n_lse = static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kS);
    const Sz n_rs = static_cast<Sz>(kRows) * static_cast<Sz>(kH);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_do(n_qk);
    DevBuf<Bf16> d_qn_ref(n_qk), d_kn_ref(n_qk);
    DevBuf<Bf16> d_og_ref(n_qk), d_raw_ref(n_qk), d_og_h(n_qk), d_raw_h(n_qk);
    DevBuf<Bf16> d_dq_ref(n_qk), d_dk_ref(n_qk), d_dqgkv_ref(n_qgkv), d_dqgkv_h(n_qgkv);
    DevBuf<float> d_qg(kW), d_kg(kW);
    DevBuf<float> d_qrs_ref(n_rs), d_krs_ref(n_rs), d_qrs_h(n_rs), d_krs_h(n_rs);
    DevBuf<float> d_lse_ref(n_lse), d_lse_h(n_lse);
    DevBuf<float> d_st_ref(kH * 4), d_st_h(kH * 4);
    DevBuf<float> d_dqg_ref(kW), d_dkg_ref(kW), d_dqg_h(kW), d_dkg_h(kW);

    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 851U, -1.2F, 1.2F)));
    d_do.upload(to_bf16(rand_f32(n_qk, 852U, -0.5F, 0.5F)));
    d_qg.upload(rand_f32(kW, 853U, 0.6F, 1.4F));
    d_kg.upload(rand_f32(kW, 854U, 0.6F, 1.4F));
    d_dqgkv_ref.zero();
    d_dqgkv_h.zero();
    d_st_ref.zero();
    d_st_h.zero();
    d_dqg_ref.zero();
    d_dkg_ref.zero();
    d_dqg_h.zero();
    d_dkg_h.zero();

    // Unfused G4 reference: QK-RMSNorm fwd -> FlashAttn-G1 fwd -> FlashAttn-G1 bwd -> QK-RMSNorm
    // bwd.
    const vk::QkRmsNormConfig qk_cfg{kRows, kH, kD, 4 * kW, 1e-6F};
    vk::QkRmsNormBf16G4FwdViews qkf_ref{};
    qkf_ref.qgkv_bf16 = d_qgkv.ptr;
    qkf_ref.q_gamma = d_qg.ptr;
    qkf_ref.k_gamma = d_kg.ptr;
    qkf_ref.q_norm_bf16 = d_qn_ref.ptr;
    qkf_ref.k_norm_bf16 = d_kn_ref.ptr;
    qkf_ref.q_rstd = d_qrs_ref.ptr;
    qkf_ref.k_rstd = d_krs_ref.ptr;
    vk::launch_v71_qk_rmsnorm_fwd_bf16_g4(qk_cfg, qkf_ref, nullptr);

    const vk::AttnG1Config att_cfg{kB, kS, kH, kD, true};
    vk::AttnG1TcG4FwdViews af_ref{};
    af_ref.q_norm_bf16 = d_qn_ref.ptr;
    af_ref.k_norm_bf16 = d_kn_ref.ptr;
    af_ref.qgkv_bf16 = d_qgkv.ptr;
    af_ref.out_gated_bf16 = d_og_ref.ptr;
    af_ref.lse_out = d_lse_ref.ptr;
    af_ref.attn_raw_bf16_out = d_raw_ref.ptr;
    af_ref.g1_head_stats = d_st_ref.ptr;
    vk::launch_v71_attn_g1_fwd_tc_g4(att_cfg, af_ref, nullptr);

    vk::AttnG1TcG4BwdViews ab_ref{};
    ab_ref.q_norm_bf16 = d_qn_ref.ptr;
    ab_ref.k_norm_bf16 = d_kn_ref.ptr;
    ab_ref.qgkv_bf16 = d_qgkv.ptr;
    ab_ref.attn_raw_bf16 = d_raw_ref.ptr;
    ab_ref.lse = d_lse_ref.ptr;
    ab_ref.d_out_gated_bf16 = d_do.ptr;
    ab_ref.dq_norm_bf16 = d_dq_ref.ptr;
    ab_ref.dk_norm_bf16 = d_dk_ref.ptr;
    ab_ref.dqgkv_gv_bf16_out = d_dqgkv_ref.ptr;
    vk::launch_v71_attn_g1_bwd_tc_g4(att_cfg, ab_ref, nullptr);

    vk::QkRmsNormBf16G4BwdViews qkb_ref{};
    qkb_ref.qgkv_bf16 = d_qgkv.ptr;
    qkb_ref.q_gamma = d_qg.ptr;
    qkb_ref.k_gamma = d_kg.ptr;
    qkb_ref.q_rstd = d_qrs_ref.ptr;
    qkb_ref.k_rstd = d_krs_ref.ptr;
    qkb_ref.dq_norm_bf16 = d_dq_ref.ptr;
    qkb_ref.dk_norm_bf16 = d_dk_ref.ptr;
    qkb_ref.dqgkv_bf16_out = d_dqgkv_ref.ptr;
    qkb_ref.dq_gamma = d_dqg_ref.ptr;
    qkb_ref.dk_gamma = d_dkg_ref.ptr;
    vk::launch_v71_qk_rmsnorm_bwd_bf16_g4(qk_cfg, qkb_ref, nullptr);

    // Hopper fused QK-RMSNorm + FlashAttn-G1 forward & backward.
    const vk::AttnG1FusedQkConfig fcfg{kB, kS, kH, kD, 0.125F, 1e-6F, true};
    vk::AttnG1FusedQkFwdViews ff_h{};
    ff_h.qgkv_bf16 = d_qgkv.ptr;
    ff_h.q_gamma = d_qg.ptr;
    ff_h.k_gamma = d_kg.ptr;
    ff_h.out_gated_bf16 = d_og_h.ptr;
    ff_h.attn_raw_bf16_out = d_raw_h.ptr;
    ff_h.lse_out = d_lse_h.ptr;
    ff_h.q_rstd_out = d_qrs_h.ptr;
    ff_h.k_rstd_out = d_krs_h.ptr;
    ff_h.g1_head_stats = d_st_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_fwd_h100(fcfg, ff_h, nullptr));

    vk::AttnG1FusedQkBwdViews fb_h{};
    fb_h.qgkv_bf16 = d_qgkv.ptr;
    fb_h.attn_raw_bf16 = d_raw_h.ptr;
    fb_h.d_out_gated_bf16 = d_do.ptr;
    fb_h.q_gamma = d_qg.ptr;
    fb_h.k_gamma = d_kg.ptr;
    fb_h.q_rstd = d_qrs_h.ptr;
    fb_h.k_rstd = d_krs_h.ptr;
    fb_h.lse = d_lse_h.ptr;
    fb_h.dqgkv_bf16_out = d_dqgkv_h.ptr;
    fb_h.dq_gamma_out = d_dqg_h.ptr;
    fb_h.dk_gamma_out = d_dkg_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(fcfg, fb_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "fused qk attn sync");

    EXPECT_LE(max_abs_diff(d_qrs_ref.download(), d_qrs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_krs_ref.download(), d_krs_h.download()), 1e-5F);
    EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_h.download()), 2e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_raw_ref.download()), from_bf16(d_raw_h.download())), 8e-3F);
    EXPECT_LE(max_abs_diff(from_bf16(d_og_ref.download()), from_bf16(d_og_h.download())), 8e-3F);
    EXPECT_LE(max_abs_diff(d_st_ref.download(), d_st_h.download()), 2e-2F);
    EXPECT_LE(
        max_abs_diff(from_bf16(d_dqgkv_ref.download()), from_bf16(d_dqgkv_h.download())),
        1.5e-2F
    );
    EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_h.download()), 2e-2F);
    EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_h.download()), 2e-2F);
}

TEST(V71H100Opt, AttnResDqTcParityAndNoOobOverwrite) {
    constexpr int kRows = 234;  // intentionally non-multiple of 32 to exercise BK tail
    constexpr int kW = 512;
    constexpr int kCanaryRows = 2;
    constexpr float kCanaryVal = -9876.5F;
    const Sz n_v = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    DevBuf<Bf16> d_v(n_v);
    d_v.upload(to_bf16(rand_f32(n_v, 901U, -1.0F, 1.0F)));

    for (const int ndq : {1, 4, 7, 13, 16}) {
        const Sz n_coeff = static_cast<Sz>(ndq) * static_cast<Sz>(kRows);
        const Sz n_dq = static_cast<Sz>(ndq) * static_cast<Sz>(kW);
        const Sz n_dq_guard = static_cast<Sz>(ndq + kCanaryRows) * static_cast<Sz>(kW);

        DevBuf<Bf16> d_coeff(n_coeff);
        DevBuf<float> d_dq_ref(n_dq_guard), d_dq_h(n_dq_guard);
        d_coeff.upload(
            to_bf16(rand_f32(n_coeff, 910U + static_cast<std::uint32_t>(ndq), -1.0F, 1.0F))
        );
        auto h_init = rand_f32(n_dq_guard, 950U + static_cast<std::uint32_t>(ndq), -0.5F, 0.5F);
        for (Sz i = n_dq; i < n_dq_guard; ++i) {
            h_init[i] = kCanaryVal;
        }
        d_dq_ref.upload(h_init);
        d_dq_h.upload(h_init);

        const vk::SublayerAttnResConfig cfg{kRows, kW, 17, 17, 1e-6F};
        const vk::AttnResDqBf16G4Views v_ref{d_coeff.ptr, d_v.ptr, d_dq_ref.ptr, ndq};
        const vk::AttnResDqBf16G4Views v_h{d_coeff.ptr, d_v.ptr, d_dq_h.ptr, ndq};
        vk::launch_v71_attnres_dq_bf16_g4(cfg, v_ref, nullptr);
        EXPECT_TRUE(vk::try_launch_v71_attnres_dq_bf16_h100(cfg, v_h, nullptr)) << "ndq=" << ndq;
        hydra3::cuda_check(cudaDeviceSynchronize(), "attnres dq sync");

        const auto out_ref = d_dq_ref.download();
        const auto out_h = d_dq_h.download();
        float mx = 0.0F;
        for (Sz i = 0U; i < n_dq; ++i) {
            mx = std::max(mx, std::fabs(out_ref[i] - out_h[i]));
        }
        EXPECT_LE(mx, 2e-2F) << "ndq=" << ndq;
        // Guard canary rows immediately past [ndq, kW] must remain untouched!
        for (Sz i = n_dq; i < n_dq_guard; ++i) {
            EXPECT_FLOAT_EQ(out_h[i], kCanaryVal) << "OOB overwrite ndq=" << ndq << " idx=" << i;
        }
    }
}

TEST(V71H100Opt, FusedQkAttnG1RecomputeAttnRawParity) {
    constexpr int kB = 8;
    constexpr int kS = 39;
    constexpr int kH = 8;
    constexpr int kD = 64;
    constexpr int kW = kH * kD;
    constexpr int kRows = kB * kS;
    const Sz n_qk = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz n_qgkv = 4U * n_qk;
    const Sz n_lse = static_cast<Sz>(kB) * static_cast<Sz>(kH) * static_cast<Sz>(kS);
    const Sz n_rs = static_cast<Sz>(kRows) * static_cast<Sz>(kH);

    DevBuf<Bf16> d_qgkv(n_qgkv), d_do(n_qk);
    DevBuf<Bf16> d_og_ref(n_qk), d_raw_ref(n_qk), d_og_h(n_qk);
    DevBuf<Bf16> d_dqgkv_ref(n_qgkv), d_dqgkv_h(n_qgkv);
    DevBuf<float> d_qg(kW), d_kg(kW);
    DevBuf<float> d_qrs_ref(n_rs), d_krs_ref(n_rs), d_qrs_h(n_rs), d_krs_h(n_rs);
    DevBuf<float> d_lse_ref(n_lse), d_lse_h(n_lse);
    DevBuf<float> d_dqg_ref(kW), d_dkg_ref(kW), d_dqg_h(kW), d_dkg_h(kW);

    d_qgkv.upload(to_bf16(rand_f32(n_qgkv, 1401U, -1.2F, 1.2F)));
    d_do.upload(to_bf16(rand_f32(n_qk, 1402U, -0.5F, 0.5F)));
    d_qg.upload(rand_f32(kW, 1403U, 0.6F, 1.4F));
    d_kg.upload(rand_f32(kW, 1404U, 0.6F, 1.4F));
    d_dqgkv_ref.zero();
    d_dqgkv_h.zero();
    d_dqg_ref.zero();
    d_dkg_ref.zero();
    d_dqg_h.zero();
    d_dkg_h.zero();

    const vk::AttnG1FusedQkConfig cfg{kB, kS, kH, kD, 0.125F, 1e-6F, false};
    vk::AttnG1FusedQkFwdViews fv_ref{};
    fv_ref.qgkv_bf16 = d_qgkv.ptr;
    fv_ref.q_gamma = d_qg.ptr;
    fv_ref.k_gamma = d_kg.ptr;
    fv_ref.out_gated_bf16 = d_og_ref.ptr;
    fv_ref.attn_raw_bf16_out = d_raw_ref.ptr;
    fv_ref.lse_out = d_lse_ref.ptr;
    fv_ref.q_rstd_out = d_qrs_ref.ptr;
    fv_ref.k_rstd_out = d_krs_ref.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_fwd_h100(cfg, fv_ref, nullptr));

    vk::AttnG1FusedQkBwdViews bv_ref{};
    bv_ref.qgkv_bf16 = d_qgkv.ptr;
    bv_ref.attn_raw_bf16 = d_raw_ref.ptr;
    bv_ref.d_out_gated_bf16 = d_do.ptr;
    bv_ref.q_gamma = d_qg.ptr;
    bv_ref.k_gamma = d_kg.ptr;
    bv_ref.q_rstd = d_qrs_ref.ptr;
    bv_ref.k_rstd = d_krs_ref.ptr;
    bv_ref.lse = d_lse_ref.ptr;
    bv_ref.dqgkv_bf16_out = d_dqgkv_ref.ptr;
    bv_ref.dq_gamma_out = d_dqg_ref.ptr;
    bv_ref.dk_gamma_out = d_dkg_ref.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(cfg, bv_ref, nullptr));

    // DF1b zero-HBM recomputed attn_raw = P @ V path (attn_raw_bf16_out = nullptr, attn_raw_bf16 =
    // nullptr)
    vk::AttnG1FusedQkFwdViews fv_h = fv_ref;
    fv_h.out_gated_bf16 = d_og_h.ptr;
    fv_h.attn_raw_bf16_out = nullptr;
    fv_h.lse_out = d_lse_h.ptr;
    fv_h.q_rstd_out = d_qrs_h.ptr;
    fv_h.k_rstd_out = d_krs_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_fwd_h100(cfg, fv_h, nullptr));

    vk::AttnG1FusedQkBwdViews bv_h = bv_ref;
    bv_h.attn_raw_bf16 = nullptr;
    bv_h.q_rstd = d_qrs_h.ptr;
    bv_h.k_rstd = d_krs_h.ptr;
    bv_h.lse = d_lse_h.ptr;
    bv_h.dqgkv_bf16_out = d_dqgkv_h.ptr;
    bv_h.dq_gamma_out = d_dqg_h.ptr;
    bv_h.dk_gamma_out = d_dkg_h.ptr;
    EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(cfg, bv_h, nullptr));
    hydra3::cuda_check(cudaDeviceSynchronize(), "df1b recompute sync");

    EXPECT_EQ(max_bf16_ulp_diff(d_og_ref.download(), d_og_h.download()), 0U);
    EXPECT_LE(max_abs_diff(d_lse_ref.download(), d_lse_h.download()), 1e-6F);
    EXPECT_LE(
        max_abs_diff(from_bf16(d_dqgkv_ref.download()), from_bf16(d_dqgkv_h.download())),
        1.5e-2F
    );
    EXPECT_LE(max_abs_diff(d_dqg_ref.download(), d_dqg_h.download()), 2e-2F);
    EXPECT_LE(max_abs_diff(d_dkg_ref.download(), d_dkg_h.download()), 2e-2F);

    // Wave H6 dynamic work-stealing (2 consecutive calls proving self-reset + bit-exact dqgkv)
    DevBuf<std::uint32_t> d_wctr(static_cast<Sz>(2 * kH));
    d_wctr.zero();
    DevBuf<__nv_bfloat16> d_dqgkv_ws(n_qgkv);
    DevBuf<float> d_dqg_ws(kW), d_dkg_ws(kW);
    for (int rep = 0; rep < 2; ++rep) {
        d_dqgkv_ws.zero();
        d_dqg_ws.zero();
        d_dkg_ws.zero();
        vk::AttnG1FusedQkBwdViews bv_ws = bv_h;
        bv_ws.dqgkv_bf16_out = d_dqgkv_ws.ptr;
        bv_ws.dq_gamma_out = d_dqg_ws.ptr;
        bv_ws.dk_gamma_out = d_dkg_ws.ptr;
        bv_ws.work_ctr = d_wctr.ptr;
        EXPECT_TRUE(vk::try_launch_v71_attn_g1_fused_qk_bwd_h100(cfg, bv_ws, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "ws fused qk bwd sync");
        EXPECT_EQ(max_bf16_ulp_diff(d_dqgkv_h.download(), d_dqgkv_ws.download()), 0U)
            << "rep=" << rep;
        EXPECT_LE(max_abs_diff(d_dqg_h.download(), d_dqg_ws.download()), 1e-4F) << "rep=" << rep;
        EXPECT_LE(max_abs_diff(d_dkg_h.download(), d_dkg_ws.download()), 1e-4F) << "rep=" << rep;
        const auto wctr_h = d_wctr.download();
        for (const std::uint32_t v : wctr_h) {
            EXPECT_EQ(v, 0U) << "work_ctr failed to self-reset on rep=" << rep;
        }
    }
}

}  // namespace
