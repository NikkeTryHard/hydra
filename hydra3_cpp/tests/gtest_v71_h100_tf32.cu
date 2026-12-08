#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest_v71_h100_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/device_profile.hpp"
#include "hydra3/v71/arch/h100_tf32.cuh"
#include "hydra3/v71/arch/h100_tf32_gemm.cuh"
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

TEST(V71H100Tf32, AttnResFwdPullPostNormAndDqParity) {
    constexpr int kRows = 195;
    constexpr int kW = 512;
    constexpr int kQ = 17;
    const Sz rw = static_cast<Sz>(kRows) * static_cast<Sz>(kW);
    const Sz q_rw = static_cast<Sz>(kQ) * rw;
    const Sz q_w = static_cast<Sz>(kQ) * static_cast<Sz>(kW);
    const Sz a_sz = static_cast<Sz>(kQ) * static_cast<Sz>(kRows) * static_cast<Sz>(kQ);
    const Sz mda_sz = static_cast<Sz>(kQ) * static_cast<Sz>(kRows);

    DevBuf<float> d_vbank(q_rw), d_queries(q_w), d_gamma(kW), d_dy_bank(q_rw), d_mda(mda_sz);
    DevBuf<float> d_alpha_ref(a_sz), d_rstd_ref(a_sz), d_alpha_h(a_sz);
    DevBuf<float> d_xin_ref(rw), d_ln_ref(rw), d_lnr_ref(kRows);
    DevBuf<float> d_xin_h(rw), d_ln_h(rw), d_lnr_h(kRows);

    d_vbank.upload(rand_f32(q_rw, 2301U, -1.5F, 1.5F));
    d_queries.upload(rand_f32(q_w, 2302U, -0.4F, 0.4F));
    d_gamma.upload(rand_f32(kW, 2303U, 0.5F, 1.5F));
    d_dy_bank.upload(rand_f32(q_rw, 2304U, -0.5F, 0.5F));
    d_mda.upload(rand_f32(mda_sz, 2305U, -0.3F, 0.3F));
    d_alpha_ref.zero();
    d_rstd_ref.zero();
    d_alpha_h.zero();

    for (int qi = 0; qi < kQ; ++qi) {
        const vk::SublayerAttnResConfig ac{kRows, kW, qi + 1, kQ, 1e-6F};
        const Sz a_off = static_cast<Sz>(qi) * static_cast<Sz>(kRows) * static_cast<Sz>(kQ);
        const float* q_ptr = d_queries.ptr + static_cast<Sz>(qi) * static_cast<Sz>(kW);
        vk::launch_v71_sublayer_attnres_fwd(
            ac,
            {d_vbank.ptr, q_ptr, d_xin_ref.ptr, d_alpha_ref.ptr + a_off, d_rstd_ref.ptr + a_off},
            nullptr
        );
        vk::launch_v71_rmsnorm_fwd(
            {kRows, kW, 1e-6F, false},
            {d_xin_ref.ptr, d_gamma.ptr, d_ln_ref.ptr, d_lnr_ref.ptr},
            nullptr
        );
        const vk::AttnResRmsNormF32H100Views hv{
            d_vbank.ptr,
            q_ptr,
            d_gamma.ptr,
            d_xin_h.ptr,
            d_ln_h.ptr,
            d_lnr_h.ptr,
            d_alpha_h.ptr + a_off,
            nullptr,
            true
        };
        ASSERT_TRUE(vk::try_launch_v71_attnres_rmsnorm_fwd_f32_h100(ac, hv, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "f32 attnres fwd sync");
        EXPECT_LE(max_abs_diff(d_xin_ref.download(), d_xin_h.download()), 1e-4F) << "qi=" << qi;
        EXPECT_LE(max_abs_diff(d_ln_ref.download(), d_ln_h.download()), 1e-4F) << "qi=" << qi;
        EXPECT_LE(max_abs_diff(d_lnr_ref.download(), d_lnr_h.download()), 1e-5F) << "qi=" << qi;
    }

    DevBuf<float> d_xpost(rw), d_gpost(kW), d_rpost(kRows), d_dv_ref(q_rw);
    DevBuf<float> d_dx_ref(rw), d_dg_ref(kW), d_dq_ref(q_w);
    DevBuf<float> d_dx_h(rw), d_dg_h(kW), d_dq_h(q_w), d_coeff(static_cast<Sz>(kQ) * kRows);
    d_xpost.upload(rand_f32(rw, 2306U, -1.5F, 1.5F));
    d_gpost.upload(rand_f32(kW, 2307U, 0.5F, 1.5F));
    vk::launch_v71_rmsnorm_fwd(
        {kRows, kW, 1e-6F, false},
        {d_xpost.ptr, d_gpost.ptr, d_ln_ref.ptr, d_rpost.ptr},
        nullptr
    );

    for (const int src_k : {0, 5, 16}) {
        d_dg_ref.zero();
        d_dg_h.zero();
        d_dq_ref.zero();
        d_dq_h.zero();
        d_dv_ref.zero();

        const vk::SublayerAttnResConfig ac{kRows, kW, kQ, kQ, 1e-6F};
        vk::SublayerAttnResBwdViews rv{
            d_vbank.ptr,
            d_queries.ptr,
            d_dy_bank.ptr,
            d_alpha_ref.ptr,
            d_rstd_ref.ptr,
            d_dv_ref.ptr,
            d_dq_ref.ptr
        };
        rv.src_index = src_k;
        rv.max_sources = kQ;
        rv.mean_da_bank = d_mda.ptr;
        vk::launch_v71_sublayer_attnres_pull_bwd(ac, rv, nullptr);
        vk::launch_v71_rmsnorm_bwd(
            {kRows, kW, 1e-6F, false},
            {d_xpost.ptr,
             d_gpost.ptr,
             d_rpost.ptr,
             d_dv_ref.ptr + static_cast<Sz>(src_k) * rw,
             d_dx_ref.ptr,
             d_dg_ref.ptr,
             nullptr},
            nullptr
        );

        const int q0 = (src_k > 0) ? src_k : 1;
        const int ndq = kQ - q0;
        const vk::AttnResPullPostNormF32H100Views pv{
            d_vbank.ptr,
            d_queries.ptr,
            d_dy_bank.ptr,
            d_alpha_h.ptr,
            d_mda.ptr,
            d_xpost.ptr,
            d_gpost.ptr,
            d_rpost.ptr,
            d_dx_h.ptr,
            d_dg_h.ptr,
            d_coeff.ptr,
            src_k,
            true
        };
        ASSERT_TRUE(vk::try_launch_v71_attnres_pull_postnorm_bwd_f32_h100(ac, pv, kQ, nullptr));
        const vk::AttnResDqF32H100Views dqv{
            d_coeff.ptr,
            d_vbank.ptr + static_cast<Sz>(src_k) * rw,
            d_dq_h.ptr + static_cast<Sz>(q0) * static_cast<Sz>(kW),
            ndq
        };
        ASSERT_TRUE(vk::try_launch_v71_attnres_dq_f32_h100(ac, dqv, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "f32 attnres bwd sync");

        EXPECT_LE(max_abs_diff(d_dx_ref.download(), d_dx_h.download()), 3e-4F) << "src_k=" << src_k;
        EXPECT_LE(max_abs_diff(d_dg_ref.download(), d_dg_h.download()), 1e-3F) << "src_k=" << src_k;
        EXPECT_LE(max_abs_diff(d_dq_ref.download(), d_dq_h.download()), 1e-3F) << "src_k=" << src_k;
    }
}

TEST(V71H100Tf32, CutlassWgmmaTf32GemmAndFfnEvtParity) {
    constexpr int kW = 256;
    constexpr int kF = 512;
    hydra3::CublasLtContext cublas(16U << 20U, false);
    const bool is_h100 = hydra3::query_device_profile().is_h100;

    for (const int kM : {312, 2496}) {
        const auto m_sz = static_cast<Sz>(kM);
        const auto w_sz = static_cast<Sz>(kW);
        const auto f_sz = static_cast<Sz>(kF);

        DevBuf<float> d_x(m_sz * w_sz), d_w1(f_sz * w_sz), d_b1(f_sz);
        DevBuf<float> d_w2(w_sz * f_sz), d_dout(m_sz * w_sz);
        DevBuf<float> d_y_ref(m_sz * f_sz), d_y_cut(m_sz * f_sz);
        DevBuf<float> d_pre_ref(m_sz * f_sz), d_pre_cut(m_sz * f_sz);
        DevBuf<float> d_act_ref(m_sz * f_sz), d_act_cut(m_sz * f_sz);
        DevBuf<float> d_dx_ref(m_sz * f_sz), d_dx_cut(m_sz * f_sz);
        DevBuf<float> d_dpre_ref(m_sz * f_sz), d_dpre_cut(m_sz * f_sz);
        DevBuf<float> d_db_ref(f_sz), d_db_cut(f_sz);
        DevBuf<float> d_dw_ref(f_sz * w_sz), d_dw_cut(f_sz * w_sz);

        d_x.upload(rand_f32(m_sz * w_sz, 3101U + static_cast<std::uint32_t>(kM), -0.5F, 0.5F));
        d_w1.upload(rand_f32(f_sz * w_sz, 3102U + static_cast<std::uint32_t>(kM), -0.25F, 0.25F));
        d_b1.upload(rand_f32(f_sz, 3103U + static_cast<std::uint32_t>(kM), -0.2F, 0.2F));
        d_w2.upload(rand_f32(w_sz * f_sz, 3104U + static_cast<std::uint32_t>(kM), -0.25F, 0.25F));
        d_dout.upload(rand_f32(m_sz * w_sz, 3105U + static_cast<std::uint32_t>(kM), -0.4F, 0.4F));
        const auto init_db = rand_f32(f_sz, 3106U, -0.1F, 0.1F);
        const auto init_dw = rand_f32(f_sz * w_sz, 3107U, -0.1F, 0.1F);
        d_db_ref.upload(init_db);
        d_db_cut.upload(init_db);
        d_dw_ref.upload(init_dw);
        d_dw_cut.upload(init_dw);

        const bool ok_tn = vk::try_launch_v71_tf32_gemm_tn_h100(
            {kM, kF, kW, d_x.ptr, d_w1.ptr, d_b1.ptr, d_y_cut.ptr, false, nullptr, 0U},
            nullptr
        );
        if (!is_h100) {
            EXPECT_FALSE(ok_tn);
            return;
        }
        ASSERT_TRUE(ok_tn) << "M=" << kM;

        // 1. TN (+ bias) vs cuBLASLt TF32
        const hydra3::GemmKey tn_key{
            kM,
            kF,
            kW,
            hydra3::GemmDtype::TF32,
            false,
            true,
            hydra3::GemmEpilogue::Bias,
            false
        };
        cublas.gemm(tn_key, d_x.ptr, d_w1.ptr, d_y_ref.ptr, d_b1.ptr, nullptr, nullptr);

        // 2. FF0 + bias + GELU EVT vs cuBLASLt TF32 + standalone GELU
        const hydra3::GemmKey ff0_key{
            kM,
            kF,
            kW,
            hydra3::GemmDtype::TF32,
            false,
            true,
            hydra3::GemmEpilogue::Default,
            false
        };
        cublas.gemm(ff0_key, d_x.ptr, d_w1.ptr, d_pre_ref.ptr, nullptr, nullptr, nullptr);
        vk::launch_v71_gelu_erff_fwd(
            {kM, kF, true},
            {d_pre_ref.ptr, d_b1.ptr, d_act_ref.ptr, d_pre_ref.ptr, nullptr, nullptr},
            nullptr
        );
        ASSERT_TRUE(
            vk::try_launch_v71_ff0_fwd_bias_gelu_tf32_h100(
                {kM, kF, kW, d_x.ptr, d_w1.ptr, d_b1.ptr, d_pre_cut.ptr, d_act_cut.ptr},
                nullptr
            )
        ) << "M="
          << kM;

        // 3. NN (dX) vs cuBLASLt TF32
        cublas.linear_bwd_dx_tf32(kM, kW, kF, d_dout.ptr, d_w2.ptr, d_dx_ref.ptr, false, nullptr);
        ASSERT_TRUE(
            vk::try_launch_v71_tf32_gemm_nn_h100(
                {kM,
                 kF,
                 kW,
                 d_dout.ptr,
                 d_w2.ptr,
                 nullptr,
                 d_dx_cut.ptr,
                 false,
                 cublas.workspace(),
                 cublas.workspace_bytes()},
                nullptr
            )
        ) << "M="
          << kM;

        // 4. FF2 dX + dGELU + dbias EVT vs cuBLASLt TF32 + standalone GELU bwd
        vk::launch_v71_gelu_erff_bwd(
            {kM, kF, false},
            {d_pre_ref.ptr, nullptr, d_dpre_ref.ptr, nullptr, d_dx_ref.ptr, d_db_ref.ptr},
            nullptr
        );
        ASSERT_TRUE(
            vk::try_launch_v71_ff2_dx_dgelu_dbias_tf32_h100(
                {kM,
                 kF,
                 kW,
                 d_dout.ptr,
                 d_w2.ptr,
                 d_pre_ref.ptr,
                 d_dpre_cut.ptr,
                 d_db_cut.ptr,
                 cublas.workspace(),
                 cublas.workspace_bytes(),
                 true},
                nullptr
            )
        ) << "M="
          << kM;

        // 5. NT (dW accumulate) vs cuBLASLt TF32
        cublas.linear_bwd_dw_tf32(kM, kF, kW, d_dpre_ref.ptr, d_x.ptr, d_dw_ref.ptr, true, nullptr);
        ASSERT_TRUE(
            vk::try_launch_v71_tf32_gemm_nt_h100(
                {kF, kW, kM, d_dpre_ref.ptr, d_x.ptr, nullptr, d_dw_cut.ptr, true, nullptr, 0U},
                nullptr
            )
        ) << "M="
          << kM;

        hydra3::cuda_check(cudaDeviceSynchronize(), "cutlass tf32 parity sync");
        EXPECT_LE(max_abs_diff(d_y_ref.download(), d_y_cut.download()), 2e-3F) << "TN M=" << kM;
        EXPECT_LE(max_abs_diff(d_pre_ref.download(), d_pre_cut.download()), 2e-3F)
            << "PRE M=" << kM;
        EXPECT_LE(max_abs_diff(d_act_ref.download(), d_act_cut.download()), 2e-3F)
            << "ACT M=" << kM;
        EXPECT_LE(max_abs_diff(d_dx_ref.download(), d_dx_cut.download()), 2e-3F) << "NN M=" << kM;
        EXPECT_LE(max_abs_diff(d_dpre_ref.download(), d_dpre_cut.download()), 2e-3F)
            << "DPRE M=" << kM;
        EXPECT_LE(max_abs_diff(d_db_ref.download(), d_db_cut.download()), 2e-2F) << "DB M=" << kM;
        EXPECT_LE(max_abs_diff(d_dw_ref.download(), d_dw_cut.download()), 5e-2F) << "NT M=" << kM;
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

TEST(V71H100Tf32, AttnResRmsNormFwdF32RowMajorRstdParity) {
    constexpr int kRows = 156;
    constexpr int kTotalQ = 17;
    constexpr float kEps = 1.0e-6F;
    for (const int w : {64, 512}) {
        for (const int nsrc : {1, 5, 17}) {
            const std::size_t w_sz = static_cast<std::size_t>(w);
            const std::size_t n_bank =
                static_cast<std::size_t>(nsrc) * static_cast<std::size_t>(kRows) * w_sz;
            const std::size_t n_rw = static_cast<std::size_t>(kRows) * w_sz;
            const std::size_t n_rq =
                static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kTotalQ);
            const auto seed = static_cast<std::uint32_t>(8100 + w + nsrc);
            const auto h_vb = rand_f32(n_bank, seed, -0.5F, 0.5F);
            const auto h_q = rand_f32(w_sz, seed + 1U, -0.4F, 0.4F);
            const auto h_g = rand_f32(w_sz, seed + 2U, 0.5F, 1.5F);

            DevBuf<float> d_vb(n_bank), d_q(w_sz), d_g(w_sz);
            d_vb.upload(h_vb);
            d_q.upload(h_q);
            d_g.upload(h_g);

            DevBuf<float> d_x_ref(n_rw), d_y_ref(n_rw), d_lnr_ref(kRows), d_a_ref(n_rq),
                d_r_ref(n_rq);
            DevBuf<float> d_x_h(n_rw), d_y_h(n_rw), d_lnr_h(kRows), d_a_h(n_rq), d_r_h(n_rq);
            d_a_ref.zero();
            d_r_ref.zero();
            d_a_h.zero();
            d_r_h.zero();

            const vk::SublayerAttnResConfig ac{kRows, w, nsrc, kTotalQ, kEps};
            vk::launch_v71_sublayer_attnres_fwd(
                ac,
                {d_vb.ptr, d_q.ptr, d_x_ref.ptr, d_a_ref.ptr, d_r_ref.ptr},
                nullptr
            );
            vk::launch_v71_rmsnorm_fwd(
                {kRows, w, kEps, false},
                {d_x_ref.ptr, d_g.ptr, d_y_ref.ptr, d_lnr_ref.ptr},
                nullptr
            );

            ASSERT_TRUE(
                vk::try_launch_v71_attnres_rmsnorm_fwd_f32_h100(
                    ac,
                    {d_vb.ptr,
                     d_q.ptr,
                     d_g.ptr,
                     d_x_h.ptr,
                     d_y_h.ptr,
                     d_lnr_h.ptr,
                     d_a_h.ptr,
                     d_r_h.ptr,
                     false},
                    nullptr
                )
            );
            hydra3::cuda_check(cudaDeviceSynchronize(), "attnres row-major rstd parity sync");
            EXPECT_LE(max_abs_diff(d_x_ref.download(), d_x_h.download()), 1e-5F)
                << "x w=" << w << " nsrc=" << nsrc;
            EXPECT_LE(max_abs_diff(d_y_ref.download(), d_y_h.download()), 1e-5F)
                << "y w=" << w << " nsrc=" << nsrc;
            EXPECT_LE(max_abs_diff(d_lnr_ref.download(), d_lnr_h.download()), 1e-5F)
                << "lnr w=" << w << " nsrc=" << nsrc;
            EXPECT_LE(max_abs_diff(d_a_ref.download(), d_a_h.download()), 1e-5F)
                << "a w=" << w << " nsrc=" << nsrc;
            EXPECT_LE(max_abs_diff(d_r_ref.download(), d_r_h.download()), 1e-5F)
                << "r w=" << w << " nsrc=" << nsrc;
        }
    }
}

TEST(V71H100Tf32, SgemmFp32H100ParityAndFusedGelu) {
    struct Shape {
        int m;
        int n;
        int k;
    };

    const std::array<Shape, 4> kShapes{
        {{1253, 512, 512}, {2496, 512, 512}, {2496, 1408, 512}, {2496, 512, 1408}}
    };
    hydra3::CublasLtContext cublas(32U * 1024U * 1024U, false);
    for (const Shape& s : kShapes) {
        const std::size_t ma = static_cast<std::size_t>(s.m) * static_cast<std::size_t>(s.k);
        const std::size_t mb = static_cast<std::size_t>(s.n) * static_cast<std::size_t>(s.k);
        const std::size_t mc = static_cast<std::size_t>(s.m) * static_cast<std::size_t>(s.n);
        const auto seed = static_cast<std::uint32_t>(9300 + s.m + s.n);
        const auto h_a = rand_f32(ma, seed, -0.35F, 0.35F);
        const auto h_b = rand_f32(mb, seed + 1U, -0.35F, 0.35F);
        const auto h_bias = rand_f32(static_cast<std::size_t>(s.n), seed + 2U, -0.25F, 0.25F);

        DevBuf<float> d_a(ma), d_b(mb), d_bias(static_cast<std::size_t>(s.n));
        d_a.upload(h_a);
        d_b.upload(h_b);
        d_bias.upload(h_bias);

        DevBuf<float> d_ref(mc), d_gelu_ref(mc), d_out(mc), d_pre(mc);

        // 1. Plain TN FP32 GEMM (no bias, no GELU).
        cublas.linear_fp32(
            s.m,
            s.n,
            s.k,
            d_a.ptr,
            d_b.ptr,
            nullptr,
            d_ref.ptr,
            hydra3::GemmEpilogue::Default,
            nullptr,
            nullptr
        );
        ASSERT_TRUE(
            vk::try_launch_v71_sgemm_tn_fp32_h100(
                {s.m, s.n, s.k, d_a.ptr, d_b.ptr, nullptr, d_out.ptr, nullptr},
                false,
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "sgemm plain sync");
        EXPECT_LE(max_abs_diff(d_ref.download(), d_out.download()), 3e-5F)
            << "plain " << s.m << "x" << s.n << "x" << s.k;

        // 2. Bias + exact-erff GELU + pre_out (train) & without pre_out (eval).
        cublas.linear_fp32(
            s.m,
            s.n,
            s.k,
            d_a.ptr,
            d_b.ptr,
            d_bias.ptr,
            d_ref.ptr,
            hydra3::GemmEpilogue::Bias,
            nullptr,
            nullptr
        );
        vk::launch_v71_gelu_erff_fwd(
            {s.m, s.n, false},
            {d_ref.ptr, nullptr, d_gelu_ref.ptr, nullptr, nullptr, nullptr},
            nullptr
        );
        ASSERT_TRUE(
            vk::try_launch_v71_sgemm_tn_fp32_h100(
                {s.m, s.n, s.k, d_a.ptr, d_b.ptr, d_bias.ptr, d_out.ptr, d_pre.ptr},
                true,
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "sgemm gelu+pre sync");
        EXPECT_LE(max_abs_diff(d_ref.download(), d_pre.download()), 3e-5F)
            << "pre " << s.m << "x" << s.n << "x" << s.k;
        EXPECT_LE(max_abs_diff(d_gelu_ref.download(), d_out.download()), 3e-5F)
            << "gelu_train " << s.m << "x" << s.n << "x" << s.k;

        d_out.zero();
        ASSERT_TRUE(
            vk::try_launch_v71_sgemm_tn_fp32_h100(
                {s.m, s.n, s.k, d_a.ptr, d_b.ptr, d_bias.ptr, d_out.ptr, nullptr},
                true,
                nullptr
            )
        );
        hydra3::cuda_check(cudaDeviceSynchronize(), "sgemm gelu eval sync");
        EXPECT_LE(max_abs_diff(d_gelu_ref.download(), d_out.download()), 3e-5F)
            << "gelu_eval " << s.m << "x" << s.n << "x" << s.k;
    }
}

}  // namespace
