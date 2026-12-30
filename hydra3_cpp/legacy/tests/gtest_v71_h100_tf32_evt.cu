#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>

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
