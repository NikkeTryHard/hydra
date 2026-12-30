#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gtest_v71_h100_common.cuh"
#include "hydra3/arena.hpp"
#include "hydra3/cublas_ctx.hpp"
#include "hydra3/v71/h100_ffn_evt.cuh"

namespace {

namespace vk = hydra3::v71::kernels;
using namespace hydra3::v71::test_h100;

TEST(V71H100Opt, CutlassFfnEvtParityAndAccum) {
    constexpr int kW = 512;
    constexpr int kF = 1408;
    constexpr float kInvSqrt2 = 0.70710678118654752440F;
    constexpr float kInvSqrt2Pi = 0.39894228040143267794F;
    hydra3::CublasLtContext cublas(32U * 1024U * 1024U);

    // Test both odd M-tiles (BT=312 -> exact B=8 gtest_v71_g4_wave6 shape) and even M-tiles
    // (BT=512).
    for (int bt : {312, 512}) {
        const Sz n_x = static_cast<Sz>(bt) * kW;
        const Sz n_w1 = static_cast<Sz>(kF) * kW;
        const Sz n_w2 = static_cast<Sz>(kW) * kF;
        const Sz n_h = static_cast<Sz>(bt) * kF;

        const auto h_x = to_bf16(rand_f32(n_x, static_cast<std::uint32_t>(2100 + bt), -0.5F, 0.5F));
        const auto h_w1 =
            to_bf16(rand_f32(n_w1, static_cast<std::uint32_t>(2101 + bt), -0.15F, 0.15F));
        const auto h_b1 = rand_f32(kF, static_cast<std::uint32_t>(2102 + bt), -0.3F, 0.3F);
        const auto h_dout =
            to_bf16(rand_f32(n_x, static_cast<std::uint32_t>(2103 + bt), -0.5F, 0.5F));
        const auto h_w2 =
            to_bf16(rand_f32(n_w2, static_cast<std::uint32_t>(2104 + bt), -0.15F, 0.15F));

        DevBuf<Bf16> d_x(n_x), d_w1(n_w1), d_pre(n_h), d_act_tr(n_h), d_act_rn(n_h);
        DevBuf<Bf16> d_dout(n_x), d_w2(n_w2), d_dpre(n_h);
        DevBuf<float> d_b1(kF), d_db1(kF);
        d_x.upload(h_x);
        d_w1.upload(h_w1);
        d_b1.upload(h_b1);
        d_dout.upload(h_dout);
        d_w2.upload(h_w2);

        const vk::H100Ff0GeluEvtArgs
            ff0_tr{bt, kF, kW, d_x.ptr, d_w1.ptr, d_b1.ptr, d_pre.ptr, d_act_tr.ptr};
        if (!vk::try_launch_v71_ff0_fwd_bias_gelu_h100(ff0_tr, nullptr)) {
            GTEST_SKIP() << "CUTLASS sm_90a FFN EVT unavailable on this build/device";
        }
        const vk::H100Ff0GeluEvtArgs
            ff0_rn{bt, kF, kW, d_x.ptr, d_w1.ptr, d_b1.ptr, nullptr, d_act_rn.ptr};
        ASSERT_TRUE(vk::try_launch_v71_ff0_fwd_bias_gelu_h100(ff0_rn, nullptr));

        // Seed db1 with a non-zero initial vector and run twice to verify accumulate_dbias (+=).
        const auto h_db1_init = rand_f32(kF, static_cast<std::uint32_t>(2105 + bt), -0.5F, 0.5F);
        d_db1.upload(h_db1_init);
        const vk::H100Ff2DgeluEvtArgs ff2_bwd{
            bt,
            kF,
            kW,
            d_dout.ptr,
            d_w2.ptr,
            d_pre.ptr,
            d_dpre.ptr,
            d_db1.ptr,
            cublas.workspace(),
            cublas.workspace_bytes(),
            true
        };
        ASSERT_TRUE(vk::try_launch_v71_ff2_dx_dgelu_dbias_h100(ff2_bwd, nullptr));
        ASSERT_TRUE(vk::try_launch_v71_ff2_dx_dgelu_dbias_h100(ff2_bwd, nullptr));
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6b cutlass ffn evt sync");

        // 1. Runner vs Trainer bit-exact 0.0F parity when pre_bf16_out == nullptr.
        const auto out_act_tr = from_bf16(d_act_tr.download());
        const auto out_act_rn = from_bf16(d_act_rn.download());
        EXPECT_FLOAT_EQ(max_abs_diff(out_act_tr, out_act_rn), 0.0F);

        // 2. Compare against cuBLASLt + exact CPU GELU/dGELU reference.
        DevBuf<Bf16> d_ref_pre(n_h), d_ref_dh(n_h);
        cublas.linear_bf16(
            bt,
            kF,
            kW,
            d_x.ptr,
            d_w1.ptr,
            nullptr,
            d_ref_pre.ptr,
            hydra3::GemmEpilogue::Default,
            nullptr,
            nullptr
        );
        cublas.linear_bwd_dx_bf16(bt, kW, kF, d_dout.ptr, d_w2.ptr, d_ref_dh.ptr, false, nullptr);
        hydra3::cuda_check(cudaDeviceSynchronize(), "h6b cutlass ref cublas sync");

        const auto ref_pre_raw = from_bf16(d_ref_pre.download());
        const auto ref_dh = from_bf16(d_ref_dh.download());
        const auto out_pre = from_bf16(d_pre.download());
        const auto out_dpre = from_bf16(d_dpre.download());
        const auto out_db1 = d_db1.download();

        std::vector<float> ref_pre(n_h), ref_act(n_h), ref_dpre(n_h);
        std::vector<float> ref_db1 = h_db1_init;
        for (Sz r = 0U; r < static_cast<Sz>(bt); ++r) {
            for (Sz c = 0U; c < static_cast<Sz>(kF); ++c) {
                const Sz idx = r * kF + c;
                const float z = __bfloat162float(__float2bfloat16_rn(ref_pre_raw[idx] + h_b1[c]));
                ref_pre[idx] = z;
                const float cdf = 0.5F * (1.0F + std::erff(z * kInvSqrt2));
                const float pdf = kInvSqrt2Pi * std::expf(-0.5F * z * z);
                ref_act[idx] = z * cdf;
                const float dp = ref_dh[idx] * (cdf + z * pdf);
                ref_dpre[idx] = dp;
                ref_db1[c] += 2.0F * dp;
            }
        }
        EXPECT_LE(max_abs_diff(ref_pre, out_pre), 2.5e-2F);
        EXPECT_LE(max_abs_diff(ref_act, out_act_tr), 2.5e-2F);
        EXPECT_LE(max_abs_diff(ref_dpre, out_dpre), 3.0e-2F);
        EXPECT_LE(max_abs_diff(ref_db1, out_db1), 0.35F);
    }
}

}  // namespace
