#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/kernels/v8_search_mbgfn.cuh"

namespace {

// Forces strong external references to every v8 launcher symbol without
// touching CUDA runtime state or executing any GPU kernel. This keeps all 52
// v8 __global__ kernels (42 dual-arch + 6 sm_120a + 4 sm_90a) resident in the
// fatbin for CPU-only `hydra3_v8_zero_spill` (`cuobjdump --dump-resource-usage`)
// verification while remaining 100% ISO C++23 `-Wpedantic -Werror` clean.
template <typename Fn>
bool is_linked_fn(Fn* fn) noexcept {
    Fn* volatile keep = fn;
    return keep != nullptr;
}

}  // namespace

TEST(V8KernelsLink, ArchDispatcherAndSlice1AttnSymbolsLinked) {
    namespace v8 = hydra3::kernels::v8;

    EXPECT_TRUE(is_linked_fn(&v8::query_v8_device_caps));

    // Slice 1: Graph-SmolDiff-G1 (5 dual-arch kernels).
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_smolgen_bias_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_smolgen_bias_bwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_graph_smoldiff_g1_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_graph_smoldiff_g1_bwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_qk_clip_scale));
}

TEST(V8KernelsLink, Slice2FfnMoeAndDualArchGemmSymbolsLinked) {
    namespace v8 = hydra3::kernels::v8;

    // Slice 2A portable launchers (11 dual-arch kernels).
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_block_attnres_rmsnorm_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_block_attnres_rmsnorm_bwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_swiglu_act_quant_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_swiglu_act_bwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_quant_row_ue8m0));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_quant_dual_row_col_ue8m0));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_transpose_fp8_w_128x128));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_fp8_gemm_fwd_or_dx));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_fp8_gemm_dw));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_det_phasemoe_route_gather));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_fp8_m_grouped_gemm));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_fp8_k_grouped_gemm_dw));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_det_phasemoe_combine_ramp_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_det_phasemoe_combine_ramp_bwd));

    // Slice 2A Blackwell sm_120a MXFP8 backend hooks (6 sm_120a kernels).
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_mxfp8_gemm_fwd_dx_sm120a));
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_mxfp8_m_grouped_gemm_sm120a));
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_mxfp8_gemm_dw_sm120a));
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_mxfp8_k_grouped_gemm_dw_sm120a));

    // Slice 2B Hopper sm_90a WGMMA backend hooks (4 sm_90a kernels).
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_fp8_gemm_1d2d_sm90a));
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_fp8_m_grouped_gemm_1d2d_sm90a));
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_fp8_gemm_1d1d_dw_sm90a));
    EXPECT_TRUE(is_linked_fn(&v8::detail::launch_v8_fp8_k_grouped_gemm_1d1d_dw_sm90a));
}

TEST(V8KernelsLink, Slice3BeliefCd1AndSlice4SearchMbgfnSymbolsLinked) {
    namespace v8 = hydra3::kernels::v8;

    // Slice 3: CD1 [4x37] Bregman-Dykstra + 4x4 Schur VJP (2 dual-arch kernels).
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_cd1_bregman_dykstra_4x37_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_cd1_schur_4x4_vjp_bwd));

    // Slice 4: SWAR-48B + 161/199 MB-GFN + Warp-Slab + SH-OPMMD-VR + MI (10 dual-arch kernels).
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_rblsmc_quiet_update));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_smc_seatwise_resample_rsmc));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_mbgfn_easy_first_step));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_mbgfn_remdm_cross_seat_mh));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_warp_slab_gumbel_pikl));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_warp_slab_mel_rollout_hot));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_warp_slab_mel_cold_score));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_ponder_vector_js_blend));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_sh_opmmd_vr_noswap_ce));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_blahut_arimoto_mi_pool));
}

TEST(V8KernelsLink, Slice5HeadsAndOptimizersSymbolsLinked) {
    namespace v8 = hydra3::kernels::v8;

    // Slice 5: SimBaV2 + HL-Gauss + B1-B4 + M2 + MuonClip/AdamW + PCGrad + RL/CD6 (14 dual).
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_simbav2_block_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_simbav2_block_bwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_simbav2_weight_l2_proj));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_hl_gauss_loss_bwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_belief_b1_b4_fwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_belief_b1_b4_bwd));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_deltanet_m2_16x16_step));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_muon_momentum_prep));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_muonclip_apply_vec4));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_cautious_adamw_vec4));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_pcgrad_precond_dot));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_component_gradnorm3));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_b2b_rb_gsmd_target));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_jackknife_snr_rl_loss));
    EXPECT_TRUE(is_linked_fn(&v8::launch_v8_cd6_per_priority_update));
}

TEST(V8KernelsDiag, ComponentGradNorm3AndJackknifeActionDiag) {
    namespace v8 = hydra3::kernels::v8;

    const std::size_t n = 64U;
    std::vector<float> h_g(n, 0.0f);
    for (std::size_t i = 0U; i < n; ++i) {
        h_g[i] = (i < 16U) ? 1.0f : ((i < 48U) ? 2.0f : 3.0f);
    }
    hydra3::GpuArena d_g(n * sizeof(float));
    hydra3::GpuArena d_sq4(4U * sizeof(float));
    hydra3::GpuArena d_nf(sizeof(std::uint32_t));
    hydra3::cuda_check(
        cudaMemcpy(d_g.raw(), h_g.data(), n * sizeof(float), cudaMemcpyHostToDevice),
        "v8 gnorm upload"
    );
    v8::launch_v8_component_gradnorm3(
        d_g.at<float>(0U),
        0U,
        16U,
        48U,
        n,
        d_sq4.at<float>(0U),
        d_nf.at<std::uint32_t>(0U),
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "v8 gnorm sync");
    std::vector<float> out4(4U, 0.0f);
    std::uint32_t nf = 1U;
    hydra3::cuda_check(
        cudaMemcpy(out4.data(), d_sq4.raw(), 4U * sizeof(float), cudaMemcpyDeviceToHost),
        "v8 gnorm download"
    );
    hydra3::cuda_check(
        cudaMemcpy(&nf, d_nf.raw(), sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
        "v8 nf download"
    );
    EXPECT_EQ(nf, 0U);
    EXPECT_NEAR(out4[1], 16.0f, 1e-4f);
    EXPECT_NEAR(out4[2], 128.0f, 1e-4f);
    EXPECT_NEAR(out4[3], 144.0f, 1e-4f);
    EXPECT_NEAR(out4[0], 288.0f, 1e-4f);

    h_g[5U] = std::numeric_limits<float>::quiet_NaN();
    hydra3::cuda_check(
        cudaMemcpy(d_g.raw(), h_g.data(), n * sizeof(float), cudaMemcpyHostToDevice),
        "v8 nan upload"
    );
    v8::launch_v8_component_gradnorm3(
        d_g.at<float>(0U),
        0U,
        16U,
        48U,
        n,
        d_sq4.at<float>(0U),
        d_nf.at<std::uint32_t>(0U),
        nullptr
    );
    hydra3::cuda_check(cudaDeviceSynchronize(), "v8 nan sync");
    hydra3::cuda_check(
        cudaMemcpy(&nf, d_nf.raw(), sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
        "v8 nan download"
    );
    EXPECT_EQ(nf, 1U);

    // Per-action diag test on Jackknife RL loss: 3 decisions (discard, call, riichi).
    const float ln2 = std::log(2.0f);
    const std::vector<float> h_logits(6U, 0.0f);
    const std::vector<float> h_olp{-ln2, -ln2 - 0.5f, -ln2};
    const std::vector<float> h_adv{1.0f, 1.0f, 1.0f};
    const std::vector<std::uint32_t> h_off{0U, 2U, 4U};
    const std::vector<std::uint8_t> h_lc{2U, 2U, 2U};
    const std::vector<std::uint8_t> h_ch{0U, 1U, 1U};
    std::vector<std::int8_t> h_desc(6U * static_cast<std::size_t>(hydra3::kActionWidth), 0);
    auto set_k = [&](int row, std::int8_t k) {
        h_desc
            [static_cast<std::size_t>(row) * static_cast<std::size_t>(hydra3::kActionWidth) + 1U] =
                k;
    };
    set_k(0, 1);
    set_k(1, 2);
    set_k(2, 0);
    set_k(3, 5);
    set_k(4, 1);
    set_k(5, 3);

    auto dev_copy = [](const auto& vec) {
        using T = typename std::decay_t<decltype(vec)>::value_type;
        hydra3::GpuArena a(vec.size() * sizeof(T));
        hydra3::cuda_check(
            cudaMemcpy(a.raw(), vec.data(), vec.size() * sizeof(T), cudaMemcpyHostToDevice),
            "v8 diag upload"
        );
        return a;
    };
    const hydra3::GpuArena d_logits = dev_copy(h_logits);
    const hydra3::GpuArena d_olp = dev_copy(h_olp);
    const hydra3::GpuArena d_adv = dev_copy(h_adv);
    const hydra3::GpuArena d_off = dev_copy(h_off);
    const hydra3::GpuArena d_lc = dev_copy(h_lc);
    const hydra3::GpuArena d_ch = dev_copy(h_ch);
    const hydra3::GpuArena d_desc = dev_copy(h_desc);
    hydra3::GpuArena d_dlog(6U * sizeof(float));
    hydra3::GpuArena d_met(6U * sizeof(double));
    hydra3::GpuArena d_adiag(12U * sizeof(double));

    v8::JackknifeRlConfig rl_cfg{};
    rl_cfg.batch = 3;
    rl_cfg.clip_mode = v8::V8RlClipMode::DapoHard;
    rl_cfg.clip_lo = 0.20f;
    rl_cfg.clip_hi = 0.28f;

    v8::JackknifeRlViews rl_views{};
    rl_views.logits_f32 = d_logits.at<float>(0U);
    rl_views.old_logp = d_olp.at<float>(0U);
    rl_views.adv_f32 = d_adv.at<float>(0U);
    rl_views.offsets = d_off.at<std::uint32_t>(0U);
    rl_views.legal_count = d_lc.at<std::uint8_t>(0U);
    rl_views.chosen_idx = d_ch.at<std::uint8_t>(0U);
    rl_views.desc_i8_opt = d_desc.at<std::int8_t>(0U);
    rl_views.d_logits_f32_out = d_dlog.at<float>(0U);
    rl_views.d_metrics_out = d_met.at<double>(0U);
    rl_views.d_action_diag12_opt = d_adiag.at<double>(0U);

    v8::launch_v8_jackknife_snr_rl_loss(rl_cfg, rl_views, nullptr);
    hydra3::cuda_check(cudaDeviceSynchronize(), "v8 rl diag sync");
    std::vector<double> ad(12U, 0.0);
    hydra3::cuda_check(
        cudaMemcpy(ad.data(), d_adiag.raw(), 12U * sizeof(double), cudaMemcpyDeviceToHost),
        "v8 rl diag download"
    );
    EXPECT_DOUBLE_EQ(ad[0], 1.0);
    EXPECT_DOUBLE_EQ(ad[4], 1.0);
    EXPECT_DOUBLE_EQ(ad[8], 1.0);
    EXPECT_NEAR(ad[1], static_cast<double>(ln2), 1e-5);
    EXPECT_NEAR(ad[5], static_cast<double>(ln2), 1e-5);
    EXPECT_NEAR(ad[9], static_cast<double>(ln2), 1e-5);
    EXPECT_NEAR(ad[2], 0.0, 1e-5);
    EXPECT_NEAR(ad[6], std::exp(0.5) - 1.5, 1e-5);
    EXPECT_NEAR(ad[10], 0.0, 1e-5);
    EXPECT_DOUBLE_EQ(ad[3], 0.0);
    EXPECT_DOUBLE_EQ(ad[7], 1.0);
    EXPECT_DOUBLE_EQ(ad[11], 0.0);
}
