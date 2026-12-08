#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/device_profile.hpp"
#include "hydra3/v71/kernel_views.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

// ============================================================================
// Pure Architecture-Neutral Common Kernel Implementations (cuda/v71/common/)
// These NEVER include or dispatch to arch/g4/ or arch/h100/.
// Public launch_v71_* wrappers in cuda/v71/runtime/kernel_dispatch.cu route
// across Generic, BlackwellG4, and HopperH100 cleanly via GpuArchTier.
// ============================================================================
namespace common_impl {

void launch_v71_bc_gather_offsets_common(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t stream
);

void launch_v71_bc_gather_minibatch_common(
    const BcV71GatherConfig& cfg,
    const BcV71GatherViews& v,
    cudaStream_t stream
);

void launch_v71_belief_bilinear_fwd_common(
    const BeliefV71Config& cfg,
    const BeliefV71FwdViews& v,
    cudaStream_t stream
);

void launch_v71_belief_bilinear_bwd_common(
    const BeliefV71Config& cfg,
    const BeliefV71BwdViews& v,
    cudaStream_t stream
);

void launch_v71_grad_norm_sq_common(
    const float* grad_f32,
    std::size_t total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t stream,
    float grad_scale = 1.0F
);

void launch_v71_cautious_adamw_step_common(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    float bc1_inv,
    float bc2_inv,
    cudaStream_t stream
);

void launch_v71_pma4_fwd_common(const Pma4Config& cfg, const Pma4FwdViews& v, cudaStream_t stream);

void launch_v71_pma4_bwd_common(const Pma4Config& cfg, const Pma4BwdViews& v, cudaStream_t stream);

void launch_v71_scorer_edit_gather_fwd_common(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71FwdViews& v,
    cudaStream_t stream
);

void launch_v71_scorer_edit_gather_bwd_common(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71BwdViews& v,
    cudaStream_t stream
);

void launch_v71_scorer_dot_softcap_bwd_common(
    const SoftCapConfig& cfg,
    const SoftCapBwdViews& v,
    cudaStream_t stream
);

}  // namespace common_impl

// ============================================================================
// Explicit Per-GPU Dispatch Table (implemented in cuda/v71/runtime/kernel_dispatch.cu)
// ============================================================================
struct V71KernelOps {
    void (*bc_gather_minibatch)(const BcV71GatherConfig&, const BcV71GatherViews&, cudaStream_t) =
        nullptr;
    void (*belief_bilinear_fwd)(const BeliefV71Config&, const BeliefV71FwdViews&, cudaStream_t) =
        nullptr;
    void (*belief_bilinear_bwd)(const BeliefV71Config&, const BeliefV71BwdViews&, cudaStream_t) =
        nullptr;
    void (*grad_norm_sq)(const float*, std::size_t, float*, std::uint32_t*, cudaStream_t, float) =
        nullptr;
    void (*cautious_adamw_step)(
        const CautiousAdamWConfig&,
        const CautiousAdamWViews&,
        float,
        float,
        cudaStream_t
    ) = nullptr;
    void (*pma4_fwd)(const Pma4Config&, const Pma4FwdViews&, cudaStream_t) = nullptr;
    void (*pma4_bwd)(const Pma4Config&, const Pma4BwdViews&, cudaStream_t) = nullptr;
    void (*scorer_edit_gather_fwd)(
        const ScorerEditV71Config&,
        const ScorerEditV71FwdViews&,
        cudaStream_t
    ) = nullptr;
    void (*scorer_edit_gather_bwd)(
        const ScorerEditV71Config&,
        const ScorerEditV71BwdViews&,
        cudaStream_t
    ) = nullptr;
    void (*scorer_dot_softcap_bwd)(const SoftCapConfig&, const SoftCapBwdViews&, cudaStream_t) =
        nullptr;
    void (*attn_g1_fwd_bf16)(const AttnG1Config&, const AttnG1TcBf16FwdViews&, cudaStream_t) =
        nullptr;
    void (*attn_g1_bwd_bf16)(const AttnG1Config&, const AttnG1TcBf16BwdViews&, cudaStream_t) =
        nullptr;
    void (*rmsnorm_fwd_bf16)(const RmsNormConfig&, const RmsNormBf16FwdViews&, cudaStream_t) =
        nullptr;
    void (*rmsnorm_bwd_bf16)(const RmsNormConfig&, const RmsNormBf16BwdViews&, cudaStream_t) =
        nullptr;
    void (*gelu_erff_fwd_bf16)(const GeluErffConfig&, const GeluBf16Views&, cudaStream_t) = nullptr;
    void (*gelu_erff_bwd_bf16)(const GeluErffConfig&, const GeluBf16Views&, cudaStream_t) = nullptr;
    void (*qk_rmsnorm_fwd_bf16)(
        const QkRmsNormConfig&,
        const QkRmsNormBf16FwdViews&,
        cudaStream_t
    ) = nullptr;
    void (*qk_rmsnorm_bwd_bf16)(
        const QkRmsNormConfig&,
        const QkRmsNormBf16BwdViews&,
        cudaStream_t
    ) = nullptr;
    void (*attnres_rmsnorm_fwd_bf16)(
        const SublayerAttnResConfig&,
        const AttnResRmsNormBf16FwdViews&,
        cudaStream_t
    ) = nullptr;
    void (*attnres_pull_postnorm_bwd_bf16)(
        const SublayerAttnResConfig&,
        const AttnResPullPostNormBf16BwdViews&,
        cudaStream_t
    ) = nullptr;
    void (*attnres_dq_bf16)(const SublayerAttnResConfig&, const AttnResDqBf16Views&, cudaStream_t) =
        nullptr;
};

[[nodiscard]] const V71KernelOps& get_v71_kernel_ops(hydra3::GpuArchTier tier) noexcept;
[[nodiscard]] const V71KernelOps& active_v71_kernel_ops() noexcept;

}  // namespace hydra3::v71::kernels
