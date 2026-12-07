#pragma once

#include <cuda_runtime.h>

#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/kernels.cuh"

namespace hydra3::v71::kernels {

// Hopper (sm_90 / sm_90a, e.g. H100 PCIe 114-SM / 50 MiB L2 / 228 KiB SMEM)
// isolated fast-path launchers. Each returns true if the Hopper kernel handled
// the launch, or false to fall through to the untouched G4 / RTX 5070 kernel.
// Never overwrite tuned RTX 5070 or RTX PRO 6000 G4 kernels for Hopper changes.

[[nodiscard]] bool try_launch_v71_rmsnorm_fwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_rmsnorm_bwd_bf16_h100(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_gelu_erff_fwd_bf16_h100(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_gelu_erff_bwd_bf16_h100(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_qk_rmsnorm_bwd_bf16_h100(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_pma4_fwd_h100(
    const Pma4Config& cfg,
    const Pma4FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_pma4_bwd_h100(
    const Pma4Config& cfg,
    const Pma4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attnres_rmsnorm_fwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    int l2_pin,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attnres_pull_postnorm_bwd_bf16_h100(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    int total_q,
    int l2_pin,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_fwd_tc_h100(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_attn_g1_bwd_tc_h100(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_grad_norm_sq_h100(
    const float* grad_f32,
    std::size_t total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_cautious_adamw_step_h100(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    float bc1_inv,
    float bc2_inv,
    cudaStream_t stream
);

}  // namespace hydra3::v71::kernels
