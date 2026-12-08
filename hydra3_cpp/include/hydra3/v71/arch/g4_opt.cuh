#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernel_views.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71::kernels {

// ============================================================================
// Pure Blackwell G4 (sm_120a) Implementations (cuda/v71/arch/g4/)
// NEVER include or dispatch to arch/h100/!
// ============================================================================
namespace g4_impl {

void launch_v71_attn_g1_fwd_tc_g4_impl(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t s
);

void launch_v71_attn_g1_bwd_tc_g4_impl(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t s
);

void launch_v71_rmsnorm_fwd_bf16_g4_impl(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_rmsnorm_bwd_bf16_g4_impl(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t s
);

void launch_v71_gelu_erff_fwd_bf16_g4_impl(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_gelu_erff_bwd_bf16_g4_impl(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_attnres_dq_bf16_g4_impl(
    const SublayerAttnResConfig& cfg,
    const AttnResDqBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_attnres_rmsnorm_fwd_bf16_g4_impl(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_attnres_pull_postnorm_bwd_bf16_g4_impl(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    cudaStream_t s
);

void launch_v71_qk_rmsnorm_fwd_bf16_g4_impl(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_qk_rmsnorm_bwd_bf16_g4_impl(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t s
);

}  // namespace g4_impl

// ============================================================================
// Public BF16 Tensor-Core / Fused Dispatch Entrypoints
// Implemented in cuda/v71/runtime/kernel_dispatch.cu (routes by GpuArchTier).
// ============================================================================
void launch_v71_attn_g1_fwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t s
);

void launch_v71_attn_g1_bwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t s
);

void launch_v71_rmsnorm_fwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_rmsnorm_bwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t s
);

void launch_v71_gelu_erff_fwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_gelu_erff_bwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_attnres_dq_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResDqBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_attnres_rmsnorm_fwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_attnres_pull_postnorm_bwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    cudaStream_t s
);

void launch_v71_qk_rmsnorm_fwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_qk_rmsnorm_bwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t s
);

}  // namespace hydra3::v71::kernels

namespace hydra3::v71 {

// ============================================================================
// Bucketed CUDA Graph Runner for Fixed-Shape v7.1 BC Microbatches (Blackwell G4)
// ============================================================================
class V71BcGraphRunnerG4 {
public:
    V71BcGraphRunnerG4();
    ~V71BcGraphRunnerG4();
    V71BcGraphRunnerG4(const V71BcGraphRunnerG4&) = delete;
    V71BcGraphRunnerG4& operator=(const V71BcGraphRunnerG4&) = delete;
    V71BcGraphRunnerG4(V71BcGraphRunnerG4&&) = delete;
    V71BcGraphRunnerG4& operator=(V71BcGraphRunnerG4&&) = delete;

    // Executes forward -> BC/belief/HL losses -> backward, using bucketed CUDA Graphs
    // when active (falls back cleanly to eager on warmup/overflow/capture failure).
    void run_microbatch(const V71BcGraphMicroArgs& args, cudaStream_t stream);

    void invalidate();
    void reset_scorer_zeroed() noexcept;
    [[nodiscard]] std::uint64_t graph_replays() const noexcept;
    [[nodiscard]] std::uint64_t eager_fallbacks() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3::v71
