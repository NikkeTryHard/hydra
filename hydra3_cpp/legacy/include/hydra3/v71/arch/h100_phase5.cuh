#pragma once

#include <cuda_runtime.h>

#include "hydra3/v71/phase5.hpp"

namespace hydra3::v71::kernels {

// Hopper (sm_90 / sm_90a) isolated Phase-5 RLVR / piKL / All-Last pMCPA fast-path launchers.
// Dispatched ONLY when GpuArchTier == HopperH100 (or explicitly tested in H100 GTests);
// returns false to fall back cleanly to architecture-neutral phase5 kernels without altering
// Generic or BlackwellG4 behavior, math, or performance.

[[nodiscard]] bool try_launch_v71_pikl_rerank_h100(
    const V71PiklRerankConfig& cfg,
    const V71PiklRerankViews& views,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_all_last_pmcpa_h100(
    const V71AllLastPmcpaConfig& cfg,
    const V71AllLastPmcpaViews& views,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_vrpo_q_head_fwd_h100(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_vrpo_q_head_bwd_h100(
    const V71VrpoQHeadConfig& cfg,
    const V71VrpoQHeadViews& views,
    cudaStream_t stream
);

}  // namespace hydra3::v71::kernels
