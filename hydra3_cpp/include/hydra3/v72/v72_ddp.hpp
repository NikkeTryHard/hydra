#pragma once

#include "hydra3/v72/v72_distill.hpp"
#include "hydra3/v72/v72_rl.hpp"

namespace hydra3::v72 {

// Single-node multi-GPU NCCL Data-Parallel drivers for Hydra3 v7.2 (reusing
// V71DdpCollective read-only with max_ctas=2 H100 GEMM-wave-slack protection).
// Setting `test_same_gpu=true` uses `init_test_host_only` to verify exact
// multi-rank gradient averaging & bit-identical rank weights on 1-GPU machines.

V72DistillSummary run_v72_stage1_distill_ddp(
    const V72DistillConfig& cfg,
    bool test_same_gpu = false
);

V72RlSummary run_v72_stage2a_ppo_ddp(const V72RlConfig& cfg, bool test_same_gpu = false);

}  // namespace hydra3::v72
