#include "ddp/ddp_internal.cuh"

namespace hydra3::v72 {

V72DistillSummary run_v72_stage1_distill_ddp(const V72DistillConfig& cfg, bool test_same_gpu) {
    return ddp::run_stage1_distill_ddp(cfg, test_same_gpu);
}

V72RlSummary run_v72_stage2a_ppo_ddp(const V72RlConfig& cfg, bool test_same_gpu) {
    return ddp::run_stage2a_ppo_ddp(cfg, test_same_gpu);
}

}  // namespace hydra3::v72
