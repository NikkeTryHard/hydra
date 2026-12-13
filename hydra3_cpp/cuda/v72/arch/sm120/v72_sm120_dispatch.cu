#include "hydra3/v72/arch/sm120_opt.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72::sm120 {

bool v72_use_sm120_opt() {
    return v72_require_gpu_target() == V72GpuTarget::Rtx5070;
}

int v72_sm120_backbone_chunk_batch(int batch, int swiglu_ff) noexcept {
    if (batch <= 0) {
        return batch;
    }
    // Keep ffn_gu ([B*39, 2*F] BF16) + ffn_act ([B*39, F] BF16) <= ~31 MB inside RTX 5070 48 MB L2.
    const int target = (swiglu_ff >= 1024) ? 128 : batch;
    return (batch > target) ? target : batch;
}

}  // namespace hydra3::v72::sm120
