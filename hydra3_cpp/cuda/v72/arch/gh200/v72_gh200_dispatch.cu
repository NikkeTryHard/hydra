#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72::gh200 {

bool v72_use_gh200_opt() {
    return v72_require_gpu_target() == V72GpuTarget::Gh200;
}

int v72_gh200_backbone_chunk_batch(int batch, int swiglu_ff) noexcept {
    if (batch <= 0) {
        return batch;
    }
    // GH200 has 132 SMs, 989 TFLOPS BF16 WGMMA, 50 MB L2, and 4.8 TB/s HBM3e.
    // Keep full batch up to 1024 for 14m/18m/21m (F<=1536) so WGMMA tiles saturate all 132 SMs;
    // only split very large wide-model batches (F>=2048, B>512) to cap workspace activation bloat.
    const int target = (swiglu_ff >= 2048) ? 512 : 1024;
    return (batch > target) ? target : batch;
}

std::size_t v72_gh200_cublas_ws_bytes() noexcept {
    // 64 MiB cuBLASLt workspace unlocks Hopper sm_90a WGMMA split-K & persistent cluster plans.
    return std::size_t{64U} << 20U;
}

}  // namespace hydra3::v72::gh200
