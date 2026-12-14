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
    // GH200 has 132 SMs, 989 TFLOPS BF16 WGMMA, 50 MB L2, and 97.9 GB HBM3e @ 4.8 TB/s.
    // Keep full batch up to 2048 for 14m/18m/21m (F<=1536) so K=2 packed B=1024 -> B_eff=2048
    // saturates Hopper WGMMA with minimal split-K; cap wide F>=2048 models at 1024.
    const int target = (swiglu_ff >= 2048) ? 1024 : 2048;
    return (batch > target) ? target : batch;
}

std::size_t v72_gh200_cublas_ws_bytes() noexcept {
    // 128 MiB cuBLASLt workspace unlocks Hopper sm_90a WGMMA split-K & persistent cluster plans
    // up to B_eff=2048 (M=79,872 tokens).
    return std::size_t{128U} << 20U;
}

}  // namespace hydra3::v72::gh200
