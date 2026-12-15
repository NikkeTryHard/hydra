#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72::gh200 {

bool v72_use_gh200_opt() {
    return v72_require_gpu_target() == V72GpuTarget::Gh200;
}

int v72_gh200_backbone_chunk_batch(int batch, int /*swiglu_ff*/) noexcept {
    if (batch <= 0) {
        return batch;
    }
    // GH200 has 132 SMs, 989 TFLOPS BF16 WGMMA, 50 MB L2, and 96 GB HBM3 @ 4.02 TB/s.
    // NCU measured 15%-29% TFLOPS regression at B_chunk=2048 (X=61.34 MB > 50 MB L2).
    // Capping training chunks at B_chunk<=1024 keeps active activations <31 MB (L2-resident)
    // while maintaining M=39,936 tokens for 100% 132-SM WGMMA wave saturation.
    constexpr int kTarget = 1024;
    return (batch > kTarget) ? kTarget : batch;
}

int v72_gh200_infer_chunk_batch(int batch, int /*swiglu_ff*/) noexcept {
    if (batch <= 0) {
        return batch;
    }
    // Inference/rollout reuses slot-0 transient buffers across layers and chunks: B_chunk<=256
    // (M=9,984 tokens) keeps qgkv (~30.7 MB) and ffn_gu (~40.9 MB) inside GH200's 50 MB L2.
    constexpr int kTarget = 256;
    return (batch > kTarget) ? kTarget : batch;
}

std::size_t v72_gh200_cublas_ws_bytes() noexcept {
    // 128 MiB cuBLASLt workspace unlocks Hopper sm_90a WGMMA split-K & persistent cluster plans
    // up to B_eff=2048 (M=79,872 tokens).
    return std::size_t{128U} << 20U;
}

}  // namespace hydra3::v72::gh200
