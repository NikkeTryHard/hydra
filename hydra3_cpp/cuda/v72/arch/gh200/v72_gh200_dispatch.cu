#include <cstdlib>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_gpu_target.hpp"

namespace hydra3::v72::gh200 {

namespace {

int parse_chunk_env(const char* name, int default_val) noexcept {
    const char* env = std::getenv(name);
    if (env != nullptr && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v >= 64 && v <= 4096) {
            return v;
        }
    }
    return default_val;
}

}  // namespace

bool v72_use_gh200_opt() {
    return v72_require_gpu_target() == V72GpuTarget::Gh200;
}

int v72_gh200_backbone_chunk_batch(int batch, int swiglu_ff) noexcept {
    if (batch <= 0) {
        return batch;
    }
    // GH200 has 132 SMs, 989 TFLOPS BF16 WGMMA, 50 MB L2, and 96 GB HBM3 @ 4.02 TB/s.
    // For W=256 (swiglu_ff == 512), live GH200 Pass-2 profiling proved B_chunk=2048 beats 256 by
    // >800 ms/gen and 512 by ~200 ms/gen (layer working set 76.7 MB > 50 MB L2 + 8x split-K,
    // launch, and wave-tail penalties on smaller chunks). Override via HYDRA3_GH200_TRAIN_CHUNK
    // (e.g. 256/512/1024/2048) for A/B sweeps; smaller values still use single-graph multi-subchunk
    // execution while default B_chunk=2048 runs single-chunk with zero overhead.
    // W=384 / W=512 (swiglu_ff != 512) remains strictly unchanged at 1024.
    if (swiglu_ff == 512) {
        static const int kTargetW256 = parse_chunk_env("HYDRA3_GH200_TRAIN_CHUNK", 2048);
        return (batch > kTargetW256) ? kTargetW256 : batch;
    }
    static const int kTarget = parse_chunk_env("HYDRA3_GH200_TRAIN_CHUNK", 1024);
    return (batch > kTarget) ? kTarget : batch;
}

int v72_gh200_infer_chunk_batch(int batch, int swiglu_ff) noexcept {
    if (batch <= 0) {
        return batch;
    }
    // Match training chunk_b=2048 by default on GH200 for W=256 (swiglu_ff == 512): runs
    // single-chunk rollout with zero multi-subchunk overhead and shares identical M=79,872
    // cuBLASLt plans between rollout and PPO (100% plan cache hit + 0.00e+00 ep0_init_kl).
    // Override via HYDRA3_GH200_INFER_CHUNK (256/512/1024/2048) for A/B sweeps.
    // W=384 / W=512 (swiglu_ff != 512) remains strictly unchanged at 1024.
    if (swiglu_ff == 512) {
        static const int kTargetW256 = parse_chunk_env("HYDRA3_GH200_INFER_CHUNK", 2048);
        return (batch > kTargetW256) ? kTargetW256 : batch;
    }
    static const int kTarget = parse_chunk_env("HYDRA3_GH200_INFER_CHUNK", 1024);
    return (batch > kTarget) ? kTarget : batch;
}

std::size_t v72_gh200_cublas_ws_bytes() noexcept {
    // 128 MiB cuBLASLt workspace unlocks Hopper sm_90a WGMMA split-K & persistent cluster plans
    // up to B_eff=2048 (M=79,872 tokens).
    return std::size_t{128U} << 20U;
}

}  // namespace hydra3::v72::gh200
