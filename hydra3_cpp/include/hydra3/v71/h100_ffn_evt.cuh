#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace hydra3::v71::kernels {

// Hopper (sm_90a) CUTLASS v4.9.0 fused FFN GEMM + EVT launchers.
// Isolated in dedicated sm_90a-only TU (v71_h100_ffn_evt.cu); returns false when
// unavailable (non-sm_90a build, disabled via HYDRA3_H100_FFN_EVT=0, or ineligible
// shape/alignment/workspace) so callers fall back cleanly to cuBLASLt + standalone GELU.

struct H100Ff0GeluEvtArgs {
    int m = 0;  // rows (BT)
    int n = 0;  // FFN hidden cols (F)
    int k = 0;  // model width (W)
    const __nv_bfloat16* x_bf16 = nullptr;  // [M, K] RowMajor
    const __nv_bfloat16* w1_bf16 = nullptr;  // [N, K] RowMajor (B transposed)
    const float* b1_f32 = nullptr;  // [N] FP32 optional bias
    __nv_bfloat16* pre_bf16_out = nullptr;  // [M, N] RowMajor optional post-bias pre-GELU
    __nv_bfloat16* act_bf16_out = nullptr;  // [M, N] RowMajor post-GELU output
};

struct H100Ff2DgeluEvtArgs {
    int m = 0;  // rows (BT)
    int n = 0;  // FFN hidden cols (F)
    int k = 0;  // model width (W)
    const __nv_bfloat16* d_out_bf16 = nullptr;  // [M, K] RowMajor
    const __nv_bfloat16* w2_bf16 = nullptr;  // [K, N] RowMajor (B non-transposed)
    const __nv_bfloat16* pre_bf16 = nullptr;  // [M, N] RowMajor post-bias pre-GELU
    __nv_bfloat16* d_pre_bf16_out = nullptr;  // [M, N] RowMajor dGELU output
    float* dbias_f32 = nullptr;  // [N] FP32 optional bias grad
    void* workspace = nullptr;  // reusable scratch (e.g. CublasLtContext::workspace())
    std::size_t workspace_bytes = 0U;
    bool accumulate_dbias = true;
};

[[nodiscard]] bool try_launch_v71_ff0_fwd_bias_gelu_h100(
    const H100Ff0GeluEvtArgs& args,
    cudaStream_t stream
);

[[nodiscard]] bool try_launch_v71_ff2_dx_dgelu_dbias_h100(
    const H100Ff2DgeluEvtArgs& args,
    cudaStream_t stream
);

}  // namespace hydra3::v71::kernels
