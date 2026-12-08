#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace hydra3::v71::kernels {

// Hopper (sm_90a) CUTLASS v4.9.0 native WGMMA TF32 GEMM & fused FFN EVT launchers.
// Isolated in sm_90a-only TUs (tf32_gemm_h100.cu, tf32_ffn_evt_h100.cu) under
// hydra3_v71_cutlass_sm90a; returns false when unavailable (non-sm_90a build,
// non-Hopper GPU, disabled via HYDRA3_H100_TF32_CUTLASS=0, or ineligible shape/
// alignment/scratch) so callers fall back cleanly to cuBLASLt + standalone GELU.
// Strictly preserves Generic / BlackwellG4 / Fp32 / Bf16Sr behavior.

struct H100Tf32GemmArgs {
    int m = 0;  // output rows
    int n = 0;  // output cols
    int k = 0;  // reduction dim
    const float* a = nullptr;
    const float* b = nullptr;
    const float* bias = nullptr;  // [n] optional FP32 row bias (TN only, !accumulate)
    float* d = nullptr;  // [m, n] RowMajor output (also C when accumulate == true)
    bool accumulate = false;  // beta = 1.0 when true, 0.0 when false
    void* scratch = nullptr;  // reusable scratch (e.g. CublasLtContext::workspace()) for NN W^T
    std::size_t scratch_bytes = 0U;
};

struct H100Tf32Ff0GeluEvtArgs {
    int m = 0;  // rows (BT)
    int n = 0;  // FFN hidden cols (F)
    int k = 0;  // model width (W)
    const float* x_f32 = nullptr;  // [M, K] RowMajor
    const float* w1_f32 = nullptr;  // [N, K] RowMajor (B transposed)
    const float* b1_f32 = nullptr;  // [N] FP32 optional bias
    float* pre_f32_out = nullptr;  // [M, N] RowMajor optional post-bias pre-GELU
    float* act_f32_out = nullptr;  // [M, N] RowMajor post-GELU output
};

struct H100Tf32Ff2DgeluEvtArgs {
    int m = 0;  // rows (BT)
    int n = 0;  // FFN hidden cols (F)
    int k = 0;  // model width (W)
    const float* d_out_f32 = nullptr;  // [M, K] RowMajor
    const float* w2_f32 = nullptr;  // [K, N] RowMajor (transposed into workspace)
    const float* pre_f32 = nullptr;  // [M, N] RowMajor post-bias pre-GELU
    float* d_pre_f32_out = nullptr;  // [M, N] RowMajor dGELU output
    float* dbias_f32 = nullptr;  // [N] FP32 optional bias grad
    void* workspace = nullptr;  // reusable scratch (W2^T + row-reduce partials)
    std::size_t workspace_bytes = 0U;
    bool accumulate_dbias = true;
};

// D[m, n] = A[m, k] @ B[n, k]^T (+ bias[n] or + D[m, n]).
[[nodiscard]] bool try_launch_v71_tf32_gemm_tn_h100(
    const H100Tf32GemmArgs& args,
    cudaStream_t stream
);

// D[m, n] = A[m, k] @ B[k, n] (+ D[m, n]), transposing small B[k, n] into scratch.
[[nodiscard]] bool try_launch_v71_tf32_gemm_nn_h100(
    const H100Tf32GemmArgs& args,
    cudaStream_t stream
);

// D[m, n] = A[k, m]^T @ B[k, n] (+ D[m, n]) via sm_90a warp-specialized transpose-B WGMMA.
[[nodiscard]] bool try_launch_v71_tf32_gemm_nt_h100(
    const H100Tf32GemmArgs& args,
    cudaStream_t stream
);

// Fused FF0 forward: pre = X @ W1^T + b1 (optional), act = exact_erff_GELU(pre).
[[nodiscard]] bool try_launch_v71_ff0_fwd_bias_gelu_tf32_h100(
    const H100Tf32Ff0GeluEvtArgs& args,
    cudaStream_t stream
);

// Fused FF2 backward: d_pre = exact_erff_dGELU(d_out @ W2, pre) + deterministic dbias.
[[nodiscard]] bool try_launch_v71_ff2_dx_dgelu_dbias_tf32_h100(
    const H100Tf32Ff2DgeluEvtArgs& args,
    cudaStream_t stream
);

}  // namespace hydra3::v71::kernels
