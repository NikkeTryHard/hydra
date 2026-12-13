#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::v72 {

inline constexpr int kV72MaxAttnResSources = 8;

struct QkRmsNormV72Config {
    int rows = 0;  // B * S
    int heads = 10;  // 10 (54M) or 6 (12M)
    int head_dim = 64;  // must be 64
    float eps = 1.0e-6F;
};

// Reads Q from [0..W) and K from [2W..3W) of qgkv_bf16 [rows, 4*W].
struct QkRmsNormV72FwdViews {
    const __nv_bfloat16* qgkv_bf16 = nullptr;
    const __nv_bfloat16* gamma_q_bf16 = nullptr;  // [W]
    const __nv_bfloat16* gamma_k_bf16 = nullptr;  // [W]
    __nv_bfloat16* q_norm_bf16_out = nullptr;  // [rows, W]
    __nv_bfloat16* k_norm_bf16_out = nullptr;  // [rows, W]
    float* rstd_q_out = nullptr;  // [rows, heads]
    float* rstd_k_out = nullptr;  // [rows, heads]
};

// Writes dQ into [0..W) and dK into [2W..3W) of dqgkv_bf16_io [rows, 4*W]
// without disturbing G ([W..2W)) or V ([3W..4W)) gradients already written by
// v72_attn_g1_graph_bwd. Accumulates into dgamma_q_f32_io and dgamma_k_f32_io.
struct QkRmsNormV72BwdViews {
    const __nv_bfloat16* dq_norm_bf16 = nullptr;
    const __nv_bfloat16* dk_norm_bf16 = nullptr;
    const __nv_bfloat16* qgkv_bf16 = nullptr;
    const __nv_bfloat16* gamma_q_bf16 = nullptr;
    const __nv_bfloat16* gamma_k_bf16 = nullptr;
    const float* rstd_q = nullptr;
    const float* rstd_k = nullptr;
    __nv_bfloat16* dqgkv_bf16_io = nullptr;
    float* dgamma_q_f32_io = nullptr;  // [W], caller zeroes before bwd
    float* dgamma_k_f32_io = nullptr;  // [W], caller zeroes before bwd
};

struct BlockAttnResV72Config {
    int rows = 0;  // B * S
    int width = 640;  // multiple of 8, <= 1024
    int num_sources = 1;  // 1 .. kV72MaxAttnResSources
    float eps = 1.0e-6F;
};

struct BlockAttnResV72FwdViews {
    const __nv_bfloat16* sources_bf16[kV72MaxAttnResSources]{};
    const __nv_bfloat16* query_bf16 = nullptr;  // [width]
    __nv_bfloat16* out_bf16 = nullptr;  // [rows, width]
    float* alpha_out = nullptr;  // [rows, num_sources]
    float* rstd_out = nullptr;  // [rows, num_sources]
};

// Exact Block AttnRes backward: accumulates into d_sources_f32_io[s] [rows, W]
// and d_query_f32_io [W] (caller zeroes before backward pass).
struct BlockAttnResV72BwdViews {
    const __nv_bfloat16* sources_bf16[kV72MaxAttnResSources]{};
    const __nv_bfloat16* query_bf16 = nullptr;  // [width]
    const __nv_bfloat16* d_out_bf16 = nullptr;  // [rows, width]
    const float* alpha = nullptr;  // [rows, num_sources]
    const float* rstd = nullptr;  // [rows, num_sources]
    float* d_sources_f32_io[kV72MaxAttnResSources]{};
    float* d_query_f32_io = nullptr;  // [width]
};

void launch_v72_qk_rmsnorm_fwd(
    const QkRmsNormV72Config& cfg,
    const QkRmsNormV72FwdViews& v,
    cudaStream_t stream
);

void launch_v72_qk_rmsnorm_bwd(
    const QkRmsNormV72Config& cfg,
    const QkRmsNormV72BwdViews& v,
    cudaStream_t stream
);

void launch_v72_block_attnres_fwd(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72FwdViews& v,
    cudaStream_t stream
);

struct BlockAttnResV72BwdBf16Views {
    const __nv_bfloat16* sources_bf16[kV72MaxAttnResSources]{};
    const __nv_bfloat16* query_bf16 = nullptr;
    const __nv_bfloat16* d_out_bf16 = nullptr;
    const float* alpha = nullptr;
    const float* rstd = nullptr;
    __nv_bfloat16* d_sources_bf16_io[kV72MaxAttnResSources]{};
    float* d_query_f32_io = nullptr;
};

void launch_v72_block_attnres_bwd(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdViews& v,
    cudaStream_t stream
);

void launch_v72_block_attnres_bwd_bf16(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    cudaStream_t stream
);

// Utility: dst_bf16[i] = bf16(a_bf16[i] + b_bf16[i]) or dst_bf16[i] += src_bf16[i]
void launch_v72_bf16_add(
    const __nv_bfloat16* a_bf16,
    const __nv_bfloat16* b_bf16,
    __nv_bfloat16* dst_bf16,
    std::size_t numel,
    cudaStream_t stream
);

// Utility: dst_bf16[i] = bf16(src_f32[i])
void launch_v72_f32_to_bf16(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::size_t numel,
    cudaStream_t stream
);

// Utility: dst_f32[i] += float(src_bf16[i])
void launch_v72_bf16_add_into_f32(
    const __nv_bfloat16* src_bf16,
    float* dst_f32,
    std::size_t numel,
    cudaStream_t stream
);

}  // namespace hydra3::v72
