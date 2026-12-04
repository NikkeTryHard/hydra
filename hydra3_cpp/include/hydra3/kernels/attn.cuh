#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels {

// Pure CUDA Tensor Core attention forward and backward kernels.

// Reads interleaved QKV [B, S, 3, H, D_head] directly, with no transpose kernel,
// and writes the attended output O [B, S, H, D_head], which is the same memory
// as [B, S, D]. Optionally writes the log-sum-exp [B, H, S].
void launch_attn_fwd_qkv_bf16(
    const __nv_bfloat16* qkv,
    __nv_bfloat16* out,
    float* lse_out,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    const __nv_bfloat16* qkv_bias = nullptr
);

void launch_attn_fwd_qkv_bf16_to_fp8_e4m3(
    const __nv_bfloat16* qkv,
    std::uint8_t* out_fp8,
    float* lse_out,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    const __nv_bfloat16* qkv_bias = nullptr
);

// Blackwell sm_120a MXFP8 attention forward: reads FP8 E4M3 QKV (already
// bias-added) and writes FP8 E4M3 O + FP32 LSE.
void launch_attn_fwd_qkv_fp8_e4m3_to_fp8_e4m3(
    const std::uint8_t* qkv_fp8,
    const float* d_qkv_scale,
    std::uint8_t* out_fp8,
    float* lse_out,
    const float* d_inv_out_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
);

// Last-layer attention over selected queries: reads Q from query_idx[b, 0..sq-1]
// and all 39 keys and values from QKV [B, 39, 3, H, D_head], then writes O [B, sq, D].
void launch_attn_fwd_qkv_selected_bf16(
    const __nv_bfloat16* qkv,
    const std::uint8_t* query_idx,
    __nv_bfloat16* out,
    int batch,
    int sq,
    int skv,
    int heads,
    int head_dim,
    cudaStream_t stream
);

void launch_attn_fwd_qkv_fp32(
    const float* qkv,
    float* out,
    float* lse_out,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
);

// Attention backward in one kernel with no atomics. It recomputes P and the row
// dot product sum(P * dP) instead of keeping O around. When dqkv_bias_grad_f32
// is not null, the kernel also adds the sums of dQ, dK, and dV over the batch
// and sequence into that [3 * W] buffer.
void launch_attn_bwd_qkv_bf16(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* dout,
    const float* lse,
    __nv_bfloat16* dqkv,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32 = nullptr,
    const __nv_bfloat16* qkv_bias = nullptr
);

void launch_attn_bwd_qkv_bf16_to_fp8_e5m2(
    const __nv_bfloat16* qkv,
    const __nv_bfloat16* dout,
    const float* lse,
    std::uint8_t* dqkv_fp8,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32 = nullptr,
    const __nv_bfloat16* qkv_bias = nullptr
);

// Blackwell sm_120a MXFP8 attention backward: reads FP8 E4M3 QKV, BF16 dO, and
// FP32 LSE, and writes FP8 E5M2 dQKV plus optional FP32 QKV bias gradients.
void launch_attn_bwd_qkv_fp8_e4m3_to_fp8_e5m2(
    const std::uint8_t* qkv_fp8,
    const float* d_qkv_scale,
    const __nv_bfloat16* dout,
    const float* lse,
    std::uint8_t* dqkv_fp8,
    const float* d_inv_scale,
    std::uint32_t* d_amax_cur,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream,
    float* dqkv_bias_grad_f32 = nullptr
);

void launch_attn_bwd_qkv_fp32(
    const float* qkv,
    const float* dout,
    const float* lse,
    float* dqkv,
    int batch,
    int seq_len,
    int heads,
    int head_dim,
    cudaStream_t stream
);

}  // namespace hydra3::kernels
