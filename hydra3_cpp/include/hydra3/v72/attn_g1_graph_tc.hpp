#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::v72 {

// Dual-arch (sm_90a Hopper + sm_120a Blackwell) BF16 Tensor Core G1 FlashAttention
// with fused 16-Edge Static Tile-Graph / Tile-Smolgen Additive Bias b_shared[B, H, 39, 39].
// Supports arbitrary head counts H (e.g. H=10 for v7.2-54M, H=6 for v7.2-Fast) at T=39, HD=64.
// Strictly isolated from v7.1; STACK: 0 on both sm_90a and sm_120a.

struct AttnG1GraphConfig {
    int batch = 0;
    int seq_len = 39;
    int heads = 10;
    int head_dim = 64;
};

struct AttnG1GraphFwdViews {
    const __nv_bfloat16* q_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* k_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [B, 39, 4*H*64] (Q, G, K, V)
    const __nv_bfloat16* b_shared_bf16 = nullptr;  // optional [B, H, 39, 39] (Graph + Smolgen)
    __nv_bfloat16* attn_raw_bf16_out = nullptr;  // [B, 39, H*64] (pre-G1, needed for bwd)
    __nv_bfloat16* out_gated_bf16 = nullptr;  // [B, 39, H*64] (post-G1)
    float* lse_out = nullptr;  // [B, H, 39] (needed for bwd)
};

struct AttnG1GraphBwdViews {
    const __nv_bfloat16* q_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* k_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [B, 39, 4*H*64]
    const __nv_bfloat16* b_shared_bf16 = nullptr;  // optional [B, H, 39, 39]
    const __nv_bfloat16* attn_raw_bf16 = nullptr;  // [B, 39, H*64]
    const float* lse = nullptr;  // [B, H, 39]
    const __nv_bfloat16* d_out_gated_bf16 = nullptr;  // [B, 39, H*64]
    __nv_bfloat16* dq_norm_bf16_out = nullptr;  // [B, 39, H*64]
    __nv_bfloat16* dk_norm_bf16_out = nullptr;  // [B, 39, H*64]
    __nv_bfloat16* dqgkv_gv_bf16_out = nullptr;  // [B, 39, 4*H*64] (writes G & V slices)
    float* d_b_shared_f32_out = nullptr;  // optional [B, H, 39, 39] -> feeds v8_smolgen_bias_bwd
};

void launch_v72_attn_g1_graph_fwd(
    const AttnG1GraphConfig& cfg,
    const AttnG1GraphFwdViews& v,
    cudaStream_t stream
);

void launch_v72_attn_g1_graph_bwd(
    const AttnG1GraphConfig& cfg,
    const AttnG1GraphBwdViews& v,
    cudaStream_t stream
);

}  // namespace hydra3::v72
