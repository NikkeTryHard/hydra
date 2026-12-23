#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels::v8 {

// Slice 1: Graph-SmolDiff-G1 dual-arch portable BF16 Tensor Core attention
// (mma.sync.m16n8k16 on both sm_90a and sm_120a; T=39, D=64, 24 Q / 12 KV).

inline constexpr int kV8SeqLen = 39;
inline constexpr int kV8SeqPad = 48;
inline constexpr int kV8HeadDim = 64;
inline constexpr int kV8KvHeads = 12;
inline constexpr int kV8QHeads = 24;
inline constexpr int kV8GraphEdgeTypes = 16;
inline constexpr int kV8GraphEdgeTypesDirected = 24;
inline constexpr int kV8SmolgenCompressDim = 16;
inline constexpr int kV8SmolgenHiddenDim = 192;
inline constexpr int kV8SmolgenGenSize = 64;

struct SmolgenBiasConfig {
    int batch = 0;
    int kv_heads = kV8KvHeads;
    int seq_len = kV8SeqLen;
    int gen_size = kV8SmolgenGenSize;
    int num_edges = kV8GraphEdgeTypes;  // 16 (standard) or 24 (M4a directed S3-equivariant)
};

// Fuses Tile-Smolgen bias projection with static graph bias b_graph [H_kv, 16]
// into b_shared_out [B, H_kv, 39, 39]. Setting gen_out == nullptr runs the
// B_graph-only Gate G1b ablation cleanly without allocating Smolgen buffers.
struct SmolgenBiasFwdViews {
    const __nv_bfloat16* gen_out = nullptr;
    const __nv_bfloat16* w_b_shared = nullptr;
    const __nv_bfloat16* b_graph = nullptr;
    __nv_bfloat16* b_shared_out = nullptr;
};

// Backward pass for Smolgen + static graph bias reduction. Setting
// gen_out == nullptr skips Smolgen gradients and reduces d_b_graph_f32 only.
struct SmolgenBiasBwdViews {
    const float* d_b_shared = nullptr;
    const __nv_bfloat16* gen_out = nullptr;
    const __nv_bfloat16* w_b_shared = nullptr;
    __nv_bfloat16* d_gen_out = nullptr;
    float* d_w_b_shared_f32 = nullptr;
    float* d_b_graph_f32 = nullptr;
};

struct SmolDiffConfig {
    int batch = 0;
    int seq_len = kV8SeqLen;
    int kv_heads = kV8KvHeads;
    int head_dim = kV8HeadDim;
    float rms_eps = 1.0e-6f;
    bool track_s_max_qk = false;
};

// qkv4 has shape [B, 39, 4 * W] storing (Q1[12], Q2[12], K[12], V[12]);
// lam_g1_24 has shape [B * 39, 24] produced by cuBLASLt BF16 (12 lambda + 12 G1).
struct SmolDiffFwdViews {
    const __nv_bfloat16* qkv4 = nullptr;
    const __nv_bfloat16* b_shared = nullptr;
    const __nv_bfloat16* lam_g1_24 = nullptr;
    const __nv_bfloat16* gamma_q1 = nullptr;
    const __nv_bfloat16* gamma_q2 = nullptr;
    const __nv_bfloat16* gamma_k = nullptr;
    __nv_bfloat16* out = nullptr;
    float* lse1_out = nullptr;
    float* lse2_out = nullptr;
    float* rstd_q1_out = nullptr;
    float* rstd_q2_out = nullptr;
    float* rstd_k_out = nullptr;
    float* d_s_max_qk_out = nullptr;
};

// All 11 backward gradients (d_b_graph_f32 is owned by SmolgenBiasBwdViews,
// keeping v8_graph_smoldiff_g1_bwd_kernel at 30,144 B SMEM -> 3 CTAs/SM sm_120a).
struct SmolDiffBwdViews {
    const __nv_bfloat16* qkv4 = nullptr;
    const __nv_bfloat16* b_shared = nullptr;
    const __nv_bfloat16* lam_g1_24 = nullptr;
    const __nv_bfloat16* gamma_q1 = nullptr;
    const __nv_bfloat16* gamma_q2 = nullptr;
    const __nv_bfloat16* gamma_k = nullptr;
    const float* lse1 = nullptr;
    const float* lse2 = nullptr;
    const float* rstd_q1 = nullptr;
    const float* rstd_q2 = nullptr;
    const float* rstd_k = nullptr;
    const __nv_bfloat16* d_out = nullptr;
    __nv_bfloat16* d_qkv4 = nullptr;
    __nv_bfloat16* d_lam_g1_24 = nullptr;
    float* d_b_shared_f32 = nullptr;
    float* d_gamma_q1_f32 = nullptr;
    float* d_gamma_q2_f32 = nullptr;
    float* d_gamma_k_f32 = nullptr;
};

// QK-Clip post-step rescaler. Under default QK-RMSNorm (qk_norm_enabled=true),
// rescaling W_Q/W_K would be cancelled identically by RMSNorm; this kernel
// rescales per-head gamma_q1, gamma_q2, and gamma_k directly using pre-bias
// d_s_max_qk[h]. Setting qk_norm_enabled=false enables the W_QKV ablation path.
struct QkClipViews {
    __nv_bfloat16* gamma_q1 = nullptr;
    __nv_bfloat16* gamma_q2 = nullptr;
    __nv_bfloat16* gamma_k = nullptr;
    const float* d_s_max_qk = nullptr;
    float tau = 100.0f;
    int kv_heads = kV8KvHeads;
    int head_dim = kV8HeadDim;
    bool qk_norm_enabled = true;
    __nv_bfloat16* w_qkv_ablation_opt = nullptr;
    int width = 768;
};

void launch_v8_smolgen_bias_fwd(
    const SmolgenBiasConfig& cfg,
    const SmolgenBiasFwdViews& v,
    cudaStream_t stream
);

void launch_v8_smolgen_bias_bwd(
    const SmolgenBiasConfig& cfg,
    const SmolgenBiasBwdViews& v,
    cudaStream_t stream
);

// Forward Graph-SmolDiff-G1 kernel. Implementation MUST clamp
// `fmaxf(0.0f, s_max_qk)` before `__float_as_int` `atomicMax` because signed
// integer `atomicMax` orders negative IEEE-754 floats inversely.
void launch_v8_graph_smoldiff_g1_fwd(
    const SmolDiffConfig& cfg,
    const SmolDiffFwdViews& v,
    cudaStream_t stream
);

void launch_v8_graph_smoldiff_g1_bwd(
    const SmolDiffConfig& cfg,
    const SmolDiffBwdViews& v,
    cudaStream_t stream
);

void launch_v8_qk_clip_scale(const QkClipViews& v, cudaStream_t stream);

}  // namespace hydra3::kernels::v8
