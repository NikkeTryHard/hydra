#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace hydra3::kernels::v8 {

// Slice 1 shared base geometry constants and Tile-Smolgen bias interface.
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

}  // namespace hydra3::kernels::v8
