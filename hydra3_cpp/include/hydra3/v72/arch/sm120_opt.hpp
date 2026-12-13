#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"
#include "hydra3/v72/v72_heads.hpp"
#include "hydra3/v72/v72_model.hpp"

namespace hydra3::v72::sm120 {

// Strictly isolated runtime dispatch gate for RTX 5070 (GB205 sm_120).
// Requires an explicit V72GpuTarget to be selected first (throws if Unset).
[[nodiscard]] bool v72_use_sm120_opt();

// L2-resident backbone micro-chunk batch size for RTX 5070 (48 MB L2 cache).
// Splits Transformer backbone fwd/bwd into contiguous chunks when batch exceeds the L2 sweet spot
// while keeping Event-GRU and heads at full batch for zero latency penalty.
[[nodiscard]] int v72_sm120_backbone_chunk_batch(int batch, int swiglu_ff) noexcept;

// Descriptor-cached, top-16 runtime-autotuned cuBLASLt BF16 GEMM (sm_120 isolated).
// Supports optional C != D fused residual add epilogue (res_c != nullptr with beta = 1.0F).
void lt_gemm_bf16_sm120(
    const V72ModelWorkspace& ws,
    cublasOperation_t op_a,
    cublasOperation_t op_b,
    int m,
    int n,
    int k,
    const void* a,
    int lda,
    const void* b,
    int ldb,
    const void* c_in,
    void* d_out,
    int ldc,
    cudaDataType_t type_c,
    float beta,
    cudaStream_t stream
);

// Direct 16-edge b_graph[H, 16] G1 attention forward & backward (eliminates v8_smolgen_bias
// expansion and 168 MB/step b_shared / d_b_shared DRAM traffic).
struct AttnG1DirectGraphFwdViews {
    const __nv_bfloat16* q_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* k_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [B, 39, 4*H*64]
    const __nv_bfloat16* b_graph_bf16 = nullptr;  // optional [H, 16]
    __nv_bfloat16* attn_raw_bf16_out = nullptr;  // optional [B, 39, H*64]
    __nv_bfloat16* out_gated_bf16 = nullptr;  // [B, 39, H*64]
    float* lse_out = nullptr;  // optional [B, H, 39]
};

struct AttnG1DirectGraphBwdViews {
    const __nv_bfloat16* q_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* k_norm_bf16 = nullptr;  // [B, 39, H*64]
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [B, 39, 4*H*64]
    const __nv_bfloat16* b_graph_bf16 = nullptr;  // optional [H, 16]
    const __nv_bfloat16* attn_raw_bf16 = nullptr;  // [B, 39, H*64]
    const float* lse = nullptr;  // [B, H, 39]
    const __nv_bfloat16* d_out_gated_bf16 = nullptr;  // [B, 39, H*64]
    __nv_bfloat16* dq_norm_bf16_out = nullptr;  // [B, 39, H*64]
    __nv_bfloat16* dk_norm_bf16_out = nullptr;  // [B, 39, H*64]
    __nv_bfloat16* dqgkv_gv_bf16_out = nullptr;  // [B, 39, 4*H*64]
    float* d_b_graph_f32_io = nullptr;  // optional [H, 16] atomicAdd
};

void launch_v72_attn_g1_direct_graph_fwd_sm120(
    const AttnG1GraphConfig& cfg,
    const AttnG1DirectGraphFwdViews& v,
    cudaStream_t stream
);

void launch_v72_attn_g1_direct_graph_bwd_sm120(
    const AttnG1GraphConfig& cfg,
    const AttnG1DirectGraphBwdViews& v,
    cudaStream_t stream
);

// Fused 1-pass register-cached BlockAttnRes + optional loop_emb + Pre-Sublayer RMSNorm (W<=512, ns<=4).
struct BlockAttnResRmsNormFwdSm120Views {
    const __nv_bfloat16* sources_bf16[kV72MaxAttnResSources]{};
    const __nv_bfloat16* query_bf16 = nullptr;  // [W]
    const __nv_bfloat16* loop_emb_opt = nullptr;  // optional [W]
    const __nv_bfloat16* rms_gamma_bf16 = nullptr;  // [W]
    __nv_bfloat16* ar_out_opt = nullptr;  // optional [R, W] (nullptr in inference!)
    float* alpha_out = nullptr;  // optional [R, ns]
    float* rstd_out = nullptr;  // optional [R, ns]
    __nv_bfloat16* ln_out_bf16 = nullptr;  // [R, W]
    float* ln_rstd_out = nullptr;  // optional [R]
};

bool try_launch_v72_block_attnres_rmsnorm_fwd_sm120(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdSm120Views& v,
    cudaStream_t stream
);

// Bank-conflict-free, 1-pass register-cached BlockAttnRes BF16 backward (W<=512, ns<=4).
// Optional opts fuse residual skip read into the last slot or overwrite all slots on sub_fin.
struct BlockAttnResBwdSm120Opts {
    const __nv_bfloat16* last_skip_src_opt = nullptr;
    bool overwrite_all = false;
};

bool try_launch_v72_block_attnres_bwd_bf16_sm120(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdSm120Opts& opts,
    cudaStream_t stream
);

// Zero-SMEM-atomic persistent register-accumulating RMSNorm backward (W<=512).
bool try_launch_v72_rmsnorm_bwd_sm120(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
);

// Single-launch fused Event-GRU forward & backward recurrence (eliminates 144 launches/call
// and 76k+ FP32 SIMT SGEMM calls with exact FP32 math).
void launch_v72_event_gru_fwd_sm120(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruFwdViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
);

void launch_v72_event_gru_bwd_sm120(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
);

// Warp-per-state barrier-free PMA-4 pool fwd/bwd (W<=512, seeds==4, seq<=64).
bool try_launch_v72_pma4_pool_fwd_sm120(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
);

bool try_launch_v72_pma4_pool_bwd_sm120(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
);

// K=2 ragged candidate packing helpers for sm_120 batched PPO rollout/update (B_eff = 2*B).
struct RlPairPackOffsetsConfig {
    int batch = 0;
    std::uint32_t tc0 = 0U;
};

struct RlPairPackOffsetsViews {
    const std::uint32_t* offsets0 = nullptr;
    const std::uint32_t* offsets1 = nullptr;
    std::uint32_t* out_offsets = nullptr;
};

struct RlPairPackCandsConfig {
    std::uint32_t tc0 = 0U;
    std::uint32_t tc1 = 0U;
};

struct RlPairPackCandsViews {
    const std::int8_t* desc0 = nullptr;
    const std::int8_t* desc1 = nullptr;
    std::int8_t* desc_out = nullptr;
    const float* old0 = nullptr;
    const float* old1 = nullptr;
    float* old_out = nullptr;
    const float* ema0 = nullptr;
    const float* ema1 = nullptr;
    float* ema_out = nullptr;
    const float* bc0 = nullptr;
    const float* bc1 = nullptr;
    float* bc_out = nullptr;
    const float* qpriv0 = nullptr;
    const float* qpriv1 = nullptr;
    float* qpriv_out = nullptr;
};

void launch_v72_sm120_pack_pair_offsets(
    const RlPairPackOffsetsConfig& cfg,
    const RlPairPackOffsetsViews& v,
    cudaStream_t stream
);

void launch_v72_sm120_pack_pair_cands(
    const RlPairPackCandsConfig& cfg,
    const RlPairPackCandsViews& v,
    cudaStream_t stream
);

void launch_v72_sm120_unpack_pair_f32(
    const RlPairPackCandsConfig& cfg,
    const float* src,
    float* dst0,
    float* dst1,
    cudaStream_t stream
);

}  // namespace hydra3::v72::sm120
