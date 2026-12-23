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

namespace hydra3::v72::gh200 {

// Strictly isolated runtime dispatch gate for NVIDIA Grace Hopper GH200 (sm_90a, 132 SMs,
// 120 GB HBM3e @ 4.8 TB/s, 50 MB L2, 228 KB SMEM/SM, 989 TFLOPS BF16 WGMMA).
// Requires an explicit V72GpuTarget to be selected first (throws if Unset).
[[nodiscard]] bool v72_use_gh200_opt();

// Hopper GH200 backbone chunking policy: caps training at B_chunk<=1024 (M=39,936 tokens,
// <31 MB activations staying L2-resident inside GH200's 50 MB L2 while saturating all 132 SMs
// with WGMMA) and inference/rollout at B_chunk<=256 (M=9,984, keeping weights + transient slot-0
// activations 100% L2-hot).
[[nodiscard]] int v72_gh200_backbone_chunk_batch(int batch, int swiglu_ff) noexcept;
[[nodiscard]] int v72_gh200_infer_chunk_batch(int batch, int swiglu_ff) noexcept;

// Recommended cuBLASLt workspace size for GH200 Hopper WGMMA split-K / persistent cluster kernels.
[[nodiscard]] std::size_t v72_gh200_cublas_ws_bytes() noexcept;

// Descriptor-cached, top-32 runtime-autotuned cuBLASLt BF16 WGMMA GEMM (sm_90a isolated).
// Supports optional C != D fused residual add epilogue (c_in != d_out with beta = 1.0F)
// and 1024 MiB autotune buffer cap for large B=512..2048 GH200 batches.
void lt_gemm_bf16_gh200(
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

// Fused Hopper sm_90a QK-RMSNorm + Direct 16-edge b_graph[H, 16] G1 Attention Forward & Backward.
// Eliminates separate v72_qk_rmsnorm_{fwd,bwd} kernels and 100% of q_norm/k_norm/dq_norm/dk_norm
// (plus optional DF1b attn_raw) HBM traffic, while using persistent per-head CTAs + __constant__
// 39x39 edge LUT + 1-atomic-per-CTA epilogue to eliminate global atomicAdd contention.
struct AttnG1FusedQkGraphConfig {
    int batch = 0;
    int seq_len = 39;
    int heads = 6;
    int head_dim = 64;
    float rms_eps = 1.0e-5F;
    int num_edges = 16;  // 16 (standard v7.2) or 24 (M4a directed S3-equivariant)
};

struct AttnG1FusedQkGraphFwdGh200Views {
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [B, 39, 4*H*64]
    const __nv_bfloat16* gamma_q_bf16 = nullptr;  // [H*64]
    const __nv_bfloat16* gamma_k_bf16 = nullptr;  // [H*64]
    const __nv_bfloat16* b_graph_bf16 = nullptr;  // optional [H, 16]
    __nv_bfloat16* attn_raw_bf16_out = nullptr;  // optional [B, 39, H*64] (nullptr for DF1b)
    __nv_bfloat16* out_gated_bf16 = nullptr;  // [B, 39, H*64]
    float* lse_out = nullptr;  // optional [B, H, 39]
    float* rstd_q_out = nullptr;  // optional [B*39, H]
    float* rstd_k_out = nullptr;  // optional [B*39, H]
};

struct AttnG1FusedQkGraphBwdGh200Views {
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [B, 39, 4*H*64]
    const __nv_bfloat16* gamma_q_bf16 = nullptr;  // [H*64]
    const __nv_bfloat16* gamma_k_bf16 = nullptr;  // [H*64]
    const __nv_bfloat16* b_graph_bf16 = nullptr;  // optional [H, 16]
    const __nv_bfloat16* attn_raw_bf16 =
        nullptr;  // optional [B, 39, H*64] (nullptr -> DF1b recompute)
    const float* lse = nullptr;  // [B, H, 39]
    const float* rstd_q = nullptr;  // optional [B*39, H]
    const float* rstd_k = nullptr;  // optional [B*39, H]
    const __nv_bfloat16* d_out_gated_bf16 = nullptr;  // [B, 39, H*64]
    __nv_bfloat16* dqgkv_bf16_out = nullptr;  // [B, 39, 4*H*64] (writes all Q,G,K,V grads)
    float* dgamma_q_f32_io = nullptr;  // optional [H*64] accumulated
    float* dgamma_k_f32_io = nullptr;  // optional [H*64] accumulated
    float* d_b_graph_f32_io = nullptr;  // optional [H, 16] accumulated
};

bool try_launch_v72_attn_g1_fused_qk_graph_fwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphFwdGh200Views& v,
    cudaStream_t stream
);

bool try_launch_v72_attn_g1_fused_qk_graph_bwd_gh200(
    const AttnG1FusedQkGraphConfig& cfg,
    const AttnG1FusedQkGraphBwdGh200Views& v,
    cudaStream_t stream
);

// Fused 1-pass register-cached BlockAttnRes + optional loop_emb + Pre-Sublayer RMSNorm (W<=512, ns<=4).
struct BlockAttnResRmsNormFwdGh200Views {
    const __nv_bfloat16* sources_bf16[kV72MaxAttnResSources]{};
    const __nv_bfloat16* query_bf16 = nullptr;  // [W]
    const __nv_bfloat16* loop_emb_opt = nullptr;  // optional [W]
    const __nv_bfloat16* rms_gamma_bf16 = nullptr;  // [W]
    __nv_bfloat16* ar_out_opt = nullptr;  // optional [R, W] (nullptr in inference)
    float* alpha_out = nullptr;  // optional [R, ns]
    float* rstd_out = nullptr;  // optional [R, ns]
    __nv_bfloat16* ln_out_bf16 = nullptr;  // [R, W]
    float* ln_rstd_out = nullptr;  // optional [R]
};

bool try_launch_v72_block_attnres_rmsnorm_fwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormFwdGh200Views& v,
    cudaStream_t stream
);

// Bank-conflict-free, 132-SM Hopper-scaled BlockAttnRes BF16 backward (W<=512, ns<=4).
struct BlockAttnResBwdGh200Opts {
    const __nv_bfloat16* last_skip_src_opt = nullptr;
    bool overwrite_all = false;
};

bool try_launch_v72_block_attnres_bwd_bf16_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResV72BwdBf16Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
);

// Zero-SMEM-atomic 132-SM persistent register-accumulating RMSNorm backward (W<=512).
bool try_launch_v72_rmsnorm_bwd_gh200(
    const RmsNormV72Config& cfg,
    const RmsNormV72BwdViews& v,
    cudaStream_t stream
);

// Fused zero-ar_out BlockAttnRes + Pre-Sublayer RMSNorm (+ optional loop_emb) backward (W==384, ns<=4).
// Recomputes ar_out in FP32 registers directly from sources_bf16 + alpha (+ loop_emb_opt),
// eliminating both the forward ar_out HBM write and backward ar_out/d_ar_out HBM passes.
struct BlockAttnResRmsNormBwdGh200Views {
    const __nv_bfloat16* sources_bf16[kV72MaxAttnResSources]{};
    const __nv_bfloat16* query_bf16 = nullptr;  // [W]
    const __nv_bfloat16* loop_emb_opt = nullptr;  // optional [W]
    const __nv_bfloat16* rms_gamma_bf16 = nullptr;  // [W]
    const __nv_bfloat16* d_ln_out_bf16 = nullptr;  // [R, W]
    const float* alpha = nullptr;  // [R, ns]
    const float* rstd_src = nullptr;  // [R, ns]
    const float* ln_rstd = nullptr;  // [R]
    __nv_bfloat16* d_sources_bf16_io[kV72MaxAttnResSources]{};
    float* d_query_f32_io = nullptr;  // optional [W] accumulated via red.v4.f32
    float* d_rms_gamma_f32_io = nullptr;  // optional [W] accumulated via red.v4.f32
    float* d_loop_emb_f32_io = nullptr;  // optional [W] accumulated via red.v4.f32
};

bool try_launch_v72_block_attnres_rmsnorm_bwd_gh200(
    const BlockAttnResV72Config& cfg,
    const BlockAttnResRmsNormBwdGh200Views& v,
    const BlockAttnResBwdGh200Opts& opts,
    cudaStream_t stream
);

// Fused Stem Fuse-Add + Stem RMSNorm forward (W==384; skips stem_pre write when stem_pre_out_opt==nullptr).
struct StemFuseRmsNormFwdGh200Config {
    int batch = 0;
    int seq_len = 39;
    int width = 384;
    float eps = 1.0e-6F;
};

struct StemFuseRmsNormFwdGh200Views {
    const __nv_bfloat16* spatial_proj = nullptr;  // [B, 39, W]
    const __nv_bfloat16* event_proj = nullptr;  // optional [B, 39, W]
    const __nv_bfloat16* role_emb = nullptr;  // [39, W]
    const __nv_bfloat16* gamma = nullptr;  // [W]
    __nv_bfloat16* stem_pre_out_opt = nullptr;  // optional [B, 39, W] (nullptr in inference)
    __nv_bfloat16* y_out = nullptr;  // [B, 39, W]
    float* rstd_out = nullptr;  // optional [B*39]
    const __nv_bfloat16* ext_proj = nullptr;  // optional [B, 39, W] (wire_version >= 7 stem.w_ext)
};

bool try_launch_v72_stem_fuse_rmsnorm_fwd_gh200(
    const StemFuseRmsNormFwdGh200Config& cfg,
    const StemFuseRmsNormFwdGh200Views& v,
    cudaStream_t stream
);

// Vectorized 128-bit Hopper FP32 -> BF16 cast (16 floats -> 2x st.global.v4.u32/thread).
bool try_launch_v72_f32_to_bf16_gh200(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::size_t numel,
    cudaStream_t stream
);

// Single-launch fused Event-GRU forward & backward recurrence (N=8 batch-tile transposed m16n8k16
// -> 128..256 CTAs saturating all 132 GH200 SMs at B=1024..2048).
void launch_v72_event_gru_fwd_gh200(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruFwdViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
);

void launch_v72_event_gru_bwd_gh200(
    cublasHandle_t cublas,
    const EventGruConfig& cfg,
    const EventGruWeights& w,
    const EventGruGradViews& v,
    const EventGruWorkspace& ws,
    cudaStream_t stream
);

// 132-SM high-occupancy PMA-4 pool fwd/bwd & vectorized EditScorer backward (W<=512, seeds==4).
bool try_launch_v72_pma4_pool_fwd_gh200(
    const Pma4V72Config& cfg,
    const Pma4V72FwdViews& v,
    cudaStream_t stream
);

bool try_launch_v72_pma4_pool_bwd_gh200(
    const Pma4V72Config& cfg,
    const Pma4V72BwdViews& v,
    cudaStream_t stream
);

bool try_launch_v72_edit_scorer_fwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72FwdViews& v,
    cudaStream_t stream
);

bool try_launch_v72_edit_scorer_bwd_gh200(
    const EditScorerV72Config& cfg,
    const EditScorerV72BwdViews& v,
    cudaStream_t stream
);

// Vectorized 128-bit Hopper SiLU + bias backward with red.global.v4.f32 epilogue.
struct SiluBiasBwdGh200Config {
    int rows = 0;
    int cols = 384;
};

struct SiluBiasBwdGh200Views {
    const __nv_bfloat16* pre = nullptr;
    const __nv_bfloat16* d_act = nullptr;
    __nv_bfloat16* d_pre_out = nullptr;
    float* d_bias_f32_io = nullptr;
};

bool try_launch_v72_silu_bias_bwd_gh200(
    const SiluBiasBwdGh200Config& cfg,
    const SiluBiasBwdGh200Views& v,
    cudaStream_t stream
);

// K=2 ragged candidate packing helpers for GH200 batched PPO/DDP rollout & update (B_eff = 2*B).
struct RlPairPackOffsetsGh200Config {
    int batch = 0;
    std::uint32_t tc0 = 0U;
};

struct RlPairPackOffsetsGh200Views {
    const std::uint32_t* offsets0 = nullptr;
    const std::uint32_t* offsets1 = nullptr;
    std::uint32_t* out_offsets = nullptr;
};

struct RlPairPackCandsGh200Config {
    std::uint32_t tc0 = 0U;
    std::uint32_t tc1 = 0U;
};

struct RlPairPackCandsGh200Views {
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

void launch_v72_gh200_pack_pair_offsets(
    const RlPairPackOffsetsGh200Config& cfg,
    const RlPairPackOffsetsGh200Views& v,
    cudaStream_t stream
);

void launch_v72_gh200_pack_pair_cands(
    const RlPairPackCandsGh200Config& cfg,
    const RlPairPackCandsGh200Views& v,
    cudaStream_t stream
);

void launch_v72_gh200_unpack_pair_f32(
    const RlPairPackCandsGh200Config& cfg,
    const float* src,
    float* dst0,
    float* dst1,
    cudaStream_t stream
);

}  // namespace hydra3::v72::gh200
