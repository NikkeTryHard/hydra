#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71::kernels {

// ============================================================================
// Wave 2 G4-Only High-Throughput Kernels (RTX 5070 path stays untouched!)
// Gated at runtime by `hydra3::query_device_profile().is_g4`.
// ============================================================================

struct AttnG1TcG4FwdViews {
    const float* q_norm = nullptr;  // [B, 39, W]
    const float* k_norm = nullptr;  // [B, 39, W]
    const float* qgkv = nullptr;  // [B, 39, 4W] (G at [W..2W), V at [3W..4W))
    float* out_gated = nullptr;  // [B, 39, W] FP32 output
    __nv_bfloat16* out_gated_bf16 = nullptr;  // optional [B, 39, W] fused BF16 output
    float* lse_out = nullptr;  // optional [B, H, 39]
    float* attn_raw_out = nullptr;  // optional [B, 39, W]
    float* g1_head_stats = nullptr;  // optional [H * 4]
    // Wave 4 optional BF16 inputs/outputs (halves HBM bandwidth on G4):
    const __nv_bfloat16* q_norm_bf16 = nullptr;
    const __nv_bfloat16* k_norm_bf16 = nullptr;
    const __nv_bfloat16* qgkv_bf16 = nullptr;
    __nv_bfloat16* attn_raw_bf16_out = nullptr;
};

struct AttnG1TcG4BwdViews {
    const float* q_norm = nullptr;  // [B, 39, W]
    const float* k_norm = nullptr;  // [B, 39, W]
    const float* qgkv = nullptr;  // [B, 39, 4W]
    const float* attn_raw = nullptr;  // [B, 39, W]
    const float* lse = nullptr;  // [B, H, 39]
    const float* d_out_gated = nullptr;  // [B, 39, W]
    float* dq_norm = nullptr;  // [B, 39, W]
    float* dk_norm = nullptr;  // [B, 39, W]
    float* dqgkv = nullptr;  // [B, 39, 4W] (writes G and V slices)
    // Wave 4 optional BF16 inputs and direct G/V BF16 output:
    const __nv_bfloat16* q_norm_bf16 = nullptr;
    const __nv_bfloat16* k_norm_bf16 = nullptr;
    const __nv_bfloat16* qgkv_bf16 = nullptr;
    const __nv_bfloat16* attn_raw_bf16 = nullptr;
    const __nv_bfloat16* d_out_gated_bf16 = nullptr;
    __nv_bfloat16* dqgkv_gv_bf16_out = nullptr;  // writes G [W..2W) & V [3W..4W)
    // Wave 6 optional BF16 dQ/dK norm outputs (halves HBM traffic into QK-RMSNorm bwd):
    __nv_bfloat16* dq_norm_bf16 = nullptr;  // [B, 39, W]
    __nv_bfloat16* dk_norm_bf16 = nullptr;  // [B, 39, W]
};

// BF16 Tensor Core (mma.sync.m16n8k16) FlashAttention G1 with exact FP32 softmax & accumulation.
// Falls back cleanly to launch_v71_attn_g1_{fwd,bwd} if seq_len != 39 or head_dim != 64.
void launch_v71_attn_g1_fwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4FwdViews& v,
    cudaStream_t s
);

void launch_v71_attn_g1_bwd_tc_g4(
    const AttnG1Config& cfg,
    const AttnG1TcG4BwdViews& v,
    cudaStream_t s
);

// Fused FP32 + BF16 secondary-output epilogues eliminating standalone v71_cast_f32_to_bf16 calls.
struct RmsNormBf16G4FwdViews {
    const float* x_in = nullptr;
    const float* gamma = nullptr;  // nullptr => parameter-free RMSNorm
    float* y_f32_out = nullptr;
    __nv_bfloat16* y_bf16_out = nullptr;  // optional fused BF16 cast output
    float* rstd_out = nullptr;  // optional [rows]
    const __nv_bfloat16* x_bf16_in = nullptr;  // Wave 4 optional BF16 input
};

struct RmsNormBf16G4BwdViews {
    const float* x_in = nullptr;
    const float* gamma = nullptr;
    const float* rstd = nullptr;
    const float* dy = nullptr;
    float* dx_f32 = nullptr;
    __nv_bfloat16* dx_bf16 = nullptr;  // optional fused BF16 cast of dx
    float* dgamma = nullptr;
    float* dot_dx_x_out = nullptr;
    // Wave 5 optional BF16 inputs (halves HBM bandwidth on G4):
    const __nv_bfloat16* x_bf16_in = nullptr;
    const __nv_bfloat16* dy_bf16_in = nullptr;
};

struct GeluBf16G4Views {
    const float* x_in = nullptr;
    const float* bias = nullptr;
    float* y_f32_out = nullptr;  // fwd y or bwd dx
    __nv_bfloat16* y_bf16_out = nullptr;  // optional fused BF16 cast of y_f32_out
    float* pre_out = nullptr;  // fwd optional post-bias pre-gelu cache
    const float* dy = nullptr;  // bwd upstream grad
    float* dbias = nullptr;  // bwd optional bias grad
    // Wave 4 optional BF16 inputs/cache:
    const __nv_bfloat16* x_bf16_in = nullptr;
    __nv_bfloat16* pre_bf16_out = nullptr;
    const __nv_bfloat16* dy_bf16 = nullptr;
};

void launch_v71_rmsnorm_fwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_rmsnorm_bwd_bf16_g4(
    const RmsNormConfig& cfg,
    const RmsNormBf16G4BwdViews& v,
    cudaStream_t s
);

void launch_v71_gelu_erff_fwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_gelu_erff_bwd_bf16_g4(
    const GeluErffConfig& cfg,
    const GeluBf16G4Views& v,
    cudaStream_t s
);

// ============================================================================
// Wave 3 G4-Only Lossless Non-GEMM Fusion & BF16 Bank Kernels (RTX 5070 untouched)
// ============================================================================
struct AttnResRmsNormBf16G4FwdViews {
    const __nv_bfloat16* v_bank_bf16 = nullptr;  // [num_sources, rows, width]
    const float* query = nullptr;  // [width]
    const float* norm_gamma = nullptr;  // [width], nullptr => 1.0
    float* x_in_f32_out = nullptr;  // optional [rows, width]
    float* ln_f32_out = nullptr;  // optional [rows, width]
    __nv_bfloat16* ln_bf16_out = nullptr;  // optional [rows, width]
    float* ln_rstd_out = nullptr;  // optional [rows]
    float* alpha_out = nullptr;  // optional [rows, total_queries]
    float* rstd_out = nullptr;  // optional [rows, total_queries]
    __nv_bfloat16* x_in_bf16_out = nullptr;  // Wave 5 optional BF16 x_in cache (halves write BW)
    bool alpha_src_major = false;  // Wave H6: store alpha as [num_sources, rows] coalesced
};

struct AttnResPullPostNormBf16G4BwdViews {
    const __nv_bfloat16* v_bank_bf16 = nullptr;  // [total_queries, rows, width]
    const float* queries = nullptr;  // [total_queries, width]
    const __nv_bfloat16* dy_bank_bf16 = nullptr;  // [total_queries, rows, width]
    const float* alpha_bank = nullptr;  // [total_queries, rows, total_queries]
    const float* rstd_bank = nullptr;  // [total_queries, rows, total_queries]
    const float* mean_da_bank = nullptr;  // [total_queries, rows]
    float* dq_bank = nullptr;  // [total_queries, width]
    int src_index = 0;
    int total_queries = 0;
    const float* post_x_in = nullptr;  // [rows, width]
    const float* post_gamma = nullptr;  // [width], nullptr => 1.0
    const float* post_rstd = nullptr;  // [rows]
    float* dx_f32_out = nullptr;  // optional [rows, width]
    __nv_bfloat16* dx_bf16_out = nullptr;  // optional [rows, width]
    float* dgamma_post = nullptr;  // optional [width]
    // Wave 4 zero-atomic coeff output [n_dq, rows] & BF16 post_x input:
    const __nv_bfloat16* post_x_bf16_in = nullptr;
    __nv_bfloat16* coeff_bf16_out = nullptr;
    bool alpha_src_major = false;  // Wave H6: read alpha as [total_queries, total_queries, rows]
};

struct QkRmsNormBf16G4FwdViews {
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // [rows, 4W]
    const float* q_gamma = nullptr;  // [W]
    const float* k_gamma = nullptr;  // [W]
    __nv_bfloat16* q_norm_bf16 = nullptr;  // [rows, W]
    __nv_bfloat16* k_norm_bf16 = nullptr;  // [rows, W]
    float* q_rstd = nullptr;  // optional [rows, H]
    float* k_rstd = nullptr;  // optional [rows, H]
};

struct QkRmsNormBf16G4BwdViews {
    const float* qgkv = nullptr;  // [rows, 4W]
    const float* q_gamma = nullptr;  // [W]
    const float* k_gamma = nullptr;  // [W]
    const float* q_rstd = nullptr;  // [rows, H]
    const float* k_rstd = nullptr;  // [rows, H]
    const float* dq_norm = nullptr;  // [rows, W]
    const float* dk_norm = nullptr;  // [rows, W]
    const float* dqgkv_gv_in = nullptr;  // [rows, 4W], reads G [W..2W) & V [3W..4W)
    float* dqgkv_f32_out = nullptr;  // optional [rows, 4W]
    __nv_bfloat16* dqgkv_bf16_out = nullptr;  // optional [rows, 4W]
    float* dq_gamma = nullptr;  // optional [W]
    float* dk_gamma = nullptr;  // optional [W]
    const __nv_bfloat16* qgkv_bf16 = nullptr;  // Wave 4 optional BF16 qgkv input
    // Wave 6 optional BF16 dQ/dK inputs (halves HBM read bandwidth from FlashAttn G1 bwd):
    const __nv_bfloat16* dq_norm_bf16 = nullptr;  // [rows, W]
    const __nv_bfloat16* dk_norm_bf16 = nullptr;  // [rows, W]
};

// Wave 6 custom zero-splitK vectorized BF16 AttnRes dQ reduction (replaces slow 32x32 WMMA):
// Computes dq_out[q, c] += sum_{r=0..rows-1} coeff_bf16[q, r] * v_src_bf16[r, c] in FP32.
struct AttnResDqBf16G4Views {
    const __nv_bfloat16* coeff_bf16 = nullptr;  // [num_dq, rows]
    const __nv_bfloat16* v_src_bf16 = nullptr;  // [rows, width]
    float* dq_out = nullptr;  // [num_dq, width] (accumulated +=)
    int num_dq = 0;
};

void launch_v71_attnres_dq_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResDqBf16G4Views& v,
    cudaStream_t s
);

void launch_v71_attnres_rmsnorm_fwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResRmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_attnres_pull_postnorm_bwd_bf16_g4(
    const SublayerAttnResConfig& cfg,
    const AttnResPullPostNormBf16G4BwdViews& v,
    cudaStream_t s
);

void launch_v71_qk_rmsnorm_fwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4FwdViews& v,
    cudaStream_t s
);

void launch_v71_qk_rmsnorm_bwd_bf16_g4(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBf16G4BwdViews& v,
    cudaStream_t s
);

}  // namespace hydra3::v71::kernels

namespace hydra3::v71 {

// ============================================================================
// Bucketed CUDA Graph Runner for Fixed-Shape v7.1 BC Microbatches (G4 only)
// ============================================================================
struct V71BcGraphMicroArgs {
    const V71PolicyParams* params = nullptr;
    V71PolicyTrainer* trainer = nullptr;
    V71TrainWorkspace* tws = nullptr;
    V71OptimState* optim = nullptr;

    // Fixed device pointers from MbGpuBufs:
    const float* tok = nullptr;
    const std::int8_t* desc = nullptr;
    const std::uint32_t* off = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* ch = nullptr;
    const float* st4 = nullptr;
    const float* aw = nullptr;
    const std::uint8_t* b1 = nullptr;
    const std::uint8_t* b2a = nullptr;
    const std::uint64_t* b2b = nullptr;
    const float* b3d = nullptr;
    const std::uint8_t* b3c = nullptr;
    float* d_logits = nullptr;
    float* d_val4 = nullptr;
    float* d_b1 = nullptr;
    float* d_b2a = nullptr;
    float* d_b2b = nullptr;
    float* d_b3_hl = nullptr;
    float* d_b3_cls = nullptr;
    float* d_losses = nullptr;

    int batch = 0;
    int actual_cands = 0;
    int max_cands = 0;
    bool has_belief = false;
    bool zero_grad_first = false;
    float value_coef = 0.5F;
    float label_smoothing = 0.015F;
    float w_b1 = 0.10F;
    float w_b2a = 0.05F;
    float w_b2b = 0.10F;
    float w_b3_hl = 0.15F;
    float w_b3_cls = 0.10F;
    bool detach_critic_enc = false;
    // Optional Wave H5 Hopper active-row critic compaction (nullptr / 0 => full batch):
    const std::uint16_t* crit_active_idx = nullptr;
    int crit_active_count = 0;
    int crit_batch_cap = 0;
};

class V71BcGraphRunnerG4 {
public:
    V71BcGraphRunnerG4();
    ~V71BcGraphRunnerG4();
    V71BcGraphRunnerG4(const V71BcGraphRunnerG4&) = delete;
    V71BcGraphRunnerG4& operator=(const V71BcGraphRunnerG4&) = delete;
    V71BcGraphRunnerG4(V71BcGraphRunnerG4&&) = delete;
    V71BcGraphRunnerG4& operator=(V71BcGraphRunnerG4&&) = delete;

    // Executes forward -> BC/belief/HL losses -> backward, using bucketed CUDA Graphs
    // when active (falls back cleanly to eager on warmup/overflow/capture failure).
    void run_microbatch(const V71BcGraphMicroArgs& args, cudaStream_t stream);

    void invalidate();
    void reset_scorer_zeroed() noexcept;
    [[nodiscard]] std::uint64_t graph_replays() const noexcept;
    [[nodiscard]] std::uint64_t eager_fallbacks() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hydra3::v71
