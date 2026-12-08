#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

namespace hydra3::v71::kernels {

// ============================================================================
// Architecture-Neutral BF16 / Tensor-Core Kernel View Structs
// Shared by cuda/v71/arch/g4/, cuda/v71/arch/h100/, and cuda/v71/runtime/
// without cross-architecture header coupling.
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
    const __nv_bfloat16* q_norm_bf16 = nullptr;
    const __nv_bfloat16* k_norm_bf16 = nullptr;
    const __nv_bfloat16* qgkv_bf16 = nullptr;
    const __nv_bfloat16* attn_raw_bf16 = nullptr;
    const __nv_bfloat16* d_out_gated_bf16 = nullptr;
    __nv_bfloat16* dqgkv_gv_bf16_out = nullptr;  // writes G [W..2W) & V [3W..4W)
    __nv_bfloat16* dq_norm_bf16 = nullptr;  // [B, 39, W]
    __nv_bfloat16* dk_norm_bf16 = nullptr;  // [B, 39, W]
};

struct RmsNormBf16G4FwdViews {
    const float* x_in = nullptr;
    const float* gamma = nullptr;  // nullptr => parameter-free RMSNorm
    float* y_f32_out = nullptr;
    __nv_bfloat16* y_bf16_out = nullptr;  // optional fused BF16 cast output
    float* rstd_out = nullptr;  // optional [rows]
    const __nv_bfloat16* x_bf16_in = nullptr;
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
    const __nv_bfloat16* x_bf16_in = nullptr;
    __nv_bfloat16* pre_bf16_out = nullptr;
    const __nv_bfloat16* dy_bf16 = nullptr;
};

struct AttnResRmsNormBf16G4FwdViews {
    const __nv_bfloat16* v_bank_bf16 = nullptr;  // [num_sources, rows, width]
    const float* query = nullptr;  // [width]
    const float* norm_gamma = nullptr;  // [width], nullptr => 1.0
    float* x_in_f32_out = nullptr;  // optional [rows, width]
    float* ln_f32_out = nullptr;  // optional [rows, width]
    __nv_bfloat16* ln_bf16_out = nullptr;  // optional [rows, width]
    float* ln_rstd_out = nullptr;  // optional [rows]
    float* alpha_out = nullptr;  // optional [rows, total_queries] or [num_sources, rows]
    float* rstd_out = nullptr;  // optional [rows, total_queries]
    __nv_bfloat16* x_in_bf16_out = nullptr;
    bool alpha_src_major = false;  // Hopper coalesced [num_sources, rows] layout
};

struct AttnResPullPostNormBf16G4BwdViews {
    const __nv_bfloat16* v_bank_bf16 = nullptr;  // [total_queries, rows, width]
    const float* queries = nullptr;  // [total_queries, width]
    const __nv_bfloat16* dy_bank_bf16 = nullptr;  // [total_queries, rows, width]
    const float* alpha_bank = nullptr;  // [total_queries, rows, total_queries] or src-major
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
    const __nv_bfloat16* post_x_bf16_in = nullptr;
    __nv_bfloat16* coeff_bf16_out = nullptr;
    bool alpha_src_major = false;  // Hopper coalesced [total_queries, total_queries, rows] layout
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
    const __nv_bfloat16* qgkv_bf16 = nullptr;
    const __nv_bfloat16* dq_norm_bf16 = nullptr;  // [rows, W]
    const __nv_bfloat16* dk_norm_bf16 = nullptr;  // [rows, W]
};

struct AttnResDqBf16G4Views {
    const __nv_bfloat16* coeff_bf16 = nullptr;  // [num_dq, rows]
    const __nv_bfloat16* v_src_bf16 = nullptr;  // [rows, width]
    float* dq_out = nullptr;  // [num_dq, width] (accumulated +=)
    int num_dq = 0;
};

// Arch-neutral aliases for new Stage-1B / Stage-2 / future GPU backend code.
using AttnG1TcBf16FwdViews = AttnG1TcG4FwdViews;
using AttnG1TcBf16BwdViews = AttnG1TcG4BwdViews;
using RmsNormBf16FwdViews = RmsNormBf16G4FwdViews;
using RmsNormBf16BwdViews = RmsNormBf16G4BwdViews;
using GeluBf16Views = GeluBf16G4Views;
using AttnResRmsNormBf16FwdViews = AttnResRmsNormBf16G4FwdViews;
using AttnResPullPostNormBf16BwdViews = AttnResPullPostNormBf16G4BwdViews;
using QkRmsNormBf16FwdViews = QkRmsNormBf16G4FwdViews;
using QkRmsNormBf16BwdViews = QkRmsNormBf16G4BwdViews;
using AttnResDqBf16Views = AttnResDqBf16G4Views;

}  // namespace hydra3::v71::kernels

namespace hydra3::v71 {

// ============================================================================
// Architecture-Neutral Fixed-Shape BC Microbatch Graph Arguments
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
    // Optional active-row critic compaction (nullptr / 0 => full batch):
    const std::uint16_t* crit_active_idx = nullptr;
    int crit_active_count = 0;
    int crit_batch_cap = 0;
};

}  // namespace hydra3::v71
