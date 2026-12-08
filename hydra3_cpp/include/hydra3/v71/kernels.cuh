#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::v71::kernels {

// ---------------------------------------------------------------------------
// 1. RMSNorm (weighted or parameter-free) & Exact erff GELU & QK-RMSNorm
// ---------------------------------------------------------------------------
struct RmsNormConfig {
    int rows = 0;
    int width = 0;
    float eps = 1.0e-6F;
    bool accumulate_dx = false;
};

struct RmsNormFwdViews {
    const float* x_in = nullptr;
    const float* gamma = nullptr;  // nullptr => parameter-free RMSNorm
    float* y_out = nullptr;
    float* rstd_out = nullptr;  // [rows] optional
};

struct RmsNormBwdViews {
    const float* x_in = nullptr;
    const float* gamma = nullptr;  // nullptr => parameter-free RMSNorm
    const float* rstd = nullptr;  // [rows]
    const float* dy = nullptr;
    float* dx = nullptr;
    float* dgamma = nullptr;  // nullptr when gamma == nullptr
    float* dot_dx_x_out = nullptr;  // optional [rows]: writes dot(dx_row, x_in_row)
};

void launch_v71_rmsnorm_fwd(const RmsNormConfig& cfg, const RmsNormFwdViews& v, cudaStream_t s);
void launch_v71_rmsnorm_bwd(const RmsNormConfig& cfg, const RmsNormBwdViews& v, cudaStream_t s);

struct GeluErffConfig {
    int rows = 0;
    int width = 0;
    bool has_bias = false;
};

struct GeluErffViews {
    const float* x_in = nullptr;  // pre-bias / pre-gelu
    const float* bias = nullptr;  // optional [width]
    float* y_out = nullptr;  // fwd output or bwd dx
    float* pre_out = nullptr;  // fwd optional post-bias pre-gelu cache
    const float* dy = nullptr;  // bwd upstream grad
    float* dbias = nullptr;  // bwd optional bias grad (accumulated)
};

void launch_v71_gelu_erff_fwd(const GeluErffConfig& cfg, const GeluErffViews& v, cudaStream_t s);
void launch_v71_gelu_erff_bwd(const GeluErffConfig& cfg, const GeluErffViews& v, cudaStream_t s);

struct QkRmsNormConfig {
    int rows = 0;  // B * T
    int heads = 0;
    int head_dim = 0;
    int qgkv_stride = 0;  // 4 * W (layout: [Q(W), G(W), K(W), V(W)])
    float eps = 1.0e-6F;
};

struct QkRmsNormFwdViews {
    const float* qgkv_in = nullptr;
    const float* q_gamma = nullptr;  // [W]
    const float* k_gamma = nullptr;  // [W]
    float* q_norm_out = nullptr;  // [rows, W]
    float* k_norm_out = nullptr;  // [rows, W]
    float* q_rstd_out = nullptr;  // [rows, H]
    float* k_rstd_out = nullptr;  // [rows, H]
};

struct QkRmsNormBwdViews {
    const float* qgkv_in = nullptr;
    const float* q_gamma = nullptr;
    const float* k_gamma = nullptr;
    const float* q_rstd = nullptr;
    const float* k_rstd = nullptr;
    const float* dq_norm = nullptr;
    const float* dk_norm = nullptr;
    float* dqgkv_out = nullptr;  // writes Q and K slices in-place
    float* dq_gamma = nullptr;  // accumulated [W]
    float* dk_gamma = nullptr;  // accumulated [W]
};

void launch_v71_qk_rmsnorm_fwd(
    const QkRmsNormConfig& cfg,
    const QkRmsNormFwdViews& v,
    cudaStream_t s
);
void launch_v71_qk_rmsnorm_bwd(
    const QkRmsNormConfig& cfg,
    const QkRmsNormBwdViews& v,
    cudaStream_t s
);

// ---------------------------------------------------------------------------
// 2. FP32 Flash SDPA (T=39) + Post-SDPA Elementwise G1 + Health Diagnostics
// ---------------------------------------------------------------------------
struct AttnG1Config {
    int batch = 0;
    int seq_len = 39;
    int heads = 8;
    int head_dim = 64;
    bool compute_health = false;
};

struct AttnG1FwdViews {
    const float* q_norm = nullptr;  // [B, T, W]
    const float* k_norm = nullptr;  // [B, T, W]
    const float* qgkv = nullptr;  // [B, T, 4W]: G at [W..2W), V at [3W..4W)
    float* out_gated = nullptr;  // [B, T, W]: y * sigmoid(G)
    float* lse_out = nullptr;  // [B, H, T] optional (for bwd)
    float* attn_raw_out = nullptr;  // [B, T, W] optional pre-gate SDPA output (for bwd)
    float* g1_head_stats = nullptr;  // [H * 4]: sum, sum_sq, sat_lo(<0.05), sat_hi(>0.95)
};

struct AttnG1BwdViews {
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* qgkv = nullptr;
    const float* attn_raw = nullptr;
    const float* lse = nullptr;
    const float* dout_gated = nullptr;
    float* dq_norm = nullptr;  // [B, T, W]
    float* dk_norm = nullptr;  // [B, T, W]
    float* dqgkv = nullptr;  // writes dG at [W..2W) and dV at [3W..4W)
};

void launch_v71_attn_g1_fwd(const AttnG1Config& cfg, const AttnG1FwdViews& v, cudaStream_t s);
void launch_v71_attn_g1_bwd(const AttnG1Config& cfg, const AttnG1BwdViews& v, cudaStream_t s);

// ---------------------------------------------------------------------------
// 3. 1-Pass Online-Softmax FlashAttnRes Fwd + Atomic-Free Exact-Pull Bwd
// ---------------------------------------------------------------------------
struct SublayerAttnResConfig {
    int rows = 0;  // B * T
    int width = 0;
    int num_sources = 0;  // k in [1..17] (up to 2L+1)
    int total_queries = 0;  // for Exact-Pull bwd: total consumer queries reading V_bank
    float rms_eps = 1.0e-6F;
};

struct SublayerAttnResFwdViews {
    const float* v_bank = nullptr;  // [num_sources, rows, width] contiguous FP32
    const float* query = nullptr;  // [width]
    float* out = nullptr;  // [rows, width]
    float* alpha_out = nullptr;  // [rows, num_sources] optional (saved for Exact-Pull bwd)
    float* rstd_out = nullptr;  // [rows, num_sources] optional (saved for Exact-Pull bwd)
};

struct SublayerAttnResBwdViews {
    const float* v_bank = nullptr;  // [max_sources, rows, width]
    const float* queries = nullptr;  // [total_queries, width]
    const float* dy_bank = nullptr;  // [total_queries, rows, width]
    const float* alpha_bank = nullptr;  // [total_queries, rows, max_sources] (padded stride)
    const float* rstd_bank = nullptr;  // [total_queries, rows, max_sources]
    float* dv_bank = nullptr;  // [max_sources, rows, width] accumulated or overwritten
    float* dq_bank = nullptr;  // [total_queries, width] accumulated
    int src_index = 0;  // for single-query or Exact-Pull per-source dispatch
    int max_sources = 17;
    bool accumulate_dv = false;
    const float* mean_da_bank = nullptr;  // optional [total_queries, rows]: dot(dy_q, y_q)
};

// Forward: 1-pass online-softmax FlashAttnRes with 1/sqrt(W) query-key scaling.
void launch_v71_sublayer_attnres_fwd(
    const SublayerAttnResConfig& cfg,
    const SublayerAttnResFwdViews& v,
    cudaStream_t s
);

struct SublayerAttnResSingleBwdViews {
    const float* v_bank = nullptr;
    const float* query = nullptr;
    const float* alpha = nullptr;
    const float* rstd = nullptr;
    const float* dy = nullptr;
    float* dv_bank = nullptr;
    float* dq_out = nullptr;
    bool accumulate_dv = false;
};

// Single-query backward (dQ + scatter/accum into dV[0..num_sources-1]) for unit/gradcheck.
void launch_v71_sublayer_attnres_bwd(
    const SublayerAttnResConfig& cfg,
    const SublayerAttnResSingleBwdViews& v,
    cudaStream_t s
);
// Atomic-free Exact-Pull backward across all queries reading source `src_index`.
void launch_v71_sublayer_attnres_pull_bwd(
    const SublayerAttnResConfig& cfg,
    const SublayerAttnResBwdViews& v,
    cudaStream_t s
);

// ---------------------------------------------------------------------------
// 4. Cleaned v7.1 Edit Scorer + Gemma-2 Logit Soft-Cap (C=18)
// ---------------------------------------------------------------------------
struct ScorerEditV71Config {
    int batch = 0;
    int total_cands = 0;
    int cand_cap = 0;
    int width = 512;
    int token_width = 64;
    float logit_softcap = 18.0F;
    float rms_eps = 1.0e-6F;
};

struct ScorerEditV71FwdViews {
    const float* tokens_f32 = nullptr;  // [B, 39, token_width] (col0 raw 0..4, col1 raw 0..1)
    const float* enc_h = nullptr;  // [B, 39, W]
    const std::int8_t* desc_i8 = nullptr;  // [cand_cap, 16]
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const float* kind_emb = nullptr;  // [13, W]
    const float* null_tile = nullptr;  // [W]
    float* edit_in_out = nullptr;  // [cand_cap, 6W] (padded rows strictly zeroed!)
    float* desc_in_out = nullptr;  // [cand_cap, 4W] (padded rows strictly zeroed!)
    // Wave 6 optional direct BF16 outputs (eliminates standalone f32->bf16 cast on G4 Bf16Sr):
    __nv_bfloat16* edit_in_bf16_out = nullptr;  // [cand_cap, 6W]
    __nv_bfloat16* desc_in_bf16_out = nullptr;  // [cand_cap, 4W]
};

struct ScorerEditV71BwdViews {
    const float* tokens_f32 = nullptr;
    const float* enc_h = nullptr;
    const std::int8_t* desc_i8 = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const float* d_edit_in = nullptr;  // [cand_cap, 6W]
    const float* d_desc_in = nullptr;  // [cand_cap, 4W]
    float* d_enc_h = nullptr;  // [B, 39, W] (accumulated via SMEM reduction, zero global atomic!)
    float* d_kind_emb = nullptr;  // [13, W] (accumulated)
    float* d_null_tile = nullptr;  // [W] (accumulated)
};

void launch_v71_scorer_edit_gather_fwd(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71FwdViews& v,
    cudaStream_t s
);
void launch_v71_scorer_edit_gather_bwd(
    const ScorerEditV71Config& cfg,
    const ScorerEditV71BwdViews& v,
    cudaStream_t s
);

struct SoftCapConfig {
    int total_cands = 0;
    int cand_cap = 0;
    int width = 512;
    float softcap = 18.0F;
    float rms_eps = 1.0e-6F;
};

struct SoftCapFwdViews {
    const float* h1 = nullptr;  // [cand_cap, W]
    const float* w3 = nullptr;  // [W] (no bias!)
    float* h1_rstd_out = nullptr;  // [cand_cap]
    float* z_raw_out = nullptr;  // [cand_cap]
    float* logits_out = nullptr;  // [cand_cap]: C * tanhf(z_raw / C), zeroed for >= total_cands
};

struct SoftCapBwdViews {
    const float* h1 = nullptr;
    const float* w3 = nullptr;
    const float* h1_rstd = nullptr;
    const float* z_raw = nullptr;
    const float* d_logits = nullptr;
    float* dh1_out = nullptr;  // [cand_cap, W]
    float* dw3_out = nullptr;  // [W] accumulated
};

void launch_v71_scorer_dot_softcap_fwd(
    const SoftCapConfig& cfg,
    const SoftCapFwdViews& v,
    cudaStream_t s
);
void launch_v71_scorer_dot_softcap_bwd(
    const SoftCapConfig& cfg,
    const SoftCapBwdViews& v,
    cudaStream_t s
);

// ---------------------------------------------------------------------------
// 5. PMA-4 + FP32 SimBaV2 + Weighted HL-Gauss Critic + C1 Privileged Residual
// ---------------------------------------------------------------------------
struct Pma4Config {
    int batch = 0;
    int seq_len = 39;
    int seeds = 4;
    int heads = 8;
    int head_dim = 64;
};

struct Pma4FwdViews {
    const float* seed_q = nullptr;  // [seeds, W]
    const float* k_proj = nullptr;  // [B, T, W]
    const float* v_proj = nullptr;  // [B, T, W]
    float* pooled_out = nullptr;  // [B, seeds * W]
    float* attn_probs = nullptr;  // [B, H, seeds, T] optional (for bwd)
};

struct Pma4BwdViews {
    const float* seed_q = nullptr;
    const float* k_proj = nullptr;
    const float* v_proj = nullptr;
    const float* attn_probs = nullptr;
    const float* d_pooled = nullptr;  // [B, seeds * W]
    float* d_seed_q = nullptr;  // [seeds, W] accumulated
    float* d_k_proj = nullptr;  // [B, T, W]
    float* d_v_proj = nullptr;  // [B, T, W]
};

void launch_v71_pma4_fwd(const Pma4Config& cfg, const Pma4FwdViews& v, cudaStream_t s);
void launch_v71_pma4_bwd(const Pma4Config& cfg, const Pma4BwdViews& v, cudaStream_t s);

struct SimBaV2V71Config {
    int batch = 0;
    int width = 512;
    float eps = 1.0e-6F;
};

struct SimBaV2V71FwdViews {
    const float* x_in = nullptr;  // [B, W]
    const float* residual = nullptr;  // [B, W]
    const float* alpha = nullptr;  // [W]
    float* out = nullptr;  // [B, W] L2-normalized lerp
    float* inv_norm_out = nullptr;  // [B] saved for bwd
};

struct SimBaV2V71BwdViews {
    const float* x_in = nullptr;
    const float* residual = nullptr;
    const float* alpha = nullptr;
    const float* inv_norm = nullptr;
    const float* dout = nullptr;
    float* dx_in = nullptr;
    float* dresidual = nullptr;
    float* dalpha = nullptr;  // [W] accumulated
};

void launch_v71_simbav2_fwd(
    const SimBaV2V71Config& cfg,
    const SimBaV2V71FwdViews& v,
    cudaStream_t s
);
void launch_v71_simbav2_bwd(
    const SimBaV2V71Config& cfg,
    const SimBaV2V71BwdViews& v,
    cudaStream_t s
);

struct SimBaV2WeightProjConfig {
    int rows = 0;
    int cols = 0;
    float eps = 1.0e-8F;
};

struct SimBaV2WeightProjViews {
    float* weight_f32 = nullptr;  // [rows, cols]
    __nv_bfloat16* weight_bf16 = nullptr;  // optional [rows, cols]
    const std::uint32_t* nonfinite_flag = nullptr;  // optional [1]; skip if != 0
    const float* grad_f32 = nullptr;  // optional [rows, cols]; skip bit-exact unit rows if grad==0
};

void launch_v71_simbav2_weight_l2_proj(
    const SimBaV2WeightProjConfig& cfg,
    const SimBaV2WeightProjViews& v,
    cudaStream_t s
);

struct HlGaussV71Config {
    int batch = 0;
    int num_bins = 21;
    float v_min = -1.0F;
    float v_max = 1.0F;
    float sigma = 0.075F;
    float loss_weight = 1.0F;
};

struct HlGaussV71Views {
    const float* logits = nullptr;  // [B, num_bins]
    const float* targets = nullptr;  // [B]
    const float* weights = nullptr;  // optional [B]; normalizes by 1/sum(weights)!
    float* d_logits = nullptr;  // [B, num_bins]
    float* d_loss_out = nullptr;  // [1] accumulated weighted mean loss
    float* expected_out = nullptr;  // optional [B] expected value
};

void launch_v71_hl_gauss_loss_bwd(
    const HlGaussV71Config& cfg,
    const HlGaussV71Views& v,
    cudaStream_t s
);

// ---------------------------------------------------------------------------
// 6. Separate-Bilinear MEAN-Reduced Belief Heads (B1, B2a, B2b, B3)
// ---------------------------------------------------------------------------
struct BeliefV71Config {
    int batch = 0;
    int rank = 128;
    float w_b1 = 0.0F;
    float w_b2a = 0.0F;
    float w_b2b = 0.0F;
    float w_b3_hl = 0.0F;
    float w_b3_cls = 0.0F;
    int b3_bins = 21;
    int b3_classes = 4;
};

struct BeliefV71FwdViews {
    const float* b1_tile = nullptr;  // [B, 34, R]
    const float* b1_seat =
        nullptr;  // [B, 4, R] (rel 0..3 -> 4 ownership classes: self/s1/s2/s3 or wall)
    const float* b1_bias = nullptr;  // [4]
    const float* b2b_tile = nullptr;  // [B, 34, R] (SEPARATE projection from B1!)
    const float* b2b_seat = nullptr;  // [B, 3, R] (opp rel 1..3)
    const float* b2b_bias = nullptr;  // [1]
    float* b1_logits_out = nullptr;  // [B, 34, 4]
    float* b2b_logits_out = nullptr;  // [B, 3, 34]
};

struct BeliefV71LossViews {
    const float* b1_logits = nullptr;  // [B, 34, 4]
    const std::uint8_t* b1_target = nullptr;  // [B, 34] in {0..3}, 255 = ignore
    const float* b2a_logits = nullptr;  // [B, 3]
    const std::uint8_t* b2a_target = nullptr;  // [B, 3] in {0, 1}, 255 = ignore
    const float* b2b_logits = nullptr;  // [B, 3, 34]
    const std::uint64_t* b2b_wait_mask = nullptr;  // [B, 3] 34-bit wait bitmask per opp
    const float* row_weights = nullptr;  // optional [B]
    float* db1_logits = nullptr;  // [B, 34, 4]
    float* db2a_logits = nullptr;  // [B, 3]
    float* db2b_logits = nullptr;  // [B, 3, 34]
    float* d_losses_out = nullptr;  // [3]: mean B1, B2a, B2b losses
};

struct BeliefV71BwdViews {
    const float* b1_tile = nullptr;
    const float* b1_seat = nullptr;
    const float* b2b_tile = nullptr;
    const float* b2b_seat = nullptr;
    const float* db1_logits = nullptr;
    const float* db2b_logits = nullptr;
    float* db1_tile = nullptr;
    float* db1_seat = nullptr;
    float* db1_bias = nullptr;
    float* db2b_tile = nullptr;
    float* db2b_seat = nullptr;
    float* db2b_bias = nullptr;
};

void launch_v71_belief_bilinear_fwd(
    const BeliefV71Config& cfg,
    const BeliefV71FwdViews& v,
    cudaStream_t s
);
void launch_v71_belief_bilinear_bwd(
    const BeliefV71Config& cfg,
    const BeliefV71BwdViews& v,
    cudaStream_t s
);
void launch_v71_belief_loss_bwd(
    const BeliefV71Config& cfg,
    const BeliefV71LossViews& v,
    cudaStream_t s
);

// ---------------------------------------------------------------------------
// 7. Pure-FP32 Cautious-AdamW + Fair Cast SR & MuonClip/Pion
// ---------------------------------------------------------------------------
struct CautiousAdamWConfig {
    std::size_t total_numel = 0U;
    std::uint32_t step = 1U;
    float lr_enc = 3.0e-4F;
    float lr_scorer = 3.0e-4F;
    float lr_critic = 3.0e-4F;
    float beta1 = 0.9F;
    float beta2 = 0.95F;
    float eps = 1.0e-8F;
    float weight_decay = 0.01F;
    float anchor_wd = 0.0F;
    float max_grad_norm = 1.0F;
    bool cautious = true;
    bool fair_cast_sr = false;  // Fair Cast Stochastic Rounding (arXiv:2610.41073)
    std::uint64_t sr_seed = 0ULL;
    float weight_decay_critic = -1.0F;  // < 0 inherits weight_decay for LrGroup::Critic
    float norm_wd = 0.0F;  // L2-Init decay toward 1.0 for apply_wd_mask == 2
    bool cautious_wd = false;  // false = standard decoupled WD (g != 0 guard when cautious)
    float grad_scale = 1.0F;  // fused gradient scale (eliminates separate grad-scale sweep)
};

struct AdamWMetaSpan {
    std::uint32_t end_elem = 0U;  // exclusive upper bound in [0, total_numel]
    std::uint8_t wd_mode = 0U;  // 0=none, 1=decay->0, 2=L2-Init decay->1
    std::uint8_t lr_group = 0U;  // 0=enc, 1=scorer, 2=critic
    std::uint16_t pad = 0U;
};

struct CautiousAdamWViews {
    float* param_f32 = nullptr;
    __nv_bfloat16* param_bf16 = nullptr;  // nullptr in Fp32/Tf32!
    const float* grad_f32 = nullptr;
    float* m_f32 = nullptr;
    float* v_f32 = nullptr;
    const float* anchor_f32 = nullptr;  // optional
    const std::uint8_t* apply_wd_mask =
        nullptr;  // [total_numel] 0=none, 1=decay->0, 2=L2-Init decay->1
    const std::uint8_t* lr_group_id = nullptr;  // [total_numel] 0=enc, 1=scorer, 2=critic
    const float* grad_norm_sq = nullptr;  // [1] device global squared L2 norm
    std::uint32_t* nonfinite_flag = nullptr;  // [1] device non-finite skip guard
    // Wave H6 optional piecewise-constant span table (replaces 55.8 MB mask/group HBM reads):
    const AdamWMetaSpan* meta_spans = nullptr;
    int num_meta_spans = 0;
};

void launch_v71_grad_norm_sq(
    const float* grad_f32,
    std::size_t total_numel,
    float* d_norm_sq_out,
    std::uint32_t* d_nonfinite_out,
    cudaStream_t s,
    float grad_scale = 1.0F
);

void launch_v71_cautious_adamw_step(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    cudaStream_t s
);

// Helper for direct FP32 -> BF16 cast (Fair Cast SR or RNE) for activations/weights.
void launch_v71_cast_f32_to_bf16(
    const float* src_f32,
    __nv_bfloat16* dst_bf16,
    std::size_t numel,
    bool stochastic_round,
    std::uint64_t seed,
    std::uint32_t step,
    cudaStream_t s
);

void launch_v71_cast_bf16_to_f32(
    const __nv_bfloat16* src_bf16,
    float* dst_f32,
    std::size_t numel,
    cudaStream_t s
);

struct MuonPionConfig {
    int rows = 0;  // M (output dim)
    int cols = 0;  // N (input dim)
    int ns_iters = 5;
    float lr = 3.0e-4F;
    float beta1 = 0.95F;
    float weight_decay = 0.01F;
    float rms_scale = 0.2F;  // Moonshot RMS match: rms_scale * sqrt(max(M, N))
    bool cautious = true;
    bool fair_cast_sr = false;
    std::uint64_t sr_seed = 0ULL;
    std::uint32_t step = 1U;
    float grad_scale = 1.0F;
};

struct MuonPionViews {
    float* weight_f32 = nullptr;  // [rows, cols]
    __nv_bfloat16* weight_bf16 = nullptr;  // optional
    const float* grad_f32 = nullptr;  // [rows, cols]
    float* mom_f32 = nullptr;  // [rows, cols]
    float* scratch_f32 = nullptr;  // >= 2 * rows * cols + max(rows, cols)^2 floats
    const float* grad_norm_sq = nullptr;
    float max_grad_norm = 1.0F;
    const std::uint32_t* nonfinite_flag = nullptr;
};

void launch_v71_muon_pion_step(const MuonPionConfig& cfg, const MuonPionViews& v, cudaStream_t s);

}  // namespace hydra3::v71::kernels
