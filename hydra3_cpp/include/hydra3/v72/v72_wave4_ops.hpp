#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::v72 {

struct V72ModelParams;

// ABC-1b: Extract BF16 softmax probabilities [TC, 4] from PrivQ_ema q_rank4_logits during sweep.
// Supports single tick (tc1 == 0) or packed 2-tick pair split (tc0 + tc1 -> dst0, dst1).
struct RlExtractQRank4ProbsArgs {
    const float* q_rk4_logits = nullptr;  // [tc0 + tc1, 4]
    __nv_bfloat16* dst0_bf16 = nullptr;  // [tc0, 4]
    __nv_bfloat16* dst1_bf16 = nullptr;  // optional [tc1, 4] when pair2
    int tc0 = 0;
    int tc1 = 0;
};

void launch_v72_extract_q_rank4_probs_bf16(const RlExtractQRank4ProbsArgs& a, cudaStream_t stream);

// ABC-1b: Behavior-weighted soft CE backward for Actor Q_pub_rank4 [TC, 4] against
// stop-grad PrivQ_ema rank4 probabilities [TC, 4]:
//   w_raw(a) = pi_old(a) * min(1, pi_old(a) / p0)  (or pi_old(a) if p0 <= 0)
//   w_norm(a) = w_raw(a) / sum_{a'} w_raw(a')
//   dL / dz_pub(a, r) = weight * loss_scale * w_norm(a) * (softmax(z_pub)[r] - p_priv[r])
struct RlQPubRank4DistillBwdArgs {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* legal_count = nullptr;  // [B]
    const std::uint8_t* hero_mask = nullptr;  // optional [B]
    const float* old_logp = nullptr;  // [TC]
    const float* actor_q_pub_logits = nullptr;  // [TC, 4]
    const __nv_bfloat16* priv_q_rk4_probs_bf16 = nullptr;  // [TC, 4]
    float* d_q_pub_out = nullptr;  // [TC, 4] overwritten
    float* loss_out2 = nullptr;  // optional [2] atomicAdd {weighted_ce_sum, active_cnt}
    int batch = 0;
    float weight = 0.0F;
    float p0 = 0.05F;
    float loss_scale = 1.0F;
};

void launch_v72_q_pub_rank4_distill_bwd(const RlQPubRank4DistillBwdArgs& a, cudaStream_t stream);

// ABC-2: Extract all-4-seat [B, 4, 4] rank4 probs + [B, hl_bins] HL-Gauss probs from PrivV_ema
// into BF16 during sweep (zero extra forward pass).
struct RlExtractPrivVhProbsArgs {
    const float* rank4_logits_rel = nullptr;  // [B, 4, 4]
    const float* hlgauss_logits = nullptr;  // [B, hl_bins]
    __nv_bfloat16* out_rk4_bf16 = nullptr;  // [B, 4, 4]
    __nv_bfloat16* out_hlg_bf16 = nullptr;  // [B, hl_bins]
    int batch = 0;
    int hl_bins = 21;
};

void launch_v72_extract_priv_vh_probs_bf16(const RlExtractPrivVhProbsArgs& a, cudaStream_t stream);

// ABC-2: Strictly mask-preserving 4-seat Rank-4 target blend for ActorVH:
//   valid_rk4 = hero_ok && (sum_r src_rk4_soft[b, s, r] > 0.5F)
// Zeroed rows (held-out 1/8 TV lanes or non-hero turns) ALWAYS remain exact 0.0F!
struct RlBlendActorVhRank4Args {
    const float* src_rk4_soft = nullptr;  // [B, 4, 4]
    const __nv_bfloat16* priv_v_rk4_bf16 = nullptr;  // [B, 4, 4]
    const std::uint8_t* hero_mask_opt = nullptr;  // optional [B]
    float* dst_rk4_soft = nullptr;  // [B, 4, 4]
    int batch = 0;
    float beta = 0.0F;
};

void launch_v72_blend_actor_vh_rank4(const RlBlendActorVhRank4Args& a, cudaStream_t stream);

// MRG-2: Smooth GPA (arXiv:2512.17131 Eq. 12) displacement update kernel:
//   dz = (y_inner - y_old) - lr * wd * z_old - lr * l2_init_wd * (z_old - w_init)
//   z_{t+1} = z_old + dz
//   y_{t+1} = mu_x * y_old + (1 - mu_x) * z_old + (1 - mu_x * mu_y) * dz
// Strictly freezes both y and z when *nonfinite_dev_opt != 0U.
struct RlSmoothGpaEq12Args {
    float* y_f32 = nullptr;  // in: y_inner; out: y_{t+1}
    __nv_bfloat16* y_bf16_opt = nullptr;  // optional BF16 mirror of y_{t+1}
    float* z_f32 = nullptr;  // in: z_t; out: z_{t+1}
    const float* y_old_f32 = nullptr;  // y_t snapshot before inner step
    const float* init_f32_opt = nullptr;  // optional W_0 / BC anchor for z decay
    const std::uint32_t* nonfinite_dev_opt = nullptr;  // [1] skip & freeze y,z if != 0
    const std::uint8_t* live_mask4_opt = nullptr;  // Region-B [adamw_numel / 4]
    const std::uint8_t* wd_mask4_opt = nullptr;  // Region-B [adamw_numel / 4]
    const std::uint8_t* v73_mask4_opt = nullptr;  // Region-B [adamw_numel / 4]
    const std::uint8_t* full_wd_mask_opt = nullptr;  // optional [total_numel] for !use_muon
    std::size_t total_numel = 0U;
    std::size_t muon_numel = 0U;
    std::size_t sb1_beg = 0U;
    std::size_t sb1_end = 0U;
    std::size_t sb2_beg = 0U;
    std::size_t sb2_end = 0U;
    std::size_t hero_beg = 0U;
    std::size_t hero_end = 0U;
    std::size_t dw1_beg = 0U;
    std::size_t dw1_end = 0U;
    std::size_t dw2_beg = 0U;
    std::size_t dw2_end = 0U;
    float mu_x = 0.0F;
    float mu_y = 0.0F;
    float lr_muon = 0.0F;
    float lr_adamw = 0.0F;
    float muon_wd = 0.0F;
    float adam_wd = 0.0F;
    float l2_init_wd = 0.0F;
    float dw_lr_mult = 1.0F;
    float v73_lr_mult = 1.0F;
    bool use_muon = false;
};

void launch_v72_smooth_gpa_eq12(const RlSmoothGpaEq12Args& a, cudaStream_t stream);

// MRG-2: Recover primal average x = (1 / mu_y) * y + (1 - 1 / mu_y) * z.
struct RlRecoverGpaPrimalXArgs {
    const float* y_f32 = nullptr;
    const float* z_f32 = nullptr;
    float* x_out_f32 = nullptr;
    std::size_t numel = 0U;
    float mu_y = 1.0F;
};

void launch_v72_recover_gpa_primal_x(const RlRecoverGpaPrimalXArgs& a, cudaStream_t stream);

// Optional L2 ball projection cap (e.g. nap_w_out_cap on scorer.w_out) with nonfinite guard.
struct RlCapL2NormArgs {
    float* vec_f32 = nullptr;
    __nv_bfloat16* vec_bf16_opt = nullptr;
    const std::uint32_t* nonfinite_dev_opt = nullptr;
    int numel = 0;
    float max_norm = 0.0F;
};

void launch_v72_cap_l2_norm_f32(const RlCapL2NormArgs& a, cudaStream_t stream);

// Full Smooth GPA primal x recovery with mandatory Wave-3 #1 P0 re-projections:
//   x = (1 / mu_y) * y + (1 - 1 / mu_y) * z
//   followed by SimBaV2 unit-sphere row L2 proj on w_sb1/w_sb2, optional nap_w_out_cap on
//   scorer.w_out, and S3-C equivariance projection when actor.cfg.enable_s3_equiv is enabled.
void v72_recover_gpa_primal_x(
    const V72ModelParams& actor,
    const float* y_f32,
    const float* z_f32,
    float* x_out_f32,
    float mu_y,
    float nap_w_out_cap,
    cudaStream_t stream
);

}  // namespace hydra3::v72
