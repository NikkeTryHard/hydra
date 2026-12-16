#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace hydra3::kernels::v8 {

// Slice 5: SimBaV2 critic, unified num_bins <= 32 HL-Gauss (31-bin terminal
// margin + 21-bin B3 kyoku), Tier-A B1-B4 / sanitized B2_pub belief heads,
// M2 3-opponent 16x16 DeltaNet, Polar Express / MuonClip / CWD / NorMuon,
// Cautious-AdamW (Stage-3 RL default beta2=0.95), preconditioned PCGrad,
// B2b 1-ply RB, Split-Half Jackknife SNR RL loss, and CD6 PER SumTree.

enum class V8RlClipMode : std::uint8_t {
    DapoHard = 0,
    CispoSoftIs = 1,
    SapoSmooth = 2,
    ForwardKlGsmd = 3,
    SkewReverseKlGkd = 4,
};

struct SimBaV2Config {
    int batch = 0;
    int width = 768;
    float eps = 1.0e-6f;
    float lerp_alpha_init = 0.1f;
};

struct SimBaV2FwdViews {
    const __nv_bfloat16* x_in = nullptr;
    const __nv_bfloat16* residual_in = nullptr;
    const float* alpha_f32 = nullptr;
    __nv_bfloat16* out = nullptr;
    float* rstd_out = nullptr;
};

struct SimBaV2BwdViews {
    const __nv_bfloat16* d_out = nullptr;
    const __nv_bfloat16* x_in = nullptr;
    const __nv_bfloat16* residual_in = nullptr;
    const float* alpha_f32 = nullptr;
    const float* rstd = nullptr;
    __nv_bfloat16* d_x_out = nullptr;
    __nv_bfloat16* d_residual_out = nullptr;
    float* d_alpha_f32_out = nullptr;
};

// Supports runtime num_bins <= 32 (31-bin terminal margin & 21-bin B3 kyoku).
struct HlGaussConfig {
    int batch = 0;
    int num_bins = 31;
    float v_min = -30000.0f;
    float v_max = 60000.0f;
    float sigma = 2250.0f;
    float loss_weight = 1.0f;
};

struct BeliefHeadsConfig {
    int batch = 0;
    int width = 768;
    int bilinear_rank = 128;
    bool public_observer_b2_mode = false;
};

struct BeliefHeadsFwdViews {
    const float* seat_proj = nullptr;
    const float* tile_proj = nullptr;
    const float* b1_bias = nullptr;
    const float* b2_weights = nullptr;
    const float* b3_logits_in = nullptr;
    const float* b4_logits_in = nullptr;
    const std::uint8_t* public_mask_opt = nullptr;
    float* b1_logits_4x37_out = nullptr;
    float* b2a_wait_out = nullptr;
    float* b2b_danger_out = nullptr;
    float* b3_cif_out = nullptr;
    float* b4_dora_out = nullptr;
};

struct BeliefHeadsBwdViews {
    const float* d_b1_logits_4x37 = nullptr;
    const float* d_b2a_wait = nullptr;
    const float* d_b2b_danger = nullptr;
    const float* seat_proj = nullptr;
    const float* tile_proj = nullptr;
    float* d_seat_proj_out = nullptr;
    float* d_tile_proj_out = nullptr;
    float* d_b1_bias_f32 = nullptr;
    const float* b2_weights = nullptr;
    const std::uint8_t* public_mask_opt = nullptr;
    float* d_b2_weights_out = nullptr;
};

// 3 opponents x 16x16 FP32 = 3 KB/table (48 MiB @ 16k arenas).
struct DeltaNetM2Config {
    int tables = 0;
    int state_dim = 16;
    float huber_delta = 1.0f;
    float sphere_cap = 4.0f;
};

struct DeltaNetM2Views {
    const float* key_3x16 = nullptr;
    const float* val_3x16 = nullptr;
    const float* gate_3 = nullptr;
    const float* decay_3 = nullptr;
    float* state_3x16x16_io = nullptr;
    float* out_3x16 = nullptr;
};

// Supports Polar Express (arXiv:2505.16932), static NS-5, and Pion (4,1)/(3,2)
// via `poly_coeffs[5][3]`, plus Cautious Weight Decay (CWD), NorMuon row norm,
// and optional inline sm_120a 1x32 UE8M0 FP8 weight refresh.
struct MuonClipConfig {
    int rows = 0;
    int cols = 0;
    float lr = 1.0e-3f;
    float momentum = 0.95f;
    float weight_decay = 0.01f;
    float rms_match_scale = 0.2f;
    bool cautious_wd = true;
    bool normuon_row_norm = false;
    bool refresh_mxfp8_1x32 = false;
    float poly_coeffs[5][3]{};
};

struct MuonClipApplyViews {
    float* weight_f32 = nullptr;
    __nv_bfloat16* weight_bf16_opt = nullptr;
    std::uint8_t* weight_fp8_opt = nullptr;
    std::uint8_t* weight_ue8m0_opt = nullptr;
    const __nv_bfloat16* orth_update_bf16 = nullptr;
    const float* row_rms_opt = nullptr;
};

// Stage-3/4 RL default locks beta2 = 0.95f (Stage-1 BC uses 0.98f).
struct CautiousAdamWConfig {
    std::size_t padded_numel = 0U;
    float lr = 1.0e-4f;
    float beta1 = 0.9f;
    float beta2 = 0.95f;
    float eps = 1.0e-8f;
    float weight_decay = 0.01f;
    float max_grad_norm = 1.0f;
    bool cautious_wd = true;
    bool cautious_mask = true;
    float grad_scale = 1.0f;
};

struct CautiousAdamWViews {
    float* param_f32 = nullptr;
    __nv_bfloat16* param_bf16_opt = nullptr;
    float* m_f32 = nullptr;
    float* v_f32 = nullptr;
    const float* grad_f32 = nullptr;
    const float* grad_norm_dev_opt = nullptr;
    float bc1_inv = 1.0f;
    float bc2_inv = 1.0f;
    const std::uint32_t* nonfinite_dev_opt = nullptr;
    const std::uint8_t* live_mask4_opt = nullptr;
    const std::uint8_t* wd_mask4_opt = nullptr;
};

struct JackknifeRlConfig {
    int batch = 0;
    int k_particles = 16;
    V8RlClipMode clip_mode = V8RlClipMode::DapoHard;
    float clip_lo = 0.20f;
    float clip_hi = 0.28f;
    float tis_cap = 2.0f;
    float zipf_cap = 2.0f;
    float dinkelbach_lambda = 0.0f;
    float skew_alpha = 0.75f;
    float entropy_coef = 0.0f;
    float kl_alarm_thresh = 0.05f;
};

struct B2bRbGsmdViews {
    const float* particle_policy_ka = nullptr;
    const float* particle_q_ka = nullptr;
    const float* b2b_danger_a = nullptr;
    const std::uint8_t* legal_count = nullptr;
    float* rb_target_policy_out = nullptr;
    float* kl_mc_out = nullptr;
    float* kl_signal_out = nullptr;
};

struct JackknifeRlViews {
    const float* logits_f32 = nullptr;
    const float* old_logp = nullptr;
    const float* target_policy_opt = nullptr;
    const float* adv_f32 = nullptr;
    const float* kl_mc = nullptr;
    const float* kl_signal = nullptr;
    const float* zipf_weight_opt = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    float* d_logits_f32_out = nullptr;
    float* w_surp_snr_out = nullptr;
    double* d_metrics_out = nullptr;
    const std::int8_t* desc_i8_opt = nullptr;
    double* d_action_diag12_opt = nullptr;  // [3 cats (disc, call, riichi) x 4 (cnt, H, kl, clip)]
};

struct Cd6PerConfig {
    int num_items = 0;
    float alpha = 0.6f;
    float eps = 1.0e-4f;
    float max_priority = 10.0f;
};

struct Cd6PerViews {
    const std::int32_t* indices = nullptr;
    const float* td_error = nullptr;
    const float* kl_signal_opt = nullptr;
    float* priorities_io = nullptr;
    float* sumtree_io = nullptr;
};

void launch_v8_simbav2_block_fwd(
    const SimBaV2Config& cfg,
    const SimBaV2FwdViews& v,
    cudaStream_t s
);
void launch_v8_simbav2_block_bwd(
    const SimBaV2Config& cfg,
    const SimBaV2BwdViews& v,
    cudaStream_t s
);
void launch_v8_simbav2_weight_l2_proj(
    int rows,
    int cols,
    float* w_f32,
    __nv_bfloat16* w_bf16_opt,
    float eps,
    cudaStream_t stream,
    const std::uint32_t* nonfinite_dev_opt = nullptr
);
void launch_v8_hl_gauss_loss_bwd(
    const HlGaussConfig& cfg,
    const float* logits_f32,
    const float* targets_f32,
    const float* weights_opt,
    float* d_logits_f32,
    float* d_loss_sum,
    cudaStream_t stream
);
void launch_v8_belief_b1_b4_fwd(
    const BeliefHeadsConfig& cfg,
    const BeliefHeadsFwdViews& v,
    cudaStream_t stream
);
void launch_v8_belief_b1_b4_bwd(
    const BeliefHeadsConfig& cfg,
    const BeliefHeadsBwdViews& v,
    cudaStream_t stream
);
void launch_v8_deltanet_m2_16x16_step(
    const DeltaNetM2Config& cfg,
    const DeltaNetM2Views& v,
    cudaStream_t stream
);
void launch_v8_muon_momentum_prep(
    int rows,
    int cols,
    float mu,
    float* m_buf,
    const float* g_buf,
    __nv_bfloat16* x0_bf16,
    float* d_frob_norm,
    cudaStream_t stream
);
void launch_v8_muonclip_apply_vec4(
    const MuonClipConfig& cfg,
    const MuonClipApplyViews& v,
    cudaStream_t stream
);
void launch_v8_cautious_adamw_vec4(
    const CautiousAdamWConfig& cfg,
    const CautiousAdamWViews& v,
    cudaStream_t stream
);
void launch_v8_pcgrad_precond_dot(
    std::size_t numel,
    const float* g_pol,
    const float* g_aux,
    const float* precond_inv_v_opt,
    double* d_dot_and_norms3,
    cudaStream_t stream
);
void launch_v8_component_gradnorm3(
    const float* grad_f32,
    std::size_t start_elem,
    std::size_t actor_elem,
    std::size_t critic_elem,
    std::size_t padded_numel,
    float* d_sum_sq4,
    std::uint32_t* d_nonfinite_flag,
    cudaStream_t stream
);
void launch_v8_b2b_rb_gsmd_target(
    const JackknifeRlConfig& cfg,
    const B2bRbGsmdViews& v,
    cudaStream_t stream
);
void launch_v8_jackknife_snr_rl_loss(
    const JackknifeRlConfig& cfg,
    const JackknifeRlViews& v,
    cudaStream_t stream
);
void launch_v8_cd6_per_priority_update(const Cd6PerConfig& c, const Cd6PerViews& v, cudaStream_t s);

}  // namespace hydra3::kernels::v8
