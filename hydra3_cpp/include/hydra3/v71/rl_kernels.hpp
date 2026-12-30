#pragma once

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>

// 3. RL Advantage, CRN LOO, Dr. GRPO & Loss Kernels (`v71_rl_{adv,loss}.cu`)
namespace hydra3::v71::kernels {

struct V71RlAdvConfig {
    int num_games = 0;
    int num_decs = 0;
    int crn_group = 1;
    float gamma = 1.0F;
    float gae_lambda = 0.95F;
    float ppo_lambda = 9.0F;
    float grp_blend = 1.0F;  // 1.0 = pure kyoku-truncated GRP on non-terminal kyokus
    float sigma_floor = 1.0e-4F;
    float ppo_lambda_lg = -1.0F;  // < 0 => same as ppo_lambda; else league-specific lambda
    bool use_sigma_sp_centered = true;  // deterministic sigma_SP(lambda) centered w_tilde
    bool form_b_delta = true;  // Form B: Delta_V=(p-q_k).w_tilde, lc==1 => critic_weight=0
    bool crn_use_ema_beta = false;  // true => cross-gen EMA beta_m (zero finite-sample bias)
    std::array<float, 4> crn_beta_sp{};  // [1..3] = beta_hat_m for m=1,2,3 siblings (SP)
    std::array<float, 4> crn_beta_lg{};  // [1..3] = beta_hat_m for m=1,2,3 siblings (LG)
    float crn_mu_sp = 0.0F;
    float crn_mu_lg = 0.0F;
    // Optional Phase-5B actor-only style shaping (never alters ret_v4_out or crn_kyoku_z):
    float style_call_bonus = 0.0F;
    float style_riichi_bonus = 0.0F;
    float style_opp_riichi_call_penalty = 0.0F;
    float style_deal_in_penalty = 0.0F;
    float style_clip_abs = 0.25F;
};

struct V71RlAdvViews {
    const std::int32_t* traj_head = nullptr;  // [num_games * 4]
    const std::int32_t* prev_dec = nullptr;  // [num_decs]
    const std::uint8_t* legal_count = nullptr;  // [num_decs]
    const std::uint8_t* round_id = nullptr;  // [num_decs]
    const std::uint8_t* step_flags = nullptr;  // [num_decs]
    const std::uint16_t* slot = nullptr;  // [num_decs]
    const std::uint8_t* seat = nullptr;  // [num_decs]
    const float* old_value4 = nullptr;  // [num_decs, 4]
    const float* kyoku_term_p4 = nullptr;  // optional [num_decs, 4]
    const std::uint8_t* ranks4 = nullptr;  // [num_games, 4] 1-based {1..4} from MahCu
    float* adv_out = nullptr;  // [num_decs]
    float* ret_v4_out = nullptr;  // [num_decs, 4]
    float* actor_weight_out = nullptr;  // [num_decs]
    float* critic_weight_out = nullptr;  // [num_decs]
    float* sigma_sp_buf = nullptr;  // [2]: diagnostic sum_sq_sp, count_sp
    const std::uint8_t* honba_id = nullptr;  // optional [num_decs] for renchan resets
    const float* kyoku_start_p4 = nullptr;  // optional [num_decs, 4] prior q_k
    const float* old_value4_logits = nullptr;  // optional [num_decs, 4] raw delta_z_psi
    float* crn_kyoku_z = nullptr;  // optional [num_games * 4 * kCrnKeyCount] residual E_j
    float* crn_stats_out = nullptr;  // optional [16] sufficient stats for cross-gen EMA
    const std::uint32_t* offsets = nullptr;  // optional [num_decs] for Phase-5B style shaping
    const std::int8_t* desc_i8 = nullptr;  // optional [cand_cap, 16] for Phase-5B style shaping
    const std::uint8_t* chosen_idx = nullptr;  // optional [num_decs] for Phase-5B style shaping
};

void launch_v71_semi_mdp_gae_grp(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_kyoku_crn_loo_shrink(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_dr_grpo_norm(
    const V71RlAdvConfig& cfg,
    const V71RlAdvViews& views,
    cudaStream_t stream = nullptr
);

struct V71RlLossConfig {
    int batch = 0;
    int cand_cap = 0;
    float clip_lo = 0.20F;  // DAPO Clip-Higher lower eps
    float clip_hi = 0.28F;  // DAPO Clip-Higher upper eps
    bool use_cispo = false;  // CISPO soft-IS mode
    float kl_bc_coef = 0.0F;
    float kl_ema_coef = 0.0F;
    float ent_disc_coef = 0.0008F;
    float ent_call_coef = 0.0012F;
    float ent_riichi_coef = 0.0015F;
    float value_coef = 0.5F;
    float chord_coef = 0.0F;  // strictly off-policy CHORD BC weight (never on-policy)
    bool critic_only = false;  // critic warmup: zero actor d_logits
    float dual_clip = 2.0F;  // DAPO dual-clip floor for adv < 0 (<=0 disables)
    float ent_kan_coef = 0.0010F;  // 4th entropy category (Ankan/Kakan)
    bool residual_critic = false;  // true => softmax(log(q_k + 1e-5) + value_4c)
    float ppo_lambda = 9.0F;  // lambda for critic EV/bias metric projection
    bool chord_off_policy = false;  // true on off-policy human BC minibatch: sg(p*(1-p))
};

struct V71RlLossViews {
    const float* logits = nullptr;  // [cand_cap]
    const std::uint32_t* offsets = nullptr;  // [batch]
    const std::uint8_t* legal_count = nullptr;  // [batch]
    const std::uint8_t* chosen_idx = nullptr;  // [batch]
    const std::uint8_t* is_win_choice = nullptr;  // [batch] 1 => mask entropy to 0
    const std::uint8_t* ent_category = nullptr;  // [batch] 0/1/2/3
    const float* old_logp = nullptr;  // [batch]
    const float* adv = nullptr;  // [batch]
    const float* actor_weight = nullptr;  // [batch]
    const float* anchor_cand_logp = nullptr;  // optional [cand_cap]
    const float* ema_cand_logp = nullptr;  // optional [cand_cap]
    const float* value_4c = nullptr;  // optional [batch, 4]
    const float* ret_v4 = nullptr;  // optional [batch, 4]
    const float* critic_weight = nullptr;  // optional [batch]
    float* d_logits = nullptr;  // [cand_cap]
    float* d_value_4c = nullptr;  // optional [batch, 4]
    float* d_metrics = nullptr;  // [kRlLossMetricCount]
    const float* kyoku_start_p4 = nullptr;  // optional [batch, 4] prior q_k (residual critic)
};

void launch_v71_rl_dapo_cispo_kl_loss(
    const V71RlLossConfig& cfg,
    const V71RlLossViews& views,
    cudaStream_t stream = nullptr
);

void launch_v71_ema_update(
    float* d_ema_f32,
    const float* d_src_f32,
    std::size_t numel,
    float decay,
    cudaStream_t stream = nullptr
);

// Unpacks & gathers a minibatch from V71SemiMdpArchive into contiguous trainer buffers.
struct V71MbGatherConfig {
    int batch = 0;
    int cand_cap = 0;
};

struct V71MbGatherViews {
    const std::uint32_t* row_idx = nullptr;  // [batch]
    const std::uint8_t* src_packed_tok = nullptr;  // [cap_dec, 2080]
    const std::int8_t* src_desc = nullptr;  // [cap_act, 16]
    const std::uint32_t* src_off = nullptr;
    const std::uint8_t *src_lc = nullptr, *src_ch = nullptr, *src_win = nullptr, *src_cat = nullptr;
    const float *src_old_logp = nullptr, *src_adv = nullptr, *src_aw = nullptr, *src_cw = nullptr;
    const float *src_ret_v4 = nullptr, *src_anchor_lp = nullptr, *src_ema_lp = nullptr;
    const float* src_priv = nullptr;  // optional [cap_dec, 160]
    const std::uint8_t *src_b1 = nullptr, *src_b2a = nullptr;
    const std::uint64_t* src_b2b = nullptr;  // optional [cap_dec, 3]
    float* dst_tok_f32 = nullptr;  // [batch, 2496]
    std::int8_t* dst_desc = nullptr;  // [cand_cap, 16]
    std::uint32_t* dst_off = nullptr;  // [batch]
    std::uint8_t *dst_lc = nullptr, *dst_ch = nullptr, *dst_win = nullptr, *dst_cat = nullptr;
    float *dst_old_logp = nullptr, *dst_adv = nullptr, *dst_aw = nullptr, *dst_cw = nullptr;
    float *dst_ret_v4 = nullptr, *dst_anchor_lp = nullptr, *dst_ema_lp = nullptr;
    float* dst_priv = nullptr;  // optional [batch, 160]
    std::uint8_t *dst_b1 = nullptr, *dst_b2a = nullptr;
    std::uint64_t* dst_b2b = nullptr;  // optional [batch, 3]
    std::uint32_t *dst_total_cands = nullptr, *dst_overflow_cnt = nullptr;
    const float *src_kyoku_start_p4 = nullptr, *src_score_delta = nullptr;
    float *dst_kyoku_start_p4 = nullptr, *dst_score_delta = nullptr;
};

void launch_v71_gather_unpack_mb(
    const V71MbGatherConfig& cfg,
    const V71MbGatherViews& views,
    cudaStream_t stream = nullptr
);

// Compact 28-byte kyoku summary extracted directly from raw tail BF16 bytes (offset 1440)
// inside packed 2080-byte v7.1 tokens — avoids unpacking full [39, 64] tiles for GRP.
struct V71KyokuTokenSummary {
    float honba_raw = 0.0F;
    float kyotaku_raw = 0.0F;
    float score_raw[4] = {};
    std::uint8_t init_wind_code[4] = {4U, 4U, 4U, 4U};  // 0..3 if matched, 4 => fallback to pseat
};

void launch_v71_extract_kyoku_summary(
    const std::uint8_t* d_src_packed_tok,
    const std::uint32_t* d_row_idx,
    V71KyokuTokenSummary* d_dst_summary,
    int count,
    cudaStream_t stream = nullptr
);

inline constexpr int kMaxGpuCriticSlices = 8;

struct V71CriticFifoPackViews {
    const std::uint32_t* active_idx = nullptr;
    const float* active_weight = nullptr;
    const std::uint8_t* src_packed_tok = nullptr;
    const float* src_priv_f32 = nullptr;
    const float* src_ret_v4 = nullptr;
    const float* src_kyoku_start_p4 = nullptr;
    const float* src_score_delta = nullptr;
    std::uint8_t* dst_packed_tok = nullptr;
    float* dst_priv_f32 = nullptr;
    float* dst_ret_v4 = nullptr;
    float* dst_kyoku_start_p4 = nullptr;
    float* dst_score_delta = nullptr;
    float* dst_weight = nullptr;
};

struct V71CriticFifoSliceTable {
    const std::uint8_t* packed_tok[kMaxGpuCriticSlices]{};
    const float* priv_f32[kMaxGpuCriticSlices]{};
    const float* ret_v4[kMaxGpuCriticSlices]{};
    const float* kyoku_start_p4[kMaxGpuCriticSlices]{};
    const float* score_delta[kMaxGpuCriticSlices]{};
    const float* weight[kMaxGpuCriticSlices]{};
};

struct V71CriticFifoGatherViews {
    const std::uint32_t* sample_keys = nullptr;  // (slice_idx << 29) | row_idx
    float* dst_tok_f32 = nullptr;
    float* dst_priv_f32 = nullptr;
    float* dst_ret_v4 = nullptr;
    float* dst_kyoku_start_p4 = nullptr;
    float* dst_score_delta = nullptr;
    float* dst_weight = nullptr;
};

void launch_v71_critic_fifo_pack(
    const V71CriticFifoPackViews& views,
    int count,
    cudaStream_t stream = nullptr
);

void launch_v71_critic_fifo_gather(
    const V71CriticFifoSliceTable& slices,
    const V71CriticFifoGatherViews& dst,
    int batch,
    cudaStream_t stream = nullptr
);

inline constexpr int kEvalSideCombatSlots = 19;

struct V71EvalGpuViews {
    const std::uint32_t* d_dec_cursor = nullptr;
    const std::uint16_t* slot = nullptr;
    const std::uint8_t* seat = nullptr;
    const std::uint8_t* legal_count = nullptr;
    const std::uint8_t* step_flags = nullptr;
    const std::uint8_t* round_id = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::int8_t* desc_i8 = nullptr;
    std::int32_t* ext_actions = nullptr;
    std::uint32_t* d_cand_rows = nullptr;
    std::uint32_t* d_ref_rows = nullptr;
    std::uint32_t* d_counts = nullptr;  // [4]: cand_cnt, cand_acts, ref_cnt, ref_acts
    unsigned long long* d_combat_u64 = nullptr;  // [2 * kEvalSideCombatSlots]
};

void launch_v71_eval_partition(
    const V71EvalGpuViews& v,
    int cap_dec,
    cudaStream_t stream = nullptr
);

void launch_v71_eval_argmax_combat(
    const V71EvalGpuViews& v,
    const std::uint32_t* rows,
    const std::uint32_t* sub_off,
    const std::uint8_t* sub_lc,
    const float* logits,
    int ns,
    cudaStream_t stream = nullptr
);

}  // namespace hydra3::v71::kernels
