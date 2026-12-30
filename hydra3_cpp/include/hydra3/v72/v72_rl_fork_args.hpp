#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v72/v72_config.hpp"
#include "hydra3/v72/v72_rl_train_args.hpp"

namespace mahcu {
struct LaneRolloutMeta;
}  // namespace mahcu

namespace hydra3::v72 {

// Shared Counterfactual 1-Alternative Fork Kernels (1-GPU & Multi-GPU DDP Parity, STACK: 0)
struct RlForkSelectWaveArgs {
    const mahcu::LaneRolloutMeta* meta_pre = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    const std::uint8_t* cat_win = nullptr;  // [B]
    float* scratch_keys_b = nullptr;  // [B] scratch priority keys
    int* fork_src_lane = nullptr;  // [F] selected lane indices in [0..B-1] (or -1)
    int* fork_src_t = nullptr;  // [F] recorded timestep cur_t
    std::uint8_t* fork_is_unif = nullptr;  // [F] 1 = uniform calibration, 0 = strategic
    int games = 0;
    int cur_t = 0;
    int slot_base = 0;
    int n_unif = 0;
    int n_strat = 0;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    const std::uint8_t* hero_mask = nullptr;  // optional [B] restrict forks strictly to hero turns
    bool mask_tv_heldout = false;  // exclude 1/8 TV-heldout lanes when TV ring is enabled
};

struct RlForkSampleAltArgs {
    const std::uint8_t* actor_seat_tb = nullptr;  // [T, B] acting seat (or [B] if fork_src_t==null)
    const std::uint8_t* valid_tb = nullptr;  // [T, B] 1 if mp.done==0 (nullable if meta_pre used)
    const mahcu::LaneRolloutMeta* meta_pre = nullptr;  // optional [B] legacy single-step fallback
    const std::int8_t* desc_compact = nullptr;  // [T, cap_cands, 16]
    const std::uint32_t* offsets = nullptr;  // [T, B]
    const std::uint8_t* lc = nullptr;  // [T, B]
    const std::uint8_t* chosen_idx = nullptr;  // [T, B]
    const float* old_logp = nullptr;  // [T, cap_cands]
    const float* q_priv = nullptr;  // [T, cap_cands]
    const int* fork_src_lane = nullptr;  // optional [F] selected lane in [0..B-1]
    const int* fork_src_t = nullptr;  // optional [F] selected timestep in [0..T-1]
    std::uint8_t* fork_valid = nullptr;  // [F]
    std::uint8_t* fork_alt_idx = nullptr;  // [F]
    float* fork_alt_qprob = nullptr;  // [F]
    std::uint8_t* fork_root_seat = nullptr;  // [F]
    float* fork_c_a = nullptr;  // [F]
    float* fork_c_b = nullptr;  // [F]
    std::int32_t* fork_actions_2f = nullptr;  // [2F]
    std::uint8_t* fork_done_2f = nullptr;  // [2F]
    float* fork_acc_r_2f = nullptr;  // [2F]
    std::uint8_t* fork_steps_2f = nullptr;  // [2F]
    int src_offset = 0;
    int num_forks = 0;
    int games = 0;
    std::uint32_t cap_cands = 0U;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    const std::uint8_t* hero_mask = nullptr;  // optional [B] restrict forks strictly to hero turns
};

struct RlForkStepAccumArgs {
    const mahcu::LaneRolloutMeta* pre = nullptr;  // [2F]
    const mahcu::LaneRolloutMeta* post = nullptr;  // [2F]
    const std::uint8_t* root_seat_f = nullptr;  // [F]
    std::uint8_t* done_2f = nullptr;  // [2F]
    float* acc_r_2f = nullptr;  // [2F]
    std::uint8_t* steps_2f = nullptr;  // [2F]
    float* term_rk4_2f = nullptr;  // [2F, 4]
    int num_forks = 0;
    float gamma_pow = 1.0F;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    float score_shaping_weight = 1.0F;
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda
    const int* fork_src_lane = nullptr;  // optional [F] source lane in [0..B-1]
};

struct RlForkFinalizeArgs {
    const std::uint8_t* root_seat_f = nullptr;  // [F]
    const std::uint8_t* done_2f = nullptr;  // [2F]
    const float* acc_r_2f = nullptr;  // [2F]
    const std::uint8_t* steps_2f = nullptr;  // [2F]
    const float* term_rk4_2f = nullptr;  // [2F, 4]
    const float* boot_rk4_abs_2f = nullptr;  // [2F, 4, 4]
    float* g_a_out = nullptr;  // [F]
    float* g_b_out = nullptr;  // [F]
    float* rk4_a_out = nullptr;  // [F, 4]
    float* rk4_b_out = nullptr;  // [F, 4]
    int num_forks = 0;
    float gamma = 1.0F;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda
    const int* fork_src_lane = nullptr;  // optional [F] source lane in [0..B-1]
};

struct RlForkScatterCriticArgs {
    const std::uint32_t* offsets = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* lc = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* chosen_idx = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* fork_valid = nullptr;  // [F]
    const std::uint8_t* fork_alt_idx = nullptr;  // [F]
    const float* fork_g_a = nullptr;  // [F]
    const float* fork_g_b = nullptr;  // [F]
    const float* fork_rk4_b = nullptr;  // [F, 4]
    const float* q_pred = nullptr;  // [TC]
    float* q_tgt_io = nullptr;  // [TC]
    float* q_mask_io = nullptr;  // [TC]
    float* q_rk4_tgt_io = nullptr;  // optional [TC, 4]
    float* q_rk4_mask_io = nullptr;  // optional [TC]
    float* q_pair_grad_io = nullptr;  // optional [TC]
    const int* fork_src_lane = nullptr;  // optional [F] randomized source lane in [0..B-1]
    const int* fork_src_t = nullptr;  // optional [F] source rollout timestep
    int src_offset = 0;
    int num_forks = 0;
    int cur_t0 = -1;
    int cur_t1 = -1;
    int games = 0;
    float pair_weight = 0.0F;
    int num_mb_critic = 1;  // scales pair grad by num_mb_critic / num_forks (fixes 16x dilution)
    bool mask_tv_heldout = false;  // when true, skip held-out TV lanes (g_lane & 7) == 0
};

void launch_v72_fork_select_wave(const RlForkSelectWaveArgs& a, cudaStream_t stream);
void launch_v72_fork_sample_alt(const RlForkSampleAltArgs& a, cudaStream_t stream);
void launch_v72_fork_step_accum(const RlForkStepAccumArgs& a, cudaStream_t stream);
void launch_v72_fork_finalize_returns(const RlForkFinalizeArgs& a, cudaStream_t stream);
void launch_v72_fork_scatter_critic_pair(const RlForkScatterCriticArgs& a, cudaStream_t stream);

// Frontier G1-DR: Dedicated Decision-Regret Critic Head (`--regret-head`)

struct RlRegretGaugeArgs {
    const std::uint32_t* offsets = nullptr;  // [B]
    const std::uint8_t* lc = nullptr;  // [B]
    const float* old_logp = nullptr;  // [TC]
    const float* regret_pred = nullptr;  // [TC]
    float* regret_grad_out = nullptr;  // [TC] overwritten with gauge gradient (or 0)
    int batch = 0;
    float gauge_weight = 0.05F;
    int games_stride = 0;  // >0 when batch == 2*B (pair2): lane index is b % games_stride
    bool mask_tv_heldout = false;  // when true, zero gauge grad on held-out TV lanes
    const std::uint8_t* hero_mask = nullptr;  // optional [B] zero gauge grad on non-hero turns
};

struct RlForkRegretPairArgs {
    const std::uint32_t* offsets = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* lc = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* chosen_idx = nullptr;  // [B] (or [2B] when pair2)
    const std::uint8_t* fork_valid = nullptr;  // [F]
    const std::uint8_t* fork_alt_idx = nullptr;  // [F]
    const float* fork_g_a = nullptr;  // [F]
    const float* fork_g_b = nullptr;  // [F]
    const float* regret_pred = nullptr;  // [TC]
    float* regret_grad_io = nullptr;  // [TC] additive Huber/MSE pair gradient
    float* metrics2_io = nullptr;  // optional [2] atomicAdd {sum_pair_mse, valid_cnt}
    const int* fork_src_lane = nullptr;  // [F]
    const int* fork_src_t = nullptr;  // [F]
    int num_forks = 0;
    int cur_t0 = -1;
    int cur_t1 = -1;
    int games = 0;
    float regret_weight = 1.0F;
    float huber_delta = 1.0F;
    int num_mb_critic = 1;  // scales pair grad by num_mb_critic / num_forks (matches regret_gauge)
    bool mask_tv_heldout = false;  // when true, skip held-out TV lanes (g_lane & 7) == 0
};

struct RlForkExtractRegretArgs {
    const std::uint32_t* offsets = nullptr;  // [T, B]
    const std::uint8_t* lc = nullptr;  // [T, B]
    const std::uint8_t* chosen_idx = nullptr;  // [T, B]
    const float* regret_priv = nullptr;  // [T, cap_cands]
    const int* fork_src_lane = nullptr;  // [F]
    const int* fork_src_t = nullptr;  // [F]
    const std::uint8_t* fork_valid = nullptr;  // [F]
    const std::uint8_t* fork_alt_idx = nullptr;  // [F]
    float* fork_d_a_out = nullptr;  // [F]
    float* fork_d_b_out = nullptr;  // [F]
    int num_forks = 0;
    int games = 0;
    std::uint32_t cap_cands = 0U;
};

struct RlBlendF32Args {
    const float* a = nullptr;
    const float* b = nullptr;
    float* out = nullptr;
    int n = 0;
    float weight_b = 0.0F;
};

void launch_v72_regret_gauge_grad(const RlRegretGaugeArgs& a, cudaStream_t stream);
void launch_v72_fork_scatter_regret_pair(const RlForkRegretPairArgs& a, cudaStream_t stream);
void launch_v72_fork_extract_regret(const RlForkExtractRegretArgs& a, cudaStream_t stream);
void launch_v72_blend_f32(const RlBlendF32Args& a, cudaStream_t stream);

}  // namespace hydra3::v72
