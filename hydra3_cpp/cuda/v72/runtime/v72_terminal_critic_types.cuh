#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "mahcu/search_primitives.hpp"

namespace hydra3::v72 {

// Wire v7 (v7.3-Mini) sidecar extensions for G1-TV capture/commit/gather kernels (STACK: 0).
struct RlTvV73CaptureExt {
    const std::uint16_t* tok_ext_b = nullptr;  // optional [B, 39, 16]
    const std::uint16_t* cand_feat_c = nullptr;  // optional [cap_cands, 16]
    std::uint16_t* pend_tok_ext = nullptr;  // optional [pend_cap, 39, 16]
    std::uint16_t* pend_cand_feat16 = nullptr;  // optional [pend_cap, 16]
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
};

struct RlTvV73CommitExt {
    const std::uint16_t* pend_tok_ext = nullptr;  // optional [pend_cap, 39, 16]
    const std::uint16_t* pend_cand_feat16 = nullptr;  // optional [pend_cap, 16]
    std::uint16_t* ring_tok_ext = nullptr;  // optional [ring_cap, 39, 16]
    std::uint16_t* ring_cand_feat16 = nullptr;  // optional [ring_cap, 16]
    std::uint16_t* calib_tok_ext = nullptr;  // optional [calib_cap, 39, 16]
    std::uint16_t* calib_cand_feat16 = nullptr;  // optional [calib_cap, 16]
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
};

struct RlTvV73GatherExt {
    const std::uint16_t* ring_tok_ext = nullptr;  // optional [cap, 39, 16]
    const std::uint16_t* ring_cand_feat16 = nullptr;  // optional [cap, 16]
    std::uint16_t* out_tok_ext = nullptr;  // optional [B_tv, 39, 16]
    std::uint16_t* out_cand_feat16 = nullptr;  // optional [B_tv, 16]
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
};

void launch_v72_tv_capture_step_v73(
    const RlTvCaptureArgs& a,
    const RlTvV73CaptureExt& ext,
    cudaStream_t stream
);
void launch_v72_tv_commit_completed_v73(
    const RlTvCommitArgs& a,
    const RlTvV73CommitExt& ext,
    cudaStream_t stream
);
void launch_v72_tv_gather_minibatch_v73(
    const RlTvGatherArgs& a,
    const RlTvV73GatherExt& ext,
    cudaStream_t stream
);
}  // namespace hydra3::v72

namespace hydra3::v72::detail {

// Rollout-buffer descriptor passed to V72TerminalCriticRing::capture_and_commit_rollout_batched.
struct V72TvRolloutInput {
    const std::uint16_t* tok_priv_tb = nullptr;  // [T * B, 39 * 144]
    const std::uint16_t* tok_ext_tb = nullptr;  // optional [T * B, 39 * 16] (wire v7)
    const std::uint32_t* events_tb = nullptr;  // optional [T * B, max_events]
    const std::int32_t* event_lens_tb = nullptr;  // optional [T * B]
    const std::int8_t* desc_compact_tc = nullptr;  // [T * cap_cands, 16]
    const std::uint16_t* cand_feat_tc = nullptr;  // optional [T * cap_cands, 16] (wire v7)
    const std::uint32_t* offsets_tb = nullptr;  // [T * B]
    const std::uint8_t* lc_tb = nullptr;  // [T * B]
    const std::uint8_t* chosen_idx_tb = nullptr;  // [T * B]
    const std::uint8_t* cat_win_tb = nullptr;  // optional [T * B]
    const std::uint8_t* valid_step_tb = nullptr;  // optional [T * B] (0 skips step/lane)
    const std::uint8_t* hero_mask_tb = nullptr;  // optional [T * B] (0 skips capture in league)
    const std::uint8_t* term_done_tb = nullptr;  // [T * B]
    const std::uint8_t* term_rank4_abs_tb = nullptr;  // [T * B, 4]
    const float* lane_lambda_b = nullptr;  // optional [B]
    const mahcu::LaneRolloutMeta* meta_pre_tb_opt =
        nullptr;  // optional override (defaults to ring.meta_pre_tb)
    int horizon = 0;  // <= ring.T (0 => ring.T)
    std::uint32_t cap_cands = 0U;  // per-step compact candidate stride
    float c_tv = 0.0012F;
    float p_calib = 0.0075F;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step_base = 0ULL;  // step t uses rng_step_base + t
    std::uint32_t rng_stream_id = 0U;
    bool uniform_train = false;
    bool has_multi_lambda = false;
    bool reset_gen_verified = true;
};

// Minibatch training config for V72TerminalCriticRing::train_minibatch_step.
struct V72TvTrainStepConfig {
    int filled_verified = 0;
    float q_mse_weight = 1.50F;
    float q_rk4_weight = 0.25F;
    float q_huber_delta = 0.0F;
    float rank4_weight = 1.0F;
    float tv_scale = 1.0F;
    float uma_lambda = 8.5F;
    V72PayoffVec payoff_vec = v72_payoff_vec(V72UtilityMode::TenhouUma, 8.5F);
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    float* q_rk4_opp_mb_opt = nullptr;  // optional [batch_tv, 12] when qboost4_active
    bool dist_q_rank4 = false;
    bool qboost4_active = false;
    bool multi_lambda = false;
    bool fix_qmse_jacobian = false;
};

}  // namespace hydra3::v72::detail
