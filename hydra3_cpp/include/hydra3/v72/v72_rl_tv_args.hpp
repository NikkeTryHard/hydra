
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "hydra3/v72/v72_config.hpp"

namespace mahcu {
struct LaneRolloutMeta;
}  // namespace mahcu

namespace hydra3::v72 {

// Frontier G1-TV: Lock-Free Flat-Pool Horizon-Independent Bernoulli TV Critic Ring
// (`--tv-critic-slots`): zero per-lane truncation bias, physically split train/calib rings.

struct RlTvCaptureArgs {
    const std::uint16_t* tok_priv_b = nullptr;  // [B, 39, 144]
    const std::uint32_t* events_b = nullptr;  // optional [B, 72]
    const std::int32_t* event_lens_b = nullptr;  // optional [B]
    const std::int8_t* desc_compact_c = nullptr;  // [cap_cands, 16]
    const std::uint32_t* offsets_b = nullptr;  // [B]
    const std::uint8_t* lc_b = nullptr;  // [B]
    const std::uint8_t* chosen_idx_b = nullptr;  // [B]
    const std::uint8_t* cat_win_b = nullptr;  // [B]
    const float* beh_logp_c = nullptr;  // [cap_cands]
    const float* q_priv_c = nullptr;  // optional [cap_cands] for actor-critic disagreement bonus
    const mahcu::LaneRolloutMeta* meta_pre_b = nullptr;  // [B]
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda
    std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39, 144]
    std::uint32_t* pend_events = nullptr;  // optional [pend_cap, 72]
    std::int32_t* pend_event_lens = nullptr;  // optional [pend_cap]
    std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    float* pend_lambda = nullptr;  // optional [pend_cap]
    int* pend_head = nullptr;  // [B] per-lane linked-list head (-1 = empty)
    int* pend_next = nullptr;  // [pend_cap] linked-list next (-1 = tail)
    int* free_stack = nullptr;  // [train_pend_cap or pend_cap] lock-free pool stack
    int* d_free_top = nullptr;  // [1] stack top in [0..train_pend_cap]
    int* calib_free_stack = nullptr;  // optional [calib_pend_cap] held-out ((g&7)==0) pool stack
    int* d_calib_free_top = nullptr;  // optional [1] held-out stack top in [0..calib_pend_cap]
    std::uint32_t* d_pend_overflow = nullptr;  // [1] atomicAdd overflow counter
    int games = 0;
    int pend_cap = 0;  // total flat pending pool capacity (train_pend_cap + calib_pend_cap)
    int calib_pend_cap = 0;  // >0 when calib_free_stack is split from train free_stack
    float c_tv = 0.0012F;  // training lane Bernoulli base rate (p_t = min(1, c_tv * w_t))
    float p_calib = 0.0075F;  // constant held-out ((g&7)==0) Bernoulli capture rate
    float default_lambda = 8.5F;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
    const std::uint8_t* hero_mask_b = nullptr;  // optional [B] skip non-hero turns in league mode
    bool uniform_train = false;  // true => constant p_cap = c_tv on train lanes (no w_t skew)
};

struct RlTvCommitArgs {
    const std::uint8_t* term_done_b = nullptr;  // [B] 1 iff hanchan completed on this step
    const std::uint8_t* term_rank4_abs_b = nullptr;  // [B, 4] exact abs-seat final ranks 0..3
    const std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39, 144]
    const std::uint32_t* pend_events = nullptr;  // optional [pend_cap, 72]
    const std::int32_t* pend_event_lens = nullptr;  // optional [pend_cap]
    const std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    const std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    const float* pend_lambda = nullptr;  // optional [pend_cap]
    int* pend_head = nullptr;  // [B] reset to -1 on commit
    int* pend_next = nullptr;  // [pend_cap]
    int* free_stack = nullptr;  // [train_pend_cap or pend_cap] freed slots pushed back
    int* d_free_top = nullptr;  // [1] atomicAdd
    int* calib_free_stack = nullptr;  // optional [calib_pend_cap] freed held-out slots pushed back
    int* d_calib_free_top = nullptr;  // optional [1] atomicAdd for held-out stack
    std::uint16_t* ring_tok_priv = nullptr;  // [ring_cap, 39, 144] training ring ((g&7)!=0)
    std::uint32_t* ring_events = nullptr;  // optional [ring_cap, 72]
    std::int32_t* ring_event_lens = nullptr;  // optional [ring_cap]
    std::int8_t* ring_desc16 = nullptr;  // [ring_cap, 16]
    std::uint8_t* ring_rank4_rel = nullptr;  // [ring_cap, 4] exact actor-relative final ranks
    float* ring_hero_u = nullptr;  // [ring_cap] exact payoff[final_rank[actor_seat]]
    float* ring_lambda = nullptr;  // optional [ring_cap]
    std::uint32_t* ring_write_cursor = nullptr;  // [1] atomicAdd
    std::uint16_t* calib_tok_priv = nullptr;  // [calib_cap, 39, 144] held-out ring ((g&7)==0)
    std::uint32_t* calib_events = nullptr;  // optional [calib_cap, 72]
    std::int32_t* calib_event_lens = nullptr;  // optional [calib_cap]
    std::int8_t* calib_desc16 = nullptr;  // [calib_cap, 16]
    std::uint8_t* calib_rank4_rel = nullptr;  // [calib_cap, 4]
    float* calib_hero_u = nullptr;  // [calib_cap]
    float* calib_lambda = nullptr;  // optional [calib_cap]
    std::uint32_t* calib_write_cursor = nullptr;  // [1] atomicAdd
    std::uint32_t* gen_verified_cnt = nullptr;  // [1] atomicAdd
    int games = 0;
    int pend_cap = 0;
    int calib_pend_cap = 0;  // >0 when calib_free_stack is split from train free_stack
    int ring_cap = 0;
    int calib_cap = 0;
    float uma_lambda = 8.5F;
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    bool has_multi_lambda = false;
};

struct RlTvGatherArgs {
    const std::uint16_t* ring_tok_priv = nullptr;  // [cap, 39, 144]
    const std::uint32_t* ring_events = nullptr;  // optional [cap, 72]
    const std::int32_t* ring_event_lens = nullptr;  // optional [cap]
    const std::int8_t* ring_desc16 = nullptr;  // [cap, 16]
    const std::uint8_t* ring_rank4_rel = nullptr;  // [cap, 4]
    const float* ring_hero_u = nullptr;  // [cap]
    const float* ring_lambda = nullptr;  // optional [cap]
    std::uint16_t* out_tok_priv = nullptr;  // [B_tv, 39, 144]
    std::uint32_t* out_events = nullptr;  // optional [B_tv, 72]
    std::int32_t* out_event_lens = nullptr;  // optional [B_tv]
    std::int8_t* out_desc16 = nullptr;  // [B_tv, 16]
    std::uint32_t* out_offsets = nullptr;  // [B_tv] = i
    std::uint8_t* out_lc = nullptr;  // [B_tv] = 1
    std::uint8_t* out_rank4_hard = nullptr;  // [B_tv, 4]
    float* out_q_tgt = nullptr;  // [B_tv]
    float* out_q_mask = nullptr;  // [B_tv] = 1.0F
    float* out_q_rk4_soft = nullptr;  // optional [B_tv, 4] one-hot hero final rank
    float* out_q_rk4_opp_soft = nullptr;  // optional [B_tv, 12] VR-1C one-hot opp final ranks
    float* out_lambda = nullptr;  // optional [B_tv]
    int batch_tv = 0;
    int filled_verified = 0;
    int ring_cap = 0;
    float default_lambda = 8.5F;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step = 0ULL;
    std::uint32_t rng_stream_id = 0U;
};

void launch_v72_tv_capture_step(const RlTvCaptureArgs& a, cudaStream_t stream);
void launch_v72_tv_commit_completed(const RlTvCommitArgs& a, cudaStream_t stream);
void launch_v72_tv_gather_minibatch(const RlTvGatherArgs& a, cudaStream_t stream);

// Batched 4-kernel race-free GPU uint4 TV Capture + Commit worklist API (STACK: 0):
//   Pass A  (v72_tv_plan_batched_kernel): 1 thread/lane scans t=0..T-1, emits commit & save jobs.
//   Pass B1 (v72_tv_exec_commit_uint4_kernel): warps copy pend/rb -> ring/calib via uint4 + free.
//   Pass B2 (v72_tv_exec_save_uint4_kernel): zero-atomic pop-only uint4 rb -> pend copy + link.
//   Pass B3 (v72_tv_finalize_save_top_kernel): 1-thread free_stack top decrement.
struct RlTvCommitJob {
    std::uint32_t src_idx = 0U;  // src_is_rb==0: flat pend slot; src_is_rb==1: rb row t*B + g
    std::uint32_t dst_pos = 0U;  // monotonic ring write cursor (wrapped idx = dst_pos % dst_cap)
    std::uint32_t cand_src_idx = 0U;  // src_is_rb==1: t*cap_cands + offsets[t,g] + chosen[t,g]
    std::uint32_t rk4_packed = 0U;  // 4x uint8 actor-relative final ranks packed little-endian
    float hero_u = 0.0F;  // exact terminal payoff for actor seat
    float lambda_val = 8.5F;  // exact per-decision uma_lambda
    std::uint8_t src_is_rb = 0U;  // 0 = pre-existing pend pool, 1 = direct rb->ring shortcut
    std::uint8_t dst_is_calib = 0U;  // 0 = train ring, 1 = held-out calib ring
    std::uint8_t skip_ring_write = 0U;  // 1 if dst ring unavailable (still frees pend slot)
    std::uint8_t pad0 = 0U;
    std::uint32_t pad1 = 0U;
};

static_assert(sizeof(RlTvCommitJob) == 32U, "RlTvCommitJob must be 32 bytes");

struct RlTvSaveJob {
    std::uint32_t rb_idx = 0U;  // rollout row t*B + g
    std::uint32_t cand_src_idx = 0U;  // t*cap_cands + offsets[t,g] + chosen[t,g]
    std::uint32_t pool_rank = 0U;  // unique pop index into train (or calib) free_stack
    std::uint32_t lane_g = 0U;  // game lane index g in [0..B-1]
    std::uint8_t actor_seat = 0U;  // acting seat in 0..3
    std::uint8_t is_calib = 0U;  // 1 if held-out lane, else 0
    std::uint16_t pad0 = 0U;
    std::uint32_t pad1 = 0U;
};

static_assert(sizeof(RlTvSaveJob) == 24U, "RlTvSaveJob must be 24 bytes");

struct RlTvBatchedConfig {
    int games = 0;  // B parallel games
    int horizon = 0;  // T rollout steps
    std::uint32_t cap_cands = 0U;  // per-step compact candidate stride in rollout buffer
    int pend_cap = 0;  // total flat pending pool capacity (train_pend_cap + calib_pend_cap)
    int calib_pend_cap = 0;  // >0 when calib_free_stack is split from train free_stack
    int ring_cap = 0;  // train_ring capacity
    int calib_cap = 0;  // calib_ring capacity
    int max_events = kV72MaxEvents;  // 72 (v6) or 96 (v7)
    int max_commit_jobs = 0;  // capacity of commit_jobs worklist (>= pend_cap + B * T)
    int max_save_jobs = 0;  // capacity of save_jobs worklist (>= B * T)
    float c_tv = 0.0012F;  // train lane Bernoulli base capture rate
    float p_calib = 0.0075F;  // constant held-out ((g&7)==0) Bernoulli capture rate
    float default_lambda = 8.5F;  // fallback lambda written to pend_lambda when lane_lambda==null
    float uma_lambda = 8.5F;  // payoff lambda when has_multi_lambda == false
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma;
    std::uint64_t rng_seed = 0ULL;
    std::uint64_t rng_step_base = 0ULL;  // step t uses rng_step = rng_step_base + t
    std::uint32_t rng_stream_id = 0U;
    bool uniform_train = false;  // true => constant p_cap = c_tv on train lanes
    bool has_multi_lambda = false;  // true => use per-decision lambda in payoff calculation
};

struct RlTvBatchedViews {
    // Rollout buffer inputs ([T, B, ...] and [T, cap_cands, ...])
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
    const mahcu::LaneRolloutMeta* meta_pre_tb = nullptr;  // [T * B]
    const std::uint8_t* valid_step_tb = nullptr;  // optional [T * B] (0 skips step/lane)
    const std::uint8_t* hero_mask_tb = nullptr;  // optional [T * B] (0 skips capture in league)
    const std::uint8_t* term_done_tb = nullptr;  // [T * B] 1 iff hanchan completed on step t
    const std::uint8_t* term_rank4_abs_tb = nullptr;  // [T * B, 4] abs-seat final ranks 0..3
    const float* lane_lambda_b = nullptr;  // optional [B] R-01 per-lane uma_lambda

    // Lock-free flat global pending pool + split free stacks
    std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39 * 144]
    std::uint16_t* pend_tok_ext = nullptr;  // optional [pend_cap, 39 * 16]
    std::uint32_t* pend_events = nullptr;  // optional [pend_cap, max_events]
    std::int32_t* pend_event_lens = nullptr;  // optional [pend_cap]
    std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    std::uint16_t* pend_cand_feat16 = nullptr;  // optional [pend_cap, 16]
    std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    float* pend_lambda = nullptr;  // optional [pend_cap]
    int* pend_head = nullptr;  // [B]
    int* pend_next = nullptr;  // [pend_cap]
    int* free_stack = nullptr;  // [train_pend_cap or pend_cap]
    int* d_free_top = nullptr;  // [1]
    int* calib_free_stack = nullptr;  // optional [calib_pend_cap]
    int* d_calib_free_top = nullptr;  // optional [1]
    std::uint32_t* d_pend_overflow = nullptr;  // optional [1]

    // Physically split train ((g&7)!=0) and held-out calib ((g&7)==0) rings
    std::uint16_t* ring_tok_priv = nullptr;  // [ring_cap, 39 * 144]
    std::uint16_t* ring_tok_ext = nullptr;  // optional [ring_cap, 39 * 16]
    std::uint32_t* ring_events = nullptr;  // optional [ring_cap, max_events]
    std::int32_t* ring_event_lens = nullptr;  // optional [ring_cap]
    std::int8_t* ring_desc16 = nullptr;  // [ring_cap, 16]
    std::uint16_t* ring_cand_feat16 = nullptr;  // optional [ring_cap, 16]
    std::uint8_t* ring_rank4_rel = nullptr;  // [ring_cap, 4]
    float* ring_hero_u = nullptr;  // [ring_cap]
    float* ring_lambda = nullptr;  // optional [ring_cap]
    std::uint32_t* ring_write_cursor = nullptr;  // [1]
    std::uint16_t* calib_tok_priv = nullptr;  // [calib_cap, 39 * 144]
    std::uint16_t* calib_tok_ext = nullptr;  // optional [calib_cap, 39 * 16]
    std::uint32_t* calib_events = nullptr;  // optional [calib_cap, max_events]
    std::int32_t* calib_event_lens = nullptr;  // optional [calib_cap]
    std::int8_t* calib_desc16 = nullptr;  // [calib_cap, 16]
    std::uint16_t* calib_cand_feat16 = nullptr;  // optional [calib_cap, 16]
    std::uint8_t* calib_rank4_rel = nullptr;  // [calib_cap, 4]
    float* calib_hero_u = nullptr;  // [calib_cap]
    float* calib_lambda = nullptr;  // optional [calib_cap]
    std::uint32_t* calib_write_cursor = nullptr;  // [1]
    std::uint32_t* gen_verified_cnt = nullptr;  // optional [1]

    // Pre-allocated GPU staging & worklists (zero local arrays -> STACK: 0)
    std::uint32_t* stage_t_seat = nullptr;  // [T * B] coalesced [k, g] packed (t << 2) | seat
    RlTvCommitJob* commit_jobs = nullptr;  // [max_commit_jobs]
    RlTvSaveJob* save_jobs = nullptr;  // [max_save_jobs]
    std::uint32_t* d_job_counts =
        nullptr;  // [4] {num_commit, num_save, num_train_save, num_calib_save} (zeroed by launcher)
};

void launch_v72_tv_capture_and_commit_batched(
    const RlTvBatchedConfig& cfg,
    const RlTvBatchedViews& v,
    cudaStream_t stream
);

}  // namespace hydra3::v72
