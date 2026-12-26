// On-GPU Delayed Terminal-Verified Critic Ring (`G1-TV`) for Zero-Bootstrap PrivQCritic Training.
// Lock-free flat global pending pool (zero per-lane cap truncation bias) + horizon-independent
// stratified Bernoulli capture + physically split `train_ring` ((g&7)!=0) and `calib_ring`
// ((g&7)==0) for 0.00% held-out leakage and direct O(1) gather.
// Shared cleanly by both `v72_rl_trainer.cu` and `v72_ddp.cu`.
#pragma once

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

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

struct V72TerminalCriticRing {
    using U32 = std::uint32_t;
    using Sz = std::size_t;

    int B = 0;
    int T = 0;
    int S = 0;  // >0 enables G1-TV
    int train_pend_cap = 0;  // training pending pool capacity (>= max(32*B, 8192))
    int calib_pend_cap = 0;  // held-out pending pool capacity (>= max(8*(B/8), 2048))
    int pend_cap = 0;  // total flat pending pool capacity (train_pend_cap + calib_pend_cap)
    int cap = 0;  // train_ring capacity
    int calib_cap = 0;  // calib_ring capacity
    int batch_tv = 0;
    bool has_eg = false;
    bool has_dist_q = false;
    int wire_version = 6;
    int max_events = kV72MaxEvents;

    // Captured per-step rollout meta [T, B] for post-Sweep-1 capture (has full Q_priv!)
    mahcu::LaneRolloutMeta* meta_pre_tb = nullptr;  // [T * B]

    // Lock-free flat global pending pool [pend_cap, ...] + per-lane linked list
    std::uint16_t* pend_tok_priv = nullptr;  // [pend_cap, 39 * 144]
    std::uint16_t* pend_tok_ext = nullptr;  // [pend_cap, 39 * 16] (if wire_version >= 7)
    U32* pend_events = nullptr;  // [pend_cap, max_events] (if has_eg)
    std::int32_t* pend_event_lens = nullptr;  // [pend_cap] (if has_eg)
    std::int8_t* pend_desc16 = nullptr;  // [pend_cap, 16]
    std::uint16_t* pend_cand_feat16 = nullptr;  // [pend_cap, 16] (if wire_version >= 7)
    std::uint8_t* pend_seat = nullptr;  // [pend_cap]
    float* pend_lambda = nullptr;  // [pend_cap] R-01 per-decision uma_lambda
    int* pend_head = nullptr;  // [B] linked-list head (-1 = empty)
    int* pend_next = nullptr;  // [pend_cap] linked-list next (-1 = tail)
    int* train_free_stack = nullptr;  // [train_pend_cap] lock-free training slot stack
    int* d_train_free_top = nullptr;  // [1] training stack top in [0..train_pend_cap]
    int* calib_free_stack = nullptr;  // [calib_pend_cap] lock-free held-out slot stack
    int* d_calib_free_top = nullptr;  // [1] held-out stack top in [0..calib_pend_cap]
    U32* d_pend_overflow = nullptr;  // [1] overflow alert counter

    // Split verified training ring [cap, ...] (strictly training lanes (g&7)!=0)
    std::uint16_t* ring_tok_priv = nullptr;  // [cap, 39 * 144]
    std::uint16_t* ring_tok_ext = nullptr;  // [cap, 39 * 16] (if wire_version >= 7)
    U32* ring_events = nullptr;  // [cap, max_events] (if has_eg)
    std::int32_t* ring_event_lens = nullptr;  // [cap] (if has_eg)
    std::int8_t* ring_desc16 = nullptr;  // [cap, 16]
    std::uint16_t* ring_cand_feat16 = nullptr;  // [cap, 16] (if wire_version >= 7)
    std::uint8_t* ring_rank4_rel = nullptr;  // [cap, 4]
    float* ring_hero_u = nullptr;  // [cap]
    float* ring_lambda = nullptr;  // [cap]
    U32* d_write_cursor = nullptr;  // [1] train_ring atomic cursor
    U32* d_gen_verified = nullptr;  // [1] per-gen train+calib verified count

    // Split verified held-out calibration ring [calib_cap, ...] (strictly (g&7)==0; 0% leakage!)
    std::uint16_t* calib_tok_priv = nullptr;  // [calib_cap, 39 * 144]
    std::uint16_t* calib_tok_ext = nullptr;  // [calib_cap, 39 * 16] (if wire_version >= 7)
    U32* calib_events = nullptr;  // [calib_cap, max_events] (if has_eg)
    std::int32_t* calib_event_lens = nullptr;  // [calib_cap] (if has_eg)
    std::int8_t* calib_desc16 = nullptr;  // [calib_cap, 16]
    std::uint16_t* calib_cand_feat16 = nullptr;  // [calib_cap, 16] (if wire_version >= 7)
    std::uint8_t* calib_rank4_rel = nullptr;  // [calib_cap, 4]
    float* calib_hero_u = nullptr;  // [calib_cap]
    float* calib_lambda = nullptr;  // [calib_cap]
    U32* d_calib_cursor = nullptr;  // [1] calib_ring atomic cursor

    // Contiguous gathered lc=1 minibatch scratch [batch_tv, ...]
    std::uint16_t* mb_tok_priv = nullptr;  // [batch_tv, 39 * 144]
    std::uint16_t* mb_tok_ext = nullptr;  // [batch_tv, 39 * 16] (if wire_version >= 7)
    U32* mb_events = nullptr;  // [batch_tv, max_events] (if has_eg)
    std::int32_t* mb_event_lens = nullptr;  // [batch_tv] (if has_eg)
    std::int8_t* mb_desc16 = nullptr;  // [batch_tv, 16]
    std::uint16_t* mb_cand_feat16 = nullptr;  // [batch_tv, 16] (if wire_version >= 7)
    U32* mb_offsets = nullptr;  // [batch_tv]
    std::uint8_t* mb_lc = nullptr;  // [batch_tv]
    std::uint8_t* mb_rank4_hard = nullptr;  // [batch_tv, 4]
    float* mb_q_tgt = nullptr;  // [batch_tv]
    float* mb_q_mask = nullptr;  // [batch_tv]
    float* mb_q_rk4_soft = nullptr;  // [batch_tv, 4] (if has_dist_q)
    float* mb_lambda = nullptr;  // [batch_tv]
    float* mb_loss7 = nullptr;  // [7]

    // Batched 4-kernel uint4 capture+commit staging & worklists (Pass A / B1 / B2 / B3)
    int max_commit_jobs = 0;  // pend_cap + B * T
    int max_save_jobs = 0;  // B * T
    U32* batch_stage_t_seat = nullptr;  // [T * B] coalesced [k, g] packed (t << 2) | seat
    RlTvCommitJob* batch_commit_jobs = nullptr;  // [max_commit_jobs]
    RlTvSaveJob* batch_save_jobs = nullptr;  // [max_save_jobs]
    U32* d_batch_job_counts =
        nullptr;  // [4] {num_commit, num_save, num_train_save, num_calib_save}

    static void ck_tv(cudaError_t err, const char* msg) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
        }
    }

    void allocate(
        int games,
        int horizon,
        int slots_per_game,
        int ring_cap,
        bool enable_eg,
        bool enable_dist_q,
        cudaStream_t stream,
        int wire_ver = 6,
        int max_ev = 0,
        int tv_batch_override = 0
    ) {
        release();
        if (games <= 0 || horizon <= 0 || slots_per_game <= 0 || ring_cap <= 0) {
            return;
        }
        B = games;
        T = horizon;
        S = slots_per_game;
        const int calib_lanes = std::max(1, games / 8);
        train_pend_cap = std::max(slots_per_game * games, std::max(32 * games, 8192));
        calib_pend_cap = std::max(
            std::max(1, slots_per_game / 2) * calib_lanes,
            std::max(8 * calib_lanes, 2048)
        );
        pend_cap = train_pend_cap + calib_pend_cap;
        cap = ring_cap;
        calib_cap = (ring_cap >= 2048) ? std::max(ring_cap / 4, 2048) : std::max(ring_cap / 2, 256);
        batch_tv =
            (tv_batch_override > 0) ? std::min(tv_batch_override, ring_cap) : std::min(games, 1024);
        has_eg = enable_eg;
        has_dist_q = enable_dist_q;
        wire_version = (wire_ver >= 7) ? wire_ver : 6;
        max_events = (max_ev > 0) ? max_ev : ((wire_version >= 7) ? kV73MaxEvents : kV72MaxEvents);

        const Sz tb = static_cast<Sz>(T) * static_cast<Sz>(B);
        const Sz tpc = static_cast<Sz>(train_pend_cap);
        const Sz cpc = static_cast<Sz>(calib_pend_cap);
        const Sz pc = static_cast<Sz>(pend_cap);
        const Sz cu = static_cast<Sz>(cap);
        const Sz ccu = static_cast<Sz>(calib_cap);
        const Sz bt = static_cast<Sz>(batch_tv);
        const Sz ev_s = static_cast<Sz>(max_events);
        constexpr Sz kExtFloats = static_cast<Sz>(kV72SeqLen * kV73TokExtCols);
        constexpr Sz kCfCols = static_cast<Sz>(kV73CandFeatCols);
        auto mal = [](auto*& p, Sz n, const char* tag) {
            ck_tv(cudaMalloc(&p, n * sizeof(*p)), tag);
        };

        mal(meta_pre_tb, tb, "tv meta_pre_tb");

        mal(pend_tok_priv, pc * static_cast<Sz>(kV72PrivWireFloats), "tv pend_tok");
        if (wire_version >= 7) {
            mal(pend_tok_ext, pc * kExtFloats, "tv pend_tok_ext");
            mal(pend_cand_feat16, pc * kCfCols, "tv pend_cf");
        }
        if (has_eg) {
            mal(pend_events, pc * ev_s, "tv pend_ev");
            mal(pend_event_lens, pc, "tv pend_evl");
        }
        mal(pend_desc16, pc * 16U, "tv pend_desc");
        mal(pend_seat, pc, "tv pend_seat");
        mal(pend_lambda, pc, "tv pend_lam");
        mal(pend_head, static_cast<Sz>(B), "tv pend_head");
        mal(pend_next, pc, "tv pend_next");
        mal(train_free_stack, tpc, "tv train_free_stack");
        mal(d_train_free_top, 1U, "tv train_free_top");
        mal(calib_free_stack, cpc, "tv calib_free_stack");
        mal(d_calib_free_top, 1U, "tv calib_free_top");
        mal(d_pend_overflow, 1U, "tv pend_ovf");

        mal(ring_tok_priv, cu * static_cast<Sz>(kV72PrivWireFloats), "tv ring_tok");
        if (wire_version >= 7) {
            mal(ring_tok_ext, cu * kExtFloats, "tv ring_tok_ext");
            mal(ring_cand_feat16, cu * kCfCols, "tv ring_cf");
        }
        if (has_eg) {
            mal(ring_events, cu * ev_s, "tv ring_ev");
            mal(ring_event_lens, cu, "tv ring_evl");
        }
        mal(ring_desc16, cu * 16U, "tv ring_desc");
        mal(ring_rank4_rel, cu * 4U, "tv ring_rk4");
        mal(ring_hero_u, cu, "tv ring_u");
        mal(ring_lambda, cu, "tv ring_lam");
        mal(d_write_cursor, 1U, "tv cursor");
        mal(d_gen_verified, 1U, "tv gver");

        mal(calib_tok_priv, ccu * static_cast<Sz>(kV72PrivWireFloats), "tv calib_tok");
        if (wire_version >= 7) {
            mal(calib_tok_ext, ccu * kExtFloats, "tv calib_tok_ext");
            mal(calib_cand_feat16, ccu * kCfCols, "tv calib_cf");
        }
        if (has_eg) {
            mal(calib_events, ccu * ev_s, "tv calib_ev");
            mal(calib_event_lens, ccu, "tv calib_evl");
        }
        mal(calib_desc16, ccu * 16U, "tv calib_desc");
        mal(calib_rank4_rel, ccu * 4U, "tv calib_rk4");
        mal(calib_hero_u, ccu, "tv calib_u");
        mal(calib_lambda, ccu, "tv calib_lam");
        mal(d_calib_cursor, 1U, "tv ccursor");

        mal(mb_tok_priv, bt * static_cast<Sz>(kV72PrivWireFloats), "tv mb_tok");
        if (wire_version >= 7) {
            mal(mb_tok_ext, bt * kExtFloats, "tv mb_tok_ext");
            mal(mb_cand_feat16, bt * kCfCols, "tv mb_cf");
        }
        if (has_eg) {
            mal(mb_events, bt * ev_s, "tv mb_ev");
            mal(mb_event_lens, bt, "tv mb_evl");
        }
        mal(mb_desc16, bt * 16U, "tv mb_desc");
        mal(mb_offsets, bt, "tv mb_off");
        mal(mb_lc, bt, "tv mb_lc");
        mal(mb_rank4_hard, bt * 4U, "tv mb_rk4");
        mal(mb_q_tgt, bt, "tv mb_qtgt");
        mal(mb_q_mask, bt, "tv mb_qmask");
        if (has_dist_q) {
            mal(mb_q_rk4_soft, bt * 4U, "tv mb_qrk4");
        }
        mal(mb_lambda, bt, "tv mb_lam");
        mal(mb_loss7, 7U, "tv mb_loss7");

        max_save_jobs = static_cast<int>(tb);
        max_commit_jobs = pend_cap + max_save_jobs;
        mal(batch_stage_t_seat, tb, "tv batch_stage");
        mal(batch_commit_jobs, static_cast<Sz>(max_commit_jobs), "tv batch_cjobs");
        mal(batch_save_jobs, static_cast<Sz>(max_save_jobs), "tv batch_sjobs");
        mal(d_batch_job_counts, 4U, "tv batch_jcnt");

        std::vector<int> init_head(static_cast<Sz>(B), -1);
        std::vector<int> init_next(pc, -1);
        std::vector<int> init_train_stack(tpc, 0);
        std::iota(init_train_stack.begin(), init_train_stack.end(), 0);
        std::vector<int> init_calib_stack(cpc, 0);
        std::iota(init_calib_stack.begin(), init_calib_stack.end(), train_pend_cap);
        ck_tv(
            cudaMemcpyAsync(
                pend_head,
                init_head.data(),
                init_head.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init head"
        );
        ck_tv(
            cudaMemcpyAsync(
                pend_next,
                init_next.data(),
                init_next.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init next"
        );
        ck_tv(
            cudaMemcpyAsync(
                train_free_stack,
                init_train_stack.data(),
                init_train_stack.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init train stack"
        );
        ck_tv(
            cudaMemcpyAsync(
                d_train_free_top,
                &train_pend_cap,
                sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init train top"
        );
        ck_tv(
            cudaMemcpyAsync(
                calib_free_stack,
                init_calib_stack.data(),
                init_calib_stack.size() * sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init calib stack"
        );
        ck_tv(
            cudaMemcpyAsync(
                d_calib_free_top,
                &calib_pend_cap,
                sizeof(int),
                cudaMemcpyHostToDevice,
                stream
            ),
            "tv init calib top"
        );
        ck_tv(cudaMemsetAsync(d_pend_overflow, 0, sizeof(U32), stream), "tv zero ovf");
        ck_tv(cudaMemsetAsync(d_write_cursor, 0, sizeof(U32), stream), "tv zero cursor");
        ck_tv(cudaMemsetAsync(d_gen_verified, 0, sizeof(U32), stream), "tv zero gver");
        ck_tv(cudaMemsetAsync(d_calib_cursor, 0, sizeof(U32), stream), "tv zero ccursor");
        ck_tv(cudaMemsetAsync(d_batch_job_counts, 0, 4U * sizeof(U32), stream), "tv zero jcnt");
        ck_tv(cudaStreamSynchronize(stream), "tv init sync");
    }

    void release() noexcept {
        auto fr = [](auto*& p) {
            if (p != nullptr) {
                (void)cudaFree(p);
                p = nullptr;
            }
        };
        fr(meta_pre_tb);
        fr(pend_tok_priv);
        fr(pend_tok_ext);
        fr(pend_events);
        fr(pend_event_lens);
        fr(pend_desc16);
        fr(pend_cand_feat16);
        fr(pend_seat);
        fr(pend_lambda);
        fr(pend_head);
        fr(pend_next);
        fr(train_free_stack);
        fr(d_train_free_top);
        fr(calib_free_stack);
        fr(d_calib_free_top);
        fr(d_pend_overflow);
        fr(ring_tok_priv);
        fr(ring_tok_ext);
        fr(ring_events);
        fr(ring_event_lens);
        fr(ring_desc16);
        fr(ring_cand_feat16);
        fr(ring_rank4_rel);
        fr(ring_hero_u);
        fr(ring_lambda);
        fr(d_write_cursor);
        fr(d_gen_verified);
        fr(calib_tok_priv);
        fr(calib_tok_ext);
        fr(calib_events);
        fr(calib_event_lens);
        fr(calib_desc16);
        fr(calib_cand_feat16);
        fr(calib_rank4_rel);
        fr(calib_hero_u);
        fr(calib_lambda);
        fr(d_calib_cursor);
        fr(mb_tok_priv);
        fr(mb_tok_ext);
        fr(mb_events);
        fr(mb_event_lens);
        fr(mb_desc16);
        fr(mb_cand_feat16);
        fr(mb_offsets);
        fr(mb_lc);
        fr(mb_rank4_hard);
        fr(mb_q_tgt);
        fr(mb_q_mask);
        fr(mb_q_rk4_soft);
        fr(mb_lambda);
        fr(mb_loss7);
        fr(batch_stage_t_seat);
        fr(batch_commit_jobs);
        fr(batch_save_jobs);
        fr(d_batch_job_counts);
        B = 0;
        T = 0;
        S = 0;
        train_pend_cap = 0;
        calib_pend_cap = 0;
        pend_cap = 0;
        cap = 0;
        calib_cap = 0;
        batch_tv = 0;
        max_commit_jobs = 0;
        max_save_jobs = 0;
        wire_version = 6;
        max_events = kV72MaxEvents;
    }

    ~V72TerminalCriticRing() {
        release();
    }

    V72TerminalCriticRing() = default;
    V72TerminalCriticRing(const V72TerminalCriticRing&) = delete;
    V72TerminalCriticRing& operator=(const V72TerminalCriticRing&) = delete;

    bool enabled() const noexcept {
        return S > 0 && cap > 0 && pend_cap > 0;
    }

    bool is_v73() const noexcept {
        return wire_version >= 7;
    }

    RlTvV73CaptureExt capture_v73_ext(
        const std::uint16_t* tok_ext_b,
        const std::uint16_t* cand_feat_c
    ) const noexcept {
        return {tok_ext_b, cand_feat_c, pend_tok_ext, pend_cand_feat16, max_events};
    }

    RlTvV73CommitExt commit_v73_ext() const noexcept {
        return {
            pend_tok_ext,
            pend_cand_feat16,
            ring_tok_ext,
            ring_cand_feat16,
            calib_tok_ext,
            calib_cand_feat16,
            max_events
        };
    }

    RlTvV73GatherExt gather_v73_ext(bool from_calib = false) const noexcept {
        return {
            from_calib ? calib_tok_ext : ring_tok_ext,
            from_calib ? calib_cand_feat16 : ring_cand_feat16,
            mb_tok_ext,
            mb_cand_feat16,
            max_events
        };
    }

    // Replaces T x (capture + commit) serial single-warp launches with 4 race-free uint4 kernels
    // (Pass A plan -> Pass B1 uint4 commit -> Pass B2 pop-only uint4 save -> Pass B3 top finalize).
    void capture_and_commit_rollout_batched(const V72TvRolloutInput& in, cudaStream_t stream) {
        if (!enabled()) {
            return;
        }
        const int eff_horizon = (in.horizon > 0) ? in.horizon : T;
        if (eff_horizon <= 0) {
            return;
        }
        if (eff_horizon > T) {
            throw std::invalid_argument(
                "V72TerminalCriticRing::capture_and_commit_rollout_batched: horizon exceeds T"
            );
        }
        if (in.reset_gen_verified && d_gen_verified != nullptr) {
            ck_tv(cudaMemsetAsync(d_gen_verified, 0, sizeof(U32), stream), "tv batch zero gver");
        }

        RlTvBatchedConfig bcfg{};
        bcfg.games = B;
        bcfg.horizon = eff_horizon;
        bcfg.cap_cands = in.cap_cands;
        bcfg.pend_cap = pend_cap;
        bcfg.calib_pend_cap = calib_pend_cap;
        bcfg.ring_cap = cap;
        bcfg.calib_cap = calib_cap;
        bcfg.max_events = max_events;
        bcfg.max_commit_jobs = max_commit_jobs;
        bcfg.max_save_jobs = max_save_jobs;
        bcfg.c_tv = in.c_tv;
        bcfg.p_calib = in.p_calib;
        bcfg.default_lambda = in.uma_lambda;
        bcfg.uma_lambda = in.uma_lambda;
        bcfg.utility_mode = in.utility_mode;
        bcfg.rng_seed = in.rng_seed;
        bcfg.rng_step_base = in.rng_step_base;
        bcfg.rng_stream_id = in.rng_stream_id;
        bcfg.uniform_train = in.uniform_train;
        bcfg.has_multi_lambda = in.has_multi_lambda;

        RlTvBatchedViews bv{};
        bv.tok_priv_tb = in.tok_priv_tb;
        bv.tok_ext_tb = is_v73() ? in.tok_ext_tb : nullptr;
        bv.events_tb = has_eg ? in.events_tb : nullptr;
        bv.event_lens_tb = has_eg ? in.event_lens_tb : nullptr;
        bv.desc_compact_tc = in.desc_compact_tc;
        bv.cand_feat_tc = is_v73() ? in.cand_feat_tc : nullptr;
        bv.offsets_tb = in.offsets_tb;
        bv.lc_tb = in.lc_tb;
        bv.chosen_idx_tb = in.chosen_idx_tb;
        bv.cat_win_tb = in.cat_win_tb;
        bv.meta_pre_tb = (in.meta_pre_tb_opt != nullptr) ? in.meta_pre_tb_opt : meta_pre_tb;
        bv.valid_step_tb = in.valid_step_tb;
        bv.hero_mask_tb = in.hero_mask_tb;
        bv.term_done_tb = in.term_done_tb;
        bv.term_rank4_abs_tb = in.term_rank4_abs_tb;
        bv.lane_lambda_b = in.lane_lambda_b;

        bv.pend_tok_priv = pend_tok_priv;
        bv.pend_tok_ext = pend_tok_ext;
        bv.pend_events = pend_events;
        bv.pend_event_lens = pend_event_lens;
        bv.pend_desc16 = pend_desc16;
        bv.pend_cand_feat16 = pend_cand_feat16;
        bv.pend_seat = pend_seat;
        bv.pend_lambda = pend_lambda;
        bv.pend_head = pend_head;
        bv.pend_next = pend_next;
        bv.free_stack = train_free_stack;
        bv.d_free_top = d_train_free_top;
        bv.calib_free_stack = calib_free_stack;
        bv.d_calib_free_top = d_calib_free_top;
        bv.d_pend_overflow = d_pend_overflow;

        bv.ring_tok_priv = ring_tok_priv;
        bv.ring_tok_ext = ring_tok_ext;
        bv.ring_events = ring_events;
        bv.ring_event_lens = ring_event_lens;
        bv.ring_desc16 = ring_desc16;
        bv.ring_cand_feat16 = ring_cand_feat16;
        bv.ring_rank4_rel = ring_rank4_rel;
        bv.ring_hero_u = ring_hero_u;
        bv.ring_lambda = ring_lambda;
        bv.ring_write_cursor = d_write_cursor;

        bv.calib_tok_priv = calib_tok_priv;
        bv.calib_tok_ext = calib_tok_ext;
        bv.calib_events = calib_events;
        bv.calib_event_lens = calib_event_lens;
        bv.calib_desc16 = calib_desc16;
        bv.calib_cand_feat16 = calib_cand_feat16;
        bv.calib_rank4_rel = calib_rank4_rel;
        bv.calib_hero_u = calib_hero_u;
        bv.calib_lambda = calib_lambda;
        bv.calib_write_cursor = d_calib_cursor;
        bv.gen_verified_cnt = d_gen_verified;

        bv.stage_t_seat = batch_stage_t_seat;
        bv.commit_jobs = batch_commit_jobs;
        bv.save_jobs = batch_save_jobs;
        bv.d_job_counts = d_batch_job_counts;

        launch_v72_tv_capture_and_commit_batched(bcfg, bv, stream);
    }

    // Builds V72ForwardInput for a gathered TV minibatch (batch_size <= batch_tv).
    // In pure V_head mode (q_rk4_weight <= 0 && q_mse_weight <= 0), sets total_cands = 0 and
    // nulls desc_i8/offsets/legal_count/cand_feat_bf16 so EditScorer FWD/BWD is skipped cleanly.
    [[nodiscard]] V72ForwardInput make_tv_forward_input(
        int batch_size,
        bool pure_vhead,
        const V72PayoffVec& payoff_vec,
        bool multi_lambda = false,
        V72UtilityMode utility_mode = V72UtilityMode::TenhouUma
    ) const noexcept {
        const bool need_scorer = !pure_vhead;
        V72ForwardInput fin{};
        fin.batch = batch_size;
        fin.total_cands = need_scorer ? batch_size : 0;
        fin.tokens_bf16 = reinterpret_cast<const __nv_bfloat16*>(mb_tok_priv);
        fin.tok_ext_bf16 =
            (mb_tok_ext != nullptr) ? reinterpret_cast<const __nv_bfloat16*>(mb_tok_ext) : nullptr;
        fin.cand_feat_bf16 = (need_scorer && mb_cand_feat16 != nullptr)
            ? reinterpret_cast<const __nv_bfloat16*>(mb_cand_feat16)
            : nullptr;
        fin.desc_i8 = need_scorer ? mb_desc16 : nullptr;
        fin.offsets = need_scorer ? mb_offsets : nullptr;
        fin.legal_count = need_scorer ? mb_lc : nullptr;
        fin.events_u32 = has_eg ? mb_events : nullptr;
        fin.event_lens = has_eg ? mb_event_lens : nullptr;
        fin.event_seq_len = has_eg ? max_events : 0;
        fin.event_stride = has_eg ? max_events : 0;
        fin.skip_value_head = false;
        fin.skip_belief_heads = true;
        fin.skip_q_pub_head = true;
        fin.q_payoff = payoff_vec;
        if constexpr (requires { fin.q_lane_lambda_opt; }) {
            fin.q_lane_lambda_opt = multi_lambda ? mb_lambda : nullptr;
        }
        if constexpr (requires { fin.q_utility_mode; }) {
            fin.q_utility_mode = utility_mode;
        }
        return fin;
    }

    // Runs 1 terminal-verified critic gather + forward + backward pass, skipping EditScorer
    // completely whenever q_rk4_weight <= 0 && q_mse_weight <= 0 (pure V_head mode).
    void train_minibatch_step(
        V72ModelParams& privq,
        V72ModelWorkspace& ws_privq,
        const V72TvTrainStepConfig& tcfg,
        cudaStream_t stream
    ) const {
        if (!enabled() || tcfg.filled_verified <= 0 || batch_tv <= 0) {
            return;
        }
        const bool pure_vhead = (tcfg.q_rk4_weight <= 0.0F && tcfg.q_mse_weight <= 0.0F);
        RlTvGatherArgs ga{};
        ga.ring_tok_priv = ring_tok_priv;
        ga.ring_events = ring_events;
        ga.ring_event_lens = ring_event_lens;
        ga.ring_desc16 = ring_desc16;
        ga.ring_rank4_rel = ring_rank4_rel;
        ga.ring_hero_u = ring_hero_u;
        ga.ring_lambda = ring_lambda;
        ga.out_tok_priv = mb_tok_priv;
        ga.out_events = mb_events;
        ga.out_event_lens = mb_event_lens;
        ga.out_desc16 = mb_desc16;
        ga.out_offsets = mb_offsets;
        ga.out_lc = mb_lc;
        ga.out_rank4_hard = mb_rank4_hard;
        ga.out_q_tgt = mb_q_tgt;
        ga.out_q_mask = mb_q_mask;
        ga.out_q_rk4_soft = mb_q_rk4_soft;
        ga.out_q_rk4_opp_soft =
            (!pure_vhead && tcfg.qboost4_active) ? tcfg.q_rk4_opp_mb_opt : nullptr;
        ga.out_lambda = mb_lambda;
        ga.batch_tv = batch_tv;
        ga.filled_verified = tcfg.filled_verified;
        ga.ring_cap = cap;
        ga.default_lambda = tcfg.uma_lambda;
        ga.rng_seed = tcfg.rng_seed;
        ga.rng_step = tcfg.rng_step;
        ga.rng_stream_id = tcfg.rng_stream_id;
        launch_v72_tv_gather_minibatch_v73(ga, gather_v73_ext(false), stream);

        const V72ForwardInput fin_tv = make_tv_forward_input(
            batch_tv,
            pure_vhead,
            tcfg.payoff_vec,
            tcfg.multi_lambda,
            tcfg.utility_mode
        );
        V72ForwardOutput fout_tv{};
        v72_model_forward(privq, ws_privq, fin_tv, fout_tv, true, stream);

        V72LossTargets qtgt_tv{};
        if (!pure_vhead) {
            qtgt_tv.q_targets = mb_q_tgt;
            qtgt_tv.q_mask = mb_q_mask;
            qtgt_tv.q_weight = (tcfg.q_mse_weight <= 0.0F)
                ? 0.0F
                : ((tcfg.dist_q_rank4 ? tcfg.q_mse_weight : 1.0F) * tcfg.tv_scale);
            qtgt_tv.q_huber_delta = tcfg.q_huber_delta;
            qtgt_tv.q_rank4_soft_targets = tcfg.dist_q_rank4 ? mb_q_rk4_soft : nullptr;
            qtgt_tv.q_rank4_mask = tcfg.dist_q_rank4 ? mb_q_mask : nullptr;
            qtgt_tv.q_rank4_weight = tcfg.dist_q_rank4 ? (tcfg.q_rk4_weight * tcfg.tv_scale) : 0.0F;
            qtgt_tv.q_rank4_opp_soft_targets =
                tcfg.qboost4_active ? tcfg.q_rk4_opp_mb_opt : nullptr;
            qtgt_tv.q_rank4_opp_mask = tcfg.qboost4_active ? mb_q_mask : nullptr;
            qtgt_tv.fix_qmse_jacobian = tcfg.fix_qmse_jacobian;
        }
        qtgt_tv.rank4_targets = mb_rank4_hard;
        qtgt_tv.rank4_weight = tcfg.rank4_weight * tcfg.tv_scale;
        qtgt_tv.hlgauss_weight = 0.0F;
        if constexpr (requires { qtgt_tv.q_lane_lambda_opt; }) {
            qtgt_tv.q_lane_lambda_opt = tcfg.multi_lambda ? mb_lambda : nullptr;
            qtgt_tv.q_utility_mode = tcfg.utility_mode;
        }
        v72_model_backward_and_loss(privq, ws_privq, fin_tv, qtgt_tv, mb_loss7, stream);
    }
};

struct V72PooledCalibStats {
    int n = 0;
    float pred_rms = 0.0F;
    float slope = 0.0F;
    float slope_se = 0.0F;
    float corr = 0.0F;
    float sign_acc = 0.0F;
};

// Rolling host ring of strictly uniform counterfactual fork pairs (up to kCap = 4096) for
// statistically valid pooled calibration (pred_rms, OLS slope + SE, Pearson r, sign accuracy).
struct V72PooledRegretCalib {
    static constexpr std::size_t kCap = 4096U;
    std::vector<double> pred;
    std::vector<double> target;
    std::size_t cursor = 0U;

    void push(double d_pred, double d_true) {
        if (pred.size() < kCap) {
            pred.push_back(d_pred);
            target.push_back(d_true);
        } else {
            pred[cursor] = d_pred;
            target[cursor] = d_true;
            cursor = (cursor + 1U) % kCap;
        }
    }

    V72PooledCalibStats compute() const noexcept {
        V72PooledCalibStats st{};
        const std::size_t n = pred.size();
        if (n == 0U) {
            return st;
        }
        st.n = static_cast<int>(n);
        const double dn = static_cast<double>(n);
        double sx = 0.0;
        double sy = 0.0;
        double sxx = 0.0;
        double syy = 0.0;
        double sxy = 0.0;
        int sign_ok = 0;
        for (std::size_t i = 0U; i < n; ++i) {
            const double x = pred[i];
            const double y = target[i];
            sx += x;
            sy += y;
            sxx += x * x;
            syy += y * y;
            sxy += x * y;
            if ((x >= 0.0) == (y >= 0.0)) {
                ++sign_ok;
            }
        }
        st.pred_rms = static_cast<float>(std::sqrt(sxx / dn));
        st.sign_acc = static_cast<float>(static_cast<double>(sign_ok) / dn);
        if (sxx > 1.0e-12) {
            const double b = sxy / sxx;
            st.slope = static_cast<float>(std::clamp(b, -10.0, 10.0));
            if (n > 2U) {
                double rss = 0.0;
                for (std::size_t i = 0U; i < n; ++i) {
                    const double r = target[i] - b * pred[i];
                    rss += r * r;
                }
                const double s2 = rss / static_cast<double>(n - 1U);
                st.slope_se = static_cast<float>(std::sqrt(std::max(0.0, s2 / sxx)));
            }
        }
        const double mx = sx / dn;
        const double my = sy / dn;
        const double vx = std::max(0.0, sxx - dn * mx * mx);
        const double vy = std::max(0.0, syy - dn * my * my);
        if (vx > 1.0e-12 && vy > 1.0e-12) {
            const double cov = sxy - dn * mx * my;
            st.corr = static_cast<float>(std::clamp(cov / std::sqrt(vx * vy), -1.0, 1.0));
        }
        return st;
    }
};

struct V72TvUniformEval {
    float q_mse = 0.0F;
    float rk4_ce = 0.0F;
    int count = 0;
};

// Strictly read-only EMA PrivQCritic evaluation directly on the physically split held-out
// calibration ring (`calib_ring`, populated exclusively from `(g&7)==0` constant-p Bernoulli
// samples -> 0.00% training leakage, VIF=1.00x, O(1) direct gather!).
inline V72TvUniformEval v72_eval_tv_uniform_ema(
    const V72TerminalCriticRing& tv_ring,
    const V72ModelParams& privq_ema,
    V72ModelWorkspace& ws_privq,
    const V72PayoffVec& payoff_vec,
    int calib_filled,
    std::uint64_t rng_seed,
    std::uint64_t rng_step,
    std::uint32_t rng_stream_id,
    cudaStream_t stream,
    bool multi_lambda = false,
    V72UtilityMode utility_mode = V72UtilityMode::TenhouUma,
    float default_lambda = 8.5F,
    bool pure_vhead = false
) {
    V72TvUniformEval ev{};
    if (!tv_ring.enabled() || calib_filled <= 0 || tv_ring.batch_tv <= 0 ||
        tv_ring.calib_cap <= 0) {
        return ev;
    }
    const int bt = std::min(tv_ring.batch_tv, calib_filled);
    RlTvGatherArgs ga{};
    ga.ring_tok_priv = tv_ring.calib_tok_priv;
    ga.ring_events = tv_ring.calib_events;
    ga.ring_event_lens = tv_ring.calib_event_lens;
    ga.ring_desc16 = tv_ring.calib_desc16;
    ga.ring_rank4_rel = tv_ring.calib_rank4_rel;
    ga.ring_hero_u = tv_ring.calib_hero_u;
    ga.ring_lambda = tv_ring.calib_lambda;
    ga.out_tok_priv = tv_ring.mb_tok_priv;
    ga.out_events = tv_ring.mb_events;
    ga.out_event_lens = tv_ring.mb_event_lens;
    ga.out_desc16 = tv_ring.mb_desc16;
    ga.out_offsets = tv_ring.mb_offsets;
    ga.out_lc = tv_ring.mb_lc;
    ga.out_rank4_hard = tv_ring.mb_rank4_hard;
    ga.out_q_tgt = tv_ring.mb_q_tgt;
    ga.out_q_mask = tv_ring.mb_q_mask;
    ga.out_q_rk4_soft = tv_ring.mb_q_rk4_soft;
    ga.out_lambda = tv_ring.mb_lambda;
    ga.batch_tv = bt;
    ga.filled_verified = calib_filled;
    ga.ring_cap = tv_ring.calib_cap;
    ga.default_lambda = default_lambda;
    ga.rng_seed = rng_seed;
    ga.rng_step = rng_step;
    ga.rng_stream_id = rng_stream_id;
    launch_v72_tv_gather_minibatch_v73(ga, tv_ring.gather_v73_ext(true), stream);

    const V72ForwardInput fin =
        tv_ring.make_tv_forward_input(bt, pure_vhead, payoff_vec, multi_lambda, utility_mode);
    V72ForwardOutput fout{};
    v72_model_forward(privq_ema, ws_privq, fin, fout, false, stream);

    const std::size_t btu = static_cast<std::size_t>(bt);
    std::vector<float> h_qpred;
    std::vector<float> h_lambda;
    std::vector<float> h_qtgt(btu, 0.0F);
    std::vector<float> h_qmask(btu, 0.0F);
    std::vector<float> h_rk4_logits(btu * 16U, 0.0F);
    std::vector<std::uint8_t> h_rk4_hard(btu * 4U, 255U);
    if (!pure_vhead) {
        h_qpred.assign(btu, 0.0F);
        V72TerminalCriticRing::ck_tv(
            cudaMemcpyAsync(
                h_qpred.data(),
                fout.action_logits,
                btu * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "tv unif qpred"
        );
    } else if (multi_lambda && tv_ring.mb_lambda != nullptr) {
        h_lambda.assign(btu, default_lambda);
        V72TerminalCriticRing::ck_tv(
            cudaMemcpyAsync(
                h_lambda.data(),
                tv_ring.mb_lambda,
                btu * sizeof(float),
                cudaMemcpyDeviceToHost,
                stream
            ),
            "tv unif lambda"
        );
    }
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_qtgt.data(),
            tv_ring.mb_q_tgt,
            btu * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif qtgt"
    );
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_qmask.data(),
            tv_ring.mb_q_mask,
            btu * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif qmask"
    );
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_rk4_logits.data(),
            fout.rank4_logits,
            btu * 16U * sizeof(float),
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif rk4l"
    );
    V72TerminalCriticRing::ck_tv(
        cudaMemcpyAsync(
            h_rk4_hard.data(),
            tv_ring.mb_rank4_hard,
            btu * 4U,
            cudaMemcpyDeviceToHost,
            stream
        ),
        "tv unif rk4h"
    );
    V72TerminalCriticRing::ck_tv(cudaStreamSynchronize(stream), "tv unif sync");

    double mse_sum = 0.0;
    double ce_sum = 0.0;
    int cnt = 0;
    for (int i = 0; i < bt; ++i) {
        const std::size_t iu = static_cast<std::size_t>(i);
        if (h_qmask[iu] < 0.5F) {
            continue;
        }
        if (pure_vhead) {
            // Pure V_head mode: evaluate hero ValueHead rank-4 logits [i*16 + 0..3] directly.
            const float* z0 = h_rk4_logits.data() + iu * 16U;
            const double mx = std::max({z0[0], z0[1], z0[2], z0[3]});
            const double e0 = std::exp(static_cast<double>(z0[0]) - mx);
            const double e1 = std::exp(static_cast<double>(z0[1]) - mx);
            const double e2 = std::exp(static_cast<double>(z0[2]) - mx);
            const double e3 = std::exp(static_cast<double>(z0[3]) - mx);
            const double se = std::max(e0 + e1 + e2 + e3, 1.0e-30);
            const double lse = mx + std::log(se);
            const V72PayoffVec pv = (!h_lambda.empty())
                ? V72PayoffVec{{1.0F, 0.5F, 0.0F, -(h_lambda[iu] / 6.0F)}}
                : payoff_vec;
            const double v_pred =
                (e0 * static_cast<double>(pv.u[0]) + e1 * static_cast<double>(pv.u[1]) +
                 e2 * static_cast<double>(pv.u[2]) + e3 * static_cast<double>(pv.u[3])) /
                se;
            const double diff = v_pred - static_cast<double>(h_qtgt[iu]);
            mse_sum += 0.5 * diff * diff;
            const int tgt_r = static_cast<int>(h_rk4_hard[iu * 4U]);
            if (tgt_r >= 0 && tgt_r < 4) {
                ce_sum += -(static_cast<double>(z0[tgt_r]) - lse);
            }
        } else {
            const double diff = static_cast<double>(h_qpred[iu]) - static_cast<double>(h_qtgt[iu]);
            mse_sum += 0.5 * diff * diff;
            double sample_ce = 0.0;
            for (int rel = 0; rel < 4; ++rel) {
                const int tgt_r =
                    static_cast<int>(h_rk4_hard[iu * 4U + static_cast<std::size_t>(rel)]);
                const float* z =
                    h_rk4_logits.data() + iu * 16U + static_cast<std::size_t>(rel) * 4U;
                const double mx = std::max({z[0], z[1], z[2], z[3]});
                const double se = std::exp(z[0] - mx) + std::exp(z[1] - mx) + std::exp(z[2] - mx) +
                    std::exp(z[3] - mx);
                const double lse = mx + std::log(std::max(se, 1.0e-30));
                if (tgt_r >= 0 && tgt_r < 4) {
                    sample_ce += -(static_cast<double>(z[tgt_r]) - lse);
                }
            }
            ce_sum += 0.25 * sample_ce;
        }
        ++cnt;
    }
    if (cnt > 0) {
        ev.count = cnt;
        ev.q_mse = static_cast<float>(mse_sum / static_cast<double>(cnt));
        ev.rk4_ce = static_cast<float>(ce_sum / static_cast<double>(cnt));
    }
    return ev;
}

}  // namespace hydra3::v72::detail
