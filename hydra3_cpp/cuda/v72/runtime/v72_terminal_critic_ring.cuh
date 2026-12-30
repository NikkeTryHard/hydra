#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#include "v72_terminal_critic_types.cuh"

namespace hydra3::v72::detail {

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

    static void ck_tv(cudaError_t err, const char* msg);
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
    );
    void release() noexcept;
    ~V72TerminalCriticRing();
    V72TerminalCriticRing() = default;
    V72TerminalCriticRing(const V72TerminalCriticRing&) = delete;
    V72TerminalCriticRing& operator=(const V72TerminalCriticRing&) = delete;
    bool enabled() const noexcept;
    bool is_v73() const noexcept;
    RlTvV73CaptureExt capture_v73_ext(
        const std::uint16_t* tok_ext_b,
        const std::uint16_t* cand_feat_c
    ) const noexcept;
    RlTvV73CommitExt commit_v73_ext() const noexcept;
    RlTvV73GatherExt gather_v73_ext(bool from_calib = false) const noexcept;
    void capture_and_commit_rollout_batched(const V72TvRolloutInput& in, cudaStream_t stream);
    [[nodiscard]] V72ForwardInput make_tv_forward_input(
        int batch_size,
        bool pure_vhead,
        const V72PayoffVec& payoff_vec,
        bool multi_lambda = false,
        V72UtilityMode utility_mode = V72UtilityMode::TenhouUma
    ) const noexcept;
    void train_minibatch_step(
        V72ModelParams& privq,
        V72ModelWorkspace& ws_privq,
        const V72TvTrainStepConfig& tcfg,
        cudaStream_t stream
    ) const;
};

}  // namespace hydra3::v72::detail
