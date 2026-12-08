#pragma once

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

inline constexpr std::uint32_t kWeightSyncEverySteps = 2048U;
inline constexpr std::uint32_t kMomentSyncEverySteps = 4096U;

struct DdpShared;

// Hybrid spin-then-futex reusable phase barrier with deadlock-free arrive_and_drop().
class SpinBarrier {
public:
    explicit SpinBarrier(std::uint32_t expected) noexcept
        : count_state_(
              (static_cast<std::uint64_t>(expected) << 32U) | static_cast<std::uint64_t>(expected)
          ) {}

    ~SpinBarrier() = default;
    SpinBarrier(const SpinBarrier&) = delete;
    SpinBarrier& operator=(const SpinBarrier&) = delete;
    SpinBarrier(SpinBarrier&&) = delete;
    SpinBarrier& operator=(SpinBarrier&&) = delete;

    void arrive_and_wait() noexcept;
    void arrive_and_drop() noexcept;

private:
    alignas(64) std::atomic<std::uint64_t> count_state_{0ULL};
    alignas(64) std::atomic<std::uint32_t> phase_{0U};
};

struct SpinBarrierDropGuard {
    SpinBarrier* bar = nullptr;
    bool armed = true;

    explicit SpinBarrierDropGuard(SpinBarrier& b) noexcept : bar(&b) {}

    ~SpinBarrierDropGuard() noexcept {
        if (armed && bar != nullptr) {
            bar->arrive_and_drop();
        }
    }

    void disarm() noexcept {
        armed = false;
    }

    SpinBarrierDropGuard(const SpinBarrierDropGuard&) = delete;
    SpinBarrierDropGuard& operator=(const SpinBarrierDropGuard&) = delete;
    SpinBarrierDropGuard(SpinBarrierDropGuard&&) = delete;
    SpinBarrierDropGuard& operator=(SpinBarrierDropGuard&&) = delete;
};

struct MicroSlice {
    std::size_t pos = 0U;
    int batch = 0, total_cands = 0;
    std::size_t crit_idx_off = 0U;
    int crit_active_count = 0, crit_batch_cap = 0;
};

struct DdpStepPlan {
    std::vector<std::vector<MicroSlice>> per_rank;
    int total_mbs = 0;
    std::size_t step_decs = 0U;
};

struct RankPipeState {
    bool has_prev = false, prev_closes_chunk = false;
    std::size_t prev_slot = 0U, next_slot = 0U;
    double prev_lr = 0.0;
    std::uint32_t prev_step_before = 0U;
};

struct RankState {
    int rank = 0, dev_id = 0;
    bool owns_params = false, async_h2d_ring = false, sharded_h2d = false;
    bool crit_compact_enabled = false;

    V71PolicyParams* params = nullptr;
    V71OptimState* optim = nullptr;
    std::unique_ptr<V71PolicyParams> owned_params;
    std::unique_ptr<V71OptimState> owned_optim;

    CudaStreamGuard train_st, h2d_st, nccl_st;
    cudaStream_t train_s = nullptr, h2d_s = nullptr, nccl_s = nullptr;

    std::unique_ptr<V71TrainWorkspace> tws;
    std::unique_ptr<V71PolicyTrainer> trainer;
    std::unique_ptr<V71PolicyRunner> eval_runner;
    std::unique_ptr<V71BcGraphRunnerG4> graph_g4;
    std::unique_ptr<V71BcGraphRunnerH100> graph_h100;
    MbGpuBufs mb;
    std::array<GpuChunkSlot, 2U> g_chunks{};
    std::array<std::unique_ptr<V71PinnedChunk>, 2U> h_rank_chunks{};
    std::array<H3BcChunkMeta, 2U> rank_cm{};
    std::array<std::unique_ptr<CudaEventGuard>, 2U> ev_h2d_done{}, ev_chunk_done{};
    std::array<std::array<std::unique_ptr<CudaEventGuard>, kMaxDdpSplitStages>, 2U> ev_stage{};
    std::array<std::unique_ptr<CudaEventGuard>, 2U> ev_ar_done{}, ev_step_done{};

    std::array<std::unique_ptr<cli::PinnedBuffer<float>>, 2U> h_lring{}, h_gn_sq{};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint32_t>>, 2U> h_nf{}, h_ov{};

    GpuArena crit_idx_arena;
    std::uint16_t* d_crit_idx = nullptr;
    std::array<std::uint16_t*, 2U> d_chunk_crit_idx{nullptr, nullptr};
    std::array<std::size_t, 2U> crit_idx_used{0U, 0U};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint16_t>>, 2U> h_crit_idx{};
    RankPipeState pipe{};

    void init(
        const DdpShared& sh,
        int rank_in,
        const V71ModelConfig& cfg,
        V71PolicyParams* r0_params,
        V71OptimState* r0_optim
    );

    void teardown() noexcept;
};

struct DdpPrefetchOutcome {
    H3BcChunkMeta cm{};
    int rc = 0;
    bool uploaded = false, cuda_err = false;
    std::string err;
};

struct DdpChunkPrep {
    H3BcChunkMeta cm{};
    std::vector<DdpStepPlan> steps;
    bool ready = false;
};

struct DdpChunkWork {
    bool stop = false, drain_only = false, drain_at_end = false, need_upload_cur = false;
    std::size_t cur_slot = 0U, n_dec = 0U;
    H3BcChunkMeta cm{};
    std::vector<DdpStepPlan> steps;
    cli::Clock::time_point ct0;
};

struct PendingChunkClose {
    bool active = false;
    std::size_t ov_slot = 0U;
    H3BcChunkMeta cm{};
    ChunkMetrics metrics{};
    std::size_t trained_decs = 0U;
    cli::Clock::time_point ct0;
};

struct DdpStepDecision {
    bool any_nf = false, stop_chunk = false;
    int clean_root = -1;
};

struct DdpStepExecCtx {
    const DdpStepPlan* sp = nullptr;
    std::size_t cur = 0U;
    std::uint32_t step_before = 0U;
    double lr_now = 0.0;
    bool is_last_step = false, use_hl = false;
};

enum class PrevStepOutcome : std::uint8_t {
    ContinueNormal = 0,
    ContinueNextIter = 1,
    BreakChunk = 2,
    Failed = 3,
};

struct DdpShared {
    const V71BcOptions* opt = nullptr;
    const H3BcManifest* manifest = nullptr;
    V71PolicyRunner* r0_runner = nullptr;
    BcRunState* rs = nullptr;
    const DeviceProfile* dev_prof = nullptr;
    std::vector<int> devs;
    int cand_cap = 4096;
    std::size_t chunk_decs = 0U, rank_chunk_decs = 0U, act_cap = 0U;
    bool has_val = false, async_h2d_ring = false, sharded_h2d = false;

    V71DdpStagePlan stage_plan{};
    V71DdpCollective coll;
    std::deque<RankState> ranks;
    std::vector<cudaStream_t> train_streams, nccl_streams;
    std::vector<float*> grad_ptrs;
    std::vector<void*> f32_ptrs, m_ptrs, v_ptrs;

    std::array<std::unique_ptr<V71PinnedChunk>, 2U> h_chunks{};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint32_t>>, 2U> h_perm{};
    std::array<DdpChunkPrep, 2U> prep{};
    std::array<bool, 2U> h2d_pending{false, false}, gpu_pending{false, false};

    DdpChunkWork work{};
    DdpStepDecision step_dec{};
    ChunkMetrics chunk_metrics{};
    std::size_t chunk_trained_decs = 0U, r0_closed_ov_slot = 0U;
    DdpStepPlan r0_prev_sp{};
    PendingChunkClose r0_pending_chunk{};

    std::unique_ptr<SpinBarrier> spin_bar;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;

    void record_exception(std::exception_ptr ep) noexcept;

    [[nodiscard]] bool has_failed() const noexcept {
        return failed.load(std::memory_order_acquire);
    }
};

// State, collectives, and sharded chunk-packing helpers (v71_bc_ddp_state.cpp).
void print_ddp_init_json(const V71DdpCollective& coll);
void init_ddp_shared_streams_and_bcast(DdpShared& sh, std::uint32_t rank0_step);
void broadcast_model_state(DdpShared& sh, int root, bool include_moments);
void enqueue_overlapped_allreduce_all_ranks(DdpShared& sh, std::size_t slot, bool use_split);
void reset_rank_after_nonfinite(RankState& me, std::uint32_t rollback_step);

void fill_rank_crit_idx_unsharded(DdpShared& sh, std::size_t r_idx, std::size_t slot) noexcept;
void pack_rank_chunk_slice(
    DdpShared& sh,
    std::size_t r_idx,
    std::size_t slot,
    const H3BcChunkMeta& cm
);

// Chunk/slot prep, cuBLAS plan prewarm, and rank-0 eval/checkpoint helpers (v71_bc_ddp_prep.cpp).
[[nodiscard]] bool prepare_chunk_slot(
    DdpShared& sh,
    std::size_t slot,
    std::size_t chunk_idx,
    const H3BcChunkMeta& cm,
    bool wait_gpu_done,
    bool do_h2d
);

void wait_prefetch_slot_ready_r0(DdpShared& sh, std::size_t nxt);

void run_prefetch_all_ranks(
    H3BcV71Stream* st,
    DdpShared& sh,
    std::size_t nxt,
    std::size_t nxt_chunk_idx,
    bool wait_gpu_done,
    DdpPrefetchOutcome& out
) noexcept;

void prewarm_and_broadcast_cublas_plans(DdpShared& sh, std::size_t slot, const H3BcChunkMeta& cm);
void save_ckpt_r0(const DdpShared& sh, const std::filesystem::path& path, bool with_opt);
void save_step_snapshot_r0(const DdpShared& sh, std::uint32_t step);
void run_and_record_eval_r0(DdpShared& sh);
void finalize_chunk_r0(DdpShared& sh, PendingChunkClose& chunk, std::uint32_t opt_step);

// Step retirement and pipelined nonfinite recovery (v71_bc_ddp_recovery.cpp).
void rank_drain_pending_step(DdpShared& sh, std::size_t r_idx);

[[nodiscard]] PrevStepOutcome retire_prev_step_in_chunk(
    DdpShared& sh,
    RankState& me,
    std::size_t r_idx,
    const DdpStepExecCtx& sc
);

[[nodiscard]] PrevStepOutcome finalize_or_pipeline_cur_step(
    DdpShared& sh,
    RankState& me,
    std::size_t r_idx,
    const DdpStepExecCtx& sc
);

}  // namespace hydra3::v71::bc_detail

#endif
