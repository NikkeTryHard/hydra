#pragma once

#include <cuda_runtime.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <mutex>
#include <numeric>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/g4_profile.hpp"
#include "hydra3/seed.hpp"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/g4_opt.cuh"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"
#include "v71_bc_buffers.hpp"

#ifdef HYDRA3_HAS_BC_RUST

namespace hydra3::v71::bc_detail {

inline void spin_barrier_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Hybrid spin-then-futex reusable phase barrier with deadlock-free arrive_and_drop().
// Spins ~64000 pause iterations to avoid futex wakeup jitter during multi-stage Rank-0
// NCCL enqueue loops before falling back to C++20 std::atomic<uint32_t>::wait.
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

    void arrive_and_wait() noexcept {
        const std::uint32_t my_phase = phase_.load(std::memory_order_relaxed);
        bool last = false;
        std::uint64_t cur = count_state_.load(std::memory_order_acquire);
        for (;;) {
            const auto exp = static_cast<std::uint32_t>(cur >> 32U);
            const auto rem = static_cast<std::uint32_t>(cur & 0xFFFFFFFFULL);
            const std::uint32_t next_rem = (rem > 1U) ? (rem - 1U) : exp;
            const std::uint64_t next =
                (static_cast<std::uint64_t>(exp) << 32U) | static_cast<std::uint64_t>(next_rem);
            if (count_state_.compare_exchange_weak(
                    cur,
                    next,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire
                )) {
                last = (rem <= 1U);
                break;
            }
        }
        if (last) {
            phase_.store(my_phase + 1U, std::memory_order_release);
            phase_.notify_all();
            return;
        }
        constexpr int kSpinIters = 64000;
        for (int i = 0; i < kSpinIters; ++i) {
            if (phase_.load(std::memory_order_acquire) != my_phase) {
                return;
            }
            spin_barrier_relax();
        }
        while (phase_.load(std::memory_order_acquire) == my_phase) {
            phase_.wait(my_phase, std::memory_order_acquire);
        }
    }

    void arrive_and_drop() noexcept {
        const std::uint32_t my_phase = phase_.load(std::memory_order_relaxed);
        bool last = false;
        std::uint64_t cur = count_state_.load(std::memory_order_acquire);
        for (;;) {
            const auto exp = static_cast<std::uint32_t>(cur >> 32U);
            const auto rem = static_cast<std::uint32_t>(cur & 0xFFFFFFFFULL);
            const std::uint32_t next_exp = (exp > 0U) ? (exp - 1U) : 0U;
            const std::uint32_t next_rem = (rem > 1U) ? (rem - 1U) : next_exp;
            const std::uint64_t next = (static_cast<std::uint64_t>(next_exp) << 32U) |
                static_cast<std::uint64_t>(next_rem);
            if (count_state_.compare_exchange_weak(
                    cur,
                    next,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire
                )) {
                last = (rem == 1U);
                break;
            }
        }
        if (last) {
            phase_.store(my_phase + 1U, std::memory_order_release);
            phase_.notify_all();
        }
    }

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

inline constexpr int kMaxCritBucketH100 = 256;

[[nodiscard]] inline int select_crit_bucket_h100(
    int n_active,
    int batch,
    int compact_cap
) noexcept {
    if (batch <= 0 || batch > 65535 || compact_cap <= 0) {
        return 0;
    }
    const int need = std::max(1, n_active);
    constexpr std::array<int, 3U> kBuckets{64, 128, 256};
    for (const int b : kBuckets) {
        if (b >= need && b < batch && b <= compact_cap) {
            return b;
        }
    }
    return 0;
}

struct MicroSlice {
    std::size_t pos = 0U;
    int batch = 0;
    int total_cands = 0;
    std::size_t crit_idx_off = 0U;
    int crit_active_count = 0;
    int crit_batch_cap = 0;
};

struct DdpStepPlan {
    std::vector<std::vector<MicroSlice>> per_rank;
    int total_mbs = 0;
    std::size_t step_decs = 0U;
};

struct RankPipeState {
    bool has_prev = false;
    bool prev_closes_chunk = false;
    std::size_t prev_slot = 0U;
    std::size_t next_slot = 0U;
    double prev_lr = 0.0;
    std::uint32_t prev_step_before = 0U;
};

struct RankState {
    int rank = 0;
    int dev_id = 0;
    bool owns_params = false;
    bool async_h2d_ring = false;
    bool sharded_h2d = false;

    V71PolicyParams* params = nullptr;
    V71OptimState* optim = nullptr;
    std::unique_ptr<V71PolicyParams> owned_params;
    std::unique_ptr<V71OptimState> owned_optim;

    CudaStreamGuard train_st;
    CudaStreamGuard h2d_st;
    CudaStreamGuard nccl_st;
    cudaStream_t train_s = nullptr;
    cudaStream_t h2d_s = nullptr;
    cudaStream_t nccl_s = nullptr;

    std::unique_ptr<V71TrainWorkspace> tws;
    std::unique_ptr<V71PolicyTrainer> trainer;
    std::unique_ptr<V71BcGraphRunnerG4> graph_g4;
    std::unique_ptr<V71BcGraphRunnerH100> graph_h100;
    MbGpuBufs mb;
    std::array<GpuChunkSlot, 2U> g_chunks{};
    std::array<std::unique_ptr<V71PinnedChunk>, 2U> h_rank_chunks{};
    std::array<H3BcChunkMeta, 2U> rank_cm{};
    std::array<std::unique_ptr<CudaEventGuard>, 2U> ev_h2d_done{};
    std::array<std::unique_ptr<CudaEventGuard>, 2U> ev_chunk_done{};
    std::array<std::array<std::unique_ptr<CudaEventGuard>, kMaxDdpSplitStages>, 2U> ev_stage{};
    std::array<std::unique_ptr<CudaEventGuard>, 2U> ev_ar_done{};
    std::array<std::unique_ptr<CudaEventGuard>, 2U> ev_step_done{};

    std::array<std::unique_ptr<cli::PinnedBuffer<float>>, 2U> h_lring{};
    std::array<std::unique_ptr<cli::PinnedBuffer<float>>, 2U> h_gn_sq{};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint32_t>>, 2U> h_nf{};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint32_t>>, 2U> h_ov{};

    bool crit_compact_enabled = false;
    GpuArena crit_idx_arena;
    std::uint16_t* d_crit_idx = nullptr;
    std::array<std::uint16_t*, 2U> d_chunk_crit_idx{nullptr, nullptr};
    std::array<std::size_t, 2U> crit_idx_used{0U, 0U};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint16_t>>, 2U> h_crit_idx{};
    RankPipeState pipe{};

    void init(
        int rank_in,
        int dev_in,
        const V71ModelConfig& cfg,
        const V71BcOptions& opt,
        const DeviceProfile& prof,
        bool async_ring,
        bool sharded,
        int cand_cap,
        std::size_t rank_chunk_decs,
        std::size_t act_cap,
        V71PolicyParams* r0_params,
        V71OptimState* r0_optim
    ) {
        rank = rank_in;
        dev_id = dev_in;
        async_h2d_ring = async_ring;
        sharded_h2d = sharded;
        cuda_check(cudaSetDevice(dev_id), "v71 bc ddp set device");

        int lp = 0;
        int gp = 0;
        cuda_check(cudaDeviceGetStreamPriorityRange(&lp, &gp), "v71 bc ddp pri");
        train_st.create(main_train_stream_priority(lp, gp));
        train_s = train_st.s;
        nccl_st.create(gp);
        nccl_s = nccl_st.s;
        if (async_h2d_ring) {
            h2d_st.create(lp);
            h2d_s = h2d_st.s;
        } else {
            h2d_s = train_s;
        }

        if (rank == 0) {
            params = r0_params;
            optim = r0_optim;
            owns_params = false;
        } else {
            owned_params = std::make_unique<V71PolicyParams>(cfg, opt.precision);
            owned_optim = std::make_unique<V71OptimState>(*owned_params);
            params = owned_params.get();
            optim = owned_optim.get();
            owns_params = true;
        }

        tws = std::make_unique<V71TrainWorkspace>(cfg, opt.minibatch, cand_cap, opt.precision);
        trainer = std::make_unique<V71PolicyTrainer>(prof.cublas_ws_bytes, true);
        if (prof.is_h100 && opt.precision == PrecisionMode::Bf16Sr) {
            graph_h100 = std::make_unique<V71BcGraphRunnerH100>();
        } else if (prof.is_g4 && opt.precision == PrecisionMode::Bf16Sr) {
            graph_g4 = std::make_unique<V71BcGraphRunnerG4>();
        }

        crit_compact_enabled = prof.is_h100 && (graph_h100 != nullptr) &&
            opt.critic_subsample_kyoku && !cfg.is_priv_critic && (tws->crit_compact_cap > 0) &&
            (rank_chunk_decs > 0U);
        if (crit_compact_enabled) {
            const auto cap_u = static_cast<std::size_t>(tws->crit_compact_cap);
            ArenaPlanner cp;
            const std::size_t o_cur = cp.reserve<std::uint16_t>(cap_u, 64U);
            const std::size_t o_c0 = cp.reserve<std::uint16_t>(rank_chunk_decs, 64U);
            const std::size_t o_c1 =
                async_h2d_ring ? cp.reserve<std::uint16_t>(rank_chunk_decs, 64U) : 0U;
            crit_idx_arena.allocate(cp.total_bytes(256U));
            crit_idx_arena.zero_async(train_s);
            d_crit_idx = crit_idx_arena.at<std::uint16_t>(o_cur);
            d_chunk_crit_idx[0] = crit_idx_arena.at<std::uint16_t>(o_c0);
            d_chunk_crit_idx[1] =
                async_h2d_ring ? crit_idx_arena.at<std::uint16_t>(o_c1) : d_chunk_crit_idx[0];
            crit_idx_used = {0U, 0U};
            h_crit_idx[0] = std::make_unique<cli::PinnedBuffer<std::uint16_t>>(rank_chunk_decs);
            h_crit_idx[1] = std::make_unique<cli::PinnedBuffer<std::uint16_t>>(rank_chunk_decs);
        }

        mb.init(cfg, rank_chunk_decs, opt.minibatch, cand_cap, train_s);
        if (sharded_h2d && rank_chunk_decs > 0U) {
            std::vector<std::uint32_t> id_perm(rank_chunk_decs);
            std::ranges::iota(id_perm, 0U);
            cp_async(
                mb.perm,
                id_perm.data(),
                rank_chunk_decs * sizeof(std::uint32_t),
                cudaMemcpyHostToDevice,
                train_s
            );
            cuda_check(cudaStreamSynchronize(train_s), "v71 bc ddp init id perm sync");
            h_rank_chunks[0] = std::make_unique<V71PinnedChunk>(rank_chunk_decs, act_cap);
            h_rank_chunks[1] = std::make_unique<V71PinnedChunk>(rank_chunk_decs, act_cap);
        }

        g_chunks[0].init(rank_chunk_decs, act_cap, mb.has_belief);
        if (async_h2d_ring) {
            g_chunks[1].init(rank_chunk_decs, act_cap, mb.has_belief);
        }
        const auto lring_elems = static_cast<std::size_t>(opt.grad_accum) * 10U;
        for (std::size_t slot = 0U; slot < 2U; ++slot) {
            ev_h2d_done[slot] = std::make_unique<CudaEventGuard>();
            ev_chunk_done[slot] = std::make_unique<CudaEventGuard>();
            ev_ar_done[slot] = std::make_unique<CudaEventGuard>();
            ev_step_done[slot] = std::make_unique<CudaEventGuard>();
            for (std::size_t k = 0U; k < kMaxDdpSplitStages; ++k) {
                ev_stage[slot][k] = std::make_unique<CudaEventGuard>();
            }
            h_lring[slot] = std::make_unique<cli::PinnedBuffer<float>>(lring_elems);
            h_gn_sq[slot] = std::make_unique<cli::PinnedBuffer<float>>(1U);
            h_nf[slot] = std::make_unique<cli::PinnedBuffer<std::uint32_t>>(1U);
            h_ov[slot] = std::make_unique<cli::PinnedBuffer<std::uint32_t>>(1U);
        }
        pipe = RankPipeState{};
        cuda_check(cudaStreamSynchronize(train_s), "v71 bc ddp rank init sync");
    }

    void teardown() noexcept {
        (void)cudaSetDevice(dev_id);
        if (train_s != nullptr) {
            (void)cudaStreamSynchronize(train_s);
        }
        if (nccl_s != nullptr) {
            (void)cudaStreamSynchronize(nccl_s);
        }
        if (h2d_s != nullptr && h2d_s != train_s) {
            (void)cudaStreamSynchronize(h2d_s);
        }
        graph_h100.reset();
        graph_g4.reset();
        trainer.reset();
        tws.reset();
        for (std::size_t slot = 0U; slot < 2U; ++slot) {
            ev_h2d_done[slot].reset();
            ev_chunk_done[slot].reset();
            ev_ar_done[slot].reset();
            ev_step_done[slot].reset();
            for (std::size_t k = 0U; k < kMaxDdpSplitStages; ++k) {
                ev_stage[slot][k].reset();
            }
            h_lring[slot].reset();
            h_gn_sq[slot].reset();
            h_nf[slot].reset();
            h_ov[slot].reset();
            h_rank_chunks[slot].reset();
            h_crit_idx[slot].reset();
        }
        crit_idx_arena = GpuArena{};
        d_crit_idx = nullptr;
        d_chunk_crit_idx = {nullptr, nullptr};
        crit_idx_used = {0U, 0U};
        crit_compact_enabled = false;
        pipe = RankPipeState{};
        g_chunks[0] = GpuChunkSlot{};
        g_chunks[1] = GpuChunkSlot{};
        mb = MbGpuBufs{};
        owned_optim.reset();
        owned_params.reset();
        params = nullptr;
        optim = nullptr;
        train_s = nullptr;
        h2d_s = nullptr;
        nccl_s = nullptr;
    }
};

struct DdpPrefetchOutcome {
    H3BcChunkMeta cm{};
    int rc = 0;
    bool uploaded = false;
    bool cuda_err = false;
    std::string err;
};

struct DdpChunkPrep {
    H3BcChunkMeta cm{};
    std::vector<DdpStepPlan> steps;
    bool ready = false;
};

struct DdpChunkWork {
    bool stop = false;
    bool drain_only = false;
    bool drain_at_end = false;
    bool need_upload_cur = false;
    std::size_t cur_slot = 0U;
    std::size_t n_dec = 0U;
    H3BcChunkMeta cm{};
    std::vector<DdpStepPlan> steps;
    cli::Clock::time_point ct0{};
};

struct PendingChunkClose {
    bool active = false;
    std::size_t ov_slot = 0U;
    H3BcChunkMeta cm{};
    ChunkMetrics metrics{};
    std::size_t trained_decs = 0U;
    cli::Clock::time_point ct0{};
};

struct DdpStepDecision {
    bool any_nf = false;
    bool stop_chunk = false;
    int clean_root = -1;
};

struct DdpShared {
    const V71BcOptions* opt = nullptr;
    const H3BcManifest* manifest = nullptr;
    V71PolicyRunner* r0_runner = nullptr;
    BcRunState* rs = nullptr;
    const DeviceProfile* dev_prof = nullptr;
    std::vector<int> devs;
    int cand_cap = 4096;
    std::size_t chunk_decs = 0U;
    std::size_t rank_chunk_decs = 0U;
    std::size_t act_cap = 0U;
    bool has_val = false;
    bool async_h2d_ring = false;
    bool sharded_h2d = false;

    V71DdpStagePlan stage_plan{};
    V71DdpCollective coll;
    std::deque<RankState> ranks;
    std::vector<cudaStream_t> train_streams;
    std::vector<cudaStream_t> nccl_streams;
    std::vector<float*> grad_ptrs;
    std::vector<void*> f32_ptrs;
    std::vector<void*> m_ptrs;
    std::vector<void*> v_ptrs;

    std::array<std::unique_ptr<V71PinnedChunk>, 2U> h_chunks{};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint32_t>>, 2U> h_perm{};
    std::array<DdpChunkPrep, 2U> prep{};
    std::array<bool, 2U> h2d_pending{false, false};
    std::array<bool, 2U> gpu_pending{false, false};

    DdpChunkWork work{};
    DdpStepDecision step_dec{};
    ChunkMetrics chunk_metrics{};
    std::size_t chunk_trained_decs = 0U;
    DdpStepPlan r0_prev_sp{};
    PendingChunkClose r0_pending_chunk{};
    std::size_t r0_closed_ov_slot = 0U;

    std::unique_ptr<SpinBarrier> spin_bar;
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;

    void record_exception(std::exception_ptr ep) noexcept {
        const std::scoped_lock lock(err_mu);
        if (first_err == nullptr) {
            first_err = ep;
        }
        failed.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool has_failed() const noexcept {
        return failed.load(std::memory_order_acquire);
    }
};

inline void build_chunk_step_plan(
    const DdpShared& sh,
    const H3BcV71ChunkDst& host,
    const std::uint32_t* perm,
    std::size_t n_dec,
    std::vector<DdpStepPlan>& out_steps
) {
    out_steps.clear();
    const std::size_t world = sh.ranks.size();
    const auto mb_u = static_cast<std::size_t>(sh.opt->minibatch);
    const auto ga_u = static_cast<std::size_t>(sh.opt->grad_accum);
    const std::size_t step_stride = world * mb_u * ga_u;
    const auto cap_u = static_cast<std::size_t>(sh.cand_cap);

    auto sum_cands = [&](std::size_t pos, std::size_t cnt) noexcept -> int {
        std::size_t s = 0U;
        for (std::size_t i = 0U; i < cnt; ++i) {
            s += static_cast<std::size_t>(host.legal_u8[perm[pos + i]]);
        }
        return static_cast<int>(std::min<std::size_t>(s, cap_u));
    };

    for (std::size_t step_pos = 0U; step_pos < n_dec; step_pos += step_stride) {
        const std::size_t rem = std::min(step_stride, n_dec - step_pos);
        DdpStepPlan sp{};
        sp.per_rank.resize(world);
        sp.step_decs = rem;

        if (rem == step_stride) {
            for (std::size_t r = 0U; r < world; ++r) {
                sp.per_rank[r].reserve(ga_u);
                const std::size_t r_base = step_pos + r * ga_u * mb_u;
                for (std::size_t a = 0U; a < ga_u; ++a) {
                    const std::size_t p = r_base + a * mb_u;
                    sp.per_rank[r].push_back({p, sh.opt->minibatch, sum_cands(p, mb_u), 0U, 0, 0});
                }
            }
            sp.total_mbs = static_cast<int>(world * ga_u);
        } else {
            const std::size_t base = rem / world;
            const std::size_t extra = rem % world;
            std::size_t cursor = step_pos;
            for (std::size_t r = 0U; r < world; ++r) {
                std::size_t left = base + ((r < extra) ? 1U : 0U);
                while (left > 0U) {
                    const std::size_t b = std::min(mb_u, left);
                    sp.per_rank[r].push_back(
                        {cursor, static_cast<int>(b), sum_cands(cursor, b), 0U, 0, 0}
                    );
                    ++sp.total_mbs;
                    cursor += b;
                    left -= b;
                }
            }
        }
        out_steps.push_back(std::move(sp));
    }
}

inline void store_crit_compact_slice(
    const std::array<std::uint16_t, static_cast<std::size_t>(kMaxCritBucketH100)>& tmp_idx,
    int crit_active,
    int crit_lim,
    std::uint16_t* crit_buf,
    std::size_t crit_buf_cap,
    std::size_t& crit_cursor,
    MicroSlice& sl
) noexcept {
    const int cap =
        (crit_buf != nullptr) ? select_crit_bucket_h100(crit_active, sl.batch, crit_lim) : 0;
    if (cap <= 0 || (crit_cursor + static_cast<std::size_t>(cap)) > crit_buf_cap) {
        sl.crit_idx_off = 0U;
        sl.crit_active_count = 0;
        sl.crit_batch_cap = 0;
        return;
    }
    std::uint16_t* const out_idx = crit_buf + crit_cursor;
    if (crit_active > 0) {
        std::memcpy(
            out_idx,
            tmp_idx.data(),
            static_cast<std::size_t>(crit_active) * sizeof(std::uint16_t)
        );
    }
    for (int j = crit_active; j < cap; ++j) {
        out_idx[static_cast<std::size_t>(j)] = 0xFFFFU;
    }
    sl.crit_idx_off = crit_cursor;
    sl.crit_active_count = crit_active;
    sl.crit_batch_cap = cap;
    crit_cursor += static_cast<std::size_t>(cap);
}

inline void fill_rank_crit_idx_unsharded(
    RankState& r,
    std::size_t r_idx,
    const H3BcV71ChunkDst& src,
    const std::uint32_t* perm,
    std::size_t slot,
    std::vector<DdpStepPlan>& steps
) noexcept {
    if (!r.crit_compact_enabled || r.h_crit_idx[slot] == nullptr) {
        r.crit_idx_used[slot] = 0U;
        return;
    }
    const int crit_lim = r.tws->crit_compact_cap;
    std::uint16_t* const crit_buf = r.h_crit_idx[slot]->data();
    const std::size_t crit_buf_cap = r.h_crit_idx[slot]->size();
    std::size_t crit_cursor = 0U;
    std::array<std::uint16_t, static_cast<std::size_t>(kMaxCritBucketH100)> tmp_idx{};

    for (DdpStepPlan& sp : steps) {
        for (MicroSlice& sl : sp.per_rank[r_idx]) {
            int crit_active = 0;
            for (int i = 0; i < sl.batch; ++i) {
                const auto sd =
                    static_cast<std::size_t>(perm[sl.pos + static_cast<std::size_t>(i)]);
                if (src.soft_target4_f32[sd * 4U] >= 0.0F) {
                    if (crit_active < kMaxCritBucketH100) {
                        tmp_idx[static_cast<std::size_t>(crit_active)] =
                            static_cast<std::uint16_t>(i);
                    }
                    ++crit_active;
                }
            }
            store_crit_compact_slice(
                tmp_idx,
                crit_active,
                crit_lim,
                crit_buf,
                crit_buf_cap,
                crit_cursor,
                sl
            );
        }
    }
    r.crit_idx_used[slot] = crit_cursor;
}

inline void pack_rank_chunk_slice(
    RankState& r,
    std::size_t r_idx,
    const H3BcV71ChunkDst& src,
    const std::uint32_t* perm,
    std::size_t slot,
    const H3BcChunkMeta& cm,
    std::vector<DdpStepPlan>& steps
) {
    H3BcV71ChunkDst& dst = r.h_rank_chunks[slot]->dst;
    const bool has_belief = r.mb.has_belief;
    const bool do_crit = r.crit_compact_enabled && (r.h_crit_idx[slot] != nullptr);
    const int crit_lim = do_crit ? r.tws->crit_compact_cap : 0;
    std::uint16_t* const crit_buf = do_crit ? r.h_crit_idx[slot]->data() : nullptr;
    const std::size_t crit_buf_cap = do_crit ? r.h_crit_idx[slot]->size() : 0U;
    std::size_t crit_cursor = 0U;
    std::array<std::uint16_t, static_cast<std::size_t>(kMaxCritBucketH100)> tmp_idx{};

    const std::size_t max_decs = dst.legal_cap;
    const std::size_t max_acts = dst.actions_cap_i8 / static_cast<std::size_t>(kActionWidth);
    std::size_t dst_d = 0U;
    std::size_t dst_act = 0U;

    for (DdpStepPlan& sp : steps) {
        for (MicroSlice& sl : sp.per_rank[r_idx]) {
            const std::size_t new_pos = dst_d;
            int crit_active = 0;
            for (int i = 0; i < sl.batch; ++i) {
                const auto sd =
                    static_cast<std::size_t>(perm[sl.pos + static_cast<std::size_t>(i)]);
                const auto lc = static_cast<std::size_t>(src.legal_u8[sd]);
                if (dst_d >= max_decs || (dst_act + lc) > max_acts) {
                    throw std::runtime_error("v71 bc ddp sharded H2D slice capacity exceeded");
                }
                if (do_crit && src.soft_target4_f32[sd * 4U] >= 0.0F) {
                    if (crit_active < kMaxCritBucketH100) {
                        tmp_idx[static_cast<std::size_t>(crit_active)] =
                            static_cast<std::uint16_t>(i);
                    }
                    ++crit_active;
                }
                std::memcpy(
                    dst.tokens_bf16 + dst_d * kTokElemsV71,
                    src.tokens_bf16 + sd * kTokElemsV71,
                    kTokElemsV71 * sizeof(std::uint16_t)
                );
                dst.offsets_u32[dst_d] = static_cast<std::uint32_t>(dst_act);
                if (lc > 0U) {
                    const auto src_off = static_cast<std::size_t>(src.offsets_u32[sd]);
                    std::memcpy(
                        dst.actions_i8 + dst_act * static_cast<std::size_t>(kActionWidth),
                        src.actions_i8 + src_off * static_cast<std::size_t>(kActionWidth),
                        lc * static_cast<std::size_t>(kActionWidth)
                    );
                    dst_act += lc;
                }
                dst.legal_u8[dst_d] = src.legal_u8[sd];
                dst.chosen_u8[dst_d] = src.chosen_u8[sd];
                std::memcpy(
                    dst.soft_target4_f32 + dst_d * 4U,
                    src.soft_target4_f32 + sd * 4U,
                    4U * sizeof(float)
                );
                dst.final_rank_u8[dst_d] = src.final_rank_u8[sd];
                dst.actor_weight_f32[dst_d] = src.actor_weight_f32[sd];
                dst.forced_u8[dst_d] = src.forced_u8[sd];
                if (has_belief) {
                    std::memcpy(
                        dst.b1_owner_u8 + dst_d * static_cast<std::size_t>(kTileFaces),
                        src.b1_owner_u8 + sd * static_cast<std::size_t>(kTileFaces),
                        static_cast<std::size_t>(kTileFaces)
                    );
                    std::memcpy(dst.b2a_tenpai_u8 + dst_d * 3U, src.b2a_tenpai_u8 + sd * 3U, 3U);
                    std::memcpy(
                        dst.b2b_waits_u64 + dst_d * 3U,
                        src.b2b_waits_u64 + sd * 3U,
                        3U * sizeof(std::uint64_t)
                    );
                    dst.b3_delta_f32[dst_d] = src.b3_delta_f32[sd];
                    dst.b3_outcome_u8[dst_d] = src.b3_outcome_u8[sd];
                }
                ++dst_d;
            }
            sl.pos = new_pos;
            store_crit_compact_slice(
                tmp_idx,
                crit_active,
                crit_lim,
                crit_buf,
                crit_buf_cap,
                crit_cursor,
                sl
            );
        }
    }

    H3BcChunkMeta rcm = cm;
    rcm.decisions = dst_d;
    rcm.action_rows = dst_act;
    r.rank_cm[slot] = rcm;
    r.crit_idx_used[slot] = crit_cursor;
}

[[nodiscard]] inline bool prepare_chunk_slot(
    DdpShared& sh,
    std::size_t slot,
    std::size_t chunk_idx,
    const H3BcChunkMeta& cm,
    bool wait_gpu_done,
    bool do_h2d
) {
    const std::size_t n_dec = cm.decisions;
    std::uint32_t* const perm = sh.h_perm[slot]->data();
    std::iota(perm, perm + n_dec, 0U);
    const std::uint64_t pseed =
        derive_seed(sh.opt->seed, "bc_v71/perm", static_cast<std::uint64_t>(chunk_idx));
    cli::fast_shuffle_u32(perm, n_dec, pseed);

    const H3BcV71ChunkDst& full_dst = sh.h_chunks[slot]->dst;
    build_chunk_step_plan(sh, full_dst, perm, n_dec, sh.prep[slot].steps);
    sh.prep[slot].cm = cm;
    sh.prep[slot].ready = true;

    if (!do_h2d || n_dec == 0U) {
        if (n_dec > 0U) {
            for (std::size_t r_idx = 0U; r_idx < sh.ranks.size(); ++r_idx) {
                fill_rank_crit_idx_unsharded(
                    sh.ranks[r_idx],
                    r_idx,
                    full_dst,
                    perm,
                    slot,
                    sh.prep[slot].steps
                );
            }
        }
        return false;
    }

    if (sh.sharded_h2d) {
        const std::size_t world = sh.ranks.size();
        std::vector<std::string> errs(world);
        auto pack_and_upload = [&](std::size_t r_idx) noexcept {
            try {
                RankState& r = sh.ranks[r_idx];
                pack_rank_chunk_slice(r, r_idx, full_dst, perm, slot, cm, sh.prep[slot].steps);
                cuda_check(cudaSetDevice(r.dev_id), "v71 bc ddp sharded h2d set dev");
                if (wait_gpu_done) {
                    cuda_check(
                        cudaStreamWaitEvent(r.h2d_s, r.ev_chunk_done[slot]->ev, 0U),
                        "v71 bc ddp wait chunk nxt"
                    );
                }
                r.g_chunks[slot].upload_async(r.h_rank_chunks[slot]->dst, r.rank_cm[slot], r.h2d_s);
                if (r.crit_compact_enabled && r.crit_idx_used[slot] > 0U &&
                    r.d_chunk_crit_idx[slot] != nullptr && r.h_crit_idx[slot] != nullptr) {
                    cp_async(
                        r.d_chunk_crit_idx[slot],
                        r.h_crit_idx[slot]->data(),
                        r.crit_idx_used[slot] * sizeof(std::uint16_t),
                        cudaMemcpyHostToDevice,
                        r.h2d_s
                    );
                }
                cuda_check(
                    cudaEventRecord(r.ev_h2d_done[slot]->ev, r.h2d_s),
                    "v71 bc ddp rec sharded h2d"
                );
            } catch (const std::exception& e) {
                errs[r_idx] = e.what();
            } catch (...) {
                errs[r_idx] = "unknown ddp sharded h2d error";
            }
        };
        {
            std::vector<std::jthread> pool;
            pool.reserve(world - 1U);
            for (std::size_t r = 1U; r < world; ++r) {
                pool.emplace_back(pack_and_upload, r);
            }
            pack_and_upload(0U);
        }
        for (const std::string& err : errs) {
            if (!err.empty()) {
                throw std::runtime_error(err);
            }
        }
        return true;
    }

    for (std::size_t r_idx = 0U; r_idx < sh.ranks.size(); ++r_idx) {
        RankState& r = sh.ranks[r_idx];
        fill_rank_crit_idx_unsharded(r, r_idx, full_dst, perm, slot, sh.prep[slot].steps);
        cuda_check(cudaSetDevice(r.dev_id), "v71 bc ddp h2d set dev");
        if (wait_gpu_done) {
            cuda_check(
                cudaStreamWaitEvent(r.h2d_s, r.ev_chunk_done[slot]->ev, 0U),
                "v71 bc ddp wait chunk nxt"
            );
        }
        r.g_chunks[slot].upload_async(full_dst, cm, r.h2d_s);
        if (r.crit_compact_enabled && r.crit_idx_used[slot] > 0U &&
            r.d_chunk_crit_idx[slot] != nullptr && r.h_crit_idx[slot] != nullptr) {
            cp_async(
                r.d_chunk_crit_idx[slot],
                r.h_crit_idx[slot]->data(),
                r.crit_idx_used[slot] * sizeof(std::uint16_t),
                cudaMemcpyHostToDevice,
                r.h2d_s
            );
        }
        cuda_check(cudaEventRecord(r.ev_h2d_done[slot]->ev, r.h2d_s), "v71 bc ddp rec h2d");
    }
    return true;
}

inline void run_prefetch_all_ranks(
    H3BcV71Stream* st,
    DdpShared& sh,
    std::size_t nxt,
    std::size_t nxt_chunk_idx,
    bool wait_gpu_done,
    DdpPrefetchOutcome& out
) noexcept {
    out.rc = h3_bc_v71_stream_next(st, &sh.h_chunks[nxt]->dst, &out.cm);
    if (out.rc < 0) {
        out.err = h3_bc_last_error();
        return;
    }
    if (out.rc == 0 || out.cm.decisions == 0U) {
        return;
    }
    try {
        out.uploaded =
            prepare_chunk_slot(sh, nxt, nxt_chunk_idx, out.cm, wait_gpu_done, sh.async_h2d_ring);
    } catch (const std::exception& e) {
        out.err = e.what();
        out.cuda_err = true;
    } catch (...) {
        out.err = "unknown ddp async prefetch error";
        out.cuda_err = true;
    }
}

inline void print_ddp_init_json(const V71DdpCollective& coll) {
    std::string dev_json = "[";
    const auto ids = coll.device_ids();
    for (std::size_t i = 0U; i < ids.size(); ++i) {
        if (i > 0U) {
            dev_json.push_back(',');
        }
        dev_json += std::to_string(ids[i]);
    }
    dev_json.push_back(']');
    std::println(
        R"({{"event":"bc_ddp_init","world_size":{},"backend":"{}","nccl_version":{},"devices":{}}})",
        coll.world_size(),
        coll.backend_name(),
        coll.nccl_version(),
        dev_json
    );
    (void)std::fflush(stdout);
}

inline void save_ckpt_r0(const DdpShared& sh, const std::filesystem::path& path, bool with_opt) {
    const RankState& r0 = sh.ranks[0];
    cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp save set dev");
    V71OptimState* opt_arg = with_opt ? r0.optim : nullptr;
    const V71CheckpointMeta meta = make_save_meta(*sh.rs, *r0.params, r0.optim, with_opt);
    save_v71_checkpoint(path, *r0.params, opt_arg, meta, r0.train_s);
}

inline void save_step_snapshot_r0(const DdpShared& sh, std::uint32_t step) {
    const V71BcOptions& opt = *sh.opt;
    if (opt.snapshot_every_steps == 0U || opt.snapshot_dir.empty() || step == 0U ||
        (step % opt.snapshot_every_steps) != 0U) {
        return;
    }
    std::filesystem::create_directories(opt.snapshot_dir);
    save_ckpt_r0(sh, opt.snapshot_dir / std::format("step_{:06d}.safetensors", step), false);
}

inline void run_and_record_eval_r0(DdpShared& sh) {
    const V71BcOptions& opt = *sh.opt;
    const RankState& r0 = sh.ranks[0];
    BcRunState& rs = *sh.rs;
    cuda_check(cudaSetDevice(r0.dev_id), "v71 bc ddp eval set dev");
    const V71BcEvalResult val =
        run_v71_bc_validation_mjai(sh.manifest, *r0.params, *sh.r0_runner, opt, r0.train_s);
    const bool is_best = (!rs.cursor.has_best_val_ce || val.ce_loss < rs.cursor.best_val_ce);
    if (is_best) {
        rs.cursor.best_val_ce = val.ce_loss;
        rs.cursor.has_best_val_ce = true;
    }
    rs.has_eval = true;
    rs.last_eval_chunk = rs.cursor.chunk_idx;
    print_v71_bc_val_json(
        val,
        r0.optim->step(),
        rs.cursor.chunk_idx,
        rs.cursor.decisions_seen,
        is_best
    );
    if (is_best && !opt.best_out_path.empty()) {
        save_ckpt_r0(sh, opt.best_out_path, true);
    }
}

inline void broadcast_model_state(DdpShared& sh, int root, bool include_moments) {
    const std::size_t numel = sh.ranks[0].params->total_numel();
    sh.coll.broadcast_bytes(sh.f32_ptrs, numel * sizeof(float), root, sh.train_streams);
    if (include_moments) {
        sh.coll.broadcast_bytes(sh.m_ptrs, numel * sizeof(float), root, sh.train_streams);
        sh.coll.broadcast_bytes(sh.v_ptrs, numel * sizeof(float), root, sh.train_streams);
    }
    // Derive BF16 shadow weights locally from synced FP32 (~40 us HBM vs 1.27 ms PCIe bcast).
    if (sh.ranks[0].params->bf16_base() != nullptr) {
        for (const RankState& r : sh.ranks) {
            cuda_check(cudaSetDevice(r.dev_id), "ddp bcast sync bf16 set dev");
            r.params->sync_bf16_from_f32(false, 0ULL, 0U, r.train_s);
        }
        cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp bcast sync bf16 restore dev");
    }
}

inline void enqueue_overlapped_allreduce_all_ranks(
    DdpShared& sh,
    std::size_t slot,
    bool use_split
) {
    const std::size_t world = sh.ranks.size();
    if (!use_split) {
        sh.coll
            .allreduce_sum_f32(sh.grad_ptrs, sh.ranks[0].params->total_numel(), sh.train_streams);
        cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev after ar");
        return;
    }

    const V71DdpStagePlan& plan = sh.stage_plan;
    for (int k = 0; k < plan.num_stages; ++k) {
        const auto ku = static_cast<std::size_t>(k);
        for (std::size_t r = 0U; r < world; ++r) {
            cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp split ar wait dev");
            cuda_check(
                cudaStreamWaitEvent(sh.nccl_streams[r], sh.ranks[r].ev_stage[slot][ku]->ev, 0U),
                "ddp split ar wait stage"
            );
        }
        const int n_sp = plan.bucket_spans[ku];
        std::array<V71DdpBucketSpec, 2U> specs{};
        for (int j = 0; j < n_sp; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const V71DdpBucketSpan& bs = plan.buckets[ku][ju];
            specs[ju] = V71DdpBucketSpec{bs.off_elems, bs.numel};
        }
        sh.coll.allreduce_bucket_sum_f32(
            sh.grad_ptrs,
            std::span<const V71DdpBucketSpec>(specs.data(), static_cast<std::size_t>(n_sp)),
            sh.nccl_streams
        );
    }
    for (std::size_t r = 0U; r < world; ++r) {
        cuda_check(cudaSetDevice(sh.ranks[r].dev_id), "ddp split ar rec dev");
        cuda_check(
            cudaEventRecord(sh.ranks[r].ev_ar_done[slot]->ev, sh.nccl_streams[r]),
            "ddp split ar rec done"
        );
    }
    cuda_check(cudaSetDevice(sh.ranks[0].dev_id), "ddp r0 restore dev after split ar");
}

inline void reset_rank_after_nonfinite(RankState& me, std::uint32_t rollback_step) {
    me.optim->set_step(rollback_step);
    me.optim->zero_grad(me.train_s);
    if (me.graph_h100 != nullptr) {
        me.graph_h100->reset_scorer_zeroed();
    } else if (me.graph_g4 != nullptr) {
        me.graph_g4->reset_scorer_zeroed();
    }
}

void run_bc_v71_ddp(
    const V71BcOptions& opt,
    const H3BcManifest* manifest,
    V71PolicyParams& rank0_params,
    V71OptimState& rank0_optim,
    V71PolicyRunner& rank0_runner,
    BcRunState& rs,
    const std::vector<int>& device_ids,
    bool has_val
);

}  // namespace hydra3::v71::bc_detail

#endif
