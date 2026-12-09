#pragma once

#include <cuda_runtime.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "cli_common.hpp"
#include "hydra3/arena.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "v71_ppo_graph_h100.hpp"
#include "v71_ppo_internal.hpp"

namespace hydra3::v71::ppo_detail {

inline constexpr std::size_t kPpoDdpMetStride = static_cast<std::size_t>(kRlLossMetricCount) + 3U;

inline void ppo_barrier_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Reusable hybrid spin-then-futex phase barrier with deadlock-free arrive_and_drop().
class PpoSpinBarrier {
public:
    explicit PpoSpinBarrier(std::uint32_t expected) noexcept
        : count_state_(
              (static_cast<std::uint64_t>(expected) << 32U) | static_cast<std::uint64_t>(expected)
          ) {}

    ~PpoSpinBarrier() = default;
    PpoSpinBarrier(const PpoSpinBarrier&) = delete;
    PpoSpinBarrier& operator=(const PpoSpinBarrier&) = delete;
    PpoSpinBarrier(PpoSpinBarrier&&) = delete;
    PpoSpinBarrier& operator=(PpoSpinBarrier&&) = delete;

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
            ppo_barrier_relax();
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

struct PpoBarrierDropGuard {
    PpoSpinBarrier* bar = nullptr;
    bool armed = true;

    explicit PpoBarrierDropGuard(PpoSpinBarrier& b) noexcept : bar(&b) {}

    ~PpoBarrierDropGuard() noexcept {
        if (armed && bar != nullptr) {
            bar->arrive_and_drop();
        }
    }

    void disarm() noexcept {
        armed = false;
    }

    PpoBarrierDropGuard(const PpoBarrierDropGuard&) = delete;
    PpoBarrierDropGuard& operator=(const PpoBarrierDropGuard&) = delete;
    PpoBarrierDropGuard(PpoBarrierDropGuard&&) = delete;
    PpoBarrierDropGuard& operator=(PpoBarrierDropGuard&&) = delete;
};

struct PpoDdpGraphKey {
    int stage = -1;  // -1 = unified full microbatch, 0..6 = split stage k
    int bucket_cap = 0;
    int batch = 0;
    int acc = 0;
    int belief_rank = 0;
    int prec = 0;
    bool bel = false;
    bool use_act_v = false;
    bool co = false;
    bool residual_critic = false;
    bool use_cispo = false;
    std::array<std::uint32_t, 14U> fbits{};
    std::array<const void*, 10U> ptrs{};

    [[nodiscard]] bool operator==(const PpoDdpGraphKey&) const noexcept = default;
};

struct PpoPfspCohortObs {
    std::string opp_name;
    int games = 0;
    double mean_rank = 2.5;
};

struct PpoDdpPipeState {
    bool has_prev = false;
    std::size_t prev_slot = 0U;
    std::size_t next_slot = 0U;
    int prev_acc = 0;
    int prev_ep = 0;
    bool prev_bel = false;
    float prev_lr = 0.0F;
    std::uint32_t prev_step_before = 0U;
};

struct PpoDdpRankState {
    int rank = 0;
    int dev_id = 0;
    int sp_g = 0;
    int lg_g = 0;
    int ccap = 0;
    bool is_h100 = false;
    bool scorer_zeroed = false;
    bool bel_enabled = false;
    bool use_act_v = false;

    cudaStream_t train_s = nullptr;
    cudaStream_t nccl_s = nullptr;
    std::array<std::array<cudaEvent_t, kMaxDdpSplitStages>, 2U> ev_stage{};
    std::array<cudaEvent_t, 2U> ev_ar_done{};
    std::array<cudaEvent_t, 2U> ev_step_done{};

    std::unique_ptr<V71PolicyParams> act;
    std::unique_ptr<V71PolicyParams> anc;
    std::unique_ptr<V71PolicyParams> eval_ref;
    std::unique_ptr<V71PolicyParams> ema;
    std::unique_ptr<V71PolicyParams> pbest;
    std::array<std::unique_ptr<V71PolicyParams>, 2U> pr{};
    std::unique_ptr<V71OptimState> ao;
    std::unique_ptr<V71OptimState> po;
    std::unique_ptr<V71PfspPool> pool;
    std::unique_ptr<V71PolicyRunner> runner;
    std::unique_ptr<V71PolicyTrainer> trainer;
    std::unique_ptr<V71TrainWorkspace> tws;
    std::unique_ptr<V71CriticReplayFifo> cfifo;
    std::unique_ptr<V71VrpoQHeadTrainer> vrpo;

    V71SemiMdpArchive arch;
    std::unique_ptr<mahcu::CudaBatch> sp_b;
    std::unique_ptr<V71RolloutCollector> sp_col;
    std::unique_ptr<V71LeagueRolloutCollector> lg_col;

    GpuArena arena;
    kernels::V71MbGatherViews gv{};
    kernels::V71RlLossViews lv{};
    kernels::BeliefV71LossViews bv{};
    float* d_g1 = nullptr;
    float* d_met_stage = nullptr;
    std::uint32_t* perm = nullptr;
    std::uint32_t* d_mb_idx = nullptr;
    std::uint32_t* meta = nullptr;

    V71PpoGrpScratch grp_scratch{};
    std::vector<std::uint8_t> h_u8;
    std::vector<float> h_f;
    std::array<std::unique_ptr<cli::PinnedBuffer<float>>, 2U> h_met_pin{};
    std::array<std::unique_ptr<cli::PinnedBuffer<std::uint32_t>>, 2U> h_u32_pin{};
    std::unique_ptr<cli::PinnedBuffer<std::uint8_t>> h_lc_pin;

    // Per-generation scratch exchanged across barriers.
    std::uint32_t gen_n_dec = 0U;
    std::uint64_t gen_cand_ov = 0U;
    std::uint64_t gen_arch_ov = 0U;
    std::uint64_t gen_max_cands = 0U;
    int gen_last_b = 0;
    bool gen_has_grp = false;
    bool step_local_nf = false;
    float step_local_gnsq = 0.0F;
    int step_acc = 0;
    std::vector<PpoPfspCohortObs> lg_obs;
    V71PpoAdvRankStats adv_stats{};
    V71CriticTrainDiag critic_diag{};
    V71VrpoGenDiag vrpo_diag{};
    std::size_t fifo_samples = 0U;

    // Declared last so CUDA graphs destroy before arena/tws/trainer/params.
    H100MicroGraphCache<PpoDdpGraphKey, 128U> actor_graphs;

    PpoDdpRankState() = default;

    ~PpoDdpRankState() noexcept {
        teardown();
    }

    PpoDdpRankState(const PpoDdpRankState&) = delete;
    PpoDdpRankState& operator=(const PpoDdpRankState&) = delete;
    PpoDdpRankState(PpoDdpRankState&&) = delete;
    PpoDdpRankState& operator=(PpoDdpRankState&&) = delete;

    void teardown() noexcept {
        if (cudaSetDevice(dev_id) != cudaSuccess) {
            (void)cudaGetLastError();
            return;
        }
        if (train_s != nullptr) {
            (void)cudaStreamSynchronize(train_s);
        }
        if (nccl_s != nullptr) {
            (void)cudaStreamSynchronize(nccl_s);
        }
        actor_graphs.clear();
        vrpo.reset();
        cfifo.reset();
        sp_col.reset();
        lg_col.reset();
        sp_b.reset();
        pool.reset();
        tws.reset();
        trainer.reset();
        runner.reset();
        arena = GpuArena{};
        arch = V71SemiMdpArchive{};
        po.reset();
        pr[1].reset();
        pr[0].reset();
        pbest.reset();
        ema.reset();
        eval_ref.reset();
        anc.reset();
        ao.reset();
        act.reset();
        h_lc_pin.reset();
        for (std::size_t slot = 0U; slot < 2U; ++slot) {
            h_met_pin[slot].reset();
            h_u32_pin[slot].reset();
            for (cudaEvent_t& ev : ev_stage[slot]) {
                if (ev != nullptr) {
                    (void)cudaEventDestroy(ev);
                    ev = nullptr;
                }
            }
            if (ev_ar_done[slot] != nullptr) {
                (void)cudaEventDestroy(ev_ar_done[slot]);
                ev_ar_done[slot] = nullptr;
            }
            if (ev_step_done[slot] != nullptr) {
                (void)cudaEventDestroy(ev_step_done[slot]);
                ev_step_done[slot] = nullptr;
            }
        }
        if (nccl_s != nullptr) {
            (void)cudaStreamDestroy(nccl_s);
            nccl_s = nullptr;
        }
        if (train_s != nullptr) {
            (void)cudaStreamDestroy(train_s);
            train_s = nullptr;
        }
    }
};

struct PpoDdpShared {
    const V71PpoOptions* opt = nullptr;
    const mahcu::Tables* tables = nullptr;
    V71DdpCollective* coll = nullptr;
    V71GrpMarkovTable* grp = nullptr;
    V71CrnEmaState* crn_ema = nullptr;
    V71AdaptiveEntropyState* ent = nullptr;
    V71DdpStagePlan stage_plan{};
    V71DdpStagePlan priv_stage_plan{};
    bool all_h100 = false;

    std::vector<int> devs;
    std::vector<std::unique_ptr<PpoDdpRankState>> ranks;
    std::vector<cudaStream_t> train_streams;
    std::vector<cudaStream_t> nccl_streams;
    std::vector<float*> act_grad_ptrs;
    std::vector<float*> priv_grad_ptrs;
    std::vector<float*> vrpo_grad_ptrs;
    std::vector<void*> act_f32_ptrs;
    std::vector<void*> ema_f32_ptrs;
    std::vector<void*> priv_f32_ptrs;
    std::vector<void*> priv_ema_f32_ptrs;
    std::vector<void*> vrpo_param_ptrs;
    std::vector<void*> vrpo_ema_ptrs;

    // Generation-scoped broadcast state written by rank 0 between barriers.
    int local_gen_idx = 0;
    std::uint64_t done_gen = 0U;
    std::uint64_t total_gens = 0U;
    std::uint64_t gen_seed = 0U;
    V71RlPhaseValues ph{};
    bool critic_only = false;
    float base_lr = 0.0F;
    bool gen_has_grp = false;
    bool gen_skip_empty = false;
    std::uint32_t common_n_dec = 0U;
    bool step_any_nf = false;
    bool gen_had_nf_skip = false;
    bool ep0_recorded = false;
    std::size_t critic_global_samples = 0U;
    int critic_forced_pb = 0;
    int critic_forced_steps = 0;
    std::vector<bool> critic_nf_flags;
    bool critic_step_any_nf = false;
    V71PpoGenMetrics* cur_metrics = nullptr;

    std::unique_ptr<PpoSpinBarrier> bar;
    std::mutex err_mu;
    std::exception_ptr first_err;
    std::atomic<bool> failed{false};

    void record_exception(std::exception_ptr ep) noexcept {
        const std::scoped_lock lock(err_mu);
        if (first_err == nullptr) {
            first_err = std::move(ep);
        }
        failed.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool has_failed() const noexcept {
        return failed.load(std::memory_order_acquire);
    }
};

// Worker & collective helpers (ppo_v71_ddp_worker.cpp).
void init_ppo_ddp_rank(
    PpoDdpShared& sh,
    int rank_idx,
    const V71ModelConfig& act_cfg,
    const V71ModelConfig* priv_cfg,
    int sp_g,
    int lg_g
);

void setup_ppo_ddp_pointers_and_broadcast(
    PpoDdpShared& sh,
    std::uint32_t act_step,
    std::uint32_t priv_step
);

void broadcast_ppo_actor_and_ema(PpoDdpShared& sh, int root);

void run_ppo_ddp_generation_parallel(
    PpoDdpShared& sh,
    int local_gen_idx,
    std::uint64_t done_gen,
    std::uint64_t total_gens,
    V71PpoGenMetrics& out
);

}  // namespace hydra3::v71::ppo_detail
