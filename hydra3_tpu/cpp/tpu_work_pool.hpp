#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace hydra3::tpu_host {

class WorkPool {
public:
    explicit WorkPool(int n_threads)
        : n_(std::max(1, n_threads)),
          slots_(
              n_ > 1 ? std::make_unique<WorkerSlot[]>(static_cast<std::size_t>(n_ - 1)) : nullptr
          ) {
        if (n_ > 1) {
            workers_.reserve(static_cast<std::size_t>(n_ - 1));
            for (int w = 0; w < n_ - 1; ++w) {
                workers_.emplace_back([this, w] {
                    worker_main(w);
                });
            }
        }
    }

    ~WorkPool() {
        if (n_ > 1) {
            stop_.store(true, std::memory_order_release);
            const std::uint64_t gen = job_gen_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
            for (int w = 0; w < n_ - 1; ++w) {
                WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
                slot.wake_gen.store(gen, std::memory_order_seq_cst);
                if (slot.parked.load(std::memory_order_seq_cst)) {
                    slot.wake_gen.notify_one();
                }
            }
            for (auto& w : workers_) {
                if (w.joinable()) {
                    w.join();
                }
            }
        }
    }

    WorkPool(const WorkPool&) = delete;
    WorkPool& operator=(const WorkPool&) = delete;

    template <typename Fn>
    void parallel_for_dynamic(int total, int chunk, const Fn& fn) {
        const BusyGuard busy_guard(busy_);
        if (total <= 0) {
            return;
        }
        const int eff_chunk = std::max(1, chunk);
        const int max_workers = n_ - 1;
        const std::int64_t n_chunks =
            (static_cast<std::int64_t>(total) + static_cast<std::int64_t>(eff_chunk) - 1) /
            static_cast<std::int64_t>(eff_chunk);
        const int want_workers =
            static_cast<int>(std::clamp<std::int64_t>(n_chunks - 1, 0, max_workers));
        if (want_workers == 0) {
            fn(0, total);
            return;
        }

        run_all_mode_ = false;
        job_ctx_ = static_cast<const void*>(&fn);
        job_trampoline_ = [](const void* ctx, int lo, int hi) {
            (*static_cast<const Fn*>(ctx))(lo, hi);
        };
        total_ = total;
        chunk_ = eff_chunk;
        first_exc_ = nullptr;
        next_.store(0, std::memory_order_relaxed);
        active_workers_.store(want_workers, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        const std::uint64_t gen = job_gen_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        for (int w = 0; w < want_workers; ++w) {
            WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
            slot.wake_gen.store(gen, std::memory_order_seq_cst);
            if (slot.parked.load(std::memory_order_seq_cst)) {
                slot.wake_gen.notify_one();
            }
        }

        run_loop();
        wait_workers(want_workers);
    }

    // Launch `total_threads = clamp(requested_threads, 1, n_)` threads where EVERY thread
    // `tid in [0, total_threads)` (tid 0 = caller, tid 1..total_threads-1 = pool workers)
    // is guaranteed to invoke `fn(tid, total_threads)` exactly once. Supports deadlock-free
    // in-pool spin barriers between multi-phase parallel passes within ONE WorkPool dispatch.
    template <typename Fn>
    void parallel_run_all(int requested_threads, const Fn& fn) {
        const BusyGuard busy_guard(busy_);
        const int total_threads = std::clamp(requested_threads, 1, n_);
        const int want_workers = total_threads - 1;
        if (want_workers == 0) {
            fn(0, 1);
            return;
        }

        run_all_mode_ = true;
        run_all_threads_ = total_threads;
        job_ctx_ = static_cast<const void*>(&fn);
        run_all_trampoline_ = [](const void* ctx, int tid, int n_thr) {
            (*static_cast<const Fn*>(ctx))(tid, n_thr);
        };
        first_exc_ = nullptr;
        active_workers_.store(want_workers, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        const std::uint64_t gen = job_gen_.fetch_add(1ULL, std::memory_order_relaxed) + 1ULL;
        for (int w = 0; w < want_workers; ++w) {
            WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
            slot.wake_gen.store(gen, std::memory_order_seq_cst);
            if (slot.parked.load(std::memory_order_seq_cst)) {
                slot.wake_gen.notify_one();
            }
        }

        run_all_once(0);
        wait_workers(want_workers);
    }

    static void spin_pause() noexcept {
        cpu_pause();
    }

    // Rollout-scoped adaptive busy-spin window in microseconds (clamped [0, 5000]).
    // When 0 (default for update/eval/tests/idle), workers keep the short 512-iter pause spin
    // then park via futex. When > 0 during tight rollout loops, workers spin in 64-pause batches
    // checking steady_clock once per batch to bridge inter-tick gaps without kernel futex stalls.
    void set_rollout_spin_us(int us) noexcept {
        rollout_spin_us_.store(std::clamp(us, 0, kMaxRolloutSpinUs), std::memory_order_release);
    }

    [[nodiscard]] int rollout_spin_us() const noexcept {
        return rollout_spin_us_.load(std::memory_order_acquire);
    }

    [[nodiscard]] int num_threads() const noexcept {
        return n_;
    }

private:
    struct BusyGuard {
        std::atomic<bool>& flag;

        explicit BusyGuard(std::atomic<bool>& f) : flag(f) {
            bool expected = false;
            if (!flag.compare_exchange_strong(
                    expected,
                    true,
                    std::memory_order_acq_rel,
                    std::memory_order_acquire
                )) {
                throw std::logic_error("WorkPool: concurrent or nested reentrancy detected");
            }
        }

        ~BusyGuard() {
            flag.store(false, std::memory_order_release);
        }

        BusyGuard(const BusyGuard&) = delete;
        BusyGuard& operator=(const BusyGuard&) = delete;
    };

    struct alignas(64) WorkerSlot {
        std::atomic<std::uint64_t> wake_gen{0ULL};
        std::atomic<bool> parked{false};
    };

    static constexpr int kWorkerSpinPauseIters = 512;
    static constexpr int kWorkerSpinYieldIters = 2;
    static constexpr int kMainSpinPauseIters = 512;
    static constexpr int kAdaptiveSpinBatchIters = 64;
    static constexpr int kMaxRolloutSpinUs = 5000;

    static void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
        __asm__ __volatile__("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    void wait_workers(int want_workers) {
        int done = done_count_.load(std::memory_order_acquire);
        if (done < want_workers) {
            const int spin_us = rollout_spin_us_.load(std::memory_order_acquire);
            if (spin_us <= 0) {
                for (int spin = 0; spin < kMainSpinPauseIters && done < want_workers; ++spin) {
                    cpu_pause();
                    done = done_count_.load(std::memory_order_acquire);
                }
            } else {
                for (int spin = 0; spin < kAdaptiveSpinBatchIters && done < want_workers; ++spin) {
                    cpu_pause();
                    done = done_count_.load(std::memory_order_acquire);
                }
                if (done < want_workers) {
                    const auto t_start = std::chrono::steady_clock::now();
                    while (done < want_workers) {
                        const int cur_spin_us = rollout_spin_us_.load(std::memory_order_relaxed);
                        if (cur_spin_us <= 0) {
                            break;
                        }
                        for (int spin = 0; spin < kAdaptiveSpinBatchIters && done < want_workers;
                             ++spin) {
                            cpu_pause();
                            done = done_count_.load(std::memory_order_acquire);
                        }
                        if (done >= want_workers) {
                            break;
                        }
                        const auto elapsed_us =
                            std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_start
                            )
                                .count();
                        if (elapsed_us >= static_cast<std::int64_t>(cur_spin_us)) {
                            break;
                        }
                    }
                }
            }
            if (done < want_workers) {
                main_parked_.store(true, std::memory_order_seq_cst);
                while ((done = done_count_.load(std::memory_order_seq_cst)) < want_workers) {
                    done_count_.wait(done, std::memory_order_acquire);
                }
                main_parked_.store(false, std::memory_order_relaxed);
            }
        }
        if (first_exc_) {
            std::exception_ptr ex = first_exc_;
            first_exc_ = nullptr;
            std::rethrow_exception(ex);
        }
    }

    void worker_main(int w) {
        WorkerSlot& slot = slots_[static_cast<std::size_t>(w)];
        std::uint64_t seen_gen = 0ULL;
        while (true) {
            std::uint64_t cur = slot.wake_gen.load(std::memory_order_acquire);
            if (cur == seen_gen) {
                const int spin_us = rollout_spin_us_.load(std::memory_order_acquire);
                if (spin_us <= 0) {
                    for (int spin = 0; spin < kWorkerSpinPauseIters && cur == seen_gen; ++spin) {
                        cpu_pause();
                        cur = slot.wake_gen.load(std::memory_order_acquire);
                    }
                    if constexpr (kWorkerSpinYieldIters > 0) {
                        for (int y = 0; y < kWorkerSpinYieldIters && cur == seen_gen; ++y) {
                            std::this_thread::yield();
                            cur = slot.wake_gen.load(std::memory_order_acquire);
                        }
                    }
                } else {
                    for (int spin = 0; spin < kAdaptiveSpinBatchIters && cur == seen_gen; ++spin) {
                        cpu_pause();
                        cur = slot.wake_gen.load(std::memory_order_acquire);
                    }
                    if (cur == seen_gen && !stop_.load(std::memory_order_acquire)) {
                        const auto t_start = std::chrono::steady_clock::now();
                        while (cur == seen_gen) {
                            const int cur_spin_us =
                                rollout_spin_us_.load(std::memory_order_relaxed);
                            if (cur_spin_us <= 0 || stop_.load(std::memory_order_acquire)) {
                                break;
                            }
                            for (int spin = 0; spin < kAdaptiveSpinBatchIters && cur == seen_gen;
                                 ++spin) {
                                cpu_pause();
                                cur = slot.wake_gen.load(std::memory_order_acquire);
                            }
                            if (cur != seen_gen || stop_.load(std::memory_order_acquire)) {
                                break;
                            }
                            const auto elapsed_us =
                                std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t_start
                                )
                                    .count();
                            if (elapsed_us >= static_cast<std::int64_t>(cur_spin_us)) {
                                break;
                            }
                        }
                    }
                }
                if (cur == seen_gen && !stop_.load(std::memory_order_acquire)) {
                    slot.parked.store(true, std::memory_order_seq_cst);
                    while ((cur = slot.wake_gen.load(std::memory_order_seq_cst)) == seen_gen &&
                           !stop_.load(std::memory_order_acquire)) {
                        slot.wake_gen.wait(seen_gen, std::memory_order_acquire);
                    }
                    slot.parked.store(false, std::memory_order_relaxed);
                }
            }
            seen_gen = cur;
            if (stop_.load(std::memory_order_acquire)) {
                break;
            }
            const int target = active_workers_.load(std::memory_order_relaxed);
            if (run_all_mode_) {
                run_all_once(w + 1);
            } else {
                run_loop();
            }
            if (done_count_.fetch_add(1, std::memory_order_seq_cst) + 1 == target) {
                if (main_parked_.load(std::memory_order_seq_cst)) {
                    done_count_.notify_one();
                }
            }
        }
    }

    void run_all_once(int tid) noexcept {
        const int n_thr = run_all_threads_;
        const void* ctx = job_ctx_;
        auto tramp = run_all_trampoline_;
        try {
            tramp(ctx, tid, n_thr);
        } catch (...) {
            const std::lock_guard<std::mutex> lock(exc_mu_);
            if (!first_exc_) {
                first_exc_ = std::current_exception();
            }
        }
    }

    void run_loop() noexcept {
        const int tot = total_;
        const int ch = chunk_;
        const void* ctx = job_ctx_;
        auto tramp = job_trampoline_;
        try {
            while (true) {
                const int lo = next_.fetch_add(ch, std::memory_order_relaxed);
                if (lo >= tot) {
                    break;
                }
                const int hi = std::min(lo + ch, tot);
                tramp(ctx, lo, hi);
            }
        } catch (...) {
            next_.store(tot, std::memory_order_relaxed);
            const std::lock_guard<std::mutex> lock(exc_mu_);
            if (!first_exc_) {
                first_exc_ = std::current_exception();
            }
        }
    }

    int n_ = 1;
    std::unique_ptr<WorkerSlot[]> slots_;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<std::uint64_t> job_gen_{0ULL};
    alignas(64) std::atomic<int> active_workers_{0};
    alignas(64) std::atomic<int> done_count_{0};
    alignas(64) std::atomic<bool> main_parked_{false};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> rollout_spin_us_{0};
    std::atomic<bool> stop_{false};
    std::atomic<bool> busy_{false};
    std::mutex exc_mu_;
    std::exception_ptr first_exc_{};
    bool run_all_mode_ = false;
    int run_all_threads_ = 1;
    int total_ = 0;
    int chunk_ = 8;
    const void* job_ctx_ = nullptr;
    void (*job_trampoline_)(const void*, int, int) = nullptr;
    void (*run_all_trampoline_)(const void*, int, int) = nullptr;
};

}  // namespace hydra3::tpu_host
