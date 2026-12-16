#pragma once

#include <cuda_runtime.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <atomic>
#include <cstdint>
#include <thread>

#include "hydra3/arena.hpp"

namespace hydra3::v71 {

// Saves the active CUDA device on construction and restores it on scope exit.
// Optional target-device constructor switches to target_dev after saving the previous device.
struct ScopedCudaDevice {
    int prev = 0;
    bool active = false;

    ScopedCudaDevice() noexcept {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            active = true;
        } else {
            (void)cudaGetLastError();
        }
    }

    explicit ScopedCudaDevice(int target_dev, const char* what = "ScopedCudaDevice") {
        if (cudaGetDevice(&prev) == cudaSuccess) {
            active = true;
        } else {
            (void)cudaGetLastError();
        }
        if (!active || prev != target_dev) {
            cuda_check(cudaSetDevice(target_dev), what);
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (active) {
            (void)cudaSetDevice(prev);
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice(ScopedCudaDevice&&) = delete;
    ScopedCudaDevice& operator=(ScopedCudaDevice&&) = delete;
};

// Synchronizes one or two CUDA streams on scope exit unless disarmed.
// Single-stream form always synchronizes (including the default stream nullptr);
// two-stream form skips null streams and avoids synchronizing identical handles twice.
struct StreamSyncGuard {
    cudaStream_t primary = nullptr;
    cudaStream_t secondary = nullptr;
    bool sync_null_primary = false;
    bool armed = true;

    explicit StreamSyncGuard(cudaStream_t s) noexcept : primary(s), sync_null_primary(true) {}

    StreamSyncGuard(cudaStream_t a, cudaStream_t b) noexcept : primary(a), secondary(b) {}

    ~StreamSyncGuard() noexcept {
        if (!armed) {
            return;
        }
        if (primary != nullptr || sync_null_primary) {
            (void)cudaStreamSynchronize(primary);
        }
        if (secondary != nullptr && secondary != primary) {
            (void)cudaStreamSynchronize(secondary);
        }
    }

    void disarm() noexcept {
        armed = false;
    }

    StreamSyncGuard(const StreamSyncGuard&) = delete;
    StreamSyncGuard& operator=(const StreamSyncGuard&) = delete;
    StreamSyncGuard(StreamSyncGuard&&) = delete;
    StreamSyncGuard& operator=(StreamSyncGuard&&) = delete;
};

inline void spin_barrier_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

// Reusable hybrid spin-then-futex phase barrier with deadlock-free arrive_and_drop().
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

}  // namespace hydra3::v71
