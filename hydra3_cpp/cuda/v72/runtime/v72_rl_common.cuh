#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hydra3::v72::detail {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

inline constexpr U32 kRlFullMask = 0xFFFFFFFFU;
inline constexpr int kRlMaxActV71 = 125;

inline void ck(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

struct ScopedCudaStream {
    cudaStream_t handle = nullptr;

    ScopedCudaStream() = default;

    ~ScopedCudaStream() {
        reset();
    }

    ScopedCudaStream(const ScopedCudaStream&) = delete;
    ScopedCudaStream& operator=(const ScopedCudaStream&) = delete;

    ScopedCudaStream(ScopedCudaStream&& o) noexcept : handle(std::exchange(o.handle, nullptr)) {}

    ScopedCudaStream& operator=(ScopedCudaStream&& o) noexcept {
        if (this != &o) {
            reset();
            handle = std::exchange(o.handle, nullptr);
        }
        return *this;
    }

    void create(const char* tag = "cudaStreamCreate") {
        reset();
        ck(cudaStreamCreate(&handle), tag);
    }

    void reset() noexcept {
        if (handle != nullptr) {
            (void)cudaStreamDestroy(handle);
            handle = nullptr;
        }
    }

    [[nodiscard]] cudaStream_t get() const noexcept {
        return handle;
    }

    operator cudaStream_t() const noexcept {
        return handle;
    }
};

struct ScopedStreamSyncGuard {
    cudaStream_t s = nullptr;

    explicit ScopedStreamSyncGuard(cudaStream_t st) noexcept : s(st) {}

    ~ScopedStreamSyncGuard() {
        if (s != nullptr) {
            (void)cudaStreamSynchronize(s);
        }
    }

    ScopedStreamSyncGuard(const ScopedStreamSyncGuard&) = delete;
    ScopedStreamSyncGuard& operator=(const ScopedStreamSyncGuard&) = delete;
};

struct ScopedCudaEvent {
    cudaEvent_t handle = nullptr;

    ScopedCudaEvent() = default;

    ~ScopedCudaEvent() {
        reset();
    }

    ScopedCudaEvent(const ScopedCudaEvent&) = delete;
    ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;

    ScopedCudaEvent(ScopedCudaEvent&& o) noexcept : handle(std::exchange(o.handle, nullptr)) {}

    ScopedCudaEvent& operator=(ScopedCudaEvent&& o) noexcept {
        if (this != &o) {
            reset();
            handle = std::exchange(o.handle, nullptr);
        }
        return *this;
    }

    void create_disable_timing(const char* tag = "cudaEventCreateWithFlags") {
        reset();
        ck(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming), tag);
    }

    void reset() noexcept {
        if (handle != nullptr) {
            (void)cudaEventDestroy(handle);
            handle = nullptr;
        }
    }

    [[nodiscard]] cudaEvent_t get() const noexcept {
        return handle;
    }

    operator cudaEvent_t() const noexcept {
        return handle;
    }
};

// Schedule helpers shared by single-GPU RL, multi-GPU DDP, Distill, and B-Net trainers.
inline float rl_scheduled_lr(
    float base_lr,
    float min_ratio,
    int step,
    int warmup,
    int total
) noexcept {
    if (warmup > 0 && step <= warmup) {
        return base_lr * (static_cast<float>(step) / static_cast<float>(warmup));
    }
    const float mr = std::clamp(min_ratio, 0.0F, 1.0F);
    if (mr >= 0.9999F) {
        return base_lr;
    }
    const int decay = std::max(1, total - warmup);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - warmup)) / static_cast<float>(decay));
    return base_lr * (mr + (1.0F - mr) * 0.5F * (1.0F + std::cos(3.1415926535F * t)));
}

inline float rl_scheduled_ent_scale(float start_s, float end_s, int step, int total) noexcept {
    const float s0 = std::max(0.0F, start_s);
    if (end_s < 0.0F) {
        return s0;
    }
    const float s1 = std::max(0.0F, end_s);
    const int denom = std::max(1, total - 1);
    const float t =
        std::min(1.0F, static_cast<float>(std::max(0, step - 1)) / static_cast<float>(denom));
    return s1 + (s0 - s1) * 0.5F * (1.0F + std::cos(3.1415926535F * t));
}

inline float rolling_p95(std::vector<float>& ring, float sample, std::size_t max_window = 64U) {
    if (ring.size() >= max_window) {
        ring.erase(ring.begin());
    }
    ring.push_back(sample);
    std::vector<float> tmp = ring;
    std::sort(tmp.begin(), tmp.end());
    const std::size_t idx = std::min(
        tmp.size() - 1U,
        static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(tmp.size())) - 1.0)
    );
    return tmp[idx];
}

}  // namespace hydra3::v72::detail
