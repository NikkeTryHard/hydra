#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hydra3 {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t align) noexcept {
    return (value + align - 1U) & ~(align - 1U);
}

// Two-phase bump planner. It computes 64-byte-aligned byte offsets before one
// single device allocation, so hot loops never call cudaMalloc or cudaFree.
class ArenaPlanner {
public:
    template <typename T>
    [[nodiscard]] std::size_t reserve(std::size_t count, std::size_t align = 64U) noexcept {
        const std::size_t aligned = align_up(bytes_, align);
        bytes_ = aligned + count * sizeof(T);
        return aligned;
    }

    [[nodiscard]] std::size_t total_bytes(std::size_t align = 256U) const noexcept {
        return align_up(bytes_, align);
    }

private:
    std::size_t bytes_ = 0U;
};

// Owning single-allocation GPU memory arena.
class GpuArena {
public:
    GpuArena() = default;

    explicit GpuArena(std::size_t bytes) {
        allocate(bytes);
    }

    ~GpuArena() {
        reset();
    }

    GpuArena(const GpuArena&) = delete;
    GpuArena& operator=(const GpuArena&) = delete;

    GpuArena(GpuArena&& other) noexcept : base_(other.base_), bytes_(other.bytes_) {
        other.base_ = nullptr;
        other.bytes_ = 0U;
    }

    GpuArena& operator=(GpuArena&& other) noexcept {
        if (this != &other) {
            reset();
            base_ = other.base_;
            bytes_ = other.bytes_;
            other.base_ = nullptr;
            other.bytes_ = 0U;
        }
        return *this;
    }

    void allocate(std::size_t bytes) {
        reset();
        if (bytes == 0U) {
            return;
        }
        void* raw = nullptr;
        cuda_check(cudaMalloc(&raw, bytes), "GpuArena::allocate cudaMalloc");
        base_ = static_cast<std::byte*>(raw);
        bytes_ = bytes;
    }

    void reset() noexcept {
        if (base_ != nullptr) {
            (void)cudaFree(base_);
            base_ = nullptr;
            bytes_ = 0U;
        }
    }

    void zero_async(cudaStream_t stream) const {
        if (base_ != nullptr && bytes_ > 0U) {
            cuda_check(cudaMemsetAsync(base_, 0, bytes_, stream), "GpuArena::zero_async");
        }
    }

    template <typename T>
    [[nodiscard]] T* at(std::size_t byte_offset) const noexcept {
        return (base_ == nullptr) ? nullptr : reinterpret_cast<T*>(base_ + byte_offset);
    }

    [[nodiscard]] std::byte* raw() const noexcept {
        return base_;
    }

    [[nodiscard]] std::size_t bytes() const noexcept {
        return bytes_;
    }

private:
    std::byte* base_ = nullptr;
    std::size_t bytes_ = 0U;
};

}  // namespace hydra3
