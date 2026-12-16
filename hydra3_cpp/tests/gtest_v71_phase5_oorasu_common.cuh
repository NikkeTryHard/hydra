#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

#include "hydra3/arena.hpp"

namespace hydra3::v71::test_p5_oorasu_detail {
template <typename T>
struct DBuf {
    hydra3::GpuArena a;
    T* p = nullptr;

    explicit DBuf(std::size_t cnt) : a(cnt * sizeof(T)), p(a.at<T>(0U)) {
        a.zero_async(nullptr);
    }

    explicit DBuf(const std::vector<T>& h) : a(h.size() * sizeof(T)), p(a.at<T>(0U)) {
        hydra3::cuda_check(cudaMemcpy(p, h.data(), a.bytes(), cudaMemcpyHostToDevice), "h2d");
    }

    operator T*() const noexcept {
        return p;
    }

    std::vector<T> host() const {
        hydra3::cuda_check(cudaDeviceSynchronize(), "sync");
        std::vector<T> o(a.bytes() / sizeof(T));
        hydra3::cuda_check(cudaMemcpy(o.data(), p, a.bytes(), cudaMemcpyDeviceToHost), "d2h");
        return o;
    }
};
}  // namespace hydra3::v71::test_p5_oorasu_detail
