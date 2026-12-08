#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"

namespace hydra3::v71::test_h100 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    Sz n = 0U;

    explicit DevBuf(Sz count) : n(count) {
        hydra3::cuda_check(cudaMalloc(&ptr, n * sizeof(T)), "DevBuf alloc");
    }

    ~DevBuf() {
        if (ptr != nullptr) {
            (void)cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) const {
        hydra3::cuda_check(
            cudaMemcpy(ptr, h.data(), n * sizeof(T), cudaMemcpyHostToDevice),
            "DevBuf upload"
        );
    }

    void zero() const {
        hydra3::cuda_check(cudaMemset(ptr, 0, n * sizeof(T)), "DevBuf zero");
    }

    [[nodiscard]] std::vector<T> download() const {
        std::vector<T> h(n);
        hydra3::cuda_check(
            cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost),
            "DevBuf download"
        );
        return h;
    }
};

[[nodiscard]] inline std::vector<float> rand_f32(Sz n, std::uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) {
        x = dist(rng);
    }
    return v;
}

[[nodiscard]] inline std::vector<Bf16> to_bf16(const std::vector<float>& src) {
    std::vector<Bf16> dst(src.size());
    for (Sz i = 0U; i < src.size(); ++i) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
    return dst;
}

[[nodiscard]] inline std::vector<float> from_bf16(const std::vector<Bf16>& src) {
    std::vector<float> dst(src.size());
    for (Sz i = 0U; i < src.size(); ++i) {
        dst[i] = __bfloat162float(src[i]);
    }
    return dst;
}

[[nodiscard]] inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    EXPECT_EQ(a.size(), b.size());
    float mx = 0.0F;
    for (Sz i = 0U; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

[[nodiscard]] inline std::uint16_t max_bf16_ulp_diff(
    const std::vector<Bf16>& a,
    const std::vector<Bf16>& b
) {
    EXPECT_EQ(a.size(), b.size());
    auto ord = [](Bf16 x) noexcept -> std::int32_t {
        const std::uint16_t u = __bfloat16_as_ushort(x);
        return ((u & 0x8000U) != 0U) ? -static_cast<std::int32_t>(u & 0x7FFFU)
                                     : static_cast<std::int32_t>(u);
    };
    std::uint16_t mx = 0U;
    for (Sz i = 0U; i < a.size(); ++i) {
        const std::int32_t d = std::abs(ord(a[i]) - ord(b[i]));
        mx = std::max(mx, static_cast<std::uint16_t>(d));
    }
    return mx;
}

}  // namespace hydra3::v71::test_h100
