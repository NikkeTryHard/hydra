#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_heads.hpp"

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using namespace hydra3::v72;

template <typename T>
class DevBuf {
public:
    explicit DevBuf(Sz n) : n_(n) {
        if (n_ > 0U) {
            EXPECT_EQ(cudaMalloc(&ptr_, n_ * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(ptr_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }

    ~DevBuf() {
        if (ptr_ != nullptr) {
            (void)cudaFree(ptr_);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& h) {
        ASSERT_EQ(h.size(), n_);
        if (n_ > 0U) {
            ASSERT_EQ(
                cudaMemcpy(ptr_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess
            );
        }
    }

    std::vector<T> download() const {
        std::vector<T> h(n_);
        if (n_ > 0U) {
            EXPECT_EQ(
                cudaMemcpy(h.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        return h;
    }

    T* get() const noexcept {
        return ptr_;
    }

private:
    Sz n_ = 0U;
    T* ptr_ = nullptr;
};

inline std::vector<Bf16> rand_bf16(Sz n, std::mt19937& rng, float scale = 0.5F) {
    std::normal_distribution<float> nd(0.0F, scale);
    std::vector<Bf16> out(n);
    for (Sz i = 0U; i < n; ++i) {
        out[i] = __float2bfloat16(nd(rng));
    }
    return out;
}

inline std::vector<double> to_f64(const std::vector<Bf16>& v) {
    std::vector<double> out(v.size());
    for (Sz i = 0U; i < v.size(); ++i) {
        out[i] = static_cast<double>(__bfloat162float(v[i]));
    }
    return out;
}

inline double rel_l2(const std::vector<double>& got, const std::vector<double>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (Sz i = 0U; i < got.size(); ++i) {
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return std::sqrt(num) / std::max(1.0e-9, std::sqrt(den));
}

}  // namespace
