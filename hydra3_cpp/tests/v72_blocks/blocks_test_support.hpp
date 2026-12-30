#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/attn_g1_graph_tc.hpp"
#include "hydra3/v72/event_gru.hpp"
#include "hydra3/v72/v72_attnres_qk.hpp"
#include "hydra3/v72/v72_block_ops.hpp"

namespace {

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    std::size_t n = 0;

    explicit DevBuf(std::size_t count) : n(count) {
        EXPECT_EQ(cudaMalloc(&ptr, count * sizeof(T)), cudaSuccess);
        EXPECT_EQ(cudaMemset(ptr, 0, count * sizeof(T)), cudaSuccess);
    }

    ~DevBuf() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void copy_from(const std::vector<T>& src) {
        ASSERT_EQ(src.size(), n);
        ASSERT_EQ(cudaMemcpy(ptr, src.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    }

    std::vector<T> copy_to() const {
        std::vector<T> out(n);
        EXPECT_EQ(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
        return out;
    }

    void zero() {
        EXPECT_EQ(cudaMemset(ptr, 0, n * sizeof(T)), cudaSuccess);
    }
};

inline std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& f) {
    std::vector<__nv_bfloat16> out(f.size());
    for (std::size_t i = 0U; i < f.size(); ++i) {
        out[i] = __float2bfloat16_rn(f[i]);
    }
    return out;
}

inline std::vector<float> from_bf16(const std::vector<__nv_bfloat16>& b) {
    std::vector<float> out(b.size());
    for (std::size_t i = 0U; i < b.size(); ++i) {
        out[i] = __bfloat162float(b[i]);
    }
    return out;
}

inline double rel_l2_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0U; i < got.size(); ++i) {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return std::sqrt(num) / std::max(1.0e-7, std::sqrt(den));
}

}  // namespace
