#pragma once

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "hydra3/v72/v74_deferred_ops.hpp"
#include "mahcu/aivat.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/state.hpp"
#include "mahcu/tables_io.hpp"

namespace {

using Sz = std::size_t;
using U8 = std::uint8_t;
using U32 = std::uint32_t;
using namespace hydra3::v72;

template <typename T>
class DevBuf {
public:
    explicit DevBuf(Sz count) : n_(count) {
        if (count > 0U) {
            EXPECT_EQ(cudaMalloc(&ptr_, count * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(ptr_, 0, count * sizeof(T)), cudaSuccess);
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
        std::vector<T> out(n_);
        if (n_ > 0U) {
            EXPECT_EQ(
                cudaMemcpy(out.data(), ptr_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        return out;
    }

    void zero() {
        if (n_ > 0U) {
            ASSERT_EQ(cudaMemset(ptr_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }

    T* get() const noexcept {
        return ptr_;
    }

private:
    T* ptr_ = nullptr;
    Sz n_ = 0U;
};

}  // namespace
