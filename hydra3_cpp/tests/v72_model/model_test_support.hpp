#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "../v72_test_tmp.hpp"
#include "hydra3/kernels/v8_attn.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"
#include "hydra3/v72/arch/gh200_opt.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"

namespace {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using namespace hydra3::v72;

template <typename T>
class DevArr {
public:
    explicit DevArr(Sz n) : n_(n) {
        if (n_ > 0U) {
            EXPECT_EQ(cudaMalloc(&p_, n_ * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(p_, 0, n_ * sizeof(T)), cudaSuccess);
        }
    }

    ~DevArr() {
        if (p_ != nullptr)
            (void)cudaFree(p_);
    }

    DevArr(const DevArr&) = delete;
    DevArr& operator=(const DevArr&) = delete;

    void upload(const std::vector<T>& h) {
        ASSERT_EQ(h.size(), n_);
        if (n_ > 0U) {
            ASSERT_EQ(
                cudaMemcpy(p_, h.data(), n_ * sizeof(T), cudaMemcpyHostToDevice),
                cudaSuccess
            );
        }
    }

    std::vector<T> download() const {
        std::vector<T> h(n_);
        if (n_ > 0U) {
            EXPECT_EQ(
                cudaMemcpy(h.data(), p_, n_ * sizeof(T), cudaMemcpyDeviceToHost),
                cudaSuccess
            );
        }
        return h;
    }

    T* get() const noexcept {
        return p_;
    }

private:
    Sz n_ = 0U;
    T* p_ = nullptr;
};

struct SyntheticBatch {
    int B = 8;
    int T_ev = 16;
    int TC = 0;
    std::vector<Bf16> tokens;
    std::vector<std::int8_t> desc;
    std::vector<std::uint32_t> offsets;
    std::vector<std::uint8_t> lcs;
    std::vector<std::uint32_t> events;
    std::vector<std::int32_t> ev_lens;
    std::vector<float> teacher_logits;
    std::vector<float> q_targets;
    std::vector<std::uint8_t> rank4;
    std::vector<float> hlgauss;
    std::vector<float> row_sums;
    std::vector<float> col_sums;
    std::vector<float> b1_counts;
    std::vector<float> b2_wait;
    std::vector<float> b2_danger;

    static SyntheticBatch make(int b_sz, int wire_w, std::uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0F, 0.35F);
        SyntheticBatch sb;
        sb.B = b_sz;
        sb.tokens.resize(static_cast<Sz>(b_sz) * 39U * static_cast<Sz>(wire_w));
        for (auto& x : sb.tokens)
            x = __float2bfloat16(nd(rng));

        sb.offsets.resize(static_cast<Sz>(b_sz));
        sb.lcs.resize(static_cast<Sz>(b_sz));
        for (int b = 0; b < b_sz; ++b) {
            sb.offsets[static_cast<Sz>(b)] = static_cast<std::uint32_t>(sb.desc.size() / 16U);
            const int lc = 6 + (b % 5);
            sb.lcs[static_cast<Sz>(b)] = static_cast<std::uint8_t>(lc);
            for (int k = 0; k < lc; ++k) {
                std::int8_t row[16];
                for (int j = 0; j < 16; ++j)
                    row[j] = -1;
                row[0] = static_cast<std::int8_t>(k);
                row[1] = static_cast<std::int8_t>((b + k) % 13);
                row[2] = static_cast<std::int8_t>(k % 4);
                row[3] = static_cast<std::int8_t>((b * 3 + k) % 34);
                row[4] = static_cast<std::int8_t>(k & 1);
                row[7] = static_cast<std::int8_t>((k * 2) % 34);
                row[11] = 0;
                sb.desc.insert(sb.desc.end(), row, row + 16);
                sb.teacher_logits.push_back((k == (b % lc)) ? 3.5F : -1.2F);
                sb.q_targets.push_back((k == (b % lc)) ? 0.8F : -0.4F);
            }
        }
        sb.TC = static_cast<int>(sb.desc.size() / 16U);

        sb.events.resize(static_cast<Sz>(b_sz) * static_cast<Sz>(sb.T_ev), 0U);
        sb.ev_lens.resize(static_cast<Sz>(b_sz), 10);
        for (int b = 0; b < b_sz; ++b) {
            for (int t = 0; t < 10; ++t) {
                const std::uint32_t seat = static_cast<std::uint32_t>(t % 4);
                const std::uint32_t kind = static_cast<std::uint32_t>(1 + (t % 6));
                const std::uint32_t tile = static_cast<std::uint32_t>((b * 5 + t * 3) % 34);
                sb.events[static_cast<Sz>(b * sb.T_ev + t)] =
                    seat | (kind << 2U) | (tile << 6U) | (static_cast<std::uint32_t>(t) << 16U);
            }
        }

        sb.rank4.resize(static_cast<Sz>(b_sz) * 4U);
        sb.hlgauss.resize(static_cast<Sz>(b_sz));
        for (int b = 0; b < b_sz; ++b) {
            for (int s = 0; s < 4; ++s) {
                sb.rank4[static_cast<Sz>(b * 4 + s)] = static_cast<std::uint8_t>((b + s) % 4);
            }
            sb.hlgauss[static_cast<Sz>(b)] = static_cast<float>((b % 5) * 4000 - 8000);
        }

        // Valid doubly-consistent B1_CD1 counts: 39 tiles in opp hands (13 each) + 35 wall = 74
        sb.row_sums.resize(static_cast<Sz>(b_sz) * 4U, 0.0F);
        sb.col_sums.resize(static_cast<Sz>(b_sz) * 37U, 0.0F);
        sb.b1_counts.resize(static_cast<Sz>(b_sz) * 148U, 0.0F);
        for (int b = 0; b < b_sz; ++b) {
            for (int f = 0; f < 37; ++f) {
                const int cap = (f >= 34) ? 1 : 2;
                const int z = (f + b) % 4;
                sb.b1_counts[static_cast<Sz>(b * 148 + z * 37 + f)] = static_cast<float>(cap);
                sb.row_sums[static_cast<Sz>(b * 4 + z)] += static_cast<float>(cap);
                sb.col_sums[static_cast<Sz>(b * 37 + f)] += static_cast<float>(cap);
            }
        }

        sb.b2_wait.resize(static_cast<Sz>(b_sz) * 102U, 0.0F);
        sb.b2_danger.resize(static_cast<Sz>(b_sz) * 102U, 0.0F);
        for (int b = 0; b < b_sz; ++b) {
            sb.b2_wait[static_cast<Sz>(b * 102 + (b % 3) * 34 + (b * 7) % 34)] = 1.0F;
            sb.b2_danger[static_cast<Sz>(b * 102 + ((b + 1) % 3) * 34 + (b * 5) % 34)] = 1.0F;
        }
        return sb;
    }
};

}  // namespace
