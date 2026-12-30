#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "../v72_test_tmp.hpp"
#include "hydra3/v72/v72_bc.hpp"
#include "hydra3/v72/v72_model.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/packet_v72.hpp"
#include "mahcu/tables_io.hpp"
#include "mahcu/token_wire_v71.hpp"

#ifdef HYDRA3_HAS_BC_RUST
#include "../../src/v72_bc_state_bridge.hpp"
#include "hydra3/hydra3_bc.h"
#endif

#ifndef HYDRA3_TEST_ASSETS_DIR
#define HYDRA3_TEST_ASSETS_DIR "mahcu/assets"
#endif

namespace hydra3::v72::bc_test {

struct CeLossTestArgs {
    const float* logits = nullptr;
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* forced = nullptr;
    const float* actor_weight = nullptr;
    float* d_logits_out = nullptr;
    float* stats_out7 = nullptr;
    int batch = 0;
    int cand_cap = 0;
    float label_smoothing = 0.0F;
    float grad_scale = 1.0F;
};

struct MatchChosenTestArgs {
    const std::int8_t* desc_compact = nullptr;
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_action_id = nullptr;
    const std::uint8_t* term_ranks4_abs = nullptr;
    const std::uint8_t* actor_seat = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    std::uint8_t* chosen_idx_out = nullptr;
    std::uint8_t* rank4_rel_out = nullptr;
    float* hlgauss_mask_out = nullptr;
    std::uint32_t* mismatch_count = nullptr;
    int batch = 0;
};

struct ScatterQTestArgs {
    const std::uint32_t* offsets = nullptr;
    const std::uint8_t* lc = nullptr;
    const std::uint8_t* chosen_idx = nullptr;
    const std::uint8_t* critic_keep = nullptr;
    const std::uint8_t* rank4_rel = nullptr;
    const float* kyoku_delta_pts = nullptr;
    float* q_rank4_soft_targets = nullptr;
    float* q_rank4_mask = nullptr;
    float* q_targets = nullptr;
    float* q_mask = nullptr;
    float* q_rank4_opp_soft_targets = nullptr;
    float* q_rank4_opp_mask = nullptr;
    float* cand_target_out = nullptr;
    float* cand_target_mask_out = nullptr;
    V72PayoffVec payoff{};
    int batch = 0;
};

void launch_ce_loss_bwd(const CeLossTestArgs& a, cudaStream_t stream);
void launch_match_chosen(const MatchChosenTestArgs& a, cudaStream_t stream);
void launch_scatter_q_targets(const ScatterQTestArgs& a, cudaStream_t stream);
double last_ddp_max_abs_diff() noexcept;
bool last_ddp_ranks_bit_identical() noexcept;

}  // namespace hydra3::v72::bc_test

namespace {

using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using namespace hydra3::v72;

inline void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(w) + ": " + cudaGetErrorString(e));
    }
}

template <typename T>
struct DevBuf {
    T* p = nullptr;
    Sz n = 0U;

    explicit DevBuf(Sz cnt) : n(cnt) {
        if (n > 0U) {
            ck(cudaMalloc(&p, n * sizeof(T)), "gtest_v72_bc cudaMalloc");
            ck(cudaMemset(p, 0, n * sizeof(T)), "gtest_v72_bc cudaMemset");
        }
    }

    explicit DevBuf(const std::vector<T>& h) : DevBuf(h.size()) {
        upload(h);
    }

    ~DevBuf() {
        if (p != nullptr) {
            (void)cudaFree(p);
            p = nullptr;
        }
    }

    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void zero() const {
        if (n > 0U) {
            ck(cudaMemset(p, 0, n * sizeof(T)), "gtest_v72_bc zero");
        }
    }

    void upload(const std::vector<T>& h) const {
        if (h.size() != n) {
            throw std::runtime_error("gtest_v72_bc upload size mismatch");
        }
        if (n > 0U) {
            ck(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice), "gtest_v72_bc H2D");
        }
    }

    std::vector<T> dl() const {
        std::vector<T> o(n);
        if (n > 0U) {
            ck(cudaMemcpy(o.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "gtest_v72_bc D2H");
        }
        return o;
    }
};

}  // namespace
