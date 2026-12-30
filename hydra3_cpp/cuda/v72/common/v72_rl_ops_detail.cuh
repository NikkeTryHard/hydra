#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/shared/simbav2_hlgauss.cuh"
#include "hydra3/v72/v72_model.hpp"
#include "hydra3/v72/v72_rl.hpp"
#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v72_wave4_ops.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/token_wire.hpp"
#include "v72/runtime/v72_terminal_critic.cuh"

namespace hydra3::v72 {

using Bf16 = __nv_bfloat16;
using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

}  // namespace hydra3::v72

namespace hydra3::v72::rl_ops_detail {

constexpr int kWarp = 32;
constexpr int kThreads = 128;
constexpr int kWarpsPerBlk = kThreads / kWarp;
constexpr U32 kFullMask = 0xFFFFFFFFU;

__device__ __forceinline__ float warp_max(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(kFullMask, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ bool rl_tv_is_heldout_lane(int g, int games) noexcept {
    return (games >= 8) ? ((g & 7) == 0) : (games >= 2 && g == 0);
}

// Stage-2 RL Full Cautious-AdamW (128-element warp-group phi = 1 / max(mean(mask), 0.25),
// norm/bias/pad/dead-row WD exclusion, strict d_nonfinite skip, vectorized float4, STACK: 0).

__device__ __forceinline__ float rl_adamw_moment_step(
    float g,
    float& m,
    float& v,
    const RlAdamWAnchorConfig& c,
    U32& a_mask,
    U32 bit_mask
) noexcept {
    m = c.beta1 * m + (1.0F - c.beta1) * g;
    v = c.beta2 * v + (1.0F - c.beta2) * g * g;
    const float m_hat = m * c.bc1_inv;
    const float v_hat = v * c.bc2_inv;
    if (c.cautious_mask && (m_hat * g > 0.0F)) {
        a_mask |= bit_mask;
    }
    return m_hat / (sqrtf(v_hat) + c.eps);
}

__device__ __forceinline__ float rl_adamw_apply_update(
    float w,
    float w_anc,
    float u,
    float phi,
    bool active_bit,
    bool wd_ok,
    bool has_anchor,
    const RlAdamWAnchorConfig& c
) noexcept {
    const float u_eff = c.cautious_mask ? (active_bit ? (phi * u) : 0.0F) : u;
    float wd_term = 0.0F;
    if (c.anchor_wd > 0.0F && wd_ok) {
        const float dw = w - w_anc;
        if (has_anchor) {
            if (!c.cautious_wd || (u_eff * dw > 0.0F)) {
                wd_term = c.anchor_wd * dw;
            }
        } else {
            // Unconditional decoupled WD when !cautious_wd (matches TPU optim.py & Region-B AdamW).
            const bool apply_wd = c.cautious_wd ? (u_eff * dw > 0.0F) : true;
            if (apply_wd) {
                wd_term = c.anchor_wd * dw;
            }
        }
    }
    return w - c.lr * (u_eff + wd_term);
}

__device__ __forceinline__ V72PayoffVec
rl_payoff_vec_dev(V72UtilityMode mode, float lam, bool has_lane_lam) noexcept;

__device__ __forceinline__ V72PayoffVec
rl_payoff_vec_dev(V72UtilityMode mode, float lam, bool has_lane_lam) noexcept {
    if (has_lane_lam) {
        return V72PayoffVec{{1.0F, 0.5F, 0.0F, -(lam / 6.0F)}};
    }
    return v72_payoff_vec(mode, lam);
}

inline void ck_launch(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ int fork_seat_rank_of(
    const mahcu::LaneRolloutMeta& m,
    int target_seat
) noexcept {
    const int s_t = m.scores[target_seat];
    const int w_t = static_cast<int>(m.init_wind[target_seat]);
    int rk = 0;
    for (int p = 0; p < 4; ++p) {
        if (p == target_seat) {
            continue;
        }
        if (m.scores[p] > s_t || (m.scores[p] == s_t && static_cast<int>(m.init_wind[p]) < w_t)) {
            ++rk;
        }
    }
    return rk;
}

__device__ __forceinline__ float rl_payoff_at(V72PayoffVec pv, int rk) noexcept {
    if (rk <= 0) {
        return pv.u[0];
    }
    if (rk == 1) {
        return pv.u[1];
    }
    if (rk == 2) {
        return pv.u[2];
    }
    return pv.u[3];
}

__device__ __forceinline__ void tv_copy_u32_warp_u4(
    void* dst_raw,
    const void* src_raw,
    int n_u32,
    int lane
) noexcept {
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst_raw);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src_raw);
    if (((da | sa) & static_cast<std::uintptr_t>(15U)) == 0U && (n_u32 & 3) == 0) {
        const int n_u4 = n_u32 >> 2;
        const auto* src4 = reinterpret_cast<const uint4*>(src_raw);
        auto* dst4 = reinterpret_cast<uint4*>(dst_raw);
        for (int idx = lane; idx < n_u4; idx += 32) {
            dst4[idx] = src4[idx];
        }
    } else {
        const auto* src1 = reinterpret_cast<const U32*>(src_raw);
        auto* dst1 = reinterpret_cast<U32*>(dst_raw);
        for (int idx = lane; idx < n_u32; idx += 32) {
            dst1[idx] = src1[idx];
        }
    }
}

__device__ __forceinline__ void tv_copy_16b_warp(
    void* dst_raw,
    const void* src_raw,
    int lane
) noexcept {
    const std::uintptr_t da = reinterpret_cast<std::uintptr_t>(dst_raw);
    const std::uintptr_t sa = reinterpret_cast<std::uintptr_t>(src_raw);
    if (((da | sa) & static_cast<std::uintptr_t>(15U)) == 0U) {
        if (lane == 0) {
            *reinterpret_cast<uint4*>(dst_raw) = *reinterpret_cast<const uint4*>(src_raw);
        }
    } else if (lane < 16) {
        reinterpret_cast<std::uint8_t*>(dst_raw)[lane] =
            reinterpret_cast<const std::uint8_t*>(src_raw)[lane];
    }
}

struct CountHeroPerTickArgs {
    const std::uint8_t* hero_mask_tb = nullptr;  // [T, B]
    U32* hero_cnt_t_out = nullptr;  // [T]
    int games = 0;
};

inline bool slice_is_wd_eligible(const V72TensorSlice& sl) noexcept {
    if (sl.shape.size() < 2U && sl.name != "scorer.w_out") {
        return false;
    }
    const std::string& n = sl.name;
    if (n.find(".gamma") != std::string::npos || n.find("gamma_") != std::string::npos) {
        return false;
    }
    if (n.rfind("attnres.q.", 0U) == 0U || n.rfind("rec.loop_emb.", 0U) == 0U ||
        n == "critic.pma_seeds" || n.find("b_graph") != std::string::npos) {
        return false;
    }
    const Sz dot = n.rfind('.');
    const std::string leaf = (dot == std::string::npos) ? n : n.substr(dot + 1U);
    if (leaf == "b" || leaf.rfind("b_", 0U) == 0U || leaf.rfind("b1_bias", 0U) == 0U ||
        leaf.rfind("alpha_", 0U) == 0U) {
        return false;
    }
    if (leaf.size() >= 2U && leaf.compare(leaf.size() - 2U, 2U, "_b") == 0) {
        return false;
    }
    if (leaf.size() >= 3U &&
        (leaf.compare(leaf.size() - 3U, 3U, "_bx") == 0 ||
         leaf.compare(leaf.size() - 3U, 3U, "_bh") == 0)) {
        return false;
    }
    return true;
}

struct RlSmoothGpaEq12KernelArgs {
    RlSmoothGpaEq12Args base{};
    bool cautious_wd = false;
};

}  // namespace hydra3::v72::rl_ops_detail
