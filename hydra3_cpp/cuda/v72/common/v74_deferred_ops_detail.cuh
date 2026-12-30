#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/v72/v72_rng.hpp"
#include "hydra3/v72/v74_deferred_ops.hpp"

namespace hydra3::v72::v74_detail {

using Sz = std::size_t;
using U32 = std::uint32_t;
using U64 = std::uint64_t;

constexpr int kWarp = 32;
constexpr int kThreads = 128;
constexpr int kWarpsPerBlk = kThreads / kWarp;
constexpr U32 kFullMask = 0xFFFFFFFFU;

static_assert(
    sizeof(mahcu::State) % sizeof(U32) == 0U && alignof(mahcu::State) >= alignof(U32),
    "mahcu::State must be 4-byte aligned and a multiple of 4 bytes for warp copies"
);

inline void ck_v74(cudaError_t err, const char* tag) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(tag) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ float sel4(int idx, float v0, float v1, float v2, float v3) noexcept {
    return (idx == 0) ? v0 : ((idx == 1) ? v1 : ((idx == 2) ? v2 : v3));
}

// Pure-register 4-seat accumulator (zero dynamic indexing -> guaranteed STACK: 0).
struct Reg4 {
    float v0 = 0.0F;
    float v1 = 0.0F;
    float v2 = 0.0F;
    float v3 = 0.0F;

    __device__ __forceinline__ void zero() noexcept {
        v0 = 0.0F;
        v1 = 0.0F;
        v2 = 0.0F;
        v3 = 0.0F;
    }

    __device__ __forceinline__ void scale(float k) noexcept {
        v0 *= k;
        v1 *= k;
        v2 *= k;
        v3 *= k;
    }

    __device__ __forceinline__ void add(float a0, float a1, float a2, float a3) noexcept {
        v0 += a0;
        v1 += a1;
        v2 += a2;
        v3 += a3;
    }

    __device__ __forceinline__ float get(int s) const noexcept {
        return sel4(s, v0, v1, v2, v3);
    }

    __device__ __forceinline__ void set(int s, float val) noexcept {
        if (s == 0) {
            v0 = val;
        } else if (s == 1) {
            v1 = val;
        } else if (s == 2) {
            v2 = val;
        } else {
            v3 = val;
        }
    }
};

__device__ __forceinline__ void apply_kyoku_boundary(
    bool is_term,
    bool is_kyoku,
    bool use_vgrp,
    bool use_c_inter,
    float vgrp_keep,
    float c_inter,
    Reg4& tr,
    Reg4& ar
) noexcept {
    if (is_term) {
        tr.zero();
        ar.zero();
    } else if (is_kyoku) {
        if (use_vgrp) {
            tr.scale(vgrp_keep);
            ar.scale(vgrp_keep);
        } else if (use_c_inter) {
            tr.scale(c_inter);
        }
    }
}

__device__ __forceinline__ void warp_copy_state_u32(
    mahcu::State* dst,
    const mahcu::State* src,
    int lane
) noexcept {
    constexpr int kWords = static_cast<int>(sizeof(mahcu::State) / sizeof(U32));
    const auto* src_w = reinterpret_cast<const U32*>(src);
    auto* dst_w = reinterpret_cast<U32*>(dst);
    for (int w = lane; w < kWords; w += kWarp) {
        dst_w[w] = src_w[w];
    }
}

__device__ __forceinline__ bool draw_cv37_wall_mean(
    const float* d_hat,
    const std::uint8_t* u37,
    int obs,
    int seat,
    std::uint8_t draw_valid,
    Sz b_sz,
    int lane,
    float& p0,
    float& p1,
    Reg4& m
) noexcept {
    const Sz u_base = b_sz * static_cast<Sz>(kV74DrawCvTiles);
    const float u0 = static_cast<float>(u37[u_base + static_cast<Sz>(lane)]);
    const float u1 =
        (lane < 5) ? static_cast<float>(u37[u_base + static_cast<Sz>(lane + 32)]) : 0.0F;
    const float u_sum = warp_sum_f32(u0 + u1);
    const bool valid = (draw_valid != 0U) && (u_sum > 0.5F) && (obs >= 0) &&
        (obs < kV74DrawCvTiles) && (seat >= 0) && (seat < 4);
    if (!valid) {
        return false;
    }
    const float inv_u = 1.0F / u_sum;
    p0 = u0 * inv_u;
    p1 = u1 * inv_u;
    const Sz d_base = b_sz * static_cast<Sz>(kV74DrawCvTiles) * 4U;
    const Sz off0 = d_base + static_cast<Sz>(lane) * 4U;
    float s0 = p0 * d_hat[off0 + 0U];
    float s1 = p0 * d_hat[off0 + 1U];
    float s2 = p0 * d_hat[off0 + 2U];
    float s3 = p0 * d_hat[off0 + 3U];
    if (lane < 5) {
        const Sz off1 = d_base + static_cast<Sz>(lane + 32) * 4U;
        s0 += p1 * d_hat[off1 + 0U];
        s1 += p1 * d_hat[off1 + 1U];
        s2 += p1 * d_hat[off1 + 2U];
        s3 += p1 * d_hat[off1 + 3U];
    }
    m = Reg4{warp_sum_f32(s0), warp_sum_f32(s1), warp_sum_f32(s2), warp_sum_f32(s3)};
    return true;
}

__device__ __forceinline__ float huber_loss(float e, float delta) noexcept {
    if (delta > 0.0F) {
        const float ae = fabsf(e);
        return (ae <= delta) ? (0.5F * e * e) : (delta * (ae - 0.5F * delta));
    }
    return 0.5F * e * e;
}

__device__ __forceinline__ float huber_grad(float e, float delta) noexcept {
    return (delta > 0.0F) ? fminf(delta, fmaxf(-delta, e)) : e;
}

__device__ __forceinline__ std::uint8_t sample_util_profile(
    float u,
    const float probs[kV74NumUtilProfiles]
) noexcept {
    float tot = 0.0F;
#pragma unroll
    for (int k = 0; k < kV74NumUtilProfiles; ++k) {
        tot += fmaxf(probs[k], 0.0F);
    }
    if (!(tot > 0.0F)) {
        return 0U;
    }
    const float target = u * tot;
    float acc = 0.0F;
    std::uint8_t last_nz = 0U;
#pragma unroll
    for (int k = 0; k < kV74NumUtilProfiles; ++k) {
        const float pk = fmaxf(probs[k], 0.0F);
        if (pk > 0.0F) {
            last_nz = static_cast<std::uint8_t>(k);
        }
        acc += pk;
        if (target < acc) {
            return static_cast<std::uint8_t>(k);
        }
    }
    return last_nz;
}

__device__ __forceinline__ void add_zero_sum_term(
    const std::uint8_t* flags4,
    Sz base4,
    float coeff,
    Reg4& b
) noexcept {
    if (coeff == 0.0F || flags4 == nullptr) {
        return;
    }
    const float f0 = (flags4[base4 + 0U] != 0U) ? 1.0F : 0.0F;
    const float f1 = (flags4[base4 + 1U] != 0U) ? 1.0F : 0.0F;
    const float f2 = (flags4[base4 + 2U] != 0U) ? 1.0F : 0.0F;
    const float f3 = (flags4[base4 + 3U] != 0U) ? 1.0F : 0.0F;
    const float n = f0 + f1 + f2 + f3;
    constexpr float k43 = 4.0F / 3.0F;
    constexpr float k13 = 1.0F / 3.0F;
    b.add(
        coeff * (k43 * f0 - k13 * n),
        coeff * (k43 * f1 - k13 * n),
        coeff * (k43 * f2 - k13 * n),
        coeff * (k43 * f3 - k13 * n)
    );
}

__device__ __forceinline__ Reg4
compute_step_style_bonus4(const StyleShapingBonusArgs& a, Sz base4) noexcept {
    Reg4 b{};
    add_zero_sum_term(a.open_win4_tb, base4, a.open_win_bonus, b);
    add_zero_sum_term(a.dama_win4_tb, base4, a.dama_win_bonus, b);
    add_zero_sum_term(a.riichi_decl4_tb, base4, -a.riichi_penalty, b);
    return b;
}

}  // namespace hydra3::v72::v74_detail
