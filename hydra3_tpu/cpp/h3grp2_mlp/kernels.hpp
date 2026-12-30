#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

#include "mlp.hpp"

namespace hydra3::vgrp {

inline float H3Grp2Mlp::dot4(const float a[4], const float b[4]) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

inline float H3Grp2Mlp::silu_f32(float x) noexcept {
    return x / (1.0F + std::exp(-x));
}

inline void H3Grp2Mlp::marginalize_p24(
    const float p24[24],
    const std::uint8_t iw[4],
    float out_probs[4][4]
) noexcept {
    float miw[4][4] = {};
    for (int p = 0; p < 24; ++p) {
        const float pp = p24[p];
        miw[kPerms24[p][0]][0] += pp;
        miw[kPerms24[p][1]][1] += pp;
        miw[kPerms24[p][2]][2] += pp;
        miw[kPerms24[p][3]][3] += pp;
    }
    for (int ph = 0; ph < 4; ++ph) {
        const int slot = iw[ph] & 3U;
        out_probs[ph][0] = miw[slot][0];
        out_probs[ph][1] = miw[slot][1];
        out_probs[ph][2] = miw[slot][2];
        out_probs[ph][3] = miw[slot][3];
    }
}

inline void H3Grp2Mlp::softmax24(const float lg[24], float p24[24]) noexcept {
    float mx = lg[0];
    for (int o = 1; o < 24; ++o) {
        if (lg[o] > mx) {
            mx = lg[o];
        }
    }
    float sum = 0.0F;
    for (int o = 0; o < 24; ++o) {
        p24[o] = std::exp(lg[o] - mx);
        sum += p24[o];
    }
    const float inv = (sum > 0.0F) ? (1.0F / sum) : (1.0F / 24.0F);
    for (int o = 0; o < 24; ++o) {
        p24[o] *= inv;
    }
}

inline void H3Grp2Mlp::eval_plackett_luce_24(
    const std::int32_t sc_pts[4],
    const std::uint8_t iw[4],
    int gk,
    const RuleParams& r,
    float p24[24]
) noexcept {
    float sc_iw[4] = {};
    for (int seat = 0; seat < 4; ++seat) {
        sc_iw[iw[seat] & 3U] = static_cast<float>(sc_pts[seat]);
    }
    const int end_gk = (r.west_round_enabled && gk > r.round_limit)
        ? (r.round_limit + r.sudden_death_rounds + 1)
        : (r.round_limit + 1);
    const float rem_k = std::max(1.0F, static_cast<float>(end_gk - gk));
    const float inv_t = 1.0F / (4500.0F * std::sqrt(rem_k));
    float s_sc[4];
    for (int p = 0; p < 4; ++p) {
        s_sc[p] = (sc_iw[p] - 25000.0F) * inv_t;
    }
    float log_p[24];
    for (int pi = 0; pi < 24; ++pi) {
        const float v0 = s_sc[kPerms24[pi][0]];
        const float v1 = s_sc[kPerms24[pi][1]];
        const float v2 = s_sc[kPerms24[pi][2]];
        const float v3 = s_sc[kPerms24[pi][3]];
        const float m2 = std::max(v2, v3);
        const float m1 = std::max(v1, m2);
        const float m0 = std::max(v0, m1);
        const float lse0 = m0 +
            std::log(std::exp(v0 - m0) + std::exp(v1 - m0) + std::exp(v2 - m0) + std::exp(v3 - m0));
        const float lse1 = m1 + std::log(std::exp(v1 - m1) + std::exp(v2 - m1) + std::exp(v3 - m1));
        const float lse2 = m2 + std::log(std::exp(v2 - m2) + std::exp(v3 - m2));
        log_p[pi] = (v0 - lse0) + (v1 - lse1) + (v2 - lse2);
    }
    softmax24(log_p, p24);
}

inline void H3Grp2Mlp::pack_aligned_weights() noexcept {
    std::memset(w1_pad32_.data(), 0, w1_pad32_.size() * sizeof(float));
    for (std::size_t j = 0U; j < 128U; ++j) {
        std::memcpy(w1_pad32_.data() + j * 32U, w_.data() + kOffW1 + j * 25U, 25U * 4U);
    }
    std::memcpy(b1_.data(), w_.data() + kOffB1, 128U * sizeof(float));
    std::memcpy(w2_.data(), w_.data() + kOffW2, 16384U * sizeof(float));
    std::memcpy(b2_.data(), w_.data() + kOffB2, 128U * sizeof(float));
    std::memcpy(w3_.data(), w_.data() + kOffW3, 3072U * sizeof(float));
    std::memcpy(b3_.data(), w_.data() + kOffB3, 24U * sizeof(float));
}

template <int kIn, int kOut, bool kSilu>
inline void H3Grp2Mlp::linear_matvec_blocked4(
    const float* __restrict__ in,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out
) noexcept {
    static_assert((kOut % 4) == 0 && (kIn % 16) == 0);
    for (int j = 0; j < kOut; j += 4) {
        const float* __restrict__ r0 = w + static_cast<std::size_t>(j + 0) * kIn;
        const float* __restrict__ r1 = w + static_cast<std::size_t>(j + 1) * kIn;
        const float* __restrict__ r2 = w + static_cast<std::size_t>(j + 2) * kIn;
        const float* __restrict__ r3 = w + static_cast<std::size_t>(j + 3) * kIn;
        float s0 = 0.0F;
        float s1 = 0.0F;
        float s2 = 0.0F;
        float s3 = 0.0F;
        for (int i = 0; i < kIn; ++i) {
            const float xi = in[i];
            s0 += r0[i] * xi;
            s1 += r1[i] * xi;
            s2 += r2[i] * xi;
            s3 += r3[i] * xi;
        }
        s0 += b[j + 0];
        s1 += b[j + 1];
        s2 += b[j + 2];
        s3 += b[j + 3];
        if constexpr (kSilu) {
            out[j + 0] = silu_f32(s0);
            out[j + 1] = silu_f32(s1);
            out[j + 2] = silu_f32(s2);
            out[j + 3] = silu_f32(s3);
        } else {
            out[j + 0] = s0;
            out[j + 1] = s1;
            out[j + 2] = s2;
            out[j + 3] = s3;
        }
    }
}

template <int kIn, int kOut, bool kSilu>
inline void H3Grp2Mlp::linear_matmul_b4(
    const float in[4][kIn],
    const float* __restrict__ w,
    const float* __restrict__ b,
    float out[4][kOut]
) noexcept {
    static_assert((kIn % 16) == 0);
    const float* __restrict__ x0 = in[0];
    const float* __restrict__ x1 = in[1];
    const float* __restrict__ x2 = in[2];
    const float* __restrict__ x3 = in[3];
    for (int j = 0; j < kOut; ++j) {
        const float* __restrict__ rj = w + static_cast<std::size_t>(j) * kIn;
        float s0 = 0.0F;
        float s1 = 0.0F;
        float s2 = 0.0F;
        float s3 = 0.0F;
        for (int i = 0; i < kIn; ++i) {
            const float wij = rj[i];
            s0 += wij * x0[i];
            s1 += wij * x1[i];
            s2 += wij * x2[i];
            s3 += wij * x3[i];
        }
        const float bj = b[j];
        s0 += bj;
        s1 += bj;
        s2 += bj;
        s3 += bj;
        if constexpr (kSilu) {
            out[0][j] = silu_f32(s0);
            out[1][j] = silu_f32(s1);
            out[2][j] = silu_f32(s2);
            out[3][j] = silu_f32(s3);
        } else {
            out[0][j] = s0;
            out[1][j] = s1;
            out[2][j] = s2;
            out[3][j] = s3;
        }
    }
}

inline void H3Grp2Mlp::eval_mlp_single_p24(const float x32[32], float p24[24]) const noexcept {
    alignas(64) float h1[128];
    alignas(64) float h2[128];
    alignas(64) float lg[24];
    linear_matvec_blocked4<32, 128, true>(x32, w1_pad32_.data(), b1_.data(), h1);
    linear_matvec_blocked4<128, 128, true>(h1, w2_.data(), b2_.data(), h2);
    linear_matvec_blocked4<128, 24, false>(h2, w3_.data(), b3_.data(), lg);
    softmax24(lg, p24);
}

inline void H3Grp2Mlp::eval_mlp_batch4_p24(
    const float x32[4][32],
    float p24[4][24]
) const noexcept {
    alignas(64) float h1[4][128];
    alignas(64) float h2[4][128];
    alignas(64) float lg[4][24];
    linear_matmul_b4<32, 128, true>(x32, w1_pad32_.data(), b1_.data(), h1);
    linear_matmul_b4<128, 128, true>(h1, w2_.data(), b2_.data(), h2);
    linear_matmul_b4<128, 24, false>(h2, w3_.data(), b3_.data(), lg);
    for (int b = 0; b < 4; ++b) {
        softmax24(lg[b], p24[b]);
    }
}
}  // namespace hydra3::vgrp
