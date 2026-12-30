#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/shared/simbav2_hlgauss.cuh"

#if defined(__CUDACC__)
#define HYDRA3_V8_OPT_HD __host__ __device__ __forceinline__
#else
#define HYDRA3_V8_OPT_HD inline
#endif

namespace hydra3::kernels::v8::detail {

inline constexpr float kInvSqrt2 = 0.70710678118654752440f;
inline constexpr float kFp8E4m3Max = 448.0f;
inline constexpr int kMaxHlGaussBins = 32;
inline constexpr int kBeliefZones = 4;
inline constexpr int kBeliefFaces37 = 37;
inline constexpr int kBeliefOpponents = 3;
inline constexpr int kBeliefTileFaces34 = 34;
inline constexpr int kDeltaNetOpponents = 3;
inline constexpr int kDeltaNetDim = 16;

// Remez-verified 5-step Polar Express minimax coefficients (Amsel et al.,
// arXiv:2505.16932; l0 = 1e-2, safety cushion = 1.01 for BF16 Gram-NS).
inline constexpr float kPolarExpress5Coeffs[5][3] = {
    {8.013236f, -22.925757f, 16.599415f},
    {3.607024f, -2.648598f, 0.511924f},
    {2.653628f, -1.939234f, 0.435039f},
    {1.949647f, -1.317431f, 0.371711f},
    {1.877922f, -1.255627f, 0.377704f},
};

inline constexpr float kStaticNs5Coeffs[5][3] = {
    {3.4445f, -4.7750f, 2.0315f},
    {3.4445f, -4.7750f, 2.0315f},
    {3.4445f, -4.7750f, 2.0315f},
    {3.4445f, -4.7750f, 2.0315f},
    {3.4445f, -4.7750f, 2.0315f},
};

// Milder Pion (k_p=4, k_s=1) high-pass RL variant (Fan et al., arXiv:2605.19282):
// 4 gentle polar steps f_p(s)=1.875s-1.25s^3+0.375s^5 + 1 cubic suppression
// step f_s(s)=2.5s^3-1.5s^5 -> retains 90.9% at sigma=0.10, cuts 0.01 to 0.0046!
inline constexpr float kPion41Coeffs[5][3] = {
    {1.875f, -1.25f, 0.375f},
    {1.875f, -1.25f, 0.375f},
    {1.875f, -1.25f, 0.375f},
    {1.875f, -1.25f, 0.375f},
    {0.0f, 2.5f, -1.5f},
};

HYDRA3_V8_OPT_HD std::uint32_t f32_to_bits(float x) noexcept {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(x);
#else
    std::uint32_t bits = 0U;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
#endif
}

HYDRA3_V8_OPT_HD float bits_to_f32(std::uint32_t bits) noexcept {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float x = 0.0f;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
#endif
}

// Portable bit-math UE8M0 ceiling power-of-2 exponent for block absmax.
// Strictly clamped to [kV8Ue8m0Min=1, kV8Ue8m0Max=253]; zero block -> e=127.
HYDRA3_V8_OPT_HD std::uint8_t ue8m0_from_absmax_f32(float absmax) noexcept {
    if (!(absmax > 0.0f)) {
        return kV8Ue8m0One;
    }
    const float needed = absmax * (1.0f / kFp8E4m3Max);
    const std::uint32_t bits = f32_to_bits(needed);
    std::uint32_t exp = (bits >> 23U) & 0xFFU;
    const std::uint32_t mant = bits & 0x007FFFFFU;
    if (mant != 0U) {
        ++exp;
    }
    if (exp < static_cast<std::uint32_t>(kV8Ue8m0Min)) {
        return kV8Ue8m0Min;
    }
    if (exp > static_cast<std::uint32_t>(kV8Ue8m0Max)) {
        return kV8Ue8m0Max;
    }
    return static_cast<std::uint8_t>(exp);
}

HYDRA3_V8_OPT_HD float ue8m0_inv_scale_f32(std::uint8_t e) noexcept {
    const std::uint32_t inv_exp = 254U - static_cast<std::uint32_t>(e);
    return bits_to_f32(inv_exp << 23U);
}

// Portable IEEE round-to-nearest-even scalar FP32 -> OCP E4M3FN byte.
HYDRA3_V8_OPT_HD std::uint8_t f32_to_e4m3fn_rn(float val) noexcept {
    const std::uint32_t bits = f32_to_bits(val);
    const std::uint32_t sign = (bits >> 24U) & 0x80U;
    const std::uint32_t abs_bits = bits & 0x7FFFFFFFU;
    if (abs_bits > 0x7F800000U) {
        return static_cast<std::uint8_t>(sign | 0x7FU);  // NaN
    }
    const float a = bits_to_f32(abs_bits);
    if (a >= kFp8E4m3Max) {
        return static_cast<std::uint8_t>(sign | 0x7EU);  // +/-448 saturate
    }
    const std::uint32_t exp32 = (abs_bits >> 23U) & 0xFFU;
    const std::uint32_t mant32 = abs_bits & 0x007FFFFFU;
    if (exp32 < 117U) {
        return static_cast<std::uint8_t>(sign);  // underflow to +/-0
    }
    if (exp32 <= 120U) {
        // Subnormal E4M3FN: value = mant3 * 2^-9, bias delta = 120.
        const std::uint32_t shift = 121U - exp32 + 20U;
        const std::uint32_t sig = (1U << 23U) | mant32;
        const std::uint32_t q = sig >> shift;
        const std::uint32_t rem = sig & ((1U << shift) - 1U);
        const std::uint32_t half = 1U << (shift - 1U);
        const std::uint32_t round_up = (rem > half || (rem == half && (q & 1U) != 0U)) ? 1U : 0U;
        const std::uint32_t m = q + round_up;
        return static_cast<std::uint8_t>(sign | m);
    }
    const std::uint32_t e4 = exp32 - 120U;
    const std::uint32_t m3 = mant32 >> 20U;
    const std::uint32_t rem = mant32 & 0x000FFFFFU;
    const std::uint32_t half = 0x00080000U;
    const std::uint32_t round_up = (rem > half || (rem == half && (m3 & 1U) != 0U)) ? 1U : 0U;
    const std::uint32_t code = ((e4 << 3U) | m3) + round_up;
    const std::uint32_t clamped = (code > 0x7EU) ? 0x7EU : code;
    return static_cast<std::uint8_t>(sign | clamped);
}

// Unified HL-Gauss CDF bin probability (Farebrother et al., arXiv:2403.03950).
// Normalized over [v_min, v_max] so sum_{k=0}^{num_bins-1} p_k == 1 identically.
HYDRA3_V8_OPT_HD float hl_gauss_cdf(float x, float mean, float inv_sqrt2_sigma) noexcept {
    return 0.5f * (1.0f + erff((x - mean) * inv_sqrt2_sigma));
}

HYDRA3_V8_OPT_HD float hl_gauss_bin_prob(
    int k,
    int num_bins,
    float target,
    float v_min,
    float v_max,
    float sigma
) noexcept {
    const float clamped = fminf(fmaxf(target, v_min), v_max);
    const float inv_s = kInvSqrt2 / fmaxf(sigma, 1.0e-6f);
    const float cdf_lo = hl_gauss_cdf(v_min, clamped, inv_s);
    const float cdf_hi = hl_gauss_cdf(v_max, clamped, inv_s);
    const float denom = fmaxf(cdf_hi - cdf_lo, 1.0e-7f);
    const float bw = (v_max - v_min) / static_cast<float>(num_bins);
    const float e0 = v_min + static_cast<float>(k) * bw;
    const float e1 = (k + 1 == num_bins) ? v_max : (v_min + static_cast<float>(k + 1) * bw);
    const float raw = hl_gauss_cdf(e1, clamped, inv_s) - hl_gauss_cdf(e0, clamped, inv_s);
    return fmaxf(raw, 0.0f) / denom;
}

// 1-line Cautious Weight Decay (Chen et al., arXiv:2510.12402): applies decay
// only when parameter sign matches optimizer update direction.
HYDRA3_V8_OPT_HD float cautious_wd_term(
    float w,
    float u_step,
    float lr,
    float wd,
    bool cautious_wd
) noexcept {
    if (wd <= 0.0f) {
        return 0.0f;
    }
    const float gate = (!cautious_wd || (u_step * w > 0.0f)) ? 1.0f : 0.0f;
    return lr * wd * gate * w;
}

// Smooth SAPO temperature gate (arXiv:2511.20347): maps log-ratio drift around
// r=1 via asymmetric sigmoid attenuation instead of zeroing gradients abruptly.
HYDRA3_V8_OPT_HD float sapo_soft_gate(
    float ratio,
    float adv,
    float clip_lo,
    float clip_hi
) noexcept {
    const float tau =
        (adv >= 0.0f) ? (1.0f / fmaxf(clip_hi, 1.0e-3f)) : (1.0f / fmaxf(clip_lo, 1.0e-3f));
    const float x = fminf(fmaxf(tau * (ratio - 1.0f), -20.0f), 20.0f);
    const float sig = 1.0f / (1.0f + expf(-x));
    return 4.0f * sig * (1.0f - sig);  // == 1.0 at ratio=1, smooth decay off-policy
}

// CPU reference helpers for pure C++23 GTest verification (zero CUDA runtime).
// Matches un-collapsed SimBaV2 hyperspherical LERP block (arXiv:2502.15280 Sec. 4.1):
//   x_hat = L2Norm(x), r_hat = L2Norm(r), y = (1 - alpha) * x_hat + alpha * r_hat, out = L2Norm(y).
inline void simbav2_lerp_norm_cpu_ref(
    const float* x,
    const float* r,
    float alpha,
    int width,
    float eps,
    float* out,
    float& rstd_out
) noexcept {
    auto sq_x = static_cast<double>(eps);
    auto sq_r = static_cast<double>(eps);
    for (int j = 0; j < width; ++j) {
        sq_x += static_cast<double>(x[j]) * static_cast<double>(x[j]);
        sq_r += static_cast<double>(r[j]) * static_cast<double>(r[j]);
    }
    const double inv_x = 1.0 / std::sqrt(sq_x);
    const double inv_r = 1.0 / std::sqrt(sq_r);
    auto sq_y = static_cast<double>(eps);
    const double a = static_cast<double>(alpha);
    const double one_minus_a = 1.0 - a;
    for (int j = 0; j < width; ++j) {
        const double y = one_minus_a * (static_cast<double>(x[j]) * inv_x) +
            a * (static_cast<double>(r[j]) * inv_r);
        out[j] = static_cast<float>(y);
        sq_y += y * y;
    }
    const auto rstd = static_cast<float>(1.0 / std::sqrt(sq_y));
    rstd_out = rstd;
    for (int j = 0; j < width; ++j) {
        out[j] *= rstd;
    }
}

inline void simbav2_lerp_norm_bwd_cpu_ref(
    const float* d_out,
    const float* x,
    const float* r,
    float alpha,
    float rstd,
    int width,
    float* d_x,
    float* d_r,
    float& d_alpha,
    float eps = 1.0e-6f
) noexcept {
    auto sq_x = static_cast<double>(eps);
    auto sq_r = static_cast<double>(eps);
    for (int j = 0; j < width; ++j) {
        sq_x += static_cast<double>(x[j]) * static_cast<double>(x[j]);
        sq_r += static_cast<double>(r[j]) * static_cast<double>(r[j]);
    }
    const double inv_x = 1.0 / std::sqrt(sq_x);
    const double inv_r = 1.0 / std::sqrt(sq_r);
    const double a = static_cast<double>(alpha);
    const double one_minus_a = 1.0 - a;
    const double rstd_d = static_cast<double>(rstd);

    double dot_gy = 0.0;
    double dot_gx = 0.0;
    double dot_gr = 0.0;
    double dot_yx = 0.0;
    double dot_yr = 0.0;
    for (int j = 0; j < width; ++j) {
        const double x_hat = static_cast<double>(x[j]) * inv_x;
        const double r_hat = static_cast<double>(r[j]) * inv_r;
        const double g = static_cast<double>(d_out[j]);
        const double y_hat = (one_minus_a * x_hat + a * r_hat) * rstd_d;
        dot_gy += g * y_hat;
        dot_gx += g * x_hat;
        dot_gr += g * r_hat;
        dot_yx += y_hat * x_hat;
        dot_yr += y_hat * r_hat;
    }
    const double dy_dot_x = rstd_d * (dot_gx - dot_gy * dot_yx);
    const double dy_dot_r = rstd_d * (dot_gr - dot_gy * dot_yr);
    d_alpha = static_cast<float>(dy_dot_r - dy_dot_x);

    const double scale_x = inv_x * one_minus_a;
    const double scale_r = inv_r * a;
    for (int j = 0; j < width; ++j) {
        const double x_hat = static_cast<double>(x[j]) * inv_x;
        const double r_hat = static_cast<double>(r[j]) * inv_r;
        const double g = static_cast<double>(d_out[j]);
        const double y_hat = (one_minus_a * x_hat + a * r_hat) * rstd_d;
        const double d_yraw = rstd_d * (g - y_hat * dot_gy);
        d_x[j] = static_cast<float>(scale_x * (d_yraw - x_hat * dy_dot_x));
        d_r[j] = static_cast<float>(scale_r * (d_yraw - r_hat * dy_dot_r));
    }
}

inline void deltanet_m2_step_opp_cpu_ref(
    const float* key16,
    const float* val16,
    float gate_beta,
    float decay_alpha,
    float huber_delta,
    float sphere_cap,
    float* state16x16_io,
    float* out16
) noexcept {
    float k_hat[kDeltaNetDim]{};
    float k_sq = 0.0f;
    for (int c = 0; c < kDeltaNetDim; ++c) {
        k_sq += key16[c] * key16[c];
    }
    const float inv_kn = 1.0f / std::sqrt(fmaxf(k_sq, 1.0e-12f));
    for (int c = 0; c < kDeltaNetDim; ++c) {
        k_hat[c] = key16[c] * inv_kn;
    }

    float pred[kDeltaNetDim]{};
    float err[kDeltaNetDim]{};
    float err_sq = 0.0f;
    for (int r = 0; r < kDeltaNetDim; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < kDeltaNetDim; ++c) {
            acc += state16x16_io[r * kDeltaNetDim + c] * k_hat[c];
        }
        pred[r] = acc;
        err[r] = val16[r] - acc;
        err_sq += err[r] * err[r];
    }
    const float err_norm = std::sqrt(err_sq);
    const float h_scale =
        (err_norm > huber_delta && err_norm > 0.0f) ? (huber_delta / err_norm) : 1.0f;
    const float a = fminf(fmaxf(decay_alpha, 0.0f), 1.0f);
    const float b = fminf(fmaxf(gate_beta, 0.0f), 1.0f);

    float frob_sq = 0.0f;
    for (int r = 0; r < kDeltaNetDim; ++r) {
        const float v_clip = pred[r] + h_scale * err[r];
        for (int c = 0; c < kDeltaNetDim; ++c) {
            const float s_old = state16x16_io[r * kDeltaNetDim + c];
            const float s_new = a * (s_old - b * pred[r] * k_hat[c]) + b * v_clip * k_hat[c];
            state16x16_io[r * kDeltaNetDim + c] = s_new;
            frob_sq += s_new * s_new;
        }
    }
    const float frob = std::sqrt(frob_sq);
    if (sphere_cap > 0.0f && frob > sphere_cap) {
        const float scale = sphere_cap / frob;
        for (int i = 0; i < kDeltaNetDim * kDeltaNetDim; ++i) {
            state16x16_io[i] *= scale;
        }
    }
    for (int r = 0; r < kDeltaNetDim; ++r) {
        float acc = 0.0f;
        for (int c = 0; c < kDeltaNetDim; ++c) {
            acc += state16x16_io[r * kDeltaNetDim + c] * k_hat[c];
        }
        out16[r] = acc;
    }
}

HYDRA3_V8_OPT_HD float belief_b2_grad_term(
    float d_b2a,
    float d_b2b,
    float wa,
    float wb,
    bool pub_furiten
) noexcept {
    return wa * d_b2a + (pub_furiten ? 0.0f : (wb * d_b2b));
}

inline void belief_b1_b2_fwd_cpu_ref(
    const float* seat_proj,
    const float* tile_proj,
    const float* b1_bias,
    const float* b2_weights,
    const std::uint8_t* public_mask_opt,
    int rank,
    float* b1_out,
    float* b2a_out,
    float* b2b_out
) noexcept {
    const float inv_sqrt_r = 1.0f / std::sqrt(static_cast<float>(rank));
    for (int z = 0; z < kBeliefZones; ++z) {
        for (int f = 0; f < kBeliefFaces37; ++f) {
            float dot = 0.0f;
            for (int r = 0; r < rank; ++r) {
                dot += seat_proj[z * rank + r] * tile_proj[f * rank + r];
            }
            const float scaled = dot * inv_sqrt_r;
            const int b1_idx = z * kBeliefFaces37 + f;
            const float bias = (b1_bias != nullptr) ? b1_bias[b1_idx] : 0.0f;
            b1_out[b1_idx] = scaled + bias;
            if (z < kBeliefOpponents && f < kBeliefTileFaces34) {
                const int b2_idx = z * kBeliefTileFaces34 + f;
                const float wa = (b2_weights != nullptr) ? b2_weights[z * 2 + 0] : 1.0f;
                const float wb = (b2_weights != nullptr) ? b2_weights[z * 2 + 1] : 1.0f;
                const bool pub_furiten =
                    (public_mask_opt != nullptr) && (public_mask_opt[b2_idx] != 0U);
                b2a_out[b2_idx] = wa * scaled;
                b2b_out[b2_idx] = pub_furiten ? -20.0f : (wb * scaled);
            }
        }
    }
}

inline void belief_b1_b2_bwd_cpu_ref(
    const float* d_b1,
    const float* d_b2a,
    const float* d_b2b,
    const float* seat_proj,
    const float* tile_proj,
    const float* b2_weights,
    const std::uint8_t* public_mask_opt,
    int rank,
    float* d_seat_out,
    float* d_tile_out,
    float* d_b1_bias_out,
    float* d_b2_weights_out
) noexcept {
    const float inv_sqrt_r = 1.0f / std::sqrt(static_cast<float>(rank));
    float s_grad[kBeliefZones][kBeliefFaces37]{};
    for (int z = 0; z < kBeliefOpponents * 2; ++z) {
        if (d_b2_weights_out != nullptr) {
            d_b2_weights_out[z] = 0.0f;
        }
    }
    for (int z = 0; z < kBeliefZones; ++z) {
        for (int f = 0; f < kBeliefFaces37; ++f) {
            const int b1_idx = z * kBeliefFaces37 + f;
            const float gb1 = (d_b1 != nullptr) ? d_b1[b1_idx] : 0.0f;
            float gtot = gb1;
            if (z < kBeliefOpponents && f < kBeliefTileFaces34) {
                const int b2_idx = z * kBeliefTileFaces34 + f;
                const float wa = (b2_weights != nullptr) ? b2_weights[z * 2 + 0] : 1.0f;
                const float wb = (b2_weights != nullptr) ? b2_weights[z * 2 + 1] : 1.0f;
                const bool pub_furiten =
                    (public_mask_opt != nullptr) && (public_mask_opt[b2_idx] != 0U);
                const float ga = (d_b2a != nullptr) ? d_b2a[b2_idx] : 0.0f;
                const float gb = (d_b2b != nullptr) ? d_b2b[b2_idx] : 0.0f;
                gtot += belief_b2_grad_term(ga, gb, wa, wb, pub_furiten);
                if (d_b2_weights_out != nullptr) {
                    float dot = 0.0f;
                    for (int r = 0; r < rank; ++r) {
                        dot += seat_proj[z * rank + r] * tile_proj[f * rank + r];
                    }
                    const float scaled = dot * inv_sqrt_r;
                    d_b2_weights_out[z * 2 + 0] += ga * scaled;
                    if (!pub_furiten) {
                        d_b2_weights_out[z * 2 + 1] += gb * scaled;
                    }
                }
            }
            s_grad[z][f] = gtot * inv_sqrt_r;
            if (d_b1_bias_out != nullptr) {
                d_b1_bias_out[b1_idx] = gb1;
            }
        }
    }
    for (int z = 0; z < kBeliefZones; ++z) {
        for (int r = 0; r < rank; ++r) {
            float acc = 0.0f;
            for (int f = 0; f < kBeliefFaces37; ++f) {
                acc += s_grad[z][f] * tile_proj[f * rank + r];
            }
            d_seat_out[z * rank + r] = acc;
        }
    }
    for (int f = 0; f < kBeliefFaces37; ++f) {
        for (int r = 0; r < rank; ++r) {
            float acc = 0.0f;
            for (int z = 0; z < kBeliefZones; ++z) {
                acc += s_grad[z][f] * seat_proj[z * rank + r];
            }
            d_tile_out[f * rank + r] = acc;
        }
    }
}

}  // namespace hydra3::kernels::v8::detail
