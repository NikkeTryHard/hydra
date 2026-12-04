#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/kernels/attn.cuh"
#include "hydra3/kernels/fp8.cuh"

namespace {

using hydra3::ArenaPlanner;
using hydra3::cuda_check;
using hydra3::GpuArena;

template <typename T>
void h2d(T* dst, const std::vector<T>& src) {
    if (!src.empty()) {
        cuda_check(
            cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice),
            "h2d"
        );
    }
}

template <typename T>
std::vector<T> d2h(const T* src, std::size_t n) {
    std::vector<T> out(n);
    if (n > 0U) {
        cuda_check(cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    }
    return out;
}

float u32_bits_to_f32(std::uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::vector<float> make_rand(std::mt19937_64& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (float& v : out) {
        v = dist(rng);
    }
    return out;
}

std::vector<__nv_bfloat16> to_bf16(const std::vector<float>& src) {
    std::vector<__nv_bfloat16> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
    return dst;
}

std::vector<float> from_bf16(const std::vector<__nv_bfloat16>& src) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        dst[i] = __bfloat162float(src[i]);
    }
    return dst;
}

std::vector<std::uint8_t> quant_e4m3(const std::vector<float>& src, float scale) {
    const float inv = 1.0f / scale;
    std::vector<std::uint8_t> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        const __nv_fp8_e4m3 q(src[i] * inv);
        dst[i] = q.__x;
    }
    return dst;
}

std::vector<float> dequant_e4m3(const std::vector<std::uint8_t>& src, float scale) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        __nv_fp8_e4m3 q{};
        q.__x = src[i];
        dst[i] = static_cast<float>(q) * scale;
    }
    return dst;
}

std::vector<float> dequant_e5m2(const std::vector<std::uint8_t>& src, float scale) {
    std::vector<float> dst(src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        __nv_fp8_e5m2 q{};
        q.__x = src[i];
        dst[i] = static_cast<float>(q) * scale;
    }
    return dst;
}

struct AttnCpuRef {
    std::vector<float> out;
    std::vector<float> lse;
    std::vector<float> dqkv;
    std::vector<float> dbias;
};

AttnCpuRef cpu_attn_fwd_bwd(
    const std::vector<float>& qkv,
    const std::vector<float>* bias,
    const std::vector<float>& dout,
    int batch,
    int seq_len,
    int heads,
    int head_dim
) {
    const std::size_t b_s = static_cast<std::size_t>(batch);
    const std::size_t s_s = static_cast<std::size_t>(seq_len);
    const std::size_t h_s = static_cast<std::size_t>(heads);
    const std::size_t d_s = static_cast<std::size_t>(head_dim);
    const std::size_t w_s = h_s * d_s;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));

    AttnCpuRef ref;
    ref.out.assign(b_s * s_s * w_s, 0.0f);
    ref.lse.assign(b_s * h_s * s_s, 0.0f);
    ref.dqkv.assign(b_s * s_s * 3U * w_s, 0.0f);
    ref.dbias.assign(3U * w_s, 0.0f);

    std::vector<double> scores(s_s * s_s);
    std::vector<double> probs(s_s * s_s);
    std::vector<double> dp(s_s * s_s);
    std::vector<double> ds(s_s * s_s);

    auto qkv_idx = [&](std::size_t b, std::size_t s, std::size_t c, std::size_t h, std::size_t d) {
        return (((b * s_s + s) * 3U + c) * h_s + h) * d_s + d;
    };
    auto out_idx = [&](std::size_t b, std::size_t s, std::size_t h, std::size_t d) {
        return ((b * s_s + s) * h_s + h) * d_s + d;
    };
    auto get_qkv = [&](std::size_t b, std::size_t s, std::size_t c, std::size_t h, std::size_t d) {
        double v = static_cast<double>(qkv[qkv_idx(b, s, c, h, d)]);
        if (bias != nullptr) {
            v += static_cast<double>((*bias)[(c * h_s + h) * d_s + d]);
        }
        return v;
    };

    for (std::size_t b = 0; b < b_s; ++b) {
        for (std::size_t h = 0; h < h_s; ++h) {
            for (std::size_t i = 0; i < s_s; ++i) {
                double mx = -1e300;
                for (std::size_t j = 0; j < s_s; ++j) {
                    double dot = 0.0;
                    for (std::size_t d = 0; d < d_s; ++d) {
                        dot += get_qkv(b, i, 0U, h, d) * get_qkv(b, j, 1U, h, d);
                    }
                    const double sc = dot * scale;
                    scores[i * s_s + j] = sc;
                    mx = std::max(mx, sc);
                }
                double sum = 0.0;
                for (std::size_t j = 0; j < s_s; ++j) {
                    const double e = std::exp(scores[i * s_s + j] - mx);
                    probs[i * s_s + j] = e;
                    sum += e;
                }
                ref.lse[(b * h_s + h) * s_s + i] = static_cast<float>(mx + std::log(sum));
                const double inv_sum = 1.0 / sum;
                for (std::size_t j = 0; j < s_s; ++j) {
                    probs[i * s_s + j] *= inv_sum;
                }
                for (std::size_t d = 0; d < d_s; ++d) {
                    double acc = 0.0;
                    for (std::size_t j = 0; j < s_s; ++j) {
                        acc += probs[i * s_s + j] * get_qkv(b, j, 2U, h, d);
                    }
                    ref.out[out_idx(b, i, h, d)] = static_cast<float>(acc);
                }
            }

            for (std::size_t i = 0; i < s_s; ++i) {
                double dot_p_dp = 0.0;
                for (std::size_t j = 0; j < s_s; ++j) {
                    double v = 0.0;
                    for (std::size_t d = 0; d < d_s; ++d) {
                        v += static_cast<double>(dout[out_idx(b, i, h, d)]) *
                            get_qkv(b, j, 2U, h, d);
                    }
                    dp[i * s_s + j] = v;
                    dot_p_dp += probs[i * s_s + j] * v;
                }
                for (std::size_t j = 0; j < s_s; ++j) {
                    ds[i * s_s + j] = probs[i * s_s + j] * (dp[i * s_s + j] - dot_p_dp);
                }
            }

            for (std::size_t i = 0; i < s_s; ++i) {
                for (std::size_t d = 0; d < d_s; ++d) {
                    double dq = 0.0;
                    for (std::size_t j = 0; j < s_s; ++j) {
                        dq += ds[i * s_s + j] * get_qkv(b, j, 1U, h, d);
                    }
                    dq *= scale;
                    ref.dqkv[qkv_idx(b, i, 0U, h, d)] = static_cast<float>(dq);
                    ref.dbias[(0U * h_s + h) * d_s + d] += static_cast<float>(dq);
                }
            }
            for (std::size_t j = 0; j < s_s; ++j) {
                for (std::size_t d = 0; d < d_s; ++d) {
                    double dk = 0.0;
                    double dv = 0.0;
                    for (std::size_t i = 0; i < s_s; ++i) {
                        dk += ds[i * s_s + j] * get_qkv(b, i, 0U, h, d);
                        dv += probs[i * s_s + j] * static_cast<double>(dout[out_idx(b, i, h, d)]);
                    }
                    dk *= scale;
                    ref.dqkv[qkv_idx(b, j, 1U, h, d)] = static_cast<float>(dk);
                    ref.dqkv[qkv_idx(b, j, 2U, h, d)] = static_cast<float>(dv);
                    ref.dbias[(1U * h_s + h) * d_s + d] += static_cast<float>(dk);
                    ref.dbias[(2U * h_s + h) * d_s + d] += static_cast<float>(dv);
                }
            }
        }
    }
    return ref;
}

struct VecMetrics {
    double cosine = 0.0;
    float max_err = 0.0f;
};

VecMetrics compare_vecs(const std::vector<float>& got, const std::vector<float>& ref) {
    EXPECT_EQ(got.size(), ref.size());
    double dot = 0.0;
    double ng = 0.0;
    double nr = 0.0;
    float me = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
        EXPECT_TRUE(std::isfinite(got[i])) << "non-finite at " << i;
        EXPECT_TRUE(std::isfinite(ref[i])) << "non-finite ref at " << i;
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        dot += g * r;
        ng += g * g;
        nr += r * r;
        me = std::max(me, std::fabs(got[i] - ref[i]));
    }
    const double denom = std::sqrt(ng) * std::sqrt(nr);
    const double cos_sim = (denom > 0.0) ? (dot / denom) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);
    return {cos_sim, me};
}

float max_abs_vec(const std::vector<float>& v) {
    float m = 0.0f;
    for (float x : v) {
        EXPECT_TRUE(std::isfinite(x));
        m = std::max(m, std::fabs(x));
    }
    return m;
}

TEST(Attention, Fp32FwdAndBwdExact) {
    std::mt19937_64 rng(111ULL);
    constexpr int kS = 39;
    constexpr int kH = 4;
    constexpr int kD = 32;

    for (int b : {1, 4, 17}) {
        const std::size_t b_s = static_cast<std::size_t>(b);
        const auto qkv = make_rand(rng, b_s * kS * 3U * kH * kD, -1.2f, 1.2f);
        const auto dout = make_rand(rng, b_s * kS * kH * kD, -0.9f, 0.9f);
        const auto ref = cpu_attn_fwd_bwd(qkv, nullptr, dout, b, kS, kH, kD);

        ArenaPlanner p;
        const auto o_qkv = p.reserve<float>(qkv.size());
        const auto o_out = p.reserve<float>(ref.out.size());
        const auto o_lse = p.reserve<float>(ref.lse.size());
        const auto o_dout = p.reserve<float>(dout.size());
        const auto o_dqkv = p.reserve<float>(qkv.size());
        GpuArena arena(p.total_bytes());
        h2d(arena.at<float>(o_qkv), qkv);
        h2d(arena.at<float>(o_dout), dout);

        hydra3::kernels::launch_attn_fwd_qkv_fp32(
            arena.at<float>(o_qkv),
            arena.at<float>(o_out),
            arena.at<float>(o_lse),
            b,
            kS,
            kH,
            kD,
            nullptr
        );
        hydra3::kernels::launch_attn_bwd_qkv_fp32(
            arena.at<float>(o_qkv),
            arena.at<float>(o_dout),
            arena.at<float>(o_lse),
            arena.at<float>(o_dqkv),
            b,
            kS,
            kH,
            kD,
            nullptr
        );
        cuda_check(cudaDeviceSynchronize(), "fp32 attn sync");

        EXPECT_LT(compare_vecs(d2h(arena.at<float>(o_out), ref.out.size()), ref.out).max_err, 1e-4f)
            << "B=" << b;
        EXPECT_LT(compare_vecs(d2h(arena.at<float>(o_lse), ref.lse.size()), ref.lse).max_err, 1e-4f)
            << "B=" << b;
        EXPECT_LT(
            compare_vecs(d2h(arena.at<float>(o_dqkv), ref.dqkv.size()), ref.dqkv).max_err,
            1e-4f
        ) << "B="
          << b;
    }
}

TEST(Attention, Bf16FwdAndBwdWithBiasAndBiasGrad) {
    std::mt19937_64 rng(222ULL);
    constexpr int kS = 39;
    constexpr int kH = 4;
    constexpr int kD = 32;

    for (bool with_bias : {false, true}) {
        for (int b : {1, 7, 32, 64}) {
            const std::size_t b_s = static_cast<std::size_t>(b);
            const auto qkv_bf = to_bf16(make_rand(rng, b_s * kS * 3U * kH * kD, -1.0f, 1.0f));
            const auto bias_bf = to_bf16(make_rand(rng, 3U * kH * kD, -0.4f, 0.4f));
            const auto dout_bf = to_bf16(make_rand(rng, b_s * kS * kH * kD, -0.8f, 0.8f));
            const auto qkv_f = from_bf16(qkv_bf);
            const auto bias_f = from_bf16(bias_bf);
            const auto dout_f = from_bf16(dout_bf);
            const auto ref =
                cpu_attn_fwd_bwd(qkv_f, with_bias ? &bias_f : nullptr, dout_f, b, kS, kH, kD);

            ArenaPlanner p;
            const auto o_qkv = p.reserve<__nv_bfloat16>(qkv_bf.size());
            const auto o_bias = p.reserve<__nv_bfloat16>(bias_bf.size());
            const auto o_out = p.reserve<__nv_bfloat16>(ref.out.size());
            const auto o_lse = p.reserve<float>(ref.lse.size());
            const auto o_dout = p.reserve<__nv_bfloat16>(dout_bf.size());
            const auto o_dqkv = p.reserve<__nv_bfloat16>(qkv_bf.size());
            const auto o_dbias = p.reserve<float>(bias_bf.size());
            GpuArena arena(p.total_bytes());
            arena.zero_async(nullptr);

            h2d(arena.at<__nv_bfloat16>(o_qkv), qkv_bf);
            h2d(arena.at<__nv_bfloat16>(o_bias), bias_bf);
            h2d(arena.at<__nv_bfloat16>(o_dout), dout_bf);

            const __nv_bfloat16* d_bias = with_bias ? arena.at<__nv_bfloat16>(o_bias) : nullptr;
            hydra3::kernels::launch_attn_fwd_qkv_bf16(
                arena.at<__nv_bfloat16>(o_qkv),
                arena.at<__nv_bfloat16>(o_out),
                arena.at<float>(o_lse),
                b,
                kS,
                kH,
                kD,
                nullptr,
                d_bias
            );
            hydra3::kernels::launch_attn_bwd_qkv_bf16(
                arena.at<__nv_bfloat16>(o_qkv),
                arena.at<__nv_bfloat16>(o_dout),
                arena.at<float>(o_lse),
                arena.at<__nv_bfloat16>(o_dqkv),
                b,
                kS,
                kH,
                kD,
                nullptr,
                with_bias ? arena.at<float>(o_dbias) : nullptr,
                d_bias
            );
            cuda_check(cudaDeviceSynchronize(), "bf16 attn sync");

            const auto got_out = from_bf16(d2h(arena.at<__nv_bfloat16>(o_out), ref.out.size()));
            const auto got_lse = d2h(arena.at<float>(o_lse), ref.lse.size());
            const auto got_dqkv = from_bf16(d2h(arena.at<__nv_bfloat16>(o_dqkv), ref.dqkv.size()));
            EXPECT_GE(compare_vecs(got_out, ref.out).cosine, 0.9999);
            EXPECT_LE(compare_vecs(got_out, ref.out).max_err, 2e-2f);
            EXPECT_LE(compare_vecs(got_lse, ref.lse).max_err, 5e-3f);
            EXPECT_GE(compare_vecs(got_dqkv, ref.dqkv).cosine, 0.9995);
            EXPECT_LE(compare_vecs(got_dqkv, ref.dqkv).max_err, 2e-2f);
            if (with_bias) {
                const auto got_db = d2h(arena.at<float>(o_dbias), ref.dbias.size());
                EXPECT_GE(compare_vecs(got_db, ref.dbias).cosine, 0.9999);
                EXPECT_LE(
                    compare_vecs(got_db, ref.dbias).max_err,
                    0.05f + 2e-3f * max_abs_vec(ref.dbias)
                );
            }
        }
    }
}

TEST(Attention, Bf16ToFp8FwdAndBwd) {
    std::mt19937_64 rng(333ULL);
    constexpr int kS = 39;
    constexpr int kH = 4;
    constexpr int kD = 32;
    const float s_out = 0.125f;
    const float s_dqkv = 0.25f;

    for (bool with_bias : {false, true}) {
        for (int b : {1, 7, 32}) {
            const std::size_t b_s = static_cast<std::size_t>(b);
            const auto qkv_bf = to_bf16(make_rand(rng, b_s * kS * 3U * kH * kD, -1.0f, 1.0f));
            const auto bias_bf = to_bf16(make_rand(rng, 3U * kH * kD, -0.3f, 0.3f));
            const auto dout_bf = to_bf16(make_rand(rng, b_s * kS * kH * kD, -0.8f, 0.8f));
            const auto qkv_f = from_bf16(qkv_bf);
            const auto bias_f = from_bf16(bias_bf);
            const auto dout_f = from_bf16(dout_bf);
            const auto ref =
                cpu_attn_fwd_bwd(qkv_f, with_bias ? &bias_f : nullptr, dout_f, b, kS, kH, kD);

            ArenaPlanner p;
            const auto o_qkv = p.reserve<__nv_bfloat16>(qkv_bf.size());
            const auto o_bias = p.reserve<__nv_bfloat16>(bias_bf.size());
            const auto o_out8 = p.reserve<std::uint8_t>(ref.out.size());
            const auto o_lse = p.reserve<float>(ref.lse.size());
            const auto o_dout = p.reserve<__nv_bfloat16>(dout_bf.size());
            const auto o_dqkv8 = p.reserve<std::uint8_t>(ref.dqkv.size());
            const auto o_dbias = p.reserve<float>(bias_bf.size());
            const auto o_inv_out = p.reserve<float>(1U);
            const auto o_inv_dqkv = p.reserve<float>(1U);
            const auto o_amax_out = p.reserve<std::uint32_t>(1U);
            const auto o_amax_dqkv = p.reserve<std::uint32_t>(1U);
            GpuArena arena(p.total_bytes());
            arena.zero_async(nullptr);

            h2d(arena.at<__nv_bfloat16>(o_qkv), qkv_bf);
            h2d(arena.at<__nv_bfloat16>(o_bias), bias_bf);
            h2d(arena.at<__nv_bfloat16>(o_dout), dout_bf);
            h2d(arena.at<float>(o_inv_out), std::vector<float>{1.0f / s_out});
            h2d(arena.at<float>(o_inv_dqkv), std::vector<float>{1.0f / s_dqkv});

            const __nv_bfloat16* d_bias = with_bias ? arena.at<__nv_bfloat16>(o_bias) : nullptr;
            hydra3::kernels::launch_attn_fwd_qkv_bf16_to_fp8_e4m3(
                arena.at<__nv_bfloat16>(o_qkv),
                arena.at<std::uint8_t>(o_out8),
                arena.at<float>(o_lse),
                arena.at<float>(o_inv_out),
                arena.at<std::uint32_t>(o_amax_out),
                b,
                kS,
                kH,
                kD,
                nullptr,
                d_bias
            );
            hydra3::kernels::launch_attn_bwd_qkv_bf16_to_fp8_e5m2(
                arena.at<__nv_bfloat16>(o_qkv),
                arena.at<__nv_bfloat16>(o_dout),
                arena.at<float>(o_lse),
                arena.at<std::uint8_t>(o_dqkv8),
                arena.at<float>(o_inv_dqkv),
                arena.at<std::uint32_t>(o_amax_dqkv),
                b,
                kS,
                kH,
                kD,
                nullptr,
                with_bias ? arena.at<float>(o_dbias) : nullptr,
                d_bias
            );
            cuda_check(cudaDeviceSynchronize(), "bf16_to_fp8 attn sync");

            const auto got_out =
                dequant_e4m3(d2h(arena.at<std::uint8_t>(o_out8), ref.out.size()), s_out);
            const auto got_dqkv =
                dequant_e5m2(d2h(arena.at<std::uint8_t>(o_dqkv8), ref.dqkv.size()), s_dqkv);
            EXPECT_GE(compare_vecs(got_out, ref.out).cosine, 0.995);
            EXPECT_GE(compare_vecs(got_dqkv, ref.dqkv).cosine, 0.995);
            const float amax_o = u32_bits_to_f32(d2h(arena.at<std::uint32_t>(o_amax_out), 1U)[0]);
            const float amax_d = u32_bits_to_f32(d2h(arena.at<std::uint32_t>(o_amax_dqkv), 1U)[0]);
            EXPECT_NEAR(amax_o, max_abs_vec(ref.out), 2e-2f);
            EXPECT_NEAR(amax_d, max_abs_vec(ref.dqkv), 2e-2f);
            if (with_bias) {
                const auto got_db = d2h(arena.at<float>(o_dbias), ref.dbias.size());
                EXPECT_GE(compare_vecs(got_db, ref.dbias).cosine, 0.9999);
            }
        }
    }
}

TEST(Attention, Fp8Mxfp8FwdAndBwd) {
    if (!hydra3::kernels::mxfp8_fused_gemm_available()) {
        GTEST_SKIP() << "sm_120a MXFP8 attention requires Blackwell sm_120a";
    }
    std::mt19937_64 rng(444ULL);
    constexpr int kS = 39;
    constexpr int kH = 4;
    constexpr int kD = 32;
    const float s_qkv = 0.25f;
    const float s_out = 0.125f;
    const float s_dqkv = 0.25f;

    for (bool with_dbias : {true, false}) {
        for (int b : {1, 7, 32, 64, 128}) {
            if (!with_dbias && b > 32) {
                continue;
            }
            const std::size_t b_s = static_cast<std::size_t>(b);
            const auto qkv_q =
                quant_e4m3(make_rand(rng, b_s * kS * 3U * kH * kD, -1.5f, 1.5f), s_qkv);
            const auto dout_bf = to_bf16(make_rand(rng, b_s * kS * kH * kD, -1.0f, 1.0f));
            const auto qkv_dq = dequant_e4m3(qkv_q, s_qkv);
            const auto dout_f = from_bf16(dout_bf);
            const auto ref = cpu_attn_fwd_bwd(qkv_dq, nullptr, dout_f, b, kS, kH, kD);

            ArenaPlanner p;
            const auto o_qkv = p.reserve<std::uint8_t>(qkv_q.size());
            const auto o_out = p.reserve<std::uint8_t>(ref.out.size());
            const auto o_lse = p.reserve<float>(ref.lse.size());
            const auto o_dout = p.reserve<__nv_bfloat16>(dout_bf.size());
            const auto o_dqkv = p.reserve<std::uint8_t>(qkv_q.size());
            const auto o_dbias = p.reserve<float>(3U * kH * kD);
            const auto o_sqkv = p.reserve<float>(1U);
            const auto o_inv_out = p.reserve<float>(1U);
            const auto o_inv_dqkv = p.reserve<float>(1U);
            const auto o_amax_out = p.reserve<std::uint32_t>(1U);
            const auto o_amax_dqkv = p.reserve<std::uint32_t>(1U);
            GpuArena arena(p.total_bytes());
            arena.zero_async(nullptr);

            h2d(arena.at<std::uint8_t>(o_qkv), qkv_q);
            h2d(arena.at<__nv_bfloat16>(o_dout), dout_bf);
            h2d(arena.at<float>(o_sqkv), std::vector<float>{s_qkv});
            h2d(arena.at<float>(o_inv_out), std::vector<float>{1.0f / s_out});
            h2d(arena.at<float>(o_inv_dqkv), std::vector<float>{1.0f / s_dqkv});

            hydra3::kernels::launch_attn_fwd_qkv_fp8_e4m3_to_fp8_e4m3(
                arena.at<std::uint8_t>(o_qkv),
                arena.at<float>(o_sqkv),
                arena.at<std::uint8_t>(o_out),
                arena.at<float>(o_lse),
                arena.at<float>(o_inv_out),
                arena.at<std::uint32_t>(o_amax_out),
                b,
                kS,
                kH,
                kD,
                nullptr
            );
            hydra3::kernels::launch_attn_bwd_qkv_fp8_e4m3_to_fp8_e5m2(
                arena.at<std::uint8_t>(o_qkv),
                arena.at<float>(o_sqkv),
                arena.at<__nv_bfloat16>(o_dout),
                arena.at<float>(o_lse),
                arena.at<std::uint8_t>(o_dqkv),
                arena.at<float>(o_inv_dqkv),
                arena.at<std::uint32_t>(o_amax_dqkv),
                b,
                kS,
                kH,
                kD,
                nullptr,
                with_dbias ? arena.at<float>(o_dbias) : nullptr
            );
            cuda_check(cudaDeviceSynchronize(), "fp8 mxfp8 attn sync");

            const auto got_out =
                dequant_e4m3(d2h(arena.at<std::uint8_t>(o_out), ref.out.size()), s_out);
            const auto got_lse = d2h(arena.at<float>(o_lse), ref.lse.size());
            const auto got_dqkv =
                dequant_e5m2(d2h(arena.at<std::uint8_t>(o_dqkv), ref.dqkv.size()), s_dqkv);
            EXPECT_GE(compare_vecs(got_out, ref.out).cosine, 0.995) << "B=" << b;
            EXPECT_LE(compare_vecs(got_lse, ref.lse).max_err, 2e-2f) << "B=" << b;
            EXPECT_GE(compare_vecs(got_dqkv, ref.dqkv).cosine, 0.995) << "B=" << b;
            if (with_dbias) {
                const auto got_db = d2h(arena.at<float>(o_dbias), ref.dbias.size());
                EXPECT_GE(compare_vecs(got_db, ref.dbias).cosine, 0.995) << "B=" << b;
            }
        }
    }
}

TEST(Attention, SoftmaxExtremeLogitsStability) {
    constexpr int kB = 2;
    constexpr int kS = 39;
    constexpr int kH = 4;
    constexpr int kD = 32;
    std::mt19937_64 rng(555ULL);
    std::vector<float> qkv_f(static_cast<std::size_t>(kB) * kS * 3U * kH * kD, 0.0f);
    for (int b = 0; b < kB; ++b) {
        for (int s = 0; s < kS; ++s) {
            for (int h = 0; h < kH; ++h) {
                const float sign_k = ((s % 3) == 0) ? 1.0f : -1.0f;
                for (int d = 0; d < kD; ++d) {
                    const std::size_t q_i =
                        (((static_cast<std::size_t>(b) * kS + static_cast<std::size_t>(s)) * 3U +
                          0U) *
                             kH +
                         static_cast<std::size_t>(h)) *
                            kD +
                        static_cast<std::size_t>(d);
                    const std::size_t k_i = q_i + kH * kD;
                    const std::size_t v_i = k_i + kH * kD;
                    qkv_f[q_i] = 2.5f;
                    qkv_f[k_i] = sign_k * 2.5f;
                    qkv_f[v_i] = 0.25f * static_cast<float>((s % 5) - 2);
                }
            }
        }
    }
    const auto dout_f = make_rand(rng, static_cast<std::size_t>(kB) * kS * kH * kD, -0.5f, 0.5f);
    const auto qkv_bf = to_bf16(qkv_f);
    const auto dout_bf = to_bf16(dout_f);
    const auto ref = cpu_attn_fwd_bwd(qkv_f, nullptr, from_bf16(dout_bf), kB, kS, kH, kD);

    ArenaPlanner p;
    const auto o_qkv_bf = p.reserve<__nv_bfloat16>(qkv_bf.size());
    const auto o_out_bf = p.reserve<__nv_bfloat16>(ref.out.size());
    const auto o_lse = p.reserve<float>(ref.lse.size());
    const auto o_dout_bf = p.reserve<__nv_bfloat16>(dout_bf.size());
    const auto o_dqkv_bf = p.reserve<__nv_bfloat16>(qkv_bf.size());
    const auto o_qkv_fp8 = p.reserve<std::uint8_t>(qkv_bf.size());
    const auto o_out_fp8 = p.reserve<std::uint8_t>(ref.out.size());
    const auto o_dqkv_fp8 = p.reserve<std::uint8_t>(qkv_bf.size());
    const auto o_s1 = p.reserve<float>(1U);
    const auto o_amax = p.reserve<std::uint32_t>(1U);
    GpuArena arena(p.total_bytes());
    arena.zero_async(nullptr);

    h2d(arena.at<__nv_bfloat16>(o_qkv_bf), qkv_bf);
    h2d(arena.at<__nv_bfloat16>(o_dout_bf), dout_bf);
    h2d(arena.at<float>(o_s1), std::vector<float>{1.0f});

    hydra3::kernels::launch_attn_fwd_qkv_bf16(
        arena.at<__nv_bfloat16>(o_qkv_bf),
        arena.at<__nv_bfloat16>(o_out_bf),
        arena.at<float>(o_lse),
        kB,
        kS,
        kH,
        kD,
        nullptr
    );
    hydra3::kernels::launch_attn_bwd_qkv_bf16(
        arena.at<__nv_bfloat16>(o_qkv_bf),
        arena.at<__nv_bfloat16>(o_dout_bf),
        arena.at<float>(o_lse),
        arena.at<__nv_bfloat16>(o_dqkv_bf),
        kB,
        kS,
        kH,
        kD,
        nullptr
    );
    cuda_check(cudaDeviceSynchronize(), "extreme bf16 sync");

    const auto bf_out = from_bf16(d2h(arena.at<__nv_bfloat16>(o_out_bf), ref.out.size()));
    const auto bf_lse = d2h(arena.at<float>(o_lse), ref.lse.size());
    const auto bf_dqkv = from_bf16(d2h(arena.at<__nv_bfloat16>(o_dqkv_bf), ref.dqkv.size()));
    EXPECT_GE(compare_vecs(bf_out, ref.out).cosine, 0.999);
    EXPECT_LE(compare_vecs(bf_lse, ref.lse).max_err, 5e-2f);
    EXPECT_GE(compare_vecs(bf_dqkv, ref.dqkv).cosine, 0.99);

    if (hydra3::kernels::mxfp8_fused_gemm_available()) {
        const auto qkv_q = quant_e4m3(qkv_f, 1.0f);
        h2d(arena.at<std::uint8_t>(o_qkv_fp8), qkv_q);
        arena.zero_async(nullptr);
        h2d(arena.at<__nv_bfloat16>(o_dout_bf), dout_bf);
        h2d(arena.at<std::uint8_t>(o_qkv_fp8), qkv_q);
        h2d(arena.at<float>(o_s1), std::vector<float>{1.0f});

        hydra3::kernels::launch_attn_fwd_qkv_fp8_e4m3_to_fp8_e4m3(
            arena.at<std::uint8_t>(o_qkv_fp8),
            arena.at<float>(o_s1),
            arena.at<std::uint8_t>(o_out_fp8),
            arena.at<float>(o_lse),
            arena.at<float>(o_s1),
            arena.at<std::uint32_t>(o_amax),
            kB,
            kS,
            kH,
            kD,
            nullptr
        );
        hydra3::kernels::launch_attn_bwd_qkv_fp8_e4m3_to_fp8_e5m2(
            arena.at<std::uint8_t>(o_qkv_fp8),
            arena.at<float>(o_s1),
            arena.at<__nv_bfloat16>(o_dout_bf),
            arena.at<float>(o_lse),
            arena.at<std::uint8_t>(o_dqkv_fp8),
            arena.at<float>(o_s1),
            arena.at<std::uint32_t>(o_amax),
            kB,
            kS,
            kH,
            kD,
            nullptr
        );
        cuda_check(cudaDeviceSynchronize(), "extreme fp8 sync");

        const auto fp8_out =
            dequant_e4m3(d2h(arena.at<std::uint8_t>(o_out_fp8), ref.out.size()), 1.0f);
        const auto fp8_lse = d2h(arena.at<float>(o_lse), ref.lse.size());
        const auto fp8_dqkv =
            dequant_e5m2(d2h(arena.at<std::uint8_t>(o_dqkv_fp8), ref.dqkv.size()), 1.0f);
        EXPECT_GE(compare_vecs(fp8_out, ref.out).cosine, 0.995);
        EXPECT_LE(compare_vecs(fp8_lse, ref.lse).max_err, 0.15f);
        for (float v : fp8_dqkv) {
            EXPECT_TRUE(std::isfinite(v));
        }
    }
}

TEST(Attention, SelectedQueriesBf16) {
    std::mt19937_64 rng(666ULL);
    constexpr int kSq = 16;
    constexpr int kSkv = 39;
    constexpr int kH = 4;
    constexpr int kD = 32;

    for (int b : {1, 7, 16}) {
        const std::size_t b_s = static_cast<std::size_t>(b);
        const auto qkv_bf = to_bf16(make_rand(rng, b_s * kSkv * 3U * kH * kD, -1.0f, 1.0f));
        std::uniform_int_distribution<int> idx_dist(0, kSkv - 1);
        std::vector<std::uint8_t> q_idx(b_s * kSq);
        for (std::uint8_t& v : q_idx) {
            v = static_cast<std::uint8_t>(idx_dist(rng));
        }

        ArenaPlanner p;
        const auto o_qkv = p.reserve<__nv_bfloat16>(qkv_bf.size());
        const auto o_idx = p.reserve<std::uint8_t>(q_idx.size());
        const auto o_full = p.reserve<__nv_bfloat16>(b_s * kSkv * kH * kD);
        const auto o_sel = p.reserve<__nv_bfloat16>(b_s * kSq * kH * kD);
        GpuArena arena(p.total_bytes());

        h2d(arena.at<__nv_bfloat16>(o_qkv), qkv_bf);
        h2d(arena.at<std::uint8_t>(o_idx), q_idx);

        hydra3::kernels::launch_attn_fwd_qkv_bf16(
            arena.at<__nv_bfloat16>(o_qkv),
            arena.at<__nv_bfloat16>(o_full),
            nullptr,
            b,
            kSkv,
            kH,
            kD,
            nullptr
        );
        hydra3::kernels::launch_attn_fwd_qkv_selected_bf16(
            arena.at<__nv_bfloat16>(o_qkv),
            arena.at<std::uint8_t>(o_idx),
            arena.at<__nv_bfloat16>(o_sel),
            b,
            kSq,
            kSkv,
            kH,
            kD,
            nullptr
        );
        cuda_check(cudaDeviceSynchronize(), "selected attn sync");

        const auto full_f = from_bf16(d2h(arena.at<__nv_bfloat16>(o_full), b_s * kSkv * kH * kD));
        const auto sel_f = from_bf16(d2h(arena.at<__nv_bfloat16>(o_sel), b_s * kSq * kH * kD));
        std::vector<float> gathered(sel_f.size());
        for (int bi = 0; bi < b; ++bi) {
            for (int qi = 0; qi < kSq; ++qi) {
                const int src_s = static_cast<int>(
                    q_idx[static_cast<std::size_t>(bi) * kSq + static_cast<std::size_t>(qi)]
                );
                for (int hd = 0; hd < kH * kD; ++hd) {
                    const std::size_t dst_i =
                        (static_cast<std::size_t>(bi) * kSq + static_cast<std::size_t>(qi)) *
                            (kH * kD) +
                        static_cast<std::size_t>(hd);
                    const std::size_t src_i =
                        (static_cast<std::size_t>(bi) * kSkv + static_cast<std::size_t>(src_s)) *
                            (kH * kD) +
                        static_cast<std::size_t>(hd);
                    gathered[dst_i] = full_f[src_i];
                }
            }
        }
        const auto m = compare_vecs(sel_f, gathered);
        EXPECT_GE(m.cosine, 0.99999);
        EXPECT_LE(m.max_err, 1e-3f);
    }
}

}  // namespace
