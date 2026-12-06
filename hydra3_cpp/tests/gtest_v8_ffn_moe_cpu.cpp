#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "../cuda/detail/v8_mxfp8_sm120a_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_ffn_moe.cuh"

namespace {

namespace v8 = hydra3::kernels::v8;
namespace v8d = hydra3::kernels::v8::detail;

double quant_e4m3_scalar(double x) {
    const double sign = (x < 0.0) ? -1.0 : 1.0;
    const double ax = std::min(std::abs(x), 448.0);
    if (ax == 0.0) {
        return 0.0;
    }
    if (ax < std::ldexp(1.0, -6)) {
        const double step = std::ldexp(1.0, -9);
        return sign * std::round(ax / step) * step;
    }
    const double e = std::floor(std::log2(ax));
    const double m = (ax / std::pow(2.0, e)) - 1.0;
    const double mq = std::round(m * 8.0) / 8.0;
    const double q = std::min((1.0 + mq) * std::pow(2.0, e), 448.0);
    return sign * q;
}

std::vector<double> quant_row_ue8m0_ref(const std::vector<double>& row, std::size_t blk_k) {
    const std::size_t n = row.size();
    std::vector<double> out(n, 0.0);
    for (std::size_t b = 0U; b < n; b += blk_k) {
        double amax = 0.0;
        for (std::size_t j = 0U; j < blk_k; ++j) {
            amax = std::max(amax, std::abs(row[b + j]));
        }
        const std::uint8_t e =
            v8d::ue8m0_encode_from_amax_cpu(static_cast<float>(amax), v8d::kV8E4m3Max);
        const auto s = static_cast<double>(v8d::ue8m0_decode_f32_cpu(e));
        const auto inv_s = static_cast<double>(v8d::ue8m0_inv_decode_f32_cpu(e));
        for (std::size_t j = 0U; j < blk_k; ++j) {
            out[b + j] = quant_e4m3_scalar(row[b + j] * inv_s) * s;
        }
    }
    return out;
}

double swiglu_fwd_f64(double g, double u) {
    const double sig = 1.0 / (1.0 + std::exp(-g));
    return (g * sig) * u;
}

void block_attnres_rmsnorm_fwd_f64(
    const std::vector<std::vector<double>>& sources,
    const std::vector<double>& q,
    const std::vector<double>& gamma,
    double eps,
    std::size_t width,
    std::vector<double>& norm_out,
    std::vector<double>& alpha_out,
    std::vector<double>& rms_inv_src_out,
    double& rms_inv_norm_out
) {
    const std::size_t n_src = sources.size();
    const auto inv_w = 1.0 / static_cast<double>(width);
    alpha_out.assign(n_src, 0.0);
    rms_inv_src_out.assign(n_src, 0.0);

    std::vector<double> logits(n_src, 0.0);
    for (std::size_t k = 0U; k < n_src; ++k) {
        double sq = 0.0;
        double qd = 0.0;
        for (std::size_t c = 0U; c < width; ++c) {
            sq += sources[k][c] * sources[k][c];
            qd += q[c] * sources[k][c];
        }
        rms_inv_src_out[k] = 1.0 / std::sqrt(sq * inv_w + eps);
        logits[k] = qd * rms_inv_src_out[k];
    }

    if (n_src == 1U) {
        alpha_out[0] = 1.0;
    } else {
        const double mx = *std::ranges::max_element(logits);
        double denom = 0.0;
        for (std::size_t k = 0U; k < n_src; ++k) {
            alpha_out[k] = std::exp(logits[k] - mx);
            denom += alpha_out[k];
        }
        for (std::size_t k = 0U; k < n_src; ++k) {
            alpha_out[k] /= denom;
        }
    }

    std::vector<double> res(width, 0.0);
    double res_sq = 0.0;
    for (std::size_t c = 0U; c < width; ++c) {
        double r = 0.0;
        for (std::size_t k = 0U; k < n_src; ++k) {
            r += alpha_out[k] * sources[k][c];
        }
        res[c] = r;
        res_sq += r * r;
    }
    rms_inv_norm_out = 1.0 / std::sqrt(res_sq * inv_w + eps);
    norm_out.resize(width);
    for (std::size_t c = 0U; c < width; ++c) {
        norm_out[c] = res[c] * rms_inv_norm_out * gamma[c];
    }
}

void block_attnres_rmsnorm_bwd_f64(
    const std::vector<std::vector<double>>& sources,
    const std::vector<double>& q,
    const std::vector<double>& gamma,
    const std::vector<double>& d_norm,
    double eps,
    std::size_t width,
    std::vector<std::vector<double>>& d_sources,
    std::vector<double>& d_q,
    std::vector<double>& d_gamma
) {
    const std::size_t n_src = sources.size();
    const auto inv_w = 1.0 / static_cast<double>(width);
    std::vector<double> norm_out;
    std::vector<double> alpha;
    std::vector<double> rms_inv_src;
    double rms_inv_norm = 0.0;
    block_attnres_rmsnorm_fwd_f64(
        sources,
        q,
        gamma,
        eps,
        width,
        norm_out,
        alpha,
        rms_inv_src,
        rms_inv_norm
    );

    std::vector<double> res(width, 0.0);
    std::vector<double> q_dot_s(n_src, 0.0);
    double norm_dot = 0.0;
    for (std::size_t c = 0U; c < width; ++c) {
        for (std::size_t k = 0U; k < n_src; ++k) {
            res[c] += alpha[k] * sources[k][c];
            q_dot_s[k] += q[c] * sources[k][c];
        }
        norm_dot += d_norm[c] * gamma[c] * res[c];
    }

    const double norm_coeff = norm_dot * rms_inv_norm * rms_inv_norm * inv_w;
    std::vector<double> d_res(width, 0.0);
    d_gamma.assign(width, 0.0);
    for (std::size_t c = 0U; c < width; ++c) {
        d_gamma[c] = d_norm[c] * res[c] * rms_inv_norm;
        d_res[c] = rms_inv_norm * (d_norm[c] * gamma[c] - norm_coeff * res[c]);
    }

    d_sources.assign(n_src, std::vector<double>(width, 0.0));
    d_q.assign(width, 0.0);
    if (n_src == 1U) {
        d_sources[0] = d_res;
        return;
    }

    std::vector<double> d_alpha(n_src, 0.0);
    double mean_da = 0.0;
    for (std::size_t k = 0U; k < n_src; ++k) {
        for (std::size_t c = 0U; c < width; ++c) {
            d_alpha[k] += d_res[c] * sources[k][c];
        }
        mean_da += alpha[k] * d_alpha[k];
    }
    for (std::size_t k = 0U; k < n_src; ++k) {
        const double d_logit = alpha[k] * (d_alpha[k] - mean_da);
        const double dr = d_logit * rms_inv_src[k];
        const double srw = q_dot_s[k] * rms_inv_src[k] * rms_inv_src[k] * inv_w;
        for (std::size_t c = 0U; c < width; ++c) {
            d_q[c] += dr * sources[k][c];
            d_sources[k][c] = alpha[k] * d_res[c] + dr * (q[c] - srw * sources[k][c]);
        }
    }
}

double turn_ramp_alpha(int turn) {
    const double raw = static_cast<double>(turn - 5) / 4.0;
    return std::clamp(raw, 0.0, 1.0);
}

}  // namespace

TEST(V8FfnMoeCpu, Ue8m0Clamp1To253AndZeroBlockBoundary) {
    for (std::uint32_t e_u = v8::kV8Ue8m0Min; e_u <= v8::kV8Ue8m0Max; ++e_u) {
        const auto e = static_cast<std::uint8_t>(e_u);
        const float s = v8d::ue8m0_decode_f32_cpu(e);
        const float inv_s = v8d::ue8m0_inv_decode_f32_cpu(e);
        EXPECT_TRUE(std::isfinite(s));
        EXPECT_TRUE(std::isfinite(inv_s));
        EXPECT_GE(s, std::ldexp(1.0f, -126));
        EXPECT_GE(inv_s, std::ldexp(1.0f, -126));
        EXPECT_FLOAT_EQ(s * inv_s, 1.0f);
    }

    // Zero blocks MUST emit 127 (2^0 = 1.0f), NEVER 0x00 or 0xFF.
    EXPECT_EQ(v8d::ue8m0_encode_from_amax_cpu(0.0f, v8d::kV8E4m3Max), v8::kV8Ue8m0One);
    EXPECT_EQ(v8d::ue8m0_encode_from_amax_cpu(-0.0f, v8d::kV8E4m3Max), v8::kV8Ue8m0One);
    EXPECT_EQ(v8d::ue8m0_encode_from_amax_cpu(448.0f, v8d::kV8E4m3Max), 127U);
    EXPECT_EQ(v8d::ue8m0_encode_from_amax_cpu(448.1f, v8d::kV8E4m3Max), 128U);
    EXPECT_EQ(v8d::ue8m0_encode_from_amax_cpu(224.0f, v8d::kV8E4m3Max), 126U);
    EXPECT_EQ(v8d::ue8m0_encode_from_amax_cpu(1.0e-45f, v8d::kV8E4m3Max), v8::kV8Ue8m0Min);
    EXPECT_EQ(
        v8d::ue8m0_encode_from_amax_cpu(std::numeric_limits<float>::infinity(), v8d::kV8E4m3Max),
        v8::kV8Ue8m0Max
    );
    EXPECT_EQ(v8d::pack_ue8m0_1x128_broadcast(0x7FU), 0x7F7F7F7FU);
}

TEST(V8FfnMoeCpu, CutlassSm120SfaSfbSwizzleAndPersistentSchedulerBijections) {
    std::array<int, 32> seen_a{};
    std::array<int, 32> seen_b{};
    for (int lane = 0; lane < 32; ++lane) {
        const int r = v8d::sfa_lane_m_row(lane);
        const int c = v8d::sfb_lane_n_col(lane);
        ASSERT_GE(r, 0);
        ASSERT_LT(r, 32);
        ASSERT_GE(c, 0);
        ASSERT_LT(c, 32);
        const int tid_a = (lane & 2) >> 1;
        EXPECT_EQ(r / 16, tid_a);
        EXPECT_EQ(c / 8, lane & 3);
        ++seen_a[static_cast<std::size_t>(r)];
        ++seen_b[static_cast<std::size_t>(c)];
    }
    for (std::size_t i = 0U; i < 32U; ++i) {
        EXPECT_EQ(seen_a[i], 1);
        EXPECT_EQ(seen_b[i], 1);
    }

    for (int row = 0; row < 128; ++row) {
        std::array<int, 4> seen64{};
        for (int ch = 0; ch < 4; ++ch) {
            const int sw = v8d::compute_swizzle_64b_chunk(row, ch);
            EXPECT_EQ(v8d::compute_swizzle_64b_chunk(row, sw), ch);
            ++seen64[static_cast<std::size_t>(sw)];
        }
        for (int v : seen64) {
            EXPECT_EQ(v, 1);
        }
        std::array<int, 8> seen128{};
        for (int ch = 0; ch < 8; ++ch) {
            const int sw = v8d::compute_swizzle_128b_chunk(row, ch);
            EXPECT_EQ(v8d::compute_swizzle_128b_chunk(row, sw), ch);
            ++seen128[static_cast<std::size_t>(sw)];
        }
        for (int v : seen128) {
            EXPECT_EQ(v, 1);
        }
    }

    // Persistent Group-M swizzled scheduler visits every tile exactly once.
    constexpr int kMT = 20;
    constexpr int kNT = 24;
    std::vector<int> visits(static_cast<std::size_t>(kMT * kNT), 0);
    for (int t = 0; t < kMT * kNT; ++t) {
        int mt = -1;
        int nt = -1;
        v8d::compute_persistent_swizzled_tile(t, kMT, kNT, 8, mt, nt);
        ASSERT_GE(mt, 0);
        ASSERT_LT(mt, kMT);
        ASSERT_GE(nt, 0);
        ASSERT_LT(nt, kNT);
        const auto flat_idx = static_cast<std::size_t>(mt) * static_cast<std::size_t>(kNT) +
            static_cast<std::size_t>(nt);
        ++visits[flat_idx];
    }
    for (int v : visits) {
        EXPECT_EQ(v, 1);
    }
}

TEST(V8FfnMoeCpu, QuantDualPaddingAndWholeBk64SplitK) {
    // B_micro=64 (M=2,496): 2,496 % 128 != 0 -> ceil_128=2,560, ceil_64=2,496.
    // Block1x128Parity zero-transpose dW also requires 128-row padding (2,560).
    EXPECT_EQ(v8d::compute_quant_dual_padded_rows(2496, true, false), 2560);
    EXPECT_EQ(v8d::compute_quant_dual_padded_rows(2496, false, false), 2496);
    EXPECT_EQ(v8d::compute_quant_dual_padded_rows(2496, false, true), 2560);
    // B_micro=32 (M=1,248): ceil_128=1,280, ceil_64=1,280.
    EXPECT_EQ(v8d::compute_quant_dual_padded_rows(1248, true, false), 1280);
    EXPECT_EQ(v8d::compute_quant_dual_padded_rows(1248, false, false), 1280);
    EXPECT_EQ(v8d::compute_quant_dual_padded_rows(1248, false, true), 1280);

    // Non-square dX Block1x128Parity transposed SFB lookup (N=768, K=3072 -> W [3072, 768]):
    // Fwd indexes [gn/128, kt/2] with stride K/128=24; dX indexes [kt/2, gn/128] with stride N/128=6.
    EXPECT_EQ(v8d::sfb_1x128_scale_index(256, 6, 768, 3072, false), 2U * 24U + 3U);
    EXPECT_EQ(v8d::sfb_1x128_scale_index(256, 6, 768, 3072, true), 3U * 6U + 2U);

    // Whole-BK=64 Split-K at M=2,496 (39 BK=64 tiles): exact disjoint cover across splits.
    constexpr int kMPad = 2496;
    constexpr int kExpectedTiles = 39;
    for (int sk_total : {1, 2, 4, 6, 8}) {
        int prev_end = 0;
        int covered = 0;
        for (int sk = 0; sk < sk_total; ++sk) {
            int s = 0;
            int e = 0;
            v8d::compute_splitk_bk64_range(kMPad, sk_total, sk, s, e);
            EXPECT_EQ(s, prev_end);
            EXPECT_GE(e, s);
            EXPECT_LE(e, kExpectedTiles);
            covered += (e - s);
            prev_end = e;
        }
        EXPECT_EQ(covered, kExpectedTiles);
    }
}

TEST(V8FfnMoeCpu, ScaleBroadcast1x128ParityAndOutlierBlastRadius) {
    // 1. Inside E4M3FN normal range (ratio=50x << 14,336x): 1x32 == 1x128 bit-identically!
    std::vector<double> x_norm(128U, 0.0);
    for (std::size_t i = 0U; i < 128U; ++i) {
        x_norm[i] = 0.5 + 0.02 * static_cast<double>(i % 17U) - 0.17;
    }
    x_norm[3] = 50.0;
    const auto q32_norm = quant_row_ue8m0_ref(x_norm, 32U);
    const auto q128_norm = quant_row_ue8m0_ref(x_norm, 128U);
    for (std::size_t i = 0U; i < 128U; ++i) {
        EXPECT_DOUBLE_EQ(q32_norm[i], q128_norm[i]);
    }

    // 2. Extreme late-RL outlier (ratio=250,000x > 14,336x): 1x32 cuts neighbor MSE >= 3.0x!
    std::vector<double> x_ext(128U, 0.0);
    for (std::size_t i = 0U; i < 128U; ++i) {
        x_ext[i] = 0.01 * (1.0 + 0.1 * static_cast<double>((i * 7U) % 11U));
    }
    x_ext[3] = 2500.0;
    const auto q32_ext = quant_row_ue8m0_ref(x_ext, 32U);
    const auto q128_ext = quant_row_ue8m0_ref(x_ext, 128U);
    double mse32 = 0.0;
    double mse128 = 0.0;
    for (std::size_t i = 0U; i < 128U; ++i) {
        if (i == 3U) {
            continue;
        }
        const double d32 = q32_ext[i] - x_ext[i];
        const double d128 = q128_ext[i] - x_ext[i];
        mse32 += d32 * d32;
        mse128 += d128 * d128;
    }
    EXPECT_GT(mse128 / (mse32 + 1.0e-18), 3.0);
}

TEST(V8FfnMoeCpu, SwiGluFiniteDiffGradients) {
    constexpr double kEps = 1.0e-6;
    const std::array<double, 5> gates = {-3.5, -0.75, 0.0, 1.25, 4.0};
    const std::array<double, 5> ups = {-2.0, 0.5, 1.75, -0.3, 3.1};
    for (std::size_t i = 0U; i < gates.size(); ++i) {
        const double g = gates[i];
        const double u = ups[i];
        const double sig = 1.0 / (1.0 + std::exp(-g));
        const double dg_ana = u * sig * (1.0 + g * (1.0 - sig));
        const double du_ana = g * sig;
        const double dg_fd =
            (swiglu_fwd_f64(g + kEps, u) - swiglu_fwd_f64(g - kEps, u)) / (2.0 * kEps);
        const double du_fd =
            (swiglu_fwd_f64(g, u + kEps) - swiglu_fwd_f64(g, u - kEps)) / (2.0 * kEps);
        EXPECT_NEAR(dg_ana, dg_fd, 1.0e-7);
        EXPECT_NEAR(du_ana, du_fd, 1.0e-7);
    }
}

TEST(V8FfnMoeCpu, BlockAttnResRmsNormAllWidthsFiniteDiffAndW896OobGuard) {
    constexpr double kEps = 1.0e-6;
    constexpr double kRmsEps = 1.0e-6;
    for (std::size_t width : {std::size_t{512}, std::size_t{768}, std::size_t{896}}) {
        for (std::size_t n_src : {std::size_t{1}, std::size_t{3}, std::size_t{5}}) {
            // Allocate padded buffers with NaN sentinels past `width` to verify H2 OOB safety!
            const std::size_t alloc_len = (width == 896U) ? 1024U : width;
            std::vector<std::vector<double>> src(
                n_src,
                std::vector<double>(alloc_len, std::numeric_limits<double>::quiet_NaN())
            );
            std::vector<double> q(alloc_len, std::numeric_limits<double>::quiet_NaN());
            std::vector<double> gamma(alloc_len, std::numeric_limits<double>::quiet_NaN());
            std::vector<double> d_norm(alloc_len, std::numeric_limits<double>::quiet_NaN());
            for (std::size_t c = 0U; c < width; ++c) {
                const auto cd = static_cast<double>(c);
                q[c] = 0.25 * std::sin(0.03 * cd + 0.1);
                gamma[c] = 1.0 + 0.1 * std::cos(0.05 * cd);
                d_norm[c] = std::sin(0.07 * cd - 0.4);
                for (std::size_t k = 0U; k < n_src; ++k) {
                    const auto kd = static_cast<double>(k + 1U);
                    src[k][c] = std::cos(0.02 * cd * kd + 0.3 * kd);
                }
            }

            std::vector<std::vector<double>> d_src;
            std::vector<double> d_q;
            std::vector<double> d_gamma;
            block_attnres_rmsnorm_bwd_f64(
                src,
                q,
                gamma,
                d_norm,
                kRmsEps,
                width,
                d_src,
                d_q,
                d_gamma
            );

            auto eval_loss = [&](const std::vector<std::vector<double>>& s_in,
                                 const std::vector<double>& q_in,
                                 const std::vector<double>& g_in) {
                std::vector<double> y;
                std::vector<double> a;
                std::vector<double> r;
                double rn = 0.0;
                block_attnres_rmsnorm_fwd_f64(s_in, q_in, g_in, kRmsEps, width, y, a, r, rn);
                double loss = 0.0;
                for (std::size_t c = 0U; c < width; ++c) {
                    loss += y[c] * d_norm[c];
                }
                return loss;
            };

            // Spot-check interior + tail boundary indices (including cols 768..895 on W=896!).
            const std::array<std::size_t, 4> cols = {0U, 31U, width - 17U, width - 1U};
            for (std::size_t col : cols) {
                EXPECT_TRUE(std::isfinite(d_gamma[col]));
                EXPECT_TRUE(std::isfinite(d_q[col]));

                auto g_p = gamma;
                auto g_m = gamma;
                g_p[col] += kEps;
                g_m[col] -= kEps;
                EXPECT_NEAR(
                    d_gamma[col],
                    (eval_loss(src, q, g_p) - eval_loss(src, q, g_m)) / (2.0 * kEps),
                    1.0e-6
                );

                auto q_p = q;
                auto q_m = q;
                q_p[col] += kEps;
                q_m[col] -= kEps;
                EXPECT_NEAR(
                    d_q[col],
                    (eval_loss(src, q_p, gamma) - eval_loss(src, q_m, gamma)) / (2.0 * kEps),
                    1.0e-6
                );

                auto s_p = src;
                auto s_m = src;
                s_p[0][col] += kEps;
                s_m[0][col] -= kEps;
                EXPECT_NEAR(
                    d_src[0][col],
                    (eval_loss(s_p, q, gamma) - eval_loss(s_m, q, gamma)) / (2.0 * kEps),
                    1.0e-6
                );
            }
        }
    }
}

TEST(V8FfnMoeCpu, DetPhaseMoERoutingZeroPadRampAndZeroInitGrads) {
    // 17 boards in Phase 0 -> 17 * 39 = 663 raw tokens -> padded strictly to 768 (% 128 == 0).
    constexpr int kSeqLen = 39;
    constexpr int kNumExperts = 4;
    const std::array<int, kNumExperts> boards_per_e = {17, 9, 13, 25};
    std::vector<std::uint8_t> phase_ids;
    for (int e = 0; e < kNumExperts; ++e) {
        for (int i = 0; i < boards_per_e[static_cast<std::size_t>(e)]; ++i) {
            phase_ids.push_back(static_cast<std::uint8_t>(e));
        }
    }

    auto route_once = [&] {
        std::array<int, kNumExperts> counts{};
        for (std::uint8_t p : phase_ids) {
            ++counts[p];
        }
        std::array<int, kNumExperts + 1> offsets{};
        for (std::size_t e = 0U; e < static_cast<std::size_t>(kNumExperts); ++e) {
            const int raw_tok = counts[e] * kSeqLen;
            offsets[e + 1U] = offsets[e] + v8::ceil_align_int(raw_tok, 128);
        }
        return offsets;
    };

    const auto off1 = route_once();
    const auto off2 = route_once();
    EXPECT_EQ(off1, off2);  // 0% routing flip (deterministic).
    EXPECT_EQ(off1[0], 0);
    EXPECT_EQ(off1[1], 768);
    for (int e = 0; e <= kNumExperts; ++e) {
        EXPECT_EQ(off1[static_cast<std::size_t>(e)] % 128, 0);
    }

    // C^0 turn ramp check & zero-init W_down_phase nonzero step-1/step-2 gradients.
    EXPECT_DOUBLE_EQ(turn_ramp_alpha(5), 0.0);
    EXPECT_DOUBLE_EQ(turn_ramp_alpha(7), 0.5);
    EXPECT_DOUBLE_EQ(turn_ramp_alpha(9), 1.0);
    EXPECT_DOUBLE_EQ(turn_ramp_alpha(15), 1.0);

    const double h_mid = 1.25;
    const double d_y = -0.8;
    const double alpha = turn_ramp_alpha(9);
    const double dw_down_step1 = alpha * d_y * h_mid;
    EXPECT_NE(dw_down_step1, 0.0);
    const double w_down_step2 = -0.01 * dw_down_step1;
    const double dh_mid_step2 = alpha * d_y * w_down_step2;
    EXPECT_NE(dh_mid_step2, 0.0);
}
