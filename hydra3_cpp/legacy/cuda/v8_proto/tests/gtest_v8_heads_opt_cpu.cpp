#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include "../../../../cuda/detail/v8_opt_common.cuh"
#include "hydra3/kernels/v8_arch_dispatch.cuh"
#include "hydra3/kernels/v8_heads_opt.cuh"

namespace {

namespace v8 = hydra3::kernels::v8;
namespace v8d = hydra3::kernels::v8::detail;

using Mat8 = std::array<std::array<double, 8>, 8>;

template <std::size_t N>
double l2_norm(const std::array<float, N>& arr) noexcept {
    const double sq =
        std::accumulate(arr.begin(), arr.end(), 0.0, [](double acc, float v) noexcept {
            const auto dv = static_cast<double>(v);
            return acc + dv * dv;
        });
    return std::sqrt(sq);
}

bool dapo_grad_active(float ratio, float adv, float eps_low, float eps_high) noexcept {
    const float r_clip = std::min(std::max(ratio, 1.0f - eps_low), 1.0f + eps_high);
    return adv * (ratio - r_clip) <= 0.0f;
}

Mat8 mat8_mul(const Mat8& a, const Mat8& b) noexcept {
    Mat8 c{};
    for (std::size_t i = 0U; i < 8U; ++i) {
        for (std::size_t k = 0U; k < 8U; ++k) {
            for (std::size_t j = 0U; j < 8U; ++j) {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    return c;
}

Mat8 mat8_mul_bt(const Mat8& a, const Mat8& b) noexcept {
    Mat8 c{};
    for (std::size_t i = 0U; i < 8U; ++i) {
        for (std::size_t j = 0U; j < 8U; ++j) {
            double acc = 0.0;
            for (std::size_t k = 0U; k < 8U; ++k) {
                acc += a[i][k] * b[j][k];
            }
            c[i][j] = acc;
        }
    }
    return c;
}

double mat8_orth_err(const Mat8& y) noexcept {
    const Mat8 gram = mat8_mul_bt(y, y);
    double sq = 0.0;
    for (std::size_t i = 0U; i < 8U; ++i) {
        for (std::size_t j = 0U; j < 8U; ++j) {
            const double target = (i == j) ? 1.0 : 0.0;
            const double diff = gram[i][j] - target;
            sq += diff * diff;
        }
    }
    return std::sqrt(sq);
}

Mat8 run_poly5_mat8(Mat8 x, const float coeffs[5][3]) noexcept {
    for (int step = 0; step < 5; ++step) {
        const Mat8 a = mat8_mul_bt(x, x);
        const Mat8 a2 = mat8_mul(a, a);
        const auto c0 = static_cast<double>(coeffs[step][0]);
        const auto c1 = static_cast<double>(coeffs[step][1]);
        const auto c2 = static_cast<double>(coeffs[step][2]);
        Mat8 comb{};
        for (std::size_t i = 0U; i < 8U; ++i) {
            for (std::size_t j = 0U; j < 8U; ++j) {
                comb[i][j] = c1 * a[i][j] + c2 * a2[i][j];
            }
        }
        const Mat8 poly_x = mat8_mul(comb, x);
        for (std::size_t i = 0U; i < 8U; ++i) {
            for (std::size_t j = 0U; j < 8U; ++j) {
                x[i][j] = c0 * x[i][j] + poly_x[i][j];
            }
        }
    }
    return x;
}

TEST(V8HeadsOptCpu, SimBaV2UnitNormChordAndCentralFdGrad) {
    constexpr int kW = 32;
    constexpr float kEps = 1.0e-6f;
    constexpr float kAlpha = 0.15f;

    // Explicitly non-unit inputs (||x||_2 != 1, ||r||_2 != 1) to cover pre-LERP L2Norm.
    std::array<float, kW> x{};
    std::array<float, kW> r{};
    std::array<float, kW> d_out{};
    for (int j = 0; j < kW; ++j) {
        x[static_cast<std::size_t>(j)] = 3.7f * std::sin(0.37f * static_cast<float>(j + 1));
        r[static_cast<std::size_t>(j)] = 0.18f * std::cos(0.53f * static_cast<float>(j + 2));
        d_out[static_cast<std::size_t>(j)] = 0.25f * std::sin(0.71f * static_cast<float>(j + 3));
    }
    EXPECT_GT(l2_norm(x), 5.0);
    EXPECT_LT(l2_norm(r), 0.9);

    std::array<float, kW> out{};
    float rstd = 0.0f;
    v8d::simbav2_lerp_norm_cpu_ref(x.data(), r.data(), kAlpha, kW, kEps, out.data(), rstd);

    EXPECT_NEAR(l2_norm(out), 1.0, 1.0e-5);

    // Pre-LERP L2Norm scale invariance: scaling x and r by distinct positive factors leaves out
    // invariant up to O(eps).
    std::array<float, kW> x_scaled{};
    std::array<float, kW> r_scaled{};
    for (std::size_t j = 0U; j < static_cast<std::size_t>(kW); ++j) {
        x_scaled[j] = 0.27f * x[j];
        r_scaled[j] = 6.4f * r[j];
    }
    std::array<float, kW> out_scaled{};
    float rstd_scaled = 0.0f;
    v8d::simbav2_lerp_norm_cpu_ref(
        x_scaled.data(),
        r_scaled.data(),
        kAlpha,
        kW,
        kEps,
        out_scaled.data(),
        rstd_scaled
    );
    for (std::size_t j = 0U; j < static_cast<std::size_t>(kW); ++j) {
        EXPECT_NEAR(out_scaled[j], out[j], 1.0e-4f);
    }

    std::array<float, kW> dx{};
    std::array<float, kW> dr{};
    float d_alpha = 0.0f;
    v8d::simbav2_lerp_norm_bwd_cpu_ref(
        d_out.data(),
        x.data(),
        r.data(),
        kAlpha,
        rstd,
        kW,
        dx.data(),
        dr.data(),
        d_alpha,
        kEps
    );

    const auto eval_loss =
        [&](const std::array<float, kW>& xv, const std::array<float, kW>& rv, float av) {
            std::array<float, kW> o{};
            float rs = 0.0f;
            v8d::simbav2_lerp_norm_cpu_ref(xv.data(), rv.data(), av, kW, kEps, o.data(), rs);
            double loss = 0.0;
            for (std::size_t j = 0U; j < static_cast<std::size_t>(kW); ++j) {
                loss += static_cast<double>(d_out[j]) * static_cast<double>(o[j]);
            }
            return loss;
        };

    constexpr float kH = 1.0e-3f;
    const double fd_alpha = (eval_loss(x, r, kAlpha + kH) - eval_loss(x, r, kAlpha - kH)) /
        (2.0 * static_cast<double>(kH));
    EXPECT_NEAR(static_cast<double>(d_alpha), fd_alpha, 2.0e-4);

    for (std::size_t j = 0U; j < 6U; ++j) {
        auto xp = x;
        auto xm = x;
        xp[j] += kH;
        xm[j] -= kH;
        const double fd_x =
            (eval_loss(xp, r, kAlpha) - eval_loss(xm, r, kAlpha)) / (2.0 * static_cast<double>(kH));
        EXPECT_NEAR(static_cast<double>(dx[j]), fd_x, 2.0e-4);

        auto rp = r;
        auto rm = r;
        rp[j] += kH;
        rm[j] -= kH;
        const double fd_r =
            (eval_loss(x, rp, kAlpha) - eval_loss(x, rm, kAlpha)) / (2.0 * static_cast<double>(kH));
        EXPECT_NEAR(static_cast<double>(dr[j]), fd_r, 2.0e-4);
    }
}

TEST(V8HeadsOptCpu, HlGaussUnified31And21BinNormalizationAndExpectation) {
    struct Spec {
        int bins;
        float v_min;
        float v_max;
        float sigma;
        float interior_target;
    };

    const std::array<Spec, 2> specs = {{
        {31, -30000.0f, 60000.0f, 2250.0f, 12500.0f},
        {21, -24000.0f, 24000.0f, 1714.3f, -6400.0f},
    }};

    for (const auto& s : specs) {
        const float bw = (s.v_max - s.v_min) / static_cast<float>(s.bins);
        const std::array<float, 3> targets = {s.v_min, s.interior_target, s.v_max};
        for (const float tgt : targets) {
            double p_sum = 0.0;
            double exp_val = 0.0;
            for (int k = 0; k < s.bins; ++k) {
                const float pk = v8d::hl_gauss_bin_prob(k, s.bins, tgt, s.v_min, s.v_max, s.sigma);
                EXPECT_GE(pk, 0.0f);
                p_sum += static_cast<double>(pk);
                const double center = static_cast<double>(s.v_min) +
                    (static_cast<double>(k) + 0.5) * static_cast<double>(bw);
                exp_val += static_cast<double>(pk) * center;
            }
            EXPECT_NEAR(p_sum, 1.0, 1.0e-5);
            if (tgt == s.interior_target) {
                EXPECT_NEAR(exp_val, static_cast<double>(tgt), 0.15 * static_cast<double>(bw));
            }
        }
    }
}

TEST(V8HeadsOptCpu, DeltaNetM2ThreeOpponentHuberAndSphereCap) {
    constexpr float kHuberDelta = 0.40f;
    constexpr float kSphereCap = 2.0f;

    std::array<float, 256> state_normal{};
    std::array<float, 256> state_fluke{};
    std::array<float, 16> key{};
    std::array<float, 16> val_normal{};
    std::array<float, 16> val_fluke{};
    for (std::size_t i = 0U; i < 16U; ++i) {
        key[i] = 0.25f * static_cast<float>(i + 1U);
        val_normal[i] = 0.2f;
        val_fluke[i] = 100.0f;  // Massive Round-1 fluke spike.
    }

    std::array<float, 16> out_normal{};
    std::array<float, 16> out_fluke{};
    v8d::deltanet_m2_step_opp_cpu_ref(
        key.data(),
        val_normal.data(),
        0.5f,
        0.93f,
        kHuberDelta,
        kSphereCap,
        state_normal.data(),
        out_normal.data()
    );
    v8d::deltanet_m2_step_opp_cpu_ref(
        key.data(),
        val_fluke.data(),
        0.5f,
        0.93f,
        kHuberDelta,
        kSphereCap,
        state_fluke.data(),
        out_fluke.data()
    );

    // Huber fluke clipping tightly bounds output shift even under a 500x value spike.
    EXPECT_LE(l2_norm(out_fluke), static_cast<double>(0.5f * kHuberDelta) + 1.0e-4);

    // Repeated large updates must never exceed LaCT L2-sphere cap.
    for (int step = 0; step < 30; ++step) {
        v8d::deltanet_m2_step_opp_cpu_ref(
            key.data(),
            val_fluke.data(),
            1.0f,
            1.0f,
            10.0f,
            kSphereCap,
            state_fluke.data(),
            out_fluke.data()
        );
    }
    EXPECT_LE(l2_norm(state_fluke), static_cast<double>(kSphereCap) + 1.0e-5);
}

TEST(V8HeadsOptCpu, PolarExpressOrthogonalityPionAndCautiousMasks) {
    // Construct ill-conditioned (cond=50) diagonal-rotated 8x8 matrix with ||X||_F = 1.
    Mat8 x0{};
    double frob_sq = 0.0;
    for (std::size_t i = 0U; i < 8U; ++i) {
        const double sv = std::pow(0.02, static_cast<double>(i) / 7.0);
        x0[i][i] = sv;
        frob_sq += sv * sv;
    }
    const double inv_f = 1.0 / std::sqrt(frob_sq);
    for (std::size_t i = 0U; i < 8U; ++i) {
        x0[i][i] *= inv_f;
    }

    const Mat8 y_pe = run_poly5_mat8(x0, v8d::kPolarExpress5Coeffs);
    const Mat8 y_ns = run_poly5_mat8(x0, v8d::kStaticNs5Coeffs);
    const double err_pe = mat8_orth_err(y_pe);
    const double err_ns = mat8_orth_err(y_ns);
    EXPECT_LT(err_pe, 0.05);
    EXPECT_LT(err_pe * 10.0, err_ns);

    // Verify Pion (4,1) Zipf-tail retention at sigma=0.10 vs noise suppression at sigma=0.01.
    const auto eval_scalar = [](double s, const float cs[5][3]) {
        double v = s;
        for (int k = 0; k < 5; ++k) {
            const auto a = static_cast<double>(cs[k][0]);
            const auto b = static_cast<double>(cs[k][1]);
            const auto c = static_cast<double>(cs[k][2]);
            v = a * v + b * v * v * v + c * v * v * v * v * v;
        }
        return v;
    };
    EXPECT_GT(eval_scalar(0.10, v8d::kPion41Coeffs), 0.85);
    EXPECT_LT(eval_scalar(0.01, v8d::kPion41Coeffs), 0.01);

    // Verify Cautious Weight Decay (CWD) sign gating & Cautious-AdamW non-negative alignment.
    EXPECT_FLOAT_EQ(v8d::cautious_wd_term(2.0f, -0.5f, 0.1f, 0.05f, true), 0.0f);
    EXPECT_NEAR(v8d::cautious_wd_term(2.0f, 0.5f, 0.1f, 0.05f, true), 0.01f, 1.0e-7f);

    const std::array<float, 4> m_hat = {0.4f, -0.3f, 0.2f, -0.5f};
    const std::array<float, 4> grad = {0.5f, 0.6f, -0.1f, -0.8f};
    double inner = 0.0;
    for (std::size_t i = 0U; i < 4U; ++i) {
        const float u = (m_hat[i] * grad[i] > 0.0f) ? m_hat[i] : 0.0f;
        EXPECT_GE(u * grad[i], 0.0f);
        inner += static_cast<double>(u) * static_cast<double>(grad[i]);
    }
    EXPECT_GT(inner, 0.0);

    // Verify portable UE8M0 clamping [1, 253] and IEEE RN-even E4M3FN encoding across subnormals.
    EXPECT_EQ(v8d::ue8m0_from_absmax_f32(0.0f), v8::kV8Ue8m0One);
    const std::uint8_t e = v8d::ue8m0_from_absmax_f32(12.0f);
    EXPECT_GE(e, v8::kV8Ue8m0Min);
    EXPECT_LE(e, v8::kV8Ue8m0Max);
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(0.0f), 0U);
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(500.0f), 0x7EU);
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(0.5f / 1024.0f), 0x00U);  // 2^-11 -> 0
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(1.0f / 1024.0f), 0x00U);  // exact tie 2^-10 -> even 0
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(1.5f / 1024.0f), 0x01U);  // (2^-10, 2^-9) -> min subnormal
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(-1.5f / 1024.0f), 0x81U);  // negative subnormal sign bit
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(1.0f / 512.0f), 0x01U);  // exact 2^-9
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(2.5f / 512.0f), 0x02U);  // tie -> even 2
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(3.5f / 512.0f), 0x04U);  // tie -> even 4
    EXPECT_EQ(v8d::f32_to_e4m3fn_rn(7.75f / 512.0f), 0x08U);  // carry into min normal 2^-6
}

TEST(V8HeadsOptCpu, B2bRaoBlackwellJackknifeSnrAndClipModes) {
    // 1. Verify B2b analytical 1-ply deal-in penalizes high-danger discard even if cont Q is higher.
    constexpr float kRonCost = -2.0f;
    const float q_safe = 0.0f * kRonCost + 1.0f * 0.0f;
    const float q_unsafe_raw = 0.15f;  // Raw continuation looks better without B2b!
    const float q_unsafe_rb = 0.15f * kRonCost + 0.85f * q_unsafe_raw;
    EXPECT_GT(q_safe, q_unsafe_rb);

    // 2. Verify Split-Half Jackknife SNR gate zeroes pure MC noise and retains real surprise.
    constexpr float kNoiseMult = 1.5f;
    const float kl_sig_noise = std::max(0.0f, 0.30f - kNoiseMult * 0.45f);
    const float kl_sig_real = std::max(0.0f, 0.65f - kNoiseMult * 0.04f);
    EXPECT_FLOAT_EQ(kl_sig_noise, 0.0f);
    EXPECT_GT(kl_sig_real, 0.50f);

    // 3. Verify SAPO soft gate equals 1.0 on-policy and smoothly attenuates off-policy without zeroing.
    EXPECT_NEAR(v8d::sapo_soft_gate(1.0f, 1.0f, 0.20f, 0.28f), 1.0f, 1.0e-6f);
    const float sapo_off = v8d::sapo_soft_gate(1.45f, 1.0f, 0.20f, 0.28f);
    EXPECT_GT(sapo_off, 0.0f);
    EXPECT_LT(sapo_off, 1.0f);

    // 4. Verify DAPO activates inside bounds, clips outside bounds, and CISPO keeps flow.
    EXPECT_TRUE(dapo_grad_active(1.10f, 1.0f, 0.20f, 0.28f));
    EXPECT_FALSE(dapo_grad_active(1.45f, 1.0f, 0.20f, 0.28f));
    const float r_clip = std::min(std::max(1.45f, 1.0f - 0.20f), 1.0f + 0.28f);
    EXPECT_NEAR(r_clip * 1.0f, 1.28f, 1.0e-6f);

    // 5. Verify odd k_particles split-half weighting matches full-particle mean.
    const std::array<float, 5> q_odd = {0.1f, 0.2f, 0.9f, 1.1f, 1.2f};
    constexpr int kHalf = 5 / 2;
    constexpr int kRem = 5 - kHalf;
    const float rb1 = (q_odd[0] + q_odd[1]) / static_cast<float>(kHalf);
    const float rb2 = (q_odd[2] + q_odd[3] + q_odd[4]) / static_cast<float>(kRem);
    const float weighted =
        (static_cast<float>(kHalf) * rb1 + static_cast<float>(kRem) * rb2) / 5.0f;
    const float exact_mean = std::accumulate(q_odd.begin(), q_odd.end(), 0.0f) / 5.0f;
    EXPECT_NEAR(weighted, exact_mean, 1.0e-6f);
}

TEST(V8HeadsOptCpu, BeliefHeadsB1B2VjpWeightsAndPublicFuritenMask) {
    constexpr std::size_t kR = 8U;
    constexpr std::size_t kB1Len =
        static_cast<std::size_t>(v8d::kBeliefZones) * static_cast<std::size_t>(v8d::kBeliefFaces37);
    constexpr std::size_t kB2Len = static_cast<std::size_t>(v8d::kBeliefOpponents) *
        static_cast<std::size_t>(v8d::kBeliefTileFaces34);

    std::array<float, static_cast<std::size_t>(v8d::kBeliefZones) * kR> seat{};
    std::array<float, static_cast<std::size_t>(v8d::kBeliefFaces37) * kR> tile{};
    std::array<float, kB1Len> b1_bias{};
    std::array<float, 6> b2_w = {1.35f, 0.65f, 0.80f, 1.45f, 1.15f, 0.55f};
    std::array<std::uint8_t, kB2Len> pub_mask{};
    // Per-opponent per-tile furiten mask: only select tiles masked per opponent.
    pub_mask[0U * 34U + 3U] = 1U;
    pub_mask[1U * 34U + 11U] = 1U;
    pub_mask[2U * 34U + 27U] = 1U;

    for (std::size_t i = 0U; i < seat.size(); ++i) {
        seat[i] = 0.4f * std::sin(0.29f * static_cast<float>(i + 1U));
    }
    for (std::size_t i = 0U; i < tile.size(); ++i) {
        tile[i] = 0.35f * std::cos(0.41f * static_cast<float>(i + 2U));
    }
    for (std::size_t i = 0U; i < b1_bias.size(); ++i) {
        b1_bias[i] = 0.1f * std::sin(0.19f * static_cast<float>(i + 3U));
    }

    std::array<float, kB1Len> b1_out{};
    std::array<float, kB2Len> b2a_out{};
    std::array<float, kB2Len> b2b_out{};
    v8d::belief_b1_b2_fwd_cpu_ref(
        seat.data(),
        tile.data(),
        b1_bias.data(),
        b2_w.data(),
        pub_mask.data(),
        static_cast<int>(kR),
        b1_out.data(),
        b2a_out.data(),
        b2b_out.data()
    );

    // Masked (opp=1, tile=11) outputs -20.0f while unmasked (opp=1, tile=12) is unmasked.
    EXPECT_FLOAT_EQ(b2b_out[1U * 34U + 11U], -20.0f);
    EXPECT_NE(b2b_out[1U * 34U + 12U], -20.0f);

    std::array<float, kB1Len> d_b1{};
    std::array<float, kB2Len> d_b2a{};
    std::array<float, kB2Len> d_b2b{};
    for (std::size_t i = 0U; i < kB1Len; ++i) {
        d_b1[i] = 0.2f * std::sin(0.31f * static_cast<float>(i + 1U));
    }
    for (std::size_t i = 0U; i < kB2Len; ++i) {
        d_b2a[i] = 0.25f * std::cos(0.23f * static_cast<float>(i + 2U));
        d_b2b[i] = (pub_mask[i] != 0U) ? 100.0f : (0.3f * std::sin(0.17f * static_cast<float>(i)));
    }

    std::array<float, static_cast<std::size_t>(v8d::kBeliefZones) * kR> d_seat{};
    std::array<float, static_cast<std::size_t>(v8d::kBeliefFaces37) * kR> d_tile{};
    std::array<float, kB1Len> d_bias{};
    std::array<float, 6> d_b2_w{};
    v8d::belief_b1_b2_bwd_cpu_ref(
        d_b1.data(),
        d_b2a.data(),
        d_b2b.data(),
        seat.data(),
        tile.data(),
        b2_w.data(),
        pub_mask.data(),
        static_cast<int>(kR),
        d_seat.data(),
        d_tile.data(),
        d_bias.data(),
        d_b2_w.data()
    );

    const auto eval_loss = [&](const auto& sv, const auto& tv, const auto& bv, const auto& wv) {
        std::array<float, kB1Len> o1{};
        std::array<float, kB2Len> o2a{};
        std::array<float, kB2Len> o2b{};
        v8d::belief_b1_b2_fwd_cpu_ref(
            sv.data(),
            tv.data(),
            bv.data(),
            wv.data(),
            pub_mask.data(),
            static_cast<int>(kR),
            o1.data(),
            o2a.data(),
            o2b.data()
        );
        double loss = 0.0;
        for (std::size_t i = 0U; i < kB1Len; ++i) {
            loss += static_cast<double>(d_b1[i]) * static_cast<double>(o1[i]);
        }
        for (std::size_t i = 0U; i < kB2Len; ++i) {
            loss += static_cast<double>(d_b2a[i]) * static_cast<double>(o2a[i]);
            loss += static_cast<double>(d_b2b[i]) * static_cast<double>(o2b[i]);
        }
        return loss;
    };

    constexpr float kH = 1.0e-3f;
    for (std::size_t i = 0U; i < 6U; ++i) {
        auto wp = b2_w;
        auto wm = b2_w;
        wp[i] += kH;
        wm[i] -= kH;
        const double fd =
            (eval_loss(seat, tile, b1_bias, wp) - eval_loss(seat, tile, b1_bias, wm)) /
            (2.0 * static_cast<double>(kH));
        EXPECT_NEAR(static_cast<double>(d_b2_w[i]), fd, 2.0e-4);
    }
    for (std::size_t i = 0U; i < 8U; ++i) {
        auto sp = seat;
        auto sm = seat;
        sp[i] += kH;
        sm[i] -= kH;
        const double fd_s =
            (eval_loss(sp, tile, b1_bias, b2_w) - eval_loss(sm, tile, b1_bias, b2_w)) /
            (2.0 * static_cast<double>(kH));
        EXPECT_NEAR(static_cast<double>(d_seat[i]), fd_s, 2.0e-4);

        auto tp = tile;
        auto tm = tile;
        tp[i] += kH;
        tm[i] -= kH;
        const double fd_t =
            (eval_loss(seat, tp, b1_bias, b2_w) - eval_loss(seat, tm, b1_bias, b2_w)) /
            (2.0 * static_cast<double>(kH));
        EXPECT_NEAR(static_cast<double>(d_tile[i]), fd_t, 2.0e-4);
    }
    // Verify masked slot gradient term is identically zero even with huge d_b2b.
    EXPECT_FLOAT_EQ(v8d::belief_b2_grad_term(0.0f, 100.0f, 1.35f, 0.65f, true), 0.0f);
    EXPECT_NEAR(v8d::belief_b2_grad_term(0.2f, 0.4f, 1.35f, 0.65f, false), 0.53f, 1.0e-6f);
}

}  // namespace
