#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "../cuda/detail/v8_attn_common.cuh"
#include "hydra3/kernels/v8_attn.cuh"

namespace {

namespace v8 = hydra3::kernels::v8;
namespace v8d = hydra3::kernels::v8::detail;

constexpr std::size_t kS = 7U;
constexpr std::size_t kD = 8U;
constexpr std::size_t kG = 4U;
constexpr double kRmsEps = 1.0e-6;
constexpr double kFdEps = 1.0e-6;
constexpr double kFdTol = 1.0e-8;

struct RefInputs {
    std::array<double, kS * kD> q1{};
    std::array<double, kS * kD> q2{};
    std::array<double, kS * kD> k{};
    std::array<double, kS * kD> v{};
    std::array<double, kD> gamma_q1{};
    std::array<double, kD> gamma_q2{};
    std::array<double, kD> gamma_k{};
    std::array<double, kS> lam_logit{};
    std::array<double, kS> g1_logit{};
    std::array<double, kG> gen_out{};
    std::array<double, kS * kS * kG> w_b{};
    std::array<double, static_cast<std::size_t>(v8d::kAttnGraphEdgeTypes)> b_graph{};
    std::array<double, kS * kD> d_out{};
    bool use_smolgen = true;
};

struct RefGrads {
    std::array<double, kS * kD> dq1{};
    std::array<double, kS * kD> dq2{};
    std::array<double, kS * kD> dk{};
    std::array<double, kS * kD> dv{};
    std::array<double, kD> dgamma_q1{};
    std::array<double, kD> dgamma_q2{};
    std::array<double, kD> dgamma_k{};
    std::array<double, kS> dlam_logit{};
    std::array<double, kS> dg1_logit{};
    std::array<double, kS * kS> db_shared{};
    std::array<double, static_cast<std::size_t>(v8d::kAttnGraphEdgeTypes)> db_graph{};
    std::array<double, kG> dgen_out{};
    std::array<double, kS * kS * kG> dw_b{};
};

double sigmoid_f64(double x) noexcept {
    return 1.0 / (1.0 + std::exp(-x));
}

double deterministic_val(int idx, double scale) noexcept {
    const double x = std::sin(static_cast<double>(idx + 1) * 1.3719 + 0.23) *
        std::cos(static_cast<double>(idx + 3) * 0.7131);
    return x * scale;
}

RefInputs make_deterministic_inputs(bool use_smolgen) {
    RefInputs in{};
    in.use_smolgen = use_smolgen;
    int seed = 0;
    auto fill = [&seed](auto& arr, double bias, double scale) {
        std::generate(arr.begin(), arr.end(), [&seed, bias, scale] {
            return bias + deterministic_val(seed++, scale);
        });
    };
    fill(in.q1, 0.0, 1.2);
    fill(in.q2, 0.0, 1.1);
    fill(in.k, 0.0, 1.0);
    fill(in.v, 0.0, 0.9);
    fill(in.gamma_q1, 0.8, 0.4);
    fill(in.gamma_q2, 0.9, 0.4);
    fill(in.gamma_k, 1.0, 0.4);
    fill(in.lam_logit, 0.0, 1.5);
    fill(in.g1_logit, 0.0, 1.5);
    fill(in.gen_out, 0.0, 0.8);
    fill(in.w_b, 0.0, 0.5);
    fill(in.b_graph, 0.0, 0.6);
    fill(in.d_out, 0.0, 0.7);
    return in;
}

void rmsnorm_rows_f64(
    const std::array<double, kS * kD>& raw,
    const std::array<double, kD>& gamma,
    std::array<double, kS * kD>& norm_out,
    std::array<double, kS>& rstd_out
) {
    for (std::size_t r = 0U; r < kS; ++r) {
        double sq = 0.0;
        for (std::size_t d = 0U; d < kD; ++d) {
            const double val = raw[r * kD + d];
            sq += val * val;
        }
        const double rstd = 1.0 / std::sqrt(sq / static_cast<double>(kD) + kRmsEps);
        rstd_out[r] = rstd;
        for (std::size_t d = 0U; d < kD; ++d) {
            const std::size_t idx = r * kD + d;
            norm_out[idx] = raw[idx] * rstd * gamma[d];
        }
    }
}

void rmsnorm_bwd_division_free_f64(
    const std::array<double, kS * kD>& d_norm,
    const std::array<double, kS * kD>& raw,
    const std::array<double, kD>& gamma,
    const std::array<double, kS>& rstd,
    std::array<double, kS * kD>& d_raw,
    std::array<double, kD>& d_gamma
) {
    d_gamma.fill(0.0);
    for (std::size_t r = 0U; r < kS; ++r) {
        const double rs = rstd[r];
        double dot_uq = 0.0;
        for (std::size_t d = 0U; d < kD; ++d) {
            const std::size_t idx = r * kD + d;
            dot_uq += (d_norm[idx] * gamma[d]) * raw[idx];
            d_gamma[d] += d_norm[idx] * (raw[idx] * rs);
        }
        const double c_row = (dot_uq / static_cast<double>(kD)) * (rs * rs);
        for (std::size_t d = 0U; d < kD; ++d) {
            const std::size_t idx = r * kD + d;
            d_raw[idx] = rs * (d_norm[idx] * gamma[d] - raw[idx] * c_row);
        }
    }
}

void compute_b_shared_f64(const RefInputs& in, std::array<double, kS * kS>& b_shared) {
    for (std::size_t i = 0U; i < kS; ++i) {
        for (std::size_t j = 0U; j < kS; ++j) {
            const std::size_t ij = i * kS + j;
            const auto edge = static_cast<std::size_t>(
                v8d::graph_edge_type_39x39(static_cast<int>(i), static_cast<int>(j))
            );
            double val = in.b_graph[edge];
            if (in.use_smolgen) {
                for (std::size_t g = 0U; g < kG; ++g) {
                    val += in.gen_out[g] * in.w_b[ij * kG + g];
                }
            }
            b_shared[ij] = val;
        }
    }
}

void softmax_rows_f64(
    const std::array<double, kS * kD>& q,
    const std::array<double, kS * kD>& k,
    const std::array<double, kS * kS>& b_shared,
    double scale,
    std::array<double, kS * kS>& p_out
) {
    for (std::size_t i = 0U; i < kS; ++i) {
        std::array<double, kS> logits{};
        double mx = -1.0e300;
        for (std::size_t j = 0U; j < kS; ++j) {
            double dot = 0.0;
            for (std::size_t d = 0U; d < kD; ++d) {
                dot += q[i * kD + d] * k[j * kD + d];
            }
            const double s = dot * scale + b_shared[i * kS + j];
            logits[j] = s;
            mx = std::max(mx, s);
        }
        double sum = 0.0;
        for (std::size_t j = 0U; j < kS; ++j) {
            const double e = std::exp(logits[j] - mx);
            p_out[i * kS + j] = e;
            sum += e;
        }
        for (std::size_t j = 0U; j < kS; ++j) {
            p_out[i * kS + j] /= sum;
        }
    }
}

// Evaluates scalar loss L = <out, d_out> and optionally computes all fused
// backward gradients matching v8_smoldiff_bwd.cu + v8_smolgen.cu verbatim.
double forward_and_optional_backward_f64(const RefInputs& in, RefGrads* grads) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(kD));

    std::array<double, kS * kD> q1_n{};
    std::array<double, kS * kD> q2_n{};
    std::array<double, kS * kD> k_n{};
    std::array<double, kS> rstd_q1{};
    std::array<double, kS> rstd_q2{};
    std::array<double, kS> rstd_k{};
    rmsnorm_rows_f64(in.q1, in.gamma_q1, q1_n, rstd_q1);
    rmsnorm_rows_f64(in.q2, in.gamma_q2, q2_n, rstd_q2);
    rmsnorm_rows_f64(in.k, in.gamma_k, k_n, rstd_k);

    std::array<double, kS * kS> b_shared{};
    compute_b_shared_f64(in, b_shared);

    std::array<double, kS * kS> p1{};
    std::array<double, kS * kS> p2{};
    softmax_rows_f64(q1_n, k_n, b_shared, scale, p1);
    softmax_rows_f64(q2_n, k_n, b_shared, scale, p2);

    std::array<double, kS> lam{};
    std::array<double, kS> g1{};
    std::array<double, kS * kS> p_eff{};
    for (std::size_t i = 0U; i < kS; ++i) {
        lam[i] = sigmoid_f64(in.lam_logit[i]);
        g1[i] = sigmoid_f64(in.g1_logit[i]);
        for (std::size_t j = 0U; j < kS; ++j) {
            const std::size_t ij = i * kS + j;
            p_eff[ij] = g1[i] * (p1[ij] - lam[i] * p2[ij]);
        }
    }

    double loss = 0.0;
    for (std::size_t i = 0U; i < kS; ++i) {
        for (std::size_t d = 0U; d < kD; ++d) {
            double o_id = 0.0;
            for (std::size_t j = 0U; j < kS; ++j) {
                o_id += p_eff[i * kS + j] * in.v[j * kD + d];
            }
            loss += o_id * in.d_out[i * kD + d];
        }
    }
    if (grads == nullptr) {
        return loss;
    }

    std::array<double, kS * kS> dp_raw{};
    for (std::size_t i = 0U; i < kS; ++i) {
        for (std::size_t j = 0U; j < kS; ++j) {
            double acc = 0.0;
            for (std::size_t d = 0U; d < kD; ++d) {
                acc += in.d_out[i * kD + d] * in.v[j * kD + d];
            }
            dp_raw[i * kS + j] = acc;
        }
    }

    std::array<double, kS * kS> ds1{};
    std::array<double, kS * kS> ds2{};
    grads->db_graph.fill(0.0);
    grads->dgen_out.fill(0.0);
    grads->dw_b.fill(0.0);
    for (std::size_t i = 0U; i < kS; ++i) {
        double dot1 = 0.0;
        double dot2 = 0.0;
        for (std::size_t j = 0U; j < kS; ++j) {
            const std::size_t ij = i * kS + j;
            dot1 += p1[ij] * dp_raw[ij];
            dot2 += p2[ij] * dp_raw[ij];
        }
        grads->dlam_logit[i] = (-g1[i] * dot2) * lam[i] * (1.0 - lam[i]);
        grads->dg1_logit[i] = (dot1 - lam[i] * dot2) * g1[i] * (1.0 - g1[i]);
        for (std::size_t j = 0U; j < kS; ++j) {
            const std::size_t ij = i * kS + j;
            const double s1_u = g1[i] * p1[ij] * (dp_raw[ij] - dot1);
            const double s2_u = (-g1[i] * lam[i]) * p2[ij] * (dp_raw[ij] - dot2);
            ds1[ij] = s1_u * scale;
            ds2[ij] = s2_u * scale;
            const double db = s1_u + s2_u;
            grads->db_shared[ij] = db;
            const auto edge = static_cast<std::size_t>(
                v8d::graph_edge_type_39x39(static_cast<int>(i), static_cast<int>(j))
            );
            grads->db_graph[edge] += db;
            if (in.use_smolgen) {
                for (std::size_t g = 0U; g < kG; ++g) {
                    const std::size_t wi = ij * kG + g;
                    grads->dgen_out[g] += db * in.w_b[wi];
                    grads->dw_b[wi] += db * in.gen_out[g];
                }
            }
        }
    }

    grads->dv.fill(0.0);
    for (std::size_t j = 0U; j < kS; ++j) {
        for (std::size_t d = 0U; d < kD; ++d) {
            double acc = 0.0;
            for (std::size_t i = 0U; i < kS; ++i) {
                acc += p_eff[i * kS + j] * in.d_out[i * kD + d];
            }
            grads->dv[j * kD + d] = acc;
        }
    }

    std::array<double, kS * kD> dq1_n{};
    std::array<double, kS * kD> dq2_n{};
    std::array<double, kS * kD> dk_n{};
    for (std::size_t i = 0U; i < kS; ++i) {
        for (std::size_t d = 0U; d < kD; ++d) {
            double a1 = 0.0;
            double a2 = 0.0;
            double ak = 0.0;
            for (std::size_t j = 0U; j < kS; ++j) {
                const std::size_t ij = i * kS + j;
                const std::size_t ji = j * kS + i;
                const std::size_t jd = j * kD + d;
                a1 += ds1[ij] * k_n[jd];
                a2 += ds2[ij] * k_n[jd];
                ak += ds1[ji] * q1_n[jd] + ds2[ji] * q2_n[jd];
            }
            const std::size_t id = i * kD + d;
            dq1_n[id] = a1;
            dq2_n[id] = a2;
            dk_n[id] = ak;
        }
    }

    rmsnorm_bwd_division_free_f64(dq1_n, in.q1, in.gamma_q1, rstd_q1, grads->dq1, grads->dgamma_q1);
    rmsnorm_bwd_division_free_f64(dq2_n, in.q2, in.gamma_q2, rstd_q2, grads->dq2, grads->dgamma_q2);
    rmsnorm_bwd_division_free_f64(dk_n, in.k, in.gamma_k, rstd_k, grads->dk, grads->dgamma_k);
    return loss;
}

template <std::size_t N>
double max_central_fd_err(
    const RefInputs& base,
    std::array<double, N> RefInputs::* field,
    const std::array<double, N>& analytic
) {
    double max_err = 0.0;
    for (std::size_t idx = 0U; idx < N; ++idx) {
        RefInputs pos = base;
        RefInputs neg = base;
        (pos.*field)[idx] += kFdEps;
        (neg.*field)[idx] -= kFdEps;
        const double num = (forward_and_optional_backward_f64(pos, nullptr) -
                            forward_and_optional_backward_f64(neg, nullptr)) /
            (2.0 * kFdEps);
        max_err = std::max(max_err, std::fabs(analytic[idx] - num));
    }
    return max_err;
}

TEST(V8AttnCpu, GraphEdgeLut39x39ExactCountsAndSymmetry) {
    std::array<int, static_cast<std::size_t>(v8d::kAttnGraphEdgeTypes)> counts{};
    int total = 0;
    for (int i = 0; i < v8::kV8SeqLen; ++i) {
        for (int j = 0; j < v8::kV8SeqLen; ++j) {
            const std::uint8_t e_ij = v8d::graph_edge_type_39x39(i, j);
            const std::uint8_t e_ji = v8d::graph_edge_type_39x39(j, i);
            ASSERT_LT(e_ij, static_cast<std::uint8_t>(v8d::kAttnGraphEdgeTypes));
            EXPECT_EQ(e_ij, e_ji) << "asymmetry at (" << i << ", " << j << ")";
            ++counts[e_ij];
            ++total;
        }
    }

    EXPECT_EQ(total, 1521);
    for (std::size_t e = 0U; e < v8d::kExpectedGraphEdgeCounts.size(); ++e) {
        EXPECT_EQ(counts[e], v8d::kExpectedGraphEdgeCounts[e]) << "edge_type=" << e;
    }

    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 0), 0U);  // self_loop
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 1), 1U);  // 1m-2m adj
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 2), 2U);  // 1m-3m kanchan
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 3), 3U);  // 1m-4m suji
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 4), 4U);  // 1m-5m flush
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 9), 5U);  // 1m-1p sanshoku
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 10), 6U);  // 1m-2p cross-suit adj
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 17), 7U);  // 1m-9p cross-suit terminal
    EXPECT_EQ(v8d::graph_edge_type_39x39(27, 28), 8U);  // E-S wind-wind
    EXPECT_EQ(v8d::graph_edge_type_39x39(31, 33), 9U);  // White-Red dragon-dragon
    EXPECT_EQ(v8d::graph_edge_type_39x39(27, 31), 10U);  // E-White wind-dragon
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 27), 10U);  // 1m-E terminal-honor
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 34), 11U);  // tile -> self seat 34
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 35), 12U);  // tile -> opp seat 35..37
    EXPECT_EQ(v8d::graph_edge_type_39x39(0, 38), 13U);  // tile -> match 38
    EXPECT_EQ(v8d::graph_edge_type_39x39(34, 36), 14U);  // seat -> seat
    EXPECT_EQ(v8d::graph_edge_type_39x39(34, 38), 15U);  // seat -> match

    for (int r = 0; r < v8::kV8SeqPad; ++r) {
        std::uint32_t seen_d = 0U;
        for (int c = 0; c < 8; ++c) {
            const int s = v8d::swiz_d64(r, c);
            ASSERT_GE(s, 0);
            ASSERT_LT(s, 8);
            seen_d |= (1U << static_cast<unsigned int>(s));
        }
        EXPECT_EQ(seen_d, 0xFFU);

        std::uint32_t seen_p = 0U;
        for (int t = 0; t < 6; ++t) {
            const int s = v8d::swiz_p48(r, t);
            ASSERT_GE(s, 0);
            ASSERT_LT(s, 6);
            seen_p |= (1U << static_cast<unsigned int>(s));
        }
        EXPECT_EQ(seen_p, 0x3FU);
    }
}

TEST(V8AttnCpu, GraphSmolDiffG1All11GradientsFiniteDiffFP64) {
    const RefInputs in = make_deterministic_inputs(true);
    RefGrads grads{};
    (void)forward_and_optional_backward_f64(in, &grads);

    EXPECT_LT(max_central_fd_err(in, &RefInputs::q1, grads.dq1), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::q2, grads.dq2), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::k, grads.dk), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::v, grads.dv), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::gamma_q1, grads.dgamma_q1), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::gamma_q2, grads.dgamma_q2), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::gamma_k, grads.dgamma_k), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::lam_logit, grads.dlam_logit), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::g1_logit, grads.dg1_logit), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::b_graph, grads.db_graph), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::gen_out, grads.dgen_out), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::w_b, grads.dw_b), kFdTol);
}

TEST(V8AttnCpu, DivisionFreeQkRmsNormBackwardSafeAtGammaZero) {
    RefInputs in = make_deterministic_inputs(true);
    in.gamma_q1.fill(0.0);
    in.gamma_q2[0] = 0.0;
    in.gamma_q2[3] = 0.0;
    in.gamma_k[2] = 0.0;
    in.gamma_k[7] = 0.0;

    RefGrads grads{};
    (void)forward_and_optional_backward_f64(in, &grads);

    for (double x : grads.dq1) {
        EXPECT_TRUE(std::isfinite(x));
        EXPECT_DOUBLE_EQ(x, 0.0);
    }
    double max_abs_dgq1 = 0.0;
    for (double x : grads.dgamma_q1) {
        EXPECT_TRUE(std::isfinite(x));
        max_abs_dgq1 = std::max(max_abs_dgq1, std::fabs(x));
    }
    EXPECT_GT(max_abs_dgq1, 1.0e-4);

    EXPECT_LT(max_central_fd_err(in, &RefInputs::q1, grads.dq1), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::q2, grads.dq2), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::k, grads.dk), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::gamma_q1, grads.dgamma_q1), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::gamma_q2, grads.dgamma_q2), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::gamma_k, grads.dgamma_k), kFdTol);
}

TEST(V8AttnCpu, QkClipScalesGammaNotWeightsAndNonnegAtomicMax) {
    constexpr float kTau = 100.0f;
    constexpr auto kDim = static_cast<std::size_t>(v8::kV8HeadDim);
    std::array<float, kDim> q_raw{};
    std::array<float, kDim> k_raw{};
    std::array<float, kDim> g_q{};
    std::array<float, kDim> g_k{};
    q_raw.fill(1.0f);
    k_raw.fill(1.0f);
    g_q.fill(5.0f);
    g_k.fill(5.0f);

    auto eval_qk_logit = [](const std::array<float, kDim>& q,
                            const std::array<float, kDim>& k,
                            const std::array<float, kDim>& gq,
                            const std::array<float, kDim>& gk) -> float {
        float sq_q = 0.0f;
        float sq_k = 0.0f;
        for (std::size_t d = 0U; d < kDim; ++d) {
            sq_q += q[d] * q[d];
            sq_k += k[d] * k[d];
        }
        const float rq = 1.0f / std::sqrt(sq_q / 64.0f + 1.0e-6f);
        const float rk = 1.0f / std::sqrt(sq_k / 64.0f + 1.0e-6f);
        float dot = 0.0f;
        for (std::size_t d = 0U; d < kDim; ++d) {
            dot += (q[d] * rq * gq[d]) * (k[d] * rk * gk[d]);
        }
        return dot * v8d::kAttnInvSqrtD;
    };

    const float s_before = eval_qk_logit(q_raw, k_raw, g_q, g_k);
    EXPECT_NEAR(s_before, 200.0f, 1.0e-3f);

    const float eta = v8d::compute_qk_clip_eta(s_before, kTau);
    EXPECT_NEAR(eta, std::sqrt(0.5f), 1.0e-5f);
    std::array<float, kDim> q_scaled = q_raw;
    std::array<float, kDim> k_scaled = k_raw;
    for (std::size_t d = 0U; d < kDim; ++d) {
        q_scaled[d] *= eta;
        k_scaled[d] *= eta;
    }
    EXPECT_NEAR(eval_qk_logit(q_scaled, k_scaled, g_q, g_k), s_before, 1.0e-3f);

    for (std::size_t d = 0U; d < kDim; ++d) {
        g_q[d] *= eta;
        g_k[d] *= eta;
    }
    EXPECT_NEAR(eval_qk_logit(q_raw, k_raw, g_q, g_k), kTau, 1.0e-3f);

    EXPECT_FLOAT_EQ(v8d::compute_qk_clip_eta(99.9f, kTau), 1.0f);
    EXPECT_FLOAT_EQ(v8d::compute_qk_clip_eta(-12.0f, kTau), 1.0f);

    const int e_neg50 = v8d::encode_nonneg_f32_for_atomic_max(-50.0f);
    const int e_neg1 = v8d::encode_nonneg_f32_for_atomic_max(-1.0f);
    const int e_zero = v8d::encode_nonneg_f32_for_atomic_max(0.0f);
    const int e_half = v8d::encode_nonneg_f32_for_atomic_max(0.5f);
    const int e_100 = v8d::encode_nonneg_f32_for_atomic_max(100.0f);
    const int e_150 = v8d::encode_nonneg_f32_for_atomic_max(150.0f);
    EXPECT_EQ(e_neg50, 0);
    EXPECT_EQ(e_neg1, 0);
    EXPECT_EQ(e_zero, 0);
    EXPECT_LT(e_zero, e_half);
    EXPECT_LT(e_half, e_100);
    EXPECT_LT(e_100, e_150);
}

TEST(V8AttnCpu, SmolgenBiasFwdAndBwdNullGenOutAblation) {
    const RefInputs in = make_deterministic_inputs(false);
    std::array<double, kS * kS> b_shared{};
    compute_b_shared_f64(in, b_shared);
    for (std::size_t i = 0U; i < kS; ++i) {
        for (std::size_t j = 0U; j < kS; ++j) {
            const auto edge = static_cast<std::size_t>(
                v8d::graph_edge_type_39x39(static_cast<int>(i), static_cast<int>(j))
            );
            EXPECT_DOUBLE_EQ(b_shared[i * kS + j], in.b_graph[edge]);
        }
    }

    RefGrads grads{};
    (void)forward_and_optional_backward_f64(in, &grads);
    for (double x : grads.dgen_out) {
        EXPECT_DOUBLE_EQ(x, 0.0);
    }
    for (double x : grads.dw_b) {
        EXPECT_DOUBLE_EQ(x, 0.0);
    }
    EXPECT_LT(max_central_fd_err(in, &RefInputs::b_graph, grads.db_graph), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::q1, grads.dq1), kFdTol);
    EXPECT_LT(max_central_fd_err(in, &RefInputs::v, grads.dv), kFdTol);
}

}  // namespace
