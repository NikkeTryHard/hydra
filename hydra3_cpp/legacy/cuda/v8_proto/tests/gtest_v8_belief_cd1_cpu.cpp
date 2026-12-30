#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

#include "../../../../cuda/detail/v8_cd1_schur_common.cuh"
#include "hydra3/kernels/v8_belief_cd1.cuh"

namespace {

using hydra3::kernels::v8::kCd1Faces37;
using hydra3::kernels::v8::kCd1StateFloats;
using hydra3::kernels::v8::kCd1Zones;
using hydra3::kernels::v8::detail::make_laplacian_schur4;
using hydra3::kernels::v8::detail::solve_spd_4x4_cholesky;

using Mat4x37 = std::array<double, static_cast<std::size_t>(kCd1StateFloats)>;
using Vec4 = std::array<double, static_cast<std::size_t>(kCd1Zones)>;
using Vec37 = std::array<double, static_cast<std::size_t>(kCd1Faces37)>;

std::size_t idx4x37(int row, int col) noexcept {
    return static_cast<std::size_t>(row) * static_cast<std::size_t>(kCd1Faces37) +
        static_cast<std::size_t>(col);
}

// Host-side FP64 reference mirroring v8_cd1_bregman_dykstra_4x37_fwd_kernel.
Mat4x37 cd1_bregman_fwd_ref(
    const Mat4x37& logits,
    const Vec4& r,
    const Vec37& u,
    const Mat4x37* cap_opt,
    int max_iters,
    double tol
) {
    Mat4x37 z{};
    Mat4x37 q{};
    std::array<bool, static_cast<std::size_t>(kCd1StateFloats)> act{};
    for (int i = 0; i < kCd1Zones; ++i) {
        const auto ri = r[static_cast<std::size_t>(i)];
        for (int j = 0; j < kCd1Faces37; ++j) {
            const auto id = idx4x37(i, j);
            const auto uj = u[static_cast<std::size_t>(j)];
            const bool cap_ok = (cap_opt == nullptr) || ((*cap_opt)[id] > 0.0);
            act[id] = (ri > 0.0) && (uj > 0.0) && cap_ok;
            z[id] = act[id] ? logits[id] : 0.0;
        }
    }

    for (int iter = 0; iter < max_iters; ++iter) {
        for (int i = 0; i < kCd1Zones; ++i) {
            const auto ri = r[static_cast<std::size_t>(i)];
            if (ri <= 0.0) {
                continue;
            }
            double m = -std::numeric_limits<double>::max();
            bool any = false;
            for (int j = 0; j < kCd1Faces37; ++j) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    m = std::max(m, z[id]);
                    any = true;
                }
            }
            if (!any) {
                continue;
            }
            double s = 0.0;
            for (int j = 0; j < kCd1Faces37; ++j) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    s += std::exp(z[id] - m);
                }
            }
            const double delta = std::log(ri) - (m + std::log(std::max(s, 1.0e-300)));
            for (int j = 0; j < kCd1Faces37; ++j) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    z[id] += delta;
                }
            }
        }

        for (int j = 0; j < kCd1Faces37; ++j) {
            const auto uj = u[static_cast<std::size_t>(j)];
            if (uj <= 0.0) {
                continue;
            }
            double m = -std::numeric_limits<double>::max();
            bool any = false;
            for (int i = 0; i < kCd1Zones; ++i) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    m = std::max(m, z[id]);
                    any = true;
                }
            }
            if (!any) {
                continue;
            }
            double s = 0.0;
            for (int i = 0; i < kCd1Zones; ++i) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    s += std::exp(z[id] - m);
                }
            }
            const double gamma = std::log(uj) - (m + std::log(std::max(s, 1.0e-300)));
            for (int i = 0; i < kCd1Zones; ++i) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    z[id] += gamma;
                }
            }
        }

        if (cap_opt != nullptr) {
            for (std::size_t id = 0; id < z.size(); ++id) {
                if (act[id]) {
                    const double y = z[id] + q[id];
                    const double z_new = std::min(y, std::log((*cap_opt)[id]));
                    q[id] = std::max(0.0, y - z_new);
                    z[id] = z_new;
                }
            }
        }

        double max_err = 0.0;
        for (int i = 0; i < kCd1Zones; ++i) {
            double rs = 0.0;
            for (int j = 0; j < kCd1Faces37; ++j) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    rs += std::exp(z[id]);
                }
            }
            max_err = std::max(max_err, std::abs(rs - r[static_cast<std::size_t>(i)]));
        }
        for (int j = 0; j < kCd1Faces37; ++j) {
            double cs = 0.0;
            for (int i = 0; i < kCd1Zones; ++i) {
                const auto id = idx4x37(i, j);
                if (act[id]) {
                    cs += std::exp(z[id]);
                }
            }
            max_err = std::max(max_err, std::abs(cs - u[static_cast<std::size_t>(j)]));
        }
        if (max_err <= tol) {
            break;
        }
    }

    Mat4x37 probs{};
    for (std::size_t id = 0; id < probs.size(); ++id) {
        if (act[id]) {
            double p = std::exp(z[id]);
            if (cap_opt != nullptr) {
                p = std::min(p, (*cap_opt)[id]);
            }
            probs[id] = p;
        }
    }
    return probs;
}

// Host-side reference mirroring v8_cd1_schur_4x4_vjp_bwd_kernel via shared Cholesky.
template <typename Real>
Mat4x37 cd1_schur_bwd_ref(
    const Mat4x37& probs,
    const Vec4& r,
    const Vec37& u,
    const Mat4x37* cap_opt,
    const Mat4x37& d_in,
    bool fused_kl,
    Real damp,
    Real box_eps
) {
    std::array<Real, static_cast<std::size_t>(kCd1StateFloats)> w{};
    std::array<Real, static_cast<std::size_t>(kCd1StateFloats)> h{};
    std::array<Real, static_cast<std::size_t>(kCd1Faces37)> inv_u{};
    std::array<Real, static_cast<std::size_t>(kCd1Faces37)> c_sum{};

    for (int j = 0; j < kCd1Faces37; ++j) {
        const bool col_act = u[static_cast<std::size_t>(j)] > 0.0;
        std::array<bool, static_cast<std::size_t>(kCd1Zones)> is_free{};
        Real uj_free = Real(0);
        for (int i = 0; i < kCd1Zones; ++i) {
            const auto id = idx4x37(i, j);
            const auto p = static_cast<Real>(probs[id]);
            const bool row_act = r[static_cast<std::size_t>(i)] > 0.0;
            bool ok = row_act && col_act;
            if (ok && (cap_opt != nullptr)) {
                const auto cap = static_cast<Real>((*cap_opt)[id]);
                ok = (cap > Real(0)) && (p < (cap - box_eps));
            }
            is_free[static_cast<std::size_t>(i)] = ok;
            w[id] = ok ? std::max(p, Real(0)) : Real(0);
            uj_free += w[id];
        }
        inv_u[static_cast<std::size_t>(j)] = (uj_free > Real(0)) ? (Real(1) / uj_free) : Real(0);
        Real cj = Real(0);
        for (int i = 0; i < kCd1Zones; ++i) {
            const auto id = idx4x37(i, j);
            const auto g = static_cast<Real>(d_in[id]);
            if (fused_kl) {
                h[id] =
                    (is_free[static_cast<std::size_t>(i)] && (uj_free > Real(0))) ? -g : Real(0);
            } else {
                h[id] = w[id] * g;
            }
            cj += h[id];
        }
        c_sum[static_cast<std::size_t>(j)] = cj;
    }

    Real s01 = Real(0);
    Real s02 = Real(0);
    Real s03 = Real(0);
    Real s12 = Real(0);
    Real s13 = Real(0);
    Real s23 = Real(0);
    std::array<Real, static_cast<std::size_t>(kCd1Zones)> b{};
    for (int j = 0; j < kCd1Faces37; ++j) {
        const Real iu = inv_u[static_cast<std::size_t>(j)];
        const Real w0 = w[idx4x37(0, j)];
        const Real w1 = w[idx4x37(1, j)];
        const Real w2 = w[idx4x37(2, j)];
        const Real w3 = w[idx4x37(3, j)];
        s01 -= w0 * w1 * iu;
        s02 -= w0 * w2 * iu;
        s03 -= w0 * w3 * iu;
        s12 -= w1 * w2 * iu;
        s13 -= w1 * w3 * iu;
        s23 -= w2 * w3 * iu;
        const Real cj = c_sum[static_cast<std::size_t>(j)];
        b[0] += -h[idx4x37(0, j)] + w0 * cj * iu;
        b[1] += -h[idx4x37(1, j)] + w1 * cj * iu;
        b[2] += -h[idx4x37(2, j)] + w2 * cj * iu;
        b[3] += -h[idx4x37(3, j)] + w3 * cj * iu;
    }

    const auto sys =
        make_laplacian_schur4(s01, s02, s03, s12, s13, s23, b[0], b[1], b[2], b[3], damp);
    const auto mu = solve_spd_4x4_cholesky(sys);
    const std::array<Real, static_cast<std::size_t>(kCd1Zones)> mu_arr{mu.x0, mu.x1, mu.x2, mu.x3};

    Mat4x37 d_logits{};
    for (int j = 0; j < kCd1Faces37; ++j) {
        const Real iu = inv_u[static_cast<std::size_t>(j)];
        const Real dot_w_mu = w[idx4x37(0, j)] * mu.x0 + w[idx4x37(1, j)] * mu.x1 +
            w[idx4x37(2, j)] * mu.x2 + w[idx4x37(3, j)] * mu.x3;
        const Real nu = -(c_sum[static_cast<std::size_t>(j)] + dot_w_mu) * iu;
        for (int i = 0; i < kCd1Zones; ++i) {
            const auto id = idx4x37(i, j);
            d_logits[id] =
                static_cast<double>(h[id] + w[id] * (mu_arr[static_cast<std::size_t>(i)] + nu));
        }
    }
    return d_logits;
}

Vec37 make_midgame_unseen_37() {
    // 31 normal faces (<=4), 3 black-5s at indices 4/13/22 (<=3), 3 red-5s at 34..36 (<=1),
    // and 10 kabe/visible zero-count columns.
    Vec37 u{};
    for (int j = 0; j < kCd1Faces37; ++j) {
        if (j == 4 || j == 13 || j == 22) {
            u[static_cast<std::size_t>(j)] = (j == 22) ? 2.0 : 3.0;
        } else if (j >= 34) {
            u[static_cast<std::size_t>(j)] = (j == 36) ? 0.0 : 1.0;
        } else if ((j >= 23 && j <= 31)) {
            u[static_cast<std::size_t>(j)] = 0.0;
        } else {
            u[static_cast<std::size_t>(j)] = ((j % 3) == 0) ? 4.0 : 3.0;
        }
    }
    return u;
}

Mat4x37 make_deterministic_matrix(double seed_shift, double scale) {
    Mat4x37 m{};
    for (int i = 0; i < kCd1Zones; ++i) {
        for (int j = 0; j < kCd1Faces37; ++j) {
            const double angle =
                seed_shift + static_cast<double>(i * 19 + j * 7 + (i + 1) * (j + 3));
            m[idx4x37(i, j)] = scale * std::sin(angle) + 0.35 * scale * std::cos(0.5 * angle);
        }
    }
    return m;
}

double check_central_fd_max_err(
    const Mat4x37& logits,
    const Vec4& r,
    const Vec37& u,
    const Mat4x37* cap_opt,
    const Mat4x37& g
) {
    const auto p = cd1_bregman_fwd_ref(logits, r, u, cap_opt, 1200, 1.0e-13);
    const auto d_ana = cd1_schur_bwd_ref<double>(p, r, u, cap_opt, g, false, 1.0e-10, 1.0e-5);
    constexpr double kEps = 1.0e-6;
    double max_err = 0.0;
    for (int i = 0; i < kCd1Zones; ++i) {
        for (int j = 0; j < kCd1Faces37; ++j) {
            if (u[static_cast<std::size_t>(j)] <= 0.0) {
                continue;
            }
            const auto id = idx4x37(i, j);
            Mat4x37 lp = logits;
            Mat4x37 lm = logits;
            lp[id] += kEps;
            lm[id] -= kEps;
            const auto pp = cd1_bregman_fwd_ref(lp, r, u, cap_opt, 1200, 1.0e-13);
            const auto pm = cd1_bregman_fwd_ref(lm, r, u, cap_opt, 1200, 1.0e-13);
            double dot_diff = 0.0;
            for (std::size_t k = 0; k < pp.size(); ++k) {
                dot_diff += g[k] * (pp[k] - pm[k]);
            }
            const double fd = dot_diff / (2.0 * kEps);
            max_err = std::max(max_err, std::abs(d_ana[id] - fd));
        }
    }
    return max_err;
}

TEST(V8BeliefCd1Cpu, Conservation37IdentityAndGenbutsuOwnershipPreserved) {
    const Vec37 u = make_midgame_unseen_37();
    double total = 0.0;
    for (int j = 0; j < kCd1Faces37; ++j) {
        const double uj = u[static_cast<std::size_t>(j)];
        if (j == 4 || j == 13 || j == 22) {
            EXPECT_LE(uj, 3.0);
        } else if (j >= 34) {
            EXPECT_LE(uj, 1.0);
        } else {
            EXPECT_LE(uj, 4.0);
        }
        total += uj;
    }
    const Vec4 r{13.0, 13.0, 10.0, total - 36.0};
    const Mat4x37 logits = make_deterministic_matrix(0.7, 0.9);
    const Mat4x37 probs = cd1_bregman_fwd_ref(logits, r, u, nullptr, 100, 1.0e-10);

    for (int i = 0; i < kCd1Zones; ++i) {
        double rs = 0.0;
        for (int j = 0; j < kCd1Faces37; ++j) {
            const double val = probs[idx4x37(i, j)];
            EXPECT_GE(val, 0.0);
            EXPECT_TRUE(std::isfinite(val));
            rs += val;
        }
        EXPECT_NEAR(rs, r[static_cast<std::size_t>(i)], 1.0e-8);
    }
    for (int j = 0; j < kCd1Faces37; ++j) {
        double cs = 0.0;
        for (int i = 0; i < kCd1Zones; ++i) {
            cs += probs[idx4x37(i, j)];
        }
        EXPECT_NEAR(cs, u[static_cast<std::size_t>(j)], 1.0e-8);
        if (u[static_cast<std::size_t>(j)] == 0.0) {
            for (int i = 0; i < kCd1Zones; ++i) {
                EXPECT_DOUBLE_EQ(probs[idx4x37(i, j)], 0.0);
            }
        }
    }

    // KILL-06 genbutsu invariant: with box_cap_4x37_opt == nullptr, Opp1 retains
    // strictly positive ownership on public genbutsu tile 3m (face index 2).
    EXPECT_GT(probs[idx4x37(0, 2)], 0.05);
}

TEST(V8BeliefCd1Cpu, SchurVjpMatchesCentralFdAcrossKComp1To4AndActiveBoxFaces) {
    const Vec37 u = make_midgame_unseen_37();
    const double total = std::accumulate(u.begin(), u.end(), 0.0);
    const Vec4 r{13.0, 13.0, 10.0, total - 36.0};
    const Mat4x37 logits = make_deterministic_matrix(1.3, 0.8);
    const Mat4x37 g = make_deterministic_matrix(4.2, 0.7);

    // k_comp = 1 unconstrained.
    EXPECT_LT(check_central_fd_max_err(logits, r, u, nullptr, g), 1.0e-7);

    // k_comp = 1 with active upper box clamps + hard structural zero cap.
    Mat4x37 cap_active{};
    for (int i = 0; i < kCd1Zones; ++i) {
        for (int j = 0; j < kCd1Faces37; ++j) {
            cap_active[idx4x37(i, j)] = u[static_cast<std::size_t>(j)];
        }
    }
    cap_active[idx4x37(0, 0)] = 0.5;
    cap_active[idx4x37(1, 3)] = 0.25;
    cap_active[idx4x37(2, 5)] = 0.0;
    Mat4x37 logits_box = logits;
    logits_box[idx4x37(0, 0)] += 4.5;
    logits_box[idx4x37(1, 3)] += 4.5;
    const auto p_box = cd1_bregman_fwd_ref(logits_box, r, u, &cap_active, 1200, 1.0e-13);
    EXPECT_NEAR(p_box[idx4x37(0, 0)], 0.5, 1.0e-9);
    EXPECT_DOUBLE_EQ(p_box[idx4x37(2, 5)], 0.0);
    const auto d_box =
        cd1_schur_bwd_ref<double>(p_box, r, u, &cap_active, g, false, 1.0e-10, 1.0e-5);
    EXPECT_DOUBLE_EQ(d_box[idx4x37(0, 0)], 0.0);
    EXPECT_DOUBLE_EQ(d_box[idx4x37(2, 5)], 0.0);
    EXPECT_LT(check_central_fd_max_err(logits_box, r, u, &cap_active, g), 1.0e-7);

    // k_comp = 2 ({0,1} | {2,3}), k_comp = 3 ({0} | {1,2} | {3}), k_comp = 4 (isolated).
    Vec37 u_split{};
    for (int j = 0; j < 16; ++j) {
        u_split[static_cast<std::size_t>(j)] = 2.0;
    }
    const Vec4 r_split{8.0, 8.0, 8.0, 8.0};
    Mat4x37 cap_k2{};
    Mat4x37 cap_k3{};
    Mat4x37 cap_k4{};
    for (int j = 0; j < 16; ++j) {
        if (j < 8) {
            cap_k2[idx4x37(0, j)] = 2.0;
            cap_k2[idx4x37(1, j)] = 2.0;
        } else {
            cap_k2[idx4x37(2, j)] = 2.0;
            cap_k2[idx4x37(3, j)] = 2.0;
        }
        if (j < 4) {
            cap_k3[idx4x37(0, j)] = 2.0;
            cap_k4[idx4x37(0, j)] = 2.0;
        } else if (j < 12) {
            cap_k3[idx4x37(1, j)] = 2.0;
            cap_k3[idx4x37(2, j)] = 2.0;
            cap_k4[idx4x37(j < 8 ? 1 : 2, j)] = 2.0;
        } else {
            cap_k3[idx4x37(3, j)] = 2.0;
            cap_k4[idx4x37(3, j)] = 2.0;
        }
    }
    EXPECT_LT(check_central_fd_max_err(logits, r_split, u_split, &cap_k2, g), 1.0e-6);
    EXPECT_LT(check_central_fd_max_err(logits, r_split, u_split, &cap_k3, g), 1.0e-6);
    EXPECT_LT(check_central_fd_max_err(logits, r_split, u_split, &cap_k4, g), 1.0e-9);
}

TEST(V8BeliefCd1Cpu, PoleFreeFusedKlUnderflowAtLogitNeg120AndFp32Parity) {
    const Vec37 u = make_midgame_unseen_37();
    const double total = std::accumulate(u.begin(), u.end(), 0.0);
    const Vec4 r{13.0, 13.0, 10.0, total - 36.0};
    Mat4x37 logits = make_deterministic_matrix(2.1, 0.7);
    logits[idx4x37(0, 0)] = -120.0;

    const auto p64 = cd1_bregman_fwd_ref(logits, r, u, nullptr, 500, 1.0e-13);
    Mat4x37 p32_as_f64{};
    for (std::size_t k = 0; k < p64.size(); ++k) {
        const auto narrowed = static_cast<float>(p64[k]);
        p32_as_f64[k] = static_cast<double>(narrowed);
    }
    ASSERT_DOUBLE_EQ(p32_as_f64[idx4x37(0, 0)], 0.0);

    Mat4x37 target_underflow{};
    target_underflow[idx4x37(0, 0)] = 1.0;
    const auto d_kl_f32 = cd1_schur_bwd_ref<
        float>(p32_as_f64, r, u, nullptr, target_underflow, true, 1.0e-6f, 1.0e-6f);
    for (const double val : d_kl_f32) {
        EXPECT_TRUE(std::isfinite(val));
    }
    EXPECT_NEAR(d_kl_f32[idx4x37(0, 0)], -1.0, 1.0e-5);
    for (int i = 0; i < kCd1Zones; ++i) {
        double rs = 0.0;
        for (int j = 0; j < kCd1Faces37; ++j) {
            rs += d_kl_f32[idx4x37(i, j)];
        }
        EXPECT_NEAR(rs, 0.0, 1.0e-4);
    }
    for (int j = 0; j < kCd1Faces37; ++j) {
        double cs = 0.0;
        for (int i = 0; i < kCd1Zones; ++i) {
            cs += d_kl_f32[idx4x37(i, j)];
        }
        EXPECT_NEAR(cs, 0.0, 1.0e-5);
    }

    // Verify FP32 default-damped Schur matches FP64 reference closely on normal logits.
    const Mat4x37 normal_logits = make_deterministic_matrix(3.4, 0.6);
    const Mat4x37 g = make_deterministic_matrix(5.1, 0.5);
    const auto p_norm = cd1_bregman_fwd_ref(normal_logits, r, u, nullptr, 500, 1.0e-13);
    const auto d_f64 = cd1_schur_bwd_ref<double>(p_norm, r, u, nullptr, g, false, 1.0e-10, 1.0e-6);
    const auto d_f32 = cd1_schur_bwd_ref<float>(p_norm, r, u, nullptr, g, false, 1.0e-6f, 1.0e-6f);
    double max_fp32_diff = 0.0;
    for (std::size_t k = 0; k < d_f64.size(); ++k) {
        max_fp32_diff = std::max(max_fp32_diff, std::abs(d_f64[k] - d_f32[k]));
    }
    EXPECT_LT(max_fp32_diff, 2.0e-6);
}

TEST(V8BeliefCd1Cpu, PoleFreeFusedKlGeneralIntegerTargetsMatchesCentralFd) {
    const Vec37 u = make_midgame_unseen_37();
    const double total = std::accumulate(u.begin(), u.end(), 0.0);
    const Vec4 r{13.0, 13.0, 10.0, total - 36.0};
    const Mat4x37 logits = make_deterministic_matrix(0.45, 0.75);
    const auto p = cd1_bregman_fwd_ref(logits, r, u, nullptr, 1200, 1.0e-13);

    // Deterministic feasible integer target counts T_ij matching r and u exactly.
    Mat4x37 targets{};
    Vec4 rem = r;
    for (int j = 0; j < kCd1Faces37; ++j) {
        int cnt = static_cast<int>(std::llround(u[static_cast<std::size_t>(j)]));
        for (int c = 0; c < cnt; ++c) {
            const int start_zone = (j + c) % kCd1Zones;
            for (int offset = 0; offset < kCd1Zones; ++offset) {
                const int z = (start_zone + offset) % kCd1Zones;
                if (rem[static_cast<std::size_t>(z)] >= 1.0) {
                    targets[idx4x37(z, j)] += 1.0;
                    rem[static_cast<std::size_t>(z)] -= 1.0;
                    break;
                }
            }
        }
    }

    const auto d_kl = cd1_schur_bwd_ref<double>(p, r, u, nullptr, targets, true, 1.0e-10, 1.0e-6);
    constexpr double kEps = 1.0e-6;
    double max_err = 0.0;
    for (int i = 0; i < kCd1Zones; ++i) {
        for (int j = 0; j < kCd1Faces37; ++j) {
            if (u[static_cast<std::size_t>(j)] <= 0.0) {
                continue;
            }
            const auto id = idx4x37(i, j);
            Mat4x37 lp = logits;
            Mat4x37 lm = logits;
            lp[id] += kEps;
            lm[id] -= kEps;
            const auto pp = cd1_bregman_fwd_ref(lp, r, u, nullptr, 1200, 1.0e-13);
            const auto pm = cd1_bregman_fwd_ref(lm, r, u, nullptr, 1200, 1.0e-13);
            double loss_p = 0.0;
            double loss_m = 0.0;
            for (std::size_t k = 0; k < targets.size(); ++k) {
                if (targets[k] > 0.0) {
                    loss_p -= targets[k] * std::log(std::max(pp[k], 1.0e-300));
                    loss_m -= targets[k] * std::log(std::max(pm[k], 1.0e-300));
                }
            }
            const double fd = (loss_p - loss_m) / (2.0 * kEps);
            max_err = std::max(max_err, std::abs(d_kl[id] - fd));
        }
    }
    EXPECT_LT(max_err, 1.0e-7);
}

}  // namespace
