// Host parity, edge-case regression, and 1T throughput test for v8_bernoulli_ep_batch.hpp:
// 1-D pooling (f64/u8), 4-D/7-D KKT <= 1e-12 across tau in {0.25, 2.0, 20.0}, collinear/conflicting
// constraints, right-sided TR root regression & eta_ess sweep, q in {0, 1}, subnormal/overflow
// priors, NaN-in-phi at invalid worlds, fail() output zeroing, m_per_root bounds, K=600 aligned
// nothrow heap fallback, and G=128 x K=192 x M=7 1T benchmark.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "v8_bernoulli_ep_batch.hpp"

namespace {

using namespace hydra3::v8_bep;

double u01(std::uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = (s ^ (s >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return static_cast<double>((z ^ (z >> 31U)) >> 11U) * (1.0 / 9007199254740992.0);
}

void req(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::vector<double> make_prior(std::uint64_t& rng, std::size_t kw, std::size_t n_inv) {
    std::vector<double> p(kw, 0.0);
    double sum = 0.0;
    for (std::size_t k = 0; k < kw - n_inv; ++k) {
        p[k] = -std::log(std::max(u01(rng), 1.0e-12));
        sum += p[k];
    }
    for (double& v : p) {
        v /= sum;
    }
    return p;
}

BernoulliEpOneResult verify_ep(
    const std::vector<double>& p0,
    const std::vector<double>& phi,
    int mc,
    const double* q,
    const double* tau,
    double eta,
    bool uncon
) {
    const std::size_t kw = p0.size();
    std::vector<double> dlw(kw, 0.0), pt(kw, 0.0), pr(kw, 0.0);
    const auto* dp = p0.data();
    const auto* df = phi.data();
    const auto r = solve_bernoulli_ep_one(
        dp,
        df,
        static_cast<int>(kw),
        mc,
        q,
        tau,
        eta,
        dlw.data(),
        40,
        1.0e-13,
        pt.data()
    );
    req(r.converged && r.duality_gap <= 1.0e-12, "converge / duality_gap <= 1e-12");

    double zm = -std::numeric_limits<double>::infinity(), sex = 0.0, kl = 0.0, s2 = 0.0;
    for (std::size_t k = 0; k < kw; ++k) {
        if (p0[k] > 0.0) {
            pr[k] = std::log(p0[k]) + dlw[k];
            zm = std::max(zm, pr[k]);
        }
    }
    for (std::size_t k = 0; k < kw; ++k) {
        if (p0[k] > 0.0) {
            pr[k] = std::exp(pr[k] - zm);
            sex += pr[k];
        }
    }
    for (std::size_t k = 0; k < kw; ++k) {
        if (p0[k] > 0.0) {
            pr[k] /= sex;
            req(std::abs(pr[k] - pt[k]) <= 1.0e-12, "p_tilde vs delta_lw");
            kl += pr[k] * std::log(pr[k] / p0[k]);
            s2 += pr[k] * pr[k];
        } else {
            req(pt[k] == 0.0, "invalid world zero mass");
        }
    }
    req(std::abs(kl - r.kl_div) <= 1.0e-12, "KL mismatch");
    req(std::abs((1.0 / s2) - r.ess_after) <= 1.0e-10, "ESS mismatch");
    if (!uncon) {
        req(r.trust_region_active && r.kl_div <= eta + 1.0e-14, "TR cap");
        req(std::abs(r.kl_div - eta) <= 1.0e-12, "TR root");
        return r;
    }
    req(!r.trust_region_active && r.ray_scale == 1.0, "unexpected TR");
    for (int d = 0; d < mc; ++d) {
        const auto du = static_cast<std::size_t>(d);
        double mu0 = 0.0, mud = 0.0, var0 = 0.0;
        for (std::size_t k = 0; k < kw; ++k) {
            mu0 += p0[k] * phi[du * kw + k];
            mud += pr[k] * phi[du * kw + k];
        }
        for (std::size_t k = 0; k < kw; ++k) {
            const double diff = phi[du * kw + k] - mu0;
            var0 += p0[k] * diff * diff;
        }
        if (tau[d] > 0.0 && std::isfinite(1.0 / tau[d]) && var0 > 1.0e-15) {
            const double qc = std::clamp(q[d], kDefaultQEps, 1.0 - kDefaultQEps);
            double qk = 0.0, om = 0.0;
            detail::stable_sigmoid(std::log(qc / (1.0 - qc)) - r.lam_eff[du] / tau[d], qk, om);
            req(std::abs(mud - qk) <= 1.0e-12, "KKT stationarity");
        }
    }
    return r;
}

void test_accuracy(std::uint64_t& rng) {
    constexpr int kK = 192;
    constexpr std::size_t kKu = kK;
    const double kInf = std::numeric_limits<double>::infinity();
    const double taus[3] = {0.25, 2.0, 20.0};
    const auto p0 = make_prior(rng, kKu, 10);

    // 1-D exact Bayesian log-odds pooling + double vs uint8_t parity.
    std::vector<double> phi1(kKu, 0.0), df(kKu, 0.0), du(kKu, 0.0);
    std::vector<std::uint8_t> phi1_u8(kKu, 0U);
    double mu0 = 0.0;
    for (std::size_t k = 0; k < kKu; ++k) {
        phi1_u8[k] = (k == 0) ? 1U : ((k == 1) ? 0U : ((u01(rng) < 0.17) ? 1U : 0U));
        phi1[k] = static_cast<double>(phi1_u8[k]);
        mu0 += p0[k] * phi1[k];
    }
    const double q1 = 0.43, l0 = std::log(mu0 / (1.0 - mu0)), lq = std::log(q1 / (1.0 - q1));
    for (double tv : taus) {
        const auto rf = verify_ep(p0, phi1, 1, &q1, &tv, kInf, true);
        const auto r1 =
            solve_bernoulli_ep_one(p0.data(), phi1.data(), kK, 1, &q1, &tv, kInf, df.data());
        const auto ru =
            solve_bernoulli_ep_one(p0.data(), phi1_u8.data(), kK, 1, &q1, &tv, kInf, du.data());
        req(std::abs(rf.lam_eff[0] - (tv / (1.0 + tv)) * (lq - l0)) <= 1.0e-12, "1-D lam");
        req(std::abs(rf.mu_tilde[0] - 1.0 / (1.0 + std::exp(-(l0 + tv * lq) / (1.0 + tv)))) <=
                1.0e-12,
            "1-D mu");
        req(std::abs(r1.lam_eff[0] - ru.lam_eff[0]) <= 1.0e-14, "u8 lam");
        for (std::size_t k = 0; k < kKu; ++k) {
            req(std::abs(df[k] - du[k]) <= 1.0e-14, "u8 dlw");
        }
    }

    // 4-D Ron, 7-D Ron+Tenpai, and active trust-region eta_ess in {0.0, 0.05, 0.35, 0.70}.
    for (int m : {4, 7}) {
        std::vector<double> phi(static_cast<std::size_t>(m) * kKu, 0.0);
        double q[kMaxConstraints]{};
        for (int d = 0; d < m; ++d) {
            const double pr = 0.08 + 0.09 * d;
            for (std::size_t k = 0; k < kKu; ++k) {
                phi[static_cast<std::size_t>(d) * kKu + k] =
                    (k == 0) ? 1.0 : ((k == 1) ? 0.0 : ((u01(rng) < pr) ? 1.0 : 0.0));
            }
            q[d] = std::clamp(pr + ((d % 2 == 0) ? 0.14 : -0.05), 0.03, 0.92);
        }
        for (double tv : taus) {
            const double ta[7] = {tv, tv, tv, tv, tv, tv, tv};
            verify_ep(p0, phi, m, q, ta, kInf, true);
        }
        if (m == 7) {
            const double qe[7] = {0.82, 0.02, 0.86, 0.03, 0.90, 0.05, 0.88};
            const double te[7] = {4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0};
            double prev_s = -1.0;
            for (double eta : {0.0, 0.05, 0.35, 0.70}) {
                const auto r = verify_ep(p0, phi, 7, qe, te, eta, false);
                req(r.ray_scale > prev_s, "ray_scale monotone");
                prev_s = r.ray_scale;
            }
        }
    }

    // Collinear & conflicting constraints (identical and complementary indicators).
    std::vector<double> phi_c(4U * kKu, 0.0);
    for (std::size_t k = 0; k < kKu; ++k) {
        const double b0 = (u01(rng) < 0.30) ? 1.0 : 0.0, b2 = (u01(rng) < 0.45) ? 1.0 : 0.0;
        phi_c[k] = phi_c[kKu + k] = b0;
        phi_c[2U * kKu + k] = b2;
        phi_c[3U * kKu + k] = 1.0 - b2;
    }
    const double qc[4] = {0.06, 0.91, 0.85, 0.85};
    for (double tv : taus) {
        const double ta[4] = {tv, tv, tv, tv};
        verify_ep(p0, phi_c, 4, qc, ta, kInf, true);
    }

    // Degenerate zero-mass, constant, zero-tau, all-constant, and K=600 heap fallback.
    constexpr std::size_t kBig = 600;
    const auto p_big = make_prior(rng, kBig, 20);
    std::vector<double> phi_d(5U * kBig, 0.0);
    for (std::size_t k = 0; k < kBig; ++k) {
        phi_d[kBig + k] = 1.0;
        phi_d[2U * kBig + k] = (k >= kBig - 20) ? 1.0 : 0.0;
        phi_d[3U * kBig + k] = (u01(rng) < 0.25) ? 1.0 : 0.0;
        phi_d[4U * kBig + k] = (u01(rng) < 0.35) ? 1.0 : 0.0;
    }
    const double qd[5] = {0.20, 0.80, 0.50, 0.60, 0.65}, td[5] = {2.0, 2.0, 2.0, 0.0, 2.0};
    const auto rd = verify_ep(p_big, phi_d, 5, qd, td, kInf, true);
    req(rd.n_active == 1 && rd.lam_eff[0] == 0.0 && rd.lam_eff[3] == 0.0, "degenerate inactive");
    req(verify_ep(p_big, phi_d, 3, qd, td, kInf, true).n_active == 0, "all-constant root");
}

void test_audit_regressions() {
    const double kInf = std::numeric_limits<double>::infinity();
    const double kNaN = std::numeric_limits<double>::quiet_NaN();

    // P0-1: right-sided TR convergence regression (p_rare=0.3, q=0.99, tau=1.0, eta=0.349494).
    const std::vector<double> p_tr{0.3, 0.7};
    const std::vector<double> phi_tr{1.0, 0.0};
    const double q_tr = 0.99, t_tr = 1.0, eta_tr = 0.349494;
    const auto r_tr = verify_ep(p_tr, phi_tr, 1, &q_tr, &t_tr, eta_tr, false);
    req(r_tr.kl_div <= eta_tr && std::abs(r_tr.kl_div - eta_tr) <= 1.0e-12, "P0-1 right-sided TR");

    // P2-5: q in {0.0, 1.0} boundary clipping + subnormal tau = 1e-320 decoupling.
    const std::vector<double> p_b{0.25, 0.35, 0.40};
    const std::vector<double> phi_b{1.0, 0.0, 1.0, 0.0, 1.0, 0.0};
    const double q_bnd[2] = {0.0, 1.0}, t_bnd[2] = {1.5, 1.5};
    verify_ep(p_b, phi_b, 2, q_bnd, t_bnd, kInf, true);
    const double t_sub[2] = {1.0e-320, 1.5};
    const auto r_sub = verify_ep(p_b, phi_b, 2, q_bnd, t_sub, kInf, true);
    req(r_sub.n_active == 1 && r_sub.lam_eff[0] == 0.0, "subnormal tau decouple");

    // P1-3: subnormal (~1e-320) and overflowing-sum (0.6e308 + 1.2e308 > DBL_MAX) priors.
    const double q_n = 0.65, t_n = 2.0;
    const std::vector<double> p_ref{1.0 / 3.0, 2.0 / 3.0};
    const std::vector<double> p_tiny{1.0e-320, 2.0e-320};
    const std::vector<double> p_huge{0.6e308, 1.2e308};
    double d_ref[2]{}, d_tiny[2]{}, d_huge[2]{}, pt_tiny[2]{}, pt_huge[2]{};
    const auto rr =
        solve_bernoulli_ep_one(p_ref.data(), phi_tr.data(), 2, 1, &q_n, &t_n, kInf, d_ref);
    const auto rt = solve_bernoulli_ep_one(
        p_tiny.data(),
        phi_tr.data(),
        2,
        1,
        &q_n,
        &t_n,
        kInf,
        d_tiny,
        40,
        1.0e-12,
        pt_tiny
    );
    const auto rh = solve_bernoulli_ep_one(
        p_huge.data(),
        phi_tr.data(),
        2,
        1,
        &q_n,
        &t_n,
        kInf,
        d_huge,
        40,
        1.0e-12,
        pt_huge
    );
    req(rt.converged && rh.converged, "subnormal/overflow prior converge");
    req(std::abs(rt.lam_eff[0] - rr.lam_eff[0]) <= 1.0e-12, "subnormal prior parity");
    req(std::abs(rh.lam_eff[0] - rr.lam_eff[0]) <= 1.0e-12, "overflow prior parity");

    // P1-1 & P1-2: NaN in phi at zero-mass world must fail and zero BOTH delta_lw & p_tilde_out.
    const double p_inv[3] = {0.4, 0.6, 0.0};
    const double phi_nan[3] = {1.0, 0.0, kNaN};
    double dlw_f[3] = {9.0, 9.0, 9.0}, pt_f[3] = {9.0, 9.0, 9.0};
    const auto r_nan =
        solve_bernoulli_ep_one(p_inv, phi_nan, 3, 1, &q_n, &t_n, kInf, dlw_f, 40, 1.0e-12, pt_f);
    req(!r_nan.converged, "NaN in phi at invalid world must fail");
    for (int k = 0; k < 3; ++k) {
        req(dlw_f[k] == 0.0 && pt_f[k] == 0.0, "fail() must zero delta_lw and p_tilde_out");
    }

    // P0-2 & P2-4: m_per_root bounds (valid, mg > m_stride, mg < 0) + bad tau_scalar at mg == 0.
    const double p3[6] = {0.4, 0.6, 0.4, 0.6, 0.4, 0.6};
    const std::uint8_t phi3[12] = {1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
    const double q3[6] = {0.7, 0.3, 0.7, 0.3, 0.7, 0.3};
    const int mpr[3] = {1, 3, -1};  // root 0 valid (<= m_stride=2), roots 1 & 2 out-of-bounds
    double dlw3[6] = {7, 7, 7, 7, 7, 7}, pt3[6] = {7, 7, 7, 7, 7, 7};
    BernoulliEpOneResult res3[3]{};
    BernoulliEpBatchView<std::uint8_t> bv{};
    bv.p_prior = p3;
    bv.phi = phi3;
    bv.q_target = q3;
    bv.m_per_root = mpr;
    bv.delta_lw = dlw3;
    bv.p_tilde = pt3;
    bv.results = res3;
    bv.n_roots = 3;
    bv.k_worlds = 2;
    bv.m_stride = 2;
    bv.tau_scalar = 2.0;
    bv.tau_per_root = false;
    const auto sb = solve_bernoulli_ep_batch(bv);
    req(sb.n_roots_solved == 3 && sb.n_converged == 1 && res3[0].converged, "m_per_root valid");
    req(!res3[1].converged && !res3[2].converged, "m_per_root OOB reject");
    for (int k = 2; k < 6; ++k) {
        req(dlw3[k] == 0.0 && pt3[k] == 0.0, "m_per_root OOB zero outputs");
    }
    const int mpr0[3] = {0, 0, 0};
    bv.m_per_root = mpr0;
    bv.tau_scalar = -1.0;
    std::fill_n(dlw3, 6, 5.0);
    std::fill_n(pt3, 6, 5.0);
    const auto sb_bad = solve_bernoulli_ep_batch(bv);
    req(sb_bad.n_roots_solved == 3 && sb_bad.n_converged == 0, "bad tau_scalar at mg==0");
    for (int k = 0; k < 6; ++k) {
        req(dlw3[k] == 0.0 && pt3[k] == 0.0, "bad tau_scalar zero outputs");
    }
    bv.tau_scalar = 2.0;
    bv.m_stride = kMaxConstraints + 1;
    std::fill_n(dlw3, 6, 5.0);
    std::fill_n(pt3, 6, 5.0);
    const auto sb_ms = solve_bernoulli_ep_batch(bv);
    req(sb_ms.n_roots_solved == 3 && sb_ms.n_converged == 0, "invalid m_stride reject");
    for (int k = 0; k < 6; ++k) {
        req(dlw3[k] == 0.0 && pt3[k] == 0.0, "invalid m_stride zero outputs");
    }
}

void test_batch_bench(std::uint64_t& rng) {
    constexpr int kG = 128, kK = 192, kM = 7;
    std::vector<double> p_b(kG * kK, 0.0), q_b(kG * kM, 0.0), dlw_b(kG * kK, 0.0), dlw_ref(kK, 0.0);
    std::vector<std::uint8_t> phi_b(kG * kM * kK, 0U);
    for (int g = 0; g < kG; ++g) {
        const auto pg = make_prior(rng, kK, static_cast<std::size_t>(g % 9));
        std::copy(pg.begin(), pg.end(), p_b.begin() + static_cast<std::ptrdiff_t>(g * kK));
        for (int d = 0; d < kM; ++d) {
            const double pr = (d < 4) ? (0.06 + 0.05 * d) : (0.25 + 0.15 * (d - 4));
            const auto base = static_cast<std::size_t>((g * kM + d) * kK);
            for (int k = 0; k < kK; ++k) {
                phi_b[base + static_cast<std::size_t>(k)] =
                    (k == 0) ? 1U : ((k == 1) ? 0U : ((u01(rng) < pr) ? 1U : 0U));
            }
            q_b[static_cast<std::size_t>(g * kM + d)] =
                std::clamp(pr + ((g % 3 == 0) ? 0.22 : -0.04), 0.02, 0.94);
        }
    }
    std::vector<BernoulliEpOneResult> res_b(kG);
    BernoulliEpBatchView<std::uint8_t> view{};
    view.p_prior = p_b.data();
    view.phi = phi_b.data();
    view.q_target = q_b.data();
    view.delta_lw = dlw_b.data();
    view.results = res_b.data();
    view.n_roots = kG;
    view.k_worlds = kK;
    view.m_stride = kM;
    view.tau_scalar = 2.0;
    view.tau_per_root = false;

    const BernoulliEpConfig cfg{0.70, 40, 1.0e-12};
    const auto s0 = solve_bernoulli_ep_batch(view, cfg, 0, kG / 2);
    const auto s1 = solve_bernoulli_ep_batch(view, cfg, kG / 2, kG);
    const double gap = std::max(s0.max_duality_gap, s1.max_duality_gap);
    req(s0.n_converged + s1.n_converged == kG && gap <= 1.0e-12, "batch converge/gap");

    const double tau7[kM] = {2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0};
    for (int g = 0; g < kG; ++g) {
        const auto gu = static_cast<std::size_t>(g);
        const auto* pg = p_b.data() + gu * kK;
        const auto* phig = phi_b.data() + gu * kM * kK;
        const auto* qg = q_b.data() + gu * kM;
        const auto ref = solve_bernoulli_ep_one(pg, phig, kK, kM, qg, tau7, 0.70, dlw_ref.data());
        req(ref.kl_div == res_b[gu].kl_div, "slice parity");
        for (std::size_t k = 0; k < kK; ++k) {
            req(dlw_ref[k] == dlw_b[gu * kK + k], "dlw slice parity");
        }
    }
    constexpr int kReps = 200;
    double chk = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kReps; ++r) {
        chk += solve_bernoulli_ep_batch(view, cfg).kl_sum +
            dlw_b[static_cast<std::size_t>(r % (kG * kK))];
    }
    const double ms_b =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() /
        kReps;
    const double us_r = (ms_b * 1000.0) / kG;
    const int tr = s0.n_tr_active + s1.n_tr_active;
    std::printf("PASS v8_bernoulli_ep_host | G=%d K=%d M=%d | %.2f us/root\n", kG, kK, kM, us_r);
    std::printf("  %.3f ms/128-roots | tr=%d/%d | gap=%.3e | chk=%.6f\n", ms_b, tr, kG, gap, chk);
}

}  // namespace

int main() {
    std::uint64_t rng = 0x20261227CAFEBEEFULL;
    test_accuracy(rng);
    test_audit_regressions();
    test_batch_bench(rng);
    return 0;
}
