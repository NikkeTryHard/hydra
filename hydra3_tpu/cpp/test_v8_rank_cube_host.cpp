// Standalone host test & benchmark for v8_rank_cube_batch.hpp:
// 1. Moment conservation (< 1e-12) across 128 Mahjong roots (K=192, D=12 -> 32, rank_cap T/F).
// 2. Monte Carlo marginal unbiasedness (40,000 seeds, K=16, D=4 -> 6, |z| < 4.0).
// 3. Bit-for-bit determinism (1T == 8T == 18T) + Lean #169 rare_mask stratified prefix invariant.
// 4. Edge cases (G=0, zero/NaN/-inf p, n_act<=k_target, D=0, r=1, duplicates, r>=k_target).
// 5. Microbenchmark: G=128, K=192, D=12, k_target=32 at 1T and auto MT.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

#include "v8_rank_cube_batch.hpp"

namespace {

using namespace hydra3::tpu::v8;

void req(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

double u01(std::uint64_t& st) noexcept {
    return static_cast<double>(detail::splitmix64(st) >> 11U) * (1.0 / 9007199254740992.0);
}

struct BatchData {
    std::vector<double> p, phi;
    std::vector<std::uint8_t> valid, rare;
    int G = 0, K = 0, D = 0;
};

struct RunOut {
    std::vector<std::int32_t> idx, rank;
    std::vector<double> w, err;
};

// flags: bit0=rank_cap, bit1=valid_mask, bit2=rare_mask.
void invoke(
    const BatchData& b,
    int kt,
    int flg,
    std::uint64_t s,
    int t,
    RunOut& o,
    double tol = 1e-12
) {
    compress_rank_cube_batch(
        b.p.empty() ? nullptr : b.p.data(),
        b.D ? b.phi.data() : nullptr,
        (flg & 2) ? b.valid.data() : nullptr,
        (flg & 4) ? b.rare.data() : nullptr,
        b.G,
        b.K,
        b.D,
        kt,
        (flg & 1) != 0,
        16,
        tol,
        s,
        t,
        o.idx.empty() ? nullptr : o.idx.data(),
        o.w.empty() ? nullptr : o.w.data(),
        o.err.empty() ? nullptr : o.err.data(),
        o.rank.empty() ? nullptr : o.rank.data()
    );
}

RunOut run_b(const BatchData& b, int kt, int flg, std::uint64_t s, int t, double tol = 1e-12) {
    const auto gu = static_cast<std::size_t>(b.G), gk = gu * static_cast<std::size_t>(kt);
    RunOut o{
        std::vector<std::int32_t>(gk, -1),
        std::vector<std::int32_t>(gu, -1),
        std::vector<double>(gk, -1.0),
        std::vector<double>(gu, -1.0)
    };
    invoke(b, kt, flg, s, t, o, tol);
    return o;
}

BatchData make_batch(int G, int K, int D, std::uint64_t seed) {
    const auto gu = static_cast<std::size_t>(G), ku = static_cast<std::size_t>(K),
               du = static_cast<std::size_t>(D);
    BatchData b{
        std::vector<double>(gu * ku),
        std::vector<double>(gu * ku * du),
        std::vector<std::uint8_t>(gu * ku, 1U),
        std::vector<std::uint8_t>(gu * ku),
        G,
        K,
        D
    };
    std::uint64_t rng = seed;
    for (int g = 0; g < G; ++g) {
        const bool q = (g % 16 == 0), z = (g % 3 == 0), sm = (g % 5 == 0), col = (g % 4 == 1);
        for (int k = 0; k < K; ++k) {
            const auto gk = static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k);
            if (sm && k >= K - 24) {
                b.valid[gk] = 0U;
                b.p[gk] = std::numeric_limits<double>::quiet_NaN();
                std::fill_n(&b.phi[gk * du], du, std::numeric_limits<double>::infinity());
                continue;
            }
            b.p[gk] = z ? (1.0 / std::pow(k + 1.0, 1.65)) : (-std::log(std::max(u01(rng), 1e-12)));
            const bool rare = (k >= 4 && u01(rng) < (z ? 0.14 : 0.09));
            b.rare[gk] = rare ? 1U : 0U;
            for (int d = 0; d < D; ++d) {
                double v = 0.25 * d;
                if (!q) {
                    v = (d == 0)   ? (rare ? 1.0 : 0.0)
                        : (d < 4)  ? ((u01(rng) < 0.04 + 0.05 * d) ? 1.0 : 0.0)
                        : (d == 4) ? ((u01(rng) - 0.5) * 60000.0)
                        : (d == 5 && col)
                        ? (2.5 * b.phi[gk * du] - 0.75 * b.phi[gk * du + 1U] + 3.0)
                        : (d == 6 && col) ? b.phi[gk * du + 4U]
                                          : (u01(rng) * 2.0 - 1.0);
                }
                b.phi[gk * du + static_cast<std::size_t>(d)] = v;
            }
        }
    }
    return b;
}

double test_moments(const BatchData& b, int kt) {
    const auto ku = static_cast<std::size_t>(b.K), du = static_cast<std::size_t>(b.D),
               ktu = static_cast<std::size_t>(kt);
    double worst = 0.0;
    for (int rc : {1, 0}) {
        const auto o = run_b(b, kt, rc | 6, rc ? 0x12345678ULL : 0xCAFEBABEULL, 0);
        for (int g = 0; g < b.G; ++g) {
            const auto gb = static_cast<std::size_t>(g);
            double ps = 0.0, ws = 0.0, w2 = 0.0, wm = 0.0, ma = 0.0, ms = 0.0;
            for (int k = 0; k < b.K; ++k) {
                const auto gk = gb * ku + static_cast<std::size_t>(k);
                ps += (b.valid[gk] && std::isfinite(b.p[gk]) && b.p[gk] > 0.0) ? b.p[gk] : 0.0;
            }
            for (int j = 0; j < kt; ++j) {
                const auto ix = o.idx[gb * ktu + static_cast<std::size_t>(j)];
                const double w = o.w[gb * ktu + static_cast<std::size_t>(j)];
                req(ix >= 0 && ix < b.K && b.valid[gb * ku + static_cast<std::size_t>(ix)] &&
                        std::isfinite(w) && w >= 0.0,
                    "slot");
                ws += w;
                w2 += w * w;
                wm = std::max(wm, w);
            }
            const int r = o.rank[gb];
            req(std::abs(ws - 1.0) <= 1e-13 && r >= 1 && r <= std::min(b.D + 1, kt) &&
                    (g % 16 != 0 || r == 1),
                "rank/mass");
            req(!rc || r >= kt ||
                    (wm <= 1.0 / (kt - r + 1) + 1e-12 && 1.0 / w2 >= (kt - r + 1) - 1e-9),
                "Lean #113 cap");
            for (int d = 0; d < b.D; ++d) {
                double om = 0.0, cm = 0.0, lo = std::numeric_limits<double>::infinity(), hi = -lo;
                for (int k = 0; k < b.K; ++k) {
                    const auto gk = gb * ku + static_cast<std::size_t>(k);
                    if (b.valid[gk] && std::isfinite(b.p[gk]) && b.p[gk] > 0.0) {
                        const double fv = b.phi[gk * du + static_cast<std::size_t>(d)];
                        om += (b.p[gk] / ps) * fv;
                        lo = std::min(lo, fv);
                        hi = std::max(hi, fv);
                    }
                }
                for (int j = 0; j < kt; ++j) {
                    const auto ix =
                        static_cast<std::size_t>(o.idx[gb * ktu + static_cast<std::size_t>(j)]);
                    cm += o.w[gb * ktu + static_cast<std::size_t>(j)] *
                        b.phi[(gb * ku + ix) * du + static_cast<std::size_t>(d)];
                }
                const double sp = hi - lo, err = std::abs(cm - om);
                worst = std::max(worst, err / (1.0 + sp));
                ma = std::max(ma, err);
                ms = std::max(ms, sp);
                req(err < 1e-12 * (1.0 + sp), "moment err < 1e-12*(1+span)");
            }
            req(std::abs(ma - o.err[gb]) <= 1e-12 * (1.0 + ms), "out_max_moment_err");
        }
    }
    return worst;
}

double test_unbiasedness() {
    constexpr int kK = 16, kD = 4, kT = 6, kN = 40000, kB = 500;
    double pn[kK]{}, phi1[kK * kD]{}, ps = 0.0;
    std::uint64_t rng = 0x9988776655443322ULL;
    for (int k = 0; k < kK; ++k) {
        pn[k] = 1.0 / std::pow(k + 1.4, 1.55);
        ps += pn[k];
        phi1[k * kD + 0] = (k % 5 == 0) ? 1.0 : 0.0;
        phi1[k * kD + 1] = (k >= 11) ? 1.0 : 0.0;
        phi1[k * kD + 2] = 0.1 * k - 0.7;
        phi1[k * kD + 3] = u01(rng) * 2.0 - 1.0;
    }
    for (double& v : pn) {
        v /= ps;
    }
    BatchData
        b{std::vector<double>(kB * kK), std::vector<double>(kB * kK * kD), {}, {}, kB, kK, kD};
    for (int g = 0; g < kB; ++g) {
        std::copy_n(pn, kK, &b.p[static_cast<std::size_t>(g) * kK]);
        std::copy_n(phi1, kK * kD, &b.phi[static_cast<std::size_t>(g) * kK * kD]);
    }
    double worst_z = 0.0;
    RunOut o{std::vector<std::int32_t>(kB * kT), {}, std::vector<double>(kB * kT), {}};
    for (int rc : {1, 0}) {
        double sw[kK]{}, sw2[kK]{};
        for (int blk = 0; blk < kN / kB; ++blk) {
            invoke(
                b,
                kT,
                rc,
                std::uint64_t{rc ? 0xA1B2C3D4ULL : 0x5E6F7A8BULL} * std::uint64_t{1000003ULL} +
                    static_cast<std::uint64_t>(blk),
                0,
                o
            );
            for (int g = 0; g < kB; ++g) {
                double wt[kK]{};
                for (int j = 0; j < kT; ++j) {
                    const auto pos = static_cast<std::size_t>(g) * kT + static_cast<std::size_t>(j);
                    wt[o.idx[pos]] += o.w[pos];
                }
                for (int k = 0; k < kK; ++k) {
                    sw[k] += wt[k];
                    sw2[k] += wt[k] * wt[k];
                }
            }
        }
        for (int k = 0; k < kK; ++k) {
            const double m = sw[k] / kN, v = std::max(0.0, sw2[k] / kN - m * m);
            const double z = std::abs(m - pn[k]) / std::max(std::sqrt(v / kN), 1e-12);
            worst_z = std::max(worst_z, z);
            req(z < 4.0, "unbiasedness |z| < 4.0");
        }
    }
    return worst_z;
}

void test_det_and_lean169(const BatchData& b, int kt) {
    constexpr std::uint64_t kSeed = 0xDEADBEEFCAFE0042ULL;
    const auto o1 = run_b(b, kt, 7, kSeed, 1), o8 = run_b(b, kt, 7, kSeed, 8);
    const auto o18 = run_b(b, kt, 7, kSeed, 18), raw = run_b(b, kt, 3, kSeed, 1);
    req(o1.idx == o8.idx && o1.w == o8.w && o1.err == o8.err && o1.rank == o8.rank, "1T==8T");
    req(o1.idx == o18.idx && o1.w == o18.w && o1.err == o18.err && o1.rank == o18.rank, "1T==18T");
    const auto ku = static_cast<std::size_t>(b.K), ktu = static_cast<std::size_t>(kt);
    int st_raw = 0, st_str = 0;
    for (int g = 0; g < b.G; ++g) {
        const auto gb = static_cast<std::size_t>(g);
        std::vector<std::pair<std::int32_t, double>> ms(ktu), mr(ktu);
        int rt = 0, ot = 0, rps = 0, rpr = 0;
        for (int j = 0; j < kt; ++j) {
            const auto p = gb * ktu + static_cast<std::size_t>(j);
            ms[static_cast<std::size_t>(j)] = {o1.idx[p], o1.w[p]};
            mr[static_cast<std::size_t>(j)] = {raw.idx[p], raw.w[p]};
            const bool rs =
                o1.w[p] > 1e-14 && b.rare[gb * ku + static_cast<std::size_t>(o1.idx[p])];
            const bool rr =
                raw.w[p] > 1e-14 && b.rare[gb * ku + static_cast<std::size_t>(raw.idx[p])];
            rt += rs;
            ot += (o1.w[p] > 1e-14 && !rs);
            rps += (rs && j < 16);
            rpr += (rr && j < 16);
        }
        std::sort(ms.begin(), ms.end());
        std::sort(mr.begin(), mr.end());
        req(ms == mr, "Lean #169 multiset");
        if (rt > 0 && ot > 0) {
            req(b.rare[gb * ku + static_cast<std::size_t>(o1.idx[gb * ktu])] != 0U, "slot 0 rare");
            st_str += (rps == 0);
            st_raw += (rpr == 0);
        }
    }
    req(st_str == 0 && st_raw > 0, "Lean #169 prevents starvation");
}

void test_edges() {
    RunOut empty{};
    invoke({{}, {}, {}, {}, 0, 16, 0}, 4, 1, 1, 0, empty);
    const double qn = std::numeric_limits<double>::quiet_NaN(),
                 inf = std::numeric_limits<double>::infinity();
    const auto oz = run_b({{0, -1, qn, -inf, inf, 0}, {}, {}, {}, 1, 6, 0}, 4, 1, 7, 1);
    req(oz.rank[0] == 0 && oz.err[0] == 0.0, "bad p zero rank");
    for (std::size_t j = 0; j < 4; ++j) {
        req(oz.idx[j] >= 0 && oz.idx[j] < 6 && oz.w[j] == 0.0, "bad p zero w");
    }
    const auto os = run_b({{qn, -inf, 1e-320, 2e-320, -3, inf}, {}, {}, {}, 1, 6, 0}, 4, 1, 9, 1);
    req(os.rank[0] == 1 && std::abs(os.w[0] + os.w[1] + os.w[2] + os.w[3] - 1.0) <= 1e-13,
        "subnorm");
    const BatchData sm{{0.75, 0.25, 0, 0}, {1, 1, 0, 0, 5, 5, 9, 9}, {}, {}, 1, 4, 2};
    const auto s0 = run_b(sm, 6, 0, 11, 1), s1 = run_b(sm, 6, 1, 11, 1);
    req(s0.rank[0] == 2 && s0.err[0] <= 1e-14 && std::abs(s0.w[0] - 0.75) <= 1e-14, "n_act<=kt");
    req(s1.rank[0] == 2 && s1.err[0] <= 1e-13 && s1.w[0] <= 0.2 + 1e-12, "rank_cap split");
    BatchData dup{std::vector<double>(24, 1.0 / 24.0), std::vector<double>(240), {}, {}, 1, 24, 10};
    std::uint64_t rng = 0x55AA1234ULL;
    for (int k = 0; k < 24; ++k) {
        for (int d = 0; d < 10; ++d) {
            dup.phi[static_cast<std::size_t>(k * 10 + d)] =
                (d < 6) ? u01(rng) : dup.phi[static_cast<std::size_t>(k * 10 + d - 6)];
        }
    }
    const auto od = run_b(dup, 5, 1, 99, 1), o1 = run_b(dup, 1, 1, 99, 1);
    double s5 = 0.0;
    for (std::size_t j = 0; j < 5; ++j) {
        req(od.idx[j] >= 0 && od.idx[j] < 24 && od.w[j] >= 0.0, "r>=kt slot");
        s5 += od.w[j];
    }
    req(od.rank[0] == 5 && std::abs(s5 - 1.0) <= 1e-13, "r>=kt sum==1");
    req(o1.rank[0] == 1 && o1.idx[0] >= 0 && o1.idx[0] < 24 && std::abs(o1.w[0] - 1.0) <= 1e-13,
        "k=1");
    // P2-1 loose tol must not bypass Lean #113 rank-cap split; P2-3 num_threads=1000 cap.
    const BatchData p21{{0.205, 0.205, 0.295, 0.295}, {1, 0, 1, 0, 0, 1, 0, 1}, {}, {}, 1, 4, 2};
    const auto op21 = run_b(p21, 6, 1, 31, 1, 1e-2);
    req(op21.rank[0] == 2 && op21.w[0] <= 0.2 + 1e-12, "P2-1 loose tol Lean #113 cap");
    const auto ot1 = run_b(dup, 5, 1, 99, 1), ot1000 = run_b(dup, 5, 1, 99, 1000);
    req(ot1.idx == ot1000.idx && ot1.w == ot1000.w, "P2-3 num_threads=1000");
}

std::pair<double, double> test_audit_regressions() {
    // P0 #1: Kahan K_31 phi in [-1, 1] (D=31, K=256, kt=48): ||K_31^{-1}|| > 1e6 -> fresh t_max > 1e5.
    constexpr int kK1 = 256, kD1 = 31, kT1 = 48;
    std::uint64_t rng = 0x13579BDF2468ACE0ULL;
    double kahan_err = 0.0;
    for (double c : {0.65, 0.70}) {
        BatchData
            bk{std::vector<double>(kK1), std::vector<double>(kK1 * kD1, 0.0), {}, {}, 1, kK1, kD1};
        double psum = 0.0;
        for (int k = 0; k < kK1; ++k) {
            bk.p[static_cast<std::size_t>(k)] = 0.5 + u01(rng);
            psum += bk.p[static_cast<std::size_t>(k)];
            for (int d = 0; d < kD1; ++d) {
                double v = 0.0;
                if (k < kD1) {
                    v = (d == k) ? 1.0 : (d < k ? -c : 0.0);
                } else if (k > kD1) {
                    v = (d == kD1 - 1) ? (((k & 1) ? 1.0 : -1.0) * (0.4 + 0.6 * u01(rng)))
                                       : (0.01 * (u01(rng) - 0.5));
                }
                bk.phi[static_cast<std::size_t>(k * kD1 + d)] = std::clamp(v, -1.0, 1.0);
            }
        }
        for (double& v : bk.p) {
            v /= psum;
        }
        for (int rc : {1, 0}) {
            const auto ok = run_b(bk, kT1, rc, rc ? 0x1111ULL : 0x2222ULL, 1);
            double ws = 0.0, w2 = 0.0, wm = 0.0;
            for (std::size_t j = 0; j < kT1; ++j) {
                ws += ok.w[j];
                w2 += ok.w[j] * ok.w[j];
                wm = std::max(wm, ok.w[j]);
            }
            kahan_err = std::max(kahan_err, ok.err[0]);
            req(ok.rank[0] == kD1 + 1 && std::abs(ws - 1.0) <= 1e-13, "P0#1 Kahan rank/mass");
            req(ok.err[0] < 1e-10, "P0#1 Kahan moment error");
            req(!rc || (wm <= 1.0 / 17.0 + 1e-12 && 1.0 / w2 >= 17.0 - 1e-9),
                "P0#1 Kahan Lean#113");
        }
    }

    // P0 #2 + P2-2: overflowing phi in {-1e308,+1e308}, [1e307,2e307], 1e12+[0,1], and [-1,1].
    constexpr int kK2 = 64, kD2 = 4, kT2 = 16;
    BatchData bo{std::vector<double>(kK2), std::vector<double>(kK2 * kD2), {}, {}, 1, kK2, kD2};
    for (int k = 0; k < kK2; ++k) {
        bo.p[static_cast<std::size_t>(k)] = 1.0 / kK2;
        bo.phi[static_cast<std::size_t>(k * kD2 + 0)] = (k & 1) ? 1.0e308 : -1.0e308;
        bo.phi[static_cast<std::size_t>(k * kD2 + 1)] = 1.0e307 + 1.0e307 * u01(rng);
        bo.phi[static_cast<std::size_t>(k * kD2 + 2)] = 1.0e12 + u01(rng);
        bo.phi[static_cast<std::size_t>(k * kD2 + 3)] = 2.0 * u01(rng) - 1.0;
    }
    const auto oo = run_b(bo, kT2, 1, 0x3333ULL, 1);
    req(oo.rank[0] == 5 && std::isfinite(oo.err[0]),
        "P0#2 overflow preserves full rank & finite err");
    for (int d = 0; d < kD2; ++d) {
        double lo = std::numeric_limits<double>::infinity(), hi = -lo;
        for (int k = 0; k < kK2; ++k) {
            const double fv = bo.phi[static_cast<std::size_t>(k * kD2 + d)];
            lo = std::min(lo, fv);
            hi = std::max(hi, fv);
        }
        const double mid = 0.5 * lo + 0.5 * hi, hs = 0.5 * hi - 0.5 * lo;
        double om = 0.0, cm = 0.0;
        for (int k = 0; k < kK2; ++k) {
            om += bo.p[static_cast<std::size_t>(k)] *
                (bo.phi[static_cast<std::size_t>(k * kD2 + d)] - mid);
        }
        for (int j = 0; j < kT2; ++j) {
            cm += oo.w[static_cast<std::size_t>(j)] *
                (bo.phi[static_cast<std::size_t>(oo.idx[static_cast<std::size_t>(j)] * kD2 + d)] -
                 mid);
        }
        req(std::abs(cm - om) <= 1e-11 * (1.0 + hs), "P0#2 overflow/offset moment conservation");
    }

    // P0/P1 #3: eps = 0.5*tol asymmetric-clamp repro + tiny p[1] = 2.5e-14 MC unbiasedness.
    constexpr int kK3 = 6, kD3 = 2, kT3 = 4, kN3 = 20000, kB3 = 500;
    const double p3[kK3] = {0.25, 2.5e-14, 2.5e-14, 0.25, 0.25, 0.25 - 5.0e-14};
    const double eps = 0.5e-12;
    const double phi3[kK3 * kD3] = {0, 0, 1, 0, 1, eps, 0, 1, 0, 0.5, eps, 0.5};
    BatchData b3{
        std::vector<double>(kB3 * kK3),
        std::vector<double>(kB3 * kK3 * kD3),
        {},
        {},
        kB3,
        kK3,
        kD3
    };
    for (int g = 0; g < kB3; ++g) {
        std::copy_n(p3, kK3, &b3.p[static_cast<std::size_t>(g) * kK3]);
        std::copy_n(phi3, kK3 * kD3, &b3.phi[static_cast<std::size_t>(g) * kK3 * kD3]);
    }
    double p03_z = 0.0;
    RunOut o3{std::vector<std::int32_t>(kB3 * kT3), {}, std::vector<double>(kB3 * kT3), {}};
    for (int rc : {1, 0}) {
        double sw[kK3]{}, sw2[kK3]{};
        for (int blk = 0; blk < kN3 / kB3; ++blk) {
            invoke(
                b3,
                kT3,
                rc,
                std::uint64_t{rc ? 0x7777ULL : 0x8888ULL} * std::uint64_t{1000003ULL} +
                    static_cast<std::uint64_t>(blk),
                0,
                o3
            );
            for (int g = 0; g < kB3; ++g) {
                double wt[kK3]{};
                for (int j = 0; j < kT3; ++j) {
                    const auto pos =
                        static_cast<std::size_t>(g) * kT3 + static_cast<std::size_t>(j);
                    wt[o3.idx[pos]] += o3.w[pos];
                }
                for (int k = 0; k < kK3; ++k) {
                    sw[k] += wt[k];
                    sw2[k] += wt[k] * wt[k];
                }
            }
        }
        for (int k = 0; k < kK3; ++k) {
            const double m = sw[k] / kN3, v = std::max(0.0, sw2[k] / kN3 - m * m);
            const double z = std::abs(m - p3[k]) / std::max(std::sqrt(v / kN3), 1e-30);
            p03_z = std::max(p03_z, z);
            req(z < 4.5, "P0/P1#3 tiny-mass & eps=0.5*tol unbiasedness");
        }
    }
    return {kahan_err, p03_z};
}

}  // namespace

int main() {
    constexpr int kG = 128, kK = 192, kD = 12, kT = 32;
    const auto b = make_batch(kG, kK, kD, 0x20261227CAFEBABEULL);
    const double max_rel = test_moments(b, kT), max_z = test_unbiasedness();
    test_det_and_lean169(b, kT);
    test_edges();
    const auto [kahan_err, p03_z] = test_audit_regressions();
    RunOut o{std::vector<std::int32_t>(kG * kT), {}, std::vector<double>(kG * kT), {}};
    auto bench = [&](int thr, int iters) {
        for (int w = 0; w < 3; ++w) {
            invoke(b, kT, 7, static_cast<std::uint64_t>(w), thr, o);
        }
        const auto t0 = std::chrono::steady_clock::now();
        double chk = 0.0;
        for (int it = 0; it < iters; ++it) {
            invoke(b, kT, 7, static_cast<std::uint64_t>(it + 100), thr, o);
            chk += o.w[0];
        }
        req(chk > 0.0, "bench chk");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count() /
            iters;
    };
    const double ms1 = bench(1, 40), msm = bench(0, 120);
    std::printf(
        "PASS v8_rank_cube_host | G=%d K=%d D=%d -> %d | max_rel_err=%.3e | max_z=%.2f | "
        "kahan_err=%.3e | p03_z=%.2f | 1T=%.3f ms (%.2f us/root) | auto_MT=%.3f ms (%.2f "
        "us/root)\n",
        kG,
        kK,
        kD,
        kT,
        max_rel,
        max_z,
        kahan_err,
        p03_z,
        ms1,
        ms1 * 1000.0 / kG,
        msm,
        msm * 1000.0 / kG
    );
    return 0;
}
