// Standalone host test & benchmark for v8_rank_cube_batch.hpp:
// 1. Moment conservation (< 1e-12) across 128 Mahjong roots (K=192, D=12 -> 32, rank_cap T/F).
// 2. Monte Carlo marginal unbiasedness (40,000 seeds, K=16, D=4 -> 6, |z| < 4.0).
// 3. Bit-for-bit determinism (1T == 8T == 18T) + Lean #169 rare_mask stratified prefix invariant.
// 4. Edge cases (G=0, zero/NaN/-inf p, n_act<=k_target, D=0, r=1, duplicates, r>=k_target).
// 5. Microbenchmark: G=128, K=192, D=12, k_target=32 at 1T and auto MT.

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

std::uint16_t f32_to_bf16_u16(float x) noexcept {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
    const std::uint32_t round_bias = 0x7FFFU + ((u >> 16U) & 1U);
    return static_cast<std::uint16_t>((u + round_bias) >> 16U);
}

double bf16_val_f64(std::uint16_t bits) noexcept {
    return static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U));
}

void set_tok_root(
    std::vector<std::uint16_t>& tok_h,
    int g,
    const float scores[4],
    const bool opp_dealer[3],
    float round_prog,
    int honba,
    int kyotaku
) {
    const std::size_t base = static_cast<std::size_t>(g) * kRankCubeTokStride;
    for (int s = 0; s < 4; ++s) {
        tok_h[base + static_cast<std::size_t>(34 + s) * kRankCubeTokCols + 12U] =
            f32_to_bf16_u16(scores[s] / 100000.0f);
    }
    for (int o = 0; o < 3; ++o) {
        tok_h[base + static_cast<std::size_t>(35 + o) * kRankCubeTokCols + 4U] =
            f32_to_bf16_u16(opp_dealer[o] ? 1.0f : 0.0f);
    }
    tok_h[base + 38U * kRankCubeTokCols + 7U] = f32_to_bf16_u16(round_prog);
    tok_h[base + 38U * kRankCubeTokCols + 12U] = f32_to_bf16_u16(static_cast<float>(honba) / 8.0f);
    tok_h[base + 38U * kRankCubeTokCols + 13U] =
        f32_to_bf16_u16(static_cast<float>(kyotaku) / 4.0f);
}

void set_phys_opp(
    std::vector<std::uint32_t>& phys,
    int g,
    int w,
    int o,
    int K_prop,
    std::uint64_t ron_mask,
    std::uint32_t bp_div10
) {
    const std::size_t off = (static_cast<std::size_t>(g) * static_cast<std::size_t>(K_prop) +
                             static_cast<std::size_t>(w)) *
            kRankCubePhysU32Stride +
        static_cast<std::size_t>(o) * 4U;
    phys[off + 1U] = static_cast<std::uint32_t>(ron_mask & 0xFFFFFFFFULL);
    phys[off + 2U] = static_cast<std::uint32_t>(((ron_mask >> 32U) & 3ULL) << 2U);
    phys[off + 3U] = (bp_div10 & 0x3FFU) << 14U;
}

double ref_soft_utility(const double s[4], double rp, const double pay[4]) noexcept {
    const double prog = std::clamp(rp, 0.0, 1.0);
    const double sigma = 1500.0 + 4500.0 * (1.0 - prog);
    double p[3];
    double q[3];
    for (int j = 0; j < 3; ++j) {
        const double diff = (s[j + 1] - s[0]) / sigma;
        const double z = std::exp(-std::abs(diff));
        p[j] = ((diff >= 0.0) ? 1.0 : z) / (1.0 + z);
        q[j] = 1.0 - p[j];
    }
    const double r0 = q[0] * q[1] * q[2];
    const double r1 = p[0] * q[1] * q[2] + q[0] * p[1] * q[2] + q[0] * q[1] * p[2];
    const double r2 = p[0] * p[1] * q[2] + p[0] * q[1] * p[2] + q[0] * p[1] * p[2];
    const double r3 = p[0] * p[1] * p[2];
    return pay[0] * r0 + pay[1] * r1 + pay[2] * r2 + pay[3] * r3;
}

double ref_settlement_ctrl_entry(
    const std::uint32_t* pw,
    const std::uint16_t* tok_g,
    std::int32_t face,
    const double pay[4]
) noexcept {
    if (face < 0 || face >= 34) {
        return 0.0;
    }
    double sc[4];
    for (int s = 0; s < 4; ++s) {
        sc[s] = bf16_val_f64(tok_g[static_cast<std::size_t>(34 + s) * kRankCubeTokCols + 12U]) *
            100000.0;
    }
    std::int64_t mult[3];
    for (int o = 0; o < 3; ++o) {
        const double is_d =
            bf16_val_f64(tok_g[static_cast<std::size_t>(35 + o) * kRankCubeTokCols + 4U]);
        mult[o] = (is_d > 0.5) ? 6LL : 4LL;
    }
    const double honba =
        std::nearbyint(std::max(bf16_val_f64(tok_g[38U * kRankCubeTokCols + 12U]) * 8.0, 0.0));
    const double kyotaku =
        std::nearbyint(std::max(bf16_val_f64(tok_g[38U * kRankCubeTokCols + 13U]) * 4.0, 0.0));
    const double rp = std::clamp(bf16_val_f64(tok_g[38U * kRankCubeTokCols + 7U]), 0.0, 1.0);
    const std::uint64_t bm = std::uint64_t{1} << static_cast<unsigned>(face);
    bool hit[3];
    double pts[3];
    for (int o = 0; o < 3; ++o) {
        const std::uint64_t lr = static_cast<std::uint64_t>(pw[o * 4 + 1]) |
            (static_cast<std::uint64_t>((pw[o * 4 + 2] >> 2U) & 3U) << 32U);
        hit[o] = (lr & bm) != 0ULL;
        const std::int64_t bp = static_cast<std::int64_t>((pw[o * 4 + 3] >> 14U) & 0x3FFU) * 10LL;
        pts[o] = static_cast<double>(((bp * mult[o] + 99LL) / 100LL) * 100LL);
    }
    if (!(hit[0] || hit[1] || hit[2])) {
        return 0.0;
    }
    double sc_post[4] = {sc[0], sc[1], sc[2], sc[3]};
    double hero_pay = honba * 300.0;
    bool gave_bonus = false;
    for (int o = 0; o < 3; ++o) {
        if (hit[o]) {
            hero_pay += pts[o];
            sc_post[o + 1] += pts[o];
            if (!gave_bonus) {
                sc_post[o + 1] += honba * 300.0 + kyotaku * 1000.0;
                gave_bonus = true;
            }
        }
    }
    sc_post[0] -= hero_pay;
    return ref_soft_utility(sc_post, rp, pay) - ref_soft_utility(sc, rp, pay);
}

std::pair<double, double> ref_ess_slot_hid(const std::int32_t* idx, const double* w, int k_len) {
    double ws = 0.0;
    for (int j = 0; j < k_len; ++j) {
        if (std::isfinite(w[j]) && w[j] > 0.0) {
            ws += w[j];
        }
    }
    if (!(ws > 0.0)) {
        return {0.0, 0.0};
    }
    double s_sq = 0.0;
    std::vector<std::pair<std::int32_t, double>> pairs;
    for (int j = 0; j < k_len; ++j) {
        const double wn = (std::isfinite(w[j]) && w[j] > 0.0) ? (w[j] / ws) : 0.0;
        s_sq += wn * wn;
        if (wn > 0.0) {
            pairs.emplace_back(idx[j], wn);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    double h_sq = 0.0;
    for (std::size_t a = 0; a < pairs.size();) {
        double gw = 0.0;
        std::size_t b = a;
        while (b < pairs.size() && pairs[b].first == pairs[a].first) {
            gw += pairs[b++].second;
        }
        h_sq += gw * gw;
        a = b;
    }
    return {1.0 / std::max(s_sq, 1.0e-300), 1.0 / std::max(h_sq, 1.0e-300)};
}

double test_stage0_settlement_and_moments() {
    constexpr int kG = 14, kK = 96, kM = 4, k0 = 32, k1 = 32, kTot = k0 + k1;
    const auto gu = static_cast<std::size_t>(kG), ku = static_cast<std::size_t>(kK),
               mu = static_cast<std::size_t>(kM), totu = static_cast<std::size_t>(kTot);
    std::vector<std::uint8_t> w_raw(gu * ku * kRankCubeWorldBytes, 0U);
    std::vector<std::uint8_t> wv_raw(gu * ku, 1U);
    std::vector<double> lw(gu * ku, 0.0);
    std::vector<std::uint32_t> phys(gu * ku * kRankCubePhysU32Stride, 0U);
    std::vector<std::uint16_t> tok_h(gu * kRankCubeTokStride, 0U);
    std::vector<std::int32_t> sl_faces(gu * mu, -1);
    std::vector<std::uint8_t> hnd(gu, 0U);
    std::vector<std::uint64_t> ruids(gu, 0ULL);

    std::uint64_t rng = 0x148F0001CAFEBABEULL;
    for (int g = 0; g < kG; ++g) {
        ruids[static_cast<std::size_t>(g)] = 1000ULL + static_cast<std::uint64_t>(g) * 17ULL;
        const float sc[4] = {
            22000.0f + 1200.0f * static_cast<float>(g % 5),
            29000.0f - 900.0f * static_cast<float>(g % 4),
            25000.0f + 700.0f * static_cast<float>(g % 3),
            24000.0f - 1000.0f * static_cast<float>(g % 5)
        };
        const bool dl[3] = {(g % 4 == 1), (g % 4 == 2), (g % 4 == 3)};
        set_tok_root(tok_h, g, sc, dl, 0.15f + 0.06f * static_cast<float>(g), g % 5, (g + 1) % 4);
        // Include high faces 32/33, invalid -1/34, and mixed roots.
        const std::int32_t fset[4] = {
            (g == 9) ? -1 : (g % 7),
            (g == 8) ? 32 : (10 + (g % 7)),
            (g == 8) ? 33 : (20 + (g % 7)),
            (g == 6) ? -1 : ((g == 7) ? 34 : 33)
        };
        for (int c = 0; c < kM; ++c) {
            sl_faces[static_cast<std::size_t>(g) * mu + static_cast<std::size_t>(c)] = fset[c];
        }
        hnd[static_cast<std::size_t>(g)] = (g == 4 || g == 6) ? 1U : 0U;

        const bool dense = (g % 3 == 1);
        const bool all_inv_wv = (g == 10);
        const bool all_inv_nan = (g == 11);
        const bool partial_unif = (g == 12);
        const bool extreme_lw = (g == 13);
        for (int w = 0; w < kK; ++w) {
            const std::size_t idx = static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(w);
            w_raw[idx * kRankCubeWorldBytes] = static_cast<std::uint8_t>(w);
            w_raw[idx * kRankCubeWorldBytes + 1U] = static_cast<std::uint8_t>(g);
            if (all_inv_wv) {
                wv_raw[idx] = 0U;
                lw[idx] = 0.0;
            } else if (all_inv_nan) {
                lw[idx] = (w & 1) ? std::numeric_limits<double>::quiet_NaN()
                                  : -std::numeric_limits<double>::infinity();
            } else if (partial_unif) {
                wv_raw[idx] = (w < 60) ? 1U : 0U;
                lw[idx] = 1.25;
            } else if (extreme_lw) {
                lw[idx] = (w < 4) ? 1.0e308 : -1.0e30;
            } else {
                if (g == 5 && w >= kK - 12) {
                    wv_raw[idx] = 0U;
                }
                lw[idx] = -std::log(std::max(u01(rng), 1.0e-6)) * 0.75;
            }

            // Force specific single/double/triple-ron + ceil-100 dealer/non-dealer cases.
            if (g == 1 && w < 6) {
                const std::uint32_t bps[6] = {24U, 48U, 64U, 200U, 300U, 800U};
                const std::uint64_t bm0 = std::uint64_t{1} << static_cast<unsigned>(fset[0]);
                const std::uint64_t bm1 = std::uint64_t{1} << static_cast<unsigned>(fset[1]);
                const std::uint64_t bm2 = std::uint64_t{1} << static_cast<unsigned>(fset[2]);
                // w=0: o=0 single; w=1: o=1 single; w=2: o=2 single;
                // w=3: o=0 & o=2 double; w=4: o=1 & o=2 double; w=5: triple ron.
                if (w == 0 || w == 3 || w == 5) {
                    set_phys_opp(phys, g, w, 0, kK, bm0 | bm1, bps[w]);
                }
                if (w == 1 || w == 4 || w == 5) {
                    set_phys_opp(phys, g, w, 1, kK, bm0 | bm2, bps[(w + 1) % 6]);
                }
                if (w == 2 || w == 3 || w == 4 || w == 5) {
                    set_phys_opp(phys, g, w, 2, kK, bm0 | bm1 | bm2, bps[(w + 2) % 6]);
                }
                continue;
            }
            const double p_hit = dense ? 0.65 : 0.025;
            for (int o = 0; o < 3; ++o) {
                std::uint64_t mask = 0ULL;
                for (int c = 0; c < kM; ++c) {
                    if (fset[c] >= 0 && fset[c] < 34 && u01(rng) < p_hit) {
                        mask |= (std::uint64_t{1} << static_cast<unsigned>(fset[c]));
                    }
                }
                if (mask != 0ULL) {
                    const std::uint32_t bp10 = 24U + static_cast<std::uint32_t>(u01(rng) * 300.0);
                    set_phys_opp(phys, g, w, o, kK, mask, bp10);
                }
            }
        }
    }

    const RankCubeStage0Inputs in{
        w_raw.data(),
        wv_raw.data(),
        lw.data(),
        phys.data(),
        tok_h.data(),
        sl_faces.data(),
        hnd.data(),
        ruids.data(),
        kG,
        kK,
        kM
    };
    RankCubeStage0Config cfg{};
    cfg.temp = 0.85;
    cfg.tol = 1.0e-12;
    cfg.k0 = k0;
    cfg.k1 = k1;
    cfg.prefix_k = 16;
    cfg.seed = 0x148F2026ULL ^ 0x43554245ULL;
    cfg.rank_cap_mode = true;

    double worst_ctrl_err = 0.0;
    for (bool s0_only : {true, false}) {
        cfg.stage0_only = s0_only;
        std::vector<std::uint8_t> wo(gu * totu * kRankCubeWorldBytes, 0xAAU);
        std::vector<std::uint8_t> wvo(gu * totu, 0xAAU);
        std::vector<double> wto(gu * totu, -1.0);
        std::vector<double> pno(gu * ku, -1.0);
        std::vector<double> ctrlo(gu * ku * mu, -9.0);
        std::vector<double> ef(gu, -1.0), es0(gu, -1.0), eh0(gu, -1.0);
        std::vector<std::int32_t> ixo(gu * totu, -1);
        RankCubeStage0Outputs out{
            wo.data(),
            wvo.data(),
            wto.data(),
            pno.data(),
            ctrlo.data(),
            ef.data(),
            es0.data(),
            eh0.data(),
            ixo.data()
        };
        rank_cube_action_diff_stage0_batch(in, cfg, out, 1);

        // 1T == 4T bit-for-bit determinism.
        std::vector<std::uint8_t> wo4(wo.size(), 0U), wvo4(wvo.size(), 0U);
        std::vector<double> wto4(wto.size(), 0.0), pno4(pno.size(), 0.0), ctrlo4(ctrlo.size(), 0.0),
            ef4(gu, 0.0), es04(gu, 0.0), eh04(gu, 0.0);
        std::vector<std::int32_t> ixo4(ixo.size(), -1);
        RankCubeStage0Outputs out4{
            wo4.data(),
            wvo4.data(),
            wto4.data(),
            pno4.data(),
            ctrlo4.data(),
            ef4.data(),
            es04.data(),
            eh04.data(),
            ixo4.data()
        };
        rank_cube_action_diff_stage0_batch(in, cfg, out4, 4);
        req(wo == wo4 && wvo == wvo4 && wto == wto4 && pno == pno4 && ctrlo == ctrlo4 &&
                ef == ef4 && es0 == es04 && eh0 == eh04 && ixo == ixo4,
            "Stage0 1T == 4T determinism");

        for (int g = 0; g < kG; ++g) {
            const auto gb = static_cast<std::size_t>(g);
            // Verify ctrl_all_out vs independent scalar reference on EVERY (g, w, c).
            for (int w = 0; w < kK; ++w) {
                const auto wb = static_cast<std::size_t>(w);
                const std::uint32_t* pw = phys.data() + (gb * ku + wb) * kRankCubePhysU32Stride;
                const std::uint16_t* tg = tok_h.data() + gb * kRankCubeTokStride;
                for (int c = 0; c < kM; ++c) {
                    const auto cb = static_cast<std::size_t>(c);
                    const double ref_c =
                        ref_settlement_ctrl_entry(pw, tg, sl_faces[gb * mu + cb], cfg.payoff);
                    const double got_c = ctrlo[(gb * ku + wb) * mu + cb];
                    worst_ctrl_err = std::max(worst_ctrl_err, std::abs(got_c - ref_c));
                    req(std::abs(got_c - ref_c) <= 1.0e-13, "Stage0 ctrl_all <= 1e-13");
                }
            }
            if (g == 10 || g == 11) {
                req(ef[gb] == 0.0 && es0[gb] == 0.0 && eh0[gb] == 0.0, "all-invalid ess==0");
                for (std::size_t j = 0; j < totu; ++j) {
                    req(wvo[gb * totu + j] == 0U && wto[gb * totu + j] == 0.0, "all-invalid wt==0");
                }
                for (std::size_t b_i = 0; b_i < totu * kRankCubeWorldBytes; ++b_i) {
                    req(wo[gb * totu * kRankCubeWorldBytes + b_i] == 0U, "all-invalid worlds==0");
                }
                continue;
            }
            if (g == 12) {
                req(std::abs(ef[gb] - 1.0) <= 1.0e-12, "partial-invalid uniform ess_frac == 1.0");
            }
            double wsum_all = 0.0, wsum_s0 = 0.0, wsum_s1 = 0.0;
            for (int j = 0; j < kTot; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                const double wj = wto[gb * totu + ju];
                req(std::isfinite(wj) && wj >= 0.0, "Stage0 finite weight");
                wsum_all += wj;
                if (j < k0) {
                    wsum_s0 += wj;
                } else {
                    wsum_s1 += wj;
                }
                const int ix = ixo[gb * totu + ju];
                req(ix >= 0 && ix < kK, "Stage0 idx bounds");
                req(wo[(gb * totu + ju) * kRankCubeWorldBytes] == static_cast<std::uint8_t>(ix) &&
                        wo[(gb * totu + ju) * kRankCubeWorldBytes + 1U] ==
                            static_cast<std::uint8_t>(g),
                    "Stage0 world payload gather");
            }
            req(std::abs(wsum_all - 1.0) <= 1.0e-13 && std::abs(wsum_s0 - 0.5) <= 1.0e-13 &&
                    std::abs(wsum_s1 - 0.5) <= 1.0e-13,
                "Stage0 mass conservation");
            if (s0_only) {
                for (int j = 0; j < k0; ++j) {
                    const auto ju = static_cast<std::size_t>(j);
                    req(ixo[gb * totu + ju] == ixo[gb * totu + static_cast<std::size_t>(k0) + ju] &&
                            wto[gb * totu + ju] ==
                                wto[gb * totu + static_cast<std::size_t>(k0) + ju],
                        "stage0_only k0==k1 copies Stage0 to Stage1");
                }
            }
            const auto [ref_es, ref_eh] =
                ref_ess_slot_hid(ixo.data() + gb * totu, wto.data() + gb * totu, k0);
            req(std::abs(es0[gb] - ref_es) <= 1.0e-12 && std::abs(eh0[gb] - ref_eh) <= 1.0e-12 &&
                    eh0[gb] <= es0[gb] + 1.0e-12,
                "Stage0 ESS slot/hid exact");

            // Check moment conservation on Stage-0 and full packed weights for every phi_diff col.
            auto check_diff_col = [&](auto col_fn) {
                double om = 0.0, cm0 = 0.0, cm_all = 0.0;
                for (int w = 0; w < kK; ++w) {
                    om += pno[gb * ku + static_cast<std::size_t>(w)] * col_fn(w);
                }
                for (int j = 0; j < kTot; ++j) {
                    const auto ju = static_cast<std::size_t>(j);
                    const int ix = ixo[gb * totu + ju];
                    const double fv = col_fn(ix);
                    cm_all += wto[gb * totu + ju] * fv;
                    if (j < k0) {
                        cm0 += 2.0 * wto[gb * totu + ju] * fv;
                    }
                }
                req(std::abs(cm0 - om) <= 1.0e-11 && std::abs(cm_all - om) <= 1.0e-11,
                    "Stage0 moment conservation <= 1e-11");
            };
            for (int c = 1; c < kM; ++c) {
                check_diff_col([&](int w) {
                    const auto wb = static_cast<std::size_t>(w);
                    return ctrlo[(gb * ku + wb) * mu + static_cast<std::size_t>(c)] -
                        ctrlo[(gb * ku + wb) * mu];
                });
            }
            if (g == 4) {
                // Root 4 has has_non_discard=1 with all 4 faces valid (no -1 pad) -> 0 - C_0!
                check_diff_col([&](int w) {
                    return -ctrlo[(gb * ku + static_cast<std::size_t>(w)) * mu];
                });
            }
        }

        // Verify 0-ULP parity vs standalone compress_rank_cube_batch on root 4 (mixed) & root 1.
        for (int g_chk : {1, 4}) {
            const auto gb = static_cast<std::size_t>(g_chk);
            const bool need_z = (g_chk == 4);
            const int d_chk = (kM - 1) + (need_z ? 1 : 0);
            std::vector<double> phi_chk(ku * static_cast<std::size_t>(d_chk), 0.0);
            for (int w = 0; w < kK; ++w) {
                const auto wb = static_cast<std::size_t>(w);
                const double c0 = ctrlo[(gb * ku + wb) * mu];
                for (int c = 1; c < kM; ++c) {
                    phi_chk
                        [wb * static_cast<std::size_t>(d_chk) + static_cast<std::size_t>(c - 1)] =
                            ctrlo[(gb * ku + wb) * mu + static_cast<std::size_t>(c)] - c0;
                }
                if (need_z) {
                    phi_chk
                        [wb * static_cast<std::size_t>(d_chk) + static_cast<std::size_t>(kM - 1)] =
                            -c0;
                }
            }
            const std::uint64_t rs0 = derive_joint_root_seed_u64(cfg.seed, ruids[gb]);
            std::vector<std::int32_t> ref_i(static_cast<std::size_t>(k0), -1);
            std::vector<double> ref_w(static_cast<std::size_t>(k0), -1.0);
            compress_rank_cube_batch(
                &pno[gb * ku],
                phi_chk.data(),
                &wv_raw[gb * ku],
                nullptr,
                1,
                kK,
                d_chk,
                k0,
                cfg.rank_cap_mode,
                cfg.prefix_k,
                cfg.tol,
                cfg.seed,
                1,
                ref_i.data(),
                ref_w.data(),
                nullptr,
                nullptr,
                &rs0
            );
            for (int j = 0; j < k0; ++j) {
                const auto ju = static_cast<std::size_t>(j);
                req(ixo[gb * totu + ju] == ref_i[ju] &&
                        std::abs(wto[gb * totu + ju] - 0.5 * ref_w[ju]) <= 1.0e-15,
                    "Stage0 0-ULP parity vs compress_rank_cube_batch");
            }
        }
    }

    // M_sl=1 unpadded mixed root preserves -C_0, and stage0_only with k0!=k1 zeroes Stage-1.
    {
        std::vector<std::int32_t> sl1(1, sl_faces[mu]);
        std::uint8_t hnd1 = 1U;
        RankCubeStage0Inputs in1 = in;
        in1.G = 1;
        in1.M_sl = 1;
        in1.w_raw = w_raw.data() + ku * kRankCubeWorldBytes;
        in1.wv_raw = wv_raw.data() + ku;
        in1.lw_final = lw.data() + ku;
        in1.phys_u32 = phys.data() + ku * kRankCubePhysU32Stride;
        in1.tok_h = tok_h.data() + kRankCubeTokStride;
        in1.sl_faces = sl1.data();
        in1.has_non_discard = &hnd1;
        in1.root_uids = nullptr;
        RankCubeStage0Config cfg1 = cfg;
        cfg1.k0 = 24;
        cfg1.k1 = 32;
        cfg1.stage0_only = true;
        std::vector<std::uint8_t> wo1(56U * kRankCubeWorldBytes, 7U), wvo1(56U, 7U);
        std::vector<double> wto1(56U, 7.0), pno1(ku, 0.0), c1(ku, 0.0);
        std::vector<std::int32_t> ix1(56U, 7);
        RankCubeStage0Outputs o1{
            wo1.data(),
            wvo1.data(),
            wto1.data(),
            pno1.data(),
            c1.data(),
            nullptr,
            nullptr,
            nullptr,
            ix1.data()
        };
        rank_cube_action_diff_stage0_batch(in1, cfg1, o1, 1);
        double om = 0.0, cm0 = 0.0, s0 = 0.0;
        for (int w = 0; w < kK; ++w) {
            om += pno1[static_cast<std::size_t>(w)] * (-c1[static_cast<std::size_t>(w)]);
        }
        for (int j = 0; j < 24; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            s0 += wto1[ju];
            cm0 += 2.0 * wto1[ju] * (-c1[static_cast<std::size_t>(ix1[ju])]);
        }
        req(std::abs(s0 - 0.5) <= 1.0e-13 && std::abs(cm0 - om) <= 1.0e-11, "M_sl=1 mixed -C_0");
        for (int j = 24; j < 56; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            req(wvo1[ju] == 0U && wto1[ju] == 0.0 && ix1[ju] == 0, "stage0_only k0!=k1 zero s1");
        }
    }
    return worst_ctrl_err;
}

void test_stage2_recompression() {
    constexpr int kG = 10, kK = 96, kM = 4, k0 = 32, k1 = 32, kTot = k0 + k1;
    const auto gu = static_cast<std::size_t>(kG), ku = static_cast<std::size_t>(kK),
               mu = static_cast<std::size_t>(kM), totu = static_cast<std::size_t>(kTot);
    std::vector<std::uint8_t> w_raw(gu * ku * kRankCubeWorldBytes, 0U);
    std::vector<std::uint8_t> wv_raw(gu * ku, 1U);
    std::vector<double> p_norm(gu * ku, 0.0), ctrl_all(gu * ku * mu, 0.0);
    std::uint64_t rng = 0x52414E4B32000148ULL;
    for (int g = 0; g < kG; ++g) {
        double ps = 0.0;
        for (int k = 0; k < kK; ++k) {
            const auto gk = static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k);
            w_raw[gk * kRankCubeWorldBytes] = static_cast<std::uint8_t>(k);
            w_raw[gk * kRankCubeWorldBytes + 1U] = static_cast<std::uint8_t>(g + 10);
            if (g == 8) {
                wv_raw[gk] = 0U;
                p_norm[gk] = 0.0;
            } else {
                p_norm[gk] = 1.0 / std::pow(static_cast<double>(k + 1), 1.3);
                ps += p_norm[gk];
            }
            for (int c = 0; c < kM; ++c) {
                ctrl_all[gk * mu + static_cast<std::size_t>(c)] =
                    (u01(rng) < 0.25) ? (u01(rng) * -0.8) : 0.0;
            }
        }
        if (ps > 0.0) {
            for (int k = 0; k < kK; ++k) {
                p_norm[static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k)] /= ps;
            }
        }
    }

    // Initialize [kG, k0 + k1] with recognizable Stage-0 prefix and Stage-1 sentinels.
    std::vector<std::uint8_t> worlds(gu * totu * kRankCubeWorldBytes, 0x5AU);
    std::vector<std::uint8_t> wv(gu * totu, 1U);
    std::vector<double> weights(gu * totu, 0.5 / static_cast<double>(k0));
    for (std::size_t g = 0; g < gu; ++g) {
        for (std::size_t j = 0; j < static_cast<std::size_t>(k0); ++j) {
            worlds[(g * totu + j) * kRankCubeWorldBytes] = static_cast<std::uint8_t>(200U + g);
            weights[g * totu + j] = 0.5 / static_cast<double>(k0);
        }
    }
    const auto worlds_orig = worlds;
    const auto wv_orig = wv;
    const auto weights_orig = weights;

    // Select 6 roots (including all-invalid local root 8, non-discard -1 cols, and global remap).
    const std::vector<std::int32_t> g_roots = {1, 3, 5, 7, 8, 9};
    const std::vector<std::int32_t> l_roots = {0, 2, 4, 6, 8, 9};
    const std::vector<std::int32_t> surv_cols = {0, 1, 2, 3, -1, 1, 0, -1, 0, 1, -1, -1};
    std::vector<std::uint64_t> rseeds(g_roots.size());
    for (std::size_t i = 0; i < g_roots.size(); ++i) {
        rseeds[i] =
            derive_joint_root_seed_u64(0x99887766ULL, static_cast<std::uint64_t>(l_roots[i]));
    }
    const RankCubeStage2RecompInput in2{
        w_raw.data(),
        wv_raw.data(),
        p_norm.data(),
        ctrl_all.data(),
        g_roots.data(),
        l_roots.data(),
        surv_cols.data(),
        rseeds.data(),
        static_cast<std::int32_t>(g_roots.size()),
        kK,
        kM,
        k0,
        k1,
        kG,
        kG,
        0x99887766ULL,
        nullptr
    };

    std::vector<double> es1(g_roots.size(), -1.0), eh1(g_roots.size(), -1.0);
    std::vector<std::int32_t> ix1(g_roots.size() * static_cast<std::size_t>(k1), -1);
    rank_cube_recompress_stage2_batch(
        in2,
        worlds.data(),
        wv.data(),
        weights.data(),
        1.0e-12,
        1,
        es1.data(),
        eh1.data(),
        ix1.data()
    );

    // 1T == 4T determinism & per-root chunk invariance.
    auto worlds4 = worlds_orig;
    auto wv4 = wv_orig;
    auto weights4 = weights_orig;
    std::vector<double> es1_4(g_roots.size(), -1.0), eh1_4(g_roots.size(), -1.0);
    std::vector<std::int32_t> ix1_4(ix1.size(), -1);
    rank_cube_recompress_stage2_batch(
        in2,
        worlds4.data(),
        wv4.data(),
        weights4.data(),
        1.0e-12,
        4,
        es1_4.data(),
        eh1_4.data(),
        ix1_4.data()
    );
    req(worlds == worlds4 && wv == wv4 && weights == weights4 && es1 == es1_4 && eh1 == eh1_4 &&
            ix1 == ix1_4,
        "Stage2 1T == 4T determinism");

    // Prefix [0..k0) untouched on EVERY global root, and unselected roots untouched across all.
    for (int g = 0; g < kG; ++g) {
        const auto gb = static_cast<std::size_t>(g);
        const bool selected = std::find(g_roots.begin(), g_roots.end(), g) != g_roots.end();
        const int check_lim = selected ? k0 : kTot;
        for (int j = 0; j < check_lim; ++j) {
            const auto slot = gb * totu + static_cast<std::size_t>(j);
            req(wv[slot] == wv_orig[slot] && weights[slot] == weights_orig[slot],
                "Stage2 prefix/unselected untouched");
            req(std::memcmp(
                    &worlds[slot * kRankCubeWorldBytes],
                    &worlds_orig[slot * kRankCubeWorldBytes],
                    kRankCubeWorldBytes
                ) == 0,
                "Stage2 worlds prefix/unselected untouched");
        }
    }

    // Moment preservation + Lean #113 cap + ESS on Stage-2 slots [k0..k0+k1).
    for (std::size_t i = 0; i < g_roots.size(); ++i) {
        const auto gi = static_cast<std::size_t>(g_roots[i]);
        const auto li = static_cast<std::size_t>(l_roots[i]);
        const int c0 = surv_cols[i * 2U];
        const int c1 = surv_cols[i * 2U + 1U];
        if (li == 8U) {
            req(es1[i] == 0.0 && eh1[i] == 0.0, "Stage2 zero-mass ess==0");
            for (int j = 0; j < k1; ++j) {
                const auto slot = gi * totu + static_cast<std::size_t>(k0 + j);
                req(wv[slot] == 0U && weights[slot] == 0.0 &&
                        worlds[slot * kRankCubeWorldBytes] == 0U,
                    "Stage2 zero-mass zeros [k0..k0+k1)");
            }
            continue;
        }
        double om = 0.0, cm = 0.0, ws1 = 0.0, wmax = 0.0;
        auto pair_val = [&](int k) {
            double v = 0.0;
            const auto base = (li * ku + static_cast<std::size_t>(k)) * mu;
            if (c0 >= 0 && c0 < kM) {
                v += ctrl_all[base + static_cast<std::size_t>(c0)];
            }
            if (c1 >= 0 && c1 < kM) {
                v -= ctrl_all[base + static_cast<std::size_t>(c1)];
            }
            return v;
        };
        for (int k = 0; k < kK; ++k) {
            om += p_norm[li * ku + static_cast<std::size_t>(k)] * pair_val(k);
        }
        for (int j = 0; j < k1; ++j) {
            const auto slot = gi * totu + static_cast<std::size_t>(k0 + j);
            const int ix = ix1[i * static_cast<std::size_t>(k1) + static_cast<std::size_t>(j)];
            const double w_u = 2.0 * weights[slot];
            ws1 += w_u;
            wmax = std::max(wmax, w_u);
            cm += w_u * pair_val(ix);
            req(worlds[slot * kRankCubeWorldBytes] == static_cast<std::uint8_t>(ix) &&
                    worlds[slot * kRankCubeWorldBytes + 1U] == static_cast<std::uint8_t>(li + 10U),
                "Stage2 world gather");
        }
        req(std::abs(ws1 - 1.0) <= 1.0e-13 && std::abs(cm - om) <= 1.0e-11,
            "Stage2 mass & moment <= 1e-11");
        req(wmax <= 1.0 / static_cast<double>(k1 - 1) + 1.0e-12 &&
                es1[i] >= static_cast<double>(k1 - 1) - 1.0e-9,
            "Stage2 Lean#113 rank<=2 cap");
    }

    // Negative & out-of-bounds guards must leave sentinel buffers untouched.
    const auto w_guard = worlds;
    const auto wv_guard = wv;
    const auto wt_guard = weights;
    const std::int32_t bad_g[3] = {-1, kG, 2};
    const std::int32_t bad_l[3] = {0, 0, -2};
    const std::int32_t bad_sc[6] = {0, 1, 0, 1, 0, 1};
    RankCubeStage2RecompInput in_bad = in2;
    in_bad.global_roots = bad_g;
    in_bad.local_roots = bad_l;
    in_bad.surv_cols = bad_sc;
    in_bad.n_sel = 3;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.n_sel = -4;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.n_sel = 1;
    in_bad.k0 = -1;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.k0 = k0;
    in_bad.k1 = 0;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    in_bad.k1 = k1;
    in_bad.K_prop = -5;
    rank_cube_recompress_stage2_batch(in_bad, worlds.data(), wv.data(), weights.data());
    req(worlds == w_guard && wv == wv_guard && weights == wt_guard, "Stage2 negative bounds guard");
}

}  // namespace

int main() {
    constexpr int kG = 128, kK = 192, kD = 12, kT = 32;
    const auto b = make_batch(kG, kK, kD, 0x20261227CAFEBABEULL);
    const double max_rel = test_moments(b, kT), max_z = test_unbiasedness();
    test_det_and_lean169(b, kT);
    test_edges();
    const auto [kahan_err, p03_z] = test_audit_regressions();
    const double ctrl_err = test_stage0_settlement_and_moments();
    test_stage2_recompression();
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
        "kahan_err=%.3e | p03_z=%.2f | ctrl_err=%.3e | 1T=%.3f ms (%.2f us/root) | auto_MT=%.3f "
        "ms (%.2f us/root)\n",
        kG,
        kK,
        kD,
        kT,
        max_rel,
        max_z,
        kahan_err,
        p03_z,
        ctrl_err,
        ms1,
        ms1 * 1000.0 / kG,
        msm,
        msm * 1000.0 / kG
    );
    return 0;
}
