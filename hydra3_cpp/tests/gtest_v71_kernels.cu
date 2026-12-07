#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using u8 = std::uint8_t;
using i8 = std::int8_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using Vf = std::vector<float>;

std::mt19937_64 g_rng(0x71B10C4ULL);

std::size_t sz(int n) noexcept {
    return static_cast<std::size_t>(n);
}

double D(float x) noexcept {
    return static_cast<double>(x);
}

float F(double x) noexcept {
    return static_cast<float>(x);
}

void sync_gpu() {
    cuda_check(cudaDeviceSynchronize(), "v71_k sync");
}

template <typename T>
void h2d(T* d, const std::vector<T>& s) {
    cuda_check(cudaMemcpy(d, s.data(), s.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
}

template <typename T>
std::vector<T> d2h(const T* s, std::size_t n) {
    std::vector<T> o(n);
    cuda_check(cudaMemcpy(o.data(), s, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return o;
}

template <typename T>
struct Dev {
    GpuArena b;
    std::size_t n = 0U;

    explicit Dev(std::size_t c) : b(c * sizeof(T)), n(c) {
        b.zero_async(nullptr);
    }

    explicit Dev(const std::vector<T>& h) : b(h.size() * sizeof(T)), n(h.size()) {
        h2d(b.at<T>(0U), h);
    }

    Dev(std::initializer_list<T> il) : Dev(std::vector<T>(il)) {}

    T* p(std::size_t o = 0U) const noexcept {
        return b.at<T>(0U) + o;
    }

    std::vector<T> host() const {
        return d2h<T>(b.at<T>(0U), n);
    }

    operator T*() const noexcept {
        return b.at<T>(0U);
    }
};

using Df = Dev<float>;

Vf mrand(std::size_t n, float lo = -0.6F, float hi = 0.6F) {
    std::uniform_real_distribution<float> d(lo, hi);
    Vf o(n);
    for (float& x : o) {
        x = d(g_rng);
    }
    return o;
}

Df rnd(std::size_t n, float lo = -0.6F, float hi = 0.6F) {
    return Df(mrand(n, lo, hi));
}

template <typename T>
std::vector<T> dup2(std::vector<T> v) {
    v.insert(v.end(), v.begin(), v.end());
    return v;
}

float max_diff(const Vf& a, const Vf& b) {
    EXPECT_EQ(a.size(), b.size());
    float mx = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) {
        EXPECT_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]));
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

float max_abs(const Vf& a, std::size_t s = 0U, std::size_t e = 0U) {
    const std::size_t hi = (e == 0U) ? a.size() : e;
    float mx = 0.0F;
    for (std::size_t i = s; i < hi; ++i) {
        EXPECT_TRUE(std::isfinite(a[i]));
        mx = std::max(mx, std::fabs(a[i]));
    }
    return mx;
}

TEST(V71Kernels, RmsNormWeightedAndParamFree) {
    constexpr int kR = 8, kW = 512;
    const Vf hx = mrand(sz(kR * kW), -1.0F, 1.0F), hg = mrand(sz(kW), 0.5F, 1.5F);
    const Vf hdx0 = mrand(hx.size(), -0.5F, 0.5F);
    Df x(hx), g(hg), y(hx.size()), rst(sz(kR)), dy = rnd(hx.size()), dx(hx.size()), dg(sz(kW));
    RmsNormConfig c{kR, kW, 1.0e-6F, false};
    launch_v71_rmsnorm_fwd(c, {x, g, y, rst}, nullptr);
    launch_v71_rmsnorm_bwd(c, {x, g, rst, dy, dx, dg}, nullptr);
    sync_gpu();
    const Vf yw = y.host(), dxw = dx.host();
    h2d<float>(dx, hdx0);
    c.accumulate_dx = true;
    launch_v71_rmsnorm_bwd(c, {x, g, rst, dy, dx, dg}, nullptr);
    sync_gpu();
    const Vf dxa = dx.host();
    for (std::size_t i = 0; i < hx.size(); ++i) {
        EXPECT_NEAR(dxa[i], hdx0[i] + dxw[i], 1.0e-5F);
    }
    c.accumulate_dx = false;
    launch_v71_rmsnorm_fwd(c, {x, nullptr, y, rst}, nullptr);
    launch_v71_rmsnorm_bwd(c, {x, nullptr, rst, dy, dx, nullptr}, nullptr);
    sync_gpu();
    const Vf ypf = y.host();
    EXPECT_GT(max_abs(dx.host()), 1.0e-3F);
    for (int r = 0; r < kR; ++r) {
        double sq = 0.0;
        for (int j = 0; j < kW; ++j) {
            sq += D(hx[sz(r * kW + j)]) * D(hx[sz(r * kW + j)]);
        }
        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(kW) + 1.0e-6);
        for (int j = 0; j < kW; ++j) {
            const std::size_t i = sz(r * kW + j);
            EXPECT_NEAR(ypf[i], F(D(hx[i]) * inv), 1.0e-5F);
            EXPECT_NEAR(yw[i], F(D(hx[i]) * inv * D(hg[sz(j)])), 1.0e-5F);
        }
    }
}

TEST(V71Kernels, GeluErffExactVsFormula) {
    constexpr int kR = 16, kW = 128;
    const Vf hx = mrand(sz(kR * kW), -5.0F, 5.0F), hb = mrand(sz(kW), -0.5F, 0.5F);
    const Vf hdy = mrand(hx.size(), -0.8F, 0.8F);
    Df x(hx), b(hb), y(hx.size()), pre(hx.size()), dy(hdy), dx(hx.size()), db(hb.size());
    const GeluErffConfig c{kR, kW, true};
    launch_v71_gelu_erff_fwd(c, {x, b, y, pre, nullptr, nullptr}, nullptr);
    launch_v71_gelu_erff_bwd(c, {pre, nullptr, dx, pre, dy, db}, nullptr);
    sync_gpu();
    const Vf yh = y.host(), dxh = dx.host(), dbh = db.host();
    std::vector<double> rdb(sz(kW), 0.0);
    for (int r = 0; r < kR; ++r) {
        for (int j = 0; j < kW; ++j) {
            const std::size_t i = sz(r * kW + j);
            const double u = D(hx[i]) + D(hb[sz(j)]);
            const double cdf = 0.5 * (1.0 + std::erf(u * 0.70710678118654752440));
            const double rdx =
                D(hdy[i]) * (cdf + u * std::exp(-0.5 * u * u) * 0.39894228040143267794);
            EXPECT_NEAR(yh[i], F(u * cdf), 1.0e-5F);
            EXPECT_NEAR(dxh[i], F(rdx), 1.0e-5F);
            rdb[sz(j)] += rdx;
        }
    }
    for (int j = 0; j < kW; ++j) {
        EXPECT_NEAR(dbh[sz(j)], F(rdb[sz(j)]), 1.0e-4F);
    }
}

TEST(V71Kernels, QkRmsNormHeads) {
    constexpr int kR = 12, kH = 8, kHd = 64, kW = kH * kHd, kS = 4 * kW;
    const Vf hq = mrand(sz(kR * kS), -1.0F, 1.0F);
    const Vf hqg = mrand(sz(kW), 0.5F, 1.5F), hkg = mrand(sz(kW), 0.5F, 1.5F);
    Df qgkv(hq), qg(hqg), kg(hkg), qn(sz(kR * kW)), kn(sz(kR * kW)), qr(sz(kR * kH));
    Df kr(qr.n), dqn = rnd(qn.n), dkn = rnd(kn.n), dg(Vf(hq.size(), 7.0F)), dqg(qg.n), dkg(kg.n);
    const QkRmsNormConfig c{kR, kH, kHd, kS, 1.0e-6F};
    launch_v71_qk_rmsnorm_fwd(c, {qgkv, qg, kg, qn, kn, qr, kr}, nullptr);
    launch_v71_qk_rmsnorm_bwd(c, {qgkv, qg, kg, qr, kr, dqn, dkn, dg, dqg, dkg}, nullptr);
    sync_gpu();
    const Vf qnh = qn.host(), knh = kn.host(), dgh = dg.host();
    for (int r = 0; r < kR; ++r) {
        for (int h = 0; h < kH; ++h) {
            double sqq = 0.0, sqk = 0.0;
            const std::size_t qb = sz(r * kS + h * kHd), kb = sz(r * kS + 2 * kW + h * kHd);
            for (int d = 0; d < kHd; ++d) {
                sqq += D(hq[qb + sz(d)]) * D(hq[qb + sz(d)]);
                sqk += D(hq[kb + sz(d)]) * D(hq[kb + sz(d)]);
            }
            const double rq = 1.0 / std::sqrt(sqq / static_cast<double>(kHd) + 1.0e-6);
            const double rk = 1.0 / std::sqrt(sqk / static_cast<double>(kHd) + 1.0e-6);
            for (int d = 0; d < kHd; ++d) {
                const std::size_t j = sz(h * kHd + d), i = sz(r * kW) + j;
                EXPECT_NEAR(qnh[i], F(D(hq[qb + sz(d)]) * rq * D(hqg[j])), 1.0e-5F);
                EXPECT_NEAR(knh[i], F(D(hq[kb + sz(d)]) * rk * D(hkg[j])), 1.0e-5F);
                EXPECT_EQ(dgh[sz(r * kS + kW) + j], 7.0F);
                EXPECT_EQ(dgh[sz(r * kS + 3 * kW) + j], 7.0F);
            }
        }
    }
}

TEST(V71Kernels, AttnG1FwdBwdAndHealthCounters) {
    constexpr int kB = 2, kT = 39, kH = 8, kHd = 64, kW = kH * kHd;
    Vf hq = mrand(sz(kB * kT * 4 * kW), -0.8F, 0.8F);
    const Vf hdo = mrand(sz(kB * kT * kW), -0.5F, 0.5F);
    for (int row = 0; row < kB * kT; ++row) {
        std::fill_n(hq.data() + sz(row * 4 * kW + kW + 6 * kHd), kHd, -8.0F);
        std::fill_n(hq.data() + sz(row * 4 * kW + kW + 7 * kHd), kHd, 8.0F);
    }
    Df q = rnd(hdo.size()), k = rnd(hdo.size()), qgkv(hq), out(q.n), raw(q.n);
    Df lse(sz(kB * kH * kT)), st(sz(kH * 4)), dout(hdo), dq(q.n), dk(k.n), dg(hq.size());
    const AttnG1Config c{kB, kT, kH, kHd, true};
    launch_v71_attn_g1_fwd(c, {q, k, qgkv, out, lse, raw, st}, nullptr);
    launch_v71_attn_g1_bwd(c, {q, k, qgkv, raw, lse, dout, dq, dk, dg}, nullptr);
    sync_gpu();
    const Vf oh = out.host(), rh = raw.host(), sth = st.host(), dgh = dg.host();
    for (int row = 0; row < kB * kT; ++row) {
        for (int j = 0; j < kW; ++j) {
            const std::size_t oi = sz(row * kW + j), gi = sz(row * 4 * kW + kW + j);
            const float sig = 1.0F / (1.0F + std::exp(-hq[gi]));
            EXPECT_NEAR(oh[oi], rh[oi] * sig, 1.0e-5F);
            EXPECT_NEAR(dgh[gi], hdo[oi] * rh[oi] * sig * (1.0F - sig), 1.0e-5F);
        }
    }
    const float nh = static_cast<float>(kB * kT * kHd);
    for (int h = 0; h < 6; ++h) {
        const float mean = sth[sz(h * 4)] / nh;
        EXPECT_TRUE(mean > 0.30F && mean < 0.70F);
        EXPECT_GT(std::sqrt(std::max(0.0F, sth[sz(h * 4 + 1)] / nh - mean * mean)), 0.03F);
        EXPECT_EQ(sth[sz(h * 4 + 2)] + sth[sz(h * 4 + 3)], 0.0F);
    }
    EXPECT_TRUE(sth[26] > 0.5F && sth[27] == 0.0F && sth[30] == 0.0F && sth[31] > 0.5F);
}

TEST(V71Kernels, SublayerAttnRes1PassAndExactPullEquivalence) {
    constexpr int kR = 12, kW = 64, kSrc = 17;
    const std::size_t re = sz(kR * kW);
    const Vf hv = mrand(sz(kSrc) * re, -0.8F, 0.8F);
    const Vf hq = mrand(sz(kSrc * kW), -0.4F, 0.4F), hdy = mrand(sz(kSrc) * re);
    Df v(hv), qa(hq), dya(hdy), out(re), aq(sz(kR * kSrc)), rq(sz(kR * kSrc));
    Df dvs(hv.size()), dqs(hq.size()), dvp(hv.size()), dqp(hq.size());
    Vf hab(sz(kSrc * kR * kSrc), 0.0F), hrb(sz(kSrc * kR * kSrc), 0.0F);
    const double isw = 1.0 / std::sqrt(static_cast<double>(kW));
    for (int q = 0; q < kSrc; ++q) {
        const int ns = q + 1;
        const SublayerAttnResConfig fc{kR, kW, ns, 0, 1.0e-6F};
        float *qp = qa.p(sz(q * kW)), *dyp = dya.p(sz(q) * re), *dqp0 = dqs.p(sz(q * kW));
        launch_v71_sublayer_attnres_fwd(fc, {v, qp, out, aq, rq}, nullptr);
        launch_v71_sublayer_attnres_bwd(fc, {v, qp, aq, rq, dyp, dvs, dqp0, q > 0}, nullptr);
        sync_gpu();
        const Vf oh = out.host(), aqh = aq.host(), rqh = rq.host();
        for (int r = 0; r < kR; ++r) {
            std::vector<double> sc(sz(ns));
            double mx = -1.0e300, se = 0.0;
            for (int s = 0; s < ns; ++s) {
                double sq = 0.0, dot = 0.0;
                for (int c = 0; c < kW; ++c) {
                    const double vv = D(hv[sz(s) * re + sz(r * kW + c)]);
                    sq += vv * vv;
                    dot += vv * D(hq[sz(q * kW + c)]);
                }
                sc[sz(s)] = dot * isw / std::sqrt(sq / static_cast<double>(kW) + 1.0e-6);
                mx = std::max(mx, sc[sz(s)]);
                hab[sz((q * kR + r) * kSrc + s)] = aqh[sz(r * ns + s)];
                hrb[sz((q * kR + r) * kSrc + s)] = rqh[sz(r * ns + s)];
            }
            for (double& x : sc) {
                x = std::exp(x - mx);
                se += x;
            }
            for (int c = 0; c < kW; ++c) {
                double ref = 0.0;
                for (int s = 0; s < ns; ++s) {
                    ref += (sc[sz(s)] / se) * D(hv[sz(s) * re + sz(r * kW + c)]);
                }
                EXPECT_NEAR(oh[sz(r * kW + c)], F(ref), 1.0e-5F);
            }
        }
    }
    Df ab(hab), rb(hrb);
    const SublayerAttnResConfig pc{kR, kW, kSrc, kSrc, 1.0e-6F};
    for (int s = 0; s < kSrc; ++s) {
        const SublayerAttnResBwdViews pv{v, qa, dya, ab, rb, dvp, dqp, s, kSrc, false};
        launch_v71_sublayer_attnres_pull_bwd(pc, pv, nullptr);
    }
    sync_gpu();
    EXPECT_LT(max_diff(dvs.host(), dvp.host()), 1.0e-5F);
    EXPECT_LT(max_diff(dqs.host(), dqp.host()), 1.0e-5F);
}

TEST(V71Kernels, ScorerSoftCapBoundsAndZeroPadding) {
    constexpr int kB = 2, kTot = 9, kCap = 16, kW = 64;
    Vf htok = mrand(sz(kB * kTokenCount * kTokenWidth), -0.4F, 0.4F);
    for (int i = 0; i < kB * kTileFaces; ++i) {
        const int b = i / kTileFaces, t = i % kTileFaces;
        htok[sz((b * kTokenCount + t) * kTokenWidth)] = static_cast<float>((b + t) % 5);
        htok[sz((b * kTokenCount + t) * kTokenWidth + 1)] = static_cast<float>((b + t) & 1);
    }
    std::vector<i8> hd(sz(kCap * kActionWidth), -127);
    for (int r = 0; r < kTot; ++r) {
        i8* d = hd.data() + sz(r * kActionWidth);
        d[0] = static_cast<i8>(r);
        d[1] = static_cast<i8>(r % kActionKindCount);
        d[2] = static_cast<i8>(r % 4);
        d[3] = static_cast<i8>((r == 0) ? -1 : ((r * 3) % kTileFaces));
        d[7] = static_cast<i8>((r * 5) % kTileFaces);
        d[8] = d[9] = d[10] = -1;
    }
    Df tok(htok), enc = rnd(sz(kB * kTokenCount * kW)), kind = rnd(sz(kActionKindCount * kW));
    Df nt = rnd(sz(kW)), ein(Vf(sz(kCap * 6 * kW), 99.0F)), din(Vf(sz(kCap * 4 * kW), 99.0F));
    Df denc(enc.n), dk(kind.n), dnt(nt.n), rst(sz(kCap)), zr(sz(kCap)), lg(Vf(sz(kCap), 77.0F));
    Df h1 = rnd(sz(kCap * kW), -1.0F, 1.0F), w3 = rnd(sz(kW), -20.0F, 20.0F);
    Df dlg = rnd(sz(kCap)), dh1(h1.n), dw3(w3.n);
    Dev<i8> desc(hd);
    Dev<u32> off{0U, 4U};
    Dev<u8> lc{4U, 5U};
    const ScorerEditV71Config ec{kB, kTot, kCap, kW, kTokenWidth, 18.0F, 1.0e-6F};
    const ScorerEditV71BwdViews bv{tok, enc, desc, off, lc, ein, din, denc, dk, dnt};
    launch_v71_scorer_edit_gather_fwd(ec, {tok, enc, desc, off, lc, kind, nt, ein, din}, nullptr);
    launch_v71_scorer_edit_gather_bwd(ec, bv, nullptr);
    const SoftCapConfig sc{kTot, kCap, kW, 18.0F, 1.0e-6F};
    launch_v71_scorer_dot_softcap_fwd(sc, {h1, w3, rst, zr, lg}, nullptr);
    launch_v71_scorer_dot_softcap_bwd(sc, {h1, w3, rst, zr, dlg, dh1, dw3}, nullptr);
    sync_gpu();
    const Vf lgh = lg.host(), zrh = zr.host();
    EXPECT_EQ(max_abs(lgh, sz(kTot)) + max_abs(dh1.host(), sz(kTot * kW)), 0.0F);
    EXPECT_EQ(
        max_abs(ein.host(), sz(kTot * 6 * kW)) + max_abs(din.host(), sz(kTot * 4 * kW)),
        0.0F
    );
    for (int r = 0; r < kTot; ++r) {
        EXPECT_LE(std::fabs(lgh[sz(r)]), 18.0F);
        EXPECT_NEAR(lgh[sz(r)], 18.0F * std::tanh(zrh[sz(r)] / 18.0F), 1.0e-5F);
    }
    EXPECT_GT(max_abs(dw3.host()), 1.0e-4F);
}

TEST(V71Kernels, Pma4SimBaV2AndWeightedHlGauss) {
    constexpr int kB = 4, kT = 39, kS = 4, kH = 8, kHd = 64, kW = kH * kHd, kBins = 21;
    Df sq = rnd(sz(kS * kW)), kp = rnd(sz(kB * kT * kW)), vp = rnd(sz(kB * kT * kW));
    Df pool(sz(kB * kS * kW)), prob(sz(kB * kH * kS * kT)), dp = rnd(pool.n);
    Df dsq(sq.n), dk(kp.n), dv(vp.n), sx = rnd(sz(kB * kW)), sr = rnd(sz(kB * kW));
    Df sa = rnd(sz(kW), 0.1F, 0.9F), so(sx.n), sinv(sz(kB)), sdo = rnd(sx.n);
    Df sdx(sx.n), sdr(sr.n), sda(sa.n), hz = rnd(sz(kB * kBins), -1.5F, 1.5F);
    Df ht{-0.7F, 0.15F, 0.6F, -0.25F}, hw1{0.5F, 0.0F, 1.8F, 2.2F}, hw5{2.5F, 0.0F, 9.0F, 11.0F};
    Df dz1(hz.n), dz5(hz.n), hl1(1U), hl5(1U), hexp(sz(kB));
    const Pma4Config pc{kB, kT, kS, kH, kHd};
    launch_v71_pma4_fwd(pc, {sq, kp, vp, pool, prob}, nullptr);
    launch_v71_pma4_bwd(pc, {sq, kp, vp, prob, dp, dsq, dk, dv}, nullptr);
    const SimBaV2V71Config sc{kB, kW, 1.0e-6F};
    launch_v71_simbav2_fwd(sc, {sx, sr, sa, so, sinv}, nullptr);
    launch_v71_simbav2_bwd(sc, {sx, sr, sa, sinv, sdo, sdx, sdr, sda}, nullptr);
    const HlGaussV71Config hc{kB, kBins, -1.0F, 1.0F, 0.075F, 1.0F};
    launch_v71_hl_gauss_loss_bwd(hc, {hz, ht, hw1, dz1, hl1, hexp}, nullptr);
    launch_v71_hl_gauss_loss_bwd(hc, {hz, ht, hw5, dz5, hl5, nullptr}, nullptr);
    sync_gpu();
    const Vf ph = prob.host(), soh = so.host(), dz1h = dz1.host();
    for (int i = 0; i < kB * kH * kS; ++i) {
        double s = 0.0;
        for (int t = 0; t < kT; ++t) {
            EXPECT_GE(ph[sz(i * kT + t)], 0.0F);
            s += D(ph[sz(i * kT + t)]);
        }
        EXPECT_NEAR(s, 1.0, 1.0e-5);
    }
    for (int b = 0; b < kB; ++b) {
        double n2 = 0.0;
        for (int c = 0; c < kW; ++c) {
            n2 += D(soh[sz(b * kW + c)]) * D(soh[sz(b * kW + c)]);
        }
        EXPECT_NEAR(std::sqrt(n2), 1.0, 1.0e-4);
    }
    EXPECT_NEAR(hl1.host()[0], hl5.host()[0], 1.0e-5F);
    EXPECT_LT(max_diff(dz1h, dz5.host()), 1.0e-5F);
    EXPECT_EQ(max_abs(dz1h, sz(kBins), sz(2 * kBins)), 0.0F);
}

TEST(V71Kernels, BeliefSeparateBilinearMeanReduced) {
    constexpr int kB = 2, kB2 = 4, kR = 32;
    std::vector<u8> ht1(sz(kB * 34), 0U);
    for (std::size_t i = 0; i < ht1.size(); ++i) {
        ht1[i] = (i % 7U == 0U) ? 255U : static_cast<u8>(i % 4U);
    }
    const std::vector<u8> ht2a{1U, 0U, 255U, 0U, 1U, 0U};
    const std::vector<u64> hwm{0x55ULL, 0xAAULL, 0xFFULL, 0x0FULL, 0x123ULL, 0x33ULL};
    Df b1t(dup2(mrand(sz(kB * 34 * kR)))), b1s(dup2(mrand(sz(kB * 4 * kR))));
    Df b1b = rnd(4U, -0.3F, 0.3F), b2t(dup2(mrand(sz(kB * 34 * kR))));
    Df b2s(dup2(mrand(sz(kB * 3 * kR)))), b2b{0.15F};
    Df b1z(sz(kB2 * 34 * 4)), b2z(sz(kB2 * 3 * 34)), b2az(dup2(mrand(sz(kB * 3), -1.0F, 1.0F)));
    Dev<u8> t1(dup2(ht1)), t2a(dup2(ht2a));
    Dev<u64> wm(dup2(hwm));
    Df dz1(b1z.n), dza(b2az.n), dz2(b2z.n), l1(3U), l2(3U);
    Df dt1(b1t.n), ds1(b1s.n), db1(4U), dt2(b2t.n), ds2(b2s.n), db2(1U);
    BeliefV71Config bc{kB, kR, 1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 21, 4};
    const BeliefV71FwdViews fv{b1t, b1s, b1b, b2t, b2s, b2b, b1z, b2z};
    BeliefV71LossViews lv{b1z, t1, b2az, t2a, b2z, wm, nullptr, dz1, dza, dz2, l1};
    const BeliefV71BwdViews bv{b1t, b1s, b2t, b2s, dz1, dz2, dt1, ds1, db1, dt2, ds2, db2};
    launch_v71_belief_bilinear_fwd(bc, fv, nullptr);
    launch_v71_belief_loss_bwd(bc, lv, nullptr);
    sync_gpu();
    const Vf dz2h = dz2.host();
    for (int i = 0; i < kB * 3; ++i) {
        const float mx = max_abs(dz2h, sz(i * 34), sz((i + 1) * 34));
        EXPECT_TRUE((ht2a[sz(i)] != 1U) ? (mx == 0.0F) : (mx > 1.0e-4F));
    }
    dz2.b.zero_async(nullptr);
    launch_v71_belief_bilinear_bwd(bc, bv, nullptr);
    sync_gpu();
    EXPECT_GT(max_abs(dt1.host()), 1.0e-4F);
    EXPECT_EQ(max_abs(dt2.host()) + max_abs(ds2.host()) + max_abs(db2.host()), 0.0F);
    bc.batch = kB2;
    lv.d_losses_out = l2;
    launch_v71_belief_bilinear_fwd(bc, fv, nullptr);
    launch_v71_belief_loss_bwd(bc, lv, nullptr);
    sync_gpu();
    const Vf l1h = l1.host(), l2h = l2.host();
    for (std::size_t j = 0; j < 3U; ++j) {
        EXPECT_GT(l1h[j], 0.0F);
        EXPECT_NEAR(l1h[j], l2h[j], 1.0e-5F);
    }
}

TEST(V71Kernels, CautiousAdamWNonFiniteSkipAndTailSafe) {
    constexpr std::size_t kN = 103U;
    Vf hg(kN, 0.1F);
    std::vector<u8> hgrp(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        hgrp[i] = static_cast<u8>(i % 3U);
    }
    Df p(Vf(kN, 0.5F)), g(hg), m(kN), v(kN), nsq(1U), rt(kN);
    Dev<__nv_bfloat16> bf(kN);
    Dev<u8> wd(std::vector<u8>(kN, 1U)), grp(hgrp);
    Dev<u32> nf(1U);
    launch_v71_grad_norm_sq(g, kN, nsq, nf, nullptr);
    using CAW = CautiousAdamWConfig;
    CAW c{kN, 1U, .01F, .02F, .03F, .9F, .95F, 1e-8F, .01F, 0.F, 5.F, true, false, 0ULL};
    const CautiousAdamWViews views{p, bf, g, m, v, nullptr, wd, grp, nsq, nf};
    launch_v71_cautious_adamw_step(c, views, nullptr);
    sync_gpu();
    EXPECT_EQ(nf.host()[0], 0U);
    const Vf p1 = p.host();
    EXPECT_LT(*std::max_element(p1.begin(), p1.end()), 0.5F);
    EXPECT_TRUE(p1[2] < p1[1] && p1[1] < p1[0]);
    hg[102] = std::numeric_limits<float>::quiet_NaN();
    h2d<float>(g, hg);
    launch_v71_grad_norm_sq(g, kN, nsq, nf, nullptr);
    c.step = 2U;
    launch_v71_cautious_adamw_step(c, views, nullptr);
    launch_v71_cast_f32_to_bf16(p, bf, kN, true, 99ULL, 2U, nullptr);
    launch_v71_cast_bf16_to_f32(bf, rt, kN, nullptr);
    sync_gpu();
    EXPECT_NE(nf.host()[0], 0U);
    EXPECT_EQ(max_diff(p1, p.host()), 0.0F);
    EXPECT_LT(max_diff(p1, rt.host()), 1.0e-2F);
}

TEST(V71Kernels, MuonPionOrthogonalityAndRmsScale) {
    constexpr int kM = 16, kN = 32;
    constexpr std::size_t kE = static_cast<std::size_t>(kM * kN);
    Vf hg = mrand(kE, -1.0F, 1.0F);
    for (int i = 0; i < kM * kN; ++i) {
        hg[sz(i)] *= 0.6F + 0.8F * static_cast<float>(i / kN) / static_cast<float>(kM - 1);
    }
    Df w(kE), g(hg), mom(kE), scr(2U * kE + sz(kN * kN)), nsq(1U);
    Dev<__nv_bfloat16> bf(kE);
    Dev<u32> nf(1U);
    launch_v71_grad_norm_sq(g, kE, nsq, nf, nullptr);
    const MuonPionConfig cfg{kM, kN, 5, 1.0e-2F, 0.95F, 0.0F, 0.2F, false, true, 7ULL, 1U};
    const MuonPionViews views{w, bf, g, mom, scr, nsq, 1.0e6F, nf};
    launch_v71_muon_pion_step(cfg, views, nullptr);
    sync_gpu();
    const Vf w1 = w.host();
    const double eff = D(cfg.lr) * D(cfg.rms_scale) * std::sqrt(static_cast<double>(kN));
    double sq = 0.0;
    for (int i = 0; i < kM; ++i) {
        for (int j = 0; j < kM; ++j) {
            double dot = 0.0;
            for (int c = 0; c < kN; ++c) {
                dot += D(w1[sz(i * kN + c)]) * D(w1[sz(j * kN + c)]);
            }
            sq += (i == j) ? dot : 0.0;
            dot /= (eff * eff);
            EXPECT_TRUE((i == j) ? (dot > 0.50 && dot < 1.45) : (std::fabs(dot) < 0.30));
        }
    }
    const double rms = std::sqrt(sq / static_cast<double>(kE));
    EXPECT_TRUE(rms > 0.55 * D(cfg.lr * cfg.rms_scale) && rms < 1.45 * D(cfg.lr * cfg.rms_scale));
    w.b.zero_async(nullptr);
    mom.b.zero_async(nullptr);
    for (int c = 0; c < kN; ++c) {
        hg[sz(c)] *= 1.0e-5F;
    }
    h2d<float>(g, hg);
    launch_v71_grad_norm_sq(g, kE, nsq, nf, nullptr);
    launch_v71_muon_pion_step(cfg, views, nullptr);
    sync_gpu();
    EXPECT_LT(max_abs(w.host()), F(5.0 * eff));
}

TEST(V71Kernels, PrivCriticZeroInitInvariance) {
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test(/*priv_critic=*/true);
    V71PolicyParams p(cfg, PrecisionMode::Fp32);
    p.init_seeded(111ULL, nullptr);
    const auto& ids = p.ids();
    ASSERT_TRUE(ids.priv_proj_w >= 0 && ids.priv_delta_w >= 0);
    const std::size_t ppn = p.specs()[sz(ids.priv_proj_w)].numel;
    const std::size_t pdn = p.specs()[sz(ids.priv_delta_w)].numel;
    EXPECT_EQ(max_abs(d2h(p.f32_ptr(ids.priv_proj_w), ppn)), 0.0F);
    EXPECT_EQ(max_abs(d2h(p.f32_ptr(ids.priv_delta_w), pdn)), 0.0F);
    Df tok = rnd(sz(4 * kTokenCount * cfg.token_width), -0.4F, 0.4F);
    Df p0(sz(4 * cfg.priv_feat_dim)), p1 = rnd(sz(4 * cfg.priv_feat_dim), -100.0F, 100.0F);
    Df v0(16U), v1(16U);
    V71ForwardWorkspace ws(cfg, 4, 8, PrecisionMode::Fp32);
    V71PolicyRunner runner;
    V71ForwardInputs in0{tok, nullptr, nullptr, nullptr, p0, 4, 0, 0}, in1 = in0;
    in1.priv_feats_f32 = p1;
    auto run2 = [&]() {
        runner.forward(p, ws, in0, {nullptr, v0, nullptr, nullptr}, nullptr);
        runner.forward(p, ws, in1, {nullptr, v1, nullptr, nullptr}, nullptr);
        sync_gpu();
        return max_diff(v0.host(), v1.host());
    };
    EXPECT_EQ(run2(), 0.0F);
    h2d(p.f32_ptr(ids.priv_proj_w), mrand(ppn, -0.2F, 0.2F));
    h2d(p.f32_ptr(ids.priv_delta_w), mrand(pdn, -0.2F, 0.2F));
    EXPECT_GT(run2(), 1.0e-3F);
}

TEST(V71Kernels, OptimizerZeroGradAndFrozenCtaInvariance) {
    // 1. CautiousAdamW: 960 zero-grad / frozen elements sharing a CTA with 64 active elements
    // must NOT inflate cautious_scale (must match active-only run), and zero-grad/lr==0 params
    // must remain bit-exact in both FP32 and BF16 (no CWD drift or BF16-SR jitter).
    constexpr std::size_t kAct = 64U;
    constexpr std::size_t kTot = 1024U;
    Vf p_all(kTot, 0.75F), g_all(kTot, 0.0F), m_all(kTot, 0.25F), v_all(kTot, 0.05F);
    std::vector<u8> grp_all(kTot, 0U);
    for (std::size_t i = 0U; i < kAct; ++i) {
        g_all[i] = (i < 32U) ? 0.4F : -0.4F;  // 32 aligned, 32 anti-aligned -> phi == 0.5
        m_all[i] = 0.2F;
        grp_all[i] = 2U;  // critic lr group
    }
    for (std::size_t i = 512U; i < kTot; ++i) {
        g_all[i] = 0.5F;  // nonzero grad on frozen lr_enc == 0 group
        grp_all[i] = 0U;
    }
    Df d_pa(p_all), d_ga(g_all), d_ma(m_all), d_va(v_all), d_nsqa(1U);
    Dev<__nv_bfloat16> d_bfa(kTot);
    Dev<u8> d_wda(std::vector<u8>(kTot, 1U)), d_grpa(grp_all);
    Dev<u32> d_nfa(1U);
    launch_v71_cast_f32_to_bf16(d_pa, d_bfa, kTot, false, 0ULL, 0U, nullptr);
    sync_gpu();
    const auto bf_before = d_bfa.host();

    Vf p_ref(p_all.begin(), p_all.begin() + static_cast<std::ptrdiff_t>(kAct));
    Vf g_ref(g_all.begin(), g_all.begin() + static_cast<std::ptrdiff_t>(kAct));
    Vf m_ref(m_all.begin(), m_all.begin() + static_cast<std::ptrdiff_t>(kAct));
    Vf v_ref(v_all.begin(), v_all.begin() + static_cast<std::ptrdiff_t>(kAct));
    Df d_pr(p_ref), d_gr(g_ref), d_mr(m_ref), d_vr(v_ref), d_nsqr(1U);
    Dev<__nv_bfloat16> d_bfr(kAct);
    Dev<u8> d_wdr(std::vector<u8>(kAct, 1U)), d_grpr(std::vector<u8>(kAct, 2U));
    Dev<u32> d_nfr(1U);

    using CAW = CautiousAdamWConfig;
    const CAW
        ca{kTot, 5U, 0.0F, 0.0F, 0.01F, 0.9F, 0.98F, 1e-8F, 0.05F, 0.0F, 0.0F, true, true, 42ULL};
    const CAW
        cr{kAct, 5U, 0.0F, 0.0F, 0.01F, 0.9F, 0.98F, 1e-8F, 0.05F, 0.0F, 0.0F, true, true, 42ULL};
    launch_v71_grad_norm_sq(d_ga, kTot, d_nsqa, d_nfa, nullptr);
    launch_v71_grad_norm_sq(d_gr, kAct, d_nsqr, d_nfr, nullptr);
    launch_v71_cautious_adamw_step(
        ca,
        {d_pa, d_bfa, d_ga, d_ma, d_va, nullptr, d_wda, d_grpa, d_nsqa, d_nfa},
        nullptr
    );
    launch_v71_cautious_adamw_step(
        cr,
        {d_pr, d_bfr, d_gr, d_mr, d_vr, nullptr, d_wdr, d_grpr, d_nsqr, d_nfr},
        nullptr
    );
    sync_gpu();
    const Vf pa_after = d_pa.host(), pr_after = d_pr.host();
    const Vf ma_after = d_ma.host(), va_after = d_va.host();
    const auto bf_after = d_bfa.host();
    for (std::size_t i = 0U; i < kAct; ++i) {
        EXPECT_NEAR(pa_after[i], pr_after[i], 1.0e-6F) << "active idx=" << i;
    }
    for (std::size_t i = kAct; i < kTot; ++i) {
        EXPECT_FLOAT_EQ(pa_after[i], p_all[i]) << "untouched idx=" << i;
        EXPECT_EQ(std::memcmp(&bf_after[i], &bf_before[i], sizeof(__nv_bfloat16)), 0)
            << "bf16 jitter idx=" << i;
        if (i >= 512U) {
            EXPECT_FLOAT_EQ(ma_after[i], m_all[i]) << "frozen m idx=" << i;
            EXPECT_FLOAT_EQ(va_after[i], v_all[i]) << "frozen v idx=" << i;
        }
    }

    // 2. MuonClipPion: zero-grad 2D matrix with nonzero momentum stays bit-exact in FP32 & BF16.
    constexpr int kM = 16, kN = 32;
    constexpr std::size_t kE = static_cast<std::size_t>(kM * kN);
    const Vf w0 = mrand(kE, -0.5F, 0.5F), mom0 = mrand(kE, -0.3F, 0.3F), g0(kE, 0.0F);
    for (const bool cautious : {true, false}) {
        Df w(w0), g(g0), mom(mom0), scr(2U * kE + sz(kN * kN)), nsq(1U);
        Dev<__nv_bfloat16> bf(kE);
        Dev<u32> nf(1U);
        launch_v71_cast_f32_to_bf16(w, bf, kE, false, 0ULL, 0U, nullptr);
        sync_gpu();
        const auto mbf0 = bf.host();
        launch_v71_grad_norm_sq(g, kE, nsq, nf, nullptr);
        const MuonPionConfig mc{kM, kN, 5, 1.0e-2F, 0.95F, 0.02F, 0.2F, cautious, true, 99ULL, 3U};
        launch_v71_muon_pion_step(mc, {w, bf, g, mom, scr, nsq, 1.0e6F, nf}, nullptr);
        sync_gpu();
        EXPECT_EQ(max_diff(w0, w.host()), 0.0F) << "cautious=" << cautious;
        const auto mbf1 = bf.host();
        for (std::size_t i = 0U; i < kE; ++i) {
            EXPECT_EQ(std::memcmp(&mbf1[i], &mbf0[i], sizeof(__nv_bfloat16)), 0)
                << "muon bf16 jitter cautious=" << cautious << " i=" << i;
        }
    }
}

TEST(V71Kernels, StandardWdModesNormDecayAndSimbaWeightProj) {
    // 1-3. Standard decoupled WD (cautious_wd=false) vs legacy CWD, norm_wd (wd_mode=2),
    // and critic-only weight_decay_critic (grp=2).
    constexpr std::size_t kN = 9U;
    constexpr float kLr = 0.05F;
    constexpr float kWd = 0.10F;
    constexpr float kWdCritic = 0.40F;
    constexpr float kNormWd = 0.05F;
    const Vf p0{1.0F, 1.0F, 2.0F, 2.0F, 0.2F, 1.0F, 1.0F, 1.0F, 1.0F};
    const Vf g0{-0.2F, 0.0F, 0.0F, 0.2F, 0.2F, 0.2F, 0.2F, 0.2F, 0.2F};
    const Vf m0{-0.2F, 0.25F, 0.25F, -0.2F, -0.2F, -0.2F, -0.2F, -0.2F, -0.2F};
    const Vf v0(kN, 0.04F);
    const std::vector<u8> hwd{1U, 1U, 2U, 2U, 2U, 1U, 1U, 1U, 0U};
    const std::vector<u8> hgrp{0U, 0U, 0U, 0U, 0U, 0U, 1U, 2U, 2U};

    auto run_opt = [&](bool use_cautious_wd, float wd_critic, std::vector<__nv_bfloat16>& bf_out) {
        Df dp(p0), dg(g0), dm(m0), dv(v0);
        Dev<__nv_bfloat16> dbf(kN);
        Dev<u8> dwd(hwd), dgrp(hgrp);
        launch_v71_cast_f32_to_bf16(dp, dbf, kN, false, 0ULL, 0U, nullptr);
        CautiousAdamWConfig cfg{};
        cfg.total_numel = kN;
        cfg.step = 5U;
        cfg.lr_enc = kLr;
        cfg.lr_scorer = kLr;
        cfg.lr_critic = kLr;
        cfg.beta1 = 0.9F;
        cfg.beta2 = 0.95F;
        cfg.eps = 1.0e-8F;
        cfg.weight_decay = kWd;
        cfg.max_grad_norm = 0.0F;
        cfg.cautious = true;
        cfg.fair_cast_sr = false;
        cfg.weight_decay_critic = wd_critic;
        cfg.norm_wd = kNormWd;
        cfg.cautious_wd = use_cautious_wd;
        const CautiousAdamWViews views{dp, dbf, dg, dm, dv, nullptr, dwd, dgrp, nullptr, nullptr};
        launch_v71_cautious_adamw_step(cfg, views, nullptr);
        sync_gpu();
        bf_out = dbf.host();
        return dp.host();
    };

    std::vector<__nv_bfloat16> bf_std, bf_cwd, bf_inh;
    const Vf p_std = run_opt(/*use_cautious_wd=*/false, kWdCritic, bf_std);
    const Vf p_cwd = run_opt(/*use_cautious_wd=*/true, kWdCritic, bf_cwd);
    const Vf p_inh = run_opt(/*use_cautious_wd=*/false, -1.0F, bf_inh);

    // 1. Outward-growing active weight (w=1.0, g=-0.2, m=-0.2 -> u_raw * w_old < 0):
    // standard decoupled WD shrinks it vs legacy CWD; zero-grad weights stay bit-exact.
    EXPECT_LT(p_std[0], p_cwd[0]);
    EXPECT_NEAR(p_cwd[0] - p_std[0], kLr * kWd * p0[0], 1.0e-6F);
    for (const std::size_t zi : {std::size_t{1U}, std::size_t{2U}}) {
        EXPECT_FLOAT_EQ(p_std[zi], p0[zi]);
        EXPECT_FLOAT_EQ(p_cwd[zi], p0[zi]);
        const __nv_bfloat16 exp_bf = __float2bfloat16(p0[zi]);
        EXPECT_EQ(std::memcmp(&bf_std[zi], &exp_bf, sizeof(__nv_bfloat16)), 0);
        EXPECT_EQ(std::memcmp(&bf_cwd[zi], &exp_bf, sizeof(__nv_bfloat16)), 0);
    }

    // 2. wd_mode == 2 pulls norm gammas toward 1.0 from both above (2.0) and below (0.2).
    EXPECT_LT(p_std[3], p0[3]);
    EXPECT_NEAR(p_std[3], p0[3] - kLr * kNormWd * (p0[3] - 1.0F), 1.0e-6F);
    EXPECT_GT(p_std[4], p0[4]);
    EXPECT_NEAR(p_std[4], p0[4] - kLr * kNormWd * (p0[4] - 1.0F), 1.0e-6F);

    // 3. weight_decay_critic applies strictly to grp == 2 and leaves grp == 0/1 at weight_decay.
    EXPECT_NEAR(p_std[5], p0[5] - kLr * kWd * p0[5], 1.0e-6F);
    EXPECT_NEAR(p_std[6], p0[6] - kLr * kWd * p0[6], 1.0e-6F);
    EXPECT_NEAR(p_std[5], p_std[6], 1.0e-7F);
    EXPECT_NEAR(p_std[7], p0[7] - kLr * kWdCritic * p0[7], 1.0e-6F);
    EXPECT_LT(p_std[7], p_std[5]);
    EXPECT_FLOAT_EQ(p_std[8], p0[8]);  // wd_mode == 0 disables WD even on critic group
    EXPECT_NEAR(p_inh[7], p_inh[5], 1.0e-7F);  // weight_decay_critic < 0 inherits weight_decay

    // 4. SimBaV2 weight L2 row projection: [16, 64] unit-norm rows, BF16 mirror update,
    // and complete skip when *nonfinite_flag != 0.
    constexpr int kRows = 16;
    constexpr int kCols = 64;
    constexpr std::size_t kMat = static_cast<std::size_t>(kRows * kCols);
    Vf hw = mrand(kMat, -2.5F, 2.5F);
    for (int r = 0; r < kRows; ++r) {
        const float scale = 0.25F + 0.5F * static_cast<float>(r);
        for (int c = 0; c < kCols; ++c) {
            hw[sz(r * kCols + c)] *= scale;
        }
        float& lead = hw[sz(r * kCols)];
        lead += (lead >= 0.0F) ? 0.5F : -0.5F;
    }
    const __nv_bfloat16 kSentinelBf = __float2bfloat16(9.0F);
    Df d_w(hw);
    Dev<__nv_bfloat16> d_wbf(std::vector<__nv_bfloat16>(kMat, kSentinelBf));
    Dev<u32> d_nf(std::vector<u32>{1U});
    const SimBaV2WeightProjConfig proj_cfg{kRows, kCols, 1.0e-8F};
    const SimBaV2WeightProjViews proj_views{d_w, d_wbf, d_nf};

    launch_v71_simbav2_weight_l2_proj(proj_cfg, proj_views, nullptr);
    sync_gpu();
    EXPECT_EQ(max_diff(hw, d_w.host()), 0.0F);
    const auto bf_skip = d_wbf.host();
    for (std::size_t i = 0U; i < kMat; ++i) {
        EXPECT_EQ(std::memcmp(&bf_skip[i], &kSentinelBf, sizeof(__nv_bfloat16)), 0) << "i=" << i;
    }

    h2d<u32>(d_nf, {0U});
    launch_v71_simbav2_weight_l2_proj(proj_cfg, proj_views, nullptr);
    sync_gpu();
    const Vf wp = d_w.host();
    const auto wbf = d_wbf.host();
    for (int r = 0; r < kRows; ++r) {
        double orig_sq = 0.0;
        double proj_sq = 0.0;
        for (int c = 0; c < kCols; ++c) {
            const std::size_t idx = sz(r * kCols + c);
            orig_sq += D(hw[idx]) * D(hw[idx]);
            proj_sq += D(wp[idx]) * D(wp[idx]);
        }
        EXPECT_NEAR(std::sqrt(proj_sq), 1.0, 1.0e-5) << "row=" << r;
        const double inv_orig = 1.0 / std::sqrt(orig_sq);
        for (int c = 0; c < kCols; ++c) {
            const std::size_t idx = sz(r * kCols + c);
            EXPECT_NEAR(wp[idx], F(D(hw[idx]) * inv_orig), 1.0e-5F) << "r=" << r << " c=" << c;
            EXPECT_FLOAT_EQ(__bfloat162float(wbf[idx]), __bfloat162float(__float2bfloat16(wp[idx])))
                << "bf16 r=" << r << " c=" << c;
        }
    }
}

}  // namespace
