#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/kernels/g4/mxfp8_ffn_g4.cuh"
#include "hydra3/kernels/g4/v7_attnres_g4.cuh"
#include "hydra3/kernels/g4/v7_ln_g4.cuh"
#include "hydra3/kernels/mxfp8_ffn_sm120a.cuh"

namespace {

using namespace hydra3::kernels;
using Bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using sz = std::size_t;
using vf = std::vector<float>;
using vd = std::vector<double>;
using vbf = std::vector<Bf16>;
using vu8 = std::vector<u8>;
using hydra3::cuda_check;

constexpr double kLnEps = 1e-5;
constexpr sz kW = 512U, kR = 259U, kH = 8U, kRW = kR * kW, kRH = kR * kH;
constexpr float kSE4 = 0.0625f, kSE5 = 0.125f;

double qbf(double x) {
    return static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(x))));
}

void sync_ok(bool ok, const char* tag) {
    ASSERT_TRUE(ok) << tag;
    cuda_check(cudaDeviceSynchronize(), tag);
}

double dot512(const double* a, const double* b) {
    return std::inner_product(a, a + kW, b, 0.0);
}

template <typename T>
struct Buf {
    hydra3::GpuArena a;

    explicit Buf(std::size_t cnt) : a(cnt * sizeof(T)) {
        a.zero_async(nullptr);
    }

    explicit Buf(const std::vector<T>& s) : a(s.size() * sizeof(T)) {
        put(s);
    }

    void put(const std::vector<T>& s) {
        cuda_check(cudaMemcpy(a.raw(), s.data(), a.bytes(), cudaMemcpyHostToDevice), "h2d");
    }

    std::vector<T> get() const {
        std::vector<T> o(a.bytes() / sizeof(T));
        cuda_check(cudaMemcpy(o.data(), a.raw(), a.bytes(), cudaMemcpyDeviceToHost), "d2h");
        return o;
    }

    T* opt(bool on) const {
        return on ? a.at<T>(0U) : nullptr;
    }

    operator T*() const {
        return a.at<T>(0U);
    }
};

template <typename... Bs>
void zero_all(Bs&... bs) {
    (bs.a.zero_async(nullptr), ...);
}

vf make_rand(std::mt19937_64& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    vf o(n);
    for (float& v : o) {
        v = dist(rng);
    }
    return o;
}

struct BfPair {
    vbf h;
    vd q;
    Buf<Bf16> d;

    BfPair(std::mt19937_64& rng, std::size_t n, float lo, float hi) : h(n), q(n), d(n) {
        std::uniform_real_distribution<float> dist(lo, hi);
        for (std::size_t i = 0U; i < n; ++i) {
            h[i] = __float2bfloat16_rn(dist(rng));
            q[i] = static_cast<double>(__bfloat162float(h[i]));
        }
        d.put(h);
    }
};

struct W512Ctx {
    std::mt19937_64 rng;
    BfPair q{rng, kW, -0.4f, 0.4f}, g{rng, kW, 0.5f, 1.5f}, b{rng, kW, -0.4f, 0.4f},
        dy{rng, kRW, -0.9f, 0.9f}, dr{rng, kRW, -0.6f, 0.6f}, wg{rng, kH * kW, -0.3f, 0.3f},
        bg_g1{rng, kH, -0.5f, 0.5f};
    vf gdz_f = make_rand(rng, kRH, -0.4f, 0.4f);
    Buf<float> gdz{gdz_f}, al{kR * 5U}, rm{kR * 5U}, mn{kR}, rs{kR}, dg{kW}, db{kW}, dq{kW}, bg{kW},
        g1{kRH}, is4{vf{1.0f / kSE4}}, is5{vf{1.0f / kSE5}};
    Buf<Bf16> o0{kRW}, o1{kRW}, o2{kRW};
    Buf<u8> fp8{kRW};
    Buf<u32> am{1U};
    std::vector<BfPair> src, init_ds;
    std::vector<Buf<Bf16>> d_ds;
    std::array<const double*, 5U> sp{};
    AttnResPtrs<Bf16> srcs{};
    AttnResGradBf16Ptrs dsts{};

    explicit W512Ctx(std::uint64_t seed, std::size_t n_src = 0U) : rng(seed) {
        for (std::size_t k = 0U; k < n_src; ++k) {
            src.emplace_back(rng, kRW, -1.0f, 1.0f);
            init_ds.emplace_back(rng, kRW, -0.5f, 0.5f);
            d_ds.emplace_back(kRW);
        }
    }
};

template <typename Fp8T>
vf dq_fp8(const vu8& src, float scale) {
    vf dst(src.size());
    for (std::size_t i = 0U; i < src.size(); ++i) {
        dst[i] = static_cast<float>(std::bit_cast<Fp8T>(src[i])) * scale;
    }
    return dst;
}

template <typename G, typename R>
double chk(const G& got, const R& ref, double rel, double at, double mc, bool pe = false) {
    EXPECT_EQ(got.size(), ref.size());
    double dot = 0.0, ng = 0.0, nr = 0.0, esq = 0.0, me = 0.0, mr = 0.0;
    for (sz i = 0U; i < got.size(); ++i) {
        double g = 0.0;
        if constexpr (std::is_same_v<typename G::value_type, Bf16>) {
            g = static_cast<double>(__bfloat162float(got[i]));
        } else {
            g = static_cast<double>(got[i]);
        }
        const double r = static_cast<double>(ref[i]);
        EXPECT_TRUE(std::isfinite(g) && std::isfinite(r)) << "i=" << i;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        esq += (g - r) * (g - r);
        me = std::max(me, std::fabs(g - r));
        mr = std::max(mr, std::fabs(r));
        EXPECT_LE(pe ? (std::fabs(g - r) - rel * std::fabs(r) - at) : 0.0, 0.0) << "i=" << i;
    }
    EXPECT_LE((!pe && rel >= 0.0) ? (me - rel * mr - at) : 0.0, 0.0);
    EXPECT_LE((pe && mc >= 0.998 && nr > 1e-12) ? std::sqrt(esq / nr) : 0.0, 0.05);
    const double den = std::sqrt(ng) * std::sqrt(nr);
    EXPECT_GE((den > 0.0) ? (dot / den) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0), mc);
    return mr;
}

void chk_bf(const Buf<Bf16>& d, const vd& r, bool on = true) {
    if (on) {
        chk(d.get(), r, 2e-2, 2e-2, 0.999);
    }
}

void chk_fp8(const Buf<u8>& f, const Buf<u32>& a, const vd& r, float s, bool e5, bool on = true) {
    if (on) {
        const vf g = e5 ? dq_fp8<__nv_fp8_e5m2>(f.get(), s) : dq_fp8<__nv_fp8_e4m3>(f.get(), s);
        const double mr = chk(g, r, e5 ? 0.28 : 0.16, e5 ? 0.06 : 0.03, e5 ? 0.99 : 0.995, true);
        EXPECT_NEAR(static_cast<double>(std::bit_cast<float>(a.get()[0U])), mr, 2e-2 * mr + 2e-2);
    }
}

void chk_bg(const Buf<float>& d, const vd& x, bool on) {
    if (on) {
        vd cs(kW, 0.0);
        for (sz i = 0U; i < x.size(); ++i) {
            cs[i & 511U] += x[i];
        }
        chk(d.get(), cs, 1e-2, 2e-2, 0.999);
    }
}

void ln_fwd(const vd& x, vf& m, vf& rs, const W512Ctx* w = nullptr, vd* y = nullptr) {
    for (sz r = 0U; r < kR; ++r) {
        const sz ro = r * kW;
        const double md = std::accumulate(&x[ro], &x[ro] + kW, 0.0) / 512.0;
        const double rd =
            1.0 / std::sqrt(std::max(dot512(&x[ro], &x[ro]) / 512.0 - md * md, 0.0) + kLnEps);
        m[r] = static_cast<float>(md);
        rs[r] = static_cast<float>(rd);
        for (sz c = 0U; y != nullptr && c < kW; ++c) {
            (*y)[ro + c] = (x[ro + c] - md) * rd * w->g.q[c] + w->b.q[c];
        }
    }
}

struct ArFwdRef {
    vf alpha, rms, mean, rstd;
    vd score, res;
};

ArFwdRef ar_fwd_cpu(const double* const* s, sz kn, const vd& q, const W512Ctx* w = {}, vd* y = {}) {
    ArFwdRef o{vf(kR * 5U), vf(kR * 5U), vf(kR), vf(kR), vd(kR * 5U), vd(kRW)};
    for (sz r = 0U; r < kR; ++r) {
        const sz ro = r * kW, r5 = r * 5U;
        double mx = -1e30, se = 0.0;
        for (sz k = 0U; k < kn; ++k) {
            const double rk = 1.0 / std::sqrt(dot512(s[k] + ro, s[k] + ro) / 512.0 + kLnEps);
            o.rms[r5 + k] = static_cast<float>(rk);
            o.score[r5 + k] = dot512(q.data(), s[k] + ro) * rk;
            mx = std::max(mx, o.score[r5 + k]);
        }
        for (sz k = 0U; k < kn; ++k) {
            se += std::exp(o.score[r5 + k] - mx);
        }
        for (sz k = 0U; k < kn; ++k) {
            o.alpha[r5 + k] = static_cast<float>(std::exp(o.score[r5 + k] - mx) / se);
        }
        for (sz c = 0U; c < kW; ++c) {
            double acc = 0.0;
            for (sz k = 0U; k < kn; ++k) {
                acc += static_cast<double>(o.alpha[r5 + k]) * s[k][ro + c];
            }
            o.res[ro + c] = qbf(acc);
        }
    }
    ln_fwd(o.res, o.mean, o.rstd, w, y);
    return o;
}

struct LnBwdRef {
    vd dln, dg, db;
};

LnBwdRef ln_bwd_cpu(const vd& x, const W512Ctx& w, const vf& mn, const vf& rsv) {
    LnBwdRef o{vd(kRW), vd(kW, 0.0), vd(kW, 0.0)};
    for (sz r = 0U; r < kR; ++r) {
        const sz ro = r * kW;
        const double m = mn[r], rs = rsv[r];
        double s1 = 0.0, s2 = 0.0;
        for (sz c = 0U; c < kW; ++c) {
            const double xh = (x[ro + c] - m) * rs, dv = w.dy.q[ro + c];
            o.dg[c] += dv * xh;
            o.db[c] += dv;
            s1 += dv * w.g.q[c];
            s2 += dv * w.g.q[c] * xh;
        }
        for (sz c = 0U; c < kW; ++c) {
            o.dln[ro + c] =
                rs * (w.dy.q[ro + c] * w.g.q[c] - (s1 + (x[ro + c] - m) * rs * s2) / 512.0);
        }
    }
    return o;
}

TEST(G4KernelsTest, Mxfp8Ff2DxG4MatchesBaselineAndFp32) {
    if (!sm120a_ffn_fused_available()) {
        GTEST_SKIP() << "sm_120a FFN not available";
    }
    prepare_mxfp8_ffn_sm120a_kernels();
    std::mt19937_64 rng(0x6401ULL);
    constexpr sz kN = 1408U;
    constexpr float kSDy = 0.25f, kSW = 0.125f, kSOut = 0.5f;
    vu8 w_q(kW * kN), w_t(kN * kW);
    std::uniform_real_distribution<float> dw(-1.2f, 1.2f), ddy(-1.0f, 1.0f);
    for (sz i = 0U; i < kW * kN; ++i) {
        w_q[i] = w_t[(i % kN) * kW + (i / kN)] = __nv_fp8_e4m3(dw(rng) / kSW).__x;
    }
    const vf w_dq = dq_fp8<__nv_fp8_e4m3>(w_q, kSW);
    Buf<u8> d_w(w_q), d_wt(w_t);
    Buf<float> d_sdy(vf{kSDy}), d_sw(vf{kSW}), d_iout(vf{1.0f / kSOut});
    auto* f2 = launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a;
    auto* f2g = launch_mxfp8_ff2_dx_dgelu_bgrad_e5m2_sm120a_g4;
    for (const sz m : {sz{384U}, sz{195U}}) {
        vu8 dy_q(m * kW);
        for (u8& b : dy_q) {
            b = __nv_fp8_e5m2(ddy(rng) / kSDy).__x;
        }
        const vf dy_dq = dq_fp8<__nv_fp8_e5m2>(dy_q, kSDy);
        std::vector<std::int8_t> pre(m * kN);
        for (sz i = 0U; i < m * kN; ++i) {
            const int v = static_cast<int>(((i / kN) * 131U + (i % kN) * 17U) % 255U);
            pre[i] = static_cast<std::int8_t>(v - 127);
        }
        const vf init_db = (m == 195U) ? make_rand(rng, kN, -1.2f, 1.2f) : vf(kN, 0.0f);
        Buf<u8> d_dy(dy_q), d_ob(m * kN), d_og(m * kN);
        Buf<std::int8_t> d_pre(pre);
        Buf<float> d_dbb(init_db), d_dbg(init_db);
        Buf<u32> d_amb(1U), d_amg(1U);
        const int mi = static_cast<int>(m);
        f2(d_dy, d_sdy, d_w, d_sw, d_pre, d_ob, d_dbb, d_iout, d_amb, mi, 512, 1408, nullptr);
        f2g({d_dy, d_sdy, d_wt, d_sw, d_pre, d_og, d_dbg, d_iout, d_amg, mi, 512, 1408}, nullptr);
        cuda_check(cudaDeviceSynchronize(), "ff2_dx_g4");
        const vu8 g4_u8 = d_og.get();
        const vf g4_dq = dq_fp8<__nv_fp8_e5m2>(g4_u8, kSOut);
        chk(g4_dq, dq_fp8<__nv_fp8_e5m2>(d_ob.get(), kSOut), 0.30, 0.05, 0.998, true);
        chk(d_dbg.get(), d_dbb.get(), 1e-2, 1e-3, 0.9999);
        const float am_b = std::bit_cast<float>(d_amb.get()[0U]);
        EXPECT_NEAR(std::bit_cast<float>(d_amg.get()[0U]), am_b, 5e-3f * am_b + 1e-4f);
        vf g4_s;
        vd ref_s;
        for (const unsigned ri : {0U, 17U, 127U, 128U, static_cast<unsigned>(m - 1U)}) {
            for (sz c = 0U; c < kN; ++c) {
                double acc = 0.0;
                for (sz k = 0U; k < kW; ++k) {
                    acc += static_cast<double>(dy_dq[ri * kW + k]) * w_dq[k * kN + c];
                }
                const double xv = static_cast<double>(pre[ri * kN + c]) * 0.05;
                const double dgl = 0.5 * std::erfc(-xv * 0.7071067811865475) +
                    xv * 0.3989422804014327 * std::exp(-0.5 * xv * xv);
                ref_s.push_back(acc * dgl);
                g4_s.push_back(g4_dq[ri * kN + c]);
            }
        }
        chk(g4_s, ref_s, -1.0, 0.0, 0.995);
        zero_all(d_ob);
        f2g({d_dy, d_sdy, d_wt, d_sw, d_pre, d_ob, {}, d_iout, {}, mi, 512, 1408}, {});
        cuda_check(cudaDeviceSynchronize(), "ff2_dx_g4 null");
        EXPECT_EQ(d_ob.get(), g4_u8);
    }
}

TEST(G4KernelsTest, LnBwdAttnResBwdW512G4ParityAllSourcesAndModes) {
    W512Ctx w(0x6402ULL, 5U);
    for (sz kn = 1U; kn <= 5U; ++kn) {
        w.sp[kn - 1U] = w.src[kn - 1U].q.data();
        w.srcs.ptr[kn - 1U] = w.src[kn - 1U].d;
        w.dsts.ptr[kn - 1U] = w.d_ds[kn - 1U];
        const auto fwd = ar_fwd_cpu(w.sp.data(), kn, w.q.q);
        const auto lnb = ln_bwd_cpu(fwd.res, w, fwd.mean, fwd.rstd);
        w.al.put(fwd.alpha);
        w.rm.put(fwd.rms);
        w.mn.put(fwd.mean);
        w.rs.put(fwd.rstd);
        for (const bool wg_on : {false, true}) {
            vd ref_dq(kW, 0.0);
            std::vector<vd> ref_d(kn, vd(kRW, 0.0));
            for (sz r = 0U; r < kR; ++r) {
                const sz ro = r * kW, r5 = r * 5U;
                std::array<double, kW> dar{};
                for (sz c = 0U; c < kW; ++c) {
                    dar[c] = lnb.dln[ro + c] + (wg_on ? w.dr.q[ro + c] : 0.0);
                    for (sz h = 0U; wg_on && h < kH; ++h) {
                        dar[c] += w.gdz_f[r * kH + h] * w.wg.q[h * kW + c];
                    }
                }
                std::array<double, 5U> da{};
                double dot_a = 0.0;
                for (sz k = 0U; k < kn; ++k) {
                    da[k] = dot512(dar.data(), w.sp[k] + ro);
                    dot_a += static_cast<double>(fwd.alpha[r5 + k]) * da[k];
                }
                for (sz k = 0U; k < kn; ++k) {
                    const double ak = fwd.alpha[r5 + k], rk = fwd.rms[r5 + k];
                    const double ds = ak * (da[k] - dot_a) * rk,
                                 sr = fwd.score[r5 + k] * rk / 512.0;
                    for (sz c = 0U; c < kW; ++c) {
                        ref_dq[c] += ds * w.sp[k][ro + c];
                        ref_d[k][ro + c] = ak * dar[c] + ds * (w.q.q[c] - sr * w.sp[k][ro + c]);
                    }
                }
            }
            const Bf16 *drp = w.dr.d.opt(wg_on), *wgp = w.wg.d.opt(wg_on);
            const int kni = static_cast<int>(kn), hi = wg_on ? 8 : 0;
            for (int mask = 0; mask < 4; ++mask) {
                const bool ow = (mask & 1) != 0, em = (mask & 2) != 0;
                for (sz k = 0U; k < kn; ++k) {
                    w.d_ds[k].put(w.init_ds[k].h);
                }
                zero_all(w.dg, w.db, w.dq, w.bg, w.am);
                const float *gzp = w.gdz.opt(wg_on), *isp = w.is5.opt(em);
                float* bgp = w.bg.opt(em);
                u8* fp = w.fp8.opt(em);
                u32* amp = w.am.opt(em);
                const LnBwdAttnResBwdG4Params p{w.dy.d, drp,  w.g.d, w.mn,   w.rs,   w.dg,
                                                w.db,   gzp,  wgp,   hi,     w.srcs, kni,
                                                w.q.d,  w.al, w.rm,  w.dsts, w.dq,   259,
                                                ow,     fp,   bgp,   isp,    amp};
                sync_ok(launch_ln_bwd_attnres_bwd_w512_g4(p, nullptr), "ln_bwd_ar_g4");
                chk(w.dg.get(), lnb.dg, 1e-2, 2e-2, 0.999);
                chk(w.db.get(), lnb.db, 1e-2, 2e-2, 0.999);
                chk(w.dq.get(), ref_dq, 1e-2, 2e-2, (kn == 1U) ? 0.0 : 0.999);
                vd ed;
                for (sz k = 0U; k < kn; ++k) {
                    ed = ref_d[k];
                    for (sz i = 0U; !ow && i < kRW; ++i) {
                        ed[i] += w.init_ds[k].q[i];
                    }
                    chk_bf(w.d_ds[k], ed);
                }
                chk_bg(w.bg, ed, em);
                chk_fp8(w.fp8, w.am, ed, kSE5, true, em);
            }
        }
    }
}

TEST(G4KernelsTest, BlockAttnResDeltaFwdLnW512G4ParityAllSourcesAndModes) {
    W512Ctx w(0x6403ULL, 4U);
    BfPair pa(w.rng, kRW, -0.6f, 0.6f), xi(w.rng, kRW, -0.8f, 0.8f), xm(w.rng, kRW, -0.8f, 0.8f),
        f2(w.rng, kRW, -0.7f, 0.7f), fb(w.rng, kW, -0.3f, 0.3f);
    for (sz kn = 1U; kn <= 5U; ++kn) {
        const bool fd = (kn >= 2U);
        vd ref_dl(kRW), ref_y(kRW), ref_g1(kRH);
        for (sz i = 0U; i < kRW; ++i) {
            ref_dl[i] =
                qbf(fd ? (pa.q[i] + xm.q[i] - xi.q[i] + f2.q[i] + fb.q[i & 511U])
                       : (xi.q[i] + f2.q[i]));
        }
        if (fd) {
            w.sp[kn - 2U] = w.src[kn - 2U].q.data();
            w.srcs.ptr[kn - 2U] = w.src[kn - 2U].d;
        }
        w.sp[kn - 1U] = ref_dl.data();
        const auto fwd = ar_fwd_cpu(w.sp.data(), kn, w.q.q, &w, &ref_y);
        for (sz r = 0U; r < kR; ++r) {
            for (sz h = 0U; h < kH; ++h) {
                const double z = w.bg_g1.q[h] + dot512(&fwd.res[r * kW], &w.wg.q[h * kW]);
                ref_g1[r * kH + h] = 1.0 / (1.0 + std::exp(-z));
            }
        }
        for (int mask = 0; mask < 8; ++mask) {
            const bool fp8 = (mask & 1) != 0, g1 = (mask & 2) != 0, nr = (mask & 4) != 0,
                       skip_d = nr && fp8 && !g1;
            const int kni = static_cast<int>(kn), hi = g1 ? 8 : 0;
            Bf16 *ddst = w.o0.opt(!skip_d), *rp = w.o1.opt(!nr), *lp = w.o2.opt(!fp8);
            const Bf16 *pp = pa.d.opt(fd), *mp = xm.d.opt(fd), *bp = fb.d.opt(fd),
                       *wgp = w.wg.d.opt(g1), *bgp = w.bg_g1.d.opt(g1);
            u8* fp = w.fp8.opt(fp8);
            const float* isp = w.is4.opt(fp8);
            float* g1p = w.g1.opt(g1);
            u32* amp = w.am.opt(fp8);
            w.srcs.ptr[kn - 1U] = ddst;
            zero_all(w.am, w.al, w.rm);
            const AttnResDeltaFwdLnG4Params p{w.srcs, kni,   pp,   xi.d, mp,   f2.d,  bp,
                                              ddst,   w.q.d, rp,   w.al, w.rm, w.g.d, w.b.d,
                                              lp,     fp,    w.mn, w.rs, isp,  amp,   wgp,
                                              bgp,    g1p,   hi,   259};
            sync_ok(launch_block_attnres_delta_fwd_ln_w512_g4(p, nullptr), "ar_delta_fwd_g4");
            chk_bf(w.o0, ref_dl, !skip_d);
            chk_bf(w.o1, fwd.res, !nr);
            chk(w.al.get(), fwd.alpha, 1e-2, 5e-3, 0.9999);
            chk(w.rm.get(), fwd.rms, 1e-2, 5e-3, 0.9999);
            chk(w.mn.get(), fwd.mean, 1e-2, 5e-3, 0.999);
            chk(w.rs.get(), fwd.rstd, 1e-2, 5e-3, 0.9999);
            chk_fp8(w.fp8, w.am, ref_y, kSE4, false, fp8);
            chk_bf(w.o2, ref_y, !fp8);
            if (g1) {
                chk(w.g1.get(), ref_g1, 2e-2, 1e-2, 0.999);
            }
        }
    }
}

TEST(G4KernelsTest, LnBwdW512G4ParityDualAndStandardAndGate) {
    W512Ctx w(0x6404ULL);
    BfPair x(w.rng, kRW, -1.4f, 1.4f), dx0(w.rng, kRW, -0.6f, 0.6f);
    vf mn(kR), rs(kR);
    vd ref_u(kRW), ref_v1(kRW), ref_gate(kRW);
    ln_fwd(x.q, mn, rs);
    const auto lnb = ln_bwd_cpu(x.q, w, mn, rs);
    for (sz i = 0U; i < kRW; ++i) {
        ref_u[i] = w.dr.q[i] + lnb.dln[i];
        ref_v1[i] = dx0.q[i] + lnb.dln[i];
        ref_gate[i] = ref_v1[i];
        for (sz h = 0U; h < kH; ++h) {
            ref_gate[i] += w.gdz_f[(i / kW) * kH + h] * w.wg.q[h * kW + (i & 511U)];
        }
    }
    w.mn.put(mn);
    w.rs.put(rs);
    auto run = [&](int fl, const vd& ex, const vd& aux) {
        const bool du = (fl & 1) != 0, ad = (fl & 2) != 0, dro = (fl & 4) != 0, bg = (fl & 8) != 0,
                   fp8 = (fl & 16) != 0, gt = (fl & 32) != 0, need_dr = du && (dro || bg || fp8);
        w.o0.put(dx0.h);
        zero_all(w.dg, w.db, w.bg, w.am);
        const Bf16 *dri = w.dr.d.opt(need_dr), *wgp = w.wg.d.opt(gt);
        Bf16* drop = w.o1.opt(dro);
        float* bgp = w.bg.opt(bg);
        const float *isp = w.is5.opt(fp8), *gzp = w.gdz.opt(gt);
        u8* fp = w.fp8.opt(fp8);
        u32* amp = w.am.opt(fp8);
        const int hi = gt ? 8 : 0;
        const LnBwdW512G4Params p{w.dy.d, x.d, w.g.d, w.mn, w.rs, w.o0, dri, drop, w.dg, w.db,
                                  bgp,    fp,  isp,   amp,  gzp,  wgp,  259, hi,   ad,   du};
        sync_ok(launch_ln_bwd_bf16_w512_g4(p, nullptr), "ln_bwd_g4");
        chk_bf(w.o0, ex);
        chk(w.dg.get(), lnb.dg, 1e-2, 2e-2, 0.999);
        chk(w.db.get(), lnb.db, 1e-2, 2e-2, 0.999);
        chk_bf(w.o1, aux, dro);
        chk_bg(w.bg, aux, bg);
        chk_fp8(w.fp8, w.am, aux, kSE5, true, fp8);
    };
    for (int m = 0; m < 16; ++m) {
        const bool du = (m < 8), b0 = (m & 1) != 0;
        const vd& ex = (du || !b0) ? lnb.dln : ref_v1;
        run((du ? 1 : 0) | ((m & 1) << (du ? 2 : 1)) | ((m & 6) << 2), ex, du ? ref_u : ex);
    }
    run(2 | 32, ref_gate, ref_gate);
}

TEST(G4KernelsTest, AddLnFwdFp8W512G4ParityOutOfPlaceAndAliased) {
    W512Ctx w(0x6405ULL);
    BfPair res(w.rng, kRW, -1.3f, 1.3f), br(w.rng, kRW, -0.8f, 0.8f), bb(w.rng, kW, -0.3f, 0.3f);
    for (const bool wb : {false, true}) {
        vf ref_m(kR), ref_rs(kR);
        vd ref_r(kRW), ref_y(kRW);
        for (sz i = 0U; i < kRW; ++i) {
            ref_r[i] = qbf(res.q[i] + (wb ? qbf(br.q[i] + bb.q[i & 511U]) : br.q[i]));
        }
        ln_fwd(ref_r, ref_m, ref_rs, &w, &ref_y);
        auto run = [&](const Bf16* ri, Bf16* ro) {
            zero_all(w.am);
            AddLnFwdFp8W512G4Params
                p{ri, br.d, bb.d.opt(wb), ro, w.g.d, w.b.d, w.fp8, w.mn, w.rs, w.is4, w.am, 259};
            sync_ok(launch_add_ln_fwd_bf16_to_fp8_w512_g4(p, nullptr), "add_ln_fp8_g4");
        };
        run(res.d, w.o0);
        const vu8 b_fp8 = w.fp8.get();
        const vbf b_r = w.o0.get();
        const vf b_m = w.mn.get(), b_rs = w.rs.get();
        const u32 b_am = w.am.get()[0U];
        chk(b_r, ref_r, 2e-2, 2e-2, 0.999);
        chk_fp8(w.fp8, w.am, ref_y, kSE4, false);
        chk(b_m, ref_m, 1e-2, 5e-3, 0.999);
        chk(b_rs, ref_rs, 1e-2, 5e-3, 0.9999);
        for (const bool ip : {true, false}) {
            w.o1.put(res.h);
            run(ip ? w.o1.opt(true) : res.d.opt(true), w.o1.opt(ip));
            EXPECT_TRUE(w.fp8.get() == b_fp8 && w.mn.get() == b_m && w.rs.get() == b_rs);
            EXPECT_EQ(w.am.get()[0U], b_am);
            EXPECT_EQ(ip ? std::memcmp(w.o1.get().data(), b_r.data(), kRW * sizeof(Bf16)) : 0, 0);
        }
    }
}

TEST(G4KernelsTest, G1GateProjDwG4ParityHeads4And8) {
    std::mt19937_64 rng(0x6406ULL);
    constexpr sz kR6 = 387U;
    BfPair x(rng, kR6 * kW, -1.2f, 1.2f);
    for (const unsigned hu : {4U, 8U}) {
        const vf dz_f = make_rand(rng, kR6 * hu, -1.0f, 1.0f);
        Buf<float> d_dz(dz_f);
        for (const bool nz : {false, true}) {
            const vf init = nz ? make_rand(rng, hu * kW, -1.5f, 1.5f) : vf(hu * kW, 0.0f);
            vd ref(init.begin(), init.end());
            Buf<float> d_dw(init);
            for (sz r = 0U; r < kR6; ++r) {
                for (sz h = 0U; h < hu; ++h) {
                    for (sz c = 0U; c < kW; ++c) {
                        ref[h * kW + c] += static_cast<double>(dz_f[r * hu + h]) * x.q[r * kW + c];
                    }
                }
            }
            const G1GateProjDwG4Params p{d_dz, x.d, d_dw, 387, 512, static_cast<int>(hu)};
            sync_ok(launch_g1_gate_proj_dw_g4(p, nullptr), "g1_gate_dw_g4");
            chk(d_dw.get(), ref, 2e-3, 1e-3, 0.9999);
        }
    }
}

}  // namespace
