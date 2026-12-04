#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/config.hpp"
#include "hydra3/kernels/layernorm.cuh"

namespace {

using namespace hydra3::kernels;
using bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using i8 = std::int8_t;
using vf = std::vector<float>;
using vd = std::vector<double>;
using vbf = std::vector<bf16>;
using vu8 = std::vector<u8>;
using hydra3::cuda_check;
using hydra3::GpuArena;

constexpr double kLnEps = 1e-5;
constexpr cudaStream_t S = nullptr;

constexpr std::size_t sz(int v) {
    return static_cast<std::size_t>(v);
}

void sync() {
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

vbf to_bf16(const vf& s) {
    vbf o(s.size());
    for (std::size_t i = 0; i < s.size(); ++i)
        o[i] = __float2bfloat16(s[i]);
    return o;
}

vd qbf64(const vf& s) {
    vd o(s.size());
    for (std::size_t i = 0; i < s.size(); ++i)
        o[i] = static_cast<double>(__bfloat162float(__float2bfloat16(s[i])));
    return o;
}

vd f64(const vf& s) {
    return vd(s.begin(), s.end());
}

float fp8_to_f32(u8 b, bool e5m2) {
    const float s = ((b & 0x80U) != 0U) ? -1.0f : 1.0f;
    const int eb = e5m2 ? 5 : 4, mb = e5m2 ? 2 : 3, bias = e5m2 ? 15 : 7;
    const int e = static_cast<int>((b >> mb) & ((1 << eb) - 1)),
              m = static_cast<int>(b & ((1 << mb) - 1));
    if (e == ((1 << eb) - 1) && (e5m2 || m == 7))
        return (e5m2 && m == 0) ? (s * INFINITY) : NAN;
    const float f = static_cast<float>(m) / static_cast<float>(1 << mb);
    return (e == 0) ? s * std::ldexp(f, 1 - bias) : s * std::ldexp(1.0f + f, e - bias);
}

vf make_rand(std::mt19937_64& rng, std::size_t n, float lo = -1.5f, float hi = 1.5f);

template <typename T>
struct Buf {
    GpuArena arena;
    std::size_t n = 0;
    T* d = nullptr;

    explicit Buf(std::size_t count = 0) : arena(count * sizeof(T)), n(count), d(arena.at<T>(0U)) {}

    explicit Buf(const std::vector<T>& src) : Buf(src.size()) {
        set(src);
    }

    operator T*() const noexcept {
        return d;
    }

    void set(const std::vector<T>& src) {
        if (!src.empty()) {
            const auto bytes = src.size() * sizeof(T);
            cuda_check(cudaMemcpy(d, src.data(), bytes, cudaMemcpyHostToDevice), "h2d");
        }
    }

    void zero() {
        if (n > 0U)
            cuda_check(cudaMemset(d, 0, n * sizeof(T)), "zero");
    }

    std::vector<T> get() const {
        std::vector<T> o(n);
        if (n > 0U)
            cuda_check(cudaMemcpy(o.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
        return o;
    }

    vf bf() const {
        const auto s = get();
        vf o(s.size());
        for (std::size_t i = 0; i < s.size(); ++i)
            o[i] = __bfloat162float(s[i]);
        return o;
    }
};

template <typename... Ts>
void zero_all(Ts&... bs) {
    (bs.zero(), ...);
}

vf make_rand(std::mt19937_64& rng, std::size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    vf o(n);
    for (float& v : o)
        v = dist(rng);
    return o;
}

double exact_dgelu_f64(double z) {
    return 0.5 * (1.0 + std::erf(z * 0.7071067811865475244)) +
        z * 0.39894228040143267794 * std::exp(-0.5 * z * z);
}

struct FwdRef {
    vd y, m, rs;
};

struct BwdRef {
    vd dx, dg, db;
};

FwdRef cpu_ln_fwd(const vd& x, const vd& g, const vd& b, int R, int W) {
    FwdRef o{vd(sz(R * W)), vd(sz(R)), vd(sz(R))};
    const double iw = 1.0 / static_cast<double>(W);
    for (int r = 0; r < R; ++r) {
        const auto off = sz(r * W);
        double s = 0.0, vs = 0.0;
        for (int c = 0; c < W; ++c)
            s += x[off + sz(c)];
        const double mv = s * iw;
        for (int c = 0; c < W; ++c) {
            const double d = x[off + sz(c)] - mv;
            vs += d * d;
        }
        const double rsv = 1.0 / std::sqrt(vs * iw + kLnEps);
        o.m[sz(r)] = mv;
        o.rs[sz(r)] = rsv;
        for (int c = 0; c < W; ++c)
            o.y[off + sz(c)] = (x[off + sz(c)] - mv) * rsv * g[sz(c)] + b[sz(c)];
    }
    return o;
}

BwdRef cpu_ln_bwd(const vd& dy, const vd& x, const vd& g, const vd& m, const vd& rs, int R, int W) {
    BwdRef o{vd(sz(R * W), 0.0), vd(sz(W), 0.0), vd(sz(W), 0.0)};
    const double iw = 1.0 / static_cast<double>(W);
    for (int r = 0; r < R; ++r) {
        const auto off = sz(r * W);
        double s1 = 0.0, s2 = 0.0;
        for (int c = 0; c < W; ++c) {
            const double xh = (x[off + sz(c)] - m[sz(r)]) * rs[sz(r)], yv = dy[off + sz(c)];
            s1 += yv * g[sz(c)];
            s2 += yv * g[sz(c)] * xh;
            o.dg[sz(c)] += yv * xh;
            o.db[sz(c)] += yv;
        }
        s1 *= iw;
        s2 *= iw;
        for (int c = 0; c < W; ++c) {
            const double xh = (x[off + sz(c)] - m[sz(r)]) * rs[sz(r)];
            o.dx[off + sz(c)] = rs[sz(r)] * (dy[off + sz(c)] * g[sz(c)] - s1 - xh * s2);
        }
    }
    return o;
}

void chk(const char* name, const vf& got, const vd& ref, double atol, double rtol) {
    ASSERT_EQ(got.size(), ref.size()) << name;
    double wr = 0.0;
    std::size_t wi = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]), r = ref[i];
        ASSERT_TRUE(std::isfinite(g) && std::isfinite(r)) << name << " idx=" << i;
        const double ratio = std::fabs(g - r) / (atol + rtol * std::fabs(r));
        if (ratio > wr) {
            wr = ratio;
            wi = i;
        }
    }
    EXPECT_LE(wr, 1.0) << name << " idx=" << wi << " got=" << got[wi] << " ref=" << ref[wi];
}

void chk8(const char* nm, const vu8& q, bool e5, float sc, const vd& r, double a, double rt) {
    vf deq(q.size());
    for (std::size_t i = 0; i < q.size(); ++i)
        deq[i] = fp8_to_f32(q[i], e5) * sc;
    chk(nm, deq, r, a, rt);
}

TEST(LayerNormEw, LnFwdBf16AndFp8AndFp32) {
    std::mt19937_64 rng(101ULL);
    for (int w : {128, 256}) {
        const auto gh = make_rand(rng, sz(w), 0.5f, 1.5f), bh = make_rand(rng, sz(w), -0.5f, 0.5f);
        Buf<bf16> gb(to_bf16(gh)), bb(to_bf16(bh));
        Buf<float> gf(gh), bf(bh), isc(vf{20.0f});
        Buf<u32> amax(1U);
        for (int rows : {1, 7, 127, 129, 2048}) {
            const auto n = sz(rows * w);
            const auto xh = make_rand(rng, n, -2.0f, 2.0f);
            Buf<bf16> xb(to_bf16(xh)), yb(n);
            Buf<u8> y8(n);
            Buf<float> xf(xh), yf(n), m(sz(rows)), rs(sz(rows));
            const auto rbf = cpu_ln_fwd(qbf64(xh), qbf64(gh), qbf64(bh), rows, w);
            launch_ln_fwd_bf16(xb, gb, bb, yb, m, rs, rows, w, S);
            sync();
            chk("ln_bf y", yb.bf(), rbf.y, 3e-2, 2e-2);
            chk("ln_bf m", m.get(), rbf.m, 1e-4, 1e-4);
            chk("ln_bf rs", rs.get(), rbf.rs, 2e-4, 2e-4);
            if (w == 128) {
                amax.zero();
                launch_ln_fwd_bf16_to_fp8_e4m3(xb, gb, bb, y8, m, rs, isc, amax, rows, w, S);
                sync();
                double ra = 0.0;
                for (double v : rbf.y)
                    ra = std::max(ra, std::fabs(v));
                EXPECT_NEAR(std::bit_cast<float>(amax.get()[0]), ra, 1e-3 * (1.0 + ra));
                chk8("ln_fp8 y", y8.get(), false, 0.05f, rbf.y, 3e-2, 1.5e-1);
            }
            const auto rf32 = cpu_ln_fwd(f64(xh), f64(gh), f64(bh), rows, w);
            launch_ln_fwd_fp32(xf, gf, bf, yf, m, rs, rows, w, S);
            sync();
            chk("ln_f32 y", yf.get(), rf32.y, 2e-5, 2e-5);
            chk("ln_f32 m", m.get(), rf32.m, 1e-5, 1e-5);
            chk("ln_f32 rs", rs.get(), rf32.rs, 2e-5, 2e-5);
        }
    }
}

TEST(LayerNormEw, ZeroVarianceStability) {
    std::mt19937_64 rng(202ULL);
    const int rows = 6;
    const vf cs{0.0f, 3.5f, -12.25f, 1.0f, -0.125f, 7.75f};
    for (int w : {128, 256}) {
        const auto n = sz(rows * w);
        vf xh(n);
        for (int r = 0; r < rows; ++r)
            std::fill_n(xh.begin() + r * w, w, cs[sz(r)]);
        const auto gh = make_rand(rng, sz(w), 0.5f, 1.5f), bh = make_rand(rng, sz(w), -1.0f, 1.0f),
                   dyh = make_rand(rng, n, -1.0f, 1.0f);
        Buf<bf16> xb(to_bf16(xh)), gb(to_bf16(gh)), bb(to_bf16(bh)), yb(n), dyb(to_bf16(dyh)),
            dxb(n);
        Buf<float> xf(xh), gf(gh), bf(bh), yf(n), dyf(dyh), dxf(n), m(sz(rows)), rs(sz(rows)),
            dg(sz(w)), db(sz(w));

        launch_ln_fwd_bf16(xb, gb, bb, yb, m, rs, rows, w, S);
        zero_all(dg, db);
        launch_ln_bwd_bf16(dyb, xb, gb, m, rs, dxb, dg, db, rows, w, false, S);
        sync();
        const auto yg = yb.bf(), mg = m.get(), rsg = rs.get();
        for (int r = 0; r < rows; ++r) {
            EXPECT_NEAR(mg[sz(r)], cs[sz(r)], 1e-4);
            EXPECT_NEAR(rsg[sz(r)], 1.0 / std::sqrt(kLnEps), 1e-2);
            for (int c = 0; c < w; ++c) {
                const float bv = __bfloat162float(__float2bfloat16(bh[sz(c)]));
                ASSERT_TRUE(std::isfinite(yg[sz(r * w + c)]));
                EXPECT_NEAR(yg[sz(r * w + c)], bv, 1e-2f);
            }
        }
        const auto rb = cpu_ln_bwd(qbf64(dyh), qbf64(xh), qbf64(gh), f64(mg), f64(rsg), rows, w);
        chk("zv bf dx", dxb.bf(), rb.dx, 2.0, 2e-2);
        chk("zv bf dg", dg.get(), rb.dg, 1e-4, 1e-4);
        chk("zv bf db", db.get(), rb.db, 1e-4, 1e-4);

        launch_ln_fwd_fp32(xf, gf, bf, yf, m, rs, rows, w, S);
        zero_all(dg, db);
        launch_ln_bwd_fp32(dyf, xf, gf, m, rs, dxf, dg, db, rows, w, false, S);
        sync();
        const auto rf =
            cpu_ln_bwd(f64(dyh), f64(xh), f64(gh), f64(m.get()), f64(rs.get()), rows, w);
        chk("zv f32 dx", dxf.get(), rf.dx, 1e-2, 1e-4);
        chk("zv f32 dg", dg.get(), rf.dg, 1e-5, 1e-5);
        chk("zv f32 db", db.get(), rf.db, 1e-5, 1e-5);
    }
}

void test_add_ln(std::mt19937_64& rng, int w) {
    const int rows = 67;
    const auto n = sz(rows * w);
    const auto rh = make_rand(rng, n), brh = make_rand(rng, n),
               bbh = make_rand(rng, sz(w), -0.4f, 0.4f);
    const auto gh = make_rand(rng, sz(w), 0.5f, 1.5f), bh = make_rand(rng, sz(w), -0.5f, 0.5f);
    const auto rb_bf = to_bf16(rh), br_bf = to_bf16(brh), bb_bf = to_bf16(bbh);
    Buf<bf16> res(rb_bf), br(br_bf), bb(bb_bf), rout(n), gb(to_bf16(gh)), b_b(to_bf16(bh)), yo(n);
    Buf<u8> y8(n);
    Buf<float> m(sz(rows)), rs(sz(rows)), isc(vf{20.0f});
    Buf<u32> amax(1U);

    for (bool use_b : {false, true}) {
        for (bool inpl : {false, true}) {
            res.set(rb_bf);
            bf16* ro_p = inpl ? res.d : rout.d;
            const bf16* bp = use_b ? bb.d : nullptr;
            launch_add_ln_fwd_bf16(res, br, ro_p, gb, b_b, yo, m, rs, rows, w, S, bp);
            sync();
            vd sum64(n);
            for (std::size_t i = 0; i < n; ++i) {
                const float bv = use_b
                    ? __bfloat162float(__float2bfloat16(
                          __bfloat162float(br_bf[i]) + __bfloat162float(bb_bf[i % sz(w)])
                      ))
                    : __bfloat162float(br_bf[i]);
                sum64[i] = static_cast<double>(
                    __bfloat162float(__float2bfloat16(__bfloat162float(rb_bf[i]) + bv))
                );
            }
            const auto yr = cpu_ln_fwd(sum64, qbf64(gh), qbf64(bh), rows, w);
            chk("add_ln ro", inpl ? res.bf() : rout.bf(), sum64, 2e-2, 2e-2);
            chk("add_ln yo", yo.bf(), yr.y, 3e-2, 2e-2);
            if (w == 128 && !inpl) {
                amax.zero();
                launch_add_ln_fwd_bf16_to_fp8_e4m3(
                    res,
                    br,
                    rout,
                    gb,
                    b_b,
                    y8,
                    m,
                    rs,
                    isc,
                    amax,
                    rows,
                    w,
                    S,
                    bp
                );
                sync();
                chk8("add_ln fp8", y8.get(), false, 0.05f, yr.y, 4e-2, 1.5e-1);
                EXPECT_GT(std::bit_cast<float>(amax.get()[0]), 0.0f);
            }
        }
    }

    const int batch = 5, seq = hydra3::kTokenCount;
    const auto nr = sz(batch * seq * w), nrt = sz(seq * w);
    const auto xph = make_rand(rng, nr), rth = make_rand(rng, nrt);
    const auto xp_bf = to_bf16(xph), rt_bf = to_bf16(rth);
    Buf<bf16> xpb(xp_bf), rtb(rt_bf), preb(nr), yrb(nr);
    Buf<float> xpf(xph), rtf(rth), gf(gh), bf(bh), pref(nr), yf(nr), rm(sz(batch * seq)),
        rrs(sz(batch * seq));
    launch_add_role_ln_fwd_bf16(xpb, rtb, gb, b_b, preb, yrb, rm, rrs, batch, seq, w, S);
    launch_add_role_ln_fwd_fp32(xpf, rtf, gf, bf, pref, yf, rm, rrs, batch, seq, w, S);
    sync();
    vd pbf(nr), pf32(nr);
    for (int r = 0; r < batch * seq; ++r) {
        for (int c = 0; c < w; ++c) {
            const auto i = sz(r * w + c), ri = sz((r % seq) * w + c);
            const float p = __bfloat162float(xp_bf[i]) + __bfloat162float(rt_bf[ri]);
            pbf[i] = static_cast<double>(__bfloat162float(__float2bfloat16(p)));
            pf32[i] = static_cast<double>(xph[i]) + static_cast<double>(rth[ri]);
        }
    }
    const auto rbf = cpu_ln_fwd(pbf, qbf64(gh), qbf64(bh), batch * seq, w);
    chk("role pre_bf", preb.bf(), pbf, 2e-2, 2e-2);
    chk("role y_bf", yrb.bf(), rbf.y, 3e-2, 2e-2);
    const auto rf32 = cpu_ln_fwd(pf32, f64(gh), f64(bh), batch * seq, w);
    chk("role pre_f32", pref.get(), pf32, 1e-5, 1e-5);
    chk("role y_f32", yf.get(), rf32.y, 2e-5, 2e-5);
}

TEST(LayerNormEw, AddLnAndAddRoleLnFwd) {
    std::mt19937_64 rng(303ULL);
    for (int w : {128, 256})
        test_add_ln(rng, w);
}

void test_cat2(std::mt19937_64& rng, int hw) {
    const int R = 70, fw = 2 * hw;
    const auto nh = sz(R * hw), nf = sz(R * fw);
    const auto lh = make_rand(rng, nh), rh = make_rand(rng, nh), dyh = make_rand(rng, nf);
    const auto gh = make_rand(rng, sz(fw), 0.5f, 1.5f), bh = make_rand(rng, sz(fw), -0.5f, 0.5f);
    Buf<bf16> lb(to_bf16(lh)), rb(to_bf16(rh)), gb(to_bf16(gh)), bb(to_bf16(bh)), yb(nf),
        dyb(to_bf16(dyh)), dlb(nh), drb(nh);
    Buf<u8> y8(nf), dl8(nh), dr8(nh);
    Buf<float> lf(lh), rf(rh), gf(gh), bf(bh), yf(nf), dyf(dyh), dlf(nh), drf(nh);
    Buf<float> m(sz(R)), s(sz(R)), dg(sz(fw)), db(sz(fw)), k(sz(hw)), isc(vf{20.0f, 20.0f});
    Buf<u32> am(2U);

    auto split_dx = [&](const vd& dxr, vd& dlr, vd& drr, vd& rbgr) {
        dlr.resize(nh);
        drr.resize(nh);
        rbgr.assign(sz(hw), 0.0);
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < hw; ++c) {
                dlr[sz(r * hw + c)] = dxr[sz(r * fw + c)];
                drr[sz(r * hw + c)] = dxr[sz(r * fw + hw + c)];
                rbgr[sz(c)] += drr[sz(r * hw + c)];
            }
        }
    };
    auto cat64 = [&](const vd& lv, const vd& rv) {
        vd o(nf);
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < hw; ++c) {
                o[sz(r * fw + c)] = lv[sz(r * hw + c)];
                o[sz(r * fw + hw + c)] = rv[sz(r * hw + c)];
            }
        return o;
    };

    const auto cbf = cat64(qbf64(lh), qbf64(rh));
    const auto fbf = cpu_ln_fwd(cbf, qbf64(gh), qbf64(bh), R, fw);
    launch_cat2_ln_fwd_bf16(lb, rb, gb, bb, yb, m, s, R, hw, S);
    zero_all(dg, db, k);
    float* kp = (hw == 128) ? k.d : nullptr;
    launch_cat2_ln_bwd_bf16(dyb, lb, rb, gb, m, s, dlb, drb, dg, db, R, hw, S, kp);
    sync();
    const auto bbf = cpu_ln_bwd(qbf64(dyh), cbf, qbf64(gh), fbf.m, fbf.rs, R, fw);
    vd dlr, drr, rbgr;
    split_dx(bbf.dx, dlr, drr, rbgr);
    chk("cat2 fwd bf", yb.bf(), fbf.y, 3e-2, 2e-2);
    chk("cat2 dl bf", dlb.bf(), dlr, 3e-2, 3e-2);
    chk("cat2 dr bf", drb.bf(), drr, 3e-2, 3e-2);
    if (hw == 128) {
        chk("cat2 rbg", k.get(), rbgr, 5e-2, 2e-2);
        am.zero();
        launch_cat2_ln_fwd_bf16_to_fp8_e4m3(lb, rb, gb, bb, y8, m, s, isc, am, R, hw, S);
        zero_all(dg, db, k, am);
        bf16* n = nullptr;
        u8 *u = dl8, *v = dr8;
        float* i0 = isc;
        u32* a0 = am;
        launch_cat2_ln_bwd_bf16(
            dyb,
            lb,
            rb,
            gb,
            m,
            s,
            n,
            n,
            dg,
            db,
            R,
            hw,
            S,
            k,
            u,
            i0,
            a0,
            v,
            i0 + 1,
            a0 + 1
        );
        sync();
        chk8("cat2 fwd fp8", y8.get(), false, 0.05f, fbf.y, 4e-2, 1.5e-1);
        chk8("cat2 dl e5m2", dl8.get(), true, 0.05f, dlr, 8e-2, 2.5e-1);
        chk8("cat2 dr e5m2", dr8.get(), true, 0.05f, drr, 8e-2, 2.5e-1);
    }
    const auto cf32 = cat64(f64(lh), f64(rh));
    const auto ff32 = cpu_ln_fwd(cf32, f64(gh), f64(bh), R, fw);
    launch_cat2_ln_fwd_fp32(lf, rf, gf, bf, yf, m, s, R, hw, S);
    zero_all(dg, db);
    launch_cat2_ln_bwd_fp32(dyf, lf, rf, gf, m, s, dlf, drf, dg, db, R, hw, S);
    sync();
    const auto bf32 = cpu_ln_bwd(f64(dyh), cf32, f64(gh), ff32.m, ff32.rs, R, fw);
    split_dx(bf32.dx, dlr, drr, rbgr);
    chk("cat2 fwd f32", yf.get(), ff32.y, 2e-5, 2e-5);
    chk("cat2 dl f32", dlf.get(), dlr, 2e-5, 2e-5);
    chk("cat2 dr f32", drf.get(), drr, 2e-5, 2e-5);
}

void test_gather_pair(std::mt19937_64& rng, int w) {
    const int B = 9, Q = hydra3::kTokenCount, i0 = hydra3::kSelfSeatToken, i1 = hydra3::kMatchToken;
    const auto n_enc = sz(B * Q * w), n_p = sz(B * 2 * w);
    const auto eh = make_rand(rng, n_enc), dyh = make_rand(rng, n_p),
               pdh = make_rand(rng, n_enc, -0.3f, 0.3f);
    const auto gh = make_rand(rng, sz(2 * w), 0.5f, 1.5f),
               bh = make_rand(rng, sz(2 * w), -0.5f, 0.5f);
    Buf<bf16> eb(to_bf16(eh)), pb(n_p), gb(to_bf16(gh)), bb(to_bf16(bh)), dyb(to_bf16(dyh)),
        deb(n_enc);
    Buf<float> ef(eh), pf(n_p), gf(gh), bf(bh), dyf(dyh), def(pdh), m(sz(B)), s(sz(B)),
        dg(sz(2 * w)), db(sz(2 * w));

    auto pair_ref = [&](const vd& src) {
        vd o(n_p);
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < w; ++c) {
                o[sz(b * 2 * w + c)] = src[sz((b * Q + i0) * w + c)];
                o[sz(b * 2 * w + w + c)] = src[sz((b * Q + i1) * w + c)];
            }
        return o;
    };
    auto denc_ref = [&](vd base, const vd& dxr, bool add_f) {
        for (int b = 0; b < B; ++b)
            for (int c = 0; c < w; ++c) {
                const auto e0 = sz((b * Q + i0) * w + c), e1 = sz((b * Q + i1) * w + c);
                const double g0 = dxr[sz(b * 2 * w + c)], g1 = dxr[sz(b * 2 * w + w + c)];
                base[e0] = add_f ? (base[e0] + g0) : g0;
                base[e1] = add_f ? (base[e1] + g1) : g1;
            }
        return base;
    };
    launch_gather_pair_bf16(eb, pb, B, Q, i0, i1, w, S);
    launch_gather_pair_fp32(ef, pf, B, Q, i0, i1, w, S);
    sync();
    const auto pbr = pair_ref(qbf64(eh)), pfr = pair_ref(f64(eh));
    chk("gp bf16", pb.bf(), pbr, 1e-6, 1e-6);
    chk("gp fp32", pf.get(), pfr, 1e-6, 1e-6);

    launch_gather_pair_ln_fwd_bf16(eb, gb, bb, pb, m, s, B, Q, i0, i1, w, S);
    sync();
    const auto fbf = cpu_ln_fwd(pbr, qbf64(gh), qbf64(bh), B, 2 * w);
    chk("gpln fwd bf", pb.bf(), fbf.y, 3e-2, 2e-2);
    const auto bbf = cpu_ln_bwd(qbf64(dyh), pbr, qbf64(gh), fbf.m, fbf.rs, B, 2 * w);
    for (bool af : {false, true}) {
        deb.set(to_bf16(pdh));
        zero_all(dg, db);
        launch_gather_pair_ln_bwd_bf16(dyb, eb, gb, m, s, deb, dg, db, B, Q, i0, i1, w, af, S);
        sync();
        chk("gpln bwd bf", deb.bf(), denc_ref(qbf64(pdh), bbf.dx, af), 3e-2, 3e-2);
    }
    launch_gather_pair_ln_fwd_fp32(ef, gf, bf, pf, m, s, B, Q, i0, i1, w, S);
    const auto ff32 = cpu_ln_fwd(pfr, f64(gh), f64(bh), B, 2 * w);
    const auto bf32 = cpu_ln_bwd(f64(dyh), pfr, f64(gh), ff32.m, ff32.rs, B, 2 * w);
    zero_all(dg, db);
    launch_gather_pair_ln_bwd_fp32(dyf, ef, gf, m, s, def, dg, db, B, Q, i0, i1, w, true, S);
    sync();
    chk("gpln fwd f32", pf.get(), ff32.y, 2e-5, 2e-5);
    chk("gpln bwd f32", def.get(), denc_ref(f64(pdh), bf32.dx, true), 2e-5, 2e-5);
}

TEST(LayerNormEw, Cat2AndGatherPairLnFwdBwd) {
    std::mt19937_64 rng(404ULL);
    for (int hw : {64, 128})
        test_cat2(rng, hw);
    for (int w : {96, 128})
        test_gather_pair(rng, w);
}

TEST(LayerNormEw, LnBwdSingleAndTwoStageParity) {
    std::mt19937_64 rng(505ULL);
    const int w = 128;
    const auto gh = make_rand(rng, sz(w), 0.5f, 1.5f), bh = make_rand(rng, sz(w), -0.2f, 0.2f);
    Buf<bf16> g(to_bf16(gh)), b(to_bf16(bh));
    Buf<float> dg1(sz(w)), db1(sz(w)), dxb1(sz(w)), dg2(sz(w)), db2(sz(w)), dxb2(sz(w)),
        pbuf(3U * sz(kLnBwdMaxPartialBlocks) * 128U), isc(vf{50.0f});
    Buf<u32> am1(1U), am2(1U);

    for (int R : {1, 33, 512, 4096}) {
        const auto n = sz(R * w);
        const auto xh = make_rand(rng, n), dyh = make_rand(rng, n),
                   pdxh = make_rand(rng, n, -0.5f, 0.5f);
        Buf<bf16> x(to_bf16(xh)), dy(to_bf16(dyh)), y(n), dx1(n), dx2(n);
        Buf<u8> d8_1(n), d8_2(n);
        Buf<float> m(sz(R)), rs(sz(R));
        launch_ln_fwd_bf16(x, g, b, y, m, rs, R, w, S);
        auto run =
            [&](bf16* dx, float* dg, float* db, float* dxb, u8* f8, u32* am, float* pb, bool ax) {
                const float* ip = f8 ? isc.d : nullptr;
                launch_ln_bwd_bf16(dy, x, g, m, rs, dx, dg, db, R, w, ax, S, dxb, f8, ip, am, pb);
            };
        for (bool add_dx : {false, true}) {
            if (add_dx) {
                const auto pbf = to_bf16(pdxh);
                dx1.set(pbf);
                dx2.set(pbf);
            }
            zero_all(dg1, db1, dxb1, dg2, db2, dxb2, am1, am2);
            run(dx1, dg1, db1, dxb1, d8_1, am1, nullptr, add_dx);
            run(dx2, dg2, db2, dxb2, d8_2, am2, pbuf, add_dx);
            sync();
            EXPECT_EQ(dx1.bf(), dx2.bf());
            EXPECT_EQ(d8_1.get(), d8_2.get());
            EXPECT_EQ(am1.get(), am2.get());
            chk("dg 1v2", dg1.get(), f64(dg2.get()), 1e-4, 1e-4);
            chk("db 1v2", db1.get(), f64(db2.get()), 1e-4, 1e-4);
            chk("dxb 1v2", dxb1.get(), f64(dxb2.get()), 1e-4, 1e-4);
            if (!add_dx) {
                zero_all(dg2, db2, dxb2);
                run(dx2, dg2, db2, dxb2, nullptr, nullptr, pbuf, false);
                sync();
                const auto rf =
                    cpu_ln_bwd(qbf64(dyh), qbf64(xh), qbf64(gh), f64(m.get()), f64(rs.get()), R, w);
                chk("2st dx", dx2.bf(), rf.dx, 3e-2, 2e-2);
                chk("2st dg", dg2.get(), rf.dg, 1e-2, 2e-3);
                chk("2st db", db2.get(), rf.db, 1e-2, 2e-3);
            }
        }
    }
}

TEST(LayerNormEw, DgeluBgradAllVariants) {
    std::mt19937_64 rng(606ULL);
    const int rows = 131;
    for (int w : {130, 384}) {
        const auto n = sz(rows * w);
        const auto dyh = make_rand(rng, n, -1.5f, 1.5f), preh = make_rand(rng, n, -3.5f, 3.5f);
        Buf<bf16> dyb(to_bf16(dyh)), preb(to_bf16(preh)), dzb(n);
        Buf<u8> dz8(n);
        Buf<i8> prei8(n);
        Buf<float> dyf(dyh), pref(preh), dzf(n), db(sz(w)), isc(vf{50.0f});
        Buf<u32> amax(1U);

        auto dgelu_ref = [&](const vd& d, const vd& p, vd& dz, vd& b) {
            dz.resize(n);
            b.assign(sz(w), 0.0);
            for (int r = 0; r < rows; ++r) {
                for (int c = 0; c < w; ++c) {
                    const auto i = sz(r * w + c);
                    dz[i] = d[i] * exact_dgelu_f64(p[i]);
                    b[sz(c)] += dz[i];
                }
            }
        };
        vd dzr, dbr;
        db.zero();
        launch_dgelu_bgrad_fp32(dyf, pref, dzf, db, rows, w, S);
        sync();
        dgelu_ref(f64(dyh), f64(preh), dzr, dbr);
        chk("dgelu f32 dz", dzf.get(), dzr, 1e-5, 1e-5);
        chk("dgelu f32 db", db.get(), dbr, 5e-5, 1e-5);

        db.zero();
        launch_dgelu_bgrad_bf16(dyb, preb, dzb, db, rows, w, S);
        sync();
        const auto dy64 = qbf64(dyh), pre64 = qbf64(preh);
        dgelu_ref(dy64, pre64, dzr, dbr);
        chk("dgelu bf dz", dzb.bf(), dzr, 2e-2, 2e-2);
        chk("dgelu bf db", db.get(), dbr, 5e-2, 5e-3);

        vd b_bf(sz(w), 0.0), b_f32(sz(w), 0.0);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < w; ++c) {
                b_bf[sz(c)] += dy64[sz(r * w + c)];
                b_f32[sz(c)] += static_cast<double>(dyh[sz(r * w + c)]);
            }
        db.zero();
        launch_bias_grad_bf16(dyb, db, rows, w, S);
        sync();
        chk("bgrad bf", db.get(), b_bf, 1e-4, 1e-5);
        db.zero();
        launch_bias_grad_fp32(dyf, db, rows, w, S);
        sync();
        chk("bgrad f32", db.get(), b_f32, 1e-4, 1e-5);

        if (w == 384) {
            zero_all(db, amax);
            launch_dgelu_bgrad_bf16_to_fp8_e5m2(dyb, preb, dz8, db, isc, amax, rows, w, S);
            sync();
            chk8("dgelu fp8 dz", dz8.get(), true, 0.02f, dzr, 8e-2, 2.5e-1);
            chk("dgelu fp8 db", db.get(), dbr, 5e-2, 5e-3);
            EXPECT_GT(std::bit_cast<float>(amax.get()[0]), 0.0f);

            std::vector<i8> pi8(n);
            vd p8_64(n);
            for (std::size_t i = 0; i < n; ++i) {
                const int qi = static_cast<int>(i % 256U) - 128;
                pi8[i] = static_cast<i8>(qi);
                p8_64[i] = static_cast<double>(qi) * 0.05;
            }
            prei8.set(pi8);
            zero_all(db, amax);
            launch_dgelu_bgrad_i8_to_fp8_e5m2(dyb, prei8, dz8, db, isc, amax, rows, w, S);
            sync();
            dgelu_ref(dy64, p8_64, dzr, dbr);
            chk8("dgelu i8 fp8", dz8.get(), true, 0.02f, dzr, 5e-2, 2.5e-1);
            chk("dgelu i8 db", db.get(), dbr, 2e-3, 1e-4);
        }
    }
}

TEST(LayerNormEw, Dot1BiasAndRoleTableBwdAndCasts) {
    std::mt19937_64 rng(707ULL);
    const int rows = 73;
    for (int w : {96, 128}) {
        const auto n = sz(rows * w);
        const auto xh = make_rand(rng, n), wh = make_rand(rng, sz(w)), bh = make_rand(rng, 1U),
                   dyh = make_rand(rng, sz(rows));
        Buf<bf16> xb(to_bf16(xh)), wb(to_bf16(wh)), bb(to_bf16(bh)), dxb(n);
        Buf<float> xf(xh), wf(wh), bf(bh), dxf(n), dy(dyh), out(sz(rows)), dw(sz(w)), db(1U);

        auto dot_ref =
            [&](const vd& xv, const vd& wv, double bv, vd& outr, vd& dxr, vd& dwr, double& dbr) {
                outr.assign(sz(rows), bv);
                dxr.resize(n);
                dwr.assign(sz(w), 0.0);
                dbr = 0.0;
                for (int r = 0; r < rows; ++r) {
                    const double gy = static_cast<double>(dyh[sz(r)]);
                    dbr += gy;
                    for (int c = 0; c < w; ++c) {
                        outr[sz(r)] += xv[sz(r * w + c)] * wv[sz(c)];
                        dxr[sz(r * w + c)] = gy * wv[sz(c)];
                        dwr[sz(c)] += gy * xv[sz(r * w + c)];
                    }
                }
            };
        vd outr, dxr, dwr;
        double dbr = 0.0;
        launch_dot1_bias_bf16(xb, wb, bb, out, rows, w, S);
        zero_all(dw, db);
        launch_dot1_bias_bwd_bf16(dy, xb, wb, dxb, dw, db, rows, w, S);
        sync();
        const double q0 = static_cast<double>(__bfloat162float(__float2bfloat16(bh[0])));
        dot_ref(qbf64(xh), qbf64(wh), q0, outr, dxr, dwr, dbr);
        chk("dot1 bf fwd", out.get(), outr, 2e-4, 1e-4);
        chk("dot1 bf dx", dxb.bf(), dxr, 2e-2, 1e-2);
        chk("dot1 bf dw", dw.get(), dwr, 2e-4, 1e-4);
        EXPECT_NEAR(db.get()[0], dbr, 1e-4);

        launch_dot1_bias_fp32(xf, wf, bf, out, rows, w, S);
        zero_all(dw, db);
        launch_dot1_bias_bwd_fp32(dy, xf, wf, dxf, dw, db, rows, w, S);
        sync();
        dot_ref(f64(xh), f64(wh), static_cast<double>(bh[0]), outr, dxr, dwr, dbr);
        chk("dot1 f32 fwd", out.get(), outr, 1e-4, 1e-5);
        chk("dot1 f32 dx", dxf.get(), dxr, 1e-5, 1e-5);
        chk("dot1 f32 dw", dw.get(), dwr, 1e-4, 1e-5);
        EXPECT_NEAR(db.get()[0], dbr, 1e-4);
    }

    const int batch = 300, w = 128, seq = hydra3::kTokenCount;
    const auto dxph = make_rand(rng, sz(batch * seq * w));
    Buf<bf16> dxb(to_bf16(dxph));
    Buf<float> dxf(dxph), ds(sz(3 * w)), dr(sz(9 * w)), dh(sz(7 * w)), dse(sz(4 * w)), dm(sz(w));
    auto check_role = [&](const vd& s64, const char* tag) {
        vd sr(ds.n, 0.0), rr(dr.n, 0.0), hr(dh.n, 0.0), ser(dse.n, 0.0), mr(dm.n, 0.0);
        for (int b = 0; b < batch; ++b) {
            for (int t = 0; t < seq; ++t) {
                for (int c = 0; c < w; ++c) {
                    const double v = s64[sz((b * seq + t) * w + c)];
                    if (t < 27) {
                        sr[sz((t / 9) * w + c)] += v;
                        rr[sz((t % 9) * w + c)] += v;
                    } else if (t < 34)
                        hr[sz((t - 27) * w + c)] += v;
                    else if (t < 38)
                        ser[sz((t - 34) * w + c)] += v;
                    else
                        mr[sz(c)] += v;
                }
            }
        }
        chk(tag, ds.get(), sr, 5e-3, 1e-4);
        chk(tag, dr.get(), rr, 5e-3, 1e-4);
        chk(tag, dh.get(), hr, 5e-3, 1e-4);
        chk(tag, dse.get(), ser, 5e-3, 1e-4);
        chk(tag, dm.get(), mr, 5e-3, 1e-4);
    };
    zero_all(ds, dr, dh, dse, dm);
    launch_role_table_bwd_bf16(dxb, ds, dr, dh, dse, dm, batch, w, S);
    sync();
    check_role(qbf64(dxph), "role bwd bf16");
    zero_all(ds, dr, dh, dse, dm);
    launch_role_table_bwd_fp32(dxf, ds, dr, dh, dse, dm, batch, w, S);
    sync();
    check_role(f64(dxph), "role bwd fp32");

    const std::size_t cn = 1027U;
    const auto cs = make_rand(rng, cn), ci = make_rand(rng, cn);
    Buf<float> cf(cs), co(cn);
    Buf<bf16> cb(cn);
    launch_fp32_to_bf16(cf, cb, cn, S);
    launch_bf16_to_fp32(cb, co, cn, S);
    sync();
    const auto c64 = qbf64(cs);
    chk("casts", co.get(), c64, 1e-6, 1e-6);
    co.set(ci);
    launch_bf16_add_to_fp32(cb, co, cn, S);
    sync();
    vd add_r(cn);
    for (std::size_t i = 0; i < cn; ++i)
        add_r[i] = static_cast<double>(ci[i]) + c64[i];
    chk("bf16_add", co.get(), add_r, 1e-5, 1e-5);
}

TEST(LayerNormEw, FusedEmbedLnBf16AndFp8) {
    std::mt19937_64 rng(808ULL);
    constexpr int seq = hydra3::kTokenCount, k = hydra3::kTokenWidth, w = 128, rows = 5 * seq;
    auto mkb = [&](int n, float lo = -0.5f, float hi = 0.5f) {
        return Buf<bf16>(to_bf16(make_rand(rng, sz(n), lo, hi)));
    };
    Buf<bf16> tokb = mkb(rows * k), fwb = mkb(w * k), fbb = mkb(w), rtb = mkb(seq * w),
              niwb = mkb(w, 0.5f, 1.5f), nibb = mkb(w), nawb = mkb(w, 0.5f, 1.5f), nabb = mkb(w),
              xpre(sz(rows * w)), xin0(sz(rows * w)), ybf(sz(rows * w));
    Buf<u8> y8(sz(rows * w));
    Buf<float> m1(sz(rows)), rs1(sz(rows)), m2(sz(rows)), rs2(sz(rows)), isc(vf{20.0f});
    Buf<u32> amax(1U);
    const auto tok = f64(tokb.bf()), fw = f64(fwb.bf()), fb = f64(fbb.bf()), rt = f64(rtb.bf());
    auto q1 = [](double v) {
        return static_cast<double>(__bfloat162float(__float2bfloat16(static_cast<float>(v))));
    };
    vd xpre_ref(sz(rows * w));
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < w; ++c) {
            double s = fb[sz(c)];
            for (int j = 0; j < k; ++j)
                s += tok[sz(r * k + j)] * fw[sz(c * k + j)];
            xpre_ref[sz(r * w + c)] = q1(q1(s) + rt[sz((r % seq) * w + c)]);
        }
    auto r1 = cpu_ln_fwd(xpre_ref, f64(niwb.bf()), f64(nibb.bf()), rows, w);
    for (double& v : r1.y)
        v = q1(v);
    const auto r2 = cpu_ln_fwd(r1.y, f64(nawb.bf()), f64(nabb.bf()), rows, w);
    double ra = 0.0;
    for (double v : r2.y)
        ra = std::max(ra, std::fabs(v));
    auto run = [&](const char* tag, bool fp8, bool stats) {
        bf16* xp = stats ? xpre.d : nullptr;
        float *p1 = stats ? m1.d : nullptr, *r1p = stats ? rs1.d : nullptr,
              *p2 = stats ? m2.d : nullptr, *r2p = stats ? rs2.d : nullptr;
        zero_all(xpre, xin0, m1, rs1, ybf, y8, m2, rs2, amax);
        if (fp8)
            launch_embed_ln_bf16_to_fp8_e4m3(
                tokb,
                fwb,
                fbb,
                rtb,
                niwb,
                nibb,
                nawb,
                nabb,
                xp,
                xin0,
                p1,
                r1p,
                y8,
                p2,
                r2p,
                isc,
                amax,
                rows,
                S
            );
        else
            launch_embed_ln_bf16(
                tokb,
                fwb,
                fbb,
                rtb,
                niwb,
                nibb,
                nawb,
                nabb,
                xp,
                xin0,
                p1,
                r1p,
                ybf,
                p2,
                r2p,
                rows,
                S
            );
        sync();
        chk(tag, xin0.bf(), r1.y, 3e-2, 2e-2);
        if (fp8) {
            chk8(tag, y8.get(), false, 0.05f, r2.y, 4e-2, 1.5e-1);
            EXPECT_NEAR(std::bit_cast<float>(amax.get()[0]), ra, 1e-2 * (1.0 + ra));
        } else
            chk(tag, ybf.bf(), r2.y, 3e-2, 2e-2);
        if (!stats)
            return;
        chk(tag, xpre.bf(), xpre_ref, 3e-2, 2e-2);
        chk(tag, m1.get(), r1.m, 1e-3, 1e-3);
        chk(tag, rs1.get(), r1.rs, 2e-3, 2e-3);
        chk(tag, m2.get(), r2.m, 1e-3, 1e-3);
        chk(tag, rs2.get(), r2.rs, 2e-3, 2e-3);
    };
    for (bool keep : {true, false}) {
        run("emb bf", false, keep);
        run("emb fp8", true, keep);
    }
}

}  // namespace
