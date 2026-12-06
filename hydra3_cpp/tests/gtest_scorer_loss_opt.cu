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
#include "hydra3/kernels/fp8.cuh"
#include "hydra3/kernels/loss_opt.cuh"
#include "hydra3/kernels/scorer.cuh"
#include "hydra3/model.hpp"
#include "hydra3/trainer.hpp"

namespace {

using namespace hydra3::kernels;
using bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using i8 = std::int8_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using u16 = std::uint16_t;
using vf = std::vector<float>;
using vd = std::vector<double>;
using vbf = std::vector<bf16>;
using vu8 = std::vector<u8>;
using vu32 = std::vector<u32>;
using hydra3::cuda_check;
using hydra3::GpuArena;

constexpr int kTok = hydra3::kTokenCount;
constexpr int kTiles = hydra3::kTileFaces;
constexpr int kSeats = hydra3::kSeatTokens;
constexpr int kKinds = hydra3::kActionKindCount;
constexpr int kActW = hydra3::kActionWidth;
constexpr cudaStream_t S = nullptr;

constexpr std::size_t sz(int v) {
    return static_cast<std::size_t>(v);
}

constexpr std::size_t sz(u32 v) {
    return static_cast<std::size_t>(v);
}

float enc_ratio_min(float r) {
    return std::bit_cast<float>(hydra3::kRatioMinEncBias - std::bit_cast<u32>(r));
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

double exact_gelu_f64(double x) {
    return 0.5 * x * (1.0 + std::erf(x * 0.7071067811865475244));
}

void test_loss(bool bc, u64 seed) {
    std::mt19937_64 rng(seed);
    const vu8 lc_h{1U, 2U, 13U, 45U, 87U, 1U, 32U, 33U};
    const int B = static_cast<int>(lc_h.size());
    vu32 off_h(sz(B));
    u32 tot = 0U;
    int actor_rows = 0;
    for (int b = 0; b < B; ++b) {
        off_h[sz(b)] = tot;
        tot += lc_h[sz(b)];
        if (lc_h[sz(b)] > 1U)
            ++actor_rows;
    }
    const auto log_h = make_rand(rng, tot, -2.0f, 2.0f), val_h = make_rand(rng, sz(B), -1.5f, 1.5f);
    const vu8 ch_h =
        bc ? vu8{0U, 0U, 9U, 22U, 66U, 0U, 31U, 17U} : vu8{0U, 1U, 7U, 35U, 71U, 0U, 19U, 32U};
    const vf ov_h{0.1f, -0.5f, 0.8f, -0.2f, 0.4f, 0.0f, 0.3f, -0.7f},
        tgt_h{0.5f, 0.7f, 1.5f, -1.2f, -0.9f, -1.0f, 1.1f, -1.5f};
    vf olp_h(sz(B), 0.0f);
    const vf dlt{0.0f, -0.05f, -0.50f, 0.50f, -0.40f, 0.0f, 0.05f, -0.05f};
    for (int b = 0; b < B; ++b) {
        const auto bo = off_h[sz(b)];
        const int nlc = static_cast<int>(lc_h[sz(b)]);
        double mx = -1e30, se = 0.0;
        for (int i = 0; i < nlc; ++i)
            mx = std::max(mx, static_cast<double>(log_h[bo + static_cast<u32>(i)]));
        for (int i = 0; i < nlc; ++i)
            se += std::exp(static_cast<double>(log_h[bo + static_cast<u32>(i)]) - mx);
        const double lpc = static_cast<double>(log_h[bo + ch_h[sz(b)]]) - (mx + std::log(se));
        if (lc_h[sz(b)] > 1U)
            olp_h[sz(b)] = static_cast<float>(lpc + static_cast<double>(dlt[sz(b)]));
    }

    const std::size_t n_met = hydra3::slot_idx(hydra3::LossMetricSlot::Count);
    Buf<float> l(log_h), val(val_h), tgt(tgt_h), olp(olp_h), ov(ov_h), d(tot), w(sz(B)), m(n_met);
    Buf<u32> o(off_h), a(1U);
    Buf<u8> n(lc_h), c(ch_h);
    w.zero();
    float *v = bc ? nullptr : val.d, *t = bc ? nullptr : tgt.d, *p = bc ? nullptr : olp.d,
          *u = bc ? nullptr : ov.d;
    const int T = static_cast<int>(tot);
    launch_ppo_or_bc_loss_bwd(l, v, o, n, c, t, p, u, d, w, m, a, B, T, bc, 0.2f, 0.5f, 0.01f, S);
    sync();
    EXPECT_EQ(a.get()[0], static_cast<u32>(actor_rows));

    const double inv_r = (actor_rows > 0) ? (1.0 / static_cast<double>(actor_rows)) : 0.0;
    vd dlr(tot, 0.0), dvr(sz(B), 0.0), m6r(n_met, 0.0);
    double ref_rmax = 0.0, ref_rmin = 1e30;
    for (int b = 0; b < B; ++b) {
        if (!bc) {
            const double df = static_cast<double>(val_h[sz(b)]) - static_cast<double>(tgt_h[sz(b)]);
            const double pv = 0.5 * df * df;
            dvr[sz(b)] = 0.5 * df / static_cast<double>(B);
            m6r[0] += 0.5 * pv / static_cast<double>(B);
            m6r[3] += pv;
        }
        const int nlc = static_cast<int>(lc_h[sz(b)]);
        if (nlc <= 1)
            continue;
        const auto bo = off_h[sz(b)];
        const int ch = static_cast<int>(ch_h[sz(b)]);
        double mx = -1e30, se = 0.0, H = 0.0;
        for (int i = 0; i < nlc; ++i)
            mx = std::max(mx, static_cast<double>(log_h[bo + static_cast<u32>(i)]));
        for (int i = 0; i < nlc; ++i)
            se += std::exp(static_cast<double>(log_h[bo + static_cast<u32>(i)]) - mx);
        const double lse = mx + std::log(se);
        for (int i = 0; i < nlc; ++i) {
            const double z = static_cast<double>(log_h[bo + static_cast<u32>(i)]);
            H -= (std::exp(z - mx) / se) * (z - lse);
        }
        const double lpc = static_cast<double>(log_h[bo + static_cast<u32>(ch)]) - lse;
        double A = -inv_r, Bp = 0.0;
        if (bc) {
            m6r[0] += -lpc * inv_r;
            m6r[1] += -lpc;
        } else {
            const double adv = static_cast<double>(tgt_h[sz(b)]) - static_cast<double>(ov_h[sz(b)]);
            const double lr = lpc - static_cast<double>(olp_h[sz(b)]);
            const double rt = std::exp(std::min(lr, 20.0)), cl = std::clamp(rt, 0.8, 1.2);
            const double pp = -std::min(rt * adv, cl * adv);
            A = ((adv * (rt - cl) <= 0.0) && (lr < 20.0)) ? (-inv_r * adv * rt) : 0.0;
            Bp = 0.01 * inv_r;
            m6r[0] += (pp - 0.01 * H) * inv_r;
            m6r[1] += pp;
            m6r[4] += (rt - 1.0) - lr;
            m6r[5] += (std::fabs(rt - 1.0) > 0.2) ? 1.0 : 0.0;
            m6r[6] += (rt - 1.0 > 0.2) ? 1.0 : 0.0;
            m6r[7] += (rt - 1.0 < -0.2) ? 1.0 : 0.0;
            ref_rmax = std::max(ref_rmax, rt);
            ref_rmin = std::min(ref_rmin, rt);
        }
        m6r[2] += H;
        for (int i = 0; i < nlc; ++i) {
            const double z = static_cast<double>(log_h[bo + static_cast<u32>(i)]),
                         pr = std::exp(z - mx) / se;
            dlr[bo + static_cast<u32>(i)] =
                A * (((i == ch) ? 1.0 : 0.0) - pr) + Bp * pr * (z - lse + H);
        }
    }
    chk(bc ? "bc dl" : "ppo dl", d.get(), dlr, 1e-5, 1e-5);
    chk(bc ? "bc dv" : "ppo dv", w.get(), dvr, 1e-6, 1e-6);
    const auto mg = m.get();
    for (std::size_t i = 0U; i < 8U; ++i)
        EXPECT_NEAR(mg[i], m6r[i], 1e-5);
    const auto rmin_enc = std::bit_cast<u32>(mg[9]);
    EXPECT_NEAR(mg[8], bc ? 0.0 : ref_rmax, 1e-5);
    EXPECT_NEAR(
        (rmin_enc > 0U) ? std::bit_cast<float>(hydra3::kRatioMinEncBias - rmin_enc) : 0.0f,
        bc ? 0.0 : ref_rmin,
        1e-5
    );
}

TEST(ScorerLossOpt, RoleTableAndScorerPackUnpack) {
    std::mt19937_64 rng(1111ULL);
    const int w = 128, batch = 4, dcols = 6 * w + 14, ecols = w + 2;
    const auto w2 = sz(w * w);
    const auto su = make_rand(rng, sz(3 * w)), rk = make_rand(rng, sz(9 * w)),
               hn = make_rand(rng, sz(7 * w));
    const auto se = make_rand(rng, sz(4 * w)), mt = make_rand(rng, sz(w));
    const auto dw0 = make_rand(rng, sz(w * dcols), -0.5f, 0.5f),
               kw = make_rand(rng, sz(kKinds * w), -0.5f, 0.5f);
    const auto ns = make_rand(rng, sz(w), -0.5f, 0.5f), nt = make_rand(rng, sz(w), -0.5f, 0.5f),
               ew0 = make_rand(rng, sz(w * ecols), -0.5f, 0.5f);

    Buf<bf16> sub(to_bf16(su)), rkb(to_bf16(rk)), hnb(to_bf16(hn)), seb(to_bf16(se)),
        mtb(to_bf16(mt)), roleb(sz(kTok * w));
    Buf<float> suf(su), rkf(rk), hnf(hn), sef(se), mtf(mt), rolef(roleb.n);
    launch_build_role_table_bf16(sub, rkb, hnb, seb, mtb, roleb, w, S);
    launch_build_role_table_fp32(suf, rkf, hnf, sef, mtf, rolef, w, S);
    sync();

    auto chk_role = [&](const vf& g, bool bfq, double tol, const char* tag) {
        const auto sr = bfq ? qbf64(su) : f64(su), rr = bfq ? qbf64(rk) : f64(rk),
                   hr = bfq ? qbf64(hn) : f64(hn), ser = bfq ? qbf64(se) : f64(se),
                   mr = bfq ? qbf64(mt) : f64(mt);
        vd ref(roleb.n);
        for (int t = 0; t < kTok; ++t)
            for (int c = 0; c < w; ++c) {
                ref[sz(t * w + c)] = (t < 27)
                    ? (sr[sz((t / 9) * w + c)] + rr[sz((t % 9) * w + c)])
                    : ((t < 34) ? hr[sz((t - 27) * w + c)]
                                : ((t < 38) ? ser[sz((t - 34) * w + c)] : mr[sz(c)]));
            }
        chk(tag, g, ref, tol, tol);
    };
    chk_role(roleb.bf(), true, 2e-2, "role_bf16");
    chk_role(rolef.get(), false, 1e-5, "role_fp32");

    Buf<bf16> dw0b(to_bf16(dw0)), kwb(to_bf16(kw)), nsb(to_bf16(ns)), ntb(to_bf16(nt)),
        ew0b(to_bf16(ew0));
    Buf<bf16> wtb(3U * w2), wsb(w2), wgb(2U * w2), wkb(w2), wscb(14U * sz(w)), ktb(kw.size()),
        nspb(ns.size()), npb(nt.size()), wcb(sz(w)), wrb(sz(w));
    Buf<float> dw0f(dw0), kwf(kw), nsf(ns), ntf(nt), ew0f(ew0), wtf(3U * w2), wsf(w2), wgf(2U * w2),
        wkf(w2), wscf(wscb.n), ktf(kw.size()), nspf(ns.size()), npf(nt.size()), wcf(wcb.n),
        wrf(wrb.n);
    PackedScorerWeightsBf16 pbf{wtb, wsb, wgb, wkb, wscb, ktb, nspb, npb, wcb, wrb};
    PackedScorerWeightsFp32 pf32{wtf, wsf, wgf, wkf, wscf, ktf, nspf, npf, wcf, wrf};
    launch_pack_scorer_weights_bf16(dw0b, kwb, nsb, ntb, ew0b, true, w, pbf, S);
    launch_pack_scorer_weights_fp32(dw0f, kwf, nsf, ntf, ew0f, true, w, pf32, S);
    sync();

    vd ktr(kw.size(), 0.0), nspr(ns.size(), 0.0), npr(nt.size(), 0.0), wcr(wcb.n), wrr(wrb.n);
    for (int r = 0; r < w; ++r) {
        const auto db = sz(r * dcols), eb = sz(r * ecols);
        wcr[sz(r)] = static_cast<double>(ew0[eb + sz(w)]) * 0.25;
        wrr[sz(r)] = static_cast<double>(ew0[eb + sz(w + 1)]);
        for (int c = 0; c < w; ++c) {
            nspr[sz(r)] +=
                static_cast<double>(ns[sz(c)]) * static_cast<double>(dw0[db + sz(w + c)]);
            npr[sz(r)] +=
                static_cast<double>(nt[sz(c)]) * static_cast<double>(dw0[db + sz(2 * w + c)]);
            for (int kd = 0; kd < kKinds; ++kd)
                ktr[sz(kd * w + r)] +=
                    static_cast<double>(kw[sz(kd * w + c)]) * static_cast<double>(dw0[db + sz(c)]);
        }
    }
    chk("pack kt", ktf.get(), ktr, 1e-4, 1e-5);
    chk("pack nsp", nspf.get(), nspr, 1e-4, 1e-5);
    chk("pack np", npf.get(), npr, 1e-4, 1e-5);
    chk("pack wc", wcf.get(), wcr, 1e-6, 1e-6);
    chk("pack wr", wrf.get(), wrr, 1e-6, 1e-6);
    chk("pack bf nsp", nspb.bf(), nspr, 8e-2, 3e-2);

    Buf<float> gdw0(dw0.size()), gkw(kw.size()), gns(ns.size()), gnt(nt.size()), gew0(ew0.size()),
        geb0(sz(w)), gbe(vf(sz(w), 1.0f));
    zero_all(gdw0, gkw, gns, gnt, gew0, geb0);
    PackedScorerGradsF32 pgr{wtf, wsf, wgf, ktf, nspf, npf, wscf, wcf, wrf, gbe};
    float *d0 = dw0f, *k0 = kwf, *s0 = nsf, *t0 = ntf, *g0 = gdw0, *gk = gkw, *gn = gns, *gt = gnt,
          *ge = gew0, *gb0 = geb0;
    launch_unpack_scorer_grads_f32(pgr, d0, k0, s0, t0, g0, gk, gn, gt, ge, gb0, true, w, S);
    sync();
    chk("unpack geb0", geb0.get(), vd(sz(w), 1.0), 1e-6, 1e-6);

    const auto n_enc = sz(batch * kTok * w), n_t = sz(batch * kTiles * w),
               n_s = sz(batch * kSeats * w), n_g = sz(batch * 2 * w);
    const auto eh = make_rand(rng, n_enc), dth = make_rand(rng, n_t), dsh = make_rand(rng, n_s),
               dgh = make_rand(rng, n_g), dih = make_rand(rng, n_enc, -0.3f, 0.3f);
    Buf<bf16> eb(to_bf16(eh)), tb(n_t), sb(n_s), gb(n_g), deb(n_enc);
    Buf<u8> t8(n_t);
    Buf<float> ef(eh), tf(n_t), sf(n_s), gf(dgh), def(dih), isc(vf{20.0f});
    Buf<u32> amax(1U);
    amax.zero();
    launch_extract_tiles_and_seats_bf16(eb, tb, sb, batch, w, S);
    launch_extract_tiles_and_seats_fp32(ef, tf, sf, batch, w, S);
    launch_extract_tiles_fp8_and_seats_bf16(eb, t8, sb, isc, amax, batch, w, S, gb);
    sync();

    auto ext_ref = [&](const vd& src, vd& tr, vd& sr, vd& gr) {
        tr.resize(n_t);
        sr.resize(n_s);
        gr.resize(n_g);
        for (int b = 0; b < batch; ++b) {
            for (int t = 0; t < kTiles; ++t)
                for (int c = 0; c < w; ++c)
                    tr[sz((b * kTiles + t) * w + c)] = src[sz((b * kTok + t) * w + c)];
            for (int s = 0; s < kSeats; ++s)
                for (int c = 0; c < w; ++c)
                    sr[sz((b * kSeats + s) * w + c)] = src[sz((b * kTok + kTiles + s) * w + c)];
            for (int c = 0; c < w; ++c) {
                gr[sz((b * 2) * w + c)] = src[sz((b * kTok + hydra3::kMatchToken) * w + c)];
                gr[sz((b * 2 + 1) * w + c)] = src[sz((b * kTok + hydra3::kSelfSeatToken) * w + c)];
            }
        }
    };
    vd tbr, sbr, gbr, tfr, sfr, gfr;
    ext_ref(qbf64(eh), tbr, sbr, gbr);
    ext_ref(f64(eh), tfr, sfr, gfr);
    chk("ext tiles bf", tb.bf(), tbr, 1e-6, 1e-6);
    chk8("ext tiles fp8", t8.get(), false, 0.05f, tbr, 3e-2, 1.5e-1);
    chk("ext seats bf", sb.bf(), sbr, 1e-6, 1e-6);
    chk("ext glob bf", gb.bf(), gbr, 1e-6, 1e-6);
    chk("ext tiles f32", tf.get(), tfr, 1e-6, 1e-6);
    chk("ext seats f32", sf.get(), sfr, 1e-6, 1e-6);

    auto scat_ref = [&](const vd& dtr, const vd& dsr, const vd& dgr, const vd& dir, bool ow) {
        vd o(n_enc);
        for (int b = 0; b < batch; ++b)
            for (int t = 0; t < kTok; ++t)
                for (int c = 0; c < w; ++c) {
                    const auto ei = sz((b * kTok + t) * w + c);
                    if (t < kTiles)
                        o[ei] = dtr[sz((b * kTiles + t) * w + c)];
                    else if (t == hydra3::kSelfSeatToken) {
                        const double a =
                            dsr[sz((b * kSeats) * w + c)] + dgr[sz((b * 2 + 1) * w + c)];
                        o[ei] = ow ? a : (dir[ei] + a);
                    } else if (t < hydra3::kMatchToken)
                        o[ei] = dsr[sz((b * kSeats + (t - kTiles)) * w + c)];
                    else
                        o[ei] =
                            ow ? dgr[sz((b * 2) * w + c)] : (dir[ei] + dgr[sz((b * 2) * w + c)]);
                }
        return o;
    };
    tb.set(to_bf16(dth));
    sb.set(to_bf16(dsh));
    gb.set(to_bf16(dgh));
    tf.set(dth);
    sf.set(dsh);
    for (bool ow : {true, false}) {
        deb.set(to_bf16(dih));
        launch_scatter_scorer_d_encoded_bf16(tb, sb, gb, deb, batch, w, S, ow);
        sync();
        const auto exp_s = scat_ref(qbf64(dth), qbf64(dsh), qbf64(dgh), qbf64(dih), ow);
        chk("scatter bf", deb.bf(), exp_s, 3e-2, 2e-2);
    }
    def.set(dih);
    launch_scatter_scorer_d_encoded_fp32(tf, sf, gf, def, batch, w, S);
    sync();
    const auto exp_s32 = scat_ref(f64(dth), f64(dsh), f64(dgh), f64(dih), false);
    chk("scatter f32", def.get(), exp_s32, 1e-5, 1e-5);
}

TEST(ScorerLossOpt, PpoLossAndGradExact) {
    test_loss(false, 2222ULL);
}

TEST(ScorerLossOpt, BcLossAndGradExact) {
    test_loss(true, 3333ULL);
}

TEST(ScorerLossOpt, AdamWVec4ExactAndGradClip) {
    std::mt19937_64 rng(4444ULL);
    const std::size_t n = 1024U;
    const auto p0 = make_rand(rng, n, -1.0f, 1.0f), g1 = make_rand(rng, n, -0.2f, 0.2f),
               g2 = make_rand(rng, n, -0.3f, 0.3f);
    Buf<float> p(p0), m(n), v(n), g(n), sq(1U);
    Buf<bf16> b(n);
    Buf<u32> sf(1U), ef(1U), st(1U);
    zero_all(m, v, ef, st);

    const float lr = 1e-3f, b1 = 0.9f, b2 = 0.999f, ep = 1e-8f, wd = 0.01f;
    auto cpu_step = [&](vd& pr, vd& mr, vd& vr, const vf& gr, u32 k, float mgn) {
        double s2 = 0.0;
        for (float x : gr)
            s2 += static_cast<double>(x) * static_cast<double>(x);
        const double cc =
            (mgn > 0.0f) ? std::min(1.0, static_cast<double>(mgn) / (std::sqrt(s2) + 1e-6)) : 1.0;
        const double bc1 = 1.0 - std::pow(static_cast<double>(b1), static_cast<double>(k));
        const double bc2 = 1.0 - std::pow(static_cast<double>(b2), static_cast<double>(k));
        for (std::size_t i = 0; i < n; ++i) {
            const double gv = static_cast<double>(gr[i]) * cc;
            pr[i] *= (1.0 - static_cast<double>(lr) * static_cast<double>(wd));
            mr[i] = static_cast<double>(b1) * mr[i] + (1.0 - static_cast<double>(b1)) * gv;
            vr[i] = static_cast<double>(b2) * vr[i] + (1.0 - static_cast<double>(b2)) * gv * gv;
            pr[i] -= (static_cast<double>(lr) / bc1) * mr[i] /
                (std::sqrt(vr[i]) / std::sqrt(bc2) + static_cast<double>(ep));
        }
    };

    auto pr = f64(p0);
    vd mr(n, 0.0), vr(n, 0.0);
    auto step_gpu = [&](float gn) {
        launch_gradnorm_and_adamw_vec4(p, m, v, g, b, n, lr, b1, b2, ep, wd, gn, sq, sf, ef, st, S);
    };
    g.set(g1);
    step_gpu(100.0f);
    cpu_step(pr, mr, vr, g1, 1U, 100.0f);
    g.set(g2);
    step_gpu(100.0f);
    sync();
    cpu_step(pr, mr, vr, g2, 2U, 100.0f);
    EXPECT_EQ(st.get()[0], 2U);
    EXPECT_EQ(sf.get()[0], 0U);
    EXPECT_EQ(ef.get()[0], 0U);
    chk("adamw p", p.get(), pr, 1e-5, 1e-5);
    chk("adamw m", m.get(), mr, 1e-6, 1e-5);
    chk("adamw v", v.get(), vr, 1e-7, 1e-5);
    chk("adamw bf", b.bf(), pr, 1e-2, 1e-2);

    step_gpu(0.25f);
    sync();
    cpu_step(pr, mr, vr, g2, 3U, 0.25f);
    EXPECT_EQ(st.get()[0], 3U);
    chk("adamw clip", p.get(), pr, 1e-5, 1e-5);

    const auto ps = p.get(), ms = m.get(), vs = v.get(), bfs = b.bf();
    for (u32 kn = 0U; kn < 2U; ++kn) {
        auto gbad = g1;
        gbad[317U] = (kn == 0U) ? std::numeric_limits<float>::quiet_NaN()
                                : std::numeric_limits<float>::infinity();
        g.set(gbad);
        step_gpu(0.25f);
        sync();
        EXPECT_EQ(sf.get()[0], 1U);
        EXPECT_EQ(ef.get()[0], kn + 1U);
        EXPECT_EQ(st.get()[0], 3U);
        EXPECT_EQ(p.get(), ps);
        EXPECT_EQ(m.get(), ms);
        EXPECT_EQ(v.get(), vs);
        EXPECT_EQ(b.bf(), bfs);
    }
}

TEST(ScorerLossOpt, Fp8DelayedScalesAndDynamicQuant) {
    std::mt19937_64 rng(5555ULL);
    const int ne4 = 4, slots = 6;
    const std::size_t n_act = 512U;
    Buf<float> sc(sz(slots)), isc(sz(slots)), hist(sz(slots * kFp8AmaxHistLen)), dyn_sc(1U);
    Buf<u32> acur(sz(slots)), hcur(1U), dyn_amax(1U);
    Buf<bf16> src(n_act);
    Buf<u8> d4(n_act), d5(n_act);
    Buf<i8> pi8(n_act);

    Fp8DelayedScaleState st{sc, isc, acur, hist, hcur, ne4, slots};
    launch_fp8_init_delayed_scales(st, S);
    sync();
    for (int i = 0; i < slots; ++i)
        EXPECT_NEAR(sc.get()[sz(i)], (i < ne4) ? (16.0f / 448.0f) : (1.0f / 256.0f), 1e-7f);
    for (int step = 0; step < 18; ++step) {
        acur.set(vu32(sz(slots), std::bit_cast<u32>((step == 0) ? 112.0f : 16.0f)));
        launch_fp8_update_delayed_scales(st, S);
        sync();
        for (u32 v : acur.get())
            EXPECT_EQ(v, 0U);
        const float wmax = (step < 16) ? 112.0f : 16.0f;
        const auto cur_sc = sc.get();
        EXPECT_NEAR(cur_sc[0], wmax * (1.25f / 448.0f), 1e-6f);
        EXPECT_NEAR(cur_sc[sz(ne4)], wmax * (1.0f / 256.0f), 1e-6f);
    }

    const auto sh = make_rand(rng, n_act, -4.0f, 4.0f);
    src.set(to_bf16(sh));
    const auto s64 = qbf64(sh);
    double tamax = 0.0;
    for (double v : s64)
        tamax = std::max(tamax, std::fabs(v));
    launch_quantize_bf16_to_fp8_e4m3_dynamic(src, d4, dyn_amax, dyn_sc, n_act, S);
    sync();
    const float sc4 = dyn_sc.get()[0];
    EXPECT_NEAR(sc4, static_cast<float>(tamax) / 448.0f, 1e-6f);
    chk8("dyn e4m3", d4.get(), false, sc4, s64, 5e-2, 1.5e-1);

    launch_quantize_bf16_to_fp8_e5m2_dynamic(src, d5, dyn_amax, dyn_sc, n_act, S);
    sync();
    const float sc5 = dyn_sc.get()[0];
    EXPECT_NEAR(sc5, static_cast<float>(tamax) / 57344.0f, 1e-7f);
    chk8("dyn e5m2", d5.get(), true, sc5, s64, 5e-2, 3e-1);

    src.zero();
    launch_quantize_bf16_to_fp8_e4m3_dynamic(src, d4, dyn_amax, dyn_sc, n_act, S);
    sync();
    EXPECT_FLOAT_EQ(dyn_sc.get()[0], 1e-12f);

    src.set(to_bf16(sh));
    acur.zero();
    const float* i5 = st.inv_scale + ne4;
    u32* a5 = st.amax_cur + ne4;
    launch_gelu_bf16_to_fp8_e4m3_delayed(src, d4, st.inv_scale, st.amax_cur, n_act, S, pi8);
    launch_quantize_bf16_to_fp8_e5m2_delayed(src, d5, i5, a5, n_act, S);
    sync();
    vd gr(n_act);
    double gamax = 0.0;
    const auto pi8_g = pi8.get();
    for (std::size_t i = 0; i < n_act; ++i) {
        gr[i] = exact_gelu_f64(s64[i]);
        gamax = std::max(gamax, std::fabs(gr[i]));
        const int exp8 = static_cast<int>(
            std::lrintf(std::clamp(static_cast<float>(s64[i]) * 20.0f, -127.0f, 127.0f))
        );
        EXPECT_NEAR(static_cast<int>(pi8_g[i]), exp8, 1);
    }
    const auto sc_cur = sc.get();
    chk8("del gelu e4", d4.get(), false, sc_cur[0], gr, 4e-2, 1.5e-1);
    chk8("del e5", d5.get(), true, sc_cur[sz(ne4)], s64, 5e-2, 3e-1);
    EXPECT_NEAR(std::bit_cast<float>(acur.get()[0]), gamax, 1e-2);
    EXPECT_NEAR(std::bit_cast<float>(acur.get()[sz(ne4)]), tamax, 1e-4);

    const std::size_t nw0 = 64U * 128U, nw1 = 17U * 23U;
    const auto w0h = make_rand(rng, nw0, -3.0f, 3.0f), w1h = make_rand(rng, nw1, -2.0f, 2.0f);
    Buf<bf16> w0s(to_bf16(w0h)), w1s(to_bf16(w1h));
    Buf<u8> w0d(nw0), w0dt(nw0), w1d(nw1);
    Buf<float> w0sc(1U), w1sc(1U);
    Fp8WeightBatch wb{};
    wb.count = 2;
    auto setw =
        [&](int k, const bf16* sp, u8* dp, u8* tp, float* scp, std::size_t nu, int r, int c) {
            wb.src[k] = sp;
            wb.dst[k] = dp;
            wb.dst_t[k] = tp;
            wb.scale[k] = scp;
            wb.numel[k] = nu;
            wb.rows[k] = r;
            wb.cols[k] = c;
        };
    setw(0, w0s, w0d, w0dt, w0sc, nw0, 64, 128);
    setw(1, w1s, w1d, nullptr, w1sc, nw1, 17, 23);
    launch_quantize_fp8_weights_e4m3(wb, S);
    sync();
    const auto w0dg = w0d.get(), w0dtg = w0dt.get();
    for (int r = 0; r < 64; ++r)
        for (int c = 0; c < 128; ++c)
            EXPECT_EQ(w0dtg[sz(c * 64 + r)], w0dg[sz(r * 128 + c)]);
    chk8("w0 e4", w0dg, false, w0sc.get()[0], qbf64(w0h), 5e-2, 1.5e-1);
    chk8("w1 e4", w1d.get(), false, w1sc.get()[0], qbf64(w1h), 5e-2, 1.5e-1);
}

TEST(ScorerLossOpt, RaggedSampleArgmaxAndTerminalTargets) {
    std::mt19937_64 rng(6666ULL);
    const int games = 7, decs = 6;
    const std::vector<i32> dmap_h{0, 1, -1, 2, 3, 4, 5};
    const vu8 lc_h{1U, 5U, 32U, 33U, 87U, 12U};
    vu32 off_h(sz(decs));
    u32 tot = 0U;
    for (int d = 0; d < decs; ++d) {
        off_h[sz(d)] = tot;
        tot += lc_h[sz(d)];
    }
    auto log_h = make_rand(rng, tot, -2.0f, 2.0f);
    log_h[off_h[5] + 3U] = 5.0f;
    log_h[off_h[5] + 7U] = 5.0f;
    const auto val_h = make_rand(rng, sz(decs), -1.0f, 1.0f);
    std::vector<i8> desc_h(sz(tot) * sz(kActW), 0);
    for (u32 r = 0U; r < tot; ++r)
        desc_h[sz(r) * sz(kActW)] = static_cast<i8>((r % 120U) + 1U);

    Buf<float> lg(log_h), val(val_h), olp(sz(decs)), ov(sz(decs));
    Buf<i8> ds(desc_h);
    Buf<u32> of(off_h), st(1U);
    Buf<u8> lc(lc_h), ch(sz(decs));
    Buf<i32> dm(dmap_h), ex(sz(games));
    Buf<u64> sd(std::vector<u64>{999ULL});
    st.zero();
    float *vp = val, *ovp = ov, *lp = lg, *op = olp;
    launch_ragged_sample_or_argmax_f32(
        lp,
        vp,
        ds,
        of,
        lc,
        dm,
        ex,
        ch,
        op,
        ovp,
        sd,
        st,
        true,
        games,
        S
    );
    sync();
    const auto ext_g = ex.get();
    const auto ch_g = ch.get();
    const auto olp_g = olp.get();
    EXPECT_EQ(ext_g[2], -1);
    EXPECT_EQ(ch_g[5], 3U);
    EXPECT_EQ(ov.get(), val_h);
    for (int g = 0; g < games; ++g) {
        const int d = dmap_h[sz(g)];
        if (d < 0)
            continue;
        const auto boff = off_h[sz(d)];
        const int nlc = static_cast<int>(lc_h[sz(d)]);
        int bk = 0;
        for (int i = 1; i < nlc; ++i)
            if (log_h[boff + static_cast<u32>(i)] > log_h[boff + static_cast<u32>(bk)])
                bk = i;
        EXPECT_EQ(ch_g[sz(d)], static_cast<u8>(bk));
        const i32 ea = static_cast<i32>(desc_h[sz(boff + static_cast<u32>(bk)) * sz(kActW)]);
        EXPECT_EQ(ext_g[sz(g)], ea);
        double se = 0.0, mx = static_cast<double>(log_h[boff + static_cast<u32>(bk)]);
        for (int i = 0; i < nlc; ++i)
            se += std::exp(static_cast<double>(log_h[boff + static_cast<u32>(i)]) - mx);
        EXPECT_NEAR(olp_g[sz(d)], -std::log(se), 1e-5);
    }

    const int sg = 64;
    vu8 slc(sz(sg));
    vu32 soff(sz(sg));
    std::vector<i32> sdmap(sz(sg));
    u32 stot = 0U;
    for (int g = 0; g < sg; ++g) {
        slc[sz(g)] = (g < 32) ? 16U : 64U;
        soff[sz(g)] = stot;
        sdmap[sz(g)] = g;
        stot += slc[sz(g)];
    }
    Buf<float> slg(vf(stot, 0.0f)), sol(sz(sg));
    Buf<i8> sds(std::vector<i8>(sz(stot) * sz(kActW), 1));
    Buf<u32> sof(soff), sst(1U);
    Buf<u8> sln(slc), sch(sz(sg));
    Buf<i32> sdm(sdmap), sex(sz(sg));
    Buf<u64> ssd(1U);
    auto sample = [&](u64 sv) {
        ssd.set(std::vector<u64>{sv});
        sst.set(vu32{7U});
        float* np = nullptr;
        launch_ragged_sample_or_argmax_f32(
            slg,
            np,
            sds,
            sof,
            sln,
            sdm,
            sex,
            sch,
            sol,
            np,
            ssd,
            sst,
            false,
            sg,
            S
        );
        sync();
        EXPECT_EQ(sst.get()[0], 8U);
        return sch.get();
    };
    const auto s1 = sample(12345ULL), s2 = sample(12345ULL), s3 = sample(67890ULL);
    EXPECT_EQ(s1, s2);
    EXPECT_NE(s1, s3);

    const int nd = 16;
    const std::vector<u16> sl_h{0U, 0U, 1U, 1U, 2U, 2U, 3U, 3U, 0U, 1U, 2U, 3U, 0U, 1U, 2U, 3U};
    const vu8 se_h{0U, 1U, 2U, 3U, 0U, 1U, 2U, 3U, 2U, 0U, 3U, 1U, 3U, 1U, 2U, 0U};
    const vu8 rk_h{1U, 2U, 3U, 4U, 4U, 1U, 2U, 3U, 2U, 4U, 1U, 3U, 3U, 2U, 4U, 1U};
    const vf mbm_h{1.25f, 2.5f, 0.75f, 0.5f, 0.125f, 3.0f, 2.0f, 1.0f, 1.4f, enc_ratio_min(0.75f)};
    Buf<u16> sl(sl_h);
    Buf<u8> se(se_h), rk(rk_h);
    Buf<float> tg(sz(nd)), mbm(mbm_h), epm(mbm_h.size());
    Buf<u32> mba(vu32{42U}), cur(vu32{5U});
    Buf<u64> epa(1U);
    zero_all(epm, epa);
    launch_fill_terminal_targets_f32(sl, se, rk, tg, nd, S);
    launch_accum_epoch_metrics(mbm, mba, epm, epa, S, cur);
    launch_accum_epoch_metrics(mbm, mba, epm, epa, S, nullptr);
    sync();
    const auto tg_g = tg.get(), epm_g = epm.get();
    for (int i = 0; i < nd; ++i) {
        const float er = 2.5f - static_cast<float>(rk_h[sz(sl_h[sz(i)]) * 4U + sz(se_h[sz(i)])]);
        EXPECT_FLOAT_EQ(tg_g[sz(i)], er);
    }
    for (std::size_t i = 0; i < 8U; ++i)
        EXPECT_FLOAT_EQ(epm_g[i], 2.0f * mbm_h[i]);
    EXPECT_FLOAT_EQ(epm_g[8], 1.4f);
    EXPECT_EQ(std::bit_cast<u32>(epm_g[9]), std::bit_cast<u32>(mbm_h[9]));
    EXPECT_EQ(epa.get()[0], 84ULL);
    EXPECT_EQ(cur.get()[0], 6U);
}

TEST(ScorerLossOpt, GradNormSplitAndFirstMbKl) {
    const std::size_t n = 128U, a_e = 32U, c_e = 96U;
    vf gh(n);
    for (std::size_t i = 0U; i < n; ++i)
        gh[i] = (i < a_e) ? 1.0f : ((i < c_e) ? 2.0f : 4.0f);
    Buf<float> p(vf(n, 0.0f)), m(vf(n, 0.0f)), v(vf(n, 0.0f)), g(gh);
    Buf<float> sq(1U), sp(3U), egs(7U);
    Buf<bf16> b(n);
    Buf<u32> sf(1U), ef(1U), st(1U);
    zero_all(sf, ef, st, egs);
    launch_gradnorm_and_adamw_vec4(
        p,
        m,
        v,
        g,
        b,
        n,
        1e-3f,
        0.9f,
        0.999f,
        1e-8f,
        0.0f,
        100.0f,
        sq,
        sf,
        ef,
        st,
        S,
        0.0f,
        0U,
        0U,
        0U,
        0.5f,
        nullptr,
        egs,
        sp,
        a_e,
        c_e
    );
    sync();
    EXPECT_EQ(sf.get()[0], 0U);
    EXPECT_EQ(st.get()[0], 1U);
    const auto sq_g = sq.get(), parts_g = sp.get(), egs_g = egs.get();
    EXPECT_NEAR(parts_g[0], 32.0f, 1e-4f);
    EXPECT_NEAR(parts_g[1], 256.0f, 1e-4f);
    EXPECT_NEAR(parts_g[2], 512.0f, 1e-4f);
    EXPECT_NEAR(sq_g[0], 800.0f, 1e-4f);
    EXPECT_NEAR(egs_g[3], 1.0f, 1e-6f);
    EXPECT_NEAR(egs_g[4], std::sqrt(32.0f) * 0.5f, 1e-5f);
    EXPECT_NEAR(egs_g[5], 8.0f, 1e-5f);
    EXPECT_NEAR(egs_g[6], std::sqrt(512.0f) * 0.5f, 1e-5f);

    const vf mbm0_h{0.0f, 0.0f, 0.0f, 0.0f, 0.375f, 0.0f, 0.0f, 0.0f, 1.3f, enc_ratio_min(0.8f)};
    const vf mbm1_h{0.0f, 0.0f, 0.0f, 0.0f, 0.999f, 0.0f, 0.0f, 0.0f, 1.7f, enc_ratio_min(0.6f)};
    Buf<float> mbm0(mbm0_h), mbm1(mbm1_h), epm(mbm0_h.size()), fmb(2U);
    Buf<u32> mba0(vu32{42U}), mba1(vu32{11U}), cur(vu32{0U});
    Buf<u64> epa(1U);
    zero_all(epm, fmb, epa);
    launch_accum_epoch_metrics(mbm0, mba0, epm, epa, S, cur, fmb);
    launch_accum_epoch_metrics(mbm1, mba1, epm, epa, S, cur, fmb);
    sync();
    EXPECT_EQ(cur.get()[0], 2U);
    EXPECT_EQ(epa.get()[0], 53ULL);
    const auto fmb_g = fmb.get();
    EXPECT_FLOAT_EQ(fmb_g[0], 0.375f);
    EXPECT_FLOAT_EQ(fmb_g[1], 42.0f);
    const auto epm2 = epm.get();
    EXPECT_NEAR(epm2[4], 1.374f, 1e-5f);
    EXPECT_FLOAT_EQ(epm2[8], 1.7f);
    EXPECT_EQ(std::bit_cast<u32>(epm2[9]), std::bit_cast<u32>(mbm1_h[9]));
}

TEST(ScorerLossOptTest, Fp8DelayedScaleCopyAndFreeze) {
    hydra3::ModelConfig cfg{.width = 32, .depth = 2, .heads = 4, .ff = 64};
    hydra3::PolicyTrainWorkspace tws(cfg, 4, 32, false, true);
    hydra3::PolicyForwardWorkspace fws(cfg, 4, 32, false);
    sync();
    const int n_e4 = tws.fp8_scales.num_e4m3;
    ASSERT_GT(n_e4, 0);
    const auto n_u = static_cast<std::size_t>(n_e4);
    vf src_sc(n_u), src_isc(n_u);
    for (int i = 0; i < n_e4; ++i) {
        src_sc[static_cast<std::size_t>(i)] = 0.01f * static_cast<float>(i + 1);
        src_isc[static_cast<std::size_t>(i)] = 100.0f / static_cast<float>(i + 1);
    }
    auto cp = [](void* d, const void* s, std::size_t b, cudaMemcpyKind k) {
        cuda_check(cudaMemcpy(d, s, b, k), "fp8 memcpy");
    };
    auto d2h = [&]<typename T>(const T* p, int n) {
        std::vector<T> o(static_cast<std::size_t>(n));
        cp(o.data(), p, o.size() * sizeof(T), cudaMemcpyDeviceToHost);
        return o;
    };
    const u32 cur_in = 7U;
    cp(tws.fp8_scales.scale, src_sc.data(), n_u * 4U, cudaMemcpyHostToDevice);
    cp(tws.fp8_scales.inv_scale, src_isc.data(), n_u * 4U, cudaMemcpyHostToDevice);
    cp(tws.fp8_scales.hist_cursor, &cur_in, 4U, cudaMemcpyHostToDevice);
    launch_copy_fp8_e4m3_scales(tws.fp8_scales, fws.fp8_scales, true, S);
    sync();
    EXPECT_EQ(d2h(fws.fp8_scales.scale, n_e4), src_sc);
    EXPECT_EQ(d2h(fws.fp8_scales.inv_scale, n_e4), src_isc);
    EXPECT_EQ(d2h(fws.fp8_scales.hist_cursor, 1)[0], 7U);
    EXPECT_EQ(d2h(fws.fp8_scales.freeze_flag, 1)[0], 1U);

    const std::vector<u32> dirty(
        static_cast<std::size_t>(fws.fp8_scales.total_slots),
        std::bit_cast<u32>(999.0f)
    );
    cp(fws.fp8_scales.amax_cur, dirty.data(), dirty.size() * 4U, cudaMemcpyHostToDevice);
    launch_fp8_update_delayed_scales(fws.fp8_scales, S);
    sync();
    EXPECT_EQ(d2h(fws.fp8_scales.scale, n_e4), src_sc);
    EXPECT_EQ(d2h(fws.fp8_scales.inv_scale, n_e4), src_isc);
    EXPECT_EQ(d2h(fws.fp8_scales.hist_cursor, 1)[0], 7U);
    for (u32 v : d2h(fws.fp8_scales.amax_cur, fws.fp8_scales.total_slots)) {
        EXPECT_EQ(v, 0U);
    }
}

}  // namespace
