#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "hydra3/checkpoint.hpp"
#include "hydra3/kernels/g4/attn_bwd_g4.cuh"
#include "hydra3/kernels/g4/scorer_edit_bwd_g4.cuh"
#include "hydra3/trainer.hpp"

namespace {

using namespace hydra3;
using namespace hydra3::kernels;
using Bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using i8 = std::int8_t;
using u32 = std::uint32_t;
using sz = std::size_t;
using vf = std::vector<float>;
using vbf = std::vector<Bf16>;

void cpy(void* d, const void* s, sz nb, cudaMemcpyKind k) {
    cuda_check(cudaMemcpy(d, s, nb, k), "memcpy");
}

template <typename T>
struct Buf {
    GpuArena a;

    explicit Buf(sz cnt = 1U) : a(std::max<sz>(cnt, 1U) * sizeof(T)) {
        a.zero_async(nullptr);
    }

    explicit Buf(const std::vector<T>& s) : a(s.size() * sizeof(T)) {
        put(s);
    }

    void put(const std::vector<T>& s) {
        if (a.bytes() != s.size() * sizeof(T)) {
            a.allocate(s.size() * sizeof(T));
        }
        cpy(a.raw(), s.data(), a.bytes(), cudaMemcpyHostToDevice);
    }

    std::vector<T> get() const {
        std::vector<T> o(a.bytes() / sizeof(T));
        cpy(o.data(), a.raw(), a.bytes(), cudaMemcpyDeviceToHost);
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

template <typename... A>
__host__ void call_fn(void (*fn)(A...), std::type_identity_t<std::tuple<A...>> args) {
    [&]<sz... I>(std::index_sequence<I...>) {
        fn(std::get<I>(std::move(args))...);
    }(std::index_sequence_for<A...>{});
}

template <typename R, typename C, typename... A>
__host__ R call_m(C& o, R (C::*fn)(A...), std::type_identity_t<std::tuple<A...>> args) {
    return [&]<sz... I>(std::index_sequence<I...>) -> R {
        return (o.*fn)(std::get<I>(std::move(args))...);
    }(std::index_sequence_for<A...>{});
}

vf make_rand(std::mt19937_64& rng, sz n, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    vf o(n);
    for (float& v : o) {
        v = d(rng);
    }
    return o;
}

struct BfPair {
    vbf h;
    vf q;
    Buf<Bf16> b;
    Buf<float> f;

    explicit BfPair(const vf& src) : h(src.size()), q(src.size()), b(src.size()), f(src.size()) {
        for (sz i = 0U; i < src.size(); ++i) {
            q[i] = __bfloat162float(h[i] = __float2bfloat16_rn(src[i]));
        }
        b.put(h);
        f.put(q);
    }

    BfPair(std::mt19937_64& rng, sz n, float lo, float hi) : BfPair(make_rand(rng, n, lo, hi)) {}
};

template <typename Fp8T>
vf dq_fp8(const std::vector<u8>& s, float sc) {
    vf o(s.size());
    for (sz i = 0U; i < s.size(); ++i) {
        o[i] = static_cast<float>(std::bit_cast<Fp8T>(s[i])) * sc;
    }
    return o;
}

template <typename G, typename R>
double chk(const G& got, const R& ref, std::array<double, 4> t, const char* tg) {
    EXPECT_EQ(got.size(), ref.size()) << tg;
    double dot = 0.0, ng = 0.0, nr = 0.0, esq = 0.0, ma = 0.0, rm = 0.0;
    for (sz i = 0U; i < got.size(); ++i) {
        double g = 0.0;
        if constexpr (std::is_same_v<typename G::value_type, Bf16>) {
            g = static_cast<double>(__bfloat162float(got[i]));
        } else {
            g = static_cast<double>(got[i]);
        }
        const double r = static_cast<double>(ref[i]);
        EXPECT_TRUE(std::isfinite(g) && std::isfinite(r)) << tg;
        dot += g * r;
        ng += g * g;
        nr += r * r;
        esq += (g - r) * (g - r);
        ma = std::max(ma, std::fabs(g - r));
        rm = std::max(rm, std::fabs(r));
    }
    const double rl2 = std::sqrt(nr), den = std::sqrt(ng) * rl2;
    EXPECT_GT(rl2, t[3]) << tg;
    EXPECT_GT((den > 0.0) ? (dot / den) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0), t[0]) << tg;
    EXPECT_LT((rl2 > 0.0) ? (std::sqrt(esq) / rl2) : std::sqrt(esq), t[1]) << tg;
    EXPECT_LE((t[2] > 0.0) ? (ma - t[2]) : 0.0, 0.0) << tg;
    return rm;
}

void fill_tok_desc(vf& tok, std::vector<i8>& ds, int B, u32 tot) {
    for (int bf = 0; bf < B * kTileFaces; ++bf) {
        const sz tb = sz(bf) * sz(kTokenWidth);
        tok[tb] = static_cast<float>((bf / kTileFaces + bf % kTileFaces) % 5);
        tok[tb + 1U] = static_cast<float>((bf / kTileFaces + bf % kTileFaces) & 1);
    }
    auto c = [](u32 v) {
        return static_cast<i8>(v);
    };
    for (u32 r = 0U; r < tot; ++r) {
        const i8 k = c(r % 13U), s = (r % 5U == 4U) ? i8{-1} : c(r & 3U),
                 p = (r % 7U == 6U) ? i8{-1} : c((r * 7U) % 34U), b0 = c(r & 1U),
                 b1 = c((r >> 1U) & 1U), b2 = c(r % 3U == 0U), t0 = c((r * 5U + 1U) % 34U),
                 t1 = (r % 3U == 0U) ? t0 : c((r * 3U + 2U) % 34U), b3 = c((r >> 2U) & 1U),
                 r2 = (r % 2U == 0U) ? c((r * 11U + 3U) % 34U) : i8{-1},
                 r3 = (r % 4U == 0U) ? c((r * 13U + 4U) % 34U) : i8{-1}, e1 = c((r + 1U) & 1U),
                 e2 = c((r + 2U) & 1U), e3 = c((r + 3U) & 1U);
        const std::array<i8, 15> row{k, s, p, b0, b1, b2, t0, t1, r2, r3, b0, e1, e2, e3, b3};
        std::copy(row.begin(), row.end(), &ds[sz(r) * sz(kActionWidth) + 1U]);
    }
}

struct SynthBatch {
    std::vector<u8> h_lc;
    std::vector<u32> h_perm;
    Buf<float> tf, tgt, olp, ov, adv, ones;
    Buf<Bf16> tb;
    Buf<i8> desc;
    Buf<u32> off;
    Buf<u8> lc, ch;
    Buf<__half> anc;
    ArchiveGatherSrc arch{};

    SynthBatch(std::mt19937_64& rng, int B, int kLc, bool zadv)
        : h_lc(static_cast<sz>(B), static_cast<u8>(kLc)),
          h_perm(static_cast<sz>(B)),
          ones(vf(static_cast<sz>(B), 1.0f)),
          lc(h_lc) {
        const sz nb = static_cast<sz>(B), n = static_cast<sz>(B * kLc);
        vf htf = make_rand(rng, nb * sz(kTokenCount * kTokenWidth), -0.35f, 0.35f), htg(nb),
           hol(nb), hov(nb);
        std::vector<i8> hd(n * sz(kActionWidth), -1);
        fill_tok_desc(htf, hd, B, static_cast<u32>(n));
        std::vector<u32> hof(nb);
        std::vector<u8> hch(nb);
        std::vector<__half> han(n);
        const double lse = std::log(std::exp(3.0) + static_cast<double>(kLc - 1));
        for (int b = 0; b < B; ++b) {
            h_perm[sz(b)] = static_cast<u32>(b);
            hof[sz(b)] = static_cast<u32>(b * kLc);
            hch[sz(b)] = static_cast<u8>(b % kLc);
            htg[sz(b)] = 1.5f - static_cast<float>(b & 3);
            hol[sz(b)] = -1.2f - 0.1f * static_cast<float>(b & 3);
            hov[sz(b)] = 0.25f - 0.15f * static_cast<float>(b & 3);
            std::fill_n(&han[sz(b * kLc)], kLc, __float2half_rn(static_cast<float>(-lse)));
            han[sz(b * kLc)] = __float2half_rn(static_cast<float>(3.0 - lse));
        }
        tf.put(htf);
        tb.put(BfPair(htf).h);
        desc.put(hd);
        off.put(hof);
        ch.put(hch);
        tgt.put(htg);
        olp.put(hol);
        ov.put(hov);
        adv.put(zadv ? vf(nb, 0.0f) : make_rand(rng, nb, -1.0f, 1.0f));
        anc.put(han);
        const auto* tp = reinterpret_cast<const std::uint16_t*>(static_cast<const Bf16*>(tb));
        arch = {tp, {}, desc, off, lc, ch, tgt, olp, ov, adv, ones, ones, anc};
    }
};

TEST(G4Wave3, AttnBwdFp8G1G4Parity) {
    if (!mxfp8_fused_gemm_available()) {
        GTEST_SKIP() << "sm_120a MXFP8 attention requires Blackwell sm_120a";
    }
    constexpr sz kB = 8U, kS = 39U, kH = 8U, kD = 64U, kW = 512U;
    constexpr float kSc = 0.25f;
    std::mt19937_64 rng(0x3C01ULL);
    std::vector<u8> qkv_q(kB * kS * 3U * kW);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    for (u8& q : qkv_q) {
        q = __nv_fp8_e4m3(ud(rng) * (1.0f / kSc)).__x;
    }
    const vf qdq = dq_fp8<__nv_fp8_e4m3>(qkv_q, kSc);
    const BfPair dy_p(rng, kB * kS * kW, -1.0f, 1.0f);
    vf gate = make_rand(rng, kB * kS * kH, 0.05f, 0.95f), lse(kB * kH * kS);
    for (sz i = 0U; i < gate.size(); i += 53U) {
        gate[i] = ((i / 53U) % 2U == 0U) ? 0.0f : 1.0f;
    }
    Buf<u8> q8(qkv_q), dq(qkv_q.size());
    Buf<float> gp(gate), ls(lse.size()), sc(vf{kSc, 1.0f / kSc}), db(3U * kW), dz(gate.size()),
        bg(kH);
    Buf<u32> am(1U);
    double pr[kS][kS], ds[kS][kS];
    for (const bool gt : {false, true}) {
        std::vector<double> r_dq(qdq.size()), r_db(3U * kW), r_dz(gate.size()), r_bg(kH);
        for (sz b = 0U; b < kB; ++b) {
            for (sz h = 0U; h < kH; ++h) {
                const sz qb = b * kS * 3U * kW + h * kD, ob = b * kS * kW + h * kD;
                for (sz i = 0U; i < kS; ++i) {
                    double mx = -1e300, se = 0.0, dotp = 0.0, dp[kS];
                    const float *qp = &qdq[qb + i * 3U * kW], *op = &dy_p.q[ob + i * kW];
                    for (sz j = 0U; j < kS; ++j) {
                        const float* kp = &qdq[qb + (j * 3U + 1U) * kW];
                        pr[i][j] = std::inner_product(qp, qp + kD, kp, 0.0) * 0.125;
                        mx = std::max(mx, pr[i][j]);
                    }
                    for (sz j = 0U; j < kS; ++j) {
                        se += (pr[i][j] = std::exp(pr[i][j] - mx));
                    }
                    lse[(b * kH + h) * kS + i] = static_cast<float>(mx + std::log(se));
                    for (sz j = 0U; j < kS; ++j) {
                        pr[i][j] /= se;
                        const float* vp = &qdq[qb + (j * 3U + 2U) * kW];
                        dotp += pr[i][j] * (dp[j] = std::inner_product(op, op + kD, vp, 0.0));
                    }
                    const double gi = gt ? static_cast<double>(gate[(b * kS + i) * kH + h]) : 1.0;
                    r_bg[h] += (r_dz[(b * kS + i) * kH + h] = dotp * gi * (1.0 - gi));
                    for (sz j = 0U; j < kS; ++j) {
                        ds[i][j] = gi * pr[i][j] * (dp[j] - dotp);
                    }
                }
                for (sz i = 0U; i < kS; ++i) {
                    for (sz d = 0U; d < kD; ++d) {
                        double g[3]{};
                        for (sz j = 0U; j < kS; ++j) {
                            const double gj = gt ? gate[(b * kS + j) * kH + h] : 1.0;
                            g[0] += ds[i][j] * qdq[qb + (j * 3U + 1U) * kW + d];
                            g[1] += ds[j][i] * qdq[qb + j * 3U * kW + d];
                            g[2] += gj * pr[j][i] * static_cast<double>(dy_p.q[ob + j * kW + d]);
                        }
                        for (sz c = 0U; c < 3U; ++c) {
                            const double v = g[c] * ((c < 2U) ? 0.125 : 1.0);
                            r_db[c * kW + h * kD + d] += (r_dq[qb + (i * 3U + c) * kW + d] = v);
                        }
                    }
                }
            }
        }
        ls.put(lse);
        const float *is = static_cast<const float*>(sc) + 1, *gpp = gp.opt(gt);
        float *dzp = dz.opt(gt), *bgp = bg.opt(gt);
        for (const bool ab : {false, true}) {
            zero_all(dq, db, dz, bg, am);
            AttnBwdFp8G4Params
                p{q8, sc, dy_p.b, gpp, ls, dq, db.opt(ab), is, am, dzp, bgp, 8, 0.125f};
            ASSERT_TRUE(launch_attn_bwd_qkv_fp8_g1_g4(p, nullptr));
            cuda_check(cudaDeviceSynchronize(), "attn_bwd_g4");
            const double rm =
                chk(dq_fp8<__nv_fp8_e5m2>(dq.get(), kSc), r_dq, {0.995, 0.12, 0.0, 1.0}, "dq");
            const double amv = static_cast<double>(std::bit_cast<float>(am.get()[0U]));
            EXPECT_NEAR(amv, rm, 0.05 + 0.05 * rm);
            if (ab) {
                chk(db.get(), r_db, {0.995, 0.08, 0.0, 1.0}, "dbias");
            }
            if (gt) {
                chk(dz.get(), r_dz, {0.995, 0.08, 0.0, 1.0}, "dz");
                chk(bg.get(), r_bg, {0.995, 0.08, 0.0, 0.05}, "db_gate");
            }
        }
    }
}

TEST(G4Wave3, ScorerEditBwdW512G4Parity) {
    constexpr int kB = 160, kW = 512, kT = kTileFaces, kS = kSeatTokens;
    constexpr sz kBu = static_cast<sz>(kB);
    constexpr float kSF8 = 0.0625f;
    std::mt19937_64 rng(0x3C02ULL);
    std::vector<u8> lc(kBu), lcr(kBu);
    std::vector<u32> off(kBu);
    vf aw(kBu, 1.0f);
    u32 tot = 0U;
    for (int b = 0; b < kB; ++b) {
        off[sz(b)] = tot;
        lc[sz(b)] = (b == 13) ? 0U : static_cast<u8>(1 + (b % 6));
        aw[sz(b)] = (b % 7 == 0) ? 0.0f : 1.0f;
        lcr[sz(b)] = (aw[sz(b)] <= 0.0f) ? 0U : lc[sz(b)];
        tot += lc[sz(b)];
    }
    vf tok(sz(kB * kTokenCount * kTokenWidth), 0.0f),
        dh_h = make_rand(rng, sz(tot) * sz(kW), -0.25f, 0.25f),
        dl_h = make_rand(rng, sz(tot) * sz(kW), -0.25f, 0.25f);
    std::vector<i8> ds(sz(tot) * sz(kActionWidth), -1);
    fill_tok_desc(tok, ds, kB, tot);
    const auto z0 = static_cast<std::ptrdiff_t>(sz(off[19U]) * sz(kW));
    std::fill_n(dh_h.begin() + z0, sz(lc[19U]) * sz(kW), 0.0f);
    std::fill_n(dl_h.begin() + z0, sz(lc[19U]) * sz(kW), 0.0f);
    const BfPair tk(tok), dp(rng, sz(tot) * sz(kW), -0.5f, 0.5f), dh(dh_h), dl(dl_h),
        wc(rng, sz(kW), -0.4f, 0.4f), wr(rng, sz(kW), -0.4f, 0.4f), be(rng, sz(kW), -0.4f, 0.4f);
    Buf<i8> d_ds(ds);
    Buf<u32> d_of(off), d_am(1U);
    Buf<u8> d_lc(lc), d_lcr(lcr);
    Buf<float> d_aw(aw), d_is(vf{1.0f / kSF8}), f_st(sz(kB * kS * kW)), f_gl(sz(kB * kW)),
        sg(sz(32 * kW)), rsg(sz(32 * kW));
    float *sp = sg, *rp = rsg;
    const PackedScorerGradsF32
        sh{{}, {}, {}, sp, sp + 6656, sp + 7168, sp + 7680, sp + 14848, sp + 15360, sp + 15872},
        rsh{{}, {}, {}, rp, rp + 6656, rp + 7168, rp + 7680, rp + 14848, rp + 15360, rp + 15872};
    for (const bool ed : {true, false}) {
        const sz tr = sz(kT) * sz((ed ? 3 : 2) * kW), tn = sz(kB) * tr;
        const BfPair ti(rng, tn, -0.5f, 0.5f);
        const Bf16 pois = __float2bfloat16_rn(1.25f);
        Buf<Bf16> d_to(vbf(tn, pois)), d_st(vbf(sz(kB * kS * kW), pois)),
            d_gl(vbf(sz(kB * kW), pois));
        Buf<float> f_to(tn);
        Buf<u8> d_f8(std::vector<u8>(tn, 0x3CU));
        zero_all(sg, rsg, d_am, f_st, f_gl);
        ScorerEditBwdG4Params p{d_ds,         d_of,         d_lc, tk.b, ti.b,         wc.b.opt(ed),
                                wr.b.opt(ed), be.b.opt(ed), dp.b, dh.b, dl.b.opt(ed), d_to,
                                d_st,         d_gl,         sh,   d_aw, d_f8.opt(ed), d_is.opt(ed),
                                d_am.opt(ed), kB,           ed};
        ASSERT_TRUE(launch_fused_desc_edit_bwd_bf16_w512_g4(p, nullptr)) << "ed=" << ed;
        launch_fused_desc_edit_bwd_fp32(
            d_ds,
            d_of,
            d_lcr,
            tk.f,
            ti.f,
            wc.f,
            wr.f,
            be.f,
            dp.f,
            dh.f,
            dl.f,
            f_to,
            f_st,
            f_gl,
            rsh,
            ed,
            kB,
            kW,
            nullptr
        );
        cuda_check(cudaDeviceSynchronize(), "scorer_bwd_g4");
        vbf gt = d_to.get(), gs = d_st.get(), gg = d_gl.get(), gtu;
        vf rt = f_to.get(), rs = f_st.get(), rg = f_gl.get(), sgv_full = sg.get(), sgv = sgv_full,
           rsgv = rsg.get(), rtu;
        const std::vector<u8> gf8 = d_f8.get();
        const u32 am_u32 = d_am.get()[0U];
        for (int b = 0; b < kB; ++b) {
            const bool msk = (lcr[sz(b)] == 0U), zr = msk || (b == 19);
            const sz tbo = sz(b) * tr, sbo = sz(b) * sz(kS * kW), gbo = sz(b) * sz(kW);
            for (sz i = 0U; zr && i < tr; ++i) {
                ASSERT_TRUE(ed ? (gf8[tbo + i] == 0U) : (__bfloat162float(gt[tbo + i]) == 0.0f));
                ASSERT_EQ(i < sz(kS * kW) ? __bfloat162float(gs[sbo + i]) : 0.0f, 0.0f);
                ASSERT_EQ(i < sz(kW) ? __bfloat162float(gg[gbo + i]) : 0.0f, 0.0f);
            }
            for (sz i = 0U; (!ed || !msk) && i < tr; ++i) {
                gtu.push_back(gt[tbo + i]);
                rtu.push_back(rt[tbo + i]);
            }
        }
        chk(gtu, rtu, {0.9995, 5e-3, 2e-2, 0.1}, "d_tile");
        chk(gs, rs, {0.9995, 5e-3, 2e-2, 0.1}, "d_seat");
        chk(gg, rg, {0.9995, 5e-3, 2e-2, 0.1}, "d_glob");
        for (sz i = sz(29 * kW); !ed && i < sgv.size(); ++i) {
            EXPECT_FLOAT_EQ(sgv[i], 0.0f);
        }
        sgv.resize(sz((ed ? 32 : 29) * kW));
        rsgv.resize(sgv.size());
        chk(sgv, rsgv, {0.9999, 5e-3, 0.0, 1.0}, "shared");
        if (ed) {
            const double rm =
                chk(dq_fp8<__nv_fp8_e5m2>(gf8, kSF8), rt, {0.995, 0.12, 0.0, 0.1}, "f8");
            const double amv = static_cast<double>(std::bit_cast<float>(am_u32));
            EXPECT_NEAR(amv, rm, 2e-2 * rm + 2e-2);
            zero_all(sg, d_am);
            d_to.put(vbf(tn, pois));
            d_st.put(vbf(sz(kB * kS * kW), pois));
            d_gl.put(vbf(sz(kB * kW), pois));
            d_f8.put(std::vector<u8>(tn, 0x3CU));
            p.fp8_only_dtile = true;
            ASSERT_TRUE(launch_fused_desc_edit_bwd_bf16_w512_g4(p, nullptr));
            cuda_check(cudaDeviceSynchronize(), "scorer_bwd_g4 fp8_only");
            EXPECT_EQ(d_f8.get(), gf8);
            EXPECT_EQ(d_st.get(), gs);
            EXPECT_EQ(d_gl.get(), gg);
            EXPECT_EQ(d_am.get()[0U], am_u32);
            chk(sg.get(), sgv_full, {0.999999, 1e-5, 1e-4, 1.0}, "fp8o_sg");
        }
    }
}

TEST(G4Wave3, DynamicAnchorKlCoefNoRecaptureParity) {
    constexpr sz kLu = 8U;
    const std::vector<u8> lca{1U, 4U, 6U, 8U, 3U, 5U, 7U, 2U}, cha{0U, 1U, 2U, 3U, 1U, 4U, 5U, 0U};
    std::vector<u32> ofa(kLu);
    u32 tota = 0U;
    std::mt19937_64 rng(0x3C03ULL);
    std::vector<__half> anca;
    for (sz b = 0U; b < kLu; ++b) {
        ofa[b] = tota;
        tota += lca[b];
        const double lse = std::log(std::exp(3.0) + static_cast<double>(lca[b] - 1U));
        for (u32 k = 0U; k < lca[b]; ++k) {
            anca.push_back(__float2half_rn(static_cast<float>((k ? 0.0 : 3.0) - lse)));
        }
    }
    const sz kMs = slot_idx(LossMetricSlot::Count), kKs = slot_idx(ExactKlStatSlot::Count);
    Buf<float> lg(make_rand(rng, tota, -1.2f, 1.2f)), vl(make_rand(rng, kLu * 4U, -0.8f, 0.8f)),
        tg(vf{1.5f, 0.5f, -0.5f, -1.5f, 1.5f, 0.5f, -0.5f, -1.5f}),
        ol(make_rand(rng, kLu, -2.5f, -0.5f)), ov(kLu), ad(make_rand(rng, kLu, -1.0f, 1.0f)),
        dlv(tota), dld(tota), ddv(kLu * 4U), mv(kMs), md(kMs), ev(kKs), ed(kKs), dkl(1U);
    Buf<u32> of(ofa), ar(1U);
    Buf<u8> lc(lca), ch(cha);
    Buf<__half> an(anca);
    const int nt = static_cast<int>(tota);
    auto run_l = [&](float vc, const float* dp, float* dlo, float* mo, float* eo) {
        auto* fn = launch_ppo_or_bc_loss_bwd;
        call_fn(fn, {lg,      vl,      of,    lc,    ch,   tg,   ol,    ov,      dlo, ddv,   mo,
                     ar,      8,       nt,    false, 0.2f, 0.5f, 0.01f, nullptr, 4,   12.0f, ad,
                     nullptr, nullptr, false, false, an,   vc,   eo,    dp,      0U});
    };
    std::array<float, 3> kCf{0.05f, 0.01f, 0.0f}, tl{};
    vf g05;
    double mdg = 0.0;
    for (sz i = 0U; i < 3U; ++i) {
        dkl.put(vf{kCf[i]});
        run_l(kCf[i], nullptr, dlv, mv, ev);
        run_l(99.0f, dkl, dld, md, ed);
        cuda_check(cudaDeviceSynchronize(), "dyn_kl");
        const vf gv = dlv.get(), gd = dld.get(), m0 = mv.get(), m1 = md.get(), e0 = ev.get(),
                 e1 = ed.get();
        EXPECT_TRUE(m1 == m0 && e1 == e0);
        for (sz j = 0U; j < gd.size(); ++j) {
            EXPECT_FLOAT_EQ(gd[j], gv[j]);
            mdg = (i == 2U) ? std::max(mdg, std::fabs(static_cast<double>(g05[j] - gd[j]))) : mdg;
        }
        tl[i] = m1[slot_idx(LossMetricSlot::TotalLoss)];
        EXPECT_GT(e1[slot_idx(ExactKlStatSlot::Sum)], 0.5f);
        g05 = (i == 0U) ? gd : g05;
    }
    EXPECT_TRUE(tl[0] > tl[1] && tl[1] > tl[2] && mdg > 1e-4);

    const ModelConfig cfg{128, 2, 4, 256, ScorerKind::Edit, 4, true, true};
    PolicyParams params(cfg);
    init_policy_seeded(params, 0x3C33ULL);
    params.sync_bf16_and_derived();
    PolicyOptimState optim(params);
    PolicyTrainer tr(16U * 1024U * 1024U, true);
    GraphedMinibatchTrainer mb(cfg, 16, 256, true);
    const SynthBatch sb(rng, 16, 8, true);
    cuda_check(cudaDeviceSynchronize(), "setup");
    PpoConfig ppo{0.2f, 0.5f, 0.0f};
    const OptimizerConfig opt{1e-4f, 0.9f, 0.999f, 1e-8f, 0.0f};
    const auto* pm = sb.h_perm.data();
    const auto* hl = sb.h_lc.data();
    auto ep = &GraphedMinibatchTrainer::run_epoch_bf16;
    std::array<GraphedMinibatchTrainer::EpochStats, 3> st{};
    for (sz i = 0U; i < 3U; ++i) {
        ppo.anchor_kl_coef = kCf[i];
        st[i] = call_m(mb, ep, {params, optim, tr, sb.arch, pm, 16, ppo, opt, nullptr, hl, false});
        const auto& s = st[i];
        EXPECT_TRUE(
            s.nonfinite_skips == 0U && s.opt_step == static_cast<u32>(i + 1U) &&
            std::isfinite(s.policy_loss) && std::isfinite(s.value_loss) && s.exact_anchor_kl > 0.1
        );
    }
    const double g0 = st[0].grad_norm_actor_mean, g1 = st[1].grad_norm_actor_mean;
    EXPECT_TRUE(g0 > 1e-4 && g1 > 0.0 && g1 < g0 * 0.5 && st[2].grad_norm_actor_mean == 0.0);
    const auto& fsc = mb.fp8_scales();
    u32 hc0 = 0U, hc1 = 0U, frz = 1U;
    vf sc0(sz(fsc.total_slots)), sc1(sz(fsc.total_slots));
    cpy(&hc0, fsc.hist_cursor, 4U, cudaMemcpyDeviceToHost);
    cpy(sc0.data(), fsc.scale, sc0.size() * 4U, cudaMemcpyDeviceToHost);
    PolicyOptimState ao(params);
    const PpoConfig bp{0.2f, 0.5f, 0.0f, true, true};
    cpy(fsc.freeze_flag, &frz, 4U, cudaMemcpyHostToDevice);
    const auto sb0 = call_m(mb, ep, {params, ao, tr, sb.arch, pm, 16, bp, opt, nullptr, hl, false});
    cpy(&hc1, fsc.hist_cursor, 4U, cudaMemcpyDeviceToHost);
    cpy(sc1.data(), fsc.scale, sc1.size() * 4U, cudaMemcpyDeviceToHost);
    EXPECT_TRUE(sb0.opt_step == 1U && optim.download_step() == 3U && hc1 == hc0 && sc1 == sc0);
}

TEST(G4Wave3, PingPongEncoderBackwardFiniteAndParity) {
    const ModelConfig cfg{512, 4, 8, 1408, ScorerKind::Edit, 4, true, true};
    std::mt19937_64 rng(0x3C04ULL);
    constexpr int kB = 16, kLc = 8, kN = kB * kLc, kCap = 256;
    const SynthBatch s(rng, kB, kLc, false);
    PolicyParams p(cfg);
    init_policy_seeded(p, 0x3C44ULL);
    const vf qi = make_rand(rng, sz((cfg.depth + 1) * cfg.width), -0.02f, 0.02f);
    cpy(p.fp32(p.ids().attn_res_q), qi.data(), qi.size() * 4U, cudaMemcpyHostToDevice);
    p.sync_bf16_and_derived();
    p.sync_fp32_derived();
    PolicyOptimState o(p);
    PolicyTrainWorkspace w(cfg, kB, kCap, true, true);
    PolicyTrainer tr(32U * 1024U * 1024U, true);
    tr.prepare_bf16(cfg, kB, kN, nullptr, false);
    const PpoConfig ppo{0.2f, 0.5f, 0.01f};
    auto fb = &PolicyTrainer::forward_backward_bf16;
    auto run_bf = [&](bool zg) {
        call_m(tr, fb, {p,    o,  w,  s.tb, s.desc,  s.off,   s.lc,    s.ch,    s.tgt, s.olp,
                        s.ov, kB, kN, ppo,  nullptr, nullptr, nullptr, nullptr, zg,    nullptr});
    };
    auto get_g = [&]() {
        vf g(p.padded_numel());
        cpy(g.data(), o.grad_base(), g.size() * 4U, cudaMemcpyDeviceToHost);
        return g;
    };
    auto a = std::tie(p, o, w, s.tf, s.desc, s.off, s.lc, s.ch, s.tgt, s.olp, s.ov, kB, kN, ppo);
    std::apply(
        [&](auto&... x) {
            tr.forward_backward_fp32(x..., nullptr);
        },
        a
    );
    const auto mf32 = PolicyTrainer::download_metrics(w, nullptr);
    const vf gf32 = get_g();
    launch_fp8_init_delayed_scales(w.fp8_scales, nullptr);
    for (int i = 0; i < 4; ++i) {
        run_bf(true);
    }
    const u32 freeze = 1U;
    cpy(w.fp8_scales.freeze_flag, &freeze, sizeof(u32), cudaMemcpyHostToDevice);
    run_bf(true);
    const auto mf8 = PolicyTrainer::download_metrics(w, nullptr);
    const vf gf8 = get_g();
    w.overwrite_enc_dw_on_c0 = true;
    o.zero_non_enc_dw_grads_async(p, nullptr);
    run_bf(false);
    const vf gow = get_g();

    EXPECT_TRUE(std::isfinite(mf8.loss) && std::fabs(mf8.loss - mf32.loss) < 0.08f);
    chk(gf8, gf32, {0.98, 0.25, 0.0, 0.1}, "all_grads");
    chk(gow, gf8, {0.999, 5e-2, 0.0, 0.1}, "ow_grads");
    for (const auto& sp : p.specs()) {
        const float *r0 = gf32.data() + sp.offset_elems, *e0 = gf8.data() + sp.offset_elems;
        const double r2 = std::inner_product(r0, r0 + sp.numel, r0, 0.0);
        const double e2 = std::inner_product(e0, e0 + sp.numel, e0, 0.0);
        const double dt = std::inner_product(r0, r0 + sp.numel, e0, 0.0);
        EXPECT_TRUE(std::isfinite(e2) && (r2 <= 1e-4 || dt / std::sqrt(r2 * e2) > 0.95)) << sp.name;
    }
}

}  // namespace
