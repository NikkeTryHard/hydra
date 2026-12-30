#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <initializer_list>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/config.hpp"
#include "hydra3/v71/kernels.cuh"
#include "hydra3/v71/model.hpp"
#include "hydra3/v71/trainer.hpp"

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
using Vz = std::vector<std::size_t>;
using Fn = std::function<double()>;

std::mt19937_64 g_rng(0x71C0FFEE2026ULL);
int g_failures = 0;
constexpr float kOpEps = 1.0e-3F, kE2eEps = 2.0e-3F;
constexpr double kRelTol = 1.0e-3, kCosTol = 0.9999;

std::size_t sz(int n) noexcept {
    return static_cast<std::size_t>(n);
}

double D(float x) noexcept {
    return static_cast<double>(x);
}

void sync_gpu() {
    cuda_check(cudaDeviceSynchronize(), "gc71 sync");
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

double dot_dev(const float* dy, const Vf& hdy) {
    const Vf y = d2h(dy, hdy.size());
    double s = 0.0;
    for (std::size_t i = 0; i < y.size(); ++i) {
        s += D(y[i]) * D(hdy[i]);
    }
    return s;
}

std::pair<Vf, std::vector<i8>> make_tok_desc(int B, int tot, int cap, int tw) {
    Vf htok = mrand(sz(B * kTokenCount * tw), -0.35F, 0.35F);
    for (int i = 0; i < B * kTileFaces; ++i) {
        const int b = i / kTileFaces, t = i % kTileFaces;
        htok[sz((b * kTokenCount + t) * tw)] = static_cast<float>((b + t) % 5);
        htok[sz((b * kTokenCount + t) * tw + 1)] = static_cast<float>((b + t) & 1);
    }
    std::vector<i8> hd(sz(cap * kActionWidth), -1);
    for (int r = 0; r < tot; ++r) {
        i8* d = hd.data() + sz(r * kActionWidth);
        d[0] = static_cast<i8>(r);
        d[1] = static_cast<i8>(r % kActionKindCount);
        d[2] = static_cast<i8>((r % 5 == 4) ? -1 : (r % 4));
        d[3] = static_cast<i8>((r == 0) ? -1 : ((r * 3) % kTileFaces));
        d[4] = static_cast<i8>(r & 1);
        d[7] = static_cast<i8>((r * 5) % kTileFaces);
    }
    return {htok, hd};
}

void fd_check(const char* nm, float* x, const Vf& got, const Vz& idx, const Fn& ev, float eps) {
    double mrel = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (std::size_t pos : idx) {
        float orig = 0.0F;
        cuda_check(cudaMemcpy(&orig, x + pos, sizeof(float), cudaMemcpyDeviceToHost), "fdr");
        const float xp = orig + eps, xm = orig - eps;
        cuda_check(cudaMemcpy(x + pos, &xp, sizeof(float), cudaMemcpyHostToDevice), "fd+");
        const double lp = ev();
        cuda_check(cudaMemcpy(x + pos, &xm, sizeof(float), cudaMemcpyHostToDevice), "fd-");
        const double lm = ev();
        cuda_check(cudaMemcpy(x + pos, &orig, sizeof(float), cudaMemcpyHostToDevice), "fd0");
        const double r = (lp - lm) / (D(xp) - D(xm)), g = D(got[pos]);
        const double rel = std::fabs(g - r) / (1.0 + std::fabs(r));
        mrel = std::isfinite(rel) ? std::max(mrel, rel) : 1.0e9;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    const double cs = (ng > 1.0e-18 && nr > 1.0e-18)
        ? (dot / std::sqrt(ng * nr))
        : ((ng <= 1.0e-18 && nr <= 1.0e-18) ? 1.0 : 0.0);
    const bool ok = (mrel < kRelTol) && (cs > kCosTol);
    const char* st = ok ? "PASS" : "FAIL";
    std::printf("  [%s] %-20s n=%2zu rel=%.2e cos=%.6f\n", st, nm, idx.size(), mrel, cs);
    if (!ok) {
        ++g_failures;
    }
}

struct Slice {
    int rows = 0, st = 0, co = 0, sw = 0;
};

void chk(const char* nm, float* x, const Df& dg, const Fn& ev, Slice sl = {}, float eps = kOpEps) {
    const Vf got = d2h<float>(dg, dg.n);
    Vz pool;
    if (sl.rows > 0) {
        for (int r = 0; r < sl.rows; ++r) {
            for (int c = 0; c < sl.sw; ++c) {
                pool.push_back(sz(r * sl.st + sl.co + c));
            }
        }
    } else {
        pool.resize(got.size());
        std::iota(pool.begin(), pool.end(), std::size_t{0U});
    }
    Vz idx = pool;
    if (pool.size() > 12U) {
        std::size_t best = pool[0];
        float bv = -1.0F;
        for (std::size_t p : pool) {
            if (std::fabs(got[p]) > bv) {
                bv = std::fabs(got[p]);
                best = p;
            }
        }
        idx = {best};
        std::uniform_int_distribution<std::size_t> dist(0U, pool.size() - 1U);
        while (idx.size() < 12U) {
            const std::size_t cand = pool[dist(g_rng)];
            if (std::find(idx.begin(), idx.end(), cand) == idx.end()) {
                idx.push_back(cand);
            }
        }
    }
    fd_check(nm, x, got, idx, ev, eps);
}

void gc_rmsnorm() {
    std::printf("1. RMSNorm (weighted + param-free)\n");
    constexpr int kR = 4, kW = 64;
    const Vf hdy = mrand(sz(kR * kW), -0.8F, 0.8F);
    Df x = rnd(hdy.size(), -0.9F, 0.9F), g = rnd(sz(kW), 0.5F, 1.5F);
    Df y(x.n), rst(sz(kR)), dy(hdy), dx(x.n), dg(g.n);
    const RmsNormConfig c{kR, kW, 1.0e-6F, false};
    const float* gp = g;
    auto ev = [&]() {
        launch_v71_rmsnorm_fwd(c, {x, gp, y, rst}, nullptr);
        sync_gpu();
        return dot_dev(y, hdy);
    };
    (void)ev();
    launch_v71_rmsnorm_bwd(c, {x, g, rst, dy, dx, dg}, nullptr);
    sync_gpu();
    chk("rmsnorm.w.dx", x, dx, ev);
    chk("rmsnorm.w.dgamma", g, dg, ev);
    gp = nullptr;
    (void)ev();
    launch_v71_rmsnorm_bwd(c, {x, nullptr, rst, dy, dx, nullptr}, nullptr);
    sync_gpu();
    chk("rmsnorm.pf.dx", x, dx, ev);
}

void gc_gelu_erff() {
    std::printf("2. Exact erff GELU (with bias)\n");
    constexpr int kR = 6, kW = 64;
    const Vf hdy = mrand(sz(kR * kW), -0.8F, 0.8F);
    Df x = rnd(hdy.size(), -2.0F, 2.0F), b = rnd(sz(kW), -0.5F, 0.5F);
    Df y(x.n), pre(x.n), dy(hdy), dx(x.n), db(b.n);
    const GeluErffConfig c{kR, kW, true};
    auto ev = [&]() {
        launch_v71_gelu_erff_fwd(c, {x, b, y, pre, nullptr, nullptr}, nullptr);
        sync_gpu();
        return dot_dev(y, hdy);
    };
    (void)ev();
    launch_v71_gelu_erff_bwd(c, {pre, nullptr, dx, pre, dy, db}, nullptr);
    sync_gpu();
    chk("gelu.dx", x, dx, ev);
    chk("gelu.dbias", b, db, ev);
}

void gc_qk_rmsnorm() {
    std::printf("3. QK-RMSNorm\n");
    constexpr int kR = 4, kH = 4, kHd = 16, kW = kH * kHd, kS = 4 * kW;
    const Vf hdq = mrand(sz(kR * kW), -0.7F, 0.7F), hdk = mrand(sz(kR * kW), -0.7F, 0.7F);
    Df qgkv = rnd(sz(kR * kS), -0.9F, 0.9F), qg = rnd(sz(kW), 0.5F, 1.5F);
    Df kg = rnd(sz(kW), 0.5F, 1.5F), qn(hdq.size()), kn(hdk.size()), qr(sz(kR * kH));
    Df kr(sz(kR * kH)), dqn(hdq), dkn(hdk), dg(qgkv.n), dqg(qg.n), dkg(kg.n);
    const QkRmsNormConfig c{kR, kH, kHd, kS, 1.0e-6F};
    auto ev = [&]() {
        launch_v71_qk_rmsnorm_fwd(c, {qgkv, qg, kg, qn, kn, qr, kr}, nullptr);
        sync_gpu();
        return dot_dev(qn, hdq) + dot_dev(kn, hdk);
    };
    (void)ev();
    launch_v71_qk_rmsnorm_bwd(c, {qgkv, qg, kg, qr, kr, dqn, dkn, dg, dqg, dkg}, nullptr);
    sync_gpu();
    chk("qk_rmsnorm.dQ", qgkv, dg, ev, {kR, kS, 0, kW});
    chk("qk_rmsnorm.dK", qgkv, dg, ev, {kR, kS, 2 * kW, kW});
    chk("qk_rmsnorm.dq_gamma", qg, dqg, ev);
    chk("qk_rmsnorm.dk_gamma", kg, dkg, ev);
}

void gc_attn_g1() {
    std::printf("4. Flash SDPA + Elementwise G1\n");
    constexpr int kB = 1, kT = 39, kH = 4, kHd = 16, kW = kH * kHd;
    const Vf hdo = mrand(sz(kB * kT * kW));
    Df q = rnd(hdo.size()), k = rnd(hdo.size()), qgkv = rnd(sz(kB * kT * 4 * kW), -0.7F, 0.7F);
    Df out(q.n), lse(sz(kB * kH * kT)), raw(q.n), dout(hdo), dq(q.n), dk(k.n), dg(qgkv.n);
    const AttnG1Config c{kB, kT, kH, kHd, false};
    auto ev = [&]() {
        launch_v71_attn_g1_fwd(c, {q, k, qgkv, out, lse, raw, nullptr}, nullptr);
        sync_gpu();
        return dot_dev(out, hdo);
    };
    (void)ev();
    launch_v71_attn_g1_bwd(c, {q, k, qgkv, raw, lse, dout, dq, dk, dg}, nullptr);
    sync_gpu();
    chk("attn_g1.dq_norm", q, dq, ev);
    chk("attn_g1.dk_norm", k, dk, ev);
    chk("attn_g1.dG", qgkv, dg, ev, {kB * kT, 4 * kW, kW, kW});
    chk("attn_g1.dV", qgkv, dg, ev, {kB * kT, 4 * kW, 3 * kW, kW});
}

void gc_sublayer_attnres() {
    std::printf("5. 1-Pass FlashAttnRes + Exact-Pull Bwd (num_sources=5)\n");
    constexpr int kR = 4, kW = 64, kSrc = 5;
    const std::size_t re = sz(kR * kW);
    const Vf hdy = mrand(sz(kSrc) * re);
    Df v = rnd(sz(kSrc) * re, -0.8F, 0.8F), qa = rnd(sz(kSrc * kW), -0.4F, 0.4F);
    Df dya(hdy), out(re), aq(sz(kR * kSrc)), rq(sz(kR * kSrc)), dv(v.n), dq(qa.n);
    Vf hab(sz(kSrc * kR * kSrc), 0.0F), hrb(sz(kSrc * kR * kSrc), 0.0F);
    auto run = [&](bool sv) {
        double tot = 0.0;
        float *ap = sv ? aq.p() : nullptr, *rp = sv ? rq.p() : nullptr;
        for (int q = 0; q < kSrc; ++q) {
            const int ns = q + 1;
            const SublayerAttnResFwdViews fv{v, qa.p(sz(q * kW)), out, ap, rp};
            launch_v71_sublayer_attnres_fwd({kR, kW, ns, 0, 1.0e-6F}, fv, nullptr);
            sync_gpu();
            const Vf oh = d2h<float>(out, re);
            for (std::size_t i = 0; i < re; ++i) {
                tot += D(oh[i]) * D(hdy[sz(q) * re + i]);
            }
            if (sv) {
                const Vf ah = d2h<float>(aq, aq.n), rh = d2h<float>(rq, rq.n);
                for (int r = 0; r < kR; ++r) {
                    for (int s = 0; s < ns; ++s) {
                        hab[sz((q * kR + r) * kSrc + s)] = ah[sz(r * ns + s)];
                        hrb[sz((q * kR + r) * kSrc + s)] = rh[sz(r * ns + s)];
                    }
                }
            }
        }
        return tot;
    };
    (void)run(true);
    Df ab(hab), rb(hrb);
    const SublayerAttnResConfig pc{kR, kW, kSrc, kSrc, 1.0e-6F};
    for (int s = 0; s < kSrc; ++s) {
        const SublayerAttnResBwdViews pv{v, qa, dya, ab, rb, dv, dq, s, kSrc, false};
        launch_v71_sublayer_attnres_pull_bwd(pc, pv, nullptr);
    }
    sync_gpu();
    auto ev = [&]() {
        return run(false);
    };
    chk("attnres.pull.dv", v, dv, ev);
    chk("attnres.pull.dq", qa, dq, ev);
}

void gc_scorer_and_softcap() {
    std::printf("6. Cleaned Edit Scorer + Soft-Cap C=18\n");
    constexpr int kB = 2, kTot = 9, kCap = 12, kW = 32;
    const auto [htok, hdesc] = make_tok_desc(kB, kTot, kCap, kTokenWidth);
    const Vf hde = mrand(sz(kCap * 6 * kW), -0.4F, 0.4F);
    const Vf hdd = mrand(sz(kCap * 4 * kW), -0.4F, 0.4F);
    Df tok(htok), enc = rnd(sz(kB * kTokenCount * kW)), kind = rnd(sz(kActionKindCount * kW));
    Df nt = rnd(sz(kW)), ein(hde.size()), din(hdd.size()), dein(hde), ddin(hdd);
    Df denc(enc.n), dkind(kind.n), dnt(nt.n);
    Dev<i8> desc(hdesc);
    Dev<u32> off{0U, 4U};
    Dev<u8> lc{4U, 5U};
    const ScorerEditV71Config ec{kB, kTot, kCap, kW, kTokenWidth, 18.0F, 1.0e-6F};
    const ScorerEditV71FwdViews efv{tok, enc, desc, off, lc, kind, nt, ein, din};
    const ScorerEditV71BwdViews ebv{tok, enc, desc, off, lc, dein, ddin, denc, dkind, dnt};
    auto ev_ed = [&]() {
        launch_v71_scorer_edit_gather_fwd(ec, efv, nullptr);
        sync_gpu();
        return dot_dev(ein, hde) + dot_dev(din, hdd);
    };
    (void)ev_ed();
    launch_v71_scorer_edit_gather_bwd(ec, ebv, nullptr);
    sync_gpu();
    chk("scorer.d_enc_h", enc, denc, ev_ed);
    chk("scorer.d_kind_emb", kind, dkind, ev_ed);
    chk("scorer.d_null_tile", nt, dnt, ev_ed);

    const Vf hdlog = mrand(sz(kCap));
    Df h1 = rnd(sz(kCap * 64), -0.9F, 0.9F), w3 = rnd(64U, -2.5F, 2.5F);
    Df rst(sz(kCap)), zr(sz(kCap)), lg(sz(kCap)), dlg(hdlog), dh1(h1.n), dw3(w3.n);
    const SoftCapConfig sc{kTot, kCap, 64, 18.0F, 1.0e-6F};
    auto ev_sc = [&]() {
        launch_v71_scorer_dot_softcap_fwd(sc, {h1, w3, rst, zr, lg}, nullptr);
        sync_gpu();
        return dot_dev(lg, hdlog);
    };
    (void)ev_sc();
    launch_v71_scorer_dot_softcap_bwd(sc, {h1, w3, rst, zr, dlg, dh1, dw3}, nullptr);
    sync_gpu();
    chk("softcap.dh1", h1, dh1, ev_sc);
    chk("softcap.dw3", w3, dw3, ev_sc);
}

void gc_pma_simba_hlgauss() {
    std::printf("7. PMA-4 + FP32 SimBaV2 + Weighted HL-Gauss\n");
    constexpr int kB = 2, kT = 39, kS = 4, kH = 4, kHd = 16, kW = kH * kHd;
    const Vf hdp = mrand(sz(kB * kS * kW), -0.5F, 0.5F), hsdo = mrand(sz(kB * kW));
    Df sq = rnd(sz(kS * kW)), kp = rnd(sz(kB * kT * kW)), vp = rnd(sz(kB * kT * kW));
    Df pool(hdp.size()), prob(sz(kB * kH * kS * kT)), dp(hdp), dsq(sq.n), dk(kp.n), dv(vp.n);
    const Pma4Config pc{kB, kT, kS, kH, kHd};
    auto ev_pma = [&]() {
        launch_v71_pma4_fwd(pc, {sq, kp, vp, pool, prob}, nullptr);
        sync_gpu();
        return dot_dev(pool, hdp);
    };
    (void)ev_pma();
    launch_v71_pma4_bwd(pc, {sq, kp, vp, prob, dp, dsq, dk, dv}, nullptr);
    sync_gpu();
    chk("pma4.d_seed_q", sq, dsq, ev_pma);
    chk("pma4.d_k_proj", kp, dk, ev_pma);
    chk("pma4.d_v_proj", vp, dv, ev_pma);

    Df sx = rnd(hsdo.size(), -0.8F, 0.8F), sr = rnd(hsdo.size(), -0.8F, 0.8F);
    Vf hsa = mrand(sz(kW), 0.15F, 0.85F);
    for (std::size_t i = 0U; i < hsa.size(); i += 2U) {
        hsa[i] = -hsa[i];
    }
    Df sa(hsa), so(sx.n), sinv(sz(kB)), sdo(hsdo);
    Df sdx(sx.n), sdr(sr.n), sda(sa.n);
    const SimBaV2V71Config sc{kB, kW, 1.0e-6F};
    auto ev_sb = [&]() {
        launch_v71_simbav2_fwd(sc, {sx, sr, sa, so, sinv}, nullptr);
        sync_gpu();
        return dot_dev(so, hsdo);
    };
    (void)ev_sb();
    launch_v71_simbav2_bwd(sc, {sx, sr, sa, sinv, sdo, sdx, sdr, sda}, nullptr);
    sync_gpu();
    chk("simbav2.dx_in", sx, sdx, ev_sb);
    chk("simbav2.dresidual", sr, sdr, ev_sb);
    chk("simbav2.dalpha", sa, sda, ev_sb);

    Df hz = rnd(sz(4 * 21), -1.2F, 1.2F), ht{-0.6F, 0.1F, 0.5F, -0.2F};
    Df hw{0.5F, 0.0F, 1.7F, 2.3F}, hdz(hz.n), hl(1U);
    const HlGaussV71Config hc{4, 21, -1.0F, 1.0F, 0.075F, 1.25F};
    launch_v71_hl_gauss_loss_bwd(hc, {hz, ht, hw, hdz, hl, nullptr}, nullptr);
    sync_gpu();
    auto ev_hl = [&]() {
        hl.b.zero_async(nullptr);
        launch_v71_hl_gauss_loss_bwd(hc, {hz, ht, hw, nullptr, hl, nullptr}, nullptr);
        sync_gpu();
        return D(d2h<float>(hl, 1U)[0]);
    };
    chk("hl_gauss.d_logits", hz, hdz, ev_hl);
}

void gc_belief_heads() {
    std::printf("8. Separate-Bilinear MEAN-Reduced Belief Heads (B1/B2a/B2b)\n");
    constexpr int kB = 3, kR = 16;
    std::vector<u8> ht1(sz(kB * 34), 0U);
    for (std::size_t i = 0; i < ht1.size(); ++i) {
        ht1[i] = (i % 9U == 0U) ? 255U : static_cast<u8>(i % 4U);
    }
    Df b1t = rnd(sz(kB * 34 * kR)), b1s = rnd(sz(kB * 4 * kR)), b1b = rnd(4U, -0.3F, 0.3F);
    Df b2t = rnd(sz(kB * 34 * kR)), b2s = rnd(sz(kB * 3 * kR)), b2b{0.12F};
    Df b1z(sz(kB * 34 * 4)), b2z(sz(kB * 3 * 34)), b2az = rnd(sz(kB * 3), -1.0F, 1.0F);
    Dev<u8> t1(ht1), t2a{1U, 0U, 255U, 1U, 1U, 0U, 0U, 1U, 1U};
    Dev<u64> wm{0x55ULL, 0xAAULL, 0x11ULL, 0x123ULL, 0x456ULL, 0xFFULL, 0x0FULL, 0x77ULL, 0x99ULL};
    Df dz1(b1z.n), dza(b2az.n), dz2(b2z.n), ls(3U);
    Df dt1(b1t.n), ds1(b1s.n), db1(4U), dt2(b2t.n), ds2(b2s.n), db2(1U);
    const BeliefV71Config bc{kB, kR, 1.0F, 1.0F, 1.0F, 0.0F, 0.0F, 21, 4};
    const BeliefV71FwdViews fv{b1t, b1s, b1b, b2t, b2s, b2b, b1z, b2z};
    const BeliefV71BwdViews bv{b1t, b1s, b2t, b2s, dz1, dz2, dt1, ds1, db1, dt2, ds2, db2};
    BeliefV71LossViews lv{b1z, t1, b2az, t2a, b2z, wm, nullptr, dz1, dza, dz2, ls};
    launch_v71_belief_bilinear_fwd(bc, fv, nullptr);
    launch_v71_belief_loss_bwd(bc, lv, nullptr);
    launch_v71_belief_bilinear_bwd(bc, bv, nullptr);
    sync_gpu();
    lv.db1_logits = lv.db2a_logits = lv.db2b_logits = nullptr;
    auto ev_idx = [&](std::size_t idx) {
        return [&, idx]() {
            launch_v71_belief_bilinear_fwd(bc, fv, nullptr);
            launch_v71_belief_loss_bwd(bc, lv, nullptr);
            sync_gpu();
            return D(d2h<float>(ls, 3U)[idx]);
        };
    };
    chk("belief.db1_tile", b1t, dt1, ev_idx(0U), {}, 1.0e-2F);
    chk("belief.db1_seat", b1s, ds1, ev_idx(0U), {}, 5.0e-3F);
    chk("belief.db1_bias", b1b, db1, ev_idx(0U));
    chk("belief.db2a_logits", b2az, dza, ev_idx(1U));
    chk("belief.db2b_tile", b2t, dt2, ev_idx(2U), {}, 1.0e-2F);
    chk("belief.db2b_seat", b2s, ds2, ev_idx(2U), {}, 5.0e-3F);
    chk("belief.db2b_bias", b2b, db2, ev_idx(2U));
}

void gc_end_to_end(bool priv_c) {
    std::printf("9%c. End-to-End v71_tiny_test(priv=%d)\n", priv_c ? 'b' : 'a', priv_c ? 1 : 0);
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test(priv_c);
    constexpr int kB = 2, kTot = 11, kCap = 14;
    const auto [htok, hdesc] = make_tok_desc(kB, kTot, kCap, cfg.token_width);
    Vf hdl = mrand(sz(kCap), -0.3F, 0.3F);
    std::fill(hdl.begin() + kTot, hdl.end(), 0.0F);
    const Vf hdv4 = mrand(sz(kB * 4), -0.3F, 0.3F), hdvhl = mrand(sz(kB * 21), -0.25F, 0.25F);
    const Vf hdb1 = mrand(sz(kB * 34 * 4), -0.15F, 0.15F), hdb2a = mrand(sz(kB * 3), -0.25F, 0.25F);
    const Vf hdb2b = mrand(sz(kB * 3 * 34), -0.15F, 0.15F);
    const Vf hdb3h = mrand(sz(kB * 21), -0.2F, 0.2F), hdb3c = mrand(sz(kB * 4), -0.25F, 0.25F);
    Df tok(htok), priv = rnd(sz(kB * cfg.priv_feat_dim), -0.4F, 0.4F);
    Dev<i8> desc(hdesc);
    Dev<u32> off{0U, 5U};
    Dev<u8> lc{5U, 6U};
    Df dlog(hdl), dv4(hdv4), dvhl(hdvhl), db1(hdb1), db2a(hdb2a), db2b(hdb2b), db3h(hdb3h);
    Df db3c(hdb3c);
    V71PolicyParams p(cfg, PrecisionMode::Fp32);
    p.init_seeded(priv_c ? 9002ULL : 9001ULL, nullptr);
    const auto& ids = p.ids();
    auto fill = [&](int id, float s) {
        h2d(p.f32_ptr(id), mrand(p.specs()[sz(id)].numel, -s, s));
    };
    fill(ids.attnres_q, 0.25F);
    if (priv_c) {
        fill(ids.priv_proj_w, 0.2F);
        fill(ids.priv_delta_w, 0.2F);
    }
    V71ForwardInputs in{tok, nullptr, nullptr, nullptr, priv, kB, 0, 0};
    V71BackwardGrads gr{};
    gr.d_value_4c = dv4;
    gr.d_value_hl = dvhl;
    gr.zero_grad_first = true;
    if (!priv_c) {
        in = {tok, desc, off, lc, nullptr, kB, kTot, kCap};
        gr = {dlog, dv4, dvhl, db1, db2a, db2b, db3h, db3c, false, true};
    }
    V71TrainWorkspace ws(cfg, kB, kCap, PrecisionMode::Fp32);
    V71OptimState opt(p);
    V71PolicyTrainer tr;
    tr.forward(p, ws, in, nullptr);
    tr.backward(p, ws, opt, in, gr, nullptr);
    sync_gpu();
    const Vf got_all = d2h(opt.grad_base(), p.total_numel());
    auto ev = [&]() {
        tr.forward(p, ws, in, nullptr);
        sync_gpu();
        double tot = dot_dev(ws.value_4c, hdv4) + dot_dev(ws.value_hl, hdvhl);
        if (!priv_c) {
            tot += dot_dev(ws.logits, hdl) + dot_dev(ws.b1_logits, hdb1) +
                dot_dev(ws.b2a_logits, hdb2a) + dot_dev(ws.b2b_logits, hdb2b) +
                dot_dev(ws.b3_hl_logits, hdb3h) + dot_dev(ws.b3_cls_logits, hdb3c);
        }
        return tot;
    };
    Vz samp;
    for (const auto& sp : p.specs()) {
        std::size_t best = sp.offset_elems;
        float bv = -1.0F;
        for (std::size_t k = 0; k < sp.numel; ++k) {
            if (std::fabs(got_all[sp.offset_elems + k]) > bv) {
                bv = std::fabs(got_all[sp.offset_elems + k]);
                best = sp.offset_elems + k;
            }
        }
        samp.push_back(best);
        if (sp.numel > 1U && sp.offset_elems + sp.numel / 2U != best) {
            samp.push_back(sp.offset_elems + sp.numel / 2U);
        }
    }
    const char* tg = priv_c ? "e2e.priv_critic.all" : "e2e.actor_belief.all";
    fd_check(tg, p.f32_base(), got_all, samp, ev, kE2eEps);
}

}  // namespace

int main() {
    try {
        gc_rmsnorm();
        gc_gelu_erff();
        gc_qk_rmsnorm();
        gc_attn_g1();
        gc_sublayer_attnres();
        gc_scorer_and_softcap();
        gc_pma_simba_hlgauss();
        gc_belief_heads();
        gc_end_to_end(false);
        gc_end_to_end(true);
        std::printf("%s: gradcheck_v71 (%d fails)\n", g_failures == 0 ? "OK" : "FAIL", g_failures);
        return (g_failures == 0) ? 0 : 1;
    } catch (const std::exception& ex) {
        std::printf("EXCEPTION: %s\n", ex.what());
        return 1;
    }
}
