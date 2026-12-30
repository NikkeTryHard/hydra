#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "hydra3/v71/vrpo_trainer.hpp"

namespace hydra3::v71::test_p5_detail {
template <typename T>
struct DBuf {
    hydra3::GpuArena a;
    T* p = nullptr;

    explicit DBuf(std::size_t cnt) : a(cnt * sizeof(T)), p(a.at<T>(0U)) {
        a.zero_async(nullptr);
    }

    explicit DBuf(const std::vector<T>& h) : a(h.size() * sizeof(T)), p(a.at<T>(0U)) {
        hydra3::cuda_check(cudaMemcpy(p, h.data(), a.bytes(), cudaMemcpyHostToDevice), "h2d");
    }

    operator T*() const noexcept {
        return p;
    }

    std::vector<T> host() const {
        hydra3::cuda_check(cudaDeviceSynchronize(), "sync");
        std::vector<T> o(a.bytes() / sizeof(T));
        hydra3::cuda_check(cudaMemcpy(o.data(), p, a.bytes(), cudaMemcpyDeviceToHost), "d2h");
        return o;
    }
};
}  // namespace hydra3::v71::test_p5_detail

namespace {

using hydra3::v71::test_p5_detail::DBuf;
using namespace hydra3;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
namespace fs = std::filesystem;
using u8 = std::uint8_t;
using Vf = std::vector<float>;
using Vd = std::vector<double>;
using Vu8 = std::vector<u8>;
using Vu32 = std::vector<std::uint32_t>;
using Vi32 = std::vector<std::int32_t>;
constexpr std::nullptr_t N = nullptr;
constexpr float kLam = 12.0F;

template <typename T>
std::size_t sz(T n) noexcept {
    return static_cast<std::size_t>(n);
}

template <typename T>
float F(T x) noexcept {
    return static_cast<float>(x);
}

template <std::size_t K>
std::pair<std::array<double, K>, double> sm_lse(const std::array<double, K>& z) noexcept {
    const double m = *std::max_element(z.begin(), z.end());
    std::array<double, K> p{};
    double s = 0.0;
    for (std::size_t k = 0U; k < K; ++k) {
        s += (p[k] = std::exp(z[k] - m));
    }
    for (double& x : p) {
        x /= s;
    }
    return {p, m + std::log(std::max(s, 1.0e-300))};
}

void u2p4(float u, float lam, float* p4) noexcept {
    const float c = std::clamp(u, -15.0F * lam, 90.0F);
    p4[0] = (c >= 0.0F) ? (c / 90.0F) : 0.0F;
    p4[1] = 0.0F;
    p4[3] = (c < 0.0F) ? (-c / (15.0F * lam)) : 0.0F;
    p4[2] = 1.0F - p4[0] - p4[3];
}

std::array<double, 4> w_tilde4(double lam) noexcept {
    const double wb = (9.0 - lam) / 24.0;
    const double is = 1.0 / std::sqrt((lam * lam + 6.0 * lam + 33.0) / 192.0);
    return {(1.0 - wb) * is, (0.5 - wb) * is, -wb * is, (-lam / 6.0 - wb) * is};
}

struct VrpoIn {
    Vi32 hd, pr;
    Vu32 of;
    Vu8 lc, ch, rd, rk;
    Vf lp, qp;
};

struct PiklOut {
    Vu8 ch;
    Vf pl, pp, ev, kl;
};

std::array<Vf, 5> run_vrpo(const V71VrpoAdvConfig& cfg, const VrpoIn& in) {
    const DBuf hd(in.hd), pr(in.pr);
    const DBuf of(in.of);
    const DBuf lc(in.lc), ch(in.ch), rd(in.rd), rk(in.rk);
    const DBuf lp(in.lp), qp(in.qp);
    const std::size_t nd = sz(cfg.num_decs);
    DBuf<float> ve(nd), ad(nd), qt(nd), aw(nd), dg(sz(kVrpoDiagCount));
    const V71VrpoAdvViews vw{hd, pr, of, lc, ch, rd, N, lp, qp, N, rk, ve, ad, qt, aw, dg};
    launch_v71_vrpo_expected_sarsa_adv(cfg, vw);
    return {ve.host(), ad.host(), qt.host(), aw.host(), dg.host()};
}

TEST(V71Phase5, VrpoExpectedSarsaZeroBiasAndLowerVariance) {
    // 1A. Canonical {1..4} rank decode: raw Tenhou 10d and unit-SP-std w_tilde(lambda).
    const Vi32 h4{0, 1, 2, 3}, p4(4U, -1);
    const Vu32 o4{0U, 2U, 4U, 6U};
    const Vu8 l4(4U, 2U), c4{0U, 1U, 0U, 1U}, z4(4U, 0U), r4{1U, 2U, 3U, 4U};
    const Vf lp4(8U, -std::log(2.0F)), qp4(8U, 0.0F);
    const VrpoIn in4{h4, p4, o4, l4, c4, z4, r4, lp4, qp4};
    const auto rd_raw = run_vrpo({1, 4, 8, 1.0F, 0.95F, kLam, 0.0F, 1.0F, false}, in4);
    const auto rd_cen = run_vrpo({1, 4, 8, 1.0F, 0.95F, 9.0F, 0.0F, 1.0F, true}, in4);
    constexpr std::array<float, 4> w_raw{90.0F, 45.0F, 0.0F, -15.0F * kLam};
    const auto w_cen = w_tilde4(9.0);
    EXPECT_TRUE(rd_raw[1] == rd_raw[2] && rd_cen[1] == rd_cen[2]);
    for (int s = 0; s < 4; ++s) {
        EXPECT_NEAR(rd_raw[1][sz(s)], w_raw[sz(s)], 1.0e-4F);
        EXPECT_NEAR(rd_cen[1][sz(s)], F(w_cen[sz(s)]), 1.0e-5F);
    }
    // 1B. Analytical zero-bias + launch_v71_vrpo_recompute_v_exp under shifted actor logits.
    constexpr std::array<double, 6> z0{0.9, -0.4, 0.3, 1.2, -0.8, 0.1};
    constexpr std::array<double, 6> z1{-0.7, 1.1, -0.2, -0.5, 1.6, 0.4};
    constexpr std::array<double, 6> q0{-22.0, -7.0, 3.0, 14.0, 29.0, -11.0};
    constexpr std::array<double, 6> kRd{-11.0, -7.0, -2.0, 2.0, 7.0, 11.0};
    const auto pi0 = sm_lse(z0).first, pi1 = sm_lse(z1).first;
    Vf lp0(36U), lp1(36U), qp0(36U);
    for (int i = 0; i < 36; ++i) {
        lp0[sz(i)] = F(std::log(pi0[sz(i % 6)]));
        lp1[sz(i)] = F(z1[sz(i % 6)]);
        qp0[sz(i)] = F(q0[sz(i % 6)]);
    }
    const Vi32 h6{0, 1, 2, 3, 4, 5, -1, -1}, p6(6U, -1);
    const Vu32 o6{0U, 6U, 12U, 18U, 24U, 30U};
    const Vu8 l6(6U, 6U), c6{0U, 1U, 2U, 3U, 4U, 5U}, z6(6U, 0U), r8(8U, 3U);
    const VrpoIn in6{h6, p6, o6, l6, c6, z6, r8, lp0, qp0};
    const auto ub = run_vrpo({2, 6, 36, 1.0F, 0.95F, kLam, 0.0F, 0.0F, false}, in6);
    double sum_qv = 0.0, sum_a0 = 0.0, want_v1 = 0.0, mu = 0.0;
    for (int k = 0; k < 6; ++k) {
        sum_qv += pi0[sz(k)] * (q0[sz(k)] - double{ub[0][0]});
        sum_a0 += pi0[sz(k)] * double{ub[1][sz(k)]};
        want_v1 += pi1[sz(k)] * q0[sz(k)];
        mu += pi0[sz(k)] * kRd[sz(k)];
    }
    EXPECT_TRUE(std::fabs(sum_qv) < 1.0e-5 && std::fabs(sum_a0) < 1.0e-5);
    const DBuf d_o6(o6);
    const DBuf d_l6(l6);
    const DBuf d_lp1(lp1), d_qp0(qp0);
    DBuf<float> d_ve1(6U);
    launch_v71_vrpo_recompute_v_exp({6, 36}, {d_o6, d_l6, d_lp1, d_qp0, d_ve1});
    const Vf ve1 = d_ve1.host();
    EXPECT_TRUE(std::fabs(ve1[0] - ub[0][0]) > 1.0F && std::fabs(ve1[5] - F(want_v1)) < 1e-5F);
    EXPECT_NEAR(ve1[0], F(want_v1), 1.0e-5F);
    // 1C. 128 4-seat games: lc==1 skip, near-zero mean(A^Q), strictly lower variance vs V-only GAE.
    constexpr int kG = 128, kT = kG * 4, kS = 5, kD = kT * kS, kAct = kT * 4, kNc = kT * 25;
    Vi32 ih(sz(kT), -1), ip(sz(kD), -1);
    Vu32 io(sz(kD), 0U);
    Vu8 il(sz(kD), 1U), ic(sz(kD), 0U), ir(sz(kD), 0U), ik(sz(kT), 2U);
    Vf ilp, iqp, ov4(sz(kD) * 4U, 0.0F);
    std::mt19937_64 rng(0x7105ULL);
    const auto wc12 = w_tilde4(kLam);
    const auto u_cen = [&](double x) noexcept {
        return (x / 90.0) * (wc12[0] - wc12[2]) + wc12[2];
    };
    for (int t = 0; t < kT; ++t) {
        double v = 45.0;
        for (int s = 0; s < kS; ++s) {
            const int d = t * kS + s;
            io[sz(d)] = static_cast<std::uint32_t>(ilp.size());
            u2p4(F(v), kLam, &ov4[sz(d) * 4U]);
            if (s == 0) {
                ilp.push_back(0.0F);
                iqp.push_back(F(u_cen(v)));
                continue;
            }
            ip[sz(d)] = d - 1;
            il[sz(d)] = 6U;
            double acc = 0.0, u = static_cast<double>(rng() >> 11U) * 0x1.0p-53;
            int ch = 5;
            for (int k = 0; k < 6; ++k) {
                ch = (ch == 5 && u <= (acc += pi0[sz(k)])) ? k : ch;
                ilp.push_back(lp0[sz(k)]);
                iqp.push_back(F(u_cen(v + (kRd[sz(k)] - mu))));
            }
            ic[sz(d)] = static_cast<u8>(ch);
            v += (kRd[sz(ch)] - mu);
        }
        ih[sz(t)] = t * kS + (kS - 1);
        const double ru = static_cast<double>(rng() >> 11U) * 0x1.0p-53;
        ik[sz(t)] = (v >= 45.0) ? ((ru * 45.0 < v - 45.0) ? 1U : 2U) : ((ru * 45.0 < v) ? 2U : 3U);
    }
    const VrpoIn in{ih, ip, io, il, ic, ir, ik, ilp, iqp};
    const auto vr = run_vrpo({kG, kD, kNc, 1.0F, 0.95F, kLam, 0.0F, 1.0F, true}, in);
    const DBuf hd(ih), pr(ip);
    const DBuf lc(il), rd(ir), rk(ik);
    const DBuf ov(ov4);
    DBuf<float> gae(sz(kD));
    const V71RlAdvViews gvw{hd, pr, lc, rd, N, N, N, ov, N, rk, gae, N, N, N, N};
    launch_v71_semi_mdp_gae_grp({kG, kD, 1, 1.0F, 0.95F, kLam, 0.0F, 1.0e-4F}, gvw);
    const Vf adv_g = gae.host();
    double sv = 0.0, sv2 = 0.0, sg = 0.0, sg2 = 0.0;
    for (int d = 0; d < kD; ++d) {
        const bool f = (il[sz(d)] == 1U);
        EXPECT_TRUE(vr[3][sz(d)] == (f ? 0.0F : 1.0F) && (!f || vr[1][sz(d)] == 0.0F));
        const double av = f ? 0.0 : double{vr[1][sz(d)]}, ag = f ? 0.0 : double{adv_g[sz(d)]};
        sv += av;
        sv2 += av * av;
        sg += ag;
        sg2 += ag * ag;
    }
    const double inv = 1.0 / static_cast<double>(kAct);
    EXPECT_NEAR(vr[4][kVrpoDiagCountIdx], F(kAct), 1.0e-3F);
    EXPECT_LT(std::fabs(double{vr[4][kVrpoDiagSumQAdv]} * inv), 1.5);
    EXPECT_LT(sv2 * inv - (sv * inv) * (sv * inv), sg2 * inv - (sg * inv) * (sg * inv));
}

TEST(V71Phase5, VrpoBilinear4RankQHeadNonCancelAndGradcheck) {
    constexpr int kB = 4, kP = 6, kA = 5, kR = 3, kCap = 16;
    constexpr double kHubD = 0.30, kLS = 0.5, kDS = 1.0 / 32.0, kEps = 1.0e-4;
    const double inv_sr = 1.0 / std::sqrt(static_cast<double>(kR));
    const Vu8 lc{3U, 4U, 5U, 4U}, ch{1U, 2U, 3U, 0U};
    const Vu32 off{0U, 3U, 7U, 12U};
    Vf wt(sz(kB)), priv1(sz(kB * kP)), priv2(sz(kB * kP)), pi_lp(sz(kCap)), tv4(sz(kB * 4), 0.15F);
    std::vector<std::int8_t> desc(sz(kCap * kA));
    constexpr std::array<int, 5> kDims{4 * kP, 4 * kA, 4 * kR * kP, 4 * kR * kA, 4};
    std::array<Vf, 5> wf;
    std::array<Vd, 5> wd;
    for (int t = 0; t < 5; ++t) {
        wf[sz(t)].resize(sz(kDims[sz(t)]));
        wd[sz(t)].resize(sz(kDims[sz(t)]));
        for (int i = 0; i < kDims[sz(t)]; ++i) {
            wd[sz(t)][sz(i)] = wf[sz(t)][sz(i)] = 0.41F * std::sin(0.31F * F(i + 1 + t * 7));
        }
    }
    for (int i = 0; i < kCap * kA; ++i) {
        desc[sz(i)] = static_cast<std::int8_t>(((i * 17 + 5) % 59) - 29);
        if (i < kB * kP) {
            priv2[sz(i)] = -0.8F * (priv1[sz(i)] = std::sin(0.41F * F(i * 3 + 1))) + 0.65F;
        }
        if (i < kCap) {
            pi_lp[sz(i)] = 0.3F * std::cos(0.51F * F(i + 1));
        }
    }
    auto dot = [](const auto& w, int ow, const auto& x, int ox, int n, double sc) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            s += static_cast<double>(w[sz(ow + i)]) * static_cast<double>(x[sz(ox + i)]) * sc;
        }
        return s;
    };
    const auto uw = w_tilde4(kLam);
    auto eval_c = [&](const Vf& pv, int b, int k) {
        const int row = static_cast<int>(off[sz(b)]) + k;
        std::array<double, 4> z{};
        for (int r = 0; r < 4; ++r) {
            z[sz(r)] = wd[4][sz(r)] + dot(wd[0], r * kP, pv, b * kP, kP, 1.0) +
                dot(wd[1], r * kA, desc, row * kA, kA, kDS);
            for (int f = 0; f < kR; ++f) {
                z[sz(r)] += inv_sr * dot(wd[2], (r * kR + f) * kP, pv, b * kP, kP, 1.0) *
                    dot(wd[3], (r * kR + f) * kA, desc, row * kA, kA, kDS);
            }
        }
        const auto [p, lse] = sm_lse(z);
        const double q = dot(p, 0, uw, 0, 4, 1.0);
        return std::array<double, 10>{z[0], z[1], z[2], z[3], p[0], p[1], p[2], p[3], lse, q};
    };
    Vf qt_h(sz(kB));
    constexpr std::array<double, kB> kErrs{0.12, -0.18, 0.75, -0.90};
    for (int b = 0; b < kB; ++b) {
        wt[sz(b)] = 0.6F + 0.15F * F(b);
        tv4[sz(b * 4 + b)] = 0.55F;
        qt_h[sz(b)] = F(eval_c(priv1, b, ch[sz(b)])[9] - kErrs[sz(b)]);
    }
    const DBuf p1(priv1), p2(priv2), pi(pi_lp);
    const DBuf ds(desc);
    const DBuf of(off);
    const DBuf dl(lc), dc(ch);
    const DBuf wp(wf[0]), wa(wf[1]), up(wf[2]), ua(wf[3]), bv(wf[4]), t4(tv4), qt(qt_h), dw(wt);
    DBuf<float> lz(sz(kCap * 4)), dp(sz(kCap * 4)), dq(sz(kCap)), dv(sz(kB)), ls(1U), gb(4U);
    DBuf<float> gwp(sz(kDims[0])), gwa(sz(kDims[1])), gup(sz(kDims[2])), gua(sz(kDims[3]));
    const V71VrpoQHeadConfig cfg{kB, kCap, kP, kA, kR, F(kLam), F(kHubD), F(kLS), true};
    V71VrpoQHeadViews vw{p1, ds, of, dl, dc, wp,  wa,  up,  ua,  bv, t4,
                         N,  dw, lz, dp, dq, gwp, gwa, gup, gua, gb, ls};
    launch_v71_vrpo_q_head_fwd(cfg, vw);
    launch_v71_vrpo_recompute_v_exp({kB, kCap}, {of, dl, pi, dq, dv});
    const Vf lz1 = lz.host(), pr1 = dp.host(), q1 = dq.host(), v1 = dv.host();
    vw.priv_f32 = p2;
    vw.q_logits_v4_out = vw.q_probs_v4_out = N;
    launch_v71_vrpo_q_head_fwd(cfg, vw);
    launch_v71_vrpo_recompute_v_exp({kB, kCap}, {of, dl, pi, dq, dv});
    const Vf q2 = dq.host(), v2 = dv.host();
    float md = 0.0F;
    for (int b = 0; b < kB; ++b) {
        for (int k = 0; k < static_cast<int>(lc[sz(b)]); ++k) {
            const int c = static_cast<int>(off[sz(b)]) + k;
            const auto ev = eval_c(priv1, b, k);
            EXPECT_NEAR(q1[sz(c)], F(ev[9]), 1.0e-5F);
            for (int r = 0; r < 4; ++r) {
                EXPECT_NEAR(lz1[sz(c * 4 + r)], F(ev[sz(r)]), 1.0e-5F);
                EXPECT_NEAR(pr1[sz(c * 4 + r)], F(ev[sz(4 + r)]), 1.0e-5F);
            }
            md = std::max(md, std::fabs(q2[sz(c)] - v2[sz(b)] - q1[sz(c)] + v1[sz(b)]));
        }
    }
    EXPECT_GT(md, 1.0e-3F);
    vw.priv_f32 = p1;
    vw.q_pred_out = N;
    const std::array<DBuf<float>*, 5> gbs{&gwp, &gwa, &gup, &gua, &gb};
    for (const bool soft_ce : {true, false}) {
        for (DBuf<float>* g : gbs) {
            g->a.zero_async(N);
        }
        vw.q_target_v4 = soft_ce ? t4.p : N;
        vw.q_target = soft_ce ? N : qt.p;
        launch_v71_vrpo_q_head_bwd(cfg, vw);
        auto loss_fn = [&]() {
            double tot = 0.0;
            for (int b = 0; b < kB; ++b) {
                const auto ev = eval_c(priv1, b, ch[sz(b)]);
                const double e = ev[9] - double{qt_h[sz(b)]}, ae = std::fabs(e);
                const double hb = (ae <= kHubD) ? (0.5 * e * e) : (kHubD * (ae - 0.5 * kHubD));
                tot += kLS * double{wt[sz(b)]} *
                    (soft_ce ? (ev[8] - dot(tv4, b * 4, ev, 0, 4, 1.0)) : hb);
            }
            return tot;
        };
        EXPECT_NEAR(ls.host()[0], F(loss_fn()), 1.0e-4F);
        for (int t = 0; t < 5; ++t) {
            const Vf g = gbs[sz(t)]->host();
            for (std::size_t idx = 0U; idx < wd[sz(t)].size(); ++idx) {
                double& ref = wd[sz(t)][idx];
                const double o = ref;
                ref = o + kEps;
                const double lp = loss_fn();
                ref = o - kEps;
                const double fd = (lp - loss_fn()) / (2.0 * kEps);
                ref = o;
                const double ae = std::fabs(double{g[idx]} - fd);
                EXPECT_TRUE(ae < 1.0e-4 || ae / std::max(std::fabs(fd), 1.0e-12) < 2.0e-3);
            }
        }
    }
}

TEST(V71Phase5, ExploiterManagerHbrPsroAndPfspPromotion) {
    using ER = ExploiterRole;
    using EM = ExploiterScheduleMode;
    constexpr u8 kC = kEntCatCall, kR = kEntCatRiichi, kO = kStepFlagOppRiichi;
    const fs::path td = fs::temp_directory_path() / ("h3_v71_p5_exp_" + std::to_string(::getpid()));
    const fs::path exp = td / "exploiters", lg = td / "league";
    const fs::path anc = td / "bc_anchor.safetensors", mb = td / "main_best.safetensors";
    fs::create_directories(exp);
    fs::create_directories(lg);
    std::ofstream(anc, std::ios::binary) << "ANCHOR_SENTINEL_V71";
    std::ofstream(mb, std::ios::binary) << "MAIN_BEST_V71";
    EXPECT_THROW(V71ExploiterManager(anc, anc, mb), std::invalid_argument);
    EXPECT_THROW(V71ExploiterManager(mb, anc, mb), std::invalid_argument);
    V71ExploiterManager clash(exp, exp / "exploiter_clash_c0.safetensors", mb);
    EXPECT_THROW(clash.register_slot("clash", ER::MainExploiter), std::invalid_argument);
    auto sd = [](ER r, u8 cat, u8 fl, bool di, float lam) {
        const auto sc = canonical_style_shaping(r);
        const float d = compute_style_shaping_delta(sc, cat, fl, di);
        EXPECT_TRUE(sc.target_ppo_lambda == lam && std::fabs(d) <= sc.clip_abs);
        return d;
    };
    constexpr auto kE = ER::MainExploiter, kM = ER::StyleMenzen;
    constexpr auto kA = ER::StyleAggro, kD = ER::StyleDefense;
    EXPECT_TRUE(sd(kE, kC, kO, true, 12.0F) == 0.0F && sd(kM, kC, 0U, false, 12.0F) < 0.0F);
    EXPECT_TRUE(sd(kM, kR, 0U, false, 12.0F) > 0.0F && sd(kA, kC, 0U, false, 9.0F) > 0.0F);
    EXPECT_LT(sd(kD, kC, kO, true, 15.0F), 0.0F);
    const V71StyleShapingConfig ext{kA, 5.0F, 5.0F, 0.0F, 0.0F, 0.25F, 9.0F};
    EXPECT_FLOAT_EQ(compute_style_shaping_delta(ext, kC, 0U, false), 0.25F);
    V71ExploiterManager mgr(exp, anc, mb, 3U, 0.05, {5U, 0.15, 270.0});
    EXPECT_THROW(mgr.register_slot("anchor", kE), std::invalid_argument);
    EXPECT_THROW(mgr.register_slot("bc_anchor", kA), std::invalid_argument);
    for (std::uint64_t c = 0U; c < 6U; ++c) {
        EXPECT_EQ(mgr.schedule_mode_for_cycle(c) == EM::IndependentBr, (c % 5U) == 0U);
    }
    mgr.register_slot("exp_main", kE);
    mgr.register_slot("exp_menzen", kM);
    mgr.register_slot("exp_aggro", kA);
    auto near3 = [](const Vd& a, const Vd& b) {
        EXPECT_TRUE(a.size() == 3U && std::fabs(a[0] - b[0]) < 1e-9);
        EXPECT_TRUE(std::fabs(a[1] - b[1]) < 1e-9 && std::fabs(a[2] - b[2]) < 1e-9);
    };
    near3(mgr.perturbed_meta_weights("exp_aggro", {0.5, 0.3, 0.2}), {0.425, 0.255, 0.320});
    mgr.record_matchup_payoff("exp_main", "exp_menzen", 12.0, 64);
    mgr.record_matchup_payoff("exp_main", "exp_aggro", 18.0, 64);
    mgr.record_matchup_payoff("exp_menzen", "exp_aggro", 5.0, 64);
    const Vd meta = mgr.solve_pm_psro_meta(64U);
    ASSERT_EQ(meta.size(), 3U);
    EXPECT_NEAR(meta[0] + meta[1] + meta[2], 1.0, 1.0e-9);
    EXPECT_TRUE(meta[0] > meta[1] && meta[0] > meta[2]);
    for (const double v : {0.02, 0.08, 0.12}) {
        EXPECT_FALSE(mgr.should_reset("exp_main"));
        mgr.record_step("exp_main", v);
    }
    mgr.record_step("exp_menzen", 0.01);
    mgr.save_state_json(exp / "state.json");
    V71ExploiterManager mgr2(exp, anc, mb, 10U, 0.5, {2U, 0.4, 100.0});
    mgr2.load_state_json(exp / "state.json");
    ASSERT_EQ(mgr2.slots().size(), 3U);
    const auto& hc = mgr2.hbr_config();
    EXPECT_TRUE(hc.independent_br_every_k == 5U && std::fabs(hc.target_delta - 0.15) < 1.0e-12);
    near3(mgr2.solve_pm_psro_meta(64U), meta);
    const auto& s0 = mgr2.slots()[0];
    EXPECT_TRUE(s0.gens_trained == 3U && mgr2.should_reset("exp_main"));
    V71PfspPool pool(lg, PrecisionMode::Fp32);
    pool.register_anchor(anc, N);
    std::ofstream(mgr2.next_ckpt_path("exp_main", 40U), std::ios::binary) << "EXPLOITER_CKPT";
    EXPECT_TRUE(pool.size() == 1U && mgr2.promote_ready_to_pool(pool, 40U) == 1U);
    EXPECT_TRUE(pool.size() == 2U && s0.promoted && !mgr2.slots()[1].promoted);
    const fs::path ls_path = lg / "league_stats.json";
    pool.save_stats_json(ls_path);
    std::ifstream lsf(ls_path);
    const std::string ls_txt((std::istreambuf_iterator<char>(lsf)), {});
    EXPECT_NE(ls_txt.find("\"tier\":4"), std::string::npos);
    EXPECT_EQ(ls_txt.find("\"tier\":2"), std::string::npos);
    std::string anc_after;
    std::getline(std::ifstream(anc, std::ios::binary), anc_after);
    EXPECT_TRUE(mgr2.promote_ready_to_pool(pool, 41U) == 0U && anc_after == "ANCHOR_SENTINEL_V71");
    mgr2.reset_slot("exp_main");
    EXPECT_TRUE(s0.cycle == 1U && s0.gens_trained == 0U && !s0.promoted);
    fs::remove_all(td);
}

TEST(V71Phase5, PiklRerankLegalityDeterminismKlBoundAndGiftMargin) {
    constexpr int kB = 64;
    Vu8 lc(sz(kB)), mask;
    Vu32 off(sz(kB));
    Vf prior, q4;
    for (int b = 0; b < kB; ++b) {
        off[sz(b)] = static_cast<std::uint32_t>(prior.size());
        const int n = (lc[sz(b)] = static_cast<u8>((b % kMaxLegalCandsV71) + 1));
        const float den = F(std::max(n - 1, 1));
        for (int k = 0; k < n; ++k) {
            prior.push_back(0.8F * std::sin(0.43F * F(prior.size() + 1U)));
            const int ke = (b == kB - 1 && k == n - 1) ? (n - 2) : k;
            q4.resize(q4.size() + 4U);
            u2p4(-30.0F + 100.0F * F(ke) / den, kLam, &q4[q4.size() - 4U]);
            mask.push_back((b == 5) ? 0U : static_cast<u8>((k & 1) == 0 ? 1U : 0U));
        }
    }
    const int cap = static_cast<int>(prior.size());
    const DBuf pr(prior), qv(q4);
    const DBuf of(off);
    const DBuf dl(lc), mk(mask);
    const DBuf d_t80(Vf(sz(kB), 80.0F)), d_g0(Vf(sz(kB), 0.0F)), d_g3(Vf(sz(kB), 3.0F));
    DBuf<float> pl(sz(cap)), pp(sz(cap)), ev(sz(kB)), kl(sz(kB));
    DBuf<u8> ch(sz(kB));
    auto run = [&](const V71PiklRerankConfig& c, const u8* mp, const float* tp, const float* gm) {
        launch_v71_pikl_rerank(c, {pr, qv, of, dl, mp, tp, gm, pl, pp, ch, ev, kl});
        return PiklOut{ch.host(), pl.host(), pp.host(), ev.host(), kl.host()};
    };
    const PiklOut r1 = run({kB, cap, 5.0F, kLam, 0}, N, N, N);
    const PiklOut r2 = run({kB, cap, 5.0F, kLam, 0}, N, N, N);
    const PiklOut rtk = run({kB, cap, 5.0F, kLam, 4}, N, N, N);
    const PiklOut rmk = run({kB, cap, 5.0F, kLam, 0}, mk.p, N, N);
    const PiklOut rgr = run({kB, cap, 0.0F, kLam, 0}, N, N, N);
    const PiklOut rg0 = run({kB, cap, 20.0F, kLam, 0, 3.0F, 0.5F, 0.0F}, N, d_t80.p, d_g0.p);
    const PiklOut rg3 = run({kB, cap, 20.0F, kLam, 0, 3.0F, 0.5F, 0.0F}, N, d_t80.p, d_g3.p);
    EXPECT_TRUE(r1.ch == r2.ch && r1.pl == r2.pl && r1.pp == r2.pp && r1.kl == r2.kl);
    for (int b = 0; b < kB; ++b) {
        const int n = static_cast<int>(lc[sz(b)]);
        const std::size_t o = sz(off[sz(b)]);
        const float evb = r1.ev[sz(b)], k1 = r1.kl[sz(b)];
        const float spn = (n == 1) ? 0.0F : ((b == kB - 1) ? (2200.0F / 23.0F) : 100.0F);
        EXPECT_TRUE(int{r1.ch[sz(b)]} < n && evb >= -1e-5F && (n == 1 || evb > 1e-3F));
        EXPECT_TRUE(int{rtk.ch[sz(b)]} < n && int{rmk.ch[sz(b)]} < n && rtk.ev[sz(b)] >= -1e-5F);
        float sp = 0.0F;
        int tk_act = 0;
        for (int k = 0; k < n; ++k) {
            sp += r1.pp[o + sz(k)];
            tk_act += (rtk.pl[o + sz(k)] > -1.0e8F) ? 1 : 0;
        }
        EXPECT_TRUE(std::fabs(sp - 1.0F) < 1e-5F && k1 >= 0.0F && k1 <= spn / 5.0F + 1e-4F);
        if (n > 1) {
            const float k3 = rg3.kl[sz(b)];
            EXPECT_TRUE(k3 > rg0.kl[sz(b)] + 1e-3F && rg3.ev[sz(b)] > rg0.ev[sz(b)] + 1e-3F);
            EXPECT_LE(k3, spn / 8.0F + 1e-4F);
        }
        const u8 w = static_cast<u8>((b == kB - 1) ? (n - 2) : (n - 1));
        EXPECT_TRUE((n <= 4 || tk_act == 4) && (b == 5 || n == 1 || (rmk.ch[sz(b)] & 1U) == 0U));
        EXPECT_TRUE((b == 5 || n == 1 || rmk.pp[o + 1U] == 0.0F) && rgr.ch[sz(b)] == w);
        EXPECT_TRUE(rgr.ev[sz(b)] >= -1e-5F && rgr.pp[o + sz(w)] == 1.0F);
    }
    const DBuf rp(Vf{0.0F, 0.0F}), rq(Vf{0.5F, 0.0F, 0.5F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F});
    const DBuf rl(Vu8{2U});
    const V71PiklRerankViews rvw{rp, rq, of, rl, N, N, N, N, pp, ch, N, N};
    launch_v71_pikl_rerank({1, 2, 5.0F, kLam, 0, 0.0F, 0.5F, 0.0F}, rvw);
    EXPECT_EQ(ch.host()[0], 0U);
    launch_v71_pikl_rerank({1, 2, 5.0F, kLam, 0, 0.0F, 0.5F, 0.01F}, rvw);
    EXPECT_TRUE(ch.host()[0] == 1U && pp.host()[1] > 0.9F);
    using namespace hydra3::kernels::v8;
    Vf cs(sz(kCd1Faces37), 3.0F), bl(sz(kCd1StateFloats));
    cs[4] = cs[13] = cs[22] = 2.0F;
    cs[34] = cs[35] = 1.0F;
    cs[36] = 0.0F;
    std::fill(cs.begin() + 25, cs.begin() + 32, 0.0F);
    const Vf rs{13.0F, 13.0F, 10.0F, 44.0F};
    for (int i = 0; i < kCd1StateFloats; ++i) {
        bl[sz(i)] = 0.6F * std::sin(0.29F * F(i + 1));
    }
    const DBuf d_bl(bl), d_rs(rs), d_cs(cs);
    DBuf<float> d_bp(sz(kCd1StateFloats));
    launch_v71_belief_bregman_project({1, 60, 1.0e-5F, 1.0e-12F}, {d_bl, d_rs, d_cs, N, d_bp});
    const Vf probs = d_bp.host();
    std::array<float, kCd1Faces37> ca{};
    for (int i = 0; i < kCd1Zones; ++i) {
        float r_sum = 0.0F;
        for (int j = 0; j < kCd1Faces37; ++j) {
            const float p = probs[sz(i * kCd1Faces37 + j)];
            EXPECT_TRUE(std::isfinite(p) && p >= 0.0F);
            r_sum += p;
            ca[sz(j)] += p;
        }
        EXPECT_NEAR(r_sum, rs[sz(i)], 1.0e-3F);
    }
    for (int j = 0; j < kCd1Faces37; ++j) {
        EXPECT_NEAR(ca[sz(j)], cs[sz(j)], 1.0e-3F);
    }
}

TEST(V71Phase5, VrpoBaseLogitsAndTrainerStepSaveLoad) {
    constexpr std::uint32_t kG = 4U, kD = 16U, kA = 64U;
    V71SemiMdpArchive arch(kD, kA, static_cast<int>(kG), /*alloc_vrpo_cand_logp=*/true);
    ASSERT_NE(arch.actor_cand_logp, nullptr);
    Vi32 h_hd(kG * 4U, -1), h_pr(kD, -1);
    Vu32 h_off(kD, 0U);
    Vu8 h_lc(kD, 4U), h_ch(kD, 0U), h_rd(kD, 0U), h_rk(kG * 4U, 1U), h_fl(kD, 0U);
    Vf h_lp(kA, -std::log(4.0F)), h_qk(kD * 4U, 0.25F), h_vl(kD * 4U, 0.0F);
    Vf h_ret(kD * 4U, 0.0F), h_adv(kD, 0.5F), h_priv(kD * sz(kPrivFeatDim), 0.0F);
    std::vector<std::int8_t> h_desc(kA * sz(hydra3::v71::kActionWidth), 0);
    for (std::uint32_t d = 0U; d < kD; ++d) {
        h_hd[d] = static_cast<std::int32_t>(d);
        h_off[d] = d * 4U;
        h_ch[d] = static_cast<u8>(d % 4U);
        h_rk[d] = static_cast<u8>((d % 4U) + 1U);
        h_ret[d * 4U + (d % 4U)] = 1.0F;
        h_vl[d * 4U + (d % 4U)] = 0.6F;
        h_priv[d * sz(kPrivFeatDim) + (d % 8U)] = 0.4F;
        for (std::uint32_t k = 0U; k < 4U; ++k) {
            const std::size_t row = (d * 4U + k) * sz(hydra3::v71::kActionWidth);
            h_desc[row + 1U] = static_cast<std::int8_t>(k);
            h_desc[row + 3U] = static_cast<std::int8_t>(8U * (k + 1U));
        }
    }
    auto put = [](void* dst, const void* src, std::size_t bytes) {
        cuda_check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "vrpo test h2d");
    };
    put(arch.traj_head, h_hd.data(), h_hd.size() * sizeof(std::int32_t));
    put(arch.prev_dec, h_pr.data(), h_pr.size() * sizeof(std::int32_t));
    put(arch.offsets, h_off.data(), h_off.size() * sizeof(std::uint32_t));
    put(arch.legal_count, h_lc.data(), h_lc.size());
    put(arch.chosen_idx, h_ch.data(), h_ch.size());
    put(arch.round_id, h_rd.data(), h_rd.size());
    put(arch.d_ranks4, h_rk.data(), h_rk.size());
    put(arch.step_flags, h_fl.data(), h_fl.size());
    put(arch.actor_cand_logp, h_lp.data(), h_lp.size() * sizeof(float));
    put(arch.kyoku_start_p4, h_qk.data(), h_qk.size() * sizeof(float));
    put(arch.old_value4_logits, h_vl.data(), h_vl.size() * sizeof(float));
    put(arch.ret_v4, h_ret.data(), h_ret.size() * sizeof(float));
    put(arch.adv, h_adv.data(), h_adv.size() * sizeof(float));
    put(arch.priv_f32, h_priv.data(), h_priv.size() * sizeof(float));
    put(arch.desc_i8, h_desc.data(), h_desc.size());

    V71PpoOptions opt{};
    opt.enable_vrpo = true;
    opt.vrpo_rank = 8;
    opt.vrpo_steps_per_gen = 2;
    opt.vrpo_lr = 1.0e-3F;
    opt.grp_blend = 0.0F;
    V71RlPhaseValues ph{};
    ph.lambda_sp = 8.0F;
    ph.lambda_lg = 8.0F;
    V71VrpoQHeadTrainer tr(opt.vrpo_rank, kD, kA, 12345ULL, nullptr);
    V71VrpoGenDiag dg0{};
    // Step 0 saddle-free zero-residual init -> Q(s, a) == V_priv_ema(s) -> q_adv_mean == 0.
    tr.compute_adv_and_blend(arch, kD, static_cast<int>(kG), opt, ph, 0.0F, dg0, nullptr);
    EXPECT_NEAR(dg0.q_adv_mean, 0.0, 1.0e-5);
    Vf adv_unblended(kD);
    cuda_check(
        cudaMemcpy(adv_unblended.data(), arch.adv, kD * sizeof(float), cudaMemcpyDeviceToHost),
        "vrpo adv d2h"
    );
    EXPECT_FLOAT_EQ(adv_unblended[0], 0.5F);

    V71VrpoGenDiag dg1{};
    tr.compute_adv_and_blend(arch, kD, static_cast<int>(kG), opt, ph, 0.5F, dg1, nullptr);
    tr.train_gen(arch, kD, opt, ph, 77ULL, nullptr, dg1, nullptr);
    EXPECT_EQ(dg1.q_steps, 2U);
    EXPECT_EQ(tr.opt_step(), 2U);
    EXPECT_GT(dg1.q_loss, 0.0);
    EXPECT_TRUE(std::isfinite(dg1.q_loss) && std::isfinite(dg1.q_grad_norm));
    Vf adv_blended(kD);
    cuda_check(
        cudaMemcpy(adv_blended.data(), arch.adv, kD * sizeof(float), cudaMemcpyDeviceToHost),
        "vrpo adv blend d2h"
    );
    EXPECT_NE(adv_blended[0], 0.5F);

    const fs::path sp = fs::temp_directory_path() /
        ("h3_v71_vrpo_test_" + std::to_string(::getpid()) + ".vrpo_q.safetensors");
    tr.save_safetensors(sp, 42U, nullptr);
    V71VrpoQHeadTrainer tr2(opt.vrpo_rank, kD, kA, 99999ULL, nullptr);
    EXPECT_TRUE(tr2.load_safetensors(sp, /*reset_opt=*/false, nullptr));
    EXPECT_EQ(tr2.opt_step(), 2U);
    Vf p1(tr.total_numel()), p2(tr2.total_numel());
    cuda_check(
        cudaMemcpy(p1.data(), tr.param_base(), p1.size() * sizeof(float), cudaMemcpyDeviceToHost),
        "vrpo p1"
    );
    cuda_check(
        cudaMemcpy(p2.data(), tr2.param_base(), p2.size() * sizeof(float), cudaMemcpyDeviceToHost),
        "vrpo p2"
    );
    EXPECT_EQ(p1, p2);
    EXPECT_TRUE(tr2.load_safetensors(sp, /*reset_opt=*/true, nullptr));
    EXPECT_EQ(tr2.opt_step(), 0U);
    fs::remove(sp);
}

TEST(V71Phase5, StyleShapingChosenKindAndActorOnlyGae) {
    const auto agg = canonical_style_shaping(ExploiterRole::StyleAggro);
    const auto men = canonical_style_shaping(ExploiterRole::StyleMenzen);
    const auto def = canonical_style_shaping(ExploiterRole::StyleDefense);
    // Passing a call (ck=2) gets 0 even if call was legal; calling Pon (ck=5) gets call_bonus.
    EXPECT_FLOAT_EQ(compute_style_shaping_for_action_kind(agg, 2, 0U, false), 0.0F);
    EXPECT_FLOAT_EQ(compute_style_shaping_for_action_kind(agg, 5, 0U, false), agg.call_bonus);
    EXPECT_FLOAT_EQ(compute_style_shaping_for_action_kind(men, 3, 0U, false), men.riichi_bonus);
    // Normal discard (ck=0) while kStepFlagRiichiDeclared is set must NOT re-grant riichi_bonus.
    EXPECT_FLOAT_EQ(
        compute_style_shaping_for_action_kind(men, 0, kStepFlagRiichiDeclared, false),
        0.0F
    );
    EXPECT_FLOAT_EQ(
        compute_style_shaping_for_action_kind(def, 0, kStepFlagDealtIn, false),
        def.deal_in_penalty
    );

    // 2-step trajectory: dec 0 (lc=2, chose Riichi ck=3) -> dec 1 (lc=1, forced post-riichi
    // tsumogiri that dealt in via kStepFlagDealtIn).
    const Vi32 hd{1, -1, -1, -1}, pr{-1, 0};
    const Vu8 lc{2U, 1U}, ch{1U, 0U}, rd{0U, 0U}, rk{3U, 1U, 2U, 4U};
    const Vu8 fl{0U, kStepFlagDealtIn};
    const Vu32 off{0U, 2U};
    std::vector<std::int8_t> desc(3U * 16U, 0);
    desc[1U * 16U + 1U] = 3;  // dec 0 chosen candidate 1 = kKindRiichiDiscard
    desc[2U * 16U + 1U] = 1;  // dec 1 forced candidate 0 = kKindTsumogiri
    const Vf ov4(8U, 0.25F);
    const DBuf d_hd(hd), d_pr(pr);
    const DBuf d_lc(lc), d_ch(ch), d_rd(rd), d_rk(rk), d_fl(fl);
    const DBuf d_off(off);
    const DBuf d_desc(desc);
    const DBuf d_ov(ov4);
    DBuf<float> adv0(2U), adv1(2U), ret0(8U), ret1(8U), z0(4U * sz(kCrnKeyCount)),
        z1(4U * sz(kCrnKeyCount));

    V71RlAdvConfig cfg_base{1, 2, 1, 1.0F, 0.95F, 8.0F, 0.0F, 1.0e-4F};
    cfg_base.form_b_delta = false;
    V71RlAdvViews vw0{d_hd, d_pr, d_lc, d_rd, d_fl, N, N, d_ov, N, d_rk, adv0, ret0, N, N, N};
    vw0.crn_kyoku_z = z0;
    vw0.offsets = d_off;
    vw0.desc_i8 = d_desc;
    vw0.chosen_idx = d_ch;
    launch_v71_semi_mdp_gae_grp(cfg_base, vw0);

    V71RlAdvConfig cfg_sty = cfg_base;
    cfg_sty.style_riichi_bonus = 0.08F;
    cfg_sty.style_deal_in_penalty = -0.12F;
    cfg_sty.style_clip_abs = 0.25F;
    V71RlAdvViews vw1 = vw0;
    vw1.adv_out = adv1;
    vw1.ret_v4_out = ret1;
    vw1.crn_kyoku_z = z1;
    launch_v71_semi_mdp_gae_grp(cfg_sty, vw1);

    const Vf a0 = adv0.host(), a1 = adv1.host();
    EXPECT_EQ(ret0.host(), ret1.host());
    EXPECT_EQ(z0.host(), z1.host());
    EXPECT_FLOAT_EQ(a1[1], 0.0F);
    EXPECT_NEAR(a1[0] - a0[0], 0.08F + 0.95F * (-0.12F), 1.0e-5F);
}

TEST(V71Phase5, Phase5bCliNoLambdaCapPfspWeightsAndAtomicPromote) {
    const auto opt = parse_v71_ppo_options({
        "hydra3",
        "--v71",
        "--init",
        "in.safetensors",
        "--out",
        "out.safetensors",
        "--eval-ref",
        "main.safetensors",
        "--vrpo",
        "--vrpo-blend",
        "0.4",
        "--vrpo-rank",
        "16",
        "--exploiter-role",
        "style_defense",
        "--style-deal-in-pen",
        "-0.15",
        "--lambda-p1",
        "15.0",
        "--lambda-p2",
        "15.0",
        "--lambda-p3",
        "15.0",
        "--no-lambda-sp-cap",
        "--league-readonly",
        "--pfsp-no-anchor-slot",
        "--league-rescan-every",
        "5",
    });
    EXPECT_TRUE(opt.enable_vrpo && opt.no_lambda_sp_cap && opt.league_readonly);
    EXPECT_TRUE(opt.pfsp_no_anchor_slot && opt.league_rescan_every == 5);
    EXPECT_FLOAT_EQ(opt.vrpo_blend, 0.4F);
    EXPECT_EQ(opt.vrpo_rank, 16);
    EXPECT_FLOAT_EQ(opt.style_call_bonus, -0.03F);
    EXPECT_FLOAT_EQ(opt.style_deal_in_penalty, -0.15F);
    EXPECT_EQ(opt.eval_ref_ckpt, fs::path("main.safetensors"));

    V71PpoOptions capped = opt;
    capped.no_lambda_sp_cap = false;
    EXPECT_FLOAT_EQ(compute_v71_rl_phase(capped, 400U, 0, 500U).lambda_sp, 9.0F);
    EXPECT_FLOAT_EQ(compute_v71_rl_phase(opt, 400U, 0, 500U).lambda_sp, 15.0F);

    const fs::path td = fs::temp_directory_path() / ("h3_v71_p5b_" + std::to_string(::getpid()));
    const fs::path exp = td / "exp", lg = td / "league";
    const fs::path anc = td / "anc.safetensors", mb = td / "main.safetensors";
    fs::create_directories(exp);
    fs::create_directories(lg);
    std::ofstream(anc, std::ios::binary) << "ANC";
    std::ofstream(mb, std::ios::binary) << "MAIN";
    V71ExploiterManager mgr(exp, anc, mb, 10U, -1.0);
    mgr.register_slot("def_a", ExploiterRole::StyleDefense);
    mgr.register_slot("def_b", ExploiterRole::StyleDefense);
    mgr.record_step("def_a", 0.5);
    mgr.record_anchor_eval("def_a", -20.0);  // fails anchor floor gate
    mgr.record_step("def_b", 0.5);
    mgr.record_anchor_eval("def_b", -4.0);  // passes anchor floor gate
    std::ofstream(mgr.next_ckpt_path("def_a", 25U), std::ios::binary) << "CKPT_A";
    std::ofstream(mgr.next_ckpt_path("def_b", 25U), std::ios::binary) << "CKPT_B";
    V71PfspPool pool(lg, PrecisionMode::Fp32);
    EXPECT_EQ(mgr.promote_ready_to_pool(pool, 25U, lg, -12.0), 1U);
    EXPECT_TRUE(fs::is_regular_file(lg / "exploiter_def_b_c0_g25.safetensors"));
    EXPECT_FALSE(fs::exists(lg / "exploiter_def_a_c0_g25.safetensors"));
    EXPECT_FALSE(fs::exists(lg / "exploiter_def_b_c0_g25.safetensors.tmp"));
    fs::remove_all(td);
}

}  // namespace
