#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"

namespace hydra3::v71::test_p4r_detail {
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
}  // namespace hydra3::v71::test_p4r_detail

namespace {

using hydra3::v71::test_p4r_detail::DBuf;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
namespace fs = std::filesystem;
using sz = std::size_t;
using u8 = std::uint8_t;
using F4 = std::array<float, 4>;
using D4 = std::array<double, 4>;
using Vf = std::vector<float>;
using Vd = std::vector<double>;
using Vu8 = std::vector<u8>;
using Vu32 = std::vector<std::uint32_t>;
using Vi32 = std::vector<std::int32_t>;
constexpr auto kFp32 = PrecisionMode::Fp32;
constexpr std::nullptr_t N = nullptr;

template <typename T>
sz uz(T n) noexcept {
    return static_cast<sz>(n);
}

bool near(double a, double b, double tol = 1.0e-5) noexcept {
    return std::fabs(a - b) < tol;
}

bool all_zero(const Vf& v) noexcept {
    return std::count(v.begin(), v.end(), 0.0F) == static_cast<std::ptrdiff_t>(v.size());
}

double softmax_d(const float* z, int n, Vd& p) {
    p.resize(uz(n));
    const double mx = *std::max_element(z, z + n);
    double se = 0.0;
    for (int k = 0; k < n; ++k) {
        se += (p[uz(k)] = std::exp(double{z[k]} - mx));
    }
    for (double& x : p) {
        x /= se;
    }
    return mx + std::log(std::max(se, 1.0e-300));
}

D4 res_p4(const float* qk, const float* dz) {
    F4 z{};
    for (sz r = 0U; r < 4U; ++r) {
        z[r] = static_cast<float>(std::log(std::max(double{qk[r]}, 0.0) + 1.0e-5) + double{dz[r]});
    }
    Vd p;
    (void)softmax_d(z.data(), 4, p);
    return {p[0], p[1], p[2], p[3]};
}

double diff_dot4(const D4& a, const F4& q, const F4& w) noexcept {
    return (a[0] - q[0]) * w[0] + (a[1] - q[1]) * w[1] + (a[2] - q[2]) * w[2] +
        (a[3] - q[3]) * w[3];
}

bool json_num(const fs::path& p, std::string_view ent, std::string_view key, double& out) {
    std::ifstream ifs(p);
    const std::string t((std::istreambuf_iterator<char>(ifs)), {});
    const sz ep = t.find(ent), end = (ep == std::string::npos) ? ep : t.find('}', ep);
    const std::string_view obj = (ep == std::string::npos)
        ? std::string_view{}
        : std::string_view(t).substr(ep, (end == std::string::npos ? t.size() : end) - ep);
    const sz kp = obj.find(key), col = (kp == std::string_view::npos) ? kp : obj.find(':', kp);
    char* ep2 = nullptr;
    const std::string tail =
        (col == std::string_view::npos) ? "" : std::string(obj.substr(col + 1));
    out = std::strtod(tail.c_str(), &ep2);
    return ep2 != tail.c_str() && std::isfinite(out);
}

struct RmDir {
    fs::path p;

    ~RmDir() {
        std::error_code ec;
        fs::remove_all(p, ec);
    }
};

struct LossIn {
    Vf z, olp, adv, aw;
    Vu32 off;
    Vu8 lc, ch, win, cat;
    const Vf* anc = N;
};

std::pair<Vf, Vf> run_loss(const V71RlLossConfig& cfg, const LossIn& in) {
    const DBuf d_z(in.z), d_ol(in.olp), d_av(in.adv), d_aw(in.aw);
    const DBuf d_of(in.off);
    const DBuf d_lc(in.lc), d_ch(in.ch), d_wn(in.win), d_ct(in.cat);
    const DBuf d_an(in.anc != N ? *in.anc : Vf(1U, 0.0F));
    DBuf<float> d_dl(uz(cfg.cand_cap)), d_mt(uz(kRlLossMetricCount));
    const float* ap = (in.anc != N) ? d_an.p : N;
    const V71RlLossViews
        vw{d_z, d_of, d_lc, d_ch, d_wn, d_ct, d_ol, d_av, d_aw, ap, N, N, N, N, d_dl, N, d_mt, N};
    launch_v71_rl_dapo_cispo_kl_loss(cfg, vw);
    return {d_dl.host(), d_mt.host()};
}

// A2-C1: Deterministic sigma_SP(lambda) centered w_tilde calibration & no batch-RMS division.
TEST(V71RlRemediation, SigmaSpCenteredUtilityCalibrationAndNoBatchDiv) {
    constexpr float kL[3] = {3.0F, 9.0F, 11.0F};
    constexpr double kS[3] = {0.559017, 0.935414, 1.070436};
    constexpr double kW[3][4] = {
        {1.341641, 0.447214, -0.447214, -1.341641},
        {1.069045, 0.534522, 0.000000, -1.603567},
        {1.012049, 0.544949, 0.077850, -1.634848}
    };
    for (sz i = 0U; i < 3U; ++i) {
        EXPECT_TRUE(near(V71GrpMarkovTable::sigma_sp(kL[i]), kS[i], 1e-5));
        const F4 wt = V71GrpMarkovTable::w_tilde(kL[i]);
        double mean = 0.0, var = 0.0;
        for (sz r = 0U; r < 4U; ++r) {
            EXPECT_TRUE(near(wt[r], kW[i][r], 1e-4));
            mean += 0.25 * double{wt[r]};
            var += 0.25 * double{wt[r]} * double{wt[r]};
        }
        const double cu = V71GrpMarkovTable::centered_utility({0.4F, 0.3F, 0.2F, 0.1F}, kL[i]);
        EXPECT_TRUE(near(mean, 0) && near(var, 1));
        EXPECT_TRUE(near(cu, diff_dot4({0.4, 0.3, 0.2, 0.1}, {0, 0, 0, 0}, wt), 1e-6));
    }
    auto run_b = [](const F4& ov_r, u8 rk_r) {
        const DBuf d_hd(Vi32{0, 1, 2, 3, 4, 5, 6, 7}), d_pr(Vi32(8U, -1));
        const DBuf d_lc(Vu8{4, 4, 1, 4, 4, 4, 4, 4}), d_rd(Vu8(8U, 0U));
        const DBuf d_fl(Vu8{0, kStepFlagIsLeague, 0, 0, 0, 0, 0, 0});
        const DBuf d_rk(Vu8{1, 4, 2, rk_r, rk_r, rk_r, rk_r, rk_r});
        Vf ov(32U, 0.25F);
        for (sz i = 3U; i < 8U; ++i) {
            std::copy_n(ov_r.begin(), 4U, &ov[i * 4U]);
        }
        const DBuf d_ov(ov);
        DBuf<float> d_adv(8U), d_aw(8U), d_cw(8U), d_sig(2U);
        const V71RlAdvConfig cfg{2, 8, 1, 1.0F, 0.95F, 9.0F, 0.0F, 1e-4F, 11.0F, true, true};
        const V71RlAdvViews vw{d_hd,  d_pr, d_lc, d_rd, d_fl,  N, N, d_ov, N, d_rk,
                               d_adv, N,    d_aw, d_cw, d_sig, N, N, N,    N, N};
        launch_v71_semi_mdp_gae_grp(cfg, vw);
        launch_v71_dr_grpo_norm(cfg, vw);
        return d_adv.host();
    };
    const Vf a_t = run_b({0.98F, 0.01F, 0.005F, 0.005F}, 1U), a_w = run_b({1, 0, 0, 0}, 4U);
    const F4 wt9 = V71GrpMarkovTable::w_tilde(9.0F), wt11 = V71GrpMarkovTable::w_tilde(11.0F);
    EXPECT_TRUE(near(a_t[0], wt9[0]) && near(a_w[0], wt9[0]) && near(a_t[0], a_w[0], 1e-6));
    EXPECT_TRUE(near(a_t[1], wt11[3]) && near(a_w[1], wt11[3]) && a_t[2] == 0 && a_w[2] == 0);
    EXPECT_GT(std::fabs(double{a_w[3]} - double{a_t[3]}), 2.0);
}

// A2-C2: Doubly-stochastic GRP, Form B delta, renchan (round, honba) reset & residual critic.
TEST(V71RlRemediation, FormBDeltaRenchanResetResidualAndDoublyStochasticGrp) {
    V71GrpMarkovTable tbl;
    const V71KyokuState sa{4, 0, 0, {37000, 27000, 21000, 15000}};
    const V71KyokuState sb{4, 0, 0, {37000, 23000, 22000, 18000}};
    tbl.record_transitions(std::vector<V71KyokuTransition>(90U, {sa, {0, 1, 2, 3}}));
    tbl.record_transitions(std::vector<V71KyokuTransition>(10U, {sa, {0, 2, 1, 3}}));
    tbl.record_transitions(std::vector<V71KyokuTransition>(30U, {sb, {1, 0, 2, 3}}));
    tbl.refresh_online_table(16.0F);
    const auto bm = tbl.predict_blended_marginals(sa);
    EXPECT_GT(bm[0][0], 0.55F);
    for (sz i = 0U; i < 4U; ++i) {
        double rs = 0.0, cs = 0.0;
        const F4 sp = tbl.seat_placement_probs(sa, static_cast<int>(i));
        for (sz j = 0U; j < 4U; ++j) {
            EXPECT_TRUE(std::isfinite(bm[i][j]) && bm[i][j] >= 0 && near(sp[j], bm[i][j], 1e-6));
            rs += double{bm[i][j]};
            cs += double{bm[j][i]};
        }
        EXPECT_TRUE(near(rs, 1.0) && near(cs, 1.0));
    }

    constexpr F4 q0{0.40F, 0.30F, 0.20F, 0.10F}, q1{0.55F, 0.25F, 0.12F, 0.08F};
    const Vf oz{0.2F,  -0.1F,  0.05F,  -0.3F,  0,      0,     0,    0,
                0.35F, 0.1F,   -0.2F,  -0.45F, -0.15F, 0.25F, 0.1F, -0.2F,
                0.4F,  -0.05F, -0.15F, -0.3F,  0,      0,     0,    0};
    Vf ks(24U), kt(24U, 0.0F);
    for (sz d = 0U; d < 6U; ++d) {
        std::copy_n((d < 3U ? q0 : q1).begin(), 4U, &ks[d * 4U]);
        if (d < 3U) {
            std::copy_n(q1.begin(), 4U, &kt[d * 4U]);
        }
    }
    const DBuf d_hd(Vi32{5, -1, -1, -1}), d_pr(Vi32{-1, 0, 1, 2, 3, 4});
    const DBuf d_lc(Vu8{4, 1, 3, 5, 4, 1}), d_rd(Vu8(6U, 0U)), d_hb(Vu8{0, 0, 0, 1, 1, 1});
    const DBuf d_rk(Vu8{1, 2, 3, 4});
    const DBuf d_ov(Vf(24U, 0.25F)), d_oz(oz), d_ks(ks), d_kt(kt);
    DBuf<float> d_adv(6U), d_ret(24U), d_aw(6U), d_cw(6U);
    const V71RlAdvConfig acfg{1, 6, 1, 0.95F, 0.90F, 9.0F, 1.0F, 1e-4F, -1.0F, true, true};
    const V71RlAdvViews avw{d_hd,  d_pr,  d_lc, d_rd, N, N,    N,    d_ov, d_kt, d_rk,
                            d_adv, d_ret, d_aw, d_cw, N, d_hb, d_ks, d_oz, N,    N};
    launch_v71_semi_mdp_gae_grp(acfg, avw);
    const Vf adv = d_adv.host(), ret = d_ret.host(), aw = d_aw.host(), cw = d_cw.host();
    for (sz d = 0U; d < 6U; ++d) {
        const bool f = (d == 1U || d == 5U);
        EXPECT_TRUE(f ? (adv[d] == 0 && aw[d] == 0 && cw[d] == 0) : (aw[d] == 1 && cw[d] == 1));
    }
    for (sz r = 0U; r < 4U; ++r) {
        const double e1r = (r == 0U) ? 1.0 : 0.0;
        EXPECT_TRUE(near(ret[r], q1[r]) && near(ret[8U + r], q1[r]));
        EXPECT_TRUE(near(ret[12U + r], e1r) && near(ret[16U + r], e1r));
    }
    const F4 wt = V71GrpMarkovTable::w_tilde(9.0F);
    auto dv_at = [&](const F4& q, sz o) {
        return diff_dot4(res_p4(q.data(), &oz[o]), q, wt);
    };
    const double dv4 = dv_at(q1, 16U), dv3 = dv_at(q1, 12U), dv2 = dv_at(q0, 8U),
                 dv0 = dv_at(q0, 0);
    const double a4 = diff_dot4({1, 0, 0, 0}, q1, wt) - dv4, a3 = (0.95 * dv4 - dv3) + 0.855 * a4;
    const double a2 = diff_dot4({q1[0], q1[1], q1[2], q1[3]}, q0, wt) - dv2;
    EXPECT_TRUE(near(adv[4], a4, 1e-4) && near(adv[3], a3, 1e-4));
    EXPECT_TRUE(near(adv[2], a2, 1e-4) && near(adv[0], (0.95 * dv2 - dv0) + 0.855 * a2, 1e-4));

    const Vf cz{0.3F, -0.2F, 0.1F, -0.4F, 0.5F, 0.5F, 0.5F, 0.5F, -0.25F, 0.4F, 0.15F, -0.1F};
    const Vf cq{0.5F, 0.25F, 0.15F, 0.1F, 0.25F, 0.25F, 0.25F, 0.25F, 0.1F, 0.2F, 0.3F, 0.4F};
    const Vf cr{1, 0, 0, 0, 0, 1, 0, 0, 0.2F, 0.3F, 0.35F, 0.15F}, cw2{1.0F, 0.0F, 0.5F};
    const DBuf d_cz(cz), d_cq(cq), d_cr(cr), d_cw2(cw2);
    DBuf<float> d_dv(12U), d_mt(uz(kRlLossMetricCount));
    const V71RlLossConfig lcfg{3, 0, 0.2F, 0.28F, false, 0, 0, 0, 0, 0, 0.75F, 0, true, 2, 0, true};
    launch_v71_rl_dapo_cispo_kl_loss(
        lcfg,
        {N, N, N, N, N, N, N, N, N, N, N, d_cz, d_cr, d_cw2, N, d_dv, d_mt, d_cq}
    );
    const Vf dv = d_dv.host(), met = d_mt.host();
    EXPECT_TRUE(met[kRlMetCriticRows] == 2.0F && near(met[kRlMetCriticWeight], 1.5));
    for (sz b = 0U; b < 3U; ++b) {
        const D4 pr = res_p4(&cq[b * 4U], &cz[b * 4U]);
        const double sc = 0.5 * double{cw2[b]};
        for (sz r = 0U; r < 4U; ++r) {
            EXPECT_TRUE(near(dv[b * 4U + r], (b == 1U) ? 0.0 : sc * (pr[r] - cr[b * 4U + r])));
        }
    }
}

// A2-C3: Cross-gen EMA beta_m & Mode 1 CRN LOO shrinkage across all 4 seats (SP & 1v3 LG).
TEST(V71RlRemediation, LeagueCrnSharedWallsAllFourSeatsAndCrossGenEmaBeta) {
    V71CrnEmaState ema{};
    EXPECT_TRUE(ema.sp.updates == 0U && ema.lg.updates == 0U && ema.sp.beta_weights() == F4{});
    const float sn[8] = {0, 10, 10, 5, 10, -2, 4, 10}, sp[8] = {5, 10, 12.5F, 8.5F, 10, 5, 6, 10};
    ema.lg.update_from_stats(sn);
    ema.sp.update_from_stats(sp);
    EXPECT_TRUE(ema.lg.updates == 1U && ema.lg.beta_weights() == F4{});
    const F4 bm = ema.sp.beta_weights(1e-3);
    EXPECT_FLOAT_EQ(bm[0], 0.0F);
    for (int m = 1; m <= 3; ++m) {
        const double w = std::clamp(m * 0.5 / (1.0 + (m - 1) * 0.6 + m * 1e-3), 0.0, 1.0);
        EXPECT_TRUE(near(bm[uz(m)], w));
    }
    EXPECT_TRUE(bm[1] > 0 && bm[1] <= bm[2] && bm[2] <= bm[3] && bm[3] <= 1);

    constexpr int kG = 8, kD = 14;
    Vi32 hd(uz(kG * 4), -1);
    for (const auto [i, v] :
         std::array<std::pair<sz, int>, 5>{{{0, 3}, {4, 6}, {8, 8}, {12, 9}, {16, 13}}}) {
        hd[i] = v;  // LG g=4 focal seat 0 only; g=5..7 unarchived opponents.
    }
    const Vi32 pr{-1, 0, 1, 2, -1, 4, 5, -1, 7, -1, -1, 10, 11, 12};
    const Vu8 rd{0, 1, 2, 3, 0, 1, 2, 0, 1, 0, 0, 0, 1, 2},
        hb{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0};
    Vu8 fl(uz(kD), 0U);
    std::fill(fl.begin() + 10, fl.end(), kStepFlagIsLeague);
    const Vf adv_in{2, 1.5F, 1, 0.75F, 1, 0, -1, -1, -1.5F, -2, 1, 0.5F, -1.5F, -0.4F};
    Vf kz(uz(kG * 4 * kCrnKeyCount), std::numeric_limits<float>::quiet_NaN());

    const Vf
        z0s{1, 2, 3, 4, 0.5F, 1.5F, 2.5F, -1, 3, 0.2F, 1.2F, 2.2F, 3.2F, 0.5F, 2, 4, -0.5F, 1.5F};
    const int zm[6][4] =
        {{0, 0, 0, 4}, {0, 1, 0, 3}, {0, 2, 0, 2}, {4, 0, 0, 4}, {4, 0, 1, 3}, {4, 1, 0, 2}};
    for (int i = 0, p = 0; i < 6; ++i) {
        for (int m = 0; m < zm[i][3]; ++m, ++p) {
            kz[uz((zm[i][0] + m) * 4 * kCrnKeyCount + zm[i][1] * kCrnKeyHonba + zm[i][2])] =
                z0s[uz(p)];
        }
    }
    const DBuf d_hd(hd), d_pr(pr);
    const DBuf d_lc(Vu8(uz(kD), 4U)), d_rd(rd), d_hb(hb), d_fl(fl);
    DBuf<float> d_adv(adv_in), d_aw(Vf(uz(kD), 1.0F)), d_kz(kz), d_st(16U);
    V71RlAdvConfig cfg{kG, kD, 4, 1.0F, 0.95F, 9.0F, 1.0F, 1e-4F, -1.0F, true, true, true};
    cfg.crn_beta_sp = {0, 0.30F, 0.50F, 0.70F};
    cfg.crn_beta_lg = {0, 0.25F, 0.45F, 0.65F};
    cfg.crn_mu_sp = 0.50F;
    cfg.crn_mu_lg = -0.25F;
    const V71RlAdvViews vw{d_hd,  d_pr, d_lc, d_rd, d_fl, N,    N, N, N,    N,
                           d_adv, N,    d_aw, N,    N,    d_hb, N, N, d_kz, d_st};
    launch_v71_kyoku_crn_loo_shrink(cfg, vw);
    const Vf adv = d_adv.host(), st = d_st.host();
    const double w[kD] = {
        0.25,
        0.75,
        0.25,
        0.75,
        -0.5166667,
        -0.5,
        -0.55,
        -2.2833333,
        -1.75,
        -3.05,
        -0.5925,
        -0.9625,
        -1.9375,
        -0.4
    };
    for (sz d = 0U; d < uz(kD); ++d) {
        EXPECT_TRUE(near(adv[d], w[d])) << "d=" << d;
    }
    EXPECT_TRUE(near(st[0], 16.5, 1e-4) && near(st[1], 9, 1e-4) && near(st[2], 48.75, 1e-4));
    EXPECT_TRUE(st[4] > 0 && near(st[3] / st[4], 3.775, 1e-4) && near(st[5], 47.0 / 6, 1e-4));
    EXPECT_TRUE(near(st[7], 9, 1e-4) && near(st[8], 14.1, 1e-4) && near(st[9], 6, 1e-4));
    EXPECT_TRUE(near(st[10], 38.77, 1e-4) && st[12] > 0 && near(st[11] / st[12], 5.38, 1e-4));
    EXPECT_TRUE(near(st[13], 1.45, 1e-4) && near(st[15], 3, 1e-4));
    V71CrnEmaState ema2{};
    ema2.sp.update_from_stats(&st[0]);
    ema2.lg.update_from_stats(&st[8]);
    EXPECT_TRUE(ema2.sp.updates == 1U && ema2.lg.updates == 1U);
    EXPECT_TRUE(ema2.sp.beta_weights()[3] > 0 && ema2.lg.beta_weights()[3] > 0);
}

// A2-C5/C6/C8/C10/M1: DAPO dual_clip, 4-cat Kan entropy, off-policy CHORD, exact KL metrics.
TEST(V71RlRemediation, DapoDualClipKanEntropyOffPolicyChordAndKlMetrics) {
    const Vf z1{-0.6F, 0.5F, 0.9F, -0.2F};
    Vd p1;
    const double lse1 = softmax_d(z1.data(), 4, p1), lp1 = double{z1[1]} - lse1;
    const V71RlLossConfig dc{1, 4, 0.2F, 0.28F, false, 0, 0, 0, 0, 0, 0, 0, false, 2.0F, 0};
    const float ol_hi = static_cast<float>(lp1 - std::log(2.5));
    const float ol_ok = static_cast<float>(lp1 - std::log(1.5));
    const auto [dl_hi, m_hi] = run_loss(dc, {z1, {ol_hi}, {-1.5F}, {1}, {0}, {4}, {1}, {0}, {0}});
    const auto [dl_ok, m_ok] = run_loss(dc, {z1, {ol_ok}, {-1.5F}, {1}, {0}, {4}, {1}, {0}, {0}});
    EXPECT_TRUE(near(m_hi[kRlMetPolLoss], 3) && m_hi[kRlMetClipHiFrac] == 1 && all_zero(dl_hi));
    EXPECT_TRUE(near(m_ok[kRlMetPolLoss], 2.25) && m_ok[kRlMetClipHiFrac] == 0);
    for (int k = 0; k < 4; ++k) {
        EXPECT_TRUE(near(dl_ok[uz(k)], -2.25 * (p1[uz(k)] - (k == 1 ? 1.0 : 0.0))));
    }
    EXPECT_GT(std::fabs(double{dl_ok[1]}), 0.5);

    double H1 = 0.0;
    Vf z3(12U);
    for (sz i = 0U; i < 12U; ++i) {
        z3[i] = z1[i & 3U];
        H1 -= (i < 4U) ? (p1[i] * (double{z1[i]} - lse1)) : 0.0;
    }
    const V71RlLossConfig
        ec{3, 12, 0.2F, 0.28F, false, 0, 0, 0.05F, 0.1F, 0.15F, 0, 0, false, 2, 0.4F};
    const Vu32 o3{0, 4, 8};
    const Vu8 l3{4, 4, 4}, c3{1, 1, 1}, w3{0, 0, 1}, k3{kEntCatCall, kEntCatKan, kEntCatKan};
    const Vf lp3(3U, static_cast<float>(lp1)), zf3(3U, 0.0F), of3(3U, 1.0F);
    const auto [dl_e, m_e] = run_loss(ec, {z3, lp3, zf3, of3, o3, l3, c3, w3, k3});
    for (int k = 0; k < 4; ++k) {
        const double gb = (1.0 / 3.0) * p1[uz(k)] * (double{z1[uz(k)]} - lse1 + H1);
        EXPECT_TRUE(near(dl_e[uz(k)], 0.10 * gb) && near(dl_e[uz(4 + k)], 0.40 * gb));
        EXPECT_FLOAT_EQ(dl_e[uz(8 + k)], 0.0F);
    }
    EXPECT_TRUE(m_e[kRlMetEntCallCnt] == 1 && m_e[kRlMetEntKanCnt] == 1);
    EXPECT_TRUE(near(m_e[kRlMetEntKanSum], H1, 1e-4) && m_e[kRlMetWinChoiceCnt] == 1);
    EXPECT_TRUE(near(m_e[kRlMetEp0InitKl], 0.0, 1e-7));

    V71AdaptiveEntropyState aes{};
    const auto t10 = V71AdaptiveEntropyState::targets_for_gen(10U);
    const auto t200 = V71AdaptiveEntropyState::targets_for_gen(200U);
    const auto t400 = V71AdaptiveEntropyState::targets_for_gen(400U);
    EXPECT_TRUE(near(t10[3], 0.18) && near(t200[3], 0.14) && near(t400[3], 0.10));
    const float a3_0 = aes.alpha[3];
    aes.update_after_gen(10U, {0.1, 0.05, 0.1, 0.02}, {10, 10, 10, 0});
    EXPECT_FLOAT_EQ(aes.alpha[3], a3_0);
    for (int it = 0; it < 20; ++it) {
        aes.update_after_gen(400U, {0, 0, 0, 0}, {10, 10, 10, 10});
    }
    EXPECT_EQ(aes.alpha, V71AdaptiveEntropyState::caps_for_gen(400U));
    for (int it = 0; it < 20; ++it) {
        aes.update_after_gen(400U, {3, 3, 3, 3}, {10, 10, 10, 10});
    }
    EXPECT_EQ(aes.alpha, (F4{aes.alpha_min, aes.alpha_min, aes.alpha_min, aes.alpha_min}));

    const Vf zc{-0.4F, 0.7F, 0.2F, -0.5F, 0.3F, -0.1F, 0.8F};
    Vd pc0, pc1;
    const double lc0 = softmax_d(&zc[0], 4, pc0), lc1 = softmax_d(&zc[4], 3, pc1);
    V71RlLossConfig chc{2, 7, 0.2F, 0.28F, false, 0, 0, 0, 0, 0, 0, 0.6F, false, 2, 0, false, 9};
    const LossIn chi{zc, {0, 0}, {0, 0}, {1.0F, 0.5F}, {0, 4}, {4, 3}, {2, 0}, {0, 0}, {0, 0}};
    const auto [dl_c0, m_c0] = run_loss(chc, chi);
    EXPECT_TRUE(m_c0[kRlMetChordLoss] == 0.0F && all_zero(dl_c0));
    chc.chord_off_policy = true;
    const auto [dl_c1, m_c1] = run_loss(chc, chi);
    const double p0 = pc0[2] * (1.0 - pc0[2]), p2 = pc1[0] * (1.0 - pc1[0]);
    EXPECT_TRUE(near(m_c1[kRlMetChordLoss], 0.6 * (p0 * (lc0 - zc[2]) + 0.5 * p2 * (lc1 - zc[4]))));
    for (int k = 0; k < 4; ++k) {
        EXPECT_TRUE(near(dl_c1[uz(k)], 0.4 * p0 * (pc0[uz(k)] - (k == 2 ? 1.0 : 0.0))));
    }
    for (int k = 0; k < 3; ++k) {
        EXPECT_TRUE(near(dl_c1[uz(4 + k)], 0.2 * p2 * (pc1[uz(k)] - (k == 0 ? 1.0 : 0.0))));
    }

    const Vf anc_raw{0.5F, -0.3F, 0.2F, 0.8F, -0.9F, 0.4F, 0.1F, 0.6F, 0, 0.7F, -0.5F, -0.2F};
    Vf anc_lp(12U), olp_k(3U);
    Vd qr;
    double r_rev = 0.0, r_fwd = 0.0, r_jsd = 0.0, r_k3 = 0.0;
    const double lrs[3] = {0.0, 0.0005, 0.12};
    for (int b = 0; b < 3; ++b) {
        const double lq = softmax_d(&anc_raw[uz(b * 4)], 4, qr);
        for (int k = 0; k < 4; ++k) {
            const double lqk = double{anc_raw[uz(b * 4 + k)]} - lq;
            anc_lp[uz(b * 4 + k)] = static_cast<float>(lqk);
            const double lpk = double{z1[uz(k)]} - lse1, pk = p1[uz(k)], qk = qr[uz(k)];
            const double lm = std::log(0.5 * (pk + qk));
            r_rev += pk * (lpk - lqk);
            r_fwd += qk * (lqk - lpk);
            r_jsd += 0.5 * (pk * (lpk - lm) + qk * (lqk - lm));
        }
        olp_k[uz(b)] = static_cast<float>(lp1 - lrs[b]);
        r_k3 +=
            (std::fabs(lrs[b]) < 1e-3) ? (0.5 * lrs[b] * lrs[b]) : (std::exp(lrs[b]) - 1 - lrs[b]);
    }
    const V71RlLossConfig klc{3, 12, 0.2F, 0.28F, false, 0, 0, 0, 0, 0, 0, 0, false, 2, 0};
    const Vu8 z0(3U, 0U);
    const Vf mk = run_loss(klc, {z3, olp_k, zf3, of3, o3, l3, c3, z0, z0, &anc_lp}).second;
    const bool ok_a = near(mk[kRlMetEp0InitKl], r_k3) && near(mk[kRlMetExactAnchorKl], r_rev, 1e-4);
    const bool ok_b =
        near(mk[kRlMetAnchorKlFwd], r_fwd, 1e-4) && near(mk[kRlMetAnchorKlJsd], r_jsd, 1e-4);
    EXPECT_TRUE(ok_a && ok_b);
}

// A2-C4/C7/M3: Canonical PPO defaults, 3-phase schedule, PFSP exploiter/JSON, companion roundtrip.
TEST(V71RlRemediation, CanonicalPpoDefaultsSchedulePfspExploiterAndCompanions) {
    V71PpoOptions o = parse_v71_ppo_options({"hydra3", "ppo", "--v71"});
    EXPECT_TRUE(o.games == 2048 && o.grad_accum == 32 && o.warmup_steps == 100);
    EXPECT_TRUE(o.minibatch == 1024 && o.epochs == 1 && o.adaptive_entropy && o.drop_small_tail);
    EXPECT_TRUE(near(o.lr, 2e-5, 1e-10) && near(o.enc_lr_scale, 1.25) && near(o.dual_clip, 2.0));
    EXPECT_TRUE(near(o.league_frac, 0.75) && near(o.kl_ema_coef, 0.02));
    EXPECT_TRUE(near(o.kl_bc_coef, 0.002) && near(o.ema_decay, 0.94) && near(o.grp_blend, 1.0));
    EXPECT_TRUE(
        near(o.ent_kan_coef, 0.001) && near(o.ppo_lambda_p1, 3) && near(o.ppo_lambda_p2, 9)
    );
    EXPECT_TRUE(near(o.ppo_lambda_p3, 9) && near(o.ppo_lambda_lg_p3, 11));

    o.generations = 500;
    const auto pa = compute_v71_rl_phase(o, 10U, 10), pb = compute_v71_rl_phase(o, 250U, 250);
    const auto pc = compute_v71_rl_phase(o, 500U, 500);
    EXPECT_TRUE(near(pa.lambda_sp, 3) && near(pa.lambda_lg, 3) && near(pa.kl_ema, 0.02));
    EXPECT_TRUE(near(pb.lambda_sp, 6) && near(pb.lambda_lg, 6) && near(pb.kl_bc, 0.00125));
    EXPECT_TRUE(near(pc.lambda_sp, 9) && near(pc.lambda_lg, 11) && near(pc.kl_ema, 0.025));
    o.ppo_lambda_p3 = 12.0F;
    EXPECT_LE(compute_v71_rl_phase(o, 500U, 500).lambda_sp, 9.0F);
    V71PpoOptions os = parse_v71_ppo_options(
        {"hydra3",
         "ppo",
         "--v71",
         "--phase-a-gens",
         "60",
         "--phase-b-gens",
         "200",
         "--lambda-p1",
         "3.0",
         "--lambda-p2",
         "8.0",
         "--lambda-p3",
         "8.0",
         "--lambda-lg-p3",
         "8.0",
         "--no-adaptive-entropy"}
    );
    os.total_generations = 1000;
    EXPECT_TRUE(!os.adaptive_entropy && os.phase_a_gens == 60 && os.phase_b_gens == 200);
    EXPECT_TRUE(near(compute_v71_rl_phase(os, 59U, 59, 1000U).lambda_sp, 3.0));
    EXPECT_TRUE(near(compute_v71_rl_phase(os, 160U, 160, 1000U).lambda_sp, 5.5));
    EXPECT_TRUE(near(compute_v71_rl_phase(os, 260U, 260, 1000U).lambda_sp, 8.0));
    EXPECT_TRUE(near(compute_v71_rl_phase(os, 500U, 500, 1000U).lambda_lg, 8.0));
    EXPECT_LE(V71AdaptiveEntropyState::caps_for_gen(10U)[1], 0.0026F);
    EXPECT_LE(V71AdaptiveEntropyState::caps_for_gen(10U)[2], 0.0031F);

    RmDir td{fs::temp_directory_path() / ("h3_v71_p4r_" + std::to_string(::getpid()))};
    const fs::path cdir = td.p / "ckpts", ldir = td.p / "league";
    fs::create_directories(cdir);
    fs::create_directories(ldir);
    V71ModelConfig acfg{64, 1, 2, 128}, pcfg = acfg;
    acfg.belief_rank = 32;
    pcfg.is_priv_critic = true;
    pcfg.enable_belief_heads = false;
    V71PolicyParams actor(acfg, kFp32);
    actor.init_seeded(0x71D0ULL);
    V71CheckpointMeta meta{};
    meta.config = acfg;
    meta.updates = 12U;
    meta.opt_step = 48U;
    const char* nms[4] =
        {"bc_anchor.safetensors", "r1.safetensors", "m1.safetensors", "exploiter_1.safetensors"};
    for (const char* nm : nms) {
        save_v71_checkpoint(cdir / nm, actor, N, meta);
    }
    V71PfspPool pool(ldir, kFp32, 2, 1), pool2(ldir, kFp32, 2, 1);
    for (V71PfspPool* p : {&pool, &pool2}) {
        p->register_anchor(cdir / nms[0], &actor);
        p->register_snapshot(cdir / nms[1], 10U, false);
        p->register_snapshot(cdir / nms[2], 50U, true);
        p->register_exploiter(cdir / nms[3], 60U);
    }
    EXPECT_EQ(pool.size(), 4U);
    const int c_spec[2][2] = {{80, 16}, {20, 4}};
    for (int i = 0; i < 2; ++i) {
        int s = 0;
        for (const auto& c : pool.sample_sub_cohorts(c_spec[i][0], 4, 0x111ULL + uz(i))) {
            EXPECT_TRUE(c.games > 0 && (c.games % c_spec[i][1]) == 0);
            s += c.games;
        }
        EXPECT_EQ(s, c_spec[i][0]);
    }
    const fs::path sj1 = td.p / "s1.json", sj2 = td.p / "s2.json", sj3 = td.p / "s3.json";
    pool.record_cohort_result(nms[3], 16, 3.3);
    pool.save_stats_json(sj1);
    pool.record_cohort_result(nms[3], 16, 2.1);
    pool.save_stats_json(sj2);
    pool2.load_stats_json(sj2);
    pool2.save_stats_json(sj3);
    auto jn = [&](const fs::path& p, const char* k) {
        double v = -1.0;
        EXPECT_TRUE(json_num(p, nms[3], k, v));
        return v;
    };
    const double e1 = jn(sj1, "ema_focal_rank"), e2 = jn(sj2, "ema_focal_rank");
    EXPECT_TRUE(near(e1, 3.3, 1e-4) && near(e2, 0.75 * e1 + 0.25 * 2.1, 1e-4));
    EXPECT_TRUE(near(jn(sj2, "games_played"), 32) && near(jn(sj3, "ema_focal_rank"), e2, 1e-6));
    EXPECT_TRUE(near(jn(sj3, "games_played"), 32, 1e-6));

    V71PolicyParams ema_s(acfg, kFp32), priv_s(pcfg, kFp32), pema_s(pcfg, kFp32);
    V71PolicyParams ema_d(acfg, kFp32), priv_d(pcfg, kFp32), pema_d(pcfg, kFp32);
    V71PolicyParams* sp_a[3] = {&ema_s, &priv_s, &pema_s};
    V71PolicyParams* dp_a[3] = {&ema_d, &priv_d, &pema_d};
    for (int i = 0; i < 3; ++i) {
        sp_a[i]->init_seeded(0xA101ULL + uz(i));
        dp_a[i]->init_seeded(0xB201ULL + uz(i));
    }
    V71OptimState popt_s(priv_s), popt_d(priv_d);
    V71CrnEmaState crn_s{{0.42, 1.15, 0.63, -0.17, 7U}, {0.31, 0.92, 0.44, 0.29, 11U}}, crn_d{};
    V71AdaptiveEntropyState ent_s{{0.0021F, 0.0034F, 0.0047F, 0.0019F}, 0.004F, 1e-4F};
    V71AdaptiveEntropyState ent_d{{0, 0, 0, 0}, 0.004F, 1e-4F};
    const fs::path ckpt = td.p / "ppo_gen_00012.safetensors";
    save_v71_checkpoint(ckpt, ema_s, N, meta);
    save_v71_ppo_companions(ckpt, {&ema_s, &priv_s, &pema_s, &popt_s, &crn_s, &ent_s}, meta, N);
    V71PpoCompanionRefs r_dst{&ema_d, &priv_d, &pema_d, &popt_d, &crn_d, &ent_d};
    ASSERT_TRUE(load_v71_ppo_companions(ckpt, r_dst, false, N));
    Vf hs, hd_v;
    for (int i = 0; i < 3; ++i) {
        sp_a[i]->copy_f32_to_host(hs);
        dp_a[i]->copy_f32_to_host(hd_v);
        EXPECT_EQ(hd_v, hs);
    }
    const V71CrnEmaChannel ca[2] = {crn_d.sp, crn_d.lg}, cb[2] = {crn_s.sp, crn_s.lg};
    for (int i = 0; i < 2; ++i) {
        const bool ok1 = ca[i].updates == cb[i].updates && near(ca[i].c_ema, cb[i].c_ema, 1e-9);
        const bool ok2 =
            near(ca[i].v1_ema, cb[i].v1_ema, 1e-9) && near(ca[i].v12_ema, cb[i].v12_ema, 1e-9);
        EXPECT_TRUE(ok1 && ok2 && near(ca[i].mu_ema, cb[i].mu_ema, 1e-9));
    }
    for (sz c = 0U; c < 4U; ++c) {
        EXPECT_TRUE(near(ent_d.alpha[c], ent_s.alpha[c], 1e-6));
    }
}

}  // namespace
