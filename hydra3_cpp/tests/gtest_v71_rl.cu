#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <barrier>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <span>
#include <thread>
#include <type_traits>

#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/bc_ddp.hpp"
#include "hydra3/v71/checkpoint.hpp"
#include "hydra3/v71/h100_opt.cuh"
#include "hydra3/v71/rl.hpp"
#include "hydra3/v71/rl_state.hpp"
#include "mahcu/tables_io.hpp"

#ifndef HYDRA3_TEST_ASSETS_DIR
#define HYDRA3_TEST_ASSETS_DIR "mahcu/assets"
#endif

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
namespace fs = std::filesystem;
using Arch = V71SemiMdpArchive;
using i8 = std::int8_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using Vf = std::vector<float>;
using Vd = std::vector<double>;
using Vu8 = std::vector<u8>;
constexpr auto kFp32 = PrecisionMode::Fp32;
constexpr std::nullptr_t N = nullptr;

template <typename T>
std::size_t sz(T n) noexcept {
    return static_cast<std::size_t>(n);
}

float F(double x) noexcept {
    return static_cast<float>(x);
}

bool near(double a, double b, double t = 1e-5) noexcept {
    return std::fabs(a - b) < t;
}

template <typename T>
void h2d(T* d, const std::type_identity_t<std::vector<T>>& s) {
    cuda_check(cudaMemcpy(d, s.data(), s.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
}

template <typename T>
std::vector<T> d2h(const T* s, std::size_t n) {
    cuda_check(cudaDeviceSynchronize(), "v71_rl sync");
    std::vector<T> o(n);
    cuda_check(cudaMemcpy(o.data(), s, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return o;
}

GpuArena dev_f(const Vf& h) {
    GpuArena b(h.size() * 4U);
    h2d(b.at<float>(0U), h);
    return b;
}

Arch loss_arch(const Vu8& lc, const Vu8& ch, const Vf& olp, const Vf& aw) {
    std::vector<u32> off(lc.size());
    std::exclusive_scan(lc.begin(), lc.end(), off.begin(), 0U);
    Arch a(static_cast<u32>(lc.size()), std::accumulate(lc.begin(), lc.end(), 0U), 1);
    h2d(a.offsets, off);
    h2d(a.legal_count, lc);
    h2d(a.chosen_idx, ch);
    h2d(a.old_logp, olp);
    h2d(a.actor_weight, aw);
    return a;
}

template <typename T>
double softmax_ref(const T* z, int n, Vd& p) {
    p.resize(sz(n));
    const auto mx = static_cast<double>(*std::max_element(z, z + n));
    double se = 0.0;
    for (int k = 0; k < n; ++k) {
        se += (p[sz(k)] = std::exp(static_cast<double>(z[k]) - mx));
    }
    for (double& x : p) {
        x /= se;
    }
    return mx + std::log(std::max(se, 1.0e-300));
}

double util_c(const float* p4, float lam) noexcept {
    return double{V71GrpMarkovTable::centered_utility({p4[0], p4[1], p4[2], p4[3]}, lam)};
}

struct RmDir {
    fs::path p;

    ~RmDir() {
        std::error_code e;
        fs::remove_all(p, e);
    }
};

V71RlAdvViews adv_vw(const Arch& a, bool kg = false) noexcept {
    const std::int32_t *h = a.traj_head, *p = a.prev_dec;
    const u8 *l = a.legal_count, *r = a.round_id, *f = a.step_flags, *s = a.seat, *k = a.d_ranks4;
    const float *ov = a.old_value4, *kp = kg ? a.kyoku_term_p4 : N;
    float *v = a.adv, *t = a.ret_v4, *w = a.actor_weight, *c = a.critic_weight, *g = a.d_sigma_sp;
    return {h, p, l, r, f, N, s, ov, kp, k, v, t, w, c, g};
}

std::pair<Vf, Vf> run_loss(const V71RlLossConfig& c, const Arch& a, const float* z, int f = 0) {
    GpuArena dl = dev_f(Vf(sz(c.cand_cap), -99.0F)), m(sz(kRlLossMetricCount) * 4U);
    const u32* o = a.offsets;
    const u8 *l = a.legal_count, *ch = a.chosen_idx, *w = a.is_win_choice, *k = a.ent_category;
    const float *ol = a.old_logp, *av = a.adv, *aw = a.actor_weight;
    const float *ap = (f & 1) ? a.anchor_cand_logp : N, *ep = (f & 2) ? a.ema_cand_logp : N;
    auto *dp = dl.at<float>(0U), *mp = m.at<float>(0U);
    V71RlLossViews v{z, o, l, ch, w, k, ol, av, aw, ap, ep, N, N, N, dp, N, mp};
    launch_v71_rl_dapo_cispo_kl_loss(c, v);
    return {d2h(dp, sz(c.cand_cap)), d2h(mp, sz(kRlLossMetricCount))};
}

void run_gather(const Arch& s, const Arch& d, const u32* ix, float* dt, V71MbGatherConfig c) {
    const u8 *sp = s.packed_tokens, *sl = s.legal_count, *sc = s.chosen_idx, *sw = s.is_win_choice;
    const i8* sd = s.desc_i8;
    const u32* so = s.offsets;
    const float *ol = s.old_logp, *av = s.adv, *aw = s.actor_weight, *an = s.anchor_cand_logp;
    float *o2 = d.old_logp, *a2 = d.adv, *w2 = d.actor_weight, *n2 = d.anchor_cand_logp;
    u32 *df = d.offsets, *tc = d.d_cursors, *ov = d.d_cursors + 1;
    u8 *dl = d.legal_count, *dc = d.chosen_idx, *dw = d.is_win_choice;
    i8* dd = d.desc_i8;
    V71MbGatherViews g{ix, sp, sd, so, sl, sc, sw, N,  ol, av, aw, N,  N, an, N, N, N, N,  N, dt,
                       dd, df, dl, dc, dw, N,  o2, a2, w2, N,  N,  n2, N, N,  N, N, N, tc, ov};
    launch_v71_gather_unpack_mb(c, g);
}

TEST(V71RlTest, SemiMdpLc1SkipAndGaeContraction) {
    const Vf ov{0.4F, 0.3F, 0.2F, 0.1F, 0,    0,     0,     1,    0.2F, 0.45F, 0.25F, 0.1F, 1, 0,
                0,    0,    0,    0,    0,    1,     0.1F,  0.2F, 0.3F, 0.4F,  1,     0,    0, 0,
                0.4F, 0.3F, 0.2F, 0.1F, 0.2F, 0.45F, 0.25F, 0.1F, 0.1F, 0.2F,  0.3F,  0.4F};
    const Vu8 lc{4, 1, 3, 1, 1, 5, 1, 4, 3, 5};
    Arch a(10U, 64U, 2);
    h2d(a.traj_head, {6, -1, -1, -1, 9, -1, -1, -1});
    h2d(a.prev_dec, {-1, 0, 1, 2, 3, 4, 5, -1, 7, 8});
    h2d(a.legal_count, lc);
    h2d(a.d_ranks4, {1, 2, 3, 4, 1, 2, 3, 4});
    h2d(a.old_value4, ov);
    launch_v71_semi_mdp_gae_grp({2, 10, 1, 0.9F, 0.8F, 12.0F, 0.0F, 1e-4F}, adv_vw(a));
    const Vf adv = d2h(a.adv, 10U), aw = d2h(a.actor_weight, 10U);
    const Vf cw = d2h(a.critic_weight, 10U), ret = d2h(a.ret_v4, 40U);
    for (int d = 0; d < 10; ++d) {
        const bool forced = (lc[sz(d)] == 1U);
        EXPECT_TRUE(
            forced ? (aw[sz(d)] == 0 && cw[sz(d)] == 0 && adv[sz(d)] == 0)
                   : (aw[sz(d)] > 0 && cw[sz(d)] > 0)
        );
    }
    EXPECT_TRUE(near(adv[0], adv[7]) && near(adv[2], adv[8]) && near(adv[5], adv[9]));
    const auto wt12 = V71GrpMarkovTable::w_tilde(12.0F);
    const double u0 = util_c(ov.data(), 12), u1 = util_c(&ov[8], 12), u2 = util_c(&ov[20], 12);
    const double a2 = double{wt12[0]} - u2, a1 = (0.9 * u2 - u1) + 0.72 * a2;
    EXPECT_TRUE(near(ret[20], 1) && near(adv[5], a2, 1e-4) && near(adv[2], a1, 1e-4));
    EXPECT_TRUE(near(adv[0], 0.9 * u1 - u0 + 0.72 * a1, 1e-4));
}

TEST(V71RlTest, KyokuTruncatedGrpAndH3Grp1Loader) {
    const Vf ov{0.35F, 0.30F, 0.20F, 0.15F, 0.25F, 0.35F, 0.25F, 0.15F, 0.50F, 0.25F, 0.15F,
                0.10F, 0.70F, 0.15F, 0.10F, 0.05F, 0.35F, 0.30F, 0.20F, 0.15F, 0.25F, 0.35F,
                0.25F, 0.15F, 0.05F, 0.10F, 0.15F, 0.70F, 0.02F, 0.08F, 0.10F, 0.80F};
    const Vf kg{0.1F, 0.2F, 0.3F, 0.4F, 0.1F, 0.2F, 0.3F, 0.4F, 1, 0, 0, 0, 1, 0, 0, 0,
                0.1F, 0.2F, 0.3F, 0.4F, 0.1F, 0.2F, 0.3F, 0.4F, 1, 0, 0, 0, 1, 0, 0, 0};
    Arch a(8U, 64U, 2);
    h2d(a.traj_head, {3, -1, -1, -1, 7, -1, -1, -1});
    h2d(a.prev_dec, {-1, 0, 1, 2, -1, 4, 5, 6});
    h2d(a.legal_count, Vu8(8U, 4U));
    h2d(a.round_id, {0, 0, 1, 1, 0, 0, 1, 1});
    h2d(a.d_ranks4, {1, 2, 3, 4, 1, 2, 3, 4});
    h2d(a.old_value4, ov);
    h2d(a.kyoku_term_p4, kg);
    launch_v71_semi_mdp_gae_grp({2, 8, 1, 0.9F, 0.85F, 12.0F, 0.6F, 1e-4F}, adv_vw(a, true));
    const Vf adv = d2h(a.adv, 8U), ret = d2h(a.ret_v4, 32U);
    const float pb[4] = {0.46F, 0.12F, 0.18F, 0.24F};
    for (int c = 0; c < 4; ++c) {
        EXPECT_TRUE(near(ret[sz(c)], pb[c]) && near(ret[sz(4 + c)], pb[c]));
    }
    const double u4 = util_c(&ov[4], 12), r1 = util_c(pb, 12) - u4;
    EXPECT_TRUE(near(adv[0], adv[4], 1e-6) && near(adv[1], adv[5], 1e-6) && near(adv[1], r1, 1e-4));
    EXPECT_TRUE(near(adv[0], 0.9 * u4 - util_c(ov.data(), 12) + 0.765 * r1, 1e-4));
    EXPECT_TRUE(near(V71GrpMarkovTable::placement_utility({0.3F, 0.25F, 0.25F, 0.2F}, 12), 2.25));
    RmDir td{fs::temp_directory_path() / ("h3_v71_grp_" + std::to_string(::getpid()))};
    fs::create_directories(td.p);
    const u32 hdr[4] = {u32{kGrpInputDim}, 4U, 2U, u32{kGrpPermCount}};
    Vf w(396U, 0.05F);
    w[372U] = 0.75F;
    std::ofstream(td.p / "s.bin", std::ios::binary)
        .write("H3GRP1\0\0", 8)
        .write(reinterpret_cast<const char*>(hdr), 16)
        .write(reinterpret_cast<const char*>(w.data()), 396 * 4);
    std::ofstream(td.p / "b.bin", std::ios::binary).write("BADMAG\0\00123456789abcdef", 24);
    V71GrpMarkovTable bt, tbl;
    EXPECT_THROW(bt.load_h3grp1(td.p / "b.bin"), std::exception);
    tbl.load_h3grp1(td.p / "s.bin");
    const V71KyokuState st{4U, 0U, 0U, {35000, 25000, 22000, 18000}};
    auto chk = [&](const V71GrpMarkovTable& t) {
        const auto pm = t.predict_perms_seq({st});
        EXPECT_TRUE(t.has_offline_model() && near(std::accumulate(pm.begin(), pm.end(), 0.0), 1));
        for (const auto& r : t.predict_marginals(st)) {
            EXPECT_TRUE(near(double{r[0]} + r[1] + r[2] + r[3], 1.0));
        }
    };
    chk(tbl);
    tbl.record_transitions(std::vector<V71KyokuTransition>(200U, {st, {0U, 1U, 2U, 3U}}));
    tbl.refresh_online_table(16.0F);
    const auto p0 = tbl.seat_placement_probs(st, 0);
    const double sp0 = double{p0[0]} + p0[1] + p0[2] + p0[3];
    EXPECT_TRUE(tbl.online_sample_count() == 800U && p0[0] > 0.70F && near(sp0, 1.0));
    if (const fs::path rp("/home/cachybtw/tmp/v71/ckpts/grp_eb/grp_v71.bin"); fs::exists(rp)) {
        bt.load_h3grp1(rp);
        chk(bt);
        // P0 regression: init_wind seat-permutation equivariance + stateful multi-kyoku GRU.
        const auto m_id = bt.predict_marginals(st);
        const V71KyokuState st_rot{4U, 0U, 0U, {18000, 35000, 25000, 22000}, {3U, 0U, 1U, 2U}};
        const auto m_rot = bt.predict_marginals(st_rot);
        for (std::size_t r = 0U; r < 4U; ++r) {
            EXPECT_NEAR(m_rot[1][r], m_id[0][r], 1.0e-6F);
            EXPECT_NEAR(m_rot[2][r], m_id[1][r], 1.0e-6F);
            EXPECT_NEAR(m_rot[3][r], m_id[2][r], 1.0e-6F);
            EXPECT_NEAR(m_rot[0][r], m_id[3][r], 1.0e-6F);
        }
        const V71KyokuState st0{0U, 0U, 0U, {25000, 25000, 25000, 25000}, {0U, 1U, 2U, 3U}};
        const auto m_seq = bt.predict_marginals_seq({st0, st});
        ASSERT_EQ(m_seq.size(), 2U);
        const auto m_s0 = bt.predict_marginals(st0);
        double seq_vs_stateless = 0.0;
        for (std::size_t s = 0U; s < 4U; ++s) {
            double rsum = 0.0;
            for (std::size_t r = 0U; r < 4U; ++r) {
                EXPECT_NEAR(m_seq[0][s][r], m_s0[s][r], 1.0e-6F);
                rsum += double{m_seq[1][s][r]};
                seq_vs_stateless = std::max(
                    seq_vs_stateless,
                    std::fabs(double{m_seq[1][s][r]} - double{m_id[s][r]})
                );
            }
            EXPECT_NEAR(rsum, 1.0, 1.0e-5);
        }
        EXPECT_GT(seq_vs_stateless, 1.0e-5);
    }
}

TEST(V71RlTest, PerKyokuCrnLooOptimalShrinkageZeroBias) {
    constexpr int kG = 8, kD = 128;
    const float ws[2][4] = {{4.0F, -4.0F, 3.0F, -3.0F}, {-5.0F, 5.0F, -2.5F, 2.5F}};
    const float eps[4] = {-0.30F, -0.10F, 0.10F, 0.30F};
    std::vector<std::int32_t> hd(32U, -1), pr(sz(kD), -1);
    Vu8 rd(sz(kD));
    Vf a0(sz(kD));
    for (int i = 0; i < kD; ++i) {
        const int g = i / 16, s = (i / 4) & 3, r = i & 3;
        rd[sz(i)] = static_cast<u8>(r);
        pr[sz(i)] = (r == 0) ? -1 : (i - 1);
        a0[sz(i)] = ws[g / 4][r] + eps[((s & 1) != 0) ? (3 - (g % 4)) : (g % 4)];
        hd[sz(g * 4 + s)] = (r == 3) ? i : hd[sz(g * 4 + s)];
    }
    Arch a(static_cast<u32>(kD), 64U, kG);
    h2d(a.traj_head, hd);
    h2d(a.prev_dec, pr);
    h2d(a.legal_count, Vu8(sz(kD), 4U));
    h2d(a.round_id, rd);
    h2d(a.adv, a0);
    h2d(a.actor_weight, Vf(sz(kD), 1.0F));
    launch_v71_kyoku_crn_loo_shrink({kG, kD, 4, 1.0F, 0.95F, 12.0F, 0.0F, 1e-4F}, adv_vw(a));
    const Vf a1 = d2h(a.adv, sz(kD));
    for (int g = 0; g < 2; ++g) {
        const auto b0 = a0.cbegin() + g * 64, b1 = a1.cbegin() + g * 64;
        const double m0 = std::accumulate(b0, b0 + 64, 0.0) / 64.0;
        const double m1 = std::accumulate(b1, b1 + 64, 0.0) / 64.0;
        const double q0 = std::inner_product(b0, b0 + 64, b0, 0.0) / 64.0;
        const double q1 = std::inner_product(b1, b1 + 64, b1, 0.0) / 64.0;
        EXPECT_TRUE(near(m0, 0, 1e-6) && near(m1, 0, 1e-5) && q1 - m1 * m1 < 0.25 * (q0 - m0 * m0));
    }
}

TEST(V71RlTest, DrGrpoSigmaSpInvarianceZeroMeanShift) {
    auto run = [](Vf adv, const Vf& lg, bool centered) {
        const int n = 7 + static_cast<int>(lg.size());
        Arch a(static_cast<u32>(n), 64U, 1);
        Vu8 lc{4, 4, 4, 4, 4, 4, 1}, fl(7U, 0U);
        Vf aw{1, 1, 1, 1, 1, 1, 0};
        lc.resize(sz(n), 4U);
        fl.resize(sz(n), kStepFlagIsLeague);
        aw.resize(sz(n), 1.0F);
        adv.insert(adv.end(), lg.begin(), lg.end());
        h2d(a.legal_count, lc);
        h2d(a.step_flags, fl);
        h2d(a.adv, adv);
        h2d(a.actor_weight, aw);
        V71RlAdvConfig cfg{1, n, 1, 1.0F, 0.95F, 12.0F, 0.0F, 1e-4F};
        cfg.use_sigma_sp_centered = centered;
        launch_v71_dr_grpo_norm(cfg, adv_vw(a));
        return d2h(a.adv, sz(n));
    };
    const Vf sp{2, 3, 4, 5, 6, -1}, lg1{1.5F, -2.5F, 3.5F, -0.5F}, lg2{100, -200, 300, -400, 500};
    const Vf o1 = run({2, 3, 4, 5, 6, -1, 0}, lg1, false);
    const Vf o2 = run({2, 3, 4, 5, 6, -1, 50}, lg2, false);
    const Vf c1 = run({2, 3, 4, 5, 6, -1, 0}, lg1, true);
    const Vf c2 = run({2, 3, 4, 5, 6, -1, 50}, lg2, true);
    const double inv_s = 1.0 / std::sqrt(91.0 / 6.0);
    EXPECT_TRUE(o1[6] == 0 && o2[6] == 0 && c1[6] == 0 && c2[6] == 0);
    auto chk = [](const Vf& o, std::size_t off, const Vf& ref, double sc, const Vf* sp_cmp) {
        for (std::size_t i = 0U; i < ref.size(); ++i) {
            EXPECT_TRUE(
                near(o[off + i], ref[i] * sc) && (!sp_cmp || near(o[i], (*sp_cmp)[i], 1e-6))
            );
        }
    };
    chk(o1, 0U, sp, inv_s, &o2);
    chk(o1, 7U, lg1, inv_s, N);
    chk(o2, 7U, lg2, inv_s, N);
    chk(c1, 0U, sp, 1.0, &c2);
    chk(c1, 7U, lg1, 1.0, N);
    chk(c2, 7U, lg2, 1.0, N);
}

TEST(V71RlTest, DualAnchorEmaBcReverseKlGradcheck) {
    const Vu8 lc{1, 4, 5, 6}, ch{0, 2, 1, 3};
    Vf z(16U), lbc(16U), lem(16U);
    Vd zd(16U), tmp;
    for (int i = 0; i < 16; ++i) {
        const auto t = static_cast<float>(i + 1);
        zd[sz(i)] = z[sz(i)] = 0.85F * std::sin(0.61F * t);
        lbc[sz(i)] = 0.75F * std::cos(0.47F * (t + 1.0F));
        lem[sz(i)] = 0.65F * std::sin(0.83F * (t + 2.0F));
    }
    for (int b = 0, o = 0; b < 4; o += lc[sz(b)], ++b) {
        const int n = lc[sz(b)];
        const double lb = softmax_ref(&lbc[sz(o)], n, tmp), le = softmax_ref(&lem[sz(o)], n, tmp);
        for (int k = 0; k < n; ++k) {
            lbc[sz(o + k)] = F(double{lbc[sz(o + k)]} - lb);
            lem[sz(o + k)] = F(double{lem[sz(o + k)]} - le);
        }
    }
    Arch a = loss_arch(lc, ch, Vf(4U, 0.0F), {0, 1, 1, 1});
    h2d(a.anchor_cand_logp, lbc);
    h2d(a.ema_cand_logp, lem);
    V71RlLossConfig cfg{4, 16, 0.2F, 0.28F, false, 0.35F, 0.25F, 0, 0, 0, 0, 0, false};
    cfg.ent_kan_coef = 0.0F;
    const auto [dl, met] = run_loss(cfg, a, dev_f(z).at<float>(0U), 3);
    EXPECT_TRUE(dl[0] == 0.0F && met[kRlMetExactAnchorKl] > 0.0F && met[kRlMetExactEmaKl] > 0.0F);
    auto eval = [&](int idx, double v) {
        zd[sz(idx)] = v;
        double tot = 0.0;
        for (int b = 1, o = 1; b < 4; o += lc[sz(b)], ++b) {
            const double lse = softmax_ref(&zd[sz(o)], lc[sz(b)], tmp);
            for (int k = 0; k < static_cast<int>(lc[sz(b)]); ++k) {
                const double lp = zd[sz(o + k)] - lse;
                tot += tmp[sz(k)] * (0.35 * (lp - lbc[sz(o + k)]) + 0.25 * (lp - lem[sz(o + k)]));
            }
        }
        return tot / 3.0;
    };
    double ma = 0.0, mr = 0.0;
    for (int i = 1; i < 16; ++i) {
        const double o = zd[sz(i)], fd = (eval(i, o + 1e-3) - eval(i, o - 1e-3)) / 2e-3;
        zd[sz(i)] = o;
        ma = std::max(ma, std::fabs(double{dl[sz(i)]} - fd));
        mr = std::max(mr, std::fabs(fd));
    }
    EXPECT_TRUE(ma < 1e-4 && ma / std::max(mr, 1e-12) < 1e-3);
}

TEST(V71RlTest, DapoClipHigherAndCispoGradients) {
    const Vf z3{-0.7F, 0.5F, 0.9F, -0.2F, -0.7F, 0.5F, 0.9F, -0.2F, -0.7F, 0.5F, 0.9F, -0.2F};
    const Vf adv3{1.2F, 1.5F, -1.4F};
    Vd p;
    const double lpc = double{z3[2]} - softmax_ref(z3.data(), 4, p);
    const Vf ol1{F(lpc - std::log(1.25)), F(lpc - std::log(1.32)), F(lpc - std::log(0.75))};
    Arch a = loss_arch({4, 4, 4}, {2, 2, 2}, ol1, {1, 1, 1});
    h2d(a.adv, adv3);
    GpuArena dz = dev_f(z3);
    V71RlLossConfig cfg{3, 12, 0.20F, 0.28F, false, 0, 0, 0, 0, 0, 0, 0, false};
    cfg.ent_kan_coef = 0.0F;
    const auto [dl, m] = run_loss(cfg, a, dz.at<float>(0U));
    const double k3_ref = (1.25 - 1.0 - std::log(1.25)) + (1.32 - 1.0 - std::log(1.32)) +
        (0.75 - 1.0 - std::log(0.75));
    EXPECT_TRUE(near(m[kRlMetEp0InitKl], k3_ref, 1e-5));
    for (int k = 0; k < 4; ++k) {
        const double d = 0.5 * (p[sz(k)] - (k == 2));
        EXPECT_TRUE(near(dl[sz(k)], d) && dl[sz(4 + k)] == 0.0F && dl[sz(8 + k)] == 0.0F);
    }
    EXPECT_TRUE(std::fabs(dl[2]) > 0.1F && m[kRlMetClipHiFrac] == 1 && m[kRlMetClipLoFrac] == 1);
    cfg.use_cispo = true;
    h2d(a.old_logp, {F(lpc - std::log(1.25)), F(lpc - std::log(1.60)), F(lpc - std::log(0.55))});
    const auto [dlc, mc] = run_loss(cfg, a, dz.at<float>(0U));
    const double cr[3] = {1.25, 1.28, 0.80};
    for (int i = 0; i < 12; ++i) {
        const int b = i / 4, k = i & 3;
        EXPECT_TRUE(near(dlc[sz(i)], (1.0 / 3.0) * cr[b] * adv3[sz(b)] * (p[sz(k)] - (k == 2))));
    }
    EXPECT_TRUE(std::fabs(dlc[6]) > 0.1F && mc[kRlMetActorRows] == 3.0F);
}

TEST(V71RlTest, WinMaskedPerCategoryEntropy) {
    const Vf zr{-0.8F, 0.4F, 1.3F, -0.2F};
    Vd p;
    double H = 0.0, lse = softmax_ref(zr.data(), 4, p);
    Vf z4(16U);
    for (int i = 0; i < 16; ++i) {
        z4[sz(i)] = zr[sz(i & 3)];
        H -= (i < 4) ? (p[sz(i)] * (double{zr[sz(i)]} - lse)) : 0.0;
    }
    Arch a = loss_arch({4, 4, 4, 4}, {0, 0, 0, 0}, Vf(4U, F(zr[0] - lse)), {1, 1, 1, 1});
    h2d(a.is_win_choice, {0, 0, 0, 1});
    h2d(a.ent_category, {kEntCatDiscard, kEntCatCall, kEntCatRiichi, kEntCatDiscard});
    const V71RlLossConfig cfg{4, 16, 0.2F, 0.28F, false, 0, 0, 0.1F, 0.2F, 0.3F, 0, 0, false};
    const auto [dl, m] = run_loss(cfg, a, dev_f(z4).at<float>(0U));
    const double coef[3] = {0.1, 0.2, 0.3};
    for (int i = 0; i < 12; ++i) {
        const int b = i / 4, k = i & 3;
        EXPECT_TRUE(near(dl[sz(i)], 0.25 * coef[b] * p[sz(k)] * (double{zr[sz(k)]} - lse + H)));
    }
    EXPECT_TRUE(dl[12] == 0.0F && dl[13] == 0.0F && dl[14] == 0.0F && dl[15] == 0.0F);
    EXPECT_TRUE(near(dl[6] / dl[2], 2.0, 1e-4) && near(dl[10] / dl[2], 3.0, 1e-4));
    EXPECT_TRUE(m[kRlMetWinChoiceCnt] == 1 && m[kRlMetEntDiscCnt] == 1 && m[kRlMetEntCallCnt] == 1);
    EXPECT_TRUE(m[kRlMetEntRiiCnt] == 1.0F && near(m[kRlMetEp0InitKl], 0.0, 1e-7));
}

TEST(V71RlTest, SelfPlayAndM4PfspRolloutZeroEp0InitKl) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    const V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    V71PolicyParams actor(cfg, kFp32), opp(cfg, kFp32);
    actor.init_seeded(0x7108ULL);
    V71PolicyRunner runner(8U << 20U, false);
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = ecfg.crn_round_wall_key = true;
    mahcu::CudaBatch sp_batch(ts.view, ecfg, 4, 0x71A0ULL);
    Arch arch(16384U, 16384U * 20U, 20);
    V71RolloutCollector sp_col(cfg, 4, kFp32);
    const std::uint64_t seeds[4] = {0x101ULL, 0x102ULL, 0x103ULL, 0x104ULL};
    const auto sp = sp_col.collect_self_play(sp_batch, actor, runner, arch, seeds, 0x2026ULL, 1.0F);
    ASSERT_TRUE(sp.decisions > 0U && sp.cand_overflows == 0U && sp.games_completed == 4);
    sp_col.compute_ref_cand_logp(actor, runner, arch, sp.decisions, arch.anchor_cand_logp);
    const int n_sp = static_cast<int>(sp.decisions), mb = std::min(64, n_sp);
    const int cap = compute_safe_cand_cap(mb);
    launch_v71_semi_mdp_gae_grp({4, n_sp, 1, 1.0F, 0.95F, 12.0F, 0.0F, 1e-4F}, adv_vw(arch));
    std::vector<u32> idx(sz(mb));
    std::iota(idx.begin(), idx.end(), 0U);
    GpuArena idx_b(sz(mb) * 4U), tok(sz(mb * kTokenCount * kTokenWidth) * 4U);
    h2d(idx_b.at<u32>(0U), idx);
    Arch md(static_cast<u32>(mb), static_cast<u32>(cap), 1);
    run_gather(arch, md, idx_b.at<u32>(0U), tok.at<float>(0U), {mb, cap});
    const auto cur = d2h(md.d_cursors, 2U);
    ASSERT_TRUE(cur[1] == 0U && cur[0] > 0U);
    V71PolicyTrainer tr(8U << 20U, false);
    V71TrainWorkspace tws(cfg, mb, cap, kFp32);
    const float* tp = tok.at<float>(0U);
    const int tc = static_cast<int>(cur[0]);
    tr.forward(actor, tws, {tp, md.desc_i8, md.offsets, md.legal_count, N, mb, tc, cap});
    V71RlLossConfig lcfg{mb, cap, 0.2F, 0.28F, false, 0.04F, 0, 0, 0, 0, 0, 0, false};
    lcfg.ent_kan_coef = 0.0F;
    const Vf m = run_loss(lcfg, md, tws.logits, 1).second;
    EXPECT_TRUE(m[kRlMetActorRows] > 0 && m[kRlMetEp0InitKl] < 1e-6F * m[kRlMetActorRows]);
    EXPECT_LT(m[kRlMetExactAnchorKl], 1e-6F * std::max(m[kRlMetActiveWeight], 1.0F));
    RmDir td{fs::temp_directory_path() / ("h3_v71_pfsp_" + std::to_string(::getpid()))};
    fs::create_directories(td.p);
    V71CheckpointMeta meta{};
    meta.config = cfg;
    V71PfspPool pool(td.p, kFp32);
    const char* nms[3] = {"r.safetensors", "m.safetensors", "h.safetensors"};
    pool.register_anchor(td.p / "a.safetensors", &actor);
    for (int k = 0; k < 3; ++k) {
        opp.init_seeded(std::uint64_t{0x7109U} + static_cast<std::uint64_t>(k));
        save_v71_checkpoint(td.p / nms[k], opp, N, meta);
        pool.register_snapshot(td.p / nms[k], static_cast<std::uint64_t>(k + 1) * 5U, k == 1);
    }
    pool.record_cohort_result("h.safetensors", 32, 3.4);
    const auto cs = pool.sample_sub_cohorts(16, 4, 0x999ULL);
    ASSERT_EQ(cs.size(), 4U);
    V71LeagueRolloutCollector lc_col(cfg, 4, kFp32);
    const auto lg = lc_col.collect_pfsp_cohorts(ts.view, actor, runner, arch, cs, 0x3030ULL, 1, 4);
    ASSERT_TRUE(lg.total_games == 16 && lg.focal_decisions > 0U && lg.cand_overflows == 0U);
    const std::size_t td_n = sz(sp.decisions) + sz(lg.focal_decisions);
    const auto fl = d2h(arch.step_flags, td_n), st = d2h(arch.seat, td_n);
    const auto sl = d2h(arch.slot, td_n);
    std::array<u32, 16> sm{};
    for (std::size_t d = 0U; d < sp.decisions; ++d) {
        EXPECT_EQ(fl[d] & kStepFlagIsLeague, 0);
    }
    for (std::size_t d = sp.decisions; d < td_n; ++d) {
        EXPECT_TRUE((fl[d] & kStepFlagIsLeague) != 0U && sl[d] >= 4U && sl[d] < 20U);
        sm[sz(sl[d] - 4U)] |= (1U << static_cast<u32>(st[d]));
    }
    for (u32 mk : sm) {
        EXPECT_TRUE(mk != 0U && (mk & (mk - 1U)) == 0U);
    }
}

TEST(V71RlTest, SafeCandCapOverflowAndStickyNanRecovery) {
    auto sc = compute_safe_cand_cap;
    EXPECT_TRUE(sc(0) == 40 && sc(1) == kMaxLegalCandsV71 && sc(64) == 64 * kMaxLegalCandsV71);
    Arch src(5U, 24U, 1), md(5U, 26U, 1);
    h2d(src.offsets, {0U, 4U, 9U, 15U, 18U});
    h2d(src.legal_count, {4, 5, 6, 3, 5});
    h2d(src.desc_i8, std::vector<i8>(sz(23 * kActionWidth), 7));
    h2d(src.anchor_cand_logp, Vf(23U, -1.5F));
    h2d(md.desc_i8, std::vector<i8>(sz(26 * kActionWidth), i8{0x5A}));
    h2d(md.anchor_cand_logp, Vf(26U, -777.0F));
    GpuArena rb(20U), tok(sz(5 * kTokenCount * kTokenWidth) * 4U);
    h2d(rb.at<u32>(0U), {0U, 1U, 2U, 3U, 4U});
    run_gather(src, md, rb.at<u32>(0U), tok.at<float>(0U), {5, 10});
    const auto cur = d2h(md.d_cursors, 2U);
    EXPECT_TRUE(cur[1] > 0U && cur[0] <= 10U);
    const auto gd = d2h(md.desc_i8, sz(26 * kActionWidth));
    const auto ga = d2h(md.anchor_cand_logp, 26U);
    EXPECT_EQ(std::count(ga.begin() + 10, ga.end(), -777.0F), 16);
    EXPECT_EQ(std::count(gd.begin() + 10 * kActionWidth, gd.end(), i8{0x5A}), 16 * kActionWidth);
    V71PolicyParams params(V71ModelConfig::v71_tiny_test(), kFp32);
    params.init_seeded(0x7109ULL);
    Vf w0, w1, bg(params.total_numel(), 0.05F);
    params.copy_f32_to_host(w0);
    V71OptimState optim(params);
    V71PolicyTrainer tr(8U << 20U, false);
    auto step_g = [&](float g17) {
        bg[17U] = g17;
        h2d(optim.grad_base(), bg);
        tr.optimizer_step(params, optim, V71OptimConfig{});
        params.copy_f32_to_host(w1);
        return d2h(optim.nonfinite_flag(), 1U)[0];
    };
    EXPECT_TRUE(step_g(std::numeric_limits<float>::quiet_NaN()) != 0U && w1 == w0);
    EXPECT_TRUE(std::ranges::all_of(w1, static_cast<bool (*)(float)>(std::isfinite)));
    EXPECT_TRUE(step_g(0.05F) == 0U && w1 != w0);
}

TEST(V71RlTest, ChordPolicyOnlyIsolationAndEmaUpdate) {
    const Vf hz{-0.6F, 0.2F, 0.9F, -0.3F, 0.0F, 0.0F};
    Vd p0;
    const double lse0 = softmax_ref(hz.data(), 4, p0);
    Arch a = loss_arch({4, 2}, {1, 1}, {F(hz[1] - lse0), F(-std::numbers::ln2)}, {1, 1});
    std::vector<i8> hd(96U, 0);
    for (int r = 0; r < 6; ++r) {
        hd[sz(r * 16)] = hd[sz(r * 16 + 3)] = static_cast<i8>(r);
        hd[sz(r * 16 + 1)] = 1;
    }
    h2d(a.desc_i8, hd);
    V71RlLossConfig cfg{2, 6, 0.2F, 0.28F, false, 0, 0, 0, 0, 0, 0.0F, 0.5F, false};
    cfg.ent_kan_coef = 0.0F;
    cfg.chord_off_policy = false;
    const auto [dl_on, m_on] = run_loss(cfg, a, dev_f(hz).at<float>(0U));
    EXPECT_TRUE(m_on[kRlMetChordLoss] == 0.0F && std::ranges::all_of(dl_on, [](float x) {
                    return x == 0.0F;
                }));
    cfg.chord_off_policy = true;
    const auto [dl, m] = run_loss(cfg, a, dev_f(hz).at<float>(0U));
    const double phi0 = p0[1] * (1.0 - p0[1]);
    const double loss_ref = 0.5 * (phi0 * (lse0 - double{hz[1]}) + 0.25 * std::numbers::ln2);
    EXPECT_TRUE(
        near(m[kRlMetChordLoss], loss_ref, 1e-5) && near(dl[4], 0.03125) && near(dl[5], -0.03125)
    );
    for (int k = 0; k < 4; ++k) {
        EXPECT_TRUE(near(dl[sz(k)], 0.25 * phi0 * (p0[sz(k)] - (k == 1 ? 1.0 : 0.0))));
    }
    V71PolicyParams params(V71ModelConfig::v71_tiny_test(), kFp32);
    params.init_seeded(0x710AULL);
    Vf w0, w1;
    params.copy_f32_to_host(w0);
    GpuArena tok = dev_f(Vf(sz(2 * kTokenCount * kTokenWidth), 0.1F));
    V71PolicyTrainer tr(8U << 20U, false);
    V71TrainWorkspace tws(params.config(), 2, 6, kFp32);
    V71OptimState optim(params);
    const V71ForwardInputs fin{tok.at<float>(0U), a.desc_i8, a.offsets, a.legal_count, N, 2, 6, 6};
    tr.forward(params, tws, fin);
    GpuArena d_dl = dev_f(run_loss(cfg, a, tws.logits).first);
    tr.backward(params, tws, optim, fin, {d_dl.at<float>(0U)});
    V71OptimConfig ocfg{};
    ocfg.weight_decay = 0.0F;
    ocfg.cautious = false;
    tr.optimizer_step(params, optim, ocfg);
    params.copy_f32_to_host(w1);
    float cd = 0.0F, sd = 0.0F;
    for (const auto& sp : params.specs()) {
        for (std::size_t k = 0U; k < sp.numel; ++k) {
            const float df = std::fabs(w1[sp.offset_elems + k] - w0[sp.offset_elems + k]);
            cd = (sp.lr_group == LrGroup::Critic) ? std::max(cd, df) : cd;
            sd = (sp.lr_group == LrGroup::Scorer) ? std::max(sd, df) : sd;
        }
    }
    EXPECT_TRUE(cd == 0.0F && sd > 1e-6F);
    Vf ema0(1027U), src(1027U);
    for (std::size_t i = 0U; i < 1027U; ++i) {
        ema0[i] = std::sin(0.13F * static_cast<float>(i + 1U));
        src[i] = std::cos(0.29F * static_cast<float>(i + 2U));
    }
    GpuArena de = dev_f(ema0), ds = dev_f(src);
    launch_v71_ema_update(de.at<float>(0U), ds.at<float>(0U), 1027U, 0.995F);
    const Vf ema1 = d2h(de.at<float>(0U), 1027U);
    for (std::size_t i = 0U; i < 1027U; ++i) {
        EXPECT_TRUE(near(ema1[i], 0.995F * ema0[i] + 0.005F * src[i], 1e-6));
    }
}

TEST(V71RlTest, WaveRl1KyokuSummaryRefPairAndSkipCriticParity) {
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    mahcu::EngineConfig ec{};
    ec.fused_riichi = true;
    mahcu::CudaBatch sp_batch(ts.view, ec, 4, 0x9101ULL);
    const auto cfg = V71ModelConfig::v71_tiny_test();
    V71PolicyParams actor(cfg, kFp32), ema(cfg, kFp32);
    actor.init_seeded(0x9102ULL);
    ema.init_seeded(0x9103ULL);
    V71PolicyRunner runner(8U << 20U, false);
    Arch arch(8192U, 8192U * 20U, 8);
    V71RolloutCollector sp_col(cfg, 4, kFp32);
    const std::uint64_t seeds[4] = {0x501ULL, 0x502ULL, 0x503ULL, 0x504ULL};
    const auto sp = sp_col.collect_self_play(sp_batch, actor, runner, arch, seeds, 0x9104ULL, 1.0F);
    ASSERT_GT(sp.decisions, 16U);

    // 1. Bit-exact parity: launch_v71_extract_kyoku_summary vs full gather_unpack_mb.
    const int n_chk = std::min(32, static_cast<int>(sp.decisions));
    const int cap = compute_safe_cand_cap(n_chk);
    std::vector<u32> idx(sz(n_chk));
    std::iota(idx.begin(), idx.end(), 0U);
    GpuArena idx_b(sz(n_chk) * 4U), tok_b(sz(n_chk * kTokenCount * kTokenWidth) * 4U);
    GpuArena sum_b(sz(n_chk) * sizeof(V71KyokuTokenSummary));
    h2d(idx_b.at<u32>(0U), idx);
    Arch md(static_cast<u32>(n_chk), static_cast<u32>(cap), 1);
    run_gather(arch, md, idx_b.at<u32>(0U), tok_b.at<float>(0U), {n_chk, cap});
    launch_v71_extract_kyoku_summary(
        arch.packed_tokens,
        idx_b.at<u32>(0U),
        sum_b.at<V71KyokuTokenSummary>(0U),
        n_chk
    );
    const Vf h_tok = d2h(tok_b.at<float>(0U), sz(n_chk * kTokenCount * kTokenWidth));
    const auto h_sum = d2h(sum_b.at<V71KyokuTokenSummary>(0U), sz(n_chk));
    for (int i = 0; i < n_chk; ++i) {
        const float* tk = h_tok.data() + sz(i) * 2496U;
        const auto& sm = h_sum[sz(i)];
        EXPECT_FLOAT_EQ(sm.honba_raw, tk[2444]);
        EXPECT_FLOAT_EQ(sm.kyotaku_raw, tk[2445]);
        for (int q = 0; q < 4; ++q) {
            const float* sr = tk + sz(34 + q) * 64U;
            EXPECT_FLOAT_EQ(sm.score_raw[q], sr[13]);
            u8 ref_w = 4U;
            for (u8 w = 0U; w < 4U; ++w) {
                if (sr[8 + w] > 0.5F) {
                    ref_w = w;
                    break;
                }
            }
            EXPECT_EQ(sm.init_wind_code[q], ref_w);
        }
    }

    // 2. Bit-exact parity: compute_ref_cand_logp_pair vs two compute_ref_cand_logp calls.
    GpuArena lp0_ref(sz(sp.candidates) * 4U), lp1_ref(sz(sp.candidates) * 4U);
    sp_col.compute_ref_cand_logp(actor, runner, arch, sp.decisions, lp0_ref.at<float>(0U));
    sp_col.compute_ref_cand_logp(ema, runner, arch, sp.decisions, lp1_ref.at<float>(0U));
    sp_col.compute_ref_cand_logp_pair(
        actor,
        arch.anchor_cand_logp,
        ema,
        arch.ema_cand_logp,
        runner,
        arch,
        sp.decisions
    );
    const Vf r0 = d2h(lp0_ref.at<float>(0U), sp.candidates);
    const Vf r1 = d2h(lp1_ref.at<float>(0U), sp.candidates);
    const Vf p0 = d2h(arch.anchor_cand_logp, sp.candidates);
    const Vf p1 = d2h(arch.ema_cand_logp, sp.candidates);
    for (std::size_t k = 0U; k < sp.candidates; ++k) {
        EXPECT_FLOAT_EQ(p0[k], r0[k]);
        EXPECT_FLOAT_EQ(p1[k], r1[k]);
    }
    // Verify host legal_count zero-sync path matches device-synced path bit-for-bit.
    const Vu8 h_lc_all = d2h(arch.legal_count, sp.decisions);
    cuda_check(cudaMemset(arch.anchor_cand_logp, 0, sz(sp.candidates) * 4U), "z_hlc0");
    cuda_check(cudaMemset(arch.ema_cand_logp, 0, sz(sp.candidates) * 4U), "z_hlc1");
    sp_col.compute_ref_cand_logp_pair(
        actor,
        arch.anchor_cand_logp,
        ema,
        arch.ema_cand_logp,
        runner,
        arch,
        sp.decisions,
        nullptr,
        h_lc_all.data()
    );
    const Vf p0_hlc = d2h(arch.anchor_cand_logp, sp.candidates);
    const Vf p1_hlc = d2h(arch.ema_cand_logp, sp.candidates);
    for (std::size_t k = 0U; k < sp.candidates; ++k) {
        EXPECT_FLOAT_EQ(p0_hlc[k], r0[k]);
        EXPECT_FLOAT_EQ(p1_hlc[k], r1[k]);
    }

    // 3. Bit-exact logits parity when run_critic=false vs run_critic=true.
    const auto cur = d2h(md.d_cursors, 2U);
    const int tc = static_cast<int>(cur[0]);
    ASSERT_GT(tc, 0);
    V71PolicyTrainer tr(8U << 20U, false);
    V71TrainWorkspace tws(cfg, n_chk, cap, kFp32);
    V71ForwardInputs
        fi{tok_b.at<float>(0U), md.desc_i8, md.offsets, md.legal_count, N, n_chk, tc, cap};
    fi.run_critic = true;
    tr.forward(actor, tws, fi);
    const Vf lg_full = d2h(tws.logits, sz(tc));
    fi.run_critic = false;
    fi.run_value_hl = false;
    fi.run_belief_b12 = false;
    fi.run_belief_b3 = false;
    tr.forward(actor, tws, fi);
    const Vf lg_skip = d2h(tws.logits, sz(tc));
    for (int k = 0; k < tc; ++k) {
        EXPECT_FLOAT_EQ(lg_skip[sz(k)], lg_full[sz(k)]);
    }

    // 4. Compacted opponent critic in collect_pfsp_cohorts populates seen & finite logits.
    V71LeagueRolloutCollector lc_col(cfg, 4, kFp32);
    const std::vector<V71LeagueSubCohort> cs{{&ema, "ema", 4, 0}};
    const auto lg = lc_col.collect_pfsp_cohorts(ts.view, actor, runner, arch, cs, 0x9105ULL, 1, 4);
    ASSERT_GT(lg.focal_decisions, 0U);
    const std::size_t base_cidx = sz(4) * 4U * sz(kCrnKeyCount);
    const std::size_t opp_cnt = sz(4) * 4U * sz(kCrnKeyCount);
    const auto seen = d2h(arch.crn_opp_seen + base_cidx, opp_cnt);
    const Vf ov4 = d2h(arch.crn_opp_v4_logits + base_cidx * 4U, opp_cnt * 4U);
    int seen_n = 0;
    for (std::size_t i = 0U; i < opp_cnt; ++i) {
        if (seen[i] != 0U) {
            ++seen_n;
            for (std::size_t l = 0U; l < 4U; ++l) {
                EXPECT_TRUE(std::isfinite(ov4[i * 4U + l]));
            }
        }
    }
    EXPECT_GT(seen_n, 0);
}

TEST(V71RlTest, WaveRl3GpuCriticFifoBitExactParity) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    cfg.is_priv_critic = true;
    cfg.enable_belief_heads = false;

    V71PolicyParams p_cpu(cfg, kFp32), e_cpu(cfg, kFp32), p_gpu(cfg, kFp32), e_gpu(cfg, kFp32);
    p_cpu.init_seeded(0xC301ULL);
    cuda_check(
        cudaMemcpy(
            p_gpu.f32_base(),
            p_cpu.f32_base(),
            p_cpu.total_numel() * 4U,
            cudaMemcpyDeviceToDevice
        ),
        "copy p_gpu"
    );
    cuda_check(
        cudaMemcpy(
            e_cpu.f32_base(),
            p_cpu.f32_base(),
            p_cpu.total_numel() * 4U,
            cudaMemcpyDeviceToDevice
        ),
        "copy e_cpu"
    );
    cuda_check(
        cudaMemcpy(
            e_gpu.f32_base(),
            p_cpu.f32_base(),
            p_cpu.total_numel() * 4U,
            cudaMemcpyDeviceToDevice
        ),
        "copy e_gpu"
    );
    V71OptimState o_cpu(p_cpu), o_gpu(p_gpu);

    V71CriticReplayFifo f_cpu(3, V71CriticFifoMode::Cpu);
    V71CriticReplayFifo f_gpu(3, V71CriticFifoMode::Gpu);
    ASSERT_FALSE(f_cpu.is_gpu_resident());
    ASSERT_TRUE(f_gpu.is_gpu_resident());

    constexpr u32 kN = 48U;
    Arch arch(kN, kN * 4U, 4);
    cudaStream_t st = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "fifo test stream");

    for (u32 gen = 0U; gen < 4U; ++gen) {
        Vu8 h_lc(kN), h_ptok(sz(kN) * kPackedTokenBytesV71);
        Vf h_cw(kN), h_priv(sz(kN) * sz(kPrivFeatDim)), h_ret(sz(kN) * 4U);
        Vf h_qp(sz(kN) * 4U), h_sd(kN);
        for (u32 i = 0U; i < kN; ++i) {
            h_lc[i] = static_cast<u8>((i % 5U == 0U) ? 1U : 4U);
            h_cw[i] = (i % 7U == 0U) ? 0.0F : (0.5F + 0.1F * static_cast<float>((i + gen) % 4U));
            for (std::size_t j = 0U; j < kPackedTokenBytesV71; ++j) {
                h_ptok[sz(i) * kPackedTokenBytesV71 + j] =
                    static_cast<u8>((i * 13U + gen * 29U + j * 7U) & 0x3FU);
            }
            for (std::size_t j = 0U; j < sz(kPrivFeatDim); ++j) {
                h_priv[sz(i) * sz(kPrivFeatDim) + j] =
                    0.01F * static_cast<float>((static_cast<int>(i + j + gen) % 17) - 8);
            }
            const float a0 = 0.25F + 0.05F * static_cast<float>((i + gen) % 3U);
            h_ret[sz(i) * 4U + 0U] = a0;
            h_ret[sz(i) * 4U + 1U] = 0.25F;
            h_ret[sz(i) * 4U + 2U] = 0.25F;
            h_ret[sz(i) * 4U + 3U] = 0.75F - a0;
            // Include invalid sum <= 0.5 edge case on i % 6 == 0.
            const float qv = (i % 6U == 0U) ? 0.05F : 0.25F;
            for (std::size_t c = 0U; c < 4U; ++c) {
                h_qp[sz(i) * 4U + c] = qv;
            }
            // Exercise both raw-points (|r| > 10) scaling, small normalized, and NaN zeroing.
            h_sd[i] = (i % 9U == 0U)
                ? std::numeric_limits<float>::quiet_NaN()
                : ((i % 3U == 0U) ? (12000.0F * (i % 2U == 0U ? 1.0F : -1.0F))
                                  : (0.2F * static_cast<float>(static_cast<int>(i % 5U) - 2)));
        }
        cuda_check(
            cudaMemcpyAsync(
                arch.packed_tokens,
                h_ptok.data(),
                h_ptok.size(),
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d ptok"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.priv_f32,
                h_priv.data(),
                h_priv.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d priv"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.ret_v4,
                h_ret.data(),
                h_ret.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d ret"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.kyoku_start_p4,
                h_qp.data(),
                h_qp.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d qp"
        );
        cuda_check(
            cudaMemcpyAsync(
                arch.kyoku_score_delta,
                h_sd.data(),
                h_sd.size() * 4U,
                cudaMemcpyHostToDevice,
                st
            ),
            "h2d sd"
        );
        f_cpu.push_from_archive(arch, kN, h_lc.data(), h_cw.data(), st);
        f_gpu.push_from_archive(arch, kN, h_lc.data(), h_cw.data(), st);
        EXPECT_EQ(f_gpu.num_slices(), f_cpu.num_slices());
        EXPECT_EQ(f_gpu.total_samples(), f_cpu.total_samples());
    }
    EXPECT_EQ(f_gpu.num_slices(), 3U);

    V71PpoOptions opt{};
    opt.minibatch = 16;
    opt.critic_steps_per_gen = 2;
    opt.critic_warmup_gens = 0;
    const V71RlPhaseValues ph{};
    V71PolicyTrainer tr(8U << 20U, false);
    V71TrainWorkspace tws(cfg, 16, 0, kFp32);

    const auto d_cpu =
        f_cpu.train_generation(opt, ph, 3ULL, 10ULL, 0x777ULL, p_cpu, e_cpu, o_cpu, tr, tws, st);
    const auto d_gpu =
        f_gpu.train_generation(opt, ph, 3ULL, 10ULL, 0x777ULL, p_gpu, e_gpu, o_gpu, tr, tws, st);
    cuda_check(cudaStreamDestroy(st), "destroy fifo stream");

    EXPECT_EQ(d_gpu.steps_completed, d_cpu.steps_completed);
    EXPECT_EQ(d_gpu.nonfinite_skips, d_cpu.nonfinite_skips);
    EXPECT_NEAR(d_gpu.mean_ce_loss, d_cpu.mean_ce_loss, 1.0e-6);
    EXPECT_NEAR(d_gpu.mean_hl_loss, d_cpu.mean_hl_loss, 1.0e-6);
    EXPECT_NEAR(d_gpu.last_grad_norm, d_cpu.last_grad_norm, 1.0e-6);
    const Vf w_cpu = d2h(p_cpu.f32_base(), p_cpu.total_numel());
    const Vf w_gpu = d2h(p_gpu.f32_base(), p_gpu.total_numel());
    const Vf ew_cpu = d2h(e_cpu.f32_base(), e_cpu.total_numel());
    const Vf ew_gpu = d2h(e_gpu.f32_base(), e_gpu.total_numel());
    for (std::size_t i = 0U; i < w_cpu.size(); ++i) {
        EXPECT_NEAR(w_gpu[i], w_cpu[i], 1.0e-6F);
        EXPECT_NEAR(ew_gpu[i], ew_cpu[i], 1.0e-6F);
    }
}

TEST(V71RlTest, WaveRl3EvalGpuKernelsBitExactParity) {
    constexpr int kG = 32;
    constexpr int kCapAct = 512;
    std::vector<std::uint16_t> h_slot(kG);
    Vu8 h_seat(kG), h_lc(kG), h_flags(kG), h_round(kG);
    std::vector<u32> h_off(kG);
    std::vector<i8> h_desc(sz(kCapAct) * 16U, i8{0});
    u32 cur_off = 0U;
    for (int d = 0; d < kG; ++d) {
        h_slot[sz(d)] = static_cast<std::uint16_t>(kG - 1 - d);
        h_seat[sz(d)] = static_cast<u8>(d & 3);
        h_lc[sz(d)] = static_cast<u8>((d % 5 == 0) ? 1 : (2 + (d % 4)));
        h_flags[sz(d)] = static_cast<u8>((d % 3 == 0) ? kStepFlagOppRiichi : 0U);
        h_round[sz(d)] = static_cast<u8>(d % 8);
        h_off[sz(d)] = cur_off;
        for (int k = 0; k < static_cast<int>(h_lc[sz(d)]); ++k) {
            const std::size_t cr = sz(cur_off + static_cast<u32>(k)) * 16U;
            h_desc[cr + 0U] = static_cast<i8>((d * 7 + k * 3 + 1) & 0x7F);
            // Cover pass(0), tedashi(1), tsumogiri(2), riichi(3), chi/pon/kan(4..6), ron(9), tsumo(10).
            static constexpr i8 kKinds[] = {0, 1, 2, 3, 4, 5, 6, 9, 10};
            h_desc[cr + 1U] = kKinds[(d + k * 2) % 9];
            h_desc[cr + 2U] = static_cast<i8>((d + k) % 4);
        }
        cur_off += h_lc[sz(d)];
    }

    // Build synthetic logits for all candidates (including NaN and ties).
    Vf h_all_logits(cur_off);
    for (u32 c = 0U; c < cur_off; ++c) {
        h_all_logits[c] = (c % 11U == 0U)
            ? std::numeric_limits<float>::quiet_NaN()
            : static_cast<float>((static_cast<int>(c * 17U) % 23) - 11) * 0.25F;
    }

    // CPU reference matching evaluator_v71.cpp exactly.
    std::vector<std::int32_t> ref_act(kG, 0);
    std::array<std::array<std::uint64_t, kEvalSideCombatSlots>, 2> ref_combat{};
    constexpr std::array<unsigned int, 13>
        kKindBit{8U, 1U, 1U, 2U, 4U, 4U, 4U, 0U, 0U, 0U, 0U, 0U, 0U};
    auto cpu_rec = [&](int d, int bk) {
        const int focal = static_cast<int>(h_slot[sz(d)]) & 3;
        const int seat = static_cast<int>(h_seat[sz(d)]);
        const int lc = static_cast<int>(h_lc[sz(d)]);
        const std::size_t off = h_off[sz(d)];
        const std::size_t cr = (off + sz(bk)) * 16U;
        const int ck = static_cast<int>(h_desc[cr + 1U]);
        const int sr = static_cast<int>(h_desc[cr + 2U]);
        auto& sc = ref_combat[(seat == focal) ? 0U : 1U];
        sc[0] += (ck == 9) ? 1U : 0U;
        sc[1] += (ck == 10) ? 1U : 0U;
        if (ck == 9 && sr >= 0 && sr < 4) {
            ++ref_combat[(((seat + sr) & 3) == focal) ? 0U : 1U][2];
        }
        if (lc <= 1) {
            return;
        }
        unsigned int lf = 0U;
        for (int k = 0; k < lc; ++k) {
            const int kd = static_cast<int>(h_desc[(off + sz(k)) * 16U + 1U]);
            lf |= (kd >= 0 && kd < 13) ? kKindBit[sz(kd)] : 0U;
        }
        sc[9] += (ck == 1) ? 1U : 0U;
        sc[10] += (ck == 2) ? 1U : 0U;
        const std::uint64_t tc = (ck >= 4 && ck <= 6) ? 1U : 0U;
        if ((lf & 12U) == 12U) {
            ++sc[5];
            sc[6] += tc;
            const std::size_t rb = std::min<std::size_t>(h_round[sz(d)] / 2U, 3U);
            ++sc[11U + rb];
            sc[15U + rb] += tc;
            if ((h_flags[sz(d)] & kStepFlagOppRiichi) != 0U) {
                ++sc[7];
                sc[8] += tc;
            }
        }
        if ((lf & 3U) == 3U) {
            ++sc[3];
            sc[4] += (ck == 3) ? 1U : 0U;
        }
    };
    u32 ref_cn = 0U, ref_ca = 0U, ref_rn = 0U, ref_ra = 0U;
    for (int d = 0; d < kG; ++d) {
        const int lc = static_cast<int>(h_lc[sz(d)]);
        const int sl = static_cast<int>(h_slot[sz(d)]);
        if (lc == 1) {
            ref_act[sz(sl)] = static_cast<u8>(h_desc[sz(h_off[sz(d)]) * 16U]);
            cpu_rec(d, 0);
        } else {
            const bool ic = ((sl & 3) == static_cast<int>(h_seat[sz(d)]));
            (ic ? ref_cn : ref_rn) += 1U;
            (ic ? ref_ca : ref_ra) += static_cast<u32>(lc);
            int bk = 0;
            float bv = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < lc; ++k) {
                const float z = h_all_logits[h_off[sz(d)] + static_cast<u32>(k)];
                if (std::isfinite(z) && z > bv) {
                    bv = z;
                    bk = k;
                }
            }
            ref_act[sz(sl)] = static_cast<u8>(h_desc[(sz(h_off[sz(d)]) + sz(bk)) * 16U]);
            cpu_rec(d, bk);
        }
    }

    // GPU execution
    GpuArena ar;
    hydra3::ArenaPlanner pl;
    const std::size_t o_cur = pl.reserve<u32>(8U, 64U);
    const std::size_t o_sl = pl.reserve<std::uint16_t>(kG, 64U);
    const std::size_t o_u8 = pl.reserve<u8>(kG * 4U, 64U);
    const std::size_t o_off = pl.reserve<u32>(kG, 64U);
    const std::size_t o_desc = pl.reserve<i8>(sz(kCapAct) * 16U, 64U);
    const std::size_t o_ext = pl.reserve<std::int32_t>(kG, 64U);
    const std::size_t o_rows = pl.reserve<u32>(kG * 2U, 64U);
    const std::size_t o_comb = pl.reserve<unsigned long long>(2U * sz(kEvalSideCombatSlots), 64U);
    const std::size_t o_lg = pl.reserve<float>(kCapAct, 64U);
    ar.allocate(pl.total_bytes(256U));
    ar.zero_async(nullptr);

    auto* d_cur = ar.at<u32>(o_cur);
    const u32 na_val = static_cast<u32>(kG);
    cuda_check(cudaMemcpy(d_cur, &na_val, 4U, cudaMemcpyHostToDevice), "h2d na");
    auto* d_sl = ar.at<std::uint16_t>(o_sl);
    auto* d_seat = ar.at<u8>(o_u8);
    auto* d_lc = d_seat + kG;
    auto* d_fl = d_lc + kG;
    auto* d_rd = d_fl + kG;
    auto* d_off = ar.at<u32>(o_off);
    auto* d_desc = ar.at<i8>(o_desc);
    auto* d_ext = ar.at<std::int32_t>(o_ext);
    auto* d_cr = ar.at<u32>(o_rows);
    auto* d_rr = d_cr + kG;
    auto* d_cnt = d_cur + 4;
    auto* d_comb = ar.at<unsigned long long>(o_comb);
    auto* d_lg = ar.at<float>(o_lg);

    cuda_check(cudaMemcpy(d_sl, h_slot.data(), kG * 2U, cudaMemcpyHostToDevice), "h2d sl");
    cuda_check(cudaMemcpy(d_seat, h_seat.data(), kG, cudaMemcpyHostToDevice), "h2d seat");
    cuda_check(cudaMemcpy(d_lc, h_lc.data(), kG, cudaMemcpyHostToDevice), "h2d lc");
    cuda_check(cudaMemcpy(d_fl, h_flags.data(), kG, cudaMemcpyHostToDevice), "h2d fl");
    cuda_check(cudaMemcpy(d_rd, h_round.data(), kG, cudaMemcpyHostToDevice), "h2d rd");
    cuda_check(cudaMemcpy(d_off, h_off.data(), kG * 4U, cudaMemcpyHostToDevice), "h2d off");
    cuda_check(
        cudaMemcpy(d_desc, h_desc.data(), h_desc.size(), cudaMemcpyHostToDevice),
        "h2d desc"
    );
    cuda_check(
        cudaMemcpy(d_lg, h_all_logits.data(), cur_off * 4U, cudaMemcpyHostToDevice),
        "h2d lg"
    );

    const V71EvalGpuViews
        ev{d_cur, d_sl, d_seat, d_lc, d_fl, d_rd, d_off, d_desc, d_ext, d_cr, d_rr, d_cnt, d_comb};
    launch_v71_eval_partition(ev, kG, nullptr);
    const auto g_cnt = d2h(d_cnt, 4U);
    ASSERT_EQ(g_cnt[0], ref_cn);
    ASSERT_EQ(g_cnt[1], ref_ca);
    ASSERT_EQ(g_cnt[2], ref_rn);
    ASSERT_EQ(g_cnt[3], ref_ra);

    // Run argmax+combat for both sides using direct gathered sub_off/sub_lc = orig off/lc.
    auto run_side = [&](const u32* d_rows, u32 ns) {
        if (ns == 0U) {
            return;
        }
        const auto rows_h = d2h(d_rows, ns);
        std::vector<u32> sub_off(ns);
        Vu8 sub_lc(ns);
        for (u32 i = 0U; i < ns; ++i) {
            sub_off[i] = h_off[rows_h[i]];
            sub_lc[i] = h_lc[rows_h[i]];
        }
        GpuArena tmp;
        hydra3::ArenaPlanner tp;
        const std::size_t oo = tp.reserve<u32>(ns, 64U);
        const std::size_t ol = tp.reserve<u8>(ns, 64U);
        tmp.allocate(tp.total_bytes(256U));
        cuda_check(
            cudaMemcpy(tmp.at<u32>(oo), sub_off.data(), ns * 4U, cudaMemcpyHostToDevice),
            "so"
        );
        cuda_check(cudaMemcpy(tmp.at<u8>(ol), sub_lc.data(), ns, cudaMemcpyHostToDevice), "sl");
        launch_v71_eval_argmax_combat(
            ev,
            d_rows,
            tmp.at<u32>(oo),
            tmp.at<u8>(ol),
            d_lg,
            static_cast<int>(ns),
            nullptr
        );
    };
    run_side(d_cr, g_cnt[0]);
    run_side(d_rr, g_cnt[2]);
    cuda_check(cudaDeviceSynchronize(), "eval gpu test sync");

    const auto gpu_act = d2h(d_ext, kG);
    const auto gpu_comb = d2h(d_comb, 2U * sz(kEvalSideCombatSlots));
    for (int g = 0; g < kG; ++g) {
        EXPECT_EQ(gpu_act[sz(g)], ref_act[sz(g)]) << "slot=" << g;
    }
    for (std::size_t s = 0U; s < 2U; ++s) {
        for (std::size_t k = 0U; k < sz(kEvalSideCombatSlots); ++k) {
            EXPECT_EQ(gpu_comb[s * sz(kEvalSideCombatSlots) + k], ref_combat[s][k])
                << "side=" << s << " slot=" << k;
        }
    }
}

TEST(V71RlTest, WaveRl4UnifiedLeagueBitExactParity) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    cfg.enable_belief_heads = false;
    V71ModelConfig pcfg = cfg;
    pcfg.is_priv_critic = true;

    V71PolicyParams cand(cfg, kFp32), opp0(cfg, kFp32), opp1(cfg, kFp32), priv(pcfg, kFp32);
    cand.init_seeded(0x4B01ULL);
    opp0.init_seeded(0x4B02ULL);
    opp1.init_seeded(0x4B03ULL);
    priv.init_seeded(0x4B04ULL);

    V71PolicyRunner runner(8U << 20U, false);
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;
    constexpr int kSubG = 4;
    constexpr int kTotG = kSubG * 3;
    constexpr int kSlotOff = 2;
    const std::vector<V71LeagueSubCohort> cohorts{
        {&opp0, "opp0_a", kSubG, 0},
        {&opp1, "opp1", kSubG, 1},
        {&opp0, "opp0_b", kSubG, 2},
    };

    Arch a_seq(16384U, 16384U * 16U, kSlotOff + kTotG);
    Arch a_uni(16384U, 16384U * 16U, kSlotOff + kTotG);
    a_seq.reset_cursors();
    a_uni.reset_cursors();

    V71LeagueRolloutCollector col_seq(cfg, kTotG, kFp32, &pcfg);
    V71LeagueRolloutCollector col_uni(cfg, kTotG, kFp32, &pcfg);
    col_seq.set_crn_group(2);
    col_uni.set_crn_group(2);
    col_seq.set_unified_cohorts(0);
    col_uni.set_unified_cohorts(1);

    const auto st_seq = col_seq.collect_pfsp_cohorts(
        ts.view,
        cand,
        runner,
        a_seq,
        cohorts,
        0x51A7ULL,
        1.0F,
        kSlotOff,
        &priv
    );
    const auto st_uni = col_uni.collect_pfsp_cohorts(
        ts.view,
        cand,
        runner,
        a_uni,
        cohorts,
        0x51A7ULL,
        1.0F,
        kSlotOff,
        &priv
    );

    EXPECT_EQ(st_uni.total_games, st_seq.total_games);
    EXPECT_EQ(st_uni.focal_decisions, st_seq.focal_decisions);
    EXPECT_EQ(st_uni.focal_candidates, st_seq.focal_candidates);
    EXPECT_EQ(st_uni.cand_overflows, st_seq.cand_overflows);
    for (std::size_t s = 0U; s < cohorts.size(); ++s) {
        EXPECT_EQ(st_uni.sub_games[s], st_seq.sub_games[s]);
        EXPECT_DOUBLE_EQ(st_uni.sub_focal_mean_rank[s], st_seq.sub_focal_mean_rank[s]);
    }

    const std::size_t n4 = sz(kSlotOff + kTotG) * 4U;
    const auto sc_seq = d2h(a_seq.d_scores4, n4);
    const auto sc_uni = d2h(a_uni.d_scores4, n4);
    const auto rk_seq = d2h(a_seq.d_ranks4, n4);
    const auto rk_uni = d2h(a_uni.d_ranks4, n4);
    for (std::size_t i = sz(kSlotOff) * 4U; i < n4; ++i) {
        EXPECT_EQ(sc_uni[i], sc_seq[i]) << "score idx=" << i;
        EXPECT_EQ(rk_uni[i], rk_seq[i]) << "rank idx=" << i;
    }

    // Verify per-game focal trajectories match step-by-step via traj_head -> prev_dec.
    const u32 nd = st_seq.focal_decisions;
    ASSERT_GT(nd, 0U);
    const auto head_seq = d2h(a_seq.traj_head, n4);
    const auto head_uni = d2h(a_uni.traj_head, n4);
    const auto prev_seq = d2h(a_seq.prev_dec, nd);
    const auto prev_uni = d2h(a_uni.prev_dec, nd);
    const auto ch_seq = d2h(a_seq.chosen_idx, nd);
    const auto ch_uni = d2h(a_uni.chosen_idx, nd);
    const auto lc_seq = d2h(a_seq.legal_count, nd);
    const auto lc_uni = d2h(a_uni.legal_count, nd);
    const auto lp_seq = d2h(a_seq.old_logp, nd);
    const auto lp_uni = d2h(a_uni.old_logp, nd);
    const auto v4_seq = d2h(a_seq.old_value4_logits, sz(nd) * 4U);
    const auto v4_uni = d2h(a_uni.old_value4_logits, sz(nd) * 4U);
    for (std::size_t key = sz(kSlotOff) * 4U; key < n4; ++key) {
        std::int32_t p0 = head_seq[key];
        std::int32_t p1 = head_uni[key];
        while (p0 >= 0 && p1 >= 0) {
            const auto i0 = static_cast<std::size_t>(p0);
            const auto i1 = static_cast<std::size_t>(p1);
            EXPECT_EQ(ch_uni[i1], ch_seq[i0]);
            EXPECT_EQ(lc_uni[i1], lc_seq[i0]);
            EXPECT_NEAR(lp_uni[i1], lp_seq[i0], 1.0e-5F);
            for (std::size_t l = 0U; l < 4U; ++l) {
                EXPECT_NEAR(v4_uni[i1 * 4U + l], v4_seq[i0 * 4U + l], 1.0e-5F);
            }
            p0 = prev_seq[i0];
            p1 = prev_uni[i1];
        }
        EXPECT_EQ(p0, p1) << "trajectory length mismatch for key=" << key;
    }

    // Verify CRN opponent critic table matches across all slots/seats/keys.
    const std::size_t c_base = sz(kSlotOff) * 4U * sz(kCrnKeyCount);
    const std::size_t c_cnt = sz(kTotG) * 4U * sz(kCrnKeyCount);
    const auto seen_seq = d2h(a_seq.crn_opp_seen + c_base, c_cnt);
    const auto seen_uni = d2h(a_uni.crn_opp_seen + c_base, c_cnt);
    const auto ov4_seq = d2h(a_seq.crn_opp_v4_logits + c_base * 4U, c_cnt * 4U);
    const auto ov4_uni = d2h(a_uni.crn_opp_v4_logits + c_base * 4U, c_cnt * 4U);
    int seen_n = 0;
    for (std::size_t i = 0U; i < c_cnt; ++i) {
        EXPECT_EQ(seen_uni[i], seen_seq[i]);
        if (seen_seq[i] != 0U) {
            ++seen_n;
            for (std::size_t l = 0U; l < 4U; ++l) {
                EXPECT_NEAR(ov4_uni[i * 4U + l], ov4_seq[i * 4U + l], 1.0e-5F);
            }
        }
    }
    EXPECT_GT(seen_n, 0);
}

void verify_v71_eval_multi_gpu_parity(int blocks) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    cfg.enable_belief_heads = false;

    V71PolicyParams cand(cfg, kFp32);
    V71PolicyParams ref(cfg, kFp32);
    cand.init_seeded(0x7101ULL);
    ref.init_seeded(0x7102ULL);
    cuda_check(cudaDeviceSynchronize(), "eval multi init sync");

    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    V71PolicyRunner r0(8U << 20U, false);
    V71PolicyRunner r1(8U << 20U, false);
    cudaStream_t s0 = nullptr;
    cudaStream_t s1 = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&s0, cudaStreamNonBlocking), "eval multi s0");
    cuda_check(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "eval multi s1");

    struct StreamClean {
        cudaStream_t a = nullptr;
        cudaStream_t b = nullptr;

        ~StreamClean() noexcept {
            if (a != nullptr) {
                (void)cudaStreamSynchronize(a);
                (void)cudaStreamDestroy(a);
            }
            if (b != nullptr) {
                (void)cudaStreamSynchronize(b);
                (void)cudaStreamDestroy(b);
            }
        }
    } const sc{s0, s1};

    const std::uint64_t seed = std::uint64_t{0x5A00U} + static_cast<std::uint64_t>(blocks);
    const V71EvalResult single =
        evaluate_v71_paired_gpu(ts.view, cand, ref, r0, blocks, seed, kFp32, 2, s0);
    const std::array<const V71PolicyParams*, 2U> cands{&cand, &cand};
    const std::array<const V71PolicyParams*, 2U> refs{&ref, &ref};
    const std::array<V71PolicyRunner*, 2U> runners{&r0, &r1};
    const std::array<int, 2U> devs{0, 0};
    const std::array<cudaStream_t, 2U> streams{s0, s1};
    const V71EvalResult multi = evaluate_v71_paired_multi_gpu(
        ts.view,
        cands,
        refs,
        runners,
        devs,
        blocks,
        seed,
        kFp32,
        2,
        streams
    );
    EXPECT_EQ(multi.core.wall_blocks, single.core.wall_blocks);
    EXPECT_EQ(multi.core.completed_hanchan, single.core.completed_hanchan);
    EXPECT_DOUBLE_EQ(multi.core.candidate_mean_rank, single.core.candidate_mean_rank);
    EXPECT_DOUBLE_EQ(multi.core.rank_delta, single.core.rank_delta);
    EXPECT_DOUBLE_EQ(multi.core.ci_low, single.core.ci_low);
    EXPECT_DOUBLE_EQ(multi.core.ci_high, single.core.ci_high);
    EXPECT_DOUBLE_EQ(multi.core.delta_pt_10d, single.core.delta_pt_10d);
    EXPECT_DOUBLE_EQ(multi.core.cand_riichi_rate, single.core.cand_riichi_rate);
    EXPECT_DOUBLE_EQ(multi.core.cand_call_rate, single.core.cand_call_rate);
    EXPECT_DOUBLE_EQ(multi.d_win, single.d_win);
    EXPECT_DOUBLE_EQ(multi.d_houjuu, single.d_houjuu);
    for (std::size_t b = 0U; b < 4U; ++b) {
        EXPECT_DOUBLE_EQ(multi.cand_fuuro_by_round[b], single.cand_fuuro_by_round[b]);
        EXPECT_DOUBLE_EQ(multi.ref_fuuro_by_round[b], single.ref_fuuro_by_round[b]);
    }
}

void verify_v71_ppo_ddp_two_rank_parity(PrecisionMode prec, std::uint64_t seed) {
    V71ModelConfig cfg = V71ModelConfig::v71_tiny_test();
    mahcu::TableSet ts{};
    std::string err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, ts, err)) << err;

    V71PpoOptions opt{};
    opt.precision = prec;
    opt.seed = seed;
    opt.games = 8;
    opt.league_frac = 0.5F;
    opt.crn_group = 2;
    opt.league_sub_cohorts = 2;
    opt.epochs = 1;
    opt.minibatch = 32;
    opt.grad_accum = 2;
    opt.critic_warmup_gens = 0;
    opt.enable_priv_critic = true;
    opt.critic_steps_per_gen = 2;
    opt.kl_bc_coef = 0.01F;
    opt.kl_ema_coef = 0.02F;
    opt.num_gpus = 2;

    const V71PpoDdpTestSummary res =
        run_v71_ppo_ddp_test_generation(opt, ts.view, cfg, 2, /*use_host_only_comm=*/true);
    EXPECT_GT(res.decisions, 0U);
    EXPECT_GT(res.updates, 0U);
    EXPECT_GT(res.critic_steps, 0U);
    EXPECT_LE(res.max_actor_weight_diff, 1.0e-6F);
    EXPECT_LE(res.max_ema_weight_diff, 1.0e-6F);
    EXPECT_LE(res.max_priv_weight_diff, 1.0e-6F);
    EXPECT_LE(res.max_priv_ema_weight_diff, 1.0e-6F);
}

TEST(V71RlTest, V71EvalMultiGpuBitExactParityEvenBlocks) {
    verify_v71_eval_multi_gpu_parity(2);
}

TEST(V71RlTest, V71EvalMultiGpuBitExactParityUnevenBlocks) {
    verify_v71_eval_multi_gpu_parity(3);
}

TEST(V71RlTest, V71PpoDdpTwoRankSyncParityFp32) {
    verify_v71_ppo_ddp_two_rank_parity(PrecisionMode::Fp32, 0xD101ULL);
}

TEST(V71RlTest, V71PpoDdpTwoRankSyncParityBf16Sr) {
    verify_v71_ppo_ddp_two_rank_parity(PrecisionMode::Bf16Sr, 0xD102ULL);
}

TEST(V71RlTest, PrivCriticSplitBackwardAllReduceParity) {
    V71ModelConfig cfg{};
    cfg.depth = 8;
    cfg.width = 64;
    cfg.heads = 4;
    cfg.ff = 128;
    cfg.is_priv_critic = true;
    cfg.enable_belief_heads = false;

    const V71PolicyParams probe_params(cfg, PrecisionMode::Fp32);
    const V71DdpStagePlan plan = make_v71_ddp_stage_plan(probe_params);
    ASSERT_EQ(plan.num_stages, 8);

    static constexpr std::size_t kWorld = 2U;
    constexpr u32 kN = 32U;
    Arch arch(kN, kN * 4U, 4);
    cudaStream_t setup_st = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&setup_st, cudaStreamNonBlocking), "priv split setup st");
    Vu8 h_lc(kN, 4U);
    Vu8 h_ptok(sz(kN) * kPackedTokenBytesV71);
    Vf h_cw(kN, 1.0F);
    Vf h_priv(sz(kN) * sz(kPrivFeatDim));
    Vf h_ret(sz(kN) * 4U);
    Vf h_qp(sz(kN) * 4U, 0.25F);
    Vf h_sd(kN);
    for (u32 i = 0U; i < kN; ++i) {
        for (std::size_t j = 0U; j < kPackedTokenBytesV71; ++j) {
            h_ptok[sz(i) * kPackedTokenBytesV71 + j] = static_cast<u8>((i * 11U + j * 5U) & 0x3FU);
        }
        for (std::size_t j = 0U; j < sz(kPrivFeatDim); ++j) {
            h_priv[sz(i) * sz(kPrivFeatDim) + j] =
                0.02F * static_cast<float>((static_cast<int>(i + j) % 13) - 6);
        }
        h_ret[sz(i) * 4U + 0U] = 0.4F;
        h_ret[sz(i) * 4U + 1U] = 0.25F;
        h_ret[sz(i) * 4U + 2U] = 0.20F;
        h_ret[sz(i) * 4U + 3U] = 0.15F;
        h_sd[i] = 0.1F * static_cast<float>(static_cast<int>(i % 7U) - 3);
    }
    cuda_check(
        cudaMemcpyAsync(
            arch.packed_tokens,
            h_ptok.data(),
            h_ptok.size(),
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split ptok"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.priv_f32,
            h_priv.data(),
            h_priv.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split priv"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.ret_v4,
            h_ret.data(),
            h_ret.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split ret"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.kyoku_start_p4,
            h_qp.data(),
            h_qp.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split qp"
    );
    cuda_check(
        cudaMemcpyAsync(
            arch.kyoku_score_delta,
            h_sd.data(),
            h_sd.size() * 4U,
            cudaMemcpyHostToDevice,
            setup_st
        ),
        "priv split sd"
    );
    cuda_check(cudaStreamSynchronize(setup_st), "priv split setup sync");

    V71PolicyParams init_p(cfg, kFp32);
    init_p.init_seeded(12345ULL, setup_st);
    Vf init_h;
    init_p.copy_f32_to_host(init_h, setup_st);
    (void)cudaStreamDestroy(setup_st);

    struct RunResult {
        Vf w0;
        Vf w1;
        Vf ema0;
        V71CriticTrainDiag d0{};
    };

    struct CaseCfg {
        std::uint64_t done_gen;
        int pb;
        int forced_ga;
        int steps;
    };

    auto run_case = [&](bool use_split, const CaseCfg& cc) {
        V71DdpCollective coll;
        coll.init_test_dma_same_device(std::array<int, kWorld>{0, 0});

        std::array<cudaStream_t, kWorld> train_streams{};
        std::array<cudaStream_t, kWorld> nccl_streams{};
        std::array<std::array<cudaEvent_t, kMaxDdpSplitStages>, kWorld> ev_stage{};
        std::array<cudaEvent_t, kWorld> ev_ar_done{};
        for (std::size_t r = 0U; r < kWorld; ++r) {
            cuda_check(
                cudaStreamCreateWithFlags(&train_streams[r], cudaStreamNonBlocking),
                "train st"
            );
            cuda_check(
                cudaStreamCreateWithFlags(&nccl_streams[r], cudaStreamNonBlocking),
                "nccl st"
            );
            for (cudaEvent_t& e : ev_stage[r]) {
                cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "ev_stage");
            }
            cuda_check(
                cudaEventCreateWithFlags(&ev_ar_done[r], cudaEventDisableTiming),
                "ev_ar_done"
            );
        }

        std::array<std::unique_ptr<V71PolicyParams>, kWorld> pr{};
        std::array<std::unique_ptr<V71PolicyParams>, kWorld> pe{};
        std::array<std::unique_ptr<V71OptimState>, kWorld> po{};
        std::array<std::unique_ptr<V71PolicyTrainer>, kWorld> tr{};
        std::array<std::unique_ptr<V71TrainWorkspace>, kWorld> ws{};
        std::array<std::unique_ptr<V71CriticReplayFifo>, kWorld> fifo{};
        std::array<float*, kWorld> grad_ptrs{};
        for (std::size_t r = 0U; r < kWorld; ++r) {
            pr[r] = std::make_unique<V71PolicyParams>(cfg, kFp32);
            pe[r] = std::make_unique<V71PolicyParams>(cfg, kFp32);
            pr[r]->copy_f32_from_host(init_h, train_streams[r]);
            pe[r]->copy_f32_from_host(init_h, train_streams[r]);
            po[r] = std::make_unique<V71OptimState>(*pr[r]);
            tr[r] = std::make_unique<V71PolicyTrainer>(8U * 1024U * 1024U, false);
            ws[r] = std::make_unique<V71TrainWorkspace>(cfg, cc.pb, 0, kFp32);
            fifo[r] = std::make_unique<V71CriticReplayFifo>(3, V71CriticFifoMode::Gpu);
            fifo[r]->push_from_archive(arch, kN, h_lc.data(), h_cw.data(), train_streams[r]);
            grad_ptrs[r] = po[r]->grad_base();
            cuda_check(cudaStreamSynchronize(train_streams[r]), "rank init sync");
        }

        struct Shared {
            V71DdpCollective* coll = nullptr;
            const V71DdpStagePlan* plan = nullptr;
            std::array<float*, kWorld> grad_ptrs{};
            std::array<cudaStream_t, kWorld> train_streams{};
            std::array<cudaStream_t, kWorld> nccl_streams{};
            std::array<std::array<cudaEvent_t, kMaxDdpSplitStages>, kWorld>* ev_stage = nullptr;
            std::array<cudaEvent_t, kWorld>* ev_ar_done = nullptr;
            std::barrier<> bar{static_cast<std::ptrdiff_t>(kWorld)};
            std::array<bool, kWorld> nf{};
            bool any_nf = false;
        } sh{&coll, &plan, grad_ptrs, train_streams, nccl_streams, &ev_stage, &ev_ar_done};

        struct RankCtx {
            Shared* sh = nullptr;
            std::size_t r = 0U;
        };
        auto ar_cb = [](void* raw, float*, std::size_t numel, cudaStream_t) {
            auto* c = static_cast<RankCtx*>(raw);
            c->sh->bar.arrive_and_wait();
            if (c->r == 0U) {
                c->sh->coll->allreduce_sum_f32(c->sh->grad_ptrs, numel, c->sh->train_streams);
            }
            c->sh->bar.arrive_and_wait();
        };
        auto split_cb = [](void* raw, bool detached_only) {
            auto* c = static_cast<RankCtx*>(raw);
            Shared& s = *c->sh;
            s.bar.arrive_and_wait();
            if (c->r == 0U) {
                if (detached_only) {
                    const auto& sp = s.plan->buckets[0][0];
                    const std::array<V71DdpBucketSpec, 1U> spec{{{sp.off_elems, sp.numel}}};
                    s.coll->allreduce_bucket_sum_f32(s.grad_ptrs, spec, s.train_streams);
                } else {
                    for (int k = 0; k < s.plan->num_stages; ++k) {
                        const auto ku = static_cast<std::size_t>(k);
                        for (std::size_t r = 0U; r < kWorld; ++r) {
                            cuda_check(
                                cudaStreamWaitEvent(s.nccl_streams[r], (*s.ev_stage)[r][ku], 0U),
                                "test split wait"
                            );
                        }
                        const int n_sp = s.plan->bucket_spans[ku];
                        std::array<V71DdpBucketSpec, 2U> specs{};
                        for (int j = 0; j < n_sp; ++j) {
                            const auto ju = static_cast<std::size_t>(j);
                            specs[ju] = {
                                s.plan->buckets[ku][ju].off_elems,
                                s.plan->buckets[ku][ju].numel
                            };
                        }
                        s.coll->allreduce_bucket_sum_f32(
                            s.grad_ptrs,
                            std::span<const V71DdpBucketSpec>(
                                specs.data(),
                                static_cast<std::size_t>(n_sp)
                            ),
                            s.nccl_streams
                        );
                    }
                    for (std::size_t r = 0U; r < kWorld; ++r) {
                        cuda_check(
                            cudaEventRecord((*s.ev_ar_done)[r], s.nccl_streams[r]),
                            "test split rec"
                        );
                    }
                }
            }
            s.bar.arrive_and_wait();
        };
        auto nf_cb = [](void* raw, bool local_nf) -> bool {
            auto* c = static_cast<RankCtx*>(raw);
            c->sh->nf[c->r] = local_nf;
            c->sh->bar.arrive_and_wait();
            if (c->r == 0U) {
                c->sh->any_nf = c->sh->nf[0] || c->sh->nf[1];
            }
            c->sh->bar.arrive_and_wait();
            return c->sh->any_nf;
        };

        V71PpoOptions opt{};
        opt.minibatch = cc.pb;
        opt.critic_steps_per_gen = cc.steps;
        opt.critic_warmup_gens = 1;
        V71RlPhaseValues ph{};
        ph.w_hl21 = 0.35F;
        ph.lambda_sp = 3.0F;
        ph.critic_ema_decay = 0.99F;

        std::array<V71CriticTrainDiag, kWorld> diags{};
        {
            std::vector<std::jthread> ths;
            for (std::size_t r = 0U; r < kWorld; ++r) {
                ths.emplace_back([&, r] {
                    RankCtx rc{&sh, r};
                    const auto split_fn = static_cast<void (*)(void*, bool)>(split_cb);
                    const V71CriticDdpHook hook{
                        static_cast<int>(kWorld),
                        static_cast<int>(r),
                        static_cast<std::size_t>(kN) * kWorld,
                        cc.steps,
                        cc.pb,
                        cc.forced_ga,
                        &rc,
                        ar_cb,
                        nf_cb,
                        use_split ? &plan : nullptr,
                        use_split ? ev_stage[r].data() : nullptr,
                        use_split ? ev_ar_done[r] : nullptr,
                        use_split ? split_fn : nullptr
                    };
                    diags[r] = fifo[r]->train_generation(
                        opt,
                        ph,
                        cc.done_gen,
                        10ULL,
                        777ULL,
                        *pr[r],
                        *pe[r],
                        *po[r],
                        *tr[r],
                        *ws[r],
                        train_streams[r],
                        &hook
                    );
                });
            }
        }
        RunResult res{};
        pr[0]->copy_f32_to_host(res.w0, train_streams[0]);
        pr[1]->copy_f32_to_host(res.w1, train_streams[1]);
        pe[0]->copy_f32_to_host(res.ema0, train_streams[0]);
        res.d0 = diags[0];
        for (std::size_t r = 0U; r < kWorld; ++r) {
            for (cudaEvent_t e : ev_stage[r]) {
                (void)cudaEventDestroy(e);
            }
            (void)cudaEventDestroy(ev_ar_done[r]);
            (void)cudaStreamDestroy(train_streams[r]);
            (void)cudaStreamDestroy(nccl_streams[r]);
        }
        return res;
    };

    // Exercises: (1) warmup det=true ga=1, (2) unfrozen det=false ga=1, (3) unfrozen ga=2 prefix+split.
    const std::array<CaseCfg, 3U> cases{{
        {0ULL, 8, 1, 2},
        {2ULL, 8, 1, 2},
        {2ULL, 8, 2, 1},
    }};
    for (const CaseCfg& cc : cases) {
        const RunResult ref = run_case(false, cc);
        const RunResult got = run_case(true, cc);
        EXPECT_EQ(got.d0.steps_completed, ref.d0.steps_completed);
        EXPECT_EQ(got.d0.nonfinite_skips, 0);
        EXPECT_NEAR(got.d0.mean_ce_loss, ref.d0.mean_ce_loss, 1.0e-5);
        EXPECT_NEAR(got.d0.mean_hl_loss, ref.d0.mean_hl_loss, 1.0e-5);
        EXPECT_NEAR(got.d0.last_grad_norm, ref.d0.last_grad_norm, 1.0e-5);
        ASSERT_EQ(got.w0.size(), ref.w0.size());
        float max_diff = 0.0F;
        float max_rank_diff = 0.0F;
        float max_ema_diff = 0.0F;
        for (std::size_t i = 0U; i < got.w0.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(got.w0[i] - ref.w0[i]));
            max_rank_diff = std::max(max_rank_diff, std::fabs(got.w0[i] - got.w1[i]));
            max_ema_diff = std::max(max_ema_diff, std::fabs(got.ema0[i] - ref.ema0[i]));
        }
        EXPECT_LT(max_diff, 1.0e-5F) << "done_gen=" << cc.done_gen << " pb=" << cc.pb;
        EXPECT_LE(max_rank_diff, 1.0e-6F) << "done_gen=" << cc.done_gen << " pb=" << cc.pb;
        EXPECT_LT(max_ema_diff, 1.0e-5F) << "done_gen=" << cc.done_gen << " pb=" << cc.pb;
    }

    // Also verify GPU compute_v71_adamw_momentum_snr matches exact FP64 CPU reference (w/ NaN/neg v).
    V71OptimState snr_opt(init_p);
    const std::size_t fn_id = static_cast<std::size_t>(init_p.ids().final_norm);
    const std::size_t en = init_p.specs()[fn_id].offset_elems + init_p.specs()[fn_id].numel;
    Vf hm(en);
    Vf hv(en);
    double ref_s0 = 0.0;
    double ref_s1 = 0.0;
    for (std::size_t i = 0U; i < en; ++i) {
        hm[i] = (i % 101U == 0U) ? std::numeric_limits<float>::quiet_NaN()
                                 : (0.01F * static_cast<float>((static_cast<int>(i) % 19) - 9));
        hv[i] = (i % 131U == 0U) ? std::numeric_limits<float>::infinity()
                                 : ((i % 7U == 0U) ? -0.5F : (0.02F * static_cast<float>(i % 23U)));
        if (std::isfinite(hm[i]) && std::isfinite(hv[i])) {
            ref_s0 += static_cast<double>(hm[i]) * static_cast<double>(hm[i]);
            ref_s1 += std::max(0.0, static_cast<double>(hv[i]));
        }
    }
    cudaStream_t snr_st = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&snr_st, cudaStreamNonBlocking), "snr st");
    cuda_check(
        cudaMemcpyAsync(snr_opt.m_base(), hm.data(), en * 4U, cudaMemcpyHostToDevice, snr_st),
        "snr h2d m"
    );
    cuda_check(
        cudaMemcpyAsync(snr_opt.v_base(), hv.data(), en * 4U, cudaMemcpyHostToDevice, snr_st),
        "snr h2d v"
    );
    const double got_snr = compute_v71_adamw_momentum_snr(init_p, snr_opt, snr_st);
    const double ref_snr = std::sqrt(ref_s0) / std::sqrt(ref_s1 + 1.0e-12);
    EXPECT_NEAR(got_snr, ref_snr, 1.0e-12);
    (void)cudaStreamDestroy(snr_st);
}

}  // namespace
