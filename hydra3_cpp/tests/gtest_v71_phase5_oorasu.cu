#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/arch/h100_phase5.cuh"
#include "hydra3/v71/bc.hpp"
#include "hydra3/v71/oorasu_pmcpa.hpp"
#include "hydra3/v71/phase5.hpp"
#include "hydra3/v71/rung1_search.hpp"
#include "mahcu/cuda_batch.hpp"
#include "mahcu/engine.hpp"
#include "mahcu/search_primitives.hpp"
#include "mahcu/tables.hpp"
#include "mahcu/tables_io.hpp"

namespace hydra3::v71::test_p5_oorasu_detail {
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
}  // namespace hydra3::v71::test_p5_oorasu_detail

namespace {

using hydra3::cuda_check;
using hydra3::GpuArena;
using hydra3::v71::test_p5_oorasu_detail::DBuf;
using namespace hydra3::v71;
using namespace hydra3::v71::kernels;
using i32 = std::int32_t;
using u8 = std::uint8_t;
using u32 = std::uint32_t;
using Vf = std::vector<float>;
using Vu8 = std::vector<u8>;
using Vu32 = std::vector<u32>;
using Vi32 = std::vector<i32>;
constexpr std::nullptr_t N = nullptr;
constexpr float kLam = 12.0F;

template <typename T>
std::size_t sz(T n) noexcept {
    return static_cast<std::size_t>(n);
}

constexpr std::array<float, 4> kP3rd{0.0F, 0.0F, 1.0F, 0.0F};
constexpr std::array<float, 4> kUnif{0.25F, 0.25F, 0.25F, 0.25F};
constexpr u8 kW0 = kAllLastWinSelfOnly;
constexpr u8 kWRon = kAllLastWinRon;
constexpr u8 kWTsu = kAllLastWinTsumo;
constexpr u8 kNo = kAllLastNoSeat;

struct CandSpec {
    float pr = 0.0F;
    float wp = 0.0F;
    u8 wk = kW0;
    u8 wt = kNo;
    i32 wd = 0;
    float dp = 0.0F;
    u8 dw = kNo;
    i32 dd = 0;
    u8 rmask = kNo;
    std::array<float, 4> rp4 = kP3rd;
    std::array<float, 4> cp4 = kP3rd;
};

struct OorasuIn {
    Vi32 scores4, win_delta, di_delta;
    Vu8 seat, lc, init_wind4, dealer, round_num, kyotaku, honba;
    Vu8 win_kind, win_tgt, di_winner, ryu_mask;
    Vu32 offsets;
    Vf prior, win_prob, di_prob, ryu_p4, cont_p4;

    void add_dec(
        std::array<i32, 4> s,
        u8 st,
        u8 dlr,
        u8 rnd,
        u8 kyo = 0U,
        u8 hnb = 0U,
        std::array<u8, 4> iw = {0U, 1U, 2U, 3U}
    ) {
        offsets.push_back(static_cast<u32>(win_prob.size()));
        lc.push_back(0U);
        seat.push_back(st);
        dealer.push_back(dlr);
        round_num.push_back(rnd);
        kyotaku.push_back(kyo);
        honba.push_back(hnb);
        scores4.insert(scores4.end(), s.begin(), s.end());
        init_wind4.insert(init_wind4.end(), iw.begin(), iw.end());
    }

    void add_cand(const CandSpec& c) {
        ++lc.back();
        prior.push_back(c.pr);
        win_prob.push_back(c.wp);
        win_kind.push_back(c.wk);
        win_tgt.push_back(c.wt);
        win_delta.push_back(c.wd);
        di_prob.push_back(c.dp);
        di_winner.push_back(c.dw);
        di_delta.push_back(c.dd);
        ryu_mask.push_back(c.rmask);
        ryu_p4.insert(ryu_p4.end(), c.rp4.begin(), c.rp4.end());
        cont_p4.insert(cont_p4.end(), c.cp4.begin(), c.cp4.end());
    }
};

struct OorasuOut {
    Vf util, logits;
    Vu8 chosen;
};

OorasuOut run_oorasu(V71AllLastPmcpaConfig cfg, const OorasuIn& in, bool oorasu_fields = true) {
    cfg.batch = static_cast<int>(in.seat.size());
    cfg.cand_cap = static_cast<int>(in.win_prob.size());
    const DBuf sc(in.scores4);
    const DBuf st(in.seat), lc(in.lc);
    const DBuf of(in.offsets);
    const DBuf pr(in.prior), wp(in.win_prob), dp(in.di_prob), ry(in.ryu_p4), cp(in.cont_p4);
    const DBuf wd(in.win_delta), dd(in.di_delta);
    const DBuf iw(in.init_wind4), dl(in.dealer), rn(in.round_num), ky(in.kyotaku), hb(in.honba);
    const DBuf wk(in.win_kind), wt(in.win_tgt), dw(in.di_winner), rm(in.ryu_mask);
    DBuf<float> ut(sz(cfg.cand_cap)), lg(sz(cfg.cand_cap));
    DBuf<u8> ch(sz(cfg.batch));
    const u8* p_dl = oorasu_fields ? dl.p : N;
    const u8* p_rn = oorasu_fields ? rn.p : N;
    const u8* p_ky = oorasu_fields ? ky.p : N;
    const u8* p_hb = oorasu_fields ? hb.p : N;
    const u8* p_wk = oorasu_fields ? wk.p : N;
    const u8* p_wt = oorasu_fields ? wt.p : N;
    const u8* p_dw = oorasu_fields ? dw.p : N;
    const u8* p_rm = oorasu_fields ? rm.p : N;
    const float* p_cp = oorasu_fields ? cp.p : N;
    const V71AllLastPmcpaViews vw{sc,   st,   of,   lc,   pr,   wp,   wd,   dp,   dd, ry, iw, p_dl,
                                  p_rn, p_ky, p_hb, p_wk, p_wt, p_dw, p_rm, p_cp, ut, lg, ch};
    launch_v71_all_last_pmcpa(cfg, vw);
    return {ut.host(), lg.host(), ch.host()};
}

TEST(V71Phase5Oorasu, ChokugekiVsSideRonReversal) {
    // 2,000-pt direct hit on rival closes 2W (=4,000) gap flipping 2nd->1st (+90),
    // whereas Side-Ron only closes W (=2,000) and stays 2nd (+45).
    OorasuIn in;
    // Decision 0: 3,900-pt gap (strict score overtake on Chokugeki).
    in.add_dec({31900, 28000, 20100, 20000}, 1U, 3U, 7U);
    in.add_cand({1.5F, 1.0F, kWRon, 2U, 2000});
    in.add_cand({0.0F, 1.0F, kWRon, 0U, 2000});
    // Decision 1: exact 4,000-pt gap (2W tie broken by Kamicha init_wind[1]=0 < init_wind[0]=1).
    in.add_dec({32000, 28000, 20000, 20000}, 1U, 3U, 7U, 0U, 0U, {1U, 0U, 2U, 3U});
    in.add_cand({1.5F, 1.0F, kWRon, 2U, 2000});
    in.add_cand({0.0F, 1.0F, kWRon, 0U, 2000});

    V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = kLam;
    cfg.tau_al = 2.0F;
    const OorasuOut o1 = run_oorasu(cfg, in);
    const OorasuOut o2 = run_oorasu(cfg, in);
    EXPECT_TRUE(o1.chosen == o2.chosen && o1.util == o2.util && o1.logits == o2.logits);
    for (int b = 0; b < 2; ++b) {
        EXPECT_EQ(o1.chosen[sz(b)], 1U);
        EXPECT_NEAR(o1.util[sz(b * 2)], 45.0F, 1.0e-4F);
        EXPECT_NEAR(o1.util[sz(b * 2 + 1)], 90.0F, 1.0e-4F);
    }
}

TEST(V71Phase5Oorasu, TsumoSplitKoAndOya) {
    OorasuIn in;
    // Decision 0: Non-dealer mangan Tsumo (basic=2000 -> ko=2000, oya=4000) with honba=1, kyo=1.
    // s1: 22000 + 9300 = 31300 > dlr s3: 35300 - 4100 = 31200 (exact 100-pt overtake -> 1st!).
    in.add_dec({21000, 22000, 20700, 35300}, 1U, 3U, 7U, 1U, 1U);
    in.add_cand({0.0F, 1.0F, kWTsu, kNo, 2000});
    in.add_cand({1.0F, 1.0F, kWTsu, kNo, 1000});

    // Decision 1: Dealer mangan Tsumo (basic=2000 -> 4000 all) with honba=1, kyo=1.
    // dlr s3: 20000 + 13300 = 33300 > s0: 37300 - 4100 = 33200 (auto-agariyame 1st!).
    // Candidate 1 (basic=1000 -> 2000 all): dlr reaches 27300 < 35200 -> renchan -> cont_p4 (+22.5).
    constexpr std::array<float, 4> kHalf2nd{0.0F, 0.5F, 0.5F, 0.0F};
    in.add_dec({37300, 21700, 20000, 20000}, 3U, 3U, 7U, 1U, 1U);
    in.add_cand({0.0F, 1.0F, kWTsu, kNo, 2000, 0.0F, kNo, 0, kNo, kP3rd, kHalf2nd});
    in.add_cand({1.0F, 1.0F, kWTsu, kNo, 1000, 0.0F, kNo, 0, kNo, kP3rd, kHalf2nd});

    // Decision 2: Non-multiple-of-100 basic=960 (30-fu 3-han -> ceil100 ko=1000, oya=2000).
    // s1: 26100 + 4000 = 30100 > dlr s3: 31900 - 2000 = 29900 (1st; unrounded 3840 would stay 2nd).
    in.add_dec({18000, 26100, 24000, 31900}, 1U, 3U, 7U, 0U, 0U);
    in.add_cand({0.0F, 1.0F, kWTsu, kNo, 960});

    V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = kLam;
    cfg.tau_al = 2.0F;
    const OorasuOut out = run_oorasu(cfg, in);
    EXPECT_EQ(out.chosen[0], 0U);
    EXPECT_NEAR(out.util[0], 90.0F, 1.0e-4F);
    EXPECT_NEAR(out.util[1], 45.0F, 1.0e-4F);
    EXPECT_EQ(out.chosen[1], 0U);
    EXPECT_NEAR(out.util[2], 90.0F, 1.0e-4F);
    EXPECT_NEAR(out.util[3], 22.5F, 1.0e-4F);
    EXPECT_EQ(out.chosen[2], 0U);
    EXPECT_NEAR(out.util[4], 90.0F, 1.0e-4F);
}

TEST(V71Phase5Oorasu, NonIdentityInitWindKamichaTieBreak) {
    // All tied at 25,000 with init_wind={2,3,0,1}:
    // seat 2 (East, 0)->1st (+90), seat 3 (1)->2nd (+45), seat 0 (2)->3rd (0), seat 1 (3)->4th (-180).
    constexpr std::array<u8, 4> kIw{2U, 3U, 0U, 1U};
    constexpr std::array<float, 4> kWant{0.0F, -15.0F * kLam, 90.0F, 45.0F};
    OorasuIn in_leg, in_w4;
    for (u8 s = 0U; s < 4U; ++s) {
        in_leg.add_dec({25000, 25000, 25000, 25000}, s, 3U, 7U, 0U, 0U, kIw);
        in_leg.add_cand({0.0F, 1.0F, kW0, kNo, 0, 0.0F, kNo, 0, kNo, kUnif, kUnif});
        // West 4 (round_num=11) all-noten Ryukyoku ends even at 25,000 < 30,000.
        in_w4.add_dec({25000, 25000, 25000, 25000}, s, 3U, 11U, 0U, 0U, kIw);
        in_w4.add_cand({0.0F, 0.0F, kW0, kNo, 0, 0.0F, kNo, 0, 0U, kUnif, kUnif});
    }
    V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = kLam;
    cfg.tau_al = 0.0F;
    const OorasuOut o_leg = run_oorasu(cfg, in_leg, /*oorasu_fields=*/false);
    const OorasuOut o_w4 = run_oorasu(cfg, in_w4, /*oorasu_fields=*/true);
    for (int s = 0; s < 4; ++s) {
        EXPECT_NEAR(o_leg.util[sz(s)], kWant[sz(s)], 1.0e-4F);
        EXPECT_NEAR(o_w4.util[sz(s)], kWant[sz(s)], 1.0e-4F);
        EXPECT_EQ(o_leg.chosen[sz(s)], 0U);
        EXPECT_EQ(o_w4.chosen[sz(s)], 0U);
    }
}

TEST(V71Phase5Oorasu, South4Sub30kWest1AndKyotakuAsymmetry) {
    // Leader at 29,500 with kyotaku=1:
    // (a) Ryukyoku (mask=0) does NOT add 1,000*kyotaku before best>=30000 -> West 1 -> cont_p4.
    // (b) Ron DOES add 1,000*kyotaku -> >=30,500 -> immediate game end -> terminal 1st (+90).
    // (c) Keiten (mask=1: ego tenpai +3000 -> 32,500 >= 30,000) -> immediate game end -> +90.
    constexpr std::array<float, 4> kWestP4{0.4F, 0.3F, 0.2F, 0.1F};
    constexpr float kWestU = 90.0F * 0.4F + 45.0F * 0.3F - 180.0F * 0.1F;  // 31.5F
    OorasuIn in;
    in.add_dec({29500, 24500, 23000, 22000}, 0U, 3U, 7U, 1U, 0U);
    in.add_cand({0.0F, 0.0F, kW0, kNo, 0, 0.0F, kNo, 0, 0U, kP3rd, kWestP4});
    in.add_cand({0.0F, 1.0F, kWRon, 2U, 1000, 0.0F, kNo, 0, kNo, kWestP4, kWestP4});
    in.add_cand({0.0F, 0.0F, kW0, kNo, 0, 0.0F, kNo, 0, 1U, kWestP4, kWestP4});

    // Proof that kyotaku=1 specifically pushes a 28,500+1,000 Ron across 30,000 (30,500 vs 29,500).
    in.add_dec({28500, 25500, 23000, 22000}, 0U, 3U, 7U, 1U, 0U);
    in.add_cand({0.0F, 1.0F, kWRon, 2U, 1000, 0.0F, kNo, 0, kNo, kWestP4, kWestP4});
    in.add_dec({28500, 25500, 23000, 23000}, 0U, 3U, 7U, 0U, 0U);
    in.add_cand({0.0F, 1.0F, kWRon, 2U, 1000, 0.0F, kNo, 0, kNo, kWestP4, kWestP4});

    V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = kLam;
    cfg.tau_al = 0.0F;
    const OorasuOut out = run_oorasu(cfg, in);
    EXPECT_NEAR(out.util[0], kWestU, 1.0e-4F);
    EXPECT_NEAR(out.util[1], 90.0F, 1.0e-4F);
    EXPECT_NEAR(out.util[2], 90.0F, 1.0e-4F);
    EXPECT_EQ(out.chosen[0], 1U);
    EXPECT_NEAR(out.util[3], 90.0F, 1.0e-4F);
    EXPECT_NEAR(out.util[4], kWestU, 1.0e-4F);
}

TEST(V71Phase5Oorasu, DealerAgariyameVsRenchan) {
    // South 4 dealer winning into 1st (>=30,000) auto-ends when enable_agariyame=true (+90),
    // whereas dealer winning into 2nd continues (cont_p4 = -11.25).
    constexpr float kContU = (90.0F + 45.0F + 0.0F - 180.0F) * 0.25F;  // -11.25F
    OorasuIn in;
    in.add_dec({35000, 23000, 22000, 20000}, 3U, 3U, 7U, 0U, 0U);
    // Cand 0: small Ron (5,800 from seat 1) -> dealer 25,800 (2nd) -> renchan -> cont_p4.
    in.add_cand({0.5F, 1.0F, kWRon, 1U, 5800, 0.0F, kNo, 0, kNo, kP3rd, kUnif});
    // Cand 1: Haneman Ron (18,000 from seat 0) -> dealer 38,000 (1st) -> agariyame!
    in.add_cand({0.0F, 1.0F, kWRon, 0U, 18000, 0.0F, kNo, 0, kNo, kP3rd, kUnif});

    V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = kLam;
    cfg.tau_al = 2.0F;
    cfg.enable_agariyame = true;
    const OorasuOut o_on = run_oorasu(cfg, in);
    EXPECT_NEAR(o_on.util[0], kContU, 1.0e-4F);
    EXPECT_NEAR(o_on.util[1], 90.0F, 1.0e-4F);
    EXPECT_EQ(o_on.chosen[0], 1U);

    cfg.enable_agariyame = false;
    const OorasuOut o_off = run_oorasu(cfg, in);
    EXPECT_NEAR(o_off.util[0], kContU, 1.0e-4F);
    EXPECT_NEAR(o_off.util[1], kContU, 1.0e-4F);
}

TEST(V71Phase5Oorasu, ControlledSashikomiDominance) {
    // South 4: ego in safe 2nd (32,000), 3rd-place non-dealer q=2 (24,000), 4th-place dealer (4,000)
    // threatening renchan. Feeding cheap 1,000-pt Ron into q ends game in 2nd (+45), beating risky
    // continuation (+2.25) AND beating reckless 8,000-pt deal-in where q overtakes ego (0.0).
    constexpr std::array<float, 4> kRisky{0.05F, 0.55F, 0.25F, 0.15F};
    constexpr float kRiskyU = 90.0F * 0.05F + 45.0F * 0.55F - 180.0F * 0.15F;  // +2.25F
    OorasuIn in;
    in.add_dec({40000, 32000, 24000, 4000}, 1U, 3U, 7U, 0U, 0U);
    // Cand 0: play on -> dealer tenpai renchan (mask=0b1000) -> risky continuation (cont_p4).
    in.add_cand({1.0F, 0.0F, kW0, kNo, 0, 0.0F, kNo, 0, 8U, kP3rd, kRisky});
    // Cand 1: controlled Sashikomi (-1,000 to non-dealer seat 2) -> game ends, ego safe 2nd (+45).
    in.add_cand({-1.0F, 0.0F, kW0, kNo, 0, 1.0F, 2U, -1000, kNo, kRisky, kRisky});
    // Cand 2: reckless deal-in (-8,000 to seat 2) -> seat 2 overtakes ego (32k > 24k) -> 3rd (0).
    in.add_cand({0.0F, 0.0F, kW0, kNo, 0, 1.0F, 2U, -8000, kNo, kRisky, kRisky});

    V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = kLam;
    cfg.tau_al = 2.0F;
    const OorasuOut out = run_oorasu(cfg, in);
    EXPECT_NEAR(out.util[0], kRiskyU, 1.0e-4F);
    EXPECT_NEAR(out.util[1], 45.0F, 1.0e-4F);
    EXPECT_NEAR(out.util[2], 0.0F, 1.0e-4F);
    EXPECT_EQ(out.chosen[0], 1U);
}

TEST(V71Phase5Oorasu, MinogashiDeclining4thPlaceWin) {
    // South 4: ego in 4th (15,000). Cheap 1,000-pt Ron locks 4th (-180) and ends game,
    // while passing (win_prob=0, 25% escape to 3rd -> -135) strictly dominates (-135 > -180).
    constexpr std::array<float, 4> kEsc{0.0F, 0.0F, 0.25F, 0.75F};
    OorasuIn in;
    in.add_dec({36000, 27000, 15000, 22000}, 2U, 3U, 7U, 0U, 0U);
    in.add_cand({2.0F, 1.0F, kWRon, 0U, 1000, 0.0F, kNo, 0, kNo, kEsc, kEsc});
    in.add_cand({-2.0F, 0.0F, kW0, kNo, 0, 0.0F, kNo, 0, kNo, kEsc, kEsc});

    V71AllLastPmcpaConfig cfg{};
    cfg.ppo_lambda = kLam;
    cfg.tau_al = 2.0F;
    const OorasuOut out = run_oorasu(cfg, in);
    EXPECT_NEAR(out.util[0], -180.0F, 1.0e-4F);
    EXPECT_NEAR(out.util[1], -135.0F, 1.0e-4F);
    EXPECT_EQ(out.chosen[0], 1U);
}

TEST(V71Phase5Oorasu, HopperPhase5ParityAndBwdSmemAccum) {
    std::mt19937 rng(9123U);
    auto rvec = [&](std::size_t n, float lo, float hi) {
        std::uniform_real_distribution<float> dist(lo, hi);
        std::vector<float> v(n);
        for (float& x : v) {
            x = dist(rng);
        }
        return v;
    };
    auto max_diff = [](const std::vector<float>& a, const std::vector<float>& b) {
        EXPECT_EQ(a.size(), b.size());
        float mx = 0.0F;
        for (std::size_t i = 0U; i < a.size(); ++i) {
            mx = std::max(mx, std::fabs(a[i] - b[i]));
        }
        return mx;
    };

    // 1. piKL rerank Hopper warp-parallel parity (top_k, mask, gift_margin, risk_var_coef).
    constexpr int kB = 256;
    std::vector<std::uint32_t> off_h(kB);
    std::vector<std::uint8_t> lc_h(kB), ch_h(kB);
    std::uint32_t cap = 0U;
    for (int b = 0; b < kB; ++b) {
        off_h[static_cast<std::size_t>(b)] = cap;
        const int lc = 1 + (b * 13) % 42;
        lc_h[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>(lc);
        ch_h[static_cast<std::size_t>(b)] = static_cast<std::uint8_t>((b * 7) % lc);
        cap += static_cast<std::uint32_t>(lc);
    }
    const auto prior_h = rvec(cap, -4.0F, 4.0F);
    std::vector<float> q4_h(cap * 4U);
    for (std::uint32_t i = 0U; i < cap; ++i) {
        float s = 0.0F;
        std::array<float, 4> p{};
        for (std::size_t r = 0U; r < 4U; ++r) {
            p[r] = std::uniform_real_distribution<float>(0.05F, 1.0F)(rng);
            s += p[r];
        }
        for (std::size_t r = 0U; r < 4U; ++r) {
            q4_h[static_cast<std::size_t>(i) * 4U + r] = p[r] / s;
        }
    }
    std::vector<std::uint8_t> mask_h(cap, 1U);
    for (std::uint32_t i = 0U; i < cap; i += 5U) {
        mask_h[i] = 0U;
    }
    const auto tau_h = rvec(kB, 0.5F, 8.0F);
    const auto gift_h = rvec(kB, 0.0F, 5.0F);
    const DBuf<std::uint32_t> d_off(off_h);
    const DBuf<std::uint8_t> d_lc(lc_h), d_ch(ch_h), d_mask(mask_h);
    const DBuf<float> d_pr(prior_h), d_q4(q4_h), d_tau(tau_h), d_gift(gift_h);
    const DBuf<float> pl_ref(cap), pp_ref(cap), ev_ref(kB), kl_ref(kB);
    const DBuf<float> pl_h(cap), pp_h(cap), ev_h(kB), kl_h(kB);
    const DBuf<std::uint8_t> ch_ref(kB), ch_h100(kB);
    const V71PiklRerankConfig pcfg{kB, static_cast<int>(cap), 4.0F, kLam, 8, 0.25F, 0.5F, 0.002F};
    launch_v71_pikl_rerank(
        pcfg,
        {d_pr, d_q4, d_off, d_lc, d_mask, d_tau, d_gift, pl_ref, pp_ref, ch_ref, ev_ref, kl_ref}
    );
    ASSERT_TRUE(try_launch_v71_pikl_rerank_h100(
        pcfg,
        {d_pr, d_q4, d_off, d_lc, d_mask, d_tau, d_gift, pl_h, pp_h, ch_h100, ev_h, kl_h},
        nullptr
    ));
    EXPECT_EQ(ch_ref.host(), ch_h100.host());
    EXPECT_LE(max_diff(pl_ref.host(), pl_h.host()), 1.0e-4F);
    EXPECT_LE(max_diff(pp_ref.host(), pp_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(ev_ref.host(), ev_h.host()), 1.0e-3F);
    EXPECT_LE(max_diff(kl_ref.host(), kl_h.host()), 1.0e-4F);

    // 2. All-Last pMCPA Hopper warp-parallel parity.
    std::vector<std::int32_t> sc_h(kB * 4U), wd_h(cap), dd_h(cap);
    std::vector<std::uint8_t> seat_h(kB), dlr_h(kB), rnd_h(kB), wk_h(cap), wt_h(cap), diw_h(cap);
    std::vector<std::uint8_t> ten_h(cap);
    for (int b = 0; b < kB; ++b) {
        const auto bu = static_cast<std::size_t>(b);
        sc_h[bu * 4U + 0U] = 32000 - (b % 7) * 1000;
        sc_h[bu * 4U + 1U] = 26000 + (b % 5) * 800;
        sc_h[bu * 4U + 2U] = 22000;
        sc_h[bu * 4U + 3U] = 20000;
        seat_h[bu] = static_cast<std::uint8_t>(b & 3);
        dlr_h[bu] = static_cast<std::uint8_t>((b + 1) & 3);
        rnd_h[bu] = static_cast<std::uint8_t>(7 + (b % 3));
    }
    for (std::uint32_t i = 0U; i < cap; ++i) {
        wd_h[i] = 2000 * static_cast<std::int32_t>(1U + (i % 6U));
        dd_h[i] = -2000 * static_cast<std::int32_t>(1U + (i % 4U));
        wk_h[i] = static_cast<std::uint8_t>(i % 3U);
        wt_h[i] = static_cast<std::uint8_t>((i + 1U) & 3U);
        diw_h[i] = (i % 3U == 0U) ? kNo : static_cast<std::uint8_t>((i + 2U) & 3U);
        ten_h[i] = (i % 2U == 0U) ? static_cast<std::uint8_t>(i & 15U) : kNo;
    }
    const auto wp_h = rvec(cap, 0.0F, 0.45F), dp_h = rvec(cap, 0.0F, 0.35F);
    const DBuf<std::int32_t> d_sc(sc_h), d_wd(wd_h), d_dd(dd_h);
    const DBuf<std::uint8_t> d_st(seat_h), d_dlr(dlr_h), d_rnd(rnd_h), d_wk(wk_h), d_wt(wt_h);
    const DBuf<std::uint8_t> d_diw(diw_h), d_ten(ten_h);
    const DBuf<float> d_wp(wp_h), d_dp(dp_h);
    const DBuf<float> au_ref(cap), al_ref(cap), au_h(cap), al_h(cap);
    const DBuf<std::uint8_t> ac_ref(kB), ac_h(kB);
    V71AllLastPmcpaConfig acfg{};
    acfg.batch = kB;
    acfg.cand_cap = static_cast<int>(cap);
    acfg.ppo_lambda = kLam;
    acfg.tau_al = 2.0F;
    V71AllLastPmcpaViews av_ref{};
    av_ref.scores4 = d_sc;
    av_ref.seat = d_st;
    av_ref.offsets = d_off;
    av_ref.legal_count = d_lc;
    av_ref.prior_logits = d_pr;
    av_ref.win_prob = d_wp;
    av_ref.win_delta_pts = d_wd;
    av_ref.deal_in_prob = d_dp;
    av_ref.deal_in_delta_pts = d_dd;
    av_ref.ryukyoku_p4 = d_q4;
    av_ref.dealer = d_dlr;
    av_ref.round_num = d_rnd;
    av_ref.win_kind = d_wk;
    av_ref.win_target_seat = d_wt;
    av_ref.deal_in_winner_seat = d_diw;
    av_ref.ryukyoku_tenpai_mask = d_ten;
    av_ref.cont_p4 = d_q4;
    av_ref.pmcpa_util_out = au_ref;
    av_ref.pmcpa_logits_out = al_ref;
    av_ref.chosen_idx_out = ac_ref;
    V71AllLastPmcpaViews av_h = av_ref;
    av_h.pmcpa_util_out = au_h;
    av_h.pmcpa_logits_out = al_h;
    av_h.chosen_idx_out = ac_h;
    launch_v71_all_last_pmcpa(acfg, av_ref);
    ASSERT_TRUE(try_launch_v71_all_last_pmcpa_h100(acfg, av_h, nullptr));
    EXPECT_EQ(ac_ref.host(), ac_h.host());
    EXPECT_LE(max_diff(au_ref.host(), au_h.host()), 1.0e-4F);
    EXPECT_LE(max_diff(al_ref.host(), al_h.host()), 1.0e-4F);

    // 3. VRPO Q-Head Fwd & Persistent Dynamic-SMEM Bwd parity at canonical v7.1 dims (160, 16, 32).
    constexpr int kPd = kPrivFeatDim;  // 160
    constexpr int kAd = kActionWidth;  // 16
    constexpr int kRk = 32;
    const auto priv_h = rvec(static_cast<std::size_t>(kB) * kPd, -0.5F, 0.5F);
    std::vector<std::int8_t> desc_h(static_cast<std::size_t>(cap) * kAd);
    for (auto& x : desc_h) {
        x = static_cast<std::int8_t>(std::uniform_int_distribution<int>(-64, 64)(rng));
    }
    const auto wpriv_h = rvec(4U * kPd, -0.15F, 0.15F);
    const auto wact_h = rvec(4U * kAd, -0.15F, 0.15F);
    const auto upriv_h = rvec(4U * kRk * kPd, -0.12F, 0.12F);
    const auto uact_h = rvec(4U * kRk * kAd, -0.12F, 0.12F);
    const auto bias_h = rvec(4U, -0.2F, 0.2F);
    const auto qt_h = rvec(kB, -1.0F, 1.0F);
    const auto wt_v = rvec(kB, 0.25F, 1.5F);
    const DBuf<float> d_priv(priv_h), d_wpv(wpriv_h), d_wac(wact_h), d_up(upriv_h), d_ua(uact_h);
    const DBuf<float> d_bi(bias_h), d_qt(qt_h), d_wtv(wt_v);
    const DBuf<std::int8_t> d_desc(desc_h);
    const DBuf<float> ql_ref(cap * 4U), qp_ref(cap * 4U), qs_ref(cap);
    const DBuf<float> ql_h(cap * 4U), qp_h(cap * 4U), qs_h(cap);
    const DBuf<float> dwp_r(4U * kPd), dwa_r(4U * kAd), dup_r(4U * kRk * kPd),
        dua_r(4U * kRk * kAd);
    const DBuf<float> dbi_r(4U), dl_r(1U);
    const DBuf<float> dwp_h(4U * kPd), dwa_h(4U * kAd), dup_h(4U * kRk * kPd),
        dua_h(4U * kRk * kAd);
    const DBuf<float> dbi_h(4U), dl_h(1U);
    const V71VrpoQHeadConfig
        qcfg{kB, static_cast<int>(cap), kPd, kAd, kRk, kLam, 2.0F, 1.0F / kB, true};
    V71VrpoQHeadViews qv_r{};
    qv_r.priv_f32 = d_priv;
    qv_r.desc_i8 = d_desc;
    qv_r.offsets = d_off;
    qv_r.legal_count = d_lc;
    qv_r.chosen_idx = d_ch;
    qv_r.w_priv = d_wpv;
    qv_r.w_act = d_wac;
    qv_r.u_priv = d_up;
    qv_r.u_act = d_ua;
    qv_r.bias = d_bi;
    qv_r.q_target = d_qt;
    qv_r.weight = d_wtv;
    qv_r.q_logits_v4_out = ql_ref;
    qv_r.q_probs_v4_out = qp_ref;
    qv_r.q_pred_out = qs_ref;
    qv_r.d_w_priv = dwp_r;
    qv_r.d_w_act = dwa_r;
    qv_r.d_u_priv = dup_r;
    qv_r.d_u_act = dua_r;
    qv_r.d_bias = dbi_r;
    qv_r.d_loss_out = dl_r;
    V71VrpoQHeadViews qv_h = qv_r;
    qv_h.q_logits_v4_out = ql_h;
    qv_h.q_probs_v4_out = qp_h;
    qv_h.q_pred_out = qs_h;
    qv_h.d_w_priv = dwp_h;
    qv_h.d_w_act = dwa_h;
    qv_h.d_u_priv = dup_h;
    qv_h.d_u_act = dua_h;
    qv_h.d_bias = dbi_h;
    qv_h.d_loss_out = dl_h;
    launch_v71_vrpo_q_head_fwd(qcfg, qv_r);
    ASSERT_TRUE(try_launch_v71_vrpo_q_head_fwd_h100(qcfg, qv_h, nullptr));
    launch_v71_vrpo_q_head_bwd(qcfg, qv_r);
    ASSERT_TRUE(try_launch_v71_vrpo_q_head_bwd_h100(qcfg, qv_h, nullptr));
    EXPECT_LE(max_diff(ql_ref.host(), ql_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(qp_ref.host(), qp_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(qs_ref.host(), qs_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(dl_r.host(), dl_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(dbi_r.host(), dbi_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(dwp_r.host(), dwp_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(dwa_r.host(), dwa_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(dup_r.host(), dup_h.host()), 1.0e-5F);
    EXPECT_LE(max_diff(dua_r.host(), dua_h.host()), 1.0e-5F);
}

TEST(V71Phase5Oorasu, RunnerEndToEndChokugekiMinogashiAndRiichiUraGuard) {
    V71OorasuOptions opt{};
    opt.enabled = true;
    opt.tau_al = 2.0F;
    opt.ppo_lambda = 8.0F;
    V71OorasuPmcpaRunner runner(opt, 16);

    // 5 decisions packed at stride 2:
    //  0: East-4 non-All-Last (must NOT be modified)
    //  1: South-4 Chokugeki Ron (2,000 on seat 0 flips 2nd->1st +90; prior favors Pass)
    //  2: South-4 Non-Riichi Minogashi (1,000 Ron locks 4th -120; prior favors Ron)
    //  3: South-4 Riichi +1 ura guard (2,000 stays 4th, +1 ura 3,900 jumps to 3rd -> take Ron!)
    //  4: South-4 Riichi true Minogashi (even +1 ura 3,900 stays 4th -> Pass!)
    std::vector<V71OorasuDecisionMeta> metas(5U);
    // Dec 0: East 4 (not All-Last)
    metas[0].valid = 1U;
    metas[0].is_all_last = 0U;
    metas[0].round_num = 3U;
    metas[0].can_ron = 1U;
    metas[0].ron_pts = 1000;
    // Dec 1: South 4 Chokugeki
    metas[1].valid = 1U;
    metas[1].is_all_last = 1U;
    metas[1].seat = 1U;
    metas[1].dealer = 3U;
    metas[1].round_num = 7U;
    metas[1].live_wall = 20U;
    metas[1].can_ron = 1U;
    metas[1].ron_target_seat = 0U;
    metas[1].scores4 = {31900, 28000, 20100, 20000};
    metas[1].ron_pts = 2000;
    metas[1].ron_pts_ura1 = 3900;
    // Dec 2: South 4 Non-Riichi Minogashi
    metas[2].valid = 1U;
    metas[2].is_all_last = 1U;
    metas[2].seat = 2U;
    metas[2].dealer = 3U;
    metas[2].round_num = 7U;
    metas[2].live_wall = 24U;
    metas[2].can_ron = 1U;
    metas[2].ron_target_seat = 0U;
    metas[2].scores4 = {36000, 27000, 15000, 22000};
    metas[2].ron_pts = 1000;
    metas[2].ron_pts_ura1 = 2000;
    // Dec 3: South 4 Riichi where +1 ura escapes 4th (21,000 + 3,900 = 24,900 > 23,500)
    metas[3] = metas[2];
    metas[3].riichi_accepted = 1U;
    metas[3].scores4 = {32000, 23500, 21000, 23500};
    metas[3].ron_pts = 2000;
    metas[3].ron_pts_ura1 = 3900;
    // Dec 4: South 4 Riichi where EVEN +1 ura stays 4th (15,000 + 3,900 = 18,900 < 22,000)
    metas[4] = metas[2];
    metas[4].riichi_accepted = 1U;
    metas[4].ron_pts = 2000;
    metas[4].ron_pts_ura1 = 3900;

    const std::vector<std::uint32_t> offsets{0U, 2U, 4U, 6U, 8U};
    const std::vector<std::uint8_t> lc{2U, 2U, 2U, 2U, 2U};
    // MJAI action IDs: [Ron=74, Pass=84] per decision
    const std::vector<std::uint8_t> codes{74U, 84U, 74U, 84U, 74U, 84U, 74U, 84U, 74U, 84U};
    std::vector<float> logits{
        0.5F,
        -0.5F,  // dec 0 (unchanged)
        -1.0F,
        1.5F,  // dec 1 (prior favors Pass -> must flip to Ron!)
        2.0F,
        -1.0F,  // dec 2 (prior favors Ron -> must flip to Pass Minogashi!)
        1.0F,
        -1.0F,  // dec 3 (Riichi +1 ura escapes 4th -> must stay Ron!)
        2.0F,
        -1.0F,  // dec 4 (Riichi even +1 ura locks 4th -> must flip to Pass!)
    };
    const std::size_t n_reranked = runner.apply_host_logits(
        metas,
        offsets,
        lc,
        codes,
        /*is_action_kind=*/false,
        /*cand_stride=*/2U,
        logits.data(),
        nullptr
    );
    EXPECT_EQ(n_reranked, 4U);
    EXPECT_FLOAT_EQ(logits[0], 0.5F);
    EXPECT_FLOAT_EQ(logits[1], -0.5F);
    EXPECT_GT(logits[2], logits[3]);  // Chokugeki Ron beats Pass
    EXPECT_LT(logits[4], logits[5]);  // Non-Riichi 4th-lock Minogashi beats Ron
    EXPECT_GT(logits[6], logits[7]);  // Riichi +1 ura guard preserves Ron
    EXPECT_LT(logits[8], logits[9]);  // Riichi hopeless 4th-lock still Minogashi
}

TEST(V71Phase5Oorasu, OorasuSashikomiAndLethalAvoidance) {
    V71OorasuOptions opt{};
    opt.enabled = true;
    opt.tau_al = 2.0F;
    opt.ppo_lambda = 8.0F;
    V71OorasuPmcpaRunner runner(opt, 16);

    // Case 1: Pro-level Sashikomi in South 4.
    // Hero (seat 0, non-dealer) leads 1st with 38,000; dealer Toimen (seat 2) is 2nd with 31,000;
    // Shimocha (seat 1, non-dealer) is 3rd with 21,000; Kami (seat 3) is 4th with 10,000.
    // Dealing 2,000 into Shimocha on 4m (tile 3) immediately ends South 4 with Hero locked 1st (+90),
    // beating uncertain continuation (u_cont < 90). Prior favors safe 9p (tile 17).
    {
        V71OorasuDecisionMeta m{};
        m.valid = 1U;
        m.is_all_last = 1U;
        m.seat = 0U;
        m.dealer = 2U;
        m.round_num = 7U;
        m.live_wall = 18U;
        m.scores4 = {38000, 21000, 31000, 10000};
        mahcu::DealInTable34 dt{};
        dt.world_count = 100U;
        dt.deal_in_prob[3] = 0.80F;
        dt.opp_ron_prob[3][0] = 0.80F;  // rel 0 = Shimocha (seat 1)
        dt.opp_ron_pts[3][0] = 2000.0F;
        const std::array<std::uint8_t, 2> tiles37{3U, 17U};  // [4m, 9p]
        std::array<float, 2> logits{0.0F, 1.5F};  // prior favors safe 9p
        EXPECT_TRUE(runner.apply_host_discard_sashikomi_logits(m, tiles37, dt, logits));
        EXPECT_GT(logits[0], logits[1]);  // flips to 4m Sashikomi!
    }

    // Case 2: Lethal South-4 4th-place deal-in avoidance (including red-5 0s = tile 36).
    // Hero (seat 0) is 3rd (21,000), Kami (seat 3, rel 2) is 4th (19,500).
    // Dealing 5,200 into Kami on red 0s (tile 36 -> face 22, red suit 2) drops Hero to 4th (-120).
    {
        V71OorasuDecisionMeta m{};
        m.valid = 1U;
        m.is_all_last = 1U;
        m.seat = 0U;
        m.dealer = 1U;
        m.round_num = 7U;
        m.live_wall = 16U;
        m.scores4 = {21000, 34500, 25000, 19500};
        mahcu::DealInTable34 dt{};
        dt.world_count = 100U;
        dt.deal_in_prob[22] = 0.25F;
        dt.opp_ron_prob[22][2] = 0.25F;  // rel 2 = Kami (seat 3)
        dt.opp_ron_pts[22][2] = 2600.0F;
        dt.opp_ron_pts_red5[2][2] = 5200.0F;
        const std::array<std::uint8_t, 2> tiles37{36U, 17U};  // [0s, 9p]
        std::array<float, 2> logits{1.0F, 0.0F};  // prior favors 0s
        EXPECT_TRUE(runner.apply_host_discard_sashikomi_logits(m, tiles37, dt, logits));
        EXPECT_GT(logits[1], logits[0]);  // flips strongly to safe 9p!
    }
}

TEST(V71Phase5Oorasu, MahcuSearchPrimitivesInjectTileAndAnalyticalDealIn) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;
    mahcu::EngineConfig cfg{};
    mahcu::State root{};
    mahcu::u32 deal = 0U;
    mahcu::reset_with_seed(tables, root, 12345ULL, deal, cfg);
    const int hero = root.current_player;
    const int shimo = (hero + 1) & 3;
    const int toimen = (hero + 2) & 3;
    const int kami = (hero + 3) & 3;
    // Set clean deterministic state: Shimocha is in Riichi (no furiten), Toimen is non-Riichi
    // with 1p (face 9) in river so inject_belief_worlds marks 1p waits furiten, Kami concealed.
    for (int p = 0; p < mahcu::kPlayers; ++p) {
        root.players.riichi[p] = false;
        root.players.double_riichi[p] = false;
        root.players.ippatsu[p] = false;
        root.players.furiten_by_discard[p] = false;
        root.players.furiten_by_pass[p] = false;
        root.players.is_hand_concealed[p] = true;
        root.players.meld_counts[p] = 0;
        root.players.n_kan[p] = 0;
        root.players.discard_counts[p] = 0;
        for (int r = 0; r < mahcu::kMaxRiverTiles; ++r) {
            root.players.river[p][r] = mahcu::kEmptyRiver;
        }
    }
    root.players.riichi[shimo] = true;
    // Give Toimen a discarded 1p (face 9) so if Toimen waits on 1p, inject_belief_worlds marks furiten!
    root.players.river[toimen][0] = mahcu::river_pack_discard(9, false, false);
    root.players.discard_counts[toimen] = 1;
    root.round.ura_dora_indicators[0] = 0;  // known fixed ura for deterministic score check

    constexpr int kWorlds = 64;
    constexpr int kActs = 4;
    mahcu::CudaBatch worlds(tables, cfg, kWorlds, 777ULL);
    mahcu::CudaBatch tiled(tables, cfg, kWorlds * kActs, 778ULL);
    worlds.upload_state_broadcast_async(root, kWorlds);

    std::vector<std::uint8_t> h_hands(static_cast<std::size_t>(kWorlds) * 3U * 34U, 0U);
    std::vector<std::uint8_t> h_aka(static_cast<std::size_t>(kWorlds) * 3U * 3U, 0U);
    auto set_hand = [&](int k, int rel, std::initializer_list<int> tiles) {
        const std::size_t base =
            (static_cast<std::size_t>(k) * 3U + static_cast<std::size_t>(rel)) * 34U;
        for (int f : tiles) {
            h_hands[base + static_cast<std::size_t>(f)] += 1U;
        }
    };
    for (int k = 0; k < kWorlds; ++k) {
        // Rel 0 (Shimocha, Riichi): first 32 worlds wait on 1m(0) & 4m(3) (23m 456p 456s 789s 22p)
        // remaining 32 worlds are non-tenpai garbage.
        if (k < 32) {
            set_hand(k, 0, {1, 2, 12, 13, 14, 21, 22, 23, 24, 25, 26, 10, 10});
        } else {
            set_hand(k, 0, {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 28, 29, 30});
        }
        // Rel 1 (Toimen, non-Riichi):
        //   worlds 0..15: waits on 5m(4) with Tanyao (234m 34m 456p 456s 55s -> waits 2m(1) & 5m(4))
        //   worlds 16..31: waits on 1p(9) which is in Toimen's river -> MUST be marked furiten!
        //   worlds 32..63: non-tenpai
        if (k < 16) {
            set_hand(k, 1, {1, 2, 3, 2, 3, 12, 13, 14, 21, 22, 23, 22, 22});
        } else if (k < 32) {
            set_hand(
                k,
                1,
                {10, 11, 12, 13, 14, 21, 22, 23, 24, 25, 26, 31, 31}
            );  // waits 1p(9) & 4p(12)
        } else {
            set_hand(k, 1, {0, 4, 7, 10, 13, 16, 19, 22, 25, 27, 28, 31, 32});
        }
        // Rel 2 (Kami, concealed): last 16 worlds (48..63) hold 13-way Kokushi wait!
        if (k >= 48) {
            set_hand(k, 2, {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33});
        } else {
            set_hand(k, 2, {1, 4, 7, 10, 13, 16, 19, 22, 25, 27, 28, 29, 31});
        }
    }

    DBuf<std::uint8_t> d_hands(h_hands);
    DBuf<std::uint8_t> d_aka(h_aka);
    DBuf<mahcu::DealInTable34> d_dt(1U);

    mahcu::BeliefWorldInjectViews iv{};
    iv.opp_hands_3x34 = d_hands;
    iv.opp_aka_3x3 = d_aka;
    iv.hero_seat = hero;
    iv.num_worlds = kWorlds;
    worlds.inject_belief_worlds_async(iv);
    worlds.compute_analytical_dealin_table_async(hero, kWorlds, d_dt);

    // Also test tiling 64 worlds x 4 actions -> 256 lanes and computing identical deal-in table!
    tiled.tile_worlds_from_async(worlds, kWorlds, kActs);
    DBuf<mahcu::DealInTable34> d_dt_tiled(1U);
    tiled.compute_analytical_dealin_table_async(hero, kWorlds * kActs, d_dt_tiled);
    worlds.synchronize();
    tiled.synchronize();

    const mahcu::DealInTable34 dt = d_dt.host()[0];
    const mahcu::DealInTable34 dt_t = d_dt_tiled.host()[0];
    EXPECT_EQ(dt.world_count, static_cast<std::uint32_t>(kWorlds));
    EXPECT_EQ(dt_t.world_count, static_cast<std::uint32_t>(kWorlds * kActs));
    // Face 0 (1m): Shimocha waits in 32 worlds + Kami Kokushi waits in 16 disjoint worlds = 48/64 = 0.75!
    EXPECT_NEAR(dt.deal_in_prob[0], 0.75F, 1.0e-5F);
    EXPECT_NEAR(dt.opp_ron_prob[0][0], 0.50F, 1.0e-5F);
    EXPECT_NEAR(dt.opp_ron_prob[0][2], 0.25F, 1.0e-5F);
    // Face 3 (4m): Shimocha waits in 32/64 = 0.50!
    EXPECT_NEAR(dt.deal_in_prob[3], 0.50F, 1.0e-5F);
    // Face 4 (5m): Toimen Tanyao waits in 16/64 = 0.25! Red 0m (suit 0) MUST score >= normal 5m!
    EXPECT_NEAR(dt.opp_ron_prob[4][1], 0.25F, 1.0e-5F);
    EXPECT_GT(dt.opp_ron_pts[4][1], 0.0F);
    EXPECT_GT(dt.opp_ron_pts_red5[0][1], dt.opp_ron_pts[4][1]);
    // Face 9 (1p): Toimen's 16..31 worlds wait on 1p, which is in Toimen's river -> furiten -> 0.0!
    // Only Kami Kokushi (16/64 = 0.25) Rons 1p!
    EXPECT_NEAR(dt.opp_ron_prob[9][1], 0.0F, 1.0e-5F);
    EXPECT_NEAR(dt.opp_ron_prob[9][2], 0.25F, 1.0e-5F);
    // Kami Kokushi is Yakuman (32,000 non-dealer or 48,000 dealer)!
    EXPECT_GE(dt.opp_ron_pts[9][2], 32000.0F);
    // Tiled 256-lane batch MUST produce bit-identical probabilities and Ron points!
    for (int f = 0; f < 34; ++f) {
        EXPECT_NEAR(dt.deal_in_prob[f], dt_t.deal_in_prob[f], 1.0e-5F) << "face=" << f;
        EXPECT_NEAR(dt.expected_ron_pts[f], dt_t.expected_ron_pts[f], 1.0e-2F) << "face=" << f;
    }
    (void)kami;
}

TEST(V71Phase5Oorasu, Rung1BeliefSamplerConservation10000States) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    mahcu::EngineConfig cfg{};
    cfg.fused_riichi = true;
    std::mt19937_64 rng(0xC05E7A710BULL);
    std::uniform_real_distribution<float> u_logit(-2.5F, 2.5F);
    std::array<float, 34U * 4U> b1{};
    std::array<float, 3U> b2a{};
    std::array<float, 3U * 34U> b2b{};
    for (float& v : b1) {
        v = u_logit(rng);
    }
    for (float& v : b2a) {
        v = u_logit(rng);
    }
    for (float& v : b2b) {
        v = u_logit(rng);
    }

    int checked_states = 0;
    int riichi_opp_checks = 0;
    int riichi_tenpai_hits = 0;
    int total_worlds_checked = 0;
    V71BeliefSampleResult res{};
    mahcu::State st{};
    mahcu::u32 deal = 0U;
    std::uint64_t game_seed = 9001ULL;
    mahcu::reset_with_seed(tables, st, game_seed, deal, cfg);

    while (checked_states < 10000) {
        if (st.terminated || st.truncated) {
            ++game_seed;
            deal = 0U;
            mahcu::reset_with_seed(tables, st, game_seed, deal, cfg);
            continue;
        }
        const int hero = static_cast<int>(st.current_player) & 3;
        constexpr int kWorldsPerState = 4;
        sample_v71_belief_worlds_host(
            st,
            hero,
            b1.data(),
            b2a.data(),
            b2b.data(),
            kWorldsPerState,
            static_cast<std::uint64_t>(checked_states) * std::uint64_t{1315423911U} +
                std::uint64_t{7U},
            res
        );
        for (int w = 0; w < kWorldsPerState; ++w) {
            std::string err;
            ASSERT_TRUE(verify_v71_belief_world_conservation(st, hero, res, w, &err))
                << "state=" << checked_states << " w=" << w << " err=" << err;
            ++total_worlds_checked;
        }
        for (int r = 0; r < 3; ++r) {
            const int opp = (hero + 1 + r) & 3;
            if (st.players.riichi[opp] != 0) {
                riichi_opp_checks += kWorldsPerState;
                riichi_tenpai_hits +=
                    static_cast<int>(res.tenpai_worlds[static_cast<std::size_t>(r)]);
            }
        }
        ++checked_states;

        // Collect all legal actions (including fused riichi discards when legal) and step randomly.
        std::vector<int> legal;
        legal.reserve(40U);
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0 && a != mahcu::kActionRiichi) {
                legal.push_back(a);
            }
        }
        if (st.legal_action_mask[mahcu::kActionRiichi] != 0) {
            // Also exercise Riichi transitions cleanly by taking kActionRiichi directly occasionally.
            legal.push_back(mahcu::kActionRiichi);
        }
        ASSERT_FALSE(legal.empty());
        const int act = legal[static_cast<std::size_t>(rng() % legal.size())];
        mahcu::step_with_seed(tables, st, act, game_seed, deal, cfg);
    }
    EXPECT_EQ(checked_states, 10000);
    EXPECT_EQ(total_worlds_checked, 40000);
    if (riichi_opp_checks > 0) {
        const double rate =
            static_cast<double>(riichi_tenpai_hits) / static_cast<double>(riichi_opp_checks);
        EXPECT_GT(rate, 0.80) << "Riichi constructive tenpai rate too low: " << rate;
    }
}

TEST(V71Phase5Oorasu, Rung1BeliefForwardAndEndToEndSearchSmoke) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    V71ModelConfig actor_cfg{};
    actor_cfg.width = 128;
    actor_cfg.depth = 2;
    actor_cfg.heads = 2;
    actor_cfg.ff = 256;
    actor_cfg.belief_rank = 32;
    actor_cfg.enable_belief_heads = true;
    actor_cfg.is_priv_critic = false;

    V71ModelConfig priv_cfg = actor_cfg;
    priv_cfg.is_priv_critic = true;
    priv_cfg.enable_belief_heads = false;

    V71PolicyParams actor(actor_cfg, PrecisionMode::Bf16Sr);
    actor.init_seeded(101ULL);
    actor.sync_bf16_from_f32(false, 0ULL, 0U);
    V71PolicyParams priv(priv_cfg, PrecisionMode::Bf16Sr);
    priv.init_seeded(202ULL);
    priv.sync_bf16_from_f32(false, 0ULL, 0U);

    V71Rung1SearchConfig scfg{};
    scfg.enabled = true;
    scfg.num_worlds = 16;
    scfg.max_candidates = 3;
    scfg.voi_z_thresh = 0.0F;  // force full search on every turn for smoke coverage
    scfg.precision = PrecisionMode::Bf16Sr;
    scfg.prefer_bf16_vbank = true;

    V71Rung1SearchRunner searcher(tables, actor, &priv, scfg);
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::State st{};
    mahcu::u32 deal = 0U;
    mahcu::reset_with_seed(tables, st, 4242ULL, deal, ecfg);

    // Step 8 turns with Rung-1 search (including forcing one South-4 turn), verifying legality & stats.
    for (int t = 0; t < 8 && !st.terminated; ++t) {
        if (t == 5) {
            st.round.round = st.round.round_limit;  // exercise South-4 Sashikomi + 1-orbit search
        }
        mahcu::DealInTable34 dt{};
        const int act =
            searcher.select_action(st, std::uint64_t{9000U} + static_cast<std::uint64_t>(t), &dt);
        ASSERT_GE(act, 0);
        ASSERT_LT(act, mahcu::kNumActionsV71);
        if (mahcu::is_fused_riichi_action(act)) {
            EXPECT_NE(st.legal_action_mask[mahcu::kActionRiichi], 0U);
        } else {
            EXPECT_NE(st.legal_action_mask[act], 0U) << "illegal action=" << act;
        }
        mahcu::step_with_seed(tables, st, act, 4242ULL, deal, ecfg);
    }
    EXPECT_GE(searcher.stats().rollout_turns, 4U);
    EXPECT_GT(searcher.stats().total_ms, 0.0);
}

TEST(V71Phase5Oorasu, ExtractLaneRolloutMetaExactParity) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    constexpr int kLanes = 64;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch batch(tables, ecfg, kLanes, 0x7E57B001ULL);
    std::vector<mahcu::u64> seeds(kLanes);
    for (int i = 0; i < kLanes; ++i) {
        seeds[static_cast<std::size_t>(i)] =
            mahcu::u64{10000U} + static_cast<mahcu::u64>(i) * mahcu::u64{97U};
    }
    batch.reset_with_host_seeds(seeds.data());

    DBuf<mahcu::LaneRolloutMeta> d_meta(static_cast<std::size_t>(kLanes));
    DBuf<mahcu::i32> d_act(static_cast<std::size_t>(kLanes));
    std::vector<mahcu::State> h_st(static_cast<std::size_t>(kLanes));
    std::vector<mahcu::i32> h_act(static_cast<std::size_t>(kLanes), mahcu::kActionPass);
    std::mt19937_64 rng(0x51A7E2026ULL);

    for (int ply = 0; ply < 180; ++ply) {
        batch.extract_lane_rollout_meta_async(d_meta, kLanes);
        batch.download_states_on_stream(h_st.data());
        const auto h_meta = d_meta.host();

        for (int g = 0; g < kLanes; ++g) {
            const auto ug = static_cast<std::size_t>(g);
            const mahcu::State& st = h_st[ug];
            const mahcu::LaneRolloutMeta& lm = h_meta[ug];
            for (int p = 0; p < 4; ++p) {
                ASSERT_EQ(lm.scores[p], st.round.score[p]) << "ply=" << ply << " g=" << g;
                ASSERT_EQ(lm.init_wind[p], static_cast<std::uint8_t>(st.round.init_wind[p]))
                    << "ply=" << ply << " g=" << g;
            }
            ASSERT_EQ(lm.honba, st.round.honba) << "ply=" << ply << " g=" << g;
            ASSERT_EQ(lm.round, st.round.round) << "ply=" << ply << " g=" << g;
            ASSERT_EQ(lm.kyotaku, st.round.kyotaku) << "ply=" << ply << " g=" << g;
            ASSERT_EQ(lm.current_player, st.current_player) << "ply=" << ply << " g=" << g;
            const std::uint8_t exp_done =
                static_cast<std::uint8_t>((st.terminated ? 1U : 0U) | (st.truncated ? 2U : 0U));
            ASSERT_EQ(lm.done, exp_done) << "ply=" << ply << " g=" << g;
            const int exp_lw = std::clamp<int>(
                st.round.next_deck_ix - static_cast<int>(st.round.last_deck_ix) + 1,
                0,
                70
            );
            ASSERT_EQ(static_cast<int>(lm.live_wall), exp_lw) << "ply=" << ply << " g=" << g;
            std::uint8_t exp_rm = 0U;
            for (int p = 0; p < 4; ++p) {
                if (st.players.riichi[p]) {
                    exp_rm |= static_cast<std::uint8_t>(1U << p);
                }
            }
            ASSERT_EQ(lm.riichi_mask, exp_rm) << "ply=" << ply << " g=" << g;

            int pick = mahcu::kActionPass;
            if (!st.terminated && !st.truncated) {
                int legal_n = 0;
                int legal_buf[mahcu::kMaxActions];
                for (int a = 0; a < mahcu::kMaxActions; ++a) {
                    if (st.legal_action_mask[a] != 0 && a != mahcu::kActionRiichi) {
                        legal_buf[legal_n++] = a;
                    }
                }
                if (legal_n > 0) {
                    pick = legal_buf[rng() % static_cast<std::size_t>(legal_n)];
                }
            }
            h_act[ug] = static_cast<mahcu::i32>(pick);
        }
        cuda_check(
            cudaMemcpy(
                static_cast<mahcu::i32*>(d_act),
                h_act.data(),
                h_act.size() * sizeof(mahcu::i32),
                cudaMemcpyHostToDevice
            ),
            "meta parity h2d act"
        );
        batch.step_cohort_async(d_act, nullptr, /*fused_riichi=*/true);
    }
}

TEST(V71Phase5Oorasu, Rung1PrecomputedAndBatchedRootParity) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    V71ModelConfig actor_cfg{};
    actor_cfg.width = 128;
    actor_cfg.depth = 2;
    actor_cfg.heads = 2;
    actor_cfg.ff = 256;
    actor_cfg.belief_rank = 32;
    actor_cfg.enable_belief_heads = true;
    actor_cfg.is_priv_critic = false;

    V71ModelConfig priv_cfg = actor_cfg;
    priv_cfg.is_priv_critic = true;
    priv_cfg.enable_belief_heads = false;

    // In FP32, batch=1 vs batch=8 root + belief forward must match within 1e-4 across every head.
    V71PolicyParams actor(actor_cfg, PrecisionMode::Fp32);
    actor.init_seeded(303ULL);
    V71PolicyParams priv(priv_cfg, PrecisionMode::Fp32);
    priv.init_seeded(404ULL);

    constexpr int kG = 8;
    constexpr int kACap = kG * kMaxLegalCandsV71;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::CudaBatch env(tables, ecfg, kG, 0xBEEF1234ULL);
    std::vector<mahcu::u64> seeds(kG);
    for (int i = 0; i < kG; ++i) {
        seeds[static_cast<std::size_t>(i)] =
            mahcu::u64{7000U} + static_cast<mahcu::u64>(i) * mahcu::u64{31U};
    }
    env.reset_with_host_seeds(seeds.data());

    constexpr std::size_t kTF = static_cast<std::size_t>(kTokenCount) * kTokenWidth;
    DBuf<std::uint16_t> d_tok_u16(static_cast<std::size_t>(kG) * kTF);
    DBuf<std::uint16_t> d_slot(kG);
    DBuf<std::int8_t> d_desc_src(kACap * kActionWidth);
    DBuf<std::int8_t> d_desc_dst(kACap * kActionWidth);
    DBuf<std::uint32_t> d_off_src(kG);
    DBuf<std::uint32_t> d_off_dst(kG);
    DBuf<std::uint32_t> d_cur(8U);
    DBuf<std::uint32_t> d_ridx(kG);
    DBuf<std::uint8_t> d_lc_src(kG);
    DBuf<std::uint8_t> d_lc_dst(kG);
    DBuf<std::uint8_t> d_seat(kG);
    DBuf<std::uint8_t> d_flags(kG);
    DBuf<std::uint8_t> d_rid(kG);
    DBuf<float> d_tok_f32(static_cast<std::size_t>(kG) * kTF);
    DBuf<float> d_logits(kACap);
    DBuf<float> d_b1(static_cast<std::size_t>(kG) * 34U * 4U);
    DBuf<float> d_b2a(static_cast<std::size_t>(kG) * 3U);
    DBuf<float> d_b2b(static_cast<std::size_t>(kG) * 3U * 34U);

    mahcu::CompactArchiveViews turn{};
    turn.tokens = d_tok_u16;
    turn.slot = d_slot;
    turn.desc_i8 = d_desc_src;
    turn.offsets = d_off_src;
    turn.d_dec_cursor = d_cur;
    turn.d_act_cursor = static_cast<std::uint32_t*>(d_cur) + 1U;
    turn.d_turn_active = static_cast<std::uint32_t*>(d_cur) + 2U;
    turn.legal_count = d_lc_src;
    turn.seat = d_seat;
    turn.step_flags = d_flags;
    turn.round_id = d_rid;
    turn.cap_dec = kG;
    turn.cap_act = kACap;

    cuda_check(cudaMemset(d_cur, 0, 8U * sizeof(std::uint32_t)), "zero cur");
    env.encode_packet_v71_async(turn);
    const auto h_cur = d_cur.host();
    ASSERT_EQ(h_cur[0], static_cast<std::uint32_t>(kG));
    std::vector<std::uint32_t> ridx(kG);
    for (int i = 0; i < kG; ++i) {
        ridx[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    cuda_check(
        cudaMemcpy(
            static_cast<std::uint32_t*>(d_ridx),
            ridx.data(),
            ridx.size() * sizeof(std::uint32_t),
            cudaMemcpyHostToDevice
        ),
        "ridx"
    );
    kernels::BcV71GatherViews gv{};
    gv.row_idx = d_ridx;
    gv.src_tok = d_tok_u16;
    gv.src_desc = d_desc_src;
    gv.src_off = d_off_src;
    gv.src_lc = d_lc_src;
    gv.dst_tok_f32 = d_tok_f32;
    gv.dst_desc = d_desc_dst;
    gv.dst_off = d_off_dst;
    gv.dst_lc = d_lc_dst;
    gv.dst_total_cands = static_cast<std::uint32_t*>(d_cur) + 4U;
    gv.dst_overflow_cnt = static_cast<std::uint32_t*>(d_cur) + 5U;
    kernels::launch_v71_bc_gather_minibatch({kG, static_cast<int>(kTF), kACap}, gv);
    const auto h_cur2 = d_cur.host();
    const int na = static_cast<int>(h_cur2[4]);
    ASSERT_GT(na, 0);

    V71PolicyRunner runner;
    V71ForwardWorkspace ws(actor_cfg, kG, kACap, PrecisionMode::Fp32, false);
    V71ForwardInputs fi{};
    fi.tokens_f32 = d_tok_f32;
    fi.desc_i8 = d_desc_dst;
    fi.offsets = d_off_dst;
    fi.legal_count = d_lc_dst;
    fi.batch = kG;
    fi.total_cands = na;
    fi.cand_cap = na;
    V71ForwardOutputs fo{};
    fo.logits_out = d_logits;
    fo.b1_logits_out = d_b1;
    fo.b2a_logits_out = d_b2a;
    fo.b2b_logits_out = d_b2b;
    runner.forward(actor, ws, fi, fo);

    const auto h_slot = d_slot.host();
    const auto h_off = d_off_dst.host();
    const auto h_lc = d_lc_dst.host();
    const auto h_desc = d_desc_dst.host();
    const auto h_logits = d_logits.host();
    const auto h_b1 = d_b1.host();
    const auto h_b2a = d_b2a.host();
    const auto h_b2b = d_b2b.host();
    std::vector<mahcu::State> h_st(kG);
    env.download_states_on_stream(h_st.data());

    V71Rung1SearchConfig scfg{};
    scfg.enabled = true;
    scfg.num_worlds = 16;
    scfg.max_candidates = 2;
    scfg.voi_z_thresh = 0.0F;
    scfg.precision = PrecisionMode::Fp32;
    scfg.prefer_bf16_vbank = false;
    V71Rung1SearchRunner s_direct(tables, actor, &priv, scfg);
    V71Rung1SearchRunner s_pre(tables, actor, &priv, scfg);

    for (int r = 0; r < kG; ++r) {
        const auto ru = static_cast<std::size_t>(r);
        const int sl = static_cast<int>(h_slot[ru]);
        const auto off = static_cast<std::size_t>(h_off[ru]);
        const int dlc = static_cast<int>(h_lc[ru]);
        V71PrecomputedRoot pre{};
        pre.lc = dlc;
        pre.has_beliefs = true;
        pre.raw_logits.assign(
            h_logits.begin() + static_cast<std::ptrdiff_t>(off),
            h_logits.begin() + static_cast<std::ptrdiff_t>(off + static_cast<std::size_t>(dlc))
        );
        pre.raw_desc.assign(
            h_desc.begin() + static_cast<std::ptrdiff_t>(off * kActionWidth),
            h_desc.begin() +
                static_cast<std::ptrdiff_t>((off + static_cast<std::size_t>(dlc)) * kActionWidth)
        );
        std::memcpy(pre.b1.data(), h_b1.data() + ru * 34U * 4U, pre.b1.size() * sizeof(float));
        std::memcpy(pre.b2a.data(), h_b2a.data() + ru * 3U, pre.b2a.size() * sizeof(float));
        std::memcpy(pre.b2b.data(), h_b2b.data() + ru * 3U * 34U, pre.b2b.size() * sizeof(float));

        const std::uint64_t tseed = mahcu::u64{55555U} + static_cast<std::uint64_t>(r);
        const int a1 = s_direct.select_action(h_st[static_cast<std::size_t>(sl)], tseed);
        const int a2 =
            s_pre.select_action_precomputed(h_st[static_cast<std::size_t>(sl)], pre, tseed);
        EXPECT_EQ(a1, a2) << "mismatch at batched row=" << r << " sl=" << sl;
    }
}

TEST(V71Phase5Oorasu, Rung1RingSwapConservation10000Moves) {
    mahcu::TableSet table_set{};
    std::string table_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, table_err)) << table_err;
    const mahcu::Tables& tables = table_set.view;

    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    std::mt19937_64 rng(0x51A95A9ULL);
    std::uniform_real_distribution<float> u_logit(-2.0F, 2.0F);
    std::array<float, 34U * 4U> b1{};
    for (float& v : b1) {
        v = u_logit(rng);
    }

    mahcu::State st{};
    mahcu::u32 deal = 0U;
    std::uint64_t gseed = 424242ULL;
    mahcu::reset_with_seed(tables, st, gseed, deal, ecfg);

    V71BeliefSampleResult cur{};
    V71BeliefSampleResult prop{};
    int total_moves = 0;
    for (int s = 0; s < 500; ++s) {
        if (st.terminated || st.truncated) {
            ++gseed;
            deal = 0U;
            mahcu::reset_with_seed(tables, st, gseed, deal, ecfg);
        }
        const int hero = static_cast<int>(st.current_player) & 3;
        sample_v71_belief_worlds_host(
            st,
            hero,
            b1.data(),
            nullptr,
            nullptr,
            2,
            static_cast<std::uint64_t>(s) * mahcu::u64{1337U} + mahcu::u64{1U},
            cur
        );
        prop = cur;
        std::uint8_t nr_mask = 0U;
        for (int r = 0; r < 3; ++r) {
            if (st.players.riichi[(hero + 1 + r) & 3] == 0) {
                nr_mask |= static_cast<std::uint8_t>(1U << static_cast<unsigned int>(r));
            }
        }
        for (int m = 0; m < 20; ++m) {
            const int tgt_rel = m % 3;
            const float lpr = propose_v71_ringswap_world(
                cur,
                0,
                tgt_rel,
                nr_mask,
                b1.data(),
                static_cast<std::uint64_t>(s * 31 + m + 7),
                prop.opp_hands_3x34.data(),
                prop.opp_aka_3x3.data(),
                prop.wall_bag_34.data(),
                prop.wall_aka_3.data()
            );
            ASSERT_TRUE(std::isfinite(lpr));
            std::string err;
            ASSERT_TRUE(verify_v71_belief_world_conservation(st, hero, prop, 0, &err))
                << "s=" << s << " m=" << m << " err=" << err;
            cur = prop;
            ++total_moves;
        }
        std::vector<int> legal;
        for (int a = 0; a < mahcu::kMaxActions; ++a) {
            if (st.legal_action_mask[a] != 0 && a != mahcu::kActionRiichi) {
                legal.push_back(a);
            }
        }
        ASSERT_FALSE(legal.empty());
        mahcu::step_with_seed(
            tables,
            st,
            legal[static_cast<std::size_t>(rng() % legal.size())],
            gseed,
            deal,
            ecfg
        );
    }
    EXPECT_EQ(total_moves, 10000);
}

TEST(V71Phase5Oorasu, Rung1PonderAdaptExactConservation) {
    mahcu::TableSet table_set{};
    std::string load_err;
    ASSERT_TRUE(mahcu::load_tables(HYDRA3_TEST_ASSETS_DIR, table_set, load_err)) << load_err;
    const mahcu::Tables& tables = table_set.view;
    mahcu::EngineConfig ecfg{};
    ecfg.fused_riichi = true;
    mahcu::State st{};
    mahcu::u32 deal = 0U;
    mahcu::reset_with_seed(tables, st, 0xCAFEBABE1234ULL, deal, ecfg);

    // Advance until Hero (seat 0) has a 14-tile draw state, then synthesize the exact pre-draw
    // 13-tile public state (as seen right before Hero's draw during opponent think time).
    int hero = static_cast<int>(st.current_player) & 3;
    mahcu::State pre = st;
    int drawn_t37 = static_cast<int>(st.round.last_draw);
    ASSERT_GE(drawn_t37, 0);
    ASSERT_LT(drawn_t37, mahcu::kTileTypesWithRed);
    ASSERT_GT(pre.players.hand_with_red[hero][drawn_t37], 0);
    --pre.players.hand_with_red[hero][drawn_t37];
    mahcu::set_hand34(pre.players, hero);
    ++pre.round.next_deck_ix;

    constexpr int kWorlds = 64;
    V71BeliefSampleResult prev_worlds{};
    sample_v71_belief_worlds_host(
        pre,
        hero,
        nullptr,
        nullptr,
        nullptr,
        kWorlds,
        0x11223344ULL,
        prev_worlds
    );
    const V71PonderSlotKey prev_key = make_v71_ponder_key(pre, hero);

    // 1. Exact same state (claim-turn / pre-draw reuse) => 100% survival & exact conservation.
    V71BeliefSampleResult same_out{};
    const int surv_same =
        adapt_v71_pondered_worlds(pre, hero, prev_key, prev_worlds, 0x55AAULL, same_out);
    EXPECT_EQ(surv_same, kWorlds);
    for (int k = 0; k < kWorlds; ++k) {
        std::string err;
        ASSERT_TRUE(verify_v71_belief_world_conservation(pre, hero, same_out, k, &err))
            << "same k=" << k << " err=" << err;
    }

    // 2. Hero draw transition => exact wall-bag subtraction + SMC resample & 100% conservation.
    V71BeliefSampleResult draw_out{};
    const int surv_draw =
        adapt_v71_pondered_worlds(st, hero, prev_key, prev_worlds, 0x998877ULL, draw_out);
    EXPECT_GE(surv_draw, kWorlds / 4);
    for (int k = 0; k < kWorlds; ++k) {
        std::string err;
        ASSERT_TRUE(verify_v71_belief_world_conservation(st, hero, draw_out, k, &err))
            << "draw k=" << k << " err=" << err;
    }

    // 3. Incompatible state (different round) => clean -1 fallback.
    mahcu::State bad = st;
    bad.round.round = static_cast<mahcu::i8>(bad.round.round + 1);
    V71BeliefSampleResult bad_out{};
    EXPECT_EQ(adapt_v71_pondered_worlds(bad, hero, prev_key, prev_worlds, 0x1ULL, bad_out), -1);
}

}  // namespace
