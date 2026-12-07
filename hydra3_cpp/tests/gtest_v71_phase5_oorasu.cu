#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "hydra3/arena.hpp"
#include "hydra3/v71/phase5.hpp"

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

}  // namespace
