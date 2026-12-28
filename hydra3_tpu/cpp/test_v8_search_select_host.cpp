// Standalone host unit test & microbenchmark for v8_search_select_batch.hpp:
// 1. select_halving_survivors_batch_f64: keep_k, pin_incumbent T/F, exact ties, zero-weight
//    uniform fallback, residual CV, leakage-aware & margin-gate halving, 1T == 4T, OOB guards.
// 2. select_final_actions_batch_f64: plain God-Equation, MP-Leakage piKL (det T/F, Defect #1
//    negative q_tilde continuous tilt, Defect #4 stoch_flipped, small-tilt Bregman KL, GGSE blend),
//    Constant-Sum Margin Gate (blocking/allowing, Defect #2 KL anchor, GGSE), pure GGSE,
//    prior_kl_floor < 0, paired CRN SE with partial NaN worlds & CV, zero/neg/NaN weights, 1T == 4T.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "v8_search_select_batch.hpp"

namespace {

using namespace hydra3::tpu::v8;

void req(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

double u01_test(std::uint64_t& st) noexcept {
    st = splitmix64_select(st);
    return static_cast<double>(st >> 11U) * (1.0 / 9007199254740992.0);
}

struct FinalOutBuf {
    std::vector<std::int32_t> pos;
    std::vector<double> ess, jensen, se, kl, leak;
    std::vector<std::uint8_t> blk, flip;

    explicit FinalOutBuf(int G)
        : pos(static_cast<std::size_t>(G), -9),
          ess(static_cast<std::size_t>(G), -1.0),
          jensen(static_cast<std::size_t>(G), -1.0),
          se(static_cast<std::size_t>(G), -1.0),
          kl(static_cast<std::size_t>(G), -1.0),
          leak(static_cast<std::size_t>(G), -1.0),
          blk(static_cast<std::size_t>(G), 9U),
          flip(static_cast<std::size_t>(G), 9U) {}

    SearchFinalSelectOut view() noexcept {
        return {
            pos.data(),
            ess.data(),
            jensen.data(),
            se.data(),
            kl.data(),
            leak.data(),
            blk.data(),
            flip.data()
        };
    }

    bool operator==(const FinalOutBuf& o) const noexcept {
        return pos == o.pos && ess == o.ess && jensen == o.jensen && se == o.se && kl == o.kl &&
            leak == o.leak && blk == o.blk && flip == o.flip;
    }
};

void test_halving_survivors() {
    constexpr int kG = 8, kM = 4, kK = 8;
    const auto gu = static_cast<std::size_t>(kG), mu = static_cast<std::size_t>(kM),
               ku = static_cast<std::size_t>(kK);
    std::vector<double> lp(gu * mu, 0.0), q(gu * mu * ku, 0.0), w(gu * ku, 1.0);
    std::vector<double> qo(gu * 3U * mu * ku, 0.0), cvm(gu * mu, 0.0), cvw(gu * mu * ku, 0.0);
    std::vector<std::int32_t> sin(gu * mu, -1), scnt(gu, kM), kused(gu, kK);

    for (int g = 0; g < kG; ++g) {
        const auto gb = static_cast<std::size_t>(g);
        for (int m = 0; m < kM; ++m) {
            sin[gb * mu + static_cast<std::size_t>(m)] = m;
            lp[gb * mu + static_cast<std::size_t>(m)] = std::log(0.4 - 0.05 * m);
        }
    }

    auto set_q = [&](int g, int m, double val) {
        const auto base = (static_cast<std::size_t>(g) * mu + static_cast<std::size_t>(m)) * ku;
        std::fill_n(q.data() + base, ku, val);
    };
    auto set_qo = [&](int g, int o, int m, double val) {
        const auto base = ((static_cast<std::size_t>(g) * 3U + static_cast<std::size_t>(o)) * mu +
                           static_cast<std::size_t>(m)) *
            ku;
        std::fill_n(qo.data() + base, ku, val);
    };

    // Root 0: plain ranking (candidates 3 and 2 beat 0 and 1).
    set_q(0, 0, 0.0);
    set_q(0, 1, 0.1);
    set_q(0, 2, 0.5);
    set_q(0, 3, 0.8);
    // Root 1: exact ties across all 4 (with tau=0 -> stable smaller index [0, 1] wins).
    for (int m = 0; m < kM; ++m) {
        set_q(1, m, 0.25);
        lp[1U * mu + static_cast<std::size_t>(m)] = 0.0;
    }
    // Root 2: zero weights -> uniform fallback picks [1, 3].
    std::fill_n(w.data() + 2U * ku, ku, 0.0);
    set_q(2, 0, -0.5);
    set_q(2, 1, 0.9);
    set_q(2, 2, -0.2);
    set_q(2, 3, 0.7);
    // Root 3: kingmaker cand 1 (+2.0 hero, +3.0 opp0) vs clean cand 2 (+1.8) & cand 3 (+1.5).
    set_q(3, 0, 0.0);
    set_q(3, 1, 2.0);
    set_q(3, 2, 1.8);
    set_q(3, 3, 1.5);
    set_qo(3, 0, 1, 3.0);
    set_qo(3, 1, 1, -2.5);
    set_qo(3, 2, 1, -2.5);
    // Root 4: subset surv_in = [1, 2, 3] (no incumbent 0!) -> pin_incumbent must NOT inject 0.
    sin[4U * mu + 0U] = 1;
    sin[4U * mu + 1U] = 2;
    sin[4U * mu + 2U] = 3;
    sin[4U * mu + 3U] = -1;
    scnt[4] = 3;
    set_q(4, 1, 0.2);
    set_q(4, 2, 0.9);
    set_q(4, 3, 0.7);
    // Root 5: residual CV flips cand 0 from worst to best.
    set_q(5, 0, 0.0);
    set_q(5, 1, 0.4);
    set_q(5, 2, 0.3);
    set_q(5, 3, 0.2);
    cvm[5U * mu + 0U] = 1.0;
    // Root 6: k_used=4 prefix differs from k=4..7 tail.
    kused[6] = 4;
    for (int k = 0; k < kK; ++k) {
        q[(6U * mu + 0U) * ku + static_cast<std::size_t>(k)] = (k < 4) ? 0.9 : -5.0;
        q[(6U * mu + 1U) * ku + static_cast<std::size_t>(k)] = (k < 4) ? 0.8 : -5.0;
        q[(6U * mu + 2U) * ku + static_cast<std::size_t>(k)] = (k < 4) ? 0.1 : 5.0;
        q[(6U * mu + 3U) * ku + static_cast<std::size_t>(k)] = (k < 4) ? 0.0 : 5.0;
    }
    // Root 7: only 1 valid survivor -> stays count 1.
    scnt[7] = 1;
    sin[7U * mu + 0U] = 2;

    SearchSelectBatchView in{
        lp.data(),
        q.data(),
        nullptr,
        w.data(),
        nullptr,
        nullptr,
        sin.data(),
        scnt.data(),
        kused.data(),
        nullptr,
        kG,
        kM,
        kK
    };
    SearchSelectConfig cfg{};
    cfg.tau = 0.025;
    cfg.keep_k = 2;
    cfg.pin_incumbent = false;

    std::vector<std::int32_t> so1(gu * mu, 99), cnt1(gu, -1), so4(gu * mu, 99), cnt4(gu, -1);
    select_halving_survivors_batch_f64(in, cfg, so1.data(), cnt1.data(), 1);
    select_halving_survivors_batch_f64(in, cfg, so4.data(), cnt4.data(), 4);
    req(so1 == so4 && cnt1 == cnt4, "halving 1T == 4T");
    req(cnt1[0] == 2 && so1[0] == 2 && so1[1] == 3 && so1[2] == -1 && so1[3] == -1,
        "halving root 0 plain");
    req(cnt1[1] == 2 && so1[4] == 0 && so1[5] == 1, "halving root 1 exact tie stable");
    req(cnt1[2] == 2 && so1[8] == 1 && so1[9] == 3, "halving root 2 zero-weight fallback");
    req(cnt1[3] == 2 && so1[12] == 1 && so1[13] == 2, "halving root 3 no-leak keeps kingmaker");
    req(cnt1[4] == 2 && so1[16] == 2 && so1[17] == 3, "halving root 4 subset no 0");
    req(cnt1[5] == 2 && so1[20] == 1 && so1[21] == 2, "halving root 5 without CV");
    req(cnt1[6] == 2 && so1[24] == 0 && so1[25] == 1, "halving root 6 respects k_used=4");
    req(cnt1[7] == 1 && so1[28] == 2 && so1[29] == -1, "halving root 7 m_s<=keep");

    // Pin incumbent + residual CV.
    cfg.pin_incumbent = true;
    in.cv_mean = cvm.data();
    in.cv_worlds = cvw.data();
    select_halving_survivors_batch_f64(in, cfg, so1.data(), cnt1.data(), 1);
    req(so1[0] == 0 && so1[1] == 3, "halving pin_incumbent replaces worst survivor with 0");
    req(so1[16] == 2 && so1[17] == 3, "halving pin_incumbent never injects absent 0");
    req(so1[20] == 0 && so1[21] == 1, "halving residual CV flips root 5");

    // Leakage-aware halving (mp_pikl_leak_weight = 0.25 -> root 3 kingmaker penalized 2.0-0.75=1.25).
    in.cv_mean = nullptr;
    in.cv_worlds = nullptr;
    in.q_opps_acc = qo.data();
    cfg.pin_incumbent = false;
    cfg.mp_pikl_leak_weight = 0.25;
    select_halving_survivors_batch_f64(in, cfg, so1.data(), cnt1.data(), 1);
    req(so1[12] == 2 && so1[13] == 3, "halving mp_pikl_leak_weight drops kingmaker 1");

    // Margin-gate halving (tau_m = 0.10 -> cand 1 m_hat=3.0 inadmissible; cands 2,3 admissible).
    cfg.mp_pikl_leak_weight = 0.0;
    cfg.margin_gate_tau_m = 0.10;
    select_halving_survivors_batch_f64(in, cfg, so1.data(), cnt1.data(), 1);
    req(so1[12] == 2 && so1[13] == 3, "halving margin_gate prioritizes admissible cands");

    // Strict total order on {+inf, NaN, -inf, 0.0}: +inf > 0.0 > -inf > NaN (no sort UB).
    {
        const double inf = std::numeric_limits<double>::infinity();
        const double qn = std::numeric_limits<double>::quiet_NaN();
        const std::vector<double> lp_nf(4, 0.0), w_nf(2, 1.0);
        // cand 0: NaN, cand 1: -inf, cand 2: +inf, cand 3: 0.0
        const std::vector<double> q_nf = {qn, qn, -inf, -inf, inf, inf, 0.0, 0.0};
        SearchSelectBatchView in_nf{
            lp_nf.data(),
            q_nf.data(),
            nullptr,
            w_nf.data(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            1,
            4,
            2
        };
        SearchSelectConfig cfg_nf{};
        cfg_nf.tau = 0.0;
        cfg_nf.keep_k = 2;
        std::vector<std::int32_t> o_nf(4, -9), c_nf(1, -9);
        select_halving_survivors_batch_f64(in_nf, cfg_nf, o_nf.data(), c_nf.data(), 1);
        req(c_nf[0] == 2 && o_nf[0] == 2 && o_nf[1] == 3, "halving +inf > 0.0 > -inf > NaN (k=2)");
        cfg_nf.keep_k = 3;
        select_halving_survivors_batch_f64(in_nf, cfg_nf, o_nf.data(), c_nf.data(), 1);
        req(c_nf[0] == 3 && o_nf[0] == 1 && o_nf[1] == 2 && o_nf[2] == 3,
            "halving +inf > 0.0 > -inf > NaN (k=3 drops NaN)");
    }

    // Negative / OOB bounds guards.
    std::vector<std::int32_t> bad_sin = {-5, 99, -1, 4}, bad_cnt = {-3}, bad_ku = {-2};
    SearchSelectBatchView in_bad = in;
    in_bad.G = 1;
    in_bad.surv_in = bad_sin.data();
    in_bad.surv_cnt = bad_cnt.data();
    in_bad.k_used = bad_ku.data();
    std::vector<std::int32_t> b_out(mu, 7), b_cnt(1, 7);
    select_halving_survivors_batch_f64(in_bad, cfg, b_out.data(), b_cnt.data(), 1);
    req(b_cnt[0] == 0 && b_out[0] == -1, "halving negative surv_cnt/surv_in guard");
    in_bad.G = -2;
    select_halving_survivors_batch_f64(in_bad, cfg, b_out.data(), b_cnt.data(), 1);
}

void test_final_actions_all_regimes() {
    // 1. Plain God-Equation + residual CV + paired CRN SE with partial NaN worlds on eliminated 0.
    {
        constexpr int kG = 3, kM = 3, kK = 4;
        const std::vector<double> lp = {
            std::log(0.6),
            std::log(0.3),
            std::log(0.1),  // root 0
            std::log(0.95),
            std::log(0.05),
            -20.0,  // root 1 (kl floor test)
            0.0,
            0.0,
            0.0  // root 2 (exact tie)
        };
        const double qn = std::numeric_limits<double>::quiet_NaN();
        const std::vector<double> q = {
            // root 0: cand 0 has NaN in worlds 2..3 (eliminated in stage 1), cand 1 & 2 finite.
            0.10,
            0.20,
            qn,
            qn,
            0.50,
            0.60,
            0.55,
            0.65,
            0.20,
            0.30,
            0.25,
            0.35,
            // root 1: cand 2 has slightly higher Q (+0.10) but huge -20 log-prior.
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.10,
            0.10,
            0.10,
            0.10,
            // root 2: exact tie across all 3.
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
            0.5
        };
        const std::vector<double> w = {1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1};
        const std::vector<std::int32_t> sin = {1, 2, -1, 0, 1, 2, 0, 1, 2};
        const std::vector<std::int32_t> scnt = {2, 3, 3};
        const std::vector<std::int32_t> kused = {4, 4, 4};

        SearchSelectBatchView in{
            lp.data(),
            q.data(),
            nullptr,
            w.data(),
            nullptr,
            nullptr,
            sin.data(),
            scnt.data(),
            kused.data(),
            nullptr,
            kG,
            kM,
            kK
        };
        SearchSelectConfig cfg{};
        cfg.tau = 0.025;
        FinalOutBuf o(kG);
        auto ov = o.view();
        select_final_actions_batch_f64(in, cfg, ov, 1);
        // Root 0: cand 1 wins, shared worlds with cand 0 are k={0,1}, diff={0.40,0.40} -> se=0.0.
        // ESS of [1,2,1,2]: sum=6, p=[1/6,2/6,1/6,2/6], sum_p2=10/36, n_eff=3.6, ess_r=0.9.
        req(o.pos[0] == 1 && std::abs(o.ess[0] - 0.9) <= 1.0e-12 &&
                std::abs(o.jensen[0] - 0.0) <= 1.0e-12 && std::abs(o.se[0] - 0.0) <= 1.0e-12,
            "plain root 0 exact metrics");
        // Root 1: without prior_kl_floor, 0.10 + 0.025*(-20) = -0.40 < 0.0 -> cand 0 wins.
        req(o.pos[1] == 0 && o.kl[1] == 0.0 && o.blk[1] == 0U && o.flip[1] == 0U,
            "plain root 1 no kl floor");
        // Root 2: exact tie -> cand 0 wins.
        req(o.pos[2] == 0, "plain root 2 exact tie");

        // With prior_kl_floor = -1.0, root 1 cand 2 score = 0.10 + 0.025*(-1.0) = +0.075 > 0.0!
        cfg.prior_kl_floor = -1.0;
        select_final_actions_batch_f64(in, cfg, ov, 1);
        req(o.pos[1] == 2, "prior_kl_floor < 0 lifts clamped prior challenger");

        // Non-zero paired CRN SE & residual CV verification on root 0.
        std::vector<double> q_var = q;
        q_var[4] = 0.50;
        q_var[5] = 0.90;  // diff vs cand 0 (0.10, 0.20) = [0.40, 0.70] on weights [1, 2].
        in.q_acc = q_var.data();
        cfg.prior_kl_floor = 0.0;
        select_final_actions_batch_f64(in, cfg, ov, 1);
        // p_sh = [1/3, 2/3], n_eff = 1/(5/9) = 1.8, mu = 0.6, var = (1/3)*0.04 + (2/3)*0.01 = 0.02.
        const double exp_se = std::sqrt(0.02 / (1.8 - 1.0));
        req(std::abs(o.se[0] - exp_se) <= 1.0e-12, "paired_crn_se_vs_prior exact");
    }

    // 2. MP-Leakage piKL: kingmaker rejection, Defect #1 negative q_tilde, small-tilt Bregman KL,
    //    det=True vs det=False symmetry breaking, and GGSE blend.
    {
        constexpr int kM = 3, kK = 4;
        const std::vector<double> lp = {std::log(0.34), std::log(0.33), std::log(0.33)};
        const std::vector<double> q = {0, 0, 0, 0, 2.0, 2.0, 2.0, 2.0, 1.8, 1.8, 1.8, 1.8};
        std::vector<double> qo(3U * kM * kK, 0.0);
        for (int k = 0; k < kK; ++k) {
            qo[(0U * kM + 1U) * kK + k] = 3.0;
            qo[(1U * kM + 1U) * kK + k] = -2.5;
            qo[(2U * kM + 1U) * kK + k] = -2.5;
            qo[(1U * kM + 2U) * kK + k] = -0.9;
            qo[(2U * kM + 2U) * kK + k] = -0.9;
        }
        const std::vector<double> w(kK, 1.0);
        const std::uint64_t rs = derive_anti_gridlock_root_seed_u64(91000ULL, 7ULL, 0, 12ULL);
        SearchSelectBatchView in{
            lp.data(),
            q.data(),
            qo.data(),
            w.data(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &rs,
            1,
            kM,
            kK
        };
        SearchSelectConfig cfg{};
        cfg.mp_pikl_tau = 0.05;
        cfg.mp_pikl_leak_weight = 0.0;
        cfg.mp_pikl_deterministic = true;
        FinalOutBuf o(1);
        auto ov = o.view();
        select_final_actions_batch_f64(in, cfg, ov, 1);
        req(o.pos[0] == 1 && o.kl[0] > 0.5 && o.flip[0] == 0U, "mp_pikl no-leak picks 1");

        cfg.mp_pikl_leak_weight = 0.25;
        cfg.mp_pikl_deterministic = false;
        select_final_actions_batch_f64(in, cfg, ov, 1);
        req(o.pos[0] == 2 && std::abs(o.leak[0] - 0.0) <= 1.0e-12 && o.kl[0] > 0.5 &&
                o.flip[0] == 0U,
            "mp_pikl leak_weight rejects kingmaker without false stoch_flip");

        // Defect #1: negative q_tilde (max_adv <= 0) keeps continuous Boltzmann piKL tilt.
        const std::vector<double> lp_di = {std::log(0.55), std::log(0.45)};
        const std::vector<double> q_di = {0, 0, 0, 0, -0.8, -0.8, -0.8, -0.8};
        SearchSelectBatchView in_di{
            lp_di.data(),
            q_di.data(),
            nullptr,
            w.data(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            &rs,
            1,
            2,
            kK
        };
        cfg.mp_pikl_leak_weight = 0.0;
        cfg.mp_pikl_deterministic = true;
        select_final_actions_batch_f64(in_di, cfg, ov, 1);
        const double p1 = (0.45 * std::exp(-16.0)) / (0.55 + 0.45 * std::exp(-16.0));
        const double p0 = 1.0 - p1;
        const double exp_kl = p0 * std::log(p0 / 0.55) + p1 * std::log(p1 / 0.45);
        req(o.pos[0] == 0 && std::abs(o.kl[0] - exp_kl) <= 1.0e-12 && o.kl[0] > 0.5,
            "Defect #1 negative q_tilde continuous Boltzmann KL exact");

        // Small-tilt Taylor Bregman KL precision (alpha = 1e-6 / 0.05 = 2e-5 << 0.5).
        const std::vector<double> q_sm = {0, 0, 0, 0, 1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6};
        in_di.q_acc = q_sm.data();
        select_final_actions_batch_f64(in_di, cfg, ov, 1);
        // KL(pi || p0) ~ 0.5 * Var_p0(q / tau) = 0.5 * (0.55 * 0.45) * (2e-5)^2 = 4.95e-11.
        const double exp_sm_kl = 0.5 * 0.55 * 0.45 * 4.0e-10;
        req(std::abs(o.kl[0] - exp_sm_kl) / exp_sm_kl < 1.0e-4,
            "small-tilt Taylor Bregman KL accurate");

        // GGSE blend on top of MP-Leakage piKL.
        in_di.q_acc = q_di.data();
        cfg.ggse_eps = 0.20;
        select_final_actions_batch_f64(in_di, cfg, ov, 1);
        const double p1_g = 0.80 * p1 + 0.20 * 0.45;
        const double p0_g = 1.0 - p1_g;
        const double exp_kl_g = p0_g * std::log(p0_g / 0.55) + p1_g * std::log(p1_g / 0.45);
        req(o.pos[0] == 0 && std::abs(o.kl[0] - exp_kl_g) <= 1.0e-12, "mp_pikl + ggse_eps KL");

        // Exact tie stochastic symmetry breaking (det=True vs det=False across 64 roots).
        constexpr int kT = 64;
        std::vector<double> lp_t(kT * 2U, std::log(0.5)), q_t(kT * 2U * 4U, 1.0), w_t(kT * 4U, 1.0);
        std::vector<std::uint64_t> rs_t(kT);
        for (int g = 0; g < kT; ++g) {
            rs_t[static_cast<std::size_t>(g)] = derive_anti_gridlock_root_seed_u64(
                91000ULL,
                42ULL,
                g & 3,
                static_cast<std::uint64_t>(g)
            );
        }
        SearchSelectBatchView in_t{
            lp_t.data(),
            q_t.data(),
            nullptr,
            w_t.data(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            rs_t.data(),
            kT,
            2,
            4
        };
        SearchSelectConfig cfg_t{};
        cfg_t.mp_pikl_tau = 0.05;
        cfg_t.mp_pikl_deterministic = true;
        FinalOutBuf ot_det(kT), ot_st1(kT), ot_st4(kT);
        auto ov_det = ot_det.view(), ov_st1 = ot_st1.view(), ov_st4 = ot_st4.view();
        select_final_actions_batch_f64(in_t, cfg_t, ov_det, 1);
        for (int g = 0; g < kT; ++g) {
            req(ot_det.pos[static_cast<std::size_t>(g)] == 0 &&
                    ot_det.flip[static_cast<std::size_t>(g)] == 0U &&
                    ot_det.kl[static_cast<std::size_t>(g)] == 0.0,
                "mp_pikl det=True tie always picks 0");
        }
        cfg_t.mp_pikl_deterministic = false;
        select_final_actions_batch_f64(in_t, cfg_t, ov_st1, 1);
        select_final_actions_batch_f64(in_t, cfg_t, ov_st4, 4);
        req(ot_st1 == ot_st4, "mp_pikl stochastic 1T == 4T");
        int n0 = 0, n1 = 0, nflip = 0;
        for (int g = 0; g < kT; ++g) {
            n0 += (ot_st1.pos[static_cast<std::size_t>(g)] == 0);
            n1 += (ot_st1.pos[static_cast<std::size_t>(g)] == 1);
            nflip += (ot_st1.flip[static_cast<std::size_t>(g)] == 1U);
            req(ot_st1.flip[static_cast<std::size_t>(g)] ==
                    static_cast<std::uint8_t>(ot_st1.pos[static_cast<std::size_t>(g)] != 0),
                "stoch_flipped matches chosen != det_mode");
        }
        req(n0 > 15 && n1 > 15 && nflip == n1, "mp_pikl det=False breaks ties cleanly");
    }

    // 3. Constant-Sum Margin Gate (blocking, allowing, Defect #2 KL anchor, GGSE) + Pure GGSE.
    {
        constexpr int kG = 3, kM = 2, kK = 4;
        const std::vector<double> lp = {
            std::log(0.60),
            std::log(0.40),  // root 0: leaky challenger blocked
            std::log(0.95),
            std::log(0.05),  // root 1: Defect #2 KL anchor holds incumbent
            std::log(0.60),
            std::log(0.40)  // root 2: clean challenger allowed (m_hat=0.05<=0.10)
        };
        const std::vector<double> q = {0, 0, 0, 0, 1.5,   1.5,   1.5,   1.5,
                                       0, 0, 0, 0, 0.005, 0.005, 0.005, 0.005,
                                       0, 0, 0, 0, 1.5,   1.5,   1.5,   1.5};
        std::vector<double> qo(kG * 3U * kM * kK, 0.0);
        for (int k = 0; k < kK; ++k) {
            qo[(0U * 3U + 0U) * kM * kK + 1U * kK + k] = 0.80;
            qo[(2U * 3U + 0U) * kM * kK + 1U * kK + k] = 0.05;
        }
        const std::vector<double> w(kG * kK, 1.0);
        const std::vector<std::uint64_t> rs = {101ULL, 202ULL, 303ULL};
        SearchSelectBatchView in{
            lp.data(),
            q.data(),
            qo.data(),
            w.data(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            rs.data(),
            kG,
            kM,
            kK
        };
        SearchSelectConfig cfg{};
        cfg.tau = 0.025;
        cfg.margin_gate_tau_m = 0.10;
        FinalOutBuf o(kG);
        auto ov = o.view();
        select_final_actions_batch_f64(in, cfg, ov, 1);
        req(o.pos[0] == 0 && o.blk[0] == 1U && o.leak[0] == 0.0 && o.flip[0] == 0U,
            "margin_gate blocks leaky challenger");
        req(o.pos[1] == 0 && o.blk[1] == 0U, "margin_gate Defect #2 preserves KL anchor");
        req(o.pos[2] == 1 && o.blk[2] == 0U && std::abs(o.leak[2] - 0.05) <= 1.0e-12,
            "margin_gate allows clean challenger");

        // Pure GGSE (eps=0.40) across 64 seeds flips cleanly.
        constexpr int kP = 64;
        std::vector<double> lp_p(kP * 2U), q_p(kP * 2U * 4U, 0.0), w_p(kP * 4U, 1.0);
        std::vector<std::uint64_t> rs_p(kP);
        for (int g = 0; g < kP; ++g) {
            lp_p[g * 2U] = std::log(0.5);
            lp_p[g * 2U + 1U] = std::log(0.5);
            for (int k = 0; k < 4; ++k) {
                q_p[(g * 2U + 1U) * 4U + k] = 1.0;
            }
            rs_p[static_cast<std::size_t>(g)] = 7000ULL + static_cast<std::uint64_t>(g);
        }
        SearchSelectBatchView in_p{
            lp_p.data(),
            q_p.data(),
            nullptr,
            w_p.data(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            rs_p.data(),
            kP,
            2,
            4
        };
        SearchSelectConfig cfg_p{};
        cfg_p.ggse_eps = 0.40;
        FinalOutBuf op(kP);
        auto ovp = op.view();
        select_final_actions_batch_f64(in_p, cfg_p, ovp, 1);
        int flips = 0;
        for (int g = 0; g < kP; ++g) {
            flips += (op.flip[static_cast<std::size_t>(g)] == 1U);
            req(op.pos[static_cast<std::size_t>(g)] ==
                    (op.flip[static_cast<std::size_t>(g)] ? 0 : 1),
                "pure GGSE flip matches non-best");
        }
        req(flips > 2 && flips < kP - 5, "pure GGSE stochastic flips occur");
    }

    // 4. Zero/negative/NaN weights & negative bounds guards.
    {
        constexpr int kG = 5, kM = 3, kK = 4;
        const std::vector<double> lp(kG * kM, 0.0), q(kG * kM * kK, 0.5);
        std::vector<double> w(kG * kK, 1.0);
        std::fill_n(w.data() + 0U * kK, kK, 0.0);  // root 0: zero
        w[1U * kK + 2U] = -0.1;  // root 1: neg
        w[2U * kK + 1U] = std::numeric_limits<double>::quiet_NaN();  // root 2: NaN
        const std::vector<std::int32_t> scnt = {3, 3, 3, 0, -2}, ku = {4, 4, 4, 4, -1};
        SearchSelectBatchView in{
            lp.data(),
            q.data(),
            nullptr,
            w.data(),
            nullptr,
            nullptr,
            nullptr,
            scnt.data(),
            ku.data(),
            nullptr,
            kG,
            kM,
            kK
        };
        SearchSelectConfig cfg{};
        FinalOutBuf o(kG);
        auto ov = o.view();
        select_final_actions_batch_f64(in, cfg, ov, 1);
        for (int g = 0; g < kG; ++g) {
            const auto gb = static_cast<std::size_t>(g);
            req(o.pos[gb] == -1 && o.ess[gb] == 0.0 && o.jensen[gb] == 0.0 && o.se[gb] == 0.0 &&
                    o.kl[gb] == 0.0 && o.leak[gb] == 0.0 && o.blk[gb] == 0U && o.flip[gb] == 0U,
                "invalid root returns -1 & zeros");
        }
        in.G = -1;
        select_final_actions_batch_f64(in, cfg, ov, 1);
        in.G = 2;
        in.q_acc = nullptr;
        select_final_actions_batch_f64(in, cfg, ov, 1);
        req(o.pos[0] == -1 && o.pos[1] == -1, "null q_acc returns -1");
    }

    // 5. Fail-closed non-finite guard on survivor 0's q_acc, log_pi, and q_opps_acc.
    {
        constexpr int kG = 3, kM = 2, kK = 4;
        const double qn = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> lp(kG * kM, std::log(0.5)), q(kG * kM * kK, 0.5),
            qo(kG * 3U * kM * kK, 0.0), w(kG * kK, 1.0);
        // Root 0: NaN in survivor 0's q_acc (even with finite survivor 1 -> must fail closed!).
        q[0] = qn;
        // Root 1: NaN in survivor 0's log_pi.
        lp[1U * kM] = qn;
        // Root 2: NaN in survivor 0's q_opps_acc (active under mp_pikl_leak_weight > 0).
        qo[(2U * 3U + 0U) * kM * kK + 0U] = qn;
        SearchSelectBatchView in{
            lp.data(),
            q.data(),
            qo.data(),
            w.data(),
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            nullptr,
            kG,
            kM,
            kK
        };
        SearchSelectConfig cfg{};
        cfg.mp_pikl_tau = 0.05;
        cfg.mp_pikl_leak_weight = 0.25;
        cfg.mp_pikl_deterministic = true;
        FinalOutBuf o(kG);
        auto ov = o.view();
        select_final_actions_batch_f64(in, cfg, ov, 1);
        for (int g = 0; g < kG; ++g) {
            const auto gb = static_cast<std::size_t>(g);
            req(o.pos[gb] == -1 && o.ess[gb] == 0.0 && o.jensen[gb] == 0.0 && o.se[gb] == 0.0 &&
                    o.kl[gb] == 0.0 && o.leak[gb] == 0.0 && o.blk[gb] == 0U && o.flip[gb] == 0U,
                "non-finite q_acc/log_pi/q_opps_acc fails closed to -1");
        }
    }
}

void bench_and_mt_determinism() {
    constexpr int kG = 64, kM = 4, kK = 64;
    const auto gu = static_cast<std::size_t>(kG), mu = static_cast<std::size_t>(kM),
               ku = static_cast<std::size_t>(kK);
    std::vector<double> lp(gu * mu), q(gu * mu * ku), qo(gu * 3U * mu * ku), w(gu * ku);
    std::vector<double> cvm(gu * mu), cvw(gu * mu * ku);
    std::vector<std::uint64_t> rs(gu);
    std::uint64_t rng = 0x1486CAFE00000042ULL;
    for (int g = 0; g < kG; ++g) {
        rs[static_cast<std::size_t>(g)] =
            derive_anti_gridlock_root_seed_u64(91000ULL, g, g & 3, 10);
        for (int k = 0; k < kK; ++k) {
            w[static_cast<std::size_t>(g) * ku + static_cast<std::size_t>(k)] = 0.2 + u01_test(rng);
        }
        for (int m = 0; m < kM; ++m) {
            const auto gm = static_cast<std::size_t>(g) * mu + static_cast<std::size_t>(m);
            lp[gm] = -0.3 * m - u01_test(rng);
            cvm[gm] = -0.05 * u01_test(rng);
            for (int k = 0; k < kK; ++k) {
                q[gm * ku + static_cast<std::size_t>(k)] = u01_test(rng) * 2.0 - 1.0;
                cvw[gm * ku + static_cast<std::size_t>(k)] = -0.1 * u01_test(rng);
                for (int o = 0; o < 3; ++o) {
                    qo[((static_cast<std::size_t>(g) * 3U + static_cast<std::size_t>(o)) * mu +
                        static_cast<std::size_t>(m)) *
                           ku +
                       static_cast<std::size_t>(k)] = u01_test(rng) * 2.0 - 1.0;
                }
            }
        }
    }
    SearchSelectBatchView in{
        lp.data(),
        q.data(),
        qo.data(),
        w.data(),
        cvm.data(),
        cvw.data(),
        nullptr,
        nullptr,
        nullptr,
        rs.data(),
        kG,
        kM,
        kK
    };
    SearchSelectConfig cfg{};
    cfg.mp_pikl_tau = 0.05;
    cfg.mp_pikl_leak_weight = 0.25;
    cfg.pin_incumbent = true;
    FinalOutBuf o1(kG), o4(kG);
    auto v1 = o1.view(), v4 = o4.view();
    select_final_actions_batch_f64(in, cfg, v1, 1);
    select_final_actions_batch_f64(in, cfg, v4, 4);
    req(o1 == o4, "final mp_pikl+CV 1T == 4T");

    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kIters = 200;
    std::int64_t chk = 0;
    for (int it = 0; it < kIters; ++it) {
        select_final_actions_batch_f64(in, cfg, v1, 1);
        chk += o1.pos[0];
    }
    const double us_1t =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
        kIters;
    req(chk >= 0, "bench chk");
    std::printf(
        "PASS v8_search_select_host | G=%d M=%d K=%d | 1T=%.2f us/batch (%.2f us/root)\n",
        kG,
        kM,
        kK,
        us_1t,
        us_1t / kG
    );
}

}  // namespace

int main() {
    test_halving_survivors();
    test_final_actions_all_regimes();
    bench_and_mt_determinism();
    return 0;
}
