#include "tests/v8_search_select_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_search_select_host {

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

}  // namespace hydra3_tpu_tests::v8_search_select_host
