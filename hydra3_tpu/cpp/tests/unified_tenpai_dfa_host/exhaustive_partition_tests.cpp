#include "tests/unified_tenpai_dfa_host/host_tests.hpp"

namespace hydra3_tpu_tests::unified_tenpai_dfa_host {

bool run_exhaustive_case(
    const char* name,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool run_mc_checks,
    std::uint64_t& rng
) {
    EnumContext ctx;
    ctx.dfa = &dfa;
    ctx.tb = &tb;
    ctx.rc_o = rc_o;
    ctx.avail = avail;
    ctx.odds = odds;
    for (int t = 0; t < kTileFaces; ++t) {
        if (avail[t] > 0U && odds[t] > 0.0) {
            ctx.active_faces[ctx.n_active++] = t;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(avail[ctx.active_faces[i]]);
    }
    enumerate_rec(ctx, 0, rc_o, 1.0);

    if (ctx.fp != 0 || ctx.fn != 0 || ctx.tenpai_hands.empty()) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: enum=%d tenpai=%zu fp=%d fn=%d\n",
            name,
            ctx.total_enumerated,
            ctx.tenpai_hands.size(),
            ctx.fp,
            ctx.fn
        );
        return false;
    }

    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, rc_o, avail, odds)) {
        std::fprintf(stderr, "FAIL[2/%s]: prepare failed\n", name);
        return false;
    }

    double brute_z = 0.0;
    for (const BruteHand& bh : ctx.tenpai_hands) {
        brute_z += bh.boltz_w;
    }
    const double log_z_err = std::fabs(ws.log_z_total() - std::log(brute_z));
    double sum_eval_p = 0.0;
    double max_p_err = 0.0;
    int overlap_cnt = 0;
    int multiwait_ge3 = 0;
    int max_waits = 0;
    std::unordered_map<HandKey, std::size_t, HandKeyHash> hand_to_idx;
    hand_to_idx.reserve(ctx.tenpai_hands.size() * 2U + 16U);

    for (std::size_t i = 0U; i < ctx.tenpai_hands.size(); ++i) {
        BruteHand& bh = ctx.tenpai_hands[i];
        bh.exact_p = bh.boltz_w / brute_z;
        const double lq = ws.eval_log_q(dfa, bh.key.h.data());
        bh.eval_p = std::exp(lq);
        sum_eval_p += bh.eval_p;
        const double pe = std::fabs(bh.eval_p - bh.exact_p);
        if (pe > max_p_err) {
            max_p_err = pe;
        }
        if (bh.is_std && bh.is_chii) {
            ++overlap_cnt;
        }
        if (bh.wait_cnt >= 3) {
            ++multiwait_ge3;
        }
        if (bh.wait_cnt > max_waits) {
            max_waits = bh.wait_cnt;
        }
        hand_to_idx.emplace(bh.key, i);
    }

    const double norm_err = std::fabs(sum_eval_p - 1.0);
    if (log_z_err > 1.0e-12 || norm_err > 1.0e-12 || max_p_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: log_z_err=%.3e norm_err=%.3e max_p_err=%.3e\n",
            name,
            log_z_err,
            norm_err,
            max_p_err
        );
        return false;
    }

    if (!run_mc_checks) {
        std::printf(
            "PASS[2/%s]: enum=%d tenpai=%zu (0 FP, 0 FN, overlap=%d, |W|>=3=%d, max|W|=%d) "
            "norm_err=%.2e max_p_err=%.2e\n",
            name,
            ctx.total_enumerated,
            ctx.tenpai_hands.size(),
            overlap_cnt,
            multiwait_ge3,
            max_waits,
            norm_err,
            max_p_err
        );
        return true;
    }

    // 100,000-sample empirical distribution + Chi-Squared + Theorem 6 IS unbiasedness.
    constexpr int kSamples = 100000;
    const std::size_t n_hands = ctx.tenpai_hands.size();
    std::vector<int> emp_cnt(n_hands, 0);

    // Construct non-uniform target posterior p(h) != q_DFA(h) and non-linear payoff f(h).
    std::vector<double> target_p(n_hands, 0.0);
    std::vector<double> payoff_f(n_hands, 0.0);
    double sum_p_raw = 0.0;
    for (std::size_t i = 0U; i < n_hands; ++i) {
        const BruteHand& bh = ctx.tenpai_hands[i];
        const double mult = (bh.wait_cnt >= 3 ? 2.2 : 1.0) *
            ((bh.is_std && bh.is_chii) ? 3.5 : 1.0) * (bh.is_chii ? 1.4 : 1.0);
        target_p[i] = bh.exact_p * mult;
        sum_p_raw += target_p[i];
        payoff_f[i] = static_cast<double>(bh.wait_cnt) + (bh.is_chii ? 2.5 : 0.0) +
            ((bh.is_std && bh.is_chii) ? 4.0 : 0.0) + 0.5 * static_cast<double>(bh.key.h[0]);
    }
    double exact_ep_f = 0.0;
    double alg_is_ep_f = 0.0;
    double alg_is_norm = 0.0;
    for (std::size_t i = 0U; i < n_hands; ++i) {
        target_p[i] /= sum_p_raw;
        exact_ep_f += target_p[i] * payoff_f[i];
        const double q_i = ctx.tenpai_hands[i].eval_p;
        alg_is_ep_f += q_i * ((target_p[i] / q_i) * payoff_f[i]);
        alg_is_norm += q_i * (target_p[i] / q_i);
    }
    if (std::fabs(alg_is_ep_f - exact_ep_f) > 1.0e-12 || std::fabs(alg_is_norm - 1.0) > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: algebraic Theorem 6 IS identity failed (ep_err=%.3e norm_err=%.3e)\n",
            name,
            std::fabs(alg_is_ep_f - exact_ep_f),
            std::fabs(alg_is_norm - 1.0)
        );
        return false;
    }

    double is_sum_wf = 0.0;
    double is_sum_wf2 = 0.0;
    double is_sum_w = 0.0;
    double snis_sum_d2 = 0.0;
    double max_fb_err = 0.0;

    for (int s = 0; s < kSamples; ++s) {
        HandKey hk;
        double log_q_fb = 0.0;
        if (!ws.sample(dfa, rng, hk.h.data(), &log_q_fb)) {
            std::fprintf(stderr, "FAIL[2/%s]: sample failed at s=%d\n", name, s);
            return false;
        }
        const auto it = hand_to_idx.find(hk);
        if (it == hand_to_idx.end()) {
            std::fprintf(stderr, "FAIL[2/%s]: sampled hand outside GT tenpai set\n", name);
            return false;
        }
        const std::size_t idx = it->second;
        const double eval_lq = ws.eval_log_q(dfa, hk.h.data());
        const double fb_err = std::fabs(log_q_fb - eval_lq);
        if (fb_err > max_fb_err) {
            max_fb_err = fb_err;
        }
        ++emp_cnt[idx];

        const double w_is = target_p[idx] / ctx.tenpai_hands[idx].eval_p;
        const double wf = w_is * payoff_f[idx];
        const double wd = w_is * (payoff_f[idx] - exact_ep_f);
        is_sum_wf += wf;
        is_sum_wf2 += wf * wf;
        is_sum_w += w_is;
        snis_sum_d2 += wd * wd;
    }

    // Group hands sorted by exact_p into bins with expected count >= 25 for Pearson Chi-Squared.
    std::vector<std::size_t> order(n_hands);
    for (std::size_t i = 0U; i < n_hands; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), ProbDescCmp{&ctx.tenpai_hands});

    std::vector<double> bin_exp;
    std::vector<double> bin_obs;
    double cur_e = 0.0;
    double cur_o = 0.0;
    for (std::size_t i = 0U; i < n_hands; ++i) {
        const std::size_t idx = order[i];
        cur_e += ctx.tenpai_hands[idx].exact_p * static_cast<double>(kSamples);
        cur_o += static_cast<double>(emp_cnt[idx]);
        if (cur_e >= 25.0) {
            bin_exp.push_back(cur_e);
            bin_obs.push_back(cur_o);
            cur_e = 0.0;
            cur_o = 0.0;
        }
    }
    if (cur_e > 0.0) {
        if (!bin_exp.empty()) {
            bin_exp.back() += cur_e;
            bin_obs.back() += cur_o;
        } else {
            bin_exp.push_back(cur_e);
            bin_obs.push_back(cur_o);
        }
    }

    double chi2 = 0.0;
    for (std::size_t b = 0U; b < bin_exp.size(); ++b) {
        const double diff = bin_obs[b] - bin_exp[b];
        chi2 += (diff * diff) / bin_exp[b];
    }
    const double df = static_cast<double>(bin_exp.size() > 1U ? (bin_exp.size() - 1U) : 1U);
    const double chi2_z = (chi2 - df) / std::sqrt(2.0 * df);

    const double is_mean = is_sum_wf / static_cast<double>(kSamples);
    const double is_var =
        std::max(0.0, (is_sum_wf2 / static_cast<double>(kSamples)) - is_mean * is_mean);
    const double is_se = std::sqrt(is_var / static_cast<double>(kSamples));
    const double is_z = (is_se > 0.0) ? std::fabs(is_mean - exact_ep_f) / is_se : 0.0;
    const double snis_mean = is_sum_wf / is_sum_w;
    const double snis_se =
        std::sqrt(snis_sum_d2 / (static_cast<double>(kSamples) * static_cast<double>(kSamples)));
    const double snis_z = (snis_se > 0.0) ? std::fabs(snis_mean - exact_ep_f) / snis_se : 0.0;

    if (overlap_cnt <= 0 || max_fb_err > 1.0e-12 || std::fabs(chi2_z) > 4.0 || is_z > 2.5 ||
        snis_z > 2.5) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: overlap=%d max_fb_err=%.2e chi2=%.2f (df=%.0f, z=%.2f) "
            "IS=%.6f exact=%.6f SE=%.6f (z=%.2f, snis_z=%.2f)\n",
            name,
            overlap_cnt,
            max_fb_err,
            chi2,
            df,
            chi2_z,
            is_mean,
            exact_ep_f,
            is_se,
            is_z,
            snis_z
        );
        return false;
    }

    std::printf(
        "PASS[2/%s]: enum=%d tenpai=%zu (0 FP/FN, overlap=%d, |W|>=3=%d, max|W|=%d) "
        "norm_err=%.2e chi2=%.1f/%.0f (z=%.2f) IS=%.5f vs exact=%.5f (%.2f SE)\n",
        name,
        ctx.total_enumerated,
        n_hands,
        overlap_cnt,
        multiwait_ge3,
        max_waits,
        norm_err,
        chi2,
        df,
        chi2_z,
        is_mean,
        exact_ep_f,
        is_z
    );
    return true;
}

bool test_2_exhaustive_partition_and_law(
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb
) {
    std::uint64_t rng = 0x517CC1B727220A95ULL;
    double odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        odds[t] = 0.35 + 2.65 * uniform_unit(rng);
    }

    // Case 2A: rc_o=13 tight supply with Ryanpeikou/Chiitoi overlap + Standard + multi-wait.
    std::uint8_t av_a[kTileFaces] = {};
    av_a[0] = 2U;
    av_a[1] = 2U;
    av_a[2] = 2U;
    av_a[12] = 2U;
    av_a[13] = 2U;
    av_a[14] = 2U;
    av_a[24] = 2U;
    av_a[25] = 2U;
    av_a[26] = 2U;
    av_a[27] = 2U;
    av_a[28] = 2U;
    if (!run_exhaustive_case("2A_ryanpeikou_chii_std", dfa, tb, 13, av_a, odds, true, rng)) {
        return false;
    }

    // Case 2B: rc_o=13 Chinitsu containing 1/2/3/4/5/6/7/9-wait (Chuuren) + Ryanpeikou overlap.
    std::uint8_t av_b[kTileFaces] = {};
    av_b[0] = 3U;
    av_b[1] = 2U;
    av_b[2] = 2U;
    av_b[3] = 2U;
    av_b[4] = 2U;
    av_b[5] = 2U;
    av_b[6] = 1U;
    av_b[7] = 2U;
    av_b[8] = 3U;
    if (!run_exhaustive_case("2B_chuuren9_multiwait", dfa, tb, 13, av_b, odds, true, rng)) {
        return false;
    }

    // Case 2C: rc_o=13 Kokushi 13-wait + 1-wait tight supply.
    std::uint8_t av_c[kTileFaces] = {};
    for (int f : kOrphanFaces) {
        av_c[f] = 1U;
    }
    av_c[0] = 2U;
    av_c[17] = 2U;
    av_c[33] = 2U;
    if (!run_exhaustive_case("2C_kokushi_13w_1w", dfa, tb, 13, av_c, odds, false, rng)) {
        return false;
    }

    // Case 2D: rc_o=7 (mc=2 open hand) with multi-wait suit + honors.
    std::uint8_t av_d[kTileFaces] = {};
    av_d[0] = 2U;
    av_d[1] = 2U;
    av_d[2] = 2U;
    av_d[3] = 2U;
    av_d[4] = 2U;
    av_d[27] = 2U;
    av_d[28] = 2U;
    av_d[29] = 2U;
    if (!run_exhaustive_case("2D_open_rc7_honors", dfa, tb, 7, av_d, odds, false, rng)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::unified_tenpai_dfa_host
