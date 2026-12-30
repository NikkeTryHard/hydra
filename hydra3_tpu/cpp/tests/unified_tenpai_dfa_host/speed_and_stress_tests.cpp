#include "tests/unified_tenpai_dfa_host/host_tests.hpp"

namespace hydra3_tpu_tests::unified_tenpai_dfa_host {

bool test_3_speed_and_memory_budget() {
    using Clock = std::chrono::steady_clock;

    const auto t0 = Clock::now();
    UnifiedTenpaiAutomaton fresh_dfa;
    const auto t1 = Clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const std::size_t used_b = fresh_dfa.used_table_bytes();
    const double used_kib = static_cast<double>(used_b) / 1024.0;
    const std::size_t auto_b = sizeof(UnifiedTenpaiAutomaton);
    const std::size_t ws_b = sizeof(UnifiedTenpaiDfaWorkspace);

    std::printf(
        "BENCH[3]: build=%.3f ms | suit=%u states/%u edges (max_indeg=%u) | "
        "honor=%u states/%u edges | table=%.2f KiB (%zu B) | sizeof(Auto)=%.2f KiB | "
        "sizeof(Workspace)=%.2f KiB\n",
        build_ms,
        fresh_dfa.suit().total_states,
        fresh_dfa.suit().total_edges,
        fresh_dfa.suit().max_in_deg,
        fresh_dfa.honor().total_states,
        fresh_dfa.honor().total_edges,
        used_kib,
        used_b,
        static_cast<double>(auto_b) / 1024.0,
        static_cast<double>(ws_b) / 1024.0
    );

    std::uint64_t rng = 0xCAFEBABE12345678ULL;
    std::uint8_t avail[kTileFaces];
    double odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        avail[t] = static_cast<std::uint8_t>(2U + (splitmix64_next(rng) % 3U));
        odds[t] = std::exp((uniform_unit(rng) - 0.5) * 3.0);
    }

    UnifiedTenpaiDfaWorkspace ws;
    constexpr int kIters = 200;
    static constexpr int kKs[2] = {64, 192};
    static constexpr int kRcos[2] = {13, 7};
    volatile double sink = 0.0;

    for (int ri = 0; ri < 2; ++ri) {
        const int rc_o = kRcos[ri];
        const auto p0 = Clock::now();
        for (int it = 0; it < kIters; ++it) {
            if (!ws.prepare(fresh_dfa, rc_o, avail, odds)) {
                std::fprintf(stderr, "FAIL[3]: benchmark prepare failed\n");
                return false;
            }
            sink += ws.log_z_total();
        }
        const auto p1 = Clock::now();
        const double prep_us = std::chrono::duration<double, std::micro>(p1 - p0).count() / kIters;

        for (int ki = 0; ki < 2; ++ki) {
            const int k_worlds = kKs[ki];
            const auto s0 = Clock::now();
            for (int it = 0; it < kIters; ++it) {
                ws.prepare(fresh_dfa, rc_o, avail, odds);
                for (int w = 0; w < k_worlds; ++w) {
                    std::uint8_t h34[kTileFaces];
                    ws.sample(fresh_dfa, rng, h34, nullptr);
                    sink += ws.eval_log_q(fresh_dfa, h34);
                }
            }
            const auto s1 = Clock::now();
            const double batch_us =
                std::chrono::duration<double, std::micro>(s1 - s0).count() / kIters;
            const double per_world_us = batch_us / static_cast<double>(k_worlds);
            const double pure_sample_us =
                std::max(0.0, batch_us - prep_us) / static_cast<double>(k_worlds);
            std::printf(
                "BENCH[3]: rc_o=%2d K=%3d | prepare=%.2f us | batch=%.2f us | "
                "amortized=%.3f us/world | sample+eval=%.3f us/world\n",
                rc_o,
                k_worlds,
                prep_us,
                batch_us,
                per_world_us,
                pure_sample_us
            );
        }
    }
    if (used_b >= 65536U || !std::isfinite(static_cast<double>(sink))) {
        std::fprintf(stderr, "FAIL[3]: memory/sink budget exceeded (used_b=%zu)\n", used_b);
        return false;
    }
    return true;
}

bool check_stress_case_samples(
    const char* label,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool include_copy_mult,
    int n_samples,
    std::uint64_t& rng,
    double& out_max_diff
) {
    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, rc_o, avail, odds, include_copy_mult) || !ws.has_valid_hand()) {
        std::fprintf(stderr, "FAIL[4A/%s]: prepare failed\n", label);
        return false;
    }
    if (!std::isfinite(ws.log_z_total())) {
        std::fprintf(stderr, "FAIL[4A/%s]: non-finite log_z_total\n", label);
        return false;
    }
    double e_cnt[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_cnt)) {
        std::fprintf(stderr, "FAIL[4A/%s]: compute_face_marginals failed\n", label);
        return false;
    }
    double e_sum = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const double cap = static_cast<double>(std::min<int>(avail[t], 4));
        if (!std::isfinite(e_cnt[t]) || e_cnt[t] < -1.0e-15 || e_cnt[t] > cap + 1.0e-12) {
            std::fprintf(stderr, "FAIL[4A/%s]: bad marginal t=%d val=%.6e\n", label, t, e_cnt[t]);
            return false;
        }
        e_sum += e_cnt[t];
    }
    if (std::fabs(e_sum - static_cast<double>(rc_o)) > 1.0e-11) {
        std::fprintf(stderr, "FAIL[4A/%s]: marginal sum=%.12f expected %d\n", label, e_sum, rc_o);
        return false;
    }

    const int mc = 4 - (rc_o - 1) / 3;
    double max_diff = 0.0;
    for (int s = 0; s < n_samples; ++s) {
        std::uint8_t h34[kTileFaces] = {};
        double log_q_fb = 0.0;
        if (!ws.sample(dfa, rng, h34, &log_q_fb)) {
            std::fprintf(stderr, "FAIL[4A/%s]: sample failed at s=%d\n", label, s);
            return false;
        }
        int tot = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            if (h34[t] > avail[t] || h34[t] > 4U || (h34[t] > 0U && odds[t] <= 0.0)) {
                std::fprintf(stderr, "FAIL[4A/%s]: illegal tile count t=%d\n", label, t);
                return false;
            }
            tot += static_cast<int>(h34[t]);
        }
        if (tot != rc_o || shanten_u8(tb, h34, mc) != 0 || tenpai_mask_u8(tb, h34, mc) == 0ULL) {
            std::fprintf(stderr, "FAIL[4A/%s]: invalid tenpai sample at s=%d\n", label, s);
            return false;
        }
        const double lq_eval = ws.eval_log_q(dfa, h34);
        const double diff = std::fabs(log_q_fb - lq_eval);
        if (!std::isfinite(log_q_fb) || !std::isfinite(lq_eval) || diff > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[4A/%s]: log_q mismatch fb=%.15f eval=%.15f diff=%.3e\n",
                label,
                log_q_fb,
                lq_eval,
                diff
            );
            return false;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    out_max_diff = max_diff;
    return true;
}

bool test_4a_wave29a_stress_cases(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb) {
    std::uint64_t rng = 0x29A02026DEADBEEFULL;
    std::uint8_t full_avail[kTileFaces];
    std::memset(full_avail, 4, sizeof(full_avail));

    // 1a. Extreme odds spanning 1e-12..1.0 and 1e-35..1.0.
    double odds_1e12[kTileFaces];
    double odds_1e35[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        const double frac = static_cast<double>(t) / static_cast<double>(kTileFaces - 1);
        odds_1e12[t] = std::pow(10.0, -12.0 * frac);
        odds_1e35[t] = std::pow(10.0, -35.0 * frac);
    }
    double diff_1e12 = 0.0;
    double diff_1e35 = 0.0;
    if (!check_stress_case_samples(
            "odds_1e-12_to_1",
            dfa,
            tb,
            13,
            full_avail,
            odds_1e12,
            false,
            200,
            rng,
            diff_1e12
        ) ||
        !check_stress_case_samples(
            "odds_1e-35_to_1",
            dfa,
            tb,
            13,
            full_avail,
            odds_1e35,
            false,
            200,
            rng,
            diff_1e35
        )) {
        return false;
    }

    // 1b. Dead high-odds face 1.0 with 1e-35 active faces (Kokushi) + 1e-60 active (Standard)
    //     + extreme 1e+200 dead face with 1e-200 active faces (tropical fallback + dead pruning).
    std::uint8_t av_dead_koku[kTileFaces] = {};
    double odds_dead_koku[kTileFaces] = {};
    double odds_dead_koku_ext[kTileFaces] = {};
    for (int f : kOrphanFaces) {
        av_dead_koku[f] = 1U;
        odds_dead_koku[f] = 1.0e-35;
        odds_dead_koku_ext[f] = 1.0e-200;
    }
    av_dead_koku[0] = 2U;
    av_dead_koku[13] = 4U;  // 5p cannot form any tenpai hand with avail-1 orphans.
    odds_dead_koku[13] = 1.0;
    odds_dead_koku_ext[13] = 1.0e+200;

    double diff_dead_koku = 0.0;
    double diff_dead_koku_ext = 0.0;
    if (!check_stress_case_samples(
            "dead_1.0_active_1e-35_koku",
            dfa,
            tb,
            13,
            av_dead_koku,
            odds_dead_koku,
            false,
            200,
            rng,
            diff_dead_koku
        ) ||
        !check_stress_case_samples(
            "dead_1e200_active_1e-200_koku",
            dfa,
            tb,
            13,
            av_dead_koku,
            odds_dead_koku_ext,
            true,
            200,
            rng,
            diff_dead_koku_ext
        )) {
        return false;
    }

    // Standard-tenpai dead high-odds face: 123m 456m 789m 1z1z 2z2z (shanpon, 13 tiles) + dead 5p.
    std::uint8_t av_dead_std[kTileFaces] = {};
    double odds_dead_std[kTileFaces] = {};
    for (int r = 0; r < 9; ++r) {
        av_dead_std[r] = 1U;
        odds_dead_std[r] = 1.0e-60;
    }
    av_dead_std[27] = 2U;
    av_dead_std[28] = 2U;
    odds_dead_std[27] = 1.0e-60;
    odds_dead_std[28] = 1.0e-60;
    av_dead_std[13] = 1U;  // 5p is completely unusable here.
    odds_dead_std[13] = 1.0;
    double diff_dead_std = 0.0;
    if (!check_stress_case_samples(
            "dead_1.0_active_1e-60_std",
            dfa,
            tb,
            13,
            av_dead_std,
            odds_dead_std,
            false,
            100,
            rng,
            diff_dead_std
        )) {
        return false;
    }

    // Verify dead face marginal is exact 0.0 and analytic log_z_total matches 13 * log(1e-60).
    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, 13, av_dead_std, odds_dead_std)) {
        std::fprintf(stderr, "FAIL[4A]: dead_std prepare failed\n");
        return false;
    }
    const double expected_log_z = 13.0 * std::log(1.0e-60);
    if (std::fabs(ws.log_z_total() - expected_log_z) > 1.0e-11) {
        std::fprintf(
            stderr,
            "FAIL[4A]: dead_std log_z=%.12f expected=%.12f\n",
            ws.log_z_total(),
            expected_log_z
        );
        return false;
    }
    double e_dead_std[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_dead_std) || e_dead_std[13] != 0.0) {
        std::fprintf(stderr, "FAIL[4A]: dead face marginal must be exact 0.0\n");
        return false;
    }

    // 2. NaN / +Inf / -Inf / -1.0 rejected (both on active avail > 0 and zero avail == 0 faces).
    const double bad_vals[4] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -1.0,
    };
    for (int bi = 0; bi < 4; ++bi) {
        for (int zero_face = 0; zero_face < 2; ++zero_face) {
            std::uint8_t av_bad[kTileFaces];
            std::memset(av_bad, 4, sizeof(av_bad));
            double bad_odds[kTileFaces];
            for (int t = 0; t < kTileFaces; ++t) {
                bad_odds[t] = 1.0;
            }
            if (zero_face == 1) {
                av_bad[5] = 0U;
            }
            bad_odds[5] = bad_vals[bi];
            if (ws.prepare(dfa, 13, av_bad, bad_odds) || ws.has_valid_hand()) {
                std::fprintf(
                    stderr,
                    "FAIL[4A]: invalid odds[%d] (zero_face=%d) must be rejected\n",
                    bi,
                    zero_face
                );
                return false;
            }
            std::uint8_t dummy_h[kTileFaces] = {};
            double dummy_e[kTileFaces] = {};
            if (ws.sample(dfa, rng, dummy_h, nullptr) || ws.compute_face_marginals(dummy_e)) {
                std::fprintf(stderr, "FAIL[4A]: sample/marginals must fail after bad odds\n");
                return false;
            }
        }
    }

    // 3. avail=5 / 255 clamping matches avail=4 identically (both unweighted and copy-mult).
    std::uint8_t av_over[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        av_over[t] = (t % 2 == 0) ? 5U : 255U;
    }
    UnifiedTenpaiDfaWorkspace ws_ref;
    if (!ws_ref.prepare(dfa, 13, full_avail, nullptr, false) ||
        !ws.prepare(dfa, 13, av_over, nullptr, false) ||
        std::llround(ws.z_total_unscaled()) != 92371838LL ||
        std::fabs(ws.log_z_total() - ws_ref.log_z_total()) > 1.0e-12) {
        std::fprintf(stderr, "FAIL[4A]: avail=5/255 unweighted clamping mismatch\n");
        return false;
    }
    if (!ws_ref.prepare(dfa, 13, full_avail, nullptr, true) ||
        !ws.prepare(dfa, 13, av_over, nullptr, true) ||
        std::fabs(ws.log_z_total() - ws_ref.log_z_total()) > 1.0e-12) {
        std::fprintf(stderr, "FAIL[4A]: avail=5/255 multiplicity clamping mismatch\n");
        return false;
    }
    for (int s = 0; s < 100; ++s) {
        std::uint8_t h34[kTileFaces] = {};
        double lq_fb = 0.0;
        if (!ws.sample(dfa, rng, h34, &lq_fb)) {
            std::fprintf(stderr, "FAIL[4A]: avail=5/255 sample failed\n");
            return false;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            if (h34[t] > 4U) {
                std::fprintf(stderr, "FAIL[4A]: avail=5/255 sample exceeded 4 copies\n");
                return false;
            }
        }
        if (std::fabs(lq_fb - ws.eval_log_q(dfa, h34)) > 1.0e-12) {
            std::fprintf(stderr, "FAIL[4A]: avail=5/255 log_q mismatch\n");
            return false;
        }
    }

    // 4. Invalid rc_o in {-1, 0, 2, 3, 12, 14} rejected.
    static constexpr int kBadRcos[6] = {-1, 0, 2, 3, 12, 14};
    const std::uint8_t sample_hand[kTileFaces] = {
        3, 1, 1, 1, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    for (int bad_rc : kBadRcos) {
        if (ws.prepare(dfa, bad_rc, full_avail, nullptr) || ws.has_valid_hand() ||
            dfa.accepts(sample_hand, bad_rc)) {
            std::fprintf(stderr, "FAIL[4A]: invalid rc_o=%d was not rejected\n", bad_rc);
            return false;
        }
    }

    // 5. Workspace reuse 13 -> 1, failed-after-valid prepare(), and recovery to rc_o=7.
    UnifiedTenpaiDfaWorkspace ws_reuse;
    if (!ws_reuse.prepare(dfa, 13, full_avail, nullptr) ||
        std::llround(ws_reuse.z_total_unscaled()) != 92371838LL ||
        std::llround(ws_reuse.z_kokushi_unscaled()) != 157LL) {
        std::fprintf(stderr, "FAIL[4A]: reuse initial rc_o=13 failed\n");
        return false;
    }
    if (!ws_reuse.prepare(dfa, 1, full_avail, nullptr) ||
        std::llround(ws_reuse.z_total_unscaled()) != 34LL || ws_reuse.z_kokushi_unscaled() != 0.0) {
        std::fprintf(stderr, "FAIL[4A]: reuse 13 -> 1 failed or leaked kokushi Z\n");
        return false;
    }
    double e_rc1[kTileFaces] = {};
    if (!ws_reuse.compute_face_marginals(e_rc1)) {
        std::fprintf(stderr, "FAIL[4A]: reuse rc_o=1 marginals failed\n");
        return false;
    }
    for (int t = 0; t < kTileFaces; ++t) {
        if (std::fabs(e_rc1[t] - (1.0 / 34.0)) > 1.0e-13) {
            std::fprintf(stderr, "FAIL[4A]: reuse rc_o=1 marginal[%d]=%.15f\n", t, e_rc1[t]);
            return false;
        }
    }
    double nan_odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        nan_odds[t] = 1.0;
    }
    nan_odds[0] = std::numeric_limits<double>::quiet_NaN();
    if (ws_reuse.prepare(dfa, 13, full_avail, nan_odds) || ws_reuse.has_valid_hand() ||
        ws_reuse.z_total_unscaled() != 0.0 || !std::isinf(ws_reuse.log_z_total())) {
        std::fprintf(stderr, "FAIL[4A]: failed-after-valid prepare left dirty state\n");
        return false;
    }
    std::uint8_t h_tmp[kTileFaces] = {};
    if (ws_reuse.sample(dfa, rng, h_tmp, nullptr) ||
        !std::isinf(ws_reuse.eval_log_q(dfa, sample_hand)) ||
        ws_reuse.compute_face_marginals(e_rc1)) {
        std::fprintf(stderr, "FAIL[4A]: failed-after-valid allowed sample/eval/marginals\n");
        return false;
    }
    if (!ws_reuse.prepare(dfa, 7, full_avail, nullptr) ||
        !ws_reuse.sample(dfa, rng, h_tmp, nullptr)) {
        std::fprintf(stderr, "FAIL[4A]: reuse recovery to rc_o=7 failed\n");
        return false;
    }

    // 6. eval_log_q returning -inf on c > avail, c > 4, odds == 0, wrong sum, non-tenpai.
    std::uint8_t av_guard[kTileFaces];
    double odds_guard[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        av_guard[t] = 4U;
        odds_guard[t] = 1.0;
    }
    av_guard[0] = 2U;
    odds_guard[1] = 0.0;
    if (!ws.prepare(dfa, 13, av_guard, odds_guard)) {
        std::fprintf(stderr, "FAIL[4A]: guard prepare failed\n");
        return false;
    }
    const std::uint8_t h_gt_avail[kTileFaces] = {
        3, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_gt_4[kTileFaces] = {
        0, 0, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_zero_odds[kTileFaces] = {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_bad_sum[kTileFaces] = {
        2, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_non_tenpai[kTileFaces] = {
        1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
        1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    auto is_neg_inf = [](double v) noexcept {
        return std::isinf(v) && v < 0.0;
    };
    if (!is_neg_inf(ws.eval_log_q(dfa, h_gt_avail)) || !is_neg_inf(ws.eval_log_q(dfa, h_gt_4)) ||
        !is_neg_inf(ws.eval_log_q(dfa, h_zero_odds)) ||
        !is_neg_inf(ws.eval_log_q(dfa, h_bad_sum)) ||
        !is_neg_inf(ws.eval_log_q(dfa, h_non_tenpai))) {
        std::fprintf(stderr, "FAIL[4A]: eval_log_q must return -inf on illegal/zero-odds hands\n");
        return false;
    }

    std::printf(
        "PASS[4A]: all 6 Wave-29A stress cases passed (1e-12 diff=%.2e, 1e-35 diff=%.2e, "
        "dead_koku diff=%.2e, dead_ext diff=%.2e, dead_std diff=%.2e)\n",
        diff_1e12,
        diff_1e35,
        diff_dead_koku,
        diff_dead_koku_ext,
        diff_dead_std
    );
    return true;
}

}  // namespace hydra3_tpu_tests::unified_tenpai_dfa_host
