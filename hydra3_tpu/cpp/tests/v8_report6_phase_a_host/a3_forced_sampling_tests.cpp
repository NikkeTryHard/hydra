#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool run_a3_forced_sampling_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    bool allow_chii,
    bool allow_koku,
    u64& rng
) {
    struct ForcedHand {
        std::array<u8, kTileFaces> h{};
        double log_w = 0.0;
        double w = 0.0;
        double exact_p = 0.0;
    };

    std::vector<ForcedHand> forced_hands;
    std::unordered_map<Hand34Key, std::size_t, Hand34KeyHash> forced_idx;
    std::array<u8, kTileFaces> non_forced_example{};
    bool has_non_forced = false;

    double z_base_e = 0.0;
    double z_forced_e = 0.0;
    std::array<double, kTileFaces> e_base{};
    std::array<double, kTileFaces> e_forced{};

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku)) {
            return;
        }
        const double lp = dot_theta(theta, h.data());
        if (!std::isfinite(lp)) {
            return;
        }
        const double lw = lp + hand_log_mult(supply.data(), h.data(), true);
        const double w = std::exp(lw);
        z_base_e += w;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            e_base[fi] += w * static_cast<double>(h[fi]);
        }
        const bool waits_req =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, allow_chii, allow_koku);
        if (waits_req) {
            forced_idx.emplace(Hand34Key{h}, forced_hands.size());
            forced_hands.push_back(ForcedHand{h, lw, w, 0.0});
            z_forced_e += w;
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                e_forced[fi] += w * static_cast<double>(h[fi]);
            }
        } else if (!has_non_forced) {
            non_forced_example = h;
            has_non_forced = true;
        }
    });

    if (forced_hands.empty() || z_forced_e <= 0.0 || z_base_e <= 0.0) {
        std::fprintf(stderr, "FAIL[3/%s]: enumerated 0 forced hands\n", name);
        return false;
    }
    const double log_z_base_e = std::log(z_base_e);
    const double log_z_forced_e = std::log(z_forced_e);
    for (ForcedHand& fh : forced_hands) {
        fh.exact_p = fh.w / z_forced_e;
    }

    MarkedWaitPartitionWorkspace ws;
    if (!ws.prepare_forced_wait(
            marked_aut,
            rc_o,
            supply.data(),
            theta,
            genbutsu_mask,
            req_wait_mask,
            allow_chii,
            allow_koku,
            true
        ) ||
        !ws.has_forced_hand()) {
        std::fprintf(stderr, "FAIL[3/%s]: prepare_forced_wait failed\n", name);
        return false;
    }

    const double err_zb = std::fabs(ws.log_z_base() - log_z_base_e);
    const double err_zf = std::fabs(ws.log_z_forced() - log_z_forced_e);
    const double err_pf = std::fabs(ws.prob_forced() - (z_forced_e / z_base_e));
    if (err_zb > 1.0e-12 || err_zf > 1.0e-12 || err_pf > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: partition mismatch zb=%.3e zf=%.3e pf=%.3e\n",
            name,
            err_zb,
            err_zf,
            err_pf
        );
        return false;
    }

    double max_eval_err = 0.0;
    for (const ForcedHand& fh : forced_hands) {
        const double lq = ws.eval_log_q_forced(marked_aut, fh.h.data());
        const double err = std::fabs(lq - (fh.log_w - log_z_forced_e));
        if (!std::isfinite(lq) || err > max_eval_err) {
            max_eval_err = err;
        }
    }
    if (max_eval_err > 1.0e-12) {
        std::fprintf(stderr, "FAIL[3/%s]: eval_log_q_forced max_err=%.3e\n", name, max_eval_err);
        return false;
    }
    if (has_non_forced &&
        std::isfinite(ws.eval_log_q_forced(marked_aut, non_forced_example.data()))) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: eval_log_q_forced returned finite for non-forced hand\n",
            name
        );
        return false;
    }

    // 50,000 zero-rejection samples.
    constexpr int kSamples = 50000;
    std::vector<u64> counts(forced_hands.size(), 0ULL);
    double max_sample_lq_err = 0.0;
    for (int s = 0; s < kSamples; ++s) {
        std::array<u8, kTileFaces> h{};
        double log_q_fb = 0.0;
        if (!ws.sample_forced(marked_aut, rng, h.data(), &log_q_fb)) {
            std::fprintf(stderr, "FAIL[3/%s]: sample_forced rejected at s=%d\n", name, s);
            return false;
        }
        if (!hand_within_supply(supply.data(), h.data(), rc_o) ||
            !witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku) ||
            witness
                .accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, allow_chii, allow_koku)) {
            std::fprintf(
                stderr,
                "FAIL[3/%s]: sample_forced emitted invalid hand at s=%d\n",
                name,
                s
            );
            return false;
        }
        const auto it = forced_idx.find(Hand34Key{h});
        if (it == forced_idx.end()) {
            std::fprintf(stderr, "FAIL[3/%s]: sample_forced emitted unenumerated hand\n", name);
            return false;
        }
        const double lq_eval = ws.eval_log_q_forced(marked_aut, h.data());
        const double lq_enum = forced_hands[it->second].log_w - log_z_forced_e;
        const double err = std::max(std::fabs(log_q_fb - lq_eval), std::fabs(lq_eval - lq_enum));
        if (!std::isfinite(log_q_fb) || err > max_sample_lq_err) {
            max_sample_lq_err = err;
        }
        ++counts[it->second];
    }
    if (max_sample_lq_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: sample_forced log_q_fb max_err=%.3e\n",
            name,
            max_sample_lq_err
        );
        return false;
    }

    double tv = 0.0;
    double expected_tv = 0.0;
    constexpr double kInvSqrtTwoPi = 0.3989422804014327;
    for (std::size_t i = 0U; i < forced_hands.size(); ++i) {
        const double p = forced_hands[i].exact_p;
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(kSamples);
        tv += 0.5 * std::fabs(emp - p);
        expected_tv +=
            kInvSqrtTwoPi * std::sqrt(std::max(0.0, p * (1.0 - p)) / static_cast<double>(kSamples));
    }
    const double tv_limit = std::max(0.015, expected_tv + 0.012);
    if (tv > tv_limit) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: M=%zu empirical TV=%.5f (E[TV]=%.5f lim=%.5f)\n",
            name,
            forced_hands.size(),
            tv,
            expected_tv,
            tv_limit
        );
        return false;
    }

    // Exact danger gradient: grad_theta log p_f = E[H | A] - E[H], checked vs enum & central FD.
    double grad_pf[kTileFaces] = {};
    if (!ws.compute_forced_danger_grad(marked_aut, grad_pf)) {
        std::fprintf(stderr, "FAIL[3/%s]: compute_forced_danger_grad failed\n", name);
        return false;
    }
    double max_grad_enum_err = 0.0;
    double max_grad_fd_err = 0.0;
    double grad_sum = 0.0;
    constexpr double kEps = 1.0e-6;
    MarkedWaitPartitionWorkspace ws_fd;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        grad_sum += grad_pf[f];
        const double enum_g = (e_forced[fi] / z_forced_e) - (e_base[fi] / z_base_e);
        const double ge = std::fabs(grad_pf[f] - enum_g);
        if (ge > max_grad_enum_err) {
            max_grad_enum_err = ge;
        }
        if (supply[fi] == 0U) {
            continue;
        }
        std::array<double, kTileFaces> th_p = theta;
        std::array<double, kTileFaces> th_m = theta;
        th_p[fi] += kEps;
        th_m[fi] -= kEps;
        if (!ws_fd.prepare_forced_wait(
                marked_aut,
                rc_o,
                supply.data(),
                th_p,
                genbutsu_mask,
                req_wait_mask,
                allow_chii,
                allow_koku,
                true
            )) {
            std::fprintf(stderr, "FAIL[3/%s]: FD +eps prepare failed on face %d\n", name, f);
            return false;
        }
        const double lpf_p = ws_fd.log_z_forced() - ws_fd.log_z_base();
        if (!ws_fd.prepare_forced_wait(
                marked_aut,
                rc_o,
                supply.data(),
                th_m,
                genbutsu_mask,
                req_wait_mask,
                allow_chii,
                allow_koku,
                true
            )) {
            std::fprintf(stderr, "FAIL[3/%s]: FD -eps prepare failed on face %d\n", name, f);
            return false;
        }
        const double lpf_m = ws_fd.log_z_forced() - ws_fd.log_z_base();
        const double fd = (lpf_p - lpf_m) / (2.0 * kEps);
        const double fe = std::fabs(grad_pf[f] - fd);
        if (!std::isfinite(fd) || fe > max_grad_fd_err) {
            max_grad_fd_err = fe;
        }
    }
    if (max_grad_enum_err > 1.0e-12 || max_grad_fd_err > 1.0e-7 || std::fabs(grad_sum) > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: danger grad mismatch enum_err=%.3e fd_err=%.3e sum=%.3e\n",
            name,
            max_grad_enum_err,
            max_grad_fd_err,
            grad_sum
        );
        return false;
    }

    std::printf(
        "  [3/%s] forced=%zu pf=%.4f lq_err=%.2e TV=%.4f grad_enum=%.2e grad_fd=%.2e OK\n",
        name,
        forced_hands.size(),
        ws.prob_forced(),
        max_sample_lq_err,
        tv,
        max_grad_enum_err,
        max_grad_fd_err
    );
    return true;
}

bool test_3_a3_forced_wait_sampling_and_grad(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[0] = 3U;
    supply[1] = 3U;
    supply[2] = 3U;
    supply[9] = 3U;
    supply[10] = 3U;
    supply[11] = 3U;
    supply[27] = 3U;
    supply[28] = 2U;

    std::array<double, kTileFaces> th{};
    th[0] = 0.30;
    th[1] = -0.22;
    th[2] = 0.15;
    th[9] = -0.18;
    th[10] = 0.42;
    th[11] = 0.08;
    th[27] = -0.31;
    th[28] = 0.27;

    // 3a: Single-face forced wait A = {1m}.
    if (!run_a3_forced_sampling_case(
            "single_face",
            marked_aut,
            witness,
            supply,
            7,
            th,
            (1ULL << 28U),
            (1ULL << 0U),
            true,
            true,
            rng
        )) {
        return false;
    }

    // 3b: Asymmetric cell G' = G | {1p}, A = {1m} (exact f+ g- conditional law).
    if (!run_a3_forced_sampling_case(
            "asym_cell_fp_gn",
            marked_aut,
            witness,
            supply,
            7,
            th,
            (1ULL << 28U) | (1ULL << 9U),
            (1ULL << 0U),
            true,
            true,
            rng
        )) {
        return false;
    }

    // 3c: Multi-suit shortlist union A = {1m, 1p, E}.
    if (!run_a3_forced_sampling_case(
            "multi_suit_shortlist",
            marked_aut,
            witness,
            supply,
            7,
            th,
            (1ULL << 28U),
            (1ULL << 0U) | (1ULL << 9U) | (1ULL << 27U),
            true,
            true,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 3] A3 zero-rejection forced-wait sampling & exact danger gradient OK\n");
    return true;
}

bool test_4_a3_near_cancellation_stress(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[0] = 2U;
    supply[1] = 2U;
    supply[2] = 2U;
    supply[3] = 2U;
    supply[9] = 3U;
    supply[10] = 3U;
    supply[11] = 3U;
    supply[27] = 3U;

    const u64 g_mask = (1ULL << 27U);
    const u64 a_mask = (1ULL << 0U);
    constexpr int kRcO = 7;

    // 4a: Sharp theta with tiny prob_forced (~1e-9 .. 1e-13).
    std::array<double, kTileFaces> th_sharp{};
    th_sharp[0] = -21.0;
    th_sharp[1] = -21.0;
    th_sharp[2] = -21.0;
    th_sharp[3] = -21.0;
    th_sharp[9] = 2.5;
    th_sharp[10] = 2.5;
    th_sharp[11] = 2.5;
    th_sharp[27] = 2.5;

    MarkedWaitPartitionWorkspace ws;
    const bool ok_sharp = ws.prepare_forced_wait(
        marked_aut,
        kRcO,
        supply.data(),
        th_sharp,
        g_mask,
        a_mask,
        true,
        true,
        true
    );
    if (!ok_sharp) {
        std::fprintf(
            stderr,
            "FAIL[4/sharp]: prepare_forced_wait returned false on base-feasible case\n"
        );
        return false;
    }
    const double pf_sharp = ws.prob_forced();
    if (std::isnan(pf_sharp) || std::isinf(pf_sharp) || pf_sharp < 0.0 || pf_sharp > 1.0 ||
        std::isnan(ws.log_z_base()) || std::isnan(ws.log_z_forced())) {
        std::fprintf(
            stderr,
            "FAIL[4/sharp]: NaN/Inf in sharp cancellation regime pf=%.3e\n",
            pf_sharp
        );
        return false;
    }
    if (pf_sharp <= 1.0e-14 || pf_sharp >= 1.0e-7) {
        std::fprintf(
            stderr,
            "FAIL[4/sharp]: expected tiny prob_forced in (1e-14, 1e-7), got %.3e\n",
            pf_sharp
        );
        return false;
    }
    if (ws.has_forced_hand()) {
        for (int s = 0; s < 2000; ++s) {
            std::array<u8, kTileFaces> h{};
            double lq = 0.0;
            if (!ws.sample_forced(marked_aut, rng, h.data(), &lq)) {
                std::fprintf(
                    stderr,
                    "FAIL[4/sharp]: sample_forced failed when has_forced_hand=true\n"
                );
                return false;
            }
            if (!std::isfinite(lq) || !hand_within_supply(supply.data(), h.data(), kRcO) ||
                !witness.accepts(h.data(), kRcO, g_mask, true, true) ||
                witness.accepts(h.data(), kRcO, g_mask | a_mask, true, true)) {
                std::fprintf(stderr, "FAIL[4/sharp]: emitted invalid hand in near-cancellation\n");
                return false;
            }
        }
    }

    // 4b: Extreme subtraction underflow (prob_forced ~ 1e-20 < DBL_EPSILON).
    std::array<double, kTileFaces> th_ext = th_sharp;
    th_ext[0] = -42.0;
    th_ext[1] = -42.0;
    th_ext[2] = -42.0;
    th_ext[3] = -42.0;
    ws.prepare_forced_wait(
        marked_aut,
        kRcO,
        supply.data(),
        th_ext,
        g_mask,
        a_mask,
        true,
        true,
        true
    );
    const bool extreme_has = ws.has_forced_hand();
    if (std::isnan(ws.prob_forced()) || std::isinf(ws.prob_forced()) || ws.prob_forced() < 0.0 ||
        ws.prob_forced() > 1.0 || std::isnan(ws.log_z_base()) || std::isnan(ws.log_z_forced())) {
        std::fprintf(stderr, "FAIL[4/extreme]: NaN/Inf on extreme cancellation\n");
        return false;
    }
    if (extreme_has) {
        for (int s = 0; s < 256; ++s) {
            std::array<u8, kTileFaces> h{};
            double lq = 0.0;
            if (ws.sample_forced(marked_aut, rng, h.data(), &lq)) {
                if (!std::isfinite(lq) || !hand_within_supply(supply.data(), h.data(), kRcO) ||
                    !witness.accepts(h.data(), kRcO, g_mask, true, true) ||
                    witness.accepts(h.data(), kRcO, g_mask | a_mask, true, true)) {
                    std::fprintf(stderr, "FAIL[4/extreme]: emitted invalid hand\n");
                    return false;
                }
            }
        }
    } else {
        std::array<u8, kTileFaces> h{};
        if (ws.sample_forced(marked_aut, rng, h.data(), nullptr)) {
            std::fprintf(
                stderr,
                "FAIL[4/extreme]: sample_forced succeeded when has_forced_hand=false\n"
            );
            return false;
        }
    }

    // 4c: Impossible forced wait (A subset of G).
    ws.prepare_forced_wait(
        marked_aut,
        kRcO,
        supply.data(),
        th_sharp,
        g_mask,
        g_mask,
        true,
        true,
        true
    );
    if (ws.has_forced_hand() || ws.prob_forced() != 0.0 || std::isnan(ws.log_z_forced())) {
        std::fprintf(stderr, "FAIL[4/impossible]: A subset G did not report empty forced set\n");
        return false;
    }

    std::printf(
        "[TEST 4] A3 near-cancellation stress guard (sharp pf=%.3e, extreme_has=%d) OK\n",
        pf_sharp,
        extreme_has ? 1 : 0
    );
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
