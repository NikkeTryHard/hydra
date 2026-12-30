#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool run_a4_forced_hv_sampling_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    u64 req_wait_mask,
    const std::array<u8, kTileFaces>& dora_mult34,
    u8 d_meld,
    u8 red_unseen_mask3,
    double delta_red,
    u64& rng
) {
    struct HvState {
        Hand37Key key{};
        double log_w = 0.0;
        double w = 0.0;
        double exact_p = 0.0;
    };

    std::vector<HvState> hv_states;
    std::unordered_map<Hand37Key, std::size_t, Hand37KeyHash> hv_idx;
    double z_hv_e = 0.0;
    Hand37Key invalid_low_dora{};
    bool has_low_dora = false;

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, true, true)) {
            return;
        }
        const bool waits_a =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, true, true);
        if (!waits_a) {
            return;
        }
        for (u8 rm = 0U; rm < 8U; ++rm) {
            if ((rm & ~red_unseen_mask3) != 0U) {
                continue;
            }
            const double w = single_seat_37_weight(
                supply.data(),
                theta,
                h.data(),
                red_unseen_mask3,
                rm,
                true,
                delta_red
            );
            if (w <= 0.0) {
                continue;
            }
            const int d = hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm);
            if (d >= 3) {
                const Hand37Key key{h, rm};
                hv_idx.emplace(key, hv_states.size());
                hv_states.push_back(HvState{key, std::log(w), w, 0.0});
                z_hv_e += w;
            } else if (!has_low_dora) {
                invalid_low_dora = Hand37Key{h, rm};
                has_low_dora = true;
            }
        }
    });

    if (hv_states.empty() || z_hv_e <= 0.0) {
        std::fprintf(stderr, "FAIL[6/%s]: enumerated 0 HV states\n", name);
        return false;
    }
    const double log_z_hv_e = std::log(z_hv_e);
    for (HvState& st : hv_states) {
        st.exact_p = st.w / z_hv_e;
    }

    MarkedDoraWorkspace dws;
    if (!dws.prepare_forced_wait_hv(
            marked_aut,
            rc_o,
            supply.data(),
            theta,
            genbutsu_mask,
            req_wait_mask,
            dora_mult34.data(),
            d_meld,
            red_unseen_mask3,
            true,
            true,
            true,
            delta_red
        ) ||
        !dws.has_forced_hv_hand()) {
        std::fprintf(stderr, "FAIL[6/%s]: prepare_forced_wait_hv failed\n", name);
        return false;
    }

    double max_eval_err = 0.0;
    for (const HvState& st : hv_states) {
        const double lq = dws.eval_log_q_forced_hv(marked_aut, st.key.h.data(), st.key.red_mask3);
        const double err = std::fabs(lq - (st.log_w - log_z_hv_e));
        if (!std::isfinite(lq) || err > max_eval_err) {
            max_eval_err = err;
        }
    }
    if (max_eval_err > 1.0e-12) {
        std::fprintf(stderr, "FAIL[6/%s]: eval_log_q_forced_hv max_err=%.3e\n", name, max_eval_err);
        return false;
    }
    if (has_low_dora &&
        std::isfinite(dws.eval_log_q_forced_hv(
            marked_aut,
            invalid_low_dora.h.data(),
            invalid_low_dora.red_mask3
        ))) {
        std::fprintf(stderr, "FAIL[6/%s]: eval_log_q_forced_hv finite for dora<3 hand\n", name);
        return false;
    }

    constexpr int kSamples = 50000;
    std::vector<u64> counts(hv_states.size(), 0ULL);
    double max_sample_lq_err = 0.0;
    for (int s = 0; s < kSamples; ++s) {
        std::array<u8, kTileFaces> h{};
        u8 rm = 0U;
        double log_q_fb = 0.0;
        if (!dws.sample_forced_hv(marked_aut, rng, h.data(), rm, &log_q_fb)) {
            std::fprintf(stderr, "FAIL[6/%s]: sample_forced_hv rejected at s=%d\n", name, s);
            return false;
        }
        if (!hand_within_supply(supply.data(), h.data(), rc_o) ||
            !red_mask_valid_for_hand(supply.data(), h.data(), red_unseen_mask3, rm) ||
            !witness.accepts(h.data(), rc_o, genbutsu_mask, true, true) ||
            witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, true, true) ||
            hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm) < 3) {
            std::fprintf(
                stderr,
                "FAIL[6/%s]: sample_forced_hv violated invariant at s=%d (rm=%u, dora=%d)\n",
                name,
                s,
                static_cast<unsigned>(rm),
                hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm)
            );
            return false;
        }
        const auto it = hv_idx.find(Hand37Key{h, rm});
        if (it == hv_idx.end()) {
            std::fprintf(stderr, "FAIL[6/%s]: sample_forced_hv emitted unenumerated state\n", name);
            return false;
        }
        const double lq_eval = dws.eval_log_q_forced_hv(marked_aut, h.data(), rm);
        const double lq_enum = hv_states[it->second].log_w - log_z_hv_e;
        const double err = std::max(std::fabs(log_q_fb - lq_eval), std::fabs(lq_eval - lq_enum));
        if (!std::isfinite(log_q_fb) || err > max_sample_lq_err) {
            max_sample_lq_err = err;
        }
        ++counts[it->second];
    }
    if (max_sample_lq_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[6/%s]: sample_forced_hv log_q_fb max_err=%.3e\n",
            name,
            max_sample_lq_err
        );
        return false;
    }

    double tv = 0.0;
    double expected_tv = 0.0;
    constexpr double kInvSqrtTwoPi = 0.3989422804014327;
    for (std::size_t i = 0U; i < hv_states.size(); ++i) {
        const double p = hv_states[i].exact_p;
        const double emp = static_cast<double>(counts[i]) / static_cast<double>(kSamples);
        tv += 0.5 * std::fabs(emp - p);
        expected_tv +=
            kInvSqrtTwoPi * std::sqrt(std::max(0.0, p * (1.0 - p)) / static_cast<double>(kSamples));
    }
    const double tv_limit = std::max(0.015, expected_tv + 0.012);
    if (tv > tv_limit) {
        std::fprintf(
            stderr,
            "FAIL[6/%s]: M=%zu empirical TV=%.5f (E[TV]=%.5f lim=%.5f)\n",
            name,
            hv_states.size(),
            tv,
            expected_tv,
            tv_limit
        );
        return false;
    }

    std::printf(
        "  [6/%s] hv_states=%zu lq_err=%.2e TV=%.4f OK\n",
        name,
        hv_states.size(),
        max_sample_lq_err,
        tv
    );
    return true;
}

bool test_6_a4_forced_hv_sampling(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[2] = 2U;
    supply[3] = 3U;
    supply[4] = 3U;
    supply[5] = 2U;
    supply[11] = 2U;
    supply[12] = 3U;
    supply[13] = 3U;
    supply[27] = 2U;

    std::array<double, kTileFaces> th{};
    th[2] = 0.12;
    th[3] = -0.25;
    th[4] = 0.35;
    th[5] = -0.10;
    th[11] = 0.20;
    th[12] = -0.18;
    th[13] = 0.28;
    th[27] = -0.15;

    std::array<u8, kTileFaces> dora{};
    dora[3] = 1U;
    dora[4] = 1U;
    dora[12] = 1U;
    dora[13] = 1U;

    const u64 g_mask = (1ULL << 27U);
    const u64 a_mask = (1ULL << 2U) | (1ULL << 11U);
    const u8 red_unseen = 3U;

    if (!run_a4_forced_hv_sampling_case(
            "dr0.0",
            marked_aut,
            witness,
            supply,
            7,
            th,
            g_mask,
            a_mask,
            dora,
            0U,
            red_unseen,
            0.0,
            rng
        )) {
        return false;
    }
    if (!run_a4_forced_hv_sampling_case(
            "dr0.4",
            marked_aut,
            witness,
            supply,
            7,
            th,
            g_mask,
            a_mask,
            dora,
            0U,
            red_unseen,
            0.4,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 6] A4 zero-rejection forced-wait high-dora sampling OK\n");
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
