#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool test_1_a2_additive_mixture(
    const UnifiedTenpaiDfa& fast_dfa,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    u64& rng
) {
    std::array<u8, kTileFaces> supply{};
    supply[0] = 3U;
    supply[1] = 3U;
    supply[2] = 3U;
    supply[3] = 2U;
    supply[9] = 3U;
    supply[10] = 2U;
    supply[11] = 2U;
    supply[27] = 3U;

    std::array<double, kTileFaces> th0{};
    th0[0] = 0.25;
    th0[1] = -0.15;
    th0[2] = 0.40;
    th0[3] = -0.30;
    th0[9] = 0.10;
    th0[10] = 0.35;
    th0[11] = -0.20;
    th0[27] = 0.22;

    std::array<double, kTileFaces> th1{};
    th1[0] = -0.18;
    th1[1] = 0.45;
    th1[2] = -0.12;
    th1[3] = 0.33;
    th1[9] = 0.28;
    th1[10] = -0.25;
    th1[11] = 0.19;
    th1[27] = -0.40;

    // 1a: Shared-theta with positive structural tenpai bonus (b > 0), fast tenpai branch (G = 0).
    SeatSpec s_pos{};
    s_pos.rc_o = 7;
    s_pos.tenpai_required = false;
    s_pos.use_tenpai_mixture = true;
    s_pos.mix_shared_theta = true;
    s_pos.mix_b0 = 0.0;
    s_pos.mix_b1 = 1.35;
    s_pos.theta = th0;
    s_pos.genbutsu_mask = 0ULL;
    if (!run_a2_mixture_case(
            "shared_b_pos_fast",
            fast_dfa,
            marked_aut,
            witness,
            s_pos,
            supply,
            rng
        )) {
        return false;
    }

    // 1b: Shared-theta with negative structural tenpai bonus (b < 0), marked genbutsu branch.
    SeatSpec s_neg = s_pos;
    s_neg.mix_b1 = -1.75;
    s_neg.genbutsu_mask = (1ULL << 0U);
    if (!run_a2_mixture_case(
            "shared_b_neg_marked",
            fast_dfa,
            marked_aut,
            witness,
            s_neg,
            supply,
            rng
        )) {
        return false;
    }

    // 1c: Two-branch distinct-theta mixture (G = 0).
    SeatSpec s_2b{};
    s_2b.rc_o = 7;
    s_2b.tenpai_required = false;
    s_2b.use_tenpai_mixture = true;
    s_2b.mix_shared_theta = false;
    s_2b.mix_b0 = -0.35;
    s_2b.mix_b1 = 0.85;
    s_2b.theta = th0;
    s_2b.theta_tenpai = th1;
    s_2b.genbutsu_mask = 0ULL;
    if (!run_a2_mixture_case("two_branch_fast", fast_dfa, marked_aut, witness, s_2b, supply, rng)) {
        return false;
    }

    // 1d: Two-branch distinct-theta mixture with marked genbutsu exclusion.
    SeatSpec s_2b_m = s_2b;
    s_2b_m.genbutsu_mask = (1ULL << 0U) | (1ULL << 27U);
    if (!run_a2_mixture_case(
            "two_branch_marked",
            fast_dfa,
            marked_aut,
            witness,
            s_2b_m,
            supply,
            rng
        )) {
        return false;
    }

    std::printf("[TEST 1] A2 additive bag+tenpai mixture (shared b>0/b<0 & 2-branch) OK\n");
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
