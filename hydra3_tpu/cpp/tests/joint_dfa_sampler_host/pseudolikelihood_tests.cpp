#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool check_pl_fd_case(
    const char* name,
    JointTableSpec spec,
    const std::array<std::array<u8, kTileFaces>, kOpponents>& hands
) {
    JointDfaWorkspace ws;
    PseudolikelihoodResult base{};
    if (!hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(spec, hands, ws, base) ||
        !base.valid || !std::isfinite(base.nll_pl)) {
        std::fprintf(stderr, "FAIL[2/%s]: base eval_3seat_pseudolikelihood_grad failed\n", name);
        return false;
    }

    double max_sum_err = 0.0;
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        double sg = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            sg += base.grad_theta[si][static_cast<std::size_t>(f)];
        }
        if (std::fabs(sg) > max_sum_err) {
            max_sum_err = std::fabs(sg);
        }
    }

    constexpr double kEps = 1.0e-5;
    double max_fd_err = 0.0;
    PseudolikelihoodResult res_p{};
    PseudolikelihoodResult res_m{};
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (!std::isfinite(spec.seats[si].theta[fi])) {
                continue;
            }
            const double orig = spec.seats[si].theta[fi];
            spec.seats[si].theta[fi] = orig + kEps;
            const bool ok_p =
                hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(spec, hands, ws, res_p);
            spec.seats[si].theta[fi] = orig - kEps;
            const bool ok_m =
                hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(spec, hands, ws, res_m);
            spec.seats[si].theta[fi] = orig;
            if (!ok_p || !ok_m) {
                std::fprintf(stderr, "FAIL[2/%s]: FD eval failed at (%d,%d)\n", name, i, f);
                return false;
            }
            const double fd = (res_p.nll_pl - res_m.nll_pl) / (2.0 * kEps);
            const double err = std::fabs(base.grad_theta[si][fi] - fd);
            if (err > max_fd_err) {
                max_fd_err = err;
            }
        }
    }

    if (max_sum_err > 1.0e-12 || max_fd_err > 1.0e-9) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: sum_err=%.3e max_fd_err=%.3e (limit 1e-9)\n",
            name,
            max_sum_err,
            max_fd_err
        );
        return false;
    }

    // 10 steps of gradient descent must strictly lower L_PL at every step.
    double prev_nll = base.nll_pl;
    const double init_nll = prev_nll;
    constexpr double kLr = 0.20;
    PseudolikelihoodResult cur = base;
    for (int step = 0; step < 10; ++step) {
        for (int i = 0; i < kOpponents; ++i) {
            const auto si = static_cast<std::size_t>(i);
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                if (std::isfinite(spec.seats[si].theta[fi])) {
                    spec.seats[si].theta[fi] -= kLr * cur.grad_theta[si][fi];
                }
            }
        }
        if (!hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(spec, hands, ws, cur) ||
            !(cur.nll_pl < prev_nll)) {
            std::fprintf(
                stderr,
                "FAIL[2/%s]: GD step %d failed to strictly decrease L_PL (%.9f -> %.9f)\n",
                name,
                step,
                prev_nll,
                cur.nll_pl
            );
            return false;
        }
        prev_nll = cur.nll_pl;
    }

    std::printf(
        "PASS[2/%s]: max_fd_err=%.2e sum_err=%.2e | 10-step GD L_PL: %.6f -> %.6f\n",
        name,
        max_fd_err,
        max_sum_err,
        init_nll,
        prev_nll
    );
    return true;
}

bool test_2_pseudolikelihood_grad_parity() {
    u64 rng = 0x7711223344556677ULL;
    JointTableSpec spec;
    for (int f = 0; f < kTileFaces; ++f) {
        spec.supply[static_cast<std::size_t>(f)] = 3U;
    }
    spec.supply[0] = 4U;
    spec.supply[9] = 4U;
    spec.supply[18] = 4U;
    spec.supply[27] = 4U;

    // Ground-truth conserved hands:
    // Seat 0 (rc=13): 123m 456p 789s 111z 5m (tanki 5m; also valid non-furiten if G0={3m,6m})
    // Seat 1 (rc=10): 234m 567p 88s 22z (shanpon 8s/2z)
    // Seat 2 (rc=7):  345s 67p 33z (ryanmen 5p/8p)
    std::array<std::array<u8, kTileFaces>, kOpponents> hands{};
    hands[0][0] = 1U;
    hands[0][1] = 1U;
    hands[0][2] = 1U;
    hands[0][4] = 1U;
    hands[0][12] = 1U;
    hands[0][13] = 1U;
    hands[0][14] = 1U;
    hands[0][24] = 1U;
    hands[0][25] = 1U;
    hands[0][26] = 1U;
    hands[0][27] = 3U;

    hands[1][1] = 1U;
    hands[1][2] = 1U;
    hands[1][3] = 1U;
    hands[1][13] = 1U;
    hands[1][14] = 1U;
    hands[1][15] = 1U;
    hands[1][25] = 2U;
    hands[1][28] = 2U;

    hands[2][14] = 1U;
    hands[2][15] = 1U;
    hands[2][20] = 1U;
    hands[2][21] = 1U;
    hands[2][22] = 1U;
    hands[2][29] = 2U;

    spec.seats[0].rc_o = 13;
    spec.seats[1].rc_o = 10;
    spec.seats[2].rc_o = 7;
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        for (int f = 0; f < kTileFaces; ++f) {
            spec.seats[si].theta[static_cast<std::size_t>(f)] = (uniform_unit(rng) - 0.5) * 1.8;
        }
    }
    if (!check_pl_fd_case("2A_all_tenpai_13_10_7", spec, hands)) {
        return false;
    }

    // Test 2B: Mixed (Seat 0 genbutsu-tenpai G0={3m,6m}, Seat 1 unconstrained bag, Seat 2 tenpai).
    JointTableSpec spec_mix = spec;
    spec_mix.seats[0].genbutsu_mask = (1ULL << 2U) | (1ULL << 5U);
    spec_mix.seats[1].tenpai_required = false;
    if (!check_pl_fd_case("2B_mixed_genbutsu_bag", spec_mix, hands)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
