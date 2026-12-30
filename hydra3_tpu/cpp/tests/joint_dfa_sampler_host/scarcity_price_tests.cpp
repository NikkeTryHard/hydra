#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool test_5_scarcity_price_and_envelope_parity(const mahcu::Tables& tb) {
    u64 rng = 0x5152535455565758ULL;

    // 5.1: Exact scarcity-price identity Z(r - e_f) / Z(r) == 1 - mu_f(r) / r_f (< 1e-13).
    std::array<u8, kTileFaces> mid_sup{};
    std::array<double, kTileFaces> rand_th{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        mid_sup[fi] = static_cast<u8>((f % 11 == 0) ? 0U : (1U + (splitmix64_next(rng) % 4U)));
        rand_th[fi] = (uniform_unit(rng) - 0.5) * 2.2;
    }
    SeatSpec s_tenpai13;
    s_tenpai13.rc_o = 13;
    s_tenpai13.theta = rand_th;
    if (!verify_scarcity_price_identity_seat("5I_tenpai13", s_tenpai13, mid_sup)) {
        return false;
    }

    SeatSpec s_open7 = s_tenpai13;
    s_open7.rc_o = 7;
    if (!verify_scarcity_price_identity_seat("5I_open7", s_open7, mid_sup)) {
        return false;
    }

    SeatSpec s_gen13 = s_tenpai13;
    s_gen13.genbutsu_mask = (1ULL << 2U) | (1ULL << 5U) | (1ULL << 13U) | (1ULL << 28U);
    if (!verify_scarcity_price_identity_seat("5I_genbutsu13", s_gen13, mid_sup)) {
        return false;
    }

    SeatSpec s_bag13 = s_tenpai13;
    s_bag13.tenpai_required = false;
    if (!verify_scarcity_price_identity_seat("5I_bag13", s_bag13, mid_sup)) {
        return false;
    }

    // 5.2: Certified Kokushi & extreme-theta log-space envelope checks.
    if (!verify_kokushi_and_extreme_envelope(rng)) {
        return false;
    }

    // 5.3: Exact scarcity-tilted ratio, envelope dominance, and empirical TV on 4 joint tables
    //      (plus a non-default seat order {2, 0, 1} check).
    JointTableSpec spec_a;
    spec_a.supply[0] = 3U;
    spec_a.supply[1] = 3U;
    spec_a.supply[2] = 3U;
    spec_a.seats[0].rc_o = 4;
    spec_a.seats[1].rc_o = 1;
    spec_a.seats[2].rc_o = 1;
    spec_a.seats[0].theta[0] = 0.65;
    spec_a.seats[0].theta[1] = -0.35;
    spec_a.seats[0].theta[2] = 0.15;
    spec_a.seats[1].theta[0] = -0.50;
    spec_a.seats[1].theta[1] = 0.70;
    spec_a.seats[1].theta[2] = 0.10;
    spec_a.seats[2].theta[0] = 0.25;
    spec_a.seats[2].theta[1] = -0.60;
    spec_a.seats[2].theta[2] = 0.80;
    if (!run_scarcity_bruteforce_case("5A_all_tenpai_411", tb, spec_a, {0U, 1U, 2U}, true, rng)) {
        return false;
    }

    JointTableSpec spec_b = spec_a;
    spec_b.seats[1].rc_o = 2;
    spec_b.seats[1].tenpai_required = false;
    spec_b.seats[2].rc_o = 1;
    spec_b.seats[2].tenpai_required = false;
    if (!run_scarcity_bruteforce_case("5B_mixed_bag_ord201", tb, spec_b, {2U, 0U, 1U}, true, rng)) {
        return false;
    }

    JointTableSpec spec_c;
    spec_c.supply[1] = 2U;
    spec_c.supply[2] = 2U;
    spec_c.supply[3] = 2U;
    spec_c.supply[27] = 2U;
    spec_c.seats[0].rc_o = 4;
    spec_c.seats[0].genbutsu_mask = (1ULL << 2U);
    spec_c.seats[1].rc_o = 1;
    spec_c.seats[2].rc_o = 1;
    spec_c.seats[0].theta[1] = 0.45;
    spec_c.seats[0].theta[2] = -0.30;
    spec_c.seats[0].theta[3] = 0.55;
    spec_c.seats[0].theta[27] = -0.40;
    spec_c.seats[1].theta[1] = -0.25;
    spec_c.seats[1].theta[2] = 0.65;
    spec_c.seats[1].theta[3] = 0.15;
    spec_c.seats[1].theta[27] = 0.40;
    spec_c.seats[2].theta[1] = 0.30;
    spec_c.seats[2].theta[2] = -0.45;
    spec_c.seats[2].theta[3] = -0.20;
    spec_c.seats[2].theta[27] = 0.70;
    if (!run_scarcity_bruteforce_case("5C_genbutsu_G3m_411", tb, spec_c, {0U, 1U, 2U}, true, rng)) {
        return false;
    }

    JointTableSpec spec_d;
    spec_d.supply[0] = 3U;
    spec_d.supply[27] = 3U;
    spec_d.supply[28] = 1U;
    spec_d.supply[29] = 1U;
    spec_d.supply[30] = 1U;
    spec_d.supply[31] = 1U;
    spec_d.seats[0].rc_o = 4;
    spec_d.seats[1].rc_o = 4;
    spec_d.seats[2].rc_o = 1;
    spec_d.seats[0].theta[0] = 0.40;
    spec_d.seats[0].theta[27] = -0.20;
    spec_d.seats[0].theta[28] = 0.35;
    spec_d.seats[0].theta[29] = -0.45;
    spec_d.seats[1].theta[0] = -0.30;
    spec_d.seats[1].theta[27] = 0.50;
    spec_d.seats[1].theta[30] = 0.40;
    spec_d.seats[1].theta[31] = -0.25;
    spec_d.seats[2].theta[28] = 0.60;
    spec_d.seats[2].theta[29] = -0.20;
    spec_d.seats[2].theta[30] = 0.15;
    spec_d.seats[2].theta[31] = -0.50;
    if (!run_scarcity_bruteforce_case("5D_dead_ends_441", tb, spec_d, {0U, 1U, 2U}, false, rng)) {
        return false;
    }
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
