#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool run_a4_dora_enum_case(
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
    bool allow_chii,
    bool allow_koku
) {
    double z_enum_d[4] = {0.0, 0.0, 0.0, 0.0};
    double z_enum_tot = 0.0;
    double z_enum_hv = 0.0;
    int states_cnt = 0;
    int hv_states_cnt = 0;

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku)) {
            return;
        }
        const bool waits_a =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | req_wait_mask, allow_chii, allow_koku);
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
            const int d = std::min(3, hand_dora_37(h.data(), dora_mult34.data(), d_meld, rm));
            z_enum_d[d] += w;
            z_enum_tot += w;
            ++states_cnt;
            if (waits_a && d == 3) {
                z_enum_hv += w;
                ++hv_states_cnt;
            }
        }
    });

    if (states_cnt == 0 || z_enum_tot <= 0.0 || hv_states_cnt == 0) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: empty enumeration states=%d hv=%d\n",
            name,
            states_cnt,
            hv_states_cnt
        );
        return false;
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
            allow_chii,
            allow_koku,
            true,
            delta_red
        ) ||
        !dws.has_forced_hv_hand()) {
        std::fprintf(stderr, "FAIL[5/%s]: prepare_forced_wait_hv failed\n", name);
        return false;
    }

    double z4[4] = {};
    dws.z_dora_buckets_base(z4);
    double max_bucket_err = 0.0;
    double sum_z4 = 0.0;
    for (int d = 0; d < 4; ++d) {
        sum_z4 += z4[d];
        const double err = std::fabs(z4[d] - z_enum_d[d]) / z_enum_tot;
        if (err > max_bucket_err) {
            max_bucket_err = err;
        }
    }
    const double z_base_got = std::exp(dws.log_z_base_total());
    const double sum_err = std::fabs(sum_z4 - z_base_got) / z_enum_tot;
    const double lzb_err = std::fabs(dws.log_z_base_total() - std::log(z_enum_tot));
    const double lzhv_err = std::fabs(dws.log_z_forced_hv() - std::log(z_enum_hv));
    const double phv_err = std::fabs(dws.prob_forced_hv() - (z_enum_hv / z_enum_tot));

    if (max_bucket_err > 1.0e-12 || sum_err > 1.0e-12 || lzb_err > 1.0e-12 || lzhv_err > 1.0e-12 ||
        phv_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: dora enum mismatch bkt=%.3e sum=%.3e lzb=%.3e lzhv=%.3e phv=%.3e\n",
            name,
            max_bucket_err,
            sum_err,
            lzb_err,
            lzhv_err,
            phv_err
        );
        return false;
    }

    if (delta_red == 0.0) {
        MarkedWaitPartitionWorkspace w34;
        if (!w34.prepare_forced_wait(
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
            std::fabs(dws.log_z_base_total() - w34.log_z_base()) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[5/%s]: delta_red=0 base partition mismatch vs 34-face marked DFA\n",
                name
            );
            return false;
        }
    }

    std::printf(
        "  [5/%s] states=%d hv=%d prob_hv=%.4f bkt_err=%.2e sum_err=%.2e phv_err=%.2e OK\n",
        name,
        states_cnt,
        hv_states_cnt,
        dws.prob_forced_hv(),
        max_bucket_err,
        sum_err,
        phv_err
    );
    return true;
}

bool test_5_a4_dora_dfa_vs_37_enum(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness
) {
    // 5a: Reduced rc_o = 7 supply with 2 unseen red-5s (0m + 0p) & multi-dora indicators.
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
    dora[3] = 2U;
    dora[4] = 1U;
    dora[12] = 1U;
    dora[13] = 1U;

    const u64 g_mask = (1ULL << 27U);
    const u64 a_mask = (1ULL << 2U) | (1ULL << 11U);
    const u8 red_unseen = 3U;  // 0m (bit 0) and 0p (bit 1)

    const u8 melds[3] = {0U, 1U, 2U};
    const double deltas[2] = {0.0, 0.4};
    for (u8 dm : melds) {
        for (double dr : deltas) {
            char label[64];
            std::snprintf(label, sizeof(label), "rc7_dm%u_dr%.1f", static_cast<unsigned>(dm), dr);
            if (!run_a4_dora_enum_case(
                    label,
                    marked_aut,
                    witness,
                    supply,
                    7,
                    th,
                    g_mask,
                    a_mask,
                    dora,
                    dm,
                    red_unseen,
                    dr,
                    true,
                    true
                )) {
                return false;
            }
        }
    }

    // 5b: Closed rc_o = 13 Kokushi + Chiitoi + red-5 dora check.
    std::array<u8, kTileFaces> sup_ck{};
    sup_ck[0] = 2U;
    sup_ck[4] = 2U;
    sup_ck[8] = 2U;
    sup_ck[9] = 2U;
    sup_ck[17] = 2U;
    sup_ck[18] = 2U;
    sup_ck[26] = 2U;
    for (int h = 27; h < 34; ++h) {
        sup_ck[static_cast<std::size_t>(h)] = 1U;
    }
    std::array<double, kTileFaces> th_ck{};
    for (int f = 0; f < kTileFaces; ++f) {
        th_ck[static_cast<std::size_t>(f)] = 0.14 * std::cos(static_cast<double>(f + 1));
    }
    std::array<u8, kTileFaces> dora_ck{};
    dora_ck[0] = 1U;
    dora_ck[4] = 1U;
    dora_ck[27] = 1U;
    if (!run_a4_dora_enum_case(
            "rc13_koku_chii_dr0.0",
            marked_aut,
            witness,
            sup_ck,
            13,
            th_ck,
            (1ULL << 33U),
            (1ULL << 27U) | (1ULL << 4U),
            dora_ck,
            1U,
            1U,
            0.0,
            true,
            true
        )) {
        return false;
    }
    if (!run_a4_dora_enum_case(
            "rc13_koku_chii_dr0.4",
            marked_aut,
            witness,
            sup_ck,
            13,
            th_ck,
            (1ULL << 33U),
            (1ULL << 27U) | (1ULL << 4U),
            dora_ck,
            1U,
            1U,
            0.4,
            true,
            true
        )) {
        return false;
    }

    std::printf("[TEST 5] A4 4-state saturating dora DFA + red-5 split vs 37-tile enum OK\n");
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
