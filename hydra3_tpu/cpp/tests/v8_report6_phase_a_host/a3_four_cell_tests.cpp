#include "tests/v8_report6_phase_a_host/host_tests.hpp"

namespace hydra3_tpu_tests::v8_report6_phase_a_host {

bool run_a3_four_cell_case(
    const char* name,
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness,
    const std::array<u8, kTileFaces>& supply,
    int rc_o,
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    int face_f,
    int face_g,
    bool allow_chii,
    bool allow_koku,
    bool require_all_four_pos
) {
    const u64 mask_f = 1ULL << static_cast<unsigned>(face_f);
    const u64 mask_g = 1ULL << static_cast<unsigned>(face_g);

    double z_00_e = 0.0;
    double z_fn_gn_e = 0.0;
    double z_fp_gn_e = 0.0;
    double z_fn_gp_e = 0.0;
    double z_fp_gp_e = 0.0;
    int n_acc = 0;

    for_each_hand_on_supply(supply.data(), rc_o, [&](const std::array<u8, kTileFaces>& h) {
        if (!witness.accepts(h.data(), rc_o, genbutsu_mask, allow_chii, allow_koku)) {
            return;
        }
        const double lp = dot_theta(theta, h.data());
        if (!std::isfinite(lp)) {
            return;
        }
        const double w = std::exp(lp + hand_log_mult(supply.data(), h.data(), true));
        const bool wf =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | mask_f, allow_chii, allow_koku);
        const bool wg =
            !witness.accepts(h.data(), rc_o, genbutsu_mask | mask_g, allow_chii, allow_koku);
        z_00_e += w;
        if (!wf && !wg) {
            z_fn_gn_e += w;
        } else if (wf && !wg) {
            z_fp_gn_e += w;
        } else if (!wf && wg) {
            z_fn_gp_e += w;
        } else {
            z_fp_gp_e += w;
        }
        ++n_acc;
    });

    if (n_acc == 0 || z_00_e <= 0.0) {
        std::fprintf(stderr, "FAIL[2/%s]: enumerated 0 base hands\n", name);
        return false;
    }
    if (require_all_four_pos &&
        !(z_fn_gn_e > 0.0 && z_fp_gn_e > 0.0 && z_fn_gp_e > 0.0 && z_fp_gp_e > 0.0)) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: expected all 4 cells positive (%.3e, %.3e, %.3e, %.3e)\n",
            name,
            z_fn_gn_e,
            z_fp_gn_e,
            z_fn_gp_e,
            z_fp_gp_e
        );
        return false;
    }

    const double p00 = z_fn_gn_e / z_00_e;
    const double p10 = z_fp_gn_e / z_00_e;
    const double p01 = z_fn_gp_e / z_00_e;
    const double p11 = z_fp_gp_e / z_00_e;

    MarkedWaitPartitionWorkspace ws;
    TwoActionFourCellResult res{};
    if (!ws.compute_two_action_4cell(
            marked_aut,
            rc_o,
            supply.data(),
            theta,
            genbutsu_mask,
            face_f,
            face_g,
            res,
            allow_chii,
            allow_koku,
            true
        ) ||
        !res.valid) {
        std::fprintf(stderr, "FAIL[2/%s]: compute_two_action_4cell failed\n", name);
        return false;
    }

    const double e00 = std::fabs(res.p_fn_gn - p00);
    const double e10 = std::fabs(res.p_fp_gn - p10);
    const double e01 = std::fabs(res.p_fn_gp - p01);
    const double e11 = std::fabs(res.p_fp_gp - p11);
    const double esum = std::fabs((res.p_fn_gn + res.p_fp_gn + res.p_fn_gp + res.p_fp_gp) - 1.0);
    const double max_e = std::max({e00, e10, e01, e11, esum});
    if (max_e > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: 4-cell mismatch max_err=%.3e got=(%.12f,%.12f,%.12f,%.12f) "
            "enum=(%.12f,%.12f,%.12f,%.12f)\n",
            name,
            max_e,
            res.p_fn_gn,
            res.p_fp_gn,
            res.p_fn_gp,
            res.p_fp_gp,
            p00,
            p10,
            p01,
            p11
        );
        return false;
    }

    if (res.z_00 <= 0.0 || std::fabs(res.z_fn_gn / res.z_00 - res.p_fn_gn) > 1.0e-12 ||
        std::fabs(res.z_fp_gn / res.z_00 - res.p_fp_gn) > 1.0e-12 ||
        std::fabs(res.z_fn_gp / res.z_00 - res.p_fn_gp) > 1.0e-12 ||
        std::fabs(res.z_fp_gp / res.z_00 - res.p_fp_gp) > 1.0e-12) {
        std::fprintf(stderr, "FAIL[2/%s]: z-cell/p-cell internal inconsistency\n", name);
        return false;
    }

    if ((genbutsu_mask & mask_f) != 0ULL && (res.p_fp_gn != 0.0 || res.p_fp_gp != 0.0)) {
        std::fprintf(stderr, "FAIL[2/%s]: f in G must yield zero f+ probability\n", name);
        return false;
    }
    if ((genbutsu_mask & mask_g) != 0ULL && (res.p_fn_gp != 0.0 || res.p_fp_gp != 0.0)) {
        std::fprintf(stderr, "FAIL[2/%s]: g in G must yield zero g+ probability\n", name);
        return false;
    }
    if (face_f == face_g && (res.p_fp_gn != 0.0 || res.p_fn_gp != 0.0)) {
        std::fprintf(stderr, "FAIL[2/%s]: f == g must yield zero asymmetric cells\n", name);
        return false;
    }

    std::printf(
        "  [2/%s] n=%d p=(%.4f,%.4f,%.4f,%.4f) max_err=%.2e OK\n",
        name,
        n_acc,
        res.p_fn_gn,
        res.p_fp_gn,
        res.p_fn_gp,
        res.p_fp_gp,
        max_e
    );
    return true;
}

bool test_2_a3_two_action_four_cell(
    const MarkedGenbutsuAutomaton& marked_aut,
    const HalfSuitGenbutsuWitness& witness
) {
    std::array<double, kTileFaces> th{};
    for (int f = 0; f < kTileFaces; ++f) {
        th[static_cast<std::size_t>(f)] = 0.17 * std::sin(static_cast<double>(f + 1) * 1.13);
    }

    // 2a: Same-suit (f = 1m, g = 4m), rc_o = 7.
    std::array<u8, kTileFaces> sup_same{};
    sup_same[0] = 3U;
    sup_same[1] = 3U;
    sup_same[2] = 3U;
    sup_same[3] = 3U;
    sup_same[4] = 3U;
    sup_same[5] = 3U;
    sup_same[27] = 2U;
    if (!run_a3_four_cell_case(
            "same_suit_rc7",
            marked_aut,
            witness,
            sup_same,
            7,
            th,
            (1ULL << 27U),
            0,
            3,
            true,
            true,
            true
        )) {
        return false;
    }

    // 2b: Cross-suit (f = 1m, g = 1p), rc_o = 7, plus edge cases f in G, g in G, f == g.
    std::array<u8, kTileFaces> sup_cross{};
    sup_cross[0] = 3U;
    sup_cross[1] = 3U;
    sup_cross[2] = 3U;
    sup_cross[9] = 3U;
    sup_cross[10] = 3U;
    sup_cross[11] = 3U;
    sup_cross[27] = 3U;
    if (!run_a3_four_cell_case(
            "cross_suit_rc7",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 27U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "edge_f_in_G",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 0U) | (1ULL << 27U),
            0,
            9,
            true,
            true,
            false
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "edge_g_in_G",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 9U) | (1ULL << 27U),
            0,
            9,
            true,
            true,
            false
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "edge_f_eq_g",
            marked_aut,
            witness,
            sup_cross,
            7,
            th,
            (1ULL << 27U),
            0,
            0,
            true,
            true,
            false
        )) {
        return false;
    }

    // 2c: Open rc_o = 4 and rc_o = 10.
    std::array<u8, kTileFaces> sup_open{};
    sup_open[0] = 3U;
    sup_open[1] = 3U;
    sup_open[2] = 3U;
    sup_open[3] = 2U;
    sup_open[9] = 3U;
    sup_open[10] = 3U;
    sup_open[11] = 3U;
    sup_open[27] = 2U;
    if (!run_a3_four_cell_case(
            "open_rc4",
            marked_aut,
            witness,
            sup_open,
            4,
            th,
            (1ULL << 2U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "open_rc10",
            marked_aut,
            witness,
            sup_open,
            10,
            th,
            (1ULL << 27U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }

    // 2d: Closed rc_o = 13 with Ryanpeikou/Chiitoi overlap.
    std::array<u8, kTileFaces> sup_ryan{};
    sup_ryan[0] = 2U;
    sup_ryan[1] = 2U;
    sup_ryan[2] = 2U;
    sup_ryan[3] = 2U;
    sup_ryan[9] = 2U;
    sup_ryan[10] = 2U;
    sup_ryan[11] = 2U;
    sup_ryan[12] = 2U;
    if (!run_a3_four_cell_case(
            "closed_rc13_ryanpeikou_chii",
            marked_aut,
            witness,
            sup_ryan,
            13,
            th,
            (1ULL << 13U),
            0,
            9,
            true,
            true,
            true
        )) {
        return false;
    }

    // 2e: Closed rc_o = 13 with Standard + Chiitoi + Kokushi (both 13-wait and 1-wait).
    std::array<u8, kTileFaces> sup_ck{};
    sup_ck[0] = 2U;
    sup_ck[1] = 2U;
    sup_ck[2] = 2U;
    sup_ck[8] = 3U;
    sup_ck[9] = 3U;
    sup_ck[17] = 2U;
    sup_ck[18] = 2U;
    sup_ck[26] = 2U;
    for (int h = 27; h < 34; ++h) {
        sup_ck[static_cast<std::size_t>(h)] = 1U;
    }
    if (!run_a3_four_cell_case(
            "closed_rc13_std_chii_koku",
            marked_aut,
            witness,
            sup_ck,
            13,
            th,
            (1ULL << 2U),
            9,
            27,
            true,
            true,
            true
        )) {
        return false;
    }
    if (!run_a3_four_cell_case(
            "closed_rc13_koku_only_toggles",
            marked_aut,
            witness,
            sup_ck,
            13,
            th,
            (1ULL << 2U),
            9,
            27,
            false,
            true,
            true
        )) {
        return false;
    }

    std::printf("[TEST 2] A3 exact 2-action 4-cell marked-wait partitions OK\n");
    return true;
}

}  // namespace hydra3_tpu_tests::v8_report6_phase_a_host
