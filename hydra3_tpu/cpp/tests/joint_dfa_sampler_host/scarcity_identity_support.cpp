#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool verify_scarcity_price_identity_seat(
    const char* name,
    const SeatSpec& seat,
    const std::array<u8, kTileFaces>& supply
) {
    SeatModelWorkspace ws;
    if (!ws.prepare(seat, supply.data(), true)) {
        std::fprintf(stderr, "FAIL[5/%s]: base prepare failed\n", name);
        return false;
    }
    const double log_z = ws.log_z_total();
    double mu[kTileFaces] = {};
    if (!ws.compute_face_marginals(mu)) {
        std::fprintf(stderr, "FAIL[5/%s]: compute_face_marginals failed\n", name);
        return false;
    }

    // Also verify k_del == 0 max-sum bound matches log_Z(c) to < 1e-12.
    std::array<double, kTileFaces> zero_lp{};
    const double lu0 =
        hydra3::v8_joint_dfa::compute_max_sum_deletion_bound(seat, supply, zero_lp, 0);
    const double k0_err = std::fabs(lu0 - log_z);
    if (!std::isfinite(lu0) || k0_err > 1.0e-12) {
        std::fprintf(stderr, "FAIL[5/%s]: k_del=0 bound mismatch err=%.3e\n", name, k0_err);
        return false;
    }

    double max_err = 0.0;
    int checked = 0;
    SeatModelWorkspace ws_minus;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        if (supply[fi] == 0U) {
            continue;
        }
        std::array<u8, kTileFaces> r_minus = supply;
        r_minus[fi] = static_cast<u8>(r_minus[fi] - 1U);
        const bool ok_m = ws_minus.prepare(seat, r_minus.data(), true);
        const double ratio_exact = ok_m ? std::exp(ws_minus.log_z_total() - log_z) : 0.0;
        const double ratio_pred = 1.0 - mu[f] / static_cast<double>(supply[fi]);
        const double err = std::fabs(ratio_exact - ratio_pred);
        if (err > max_err) {
            max_err = err;
        }
        ++checked;
    }
    if (max_err > 1.0e-13) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: Z(r-e_f)/Z(r) vs 1-mu_f/r_f err=%.3e (limit 1e-13)\n",
            name,
            max_err
        );
        return false;
    }
    std::printf(
        "PASS[5/%s]: scarcity-price identity across %d faces max_err=%.2e | k_del=0 err=%.2e\n",
        name,
        checked,
        max_err,
        k0_err
    );
    return true;
}

bool verify_kokushi_and_extreme_envelope(u64& rng) {
    // 1. Exhaustive deletion-vector check on a Kokushi-active 13-tile supply (both G=0 and G!=0).
    std::array<u8, kTileFaces> supply{};
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
        supply[static_cast<std::size_t>(f)] = 1U;
    }
    supply[0] = 2U;
    supply[8] = 2U;
    supply[27] = 2U;
    supply[4] = 2U;  // non-orphan 5m
    supply[13] = 1U;  // non-orphan 5p

    SeatSpec seat_kk;
    seat_kk.rc_o = 13;
    seat_kk.tenpai_required = true;
    seat_kk.allow_chiitoi = true;
    seat_kk.allow_kokushi = true;
    std::array<double, kTileFaces> log_p{};
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        seat_kk.theta[fi] = (uniform_unit(rng) - 0.5) * 1.8;
        log_p[fi] = (supply[fi] > 0U) ? std::log(0.15 + 0.80 * uniform_unit(rng)) : 0.0;
    }

    static constexpr u64 kMasks[2] = {0ULL, (1ULL << 0U) | (1ULL << 27U)};
    static constexpr const char* kLabels[2] = {"5E_kokushi_env_G0", "5E_kokushi_env_G1m1z"};

    for (int mi = 0; mi < 2; ++mi) {
        SeatSpec sc = seat_kk;
        sc.genbutsu_mask = kMasks[mi];
        const int k_del = 3;
        const double log_u =
            hydra3::v8_joint_dfa::compute_max_sum_deletion_bound(sc, supply, log_p, k_del);
        if (!std::isfinite(log_u)) {
            std::fprintf(stderr, "FAIL[%s]: finite envelope expected\n", kLabels[mi]);
            return false;
        }

        // Enumerate every deletion vector d <= supply with sum(d) == k_del.
        int act[kTileFaces] = {};
        int suff[kTileFaces + 1] = {};
        int n_act = 0;
        for (int f = 0; f < kTileFaces; ++f) {
            if (supply[static_cast<std::size_t>(f)] > 0U) {
                act[n_act++] = f;
            }
        }
        suff[n_act] = 0;
        for (int i = n_act - 1; i >= 0; --i) {
            suff[i] = suff[i + 1] + static_cast<int>(supply[static_cast<std::size_t>(act[i])]);
        }

        struct DelFrame {
            int idx = 0;
            int rem = 0;
            int next_d = 0;
            int max_d = 0;
        };

        std::array<u8, kTileFaces> dvec{};
        DelFrame stk[kTileFaces + 1];
        int sp = 0;
        stk[sp++] = DelFrame{
            0,
            k_del,
            0,
            std::min(static_cast<int>(supply[static_cast<std::size_t>(act[0])]), k_del)
        };
        SeatModelWorkspace ws;
        int n_d = 0;
        int n_valid_d = 0;
        double max_actual = -std::numeric_limits<double>::infinity();
        while (sp > 0) {
            DelFrame& fr = stk[sp - 1];
            if (fr.rem == 0) {
                ++n_d;
                std::array<u8, kTileFaces> rem_sup = supply;
                double log_phi = 0.0;
                for (int f = 0; f < kTileFaces; ++f) {
                    const auto fi = static_cast<std::size_t>(f);
                    rem_sup[fi] = static_cast<u8>(supply[fi] - dvec[fi]);
                    if (dvec[fi] > 0U) {
                        log_phi += static_cast<double>(dvec[fi]) * log_p[fi];
                    }
                }
                if (ws.prepare(sc, rem_sup.data(), true)) {
                    ++n_valid_d;
                    const double val = ws.log_z_total() - log_phi;
                    if (val > max_actual) {
                        max_actual = val;
                    }
                    if (val > log_u + 1.0e-11) {
                        std::fprintf(
                            stderr,
                            "FAIL[%s]: Kokushi max-sum bound violated actual=%.9f > U=%.9f\n",
                            kLabels[mi],
                            val,
                            log_u
                        );
                        return false;
                    }
                }
                --sp;
                continue;
            }
            if (fr.next_d > fr.max_d) {
                dvec[static_cast<std::size_t>(act[fr.idx])] = 0U;
                --sp;
                continue;
            }
            const int d = fr.next_d++;
            const int nrem = fr.rem - d;
            if (nrem > suff[fr.idx + 1]) {
                continue;
            }
            dvec[static_cast<std::size_t>(act[fr.idx])] = static_cast<u8>(d);
            if (nrem == 0) {
                stk[sp++] = DelFrame{fr.idx + 1, 0, 0, 0};
            } else if (fr.idx + 1 < n_act) {
                const int nf = act[fr.idx + 1];
                stk[sp++] = DelFrame{
                    fr.idx + 1,
                    nrem,
                    0,
                    std::min(static_cast<int>(supply[static_cast<std::size_t>(nf)]), nrem),
                };
            }
        }
        if (n_valid_d == 0) {
            std::fprintf(stderr, "FAIL[%s]: expected valid Kokushi deletion states\n", kLabels[mi]);
            return false;
        }
        std::printf(
            "PASS[%s]: %d/%d deletion vectors certified (max_actual=%.6f <= log_U=%.6f, "
            "slack=%.4f)\n",
            kLabels[mi],
            n_valid_d,
            n_d,
            max_actual,
            log_u,
            log_u - max_actual
        );
    }

    // 2. Extreme-theta log-space fallback test (theta spread -400..+400 triggers exact log fallback).
    std::array<u8, kTileFaces> ext_sup{};
    ext_sup[0] = 3U;
    ext_sup[1] = 3U;
    ext_sup[2] = 3U;
    ext_sup[27] = 2U;
    SeatSpec ext_seat;
    ext_seat.rc_o = 4;
    ext_seat.tenpai_required = true;
    ext_seat.theta[0] = 420.0;
    ext_seat.theta[1] = -380.0;
    ext_seat.theta[2] = 10.0;
    ext_seat.theta[27] = 390.0;
    std::array<double, kTileFaces> ext_lp{};
    ext_lp[0] = std::log(0.10);
    ext_lp[1] = std::log(0.80);
    ext_lp[2] = std::log(0.30);
    ext_lp[27] = std::log(0.20);
    const double lu_ext =
        hydra3::v8_joint_dfa::compute_max_sum_deletion_bound(ext_seat, ext_sup, ext_lp, 3);
    if (!std::isfinite(lu_ext)) {
        std::fprintf(stderr, "FAIL[5E_extreme_log_fallback]: non-finite bound\n");
        return false;
    }
    SeatModelWorkspace ws_ext;
    for (int d0 = 0; d0 <= 3; ++d0) {
        for (int d1 = 0; d1 <= 3 - d0; ++d1) {
            for (int d2 = 0; d2 <= 3 - d0 - d1; ++d2) {
                const int d27 = 3 - d0 - d1 - d2;
                if (d27 > 2) {
                    continue;
                }
                std::array<u8, kTileFaces> r = ext_sup;
                r[0] = static_cast<u8>(r[0] - d0);
                r[1] = static_cast<u8>(r[1] - d1);
                r[2] = static_cast<u8>(r[2] - d2);
                r[27] = static_cast<u8>(r[27] - d27);
                if (ws_ext.prepare(ext_seat, r.data(), true)) {
                    const double lp_sum = static_cast<double>(d0) * ext_lp[0] +
                        static_cast<double>(d1) * ext_lp[1] + static_cast<double>(d2) * ext_lp[2] +
                        static_cast<double>(d27) * ext_lp[27];
                    const double actual = ws_ext.log_z_total() - lp_sum;
                    if (actual > lu_ext + 1.0e-10) {
                        std::fprintf(
                            stderr,
                            "FAIL[5E_extreme_log_fallback]: violated %.9f > %.9f\n",
                            actual,
                            lu_ext
                        );
                        return false;
                    }
                }
            }
        }
    }
    std::printf("PASS[5E_extreme_log_fallback]: theta=[-380..+420] certified log_U=%.4f\n", lu_ext);
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
