#include "tests/unified_tenpai_dfa_host/host_tests.hpp"

namespace hydra3_tpu_tests::unified_tenpai_dfa_host {

bool check_exhaustive_1suit_and_honors(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb) {
    // Exhaustive check across all 5^9 shapes with sum <= 13 (286,550 shapes).
    int suit_checked = 0;
    int suit_mismatches = 0;
    for (int code = 0; code < static_cast<int>(mahcu::kSuitCodeCount); ++code) {
        std::uint8_t v[9];
        int tmp = code;
        int sum = 0;
        for (int r = 8; r >= 0; --r) {
            v[r] = static_cast<std::uint8_t>(tmp % 5);
            tmp /= 5;
            sum += static_cast<int>(v[r]);
        }
        if (sum > kMaxConcealed) {
            continue;
        }
        ++suit_checked;

        const mahcu::u8 fl = mahcu::suit_shape_flags(tb, code);
        const bool comp = (fl & mahcu::kSuitComplete) != 0U;
        const bool one_draw = (fl & mahcu::kSuitOneDraw) != 0U;
        std::uint8_t gt_std = kStdDead;
        if (sum % 3 == 0) {
            gt_std = comp ? kStdC0 : kStdDead;
        } else if (sum % 3 == 1) {
            gt_std = one_draw ? kStdWp : kStdDead;
        } else if (comp && one_draw) {
            gt_std = kStdCpW0;
        } else if (comp) {
            gt_std = kStdCpOnly;
        } else if (one_draw) {
            gt_std = kStdW0Only;
        }
        const std::uint8_t gt_chii = gt_chii_class(v, 9);

        const std::uint8_t tid = dfa.suit().trace_terminal(v);
        std::uint8_t got_std = kStdDead;
        std::uint8_t got_chii = kChiiDead;
        int got_tot = sum;
        if (tid != kDeadState) {
            const TermInfo ti = dfa.suit().terms[tid];
            got_std = ti.std_cls;
            got_chii = ti.chii_cls;
            got_tot = static_cast<int>(ti.tot);
        }
        if (got_std != gt_std || got_chii != gt_chii || got_tot != sum) {
            ++suit_mismatches;
            if (suit_mismatches <= 5) {
                std::fprintf(
                    stderr,
                    "FAIL[1A]: suit code=%d sum=%d gt=(%u,%u) got=(%u,%u,tot=%d)\n",
                    code,
                    sum,
                    gt_std,
                    gt_chii,
                    got_std,
                    got_chii,
                    got_tot
                );
            }
        }
    }
    if (suit_checked != 286550 || suit_mismatches != 0) {
        std::fprintf(
            stderr,
            "FAIL[1A]: suit_checked=%d (expected 286550) mismatches=%d\n",
            suit_checked,
            suit_mismatches
        );
        return false;
    }

    // Exhaustive check across all 5^7 honor shapes with sum <= 13 (44,327 shapes).
    int hon_checked = 0;
    int hon_mismatches = 0;
    for (int code = 0; code < 78125; ++code) {
        std::uint8_t z[7];
        int tmp = code;
        int sum = 0;
        int n1 = 0;
        int n2 = 0;
        bool has4 = false;
        for (int j = 6; j >= 0; --j) {
            z[j] = static_cast<std::uint8_t>(tmp % 5);
            tmp /= 5;
            sum += static_cast<int>(z[j]);
            if (z[j] == 1U) {
                ++n1;
            } else if (z[j] == 2U) {
                ++n2;
            } else if (z[j] == 4U) {
                has4 = true;
            }
        }
        if (sum > kMaxConcealed) {
            continue;
        }
        ++hon_checked;

        std::uint8_t gt_std = kStdDead;
        if (!has4) {
            if (n1 == 0 && n2 == 0) {
                gt_std = kStdC0;
            } else if ((n1 == 1 && n2 == 0) || (n1 == 0 && n2 == 2)) {
                gt_std = kStdWp;
            } else if (n1 == 0 && n2 == 1) {
                gt_std = kStdCpW0;
            }
        }
        const std::uint8_t gt_chii = gt_chii_class(z, 7);

        const std::uint8_t tid = dfa.honor().trace_terminal(z);
        std::uint8_t got_std = kStdDead;
        std::uint8_t got_chii = kChiiDead;
        int got_tot = sum;
        if (tid != kDeadState) {
            const TermInfo ti = dfa.honor().terms[tid];
            got_std = ti.std_cls;
            got_chii = ti.chii_cls;
            got_tot = static_cast<int>(ti.tot);
        }
        if (got_std != gt_std || got_chii != gt_chii || got_tot != sum) {
            ++hon_mismatches;
            if (hon_mismatches <= 5) {
                std::fprintf(
                    stderr,
                    "FAIL[1B]: honor code=%d sum=%d gt=(%u,%u) got=(%u,%u)\n",
                    code,
                    sum,
                    gt_std,
                    gt_chii,
                    got_std,
                    got_chii
                );
            }
        }
    }
    if (hon_mismatches != 0) {
        std::fprintf(stderr, "FAIL[1B]: honor mismatches=%d\n", hon_mismatches);
        return false;
    }
    std::printf(
        "PASS[1A/1B]: exhaustive 1-suit (%d shapes, 0 mismatches) + honor (%d shapes, 0 "
        "mismatches)\n",
        suit_checked,
        hon_checked
    );
    return true;
}

bool test_1_language_and_sampling(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb) {
    if (!check_exhaustive_1suit_and_honors(dfa, tb)) {
        return false;
    }

    // Exact unweighted full-supply counts (Theorem 1 + Theorem 4 zero Ryanpeikou overlap).
    UnifiedTenpaiDfaWorkspace ws;
    std::uint8_t full_avail[kTileFaces];
    std::memset(full_avail, 4, sizeof(full_avail));

    if (!ws.prepare(dfa, 1, full_avail, nullptr) || std::llround(ws.z_total_unscaled()) != 34LL) {
        std::fprintf(stderr, "FAIL[1C]: rc_o=1 count=%.0f expected 34\n", ws.z_total_unscaled());
        return false;
    }
    if (!ws.prepare(dfa, 13, full_avail, nullptr)) {
        std::fprintf(stderr, "FAIL[1C]: rc_o=13 prepare failed\n");
        return false;
    }
    const long long z_sc = std::llround(ws.z_std_chii_unscaled());
    const long long z_kk = std::llround(ws.z_kokushi_unscaled());
    const long long z_tot = std::llround(ws.z_total_unscaled());
    if (z_sc != 92371681LL || z_kk != 157LL || z_tot != 92371838LL) {
        std::fprintf(
            stderr,
            "FAIL[1C]: rc_o=13 counts std_chii=%lld koku=%lld tot=%lld "
            "(expected 92371681 / 157 / 92371838)\n",
            z_sc,
            z_kk,
            z_tot
        );
        return false;
    }

    // Theorem 8: S_3 suit-permutation invariance under asymmetric avail & odds.
    std::uint64_t rng = 0xD1A2B3C4E5F60718ULL;
    std::uint8_t base_av[kTileFaces];
    double base_odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        base_av[t] = static_cast<std::uint8_t>(1U + (splitmix64_next(rng) % 4U));
        base_odds[t] = std::exp((uniform_unit(rng) - 0.5) * 4.0);
    }
    if (!ws.prepare(dfa, 13, base_av, base_odds)) {
        std::fprintf(stderr, "FAIL[1D]: S_3 base prepare failed\n");
        return false;
    }
    const double base_log_z = ws.log_z_total();
    static constexpr int kS3[6][3] = {
        {0, 1, 2},
        {0, 2, 1},
        {1, 0, 2},
        {1, 2, 0},
        {2, 0, 1},
        {2, 1, 0},
    };
    double max_s3_err = 0.0;
    for (int p = 0; p < 6; ++p) {
        std::uint8_t pav[kTileFaces];
        double podds[kTileFaces];
        for (int s = 0; s < 3; ++s) {
            const int src = kS3[p][s];
            for (int r = 0; r < 9; ++r) {
                pav[s * 9 + r] = base_av[src * 9 + r];
                podds[s * 9 + r] = base_odds[src * 9 + r];
            }
        }
        for (int h = 27; h < 34; ++h) {
            pav[h] = base_av[h];
            podds[h] = base_odds[h];
        }
        if (!ws.prepare(dfa, 13, pav, podds)) {
            std::fprintf(stderr, "FAIL[1D]: S_3 perm %d prepare failed\n", p);
            return false;
        }
        const double err = std::fabs(ws.log_z_total() - base_log_z);
        if (err > max_s3_err) {
            max_s3_err = err;
        }
    }
    if (max_s3_err > 1.0e-12) {
        std::fprintf(stderr, "FAIL[1D]: S_3 invariance err=%.3e\n", max_s3_err);
        return false;
    }

    // Explicit edge cases: 5th-tile dead tanki, 4-copy Chiitoi trap, CP_ONLY, Ryanpeikou, Chuuren.
    const std::uint8_t dead_tanki[kTileFaces] = {
        4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 3, 0, 0, 0, 0, 0, 0,
    };
    const std::uint8_t fake_chii[kTileFaces] = {
        4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    };
    const std::uint8_t cp_only_hand[kTileFaces] = {
        0, 0, 0, 0, 0, 0, 2, 4, 2, 0, 0, 0, 1, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0,
    };
    const std::uint8_t ryanpeikou_hand[kTileFaces] = {
        2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    const std::uint8_t chuuren9[kTileFaces] = {
        3, 1, 1, 1, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    if (dfa.accepts(dead_tanki, 13) || dfa.accepts(fake_chii, 13) ||
        !dfa.accepts(cp_only_hand, 13) || !dfa.accepts(ryanpeikou_hand, 13) ||
        !dfa.accepts(chuuren9, 13)) {
        std::fprintf(stderr, "FAIL[1E]: explicit edge-case acceptance mismatch\n");
        return false;
    }

    // Zero-partition impossible supply guard (Theorem 2).
    std::uint8_t dead_av[kTileFaces] = {};
    dead_av[0] = 4U;
    dead_av[10] = 1U;
    if (ws.prepare(dfa, 7, dead_av, nullptr) || ws.has_valid_hand()) {
        std::fprintf(stderr, "FAIL[1E]: impossible supply must yield Z == 0\n");
        return false;
    }
    std::uint8_t tmp_h[kTileFaces] = {};
    if (ws.sample(dfa, rng, tmp_h, nullptr) || !std::isinf(ws.eval_log_q(dfa, ryanpeikou_hand))) {
        std::fprintf(stderr, "FAIL[1E]: zero-Z sample/eval guard failed\n");
        return false;
    }

    // 2,000 sampled hands per rc_o in {1, 4, 7, 10, 13} under random avail + B1 odds.
    static constexpr int kRcoList[5] = {1, 4, 7, 10, 13};
    double max_logq_diff = 0.0;
    int total_samples = 0;
    for (int ri = 0; ri < 5; ++ri) {
        const int rc_o = kRcoList[ri];
        const int mc = 4 - (rc_o - 1) / 3;
        int sampled_for_rc = 0;
        int cfg = 0;
        while (sampled_for_rc < 2000) {
            std::uint8_t av[kTileFaces];
            double odds[kTileFaces];
            const bool koku_boost = (rc_o == 13 && (cfg % 10) == 9);
            for (int t = 0; t < kTileFaces; ++t) {
                const std::uint64_t rv = splitmix64_next(rng);
                if (koku_boost) {
                    av[t] = static_cast<std::uint8_t>(2U + (rv % 3U));
                    odds[t] = hydra3::v8_dfa::detail::is_orphan_face(t) ? 25.0 : 0.05;
                } else {
                    av[t] = static_cast<std::uint8_t>((rv % 10U == 0U) ? 0U : (1U + (rv % 4U)));
                    odds[t] = (rv % 17U == 0U) ? 0.0 : std::exp((uniform_unit(rng) - 0.5) * 6.0);
                }
            }
            ++cfg;
            if (!ws.prepare(dfa, rc_o, av, odds)) {
                continue;
            }
            const int batch = std::min(50, 2000 - sampled_for_rc);
            for (int b = 0; b < batch; ++b) {
                std::uint8_t h34[kTileFaces];
                double log_q_fb = 0.0;
                if (!ws.sample(dfa, rng, h34, &log_q_fb)) {
                    std::fprintf(stderr, "FAIL[1F]: sample returned false despite Z > 0\n");
                    return false;
                }
                int sum = 0;
                for (int t = 0; t < kTileFaces; ++t) {
                    if (h34[t] > av[t] || h34[t] > 4U || (h34[t] > 0U && odds[t] <= 0.0)) {
                        std::fprintf(
                            stderr,
                            "FAIL[1F]: conservation/supply violation rc_o=%d t=%d c=%u av=%u\n",
                            rc_o,
                            t,
                            h34[t],
                            av[t]
                        );
                        return false;
                    }
                    sum += static_cast<int>(h34[t]);
                }
                if (sum != rc_o) {
                    std::fprintf(stderr, "FAIL[1F]: sum=%d expected rc_o=%d\n", sum, rc_o);
                    return false;
                }
                const int sh = shanten_u8(tb, h34, mc);
                const mahcu::u64 wm = tenpai_mask_u8(tb, h34, mc);
                bool h_is_tenpai_ok = true;
                if (rc_o == 13) {
                    mahcu::i8 h37[mahcu::kTileTypesWithRed] = {};
                    for (int t = 0; t < kTileFaces; ++t) {
                        h37[t] = static_cast<mahcu::i8>(h34[t]);
                    }
                    h_is_tenpai_ok = mahcu::hand_is_tenpai(tb, h37);
                }
                if (sh != 0 || wm == 0ULL || !h_is_tenpai_ok) {
                    std::fprintf(
                        stderr,
                        "FAIL[1F]: non-tenpai sample rc_o=%d mc=%d sh=%d wm=%llu "
                        "hand_is_tenpai=%d\n",
                        rc_o,
                        mc,
                        sh,
                        static_cast<unsigned long long>(wm),
                        h_is_tenpai_ok ? 1 : 0
                    );
                    return false;
                }
                const double log_q_eval = ws.eval_log_q(dfa, h34);
                const double diff = std::fabs(log_q_fb - log_q_eval);
                if (!std::isfinite(log_q_fb) || !std::isfinite(log_q_eval) || diff > 1.0e-12) {
                    std::fprintf(
                        stderr,
                        "FAIL[1F]: log_q mismatch rc_o=%d fb=%.15f eval=%.15f diff=%.3e\n",
                        rc_o,
                        log_q_fb,
                        log_q_eval,
                        diff
                    );
                    return false;
                }
                if (diff > max_logq_diff) {
                    max_logq_diff = diff;
                }
                ++sampled_for_rc;
                ++total_samples;
            }
        }
    }

    std::printf(
        "PASS[1C-1F]: Z(13)=%lld (StdUChii=%lld, Koku=%lld), S3_err=%.2e, "
        "%d/%d valid tenpai samples (0%% rejection, max |log_q_fb - eval|=%.2e)\n",
        z_tot,
        z_sc,
        z_kk,
        max_s3_err,
        total_samples,
        total_samples,
        max_logq_diff
    );
    return true;
}

}  // namespace hydra3_tpu_tests::unified_tenpai_dfa_host
