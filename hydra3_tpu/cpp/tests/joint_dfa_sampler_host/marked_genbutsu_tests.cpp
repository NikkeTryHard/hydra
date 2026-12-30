#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool verify_marked_exhaustive_supply(
    const char* name,
    const mahcu::Tables& tb,
    int rc_o,
    const u8 avail[kTileFaces],
    const std::array<double, kTileFaces>& theta,
    u64 genbutsu_mask,
    bool allow_chiitoi,
    bool allow_kokushi,
    u64& rng
) {
    const auto& mdfa = MarkedGenbutsuAutomaton::global();

    // Enumerate all multisets of size rc_o inside avail.
    int active[kTileFaces] = {};
    int suff[kTileFaces + 1] = {};
    int n_act = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        if (avail[f] > 0U && std::isfinite(theta[static_cast<std::size_t>(f)])) {
            active[n_act++] = f;
        }
    }
    suff[n_act] = 0;
    for (int i = n_act - 1; i >= 0; --i) {
        suff[i] = suff[i + 1] + static_cast<int>(avail[active[i]]);
    }

    struct EnumState {
        std::array<u8, kTileFaces> cur{};
        std::vector<std::array<u8, kTileFaces>> valid_hands;
        int total_enum = 0;
        int fp = 0;
        int fn = 0;
    };

    EnumState st;

    // Iterative stack-free DFS using explicit frame array (zero lambdas).
    struct Frame {
        int idx = 0;
        int rem = 0;
        int next_c = 0;
        int max_c = 0;
    };

    Frame stk[kTileFaces + 1];
    int sp = 0;
    if (n_act > 0 && rc_o <= suff[0]) {
        stk[sp++] = Frame{0, rc_o, 0, std::min(static_cast<int>(avail[active[0]]), rc_o)};
    }
    while (sp > 0) {
        Frame& fr = stk[sp - 1];
        if (fr.rem == 0) {
            ++st.total_enum;
            const u64 wm = brute_wait_mask(tb, st.cur.data(), rc_o, allow_chiitoi, allow_kokushi);
            const bool gt = (wm != 0ULL) && ((wm & genbutsu_mask) == 0ULL);
            const bool got =
                mdfa.accepts(st.cur.data(), rc_o, genbutsu_mask, allow_chiitoi, allow_kokushi);
            if (got && !gt) {
                ++st.fp;
            } else if (!got && gt) {
                ++st.fn;
            }
            if (gt) {
                st.valid_hands.push_back(st.cur);
            }
            --sp;
            continue;
        }
        if (fr.next_c > fr.max_c) {
            st.cur[static_cast<std::size_t>(active[fr.idx])] = 0U;
            --sp;
            continue;
        }
        const int c = fr.next_c++;
        const int nrem = fr.rem - c;
        if (nrem > suff[fr.idx + 1]) {
            continue;
        }
        st.cur[static_cast<std::size_t>(active[fr.idx])] = static_cast<u8>(c);
        if (nrem == 0) {
            stk[sp++] = Frame{fr.idx + 1, 0, 0, 0};
        } else if (fr.idx + 1 < n_act) {
            const int nf = active[fr.idx + 1];
            stk[sp++] = Frame{fr.idx + 1, nrem, 0, std::min(static_cast<int>(avail[nf]), nrem)};
        }
    }

    if (st.fp != 0 || st.fn != 0 || st.valid_hands.empty()) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: enum=%d valid=%zu fp=%d fn=%d\n",
            name,
            st.total_enum,
            st.valid_hands.size(),
            st.fp,
            st.fn
        );
        return false;
    }

    double brute_z = 0.0;
    double brute_e[kTileFaces] = {};
    for (const auto& h : st.valid_hands) {
        double lw = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const u8 c = h[static_cast<std::size_t>(f)];
            if (c > 0U) {
                const u8 a = (avail[f] > 4U) ? 4U : avail[f];
                lw += static_cast<double>(c) * theta[static_cast<std::size_t>(f)] +
                    hydra3::v8_dfa::detail::kLogBinom[a][c];
            }
        }
        const double w = std::exp(lw);
        brute_z += w;
        for (int f = 0; f < kTileFaces; ++f) {
            brute_e[f] += w * static_cast<double>(h[static_cast<std::size_t>(f)]);
        }
    }
    for (int f = 0; f < kTileFaces; ++f) {
        brute_e[f] /= brute_z;
    }

    MarkedGenbutsuWorkspace mws;
    if (!mws.prepare(mdfa, rc_o, avail, theta, genbutsu_mask, allow_chiitoi, allow_kokushi, true)) {
        std::fprintf(stderr, "FAIL[3/%s]: MarkedGenbutsuWorkspace::prepare failed\n", name);
        return false;
    }
    const double log_z_err = std::fabs(mws.log_z_total() - std::log(brute_z));
    double e_cnt[kTileFaces] = {};
    if (!mws.compute_face_marginals(e_cnt)) {
        std::fprintf(stderr, "FAIL[3/%s]: compute_face_marginals failed\n", name);
        return false;
    }
    double max_e_err = 0.0;
    for (int f = 0; f < kTileFaces; ++f) {
        const double err = std::fabs(e_cnt[f] - brute_e[f]);
        if (err > max_e_err) {
            max_e_err = err;
        }
    }

    double max_lq_err = 0.0;
    for (int s = 0; s < 100; ++s) {
        u8 h34[kTileFaces] = {};
        double lq_fb = 0.0;
        if (!mws.sample(mdfa, rng, h34, &lq_fb)) {
            std::fprintf(stderr, "FAIL[3/%s]: sample failed\n", name);
            return false;
        }
        const u64 wm = brute_wait_mask(tb, h34, rc_o, allow_chiitoi, allow_kokushi);
        if (wm == 0ULL || (wm & genbutsu_mask) != 0ULL) {
            std::fprintf(stderr, "FAIL[3/%s]: sampled furiten or non-tenpai hand!\n", name);
            return false;
        }
        const double lq_ev = mws.eval_log_q(mdfa, h34);
        const double err = std::fabs(lq_fb - lq_ev);
        if (err > max_lq_err) {
            max_lq_err = err;
        }
    }
    if (log_z_err > 1.0e-12 || max_e_err > 1.0e-12 || max_lq_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[3/%s]: log_z_err=%.3e e_err=%.3e lq_err=%.3e\n",
            name,
            log_z_err,
            max_e_err,
            max_lq_err
        );
        return false;
    }
    std::printf(
        "PASS[3/%s]: enum=%d valid=%zu (0 FP / 0 FN) log_z_err=%.2e marg_err=%.2e lq_err=%.2e\n",
        name,
        st.total_enum,
        st.valid_hands.size(),
        log_z_err,
        max_e_err,
        max_lq_err
    );
    return true;
}

bool test_3_marked_genbutsu_exclusion_and_census(const mahcu::Tables& tb) {
    const auto& base_dfa = UnifiedTenpaiAutomaton::global();
    const auto& mdfa = MarkedGenbutsuAutomaton::global();

    const MarkedSuitDfaCensus u_suit = mdfa.suit_census();
    const MarkedSuitDfaCensus u_hon = mdfa.honor_census();
    std::printf(
        "CENSUS[3A]: Base UnifiedTenpaiDFA | suit=%u states (%u edges, %.2f KiB) | "
        "total=%.2f KiB\n",
        static_cast<unsigned>(base_dfa.suit().total_states),
        static_cast<unsigned>(base_dfa.suit().total_edges),
        static_cast<double>(base_dfa.suit().used_table_bytes()) / 1024.0,
        static_cast<double>(base_dfa.used_table_bytes()) / 1024.0
    );
    std::printf(
        "CENSUS[3A]: Universal 10-sym MarkedGenbutsuDFA | suit=%u min (%u raw, max_w=%u, "
        "%u edges, %.2f KiB) | honor=%u min (%.2f KiB) | total=%.2f KiB\n",
        static_cast<unsigned>(u_suit.min_states),
        static_cast<unsigned>(u_suit.raw_states),
        static_cast<unsigned>(u_suit.max_layer_width),
        static_cast<unsigned>(u_suit.total_edges),
        static_cast<double>(u_suit.lut_bytes) / 1024.0,
        static_cast<unsigned>(u_hon.min_states),
        static_cast<double>(u_hon.lut_bytes) / 1024.0,
        static_cast<double>(mdfa.used_table_bytes()) / 1024.0
    );

    static constexpr std::pair<const char*, u16> kMaskCases[5] = {
        {"G=empty(0x000)", 0x000U},
        {"G={3m}(0x004)", 0x004U},
        {"G={3m,6m}(0x024)", 0x024U},
        {"G={2m,5m,8m}(0x092)", 0x092U},
        {"G=odd(0x155)", 0x155U},
    };
    for (const auto& mc : kMaskCases) {
        const MarkedSuitDfaCensus c =
            hydra3::v8_joint_dfa::measure_fixed_mask_marked_suit_dfa(mc.second);
        std::printf(
            "CENSUS[3A/fixed %s]: raw=%u min=%u max_w=%u edges=%u terms=%u lut=%.2f KiB\n",
            mc.first,
            static_cast<unsigned>(c.raw_states),
            static_cast<unsigned>(c.min_states),
            static_cast<unsigned>(c.max_layer_width),
            static_cast<unsigned>(c.total_edges),
            static_cast<unsigned>(c.num_terms),
            static_cast<double>(c.lut_bytes) / 1024.0
        );
    }

    // Explicit Theorem 74 tricky cases:
    // 1. Ryanmen {3m, 6m} (4m5m + 1p1p1p + 1s1s1s + 1z1z1z + 2z2z).
    u8 h_ryanmen[kTileFaces] = {};
    h_ryanmen[3] = 1U;
    h_ryanmen[4] = 1U;
    h_ryanmen[9] = 3U;
    h_ryanmen[18] = 3U;
    h_ryanmen[27] = 3U;
    h_ryanmen[28] = 2U;
    const u64 wm_ryanmen = brute_wait_mask(tb, h_ryanmen, 13);
    const bool naive_accepts_3m = (wm_ryanmen & ~(1ULL << 2U)) != 0ULL;
    if (wm_ryanmen != ((1ULL << 2U) | (1ULL << 5U)) || !naive_accepts_3m ||
        mdfa.accepts(h_ryanmen, 13, (1ULL << 2U)) || mdfa.accepts(h_ryanmen, 13, (1ULL << 5U)) ||
        !mdfa.accepts(h_ryanmen, 13, (1ULL << 1U))) {
        std::fprintf(stderr, "FAIL[3B]: ryanmen {3m,6m} furiten check failed\n");
        return false;
    }

    // 2. 3-wait {2s, 5s, 8s} (34567s + 1m1m1m + 1p1p1p + 1z1z).
    u8 h_3wait[kTileFaces] = {};
    h_3wait[20] = 1U;
    h_3wait[21] = 1U;
    h_3wait[22] = 1U;
    h_3wait[23] = 1U;
    h_3wait[24] = 1U;
    h_3wait[0] = 3U;
    h_3wait[9] = 3U;
    h_3wait[27] = 2U;
    const u64 wm_3w = brute_wait_mask(tb, h_3wait, 13);
    if (wm_3w != ((1ULL << 19U) | (1ULL << 22U) | (1ULL << 25U)) ||
        mdfa.accepts(h_3wait, 13, (1ULL << 22U)) || mdfa.accepts(h_3wait, 13, (1ULL << 19U)) ||
        mdfa.accepts(h_3wait, 13, (1ULL << 25U)) ||
        !mdfa.accepts(h_3wait, 13, (1ULL << 18U) | (1ULL << 26U))) {
        std::fprintf(stderr, "FAIL[3B]: 3-wait {2s,5s,8s} furiten check failed\n");
        return false;
    }

    // 3. Ryanpeikou n Chiitoi overlap (1m1m2m2m3m3m4m 6p6p7p7p8p8p): W_std={1m,4m}, W_chii={4m}.
    // With G={1m}, W_chii is clean but W_std hits 1m -> MUST REJECT!
    u8 h_rp_chii[kTileFaces] = {};
    h_rp_chii[0] = 2U;
    h_rp_chii[1] = 2U;
    h_rp_chii[2] = 2U;
    h_rp_chii[3] = 1U;
    h_rp_chii[14] = 2U;
    h_rp_chii[15] = 2U;
    h_rp_chii[16] = 2U;
    if (mdfa.accepts(h_rp_chii, 13, (1ULL << 0U), true, true) ||
        mdfa.accepts(h_rp_chii, 13, (1ULL << 3U), true, true) ||
        !mdfa.accepts(h_rp_chii, 13, (1ULL << 1U), true, true)) {
        std::fprintf(stderr, "FAIL[3B]: Ryanpeikou n Chiitoi overlap furiten check failed\n");
        return false;
    }

    // 4. Chiitoi-only hand whose man suit has local WP_FORB (1m1m2m2m3m3m4m 2p2p5p5p8p8p):
    // W_std=empty, W_chii={4m}. With G={1m}, MUST ACCEPT! With G={4m}, MUST REJECT!
    u8 h_chii_only[kTileFaces] = {};
    h_chii_only[0] = 2U;
    h_chii_only[1] = 2U;
    h_chii_only[2] = 2U;
    h_chii_only[3] = 1U;
    h_chii_only[10] = 2U;
    h_chii_only[13] = 2U;
    h_chii_only[16] = 2U;
    if (!mdfa.accepts(h_chii_only, 13, (1ULL << 0U), true, true) ||
        mdfa.accepts(h_chii_only, 13, (1ULL << 3U), true, true)) {
        std::fprintf(stderr, "FAIL[3B]: Chiitoi-only local WP_FORB trap failed\n");
        return false;
    }

    // 5. Shanpon (2m2m + 5p5p) vs Pair+Ryanmen (2m2m + 1p2p) under G={2m}:
    u8 h_shanpon[kTileFaces] = {};
    h_shanpon[1] = 2U;
    h_shanpon[13] = 2U;
    h_shanpon[18] = 3U;
    h_shanpon[27] = 3U;
    h_shanpon[28] = 3U;
    u8 h_pair_ryan[kTileFaces] = {};
    h_pair_ryan[1] = 2U;
    h_pair_ryan[9] = 1U;
    h_pair_ryan[10] = 1U;
    h_pair_ryan[18] = 3U;
    h_pair_ryan[27] = 3U;
    h_pair_ryan[28] = 3U;
    if (mdfa.accepts(h_shanpon, 13, (1ULL << 1U)) || !mdfa.accepts(h_pair_ryan, 13, (1ULL << 1U))) {
        std::fprintf(stderr, "FAIL[3B]: shanpon vs pair+ryanmen check failed\n");
        return false;
    }

    // 6. 4-copy dead wait (1m1m1m1m 2m3m4m + 1p1p1p + 1s1s1s = 13 tiles):
    // Adding 1m would form 111m+11m+234m but 1m has 4 copies in hand (dead wait!);
    // adding 4m forms 111m+123m+44m -> W={4m} only, so G={1m} ACCEPTS and G={4m} REJECTS!
    u8 h_4copy[kTileFaces] = {};
    h_4copy[0] = 4U;
    h_4copy[1] = 1U;
    h_4copy[2] = 1U;
    h_4copy[3] = 1U;
    h_4copy[9] = 3U;
    h_4copy[18] = 3U;
    if (brute_wait_mask(tb, h_4copy, 13) != (1ULL << 3U) ||
        !mdfa.accepts(h_4copy, 13, (1ULL << 0U)) || mdfa.accepts(h_4copy, 13, (1ULL << 3U))) {
        std::fprintf(stderr, "FAIL[3B]: 4-copy dead wait + genbutsu check failed\n");
        return false;
    }

    // 7. Kokushi 13-wait & 1-wait with genbutsu:
    u8 h_koku13[kTileFaces] = {};
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
        h_koku13[f] = 1U;
    }
    u8 h_koku1[kTileFaces] = {};
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
        h_koku1[f] = 1U;
    }
    h_koku1[0] = 0U;
    h_koku1[8] = 2U;  // waits ONLY on 1m (0)
    if (mdfa.accepts(h_koku13, 13, (1ULL << 26U)) || !mdfa.accepts(h_koku13, 13, (1ULL << 4U)) ||
        !mdfa.accepts(h_koku1, 13, (1ULL << 8U)) || mdfa.accepts(h_koku1, 13, (1ULL << 0U))) {
        std::fprintf(stderr, "FAIL[3B]: Kokushi 13w/1w genbutsu check failed\n");
        return false;
    }

    // 8. Honor shanpon (1z1z 2z2z + 3 melds):
    u8 h_hon_sh[kTileFaces] = {};
    h_hon_sh[0] = 3U;
    h_hon_sh[9] = 3U;
    h_hon_sh[18] = 3U;
    h_hon_sh[27] = 2U;
    h_hon_sh[28] = 2U;
    if (mdfa.accepts(h_hon_sh, 13, (1ULL << 27U)) || mdfa.accepts(h_hon_sh, 13, (1ULL << 28U)) ||
        !mdfa.accepts(h_hon_sh, 13, (1ULL << 29U))) {
        std::fprintf(stderr, "FAIL[3B]: honor shanpon genbutsu check failed\n");
        return false;
    }
    std::printf("PASS[3B]: all 8 tricky multi-wait/overlap/4-copy/Kokushi/honor furiten checks\n");

    // Exhaustive tight-supply enumeration with genbutsu + exact marginals.
    u64 rng = 0x33445566778899AAULL;
    std::array<double, kTileFaces> th{};
    for (int f = 0; f < kTileFaces; ++f) {
        th[static_cast<std::size_t>(f)] = (uniform_unit(rng) - 0.5) * 1.6;
    }

    // Supply A: Ryanpeikou n Chiitoi overlap with G={1m, 7p}.
    u8 av_rp[kTileFaces] = {};
    av_rp[0] = 2U;
    av_rp[1] = 2U;
    av_rp[2] = 2U;
    av_rp[3] = 2U;
    av_rp[14] = 2U;
    av_rp[15] = 2U;
    av_rp[16] = 2U;
    av_rp[27] = 2U;
    if (!verify_marked_exhaustive_supply(
            "3C_ryanpeikou_chii_G",
            tb,
            13,
            av_rp,
            th,
            (1ULL << 0U) | (1ULL << 15U),
            true,
            true,
            rng
        )) {
        return false;
    }

    // Supply B: Multi-wait Chinitsu with G={3m, 6m}.
    u8 av_ch[kTileFaces] = {};
    av_ch[0] = 3U;
    av_ch[1] = 2U;
    av_ch[2] = 2U;
    av_ch[3] = 2U;
    av_ch[4] = 2U;
    av_ch[5] = 2U;
    av_ch[6] = 2U;
    av_ch[7] = 2U;
    if (!verify_marked_exhaustive_supply(
            "3C_chinitsu_G3m6m",
            tb,
            13,
            av_ch,
            th,
            (1ULL << 2U) | (1ULL << 5U),
            true,
            true,
            rng
        )) {
        return false;
    }

    // Supply C: Kokushi 13w/1w with G={1m, 9p}.
    u8 av_kk[kTileFaces] = {};
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
        av_kk[f] = 1U;
    }
    av_kk[0] = 2U;
    av_kk[17] = 2U;
    av_kk[33] = 2U;
    if (!verify_marked_exhaustive_supply(
            "3C_kokushi_G1m9p",
            tb,
            13,
            av_kk,
            th,
            (1ULL << 0U) | (1ULL << 17U),
            true,
            true,
            rng
        )) {
        return false;
    }

    // Supply D: Open rc_o=7 with honors & G={2m, 1z}.
    u8 av_op[kTileFaces] = {};
    av_op[0] = 2U;
    av_op[1] = 2U;
    av_op[2] = 2U;
    av_op[3] = 2U;
    av_op[4] = 2U;
    av_op[27] = 2U;
    av_op[28] = 2U;
    if (!verify_marked_exhaustive_supply(
            "3C_open_rc7_G2m1z",
            tb,
            7,
            av_op,
            th,
            (1ULL << 1U) | (1ULL << 27U),
            false,
            false,
            rng
        )) {
        return false;
    }

    // 2,000 random samples across random rc_o, avail, theta, and genbutsu_mask.
    static constexpr int kRcos[5] = {1, 4, 7, 10, 13};
    MarkedGenbutsuWorkspace mws;
    int total_rand = 0;
    double max_rand_lq_err = 0.0;
    for (int ri = 0; ri < 5; ++ri) {
        const int rc_o = kRcos[ri];
        int got_rc = 0;
        while (got_rc < 400) {
            u8 av[kTileFaces];
            std::array<double, kTileFaces> rth{};
            u64 gm = 0ULL;
            for (int f = 0; f < kTileFaces; ++f) {
                const u64 rv = splitmix64_next(rng);
                av[f] = static_cast<u8>((rv % 12U == 0U) ? 0U : (1U + (rv % 4U)));
                rth[static_cast<std::size_t>(f)] = (uniform_unit(rng) - 0.5) * 4.0;
                if ((rv >> 8U) % 5U == 0U) {
                    gm |= (1ULL << static_cast<unsigned>(f));
                }
            }
            if (!mws.prepare(mdfa, rc_o, av, rth, gm, true, true, true)) {
                continue;
            }
            const int batch = std::min(40, 400 - got_rc);
            for (int b = 0; b < batch; ++b) {
                u8 h34[kTileFaces] = {};
                double lq_fb = 0.0;
                if (!mws.sample(mdfa, rng, h34, &lq_fb)) {
                    std::fprintf(stderr, "FAIL[3D]: random sample failed\n");
                    return false;
                }
                const u64 wm = mahcu_swar_wait_mask(tb, h34, rc_o);
                if (wm == 0ULL || (wm & gm) != 0ULL) {
                    std::fprintf(
                        stderr,
                        "FAIL[3D]: random sample furiten/non-tenpai rc_o=%d wm=%llu gm=%llu\n",
                        rc_o,
                        static_cast<unsigned long long>(wm),
                        static_cast<unsigned long long>(gm)
                    );
                    return false;
                }
                const double err = std::fabs(lq_fb - mws.eval_log_q(mdfa, h34));
                if (err > 1.0e-12) {
                    std::fprintf(stderr, "FAIL[3D]: random log_q err=%.3e\n", err);
                    return false;
                }
                if (err > max_rand_lq_err) {
                    max_rand_lq_err = err;
                }
                ++got_rc;
                ++total_rand;
            }
        }
    }
    std::printf(
        "PASS[3D]: %d/%d random marked-genbutsu samples (0%% furiten, max_lq_err=%.2e)\n",
        total_rand,
        total_rand,
        max_rand_lq_err
    );
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
