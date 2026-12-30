#include "tests/joint_dfa_sampler_host/host_tests.hpp"

namespace hydra3_tpu_tests::joint_dfa_sampler_host {

bool verify_half_suit_exhaustive_supply(
    const char* name,
    const mahcu::Tables& tb,
    int rc_o,
    const u8 avail[kTileFaces],
    u64 genbutsu_mask,
    bool allow_chiitoi,
    bool allow_kokushi
) {
    const auto& hs = HalfSuitGenbutsuWitness::global();
    const auto& mdfa = MarkedGenbutsuAutomaton::global();

    int active[kTileFaces] = {};
    int suff[kTileFaces + 1] = {};
    int n_act = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        if (avail[f] > 0U) {
            active[n_act++] = f;
        }
    }
    suff[n_act] = 0;
    for (int i = n_act - 1; i >= 0; --i) {
        suff[i] = suff[i + 1] + static_cast<int>(avail[active[i]]);
    }

    struct Frame {
        int idx = 0;
        int rem = 0;
        int next_c = 0;
        int max_c = 0;
    };

    std::array<u8, kTileFaces> cur{};
    Frame stk[kTileFaces + 1];
    int sp = 0;
    if (n_act > 0 && rc_o <= suff[0]) {
        stk[sp++] = Frame{0, rc_o, 0, std::min(static_cast<int>(avail[active[0]]), rc_o)};
    }
    int total_enum = 0;
    int valid_cnt = 0;
    int fp = 0;
    int fn = 0;
    while (sp > 0) {
        Frame& fr = stk[sp - 1];
        if (fr.rem == 0) {
            ++total_enum;
            const u64 wm = brute_wait_mask(tb, cur.data(), rc_o, allow_chiitoi, allow_kokushi);
            const bool gt = (wm != 0ULL) && ((wm & genbutsu_mask) == 0ULL);
            const bool got_hs =
                hs.accepts(cur.data(), rc_o, genbutsu_mask, allow_chiitoi, allow_kokushi);
            const bool got_m =
                mdfa.accepts(cur.data(), rc_o, genbutsu_mask, allow_chiitoi, allow_kokushi);
            if (got_hs != gt || got_hs != got_m) {
                if (got_hs && !gt) {
                    ++fp;
                } else {
                    ++fn;
                }
            }
            if (gt) {
                ++valid_cnt;
            }
            --sp;
            continue;
        }
        if (fr.next_c > fr.max_c) {
            cur[static_cast<std::size_t>(active[fr.idx])] = 0U;
            --sp;
            continue;
        }
        const int c = fr.next_c++;
        const int nrem = fr.rem - c;
        if (nrem > suff[fr.idx + 1]) {
            continue;
        }
        cur[static_cast<std::size_t>(active[fr.idx])] = static_cast<u8>(c);
        if (nrem == 0) {
            stk[sp++] = Frame{fr.idx + 1, 0, 0, 0};
        } else if (fr.idx + 1 < n_act) {
            const int nf = active[fr.idx + 1];
            stk[sp++] = Frame{fr.idx + 1, nrem, 0, std::min(static_cast<int>(avail[nf]), nrem)};
        }
    }
    if (fp != 0 || fn != 0 || valid_cnt == 0) {
        std::fprintf(
            stderr,
            "FAIL[6/%s]: enum=%d valid=%d fp=%d fn=%d\n",
            name,
            total_enum,
            valid_cnt,
            fp,
            fn
        );
        return false;
    }
    std::printf(
        "PASS[6/%s]: enum=%d valid=%d (0 FP / 0 FN vs brute & MarkedDFA)\n",
        name,
        total_enum,
        valid_cnt
    );
    return true;
}

bool test_6_half_suit_genbutsu_witness_parity(const mahcu::Tables& tb) {
    using Clock = std::chrono::steady_clock;
    const auto& hs = HalfSuitGenbutsuWitness::global();
    const auto& mdfa = MarkedGenbutsuAutomaton::global();
    const auto& base_dfa = UnifiedTenpaiAutomaton::global();

    if (hs.used_table_bytes() != 30000U) {
        std::fprintf(
            stderr,
            "FAIL[6A]: HalfSuitGenbutsuWitness bytes=%zu expected 30000\n",
            hs.used_table_bytes()
        );
        return false;
    }
    std::printf(
        "CENSUS[6A]: HalfSuitGenbutsuWitness | 625+3125 64-bit records = %zu bytes (%.2f KiB vs "
        "MarkedDFA %.2f KiB)\n",
        hs.used_table_bytes(),
        static_cast<double>(hs.used_table_bytes()) / 1024.0,
        static_cast<double>(mdfa.used_table_bytes()) / 1024.0
    );

    // 6B: All 8 tricky furiten / multi-wait / overlap / 4-copy / Kokushi / honor edge cases.
    struct TrickyCase {
        const char* label = nullptr;
        u8 h[kTileFaces] = {};
        u64 g_reject = 0ULL;
        u64 g_accept = 0ULL;
    };

    TrickyCase cases[8] = {};
    // 1. Ryanmen {3m, 6m}
    cases[0].label = "ryanmen_3m6m";
    cases[0].h[3] = 1U;
    cases[0].h[4] = 1U;
    cases[0].h[9] = 3U;
    cases[0].h[18] = 3U;
    cases[0].h[27] = 3U;
    cases[0].h[28] = 2U;
    cases[0].g_reject = (1ULL << 2U);
    cases[0].g_accept = (1ULL << 1U);
    // 2. 3-wait {2s, 5s, 8s}
    cases[1].label = "3wait_2s5s8s";
    cases[1].h[20] = 1U;
    cases[1].h[21] = 1U;
    cases[1].h[22] = 1U;
    cases[1].h[23] = 1U;
    cases[1].h[24] = 1U;
    cases[1].h[0] = 3U;
    cases[1].h[9] = 3U;
    cases[1].h[27] = 2U;
    cases[1].g_reject = (1ULL << 22U);
    cases[1].g_accept = (1ULL << 18U) | (1ULL << 26U);
    // 3. Ryanpeikou n Chiitoi overlap
    cases[2].label = "ryanpeikou_chii";
    cases[2].h[0] = 2U;
    cases[2].h[1] = 2U;
    cases[2].h[2] = 2U;
    cases[2].h[3] = 1U;
    cases[2].h[14] = 2U;
    cases[2].h[15] = 2U;
    cases[2].h[16] = 2U;
    cases[2].g_reject = (1ULL << 0U);
    cases[2].g_accept = (1ULL << 1U);
    // 4. Chiitoi-only with local suit WP_FORB trap
    cases[3].label = "chii_only_trap";
    cases[3].h[0] = 2U;
    cases[3].h[1] = 2U;
    cases[3].h[2] = 2U;
    cases[3].h[3] = 1U;
    cases[3].h[10] = 2U;
    cases[3].h[13] = 2U;
    cases[3].h[16] = 2U;
    cases[3].g_reject = (1ULL << 3U);
    cases[3].g_accept = (1ULL << 0U);
    // 5. Shanpon {2m, 5p}
    cases[4].label = "shanpon_2m5p";
    cases[4].h[1] = 2U;
    cases[4].h[13] = 2U;
    cases[4].h[18] = 3U;
    cases[4].h[27] = 3U;
    cases[4].h[28] = 3U;
    cases[4].g_reject = (1ULL << 1U);
    cases[4].g_accept = (1ULL << 2U);
    // 6. 4-copy dead wait (1m x 4 + 2m3m4m + 1p1p1p + 1s1s1s): W={4m} only
    cases[5].label = "4copy_dead_wait";
    cases[5].h[0] = 4U;
    cases[5].h[1] = 1U;
    cases[5].h[2] = 1U;
    cases[5].h[3] = 1U;
    cases[5].h[9] = 3U;
    cases[5].h[18] = 3U;
    cases[5].g_reject = (1ULL << 3U);
    cases[5].g_accept = (1ULL << 0U);
    // 7. Kokushi 1-wait (1m missing, 9m pair)
    cases[6].label = "kokushi_1w";
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
        cases[6].h[f] = 1U;
    }
    cases[6].h[0] = 0U;
    cases[6].h[8] = 2U;
    cases[6].g_reject = (1ULL << 0U);
    cases[6].g_accept = (1ULL << 8U);
    // 8. Honor shanpon {1z, 2z}
    cases[7].label = "honor_shanpon";
    cases[7].h[0] = 3U;
    cases[7].h[9] = 3U;
    cases[7].h[18] = 3U;
    cases[7].h[27] = 2U;
    cases[7].h[28] = 2U;
    cases[7].g_reject = (1ULL << 27U);
    cases[7].g_accept = (1ULL << 29U);

    for (int ci = 0; ci < 8; ++ci) {
        const auto& tc = cases[ci];
        const bool r_hs =
            hydra3::v8_joint_dfa::fast_exact_non_furiten_tenpai(tc.h, 13, tc.g_reject);
        const bool a_hs =
            hydra3::v8_joint_dfa::fast_exact_non_furiten_tenpai(tc.h, 13, tc.g_accept);
        const bool r_m = mdfa.accepts(tc.h, 13, tc.g_reject);
        const bool a_m = mdfa.accepts(tc.h, 13, tc.g_accept);
        if (r_hs || !a_hs || r_hs != r_m || a_hs != a_m) {
            std::fprintf(stderr, "FAIL[6B/%s]: half-suit tricky case mismatch\n", tc.label);
            return false;
        }
    }
    // Also check seam-crossing 2x(345m)+2x(456m)+tanki 5p and Kokushi 13-wait!
    u8 h_seam[kTileFaces] = {};
    h_seam[2] = 2U;
    h_seam[3] = 4U;
    h_seam[4] = 4U;
    h_seam[5] = 2U;
    h_seam[13] = 1U;
    if (hydra3::v8_joint_dfa::fast_exact_non_furiten_tenpai(h_seam, 13, (1ULL << 13U)) ||
        !hydra3::v8_joint_dfa::fast_exact_non_furiten_tenpai(h_seam, 13, (1ULL << 3U))) {
        std::fprintf(stderr, "FAIL[6B/seam_2x345_2x456]: failed\n");
        return false;
    }
    u8 h_kk13[kTileFaces] = {};
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
        h_kk13[f] = 1U;
    }
    if (hydra3::v8_joint_dfa::fast_exact_non_furiten_tenpai(h_kk13, 13, (1ULL << 26U)) ||
        !hydra3::v8_joint_dfa::fast_exact_non_furiten_tenpai(h_kk13, 13, (1ULL << 4U))) {
        std::fprintf(stderr, "FAIL[6B/kokushi_13w]: failed\n");
        return false;
    }
    std::printf("PASS[6B]: all 8 tricky cases + seam-crossing + Kokushi 13w exact\n");

    // 6C: Exhaustive tight-supply enumeration (matching Test 3C).
    u8 av_rp[kTileFaces] = {};
    av_rp[0] = 2U;
    av_rp[1] = 2U;
    av_rp[2] = 2U;
    av_rp[3] = 2U;
    av_rp[14] = 2U;
    av_rp[15] = 2U;
    av_rp[16] = 2U;
    av_rp[27] = 2U;
    if (!verify_half_suit_exhaustive_supply(
            "6C_ryanpeikou_chii_G",
            tb,
            13,
            av_rp,
            (1ULL << 0U) | (1ULL << 15U),
            true,
            true
        )) {
        return false;
    }
    u8 av_ch[kTileFaces] = {};
    av_ch[0] = 3U;
    av_ch[1] = 2U;
    av_ch[2] = 2U;
    av_ch[3] = 2U;
    av_ch[4] = 2U;
    av_ch[5] = 2U;
    av_ch[6] = 2U;
    av_ch[7] = 2U;
    if (!verify_half_suit_exhaustive_supply(
            "6C_chinitsu_G3m6m",
            tb,
            13,
            av_ch,
            (1ULL << 2U) | (1ULL << 5U),
            true,
            true
        )) {
        return false;
    }
    u8 av_kk[kTileFaces] = {};
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
        av_kk[f] = 1U;
    }
    av_kk[0] = 2U;
    av_kk[17] = 2U;
    av_kk[33] = 2U;
    if (!verify_half_suit_exhaustive_supply(
            "6C_kokushi_G1m9p",
            tb,
            13,
            av_kk,
            (1ULL << 0U) | (1ULL << 17U),
            true,
            true
        )) {
        return false;
    }
    u8 av_op[kTileFaces] = {};
    av_op[0] = 2U;
    av_op[1] = 2U;
    av_op[2] = 2U;
    av_op[3] = 2U;
    av_op[4] = 2U;
    av_op[27] = 2U;
    av_op[28] = 2U;
    if (!verify_half_suit_exhaustive_supply(
            "6C_open_rc7_G2m1z",
            tb,
            7,
            av_op,
            (1ULL << 1U) | (1ULL << 27U),
            false,
            false
        )) {
        return false;
    }

    // 6D: 5,000 random hands (mix of DFA tenpai draws, 1-tile mutated near-tenpai, and random
    //     bags) across all rc_o in {1,4,7,10,13}, random genbutsu masks, and chiitoi/kokushi flags.
    u64 rng = 0x66778899AABBCCDDU;
    static constexpr int kRcos[5] = {1, 4, 7, 10, 13};
    u8 full4[kTileFaces];
    std::memset(full4, 4, sizeof(full4));
    hydra3::v8_dfa::UnifiedTenpaiDfaWorkspace uws[5];
    for (int ri = 0; ri < 5; ++ri) {
        if (!uws[ri].prepare(base_dfa, kRcos[ri], full4, nullptr, true)) {
            std::fprintf(stderr, "FAIL[6D]: base workspace prepare failed\n");
            return false;
        }
    }

    constexpr int kRandHands = 5000;
    std::vector<std::array<u8, kTileFaces>> bench_hands;
    std::vector<u64> bench_masks;
    std::vector<int> bench_rcos;
    bench_hands.reserve(kRandHands);
    bench_masks.reserve(kRandHands);
    bench_rcos.reserve(kRandHands);

    int fp = 0;
    int fn = 0;
    int pos_cnt = 0;
    for (int i = 0; i < kRandHands; ++i) {
        const int ri = i % 5;
        const int rc_o = kRcos[ri];
        std::array<u8, kTileFaces> h{};
        const int mode = i % 4;
        if (mode <= 1) {
            // Valid tenpai hand sampled from base DFA (half of all cases).
            uws[ri].sample(base_dfa, rng, h.data(), nullptr);
        } else if (mode == 2) {
            // Mutate 1 tile of a tenpai hand to test near-tenpai / seam-crossing edge cases.
            uws[ri].sample(base_dfa, rng, h.data(), nullptr);
            int src = static_cast<int>(splitmix64_next(rng) % kTileFaces);
            while (h[static_cast<std::size_t>(src)] == 0U) {
                src = (src + 1) % kTileFaces;
            }
            int dst = static_cast<int>(splitmix64_next(rng) % kTileFaces);
            while (h[static_cast<std::size_t>(dst)] >= 4U) {
                dst = (dst + 1) % kTileFaces;
            }
            --h[static_cast<std::size_t>(src)];
            ++h[static_cast<std::size_t>(dst)];
        } else {
            // Random multiset of size rc_o (or chinitsu-biased hand).
            const int suit_bias = static_cast<int>(splitmix64_next(rng) % 3ULL);
            const bool chinitsu = (i % 8 == 3);
            int rem = rc_o;
            while (rem > 0) {
                const int f = chinitsu
                    ? (suit_bias * 9 + static_cast<int>(splitmix64_next(rng) % 9ULL))
                    : static_cast<int>(splitmix64_next(rng) % kTileFaces);
                if (h[static_cast<std::size_t>(f)] < 4U) {
                    ++h[static_cast<std::size_t>(f)];
                    --rem;
                }
            }
        }

        u64 gm = 0ULL;
        const int density = static_cast<int>(splitmix64_next(rng) % 4ULL);
        const int n_bits = (density == 0) ? 0 : (density == 1 ? 3 : (density == 2 ? 8 : 15));
        for (int b = 0; b < n_bits; ++b) {
            gm |= (1ULL << (splitmix64_next(rng) % kTileFaces));
        }
        const bool allow_ch = (rc_o != 13) || ((splitmix64_next(rng) & 3ULL) != 0ULL);
        const bool allow_kk = (rc_o != 13) || ((splitmix64_next(rng) & 3ULL) != 0ULL);

        const u64 wm = brute_wait_mask(tb, h.data(), rc_o, allow_ch, allow_kk);
        const bool gt = (wm != 0ULL) && ((wm & gm) == 0ULL);
        const bool got_hs = hs.accepts(h.data(), rc_o, gm, allow_ch, allow_kk);
        const bool got_m = mdfa.accepts(h.data(), rc_o, gm, allow_ch, allow_kk);
        if (got_hs != gt || got_hs != got_m) {
            if (got_hs && !gt) {
                ++fp;
            } else {
                ++fn;
            }
        }
        if (gt) {
            ++pos_cnt;
        }
        bench_hands.push_back(h);
        bench_masks.push_back(gm);
        bench_rcos.push_back(rc_o);
    }
    if (fp != 0 || fn != 0) {
        std::fprintf(stderr, "FAIL[6D]: 5,000 random hands fp=%d fn=%d\n", fp, fn);
        return false;
    }

    // 6E: Benchmark exact ns/hand of HalfSuitGenbutsuWitness vs MarkedGenbutsuAutomaton.
    constexpr int kBenchReps = 40;
    const std::size_t total_evals = static_cast<std::size_t>(kBenchReps) * kRandHands;
    u64 hs_sink = 0ULL;
    const auto t0 = Clock::now();
    for (int rep = 0; rep < kBenchReps; ++rep) {
        for (std::size_t i = 0U; i < kRandHands; ++i) {
            hs_sink +=
                hs.accepts(bench_hands[i].data(), bench_rcos[i], bench_masks[i]) ? 1ULL : 0ULL;
        }
    }
    const auto t1 = Clock::now();
    u64 m_sink = 0ULL;
    const auto t2 = Clock::now();
    for (int rep = 0; rep < kBenchReps; ++rep) {
        for (std::size_t i = 0U; i < kRandHands; ++i) {
            m_sink +=
                mdfa.accepts(bench_hands[i].data(), bench_rcos[i], bench_masks[i]) ? 1ULL : 0ULL;
        }
    }
    const auto t3 = Clock::now();
    if (hs_sink != m_sink) {
        std::fprintf(
            stderr,
            "FAIL[6E]: benchmark checksum mismatch %llu vs %llu\n",
            static_cast<unsigned long long>(hs_sink),
            static_cast<unsigned long long>(m_sink)
        );
        return false;
    }
    const double hs_ns = std::chrono::duration<double, std::nano>(t1 - t0).count() /
        static_cast<double>(total_evals);
    const double m_ns = std::chrono::duration<double, std::nano>(t3 - t2).count() /
        static_cast<double>(total_evals);
    std::printf(
        "PASS[6D/6E]: %d random hands (pos=%d, 0 FP / 0 FN) | HalfSuit=%.1f ns/hand vs "
        "MarkedDFA=%.1f ns/hand (%.2fx)\n",
        kRandHands,
        pos_cnt,
        hs_ns,
        m_ns,
        m_ns / std::max(hs_ns, 0.1)
    );
    return true;
}

}  // namespace hydra3_tpu_tests::joint_dfa_sampler_host
