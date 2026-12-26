// Standalone host verification suite for the Exact Forward-Backward Unified Tenpai DFA
// (hydra3_tpu/cpp/v8_unified_tenpai_dfa.hpp), matching every theorem in
// experiments/lean/HydraProofs/V8UnifiedTenpaiDfa.lean:
//   Test 1: Exhaustive 1-suit (286,550 shapes) & honor (44,327 shapes) verification vs mahcu,
//           exact unweighted counts (92,371,838 including 32,676 Ryanpeikou/Chiitoi overlap),
//           S_3 suit-permutation invariance, negative edge cases, and 10,000 sampled hands
//           across rc_o in {1, 4, 7, 10, 13} checked vs shanten_u8 + tenpai_mask_u8 + log q_fb.
//   Test 2: Exhaustive brute-force enumeration on tight supplies (Ryanpeikou/Chiitoi overlap,
//           9-wait Chuuren / multi-wait Chinitsu, 13-wait & 1-wait Kokushi, and open rc_o=7),
//           proving 0 FP / 0 FN, sum exp(log_q) == 1.0 (< 1e-12), exact B1 Boltzmann weights,
//           100,000-sample Chi-Squared goodness-of-fit, and unbiased importance sampling.
//   Test 3: DFA static table memory (KiB), startup build time (ms), and per-world sampling +
//           eval_log_q latency (us/world) for K=64 and K=192 worlds.
//   Test 4: Wave-29A numerical hardening stress cases (extreme odds + tropical (max, +) fallback,
//           NaN/Inf/negative rejection, avail>4 clamping, invalid rc_o rejection, workspace reuse,
//           eval_log_q -inf guards), exact forward-backward face marginals + copy multiplicity
//           verified against brute force & central finite differences, 10-step damped-Newton NLL
//           constrained-marginal inversion, and compute_face_marginals latency benchmark.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "mahcu/hand.hpp"
#include "mahcu/shanten.hpp"
#include "mahcu/swar_hand.hpp"
#include "mahcu/tables_io.hpp"
#include "v8_unified_tenpai_dfa.hpp"

namespace {

using hydra3::v8_dfa::kChiiAllPairs;
using hydra3::v8_dfa::kChiiDead;
using hydra3::v8_dfa::kChiiOneSingle;
using hydra3::v8_dfa::kDeadState;
using hydra3::v8_dfa::kMaxConcealed;
using hydra3::v8_dfa::kOrphanFaces;
using hydra3::v8_dfa::kStdC0;
using hydra3::v8_dfa::kStdCpOnly;
using hydra3::v8_dfa::kStdCpW0;
using hydra3::v8_dfa::kStdDead;
using hydra3::v8_dfa::kStdW0Only;
using hydra3::v8_dfa::kStdWp;
using hydra3::v8_dfa::kTileFaces;
using hydra3::v8_dfa::TermInfo;
using hydra3::v8_dfa::UnifiedTenpaiAutomaton;
using hydra3::v8_dfa::UnifiedTenpaiDfaWorkspace;
using hydra3::v8_dfa::detail::splitmix64_next;
using hydra3::v8_dfa::detail::uniform_unit;

struct HandKey {
    std::array<std::uint8_t, kTileFaces> h{};

    bool operator==(const HandKey& o) const noexcept {
        return h == o.h;
    }
};

struct HandKeyHash {
    std::size_t operator()(const HandKey& k) const noexcept {
        std::uint64_t x = 0x9E3779B97F4A7C15ULL;
        for (int t = 0; t < kTileFaces; ++t) {
            x ^= static_cast<std::uint64_t>(k.h[static_cast<std::size_t>(t)]) +
                0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
        }
        return static_cast<std::size_t>(x);
    }
};

struct BruteHand {
    HandKey key{};
    double boltz_w = 0.0;
    double exact_p = 0.0;
    double eval_p = 0.0;
    int wait_cnt = 0;
    bool is_chii = false;
    bool is_std = false;
};

struct ProbDescCmp {
    const std::vector<BruteHand>* hands = nullptr;

    bool operator()(std::size_t a, std::size_t b) const noexcept {
        return (*hands)[a].exact_p > (*hands)[b].exact_p;
    }
};

mahcu::u64 kokushi_wait_mask(const std::uint8_t h34[kTileFaces]) noexcept {
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        tot += static_cast<int>(h34[t]);
    }
    if (tot != 13) {
        return 0ULL;
    }
    int osum = 0;
    int pres = 0;
    int pairs = 0;
    int miss = -1;
    for (int f : kOrphanFaces) {
        const int c = static_cast<int>(h34[f]);
        osum += c;
        pres += (c > 0) ? 1 : 0;
        pairs += (c == 2) ? 1 : 0;
        if (c == 0) {
            miss = f;
        }
    }
    if (osum != 13) {
        return 0ULL;
    }
    if (pres == 13) {
        static constexpr mahcu::u64 kOrphMask = (1ULL << 0U) | (1ULL << 8U) | (1ULL << 9U) |
            (1ULL << 17U) | (1ULL << 18U) | (1ULL << 26U) | (0x7FULL << 27U);
        return kOrphMask;
    }
    return (pres == 12 && pairs == 1 && miss >= 0) ? (1ULL << static_cast<unsigned>(miss)) : 0ULL;
}

mahcu::u64 tenpai_mask_u8(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces],
    int mc
) noexcept {
    mahcu::u32 hm = 0U;
    mahcu::u32 hp = 0U;
    mahcu::u32 hs = 0U;
    mahcu::u32 hz = 0U;
    mahcu::u32 sm = 0U;
    mahcu::u32 sp = 0U;
    mahcu::u32 ss = 0U;
    for (int r = 0; r < 9; ++r) {
        hm |= static_cast<mahcu::u32>(h34[r]) << static_cast<unsigned>(r * 3);
        hp |= static_cast<mahcu::u32>(h34[9 + r]) << static_cast<unsigned>(r * 3);
        hs |= static_cast<mahcu::u32>(h34[18 + r]) << static_cast<unsigned>(r * 3);
        sm += h34[r];
        sp += h34[9 + r];
        ss += h34[18 + r];
    }
    for (int h = 0; h < 7; ++h) {
        hz |= static_cast<mahcu::u32>(h34[27 + h]) << static_cast<unsigned>(h * 3);
    }
    const mahcu::u64 cw = mahcu::swar::fast_can_win_mask(
        tb,
        hm | (sm << 27U),
        hp | (sp << 27U),
        hs | (ss << 27U),
        hz
    );
    return (mc == 0) ? (cw | kokushi_wait_mask(h34)) : cw;
}

int shanten_u8(const mahcu::Tables& tb, const std::uint8_t h34[kTileFaces], int mc) noexcept {
    mahcu::i32 c[mahcu::kTileTypes];
    for (int f = 0; f < kTileFaces; ++f) {
        c[f] = static_cast<mahcu::i32>(h34[f]);
    }
    return (mc == 0) ? mahcu::shanten_number(tb, c) : (mahcu::shanten_normal(tb, c) - 1);
}

bool is_chiitoi_tenpai(const std::uint8_t h34[kTileFaces]) noexcept {
    int pairs = 0;
    int singles = 0;
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const int c = static_cast<int>(h34[t]);
        tot += c;
        if (c == 2) {
            ++pairs;
        } else if (c == 1) {
            ++singles;
        } else if (c != 0) {
            return false;
        }
    }
    return tot == 13 && pairs == 6 && singles == 1;
}

bool is_std_tenpai_ground_truth(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces]
) noexcept {
    mahcu::i32 counts[mahcu::kTileTypes];
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        counts[t] = static_cast<mahcu::i32>(h34[t]);
        tot += counts[t];
    }
    if (tot < 1 || tot > 13 || (tot % 3) != 1) {
        return false;
    }
    const int mc = 4 - (tot - 1) / 3;
    if (mc > 0) {
        return shanten_u8(tb, h34, mc) == 0 && tenpai_mask_u8(tb, h34, mc) != 0ULL;
    }
    // For rc_o == 13, check standard-form wait directly via suit_shape_flags.
    mahcu::i32 codes[3] = {};
    mahcu::i32 sums[3] = {};
    mahcu::hand_suit_codes(counts, codes, sums);
    bool comp[10];
    bool draw[10];
    int res[10];
    for (int s = 0; s < 3; ++s) {
        const mahcu::u8 fl = mahcu::suit_shape_flags(tb, codes[s]);
        comp[s] = (fl & mahcu::kSuitComplete) != 0U;
        draw[s] = (fl & mahcu::kSuitOneDraw) != 0U;
        res[s] = sums[s] % 3;
    }
    for (int h = 0; h < 7; ++h) {
        const int c = counts[27 + h];
        comp[3 + h] = (c != 1 && c != 4);
        draw[3 + h] = (c == 1 || c == 2);
        res[3 + h] = c % 3;
    }
    int incomp = 0;
    int pairs = 0;
    for (int g = 0; g < 10; ++g) {
        incomp += comp[g] ? 0 : 1;
        pairs += (res[g] == 2) ? 1 : 0;
    }
    for (int g = 0; g < 10; ++g) {
        const int other_incomp = incomp - (comp[g] ? 0 : 1);
        const int pairs_after = pairs - (res[g] == 2 ? 1 : 0) + (res[g] == 1 ? 1 : 0);
        if (draw[g] && other_incomp == 0 && pairs_after == 1) {
            return true;
        }
    }
    return false;
}

bool ground_truth_tenpai(
    const mahcu::Tables& tb,
    const std::uint8_t h34[kTileFaces],
    int rc_o
) noexcept {
    const int mc = 4 - (rc_o - 1) / 3;
    return shanten_u8(tb, h34, mc) == 0 && tenpai_mask_u8(tb, h34, mc) != 0ULL;
}

std::uint8_t gt_chii_class(const std::uint8_t* v, int len) noexcept {
    int ones = 0;
    for (int i = 0; i < len; ++i) {
        if (v[i] >= 3U) {
            return kChiiDead;
        }
        if (v[i] == 1U) {
            ++ones;
            if (ones >= 2) {
                return kChiiDead;
            }
        }
    }
    return (ones == 0) ? kChiiAllPairs : kChiiOneSingle;
}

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

struct EnumContext {
    const UnifiedTenpaiAutomaton* dfa = nullptr;
    const mahcu::Tables* tb = nullptr;
    int rc_o = 0;
    const std::uint8_t* avail = nullptr;
    const double* odds = nullptr;
    int active_faces[kTileFaces] = {};
    int suffix_cap[kTileFaces + 1] = {};
    int n_active = 0;
    std::uint8_t cur[kTileFaces] = {};
    int total_enumerated = 0;
    int fp = 0;
    int fn = 0;
    std::vector<BruteHand> tenpai_hands;
};

void enumerate_rec(EnumContext& ctx, int idx, int rem, double prod_w) {
    if (rem == 0) {
        ++ctx.total_enumerated;
        const bool gt = ground_truth_tenpai(*ctx.tb, ctx.cur, ctx.rc_o);
        const bool got = ctx.dfa->accepts(ctx.cur, ctx.rc_o);
        if (got && !gt) {
            ++ctx.fp;
        } else if (!got && gt) {
            ++ctx.fn;
        }
        if (gt) {
            BruteHand bh;
            std::memcpy(bh.key.h.data(), ctx.cur, kTileFaces);
            bh.boltz_w = prod_w;
            const int mc = 4 - (ctx.rc_o - 1) / 3;
            bh.wait_cnt = std::popcount(tenpai_mask_u8(*ctx.tb, ctx.cur, mc));
            bh.is_chii = (ctx.rc_o == 13) && is_chiitoi_tenpai(ctx.cur);
            bh.is_std = is_std_tenpai_ground_truth(*ctx.tb, ctx.cur);
            ctx.tenpai_hands.push_back(bh);
        }
        return;
    }
    if (idx == ctx.n_active || rem > ctx.suffix_cap[idx]) {
        return;
    }
    const int face = ctx.active_faces[idx];
    const int max_c = std::min(static_cast<int>(ctx.avail[face]), rem);
    const double b = ctx.odds[face];
    double pw = 1.0;
    for (int c = 0; c <= max_c; ++c) {
        if (rem - c <= ctx.suffix_cap[idx + 1]) {
            ctx.cur[face] = static_cast<std::uint8_t>(c);
            enumerate_rec(ctx, idx + 1, rem - c, prod_w * pw);
        }
        pw *= b;
    }
    ctx.cur[face] = 0U;
}

bool run_exhaustive_case(
    const char* name,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool run_mc_checks,
    std::uint64_t& rng
) {
    EnumContext ctx;
    ctx.dfa = &dfa;
    ctx.tb = &tb;
    ctx.rc_o = rc_o;
    ctx.avail = avail;
    ctx.odds = odds;
    for (int t = 0; t < kTileFaces; ++t) {
        if (avail[t] > 0U && odds[t] > 0.0) {
            ctx.active_faces[ctx.n_active++] = t;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(avail[ctx.active_faces[i]]);
    }
    enumerate_rec(ctx, 0, rc_o, 1.0);

    if (ctx.fp != 0 || ctx.fn != 0 || ctx.tenpai_hands.empty()) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: enum=%d tenpai=%zu fp=%d fn=%d\n",
            name,
            ctx.total_enumerated,
            ctx.tenpai_hands.size(),
            ctx.fp,
            ctx.fn
        );
        return false;
    }

    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, rc_o, avail, odds)) {
        std::fprintf(stderr, "FAIL[2/%s]: prepare failed\n", name);
        return false;
    }

    double brute_z = 0.0;
    for (const BruteHand& bh : ctx.tenpai_hands) {
        brute_z += bh.boltz_w;
    }
    const double log_z_err = std::fabs(ws.log_z_total() - std::log(brute_z));
    double sum_eval_p = 0.0;
    double max_p_err = 0.0;
    int overlap_cnt = 0;
    int multiwait_ge3 = 0;
    int max_waits = 0;
    std::unordered_map<HandKey, std::size_t, HandKeyHash> hand_to_idx;
    hand_to_idx.reserve(ctx.tenpai_hands.size() * 2U + 16U);

    for (std::size_t i = 0U; i < ctx.tenpai_hands.size(); ++i) {
        BruteHand& bh = ctx.tenpai_hands[i];
        bh.exact_p = bh.boltz_w / brute_z;
        const double lq = ws.eval_log_q(dfa, bh.key.h.data());
        bh.eval_p = std::exp(lq);
        sum_eval_p += bh.eval_p;
        const double pe = std::fabs(bh.eval_p - bh.exact_p);
        if (pe > max_p_err) {
            max_p_err = pe;
        }
        if (bh.is_std && bh.is_chii) {
            ++overlap_cnt;
        }
        if (bh.wait_cnt >= 3) {
            ++multiwait_ge3;
        }
        if (bh.wait_cnt > max_waits) {
            max_waits = bh.wait_cnt;
        }
        hand_to_idx.emplace(bh.key, i);
    }

    const double norm_err = std::fabs(sum_eval_p - 1.0);
    if (log_z_err > 1.0e-12 || norm_err > 1.0e-12 || max_p_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: log_z_err=%.3e norm_err=%.3e max_p_err=%.3e\n",
            name,
            log_z_err,
            norm_err,
            max_p_err
        );
        return false;
    }

    if (!run_mc_checks) {
        std::printf(
            "PASS[2/%s]: enum=%d tenpai=%zu (0 FP, 0 FN, overlap=%d, |W|>=3=%d, max|W|=%d) "
            "norm_err=%.2e max_p_err=%.2e\n",
            name,
            ctx.total_enumerated,
            ctx.tenpai_hands.size(),
            overlap_cnt,
            multiwait_ge3,
            max_waits,
            norm_err,
            max_p_err
        );
        return true;
    }

    // 100,000-sample empirical distribution + Chi-Squared + Theorem 6 IS unbiasedness.
    constexpr int kSamples = 100000;
    const std::size_t n_hands = ctx.tenpai_hands.size();
    std::vector<int> emp_cnt(n_hands, 0);

    // Construct non-uniform target posterior p(h) != q_DFA(h) and non-linear payoff f(h).
    std::vector<double> target_p(n_hands, 0.0);
    std::vector<double> payoff_f(n_hands, 0.0);
    double sum_p_raw = 0.0;
    for (std::size_t i = 0U; i < n_hands; ++i) {
        const BruteHand& bh = ctx.tenpai_hands[i];
        const double mult = (bh.wait_cnt >= 3 ? 2.2 : 1.0) *
            ((bh.is_std && bh.is_chii) ? 3.5 : 1.0) * (bh.is_chii ? 1.4 : 1.0);
        target_p[i] = bh.exact_p * mult;
        sum_p_raw += target_p[i];
        payoff_f[i] = static_cast<double>(bh.wait_cnt) + (bh.is_chii ? 2.5 : 0.0) +
            ((bh.is_std && bh.is_chii) ? 4.0 : 0.0) + 0.5 * static_cast<double>(bh.key.h[0]);
    }
    double exact_ep_f = 0.0;
    double alg_is_ep_f = 0.0;
    double alg_is_norm = 0.0;
    for (std::size_t i = 0U; i < n_hands; ++i) {
        target_p[i] /= sum_p_raw;
        exact_ep_f += target_p[i] * payoff_f[i];
        const double q_i = ctx.tenpai_hands[i].eval_p;
        alg_is_ep_f += q_i * ((target_p[i] / q_i) * payoff_f[i]);
        alg_is_norm += q_i * (target_p[i] / q_i);
    }
    if (std::fabs(alg_is_ep_f - exact_ep_f) > 1.0e-12 || std::fabs(alg_is_norm - 1.0) > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: algebraic Theorem 6 IS identity failed (ep_err=%.3e norm_err=%.3e)\n",
            name,
            std::fabs(alg_is_ep_f - exact_ep_f),
            std::fabs(alg_is_norm - 1.0)
        );
        return false;
    }

    double is_sum_wf = 0.0;
    double is_sum_wf2 = 0.0;
    double is_sum_w = 0.0;
    double snis_sum_d2 = 0.0;
    double max_fb_err = 0.0;

    for (int s = 0; s < kSamples; ++s) {
        HandKey hk;
        double log_q_fb = 0.0;
        if (!ws.sample(dfa, rng, hk.h.data(), &log_q_fb)) {
            std::fprintf(stderr, "FAIL[2/%s]: sample failed at s=%d\n", name, s);
            return false;
        }
        const auto it = hand_to_idx.find(hk);
        if (it == hand_to_idx.end()) {
            std::fprintf(stderr, "FAIL[2/%s]: sampled hand outside GT tenpai set\n", name);
            return false;
        }
        const std::size_t idx = it->second;
        const double eval_lq = ws.eval_log_q(dfa, hk.h.data());
        const double fb_err = std::fabs(log_q_fb - eval_lq);
        if (fb_err > max_fb_err) {
            max_fb_err = fb_err;
        }
        ++emp_cnt[idx];

        const double w_is = target_p[idx] / ctx.tenpai_hands[idx].eval_p;
        const double wf = w_is * payoff_f[idx];
        const double wd = w_is * (payoff_f[idx] - exact_ep_f);
        is_sum_wf += wf;
        is_sum_wf2 += wf * wf;
        is_sum_w += w_is;
        snis_sum_d2 += wd * wd;
    }

    // Group hands sorted by exact_p into bins with expected count >= 25 for Pearson Chi-Squared.
    std::vector<std::size_t> order(n_hands);
    for (std::size_t i = 0U; i < n_hands; ++i) {
        order[i] = i;
    }
    std::sort(order.begin(), order.end(), ProbDescCmp{&ctx.tenpai_hands});

    std::vector<double> bin_exp;
    std::vector<double> bin_obs;
    double cur_e = 0.0;
    double cur_o = 0.0;
    for (std::size_t i = 0U; i < n_hands; ++i) {
        const std::size_t idx = order[i];
        cur_e += ctx.tenpai_hands[idx].exact_p * static_cast<double>(kSamples);
        cur_o += static_cast<double>(emp_cnt[idx]);
        if (cur_e >= 25.0) {
            bin_exp.push_back(cur_e);
            bin_obs.push_back(cur_o);
            cur_e = 0.0;
            cur_o = 0.0;
        }
    }
    if (cur_e > 0.0) {
        if (!bin_exp.empty()) {
            bin_exp.back() += cur_e;
            bin_obs.back() += cur_o;
        } else {
            bin_exp.push_back(cur_e);
            bin_obs.push_back(cur_o);
        }
    }

    double chi2 = 0.0;
    for (std::size_t b = 0U; b < bin_exp.size(); ++b) {
        const double diff = bin_obs[b] - bin_exp[b];
        chi2 += (diff * diff) / bin_exp[b];
    }
    const double df = static_cast<double>(bin_exp.size() > 1U ? (bin_exp.size() - 1U) : 1U);
    const double chi2_z = (chi2 - df) / std::sqrt(2.0 * df);

    const double is_mean = is_sum_wf / static_cast<double>(kSamples);
    const double is_var =
        std::max(0.0, (is_sum_wf2 / static_cast<double>(kSamples)) - is_mean * is_mean);
    const double is_se = std::sqrt(is_var / static_cast<double>(kSamples));
    const double is_z = (is_se > 0.0) ? std::fabs(is_mean - exact_ep_f) / is_se : 0.0;
    const double snis_mean = is_sum_wf / is_sum_w;
    const double snis_se =
        std::sqrt(snis_sum_d2 / (static_cast<double>(kSamples) * static_cast<double>(kSamples)));
    const double snis_z = (snis_se > 0.0) ? std::fabs(snis_mean - exact_ep_f) / snis_se : 0.0;

    if (overlap_cnt <= 0 || max_fb_err > 1.0e-12 || std::fabs(chi2_z) > 4.0 || is_z > 2.5 ||
        snis_z > 2.5) {
        std::fprintf(
            stderr,
            "FAIL[2/%s]: overlap=%d max_fb_err=%.2e chi2=%.2f (df=%.0f, z=%.2f) "
            "IS=%.6f exact=%.6f SE=%.6f (z=%.2f, snis_z=%.2f)\n",
            name,
            overlap_cnt,
            max_fb_err,
            chi2,
            df,
            chi2_z,
            is_mean,
            exact_ep_f,
            is_se,
            is_z,
            snis_z
        );
        return false;
    }

    std::printf(
        "PASS[2/%s]: enum=%d tenpai=%zu (0 FP/FN, overlap=%d, |W|>=3=%d, max|W|=%d) "
        "norm_err=%.2e chi2=%.1f/%.0f (z=%.2f) IS=%.5f vs exact=%.5f (%.2f SE)\n",
        name,
        ctx.total_enumerated,
        n_hands,
        overlap_cnt,
        multiwait_ge3,
        max_waits,
        norm_err,
        chi2,
        df,
        chi2_z,
        is_mean,
        exact_ep_f,
        is_z
    );
    return true;
}

bool test_2_exhaustive_partition_and_law(
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb
) {
    std::uint64_t rng = 0x517CC1B727220A95ULL;
    double odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        odds[t] = 0.35 + 2.65 * uniform_unit(rng);
    }

    // Case 2A: rc_o=13 tight supply with Ryanpeikou/Chiitoi overlap + Standard + multi-wait.
    std::uint8_t av_a[kTileFaces] = {};
    av_a[0] = 2U;
    av_a[1] = 2U;
    av_a[2] = 2U;
    av_a[12] = 2U;
    av_a[13] = 2U;
    av_a[14] = 2U;
    av_a[24] = 2U;
    av_a[25] = 2U;
    av_a[26] = 2U;
    av_a[27] = 2U;
    av_a[28] = 2U;
    if (!run_exhaustive_case("2A_ryanpeikou_chii_std", dfa, tb, 13, av_a, odds, true, rng)) {
        return false;
    }

    // Case 2B: rc_o=13 Chinitsu containing 1/2/3/4/5/6/7/9-wait (Chuuren) + Ryanpeikou overlap.
    std::uint8_t av_b[kTileFaces] = {};
    av_b[0] = 3U;
    av_b[1] = 2U;
    av_b[2] = 2U;
    av_b[3] = 2U;
    av_b[4] = 2U;
    av_b[5] = 2U;
    av_b[6] = 1U;
    av_b[7] = 2U;
    av_b[8] = 3U;
    if (!run_exhaustive_case("2B_chuuren9_multiwait", dfa, tb, 13, av_b, odds, true, rng)) {
        return false;
    }

    // Case 2C: rc_o=13 Kokushi 13-wait + 1-wait tight supply.
    std::uint8_t av_c[kTileFaces] = {};
    for (int f : kOrphanFaces) {
        av_c[f] = 1U;
    }
    av_c[0] = 2U;
    av_c[17] = 2U;
    av_c[33] = 2U;
    if (!run_exhaustive_case("2C_kokushi_13w_1w", dfa, tb, 13, av_c, odds, false, rng)) {
        return false;
    }

    // Case 2D: rc_o=7 (mc=2 open hand) with multi-wait suit + honors.
    std::uint8_t av_d[kTileFaces] = {};
    av_d[0] = 2U;
    av_d[1] = 2U;
    av_d[2] = 2U;
    av_d[3] = 2U;
    av_d[4] = 2U;
    av_d[27] = 2U;
    av_d[28] = 2U;
    av_d[29] = 2U;
    if (!run_exhaustive_case("2D_open_rc7_honors", dfa, tb, 7, av_d, odds, false, rng)) {
        return false;
    }
    return true;
}

bool test_3_speed_and_memory_budget() {
    using Clock = std::chrono::steady_clock;

    const auto t0 = Clock::now();
    UnifiedTenpaiAutomaton fresh_dfa;
    const auto t1 = Clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const std::size_t used_b = fresh_dfa.used_table_bytes();
    const double used_kib = static_cast<double>(used_b) / 1024.0;
    const std::size_t auto_b = sizeof(UnifiedTenpaiAutomaton);
    const std::size_t ws_b = sizeof(UnifiedTenpaiDfaWorkspace);

    std::printf(
        "BENCH[3]: build=%.3f ms | suit=%u states/%u edges (max_indeg=%u) | "
        "honor=%u states/%u edges | table=%.2f KiB (%zu B) | sizeof(Auto)=%.2f KiB | "
        "sizeof(Workspace)=%.2f KiB\n",
        build_ms,
        fresh_dfa.suit().total_states,
        fresh_dfa.suit().total_edges,
        fresh_dfa.suit().max_in_deg,
        fresh_dfa.honor().total_states,
        fresh_dfa.honor().total_edges,
        used_kib,
        used_b,
        static_cast<double>(auto_b) / 1024.0,
        static_cast<double>(ws_b) / 1024.0
    );

    std::uint64_t rng = 0xCAFEBABE12345678ULL;
    std::uint8_t avail[kTileFaces];
    double odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        avail[t] = static_cast<std::uint8_t>(2U + (splitmix64_next(rng) % 3U));
        odds[t] = std::exp((uniform_unit(rng) - 0.5) * 3.0);
    }

    UnifiedTenpaiDfaWorkspace ws;
    constexpr int kIters = 200;
    static constexpr int kKs[2] = {64, 192};
    static constexpr int kRcos[2] = {13, 7};
    volatile double sink = 0.0;

    for (int ri = 0; ri < 2; ++ri) {
        const int rc_o = kRcos[ri];
        const auto p0 = Clock::now();
        for (int it = 0; it < kIters; ++it) {
            if (!ws.prepare(fresh_dfa, rc_o, avail, odds)) {
                std::fprintf(stderr, "FAIL[3]: benchmark prepare failed\n");
                return false;
            }
            sink += ws.log_z_total();
        }
        const auto p1 = Clock::now();
        const double prep_us = std::chrono::duration<double, std::micro>(p1 - p0).count() / kIters;

        for (int ki = 0; ki < 2; ++ki) {
            const int k_worlds = kKs[ki];
            const auto s0 = Clock::now();
            for (int it = 0; it < kIters; ++it) {
                ws.prepare(fresh_dfa, rc_o, avail, odds);
                for (int w = 0; w < k_worlds; ++w) {
                    std::uint8_t h34[kTileFaces];
                    ws.sample(fresh_dfa, rng, h34, nullptr);
                    sink += ws.eval_log_q(fresh_dfa, h34);
                }
            }
            const auto s1 = Clock::now();
            const double batch_us =
                std::chrono::duration<double, std::micro>(s1 - s0).count() / kIters;
            const double per_world_us = batch_us / static_cast<double>(k_worlds);
            const double pure_sample_us =
                std::max(0.0, batch_us - prep_us) / static_cast<double>(k_worlds);
            std::printf(
                "BENCH[3]: rc_o=%2d K=%3d | prepare=%.2f us | batch=%.2f us | "
                "amortized=%.3f us/world | sample+eval=%.3f us/world\n",
                rc_o,
                k_worlds,
                prep_us,
                batch_us,
                per_world_us,
                pure_sample_us
            );
        }
    }
    if (used_b >= 65536U || !std::isfinite(static_cast<double>(sink))) {
        std::fprintf(stderr, "FAIL[3]: memory/sink budget exceeded (used_b=%zu)\n", used_b);
        return false;
    }
    return true;
}

bool solve_linear_system(int n, double a[16][16], double b[16], double x[16]) noexcept {
    double aug[16][17] = {};
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            aug[i][j] = a[i][j];
        }
        aug[i][n] = b[i];
    }
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double max_abs = std::fabs(aug[col][col]);
        for (int row = col + 1; row < n; ++row) {
            const double v = std::fabs(aug[row][col]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (max_abs < 1.0e-18 || !std::isfinite(max_abs)) {
            return false;
        }
        if (piv != col) {
            for (int j = col; j <= n; ++j) {
                std::swap(aug[col][j], aug[piv][j]);
            }
        }
        const double diag = aug[col][col];
        for (int row = col + 1; row < n; ++row) {
            const double factor = aug[row][col] / diag;
            aug[row][col] = 0.0;
            for (int j = col + 1; j <= n; ++j) {
                aug[row][j] -= factor * aug[col][j];
            }
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double rhs = aug[i][n];
        for (int j = i + 1; j < n; ++j) {
            rhs -= aug[i][j] * x[j];
        }
        x[i] = rhs / aug[i][i];
        if (!std::isfinite(x[i])) {
            return false;
        }
    }
    return true;
}

bool check_stress_case_samples(
    const char* label,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool include_copy_mult,
    int n_samples,
    std::uint64_t& rng,
    double& out_max_diff
) {
    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, rc_o, avail, odds, include_copy_mult) || !ws.has_valid_hand()) {
        std::fprintf(stderr, "FAIL[4A/%s]: prepare failed\n", label);
        return false;
    }
    if (!std::isfinite(ws.log_z_total())) {
        std::fprintf(stderr, "FAIL[4A/%s]: non-finite log_z_total\n", label);
        return false;
    }
    double e_cnt[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_cnt)) {
        std::fprintf(stderr, "FAIL[4A/%s]: compute_face_marginals failed\n", label);
        return false;
    }
    double e_sum = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const double cap = static_cast<double>(std::min<int>(avail[t], 4));
        if (!std::isfinite(e_cnt[t]) || e_cnt[t] < -1.0e-15 || e_cnt[t] > cap + 1.0e-12) {
            std::fprintf(stderr, "FAIL[4A/%s]: bad marginal t=%d val=%.6e\n", label, t, e_cnt[t]);
            return false;
        }
        e_sum += e_cnt[t];
    }
    if (std::fabs(e_sum - static_cast<double>(rc_o)) > 1.0e-11) {
        std::fprintf(stderr, "FAIL[4A/%s]: marginal sum=%.12f expected %d\n", label, e_sum, rc_o);
        return false;
    }

    const int mc = 4 - (rc_o - 1) / 3;
    double max_diff = 0.0;
    for (int s = 0; s < n_samples; ++s) {
        std::uint8_t h34[kTileFaces] = {};
        double log_q_fb = 0.0;
        if (!ws.sample(dfa, rng, h34, &log_q_fb)) {
            std::fprintf(stderr, "FAIL[4A/%s]: sample failed at s=%d\n", label, s);
            return false;
        }
        int tot = 0;
        for (int t = 0; t < kTileFaces; ++t) {
            if (h34[t] > avail[t] || h34[t] > 4U || (h34[t] > 0U && odds[t] <= 0.0)) {
                std::fprintf(stderr, "FAIL[4A/%s]: illegal tile count t=%d\n", label, t);
                return false;
            }
            tot += static_cast<int>(h34[t]);
        }
        if (tot != rc_o || shanten_u8(tb, h34, mc) != 0 || tenpai_mask_u8(tb, h34, mc) == 0ULL) {
            std::fprintf(stderr, "FAIL[4A/%s]: invalid tenpai sample at s=%d\n", label, s);
            return false;
        }
        const double lq_eval = ws.eval_log_q(dfa, h34);
        const double diff = std::fabs(log_q_fb - lq_eval);
        if (!std::isfinite(log_q_fb) || !std::isfinite(lq_eval) || diff > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[4A/%s]: log_q mismatch fb=%.15f eval=%.15f diff=%.3e\n",
                label,
                log_q_fb,
                lq_eval,
                diff
            );
            return false;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    out_max_diff = max_diff;
    return true;
}

bool test_4a_wave29a_stress_cases(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb) {
    std::uint64_t rng = 0x29A02026DEADBEEFULL;
    std::uint8_t full_avail[kTileFaces];
    std::memset(full_avail, 4, sizeof(full_avail));

    // 1a. Extreme odds spanning 1e-12..1.0 and 1e-35..1.0.
    double odds_1e12[kTileFaces];
    double odds_1e35[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        const double frac = static_cast<double>(t) / static_cast<double>(kTileFaces - 1);
        odds_1e12[t] = std::pow(10.0, -12.0 * frac);
        odds_1e35[t] = std::pow(10.0, -35.0 * frac);
    }
    double diff_1e12 = 0.0;
    double diff_1e35 = 0.0;
    if (!check_stress_case_samples(
            "odds_1e-12_to_1",
            dfa,
            tb,
            13,
            full_avail,
            odds_1e12,
            false,
            200,
            rng,
            diff_1e12
        ) ||
        !check_stress_case_samples(
            "odds_1e-35_to_1",
            dfa,
            tb,
            13,
            full_avail,
            odds_1e35,
            false,
            200,
            rng,
            diff_1e35
        )) {
        return false;
    }

    // 1b. Dead high-odds face 1.0 with 1e-35 active faces (Kokushi) + 1e-60 active (Standard)
    //     + extreme 1e+200 dead face with 1e-200 active faces (tropical fallback + dead pruning).
    std::uint8_t av_dead_koku[kTileFaces] = {};
    double odds_dead_koku[kTileFaces] = {};
    double odds_dead_koku_ext[kTileFaces] = {};
    for (int f : kOrphanFaces) {
        av_dead_koku[f] = 1U;
        odds_dead_koku[f] = 1.0e-35;
        odds_dead_koku_ext[f] = 1.0e-200;
    }
    av_dead_koku[0] = 2U;
    av_dead_koku[13] = 4U;  // 5p cannot form any tenpai hand with avail-1 orphans.
    odds_dead_koku[13] = 1.0;
    odds_dead_koku_ext[13] = 1.0e+200;

    double diff_dead_koku = 0.0;
    double diff_dead_koku_ext = 0.0;
    if (!check_stress_case_samples(
            "dead_1.0_active_1e-35_koku",
            dfa,
            tb,
            13,
            av_dead_koku,
            odds_dead_koku,
            false,
            200,
            rng,
            diff_dead_koku
        ) ||
        !check_stress_case_samples(
            "dead_1e200_active_1e-200_koku",
            dfa,
            tb,
            13,
            av_dead_koku,
            odds_dead_koku_ext,
            true,
            200,
            rng,
            diff_dead_koku_ext
        )) {
        return false;
    }

    // Standard-tenpai dead high-odds face: 123m 456m 789m 1z1z 2z2z (shanpon, 13 tiles) + dead 5p.
    std::uint8_t av_dead_std[kTileFaces] = {};
    double odds_dead_std[kTileFaces] = {};
    for (int r = 0; r < 9; ++r) {
        av_dead_std[r] = 1U;
        odds_dead_std[r] = 1.0e-60;
    }
    av_dead_std[27] = 2U;
    av_dead_std[28] = 2U;
    odds_dead_std[27] = 1.0e-60;
    odds_dead_std[28] = 1.0e-60;
    av_dead_std[13] = 1U;  // 5p is completely unusable here.
    odds_dead_std[13] = 1.0;
    double diff_dead_std = 0.0;
    if (!check_stress_case_samples(
            "dead_1.0_active_1e-60_std",
            dfa,
            tb,
            13,
            av_dead_std,
            odds_dead_std,
            false,
            100,
            rng,
            diff_dead_std
        )) {
        return false;
    }

    // Verify dead face marginal is exact 0.0 and analytic log_z_total matches 13 * log(1e-60).
    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, 13, av_dead_std, odds_dead_std)) {
        std::fprintf(stderr, "FAIL[4A]: dead_std prepare failed\n");
        return false;
    }
    const double expected_log_z = 13.0 * std::log(1.0e-60);
    if (std::fabs(ws.log_z_total() - expected_log_z) > 1.0e-11) {
        std::fprintf(
            stderr,
            "FAIL[4A]: dead_std log_z=%.12f expected=%.12f\n",
            ws.log_z_total(),
            expected_log_z
        );
        return false;
    }
    double e_dead_std[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_dead_std) || e_dead_std[13] != 0.0) {
        std::fprintf(stderr, "FAIL[4A]: dead face marginal must be exact 0.0\n");
        return false;
    }

    // 2. NaN / +Inf / -Inf / -1.0 rejected (both on active avail > 0 and zero avail == 0 faces).
    const double bad_vals[4] = {
        std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -1.0,
    };
    for (int bi = 0; bi < 4; ++bi) {
        for (int zero_face = 0; zero_face < 2; ++zero_face) {
            std::uint8_t av_bad[kTileFaces];
            std::memset(av_bad, 4, sizeof(av_bad));
            double bad_odds[kTileFaces];
            for (int t = 0; t < kTileFaces; ++t) {
                bad_odds[t] = 1.0;
            }
            if (zero_face == 1) {
                av_bad[5] = 0U;
            }
            bad_odds[5] = bad_vals[bi];
            if (ws.prepare(dfa, 13, av_bad, bad_odds) || ws.has_valid_hand()) {
                std::fprintf(
                    stderr,
                    "FAIL[4A]: invalid odds[%d] (zero_face=%d) must be rejected\n",
                    bi,
                    zero_face
                );
                return false;
            }
            std::uint8_t dummy_h[kTileFaces] = {};
            double dummy_e[kTileFaces] = {};
            if (ws.sample(dfa, rng, dummy_h, nullptr) || ws.compute_face_marginals(dummy_e)) {
                std::fprintf(stderr, "FAIL[4A]: sample/marginals must fail after bad odds\n");
                return false;
            }
        }
    }

    // 3. avail=5 / 255 clamping matches avail=4 identically (both unweighted and copy-mult).
    std::uint8_t av_over[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        av_over[t] = (t % 2 == 0) ? 5U : 255U;
    }
    UnifiedTenpaiDfaWorkspace ws_ref;
    if (!ws_ref.prepare(dfa, 13, full_avail, nullptr, false) ||
        !ws.prepare(dfa, 13, av_over, nullptr, false) ||
        std::llround(ws.z_total_unscaled()) != 92371838LL ||
        std::fabs(ws.log_z_total() - ws_ref.log_z_total()) > 1.0e-12) {
        std::fprintf(stderr, "FAIL[4A]: avail=5/255 unweighted clamping mismatch\n");
        return false;
    }
    if (!ws_ref.prepare(dfa, 13, full_avail, nullptr, true) ||
        !ws.prepare(dfa, 13, av_over, nullptr, true) ||
        std::fabs(ws.log_z_total() - ws_ref.log_z_total()) > 1.0e-12) {
        std::fprintf(stderr, "FAIL[4A]: avail=5/255 multiplicity clamping mismatch\n");
        return false;
    }
    for (int s = 0; s < 100; ++s) {
        std::uint8_t h34[kTileFaces] = {};
        double lq_fb = 0.0;
        if (!ws.sample(dfa, rng, h34, &lq_fb)) {
            std::fprintf(stderr, "FAIL[4A]: avail=5/255 sample failed\n");
            return false;
        }
        for (int t = 0; t < kTileFaces; ++t) {
            if (h34[t] > 4U) {
                std::fprintf(stderr, "FAIL[4A]: avail=5/255 sample exceeded 4 copies\n");
                return false;
            }
        }
        if (std::fabs(lq_fb - ws.eval_log_q(dfa, h34)) > 1.0e-12) {
            std::fprintf(stderr, "FAIL[4A]: avail=5/255 log_q mismatch\n");
            return false;
        }
    }

    // 4. Invalid rc_o in {-1, 0, 2, 3, 12, 14} rejected.
    static constexpr int kBadRcos[6] = {-1, 0, 2, 3, 12, 14};
    const std::uint8_t sample_hand[kTileFaces] = {
        3, 1, 1, 1, 1, 1, 1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    for (int bad_rc : kBadRcos) {
        if (ws.prepare(dfa, bad_rc, full_avail, nullptr) || ws.has_valid_hand() ||
            dfa.accepts(sample_hand, bad_rc)) {
            std::fprintf(stderr, "FAIL[4A]: invalid rc_o=%d was not rejected\n", bad_rc);
            return false;
        }
    }

    // 5. Workspace reuse 13 -> 1, failed-after-valid prepare(), and recovery to rc_o=7.
    UnifiedTenpaiDfaWorkspace ws_reuse;
    if (!ws_reuse.prepare(dfa, 13, full_avail, nullptr) ||
        std::llround(ws_reuse.z_total_unscaled()) != 92371838LL ||
        std::llround(ws_reuse.z_kokushi_unscaled()) != 157LL) {
        std::fprintf(stderr, "FAIL[4A]: reuse initial rc_o=13 failed\n");
        return false;
    }
    if (!ws_reuse.prepare(dfa, 1, full_avail, nullptr) ||
        std::llround(ws_reuse.z_total_unscaled()) != 34LL || ws_reuse.z_kokushi_unscaled() != 0.0) {
        std::fprintf(stderr, "FAIL[4A]: reuse 13 -> 1 failed or leaked kokushi Z\n");
        return false;
    }
    double e_rc1[kTileFaces] = {};
    if (!ws_reuse.compute_face_marginals(e_rc1)) {
        std::fprintf(stderr, "FAIL[4A]: reuse rc_o=1 marginals failed\n");
        return false;
    }
    for (int t = 0; t < kTileFaces; ++t) {
        if (std::fabs(e_rc1[t] - (1.0 / 34.0)) > 1.0e-13) {
            std::fprintf(stderr, "FAIL[4A]: reuse rc_o=1 marginal[%d]=%.15f\n", t, e_rc1[t]);
            return false;
        }
    }
    double nan_odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        nan_odds[t] = 1.0;
    }
    nan_odds[0] = std::numeric_limits<double>::quiet_NaN();
    if (ws_reuse.prepare(dfa, 13, full_avail, nan_odds) || ws_reuse.has_valid_hand() ||
        ws_reuse.z_total_unscaled() != 0.0 || !std::isinf(ws_reuse.log_z_total())) {
        std::fprintf(stderr, "FAIL[4A]: failed-after-valid prepare left dirty state\n");
        return false;
    }
    std::uint8_t h_tmp[kTileFaces] = {};
    if (ws_reuse.sample(dfa, rng, h_tmp, nullptr) ||
        !std::isinf(ws_reuse.eval_log_q(dfa, sample_hand)) ||
        ws_reuse.compute_face_marginals(e_rc1)) {
        std::fprintf(stderr, "FAIL[4A]: failed-after-valid allowed sample/eval/marginals\n");
        return false;
    }
    if (!ws_reuse.prepare(dfa, 7, full_avail, nullptr) ||
        !ws_reuse.sample(dfa, rng, h_tmp, nullptr)) {
        std::fprintf(stderr, "FAIL[4A]: reuse recovery to rc_o=7 failed\n");
        return false;
    }

    // 6. eval_log_q returning -inf on c > avail, c > 4, odds == 0, wrong sum, non-tenpai.
    std::uint8_t av_guard[kTileFaces];
    double odds_guard[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        av_guard[t] = 4U;
        odds_guard[t] = 1.0;
    }
    av_guard[0] = 2U;
    odds_guard[1] = 0.0;
    if (!ws.prepare(dfa, 13, av_guard, odds_guard)) {
        std::fprintf(stderr, "FAIL[4A]: guard prepare failed\n");
        return false;
    }
    const std::uint8_t h_gt_avail[kTileFaces] = {
        3, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_gt_4[kTileFaces] = {
        0, 0, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_zero_odds[kTileFaces] = {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_bad_sum[kTileFaces] = {
        2, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0,
    };
    const std::uint8_t h_non_tenpai[kTileFaces] = {
        1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0,
        1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    auto is_neg_inf = [](double v) noexcept {
        return std::isinf(v) && v < 0.0;
    };
    if (!is_neg_inf(ws.eval_log_q(dfa, h_gt_avail)) || !is_neg_inf(ws.eval_log_q(dfa, h_gt_4)) ||
        !is_neg_inf(ws.eval_log_q(dfa, h_zero_odds)) ||
        !is_neg_inf(ws.eval_log_q(dfa, h_bad_sum)) ||
        !is_neg_inf(ws.eval_log_q(dfa, h_non_tenpai))) {
        std::fprintf(stderr, "FAIL[4A]: eval_log_q must return -inf on illegal/zero-odds hands\n");
        return false;
    }

    std::printf(
        "PASS[4A]: all 6 Wave-29A stress cases passed (1e-12 diff=%.2e, 1e-35 diff=%.2e, "
        "dead_koku diff=%.2e, dead_ext diff=%.2e, dead_std diff=%.2e)\n",
        diff_1e12,
        diff_1e35,
        diff_dead_koku,
        diff_dead_koku_ext,
        diff_dead_std
    );
    return true;
}

bool verify_marginals_and_grad_case(
    const char* name,
    const UnifiedTenpaiAutomaton& dfa,
    const mahcu::Tables& tb,
    int rc_o,
    const std::uint8_t avail[kTileFaces],
    const double odds[kTileFaces],
    bool include_copy_mult,
    std::uint64_t& rng
) {
    // 1. Exact brute-force enumeration ground truth.
    EnumContext ctx;
    ctx.dfa = &dfa;
    ctx.tb = &tb;
    ctx.rc_o = rc_o;
    ctx.avail = avail;
    ctx.odds = odds;
    for (int t = 0; t < kTileFaces; ++t) {
        if (avail[t] > 0U && odds[t] > 0.0) {
            ctx.active_faces[ctx.n_active++] = t;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(avail[ctx.active_faces[i]]);
    }
    enumerate_rec(ctx, 0, rc_o, 1.0);
    if (ctx.fp != 0 || ctx.fn != 0 || ctx.tenpai_hands.empty()) {
        std::fprintf(stderr, "FAIL[4B/%s]: enumeration error\n", name);
        return false;
    }

    double brute_z = 0.0;
    double brute_e[kTileFaces] = {};
    for (const BruteHand& bh : ctx.tenpai_hands) {
        double w = bh.boltz_w;
        if (include_copy_mult) {
            for (int t = 0; t < kTileFaces; ++t) {
                const std::uint8_t c = bh.key.h[static_cast<std::size_t>(t)];
                if (c > 0U) {
                    const std::uint8_t a = (avail[t] > 4U) ? 4U : avail[t];
                    w *= hydra3::v8_dfa::detail::kBinom[a][c];
                }
            }
        }
        brute_z += w;
        for (int t = 0; t < kTileFaces; ++t) {
            brute_e[t] += w * static_cast<double>(bh.key.h[static_cast<std::size_t>(t)]);
        }
    }
    for (int t = 0; t < kTileFaces; ++t) {
        brute_e[t] /= brute_z;
    }

    UnifiedTenpaiDfaWorkspace ws;
    if (!ws.prepare(dfa, rc_o, avail, odds, include_copy_mult)) {
        std::fprintf(stderr, "FAIL[4B/%s/m=%d]: prepare failed\n", name, include_copy_mult ? 1 : 0);
        return false;
    }
    const double log_z_err = std::fabs(ws.log_z_total() - std::log(brute_z));
    if (log_z_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: log_z_err=%.3e\n",
            name,
            include_copy_mult ? 1 : 0,
            log_z_err
        );
        return false;
    }

    // Verify sample log_q_fb == eval_log_q under both mult=false and mult=true.
    for (int s = 0; s < 50; ++s) {
        std::uint8_t h34[kTileFaces] = {};
        double lq_fb = 0.0;
        if (!ws.sample(dfa, rng, h34, &lq_fb) ||
            std::fabs(lq_fb - ws.eval_log_q(dfa, h34)) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[4B/%s/m=%d]: sample log_q mismatch\n",
                name,
                include_copy_mult ? 1 : 0
            );
            return false;
        }
    }

    // 2. Exact forward-backward marginals vs brute force + sum == rc_o.
    double e_cnt[kTileFaces] = {};
    double e_cnt_dfa[kTileFaces] = {};
    if (!ws.compute_face_marginals(e_cnt) || !ws.compute_face_marginals(dfa, e_cnt_dfa)) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: compute_face_marginals failed\n",
            name,
            include_copy_mult ? 1 : 0
        );
        return false;
    }
    double max_bf_err = 0.0;
    double sum_e = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const double cap = static_cast<double>(std::min<int>(avail[t], 4));
        if (e_cnt[t] < 0.0 || e_cnt[t] > cap + 1.0e-12 || e_cnt[t] != e_cnt_dfa[t]) {
            std::fprintf(
                stderr,
                "FAIL[4B/%s/m=%d]: bounds/overload mismatch t=%d\n",
                name,
                include_copy_mult ? 1 : 0,
                t
            );
            return false;
        }
        sum_e += e_cnt[t];
        const double err = std::fabs(e_cnt[t] - brute_e[t]);
        if (err > max_bf_err) {
            max_bf_err = err;
        }
    }
    const double sum_err = std::fabs(sum_e - static_cast<double>(rc_o));
    if (max_bf_err > 1.0e-12 || sum_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: max_bf_err=%.3e sum_err=%.3e\n",
            name,
            include_copy_mult ? 1 : 0,
            max_bf_err,
            sum_err
        );
        return false;
    }

    // 3. Central finite-difference derivative check across all 34 faces.
    constexpr double kEps = 1.0e-5;
    double max_fd_err = 0.0;
    UnifiedTenpaiDfaWorkspace ws_fd;
    for (int t = 0; t < kTileFaces; ++t) {
        if (avail[t] == 0U || odds[t] <= 0.0) {
            if (e_cnt[t] != 0.0) {
                std::fprintf(
                    stderr,
                    "FAIL[4B/%s/m=%d]: inactive face %d marginal=%.3e\n",
                    name,
                    include_copy_mult ? 1 : 0,
                    t,
                    e_cnt[t]
                );
                return false;
            }
            continue;
        }
        double odds_p[kTileFaces];
        double odds_m[kTileFaces];
        std::memcpy(odds_p, odds, sizeof(odds_p));
        std::memcpy(odds_m, odds, sizeof(odds_m));
        odds_p[t] = odds[t] * std::exp(kEps);
        odds_m[t] = odds[t] * std::exp(-kEps);
        if (!ws_fd.prepare(dfa, rc_o, avail, odds_p, include_copy_mult)) {
            std::fprintf(stderr, "FAIL[4B/%s]: FD+ prepare failed\n", name);
            return false;
        }
        const double lz_p = ws_fd.log_z_total();
        if (!ws_fd.prepare(dfa, rc_o, avail, odds_m, include_copy_mult)) {
            std::fprintf(stderr, "FAIL[4B/%s]: FD- prepare failed\n", name);
            return false;
        }
        const double lz_m = ws_fd.log_z_total();
        const double fd = (lz_p - lz_m) / (2.0 * kEps);
        const double err = std::fabs(e_cnt[t] - fd);
        if (err > max_fd_err) {
            max_fd_err = err;
        }
    }
    if (max_fd_err > 1.0e-8) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: max_fd_err=%.3e\n",
            name,
            include_copy_mult ? 1 : 0,
            max_fd_err
        );
        return false;
    }

    // 4. 10-step damped-Newton structured NLL fit L(theta) = log Z(theta) - <theta, P>.
    const int n_act = ctx.n_active;
    if (n_act > 16) {
        std::fprintf(stderr, "FAIL[4B/%s]: unexpected n_act=%d\n", name, n_act);
        return false;
    }
    double theta_star[kTileFaces] = {};
    double odds_star[kTileFaces] = {};
    for (int i = 0; i < n_act; ++i) {
        const int f = ctx.active_faces[i];
        const double frac =
            (n_act > 1) ? (static_cast<double>(i) / static_cast<double>(n_act - 1)) : 0.0;
        theta_star[f] = -0.8 + 1.6 * frac;
        odds_star[f] = std::exp(theta_star[f]);
    }
    UnifiedTenpaiDfaWorkspace ws_opt;
    if (!ws_opt.prepare(dfa, rc_o, avail, odds_star, include_copy_mult)) {
        std::fprintf(stderr, "FAIL[4B/%s]: target prepare failed\n", name);
        return false;
    }
    double target_p[kTileFaces] = {};
    if (!ws_opt.compute_face_marginals(target_p)) {
        std::fprintf(stderr, "FAIL[4B/%s]: target marginals failed\n", name);
        return false;
    }

    auto eval_nll = [&](const double th[kTileFaces], double& out_loss, double out_e[kTileFaces]) {
        double od[kTileFaces] = {};
        for (int i = 0; i < n_act; ++i) {
            const int f = ctx.active_faces[i];
            od[f] = std::exp(th[f]);
        }
        if (!ws_opt.prepare(dfa, rc_o, avail, od, include_copy_mult) ||
            !ws_opt.compute_face_marginals(out_e)) {
            return false;
        }
        double dot_tp = 0.0;
        for (int i = 0; i < n_act; ++i) {
            const int f = ctx.active_faces[i];
            dot_tp += th[f] * target_p[f];
        }
        out_loss = ws_opt.log_z_total() - dot_tp;
        return std::isfinite(out_loss);
    };

    double theta[kTileFaces] = {};
    double loss = 0.0;
    double cur_e[kTileFaces] = {};
    if (!eval_nll(theta, loss, cur_e)) {
        std::fprintf(stderr, "FAIL[4B/%s]: init eval_nll failed\n", name);
        return false;
    }
    const double init_loss = loss;
    double final_err = 0.0;
    int steps_taken = 0;
    constexpr double kHessEps = 1.0e-5;

    for (int step = 0; step < 10; ++step) {
        double g[16] = {};
        double neg_g[16] = {};
        double g_norm2 = 0.0;
        double max_g = 0.0;
        for (int i = 0; i < n_act; ++i) {
            const int f = ctx.active_faces[i];
            g[i] = cur_e[f] - target_p[f];
            neg_g[i] = -g[i];
            g_norm2 += g[i] * g[i];
            const double ag = std::fabs(g[i]);
            if (ag > max_g) {
                max_g = ag;
            }
        }
        final_err = max_g;
        if (max_g < 1.0e-12) {
            break;
        }

        double hess[16][16] = {};
        for (int j = 0; j < n_act; ++j) {
            const int fj = ctx.active_faces[j];
            const double saved = theta[fj];
            double e_p[kTileFaces] = {};
            double e_m[kTileFaces] = {};
            double dummy_l = 0.0;
            theta[fj] = saved + kHessEps;
            const bool ok_p = eval_nll(theta, dummy_l, e_p);
            theta[fj] = saved - kHessEps;
            const bool ok_m = eval_nll(theta, dummy_l, e_m);
            theta[fj] = saved;
            if (!ok_p || !ok_m) {
                std::fprintf(stderr, "FAIL[4B/%s]: Hessian FD failed\n", name);
                return false;
            }
            for (int i = 0; i < n_act; ++i) {
                const int fi = ctx.active_faces[i];
                hess[i][j] = (e_p[fi] - e_m[fi]) / (2.0 * kHessEps);
            }
        }
        const double lam = std::max(1.0e-6, 1.0e-2 * std::sqrt(g_norm2));
        for (int i = 0; i < n_act; ++i) {
            for (int j = i + 1; j < n_act; ++j) {
                const double sym = 0.5 * (hess[i][j] + hess[j][i]);
                hess[i][j] = sym;
                hess[j][i] = sym;
            }
            hess[i][i] += lam;
        }

        double dx[16] = {};
        double slope = 0.0;
        if (solve_linear_system(n_act, hess, neg_g, dx)) {
            for (int i = 0; i < n_act; ++i) {
                slope += g[i] * dx[i];
            }
        }
        if (!std::isfinite(slope) || slope >= 0.0) {
            for (int i = 0; i < n_act; ++i) {
                dx[i] = neg_g[i];
            }
            slope = -g_norm2;
        }

        double alpha = 1.0;
        double next_loss = loss;
        double next_e[kTileFaces] = {};
        double next_theta[kTileFaces] = {};
        bool accepted = false;
        for (int ls = 0; ls < 24; ++ls) {
            std::memset(next_theta, 0, sizeof(next_theta));
            double mean_th = 0.0;
            for (int i = 0; i < n_act; ++i) {
                const int f = ctx.active_faces[i];
                next_theta[f] = theta[f] + alpha * dx[i];
                mean_th += next_theta[f];
            }
            mean_th /= static_cast<double>(n_act);
            for (int i = 0; i < n_act; ++i) {
                next_theta[ctx.active_faces[i]] -= mean_th;
            }
            if (eval_nll(next_theta, next_loss, next_e)) {
                double next_max_g = 0.0;
                for (int i = 0; i < n_act; ++i) {
                    const int f = ctx.active_faces[i];
                    const double ag = std::fabs(next_e[f] - target_p[f]);
                    if (ag > next_max_g) {
                        next_max_g = ag;
                    }
                }
                const bool armijo_ok = (next_loss <= loss + 1.0e-4 * alpha * slope);
                const bool polish_ok = (next_loss <= loss + 1.0e-12) && (next_max_g < 0.5 * max_g);
                if (armijo_ok || polish_ok) {
                    accepted = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if (!accepted || next_loss > loss + 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[4B/%s/m=%d]: Newton line search failed at step=%d (loss=%.12f next=%.12f)\n",
                name,
                include_copy_mult ? 1 : 0,
                step,
                loss,
                next_loss
            );
            return false;
        }
        std::memcpy(theta, next_theta, sizeof(theta));
        std::memcpy(cur_e, next_e, sizeof(cur_e));
        loss = next_loss;
        ++steps_taken;
    }

    final_err = 0.0;
    for (int t = 0; t < kTileFaces; ++t) {
        const double err = std::fabs(cur_e[t] - target_p[t]);
        if (err > final_err) {
            final_err = err;
        }
    }
    if (!(loss < init_loss) || final_err > 1.0e-8) {
        std::fprintf(
            stderr,
            "FAIL[4B/%s/m=%d]: NLL fit did not converge (init=%.9f final=%.9f max_err=%.3e)\n",
            name,
            include_copy_mult ? 1 : 0,
            init_loss,
            loss,
            final_err
        );
        return false;
    }

    std::printf(
        "PASS[4B/%s/m=%d]: bf_err=%.2e sum_err=%.2e fd_err=%.2e NLL=%.6f->%.6f "
        "(%d steps, fit_err=%.2e)\n",
        name,
        include_copy_mult ? 1 : 0,
        max_bf_err,
        sum_err,
        max_fd_err,
        init_loss,
        loss,
        steps_taken,
        final_err
    );
    return true;
}

bool test_4_stress_and_exact_marginals(const UnifiedTenpaiAutomaton& dfa, const mahcu::Tables& tb) {
    if (!test_4a_wave29a_stress_cases(dfa, tb)) {
        return false;
    }

    std::uint64_t rng = 0x517CC1B727220A95ULL;
    double odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        odds[t] = 0.35 + 2.65 * uniform_unit(rng);
    }

    std::uint8_t av_a[kTileFaces] = {};
    av_a[0] = 2U;
    av_a[1] = 2U;
    av_a[2] = 2U;
    av_a[12] = 2U;
    av_a[13] = 2U;
    av_a[14] = 2U;
    av_a[24] = 2U;
    av_a[25] = 2U;
    av_a[26] = 2U;
    av_a[27] = 2U;
    av_a[28] = 2U;

    std::uint8_t av_b[kTileFaces] = {};
    av_b[0] = 3U;
    av_b[1] = 2U;
    av_b[2] = 2U;
    av_b[3] = 2U;
    av_b[4] = 2U;
    av_b[5] = 2U;
    av_b[6] = 1U;
    av_b[7] = 2U;
    av_b[8] = 3U;

    std::uint8_t av_c[kTileFaces] = {};
    for (int f : kOrphanFaces) {
        av_c[f] = 1U;
    }
    av_c[0] = 2U;
    av_c[17] = 2U;
    av_c[33] = 2U;

    std::uint8_t av_d[kTileFaces] = {};
    av_d[0] = 2U;
    av_d[1] = 2U;
    av_d[2] = 2U;
    av_d[3] = 2U;
    av_d[4] = 2U;
    av_d[27] = 2U;
    av_d[28] = 2U;
    av_d[29] = 2U;

    for (int mult = 0; mult < 2; ++mult) {
        const bool cm = (mult == 1);
        if (!verify_marginals_and_grad_case(
                "2A_ryanpeikou_chii_std",
                dfa,
                tb,
                13,
                av_a,
                odds,
                cm,
                rng
            ) ||
            !verify_marginals_and_grad_case(
                "2B_chuuren9_multiwait",
                dfa,
                tb,
                13,
                av_b,
                odds,
                cm,
                rng
            ) ||
            !verify_marginals_and_grad_case(
                "2C_kokushi_13w_1w",
                dfa,
                tb,
                13,
                av_c,
                odds,
                cm,
                rng
            ) ||
            !verify_marginals_and_grad_case(
                "2D_open_rc7_honors",
                dfa,
                tb,
                7,
                av_d,
                odds,
                cm,
                rng
            )) {
            return false;
        }
    }

    // Benchmark compute_face_marginals latency in us.
    using Clock = std::chrono::steady_clock;
    std::uint8_t bench_av[kTileFaces];
    double bench_odds[kTileFaces];
    for (int t = 0; t < kTileFaces; ++t) {
        bench_av[t] = static_cast<std::uint8_t>(2U + (splitmix64_next(rng) % 3U));
        bench_odds[t] = std::exp((uniform_unit(rng) - 0.5) * 3.0);
    }

    UnifiedTenpaiDfaWorkspace ws_bench;
    constexpr int kBenchIters = 1000;
    static constexpr int kBenchRcos[2] = {13, 7};
    volatile double bench_sink = 0.0;
    for (int ri = 0; ri < 2; ++ri) {
        const int rc_o = kBenchRcos[ri];
        if (!ws_bench.prepare(dfa, rc_o, bench_av, bench_odds, true)) {
            std::fprintf(stderr, "FAIL[4C]: bench prepare failed for rc_o=%d\n", rc_o);
            return false;
        }
        double e_out[kTileFaces] = {};
        const auto m0 = Clock::now();
        for (int it = 0; it < kBenchIters; ++it) {
            if (!ws_bench.compute_face_marginals(e_out)) {
                std::fprintf(stderr, "FAIL[4C]: bench marginals failed\n");
                return false;
            }
            bench_sink += e_out[it % kTileFaces];
        }
        const auto m1 = Clock::now();
        const double marg_us =
            std::chrono::duration<double, std::micro>(m1 - m0).count() / kBenchIters;
        double sum_e = 0.0;
        for (int t = 0; t < kTileFaces; ++t) {
            sum_e += e_out[t];
        }
        if (std::fabs(sum_e - static_cast<double>(rc_o)) > 1.0e-12 ||
            !std::isfinite(static_cast<double>(bench_sink))) {
            std::fprintf(stderr, "FAIL[4C]: bench marginal sum mismatch\n");
            return false;
        }
        std::printf(
            "BENCH[4C]: rc_o=%2d | compute_face_marginals=%.2f us (sum=%.12f)\n",
            rc_o,
            marg_us,
            sum_e
        );
    }
    return true;
}

std::string resolve_tables_dir(int argc, char** argv) {
    if (argc > 1) {
        return argv[1];
    }
    if (std::filesystem::exists("mahcu/assets/hand_cache.bin")) {
        return "mahcu/assets";
    }
    if (std::filesystem::exists("../../mahcu/assets/hand_cache.bin")) {
        return "../../mahcu/assets";
    }
    return "mahcu/assets";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string tables_dir = resolve_tables_dir(argc, argv);
    mahcu::TableSet tset;
    std::string err;
    if (!mahcu::load_tables(tables_dir, tset, err)) {
        std::fprintf(stderr, "FAIL: load_tables(%s): %s\n", tables_dir.c_str(), err.c_str());
        return 1;
    }

    const UnifiedTenpaiAutomaton& dfa = UnifiedTenpaiAutomaton::global();
    if (!test_1_language_and_sampling(dfa, tset.view) ||
        !test_2_exhaustive_partition_and_law(dfa, tset.view) || !test_3_speed_and_memory_budget() ||
        !test_4_stress_and_exact_marginals(dfa, tset.view)) {
        return 1;
    }
    std::printf("ALL UNIFIED TENPAI DFA HOST TESTS PASSED\n");
    return 0;
}
