// Standalone host verification & benchmark suite for the Exact Structured Joint 3-Seat
// DFA Sampler, Blocked Hand-vs-Wall Gibbs, Exact Global Rejection, Independent MH,
// Maximum Pseudolikelihood Gradient, and Marked-Completion Genbutsu Exclusion Automaton
// (hydra3_tpu/cpp/v8_joint_dfa_sampler.hpp), matching Theorems 71-74 in
// experiments/lean/HydraProofs/V8JointDfaExact.lean:
//   Test 1: Exact brute-force 3-seat joint distribution parity (all-tenpai, mixed
//           tenpai+unconstrained bag, genbutsu-constrained tenpai, and sequential dead-end
//           tables): verifies gamma(H)/q_seq(H) == Z0(c)*Z1(r1)*Z2(r2) (< 1e-12), exact
//           importance-weighted Z_joint & marginals (< 1e-12), and 50,000-sample empirical
//           TV (< 0.015) for Global Rejection, Independent MH, Blocked Gibbs, and Hybrid.
//   Test 2: Exact Maximum Pseudolikelihood (L_PL) gradient parity against central finite
//           differences (< 1e-9) across all-tenpai, mixed, and genbutsu tables, plus 10-step
//           monotone gradient descent on a conserved 3-seat 13-tile/open-hand table.
//   Test 3: Marked-Completion exact genbutsu exclusion automaton LUT size census (universal
//           10-symbol & fixed-mask vs 22.09 KiB base DFA), tricky multi-wait furiten &
//           Ryanpeikou/Chiitoi/Kokushi edge cases, exhaustive supply enumeration (0 FP / 0 FN,
//           exact marginals < 1e-12), and 2,000 random non-furiten samples.
//   Test 4: Realistic 13-tile / open-hand 3-seat Mahjong benchmark (us/world sequential
//           sampling, naive vs tightened rejection acceptance, Independent MH acceptance &
//           us/step, 1-sweep Blocked Gibbs timing, and L_PL gradient timing).
//   Test 5: Report #5 exact scarcity-price identity Z(r - e_f)/Z(r) == 1 - mu_f(r)/r_f
//           (< 1e-13), tilted brute-force ratio identity (< 1e-12), certified max-sum
//           deletion-budget envelope dominance (including Kokushi & extreme-theta log
//           fallback), and 150,000-sample empirical TV (< 0.015) for scarcity rejection,
//           scarcity IMH, and one-shot predicate-filtered Gibbs.
//   Test 6: Report #5 29.30 KiB 4+5 half-suit meet-in-the-middle exact genbutsu witness
//           exhaustive parity vs brute_wait_mask & MarkedGenbutsuAutomaton (8 tricky cases,
//           4 exhaustive supplies, 5,000 random hands & genbutsu masks, 0 FP / 0 FN, ns/hand).
//   Test 7: Report #5 head-to-head real-Mahjong benchmark across 4 regimes (untiled vs
//           scarcity-tilted IMH, certified rejection, Schedule B/C IMH + one-shot filtered
//           Gibbs, ESS/ms, and certified Mengersen-Tweedie TV bounds).

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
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
#include "v8_joint_dfa_sampler.hpp"

namespace {

using hydra3::v8_dfa::UnifiedTenpaiAutomaton;
using hydra3::v8_dfa::detail::splitmix64_next;
using hydra3::v8_dfa::detail::uniform_unit;
using hydra3::v8_joint_dfa::HalfSuitGenbutsuWitness;
using hydra3::v8_joint_dfa::JointDfaWorkspace;
using hydra3::v8_joint_dfa::JointTableSpec;
using hydra3::v8_joint_dfa::JointWorldSample;
using hydra3::v8_joint_dfa::kOpponents;
using hydra3::v8_joint_dfa::kTileFaces;
using hydra3::v8_joint_dfa::MarkedGenbutsuAutomaton;
using hydra3::v8_joint_dfa::MarkedGenbutsuWorkspace;
using hydra3::v8_joint_dfa::MarkedSuitDfaCensus;
using hydra3::v8_joint_dfa::PseudolikelihoodResult;
using hydra3::v8_joint_dfa::RejectionSampleResult;
using hydra3::v8_joint_dfa::ScarcityPlan;
using hydra3::v8_joint_dfa::SeatModelWorkspace;
using hydra3::v8_joint_dfa::SeatSpec;
using hydra3::v8_joint_dfa::u16;
using hydra3::v8_joint_dfa::u32;
using hydra3::v8_joint_dfa::u64;
using hydra3::v8_joint_dfa::u8;

struct WorldKey {
    std::array<std::array<u8, kTileFaces>, kOpponents> hands{};

    bool operator==(const WorldKey& o) const noexcept {
        return hands == o.hands;
    }
};

struct WorldKeyHash {
    std::size_t operator()(const WorldKey& k) const noexcept {
        u64 x = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < kOpponents; ++i) {
            for (int f = 0; f < kTileFaces; ++f) {
                const u8 c = k.hands[static_cast<std::size_t>(i)][static_cast<std::size_t>(f)];
                if (c != 0U) {
                    const u64 tag = (static_cast<u64>(i) << 10U) | (static_cast<u64>(f) << 3U) | c;
                    x ^= tag + 0x9E3779B97F4A7C15ULL + (x << 6U) + (x >> 2U);
                }
            }
        }
        return static_cast<std::size_t>(x);
    }
};

struct BruteWorld {
    WorldKey key{};
    std::array<u8, kTileFaces> wall{};
    double log_gamma = 0.0;
    double gamma = 0.0;
    double exact_p = 0.0;
};

u64 kokushi_wait_mask(const u8 h34[kTileFaces]) noexcept {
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
    for (int f : hydra3::v8_dfa::kOrphanFaces) {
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
        return hydra3::v8_joint_dfa::kOrphanBitMask;
    }
    return (pres == 12 && pairs == 1 && miss >= 0) ? (1ULL << static_cast<unsigned>(miss)) : 0ULL;
}

bool is_complete_std_14_or_open(const mahcu::Tables& tb, const u8 h34[kTileFaces]) noexcept {
    mahcu::i32 counts[mahcu::kTileTypes];
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        counts[t] = static_cast<mahcu::i32>(h34[t]);
        tot += counts[t];
    }
    if (tot < 2 || tot > 14 || (tot % 3) != 2) {
        return false;
    }
    mahcu::i32 codes[3] = {};
    mahcu::i32 sums[3] = {};
    mahcu::hand_suit_codes(counts, codes, sums);
    bool comp[4] = {};
    int res[4] = {};
    for (int s = 0; s < 3; ++s) {
        const mahcu::u8 fl = mahcu::suit_shape_flags(tb, codes[s]);
        comp[s] = (fl & mahcu::kSuitComplete) != 0U;
        res[s] = sums[s] % 3;
    }
    int h_pairs = 0;
    bool h_ok = true;
    int h_sum = 0;
    for (int h = 0; h < 7; ++h) {
        const int c = counts[27 + h];
        h_sum += c;
        if (c == 1 || c == 4) {
            h_ok = false;
        } else if (c == 2) {
            ++h_pairs;
        }
    }
    comp[3] = h_ok && (h_pairs <= 1);
    res[3] = h_sum % 3;

    int pair_groups = 0;
    for (int g = 0; g < 4; ++g) {
        if (!comp[g]) {
            return false;
        }
        if (res[g] == 2) {
            ++pair_groups;
        } else if (res[g] != 0) {
            return false;
        }
    }
    return pair_groups == 1;
}

bool is_complete_chii_14(const u8 h34[kTileFaces]) noexcept {
    int pairs = 0;
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const int c = static_cast<int>(h34[t]);
        tot += c;
        if (c == 2) {
            ++pairs;
        } else if (c != 0) {
            return false;
        }
    }
    return tot == 14 && pairs == 7;
}

bool is_complete_koku_14(const u8 h34[kTileFaces]) noexcept {
    int pairs = 0;
    int pres = 0;
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        const int c = static_cast<int>(h34[t]);
        tot += c;
        if (!hydra3::v8_dfa::detail::is_orphan_face(t)) {
            if (c != 0) {
                return false;
            }
            continue;
        }
        if (c == 0 || c > 2) {
            return false;
        }
        ++pres;
        if (c == 2) {
            ++pairs;
        }
    }
    return tot == 14 && pres == 13 && pairs == 1;
}

u64 brute_wait_mask(
    const mahcu::Tables& tb,
    const u8 h34[kTileFaces],
    int rc_o,
    bool allow_chiitoi = true,
    bool allow_kokushi = true
) noexcept {
    if (!hydra3::v8_dfa::detail::is_valid_rc_o(rc_o)) {
        return 0ULL;
    }
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        if (h34[t] > 4U) {
            return 0ULL;
        }
        tot += static_cast<int>(h34[t]);
    }
    if (tot != rc_o) {
        return 0ULL;
    }
    u8 h2[kTileFaces];
    std::memcpy(h2, h34, kTileFaces);
    u64 mask = 0ULL;
    for (int f = 0; f < kTileFaces; ++f) {
        if (h2[f] >= 4U) {
            continue;
        }
        ++h2[f];
        bool win = is_complete_std_14_or_open(tb, h2);
        if (!win && rc_o == 13 && allow_chiitoi) {
            win = is_complete_chii_14(h2);
        }
        if (!win && rc_o == 13 && allow_kokushi) {
            win = is_complete_koku_14(h2);
        }
        if (win) {
            mask |= (1ULL << static_cast<unsigned>(f));
        }
        --h2[f];
    }
    return mask;
}

u64 mahcu_swar_wait_mask(const mahcu::Tables& tb, const u8 h34[kTileFaces], int rc_o) noexcept {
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
    return (rc_o == 13) ? (cw | kokushi_wait_mask(h34)) : cw;
}

bool brute_seat_accepts(
    const mahcu::Tables& tb,
    const SeatSpec& spec,
    const u8 h34[kTileFaces]
) noexcept {
    int tot = 0;
    for (int t = 0; t < kTileFaces; ++t) {
        if (h34[t] > 4U) {
            return false;
        }
        if (h34[t] > 0U && !std::isfinite(spec.theta[static_cast<std::size_t>(t)])) {
            return false;
        }
        tot += static_cast<int>(h34[t]);
    }
    if (tot != spec.rc_o) {
        return false;
    }
    if (!spec.tenpai_required) {
        return true;
    }
    const u64 wm = brute_wait_mask(tb, h34, spec.rc_o, spec.allow_chiitoi, spec.allow_kokushi);
    return (wm != 0ULL) && ((wm & spec.genbutsu_mask) == 0ULL);
}

struct SingleSeatEnumCtx {
    const mahcu::Tables* tb = nullptr;
    const SeatSpec* spec = nullptr;
    const u8* supply = nullptr;
    int active_faces[kTileFaces] = {};
    int suffix_cap[kTileFaces + 1] = {};
    int n_active = 0;
    std::array<u8, kTileFaces> cur{};
    std::vector<std::array<u8, kTileFaces>> hands;
};

void enum_single_seat_rec(SingleSeatEnumCtx& ctx, int idx, int rem) {
    if (rem == 0) {
        if (brute_seat_accepts(*ctx.tb, *ctx.spec, ctx.cur.data())) {
            ctx.hands.push_back(ctx.cur);
        }
        return;
    }
    if (idx == ctx.n_active || rem > ctx.suffix_cap[idx]) {
        return;
    }
    const int face = ctx.active_faces[idx];
    const auto fi = static_cast<std::size_t>(face);
    const int max_c = std::min(static_cast<int>(ctx.supply[face]), rem);
    for (int c = 0; c <= max_c; ++c) {
        if (rem - c <= ctx.suffix_cap[idx + 1]) {
            ctx.cur[fi] = static_cast<u8>(c);
            enum_single_seat_rec(ctx, idx + 1, rem - c);
        }
    }
    ctx.cur[fi] = 0U;
}

std::vector<std::array<u8, kTileFaces>> enumerate_valid_hands(
    const mahcu::Tables& tb,
    const SeatSpec& spec,
    const u8 supply[kTileFaces]
) {
    SingleSeatEnumCtx ctx;
    ctx.tb = &tb;
    ctx.spec = &spec;
    ctx.supply = supply;
    for (int f = 0; f < kTileFaces; ++f) {
        if (supply[f] > 0U && std::isfinite(spec.theta[static_cast<std::size_t>(f)])) {
            ctx.active_faces[ctx.n_active++] = f;
        }
    }
    ctx.suffix_cap[ctx.n_active] = 0;
    for (int i = ctx.n_active - 1; i >= 0; --i) {
        ctx.suffix_cap[i] = ctx.suffix_cap[i + 1] + static_cast<int>(supply[ctx.active_faces[i]]);
    }
    enum_single_seat_rec(ctx, 0, spec.rc_o);
    return ctx.hands;
}

bool check_world_conserved(
    const JointTableSpec& spec,
    const JointWorldSample& sample,
    const mahcu::Tables& tb
) noexcept {
    if (!sample.valid) {
        return false;
    }
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        const int sum = static_cast<int>(sample.hands[0][fi]) +
            static_cast<int>(sample.hands[1][fi]) + static_cast<int>(sample.hands[2][fi]) +
            static_cast<int>(sample.wall[fi]);
        if (sum != static_cast<int>(spec.supply[fi])) {
            return false;
        }
    }
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        if (!brute_seat_accepts(tb, spec.seats[si], sample.hands[si].data())) {
            return false;
        }
    }
    return true;
}

bool run_joint_parity_case(
    const char* name,
    const mahcu::Tables& tb,
    const JointTableSpec& spec,
    bool test_gibbs_tv,
    bool expect_dead_ends,
    u64& rng
) {
    // 1. Brute-force enumerate all conserved 3-seat worlds.
    std::vector<BruteWorld> worlds;
    std::unordered_map<WorldKey, std::size_t, WorldKeyHash> world_to_idx;

    const auto h0_list = enumerate_valid_hands(tb, spec.seats[0], spec.supply.data());
    for (const auto& h0 : h0_list) {
        std::array<u8, kTileFaces> r1{};
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r1[fi] = static_cast<u8>(spec.supply[fi] - h0[fi]);
        }
        const auto h1_list = enumerate_valid_hands(tb, spec.seats[1], r1.data());
        for (const auto& h1 : h1_list) {
            std::array<u8, kTileFaces> r2{};
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                r2[fi] = static_cast<u8>(r1[fi] - h1[fi]);
            }
            const auto h2_list = enumerate_valid_hands(tb, spec.seats[2], r2.data());
            for (const auto& h2 : h2_list) {
                BruteWorld bw;
                bw.key.hands[0] = h0;
                bw.key.hands[1] = h1;
                bw.key.hands[2] = h2;
                double log_mult = 0.0;
                double log_pot = 0.0;
                for (int f = 0; f < kTileFaces; ++f) {
                    const auto fi = static_cast<std::size_t>(f);
                    const u8 c = spec.supply[fi];
                    const u8 w = static_cast<u8>(r2[fi] - h2[fi]);
                    bw.wall[fi] = w;
                    log_mult += hydra3::v8_joint_dfa::detail::kLogFact[c] -
                        hydra3::v8_joint_dfa::detail::kLogFact[w] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h0[fi]] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h1[fi]] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h2[fi]];
                    log_pot += static_cast<double>(h0[fi]) * spec.seats[0].theta[fi] +
                        static_cast<double>(h1[fi]) * spec.seats[1].theta[fi] +
                        static_cast<double>(h2[fi]) * spec.seats[2].theta[fi];
                }
                bw.log_gamma = log_mult + log_pot;
                bw.gamma = std::exp(bw.log_gamma);
                world_to_idx.emplace(bw.key, worlds.size());
                worlds.push_back(bw);
            }
        }
    }
    if (worlds.empty()) {
        std::fprintf(stderr, "FAIL[1/%s]: enumerated 0 valid worlds\n", name);
        return false;
    }

    double z_joint = 0.0;
    for (const BruteWorld& bw : worlds) {
        z_joint += bw.gamma;
    }
    double brute_marg[kOpponents][kTileFaces] = {};
    for (BruteWorld& bw : worlds) {
        bw.exact_p = bw.gamma / z_joint;
        for (int i = 0; i < kOpponents; ++i) {
            const auto si = static_cast<std::size_t>(i);
            for (int f = 0; f < kTileFaces; ++f) {
                brute_marg[i][f] +=
                    bw.exact_p * static_cast<double>(bw.key.hands[si][static_cast<std::size_t>(f)]);
            }
        }
    }

    // 2. Verify Thm 71 & Thm 73(a)-(c) identities on EVERY single legal world to < 1e-12.
    JointDfaWorkspace ws;
    if (!ws.seat(1).prepare(spec.seats[1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[1/%s]: upper-bound prepare failed\n", name);
        return false;
    }
    const double log_Z1_c = ws.seat(1).log_z_total();
    const double log_Z2_c = ws.seat(2).log_z_total();
    int total_supply = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        total_supply += static_cast<int>(spec.supply[static_cast<std::size_t>(f)]);
    }
    const double log_U1 = std::min(
        log_Z1_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[1],
            spec.supply,
            total_supply - spec.seats[0].rc_o
        )
    );
    const double log_U2 = std::min(
        log_Z2_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[2],
            spec.supply,
            total_supply - spec.seats[0].rc_o - spec.seats[1].rc_o
        )
    );

    double max_ratio_err = 0.0;
    double sum_is_w = 0.0;
    double is_marg[kOpponents][kTileFaces] = {};
    double sum_qa_tight = 0.0;
    std::vector<double> qa_tight(worlds.size(), 0.0);

    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const BruteWorld& bw = worlds[wi];
        const double lg = hydra3::v8_joint_dfa::eval_joint_log_target(spec, bw.key.hands);
        if (std::fabs(lg - bw.log_gamma) > 1.0e-12) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: eval_joint_log_target mismatch %.15f vs %.15f\n",
                name,
                lg,
                bw.log_gamma
            );
            return false;
        }
        JointWorldSample st{};
        if (!hydra3::v8_joint_dfa::eval_3seat_sequential_stats(spec, bw.key.hands, ws, st)) {
            std::fprintf(stderr, "FAIL[1/%s]: eval_3seat_sequential_stats failed\n", name);
            return false;
        }
        const double lhs = bw.log_gamma - st.log_q_seq;
        const double rhs = st.log_Z0_c + st.log_Z1_r1 + st.log_Z2_r2;
        const double err = std::fabs(lhs - rhs);
        if (err > max_ratio_err) {
            max_ratio_err = err;
        }
        if (std::fabs(st.log_weight - rhs) > 1.0e-13 ||
            std::fabs(st.log_R - (st.log_Z1_r1 + st.log_Z2_r2)) > 1.0e-13) {
            std::fprintf(stderr, "FAIL[1/%s]: log_weight/log_R consistency error\n", name);
            return false;
        }
        if (st.log_Z1_r1 > log_U1 + 1.0e-11 || st.log_Z2_r2 > log_U2 + 1.0e-11) {
            std::fprintf(
                stderr,
                "FAIL[1/%s]: upper bound violated Z1=%.9f U1=%.9f Z2=%.9f U2=%.9f\n",
                name,
                st.log_Z1_r1,
                log_U1,
                st.log_Z2_r2,
                log_U2
            );
            return false;
        }

        const double q_h = std::exp(st.log_q_seq);
        const double w_is = q_h * std::exp(st.log_weight);
        sum_is_w += w_is;
        for (int i = 0; i < kOpponents; ++i) {
            const auto si = static_cast<std::size_t>(i);
            for (int f = 0; f < kTileFaces; ++f) {
                is_marg[i][f] +=
                    w_is * static_cast<double>(bw.key.hands[si][static_cast<std::size_t>(f)]);
            }
        }
        const double a_tight = std::exp((st.log_Z1_r1 - log_U1) + (st.log_Z2_r2 - log_U2));
        qa_tight[wi] = q_h * a_tight;
        sum_qa_tight += qa_tight[wi];
    }

    const double is_z_rel_err = std::fabs(sum_is_w - z_joint) / z_joint;
    double max_is_marg_err = 0.0;
    for (int i = 0; i < kOpponents; ++i) {
        for (int f = 0; f < kTileFaces; ++f) {
            const double err = std::fabs((is_marg[i][f] / sum_is_w) - brute_marg[i][f]);
            if (err > max_is_marg_err) {
                max_is_marg_err = err;
            }
        }
    }
    double max_rej_exact_err = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double err = std::fabs((qa_tight[wi] / sum_qa_tight) - worlds[wi].exact_p);
        if (err > max_rej_exact_err) {
            max_rej_exact_err = err;
        }
    }
    if (max_ratio_err > 1.0e-12 || is_z_rel_err > 1.0e-12 || max_is_marg_err > 1.0e-12 ||
        max_rej_exact_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: exact identity errs ratio=%.3e z_rel=%.3e is_marg=%.3e rej_p=%.3e\n",
            name,
            max_ratio_err,
            is_z_rel_err,
            max_is_marg_err,
            max_rej_exact_err
        );
        return false;
    }

    // 3. Empirical TV checks @ 150,000 samples: Global Rejection, Independent MH, Blocked Gibbs.
    constexpr int kSamples = 150000;
    std::vector<u64> counts_rej(worlds.size(), 0ULL);
    u64 total_rej_attempts = 0ULL;
    u64 total_rej_deads = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        RejectionSampleResult rr{};
        if (!hydra3::v8_joint_dfa::sample_3seat_exact_rejection(
                spec,
                ws,
                rng,
                rr,
                100000ULL,
                true
            ) ||
            !check_world_conserved(spec, rr.sample, tb)) {
            std::fprintf(stderr, "FAIL[1/%s]: exact rejection failed at s=%d\n", name, s);
            return false;
        }
        total_rej_attempts += rr.attempts;
        total_rej_deads += rr.dead_ends;
        WorldKey wk;
        wk.hands = rr.sample.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: rejection produced unknown world\n", name);
            return false;
        }
        ++counts_rej[it->second];
    }
    if (expect_dead_ends && total_rej_deads == 0ULL) {
        std::fprintf(stderr, "FAIL[1/%s]: expected sequential dead ends > 0\n", name);
        return false;
    }

    double tv_rej = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_rej[wi]) / static_cast<double>(kSamples);
        tv_rej += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    // Independent MH chain (200 burn-in + 50,000 steps).
    JointWorldSample mh_state{};
    for (int init = 0; init < 1000 && !mh_state.valid; ++init) {
        hydra3::v8_joint_dfa::sample_3seat_sequential(spec, ws, rng, mh_state);
    }
    if (!check_world_conserved(spec, mh_state, tb)) {
        std::fprintf(stderr, "FAIL[1/%s]: MH init failed\n", name);
        return false;
    }
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, mh_state);
    }
    std::vector<u64> counts_mh(worlds.size(), 0ULL);
    u64 mh_accepts = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, mh_state)) {
            ++mh_accepts;
        }
        if (!check_world_conserved(spec, mh_state, tb)) {
            std::fprintf(stderr, "FAIL[1/%s]: MH conservation violated\n", name);
            return false;
        }
        WorldKey wk;
        wk.hands = mh_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: MH produced unknown world\n", name);
            return false;
        }
        ++counts_mh[it->second];
    }
    double tv_mh = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_mh[wi]) / static_cast<double>(kSamples);
        tv_mh += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    // Blocked Hand-vs-Wall Gibbs (or Hybrid Gibbs + IM on disconnected-support tables).
    JointWorldSample g_state = mh_state;
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::gibbs_sweep_hand_vs_wall(spec, ws, rng, g_state, true);
        if (!test_gibbs_tv) {
            hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, g_state);
        }
    }
    std::vector<u64> counts_gibbs(worlds.size(), 0ULL);
    for (int s = 0; s < kSamples; ++s) {
        if (!hydra3::v8_joint_dfa::gibbs_sweep_hand_vs_wall(spec, ws, rng, g_state, true) ||
            !check_world_conserved(spec, g_state, tb)) {
            std::fprintf(stderr, "FAIL[1/%s]: Gibbs conservation violated\n", name);
            return false;
        }
        if (!test_gibbs_tv) {
            hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, g_state);
        }
        WorldKey wk;
        wk.hands = g_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[1/%s]: Gibbs produced unknown world\n", name);
            return false;
        }
        ++counts_gibbs[it->second];
    }
    double tv_gibbs = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_gibbs[wi]) / static_cast<double>(kSamples);
        tv_gibbs += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    if (tv_rej >= 0.015 || tv_mh >= 0.015 || tv_gibbs >= 0.015) {
        std::fprintf(
            stderr,
            "FAIL[1/%s]: TV threshold (>=0.015) exceeded rej=%.5f mh=%.5f %s=%.5f\n",
            name,
            tv_rej,
            tv_mh,
            test_gibbs_tv ? "gibbs" : "hybrid",
            tv_gibbs
        );
        return false;
    }

    const double rej_acc_pct =
        100.0 * static_cast<double>(kSamples) / static_cast<double>(total_rej_attempts);
    const double mh_acc_pct =
        100.0 * static_cast<double>(mh_accepts) / static_cast<double>(kSamples);
    std::printf(
        "PASS[1/%s]: M=%zu worlds | ratio_err=%.2e is_marg_err=%.2e | "
        "TV(rej=%.5f acc=%.1f%% dead=%llu, mh=%.5f acc=%.1f%%, %s=%.5f)\n",
        name,
        worlds.size(),
        max_ratio_err,
        max_is_marg_err,
        tv_rej,
        rej_acc_pct,
        static_cast<unsigned long long>(total_rej_deads),
        tv_mh,
        mh_acc_pct,
        test_gibbs_tv ? "gibbs" : "hybrid",
        tv_gibbs
    );
    return true;
}

bool test_1_exact_bruteforce_joint_parity(const mahcu::Tables& tb) {
    u64 rng = 0x1A2B3C4D5E6F7788ULL;

    // Case 1A: All-tenpai conserved table (rc = 4T, 1T, 1T; wall = 3; M = 69).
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
    if (!run_joint_parity_case("1A_all_tenpai_411", tb, spec_a, true, false, rng)) {
        return false;
    }

    // Case 1B: Mixed tenpai + unconstrained bag (rc = 4T, 2U, 1U; wall = 2; M = 87).
    JointTableSpec spec_b = spec_a;
    spec_b.seats[1].rc_o = 2;
    spec_b.seats[1].tenpai_required = false;
    spec_b.seats[2].rc_o = 1;
    spec_b.seats[2].tenpai_required = false;
    if (!run_joint_parity_case("1B_mixed_tenpai_bag_421", tb, spec_b, true, false, rng)) {
        return false;
    }

    // Case 1C: Genbutsu-constrained tenpai seat 0 (G0={3m}) + tenpai seats 1,2 (M = 52).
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
    if (!run_joint_parity_case("1C_genbutsu_G3m_411", tb, spec_c, true, false, rng)) {
        return false;
    }

    // Case 1D: Sequential dead-end table (rc = 4T, 4T, 1T; M = 48; ~20% dead-ends).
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
    if (!run_joint_parity_case("1D_dead_ends_441", tb, spec_d, false, true, rng)) {
        return false;
    }
    return true;
}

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

bool bench_scenario(
    const char* name,
    const JointTableSpec& spec,
    int n_seq,
    int n_mh,
    int n_gibbs,
    int n_pl,
    u64& rng
) {
    using Clock = std::chrono::steady_clock;
    JointDfaWorkspace ws;

    // Precompute naive Z(c) and tightened min(Z(c), e_k) bounds for empirical acceptance rate.
    if (!ws.seat(1).prepare(spec.seats[1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[4/%s]: upper bound prepare failed\n", name);
        return false;
    }
    const double log_Z1_c = ws.seat(1).log_z_total();
    const double log_Z2_c = ws.seat(2).log_z_total();
    int tot_sup = 0;
    for (int f = 0; f < kTileFaces; ++f) {
        tot_sup += static_cast<int>(spec.supply[static_cast<std::size_t>(f)]);
    }
    const double log_U1 = std::min(
        log_Z1_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[1],
            spec.supply,
            tot_sup - spec.seats[0].rc_o
        )
    );
    const double log_U2 = std::min(
        log_Z2_c,
        hydra3::v8_joint_dfa::compute_esym_top_copies_log_bound(
            spec.seats[2],
            spec.supply,
            tot_sup - spec.seats[0].rc_o - spec.seats[1].rc_o
        )
    );

    // 1. Sequential 3-seat exact sampling + log_R benchmark + expected acceptance rates.
    double sum_acc_naive = 0.0;
    double sum_acc_tight = 0.0;
    int valid_seq = 0;
    JointWorldSample last_valid{};
    const auto t0 = Clock::now();
    for (int i = 0; i < n_seq; ++i) {
        JointWorldSample s{};
        if (hydra3::v8_joint_dfa::sample_3seat_sequential(spec, ws, rng, s)) {
            ++valid_seq;
            sum_acc_naive += std::exp((s.log_Z1_r1 - log_Z1_c) + (s.log_Z2_r2 - log_Z2_c));
            sum_acc_tight += std::exp((s.log_Z1_r1 - log_U1) + (s.log_Z2_r2 - log_U2));
            last_valid = s;
        }
    }
    const auto t1 = Clock::now();
    if (valid_seq == 0) {
        std::fprintf(stderr, "FAIL[4/%s]: 0 valid sequential samples\n", name);
        return false;
    }
    const double seq_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(n_seq);
    const double naive_acc_pct = 100.0 * sum_acc_naive / static_cast<double>(n_seq);
    const double tight_acc_pct = 100.0 * sum_acc_tight / static_cast<double>(n_seq);

    // 2. Independent MH benchmark.
    JointWorldSample mh_cur = last_valid;
    int mh_acc = 0;
    const auto m0 = Clock::now();
    for (int i = 0; i < n_mh; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, mh_cur)) {
            ++mh_acc;
        }
    }
    const auto m1 = Clock::now();
    const double mh_us =
        std::chrono::duration<double, std::micro>(m1 - m0).count() / static_cast<double>(n_mh);
    const double mh_acc_pct = 100.0 * static_cast<double>(mh_acc) / static_cast<double>(n_mh);

    // 3. 1-sweep Blocked Hand-vs-Wall Gibbs benchmark.
    JointWorldSample g_cur = last_valid;
    const auto g0 = Clock::now();
    for (int i = 0; i < n_gibbs; ++i) {
        if (!hydra3::v8_joint_dfa::gibbs_sweep_hand_vs_wall(spec, ws, rng, g_cur, false)) {
            std::fprintf(stderr, "FAIL[4/%s]: gibbs sweep failed\n", name);
            return false;
        }
    }
    const auto g1 = Clock::now();
    const double gibbs_us =
        std::chrono::duration<double, std::micro>(g1 - g0).count() / static_cast<double>(n_gibbs);

    // 4. Maximum Pseudolikelihood L_PL + gradient benchmark.
    PseudolikelihoodResult plr{};
    const auto p0 = Clock::now();
    for (int i = 0; i < n_pl; ++i) {
        if (!hydra3::v8_joint_dfa::eval_3seat_pseudolikelihood_grad(
                spec,
                last_valid.hands,
                ws,
                plr
            )) {
            std::fprintf(stderr, "FAIL[4/%s]: eval_3seat_pseudolikelihood_grad failed\n", name);
            return false;
        }
    }
    const auto p1 = Clock::now();
    const double pl_us =
        std::chrono::duration<double, std::micro>(p1 - p0).count() / static_cast<double>(n_pl);

    std::printf(
        "BENCH[4/%-22s]: seq=%.1f us/w | rej_acc naive=%.4f%% tight=%.4f%% | "
        "IM=%.1f us/step (acc=%.1f%%) | gibbs=%.1f us/sweep | L_PL=%.1f us\n",
        name,
        seq_us,
        naive_acc_pct,
        tight_acc_pct,
        mh_us,
        mh_acc_pct,
        gibbs_us,
        pl_us
    );
    return true;
}

bool test_4_realistic_mahjong_3seat_benchmark() {
    u64 rng = 0xCAFEBABE12345678ULL;
    // Realistic mid-game supply: ~76 unseen physical tiles across 34 faces (remaining wall ~37).
    JointTableSpec base;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        base.supply[fi] = static_cast<u8>(2U + (splitmix64_next(rng) % 2U));  // 2..3 copies
    }
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        base.seats[si].rc_o = 13;
        base.seats[si].tenpai_required = true;
        for (int f = 0; f < kTileFaces; ++f) {
            base.seats[si].theta[static_cast<std::size_t>(f)] = (uniform_unit(rng) - 0.5) * 1.4;
        }
    }

    if (!bench_scenario("3xTenpai_13_13_13", base, 200, 200, 200, 100, rng)) {
        return false;
    }

    JointTableSpec s_riichi = base;
    s_riichi.seats[1].tenpai_required = false;
    s_riichi.seats[2].tenpai_required = false;
    if (!bench_scenario("1xRiichi+2xBag_13", s_riichi, 400, 400, 400, 200, rng)) {
        return false;
    }

    JointTableSpec s_open = base;
    s_open.seats[0].rc_o = 13;
    s_open.seats[1].rc_o = 10;
    s_open.seats[2].rc_o = 7;
    if (!bench_scenario("OpenTenpai_13_10_7", s_open, 250, 250, 250, 120, rng)) {
        return false;
    }

    JointTableSpec s_gen = s_riichi;
    // 6 discarded genbutsu faces for Riichi seat 0: 1m, 3m, 6m, 2p, 5s, 1z.
    s_gen.seats[0].genbutsu_mask =
        (1ULL << 0U) | (1ULL << 2U) | (1ULL << 5U) | (1ULL << 10U) | (1ULL << 22U) | (1ULL << 27U);
    if (!bench_scenario("GenbutsuRiichi+2xBag", s_gen, 80, 80, 80, 40, rng)) {
        return false;
    }
    return true;
}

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

bool run_scarcity_bruteforce_case(
    const char* name,
    const mahcu::Tables& tb,
    const JointTableSpec& spec,
    const std::array<u8, kOpponents>& order,
    bool test_pure_oneshot_gibbs,
    u64& rng
) {
    // 1. Brute-force enumerate all conserved 3-seat worlds.
    std::vector<BruteWorld> worlds;
    std::unordered_map<WorldKey, std::size_t, WorldKeyHash> world_to_idx;

    const auto h0_list = enumerate_valid_hands(tb, spec.seats[0], spec.supply.data());
    for (const auto& h0 : h0_list) {
        std::array<u8, kTileFaces> r1{};
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            r1[fi] = static_cast<u8>(spec.supply[fi] - h0[fi]);
        }
        const auto h1_list = enumerate_valid_hands(tb, spec.seats[1], r1.data());
        for (const auto& h1 : h1_list) {
            std::array<u8, kTileFaces> r2{};
            for (int f = 0; f < kTileFaces; ++f) {
                const auto fi = static_cast<std::size_t>(f);
                r2[fi] = static_cast<u8>(r1[fi] - h1[fi]);
            }
            const auto h2_list = enumerate_valid_hands(tb, spec.seats[2], r2.data());
            for (const auto& h2 : h2_list) {
                BruteWorld bw;
                bw.key.hands[0] = h0;
                bw.key.hands[1] = h1;
                bw.key.hands[2] = h2;
                double log_mult = 0.0;
                double log_pot = 0.0;
                for (int f = 0; f < kTileFaces; ++f) {
                    const auto fi = static_cast<std::size_t>(f);
                    const u8 c = spec.supply[fi];
                    const u8 w = static_cast<u8>(r2[fi] - h2[fi]);
                    bw.wall[fi] = w;
                    log_mult += hydra3::v8_joint_dfa::detail::kLogFact[c] -
                        hydra3::v8_joint_dfa::detail::kLogFact[w] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h0[fi]] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h1[fi]] -
                        hydra3::v8_joint_dfa::detail::kLogFact[h2[fi]];
                    log_pot += static_cast<double>(h0[fi]) * spec.seats[0].theta[fi] +
                        static_cast<double>(h1[fi]) * spec.seats[1].theta[fi] +
                        static_cast<double>(h2[fi]) * spec.seats[2].theta[fi];
                }
                bw.log_gamma = log_mult + log_pot;
                bw.gamma = std::exp(bw.log_gamma);
                world_to_idx.emplace(bw.key, worlds.size());
                worlds.push_back(bw);
            }
        }
    }
    if (worlds.empty()) {
        std::fprintf(stderr, "FAIL[5/%s]: enumerated 0 valid worlds\n", name);
        return false;
    }
    double z_joint = 0.0;
    for (const BruteWorld& bw : worlds) {
        z_joint += bw.gamma;
    }
    for (BruteWorld& bw : worlds) {
        bw.exact_p = bw.gamma / z_joint;
    }

    // 2. Prepare ScarcityPlan with certified max-sum deletion-budget envelope.
    JointDfaWorkspace ws;
    ScarcityPlan plan;
    if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(spec, ws, plan, order, 0.05, true) ||
        !plan.valid || !plan.envelope_valid) {
        std::fprintf(stderr, "FAIL[5/%s]: prepare_scarcity_plan failed\n", name);
        return false;
    }

    // Compute untitled Z(c) acceptance rate for comparison.
    const auto u0 = static_cast<std::size_t>(order[0]);
    const auto u1 = static_cast<std::size_t>(order[1]);
    const auto u2 = static_cast<std::size_t>(order[2]);
    if (!ws.seat(0).prepare(spec.seats[u0], spec.supply.data(), true) ||
        !ws.seat(1).prepare(spec.seats[u1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[u2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[5/%s]: untitled prepare failed\n", name);
        return false;
    }
    const double untitled_denom =
        std::exp(ws.seat(0).log_z_total() + ws.seat(1).log_z_total() + ws.seat(2).log_z_total());
    const double untitled_exact_acc = z_joint / untitled_denom;
    const double tilted_exact_acc = z_joint / std::exp(plan.log_A0_c + plan.log_U1 + plan.log_U2);

    // 3. Verify Theorem 94 identity & Theorem 95 dominance on EVERY single legal world!
    double max_ratio_err = 0.0;
    double sum_is_w = 0.0;
    double sum_qa = 0.0;
    std::vector<double> qa(worlds.size(), 0.0);

    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const BruteWorld& bw = worlds[wi];
        JointWorldSample st{};
        if (!hydra3::v8_joint_dfa::eval_3seat_scarcity_stats(spec, plan, bw.key.hands, ws, st)) {
            std::fprintf(stderr, "FAIL[5/%s]: eval_3seat_scarcity_stats failed\n", name);
            return false;
        }
        const double lhs = bw.log_gamma - st.log_q_seq;
        const double rhs = plan.log_A0_c + st.log_R;
        const double err = std::fabs(lhs - rhs);
        if (err > max_ratio_err) {
            max_ratio_err = err;
        }

        double log_phi1 = 0.0;
        double log_phi2 = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            log_phi1 += static_cast<double>(bw.key.hands[u0][fi]) * plan.log_p1[fi];
            log_phi2 +=
                static_cast<double>(bw.key.hands[u0][fi] + bw.key.hands[u1][fi]) * plan.log_p2[fi];
        }
        const double log_r1 = st.log_Z1_r1 - log_phi1;
        const double log_r2 = st.log_Z2_r2 - log_phi2;
        if (log_r1 > plan.log_U1 + 1.0e-11 || log_r2 > plan.log_U2 + 1.0e-11) {
            std::fprintf(
                stderr,
                "FAIL[5/%s]: certified max-sum envelope underestimated! r1=%.9f U1=%.9f r2=%.9f "
                "U2=%.9f\n",
                name,
                log_r1,
                plan.log_U1,
                log_r2,
                plan.log_U2
            );
            return false;
        }

        const double q_h = std::exp(st.log_q_seq);
        sum_is_w += q_h * std::exp(st.log_weight);
        const double a_h = std::exp((log_r1 - plan.log_U1) + (log_r2 - plan.log_U2));
        qa[wi] = q_h * a_h;
        sum_qa += qa[wi];
    }

    const double is_z_rel_err = std::fabs(sum_is_w - z_joint) / z_joint;
    double max_rej_p_err = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double err = std::fabs((qa[wi] / sum_qa) - worlds[wi].exact_p);
        if (err > max_rej_p_err) {
            max_rej_p_err = err;
        }
    }
    if (max_ratio_err > 1.0e-12 || is_z_rel_err > 1.0e-12 || max_rej_p_err > 1.0e-12) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: tilted parity errs ratio=%.3e z_rel=%.3e rej_p=%.3e\n",
            name,
            max_ratio_err,
            is_z_rel_err,
            max_rej_p_err
        );
        return false;
    }

    // 4. Empirical TV checks @ 150,000 samples:
    //    (a) Scarcity-tilted exact rejection,
    //    (b) Scarcity-tilted IMH,
    //    (c) One-shot predicate-filtered Gibbs (or hybrid with scarcity IMH on disconnected 1D).
    constexpr int kSamples = 150000;
    std::vector<u64> counts_rej(worlds.size(), 0ULL);
    u64 total_rej_attempts = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        RejectionSampleResult rr{};
        if (!hydra3::v8_joint_dfa::sample_3seat_scarcity_exact_rejection(
                spec,
                plan,
                ws,
                rng,
                rr,
                100000ULL
            ) ||
            !check_world_conserved(spec, rr.sample, tb)) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity exact rejection failed at s=%d\n", name, s);
            return false;
        }
        total_rej_attempts += rr.attempts;
        WorldKey wk;
        wk.hands = rr.sample.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity rejection produced unknown world\n", name);
            return false;
        }
        ++counts_rej[it->second];
    }
    double tv_rej = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_rej[wi]) / static_cast<double>(kSamples);
        tv_rej += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    JointWorldSample mh_state{};
    for (int init = 0; init < 1000 && !mh_state.valid; ++init) {
        hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(spec, plan, ws, rng, mh_state);
    }
    if (!check_world_conserved(spec, mh_state, tb)) {
        std::fprintf(stderr, "FAIL[5/%s]: scarcity MH init failed\n", name);
        return false;
    }
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, mh_state);
    }
    std::vector<u64> counts_mh(worlds.size(), 0ULL);
    u64 mh_acc = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, mh_state)) {
            ++mh_acc;
        }
        if (!check_world_conserved(spec, mh_state, tb)) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity MH conservation violated\n", name);
            return false;
        }
        WorldKey wk;
        wk.hands = mh_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[5/%s]: scarcity MH produced unknown world\n", name);
            return false;
        }
        ++counts_mh[it->second];
    }
    double tv_mh = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_mh[wi]) / static_cast<double>(kSamples);
        tv_mh += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    JointWorldSample g_state = mh_state;
    for (int b = 0; b < 200; ++b) {
        hydra3::v8_joint_dfa::oneshot_filtered_gibbs_sweep(spec, ws, rng, g_state, true);
        if (!test_pure_oneshot_gibbs) {
            hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, g_state);
        }
    }
    std::vector<u64> counts_fg(worlds.size(), 0ULL);
    u64 fg_seat_acc = 0ULL;
    for (int s = 0; s < kSamples; ++s) {
        int acc_sw = 0;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_sweep(
                spec,
                ws,
                rng,
                g_state,
                true,
                &acc_sw
            ) ||
            !check_world_conserved(spec, g_state, tb)) {
            std::fprintf(stderr, "FAIL[5/%s]: one-shot filtered Gibbs violated\n", name);
            return false;
        }
        fg_seat_acc += static_cast<u64>(acc_sw);
        if (!test_pure_oneshot_gibbs) {
            hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, g_state);
        }
        WorldKey wk;
        wk.hands = g_state.hands;
        const auto it = world_to_idx.find(wk);
        if (it == world_to_idx.end()) {
            std::fprintf(stderr, "FAIL[5/%s]: one-shot Gibbs produced unknown world\n", name);
            return false;
        }
        ++counts_fg[it->second];
    }
    double tv_fg = 0.0;
    for (std::size_t wi = 0U; wi < worlds.size(); ++wi) {
        const double emp = static_cast<double>(counts_fg[wi]) / static_cast<double>(kSamples);
        tv_fg += 0.5 * std::fabs(emp - worlds[wi].exact_p);
    }

    if (tv_rej >= 0.015 || tv_mh >= 0.015 || tv_fg >= 0.015) {
        std::fprintf(
            stderr,
            "FAIL[5/%s]: TV >= 0.015 rej=%.5f mh=%.5f fg=%.5f\n",
            name,
            tv_rej,
            tv_mh,
            tv_fg
        );
        return false;
    }

    const double emp_rej_acc_pct =
        100.0 * static_cast<double>(kSamples) / static_cast<double>(total_rej_attempts);
    const double mh_acc_pct = 100.0 * static_cast<double>(mh_acc) / static_cast<double>(kSamples);
    const double fg_acc_pct =
        100.0 * static_cast<double>(fg_seat_acc) / static_cast<double>(kSamples * kOpponents);
    std::printf(
        "PASS[5/%s]: M=%zu | ratio=%.2e | rej_acc(untitled=%.1f%% -> scarcity=%.1f%% emp=%.1f%%) "
        "| TV(rej=%.5f, sc_mh=%.5f acc=%.1f%%, %s=%.5f seat_acc=%.1f%%)\n",
        name,
        worlds.size(),
        max_ratio_err,
        100.0 * untitled_exact_acc,
        100.0 * tilted_exact_acc,
        emp_rej_acc_pct,
        tv_rej,
        tv_mh,
        mh_acc_pct,
        test_pure_oneshot_gibbs ? "1shot_gibbs" : "1shot_hybrid",
        tv_fg,
        fg_acc_pct
    );
    return true;
}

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

double compute_chain_tau_int(const std::vector<double>& trace) noexcept {
    const std::size_t n = trace.size();
    if (n < 16U) {
        return 1.0;
    }
    double mean = 0.0;
    for (double x : trace) {
        mean += x;
    }
    mean /= static_cast<double>(n);
    double var = 0.0;
    for (double x : trace) {
        const double d = x - mean;
        var += d * d;
    }
    if (var <= 1.0e-18) {
        return static_cast<double>(n);
    }
    const std::size_t max_lag = std::min<std::size_t>(25U, n / 4U);
    double tau = 1.0;
    for (std::size_t lag = 1U; lag <= max_lag; ++lag) {
        double cov = 0.0;
        for (std::size_t i = 0U; i + lag < n; ++i) {
            cov += (trace[i] - mean) * (trace[i + lag] - mean);
        }
        const double rho = cov / var;
        if (rho <= 0.0) {
            break;
        }
        tau += 2.0 * rho;
    }
    return (tau < 1.0) ? 1.0 : tau;
}

bool bench_report5_regime(
    const char* name,
    const JointTableSpec& spec,
    int n_steps,
    int n_mt_props,
    u64& rng
) {
    using Clock = std::chrono::steady_clock;
    JointDfaWorkspace ws;

    // 1. Root setup timing: ScarcityPlan (without envelope) + certified max-sum envelope.
    ScarcityPlan plan;
    const auto tp0 = Clock::now();
    if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(spec, ws, plan, {0U, 1U, 2U}, 0.05, false)) {
        std::fprintf(stderr, "FAIL[7/%s]: prepare_scarcity_plan failed\n", name);
        return false;
    }
    const auto tp1 = Clock::now();
    if (!hydra3::v8_joint_dfa::prepare_scarcity_envelope(spec, plan)) {
        std::fprintf(stderr, "FAIL[7/%s]: prepare_scarcity_envelope failed\n", name);
        return false;
    }
    const auto tp2 = Clock::now();
    const double plan_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count();
    const double env_us = std::chrono::duration<double, std::micro>(tp2 - tp1).count();

    // Baseline untitled Z(c) bounds for direct acceptance comparison.
    if (!ws.seat(1).prepare(spec.seats[1], spec.supply.data(), true) ||
        !ws.seat(2).prepare(spec.seats[2], spec.supply.data(), true)) {
        std::fprintf(stderr, "FAIL[7/%s]: untitled prepare failed\n", name);
        return false;
    }
    const double log_z1_c = ws.seat(1).log_z_total();
    const double log_z2_c = ws.seat(2).log_z_total();

    // 2. N independent scarcity-tilted proposals: estimate rejection acceptance, certified
    //    Mengersen-Tweedie TV bound (99% empirical Bernstein LCB), and early-reject cost.
    double sum_a = 0.0;
    double sum_a2 = 0.0;
    double sum_a_untitled = 0.0;
    JointWorldSample seed_world{};
    const double log_m_cert = plan.log_U1 + plan.log_U2;
    for (int i = 0; i < n_mt_props; ++i) {
        JointWorldSample s{};
        double a_val = 0.0;
        if (hydra3::v8_joint_dfa::sample_3seat_scarcity_tilted(spec, plan, ws, rng, s)) {
            const double log_a = s.log_R - log_m_cert;
            if (log_a > 1.0e-9) {
                std::fprintf(
                    stderr,
                    "FAIL[7/%s]: certified envelope violated! log_R=%.9f > log_M=%.9f\n",
                    name,
                    s.log_R,
                    log_m_cert
                );
                return false;
            }
            a_val = (log_a >= 0.0) ? 1.0 : std::exp(log_a);
            if (!seed_world.valid) {
                seed_world = s;
            }
        }
        sum_a += a_val;
        sum_a2 += a_val * a_val;
    }
    if (!seed_world.valid) {
        std::fprintf(stderr, "FAIL[7/%s]: no valid scarcity proposal\n", name);
        return false;
    }
    for (int i = 0; i < 200; ++i) {
        JointWorldSample su{};
        if (hydra3::v8_joint_dfa::sample_3seat_sequential(spec, ws, rng, su)) {
            sum_a_untitled += std::exp((su.log_Z1_r1 - log_z1_c) + (su.log_Z2_r2 - log_z2_c));
        }
    }
    const double untitled_rej_pct = 100.0 * sum_a_untitled / 200.0;
    const double a_hat = sum_a / static_cast<double>(n_mt_props);
    const double sample_var = std::max(
        0.0,
        (sum_a2 - static_cast<double>(n_mt_props) * a_hat * a_hat) /
            static_cast<double>(n_mt_props - 1)
    );
    // Maurer & Pontil (2009) Theorem 4 empirical Bernstein 99% lower confidence bound (delta=0.01).
    const double ln_2_over_alpha = std::log(200.0);
    const double bern_rad =
        std::sqrt(2.0 * sample_var * ln_2_over_alpha / static_cast<double>(n_mt_props)) +
        7.0 * ln_2_over_alpha / (3.0 * static_cast<double>(n_mt_props - 1));
    const double a_lcb99 = std::max(0.0, a_hat - bern_rad);
    const double tv12_hat = std::pow(1.0 - a_hat, 12.0);
    const double tv12_lcb = std::pow(1.0 - a_lcb99, 12.0);
    const int n_1pct = (a_hat >= 0.99)
        ? 1
        : ((a_hat > 1.0e-12) ? static_cast<int>(std::ceil(std::log(0.01) / std::log(1.0 - a_hat)))
                             : 999999);

    // 3. Measure actual early-reject scarcity rejection throughput (20 accepted or capped attempts).
    const int rej_target = (a_hat >= 0.02) ? 40 : ((a_hat >= 0.002) ? 10 : 3);
    int rej_got = 0;
    u64 rej_tot_att = 0ULL;
    const auto tr0 = Clock::now();
    for (int i = 0; i < rej_target; ++i) {
        RejectionSampleResult rr{};
        if (hydra3::v8_joint_dfa::sample_3seat_scarcity_exact_rejection(
                spec,
                plan,
                ws,
                rng,
                rr,
                5000ULL
            )) {
            ++rej_got;
        }
        rej_tot_att += rr.attempts;
    }
    const auto tr1 = Clock::now();
    const double rej_tot_us = std::chrono::duration<double, std::micro>(tr1 - tr0).count();
    const double rej_us_per_att =
        rej_tot_us / static_cast<double>(std::max<u64>(1ULL, rej_tot_att));
    const double rej_us_per_acc = (rej_got > 0) ? (rej_tot_us / static_cast<double>(rej_got))
                                                : (rej_us_per_att / std::max(a_hat, 1.0e-9));
    const double rej_ess_ms = 1000.0 / std::max(rej_us_per_acc, 0.01);

    // 4. Untiled IMH benchmark (record hands during timed loop, score trace outside timer).
    using Hands3 = std::array<std::array<u8, kTileFaces>, kOpponents>;
    JointWorldSample u_cur = seed_world;
    for (int b = 0; b < 20; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, u_cur);
    }
    int u_acc = 0;
    std::vector<Hands3> u_hands(static_cast<std::size_t>(n_steps));
    const auto tu0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_step(spec, ws, rng, u_cur)) {
            ++u_acc;
        }
        u_hands[static_cast<std::size_t>(i)] = u_cur.hands;
    }
    const auto tu1 = Clock::now();
    std::vector<double> u_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        u_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, u_hands[static_cast<std::size_t>(i)]);
    }
    const double u_us =
        std::chrono::duration<double, std::micro>(tu1 - tu0).count() / static_cast<double>(n_steps);
    const double u_acc_pct = 100.0 * static_cast<double>(u_acc) / static_cast<double>(n_steps);
    const double u_ess_ms = (1000.0 / u_us) / compute_chain_tau_int(u_trace);

    // 5. Scarcity-Tilted IMH benchmark.
    JointWorldSample s_cur = seed_world;
    for (int b = 0; b < 20; ++b) {
        hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, s_cur);
    }
    int s_acc = 0;
    std::vector<Hands3> s_hands(static_cast<std::size_t>(n_steps));
    const auto ts0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, s_cur)) {
            ++s_acc;
        }
        s_hands[static_cast<std::size_t>(i)] = s_cur.hands;
    }
    const auto ts1 = Clock::now();
    std::vector<double> s_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        s_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, s_hands[static_cast<std::size_t>(i)]);
    }
    const double s_us =
        std::chrono::duration<double, std::micro>(ts1 - ts0).count() / static_cast<double>(n_steps);
    const double s_acc_pct = 100.0 * static_cast<double>(s_acc) / static_cast<double>(n_steps);
    const double s_ess_ms = (1000.0 / s_us) / compute_chain_tau_int(s_trace);

    // 6. Schedule B: 1 Scarcity-Tilted IMH + 1 rotating one-shot filtered Gibbs refresh.
    JointWorldSample b_cur = seed_world;
    int b_imh_acc = 0;
    int b_fg_acc = 0;
    std::vector<Hands3> b_hands(static_cast<std::size_t>(n_steps));
    const auto tb0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, b_cur)) {
            ++b_imh_acc;
        }
        bool fg_ok = false;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                spec,
                i % kOpponents,
                ws,
                rng,
                b_cur,
                &fg_ok
            )) {
            std::fprintf(stderr, "FAIL[7/%s]: Schedule B one-shot Gibbs failed\n", name);
            return false;
        }
        if (fg_ok) {
            ++b_fg_acc;
        }
        b_hands[static_cast<std::size_t>(i)] = b_cur.hands;
    }
    const auto tb1 = Clock::now();
    std::vector<double> b_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        b_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, b_hands[static_cast<std::size_t>(i)]);
    }
    const double b_us =
        std::chrono::duration<double, std::micro>(tb1 - tb0).count() / static_cast<double>(n_steps);
    const double b_imh_pct = 100.0 * static_cast<double>(b_imh_acc) / static_cast<double>(n_steps);
    const double b_fg_pct = 100.0 * static_cast<double>(b_fg_acc) / static_cast<double>(n_steps);
    const double b_ess_ms = (1000.0 / b_us) / compute_chain_tau_int(b_trace);

    // 7. Schedule C: 1 Scarcity-Tilted IMH + 1 rotating one-shot filtered Gibbs every 2nd step.
    JointWorldSample c_cur = seed_world;
    int c_imh_acc = 0;
    std::vector<Hands3> c_hands(static_cast<std::size_t>(n_steps));
    const auto tc0 = Clock::now();
    for (int i = 0; i < n_steps; ++i) {
        if (hydra3::v8_joint_dfa::indep_mh_3seat_scarcity_step(spec, plan, ws, rng, c_cur)) {
            ++c_imh_acc;
        }
        if ((i & 1) == 1) {
            if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                    spec,
                    (i / 2) % kOpponents,
                    ws,
                    rng,
                    c_cur,
                    nullptr
                )) {
                std::fprintf(stderr, "FAIL[7/%s]: Schedule C one-shot Gibbs failed\n", name);
                return false;
            }
        }
        c_hands[static_cast<std::size_t>(i)] = c_cur.hands;
    }
    const auto tc1 = Clock::now();
    std::vector<double> c_trace(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) {
        c_trace[static_cast<std::size_t>(i)] =
            hydra3::v8_joint_dfa::eval_joint_log_target(spec, c_hands[static_cast<std::size_t>(i)]);
    }
    const double c_us =
        std::chrono::duration<double, std::micro>(tc1 - tc0).count() / static_cast<double>(n_steps);
    const double c_imh_pct = 100.0 * static_cast<double>(c_imh_acc) / static_cast<double>(n_steps);
    const double c_ess_ms = (1000.0 / c_us) / compute_chain_tau_int(c_trace);

    // 8. 1-sweep One-Shot Filtered Gibbs vs exact Marked-DFA Gibbs sweep.
    JointWorldSample fg_cur = seed_world;
    const int g_iters = std::min(200, n_steps);
    int fg_tot_acc = 0;
    const auto tf0 = Clock::now();
    for (int i = 0; i < g_iters; ++i) {
        int acc_sw = 0;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_sweep(
                spec,
                ws,
                rng,
                fg_cur,
                false,
                &acc_sw
            )) {
            std::fprintf(stderr, "FAIL[7/%s]: one-shot filtered Gibbs sweep failed\n", name);
            return false;
        }
        fg_tot_acc += acc_sw;
    }
    const auto tf1 = Clock::now();
    const double fg_us =
        std::chrono::duration<double, std::micro>(tf1 - tf0).count() / static_cast<double>(g_iters);
    const double fg_sw_pct =
        100.0 * static_cast<double>(fg_tot_acc) / static_cast<double>(g_iters * kOpponents);

    std::printf(
        "BENCH[7/%-20s]: setup(plan=%.1f us, env=%.1f us) | "
        "Rej(naive=%.3f%% -> sc_cert=%.2f%%, %.1f us/att, %.1f us/w, ESS=%.2f/ms)\n",
        name,
        plan_us,
        env_us,
        untitled_rej_pct,
        100.0 * a_hat,
        rej_us_per_att,
        rej_us_per_acc,
        rej_ess_ms
    );
    std::printf(
        "  IMH(untitled=%.1f us acc=%.1f%% ESS=%.1f/ms | scarcity=%.1f us acc=%.1f%% "
        "ESS=%.1f/ms)\n",
        u_us,
        u_acc_pct,
        u_ess_ms,
        s_us,
        s_acc_pct,
        s_ess_ms
    );
    std::printf(
        "  SchedB=%.1f us (imh=%.1f%% fg=%.1f%% ESS=%.1f/ms) | "
        "SchedC=%.1f us (imh=%.1f%% ESS=%.1f/ms) | 1shotGibbs=%.1f us/sw (acc=%.1f%%)\n",
        b_us,
        b_imh_pct,
        b_fg_pct,
        b_ess_ms,
        c_us,
        c_imh_pct,
        c_ess_ms,
        fg_us,
        fg_sw_pct
    );
    std::printf(
        "  MT-Cert(N=%d): a_hat=%.4f a_lcb99=%.4f | TV_12(hat=%.3e, lcb99=%.3e) | n_1pct=%d\n",
        n_mt_props,
        a_hat,
        a_lcb99,
        tv12_hat,
        tv12_lcb,
        n_1pct
    );
    return true;
}

bool test_7_report5_head_to_head_benchmark() {
    u64 rng = 0xCAFEBABE12345678ULL;
    JointTableSpec base;
    for (int f = 0; f < kTileFaces; ++f) {
        const auto fi = static_cast<std::size_t>(f);
        base.supply[fi] = static_cast<u8>(2U + (splitmix64_next(rng) % 2U));
    }
    for (int i = 0; i < kOpponents; ++i) {
        const auto si = static_cast<std::size_t>(i);
        base.seats[si].rc_o = 13;
        base.seats[si].tenpai_required = true;
        for (int f = 0; f < kTileFaces; ++f) {
            base.seats[si].theta[static_cast<std::size_t>(f)] = (uniform_unit(rng) - 0.5) * 1.4;
        }
    }

    if (!bench_report5_regime("3xTenpai_13_13_13", base, 300, 1000, rng)) {
        return false;
    }

    JointTableSpec s_riichi = base;
    s_riichi.seats[1].tenpai_required = false;
    s_riichi.seats[2].tenpai_required = false;
    if (!bench_report5_regime("1xRiichi+2xBag_13", s_riichi, 500, 1000, rng)) {
        return false;
    }

    JointTableSpec s_open = base;
    s_open.seats[0].rc_o = 13;
    s_open.seats[1].rc_o = 10;
    s_open.seats[2].rc_o = 7;
    if (!bench_report5_regime("OpenTenpai_13_10_7", s_open, 350, 1000, rng)) {
        return false;
    }

    JointTableSpec s_gen = s_riichi;
    s_gen.seats[0].genbutsu_mask =
        (1ULL << 0U) | (1ULL << 2U) | (1ULL << 5U) | (1ULL << 10U) | (1ULL << 22U) | (1ULL << 27U);
    if (!bench_report5_regime("GenbutsuRiichi+2xBag", s_gen, 300, 1000, rng)) {
        return false;
    }
    return true;
}

bool test_8_wave41a_lean_conformance_regressions() {
    // (8a) [P0-1] (+inf) * 0.0 = NaN in backward_marginals & prepare_scarcity_plan:
    // Construct a table where isolated +250 faces form unreachable (+inf) Chiitoi partial
    // paths when allow_chiitoi=false (and when rc_o=10 on UnifiedTenpaiDfaWorkspace), while
    // accepting standard tenpai hands use <= 2 of those faces + remaining -50 souzu faces.
    {
        JointTableSpec spec{};
        for (int f = 0; f < kTileFaces; ++f) {
            spec.supply[static_cast<std::size_t>(f)] = 0U;
        }
        static constexpr int kHiFaces[7] = {0, 3, 6, 9, 12, 15, 27};
        for (const int f : kHiFaces) {
            spec.supply[static_cast<std::size_t>(f)] = 2U;
        }
        for (int f = 18; f <= 26; ++f) {
            spec.supply[static_cast<std::size_t>(f)] = 3U;
        }
        for (int i = 0; i < kOpponents; ++i) {
            const auto si = static_cast<std::size_t>(i);
            spec.seats[si].rc_o = (i == 2) ? 13 : 4;
            spec.seats[si].tenpai_required = (i == 2);
            spec.seats[si].allow_chiitoi = false;
            spec.seats[si].allow_kokushi = false;
            for (int f = 0; f < kTileFaces; ++f) {
                spec.seats[si].theta[static_cast<std::size_t>(f)] = -50.0;
            }
            for (const int f : kHiFaces) {
                // Valid 4-tile shanpon + 9 souzu has per-suit log weights +/-526 (finite in f64),
                // while dead 6-tile Chiitoi branch (11m 44m 77m) reaches exp(+789) == +inf!
                spec.seats[si].theta[static_cast<std::size_t>(f)] = 140.0;
            }
        }

        SeatModelWorkspace sws;
        if (!sws.prepare(spec.seats[2], spec.supply.data(), true) || !sws.has_valid_hand() ||
            !std::isfinite(sws.log_z_total())) {
            std::fprintf(stderr, "FAIL: Test 8a MarkedGenbutsuWorkspace prepare failed\n");
            return false;
        }
        double mu_marked[kTileFaces] = {};
        if (!sws.compute_face_marginals(mu_marked)) {
            std::fprintf(stderr, "FAIL: Test 8a MarkedGenbutsuWorkspace marginals failed\n");
            return false;
        }
        double sum_marked = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            if (!std::isfinite(mu_marked[f]) || mu_marked[f] < -1.0e-12 ||
                mu_marked[f] >
                    static_cast<double>(spec.supply[static_cast<std::size_t>(f)]) + 1.0e-9) {
                std::fprintf(
                    stderr,
                    "FAIL: Test 8a MarkedGenbutsuWorkspace non-finite/oob marginal f=%d mu=%.6g\n",
                    f,
                    mu_marked[f]
                );
                return false;
            }
            sum_marked += mu_marked[f];
        }
        if (std::fabs(sum_marked - 13.0) > 1.0e-7) {
            std::fprintf(
                stderr,
                "FAIL: Test 8a MarkedGenbutsuWorkspace marginal sum=%.9f != 13\n",
                sum_marked
            );
            return false;
        }

        JointDfaWorkspace jws;
        ScarcityPlan plan;
        if (!hydra3::v8_joint_dfa::prepare_scarcity_plan(spec, jws, plan) || !plan.valid) {
            std::fprintf(stderr, "FAIL: Test 8a prepare_scarcity_plan failed\n");
            return false;
        }
        for (int f = 0; f < kTileFaces; ++f) {
            const auto fi = static_cast<std::size_t>(f);
            if (!std::isfinite(plan.p2[fi]) || !std::isfinite(plan.p1[fi]) ||
                !std::isfinite(plan.mu_2[fi]) || !std::isfinite(plan.mu_1[fi])) {
                std::fprintf(stderr, "FAIL: Test 8a ScarcityPlan non-finite entry at f=%d\n", f);
                return false;
            }
        }

        // Same (+inf) * 0.0 trigger on fast LayeredDfaTable::backward_marginals (rc_o=10,
        // where Chiitoi is disabled and 2*1m + 2*4m overflows forward DP on a dead branch).
        SeatSpec fast_spec{};
        fast_spec.rc_o = 10;
        fast_spec.tenpai_required = true;
        for (int f = 0; f < kTileFaces; ++f) {
            fast_spec.theta[static_cast<std::size_t>(f)] = -50.0;
        }
        for (const int f : kHiFaces) {
            fast_spec.theta[static_cast<std::size_t>(f)] = 140.0;
        }
        if (!sws.prepare(fast_spec, spec.supply.data(), true) || !sws.has_valid_hand() ||
            !std::isfinite(sws.log_z_total())) {
            std::fprintf(
                stderr,
                "FAIL: Test 8a UnifiedTenpaiDfaWorkspace rc_o=10 prepare failed\n"
            );
            return false;
        }
        double mu_fast[kTileFaces] = {};
        if (!sws.compute_face_marginals(mu_fast)) {
            std::fprintf(stderr, "FAIL: Test 8a UnifiedTenpaiDfaWorkspace marginals failed\n");
            return false;
        }
        double sum_fast = 0.0;
        for (int f = 0; f < kTileFaces; ++f) {
            if (!std::isfinite(mu_fast[f]) || mu_fast[f] < -1.0e-12) {
                std::fprintf(
                    stderr,
                    "FAIL: Test 8a UnifiedTenpaiDfaWorkspace non-finite marginal f=%d mu=%.6g\n",
                    f,
                    mu_fast[f]
                );
                return false;
            }
            sum_fast += mu_fast[f];
        }
        if (std::fabs(sum_fast - 10.0) > 1.0e-7) {
            std::fprintf(
                stderr,
                "FAIL: Test 8a UnifiedTenpaiDfaWorkspace marginal sum=%.9f != 10\n",
                sum_fast
            );
            return false;
        }
    }

    // (8b) [P1-1] shift_theta_to_odds premature truncation (theta=+1000 unusable tile vs -400
    // usable tenpai tiles): exact fallback to log-space MarkedGenbutsuWorkspace in both
    // SeatModelWorkspace::prepare and oneshot_filtered_gibbs_seat_step.
    {
        std::array<u8, kTileFaces> avail{};
        avail[18] = 3U;
        avail[20] = 3U;
        avail[22] = 3U;
        avail[24] = 2U;
        avail[26] = 2U;
        avail[27] = 1U;  // Strictly unusable in any 13-tile tenpai hand under this supply.

        SeatSpec s{};
        s.rc_o = 13;
        s.tenpai_required = true;
        s.genbutsu_mask = 0ULL;
        s.allow_chiitoi = true;
        s.allow_kokushi = true;
        for (int f = 0; f < kTileFaces; ++f) {
            s.theta[static_cast<std::size_t>(f)] = -400.0;
        }
        s.theta[27] = 1000.0;

        SeatModelWorkspace sws;
        if (!sws.prepare(s, avail.data(), true) || !sws.has_valid_hand()) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b SeatModelWorkspace failed on theta=+1000/-400 span>1200\n"
            );
            return false;
        }
        if (std::fabs(sws.log_z_total() - (-5200.0)) > 1.0e-9) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b log_z_total=%.6f expected -5200.0\n",
                sws.log_z_total()
            );
            return false;
        }
        double mu[kTileFaces] = {};
        if (!sws.compute_face_marginals(mu) || std::fabs(mu[18] - 3.0) > 1.0e-9 ||
            std::fabs(mu[20] - 3.0) > 1.0e-9 || std::fabs(mu[22] - 3.0) > 1.0e-9 ||
            std::fabs(mu[24] - 2.0) > 1.0e-9 || std::fabs(mu[26] - 2.0) > 1.0e-9 ||
            std::fabs(mu[27]) > 1.0e-12) {
            std::fprintf(stderr, "FAIL: Test 8b marginals mismatch on theta=+1000/-400\n");
            return false;
        }
        u64 rng = 0x51A7BEEF12345678ULL;
        u8 h_out[kTileFaces] = {};
        if (!sws.sample(rng, h_out, nullptr) || h_out[18] != 3U || h_out[20] != 3U ||
            h_out[22] != 3U || h_out[24] != 2U || h_out[26] != 2U || h_out[27] != 0U) {
            std::fprintf(stderr, "FAIL: Test 8b sample mismatch on theta=+1000/-400\n");
            return false;
        }

        JointTableSpec jspec{};
        jspec.supply = avail;
        jspec.supply[0] = 2U;
        jspec.supply[1] = 2U;
        jspec.seats[0] = s;
        jspec.seats[1].rc_o = 1;
        jspec.seats[1].tenpai_required = false;
        jspec.seats[2].rc_o = 1;
        jspec.seats[2].tenpai_required = false;

        JointWorldSample st{};
        st.valid = true;
        st.seq_stats_valid = true;
        st.log_q_seq = -1.25;
        st.hands[0][18] = 3U;
        st.hands[0][20] = 3U;
        st.hands[0][22] = 3U;
        st.hands[0][24] = 2U;
        st.hands[0][26] = 2U;
        st.hands[1][0] = 1U;
        st.hands[2][1] = 1U;
        st.wall[0] = 1U;
        st.wall[1] = 1U;
        st.wall[27] = 1U;

        JointDfaWorkspace jws;
        bool acc = false;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(jspec, 0, jws, rng, st, &acc) ||
            !acc) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b oneshot_filtered_gibbs_seat_step failed on theta=+1000/-400\n"
            );
            return false;
        }
        if (st.seq_stats_valid || std::isfinite(st.log_q_seq)) {
            std::fprintf(
                stderr,
                "FAIL: Test 8b oneshot_filtered_gibbs_seat_step left stale log_q_seq=%.6g\n",
                st.log_q_seq
            );
            return false;
        }
    }

    // (8c) [P2-1] theta=+1e308 bag/seat non-finite log_z_total guard + stale log_q_seq cleared
    // on gibbs_update_seat_hand_vs_wall and oneshot_filtered_gibbs_seat_step (bag & tenpai).
    {
        std::array<u8, kTileFaces> avail{};
        for (int f = 0; f < 16; ++f) {
            avail[static_cast<std::size_t>(f)] = 4U;
        }
        std::array<double, kTileFaces> huge_th{};
        huge_th.fill(1.0e308);

        hydra3::v8_joint_dfa::UnconstrainedBagWorkspace bws;
        if (bws.prepare(13, avail.data(), huge_th, true) || bws.has_valid_hand() ||
            std::isfinite(bws.log_z_total())) {
            std::fprintf(
                stderr,
                "FAIL: Test 8c UnconstrainedBagWorkspace accepted theta=+1e308 (log_z=%.6g)\n",
                bws.log_z_total()
            );
            return false;
        }

        SeatSpec huge_seat{};
        huge_seat.rc_o = 13;
        huge_seat.tenpai_required = true;
        huge_seat.theta = huge_th;
        SeatModelWorkspace sws;
        if (sws.prepare(huge_seat, avail.data(), true) || sws.has_valid_hand() ||
            std::isfinite(sws.log_z_total())) {
            std::fprintf(stderr, "FAIL: Test 8c SeatModelWorkspace fast accepted theta=+1e308\n");
            return false;
        }
        huge_seat.allow_chiitoi = false;
        if (sws.prepare(huge_seat, avail.data(), true) || sws.has_valid_hand() ||
            std::isfinite(sws.log_z_total())) {
            std::fprintf(stderr, "FAIL: Test 8c SeatModelWorkspace marked accepted theta=+1e308\n");
            return false;
        }

        JointTableSpec spec{};
        for (int f = 0; f < 18; ++f) {
            spec.supply[static_cast<std::size_t>(f)] = 2U;
        }
        for (int i = 0; i < kOpponents; ++i) {
            spec.seats[static_cast<std::size_t>(i)].rc_o = 4;
            spec.seats[static_cast<std::size_t>(i)].tenpai_required = (i == 0);
        }
        JointDfaWorkspace jws;
        u64 rng = 0xDEADBEEF41A00001ULL;
        JointWorldSample st{};
        if (!hydra3::v8_joint_dfa::sample_3seat_sequential(spec, jws, rng, st) ||
            !st.seq_stats_valid || !std::isfinite(st.log_q_seq)) {
            std::fprintf(stderr, "FAIL: Test 8c baseline sequential sample failed\n");
            return false;
        }
        if (!hydra3::v8_joint_dfa::gibbs_update_seat_hand_vs_wall(spec, 0, jws, rng, st) ||
            st.seq_stats_valid || std::isfinite(st.log_q_seq)) {
            std::fprintf(
                stderr,
                "FAIL: Test 8c gibbs_update_seat_hand_vs_wall left stale log_q_seq=%.6g\n",
                st.log_q_seq
            );
            return false;
        }
        if (!hydra3::v8_joint_dfa::sample_3seat_sequential(spec, jws, rng, st) ||
            !st.seq_stats_valid || !std::isfinite(st.log_q_seq)) {
            std::fprintf(stderr, "FAIL: Test 8c second sequential sample failed\n");
            return false;
        }
        bool acc_bag = false;
        if (!hydra3::v8_joint_dfa::oneshot_filtered_gibbs_seat_step(
                spec,
                1,
                jws,
                rng,
                st,
                &acc_bag
            ) ||
            !acc_bag || st.seq_stats_valid || std::isfinite(st.log_q_seq)) {
            std::fprintf(
                stderr,
                "FAIL: Test 8c oneshot_filtered_gibbs_seat_step (bag) left stale log_q_seq=%.6g\n",
                st.log_q_seq
            );
            return false;
        }
    }

    std::printf(
        "[TEST 8] Wave-41A Lean-conformance regressions (P0-1 +inf*0, P1-1 span>1200, "
        "P2-1 +1e308/stale log_q_seq) OK\n"
    );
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

    if (!test_1_exact_bruteforce_joint_parity(tset.view) ||
        !test_2_pseudolikelihood_grad_parity() ||
        !test_3_marked_genbutsu_exclusion_and_census(tset.view) ||
        !test_4_realistic_mahjong_3seat_benchmark() ||
        !test_5_scarcity_price_and_envelope_parity(tset.view) ||
        !test_6_half_suit_genbutsu_witness_parity(tset.view) ||
        !test_7_report5_head_to_head_benchmark() ||
        !test_8_wave41a_lean_conformance_regressions()) {
        return 1;
    }
    std::printf("ALL JOINT 3-SEAT DFA SAMPLER HOST TESTS PASSED\n");
    return 0;
}
