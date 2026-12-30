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
#include "tests/joint_dfa_sampler_host/host_tests.hpp"
#include "v8_joint_dfa_sampler.hpp"

using namespace hydra3_tpu_tests::joint_dfa_sampler_host;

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
