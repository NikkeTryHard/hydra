// Standalone C++23 exhaustive integer-count enumeration and Monte Carlo verification suite for
// Deep Report #6 Phase A (A2 additive bag+tenpai mixture, A3 exact 2-action 4-cell marked-wait
// partitions & zero-rejection forced-wait sampling/danger gradient, A4 4-state saturating dora
// DFA + exchangeable red-5 split, and A5 3-seat 128/32/32 defensive MIS balance heuristic):
//   Test 1: A2 additive bag+tenpai mixture (shared-theta b>0 & b<0, and 2-branch) vs exhaustive
//           enumeration: log_z_total, point-by-point eval_log_q, face marginals, Theorem 92
//           scarcity ratio, empirical TV, and central FD verification of eval_seat_mixture_pl_grad.
//   Test 2: A3 exact 2-action 4-cell marked-wait partition vs enumeration: same-suit & cross-suit
//           (f, g), edge cases (f in G, g in G, f == g), open rc_o in {4, 7, 10}, and closed
//           rc_o = 13 with Chiitoi + Kokushi + Ryanpeikou overlap.
//   Test 3: A3 zero-rejection forced-wait sampling (single face, asymmetric cell, multi-suit
//           shortlist union): 50,000 samples/case, 0% rejection/invalid, point-by-point log_q_fb
//           & enumeration parity (< 1e-12), empirical TV (< 0.015), and central FD danger gradient.
//   Test 4: A3 near-cancellation stress guard (sharp theta with prob_forced ~ 1e-9..1e-13,
//           extreme underflow, and impossible wait): zero NaN/Inf, zero invalid hands emitted.
//   Test 5: A4 4-state saturating dora DFA + exchangeable red-5 split vs 37-tile enumeration
//           across d_meld in {0, 1, 2}, delta_red in {0.0, 0.4}, multi-dora, open & closed Kokushi.
//   Test 6: A4 zero-rejection forced-wait high-dora sampling (h34, red_mask3): 50,000 samples,
//           100% wait on A, 100% dora_37 >= 3, 100% red occupancy, < 1e-12 log_q parity, TV < 0.015.
//   Test 7: A5 3-seat 128/32/32 defensive MIS exact balance heuristic & unbiased unnormalized
//           integrals (I_tot, I_E, I_V) on conserved 3-seat supply with non-zero dead-end rate
//           across pure-tenpai and A2 mixture target_seat (200 batches, 3.5 SE unbiasedness gate).
//   Test 8: A5 realistic 34-face 13-tile 3-seat 128/32/32 benchmark & zero-V auto-collapse check.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#include "tests/v8_report6_phase_a_host/host_tests.hpp"
#include "v8_defensive_mis_sampler.hpp"

using namespace hydra3_tpu_tests::v8_report6_phase_a_host;

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;

    const UnifiedTenpaiDfa& fast_dfa = UnifiedTenpaiDfa::global();
    const MarkedGenbutsuAutomaton& marked_aut = MarkedGenbutsuAutomaton::global();
    const HalfSuitGenbutsuWitness& witness = HalfSuitGenbutsuWitness::global();

    u64 rng = 0x5245504F52543641ULL;
    (void)splitmix64_next(rng);

    const auto t_start = std::chrono::steady_clock::now();
    if (!test_1_a2_additive_mixture(fast_dfa, marked_aut, witness, rng) ||
        !test_2_a3_two_action_four_cell(marked_aut, witness) ||
        !test_3_a3_forced_wait_sampling_and_grad(marked_aut, witness, rng) ||
        !test_4_a3_near_cancellation_stress(marked_aut, witness, rng) ||
        !test_5_a4_dora_dfa_vs_37_enum(marked_aut, witness) ||
        !test_6_a4_forced_hv_sampling(marked_aut, witness, rng) ||
        !test_7_a5_defensive_mis_unbiasedness(fast_dfa, marked_aut, witness, rng) ||
        !test_8_a5_realistic_13tile_benchmark_and_collapse(fast_dfa, marked_aut, witness, rng)) {
        return 1;
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    std::printf("ALL REPORT #6 PHASE A HOST VERIFICATION TESTS PASSED (%.1f ms)\n", total_ms);
    return 0;
}
