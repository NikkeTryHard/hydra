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
#include "tests/unified_tenpai_dfa_host/host_tests.hpp"
#include "v8_unified_tenpai_dfa.hpp"

using namespace hydra3_tpu_tests::unified_tenpai_dfa_host;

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
