// Standalone CPU verification suite for Wave-148H C++23 v8_root_gate_batch.hpp:
//   1. Negative bounds & null-pointer guards.
//   2. AgariOrder.CERTIFIED (CertTop priority, CertBottom Tsumo/Ron suppression, Riichi/Haitei
//      Ron bypass, all-CB non-suppression fallback).
//   3. Exact same-tile (DISCARD, TSUMOGIRI) and (RIICHI_TEDASHI, RIICHI_TSUMOGIRI) twin collapse
//      via logaddexp + tie-breaking.
//   4. collapse_red5_dominated (separate dama vs Riichi groups, Oorasu sub-30k bypass).
//   5. Threat detection + hard_gate_threat_only + hard_gate_exclude_calm_hero_rc +
//      hard_gate_b2_danger_thr (including NaN/+Inf/-Inf sanitization) + threat_margin_thr.
//   6. Zero-risk Kokushi guard (4th-copy dead-kabe vs orphan guard: opp_mc > 0.125 or >=2
//      seen-4 orphans) + defensive stratification (Pass-1 pure-fold dedup + Pass-2 backfill).
//   7. Safe-shortlist injection: Tier-1 universal 0%-risk, Tier-2 priority fallback, Tier-3
//      b2_danger argmin (+1e-4 threshold, never replaces slot 0, appends vs replaces m-1).
//   8. prior_kl_floor + oorasu_4th_kl_guard (S4/West 4th-place non-sub30k skip) +
//      sl_faces dedup + cand_tile_mask top-2 + sl_has_non_discard + hero_seats fallback.
//   9. 1T == 4T bit-exact determinism across B=256 randomized mixed-feature cohort.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "tests/v8_root_gate_host/host_tests.hpp"
#include "v8_root_gate_batch.hpp"

using namespace hydra3::tpu::v8;
using namespace hydra3::tpu::v8::root_gate_detail;
using namespace hydra3_tpu_tests::v8_root_gate_host;

int main() try {
    if (!test_1_negative_guards() || !test_2_agari_and_twin_and_red5() ||
        !test_3_threat_gate_zero_risk_stratify_and_inject() || !test_4_determinism_1t_vs_4t() ||
        !test_5_extra_edge_cases() || !test_6_nonfinite_logits_guard()) {
        return 1;
    }
    std::printf("ALL V8 ROOT GATE HOST TESTS PASSED\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FATAL EXCEPTION: %s\n", e.what());
    return 1;
}
