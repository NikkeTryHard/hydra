#pragma once
// Exact Forward-Backward Unified Tenpai DFA for Hydra3 v8 (ADR-V8-SEPARATE-PERF-KERNELS).
//
// Implements the exact layered forward-backward tenpai sampler whose eight core theorems
// (partition identity, positivity/zero dead-end, telescoping log q(h), path-to-hand bijection
// with zero multi-wait or Ryanpeikou/Chiitoi overlap, tile & supply conservation, unbiased
// importance sampling, exact B1 odds absorption, and S_3 suit-symmetry 3x table compression)
// are machine-verified in experiments/lean/HydraProofs/V8UnifiedTenpaiDfa.lean.
//
// Architecture:
//   - Single minimal 9-face suit automaton (1,112 states / 4,367 edges, max layer width 239,
//     ~17.6 KiB L1-resident) reused 3x across man/pin/sou via S_3 symmetry, jointly tracking
//     exact standard-form tenpai classes (C0, WP, CP_ONLY, W0_ONLY, CP_W0 with 4-copy wait
//     exclusion) AND Chiitoitsu classes (ALL_PAIRS, ONE_SINGLE, DEAD) plus exact tile sum.
//   - Single minimal 7-face honor automaton (118 states / 274 edges, ~1.2 KiB).
//   - Exact 20-state inter-suit combination DP accepting Standard U Chiitoitsu with ZERO
//     double-counting on the 32,676 Ryanpeikou/Chiitoitsu overlap hands, plus exact disjoint
//     157-shape Kokushi enumeration when rc_o == 13.
//   - Zero external binary assets: tables build deterministically at startup in < 1 ms.

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

// clang-format off
#include "v8_unified_tenpai_dfa/tenpai_dfa_types.hpp"
#include "v8_unified_tenpai_dfa/tenpai_dfa_detail.hpp"
#include "v8_unified_tenpai_dfa/layered_dfa_table.hpp"
#include "v8_unified_tenpai_dfa/unified_tenpai_automaton.hpp"
#include "v8_unified_tenpai_dfa/unified_tenpai_face_marginals.hpp"
#include "v8_unified_tenpai_dfa/unified_tenpai_kokushi_dp.hpp"
// clang-format on
