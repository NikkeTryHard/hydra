#pragma once
// Defensive Multiple Importance Sampling (MIS) 3-Seat Joint Sampler for Hydra3 v8
// (Deep Report #6, Primitive A5, section 11.1-11.3, Theorem 111).
//
// Allocates deterministic branch slots across three overlapping proposals sharing
// a common seat order (target seat first) and identical sequential suffix:
//   - Branch 0 (ordinary): scarcity-tilted sequential 3-seat DFA / Bag+Tenpai mixture r_0.
//   - Branch 1 (marked Ron): forced shortlist-wait event E on seat0_tilted, exact r_1 = r_0 * 1_E / p_E.
//   - Branch 2 (marked High-Dora): forced shortlist-wait + dora>=3 event V on seat0_tilted
//     with joint 37-tile red-5 ownership, exact r_2 = r_0 * 1_V / p_V.
//
// Enforces:
//   - Exact balance heuristic r_mix / r_0 = lam_0 + lam_1 * 1_E / p_E + lam_2 * 1_V / p_V
//     evaluated on every valid world regardless of origin branch.
//   - Zero-retry dead-end slots (Report #6 section 11.3): suffix prepare failures emit
//     valid=false, log_w_mis=-inf with zero retries so the unnormalized integral identity
//     E[(1/K) sum_j w_mis(H_j) F(H_j)] = sum_H gamma(H) F(H) holds identically.
//   - Exact 37-tile exchangeable red-5 suffix conservation across all 4 zones (3 seats + wall).

// clang-format off
#include "v8_defensive_mis_sampler/config.hpp"
#include "v8_defensive_mis_sampler/sample.hpp"
#include "v8_defensive_mis_sampler/eval.hpp"
// clang-format on
