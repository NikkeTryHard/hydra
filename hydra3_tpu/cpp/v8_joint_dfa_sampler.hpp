#pragma once
// Exact Structured Joint 3-Seat DFA Sampler, Blocked Gibbs, Exact Rejection,
// Independent Metropolis-Hastings, Maximum Pseudolikelihood Gradient,
// Marked-Completion Exact Genbutsu Exclusion Automaton, Scarcity-Price Tilted
// Proposals, Certified Max-Sum Deletion-Budget Envelopes, 29.30 KiB 4+5 Half-Suit
// Meet-in-the-Middle Genbutsu Witness, and One-Shot Filtered Gibbs for Hydra3 v8.
//
// Implements Deep Report #4 Part I (sections 1-5, Thms 71-74) and Deep Report #5
// (sections 10-14, Thms 91-96) backed by Lean 4 theorems in experiments/lean/HydraProofs/:
//   - Thm 71: Exact sequential binomial telescoping onto physical-copy joint
//             multiplicity prod_f c_f! / (w_f! * h0_f! * h1_f! * h2_f!).
//   - Thm 72: Exact blocked hand-vs-wall Gibbs conditional cancellation, detailed
//             balance, and stationary invariance for all 3 opponent seats.
//   - Thm 73: Exact sequential 3-seat partition-ratio weight R(H) = Z1(r1)*Z2(r2),
//             partition monotonicity Z_i(r') <= Z_i(r), exact global rejection
//             sampling (with optional tightened elementary-symmetric-polynomial
//             top-copy envelope), and exact Independent Metropolis-Hastings.
//   - Thm 74: Exact marked virtual completion for genbutsu / discard-furiten
//             exclusion (accepts iff AnyCompletion && !ForbiddenCompletion) across
//             the exact union Standard U Chiitoitsu U Kokushi.
//   - Thm 91: 29.30 KiB 4+5 half-suit meet-in-the-middle exact genbutsu witness
//             (5^4 + 5^5 = 3,750 64-bit seam-carry records, 0 external assets).
//   - Thm 92 & 94: Exact one-copy scarcity-price identity Z(r - e_f)/Z(r) = 1 - mu_f(r)/r_f,
//             reverse-order scarcity-tilted sequential proposals with cached seat 0,
//             exact tilted ratio correction, and scarcity-tilted Independent MH.
//   - Thm 95: Certified max-sum deletion-budget DFA envelope (4-block suits+honors +
//             Kokushi, plus unconstrained bag) with early-rejecting exact rejection.
//   - Thm 96: One-shot predicate-filtered Gibbs on the 22.09 KiB base DFA + half-suit
//             witness (exact invariant kernel, zero rejection loop, zero 264 KiB prepare).
//   - Exact Maximum Pseudolikelihood (L_PL) loss & analytical gradient
//             grad_theta[i][f] = E_{q_i}[H_{i,f} | H_{-i}] - h_{i,f}.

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

#include "v8_unified_tenpai_dfa.hpp"

// clang-format off
#include "v8_joint_dfa_sampler/marked_dfa_constants.hpp"
#include "v8_joint_dfa_sampler/marked_dfa_steps.hpp"
#include "v8_joint_dfa_sampler/marked_fast_table.hpp"
#include "v8_joint_dfa_sampler/joint_table_spec.hpp"
#include "v8_joint_dfa_sampler/unconstrained_bag_workspace.hpp"
#include "v8_joint_dfa_sampler/marked_layered_dfa_table.hpp"
#include "v8_joint_dfa_sampler/marked_layered_dfa_methods.hpp"
#include "v8_joint_dfa_sampler/marked_genbutsu_automaton.hpp"
#include "v8_joint_dfa_sampler/marked_genbutsu_workspace.hpp"
#include "v8_joint_dfa_sampler/marked_genbutsu_prepare.hpp"
#include "v8_joint_dfa_sampler/marked_genbutsu_sampling.hpp"
#include "v8_joint_dfa_sampler/marked_genbutsu_face_marginals.hpp"
#include "v8_joint_dfa_sampler/marked_genbutsu_tropical_dp.hpp"
#include "v8_joint_dfa_sampler/marked_genbutsu_terminals.hpp"
#include "v8_joint_dfa_sampler/half_suit_genbutsu_witness.hpp"
#include "v8_joint_dfa_sampler/seat_model_workspace.hpp"
#include "v8_joint_dfa_sampler/seat_model_methods.hpp"
#include "v8_joint_dfa_sampler/seat_model_mixture.hpp"
#include "v8_joint_dfa_sampler/seat_mixture_grad.hpp"
#include "v8_joint_dfa_sampler/joint_dfa_workspace.hpp"
#include "v8_joint_dfa_sampler/exact_rejection_sampler.hpp"
#include "v8_joint_dfa_sampler/bag_max_sum_deletion_bound.hpp"
#include "v8_joint_dfa_sampler/block_max_sum_envelope.hpp"
#include "v8_joint_dfa_sampler/base_max_sum_envelope.hpp"
#include "v8_joint_dfa_sampler/marked_max_sum_envelope.hpp"
#include "v8_joint_dfa_sampler/max_sum_deletion_bound.hpp"
#include "v8_joint_dfa_sampler/scarcity_plan.hpp"
#include "v8_joint_dfa_sampler/scarcity_sampler.hpp"
// clang-format on
