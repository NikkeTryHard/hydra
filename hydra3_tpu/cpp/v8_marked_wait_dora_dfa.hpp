#pragma once
// Exact Marked-Wait Partition, 2-Action 4-Cell Inclusion-Exclusion, Exact Forced-Wait
// Danger Gradient, Zero-Rejection Forced-Wait Sampling (Deep Report #6 Primitive A3),
// and 4-State Saturating Dora DFA {0,1,2,3+} + Exchangeable Red-5 Split & Zero-Rejection
// Forced-Wait High-Dora Sampling (Deep Report #6 Primitive A4) for Hydra3 v8.
//
// Design highlights:
//   - A3 (MarkedWaitPartitionWorkspace):
//       * Shares a single base-G log-scale and scaled face-count weights across G and all
//         subsets G U S (since L(G U S) subseteq L(G), overflow is impossible).
//       * compute_two_action_4cell performs incremental per-group forward DP: toggling face f
//         recomputes only group g(f), and when g(f) != g(g), Z_11 reuses Z_10's g(f) and
//         Z_01's g(g) terminal sums with zero additional suit/honor DP; Kokushi cells are
//         accumulated directly without subtraction.
//       * prepare_forced_wait / sample_forced / compute_forced_danger_grad use commutative
//         group permutation (target groups placed first) together with a subtraction-free
//         exact product Pair-DAG over reachable (u_G, u_Gp) pairs and the 59 valid
//         (agg_G, agg_Gp) inter-group states (since agg_Gp only flips Ok->Forb bits of agg_G).
//         This eliminates both floating-point cancellation loss and dead-branch rounding noise
//         even when prob_forced <= 1e-12, with automatic tropical rescaling on extreme theta.
//   - A4 (MarkedDoraWorkspace):
//       * Extends the marked DFA with the 4-state saturating dora monoid ({0,1,2,3}, min(3,a+b))
//         initialized at min(3, d_meld), plus exact exchangeable red-5 splitting at unseen
//         red-5 faces {4, 13, 22} with optional log-odds tilt delta_red.
//       * Target groups marginalize their Pair-DAG directly to base terminal buckets, avoiding
//         redundant 4-dora suit buffers; all large arrays live on the heap (~620-690 KiB total).
//       * Zero-rejection forced-wait high-dora sampling jointly draws (h34, red_mask3) on the
//         37-tile space with exact telescoping log_q matching eval_log_q_forced_hv to < 1e-13.

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "v8_joint_dfa_sampler.hpp"

// clang-format off
#include "v8_marked_wait_dora_dfa/dora_mwd_types.hpp"
#include "v8_marked_wait_dora_dfa/target_pair_dag.hpp"
#include "v8_marked_wait_dora_dfa/dora_scalar_forward.hpp"
#include "v8_marked_wait_dora_dfa/dora_table_ops.hpp"
#include "v8_marked_wait_dora_dfa/two_action_four_cell_result.hpp"
#include "v8_marked_wait_dora_dfa/marked_wait_partition_workspace.hpp"
#include "v8_marked_wait_dora_dfa/prepare_forced_wait.hpp"
#include "v8_marked_wait_dora_dfa/sample_forced.hpp"
#include "v8_marked_wait_dora_dfa/marked_wait_base_dp.hpp"
#include "v8_marked_wait_dora_dfa/marked_wait_forced_bwd.hpp"
#include "v8_marked_wait_dora_dfa/marked_wait_forced_dp.hpp"
#include "v8_marked_wait_dora_dfa/marked_wait_marginals.hpp"
#include "v8_marked_wait_dora_dfa/marked_dora_workspace.hpp"
#include "v8_marked_wait_dora_dfa/prepare_forced_wait_hv.hpp"
#include "v8_marked_wait_dora_dfa/sample_forced_hv.hpp"
#include "v8_marked_wait_dora_dfa/marked_dora_forward.hpp"
#include "v8_marked_wait_dora_dfa/marked_dora_forced_bwd.hpp"
#include "v8_marked_wait_dora_dfa/marked_dora_base_dp.hpp"
#include "v8_marked_wait_dora_dfa/marked_dora_forced_dp.hpp"
#include "v8_marked_wait_dora_dfa/marked_dora_usable_cap.hpp"
// clang-format on
