#pragma once
// Bit-exact pure-CPU Stage S4 (wire_version=7) fast feature kernels for TPU host pools.
// Leaves shared CUDA header `mahcu/include/mahcu/v73_wire_features.hpp` completely untouched
// (`STACK: 0` on sm_120/sm_90a), while eliminating O(N^2) redundant yaku/shanten/wait/meld
// recomputation on Zen-4/AVX-512 hosts via:
//   - BaseYakuDistCtx: O(1) incremental 16-family YakuDist16V73 removal delta (~18x faster
//     across the 10-13 discards of a 14-tile hand, 100% bit-exact vs compute_yaku_dist16_v73).
//   - Fused compute_v72_and_v73_dama_for_waits: shares yaku_evaluate + score/rank evals
//     between v7.2 DamaWaitV72Out and v7.3 DamaRiichiEvV73Out (zero duplicate yaku_evaluate).
//   - CandFeatFastPrecomp + compute_v73_cand_feat_fast: hoists meld/dora/aka/rank summary,
//     reuses hero_yd on Pass, caches wait_mask/EV across Discard/Tsumogiri/RiichiDiscard,
//     precomputes s_plus_dp[34] + BaseYakuDistCtx for claim lookahead, and uses C++23
//     std::countr_zero/std::popcount for single-cycle Zen-4 TZCNT/POPCNT under -march=native.

// clang-format off
#include "v73_wire_features/shanten_dp.hpp"
#include "v73_wire_features/yaku_ctx.hpp"
#include "v73_wire_features/build_yaku_dist.hpp"
#include "v73_wire_features/eval_yaku_remove.hpp"
#include "v73_wire_features/dama_waits.hpp"
#include "v73_wire_features/cand_feat.hpp"
// clang-format on
