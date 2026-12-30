"""Randomized Moment-Preserving World Compressor (Box-Split Tillé Cube Flight Phase).

Implements exact moment-preserving, martingale-unbiased world sparsification
(`K -> k_target`, e.g. `192 -> 32 + 32`) via exact integer copy splitting plus
box-constrained `[0, 1/k]` Tillé Cube flight phase and Hayakawa-style randomized
tree recombination backed by Gauss-Jordan simplex pivots with lazy column-pivoted
QR refactorization, plus a vectorized Mahjong feature builder and dual-stage
`192 -> 32 + 32` helper for Hydra3 v8 search.

Mathematical invariants guaranteed on every draw:
  1. Exact nonnegativity and unit mass: `weights >= 0.0`, `sum(weights) == 1.0`.
  2. Exact support cap: `count(weights > 0) <= max(k_target, rank([1; phi^T]))`,
     strictly `<= k_target` whenever `D <= k_target - 1`.
  3. Exact pathwise moment preservation: `max |weights @ phi[idx] - p @ phi| < 1e-11`.
  4. Exact martingale unbiasedness: `E[p_tilde] == p` and `E[p_tilde @ U] == p @ U`
     for every nonlinear payoff `U` (even orthogonal to `phi`).
  5. High rollout ESS (`box_split=True` default): heavy worlds receive
     `floor(k * p_i)` independent `1/k` slots (capped at `k - r_eff`), and the
     `[0, 1/k]` box flight phase locks up to `k - r_eff` equal-weight `1/k` slots
     before exact `r_eff`-slot simplex compression of the remaining fractional mass.
"""

from __future__ import annotations

from hydra3_v8.compress.box_flight_1d import (
    _box_flight_1d,
    _box_flight_tableau_window_1d,
    _compress_box_split_1d,
    _retry_rank_cap_flight_1d,
)
from hydra3_v8.compress.box_flight_batch import (
    _batch_box_flight_np,
    _pivotal_sample_batch_np,
)
from hydra3_v8.compress.box_split_hetero import (
    _apply_stratified_slot_order_1d,
    _apply_stratified_slot_order_batch,
    _compress_batch_box_split_hetero_band,
    _prune_globally_collinear_cols,
    _stratify_row_from_desc,
    order_slots_stratified_prefix_np,
)
from hydra3_v8.compress.box_split_same_r import (
    _compress_batch_box_split_same_r,
    _pad_and_sort_output,
    randomized_moment_compress_1d,
)
from hydra3_v8.compress.mahjong_features import (
    _bf16_u16_to_f32,
    _coerce_shortlist_faces,
    _normalize_dealin_loss_per_shortlist,
    _soft_placement_utility_np,
    build_action_diff_compression_features_np,
    build_mahjong_compression_features_np,
    compute_per_action_settlement_control_np,
)
from hydra3_v8.compress.moment_compress import (
    _compress_batch_tree_fast,
    _prepare_batch_phi,
    _randomized_moment_compress_batch_prepared,
    randomized_moment_compress_batch,
)
from hydra3_v8.compress.tableau_1d import (
    _CONST_FEATURE_EPS,
    _CPP_RC_IMPORT_LOCK,
    _CPP_RC_TRIED_IMPORT,
    _DEFAULT_ARENA_PAYOFF,
    _MAX_SHORTLIST,
    _MISSING,
    _PIVOT_REL_TOL,
    _SUM_DRIFT_TOL,
    _TABLEAU_MAX_BOUND,
    _TOK_ALL_SEAT_SLICE,
    _TOK_MATCH_COL_HONBA,
    _TOK_MATCH_COL_KYOTAKU,
    _TOK_MATCH_COL_ROUND_PROG,
    _TOK_MATCH_ROW,
    _TOK_OPP_SEAT_SLICE,
    _TOK_SEAT_COL_IS_DEALER,
    _TOK_SEAT_COL_SCORE,
    _TOK_TILE_COL_IS_EFFECTIVE,
    _TOK_TILE_COL_IS_OWN_WAIT,
    _ZERO_SNAP_EPS,
    _build_tableau_1d,
    _cap_integer_splits_1d,
    _coerce_rng,
    _compress_core_1d,
    _extract_independent_rows,
    _get_cpp_rank_cube_batch,
    _normalize_features_1d,
    _pivotal_sample_1d,
    _reduce_tableau_1d,
    _try_cpp_rank_cube_batch,
    _validate_batch_phi_finite,
)
from hydra3_v8.compress.tree_reduce import (
    _batch_reduce_groups_np,
    _compress_batch_tree_on_M,
)
from hydra3_v8.compress.two_stage import (
    TwoStageCompressionResult,
    compress_worlds_two_stage_np,
    compute_compression_ess_stats,
)

__all__ = [
    "_CONST_FEATURE_EPS",
    "_CPP_RC_IMPORT_LOCK",
    "_CPP_RC_TRIED_IMPORT",
    "_DEFAULT_ARENA_PAYOFF",
    "_MAX_SHORTLIST",
    "_MISSING",
    "_PIVOT_REL_TOL",
    "_SUM_DRIFT_TOL",
    "_TABLEAU_MAX_BOUND",
    "_TOK_ALL_SEAT_SLICE",
    "_TOK_MATCH_COL_HONBA",
    "_TOK_MATCH_COL_KYOTAKU",
    "_TOK_MATCH_COL_ROUND_PROG",
    "_TOK_MATCH_ROW",
    "_TOK_OPP_SEAT_SLICE",
    "_TOK_SEAT_COL_IS_DEALER",
    "_TOK_SEAT_COL_SCORE",
    "_TOK_TILE_COL_IS_EFFECTIVE",
    "_TOK_TILE_COL_IS_OWN_WAIT",
    "_ZERO_SNAP_EPS",
    "TwoStageCompressionResult",
    "_apply_stratified_slot_order_1d",
    "_apply_stratified_slot_order_batch",
    "_batch_box_flight_np",
    "_batch_reduce_groups_np",
    "_bf16_u16_to_f32",
    "_box_flight_1d",
    "_box_flight_tableau_window_1d",
    "_build_tableau_1d",
    "_cap_integer_splits_1d",
    "_coerce_rng",
    "_coerce_shortlist_faces",
    "_compress_batch_box_split_hetero_band",
    "_compress_batch_box_split_same_r",
    "_compress_batch_tree_fast",
    "_compress_batch_tree_on_M",
    "_compress_box_split_1d",
    "_compress_core_1d",
    "_extract_independent_rows",
    "_get_cpp_rank_cube_batch",
    "_normalize_dealin_loss_per_shortlist",
    "_normalize_features_1d",
    "_pad_and_sort_output",
    "_pivotal_sample_1d",
    "_pivotal_sample_batch_np",
    "_prepare_batch_phi",
    "_prune_globally_collinear_cols",
    "_randomized_moment_compress_batch_prepared",
    "_reduce_tableau_1d",
    "_retry_rank_cap_flight_1d",
    "_soft_placement_utility_np",
    "_stratify_row_from_desc",
    "_try_cpp_rank_cube_batch",
    "_validate_batch_phi_finite",
    "build_action_diff_compression_features_np",
    "build_mahjong_compression_features_np",
    "compress_worlds_two_stage_np",
    "compute_compression_ess_stats",
    "compute_per_action_settlement_control_np",
    "order_slots_stratified_prefix_np",
    "randomized_moment_compress_1d",
    "randomized_moment_compress_batch",
]
