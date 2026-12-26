"""Deep Report #4 (Parts II-III, sections 6-11) pre-Phase-2A diagnostics and RL primitives.

Pure-NumPy implementations aligned 1:1 with the machine-verified Lean 4 theorems in
`experiments/lean/HydraProofs/V8UnbiasedExplorationAndFlywheel.lean` (Theorems 75-78):

1. Wave-A Diagnostic #1 (`compute_semantic_gate_metrics`, `decompose_gate_entropy`):
   Conditional binary semantic-gate entropy on Riichi-available, Meld-available, and
   pure-discard turns using MahCu external action IDs (`mahcu/include/mahcu/action.hpp`),
   plus exact policy-entropy chain-rule decomposition.
2. Wave-A Diagnostic #2 (`compute_suffix_collision_census`, `simulate_selfplay_suffix_census`):
   Kyoku-boundary hanchan suffix collision census with zero-sum/relative-to-25000
   quantization, optional dealer-seat rotation canonicalization, and Theorem 77 empirical
   variance-reduction and prefix-suffix recombination estimators.
3. Breakthrough #1 (`single_intervention_importance_weights`, `offpolicy_eval_and_grad`):
   Theorem 75 single-intervention trajectory-mixture importance weights with the exact
   horizon-independent upper bound `0 <= w <= 1 / (1 - eps)`.
4. Breakthrough #2 (`semantic_gate_advantage_and_grad`):
   Theorem 76 propensity-weighted unbiased binary semantic-gate advantage estimator and
   Fisher-preconditioned natural gate logit gradient.
5. Breakthrough #4 (`fit_log_odds_graph_regression`,
   `compute_thm78_policy_improvement_certificate`):
   Theorem 78 connected-graph weighted Laplacian and linear-feature log-odds regression
   with exact KL reduction and local policy-improvement certificates.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

# Exact MahCu external action IDs matching `mahcu/include/mahcu/action.hpp`.
ACTION_DISCARD_FIRST: int = 0
ACTION_DISCARD_LAST: int = 36
ACTION_SELF_KAN_FIRST: int = 37
ACTION_SELF_KAN_LAST: int = 70
ACTION_TSUMOGIRI: int = 71
ACTION_RIICHI_LEGACY: int = 72
ACTION_TSUMO: int = 73
ACTION_RON: int = 74
ACTION_PON: int = 75
ACTION_PON_RED: int = 76
ACTION_OPEN_KAN: int = 77
ACTION_CHI_FIRST: int = 78
ACTION_CHI_LAST: int = 83
ACTION_PASS: int = 84
ACTION_KYUUSHU: int = 85
ACTION_DUMMY: int = 86
ACTION_RIICHI_DISCARD_FIRST: int = 87
ACTION_RIICHI_TSUMOGIRI: int = 124
NUM_ACTIONS_V71: int = 125

PL120_UTILITY: tuple[float, float, float, float] = (1.0, 0.6, 0.0, -1.2)
DEFAULT_BASE_SCORE_PTS: int = 25000
DEFAULT_CENSUS_BIN_WIDTHS: tuple[int, ...] = (100, 200, 500, 1000, 2000)


def is_discard_action_id(action_ids: np.ndarray) -> np.ndarray:
    """Return bool mask for normal discard actions (`0..36` tedashi or `71` tsumogiri)."""
    a = np.asarray(action_ids, dtype=np.int32)
    return ((a >= ACTION_DISCARD_FIRST) & (a <= ACTION_DISCARD_LAST)) | (a == ACTION_TSUMOGIRI)


def is_self_kan_action_id(action_ids: np.ndarray) -> np.ndarray:
    """Return bool mask for self-kan actions (`37..70`, ankan/kakan)."""
    a = np.asarray(action_ids, dtype=np.int32)
    return (a >= ACTION_SELF_KAN_FIRST) & (a <= ACTION_SELF_KAN_LAST)


def is_riichi_action_id(action_ids: np.ndarray) -> np.ndarray:
    """Return bool mask for Riichi actions (legacy `72` or v7.1+ fused `87..124`)."""
    a = np.asarray(action_ids, dtype=np.int32)
    return (a == ACTION_RIICHI_LEGACY) | (
        (a >= ACTION_RIICHI_DISCARD_FIRST) & (a <= ACTION_RIICHI_TSUMOGIRI)
    )


def is_meld_call_action_id(action_ids: np.ndarray) -> np.ndarray:
    """Return bool mask for opponent-discard reaction calls (`75..83`: Pon/OpenKan/Chi)."""
    a = np.asarray(action_ids, dtype=np.int32)
    return (a >= ACTION_PON) & (a <= ACTION_CHI_LAST)


def is_pass_action_id(action_ids: np.ndarray) -> np.ndarray:
    """Return bool mask for `kActionPass` (`84`)."""
    a = np.asarray(action_ids, dtype=np.int32)
    return a == ACTION_PASS


def _logsumexp_masked_2d(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise `log(sum_{j: mask[i, j]} exp(logits[i, j]))` in float64 (`-inf` if empty)."""
    x = np.asarray(logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    has_any = np.any(m, axis=-1)
    safe = np.where(m, x, -np.inf)
    row_max = np.where(has_any, np.max(safe, axis=-1), 0.0)
    shifted = np.where(m, x - row_max[:, None], -np.inf)
    sum_exp = np.sum(np.where(m, np.exp(shifted), 0.0), axis=-1)
    out = np.full((x.shape[0],), -np.inf, dtype=np.float64)
    pos = has_any & (sum_exp > 0.0)
    out[pos] = row_max[pos] + np.log(sum_exp[pos])
    return out


def _logsumexp_1d(values: np.ndarray) -> float:
    """Numerically stable 1D float64 `logsumexp`."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return -math.inf
    vmax = float(np.max(v))
    if not math.isfinite(vmax):
        return vmax
    return vmax + math.log(float(np.sum(np.exp(v - vmax))))


def _masked_entropy_2d(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise categorical entropy `H(softmax(logits | mask))` in nats (0.0 if empty)."""
    x = np.asarray(logits, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    log_z = _logsumexp_masked_2d(x, m)
    valid_row = np.isfinite(log_z)
    log_p = np.where(m & valid_row[:, None], x - log_z[:, None], -np.inf)
    p = np.where(m & valid_row[:, None], np.exp(log_p), 0.0)
    safe_log_p = np.where(p > 0.0, log_p, 0.0)
    return np.sum(-p * safe_log_p, axis=-1)


def _binary_entropy_from_log_odds(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(p, one_minus_p, H_binary)` stably from log-odds `z` in float64."""
    zf = np.asarray(z, dtype=np.float64)
    log_p = -np.logaddexp(0.0, -zf)
    log_q = -np.logaddexp(0.0, zf)
    p = np.exp(log_p)
    q = np.exp(log_q)
    safe_log_p = np.where(p > 0.0, log_p, 0.0)
    safe_log_q = np.where(q > 0.0, log_q, 0.0)
    h_bin = (-p * safe_log_p) + (-q * safe_log_q)
    return p, q, h_bin


def _safe_mean(values: np.ndarray) -> float:
    if values.size == 0:
        return math.nan
    return float(np.mean(values))


@dataclass(frozen=True)
class GateEntropyDecomposition:
    """Exact chain-rule entropy decomposition for a binary semantic gate `G`."""

    gate_mask: np.ndarray
    gate_log_odds: np.ndarray
    p_group: np.ndarray
    h_total: np.ndarray
    h_gate: np.ndarray
    h_cond_pos: np.ndarray
    h_cond_neg: np.ndarray
    h_reconstructed: np.ndarray
    max_abs_err: float


def decompose_gate_entropy(
    logits: np.ndarray,
    legal_mask: np.ndarray,
    group_mask: np.ndarray,
) -> GateEntropyDecomposition:
    """Compute exact policy entropy decomposition on rows where both `G` and `G^c` are legal.

    Verifies the identity `H(pi) = H_gate(p_G) + p_G * H(pi | G=1) + (1 - p_G) * H(pi | G=0)`
    using float64 log-space arithmetic consistent with Lean Theorem 76 (`gateLogOdds`).
    """
    lg = np.asarray(logits, dtype=np.float64)
    leg = np.asarray(legal_mask, dtype=bool)
    grp = np.asarray(group_mask, dtype=bool) & leg
    if lg.ndim != 2 or leg.shape != lg.shape or grp.shape != lg.shape:
        raise ValueError(
            f"logits {lg.shape}, legal_mask {leg.shape}, and group_mask {grp.shape} must be 2D "
            "with identical shapes"
        )
    comp = leg & (~grp)
    active = np.any(grp, axis=-1) & np.any(comp, axis=-1)
    if not bool(np.any(active)):
        empty = np.empty((0,), dtype=np.float64)
        return GateEntropyDecomposition(
            gate_mask=active,
            gate_log_odds=empty,
            p_group=empty,
            h_total=empty,
            h_gate=empty,
            h_cond_pos=empty,
            h_cond_neg=empty,
            h_reconstructed=empty,
            max_abs_err=0.0,
        )

    lg_a = lg[active]
    leg_a = leg[active]
    grp_a = grp[active]
    comp_a = comp[active]

    log_z_pos = _logsumexp_masked_2d(lg_a, grp_a)
    log_z_neg = _logsumexp_masked_2d(lg_a, comp_a)
    z_gate = log_z_pos - log_z_neg
    p_pos, p_neg, h_gate = _binary_entropy_from_log_odds(z_gate)

    h_total = _masked_entropy_2d(lg_a, leg_a)
    h_cond_pos = _masked_entropy_2d(lg_a, grp_a)
    h_cond_neg = _masked_entropy_2d(lg_a, comp_a)
    h_recon = h_gate + p_pos * h_cond_pos + p_neg * h_cond_neg
    max_err = float(np.max(np.abs(h_total - h_recon)))

    return GateEntropyDecomposition(
        gate_mask=active,
        gate_log_odds=z_gate,
        p_group=p_pos,
        h_total=h_total,
        h_gate=h_gate,
        h_cond_pos=h_cond_pos,
        h_cond_neg=h_cond_neg,
        h_reconstructed=h_recon,
        max_abs_err=max_err,
    )


@dataclass(frozen=True)
class SemanticGateMetrics:
    """Wave-A Diagnostic #1 summary for conditional semantic-gate entropies."""

    n_turns: int
    ent_total_mean: float
    n_riichi_gates: int
    ent_riichi_avail: float
    p_riichi_mean: float
    p_riichi_near_boundary_frac: float
    riichi_total_ent_mean: float
    riichi_cond_pos_ent_mean: float
    riichi_cond_neg_ent_mean: float
    riichi_weighted_cond_ent_mean: float
    riichi_decomp_max_abs_err: float
    n_meld_gates: int
    ent_meld_avail: float
    p_call_mean: float
    p_call_near_boundary_frac: float
    meld_total_ent_mean: float
    meld_cond_pos_ent_mean: float
    meld_cond_neg_ent_mean: float
    meld_weighted_cond_ent_mean: float
    meld_decomp_max_abs_err: float
    n_discard_turns: int
    ent_discard_only: float
    n_discard_nonforced_turns: int
    ent_discard_nonforced: float
    boundary_eps: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize metrics to a JSON-friendly dictionary."""
        return asdict(self)


def compute_semantic_gate_metrics(
    logits: np.ndarray,
    legal_mask: np.ndarray,
    cand_action_ids: np.ndarray,
    *,
    boundary_eps: float = 0.05,
    exclude_forced_discards: bool = False,
) -> SemanticGateMetrics:
    """Compute conditional semantic-gate entropies and exact entropy decompositions.

    Args:
        logits: Actor action logits of shape `[N, K]`.
        legal_mask: Boolean or 0/1 mask of legal candidate slots of shape `[N, K]`.
        cand_action_ids: MahCu external action IDs (`0..124`, `-1` pad) of shape `[N, K]`.
        boundary_eps: Probability margin defining near-boundary saturation
            (`min(p_G, 1 - p_G) < boundary_eps`).
        exclude_forced_discards: If True, compute `ent_discard_only` strictly over
            pure-discard turns with at least 2 legal discard choices.
    """
    if not (0.0 < boundary_eps < 0.5):
        raise ValueError(f"boundary_eps must lie in (0, 0.5), got {boundary_eps}")

    lg = np.asarray(logits, dtype=np.float64)
    leg = np.asarray(legal_mask, dtype=bool)
    aids = np.asarray(cand_action_ids, dtype=np.int32)
    if lg.ndim != 2 or leg.shape != lg.shape or aids.shape != lg.shape:
        raise ValueError(
            f"logits {lg.shape}, legal_mask {leg.shape}, cand_action_ids {aids.shape} "
            "must be 2D with identical shapes"
        )

    n_legal = np.sum(leg, axis=-1)
    valid_turns = n_legal > 0
    if not bool(np.any(valid_turns)):
        return SemanticGateMetrics(
            n_turns=0,
            ent_total_mean=math.nan,
            n_riichi_gates=0,
            ent_riichi_avail=math.nan,
            p_riichi_mean=math.nan,
            p_riichi_near_boundary_frac=math.nan,
            riichi_total_ent_mean=math.nan,
            riichi_cond_pos_ent_mean=math.nan,
            riichi_cond_neg_ent_mean=math.nan,
            riichi_weighted_cond_ent_mean=math.nan,
            riichi_decomp_max_abs_err=0.0,
            n_meld_gates=0,
            ent_meld_avail=math.nan,
            p_call_mean=math.nan,
            p_call_near_boundary_frac=math.nan,
            meld_total_ent_mean=math.nan,
            meld_cond_pos_ent_mean=math.nan,
            meld_cond_neg_ent_mean=math.nan,
            meld_weighted_cond_ent_mean=math.nan,
            meld_decomp_max_abs_err=0.0,
            n_discard_turns=0,
            ent_discard_only=math.nan,
            n_discard_nonforced_turns=0,
            ent_discard_nonforced=math.nan,
            boundary_eps=float(boundary_eps),
        )

    lg_v = lg[valid_turns]
    leg_v = leg[valid_turns]
    aids_v = aids[valid_turns]
    n_legal_v = n_legal[valid_turns]

    h_all = _masked_entropy_2d(lg_v, leg_v)

    # Riichi gate: at least one legal Riichi action AND at least one legal non-Riichi action.
    riichi_slots = leg_v & is_riichi_action_id(aids_v)
    riichi_dec = decompose_gate_entropy(lg_v, leg_v, riichi_slots)
    n_rii = int(riichi_dec.p_group.size)
    rii_near = (
        float(np.mean(np.minimum(riichi_dec.p_group, 1.0 - riichi_dec.p_group) < boundary_eps))
        if n_rii > 0
        else math.nan
    )
    rii_wcond = (
        float(
            np.mean(
                riichi_dec.p_group * riichi_dec.h_cond_pos
                + (1.0 - riichi_dec.p_group) * riichi_dec.h_cond_neg
            )
        )
        if n_rii > 0
        else math.nan
    )

    # Meld gate: BOTH Pass (84) AND at least one Chi/Pon/OpenKan call (75..83) are legal.
    call_slots = leg_v & is_meld_call_action_id(aids_v)
    has_pass = np.any(leg_v & is_pass_action_id(aids_v), axis=-1)
    meld_row_mask = has_pass & np.any(call_slots, axis=-1)
    if bool(np.any(meld_row_mask)):
        meld_dec = decompose_gate_entropy(
            lg_v[meld_row_mask], leg_v[meld_row_mask], call_slots[meld_row_mask]
        )
    else:
        meld_dec = decompose_gate_entropy(lg_v[:0], leg_v[:0], call_slots[:0])
    n_meld = int(meld_dec.p_group.size)
    meld_near = (
        float(np.mean(np.minimum(meld_dec.p_group, 1.0 - meld_dec.p_group) < boundary_eps))
        if n_meld > 0
        else math.nan
    )
    meld_wcond = (
        float(
            np.mean(
                meld_dec.p_group * meld_dec.h_cond_pos
                + (1.0 - meld_dec.p_group) * meld_dec.h_cond_neg
            )
        )
        if n_meld > 0
        else math.nan
    )

    # Pure-discard turns: every legal action is a normal discard (0..36 or 71).
    discard_slots = is_discard_action_id(aids_v)
    pure_discard_all = np.all((~leg_v) | discard_slots, axis=-1)
    pure_discard_nonforced = pure_discard_all & (n_legal_v >= 2)
    disc_sel = pure_discard_nonforced if exclude_forced_discards else pure_discard_all

    return SemanticGateMetrics(
        n_turns=int(lg_v.shape[0]),
        ent_total_mean=float(np.mean(h_all)),
        n_riichi_gates=n_rii,
        ent_riichi_avail=_safe_mean(riichi_dec.h_gate),
        p_riichi_mean=_safe_mean(riichi_dec.p_group),
        p_riichi_near_boundary_frac=rii_near,
        riichi_total_ent_mean=_safe_mean(riichi_dec.h_total),
        riichi_cond_pos_ent_mean=_safe_mean(riichi_dec.h_cond_pos),
        riichi_cond_neg_ent_mean=_safe_mean(riichi_dec.h_cond_neg),
        riichi_weighted_cond_ent_mean=rii_wcond,
        riichi_decomp_max_abs_err=riichi_dec.max_abs_err,
        n_meld_gates=n_meld,
        ent_meld_avail=_safe_mean(meld_dec.h_gate),
        p_call_mean=_safe_mean(meld_dec.p_group),
        p_call_near_boundary_frac=meld_near,
        meld_total_ent_mean=_safe_mean(meld_dec.h_total),
        meld_cond_pos_ent_mean=_safe_mean(meld_dec.h_cond_pos),
        meld_cond_neg_ent_mean=_safe_mean(meld_dec.h_cond_neg),
        meld_weighted_cond_ent_mean=meld_wcond,
        meld_decomp_max_abs_err=meld_dec.max_abs_err,
        n_discard_turns=int(np.sum(disc_sel)),
        ent_discard_only=_safe_mean(h_all[disc_sel]),
        n_discard_nonforced_turns=int(np.sum(pure_discard_nonforced)),
        ent_discard_nonforced=_safe_mean(h_all[pure_discard_nonforced]),
        boundary_eps=float(boundary_eps),
    )


def quantize_scores_zero_sum(
    scores_4: np.ndarray,
    bin_pts: int,
    *,
    base_score_pts: int = DEFAULT_BASE_SCORE_PTS,
    enforce_zero_sum: bool = True,
) -> np.ndarray:
    """Quantize `[M, 4]` scores relative to 25000 while preserving exact bin-sum conservation.

    Uses exact integer Hamilton (largest-remainder) apportionment so that
    `sum_p q_p == round(sum_p (s_p - 25000) / bin_pts)` holds identically (zero-sum
    whenever `sum_p s_p == 100000`) and `bin_pts = 100` is exact for all MahCu states.
    """
    b = int(bin_pts)
    if b <= 0:
        raise ValueError(f"bin_pts must be positive, got {bin_pts}")
    sc = np.asarray(scores_4, dtype=np.int64)
    if sc.ndim != 2 or sc.shape[1] != 4:
        raise ValueError(f"scores_4 must have shape (M, 4), got {sc.shape}")
    if sc.shape[0] == 0:
        return np.empty((0, 4), dtype=np.int64)

    rel = sc - np.int64(base_score_pts)
    if not enforce_zero_sum:
        return np.rint(rel.astype(np.float64) / float(b)).astype(np.int64)

    q_floor = np.floor_divide(rel, b)
    rem = rel - q_floor * b
    sum_rel = np.sum(rel, axis=-1)
    target_sum = np.rint(sum_rel.astype(np.float64) / float(b)).astype(np.int64)
    deficit = target_sum - np.sum(q_floor, axis=-1)

    # Sort descending by exact integer remainder with deterministic seat-index tie-break.
    seat_idx = np.arange(4, dtype=np.int64)[None, :]
    order = np.argsort(-rem * 4 + seat_idx, axis=-1)
    ranks = np.empty_like(order)
    rows = np.arange(sc.shape[0], dtype=np.intp)[:, None]
    ranks[rows, order] = seat_idx
    bump = (ranks < deficit[:, None]).astype(np.int64)
    return q_floor + bump


def rotate_seat_rows_to_dealer(values_4: np.ndarray, dealer_seat: np.ndarray) -> np.ndarray:
    """Cyclically rotate `[M, 4]` array so column 0 is each row's current dealer seat."""
    arr = np.asarray(values_4)
    d = np.asarray(dealer_seat, dtype=np.int64) % 4
    if arr.ndim != 2 or arr.shape[1] != 4 or d.shape != (arr.shape[0],):
        raise ValueError(
            f"values_4 {arr.shape} must be (M, 4) and dealer_seat {d.shape} must be (M,)"
        )
    if arr.shape[0] == 0:
        return arr.copy()
    rows = np.arange(arr.shape[0], dtype=np.intp)[:, None]
    cols = (d[:, None] + np.arange(4, dtype=np.int64)[None, :]) % 4
    return arr[rows, cols]


@dataclass(frozen=True)
class SuffixCollisionCensus:
    """Wave-A Diagnostic #2 output for kyoku-boundary hanchan suffix collisions."""

    bin_pts: int
    rotate_to_dealer: bool
    enforce_zero_sum: bool
    total_states: int
    unique_keys: int
    collision_frac: float
    pair_eligible_frac: float
    mean_bucket_size: float
    mean_colliding_bucket_size: float
    max_bucket_size: int
    effective_recombination_mult: float
    effective_recombination_mult_capped: float
    max_partners_cap: int | None
    mean_y_raw: float | None
    mean_y_recombined: float | None
    var_raw: float | None
    var_recombined: float | None
    var_within: float | None
    var_reduction_factor: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize census statistics to a JSON-friendly dictionary."""
        return asdict(self)


def compute_suffix_collision_census(
    round_idx: np.ndarray,
    honba: np.ndarray,
    riichi_sticks: np.ndarray,
    scores_4: np.ndarray,
    *,
    bin_pts: int = 100,
    rotate_to_dealer: bool = True,
    dealer_seat: np.ndarray | None = None,
    enforce_zero_sum: bool = True,
    terminal_utilities: np.ndarray | None = None,
    trajectory_ids: np.ndarray | None = None,
    max_partners_cap: int | None = None,
) -> SuffixCollisionCensus:
    """Measure kyoku-boundary state collisions and Theorem 77 empirical variance reduction.

    Note that `bin_pts = 100` corresponds to exact, unbiased boundary-key matching under
    MahCu 100-pt rules (Theorem 77); coarser bins (`200..2000`) are sensitivity probes only.
    """
    r_arr = np.asarray(round_idx, dtype=np.int64)
    h_arr = np.asarray(honba, dtype=np.int64)
    k_arr = np.asarray(riichi_sticks, dtype=np.int64)
    sc_arr = np.asarray(scores_4, dtype=np.int64)
    m = int(r_arr.shape[0])
    if r_arr.ndim != 1 or h_arr.shape != (m,) or k_arr.shape != (m,) or sc_arr.shape != (m, 4):
        raise ValueError(
            f"Expected shapes round_idx({m},), honba({m},), riichi_sticks({m},), "
            f"scores_4({m}, 4); got {r_arr.shape}, {h_arr.shape}, {k_arr.shape}, {sc_arr.shape}"
        )
    if max_partners_cap is not None and int(max_partners_cap) < 0:
        raise ValueError(f"max_partners_cap must be >= 0, got {max_partners_cap}")

    if m == 0:
        return SuffixCollisionCensus(
            bin_pts=int(bin_pts),
            rotate_to_dealer=bool(rotate_to_dealer),
            enforce_zero_sum=bool(enforce_zero_sum),
            total_states=0,
            unique_keys=0,
            collision_frac=0.0,
            pair_eligible_frac=0.0,
            mean_bucket_size=0.0,
            mean_colliding_bucket_size=0.0,
            max_bucket_size=0,
            effective_recombination_mult=0.0,
            effective_recombination_mult_capped=0.0,
            max_partners_cap=max_partners_cap,
            mean_y_raw=None,
            mean_y_recombined=None,
            var_raw=None,
            var_recombined=None,
            var_within=None,
            var_reduction_factor=None,
        )

    d_seat = (
        np.asarray(dealer_seat, dtype=np.int64) % 4 if dealer_seat is not None else np.mod(r_arr, 4)
    )
    if d_seat.shape != (m,):
        raise ValueError(f"dealer_seat must have shape ({m},), got {d_seat.shape}")

    sc_canon = rotate_seat_rows_to_dealer(sc_arr, d_seat) if rotate_to_dealer else sc_arr
    q_scores = quantize_scores_zero_sum(
        sc_canon, int(bin_pts), enforce_zero_sum=bool(enforce_zero_sum)
    )
    keys = np.column_stack([r_arr, h_arr, k_arr, q_scores])
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv_1d = inverse.reshape(-1)
    n_unique = int(counts.shape[0])

    coll_buckets = counts >= 2
    n_coll_states = int(np.sum(counts[coll_buckets]))
    collision_frac = float(n_coll_states) / float(m)

    if trajectory_ids is None:
        pair_eligible_frac = collision_frac
    else:
        tids = np.asarray(trajectory_ids, dtype=np.int64)
        if tids.shape != (m,):
            raise ValueError(f"trajectory_ids must have shape ({m},), got {tids.shape}")
        # A state is pair-eligible iff its bucket contains >= 2 distinct trajectory IDs.
        order = np.argsort(inv_1d, kind="mergesort")
        sorted_inv = inv_1d[order]
        sorted_tid = tids[order]
        splits = np.flatnonzero(np.diff(sorted_inv)) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [m]))
        elig_states = 0
        for s_i, e_i in zip(starts.tolist(), ends.tolist()):
            if e_i - s_i >= 2 and np.unique(sorted_tid[s_i:e_i]).size >= 2:
                elig_states += e_i - s_i
        pair_eligible_frac = float(elig_states) / float(m)

    mean_bucket_size = float(m) / float(n_unique)
    mean_coll_bucket = float(np.mean(counts[coll_buckets])) if bool(np.any(coll_buckets)) else 0.0
    max_bucket = int(np.max(counts))
    cnt_f = counts.astype(np.float64)
    partners = np.maximum(cnt_f - 1.0, 0.0)
    eff_mult = float(np.sum(cnt_f * partners)) / float(m)
    if max_partners_cap is not None:
        eff_mult_capped = float(
            np.sum(cnt_f * np.minimum(partners, float(max_partners_cap)))
        ) / float(m)
    else:
        eff_mult_capped = eff_mult

    mean_y_raw: float | None = None
    mean_y_rec: float | None = None
    var_raw: float | None = None
    var_rec: float | None = None
    var_within: float | None = None
    var_red: float | None = None

    if terminal_utilities is not None:
        y_arr = np.asarray(terminal_utilities, dtype=np.float64)
        if y_arr.ndim == 1 and y_arr.shape[0] == m:
            y_aligned = y_arr[:, None]
        elif y_arr.ndim == 2 and y_arr.shape == (m, 4):
            y_aligned = rotate_seat_rows_to_dealer(y_arr, d_seat) if rotate_to_dealer else y_arr
        else:
            raise ValueError(
                f"terminal_utilities must have shape ({m},) or ({m}, 4), got {y_arr.shape}"
            )
        n_cols = int(y_aligned.shape[1])
        bucket_means = np.zeros((n_unique, n_cols), dtype=np.float64)
        for c in range(n_cols):
            bucket_means[:, c] = (
                np.bincount(inv_1d, weights=y_aligned[:, c], minlength=n_unique) / cnt_f
            )
        y_rec = bucket_means[inv_1d]
        mean_y_raw = float(np.mean(y_aligned))
        mean_y_rec = float(np.mean(y_rec))
        v_raw = float(np.mean(np.var(y_aligned, axis=0)))
        v_rec = float(np.mean(np.var(y_rec, axis=0)))
        v_in = float(np.mean((y_aligned - y_rec) ** 2))
        var_raw = v_raw
        var_rec = v_rec
        var_within = v_in
        var_red = (v_rec / v_raw) if v_raw > 0.0 else 1.0

    return SuffixCollisionCensus(
        bin_pts=int(bin_pts),
        rotate_to_dealer=bool(rotate_to_dealer),
        enforce_zero_sum=bool(enforce_zero_sum),
        total_states=m,
        unique_keys=n_unique,
        collision_frac=collision_frac,
        pair_eligible_frac=pair_eligible_frac,
        mean_bucket_size=mean_bucket_size,
        mean_colliding_bucket_size=mean_coll_bucket,
        max_bucket_size=max_bucket,
        effective_recombination_mult=eff_mult,
        effective_recombination_mult_capped=eff_mult_capped,
        max_partners_cap=max_partners_cap,
        mean_y_raw=mean_y_raw,
        mean_y_recombined=mean_y_rec,
        var_raw=var_raw,
        var_recombined=var_rec,
        var_within=var_within,
        var_reduction_factor=var_red,
    )


def compute_suffix_collision_census_sweep(
    round_idx: np.ndarray,
    honba: np.ndarray,
    riichi_sticks: np.ndarray,
    scores_4: np.ndarray,
    *,
    bin_widths: Sequence[int] = DEFAULT_CENSUS_BIN_WIDTHS,
    rotate_to_dealer: bool = True,
    dealer_seat: np.ndarray | None = None,
    enforce_zero_sum: bool = True,
    terminal_utilities: np.ndarray | None = None,
    trajectory_ids: np.ndarray | None = None,
    max_partners_cap: int | None = None,
) -> dict[int, SuffixCollisionCensus]:
    """Run `compute_suffix_collision_census` across a sequence of score bin widths."""
    return {
        int(w): compute_suffix_collision_census(
            round_idx,
            honba,
            riichi_sticks,
            scores_4,
            bin_pts=int(w),
            rotate_to_dealer=rotate_to_dealer,
            dealer_seat=dealer_seat,
            enforce_zero_sum=enforce_zero_sum,
            terminal_utilities=terminal_utilities,
            trajectory_ids=trajectory_ids,
            max_partners_cap=max_partners_cap,
        )
        for w in bin_widths
    }


@dataclass(frozen=True)
class Thm77VarianceTheory:
    """Closed-form Theorem 77 expectation and variance comparison for bucket size `n`."""

    n: int
    mean: float
    var_ord: float
    var_rec: float
    var_diff: float
    interaction_ratio: float


def thm77_theoretical_variances(
    n: int,
    mu_s: float,
    mu_y: float,
    sigma_s: float,
    sigma_y: float,
) -> Thm77VarianceTheory:
    """Compute exact Theorem 77 closed-form variances for `g_ord` vs `g_rec`."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if sigma_s < 0.0 or sigma_y < 0.0:
        raise ValueError("sigma_s and sigma_y must be nonnegative")
    nf = float(n)
    s2 = sigma_s * sigma_s
    y2 = sigma_y * sigma_y
    main_term = (mu_y * mu_y * s2 + mu_s * mu_s * y2) / nf
    inter_ord = (s2 * y2) / nf
    inter_rec = (s2 * y2) / (nf * nf)
    return Thm77VarianceTheory(
        n=int(n),
        mean=float(mu_s * mu_y),
        var_ord=main_term + inter_ord,
        var_rec=main_term + inter_rec,
        var_diff=(s2 * y2) * (nf - 1.0) / (nf * nf),
        interaction_ratio=(inter_rec / inter_ord) if inter_ord > 0.0 else 1.0,
    )


def suffix_recombination_gradient_estimates(
    bucket_ids: np.ndarray,
    prefix_scores: np.ndarray,
    suffix_returns: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ordinary `(1/M) sum S_i Y_i` and Thm 77 recombined `(1/M) sum S_i Ybar_{k(i)}`."""
    b_ids = np.asarray(bucket_ids, dtype=np.int64)
    s_arr = np.asarray(prefix_scores, dtype=np.float64)
    y_arr = np.asarray(suffix_returns, dtype=np.float64)
    m = int(b_ids.shape[0])
    if b_ids.ndim != 1 or y_arr.shape != (m,) or s_arr.shape[0] != m:
        raise ValueError(
            f"Shape mismatch: bucket_ids={b_ids.shape}, prefix_scores={s_arr.shape}, "
            f"suffix_returns={y_arr.shape}"
        )
    if m == 0:
        empty = np.zeros(s_arr.shape[1:], dtype=np.float64)
        return empty, empty.copy()

    _, inv, cnt = np.unique(b_ids, return_inverse=True, return_counts=True)
    y_bucket_mean = np.bincount(inv, weights=y_arr, minlength=cnt.size) / cnt.astype(np.float64)
    y_rec = y_bucket_mean[inv]
    if s_arr.ndim == 1:
        g_ord = np.asarray(float(np.mean(s_arr * y_arr)), dtype=np.float64)
        g_rec = np.asarray(float(np.mean(s_arr * y_rec)), dtype=np.float64)
        return g_ord, g_rec
    g_ord = np.mean(s_arr * y_arr[:, None], axis=0)
    g_rec = np.mean(s_arr * y_rec[:, None], axis=0)
    return g_ord, g_rec


def _sample_synthetic_kyoku_states(
    n_hanchans: int,
    seed: int,
    *,
    max_round_idx: int | None = None,
    include_initial_east1: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate zero-sum Mahjong kyoku-start states in pure NumPy for fast offline testing."""
    rng = np.random.default_rng(int(seed))
    # Common non-dealer / dealer Ron, Tsumo, and exhaustive draw transfer sizes (100-pt units).
    ron_transfers = np.array(
        [1000, 1300, 2000, 2600, 3900, 5200, 7700, 8000, 12000], dtype=np.int64
    )
    tsumo_child = np.array([300, 500, 700, 1000, 1300, 2000, 3000], dtype=np.int64)
    u4 = np.asarray(PL120_UTILITY, dtype=np.float64)

    rec_round: list[int] = []
    rec_honba: list[int] = []
    rec_sticks: list[int] = []
    rec_scores: list[list[int]] = []
    rec_tid: list[int] = []
    rec_util: list[list[float]] = []

    for h_id in range(int(n_hanchans)):
        scores = np.array([25000, 25000, 25000, 25000], dtype=np.int64)
        rnd = 0
        honba = 0
        sticks = 0
        ep_start = len(rec_round)

        if include_initial_east1:
            rec_round.append(rnd)
            rec_honba.append(honba)
            rec_sticks.append(sticks)
            rec_scores.append(scores.tolist())
            rec_tid.append(h_id)

        for _ in range(32):
            dealer = rnd % 4
            # Optional Riichi declarations (0..2 seats)
            n_rii = int(rng.choice([0, 1, 2], p=[0.45, 0.42, 0.13]))
            if n_rii > 0:
                rii_seats = rng.choice(4, size=n_rii, replace=False)
                for rs in rii_seats.tolist():
                    if scores[rs] >= 1000:
                        scores[rs] -= 1000
                        sticks += 1

            outcome = int(rng.choice([0, 1, 2], p=[0.50, 0.28, 0.22]))
            if outcome == 0:
                # Ron
                winner = int(rng.integers(0, 4))
                loser = int((winner + int(rng.integers(1, 4))) % 4)
                base = int(rng.choice(ron_transfers))
                pay = base + 300 * honba
                scores[loser] -= pay
                scores[winner] += pay + 1000 * sticks
                sticks = 0
                if winner == dealer:
                    honba += 1
                else:
                    rnd += 1
                    honba = 0
            elif outcome == 1:
                # Tsumo
                winner = int(rng.integers(0, 4))
                c_pay = int(rng.choice(tsumo_child))
                if winner == dealer:
                    each = c_pay * 2 + 100 * honba
                    for p in range(4):
                        if p != dealer:
                            scores[p] -= each
                    scores[dealer] += 3 * each + 1000 * sticks
                    sticks = 0
                    honba += 1
                else:
                    d_pay = c_pay * 2 + 100 * honba
                    o_pay = c_pay + 100 * honba
                    for p in range(4):
                        if p == dealer:
                            scores[p] -= d_pay
                        elif p != winner:
                            scores[p] -= o_pay
                    scores[winner] += d_pay + 2 * o_pay + 1000 * sticks
                    sticks = 0
                    rnd += 1
                    honba = 0
            else:
                # Exhaustive draw (noten payments preserve exact sum)
                n_ten = int(rng.choice([0, 1, 2, 3, 4], p=[0.20, 0.35, 0.30, 0.12, 0.03]))
                if 1 <= n_ten <= 3:
                    ten_seats = rng.choice(4, size=n_ten, replace=False)
                    is_ten = np.zeros(4, dtype=bool)
                    is_ten[ten_seats] = True
                    gain = 3000 // n_ten
                    loss = 3000 // (4 - n_ten)
                    for p in range(4):
                        scores[p] += gain if is_ten[p] else -loss
                    dealer_ten = bool(is_ten[dealer])
                else:
                    dealer_ten = n_ten == 4
                honba += 1
                if not dealer_ten:
                    rnd += 1

            # Standard hanchan termination check (busted or past South 4 with >= 30000).
            if bool(np.any(scores < 0)) or (rnd >= 8 and int(np.max(scores)) >= 30000) or rnd >= 12:
                break
            if max_round_idx is None or rnd <= int(max_round_idx):
                rec_round.append(rnd)
                rec_honba.append(honba)
                rec_sticks.append(sticks)
                rec_scores.append(scores.tolist())
                rec_tid.append(h_id)

        # Final ranking with kamicha (lower seat index) tie-break and PL120 utility.
        order = np.lexsort((np.arange(4, dtype=np.int64), -scores))
        seat_util = np.empty(4, dtype=np.float64)
        for rank_i, seat_i in enumerate(order.tolist()):
            seat_util[seat_i] = u4[rank_i]
        seat_util_list = seat_util.tolist()
        rec_util.extend([seat_util_list] * (len(rec_round) - ep_start))

    if not rec_round:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.int64),
            np.empty((0, 4), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
        )
    return (
        np.asarray(rec_round, dtype=np.int64),
        np.asarray(rec_honba, dtype=np.int64),
        np.asarray(rec_sticks, dtype=np.int64),
        np.asarray(rec_scores, dtype=np.int64),
        np.asarray(rec_util, dtype=np.float64),
        np.asarray(rec_tid, dtype=np.int64),
    )


def _try_import_mahcu_tpu_ext() -> Any | None:
    """Attempt to import `_mahcu_tpu_ext` from `sys.path` or `build/hydra3-tpu`."""
    try:
        import _mahcu_tpu_ext  # type: ignore[import-not-found]

        return _mahcu_tpu_ext
    except ImportError:
        repo_root = Path(__file__).resolve().parents[1]
        cand_dir = repo_root / "build" / "hydra3-tpu"
        if cand_dir.is_dir() and str(cand_dir) not in sys.path:
            sys.path.insert(0, str(cand_dir))
            try:
                import _mahcu_tpu_ext  # type: ignore[import-not-found]

                return _mahcu_tpu_ext
            except ImportError:
                return None
        return None


def _sample_mahcu_ext_kyoku_states(
    ext_mod: Any,
    n_hanchans: int,
    seed: int,
    *,
    tables_dir: str | Path = "mahcu/assets",
    batch_size: int = 64,
    max_round_idx: int | None = None,
    include_initial_east1: bool = False,
    num_threads: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample real kyoku-start states from `_mahcu_tpu_ext` using a uniform legal policy."""
    t_path = Path(tables_dir)
    if not t_path.is_dir():
        t_path = Path(__file__).resolve().parents[1] / tables_dir
    if not t_path.is_dir():
        raise FileNotFoundError(f"MahCu tables_dir not found: {t_path}")

    bsz = max(1, min(int(batch_size), int(n_hanchans)))
    pool = ext_mod.MahCuTpuPool(
        str(t_path),
        batch_per_cohort=bsz,
        num_cohorts=1,
        num_threads=int(num_threads),
        seed=int(seed),
    )
    pool.reset_cohort(0, encode_priv=False, skip_compact=True, encode_belief=False)
    v = pool.views(0)
    rng = np.random.default_rng(int(seed) ^ 0x5EEDBEEF)
    u4 = np.asarray(PL120_UTILITY, dtype=np.float64)

    pending: list[list[tuple[int, int, int, int, list[int]]]] = [[] for _ in range(bsz)]
    if include_initial_east1:
        rk = np.asarray(v["round_key"], dtype=np.int64)
        sc = np.asarray(v["scores4"], dtype=np.int64) * 100
        dl = np.asarray(v["round_dealer"], dtype=np.int64)
        ky = np.asarray(v["kyotaku"], dtype=np.int64)
        for g in range(bsz):
            pending[g].append(
                (int(rk[g] >> 8), int(rk[g] & 0xFF), int(ky[g]), int(dl[g]), sc[g].tolist())
            )

    rec_round: list[int] = []
    rec_honba: list[int] = []
    rec_sticks: list[int] = []
    rec_dealer: list[int] = []
    rec_scores: list[list[int]] = []
    rec_util: list[list[float]] = []
    rec_tid: list[int] = []

    completed = 0
    max_steps = max(4000, int(n_hanchans) * 600 // bsz)
    for _ in range(max_steps):
        if completed >= int(n_hanchans):
            break
        lc = np.asarray(v["legal_counts"], dtype=np.int32)
        aid_bk = np.asarray(v["cand_action_id_bk"], dtype=np.int32)
        safe_lc = np.maximum(lc, 1)
        picks = (rng.random(bsz) * safe_lc).astype(np.int32)
        picks = np.minimum(picks, safe_lc - 1)
        actions = aid_bk[np.arange(bsz), picks]
        actions = np.ascontiguousarray(np.where(lc > 0, actions, 0), dtype=np.int32)
        pool.step_and_encode(
            0,
            actions,
            encode_priv=False,
            auto_reset=True,
            skip_compact=True,
            stop_at_kyoku=False,
            compute_aivat=False,
            encode_belief=False,
        )
        kd = np.asarray(v["kyoku_done"], dtype=np.uint8)
        td = np.asarray(v["term_done"], dtype=np.uint8)
        rk = np.asarray(v["round_key"], dtype=np.int64)
        sc = np.asarray(v["scores4"], dtype=np.int64) * 100
        dl = np.asarray(v["round_dealer"], dtype=np.int64)
        ky = np.asarray(v["kyotaku"], dtype=np.int64)
        tr = np.asarray(v["term_rank4"], dtype=np.int64)

        for g in np.flatnonzero(td != 0).tolist():
            if completed >= int(n_hanchans):
                break
            ranks_g = np.clip(tr[g], 0, 3)
            util_g = u4[ranks_g].tolist()
            tid = completed
            completed += 1
            for r_i, h_i, k_i, d_i, s_i in pending[g]:
                rec_round.append(r_i)
                rec_honba.append(h_i)
                rec_sticks.append(k_i)
                rec_dealer.append(d_i)
                rec_scores.append(s_i)
                rec_util.append(util_g)
                rec_tid.append(tid)
            pending[g].clear()
            if include_initial_east1 and completed < int(n_hanchans):
                pending[g].append(
                    (int(rk[g] >> 8), int(rk[g] & 0xFF), int(ky[g]), int(dl[g]), sc[g].tolist())
                )

        for g in np.flatnonzero((kd != 0) & (td == 0)).tolist():
            r_val = int(rk[g] >> 8)
            if max_round_idx is None or r_val <= int(max_round_idx):
                pending[g].append(
                    (r_val, int(rk[g] & 0xFF), int(ky[g]), int(dl[g]), sc[g].tolist())
                )

    if not rec_round:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 4), dtype=np.int64),
            np.empty((0, 4), dtype=np.float64),
            np.empty((0,), dtype=np.int64),
        )
    return (
        np.asarray(rec_round, dtype=np.int64),
        np.asarray(rec_honba, dtype=np.int64),
        np.asarray(rec_sticks, dtype=np.int64),
        np.asarray(rec_dealer, dtype=np.int64),
        np.asarray(rec_scores, dtype=np.int64),
        np.asarray(rec_util, dtype=np.float64),
        np.asarray(rec_tid, dtype=np.int64),
    )


@dataclass(frozen=True)
class SimulatedCensusReport:
    """Output of `simulate_selfplay_suffix_census` across configured bin widths."""

    source: str
    n_hanchans: int
    n_states: int
    census_by_bin: dict[int, SuffixCollisionCensus]

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to a JSON-friendly dictionary."""
        return {
            "source": self.source,
            "n_hanchans": self.n_hanchans,
            "n_states": self.n_states,
            "census_by_bin": {str(k): v.to_dict() for k, v in self.census_by_bin.items()},
        }


def simulate_selfplay_suffix_census(
    *,
    n_hanchans: int = 256,
    seed: int = 2026,
    bin_widths: Sequence[int] = DEFAULT_CENSUS_BIN_WIDTHS,
    rotate_to_dealer: bool = True,
    max_round_idx: int | None = None,
    include_initial_east1: bool = False,
    use_mahcu_ext: Literal["auto", "always", "never"] = "auto",
    tables_dir: str | Path = "mahcu/assets",
    batch_size: int = 64,
    num_threads: int = 4,
    states: dict[str, np.ndarray] | None = None,
) -> SimulatedCensusReport:
    """Run kyoku-boundary suffix collision census on provided arrays, `_mahcu_tpu_ext`, or NumPy.

    When `states` is provided, expects keys `round_idx`, `honba`, `riichi_sticks`, `scores_4`,
    and optional `dealer_seat`, `terminal_utilities`, `trajectory_ids`.
    """
    if states is not None:
        r_arr = np.asarray(states["round_idx"], dtype=np.int64)
        h_arr = np.asarray(states["honba"], dtype=np.int64)
        k_arr = np.asarray(states["riichi_sticks"], dtype=np.int64)
        sc_arr = np.asarray(states["scores_4"], dtype=np.int64)
        d_arr = states.get("dealer_seat")
        u_arr = states.get("terminal_utilities")
        t_arr = states.get("trajectory_ids")
        source = "provided_arrays"
    else:
        ext_mod = None if use_mahcu_ext == "never" else _try_import_mahcu_tpu_ext()
        if ext_mod is not None:
            r_arr, h_arr, k_arr, d_arr, sc_arr, u_arr, t_arr = _sample_mahcu_ext_kyoku_states(
                ext_mod,
                n_hanchans=n_hanchans,
                seed=seed,
                tables_dir=tables_dir,
                batch_size=batch_size,
                max_round_idx=max_round_idx,
                include_initial_east1=include_initial_east1,
                num_threads=num_threads,
            )
            source = "mahcu_tpu_ext"
        elif use_mahcu_ext == "always":
            raise ImportError(
                "_mahcu_tpu_ext is not importable in the current Python environment; "
                "use use_mahcu_ext='auto' or 'never' for pure-NumPy mode."
            )
        else:
            r_arr, h_arr, k_arr, sc_arr, u_arr, t_arr = _sample_synthetic_kyoku_states(
                n_hanchans=n_hanchans,
                seed=seed,
                max_round_idx=max_round_idx,
                include_initial_east1=include_initial_east1,
            )
            d_arr = None
            source = "synthetic_numpy"

    sweep = compute_suffix_collision_census_sweep(
        r_arr,
        h_arr,
        k_arr,
        sc_arr,
        bin_widths=bin_widths,
        rotate_to_dealer=rotate_to_dealer,
        dealer_seat=d_arr,
        terminal_utilities=u_arr,
        trajectory_ids=t_arr,
    )
    return SimulatedCensusReport(
        source=source,
        n_hanchans=int(n_hanchans),
        n_states=int(r_arr.shape[0]),
        census_by_bin=sweep,
    )


@dataclass(frozen=True)
class SingleInterventionISResult:
    """Theorem 75 single-intervention trajectory importance-sampling bundle."""

    weights: np.ndarray
    q_ratio: np.ndarray
    eps: float
    theoretical_max_weight: float
    observed_max_weight: float
    mean_weight: float
    ess: float
    ess_frac: float
    bound_satisfied: bool


def sample_single_intervention_step(
    rng: np.random.Generator,
    lam: np.ndarray,
    eps: float,
) -> np.ndarray:
    """Draw at most one intervention step index `tau` (`-1` if none) per trajectory.

    Uses one uniform draw per trajectory against cumulative predictable budgets
    `eps * lam[i, t]` (Report #4 section 7, Lean Theorem 75).
    """
    if not (0.0 <= eps < 1.0):
        raise ValueError(f"eps must lie in [0, 1), got {eps}")
    lam_f = np.asarray(lam, dtype=np.float64)
    if lam_f.ndim != 2:
        raise ValueError(f"lam must have shape (N, T), got {lam_f.shape}")
    if bool(np.any(lam_f < 0.0)):
        raise ValueError("Predictable step budgets lam must be nonnegative")
    if bool(np.any(np.sum(lam_f, axis=-1) > 1.0 + 1.0e-9)):
        raise ValueError("Row sums of predictable budgets lam must be <= 1")

    n, t_len = int(lam_f.shape[0]), int(lam_f.shape[1])
    u = rng.random(n)
    cdf = np.cumsum(float(eps) * lam_f, axis=-1)
    hit = u[:, None] < cdf
    any_hit = np.any(hit, axis=-1)
    first_idx = np.argmax(hit, axis=-1).astype(np.int64)
    return np.where(any_hit & (t_len > 0), first_idx, -1)


def single_intervention_importance_weights(
    pi_a: np.ndarray,
    u_a: np.ndarray,
    eps: float,
    *,
    lam: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> SingleInterventionISResult:
    """Compute exact Theorem 75 single-intervention trajectory importance weights.

    Supports both:
      - 1D `[N]` single chosen intervention step `tau` (`lam_tau = 1`), where
        `w = pi_tau / ((1 - eps) * pi_tau + eps * u_tau)`.
      - 2D `[N, T]` multi-step predictable budgets `lam` (`sum_t lam_t <= 1`), where
        `q_ratio = (1 - eps) + eps * ((1 - sum_t lam_t) + sum_t lam_t * (u_t / pi_t))`
        and `w = 1 / q_ratio`.

    Guarantees `0 <= w <= 1 / (1 - eps)` independent of horizon `T` and `min(pi_a)`.
    """
    eps_f = float(eps)
    if not (0.0 <= eps_f < 1.0):
        raise ValueError(f"eps must lie in [0, 1), got {eps}")
    pi = np.asarray(pi_a, dtype=np.float64)
    u = np.asarray(u_a, dtype=np.float64)
    if pi.shape != u.shape or pi.ndim not in (1, 2):
        raise ValueError(f"pi_a {pi.shape} and u_a {u.shape} must match and be 1D or 2D")
    if not (bool(np.all(np.isfinite(pi))) and bool(np.all(np.isfinite(u)))):
        raise ValueError("pi_a and u_a must be finite")
    if bool(np.any(pi < 0.0)) or bool(np.any(u < 0.0)):
        raise ValueError("pi_a and u_a must be nonnegative")

    max_bound = 1.0 / (1.0 - eps_f)

    if pi.ndim == 1:
        if lam is not None or valid_mask is not None:
            raise ValueError("lam and valid_mask are only valid for 2D [N, T] inputs")
        denom = (1.0 - eps_f) * pi + eps_f * u
        if bool(np.any(denom <= 0.0)):
            raise ValueError("Mixture probability (1 - eps) * pi + eps * u must be > 0")
        safe_pi = np.where(pi > 0.0, pi, 1.0)
        w = np.where(pi > 0.0, pi / denom, 0.0)
        q_ratio = np.where(pi > 0.0, denom / safe_pi, np.inf)
    else:
        n, t_len = int(pi.shape[0]), int(pi.shape[1])
        vmask = (
            np.ones((n, t_len), dtype=bool)
            if valid_mask is None
            else np.asarray(valid_mask, dtype=bool)
        )
        if vmask.shape != (n, t_len):
            raise ValueError(f"valid_mask must have shape {(n, t_len)}, got {vmask.shape}")
        if lam is None:
            n_val = np.maximum(np.sum(vmask, axis=-1, keepdims=True), 1)
            lam_f = np.where(vmask, 1.0 / n_val.astype(np.float64), 0.0)
        else:
            lam_f = np.asarray(lam, dtype=np.float64)
            if lam_f.shape != (n, t_len):
                raise ValueError(f"lam must have shape {(n, t_len)}, got {lam_f.shape}")
            if not bool(np.all(np.isfinite(lam_f))):
                raise ValueError("Predictable step budgets lam must be finite")
            lam_f = np.where(vmask, lam_f, 0.0)
        if bool(np.any(lam_f < 0.0)):
            raise ValueError("Predictable step budgets lam must be nonnegative")
        lam_sum = np.sum(lam_f, axis=-1)
        if bool(np.any(lam_sum > 1.0 + 1.0e-9)):
            raise ValueError("Row sums of predictable budgets lam must be <= 1")

        active_step = vmask & (lam_f > 0.0)
        zero_pi_supported = (eps_f > 0.0) & active_step & (pi == 0.0) & (u > 0.0)
        zero_both = vmask & (pi == 0.0) & (~zero_pi_supported)
        if bool(np.any(zero_both)):
            raise ValueError("Encountered valid trajectory step with zero target and behavior mass")
        if bool(np.any(np.sum(zero_pi_supported, axis=-1) > 1)):
            raise ValueError(
                "Single-intervention mixture cannot support >= 2 zero-pi steps in one trajectory"
            )

        if eps_f == 0.0:
            q_fin = np.ones((n,), dtype=np.float64)
            q_ratio = q_fin.copy()
            w = np.ones((n,), dtype=np.float64)
        else:
            safe_pi = np.where(active_step & (pi > 0.0), pi, 1.0)
            with np.errstate(over="ignore"):
                r_step = np.where(active_step & (pi > 0.0), u / safe_pi, 0.0)
            # Exact Lean Theorem 75 formula: qRatio = (1 - eps) + eps * ((1 - sum lam) + sum lam * r).
            rem_budget = np.maximum(1.0 - lam_sum, 0.0)
            q_fin = (1.0 - eps_f) + eps_f * (rem_budget + np.sum(lam_f * r_step, axis=-1))
            has_inf = np.any(zero_pi_supported, axis=-1)
            q_ratio = np.where(has_inf, np.inf, q_fin)
            w = np.where(has_inf, 0.0, 1.0 / q_fin)

    n_traj = int(w.shape[0])
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w * w))
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    ess_frac = (ess / float(n_traj)) if n_traj > 0 else 0.0
    obs_max = float(np.max(w)) if n_traj > 0 else 0.0
    bound_ok = bool(np.all((w >= 0.0) & (w <= max_bound + 1.0e-12)))

    return SingleInterventionISResult(
        weights=w,
        q_ratio=q_ratio,
        eps=eps_f,
        theoretical_max_weight=max_bound,
        observed_max_weight=obs_max,
        mean_weight=(sum_w / float(n_traj)) if n_traj > 0 else 0.0,
        ess=ess,
        ess_frac=ess_frac,
        bound_satisfied=bound_ok,
    )


def full_horizon_importance_weights(
    pi_a: np.ndarray,
    u_a: np.ndarray,
    eps: float,
    *,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Compute naive every-step importance weights `prod_t pi_t / q_t`, ESS, and ESS fraction."""
    eps_f = float(eps)
    if not (0.0 <= eps_f < 1.0):
        raise ValueError(f"eps must lie in [0, 1), got {eps}")
    pi = np.asarray(pi_a, dtype=np.float64)
    u = np.asarray(u_a, dtype=np.float64)
    if pi.ndim != 2 or pi.shape != u.shape:
        raise ValueError(f"pi_a {pi.shape} and u_a {u.shape} must be matching 2D arrays")
    vmask = (
        np.ones(pi.shape, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    )
    q = (1.0 - eps_f) * pi + eps_f * u
    if bool(np.any(vmask & (q <= 0.0))):
        raise ValueError("Every valid step must have strictly positive mixture probability q")
    zero_pi = np.any(vmask & (pi <= 0.0), axis=-1)
    safe_pi = np.where(vmask & (pi > 0.0), pi, 1.0)
    safe_q = np.where(vmask & (q > 0.0), q, 1.0)
    log_w = np.sum(np.where(vmask, np.log(safe_pi) - np.log(safe_q), 0.0), axis=-1)
    w = np.where(zero_pi, 0.0, np.exp(np.minimum(log_w, 700.0)))
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w * w))
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    ess_frac = (ess / float(w.shape[0])) if w.shape[0] > 0 else 0.0
    return w, ess, ess_frac


@dataclass(frozen=True)
class OffPolicyEstimate:
    """Unbiased off-policy value and gradient estimates from trajectory importance weights."""

    value_unbiased: float
    value_se: float
    value_self_normalized: float
    grad_unbiased: np.ndarray | None
    grad_se: np.ndarray | None
    ess: float
    ess_frac: float


def offpolicy_eval_and_grad(
    weights: np.ndarray,
    returns: np.ndarray,
    score_vecs: np.ndarray | None = None,
) -> OffPolicyEstimate:
    """Evaluate unbiased importance-weighted return and policy gradient estimators."""
    w = np.asarray(weights, dtype=np.float64)
    r = np.asarray(returns, dtype=np.float64)
    if w.ndim != 1 or r.shape != w.shape:
        raise ValueError(f"weights {w.shape} and returns {r.shape} must be matching 1D arrays")
    n = int(w.shape[0])
    if n == 0:
        raise ValueError("weights and returns must be nonempty")

    wr = w * r
    val_unb = float(np.mean(wr))
    val_se = float(np.std(wr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    sum_w = float(np.sum(w))
    val_sn = float(np.sum(wr) / sum_w) if sum_w > 0.0 else 0.0
    sum_w2 = float(np.sum(w * w))
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    ess_frac = ess / float(n)

    grad_unb: np.ndarray | None = None
    grad_se: np.ndarray | None = None
    if score_vecs is not None:
        s = np.asarray(score_vecs, dtype=np.float64)
        if s.shape[0] != n or s.ndim not in (1, 2):
            raise ValueError(f"score_vecs must have shape ({n},) or ({n}, D), got {s.shape}")
        if s.ndim == 1:
            g_samp = wr * s
            grad_unb = np.asarray(float(np.mean(g_samp)), dtype=np.float64)
            grad_se = np.asarray(
                float(np.std(g_samp, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
                dtype=np.float64,
            )
        else:
            g_samp = wr[:, None] * s
            grad_unb = np.mean(g_samp, axis=0)
            grad_se = (
                np.std(g_samp, axis=0, ddof=1) / math.sqrt(n)
                if n > 1
                else np.zeros((s.shape[1],), dtype=np.float64)
            )

    return OffPolicyEstimate(
        value_unbiased=val_unb,
        value_se=val_se,
        value_self_normalized=val_sn,
        grad_unbiased=grad_unb,
        grad_se=grad_se,
        ess=ess,
        ess_frac=ess_frac,
    )


def semantic_gate_log_odds_and_prob(
    logits: np.ndarray,
    legal_mask: np.ndarray,
    group_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Thm 76 gate log-odds `z_G`, prob `p_G = sigmoid(z_G)`, and Fisher `F`."""
    dec = decompose_gate_entropy(logits, legal_mask, group_mask)
    if not bool(np.all(dec.gate_mask)):
        raise ValueError("Every row must have at least one legal action inside and outside group G")
    p_g = dec.p_group
    fisher = p_g * (1.0 - p_g)
    return dec.gate_log_odds, p_g, fisher


def apply_semantic_gate_logit_shift(
    logits: np.ndarray,
    group_mask: np.ndarray,
    delta: np.ndarray | float,
) -> np.ndarray:
    """Apply Theorem 76 group-logit shift `l + delta * 1_G` on flat action logits."""
    lg = np.asarray(logits, dtype=np.float64)
    grp = np.asarray(group_mask, dtype=bool)
    if lg.shape != grp.shape:
        raise ValueError(f"logits {lg.shape} and group_mask {grp.shape} must match")
    d = np.asarray(delta, dtype=np.float64)
    if d.ndim == 1 and lg.ndim == 2 and d.shape[0] == lg.shape[0]:
        d = d[:, None]
    return np.where(grp, lg + d, lg)


@dataclass(frozen=True)
class SemanticGateGradResult:
    """Theorem 76 unbiased binary gate advantage and vanilla vs Fisher-natural gradients."""

    delta_hat: np.ndarray
    fisher: np.ndarray
    grad_vanilla: np.ndarray
    grad_natural: np.ndarray
    mean_delta_hat: float
    se_delta_hat: float
    mean_grad_vanilla: float
    mean_grad_natural: float


def semantic_gate_advantage_and_grad(
    g_taken: np.ndarray,
    y_return: np.ndarray,
    baseline: np.ndarray | float,
    p_gate: np.ndarray | float,
    *,
    propensity: np.ndarray | float = 0.5,
) -> SemanticGateGradResult:
    """Compute exact Theorem 76 binary gate advantage, vanilla logit grad, and natural logit grad.

    For balanced randomized gate intervention (`propensity = 0.5`):
        `Delta_hat = 2 * (2 * G - 1) * (Y - B)`
    For general propensity `q in (0, 1)`:
        `Delta_hat = (G / q - (1 - G) / (1 - q)) * (Y - B)`
    Vanilla logit gradient: `g_vanilla = p * (1 - p) * Delta_hat`.
    Fisher-preconditioned natural logit gradient: `g_natural = F^{-1} * g_vanilla = Delta_hat`.
    """
    g = np.asarray(g_taken, dtype=np.float64)
    y = np.asarray(y_return, dtype=np.float64)
    if g.ndim != 1 or y.shape != g.shape:
        raise ValueError(f"g_taken {g.shape} and y_return {y.shape} must be matching 1D arrays")
    if not bool(np.all((g == 0.0) | (g == 1.0))):
        raise ValueError("g_taken must contain only binary indicators {0, 1}")

    b = np.broadcast_to(np.asarray(baseline, dtype=np.float64), g.shape)
    p = np.broadcast_to(np.asarray(p_gate, dtype=np.float64), g.shape)
    q = np.broadcast_to(np.asarray(propensity, dtype=np.float64), g.shape)
    if not bool(np.all(np.isfinite(y))) or not bool(np.all(np.isfinite(b))):
        raise ValueError("y_return and baseline must be finite")
    if bool(np.any((~np.isfinite(p)) | (p <= 0.0) | (p >= 1.0))):
        raise ValueError("p_gate must be finite and lie strictly in (0, 1)")
    if bool(np.any((~np.isfinite(q)) | (q <= 0.0) | (q >= 1.0))):
        raise ValueError("propensity q must be finite and lie strictly in (0, 1)")

    if bool(np.all(q == 0.5)):
        coeff = 2.0 * (2.0 * g - 1.0)
    else:
        coeff = (g / q) - ((1.0 - g) / (1.0 - q))

    delta_hat = coeff * (y - b)
    fisher = p * (1.0 - p)
    grad_vanilla = fisher * delta_hat
    grad_natural = delta_hat.copy()

    n = int(g.shape[0])
    mean_d = float(np.mean(delta_hat)) if n > 0 else math.nan
    se_d = float(np.std(delta_hat, ddof=1) / math.sqrt(n)) if n > 1 else 0.0

    return SemanticGateGradResult(
        delta_hat=delta_hat,
        fisher=fisher,
        grad_vanilla=grad_vanilla,
        grad_natural=grad_natural,
        mean_delta_hat=mean_d,
        se_delta_hat=se_d,
        mean_grad_vanilla=float(np.mean(grad_vanilla)) if n > 0 else math.nan,
        mean_grad_natural=float(np.mean(grad_natural)) if n > 0 else math.nan,
    )


@dataclass(frozen=True)
class Thm78Certificate:
    """Exact Theorem 78 local KL policy-improvement identity and oscillation certificate."""

    eta: float
    kl_new_old: float
    kl_old_new: float
    sym_kl: float
    tv_distance: float
    residual: np.ndarray
    residual_osc: float
    eta_value_gain: float
    residual_inner: float
    identity_abs_err: float
    lower_bound: float
    certified_nonnegative: bool


def _compute_thm78_certificate_from_log_probs(
    log_p_new: np.ndarray,
    log_p_old: np.ndarray,
    q_values: np.ndarray,
    *,
    eta: float = 1.0,
) -> Thm78Certificate:
    """Compute Theorem 78 certificate stably from normalized log-probabilities."""
    lp_new = np.asarray(log_p_new, dtype=np.float64)
    lp_old = np.asarray(log_p_old, dtype=np.float64)
    q = np.asarray(q_values, dtype=np.float64)
    if lp_new.ndim != 1 or lp_old.shape != lp_new.shape or q.shape != lp_new.shape:
        raise ValueError("log_p_new, log_p_old, and q_values must be matching 1D arrays")
    if lp_new.size == 0:
        raise ValueError("Action space must be nonempty")
    if not (
        bool(np.all(np.isfinite(lp_new)))
        and bool(np.all(np.isfinite(lp_old)))
        and bool(np.all(np.isfinite(q)))
    ):
        raise ValueError("log_p_new, log_p_old, and q_values must be finite")

    p_new = np.exp(lp_new)
    p_old = np.exp(lp_old)
    p_new = p_new / float(np.sum(p_new))
    p_old = p_old / float(np.sum(p_old))

    eta_f = float(eta)
    log_ratio = lp_new - lp_old
    kl_no = float(np.sum(p_new * log_ratio))
    kl_on = float(np.sum(p_old * (-log_ratio)))
    sym_kl = kl_no + kl_on
    diff = p_new - p_old
    tv = 0.5 * float(np.sum(np.abs(diff)))
    residual = log_ratio - eta_f * q
    osc = float(np.max(residual) - np.min(residual))
    eta_gain = eta_f * float(np.dot(diff, q))
    res_inner = float(np.dot(diff, residual))
    id_err = abs(eta_gain - (sym_kl - res_inner))
    lower_bound = sym_kl - tv * osc

    return Thm78Certificate(
        eta=eta_f,
        kl_new_old=kl_no,
        kl_old_new=kl_on,
        sym_kl=sym_kl,
        tv_distance=tv,
        residual=residual,
        residual_osc=osc,
        eta_value_gain=eta_gain,
        residual_inner=res_inner,
        identity_abs_err=id_err,
        lower_bound=lower_bound,
        certified_nonnegative=bool(lower_bound >= -1.0e-12),
    )


def compute_thm78_policy_improvement_certificate(
    pi_new: np.ndarray,
    pi_old: np.ndarray,
    q_values: np.ndarray,
    *,
    eta: float = 1.0,
) -> Thm78Certificate:
    """Verify Theorem 78 part 3 local KL policy-improvement identity and TV-oscillation bound.

    Exact identity:
        `eta * <pi_new - pi_old, Q> = sym_kl - <pi_new - pi_old, e>`
    where `sym_kl = KL(pi_new || pi_old) + KL(pi_old || pi_new)` and
    `e_a = log(pi_new(a) / pi_old(a)) - eta * Q_a`, with certified lower bound:
        `eta * <pi_new - pi_old, Q> >= sym_kl - TV * osc(e)`.
    """
    p_new = np.asarray(pi_new, dtype=np.float64)
    p_old = np.asarray(pi_old, dtype=np.float64)
    q = np.asarray(q_values, dtype=np.float64)
    if p_new.ndim != 1 or p_old.shape != p_new.shape or q.shape != p_new.shape:
        raise ValueError("pi_new, pi_old, and q_values must be matching 1D arrays")
    if p_new.size == 0:
        raise ValueError("Action space must be nonempty")
    if bool(np.any(p_new <= 0.0)) or bool(np.any(p_old <= 0.0)):
        raise ValueError("pi_new and pi_old must have strictly positive support")
    p_new = p_new / float(np.sum(p_new))
    p_old = p_old / float(np.sum(p_old))

    eta_f = float(eta)
    log_ratio = np.log(p_new) - np.log(p_old)
    kl_no = float(np.sum(p_new * log_ratio))
    kl_on = float(np.sum(p_old * (-log_ratio)))
    sym_kl = kl_no + kl_on
    diff = p_new - p_old
    tv = 0.5 * float(np.sum(np.abs(diff)))
    residual = log_ratio - eta_f * q
    osc = float(np.max(residual) - np.min(residual))
    eta_gain = eta_f * float(np.dot(diff, q))
    res_inner = float(np.dot(diff, residual))
    id_err = abs(eta_gain - (sym_kl - res_inner))
    lower_bound = sym_kl - tv * osc

    return Thm78Certificate(
        eta=eta_f,
        kl_new_old=kl_no,
        kl_old_new=kl_on,
        sym_kl=sym_kl,
        tv_distance=tv,
        residual=residual,
        residual_osc=osc,
        eta_value_gain=eta_gain,
        residual_inner=res_inner,
        identity_abs_err=id_err,
        lower_bound=lower_bound,
        certified_nonnegative=bool(lower_bound >= -1.0e-12),
    )


@dataclass(frozen=True)
class LogOddsRootProblem:
    """Single-root partial-shortlist log-odds regression specification (Theorem 78)."""

    z_old: np.ndarray
    shortlist: np.ndarray
    edges: np.ndarray | None = None
    pi_target: np.ndarray | None = None
    edge_targets: np.ndarray | None = None
    edge_weights: np.ndarray | None = None
    root_weight: float = 1.0
    features: np.ndarray | None = None
    q_values: np.ndarray | None = None
    eta: float = 1.0


@dataclass(frozen=True)
class LogOddsRegressionResult:
    """Result of weighted graph Laplacian or linear-feature log-odds regression."""

    mode: Literal["laplacian", "linear"]
    z_new_list: list[np.ndarray]
    d_list: list[np.ndarray]
    weights_w: np.ndarray | None
    edge_loss_old: float
    edge_loss_new: float
    kl_old: float
    kl_new: float
    delta_kl: float
    kl_old_full: float
    kl_new_full: float
    delta_kl_full: float
    kl_old_per_root: np.ndarray
    kl_new_per_root: np.ndarray
    delta_kl_per_root: np.ndarray
    connected_per_root: np.ndarray
    num_components_per_root: np.ndarray
    all_connected: bool
    thm78_certificates: list[Thm78Certificate | None]


def _softmax_1d(logits: np.ndarray) -> np.ndarray:
    lg = np.asarray(logits, dtype=np.float64)
    lse = _logsumexp_1d(lg)
    return np.exp(lg - lse)


def _kl_target_to_logits(
    pi_s: np.ndarray,
    logits: np.ndarray,
    shortlist: np.ndarray,
    *,
    full_space: bool,
) -> float:
    """Compute exact `KL(pi_S || softmax(logits))` (either restricted to `S` or full action set)."""
    lg = np.asarray(logits, dtype=np.float64)
    lse = _logsumexp_1d(lg) if full_space else _logsumexp_1d(lg[shortlist])
    log_q_s = lg[shortlist] - lse
    pos = pi_s > 0.0
    return max(0.0, float(np.sum(pi_s[pos] * (np.log(pi_s[pos]) - log_q_s[pos]))))


def _connected_components(
    num_nodes: int, edges_loc: np.ndarray, weights: np.ndarray
) -> list[list[int]]:
    adj: list[list[int]] = [[] for _ in range(num_nodes)]
    for idx in range(int(edges_loc.shape[0])):
        if float(weights[idx]) <= 0.0:
            continue
        u, v = int(edges_loc[idx, 0]), int(edges_loc[idx, 1])
        if u != v:
            adj[u].append(v)
            adj[v].append(u)

    visited = [False] * num_nodes
    comps: list[list[int]] = []
    for start in range(num_nodes):
        if visited[start]:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nb in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    queue.append(nb)
        comps.append(sorted(comp))
    return comps


def _parse_root_problem(
    root: LogOddsRootProblem,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    float,
]:
    z_old = np.asarray(root.z_old, dtype=np.float64)
    if z_old.ndim != 1 or z_old.size == 0:
        raise ValueError(f"z_old must be a nonempty 1D array, got shape {z_old.shape}")
    m = int(z_old.size)

    sl = np.asarray(root.shortlist, dtype=np.int64)
    if sl.ndim != 1 or sl.size == 0:
        raise ValueError("shortlist must be a nonempty 1D index array")
    if bool(np.any((sl < 0) | (sl >= m))) or np.unique(sl).size != sl.size:
        raise ValueError(f"shortlist must contain unique indices in [0, {m}), got {sl}")
    s_len = int(sl.size)
    pos_map = {int(a): i for i, a in enumerate(sl.tolist())}

    if root.root_weight <= 0.0:
        raise ValueError(f"root_weight must be > 0, got {root.root_weight}")

    q_s: np.ndarray | None = None
    if root.q_values is not None:
        q_in = np.asarray(root.q_values, dtype=np.float64)
        if q_in.shape == (m,):
            q_s = q_in[sl]
        elif q_in.shape == (s_len,):
            q_s = q_in
        else:
            raise ValueError(f"q_values must have shape ({m},) or ({s_len},), got {q_in.shape}")

    pi_s: np.ndarray | None = None
    if root.pi_target is not None:
        pt = np.asarray(root.pi_target, dtype=np.float64)
        if pt.shape == (s_len,):
            pi_s = pt.copy()
        elif pt.shape == (m,):
            out_mask = np.ones(m, dtype=bool)
            out_mask[sl] = False
            if bool(np.any(pt[out_mask] > 1.0e-12)):
                raise ValueError("pi_target has positive mass outside shortlist S_r")
            pi_s = pt[sl].copy()
        else:
            raise ValueError(f"pi_target must have shape ({s_len},) or ({m},), got {pt.shape}")
        if bool(np.any(pi_s < 0.0)) or float(np.sum(pi_s)) <= 0.0:
            raise ValueError("pi_target must be nonnegative with positive sum")
        pi_s = pi_s / float(np.sum(pi_s))
    elif q_s is not None:
        pi_s = _softmax_1d(z_old[sl] + float(root.eta) * q_s)

    if root.edges is None:
        if s_len >= 2:
            edges_glob = np.column_stack([np.full(s_len - 1, sl[0], dtype=np.int64), sl[1:]])
        else:
            edges_glob = np.empty((0, 2), dtype=np.int64)
    else:
        edges_glob = np.asarray(root.edges, dtype=np.int64)
        if edges_glob.ndim != 2 or edges_glob.shape[1] != 2:
            raise ValueError(f"edges must have shape (E, 2), got {edges_glob.shape}")

    n_e = int(edges_glob.shape[0])
    edges_loc = np.empty((n_e, 2), dtype=np.int64)
    for idx in range(n_e):
        a_g, b_g = int(edges_glob[idx, 0]), int(edges_glob[idx, 1])
        if a_g not in pos_map or b_g not in pos_map:
            raise ValueError(
                f"Edge ({a_g}, {b_g}) references action outside shortlist {sl.tolist()}"
            )
        edges_loc[idx, 0] = pos_map[a_g]
        edges_loc[idx, 1] = pos_map[b_g]

    if root.edge_weights is None:
        e_w = np.ones((n_e,), dtype=np.float64)
    else:
        e_w = np.asarray(root.edge_weights, dtype=np.float64)
        if e_w.shape != (n_e,) or bool(np.any(e_w < 0.0)):
            raise ValueError("edge_weights must be nonnegative with shape (E,)")

    if root.edge_targets is not None:
        t_shift = np.asarray(root.edge_targets, dtype=np.float64)
        if t_shift.shape != (n_e,):
            raise ValueError(f"edge_targets must have shape ({n_e},), got {t_shift.shape}")
    elif q_s is not None:
        t_shift = (
            float(root.eta) * (q_s[edges_loc[:, 0]] - q_s[edges_loc[:, 1]])
            if n_e > 0
            else np.empty((0,), dtype=np.float64)
        )
    elif pi_s is not None:
        if n_e > 0:
            p_a = pi_s[edges_loc[:, 0]]
            p_b = pi_s[edges_loc[:, 1]]
            if bool(np.any(p_a <= 0.0)) or bool(np.any(p_b <= 0.0)):
                raise ValueError("Edge endpoints require strictly positive pi_target")
            z_a = z_old[edges_glob[:, 0]]
            z_b = z_old[edges_glob[:, 1]]
            t_shift = (np.log(p_a) - np.log(p_b)) - (z_a - z_b)
        else:
            t_shift = np.empty((0,), dtype=np.float64)
    else:
        raise ValueError("Each root requires at least one of pi_target, edge_targets, or q_values")

    return z_old, sl, edges_glob, edges_loc, e_w, t_shift, pi_s, float(root.root_weight)


def _solve_laplacian_root(
    z_old: np.ndarray,
    sl: np.ndarray,
    edges_loc: np.ndarray,
    edge_weights: np.ndarray,
    t_shift: np.ndarray,
    comps: list[list[int]],
    *,
    preserve_shortlist_mass: bool,
) -> np.ndarray:
    """Closed-form weighted graph Laplacian projection on each connected component of `S_r`."""
    d_full = np.zeros_like(z_old, dtype=np.float64)
    s_len = int(sl.size)
    d_sl = np.zeros((s_len,), dtype=np.float64)

    for comp in comps:
        k = len(comp)
        if k <= 1:
            continue
        comp_idx = {node: ci for ci, node in enumerate(comp)}
        lap = np.zeros((k, k), dtype=np.float64)
        rhs = np.zeros((k,), dtype=np.float64)
        for e_i in range(int(edges_loc.shape[0])):
            w_e = float(edge_weights[e_i])
            if w_e <= 0.0:
                continue
            u, v = int(edges_loc[e_i, 0]), int(edges_loc[e_i, 1])
            if u in comp_idx and v in comp_idx and u != v:
                cu, cv = comp_idx[u], comp_idx[v]
                t_e = float(t_shift[e_i])
                lap[cu, cu] += w_e
                lap[cv, cv] += w_e
                lap[cu, cv] -= w_e
                lap[cv, cu] -= w_e
                rhs[cu] += w_e * t_e
                rhs[cv] -= w_e * t_e

        # Ground node 0 (`d_c[0] = 0`); reduced Laplacian is SPD on every connected component.
        d_c = np.zeros((k,), dtype=np.float64)
        try:
            d_c[1:] = np.linalg.solve(lap[1:, 1:], rhs[1:])
        except np.linalg.LinAlgError:
            d_c[1:] = np.linalg.lstsq(lap[1:, 1:], rhs[1:], rcond=None)[0]

        comp_glob = sl[comp]
        if preserve_shortlist_mass:
            c_shift = _logsumexp_1d(z_old[comp_glob]) - _logsumexp_1d(z_old[comp_glob] + d_c)
            d_c = d_c + c_shift
        else:
            d_c = d_c - float(np.mean(d_c))
        d_sl[comp] = d_c

    d_full[sl] = d_sl
    return d_full


def fit_log_odds_graph_regression(
    roots: LogOddsRootProblem | Sequence[LogOddsRootProblem],
    *,
    mode: Literal["auto", "laplacian", "linear"] = "auto",
    ridge: float = 0.0,
    anchor_to_old: bool = True,
    preserve_shortlist_mass: bool = True,
) -> LogOddsRegressionResult:
    """Solve Theorem 78 weighted log-odds graph regression and compute exact KL certificates.

    Supports both:
      - `mode="laplacian"`: exact closed-form per-root weighted graph Laplacian least squares
        on each connected component of `(S_r, E_r)` with optional shortlist partition preservation.
      - `mode="linear"`: joint weighted ridge/LS feature projection (`z_new = z_old + Phi @ w`
        when `anchor_to_old=True`, or `z_new = Phi @ w` when `anchor_to_old=False`).
    """
    root_list = [roots] if isinstance(roots, LogOddsRootProblem) else list(roots)
    if not root_list:
        raise ValueError("roots must be nonempty")
    if ridge < 0.0:
        raise ValueError(f"ridge must be >= 0, got {ridge}")

    parsed = [_parse_root_problem(r) for r in root_list]
    has_all_feat = all(r.features is not None for r in root_list)
    if mode == "auto":
        resolved_mode: Literal["laplacian", "linear"] = "linear" if has_all_feat else "laplacian"
    elif mode == "linear":
        if not has_all_feat:
            raise ValueError("mode='linear' requires features on every LogOddsRootProblem")
        resolved_mode = "linear"
    elif mode == "laplacian":
        resolved_mode = "laplacian"
    else:
        raise ValueError(f"Unknown mode {mode!r}; expected 'auto', 'laplacian', or 'linear'")

    comps_list: list[list[list[int]]] = []
    connected_arr = np.zeros((len(root_list),), dtype=bool)
    num_comp_arr = np.zeros((len(root_list),), dtype=np.int64)
    for i, (_, sl, _, edges_loc, e_w, _, _, _) in enumerate(parsed):
        comps = _connected_components(int(sl.size), edges_loc, e_w)
        comps_list.append(comps)
        num_comp_arr[i] = len(comps)
        connected_arr[i] = len(comps) == 1

    z_new_list: list[np.ndarray] = []
    d_list: list[np.ndarray] = []
    weights_w: np.ndarray | None = None

    if resolved_mode == "laplacian":
        for i, (z_old, sl, _, edges_loc, e_w, t_shift, _, _) in enumerate(parsed):
            assert t_shift is not None
            d_r = _solve_laplacian_root(
                z_old,
                sl,
                edges_loc,
                e_w,
                t_shift,
                comps_list[i],
                preserve_shortlist_mass=preserve_shortlist_mass,
            )
            d_list.append(d_r)
            z_new_list.append(z_old + d_r)
    else:
        feat_list: list[np.ndarray] = []
        d_dim: int | None = None
        for r, (z_old, _, _, _, _, _, _, _) in zip(root_list, parsed):
            assert r.features is not None
            phi = np.asarray(r.features, dtype=np.float64)
            if phi.ndim != 2 or phi.shape[0] != z_old.shape[0]:
                raise ValueError(f"features must have shape ({z_old.shape[0]}, D), got {phi.shape}")
            if d_dim is None:
                d_dim = int(phi.shape[1])
            elif int(phi.shape[1]) != d_dim:
                raise ValueError(
                    f"All roots must share feature dimension D={d_dim}, got {phi.shape[1]}"
                )
            feat_list.append(phi)
        assert d_dim is not None

        x_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []
        w_rows: list[np.ndarray] = []
        for phi, (z_old, _, edges_glob, _, e_w, t_shift, _, r_w) in zip(feat_list, parsed):
            assert t_shift is not None
            if edges_glob.shape[0] == 0:
                continue
            diff_phi = phi[edges_glob[:, 0]] - phi[edges_glob[:, 1]]
            target_e = (
                t_shift
                if anchor_to_old
                else t_shift + (z_old[edges_glob[:, 0]] - z_old[edges_glob[:, 1]])
            )
            x_rows.append(diff_phi)
            y_rows.append(target_e)
            w_rows.append(r_w * e_w)

        if not x_rows or d_dim == 0:
            weights_w = np.zeros((d_dim,), dtype=np.float64)
        else:
            x_mat = np.concatenate(x_rows, axis=0)
            y_vec = np.concatenate(y_rows, axis=0)
            sw = np.sqrt(np.concatenate(w_rows, axis=0))
            xw = x_mat * sw[:, None]
            yw = y_vec * sw
            if ridge > 0.0:
                gram = xw.T @ xw + float(ridge) * np.eye(d_dim, dtype=np.float64)
                weights_w = np.linalg.solve(gram, xw.T @ yw)
            else:
                weights_w = np.linalg.lstsq(xw, yw, rcond=None)[0]

        for phi, (z_old, _, _, _, _, _, _, _) in zip(feat_list, parsed):
            pred = phi @ weights_w
            if anchor_to_old:
                d_r = pred
                z_new = z_old + pred
            else:
                z_new = pred
                d_r = z_new - z_old
            d_list.append(d_r)
            z_new_list.append(z_new)

    # Evaluate exact edge losses, shortlist/full KL certificates, and Theorem 78 certificates.
    edge_loss_old = 0.0
    edge_loss_new = 0.0
    edge_w_tot = 0.0
    n_roots = len(root_list)
    kl_old_r = np.full((n_roots,), math.nan, dtype=np.float64)
    kl_new_r = np.full((n_roots,), math.nan, dtype=np.float64)
    kl_old_full_r = np.full((n_roots,), math.nan, dtype=np.float64)
    kl_new_full_r = np.full((n_roots,), math.nan, dtype=np.float64)
    root_w_arr = np.zeros((n_roots,), dtype=np.float64)
    certs: list[Thm78Certificate | None] = []

    for i, (r, (z_old, sl, edges_glob, _, e_w, t_shift, pi_s, r_w)) in enumerate(
        zip(root_list, parsed)
    ):
        assert t_shift is not None
        z_new = z_new_list[i]
        d_r = d_list[i]
        root_w_arr[i] = r_w

        if edges_glob.shape[0] > 0:
            w_eff = r_w * e_w
            a_idx, b_idx = edges_glob[:, 0], edges_glob[:, 1]
            diff_d = d_r[a_idx] - d_r[b_idx]
            edge_loss_old += 0.5 * float(np.sum(w_eff * (t_shift**2)))
            edge_loss_new += 0.5 * float(np.sum(w_eff * ((diff_d - t_shift) ** 2)))
            edge_w_tot += float(np.sum(w_eff))

        if pi_s is not None:
            kl_old_r[i] = _kl_target_to_logits(pi_s, z_old, sl, full_space=False)
            kl_new_r[i] = _kl_target_to_logits(pi_s, z_new, sl, full_space=False)
            kl_old_full_r[i] = _kl_target_to_logits(pi_s, z_old, sl, full_space=True)
            kl_new_full_r[i] = _kl_target_to_logits(pi_s, z_new, sl, full_space=True)

            log_p_old = z_old[sl] - _logsumexp_1d(z_old[sl])
            log_p_new = z_new[sl] - _logsumexp_1d(z_new[sl])
            if r.q_values is not None:
                q_in = np.asarray(r.q_values, dtype=np.float64)
                q_s = q_in[sl] if q_in.shape[0] == z_old.shape[0] else q_in
                cert_eta = float(r.eta)
            elif bool(np.all(pi_s > 0.0)):
                # Implied effective Q-potential on S_r: eta * Q_eff = log(pi_S / pi_old(.|S)).
                q_s = np.log(pi_s) - log_p_old
                cert_eta = 1.0
            else:
                q_s = None
                cert_eta = 1.0

            if q_s is not None:
                certs.append(
                    _compute_thm78_certificate_from_log_probs(
                        log_p_new, log_p_old, q_s, eta=cert_eta
                    )
                )
            else:
                certs.append(None)
        else:
            certs.append(None)

    if edge_w_tot > 0.0:
        edge_loss_old /= edge_w_tot
        edge_loss_new /= edge_w_tot

    has_kl = np.isfinite(kl_old_r)
    if bool(np.any(has_kl)):
        w_kl = root_w_arr[has_kl]
        w_sum = float(np.sum(w_kl))
        kl_old = float(np.dot(w_kl, kl_old_r[has_kl]) / w_sum)
        kl_new = float(np.dot(w_kl, kl_new_r[has_kl]) / w_sum)
        kl_old_full = float(np.dot(w_kl, kl_old_full_r[has_kl]) / w_sum)
        kl_new_full = float(np.dot(w_kl, kl_new_full_r[has_kl]) / w_sum)
    else:
        kl_old = math.nan
        kl_new = math.nan
        kl_old_full = math.nan
        kl_new_full = math.nan

    return LogOddsRegressionResult(
        mode=resolved_mode,
        z_new_list=z_new_list,
        d_list=d_list,
        weights_w=weights_w,
        edge_loss_old=edge_loss_old,
        edge_loss_new=edge_loss_new,
        kl_old=kl_old,
        kl_new=kl_new,
        delta_kl=kl_new - kl_old,
        kl_old_full=kl_old_full,
        kl_new_full=kl_new_full,
        delta_kl_full=kl_new_full - kl_old_full,
        kl_old_per_root=kl_old_r,
        kl_new_per_root=kl_new_r,
        delta_kl_per_root=kl_new_r - kl_old_r,
        connected_per_root=connected_arr,
        num_components_per_root=num_comp_arr,
        all_connected=bool(np.all(connected_arr)),
        thm78_certificates=certs,
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Hydra3 v8 Report #4 kyoku-boundary suffix collision census."
    )
    parser.add_argument("--hanchans", type=int, default=256, help="Number of hanchans to sample.")
    parser.add_argument("--seed", type=int, default=2026, help="RNG seed.")
    parser.add_argument(
        "--bins",
        type=str,
        default="100,200,500,1000,2000",
        help="Comma-separated score bin widths in points.",
    )
    parser.add_argument(
        "--max-round-idx",
        type=int,
        default=None,
        help="Optional upper bound on round_idx (e.g. 3 for East rounds only).",
    )
    parser.add_argument(
        "--no-rotate-dealer",
        action="store_true",
        help="Disable dealer-seat rotation canonicalization.",
    )
    parser.add_argument(
        "--include-east1",
        action="store_true",
        help="Include trivial initial East-1 25000-all opening boundary.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "always", "never"),
        default="auto",
        help="Whether to use `_mahcu_tpu_ext` ('auto', 'always', or 'never').",
    )
    parser.add_argument("--tables-dir", type=str, default="mahcu/assets")
    parser.add_argument("--json", action="store_true", help="Emit full JSON output.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for quick local kyoku-boundary suffix collision census."""
    args = _build_cli_parser().parse_args(argv)
    widths = tuple(int(tok.strip()) for tok in args.bins.split(",") if tok.strip())
    report = simulate_selfplay_suffix_census(
        n_hanchans=args.hanchans,
        seed=args.seed,
        bin_widths=widths,
        rotate_to_dealer=not args.no_rotate_dealer,
        max_round_idx=args.max_round_idx,
        include_initial_east1=args.include_east1,
        use_mahcu_ext=args.backend,
        tables_dir=args.tables_dir,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(
        f"Suffix Collision Census (source={report.source}, "
        f"hanchans={report.n_hanchans}, states={report.n_states})"
    )
    for width, c in report.census_by_bin.items():
        vr = "n/a" if c.var_reduction_factor is None else f"{c.var_reduction_factor:.4f}"
        print(
            f"  bin={width:4d}pt | unique={c.unique_keys:6d} | coll={c.collision_frac:6.3f} | "
            f"pair_elig={c.pair_eligible_frac:6.3f} | mean_bkt={c.mean_bucket_size:5.2f} | "
            f"recomb_mult={c.effective_recombination_mult:6.2f} | var_ratio={vr}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
