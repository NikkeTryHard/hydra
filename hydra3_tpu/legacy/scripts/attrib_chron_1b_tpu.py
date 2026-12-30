"""Chronological 1-Boundary Category Attribution on TPU v6e-1 (Report #6.1 §5 / Phase C2).

Decomposes the exact CRN payoff difference `Y_B - Y_A` between an incumbent Hero checkpoint `A`
and a challenger Hero checkpoint `B` across 6 predeclared disjoint strategic decision categories
and all 4 PL120 payoff components (`total_pl120 == first_40 + top2_60 + avoid4_neg120`) using
1-slot Algorithm-R boundary reservoir sampling and the exact pathwise-conserving 1-boundary
Horvitz-Thompson estimator (Lean Theorems #129 and #132):

    G_hat = ((Y_B - Y_A) / m) * sum_{j=1}^m e_{c_j}
          + ((e_{c_J} - e_{c_{J+1}}) / q_J) * (H_J - Z_J),

where `Z_J = Y_A + (J / m) * (Y_B - Y_A)` and `q_J = 1 / n_boundaries`. Every single deal
satisfies `sum_c G_hat[c] == Y_B - Y_A` and `G_hat[c, total] == sum(G_hat[c, 1:])` identically.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

CATEGORY_NAMES: tuple[str, ...] = (
    "riichi_dama",
    "call_pass",
    "fourth_place_recovery",
    "third_place_defense",
    "threatened_offense",
    "other",
)
NUM_CATEGORIES: int = len(CATEGORY_NAMES)

COMPONENT_NAMES: tuple[str, ...] = (
    "total_pl120",
    "first_40",
    "top2_60",
    "avoid4_neg120",
)
NUM_COMPONENTS: int = len(COMPONENT_NAMES)

K_Z95: float = 1.9599639845400542
CONSERVATION_TOL: float = 1.0e-10
_RESERVOIR_SEED_XOR: int = 0x4348524F4E3142

# Exact 4-component PL120 payoff matrix indexed by rank in {0=1st, 1=2nd, 2=3rd, 3=4th}.
# Columns: [total_pl120, first_40, top2_60, avoid4_neg120], with total == first + top2 + avoid4.
_PAYOFF_BY_RANK_DIR0: np.ndarray = np.array(
    [
        [90.0, 30.0, 30.0, 30.0],
        [50.0, -10.0, 30.0, 30.0],
        [-10.0, -10.0, -30.0, 30.0],
        [-130.0, -10.0, -30.0, -90.0],
    ],
    dtype=np.float64,
)

# Public token wire row/col constants (`mahcu_tpu_wire.hpp` & `mahcu/include/mahcu/token_wire.hpp`).
_ROW_HERO_SEAT: int = 34
_ROW_OPP_START: int = 35
_ROW_OPP_END: int = 38
_ROW_MATCH: int = 38
_COL_RANK_START: int = 20
_COL_RANK_END: int = 24
_COL_RIICHI: int = 26
_COL_RIICHI_DECLARED: int = 27
_COL_MELD_COUNT_DIV4: int = 32
_COL_OPEN_MELD_DIV4: int = 33
_COL_MATCH_SOUTH: int = 1
_COL_MATCH_WEST: int = 2
_COL_MATCH_OORASU: int = 9
_COL_MATCH_OVERTIME: int = 10
_COL_MATCH_LEAD_LE_8000: int = 45
_DESC_COL_KIND: int = 1
_KIND_RIICHI: int = 3
_CALL_KINDS_MIN: int = 4
_CALL_KINDS_MAX: int = 8


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)


def payoff_4vec_from_rank(rank: int, dir_id: int = 0) -> np.ndarray:
    """Return exact 4-component PL120 payoff `[total, first, top2, avoid4]` for a single deal.

    For `dir_id == 0` (`1v3`), `rank` is the single Hero seat's finish rank in `{0..3}`.
    For `dir_id == 1` (`3v1`), `rank` is the single Opponent seat's finish rank in `{0..3}`; by
    4-seat zero-sum symmetry (`sum_p Y(rank_p) == 0`), the Hero-side symmetric payoff matching
    `eval_ext_tpu.py`'s `0.5 * (PL120_1v3 - PL120_3v1_opp)` is `-Y(rank_opp)`.
    """
    r = int(rank)
    if r < 0 or r > 3:
        raise ValueError(f"Expected rank in {{0, 1, 2, 3}}, got {rank}")
    base = _PAYOFF_BY_RANK_DIR0[r]
    return (-base).copy() if int(dir_id) != 0 else base.copy()


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Bitcast uint16 BF16 wire tensor to float32 in pure NumPy."""
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32)


def classify_disagreements_batch(
    tok_pub: np.ndarray,
    desc_bk: np.ndarray,
    a_a: np.ndarray,
    a_b: np.ndarray,
) -> np.ndarray:
    """Classify each disagreement `(a_B != a_A)` into one of 6 disjoint strategic categories.

    Strict priority order (Report #6.1 §5.2):
      0. `riichi_dama`: either `a_A` or `a_B` has `desc_bk[..., 1] == 3` (`riichi`).
      1. `call_pass`: either `a_A` or `a_B` has `desc_bk[..., 1] in {4, 5, 6, 7, 8}`
         (`chi / pon / daiminkan / ankan / kakan`).
      2. `fourth_place_recovery`: Hero rank is 4th (`tok[34, 23]`) in South (`>= 4`) or Oorasu.
      3. `third_place_defense`: Hero rank is 3rd (`tok[34, 22]`) or vulnerable 2nd
         (`tok[34, 21]` with lead over 4th `<= 8000` pts, `tok[38, 45] >= 0.5`) AND `is_threat`.
      4. `threatened_offense`: any other disagreement under `is_threat` (`>= 1` opp active riichi
         or `>= 2` melds).
      5. `other`: residual disjoint category (`sum_c e_{c_j} == 1` on every disagreement).
    """
    n = int(a_a.shape[0])
    if n == 0:
        return np.empty((0,), dtype=np.int32)
    tok_f = bf16_u16_to_f32(tok_pub)
    if tok_f.ndim == 2:
        tok_f = tok_f.reshape(n, 39, -1)
    desc = np.asarray(desc_bk, dtype=np.int32)
    ia = np.asarray(a_a, dtype=np.int32).reshape(n)
    ib = np.asarray(a_b, dtype=np.int32).reshape(n)
    rows = np.arange(n, dtype=np.int32)
    k_lim = max(1, int(desc.shape[1]))
    kind_a = desc[rows, np.clip(ia, 0, k_lim - 1), _DESC_COL_KIND]
    kind_b = desc[rows, np.clip(ib, 0, k_lim - 1), _DESC_COL_KIND]

    is_riichi = (kind_a == _KIND_RIICHI) | (kind_b == _KIND_RIICHI)
    is_call = ((kind_a >= _CALL_KINDS_MIN) & (kind_a <= _CALL_KINDS_MAX)) | (
        (kind_b >= _CALL_KINDS_MIN) & (kind_b <= _CALL_KINDS_MAX)
    )

    rank_oh = tok_f[:, _ROW_HERO_SEAT, _COL_RANK_START:_COL_RANK_END]
    hero_rank = np.argmax(rank_oh, axis=-1)
    has_rank = np.max(rank_oh, axis=-1) >= 0.5
    hero_rank = np.where(has_rank, hero_rank, 0)

    m_row = tok_f[:, _ROW_MATCH, :]
    is_south_or_oorasu = (
        (m_row[:, _COL_MATCH_SOUTH] >= 0.5)
        | (m_row[:, _COL_MATCH_WEST] >= 0.5)
        | (m_row[:, _COL_MATCH_OORASU] >= 0.5)
        | (m_row[:, _COL_MATCH_OVERTIME] >= 0.5)
    )

    opp_rows = tok_f[:, _ROW_OPP_START:_ROW_OPP_END, :]
    opp_threat = (
        (opp_rows[:, :, _COL_RIICHI] >= 0.5)
        | (opp_rows[:, :, _COL_RIICHI_DECLARED] >= 0.5)
        | (opp_rows[:, :, _COL_MELD_COUNT_DIV4] >= 0.49)
        | (opp_rows[:, :, _COL_OPEN_MELD_DIV4] >= 0.49)
    )
    is_threat = np.any(opp_threat, axis=-1)

    small_lead_2nd = (hero_rank == 1) & (m_row[:, _COL_MATCH_LEAD_LE_8000] >= 0.5)
    is_4th_recov = (hero_rank == 3) & is_south_or_oorasu
    is_3rd_def = is_threat & ((hero_rank == 2) | small_lead_2nd)

    cats = np.full((n,), 5, dtype=np.int32)
    cats = np.where(is_threat, 4, cats)
    cats = np.where(is_3rd_def, 3, cats)
    cats = np.where(is_4th_recov, 2, cats)
    cats = np.where(is_call, 1, cats)
    cats = np.where(is_riichi, 0, cats)
    return cats


def classify_disagreement(
    tok_pub_row: np.ndarray,
    desc_bk_row: np.ndarray,
    a_a: int,
    a_b: int,
) -> int:
    """Scalar wrapper over `classify_disagreements_batch` for one decision state."""
    tok_b = np.asarray(tok_pub_row)[None, ...]
    desc_b = np.asarray(desc_bk_row)[None, ...]
    out = classify_disagreements_batch(
        tok_b,
        desc_b,
        np.array([int(a_a)], dtype=np.int32),
        np.array([int(a_b)], dtype=np.int32),
    )
    return int(out[0])


@dataclass
class BoundaryReservoirState:
    """1-slot-per-deal Algorithm-R uniform boundary reservoir state for Pass 1."""

    num_deals: int
    m: np.ndarray
    cat_counts: np.ndarray
    prev_cat: np.ndarray
    n_boundaries: np.ndarray
    sampled_j: np.ndarray
    sampled_c_left: np.ndarray
    sampled_c_right: np.ndarray
    has_snap: np.ndarray
    total_hero_decisions: int = 0

    @classmethod
    def create(cls, num_deals: int) -> BoundaryReservoirState:
        n = int(num_deals)
        return cls(
            num_deals=n,
            m=np.zeros((n,), dtype=np.int32),
            cat_counts=np.zeros((n, NUM_CATEGORIES), dtype=np.int32),
            prev_cat=np.full((n,), -1, dtype=np.int32),
            n_boundaries=np.zeros((n,), dtype=np.int32),
            sampled_j=np.full((n,), -1, dtype=np.int32),
            sampled_c_left=np.full((n,), -1, dtype=np.int32),
            sampled_c_right=np.full((n,), -1, dtype=np.int32),
            has_snap=np.zeros((n,), dtype=np.bool_),
            total_hero_decisions=0,
        )

    def record_tick_disagreements(
        self,
        deal_ids: Sequence[int] | np.ndarray,
        lanes: Sequence[int] | np.ndarray,
        cats: Sequence[int] | np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Update per-deal counters and return `(snap_lanes, snap_slots)` winning Algorithm-R."""
        snap_lanes: list[int] = []
        snap_slots: list[int] = []
        for d_raw, lane_raw, c_raw in zip(deal_ids, lanes, cats):
            d = int(d_raw)
            cat = int(c_raw)
            prev = int(self.prev_cat[d])
            m_new = int(self.m[d]) + 1
            self.m[d] = m_new
            self.cat_counts[d, cat] += 1
            if m_new >= 2 and cat != prev:
                r = int(self.n_boundaries[d]) + 1
                self.n_boundaries[d] = r
                # Exact integer Algorithm-R: replace reservoir slot with probability 1 / r.
                if int(rng.integers(0, r)) == 0:
                    self.sampled_j[d] = m_new - 1
                    self.sampled_c_left[d] = prev
                    self.sampled_c_right[d] = cat
                    self.has_snap[d] = True
                    snap_lanes.append(int(lane_raw))
                    snap_slots.append(d)
            self.prev_cat[d] = cat
        if not snap_lanes:
            return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)
        return (
            np.ascontiguousarray(snap_lanes, dtype=np.int32),
            np.ascontiguousarray(snap_slots, dtype=np.int32),
        )


def compute_chron_1b_attribution(
    y_a: np.ndarray,
    y_b: np.ndarray,
    h_j: np.ndarray,
    reservoir: BoundaryReservoirState,
    *,
    tol: float = CONSERVATION_TOL,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute exact pathwise-conserving 1-boundary attribution `G_hat [N, 6, 4]` (Lean #132)."""
    ya = np.asarray(y_a, dtype=np.float64)
    yb = np.asarray(y_b, dtype=np.float64)
    hj = np.asarray(h_j, dtype=np.float64)
    n = int(reservoir.num_deals)
    if ya.shape != (n, NUM_COMPONENTS) or yb.shape != (n, NUM_COMPONENTS):
        raise ValueError(
            f"Expected y_a/y_b shape ({n}, {NUM_COMPONENTS}), got {ya.shape}/{yb.shape}"
        )
    if hj.shape != (n, NUM_COMPONENTS):
        raise ValueError(f"Expected h_j shape ({n}, {NUM_COMPONENTS}), got {hj.shape}")

    delta = yb - ya
    g_hat = np.zeros((n, NUM_CATEGORIES, NUM_COMPONENTS), dtype=np.float64)
    max_zero_disagree_err = 0.0
    zero_disagree_deals = 0

    for d in range(n):
        m_d = int(reservoir.m[d])
        nb_d = int(reservoir.n_boundaries[d])
        if m_d == 0:
            zero_disagree_deals += 1
            err0 = float(np.max(np.abs(delta[d])))
            max_zero_disagree_err = max(max_zero_disagree_err, err0)
            if err0 > tol:
                raise AssertionError(
                    f"Theorem #129 zero-disagreement violation on deal {d}: "
                    f"m=0 but max|Y_B - Y_A|={err0:.3e} > {tol:.1e}"
                )
            continue

        cc = reservoir.cat_counts[d].astype(np.float64)
        if int(np.sum(reservoir.cat_counts[d])) != m_d:
            raise AssertionError(
                f"Category count sum mismatch on deal {d}: sum={int(np.sum(cc))} != m={m_d}"
            )
        g_hat[d] = (cc[:, None] / float(m_d)) * delta[d][None, :]

        if nb_d >= 1:
            if not bool(reservoir.has_snap[d]):
                raise AssertionError(f"Missing boundary snapshot for multi-boundary deal {d}")
            j_idx = int(reservoir.sampled_j[d])
            c_left = int(reservoir.sampled_c_left[d])
            c_right = int(reservoir.sampled_c_right[d])
            if not (1 <= j_idx < m_d):
                raise AssertionError(f"Invalid boundary index J={j_idx} for m={m_d} on deal {d}")
            if c_left == c_right or not (
                0 <= c_left < NUM_CATEGORIES and 0 <= c_right < NUM_CATEGORIES
            ):
                raise AssertionError(
                    f"Invalid boundary categories ({c_left}, {c_right}) on deal {d}"
                )
            z_j = ya[d] + (float(j_idx) / float(m_d)) * delta[d]
            r_j = hj[d] - z_j
            inv_q = float(nb_d)  # 1 / q_J with uniform Algorithm-R q_J = 1 / n_boundaries
            g_hat[d, c_left] += inv_q * r_j
            g_hat[d, c_right] -= inv_q * r_j

    pathwise_err = np.abs(np.sum(g_hat, axis=1) - delta)
    max_err_by_comp = {
        comp: _clean_zero(float(np.max(pathwise_err[:, k])) if n > 0 else 0.0)
        for k, comp in enumerate(COMPONENT_NAMES)
    }
    max_pathwise = max(max_err_by_comp.values(), default=0.0)
    if max_pathwise > tol:
        bad_deal = int(np.argmax(np.max(pathwise_err, axis=1)))
        raise AssertionError(
            f"Pathwise conservation failed on deal {bad_deal}: "
            f"max|sum_c G_hat - (Y_B - Y_A)|={max_pathwise:.3e} > {tol:.1e}"
        )

    thresh_err = np.abs(g_hat[:, :, 0] - np.sum(g_hat[:, :, 1:], axis=2))
    max_thresh_err = _clean_zero(float(np.max(thresh_err)) if n > 0 else 0.0)
    if max_thresh_err > tol:
        raise AssertionError(
            f"3-threshold conservation failed: max|total - (first+top2+avoid4)|="
            f"{max_thresh_err:.3e} > {tol:.1e}"
        )

    checks = {
        "all_passed": True,
        "tol": float(tol),
        "zero_disagree_deals": int(zero_disagree_deals),
        "max_abs_zero_disagree_err": _clean_zero(max_zero_disagree_err),
        "max_abs_pathwise_err_by_component": max_err_by_comp,
        "max_abs_threshold_sum_err": max_thresh_err,
    }
    return g_hat, checks


def _quad_cluster_stats_single_dir(values: np.ndarray, quad_ids: np.ndarray) -> tuple[float, float]:
    """Return `(mean, se)` clustered by `quad_ids` for one direction."""
    uniq = np.unique(quad_ids)
    q_cnt = int(uniq.size)
    if q_cnt == 0:
        return 0.0, 0.0
    q_means = np.empty((q_cnt,), dtype=np.float64)
    for i, q in enumerate(uniq.tolist()):
        q_means[i] = float(np.mean(values[quad_ids == q]))
    mean_v = float(np.mean(q_means))
    se_v = float(np.std(q_means, ddof=1) / math.sqrt(float(q_cnt))) if q_cnt >= 2 else 0.0
    return mean_v, se_v


def _cluster_mean_se_z(
    values: np.ndarray,
    dir_ids: np.ndarray,
    quad_ids: np.ndarray,
    *,
    bidirectional: bool,
    indep_dir_seeds: bool,
) -> dict[str, float]:
    """Compute quad-clustered `(mean, se, z, ci95_lo, ci95_hi)` matching `eval_ext_tpu.py`."""
    vals = np.asarray(values, dtype=np.float64)
    d_arr = np.asarray(dir_ids, dtype=np.int32)
    q_arr = np.asarray(quad_ids, dtype=np.int32)
    if vals.size == 0:
        return {"mean": 0.0, "se": 0.0, "z": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}

    if bidirectional:
        m0_mask = d_arr == 0
        m1_mask = d_arr == 1
        has0 = bool(np.any(m0_mask))
        has1 = bool(np.any(m1_mask))
        if has0 and has1 and indep_dir_seeds:
            m0, se0 = _quad_cluster_stats_single_dir(vals[m0_mask], q_arr[m0_mask])
            m1, se1 = _quad_cluster_stats_single_dir(vals[m1_mask], q_arr[m1_mask])
            mean_v = 0.5 * (m0 + m1)
            se_v = 0.5 * math.sqrt(se0 * se0 + se1 * se1)
        elif has0 and has1:
            # Coupled mirror pairs share wall seed across dir=0 and dir=1 -> cluster by quad_id.
            mean_v, se_v = _quad_cluster_stats_single_dir(vals, q_arr)
        else:
            mean_v, se_v = _quad_cluster_stats_single_dir(vals, q_arr)
    else:
        mean_v, se_v = _quad_cluster_stats_single_dir(vals, q_arr)

    z_v = (mean_v / se_v) if se_v > 1.0e-15 else 0.0
    return {
        "mean": _clean_zero(mean_v),
        "se": _clean_zero(se_v),
        "z": _clean_zero(z_v),
        "ci95_lo": _clean_zero(mean_v - K_Z95 * se_v),
        "ci95_hi": _clean_zero(mean_v + K_Z95 * se_v),
    }


def aggregate_attribution_by_quad(
    y_a: np.ndarray,
    y_b: np.ndarray,
    g_hat: np.ndarray,
    cat_counts: np.ndarray,
    dir_ids: np.ndarray,
    quad_ids: np.ndarray,
    *,
    bidirectional: bool,
    indep_dir_seeds: bool,
    include_by_direction: bool = True,
) -> dict[str, Any]:
    """Aggregate deal-level `Y_A`, `Y_B`, `Delta`, and `G_hat` with quad-clustered SE/z."""
    delta = y_b - y_a
    tot_disag = int(np.sum(cat_counts))

    def _summarize_slice(mask: np.ndarray, *, bidir: bool) -> dict[str, Any]:
        ya_s = y_a[mask]
        yb_s = y_b[mask]
        del_s = delta[mask]
        gh_s = g_hat[mask]
        cc_s = cat_counts[mask]
        d_s = dir_ids[mask]
        q_s = quad_ids[mask]
        n_dis_s = int(np.sum(cc_s))

        inc_mean = {
            comp: _clean_zero(float(np.mean(ya_s[:, k])) if ya_s.shape[0] > 0 else 0.0)
            for k, comp in enumerate(COMPONENT_NAMES)
        }
        chal_mean = {
            comp: _clean_zero(float(np.mean(yb_s[:, k])) if yb_s.shape[0] > 0 else 0.0)
            for k, comp in enumerate(COMPONENT_NAMES)
        }
        delta_stats = {
            comp: _cluster_mean_se_z(
                del_s[:, k], d_s, q_s, bidirectional=bidir, indep_dir_seeds=indep_dir_seeds
            )
            for k, comp in enumerate(COMPONENT_NAMES)
        }
        attrib: dict[str, Any] = {}
        for c_idx, c_name in enumerate(CATEGORY_NAMES):
            c_cnt = int(np.sum(cc_s[:, c_idx]))
            c_entry: dict[str, Any] = {
                "disagreements": c_cnt,
                "disagreement_share": _clean_zero(
                    float(c_cnt) / float(n_dis_s) if n_dis_s > 0 else 0.0
                ),
            }
            for k, comp in enumerate(COMPONENT_NAMES):
                c_entry[comp] = _cluster_mean_se_z(
                    gh_s[:, c_idx, k],
                    d_s,
                    q_s,
                    bidirectional=bidir,
                    indep_dir_seeds=indep_dir_seeds,
                )
            attrib[c_name] = c_entry
        return {
            "deals": int(np.sum(mask)),
            "disagreements": n_dis_s,
            "totals": {
                "incumbent_mean": inc_mean,
                "challenger_mean": chal_mean,
                "delta": delta_stats,
            },
            "attribution": attrib,
        }

    all_mask = np.ones((int(y_a.shape[0]),), dtype=np.bool_)
    top = _summarize_slice(all_mask, bidir=bidirectional)
    out: dict[str, Any] = {
        "totals": top["totals"],
        "attribution": top["attribution"],
        "total_disagreements": tot_disag,
    }
    if include_by_direction and bidirectional:
        out["by_direction"] = {
            "dir_1v3": _summarize_slice(dir_ids == 0, bidir=False),
            "dir_3v1": _summarize_slice(dir_ids == 1, bidir=False),
        }
    return out


def _expected_games_spec(games: int, bidirectional: bool) -> tuple[int, int, int]:
    """Match C++ `ExtEvalPool::reset_ext_eval` quad rounding exactly."""
    dir_games = max(4, (int(games) + 1) // 2) if bidirectional else max(1, int(games))
    dir_quads = max(1, (dir_games + 3) // 4)
    n_dirs = 2 if bidirectional else 1
    return dir_quads, n_dirs, dir_quads * n_dirs * 4


def _deal_id_from_key(dir_id: int, quad_id: int, seat_id: int, dir_quads: int) -> int:
    return (int(dir_id) * int(dir_quads) + int(quad_id)) * 4 + int(seat_id)


def _step_pool_cohort(
    pool: Any,
    opp_type: str,
    cohort: int,
    hero_idx: np.ndarray | None,
    opp_act: np.ndarray | None,
    opp_p2: np.ndarray | None,
    buckets: Sequence[int],
) -> dict[str, Any]:
    if opp_type == "mortal0308":
        return pool.step_and_prepare_mortal(cohort, hero_idx, opp_act, opp_p2, buckets, buckets)
    if opp_type == "epsilon760":
        return pool.step_and_prepare_epsilon(cohort, hero_idx, opp_act, buckets, buckets)
    if opp_type == "v71":
        return pool.step_and_prepare_v71(cohort, hero_idx, opp_act, buckets, buckets)
    return pool.step_and_prepare_v72(cohort, hero_idx, opp_act, buckets, buckets)


@dataclass
class _PairDispatchers:
    """Backend-agnostic inference callbacks used by both TPU and `--self-test` runners."""

    opp_type: str
    buckets: tuple[int, ...]
    p2_buckets: tuple[int, ...]
    launch_single: Callable[[dict[str, Any]], tuple[Any, Any]]
    launch_shadow_pair: Callable[[dict[str, Any]], tuple[Any, Any, Any]]
    d2h_single: Callable[[tuple[Any, Any]], tuple[np.ndarray | None, np.ndarray | None]]
    d2h_shadow: Callable[
        [tuple[Any, Any, Any]], tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]
    ]
    resolve_mortal_p2: Callable[[int, np.ndarray], np.ndarray | None]
    on_first_prep: Callable[[dict[str, Any]], None] | None = None


def _run_cohort_pair(
    pool: Any,
    dispatch: _PairDispatchers,
    cohorts: tuple[int, int | None],
    initial_preps: tuple[dict[str, Any], dict[str, Any] | None],
    *,
    shadow_mode: bool,
    lane_to_deal: dict[int, dict[int, int]] | None,
    reservoir: BoundaryReservoirState | None,
    rng: np.random.Generator | None,
    max_ticks: int,
) -> int:
    """Double-buffered 2-cohort ping-pong loop overlapping C++ stepping with TPU inference.

    In `shadow_mode=True` (Pass 1), both Challenger `B` and Incumbent `A` are evaluated on every
    Hero decision tick, disagreements are classified into the 6 disjoint categories, and
    Algorithm-R boundary snapshots are saved via `pool.save_hanchan_snaps` while both cohorts are
    quiescent (zero mutex contention on `exec_mu_`).
    """
    c_ids: list[int | None] = [cohorts[0], cohorts[1]]
    preps: list[dict[str, Any] | None] = [initial_preps[0], initial_preps[1]]
    done: list[bool] = [bool(p is None or bool(p.get("cohort_done", False))) for p in preps]
    if dispatch.on_first_prep is not None:
        for p in preps:
            if p is not None and not bool(p.get("cohort_done", False)):
                dispatch.on_first_prep(p)

    def _record_shadow_and_snap(
        c_idx: int,
        prep: dict[str, Any],
        act_b: np.ndarray,
        act_a: np.ndarray,
    ) -> None:
        assert lane_to_deal is not None and reservoir is not None and rng is not None
        n_hero = int(prep.get("n_hero", 0))
        if n_hero <= 0:
            return
        lc = np.asarray(prep["hero_legal_counts"], dtype=np.int32)[:n_hero]
        hi_lim = np.maximum(lc - 1, 0)
        ab = np.clip(np.asarray(act_b, dtype=np.int32)[:n_hero], 0, hi_lim)
        aa = np.clip(np.asarray(act_a, dtype=np.int32)[:n_hero], 0, hi_lim)
        reservoir.total_hero_decisions += n_hero
        dis_slots = np.flatnonzero(ab != aa)
        if dis_slots.size == 0:
            return
        dbg = pool.debug_cohort_summary(c_idx)
        hero_lanes = np.asarray(dbg["hero_nn_lanes"], dtype=np.int32)
        c_map = lane_to_deal[c_idx]
        dis_lanes = hero_lanes[dis_slots]
        dis_deals = np.array([c_map[int(ln)] for ln in dis_lanes.tolist()], dtype=np.int32)
        tok_dis = np.asarray(prep["hero_tok_pad128_u16"])[dis_slots]
        desc_dis = np.asarray(prep["hero_desc_bk"])[dis_slots]
        cats = classify_disagreements_batch(tok_dis, desc_dis, aa[dis_slots], ab[dis_slots])
        snap_lanes, snap_slots = reservoir.record_tick_disagreements(
            dis_deals, dis_lanes, cats, rng
        )
        if snap_lanes.size > 0:
            pool.save_hanchan_snaps(c_idx, snap_lanes, snap_slots)

    ticks = 0
    if done[0] and done[1]:
        return 0

    host_fut: list[Future[dict[str, Any]] | None] = [None, None]
    cur = 0 if not done[0] else 1
    with ThreadPoolExecutor(max_workers=1) as host_exec:
        while (not done[0] or not done[1]) and ticks < max_ticks:
            other = 1 - cur
            if done[cur]:
                if host_fut[other] is not None:
                    p_oth = host_fut[other].result()
                    host_fut[other] = None
                    preps[other] = p_oth
                    done[other] = bool(p_oth.get("cohort_done", False))
                cur = other
                continue

            c_cur = c_ids[cur]
            p_cur = preps[cur]
            assert c_cur is not None and p_cur is not None

            # 1. Dispatch TPU inference asynchronously for `cur` while `other` steps on CPU.
            if shadow_mode:
                pend_shadow = dispatch.launch_shadow_pair(p_cur)
                pend_single = None
            else:
                pend_single = dispatch.launch_single(p_cur)
                pend_shadow = None

            # 2. Await `other`'s host step (overlapped with `cur`'s TPU execution above).
            if host_fut[other] is not None:
                p_oth = host_fut[other].result()
                host_fut[other] = None
                preps[other] = p_oth
                done[other] = bool(p_oth.get("cohort_done", False))

            # 3. Synchronize `cur` D2H; both cohorts are now quiescent on C++.
            if shadow_mode:
                assert pend_shadow is not None
                act_b_np, act_a_np, opp_np = dispatch.d2h_shadow(pend_shadow)
                if act_b_np is not None and act_a_np is not None:
                    _record_shadow_and_snap(c_cur, p_cur, act_b_np, act_a_np)
                hero_act_np = act_b_np
            else:
                assert pend_single is not None
                hero_act_np, opp_np = dispatch.d2h_single(pend_single)

            opp_p2_np: np.ndarray | None = None
            if dispatch.opp_type == "mortal0308" and opp_np is not None:
                opp_p2_np = dispatch.resolve_mortal_p2(c_cur, opp_np)

            # 4. Step `cur` asynchronously (overlaps with `other` TPU launch next tick) or sync.
            if not done[other]:
                host_fut[cur] = host_exec.submit(
                    _step_pool_cohort,
                    pool,
                    dispatch.opp_type,
                    c_cur,
                    hero_act_np,
                    opp_np,
                    opp_p2_np,
                    dispatch.buckets,
                )
                cur = other
            else:
                p_next = _step_pool_cohort(
                    pool,
                    dispatch.opp_type,
                    c_cur,
                    hero_act_np,
                    opp_np,
                    opp_p2_np,
                    dispatch.buckets,
                )
                preps[cur] = p_next
                done[cur] = bool(p_next.get("cohort_done", False))
            ticks += 1

        for slot_i in (0, 1):
            if host_fut[slot_i] is not None:
                p_fin = host_fut[slot_i].result()
                host_fut[slot_i] = None
                preps[slot_i] = p_fin
                done[slot_i] = bool(p_fin.get("cohort_done", False))

    if not (done[0] and done[1]):
        raise RuntimeError(
            f"Cohort pair {cohorts} did not finish within max_ticks={max_ticks} (done={done})"
        )
    return ticks


def _extract_harvest_mean_pl120(harvest: dict[str, Any], bidirectional: bool) -> float:
    """Compute exact symmetric mean total PL120 from `get_finished_quad_aivat_and_combat()`."""
    pl_w = _PAYOFF_BY_RANK_DIR0[:, 0]
    p1 = np.asarray(harvest.get("quads_1v3_p", np.empty((0, 4))), dtype=np.float64).reshape(-1, 4)
    m1 = float(np.mean(p1 @ pl_w)) if p1.shape[0] > 0 else 0.0
    if not bidirectional:
        return m1
    p3 = np.asarray(harvest.get("quads_3v1_p", np.empty((0, 4))), dtype=np.float64).reshape(-1, 4)
    m3 = float(np.mean(p3 @ pl_w)) if p3.shape[0] > 0 else 0.0
    return 0.5 * (m1 - m3)


def _run_full_eval_pass_per_deal(
    pool: Any,
    dispatch: _PairDispatchers,
    *,
    seed: int,
    games: int,
    bidirectional: bool,
    indep_dir_seeds: bool,
    pool_hero_wv: int,
    opp_wire_version: int,
    shadow_mode: bool,
    reservoir_seed: int,
    max_ticks_per_pair: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    BoundaryReservoirState | None,
    float,
]:
    """Run Pass 0 (single actor) or Pass 1 (challenger + shadow + Algorithm-R) across all deals."""
    dir_quads, _n_dirs, expected_games = _expected_games_spec(games, bidirectional)
    n_cohorts = int(pool.num_cohorts)
    cohort_b = int(pool.batch_per_cohort)
    if n_cohorts * cohort_b < expected_games:
        raise ValueError(
            f"Pool capacity ({n_cohorts} * {cohort_b}) < expected_games ({expected_games}); "
            "refill-free per-deal attribution requires num_cohorts * batch_per_cohort >= games"
        )

    if shadow_mode:
        pool.clear_hanchan_snaps()

    try:
        pool.reset_ext_eval(
            seed=int(seed),
            total_games=int(games),
            bidirectional=bool(bidirectional),
            indep_dir_seeds=bool(indep_dir_seeds),
            use_aivat=False,
            opp_type=str(dispatch.opp_type),
            hero_wire_version=int(pool_hero_wv),
            opp_wire_version=int(opp_wire_version),
        )
    except TypeError:
        pool.reset_ext_eval(
            seed=int(seed),
            total_games=int(games),
            bidirectional=bool(bidirectional),
            indep_dir_seeds=bool(indep_dir_seeds),
            use_aivat=False,
            opp_type=str(dispatch.opp_type),
        )

    # Capture immutable (cohort, lane) -> canonical deal_id map before any step runs.
    lane_to_deal: dict[int, dict[int, int]] = {}
    dir_ids = np.full((expected_games,), -1, dtype=np.int32)
    quad_ids = np.full((expected_games,), -1, dtype=np.int32)
    seat_ids = np.full((expected_games,), -1, dtype=np.int32)
    active_cohorts: list[int] = []
    seen_deals = 0
    for c in range(n_cohorts):
        dbg = pool.debug_cohort_summary(c)
        lq = np.asarray(dbg["lane_quad"], dtype=np.int32)
        ld = np.asarray(dbg["lane_dir"], dtype=np.int32)
        ls = np.asarray(dbg["lane_seat"], dtype=np.int32)
        c_map: dict[int, int] = {}
        for g in range(int(lq.shape[0])):
            q = int(lq[g])
            if q < 0:
                continue
            d = int(ld[g])
            s = int(ls[g]) & 3
            deal_id = _deal_id_from_key(d, q, s, dir_quads)
            c_map[g] = deal_id
            dir_ids[deal_id] = d
            quad_ids[deal_id] = q
            seat_ids[deal_id] = s
            seen_deals += 1
        lane_to_deal[c] = c_map
        if c_map:
            active_cohorts.append(c)

    if seen_deals != expected_games:
        raise RuntimeError(
            f"Expected {expected_games} active deals after reset_ext_eval, mapped {seen_deals}"
        )

    reservoir = BoundaryReservoirState.create(expected_games) if shadow_mode else None
    rng = np.random.default_rng(int(reservoir_seed) & 0xFFFFFFFFFFFFFFFF) if shadow_mode else None

    for pair_start in range(0, len(active_cohorts), 2):
        c0 = active_cohorts[pair_start]
        c1 = active_cohorts[pair_start + 1] if (pair_start + 1 < len(active_cohorts)) else None
        p0 = pool.prepare_cohort_initial(c0, dispatch.buckets, dispatch.buckets)
        p1 = (
            pool.prepare_cohort_initial(c1, dispatch.buckets, dispatch.buckets)
            if c1 is not None
            else None
        )
        _run_cohort_pair(
            pool,
            dispatch,
            (c0, c1),
            (p0, p1),
            shadow_mode=shadow_mode,
            lane_to_deal=lane_to_deal,
            reservoir=reservoir,
            rng=rng,
            max_ticks=max_ticks_per_pair,
        )

    y_out = np.zeros((expected_games, NUM_COMPONENTS), dtype=np.float64)
    filled = np.zeros((expected_games,), dtype=np.bool_)
    for c in active_cohorts:
        term = pool.get_cohort_terminal_results(c)
        t_arr = np.asarray(term["terminated"], dtype=np.uint8)
        r4 = np.asarray(term["rank4"], dtype=np.uint8)
        for g, deal_id in lane_to_deal[c].items():
            if int(t_arr[g]) != 1:
                raise RuntimeError(f"Deal {deal_id} (cohort={c}, lane={g}) did not terminate")
            d_i = int(dir_ids[deal_id])
            s_i = int(seat_ids[deal_id])
            rank_ref = int(r4[g, s_i])
            y_out[deal_id] = payoff_4vec_from_rank(rank_ref, dir_id=d_i)
            filled[deal_id] = True

    if not bool(np.all(filled)):
        raise RuntimeError(
            f"Missing terminal results for {int(np.sum(~filled))}/{expected_games} deals"
        )

    harvest = pool.get_finished_quad_aivat_and_combat()
    harvest_pl120 = _extract_harvest_mean_pl120(harvest, bidirectional)
    deal_pl120 = float(np.mean(y_out[:, 0]))
    harvest_err = abs(deal_pl120 - harvest_pl120)
    if harvest_err > CONSERVATION_TOL:
        raise AssertionError(
            f"Per-deal PL120 ({deal_pl120:+.6f}) != harvest PL120 ({harvest_pl120:+.6f}), "
            f"err={harvest_err:.3e}"
        )
    return y_out, dir_ids, quad_ids, seat_ids, reservoir, harvest_err


def _run_pass2_hybrid_continuations(
    pool: Any,
    dispatch_a: _PairDispatchers,
    reservoir: BoundaryReservoirState,
    dir_ids: np.ndarray,
    quad_ids: np.ndarray,
    seat_ids: np.ndarray,
    *,
    max_ticks_per_pair: int,
) -> np.ndarray:
    """Pass 2: resume every multi-boundary deal from its ONE saved snapshot under Incumbent `A`."""
    n = int(reservoir.num_deals)
    h_j = np.zeros((n, NUM_COMPONENTS), dtype=np.float64)
    snap_deals = np.flatnonzero(reservoir.n_boundaries >= 1).astype(np.int32)
    if snap_deals.size == 0:
        return h_j
    if not bool(np.all(reservoir.has_snap[snap_deals])):
        raise AssertionError("Multi-boundary deal missing saved snapshot before Pass 2")

    cohort_b = int(pool.batch_per_cohort)
    chunks = [snap_deals[i : i + cohort_b] for i in range(0, int(snap_deals.size), cohort_b)]

    for idx in range(0, len(chunks), 2):
        ch0 = chunks[idx]
        ch1 = chunks[idx + 1] if (idx + 1 < len(chunks)) else None
        p0 = pool.load_hanchan_snaps(
            0, ch0, None, b_hero_buckets=dispatch_a.buckets, b_opp_buckets=dispatch_a.buckets
        )
        p1 = (
            pool.load_hanchan_snaps(
                1, ch1, None, b_hero_buckets=dispatch_a.buckets, b_opp_buckets=dispatch_a.buckets
            )
            if ch1 is not None
            else None
        )
        _run_cohort_pair(
            pool,
            dispatch_a,
            (0, 1 if ch1 is not None else None),
            (p0, p1),
            shadow_mode=False,
            lane_to_deal=None,
            reservoir=None,
            rng=None,
            max_ticks=max_ticks_per_pair,
        )
        for c_idx, ch in ((0, ch0), (1, ch1)):
            if ch is None:
                continue
            term = pool.get_cohort_terminal_results(c_idx)
            t_arr = np.asarray(term["terminated"], dtype=np.uint8)
            r4 = np.asarray(term["rank4"], dtype=np.uint8)
            lq = np.asarray(term["lane_quad"], dtype=np.int32)
            ld = np.asarray(term["lane_dir"], dtype=np.int32)
            ls = np.asarray(term["lane_seat"], dtype=np.int32)
            for lane, deal_raw in enumerate(ch.tolist()):
                deal_id = int(deal_raw)
                if int(t_arr[lane]) != 1:
                    raise RuntimeError(f"Pass-2 continuation for deal {deal_id} did not terminate")
                exp_meta = (int(dir_ids[deal_id]), int(quad_ids[deal_id]), int(seat_ids[deal_id]))
                got_meta = (int(ld[lane]), int(lq[lane]), int(ls[lane]) & 3)
                if got_meta != exp_meta:
                    raise AssertionError(
                        f"Pass-2 snapshot metadata mismatch on deal {deal_id}: "
                        f"got {got_meta}, expected {exp_meta}"
                    )
                h_j[deal_id] = payoff_4vec_from_rank(int(r4[lane, exp_meta[2]]), dir_id=exp_meta[0])

    pool.clear_hanchan_snaps()
    return h_j


def _run_chron_1b_on_pool(
    pool: Any,
    dispatch_a: _PairDispatchers,
    dispatch_b_shadow_a: _PairDispatchers,
    dispatch_a_shadow_a: _PairDispatchers,
    *,
    seed: int,
    reservoir_seed: int,
    games: int,
    identity_gate_games: int,
    bidirectional: bool,
    indep_dir_seeds: bool,
    pool_hero_wv: int,
    opp_wire_version: int,
    max_ticks_per_pair: int,
) -> dict[str, Any]:
    """Execute optional Identity Gate (#129) plus full 3-pass Chronological 1-Boundary pipeline."""
    t_all = time.perf_counter()

    # Identity Gate (#129): run Incumbent A vs Incumbent A on CRN deals.
    gate_s = 0.0
    if int(identity_gate_games) > 0:
        t_g0 = time.perf_counter()
        ya_g, _, _, _, _, _ = _run_full_eval_pass_per_deal(
            pool,
            dispatch_a,
            seed=seed,
            games=identity_gate_games,
            bidirectional=bidirectional,
            indep_dir_seeds=indep_dir_seeds,
            pool_hero_wv=pool_hero_wv,
            opp_wire_version=opp_wire_version,
            shadow_mode=False,
            reservoir_seed=reservoir_seed,
            max_ticks_per_pair=max_ticks_per_pair,
        )
        yb_g, _, _, _, res_g, _ = _run_full_eval_pass_per_deal(
            pool,
            dispatch_a_shadow_a,
            seed=seed,
            games=identity_gate_games,
            bidirectional=bidirectional,
            indep_dir_seeds=indep_dir_seeds,
            pool_hero_wv=pool_hero_wv,
            opp_wire_version=opp_wire_version,
            shadow_mode=True,
            reservoir_seed=reservoir_seed,
            max_ticks_per_pair=max_ticks_per_pair,
        )
        assert res_g is not None
        pool.clear_hanchan_snaps()
        hj_g = np.zeros_like(ya_g)
        _, checks_g = compute_chron_1b_attribution(ya_g, yb_g, hj_g, res_g)
        tot_dis_g = int(np.sum(res_g.m))
        max_delta_g = float(np.max(np.abs(yb_g - ya_g))) if ya_g.size > 0 else 0.0
        gate_passed = (tot_dis_g == 0) and (max_delta_g <= CONSERVATION_TOL)
        gate_s = float(time.perf_counter() - t_g0)
        if not gate_passed:
            raise AssertionError(
                f"Identity gate (A vs A) FAILED: total_disagreements={tot_dis_g}, "
                f"max|Y_B - Y_A|={max_delta_g:.3e}"
            )
        identity_gate_dict: dict[str, Any] = {
            "enabled": True,
            "passed": True,
            "games": int(ya_g.shape[0]),
            "total_disagreements": tot_dis_g,
            "max_abs_delta": _clean_zero(max_delta_g),
            "max_abs_conservation_err": max(
                checks_g["max_abs_pathwise_err_by_component"].values(), default=0.0
            ),
            "wall_s": gate_s,
        }
    else:
        identity_gate_dict = {"enabled": False, "passed": True, "games": 0, "wall_s": 0.0}

    # Pass 0: Incumbent A baseline across all CRN deals.
    t0 = time.perf_counter()
    y_a, dir_a, quad_a, seat_a, _, p0_harv_err = _run_full_eval_pass_per_deal(
        pool,
        dispatch_a,
        seed=seed,
        games=games,
        bidirectional=bidirectional,
        indep_dir_seeds=indep_dir_seeds,
        pool_hero_wv=pool_hero_wv,
        opp_wire_version=opp_wire_version,
        shadow_mode=False,
        reservoir_seed=reservoir_seed,
        max_ticks_per_pair=max_ticks_per_pair,
    )
    pass0_s = float(time.perf_counter() - t0)

    # Pass 1: Challenger B + Shadow A + 1-slot Algorithm-R boundary reservoir sampling.
    t1 = time.perf_counter()
    y_b, dir_b, quad_b, seat_b, reservoir, p1_harv_err = _run_full_eval_pass_per_deal(
        pool,
        dispatch_b_shadow_a,
        seed=seed,
        games=games,
        bidirectional=bidirectional,
        indep_dir_seeds=indep_dir_seeds,
        pool_hero_wv=pool_hero_wv,
        opp_wire_version=opp_wire_version,
        shadow_mode=True,
        reservoir_seed=reservoir_seed,
        max_ticks_per_pair=max_ticks_per_pair,
    )
    pass1_s = float(time.perf_counter() - t1)
    assert reservoir is not None
    if not (
        np.array_equal(dir_a, dir_b)
        and np.array_equal(quad_a, quad_b)
        and np.array_equal(seat_a, seat_b)
    ):
        raise AssertionError("Pass 0 and Pass 1 deal metadata diverged")

    # Pass 2: Single hybrid continuation (Incumbent A) per multi-boundary deal.
    t2 = time.perf_counter()
    h_j = _run_pass2_hybrid_continuations(
        pool,
        dispatch_a,
        reservoir,
        dir_a,
        quad_a,
        seat_a,
        max_ticks_per_pair=max_ticks_per_pair,
    )
    pass2_s = float(time.perf_counter() - t2)

    g_hat, checks = compute_chron_1b_attribution(y_a, y_b, h_j, reservoir)
    checks["pass0_harvest_match_err"] = _clean_zero(p0_harv_err)
    checks["pass1_harvest_match_err"] = _clean_zero(p1_harv_err)

    agg = aggregate_attribution_by_quad(
        y_a,
        y_b,
        g_hat,
        reservoir.cat_counts,
        dir_a,
        quad_a,
        bidirectional=bidirectional,
        indep_dir_seeds=indep_dir_seeds,
        include_by_direction=True,
    )

    n_deals = int(reservoir.num_deals)
    n_zero = int(np.sum(reservoir.m == 0))
    n_single = int(np.sum((reservoir.m >= 1) & (reservoir.n_boundaries == 0)))
    n_multi = int(np.sum(reservoir.n_boundaries >= 1))
    tot_dis = int(np.sum(reservoir.m))
    tot_dec = int(reservoir.total_hero_decisions)
    cat_totals = {
        c_name: int(np.sum(reservoir.cat_counts[:, idx]))
        for idx, c_name in enumerate(CATEGORY_NAMES)
    }
    cat_shares = {
        c_name: _clean_zero(float(cat_totals[c_name]) / float(tot_dis) if tot_dis > 0 else 0.0)
        for c_name in CATEGORY_NAMES
    }

    out: dict[str, Any] = {
        "identity_gate": identity_gate_dict,
        "conservation_checks": checks,
        "disagreement_stats": {
            "total_deals": n_deals,
            "deals_zero_disagree": n_zero,
            "deals_single_category": n_single,
            "deals_multi_boundary": n_multi,
            "total_hero_decisions": tot_dec,
            "total_disagreements": tot_dis,
            "disagreement_rate": _clean_zero(
                float(tot_dis) / float(tot_dec) if tot_dec > 0 else 0.0
            ),
            "mean_m_per_deal": _clean_zero(float(tot_dis) / float(n_deals) if n_deals > 0 else 0.0),
            "mean_boundaries_per_deal": _clean_zero(
                float(np.sum(reservoir.n_boundaries)) / float(n_deals) if n_deals > 0 else 0.0
            ),
            "mean_boundaries_given_multi": _clean_zero(
                float(np.mean(reservoir.n_boundaries[reservoir.n_boundaries >= 1]))
                if n_multi > 0
                else 0.0
            ),
            "pass2_continuations_run": n_multi,
            "category_disagreement_counts": cat_totals,
            "category_disagreement_shares": cat_shares,
        },
        "totals": agg["totals"],
        "attribution": agg["attribution"],
        "timing": {
            "identity_gate_s": gate_s,
            "pass0_s": pass0_s,
            "pass1_s": pass1_s,
            "pass2_s": pass2_s,
            "passes_total_s": float(time.perf_counter() - t_all),
        },
    }
    if "by_direction" in agg:
        out["by_direction"] = agg["by_direction"]
    return out


def _project_events_v73_to_v72(
    ev_u32: np.ndarray, ev_lens: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project Wire-7 `[B, 96]` public events down to Wire-6 `[B, 72]` (preserving `dora0` + tail)."""
    if int(ev_u32.shape[1]) <= 72:
        return ev_u32, ev_lens
    b = int(ev_u32.shape[0])
    out_ev = np.array(ev_u32[:, :72], dtype=np.uint32, copy=True)
    out_el = np.minimum(np.asarray(ev_lens, dtype=np.int32), 72)
    over = np.flatnonzero(np.asarray(ev_lens, dtype=np.int32) > 72)
    for idx in over.tolist():
        el = int(ev_lens[idx])
        if 0 <= idx < b:
            out_ev[idx, 0] = ev_u32[idx, 0]
            out_ev[idx, 1:72] = ev_u32[idx, el - 71 : el]
    return out_ev, out_el


def _resolve_pool_hero_wire(wv_a: int, wv_b: int) -> int:
    """Resolve superset pool wire version supporting mixed wire-6 + wire-8 (or 6 + 7)."""
    a, b = int(wv_a), int(wv_b)
    if a == b:
        return a
    pair = {a, b}
    if pair == {6, 8}:
        return 8
    if pair == {6, 7}:
        return 7
    raise ValueError(
        f"Incompatible mixed hero wire versions ({a}, {b}): wire-7 and wire-8 write distinct "
        "features into `tok_ext_u16` and cannot share a single-pass pool encoding."
    )


def _create_pool_multi_cohort(
    *,
    tables_dir: str,
    cohort_batch: int,
    num_cohorts: int,
    num_threads: int,
    opp_type: str,
    hero_wire_version: int,
    opp_wire_version: int,
) -> Any:
    """Instantiate `_mahcu_tpu_ext.ExtEvalPool` with exact thread heuristic & >= 2 cohorts."""
    mext = importlib.import_module("_mahcu_tpu_ext")
    pool_cls = mext.ExtEvalPool
    opp_norm = str(opp_type).strip().lower()
    req_threads = int(num_threads)
    if req_threads <= 0:
        n_cpus = os.cpu_count() or 0
        if n_cpus > 0:
            if opp_norm == "mortal0308":
                req_threads = min(n_cpus, 34, max(4, n_cpus - 8))
            elif opp_norm == "epsilon760":
                req_threads = min(n_cpus, 28, max(4, n_cpus - 12))
            else:
                req_threads = min(n_cpus, 16, max(4, n_cpus // 2))
    kw: dict[str, Any] = {
        "tables_dir": str(tables_dir),
        "batch_per_cohort": int(cohort_batch),
        "num_cohorts": int(num_cohorts),
        "num_threads": int(req_threads),
        "opp_type": opp_norm,
        "hero_wire_version": int(hero_wire_version),
        "opp_wire_version": int(opp_wire_version),
    }
    if opp_norm == "mortal0308":
        kw["packed_mortal"] = True
    elif opp_norm == "epsilon760":
        kw["epsilon_rel_attr"] = True
    return pool_cls(**kw)


def _parse_buckets(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def run_attrib_chron_1b_tpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run live TPU (or CPU) Chronological 1-Boundary Category Attribution end-to-end."""
    t_setup = time.perf_counter()

    # Configure TPU scoped VMEM BEFORE importing JAX so Mosaic Pallas kernels keep full VMEM.
    cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur_libtpu:
        os.environ["LIBTPU_INIT_ARGS"] = (
            cur_libtpu + f" --xla_tpu_scoped_vmem_limit_kib={int(args.scoped_vmem_kib)}"
        ).strip()
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
        os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

    tpu_pkg_root = Path(__file__).resolve().parents[2]
    if str(tpu_pkg_root) not in sys.path:
        sys.path.insert(0, str(tpu_pkg_root))

    import jax
    from hydra3_tpu.config import (
        CAND_FEAT_COLS_V73,
        TOK_EXT_COLS_V73,
        WIRE_VERSION_V72,
        KernelBackend,
    )
    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        _load_v72_infer_params,
        _make_v72_greedy_jit,
        _OpponentAdapter,
        _pack_eps_dict_to_flat,
        _resolve_v72_cfg_from_ckpt,
        atomic_write_json,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    a_ckpt = str(args.actor_a_ckpt).strip()
    b_ckpt = str(args.actor_b_ckpt).strip()
    a_arch = str(args.actor_a_arch)
    b_arch = str(args.actor_b_arch)
    a_wv_arg = int(args.actor_a_wire_version)
    b_wv_arg = int(args.actor_b_wire_version)
    a_rec = int(args.actor_a_rec_loops)
    b_rec = int(args.actor_b_rec_loops)
    if bool(args.reverse_order):
        a_ckpt, b_ckpt = b_ckpt, a_ckpt
        a_arch, b_arch = b_arch, a_arch
        a_wv_arg, b_wv_arg = b_wv_arg, a_wv_arg
        a_rec, b_rec = b_rec, a_rec

    if not a_ckpt or not b_ckpt:
        raise ValueError("Both --actor-a-ckpt and --actor-b-ckpt are required")
    if not str(args.opp_ckpt).strip():
        raise ValueError("--opp-ckpt is required")

    opp_type = str(args.opp_type).strip().lower()
    raw_cb = max(4, int(args.cohort_batch))
    cohort_b = (raw_cb // 4) * 4
    games = int(args.games)
    gate_games = max(0, int(args.identity_gate_games))
    bidir = bool(args.bidirectional)
    indep_dir = bool(args.indep_dir_seeds)
    dir_quads, _n_dirs, expected_games = _expected_games_spec(games, bidir)
    _, _, expected_gate = _expected_games_spec(gate_games, bidir) if gate_games > 0 else (0, 0, 0)
    max_needed_games = max(expected_games, expected_gate)
    num_cohorts = max(2, (max_needed_games + cohort_b - 1) // cohort_b)

    tmp_cfg = ExtEvalConfig(
        cand_ckpt=a_ckpt,
        opp_type=opp_type,
        opp_ckpt=str(args.opp_ckpt),
        opp_arch=str(args.opp_arch),
        opp_prec=str(args.opp_prec),
        opp_fp32=bool(args.opp_fp32),
        tables_dir=str(args.tables_dir),
        games=games,
        cohort_batch=cohort_b,
        nn_buckets=_parse_buckets(str(args.nn_buckets)),
        p2_buckets=_parse_buckets(str(args.p2_buckets)),
        seed=int(args.seed),
        bidirectional=bidir,
        indep_dir_seeds=indep_dir,
        kernel_backend=args.kernel_backend,
        opp_wire_version=int(args.opp_wire_version),
    )
    opp_prec, _ = tmp_cfg.resolve_opp_prec()
    buckets = tmp_cfg.resolve_buckets(cohort_b)
    p2_buckets = tmp_cfg.resolve_p2_buckets()

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    eff_backend: KernelBackend = "xla" if is_cpu else args.kernel_backend
    rkops_cache: dict[bool, dict[str, Any]] = {}

    def _get_rkops(directed: bool) -> dict[str, Any]:
        k = bool(directed)
        ops = rkops_cache.get(k)
        if ops is None:
            _, ops = make_kernel_ops(eff_backend, directed_graph_bias=k)
            rkops_cache[k] = ops
        return ops

    wv_a_req = WIRE_VERSION_V72 if a_wv_arg == 0 else a_wv_arg
    wv_b_req = WIRE_VERSION_V72 if b_wv_arg == 0 else b_wv_arg
    cfg_a_ckpt = _resolve_v72_cfg_from_ckpt(a_ckpt, a_arch, wire_version=wv_a_req)
    cfg_b_ckpt = _resolve_v72_cfg_from_ckpt(b_ckpt, b_arch, wire_version=wv_b_req)
    rkops_a = _get_rkops(cfg_a_ckpt.directed_graph_bias)
    rkops_b = _get_rkops(cfg_b_ckpt.directed_graph_bias)
    cfg_a, inf_a = _load_v72_infer_params(
        a_ckpt,
        a_arch,
        rkops_a,
        dev,
        seed=42,
        wire_version=cfg_a_ckpt.wire_version,
        cfg_override=cfg_a_ckpt,
        cand_rec_loops=a_rec,
    )
    cfg_b, inf_b = _load_v72_infer_params(
        b_ckpt,
        b_arch,
        rkops_b,
        dev,
        seed=1337,
        wire_version=cfg_b_ckpt.wire_version,
        cfg_override=cfg_b_ckpt,
        cand_rec_loops=b_rec,
    )

    pool_hero_wv = _resolve_pool_hero_wire(cfg_a.wire_version, cfg_b.wire_version)
    agari_cert = bool(args.agari_certified)
    hero_a_jit = _make_v72_greedy_jit(cfg_a, rkops_a, apply_agari_certified=agari_cert)
    if cfg_a == cfg_b and rkops_a is rkops_b:
        hero_b_jit = hero_a_jit
    else:
        hero_b_jit = _make_v72_greedy_jit(cfg_b, rkops_b, apply_agari_certified=agari_cert)

    if opp_type == "v72":
        opp_cfg = _resolve_v72_cfg_from_ckpt(
            str(args.opp_ckpt), str(args.opp_arch), wire_version=int(args.opp_wire_version)
        )
        opp_rkops = _get_rkops(opp_cfg.directed_graph_bias)
        opp_adapter = _OpponentAdapter(
            opp_type,
            str(args.opp_ckpt),
            str(args.opp_arch),
            opp_prec,
            opp_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=opp_cfg.wire_version,
            opp_v72_cfg_override=opp_cfg,
        )
        eff_opp_wv = int(opp_cfg.wire_version)
    else:
        opp_adapter = _OpponentAdapter(
            opp_type,
            str(args.opp_ckpt),
            str(args.opp_arch),
            opp_prec,
            rkops_a,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=int(args.opp_wire_version),
        )
        eff_opp_wv = int(args.opp_wire_version)

    pool = _create_pool_multi_cohort(
        tables_dir=str(args.tables_dir),
        cohort_batch=cohort_b,
        num_cohorts=num_cohorts,
        num_threads=int(args.num_threads),
        opp_type=opp_type,
        hero_wire_version=pool_hero_wv,
        opp_wire_version=eff_opp_wv,
    )
    if opp_type == "mortal0308" and hasattr(pool, "packed_mortal"):
        pool.packed_mortal = True
        opp_adapter.use_packed_mortal = bool(pool.packed_mortal)
    if opp_type == "epsilon760" and hasattr(pool, "epsilon_rel_attr"):
        pool.epsilon_rel_attr = True
    if opp_type == "epsilon760" and hasattr(pool, "epsilon_2d_pack"):
        pool.epsilon_2d_pack = bool(opp_adapter.use_pallas)
    if opp_type == "epsilon760" and hasattr(pool, "epsilon_force_max_bucket"):
        pool.epsilon_force_max_bucket = True

    # Warmup all static Hero + Opponent buckets once before Pass 0 / Identity Gate.
    if not is_cpu:
        warmed_jits: set[int] = set()
        for actor_cfg, actor_jit, actor_inf in (
            (cfg_a, hero_a_jit, inf_a),
            (cfg_b, hero_b_jit, inf_b),
        ):
            if id(actor_jit) in warmed_jits:
                continue
            for bi in buckets:
                w_raw: tuple[np.ndarray, ...] = (
                    np.zeros((bi * 39 * 128,), dtype=np.uint16),
                    np.zeros((bi, actor_cfg.max_events), dtype=np.uint32),
                    np.zeros((bi,), dtype=np.int32),
                    np.full((bi, 32, 16), -1, dtype=np.int8),
                    np.ones((bi,), dtype=np.int32),
                )
                if actor_cfg.has_tok_ext:
                    w_raw = w_raw + (np.zeros((bi * 39 * TOK_EXT_COLS_V73,), dtype=np.uint16),)
                    if actor_cfg.has_cand_feat:
                        w_raw = w_raw + (
                            np.zeros((bi * 32 * CAND_FEAT_COLS_V73,), dtype=np.uint16),
                        )
                jax.block_until_ready(actor_jit(actor_inf, *jax.device_put(w_raw, sh)))
            warmed_jits.add(id(actor_jit))
        opp_adapter.warmup_buckets(buckets, p2_buckets)

    eps_warmed = [False]

    def _maybe_warmup_eps(prep: dict[str, Any]) -> None:
        if eps_warmed[0] or is_cpu or opp_type != "epsilon760":
            return
        sample_ob = prep.get("opp_batch")
        if not isinstance(sample_ob, dict):
            return
        use_2d = isinstance(prep.get("opp_batch_2d"), dict) and (opp_adapter.eps_jit_2d is not None)
        use_flat = (not use_2d) and isinstance(prep.get("opp_batch_flat"), dict)
        pack_2d: Callable[[dict[str, Any]], dict[str, Any]] | None = None
        if use_2d:
            pack_2d = importlib.import_module("hydra3_tpu.ext.epsilon_vmem").pack_eps_dict_to_2d
        force_max_b = bool(getattr(pool, "epsilon_force_max_bucket", False))
        eps_b = (
            tuple(sorted(set(buckets)))
            if force_max_b
            else tuple(
                sorted(set(buckets) | ({64} if (buckets and max(buckets) >= 128) else set()))
            )
        )
        eps_shapes = (
            ((112, 96, 48),) if force_max_b else ((32, 48, 48), (64, 64, 48), (112, 96, 48))
        )
        for bi in eps_b:
            for ev_m, tr_m, act_m in eps_shapes:
                wb: dict[str, Any] = {}
                for k, v in sample_ob.items():
                    if not isinstance(v, np.ndarray):
                        wb[k] = v
                        continue
                    shp = list(v.shape)
                    shp[0] = int(bi)
                    if k in ("event_cat", "event_scalar"):
                        shp[1] = ev_m
                    elif k == "rel_codes":
                        shp[1], shp[2] = 39 + ev_m, 39 + ev_m
                    elif k == "rel_attr":
                        shp[1], shp[2] = 39 + ev_m, 9
                    elif k in (
                        "trans_cat",
                        "trans_scalar",
                        "trans_code",
                        "trans_flags",
                        "discard_exact",
                    ):
                        shp[1] = tr_m
                    elif k in ("action_col", "action_exact", "prior"):
                        shp[1] = act_m
                    arr = np.zeros(tuple(shp), dtype=v.dtype)
                    if k == "n_events":
                        arr[:] = ev_m
                    elif k == "n_actions":
                        arr[:] = min(act_m, 14)
                    elif k == "rel_attr":
                        arr[:, 0, 2] = ev_m + 1
                    wb[k] = arr
                w_prep: dict[str, Any] = {"n_opp": int(bi), "opp_batch": wb}
                if pack_2d is not None:
                    w_prep["opp_batch_2d"] = pack_2d(wb)
                elif use_flat:
                    w_prep["opp_batch_flat"] = _pack_eps_dict_to_flat(wb)
                out_w = opp_adapter.put_and_launch(w_prep, False)
                if out_w is not None:
                    out_w.block_until_ready()
        eps_warmed[0] = True

    def _copy_if_cpu(arr: np.ndarray, *, flatten: bool = False) -> np.ndarray:
        a = arr.reshape(-1) if flatten else arr
        return np.array(a, copy=True) if is_cpu else a

    def _stage_hero_for_cfg(prep: dict[str, Any], cfg: Any) -> tuple[Any, ...] | None:
        if int(prep.get("n_hero", 0)) <= 0:
            return None
        ev_raw = prep["hero_events_u32"]
        el_raw = prep["hero_event_lens"]
        if int(cfg.max_events) < int(ev_raw.shape[1]):
            ev_use, el_use = _project_events_v73_to_v72(ev_raw, el_raw)
        else:
            ev_use, el_use = ev_raw, el_raw
        host_t: tuple[np.ndarray, ...] = (
            _copy_if_cpu(prep["hero_tok_pad128_u16"], flatten=True),
            _copy_if_cpu(ev_use),
            _copy_if_cpu(el_use),
            _copy_if_cpu(prep["hero_desc_bk"]),
            _copy_if_cpu(prep["hero_legal_counts"]),
        )
        if cfg.has_tok_ext and ("hero_tok_ext_u16" in prep):
            host_t = host_t + (_copy_if_cpu(prep["hero_tok_ext_u16"], flatten=True),)
            if cfg.has_cand_feat and ("hero_cand_feat_u16" in prep):
                host_t = host_t + (_copy_if_cpu(prep["hero_cand_feat_u16"], flatten=True),)
        return jax.device_put(host_t, sh)

    def _stage_hero_pair(
        prep: dict[str, Any], cfg_prim: Any, cfg_shad: Any
    ) -> tuple[tuple[Any, ...] | None, tuple[Any, ...] | None]:
        """Stage shared base tensors ONCE to TPU when primary & shadow share event geometry."""
        if int(prep.get("n_hero", 0)) <= 0:
            return None, None
        ev_raw = prep["hero_events_u32"]
        if int(cfg_prim.max_events) != int(cfg_shad.max_events):
            return _stage_hero_for_cfg(prep, cfg_prim), _stage_hero_for_cfg(prep, cfg_shad)
        el_raw = prep["hero_event_lens"]
        ev_use, el_use = (
            _project_events_v73_to_v72(ev_raw, el_raw)
            if int(cfg_prim.max_events) < int(ev_raw.shape[1])
            else (ev_raw, el_raw)
        )
        need_ext = bool(cfg_prim.has_tok_ext or cfg_shad.has_tok_ext) and (
            "hero_tok_ext_u16" in prep
        )
        need_cf = bool(cfg_prim.has_cand_feat or cfg_shad.has_cand_feat) and (
            "hero_cand_feat_u16" in prep
        )
        host_all: list[np.ndarray] = [
            _copy_if_cpu(prep["hero_tok_pad128_u16"], flatten=True),
            _copy_if_cpu(ev_use),
            _copy_if_cpu(el_use),
            _copy_if_cpu(prep["hero_desc_bk"]),
            _copy_if_cpu(prep["hero_legal_counts"]),
        ]
        if need_ext:
            host_all.append(_copy_if_cpu(prep["hero_tok_ext_u16"], flatten=True))
        if need_cf:
            host_all.append(_copy_if_cpu(prep["hero_cand_feat_u16"], flatten=True))
        dev_all = jax.device_put(tuple(host_all), sh)
        base5 = dev_all[:5]
        ext_d = dev_all[5] if need_ext else None
        cf_d = dev_all[6] if (need_ext and need_cf) else (dev_all[5] if need_cf else None)

        def _pick(c: Any) -> tuple[Any, ...]:
            t = base5
            if c.has_tok_ext and ext_d is not None:
                t = t + (ext_d,)
                if c.has_cand_feat and cf_d is not None:
                    t = t + (cf_d,)
            return t

        return _pick(cfg_prim), _pick(cfg_shad)

    def _launch_opp(prep: dict[str, Any]) -> Any:
        if int(prep.get("n_opp", 0)) <= 0:
            return None
        return opp_adapter.put_and_launch(prep, is_cpu)

    def _d2h_opp_only(o_d: Any) -> np.ndarray | None:
        if o_d is None:
            return None
        if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
            _, act0_d, n0, act1_d, n1 = o_d
            a0, a1 = jax.device_get((act0_d, act1_d))
            return np.concatenate(
                (
                    np.asarray(a0, dtype=np.int32)[: int(n0)],
                    np.asarray(a1, dtype=np.int32)[: int(n1)],
                ),
                axis=0,
            )
        return np.asarray(jax.device_get(o_d), dtype=np.int32)

    def _d2h_single(pend: tuple[Any, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
        h_d, o_d = pend
        if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
            _, act0_d, n0, act1_d, n1 = o_d
            if h_d is not None:
                h_r, a0, a1 = jax.device_get((h_d, act0_d, act1_d))
                h_np: np.ndarray | None = np.asarray(h_r, dtype=np.int32)
            else:
                a0, a1 = jax.device_get((act0_d, act1_d))
                h_np = None
            return h_np, np.concatenate(
                (
                    np.asarray(a0, dtype=np.int32)[: int(n0)],
                    np.asarray(a1, dtype=np.int32)[: int(n1)],
                ),
                axis=0,
            )
        if h_d is not None and o_d is not None:
            h_r, o_r = jax.device_get((h_d, o_d))
            return np.asarray(h_r, dtype=np.int32), np.asarray(o_r, dtype=np.int32)
        if h_d is not None:
            return np.asarray(jax.device_get(h_d), dtype=np.int32), None
        return None, _d2h_opp_only(o_d)

    def _d2h_shadow(
        pend: tuple[Any, Any, Any],
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        hb_d, ha_d, o_d = pend
        if isinstance(o_d, tuple) and len(o_d) == 5 and o_d[0] == "split":
            _, act0_d, n0, act1_d, n1 = o_d
            if hb_d is not None and ha_d is not None:
                hb_r, ha_r, a0, a1 = jax.device_get((hb_d, ha_d, act0_d, act1_d))
                hb_np: np.ndarray | None = np.asarray(hb_r, dtype=np.int32)
                ha_np: np.ndarray | None = np.asarray(ha_r, dtype=np.int32)
            else:
                a0, a1 = jax.device_get((act0_d, act1_d))
                hb_np, ha_np = None, None
            o_np = np.concatenate(
                (
                    np.asarray(a0, dtype=np.int32)[: int(n0)],
                    np.asarray(a1, dtype=np.int32)[: int(n1)],
                ),
                axis=0,
            )
            return hb_np, ha_np, o_np
        if hb_d is not None and ha_d is not None and o_d is not None:
            hb_r, ha_r, o_r = jax.device_get((hb_d, ha_d, o_d))
            return (
                np.asarray(hb_r, dtype=np.int32),
                np.asarray(ha_r, dtype=np.int32),
                np.asarray(o_r, dtype=np.int32),
            )
        if hb_d is not None and ha_d is not None:
            hb_r, ha_r = jax.device_get((hb_d, ha_d))
            return np.asarray(hb_r, dtype=np.int32), np.asarray(ha_r, dtype=np.int32), None
        return None, None, _d2h_opp_only(o_d)

    def _resolve_mortal_p2(cohort: int, opp_act: np.ndarray) -> np.ndarray | None:
        p2 = pool.check_mortal_pass2(cohort, opp_act, p2_buckets)
        if int(p2.get("n_pass2", 0)) > 0:
            return opp_adapter.launch_mortal_p2(p2, is_cpu)
        return None

    def _make_dispatch(
        prim_cfg: Any,
        prim_jit: Any,
        prim_inf: Any,
        shad_cfg: Any,
        shad_jit: Any,
        shad_inf: Any,
    ) -> _PairDispatchers:
        def _launch_single(prep: dict[str, Any]) -> tuple[Any, Any]:
            h_args = _stage_hero_for_cfg(prep, prim_cfg)
            h_d = prim_jit(prim_inf, *h_args) if h_args is not None else None
            o_d = _launch_opp(prep)
            return h_d, o_d

        def _launch_pair(prep: dict[str, Any]) -> tuple[Any, Any, Any]:
            pa, sa = _stage_hero_pair(prep, prim_cfg, shad_cfg)
            hp_d = prim_jit(prim_inf, *pa) if pa is not None else None
            hs_d = shad_jit(shad_inf, *sa) if sa is not None else None
            o_d = _launch_opp(prep)
            return hp_d, hs_d, o_d

        return _PairDispatchers(
            opp_type=opp_type,
            buckets=buckets,
            p2_buckets=p2_buckets,
            launch_single=_launch_single,
            launch_shadow_pair=_launch_pair,
            d2h_single=_d2h_single,
            d2h_shadow=_d2h_shadow,
            resolve_mortal_p2=_resolve_mortal_p2,
            on_first_prep=_maybe_warmup_eps,
        )

    dispatch_a = _make_dispatch(cfg_a, hero_a_jit, inf_a, cfg_a, hero_a_jit, inf_a)
    dispatch_b_shadow_a = _make_dispatch(cfg_b, hero_b_jit, inf_b, cfg_a, hero_a_jit, inf_a)
    setup_s = float(time.perf_counter() - t_setup)

    res_seed = (
        int(args.reservoir_seed)
        if int(args.reservoir_seed) >= 0
        else (int(args.seed) ^ _RESERVOIR_SEED_XOR)
    )
    max_ticks_pair = int(args.max_ticks) if int(args.max_ticks) > 0 else 16384

    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.collect()
        gc.disable()
    try:
        core = _run_chron_1b_on_pool(
            pool,
            dispatch_a,
            dispatch_b_shadow_a,
            dispatch_a,
            seed=int(args.seed),
            reservoir_seed=res_seed,
            games=games,
            identity_gate_games=gate_games,
            bidirectional=bidir,
            indep_dir_seeds=indep_dir,
            pool_hero_wv=pool_hero_wv,
            opp_wire_version=eff_opp_wv,
            max_ticks_per_pair=max_ticks_pair,
        )
    finally:
        if gc_was_enabled:
            gc.enable()

    core["timing"]["setup_s"] = setup_s
    core["timing"]["total_wall_s"] = float(setup_s + core["timing"]["passes_total_s"])
    payload: dict[str, Any] = {
        "schema": "hydra3_v72_chron_1b_attrib_v1",
        "config": {
            "actor_a_ckpt_arg": str(args.actor_a_ckpt),
            "actor_b_ckpt_arg": str(args.actor_b_ckpt),
            "effective_incumbent_ckpt": a_ckpt,
            "effective_challenger_ckpt": b_ckpt,
            "reverse_order": bool(args.reverse_order),
            "incumbent_arch": str(cfg_a.preset),
            "challenger_arch": str(cfg_b.preset),
            "incumbent_wire_version": int(cfg_a.wire_version),
            "challenger_wire_version": int(cfg_b.wire_version),
            "pool_hero_wire_version": int(pool_hero_wv),
            "opp_type": opp_type,
            "opp_ckpt": str(args.opp_ckpt),
            "opp_prec": opp_prec,
            "opp_wire_version": int(eff_opp_wv),
            "seed": int(args.seed),
            "reservoir_seed": int(res_seed),
            "games_requested": games,
            "games_actual": expected_games,
            "dir_quads": dir_quads,
            "bidirectional": bidir,
            "indep_dir_seeds": indep_dir,
            "cohort_batch": cohort_b,
            "num_cohorts": num_cohorts,
            "identity_gate_games": gate_games,
            "agari_certified": agari_cert,
            "categories": list(CATEGORY_NAMES),
            "components": list(COMPONENT_NAMES),
        },
        **core,
    }
    if str(args.json_out).strip():
        atomic_write_json(str(args.json_out).strip(), payload)
    _print_summary(payload)
    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    cfg = payload["config"]
    ds = payload["disagreement_stats"]
    tot = payload["totals"]
    chk = payload["conservation_checks"]
    ig = payload["identity_gate"]
    tm = payload["timing"]
    rev_tag = " [REVERSED B->A]" if cfg.get("reverse_order") else ""
    print(
        f"[attrib-chron-1b]{rev_tag} opp={cfg['opp_type']}({cfg['opp_prec']}) "
        f"games={cfg['games_actual']} quads={cfg['dir_quads']} "
        f"wire=(A:v{cfg['incumbent_wire_version']},B:v{cfg['challenger_wire_version']}) "
        f"seed={cfg['seed']} wall={tm['total_wall_s']:.2f}s"
    )
    print(
        f"  IdentityGate: enabled={ig['enabled']} passed={ig['passed']} games={ig['games']} | "
        f"Disagree: {ds['total_disagreements']}/{ds['total_hero_decisions']} "
        f"({100.0 * ds['disagreement_rate']:.2f}%), multi_deals={ds['deals_multi_boundary']}/"
        f"{ds['total_deals']} (mean_B={ds['mean_boundaries_given_multi']:.2f})"
    )
    print(
        f"  Conservation: max_pathwise={max(chk['max_abs_pathwise_err_by_component'].values()):.2e} "
        f"max_thresh={chk['max_abs_threshold_sum_err']:.2e} "
        f"zero_dis_err={chk['max_abs_zero_disagree_err']:.2e}"
    )
    header = (
        f"  {'Category':<22} {'Share':>6}  "
        f"{'Total PL120 (z)':>19}  {'First40 (z)':>17}  {'Top2_60 (z)':>17}  {'Avoid4 (z)':>17}"
    )
    print(header)
    for cname in CATEGORY_NAMES:
        row = payload["attribution"][cname]
        t_s, f_s, t2_s, a4_s = (
            row["total_pl120"],
            row["first_40"],
            row["top2_60"],
            row["avoid4_neg120"],
        )
        print(
            f"  {cname:<22} {100.0 * row['disagreement_share']:5.1f}%  "
            f"{t_s['mean']:+7.2f}±{t_s['se']:5.2f}({t_s['z']:+4.1f})  "
            f"{f_s['mean']:+6.2f}±{f_s['se']:4.2f}({f_s['z']:+4.1f})  "
            f"{t2_s['mean']:+6.2f}±{t2_s['se']:4.2f}({t2_s['z']:+4.1f})  "
            f"{a4_s['mean']:+6.2f}±{a4_s['se']:4.2f}({a4_s['z']:+4.1f})"
        )
    d_t, d_f, d_2, d_4 = (
        tot["delta"]["total_pl120"],
        tot["delta"]["first_40"],
        tot["delta"]["top2_60"],
        tot["delta"]["avoid4_neg120"],
    )
    print(
        f"  {'SUM == DELTA (B-A)':<22} 100.0%  "
        f"{d_t['mean']:+7.2f}±{d_t['se']:5.2f}({d_t['z']:+4.1f})  "
        f"{d_f['mean']:+6.2f}±{d_f['se']:4.2f}({d_f['z']:+4.1f})  "
        f"{d_2['mean']:+6.2f}±{d_2['se']:4.2f}({d_2['z']:+4.1f})  "
        f"{d_4['mean']:+6.2f}±{d_4['se']:4.2f}({d_4['z']:+4.1f})"
    )


class _MockExtEvalPool:
    """Deterministic pure-CPU mock of `ExtEvalPool` + `ExtHanchanSnap` for `--self-test`."""

    def __init__(self, batch_per_cohort: int, num_cohorts: int) -> None:
        self.batch_per_cohort = int(batch_per_cohort)
        self.num_cohorts = int(num_cohorts)
        self._snaps: dict[int, dict[str, Any]] = {}
        self._disable_refill = False
        self._bidirectional = True
        self._dir_quads = 1
        self._cohorts: list[dict[str, Any]] = []
        self._finished_ranks: dict[tuple[int, int, int], int] = {}

    @staticmethod
    def _encode_state(deal_seed: int, step: int) -> tuple[np.ndarray, np.ndarray, int]:
        tok = np.zeros((39, 128), dtype=np.float32)
        desc = np.full((32, 16), -1, dtype=np.int8)
        mode = (deal_seed + step * 3) % 6
        if mode == 0:
            desc[0, 1], desc[1, 1] = 1, 3  # discard vs riichi -> riichi_dama
        elif mode == 1:
            desc[0, 1], desc[1, 1] = 0, 5  # pass vs pon -> call_pass
        elif mode == 2:
            desc[0, 1], desc[1, 1] = 1, 2
            tok[34, 23] = 1.0  # 4th rank
            tok[38, 1] = 1.0  # South round -> fourth_place_recovery
        elif mode == 3:
            desc[0, 1], desc[1, 1] = 1, 2
            tok[34, 22] = 1.0  # 3rd rank
            tok[35, 26] = 1.0  # opp riichi -> third_place_defense
        elif mode == 4:
            desc[0, 1], desc[1, 1] = 1, 2
            tok[34, 20] = 1.0  # 1st rank
            tok[36, 32] = 0.5  # opp 2 melds -> threatened_offense
        else:
            desc[0, 1], desc[1, 1] = 1, 2
            tok[34, 20] = 1.0  # calm 1st -> other
        u32 = tok.view(np.uint32)
        tok_u16 = (u32 >> np.uint32(16)).astype(np.uint16)
        return tok_u16, desc, 2

    @staticmethod
    def _terminal_rank(deal_seed: int, acc: int) -> int:
        return int((deal_seed * 7 + acc * 13 + 3) % 4)

    def reset_ext_eval(
        self,
        seed: int,
        total_games: int,
        bidirectional: bool = True,
        indep_dir_seeds: bool = True,
        use_aivat: bool = False,
        opp_type: str = "v72",
        hero_wire_version: int = 6,
        opp_wire_version: int = 6,
    ) -> None:
        del indep_dir_seeds, use_aivat, opp_type, hero_wire_version, opp_wire_version
        self._disable_refill = False
        self._bidirectional = bool(bidirectional)
        dir_quads, n_dirs, expected = _expected_games_spec(total_games, bidirectional)
        self._dir_quads = dir_quads
        self._finished_ranks.clear()
        deals = [(d, q, s) for d in range(n_dirs) for q in range(dir_quads) for s in range(4)]
        assert len(deals) == expected
        self._cohorts = []
        cursor = 0
        for _ in range(self.num_cohorts):
            lanes: list[dict[str, Any]] = []
            for _g in range(self.batch_per_cohort):
                if cursor < expected:
                    d, q, s = deals[cursor]
                    cursor += 1
                    d_seed = int(seed) * 97 + d * 1009 + q * 37 + s * 5
                    lanes.append(
                        {
                            "dir": d,
                            "quad": q,
                            "seat": s,
                            "seed": d_seed,
                            "step": 0,
                            "max_steps": 6 + (d_seed % 5),
                            "acc": 0,
                            "done": False,
                            "rank4": np.array([0, 1, 2, 3], dtype=np.uint8),
                        }
                    )
                else:
                    lanes.append(
                        {
                            "dir": 0,
                            "quad": -1,
                            "seat": 0,
                            "seed": 0,
                            "step": 0,
                            "max_steps": 0,
                            "acc": 0,
                            "done": True,
                            "rank4": np.array([0, 1, 2, 3], dtype=np.uint8),
                        }
                    )
            self._cohorts.append({"lanes": lanes, "hero_nn_lanes": []})

    def _build_prep(self, cohort: int) -> dict[str, Any]:
        coh = self._cohorts[cohort]
        active = [g for g, st in enumerate(coh["lanes"]) if not st["done"]]
        coh["hero_nn_lanes"] = active
        n_h = len(active)
        if n_h == 0:
            return {"cohort_done": True, "n_hero": 0, "n_opp": 0}
        tok = np.zeros((n_h, 39, 128), dtype=np.uint16)
        desc = np.full((n_h, 32, 16), -1, dtype=np.int8)
        lc = np.full((n_h,), 2, dtype=np.int32)
        ev = np.zeros((n_h, 72), dtype=np.uint32)
        el = np.ones((n_h,), dtype=np.int32)
        for slot, g in enumerate(active):
            st = coh["lanes"][g]
            t_u16, d_i8, n_leg = self._encode_state(st["seed"], st["step"])
            tok[slot], desc[slot], lc[slot] = t_u16, d_i8, n_leg
            ev[slot, 0] = np.uint32(st["seed"] + st["step"] * 17)
        return {
            "cohort_done": False,
            "n_hero": n_h,
            "n_opp": 0,
            "hero_tok_pad128_u16": tok,
            "hero_events_u32": ev,
            "hero_event_lens": el,
            "hero_desc_bk": desc,
            "hero_legal_counts": lc,
        }

    def prepare_cohort_initial(
        self, cohort: int, b_hero_buckets: Sequence[int], b_opp_buckets: Sequence[int]
    ) -> dict[str, Any]:
        del b_hero_buckets, b_opp_buckets
        return self._build_prep(cohort)

    def step_and_prepare_v72(
        self,
        cohort: int,
        hero_cand_idx: np.ndarray | None,
        opp_cand_idx: np.ndarray | None,
        b_hero_buckets: Sequence[int],
        b_opp_buckets: Sequence[int],
    ) -> dict[str, Any]:
        del opp_cand_idx, b_hero_buckets, b_opp_buckets
        coh = self._cohorts[cohort]
        active = coh["hero_nn_lanes"]
        assert hero_cand_idx is not None or not active
        for slot, g in enumerate(active):
            st = coh["lanes"][g]
            act = int(hero_cand_idx[slot]) if hero_cand_idx is not None else 0
            st["acc"] = st["acc"] * 3 + (act + 1) * (st["step"] + 1)
            st["step"] += 1
            if st["step"] >= st["max_steps"]:
                st["done"] = True
                rk = self._terminal_rank(st["seed"], st["acc"])
                r4 = np.zeros((4,), dtype=np.uint8)
                others = [r for r in range(4) if r != rk]
                oi = 0
                for p in range(4):
                    if p == st["seat"]:
                        r4[p] = rk
                    else:
                        r4[p] = others[oi]
                        oi += 1
                st["rank4"] = r4
                if not self._disable_refill:
                    self._finished_ranks[(st["dir"], st["quad"], st["seat"])] = rk
        return self._build_prep(cohort)

    def debug_cohort_summary(self, cohort: int) -> dict[str, Any]:
        coh = self._cohorts[cohort]
        return {
            "lane_quad": np.array([st["quad"] for st in coh["lanes"]], dtype=np.int32),
            "lane_dir": np.array([st["dir"] for st in coh["lanes"]], dtype=np.int32),
            "lane_seat": np.array([st["seat"] for st in coh["lanes"]], dtype=np.int32),
            "hero_nn_lanes": np.array(coh["hero_nn_lanes"], dtype=np.int32),
        }

    def clear_hanchan_snaps(self) -> None:
        self._snaps.clear()

    def save_hanchan_snaps(self, cohort: int, lanes: np.ndarray, dst_slots: np.ndarray) -> None:
        coh = self._cohorts[cohort]
        for g, slot in zip(lanes.tolist(), dst_slots.tolist()):
            st = coh["lanes"][int(g)]
            self._snaps[int(slot)] = {**st, "rank4": st["rank4"].copy()}

    def load_hanchan_snaps(
        self,
        cohort: int,
        snap_ids: np.ndarray,
        force_first_actions: np.ndarray | None = None,
        b_hero_buckets: Sequence[int] = (),
        b_opp_buckets: Sequence[int] = (),
    ) -> dict[str, Any]:
        del force_first_actions, b_hero_buckets, b_opp_buckets
        self._disable_refill = True
        lanes: list[dict[str, Any]] = []
        for sid in snap_ids.tolist():
            sn = self._snaps[int(sid)]
            lanes.append({**sn, "rank4": sn["rank4"].copy()})
        while len(lanes) < self.batch_per_cohort:
            lanes.append(
                {
                    "dir": 0,
                    "quad": -1,
                    "seat": 0,
                    "seed": 0,
                    "step": 0,
                    "max_steps": 0,
                    "acc": 0,
                    "done": True,
                    "rank4": np.array([0, 1, 2, 3], dtype=np.uint8),
                }
            )
        self._cohorts[cohort] = {"lanes": lanes, "hero_nn_lanes": []}
        return self._build_prep(cohort)

    def get_cohort_terminal_results(self, cohort: int) -> dict[str, Any]:
        coh = self._cohorts[cohort]
        return {
            "terminated": np.array([1 if st["done"] else 0 for st in coh["lanes"]], dtype=np.uint8),
            "rank4": np.stack([st["rank4"] for st in coh["lanes"]], axis=0),
            "lane_quad": np.array([st["quad"] for st in coh["lanes"]], dtype=np.int32),
            "lane_dir": np.array([st["dir"] for st in coh["lanes"]], dtype=np.int32),
            "lane_seat": np.array([st["seat"] for st in coh["lanes"]], dtype=np.int32),
        }

    def get_finished_quad_aivat_and_combat(self) -> dict[str, Any]:
        q1 = np.zeros((self._dir_quads, 4), dtype=np.float64)
        q3 = np.zeros((self._dir_quads if self._bidirectional else 0, 4), dtype=np.float64)
        for (d, q, _s), rk in self._finished_ranks.items():
            if d == 0:
                q1[q, rk] += 0.25
            elif self._bidirectional:
                q3[q, rk] += 0.25
        return {"quads_1v3_p": q1, "quads_3v1_p": q3}


def run_self_test() -> int:
    """Pure-CPU verification of exact unbiasedness, conservation, categories, and 3-pass flow."""
    t0 = time.perf_counter()

    # 1. Exact 4-component PL120 payoff identity & 4-seat zero-sum symmetry.
    for d_id in (0, 1):
        vecs = np.stack([payoff_4vec_from_rank(r, dir_id=d_id) for r in range(4)], axis=0)
        assert float(np.max(np.abs(vecs[:, 0] - np.sum(vecs[:, 1:], axis=1)))) < 1.0e-12
        assert float(np.max(np.abs(np.sum(vecs, axis=0)))) < 1.0e-12

    # 2. All 6 disjoint strategic categories in strict priority order + BF16 u16 parity.
    n_cases = 11
    tok_f = np.zeros((n_cases, 39, 128), dtype=np.float32)
    desc = np.full((n_cases, 32, 16), -1, dtype=np.int8)
    aa = np.zeros((n_cases,), dtype=np.int32)
    ab = np.ones((n_cases,), dtype=np.int32)
    # 0: riichi beats 4th-south + threat
    desc[0, 0, 1], desc[0, 1, 1] = 1, 3
    tok_f[0, 34, 23], tok_f[0, 38, 1], tok_f[0, 35, 26] = 1.0, 1.0, 1.0
    # 1: call (pon=5) beats 4th-south + threat
    desc[1, 0, 1], desc[1, 1, 1] = 0, 5
    tok_f[1, 34, 23], tok_f[1, 38, 9], tok_f[1, 36, 32] = 1.0, 1.0, 0.5
    # 2: ankan (7) -> call_pass
    desc[2, 0, 1], desc[2, 1, 1] = 7, 1
    # 3: 4th place South -> fourth_place_recovery (beats threat)
    desc[3, 0, 1], desc[3, 1, 1] = 1, 2
    tok_f[3, 34, 23], tok_f[3, 38, 1], tok_f[3, 37, 26] = 1.0, 1.0, 1.0
    # 4: 4th place East under threat -> threatened_offense (NOT fourth_place_recovery)
    desc[4, 0, 1], desc[4, 1, 1] = 1, 2
    tok_f[4, 34, 23], tok_f[4, 38, 0], tok_f[4, 35, 27] = 1.0, 1.0, 1.0
    # 5: 3rd place under riichi threat -> third_place_defense
    desc[5, 0, 1], desc[5, 1, 1] = 1, 2
    tok_f[5, 34, 22], tok_f[5, 35, 26] = 1.0, 1.0
    # 6: 2nd place with small lead (col 45 = 1) under >=2 melds -> third_place_defense
    desc[6, 0, 1], desc[6, 1, 1] = 1, 2
    tok_f[6, 34, 21], tok_f[6, 38, 45], tok_f[6, 36, 33] = 1.0, 1.0, 0.5
    # 7: 2nd place with comfortable lead (col 45 = 0) under threat -> threatened_offense
    desc[7, 0, 1], desc[7, 1, 1] = 1, 2
    tok_f[7, 34, 21], tok_f[7, 38, 45], tok_f[7, 35, 26] = 1.0, 0.0, 1.0
    # 8: 1st place under threat -> threatened_offense
    desc[8, 0, 1], desc[8, 1, 1] = 1, 2
    tok_f[8, 34, 20], tok_f[8, 37, 32] = 1.0, 0.75
    # 9: 3rd place with NO threat (only 1 meld = 0.25) -> other
    desc[9, 0, 1], desc[9, 1, 1] = 1, 2
    tok_f[9, 34, 22], tok_f[9, 35, 32] = 1.0, 0.25
    # 10: 4th place East with NO threat -> other
    desc[10, 0, 1], desc[10, 1, 1] = 1, 2
    tok_f[10, 34, 23], tok_f[10, 38, 0] = 1.0, 1.0

    expected_cats = np.array([0, 1, 1, 2, 4, 3, 3, 4, 4, 5, 5], dtype=np.int32)
    got_f32 = classify_disagreements_batch(tok_f, desc, aa, ab)
    tok_u16 = (tok_f.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    got_u16 = classify_disagreements_batch(tok_u16, desc, aa, ab)
    assert np.array_equal(got_f32, expected_cats), (got_f32, expected_cats)
    assert np.array_equal(got_u16, expected_cats), (got_u16, expected_cats)
    assert classify_disagreement(tok_u16[5], desc[5], 0, 1) == 3

    # 3. Exact unbiasedness (E_J[G_hat] == true_G to 1e-12) + pathwise conservation on EVERY J.
    rng = np.random.default_rng(20261227)
    test_seqs = [
        [0, 0, 2, 2, 2, 1, 5, 5, 3],
        [0, 1, 0, 1, 0, 4],
        [2, 5],
        [4, 4, 4, 0, 3, 3, 1, 1, 2, 5, 0],
    ]
    max_unbias_err = 0.0
    max_path_err = 0.0
    max_thresh_err = 0.0
    for seq in test_seqs:
        m_len = len(seq)
        # Build arbitrary rank-derived 4-component trajectory H_0 .. H_m (each preserves total==sum).
        ranks_traj = rng.integers(0, 4, size=(m_len + 1,))
        dir_t = int(rng.integers(0, 2))
        h_traj = np.stack([payoff_4vec_from_rank(int(r), dir_id=dir_t) for r in ranks_traj], axis=0)
        y_a_1 = h_traj[0:1]
        y_b_1 = h_traj[-1:]
        true_g = np.zeros((NUM_CATEGORIES, NUM_COMPONENTS), dtype=np.float64)
        for j in range(1, m_len + 1):
            true_g[seq[j - 1]] += h_traj[j] - h_traj[j - 1]
        boundaries = [j for j in range(1, m_len) if seq[j - 1] != seq[j]]
        assert boundaries

        enum_g = np.zeros((len(boundaries), NUM_CATEGORIES, NUM_COMPONENTS), dtype=np.float64)
        for bi, j_b in enumerate(boundaries):
            res = BoundaryReservoirState.create(1)
            res.m[0] = m_len
            for c_v in seq:
                res.cat_counts[0, c_v] += 1
            res.n_boundaries[0] = len(boundaries)
            res.sampled_j[0] = j_b
            res.sampled_c_left[0] = seq[j_b - 1]
            res.sampled_c_right[0] = seq[j_b]
            res.has_snap[0] = True
            gh_b, chk_b = compute_chron_1b_attribution(
                y_a_1, y_b_1, h_traj[j_b : j_b + 1], res, tol=1.0e-12
            )
            enum_g[bi] = gh_b[0]
            max_path_err = max(
                max_path_err, max(chk_b["max_abs_pathwise_err_by_component"].values())
            )
            max_thresh_err = max(max_thresh_err, chk_b["max_abs_threshold_sum_err"])

        mean_g = np.mean(enum_g, axis=0)
        err_u = float(np.max(np.abs(mean_g - true_g)))
        max_unbias_err = max(max_unbias_err, err_u)
        assert err_u < 1.0e-12, f"Unbiasedness error {err_u:.3e} >= 1e-12"

    # 4. Edge cases: m == 0 (exact zero + #129 guard) and n_boundaries == 0 (single-category exact).
    res_edge = BoundaryReservoirState.create(2)
    res_edge.m[0] = 0
    res_edge.m[1] = 5
    res_edge.cat_counts[1, 3] = 5
    res_edge.n_boundaries[1] = 0
    ya_e = np.stack([payoff_4vec_from_rank(1, 0), payoff_4vec_from_rank(3, 0)], axis=0)
    yb_e = np.stack([payoff_4vec_from_rank(1, 0), payoff_4vec_from_rank(0, 0)], axis=0)
    gh_e, _ = compute_chron_1b_attribution(ya_e, yb_e, np.zeros_like(ya_e), res_edge, tol=1.0e-12)
    assert float(np.max(np.abs(gh_e[0]))) == 0.0
    assert float(np.max(np.abs(gh_e[1, 3] - (yb_e[1] - ya_e[1])))) < 1.0e-12
    assert float(np.max(np.abs(gh_e[1, [0, 1, 2, 4, 5]]))) == 0.0
    # Verify #129 violation raises AssertionError when m==0 but Y_B != Y_A.
    raised_129 = False
    try:
        yb_bad = yb_e.copy()
        yb_bad[0] = payoff_4vec_from_rank(2, 0)
        compute_chron_1b_attribution(ya_e, yb_bad, np.zeros_like(ya_e), res_edge, tol=1.0e-12)
    except AssertionError:
        raised_129 = True
    assert raised_129, "Expected AssertionError for m == 0 with Y_B != Y_A"

    # 5. Algorithm-R reservoir uniformity over 40,000 independent streams with 5 boundaries.
    n_trials = 40_000
    seq_r = [0, 0, 1, 2, 2, 3, 4, 5]  # boundaries at J in {2, 3, 5, 6, 7} (5 total)
    exp_js = (2, 3, 5, 6, 7)
    res_u = BoundaryReservoirState.create(n_trials)
    d_ids_u = np.arange(n_trials, dtype=np.int32)
    for c_val in seq_r:
        res_u.record_tick_disagreements(
            d_ids_u, d_ids_u, np.full((n_trials,), c_val, dtype=np.int32), rng
        )
    assert bool(np.all(res_u.n_boundaries == len(exp_js)))
    assert bool(np.all(res_u.has_snap))
    se_u = math.sqrt(0.2 * 0.8 / float(n_trials))
    for j_val in exp_js:
        freq = float(np.mean(res_u.sampled_j == j_val))
        assert abs(freq - 0.2) < 4.5 * se_u, f"Algorithm-R non-uniform: J={j_val} freq={freq:.5f}"

    # 6. End-to-end 3-pass + Identity Gate + reverse-order symmetry on deterministic MockExtEvalPool.
    mock_pool = _MockExtEvalPool(batch_per_cohort=8, num_cohorts=2)

    def _act_a(prep: dict[str, Any]) -> np.ndarray | None:
        nh = int(prep.get("n_hero", 0))
        if nh <= 0:
            return None
        return np.zeros((nh,), dtype=np.int32)

    def _act_b(prep: dict[str, Any]) -> np.ndarray | None:
        nh = int(prep.get("n_hero", 0))
        if nh <= 0:
            return None
        ev0 = np.asarray(prep["hero_events_u32"][:nh, 0], dtype=np.int64)
        return ((ev0 % 3) != 0).astype(np.int32)

    def _mk_mock_disp(
        prim: Callable[[dict[str, Any]], np.ndarray | None],
        shad: Callable[[dict[str, Any]], np.ndarray | None],
    ) -> _PairDispatchers:
        return _PairDispatchers(
            opp_type="v72",
            buckets=(8,),
            p2_buckets=(8,),
            launch_single=lambda p: (prim(p), None),
            launch_shadow_pair=lambda p: (prim(p), shad(p), None),
            d2h_single=lambda x: x,
            d2h_shadow=lambda x: x,
            resolve_mortal_p2=lambda _c, _o: None,
        )

    res_ab = _run_chron_1b_on_pool(
        mock_pool,
        _mk_mock_disp(_act_a, _act_a),
        _mk_mock_disp(_act_b, _act_a),
        _mk_mock_disp(_act_a, _act_a),
        seed=91000,
        reservoir_seed=12345,
        games=16,
        identity_gate_games=8,
        bidirectional=True,
        indep_dir_seeds=True,
        pool_hero_wv=6,
        opp_wire_version=6,
        max_ticks_per_pair=256,
    )
    res_ba = _run_chron_1b_on_pool(
        mock_pool,
        _mk_mock_disp(_act_b, _act_b),
        _mk_mock_disp(_act_a, _act_b),
        _mk_mock_disp(_act_b, _act_b),
        seed=91000,
        reservoir_seed=12345,
        games=16,
        identity_gate_games=8,
        bidirectional=True,
        indep_dir_seeds=True,
        pool_hero_wv=6,
        opp_wire_version=6,
        max_ticks_per_pair=256,
    )
    assert res_ab["identity_gate"]["passed"] and res_ba["identity_gate"]["passed"]
    assert res_ab["disagreement_stats"]["deals_multi_boundary"] > 0
    for comp in COMPONENT_NAMES:
        d_ab = float(res_ab["totals"]["delta"][comp]["mean"])
        d_ba = float(res_ba["totals"]["delta"][comp]["mean"])
        assert abs(d_ab + d_ba) < 1.0e-12, (comp, d_ab, d_ba)
        sum_cat = sum(float(res_ab["attribution"][c][comp]["mean"]) for c in CATEGORY_NAMES)
        assert abs(sum_cat - d_ab) < 1.0e-12, (comp, sum_cat, d_ab)

    wall_ms = 1000.0 * (time.perf_counter() - t0)
    print(
        f"[attrib-chron-1b --self-test] PASS in {wall_ms:.1f} ms | "
        f"unbias_err={max_unbias_err:.2e} pathwise_err={max_path_err:.2e} "
        f"thresh_err={max_thresh_err:.2e} mock_multi={res_ab['disagreement_stats']['deals_multi_boundary']}/16"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Report #6.1 §5 Chronological 1-Boundary Category Attribution on TPU v6e-1 "
            "(exact pathwise conservation across total PL120 & all 3 placement thresholds)."
        )
    )
    ap.add_argument(
        "--actor-a-ckpt",
        default="",
        help="Incumbent Hero checkpoint (auto-detects wire 6/7/8 and arch preset).",
    )
    ap.add_argument(
        "--actor-b-ckpt",
        default="",
        help="Challenger Hero checkpoint (auto-detects wire 6/7/8 and arch preset).",
    )
    ap.add_argument("--actor-a-arch", default="auto")
    ap.add_argument("--actor-b-arch", default="auto")
    ap.add_argument(
        "--actor-a-wire-version",
        type=int,
        default=0,
        choices=(0, 6, 7, 8),
        help="Incumbent wire version override (0 = auto-detect from checkpoint).",
    )
    ap.add_argument(
        "--actor-b-wire-version",
        type=int,
        default=0,
        choices=(0, 6, 7, 8),
        help="Challenger wire version override (0 = auto-detect from checkpoint).",
    )
    ap.add_argument("--actor-a-rec-loops", type=int, default=0)
    ap.add_argument("--actor-b-rec-loops", type=int, default=0)
    ap.add_argument(
        "--reverse-order",
        action="store_true",
        help="Swap A <-> B (Challenger as incumbent, Incumbent as challenger) per §5.4.",
    )
    ap.add_argument(
        "--opp-type",
        default="mortal0308",
        choices=("mortal0308", "epsilon760", "v71", "v72"),
    )
    ap.add_argument("--opp-ckpt", default="", help="Opponent checkpoint / weights path.")
    ap.add_argument("--opp-arch", default="auto")
    ap.add_argument("--opp-wire-version", type=int, default=6, choices=(6, 7, 8))
    ap.add_argument("--opp-prec", default="auto", choices=("auto", "fp32", "tf32", "bf16"))
    ap.add_argument(
        "--opp-fp32",
        action="store_true",
        help="Force IEEE FP32 precision for opponent (default for mortal0308).",
    )
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    ap.add_argument("--games", type=int, default=1024, help="Total CRN deals (default: 1024).")
    ap.add_argument(
        "--cohort-batch", type=int, default=512, help="Games per cohort (default: 512)."
    )
    ap.add_argument(
        "--nn-buckets", default="", help="Optional comma-separated static B_nn buckets."
    )
    ap.add_argument("--p2-buckets", default="32,128", help="Static Mortal Pass-2 buckets.")
    ap.add_argument("--seed", type=int, default=91000, help="Mirror-quad eval seed (91000/81000).")
    ap.add_argument(
        "--reservoir-seed",
        type=int,
        default=-1,
        help="Algorithm-R boundary sampling RNG seed (< 0 derives deterministically from --seed).",
    )
    ap.add_argument(
        "--bidirectional",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run symmetric 1v3 + 3v1 bidirectional evaluation (default: enabled).",
    )
    ap.add_argument(
        "--indep-dir-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use independent 64-bit salt for 3v1 direction (default: enabled).",
    )
    ap.add_argument(
        "--identity-gate-games",
        type=int,
        default=128,
        help="A-vs-A Theorem #129 CRN identity gate deals before Pass 0 (0 disables; default: 128).",
    )
    ap.add_argument(
        "--kernel-backend",
        default="tier2",
        choices=("xla", "tier15", "tier2"),
    )
    ap.add_argument("--scoped-vmem-kib", type=int, default=98304)
    ap.add_argument("--num-threads", type=int, default=0)
    ap.add_argument("--max-ticks", type=int, default=0)
    ap.add_argument(
        "--agari-certified",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    ap.add_argument("--json-out", default="", help="Output path for attribution JSON report.")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU unit checks (unbiasedness, conservation, categories, mock 3-pass) and exit.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if bool(args.self_test):
        return run_self_test()
    run_attrib_chron_1b_tpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
