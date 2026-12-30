"""Standalone Report #6.1 (#7) Phase C1 Mixed-Table F1/F2 Own-Seat Diagnostic on TPU.

Separates individual own-seat strength (D) from cross-seat clone spillover (S) against a fixed
external opponent O (Mortal-0308 / Epsilon-760 / Hydra 7.1.1 / Hydra 7.2) across the four
3v1 populations:

  - F0 (O A A A): verification endpoint with 0 challenger B seats, 3 incumbent A seats
  - F1 (O B A A): mixed table with 1 B seat, 2 A seats (balanced across 3 relative positions)
  - F2 (O B B A): mixed table with 2 B seats, 1 A seat (balanced across 3 relative positions)
  - F3 (O B B B): verification endpoint with 3 B seats, 0 A seats

Implements the exact zero-sum Arena PL120 payoff decomposition (Report #6.1 §6.1-§6.3, Lean 4
Theorem #133), strict quad-clustered paired SEs, 3-level finite differences, optional §6.2
zero-expectation endpoint seat-contrast control variates, and dual-model JIT routing supporting
mixed wire versions (e.g. wire=6 Actor A alongside wire=8 retro-residual Actor B).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

U_PL120: np.ndarray = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
K_Z95: float = 1.9599639845400542

ARM_ORDER: tuple[str, ...] = ("F0", "F1", "F2", "F3")
ARM_K_B: dict[str, int] = {"F0": 0, "F1": 1, "F2": 2, "F3": 3}
ARM_LABELS: dict[str, str] = {
    "F0": "O A A A",
    "F1": "O B A A",
    "F2": "O B B A",
    "F3": "O B B B",
}
ARM_REL_PATTERNS: dict[str, tuple[tuple[int, int, int, int], ...]] = {
    "F0": ((0, 1, 1, 1), (0, 1, 1, 1), (0, 1, 1, 1)),
    "F1": ((0, 2, 1, 1), (0, 1, 2, 1), (0, 1, 1, 2)),
    "F2": ((0, 2, 2, 1), (0, 2, 1, 2), (0, 1, 2, 2)),
    "F3": ((0, 2, 2, 2), (0, 2, 2, 2), (0, 2, 2, 2)),
}

VERDICT_DESCRIPTIONS: dict[str, str] = {
    "INDIVIDUAL_DEGRADATION": "D < 0, S < 0: challenger loses individually and hurts tablemates.",
    "CLONE_INTERFERENCE": (
        "D > 0, S < 0: challenger gains individually but produces negative cross-seat spillover."
    ),
    "TEAM_SACRIFICE": (
        "D < 0, S > 0: challenger loses individually while indirectly aiding other Hydra seats."
    ),
    "PURE_WIN": "D > 0, S > 0: challenger gains individually and improves surrounding Hydra seats.",
    "BOUNDARY_TIE": "D == 0 or S == 0: exact boundary between diagnostic quadrants.",
}


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else float(v)


def _student_t_crit95(df: float) -> float:
    """Two-sided 95% Student-t critical value (self-contained, zero JAX import)."""
    if (not math.isfinite(df)) or df <= 0.0 or df > 1.0e6:
        return K_Z95
    if abs(df - 1.0) < 1.0e-12:
        return 12.706204736432095
    if abs(df - 2.0) < 1.0e-12:
        return 4.302652729911275
    z = K_Z95
    z2 = z * z
    inv_df = 1.0 / df
    g1 = (z2 + 1.0) * z * 0.25
    g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0
    g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0
    g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92160.0
    return float(z + inv_df * (g1 + inv_df * (g2 + inv_df * (g3 + inv_df * g4))))


def _stat_from_mean_se(mean: float, se: float, n_quads: int) -> dict[str, float]:
    m = _clean_zero(float(mean))
    s = max(0.0, float(se))
    df = float(max(1, int(n_quads) - 1))
    t_crit = _student_t_crit95(df) if int(n_quads) >= 2 else K_Z95
    z_val = (m / s) if s > 1.0e-15 else 0.0
    return {
        "n_quads": int(n_quads),
        "mean": m,
        "se": _clean_zero(s),
        "z": _clean_zero(z_val),
        "ci95_lo": _clean_zero(m - t_crit * s),
        "ci95_hi": _clean_zero(m + t_crit * s),
    }


def summarize_quad_series(values: np.ndarray) -> dict[str, float]:
    """Compute quad-clustered mean, sample std, SE, z-score, and 95% Student-t CI."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        raise ValueError("summarize_quad_series requires at least one quad observation")
    mean = float(np.mean(arr))
    if n >= 2:
        std = float(np.std(arr, ddof=1))
        se = std / math.sqrt(float(n))
        t_crit = _student_t_crit95(float(n - 1))
    else:
        std = 0.0
        se = 0.0
        t_crit = K_Z95
    z_val = (mean / se) if se > 1.0e-15 else 0.0
    return {
        "n_quads": n,
        "mean": _clean_zero(mean),
        "std": _clean_zero(std),
        "se": _clean_zero(se),
        "z": _clean_zero(z_val),
        "ci95_lo": _clean_zero(mean - t_crit * se),
        "ci95_hi": _clean_zero(mean + t_crit * se),
    }


def classify_diagnostic_verdict(d_val: float, s_val: float) -> str:
    """Classify Report #6.1 §6.3 diagnostic quadrant from (D, S)."""
    if d_val < 0.0 and s_val < 0.0:
        return "INDIVIDUAL_DEGRADATION"
    if d_val > 0.0 and s_val < 0.0:
        return "CLONE_INTERFERENCE"
    if d_val < 0.0 and s_val > 0.0:
        return "TEAM_SACRIFICE"
    if d_val > 0.0 and s_val > 0.0:
        return "PURE_WIN"
    return "BOUNDARY_TIE"


def _atomic_write_json_local(path: str | Path, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}")
    try:
        text = json.dumps(payload, indent=2) + "\n"
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


@dataclass
class ArmQuadSummary:
    """Validated quad-clustered payoff summary for one mixed-table arm (F0/F1/F2/F3)."""

    arm: str
    k_b: int
    n_games: int
    n_quads: int
    quad_ids: np.ndarray
    quad_F: np.ndarray
    quad_u_a: np.ndarray
    quad_u_b: np.ndarray
    quad_G: np.ndarray
    quad_u_o: np.ndarray
    quad_score_o: np.ndarray
    quad_rank_o: np.ndarray
    quad_pat_idx: np.ndarray
    pat_counts: tuple[int, int, int]
    per_game_u4: dict[tuple[int, int], np.ndarray]
    per_game_policy: dict[tuple[int, int], np.ndarray]
    F_stat: dict[str, float]
    G_stat: dict[str, float] | None
    u_a_stat: dict[str, float] | None
    u_b_stat: dict[str, float] | None
    by_rel_pattern: dict[str, dict[str, Any]]
    max_zero_sum_err: float

    def to_json_dict(self, *, save_quad_vectors: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "arm": self.arm,
            "label": ARM_LABELS[self.arm],
            "k_b": int(self.k_b),
            "rel_patterns": [list(p) for p in ARM_REL_PATTERNS[self.arm]],
            "n_games": int(self.n_games),
            "n_quads": int(self.n_quads),
            "pat_counts": [int(x) for x in self.pat_counts],
            "max_zero_sum_err": float(self.max_zero_sum_err),
            "F": dict(self.F_stat),
            "u_A": dict(self.u_a_stat) if self.u_a_stat is not None else None,
            "u_B": dict(self.u_b_stat) if self.u_b_stat is not None else None,
            "G": dict(self.G_stat) if self.G_stat is not None else None,
            "u_O_mean": _clean_zero(float(np.mean(self.quad_u_o))),
            "score_O_mean": _clean_zero(float(np.mean(self.quad_score_o))),
            "rank_rates_O": [float(x) for x in np.mean(self.quad_rank_o, axis=0)],
            "by_rel_pattern": self.by_rel_pattern,
        }
        if save_quad_vectors:
            out["quad_ids"] = [int(x) for x in self.quad_ids]
            out["quad_F"] = [float(x) for x in self.quad_F]
            if self.k_b in (1, 2):
                out["quad_G"] = [float(x) for x in self.quad_G]
        return out


@dataclass(frozen=True)
class EndpointSpec:
    """Endpoint F0 or F3 data (either from a live arm or loaded via --f0-f3-from-json)."""

    arm: str
    mean: float
    se: float
    n_quads: int
    source: str
    quad_ids: np.ndarray | None = None
    quad_F: np.ndarray | None = None
    raw_mean: float | None = None
    raw_se: float | None = None

    def to_json_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "arm": self.arm,
            "mean": _clean_zero(self.mean),
            "se": _clean_zero(self.se),
            "n_quads": int(self.n_quads),
            "source": self.source,
            "has_quad_vectors": bool(self.quad_ids is not None and self.quad_F is not None),
        }
        if self.raw_mean is not None:
            d["raw_mean"] = _clean_zero(self.raw_mean)
        if self.raw_se is not None:
            d["raw_se"] = _clean_zero(self.raw_se)
        return d


def aggregate_mixed_arm_records(
    arm: str,
    records: Mapping[str, Any],
    *,
    require_complete_quads: bool = True,
) -> ArmQuadSummary:
    """Validate MixedGameRecord arrays and aggregate strictly by underlying quad ID."""
    if arm not in ARM_K_B:
        raise ValueError(f"Unknown arm={arm!r}; expected one of {ARM_ORDER}")
    k_b = ARM_K_B[arm]
    k_a = 3 - k_b

    quad = np.asarray(records["quad"], dtype=np.int32).reshape(-1)
    seat_o = np.asarray(records["seat_o"], dtype=np.int64).reshape(-1)
    seat_policy = np.asarray(records["seat_policy"], dtype=np.uint8)
    rank4 = np.asarray(records["rank4"], dtype=np.int64)
    score4 = np.asarray(records["score4"], dtype=np.int64)

    n = int(quad.shape[0])
    if n == 0:
        raise ValueError(f"Arm {arm}: empty MixedGameRecord buffer (0 games)")
    if seat_o.shape != (n,):
        raise ValueError(f"Arm {arm}: seat_o shape {seat_o.shape} != ({n},)")
    if seat_policy.shape != (n, 4):
        raise ValueError(f"Arm {arm}: seat_policy shape {seat_policy.shape} != ({n}, 4)")
    if rank4.shape != (n, 4):
        raise ValueError(f"Arm {arm}: rank4 shape {rank4.shape} != ({n}, 4)")
    if score4.shape != (n, 4):
        raise ValueError(f"Arm {arm}: score4 shape {score4.shape} != ({n}, 4)")
    if np.any(quad < 0):
        raise ValueError(f"Arm {arm}: negative quad ID found")
    if np.any((seat_o < 0) | (seat_o >= 4)):
        raise ValueError(f"Arm {arm}: seat_o out of [0, 3]")
    if np.any((rank4 < 0) | (rank4 >= 4)):
        raise ValueError(f"Arm {arm}: rank4 entry out of [0, 3]")

    sorted_ranks = np.sort(rank4, axis=1)
    expected_perm = np.array([0, 1, 2, 3], dtype=np.int64)
    if not np.all(sorted_ranks == expected_perm):
        raise ValueError(f"Arm {arm}: rank4 row is not a permutation of {{0, 1, 2, 3}}")

    row_idx = np.arange(n, dtype=np.int64)
    if not np.all(seat_policy[row_idx, seat_o] == 0):
        raise ValueError(f"Arm {arm}: seat_policy[i, seat_o[i]] != 0 (opponent O)")
    if np.any(seat_policy > 2):
        raise ValueError(f"Arm {arm}: seat_policy contains value outside {{0, 1, 2}}")
    n_o_per_game = np.sum(seat_policy == 0, axis=1)
    n_a_per_game = np.sum(seat_policy == 1, axis=1)
    n_b_per_game = np.sum(seat_policy == 2, axis=1)
    if not (
        np.all(n_o_per_game == 1) and np.all(n_a_per_game == k_a) and np.all(n_b_per_game == k_b)
    ):
        raise ValueError(
            f"Arm {arm}: expected (O, A, B) seat counts (1, {k_a}, {k_b}) on every game"
        )

    u4 = U_PL120[rank4]
    u_o = u4[row_idx, seat_o]
    sum_other = np.sum(u4, axis=1) - u_o
    zero_sum_err = np.abs(u_o + sum_other)
    max_zs_err = float(np.max(zero_sum_err))
    if max_zs_err >= 1.0e-12:
        raise ValueError(
            f"Arm {arm}: zero-sum violation max |u_O + sum_other| = {max_zs_err:.3e} >= 1e-12"
        )
    f_game = -u_o
    score_o_game = score4[row_idx, seat_o].astype(np.float64)
    rank_o_game = rank4[row_idx, seat_o]

    if k_a > 0:
        u_a_game = np.sum(np.where(seat_policy == 1, u4, 0.0), axis=1) / float(k_a)
    else:
        u_a_game = np.full((n,), np.nan, dtype=np.float64)

    if k_b > 0:
        u_b_game = np.sum(np.where(seat_policy == 2, u4, 0.0), axis=1) / float(k_b)
    else:
        u_b_game = np.full((n,), np.nan, dtype=np.float64)

    if k_b in (1, 2):
        g_game = u_b_game - u_a_game
        comb_err = float(np.max(np.abs(float(k_b) * u_b_game + float(k_a) * u_a_game - f_game)))
        if comb_err >= 1.0e-12:
            raise ValueError(
                f"Arm {arm}: identity k*u_B + (3-k)*u_A == -u_O violated ({comb_err:.3e})"
            )
    else:
        g_game = np.full((n,), np.nan, dtype=np.float64)

    quad_buckets: dict[int, list[int]] = {}
    per_game_u4: dict[tuple[int, int], np.ndarray] = {}
    per_game_policy: dict[tuple[int, int], np.ndarray] = {}
    for i in range(n):
        qi = int(quad[i])
        si = int(seat_o[i])
        key = (qi, si)
        if key in per_game_u4:
            raise ValueError(f"Arm {arm}: duplicate game record for (quad={qi}, seat_o={si})")
        per_game_u4[key] = u4[i].copy()
        per_game_policy[key] = seat_policy[i].copy()
        quad_buckets.setdefault(qi, []).append(i)

    sorted_qids = sorted(quad_buckets)
    complete_qids: list[int] = []
    for qi in sorted_qids:
        idxs = quad_buckets[qi]
        seats_seen = {int(seat_o[i]) for i in idxs}
        if len(idxs) != 4 or seats_seen != {0, 1, 2, 3}:
            if require_complete_quads:
                raise ValueError(
                    f"Arm {arm}: incomplete quad={qi} with {len(idxs)} games and seats={sorted(seats_seen)}"
                )
            continue
        complete_qids.append(qi)

    if not complete_qids:
        raise ValueError(f"Arm {arm}: no complete 4-rotation quads found")

    nq = len(complete_qids)
    quad_ids_arr = np.array(complete_qids, dtype=np.int32)
    quad_F = np.empty((nq,), dtype=np.float64)
    quad_u_o = np.empty((nq,), dtype=np.float64)
    quad_u_a = np.full((nq,), np.nan, dtype=np.float64)
    quad_u_b = np.full((nq,), np.nan, dtype=np.float64)
    quad_G = np.full((nq,), np.nan, dtype=np.float64)
    quad_score_o = np.empty((nq,), dtype=np.float64)
    quad_rank_o = np.zeros((nq, 4), dtype=np.float64)

    for pos, qi in enumerate(complete_qids):
        idxs = quad_buckets[qi]
        quad_F[pos] = float(np.mean(f_game[idxs]))
        quad_u_o[pos] = float(np.mean(u_o[idxs]))
        quad_score_o[pos] = float(np.mean(score_o_game[idxs]))
        for i in idxs:
            quad_rank_o[pos, int(rank_o_game[i])] += 0.25
        if k_a > 0:
            quad_u_a[pos] = float(np.mean(u_a_game[idxs]))
        if k_b > 0:
            quad_u_b[pos] = float(np.mean(u_b_game[idxs]))
        if k_b in (1, 2):
            quad_G[pos] = float(np.mean(g_game[idxs]))

    quad_pat_idx = (quad_ids_arr % 3).astype(np.int32)
    pat_counts = (
        int(np.sum(quad_pat_idx == 0)),
        int(np.sum(quad_pat_idx == 1)),
        int(np.sum(quad_pat_idx == 2)),
    )

    by_rel_pattern: dict[str, dict[str, Any]] = {}
    for pat_i in range(3):
        mask_p = quad_pat_idx == pat_i
        n_p = int(np.sum(mask_p))
        entry: dict[str, Any] = {
            "rel_pattern": list(ARM_REL_PATTERNS[arm][pat_i]),
            "n_quads": n_p,
        }
        if n_p > 0:
            entry["F"] = summarize_quad_series(quad_F[mask_p])
            if k_b in (1, 2):
                entry["G"] = summarize_quad_series(quad_G[mask_p])
        by_rel_pattern[f"pat{pat_i}"] = entry

    return ArmQuadSummary(
        arm=arm,
        k_b=k_b,
        n_games=nq * 4,
        n_quads=nq,
        quad_ids=quad_ids_arr,
        quad_F=quad_F,
        quad_u_a=quad_u_a,
        quad_u_b=quad_u_b,
        quad_G=quad_G,
        quad_u_o=quad_u_o,
        quad_score_o=quad_score_o,
        quad_rank_o=quad_rank_o,
        quad_pat_idx=quad_pat_idx,
        pat_counts=pat_counts,
        per_game_u4=per_game_u4,
        per_game_policy=per_game_policy,
        F_stat=summarize_quad_series(quad_F),
        G_stat=summarize_quad_series(quad_G) if k_b in (1, 2) else None,
        u_a_stat=summarize_quad_series(quad_u_a) if k_a > 0 else None,
        u_b_stat=summarize_quad_series(quad_u_b) if k_b > 0 else None,
        by_rel_pattern=by_rel_pattern,
        max_zero_sum_err=max_zs_err,
    )


def _endpoint_contrast_on_quads(
    mixed_arm: ArmQuadSummary,
    endpoint_arm: ArmQuadSummary,
    matched_qids: Sequence[int],
) -> np.ndarray:
    """Evaluate mixed_arm's exact (B-vs-A) selected-seat contrast on homogeneous endpoint_arm."""
    out = np.empty((len(matched_qids),), dtype=np.float64)
    for pos, qi in enumerate(matched_qids):
        vals = np.empty((4,), dtype=np.float64)
        for s in range(4):
            pol = mixed_arm.per_game_policy[(qi, s)]
            u4_ep = endpoint_arm.per_game_u4[(qi, s)]
            u_b_ep = float(np.mean(u4_ep[pol == 2]))
            u_a_ep = float(np.mean(u4_ep[pol == 1]))
            vals[s] = u_b_ep - u_a_ep
        out[pos] = float(np.mean(vals))
    return out


def compute_endpoint_seat_contrast_cv(
    mixed_arm: ArmQuadSummary,
    *,
    f0_arm: ArmQuadSummary | None,
    f3_arm: ArmQuadSummary | None,
    matched_qids: Sequence[int] | None = None,
    k_folds: int = 8,
) -> dict[str, Any] | None:
    """Report #6.1 §6.2 zero-expectation seat-contrast control variate on F0 / F3 endpoints.

    Computes both:
      - `unit`: literal §6.2 subtraction of the matched selected-seat contrast on homogeneous
        endpoints (mean of F0 and F3 contrasts when both exist).
      - `oof`: K-fold cross-fitted zero-intercept ridge/OLS control variate on [C_F0, C_F3],
        preserving exact zero bias while preventing variance inflation if correlation < 0.5.
    """
    if mixed_arm.k_b not in (1, 2):
        return None
    if f0_arm is None and f3_arm is None:
        return None

    q_set = {int(q) for q in mixed_arm.quad_ids}
    if f0_arm is not None:
        q_set &= {int(q) for q in f0_arm.quad_ids}
    if f3_arm is not None:
        q_set &= {int(q) for q in f3_arm.quad_ids}
    if matched_qids is not None:
        q_list = [int(q) for q in matched_qids if int(q) in q_set]
    else:
        q_list = sorted(q_set)
    nq = len(q_list)
    if nq == 0:
        return None

    mix_pos = {int(q): idx for idx, q in enumerate(mixed_arm.quad_ids)}
    g_raw = np.array([mixed_arm.quad_G[mix_pos[q]] for q in q_list], dtype=np.float64)

    cols: list[np.ndarray] = []
    col_names: list[str] = []
    c_f0: np.ndarray | None = None
    c_f3: np.ndarray | None = None
    if f0_arm is not None:
        c_f0 = _endpoint_contrast_on_quads(mixed_arm, f0_arm, q_list)
        cols.append(c_f0)
        col_names.append("C_F0")
    if f3_arm is not None:
        c_f3 = _endpoint_contrast_on_quads(mixed_arm, f3_arm, q_list)
        cols.append(c_f3)
        col_names.append("C_F3")

    if c_f0 is not None and c_f3 is not None:
        c_unit = 0.5 * (c_f0 + c_f3)
    elif c_f0 is not None:
        c_unit = c_f0
    else:
        assert c_f3 is not None
        c_unit = c_f3
    g_unit = g_raw - c_unit

    x_mat = np.stack(cols, axis=1)
    d_cols = int(x_mat.shape[1])
    g_oof = g_raw.copy()
    betas: list[np.ndarray] = []
    eff_folds = min(int(k_folds), nq)
    if eff_folds >= 2 and nq >= 4:
        fold_edges = np.linspace(0, nq, eff_folds + 1, dtype=np.int64)
        for fi in range(eff_folds):
            lo = int(fold_edges[fi])
            hi = int(fold_edges[fi + 1])
            if hi <= lo:
                continue
            val_mask = np.zeros((nq,), dtype=bool)
            val_mask[lo:hi] = True
            tr_mask = ~val_mask
            x_tr = x_mat[tr_mask]
            y_tr = g_raw[tr_mask]
            gram = x_tr.T @ x_tr
            tr_scale = float(np.trace(gram)) / float(max(1, d_cols))
            ridge = max(1.0e-9, 1.0e-6 * tr_scale)
            rhs = x_tr.T @ y_tr
            beta_f = np.linalg.solve(gram + ridge * np.eye(d_cols, dtype=np.float64), rhs)
            betas.append(beta_f)
            g_oof[val_mask] = g_raw[val_mask] - (x_mat[val_mask] @ beta_f)

    def _vr_ratio(raw_v: np.ndarray, adj_v: np.ndarray) -> float:
        if raw_v.size < 2:
            return 1.0
        v_raw = float(np.var(raw_v, ddof=1))
        v_adj = float(np.var(adj_v, ddof=1))
        if v_raw <= 1.0e-18 or v_adj <= 1.0e-18:
            return 1.0
        return float(v_raw / v_adj)

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        if a.size < 2:
            return 0.0
        sa = float(np.std(a, ddof=1))
        sb = float(np.std(b, ddof=1))
        if sa <= 1.0e-15 or sb <= 1.0e-15:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    beta_mean = (
        [float(x) for x in np.mean(np.stack(betas, axis=0), axis=0)] if betas else [0.0] * d_cols
    )
    res: dict[str, Any] = {
        "n_quads": nq,
        "features": col_names,
        "raw": summarize_quad_series(g_raw),
        "unit": summarize_quad_series(g_unit),
        "oof": summarize_quad_series(g_oof),
        "vr_factor_unit": _clean_zero(_vr_ratio(g_raw, g_unit)),
        "vr_factor_oof": _clean_zero(_vr_ratio(g_raw, g_oof)),
        "beta_oof_mean": beta_mean,
        "corr_F0": _clean_zero(_safe_corr(g_raw, c_f0)) if c_f0 is not None else None,
        "corr_F3": _clean_zero(_safe_corr(g_raw, c_f3)) if c_f3 is not None else None,
        "c_F0_mean": _clean_zero(float(np.mean(c_f0))) if c_f0 is not None else None,
        "c_F3_mean": _clean_zero(float(np.mean(c_f3))) if c_f3 is not None else None,
        "_quad_ids": np.array(q_list, dtype=np.int32),
        "_quad_g_unit": g_unit,
        "_quad_g_oof": g_oof,
    }
    return res


def _extract_single_endpoint(arm: str, data: Mapping[str, Any], source: str) -> EndpointSpec:
    """Parse one endpoint (F0 or F3) from either a mixed-diag JSON or canonical eval_ext JSON."""
    if "arms" in data and isinstance(data["arms"], Mapping) and arm in data["arms"]:
        sub = data["arms"][arm]
        if isinstance(sub, Mapping):
            return _extract_single_endpoint(arm, sub, f"{source}#arms.{arm}")

    if "F" in data and isinstance(data["F"], Mapping) and "mean" in data["F"]:
        f_blk = data["F"]
        qids_raw = data.get("quad_ids")
        qf_raw = data.get("quad_F")
        qids = (
            np.asarray(qids_raw, dtype=np.int32)
            if isinstance(qids_raw, list) and qids_raw
            else None
        )
        qf = np.asarray(qf_raw, dtype=np.float64) if isinstance(qf_raw, list) and qf_raw else None
        if qids is not None and qf is not None and qids.shape != qf.shape:
            raise ValueError(f"{source}: quad_ids length != quad_F length for {arm}")
        return EndpointSpec(
            arm=arm,
            mean=float(f_blk["mean"]),
            se=float(f_blk.get("se", 0.0)),
            n_quads=int(f_blk.get("n_quads", data.get("n_quads", 0))),
            source=source,
            quad_ids=qids,
            quad_F=qf,
        )

    if "F_mean" in data:
        qids_raw = data.get("quad_ids")
        qf_raw = data.get("quad_F")
        qids = (
            np.asarray(qids_raw, dtype=np.int32)
            if isinstance(qids_raw, list) and qids_raw
            else None
        )
        qf = np.asarray(qf_raw, dtype=np.float64) if isinstance(qf_raw, list) and qf_raw else None
        return EndpointSpec(
            arm=arm,
            mean=float(data["F_mean"]),
            se=float(data.get("F_se", 0.0)),
            n_quads=int(data.get("n_quads", 0)),
            source=source,
            quad_ids=qids,
            quad_F=qf,
        )

    dir3 = data.get("dir_3v1_opp")
    if isinstance(dir3, Mapping) and int(dir3.get("games", 0)) > 0:
        # In eval_ext_tpu / CUDA eval-v72 JSON, dir_3v1_opp reports Opponent O's payoff U_O / 120.
        # Combined 3-seat Hydra payoff is F = -E[U_O] = -120 * dir_3v1_opp.arena_pl_raw.
        f_mean = -120.0 * float(dir3["arena_pl_raw"])
        f_se = 120.0 * float(dir3["arena_pl_raw_se"])
        raw_mean = -120.0 * float(dir3["raw_arena_pl_raw"]) if "raw_arena_pl_raw" in dir3 else None
        raw_se = (
            120.0 * float(dir3["raw_arena_pl_raw_se"]) if "raw_arena_pl_raw_se" in dir3 else None
        )
        return EndpointSpec(
            arm=arm,
            mean=f_mean,
            se=f_se,
            n_quads=int(dir3.get("quads", int(dir3["games"]) // 4)),
            source=f"{source}#dir_3v1_opp",
            raw_mean=raw_mean,
            raw_se=raw_se,
        )

    raise ValueError(
        f"Could not extract {arm} endpoint from {source}: expected 'dir_3v1_opp' (with games > 0), "
        f"'arms.{arm}', 'F.mean', or 'F_mean'"
    )


def load_endpoints_from_json(spec: str) -> dict[str, EndpointSpec]:
    """Load F0 and F3 endpoints from --f0-f3-from-json ('f0.json,f3.json' or one combined JSON)."""
    parts = [tok.strip() for tok in str(spec).split(",") if tok.strip()]
    if not parts:
        return {}
    if len(parts) == 1:
        p = Path(parts[0])
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, Mapping):
            raise ValueError(f"{p}: JSON root must be an object")
        out: dict[str, EndpointSpec] = {}
        if "arms" in data and isinstance(data["arms"], Mapping):
            for arm in ("F0", "F3"):
                if arm in data["arms"]:
                    out[arm] = _extract_single_endpoint(arm, data, str(p))
        else:
            for arm in ("F0", "F3"):
                if arm in data and isinstance(data[arm], Mapping):
                    out[arm] = _extract_single_endpoint(arm, data[arm], f"{p}#{arm}")
        if "F0" not in out or "F3" not in out:
            raise ValueError(
                f"{p}: single --f0-f3-from-json file must contain both F0 and F3 "
                "(pass 'f0.json,f3.json' for two separate eval_ext JSONs)"
            )
        return out
    if len(parts) == 2:
        p0, p3 = Path(parts[0]), Path(parts[1])
        with p0.open("r", encoding="utf-8") as fh0:
            d0 = json.load(fh0)
        with p3.open("r", encoding="utf-8") as fh3:
            d3 = json.load(fh3)
        if not isinstance(d0, Mapping) or not isinstance(d3, Mapping):
            raise ValueError("--f0-f3-from-json files must contain JSON objects")
        return {
            "F0": _extract_single_endpoint("F0", d0, str(p0)),
            "F3": _extract_single_endpoint("F3", d3, str(p3)),
        }
    raise ValueError(
        f"--f0-f3-from-json expects 1 combined path or 2 comma-separated paths, got {len(parts)}"
    )


def _strip_private_keys(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def compute_f1f2_decomposition(
    arm_summaries: Mapping[str, ArmQuadSummary],
    external_endpoints: Mapping[str, EndpointSpec] | None = None,
    *,
    k_folds_cv: int = 8,
) -> dict[str, Any]:
    """Compute exact Report #6.1 §6.1-§6.3 decomposition, finite diffs, SEs, and CV checks."""
    ext = dict(external_endpoints or {})
    f0_live = arm_summaries.get("F0")
    f1_live = arm_summaries.get("F1")
    f2_live = arm_summaries.get("F2")
    f3_live = arm_summaries.get("F3")

    def _endpoint_from_live(live: ArmQuadSummary) -> EndpointSpec:
        return EndpointSpec(
            arm=live.arm,
            mean=float(live.F_stat["mean"]),
            se=float(live.F_stat["se"]),
            n_quads=int(live.n_quads),
            source="live",
            quad_ids=live.quad_ids,
            quad_F=live.quad_F,
        )

    ep0: EndpointSpec | None = (
        _endpoint_from_live(f0_live) if f0_live is not None else ext.get("F0")
    )
    ep3: EndpointSpec | None = (
        _endpoint_from_live(f3_live) if f3_live is not None else ext.get("F3")
    )

    if f1_live is None or f2_live is None:
        return {
            "complete": False,
            "missing_arms": [a for a in ("F1", "F2") if a not in arm_summaries],
            "F_0": ep0.to_json_dict() if ep0 is not None else None,
            "F_1": dict(f1_live.F_stat) if f1_live is not None else None,
            "F_2": dict(f2_live.F_stat) if f2_live is not None else None,
            "F_3": ep3.to_json_dict() if ep3 is not None else None,
            "G_1": dict(f1_live.G_stat) if (f1_live is not None and f1_live.G_stat) else None,
            "G_2": dict(f2_live.G_stat) if (f2_live is not None and f2_live.G_stat) else None,
        }

    p1 = {int(q): idx for idx, q in enumerate(f1_live.quad_ids)}
    p2 = {int(q): idx for idx, q in enumerate(f2_live.quad_ids)}
    q12 = sorted(set(p1) & set(p2))
    if not q12:
        raise ValueError("Arms F1 and F2 share 0 matched quad IDs; cannot compute paired G1 + G2")

    f1_q12 = np.array([f1_live.quad_F[p1[q]] for q in q12], dtype=np.float64)
    f2_q12 = np.array([f2_live.quad_F[p2[q]] for q in q12], dtype=np.float64)
    g1_q12 = np.array([f1_live.quad_G[p1[q]] for q in q12], dtype=np.float64)
    g2_q12 = np.array([f2_live.quad_G[p2[q]] for q in q12], dtype=np.float64)
    g_sum_q12 = g1_q12 + g2_q12

    if ep0 is None or ep3 is None:
        return {
            "complete": False,
            "endpoints_missing": True,
            "missing_arms": [a for a, ep in (("F0", ep0), ("F3", ep3)) if ep is None],
            "n_matched_f1f2_quads": len(q12),
            "F_0": ep0.to_json_dict() if ep0 is not None else None,
            "F_1": summarize_quad_series(f1_q12),
            "F_2": summarize_quad_series(f2_q12),
            "F_3": ep3.to_json_dict() if ep3 is not None else None,
            "G_1": summarize_quad_series(g1_q12),
            "G_2": summarize_quad_series(g2_q12),
            "G_sum": summarize_quad_series(g_sum_q12),
            "G_avg": summarize_quad_series(0.5 * g_sum_q12),
        }

    can_pair_all = (
        ep0.quad_ids is not None
        and ep0.quad_F is not None
        and ep3.quad_ids is not None
        and ep3.quad_F is not None
    )
    q_all: list[int] = []
    if can_pair_all:
        assert ep0.quad_ids is not None and ep3.quad_ids is not None
        p0 = {int(q): idx for idx, q in enumerate(ep0.quad_ids)}
        p3 = {int(q): idx for idx, q in enumerate(ep3.quad_ids)}
        q_all = sorted(set(p0) & set(p1) & set(p2) & set(p3))
        can_pair_all = bool(q_all)

    if can_pair_all:
        assert ep0.quad_ids is not None and ep0.quad_F is not None
        assert ep3.quad_ids is not None and ep3.quad_F is not None
        p0 = {int(q): idx for idx, q in enumerate(ep0.quad_ids)}
        p3 = {int(q): idx for idx, q in enumerate(ep3.quad_ids)}
        f0_v = np.array([ep0.quad_F[p0[q]] for q in q_all], dtype=np.float64)
        f1_v = np.array([f1_live.quad_F[p1[q]] for q in q_all], dtype=np.float64)
        f2_v = np.array([f2_live.quad_F[p2[q]] for q in q_all], dtype=np.float64)
        f3_v = np.array([ep3.quad_F[p3[q]] for q in q_all], dtype=np.float64)
        g1_v = np.array([f1_live.quad_G[p1[q]] for q in q_all], dtype=np.float64)
        g2_v = np.array([f2_live.quad_G[p2[q]] for q in q_all], dtype=np.float64)
        ua1_v = np.array([f1_live.quad_u_a[p1[q]] for q in q_all], dtype=np.float64)
        ub1_v = np.array([f1_live.quad_u_b[p1[q]] for q in q_all], dtype=np.float64)
        ua2_v = np.array([f2_live.quad_u_a[p2[q]] for q in q_all], dtype=np.float64)
        ub2_v = np.array([f2_live.quad_u_b[p2[q]] for q in q_all], dtype=np.float64)

        delta_v = f3_v - f0_v
        g_sum_v = g1_v + g2_v
        d_v = delta_v / 3.0 + g_sum_v
        s_v = 2.0 * delta_v / 3.0 - g_sum_v
        single_v = 3.0 * (f1_v - f0_v)
        pair_v = 3.0 * (f2_v - 2.0 * f1_v + f0_v)
        triple_v = f3_v - 3.0 * f2_v + 3.0 * f1_v - f0_v

        if float(np.max(np.abs((d_v + s_v) - delta_v))) >= 1.0e-11:
            raise AssertionError("Per-quad identity (D + S) == (F3 - F0) failed")
        if float(np.max(np.abs((single_v + pair_v + triple_v) - delta_v))) >= 1.0e-11:
            raise AssertionError("Per-quad finite-difference identity failed")

        f0_stat = summarize_quad_series(f0_v)
        f1_stat = summarize_quad_series(f1_v)
        f2_stat = summarize_quad_series(f2_v)
        f3_stat = summarize_quad_series(f3_v)
        delta_stat = summarize_quad_series(delta_v)
        g1_stat = summarize_quad_series(g1_v)
        g2_stat = summarize_quad_series(g2_v)
        g_sum_stat = summarize_quad_series(g_sum_v)
        g_avg_stat = summarize_quad_series(0.5 * g_sum_v)
        d_stat = summarize_quad_series(d_v)
        s_stat = summarize_quad_series(s_v)
        single_stat = summarize_quad_series(single_v)
        pair_stat = summarize_quad_series(pair_v)
        triple_stat = summarize_quad_series(triple_v)

        ua0_m = float(np.mean(f0_v)) / 3.0
        ub3_m = float(np.mean(f3_v)) / 3.0
        ua1_m = float(np.mean(ua1_v))
        ub1_m = float(np.mean(ub1_v))
        ua2_m = float(np.mean(ua2_v))
        ub2_m = float(np.mean(ub2_v))
        n_matched_out = len(q_all)
        endpoints_paired = True
    else:
        f0_stat = _stat_from_mean_se(ep0.mean, ep0.se, ep0.n_quads)
        f3_stat = _stat_from_mean_se(ep3.mean, ep3.se, ep3.n_quads)
        f1_stat = summarize_quad_series(f1_q12)
        f2_stat = summarize_quad_series(f2_q12)
        g1_stat = summarize_quad_series(g1_q12)
        g2_stat = summarize_quad_series(g2_q12)
        g_sum_stat = summarize_quad_series(g_sum_q12)
        g_avg_stat = summarize_quad_series(0.5 * g_sum_q12)

        df_ep = max(1, min(ep0.n_quads or len(q12), ep3.n_quads or len(q12)))
        df_comb = max(1, min(df_ep, len(q12)))
        delta_m = float(ep3.mean - ep0.mean)
        delta_se = math.hypot(float(ep3.se), float(ep0.se))
        delta_stat = _stat_from_mean_se(delta_m, delta_se, df_ep)

        d_m = delta_m / 3.0 + float(g_sum_stat["mean"])
        d_se = math.hypot(delta_se / 3.0, float(g_sum_stat["se"]))
        s_m = 2.0 * delta_m / 3.0 - float(g_sum_stat["mean"])
        s_se = math.hypot(2.0 * delta_se / 3.0, float(g_sum_stat["se"]))
        d_stat = _stat_from_mean_se(d_m, d_se, df_comb)
        s_stat = _stat_from_mean_se(s_m, s_se, df_comb)

        single_m = 3.0 * (float(f1_stat["mean"]) - float(ep0.mean))
        single_se = 3.0 * math.hypot(float(f1_stat["se"]), float(ep0.se))
        single_stat = _stat_from_mean_se(single_m, single_se, df_comb)

        f2_m_2f1 = summarize_quad_series(f2_q12 - 2.0 * f1_q12)
        pair_m = 3.0 * (float(f2_m_2f1["mean"]) + float(ep0.mean))
        pair_se = 3.0 * math.hypot(float(f2_m_2f1["se"]), float(ep0.se))
        pair_stat = _stat_from_mean_se(pair_m, pair_se, df_comb)

        f1_m_f2 = summarize_quad_series(3.0 * (f1_q12 - f2_q12))
        triple_m = delta_m + float(f1_m_f2["mean"])
        triple_se = math.hypot(delta_se, float(f1_m_f2["se"]))
        triple_stat = _stat_from_mean_se(triple_m, triple_se, df_comb)

        ua0_m = float(ep0.mean) / 3.0
        ub3_m = float(ep3.mean) / 3.0
        ua1_m = float(np.mean([f1_live.quad_u_a[p1[q]] for q in q12]))
        ub1_m = float(np.mean([f1_live.quad_u_b[p1[q]] for q in q12]))
        ua2_m = float(np.mean([f2_live.quad_u_a[p2[q]] for q in q12]))
        ub2_m = float(np.mean([f2_live.quad_u_b[p2[q]] for q in q12]))
        n_matched_out = len(q12)
        endpoints_paired = False

    id_ds_err = abs((float(d_stat["mean"]) + float(s_stat["mean"])) - float(delta_stat["mean"]))
    if id_ds_err >= 1.0e-12:
        raise AssertionError(f"Exact identity |(D + S) - (F3 - F0)| = {id_ds_err:.3e} >= 1e-12")

    fd_sum = float(single_stat["mean"]) + float(pair_stat["mean"]) + float(triple_stat["mean"])
    id_fd_err = abs(fd_sum - float(delta_stat["mean"]))
    if id_fd_err >= 1.0e-12:
        raise AssertionError(f"Exact finite-difference identity error = {id_fd_err:.3e} >= 1e-12")

    step1_own = ub1_m - ua0_m
    step2_own = ub2_m - ua1_m
    step3_own = ub3_m - ua2_m
    step1_spill = 2.0 * (ua1_m - ua0_m)
    step2_spill = (ub2_m - ub1_m) + (ua2_m - ua1_m)
    step3_spill = 2.0 * (ub3_m - ub2_m)
    own_seq_err = abs((step1_own + step2_own + step3_own) - float(d_stat["mean"]))
    spill_seq_err = abs((step1_spill + step2_spill + step3_spill) - float(s_stat["mean"]))
    if own_seq_err >= 1.0e-12 or spill_seq_err >= 1.0e-12:
        raise AssertionError(
            f"Theorem #133 sequential identity error own={own_seq_err:.3e}, spill={spill_seq_err:.3e}"
        )

    verdict = classify_diagnostic_verdict(float(d_stat["mean"]), float(s_stat["mean"]))
    g_sum_thr = -float(delta_stat["mean"]) / 3.0
    g_avg_thr = -float(delta_stat["mean"]) / 6.0

    cv_block: dict[str, Any] | None = None
    if f0_live is not None or f3_live is not None:
        q_cv_base = q_all if can_pair_all else q12
        cv1 = compute_endpoint_seat_contrast_cv(
            f1_live, f0_arm=f0_live, f3_arm=f3_live, matched_qids=q_cv_base, k_folds=k_folds_cv
        )
        cv2 = compute_endpoint_seat_contrast_cv(
            f2_live, f0_arm=f0_live, f3_arm=f3_live, matched_qids=q_cv_base, k_folds=k_folds_cv
        )
        if cv1 is not None and cv2 is not None:
            cv_block = {
                "G_1_cv": _strip_private_keys(cv1),
                "G_2_cv": _strip_private_keys(cv2),
            }
            for mode in ("oof", "unit"):
                g1_c = np.asarray(cv1[f"_quad_g_{mode}"], dtype=np.float64)
                g2_c = np.asarray(cv2[f"_quad_g_{mode}"], dtype=np.float64)
                g_sum_c = g1_c + g2_c
                g_sum_c_stat = summarize_quad_series(g_sum_c)
                if can_pair_all and int(g1_c.size) == len(q_all):
                    assert ep0.quad_ids is not None and ep0.quad_F is not None
                    assert ep3.quad_ids is not None and ep3.quad_F is not None
                    p0_m = {int(q): idx for idx, q in enumerate(ep0.quad_ids)}
                    p3_m = {int(q): idx for idx, q in enumerate(ep3.quad_ids)}
                    delta_c = np.array(
                        [ep3.quad_F[p3_m[q]] - ep0.quad_F[p0_m[q]] for q in q_all],
                        dtype=np.float64,
                    )
                    d_c_stat = summarize_quad_series(delta_c / 3.0 + g_sum_c)
                    s_c_stat = summarize_quad_series(2.0 * delta_c / 3.0 - g_sum_c)
                else:
                    d_cm = float(delta_stat["mean"]) / 3.0 + float(g_sum_c_stat["mean"])
                    d_cse = math.hypot(float(delta_stat["se"]) / 3.0, float(g_sum_c_stat["se"]))
                    s_cm = 2.0 * float(delta_stat["mean"]) / 3.0 - float(g_sum_c_stat["mean"])
                    s_cse = math.hypot(
                        2.0 * float(delta_stat["se"]) / 3.0, float(g_sum_c_stat["se"])
                    )
                    d_c_stat = _stat_from_mean_se(d_cm, d_cse, int(g_sum_c.size))
                    s_c_stat = _stat_from_mean_se(s_cm, s_cse, int(g_sum_c.size))
                id_c_err = abs(
                    (float(d_c_stat["mean"]) + float(s_c_stat["mean"])) - float(delta_stat["mean"])
                )
                if id_c_err >= 1.0e-12:
                    raise AssertionError(
                        f"CV ({mode}) identity |(D + S) - (F3 - F0)| = {id_c_err:.3e} >= 1e-12"
                    )
                cv_block[mode] = {
                    "G_1": dict(cv1[mode]),
                    "G_2": dict(cv2[mode]),
                    "G_sum": g_sum_c_stat,
                    "G_avg": summarize_quad_series(0.5 * g_sum_c),
                    "D": d_c_stat,
                    "S": s_c_stat,
                    "identity_DS_abs_err": _clean_zero(id_c_err),
                    "verdict": classify_diagnostic_verdict(
                        float(d_c_stat["mean"]), float(s_c_stat["mean"])
                    ),
                }

    return {
        "complete": True,
        "endpoints_paired": endpoints_paired,
        "endpoints_sources": {"F0": ep0.source, "F3": ep3.source},
        "n_matched_quads": int(n_matched_out),
        "F_0": f0_stat,
        "F_1": f1_stat,
        "F_2": f2_stat,
        "F_3": f3_stat,
        "delta_F3_F0": delta_stat,
        "G_1": g1_stat,
        "G_2": g2_stat,
        "G_sum": g_sum_stat,
        "G_avg": g_avg_stat,
        "D": d_stat,
        "S": s_stat,
        "finite_differences": {
            "single": single_stat,
            "pair": pair_stat,
            "triple": triple_stat,
            "identity_abs_err": _clean_zero(id_fd_err),
        },
        "sequential_steps": {
            "u_A_0": _clean_zero(ua0_m),
            "u_A_1": _clean_zero(ua1_m),
            "u_B_1": _clean_zero(ub1_m),
            "u_A_2": _clean_zero(ua2_m),
            "u_B_2": _clean_zero(ub2_m),
            "u_B_3": _clean_zero(ub3_m),
            "step1_own": _clean_zero(step1_own),
            "step2_own": _clean_zero(step2_own),
            "step3_own": _clean_zero(step3_own),
            "step1_spill": _clean_zero(step1_spill),
            "step2_spill": _clean_zero(step2_spill),
            "step3_spill": _clean_zero(step3_spill),
            "own_identity_abs_err": _clean_zero(own_seq_err),
            "spill_identity_abs_err": _clean_zero(spill_seq_err),
        },
        "identity_DS_abs_err": _clean_zero(id_ds_err),
        "thresholds": {
            "g_sum_for_positive_D": _clean_zero(g_sum_thr),
            "g_avg_for_positive_D": _clean_zero(g_avg_thr),
        },
        "verdict": verdict,
        "verdict_detail": VERDICT_DESCRIPTIONS[verdict],
        "significant_D_95": bool(abs(float(d_stat["z"])) >= K_Z95),
        "significant_S_95": bool(abs(float(s_stat["z"])) >= K_Z95),
        "significant_G_sum_95": bool(abs(float(g_sum_stat["z"])) >= K_Z95),
        "cv_adjusted": cv_block,
    }


def _make_synthetic_records(
    arm: str,
    n_quads: int,
    *,
    rank4_fn: Callable[[int, int, np.ndarray], Sequence[int]],
) -> dict[str, np.ndarray]:
    """Build exact MixedGameRecord numpy dict matching ExtEvalPool::get_mixed_game_records."""
    n_games = n_quads * 4
    quad = np.empty((n_games,), dtype=np.int32)
    seat_o = np.empty((n_games,), dtype=np.uint8)
    seat_policy = np.empty((n_games, 4), dtype=np.uint8)
    rank4 = np.empty((n_games, 4), dtype=np.uint8)
    score4 = np.empty((n_games, 4), dtype=np.int32)
    cv_o = np.zeros((n_games, 20), dtype=np.float32)

    pats = ARM_REL_PATTERNS[arm]
    idx = 0
    for q in range(n_quads):
        rel_pat = pats[q % 3]
        for s_o in range(4):
            pol = np.empty((4,), dtype=np.uint8)
            for rel in range(4):
                pol[(s_o + rel) & 3] = rel_pat[rel]
            rk = np.asarray(rank4_fn(q, s_o, pol), dtype=np.uint8)
            quad[idx] = q
            seat_o[idx] = s_o
            seat_policy[idx] = pol
            rank4[idx] = rk
            score4[idx] = 25000 + (U_PL120[rk] * 100.0).astype(np.int32)
            idx += 1

    return {
        "quad": quad,
        "seat_o": seat_o,
        "seat_policy": seat_policy,
        "rank4": rank4,
        "score4": score4,
        "cv_o": cv_o,
    }


def _ranks_from_scores(scores: np.ndarray) -> np.ndarray:
    """Return strict permutation rank4 in {0, 1, 2, 3} with rank 0 = highest score."""
    order = np.argsort(-scores, kind="mergesort")
    rk = np.empty((4,), dtype=np.uint8)
    rk[order] = np.arange(4, dtype=np.uint8)
    return rk


def run_self_test() -> int:
    """CPU-only (<0.5s) verification of all Report #6.1 §6.1-§6.3 math & edge cases."""
    t0 = time.perf_counter()

    # 1. Exact hand-derived deterministic recovery with valid rank4 permutations.
    # For each arm, assign deterministic ranks to (O, A, B) roles so every quad has exact payoff:
    #   F0 (O A A A): O=2nd (+50) -> F0 = -50.0, u_A(0) = -50/3
    #   F1 (O B A A): B=1st (+90), O=3rd (-10), A's=(2nd=+50, 4th=-130) -> F1 = +10.0,
    #                 u_B(1)=90, u_A(1)=-40, G1 = +130.0
    #   F2 (O B B A): B's=(1st=+90, 2nd=+50), O=3rd (-10), A=4th (-130) -> F2 = +10.0,
    #                 u_B(2)=70, u_A(2)=-130, G2 = +200.0
    #   F3 (O B B B): O=1st (+90) -> F3 = -90.0, u_B(3) = -30.0 (strong clone interference!)
    # Exact expected values:
    #   F3 - F0 = -40.0
    #   D = -40/3 + 130 + 200 = 316.6666666666667 (> 0)
    #   S = 2*(-40)/3 - 330   = -356.6666666666667 (< 0)
    #   single = 3*(10 - (-50)) = +180.0
    #   pair   = 3*(10 - 20 - 50) = -180.0
    #   triple = -90 - 30 + 30 - (-50) = -40.0
    #   single + pair + triple = 180 - 180 - 40 = -40.0 == F3 - F0
    def _det_rank_fn(arm: str) -> Callable[[int, int, np.ndarray], np.ndarray]:
        def _fn(_q: int, _s_o: int, pol: np.ndarray) -> np.ndarray:
            rk = np.empty((4,), dtype=np.uint8)
            o_idx = int(np.flatnonzero(pol == 0)[0])
            a_idx = np.flatnonzero(pol == 1)
            b_idx = np.flatnonzero(pol == 2)
            if arm == "F0":
                rk[o_idx] = 1
                rk[a_idx[0]], rk[a_idx[1]], rk[a_idx[2]] = 0, 2, 3
            elif arm == "F1":
                rk[b_idx[0]] = 0
                rk[o_idx] = 2
                rk[a_idx[0]], rk[a_idx[1]] = 1, 3
            elif arm == "F2":
                rk[b_idx[0]], rk[b_idx[1]] = 0, 1
                rk[o_idx] = 2
                rk[a_idx[0]] = 3
            else:
                rk[o_idx] = 0
                rk[b_idx[0]], rk[b_idx[1]], rk[b_idx[2]] = 1, 2, 3
            return rk

        return _fn

    det_arms = {
        arm: aggregate_mixed_arm_records(
            arm, _make_synthetic_records(arm, 12, rank4_fn=_det_rank_fn(arm))
        )
        for arm in ARM_ORDER
    }
    det_dec = compute_f1f2_decomposition(det_arms)
    assert det_dec["complete"] is True
    assert abs(det_dec["F_0"]["mean"] - (-50.0)) < 1.0e-12
    assert abs(det_dec["F_1"]["mean"] - 10.0) < 1.0e-12
    assert abs(det_dec["F_2"]["mean"] - 10.0) < 1.0e-12
    assert abs(det_dec["F_3"]["mean"] - (-90.0)) < 1.0e-12
    assert abs(det_dec["G_1"]["mean"] - 130.0) < 1.0e-12
    assert abs(det_dec["G_2"]["mean"] - 200.0) < 1.0e-12
    assert abs(det_dec["D"]["mean"] - (-40.0 / 3.0 + 330.0)) < 1.0e-12
    assert abs(det_dec["S"]["mean"] - (-80.0 / 3.0 - 330.0)) < 1.0e-12
    assert det_dec["identity_DS_abs_err"] < 1.0e-12
    assert abs(det_dec["finite_differences"]["single"]["mean"] - 180.0) < 1.0e-12
    assert abs(det_dec["finite_differences"]["pair"]["mean"] - (-180.0)) < 1.0e-12
    assert abs(det_dec["finite_differences"]["triple"]["mean"] - (-40.0)) < 1.0e-12
    assert det_dec["finite_differences"]["identity_abs_err"] < 1.0e-12
    assert det_dec["verdict"] == "CLONE_INTERFERENCE"

    # 2. All 4 synthetic Report #6.1 §6.3 diagnostic regimes with Monte Carlo noise.
    # Latent score model per seat p on game (q, s_o) with k B-seats:
    #   score[p] = noise[q, s_o, p] + beta_ind * 1[p is B] + alpha_opp * k * 1[p is O]
    # Because 4-player ranking is zero-sum, alpha_opp > 0 (each B seat feeds O) creates negative
    # spillover on all Hydra seats, while alpha_opp < 0 (each B suppresses O) creates positive
    # spillover:
    #   - INDIVIDUAL_DEGRADATION (D < 0, S < 0): beta_ind < 0, alpha_opp >> 0
    #   - CLONE_INTERFERENCE     (D > 0, S < 0): beta_ind > 0, alpha_opp >> 0
    #   - TEAM_SACRIFICE         (D < 0, S > 0): beta_ind < 0, alpha_opp << 0
    #   - PURE_WIN               (D > 0, S > 0): beta_ind > 0, alpha_opp << 0
    scenarios = (
        ("INDIVIDUAL_DEGRADATION", -0.25, +1.40, 11),
        ("CLONE_INTERFERENCE", +0.60, +1.60, 22),
        ("TEAM_SACRIFICE", -0.60, -1.60, 33),
        ("PURE_WIN", +0.25, -1.40, 44),
    )
    for want_verdict, beta_ind, alpha_opp, seed_i in scenarios:
        rng = np.random.default_rng(seed_i)
        n_q = 120
        shared_noise = rng.normal(0.0, 1.0, size=(n_q, 4, 4))

        def _make_scen_fn(
            arm_k: int,
            b_ind: float = beta_ind,
            a_opp: float = alpha_opp,
            eps: np.ndarray = shared_noise,
        ) -> Callable[[int, int, np.ndarray], np.ndarray]:
            def _fn(q: int, s_o: int, pol: np.ndarray) -> np.ndarray:
                sc = eps[q, s_o].copy()
                sc[pol == 2] += b_ind
                sc[pol == 0] += a_opp * float(arm_k)
                return _ranks_from_scores(sc)

            return _fn

        s_arms = {
            arm: aggregate_mixed_arm_records(
                arm, _make_synthetic_records(arm, n_q, rank4_fn=_make_scen_fn(ARM_K_B[arm]))
            )
            for arm in ARM_ORDER
        }
        s_dec = compute_f1f2_decomposition(s_arms)
        assert s_dec["identity_DS_abs_err"] < 1.0e-12
        assert s_dec["finite_differences"]["identity_abs_err"] < 1.0e-12
        assert s_dec["verdict"] == want_verdict, (
            f"Expected {want_verdict}, got {s_dec['verdict']} "
            f"(D={s_dec['D']['mean']:+.2f}, S={s_dec['S']['mean']:+.2f})"
        )
        assert s_dec["significant_D_95"] and s_dec["significant_S_95"]

    # 3. Quad-clustering SE vs naive unclustered game-level SE + paired CRN SE verification.
    # Every quad q has identical O-payoff across all 4 rotations: +90 on even q, -130 on odd q.
    # Between-quad std(F_q) = sqrt(N/(N-1)) * 110, so quad SE = std(F_q) / sqrt(48) (~16.05),
    # while naive 192-game SE would understate SE by ~2x (~7.96)!
    def _clustered_fn(arm: str) -> Callable[[int, int, np.ndarray], np.ndarray]:
        def _fn(q: int, s_o: int, pol: np.ndarray) -> np.ndarray:
            rk = np.empty((4,), dtype=np.uint8)
            o_idx = int(np.flatnonzero(pol == 0)[0])
            others = [p for p in range(4) if p != o_idx]
            if (q % 2) == 0:
                # Even quad: O=4th (-130 -> F=+130) on F0, O=3rd (-10 -> F=+10) on F3
                rk[o_idx] = 3 if arm != "F3" else 2
            else:
                # Odd quad: O=1st (+90 -> F=-90) on F0, O=1st (+90 -> F=-90) on F3
                rk[o_idx] = 0
            rem = [r for r in range(4) if r != int(rk[o_idx])]
            for p_i, r_i in zip(others, rem):
                rk[p_i] = r_i
            return rk

        return _fn

    nq_cl = 48
    cl_f0 = aggregate_mixed_arm_records(
        "F0", _make_synthetic_records("F0", nq_cl, rank4_fn=_clustered_fn("F0"))
    )
    cl_f1 = aggregate_mixed_arm_records(
        "F1", _make_synthetic_records("F1", nq_cl, rank4_fn=_clustered_fn("F1"))
    )
    cl_f2 = aggregate_mixed_arm_records(
        "F2", _make_synthetic_records("F2", nq_cl, rank4_fn=_clustered_fn("F2"))
    )
    cl_f3 = aggregate_mixed_arm_records(
        "F3", _make_synthetic_records("F3", nq_cl, rank4_fn=_clustered_fn("F3"))
    )
    # Exact between-quad SE check: 24 values of +130 and 24 values of -90.
    exp_quad_se = float(np.std(cl_f0.quad_F, ddof=1) / math.sqrt(nq_cl))
    naive_game_se = float(np.std(np.repeat(cl_f0.quad_F, 4), ddof=1) / math.sqrt(nq_cl * 4))
    assert abs(cl_f0.F_stat["se"] - exp_quad_se) < 1.0e-12
    assert cl_f0.F_stat["se"] > 1.9 * naive_game_se
    cl_dec = compute_f1f2_decomposition({"F0": cl_f0, "F1": cl_f1, "F2": cl_f2, "F3": cl_f3})
    unpaired_delta_se = math.hypot(cl_f3.F_stat["se"], cl_f0.F_stat["se"])
    assert cl_dec["delta_F3_F0"]["se"] < 0.6 * unpaired_delta_se

    # 4. Report #6.1 §6.2 endpoint seat-contrast CV variance reduction + uncorrelated safety test.
    rng_cv = np.random.default_rng(77)
    nq_cv = 120
    # Strong shared physical-seat deal bias across (q, s_o, p) + modest B skill shift.
    deal_seat_bias = rng_cv.normal(0.0, 2.5, size=(nq_cv, 4, 4))
    tiny_eps = rng_cv.normal(0.0, 0.25, size=(4, nq_cv, 4, 4))
    cv_arms: dict[str, ArmQuadSummary] = {}
    for a_i, arm in enumerate(ARM_ORDER):
        k_b = ARM_K_B[arm]

        def _cv_fn(q: int, s_o: int, pol: np.ndarray, ai: int = a_i, kb: int = k_b) -> np.ndarray:
            sc = deal_seat_bias[q, s_o] + tiny_eps[ai, q, s_o]
            if kb in (1, 2):
                sc = sc + np.where(pol == 2, 0.35, 0.0)
            return _ranks_from_scores(sc)

        cv_arms[arm] = aggregate_mixed_arm_records(
            arm, _make_synthetic_records(arm, nq_cv, rank4_fn=_cv_fn)
        )
    cv_dec = compute_f1f2_decomposition(cv_arms)
    cv_blk = cv_dec["cv_adjusted"]
    assert cv_blk is not None
    assert cv_blk["G_1_cv"]["vr_factor_unit"] > 2.0
    assert cv_blk["G_1_cv"]["vr_factor_oof"] > 2.0
    assert cv_blk["G_2_cv"]["vr_factor_unit"] > 2.0
    assert cv_blk["G_2_cv"]["vr_factor_oof"] > 2.0
    assert cv_blk["oof"]["identity_DS_abs_err"] < 1.0e-12
    assert cv_blk["unit"]["identity_DS_abs_err"] < 1.0e-12

    # Uncorrelated endpoints: OOF CV must not inflate variance like naive beta=1 subtraction.
    rng_unc = np.random.default_rng(88)
    unc_noise = rng_unc.normal(0.0, 1.0, size=(4, nq_cv, 4, 4))
    unc_arms: dict[str, ArmQuadSummary] = {}
    for a_i, arm in enumerate(ARM_ORDER):

        def _unc_fn(q: int, s_o: int, pol: np.ndarray, ai: int = a_i) -> np.ndarray:
            del pol
            return _ranks_from_scores(unc_noise[ai, q, s_o])

        unc_arms[arm] = aggregate_mixed_arm_records(
            arm, _make_synthetic_records(arm, nq_cv, rank4_fn=_unc_fn)
        )
    unc_cv1 = compute_endpoint_seat_contrast_cv(
        unc_arms["F1"], f0_arm=unc_arms["F0"], f3_arm=unc_arms["F3"]
    )
    assert unc_cv1 is not None
    assert unc_cv1["vr_factor_oof"] > 0.85

    # 5. --f0-f3-from-json loader (standard eval_ext dir_3v1_opp + combined mixed JSON).
    with tempfile.TemporaryDirectory() as tmpdir:
        p_f0 = Path(tmpdir) / "eval_a_mortal.json"
        p_f3 = Path(tmpdir) / "eval_b_mortal.json"
        # Recall dir_3v1_opp reports Opponent O's payoff U_O/120 -> F = -120 * arena_pl_raw.
        _atomic_write_json_local(
            p_f0,
            {
                "dir_3v1_opp": {
                    "games": 4096,
                    "quads": 1024,
                    "arena_pl_raw": 50.0 / 120.0,
                    "arena_pl_raw_se": 0.6 / 120.0,
                    "raw_arena_pl_raw": 50.0 / 120.0,
                    "raw_arena_pl_raw_se": 0.8 / 120.0,
                }
            },
        )
        _atomic_write_json_local(
            p_f3,
            {
                "dir_3v1_opp": {
                    "games": 4096,
                    "quads": 1024,
                    "arena_pl_raw": 90.0 / 120.0,
                    "arena_pl_raw_se": 0.6 / 120.0,
                    "raw_arena_pl_raw": 90.0 / 120.0,
                    "raw_arena_pl_raw_se": 0.8 / 120.0,
                }
            },
        )
        eps_loaded = load_endpoints_from_json(f"{p_f0},{p_f3}")
        assert abs(eps_loaded["F0"].mean - (-50.0)) < 1.0e-12
        assert abs(eps_loaded["F3"].mean - (-90.0)) < 1.0e-12
        ext_dec = compute_f1f2_decomposition(
            {"F1": det_arms["F1"], "F2": det_arms["F2"]}, external_endpoints=eps_loaded
        )
        assert ext_dec["complete"] is True
        assert ext_dec["endpoints_paired"] is False
        assert ext_dec["identity_DS_abs_err"] < 1.0e-12
        assert ext_dec["finite_differences"]["identity_abs_err"] < 1.0e-12
        assert ext_dec["verdict"] == "CLONE_INTERFERENCE"

        p_comb = Path(tmpdir) / "mixed_prev.json"
        _atomic_write_json_local(
            p_comb,
            {
                "arms": {
                    arm: det_arms[arm].to_json_dict(save_quad_vectors=True) for arm in ARM_ORDER
                }
            },
        )
        eps_comb = load_endpoints_from_json(str(p_comb))
        comb_dec = compute_f1f2_decomposition(
            {"F1": det_arms["F1"], "F2": det_arms["F2"]}, external_endpoints=eps_comb
        )
        assert comb_dec["complete"] is True
        assert comb_dec["endpoints_paired"] is True
        assert comb_dec["identity_DS_abs_err"] < 1.0e-12

    # 6. Validation guards on malformed MixedGameRecord payloads.
    bad_rec = _make_synthetic_records("F1", 3, rank4_fn=_det_rank_fn("F1"))
    bad_rec["rank4"][0] = np.array([0, 0, 2, 3], dtype=np.uint8)
    try:
        aggregate_mixed_arm_records("F1", bad_rec)
        raise AssertionError("Expected ValueError for non-permutation rank4")
    except ValueError:
        pass

    bad_pol = _make_synthetic_records("F1", 3, rank4_fn=_det_rank_fn("F1"))
    bad_pol["seat_policy"][0] = np.array([0, 2, 2, 1], dtype=np.uint8)
    try:
        aggregate_mixed_arm_records("F1", bad_pol)
        raise AssertionError("Expected ValueError for wrong B-seat count in F1")
    except ValueError:
        pass

    # 7. Pure-NumPy dual-wire routing & bucket-packing contract (wire=6 A vs wire=8 B).
    class _FakeCfg:
        def __init__(self, wv: int) -> None:
            self.wire_version = wv
            self.max_events = 72
            self.has_tok_ext = wv in (7, 8)
            self.has_cand_feat = wv == 7

    dummy_a = _LoadedActor("A", "", _FakeCfg(6), None, lambda *_: None, None)
    dummy_b = _LoadedActor("B", "", _FakeCfg(8), None, lambda *_: None, None)
    sel = DualActorHeroSelector(dummy_a, dummy_b, (4, 8), None, is_cpu=True)
    fake_prep: dict[str, Any] = {
        "n_hero": 5,
        "hero_slot_policy": np.array([1, 2, 1, 2, 1], dtype=np.uint8),
        "hero_tok_pad128_u16": np.arange(8 * 39 * 128, dtype=np.uint16).reshape(8, 39, 128),
        "hero_tok_ext_u16": np.arange(8 * 39 * 16, dtype=np.uint16).reshape(8, 39, 16),
        "hero_events_u32": np.arange(8 * 72, dtype=np.uint32).reshape(8, 72),
        "hero_event_lens": np.array([10, 20, 30, 40, 50, 0, 0, 0], dtype=np.int32),
        "hero_desc_bk": np.zeros((8, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.array([5, 6, 7, 8, 9, 1, 1, 1], dtype=np.int32),
    }
    idx_a = np.flatnonzero(fake_prep["hero_slot_policy"] == 1)
    idx_b = np.flatnonzero(fake_prep["hero_slot_policy"] == 2)
    packed_a = sel._pack_single_prep(fake_prep, dummy_a, idx_a, 5, 4)
    packed_b = sel._pack_single_prep(fake_prep, dummy_b, idx_b, 5, 4)
    assert len(packed_a) == 5, "wire=6 Actor A must NOT receive tok_ext"
    assert len(packed_b) == 6, "wire=8 Actor B MUST receive tok_ext"
    assert np.array_equal(packed_a[2], np.array([10, 30, 50, 0], dtype=np.int32))
    assert np.array_equal(packed_a[4], np.array([5, 7, 9, 1], dtype=np.int32))
    assert np.all(packed_a[3][3] == -1)
    assert np.array_equal(packed_b[2], np.array([20, 40, 0, 0], dtype=np.int32))
    assert np.array_equal(packed_b[5].reshape(4, 39, 16)[:2], fake_prep["hero_tok_ext_u16"][idx_b])
    assert np.all(packed_b[5].reshape(4, 39, 16)[2:] == 0)
    merged_b = sel._pack_multi_preps([(fake_prep, idx_b), (fake_prep, idx_b)], dummy_b, 4, 4)
    assert len(merged_b) == 6
    assert np.array_equal(merged_b[2], np.array([20, 40, 20, 40], dtype=np.int32))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[eval-mixed-f1f2-tpu] SELF-TEST PASS (7/7 suites, zero-sum & D+S==F3-F0 <1e-12, "
        f"4/4 §6.3 regimes, quad-clustering, §6.2 CV VR, JSON endpoints, dual-wire pack) "
        f"in {elapsed_ms:.1f} ms"
    )
    return 0


def _parse_buckets(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def _parse_arms(raw: str) -> tuple[str, ...]:
    tokens = [tok.strip().upper() for tok in str(raw).split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--arms must name at least one arm from F0,F1,F2,F3")
    seen: list[str] = []
    for tok in tokens:
        if tok not in ARM_K_B:
            raise ValueError(f"Unsupported arm={tok!r} in --arms; valid={ARM_ORDER}")
        if tok not in seen:
            seen.append(tok)
    return tuple(seen)


def _configure_tpu_env(scoped_vmem_kib: int) -> None:
    cur_libtpu = os.environ.get("LIBTPU_INIT_ARGS", "")
    if "xla_tpu_scoped_vmem_limit_kib" not in cur_libtpu:
        os.environ["LIBTPU_INIT_ARGS"] = (
            cur_libtpu + f" --xla_tpu_scoped_vmem_limit_kib={int(scoped_vmem_kib)}"
        ).strip()
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
        os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

    tpu_pkg_root = Path(__file__).resolve().parents[2]
    if str(tpu_pkg_root) not in sys.path:
        sys.path.insert(0, str(tpu_pkg_root))


@dataclass
class _LoadedActor:
    name: str
    ckpt_path: str
    cfg: Any
    inf: Any
    jit_fn: Callable[..., Any]
    params_raw: Any


def _load_actor_model(
    *,
    name: str,
    ckpt_path: str,
    arch: str,
    wire_version_override: int,
    rec_loops_override: int,
    get_rkops: Callable[[bool], dict[str, Any]],
    device: Any,
    apply_agari_certified: bool,
    synthetic_seed: int,
) -> _LoadedActor:
    import jax
    from hydra3_tpu.config import (
        V72ModelConfig,
        infer_model_cfg_from_ckpt,
        supports_vertical_vmem_backbone,
    )
    from hydra3_tpu.eval_tpu import pack_eval_infer_params
    from hydra3_tpu.ext.eval_ext_tpu import (
        _apply_rec_loops_override,
        _make_v72_greedy_jit,
    )
    from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params
    from safetensors import safe_open as st_safe_open

    wv_opt: int | None = int(wire_version_override) if int(wire_version_override) > 0 else None
    if ckpt_path == "__synthetic__":
        eff_arch = "14m" if str(arch).strip().lower() in ("", "auto") else str(arch)
        ckpt_cfg = V72ModelConfig.from_preset(eff_arch, wire_version=(wv_opt if wv_opt else 6))
        params_raw = init_model_params(ckpt_cfg, seed=synthetic_seed)
    else:
        with st_safe_open(str(ckpt_path), framework="numpy") as fh:
            keys = list(fh.keys())
            shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
            raw_meta = fh.metadata()
            metadata = dict(raw_meta) if raw_meta else {}
        ckpt_cfg = infer_model_cfg_from_ckpt(
            keys,
            shapes,
            preset=str(arch),
            is_priv_qcritic=False,
            wire_version=wv_opt,
            metadata=metadata,
        )
        params_raw = load_safetensors_params(ckpt_path, ckpt_cfg)

    cfg = _apply_rec_loops_override(ckpt_cfg, int(rec_loops_override))
    rkops = get_rkops(bool(cfg.directed_graph_bias))
    sh = jax.sharding.SingleDeviceSharding(device)
    params_d = jax.device_put(params_raw, sh)
    mega = rkops.get("rollout_mega_6l")
    use_mega = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(cfg)
        and cfg.enable_graph_bias
    )
    stacked = jax.jit(lambda p: mega.pack_weights(p, cfg))(params_d) if use_mega else None
    inf = jax.jit(lambda p, sw: pack_eval_infer_params(p, cfg, sw))(params_d, stacked)
    jit_fn = _make_v72_greedy_jit(cfg, rkops, apply_agari_certified=apply_agari_certified)
    return _LoadedActor(
        name=name,
        ckpt_path=ckpt_path,
        cfg=cfg,
        inf=inf,
        jit_fn=jit_fn,
        params_raw=params_raw,
    )


class DualActorHeroSelector:
    """Routes mixed-table hero slots (pol==1 -> Actor A, pol==2 -> Actor B) to separate JITs."""

    def __init__(
        self,
        actor_a: _LoadedActor,
        actor_b: _LoadedActor,
        buckets: tuple[int, ...],
        sharding: Any,
        *,
        is_cpu: bool,
    ) -> None:
        self.actor_a = actor_a
        self.actor_b = actor_b
        self.buckets = buckets
        self.sharding = sharding
        self.is_cpu = bool(is_cpu)
        self.slots_a: int = 0
        self.slots_b: int = 0
        self.calls: int = 0

    def reset_counters(self) -> None:
        self.slots_a = 0
        self.slots_b = 0
        self.calls = 0

    def counters(self) -> dict[str, int]:
        return {
            "slots_a": int(self.slots_a),
            "slots_b": int(self.slots_b),
            "calls": int(self.calls),
        }

    def warmup(self, *, warm_a: bool = True, warm_b: bool = True) -> None:
        import jax
        from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73

        for actor, do_warm in ((self.actor_a, warm_a), (self.actor_b, warm_b)):
            if not do_warm:
                continue
            max_ev = int(actor.cfg.max_events)
            for b in self.buckets:
                bi = int(b)
                w_raw: tuple[np.ndarray, ...] = (
                    np.zeros((bi * 39 * 128,), dtype=np.uint16),
                    np.zeros((bi, max_ev), dtype=np.uint32),
                    np.zeros((bi,), dtype=np.int32),
                    np.full((bi, 32, 16), -1, dtype=np.int8),
                    np.ones((bi,), dtype=np.int32),
                )
                if actor.cfg.has_tok_ext:
                    w_raw = w_raw + (np.zeros((bi * 39 * TOK_EXT_COLS_V73,), dtype=np.uint16),)
                    if actor.cfg.has_cand_feat:
                        w_raw = w_raw + (
                            np.zeros((bi * 32 * CAND_FEAT_COLS_V73,), dtype=np.uint16),
                        )
                w_dev = jax.device_put(w_raw, self.sharding)
                jax.block_until_ready(actor.jit_fn(actor.inf, *w_dev))

    def _pack_single_prep(
        self,
        prep: dict[str, Any],
        actor: _LoadedActor,
        idx: np.ndarray,
        n_hero: int,
        b_pad: int,
    ) -> tuple[np.ndarray, ...]:
        n_sel = int(idx.size)
        max_ev = int(actor.cfg.max_events)
        tok_src = np.asarray(prep["hero_tok_pad128_u16"])
        ev_src = np.asarray(prep["hero_events_u32"])
        el_src = np.asarray(prep["hero_event_lens"])
        desc_src = np.asarray(prep["hero_desc_bk"])
        lc_src = np.asarray(prep["hero_legal_counts"])

        # Zero-copy fast path on homogeneous arms (F0 / F3) on TPU when bucket & max_events match.
        if (
            (not self.is_cpu)
            and n_sel == n_hero
            and int(tok_src.shape[0]) == b_pad
            and int(ev_src.shape[1]) == max_ev
        ):
            out_fast: tuple[np.ndarray, ...] = (
                tok_src.reshape(-1),
                ev_src,
                el_src,
                desc_src,
                lc_src,
            )
            if actor.cfg.has_tok_ext:
                if "hero_tok_ext_u16" not in prep:
                    raise RuntimeError(
                        f"Actor {actor.name} (wire={actor.cfg.wire_version}) requires hero_tok_ext_u16"
                    )
                out_fast = out_fast + (np.asarray(prep["hero_tok_ext_u16"]).reshape(-1),)
                if actor.cfg.has_cand_feat:
                    if "hero_cand_feat_u16" not in prep:
                        raise RuntimeError(
                            f"Actor {actor.name} (wire={actor.cfg.wire_version}) requires hero_cand_feat_u16"
                        )
                    out_fast = out_fast + (np.asarray(prep["hero_cand_feat_u16"]).reshape(-1),)
            return out_fast

        tok_buf = np.zeros((b_pad, 39, 128), dtype=np.uint16)
        tok_buf[:n_sel] = tok_src[idx]

        ev_buf = np.zeros((b_pad, max_ev), dtype=np.uint32)
        ev_buf[:n_sel] = ev_src[idx, :max_ev]

        el_buf = np.zeros((b_pad,), dtype=np.int32)
        el_buf[:n_sel] = el_src[idx]

        desc_buf = np.full((b_pad, 32, 16), -1, dtype=np.int8)
        desc_buf[:n_sel] = desc_src[idx]

        lc_buf = np.ones((b_pad,), dtype=np.int32)
        lc_buf[:n_sel] = lc_src[idx]

        host_args: tuple[np.ndarray, ...] = (
            tok_buf.reshape(-1),
            ev_buf,
            el_buf,
            desc_buf,
            lc_buf,
        )
        if actor.cfg.has_tok_ext:
            if "hero_tok_ext_u16" not in prep:
                raise RuntimeError(
                    f"Actor {actor.name} (wire={actor.cfg.wire_version}) requires hero_tok_ext_u16"
                )
            ext_src = np.asarray(prep["hero_tok_ext_u16"])
            ext_buf = np.zeros((b_pad, *ext_src.shape[1:]), dtype=np.uint16)
            ext_buf[:n_sel] = ext_src[idx]
            host_args = host_args + (ext_buf.reshape(-1),)
            if actor.cfg.has_cand_feat:
                if "hero_cand_feat_u16" not in prep:
                    raise RuntimeError(
                        f"Actor {actor.name} (wire={actor.cfg.wire_version}) requires hero_cand_feat_u16"
                    )
                cf_src = np.asarray(prep["hero_cand_feat_u16"])
                cf_buf = np.zeros((b_pad, *cf_src.shape[1:]), dtype=np.uint16)
                cf_buf[:n_sel] = cf_src[idx]
                host_args = host_args + (cf_buf.reshape(-1),)
        return host_args

    def _pack_multi_preps(
        self,
        items: Sequence[tuple[dict[str, Any], np.ndarray]],
        actor: _LoadedActor,
        total_sel: int,
        b_pad: int,
    ) -> tuple[np.ndarray, ...]:
        max_ev = int(actor.cfg.max_events)
        tok_buf = np.zeros((b_pad, 39, 128), dtype=np.uint16)
        ev_buf = np.zeros((b_pad, max_ev), dtype=np.uint32)
        el_buf = np.zeros((b_pad,), dtype=np.int32)
        desc_buf = np.full((b_pad, 32, 16), -1, dtype=np.int8)
        lc_buf = np.ones((b_pad,), dtype=np.int32)

        ext_buf: np.ndarray | None = None
        cf_buf: np.ndarray | None = None
        if actor.cfg.has_tok_ext:
            first_prep = items[0][0]
            if "hero_tok_ext_u16" not in first_prep:
                raise RuntimeError(
                    f"Actor {actor.name} (wire={actor.cfg.wire_version}) requires hero_tok_ext_u16"
                )
            ext_shape = np.asarray(first_prep["hero_tok_ext_u16"]).shape[1:]
            ext_buf = np.zeros((b_pad, *ext_shape), dtype=np.uint16)
            if actor.cfg.has_cand_feat:
                if "hero_cand_feat_u16" not in first_prep:
                    raise RuntimeError(
                        f"Actor {actor.name} (wire={actor.cfg.wire_version}) requires hero_cand_feat_u16"
                    )
                cf_shape = np.asarray(first_prep["hero_cand_feat_u16"]).shape[1:]
                cf_buf = np.zeros((b_pad, *cf_shape), dtype=np.uint16)

        cur = 0
        for prep, idx in items:
            n_i = int(idx.size)
            if n_i == 0:
                continue
            nxt = cur + n_i
            tok_buf[cur:nxt] = np.asarray(prep["hero_tok_pad128_u16"])[idx]
            ev_buf[cur:nxt] = np.asarray(prep["hero_events_u32"])[idx, :max_ev]
            el_buf[cur:nxt] = np.asarray(prep["hero_event_lens"])[idx]
            desc_buf[cur:nxt] = np.asarray(prep["hero_desc_bk"])[idx]
            lc_buf[cur:nxt] = np.asarray(prep["hero_legal_counts"])[idx]
            if ext_buf is not None:
                ext_buf[cur:nxt] = np.asarray(prep["hero_tok_ext_u16"])[idx]
            if cf_buf is not None:
                cf_buf[cur:nxt] = np.asarray(prep["hero_cand_feat_u16"])[idx]
            cur = nxt
        assert cur == total_sel

        host_args: tuple[np.ndarray, ...] = (
            tok_buf.reshape(-1),
            ev_buf,
            el_buf,
            desc_buf,
            lc_buf,
        )
        if ext_buf is not None:
            host_args = host_args + (ext_buf.reshape(-1),)
            if cf_buf is not None:
                host_args = host_args + (cf_buf.reshape(-1),)
        return host_args

    def __call__(self, _cohort_idx: int, prep: dict[str, Any]) -> np.ndarray:
        import jax
        from hydra3_tpu.ext.eval_ext_tpu import _pick_bucket_ext

        n_hero = int(prep.get("n_hero", 0))
        if n_hero <= 0:
            return np.empty((0,), dtype=np.int32)
        if "hero_slot_policy" not in prep:
            raise RuntimeError(
                "prep missing 'hero_slot_policy'; call set_mixed_seat_patterns first"
            )
        pol = np.asarray(prep["hero_slot_policy"], dtype=np.uint8).reshape(-1)
        if int(pol.shape[0]) != n_hero:
            raise RuntimeError(f"hero_slot_policy length {pol.shape[0]} != n_hero {n_hero}")
        idx_a = np.flatnonzero(pol == 1)
        idx_b = np.flatnonzero(pol == 2)
        n_a = int(idx_a.size)
        n_b = int(idx_b.size)
        if n_a + n_b != n_hero:
            raise RuntimeError(
                f"Invalid hero_slot_policy values: n_a={n_a} + n_b={n_b} != n_hero={n_hero}"
            )

        self.calls += 1
        self.slots_a += n_a
        self.slots_b += n_b

        out_a_d: Any = None
        out_b_d: Any = None
        if n_a > 0:
            b_a = _pick_bucket_ext(n_a, self.buckets)
            args_a = self._pack_single_prep(prep, self.actor_a, idx_a, n_hero, b_a)
            dev_a = jax.device_put(args_a, self.sharding)
            out_a_d = self.actor_a.jit_fn(self.actor_a.inf, *dev_a)
        if n_b > 0:
            b_b = _pick_bucket_ext(n_b, self.buckets)
            args_b = self._pack_single_prep(prep, self.actor_b, idx_b, n_hero, b_b)
            dev_b = jax.device_put(args_b, self.sharding)
            out_b_d = self.actor_b.jit_fn(self.actor_b.inf, *dev_b)

        actions = np.empty((n_hero,), dtype=np.int32)
        if out_a_d is not None and out_b_d is not None:
            raw_a, raw_b = jax.device_get((out_a_d, out_b_d))
            actions[idx_a] = np.asarray(raw_a, dtype=np.int32)[:n_a]
            actions[idx_b] = np.asarray(raw_b, dtype=np.int32)[:n_b]
        elif out_a_d is not None:
            raw_a = jax.device_get(out_a_d)
            actions[idx_a] = np.asarray(raw_a, dtype=np.int32)[:n_a]
        elif out_b_d is not None:
            raw_b = jax.device_get(out_b_d)
            actions[idx_b] = np.asarray(raw_b, dtype=np.int32)[:n_b]
        return actions

    def select_merged_cohort_actions(
        self, cohort_preps: Sequence[tuple[int, dict[str, Any]]]
    ) -> list[np.ndarray]:
        """Tail-merge fast path combining A-slots and B-slots across cohorts into 1 D2H."""
        import jax
        from hydra3_tpu.ext.eval_ext_tpu import _pick_bucket_ext

        per_cohort_meta: list[tuple[int, np.ndarray, np.ndarray]] = []
        a_items: list[tuple[dict[str, Any], np.ndarray]] = []
        b_items: list[tuple[dict[str, Any], np.ndarray]] = []
        tot_a = 0
        tot_b = 0
        for _c_idx, prep in cohort_preps:
            n_h = int(prep.get("n_hero", 0))
            if n_h <= 0:
                empty_i = np.empty((0,), dtype=np.int64)
                per_cohort_meta.append((0, empty_i, empty_i))
                continue
            pol = np.asarray(prep["hero_slot_policy"], dtype=np.uint8).reshape(-1)
            if int(pol.shape[0]) != n_h:
                raise RuntimeError(f"hero_slot_policy length {pol.shape[0]} != n_hero {n_h}")
            idx_a = np.flatnonzero(pol == 1)
            idx_b = np.flatnonzero(pol == 2)
            if int(idx_a.size + idx_b.size) != n_h:
                raise RuntimeError(
                    f"Invalid hero_slot_policy values in tail-merge: {idx_a.size}+{idx_b.size}!={n_h}"
                )
            per_cohort_meta.append((n_h, idx_a, idx_b))
            if idx_a.size > 0:
                a_items.append((prep, idx_a))
                tot_a += int(idx_a.size)
            if idx_b.size > 0:
                b_items.append((prep, idx_b))
                tot_b += int(idx_b.size)

        max_bucket = int(self.buckets[-1])
        if tot_a > max_bucket or tot_b > max_bucket:
            return [self(c_idx, prep) for c_idx, prep in cohort_preps]

        self.calls += 1
        self.slots_a += tot_a
        self.slots_b += tot_b

        out_a_d: Any = None
        out_b_d: Any = None
        if tot_a > 0:
            b_a = _pick_bucket_ext(tot_a, self.buckets)
            args_a = self._pack_multi_preps(a_items, self.actor_a, tot_a, b_a)
            out_a_d = self.actor_a.jit_fn(self.actor_a.inf, *jax.device_put(args_a, self.sharding))
        if tot_b > 0:
            b_b = _pick_bucket_ext(tot_b, self.buckets)
            args_b = self._pack_multi_preps(b_items, self.actor_b, tot_b, b_b)
            out_b_d = self.actor_b.jit_fn(self.actor_b.inf, *jax.device_put(args_b, self.sharding))

        out_a_np: np.ndarray | None = None
        out_b_np: np.ndarray | None = None
        if out_a_d is not None and out_b_d is not None:
            ra, rb = jax.device_get((out_a_d, out_b_d))
            out_a_np = np.asarray(ra, dtype=np.int32)
            out_b_np = np.asarray(rb, dtype=np.int32)
        elif out_a_d is not None:
            out_a_np = np.asarray(jax.device_get(out_a_d), dtype=np.int32)
        elif out_b_d is not None:
            out_b_np = np.asarray(jax.device_get(out_b_d), dtype=np.int32)

        results: list[np.ndarray] = []
        off_a = 0
        off_b = 0
        for n_h, idx_a, idx_b in per_cohort_meta:
            if n_h == 0:
                results.append(np.empty((0,), dtype=np.int32))
                continue
            act = np.empty((n_h,), dtype=np.int32)
            na_i = int(idx_a.size)
            nb_i = int(idx_b.size)
            if na_i > 0:
                assert out_a_np is not None
                act[idx_a] = out_a_np[off_a : off_a + na_i]
                off_a += na_i
            if nb_i > 0:
                assert out_b_np is not None
                act[idx_b] = out_b_np[off_b : off_b + nb_i]
                off_b += nb_i
            results.append(act)
        return results


def _print_report(payload: dict[str, Any]) -> None:
    cfg = payload["config"]
    print(
        f"[eval-mixed-f1f2-tpu] opp={cfg['opp_type']}({cfg['opp_prec']}) "
        f"A(w{cfg['actor_a_wire_version']},retro={cfg['actor_a_retro_event_residual']}) vs "
        f"B(w{cfg['actor_b_wire_version']},retro={cfg['actor_b_retro_event_residual']}) | "
        f"games/arm={cfg['games_per_arm']} seed={cfg['seed']} wall={payload['total_wall_s']:.1f}s"
    )
    for arm in ARM_ORDER:
        if arm not in payload["arms"]:
            continue
        a = payload["arms"][arm]
        f_s = a["F"]
        g_s = a.get("G")
        g_txt = (
            f" | G_{a['k_b']}={g_s['mean']:+.2f} +/- {g_s['se']:.2f} (z={g_s['z']:+.2f})"
            if isinstance(g_s, Mapping)
            else ""
        )
        av_s = a.get("aivat_F")
        av_txt = (
            f" | AIVAT_F={av_s['mean']:+.2f}+/-{av_s['se']:.2f}"
            if isinstance(av_s, Mapping)
            else ""
        )
        print(
            f"  {arm} ({a['label']}): n={a['n_games']}g ({a['n_quads']}q, pat={a['pat_counts']}) "
            f"F_{a['k_b']}={f_s['mean']:+.2f} +/- {f_s['se']:.2f}{g_txt}{av_txt} "
            f"[{a['games_per_sec']:.1f} g/s]"
        )

    dec = payload["decomposition"]
    if not dec.get("complete", False):
        print(f"  Decomposition incomplete (missing={dec.get('missing_arms')})")
        if "G_sum" in dec:
            gs = dec["G_sum"]
            ga = dec["G_avg"]
            print(
                f"  Mixed contrasts: G1+G2={gs['mean']:+.2f} +/- {gs['se']:.2f} (z={gs['z']:+.2f}) | "
                f"(G1+G2)/2={ga['mean']:+.2f} +/- {ga['se']:.2f}"
            )
        return

    df30 = dec["delta_F3_F0"]
    gs = dec["G_sum"]
    ga = dec["G_avg"]
    d_s = dec["D"]
    s_s = dec["S"]
    fd = dec["finite_differences"]
    thr = dec["thresholds"]
    pair_tag = "paired" if dec["endpoints_paired"] else "unpaired-endpoints"
    print(
        f"  Delta(F3-F0) [{pair_tag}, {dec['n_matched_quads']}q]: "
        f"{df30['mean']:+.2f} +/- {df30['se']:.2f} (z={df30['z']:+.2f})"
    )
    print(
        f"  Mixed G: G1={dec['G_1']['mean']:+.2f}+/-{dec['G_1']['se']:.2f}, "
        f"G2={dec['G_2']['mean']:+.2f}+/-{dec['G_2']['se']:.2f} | "
        f"G1+G2={gs['mean']:+.2f}+/-{gs['se']:.2f} (z={gs['z']:+.2f}, thr D>0: {thr['g_sum_for_positive_D']:+.2f}) | "
        f"avg={ga['mean']:+.2f} (thr: {thr['g_avg_for_positive_D']:+.2f})"
    )
    print(
        f"  Own-Seat  D = (F3-F0)/3 + G1 + G2 = {d_s['mean']:+.2f} +/- {d_s['se']:.2f} "
        f"(z={d_s['z']:+.2f}, 95% CI [{d_s['ci95_lo']:+.2f}, {d_s['ci95_hi']:+.2f}])"
    )
    print(
        f"  Spillover S = 2(F3-F0)/3 - G1 - G2 = {s_s['mean']:+.2f} +/- {s_s['se']:.2f} "
        f"(z={s_s['z']:+.2f}, 95% CI [{s_s['ci95_lo']:+.2f}, {s_s['ci95_hi']:+.2f}])"
    )
    print(
        f"  Finite-Diff: single={fd['single']['mean']:+.2f}+/-{fd['single']['se']:.2f} | "
        f"pair={fd['pair']['mean']:+.2f}+/-{fd['pair']['se']:.2f} | "
        f"triple={fd['triple']['mean']:+.2f}+/-{fd['triple']['se']:.2f} "
        f"(|D+S-(F3-F0)|={dec['identity_DS_abs_err']:.1e})"
    )
    cv_blk = dec.get("cv_adjusted")
    if isinstance(cv_blk, Mapping) and "oof" in cv_blk:
        oof = cv_blk["oof"]
        vr1 = float(cv_blk["G_1_cv"]["vr_factor_oof"])
        vr2 = float(cv_blk["G_2_cv"]["vr_factor_oof"])
        print(
            f"  §6.2 Endpoint-CV (OOF, VR={vr1:.2f}x/{vr2:.2f}x): "
            f"D={oof['D']['mean']:+.2f}+/-{oof['D']['se']:.2f} (z={oof['D']['z']:+.2f}) | "
            f"S={oof['S']['mean']:+.2f}+/-{oof['S']['se']:.2f} (z={oof['S']['z']:+.2f}) | "
            f"verdict={oof['verdict']}"
        )
    print(f"  VERDICT: {dec['verdict']} ({dec['verdict_detail']})")


def run_mixed_f1f2_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Execute requested F0/F1/F2/F3 arms on TPU (or CPU) with dual-model routing."""
    arms = _parse_arms(str(args.arms))
    games = int(args.games)
    if games <= 0 or (games % 4) != 0:
        raise ValueError(f"--games must be a positive multiple of 4 (ideally 12), got {games}")
    if not str(args.actor_a_ckpt).strip() or not str(args.actor_b_ckpt).strip():
        raise ValueError("Both --actor-a-ckpt and --actor-b-ckpt are required")
    if not str(args.opp_ckpt).strip():
        raise ValueError("--opp-ckpt is required")

    ext_endpoints: dict[str, EndpointSpec] = {}
    if str(args.f0_f3_from_json).strip():
        ext_endpoints = load_endpoints_from_json(str(args.f0_f3_from_json))

    _configure_tpu_env(int(args.scoped_vmem_kib))

    import jax
    from hydra3_tpu.config import KernelBackend, detect_tpu_kernel_config
    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        _OpponentAdapter,
        _resolve_v72_cfg_from_ckpt,
        atomic_write_json,
        create_ext_eval_pool,
        evaluate_ext_tpu,
    )
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    req_backend: KernelBackend = args.kernel_backend
    eff_backend: KernelBackend = "xla" if is_cpu else req_backend
    tpu_info = detect_tpu_kernel_config(eff_backend)

    rkops_by_directed: dict[bool, dict[str, Any]] = {}

    def _get_rkops(directed: bool) -> dict[str, Any]:
        key = bool(directed)
        ops = rkops_by_directed.get(key)
        if ops is None:
            _, ops = make_kernel_ops(eff_backend, directed_graph_bias=key)
            rkops_by_directed[key] = ops
        return ops

    t_total_start = time.perf_counter()

    actor_a = _load_actor_model(
        name="A",
        ckpt_path=str(args.actor_a_ckpt),
        arch=str(args.actor_a_arch),
        wire_version_override=int(args.actor_a_wire_version),
        rec_loops_override=int(args.actor_a_rec_loops),
        get_rkops=_get_rkops,
        device=dev,
        apply_agari_certified=bool(args.agari_certified),
        synthetic_seed=101,
    )
    actor_b = _load_actor_model(
        name="B",
        ckpt_path=str(args.actor_b_ckpt),
        arch=str(args.actor_b_arch),
        wire_version_override=int(args.actor_b_wire_version),
        rec_loops_override=int(args.actor_b_rec_loops),
        get_rkops=_get_rkops,
        device=dev,
        apply_agari_certified=bool(args.agari_certified),
        synthetic_seed=202,
    )

    opp_type = str(args.opp_type).strip().lower()
    base_cfg_probe = ExtEvalConfig(
        cand_ckpt=str(args.actor_a_ckpt),
        cand_arch=actor_a.cfg.preset,
        cand_wire_version=int(actor_a.cfg.wire_version),
        opp_type=opp_type,
        opp_ckpt=str(args.opp_ckpt),
        opp_arch=str(args.opp_arch),
        opp_prec=str(args.opp_prec),
        opp_fp32=bool(args.opp_fp32),
        opp_wire_version=int(args.opp_wire_version),
        tables_dir=str(args.tables_dir),
        games=games,
        cohort_batch=int(args.cohort_batch),
        nn_buckets=_parse_buckets(str(args.nn_buckets)),
        p2_buckets=_parse_buckets(str(args.p2_buckets)),
        seed=int(args.seed),
        bidirectional=False,
        indep_dir_seeds=True,
        use_aivat=bool(args.use_aivat),
        kernel_backend=eff_backend,
        num_threads=int(args.num_threads),
        max_ticks=int(args.max_ticks),
        enable_agari_certified=bool(args.agari_certified),
    )
    base_cfg_probe.validate()
    opp_prec, opp_fp32 = base_cfg_probe.resolve_opp_prec()

    if opp_type == "v72":
        opp_v72_cfg = _resolve_v72_cfg_from_ckpt(
            str(args.opp_ckpt), str(args.opp_arch), wire_version=int(args.opp_wire_version)
        )
        opp_rkops = _get_rkops(bool(opp_v72_cfg.directed_graph_bias))
        opp_adapter = _OpponentAdapter(
            opp_type,
            str(args.opp_ckpt),
            str(args.opp_arch),
            opp_prec,
            opp_rkops,
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=int(opp_v72_cfg.wire_version),
            opp_v72_cfg_override=opp_v72_cfg,
        )
        eff_opp_wv = int(opp_v72_cfg.wire_version)
    else:
        opp_adapter = _OpponentAdapter(
            opp_type,
            str(args.opp_ckpt),
            str(args.opp_arch),
            opp_prec,
            _get_rkops(bool(actor_a.cfg.directed_graph_bias)),
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=int(args.opp_wire_version),
        )
        eff_opp_wv = int(args.opp_wire_version)

    pool_cfg = ExtEvalConfig(
        cand_ckpt=str(args.actor_a_ckpt),
        cand_arch=actor_a.cfg.preset,
        cand_wire_version=int(actor_a.cfg.wire_version),
        opp_type=opp_type,
        opp_ckpt=str(args.opp_ckpt),
        opp_arch=str(args.opp_arch),
        opp_prec=opp_prec,
        opp_fp32=opp_fp32,
        opp_wire_version=eff_opp_wv,
        tables_dir=str(args.tables_dir),
        games=games,
        cohort_batch=int(args.cohort_batch),
        nn_buckets=_parse_buckets(str(args.nn_buckets)),
        p2_buckets=_parse_buckets(str(args.p2_buckets)),
        seed=int(args.seed),
        bidirectional=False,
        indep_dir_seeds=True,
        use_aivat=bool(args.use_aivat),
        kernel_backend=eff_backend,
        num_threads=int(args.num_threads),
        max_ticks=int(args.max_ticks),
        enable_agari_certified=bool(args.agari_certified),
    )
    eval_pool: Any = create_ext_eval_pool(pool_cfg, is_cpu=is_cpu)
    buckets = pool_cfg.resolve_buckets(int(eval_pool.batch_per_cohort))
    selector = DualActorHeroSelector(actor_a, actor_b, buckets, sh, is_cpu=is_cpu)
    if not is_cpu:
        selector.warmup(
            warm_a=any(ARM_K_B[a] < 3 for a in arms),
            warm_b=any(ARM_K_B[a] > 0 for a in arms),
        )

    arm_summaries: dict[str, ArmQuadSummary] = {}
    arms_json: dict[str, dict[str, Any]] = {}
    for arm in arms:
        selector.reset_counters()
        rel_pats = [list(r) for r in ARM_REL_PATTERNS[arm]]
        eval_pool.set_mixed_seat_patterns(
            True,
            rel_pats,
            int(actor_b.cfg.wire_version),
            True,
        )
        pass_summary = evaluate_ext_tpu(
            pool_cfg,
            pool=eval_pool,
            device=dev,
            hero_params_override=actor_a.params_raw,
            hero_cfg_override=actor_a.cfg,
            opp_adapter_override=opp_adapter,
            hero_action_selector=selector,
        )
        records = eval_pool.get_mixed_game_records()
        arm_sum = aggregate_mixed_arm_records(arm, records)
        # End-to-end sign & harvest integrity check: pass_summary records Opponent O's U_O.
        raw_f_from_pass = -120.0 * float(pass_summary["raw_arena_pl_raw"])
        f_cross_err = abs(float(arm_sum.F_stat["mean"]) - raw_f_from_pass)
        if f_cross_err >= 1.0e-5:
            raise RuntimeError(
                f"Arm {arm}: MixedGameRecord F={arm_sum.F_stat['mean']:.6f} disagrees with "
                f"-120*pass_summary.raw_arena_pl_raw={raw_f_from_pass:.6f} (err={f_cross_err:.3e})"
            )
        arm_summaries[arm] = arm_sum
        a_dict = arm_sum.to_json_dict(save_quad_vectors=bool(args.save_quad_vectors))
        a_dict["eval_wall_s"] = float(pass_summary["eval_wall_s"])
        a_dict["games_per_sec"] = float(pass_summary["games_per_sec"])
        a_dict["routing"] = selector.counters()
        a_dict["aivat_F"] = {
            "mean": _clean_zero(-float(pass_summary["aivat_arena_pl120"])),
            "se": float(pass_summary["aivat_arena_pl120_se"]),
            "aivat_applied": bool(pass_summary["aivat_applied"]),
            "vr_factor": float(pass_summary["aivat_vr_factor"]),
            "oof_r2": float(pass_summary["aivat_oof_r2"]),
            "hotelling_p": float(pass_summary["aivat_hotelling_p"]),
            "hausman_z": float(pass_summary["aivat_hausman_z"]),
        }
        arms_json[arm] = a_dict

    decomposition = compute_f1f2_decomposition(arm_summaries, external_endpoints=ext_endpoints)
    total_wall_s = time.perf_counter() - t_total_start

    payload: dict[str, Any] = {
        "schema": "hydra3_v8_mixed_f1f2_diag_v1",
        "report_ref": "Report #6.1 (#7) §6.1-§6.3, Lean Theorem #133",
        "config": {
            "actor_a_ckpt": str(args.actor_a_ckpt),
            "actor_b_ckpt": str(args.actor_b_ckpt),
            "actor_a_arch": str(actor_a.cfg.preset),
            "actor_b_arch": str(actor_b.cfg.preset),
            "actor_a_wire_version": int(actor_a.cfg.wire_version),
            "actor_b_wire_version": int(actor_b.cfg.wire_version),
            "actor_a_retro_event_residual": bool(actor_a.cfg.retro_event_residual),
            "actor_b_retro_event_residual": bool(actor_b.cfg.retro_event_residual),
            "actor_a_directed_graph_bias": bool(actor_a.cfg.directed_graph_bias),
            "actor_b_directed_graph_bias": bool(actor_b.cfg.directed_graph_bias),
            "actor_a_rec_loops": int(actor_a.cfg.rec_loops),
            "actor_b_rec_loops": int(actor_b.cfg.rec_loops),
            "opp_type": opp_type,
            "opp_ckpt": str(args.opp_ckpt),
            "opp_prec": opp_prec,
            "opp_fp32": opp_fp32,
            "opp_wire_version": eff_opp_wv,
            "games_per_arm": games,
            "seed": int(args.seed),
            "arms_requested": list(arms),
            "f0_f3_from_json": str(args.f0_f3_from_json),
            "cohort_batch": int(eval_pool.batch_per_cohort),
            "nn_buckets": [int(x) for x in buckets],
            "use_aivat": bool(args.use_aivat),
            "agari_certified": bool(args.agari_certified),
            "tpu_chip": str(tpu_info.chip_name),
        },
        "arms": arms_json,
        "external_endpoints": {k: v.to_json_dict() for k, v in ext_endpoints.items()},
        "decomposition": decomposition,
        "total_wall_s": float(total_wall_s),
    }

    if str(args.json_out).strip():
        atomic_write_json(str(args.json_out), payload)
    _print_report(payload)
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Report #6.1 (#7) Phase C1 Mixed-Table F1/F2 Own-Seat Diagnostic on TPU "
            "(separates own-seat strength D from cross-seat spillover S)."
        )
    )
    ap.add_argument(
        "--actor-a-ckpt",
        default="",
        help="Incumbent Actor A safetensors checkpoint (e.g. wire=6 baseline).",
    )
    ap.add_argument(
        "--actor-b-ckpt",
        default="",
        help="Challenger Actor B safetensors checkpoint (e.g. wire=8 retro-residual).",
    )
    ap.add_argument("--actor-a-arch", default="auto", help="Actor A preset or 'auto'.")
    ap.add_argument("--actor-b-arch", default="auto", help="Actor B preset or 'auto'.")
    ap.add_argument(
        "--actor-a-wire-version",
        type=int,
        default=0,
        choices=(0, 6, 7, 8),
        help="Optional Actor A wire override (0=auto-infer from checkpoint).",
    )
    ap.add_argument(
        "--actor-b-wire-version",
        type=int,
        default=0,
        choices=(0, 6, 7, 8),
        help="Optional Actor B wire override (0=auto-infer from checkpoint).",
    )
    ap.add_argument(
        "--actor-a-rec-loops",
        type=int,
        default=0,
        help="Optional Actor A test-time rec_loops override (0=checkpoint K_train).",
    )
    ap.add_argument(
        "--actor-b-rec-loops",
        type=int,
        default=0,
        help="Optional Actor B test-time rec_loops override (0=checkpoint K_train).",
    )
    ap.add_argument(
        "--opp-type",
        default="mortal0308",
        choices=("mortal0308", "epsilon760", "v71", "v72"),
        help="Fixed external opponent O (default: mortal0308).",
    )
    ap.add_argument("--opp-ckpt", default="", help="Opponent checkpoint / weights path.")
    ap.add_argument("--opp-arch", default="auto", help="Opponent preset when --opp-type v72.")
    ap.add_argument("--opp-wire-version", type=int, default=6, choices=(6, 7, 8))
    ap.add_argument(
        "--opp-prec",
        default="auto",
        choices=("auto", "fp32", "tf32", "bf16"),
        help="Opponent precision (auto -> fp32 mortal0308, tf32 epsilon760, bf16 v71/v72).",
    )
    ap.add_argument(
        "--opp-fp32",
        action="store_true",
        help="Force IEEE FP32 precision for opponent O.",
    )
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    ap.add_argument(
        "--games",
        type=int,
        default=2048,
        help="Games per arm (default: 2048; divisible by 4, divisible by 12 for exact 3-pattern balance).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=91000,
        help="Mirror-quad CRN seed matching certified 3v1 endpoints (default: 91000).",
    )
    ap.add_argument(
        "--arms",
        default="F0,F1,F2,F3",
        help="Comma-separated arms to run (default: F0,F1,F2,F3; or F1,F2 with --f0-f3-from-json).",
    )
    ap.add_argument(
        "--f0-f3-from-json",
        default="",
        help=(
            "Optional external F0/F3 endpoints: either 'f0_eval.json,f3_eval.json' (standard "
            "eval_ext JSONs or endpoint JSONs) or one prior mixed-diag JSON containing F0 and F3."
        ),
    )
    ap.add_argument(
        "--cohort-batch",
        "--batch-games",
        dest="cohort_batch",
        type=int,
        default=512,
        help="Concurrent games per ping-pong cohort (default: 512).",
    )
    ap.add_argument("--nn-buckets", default="", help="Optional comma-separated B_nn buckets.")
    ap.add_argument("--p2-buckets", default="32,128", help="Mortal Pass-2 buckets.")
    ap.add_argument(
        "--use-aivat",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Record 20-ch AIVAT on opponent seat O as a companion check (default: enabled).",
    )
    ap.add_argument(
        "--kernel-backend",
        default="tier2",
        choices=("xla", "tier15", "tier2"),
        help="Actor A/B TPU kernel backend (default: tier2).",
    )
    ap.add_argument(
        "--scoped-vmem-kib",
        type=int,
        default=98304,
        help="XLA TPU scoped VMEM limit KiB applied before JAX init (default: 98304).",
    )
    ap.add_argument("--num-threads", type=int, default=0, help="Host C++ worker threads (0=auto).")
    ap.add_argument("--max-ticks", type=int, default=0, help="Maximum ping-pong ticks (0=auto).")
    ap.add_argument(
        "--agari-certified",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Apply RC-7 AgariOrder.CERTIFIED greedy mask to Hero A & B logits.",
    )
    ap.add_argument(
        "--save-quad-vectors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save per-quad quad_ids/quad_F/quad_G vectors in --json-out for future CRN pairing.",
    )
    ap.add_argument("--json-out", default="", help="Output path for atomic diagnostic JSON.")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run CPU-only (<0.5s) verification of all estimator, quad-clustering, and CV math.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if bool(args.self_test):
        return run_self_test()
    run_mixed_f1f2_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
