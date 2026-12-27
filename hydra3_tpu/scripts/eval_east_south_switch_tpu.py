"""Report #7 §12 East/South Policy-Switch Causal Attribution (AA/AB/BA/BB) on TPU.

Separates whether the net PL120 difference `Y_BB - Y_AA` between an incumbent Actor A and a
challenger Actor B originates before South 1 (East entry distribution) or from South 1 onward
(South/West continuation decisions), plus their interaction `I_ES`, with ZERO C++ edits:

  - AA: A in East (East 1..4), A in South+ (South 1..4, West 1+)
  - AB: A in East,             B in South+
  - BA: B in East,             A in South+
  - BB: B in East,             B in South+

Switch rule (decoded directly from `prep["hero_tok_pad128_u16"]` / `prep["hero_tok_pub"]`
match row 38 in `mahcu_tpu_wire.hpp`):
  `is_south_or_later = (tok[:, 38, 1] > 0.5) | (tok[:, 38, 2] > 0.5)`
Matches ending in East stay on the East policy; matches entering South 1 switch deterministically
at the first South 1 decision across all candidate seats while external opponents stay fixed.

Implements exact Report #7 §12 + Lean Theorem #139 per-quad conservation across all 4 PL120
components (`total_pl120 == first_40 + top2_60 + avoid4_neg120`) and both directions (`1v3`,
`3v1`, and symmetric `bidirectional`):
  - `E_East  = 0.5 * ((Y_BA - Y_AA) + (Y_BB - Y_AB))`
  - `E_South = 0.5 * ((Y_AB - Y_AA) + (Y_BB - Y_BA))`
  - `I_ES    = Y_BB - Y_BA - Y_AB + Y_AA`
  - Exact identity on every quad `q`: `E_East[q] + E_South[q] == Y_BB[q] - Y_AA[q]`.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ARM_ORDER: tuple[str, ...] = ("AA", "AB", "BA", "BB")
ARM_POLICIES: dict[str, tuple[str, str]] = {
    "AA": ("A", "A"),
    "AB": ("A", "B"),
    "BA": ("B", "A"),
    "BB": ("B", "B"),
}
ARM_LABELS: dict[str, str] = {
    "AA": "A East / A South+",
    "AB": "A East / B South+",
    "BA": "B East / A South+",
    "BB": "B East / B South+",
}

COMPONENT_NAMES: tuple[str, ...] = (
    "total_pl120",
    "first_40",
    "top2_60",
    "avoid4_neg120",
)
NUM_COMPONENTS: int = len(COMPONENT_NAMES)

# Exact 4-component PL120 payoff matrix indexed by rank in {0=1st, 1=2nd, 2=3rd, 3=4th}.
# Columns: [total_pl120, first_40, top2_60, avoid4_neg120], with col0 == col1 + col2 + col3
# and zero-sum across the 4 players (`sum_r PAYOFF_BY_RANK[r, :] == 0`).
PAYOFF_BY_RANK: np.ndarray = np.array(
    [
        [90.0, 30.0, 30.0, 30.0],
        [50.0, -10.0, 30.0, 30.0],
        [-10.0, -10.0, -30.0, 30.0],
        [-130.0, -10.0, -30.0, -90.0],
    ],
    dtype=np.float64,
)

K_Z95: float = 1.9599639845400542
CONSERVATION_TOL: float = 1.0e-12

# Public token wire indices verified in `hydra3_tpu/cpp/mahcu_tpu_wire.hpp:948, 1244, 1266`:
#   const int mrow = 38;
#   const int round_wind = (round_idx / 4) % 4;
#   put(mrow, round_wind < 2 ? round_wind : 2, 1.0F);
# Col 0 = East (round_idx 0..3), Col 1 = South (round_idx 4..7), Col 2 = West+ (round_idx >= 8).
_ROW_MATCH: int = 38
_COL_MATCH_EAST: int = 0
_COL_MATCH_SOUTH: int = 1
_COL_MATCH_WEST: int = 2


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


def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
    """Bitcast uint16 BF16 wire tensor to float32 in pure NumPy."""
    a = np.asarray(arr)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return a.astype(np.float32)


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 values to IEEE round-to-nearest-even uint16 BF16 bit patterns."""
    f32 = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    u32 = f32.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    nan_bits = ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_bits, rounded)


def _extract_hero_tok_pub(prep: Mapping[str, Any]) -> np.ndarray:
    """Return the Hero public token tensor `[B_pad, 39, W]` from `prep`."""
    if "hero_tok_pad128_u16" in prep:
        return np.asarray(prep["hero_tok_pad128_u16"])
    if "hero_tok_pub" in prep:
        return np.asarray(prep["hero_tok_pub"])
    raise KeyError("prep missing both 'hero_tok_pad128_u16' and 'hero_tok_pub'")


def decode_is_south_or_later(
    tok_pub: np.ndarray,
    n_hero: int | None = None,
) -> np.ndarray:
    """Decode `is_south_or_later = (tok[:, 38, 1] > 0.5) | (tok[:, 38, 2] > 0.5)`.

    Slices ONLY `[0:n_hero, 38, 1:3]` before BF16->float32 bitcasting so per-tick overhead
    remains sub-microsecond even at `B = 1024`.
    """
    arr = np.asarray(tok_pub)
    if arr.ndim == 2:
        if arr.shape[0] <= _ROW_MATCH or arr.shape[1] <= _COL_MATCH_WEST:
            raise ValueError(f"Expected 2D tok_pub shape (>=39, >=3), got {arr.shape}")
        arr = arr[None, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"Expected 2D or 3D tok_pub array, got shape {arr.shape}")
    if arr.shape[1] <= _ROW_MATCH or arr.shape[2] <= _COL_MATCH_WEST:
        raise ValueError(f"Expected tok_pub shape (B, >=39, >=3), got {arr.shape}")

    n_rows = int(arr.shape[0]) if n_hero is None else int(n_hero)
    if n_rows < 0 or n_rows > int(arr.shape[0]):
        raise ValueError(f"n_hero={n_rows} out of bounds for tok_pub batch size {arr.shape[0]}")
    if n_rows == 0:
        return np.empty((0,), dtype=np.bool_)

    sw_raw = arr[:n_rows, _ROW_MATCH, _COL_MATCH_SOUTH : _COL_MATCH_WEST + 1]
    sw_f32 = bf16_u16_to_f32(sw_raw)
    return np.asarray((sw_f32[:, 0] > 0.5) | (sw_f32[:, 1] > 0.5), dtype=np.bool_)


def _project_events_v73_to_v72(
    ev_u32: np.ndarray, ev_lens: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project Wire-7 `[B, 96]` public events down to Wire-6 `[B, 72]` (preserving `dora0` + tail)."""
    if int(ev_u32.shape[1]) <= 72:
        return ev_u32, ev_lens
    b = int(ev_u32.shape[0])
    out_ev = np.array(ev_u32[:, :72], dtype=np.uint32, copy=True)
    el_in = np.asarray(ev_lens, dtype=np.int32)
    out_el = np.minimum(el_in, 72)
    over = np.flatnonzero(el_in > 72)
    for idx in over.tolist():
        el = int(el_in[idx])
        if 0 <= idx < b:
            out_ev[idx, 0] = ev_u32[idx, 0]
            out_ev[idx, 1:72] = ev_u32[idx, el - 71 : el]
    return out_ev, out_el


def _resolve_pool_hero_wire(wv_a: int, wv_b: int) -> int:
    """Resolve superset pool wire version supporting mixed wire-6 + wire-8 (or 6 + 7)."""
    a, b = int(wv_a), int(wv_b)
    if a == b:
        if a not in (6, 7, 8):
            raise ValueError(f"Unsupported hero wire version {a}; expected 6, 7, or 8")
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


def summarize_quad_series(values: np.ndarray) -> dict[str, Any]:
    """Compute quad-clustered mean, sample std, SE, z-score, and 95% Student-t CI."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        raise ValueError("summarize_quad_series requires at least one quad observation")
    mean = float(np.mean(arr))
    if n >= 2:
        std = float(np.std(arr, ddof=1))
        se = std / math.sqrt(float(n))
        df = float(n - 1)
        t_crit = _student_t_crit95(df)
    else:
        std = 0.0
        se = 0.0
        df = 0.0
        t_crit = K_Z95
    z_val = (mean / se) if se > 1.0e-15 else 0.0
    return {
        "n_quads": n,
        "df": _clean_zero(df),
        "mean": _clean_zero(mean),
        "std": _clean_zero(std),
        "se": _clean_zero(se),
        "z": _clean_zero(z_val),
        "ci95_lo": _clean_zero(mean - t_crit * se),
        "ci95_hi": _clean_zero(mean + t_crit * se),
    }


def summarize_bidirectional_quad_series(
    v_1v3: np.ndarray,
    v_3v1: np.ndarray,
    *,
    indep_dir_seeds: bool,
) -> dict[str, Any]:
    """Compute bidirectional quad-clustered `(mean, se, z, ci95)` matching `eval_ext_tpu.py`."""
    a1 = np.asarray(v_1v3, dtype=np.float64).reshape(-1)
    a3 = np.asarray(v_3v1, dtype=np.float64).reshape(-1)
    q1 = int(a1.size)
    q3 = int(a3.size)
    if q1 == 0 or q3 == 0:
        raise ValueError(f"Bidirectional series requires non-empty 1v3 ({q1}) and 3v1 ({q3}) quads")

    if not indep_dir_seeds:
        if q1 != q3:
            raise ValueError(
                f"Coupled bidirectional mode requires matching quad counts, got {q1} vs {q3}"
            )
        st = summarize_quad_series(0.5 * (a1 + a3))
        st["n_quads_1v3"] = q1
        st["n_quads_3v1"] = q3
        st["indep_dir_seeds"] = False
        return st

    m1 = float(np.mean(a1))
    m3 = float(np.mean(a3))
    mean_v = 0.5 * (m1 + m3)
    v1 = (float(np.var(a1, ddof=1)) / float(q1)) if q1 >= 2 else 0.0
    v3 = (float(np.var(a3, ddof=1)) / float(q3)) if q3 >= 2 else 0.0
    se_v = 0.5 * math.sqrt(max(0.0, v1 + v3))
    df1 = float(max(0, q1 - 1))
    df3 = float(max(0, q3 - 1))
    denom = ((v1 * v1) / df1 if df1 > 0.0 else 0.0) + ((v3 * v3) / df3 if df3 > 0.0 else 0.0)
    if denom > 1.0e-30:
        df_w = max(1.0, ((v1 + v3) * (v1 + v3)) / denom)
    else:
        df_w = max(1.0, df1 + df3)
    t_crit = _student_t_crit95(df_w) if (q1 >= 2 or q3 >= 2) else K_Z95
    z_v = (mean_v / se_v) if se_v > 1.0e-15 else 0.0
    return {
        "n_quads": q1 + q3,
        "n_quads_1v3": q1,
        "n_quads_3v1": q3,
        "df": _clean_zero(df_w),
        "indep_dir_seeds": True,
        "mean": _clean_zero(mean_v),
        "se": _clean_zero(se_v),
        "z": _clean_zero(z_v),
        "ci95_lo": _clean_zero(mean_v - t_crit * se_v),
        "ci95_hi": _clean_zero(mean_v + t_crit * se_v),
    }


def rank_probs_to_pl120_4comp(
    quads_p: np.ndarray,
    *,
    negate: bool = False,
    tol: float = 1.0e-9,
) -> np.ndarray:
    """Convert `[Q, 4]` quad rank probabilities to exact `[Q, 4]` PL120 component payoffs.

    Columns are `[total_pl120, first_40, top2_60, avoid4_neg120]`. When `negate=True` (used for
    `quads_3v1_p`, which records the single Opponent's rank rates), negates the 4-vector so all
    payoffs are consistently Hero-positive (`sum_p Y(rank_p) == 0` zero-sum symmetry).
    """
    p = np.asarray(quads_p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 4:
        raise ValueError(f"Expected quads_p shape (Q, 4), got {p.shape}")
    if p.shape[0] == 0:
        raise ValueError("Expected non-empty quads_p array")
    row_sums = np.sum(p, axis=1)
    max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    if max_sum_err > tol:
        raise ValueError(f"Quad rank probabilities do not sum to 1 (max err={max_sum_err:.3e})")
    if bool(np.any(p < -tol)) or bool(np.any(p > 1.0 + tol)):
        raise ValueError("Quad rank probabilities contain out-of-range entry outside [0, 1]")

    y = p @ PAYOFF_BY_RANK
    if negate:
        y = -y
    comp_err = float(np.max(np.abs(y[:, 0] - np.sum(y[:, 1:], axis=1))))
    if comp_err >= CONSERVATION_TOL:
        raise AssertionError(
            f"3-threshold PL120 identity error {comp_err:.3e} >= {CONSERVATION_TOL:.1e}"
        )
    return y


@dataclass
class ArmQuadPayoffs:
    """Collected per-quad rank rates and combat summaries for one switch arm (AA/AB/BA/BB)."""

    arm: str
    quads_1v3_p: np.ndarray
    quads_3v1_p: np.ndarray | None = None
    combat_1v3: dict[str, Any] | None = None
    combat_3v1: dict[str, Any] | None = None
    combat_all: dict[str, Any] | None = None
    eval_wall_s: float = 0.0
    games_per_sec: float = 0.0
    routing: dict[str, int] | None = None
    aivat_summary: dict[str, Any] | None = None


def _compute_direction_quad_arrays(
    y_by_arm: Mapping[str, np.ndarray],
    *,
    tol: float = CONSERVATION_TOL,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute exact Report #7 §12 + Theorem #139 per-quad arrays and assert conservation."""
    for arm in ARM_ORDER:
        if arm not in y_by_arm:
            raise ValueError(f"Missing required arm {arm!r} for East/South decomposition")
    y_aa = np.asarray(y_by_arm["AA"], dtype=np.float64)
    y_ab = np.asarray(y_by_arm["AB"], dtype=np.float64)
    y_ba = np.asarray(y_by_arm["BA"], dtype=np.float64)
    y_bb = np.asarray(y_by_arm["BB"], dtype=np.float64)
    shape0 = y_aa.shape
    if len(shape0) != 2 or shape0[1] != NUM_COMPONENTS or shape0[0] <= 0:
        raise ValueError(f"Expected Y shape (Q, {NUM_COMPONENTS}), got {shape0}")
    for arm, arr in (("AB", y_ab), ("BA", y_ba), ("BB", y_bb)):
        if arr.shape != shape0:
            raise ValueError(f"Arm {arm} shape {arr.shape} != AA shape {shape0}")

    delta = y_bb - y_aa
    east_given_south_a = y_ba - y_aa
    east_given_south_b = y_bb - y_ab
    south_given_east_a = y_ab - y_aa
    south_given_east_b = y_bb - y_ba
    e_east = 0.5 * (east_given_south_a + east_given_south_b)
    e_south = 0.5 * (south_given_east_a + south_given_east_b)
    i_es = y_bb - y_ba - y_ab + y_aa

    cons_err = float(np.max(np.abs((e_east + e_south) - delta)))
    if cons_err >= tol:
        raise AssertionError(
            f"Theorem #139 quad conservation failed: max|(E_East + E_South) - (Y_BB - Y_AA)|="
            f"{cons_err:.3e} >= {tol:.1e}"
        )

    inter_err_e = float(np.max(np.abs(i_es - (east_given_south_b - east_given_south_a))))
    inter_err_s = float(np.max(np.abs(i_es - (south_given_east_b - south_given_east_a))))
    inter_err = max(inter_err_e, inter_err_s)
    if inter_err >= tol:
        raise AssertionError(f"Interaction identity error {inter_err:.3e} >= {tol:.1e}")

    comp_err = max(
        float(np.max(np.abs(arr[:, 0] - np.sum(arr[:, 1:], axis=1))))
        for arr in (y_aa, y_ab, y_ba, y_bb, delta, e_east, e_south, i_es)
    )
    if comp_err >= tol:
        raise AssertionError(f"PL120 3-threshold additivity error {comp_err:.3e} >= {tol:.1e}")

    arrays: dict[str, np.ndarray] = {
        "Y_AA": y_aa,
        "Y_AB": y_ab,
        "Y_BA": y_ba,
        "Y_BB": y_bb,
        "delta_BB_AA": delta,
        "E_East": e_east,
        "E_South": e_south,
        "I_ES": i_es,
        "east_given_south_A": east_given_south_a,
        "east_given_south_B": east_given_south_b,
        "south_given_east_A": south_given_east_a,
        "south_given_east_B": south_given_east_b,
    }
    checks = {
        "max_abs_conservation_err": _clean_zero(cons_err),
        "max_abs_interaction_identity_err": _clean_zero(inter_err),
        "max_abs_component_sum_err": _clean_zero(comp_err),
    }
    return arrays, checks


def _summarize_direction_arrays(
    arrays: Mapping[str, np.ndarray],
    checks: Mapping[str, float],
) -> dict[str, Any]:
    """Summarize all 4 PL120 components for one direction (`1v3` or `3v1`)."""
    n_quads = int(arrays["Y_AA"].shape[0])
    by_comp: dict[str, Any] = {}
    for k, comp in enumerate(COMPONENT_NAMES):
        arm_means = {arm: summarize_quad_series(arrays[f"Y_{arm}"][:, k]) for arm in ARM_ORDER}
        delta_s = summarize_quad_series(arrays["delta_BB_AA"][:, k])
        east_s = summarize_quad_series(arrays["E_East"][:, k])
        south_s = summarize_quad_series(arrays["E_South"][:, k])
        inter_s = summarize_quad_series(arrays["I_ES"][:, k])
        d_mean = float(delta_s["mean"])
        e_mean = float(east_s["mean"])
        s_mean = float(south_s["mean"])
        by_comp[comp] = {
            "arms": arm_means,
            "delta_BB_AA": delta_s,
            "E_East": east_s,
            "E_South": south_s,
            "I_ES": inter_s,
            "conditional": {
                "east_given_south_A": summarize_quad_series(arrays["east_given_south_A"][:, k]),
                "east_given_south_B": summarize_quad_series(arrays["east_given_south_B"][:, k]),
                "south_given_east_A": summarize_quad_series(arrays["south_given_east_A"][:, k]),
                "south_given_east_B": summarize_quad_series(arrays["south_given_east_B"][:, k]),
            },
            "east_share_of_delta": _clean_zero(e_mean / d_mean) if abs(d_mean) > 1.0e-9 else None,
            "south_share_of_delta": _clean_zero(s_mean / d_mean) if abs(d_mean) > 1.0e-9 else None,
            "mean_conservation_err": _clean_zero(abs((e_mean + s_mean) - d_mean)),
        }
    return {
        "n_quads": n_quads,
        "games_per_arm": n_quads * 4,
        "conservation_checks": dict(checks),
        "components": by_comp,
    }


def _summarize_bidirectional_arrays(
    arr_1v3: Mapping[str, np.ndarray],
    arr_3v1: Mapping[str, np.ndarray],
    *,
    indep_dir_seeds: bool,
    tol: float = CONSERVATION_TOL,
) -> dict[str, Any]:
    """Combine `1v3` and `3v1` per-quad arrays into exact symmetric bidirectional stats."""
    q1 = int(arr_1v3["Y_AA"].shape[0])
    q3 = int(arr_3v1["Y_AA"].shape[0])
    if (not indep_dir_seeds) and q1 != q3:
        raise ValueError(f"Coupled bidirectional mode requires q1 == q3, got {q1} vs {q3}")

    max_bidir_cons_err = 0.0
    if q1 == q3:
        net_delta = 0.5 * (arr_1v3["delta_BB_AA"] + arr_3v1["delta_BB_AA"])
        net_east = 0.5 * (arr_1v3["E_East"] + arr_3v1["E_East"])
        net_south = 0.5 * (arr_1v3["E_South"] + arr_3v1["E_South"])
        max_bidir_cons_err = float(np.max(np.abs((net_east + net_south) - net_delta)))
        if max_bidir_cons_err >= tol:
            raise AssertionError(
                f"Bidirectional quad conservation error {max_bidir_cons_err:.3e} >= {tol:.1e}"
            )

    by_comp: dict[str, Any] = {}
    max_mean_cons_err = 0.0
    for k, comp in enumerate(COMPONENT_NAMES):
        arm_means = {
            arm: summarize_bidirectional_quad_series(
                arr_1v3[f"Y_{arm}"][:, k],
                arr_3v1[f"Y_{arm}"][:, k],
                indep_dir_seeds=indep_dir_seeds,
            )
            for arm in ARM_ORDER
        }
        delta_s = summarize_bidirectional_quad_series(
            arr_1v3["delta_BB_AA"][:, k],
            arr_3v1["delta_BB_AA"][:, k],
            indep_dir_seeds=indep_dir_seeds,
        )
        east_s = summarize_bidirectional_quad_series(
            arr_1v3["E_East"][:, k],
            arr_3v1["E_East"][:, k],
            indep_dir_seeds=indep_dir_seeds,
        )
        south_s = summarize_bidirectional_quad_series(
            arr_1v3["E_South"][:, k],
            arr_3v1["E_South"][:, k],
            indep_dir_seeds=indep_dir_seeds,
        )
        inter_s = summarize_bidirectional_quad_series(
            arr_1v3["I_ES"][:, k],
            arr_3v1["I_ES"][:, k],
            indep_dir_seeds=indep_dir_seeds,
        )
        cond_s = {
            name: summarize_bidirectional_quad_series(
                arr_1v3[name][:, k],
                arr_3v1[name][:, k],
                indep_dir_seeds=indep_dir_seeds,
            )
            for name in (
                "east_given_south_A",
                "east_given_south_B",
                "south_given_east_A",
                "south_given_east_B",
            )
        }
        d_mean = float(delta_s["mean"])
        e_mean = float(east_s["mean"])
        s_mean = float(south_s["mean"])
        m_err = abs((e_mean + s_mean) - d_mean)
        max_mean_cons_err = max(max_mean_cons_err, m_err)
        if m_err >= tol:
            raise AssertionError(
                f"Bidirectional mean conservation failed on {comp}: {m_err:.3e} >= {tol:.1e}"
            )
        by_comp[comp] = {
            "arms": arm_means,
            "delta_BB_AA": delta_s,
            "E_East": east_s,
            "E_South": south_s,
            "I_ES": inter_s,
            "conditional": cond_s,
            "east_share_of_delta": _clean_zero(e_mean / d_mean) if abs(d_mean) > 1.0e-9 else None,
            "south_share_of_delta": _clean_zero(s_mean / d_mean) if abs(d_mean) > 1.0e-9 else None,
            "mean_conservation_err": _clean_zero(m_err),
        }

    return {
        "n_quads": q1 + q3 if indep_dir_seeds else q1,
        "n_quads_1v3": q1,
        "n_quads_3v1": q3,
        "games_per_arm": (q1 + q3) * 4,
        "indep_dir_seeds": bool(indep_dir_seeds),
        "conservation_checks": {
            "max_abs_conservation_err": _clean_zero(max(max_bidir_cons_err, max_mean_cons_err)),
            "max_abs_mean_conservation_err": _clean_zero(max_mean_cons_err),
        },
        "components": by_comp,
    }


def extract_combat_focus(combat_dict: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract Report #7 focused combat telemetry (`dealin_rate`, `b1`, `b2`, `b5`)."""
    if not isinstance(combat_dict, Mapping):
        return None
    buckets = combat_dict.get("avoid4_buckets")
    b_map = buckets if isinstance(buckets, Mapping) else {}
    b1_raw = b_map.get("b1_entry_4th")
    b2_raw = b_map.get("b2_oorasu_escape")
    b5_raw = b_map.get("b5_dealin_rank_impact")
    b1 = dict(b1_raw) if isinstance(b1_raw, Mapping) else {}
    b2 = dict(b2_raw) if isinstance(b2_raw, Mapping) else {}
    b5 = dict(b5_raw) if isinstance(b5_raw, Mapping) else {}
    return {
        "kyokus": int(combat_dict.get("kyokus", 0)),
        "wins": int(combat_dict.get("wins", 0)),
        "dealins": int(combat_dict.get("dealins", 0)),
        "win_rate": _clean_zero(float(combat_dict.get("win_rate", 0.0))),
        "dealin_rate": _clean_zero(float(combat_dict.get("dealin_rate", 0.0))),
        "riichi_rate": _clean_zero(float(combat_dict.get("riichi_rate", 0.0))),
        "call_rate": _clean_zero(float(combat_dict.get("call_rate", 0.0))),
        "b1_entry_4th": b1,
        "b2_oorasu_escape": b2,
        "b5_dealin_rank_impact": b5,
    }


def _scalar_factorial_switch(
    v_aa: float,
    v_ab: float,
    v_ba: float,
    v_bb: float,
    *,
    tol: float = CONSERVATION_TOL,
) -> dict[str, float]:
    delta = v_bb - v_aa
    e_east = 0.5 * ((v_ba - v_aa) + (v_bb - v_ab))
    e_south = 0.5 * ((v_ab - v_aa) + (v_bb - v_ba))
    i_es = v_bb - v_ba - v_ab + v_aa
    err = abs((e_east + e_south) - delta)
    if err >= tol:
        raise AssertionError(f"Scalar East/South conservation failed: err={err:.3e} >= {tol:.1e}")
    return {
        "AA": _clean_zero(v_aa),
        "AB": _clean_zero(v_ab),
        "BA": _clean_zero(v_ba),
        "BB": _clean_zero(v_bb),
        "delta_BB_AA": _clean_zero(delta),
        "E_East": _clean_zero(e_east),
        "E_South": _clean_zero(e_south),
        "I_ES": _clean_zero(i_es),
    }


def compute_combat_switch_attribution(
    combat_by_arm: Mapping[str, Mapping[str, Any] | None],
    *,
    tol: float = CONSERVATION_TOL,
) -> dict[str, Any] | None:
    """Summarize `dealin_rate`, `b1_entry_4th`, `b2_oorasu_escape`, `b5_dealin_rank_impact`."""
    focused: dict[str, dict[str, Any]] = {}
    for arm in ARM_ORDER:
        f_arm = extract_combat_focus(combat_by_arm.get(arm))
        if f_arm is None:
            return None
        focused[arm] = f_arm

    def _get_nested(arm: str, section: str | None, key: str) -> float:
        src: Mapping[str, Any] = focused[arm] if section is None else focused[arm][section]
        return float(src.get(key, 0.0))

    metric_specs: tuple[tuple[str, str | None, str], ...] = (
        ("dealin_rate", None, "dealin_rate"),
        ("win_rate", None, "win_rate"),
        ("b1_s1_2nd_to_4th_rate", "b1_entry_4th", "s1_2nd_to_4th_rate"),
        ("b1_s1_3rd_to_4th_rate", "b1_entry_4th", "s1_3rd_to_4th_rate"),
        ("b1_s1_2nd3rd_to_4th_rate", "b1_entry_4th", "s1_2nd3rd_to_4th_rate"),
        ("b1_s4_2nd3rd_to_4th_rate", "b1_entry_4th", "s4_2nd3rd_to_4th_rate"),
        ("b2_s4_4th_escape_rate", "b2_oorasu_escape", "s4_4th_escape_rate"),
        ("b2_cert_bottom_win_share", "b2_oorasu_escape", "cert_bottom_win_share"),
        ("b5_dealin_rank_drop_share", "b5_dealin_rank_impact", "dealin_rank_drop_share"),
        ("b5_dealin_drop_to_4th_share", "b5_dealin_rank_impact", "dealin_drop_to_4th_share"),
        ("b5_dealin_rank_drop_per_kyoku", "b5_dealin_rank_impact", "dealin_rank_drop_per_kyoku"),
        (
            "b5_dealin_drop_to_4th_per_kyoku",
            "b5_dealin_rank_impact",
            "dealin_drop_to_4th_per_kyoku",
        ),
    )
    factorial: dict[str, dict[str, float]] = {}
    for m_name, sec, key in metric_specs:
        factorial[m_name] = _scalar_factorial_switch(
            _get_nested("AA", sec, key),
            _get_nested("AB", sec, key),
            _get_nested("BA", sec, key),
            _get_nested("BB", sec, key),
            tol=tol,
        )

    # Report #7 §2.1 symmetric frequency-severity decomposition (BB vs AA):
    #   d_BB * r_BB - d_AA * r_AA = (d_BB - d_AA) * (r_BB + r_AA)/2 + (r_BB - r_AA) * (d_BB + d_AA)/2
    d0 = _get_nested("AA", None, "dealin_rate")
    d1 = _get_nested("BB", None, "dealin_rate")
    r0 = _get_nested("AA", "b5_dealin_rank_impact", "dealin_rank_drop_share")
    r1 = _get_nested("BB", "b5_dealin_rank_impact", "dealin_rank_drop_share")
    dr_diff = d1 * r1 - d0 * r0
    exposure = (d1 - d0) * 0.5 * (r1 + r0)
    severity = (r1 - r0) * 0.5 * (d1 + d0)
    fs_err = abs((exposure + severity) - dr_diff)
    if fs_err >= tol:
        raise AssertionError(f"Report #7 §2.1 frequency-severity identity error {fs_err:.3e}")

    return {
        "arms": focused,
        "factorial": factorial,
        "b5_freq_severity_BB_vs_AA": {
            "delta_rank_drop_per_kyoku": _clean_zero(dr_diff),
            "exposure_component": _clean_zero(exposure),
            "severity_component": _clean_zero(severity),
            "identity_abs_err": _clean_zero(fs_err),
        },
    }


def _classify_phase_driver(e_east: float, e_south: float, delta: float) -> str:
    if abs(delta) < 1.0e-9:
        return "NEGLIGIBLE_DELTA"
    if (e_east > 0.0 and e_south < 0.0) or (e_east < 0.0 and e_south > 0.0):
        return "OPPOSING_PHASES"
    east_frac = abs(e_east) / max(abs(e_east) + abs(e_south), 1.0e-15)
    if east_frac >= 0.65:
        return "EAST_DOMINANT"
    if east_frac <= 0.35:
        return "SOUTH_DOMINANT"
    return "BALANCED_BOTH"


def compute_east_south_attribution(
    arms: Mapping[str, ArmQuadPayoffs],
    *,
    bidirectional: bool,
    indep_dir_seeds: bool,
    tol: float = CONSERVATION_TOL,
) -> dict[str, Any]:
    """Compute full Report #7 §12 + Theorem #139 attribution across all 4 PL120 components."""
    missing = [a for a in ARM_ORDER if a not in arms]
    if missing:
        return {"complete": False, "missing_arms": missing}

    y1_by_arm = {
        arm: rank_probs_to_pl120_4comp(arms[arm].quads_1v3_p, negate=False) for arm in ARM_ORDER
    }
    arr_1v3, checks_1v3 = _compute_direction_quad_arrays(y1_by_arm, tol=tol)
    sum_1v3 = _summarize_direction_arrays(arr_1v3, checks_1v3)

    sum_3v1: dict[str, Any] | None = None
    sum_bidir: dict[str, Any] | None = None
    max_cons_all = float(checks_1v3["max_abs_conservation_err"])
    max_comp_all = float(checks_1v3["max_abs_component_sum_err"])
    max_inter_all = float(checks_1v3["max_abs_interaction_identity_err"])

    if bidirectional:
        y3_by_arm: dict[str, np.ndarray] = {}
        for arm in ARM_ORDER:
            q3_p = arms[arm].quads_3v1_p
            if q3_p is None:
                raise ValueError(f"Arm {arm} missing quads_3v1_p while bidirectional=True")
            y3_by_arm[arm] = rank_probs_to_pl120_4comp(q3_p, negate=True)
        arr_3v1, checks_3v1 = _compute_direction_quad_arrays(y3_by_arm, tol=tol)
        sum_3v1 = _summarize_direction_arrays(arr_3v1, checks_3v1)
        sum_bidir = _summarize_bidirectional_arrays(
            arr_1v3,
            arr_3v1,
            indep_dir_seeds=indep_dir_seeds,
            tol=tol,
        )
        max_cons_all = max(
            max_cons_all,
            float(checks_3v1["max_abs_conservation_err"]),
            float(sum_bidir["conservation_checks"]["max_abs_conservation_err"]),
        )
        max_comp_all = max(max_comp_all, float(checks_3v1["max_abs_component_sum_err"]))
        max_inter_all = max(max_inter_all, float(checks_3v1["max_abs_interaction_identity_err"]))

    primary = sum_bidir if (bidirectional and sum_bidir is not None) else sum_1v3
    tot_blk = primary["components"]["total_pl120"]
    a4_blk = primary["components"]["avoid4_neg120"]
    primary_driver_total = _classify_phase_driver(
        float(tot_blk["E_East"]["mean"]),
        float(tot_blk["E_South"]["mean"]),
        float(tot_blk["delta_BB_AA"]["mean"]),
    )
    primary_driver_avoid4 = _classify_phase_driver(
        float(a4_blk["E_East"]["mean"]),
        float(a4_blk["E_South"]["mean"]),
        float(a4_blk["delta_BB_AA"]["mean"]),
    )

    combat_out: dict[str, Any] = {}
    c1 = compute_combat_switch_attribution(
        {arm: arms[arm].combat_1v3 for arm in ARM_ORDER}, tol=tol
    )
    if c1 is not None:
        combat_out["dir_1v3"] = c1
    if bidirectional:
        c3 = compute_combat_switch_attribution(
            {arm: arms[arm].combat_3v1 for arm in ARM_ORDER}, tol=tol
        )
        if c3 is not None:
            combat_out["dir_3v1"] = c3
        call = compute_combat_switch_attribution(
            {arm: arms[arm].combat_all for arm in ARM_ORDER}, tol=tol
        )
        if call is not None:
            combat_out["pooled_all"] = call

    out: dict[str, Any] = {
        "complete": True,
        "bidirectional": bool(bidirectional),
        "indep_dir_seeds": bool(indep_dir_seeds),
        "conservation_checks": {
            "all_passed": True,
            "tol": float(tol),
            "max_abs_conservation_err": _clean_zero(max_cons_all),
            "max_abs_interaction_identity_err": _clean_zero(max_inter_all),
            "max_abs_component_sum_err": _clean_zero(max_comp_all),
        },
        "primary": primary,
        "by_direction": {
            "dir_1v3": sum_1v3,
            **({"dir_3v1": sum_3v1} if sum_3v1 is not None else {}),
        },
        "combat_by_direction": combat_out,
        "diagnosis": {
            "total_pl120_driver": primary_driver_total,
            "avoid4_neg120_driver": primary_driver_avoid4,
            "total_interaction_significant_95": bool(abs(float(tot_blk["I_ES"]["z"])) >= K_Z95),
            "avoid4_interaction_significant_95": bool(abs(float(a4_blk["I_ES"]["z"])) >= K_Z95),
        },
    }
    return out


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


def _pick_bucket_local(n_items: int, buckets: Sequence[int]) -> int:
    n_i = int(n_items)
    for b in buckets:
        bi = int(b)
        if n_i <= bi:
            return bi
    return int(buckets[-1])


@dataclass
class _LoadedActor:
    name: str
    ckpt_path: str
    cfg: Any
    inf: Any
    jit_fn: Callable[..., Any]
    params_raw: Any


class EastSouthSwitchSelector:
    """Zero-C++-edit Hero action selector switching Actor A / Actor B at South 1 entry.

    Supports mixed wire versions (e.g. wire-6 Actor A + wire-8 Actor B, or both wire-6) via
    separate compiled `hero_a_jit` and `hero_b_jit`, with a zero-copy fast path on pure `AA`
    and `BB` (and on any all-East or all-South+ tick of `AB`/`BA`), plus full `evaluate_ext_tpu`
    tail-merge support via `select_merged_cohort_actions`.
    """

    def __init__(
        self,
        actor_a: _LoadedActor,
        actor_b: _LoadedActor,
        buckets: tuple[int, ...],
        sharding: Any,
        *,
        is_cpu: bool,
        arm: str = "AA",
        use_jax: bool = True,
    ) -> None:
        self.actor_a = actor_a
        self.actor_b = actor_b
        self.hero_a_jit = actor_a.jit_fn
        self.hero_b_jit = actor_b.jit_fn
        self.buckets = tuple(int(b) for b in buckets)
        self.sharding = sharding
        self.is_cpu = bool(is_cpu)
        self.use_jax = bool(use_jax)
        self.arm: str = "AA"
        self.east_policy: str = "A"
        self.south_policy: str = "A"
        self.calls: int = 0
        self.fast_path_calls: int = 0
        self.split_calls: int = 0
        self.slots_east: int = 0
        self.slots_south: int = 0
        self.slots_a: int = 0
        self.slots_b: int = 0
        self.set_arm(arm)

    def set_arm(self, arm: str) -> None:
        arm_u = str(arm).strip().upper()
        if arm_u not in ARM_POLICIES:
            raise ValueError(f"Unsupported arm={arm!r}; expected one of {ARM_ORDER}")
        self.arm = arm_u
        self.east_policy, self.south_policy = ARM_POLICIES[arm_u]
        self.reset_counters()

    def reset_counters(self) -> None:
        self.calls = 0
        self.fast_path_calls = 0
        self.split_calls = 0
        self.slots_east = 0
        self.slots_south = 0
        self.slots_a = 0
        self.slots_b = 0

    def counters(self) -> dict[str, int]:
        return {
            "calls": int(self.calls),
            "fast_path_calls": int(self.fast_path_calls),
            "split_calls": int(self.split_calls),
            "slots_east": int(self.slots_east),
            "slots_south": int(self.slots_south),
            "slots_a": int(self.slots_a),
            "slots_b": int(self.slots_b),
        }

    def warmup(self, *, warm_a: bool = True, warm_b: bool = True) -> None:
        if not self.use_jax:
            return
        import jax
        from hydra3_tpu.config import CAND_FEAT_COLS_V73, TOK_EXT_COLS_V73

        warmed_jits: set[int] = set()
        for actor, do_warm in ((self.actor_a, warm_a), (self.actor_b, warm_b)):
            if (not do_warm) or (id(actor.jit_fn) in warmed_jits):
                continue
            max_ev = int(actor.cfg.max_events)
            for bi in self.buckets:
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
            warmed_jits.add(id(actor.jit_fn))

    def _pack_single_prep(
        self,
        prep: Mapping[str, Any],
        actor: _LoadedActor,
        idx: np.ndarray | None,
        n_hero: int,
        b_pad: int,
    ) -> tuple[tuple[np.ndarray, ...], bool]:
        """Pack selected Hero slots for `actor`, using zero-copy when all slots match `b_pad`."""
        max_ev = int(actor.cfg.max_events)
        tok_src = _extract_hero_tok_pub(prep)
        ev_src = np.asarray(prep["hero_events_u32"])
        el_src = np.asarray(prep["hero_event_lens"])
        desc_src = np.asarray(prep["hero_desc_bk"])
        lc_src = np.asarray(prep["hero_legal_counts"])

        all_selected = idx is None or int(idx.size) == n_hero
        if (
            (not self.is_cpu)
            and all_selected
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
            return out_fast, True

        if idx is None:
            sel_idx = np.arange(n_hero, dtype=np.int64)
            n_sel = n_hero
        else:
            sel_idx = idx
            n_sel = int(idx.size)

        ev_sel = ev_src[sel_idx]
        el_sel = el_src[sel_idx]
        if int(ev_sel.shape[1]) > max_ev:
            ev_sel, el_sel = _project_events_v73_to_v72(ev_sel, el_sel)

        tok_buf = np.zeros((b_pad, 39, 128), dtype=tok_src.dtype)
        tok_buf[:n_sel] = tok_src[sel_idx]

        ev_buf = np.zeros((b_pad, max_ev), dtype=np.uint32)
        ev_buf[:n_sel] = ev_sel[:, :max_ev]

        el_buf = np.zeros((b_pad,), dtype=np.int32)
        el_buf[:n_sel] = el_sel

        desc_buf = np.full((b_pad, 32, 16), -1, dtype=np.int8)
        desc_buf[:n_sel] = desc_src[sel_idx]

        lc_buf = np.ones((b_pad,), dtype=np.int32)
        lc_buf[:n_sel] = lc_src[sel_idx]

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
            ext_buf[:n_sel] = ext_src[sel_idx]
            host_args = host_args + (ext_buf.reshape(-1),)
            if actor.cfg.has_cand_feat:
                if "hero_cand_feat_u16" not in prep:
                    raise RuntimeError(
                        f"Actor {actor.name} (wire={actor.cfg.wire_version}) requires hero_cand_feat_u16"
                    )
                cf_src = np.asarray(prep["hero_cand_feat_u16"])
                cf_buf = np.zeros((b_pad, *cf_src.shape[1:]), dtype=np.uint16)
                cf_buf[:n_sel] = cf_src[sel_idx]
                host_args = host_args + (cf_buf.reshape(-1),)
        return host_args, False

    def _pack_multi_preps(
        self,
        items: Sequence[tuple[Mapping[str, Any], np.ndarray]],
        actor: _LoadedActor,
        total_sel: int,
        b_pad: int,
    ) -> tuple[np.ndarray, ...]:
        max_ev = int(actor.cfg.max_events)
        first_tok = _extract_hero_tok_pub(items[0][0])
        tok_buf = np.zeros((b_pad, 39, 128), dtype=first_tok.dtype)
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
            tok_buf[cur:nxt] = _extract_hero_tok_pub(prep)[idx]
            ev_sel = np.asarray(prep["hero_events_u32"])[idx]
            el_sel = np.asarray(prep["hero_event_lens"])[idx]
            if int(ev_sel.shape[1]) > max_ev:
                ev_sel, el_sel = _project_events_v73_to_v72(ev_sel, el_sel)
            ev_buf[cur:nxt] = ev_sel[:, :max_ev]
            el_buf[cur:nxt] = el_sel
            desc_buf[cur:nxt] = np.asarray(prep["hero_desc_bk"])[idx]
            lc_buf[cur:nxt] = np.asarray(prep["hero_legal_counts"])[idx]
            if ext_buf is not None:
                ext_buf[cur:nxt] = np.asarray(prep["hero_tok_ext_u16"])[idx]
            if cf_buf is not None:
                cf_buf[cur:nxt] = np.asarray(prep["hero_cand_feat_u16"])[idx]
            cur = nxt
        if cur != total_sel:
            raise AssertionError(f"Merged pack count mismatch: {cur} != {total_sel}")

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

    def _run_actor(self, actor: _LoadedActor, host_args: tuple[np.ndarray, ...]) -> Any:
        if not self.use_jax:
            return actor.jit_fn(actor.inf, *host_args)
        import jax

        dev_args = jax.device_put(host_args, self.sharding)
        return actor.jit_fn(actor.inf, *dev_args)

    def _get_pair(self, out_a: Any, out_b: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not self.use_jax:
            ra = np.asarray(out_a, dtype=np.int32) if out_a is not None else None
            rb = np.asarray(out_b, dtype=np.int32) if out_b is not None else None
            return ra, rb
        import jax

        if out_a is not None and out_b is not None:
            raw_a, raw_b = jax.device_get((out_a, out_b))
            return np.asarray(raw_a, dtype=np.int32), np.asarray(raw_b, dtype=np.int32)
        if out_a is not None:
            return np.asarray(jax.device_get(out_a), dtype=np.int32), None
        if out_b is not None:
            return None, np.asarray(jax.device_get(out_b), dtype=np.int32)
        return None, None

    def _split_indices_for_prep(
        self, prep: Mapping[str, Any], n_hero: int
    ) -> tuple[np.ndarray | None, np.ndarray | None, int, int]:
        """Return `(idx_a, idx_b, n_east, n_south)` where `None` signals all-slots fast path."""
        is_south = decode_is_south_or_later(_extract_hero_tok_pub(prep), n_hero)
        n_south = int(np.count_nonzero(is_south))
        n_east = n_hero - n_south
        if self.east_policy == "A" and self.south_policy == "A":
            return None, np.empty((0,), dtype=np.int64), n_east, n_south
        if self.east_policy == "B" and self.south_policy == "B":
            return np.empty((0,), dtype=np.int64), None, n_east, n_south
        if self.east_policy == "A" and self.south_policy == "B":
            if n_south == 0:
                return None, np.empty((0,), dtype=np.int64), n_east, n_south
            if n_east == 0:
                return np.empty((0,), dtype=np.int64), None, n_east, n_south
            return np.flatnonzero(~is_south), np.flatnonzero(is_south), n_east, n_south
        # BA: East -> B, South+ -> A
        if n_south == 0:
            return np.empty((0,), dtype=np.int64), None, n_east, n_south
        if n_east == 0:
            return None, np.empty((0,), dtype=np.int64), n_east, n_south
        return np.flatnonzero(is_south), np.flatnonzero(~is_south), n_east, n_south

    def __call__(self, _cohort_idx: int, prep: Mapping[str, Any]) -> np.ndarray:
        n_hero = int(prep.get("n_hero", 0))
        if n_hero <= 0:
            return np.empty((0,), dtype=np.int32)

        idx_a, idx_b, n_east, n_south = self._split_indices_for_prep(prep, n_hero)
        n_a = n_hero if idx_a is None else int(idx_a.size)
        n_b = n_hero if idx_b is None else int(idx_b.size)
        self.calls += 1
        self.slots_east += n_east
        self.slots_south += n_south
        self.slots_a += n_a
        self.slots_b += n_b

        if n_b == 0:
            b_a = _pick_bucket_local(n_hero, self.buckets)
            args_a, used_zc = self._pack_single_prep(prep, self.actor_a, None, n_hero, b_a)
            if used_zc:
                self.fast_path_calls += 1
            out_a_d = self._run_actor(self.actor_a, args_a)
            raw_a, _ = self._get_pair(out_a_d, None)
            assert raw_a is not None
            return np.ascontiguousarray(raw_a[:n_hero], dtype=np.int32)

        if n_a == 0:
            b_b = _pick_bucket_local(n_hero, self.buckets)
            args_b, used_zc = self._pack_single_prep(prep, self.actor_b, None, n_hero, b_b)
            if used_zc:
                self.fast_path_calls += 1
            out_b_d = self._run_actor(self.actor_b, args_b)
            _, raw_b = self._get_pair(None, out_b_d)
            assert raw_b is not None
            return np.ascontiguousarray(raw_b[:n_hero], dtype=np.int32)

        assert idx_a is not None and idx_b is not None
        self.split_calls += 1
        b_a = _pick_bucket_local(n_a, self.buckets)
        b_b = _pick_bucket_local(n_b, self.buckets)
        args_a, _ = self._pack_single_prep(prep, self.actor_a, idx_a, n_hero, b_a)
        args_b, _ = self._pack_single_prep(prep, self.actor_b, idx_b, n_hero, b_b)
        out_a_d = self._run_actor(self.actor_a, args_a)
        out_b_d = self._run_actor(self.actor_b, args_b)
        raw_a, raw_b = self._get_pair(out_a_d, out_b_d)
        assert raw_a is not None and raw_b is not None
        actions = np.empty((n_hero,), dtype=np.int32)
        actions[idx_a] = raw_a[:n_a]
        actions[idx_b] = raw_b[:n_b]
        return actions

    def select_merged_cohort_actions(
        self, cohort_preps: Sequence[tuple[int, Mapping[str, Any]]]
    ) -> list[np.ndarray]:
        """Tail-merge fast path combining A-slots and B-slots across cohorts into one D2H."""
        per_cohort_meta: list[tuple[int, np.ndarray, np.ndarray]] = []
        a_items: list[tuple[Mapping[str, Any], np.ndarray]] = []
        b_items: list[tuple[Mapping[str, Any], np.ndarray]] = []
        tot_a = 0
        tot_b = 0
        tot_east = 0
        tot_south = 0
        empty_i = np.empty((0,), dtype=np.int64)

        for _c_idx, prep in cohort_preps:
            n_h = int(prep.get("n_hero", 0))
            if n_h <= 0:
                per_cohort_meta.append((0, empty_i, empty_i))
                continue
            idx_a_opt, idx_b_opt, n_east, n_south = self._split_indices_for_prep(prep, n_h)
            tot_east += n_east
            tot_south += n_south
            idx_a = np.arange(n_h, dtype=np.int64) if idx_a_opt is None else idx_a_opt
            idx_b = np.arange(n_h, dtype=np.int64) if idx_b_opt is None else idx_b_opt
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
        self.slots_east += tot_east
        self.slots_south += tot_south
        self.slots_a += tot_a
        self.slots_b += tot_b
        if tot_a > 0 and tot_b > 0:
            self.split_calls += 1
        elif tot_a > 0 or tot_b > 0:
            self.fast_path_calls += 1

        out_a_d: Any = None
        out_b_d: Any = None
        if tot_a > 0:
            b_a = _pick_bucket_local(tot_a, self.buckets)
            args_a = self._pack_multi_preps(a_items, self.actor_a, tot_a, b_a)
            out_a_d = self._run_actor(self.actor_a, args_a)
        if tot_b > 0:
            b_b = _pick_bucket_local(tot_b, self.buckets)
            args_b = self._pack_multi_preps(b_items, self.actor_b, tot_b, b_b)
            out_b_d = self._run_actor(self.actor_b, args_b)

        out_a_np, out_b_np = self._get_pair(out_a_d, out_b_d)

        results: list[np.ndarray] = []
        off_a = 0
        off_b = 0
        for n_h, idx_a, idx_b in per_cohort_meta:
            if n_h == 0:
                results.append(np.empty((0,), dtype=np.int32))
                continue
            na_i = int(idx_a.size)
            nb_i = int(idx_b.size)
            if nb_i == 0:
                assert out_a_np is not None
                results.append(np.ascontiguousarray(out_a_np[off_a : off_a + na_i], dtype=np.int32))
                off_a += na_i
            elif na_i == 0:
                assert out_b_np is not None
                results.append(np.ascontiguousarray(out_b_np[off_b : off_b + nb_i], dtype=np.int32))
                off_b += nb_i
            else:
                assert out_a_np is not None and out_b_np is not None
                act = np.empty((n_h,), dtype=np.int32)
                act[idx_a] = out_a_np[off_a : off_a + na_i]
                act[idx_b] = out_b_np[off_b : off_b + nb_i]
                off_a += na_i
                off_b += nb_i
                results.append(act)
        return results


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

    tpu_pkg_root = Path(__file__).resolve().parents[1]
    if str(tpu_pkg_root) not in sys.path:
        sys.path.insert(0, str(tpu_pkg_root))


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
    reuse_jit_from: _LoadedActor | None = None,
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
    if (
        reuse_jit_from is not None
        and reuse_jit_from.cfg == cfg
        and bool(reuse_jit_from.cfg.directed_graph_bias) == bool(cfg.directed_graph_bias)
    ):
        jit_fn = reuse_jit_from.jit_fn
    else:
        jit_fn = _make_v72_greedy_jit(cfg, rkops, apply_agari_certified=apply_agari_certified)
    return _LoadedActor(
        name=name,
        ckpt_path=ckpt_path,
        cfg=cfg,
        inf=inf,
        jit_fn=jit_fn,
        params_raw=params_raw,
    )


def _parse_buckets(raw: str) -> tuple[int, ...]:
    s = raw.strip()
    if not s:
        return ()
    return tuple(int(tok.strip()) for tok in s.split(",") if tok.strip())


def _parse_arms(raw: str) -> tuple[str, ...]:
    tokens = [tok.strip().upper() for tok in str(raw).split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--arms must name at least one arm from AA,AB,BA,BB")
    seen: list[str] = []
    for tok in tokens:
        if tok not in ARM_POLICIES:
            raise ValueError(f"Unsupported arm={tok!r} in --arms; valid={ARM_ORDER}")
        if tok not in seen:
            seen.append(tok)
    return tuple(seen)


_EPS_BUCKET2_SHAPE: tuple[int, int, int] = (112, 96, 48)
_EPS_ALL_SHAPES: tuple[tuple[int, int, int], ...] = (
    (32, 48, 48),
    (64, 64, 48),
    (112, 96, 48),
)


def _configure_epsilon_pool(eval_pool: Any, opp_adapter: Any) -> bool:
    """Configure Epsilon-760 `ExtEvalPool` flags and pin Bucket-2 `(112, 96, 48)` before the 4-arm loop."""
    if hasattr(eval_pool, "epsilon_rel_attr"):
        eval_pool.epsilon_rel_attr = True
    if hasattr(eval_pool, "epsilon_2d_pack"):
        eval_pool.epsilon_2d_pack = bool(getattr(opp_adapter, "use_pallas", False))
    if hasattr(eval_pool, "epsilon_force_max_bucket"):
        eval_pool.epsilon_force_max_bucket = True
    return bool(getattr(eval_pool, "epsilon_force_max_bucket", False))


def _build_epsilon_warmup_batch(
    bsz: int,
    ev_m: int,
    tr_m: int,
    act_m: int,
    *,
    rel_attr_only: bool,
) -> dict[str, np.ndarray]:
    """Build a synthetic 18-key Epsilon-760 batch matching C++ `eps_batch_buf_to_dict`."""
    bi = int(bsz)
    ev = int(ev_m)
    tr = int(tr_m)
    act = int(act_m)
    s_len = 39 + ev
    wb: dict[str, np.ndarray] = {
        "round_cat": np.zeros((bi, 21), dtype=np.int32),
        "round_scalar": np.zeros((bi, 1), dtype=np.float32),
        "seat_cat": np.zeros((bi, 4, 21), dtype=np.int32),
        "seat_scalar": np.zeros((bi, 4, 2), dtype=np.float32),
        "tile_cat": np.zeros((bi, 34, 18), dtype=np.int32),
        "event_cat": np.zeros((bi, ev, 12), dtype=np.int32),
        "event_scalar": np.zeros((bi, ev, 1), dtype=np.float32),
        "n_events": np.full((bi,), ev, dtype=np.int32),
        "trans_cat": np.zeros((bi, tr, 18), dtype=np.int32),
        "trans_scalar": np.zeros((bi, tr, 6), dtype=np.float32),
        "trans_code": np.zeros((bi, tr, 39), dtype=np.int32),
        "discard_exact": np.zeros((bi, tr, 8), dtype=np.float32),
        "n_trans": np.zeros((bi,), dtype=np.int32),
        "action_col": np.zeros((bi, act, 6), dtype=np.int32),
        "action_exact": np.zeros((bi, act, 10), dtype=np.float32),
        "prior": np.zeros((bi, act), dtype=np.float32),
        "n_actions": np.full((bi,), min(act, 14), dtype=np.int32),
    }
    if rel_attr_only:
        rel_attr = np.zeros((bi, s_len, 9), dtype=np.int16)
        rel_attr[:, 0, 2] = ev + 1
        wb["rel_attr"] = rel_attr
    else:
        wb["rel_codes"] = np.zeros((bi, s_len, s_len, 2), dtype=np.int16)
    return wb


def _warmup_epsilon_once(
    eval_pool: Any,
    opp_adapter: Any,
    buckets: Sequence[int],
    *,
    is_cpu: bool = False,
    pack_2d_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    pack_flat_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> int:
    """Warm up Epsilon-760 Bucket-2 `(112, 96, 48)` across `buckets` strictly once before Arm 1.

    `evaluate_ext_tpu(..., opp_adapter_override=opp_adapter)` skips its internal Epsilon warmup
    path, so warming once up front avoids cold mid-eval XLA/Pallas compilations on Arm 1 while
    never re-running warmup on Arms 2-4.
    """
    if is_cpu or bool(getattr(opp_adapter, "_eps_bucket2_warmed", False)):
        return 0
    force_max_b = _configure_epsilon_pool(eval_pool, opp_adapter)
    rel_attr_only = bool(getattr(eval_pool, "epsilon_rel_attr", True))
    use_2d = (
        rel_attr_only
        and bool(getattr(eval_pool, "epsilon_2d_pack", False))
        and (getattr(opp_adapter, "eps_jit_2d", None) is not None)
    )
    use_flat = (not use_2d) and (getattr(opp_adapter, "eps_jit_flat", None) is not None)

    pack_2d: Callable[[dict[str, Any]], dict[str, Any]] | None = pack_2d_fn
    pack_flat: Callable[[dict[str, Any]], dict[str, Any]] | None = pack_flat_fn
    if use_2d and pack_2d is None:
        pack_2d = importlib.import_module("hydra3_tpu.ext.epsilon_vmem").pack_eps_dict_to_2d
    elif use_flat and pack_flat is None:
        pack_flat = importlib.import_module("hydra3_tpu.ext.eval_ext_tpu")._pack_eps_dict_to_flat

    b_set = {int(b) for b in buckets}
    if force_max_b:
        eps_b = tuple(sorted(b_set))
        eps_shapes: tuple[tuple[int, int, int], ...] = (_EPS_BUCKET2_SHAPE,)
    else:
        if b_set and max(b_set) >= 128:
            b_set.add(64)
        eps_b = tuple(sorted(b_set))
        eps_shapes = _EPS_ALL_SHAPES

    n_launches = 0
    for bi in eps_b:
        for ev_m, tr_m, act_m in eps_shapes:
            wb = _build_epsilon_warmup_batch(bi, ev_m, tr_m, act_m, rel_attr_only=rel_attr_only)
            w_prep: dict[str, Any] = {"n_opp": int(bi), "opp_batch": wb}
            if use_2d and pack_2d is not None:
                w_prep["opp_batch_2d"] = pack_2d(wb)
            elif use_flat and pack_flat is not None:
                w_prep["opp_batch_flat"] = pack_flat(wb)
            out_w = opp_adapter.put_and_launch(w_prep, False)
            if out_w is not None and hasattr(out_w, "block_until_ready"):
                out_w.block_until_ready()
            n_launches += 1
    opp_adapter._eps_bucket2_warmed = True
    return n_launches


def _install_warmup_buckets_once_guard(opp_adapter: Any) -> None:
    """Prevent redundant `opp_adapter.warmup_buckets` calls across arms 2-4 without wrapping type."""
    orig_warmup = getattr(opp_adapter, "warmup_buckets", None)
    if not callable(orig_warmup) or bool(
        getattr(opp_adapter, "_warmup_buckets_once_guarded", False)
    ):
        return
    warmed_keys: set[tuple[tuple[int, ...], tuple[int, ...], bool]] = set()

    def _warmup_once(buckets: Sequence[int], p2_buckets: Sequence[int]) -> None:
        key = (
            tuple(int(b) for b in buckets),
            tuple(int(b) for b in p2_buckets),
            bool(getattr(opp_adapter, "use_packed_mortal", False)),
        )
        if key in warmed_keys:
            return
        orig_warmup(buckets, p2_buckets)
        warmed_keys.add(key)

    opp_adapter.warmup_buckets = _warmup_once
    opp_adapter._warmup_buckets_once_guarded = True


def _verify_routing_counters(arm: str, counts: Mapping[str, int]) -> None:
    sa = int(counts["slots_a"])
    sb = int(counts["slots_b"])
    se = int(counts["slots_east"])
    ss = int(counts["slots_south"])
    if sa + sb != se + ss:
        raise AssertionError(
            f"Arm {arm}: slots_a({sa}) + slots_b({sb}) != slots_east({se}) + slots_south({ss})"
        )
    if arm == "AA" and (sb != 0 or sa != se + ss):
        raise AssertionError(f"Arm AA routed {sb} slots to B (expected 0)")
    if arm == "BB" and (sa != 0 or sb != se + ss):
        raise AssertionError(f"Arm BB routed {sa} slots to A (expected 0)")
    if arm == "AB" and (sa != se or sb != ss):
        raise AssertionError(f"Arm AB routing mismatch: A={sa} vs East={se}, B={sb} vs South={ss}")
    if arm == "BA" and (sb != se or sa != ss):
        raise AssertionError(f"Arm BA routing mismatch: B={sb} vs East={se}, A={sa} vs South={ss}")


def _print_report(payload: Mapping[str, Any]) -> None:
    cfg = payload["config"]
    print(
        f"[eval-east-south-switch-tpu] opp={cfg['opp_type']}({cfg['opp_prec']}) "
        f"A(w{cfg['actor_a_wire_version']}) vs B(w{cfg['actor_b_wire_version']}) | "
        f"games/arm={cfg['games_per_arm']} bidir={cfg['bidirectional']} "
        f"indep_dir={cfg['indep_dir_seeds']} seed={cfg['seed']} wall={payload['total_wall_s']:.1f}s"
    )
    for arm in ARM_ORDER:
        if arm not in payload["arms"]:
            continue
        a = payload["arms"][arm]
        rt = a.get("routing", {})
        tot_s = int(rt.get("slots_east", 0)) + int(rt.get("slots_south", 0))
        south_pct = (100.0 * float(rt.get("slots_south", 0)) / float(tot_s)) if tot_s > 0 else 0.0
        print(
            f"  {arm} ({a['label']}): raw_PL120={a['raw_arena_pl120']:+.2f}+/-{a['raw_arena_pl120_se']:.2f} "
            f"| AIVAT={a['aivat_arena_pl120']:+.2f}+/-{a['aivat_arena_pl120_se']:.2f} "
            f"| South+={south_pct:.1f}% (fast={rt.get('fast_path_calls', 0)}, "
            f"split={rt.get('split_calls', 0)}) [{a['games_per_sec']:.1f} g/s]"
        )

    dec = payload["decomposition"]
    if not dec.get("complete", False):
        print(f"  Decomposition incomplete (missing={dec.get('missing_arms')})")
        return

    prim = dec["primary"]
    checks = dec["conservation_checks"]
    print(
        f"  Report #7 §12 Primary ({'bidirectional' if dec['bidirectional'] else '1v3'}, "
        f"{prim['n_quads']}q, max|E_East+E_South-Delta|={checks['max_abs_conservation_err']:.1e}):"
    )
    for comp in COMPONENT_NAMES:
        c = prim["components"][comp]
        d = c["delta_BB_AA"]
        ee = c["E_East"]
        es = c["E_South"]
        ie = c["I_ES"]
        print(
            f"    {comp:14s}: Delta={d['mean']:+.2f}+/-{d['se']:.2f} (z={d['z']:+.2f}) | "
            f"E_East={ee['mean']:+.2f}+/-{ee['se']:.2f} (z={ee['z']:+.2f}) | "
            f"E_South={es['mean']:+.2f}+/-{es['se']:.2f} (z={es['z']:+.2f}) | "
            f"I_ES={ie['mean']:+.2f}+/-{ie['se']:.2f} (z={ie['z']:+.2f})"
        )

    for d_key in ("dir_1v3", "dir_3v1"):
        if d_key not in dec["by_direction"]:
            continue
        db = dec["by_direction"][d_key]
        ct = db["components"]["total_pl120"]
        ca = db["components"]["avoid4_neg120"]
        print(
            f"    [{d_key}] total: Delta={ct['delta_BB_AA']['mean']:+.2f}, "
            f"E_East={ct['E_East']['mean']:+.2f}, E_South={ct['E_South']['mean']:+.2f}, "
            f"I_ES={ct['I_ES']['mean']:+.2f} | avoid4: Delta={ca['delta_BB_AA']['mean']:+.2f}, "
            f"E_East={ca['E_East']['mean']:+.2f}, E_South={ca['E_South']['mean']:+.2f}"
        )

    cb_dir = dec.get("combat_by_direction", {})
    for d_key in ("dir_1v3", "dir_3v1", "pooled_all"):
        if d_key not in cb_dir:
            continue
        fac = cb_dir[d_key]["factorial"]
        dl = fac["dealin_rate"]
        b1 = fac["b1_s1_2nd3rd_to_4th_rate"]
        b2 = fac["b2_s4_4th_escape_rate"]
        b5 = fac["b5_dealin_rank_drop_per_kyoku"]
        print(
            f"    [combat {d_key}] dealin: {dl['AA'] * 100:.2f}%->{dl['BB'] * 100:.2f}% "
            f"(E={dl['E_East'] * 100:+.2f}pp, S={dl['E_South'] * 100:+.2f}pp) | "
            f"B1(S1 2/3->4): {b1['AA'] * 100:.2f}%->{b1['BB'] * 100:.2f}% "
            f"(E={b1['E_East'] * 100:+.2f}pp, S={b1['E_South'] * 100:+.2f}pp) | "
            f"B2(S4 esc): {b2['AA'] * 100:.2f}%->{b2['BB'] * 100:.2f}% | "
            f"B5(rd/k): {b5['AA'] * 100:.2f}%->{b5['BB'] * 100:.2f}%"
        )

    diag = dec["diagnosis"]
    print(
        f"  DIAGNOSIS: total={diag['total_pl120_driver']}, avoid4={diag['avoid4_neg120_driver']}, "
        f"I_ES_sig95(total/avoid4)="
        f"{diag['total_interaction_significant_95']}/{diag['avoid4_interaction_significant_95']}"
    )


def run_east_south_switch_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Run AA/AB/BA/BB East/South policy-switch attribution on TPU (or CPU)."""
    arms = _parse_arms(str(args.arms))
    games = int(args.games)
    if games <= 0:
        raise ValueError(f"--games must be positive, got {games}")
    if not str(args.actor_a_ckpt).strip() or not str(args.actor_b_ckpt).strip():
        raise ValueError("Both --actor-a-ckpt and --actor-b-ckpt are required")
    if not str(args.opp_ckpt).strip():
        raise ValueError("--opp-ckpt is required")

    _configure_tpu_env(int(args.scoped_vmem_kib))

    import jax
    from hydra3_tpu.config import KernelBackend, detect_tpu_kernel_config
    from hydra3_tpu.ext.eval_ext_tpu import (
        ExtEvalConfig,
        _OpponentAdapter,
        _resolve_v72_cfg_from_ckpt,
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
        reuse_jit_from=actor_a,
    )

    pool_hero_wv = _resolve_pool_hero_wire(
        int(actor_a.cfg.wire_version), int(actor_b.cfg.wire_version)
    )
    pool_hero_actor = actor_b if int(actor_b.cfg.wire_version) == pool_hero_wv else actor_a

    opp_type = str(args.opp_type).strip().lower()
    bidir = bool(args.bidirectional)
    indep_dir = bool(args.indep_dir_seeds)
    nn_buckets_parsed = _parse_buckets(str(args.nn_buckets))
    p2_buckets_parsed = _parse_buckets(str(args.p2_buckets))

    probe_cfg = ExtEvalConfig(
        cand_ckpt=str(pool_hero_actor.ckpt_path),
        cand_arch=str(pool_hero_actor.cfg.preset),
        cand_wire_version=pool_hero_wv,
        opp_type=opp_type,
        opp_ckpt=str(args.opp_ckpt),
        opp_arch=str(args.opp_arch),
        opp_prec=str(args.opp_prec),
        opp_fp32=bool(args.opp_fp32),
        opp_wire_version=int(args.opp_wire_version),
        tables_dir=str(args.tables_dir),
        games=games,
        cohort_batch=int(args.cohort_batch),
        nn_buckets=nn_buckets_parsed,
        p2_buckets=p2_buckets_parsed,
        seed=int(args.seed),
        bidirectional=bidir,
        indep_dir_seeds=indep_dir,
        use_aivat=bool(args.use_aivat),
        kernel_backend=eff_backend,
        num_threads=int(args.num_threads),
        max_ticks=int(args.max_ticks),
        enable_agari_certified=bool(args.agari_certified),
    )
    probe_cfg.validate()
    opp_prec, opp_fp32 = probe_cfg.resolve_opp_prec()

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
            _get_rkops(bool(pool_hero_actor.cfg.directed_graph_bias)),
            dev,
            use_pallas=(eff_backend != "xla"),
            opp_wire_version=int(args.opp_wire_version),
        )
        eff_opp_wv = int(args.opp_wire_version)

    pool_cfg = ExtEvalConfig(
        cand_ckpt=str(pool_hero_actor.ckpt_path),
        cand_arch=str(pool_hero_actor.cfg.preset),
        cand_wire_version=pool_hero_wv,
        opp_type=opp_type,
        opp_ckpt=str(args.opp_ckpt),
        opp_arch=str(args.opp_arch),
        opp_prec=opp_prec,
        opp_fp32=opp_fp32,
        opp_wire_version=eff_opp_wv,
        tables_dir=str(args.tables_dir),
        games=games,
        cohort_batch=int(args.cohort_batch),
        nn_buckets=nn_buckets_parsed,
        p2_buckets=p2_buckets_parsed,
        seed=int(args.seed),
        bidirectional=bidir,
        indep_dir_seeds=indep_dir,
        use_aivat=bool(args.use_aivat),
        kernel_backend=eff_backend,
        num_threads=int(args.num_threads),
        max_ticks=int(args.max_ticks),
        enable_agari_certified=bool(args.agari_certified),
    )

    eval_pool: Any = create_ext_eval_pool(pool_cfg, is_cpu=is_cpu)
    buckets = pool_cfg.resolve_buckets(int(eval_pool.batch_per_cohort))
    if opp_type == "epsilon760":
        _configure_epsilon_pool(eval_pool, opp_adapter)
    _install_warmup_buckets_once_guard(opp_adapter)
    selector = EastSouthSwitchSelector(
        actor_a,
        actor_b,
        buckets,
        sh,
        is_cpu=is_cpu,
        arm=arms[0],
        use_jax=True,
    )
    if not is_cpu:
        selector.warmup(
            warm_a=any("A" in ARM_POLICIES[a] for a in arms),
            warm_b=any("B" in ARM_POLICIES[a] for a in arms),
        )
        if opp_type == "epsilon760":
            _warmup_epsilon_once(eval_pool, opp_adapter, buckets, is_cpu=is_cpu)

    arm_payoffs: dict[str, ArmQuadPayoffs] = {}
    arms_json: dict[str, dict[str, Any]] = {}
    for arm in arms:
        selector.set_arm(arm)
        pass_summary = evaluate_ext_tpu(
            pool_cfg,
            pool=eval_pool,
            device=dev,
            hero_params_override=pool_hero_actor.params_raw,
            hero_cfg_override=pool_hero_actor.cfg,
            opp_adapter_override=opp_adapter,
            hero_action_selector=selector,
        )
        routing_counts = selector.counters()
        _verify_routing_counters(arm, routing_counts)

        harvest = eval_pool.get_finished_quad_aivat_and_combat()
        q1_p = np.asarray(harvest.get("quads_1v3_p", np.empty((0, 4))), dtype=np.float64)
        q3_p: np.ndarray | None = (
            np.asarray(harvest.get("quads_3v1_p", np.empty((0, 4))), dtype=np.float64)
            if bidir
            else None
        )

        # Cross-check exact harvest vs pass_summary raw PL120 agreement before attribution.
        y1_chk = rank_probs_to_pl120_4comp(q1_p, negate=False)
        m1_harv = float(np.mean(y1_chk[:, 0]))
        m1_sum = 120.0 * float(pass_summary["dir_1v3"]["raw_arena_pl_raw"])
        if abs(m1_harv - m1_sum) > 1.0e-7:
            raise AssertionError(
                f"Arm {arm}: 1v3 harvest raw PL120 ({m1_harv:+.6f}) != summary ({m1_sum:+.6f})"
            )
        if bidir:
            assert q3_p is not None
            y3_chk = rank_probs_to_pl120_4comp(q3_p, negate=True)
            m3_harv = float(np.mean(y3_chk[:, 0]))
            m3_sum = -120.0 * float(pass_summary["dir_3v1_opp"]["raw_arena_pl_raw"])
            if abs(m3_harv - m3_sum) > 1.0e-7:
                raise AssertionError(
                    f"Arm {arm}: 3v1 harvest raw PL120 ({m3_harv:+.6f}) != summary ({m3_sum:+.6f})"
                )
            net_harv = 0.5 * (m1_harv + m3_harv)
            net_sum = 120.0 * float(pass_summary["raw_arena_pl_raw"])
            if abs(net_harv - net_sum) > 1.0e-7:
                raise AssertionError(
                    f"Arm {arm}: net harvest raw PL120 ({net_harv:+.6f}) != summary ({net_sum:+.6f})"
                )

        c1 = pass_summary.get("combat")
        c3 = pass_summary.get("combat_3v1") if bidir else None
        call = pass_summary.get("combat_all") if bidir else None
        aivat_info = {
            "aivat_applied": bool(pass_summary["aivat_applied"]),
            "aivat_arena_pl120": float(pass_summary["aivat_arena_pl120"]),
            "aivat_arena_pl120_se": float(pass_summary["aivat_arena_pl120_se"]),
            "aivat_vr_factor": float(pass_summary["aivat_vr_factor"]),
            "aivat_oof_r2": float(pass_summary["aivat_oof_r2"]),
            "aivat_hotelling_p": float(pass_summary["aivat_hotelling_p"]),
            "aivat_hausman_z": float(pass_summary["aivat_hausman_z"]),
        }
        arm_payoffs[arm] = ArmQuadPayoffs(
            arm=arm,
            quads_1v3_p=q1_p,
            quads_3v1_p=q3_p,
            combat_1v3=c1 if isinstance(c1, dict) else None,
            combat_3v1=c3 if isinstance(c3, dict) else None,
            combat_all=call if isinstance(call, dict) else None,
            eval_wall_s=float(pass_summary["eval_wall_s"]),
            games_per_sec=float(pass_summary["games_per_sec"]),
            routing=routing_counts,
            aivat_summary=aivat_info,
        )

        arm_entry: dict[str, Any] = {
            "arm": arm,
            "label": ARM_LABELS[arm],
            "east_policy": ARM_POLICIES[arm][0],
            "south_policy": ARM_POLICIES[arm][1],
            "games_completed": int(pass_summary["games_completed"]),
            "quads_completed": int(pass_summary["quads_completed"]),
            "eval_wall_s": float(pass_summary["eval_wall_s"]),
            "games_per_sec": float(pass_summary["games_per_sec"]),
            "raw_arena_pl120": 120.0 * float(pass_summary["raw_arena_pl_raw"]),
            "raw_arena_pl120_se": 120.0 * float(pass_summary["raw_arena_pl_raw_se"]),
            "aivat_arena_pl120": float(pass_summary["aivat_arena_pl120"]),
            "aivat_arena_pl120_se": float(pass_summary["aivat_arena_pl120_se"]),
            "raw_pl120_decomp": dict(pass_summary["raw_pl120_decomp"]),
            "pl120_decomp": dict(pass_summary["pl120_decomp"]),
            "routing": routing_counts,
            "aivat": aivat_info,
            "combat_1v3": extract_combat_focus(c1 if isinstance(c1, Mapping) else None),
            "combat_3v1": extract_combat_focus(c3 if isinstance(c3, Mapping) else None),
            "combat_all": extract_combat_focus(call if isinstance(call, Mapping) else None),
        }
        if bool(args.save_quad_vectors):
            arm_entry["quads_1v3_p"] = q1_p.tolist()
            if q3_p is not None:
                arm_entry["quads_3v1_p"] = q3_p.tolist()
        arms_json[arm] = arm_entry

    decomposition = compute_east_south_attribution(
        arm_payoffs,
        bidirectional=bidir,
        indep_dir_seeds=indep_dir,
    )
    total_wall_s = time.perf_counter() - t_total_start

    payload: dict[str, Any] = {
        "schema": "hydra3_v8_east_south_switch_v1",
        "report_ref": "Report #7 §12, Lean Theorem #139",
        "config": {
            "actor_a_ckpt": str(args.actor_a_ckpt),
            "actor_b_ckpt": str(args.actor_b_ckpt),
            "actor_a_arch": str(actor_a.cfg.preset),
            "actor_b_arch": str(actor_b.cfg.preset),
            "actor_a_wire_version": int(actor_a.cfg.wire_version),
            "actor_b_wire_version": int(actor_b.cfg.wire_version),
            "pool_hero_wire_version": int(pool_hero_wv),
            "actor_a_rec_loops": int(actor_a.cfg.rec_loops),
            "actor_b_rec_loops": int(actor_b.cfg.rec_loops),
            "opp_type": opp_type,
            "opp_ckpt": str(args.opp_ckpt),
            "opp_prec": opp_prec,
            "opp_fp32": opp_fp32,
            "opp_wire_version": eff_opp_wv,
            "games_per_arm": games,
            "seed": int(args.seed),
            "bidirectional": bidir,
            "indep_dir_seeds": indep_dir,
            "use_aivat": bool(args.use_aivat),
            "agari_certified": bool(args.agari_certified),
            "arms_requested": list(arms),
            "cohort_batch": int(eval_pool.batch_per_cohort),
            "nn_buckets": [int(x) for x in buckets],
            "tpu_chip": str(tpu_info.chip_name),
        },
        "arms": arms_json,
        "decomposition": decomposition,
        "total_wall_s": float(total_wall_s),
    }

    if str(args.json_out).strip():
        _atomic_write_json_local(str(args.json_out), payload)
    _print_report(payload)
    return payload


def _make_fake_combat_dict(
    *,
    kyokus: int,
    dealins: int,
    wins: int,
    s1_2nd: int,
    s1_2nd_4th: int,
    s1_3rd: int,
    s1_3rd_4th: int,
    s4_2nd3rd: int,
    s4_2nd3rd_4th: int,
    s4_4th: int,
    s4_4th_esc: int,
    oorasu_4th_wins: int,
    cert_bottom_wins: int,
    dealin_rank_drop: int,
    dealin_drop_to_4th: int,
) -> dict[str, Any]:
    def _div(n: int, d: int) -> float:
        return (float(n) / float(d)) if d > 0 else 0.0

    s1_23 = s1_2nd + s1_3rd
    s1_23_4 = s1_2nd_4th + s1_3rd_4th
    return {
        "kyokus": kyokus,
        "wins": wins,
        "dealins": dealins,
        "win_rate": _div(wins, kyokus),
        "dealin_rate": _div(dealins, kyokus),
        "riichi_rate": 0.18,
        "call_rate": 0.30,
        "avoid4_buckets": {
            "b1_entry_4th": {
                "s1_2nd_count": s1_2nd,
                "s1_2nd_to_4th_count": s1_2nd_4th,
                "s1_2nd_to_4th_rate": _div(s1_2nd_4th, s1_2nd),
                "s1_3rd_count": s1_3rd,
                "s1_3rd_to_4th_count": s1_3rd_4th,
                "s1_3rd_to_4th_rate": _div(s1_3rd_4th, s1_3rd),
                "s1_2nd3rd_count": s1_23,
                "s1_2nd3rd_to_4th_count": s1_23_4,
                "s1_2nd3rd_to_4th_rate": _div(s1_23_4, s1_23),
                "s4_2nd3rd_count": s4_2nd3rd,
                "s4_2nd3rd_to_4th_count": s4_2nd3rd_4th,
                "s4_2nd3rd_to_4th_rate": _div(s4_2nd3rd_4th, s4_2nd3rd),
            },
            "b2_oorasu_escape": {
                "s4_4th_count": s4_4th,
                "s4_4th_escape_count": s4_4th_esc,
                "s4_4th_escape_rate": _div(s4_4th_esc, s4_4th),
                "oorasu_4th_wins": oorasu_4th_wins,
                "cert_bottom_wins": cert_bottom_wins,
                "cert_bottom_win_share": _div(cert_bottom_wins, oorasu_4th_wins),
            },
            "b5_dealin_rank_impact": {
                "dealins": dealins,
                "dealin_rank_drop": dealin_rank_drop,
                "dealin_non_rank_drop": max(0, dealins - dealin_rank_drop),
                "dealin_drop_to_4th": dealin_drop_to_4th,
                "dealin_rank_drop_share": _div(dealin_rank_drop, dealins),
                "dealin_non_rank_drop_share": _div(max(0, dealins - dealin_rank_drop), dealins),
                "dealin_drop_to_4th_share": _div(dealin_drop_to_4th, dealins),
                "dealin_rank_drop_per_kyoku": _div(dealin_rank_drop, kyokus),
                "dealin_drop_to_4th_per_kyoku": _div(dealin_drop_to_4th, kyokus),
            },
        },
    }


def run_self_test() -> int:
    """Pure-CPU (<0.5s, zero JAX) verification of Report #7 §12 & Theorem #139."""
    t0 = time.perf_counter()

    # 1. Exact deterministic conservation & hand-derived recovery across all 4 components & 2 dirs.
    # For 1v3 (Hero rank probs):
    #   AA: [0.25, 0.25, 0.25, 0.25] -> [  0,   0,   0,   0]
    #   AB: [0.25, 0.50, 0.00, 0.25] -> [+15,   0, +15,   0]
    #   BA: [0.50, 0.00, 0.25, 0.25] -> [+10, +10,   0,   0]
    #   BB: [0.50, 0.25, 0.25, 0.00] -> [+55, +10, +15, +30]
    # Exact 1v3 expected:
    #   Delta   = [+55, +10, +15, +30]
    #   E_East  = 0.5 * ((BA-AA) + (BB-AB)) = 0.5 * ([10,10,0,0] + [40,10,0,30]) = [+25, +10,  0, +15]
    #   E_South = 0.5 * ((AB-AA) + (BB-BA)) = 0.5 * ([15,0,15,0] + [45,0,15,30]) = [+30,  0, +15, +15]
    #   I_ES    = BB - BA - AB + AA = [+30, 0, 0, +30]
    # For 3v1 (Opponent rank probs, negated for Hero-side):
    #   AA: [0.25, 0.25, 0.25, 0.25] -> Hero [0, 0, 0, 0]
    #   AB: [0.25, 0.25, 0.25, 0.25] -> Hero [0, 0, 0, 0]
    #   BA: [0.00, 0.25, 0.25, 0.50] -> Opp [-55, -10, -15, -30] -> Hero [+55, +10, +15, +30]
    #   BB: [0.00, 0.25, 0.25, 0.50] -> Hero [+55, +10, +15, +30]
    # Exact 3v1: pure East effect (+55, +10, +15, +30), zero South, zero interaction!
    nq_det = 16
    p1_det = {
        "AA": np.tile(np.array([[0.25, 0.25, 0.25, 0.25]]), (nq_det, 1)),
        "AB": np.tile(np.array([[0.25, 0.50, 0.00, 0.25]]), (nq_det, 1)),
        "BA": np.tile(np.array([[0.50, 0.00, 0.25, 0.25]]), (nq_det, 1)),
        "BB": np.tile(np.array([[0.50, 0.25, 0.25, 0.00]]), (nq_det, 1)),
    }
    p3_det = {
        "AA": np.tile(np.array([[0.25, 0.25, 0.25, 0.25]]), (nq_det, 1)),
        "AB": np.tile(np.array([[0.25, 0.25, 0.25, 0.25]]), (nq_det, 1)),
        "BA": np.tile(np.array([[0.00, 0.25, 0.25, 0.50]]), (nq_det, 1)),
        "BB": np.tile(np.array([[0.00, 0.25, 0.25, 0.50]]), (nq_det, 1)),
    }
    det_arms = {
        arm: ArmQuadPayoffs(arm=arm, quads_1v3_p=p1_det[arm], quads_3v1_p=p3_det[arm])
        for arm in ARM_ORDER
    }
    det_res = compute_east_south_attribution(det_arms, bidirectional=True, indep_dir_seeds=True)
    assert det_res["complete"] is True
    assert det_res["conservation_checks"]["max_abs_conservation_err"] < 1.0e-12
    assert det_res["conservation_checks"]["max_abs_component_sum_err"] < 1.0e-12
    c1_det = det_res["by_direction"]["dir_1v3"]["components"]
    assert abs(c1_det["total_pl120"]["delta_BB_AA"]["mean"] - 55.0) < 1.0e-12
    assert abs(c1_det["total_pl120"]["E_East"]["mean"] - 25.0) < 1.0e-12
    assert abs(c1_det["total_pl120"]["E_South"]["mean"] - 30.0) < 1.0e-12
    assert abs(c1_det["total_pl120"]["I_ES"]["mean"] - 30.0) < 1.0e-12
    assert abs(c1_det["first_40"]["E_East"]["mean"] - 10.0) < 1.0e-12
    assert abs(c1_det["top2_60"]["E_South"]["mean"] - 15.0) < 1.0e-12
    assert abs(c1_det["avoid4_neg120"]["I_ES"]["mean"] - 30.0) < 1.0e-12
    c3_det = det_res["by_direction"]["dir_3v1"]["components"]
    assert abs(c3_det["total_pl120"]["E_East"]["mean"] - 55.0) < 1.0e-12
    assert abs(c3_det["total_pl120"]["E_South"]["mean"] - 0.0) < 1.0e-12
    assert abs(c3_det["total_pl120"]["I_ES"]["mean"] - 0.0) < 1.0e-12
    cb_det = det_res["primary"]["components"]["total_pl120"]
    assert abs(cb_det["delta_BB_AA"]["mean"] - 55.0) < 1.0e-12
    assert abs(cb_det["E_East"]["mean"] - 40.0) < 1.0e-12
    assert abs(cb_det["E_South"]["mean"] - 15.0) < 1.0e-12
    assert abs(cb_det["I_ES"]["mean"] - 15.0) < 1.0e-12

    # 2. Zero-interaction collapse: I_ES == 0 => E_East == Y_BA - Y_AA == Y_BB - Y_AB.
    rng_z = np.random.default_rng(13901)
    nq_z = 64
    base_p = rng_z.dirichlet(np.array([4.0, 4.0, 4.0, 4.0]), size=nq_z)
    # Keep probability deltas small and zero-sum so AA, AB, BA, BB stay strictly inside simplex
    # while satisfying p_BB - p_BA - p_AB + p_AA == 0 identically on every quad!
    dp_east = np.array([+0.03, +0.01, -0.01, -0.03], dtype=np.float64)
    dp_south = np.array([+0.01, +0.02, -0.02, -0.01], dtype=np.float64)
    base_p = 0.75 * base_p + 0.25 * 0.25
    zero_int_arms = {
        "AA": ArmQuadPayoffs("AA", base_p, base_p),
        "AB": ArmQuadPayoffs("AB", base_p + dp_south, base_p - dp_south),
        "BA": ArmQuadPayoffs("BA", base_p + dp_east, base_p - dp_east),
        "BB": ArmQuadPayoffs("BB", base_p + dp_east + dp_south, base_p - dp_east - dp_south),
    }
    zi_res = compute_east_south_attribution(zero_int_arms, bidirectional=True, indep_dir_seeds=True)
    assert zi_res["conservation_checks"]["max_abs_conservation_err"] < 1.0e-12
    for comp in COMPONENT_NAMES:
        blk = zi_res["primary"]["components"][comp]
        assert abs(blk["I_ES"]["mean"]) < 1.0e-12
        assert abs(blk["I_ES"]["se"]) < 1.0e-12
        assert (
            abs(blk["E_East"]["mean"] - blk["conditional"]["east_given_south_A"]["mean"]) < 1.0e-12
        )
        assert (
            abs(blk["E_East"]["mean"] - blk["conditional"]["east_given_south_B"]["mean"]) < 1.0e-12
        )
        assert (
            abs(blk["E_South"]["mean"] - blk["conditional"]["south_given_east_A"]["mean"]) < 1.0e-12
        )
        assert (
            abs(blk["E_South"]["mean"] - blk["conditional"]["south_given_east_B"]["mean"]) < 1.0e-12
        )

    # 3. Nonzero interaction recovery (both positive synergy and negative interference with noise).
    rng_i = np.random.default_rng(13902)
    nq_i = 256
    for sign_i in (+1.0, -1.0):
        # Shared CRN base across arms + small per-arm noise + true interaction delta.
        shared1 = 0.25 + rng_i.normal(0.0, 0.04, size=(nq_i, 4))
        shared1 -= np.mean(shared1, axis=1, keepdims=True)
        shared3 = 0.25 + rng_i.normal(0.0, 0.04, size=(nq_i, 4))
        shared3 -= np.mean(shared3, axis=1, keepdims=True)

        def _jitter(base: np.ndarray, shift: np.ndarray) -> np.ndarray:
            eps = rng_i.normal(0.0, 0.008, size=base.shape)
            eps -= np.mean(eps, axis=1, keepdims=True)
            out = np.clip(base + shift[None, :] + eps, 0.01, 0.97)
            return out / np.sum(out, axis=1, keepdims=True)

        s_e = np.array([+0.02, 0.0, 0.0, -0.02])
        s_s = np.array([0.0, +0.02, 0.0, -0.02])
        s_int = sign_i * np.array([+0.03, 0.0, 0.0, -0.03])
        inter_arms = {
            "AA": ArmQuadPayoffs(
                "AA", _jitter(shared1, np.zeros(4)), _jitter(shared3, np.zeros(4))
            ),
            "AB": ArmQuadPayoffs("AB", _jitter(shared1, s_s), _jitter(shared3, -s_s)),
            "BA": ArmQuadPayoffs("BA", _jitter(shared1, s_e), _jitter(shared3, -s_e)),
            "BB": ArmQuadPayoffs(
                "BB", _jitter(shared1, s_e + s_s + s_int), _jitter(shared3, -(s_e + s_s + s_int))
            ),
        }
        ir = compute_east_south_attribution(inter_arms, bidirectional=True, indep_dir_seeds=True)
        assert ir["conservation_checks"]["max_abs_conservation_err"] < 1.0e-12
        i_tot = ir["primary"]["components"]["total_pl120"]["I_ES"]
        # Exact shift of s_int = +/- [0.03, 0, 0, -0.03] yields PL120 interaction = +/- (90+130)*0.03 = +/- 6.6
        assert (i_tot["mean"] * sign_i) > 4.0
        assert abs(i_tot["z"]) > 5.0
        assert ir["diagnosis"]["total_interaction_significant_95"] is True

    # 4. BF16 `tok_pub` round-wind decoding (East -> False, South/West -> True, boundary checks).
    tok_f32 = np.zeros((6, 39, 128), dtype=np.float32)
    tok_f32[0, _ROW_MATCH, _COL_MATCH_EAST] = 1.0  # East -> False
    tok_f32[1, _ROW_MATCH, _COL_MATCH_SOUTH] = 1.0  # South -> True
    tok_f32[2, _ROW_MATCH, _COL_MATCH_WEST] = 1.0  # West/North -> True
    tok_f32[3, _ROW_MATCH, _COL_MATCH_SOUTH] = 0.5  # Exact 0.5 boundary -> False (strict > 0.5)
    tok_f32[4, _ROW_MATCH, _COL_MATCH_WEST] = 0.50390625  # Next BF16 ULP above 0.5 -> True
    tok_f32[5, _ROW_MATCH, _COL_MATCH_EAST] = 1.0  # Tail padding slot (ignored via n_hero=5)
    tok_bf16 = f32_to_bf16_u16(tok_f32)
    assert tok_bf16[0, 38, 0] == np.uint16(0x3F80)
    assert tok_bf16[1, 38, 1] == np.uint16(0x3F80)
    assert tok_bf16[2, 38, 2] == np.uint16(0x3F80)
    assert tok_bf16[3, 38, 1] == np.uint16(0x3F00)
    assert tok_bf16[4, 38, 2] == np.uint16(0x3F01)
    mask_bf16 = decode_is_south_or_later(tok_bf16, n_hero=5)
    mask_f32 = decode_is_south_or_later(tok_f32, n_hero=5)
    expected_mask = np.array([False, True, True, False, True], dtype=np.bool_)
    assert np.array_equal(mask_bf16, expected_mask)
    assert np.array_equal(mask_f32, expected_mask)
    assert np.array_equal(decode_is_south_or_later(tok_bf16[1]), np.array([True]))
    assert np.array_equal(decode_is_south_or_later(tok_bf16[0]), np.array([False]))
    # Key lookup works for both canonical `hero_tok_pad128_u16` and alias `hero_tok_pub`.
    assert np.array_equal(_extract_hero_tok_pub({"hero_tok_pub": tok_bf16}), tok_bf16)

    # 5. Quad-clustered SE, paired CRN SE reduction, and bidirectional indep vs coupled SE math.
    rng_se = np.random.default_rng(13905)
    v1 = rng_se.normal(10.0, 20.0, size=64)
    v3 = rng_se.normal(6.0, 12.0, size=64)
    s1 = summarize_quad_series(v1)
    s3 = summarize_quad_series(v3)
    sb_indep = summarize_bidirectional_quad_series(v1, v3, indep_dir_seeds=True)
    exp_se_indep = 0.5 * math.hypot(s1["se"], s3["se"])
    assert abs(sb_indep["mean"] - 0.5 * (s1["mean"] + s3["mean"])) < 1.0e-12
    assert abs(sb_indep["se"] - exp_se_indep) < 1.0e-12
    assert sb_indep["n_quads"] == 128
    # Exact coupled case: if v3 == v1, coupled SE == s1["se"] while indep SE == s1["se"]/sqrt(2).
    sb_coup = summarize_bidirectional_quad_series(v1, v1, indep_dir_seeds=False)
    sb_same_indep = summarize_bidirectional_quad_series(v1, v1, indep_dir_seeds=True)
    assert abs(sb_coup["se"] - s1["se"]) < 1.0e-12
    assert abs(sb_same_indep["se"] - s1["se"] / math.sqrt(2.0)) < 1.0e-12
    # CRN paired variance reduction on Y_BB - Y_AA with shared quad deal luck.
    p_luck = np.zeros((48, 4), dtype=np.float64)
    p_luck[0::2, 0] = 1.0
    p_luck[1::2, 3] = 1.0
    p_bb_luck = p_luck.copy()
    p_bb_luck[1::2, 3] = 0.75
    p_bb_luck[1::2, 2] = 0.25
    crn_arms = {
        "AA": ArmQuadPayoffs("AA", p_luck),
        "AB": ArmQuadPayoffs("AB", p_bb_luck),
        "BA": ArmQuadPayoffs("BA", p_luck),
        "BB": ArmQuadPayoffs("BB", p_bb_luck),
    }
    crn_res = compute_east_south_attribution(crn_arms, bidirectional=False, indep_dir_seeds=True)
    t_crn = crn_res["primary"]["components"]["total_pl120"]
    unpaired_se = math.hypot(t_crn["arms"]["AA"]["se"], t_crn["arms"]["BB"]["se"])
    assert t_crn["delta_BB_AA"]["se"] < 0.2 * unpaired_se
    assert abs(t_crn["E_East"]["mean"]) < 1.0e-12
    assert abs(t_crn["E_South"]["mean"] - t_crn["delta_BB_AA"]["mean"]) < 1.0e-12

    # 6. Directional combat summaries (`dealin_rate`, `b1`, `b2`, `b5`) + §2.1 freq-severity check.
    cb_arms: dict[str, dict[str, Any]] = {
        "AA": _make_fake_combat_dict(
            kyokus=10000,
            dealins=1250,
            wins=2200,
            s1_2nd=500,
            s1_2nd_4th=70,
            s1_3rd=500,
            s1_3rd_4th=150,
            s4_2nd3rd=800,
            s4_2nd3rd_4th=100,
            s4_4th=400,
            s4_4th_esc=76,
            oorasu_4th_wins=80,
            cert_bottom_wins=12,
            dealin_rank_drop=525,
            dealin_drop_to_4th=350,
        ),
        "AB": _make_fake_combat_dict(
            kyokus=10000,
            dealins=1200,
            wins=2230,
            s1_2nd=500,
            s1_2nd_4th=60,
            s1_3rd=500,
            s1_3rd_4th=130,
            s4_2nd3rd=800,
            s4_2nd3rd_4th=88,
            s4_4th=400,
            s4_4th_esc=84,
            oorasu_4th_wins=80,
            cert_bottom_wins=8,
            dealin_rank_drop=492,
            dealin_drop_to_4th=324,
        ),
        "BA": _make_fake_combat_dict(
            kyokus=10000,
            dealins=1210,
            wins=2240,
            s1_2nd=500,
            s1_2nd_4th=64,
            s1_3rd=500,
            s1_3rd_4th=140,
            s4_2nd3rd=800,
            s4_2nd3rd_4th=94,
            s4_4th=400,
            s4_4th_esc=78,
            oorasu_4th_wins=80,
            cert_bottom_wins=11,
            dealin_rank_drop=508,
            dealin_drop_to_4th=336,
        ),
        "BB": _make_fake_combat_dict(
            kyokus=10000,
            dealins=1160,
            wins=2280,
            s1_2nd=500,
            s1_2nd_4th=52,
            s1_3rd=500,
            s1_3rd_4th=118,
            s4_2nd3rd=800,
            s4_2nd3rd_4th=80,
            s4_4th=400,
            s4_4th_esc=88,
            oorasu_4th_wins=80,
            cert_bottom_wins=7,
            dealin_rank_drop=464,
            dealin_drop_to_4th=300,
        ),
    }
    cb_res = compute_combat_switch_attribution(cb_arms)
    assert cb_res is not None
    assert cb_res["b5_freq_severity_BB_vs_AA"]["identity_abs_err"] < 1.0e-12
    assert abs(cb_res["factorial"]["dealin_rate"]["delta_BB_AA"] - (-0.009)) < 1.0e-12
    assert abs(cb_res["factorial"]["b1_s1_2nd3rd_to_4th_rate"]["delta_BB_AA"] - (-0.05)) < 1.0e-12
    assert abs(cb_res["factorial"]["b2_s4_4th_escape_rate"]["delta_BB_AA"] - (+0.03)) < 1.0e-12

    # 7. EastSouthSwitchSelector routing, mixed wire-6/wire-8, zero-copy fast path, & tail-merge.
    class _FakeCfg:
        def __init__(self, wv: int) -> None:
            self.wire_version = wv
            self.max_events = 96 if wv == 7 else 72
            self.has_tok_ext = wv in (7, 8)
            self.has_cand_feat = wv == 7

    assert _resolve_pool_hero_wire(6, 6) == 6
    assert _resolve_pool_hero_wire(6, 8) == 8
    assert _resolve_pool_hero_wire(8, 6) == 8
    assert _resolve_pool_hero_wire(8, 8) == 8
    assert _resolve_pool_hero_wire(6, 7) == 7
    try:
        _resolve_pool_hero_wire(7, 8)
        raise AssertionError("Expected ValueError for incompatible mixed wire (7, 8)")
    except ValueError:
        pass

    seen_arg_lens: dict[str, list[int]] = {"A": [], "B": []}

    def _mock_jit_a(_inf: Any, *args: np.ndarray) -> np.ndarray:
        seen_arg_lens["A"].append(len(args))
        lc = np.asarray(args[4], dtype=np.int32)
        return (100 + lc).astype(np.int32)

    def _mock_jit_b(_inf: Any, *args: np.ndarray) -> np.ndarray:
        seen_arg_lens["B"].append(len(args))
        lc = np.asarray(args[4], dtype=np.int32)
        return (200 + lc).astype(np.int32)

    actor_a = _LoadedActor("A", "", _FakeCfg(6), None, _mock_jit_a, None)
    actor_b = _LoadedActor("B", "", _FakeCfg(8), None, _mock_jit_b, None)
    sel = EastSouthSwitchSelector(
        actor_a, actor_b, (4, 8), None, is_cpu=False, arm="AA", use_jax=False
    )

    # Prep with 5 active slots padded to bucket=8: slots [0, 3] East, slots [1, 2, 4] South/West.
    tok8_f = np.zeros((8, 39, 128), dtype=np.float32)
    tok8_f[0, 38, 0] = 1.0
    tok8_f[1, 38, 1] = 1.0
    tok8_f[2, 38, 2] = 1.0
    tok8_f[3, 38, 0] = 1.0
    tok8_f[4, 38, 1] = 1.0
    prep_mix: dict[str, Any] = {
        "n_hero": 5,
        "hero_tok_pad128_u16": f32_to_bf16_u16(tok8_f),
        "hero_tok_ext_u16": np.ones((8, 39, 16), dtype=np.uint16),
        "hero_events_u32": np.zeros((8, 72), dtype=np.uint32),
        "hero_event_lens": np.array([10, 20, 30, 40, 50, 0, 0, 0], dtype=np.int32),
        "hero_desc_bk": np.zeros((8, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.array([1, 2, 3, 4, 5, 1, 1, 1], dtype=np.int32),
    }

    # Pure AA: all 5 -> A (100+lc), literal zero-copy fast path (5 args for wire-6 A).
    sel.set_arm("AA")
    zc_args_a, zc_flag_a = sel._pack_single_prep(prep_mix, actor_a, None, 5, 8)
    assert zc_flag_a is True and zc_args_a[0].base is prep_mix["hero_tok_pad128_u16"]
    act_aa = sel(0, prep_mix)
    assert np.array_equal(act_aa, np.array([101, 102, 103, 104, 105], dtype=np.int32))
    _verify_routing_counters("AA", sel.counters())
    assert sel.counters()["fast_path_calls"] == 1 and sel.counters()["split_calls"] == 0
    assert seen_arg_lens["A"][-1] == 5

    # Pure BB: all 5 -> B (200+lc), literal zero-copy fast path (6 args for wire-8 B).
    sel.set_arm("BB")
    zc_args_b, zc_flag_b = sel._pack_single_prep(prep_mix, actor_b, None, 5, 8)
    assert zc_flag_b is True and zc_args_b[0].base is prep_mix["hero_tok_pad128_u16"]
    assert zc_args_b[5].base is prep_mix["hero_tok_ext_u16"]
    act_bb = sel(0, prep_mix)
    assert np.array_equal(act_bb, np.array([201, 202, 203, 204, 205], dtype=np.int32))
    _verify_routing_counters("BB", sel.counters())
    assert sel.counters()["fast_path_calls"] == 1 and sel.counters()["split_calls"] == 0
    assert seen_arg_lens["B"][-1] == 6

    # Mixed AB: East [0, 3] -> A (101, 104), South/West [1, 2, 4] -> B (202, 203, 205).
    sel.set_arm("AB")
    act_ab = sel(0, prep_mix)
    assert np.array_equal(act_ab, np.array([101, 202, 203, 104, 205], dtype=np.int32))
    _verify_routing_counters("AB", sel.counters())
    assert sel.counters()["split_calls"] == 1

    # Mixed BA: East [0, 3] -> B (201, 204), South/West [1, 2, 4] -> A (102, 103, 105).
    sel.set_arm("BA")
    act_ba = sel(0, prep_mix)
    assert np.array_equal(act_ba, np.array([201, 102, 103, 204, 105], dtype=np.int32))
    _verify_routing_counters("BA", sel.counters())
    assert sel.counters()["split_calls"] == 1

    # Early-match all-East tick on AB automatically hits zero-copy fast path!
    tok_east_only = np.zeros((4, 39, 128), dtype=np.float32)
    tok_east_only[:, 38, 0] = 1.0
    prep_east: dict[str, Any] = {
        "n_hero": 3,
        "hero_tok_pad128_u16": f32_to_bf16_u16(tok_east_only),
        "hero_tok_ext_u16": np.ones((4, 39, 16), dtype=np.uint16),
        "hero_events_u32": np.zeros((4, 72), dtype=np.uint32),
        "hero_event_lens": np.array([5, 6, 7, 0], dtype=np.int32),
        "hero_desc_bk": np.zeros((4, 32, 16), dtype=np.int8),
        "hero_legal_counts": np.array([2, 3, 4, 1], dtype=np.int32),
    }
    sel.set_arm("AB")
    act_e_only = sel(0, prep_east)
    assert np.array_equal(act_e_only, np.array([102, 103, 104], dtype=np.int32))
    assert sel.counters()["fast_path_calls"] == 1 and sel.counters()["split_calls"] == 0

    # Tail-merge across 2 cohorts matches individual __call__ bit-for-bit.
    sel.set_arm("AB")
    merged = sel.select_merged_cohort_actions([(0, prep_mix), (1, prep_east)])
    assert np.array_equal(merged[0], act_ab)
    assert np.array_equal(merged[1], act_e_only)
    _verify_routing_counters("AB", sel.counters())

    # Wire-7 pool events (96 cols) cleanly project down to Wire-6 Actor A (72 cols).
    ev96 = np.arange(8 * 96, dtype=np.uint32).reshape(8, 96)
    el96 = np.array([80, 12, 96, 5, 72, 0, 0, 0], dtype=np.int32)
    ev72, el72 = _project_events_v73_to_v72(ev96, el96)
    assert ev72.shape == (8, 72)
    assert np.array_equal(el72, np.array([72, 12, 72, 5, 72, 0, 0, 0], dtype=np.int32))
    assert ev72[0, 0] == ev96[0, 0] and np.array_equal(ev72[0, 1:], ev96[0, 80 - 71 : 80])
    assert ev72[2, 0] == ev96[2, 0] and np.array_equal(ev72[2, 1:], ev96[2, 96 - 71 : 96])

    # 8. Epsilon-760 Bucket-2 pinning + once-only warmup + idempotent per-arm warmup guard.
    class _FakeOut:
        def __init__(self, log: list[str]) -> None:
            self._log = log

        def block_until_ready(self) -> None:
            self._log.append("blocked")

    class _MockEpsPool:
        def __init__(self, *, has_force_max: bool = True) -> None:
            self.epsilon_rel_attr = False
            self.epsilon_2d_pack = False
            if has_force_max:
                self.epsilon_force_max_bucket = False

    class _MockOppAdapter:
        def __init__(self, *, use_pallas: bool = True) -> None:
            self.use_pallas = use_pallas
            self.use_packed_mortal = True
            self.eps_jit_2d: Any = object() if use_pallas else None
            self.eps_jit_flat: Any = object()
            self.launches: list[dict[str, Any]] = []
            self.blocked_log: list[str] = []
            self.warmup_buckets_calls: int = 0

        def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> _FakeOut:
            assert is_cpu is False
            self.launches.append(prep)
            return _FakeOut(self.blocked_log)

        def warmup_buckets(self, _buckets: Sequence[int], _p2_buckets: Sequence[int]) -> None:
            self.warmup_buckets_calls += 1

    mock_pool = _MockEpsPool(has_force_max=True)
    mock_opp = _MockOppAdapter(use_pallas=True)
    assert _configure_epsilon_pool(mock_pool, mock_opp) is True
    assert mock_pool.epsilon_rel_attr is True
    assert mock_pool.epsilon_2d_pack is True
    assert mock_pool.epsilon_force_max_bucket is True

    pack2d_seen: list[tuple[int, int, int, int]] = []

    def _mock_pack_2d(wb: dict[str, Any]) -> dict[str, Any]:
        spec = (
            int(wb["round_cat"].shape[0]),
            int(wb["event_cat"].shape[1]),
            int(wb["trans_cat"].shape[1]),
            int(wb["action_col"].shape[1]),
        )
        pack2d_seen.append(spec)
        return {"bsz": spec[0], "max_ev": spec[1], "max_tr": spec[2], "max_act": spec[3]}

    n_w1 = _warmup_epsilon_once(
        mock_pool, mock_opp, (32, 64, 256), is_cpu=False, pack_2d_fn=_mock_pack_2d
    )
    assert n_w1 == 3 and len(mock_opp.launches) == 3 and len(mock_opp.blocked_log) == 3
    assert pack2d_seen == [(32, 112, 96, 48), (64, 112, 96, 48), (256, 112, 96, 48)]
    for b_exp, launch in zip((32, 64, 256), mock_opp.launches, strict=True):
        assert launch["n_opp"] == b_exp
        assert "opp_batch_2d" in launch and "opp_batch_flat" not in launch
        ob = launch["opp_batch"]
        assert ob["rel_attr"].shape == (b_exp, 151, 9)
        assert np.all(ob["rel_attr"][:, 0, 2] == 113)
        assert np.all(ob["n_events"] == 112) and np.all(ob["n_actions"] == 14)

    # Calling warmup a second time must be a strict no-op (zero extra launches).
    n_w2 = _warmup_epsilon_once(
        mock_pool, mock_opp, (32, 64, 256), is_cpu=False, pack_2d_fn=_mock_pack_2d
    )
    assert n_w2 == 0 and len(mock_opp.launches) == 3

    # Flat-pack fallback + legacy pool lacking `epsilon_force_max_bucket` attribute.
    mock_pool_legacy = _MockEpsPool(has_force_max=False)
    mock_opp_flat = _MockOppAdapter(use_pallas=False)
    flat_seen: list[tuple[int, int, int, int]] = []

    def _mock_pack_flat(wb: dict[str, Any]) -> dict[str, Any]:
        spec = (
            int(wb["round_cat"].shape[0]),
            int(wb["event_cat"].shape[1]),
            int(wb["trans_cat"].shape[1]),
            int(wb["action_col"].shape[1]),
        )
        flat_seen.append(spec)
        return {"bsz": spec[0], "max_ev": spec[1], "max_tr": spec[2], "max_act": spec[3]}

    assert _configure_epsilon_pool(mock_pool_legacy, mock_opp_flat) is False
    n_w_flat = _warmup_epsilon_once(
        mock_pool_legacy, mock_opp_flat, (32, 128), is_cpu=False, pack_flat_fn=_mock_pack_flat
    )
    # Without `epsilon_force_max_bucket`, buckets {32, 64, 128} x 3 shapes = 9 launches.
    assert n_w_flat == 9 and len(flat_seen) == 9
    assert all("opp_batch_flat" in lp and "opp_batch_2d" not in lp for lp in mock_opp_flat.launches)

    # Once-per-bucket-signature guard prevents redundant `warmup_buckets` calls across arms 2-4.
    _install_warmup_buckets_once_guard(mock_opp)
    for _ in range(4):
        mock_opp.warmup_buckets((32, 64, 256), (32, 128))
    assert mock_opp.warmup_buckets_calls == 1

    # Verify strict JSON serializability of full attribution & combat payloads (no numpy scalars).
    json.dumps({"decomposition": det_res, "combat": cb_res})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(
        "[eval-east-south-switch-tpu] SELF-TEST PASS (8/8 suites: exact E_East+E_South==Delta "
        "<1e-12, zero-interaction collapse, nonzero interaction recovery, BF16 tok_pub round-wind "
        "decode, quad-clustered/Welch SEs, directional combat B1/B2/B5, mixed-wire zero-copy & "
        f"tail-merge selector, Epsilon-760 Bucket-2 pin & once-only warmup) in {elapsed_ms:.1f} ms"
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=(
            "Report #7 §12 East/South Policy-Switch Causal Attribution (AA/AB/BA/BB) on TPU "
            "with zero C++ edits and exact per-quad Theorem #139 conservation."
        )
    )
    ap.add_argument(
        "--actor-a-ckpt",
        default="",
        help="Incumbent Actor A safetensors checkpoint.",
    )
    ap.add_argument(
        "--actor-b-ckpt",
        default="",
        help="Challenger Actor B safetensors checkpoint.",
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
        help="Fixed external opponent (default: mortal0308).",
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
        help="Force IEEE FP32 precision for opponent.",
    )
    ap.add_argument("--tables", "--assets-dir", dest="tables_dir", default="mahcu/assets")
    ap.add_argument(
        "--games",
        type=int,
        default=4096,
        help="Total games per arm across enabled directions (default: 4096).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=91000,
        help="Mirror-quad CRN seed shared across AA/AB/BA/BB (default: 91000).",
    )
    ap.add_argument(
        "--bidirectional",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Evaluate symmetric 1v3 + 3v1 directions (default: enabled).",
    )
    ap.add_argument(
        "--indep-dir-seeds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use independent 64-bit salt for 3v1 direction (default: enabled).",
    )
    ap.add_argument(
        "--arms",
        default="AA,AB,BA,BB",
        help="Comma-separated switch arms to run (default: AA,AB,BA,BB).",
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
        help="Record 20-ch AIVAT per arm as a companion check (default: enabled).",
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
        help="Save per-quad quads_1v3_p / quads_3v1_p vectors in --json-out.",
    )
    ap.add_argument("--json-out", default="", help="Output path for atomic attribution JSON.")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run pure-CPU (<0.5s) verification of conservation, BF16 decoding, SEs, and routing.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if bool(args.self_test):
        return run_self_test()
    run_east_south_switch_eval(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
