"""Exact 3-Threshold PL120 Decomposition & 4x4 Assignment-Family Critic Primitive.

Pure-NumPy implementations of Hydra3 v8 Deep Report #5 (§1.1, §1.3, §8.2),
backed 1:1 by Lean 4 Theorems 89 and 90:

1. Theorem 89 (`decompose_pl120_from_rank_probs`, `decompose_eval_json`, `compare_eval_jsons`):
   For Hydra's Arena utility `u = (1.0, 0.6, 0.0, -1.2)` (uniform mean `0.1`, sum `0.4`),
   `PL120(P) = 100 * (u @ P - 0.1) = 120 * (PL120_RAW_WEIGHTS @ P) = 90*P_1 + 50*P_2 - 10*P_3 - 130*P_4`
   decomposes identically into:
       40 * (P_1 - 0.25) + 60 * ((P_1 + P_2) - 0.50) - 120 * (P_4 - 0.25).

2. Theorem 90 (`assignment_perm24_probs`, `assignment_rank_marginals`,
   `assignment_cross_entropy_and_grad`):
   Parameterizes `P(sigma) proportional to exp(sum_i A[i, sigma(i)])` over all 24 permutations
   `sigma in S_4`, giving doubly-stochastic marginals `M`, constant-sum utilities `V = M @ u`
   (`sum_i V_i == 0.4`), exact analytical gradient `dL/dA = M - target_marginal`, and exact
   9-DoF row/column gauge invariance under `A' = A + row[:, None] + col[None, :]`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, overload

import numpy as np

HYDRA_ARENA_UTILITY: np.ndarray = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64)
HYDRA_ARENA_CONSTANT_SUM: float = 0.4
HYDRA_ARENA_UNIFORM_MEAN: float = 0.1

# Exact evaluator weights matching `v72_eval_stats_internal.hpp` and `eval_ext_tpu.py`:
#   arena_pl120 = 120 * (PL120_RAW_WEIGHTS @ P) = 100 * (HYDRA_ARENA_UTILITY @ P - 0.1).
PL120_RAW_WEIGHTS: np.ndarray = np.array(
    [0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0], dtype=np.float64
)
PL120_WEIGHTS: np.ndarray = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
PL120_SCALE_FROM_NORM: float = 100.0
PL120_SCALE_FROM_RAW: float = 120.0
PL120_FIRST_COEFF: float = 40.0
PL120_TOP2_COEFF: float = 60.0
PL120_AVOID4_COEFF: float = -120.0

# Lexicographic seat-to-rank bijections `sigma: {0,1,2,3} -> {0,1,2,3}` (`S4_PERMS[k][seat] = rank`).
S4_PERMS: tuple[tuple[int, int, int, int], ...] = tuple(
    (int(p[0]), int(p[1]), int(p[2]), int(p[3])) for p in itertools.permutations(range(4))
)
_S4_PERMS_ARR: np.ndarray = np.asarray(S4_PERMS, dtype=np.intp)
_S4_R0, _S4_R1, _S4_R2, _S4_R3 = (
    _S4_PERMS_ARR[:, 0],
    _S4_PERMS_ARR[:, 1],
    _S4_PERMS_ARR[:, 2],
    _S4_PERMS_ARR[:, 3],
)


def _build_s4_perm_matrices() -> np.ndarray:
    mats = np.zeros((24, 4, 4), dtype=np.float64)
    for k, perm in enumerate(S4_PERMS):
        for seat, rank in enumerate(perm):
            mats[k, seat, rank] = 1.0
    mats.setflags(write=False)
    return mats


S4_PERM_MATRICES: np.ndarray = _build_s4_perm_matrices()
_S4_PERM_FLAT: np.ndarray = S4_PERM_MATRICES.reshape(24, 16)
_S4_PERM_FLAT.setflags(write=False)
HYDRA_ARENA_UTILITY.setflags(write=False)
PL120_RAW_WEIGHTS.setflags(write=False)
PL120_WEIGHTS.setflags(write=False)


def _to_json_value(val: Any) -> Any:
    if hasattr(val, "to_dict"):
        return val.to_dict()
    if isinstance(val, np.ndarray):
        return float(val) if val.ndim == 0 else val.tolist()
    return val


def _as_vec4(val: Any) -> np.ndarray | None:
    if isinstance(val, (Sequence, np.ndarray)) and not isinstance(val, (str, bytes, bytearray)):
        try:
            arr = np.asarray(val, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if arr.ndim == 1 and arr.shape == (4,) and bool(np.all(np.isfinite(arr))):
            return arr
    return None


@dataclass(frozen=True, slots=True)
class Pl120Decomposition:
    """Exact 3-threshold decomposition of Arena PL120 (Deep Report #5 §1.1, Lean Thm 89)."""

    pl120_first: np.ndarray
    pl120_top2: np.ndarray
    pl120_avoid4: np.ndarray
    pl120_total: np.ndarray
    rank_probs: np.ndarray
    identity_abs_err: np.ndarray
    max_identity_abs_err: float

    @property
    def first(self) -> np.ndarray:
        return self.pl120_first

    @property
    def top2(self) -> np.ndarray:
        return self.pl120_top2

    @property
    def avoid4(self) -> np.ndarray:
        return self.pl120_avoid4

    @property
    def total(self) -> np.ndarray:
        return self.pl120_total

    def to_dict(self) -> dict[str, Any]:
        return {
            "first": _to_json_value(self.pl120_first),
            "top2": _to_json_value(self.pl120_top2),
            "avoid4": _to_json_value(self.pl120_avoid4),
            "total": _to_json_value(self.pl120_total),
            "rank_probs": self.rank_probs.tolist(),
            "max_identity_abs_err": float(self.max_identity_abs_err),
        }


def decompose_pl120_from_rank_probs(
    rank_probs: np.ndarray | Sequence[float],
    *,
    sum_tol: float = 1.0e-5,
    identity_tol: float = 1.0e-12,
    check_nonnegative: bool = False,
) -> Pl120Decomposition:
    """Decompose `[4]` or `[..., 4]` rank distribution `P` into exact 3-threshold PL120 terms."""
    if sum_tol < 0.0 or not math.isfinite(sum_tol):
        raise ValueError(f"sum_tol must be finite and >= 0, got {sum_tol}")
    if identity_tol <= 0.0 or not math.isfinite(identity_tol):
        raise ValueError(f"identity_tol must be finite and > 0, got {identity_tol}")

    p = np.asarray(rank_probs, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] != 4:
        raise ValueError(f"Expected rank_probs with trailing dim 4, got shape {p.shape}")
    if not bool(np.all(np.isfinite(p))):
        raise ValueError("rank_probs contains non-finite values")

    if p.size > 0:
        max_sum_err = float(np.max(np.abs(np.sum(p, axis=-1) - 1.0)))
        if max_sum_err > sum_tol:
            raise ValueError(
                f"rank_probs must sum to 1 within {sum_tol:.1e}; max |sum(P) - 1| = {max_sum_err:.3e}"
            )
        if check_nonnegative:
            min_val = float(np.min(p))
            if min_val < -sum_tol:
                raise ValueError(f"rank_probs contains negative entry {min_val:.3e} below -sum_tol")

    p1, p2, p3, p4 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    # Exact integer-coefficient expansion of `100.0 * (1.0*p1 + 0.6*p2 + 0.0*p3 - 1.2*p4 - 0.1)`,
    # matching `120.0 * (PL120_RAW_WEIGHTS @ P)` on `sum(P) == 1` with zero binary-fraction drift.
    pl120_total = np.asarray(
        100.0 * p1 + 60.0 * p2 + 0.0 * p3 - 120.0 * p4 - 10.0, dtype=np.float64
    )
    pl120_first = np.asarray(PL120_FIRST_COEFF * (p1 - 0.25), dtype=np.float64)
    pl120_top2 = np.asarray(PL120_TOP2_COEFF * ((p1 + p2) - 0.50), dtype=np.float64)
    pl120_avoid4 = np.asarray(PL120_AVOID4_COEFF * (p4 - 0.25), dtype=np.float64)

    identity_err = np.asarray(
        np.abs(pl120_total - (pl120_first + pl120_top2 + pl120_avoid4)), dtype=np.float64
    )
    max_err = float(np.max(identity_err)) if identity_err.size > 0 else 0.0
    if max_err >= identity_tol:
        raise ValueError(
            f"Exact 3-threshold PL120 identity violated: max_abs_err={max_err:.3e} >= {identity_tol:.1e}"
        )

    return Pl120Decomposition(
        pl120_first=pl120_first,
        pl120_top2=pl120_top2,
        pl120_avoid4=pl120_avoid4,
        pl120_total=pl120_total,
        rank_probs=p.copy(),
        identity_abs_err=identity_err,
        max_identity_abs_err=max_err,
    )


def recover_raw_rank_probs_from_eval_dict(record: Mapping[str, Any]) -> np.ndarray | None:
    """Recover pre-AIVAT raw `[P_1, P_2, P_3, P_4]` from a Hydra3 eval JSON dict.

    Checks `raw_rank_rates`, direct `rank_rates` when `aivat_applied` is False, exact closed-form
    4x4 inversion of `(1, raw_mean_rank, raw_pt_7d, 120*raw_arena_pl_raw)` (det = -1800) used by
    `eval_ext_tpu.py` and `v72_eval.cu`, and normalized `rank_counts`/`placements_first_to_fourth`.
    """
    explicit = _as_vec4(record.get("raw_rank_rates"))
    if explicit is not None:
        return explicit

    aivat_applied = bool(record.get("aivat_applied", record.get("use_aivat", False)))
    if not aivat_applied:
        direct = _as_vec4(record.get("rank_rates"))
        if direct is not None:
            return direct

    raw_mr = record.get("raw_mean_rank")
    raw_p7 = record.get("raw_pt_7d")
    raw_pl_raw = record.get("raw_arena_pl_raw")
    if raw_mr is not None and raw_p7 is not None and raw_pl_raw is not None:
        r, p7, pl = float(raw_mr), float(raw_p7), PL120_SCALE_FROM_RAW * float(raw_pl_raw)
        if math.isfinite(r) and math.isfinite(p7) and math.isfinite(pl):
            return np.array(
                [
                    4.0 - 1.5 * r + (p7 / 30.0) - (pl / 20.0),
                    -3.5 + 1.5 * r - (7.0 * p7 / 90.0) + (pl / 10.0),
                    -1.0 + 0.5 * r + (p7 / 18.0) - (pl / 20.0),
                    1.5 - 0.5 * r - (p7 / 90.0),
                ],
                dtype=np.float64,
            )

    for count_key in ("rank_counts", "placements_first_to_fourth"):
        c_arr = _as_vec4(record.get(count_key))
        if c_arr is not None:
            tot = float(np.sum(c_arr))
            if tot > 0.0:
                return c_arr / tot
    return None


@dataclass(frozen=True, slots=True)
class EvalJsonPl120Breakdown:
    """Structured 3-threshold PL120 breakdown parsed from a Hydra3 eval JSON."""

    path: str | None
    aivat_applied: bool
    games: int | None
    seed: int | None
    opp_type: str | None
    cand_ckpt: str | None
    saved_aivat_pl120: float | None
    saved_aivat_pl120_se: float | None
    saved_raw_pl120: float | None
    saved_raw_pl120_se: float | None
    aivat: Pl120Decomposition | None
    raw: Pl120Decomposition | None
    primary: Pl120Decomposition
    dir_1v3: Pl120Decomposition | None
    dir_3v1_opp: Pl120Decomposition | None
    aivat_vs_saved_abs_err: float | None
    raw_vs_saved_abs_err: float | None

    @property
    def first(self) -> float:
        return float(self.primary.pl120_first)

    @property
    def top2(self) -> float:
        return float(self.primary.pl120_top2)

    @property
    def avoid4(self) -> float:
        return float(self.primary.pl120_avoid4)

    @property
    def total(self) -> float:
        return float(self.primary.pl120_total)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class EvalJsonPairedDiff:
    """3-threshold PL120 component diff and exact paired-quad SE for `A - B`."""

    a: EvalJsonPl120Breakdown
    b: EvalJsonPl120Breakdown
    diff_first: float
    diff_top2: float
    diff_avoid4: float
    diff_total: float
    raw_diff_first: float | None
    raw_diff_top2: float | None
    raw_diff_avoid4: float | None
    raw_diff_total: float | None
    pairing_valid: bool
    paired_n_quads: int | None
    paired_aivat_diff: float | None
    paired_aivat_se: float | None
    paired_raw_diff: float | None
    paired_raw_se: float | None

    def to_dict(self) -> dict[str, Any]:
        return {f.name: _to_json_value(getattr(self, f.name)) for f in fields(self)}


def _load_eval_record(
    source: str | Path | Mapping[str, Any],
    *,
    subkey: str | None = None,
) -> tuple[Mapping[str, Any], str | None]:
    if isinstance(source, Mapping):
        root, path_str = source, None
    else:
        p = Path(source)
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise TypeError(f"Eval JSON at {p} must contain a top-level object")
        root, path_str = loaded, str(p)
    if subkey is None:
        return root, path_str
    sub = root.get(subkey)
    if not isinstance(sub, Mapping):
        raise KeyError(f"Subkey {subkey!r} not found or not a dict in eval record {path_str!r}")
    return sub, path_str


def _extract_saved_pl120(record: Mapping[str, Any]) -> tuple[float | None, float | None]:
    for val_k, se_k in (
        ("aivat_arena_pl120", "aivat_arena_pl120_se"),
        ("arena_pl120", "arena_pl120_se"),
    ):
        val = record.get(val_k)
        if val is not None:
            se = record.get(se_k)
            return float(val), (float(se) if se is not None else None)
    pl_raw = record.get("arena_pl_raw")
    if pl_raw is not None:
        se_raw = record.get("arena_pl_raw_se")
        return (
            PL120_SCALE_FROM_RAW * float(pl_raw),
            (PL120_SCALE_FROM_RAW * float(se_raw) if se_raw is not None else None),
        )
    pl_norm = record.get("arena_pl_norm")
    if pl_norm is not None:
        se_norm = record.get("arena_pl_norm_se")
        return (
            PL120_SCALE_FROM_NORM * (float(pl_norm) - HYDRA_ARENA_UNIFORM_MEAN),
            (PL120_SCALE_FROM_NORM * float(se_norm) if se_norm is not None else None),
        )
    return None, None


def _decompose_eval_record(
    record: Mapping[str, Any],
    *,
    path_str: str | None,
) -> EvalJsonPl120Breakdown:
    aivat_applied = bool(record.get("aivat_applied", record.get("use_aivat", False)))
    rr = _as_vec4(record.get("rank_rates"))
    aivat_dec = decompose_pl120_from_rank_probs(rr) if (aivat_applied and rr is not None) else None

    raw_probs = recover_raw_rank_probs_from_eval_dict(record)
    raw_dec = decompose_pl120_from_rank_probs(raw_probs) if raw_probs is not None else None

    if aivat_dec is not None:
        primary = aivat_dec
    elif raw_dec is not None:
        primary = raw_dec
    elif rr is not None:
        primary = decompose_pl120_from_rank_probs(rr)
    else:
        raise ValueError(
            f"Eval record ({path_str or '<dict>'}) lacks rank_rates and recoverable raw rank metrics"
        )

    def _sub_decomp(key: str) -> Pl120Decomposition | None:
        sub = record.get(key)
        sub_rr = _as_vec4(sub.get("rank_rates")) if isinstance(sub, Mapping) else None
        return decompose_pl120_from_rank_probs(sub_rr) if sub_rr is not None else None

    saved_aivat_pl120, saved_aivat_se = _extract_saved_pl120(record)
    raw_pl_raw = record.get("raw_arena_pl_raw")
    raw_pl_raw_se = record.get("raw_arena_pl_raw_se")
    saved_raw_pl120 = (
        PL120_SCALE_FROM_RAW * float(raw_pl_raw)
        if raw_pl_raw is not None
        else (None if aivat_applied else saved_aivat_pl120)
    )
    saved_raw_se = (
        PL120_SCALE_FROM_RAW * float(raw_pl_raw_se)
        if raw_pl_raw_se is not None
        else (None if aivat_applied else saved_aivat_se)
    )

    aivat_err = (
        abs(float(aivat_dec.pl120_total) - saved_aivat_pl120)
        if (aivat_dec is not None and saved_aivat_pl120 is not None)
        else None
    )
    raw_err = (
        abs(float(raw_dec.pl120_total) - saved_raw_pl120)
        if (raw_dec is not None and saved_raw_pl120 is not None)
        else None
    )

    games_raw = record.get("games_completed", record.get("games"))
    seed_raw = record.get("seed")
    opp_raw = record.get("opp_type")
    ckpt_raw = record.get("cand_ckpt")
    return EvalJsonPl120Breakdown(
        path=path_str,
        aivat_applied=aivat_applied,
        games=int(games_raw) if games_raw is not None else None,
        seed=int(seed_raw) if seed_raw is not None else None,
        opp_type=str(opp_raw) if opp_raw is not None else None,
        cand_ckpt=str(ckpt_raw) if ckpt_raw is not None else None,
        saved_aivat_pl120=saved_aivat_pl120,
        saved_aivat_pl120_se=saved_aivat_se,
        saved_raw_pl120=saved_raw_pl120,
        saved_raw_pl120_se=saved_raw_se,
        aivat=aivat_dec,
        raw=raw_dec,
        primary=primary,
        dir_1v3=_sub_decomp("dir_1v3"),
        dir_3v1_opp=_sub_decomp("dir_3v1_opp"),
        aivat_vs_saved_abs_err=aivat_err,
        raw_vs_saved_abs_err=raw_err,
    )


def _paired_quad_stats(
    rec_a: Mapping[str, Any],
    rec_b: Mapping[str, Any],
    field: str,
) -> tuple[int, float, float] | None:
    va, vb = rec_a.get(field), rec_b.get(field)
    if not isinstance(va, list) or not isinstance(vb, list) or len(va) < 2 or len(va) != len(vb):
        return None
    arr_a = np.asarray(va, dtype=np.float64)
    arr_b = np.asarray(vb, dtype=np.float64)
    if not (bool(np.all(np.isfinite(arr_a))) and bool(np.all(np.isfinite(arr_b)))):
        return None
    diffs = arr_a - arr_b
    n = int(diffs.shape[0])
    return n, float(np.mean(diffs)), float(np.std(diffs, ddof=1) / math.sqrt(float(n)))


def compare_eval_jsons(
    eval_a: str | Path | Mapping[str, Any],
    eval_b: str | Path | Mapping[str, Any],
    *,
    subkey: str | None = None,
    allow_meta_mismatch: bool = False,
    require_paired_quads: bool = False,
) -> EvalJsonPairedDiff:
    """Compute exact 3-threshold PL120 component diff and paired-quad SE for `eval_a - eval_b`."""
    rec_a, path_a = _load_eval_record(eval_a, subkey=subkey)
    rec_b, path_b = _load_eval_record(eval_b, subkey=subkey)
    br_a = _decompose_eval_record(rec_a, path_str=path_a)
    br_b = _decompose_eval_record(rec_b, path_str=path_b)

    if br_a.raw is not None and br_b.raw is not None:
        raw_df: float | None = float(br_a.raw.pl120_first) - float(br_b.raw.pl120_first)
        raw_dt2: float | None = float(br_a.raw.pl120_top2) - float(br_b.raw.pl120_top2)
        raw_da4: float | None = float(br_a.raw.pl120_avoid4) - float(br_b.raw.pl120_avoid4)
        raw_dtot: float | None = float(br_a.raw.pl120_total) - float(br_b.raw.pl120_total)
    else:
        raw_df = raw_dt2 = raw_da4 = raw_dtot = None

    meta_ok = all(
        rec_a.get(k) == rec_b.get(k)
        for k in ("seed", "opp_type", "bidirectional", "indep_dir_seeds")
    )
    paired_n: int | None = None
    paired_aivat_diff: float | None = None
    paired_aivat_se: float | None = None
    paired_raw_diff: float | None = None
    paired_raw_se: float | None = None
    pairing_valid = False
    if meta_ok or allow_meta_mismatch:
        st_aivat = _paired_quad_stats(rec_a, rec_b, "quad_pl120_net")
        st_raw = _paired_quad_stats(rec_a, rec_b, "quad_raw_pl120_net")
        if st_aivat is not None:
            paired_n, paired_aivat_diff, paired_aivat_se = st_aivat
            pairing_valid = True
        if st_raw is not None:
            n_r, paired_raw_diff, paired_raw_se = st_raw
            paired_n = n_r if paired_n is None else paired_n
            pairing_valid = True

    if require_paired_quads and not pairing_valid:
        raise ValueError(
            "Paired quad arrays unavailable or eval metadata mismatched "
            f"(meta_ok={meta_ok}, allow_meta_mismatch={allow_meta_mismatch})"
        )

    return EvalJsonPairedDiff(
        a=br_a,
        b=br_b,
        diff_first=br_a.first - br_b.first,
        diff_top2=br_a.top2 - br_b.top2,
        diff_avoid4=br_a.avoid4 - br_b.avoid4,
        diff_total=br_a.total - br_b.total,
        raw_diff_first=raw_df,
        raw_diff_top2=raw_dt2,
        raw_diff_avoid4=raw_da4,
        raw_diff_total=raw_dtot,
        pairing_valid=pairing_valid,
        paired_n_quads=paired_n,
        paired_aivat_diff=paired_aivat_diff,
        paired_aivat_se=paired_aivat_se,
        paired_raw_diff=paired_raw_diff,
        paired_raw_se=paired_raw_se,
    )


@overload
def decompose_eval_json(
    json_path: str | Path | Mapping[str, Any],
    compare_to: None = None,
    *,
    subkey: str | None = None,
    allow_meta_mismatch: bool = False,
    require_paired_quads: bool = False,
) -> EvalJsonPl120Breakdown: ...


@overload
def decompose_eval_json(
    json_path: str | Path | Mapping[str, Any],
    compare_to: str | Path | Mapping[str, Any],
    *,
    subkey: str | None = None,
    allow_meta_mismatch: bool = False,
    require_paired_quads: bool = False,
) -> EvalJsonPairedDiff: ...


def decompose_eval_json(
    json_path: str | Path | Mapping[str, Any],
    compare_to: str | Path | Mapping[str, Any] | None = None,
    *,
    subkey: str | None = None,
    allow_meta_mismatch: bool = False,
    require_paired_quads: bool = False,
) -> EvalJsonPl120Breakdown | EvalJsonPairedDiff:
    """Decompose a Hydra3 eval JSON (or paired diff vs `compare_to`) into 3-threshold PL120 terms."""
    if compare_to is not None:
        return compare_eval_jsons(
            json_path,
            compare_to,
            subkey=subkey,
            allow_meta_mismatch=allow_meta_mismatch,
            require_paired_quads=require_paired_quads,
        )
    rec, path_str = _load_eval_record(json_path, subkey=subkey)
    return _decompose_eval_record(rec, path_str=path_str)


def _validate_score_matrix(A: np.ndarray | Sequence[Any]) -> np.ndarray:
    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[-2:] != (4, 4):
        raise ValueError(f"Expected score matrix A with shape [..., 4, 4], got {arr.shape}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Score matrix A contains non-finite values")
    return arr


def project_assignment_gauge(A: np.ndarray | Sequence[Any]) -> np.ndarray:
    """Project `[..., 4, 4]` matrix `A` orthogonally onto the 9-DoF double-centered subspace."""
    arr = _validate_score_matrix(A)
    return (
        arr
        - np.mean(arr, axis=-1, keepdims=True)
        - np.mean(arr, axis=-2, keepdims=True)
        + np.mean(arr, axis=(-2, -1), keepdims=True)
    )


def _perm24_scores_and_lse(
    A_centered: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    scores = (
        A_centered[..., 0, _S4_R0]
        + A_centered[..., 1, _S4_R1]
        + A_centered[..., 2, _S4_R2]
        + A_centered[..., 3, _S4_R3]
    )
    max_s = np.max(scores, axis=-1, keepdims=True)
    shifted_log_z = np.log(np.sum(np.exp(scores - max_s), axis=-1, keepdims=True))
    log_probs = scores - (max_s + shifted_log_z)
    return scores, max_s[..., 0], shifted_log_z[..., 0], log_probs


def assignment_perm24_probs(A: np.ndarray | Sequence[Any]) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized exact 24-permutation `(log_probs, probs)` for `[..., 4, 4]` matrix `A`."""
    _, _, _, log_probs = _perm24_scores_and_lse(project_assignment_gauge(A))
    return log_probs, np.exp(log_probs)


def assignment_rank_marginals(
    A: np.ndarray | Sequence[Any],
    *,
    utility: np.ndarray | Sequence[float] = HYDRA_ARENA_UTILITY,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact doubly-stochastic `4x4` marginals `M` and constant-sum utilities `V = M @ u`."""
    u = np.asarray(utility, dtype=np.float64)
    if u.ndim != 1 or u.shape != (4,) or not bool(np.all(np.isfinite(u))):
        raise ValueError(f"Expected finite 1D utility vector of shape (4,), got {u.shape}")
    a_arr = _validate_score_matrix(A)
    _, probs = assignment_perm24_probs(a_arr)
    marginals = (probs @ _S4_PERM_FLAT).reshape((*a_arr.shape[:-2], 4, 4))
    return marginals, np.asarray(marginals @ u, dtype=np.float64)


def _resolve_target_marginal(
    target: np.ndarray | Sequence[Any] | int,
    batch_shape: tuple[int, ...],
    *,
    marginal_tol: float,
) -> np.ndarray:
    t_arr = np.asarray(target)

    if t_arr.shape == batch_shape:
        if not np.issubdtype(t_arr.dtype, np.integer) or t_arr.dtype == np.bool_:
            raise ValueError(
                f"Permutation index target with shape {t_arr.shape} must have integer dtype, "
                f"got {t_arr.dtype}"
            )
        idx = t_arr.astype(np.intp)
        if idx.size > 0 and (int(np.min(idx)) < 0 or int(np.max(idx)) >= 24):
            raise ValueError("Permutation index target must lie in 0..23")
        return S4_PERM_MATRICES[idx].copy()

    if t_arr.shape == (*batch_shape, 4):
        if not np.issubdtype(t_arr.dtype, np.integer) or t_arr.dtype == np.bool_:
            raise ValueError(
                f"Permutation vector target with shape {t_arr.shape} must have integer dtype, "
                f"got {t_arr.dtype}"
            )
        sig = t_arr.astype(np.intp)
        if sig.size > 0 and (int(np.min(sig)) < 0 or int(np.max(sig)) >= 4):
            raise ValueError("Permutation vector entries must lie in 0..3")
        marginal = (sig[..., :, None] == np.arange(4, dtype=np.intp)).astype(np.float64)
        if sig.size > 0 and not bool(np.all(np.sum(marginal, axis=-2) == 1.0)):
            raise ValueError(
                "Permutation vector target must be a bijection of {0, 1, 2, 3} per batch item"
            )
        return marginal

    if t_arr.shape == (*batch_shape, 24):
        q = np.asarray(t_arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(q))):
            raise ValueError("24-permutation target distribution contains non-finite values")
        if q.size > 0:
            if float(np.min(q)) < -marginal_tol:
                raise ValueError("24-permutation target distribution contains negative entries")
            if float(np.max(np.abs(np.sum(q, axis=-1) - 1.0))) > marginal_tol:
                raise ValueError("24-permutation target distribution must sum to 1 along last axis")
        return (q @ _S4_PERM_FLAT).reshape((*batch_shape, 4, 4))

    if t_arr.shape == (*batch_shape, 4, 4):
        m_tgt = np.asarray(t_arr, dtype=np.float64)
        if not bool(np.all(np.isfinite(m_tgt))):
            raise ValueError("Target marginal matrix contains non-finite values")
        if m_tgt.size > 0:
            if float(np.min(m_tgt)) < -marginal_tol or float(np.max(m_tgt)) > 1.0 + marginal_tol:
                raise ValueError("Target marginal matrix entries must lie in [0, 1]")
            row_err = float(np.max(np.abs(np.sum(m_tgt, axis=-1) - 1.0)))
            col_err = float(np.max(np.abs(np.sum(m_tgt, axis=-2) - 1.0)))
            if row_err > marginal_tol or col_err > marginal_tol:
                raise ValueError(
                    f"Target marginal matrix must be doubly stochastic within {marginal_tol:.1e}; "
                    f"max row err={row_err:.3e}, max col err={col_err:.3e}"
                )
        return m_tgt

    raise ValueError(
        f"Unsupported target shape {t_arr.shape} for batch_shape {batch_shape}; expected "
        f"{batch_shape} (perm idx), {(*batch_shape, 4)} (perm vec), "
        f"{(*batch_shape, 24)} (perm24 probs), or {(*batch_shape, 4, 4)} (4x4 marginal)"
    )


def assignment_cross_entropy_and_grad(
    A: np.ndarray | Sequence[Any],
    target_perm_or_marginal: np.ndarray | Sequence[Any] | int,
    *,
    marginal_tol: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact assignment-family NLL and analytical gradient `dL/dA = M - target_marginal`.

    Accepts `target_perm_or_marginal` as `(*batch,)` perm index in `0..23`, `(*batch, 4)`
    seat-to-rank permutation bijection, `(*batch, 24)` soft distribution over `S_4`, or
    `(*batch, 4, 4)` doubly-stochastic marginal matrix. Strictly invariant under 7-DoF
    row/column gauge shifts `A' = A + row[:, None] + col[None, :]`.
    """
    if marginal_tol < 0.0 or not math.isfinite(marginal_tol):
        raise ValueError(f"marginal_tol must be finite and >= 0, got {marginal_tol}")

    a_arr = _validate_score_matrix(A)
    batch_shape = a_arr.shape[:-2]
    target_marginal = _resolve_target_marginal(
        target_perm_or_marginal, batch_shape, marginal_tol=marginal_tol
    )

    a_centered = project_assignment_gauge(a_arr)
    _, max_s, shifted_log_z, log_probs = _perm24_scores_and_lse(a_centered)
    marginals = (np.exp(log_probs) @ _S4_PERM_FLAT).reshape((*batch_shape, 4, 4))

    # Sum rows left-to-right to match `_perm24_scores_and_lse` addition order, eliminating
    # 1-ULP associative drift at |A| ~ 1e4, and clamp tiny negative roundoff to 0.0.
    row_dots = np.sum(a_centered * target_marginal, axis=-1)
    target_score = ((row_dots[..., 0] + row_dots[..., 1]) + row_dots[..., 2]) + row_dots[..., 3]
    loss = np.asarray(np.maximum(0.0, shifted_log_z + (max_s - target_score)), dtype=np.float64)
    grad = np.asarray(marginals - target_marginal, dtype=np.float64)
    return loss, grad


def main(argv: Sequence[str] | None = None) -> int:
    """CLI helper to print exact 3-threshold PL120 breakdown (and optional paired diff)."""
    ap = argparse.ArgumentParser(
        description="Exact 3-threshold PL120 decomposition for Hydra3 eval JSONs (Report #5 §1.1)"
    )
    ap.add_argument("eval_a", type=Path, help="Primary Hydra3 eval JSON path")
    ap.add_argument(
        "eval_b", type=Path, nargs="?", default=None, help="Optional baseline eval JSON"
    )
    ap.add_argument("--subkey", type=str, default=None, help="Optional nested eval block key")
    ap.add_argument("--allow-meta-mismatch", action="store_true")
    args = ap.parse_args(argv)

    if args.eval_b is None:
        print(json.dumps(decompose_eval_json(args.eval_a, subkey=args.subkey).to_dict(), indent=2))
    else:
        res_pair = decompose_eval_json(
            args.eval_a,
            args.eval_b,
            subkey=args.subkey,
            allow_meta_mismatch=bool(args.allow_meta_mismatch),
        )
        print(json.dumps(res_pair.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
