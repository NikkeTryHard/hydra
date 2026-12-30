"""Eval JSON PL120 ledger parsing, paired comparison, and CLI."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, overload

import numpy as np

from hydra3_v8.metrics.pl120.decomp import (
    HYDRA_ARENA_UNIFORM_MEAN,
    PL120_SCALE_FROM_NORM,
    PL120_SCALE_FROM_RAW,
    Pl120Decomposition,
    _to_json_value,
    decompose_pl120_from_rank_probs,
)


def _as_vec4(val: Any) -> np.ndarray | None:
    if isinstance(val, (Sequence, np.ndarray)) and not isinstance(val, (str, bytes, bytearray)):
        try:
            arr = np.asarray(val, dtype=np.float64)
        except (TypeError, ValueError):
            return None
        if arr.ndim == 1 and arr.shape == (4,) and bool(np.all(np.isfinite(arr))):
            return arr
    return None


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
