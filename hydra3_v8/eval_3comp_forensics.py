"""Report #5/#7 3-Component Placement, 1v3-vs-3v1, Frequency-Severity & Paired-Quad Forensics.

Pure-FP64 NumPy + stdlib library & CLI (zero JAX/GPU/TPU/SciPy imports) covering Report #5 §1.1
(Lean Thm 89), Report #7 §1.1 (Thm 135), §2.1 (Thm 138), §2.2 (Thms 136-137), paired-quad stats,
Cochran's Q heterogeneity, and read-only Markdown summaries for eval_tpu_v72 / search_v8_tpu JSONs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np

_STARTED_4TH, _SQRT2, _NORM = "started_4th", math.sqrt(2.0), NormalDist()


def _chi2_sf(q: float, df: int) -> float:
    """Exact chi-square survival P(chi^2_df >= q) via exp(-q/2), erfc, and upper gamma Q(a, x)."""
    if df < 1 or not (math.isfinite(q) and q >= 0.0):
        raise ValueError(f"Expected df >= 1 and finite q >= 0, got df={df}, q={q}")
    if q == 0.0:
        return 1.0
    if df <= 2:
        return math.exp(-0.5 * q) if df == 2 else math.erfc(math.sqrt(0.5 * q))
    a, x = 0.5 * float(df), 0.5 * q
    log_p = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        ap, term, tot = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap, term = ap + 1.0, term * x / (ap + 1.0)
            tot += term
            if abs(term) <= abs(tot) * 1.0e-15:
                break
        return min(1.0, max(0.0, 1.0 - (0.0 if log_p < -745.0 else tot * math.exp(log_p))))
    fpmin, b = 1.0e-300, x + 1.0 - a
    c, d, h = 1.0 / fpmin, 1.0 / b, 1.0 / b
    for i in range(1, 1001):
        an, b = -float(i) * (float(i) - a), b + 2.0
        d = 1.0 / (fpmin if abs(nd := an * d + b) < fpmin else nd)
        c = fpmin if abs(nc := b + an / c) < fpmin else nc
        h *= (delta := d * c)
        if abs(delta - 1.0) <= 1.0e-15:
            break
    return 0.0 if log_p < -745.0 else min(1.0, max(0.0, math.exp(log_p) * h))


def _finite_1d(arr: Any, name: str, *, min_len: int = 1) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 1 or out.size < min_len or not bool(np.all(np.isfinite(out))):
        raise ValueError(f"{name} must be finite 1D with len >= {min_len}, got {out.shape}")
    return out


@dataclass(frozen=True, slots=True)
class PlacementDecomp:
    """Exact 3-component PL120 decomposition (Report #5 §1.1, Lean Theorem 89)."""

    first: np.ndarray
    top2: np.ndarray
    avoid4: np.ndarray
    total: np.ndarray
    rank_probs: np.ndarray
    max_abs_err: float


def decompose_pl120_from_rank_probs(
    p_rank: np.ndarray | Sequence[Any], *, sum_tol: float = 1.0e-5, identity_tol: float = 1.0e-12
) -> PlacementDecomp:
    """Decompose `[4]` or `[..., 4]` rank probs into exact 1st / Top2 / Avoid4 PL120 terms."""
    if not (math.isfinite(sum_tol) and sum_tol >= 0.0):
        raise ValueError(f"sum_tol must be finite and >= 0, got {sum_tol}")
    if not (math.isfinite(identity_tol) and identity_tol > 0.0):
        raise ValueError(f"identity_tol must be finite and > 0, got {identity_tol}")
    p = np.asarray(p_rank, dtype=np.float64)
    if p.ndim < 1 or p.shape[-1] != 4 or not bool(np.all(np.isfinite(p))):
        raise ValueError(f"p_rank must be finite with trailing dim 4, got shape {p.shape}")
    if p.size > 0:
        if float(np.min(p)) < 0.0:
            raise ValueError(f"p_rank entries must be >= 0, got min {float(np.min(p)):.3e}")
        sums = np.sum(p, axis=-1, keepdims=True)
        if float(np.max(np.abs(sums - 1.0))) > sum_tol:
            raise ValueError(f"p_rank must sum to 1 within {sum_tol:.1e}")
        p = p / sums
    else:
        p = p.copy()
    p1, p2, p4 = p[..., 0], p[..., 1], p[..., 3]
    first, top2 = np.asarray(40.0 * (p1 - 0.25)), np.asarray(60.0 * (p1 + p2 - 0.50))
    avoid4 = np.asarray(-120.0 * (p4 - 0.25))
    total, ref = np.asarray(first + top2 + avoid4), 100.0 * (p1 + 0.6 * p2 - 1.2 * p4 - 0.1)
    max_err = float(np.max(np.abs(total - ref))) if total.size > 0 else 0.0
    if max_err > identity_tol:
        raise ValueError(f"PL120 3-component identity error {max_err:.3e} > {identity_tol:.1e}")
    return PlacementDecomp(first, top2, avoid4, total, p, max_err)


def raw_bidirectional_avoid4_from_counts(f1: int, f3: int, n_per_dir: int) -> float:
    """Exact bidirectional raw Avoid4 `-(60 / N) * (f1 + f3 - N)` (Report #7 §1.1, Thm 135)."""
    vals: list[int] = []
    for name, v in (("f1", f1), ("f3", f3), ("n_per_dir", n_per_dir)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError(f"{name} must be an integer, got {type(v).__name__}")
        vals.append(int(v))
    i_f1, i_f3, i_n = vals
    if i_n < 1 or not (0 <= i_f1 <= i_n) or not (0 <= i_f3 <= i_n):
        raise ValueError(f"Invalid counts: require n_per_dir>=1 and 0<=f1,f3<=n, got {vals}")
    return -(60.0 / float(i_n)) * float(i_f1 + i_f3 - i_n)


@dataclass(frozen=True, slots=True)
class FreqSeverityDecomp:
    """Exact symmetric frequency-severity decomposition (Report #7 §2.1, Lean Theorem 138)."""

    delta: float
    exposure: float
    severity: float
    exposure_share: float
    severity_share: float
    abs_err: float


def symmetric_freq_severity_decomp(
    d0: float, r0: float, d1: float, r1: float
) -> FreqSeverityDecomp:
    """Decompose `d1*r1 - d0*r0` symmetrically into exposure and severity terms."""
    fd0, fr0, fd1, fr1 = float(d0), float(r0), float(d1), float(r1)
    if not all(math.isfinite(x) for x in (fd0, fr0, fd1, fr1)):
        raise ValueError("d0, r0, d1, r1 must all be finite")
    delta = fd1 * fr1 - fd0 * fr0
    exposure, severity = (fd1 - fd0) * 0.5 * (fr1 + fr0), (fr1 - fr0) * 0.5 * (fd1 + fd0)
    abs_err = abs((exposure + severity) - delta)
    tol = 1.0e-14 * max(1.0, abs(fd0 * fr0), abs(fd1 * fr1))
    rev_e, rev_s = (fd0 - fd1) * 0.5 * (fr0 + fr1), (fr0 - fr1) * 0.5 * (fd0 + fd1)
    if abs_err > tol or abs(exposure + rev_e) > tol or abs(severity + rev_s) > tol:
        raise ValueError(f"Frequency-severity conservation/antisymmetry failed: err={abs_err:.3e}")
    exp_s = exposure / delta if abs(delta) > 1.0e-15 else math.nan
    sev_s = severity / delta if abs(delta) > 1.0e-15 else math.nan
    return FreqSeverityDecomp(delta, exposure, severity, exp_s, sev_s, abs_err)


def _count_causes(arr: np.ndarray) -> dict[int | str, int]:
    if arr.size == 0:
        return {}
    if arr.dtype == object:
        pairs = Counter(arr.ravel().tolist()).items()
    else:
        pairs = zip(*np.unique(arr, return_counts=True))
    out: dict[int | str, int] = {}
    for u, c in pairs:
        if isinstance(u, (bool, np.bool_)) or not isinstance(u, (int, np.integer, str, np.str_)):
            raise TypeError(f"Cause IDs must be non-bool int or str, got {type(u).__name__}")
        key: int | str = int(u) if isinstance(u, (int, np.integer)) else str(u)
        if key == _STARTED_4TH:
            raise ValueError(f"Cause ID {_STARTED_4TH!r} is reserved for all-1 trajectories")
        out[key] = int(c)
    return out


@dataclass(frozen=True, slots=True)
class FourthFlowLedger:
    """Exact signed 4th-place occupancy flow & final-entry ledger (Report #7 §2.2)."""

    initial_fourth_count: int
    terminal_fourth_count: int
    net_change: int
    entries: dict[int | str, int]
    exits: dict[int | str, int]
    net_flow: dict[int | str, int]
    cand_swaps: int
    final_entry_counts: dict[int | str, int]
    flow_conservation_err: int
    final_entry_conservation_err: int


def net_fourth_occupancy_flow(
    b_traj: np.ndarray | Sequence[Any], causes: np.ndarray | Sequence[Any]
) -> FourthFlowLedger:
    """Compute exact `B_T - B_0 == sum_c net_flow[c]` and final uninterrupted 4th attribution."""
    b_raw, c_raw = np.asarray(b_traj), np.asarray(causes)
    if b_raw.ndim != 2 or c_raw.ndim != 2:
        raise ValueError(f"Expected 2D [M, T+1] & [M, T], got {b_raw.shape} & {c_raw.shape}")
    m, tp1 = int(b_raw.shape[0]), int(b_raw.shape[1])
    if tp1 < 1 or c_raw.shape != (m, tp1 - 1):
        raise ValueError(f"Shape mismatch: b_traj {b_raw.shape} vs causes {c_raw.shape}")
    if not (b_raw.dtype == np.bool_ or np.issubdtype(b_raw.dtype, np.integer)):
        raise TypeError(f"b_traj must have bool or int dtype in {{0, 1}}, got {b_raw.dtype}")
    if b_raw.size > 0 and not bool(np.all((b_raw == 0) | (b_raw == 1))):
        raise ValueError("b_traj entries must strictly lie in {0, 1}")
    b, t_steps = b_raw.astype(np.int8), tp1 - 1
    keys = _count_causes(c_raw)
    entries, exits = dict.fromkeys(keys, 0), dict.fromkeys(keys, 0)
    diff = b[:, 1:] - b[:, :-1] if t_steps > 0 else np.empty((m, 0), np.int8)
    is_entry, is_exit = diff == 1, diff == -1
    swaps = int(np.sum((b[:, :-1] == 1) & (b[:, 1:] == 1))) if t_steps > 0 else 0
    if t_steps > 0 and m > 0:
        entries.update(_count_causes(c_raw[is_entry]))
        exits.update(_count_causes(c_raw[is_exit]))
    net = {k: entries[k] - exits[k] for k in entries}
    i4, t4 = (int(np.sum(b[:, 0])), int(np.sum(b[:, -1]))) if m > 0 else (0, 0)
    finals: dict[int | str, int] = {}
    if m > 0:
        all1 = np.all(b == 1, axis=1)
        if (n0 := int(np.sum(all1))) > 0:
            finals[_STARTED_4TH] = n0
        ent = (b[:, -1] == 1) & (~all1)
        if bool(np.any(ent)):
            last_t = (t_steps - 1) - np.argmax(is_entry[ent, ::-1], axis=1)
            finals.update(_count_causes(c_raw[np.flatnonzero(ent), last_t]))
    chg = t4 - i4
    fe, ee = abs(chg - sum(net.values())), abs(t4 - sum(finals.values()))
    if fe != 0 or ee != 0:
        raise ValueError(f"Conservation violated: flow_err={fe}, final_err={ee}")
    return FourthFlowLedger(i4, t4, chg, entries, exits, net, swaps, finals, fe, ee)


@dataclass(frozen=True, slots=True)
class PairedQuadStats:
    """Exact paired per-quad comparison statistics for `A - B`."""

    n_quads: int
    mean_diff: float
    se_paired: float
    se_unpaired: float
    z: float
    p_value: float
    ci_lo: float
    ci_hi: float
    r_ab: float
    variance_reduction_ratio: float


def paired_quad_comparison(
    a_quads: np.ndarray | Sequence[float],
    b_quads: np.ndarray | Sequence[float],
    *,
    alpha: float = 0.05,
) -> PairedQuadStats:
    """Compute exact paired per-quad mean diff, SE (ddof=1), z, p, CI, r_ab, and VR ratio."""
    if not (math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}")
    a, b = _finite_1d(a_quads, "a_quads", min_len=2), _finite_1d(b_quads, "b_quads", min_len=2)
    if a.size != b.size:
        raise ValueError(f"a_quads ({a.size}) and b_quads ({b.size}) must have equal length")
    n, diffs = int(a.size), a - b
    md, vd = float(np.mean(diffs)), float(np.var(diffs, ddof=1))
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    se_p, se_u = math.sqrt(vd / n), math.sqrt((va + vb) / n)
    z = (md / se_p) if se_p > 0.0 else (0.0 if md == 0.0 else math.copysign(math.inf, md))
    p_val, zc = math.erfc(abs(z) / _SQRT2), _NORM.inv_cdf(1.0 - 0.5 * alpha)
    cov = float(np.sum((a - np.mean(a)) * (b - np.mean(b)))) / float(n - 1)
    r_ab = max(-1.0, min(1.0, cov / math.sqrt(va * vb))) if (va > 0.0 and vb > 0.0) else math.nan
    vr = ((va + vb) / vd) if vd > 0.0 else (math.inf if (va + vb) > 0.0 else 1.0)
    return PairedQuadStats(n, md, se_p, se_u, z, p_val, md - zc * se_p, md + zc * se_p, r_ab, vr)


@dataclass(frozen=True, slots=True)
class CochranQResult:
    """Cochran's Q cross-ruler heterogeneity test result."""

    q: float
    df: int
    p_value: float
    pooled_mean: float
    pooled_se: float
    i2: float


def cochran_q_heterogeneity(
    deltas: np.ndarray | Sequence[float], ses: np.ndarray | Sequence[float]
) -> CochranQResult:
    """Compute inverse-variance Cochran's Q (`df = K - 1`) and exact chi-square survival p."""
    d, s = _finite_1d(deltas, "deltas", min_len=2), _finite_1d(ses, "ses", min_len=2)
    if d.size != s.size or bool(np.any(s <= 0.0)):
        raise ValueError("deltas and ses must have equal length and all ses > 0")
    w = 1.0 / (s * s)
    w_sum = float(np.sum(w))
    mu = float(np.sum(w * d) / w_sum)
    q, df = float(np.sum(w * (d - mu) ** 2)), int(d.size - 1)
    i2 = max(0.0, (q - float(df)) / q) if q > 0.0 else 0.0
    return CochranQResult(q, df, _chi2_sf(q, df), mu, 1.0 / math.sqrt(w_sum), i2)


def _pl120_se(rec: Mapping[str, Any], *, use_raw: bool) -> tuple[float | None, float | None]:
    spec = [("raw_arena_pl_raw", 120.0, 0.0)] if use_raw else []
    spec += [("aivat_arena_pl120", 1.0, 0.0), ("arena_pl120", 1.0, 0.0)]
    spec += [("arena_pl_raw", 120.0, 0.0), ("arena_pl_norm", 100.0, -0.1)]
    for vk, sc, off in spec:
        if rec.get(vk) is not None:
            se = rec.get(f"{vk}_se")
            return sc * (float(rec[vk]) + off), (sc * float(se) if se is not None else None)
    rr = rec.get("raw_rank_rates" if use_raw else "rank_rates") or rec.get("rank_rates")
    return (None, None) if rr is None else (float(decompose_pl120_from_rank_probs(rr).total), None)


def _opt_quads(raw: Any, *, negate: bool = False) -> np.ndarray | None:
    if not isinstance(raw, (list, tuple, np.ndarray)):
        return None
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size < 2 or not bool(np.all(np.isfinite(arr))):
        return None
    return -arr if negate else arr


def load_eval_forensics(
    source: str | Path | Mapping[str, Any], *, use_raw: bool = False
) -> dict[str, Any]:
    """Load an `eval_tpu_v72` or `search_v8_tpu` JSON (read-only) into a forensics summary dict."""
    if isinstance(source, Mapping):
        rec, label = source, str(source.get("label", "<dict>"))
    else:
        loaded = json.loads(Path(source).read_text(encoding="utf-8"))
        if not isinstance(loaded, Mapping):
            raise TypeError(f"Expected top-level JSON object in {source}")
        rec, label = loaded, Path(source).stem
    rr = rec.get("raw_rank_rates" if use_raw else "rank_rates")
    if (
        rr is None
        and use_raw
        and None
        not in (rec.get("raw_mean_rank"), rec.get("raw_pt_7d"), rec.get("raw_arena_pl_raw"))
    ):
        m = [[1, 1, 1, 1], [1, 2, 3, 4], [90, 45, 0, -135], [90, 50, -10, -130]]
        r, p7 = float(rec["raw_mean_rank"]), float(rec["raw_pt_7d"])
        rr = np.linalg.solve(m, [1.0, r, p7, 120.0 * float(rec["raw_arena_pl_raw"])])
    if (rr := rec.get("rank_rates" if use_raw else "raw_rank_rates") if rr is None else rr) is None:
        raise ValueError(f"Eval record {label!r} lacks rank_rates/raw_rank_rates")
    decomp, (pl120, se) = decompose_pl120_from_rank_probs(rr), _pl120_se(rec, use_raw=use_raw)
    d1, d3c, d3o = rec.get("dir_1v3"), rec.get("dir_3v1"), rec.get("dir_3v1_opp")
    v1, s1 = _pl120_se(d1, use_raw=use_raw) if isinstance(d1, Mapping) else (None, None)
    v3, s3 = _pl120_se(d3c, use_raw=use_raw) if isinstance(d3c, Mapping) else (None, None)
    if v3 is None and isinstance(d3o, Mapping):
        ov3, s3 = _pl120_se(d3o, use_raw=use_raw)
        v3 = None if ov3 is None else -ov3
    quads = _opt_quads(rec.get("quad_raw_pl120_net" if use_raw else "quad_pl120_net"))
    quad_1v3 = _opt_quads(rec.get("quad_raw_pl120_1v3" if use_raw else "quad_pl120_1v3"))
    quad_3v1 = _opt_quads(
        rec.get("quad_raw_pl120_3v1_opp" if use_raw else "quad_pl120_3v1_opp"), negate=True
    )
    opp = str(rec["opp_type"]) if rec.get("opp_type") is not None else None
    meta = (rec.get("seed"), opp, bool(rec.get("bidirectional")), bool(rec.get("indep_dir_seeds")))
    gap = None if (v1 is None or v3 is None) else (v3 - v1)
    gap_se = None if (s1 is None or s3 is None) else math.hypot(s1, s3)
    hdr = (label, opp, rec.get("games_completed", rec.get("games")))
    pl = (float(decomp.total) if pl120 is None else pl120, se)
    dirs = ((v1, s1), (v3, s3), (gap, gap_se))
    return {
        "hdr": hdr,
        "meta": meta,
        "pl": pl,
        "decomp": decomp,
        "dirs": dirs,
        "quads": quads,
        "quad_1v3": quad_1v3,
        "quad_3v1": quad_3v1,
    }


def _pm(val: float | None, se: float | None = None) -> str:
    return "n/a" if val is None else (f"{val:+.3f}" if se is None else f"{val:+.3f} ± {se:.3f}")


def format_markdown_report(
    a: Mapping[str, Any],
    b: Mapping[str, Any] | None = None,
    *,
    alpha: float = 0.05,
    allow_meta_mismatch: bool = False,
) -> str:
    """Format a concise Markdown table of 3-component PL120, 1v3/3v1 solo gap, and comparison."""
    lines = [
        "| Run | Opp | Games | PL120 | 1st | Top2 | Avoid4 | 1v3 | 3v1 | solo_gap (3v1-1v3) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in (a,) if b is None else (a, b):
        lbl, opp, g = s["hdr"]
        d, (d1, d3, gp) = s["decomp"], s["dirs"]
        lines.append(
            f"| `{lbl}` | {opp or 'n/a'} | {g or 'n/a'} | {_pm(*s['pl'])} | {float(d.first):+.3f} "
            f"| {float(d.top2):+.3f} | {float(d.avoid4):+.3f} | {_pm(*d1)} | {_pm(*d3)} | {_pm(*gp)} |"
        )
    if b is None:
        return "\n".join(lines)
    da, db = a["decomp"], b["decomp"]
    ds = [x[0] - y[0] if None not in (x[0], y[0]) else None for x, y in zip(a["dirs"], b["dirs"])]
    lines.append(
        f"| **`A - B`** | — | — | {a['pl'][0] - b['pl'][0]:+.3f} "
        f"| {float(da.first) - float(db.first):+.3f} | {float(da.top2) - float(db.top2):+.3f} "
        f"| {float(da.avoid4) - float(db.avoid4):+.3f} | {_pm(ds[0])} | {_pm(ds[1])} | {_pm(ds[2])} |"
    )
    meta_ok = a["meta"] == b["meta"] or allow_meta_mismatch
    qa, qb, pct = a["quads"], b["quads"], round(100.0 * (1.0 - alpha))
    paired = qa is not None and qb is not None and qa.size == qb.size
    if paired and meta_ok:
        st = paired_quad_comparison(qa, qb, alpha=alpha)
        cmp = (
            f"**Paired (`n={st.n_quads}` quads):** `delta = {st.mean_diff:+.3f} ± {st.se_paired:.3f}` "
            f"(unpaired SE `{st.se_unpaired:.3f}`, `r = {st.r_ab:+.3f}`, `VR = {st.variance_reduction_ratio:.2f}x`, "
            f"`z = {st.z:+.2f}`, `p = {st.p_value:.4g}`, `{pct}% CI [{st.ci_lo:+.3f}, {st.ci_hi:+.3f}]`)"
        )
    elif a["pl"][1] is not None and b["pl"][1] is not None:
        diff, se_u = a["pl"][0] - b["pl"][0], math.hypot(a["pl"][1], b["pl"][1])
        z = diff / se_u if se_u > 0.0 else 0.0
        p_val, zc = math.erfc(abs(z) / _SQRT2), _NORM.inv_cdf(1.0 - 0.5 * alpha)
        cmp = (
            f"**Unpaired:** `delta = {diff:+.3f} ± {se_u:.3f}` (`z = {z:+.2f}`, `p = {p_val:.4g}`, "
            f"`{pct}% CI [{diff - zc * se_u:+.3f}, {diff + zc * se_u:+.3f}]`)"
        )
    else:
        cmp = f"**Unpaired:** `delta = {a['pl'][0] - b['pl'][0]:+.3f}` (SE unavailable)"
    extra = [cmp]
    q1a, q1b = a.get("quad_1v3"), b.get("quad_1v3")
    q3a, q3b = a.get("quad_3v1"), b.get("quad_3v1")
    if (
        meta_ok
        and q1a is not None
        and q1b is not None
        and q3a is not None
        and q3b is not None
        and q1a.size == q1b.size >= 2
        and q3a.size == q3b.size >= 2
    ):
        st1 = paired_quad_comparison(q1a, q1b, alpha=alpha)
        st3 = paired_quad_comparison(q3a, q3b, alpha=alpha)
        dg = st3.mean_diff - st1.mean_diff
        seg = math.hypot(st1.se_paired, st3.se_paired)
        zg = (dg / seg) if seg > 0.0 else (0.0 if dg == 0.0 else math.copysign(math.inf, dg))
        extra.append(
            "**Paired directions:** "
            f"`1v3 = {st1.mean_diff:+.3f} ± {st1.se_paired:.3f} "
            f"(z={st1.z:+.2f}, VR={st1.variance_reduction_ratio:.2f}x)` | "
            f"`3v1 = {st3.mean_diff:+.3f} ± {st3.se_paired:.3f} "
            f"(z={st3.z:+.2f}, VR={st3.variance_reduction_ratio:.2f}x)` | "
            f"`solo_gap = {dg:+.3f} ± {seg:.3f} (z={zg:+.2f})`"
        )
    return "\n".join([*lines, "", *extra])


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint: `python3 -m hydra3_v8.eval_3comp_forensics <json_a> [<json_b>]`."""
    ap = argparse.ArgumentParser(description="Report #5/#7 3-component & paired-quad forensics.")
    ap.add_argument("json_a", type=Path)
    ap.add_argument("json_b", type=Path, nargs="?", default=None)
    ap.add_argument("--raw", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--allow-meta-mismatch", action="store_true")
    args = ap.parse_args(argv)
    sa = load_eval_forensics(args.json_a, use_raw=args.raw)
    sb = load_eval_forensics(args.json_b, use_raw=args.raw) if args.json_b else None
    print(
        format_markdown_report(
            sa, sb, alpha=args.alpha, allow_meta_mismatch=args.allow_meta_mismatch
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
