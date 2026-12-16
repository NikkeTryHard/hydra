#!/usr/bin/env python3
"""Exact paired per-duplicate-deal-group PL120 difference and 95% CI between two eval-v72 JSONs.

Usage:
  python3 scripts/v72_paired_eval_diff.py cand_a.json cand_b.json [--raw]

Computes the exact paired difference `d_q = PL120_A[q] - PL120_B[q]` across matching duplicate-deal
groups (requiring identical `seed`, `bidirectional`, `indep_dir_seeds`, `opp_type`, and quad count),
eliminating the between-deal variance that inflates naive unpaired difference SEs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    eps = 1.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 256):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_p_2sided(t_stat: float, df: int) -> float:
    if df <= 0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return max(0.0, min(1.0, _reg_inc_beta(0.5 * df, 0.5, x)))


def _student_t_crit_95(df: int) -> float:
    """Exact two-sided 95% Student-t critical value (alpha=0.05) via bisection."""
    if df <= 0:
        return 1.959963984540054
    lo, hi = 1.95, 20.0
    if df == 1:
        hi = 25.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _student_t_p_2sided(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Paired deal-group PL120 difference between eval JSONs"
    )
    ap.add_argument("eval_a", type=Path, help="Treatment / candidate eval JSON (A)")
    ap.add_argument("eval_b", type=Path, help="Control / baseline eval JSON (B)")
    ap.add_argument(
        "--raw",
        action="store_true",
        help="Use pre-AIVAT raw per-quad PL120 (`quad_raw_pl120_net`) instead of AIVAT-adjusted",
    )
    ap.add_argument(
        "--allow-meta-mismatch",
        action="store_true",
        help="Warn instead of failing if seed/opp_type metadata differs",
    )
    ap.add_argument(
        "--allow-seed-mismatch",
        action="store_true",
        help="Warn instead of failing if indep_dir_seeds differs between eval JSONs",
    )
    args = ap.parse_args()

    da = json.loads(args.eval_a.read_text(encoding="utf-8"))
    db = json.loads(args.eval_b.read_text(encoding="utf-8"))

    for key in ("seed", "bidirectional", "opp_type"):
        if da.get(key) != db.get(key):
            msg = f"metadata mismatch on {key}: A={da.get(key)!r} vs B={db.get(key)!r}"
            if args.allow_meta_mismatch:
                print(f"[WARN] {msg}", file=sys.stderr)
            else:
                print(f"[ERROR] {msg}", file=sys.stderr)
                return 2

    indep_a = bool(da.get("indep_dir_seeds", False))
    indep_b = bool(db.get("indep_dir_seeds", False))
    if indep_a != indep_b:
        msg = (
            f"indep_dir_seeds mismatch: A={indep_a!r} (raw={da.get('indep_dir_seeds')!r}) "
            f"vs B={indep_b!r} (raw={db.get('indep_dir_seeds')!r}) — cannot silently pair "
            f"independent vs coupled directional seeds (pass --allow-seed-mismatch to override)"
        )
        if args.allow_seed_mismatch:
            print(f"[WARN] {msg}", file=sys.stderr)
        else:
            print(f"[ERROR] {msg}", file=sys.stderr)
            return 2

    field = "quad_raw_pl120_net" if args.raw else "quad_pl120_net"
    va = da.get(field)
    vb = db.get(field)
    if not isinstance(va, list) or not isinstance(vb, list) or len(va) == 0:
        print(
            f"[ERROR] missing per-quad array '{field}' in one or both JSONs (re-run with post-Commit-C eval-v72)",
            file=sys.stderr,
        )
        return 2
    if len(va) != len(vb):
        print(f"[ERROR] quad count mismatch: len(A)={len(va)} vs len(B)={len(vb)}", file=sys.stderr)
        return 2

    n = len(va)
    diffs = [float(a) - float(b) for a, b in zip(va, vb, strict=True)]
    mean_a = sum(float(x) for x in va) / n
    mean_b = sum(float(x) for x in vb) / n
    mean_d = sum(diffs) / n

    out: dict[str, object] = {
        "field": field,
        "paired_groups": n,
        "seed": da.get("seed"),
        "indep_dir_seeds_a": indep_a,
        "indep_dir_seeds_b": indep_b,
        "mean_a_pl120": round(mean_a, 4),
        "mean_b_pl120": round(mean_b, 4),
        "paired_diff_pl120": round(mean_d, 4),
    }
    if n < 2:
        out.update(
            {
                "paired_se_pl120": None,
                "unpaired_se_pl120": None,
                "pairing_vr_factor": None,
                "pair_corr": None,
                "ci95_lo_pl120": None,
                "ci95_hi_pl120": None,
                "student_t_df": None,
                "student_t_crit95": None,
                "t_stat": None,
                "z_score": None,
                "p_two_sided": None,
            }
        )
    else:
        var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
        se_d = math.sqrt(var_d / n)
        df = n - 1
        t_stat = (mean_d / se_d) if se_d > 1.0e-12 else 0.0
        t_crit = _student_t_crit_95(df)
        p2 = _student_t_p_2sided(t_stat, df)
        ci_lo = mean_d - t_crit * se_d
        ci_hi = mean_d + t_crit * se_d

        var_a = sum((float(x) - mean_a) ** 2 for x in va) / (n - 1)
        var_b = sum((float(x) - mean_b) ** 2 for x in vb) / (n - 1)
        unpaired_se = math.sqrt((var_a + var_b) / n)
        corr = sum(
            (float(a) - mean_a) * (float(b) - mean_b) for a, b in zip(va, vb, strict=True)
        ) / max(1.0e-12, math.sqrt(max(1.0e-12, var_a * var_b)) * (n - 1))
        out.update(
            {
                "paired_se_pl120": round(se_d, 4),
                "unpaired_se_pl120": round(unpaired_se, 4),
                "pairing_vr_factor": round((unpaired_se / max(se_d, 1.0e-12)) ** 2, 3),
                "pair_corr": round(corr, 4),
                "ci95_lo_pl120": round(ci_lo, 4),
                "ci95_hi_pl120": round(ci_hi, 4),
                "student_t_df": df,
                "student_t_crit95": round(t_crit, 4),
                "t_stat": round(t_stat, 3),
                "z_score": round(t_stat, 3),
                "p_two_sided": round(p2, 6),
            }
        )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
