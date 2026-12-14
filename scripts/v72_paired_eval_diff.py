#!/usr/bin/env python3
"""Exact paired per-duplicate-deal-group PL120 difference and 95% CI between two eval-v72 JSONs.

Usage:
  python3 scripts/v72_paired_eval_diff.py cand_a.json cand_b.json [--raw]

Computes the exact paired difference `d_q = PL120_A[q] - PL120_B[q]` across matching duplicate-deal
groups (requiring identical `seed`, `bidirectional`, `opp_type`, and quad count), eliminating the
between-deal variance that inflates naive unpaired difference SEs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def _norm_sf_2sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def main() -> int:
    ap = argparse.ArgumentParser(description="Paired deal-group PL120 difference between eval JSONs")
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
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se_d = math.sqrt(var_d / n)
    z = (mean_d / se_d) if se_d > 1.0e-12 else 0.0
    p2 = _norm_sf_2sided(z)
    ci_lo = mean_d - 1.959963984540054 * se_d
    ci_hi = mean_d + 1.959963984540054 * se_d

    var_a = sum((float(x) - mean_a) ** 2 for x in va) / max(1, n - 1)
    var_b = sum((float(x) - mean_b) ** 2 for x in vb) / max(1, n - 1)
    unpaired_se = math.sqrt((var_a + var_b) / n)
    corr = (
        sum((float(a) - mean_a) * (float(b) - mean_b) for a, b in zip(va, vb, strict=True))
        / max(1.0e-12, math.sqrt(max(1.0e-12, var_a * var_b)) * max(1, n - 1))
    )

    out = {
        "field": field,
        "paired_groups": n,
        "seed": da.get("seed"),
        "mean_a_pl120": round(mean_a, 4),
        "mean_b_pl120": round(mean_b, 4),
        "paired_diff_pl120": round(mean_d, 4),
        "paired_se_pl120": round(se_d, 4),
        "unpaired_se_pl120": round(unpaired_se, 4),
        "pairing_vr_factor": round((unpaired_se / max(se_d, 1.0e-12)) ** 2, 3),
        "pair_corr": round(corr, 4),
        "ci95_lo_pl120": round(ci_lo, 4),
        "ci95_hi_pl120": round(ci_hi, 4),
        "z_score": round(z, 3),
        "p_two_sided": round(p2, 6),
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
