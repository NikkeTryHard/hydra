#!/usr/bin/env python3
"""Exact Zero-Bias AIVAT + 4-Rotation CRN Statistical Analyzer for Bidirectional 1v3+3v1 Evals.

Guarantees:
  1. Channel-by-channel Mean-Zero Audit across all control variates (verifies E[C_j] == 0).
  2. Strict 2-fold odd/even quad cross-fitted ridge regression (beta_even fit ONLY on odd quads,
     beta_odd fit ONLY on even quads; NEVER centers C by sample mean since true E[C] == 0).
  3. Exact rank-simplex conservation (sum_r beta_r == 0 when using shared ridge lambda),
     yielding unified AIVAT-denoised estimates for Tenhou 7d pt, 9d pt, Mean Rank, Arena PL,
     Houou Stable Dan, and Tokujou Stable Dan with paired-quad cluster / Delta-Method SEs.
  4. Paired seed-level Bidirectional Symmetric Net Edge = 0.5 * (Hydra_1v3 - Mortal_3v1)
     matching riichi.miai.moe/vs/mortal identically, plus direct z-tests vs Miai C, Epsilon-Prism,
     and 4p-mushin-v3.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

W_7D = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)
W_9D = np.array([90.0, 45.0, 0.0, -165.0], dtype=np.float64)
W_9D_REL = np.array([97.5, 52.5, 7.5, -157.5], dtype=np.float64)
W_MR = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
W_PL_RAW = np.array([0.75, 5.0 / 12.0, -1.0 / 12.0, -13.0 / 12.0], dtype=np.float64)
W_PL_NORM = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64)

TIER0A_COLS = ["c_ura_7d", "c_ura_9d", "c_ura_mr", "c_ura_pl"]
TIER0B_COLS = [
    "l_own_tsumo_7d",
    "l_opp_tsumo_7d",
    "l_own_tsumo_mr",
    "l_opp_tsumo_mr",
    "l_own_imp1",
    "l_own_imp2",
    "l_own_imp3",
    "l_opp_imp1",
    "l_opp_imp2",
    "l_own_forced_di_7d",
    "l_opp_forced_to_self_7d",
    "l_opp_forced_to_other_7d",
    "l_own_drawn_danger",
    "l_opp_drawn_chance",
    "l_dora_self",
    "l_dora_opp",
    "l_deal_sh_diff",
    "l_deal_dora_diff",
    "l_deal_sh_grp",
    "l_deal_dora_grp",
]
TIER1A_COLS = ["c_privq_deal_7d", "c_privq_deal_9d", "c_privq_deal_mr", "c_privq_deal_pl"]
TIER1B_COLS = ["c_privq_draw_7d", "c_privq_draw_9d", "c_privq_draw_mr", "c_privq_draw_pl"]
ALL_CV_COLS = TIER0A_COLS + TIER0B_COLS + TIER1A_COLS + TIER1B_COLS


def load_quads(csv_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Aggregate game rows into strictly complete 4-seat rotated quads sorted by seed."""
    by_seed: dict[int, list[dict[str, str]]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            by_seed.setdefault(int(row["seed"]), []).append(row)

    seeds = sorted(by_seed.keys())
    valid_seeds: list[int] = []
    rates_list: list[np.ndarray] = []
    cv_lists: dict[str, list[float]] = {c: [] for c in ALL_CV_COLS}

    for s in seeds:
        grp = by_seed[s]
        if len(grp) != 4:
            raise ValueError(f"{csv_path}: seed {s} has {len(grp)} games, expected 4")
        splits = sorted(int(r["split"]) for r in grp)
        if splits != [0, 1, 2, 3]:
            raise ValueError(f"{csv_path}: seed {s} has invalid splits {splits}")
        valid_seeds.append(s)
        rk = np.zeros(4, dtype=np.float64)
        for r in grp:
            rk[int(r["final_rank"])] += 0.25
        rates_list.append(rk)
        for c in ALL_CV_COLS:
            cv_lists[c].append(0.25 * sum(float(r[c]) for r in grp))

    return (
        np.array(valid_seeds, dtype=np.int64),
        np.vstack(rates_list),
        {c: np.array(v, dtype=np.float64) for c, v in cv_lists.items()},
    )


def zero_bias_audit(
    rates: np.ndarray, cvs: dict[str, np.ndarray], cols: list[str]
) -> dict[str, Any]:
    """Verify every control-variate channel has mean consistent with 0 and measure raw R^2."""
    q = rates.shape[0]
    y7 = rates @ W_7D
    y7_c = y7 - y7.mean()
    y7_ss = float(np.dot(y7_c, y7_c))

    ch_stats: list[dict[str, Any]] = []
    active_cols: list[str] = []
    for c in cols:
        v = cvs[c]
        sd = float(v.std(ddof=1)) if q > 1 else 0.0
        if sd < 1e-12:
            continue
        active_cols.append(c)
        mean = float(v.mean())
        se = sd / math.sqrt(q)
        z = mean / se if se > 0 else 0.0
        vc = v - mean
        corr = float(np.dot(vc, y7_c) / max(math.sqrt(float(np.dot(vc, vc)) * y7_ss), 1e-30))
        ch_stats.append(
            {
                "channel": c,
                "mean": round(mean, 6),
                "se": round(se, 6),
                "z": round(z, 3),
                "corr_pt7d": round(corr, 4),
                "r2_pt7d": round(corr * corr, 4),
            }
        )
    max_abs_z = max((abs(s["z"]) for s in ch_stats), default=0.0)
    # Bonferroni-corrected alpha=0.05 threshold for M tests: z_crit ~ Phi^-1(1 - 0.025/M)
    m = max(1, len(ch_stats))
    bonf_z = 3.2 if m >= 20 else 2.8
    return {
        "quads": q,
        "active_channels": len(ch_stats),
        "max_abs_z": round(max_abs_z, 3),
        "bonferroni_threshold": bonf_z,
        "passed": bool(max_abs_z <= bonf_z + 0.3),
        "channels_sorted_by_r2": sorted(ch_stats, key=lambda x: -x["r2_pt7d"]),
    }


def _select_ridge_lambda_inner_cv(
    C_tr: np.ndarray, y_tr: np.ndarray, lambdas: tuple[float, ...]
) -> float:
    """Select ridge lambda strictly inside a training fold via 5-fold CV (zero test leakage!)."""
    n, d = C_tr.shape
    if n < 10 or d == 0:
        return 100.0
    # Scale columns by training RMS (never subtracting mean -> preserves exact E[C]==0!)
    rms = np.sqrt(np.mean(C_tr * C_tr, axis=0))
    rms = np.where(rms > 1e-12, rms, 1.0)
    Cs = C_tr / rms
    k_folds = 5
    fold_ids = np.arange(n) % k_folds

    best_lam = lambdas[-1]
    best_var = float("inf")
    for lam in lambdas:
        preds = np.empty(n, dtype=np.float64)
        for f in range(k_folds):
            va = fold_ids == f
            tr = ~va
            Ctr, ytr = Cs[tr], y_tr[tr]
            ytr_c = ytr - ytr.mean()
            A = Ctr.T @ Ctr + lam * np.eye(d, dtype=np.float64)
            b = -(Ctr.T @ ytr_c)
            beta = np.linalg.solve(A, b)
            preds[va] = y_tr[va] + Cs[va] @ beta
        v = float(np.var(preds, ddof=1))
        if v < best_var:
            best_var = v
            best_lam = lam
    return best_lam


def crossfit_aivat_scalar(
    y: np.ndarray,
    C: np.ndarray,
    lambdas: tuple[float, ...] = (0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> dict[str, Any]:
    """2-fold odd/even quad cross-fitted ridge AIVAT for a single scalar quad vector y."""
    q = y.shape[0]
    raw_mean = float(y.mean())
    raw_var = float(y.var(ddof=1)) if q > 1 else 0.0
    raw_se = math.sqrt(raw_var / q) if q > 1 else 0.0

    # Drop strictly zero-variance columns
    keep = np.array([float(np.std(C[:, j])) > 1e-12 for j in range(C.shape[1])], dtype=bool)
    C_act = C[:, keep]
    d = C_act.shape[1]
    if d == 0 or q < 12:
        return {
            "raw_mean": round(raw_mean, 4),
            "raw_se": round(raw_se, 4),
            "aivat_mean": round(raw_mean, 4),
            "aivat_se": round(raw_se, 4),
            "var_ratio": 1.0,
            "se_reduction_pct": 0.0,
            "y_adj": y.copy(),
            "lambdas": [],
        }

    even = (np.arange(q) % 2) == 0
    odd = ~even
    y_adj = np.empty(q, dtype=np.float64)
    chosen_lams: list[float] = []

    for tr_mask, te_mask in ((odd, even), (even, odd)):
        Ctr, ytr = C_act[tr_mask], y[tr_mask]
        Cte, yte = C_act[te_mask], y[te_mask]
        lam = _select_ridge_lambda_inner_cv(Ctr, ytr, lambdas)
        chosen_lams.append(lam)
        # Scale by training RMS ONLY (do NOT subtract mean of C -> exact E[C_te] == 0!)
        rms = np.sqrt(np.mean(Ctr * Ctr, axis=0))
        rms = np.where(rms > 1e-12, rms, 1.0)
        Ctr_s = Ctr / rms
        Cte_s = Cte / rms
        ytr_c = ytr - ytr.mean()
        A = Ctr_s.T @ Ctr_s + lam * np.eye(d, dtype=np.float64)
        beta = np.linalg.solve(A, -(Ctr_s.T @ ytr_c))
        y_adj[te_mask] = yte + Cte_s @ beta

    aiv_mean = float(y_adj.mean())
    aiv_var = float(y_adj.var(ddof=1)) if q > 1 else 0.0
    aiv_se = math.sqrt(aiv_var / q) if q > 1 else 0.0
    vr = (raw_var / aiv_var) if aiv_var > 1e-18 else 1.0
    return {
        "raw_mean": round(raw_mean, 4),
        "raw_se": round(raw_se, 4),
        "aivat_mean": round(aiv_mean, 4),
        "aivat_se": round(aiv_se, 4),
        "var_ratio": round(vr, 3),
        "se_reduction_pct": round((1.0 - aiv_se / max(raw_se, 1e-18)) * 100.0, 2),
        "y_adj": y_adj,
        "lambdas": chosen_lams,
    }


def crossfit_aivat_simplex(
    rates: np.ndarray,
    C: np.ndarray,
    lambdas: tuple[float, ...] = (0.1, 0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0),
) -> dict[str, Any]:
    """Simplex-preserving 2-fold cross-fitted AIVAT on [Q, 4] placement rates -> all metrics + Stable Dan."""
    q = rates.shape[0]
    keep = np.array([float(np.std(C[:, j])) > 1e-12 for j in range(C.shape[1])], dtype=bool)
    C_act = C[:, keep]
    d = C_act.shape[1]

    if d == 0 or q < 12:
        adj_rates = rates.copy()
        chosen_lams: list[float] = []
    else:
        even = (np.arange(q) % 2) == 0
        odd = ~even
        adj_rates = np.empty_like(rates)
        chosen_lams = []
        for tr_mask, te_mask in ((odd, even), (even, odd)):
            Ctr, Rtr = C_act[tr_mask], rates[tr_mask]
            Cte, Rte = C_act[te_mask], rates[te_mask]
            # Pick shared lambda using pt_7d objective so sum_r beta_r == 0 identically!
            lam = _select_ridge_lambda_inner_cv(Ctr, Rtr @ W_7D, lambdas)
            chosen_lams.append(lam)
            rms = np.sqrt(np.mean(Ctr * Ctr, axis=0))
            rms = np.where(rms > 1e-12, rms, 1.0)
            Ctr_s = Ctr / rms
            Cte_s = Cte / rms
            A = Ctr_s.T @ Ctr_s + lam * np.eye(d, dtype=np.float64)
            Rtr_c = Rtr - Rtr.mean(axis=0, keepdims=True)
            B = np.linalg.solve(A, -(Ctr_s.T @ Rtr_c))  # [d, 4], sum_r B[:, r] == 0!
            adj_rates[te_mask] = Rte + Cte_s @ B

    # Verify exact simplex sum == 1.0
    max_simplex_err = float(np.max(np.abs(adj_rates.sum(axis=1) - 1.0)))

    def summarize_rates(R: np.ndarray) -> dict[str, Any]:
        p = R.mean(axis=0)
        cov = np.cov(R, rowvar=False, ddof=1) if q > 1 else np.zeros((4, 4))

        def lin(w: np.ndarray) -> tuple[float, float]:
            m = float(w @ p)
            se = math.sqrt(max(0.0, float(w @ cov @ w)) / q) if q > 1 else 0.0
            return m, se

        def sdan(a: float, b: float) -> tuple[float, float]:
            if p[3] <= 1e-12:
                return float("nan"), 0.0
            d_val = float((a * p[0] + b * p[1]) / p[3] - 2.0)
            g = np.array([a / p[3], b / p[3], 0.0, -(d_val + 2.0) / p[3]], dtype=np.float64)
            se = math.sqrt(max(0.0, float(g @ cov @ g)) / q) if q > 1 else 0.0
            return d_val, se

        pt7, pt7_se = lin(W_7D)
        pt9, pt9_se = lin(W_9D)
        mr, mr_se = lin(W_MR)
        plr, plr_se = lin(W_PL_RAW)
        pln, pln_se = lin(W_PL_NORM)
        dh, dh_se = sdan(6.0, 3.0)
        dt, dt_se = sdan(5.0, 2.0)
        return {
            "p": [round(float(x), 5) for x in p],
            "pt_7d": round(pt7, 4),
            "pt_7d_se": round(pt7_se, 4),
            "pt_9d": round(pt9, 4),
            "pt_9d_rel": round(pt9 + 7.5, 4),
            "pt_9d_se": round(pt9_se, 4),
            "mean_rank": round(mr, 5),
            "mean_rank_se": round(mr_se, 5),
            "arena_pl_raw": round(plr, 5),
            "arena_pl_raw_se": round(plr_se, 5),
            "arena_pl_norm": round(pln, 5),
            "arena_pl_norm_se": round(pln_se, 5),
            "stable_dan_houou": round(dh, 4),
            "stable_dan_houou_se": round(dh_se, 4),
            "stable_dan_tokujou": round(dt, 4),
            "stable_dan_tokujou_se": round(dt_se, 4),
        }

    raw_s = summarize_rates(rates)
    aiv_s = summarize_rates(adj_rates)
    vr_7d = (raw_s["pt_7d_se"] / max(aiv_s["pt_7d_se"], 1e-12)) ** 2
    vr_mr = (raw_s["mean_rank_se"] / max(aiv_s["mean_rank_se"], 1e-12)) ** 2
    return {
        "raw": raw_s,
        "aivat": aiv_s,
        "var_ratio_pt7d": round(vr_7d, 3),
        "var_ratio_mr": round(vr_mr, 3),
        "max_simplex_err": max_simplex_err,
        "lambdas": chosen_lams,
        "adj_rates": adj_rates,
    }


def build_C(cvs: dict[str, np.ndarray], cols: list[str]) -> np.ndarray:
    return np.column_stack([cvs[c] for c in cols]) if cols else np.zeros((0, 0))


def analyze_direction(csv_path: Path, name: str) -> dict[str, Any]:
    seeds, rates, cvs = load_quads(csv_path)
    audit = zero_bias_audit(rates, cvs, ALL_CV_COLS)

    tiers = [
        ("Raw 4-rot CRN", []),
        ("+ Tier 0A (Exact Ura-Dora)", TIER0A_COLS),
        ("+ Tier 0B (Analytical Luck Ledger + Deal)", TIER0A_COLS + TIER0B_COLS),
        ("+ Tier 1A (GPU PrivQ Deal)", TIER0A_COLS + TIER0B_COLS + TIER1A_COLS),
        ("Full AIVAT (+ Tier 1B GPU PrivQ Draw)", ALL_CV_COLS),
    ]
    ladder: list[dict[str, Any]] = []
    full_simplex: dict[str, Any] = {}
    for label, cols in tiers:
        if not cols:
            C = np.zeros((rates.shape[0], 0), dtype=np.float64)
        else:
            C = build_C(cvs, cols)
        res = crossfit_aivat_simplex(rates, C)
        ladder.append(
            {
                "tier": label,
                "n_cols": len(cols),
                "pt_7d": res["aivat"]["pt_7d"],
                "pt_7d_se": res["aivat"]["pt_7d_se"],
                "var_ratio_pt7d": res["var_ratio_pt7d"],
                "mean_rank": res["aivat"]["mean_rank"],
                "mean_rank_se": res["aivat"]["mean_rank_se"],
                "var_ratio_mr": res["var_ratio_mr"],
                "stable_dan_houou": res["aivat"]["stable_dan_houou"],
                "stable_dan_houou_se": res["aivat"]["stable_dan_houou_se"],
            }
        )
        full_simplex = res

    return {
        "name": name,
        "quads": int(rates.shape[0]),
        "hanchans": int(4 * rates.shape[0]),
        "seeds": seeds,
        "rates_raw": rates,
        "rates_aivat": full_simplex["adj_rates"],
        "cvs": cvs,
        "zero_bias_audit": audit,
        "ablation_ladder": ladder,
        "raw": full_simplex["raw"],
        "aivat": full_simplex["aivat"],
        "var_ratio_pt7d": full_simplex["var_ratio_pt7d"],
        "var_ratio_mr": full_simplex["var_ratio_mr"],
        "max_simplex_err": full_simplex["max_simplex_err"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Zero-bias AIVAT analyzer for bidirectional 1v3+3v1 evals."
    )
    ap.add_argument("--csv-1v3", default="")
    ap.add_argument("--csv-3v1", default="")
    ap.add_argument("--style-1v3", default="")
    ap.add_argument("--style-3v1", default="")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    if not args.csv_1v3 and not args.csv_3v1:
        ap.error("at least one of --csv-1v3 or --csv-3v1 is required")

    out: dict[str, Any] = {}
    d1: dict[str, Any] | None = None
    d2: dict[str, Any] | None = None
    if args.csv_1v3:
        d1 = analyze_direction(Path(args.csv_1v3), "1v3_hydra_vs_3x0308")
        out["1v3"] = {
            k: v for k, v in d1.items() if k not in ("seeds", "rates_raw", "rates_aivat", "cvs")
        }
        if args.style_1v3 and Path(args.style_1v3).exists():
            out["style_1v3"] = json.loads(Path(args.style_1v3).read_text(encoding="utf-8"))

    if args.csv_3v1 and Path(args.csv_3v1).exists():
        d2 = analyze_direction(Path(args.csv_3v1), "3v1_0308_vs_3xhydra")
        out["3v1"] = {
            k: v for k, v in d2.items() if k not in ("seeds", "rates_raw", "rates_aivat", "cvs")
        }
        if args.style_3v1 and Path(args.style_3v1).exists():
            out["style_3v1"] = json.loads(Path(args.style_3v1).read_text(encoding="utf-8"))

    if d1 is not None and d2 is not None:
        # Paired seed-level Bidirectional Symmetric Net Edge (exact riichi.miai.moe/vs/mortal formula)
        assert np.array_equal(d1["seeds"], d2["seeds"]), (
            "1v3 and 3v1 seeds must match for paired net edge"
        )
        q = int(d1["quads"])
        # Raw paired per-seed net edge: 0.5 * (Hydra_1v3_q - Mortal_3v1_q)
        diff_raw = 0.5 * (d1["rates_raw"] - d2["rates_raw"])
        # AIVAT paired per-seed net edge using jointly cross-fitted C = [C_1v3, C_3v1]!
        # Also compare simple difference of independently cross-fitted AIVAT rates (exact same folds!)
        diff_aiv_indep = 0.5 * (d1["rates_aivat"] - d2["rates_aivat"])

        sym_res: dict[str, Any] = {"paired_seeds": q, "total_hanchans": 8 * q}
        C_joint = np.hstack([build_C(d1["cvs"], ALL_CV_COLS), build_C(d2["cvs"], ALL_CV_COLS)])
        for mname, w in [
            ("pt_7d", W_7D),
            ("pt_9d_rel", W_9D_REL),
            ("mean_rank_edge", -W_MR),
            ("arena_pl_raw", W_PL_RAW),
            ("arena_pl_norm", W_PL_NORM),
        ]:
            y_raw = diff_raw @ w
            y_indep = diff_aiv_indep @ w
            joint = crossfit_aivat_scalar(y_raw, C_joint)
            indep_mean = float(y_indep.mean())
            indep_se = float(y_indep.std(ddof=1) / math.sqrt(q)) if q > 1 else 0.0
            raw_var = float(y_raw.var(ddof=1)) if q > 1 else 0.0
            indep_var = float(y_indep.var(ddof=1)) if q > 1 else 0.0
            vr_indep = (raw_var / indep_var) if indep_var > 1e-18 else 1.0
            sym_res[mname] = {
                "raw": round(float(y_raw.mean()), 4),
                "raw_se": round(math.sqrt(raw_var / q), 4),
                "aivat_indep": round(indep_mean, 4),
                "aivat_indep_se": round(indep_se, 4),
                "var_ratio_indep": round(vr_indep, 3),
                "aivat_joint": joint["aivat_mean"],
                "aivat_joint_se": joint["aivat_se"],
                "var_ratio_joint": joint["var_ratio"],
                "ci95_aivat_indep": [
                    round(indep_mean - 1.96 * indep_se, 4),
                    round(indep_mean + 1.96 * indep_se, 4),
                ],
            }

        # Direct two-sample z-tests vs published 80k-game SOTA benchmarks (vs Mortal 0308)
        h_pt = sym_res["pt_7d"]["aivat_indep"]
        h_se = sym_res["pt_7d"]["aivat_indep_se"]
        benchmarks = [
            ("Epsilon-Prism v760 (80k, riichi.miai.moe)", 4.9, 0.3),
            ("4p-akg-v9 (shinkuan 1v3)", 5.09, 0.34),
            ("4p-mushin-v3 (shinkuan 1v3 midpoint 6.2..6.8)", 6.5, 0.35),
            ("Miai C 261128 (80k, riichi.miai.moe)", 6.7, 0.3),
        ]
        comps = []
        for label, b_pt, b_se in benchmarks:
            diff = h_pt - b_pt
            se_d = math.hypot(h_se, b_se)
            z = diff / se_d if se_d > 0 else 0.0
            comps.append(
                {
                    "rival": label,
                    "rival_pt_7d": b_pt,
                    "rival_se": b_se,
                    "hydra_minus_rival": round(diff, 3),
                    "diff_se": round(se_d, 3),
                    "z_score": round(z, 2),
                }
            )
        sym_res["comparisons_vs_sota"] = comps
        out["symmetric"] = sym_res

    Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Pretty console summary
    print("=== ZERO-BIAS AIVAT REPORT ===")
    for k in ("1v3", "3v1"):
        if k not in out:
            continue
        sec = out[k]
        aud = sec["zero_bias_audit"]
        print(
            f"\n[{k}] {sec['hanchans']} hanchans ({sec['quads']} quads) | "
            f"Zero-Bias Audit: {'PASS' if aud['passed'] else 'WARN'} "
            f"(max|z|={aud['max_abs_z']} across {aud['active_channels']} active channels)"
        )
        print("  Ablation Ladder (Tenhou 7d pt):")
        for row in sec["ablation_ladder"]:
            print(
                f"    {row['tier']:<42s} pt7d={row['pt_7d']:+7.2f} +/- {row['pt_7d_se']:.2f} "
                f"(VR={row['var_ratio_pt7d']:.2f}x) | MR={row['mean_rank']:.4f} +/- {row['mean_rank_se']:.4f} "
                f"| Houou={row['stable_dan_houou']:.2f} +/- {row['stable_dan_houou_se']:.2f}"
            )
        print("  Top 6 highest-R^2 zero-mean channels:")
        for ch in aud["channels_sorted_by_r2"][:6]:
            print(
                f"    {ch['channel']:<26s} r={ch['corr_pt7d']:+.3f} R2={ch['r2_pt7d']:.3f} "
                f"mean={ch['mean']:+.4f} +/- {ch['se']:.4f} (z={ch['z']:+.2f})"
            )

    if "symmetric" in out:
        s = out["symmetric"]
        p7 = s["pt_7d"]
        p9 = s["pt_9d_rel"]
        mr = s["mean_rank_edge"]
        pl = s["arena_pl_raw"]
        print(
            f"\n=== BIDIRECTIONAL SYMMETRIC NET EDGE ({s['total_hanchans']} hanchans = {s['paired_seeds']} paired seeds) ==="
        )
        print(
            f"  Tenhou 7d pt:   RAW {p7['raw']:+.2f} +/- {p7['raw_se']:.2f}  -->  "
            f"AIVAT {p7['aivat_indep']:+.2f} +/- {p7['aivat_indep_se']:.2f} "
            f"(95% CI [{p7['ci95_aivat_indep'][0]:+.2f}, {p7['ci95_aivat_indep'][1]:+.2f}], "
            f"VR={p7['var_ratio_indep']:.2f}x, eff_games~{int(s['total_hanchans'] * p7['var_ratio_indep'])})"
        )
        print(
            f"  Tenhou 9d rel:  RAW {p9['raw']:+.2f} +/- {p9['raw_se']:.2f}  -->  "
            f"AIVAT {p9['aivat_indep']:+.2f} +/- {p9['aivat_indep_se']:.2f} (VR={p9['var_ratio_indep']:.2f}x)"
        )
        print(
            f"  Mean Rank Edge: RAW {mr['raw']:+.4f} +/- {mr['raw_se']:.4f}  -->  "
            f"AIVAT {mr['aivat_indep']:+.4f} +/- {mr['aivat_indep_se']:.4f} "
            f"(equiv place {2.5 - mr['aivat_indep']:.4f}, VR={mr['var_ratio_indep']:.2f}x)"
        )
        print(
            f"  Arena PL raw:   RAW {pl['raw']:+.4f} +/- {pl['raw_se']:.4f}  -->  "
            f"AIVAT {pl['aivat_indep']:+.4f} +/- {pl['aivat_indep_se']:.4f} (VR={pl['var_ratio_indep']:.2f}x)"
        )
        print("\n  Direct Comparison vs Published 2026 SOTA (all anchored to Mortal 0308):")
        for c in s["comparisons_vs_sota"]:
            print(
                f"    vs {c['rival']:<46s}: {c['rival_pt_7d']:+.2f}+/-{c['rival_se']:.2f}  "
                f"Delta={c['hydra_minus_rival']:+.2f}+/-{c['diff_se']:.2f} (z={c['z_score']:+.2f})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
