"""Paired-wall composite and dual-ruler statistics for eval-v72 records."""

from __future__ import annotations

import math
from typing import Any

S1_CANONICAL_REF: dict[str, float] = {
    "mortal0308": -22.89,
    "epsilon760": -26.06,
    "hydra711": -28.08,
    "ext3_mean": -25.68,
    "dual_ruler_mean": -24.475,
}


def extract_pl120_and_se(rec: dict[str, Any]) -> tuple[float, float]:
    """Return (pl120_mean, pl120_se) from an eval-v72 JSON dict."""
    if "aivat_arena_pl120" in rec:
        return float(rec["aivat_arena_pl120"]), float(rec.get("aivat_arena_pl120_se", 0.0) or 0.0)
    pl_raw = float(rec.get("arena_pl_raw", 0.0) or 0.0)
    pl_se = float(rec.get("arena_pl_raw_se", 0.0) or 0.0)
    return 120.0 * pl_raw, 120.0 * pl_se


def compute_paired_composite_se(
    opp_recs: dict[str, dict[str, Any]],
    conservative_rho: float = 0.11,
) -> dict[str, Any]:
    """Compute composite mean PL120 and exact paired-wall SE alongside naive indep SE.

    When all opponents share identical `(seed, bidirectional, indep_dir_seeds)` and emit
    equal-length `quad_pl120_net` arrays (`N >= 2`), computes exact paired-wall SE directly
    from the per-quad composite average, capturing shared-wall cross-opponent covariance.
    Falls back to a conservative shared-wall correlation adjustment when seeds match without
    per-quad arrays, or to exact independent SE when opponents use distinct seeds.
    """
    keys = list(opp_recs.keys())
    m = len(keys)
    if m == 0:
        return {
            "opponents": [],
            "mean_pl120": 0.0,
            "se_indep": 0.0,
            "se_paired": 0.0,
            "se_method": "empty",
            "se_inflation_ratio": 1.0,
            "mean_pair_corr": 0.0,
            "pair_corrs": {},
            "n_quads": 0,
        }

    means: dict[str, float] = {}
    ses: dict[str, float] = {}
    for k in keys:
        pl, se = extract_pl120_and_se(opp_recs[k])
        means[k] = pl
        ses[k] = se

    comp_mean = sum(means.values()) / m
    se_indep = math.sqrt(sum(s * s for s in ses.values())) / m
    if m == 1:
        return {
            "opponents": keys,
            "mean_pl120": comp_mean,
            "se_indep": se_indep,
            "se_paired": se_indep,
            "se_method": "single_opp",
            "se_inflation_ratio": 1.0,
            "mean_pair_corr": 0.0,
            "pair_corrs": {},
            "n_quads": len(opp_recs[keys[0]].get("quad_pl120_net") or []),
        }

    seeds = {opp_recs[k].get("seed") for k in keys}
    bidirs = {bool(opp_recs[k].get("bidirectional", False)) for k in keys}
    indeps = {bool(opp_recs[k].get("indep_dir_seeds", False)) for k in keys}
    shared_walls = (len(seeds) == 1) and (None not in seeds) and (len(bidirs) == 1)
    quad_vecs: dict[str, list[float]] = {}
    all_have_quads = shared_walls and (len(indeps) == 1)
    if all_have_quads:
        for k in keys:
            raw_q = opp_recs[k].get("quad_pl120_net")
            if isinstance(raw_q, list) and len(raw_q) >= 2:
                quad_vecs[k] = [float(x) for x in raw_q]
            else:
                all_have_quads = False
                break
        if all_have_quads and len({len(v) for v in quad_vecs.values()}) != 1:
            all_have_quads = False

    pair_corrs: dict[str, float] = {}
    if all_have_quads:
        n = len(quad_vecs[keys[0]])
        avg_q = [sum(quad_vecs[k][i] for k in keys) / m for i in range(n)]
        q_mean = sum(avg_q) / n
        q_var = sum((x - q_mean) ** 2 for x in avg_q) / (n - 1)
        se_paired = math.sqrt(max(0.0, q_var) / n)
        q_means = {k: sum(quad_vecs[k]) / n for k in keys}
        q_vars = {k: sum((x - q_means[k]) ** 2 for x in quad_vecs[k]) / (n - 1) for k in keys}
        for i in range(m):
            for j in range(i + 1, m):
                ka, kb = keys[i], keys[j]
                denom = math.sqrt(max(0.0, q_vars[ka] * q_vars[kb]))
                if denom > 1.0e-12:
                    cov = sum(
                        (quad_vecs[ka][t] - q_means[ka]) * (quad_vecs[kb][t] - q_means[kb])
                        for t in range(n)
                    ) / (n - 1)
                    pair_corrs[f"{ka}_vs_{kb}"] = cov / denom
                else:
                    pair_corrs[f"{ka}_vs_{kb}"] = 0.0
        mean_corr = sum(pair_corrs.values()) / len(pair_corrs) if pair_corrs else 0.0
        infl = (se_paired / se_indep) if se_indep > 1.0e-12 else 1.0
        return {
            "opponents": keys,
            "mean_pl120": comp_mean,
            "se_indep": se_indep,
            "se_paired": se_paired,
            "se_method": "paired_quad_cov",
            "se_inflation_ratio": infl,
            "mean_pair_corr": mean_corr,
            "pair_corrs": pair_corrs,
            "n_quads": n,
        }

    if shared_walls:
        var_sum = sum(ses[k] * ses[k] for k in keys)
        for i in range(m):
            for j in range(i + 1, m):
                var_sum += 2.0 * conservative_rho * ses[keys[i]] * ses[keys[j]]
        se_paired = math.sqrt(max(0.0, var_sum)) / m
        infl = (se_paired / se_indep) if se_indep > 1.0e-12 else 1.0
        return {
            "opponents": keys,
            "mean_pl120": comp_mean,
            "se_indep": se_indep,
            "se_paired": se_paired,
            "se_method": f"conservative_shared_wall_rho{conservative_rho:.2f}",
            "se_inflation_ratio": infl,
            "mean_pair_corr": conservative_rho,
            "pair_corrs": {},
            "n_quads": 0,
        }

    return {
        "opponents": keys,
        "mean_pl120": comp_mean,
        "se_indep": se_indep,
        "se_paired": se_indep,
        "se_method": "independent_seeds",
        "se_inflation_ratio": 1.0,
        "mean_pair_corr": 0.0,
        "pair_corrs": {},
        "n_quads": 0,
    }


def compute_dual_ruler_verdict(opp_recs: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    """Compute dual-ruler gate verdict across Mortal-0308 FP32 AND Epsilon-Prism v760."""
    mortal_rec: dict[str, Any] | None = None
    eps_rec: dict[str, Any] | None = None
    for k, rec in opp_recs.items():
        ot = str(rec.get("opp_type", k)).lower()
        kl = k.lower()
        if mortal_rec is None and ("mortal" in ot or "mortal" in kl):
            mortal_rec = rec
        if eps_rec is None and ("epsilon" in ot or "epsilon" in kl or "prism" in kl):
            eps_rec = rec
    if mortal_rec is None or eps_rec is None:
        return None

    m_pl, m_se = extract_pl120_and_se(mortal_rec)
    e_pl, e_se = extract_pl120_and_se(eps_rec)
    m_prec = str(mortal_rec.get("opp_prec", "auto")).lower().strip() or "auto"
    m_fp32 = (m_prec == "fp32") or bool(mortal_rec.get("opp_fp32", False))
    if m_fp32 and m_prec in ("auto", ""):
        m_prec = "fp32"
    m_label = "vs_mortal_fp32" if m_fp32 else f"vs_mortal_{m_prec}"
    m_delta = m_pl - S1_CANONICAL_REF["mortal0308"]
    e_delta = e_pl - S1_CANONICAL_REF["epsilon760"]

    dual_comp = compute_paired_composite_se({"mortal0308": mortal_rec, "epsilon760": eps_rec})
    dual_mean = float(dual_comp["mean_pl120"])
    dual_se_paired = float(dual_comp["se_paired"])
    dual_se_indep = float(dual_comp["se_indep"])
    dual_delta = dual_mean - S1_CANONICAL_REF["dual_ruler_mean"]

    tie_eps = 0.05
    if not m_fp32:
        # Gate ALL PASS_* verdicts strictly on verified FP32 mortal_min!
        verdict = "UNVERIFIED_NON_FP32_MORTAL"
        verdict_code = -1
    elif m_pl > 0.0 and e_pl > 0.0:
        verdict = "PASS_SUPERHUMAN"
        verdict_code = 2
    elif m_delta > tie_eps and e_delta > tie_eps:
        verdict = "PASS_DUAL_GAIN"
        verdict_code = 1
    elif abs(m_delta) <= tie_eps and abs(e_delta) <= tie_eps:
        verdict = "TIE_AT_S1"
        verdict_code = 0
    elif m_delta < -tie_eps and e_delta < -tie_eps:
        verdict = "FAIL_REGRESSION"
        verdict_code = -1
    else:
        verdict = "WARN_SPLIT_RULER"
        verdict_code = 0

    mortal_entry = {
        "pl120": m_pl,
        "se": m_se,
        "delta_vs_s1": m_delta,
        "opp_prec": m_prec,
        "fp32_verified": m_fp32,
        "beats_s1": m_delta > 0.0,
        "beats_s1_2se": m_delta > 2.0 * m_se,
        "beats_ruler_0": m_pl > 0.0,
    }
    res: dict[str, Any] = {
        "mortal_series_label": m_label,
        "vs_mortal": mortal_entry,
        "vs_epsilon_prism": {
            "pl120": e_pl,
            "se": e_se,
            "delta_vs_s1": e_delta,
            "opp_prec": str(eps_rec.get("opp_prec", "auto")).lower(),
            "beats_s1": e_delta > 0.0,
            "beats_s1_2se": e_delta > 2.0 * e_se,
            "beats_ruler_0": e_pl > 0.0,
        },
        "dual_ruler_mean_pl120": dual_mean,
        "dual_ruler_se_paired": dual_se_paired,
        "dual_ruler_se_indep": dual_se_indep,
        "dual_ruler_se_method": dual_comp["se_method"],
        "dual_ruler_delta_vs_s1": dual_delta,
        "mortal_fp32_verified": m_fp32,
        "verdict": verdict,
        "verdict_code": verdict_code,
    }
    if m_fp32:
        res["vs_mortal_fp32"] = mortal_entry
    return res
