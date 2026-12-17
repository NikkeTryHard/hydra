#!/usr/bin/env python3
"""Log Hydra3 v7.2 eval-v72 JSON benchmarks to ClearML with unit-isolated charts & alerts.

Logs RiichiDev Plackett-Luce (norm/raw + 95% CI + quad p05/p95), Tenhou pt7d,
pt9d_rel, Mean Rank, Houou/Tokujou Stable Dan, rank rates, mean score, AIVAT VR /
OOF R^2 / ridge lambda / Hotelling p / Hausman z / max|z|, combat & Oorasu playstyle
telemetry, paired-wall composite SE (`ext3_se_paired` vs `ext3_se_indep`), and
dual-ruler (`vs_mortal_fp32` & `vs_epsilon_prism`) verdicts on strictly separated charts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

if "CLEARML_CONFIG_FILE" not in os.environ:
    _default_conf = Path.home() / "tmp" / "clearml-server" / "client.conf"
    if _default_conf.exists():
        os.environ["CLEARML_CONFIG_FILE"] = str(_default_conf)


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


def log_composite_and_dual_ruler(
    logger: Any | None,
    opp_recs: dict[str, dict[str, Any]],
    it: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Compute and log paired-wall Ext3 composite and dual-ruler verdicts on unit-isolated charts."""
    ext_keys = [k for k in ("mortal0308", "epsilon760", "hydra711") if k in opp_recs]
    ext3_summary: dict[str, Any] | None = None
    if len(ext_keys) >= 2:
        ext3_summary = compute_paired_composite_se({k: opp_recs[k] for k in ext_keys})
        ext3_delta = (
            float(ext3_summary["mean_pl120"]) - S1_CANONICAL_REF["ext3_mean"]
            if len(ext_keys) == 3
            else None
        )
        ext3_summary["delta_vs_s1"] = ext3_delta
        _log_scalar(logger, "Ext3_Composite/PL120", "ext3_mean", ext3_summary["mean_pl120"], it)
        _log_scalar(logger, "Ext3_Composite/PL120", "ext3_delta_vs_s1", ext3_delta, it)
        _log_scalar(
            logger, "Ext3_Composite/PL120_SE", "ext3_se_paired", ext3_summary["se_paired"], it
        )
        _log_scalar(
            logger, "Ext3_Composite/PL120_SE", "ext3_se_indep", ext3_summary["se_indep"], it
        )
        _log_scalar(
            logger,
            "Ext3_Composite/Paired_Wall_Corr",
            "mean_pair_corr",
            ext3_summary["mean_pair_corr"],
            it,
        )
        _log_scalar(
            logger,
            "Ext3_Composite/SE_Inflation_Ratio",
            "paired_over_indep",
            ext3_summary["se_inflation_ratio"],
            it,
        )

    dual = compute_dual_ruler_verdict(opp_recs)
    if dual is not None:
        m = dual["vs_mortal"]
        m_lbl = str(dual["mortal_series_label"])
        e = dual["vs_epsilon_prism"]
        _log_scalar(logger, "Dual_Ruler/PL120", m_lbl, m["pl120"], it)
        _log_scalar(logger, "Dual_Ruler/PL120", "vs_epsilon_prism", e["pl120"], it)
        _log_scalar(
            logger, "Dual_Ruler/PL120", "dual_ruler_mean", dual["dual_ruler_mean_pl120"], it
        )
        _log_scalar(logger, "Dual_Ruler/PL120_SE", f"{m_lbl}_se", m["se"], it)
        _log_scalar(logger, "Dual_Ruler/PL120_SE", "vs_epsilon_prism_se", e["se"], it)
        _log_scalar(
            logger, "Dual_Ruler/PL120_SE", "dual_ruler_se_paired", dual["dual_ruler_se_paired"], it
        )
        _log_scalar(
            logger, "Dual_Ruler/PL120_SE", "dual_ruler_se_indep", dual["dual_ruler_se_indep"], it
        )
        _log_scalar(logger, "Dual_Ruler/Delta_vs_S1_PL120", m_lbl, m["delta_vs_s1"], it)
        _log_scalar(
            logger, "Dual_Ruler/Delta_vs_S1_PL120", "vs_epsilon_prism", e["delta_vs_s1"], it
        )
        _log_scalar(
            logger,
            "Dual_Ruler/Delta_vs_S1_PL120",
            "dual_ruler_mean",
            dual["dual_ruler_delta_vs_s1"],
            it,
        )
        _log_scalar(
            logger,
            "Dual_Ruler/Verdict_Code",
            "verdict_m1fail_0split_1gain_2superhuman",
            dual["verdict_code"],
            it,
        )
    return ext3_summary, dual


def _log_scalar(logger: Any | None, title: str, series: str, val: Any, it: int) -> None:
    if logger is None or val is None or isinstance(val, bool):
        return
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return
    if math.isfinite(fv):
        logger.report_scalar(title=title, series=series, value=fv, iteration=it)


def _scale120(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return (120.0 * fv) if math.isfinite(fv) else None


def log_eval_record(
    logger: Any | None, rec: dict[str, Any], opp_tag: str, it: int
) -> tuple[int, int]:
    """Emit all unit-isolated eval charts + alert graphs; returns (red_count, yellow_count)."""
    pfx = f"Eval_{opp_tag}"
    _log_scalar(logger, f"{pfx}/Arena_PL_Norm", "mean", rec.get("arena_pl_norm"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "mean", rec.get("arena_pl_raw"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "ci95_lo", rec.get("arena_pl_raw_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "ci95_hi", rec.get("arena_pl_raw_ci95_hi"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw", "raw_pre_aivat", rec.get("raw_arena_pl_raw"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw_Tails", "quad_p05", rec.get("arena_pl_raw_p05"), it)
    _log_scalar(logger, f"{pfx}/Arena_PL_Raw_Tails", "quad_p95", rec.get("arena_pl_raw_p95"), it)

    # RiichiDev PL on Tenhou-matched integer payout scale: 120 * arena_pl_raw = {+90, +50, -10, -130}
    _log_scalar(logger, f"{pfx}/Arena_PL120", "pl120", _scale120(rec.get("arena_pl_raw")), it)
    _log_scalar(
        logger, f"{pfx}/Arena_PL120", "ci95_lo", _scale120(rec.get("arena_pl_raw_ci95_lo")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120", "ci95_hi", _scale120(rec.get("arena_pl_raw_ci95_hi")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120", "raw_pre_aivat", _scale120(rec.get("raw_arena_pl_raw")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120_Tails", "quad_p05", _scale120(rec.get("arena_pl_raw_p05")), it
    )
    _log_scalar(
        logger, f"{pfx}/Arena_PL120_Tails", "quad_p95", _scale120(rec.get("arena_pl_raw_p95")), it
    )

    d1 = rec.get("dir_1v3") or {}
    d3 = rec.get("dir_3v1_opp") or {}
    _log_scalar(logger, f"{pfx}/Arena_PL_Bidir", "1v3_pl_raw", d1.get("arena_pl_raw"), it)
    _log_scalar(
        logger, f"{pfx}/Arena_PL120_Bidir", "1v3_pl120", _scale120(d1.get("arena_pl_raw")), it
    )
    if isinstance(d3.get("arena_pl_raw"), (int, float)):
        _log_scalar(
            logger, f"{pfx}/Arena_PL_Bidir", "3v1_neg_opp_pl_raw", -float(d3["arena_pl_raw"]), it
        )
        _log_scalar(
            logger,
            f"{pfx}/Arena_PL120_Bidir",
            "3v1_neg_opp_pl120",
            -120.0 * float(d3["arena_pl_raw"]),
            it,
        )

    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "pt7d", rec.get("pt_7d"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "ci95_lo", rec.get("pt_7d_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "ci95_hi", rec.get("pt_7d_ci95_hi"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d", "raw_pre_aivat", rec.get("raw_pt_7d"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d_Tails", "quad_p05", rec.get("pt_7d_p05"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_7d_Tails", "quad_p95", rec.get("pt_7d_p95"), it)

    _log_scalar(logger, f"{pfx}/Tenhou_PT_9d_Rel", "pt9d_rel", rec.get("pt_9d_rel"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_9d_Rel", "ci95_lo", rec.get("pt_9d_rel_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Tenhou_PT_9d_Rel", "ci95_hi", rec.get("pt_9d_rel_ci95_hi"), it)

    _log_scalar(logger, f"{pfx}/Mean_Rank", "mean_rank", rec.get("mean_rank"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank", "ci95_lo", rec.get("mean_rank_ci95_lo"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank", "ci95_hi", rec.get("mean_rank_ci95_hi"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank_Tails", "quad_p05", rec.get("mean_rank_p05"), it)
    _log_scalar(logger, f"{pfx}/Mean_Rank_Tails", "quad_p95", rec.get("mean_rank_p95"), it)

    _log_scalar(logger, f"{pfx}/Stable_Dan", "houou_dan", rec.get("stable_dan_houou"), it)
    _log_scalar(logger, f"{pfx}/Stable_Dan", "tokujou_dan", rec.get("stable_dan_tokujou"), it)

    rr = rec.get("rank_rates")
    if isinstance(rr, list) and len(rr) == 4:
        for i, label in enumerate(("r1", "r2", "r3", "r4")):
            _log_scalar(logger, f"{pfx}/Rank_Rates", label, rr[i], it)

    _log_scalar(logger, f"{pfx}/Mean_Score", "mean_score", rec.get("mean_score"), it)
    _log_scalar(logger, f"{pfx}/AIVAT_VR", "vr_factor", rec.get("aivat_vr_factor"), it)
    _log_scalar(logger, f"{pfx}/AIVAT_OOF_R2", "oof_r2", rec.get("aivat_oof_r2"), it)
    best_lam = rec.get("aivat_best_lambda")
    if (
        isinstance(best_lam, (int, float))
        and not isinstance(best_lam, bool)
        and float(best_lam) >= 0.0
    ):
        _log_scalar(logger, f"{pfx}/AIVAT_Ridge_Lambda", "best_lambda", best_lam, it)
    _log_scalar(logger, f"{pfx}/AIVAT_Hotelling_P", "hotelling_p", rec.get("aivat_hotelling_p"), it)
    _log_scalar(logger, f"{pfx}/AIVAT_Hausman_Z", "hausman_z", rec.get("aivat_hausman_z"), it)
    _log_scalar(logger, f"{pfx}/AIVAT_MaxAbsZ", "max_abs_z", rec.get("aivat_max_abs_z"), it)
    _log_scalar(logger, f"{pfx}/Eval_Speed", "games_per_sec", rec.get("games_per_sec"), it)
    _log_scalar(logger, f"{pfx}/Eval_Timeouts", "games_timed_out", rec.get("games_timed_out"), it)

    # Strictly unit-separated combat & Oorasu playstyle telemetry:
    #   - CUDA eval-v72: per-kyoku rates (pure 1v3 in `combat` / top-level, plus `combat_3v1` & `combat_all`)
    #   - TPU eval_tpu.py: per-opportunity rates (`call_rate`, `riichi_rate`, `win_take_ratio`)
    ck = float(rec.get("combat_kyokus", 0) or 0)
    has_kyoku_combat = (ck > 0.0) or isinstance(rec.get("combat"), dict)
    if has_kyoku_combat:
        c_1v3 = rec.get("combat") if isinstance(rec.get("combat"), dict) else rec
        _log_scalar(
            logger,
            f"{pfx}/Combat_Kyoku_Rates",
            "win_rate",
            c_1v3.get("win_rate", rec.get("win_rate")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Combat_Kyoku_Rates",
            "tsumo_rate",
            c_1v3.get("tsumo_rate", rec.get("tsumo_rate")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Combat_Kyoku_Rates",
            "dealin_rate",
            c_1v3.get("dealin_rate", rec.get("dealin_rate")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Combat_Kyoku_Rates",
            "riichi_rate",
            c_1v3.get("riichi_rate", rec.get("riichi_rate")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Combat_Kyoku_Rates",
            "call_rate",
            c_1v3.get("call_rate", rec.get("call_rate")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Combat_Kyoku_Rates",
            "dama_rate",
            c_1v3.get("dama_rate", rec.get("dama_rate")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Combat_Avg_Points",
            "avg_win_pts",
            c_1v3.get("avg_win_pts", rec.get("avg_win_pts")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Combat_Avg_Points",
            "avg_dealin_pts",
            c_1v3.get("avg_dealin_pts", rec.get("avg_dealin_pts")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Oorasu_Tail_Rates",
            "cert_bottom_win_share",
            c_1v3.get("cert_bottom_win_share", rec.get("cert_bottom_win_share")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Oorasu_Tail_Rates",
            "s1_2nd_to_4th_rate",
            c_1v3.get("s1_2nd_to_4th_rate", rec.get("s1_2nd_to_4th_rate")),
            it,
        )
        _log_scalar(
            logger,
            f"{pfx}/Oorasu_Tail_Rates",
            "s4_4th_escape_rate",
            c_1v3.get("s4_4th_escape_rate", rec.get("s4_4th_escape_rate")),
            it,
        )
        for sub_name, chart_sub in (
            ("combat_3v1", "Combat_3v1_Kyoku_Rates"),
            ("combat_all", "Combat_All_Kyoku_Rates"),
        ):
            csub = rec.get(sub_name)
            if isinstance(csub, dict):
                for rk in (
                    "win_rate",
                    "tsumo_rate",
                    "dealin_rate",
                    "riichi_rate",
                    "call_rate",
                    "dama_rate",
                ):
                    _log_scalar(logger, f"{pfx}/{chart_sub}", rk, csub.get(rk), it)
    elif any(
        k in rec
        for k in (
            "call_rate",
            "riichi_rate",
            "call_opp_rate",
            "riichi_opp_rate",
            "win_take_ratio",
            "win_chosen_rate",
        )
    ):
        has_kyoku_rates = rec.get("hero_kyokus") is not None
        if has_kyoku_rates:
            _log_scalar(logger, f"{pfx}/Combat_Kyoku_Rates", "call_rate", rec.get("call_rate"), it)
            _log_scalar(
                logger, f"{pfx}/Combat_Kyoku_Rates", "riichi_rate", rec.get("riichi_rate"), it
            )
        call_opp = rec.get("call_opp_rate")
        if call_opp is None and not has_kyoku_rates:
            call_opp = rec.get("call_rate")
        riichi_opp = rec.get("riichi_opp_rate")
        if riichi_opp is None and not has_kyoku_rates:
            riichi_opp = rec.get("riichi_rate")
        _log_scalar(logger, f"{pfx}/Opp_Action_Rates", "call_per_opp", call_opp, it)
        _log_scalar(logger, f"{pfx}/Opp_Action_Rates", "riichi_per_opp", riichi_opp, it)
        win_tr = rec.get("win_take_ratio")
        if win_tr is None:
            win_tr = rec.get("win_chosen_rate")
        _log_scalar(logger, f"{pfx}/Opp_Action_Rates", "win_take_ratio", win_tr, it)

    # Bidirectional symmetry diagnostic
    p1 = d1.get("arena_pl_raw")
    s1 = d1.get("arena_pl_raw_se")
    p3 = d3.get("arena_pl_raw")
    s3 = d3.get("arena_pl_raw_se")
    z_asym = 0.0
    asym_raw = 0.0
    if isinstance(p1, (int, float)) and isinstance(p3, (int, float)):
        asym_raw = abs(float(p1) + float(p3))
        _log_scalar(logger, f"{pfx}/Bidir_Asymmetry_PL120", "abs_diff_pl120", 120.0 * asym_raw, it)
        if isinstance(s1, (int, float)) and isinstance(s3, (int, float)):
            comb = math.hypot(float(s1), float(s3))
            if comb > 1.0e-9:
                z_asym = asym_raw / comb
                _log_scalar(logger, f"{pfx}/Bidir_Asymmetry_Z", "asymmetry_z", z_asym, it)

    # Stage 5 Rung-1..4 search diagnostics
    srung = float(rec.get("search_rung", 0) or 0)
    if srung > 0.0:
        _log_scalar(logger, f"{pfx}/Search_Latency_ms", "mean_ms", rec.get("search_ms_mean"), it)
        _log_scalar(logger, f"{pfx}/Search_Latency_ms", "p95_ms", rec.get("search_ms_p95"), it)
        _log_scalar(logger, f"{pfx}/Search_Latency_ms", "max_ms", rec.get("search_ms_max"), it)
        _log_scalar(
            logger, f"{pfx}/Search_Rates", "override_rate", rec.get("search_override_rate"), it
        )
        _log_scalar(
            logger, f"{pfx}/Search_Rates", "voi_skip_rate", rec.get("search_voi_skip_rate"), it
        )
        _log_scalar(logger, f"{pfx}/Search_Rates", "oorasu_rate", rec.get("search_oorasu_rate"), it)
        _log_scalar(
            logger,
            f"{pfx}/Search_Rates",
            "stratified_rate",
            rec.get("search_stratified_rate"),
            it,
        )
        cpol = rec.get("search_cont_policy_fracs")
        if isinstance(cpol, list) and len(cpol) == 3:
            _log_scalar(logger, f"{pfx}/Search_Cont_Policy", "neutral", cpol[0], it)
            _log_scalar(logger, f"{pfx}/Search_Cont_Policy", "safety", cpol[1], it)
            _log_scalar(logger, f"{pfx}/Search_Cont_Policy", "value", cpol[2], it)
        _log_scalar(
            logger,
            f"{pfx}/Search_Confirm_EB",
            "eb_lower_mean",
            rec.get("search_confirm_eb_mean"),
            it,
        )
        _log_scalar(
            logger, f"{pfx}/Search_Confirm_Z", "sparta_z_mean", rec.get("search_sparta_z_mean"), it
        )

    # Eval Red / Yellow Alerts (40-test Bonferroni + Hotelling/Hausman + conservation + symmetry + timeouts + Stage-5 search)
    mz = float(rec.get("aivat_max_abs_z", 0.0) or 0.0)
    aivat_applied = bool(rec.get("aivat_applied", True))
    gdone = float(rec.get("games_completed", 0.0) or 0.0)
    gtot = float(rec.get("games", gdone) or gdone)
    gto = float(rec.get("games_timed_out", 0.0) or 0.0)
    mscore = float(rec.get("mean_score", 25000.0) or 25000.0)
    vr = float(rec.get("aivat_vr_factor", 1.5) or 1.5)
    rr_bad = isinstance(rr, list) and len(rr) == 4 and abs(sum(float(x) for x in rr) - 1.0) > 0.01

    red_bias = 1 if (aivat_applied and mz > 4.50) else 0
    yel_bias = 1 if (aivat_applied and 3.85 < mz <= 4.50) else 0
    red_hh = 0
    yel_hh = 0
    if aivat_applied:
        for sub_d in (rec, d1, d3):
            if not isinstance(sub_d, dict):
                continue
            hp_raw = sub_d.get("aivat_hotelling_p", sub_d.get("hotelling_p"))
            hz_raw = sub_d.get("aivat_hausman_z", sub_d.get("hausman_z"))
            hp = (
                float(hp_raw)
                if isinstance(hp_raw, (int, float)) and not isinstance(hp_raw, bool)
                else None
            )
            hz = (
                float(hz_raw)
                if isinstance(hz_raw, (int, float)) and not isinstance(hz_raw, bool)
                else None
            )
            if (hp is not None and hp < 1.0e-4) or (hz is not None and abs(hz) > 4.0):
                red_hh = 1
            elif (hp is not None and hp < 1.0e-3) or (hz is not None and abs(hz) > 3.0):
                yel_hh = 1
        if red_hh:
            yel_hh = 0
    red_to = 1 if (gto >= 16.0 or (gtot > 0.0 and (gto / gtot) > 0.05)) else 0
    yel_to = 1 if (gto > 0.0 and not red_to) else 0
    red_cons = (
        1 if (gdone <= 0.0 or rr_bad or mscore < 10000.0 or mscore > 40000.0 or red_to) else 0
    )
    red_asym = (
        1 if (bool(rec.get("bidirectional", False)) and z_asym > 5.0 and asym_raw > 0.06) else 0
    )
    yel_asym = (
        1
        if (
            bool(rec.get("bidirectional", False))
            and not red_asym
            and z_asym > 3.5
            and asym_raw > 0.04
        )
        else 0
    )
    yel_vr = 1 if (aivat_applied and gdone >= 512.0 and vr < 1.02) else 0
    sp95 = float(rec.get("search_ms_p95", 0.0) or 0.0)
    scalls = float(rec.get("search_calls", 0.0) or 0.0)
    sovr = rec.get("search_override_rate")
    red_slat = 1 if (srung > 0.0 and sp95 > 2800.0) else 0
    yel_slat = 1 if (srung > 0.0 and not red_slat and sp95 > 500.0) else 0
    yel_sovr = (
        1
        if (
            srung > 0.0
            and scalls >= 100.0
            and isinstance(sovr, (int, float))
            and (float(sovr) < 0.015 or float(sovr) > 0.70)
        )
        else 0
    )
    red_cnt = red_bias + red_hh + red_cons + red_asym + red_slat
    yel_cnt = yel_bias + yel_hh + yel_to + yel_asym + yel_vr + yel_slat + yel_sovr
    sev = 2 if red_cnt > 0 else (1 if yel_cnt > 0 else 0)
    _log_scalar(logger, "Alerts/Summary_Counts", "red_count", red_cnt, it)
    _log_scalar(logger, "Alerts/Summary_Counts", "yellow_count", yel_cnt, it)
    _log_scalar(logger, "Alerts/Severity_Level", "severity_0ok_1yel_2red", sev, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"aivat_bias_{opp_tag}", red_bias, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"aivat_hotelling_hausman_{opp_tag}", red_hh, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"conservation_{opp_tag}", red_cons, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"bidir_asym_{opp_tag}", red_asym, it)
    _log_scalar(logger, "Alerts/Red_Flags", f"search_lat_red_{opp_tag}", red_slat, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"aivat_z_watch_{opp_tag}", yel_bias, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"aivat_hotelling_hausman_{opp_tag}", yel_hh, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"eval_games_timed_out_{opp_tag}", yel_to, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"bidir_asym_{opp_tag}", yel_asym, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"aivat_vr_deg_{opp_tag}", yel_vr, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"search_lat_warn_{opp_tag}", yel_slat, it)
    _log_scalar(logger, "Alerts/Yellow_Flags", f"search_ovr_anom_{opp_tag}", yel_sovr, it)
    return red_cnt, yel_cnt


def _git_and_gpu_env() -> dict[str, str]:
    env = {
        "git_sha": "unknown",
        "git_branch": "unknown",
        "git_subject": "unknown",
        "git_dirty": "unknown",
        "gpu_info": "unknown",
        "hostname": os.uname().nodename,
        "cwd": os.getcwd(),
    }
    try:
        env["git_sha"] = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], text=True, timeout=3.0
        ).strip()
        env["git_branch"] = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, timeout=3.0
        ).strip()
        env["git_subject"] = subprocess.check_output(
            ["git", "log", "-1", "--pretty=%s"], text=True, timeout=3.0
        ).strip()
        st = subprocess.check_output(["git", "status", "--porcelain"], text=True, timeout=3.0)
        env["git_dirty"] = "dirty" if st.strip() else "clean"
    except (subprocess.SubprocessError, OSError):
        pass
    try:
        env["gpu_info"] = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                text=True,
                timeout=3.0,
            )
            .strip()
            .splitlines()[0]
        )
    except (subprocess.SubprocessError, OSError, IndexError):
        pass
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload eval-v72 JSONs to ClearML with alerts")
    ap.add_argument("--project", default="Hydra3/v7.2")
    ap.add_argument("--name", required=True)
    ap.add_argument("--iter", type=int, default=0, help="Checkpoint generation/iteration index")
    ap.add_argument("--tags", default="v7.2,eval,plackett_luce,aivat")
    ap.add_argument(
        "--description",
        default="",
        help="Verbose Markdown description of eval objective, checkpoints, setup, and findings",
    )
    ap.add_argument("--config-json", default="", help="Optional extra JSON config dictionary")
    ap.add_argument(
        "--hardware-label",
        default="",
        help="Optional hardware/GPU label override (for remote GH200 / TPU evals logged locally)",
    )
    ap.add_argument(
        "--git-sha",
        default="",
        help="Optional git commit SHA override (for remote evals logged locally)",
    )
    ap.add_argument(
        "--log-file",
        action="append",
        default=[],
        help="Optional raw eval log file(s) to stream verbatim into ClearML Console and attach",
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("json_files", nargs="+", help="One or more eval-v72 JSON files")
    args = ap.parse_args()

    loaded: list[tuple[Path, dict[str, Any]]] = []
    for jf in args.json_files:
        p = Path(jf)
        loaded.append((p, json.loads(p.read_text(encoding="utf-8"))))

    env_meta = _git_and_gpu_env()
    if args.hardware_label.strip():
        env_meta["gpu_info"] = args.hardware_label.strip()
    if args.git_sha.strip():
        env_meta["git_sha"] = args.git_sha.strip()
    extra_cfg: dict[str, Any] = {}
    if args.config_json:
        try:
            parsed = json.loads(args.config_json)
            if isinstance(parsed, dict):
                extra_cfg = parsed
        except json.JSONDecodeError:
            pass

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    summary_lines = [
        f"# {args.name}",
        "",
        "## Objective & Methodology",
        args.description.strip()
        if args.description.strip()
        else (
            "Hydra3 v7.2 GPU-native MahCu paired bidirectional Plackett-Luce AIVAT evaluation. "
            "Reports RiichiDev Arena PL120 ({+90, +50, -10, -130}), raw PL, Tenhou pt7d, pt9d_rel, "
            "Mean Rank, Stable Dan, AIVAT variance reduction & bias z-audit, and search telemetry."
        ),
        "",
        "## Provenance & Hardware Environment",
        f"- **Git Commit:** `{env_meta['git_sha']}` (`{env_meta['git_branch']}`, `{env_meta['git_dirty']}`)",
        f"- **Commit Subject:** {env_meta['git_subject']}",
        f"- **GPU / Driver:** `{env_meta['gpu_info']}`",
        f"- **Host / CWD:** `{env_meta['hostname']}` | `{env_meta['cwd']}`",
        f"- **Iteration:** `{args.iter}` | **Tags:** `{', '.join(tags)}`",
        "",
        "## Evaluated Benchmarks",
    ]
    eval_cfg_dict: dict[str, Any] = dict(extra_cfg)
    canonical_opp_recs: dict[str, dict[str, Any]] = {}
    for idx, (p, rec) in enumerate(loaded):
        opp_tag = str(rec.get("opp_type", p.stem))
        ot_l = opp_tag.lower()
        stem_l = p.stem.lower()
        if "_latest" not in stem_l and not stem_l.startswith("latest_"):
            if "mortal" in ot_l or "mortal" in stem_l:
                canonical_opp_recs.setdefault("mortal0308", rec)
            elif "epsilon" in ot_l or "epsilon" in stem_l or "prism" in stem_l:
                canonical_opp_recs.setdefault("epsilon760", rec)
            elif ot_l == "v71" or "hydra711" in stem_l:
                canonical_opp_recs.setdefault("hydra711", rec)
        pl_raw = float(rec.get("arena_pl_raw", 0.0) or 0.0)
        pl_se = float(rec.get("arena_pl_raw_se", 0.0) or 0.0)
        oof_r2 = rec.get("aivat_oof_r2")
        best_lam = rec.get("aivat_best_lambda")
        aivat_extra = ""
        if isinstance(oof_r2, (int, float)) and not isinstance(oof_r2, bool):
            lam_s = (
                f"{float(best_lam):.2f}"
                if isinstance(best_lam, (int, float))
                and not isinstance(best_lam, bool)
                and float(best_lam) >= 0.0
                else "null"
            )
            aivat_extra = f", `OOF_R2={float(oof_r2):.4f}`, `lambda={lam_s}`"
        summary_lines.append(
            f"- **`{p.name}`** (`{opp_tag}`, `N={rec.get('games_completed')}`, "
            f"`bidir={rec.get('bidirectional')}`, `aivat={rec.get('aivat_applied')}`, "
            f"`search_rung={rec.get('search_rung', 0)}`):\n"
            f"  - Candidate: `{rec.get('cand_ckpt', 'unknown')}` (`{rec.get('cand_arch', '?')}`)\n"
            f"  - Opponent: `{rec.get('opp_ckpt', 'unknown')}` (`{opp_tag}`, `prec={rec.get('opp_prec', 'auto')}`)\n"
            f"  - **PL120:** `{120.0 * pl_raw:+.2f} ± {120.0 * pl_se:.2f}` "
            f"(raw `{pl_raw:+.4f} ± {pl_se:.4f}`), **pt7d:** `{rec.get('pt_7d', 0.0):+.2f} ± {rec.get('pt_7d_se', 0.0):.2f}`, "
            f"**pt9d_rel:** `{rec.get('pt_9d_rel', 0.0):+.2f}`, **MR:** `{rec.get('mean_rank', 2.5):.4f}`, "
            f"**VR:** `{rec.get('aivat_vr_factor', 1.0):.2f}x` (`max|z|={rec.get('aivat_max_abs_z', 0.0):.2f}`{aivat_extra})"
        )
        if float(rec.get("combat_kyokus", 0) or 0) > 0.0:
            summary_lines.append(
                f"  - **Combat/Oorasu (`{int(rec.get('combat_kyokus', 0))}` kyokus):** "
                f"`win={100.0 * float(rec.get('win_rate', 0.0)):.2f}%`, "
                f"`dealin={100.0 * float(rec.get('dealin_rate', 0.0)):.2f}%`, "
                f"`riichi={100.0 * float(rec.get('riichi_rate', 0.0)):.2f}%`, "
                f"`call={100.0 * float(rec.get('call_rate', 0.0)):.2f}%`, "
                f"`dama={100.0 * float(rec.get('dama_rate', 0.0)):.2f}%`, "
                f"`avg_win={float(rec.get('avg_win_pts', 0.0)):.0f}`, "
                f"`avg_di={float(rec.get('avg_dealin_pts', 0.0)):.0f}`, "
                f"`cert_bot={100.0 * float(rec.get('cert_bottom_win_share', 0.0)):.2f}%`, "
                f"`s1_2->4={100.0 * float(rec.get('s1_2nd_to_4th_rate', 0.0)):.2f}%`, "
                f"`s4_4_esc={100.0 * float(rec.get('s4_4th_escape_rate', 0.0)):.2f}%`"
            )
        if float(rec.get("search_rung", 0) or 0) > 0.0:
            summary_lines.append(
                f"  - **Search Rung-{rec.get('search_rung')}:** "
                f"`worlds={rec.get('search_worlds')}`, `screen={rec.get('search_screen_worlds')}`, "
                f"`confirm={rec.get('search_confirm_worlds')}`, `tau={rec.get('search_tau')}`, "
                f"`override={100.0 * float(rec.get('search_override_rate', 0.0) or 0.0):.2f}%`, "
                f"`ms(mean/p95/max)={rec.get('search_ms_mean', 0.0):.2f}/"
                f"{rec.get('search_ms_p95', 0.0):.2f}/{rec.get('search_ms_max', 0.0):.2f}`"
            )
        eval_cfg_dict[f"eval_{idx}_{p.stem}"] = {
            k: rec.get(k)
            for k in (
                "cand_ckpt",
                "cand_arch",
                "opp_ckpt",
                "opp_type",
                "games_completed",
                "seed",
                "bidirectional",
                "aivat_applied",
                "search_rung",
                "search_worlds",
                "search_screen_worlds",
                "search_confirm_worlds",
                "search_tau",
            )
            if k in rec
        }
    ext3_preview = (
        compute_paired_composite_se(
            {
                k: canonical_opp_recs[k]
                for k in ("mortal0308", "epsilon760", "hydra711")
                if k in canonical_opp_recs
            }
        )
        if len(canonical_opp_recs) >= 2
        else None
    )
    dual_preview = compute_dual_ruler_verdict(canonical_opp_recs)
    if ext3_preview is not None or dual_preview is not None:
        summary_lines.extend(["", "## Paired-Wall Composite & Dual-Ruler Gate"])
    if ext3_preview is not None:
        summary_lines.append(
            f"- **External Composite ({'/'.join(ext3_preview['opponents'])}):** "
            f"`{ext3_preview['mean_pl120']:+.2f} ± {ext3_preview['se_paired']:.2f}` PL120 "
            f"(paired-wall SE=`{ext3_preview['se_paired']:.2f}` vs naive indep SE=`{ext3_preview['se_indep']:.2f}`, "
            f"inflation=`{100.0 * (ext3_preview['se_inflation_ratio'] - 1.0):+.1f}%`, "
            f"mean_corr=`{ext3_preview['mean_pair_corr']:+.3f}`, method=`{ext3_preview['se_method']}`)"
        )
        eval_cfg_dict["ext3_paired_summary"] = ext3_preview
    if dual_preview is not None:
        m = dual_preview["vs_mortal"]
        m_lbl = str(dual_preview["mortal_series_label"])
        e = dual_preview["vs_epsilon_prism"]
        summary_lines.append(
            f"- **Dual-Ruler Verdict:** `{dual_preview['verdict']}` "
            f"(dual_mean=`{dual_preview['dual_ruler_mean_pl120']:+.2f} ± {dual_preview['dual_ruler_se_paired']:.2f}` "
            f"paired / `{dual_preview['dual_ruler_se_indep']:.2f}` indep, "
            f"delta_vs_S1=`{dual_preview['dual_ruler_delta_vs_s1']:+.2f}`)\n"
            f"  - `{m_lbl}`: `{m['pl120']:+.2f} ± {m['se']:.2f}` PL120 "
            f"(delta_vs_S1=`{m['delta_vs_s1']:+.2f}`, prec=`{m['opp_prec']}`, fp32_verified=`{m['fp32_verified']}`)\n"
            f"  - `vs_epsilon_prism`: `{e['pl120']:+.2f} ± {e['se']:.2f}` PL120 "
            f"(delta_vs_S1=`{e['delta_vs_s1']:+.2f}`, prec=`{e['opp_prec']}`)"
        )
        eval_cfg_dict["dual_ruler_verdict"] = dual_preview
    verbose_desc = "\n".join(summary_lines)

    task = None
    logger = None
    if not args.dry_run:
        from clearml import Task

        task = Task.init(
            project_name=args.project,
            task_name=args.name,
            task_type=Task.TaskTypes.testing,
            tags=tags,
            auto_connect_frameworks=False,
            auto_resource_monitoring=False,
        )
        task.set_comment(verbose_desc)
        task.connect(eval_cfg_dict, name="EvalConfig")
        task.connect(env_meta, name="Environment")
        try:
            task.set_user_properties(
                {"name": "git_sha", "value": env_meta["git_sha"], "description": "HEAD commit SHA"},
                {
                    "name": "gpu",
                    "value": env_meta["gpu_info"],
                    "description": "GPU hardware & driver",
                },
                {
                    "name": "num_json_files",
                    "value": str(len(loaded)),
                    "description": "Number of eval JSONs logged",
                },
                {
                    "name": "iter",
                    "value": str(args.iter),
                    "description": "Checkpoint generation/iteration",
                },
            )
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            print(
                f"[v72_clearml_eval_log] WARN: set_user_properties failed: {exc}", file=sys.stderr
            )
        logger = task.get_logger()
        logger.report_text(verbose_desc, print_console=False)
        print(f"[v72_clearml_eval_log] task_id={task.id} url={task.get_output_log_web_page()}")

    tot_r = 0
    tot_y = 0
    for _idx, (p, rec) in enumerate(loaded):
        opp_tag = (
            p.stem
            if len(loaded) > 1
            and len({str(r.get("opp_type", fp.stem)) for fp, r in loaded}) < len(loaded)
            else str(rec.get("opp_type", p.stem))
        )
        rc, yc = log_eval_record(logger, rec, opp_tag, args.iter)
        tot_r += rc
        tot_y += yc
        pl_raw = float(rec.get("arena_pl_raw", 0.0) or 0.0)
        line = (
            f"[eval-log] {p.name} ({opp_tag}): PL120={120.0 * pl_raw:+.2f} "
            f"(PL_raw={pl_raw:+.4f}) pt7d={rec.get('pt_7d', 0.0):+.2f} "
            f"pt9d_rel={rec.get('pt_9d_rel', 0.0):+.2f} "
            f"MR={rec.get('mean_rank', 2.5):.4f} red={rc} yellow={yc}"
        )
        print(line)
        if logger is not None:
            logger.report_text(line, print_console=False)
        if task is not None:
            try:
                task.upload_artifact(name=f"eval_{p.stem}", artifact_object=str(p))
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                print(
                    f"[v72_clearml_eval_log] WARN: upload_artifact eval_{p.stem} failed: {exc}",
                    file=sys.stderr,
                )

    # Emit unioned Summary_Counts across all logged evals at args.iter so earlier REDs are never overwritten
    if len(loaded) > 1:
        tot_sev = 2 if tot_r > 0 else (1 if tot_y > 0 else 0)
        _log_scalar(logger, "Alerts/Summary_Counts", "red_count", tot_r, args.iter)
        _log_scalar(logger, "Alerts/Summary_Counts", "yellow_count", tot_y, args.iter)
        _log_scalar(logger, "Alerts/Severity_Level", "severity_0ok_1yel_2red", tot_sev, args.iter)

    ext3_logged, dual_logged = log_composite_and_dual_ruler(logger, canonical_opp_recs, args.iter)
    if ext3_logged is not None:
        ext_line = (
            f"[eval-log] EXT-PAIRED ({'/'.join(ext3_logged['opponents'])}): "
            f"PL120={ext3_logged['mean_pl120']:+.2f} ± {ext3_logged['se_paired']:.2f} "
            f"(indep={ext3_logged['se_indep']:.2f}, corr={ext3_logged['mean_pair_corr']:+.3f}, "
            f"method={ext3_logged['se_method']})"
        )
        print(ext_line)
        if logger is not None:
            logger.report_text(ext_line, print_console=False)
    if dual_logged is not None:
        m = dual_logged["vs_mortal"]
        m_lbl = str(dual_logged["mortal_series_label"])
        e = dual_logged["vs_epsilon_prism"]
        dual_line = (
            f"[eval-log] DUAL-RULER={dual_logged['verdict']} "
            f"dual={dual_logged['dual_ruler_mean_pl120']:+.2f}±{dual_logged['dual_ruler_se_paired']:.2f} "
            f"({m_lbl}={m['pl120']:+.2f}±{m['se']:.2f} [fp32={m['fp32_verified']}], "
            f"vs_epsilon_prism={e['pl120']:+.2f}±{e['se']:.2f})"
        )
        print(dual_line)
        if logger is not None:
            logger.report_text(dual_line, print_console=False)

    for lf in args.log_file:
        lp = Path(lf)
        if lp.exists():
            txt = lp.read_text(encoding="utf-8", errors="replace")
            if logger is not None and txt.strip():
                logger.report_text(f"=== Raw Log: {lp.name} ===\n{txt}", print_console=False)
            if task is not None:
                try:
                    task.upload_artifact(name=f"log_{lp.stem}", artifact_object=str(lp))
                except (OSError, RuntimeError, ValueError, TypeError) as exc:
                    print(
                        f"[v72_clearml_eval_log] WARN: upload_artifact log_{lp.stem} failed: {exc}",
                        file=sys.stderr,
                    )

    if logger is not None:
        logger.flush()
    if task is not None:
        task.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
