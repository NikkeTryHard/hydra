"""ClearML chart and alert emission for eval-v72 records."""

from __future__ import annotations

import math
from typing import Any

from .collect import (
    S1_CANONICAL_REF,
    compute_dual_ruler_verdict,
    compute_paired_composite_se,
)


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
