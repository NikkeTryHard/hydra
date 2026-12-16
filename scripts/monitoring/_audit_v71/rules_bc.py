"""Go/No-Go Gate A (Stage-1 BC smoke) and Gate B (Stage-1 BC final validation/gauntlet)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .io_metrics import (
    _as_float,
    _as_int,
    _extract_g1_metrics,
    _load_json_or_last_jsonl,
    _step_of,
    agg,
    fmt,
    gval,
    parse_log,
)


def _make_gate_result(gate: str, checks: list[dict[str, Any]]) -> dict[str, Any]:
    counts = {"pass": 0, "warn": 0, "fail": 0, "missing": 0}
    rows: list[list[str]] = [["Category", "Metric", "Value", "Target", "Status", "Detail"]]
    for chk in checks:
        st = chk["status"]
        counts[st.lower()] = counts.get(st.lower(), 0) + 1
        rows.append(
            [
                str(chk["category"]),
                str(chk["metric"]),
                str(chk["value_str"]),
                str(chk["target"]),
                str(st),
                str(chk["detail"]),
            ]
        )
    if counts["fail"] > 0:
        status = "FAIL"
        passed = False
    elif counts["missing"] > 0 and counts["pass"] == 0:
        status = "INCOMPLETE"
        passed = False
    else:
        status = "PASS" if counts["missing"] == 0 else "PARTIAL_PASS"
        passed = counts["fail"] == 0 and counts["missing"] == 0
    return {
        "gate": gate,
        "passed": passed,
        "status": status,
        "summary": counts,
        "checks": checks,
        "table_rows": rows,
    }


def _chk(
    category: str,
    metric: str,
    val: Any,
    target: str,
    *,
    pass_cond: bool | None,
    fail_cond: bool | None = None,
    spec: str = ".4f",
    detail: str = "",
) -> dict[str, Any]:
    if val is None or pass_cond is None:
        return {
            "category": category,
            "metric": metric,
            "value": val,
            "value_str": "missing",
            "target": target,
            "status": "MISSING",
            "detail": detail or "metric not present in log/report",
        }
    vstr = (
        fmt(val, spec) if isinstance(val, (int, float)) and not isinstance(val, bool) else str(val)
    )
    if fail_cond is True:
        st = "FAIL"
    elif pass_cond:
        st = "PASS"
    elif fail_cond is False:
        st = "WARN"
    else:
        st = "FAIL"
    return {
        "category": category,
        "metric": metric,
        "value": val,
        "value_str": vstr,
        "target": target,
        "status": st,
        "detail": detail,
    }


def evaluate_gate_a(log_path: str | Path) -> dict[str, Any]:
    """Evaluate Gate A: Stage 1 BC 50k-Step Smoke Test (extract_Wave2D.md §3.1)."""
    d = parse_log(log_path)
    vals = d["bc_vals"] or d["vals"]
    chunks = d["bc_chunks"]
    done = d["bc_done"] or {}
    lv = vals[-1] if vals else done
    checks: list[dict[str, Any]] = []

    nf = sum(int(gval(r, "nonfinite_skips", "skips") or 0) for r in chunks)
    if done and gval(done, "nonfinite_skips", "skips") is not None:
        nf = max(nf, int(gval(done, "nonfinite_skips", "skips")))
    if lv and gval(lv, "nonfinite_skips", "skips") is not None:
        nf = max(nf, int(gval(lv, "nonfinite_skips", "skips")))
    checks.append(
        _chk(
            "Numerical",
            "nonfinite_skips",
            nf,
            "== 0",
            pass_cond=(nf == 0),
            fail_cond=(nf > 0),
            spec=".0f",
        )
    )

    gclip = agg(chunks[-10:], "grad_clip_frac") if chunks else _as_float(gval(lv, "grad_clip_frac"))
    checks.append(
        _chk(
            "Numerical",
            "grad_clip_frac",
            gclip,
            "< 0.05 (fail >= 0.15)",
            pass_cond=(gclip < 0.05) if gclip is not None else None,
            fail_cond=(gclip >= 0.15) if gclip is not None else None,
        )
    )

    # Monotonic loss & 25k -> 50k val_ce drop
    vce_series = [
        (_step_of(v), _as_float(v.get("val_ce")))
        for v in vals
        if _as_float(v.get("val_ce")) is not None
    ]
    mono_ok: bool | None = None
    if len(vce_series) >= 3:
        tail_vals = [x[1] for x in vce_series if x[1] is not None]
        mono_ok = all(tail_vals[i + 1] <= tail_vals[i] + 1e-4 for i in range(len(tail_vals) - 1))
    checks.append(
        _chk(
            "Numerical",
            "val_ce_monotonic",
            mono_ok,
            "strictly non-increasing across evals",
            pass_cond=mono_ok,
            fail_cond=(mono_ok is False),
        )
    )

    vce = _as_float(gval(lv, "val_ce"))
    checks.append(
        _chk(
            "Policy CE",
            "val_ce",
            vce,
            "<= 0.62 (fail > 0.68)",
            pass_cond=(vce <= 0.62) if vce is not None else None,
            fail_cond=(vce > 0.68) if vce is not None else None,
        )
    )

    ce_drop: float | None = None
    if len(vce_series) >= 2:
        mid_idx = len(vce_series) // 2 - 1 if len(vce_series) >= 3 else 0
        c_mid = vce_series[mid_idx][1]
        c_end = vce_series[-1][1]
        if c_mid is not None and c_end is not None:
            ce_drop = c_mid - c_end
    checks.append(
        _chk(
            "Policy CE",
            "val_ce_drop_25k_to_50k",
            ce_drop,
            ">= 0.025 (fail < 0.010)",
            pass_cond=(ce_drop >= 0.025) if ce_drop is not None else None,
            fail_cond=(ce_drop < 0.010) if ce_drop is not None else None,
        )
    )

    top1 = _as_float(gval(lv, "val_top1"))
    dtop1 = _as_float(gval(lv, "val_discard_top1"))
    checks.append(
        _chk(
            "Policy Acc",
            "val_top1",
            top1,
            ">= 0.780 (fail < 0.750)",
            pass_cond=(top1 >= 0.780) if top1 is not None else None,
            fail_cond=(top1 < 0.750) if top1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Policy Acc",
            "val_discard_top1",
            dtop1,
            ">= 0.720 (fail < 0.690)",
            pass_cond=(dtop1 >= 0.720) if dtop1 is not None else None,
            fail_cond=(dtop1 < 0.690) if dtop1 is not None else None,
        )
    )

    cf1 = _as_float(gval(lv, "val_call_f1"))
    rf1 = _as_float(gval(lv, "val_riichi_f1"))
    checks.append(
        _chk(
            "Tactical F1",
            "val_call_f1",
            cf1,
            ">= 0.62 (fail < 0.52)",
            pass_cond=(cf1 >= 0.62) if cf1 is not None else None,
            fail_cond=(cf1 < 0.52) if cf1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_f1",
            rf1,
            ">= 0.80 (fail < 0.72)",
            pass_cond=(rf1 >= 0.80) if rf1 is not None else None,
            fail_cond=(rf1 < 0.72) if rf1 is not None else None,
        )
    )

    lstd = _as_float(gval(lv, "val_logit_std"))
    oc = _as_float(gval(lv, "val_overconf"))
    max_logit = _as_float(gval(lv, "val_logit_max_abs", "val_max_abs_logit", "max_abs_logit"))
    checks.append(
        _chk(
            "Calibration",
            "val_logit_std",
            lstd,
            "[1.8, 4.2] (fail > 4.6)",
            pass_cond=(1.8 <= lstd <= 4.2) if lstd is not None else None,
            fail_cond=(lstd > 4.6) if lstd is not None else None,
            spec=".3f",
        )
    )
    checks.append(
        _chk(
            "Calibration",
            "abs(val_overconf)",
            abs(oc) if oc is not None else None,
            "<= 0.035 (fail > 0.06)",
            pass_cond=(abs(oc) <= 0.035) if oc is not None else None,
            fail_cond=(abs(oc) > 0.06) if oc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Calibration",
            "max_abs_logit",
            max_logit,
            "<= 18.0 (fail > 18.001)",
            pass_cond=(max_logit <= 18.0) if max_logit is not None else None,
            fail_cond=(max_logit > 18.001) if max_logit is not None else None,
            spec=".3f",
        )
    )

    g1m = _extract_g1_metrics(lv)
    checks.append(
        _chk(
            "G1 Health",
            "g1_dead_heads",
            g1m["dead_heads"],
            "== 0",
            pass_cond=(g1m["dead_heads"] == 0) if g1m["dead_heads"] is not None else None,
            fail_cond=(g1m["dead_heads"] > 0) if g1m["dead_heads"] is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "G1 Health",
            "g1_min_head_std",
            g1m["min_head_std"],
            "> 0.02 (fail < 0.01)",
            pass_cond=(g1m["min_head_std"] > 0.02) if g1m["min_head_std"] is not None else None,
            fail_cond=(g1m["min_head_std"] < 0.01) if g1m["min_head_std"] is not None else None,
        )
    )

    b1_first = (
        _as_float(gval(vals[0], "val_b1_loss", "b1_loss", "b1_ownership_nll", "val_b1_nll"))
        if vals
        else None
    )
    b1_last = _as_float(gval(lv, "val_b1_loss", "b1_loss", "b1_ownership_nll", "val_b1_nll"))
    b1_drop_pct = (
        ((b1_first - b1_last) / b1_first * 100.0)
        if (b1_first and b1_last is not None and b1_first > 0)
        else None
    )
    checks.append(
        _chk(
            "Belief Heads",
            "b1_nll_drop_pct",
            b1_drop_pct,
            ">= 8.0%",
            pass_cond=(b1_drop_pct >= 8.0) if b1_drop_pct is not None else None,
            fail_cond=(b1_drop_pct <= 0.0) if b1_drop_pct is not None else None,
            spec=".2f",
        )
    )
    b2_auc = _as_float(gval(lv, "b2_tenpai_auroc", "val_b2_tenpai_auroc"))
    b3_ev = _as_float(gval(lv, "b3_hlgauss_ev", "val_b3_hlgauss_ev"))
    checks.append(
        _chk(
            "Belief Heads",
            "b2_tenpai_auroc",
            b2_auc,
            ">= 0.80 (fail < 0.72)",
            pass_cond=(b2_auc >= 0.80) if b2_auc is not None else None,
            fail_cond=(b2_auc < 0.72) if b2_auc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Belief Heads",
            "b3_hlgauss_ev",
            b3_ev,
            ">= 0.15",
            pass_cond=(b3_ev >= 0.15) if b3_ev is not None else None,
            fail_cond=(b3_ev <= 0.0) if b3_ev is not None else None,
        )
    )

    vloss = _as_float(gval(lv, "val_value_loss"))
    brier = _as_float(gval(lv, "val_brier"))
    p_mean = gval(lv, "val_p_mean")
    p_ok: bool | None = None
    p_fail: bool | None = None
    if isinstance(p_mean, list) and len(p_mean) == 4:
        pf = [float(x) for x in p_mean]
        p_ok = all(0.22 <= x <= 0.28 for x in pf)
        p_fail = any(x < 0.21 or x > 0.29 for x in pf)
    checks.append(
        _chk(
            "Critic",
            "val_value_loss",
            vloss,
            "<= 1.22 (fail > 1.30)",
            pass_cond=(vloss <= 1.22) if vloss is not None else None,
            fail_cond=(vloss > 1.30) if vloss is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic",
            "val_p_mean",
            p_mean,
            "each in [0.22, 0.28] (fail outside [0.21, 0.29])",
            pass_cond=p_ok,
            fail_cond=p_fail,
        )
    )
    checks.append(
        _chk(
            "Critic",
            "val_brier",
            brier,
            "<= 0.64",
            pass_cond=(brier <= 0.64) if brier is not None else None,
            fail_cond=(brier > 0.68) if brier is not None else None,
        )
    )

    ep0 = _as_float(gval(lv, "ep0_pre_opt_kl", "ep0_init_kl"))
    checks.append(
        _chk(
            "Exactness",
            "ep0_init_kl",
            ep0,
            "< 1e-6 (fail >= 1e-5)",
            pass_cond=(ep0 < 1e-6) if ep0 is not None else None,
            fail_cond=(ep0 >= 1e-5) if ep0 is not None else None,
            spec=".2e",
        )
    )

    return _make_gate_result("A", checks)


def evaluate_gate_b(
    val_json: str | Path | dict[str, Any] | None,
    gauntlet_json: str | Path | dict[str, Any] | None,
    legacy_json: str | Path | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Gate B: Stage 1 -> Stage 2 Handoff Gate (extract_Wave2D.md §3.2)."""
    v = _load_json_or_last_jsonl(val_json) or {}
    g = _load_json_or_last_jsonl(gauntlet_json) or {}
    leg = _load_json_or_last_jsonl(legacy_json) or {}
    checks: list[dict[str, Any]] = []

    vce = _as_float(gval(v, "val_ce"))
    top1 = _as_float(gval(v, "val_top1"))
    dtop1 = _as_float(gval(v, "val_discard_top1"))
    checks.append(
        _chk(
            "Holdout Policy",
            "val_ce",
            vce,
            "<= 0.465 (fail > 0.490)",
            pass_cond=(vce <= 0.465) if vce is not None else None,
            fail_cond=(vce > 0.490) if vce is not None else None,
        )
    )
    checks.append(
        _chk(
            "Holdout Policy",
            "val_top1",
            top1,
            ">= 0.830 (fail < 0.815)",
            pass_cond=(top1 >= 0.830) if top1 is not None else None,
            fail_cond=(top1 < 0.815) if top1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Holdout Policy",
            "val_discard_top1",
            dtop1,
            ">= 0.785",
            pass_cond=(dtop1 >= 0.785) if dtop1 is not None else None,
            fail_cond=(dtop1 < 0.765) if dtop1 is not None else None,
        )
    )

    cf1 = _as_float(gval(v, "val_call_f1"))
    rf1 = _as_float(gval(v, "val_riichi_f1"))
    rprec = _as_float(gval(v, "val_riichi_prec"))
    rrec = _as_float(gval(v, "val_riichi_rec"))
    checks.append(
        _chk(
            "Tactical F1",
            "val_call_f1",
            cf1,
            ">= 0.74 (fail < 0.70)",
            pass_cond=(cf1 >= 0.74) if cf1 is not None else None,
            fail_cond=(cf1 < 0.70) if cf1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_f1",
            rf1,
            ">= 0.88 (fail < 0.84)",
            pass_cond=(rf1 >= 0.88) if rf1 is not None else None,
            fail_cond=(rf1 < 0.84) if rf1 is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_prec",
            rprec,
            ">= 0.86",
            pass_cond=(rprec >= 0.86) if rprec is not None else None,
            fail_cond=(rprec < 0.82) if rprec is not None else None,
        )
    )
    checks.append(
        _chk(
            "Tactical F1",
            "val_riichi_rec",
            rrec,
            ">= 0.86",
            pass_cond=(rrec >= 0.86) if rrec is not None else None,
            fail_cond=(rrec < 0.82) if rrec is not None else None,
        )
    )

    soup_dce = _as_float(gval(v, "soup_delta_val_ce"))
    if soup_dce is not None:
        checks.append(
            _chk(
                "SWA Soup",
                "soup_delta_val_ce",
                soup_dce,
                "<= -0.002",
                pass_cond=(soup_dce <= -0.002),
                fail_cond=(soup_dce > 0.0),
            )
        )
    soup_dpt = _as_float(gval(v, "soup_delta_pt_10d", "soup_delta_pt10d"))
    if soup_dpt is not None:
        checks.append(
            _chk(
                "SWA Soup",
                "soup_delta_pt10d",
                soup_dpt,
                ">= +1.5",
                pass_cond=(soup_dpt >= 1.5),
                fail_cond=(soup_dpt < 0.0),
                spec="+.2f",
            )
        )

    vloss = _as_float(gval(v, "val_value_loss"))
    brier = _as_float(gval(v, "val_brier"))
    p_mean = gval(v, "val_p_mean")
    p_ok = (
        all(0.235 <= float(x) <= 0.265 for x in p_mean)
        if (isinstance(p_mean, list) and len(p_mean) == 4)
        else None
    )
    p_fail = (
        any(float(x) < 0.23 or float(x) > 0.27 for x in p_mean)
        if (isinstance(p_mean, list) and len(p_mean) == 4)
        else None
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "val_value_loss",
            vloss,
            "<= 1.09 (fail > 1.13)",
            pass_cond=(vloss <= 1.09) if vloss is not None else None,
            fail_cond=(vloss > 1.13) if vloss is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "val_brier",
            brier,
            "<= 0.59",
            pass_cond=(brier <= 0.59) if brier is not None else None,
            fail_cond=(brier > 0.62) if brier is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "val_p_mean",
            p_mean,
            "each in [0.235, 0.265] (fail outside [0.23, 0.27])",
            pass_cond=p_ok,
            fail_cond=p_fail,
        )
    )
    b2_auc = _as_float(gval(v, "b2_tenpai_auroc", "val_b2_tenpai_auroc"))
    b3_ev = _as_float(gval(v, "b3_hlgauss_ev", "val_b3_hlgauss_ev"))
    checks.append(
        _chk(
            "Critic & Belief",
            "b2_tenpai_auroc",
            b2_auc,
            ">= 0.86",
            pass_cond=(b2_auc >= 0.86) if b2_auc is not None else None,
            fail_cond=(b2_auc < 0.80) if b2_auc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Critic & Belief",
            "b3_hlgauss_ev",
            b3_ev,
            ">= 0.25",
            pass_cond=(b3_ev >= 0.25) if b3_ev is not None else None,
            fail_cond=(b3_ev < 0.15) if b3_ev is not None else None,
        )
    )

    oc = _as_float(gval(v, "val_overconf"))
    lstd = _as_float(gval(v, "val_logit_std"))
    g1m = _extract_g1_metrics(v)
    checks.append(
        _chk(
            "Calibration & G1",
            "abs(val_overconf)",
            abs(oc) if oc is not None else None,
            "<= 0.020 (fail > 0.04)",
            pass_cond=(abs(oc) <= 0.020) if oc is not None else None,
            fail_cond=(abs(oc) > 0.04) if oc is not None else None,
        )
    )
    checks.append(
        _chk(
            "Calibration & G1",
            "val_logit_std",
            lstd,
            "[2.2, 4.0]",
            pass_cond=(2.2 <= lstd <= 4.0) if lstd is not None else None,
            fail_cond=(lstd > 4.6 or lstd < 1.5) if lstd is not None else None,
            spec=".3f",
        )
    )
    checks.append(
        _chk(
            "Calibration & G1",
            "g1_dead_heads",
            g1m["dead_heads"],
            "== 0",
            pass_cond=(g1m["dead_heads"] == 0) if g1m["dead_heads"] is not None else None,
            fail_cond=(g1m["dead_heads"] > 0) if g1m["dead_heads"] is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "Calibration & G1",
            "g1_min_head_std",
            g1m["min_head_std"],
            ">= 0.03",
            pass_cond=(g1m["min_head_std"] >= 0.03) if g1m["min_head_std"] is not None else None,
            fail_cond=(g1m["min_head_std"] < 0.01) if g1m["min_head_std"] is not None else None,
        )
    )

    # Gauntlet metrics (Mortal v4 + Gate-0 symmetry + protocol integrity)
    dstar = _as_float(gval(g, "stable_rank_phoenix", "d_star_phoenix", "d_star"))
    leg_dstar = _as_float(gval(leg, "stable_rank_phoenix", "d_star_phoenix", "d_star"))
    target_dstar = ">= 6.80" + (f" and > legacy ({leg_dstar:.3f})" if leg_dstar is not None else "")
    dstar_pass = (
        (dstar >= 6.80 and (leg_dstar is None or dstar > leg_dstar)) if dstar is not None else None
    )
    dstar_fail = (
        (dstar < 6.80 or (leg_dstar is not None and dstar <= leg_dstar))
        if dstar is not None
        else None
    )
    checks.append(
        _chk(
            "Mortal-v4 Gauntlet",
            "d_star_phoenix",
            dstar,
            target_dstar,
            pass_cond=dstar_pass,
            fail_cond=dstar_fail,
            spec=".4f",
        )
    )

    cons_err = _as_int(gval(g, "score_conservation_errors"))
    illegal_err = _as_int(gval(g, "illegal_reaction_count", "invalid_action_errors"))
    checks.append(
        _chk(
            "Mortal-v4 Gauntlet",
            "score_conservation_errors",
            cons_err,
            "== 0",
            pass_cond=(cons_err == 0) if cons_err is not None else None,
            fail_cond=(cons_err > 0) if cons_err is not None else None,
            spec=".0f",
        )
    )
    checks.append(
        _chk(
            "Mortal-v4 Gauntlet",
            "illegal_reaction_count",
            illegal_err,
            "== 0",
            pass_cond=(illegal_err == 0) if illegal_err is not None else None,
            fail_cond=(illegal_err > 0) if illegal_err is not None else None,
            spec=".0f",
        )
    )

    sym_d = _as_float(gval(g, "symmetry_d_star"))
    if sym_d is not None:
        checks.append(
            _chk(
                "Gate-0 Symmetry",
                "symmetry_d_star",
                sym_d,
                "== 7.0000 +/- 0.0000",
                pass_cond=(abs(sym_d - 7.0) <= 1e-6),
                fail_cond=(abs(sym_d - 7.0) > 1e-6),
                spec=".4f",
            )
        )

    return _make_gate_result("B", checks)
