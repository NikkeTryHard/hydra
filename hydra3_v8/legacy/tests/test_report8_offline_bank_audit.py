"""Fast pure-CPU tests for Report #8 decision gates and offline bank margin-geography CLI."""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import hydra3_v8.legacy.run_report8_offline_bank_audit as r8a  # noqa: E402
from hydra3_v8.legacy.run_report8_offline_bank_audit import (  # noqa: E402
    PRECISION_WARNING_CODE,
    Z90_ONE_SIDED,
    analyze_operational_margin_geography,
    classify_gordan_floor_ratio,
    evaluate_live_s7_gate,
    evaluate_order4_gate,
    evaluate_order5_gate,
    format_margin_geography_markdown,
    main,
)

_S7_DIR = _REPO_ROOT / "v8/evals/s7_g5120"
_DIAG_JSON = _S7_DIR / "s7_diagnose_gap.json"
_EP_JSON = _S7_DIR / "s7_compare_bernoulli_ep_g5120.json"


def test_pure_numpy_zero_jax_import_and_exact_z90() -> None:
    assert "jax" not in vars(r8a)
    assert not any(
        getattr(v, "__name__", "").startswith(("jax", "scipy", "torch", "libtpu"))
        for v in vars(r8a).values()
    )
    assert Z90_ONE_SIDED == NormalDist().inv_cdf(0.90)
    # Exact boundary between truncated 1.28155 and exact inv_cdf(0.90) ~ 1.2815515655.
    v_exact = evaluate_order4_gate(1.281551, 1.0, 0.5, 0.1)
    assert v_exact.lcb90 is not None and v_exact.lcb90 < 0.0
    assert v_exact.action == "RUN_CORR_VS_INDEP_AB"


def test_evaluate_order4_gate_all_branches_and_bounds() -> None:
    v_prom = evaluate_order4_gate(1.25, 0.50, 0.40, 0.30, solo_active_exposure=0.22)
    assert v_prom.action == "PROMOTE_LEAGUE"
    assert v_prom.lcb90 == pytest.approx(1.25 - Z90_ONE_SIDED * 0.50)
    assert v_prom.ucb90 == pytest.approx(1.25 + Z90_ONE_SIDED * 0.50)
    assert evaluate_order4_gate(1.0, 0.0, 0.01, 0.0).action == "PROMOTE_LEAGUE"

    # Low solo exposure with flat result (both signs) -> FIX_EXPOSURE_FIRST.
    assert evaluate_order4_gate(0.15, 0.60, 0.05, 0.40, 0.086).action == "FIX_EXPOSURE_FIRST"
    assert evaluate_order4_gate(-0.20, 0.60, -0.05, 0.40, 0.132).action == "FIX_EXPOSURE_FIRST"

    # Solo gain (>=0.5 OR statistically positive lcb90 > 0) with pooled < -0.5 -> REDUCE_POP_WEIGHT.
    assert evaluate_order4_gate(0.80, 0.50, -0.60, 0.40).action == "REDUCE_POP_WEIGHT"
    assert evaluate_order4_gate(1.50, 0.40, -0.55, 0.40).action == "REDUCE_POP_WEIGHT"
    assert evaluate_order4_gate(0.45, 0.10, -2.00, 0.20).action == "REDUCE_POP_WEIGHT"

    # Statistically negative Strong-2 1v3 (ucb90 < 0) -> REJECT_MIXTURE even at low exposure.
    assert evaluate_order4_gate(-0.90, 0.50, -0.40, 0.30).action == "REJECT_MIXTURE"
    assert evaluate_order4_gate(-0.30, 0.10, -0.10, 0.10, 0.08).action == "REJECT_MIXTURE"

    # Otherwise -> RUN_CORR_VS_INDEP_AB.
    for args in (
        (1.10, 1.00, 0.50, 0.50, None),
        (0.75, 0.25, 0.30, 0.20, None),
        (0.10, 0.50, 0.05, 0.30, 0.20),
        (0.10, 0.50, 0.05, 0.30, None),
        (1.20, 0.30, -0.20, 0.20, None),
    ):
        assert evaluate_order4_gate(*args).action == "RUN_CORR_VS_INDEP_AB"


def test_evaluate_order5_gate_all_branches_regressions_and_floor() -> None:
    v_ro = evaluate_order5_gate(
        0.06, 0.01, 0.06, 0.01, 0.06, 0.01, readout_oos_gain=0.04, readout_oos_se=0.01
    )
    assert v_ro.action == "TRY_256D_READOUT"
    assert v_ro.lcb90 == pytest.approx(0.04 - Z90_ONE_SIDED * 0.01)

    v_nl = evaluate_order5_gate(0.05, 0.01, 0.01, 0.01, 0.01, 0.01, floor_ratio=0.15)
    assert v_nl.action == "COMPACT_SCORER"
    assert v_nl.metrics["floor_band"] == "NO_STRONG_READOUT_BARRIER"

    v_tr = evaluate_order5_gate(0.035, 0.005, 0.070, 0.010, 0.0, 0.005, floor_ratio=0.62)
    assert v_tr.action == "COMPACT_BACKBONE"
    assert v_tr.metrics["floor_band"] == "MATERIAL_READOUT_RESTRICTION"

    # Equal qualifying nonlinear and trunk prefers cheaper COMPACT_SCORER.
    assert evaluate_order5_gate(0.05, 0.01, 0.05, 0.01, 0.0, 0.01).action == "COMPACT_SCORER"

    # Fresh Wire-8 works in the 20%-30% share band when >= 0.03 and LCB90 > 0.
    v_wi = evaluate_order5_gate(0.05, 0.06, 0.05, 0.06, 0.035, 0.01, floor_ratio=0.35)
    assert v_wi.action == "FRESH_WIRE8"
    assert 0.20 <= float(v_wi.metrics["share_wire"] or 0.0) < 0.30
    assert v_wi.metrics["floor_band"] == "AMBIGUOUS_PRIORITIZE_OOS"

    # P1-1 regressions: rebounds from overfit intermediate probes MUST NOT trigger false upgrades.
    v_neg = evaluate_order5_gate(-0.10, 0.01, -0.05, 0.01, 0.05, 0.01)
    assert v_neg.action == "KEEP_ARCH_IMPROVE_LEAGUE" and v_neg.metrics["net_probe_gain"] == 0.0
    v_reb = evaluate_order5_gate(0.04, 0.01, -0.08, 0.01, 0.05, 0.01)
    assert v_reb.action == "COMPACT_SCORER" and v_reb.metrics["net_wire"] == 0.0
    # Genuine new peak >= +0.03 above prior rungs DOES qualify.
    v_peak = evaluate_order5_gate(0.04, 0.01, -0.08, 0.01, 0.14, 0.01)
    assert v_peak.action == "FRESH_WIRE8" and v_peak.metrics["net_wire"] == pytest.approx(0.06)

    # P2-4 IEEE-754 share boundary: 0.09 / (0.09 + 0.21) == 0.29999999999999993 must clear 0.30.
    v_ieee = evaluate_order5_gate(0.09, 0.01, 0.21, 0.30, 0.0, 0.01)
    assert v_ieee.action == "COMPACT_SCORER"

    # Below 0.03, noisy LCB <= 0, or high floor without OOS gain -> KEEP_ARCH_IMPROVE_LEAGUE.
    assert evaluate_order5_gate(0.02, 0.001, 0.0, 0.001, 0.0, 0.001).action == (
        "KEEP_ARCH_IMPROVE_LEAGUE"
    )
    v_keep = evaluate_order5_gate(0.05, 0.05, 0.05, 0.05, 0.05, 0.05, floor_ratio=0.80)
    assert v_keep.action == "KEEP_ARCH_IMPROVE_LEAGUE" and v_keep.lcb90 is None
    assert v_keep.metrics["floor_band"] == "MOVE_BEYOND_READOUT_IF_REPLICATED"

    for r, expected in (
        (0.0, "NO_STRONG_READOUT_BARRIER"),
        (0.199, "NO_STRONG_READOUT_BARRIER"),
        (0.20, "AMBIGUOUS_PRIORITIZE_OOS"),
        (0.50, "AMBIGUOUS_PRIORITIZE_OOS"),
        (0.501, "MATERIAL_READOUT_RESTRICTION"),
        (0.70, "MATERIAL_READOUT_RESTRICTION"),
        (0.701, "MOVE_BEYOND_READOUT_IF_REPLICATED"),
        (1.0, "MOVE_BEYOND_READOUT_IF_REPLICATED"),
    ):
        assert classify_gordan_floor_ratio(r)[0] == expected


def test_evaluate_live_s7_gate_all_branches_and_p1_2_guards() -> None:
    v_fly = evaluate_live_s7_gate(2.4, 0.8, 1.8, 0.6, 0.6, 0.9)
    assert v_fly.action == "LAUNCH_FLYWHEEL_CYCLE"
    assert v_fly.lcb90 == pytest.approx(2.4 - Z90_ONE_SIDED * 0.8)

    for args in (
        (2.4, 2.0, 1.8, 1.0, 0.6, 1.0),
        (2.2, 0.5, 1.2, 0.4, -0.8, 0.8),
        (1.1, 0.9, 0.9, 0.7, 0.5, 0.9),
    ):
        assert evaluate_live_s7_gate(*args).action == "TARGET_DISAGREEMENT_AUDITS"

    # P1-2(a): strong Mortal (+3.5) with flat S2 (+0.05) -> MORTAL_ONLY_MISMATCH, not audits.
    assert evaluate_live_s7_gate(0.05, 0.5, 1.20, 0.4, 3.5, 0.5).action == "MORTAL_ONLY_MISMATCH"
    assert evaluate_live_s7_gate(-0.8, 0.7, 0.2, 0.6, 2.2, 0.8).action == "MORTAL_ONLY_MISMATCH"
    assert evaluate_live_s7_gate(-0.2, 0.5, 0.4, 0.4, 1.6, 0.6).action == "MORTAL_ONLY_MISMATCH"

    # P1-2(b): noisy Mortal (+1.1 +/- 5.0) must NOT suppress FIX_DECISION_RULE on S2 collapse.
    assert evaluate_live_s7_gate(-5.0, 0.5, -3.0, 1.7, 1.1, 5.0).action == "FIX_DECISION_RULE"
    assert evaluate_live_s7_gate(-1.2, 0.8, -0.9, 0.6, -0.3, 0.8).action == "FIX_DECISION_RULE"
    assert evaluate_live_s7_gate(-0.3, 0.1, -0.2, 0.1, 0.0, 0.2).action == "FIX_DECISION_RULE"

    # P1-2(c): delta_epsilon & delta_h711 recorded in metrics and validated against delta_strong2.
    v_ep = evaluate_live_s7_gate(
        -0.2, 0.8, -0.1, 0.6, 0.1, 0.8, delta_epsilon=-0.25, delta_h711=-0.15
    )
    assert v_ep.action == "FIX_DECISION_RULE"
    assert v_ep.metrics["delta_epsilon"] == -0.25 and v_ep.metrics["delta_h711"] == -0.15
    with pytest.raises(ValueError, match="inconsistent"):
        evaluate_live_s7_gate(1.0, 0.5, 0.5, 0.4, 0.0, 0.5, delta_epsilon=-0.2, delta_h711=-0.3)

    # Pooled >= 0.5 driven by Mortal when S2 < 0.5 must NOT trigger TARGET_DISAGREEMENT_AUDITS.
    assert (
        evaluate_live_s7_gate(0.3, 0.5, 0.6, 0.5, 1.2, 1.5).action
        == "INVESTIGATE_SHORTLIST_AND_ROLLOUT"
    )
    for args in ((0.15, 0.8, 0.10, 0.6, 0.0, 0.8), (-0.15, 0.8, -0.05, 0.6, 0.15, 0.8)):
        assert evaluate_live_s7_gate(*args).action == "INVESTIGATE_SHORTLIST_AND_ROLLOUT"


def _synth_compare_from_roots(
    deltas_120: np.ndarray,
    disagree: np.ndarray,
    inside: np.ndarray,
    threat: np.ndarray,
    weights_3: tuple[float, float, float],
) -> dict[str, Any]:
    w0, w1, w2 = weights_3
    w_root = np.where(inside, w0, np.where(threat, w1, w2))
    masks = {
        "all": np.ones_like(inside, dtype=bool),
        "inside_gate": inside,
        "outside_gate": ~inside,
        "threat": threat,
    }
    bm: dict[str, dict[str, float]] = {}
    ht: dict[str, dict[str, float]] = {}
    for k, m in masks.items():
        n, d_cnt, w_m = int(np.sum(m)), int(np.sum(disagree[m])), w_root[m]
        bm[k] = {
            "paired_decision_utility_delta": float(np.mean(deltas_120[m])),
            "n_total": float(n),
            "n_disagree": float(d_cnt),
            "disagree_rate": float(d_cnt / n),
        }
        ht[k] = {
            "paired_decision_utility_delta": float(np.sum(w_m * deltas_120[m]) / np.sum(w_m)),
            "n_total": float(n),
            "n_disagree": float(d_cnt),
            "disagree_rate": float(np.sum(w_m * disagree[m]) / np.sum(w_m)),
        }
    return {"ht_stratum_weights": list(weights_3), "bank_mixture": bm, "ht_deployment": ht}


def test_margin_geography_synthetic_sign_cancellation_and_p1_4_guards(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    n_it, n_ic, n_ot, n_oc = 40, 60, 30, 20
    n_tot, out_start = n_it + n_ic + n_ot + n_oc, n_it + n_ic
    inside = np.array([True] * out_start + [False] * (n_ot + n_oc))
    threat = np.array([True] * n_it + [False] * n_ic + [True] * n_ot + [False] * n_oc)
    weights = (10.0, 50.0, 120.0)

    # Oracle: 6 outside disagreements (> 5 -> no warning).
    d_ora, dis_ora = np.zeros(n_tot), np.zeros(n_tot, dtype=bool)
    d_ora[:10], dis_ora[:10] = 2.0, True
    d_ora[n_it : n_it + 5], dis_ora[n_it : n_it + 5] = -0.6, True
    d_ora[out_start : out_start + 6], dis_ora[out_start : out_start + 6] = 1.5, True
    ora_doc = _synth_compare_from_roots(d_ora, dis_ora, inside, threat, weights)
    diag_doc = {
        "stage1_telescopic": {
            "ht_stratum_weights": list(weights),
            "rungs": {"M0_base": {"n_hard": out_start + 12}},
            "ladder": {"Delta_total_base_to_oracle": ora_doc},
        }
    }

    # Exact HT cancellation (ht_all == 0.0) from 2 outside actions: must warn AND emit valid JSON.
    # w_in = 1000, w1 = 50 -> 10 * (+10) inside + 50 * (-2) outside = 0.0!
    d_zero, dis_zero = np.zeros(n_tot), np.zeros(n_tot, dtype=bool)
    d_zero[:2], dis_zero[:2] = 5.0, True
    d_zero[out_start : out_start + 2], dis_zero[out_start : out_start + 2] = -1.0, True
    ep_zero = _synth_compare_from_roots(d_zero, dis_zero, inside, threat, weights)

    rep = analyze_operational_margin_geography(diag_doc, ep_zero)
    assert rep.oracle.label == "Base -> oracle" and rep.n_extended_threat_gate == 12
    assert rep.ep_compare is not None
    assert rep.ep_compare.ht_all_gain == 0.0
    assert rep.ep_compare.outside_share_of_ht_gain is None
    assert rep.ep_compare.precision_warning and "near-zero" in (rep.ep_compare.warning_reason or "")

    # CLI --json on ht_all == 0.0 must produce strict RFC-8259 JSON (null, never NaN).
    p_diag, p_ep = tmp_path / "diag.json", tmp_path / "ep.json"
    p_diag.write_text(json.dumps(diag_doc), encoding="utf-8")
    p_ep.write_text(json.dumps(ep_zero), encoding="utf-8")
    assert main(["--diagnose-gap", str(p_diag), "--ep-compare", str(p_ep), "--json"]) == 0
    raw_json = capsys.readouterr().out
    assert "NaN" not in raw_json
    parsed = json.loads(raw_json)
    assert parsed["ep_compare"]["outside_share_of_ht_gain"] is None

    # Flat compare JSON gets dynamic "Primary comparison" label, not hardcoded "Base -> oracle".
    rep_flat = analyze_operational_margin_geography(ora_doc)
    assert rep_flat.oracle.label == "Primary comparison"

    # P1-3 opposite-sign outside swing dominating positive HT delta must warn.
    d_opp, dis_opp = np.zeros(n_tot), np.zeros(n_tot, dtype=bool)
    d_opp[:4], dis_opp[:4] = 4.0, True  # w0*16 = +160
    d_opp[out_start : out_start + 2], dis_opp[out_start : out_start + 2] = (
        -1.0,
        True,
    )  # w1*(-2)=-100
    ep_opp = _synth_compare_from_roots(d_opp, dis_opp, inside, threat, weights)
    rep_opp = analyze_operational_margin_geography(diag_doc, ep_opp)
    assert rep_opp.ep_compare is not None and rep_opp.ep_compare.precision_warning
    assert rep_opp.ep_compare.outside_share_of_ht_gain is not None
    assert rep_opp.ep_compare.outside_share_of_ht_gain < -1.0

    # P1-4(c)(i): w0 == w1 bypass closed — tampering outside-calm MUST fail closed!
    w_eq = (10.0, 10.0, 80.0)
    ora_eq = _synth_compare_from_roots(d_ora, dis_ora, inside, threat, w_eq)
    d_tamper = d_zero.copy()
    d_tamper[-1] = 5.0
    ep_tamper = _synth_compare_from_roots(d_tamper, dis_zero, inside, threat, w_eq)
    with pytest.raises(ValueError, match="outside-gate calm zero-change"):
        analyze_operational_margin_geography(ora_eq, ep_tamper)

    # P1-4(c)(iv)-(v) & (a): cross-view corruption, n_hard > n_in + n_ot, and 4-element weights.
    bad_hard = copy.deepcopy(diag_doc)
    bad_hard["stage1_telescopic"]["rungs"]["M0_base"]["n_hard"] = out_start + n_ot + 1
    with pytest.raises(ValueError, match="n_hard"):
        analyze_operational_margin_geography(bad_hard)

    bad_w4 = copy.deepcopy(ora_doc)
    bad_w4["ht_stratum_weights"] = [10.0, 50.0, 120.0, 999.0]
    with pytest.raises(ValueError, match="exactly 3"):
        analyze_operational_margin_geography(bad_w4)

    bad_dis = copy.deepcopy(ep_zero)
    bad_dis["ht_deployment"]["inside_gate"]["n_disagree"] = 99.0
    with pytest.raises(ValueError, match="disagreement counts"):
        analyze_operational_margin_geography(diag_doc, bad_dis)

    bad_in = copy.deepcopy(ep_zero)
    bad_in["ht_deployment"]["inside_gate"]["paired_decision_utility_delta"] += 0.5
    with pytest.raises(ValueError, match="inside_gate bm vs ht"):
        analyze_operational_margin_geography(diag_doc, bad_in)

    # P1-4(b): near-equal inside & outside HT utility means must not falsely crash recovery.
    d_ne, dis_ne = np.zeros(n_tot), np.zeros(n_tot, dtype=bool)
    d_ne[:20], dis_ne[:20] = 1.0, True  # ht_in = 0.20
    # Need ht_out = (50 * s_ot) / (30*50 + 20*120) = 50 * s_ot / 3900 = 0.20 + 1e-11 -> s_ot = 15.6 + 7.8e-10
    d_ne[out_start : out_start + 10], dis_ne[out_start : out_start + 10] = 1.56 + 7.8e-11, True
    ne_doc = _synth_compare_from_roots(d_ne, dis_ne, inside, threat, weights)
    rep_ne = analyze_operational_margin_geography(ne_doc)
    assert (rep_ne.n_threat_inside, rep_ne.n_calm_inside, rep_ne.n_threat_outside) == (40, 60, 30)


def test_fail_closed_validation_and_p2_2_type_hardening(tmp_path: Path) -> None:
    bad_str: Any = "1.5"
    bad_cplx: Any = 1 + 2j
    bad_float_int: Any = 5.0
    assert math.copysign(1.0, r8a._num("neg_zero", -0.0)) == 1.0
    with pytest.raises(ValueError, match="<= 1"):
        r8a._num("hi_only", 2.0, hi=1.0)
    bad_calls = (
        (ValueError, "finite", lambda: evaluate_order4_gate(math.nan, 0.5, 0.1, 0.2)),
        (ValueError, ">= 0", lambda: evaluate_order4_gate(1.0, -0.1, 0.5, 0.2)),
        (ValueError, r"\[0, 1\]", lambda: evaluate_order4_gate(0.1, 0.5, 0.1, 0.2, 1.5)),
        (TypeError, "real number", lambda: evaluate_order4_gate(True, 0.5, 0.1, 0.2)),
        (TypeError, "real number", lambda: evaluate_order4_gate(np.bool_(True), 0.5, 0.1, 0.2)),
        (TypeError, "real number", lambda: evaluate_order4_gate(bad_str, 0.5, 0.1, 0.2)),
        (TypeError, "real number", lambda: evaluate_order4_gate(bad_cplx, 0.5, 0.1, 0.2)),
        (ValueError, "finite", lambda: evaluate_order5_gate(math.inf, 0.01, 0.0, 0.01, 0.0, 0.01)),
        (ValueError, ">= 0", lambda: evaluate_order5_gate(0.05, -0.01, 0.0, 0.01, 0.0, 0.01)),
        (
            ValueError,
            r"\[0, 1\]",
            lambda: evaluate_order5_gate(0.0, 0.01, 0.0, 0.01, 0.0, 0.01, floor_ratio=-0.05),
        ),
        (ValueError, "finite", lambda: evaluate_live_s7_gate(2.0, math.nan, 1.5, 0.5, 0.5, 0.5)),
        (ValueError, ">= 0", lambda: evaluate_live_s7_gate(2.0, 0.5, 1.5, 0.5, 0.5, -0.01)),
        (ValueError, "ht_stratum_weights", lambda: analyze_operational_margin_geography({})),
        (
            TypeError,
            "integer",
            lambda: analyze_operational_margin_geography(
                {}, precision_warn_max_disagree=bad_float_int
            ),
        ),
        (
            TypeError,
            "integer",
            lambda: analyze_operational_margin_geography({}, precision_warn_max_disagree=True),
        ),
        (
            ValueError,
            "missing required key",
            lambda: analyze_operational_margin_geography(
                {
                    "ht_stratum_weights": [10.0, 50.0, 120.0],
                    "bank_mixture": {
                        k: {} for k in ("all", "inside_gate", "outside_gate", "threat")
                    },
                    "ht_deployment": {
                        k: {} for k in ("all", "inside_gate", "outside_gate", "threat")
                    },
                }
            ),
        ),
    )
    for exc_t, pat, fn in bad_calls:
        with pytest.raises(exc_t, match=pat):
            fn()
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(TypeError, match="JSON object"):
        main(["--diagnose-gap", str(bad_json)])


def test_real_s7_g5120_report8_s31_reproduction_and_ladder_key(
    capsys: pytest.CaptureFixture[str],
) -> None:
    if not (_DIAG_JSON.is_file() and _EP_JSON.is_file()):
        pytest.skip("Saved s7_g5120 JSON artifacts not present on disk")
    diag = json.loads(_DIAG_JSON.read_text(encoding="utf-8"))
    ep = json.loads(_EP_JSON.read_text(encoding="utf-8"))
    rep = analyze_operational_margin_geography(diag, ep)

    assert (rep.n_total, rep.n_inside_gate, rep.n_outside_gate) == (2048, 1280, 768)
    assert (rep.n_threat_inside, rep.n_calm_inside, rep.n_threat_outside, rep.n_calm_outside) == (
        472,
        808,
        576,
        192,
    )
    assert rep.n_extended_threat_gate == 102
    assert (
        round(rep.oracle.threat_inside_mean, 4),
        round(rep.oracle.calm_inside_mean, 4),
        round(rep.oracle.threat_outside_mean, 4),
    ) == (0.5490, -0.0123, 0.0813)
    assert rep.oracle.outside_disagreements == 5 and not rep.oracle.precision_warning
    assert rep.oracle.outside_share_of_ht_gain is not None
    assert round(100.0 * rep.oracle.outside_share_of_ht_gain, 1) == 43.6
    assert rep.oracle.ht_conservation_err <= 1.0e-14

    assert rep.ep_compare is not None
    assert (
        round(rep.ep_compare.threat_inside_mean, 4),
        round(rep.ep_compare.calm_inside_mean, 4),
        round(rep.ep_compare.threat_outside_mean, 4),
    ) == (0.1002, -0.0435, 0.0471)
    assert (
        round(rep.ep_compare.ht_all_gain, 6),
        round(rep.ep_compare.ht_inside_contrib, 5),
        round(rep.ep_compare.ht_outside_contrib, 5),
    ) == (0.023115, 0.00226, 0.02085)
    assert (rep.ep_compare.inside_disagreements, rep.ep_compare.outside_disagreements) == (62, 3)
    assert rep.ep_compare.outside_share_of_ht_gain is not None
    assert round(100.0 * rep.ep_compare.outside_share_of_ht_gain, 1) == 90.2
    assert (
        rep.ep_compare.precision_warning and rep.ep_compare.warning_code == PRECISION_WARNING_CODE
    )

    assert main(["--diagnose-gap", str(_DIAG_JSON), "--ep-compare", str(_EP_JSON)]) == 0
    md = capsys.readouterr().out
    assert md.strip() == format_margin_geography_markdown(rep).strip()
    assert "+0.5490" in md and "+0.1002" in md and "90.2%" in md and PRECISION_WARNING_CODE in md

    assert main(["--diagnose-gap", str(_DIAG_JSON), "--ep-compare", str(_EP_JSON), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["n_threat_inside"] == 472
    assert parsed["ep_compare"]["warning_code"] == PRECISION_WARNING_CODE

    # Real non-default --ladder-key Delta_b_lr_shortlist_value: dynamic label + negative HT warning.
    assert (
        main(["--diagnose-gap", str(_DIAG_JSON), "--ladder-key", "Delta_b_lr_shortlist_value"]) == 0
    )
    md_b = capsys.readouterr().out
    assert "M2_lr_shortlist -> M3_lr_shortlist_value" in md_b
    assert "Base -> oracle" not in md_b and PRECISION_WARNING_CODE in md_b
