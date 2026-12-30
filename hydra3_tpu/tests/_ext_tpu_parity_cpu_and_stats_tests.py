from __future__ import annotations

try:
    from _ext_tpu_parity_common import (
        AIVAT_CHANNELS,
        EvalCombatCounts,
        ExtEvalConfig,
        _import_clearml_eval_log,
        _RecordingLogger,
        build_eval_json_summary,
        combine_bidirectional_quads_with_diag,
        math,
        np,
    )
    from _ext_tpu_parity_e2e_eval_and_invariants import _run_e2e_ext_eval_all_opponents_cpu
    from _ext_tpu_parity_net_cpu_runners import (
        _run_epsilon_net_cpu,
        _run_hydra711_net_cpu,
        _run_mortal_net_and_pallas_cpu,
    )
except ModuleNotFoundError:
    from tests._ext_tpu_parity_common import (
        AIVAT_CHANNELS,
        EvalCombatCounts,
        ExtEvalConfig,
        _import_clearml_eval_log,
        _RecordingLogger,
        build_eval_json_summary,
        combine_bidirectional_quads_with_diag,
        math,
        np,
    )
    from tests._ext_tpu_parity_e2e_eval_and_invariants import _run_e2e_ext_eval_all_opponents_cpu
    from tests._ext_tpu_parity_net_cpu_runners import (
        _run_epsilon_net_cpu,
        _run_hydra711_net_cpu,
        _run_mortal_net_and_pallas_cpu,
    )


def test_aivat_and_clearml_stats_unit() -> None:
    """Verify K=8 cross-fitted 20-ch AIVAT ridge path (N=128 quads/dir) & ClearML logging."""
    rng = np.random.default_rng(404)
    nq = 128

    def _synth_dir(bias_1st: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cv = rng.normal(0.0, 1.0, size=(nq, AIVAT_CHANNELS))
        # Strong zero-mean signal on channels 0..2 driving finish-rate variance.
        sig = 0.09 * cv[:, 0] - 0.06 * cv[:, 1] + 0.04 * cv[:, 2]
        p = np.full((nq, 4), 0.25, dtype=np.float64)
        p[:, 0] += bias_1st + sig + rng.normal(0.0, 0.05, size=nq)
        p[:, 3] -= bias_1st + sig + rng.normal(0.0, 0.05, size=nq)
        p = np.clip(p, 0.02, 0.90)
        p /= np.sum(p, axis=1, keepdims=True)
        scores = 25000.0 + 4000.0 * (p[:, 0] - p[:, 3])
        return p, scores, cv

    p1, s1, c1 = _synth_dir(0.04)
    p3, s3, c3 = _synth_dir(-0.04)
    net, _, _, _, _, diag, _, _ = combine_bidirectional_quads_with_diag(
        p1, s1, c1, p3, s3, c3, uma_lambda=8.5, use_aivat=True, indep_directions=True
    )
    assert net.aivat_applied and net.aivat_k_folds == 8
    assert net.aivat_vr_factor > 1.25, f"Expected AIVAT VR > 1.25, got {net.aivat_vr_factor}"
    assert 0.1 < diag.oof_r2 < 1.0, f"Unexpected AIVAT OOF R^2: {diag.oof_r2}"
    assert abs(sum(net.rank_rates) - 1.0) < 1.0e-12
    assert net.aivat_hotelling_p > 1.0e-4 and math.isfinite(net.aivat_hausman_z)

    cfg = ExtEvalConfig(
        cand_ckpt="__synthetic__",
        opp_type="mortal0308",
        opp_ckpt="__synthetic__",
        opp_prec="fp32",
        opp_fp32=True,
        games=nq * 8,
        cohort_batch=32,
        seed=91000,
    )
    c_1v3 = EvalCombatCounts(kyokus=1000, wins=220, tsumos=80, dealins=120, riichis=180, calls=310)
    c_3v1 = EvalCombatCounts(kyokus=1000, wins=210, tsumos=75, dealins=125, riichis=175, calls=300)
    rec = build_eval_json_summary(
        cfg,
        quads_1v3_p=p1,
        quads_1v3_score=s1,
        quads_1v3_cv=c1,
        quads_3v1_p=p3,
        quads_3v1_score=s3,
        quads_3v1_cv=c3,
        combat_1v3=c_1v3,
        combat_3v1=c_3v1,
        eval_wall_s=1.0,
    )
    clearml_mod = _import_clearml_eval_log()
    logger = _RecordingLogger()
    red_c, yel_c = clearml_mod.log_eval_record(logger, rec, "mortal0308", 0)
    assert red_c == 0 and yel_c == 0, f"ClearML alerts non-zero on clean AIVAT: r={red_c} y={yel_c}"
    assert len(logger.scalars) >= 40
    print(
        f"[PASS] AIVAT K=8 unit + ClearML schema "
        f"[VR={net.aivat_vr_factor:.2f}x, OOF_R2={diag.oof_r2:.3f}, "
        f"Hotelling_p={net.aivat_hotelling_p:.3f}, scalars={len(logger.scalars)}]"
    )


def test_mortal_net_and_pallas_cpu() -> None:
    _run_mortal_net_and_pallas_cpu()


def test_epsilon_net_cpu() -> None:
    _run_epsilon_net_cpu()


def test_hydra711_net_cpu() -> None:
    _run_hydra711_net_cpu()


def test_e2e_ext_eval_all_opponents_cpu() -> None:
    _run_e2e_ext_eval_all_opponents_cpu()
