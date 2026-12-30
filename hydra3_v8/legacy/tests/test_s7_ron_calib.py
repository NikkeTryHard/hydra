"""Unit tests for Stage 7 (S7) Ron recalibration, wire-v6 features, JSON runtime, and cluster CV."""

from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.legacy.s7_ron_calib import (  # noqa: E402
    RON_CALIB_FEATURE_NAMES,
    RON_CALIB_SCHEMA_VERSION,
    RON_CALIB_STRATUM_NAMES,
    extract_ron_calib_strata_and_features_np,
    fit_and_eval_ron_calibrator_cv,
    load_ron_calibrator_json_cached,
    make_disjoint_cluster_folds,
    predict_calibrated_ron_fast_np,
    save_ron_calibrator_json,
    serialize_ron_calibrator,
)
from hydra3_v8.rare_calib_rtpivot import StratumQlloMcgradCalibrator  # noqa: E402

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {"jax", "jaxlib", "torch", "flax", "optax", "equinox"}
)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )


def _assert_no_jax_torch_ast(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text("utf-8"), filename=str(py_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] in _FORBIDDEN_IMPORTS:
                    found.add(alias.name)
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module is not None
            and node.module.split(".", 1)[0] in _FORBIDDEN_IMPORTS
        ):
            found.add(node.module)
    assert not found, f"Forbidden JAX/Torch imports in {py_path.name}: {sorted(found)}"


def test_zero_jax_torch_imports_via_ast() -> None:
    """Both `s7_ron_calib.py` and its unit test file must have zero JAX/Torch imports."""
    _assert_no_jax_torch_ast(_REPO_ROOT / "hydra3_v8" / "legacy" / "s7_ron_calib.py")
    _assert_no_jax_torch_ast(Path(__file__).resolve())


def test_extract_wire_v6_strata_features_and_bf16_parity() -> None:
    """Verify exact 4-way strata, all 8 public features, BF16 parity, and non-mutation."""
    g_cnt = 7
    tok_f = np.zeros((g_cnt, 39, 128), dtype=np.float32)
    # Root 0: calm (rii=0, open=0), even in South-4+ (still calm stratum 0).
    tok_f[0, 38, 7] = 0.25
    tok_f[0, 38, 107] = 1.0
    tok_f[0, 4, 5] = 0.75
    # Root 1: open_no_riichi via col 93 (meld_count=1 -> 0.25 > 0.125).
    tok_f[1, 35, 93] = 0.25
    tok_f[1, 38, 7] = 0.50
    tok_f[1, 10, 5] = 0.50
    tok_f[1, 10, 28] = 1.0  # genbutsu opp 0 (v71 col 28)
    # Root 2: open_no_riichi via v71 cols 32 & 33 (2 open opps).
    tok_f[2, 36, 32] = 0.25
    tok_f[2, 37, 33] = 0.50
    tok_f[2, 38, 7] = 0.75
    tok_f[2, 12, 98] = 1.0  # passed-this-cycle opp 2 (v72 col 98)
    # Root 3: single_riichi via col 94 (~s4w).
    tok_f[3, 35, 94] = 1.0
    tok_f[3, 38, 7] = 0.375
    tok_f[3, 0, 5] = 1.0  # face 0 = 1m (orphan!)
    # Root 4: single_riichi + s4w (col 9 is_oorasu) -> stratum 3.
    tok_f[4, 36, 26] = 1.0  # v71 riichi col 26
    tok_f[4, 38, 9] = 1.0
    tok_f[4, 38, 7] = 1.0
    tok_f[4, 31, 5] = 0.25  # face 31 = Haku (orphan!)
    # Root 5: multi_riichi (2 opps) without s4w -> stratum 3.
    tok_f[5, 35, 94] = 1.0
    tok_f[5, 37, 26] = 1.0
    tok_f[5, 36, 93] = 0.50
    tok_f[5, 38, 7] = 0.625
    tok_f[5, 5, 5] = 0.50  # 6m simple, non-genbutsu
    # Root 6: single_riichi + overtime (col 10) -> stratum 3.
    tok_f[6, 37, 94] = 1.0
    tok_f[6, 38, 10] = 1.0
    tok_f[6, 38, 7] = 1.125
    tok_f[6, 20, 40] = 1.0  # genbutsu opp 2 (col 40)

    b2 = np.zeros((g_cnt, 3, 34), dtype=np.float64)
    b2[0, :, 4] = [0.01, 0.02, 0.03]
    b2[1, :, 10] = [0.10, 0.05, 0.00]
    b2[2, :, 12] = [0.20, 0.15, 0.10]
    b2[3, :, 0] = [-0.05, 1.20, 0.00]  # out-of-[0,1] clipped without mutating caller!
    b2[4, :, 31] = [0.04, 0.00, 0.00]
    b2[5, :, 5] = [0.08, 0.06, 0.02]
    b2[6, :, 20] = [0.00, 0.00, 0.05]
    b2_copy = b2.copy()

    rg = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int32)
    rf = np.array([4, 10, 12, 0, 31, 5, 20], dtype=np.int32)

    s_u16, x_u16 = extract_ron_calib_strata_and_features_np(_f32_to_bf16_u16(tok_f), b2, rg, rf)
    s_f32, x_f32 = extract_ron_calib_strata_and_features_np(tok_f, b2, rg, rf)

    assert np.array_equal(b2, b2_copy), "Caller b2_arr must never be mutated"
    assert s_u16.dtype == np.int32 and x_u16.dtype == np.float64
    assert s_u16.shape == (7,) and x_u16.shape == (7, len(RON_CALIB_FEATURE_NAMES))
    assert np.array_equal(s_u16, np.array([0, 1, 1, 2, 3, 3, 3], dtype=np.int32))
    assert np.array_equal(s_u16, s_f32)
    np.testing.assert_allclose(x_u16, x_f32, rtol=0.0, atol=1.0e-7)

    # Verify exact feature formulas row by row.
    b2_clip = np.clip(b2[rg, :, rf], 0.0, 1.0)
    b2_any = 1.0 - np.prod(1.0 - b2_clip, axis=1)
    np.testing.assert_allclose(x_u16[:, 0], np.max(b2_clip, axis=1), atol=1.0e-15)
    np.testing.assert_allclose(x_u16[:, 1], np.sum(b2_clip, axis=1), atol=1.0e-15)
    np.testing.assert_allclose(x_u16[:, 2], np.sum(b2_clip, axis=1) - b2_any, atol=1.0e-15)
    np.testing.assert_allclose(
        x_u16[:, 3], [0.25, 0.50, 0.75, 0.375, 1.0, 0.625, 1.125], atol=1.0e-6
    )
    np.testing.assert_allclose(
        x_u16[:, 4], [0.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0], atol=1.0e-15
    )
    np.testing.assert_allclose(
        x_u16[:, 5], [0.0, 1.0 / 3.0, 2.0 / 3.0, 0.0, 0.0, 1.0 / 3.0, 0.0], atol=1.0e-15
    )
    np.testing.assert_allclose(x_u16[:, 6], [0.75, 0.50, 0.0, 1.0, 0.25, 0.50, 0.0], atol=1.0e-6)
    # Row 0 (5m non-genb)=0, Row 1 (col28)=1, Row 2 (col98)=1, Row 3 (1m orphan)=1,
    # Row 4 (Haku orphan)=1, Row 5 (6m non-genb)=0, Row 6 (col40)=1.
    np.testing.assert_array_equal(x_u16[:, 7], [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])

    # 2D b2_arr fallback & narrower width (104 cols, without col 107) & non-contiguous tok_h.
    s_2d, x_2d = extract_ron_calib_strata_and_features_np(
        tok_f[:, :, :104].copy()[:, :, :], b2[:, 0, :], rg, rf
    )
    assert np.array_equal(s_2d, s_f32)
    np.testing.assert_array_equal(x_2d[:, 2], np.zeros(7))

    # Empty n_pairs == 0 cleanly returns empty typed arrays.
    s0, x0 = extract_ron_calib_strata_and_features_np(tok_f, b2, np.empty(0, np.int32), [])
    assert s0.shape == (0,) and s0.dtype == np.int32
    assert x0.shape == (0, 8) and x0.dtype == np.float64


def test_extract_fails_closed_on_shapes_bounds_and_nans() -> None:
    """Extraction must fail closed on NaN/Inf, shape mismatch, bad dtypes, and OOB indices."""
    tok_u16 = np.zeros((4, 39, 128), dtype=np.uint16)
    b2 = np.full((4, 3, 34), 0.01, dtype=np.float32)
    rg, rf = np.array([0, 1], dtype=np.int32), np.array([5, 12], dtype=np.int32)

    b2_nan = b2.copy()
    b2_nan[2, 1, 10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        extract_ron_calib_strata_and_features_np(tok_u16, b2_nan, rg, rf)

    tok_bf16_nan = tok_u16.copy()
    tok_bf16_nan[0, 38, 7] = np.uint16(0x7FC0)  # BF16 quiet NaN
    with pytest.raises(ValueError, match="non-finite"):
        extract_ron_calib_strata_and_features_np(tok_bf16_nan, b2, rg, rf)

    tok_bf16_inf = tok_u16.copy()
    tok_bf16_inf[1, 12, 28] = np.uint16(0x7F80)  # BF16 +Inf in genbutsu col
    with pytest.raises(ValueError, match="non-finite"):
        extract_ron_calib_strata_and_features_np(tok_bf16_inf, b2, rg, rf)

    with pytest.raises(ValueError):
        extract_ron_calib_strata_and_features_np(tok_u16[:, :38, :], b2, rg, rf)
    with pytest.raises(ValueError):
        extract_ron_calib_strata_and_features_np(tok_u16[:, :, :64], b2, rg, rf)
    with pytest.raises(ValueError):
        extract_ron_calib_strata_and_features_np(tok_u16, b2[:3], rg, rf)
    with pytest.raises(ValueError):
        extract_ron_calib_strata_and_features_np(tok_u16, b2, np.array([0, 4]), rf)
    with pytest.raises(ValueError):
        extract_ron_calib_strata_and_features_np(tok_u16, b2, rg, np.array([0, 34]))
    with pytest.raises(TypeError):
        extract_ron_calib_strata_and_features_np(tok_u16, b2, np.array([True, False]), rf)


def test_fast_scorer_parity_1e12_qllo_mcgrad_unseen_sparse_and_json_roundtrip(
    tmp_path: Path,
) -> None:
    """Fast NumPy scorer matches `StratumQlloMcgradCalibrator.predict_proba` to <= 1e-12."""
    rng = np.random.default_rng(20261227)
    n_tr = 24000
    # Fit only on strata {0, 2} so strata {1, 3, -1, 99} exercise unseen-stratum fallback!
    strata_tr = rng.choice([0, 2], size=n_tr, p=[0.6, 0.4]).astype(np.int64)
    x_tr = rng.normal(0.0, 1.0, size=(n_tr, 8))
    p_tr = rng.uniform(1.0e-4, 0.12, size=n_tr)
    z_raw = np.log(p_tr) - np.log1p(-p_tr)
    z_true = (
        1.10 * z_raw
        + 0.03 * (z_raw**2)
        - 0.60
        + 0.50 * (strata_tr == 2)
        + 0.85 * (x_tr[:, 0] > 0.25)
        - 0.70 * (x_tr[:, 3] > 0.10)
        + 0.65 * (x_tr[:, 7] > 0.0)
    )
    y_tr = rng.binomial(1, 1.0 / (1.0 + np.exp(-z_true))).astype(np.float64)

    n_te = 600
    p_te = np.concatenate(
        (np.array([0.0, 1.0e-15, 1.0 - 1.0e-15, 1.0]), rng.uniform(1.0e-5, 0.25, size=n_te - 4))
    )
    s_te = rng.choice([-1, 0, 1, 2, 3, 99], size=n_te).astype(np.int64)
    x_te = rng.normal(0.0, 1.0, size=(n_te, 8))

    # 1. QLLO-only (no MCGrad, X=None).
    cal_qllo = StratumQlloMcgradCalibrator(use_mcgrad=False, l2_reg=0.5).fit(
        p_tr, y_tr, strata=strata_tr
    )
    d_qllo = serialize_ron_calibrator(cal_qllo, metadata={"tag": "qllo_only"})
    assert d_qllo["schema_version"] == RON_CALIB_SCHEMA_VERSION
    assert d_qllo["n_extra"] == 0 and d_qllo["trees"] == []
    assert list(d_qllo["stratum_names"]) == list(RON_CALIB_STRATUM_NAMES)
    ref_q = cal_qllo.predict_proba(p_te, strata=s_te)
    got_q = predict_calibrated_ron_fast_np(d_qllo, p_te, strata=s_te)
    assert float(np.max(np.abs(got_q - ref_q))) <= 1.0e-12
    assert bool(np.all((got_q > 0.0) & (got_q < 1.0)))

    # 2. QLLO + MCGrad-Lite (multi-tree) + JSON save/load LRU cache round-trip.
    cal_mc = StratumQlloMcgradCalibrator(
        use_mcgrad=True, max_trees=6, min_sum_hessian=20.0, lr=0.45, l2_reg=0.5
    ).fit(p_tr, y_tr, strata=strata_tr, X=x_tr)
    assert cal_mc.n_trees_fitted >= 2
    jpath = tmp_path / "sub" / "ron_cal_v1.json"
    save_ron_calibrator_json(cal_mc, jpath, metadata={"source": "unit_test"})
    load_ron_calibrator_json_cached.cache_clear()
    assert load_ron_calibrator_json_cached("") is None
    assert load_ron_calibrator_json_cached("   ") is None
    loaded1 = load_ron_calibrator_json_cached(str(jpath))
    loaded2 = load_ron_calibrator_json_cached(str(jpath))
    assert loaded1 is not None and loaded1 is loaded2
    assert tuple(loaded1["feature_names"]) == RON_CALIB_FEATURE_NAMES
    with pytest.raises(TypeError):
        loaded1["schema_version"] = 999  # read-only cached dict

    ref_m = cal_mc.predict_proba(p_te, strata=s_te, X=x_te)
    got_m_plain = predict_calibrated_ron_fast_np(serialize_ron_calibrator(cal_mc), p_te, s_te, x_te)
    got_m_cached = predict_calibrated_ron_fast_np(loaded1, p_te, strata=s_te, X=x_te)
    assert float(np.max(np.abs(got_m_plain - ref_m))) <= 1.0e-12
    assert float(np.max(np.abs(got_m_cached - ref_m))) <= 1.0e-12
    assert bool(np.all((got_m_cached > 0.0) & (got_m_cached < 1.0)))

    # Training-set exact parity (exercises tree split boundary equality).
    ref_tr = cal_mc.predict_proba(p_tr[:500], strata=strata_tr[:500], X=x_tr[:500])
    got_tr = predict_calibrated_ron_fast_np(
        loaded1, p_tr[:500], strata=strata_tr[:500], X=x_tr[:500]
    )
    assert float(np.max(np.abs(got_tr - ref_tr))) <= 1.0e-12

    # 3. Sparse / negative fitted strata (exercises non-dense dict fallback).
    s_sparse_tr = np.where(strata_tr == 0, -5, 100)
    s_sparse_te = rng.choice([-5, 0, 100, 200], size=n_te)
    cal_sp = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_tr, y_tr, strata=s_sparse_tr)
    ref_sp = cal_sp.predict_proba(p_te, strata=s_sparse_te)
    got_sp = predict_calibrated_ron_fast_np(serialize_ron_calibrator(cal_sp), p_te, s_sparse_te)
    assert float(np.max(np.abs(got_sp - ref_sp))) <= 1.0e-12

    # 4. Empty n_pairs == 0 handling.
    out0 = predict_calibrated_ron_fast_np(
        loaded1, np.empty(0, np.float64), np.empty(0, np.int32), np.empty((0, 8), np.float64)
    )
    assert out0.shape == (0,) and out0.dtype == np.float64

    # 5. Fail-closed schema / NaN / unfitted checks.
    with pytest.raises(RuntimeError):
        serialize_ron_calibrator(StratumQlloMcgradCalibrator())
    bad_ver = dict(loaded1)
    bad_ver["schema_version"] = 2
    with pytest.raises(ValueError, match="schema_version"):
        predict_calibrated_ron_fast_np(bad_ver, p_te, s_te, x_te)
    bad_nan = json.loads(jpath.read_text("utf-8"))
    bad_nan["global_params"]["delta"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        predict_calibrated_ron_fast_np(bad_nan, p_te, s_te, x_te)
    with pytest.raises(ValueError):
        predict_calibrated_ron_fast_np(loaded1, p_te, s_te, None)  # missing required X


def test_make_disjoint_cluster_folds_zero_overlap_and_lpt_balance() -> None:
    """LPT folds are deterministic, size-balanced, cover all rows, and have zero cluster leakage."""
    # Skewed cluster sizes: one 500-row cluster, several 100-row, many small clusters.
    rng = np.random.default_rng(9001)
    sizes = [500, 220, 180, 140, 110] + [int(x) for x in rng.integers(5, 60, size=45)]
    c_ids = np.concatenate(
        [np.full(sz, cid + 1000, dtype=np.int64) for cid, sz in enumerate(sizes)]
    )
    perm = rng.permutation(c_ids.size)
    c_shuf = c_ids[perm]

    folds1 = make_disjoint_cluster_folds(c_shuf, n_folds=5)
    folds2 = make_disjoint_cluster_folds(c_shuf, n_folds=5)
    assert len(folds1) == 5

    all_val: list[np.ndarray] = []
    val_sizes: list[int] = []
    for (tr1, va1), (tr2, va2) in zip(folds1, folds2):
        assert np.array_equal(tr1, tr2) and np.array_equal(va1, va2)
        assert tr1.size > 0 and va1.size > 0
        tr_cl = set(c_shuf[tr1].tolist())
        va_cl = set(c_shuf[va1].tolist())
        assert tr_cl.isdisjoint(va_cl), "Cluster leakage detected across train/val fold!"
        all_val.append(va1)
        val_sizes.append(int(va1.size))

    concat_val = np.sort(np.concatenate(all_val))
    assert np.array_equal(concat_val, np.arange(c_shuf.size, dtype=np.int64))
    # LPT should keep the other 4 folds tightly balanced around the remaining mass.
    non_max = sorted(val_sizes)[:-1]
    assert max(non_max) - min(non_max) <= 40

    with pytest.raises(ValueError):
        make_disjoint_cluster_folds(c_shuf, n_folds=1)
    with pytest.raises(ValueError):
        make_disjoint_cluster_folds(np.array([1, 1, 2, 2]), n_folds=3)


def test_end_to_end_synthetic_s7_177x_bank_cv_passes_section52_gates(tmp_path: Path) -> None:
    """Synthetic S7 1.77x rare-Ron bank CV passes all §5.2 gates and saves valid JSON."""
    rng = np.random.default_rng(20261229)
    n_clusters = 80
    rows_per_cl = 750
    n_total = n_clusters * rows_per_cl
    cluster_ids = np.repeat(np.arange(n_clusters, dtype=np.int64), rows_per_cl)

    strata = rng.choice(4, size=n_total, p=[0.45, 0.25, 0.18, 0.12]).astype(np.int32)
    # 8-D public context features matching canonical S7 feature layout.
    round_prog = rng.uniform(0.0, 1.1, size=n_total)
    opp_rii_frac = np.where(strata <= 1, 0.0, np.where(strata == 2, 1.0 / 3.0, 2.0 / 3.0))
    opp_open_frac = np.where(strata == 1, rng.choice([1.0 / 3.0, 2.0 / 3.0], size=n_total), 0.0)
    unseen_frac = rng.choice([0.25, 0.50, 0.75, 1.0], size=n_total)
    is_gb_orph = rng.binomial(1, 0.30, size=n_total).astype(np.float64)

    base_mu = np.array([-5.80, -5.05, -4.55, -4.25], dtype=np.float64)
    z_raw = base_mu[strata] + rng.normal(0.0, 0.75, size=n_total)
    p_raw = 1.0 / (1.0 + np.exp(-z_raw))
    b2_max = p_raw * rng.uniform(0.65, 1.0, size=n_total)
    b2_sum = np.minimum(3.0, p_raw * rng.uniform(1.0, 1.25, size=n_total))
    b2_ov = np.maximum(b2_sum - p_raw, 0.0)
    x_ctx = np.column_stack(
        (b2_max, b2_sum, b2_ov, round_prog, opp_rii_frac, opp_open_frac, unseen_frac, is_gb_orph)
    )

    # True Ron probability: ~1.77x lower than p_raw + quadratic curvature + context effects.
    a_t = np.array([1.10, 1.06, 1.04, 1.08], dtype=np.float64)
    b_t = np.array([0.035, 0.028, 0.025, 0.030], dtype=np.float64)
    c_t = np.array([-0.68, -0.72, -0.78, -0.70], dtype=np.float64)
    ctx_eff = 0.40 * (unseen_frac >= 0.75) - 0.55 * is_gb_orph + 0.25 * (round_prog > 0.65)
    z_true = a_t[strata] * z_raw + b_t[strata] * (z_raw**2) + c_t[strata] + ctx_eff - 0.45
    p_true = 1.0 / (1.0 + np.exp(-z_true))
    y = rng.binomial(1, p_true).astype(np.float64)

    # Horvitz-Thompson stratum weights (calm downsampled -> larger weight).
    ht_w = np.where(strata == 0, 2.0, 1.0).astype(np.float64)

    res = fit_and_eval_ron_calibrator_cv(
        p_raw,
        y,
        strata,
        x_ctx,
        cluster_ids,
        weights=ht_w,
        n_folds=5,
        max_trees=5,
        min_sum_hessian=20.0,
        lr=0.4,
        l2_reg=1.0,
        seed=7,
    )
    rep = res["cv_report"]
    assert 1.55 < rep["raw_ron_pred_over_obs"] < 2.05
    assert 0.95 <= rep["oof_ron_pred_over_obs"] <= 1.05
    assert rep["kuiper_mce_global_drop"] >= 0.40
    assert rep["oof_spb_15"] < rep["raw_spb_15"]
    assert rep["oof_spb_20"] < rep["raw_spb_20"]
    assert rep["oof_brier"] <= rep["raw_brier"]
    assert rep["oof_logloss"] <= rep["raw_logloss"]
    assert res["gate_pass"] is True
    assert all(res["cv_report"]["gates"][k] for k in ("ron_ratio_ok", "kuiper_mce_drop_ok"))

    # Verify JSON serializability and exact fast-scorer parity on serialized artifact.
    json_str = json.dumps(rep, allow_nan=False)
    assert len(json_str) > 100
    jpath = save_ron_calibrator_json(
        res["calibrator"], tmp_path / "s7_cv_cal.json", metadata={"cv": rep}
    )
    load_ron_calibrator_json_cached.cache_clear()
    loaded = load_ron_calibrator_json_cached(str(jpath))
    assert loaded is not None
    ref = res["calibrator"].predict_proba(p_raw[:1024], strata=strata[:1024], X=x_ctx[:1024])
    got = predict_calibrated_ron_fast_np(loaded, p_raw[:1024], strata=strata[:1024], X=x_ctx[:1024])
    assert float(np.max(np.abs(got - ref))) <= 1.0e-12


def test_runtime_latency_under_0_5ms_for_512_pairs(tmp_path: Path) -> None:
    """Combined feature extraction + fast inference for 512 pairs runs well under 0.5 ms."""
    rng = np.random.default_rng(777)
    g_act, n_pairs = 128, 512
    tok_f = np.zeros((g_act, 39, 128), dtype=np.float32)
    tok_f[:, 38, 7] = rng.uniform(0.0, 1.0, size=g_act)
    tok_f[:, :34, 5] = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], size=(g_act, 34))
    tok_f[:, 35:38, 94] = (rng.random((g_act, 3)) < 0.25).astype(np.float32)
    tok_f[:, 35:38, 93] = rng.choice([0.0, 0.25, 0.5], size=(g_act, 3))
    tok_u16 = _f32_to_bf16_u16(tok_f)
    b2 = rng.uniform(0.0, 0.05, size=(g_act, 3, 34)).astype(np.float32)
    rg = np.repeat(np.arange(g_act, dtype=np.int32), 4)
    rf = rng.integers(0, 34, size=n_pairs, dtype=np.int32)

    n_tr = 12000
    p_tr = rng.uniform(1.0e-3, 0.10, size=n_tr)
    s_tr = rng.integers(0, 4, size=n_tr)
    x_tr = rng.normal(0.0, 1.0, size=(n_tr, 8))
    z_tr = np.log(p_tr / (1.0 - p_tr)) + 0.8 * (x_tr[:, 0] > 0.2) - 0.6 * (x_tr[:, 3] > 0.2) - 0.5
    y_tr = rng.binomial(1, 1.0 / (1.0 + np.exp(-z_tr))).astype(np.float64)
    cal = StratumQlloMcgradCalibrator(max_trees=6, min_sum_hessian=20.0, lr=0.4).fit(
        p_tr, y_tr, strata=s_tr, X=x_tr
    )
    jpath = save_ron_calibrator_json(cal, tmp_path / "bench_cal.json")
    load_ron_calibrator_json_cached.cache_clear()
    cached = load_ron_calibrator_json_cached(str(jpath))
    assert cached is not None

    p_512 = np.clip(1.0 - np.prod(1.0 - b2[rg, :, rf], axis=1), 0.0, 1.0).astype(np.float64)
    # Warmup
    s_512, x_512 = extract_ron_calib_strata_and_features_np(tok_u16, b2, rg, rf)
    predict_calibrated_ron_fast_np(cached, p_512, strata=s_512, X=x_512)

    iters = 300
    t0 = time.perf_counter()
    for _ in range(iters):
        s_512, x_512 = extract_ron_calib_strata_and_features_np(tok_u16, b2, rg, rf)
        predict_calibrated_ron_fast_np(cached, p_512, strata=s_512, X=x_512)
    ms_per_512 = (time.perf_counter() - t0) * 1000.0 / iters
    assert ms_per_512 < 0.5, f"Expected < 0.5 ms per 512 pairs, got {ms_per_512:.4f} ms"
