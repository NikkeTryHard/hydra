"""Hostile-grade FP64 unit tests for Wave-134D rare calibration, RT-Pivot, and SingularClip."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.rare_calib_rtpivot import (  # noqa: E402
    RtPivotResult,
    StratumQlloMcgradCalibrator,
    dyadic_stratum_allocation,
    dyadic_stratum_importance_weights,
    shifted_power_bregman_loss,
    singular_clip_2d,
    snr_weighted_kuiper_mce,
    weighted_rt_pivot_compress,
)

_FORBIDDEN_ROOT_IMPORTS: frozenset[str] = frozenset(
    {"jax", "jaxlib", "torch", "flax", "optax", "equinox"}
)


def _assert_no_jax_or_torch_ast(py_path: Path) -> None:
    tree = ast.parse(py_path.read_text("utf-8"), filename=str(py_path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _FORBIDDEN_ROOT_IMPORTS:
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            root = node.module.split(".", 1)[0]
            if root in _FORBIDDEN_ROOT_IMPORTS:
                found.add(node.module)
    assert not found, f"Forbidden JAX/Torch imports in {py_path.name}: {sorted(found)}"


def test_zero_jax_torch_imports_via_ast() -> None:
    """Module and test file must have zero JAX/Torch imports (verified via AST)."""
    mod_path = _REPO_ROOT / "hydra3_v8" / "rare_calib_rtpivot.py"
    test_path = Path(__file__).resolve()
    _assert_no_jax_or_torch_ast(mod_path)
    _assert_no_jax_or_torch_ast(test_path)


def _simulate_s7_rare_ron_bank(
    seed: int, n_total: int = 60000
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate S7-like ~1.77x Ron over-prediction (~0.0071 vs ~0.0040) with sigma_+ != sigma_-."""
    rng = np.random.default_rng(seed)
    # 4 strata: 0=calm (50%), 1=threat (20%), 2=riichi (15%), 3=dama (15%).
    strata = rng.choice(4, size=n_total, p=[0.50, 0.20, 0.15, 0.15]).astype(np.int64)
    # Extra public context features: [dora_visible, turn_bucket, suji_risk].
    x_ctx = np.column_stack(
        (
            rng.integers(0, 5, size=n_total).astype(np.float64),
            rng.uniform(0.0, 1.0, size=n_total),
            rng.binomial(1, 0.25, size=n_total).astype(np.float64),
        )
    )
    base_mu = np.array([-5.80, -4.85, -4.50, -5.15], dtype=np.float64)
    z_raw = base_mu[strata] + rng.normal(0.0, 0.80, size=n_total)
    p_raw = expit(z_raw)

    # True log-odds has unequal variance quadratic curvature b_s * z^2 + negative bias + context.
    a_true = np.array([1.12, 1.08, 1.05, 1.12], dtype=np.float64)
    b_true = np.array([0.040, 0.030, 0.025, 0.035], dtype=np.float64)
    c_true = np.array([-0.55, -0.60, -0.65, -0.52], dtype=np.float64)
    ctx_shift = 0.35 * (x_ctx[:, 0] >= 3.0) + 0.30 * x_ctx[:, 2] - 0.18
    z_true = a_true[strata] * z_raw + b_true[strata] * (z_raw**2) + c_true[strata] + ctx_shift
    # Shift global offset so empirical prevalence is ~0.00400 while raw mean is ~0.00710 (~1.77x).
    z_true -= 0.28
    p_true = expit(z_true)
    y = rng.binomial(1, p_true).astype(np.float64)
    return p_raw, y, strata, x_ctx


def test_rare_ron_177x_bias_cure_and_exact_stratum_means() -> None:
    """Cure ~1.77x rare-Ron over-prediction to exact per-stratum empirical prevalence (<1e-12)."""
    p_tr, y_tr, s_tr, x_tr = _simulate_s7_rare_ron_bank(seed=20261227, n_total=60000)
    p_te, y_te, s_te, x_te = _simulate_s7_rare_ron_bank(seed=20261228, n_total=60000)

    raw_mean = float(np.mean(p_tr))
    emp_mean = float(np.mean(y_tr))
    raw_ratio = raw_mean / emp_mean
    assert 0.0063 < raw_mean < 0.0079, f"Expected raw mean ~0.0071, got {raw_mean:.5f}"
    assert 0.0034 < emp_mean < 0.0046, f"Expected emp mean ~0.0040, got {emp_mean:.5f}"
    assert 1.60 < raw_ratio < 1.95, f"Expected ~1.77x raw over-prediction, got {raw_ratio:.3f}x"

    cal = StratumQlloMcgradCalibrator(max_trees=6, min_sum_hessian=20.0, lr=0.4, l2_reg=1.0)
    cal.fit(p_tr, y_tr, strata=s_tr, X=x_tr)
    p_tr_cal = cal.predict_proba(p_tr, strata=s_tr, X=x_tr)
    p_te_cal = cal.predict_proba(p_te, strata=s_te, X=x_te)

    # Exact Bregman Newton projection: EVERY non-degenerate stratum matches empirical mean < 1e-12!
    assert abs(float(np.mean(p_tr_cal)) - emp_mean) < 1.0e-12
    for s_id in range(4):
        m = s_tr == s_id
        emp = float(np.mean(y_tr[m]))
        got = float(np.mean(p_tr_cal[m]))
        assert abs(got - emp) < 1.0e-12, f"Stratum {s_id}: {got:.15f} != {emp:.15f}"
        assert not cal.stratum_params[s_id].is_degenerate

    # Held-out OOF evaluation: dramatic drop in global + worst-stratum Kuiper MCE and SPB(1.5/2.0).
    mce_raw_glob = snr_weighted_kuiper_mce(y_te, p_te)
    mce_cal_glob = snr_weighted_kuiper_mce(y_te, p_te_cal)
    assert mce_raw_glob > 7.0
    assert mce_cal_glob < 0.25 * mce_raw_glob
    mce_raw_strat = snr_weighted_kuiper_mce(y_te, p_te, strata=s_te)
    mce_cal_strat = snr_weighted_kuiper_mce(y_te, p_te_cal, strata=s_te)
    assert mce_raw_strat > 4.5
    assert mce_cal_strat < 0.50 * mce_raw_strat

    for alpha in (1.5, 2.0):
        spb_raw = shifted_power_bregman_loss(y_te, p_te, alpha=alpha)
        spb_cal = shifted_power_bregman_loss(y_te, p_te_cal, alpha=alpha)
        assert spb_cal < spb_raw


def test_qllo_beats_affine_platt_on_unequal_logit_variance() -> None:
    """Quadratic log-odds captures sigma_+ != sigma_- Gaussian tail curvature where Platt fails."""
    rng = np.random.default_rng(7711)
    n = 30000
    y = rng.binomial(1, 0.08, size=n).astype(np.float64)
    # Positive class has 2.2x wider logit std than negative class -> true Bayes map is quadratic!
    z = np.where(y > 0.5, rng.normal(-1.5, 2.2, size=n), rng.normal(-2.8, 1.0, size=n))
    p_raw = expit(z)

    y_te = rng.binomial(1, 0.08, size=n).astype(np.float64)
    z_te = np.where(y_te > 0.5, rng.normal(-1.5, 2.2, size=n), rng.normal(-2.8, 1.0, size=n))
    p_te = expit(z_te)

    qllo = StratumQlloMcgradCalibrator(use_mcgrad=False, l2_reg=1.0e-3)
    qllo.fit(p_raw, y)
    p_qllo = qllo.predict_proba(p_te)

    # Compare against affine Platt (b == 0): fit with huge b-suppression via linear logistic map.
    params = qllo.stratum_params[0]
    assert params.b > 0.15, f"Expected strong positive quadratic coeff b, got {params.b}"

    # Fit exact affine Platt via 2D logistic regression on [z, 1] for direct comparison.
    theta = np.array([1.0, 0.0], dtype=np.float64)
    phi_lin = np.column_stack((np.log(p_raw) - np.log1p(-p_raw), np.ones(n, dtype=np.float64)))
    for _ in range(30):
        pr = expit(phi_lin @ theta)
        g = phi_lin.T @ (pr - y)
        h = (phi_lin.T * (pr * (1.0 - pr))) @ phi_lin + 1.0e-6 * np.eye(2)
        theta -= np.linalg.solve(h, g)
    p_platt = expit(theta[0] * (np.log(p_te) - np.log1p(-p_te)) + theta[1])

    ll_qllo = float(
        np.mean(np.logaddexp(0.0, qllo.predict_logits(p_te)) - y_te * qllo.predict_logits(p_te))
    )
    eta_platt = np.log(p_platt) - np.log1p(-p_platt)
    ll_platt = float(np.mean(np.logaddexp(0.0, eta_platt) - y_te * eta_platt))
    assert ll_qllo < ll_platt - 0.01
    assert snr_weighted_kuiper_mce(y_te, p_qllo) < 0.35 * snr_weighted_kuiper_mce(y_te, p_platt)


def test_mcgrad_lite_context_gain_hessian_floor_and_val_early_stop() -> None:
    """MCGrad-Lite captures context residuals, obeys min_sum_hessian>=20, and early-stops on val."""
    rng = np.random.default_rng(4242)
    n = 20000
    p_raw = rng.uniform(0.01, 0.10, size=n)
    z = np.log(p_raw) - np.log1p(-p_raw)
    threat = rng.binomial(1, 0.5, size=n).astype(np.float64)
    dora = rng.integers(0, 4, size=n).astype(np.float64)
    x_ctx = np.column_stack((threat, dora))
    # Strong context interaction hidden from p_raw & strata!
    z_true = z + np.where((threat > 0.5) & (dora >= 2.0), +1.4, -0.5)
    y = rng.binomial(1, expit(z_true)).astype(np.float64)

    cal_qllo = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_raw, y, X=x_ctx)
    cal_mc = StratumQlloMcgradCalibrator(
        use_mcgrad=True, max_trees=5, min_sum_hessian=20.0, lr=0.5
    ).fit(p_raw, y, X=x_ctx)

    assert 1 <= cal_mc.n_trees_fitted <= 5
    p_q = cal_qllo.predict_proba(p_raw, X=x_ctx)
    p_m = cal_mc.predict_proba(p_raw, X=x_ctx)
    # Subgroup Kuiper MCE on high-threat + high-dora subset improves dramatically.
    sub = (threat > 0.5) & (dora >= 2.0)
    assert snr_weighted_kuiper_mce(y[sub], p_m[sub]) < 0.25 * snr_weighted_kuiper_mce(
        y[sub], p_q[sub]
    )
    # Exact global mean still preserved to < 1e-12 after MCGrad-Lite!
    assert abs(float(np.mean(p_m)) - float(np.mean(y))) < 1.0e-12

    # Rare-event Hessian floor: with total sum(p*(1-p)) ~ 15 < 2 * 20, zero splits are allowed.
    n_small = 2000
    p_tiny = np.full(n_small, 0.005, dtype=np.float64)
    y_tiny = rng.binomial(1, 0.005, size=n_small).astype(np.float64)
    y_tiny[0] = 1.0
    x_tiny = rng.standard_normal((n_small, 2))
    cal_floor = StratumQlloMcgradCalibrator(use_mcgrad=True, max_trees=6, min_sum_hessian=20.0)
    cal_floor.fit(p_tiny, y_tiny, X=x_tiny)
    assert cal_floor.n_trees_fitted == 0

    # Validation early stopping (arXiv:2509.19884 Alg. 1): anti-correlated val labels -> T = 0!
    y_val_anti = rng.binomial(
        1, expit(z - np.where((threat > 0.5) & (dora >= 2.0), +1.4, -0.5))
    ).astype(np.float64)
    cal_stop = StratumQlloMcgradCalibrator(use_mcgrad=True, max_trees=6, min_sum_hessian=20.0)
    cal_stop.fit(p_raw, y, X=x_ctx, val_data=(p_raw, y_val_anti, None, x_ctx))
    assert cal_stop.n_trees_fitted == 0


def test_calibrator_hostile_edge_cases_and_weight_invariance() -> None:
    """All-0/all-1 strata, exact 0/1 probs, unseen strata, scale-invariant weights, bad inputs."""
    rng = np.random.default_rng(9901)
    # Strata: 10=all-0, 20=all-1, 30=normal with extreme 0.0/1.0 probs, 40=constant p.
    p = np.concatenate(
        [
            rng.uniform(0.0, 0.05, size=80),
            rng.uniform(0.95, 1.0, size=60),
            np.array([0.0, 0.0, 0.01, 0.02, 0.1, 0.5, 1.0, 1.0], dtype=np.float64),
            np.full(40, 0.02, dtype=np.float64),
        ]
    )
    y = np.concatenate(
        [
            np.zeros(80, dtype=np.float64),
            np.ones(60, dtype=np.float64),
            np.array([0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64),
            np.array([1.0, 1.0] + [0.0] * 38, dtype=np.float64),
        ]
    )
    strata = np.array([10] * 80 + [20] * 60 + [30] * 8 + [40] * 40, dtype=np.int64)
    w = rng.uniform(0.5, 3.0, size=p.size)
    w[0] = 0.0

    cal1 = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p, y, strata=strata, weights=w)
    cal2 = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p, y, strata=strata, weights=7.3 * w)

    p1 = cal1.predict_proba(p, strata=strata)
    p2 = cal2.predict_proba(p, strata=strata)
    assert bool(np.all(np.isfinite(p1)))
    assert bool(np.all((p1 > 0.0) & (p1 < 1.0)))
    np.testing.assert_allclose(p1, p2, rtol=1.0e-12, atol=1.0e-12)

    # Degenerate flags and exact weighted means on non-degenerate strata 30 and 40.
    assert cal1.stratum_params[10].is_degenerate
    assert cal1.stratum_params[20].is_degenerate
    for s_id in (30, 40):
        m = strata == s_id
        emp = float(np.dot(w[m], y[m]) / np.sum(w[m]))
        got = float(np.dot(w[m], p1[m]) / np.sum(w[m]))
        assert abs(got - emp) < 1.0e-12

    # Unseen stratum ID 999 falls back cleanly to global calibrator without error.
    p_unseen = cal1.predict_proba(np.array([0.0, 0.01, 0.5, 1.0]), strata=np.array([999] * 4))
    assert bool(np.all(np.isfinite(p_unseen))) and bool(np.all((p_unseen > 0.0) & (p_unseen < 1.0)))

    # Bounded intercept fallback when jeffreys_alpha=0.0 on all-0 / all-1 strata.
    cal_cap = StratumQlloMcgradCalibrator(
        use_mcgrad=False, jeffreys_alpha=0.0, max_intercept_shift=15.0
    ).fit(p, y, strata=strata)
    assert cal_cap.stratum_params[10].delta == -15.0
    assert cal_cap.stratum_params[20].delta == 15.0

    with pytest.raises(RuntimeError):
        StratumQlloMcgradCalibrator().predict_proba(np.array([0.1]))
    with pytest.raises(ValueError):
        StratumQlloMcgradCalibrator().fit(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        StratumQlloMcgradCalibrator().fit(np.array([1.2, 0.1]), np.array([0.0, 1.0]))


def test_snr_weighted_kuiper_mce_ties_weights_and_edge_cases() -> None:
    """Kuiper MCE handles ties permutation-invariantly, scale-invariant weights, and boundaries."""
    rng = np.random.default_rng(12345)
    # Heavy ties across discrete score levels + non-uniform weights.
    levels = np.array([0.002, 0.004, 0.004, 0.01, 0.01, 0.05], dtype=np.float64)
    p = rng.choice(levels, size=4000)
    y = rng.binomial(1, np.clip(p * 1.6, 0.0, 1.0)).astype(np.float64)
    w = rng.uniform(0.2, 5.0, size=4000)

    base = snr_weighted_kuiper_mce(y, p, weights=w)
    perm = rng.permutation(4000)
    permuted = snr_weighted_kuiper_mce(y[perm], p[perm], weights=w[perm])
    scaled = snr_weighted_kuiper_mce(y, p, weights=9.75 * w)
    assert math.isclose(base, permuted, rel_tol=1.0e-13, abs_tol=1.0e-13)
    assert math.isclose(base, scaled, rel_tol=1.0e-13, abs_tol=1.0e-13)

    # Constant p -> exact binomial z-score.
    p_const = np.full(1000, 0.004, dtype=np.float64)
    y_const = np.zeros(1000, dtype=np.float64)
    y_const[:9] = 1.0
    w_const = rng.uniform(0.5, 2.0, size=1000)
    expected_z = abs(float(np.sum((y_const - p_const) * w_const))) / math.sqrt(
        float(np.sum(p_const * (1.0 - p_const) * (w_const**2)))
    )
    assert math.isclose(
        snr_weighted_kuiper_mce(y_const, p_const, w_const), expected_z, rel_tol=1e-13
    )

    # Empty, zero-weight, and deterministic {0, 1} boundary cases (zero warnings!).
    assert snr_weighted_kuiper_mce(np.array([]), np.array([])) == 0.0
    assert snr_weighted_kuiper_mce(y_const, p_const, weights=np.zeros(1000)) == 0.0
    assert snr_weighted_kuiper_mce(np.array([0.0, 1.0]), np.array([0.0, 1.0])) == 0.0
    assert math.isinf(snr_weighted_kuiper_mce(np.array([1.0, 0.0]), np.array([0.0, 0.0])))


def test_shifted_power_bregman_properness_quad_match_and_fn_asymmetry() -> None:
    """Verify SPB strict properness, exact scipy.integrate.quad match, and alpha=1.5/2.0 laws."""
    # 1. Exact quadrature match across alpha (including alpha=2.0 and alpha=2.0 +/- 1e-8) & p=0.
    eps = 1.0e-4
    for alpha in (1.25, 1.5, 1.99999999, 2.0, 2.00000001, 2.5):
        for y_val, p_val in (
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 0.004),
            (1.0, 0.004),
            (0.004, 0.004 + 1e-7),
        ):
            got = shifted_power_bregman_loss(
                np.array([y_val]), np.array([p_val]), alpha=alpha, eps=eps
            )
            ref, _ = quad(lambda t, a=alpha, y0=y_val: (t - y0) * ((t + eps) ** (-a)), y_val, p_val)
            assert math.isfinite(got) and got >= 0.0
            assert math.isclose(got, ref, rel_tol=1.0e-10, abs_tol=1.0e-12), (
                f"alpha={alpha}, y={y_val}, p={p_val}: got={got}, ref={ref}"
            )

    # 2. Strict properness: E[B_eps(Y | p)] for Y ~ Bern(q) strictly minimized at p == q!
    for alpha in (1.5, 2.0, 2.5):
        for q in (0.004, 0.05, 0.35, 0.85):
            y_bin = np.array([0.0, 1.0], dtype=np.float64)
            w_bin = np.array([1.0 - q, q], dtype=np.float64)
            loss_opt = shifted_power_bregman_loss(
                y_bin, np.array([q, q]), alpha=alpha, weights=w_bin
            )
            for delta in (-0.003, -1.0e-4, +1.0e-4, +0.003, +0.05):
                p_alt = min(max(q + delta, 0.0), 1.0)
                if p_alt == q:
                    continue
                loss_alt = shifted_power_bregman_loss(
                    y_bin, np.array([p_alt, p_alt]), alpha=alpha, weights=w_bin
                )
                assert loss_alt > loss_opt, (
                    f"Properness violated: alpha={alpha}, q={q}, p={p_alt}: {loss_alt} <= {loss_opt}"
                )

    # 3. Lemma 1 (alpha=1.5 FN/FP symmetry) vs Thm. 2 (alpha=2.0 penalizes underestimation > over).
    q_rare, m_fac, tiny_eps = 0.004, 2.0, 1.0e-7
    under_15 = shifted_power_bregman_loss([q_rare], [q_rare / m_fac], alpha=1.5, eps=tiny_eps)
    over_15 = shifted_power_bregman_loss([q_rare], [q_rare * m_fac], alpha=1.5, eps=tiny_eps)
    assert abs(under_15 / over_15 - 1.0) < 1.0e-3

    under_20 = shifted_power_bregman_loss([q_rare], [q_rare / m_fac], alpha=2.0, eps=tiny_eps)
    over_20 = shifted_power_bregman_loss([q_rare], [q_rare * m_fac], alpha=2.0, eps=tiny_eps)
    assert under_20 / over_20 > 1.55  # Theoretical limit: (1 - ln 2) / (ln 2 - 0.5) = 1.5889!

    assert shifted_power_bregman_loss([], [], alpha=1.5) == 0.0
    with pytest.raises(ValueError):
        shifted_power_bregman_loss([0.0], [0.5], alpha=1.0)


def test_rt_pivot_exact_moments_and_mmd_beats_random_and_uniform() -> None:
    """RT-Pivot hits <=1e-12 moment error, 100% distinct worlds, and crushes random/uniform MMD."""
    rng = np.random.default_rng(202605)
    n, d, r, k_tgt = 384, 8, 32, 64
    logits = rng.standard_normal(n) * 1.8
    logits -= float(np.max(logits))
    weights = np.exp(logits)
    weights /= float(np.sum(weights))

    # Calibrated 8D EP moments (4 shortlist Ron indicators + 3 seat tenpai + dora expectation).
    moments = np.column_stack(
        (
            rng.binomial(1, 0.08, size=(n, 4)).astype(np.float64),
            rng.binomial(1, 0.30, size=(n, 3)).astype(np.float64),
            rng.uniform(0.0, 4.0, size=n),
        )
    )
    # 32D bounded wait-mask / dora diversity embeddings (||u_i||_2 <= R).
    u_feat = rng.standard_normal((n, r))
    u_feat /= np.linalg.norm(u_feat, axis=1, keepdims=True)
    r_bound = float(np.max(np.linalg.norm(u_feat, axis=1)))

    res = weighted_rt_pivot_compress(weights, moments, u_feat, target_k=k_tgt, max_fw_iters=64)
    assert isinstance(res, RtPivotResult)
    assert res.n_distinct == int(res.indices.size)
    assert res.n_distinct == int(np.unique(res.indices).size)
    assert 1 <= res.n_distinct <= k_tgt
    assert bool(np.all(res.weights > 0.0))
    assert abs(float(np.sum(res.weights)) - 1.0) < 1.0e-13
    assert res.moment_err_inf <= 1.0e-12
    assert math.isclose(res.ess, float(1.0 / np.sum(res.weights**2)), rel_tol=1.0e-13)

    # Compare MMD^2 against 30 trials of multinomial resampling and uniform subsetting.
    mu_u = weights @ u_feat
    mmd_mult = []
    mmd_unif = []
    for _ in range(30):
        idx_m = rng.choice(n, size=k_tgt, replace=True, p=weights)
        diff_m = np.mean(u_feat[idx_m], axis=0) - mu_u
        mmd_mult.append(float(np.dot(diff_m, diff_m)))
        idx_u = rng.choice(n, size=k_tgt, replace=False)
        diff_u = np.mean(u_feat[idx_u], axis=0) - mu_u
        mmd_unif.append(float(np.dot(diff_u, diff_u)))
    assert res.mmd_sq < 0.01 * float(np.mean(mmd_mult))
    assert res.mmd_sq < 0.01 * float(np.mean(mmd_unif))

    # High-dimensional kernel regime (r=128 > target_k=64): Lemma 4.1 bound + beats random!
    u_hi = rng.standard_normal((n, 128))
    u_hi /= np.linalg.norm(u_hi, axis=1, keepdims=True)
    res_hi = weighted_rt_pivot_compress(weights, moments, u_hi, target_k=k_tgt, max_fw_iters=64)
    assert res_hi.n_distinct <= k_tgt
    assert res_hi.moment_err_inf <= 1.0e-12
    k_box = k_tgt - (d + 1) + 1
    lemma41_bound = (r_bound**2 / k_box) * (1.0 + (d + 1) / k_box)
    assert res_hi.mmd_sq <= lemma41_bound
    mu_hi = weights @ u_hi
    mmd_rand_hi = float(
        np.mean(
            [
                float(
                    np.sum(
                        (np.mean(u_hi[rng.choice(n, size=k_tgt, p=weights)], axis=0) - mu_hi) ** 2
                    )
                )
                for _ in range(30)
            ]
        )
    )
    assert res_hi.mmd_sq < 0.20 * mmd_rand_hi


def test_rt_pivot_degenerate_rank_deficient_and_boundary_cases() -> None:
    """Rank-deficient/constant/scaled moments, N<=target_k, zero weights, spike weights, d=0/r=0."""
    rng = np.random.default_rng(5512)
    n = 120
    w = rng.uniform(0.1, 1.0, size=n)
    w[:10] = 0.0  # Zero-weight atoms must be dropped cleanly.
    w[10] = 50.0  # Heavy spike > 1/k_box must keep exact upper bound max(p_i, 1/k_box).
    w /= float(np.sum(w))

    # Collinear, duplicate, all-zero, constant, and wildly scaled moment columns.
    c0 = rng.standard_normal(n)
    c1 = rng.standard_normal(n)
    moments = np.column_stack(
        (
            c0 * 1.0e-4,
            c0 * 2.0e-4,  # collinear
            np.ones(n) * 42.0,  # constant
            np.zeros(n),  # all-zero
            (c0 + c1) * 1.0e2,
            c1 * 1.0e2,
        )
    )
    u_feat = rng.standard_normal((n, 16))

    res = weighted_rt_pivot_compress(w, moments, u_feat, target_k=24, max_fw_iters=24)
    assert res.n_distinct <= 24
    assert bool(np.all(res.indices >= 10))
    assert bool(np.all(res.weights > 0.0))
    assert abs(float(np.sum(res.weights)) - 1.0) < 1.0e-13
    assert res.moment_err_inf <= 1.0e-12 * max(1.0, float(np.max(np.abs(w @ moments))))
    # Verify Lemma 4.1 bounded weight invariant p'_i <= max(p_i, 1/k_box).
    # True rank of [1; moments^T] is 3 (1, c0, c1) -> k_box = 24 - 3 + 1 = 22.
    cap = 1.0 / 22.0
    assert bool(np.all(res.weights <= np.maximum(w[res.indices], cap) + 1.0e-12))

    # N <= target_k passthrough.
    res_small = weighted_rt_pivot_compress(w[:20], moments[:20], u_feat[:20], target_k=32)
    assert res_small.n_distinct == 10  # First 10 had weight 0.0.
    assert res_small.moment_err_inf == 0.0
    assert res_small.mmd_sq == 0.0

    # Empty moment / kernel dimensions (d=0 and r=0) and max_fw_iters=0.
    res_d0 = weighted_rt_pivot_compress(
        w, np.empty((n, 0)), np.empty((n, 0)), target_k=16, max_fw_iters=0
    )
    assert res_d0.n_distinct <= 16
    assert res_d0.moment_err_inf == 0.0
    assert res_d0.mmd_sq == 0.0

    # Infeasible target_k < rank([1; M^T]) raises cleanly.
    full_m = rng.standard_normal((40, 10))
    with pytest.raises(ValueError):
        weighted_rt_pivot_compress(np.full(40, 1.0 / 40.0), full_m, u_feat[:40], target_k=5)


def test_dyadic_stratum_allocation_power_of_two_and_general_budgets() -> None:
    """Verify arXiv:2506.16582 Alg. 1 power-of-two allocation, rare oversampling, and unbiasedness."""
    masses = np.array([0.65, 0.20, 0.09, 0.035, 0.015, 0.007, 0.002, 0.001, 0.0], dtype=np.float64)
    counts = dyadic_stratum_allocation(masses, total_budget=64, min_per_nonempty=1)
    assert counts.dtype == np.int64
    assert int(np.sum(counts)) == 64
    assert int(counts[-1]) == 0  # Empty stratum gets 0.
    active_c = counts[:-1]
    assert bool(np.all(active_c >= 1))
    # Every active count is an exact power of 2 for K=64!
    assert all((int(c) & (int(c) - 1)) == 0 for c in active_c)
    # Rare 0.001 stratum is deliberately oversampled vs proportional 0.064 (alpha^(2/3) law).
    assert float(counts[7]) / 64.0 > 10.0 * masses[7]
    # Monotone with stratum mass.
    assert bool(np.all(active_c[:-1] >= active_c[1:]))

    # Strictly unbiased importance weights omega_l = alpha_l / (n_l / K).
    imp_w = dyadic_stratum_importance_weights(masses, counts)
    true_mu = np.array([1.2, -0.5, 3.1, -2.0, 5.5, -4.0, 8.0, -12.0, 999.0], dtype=np.float64)
    est_mean = float(np.sum((counts / 64.0) * imp_w * true_mu))
    exact_mean = float(np.sum((masses / np.sum(masses)) * true_mu))
    assert math.isclose(est_mean, exact_mean, rel_tol=1.0e-14, abs_tol=1.0e-14)

    # Non-power-of-two budgets, min_per_nonempty > 1, infeasible budget, and zero budget.
    for budget, min_c in ((50, 2), (17, 1), (13, 3), (3, 1), (12, 5), (0, 1)):
        c = dyadic_stratum_allocation(masses, total_budget=budget, min_per_nonempty=min_c)
        assert int(np.sum(c)) == budget
        assert int(c[-1]) == 0
        if budget >= 8 * min_c and budget > 0:
            assert bool(np.all(c[:-1] >= min_c))

    with pytest.raises(ValueError):
        dyadic_stratum_allocation([0.0, 0.0], total_budget=4)


def test_singular_clip_2d_condition_bound_edge_cases_and_frobenius_optimality() -> None:
    """Verify exact kappa <= c_max/c_min, zero/tall/wide/rank-deficient safety, and Prop. 5.1."""
    rng = np.random.default_rng(260818)
    for shape in ((12, 12), (20, 6), (6, 20)):
        # Construct wildly ill-conditioned matrix (kappa ~ 1e9) + rank-deficient tail.
        u_raw, _ = np.linalg.qr(rng.standard_normal((shape[0], min(shape))))
        v_raw, _ = np.linalg.qr(rng.standard_normal((shape[1], min(shape))))
        s_bad = np.geomspace(1.0e4, 1.0e-5, num=min(shape))
        s_bad[-1] = 0.0
        w_bad = (u_raw * s_bad[None, :]) @ v_raw.T

        w_clip = singular_clip_2d(w_bad, c_max=2.0)  # Default c_min = 0.5 -> kappa <= 4.0.
        s_out = np.linalg.svd(w_clip, compute_uv=False)
        assert bool(np.all(s_out >= 0.5 - 1.0e-12))
        assert bool(np.all(s_out <= 2.0 + 1.0e-12))
        assert float(s_out[0] / s_out[-1]) <= 4.0 + 1.0e-11

        # Idempotence of projection.
        np.testing.assert_allclose(singular_clip_2d(w_clip, c_max=2.0), w_clip, atol=1.0e-12)

        # Frobenius distance optimality (arXiv:2608.18319 Prop. 5.1) against 200 feasible competitors.
        dist_opt = float(np.linalg.norm(w_bad - w_clip, ord="fro"))
        r_min = min(shape)
        for trial in range(200):
            s_cand = rng.uniform(0.5, 2.0, size=r_min)
            if trial < 100:
                q_u, _ = np.linalg.qr(rng.standard_normal((shape[0], r_min)))
                q_v, _ = np.linalg.qr(rng.standard_normal((shape[1], r_min)))
                b_mat = (q_u * s_cand[None, :]) @ q_v.T
            else:
                # Local orthogonal perturbation around optimal U, V.
                u_p, _ = np.linalg.qr(u_raw + 0.05 * rng.standard_normal(u_raw.shape))
                v_p, _ = np.linalg.qr(v_raw + 0.05 * rng.standard_normal(v_raw.shape))
                b_mat = (u_p * s_cand[None, :]) @ v_p.T
            assert dist_opt <= float(np.linalg.norm(w_bad - b_mat, ord="fro")) + 1.0e-11

    # Zero-matrix safety (exact c_min singular values, kappa == 1, Frobenius optimal).
    z_clip = singular_clip_2d(np.zeros((7, 4), dtype=np.float64), c_max=3.0)
    s_z = np.linalg.svd(z_clip, compute_uv=False)
    np.testing.assert_allclose(s_z, 1.0 / 3.0, rtol=1.0e-13, atol=1.0e-13)

    # Empty and extreme-magnitude matrices (1e-250 and 1e+250) with zero overflow/underflow warnings!
    assert singular_clip_2d(np.empty((0, 4)), c_max=2.0).shape == (0, 4)
    for mag in (1.0e-250, 1.0e250):
        w_ext = mag * rng.standard_normal((6, 5))
        wc_ext = singular_clip_2d(w_ext, c_max=2.5, c_min=0.4)
        s_ext = np.linalg.svd(wc_ext, compute_uv=False)
        assert bool(np.all(np.isfinite(wc_ext)))
        assert bool(np.all((s_ext >= 0.4 - 1.0e-12) & (s_ext <= 2.5 + 1.0e-12)))

    with pytest.raises(ValueError):
        singular_clip_2d(np.eye(3), c_max=0.5)  # Default c_min=2.0 > c_max=0.5.
    with pytest.raises(ValueError):
        singular_clip_2d(np.eye(3), c_max=2.0, c_min=3.0)
    with pytest.raises(ValueError):
        singular_clip_2d(np.eye(3), c_max=2.0, c_min=0.0)
    with pytest.raises(ValueError):
        singular_clip_2d(np.array([1.0, 2.0]), c_max=2.0)

    # C3: 1e308 * I clipped to [1e-21, 1e-20] with zero subnormal precision loss.
    wc_tiny = singular_clip_2d(1.0e308 * np.eye(4), c_max=1.0e-20, c_min=1.0e-21)
    np.testing.assert_allclose(np.linalg.svd(wc_tiny, compute_uv=False), 1.0e-20, rtol=1.0e-12)
    wc_lo = singular_clip_2d(1.0e-300 * np.eye(4), c_max=2.0, c_min=0.5)
    np.testing.assert_allclose(np.linalg.svd(wc_lo, compute_uv=False), 0.5, rtol=1.0e-12)


def test_spb_c1_extreme_regimes_properness_alpha_near_1_and_5000() -> None:
    """C1 regressions: safe log for r<-0.5, alpha=5000, alpha->1+, y=p=0 short-circuit, 1e308 w."""
    for q in (0.5, 0.999):
        y_b, w_b = np.array([0.0, 1.0]), np.array([1.0 - q, q])
        opt = shifted_power_bregman_loss(y_b, [q, q], alpha=3.0, weights=w_b, eps=1.0e-4)
        for d in (-1.0e-4, -1.0e-5, 1.0e-5, 1.0e-4):
            pa = min(max(q + d, 0.0), 1.0)
            assert (
                shifted_power_bregman_loss(y_b, [pa, pa], alpha=3.0, weights=w_b, eps=1.0e-4) > opt
            )

    assert math.isfinite(shifted_power_bregman_loss([0.0], [0.5], alpha=1.5, eps=1.0e-17))
    got_5k = shifted_power_bregman_loss([0.9998], [0.9999], alpha=5000.0, eps=1.0e-4)
    ref_5k, _ = quad(lambda t: (t - 0.9998) * ((t + 1.0e-4) ** (-5000.0)), 0.9998, 0.9999)
    assert math.isclose(got_5k, ref_5k, rel_tol=1.0e-9)

    for a_near in (1.0 + 1.0e-12, 1.0 + 1.0e-15):
        got_1 = shifted_power_bregman_loss([0.0], [0.5], alpha=a_near, eps=1.0e-4)
        ref_1, _ = quad(lambda t, a=a_near: t * ((t + 1.0e-4) ** (-a)), 0.0, 0.5)
        assert math.isclose(got_1, ref_1, rel_tol=1.0e-10)

    assert shifted_power_bregman_loss([0.0], [0.0], alpha=100.0, eps=1.0e-4) == 0.0
    loss_big_w = shifted_power_bregman_loss(
        [0.0, 1.0], [0.2, 0.8], alpha=1.5, weights=[1e308, 1e308]
    )
    loss_unit = shifted_power_bregman_loss([0.0, 1.0], [0.2, 0.8], alpha=1.5, weights=[1.0, 1.0])
    assert math.isclose(loss_big_w, loss_unit, rel_tol=1.0e-14)


def test_rt_pivot_c2_m3_extreme_scales_and_tiny_weight_spike() -> None:
    """C2/M3 regressions: 1e-16*1e16 spike preservation, 1e-200/1e-18 moments, 1e308 w, 1e200 U."""
    rng = np.random.default_rng(13502)
    n = 40
    w_tiny = np.full(n, 1.0 / (n - 1), dtype=np.float64)
    w_tiny[0] = 1.0e-16
    w_tiny /= float(np.sum(w_tiny))
    m_spike = rng.standard_normal((n, 2))
    m_spike[0, 0] = 1.0e16
    res_sp = weighted_rt_pivot_compress(w_tiny, m_spike, rng.standard_normal((n, 4)), target_k=10)
    assert res_sp.n_distinct <= 10
    assert res_sp.moment_err_inf <= 1.0e-12

    m_tiny = rng.standard_normal((n, 3)) * 1.0e-200
    res_200 = weighted_rt_pivot_compress(
        np.full(n, 1.0e308), m_tiny, rng.standard_normal((n, 4)) * 1.0e200, target_k=10
    )
    assert res_200.n_distinct <= 10
    assert res_200.moment_err_inf <= 1.0e-211

    with pytest.raises(ValueError):
        weighted_rt_pivot_compress(
            np.ones(20),
            rng.standard_normal((20, 6)) * 1.0e-18,
            rng.standard_normal((20, 2)),
            target_k=5,
        )

    w_sub = np.ones(n, dtype=np.float64)
    w_sub[0] = 1.0e-315
    res_sub = weighted_rt_pivot_compress(
        w_sub, rng.standard_normal((n, 3)), rng.standard_normal((n, 4)), target_k=8
    )
    assert res_sub.n_distinct <= 8 and res_sub.moment_err_inf <= 1.0e-12


def test_rt_pivot_r1_r2_heavy_light_mixtures_and_underflow_guards() -> None:
    """R1/R2 regressions: heavy+light rank accuracy and 1e-200 / 5e-324 underflow immunity."""
    rng = np.random.default_rng(13510)

    # R1: heavy (0.5) + light (1e-14) mixture must not undercount algebraic rank (6).
    w_r1 = np.full(100, 1.0e-14, dtype=np.float64)
    w_r1[:2] = 0.5
    w_r1 /= float(np.sum(w_r1))
    m_r1 = rng.standard_normal((100, 5))
    u_r1 = np.empty((100, 0), dtype=np.float64)
    res_r1 = weighted_rt_pivot_compress(w_r1, m_r1, u_r1, target_k=10)
    assert res_r1.n_distinct <= 10
    assert res_r1.moment_err_inf < 1.0e-12
    assert abs(float(np.sum(res_r1.weights)) - 1.0) < 1.0e-13
    with pytest.raises(ValueError):
        weighted_rt_pivot_compress(w_r1, m_r1, u_r1, target_k=4)

    # R2a: locked heavy (0.2) + light (1e-200) carrying 1e200 moments (constant & varying).
    w_r2 = np.full(50, 1.0e-200, dtype=np.float64)
    w_r2[:5] = 0.2
    m_r2 = rng.standard_normal((50, 3))
    m_r2[5:, 0] = 1.0e200
    u_r2 = rng.standard_normal((50, 4))
    res_r2 = weighted_rt_pivot_compress(w_r2, m_r2, u_r2, target_k=10)
    assert res_r2.n_distinct <= 10
    assert res_r2.moment_err_inf < 1.0e-11
    m_r2_var = rng.standard_normal((50, 3))
    m_r2_var[5:, 0] = rng.uniform(0.5, 1.5, size=45) * 1.0e200
    res_r2_var = weighted_rt_pivot_compress(w_r2, m_r2_var, u_r2, target_k=10)
    assert res_r2_var.n_distinct <= 10
    assert res_r2_var.moment_err_inf < 1.0e-11

    # R2b: subnormal 5e-324 light weights alongside 0.2 heavy weights.
    w_denorm = np.full(50, np.nextafter(0.0, 1.0), dtype=np.float64)
    w_denorm[:5] = 0.2
    res_denorm = weighted_rt_pivot_compress(
        w_denorm, rng.standard_normal((50, 3)), rng.standard_normal((50, 6)), target_k=10
    )
    assert res_denorm.n_distinct <= 10
    assert abs(float(np.sum(res_denorm.weights)) - 1.0) < 1.0e-13
    assert res_denorm.moment_err_inf < 1.0e-12

    # R3: ucap=False mixing O(1) and <=1e-301 weights where alp has only one sign > 1e-300.
    m_r3 = rng.standard_normal((20, 1))
    for w_tail in (np.nextafter(0.0, 1.0), 1.0e-310):
        w_r3 = np.full(20, w_tail, dtype=np.float64)
        w_r3[:3] = 0.32
        for u_r3 in (np.empty((20, 0), dtype=np.float64), rng.standard_normal((20, 3))):
            res_r3 = weighted_rt_pivot_compress(w_r3, m_r3, u_r3, target_k=4)
            assert res_r3.n_distinct <= 4
            assert abs(float(np.sum(res_r3.weights)) - 1.0) < 1.0e-13
            assert res_r3.moment_err_inf < 1.0e-12


def test_calibrator_and_kuiper_c4_c5_m1_m2_m4_m6_regressions() -> None:
    """C4/C5/M1/M2/M4/M6/m1-m4 regressions under -W error."""
    rng = np.random.default_rng(13504)
    p_c = rng.uniform(0.01, 0.5, size=200)
    y_c = rng.binomial(1, p_c).astype(np.float64)
    cal_ref = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_c, y_c, weights=np.ones(200))
    p_ref = cal_ref.predict_proba(p_c)
    mce_ref = snr_weighted_kuiper_mce(y_c, p_c, weights=np.ones(200))
    for sc in (1.0e-200, 1.0e-16, 1.0e200, 1.0e308):
        cal_s = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(
            p_c, y_c, weights=np.full(200, sc)
        )
        np.testing.assert_allclose(cal_s.predict_proba(p_c), p_ref, rtol=1.0e-12, atol=1.0e-12)
        assert math.isclose(
            snr_weighted_kuiper_mce(y_c, p_c, weights=np.full(200, sc)), mce_ref, rel_tol=1e-13
        )

    # M1: eps < 1e-15 rejected; jeffreys_alpha=1e-18 on all-1 stratum stays finite in (0, 1).
    with pytest.raises(ValueError):
        StratumQlloMcgradCalibrator(eps=1.0e-16)
    cal_j = StratumQlloMcgradCalibrator(use_mcgrad=False, jeffreys_alpha=1.0e-18).fit(
        np.full(50, 0.5), np.ones(50)
    )
    pj = cal_j.predict_proba(np.full(50, 0.5))
    assert bool(np.all(np.isfinite(pj))) and bool(np.all((pj > 0.0) & (pj < 1.0)))

    # M2: leaf_l2=0.0 + 1e308/1.5e308 context values split cleanly without overflow/div0 warnings.
    x_big = np.where(rng.binomial(1, 0.5, size=2000) > 0, 1.0e308, 1.5e308)[:, None]
    p_m2 = rng.uniform(0.1, 0.4, size=2000)
    y_m2 = rng.binomial(1, np.where(x_big[:, 0] > 1.2e308, 0.7, 0.1)).astype(np.float64)
    cal_m2 = StratumQlloMcgradCalibrator(leaf_l2=0.0, min_sum_hessian=20.0, max_trees=3).fit(
        p_m2, y_m2, X=x_big
    )
    assert cal_m2.n_trees_fitted >= 1

    # M4: near-constant logits (sd=5e-12) return exact identity QLLO without 1e20 explosion.
    p_nc = 0.2 + rng.normal(0.0, 1.0e-12, size=100)
    y_nc = np.array([1.0] * 20 + [0.0] * 80, dtype=np.float64)
    cal_nc = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_nc, y_nc)
    assert cal_nc.stratum_params[0].a == 1.0 and cal_nc.stratum_params[0].b == 0.0

    # M6: zero-weight stratum omitted from stratum_params (uses global fallback); strict (0, 1).
    s_zw = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    w_zw = np.array([1.0] * 100 + [0.0] * 100, dtype=np.float64)
    cal_zw = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_c, y_c, strata=s_zw, weights=w_zw)
    assert 1 not in cal_zw.stratum_params
    p_ext = cal_zw.predict_proba(np.array([0.0, 1.0]), strata=np.array([1, 1]))
    assert bool(np.all((p_ext > 0.0) & (p_ext < 1.0)))

    # m1-m4: empty val_data rejected; internal val_frac=0.2 fits QLLO strictly on tr_idx only.
    with pytest.raises(ValueError):
        StratumQlloMcgradCalibrator(use_mcgrad=True).fit(p_c, y_c, val_data=([], [], None, None))
    cal_v = StratumQlloMcgradCalibrator(use_mcgrad=True, max_trees=3, val_frac=0.2, seed=7).fit(
        p_c, y_c
    )
    vi = np.random.default_rng(7).permutation(200)[:40]
    tr_m = np.ones(200, dtype=bool)
    tr_m[vi] = False
    cal_tr_only = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_c[tr_m], y_c[tr_m])
    assert math.isclose(cal_v.stratum_params[0].a, cal_tr_only.stratum_params[0].a, rel_tol=1e-13)
    assert math.isclose(cal_v.stratum_params[0].b, cal_tr_only.stratum_params[0].b, rel_tol=1e-13)


def test_dyadic_c6_huge_budgets_and_m5_bool_longdouble_rejections() -> None:
    """C6/M5 regressions: 2**62+7 / 2**63-1 exact sums, 1e308 masses, bool & longdouble guards."""
    for b in (2**62 + 7, 2**63 - 1, 2**62):
        c = dyadic_stratum_allocation([1.0e308, 1.5e308, 1.2e308, 1.0e307], total_budget=b)
        assert sum(int(x) for x in c) == b
        assert bool(np.all(c >= 1))
    iw = dyadic_stratum_importance_weights(
        [1.0e308, 1.0e308], np.array([2**62, 2**62], dtype=np.int64)
    )
    np.testing.assert_allclose(iw, [1.0, 1.0], rtol=1.0e-14)

    with pytest.raises(TypeError):
        dyadic_stratum_allocation([0.5, 0.5], 4.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dyadic_stratum_allocation([0.5, 0.5], True)
    with pytest.raises(TypeError):
        dyadic_stratum_importance_weights([0.5, 0.5], [True, False])
    with pytest.raises(TypeError):
        singular_clip_2d([[1.0, True], [0.0, 1.0]], c_max=2.0)
    with pytest.raises(TypeError):
        singular_clip_2d(np.eye(2), c_max=True)
    with pytest.raises(TypeError):
        shifted_power_bregman_loss([0.0], [0.5], alpha=True)
    with pytest.raises(TypeError):
        snr_weighted_kuiper_mce([0.0, 1.0], [0.5, True])
    with pytest.raises(TypeError):
        StratumQlloMcgradCalibrator(max_trees=True)
    with pytest.raises(TypeError):
        StratumQlloMcgradCalibrator().fit([0.2, 0.3], [0.0, 1.0], X=[1.0, True])
    with pytest.raises(ValueError):
        singular_clip_2d(np.array([[np.longdouble("1e400"), 0.0], [0.0, 1.0]]))
