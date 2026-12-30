"""Unit tests for Report #8 §§2.1, 2.5 & 2.8 ESS ceiling probe & 2-bank bias diagnostics."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.legacy.s7_envelope_ceiling_probe import (  # noqa: E402
    _safe_sd,
    _safe_se,
    evaluate_multi_event_suffix_witness_np,
    evaluate_suffix_witness_lower_bound_np,
    fit_optimal_partition_weights_np,
    optimal_partition_weights_from_probs_np,
    within_root_logz_gauge_invariant_diag_np,
)


def _exact_snis_expectation_4state(
    q_probs: np.ndarray, w_vals: np.ndarray, f_vals: np.ndarray, bank_n: int
) -> float:
    """Exact multinomial expectation E_q[T_SNIS] for 4 states and bank size N."""
    fact = [math.factorial(k) for k in range(bank_n + 1)]
    fn, total, prob_sum = float(fact[bank_n]), 0.0, 0.0
    for c0 in range(bank_n + 1):
        p0 = q_probs[0] ** c0
        for c1 in range(bank_n - c0 + 1):
            p01 = p0 * (q_probs[1] ** c1)
            for c2 in range(bank_n - c0 - c1 + 1):
                c3 = bank_n - c0 - c1 - c2
                pmf = (fn / (fact[c0] * fact[c1] * fact[c2] * fact[c3])) * p01
                pmf *= (q_probs[2] ** c2) * (q_probs[3] ** c3)
                z_hat = c0 * w_vals[0] + c1 * w_vals[1] + c2 * w_vals[2] + c3 * w_vals[3]
                f_hat = (
                    c0 * w_vals[0] * f_vals[0]
                    + c1 * w_vals[1] * f_vals[1]
                    + c2 * w_vals[2] * f_vals[2]
                    + c3 * w_vals[3] * f_vals[3]
                )
                total += pmf * (f_hat / z_hat)
                prob_sum += pmf
    assert math.isclose(prob_sum, 1.0, abs_tol=1.0e-12)
    return total


def test_suffix_witness_exact_rejection_on_mismatched_suffix_and_feasible_prefix() -> None:
    """Verify exact envelope rejection, feasible prefix pass, and multi-event tightening."""
    rng = np.random.default_rng(12108)
    n_samples = 4000
    p_x = np.array([0.25, 0.30, 0.25, 0.20], dtype=np.float64)

    # Model A: suffix proposal r(E_3 | X) misses true rare suffix event E_3 by exact 8x.
    p_y_a = np.array(
        [
            [0.24, 0.22, 0.22, 0.32],
            [0.26, 0.20, 0.18, 0.36],
            [0.30, 0.22, 0.20, 0.28],
            [0.22, 0.24, 0.22, 0.32],
        ],
        dtype=np.float64,
    )
    r_y_a = np.array(
        [
            [0.54, 0.26, 0.16, 0.040],
            [0.535, 0.24, 0.18, 0.045],
            [0.565, 0.25, 0.15, 0.035],
            [0.52, 0.28, 0.16, 0.040],
        ],
        dtype=np.float64,
    )
    assert np.allclose(p_y_a[:, 3] / r_y_a[:, 3], 8.0, atol=1.0e-12)
    true_e_sqrt_a = float(np.dot(p_x, np.sqrt(np.sum((p_y_a * p_y_a) / r_y_a, axis=1))))
    assert true_e_sqrt_a > 1.5

    x_a = rng.choice(4, size=n_samples, p=p_x)
    y_a = (rng.random(n_samples)[:, None] > np.cumsum(p_y_a[x_a], axis=1)).sum(axis=1)
    ev_a, r_a = np.eye(4, dtype=np.float64)[y_a], r_y_a[x_a]

    res_a = evaluate_suffix_witness_lower_bound_np(
        ev_a[:, 3], r_a[:, 3], target_ess=120.0, k_prop=192
    )
    assert math.isclose(res_a.threshold, math.sqrt(192.0 / 120.0), abs_tol=1.0e-14)
    assert res_a.verdict == "SUFFIX_REJECTS_PREFIX_ONLY"
    assert res_a.lb_ci95_lo > res_a.threshold and res_a.lb_mean <= true_e_sqrt_a
    assert res_a.ess_max_ci95_hi < 120.0
    assert math.isclose(res_a.max_cond_second_moment, 1.0, abs_tol=1.0e-14)

    # Multi-event partition witness strictly tightens every single-event witness on Model A.
    single_lbs = [
        evaluate_suffix_witness_lower_bound_np(ev_a[:, m], r_a[:, m]).lb_mean for m in range(4)
    ]
    c_opt_a = optimal_partition_weights_from_probs_np(p_y_a[x_a], r_a)
    res_m_opt = evaluate_multi_event_suffix_witness_np(ev_a, r_a, weights_c=c_opt_a)
    res_m_cv = evaluate_multi_event_suffix_witness_np(ev_a, r_a)
    assert res_m_opt.verdict == "SUFFIX_REJECTS_PREFIX_ONLY"
    assert res_m_cv.verdict == "SUFFIX_REJECTS_PREFIX_ONLY"
    assert res_m_opt.max_cond_second_moment <= 1.0 + 1.0e-12
    assert res_m_cv.max_cond_second_moment <= 1.0 + 1.0e-12
    assert res_m_opt.lb_mean > max(single_lbs) + 0.05 and res_m_cv.lb_mean > max(single_lbs) + 0.05
    assert abs(res_m_opt.lb_mean - true_e_sqrt_a) < 3.0 * res_m_opt.lb_se
    assert res_m_cv.lb_mean <= true_e_sqrt_a + 3.0 * res_m_cv.lb_se

    c_pilot = fit_optimal_partition_weights_np(ev_a[:1000], r_a[:1000])
    assert math.isclose(float(np.sum(c_pilot * c_pilot)), 1.0, abs_tol=1.0e-14)
    res_m_pilot = evaluate_multi_event_suffix_witness_np(ev_a[1000:], r_a[1000:], weights_c=c_pilot)
    assert res_m_pilot.lb_mean > max(single_lbs) + 0.05

    res_warn = evaluate_suffix_witness_lower_bound_np(
        np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0]), np.full(10, 0.05)
    )
    assert res_warn.lb_mean > res_warn.threshold >= res_warn.lb_ci95_lo
    assert res_warn.verdict == "SUFFIX_WARNING"

    # Model B: well-matched suffix (D_X ~ 0.08-0.12) -> INCONCLUSIVE_PREFIX_VIABLE.
    p_y_b = np.array(
        [
            [0.40, 0.30, 0.20, 0.10],
            [0.35, 0.32, 0.21, 0.12],
            [0.38, 0.28, 0.22, 0.12],
            [0.42, 0.28, 0.19, 0.11],
        ],
        dtype=np.float64,
    )
    r_y_b = np.array(
        [
            [0.28, 0.38, 0.26, 0.08],
            [0.24, 0.40, 0.27, 0.09],
            [0.26, 0.36, 0.29, 0.09],
            [0.29, 0.37, 0.26, 0.08],
        ],
        dtype=np.float64,
    )
    d_b = np.sum((p_y_b * p_y_b) / r_y_b, axis=1) - 1.0
    assert bool(np.all((d_b > 0.07) & (d_b < 0.14)))
    true_e_sqrt_b = float(np.dot(p_x, np.sqrt(1.0 + d_b)))
    assert true_e_sqrt_b < math.sqrt(192.0 / 120.0)

    x_b = rng.choice(4, size=n_samples, p=p_x)
    y_b = (rng.random(n_samples)[:, None] > np.cumsum(p_y_b[x_b], axis=1)).sum(axis=1)
    ev_b, r_b = np.eye(4, dtype=np.float64)[y_b], r_y_b[x_b]
    res_b_single = evaluate_suffix_witness_lower_bound_np(ev_b[:, 3], r_b[:, 3])
    res_b_multi = evaluate_multi_event_suffix_witness_np(
        ev_b, r_b, weights_c=optimal_partition_weights_from_probs_np(p_y_b[x_b], r_b)
    )
    assert res_b_single.verdict == "INCONCLUSIVE_PREFIX_VIABLE"
    assert res_b_multi.verdict == "INCONCLUSIVE_PREFIX_VIABLE" and res_b_multi.ess_max > 120.0
    assert abs(res_b_multi.lb_mean - true_e_sqrt_b) < 3.0 * res_b_multi.lb_se


def test_within_root_logz_strict_gauge_invariance() -> None:
    """Verify <1e-13 gauge invariance under Uniform(-500, +500) root offsets."""
    rng = np.random.default_rng(12109)
    g_roots, n_worlds = 256, 64
    log_w_a = rng.normal(0.0, 0.85, size=(g_roots, n_worlds))
    log_w_b = rng.normal(0.0, 0.85, size=(g_roots, n_worlds))
    f_a = rng.normal(0.2, 1.3, size=(g_roots, n_worlds))
    f_b = rng.normal(0.2, 1.3, size=(g_roots, n_worlds))
    log_pilot_z = rng.normal(0.0, 0.4, size=g_roots)

    base = within_root_logz_gauge_invariant_diag_np(
        log_w_a, log_w_b, f_a, f_b, log_pilot_z=log_pilot_z
    )
    gauge = rng.uniform(-500.0, 500.0, size=g_roots)
    shifted = within_root_logz_gauge_invariant_diag_np(
        log_w_a + gauge[:, None],
        log_w_b + gauge[:, None],
        f_a,
        f_b,
        log_pilot_z=log_pilot_z + gauge,
    )
    assert base.pooled_logz_sd < 2.0 and shifted.pooled_logz_sd > 250.0
    assert abs(shifted.within_root_logz_sd - base.within_root_logz_sd) < 1.0e-13
    assert abs(shifted.rel_z_cv - base.rel_z_cv) < 1.0e-13
    assert abs(shifted.bias_hat_mean - base.bias_hat_mean) < 1.0e-13
    assert abs(shifted.bias_hat_se - base.bias_hat_se) < 1.0e-13
    assert float(np.max(np.abs(shifted.bias_hat_g - base.bias_hat_g))) < 1.0e-13
    assert shifted.u_pilot_mean is not None and base.u_pilot_mean is not None
    assert abs(shifted.u_pilot_mean - base.u_pilot_mean) < 1.0e-13

    est_a = base.t_a + rng.normal(0.15, 0.05, size=g_roots)
    est_b = base.t_b + rng.normal(0.15, 0.05, size=g_roots)
    base_ep = within_root_logz_gauge_invariant_diag_np(
        log_w_a, log_w_b, f_a, f_b, est_a=est_a, est_b=est_b, log_pilot_z=log_pilot_z
    )
    shifted_ep = within_root_logz_gauge_invariant_diag_np(
        log_w_a + gauge[:, None],
        log_w_b + gauge[:, None],
        f_a,
        f_b,
        est_a=est_a,
        est_b=est_b,
        log_pilot_z=log_pilot_z + gauge,
    )
    assert abs(shifted_ep.within_root_logz_sd - base_ep.within_root_logz_sd) < 1.0e-13
    assert abs(shifted_ep.rel_z_cv - base_ep.rel_z_cv) < 1.0e-13
    assert abs(shifted_ep.bias_hat_mean - base_ep.bias_hat_mean) < 1.0e-13
    assert shifted_ep.u_pilot_mean is not None and base_ep.u_pilot_mean is not None
    assert abs(shifted_ep.u_pilot_mean - base_ep.u_pilot_mean) < 1.0e-13


def test_two_bank_unbiased_bias_recovers_true_snis_bias_and_ep_bias() -> None:
    """Over 5,000 MC trials, recover exact analytical SNIS bias and synthetic EP shift."""
    rng = np.random.default_rng(12110)
    q_probs = np.array([0.60, 0.25, 0.11, 0.04], dtype=np.float64)
    p_true = np.array([0.08, 0.17, 0.30, 0.45], dtype=np.float64)
    z_true, n_trials, bank_n = 3.25, 5000, 8
    w_table = (z_true * p_true) / q_probs
    log_w_table = np.log(w_table)
    f_table = np.array([0.0, 0.5, 1.8, 4.5], dtype=np.float64)

    true_snis_bias = _exact_snis_expectation_4state(q_probs, w_table, f_table, bank_n) - float(
        np.dot(p_true, f_table)
    )
    assert true_snis_bias < -0.35

    idx_a, idx_b = (
        rng.choice(4, (n_trials, bank_n), p=q_probs),
        rng.choice(4, (n_trials, bank_n), p=q_probs),
    )
    lwa, lwb, fa, fb = log_w_table[idx_a], log_w_table[idx_b], f_table[idx_a], f_table[idx_b]
    pilot_z = np.full(n_trials, z_true, dtype=np.float64)

    diag = within_root_logz_gauge_invariant_diag_np(lwa, lwb, fa, fb, pilot_z=pilot_z)
    z_a_lin, z_b_lin = np.mean(np.exp(lwa), axis=1), np.mean(np.exp(lwb), axis=1)
    expected_u = -0.5 * (z_a_lin - z_b_lin) * (diag.t_a - diag.t_b)
    assert float(np.max(np.abs(diag.u_g - expected_u))) < 1.0e-11
    assert (
        float(np.max(np.abs(diag.bias_hat_g - expected_u / (0.5 * (z_a_lin + z_b_lin))))) < 1.0e-12
    )

    est_bias, est_se = diag.u_mean / z_true, diag.u_se / z_true
    assert abs(est_bias - true_snis_bias) < 3.0 * est_se
    assert diag.u_pilot_mean is not None and diag.u_pilot_se is not None
    assert math.isclose(diag.u_pilot_mean, est_bias, rel_tol=1.0e-12, abs_tol=1.0e-12)
    assert abs(diag.u_pilot_mean - true_snis_bias) < 3.0 * diag.u_pilot_se
    assert diag.bias_hat_mean < 0.0 and diag.bias_hat_z < -5.0
    assert diag.paired_sign_pos_frac < 0.45 and diag.paired_sign_z < -5.0

    ep_shift = 0.65
    diag_ep = within_root_logz_gauge_invariant_diag_np(
        lwa, lwb, fa, fb, est_a=diag.t_a + ep_shift, est_b=diag.t_b + ep_shift, pilot_z=pilot_z
    )
    ep_est, ep_se = diag_ep.u_mean / z_true, diag_ep.u_se / z_true
    assert abs(ep_est - (true_snis_bias + ep_shift)) < 3.0 * ep_se
    assert diag_ep.u_pilot_mean is not None
    assert math.isclose(diag_ep.u_pilot_mean, ep_est, rel_tol=1.0e-12, abs_tol=1.0e-12)
    assert float(np.max(np.abs((diag_ep.bias_hat_g - diag.bias_hat_g) - ep_shift))) < 1.0e-12


def test_fail_closed_validation_and_dead_world_neg_inf_handling() -> None:
    """Verify partial -inf dead-world handling and fail-closed ValueError/TypeError checks."""
    lwa = np.array(
        [
            [0.5, -np.inf, 1.2, -0.3, -np.inf],
            [-1.0, 0.2, -np.inf, 0.8, 0.1],
            [0.0, -np.inf, -np.inf, -np.inf, 0.4],
        ],
        dtype=np.float64,
    )
    lwb = np.array(
        [
            [-np.inf, 0.9, 0.1, -0.4, 0.7],
            [0.3, -np.inf, -0.2, 0.5, -np.inf],
            [-0.5, 0.2, -np.inf, 0.6, -np.inf],
        ],
        dtype=np.float64,
    )
    fa = np.array(
        [
            [1.0, 999.0, 2.5, -0.5, -888.0],
            [0.4, 1.1, 777.0, 2.0, 0.3],
            [3.0, -555.0, 666.0, 444.0, 1.5],
        ],
        dtype=np.float64,
    )
    fb = np.array(
        [
            [1234.0, 1.5, 0.2, 0.8, 2.1],
            [0.9, -4321.0, 0.5, 1.7, 987.0],
            [0.6, 1.2, 555.0, 2.4, -333.0],
        ],
        dtype=np.float64,
    )
    d_dead = within_root_logz_gauge_invariant_diag_np(lwa, lwb, fa, fb)

    wa_lin = np.where(np.isfinite(lwa), np.exp(lwa), 0.0)
    wb_lin = np.where(np.isfinite(lwb), np.exp(lwb), 0.0)
    assert np.allclose(d_dead.log_z_a, np.log(np.mean(wa_lin, axis=1)), atol=1.0e-13)
    assert np.allclose(d_dead.log_z_b, np.log(np.mean(wb_lin, axis=1)), atol=1.0e-13)
    assert np.allclose(
        d_dead.t_a, np.sum(wa_lin * fa, axis=1) / np.sum(wa_lin, axis=1), atol=1.0e-13
    )
    assert np.allclose(
        d_dead.t_b, np.sum(wb_lin * fb, axis=1) / np.sum(wb_lin, axis=1), atol=1.0e-13
    )
    assert math.isclose(d_dead.alive_frac_a, 9.0 / 15.0, abs_tol=1.0e-15)
    assert math.isclose(d_dead.alive_frac_b, 10.0 / 15.0, abs_tol=1.0e-15)

    d_alt = within_root_logz_gauge_invariant_diag_np(
        lwa, lwb, np.where(np.isfinite(lwa), fa, -1.0e6), np.where(np.isfinite(lwb), fb, 1.0e6)
    )
    assert np.array_equal(d_dead.t_a, d_alt.t_a) and np.array_equal(
        d_dead.bias_hat_g, d_alt.bias_hat_g
    )
    g_shift = np.array([-320.0, 410.0, 125.0], dtype=np.float64)[:, None]
    d_sh = within_root_logz_gauge_invariant_diag_np(lwa + g_shift, lwb + g_shift, fa, fb)
    assert abs(d_sh.within_root_logz_sd - d_dead.within_root_logz_sd) < 1.0e-13
    assert float(np.max(np.abs(d_sh.bias_hat_g - d_dead.bias_hat_g))) < 1.0e-13

    for ev_bad, r_bad in (
        (np.array([0, 1]), np.array([0.0, 0.5])),
        (np.array([0, 1]), np.array([-0.1, 0.5])),
        (np.array([0, 1]), np.array([0.5, 1.1])),
        (np.array([0, 1]), np.array([np.nan, 0.5])),
        (np.array([0.0, 0.5]), np.array([0.2, 0.5])),
        (np.array([0, 2]), np.array([0.2, 0.5])),
        (np.array([0, 1, 0]), np.array([0.2, 0.5])),
        (np.array([1]), np.array([0.5])),
    ):
        with pytest.raises(ValueError):
            evaluate_suffix_witness_lower_bound_np(ev_bad, r_bad)
    for bad_eps in (0.0, -1.0e-12, 1.5):
        with pytest.raises(ValueError):
            evaluate_suffix_witness_lower_bound_np(
                np.array([0, 1]), np.array([0.2, 0.5]), eps_floor=bad_eps
            )
    with pytest.raises(ValueError):
        evaluate_suffix_witness_lower_bound_np(
            np.array([0, 1]), np.array([0.2, 0.5]), target_ess=200.0
        )

    r_ok = np.array([[0.4, 0.4], [0.5, 0.3]], dtype=np.float64)
    with pytest.raises(ValueError):
        evaluate_multi_event_suffix_witness_np(np.array([[1, 1], [0, 1]]), r_ok)
    with pytest.raises(ValueError):
        evaluate_multi_event_suffix_witness_np(
            np.array([[1, 0], [0, 1]]), np.array([[0.7, 0.5], [0.4, 0.4]])
        )
    with pytest.raises(ValueError):
        evaluate_multi_event_suffix_witness_np(
            np.array([[1, 0], [0, 1]]), r_ok, weights_c=np.array([0.9, 0.9])
        )
    for n_small in (0, 1):
        with pytest.raises(ValueError):
            evaluate_multi_event_suffix_witness_np(
                np.zeros((n_small, 2)), np.full((n_small, 2), 0.4)
            )

    for bad_lwa in (
        np.where(np.arange(3)[:, None] == 1, -np.inf, lwa),
        np.where((np.arange(3)[:, None] == 0) & (np.arange(5)[None, :] == 0), np.inf, lwa),
        np.where((np.arange(3)[:, None] == 0) & (np.arange(5)[None, :] == 0), np.nan, lwa),
    ):
        with pytest.raises(ValueError):
            within_root_logz_gauge_invariant_diag_np(bad_lwa, lwb, fa, fb)
    fa_nan = fa.copy()
    fa_nan[0, 1] = np.nan
    with pytest.raises(ValueError):
        within_root_logz_gauge_invariant_diag_np(lwa, lwb, fa_nan, fb)
    with pytest.raises(ValueError):
        within_root_logz_gauge_invariant_diag_np(lwa[0], lwb[0], fa[0], fb[0])
    with pytest.raises(ValueError):
        within_root_logz_gauge_invariant_diag_np(lwa, lwb[:2], fa, fb[:2])
    with pytest.raises(ValueError):
        within_root_logz_gauge_invariant_diag_np(lwa, lwb[:, :4], fa, fb[:, :4])
    with pytest.raises(ValueError):
        within_root_logz_gauge_invariant_diag_np(
            lwa, lwb, fa, fb, pilot_z=np.array([1.0, 0.0, 2.0])
        )
    with pytest.raises(ValueError):
        within_root_logz_gauge_invariant_diag_np(
            lwa, lwb, fa, fb, pilot_z=np.ones(3), log_pilot_z=np.zeros(3)
        )
    # Complex scalar and array inputs fail closed with TypeError (no silent ComplexWarning).
    with pytest.raises(TypeError):
        evaluate_suffix_witness_lower_bound_np(
            np.array([0, 1]),
            np.array([0.2, 0.5]),
            eps_floor=cast(float, np.complex128(0.1 + 0.0j)),
        )
    with pytest.raises(TypeError):
        evaluate_suffix_witness_lower_bound_np(np.array([0, 1]), np.array([0.2 + 0.1j, 0.5 + 0.0j]))
    with pytest.raises(TypeError):
        within_root_logz_gauge_invariant_diag_np(lwa + 0.0j, lwb, fa, fb)
    with pytest.raises(TypeError):
        within_root_logz_gauge_invariant_diag_np(lwa, lwb, fa + 1.0j, fb)


def test_extreme_fp64_regimes_and_audit_regressions() -> None:
    """Regression suite for P0-1, P1-2, P1-3, P1-4, P2-5, P2-6 & P2-7 audit edge cases."""
    # P0-1: m_ab = 800 with zero bias_hat_g -> exact u_g = 0.0 (no inf*0 NaN); log_z - log_pz = 800.
    lwa_hi = np.array([[800.0, 800.0], [800.0, 800.0]], dtype=np.float64)
    f_same = np.array([[1.5, 1.5], [2.0, 2.0]], dtype=np.float64)
    d_zero = within_root_logz_gauge_invariant_diag_np(
        lwa_hi, lwa_hi, f_same, f_same, log_pilot_z=np.zeros(2)
    )
    assert np.array_equal(d_zero.u_g, np.zeros(2)) and d_zero.u_mean == 0.0 and d_zero.u_se == 0.0
    assert d_zero.u_pilot_g is not None and np.array_equal(d_zero.u_pilot_g, np.zeros(2))
    assert d_zero.u_pilot_mean == 0.0 and d_zero.u_pilot_se == 0.0

    # P0-1: opposite-sign overflow in u_g -> u_mean = NaN (no inf - inf warning).
    d_ovf = within_root_logz_gauge_invariant_diag_np(
        np.array([[800.0, 800.0], [800.0, 800.0]]),
        np.array([[799.0, 799.0], [799.0, 799.0]]),
        np.array([[1.0, 1.0], [-1.0, -1.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0]]),
        log_pilot_z=np.zeros(2),
    )
    assert math.isinf(d_ovf.u_g[0]) and math.isinf(d_ovf.u_g[1]) and d_ovf.u_g[0] == -d_ovf.u_g[1]
    assert math.isnan(d_ovf.u_mean) and math.isnan(d_ovf.u_se)
    assert d_ovf.u_pilot_mean is not None and math.isnan(d_ovf.u_pilot_mean)

    # P1-2: fa = 1e308, gauge = +/-1e300, delta_logz = 1e200, NaN bias_hat_z guard (no -inf!).
    d_big_f = within_root_logz_gauge_invariant_diag_np(
        np.zeros((2, 4)),
        np.array([[0.0, 0.0, 0.0, 0.0], [0.2, 0.2, 0.2, 0.2]]),
        np.full((2, 4), 1.0e308),
        np.array([[1.0e308] * 4, [-1.0e308] * 4]),
    )
    assert np.allclose(d_big_f.t_a, 1.0e308) and math.isfinite(d_big_f.bias_hat_g[0])
    assert d_big_f.bias_hat_g[0] == 0.0 and math.isfinite(d_big_f.bias_hat_g[1])
    assert math.isfinite(d_big_f.bias_hat_mean) and math.isfinite(d_big_f.bias_hat_se)

    d_nan_z = within_root_logz_gauge_invariant_diag_np(
        np.array([[20.0, 20.0], [20.0, 20.0]]),
        np.array([[0.0, 0.0], [0.0, 0.0]]),
        np.full((2, 2), 1.0e308),
        np.full((2, 2), -1.0e308),
    )
    assert math.isnan(d_nan_z.bias_hat_mean) and math.isnan(d_nan_z.bias_hat_z)

    d_g300 = within_root_logz_gauge_invariant_diag_np(
        np.array([[1.0e300, 1.0e300], [-1.0e300, -1.0e300]]),
        np.array([[1.0e300, 1.0e300], [-1.0e300, -1.0e300]]),
        np.ones((2, 2)),
        np.ones((2, 2)),
    )
    assert math.isfinite(d_g300.pooled_logz_sd) and d_g300.pooled_logz_sd > 1.0e300
    assert d_g300.within_root_logz_sd == 0.0 and d_g300.rel_z_cv == 0.0

    d_d200 = within_root_logz_gauge_invariant_diag_np(
        np.array([[1.0e200, 1.0e200], [1.0e200, 1.0e200]]),
        np.zeros((2, 2)),
        np.ones((2, 2)),
        np.zeros((2, 2)),
    )
    assert math.isclose(d_d200.within_root_logz_sd, 1.0e200 / math.sqrt(2.0), rel_tol=1.0e-14)
    assert math.isinf(d_d200.rel_z_cv)

    # P2-5: within_var = 1000 -> rel_z_cv = exp(500) finite and exact (not inf!).
    dv = math.sqrt(2000.0)
    d_v1000 = within_root_logz_gauge_invariant_diag_np(
        np.array([[dv, dv], [dv, dv]]), np.zeros((2, 2)), np.ones((2, 2)), np.ones((2, 2))
    )
    assert math.isclose(d_v1000.rel_z_cv, math.exp(500.0), rel_tol=1.0e-12)

    # G == 1 and N == 1 edge cases.
    d_g1n1 = within_root_logz_gauge_invariant_diag_np(
        np.array([[1.2]]), np.array([[0.4]]), np.array([[2.5]]), np.array([[1.0]])
    )
    assert d_g1n1.n_roots == 1 and math.isnan(d_g1n1.bias_hat_se) and math.isnan(d_g1n1.bias_hat_z)
    assert math.isnan(d_g1n1.u_se) and math.isfinite(d_g1n1.within_root_logz_sd)

    # P1-3: r = 1e-312 -> _sq_safe gives inf & ess_max == 0.0; scale-invariant partition weights.
    res_tiny = evaluate_suffix_witness_lower_bound_np(
        np.array([1, 1, 1, 1, 0]), np.full(5, 1.0e-312), eps_floor=1.0e-312
    )
    assert math.isinf(res_tiny.min_one_plus_chi2) and res_tiny.ess_max == 0.0
    assert res_tiny.ess_max_ci95_hi == 0.0 and res_tiny.verdict == "SUFFIX_REJECTS_PREFIX_ONLY"

    w_under = optimal_partition_weights_from_probs_np(
        np.array([1.0e-200, 3.0e-200]), np.array([0.5, 0.5])
    )
    assert np.allclose(w_under, np.array([1.0, 3.0]) / math.sqrt(10.0), rtol=1.0e-14)
    w_over = optimal_partition_weights_from_probs_np(
        np.array([0.25, 0.75]), np.array([1.0e-312, 1.0e-312]), eps_floor=1.0e-312
    )
    assert np.allclose(w_over, np.array([1.0, 3.0]) / math.sqrt(10.0), rtol=1.0e-14)
    w_huge = fit_optimal_partition_weights_np(
        np.array([[1, 0], [0, 1], [0, 1], [0, 1]]), np.full((4, 2), 1.0e-312), eps_floor=1.0e-312
    )
    assert np.allclose(w_huge, np.array([1.0, 3.0]) / math.sqrt(10.0), rtol=1.0e-14)

    # P2-7: multi-event n in {2, 3} with all-zero fold cleanly falls back to uniform unit weights.
    r2 = evaluate_multi_event_suffix_witness_np(
        np.array([[0, 0], [1, 0]]), np.array([[0.4, 0.4], [0.4, 0.4]])
    )
    r3 = evaluate_multi_event_suffix_witness_np(
        np.array([[0, 0], [1, 0], [0, 0]]), np.full((3, 2), 0.4)
    )
    assert r2.n_samples == 2 and r3.n_samples == 3 and r2.max_cond_second_moment <= 1.0 + 1.0e-12
    assert math.isclose(
        r2.witness_values[1], (1.0 / math.sqrt(2.0)) / math.sqrt(0.4), rel_tol=1e-13
    )

    # Round-2 fuzz regressions: (1) DBL_MAX weighted mean with sum(pa) = 1 + 1 ULP,
    # (2) right-associative _safe_sd/_safe_se, (3) weights_c=[1e200, 0] ValueError (no overflow),
    # (4) _safe_rms returns inf on +/-1e308 delta_logz overflow & 10**400 raises ValueError.
    dbl_max = float(np.finfo(np.float64).max)
    lw_ulp = np.array([[0.0, -2.5, -5.0]], dtype=np.float64)
    u_ulp = np.exp(lw_ulp - np.max(lw_ulp))
    assert float(np.sum(u_ulp / np.sum(u_ulp))) > 1.0
    d_dbl = within_root_logz_gauge_invariant_diag_np(
        lw_ulp, lw_ulp, np.full_like(lw_ulp, dbl_max), np.full_like(lw_ulp, dbl_max)
    )
    assert math.isclose(d_dbl.t_a[0], dbl_max, rel_tol=1.0e-15) and d_dbl.bias_hat_g[0] == 0.0

    x3 = np.array([1.5e308, -1.5e308, -1.5e308], dtype=np.float64)
    assert math.isclose(_safe_sd(x3), math.sqrt(3.0) * 1.0e308, rel_tol=1.0e-14)
    assert math.isclose(_safe_se(x3), 1.0e308, rel_tol=1.0e-14)
    assert math.isclose(_safe_se(np.array([1.5e308, -1.5e308])), 1.5e308, rel_tol=1.0e-14)

    with pytest.raises(ValueError):
        evaluate_multi_event_suffix_witness_np(
            np.array([[1, 0], [0, 1]]),
            np.array([[0.4, 0.4], [0.5, 0.3]]),
            weights_c=np.array([1.0e200, 0.0]),
        )

    d_inf_rms = within_root_logz_gauge_invariant_diag_np(
        np.full((2, 2), 1.0e308), np.full((2, 2), -1.0e308), np.ones((2, 2)), np.zeros((2, 2))
    )
    assert math.isinf(d_inf_rms.within_root_logz_sd) and math.isinf(d_inf_rms.rel_z_cv)

    with pytest.raises(ValueError):
        evaluate_suffix_witness_lower_bound_np(
            np.array([0, 1]), np.array([0.2, 0.5]), target_ess=10**400
        )
    with pytest.raises(ValueError):
        evaluate_suffix_witness_lower_bound_np(
            np.array([0, 1]), np.array([0.2, 0.5]), k_prop=10**400
        )
    with pytest.raises(ValueError):
        evaluate_suffix_witness_lower_bound_np(
            np.array([0, 1]), np.array([0.2, 0.5]), eps_floor=10**400
        )
