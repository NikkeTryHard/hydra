"""Verification suite for Deep Report #8 primitives (Lean Theorems #181-#185)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.report8_primitives import (  # noqa: E402
    categorical_kl_flip_radius_np,
    profiled_chi2_replay_grad_np,
    retention_loss_upper_bound_np,
    s4_entry_vs_escape_decomp,
    single_switch_estimate_np,
    solo_active_learner_exposure,
    solve_optimal_switch_rho_np,
    solve_second_moment_waterfill_np,
    solve_table_mix_for_target_solo_mass,
    two_bank_unbiased_bias_diag_np,
)


def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 0.0
    if bool(np.any(q[mask] <= 0.0)):
        return math.inf
    return float(np.sum(p[mask] * (np.log(p[mask]) - np.log(q[mask]))))


def test_s4_entry_vs_escape_decomp_report8_numbers_and_large_scale() -> None:
    """Reproduce Report #8 §1.1 decompositions and verify large-scale tolerance."""
    eps_pooled = s4_entry_vs_escape_decomp(3108, 595 / 3108, 3263, 628 / 3263)
    assert math.isclose(eps_pooled.f0, 2513.0, abs_tol=1.0e-12)
    assert math.isclose(eps_pooled.f1, 2635.0, abs_tol=1.0e-12)
    assert math.isclose(eps_pooled.delta_f, 122.0, abs_tol=1.0e-12)
    assert math.isclose(eps_pooled.entry_effect, 125.25, abs_tol=0.01)
    assert math.isclose(eps_pooled.escape_effect, -3.25, abs_tol=0.01)
    assert eps_pooled.identity_abs_err <= 1.0e-12

    h711_pooled = s4_entry_vs_escape_decomp(3108, 595 / 3108, 3307, 602 / 3307)
    assert math.isclose(h711_pooled.entry_effect, 161.84, abs_tol=0.01)
    assert math.isclose(h711_pooled.escape_effect, 30.16, abs_tol=0.01)
    assert math.isclose(h711_pooled.entry_share, 0.843, abs_tol=0.001)

    eps_solo = s4_entry_vs_escape_decomp(768, 140 / 768, 805, 139 / 805)
    assert math.isclose(eps_solo.entry_effect, 30.43, abs_tol=0.01)
    assert math.isclose(eps_solo.escape_effect, 7.57, abs_tol=0.01)

    h711_solo = s4_entry_vs_escape_decomp(768, 140 / 768, 866, 156 / 866)
    assert math.isclose(h711_solo.entry_effect, 80.24, abs_tol=0.01)
    assert math.isclose(h711_solo.escape_effect, 1.76, abs_tol=0.01)
    assert math.isclose(h711_solo.entry_share, 0.979, abs_tol=0.001)

    # P1-6 regression: large counts n >= 1e5..1e9 do not false-fail tolerance.
    big = s4_entry_vs_escape_decomp(1.0e6, 0.1914, 1.2e6, 0.2137)
    assert math.isclose(big.entry_effect + big.escape_effect, big.delta_f, rel_tol=1.0e-14)
    huge = s4_entry_vs_escape_decomp(1.0e9, 0.18, 1.3e9, 0.22)
    assert math.isclose(huge.entry_effect + huge.escape_effect, huge.delta_f, rel_tol=1.0e-14)

    with pytest.raises(ValueError):
        s4_entry_vs_escape_decomp(-1.0, 0.2, 10.0, 0.2)
    with pytest.raises(ValueError):
        s4_entry_vs_escape_decomp(10.0, 1.2, 10.0, 0.2)


def test_solo_active_learner_exposure_and_mix_solver() -> None:
    """Verify Report #8 §1.4 Order-4 8.6% exposure, 13.2% mix, and exact 20-25% solver."""
    order4 = solo_active_learner_exposure(0.50, 1.0 / 6.0, 1.0 / 12.0, 0.25)
    assert math.isclose(order4, 3.0 / 35.0, abs_tol=1.0e-15)
    assert math.isclose(order4, 0.086, abs_tol=0.0005)
    proposed = solo_active_learner_exposure(0.50, 0.0, 0.15, 0.35)
    assert math.isclose(proposed, 7.0 / 53.0, abs_tol=1.0e-15)

    for target in (0.20, 0.225, 0.25):
        for p3, p2 in ((0.0, 0.0), (0.0, 0.15), (0.10, 0.10)):
            p4, p1 = solve_table_mix_for_target_solo_mass(target, p3=p3, p2=p2)
            assert p4 >= 0.0 and p1 >= 0.0
            assert math.isclose(p4 + p3 + p2 + p1, 1.0, abs_tol=1.0e-14)
            assert math.isclose(
                solo_active_learner_exposure(p4, p3, p2, p1), target, abs_tol=1.0e-14
            )

    with pytest.raises(ValueError):
        solo_active_learner_exposure(0.5, 0.2, 0.2, 0.2)
    with pytest.raises(ValueError):
        solve_table_mix_for_target_solo_mass(0.95, p3=0.2, p2=0.2)


def test_profiled_chi2_replay_grad_fd_cv_and_hostile_edge_cases() -> None:
    """Verify <1e-9 FD grads, zero-at-match CV, dead worlds, log_c_cv, and overflow guards."""
    rng = np.random.default_rng(183)
    k_states, n_samples = 6, 64
    theta = rng.normal(0.0, 0.5, size=k_states)
    log_gamma_all = rng.normal(0.0, 0.7, size=k_states)
    logits_r = rng.normal(0.0, 0.4, size=k_states)
    log_r_all = logits_r - np.log(np.sum(np.exp(logits_r)))
    idx = rng.choice(k_states, size=n_samples, p=np.exp(log_r_all))
    log_gamma, log_r, nu = log_gamma_all[idx], log_r_all[idx], 2.35

    def _eval(th: np.ndarray, nu_val: float, shift: float = 0.0):
        lse = float(np.max(th) + np.log(np.sum(np.exp(th - np.max(th)))))
        log_q_all = th - lse
        score = np.eye(k_states, dtype=np.float64)[idx] - np.exp(log_q_all)[None, :]
        return profiled_chi2_replay_grad_np(
            log_gamma + shift, log_r, log_q_all[idx], score, nu_val + 2.0 * shift
        )

    res = _eval(theta, nu)
    h = 1.0e-4

    def _fd4(fn) -> float:
        return (-fn(2.0 * h) + 8.0 * fn(h) - 8.0 * fn(-h) + fn(-2.0 * h)) / (12.0 * h)

    assert abs(res.g_nu - _fd4(lambda step: _eval(theta, nu + step).loss)) < 1.0e-9
    g_theta_fd = np.zeros_like(theta)
    for j in range(k_states):
        unit = np.zeros_like(theta)
        unit[j] = 1.0
        g_theta_fd[j] = _fd4(lambda step, u=unit: _eval(theta + step * u, nu).loss)
    assert float(np.max(np.abs(res.g_theta - g_theta_fd))) < 1.0e-9

    res_shifted = _eval(theta, nu, shift=500.0)
    assert math.isclose(res_shifted.loss - 1000.0, res.loss, rel_tol=1.0e-12, abs_tol=1.0e-11)
    assert float(np.max(np.abs(res_shifted.g_theta - res.g_theta))) < 1.0e-11
    res_opt = _eval(theta, res.nu_star)
    assert abs(res_opt.g_nu) < 1.0e-14 and abs(res_opt.loss - res.profiled_loss) < 1.0e-14

    # Exact zero-at-match CV (both c_cv and extreme-shift log_c_cv at +1e4).
    log_z = float(
        np.max(log_gamma_all) + np.log(np.sum(np.exp(log_gamma_all - np.max(log_gamma_all))))
    )
    log_p_all = log_gamma_all - log_z
    p_probs = np.exp(log_p_all)
    idx_on = rng.choice(k_states, size=128, p=p_probs)
    score_on = np.eye(k_states, dtype=np.float64)[idx_on] - p_probs[None, :]
    res_cv = profiled_chi2_replay_grad_np(
        log_gamma_all[idx_on],
        log_p_all[idx_on],
        log_p_all[idx_on],
        score_on,
        nu=2.0 * log_z,
        use_centered_cv=True,
        c_cv=math.exp(2.0 * log_z),
    )
    assert float(np.max(np.abs(res_cv.g_theta))) <= 1.0e-14
    res_cv_hi = profiled_chi2_replay_grad_np(
        log_gamma_all[idx_on] + 1.0e4,
        log_p_all[idx_on],
        log_p_all[idx_on],
        score_on,
        nu=2.0 * (log_z + 1.0e4),
        use_centered_cv=True,
        log_c_cv=2.0 * (log_z + 1.0e4),
    )
    assert float(np.max(np.abs(res_cv_hi.g_theta))) <= 1.0e-11

    # P0-7 / P1-3: partial -inf dead world keeps exact -c_cv * exp(-nu) / N * score_q[dead].
    lg_dead = np.array([0.0, -math.inf], dtype=np.float64)
    lq_2 = np.array([-math.log(2.0), -math.log(2.0)], dtype=np.float64)
    sc_2 = np.array([[1.0, -1.0], [-0.5, 2.0]], dtype=np.float64)
    res_dead = profiled_chi2_replay_grad_np(
        lg_dead, lq_2, lq_2, sc_2, nu=0.0, use_centered_cv=True, c_cv=3.0
    )
    # Sample 0: B0 = exp(0 + 2*log2) = 4, (4 - 3) = 1. Sample 1: B1 = 0, (0 - 3) = -3.
    expected_g_dead = -0.5 * (1.0 * sc_2[0] + (-3.0) * sc_2[1])
    assert np.allclose(res_dead.g_theta, expected_g_dead, atol=1.0e-14)

    # P1-1: absolute |log_r - log_q| <= 1e-9 rejects huge-magnitude 148x off-policy bypass.
    with pytest.raises(ValueError):
        profiled_chi2_replay_grad_np(
            np.array([0.0, 0.0]),
            np.array([-5.0e9, -5.0e9]),
            np.array([-5.0e9 + 5.0, -5.0e9 + 5.0]),
            sc_2,
            nu=0.0,
            use_centered_cv=True,
            c_cv=1.0,
        )

    # P0-7: max(log_b) - nu = 710 > 709 >= log_m_hat - nu stays finite; >709 raises ValueError.
    n_big = 64
    lg_spike = np.full(n_big, -10.0, dtype=np.float64)
    lg_spike[0] = 355.0  # log_b[0] = 710.0, log_m_hat = 710 - log(64) = 705.84 <= 709.
    lq_zero = np.zeros(n_big, dtype=np.float64)
    sc_big = np.ones((n_big, 2), dtype=np.float64)
    sc_big[0] = [0.25, -0.5]
    res_spike = profiled_chi2_replay_grad_np(lg_spike, lq_zero, lq_zero, sc_big, nu=0.0)
    assert bool(np.all(np.isfinite(res_spike.g_theta)))
    with pytest.raises(ValueError):
        profiled_chi2_replay_grad_np(lg_spike, lq_zero, lq_zero, sc_big, nu=-10.0)
    with pytest.raises(ValueError):
        profiled_chi2_replay_grad_np(np.array([-math.inf, -math.inf]), lq_2, lq_2, sc_2, nu=0.0)


def test_second_moment_waterfill_kkt_beats_naive_and_edge_cases() -> None:
    """Verify unconstrained/floor KKT vs 5,000 perturbations, q0/eps guards, and 1e-310 lam."""
    rng = np.random.default_rng(182)
    k = 16
    p = rng.dirichlet(np.ones(k))
    a_vec = (p * p) * (1.0 + rng.exponential(scale=2.5, size=k))

    unc = solve_second_moment_waterfill_np(a_vec)
    expected_m = float(np.sum(np.sqrt(a_vec)) ** 2)
    assert math.isclose(unc.m_min, expected_m, rel_tol=1.0e-14)
    assert math.isclose(unc.ess_ceiling_192, 192.0 / expected_m, rel_tol=1.0e-14)
    assert unc.sum_err <= 1.0e-14 and unc.n_clamped == 0

    raw_q0 = 1.0 / (a_vec + 1.0e-5)
    q0 = raw_q0 / float(np.sum(raw_q0))
    eps_floor = 0.15
    opt = solve_second_moment_waterfill_np(a_vec, q0=q0, eps_floor=eps_floor)
    assert opt.sum_err <= 1.0e-14 and opt.n_clamped >= 1
    assert bool(np.all(opt.q_star >= eps_floor * q0 - 1.0e-15))
    assert (
        float(np.max(np.abs(opt.q_star - np.maximum(eps_floor * q0, np.sqrt(a_vec / opt.lam)))))
        <= 1.0e-14
    )

    q_naive = (1.0 - eps_floor) * unc.q_star + eps_floor * q0
    assert opt.m_min < float(np.sum(a_vec / q_naive)) - 1.0e-6

    floor, slack = eps_floor * q0, 1.0 - eps_floor
    q_feas = floor[None, :] + slack * rng.dirichlet(np.full(k, 0.7), size=5000)
    assert float(np.min(np.sum(a_vec[None, :] / q_feas, axis=1))) >= opt.m_min - 1.0e-12

    # P0-3 & P2-5 regressions: q0=None with eps>0, eps_sum>=1, and tiny a_vec=1e-310 lam.
    with pytest.raises(ValueError):
        solve_second_moment_waterfill_np(a_vec, q0=None, eps_floor=0.05)
    with pytest.raises(ValueError):
        solve_second_moment_waterfill_np(
            np.array([1.0, 2.0]), q0=np.array([0.5, 0.5]), eps_floor=1.0 - 1.0e-17
        )
    tiny = solve_second_moment_waterfill_np(
        np.array([1.0e-310, 1.0e-310]), q0=np.array([0.8, 0.2]), eps_floor=0.1
    )
    assert tiny.sum_err <= 1.0e-14 and tiny.lam > 0.0 and math.isfinite(tiny.lam)
    assert math.isclose(tiny.lam, 4.0e-310, rel_tol=1.0e-6)


def test_two_bank_unbiased_bias_diag_mc_gauge_and_dead_worlds() -> None:
    """Verify MC unbiasedness, zero NaN under +1e4 gauge, dead worlds, and cross-bank scale."""
    rng = np.random.default_rng(208)
    q_probs = np.array([0.55, 0.28, 0.12, 0.05], dtype=np.float64)
    p_true = np.array([0.10, 0.20, 0.30, 0.40], dtype=np.float64)
    z_true = 2.75
    log_w_table = np.log((z_true * p_true) / q_probs)
    f_table = np.array([0.0, 0.4, 1.5, 4.0], dtype=np.float64)
    true_ef = float(np.sum(p_true * f_table))

    n_trials, bank_n = 5000, 12
    idx_a = rng.choice(len(q_probs), size=(n_trials, bank_n), p=q_probs)
    idx_b = rng.choice(len(q_probs), size=(n_trials, bank_n), p=q_probs)
    lwa, lwb, fa, fb = log_w_table[idx_a], log_w_table[idx_b], f_table[idx_a], f_table[idx_b]

    diag = two_bank_unbiased_bias_diag_np(lwa, fa, lwb, fb)
    assert (
        float(np.max(np.abs(diag.bias_proxy + 0.5 * (diag.z_a - diag.z_b) * (diag.t_a - diag.t_b))))
        <= 1.0e-12
    )

    idx_ref = rng.choice(len(q_probs), size=(20000, bank_n), p=q_probs)
    w_ref = np.exp(log_w_table[idx_ref])
    true_z_bias = z_true * (
        float(np.mean(np.sum(w_ref * f_table[idx_ref], axis=1) / np.sum(w_ref, axis=1))) - true_ef
    )
    est_se = float(np.std(diag.bias_proxy, ddof=1) / math.sqrt(n_trials))
    assert abs(float(np.mean(diag.bias_proxy)) - true_z_bias) < 3.0 * est_se

    diag_shift = two_bank_unbiased_bias_diag_np(
        lwa, fa, lwb, fb, est_a=diag.t_a + 0.35, est_b=diag.t_b + 0.35
    )
    shift_se = float(np.std(diag_shift.bias_proxy, ddof=1) / math.sqrt(n_trials))
    assert (
        abs(float(np.mean(diag_shift.bias_proxy)) - (true_z_bias + z_true * 0.35)) < 3.0 * shift_se
    )

    # P0-6 regression: zero NaNs in bias_proxy / f_a / f_b even under +1000..+1e4 gauge shifts.
    gauge = rng.uniform(500.0, 1.0e4, size=(n_trials, 1))
    diag_gauge = two_bank_unbiased_bias_diag_np(lwa + gauge, fa, lwb + gauge, fb)
    assert not bool(np.any(np.isnan(diag_gauge.bias_proxy)))
    assert not bool(np.any(np.isnan(diag_gauge.f_a)))
    assert not bool(np.any(np.isnan(diag_gauge.f_b)))
    assert (
        float(np.max(np.abs(diag_gauge.bias_proxy_normalized - diag.bias_proxy_normalized)))
        <= 1.0e-11
    )

    pilot = np.full((n_trials,), math.log(z_true), dtype=np.float64)
    diag_pilot = two_bank_unbiased_bias_diag_np(
        lwa + gauge, fa, lwb + gauge, fb, log_z_pilot=pilot + gauge[:, 0]
    )
    p_se = float(np.std(diag_pilot.bias_proxy_normalized, ddof=1) / math.sqrt(n_trials))
    assert (
        abs(float(np.mean(diag_pilot.bias_proxy_normalized)) - (true_z_bias / z_true)) < 3.0 * p_se
    )

    # P1-3 & P1-4 regressions: partial -inf dead worlds, cross-bank ma-mb=800, exp(800)*1e-200.
    d_dead = two_bank_unbiased_bias_diag_np(
        np.array([0.0, -math.inf]),
        np.array([2.0, 99.0]),
        np.array([0.0, 0.0]),
        np.array([1.0, 3.0]),
    )
    assert math.isclose(float(d_dead.z_a), 0.5, abs_tol=1.0e-15)
    assert math.isclose(float(d_dead.t_a), 2.0, abs_tol=1.0e-15)
    d_x = two_bank_unbiased_bias_diag_np(
        np.array([800.0, 800.0]),
        np.array([1.0e-200, 1.0e-200]),
        np.array([0.0, 0.0]),
        np.array([2.0, 4.0]),
    )
    assert math.isfinite(float(d_x.f_a)) and math.isclose(
        float(d_x.f_a), math.exp(800.0 - 200.0 * math.log(10.0)), rel_tol=1.0e-12
    )
    assert math.isclose(float(d_x.z_b), 1.0, abs_tol=1.0e-15) and math.isclose(
        float(d_x.f_b), 3.0, abs_tol=1.0e-15
    )
    with pytest.raises(ValueError):
        two_bank_unbiased_bias_diag_np(
            np.array([-math.inf, -math.inf]),
            np.array([1.0, 2.0]),
            np.array([0.0, 0.0]),
            np.array([1.0, 2.0]),
        )


def test_single_switch_ht_and_optimal_rho_edge_cases() -> None:
    """Verify MC unbiasedness, strict fork_mask typing, and extreme-scale water-filling."""
    rng = np.random.default_rng(184)
    n_trials, m_obs = 5000, 8
    y0_true = rng.normal(0.5, 1.0, size=m_obs)
    delta_true = np.array([0.0, 0.05, -0.35, 0.80, -1.40, 0.10, 2.10, -0.60], dtype=np.float64)
    y1_true = y0_true + delta_true
    rho_vec = np.array([0.0, 0.15, 0.40, 0.65, 1.0, 0.25, 0.90, 0.50], dtype=np.float64)

    fork_mask = rng.random((n_trials, m_obs)) < rho_vec[None, :]
    y0_b = np.broadcast_to(y0_true, (n_trials, m_obs))
    y1_full = np.broadcast_to(y1_true, (n_trials, m_obs))
    res_m = single_switch_estimate_np(
        y0_b, np.where(fork_mask, y1_full, np.nan), fork_mask, rho_vec[None, :]
    )
    res_f = single_switch_estimate_np(y0_b, y1_full, fork_mask, rho_vec[None, :])
    assert bool(np.all(np.isfinite(res_m.y_hat))) and np.array_equal(res_m.y_hat, res_f.y_hat)

    expected_cv = np.where(
        rho_vec > 0.0,
        ((1.0 - rho_vec) / np.where(rho_vec > 0.0, rho_vec, 1.0)) * (delta_true**2),
        0.0,
    )
    assert float(np.max(np.abs(res_f.cond_var[0] - expected_cv))) <= 1.0e-14
    est_means, est_ses = np.mean(res_m.y_hat, axis=0), np.sqrt(expected_cv / n_trials)
    for j in range(m_obs):
        assert abs(est_means[j] - y1_true[j]) <= (
            1.0e-12 if est_ses[j] == 0.0 else 3.5 * est_ses[j]
        )

    # P1-5 & P2-4 regressions: reject float/NaN and non-0/1 int fork_mask; accept 0/1 int.
    ok_int = single_switch_estimate_np(
        np.array([1.0, 2.0]), np.array([3.0, np.nan]), np.array([1, 0]), 0.5
    )
    assert np.allclose(ok_int.y_hat, [5.0, 2.0])
    with pytest.raises(ValueError):
        single_switch_estimate_np(
            np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([0.5, np.nan]), 0.5
        )
    with pytest.raises(ValueError):
        single_switch_estimate_np(np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([0, 2]), 0.5)

    s2_obs = np.array([0.0, 0.04, 0.25, 1.0, 9.0, 0.16, 16.0, 2.25], dtype=np.float64)
    cost_obs = np.array([1.0, 1.5, 1.0, 0.8, 1.2, 2.0, 1.0, 1.4], dtype=np.float64)
    p_obs = np.array([0.10, 0.15, 0.15, 0.12, 0.10, 0.18, 0.08, 0.12], dtype=np.float64)
    budget = 0.45
    rho_opt = solve_optimal_switch_rho_np(s2_obs, cost_obs, budget, p_obs=p_obs)
    cost_opt = float(np.sum(p_obs * cost_obs * rho_opt))
    assert cost_opt <= budget and abs(cost_opt - budget) <= 1.0e-13
    assert rho_opt[0] == 0.0 and bool(np.any(rho_opt == 1.0))

    pos = s2_obs > 0.0
    rho_unif = np.where(pos, budget / float(np.sum(p_obs[pos] * cost_obs[pos])), 0.0)
    var_opt = float(np.sum(p_obs[pos] * ((1.0 - rho_opt[pos]) / rho_opt[pos]) * s2_obs[pos]))
    assert (
        var_opt
        < float(np.sum(p_obs[pos] * ((1.0 - rho_unif[pos]) / rho_unif[pos]) * s2_obs[pos])) - 1.0e-3
    )

    # P0-4 & P0-5 regressions: 1e300/1e-20 non-overflow and budget within 1 ULP of max_cost.
    rho_ext = solve_optimal_switch_rho_np(
        np.array([1.0e300, 1.0e298]), np.array([1.0e-20, 1.0e-20]), 5.0e-21
    )
    assert bool(np.all(np.isfinite(rho_ext))) and float(np.sum(0.5 * 1.0e-20 * rho_ext)) <= 5.0e-21
    max_c = float(np.sum(p_obs[pos] * cost_obs[pos]))
    rho_edge = solve_optimal_switch_rho_np(s2_obs, cost_obs, max_c * (1.0 - 1.0e-15), p_obs=p_obs)
    assert float(np.sum(p_obs * cost_obs * rho_edge)) <= max_c * (1.0 - 1.0e-15)


def test_categorical_kl_flip_radius_and_retention_edge_cases() -> None:
    """Verify Report #8 numbers, 1,000-simplex guarantee, tiny p_b, K=1, and +inf KL."""
    r51 = categorical_kl_flip_radius_np(np.array([0.51, 0.49]))
    assert math.isclose(r51.kappa_f_min, 0.000200013335467, abs_tol=1.0e-12)
    r70 = categorical_kl_flip_radius_np(np.array([0.70, 0.30]))
    assert math.isclose(r70.kappa_f_min, 0.082282878505, abs_tol=1.0e-9)
    assert r70.kappa_f_min / r51.kappa_f_min > 400.0

    # P0-1, P0-2, P2-1, P2-2 regressions: K=1, unnorm [1-1e-10, 0], tiny p_b=1e-20 & 1e-35.
    r1 = categorical_kl_flip_radius_np(np.array([1.0]))
    assert (
        r1.argmax_idx == 0
        and r1.runner_up_idx == -1
        and math.isinf(r1.kappa_f_min)
        and math.isinf(r1.kappa_r_min)
    )
    r_unnorm = categorical_kl_flip_radius_np(np.array([1.0 - 1.0e-10, 0.0]))
    assert math.isinf(r_unnorm.kappa_r_min) and math.isclose(
        r_unnorm.kappa_f_min, math.log(2.0), abs_tol=1.0e-15
    )
    r_tiny20 = categorical_kl_flip_radius_np(np.array([1.0 - 1.0e-20, 1.0e-20]))
    assert math.isclose(r_tiny20.kappa_f_min, math.log(2.0), abs_tol=1.0e-14)
    r_tiny35 = categorical_kl_flip_radius_np(np.array([1.0, 1.0e-35]))
    assert math.isclose(r_tiny35.kappa_f_min, math.log(2.0), abs_tol=1.0e-14)
    assert math.isclose(r_tiny35.kappa_r_min, -math.log(2.0 * math.sqrt(1.0e-35)), rel_tol=1.0e-12)
    assert math.isclose(r_tiny35.kappa_r_min, 39.60209, abs_tol=1.0e-4)

    # Continuity across delta = 2e-2 Taylor boundary (< 3e-15).
    r_lo = categorical_kl_flip_radius_np(np.array([0.5 + 0.01 - 1.0e-12, 0.5 - 0.01 + 1.0e-12]))
    r_hi = categorical_kl_flip_radius_np(np.array([0.5 + 0.01 + 1.0e-12, 0.5 - 0.01 - 1.0e-12]))
    assert abs(r_hi.kappa_f_min - r_lo.kappa_f_min) < 3.0e-13

    rng = np.random.default_rng(185)
    vals, kl_f, rad_f, flipped_loss = [], [], [], 0.0
    for _ in range(1000):
        k = int(rng.integers(2, 8))
        p = rng.dirichlet(np.ones(k))
        rad = categorical_kl_flip_radius_np(p)
        a, b = rad.argmax_idx, rad.runner_up_idx
        q_mid = p.copy()
        q_mid[a] = q_mid[b] = 0.5 * (p[a] + p[b])
        assert math.isclose(_kl_div(p, q_mid), rad.kappa_f_min, rel_tol=1.0e-12, abs_tol=1.0e-14)
        z_r = 1.0 - p[a] - p[b] + 2.0 * math.sqrt(p[a] * p[b])
        q_geo = p / z_r
        q_geo[a] = q_geo[b] = math.sqrt(p[a] * p[b]) / z_r
        assert math.isclose(_kl_div(q_geo, p), rad.kappa_r_min, rel_tol=1.0e-12, abs_tol=1.0e-14)
        q = rng.dirichlet(np.maximum(0.2, 8.0 * p))
        d_f, d_r = _kl_div(p, q), _kl_div(q, p)
        if d_f < rad.kappa_f_min - 1.0e-12:
            assert int(np.argmax(q)) == a
        if d_r < rad.kappa_r_min - 1.0e-12:
            assert int(np.argmax(q)) == a
        v_i = float(rng.uniform(0.1, 2.0))
        vals.append(v_i)
        kl_f.append(d_f)
        rad_f.append(rad.kappa_f_min)
        if int(np.argmax(q)) != a:
            flipped_loss += v_i
    assert (
        flipped_loss
        <= retention_loss_upper_bound_np(np.asarray(vals), np.asarray(kl_f), np.asarray(rad_f))
        + 1.0e-12
    )

    # P2-3 regression: +inf KL, +inf/+inf -> 1.0, subnormal r=1e-320 emits zero RuntimeWarning.
    assert (
        retention_loss_upper_bound_np(
            np.array([2.5, 3.0, 4.0]),
            np.array([0.4, math.inf, math.inf]),
            np.array([math.inf, math.inf, 0.5]),
        )
        == 7.0
    )
    sub_b = retention_loss_upper_bound_np(
        np.array([2.0, 5.0]), np.array([1.0e-100, 1.0e-322]), np.array([1.0e-320, 1.0e-320])
    )
    assert math.isclose(sub_b, 2.0 + 5.0 * (1.0e-322 / 1.0e-320), rel_tol=1.0e-2)
    with pytest.raises(ValueError):
        retention_loss_upper_bound_np(np.array([1.0]), np.array([-math.inf]), np.array([1.0]))
    with pytest.raises(ValueError):
        retention_loss_upper_bound_np(np.array([1.0]), np.array([math.nan]), np.array([1.0]))
