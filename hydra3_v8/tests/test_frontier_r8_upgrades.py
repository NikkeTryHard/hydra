"""CPU verification suite for Wave-124C frontier upgrades to Deep Report #8."""

from __future__ import annotations

import ast
import decimal
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.frontier_r8_upgrades import (  # noqa: E402
    anchored_qre_interior_league_step_np,
    bisect_ess_beta_np,
    fit_am_ppi_alpha_np,
    offpolicy_loo_chi2_grad_np,
    run_robust_dr_single_switch_np,
    solve_active_solo_mix_np,
    solve_robust_geometric_neyman_rho_np,
)


def test_robust_dr_single_switch_unbiased_power_tuned_and_minimax_safe() -> None:
    """Verify exact DR-HT unbiasedness, AM-PPI + Neyman variance win, and geometric safety."""
    rng = np.random.default_rng(1251)
    k_w, dis_idx = 48, np.arange(0, 24, dtype=np.int64)
    dis_m = np.zeros(k_w, dtype=bool)
    dis_m[dis_idx] = True
    raw_w = np.exp(rng.normal(0.0, 1.35, size=k_w))
    w = raw_w / float(np.sum(raw_w))
    y0, fork_cost = rng.normal(0.0, 1.0, size=k_w), rng.uniform(0.8, 1.4, size=k_w)

    delta_true, delta_hat_good = np.zeros(k_w), np.full(k_w, 9.5)
    scale_sig = np.linspace(0.15, 3.2, dis_idx.size)
    delta_true[dis_idx] = rng.normal(0.0, scale_sig)
    delta_hat_good[dis_idx] = 0.80 * delta_true[dis_idx] + rng.normal(0.0, 0.16 * scale_sig)
    y1_true, q1_true = y0 + delta_true, float(np.dot(w, y0 + delta_true))

    def _run(y1_src, dh, pmse, *, alpha=1.0, gamma=0.15, seed=0):
        return run_robust_dr_single_switch_np(
            y0,
            y1_src,
            dh,
            dis_m,
            pmse,
            fork_cost,
            alpha=alpha,
            budget_frac=0.18,
            gamma_robust=gamma,
            world_weights=w,
            seed=seed,
        )

    # 1. Exact conditional unbiasedness over 4,000 MC trials even with horribly biased delta_hat.
    dh_bad = np.where(dis_m, -1.8 * delta_true + 6.5, -12.0)
    pm_bad = np.where(dis_m, (delta_true - dh_bad) ** 2 + 0.5, 0.0)
    rho_bad = solve_robust_geometric_neyman_rho_np(
        w, pm_bad, fork_cost, dis_m, budget_frac=0.18, gamma_robust=0.15
    )
    true_var_bad = float(
        np.sum(
            (w[dis_idx] ** 2)
            * ((1.0 - rho_bad[dis_idx]) / rho_bad[dis_idx])
            * (delta_true - dh_bad)[dis_idx] ** 2
        )
    )
    n_mc = 4000
    q1_b, vh_b = np.empty(n_mc), np.empty(n_mc)
    for t in range(n_mc):
        r_t = _run(y1_true, dh_bad, pm_bad, alpha=1.0, gamma=0.15, seed=1000 + t)
        q1_b[t], vh_b[t] = r_t.q1_hat, r_t.var_hat_ht
    assert abs(float(np.mean(q1_b)) - q1_true) < 3.0 * float(np.std(q1_b, ddof=1) / math.sqrt(n_mc))
    assert abs(float(np.mean(vh_b)) - true_var_bad) < 3.5 * float(
        np.std(vh_b, ddof=1) / math.sqrt(n_mc)
    )

    # Lazy oracle called ONLY on forked indices and matches eager bit-for-bit.
    called: list[np.ndarray] = []

    def _lazy(idx: np.ndarray) -> np.ndarray:
        called.append(idx.copy())
        return y1_true[idx]

    pm_p = np.where(dis_m, 1.25, 0.0)
    pe, pl = (
        _run(y1_true, delta_hat_good, pm_p, seed=42),
        _run(_lazy, delta_hat_good, pm_p, seed=42),
    )
    assert pl.q1_hat == pe.q1_hat and pl.var_hat_ht == pe.var_hat_ht
    assert len(called) == 1 and np.array_equal(called[0], np.flatnonzero(pe.fork_mask))
    assert pe.expected_cost_frac <= 0.18 + 1.0e-12

    # 2. Fit frozen AM-PPI alpha* on calibration pairs and beat raw HT & uniform massively.
    cal_rng = np.random.default_rng(1252)
    cal_dy = cal_rng.normal(0.0, np.tile(scale_sig, 40))
    cal_dh = 0.80 * cal_dy + cal_rng.normal(0.0, 0.16 * np.tile(scale_sig, 40))
    rho_i = solve_robust_geometric_neyman_rho_np(
        w, np.where(dis_m, 1.0, 0.0), fork_cost, dis_m, budget_frac=0.18, gamma_robust=0.15
    )
    alpha_star = fit_am_ppi_alpha_np(
        cal_dy, cal_dh, np.tile(w[dis_idx], 40), np.tile(np.clip(rho_i[dis_idx], 0.05, 0.95), 40)
    )
    assert 0.8 < alpha_star < 1.5
    mse_good = np.where(dis_m, (delta_true - alpha_star * delta_hat_good) ** 2 + 0.05, 0.0)
    mse_raw = np.where(dis_m, delta_true**2 + 0.05, 0.0)
    q_opt = np.array(
        [
            _run(
                y1_true, delta_hat_good, mse_good, alpha=alpha_star, gamma=0.10, seed=5000 + t
            ).q1_hat
            for t in range(n_mc)
        ]
    )
    q_raw = np.array(
        [
            _run(y1_true, delta_hat_good, mse_raw, alpha=0.0, gamma=0.10, seed=5000 + t).q1_hat
            for t in range(n_mc)
        ]
    )
    q_uni = np.array(
        [
            _run(y1_true, delta_hat_good, mse_raw, alpha=0.0, gamma=1.0, seed=5000 + t).q1_hat
            for t in range(n_mc)
        ]
    )
    mse_o = float(np.mean((q_opt - q1_true) ** 2))
    assert mse_o < 0.25 * float(np.mean((q_raw - q1_true) ** 2))
    assert mse_o < 0.08 * float(np.mean((q_uni - q1_true) ** 2))

    # 3. Geometric-path gamma_robust > 0 protects variance under adversarially inverted pred_mse.
    true_e2 = (delta_true[dis_idx] - alpha_star * delta_hat_good[dis_idx]) ** 2 + 1.0e-3
    adv_mse = np.zeros(k_w)
    adv_mse[dis_idx] = 1.0 / ((true_e2 * (w[dis_idx] ** 2)) ** 2 + 1.0e-12)
    r_naive = solve_robust_geometric_neyman_rho_np(
        w, adv_mse, fork_cost, dis_m, budget_frac=0.18, gamma_robust=0.0
    )
    r_rob = solve_robust_geometric_neyman_rho_np(
        w, adv_mse, fork_cost, dis_m, budget_frac=0.18, gamma_robust=0.35
    )

    def _cvar(r: np.ndarray) -> float:
        return float(np.sum((w[dis_idx] ** 2) * ((1.0 - r[dis_idx]) / r[dis_idx]) * true_e2))

    assert _cvar(r_rob) < 0.35 * _cvar(r_naive)
    assert float(np.sum(fork_cost * r_rob)) <= 0.18 * float(np.sum(fork_cost)) + 1.0e-12


def test_offpolicy_loo_chi2_exact_unbiased_and_zero_variance_at_match() -> None:
    """Verify exact zero-variance off-policy LOO at q==p, unbiasedness away, and ESS bisection."""
    rng = np.random.default_rng(1252)
    k_states, eye_k = 6, np.eye(6, dtype=np.float64)
    log_gamma_all = np.array([0.8, -0.4, 1.3, -1.1, 0.2, 1.9], dtype=np.float64)
    log_z = float(np.max(log_gamma_all)) + math.log(
        float(np.sum(np.exp(log_gamma_all - float(np.max(log_gamma_all)))))
    )
    log_p_all = log_gamma_all - log_z
    p_all = np.exp(log_p_all)

    logits_r = np.array([-0.9, 1.2, -0.6, 1.1, 0.4, -1.2], dtype=np.float64)
    log_r_all = logits_r - (
        float(np.max(logits_r))
        + math.log(float(np.sum(np.exp(logits_r - float(np.max(logits_r))))))
    )
    r_all = np.exp(log_r_all)
    assert float(np.sum(p_all * (log_p_all - log_r_all))) > 0.5

    # (a) At q == p with off-policy r != q: EXACT 0.0 gradient (< 1e-13) on EVERY random sample.
    m_match, n_match, nu_m = 64, 200, 2.0 * log_z
    g_nobl, g_naive = np.empty((n_match, k_states)), np.empty((n_match, k_states))
    for t in range(n_match):
        idx = rng.choice(k_states, size=m_match, p=r_all)
        sq = eye_k[idx] - p_all[None, :]
        res = offpolicy_loo_chi2_grad_np(
            log_gamma_all[idx], log_p_all[idx], log_r_all[idx], sq, nu_m
        )
        assert float(np.max(np.abs(res.g_theta))) < 1.0e-13
        res0 = offpolicy_loo_chi2_grad_np(
            log_gamma_all[idx], log_p_all[idx], log_r_all[idx], sq, nu_m, eps_num=0.0
        )
        assert float(np.max(np.abs(res0.g_theta))) < 1.0e-14
        assert math.isclose(res.ess_w, float(m_match), rel_tol=1.0e-12)
        assert math.isclose(res.ess_w2, float(m_match), rel_tol=1.0e-12)
        g_nobl[t] = offpolicy_loo_chi2_grad_np(
            log_gamma_all[idx], log_p_all[idx], log_r_all[idx], sq, nu_m, use_loo_baseline=False
        ).g_theta
        rho_s, w2_s = (
            np.exp(log_p_all[idx] - log_r_all[idx]),
            np.exp(2.0 * (log_gamma_all[idx] - log_p_all[idx])),
        )
        g_naive[t] = -math.exp(-nu_m) * np.mean((rho_s * w2_s - res.c_loo)[:, None] * sq, axis=0)

    assert float(np.mean(np.sum(g_nobl**2, axis=1))) > 0.05
    n_se = np.std(g_naive, axis=0, ddof=1) / math.sqrt(n_match)
    assert float(np.max(np.abs(np.mean(g_naive, axis=0)) / np.maximum(n_se, 1.0e-12))) > 8.0

    # (b) Away from optimum (q != p, r != q): 8,000 MC trials match exact analytical gradient.
    th_q = np.array([0.4, -0.1, 0.9, -0.5, 0.1, 1.3], dtype=np.float64)
    log_q_all = th_q - (
        float(np.max(th_q)) + math.log(float(np.sum(np.exp(th_q - float(np.max(th_q))))))
    )
    score_all, nu_away = eye_k - np.exp(log_q_all)[None, :], 2.0 * log_z + 0.35
    b_ex = np.exp(2.0 * log_gamma_all - log_q_all)
    g_true = -math.exp(-nu_away) * np.sum(b_ex[:, None] * score_all, axis=0)
    gnu_true = 1.0 - math.exp(-nu_away) * float(np.sum(b_ex))

    n_tr, m_b = 8000, 16
    g_loo_mc, g_raw_mc, gnu_mc = (
        np.empty((n_tr, k_states)),
        np.empty((n_tr, k_states)),
        np.empty(n_tr),
    )
    for t in range(n_tr):
        idx = rng.choice(k_states, size=m_b, p=r_all)
        sq = score_all[idx]
        rl = offpolicy_loo_chi2_grad_np(
            log_gamma_all[idx], log_q_all[idx], log_r_all[idx], sq, nu_away
        )
        rr = offpolicy_loo_chi2_grad_np(
            log_gamma_all[idx], log_q_all[idx], log_r_all[idx], sq, nu_away, use_loo_baseline=False
        )
        g_loo_mc[t], g_raw_mc[t], gnu_mc[t] = rl.g_theta, rr.g_theta, rl.g_nu

    se_th = np.std(g_loo_mc, axis=0, ddof=1) / math.sqrt(n_tr)
    assert bool(np.all(np.abs(np.mean(g_loo_mc, axis=0) - g_true) < 3.0 * se_th))
    assert abs(float(np.mean(gnu_mc)) - gnu_true) < 3.0 * float(
        np.std(gnu_mc, ddof=1) / math.sqrt(n_tr)
    )
    assert float(np.mean(np.sum((g_loo_mc - g_true[None, :]) ** 2, axis=1))) < 0.55 * float(
        np.mean(np.sum((g_raw_mc - g_true[None, :]) ** 2, axis=1))
    )

    # (c) bisect_ess_beta_np across skewed weights, -inf dead worlds, constant weights, and shifts.
    lw_skew = np.concatenate((np.linspace(-6.0, 0.0, 60), np.array([-math.inf, -math.inf])))
    beta_s, frac_s = bisect_ess_beta_np(lw_skew, min_ess_frac=0.25, beta_lo=0.1, beta_hi=2.0)
    assert 0.1 < beta_s < 2.0 and math.isclose(frac_s, 0.25, abs_tol=1.0e-12)
    for shift in (1.0e4, -1.0e4):
        bs, fs = bisect_ess_beta_np(lw_skew + shift, min_ess_frac=0.25, beta_lo=0.1, beta_hi=2.0)
        assert math.isclose(bs, beta_s, rel_tol=1.0e-11) and math.isclose(
            fs, frac_s, abs_tol=1.0e-11
        )
    assert bisect_ess_beta_np(np.array([3.0, 3.0, -math.inf, 3.0]), beta_hi=2.0) == (2.0, 1.0)
    bf, ff = bisect_ess_beta_np(np.array([0.0, -20.0, -20.0, -20.0]), min_ess_frac=0.90)
    assert bf == 0.5 and ff < 0.90


def test_anchored_qre_lipschitz_bound_and_active_solo_inversion() -> None:
    """Fuzz 500 anchored-QRE pairs for exact Lipschitz bounds and invert active solo shares."""
    rng = np.random.default_rng(1253)
    for _ in range(500):
        k_n = int(rng.integers(2, 14))
        prev = rng.dirichlet(np.full(k_n, 0.8))
        r1 = rng.normal(0.0, 2.0, size=k_n)
        r2 = r1 + rng.normal(0.0, 1.5, size=k_n)
        tau, gamma = float(10.0 ** rng.uniform(-0.8, 1.2)), float(rng.uniform(0.01, 1.0))
        res1 = anchored_qre_interior_league_step_np(prev, r1, tau=tau, mix_floor_gamma=gamma)
        res2 = anchored_qre_interior_league_step_np(prev, r2, tau=tau, mix_floor_gamma=gamma)
        l1_d, dr = float(np.sum(np.abs(res1.probs - res2.probs))), r1 - r2
        assert l1_d <= (1.0 / tau) * float(np.max(np.abs(dr))) + 1.0e-12
        assert l1_d <= (0.5 / tau) * float(np.max(dr) - np.min(dr)) + 1.0e-12
        assert math.isclose(float(np.sum(res1.probs)), 1.0, abs_tol=1.0e-14)
        assert float(np.min(res1.anchor)) >= gamma / k_n - 1.0e-15 and res1.min_prob > 0.0
        assert res1.kl_from_anchor >= 0.0 and math.isclose(
            res1.lipschitz_bound, 1.0 / tau, rel_tol=1.0e-14
        )

    eps_r = 1.0e-6
    ta = anchored_qre_interior_league_step_np(
        np.array([0.5, 0.5]), np.array([eps_r, -eps_r]), tau=0.8
    )
    tb = anchored_qre_interior_league_step_np(
        np.array([0.5, 0.5]), np.array([-eps_r, eps_r]), tau=0.8
    )
    assert math.isclose(
        float(np.sum(np.abs(ta.probs - tb.probs))) / (2.0 * eps_r), 1.25, rel_tol=1.0e-6
    )

    for target in (0.15, 0.20, 0.234, 0.25):
        for s_sp, s_solo, ratio in ((4.0, 1.0, 1.0), (4.0, 1.0, 1.15), (3.0, 1.0, 0.85)):
            p_sp, p_solo = solve_active_solo_mix_np(
                target, learner_seats_sp=s_sp, learner_seats_solo=s_solo, decision_rate_ratio=ratio
            )
            assert (
                0.0 < p_sp < 1.0
                and 0.0 < p_solo < 1.0
                and math.isclose(p_sp + p_solo, 1.0, abs_tol=1.0e-15)
            )
            assert math.isclose(
                (p_solo * s_solo * ratio) / (p_sp * s_sp + p_solo * s_solo * ratio),
                target,
                abs_tol=1.0e-14,
            )


def test_fail_closed_validation_and_extreme_fp64_regimes() -> None:
    """Verify strict fail-closed validation, extreme FP64 stability, and zero JAX/Torch imports."""
    tree = ast.parse(
        (_REPO_ROOT / "hydra3_v8" / "frontier_r8_upgrades.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith(("jax", "torch", "scipy")) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(("jax", "torch", "scipy"))

    b2, c2 = np.array([True, False], dtype=bool), np.array([1.0 + 1.0j, 2.0 + 0.0j])
    n2, i2 = np.array([np.nan, 1.0]), np.array([np.inf, 1.0])
    u2, dm2 = np.array([1.0, 1.0]), np.array([True, True], dtype=bool)

    for bad_a in (b2, c2):
        with pytest.raises(TypeError):
            fit_am_ppi_alpha_np(bad_a, u2)
    with pytest.raises(ValueError):
        fit_am_ppi_alpha_np(n2, u2)
    with pytest.raises(TypeError):
        fit_am_ppi_alpha_np(u2, u2, clip_alpha=(False, 2.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_am_ppi_alpha_np(u2, u2, rho_calib=np.array([0.0, 0.5]))
    assert (
        fit_am_ppi_alpha_np(u2, np.zeros(2)) == 0.0
        and fit_am_ppi_alpha_np(u2, u2, rho_calib=np.ones(2)) == 0.0
    )
    assert math.isclose(
        fit_am_ppi_alpha_np(np.array([2.0e200, -1.0e200]), np.array([2.0e200, -1.0e200])), 1.0
    )

    with pytest.raises(TypeError):
        solve_robust_geometric_neyman_rho_np(u2, u2, u2, np.array([1, 1]))
    with pytest.raises(TypeError):
        solve_robust_geometric_neyman_rho_np(u2, u2, u2, dm2, budget_frac=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        solve_robust_geometric_neyman_rho_np(u2, u2, u2, dm2, budget_frac=0.0)
    with pytest.raises(ValueError):
        solve_robust_geometric_neyman_rho_np(u2, np.array([1.0, 0.0]), u2, dm2, budget_frac=0.5)
    assert np.array_equal(
        solve_robust_geometric_neyman_rho_np(
            u2, np.zeros(2), u2, np.zeros(2, dtype=bool), budget_frac=0.0
        ),
        np.zeros(2),
    )

    r_155 = run_robust_dr_single_switch_np(
        np.zeros(2),
        np.array([2.0e155, -2.0e155]),
        np.zeros(2),
        dm2,
        u2,
        np.array([1.0e308, 1.0e308]),
        budget_frac=1.0,
        world_weights=np.array([1.0e308, 1.0e308]),
    )
    assert r_155.var_hat_ht == 0.0 and math.isfinite(r_155.q1_hat)
    r_lt1 = run_robust_dr_single_switch_np(
        np.zeros(2),
        np.array([2.0e155, 0.0]),
        np.zeros(2),
        dm2,
        u2,
        u2,
        budget_frac=0.5,
        world_weights=np.array([1.0e-4, 1.0 - 1.0e-4]),
        seed=0,
    )
    assert math.isfinite(r_lt1.var_hat_ht) and r_lt1.var_hat_ht >= 0.0

    with pytest.raises(ValueError):
        offpolicy_loo_chi2_grad_np(
            np.array([0.0]), np.array([0.0]), np.array([0.0]), np.ones((1, 2)), 0.0
        )
    with pytest.raises(TypeError):
        offpolicy_loo_chi2_grad_np(b2, u2, u2, np.ones((2, 2)), 0.0)
    with pytest.raises(TypeError):
        offpolicy_loo_chi2_grad_np(u2, u2, u2, np.ones((2, 2)), 0.0, use_loo_baseline=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        offpolicy_loo_chi2_grad_np(i2, u2, u2, np.ones((2, 2)), 0.0)
    with pytest.raises(ValueError):
        bisect_ess_beta_np(np.array([-math.inf, -math.inf]))
    with pytest.raises(TypeError):
        bisect_ess_beta_np(u2, n_iter=True)  # type: ignore[arg-type]

    lg_g, lq_g, lr_g = (
        np.array([0.3, -0.7, 1.1, -0.2]),
        np.array([-1.2, -1.5, -0.9, -1.8]),
        np.array([-1.4, -1.1, -1.3, -1.6]),
    )
    sq_g = np.array([[0.5, -0.5], [-0.2, 0.2], [0.8, -0.8], [-0.4, 0.4]])
    g_base = offpolicy_loo_chi2_grad_np(lg_g, lq_g, lr_g, sq_g, 0.5)
    for sh in (1.0e4, -1.0e4):
        g_s = offpolicy_loo_chi2_grad_np(lg_g + sh, lq_g, lr_g, sq_g, 0.5 + 2.0 * sh)
        assert np.allclose(g_s.g_theta, g_base.g_theta, rtol=1.0e-11, atol=1.0e-11)
        assert math.isclose(g_s.g_nu, g_base.g_nu, abs_tol=1.0e-11)

    with pytest.raises(ValueError):
        anchored_qre_interior_league_step_np(np.array([0.5, 0.5]), u2, tau=0.0)
    with pytest.raises(ValueError):
        anchored_qre_interior_league_step_np(np.array([0.5, 0.5]), u2, mix_floor_gamma=0.0)
    with pytest.raises(TypeError):
        anchored_qre_interior_league_step_np(np.array([0.5, 0.5]), c2)
    assert math.isclose(
        float(
            np.sum(
                anchored_qre_interior_league_step_np(
                    np.array([0.5, 0.5]), np.array([1.0e308, -1.0e308]), tau=1.0e-10
                ).probs
            )
        ),
        1.0,
        abs_tol=1.0e-14,
    )
    for bad_s in (0.0, 1.0):
        with pytest.raises(ValueError):
            solve_active_solo_mix_np(bad_s)
    with pytest.raises(TypeError):
        solve_active_solo_mix_np(True)  # type: ignore[arg-type]
    p_sp_e, p_solo_e = solve_active_solo_mix_np(
        0.25, learner_seats_sp=1.0e300, decision_rate_ratio=1.0e300
    )
    assert math.isclose(p_sp_e + p_solo_e, 1.0, abs_tol=1.0e-14)


def test_wave126e_hostile_audit_regressions() -> None:
    """Regressions for all 9 Wave-126E P0/P1/P2 math, LOO-independence, and Decimal oracle bugs."""
    with decimal.localcontext() as ctx:
        ctx.prec = 100

        def _dexp(x: float) -> decimal.Decimal:
            return decimal.Decimal(str(x)).exp()

        # P0-1: exact Decimal oracle on lg=[-400, 0, -1], lq=[-775, -1, -1], lr=[-1, -1, -1].
        lg, lq, lr = (
            np.array([-400.0, 0.0, -1.0]),
            np.array([-775.0, -1.0, -1.0]),
            np.array([-1.0, -1.0, -1.0]),
        )
        sq = np.array([[1.0, -0.5], [0.4, 0.8], [-0.6, 0.2]])
        res = offpolicy_loo_chi2_grad_np(lg, lq, lr, sq, nu=0.0, eps_num=1.0e-12)
        eps_d = decimal.Decimal("1e-12")
        rhos, ws = (
            [_dexp(lq[j] - lr[j]) for j in range(3)],
            [_dexp(lg[j] - lq[j]) for j in range(3)],
        )
        s2s = [sum(decimal.Decimal(str(v)) ** 2 for v in sq[j]) for j in range(3)]
        c_dec = [
            sum(rhos[j] ** 2 * ws[j] ** 2 * s2s[j] for j in range(3) if j != m)
            / (sum(rhos[j] ** 2 * s2s[j] for j in range(3) if j != m) + eps_d)
            for m in range(3)
        ]
        g_dec = [
            float(
                -sum(
                    rhos[m] * (ws[m] ** 2 - c_dec[m]) * decimal.Decimal(str(sq[m, k]))
                    for m in range(3)
                )
                / 3
            )
            for k in range(2)
        ]
        assert np.allclose(res.c_loo, [float(v) for v in c_dec], rtol=1.0e-12, atol=1.0e-12)
        assert np.allclose(res.g_theta, g_dec, rtol=1.0e-12, atol=1.0e-12)

        # P0-1: strict LOO independence of c_loo[0] under lg[0] in {-10, +375}.
        r_lo = offpolicy_loo_chi2_grad_np(np.array([-10.0, 0.0, -1.0]), lr, lr, sq, nu=800.0)
        r_hi = offpolicy_loo_chi2_grad_np(np.array([375.0, 0.0, -1.0]), lr, lr, sq, nu=800.0)
        assert math.isclose(float(r_lo.c_loo[0]), float(r_hi.c_loo[0]), rel_tol=1.0e-13)

        # P1-1: per-row log_s2 preserves 1e-170 score row with l_rho=+500; overflow fails closed.
        sq_t = np.array([[1.0, 0.0], [1.0e-170, 0.0], [0.5, 0.5]])
        lq_t = np.array([-1.0, 499.0, -1.0])
        lr_t, lg_t = np.array([-1.0, -1.0, -1.0]), np.array([0.0, 499.5, -0.5])
        r_tiny = offpolicy_loo_chi2_grad_np(lg_t, lq_t, lr_t, sq_t, nu=0.0, eps_num=0.0)
        rh_t = [_dexp(lq_t[j] - lr_t[j]) for j in range(3)]
        w_t = [_dexp(lg_t[j] - lq_t[j]) for j in range(3)]
        s2_t = [sum(decimal.Decimal(str(v)) ** 2 for v in sq_t[j]) for j in range(3)]
        c0_dec = float(
            sum(rh_t[j] ** 2 * w_t[j] ** 2 * s2_t[j] for j in (1, 2))
            / sum(rh_t[j] ** 2 * s2_t[j] for j in (1, 2))
        )
        assert math.isclose(float(r_tiny.c_loo[0]), c0_dec, rel_tol=1.0e-12)
        with pytest.raises(ValueError):
            lq_ov, lr_ov = np.array([1.0e308, 0.0]), np.array([-1.0e308, 0.0])
            offpolicy_loo_chi2_grad_np(np.zeros(2), lq_ov, lr_ov, np.ones((2, 2)), 0.0)

    # P0-2: breakpoint stability at w_small=1e-17 and exact 2e-51 without squaring distortion.
    dm2, u2 = np.array([True, True], dtype=bool), np.ones(2)
    w_bp, c_bp = np.array([1.0, 1.0e-17]), np.array([3.0, 7.0])
    for g in (0.0, 0.15):
        r_bp = solve_robust_geometric_neyman_rho_np(
            w_bp, u2, c_bp, dm2, budget_frac=0.3, gamma_robust=g
        )
        assert bool(np.all(r_bp > 0.0)) and float(np.sum(c_bp * r_bp)) <= 3.0 + 1.0e-12
    w_200, c_200 = np.array([1.0, 1.0e-200]), np.array([1.0, 1.0e-300])
    r_200 = solve_robust_geometric_neyman_rho_np(
        w_200, u2, c_200, dm2, budget_frac=0.2, gamma_robust=0.0
    )
    assert math.isclose(float(r_200[0]), 0.2, rel_tol=1.0e-12)
    assert math.isclose(float(r_200[1]), 2.0e-51, rel_tol=1.0e-12)

    # P0-3: midpoint overflow in active bisection and extreme log_w under -W error.
    b_mid, f_mid = bisect_ess_beta_np(
        np.array([0.0, -1.0e-308]), min_ess_frac=0.75, beta_lo=1.0e308, beta_hi=1.7e308
    )
    assert 1.0e308 < b_mid < 1.7e308 and math.isclose(f_mid, 0.75, abs_tol=1.0e-12)
    b_ext, f_ext = bisect_ess_beta_np(np.array([1.0e308, -1.0e308]))
    assert b_ext == 2.0 and math.isclose(f_ext, 0.5, abs_tol=1.0e-12)
    assert 0.0 <= bisect_ess_beta_np(np.array([0.0, -500.0]), beta_lo=0.0, beta_hi=1.0)[0] <= 1.0

    # P1-2: cancellation-safe y_hat on y0=y1=dh=1e308 (rho=0.5) & DBL_MAX convex clamp.
    seed_f = next(s for s in range(64) if np.all(np.random.default_rng(s).random(2) < 0.5))
    big2 = np.full(2, 1.0e308)
    r_canc = run_robust_dr_single_switch_np(
        big2, big2, big2, dm2, u2, u2, alpha=1.0, budget_frac=0.5, gamma_robust=0.0, seed=seed_f
    )
    assert np.allclose(r_canc.y_hat, 0.0, atol=1.0e-12) and r_canc.q1_hat == 0.0
    dm3 = np.full(3, float(np.finfo(np.float64).max))
    r_dmax = run_robust_dr_single_switch_np(
        dm3, dm3, np.zeros(3), np.zeros(3, dtype=bool), np.zeros(3), np.ones(3), budget_frac=0.0
    )
    assert math.isfinite(r_dmax.q0) and math.isfinite(r_dmax.q1_hat)

    # P1-3 & P2-3: large-tau shift scaling, 1e-150 Bregman KL precision, and subnormal tau=1e-320.
    p50 = np.array([0.5, 0.5])
    q_big = anchored_qre_interior_league_step_np(p50, np.array([1.0e308, -1.0e308]), tau=1.0e308)
    p0_ex = 1.0 / (1.0 + math.exp(-2.0))
    assert np.allclose(q_big.probs, [p0_ex, 1.0 - p0_ex], rtol=1.0e-14)
    q_tiny = anchored_qre_interior_league_step_np(p50, np.array([0.0, 1.0e-150]), tau=1.0)
    assert math.isclose(q_tiny.kl_from_anchor, 0.125e-300, rel_tol=1.0e-12)
    q_sub = anchored_qre_interior_league_step_np(p50, np.array([1.0, 0.0]), tau=1.0e-320)
    assert math.isinf(q_sub.lipschitz_bound) and math.isclose(
        q_sub.kl_from_anchor, math.log(2.0), rel_tol=1.0e-14
    )

    # P2-1 & P2-2: [1e308, 1e-20] weights in fit_am_ppi_alpha_np and (2, 0) score_q rejection.
    w_ex = np.array([1.0e308, 1.0e-20])
    assert math.isclose(fit_am_ppi_alpha_np(np.array([0.0, 3.0]), np.array([0.0, 2.0]), w_ex), 1.5)
    with pytest.raises(ValueError):
        offpolicy_loo_chi2_grad_np(np.zeros(2), np.zeros(2), np.zeros(2), np.empty((2, 0)), 0.0)

    # Eager-subtraction -W error guards: dead world, zero score, M=2 eps=0, and +/-5e307 shifts.
    z2 = np.zeros(2)
    r_d0 = offpolicy_loo_chi2_grad_np(
        np.array([0.0, -math.inf]), z2, z2, np.array([[1.0], [-1.0]]), 0.0, use_loo_baseline=False
    )
    assert np.allclose(r_d0.g_theta, [-0.5], atol=1.0e-14)
    r_d1 = offpolicy_loo_chi2_grad_np(
        np.array([0.0, -math.inf]), z2, z2, np.array([[0.0], [1.0]]), 0.0, use_loo_baseline=True
    )
    assert np.allclose(r_d1.g_theta, [0.0], atol=1.0e-14) and np.allclose(r_d1.c_loo, [0.0, 0.0])
    r_m2 = offpolicy_loo_chi2_grad_np(
        np.array([0.5, 0.2]), z2, z2, np.array([[0.0], [1.0]]), 0.0, eps_num=0.0
    )
    assert np.all(np.isfinite(r_m2.g_theta)) and r_m2.c_loo[1] == 0.0
    for use_loo in (True, False):
        r_5e = offpolicy_loo_chi2_grad_np(
            np.array([5.0e307, -5.0e307]),
            z2,
            z2,
            np.array([[1.0], [-1.0]]),
            1.0e308,
            use_loo_baseline=use_loo,
        )
        assert np.all(np.isfinite(r_5e.g_theta)) and math.isfinite(r_5e.g_nu)
