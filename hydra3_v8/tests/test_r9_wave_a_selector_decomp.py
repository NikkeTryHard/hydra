"""Hostile-grade `-W error` CPU verification suite for Report #9 Wave A & Wave B primitives."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.r9_wave_a_selector_decomp import (  # noqa: E402
    _exp_tilt,
    build_verified_action_tilt_target_np,
    decompose_3seat_saturation_np,
    decompose_phase_switch_np,
    decompose_placement_flow_f4_np,
    ep_1d_forward_moment_np,
    ep_multievent_jacobian_np,
    evaluate_four_selector_decomp_np,
    post_ep_inverse_logit_target_np,
)


def _bernoulli_kl(p: float, q: float) -> float:
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def _solve_multievent_ep(
    p0: np.ndarray, phi: np.ndarray, logit_q: np.ndarray, tau: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve unconstrained multi-event Bernoulli-EP fixed point via damped Newton in lambda."""
    k_ev = phi.shape[1]
    lam, log_p0 = np.zeros(k_ev, dtype=np.float64), np.log(p0)
    for _ in range(120):
        eta = log_p0 + phi @ lam
        eta -= float(np.max(eta))
        p = np.exp(eta)
        p /= float(np.sum(p))
        mu = p @ phi
        centered = phi - mu[None, :]
        cov = (centered * p[:, None]).T @ centered
        res = lam - tau * (logit_q - (np.log(mu) - np.log1p(-mu)))
        if float(np.max(np.abs(res))) < 1.0e-13:
            return p, mu, cov
        inv_d = 1.0 / (mu * (1.0 - mu))
        lam -= np.linalg.solve(np.eye(k_ev, dtype=np.float64) + (tau * inv_d)[:, None] * cov, res)
    raise AssertionError("Multi-event EP Newton solver did not converge")


def test_ast_pure_numpy_and_line_budget() -> None:
    """Verify zero JAX/Torch/SciPy imports via AST and strict <=600 module line budget."""
    mod_path = _REPO_ROOT / "hydra3_v8" / "r9_wave_a_selector_decomp.py"
    src = mod_path.read_text("utf-8")
    assert len(src.splitlines()) <= 600
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith(("jax", "torch", "scipy")) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(("jax", "torch", "scipy"))


def test_four_selector_decomp_identities_separation_and_gate() -> None:
    """Verify §2.2 symmetric-KL identity, mode-wins/sampled-loses separation, and M1 gate."""
    rng = np.random.default_rng(226)
    n_roots, n_act = 256, 6
    pi_prior = rng.dirichlet(np.full(n_act, 0.8), size=n_roots)
    pi_prior[:32, 4:] = 0.0
    q_h_nom = rng.normal(0.0, 0.08, size=(n_roots, n_act))
    q_o_nom = rng.normal(0.0, 0.06, size=(n_roots, 3, n_act))
    q_h_grd = q_h_nom + rng.normal(0.0, 0.03, size=(n_roots, n_act))
    weights = rng.uniform(0.2, 3.0, size=n_roots)

    res = evaluate_four_selector_decomp_np(
        pi_prior, q_h_nom, q_o_nom, q_h_grd, lam_pikl=0.05, gamma_leak=0.25, weights=weights
    )
    assert res.p_pikl.shape == (n_roots, n_act)
    assert res.pikl_identity_max_abs_err <= 1.0e-12
    assert res.mean_kl_p_b >= 0.0 and res.mean_kl_b_p >= 0.0 and res.mean_leak_p >= 0.0
    assert math.isclose(res.prior_sampling_cost, res.u_prior_sampled - res.u_greedy, abs_tol=1e-14)
    assert math.isclose(res.delta_mode_vs_greedy, res.u_mode - res.u_greedy, abs_tol=1e-14)
    assert math.isclose(
        res.delta_sampled_vs_greedy, res.u_pikl_sampled - res.u_greedy, abs_tol=1e-14
    )
    assert math.isclose(res.delta_mode_vs_sampled, res.u_mode - res.u_pikl_sampled, abs_tol=1e-14)

    # Theorem #224 exact constant-sum identity: L <= M <= 3L and M = (||d_opp||_1 - d_0) / 2.
    d0_cs = q_h_nom - q_h_nom[:, 0:1]
    d_opp_cs = rng.normal(0.0, 0.05, size=(n_roots, 3, n_act))
    d_opp_cs[:, 2, :] = -(d0_cs + d_opp_cs[:, 0, :] + d_opp_cs[:, 1, :])
    d_opp_cs[:, :, 0] = 0.0
    pos_cs = np.maximum(0.0, d_opp_cs)
    l_cs, m_cs = np.max(pos_cs, axis=1), np.sum(pos_cs, axis=1)
    assert bool(np.all(l_cs <= m_cs + 1.0e-15)) and bool(np.all(m_cs <= 3.0 * l_cs + 1.0e-15))
    np.testing.assert_allclose(m_cs, 0.5 * (np.sum(np.abs(d_opp_cs), axis=1) - d0_cs), atol=1e-14)

    # §2.2 discriminating scenario: mode beats greedy while sampled piKL loses due to prior cost.
    n_sep = 128
    b_sep = np.tile(np.array([0.35, 0.35, 0.30], dtype=np.float64), (n_sep, 1))
    q_nom_sep = np.tile(np.array([0.0, 0.01, -0.06], dtype=np.float64), (n_sep, 1))
    q_grd_sep = q_nom_sep + rng.normal(0.0, 0.001, size=(n_sep, 3))
    sep = evaluate_four_selector_decomp_np(
        b_sep, q_nom_sep, np.zeros((n_sep, 3, 3)), q_grd_sep, lam_pikl=0.05, gamma_leak=0.0
    )
    assert sep.prior_sampling_cost < -0.01 and sep.delta_mode_vs_greedy > 0.008
    assert sep.delta_sampled_vs_greedy < -0.0005 and sep.delta_mode_vs_sampled > 0.01
    assert sep.override_rate_mode == 1.0 and 0.0 < sep.expected_diff_rate_sampled < 1.0
    assert sep.pikl_identity_max_abs_err <= 1.0e-13
    diffs = q_grd_sep[np.arange(n_sep), sep.mode_actions] - q_grd_sep[:, 0]
    assert math.isclose(
        sep.se_mode_vs_greedy, float(np.std(diffs, ddof=1) / math.sqrt(n_sep)), rel_tol=1e-13
    )

    # M1 hard transfer gate tau_m=0.010 rejects M=0.030, accepts M=0.008, falls back to 0.
    b_g = np.array([[0.4, 0.3, 0.3], [0.5, 0.5, 0.0]], dtype=np.float64)
    qh_g = np.array([[0.0, 0.10, 0.05], [0.0, 0.10, 0.20]], dtype=np.float64)
    qo_g = np.zeros((2, 3, 3), dtype=np.float64)
    qo_g[0, :, 1], qo_g[0, :, 2], qo_g[1, 0, 1] = [0.015, 0.015, 0.0], [0.004, 0.004, 0.0], 0.020
    gated = evaluate_four_selector_decomp_np(
        b_g, qh_g, qo_g, qh_g, lam_pikl=0.05, gamma_leak=0.25, tau_m=0.010
    )
    assert gated.mode_actions.tolist() == [2, 0] and math.isclose(gated.override_rate_mode, 0.5)

    # Extreme logits, N=1, M=1, and invalid inputs.
    ext = evaluate_four_selector_decomp_np(
        np.array([[0.7, 0.3]]),
        np.array([[0.0, 50.0]]),
        np.zeros((1, 3, 2)),
        np.array([[0.0, 1.0]]),
        lam_pikl=0.01,
    )
    assert ext.se_mode_vs_greedy == 0.0 and ext.pikl_identity_max_abs_err <= 1.0e-11
    one_a = evaluate_four_selector_decomp_np(
        np.array([[1.0], [1.0]]),
        np.array([[0.2], [0.5]]),
        np.zeros((2, 3, 1)),
        np.array([[0.2], [0.5]]),
    )
    assert one_a.override_rate_mode == 0.0 and one_a.expected_diff_rate_sampled == 0.0
    with pytest.raises(ValueError):
        evaluate_four_selector_decomp_np(b_g, qh_g, qo_g, qh_g, lam_pikl=0.0)
    with pytest.raises(TypeError):
        evaluate_four_selector_decomp_np(
            np.array([[True, False]]), np.zeros((1, 2)), np.zeros((1, 3, 2)), np.zeros((1, 2))
        )


def test_decompose_3seat_saturation_exact_bernstein_and_optima() -> None:
    """Verify §2.3 Theorem #223 finite-difference identities, SEs, and cubic optimum p_star."""
    rng = np.random.default_rng(223)
    grid = np.linspace(0.0, 1.0, 2001)
    for _ in range(100):
        f0, f1, f2, f3 = rng.normal(0.0, 4.0, size=4)
        ds = None if rng.random() < 0.5 else float(rng.normal(0.0, 3.0))
        dec = decompose_3seat_saturation_np(
            float(f0), float(f1), float(f2), float(f3), delta_solo=ds
        )
        assert dec.reconstruction_abs_err <= 1.0e-13
        bern = (
            ((1.0 - grid) ** 3) * f0
            + 3.0 * grid * ((1.0 - grid) ** 2) * f1
            + 3.0 * (grid**2) * (1.0 - grid) * f2
            + (grid**3) * f3
        )
        np.testing.assert_allclose(dec.eval_f3(grid), bern, atol=1.0e-12)
        obj_g = (bern - f0) if ds is None else 0.5 * (grid * ds + (bern - f0))
        assert dec.objective_at_p_star >= float(np.max(obj_g)) - 1.0e-10
        assert 0.0 <= dec.p_star <= 1.0

    pair = decompose_3seat_saturation_np(0.0, 1.5, 1.5, 0.0, se0=0.3, se1=0.4, se2=0.5, se3=0.6)
    assert pair.diagnosis == "pairwise_interference"
    assert math.isclose(pair.p_star, 0.5, abs_tol=1e-14)
    assert math.isclose(pair.delta_f3_at_p_star, 1.125, abs_tol=1e-14)
    assert math.isclose(pair.se_a1, math.hypot(0.4, 0.3), abs_tol=1e-14)
    assert math.isclose(pair.se_a2, math.hypot(0.5, 0.8, 0.3), abs_tol=1e-14)
    assert math.isclose(pair.se_a3, math.hypot(0.6, 1.5, 1.2, 0.3), abs_tol=1e-14)

    pair_j = decompose_3seat_saturation_np(0.0, 1.5, 1.5, 0.0, delta_solo=2.25)
    assert math.isclose(pair_j.p_star, 0.75, abs_tol=1e-14)
    assert math.isclose(pair_j.objective_at_p_star, 1.265625, abs_tol=1e-14)

    cube = decompose_3seat_saturation_np(0.0, 1.0, 2.0, -2.0)
    assert cube.diagnosis == "three_seat_failure"
    assert math.isclose(cube.p_star, math.sqrt(0.2), abs_tol=1e-14)
    assert decompose_3seat_saturation_np(0.0, 1.0, 2.5, 4.0).p_star == 1.0
    assert decompose_3seat_saturation_np(0.0, -1.0, -2.0, -3.0).diagnosis == "single_seat_hurts"
    flat = decompose_3seat_saturation_np(2.0, 2.0, 2.0, 2.0)
    assert flat.diagnosis == "flat" and flat.p_star == 0.0
    with pytest.raises(ValueError):
        decompose_3seat_saturation_np(0.0, 1.0, 2.0, 3.0, se1=-0.1)


def test_ep_1d_forward_inverse_report9_numbers_and_variational_opt() -> None:
    """Verify Report #9 §2.5 Theorem #227 exact numbers, inverse round-trip, and optimality."""
    m_fwd = ep_1d_forward_moment_np(0.00710, 0.00400, tau=2.0)
    assert math.isclose(m_fwd, 0.00485, abs_tol=1.0e-5)

    q_inv = post_ep_inverse_logit_target_np(0.00710, 0.00400, tau=2.0)
    assert math.isclose(q_inv, 0.00300, abs_tol=1.0e-5)
    assert math.isclose(ep_1d_forward_moment_np(0.00710, q_inv, tau=2.0), 0.00400, abs_tol=1e-15)

    obj_opt = _bernoulli_kl(m_fwd, 0.00710) + 2.0 * _bernoulli_kl(m_fwd, 0.00400)
    for step in (-1.0e-5, 1.0e-5, -1.0e-4, 1.0e-4):
        assert (
            _bernoulli_kl(m_fwd + step, 0.00710) + 2.0 * _bernoulli_kl(m_fwd + step, 0.00400)
            > obj_opt
        )

    m0_a = np.array([0.002, 0.05, 0.30, 0.85], dtype=np.float64)
    mt_a = np.array([0.001, 0.02, 0.45, 0.70], dtype=np.float64)
    tau_a = np.array([0.5, 1.5, 2.0, 4.0], dtype=np.float64)
    q_a = post_ep_inverse_logit_target_np(m0_a, mt_a, tau=tau_a)
    np.testing.assert_allclose(ep_1d_forward_moment_np(m0_a, q_a, tau=tau_a), mt_a, atol=1e-14)
    assert math.isclose(ep_1d_forward_moment_np(0.25, 0.80, tau=0.0), 0.25, abs_tol=1e-15)
    assert math.isfinite(post_ep_inverse_logit_target_np(0.0, 1.0, tau=2.0))
    with pytest.raises(ValueError):
        post_ep_inverse_logit_target_np(0.01, 0.01, tau=0.0)
    with pytest.raises(ValueError):
        ep_1d_forward_moment_np(-0.01, 0.5, tau=2.0)


def test_ep_multievent_jacobian_7d_fd_psd_and_guards() -> None:
    """Verify correlated 7-D EP Jacobian against live EP solver FD, direct formula, and guards."""
    rng = np.random.default_rng(227)
    n_w, k_ev = 64, 7
    p0 = rng.dirichlet(np.full(n_w, 1.5))
    latent = rng.normal(0.0, 1.0, size=(n_w, 3)) @ rng.normal(0.0, 0.9, size=(3, k_ev))
    phi = (latent + rng.normal(0.0, 0.8, size=(n_w, k_ev)) > 0.3).astype(np.float64)
    q_base = np.clip(p0 @ phi + rng.uniform(-0.08, 0.08, size=k_ev), 0.08, 0.92)
    l_base = np.log(q_base) - np.log1p(-q_base)

    for tau_val in (2.0, np.array([0.5, 2.0, 0.0, 3.0, 1.5, 2.0, 4.0], dtype=np.float64)):
        tau_vec = np.full(k_ev, tau_val) if isinstance(tau_val, float) else tau_val
        _, mu_s, cov_s = _solve_multievent_ep(p0, phi, l_base, tau_vec)
        jac = ep_multievent_jacobian_np(cov_s, mu_s, tau_val)

        ct = cov_s * tau_vec[None, :]
        jac_dir = np.linalg.solve(np.eye(k_ev) + ct @ np.diag(1.0 / (mu_s * (1.0 - mu_s))), ct)
        np.testing.assert_allclose(jac, jac_dir, atol=1.0e-13)
        if isinstance(tau_val, float):
            np.testing.assert_allclose(jac, jac.T, atol=1.0e-14)
            assert float(np.min(np.linalg.eigvalsh(jac))) >= -1.0e-14

        h, jac_fd = 1.0e-5, np.zeros((k_ev, k_ev), dtype=np.float64)
        for j in range(k_ev):
            step = np.zeros(k_ev, dtype=np.float64)
            step[j] = h
            _, mu_p, _ = _solve_multievent_ep(p0, phi, l_base + step, tau_vec)
            _, mu_m, _ = _solve_multievent_ep(p0, phi, l_base - step, tau_vec)
            jac_fd[:, j] = (mu_p - mu_m) / (2.0 * h)
        np.testing.assert_allclose(jac, jac_fd, atol=1.0e-8)

    j1 = ep_multievent_jacobian_np(np.array([[0.16]]), np.array([0.2]), tau=2.0)
    assert math.isclose(float(j1[0, 0]), 0.16 * (2.0 / 3.0), abs_tol=1.0e-15)

    phi_deg = phi[:, :4].copy()
    phi_deg[:, 1], phi_deg[:, 3] = phi_deg[:, 0], 0.0
    mu_deg = p0 @ phi_deg
    c_deg = ((phi_deg - mu_deg[None, :]) * p0[:, None]).T @ (phi_deg - mu_deg[None, :])
    j_deg = ep_multievent_jacobian_np(c_deg, mu_deg, tau=2.0)
    assert bool(np.all(np.isfinite(j_deg))) and float(np.max(np.abs(j_deg[3, :]))) == 0.0
    assert float(np.min(np.linalg.eigvalsh(j_deg))) >= -1.0e-14

    j_big = ep_multievent_jacobian_np(cov_s, mu_s, tau=1.0e12)
    np.testing.assert_allclose(j_big, np.diag(mu_s * (1.0 - mu_s)), atol=1.0e-8)
    np.testing.assert_array_equal(
        ep_multievent_jacobian_np(cov_s, mu_s, tau=0.0), np.zeros((k_ev, k_ev))
    )
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(np.array([[0.2, 0.5], [0.0, 0.2]]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(np.array([[-0.5, 0.0], [0.0, 0.2]]), np.array([0.5, 0.5]))


def test_verified_action_tilt_theorems_233_to_237_and_damping() -> None:
    """Verify Theorems #233-#237: sign gate, MARA odds, tail preservation, damping, and LB."""
    rng = np.random.default_rng(233)
    for _ in range(200):
        pi_full = rng.dirichlet(np.ones(10))
        idx = np.array([0, 2, 5, 8], dtype=np.int64)
        pi_s = pi_full[idx] / float(np.sum(pi_full[idx]))
        adv = rng.normal(0.0, 0.4, size=4)
        adv -= float(np.dot(pi_s, adv))
        t_s = pi_s * np.exp(1.5 * adv)
        t_s /= float(np.sum(t_s))
        rad = 0.5 * np.abs(adv)
        res = build_verified_action_tilt_target_np(
            pi_full, idx, t_s, adv - rad, adv + rad, max_kl=0.05, max_tv=0.15
        )
        assert float(np.dot(res.q_s, adv)) >= -1.0e-15 and res.tail_max_abs_err == 0.0
        assert math.isclose(float(np.sum(res.q_full)), 1.0, abs_tol=1e-14)
        assert math.isclose(float(np.sum(res.q_full[idx])), res.shortlist_mass, abs_tol=1e-14)
        assert res.kl_full <= 0.05 + 1.0e-15 and res.tv_full <= 0.15 + 1.0e-15

    # Exact MARA unresolved-tie relative odds, opposite-sign gating, and Theorem #234 tightness.
    pi_f = np.array([0.30, 0.20, 0.15, 0.10, 0.15, 0.10], dtype=np.float64)
    s_idx = np.array([0, 1, 2, 3], dtype=np.int64)
    t_s = np.array([0.10, 0.50, 0.15, 0.25], dtype=np.float64)
    lo_s = np.array([-0.05, 0.20, -0.02, -0.30], dtype=np.float64)
    hi_s = np.array([0.05, 0.40, 0.04, -0.10], dtype=np.float64)
    res = build_verified_action_tilt_target_np(
        pi_f, s_idx, t_s, lo_s, hi_s, alpha=0.5, clip_r=2.0, eta=1.0, max_kl=0.05, max_tv=0.15
    )
    assert res.g_s[0] == 0.0 and res.g_s[2] == 0.0 and res.g_s[3] == 0.0 and res.g_s[1] > 0.0
    assert math.isclose(res.q_full[0] / res.q_full[2], pi_f[0] / pi_f[2], rel_tol=1e-14)
    assert math.isclose(res.q_full[0] / res.q_full[3], pi_f[0] / pi_f[3], rel_tol=1e-14)
    np.testing.assert_array_equal(res.q_full[[4, 5]], pi_f[[4, 5]])

    diff_s = res.q_full[s_idx] - pi_f[s_idx]
    worst_q = np.where(diff_s >= 0.0, lo_s, hi_s)
    assert math.isclose(
        float(np.dot(diff_s, worst_q)), res.verified_lower_bound_full, abs_tol=1e-14
    )
    for _ in range(200):
        assert (
            float(np.dot(diff_s, rng.uniform(lo_s, hi_s))) >= res.verified_lower_bound_full - 1e-14
        )

    # Tight KL/TV damping binds smoothly with 0 < beta < 1 and satisfies both caps.
    res_t = build_verified_action_tilt_target_np(
        pi_f,
        s_idx,
        np.array([0.01, 0.97, 0.01, 0.01]),
        np.array([-0.5, 0.5, -0.5, -0.5]),
        np.array([-0.1, 0.9, -0.1, -0.1]),
        eta=2.0,
        max_kl=0.01,
        max_tv=0.05,
    )
    assert 0.0 < res_t.beta < 1.0 and res_t.kl_full <= 0.01 and res_t.tv_full <= 0.05
    assert min(0.01 - res_t.kl_full, 0.05 - res_t.tv_full) <= 1.0e-9

    # Theorem #236 TRRD temperature collapse.
    pi_sb = pi_f[s_idx] / float(np.sum(pi_f[s_idx]))
    d_tilt, lam_t = np.array([-0.04, 0.06, -0.02, 0.02], dtype=np.float64), 0.05
    t_b = pi_sb * np.exp(d_tilt / lam_t)
    t_b /= float(np.sum(t_b))
    lr = np.log(t_b / pi_sb)
    res_trrd = build_verified_action_tilt_target_np(
        pi_f,
        s_idx,
        t_b,
        np.where(lr > 0.0, 0.1, -0.5),
        np.where(lr > 0.0, 0.5, -0.1),
        alpha=0.5,
        clip_r=20.0,
        eta=1.0,
        max_kl=10.0,
        max_tv=1.0,
    )
    q_exp = pi_sb * np.exp(0.5 * d_tilt / lam_t)
    np.testing.assert_allclose(res_trrd.q_s, q_exp / float(np.sum(q_exp)), atol=1e-13)

    # Edge cases: zero teacher entry, zero shortlist mass, duplicate indices, inverted CI.
    res_z = build_verified_action_tilt_target_np(
        pi_f, s_idx, np.array([0.0, 1.0, 0.0, 0.0]), lo_s, hi_s
    )
    assert bool(np.all(np.isfinite(res_z.q_full)))
    pi_zm = np.array([0.0, 0.0, 0.5, 0.5], dtype=np.float64)
    res_zm = build_verified_action_tilt_target_np(
        pi_zm, np.array([0, 1]), np.array([0.5, 0.5]), np.array([0.1, -0.2]), np.array([0.2, -0.1])
    )
    np.testing.assert_array_equal(res_zm.q_full, pi_zm)
    with pytest.raises(ValueError):
        build_verified_action_tilt_target_np(
            pi_f, np.array([0, 0]), np.array([0.5, 0.5]), np.zeros(2), np.zeros(2)
        )
    with pytest.raises(ValueError):
        build_verified_action_tilt_target_np(
            pi_f, np.array([0, 1]), np.array([0.5, 0.5]), np.array([0.2, 0.0]), np.array([0.1, 0.0])
        )


def test_placement_flow_f4_report9_numbers_and_phase_switch() -> None:
    """Verify Report #9 §1.1 B-vs-g5120 exact F4 accounting and §1.3 Theorem #219 phase switch."""
    g5120 = decompose_placement_flow_f4_np(1671, 295, 262, 490, 8192, n_s4_23_entries=3152)
    arm_a = decompose_placement_flow_f4_np(
        1675, 299, 295, 486, 8192, n_s4_23_entries=3145, baseline=g5120
    )
    arm_b = decompose_placement_flow_f4_np(
        1676, 337, 326, 483, 8192, n_s4_23_entries=3187, baseline=g5120
    )
    assert g5120.n_stayed_4th == 1376.0 and g5120.f4_total == 2128.0
    assert arm_a.n_stayed_4th == 1376.0 and arm_a.f4_total == 2157.0
    assert arm_b.n_stayed_4th == 1339.0 and arm_b.f4_total == 2148.0
    assert math.isclose(g5120.collapse_23_rate, 0.08312, abs_tol=1e-4)
    assert math.isclose(arm_a.collapse_23_rate, 0.09380, abs_tol=1e-4)
    assert math.isclose(arm_b.collapse_23_rate, 0.10229, abs_tol=1e-4)
    assert math.isclose(g5120.pl120_per_1pp_entry_reduction, 0.988, abs_tol=1e-3)

    assert arm_b.delta_components == (5.0, 42.0, 64.0, -7.0)
    assert arm_b.delta_f4 == 20.0 and arm_b.raw_avoid4_delta_pl120 is not None
    assert math.isclose(arm_b.raw_avoid4_delta_pl120, -120.0 * 20.0 / 8192.0, abs_tol=1e-15)
    assert math.isclose(arm_b.raw_avoid4_delta_pl120, -0.293, abs_tol=1e-3)
    assert arm_b.delta_collapse_23_pp is not None
    assert math.isclose(arm_b.delta_collapse_23_pp, 1.92, abs_tol=0.01)

    ps = decompose_phase_switch_np(-2.324, -1.100, -1.800, 0.200)
    assert ps.identity_abs_err <= 1e-14 and math.isclose(ps.g_pre + ps.g_late, ps.total_gain)
    assert math.isclose(ps.interaction, 0.776, abs_tol=1e-12)
    with pytest.raises(ValueError):
        decompose_placement_flow_f4_np(100, 101, 10, 5, 1000)
    with pytest.raises(ValueError):
        decompose_placement_flow_f4_np(100, 10, 10, 5, 0)


def test_audit_c1_c2_c3_c4_extreme_numerical_regressions() -> None:
    """Regressions for Wave-135A CRITICAL findings C1, C2, C3, C4 under `-W error`."""
    # C1: cancellation at u~1e10..1e18, subnormal prior b=[5e-324, 1.0], and u=±1e308.
    b2 = np.array([[0.5, 0.5]], dtype=np.float64)
    supp2 = np.array([[True, True]])
    p18, _, kl18, _ = _exp_tilt(b2, np.array([[0.0, 1.0e18]]), supp2)
    assert math.isclose(float(kl18[0]), math.log(2.0), rel_tol=1e-14)
    np.testing.assert_allclose(p18[0], [0.0, 1.0], atol=1e-15)
    p_ref, _, kl_ref, kb_ref = _exp_tilt(b2, np.array([[0.0, 0.5]]), supp2)
    p_hi, _, kl_hi, kb_hi = _exp_tilt(b2, np.array([[1.0e15, 1.0e15 + 0.5]]), supp2)
    np.testing.assert_allclose(p_hi, p_ref, atol=1e-14)
    assert math.isclose(float(kl_hi[0]), float(kl_ref[0]), rel_tol=1e-13)
    assert math.isclose(float(kb_hi[0]), float(kb_ref[0]), rel_tol=1e-13)

    b_sub = np.array([[5.0e-324, 1.0]], dtype=np.float64)
    p_sub, _, kl_sub, _ = _exp_tilt(b_sub, np.array([[745.5, 0.0]]), supp2)
    diff_sub = 745.5 + math.log(5.0e-324)
    exp_p0 = 1.0 / (1.0 + math.exp(-diff_sub))
    assert math.isclose(float(p_sub[0, 0]), exp_p0, rel_tol=1e-12)
    assert math.isclose(float(p_sub[0, 1]), 1.0 - exp_p0, rel_tol=1e-12)
    assert math.isfinite(float(kl_sub[0])) and float(kl_sub[0]) > 500.0

    for u_ext in (np.array([[0.0, 1.0e308]]), np.array([[-1.0e308, 1.0e308]])):
        pe, _, kle, _ = _exp_tilt(b2, u_ext, supp2)
        np.testing.assert_allclose(pe[0], [0.0, 1.0], atol=1e-15)
        assert math.isclose(float(kle[0]), math.log(2.0), rel_tol=1e-14)

    # C2: eps too small (1 - eps == 1) rejected; tau=1e308 / 1e-308 forward & inverse safe.
    with pytest.raises(ValueError):
        post_ep_inverse_logit_target_np(0.5, 0.4, tau=2.0, eps=5.55e-17)
    assert math.isclose(ep_1d_forward_moment_np(0.2, 0.7, tau=1.0e308), 0.7, abs_tol=1e-15)
    assert math.isclose(ep_1d_forward_moment_np(0.2, 0.7, tau=1.0e-308), 0.2, abs_tol=1e-15)
    assert math.isclose(post_ep_inverse_logit_target_np(0.2, 0.7, tau=1.0e308), 0.7, abs_tol=1e-15)
    assert math.isclose(
        post_ep_inverse_logit_target_np(0.2, 0.7, tau=1.0e-308, eps=1e-12),
        1.0 - 1.0e-12,
        abs_tol=1e-15,
    )
    assert math.isclose(
        post_ep_inverse_logit_target_np(0.7, 0.2, tau=1.0e-308, eps=1e-12), 1.0e-12, abs_tol=1e-15
    )

    # C3 & C4: extreme vector-tau and scalar-tau EP Jacobian (full-rank & rank-1 singular).
    mu2 = np.array([0.5, 0.5], dtype=np.float64)
    c_corr = np.array([[0.25, 0.10], [0.10, 0.25]], dtype=np.float64)
    rho = 0.4
    for t1, t2 in ((1e14, 1.0), (1e16, 1.0), (1e18, 1.0), (1e200, 1e100), (1e308, 1.0)):
        j_vec = ep_multievent_jacobian_np(c_corr, mu2, np.array([t1, t2], dtype=np.float64))
        if t2 >= 1e50:
            exp_j = np.diag([0.25, 0.25])
        else:
            denom = 1.0 + (1.0 - rho * rho) * t2
            exp_j = 0.25 * np.array(
                [[1.0, 0.0], [rho / denom, ((1.0 - rho * rho) * t2) / denom]], dtype=np.float64
            )
        np.testing.assert_allclose(j_vec, exp_j, atol=1e-12)

    c_sing = np.array([[0.25, 0.25], [0.25, 0.25]], dtype=np.float64)
    np.testing.assert_allclose(
        ep_multievent_jacobian_np(c_sing, mu2, 1.0e308),
        [[0.125, 0.125], [0.125, 0.125]],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        ep_multievent_jacobian_np(c_sing, mu2, np.array([1.0e308, 1.0e308])),
        [[0.125, 0.125], [0.125, 0.125]],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        ep_multievent_jacobian_np(c_sing, mu2, np.array([1.0e308, 1.0])),
        [[0.25, 0.0], [0.25, 0.0]],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        ep_multievent_jacobian_np(c_sing, mu2, np.array([5.0e307, 1.0e308])),
        [[1.0 / 12.0, 1.0 / 6.0], [1.0 / 12.0, 1.0 / 6.0]],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        ep_multievent_jacobian_np(c_sing, mu2, np.array([1.0e308, 1.0e100])),
        [[0.25, 0.0], [0.25, 0.0]],
        atol=1e-14,
    )


def test_audit_m1_to_m6_and_minor_regressions() -> None:
    """Regressions for Wave-135A MAJOR (M1-M6) and MINOR (m1-m2) findings under `-W error`."""
    # M1: indefinite cov rejected even when mu_i in {0, 1} or tau == 0; 1e308 cov safe.
    c_indef = np.array([[-0.5, 0.0], [0.0, 0.2]], dtype=np.float64)
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(c_indef, np.array([0.0, 0.5]), tau=2.0)
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(c_indef, np.array([0.5, 0.5]), tau=0.0)
    np.testing.assert_allclose(
        ep_multievent_jacobian_np(np.diag([1.0e308, 1.0e308]), np.array([0.5, 0.5]), tau=2.0),
        np.diag([0.25, 0.25]),
        atol=1e-14,
    )

    # M2: a1 == 0, a2 < 0 -> pairwise_interference; 1e-16-scale curves find exact p_star.
    assert decompose_3seat_saturation_np(0.0, 0.0, -1.0, -3.0).diagnosis == "pairwise_interference"
    assert decompose_3seat_saturation_np(0.0, 1e-16, 2e-16, 3e-16).p_star == 1.0
    assert math.isclose(
        decompose_3seat_saturation_np(0.0, 1e-16, 1e-16, 0.0).p_star, 0.5, abs_tol=1e-14
    )

    # M3: max-scaled pi_prior/weights, 1e200 grading SE, unsupported 1e308 slots, overflow guard.
    res_big = evaluate_four_selector_decomp_np(
        np.array([[1.0e308, 1.0e308, 0.0], [1.0e308, 1.0e308, 0.0]]),
        np.array([[0.0, 0.1, 1.0e308], [0.0, -0.1, -1.0e308]]),
        np.array([[[0.0, 0.0, 1.0e308]] * 3, [[0.0, 0.0, 1.0e308]] * 3]),
        np.array([[1.0e200, -1.0e200, 1.0e308], [-1.0e200, 1.0e200, -1.0e308]]),
        weights=np.array([1.0e308, 1.0e308]),
    )
    assert math.isfinite(res_big.se_mode_vs_greedy) and res_big.se_mode_vs_greedy > 1.0e199
    with pytest.raises(ValueError):
        evaluate_four_selector_decomp_np(
            np.array([[0.5, 0.5]]),
            np.array([[-1.0e308, 1.0e308]]),
            np.zeros((1, 3, 2)),
            np.zeros((1, 2)),
        )

    # M4: pi_full=1e308 rejected, teacher_pi_s=1e308 & ±1e308 CI safe, huge eta hits exact cap.
    with pytest.raises(ValueError):
        build_verified_action_tilt_target_np(
            np.array([1.0e308, 1.0e308]),
            np.array([0, 1]),
            np.array([0.5, 0.5]),
            np.zeros(2),
            np.zeros(2),
        )
    pi_m4 = np.array([0.4, 0.3, 0.3], dtype=np.float64)
    res_m4_sc = build_verified_action_tilt_target_np(
        pi_m4,
        np.array([0, 1]),
        np.array([1.0e308, 1.0e308]),
        np.array([-1.0e308, 0.1]),
        np.array([1.0e308, 0.2]),
    )
    assert math.isfinite(res_m4_sc.verified_lower_bound_full)
    for huge_eta in (1.0e18, 1.0e25, 1.0e308):
        res_eta = build_verified_action_tilt_target_np(
            pi_m4,
            np.array([0, 1]),
            np.array([0.05, 0.95]),
            np.array([-0.5, 0.5]),
            np.array([-0.1, 0.9]),
            eta=huge_eta,
            max_kl=0.01,
            max_tv=0.5,
        )
        assert res_eta.kl_full <= 0.01 + 1e-15 and abs(res_eta.kl_full - 0.01) < 1e-10
        assert res_eta.tv_full <= 0.5

    # M5: baseline type check, disjoint count bounds, and -120 * (f4 / ng) overflow guard.
    with pytest.raises(TypeError):
        decompose_placement_flow_f4_np(10, 2, 3, 4, 100, baseline="invalid")  # type: ignore[arg-type]
    for bad_args in (
        (101, 0, 0, 0, 100, None),
        (60, 0, 50, 0, 100, None),
        (60, 0, 20, 30, 100, None),
        (60, 0, 10, 0, 100, 50),
        (60, 0, 10, 15, 100, 30),
    ):
        with pytest.raises(ValueError):
            decompose_placement_flow_f4_np(*bad_args[:5], n_s4_23_entries=bad_args[5])
    big_f4 = decompose_placement_flow_f4_np(1.0e307, 0.0, 0.0, 0.0, 1.0e308)
    assert math.isclose(big_f4.raw_avoid4_pl120, -12.0, rel_tol=1e-14)

    # M6: mixed-bool sequences & longdouble("1e400") under -W error.
    with pytest.raises(TypeError):
        evaluate_four_selector_decomp_np(
            [[True, 0.5]],  # type: ignore[arg-type]
            np.zeros((1, 2)),
            np.zeros((1, 3, 2)),
            np.zeros((1, 2)),
        )
    with pytest.raises(TypeError):
        build_verified_action_tilt_target_np(
            pi_m4,
            [True, 0],
            np.array([0.5, 0.5]),
            np.zeros(2),
            np.zeros(2),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        ep_1d_forward_moment_np(np.array([np.longdouble("1e400")]), np.array([0.5]))

    # m1 & m2: 10**400 scalar OverflowError -> ValueError; phase-switch & 3-seat overflow guards.
    with pytest.raises(ValueError):
        decompose_phase_switch_np(10**400, 0.0, 0.0, 0.0)
    ps_big = decompose_phase_switch_np(0.0, 1.0e308, 0.0, 1.0e308)
    assert math.isclose(ps_big.g_pre, 1.0e308, rel_tol=1e-14) and ps_big.g_late == 0.0
    with pytest.raises(ValueError):
        decompose_phase_switch_np(-1.0e308, 1.0e308, 0.0, 0.0)
    with pytest.raises(ValueError):
        decompose_3seat_saturation_np(0.0, 1.0e308, -1.0e308, 0.0)
    with pytest.raises(ValueError):
        decompose_3seat_saturation_np(0.0, 1.0, 2.0, 3.0, se2=1.0e308)


def test_audit_r1_to_r5_residual_regressions() -> None:
    """Regressions for Wave-135A residual findings R1-R5 under `python -B -W error`."""
    # R1: 3x3 rank-2 cov across multi-scale & 3-scale extreme tau vectors.
    c3 = np.array([[0.25, 0.25, 0.10], [0.25, 0.25, 0.10], [0.10, 0.10, 0.25]], dtype=np.float64)
    mu3 = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    rho, omr2 = 0.4, 1.0 - 0.16
    r1_cases = (
        (1e13, 1e13, 1.0),
        (1e15, 1e15, 1.0),
        (1e20, 1e20, 1.0),
        (1e20, 2e20, 1.0),
        (1e308, 1e308, 1.0),
        (5e307, 1e308, 1.0),
        (1e308, 1e150, 1.0),
    )
    for t0, t1, t2 in r1_cases:
        j = ep_multievent_jacobian_np(c3, mu3, np.array([t0, t1, t2], dtype=np.float64))
        tm = max(t0, t1, t2)
        a, b, c = t0 / tm, t1 / tm, t2 / tm
        ab = a + b
        det_s = (1.0 / tm) + ab + c + omr2 * ab * t2
        r01 = [a * (1.0 + omr2 * t2) / det_s, b * (1.0 + omr2 * t2) / det_s, (rho * c) / det_s]
        r2 = [(rho * a) / det_s, (rho * b) / det_s, (c + omr2 * ab * t2) / det_s]
        np.testing.assert_allclose(j, 0.25 * np.array([r01, r01, r2]), atol=1e-12)

    # R2: subnormal min_var=1e-320 / mu=5e-320 fails closed with ValueError (zero warnings).
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(
            np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([5.0e-320, 0.5]), min_var=1.0e-320
        )

    # R3: finite inputs producing infinite piKL diagnostics fail closed with ValueError.
    with pytest.raises(ValueError):
        evaluate_four_selector_decomp_np(
            np.array([[0.2, 0.4, 0.4]]),
            np.array([[0.0, -1.0e308, 1.0e308]]),
            np.zeros((1, 3, 3)),
            np.zeros((1, 3)),
            lam_pikl=1.0,
        )

    # R4: shift-invariant tie tolerance returns p_star=1.0 under 1e6 offset.
    shifted = decompose_3seat_saturation_np(1.0e6, 1.0e6 + 2e-10, 1.0e6 + 4e-10, 1.0e6 + 6e-10)
    assert shifted.p_star == 1.0

    # R5: beta == 0.0 underflow implies exact zero tilt (kl_full == 0.0, q_s == pi_s).
    pi_r5 = np.array([0.4, 0.3, 0.3], dtype=np.float64)
    res_r5 = build_verified_action_tilt_target_np(
        pi_r5,
        np.array([0, 1]),
        np.array([0.05, 0.95]),
        np.array([-0.5, 0.5]),
        np.array([-0.1, 0.9]),
        eta=1.0e308,
        max_kl=1.0e-100,
        max_tv=0.5,
    )
    assert res_r5.beta == 0.0 and res_r5.kl_full == 0.0 and res_r5.tv_full == 0.0
    np.testing.assert_array_equal(res_r5.q_full, pi_r5)


def test_audit_r6_factor_space_rotated_rank_deficient_and_near_singular() -> None:
    """R6 regressions: zero-subtraction factor-space Woodbury on rotated rank-1/2 & near-singular."""
    mu3 = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    d_var3 = mu3 * (1.0 - mu3)

    # Rotated rank-1: exact closed-form J = (v v^T diag(t)) / (1 + sum_k t_k v_k^2 / d_k).
    for vec in (np.array([0.3, 0.1, 0.4]), np.array([0.3, 0.2, 0.4])):
        c_r1 = np.outer(vec, vec)
        for tau_v in (np.array([1.0e308, 1.0e20, 1.0]), np.array([1.0e25, 1.0e18, 1.0])):
            j = ep_multievent_jacobian_np(c_r1, mu3, tau_v)
            tm = float(np.max(tau_v))
            t_s = tau_v / tm
            denom_s = (1.0 / tm) + float(np.sum(t_s * (vec * vec) / d_var3))
            j_exact = np.outer(vec, vec * t_s) / denom_s
            np.testing.assert_allclose(j, j_exact, atol=1e-12)
            assert bool(np.all(np.diag(j) >= -1e-15)) and bool(np.all(np.diag(j) <= d_var3 + 1e-15))
            # Sub-epsilon J[1, 1] is exact (no phantom ~0.25 roundoff dust).
            assert float(j[1, 1]) < 1.0e-6

    # Rotated rank-2 3x3 at [1e308, 1e150, 1e20]: exact 2-column dominance, zero phantom J[:, 2].
    rng = np.random.default_rng(135)
    a_r2 = rng.normal(0.0, 0.3, size=(3, 2))
    c_r2 = a_r2 @ a_r2.T
    j_r2 = ep_multievent_jacobian_np(c_r2, mu3, np.array([1.0e308, 1.0e150, 1.0e20]))
    assert bool(np.all(np.isfinite(j_r2)))
    assert bool(np.all(np.diag(j_r2) >= -1e-15)) and bool(np.all(np.diag(j_r2) <= d_var3 + 1e-15))
    # Coords 0 and 1 span the entire rank-2 range with 1e308, 1e150 >> 1e20 -> column 2 is ~0.
    assert float(np.max(np.abs(j_r2[:, 2]))) < 1.0e-12
    assert math.isclose(float(j_r2[0, 0]), 0.25, abs_tol=1e-12)
    assert math.isclose(float(j_r2[1, 1]), 0.25, abs_tol=1e-12)
    assert math.isclose(float(j_r2[2, 2]), 0.0, abs_tol=1e-12)

    # Near-singular rho = 1 - 1e-12 at [1e308, 1e20] and [1e308, 1e-308].
    mu2 = np.array([0.5, 0.5], dtype=np.float64)
    rho_ns = 1.0 - 1.0e-12
    c_ns = 0.25 * np.array([[1.0, rho_ns], [rho_ns, 1.0]], dtype=np.float64)
    j_ns_hi = ep_multievent_jacobian_np(c_ns, mu2, np.array([1.0e308, 1.0e20]))
    # Residual variance 1 - rho^2 ~ 2e-12 times tau2 = 1e20 is ~2e8 >> 1 -> both coords pinned!
    np.testing.assert_allclose(j_ns_hi, np.diag([0.25, 0.25]), atol=1e-7)
    j_ns_lo = ep_multievent_jacobian_np(c_ns, mu2, np.array([1.0e308, 1.0e-308]))
    np.testing.assert_allclose(j_ns_lo, [[0.25, 0.0], [0.25 * rho_ns, 0.0]], atol=1e-12)

    # 4x4 rotated rank-2 across 4 extreme scales [1e308, 1e200, 1e100, 1.0]: exact 16-digit decay.
    b4 = rng.normal(0.0, 0.3, size=(2, 2))
    a4 = np.vstack([b4, 0.7 * b4[0] - 1.3 * b4[1], -0.4 * b4[0] + 0.9 * b4[1]])
    j4 = ep_multievent_jacobian_np(a4 @ a4.T, np.full(4, 0.5), np.array([1e308, 1e200, 1e100, 1.0]))
    assert math.isclose(float(j4[0, 0]), 0.25, abs_tol=1e-12)
    assert math.isclose(float(j4[1, 1]), 0.25, abs_tol=1e-12)
    assert float(np.max(np.abs(j4[:, 2:]))) < 1.0e-99
