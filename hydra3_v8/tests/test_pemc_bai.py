"""Fast CPU pytest suite for `hydra3_v8.pemc_bai` (PEMC & Paired-CRN EB-TC_eps)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.pemc_bai import (  # noqa: E402
    PairedCrnEbTcAllocator,
    pemc_estimate_action_values,
    simulate_fixed_sh_vs_ebtc,
)


def _brute_force_loo_pemc(
    f: np.ndarray,
    gc: np.ndarray,
    gl: np.ndarray,
    p_n: np.ndarray,
    p_l: np.ndarray,
    shrink_prior_n: float,
    apply_shrinkage: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference O(M * n^2) weighted LOO PEMC to cross-check vectorized O(M * n) code."""
    m_arms, n_c = f.shape
    n_eff = 1.0 / float(np.sum(p_n * p_n))
    n_eff_l = 1.0 / float(np.sum(p_l * p_l))
    finite_n_scale = n_eff_l / (n_eff_l + n_eff)
    g_l_mean = gl @ p_l
    q_out = np.zeros((m_arms,), dtype=np.float64)
    beta_out = np.zeros((m_arms,), dtype=np.float64)
    for a in range(m_arms):
        betas_i = np.zeros((n_c,), dtype=np.float64)
        for i in range(n_c):
            mask = np.ones((n_c,), dtype=bool)
            mask[i] = False
            w_sub = p_n[mask]
            w_max = float(np.max(w_sub)) if w_sub.size > 0 else 0.0
            if w_max <= 0.0:
                continue
            u = w_sub / w_max
            u /= float(np.sum(u))
            n_eff_i = 1.0 / float(np.sum(u * u))
            dof_i = max(n_eff_i - 1.0, 0.0)
            fm = float(np.dot(u, f[a, mask]))
            gm = float(np.dot(u, gc[a, mask]))
            df_i = f[a, mask] - fm
            dg_i = gc[a, mask] - gm
            s_gg_i = max(0.0, float(np.dot(u, dg_i * dg_i)))
            s_ff_i = max(0.0, float(np.dot(u, df_i * df_i)))
            s_fg_i = float(np.dot(u, df_i * dg_i))
            sd_f, sd_g = math.sqrt(s_ff_i), math.sqrt(s_gg_i)
            if dof_i > 2.0 + 1.0e-12 and sd_g > 1.0e-13 * abs(gm) and sd_g > 1.0e-150:
                b_ols = (s_fg_i / sd_g) / sd_g
                if not apply_shrinkage:
                    betas_i[i] = finite_n_scale * b_ols
                else:
                    den_r = sd_f * sd_g
                    r_val = min(1.0, max(-1.0, s_fg_i / den_r)) if den_r > 0.0 else 0.0
                    r2 = r_val * r_val
                    dof_e = max(dof_i - 2.0, 0.0)
                    den = dof_e * r2 + (1.0 - r2) + shrink_prior_n / (dof_e + 1.0)
                    sh = (dof_e * r2) / den if den > 0.0 else 0.0
                    betas_i[i] = finite_n_scale * sh * b_ols
        q_out[a] = float(np.dot(p_n, f[a] - betas_i * (gc[a] - g_l_mean[a])))
        beta_out[a] = float(np.dot(p_n, betas_i))
    return q_out, beta_out


def test_pemc_exact_unbiasedness_under_massive_nonlinear_proxy_bias() -> None:
    """Test 1: Cross-fitted PEMC has zero bias across 2,000 trials despite +50 nonlinear bias."""
    rng = np.random.default_rng(11401)
    n_trials = 2000
    m_arms, n_c, n_l = 3, 24, 128
    q_true = np.array([-0.25, 0.10, 0.42], dtype=np.float64)
    sigmas = np.array([0.35, 0.50, 0.20], dtype=np.float64)

    est_pemc = np.empty((n_trials, m_arms), dtype=np.float64)
    est_raw = np.empty((n_trials, m_arms), dtype=np.float64)
    for t in range(n_trials):
        z_c = rng.standard_normal((m_arms, n_c))
        f_c = q_true[:, None] + sigmas[:, None] * z_c
        g_c = (
            50.0
            + 1.3 * f_c
            + sigmas[:, None]
            * (
                0.45 * (z_c * z_c)
                + 0.6 * np.sin(2.0 * z_c)
                + 0.5 * rng.standard_normal((m_arms, n_c))
            )
        )
        z_l = rng.standard_normal((m_arms, n_l))
        f_l = q_true[:, None] + sigmas[:, None] * z_l
        g_l = (
            50.0
            + 1.3 * f_l
            + sigmas[:, None]
            * (
                0.45 * (z_l * z_l)
                + 0.6 * np.sin(2.0 * z_l)
                + 0.5 * rng.standard_normal((m_arms, n_l))
            )
        )
        res = pemc_estimate_action_values(f_c, g_c, g_l, beta_mode="cross_fit", shrink_prior_n=4.0)
        est_pemc[t] = res.q_pemc
        est_raw[t] = res.q_raw
        if t == 0:
            p_n, p_l = np.full(n_c, 1.0 / n_c), np.full(n_l, 1.0 / n_l)
            q_ref, b_ref = _brute_force_loo_pemc(f_c, g_c, g_l, p_n, p_l, 4.0)
            np.testing.assert_allclose(res.q_pemc, q_ref, atol=1.0e-12, rtol=1.0e-12)
            np.testing.assert_allclose(res.beta, b_ref, atol=1.0e-12, rtol=1.0e-12)

    bias = np.mean(est_pemc, axis=0) - q_true
    se = np.std(est_pemc, axis=0, ddof=1) / math.sqrt(n_trials)
    assert bool(np.all(np.abs(bias) < 3.0 * se)), f"bias={bias}, 3*SE={3.0 * se}"
    var_ratio = np.var(est_raw, axis=0, ddof=1) / np.var(est_pemc, axis=0, ddof=1)
    assert bool(np.all(var_ratio > 1.35)), f"Expected variance reduction > 1.35x, got {var_ratio}"


def test_pemc_lemma5_variance_reduction_and_pair_diff_var() -> None:
    """Test 2: At rho=0.70, n=32, N=256, verify Var(q_raw)/Var(q_pemc) >= 1.65x (>40% drop)."""
    rng = np.random.default_rng(11402)
    n_trials = 5000
    m_arms, n_c, n_l = 3, 32, 256
    rho, rho_crn = 0.70, 0.60
    c_crn, c_arm, c_cv = math.sqrt(rho_crn), math.sqrt(1.0 - rho_crn), math.sqrt(1.0 - rho * rho)
    sigmas = np.array([0.45, 0.30, 0.15], dtype=np.float64)
    q_true = np.array([0.05, 0.00, -0.04], dtype=np.float64)

    q_raw_all = np.empty((n_trials, m_arms), dtype=np.float64)
    q_pemc_all = np.empty((n_trials, m_arms), dtype=np.float64)
    var_pemc_hat = np.empty((n_trials, m_arms), dtype=np.float64)
    pair_var_hat = np.empty((n_trials, m_arms, m_arms), dtype=np.float64)

    for t in range(n_trials):
        u_c = rng.standard_normal((1, n_c))
        f_c = q_true[:, None] + sigmas[:, None] * (
            c_crn * u_c + c_arm * rng.standard_normal((m_arms, n_c))
        )
        g_c = rho * (f_c - q_true[:, None]) + c_cv * sigmas[:, None] * rng.standard_normal(
            (m_arms, n_c)
        )
        u_l = rng.standard_normal((1, n_l))
        f_l = q_true[:, None] + sigmas[:, None] * (
            c_crn * u_l + c_arm * rng.standard_normal((m_arms, n_l))
        )
        g_l = rho * (f_l - q_true[:, None]) + c_cv * sigmas[:, None] * rng.standard_normal(
            (m_arms, n_l)
        )
        res = pemc_estimate_action_values(f_c, g_c, g_l, beta_mode="cross_fit", shrink_prior_n=4.0)
        q_raw_all[t], q_pemc_all[t] = res.q_raw, res.q_pemc
        var_pemc_hat[t], pair_var_hat[t] = res.var_pemc, res.pair_diff_var

    emp_var_raw = np.var(q_raw_all, axis=0, ddof=1)
    emp_var_pemc = np.var(q_pemc_all, axis=0, ddof=1)
    emp_vrf = emp_var_raw / emp_var_pemc
    assert bool(np.all(emp_vrf >= 1.65)), f"Empirical VRF {emp_vrf} < 1.65x"

    np.testing.assert_allclose(np.mean(var_pemc_hat, axis=0), emp_var_pemc, rtol=0.15)
    emp_pair_01 = float(np.var(q_pemc_all[:, 0] - q_pemc_all[:, 1], ddof=1))
    assert abs(float(np.mean(pair_var_hat[:, 0, 1])) - emp_pair_01) / emp_pair_01 < 0.15
    assert bool(np.allclose(pair_var_hat[:, 0, 1], pair_var_hat[:, 1, 0]))
    assert bool(np.all(np.diagonal(pair_var_hat, axis1=1, axis2=2) == 0.0))


def test_weighted_world_pemc_parity_and_unbiasedness() -> None:
    """Test 3: Non-uniform weights remain unbiased and uniform weights match unweighted."""
    rng = np.random.default_rng(11403)
    m_arms, n_c, n_l = 4, 28, 160

    f0 = rng.standard_normal((m_arms, n_c))
    gc0 = 12.0 + 0.7 * f0 + 0.5 * rng.standard_normal((m_arms, n_c))
    gl0 = 12.0 + 0.7 * rng.standard_normal((m_arms, n_l)) + 0.5 * rng.standard_normal((m_arms, n_l))
    u_n, u_l = np.full(n_c, 1.0 / n_c), np.full(n_l, 1.0 / n_l)
    for mode in ("cross_fit", "shrunk_ols", "fixed_1"):
        r_none = pemc_estimate_action_values(f0, gc0, gl0, beta_mode=mode)
        r_unif = pemc_estimate_action_values(f0, gc0, gl0, w_n=u_n, w_N=u_l, beta_mode=mode)
        for field in (
            "q_pemc",
            "q_raw",
            "beta",
            "rho",
            "var_raw",
            "var_pemc",
            "variance_reduction_factor",
            "pair_diff_var",
        ):
            np.testing.assert_allclose(
                getattr(r_unif, field), getattr(r_none, field), atol=1.0e-12, rtol=1.0e-12
            )

    raw_wn = np.exp(rng.standard_normal(n_c) * 0.75)
    w_n = raw_wn / float(np.sum(raw_wn))
    raw_wl = np.exp(rng.standard_normal(n_l) * 0.75)
    w_l = raw_wl / float(np.sum(raw_wl))

    r_w0 = pemc_estimate_action_values(f0, gc0, gl0, w_n=w_n, w_N=w_l, beta_mode="cross_fit")
    q_ref, b_ref = _brute_force_loo_pemc(f0, gc0, gl0, w_n, w_l, 4.0)
    np.testing.assert_allclose(r_w0.q_pemc, q_ref, atol=1.0e-12, rtol=1.0e-12)
    np.testing.assert_allclose(r_w0.beta, b_ref, atol=1.0e-12, rtol=1.0e-12)

    n_trials = 2000
    q_true = np.array([0.3, -0.1, 0.0, -0.4], dtype=np.float64)
    q_mc = np.empty((n_trials, m_arms), dtype=np.float64)
    for t in range(n_trials):
        zc = rng.standard_normal((m_arms, n_c))
        fc = q_true[:, None] + 0.4 * zc
        gc = 25.0 + 0.9 * fc + 0.3 * (zc * zc) + 0.3 * rng.standard_normal((m_arms, n_c))
        zl = rng.standard_normal((m_arms, n_l))
        fl = q_true[:, None] + 0.4 * zl
        gl = 25.0 + 0.9 * fl + 0.3 * (zl * zl) + 0.3 * rng.standard_normal((m_arms, n_l))
        q_mc[t] = pemc_estimate_action_values(
            fc, gc, gl, w_n=w_n, w_N=w_l, beta_mode="cross_fit"
        ).q_pemc

    bias = np.mean(q_mc, axis=0) - q_true
    se = np.std(q_mc, axis=0, ddof=1) / math.sqrt(n_trials)
    assert bool(np.all(np.abs(bias) < 3.0 * se)), f"Weighted bias={bias}, 3*SE={3.0 * se}"


def test_heteroscedastic_mahjong_bai_beats_fixed_sh() -> None:
    """Test 4: Paired-CRN EB-TC_eps + PEMC beats cumulative SH by >=30% lower simple regret."""
    # 1. M=6 canonical 32+32 cumulative SH (32*6 + 32*2 = 256 total arm-rollouts).
    s6 = simulate_fixed_sh_vs_ebtc(
        n_trials=500,
        arm_means=(0.00, -0.05, 0.045, -0.015, -0.08, -0.09),
        arm_sigmas=(0.05, 0.05, 0.45, 0.45, 0.45, 0.06),
        bimodal_mask=(False, False, True, True, True, False),
        rho_crn=0.65,
        rho_cv=0.70,
        n_gt_worlds=512,
        n_proxy=256,
        sh_stage0_k=32,
        sh_stage1_k=32,
        batch_k=8,
        n_init=8,
        eps_slack=0.015,
        seed=11404,
    )
    assert s6.sh_rollouts == 256 and s6.ebtc_rollouts == 256
    assert s6.regret_reduction_pct >= 30.0, f"M=6 regret reduction {s6.regret_reduction_pct:.1f}%"
    assert s6.ebtc_top1_acc > s6.sh_top1_acc

    # 2. M=4 exact 32*4 + 32*2 = 192 total arm-rollouts.
    s4 = simulate_fixed_sh_vs_ebtc(
        n_trials=800,
        arm_means=(0.00, -0.06, 0.045, -0.015),
        arm_sigmas=(0.05, 0.05, 0.45, 0.45),
        bimodal_mask=(False, False, True, True),
        rho_crn=0.65,
        rho_cv=0.70,
        n_gt_worlds=512,
        n_proxy=256,
        sh_stage0_k=32,
        sh_stage1_k=32,
        batch_k=8,
        n_init=8,
        eps_slack=0.015,
        seed=11405,
    )
    assert s4.sh_rollouts == 192 and s4.ebtc_rollouts == 192
    assert s4.regret_reduction_pct >= 30.0, f"M=4 regret reduction {s4.regret_reduction_pct:.1f}%"
    assert s4.ebtc_top1_acc > s4.sh_top1_acc

    # 3. M=4 exact 32*4 + 64*2 = 256 total arm-rollouts.
    s4_256 = simulate_fixed_sh_vs_ebtc(
        n_trials=500,
        arm_means=(0.00, -0.06, 0.045, -0.015),
        arm_sigmas=(0.05, 0.05, 0.45, 0.45),
        bimodal_mask=(False, False, True, True),
        rho_crn=0.65,
        rho_cv=0.70,
        n_gt_worlds=512,
        n_proxy=256,
        sh_stage0_k=32,
        sh_stage1_k=64,
        batch_k=8,
        n_init=8,
        eps_slack=0.015,
        seed=11408,
    )
    assert s4_256.sh_rollouts == 256 and s4_256.ebtc_rollouts == 256
    assert s4_256.regret_reduction_pct >= 30.0
    assert s4_256.ebtc_top1_acc > s4_256.sh_top1_acc

    # 4. Tail budget utilization (128/128), heteroscedastic focus, and KL-prior anchoring.
    rng = np.random.default_rng(11406)
    n_p = 256
    f_all = np.vstack(
        [
            -0.12 + 0.05 * rng.standard_normal(n_p),
            0.00 + 0.45 * rng.standard_normal(n_p),
            0.02 + 0.45 * rng.standard_normal(n_p),
        ]
    )
    g_all = 0.7 * f_all + 0.2 * rng.standard_normal((3, n_p))
    g_l = 0.7 * np.array([[-0.12], [0.00], [0.02]]) + 0.45 * rng.standard_normal((3, n_p))
    g_l[0] = -0.084 + 0.05 * rng.standard_normal(n_p)

    def _eval_sim(
        arms: tuple[int, ...], slices: tuple[tuple[int, int], ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        fb = np.stack([f_all[a, ws:we] for a, (ws, we) in zip(arms, slices)], axis=0)
        gb = np.stack([g_all[a, ws:we] for a, (ws, we) in zip(arms, slices)], axis=0)
        return fb, gb

    res_alloc = PairedCrnEbTcAllocator(g_l, budget=128, batch_k=8, n_init=8).run(_eval_sim)
    assert res_alloc.total_rollouts == 128
    assert int(res_alloc.arm_counts[0]) == 8
    assert int(res_alloc.arm_counts[1]) > int(res_alloc.arm_counts[0])
    assert int(res_alloc.arm_counts[2]) > int(res_alloc.arm_counts[0])

    log_prior = np.array([math.log(0.95), math.log(0.025), math.log(0.025)], dtype=np.float64)
    res_kl = PairedCrnEbTcAllocator(
        g_l, budget=64, batch_k=8, n_init=8, log_prior=log_prior, tau=0.25
    ).run(_eval_sim)
    assert res_kl.best_arm == 0


def test_edge_cases_m1_m2_zero_var_and_n_eq_n() -> None:
    """Test 5: Edge cases M=1, M=2, Var(g)==0, Var(f)==0, N==n, N<n, tiny n, and validation."""
    rng = np.random.default_rng(11407)

    # 1. M = 1 (PEMC + allocator).
    f1 = rng.standard_normal((1, 16))
    g1_c = 0.8 * f1 + 0.3 * rng.standard_normal((1, 16))
    g1_l = rng.standard_normal((1, 64))
    r1 = pemc_estimate_action_values(f1, g1_c, g1_l)
    assert r1.q_pemc.shape == (1,) and r1.pair_diff_var.shape == (1, 1)
    assert float(r1.pair_diff_var[0, 0]) == 0.0 and bool(np.isfinite(r1.q_pemc[0]))

    alloc1 = PairedCrnEbTcAllocator(g1_l, budget=32, batch_k=8, n_init=8)
    b0 = alloc1.next_batch()
    assert b0 is not None and b0.is_warm_start and b0.arms == (0,)
    alloc1.observe(b0, f1[:, :8], g1_c[:, :8])
    assert alloc1.next_batch() is None
    assert alloc1.result().best_arm == 0 and alloc1.result().total_rollouts == 8

    # 2. M = 2 (general + symmetric positive-CRN with disjoint g_large).
    f2 = np.vstack([0.2 + 0.3 * rng.standard_normal(64), -0.1 + 0.3 * rng.standard_normal(64)])
    g2_c = 0.7 * f2 + 0.3 * rng.standard_normal((2, 64))
    g2_l = 0.7 * np.array([[0.2], [-0.1]]) + 0.4 * rng.standard_normal((2, 64))
    res2 = PairedCrnEbTcAllocator(g2_l, budget=64, batch_k=8, n_init=8).run(
        lambda arms, sl: (
            np.stack([f2[a, s:e] for a, (s, e) in zip(arms, sl)]),
            np.stack([g2_c[a, s:e] for a, (s, e) in zip(arms, sl)]),
        )
    )
    assert res2.total_rollouts == 64 and res2.best_arm == 0
    assert bool(np.all((res2.arm_counts >= 8) & (res2.arm_counts % 8 == 0)))

    z_sym_c = rng.standard_normal(64)
    z_sym_l = rng.standard_normal(64)
    f2_sym = np.vstack([0.2 + 0.3 * z_sym_c, -0.1 + 0.3 * z_sym_c])
    g2_sym_c = 0.7 * f2_sym
    g2_sym_l = 0.7 * np.vstack([0.2 + 0.3 * z_sym_l, -0.1 + 0.3 * z_sym_l])
    res2_sym = PairedCrnEbTcAllocator(g2_sym_l, budget=64, batch_k=8, n_init=8).run(
        lambda arms, sl: (
            np.stack([f2_sym[a, s:e] for a, (s, e) in zip(arms, sl)]),
            np.stack([g2_sym_c[a, s:e] for a, (s, e) in zip(arms, sl)]),
        )
    )
    assert res2_sym.arm_counts.tolist() == [32, 32] and res2_sym.best_arm == 0

    # 3. Constant zero-variance proxy (Var(g) == 0) and constant rollout (Var(f) == 0).
    f_zv = np.vstack([rng.standard_normal(20), np.full(20, 3.5)])
    g_zv_c, g_zv_l = np.full((2, 20), 7.0), np.full((2, 64), 7.0)
    for mode in ("cross_fit", "shrunk_ols", "fixed_1"):
        rz = pemc_estimate_action_values(f_zv, g_zv_c, g_zv_l, beta_mode=mode)
        assert bool(np.all(np.isfinite(rz.q_pemc))) and bool(np.all(np.isfinite(rz.var_pemc)))
        np.testing.assert_allclose(rz.q_pemc, rz.q_raw, atol=1.0e-13)
        np.testing.assert_allclose(rz.rho, np.zeros(2), atol=1.0e-13)
        np.testing.assert_allclose(rz.variance_reduction_factor, np.ones(2), atol=1.0e-13)
        if mode != "fixed_1":
            np.testing.assert_allclose(rz.beta, np.zeros(2), atol=1.0e-13)

    # 4. Disjoint N==n, N<n (allowed!), N==1, and g_large_includes_coupled=True with N==n.
    for n_eq in (1, 2, 3, 4, 16):
        fe = rng.standard_normal((2, n_eq))
        ge_c = 0.8 * fe + 0.3 * rng.standard_normal((2, n_eq))
        ge_l = rng.standard_normal((2, n_eq))
        for mode in ("cross_fit", "shrunk_ols", "fixed_1"):
            re = pemc_estimate_action_values(fe, ge_c, ge_l, beta_mode=mode)
            assert bool(np.all(np.isfinite(re.q_pemc))) and bool(np.all(re.pair_diff_var >= 0.0))
            re_inc = pemc_estimate_action_values(
                fe, ge_c, ge_c, beta_mode=mode, g_large_includes_coupled=True
            )
            np.testing.assert_allclose(re_inc.q_pemc, re_inc.q_raw, atol=1.0e-13)
            np.testing.assert_allclose(re_inc.beta, np.zeros(2), atol=1.0e-13)
    # Disjoint N < n (e.g. N=1, N=8 with n=16) is valid when g_large_includes_coupled=False.
    r_small_l = pemc_estimate_action_values(f1, g1_c, g1_l[:, :8])
    r_one_l = pemc_estimate_action_values(f1, g1_c, g1_l[:, :1])
    assert bool(np.isfinite(r_small_l.q_pemc[0])) and bool(np.isfinite(r_one_l.q_pemc[0]))

    # 5. Validation errors.
    with pytest.raises(ValueError):
        pemc_estimate_action_values(f1, g1_c, g1_l[:, :8], g_large_includes_coupled=True)
    with pytest.raises(ValueError):
        pemc_estimate_action_values(f1, g1_c, g1_l, w_n=np.full(16, -1.0))
    with pytest.raises(ValueError):
        pemc_estimate_action_values(f1, g1_c, g1_l, beta_mode="invalid")  # type: ignore[arg-type]


def test_audit_p0_disjoint_vs_combined_bank_and_max_arm_rollouts() -> None:
    """P0-1: Bimodal nonlinear proxy is unbiased under disjoint & g_large_includes_coupled=True."""
    rng = np.random.default_rng(11601)
    n_trials, n_c, n_extra = 2000, 16, 48
    p_deal = 0.18
    deal_v, safe_v = -math.sqrt((1.0 - p_deal) / p_deal), math.sqrt(p_deal / (1.0 - p_deal))
    q_disj = np.empty(n_trials, dtype=np.float64)
    q_comb = np.empty(n_trials, dtype=np.float64)
    for t in range(n_trials):
        raw = np.where(rng.random((1, n_c + n_extra)) < p_deal, deal_v, safe_v)
        f_all = 0.15 + 0.45 * raw + 0.10 * rng.standard_normal((1, n_c + n_extra))
        g_all = 50.0 + f_all + 0.8 * (f_all * f_all) + 0.2 * rng.standard_normal((1, n_c + n_extra))
        r_d = pemc_estimate_action_values(f_all[:, :n_c], g_all[:, :n_c], g_all[:, n_c:])
        r_c = pemc_estimate_action_values(
            f_all[:, :n_c], g_all[:, :n_c], g_all, g_large_includes_coupled=True
        )
        np.testing.assert_allclose(r_c.q_pemc, r_d.q_pemc, atol=1.0e-14)
        q_disj[t], q_comb[t] = r_d.q_pemc[0], r_c.q_pemc[0]

    bias = float(np.mean(q_comb) - 0.15)
    se = float(np.std(q_comb, ddof=1) / math.sqrt(n_trials))
    assert abs(bias) < 3.0 * se, f"Bimodal nonlinear bias={bias:.5f}, 3*SE={3.0 * se:.5f}"

    # Decoupled max_arm_rollouts: n_large=16 must NOT cap arm rollouts below budget=128.
    gl_small = rng.standard_normal((2, 16))
    f_big = np.vstack([0.1 + 0.4 * rng.standard_normal(128), 0.0 + 0.4 * rng.standard_normal(128)])
    g_big = 0.7 * f_big + 0.2 * rng.standard_normal((2, 128))
    res_uncapped = PairedCrnEbTcAllocator(gl_small, budget=128, batch_k=8, n_init=8).run(
        lambda arms, sl: (
            np.stack([f_big[a, s:e] for a, (s, e) in zip(arms, sl)]),
            np.stack([g_big[a, s:e] for a, (s, e) in zip(arms, sl)]),
        )
    )
    assert res_uncapped.total_rollouts == 128
    assert int(np.max(res_uncapped.arm_counts)) > 16


def test_audit_p0_residual_variance_prior_beats_explained_proxy_variance() -> None:
    """P0-2: High-residual-variance noisy arm gets MORE rollouts than accurate high-Var(g) arm."""
    rng = np.random.default_rng(11602)
    n_trials = 40
    arm0_tot = arm1_tot = 0
    for _ in range(n_trials):
        n_st, n_l = 160, 256
        # Arm 0: accurate proxy (Var(g)=1.0, sd_res=0.05). Arm 1: noisy proxy (Var(g)=0.05^2, sd_res=0.45).
        g0_c, g0_l = rng.standard_normal(n_st), rng.standard_normal(n_l)
        f0_c = g0_c + 0.05 * rng.standard_normal(n_st)
        g1_c, g1_l = 0.05 * rng.standard_normal(n_st), 0.05 * rng.standard_normal(n_l)
        f1_c = g1_c + 0.45 * rng.standard_normal(n_st)
        fs, gs, gl = np.vstack([f0_c, f1_c]), np.vstack([g0_c, g1_c]), np.vstack([g0_l, g1_l])
        res = PairedCrnEbTcAllocator(gl, budget=128, batch_k=8, n_init=8).run(
            lambda arms, sl, f_=fs, g_=gs: (
                np.stack([f_[a, s:e] for a, (s, e) in zip(arms, sl)]),
                np.stack([g_[a, s:e] for a, (s, e) in zip(arms, sl)]),
            )
        )
        arm0_tot += int(res.arm_counts[0])
        arm1_tot += int(res.arm_counts[1])
    assert arm1_tot > arm0_tot, f"Expected noisy arm1 ({arm1_tot}) > accurate arm0 ({arm0_tot})"


def test_audit_p0_weighted_rollout_allocator() -> None:
    """P0-3: PairedCrnEbTcAllocator supports w_rollout (uniform parity + non-uniform tracking)."""
    rng = np.random.default_rng(11603)
    n_st, n_l = 80, 128
    f_st = np.vstack(
        [0.05 + 0.35 * rng.standard_normal(n_st), -0.05 + 0.35 * rng.standard_normal(n_st)]
    )
    g_st = 0.7 * f_st + 0.25 * rng.standard_normal((2, n_st))
    g_l = 0.7 * np.array([[0.05], [-0.05]]) + 0.35 * rng.standard_normal((2, n_l))

    def _pull(
        arms: tuple[int, ...], sl: tuple[tuple[int, int], ...]
    ) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.stack([f_st[a, s:e] for a, (s, e) in zip(arms, sl)]),
            np.stack([g_st[a, s:e] for a, (s, e) in zip(arms, sl)]),
        )

    r_none = PairedCrnEbTcAllocator(g_l, budget=64, batch_k=8, n_init=8, max_arm_rollouts=n_st).run(
        _pull
    )
    r_unif = PairedCrnEbTcAllocator(
        g_l, budget=64, batch_k=8, n_init=8, w_rollout=np.ones(n_st)
    ).run(_pull)
    assert r_unif.arm_counts.tolist() == r_none.arm_counts.tolist()
    np.testing.assert_allclose(r_unif.mu_pemc, r_none.mu_pemc, atol=1.0e-12)

    # Non-uniform weights concentrate mass on worlds 0..7 where arm 1 strictly beats arm 0.
    f_w = np.full((2, 64), 0.0, dtype=np.float64)
    f_w[0, :8], f_w[1, :8] = -0.5, 0.8
    f_w[0, 8:], f_w[1, 8:] = 0.4, -0.4
    g_w = 0.1 * rng.standard_normal((2, 64))
    w_heavy_head = np.concatenate([np.full(8, 20.0), np.full(56, 0.1)])
    r_w = PairedCrnEbTcAllocator(
        0.1 * rng.standard_normal((2, 64)), budget=64, batch_k=8, n_init=8, w_rollout=w_heavy_head
    ).run(
        lambda arms, sl: (
            np.stack([f_w[a, s:e] for a, (s, e) in zip(arms, sl)]),
            np.stack([g_w[a, s:e] for a, (s, e) in zip(arms, sl)]),
        )
    )
    assert r_w.best_arm == 1 and r_w.mu_pemc[1] > r_w.mu_pemc[0]


def test_audit_p1_cauchy_guard_validation_and_numerical_stability() -> None:
    """P1-1/P1-2/P1-3: n=3/4 Cauchy guard, tau=0*-inf, atomic observe, 1e-13 scale, p_i>0.5, 1e308."""
    rng = np.random.default_rng(11604)

    # P1-1: n=3 and n=4 uniform cross_fit zero b_loo cleanly (no Cauchy infinite-variance blowup).
    for n_tiny in (3, 4):
        qs = np.empty(500, dtype=np.float64)
        for t in range(500):
            fc = rng.standard_normal((1, n_tiny))
            gc = 0.5 * fc + 0.5 * rng.standard_normal((1, n_tiny))
            gl = rng.standard_normal((1, 64))
            r = pemc_estimate_action_values(fc, gc, gl, beta_mode="cross_fit")
            assert float(r.beta[0]) == 0.0
            np.testing.assert_allclose(r.q_pemc, r.q_raw, atol=1.0e-14)
            qs[t] = r.q_pemc[0]
        assert float(np.var(qs, ddof=1)) < 0.6

    # P1-2: log_prior containing -inf with tau=0.0 produces finite scores (no 0 * -inf = NaN),
    # and invalid observe() leaves allocator state untouched (atomic).
    gl2 = rng.standard_normal((2, 32))
    lp_mask = np.array([0.0, -np.inf], dtype=np.float64)
    alloc_m = PairedCrnEbTcAllocator(
        gl2, budget=32, batch_k=8, n_init=8, log_prior=lp_mask, tau=0.0
    )
    b0 = alloc_m.next_batch()
    assert b0 is not None
    with pytest.raises(ValueError):
        alloc_m.observe(b0, np.array([[1.0] * 8, [np.nan] * 8]), np.zeros((2, 8)))
    assert alloc_m.total_rollouts == 0 and alloc_m.arm_counts.tolist() == [0, 0]
    alloc_m.observe(b0, rng.standard_normal((2, 8)), rng.standard_normal((2, 8)))
    res_m = alloc_m.result()
    assert bool(np.all(np.isfinite(res_m.scores)))

    with pytest.raises(ValueError):
        PairedCrnEbTcAllocator(gl2, eps_slack=-0.1)
    with pytest.raises(ValueError):
        PairedCrnEbTcAllocator(gl2, log_prior=np.array([0.0, np.nan]))
    with pytest.raises(ValueError):
        pemc_estimate_action_values(np.array([[np.nan, 1.0]]), np.ones((1, 2)), np.ones((1, 4)))

    # P1-3: 1e-13 tiny-scale proxy is NOT zeroed; dominant weight p_0 > 0.5 matches brute-force;
    # 1e308 weights do not overflow; shrink_prior_n=0 is continuous; apply_shrinkage=False works.
    fc_s = rng.standard_normal((2, 24))
    gc_s = 1.0e-13 * fc_s
    gl_s = 1.0e-13 * rng.standard_normal((2, 128))
    r_tiny = pemc_estimate_action_values(fc_s, gc_s, gl_s)
    assert bool(np.all(np.abs(r_tiny.beta) > 5.0e12))
    assert bool(np.all(r_tiny.rho > 0.999999))

    w_dom = np.full(24, 1.0e-5, dtype=np.float64)
    w_dom[0] = 0.9999
    p_dom = w_dom / float(np.sum(w_dom))
    gc_d = 5.0 + 0.8 * fc_s + 0.3 * rng.standard_normal((2, 24))
    gl_d = 5.0 + 0.8 * rng.standard_normal((2, 128)) + 0.3 * rng.standard_normal((2, 128))
    r_dom = pemc_estimate_action_values(fc_s, gc_d, gl_d, w_n=w_dom)
    q_ref_d, b_ref_d = _brute_force_loo_pemc(fc_s, gc_d, gl_d, p_dom, np.full(128, 1.0 / 128), 4.0)
    np.testing.assert_allclose(r_dom.q_pemc, q_ref_d, atol=1.0e-11, rtol=1.0e-11)
    np.testing.assert_allclose(r_dom.beta, b_ref_d, atol=1.0e-11, rtol=1.0e-11)

    w_huge = np.full(24, 1.0e308, dtype=np.float64)
    r_huge = pemc_estimate_action_values(fc_s, gc_d, gl_d, w_n=w_huge)
    r_base = pemc_estimate_action_values(fc_s, gc_d, gl_d)
    np.testing.assert_allclose(r_huge.q_pemc, r_base.q_pemc, atol=1.0e-13)

    r_sp0 = pemc_estimate_action_values(fc_s, gc_d, gl_d, shrink_prior_n=0.0)
    r_spe = pemc_estimate_action_values(fc_s, gc_d, gl_d, shrink_prior_n=1.0e-9)
    r_nosh = pemc_estimate_action_values(fc_s, gc_d, gl_d, apply_shrinkage=False)
    np.testing.assert_allclose(r_sp0.beta, r_spe.beta, atol=1.0e-7, rtol=1.0e-7)
    assert bool(np.all(np.abs(r_nosh.beta) >= np.abs(r_sp0.beta) - 1.0e-12))
