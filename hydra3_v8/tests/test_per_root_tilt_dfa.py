"""Fast CPU pytest suite for `hydra3_v8.per_root_tilt_dfa` (Wave-117A + Wave-119A audit)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.per_root_tilt_dfa import (  # noqa: E402
    _sample_cdf,
    allocate_dynamic_mis_quotas_batch_np,
    allocate_dynamic_mis_quotas_np,
    br_snis_iterated_sir_np,
    compute_vehtari_khat_np,
    dfa_forward_chi2_tilt_step_np,
    dfa_forward_kl_tilt_step_np,
    exact_expfam_moments_np,
    verify_dfa_forward_kl_expfam_np,
)


def test_vehtari_khat_diagnostic_heavy_vs_light_tails_and_edge_cases() -> None:
    """Test 1: Vehtari k-hat discriminates light vs Pareto(0.8) tails and survives extreme scales."""
    uni = compute_vehtari_khat_np(np.full(192, 3.25, dtype=np.float64))
    assert uni.khat <= 0.0 and not uni.is_degenerate
    assert math.isclose(uni.ess, 192.0, rel_tol=1.0e-12)
    assert math.isclose(uni.ess_frac, 1.0, rel_tol=1.0e-12)
    assert math.isclose(uni.log_w_std, 0.0, abs_tol=1.0e-12)
    assert math.isclose(uni.khat_cap, min(1.0 - 1.0 / math.log10(192.0), 0.7), rel_tol=1.0e-12)
    assert math.isclose(uni.khat_cap, 0.5620376, abs_tol=1.0e-4) and uni.n_tail == 38

    rng = np.random.default_rng(11701)
    light_khats = [compute_vehtari_khat_np(0.25 * rng.standard_normal(192)).khat for _ in range(40)]
    assert float(np.median(light_khats)) < 0.3
    light_diag = compute_vehtari_khat_np(0.25 * rng.standard_normal(192))
    assert light_diag.khat < 0.3 and not light_diag.is_degenerate and light_diag.ess_frac > 0.85

    heavy_diags = [compute_vehtari_khat_np(rng.exponential(0.8, size=192)) for _ in range(80)]
    assert float(np.median([d.khat for d in heavy_diags])) > 0.65
    assert sum(int(d.is_degenerate) for d in heavy_diags) >= 60

    big_khats = [compute_vehtari_khat_np(rng.exponential(0.8, size=8192)) for _ in range(20)]
    assert abs(float(np.mean([d.khat for d in big_khats])) - 0.8) < 0.06
    assert sum(int(d.is_degenerate) for d in big_khats) >= 15
    assert math.isclose(big_khats[0].khat_cap, 0.7, rel_tol=1.0e-12)

    lw_base = rng.exponential(0.8, size=192)
    d_base = compute_vehtari_khat_np(lw_base)
    d_hi, d_lo = compute_vehtari_khat_np(lw_base + 1.0e4), compute_vehtari_khat_np(lw_base - 1.0e4)
    assert math.isclose(d_base.khat, d_hi.khat, rel_tol=1.0e-10, abs_tol=1.0e-10)
    assert math.isclose(d_base.khat, d_lo.khat, rel_tol=1.0e-10, abs_tol=1.0e-10)
    assert math.isclose(d_base.ess, d_hi.ess, rel_tol=1.0e-10)

    d_ext = compute_vehtari_khat_np(np.linspace(-1.0e4, 1.0e4, 192, dtype=np.float64))
    assert math.isfinite(d_ext.khat) and math.isfinite(d_ext.sigma) and d_ext.is_degenerate

    # P2-8: Extreme float64 span ~ 1e307 must remain finite with zero overflow/NaN.
    d_huge = compute_vehtari_khat_np(np.linspace(-0.5e307, 0.5e307, 192, dtype=np.float64))
    assert math.isfinite(d_huge.khat) and math.isfinite(d_huge.sigma)
    assert math.isfinite(d_huge.log_w_std) and d_huge.is_degenerate

    # P0-3: Partial `-inf` dead-end worlds and single finite surviving world.
    lw_dead = np.concatenate([np.full(32, -math.inf), 0.25 * rng.standard_normal(160)])
    d_dead = compute_vehtari_khat_np(lw_dead)
    assert (
        d_dead.n_samples == 192 and math.isfinite(d_dead.khat) and math.isfinite(d_dead.log_w_std)
    )
    assert math.isclose(d_dead.ess_frac, d_dead.ess / 192.0, rel_tol=1.0e-12)

    lw_one_alive = np.full(192, -math.inf, dtype=np.float64)
    lw_one_alive[7] = -3.5
    d_one = compute_vehtari_khat_np(lw_one_alive)
    assert math.isclose(d_one.ess, 1.0, rel_tol=1.0e-12) and d_one.is_degenerate
    assert math.isfinite(d_one.khat) and d_one.khat > d_one.khat_cap and d_one.log_w_std == 0.0

    # P1-7: Benign single excess (`ESS = 191.34/192`) is NOT false-degenerate; real spike IS.
    lw_benign = np.zeros(192, dtype=np.float64)
    lw_benign[-1] = 0.6
    d_benign = compute_vehtari_khat_np(lw_benign)
    assert d_benign.ess > 191.0 and not d_benign.is_degenerate and d_benign.khat < d_benign.khat_cap

    lw_spike = np.full(192, -1.0e4, dtype=np.float64)
    lw_spike[-1] = 1.0e4
    d_spk = compute_vehtari_khat_np(lw_spike)
    assert math.isfinite(d_spk.khat) and d_spk.is_degenerate
    assert math.isclose(d_spk.ess, 1.0, rel_tol=1.0e-12)

    # All-equal upper tail and tiny S < 10.
    lw_capped = np.concatenate([np.linspace(-5.0, 0.0, 140), np.zeros(52, dtype=np.float64)])
    assert compute_vehtari_khat_np(lw_capped).khat <= 0.0
    for s_small in (1, 2, 4, 5, 9):
        d_u = compute_vehtari_khat_np(np.zeros(s_small, dtype=np.float64))
        assert d_u.khat == 0.0 and not d_u.is_degenerate
        d_s = compute_vehtari_khat_np(np.arange(s_small, dtype=np.float64))
        assert math.isfinite(d_s.khat) and math.isfinite(d_s.ess)

    for bad in ([], [0.0, math.nan], [0.0, math.inf], [-math.inf, -math.inf]):
        with pytest.raises(ValueError):
            compute_vehtari_khat_np(np.array(bad, dtype=np.float64))


def test_dynamic_mis_quotas_invariants_and_danger_monotonicity() -> None:
    """Test 2: Dynamic MIS quotas preserve sum/floor/mask invariants, incl. zero-weight corner."""
    for pr, ph in ((0.0, 0.0), (0.004, 0.001), (0.0099, 0.003), (0.0099, 0.0099)):
        ko, kr, kh = allocate_dynamic_mis_quotas_np(pr, ph)
        assert ko + kr + kh == 192 and ko >= 144 and kr >= 16 and kh >= 16

    ko_hi, kr_hi, kh_hi = allocate_dynamic_mis_quotas_np(0.15, 0.05)
    assert (ko_hi, kr_hi, kh_hi) == (96, 48, 48)
    ko_ext, kr_ext, kh_ext = allocate_dynamic_mis_quotas_np(0.30, 0.12)
    assert ko_ext + kr_ext + kh_ext == 192 and 64 <= ko_ext <= 82 and kr_ext >= 52 and kh_ext >= 56

    # P0-2 regression: zero-weight edge `(p_ron=1.0, p_hv=0.0, has_e=False, has_v=True)` == 192.
    assert allocate_dynamic_mis_quotas_np(1.0, 0.0, has_e=False, has_v=True) == (176, 0, 16)
    assert allocate_dynamic_mis_quotas_np(1.0, 0.0, has_e=False, has_v=False) == (192, 0, 0)
    b_zw = allocate_dynamic_mis_quotas_batch_np(
        [1.0, 1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        has_e=[True, True, False, False],
        has_v=[True, False, True, False],
    )
    assert bool(np.all(np.sum(b_zw, axis=1) == 192))
    assert tuple(int(v) for v in b_zw[2]) == (176, 0, 16)

    assert allocate_dynamic_mis_quotas_np(-0.5, -0.2) == allocate_dynamic_mis_quotas_np(0.0, 0.0)
    assert allocate_dynamic_mis_quotas_np(0.10, 0.80) == allocate_dynamic_mis_quotas_np(0.10, 0.10)
    assert allocate_dynamic_mis_quotas_np(1.5, 0.5) == allocate_dynamic_mis_quotas_np(1.0, 0.5)

    pr_grid = np.linspace(0.0, 0.60, 25)
    batch = allocate_dynamic_mis_quotas_batch_np(pr_grid, 0.35 * pr_grid)
    assert batch.dtype == np.int32 and batch.shape == (25, 3)
    assert bool(np.all(np.sum(batch, axis=1) == 192))
    assert bool(np.all(np.diff(batch[:, 0]) <= 0))
    assert bool(np.all(np.diff(batch[:, 1] + batch[:, 2]) >= 0))

    has_e_arr = np.array([True, True, False, False, True], dtype=bool)
    has_v_arr = np.array([True, False, True, False, True], dtype=bool)
    pr_s = np.array([0.002, 0.12, 0.20, 0.40, 1.0], dtype=np.float64)
    ph_s = np.array([0.001, 0.04, 0.08, 0.20, 0.0], dtype=np.float64)
    b_mix = allocate_dynamic_mis_quotas_batch_np(pr_s, ph_s, has_e=has_e_arr, has_v=has_v_arr)
    for i in range(pr_s.size):
        ref = allocate_dynamic_mis_quotas_np(
            float(pr_s[i]), float(ph_s[i]), has_e=bool(has_e_arr[i]), has_v=bool(has_v_arr[i])
        )
        assert tuple(int(v) for v in b_mix[i]) == ref

    with pytest.raises(ValueError):
        allocate_dynamic_mis_quotas_np(0.1, 0.05, k_total=80, k_ord_min=64, k_branch_floor=16)
    with pytest.raises(ValueError):
        allocate_dynamic_mis_quotas_np(math.nan, 0.05)
    with pytest.raises(TypeError):
        allocate_dynamic_mis_quotas_np(0.1, 0.05, k_total=True)


def test_br_snis_exponential_bias_reduction_permutation_and_gates() -> None:
    """Test 3: BR-SNIS cuts SNIS bias >= 4x even on sorted/MIS buffers, handles -inf & gates."""
    a = 5.0
    ea = math.exp(a)
    true_mean = np.array(
        [
            (a * ea - ea + 1.0) / (a * (ea - 1.0)),
            ((a * a - 2.0 * a + 2.0) * ea - 2.0) / (a * a * (ea - 1.0)),
        ],
        dtype=np.float64,
    )
    n_trials, s_particles = 2000, 64
    rng = np.random.default_rng(11703)
    est_snis, est_br, n_used = np.empty((n_trials, 2)), np.empty((n_trials, 2)), 0

    for t in range(n_trials):
        # P0-1 regression: sort particles ascending (worst-case ordered/MIS buffer layout!).
        x = np.sort(rng.random(s_particles))
        res = br_snis_iterated_sir_np(
            a * x,
            np.column_stack([x, x * x]),
            n_waves=4,
            burn_in=1,
            khat_gate=0.562,
            seed=11703 + t,
        )
        est_snis[t], est_br[t], n_used = res.q_snis, res.q_est, n_used + int(res.used_br_snis)

    assert n_used >= int(0.98 * n_trials)
    bias_snis = np.abs(np.mean(est_snis, axis=0) - true_mean)
    bias_br = np.abs(np.mean(est_br, axis=0) - true_mean)
    rmse_snis = np.sqrt(np.mean((est_snis - true_mean[None, :]) ** 2, axis=0))
    rmse_br = np.sqrt(np.mean((est_br - true_mean[None, :]) ** 2, axis=0))
    assert float(bias_snis[0]) > 0.002 and float(bias_snis[1]) > 0.003
    assert float(bias_br[0]) < float(bias_snis[0]) / 4.0
    assert float(bias_br[1]) < float(bias_snis[1]) / 4.0
    # Homogeneous Cardoso pools (19 burn-in + 3x15 fresh -> 45/64 post-burn-in) stay <= 1.30x RMSE.
    assert float(rmse_br[0]) <= 1.30 * float(rmse_snis[0])
    assert float(rmse_br[1]) <= 1.30 * float(rmse_snis[1])

    # Minimum valid size S == n_waves + 1 (homogeneous pool size p_base == 2 across post-burn-in).
    r_min = br_snis_iterated_sir_np(
        np.array([0.0, 0.1, 0.2, 0.3, 0.4]), np.arange(5, dtype=np.float64), n_waves=4, burn_in=1
    )
    assert r_min.used_br_snis and r_min.wave_estimates.shape == (4,)

    # Contiguous 3-stratum Hydra3 MIS-like buffer [ord | ron | hv] stays unbiased after permutation.
    est_mis_s, est_mis_b = np.empty(600), np.empty(600)
    for t in range(600):
        u_ord = rng.uniform(0.0, 0.70, size=64)
        u_ron = rng.uniform(0.70, 0.90, size=16)
        u_hv = rng.uniform(0.90, 1.00, size=16)
        x_cat = np.concatenate([u_ord, u_ron, u_hv])
        # Importance weights correcting stratum sampling densities to exact p*(x) proportional to exp(a*x).
        log_q = np.concatenate(
            [
                np.full(64, math.log(64 / 96 / 0.70)),
                np.full(16, math.log(16 / 96 / 0.20)),
                np.full(16, math.log(16 / 96 / 0.10)),
            ]
        )
        r_m = br_snis_iterated_sir_np(
            a * x_cat - log_q, x_cat, n_waves=4, burn_in=1, khat_gate=0.562, seed=50_000 + t
        )
        est_mis_s[t], est_mis_b[t] = float(r_m.q_snis), float(r_m.q_est)
    assert abs(float(np.mean(est_mis_b)) - float(true_mean[0])) < 0.005
    assert abs(float(np.mean(est_mis_b)) - float(np.mean(est_mis_s))) < 0.005

    # P0-3 & P1-4: Partial `-inf` dead-end worlds excluded from anchors; fallback when too few valid.
    lw_part = np.concatenate([np.full(12, -math.inf), 0.2 * rng.standard_normal(52)])
    f_part = np.concatenate([np.full(12, math.nan), rng.standard_normal(52)])
    r_part = br_snis_iterated_sir_np(lw_part, f_part, n_waves=4, burn_in=1, seed=77)
    assert r_part.used_br_snis and math.isfinite(float(r_part.q_est))
    assert bool(np.all(r_part.anchor_indices >= 12))

    lw_few = np.array([-math.inf, -math.inf, -math.inf, 0.0, 0.1, 0.2], dtype=np.float64)
    r_few = br_snis_iterated_sir_np(lw_few, np.arange(6, dtype=np.float64), n_waves=3, burn_in=1)
    assert not r_few.used_br_snis and float(r_few.q_est - r_few.q_snis) == 0.0

    # Heavy-tail Vehtari khat gate fallback (0.0 diff).
    lw_heavy = rng.exponential(scale=1.1, size=192)
    r_heavy = br_snis_iterated_sir_np(lw_heavy, np.sin(lw_heavy) + 0.5 * lw_heavy, n_waves=2)
    assert r_heavy.vehtari.khat > 0.562 and not r_heavy.used_br_snis
    assert float(r_heavy.q_est - r_heavy.q_snis) == 0.0

    # P1-6: `_sample_cdf` never samples trailing/interior/leading zero-weight entries on ULP drift.
    probs_z = np.array([0.0, 1.0 / 3.0, 0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0], dtype=np.float64)
    u_test = np.concatenate([[0.0, np.nextafter(1.0, 0.0)], rng.random(10_000)])
    picks = _sample_cdf(probs_z, u_test)
    assert bool(np.all(probs_z[picks] > 0.0))

    # P1-4 & P1-5 validation: non-bool int n_waves/burn_in, S >= n_waves + 1, non-NaN khat_gate.
    with pytest.raises(ValueError):
        br_snis_iterated_sir_np(np.zeros(10), np.zeros(10), khat_gate=math.nan)
    with pytest.raises(ValueError):
        br_snis_iterated_sir_np(np.zeros(4), np.zeros(4), n_waves=4, burn_in=1)
    with pytest.raises(TypeError):
        br_snis_iterated_sir_np(np.zeros(10), np.zeros(10), n_waves=True)
    with pytest.raises(TypeError):
        br_snis_iterated_sir_np(np.zeros(10), np.zeros(10), n_waves=2, burn_in=False)


def test_dfa_forward_kl_and_chi2_tilt_exact_grad_ess_lift_and_gates() -> None:
    """Test 4: Exact DFA forward-KL & log-Forward-chi2 gradients (<1e-9), ESS lift, and gates."""
    rng = np.random.default_rng(11704)
    n_states, n_tiles = 2048, 34
    states_h = np.zeros((n_states, n_tiles), dtype=np.float64)
    for i in range(n_states):
        rem = np.full(n_tiles, 4, dtype=np.int64)
        for _ in range(13):
            t = int(rng.choice(n_tiles, p=rem / float(np.sum(rem))))
            states_h[i, t] += 1.0
            rem[t] -= 1
    log_m = rng.normal(loc=0.0, scale=0.25, size=n_states)
    theta_init = np.zeros(n_tiles, dtype=np.float64)
    theta_star = np.zeros(n_tiles, dtype=np.float64)
    theta_star[:9], theta_star[9:18], theta_star[27:] = 0.70, -0.45, 0.60

    ver = verify_dfa_forward_kl_expfam_np(
        states_h,
        log_m,
        theta_init,
        theta_star,
        l2_reg=1.0e-3,
        n_steps=5,
        damping=2.0e-2,
        max_step=2.5,
        n_is_samples=192,
        fd_eps=1.0e-6,
        seed=11704,
    )
    assert ver.max_abs_grad_err < 1.0e-9
    assert bool(np.all(np.diff(ver.kl_history) < 0.0))
    assert float(ver.kl_history[-1]) < 0.01 * float(ver.kl_history[0])
    assert float(ver.ess_pop_history[0]) < 35.0 and float(ver.ess_pop_history[-1]) > 180.0
    assert ver.ess_mc_init < 40.0 and ver.ess_mc_final > 150.0
    assert ver.khat_init > 0.562 and ver.khat_final < 0.30

    # P2-9..12 validation guards.
    with pytest.raises(ValueError):
        dfa_forward_kl_tilt_step_np(np.empty(0), np.empty(0), np.empty(0))
    with pytest.raises(ValueError):
        dfa_forward_kl_tilt_step_np(np.ones(4), np.zeros(4), np.zeros(4), e_q_h2=np.full(4, 0.5))
    with pytest.raises(ValueError):
        dfa_forward_kl_tilt_step_np(
            np.full(4, 1.0e200), np.zeros(4), np.zeros(4), step_size=1.0e200
        )
    with pytest.raises(ValueError):
        verify_dfa_forward_kl_expfam_np(states_h, log_m, theta_init, theta_star, fd_eps=math.inf)

    # BONUS: `dfa_forward_chi2_tilt_step_np` exact FD parity, ESS lift, and Vehtari fallback.
    log_m_u = np.zeros(n_states, dtype=np.float64)
    th_mild = 0.45 * theta_star
    mom_p = exact_expfam_moments_np(states_h, log_m_u, th_mild)
    mom_q0 = exact_expfam_moments_np(states_h, log_m_u, theta_init)
    lw_exact = np.log(mom_p.probs) - np.log(mom_q0.probs)
    dt0 = np.full(n_tiles, 0.02, dtype=np.float64)
    chi2_fd = dfa_forward_chi2_tilt_step_np(
        mom_q0.e_h,
        states_h,
        lw_exact,
        dt0,
        e_q_h2=mom_q0.e_h2,
        beta=2.0,
        khat_cap_chi2=10.0,
        l2_reg=0.01,
        damping=0.02,
        max_step=2.0,
    )
    assert chi2_fd.used_chi2 and chi2_fd.beta_eff == 2.0

    def _log_chi2_obj(dt_v: np.ndarray) -> float:
        m_t = exact_expfam_moments_np(states_h, log_m_u, dt_v)
        log_1p_chi2 = float(np.log(np.sum((mom_p.probs * mom_p.probs) / m_t.probs)))
        return log_1p_chi2 + 0.5 * 0.01 * float(np.sum(dt_v * dt_v))

    # At dt0 = 0 (q0 uniform), check exact FD gradient of log(1 + D_chi2(p* || q_theta)).
    chi2_at0 = dfa_forward_chi2_tilt_step_np(
        mom_q0.e_h,
        states_h,
        lw_exact,
        np.zeros(n_tiles),
        e_q_h2=mom_q0.e_h2,
        beta=2.0,
        khat_cap_chi2=10.0,
        l2_reg=0.01,
    )
    eps = 1.0e-6
    g_fd_chi2 = np.array(
        [(_log_chi2_obj(e) - _log_chi2_obj(-e)) / (2.0 * eps) for e in np.eye(n_tiles) * eps]
    )
    assert float(np.max(np.abs(chi2_at0.step.grad - g_fd_chi2))) < 1.0e-9

    # Multi-step tempered chi2 ESS lift (using exact importance samples from q_t).
    dt_c = np.zeros(n_tiles, dtype=np.float64)
    ess_c0 = 192.0 / float(np.sum((mom_p.probs * mom_p.probs) / mom_q0.probs))
    for _ in range(5):
        m_c = exact_expfam_moments_np(states_h, log_m_u, dt_c)
        # Population-weighted effective log-weights for exact E_q[w^beta h] step.
        lw_pop = (np.log(mom_p.probs) - np.log(m_c.probs)) + (1.0 / 1.5) * np.log(m_c.probs)
        r_c = dfa_forward_chi2_tilt_step_np(
            m_c.e_h,
            states_h,
            lw_pop,
            dt_c,
            e_q_h2=m_c.e_h2,
            beta=1.5,
            khat_cap_chi2=10.0,
            l2_reg=1.0e-3,
            damping=2.0e-2,
            max_step=2.0,
        )
        assert r_c.used_chi2 and r_c.beta_eff == 1.5
        dt_c = r_c.step.new_delta_theta
    m_cf = exact_expfam_moments_np(states_h, log_m_u, dt_c)
    ess_cf = 192.0 / float(np.sum((mom_p.probs * mom_p.probs) / m_cf.probs))
    assert ess_c0 < 120.0 and ess_cf > 190.0

    # Vehtari khat_cap_chi2 safety fallback -> exact beta_eff = 1.0 FKL parity.
    lw_h = rng.exponential(scale=0.9, size=192)
    phi_h = states_h[:192]
    r_fb = dfa_forward_chi2_tilt_step_np(
        mom_q0.e_h,
        phi_h,
        lw_h,
        dt0,
        e_q_h2=mom_q0.e_h2,
        beta=2.0,
        khat_cap_chi2=0.35,
        l2_reg=0.01,
        damping=0.02,
        max_step=1.0,
    )
    assert r_fb.vehtari.khat > 0.35 and not r_fb.used_chi2 and r_fb.beta_eff == 1.0
    u_fkl = np.exp(lw_h - float(np.max(lw_h)))
    u_fkl /= float(np.sum(u_fkl))
    r_fkl_ref = dfa_forward_kl_tilt_step_np(
        mom_q0.e_h, u_fkl @ phi_h, dt0, e_q_h2=mom_q0.e_h2, l2_reg=0.01, damping=0.02, max_step=1.0
    )
    assert bool(np.allclose(r_fb.step.delta_step, r_fkl_ref.delta_step, atol=1.0e-14))
