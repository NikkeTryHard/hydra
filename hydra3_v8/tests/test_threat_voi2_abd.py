"""Fast CPU pytest suite for `hydra3_v8.threat_voi2_abd` (Threat-VOI-2, ABD & MF-CRN)."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.threat_voi2_abd import (  # noqa: E402
    abd_restricted_nash_score_np,
    multifidelity_crn_estimate_np,
    pikl_soft_value_np,
    threat_voi2_backup_np,
)


def _brute_force_loo_mf_crn(
    y_hf: np.ndarray,
    y_lf_coupled: np.ndarray,
    y_lf_extra: np.ndarray,
    shrink_prior_n: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference O(K * m^2) F_{-i}-measurable LOO MF-CRN matching `_shrunk_mf_coef`."""
    k_arms, m_hf = y_hf.shape
    m_extra = y_lf_extra.shape[1]
    frac = float(m_extra) / float(m_hf + m_extra)
    q_out, c_out, dof = np.zeros(k_arms), np.zeros(k_arms), float(m_hf - 2)
    for k in range(k_arms):
        l_e_mean = float(np.mean(y_lf_extra[k])) if m_extra > 0 else float(np.mean(y_lf_coupled[k]))
        c_i = np.zeros(m_hf)
        if dof > 2.0:
            dof_e = dof - 2.0
            for i in range(m_hf):
                h_m, l_m = np.delete(y_hf[k], i), np.delete(y_lf_coupled[k], i)
                l_mean = float(np.mean(l_m))
                dh, dl = h_m - float(np.mean(h_m)), l_m - l_mean
                sd_h = math.sqrt(max(float(np.dot(dh, dh)), 0.0))
                sd_l = math.sqrt(max(float(np.dot(dl, dl)), 0.0))
                s_hl = float(np.dot(dh, dl))
                if sd_l > 1.0e-13 * abs(l_mean) and sd_l > 1.0e-150:
                    c_ols = (s_hl / sd_l) / sd_l
                    r = max(-1.0, min(1.0, (s_hl / sd_l) / sd_h)) if sd_h > 0.0 else 0.0
                    r2 = r * r
                    num = dof_e * r2
                    den = num + (1.0 - r2) + shrink_prior_n / (dof_e + 1.0)
                    c_i[i] = (num / den) * c_ols if den > 0.0 else 0.0
        c_out[k] = float(np.mean(c_i))
        q_out[k] = float(np.mean(y_hf[k] - (c_i * frac) * (y_lf_coupled[k] - l_e_mean)))
    return q_out, c_out


def test_pikl_soft_value_bounds_limits_and_stability() -> None:
    """Test 1: piKL sandwich, limits, optimality, masking, +/-1e4, 1e308 & subnormal priors."""
    src_path = Path(__file__).resolve().parents[1] / "threat_voi2_abd.py"
    tree = ast.parse(src_path.read_text("utf-8"))
    imported = {
        a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    } | {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported.isdisjoint({"jax", "jaxlib", "torch", "cupy", "flax", "optax"})

    rng = np.random.default_rng(11701)
    q_b = rng.standard_normal((3, 4, 7)) * 2.5
    pi_b = rng.dirichlet(np.ones(7), size=(3, 4))
    legal = rng.random((3, 4, 7)) > 0.25
    legal[..., 0], pi_b[..., 1] = True, 0.0
    pi_b[..., 0] += 0.2
    active = legal & (pi_b > 0.0)
    pi_norm = np.where(active, pi_b, 0.0)
    pi_norm = pi_norm / np.sum(pi_norm, axis=-1, keepdims=True)
    v_blind_ref = np.sum(pi_norm * np.where(active, q_b, 0.0), axis=-1)
    v_max_ref = np.max(np.where(active, q_b, -np.inf), axis=-1)

    q_poison = q_b.copy()
    q_poison[~active] = -np.inf
    prev_v: np.ndarray | None = None
    for lam in (0.0, 1.0e-5, 0.05, 0.5, 5.0, 1.0e6, 1.0e18, math.inf):
        v_pikl, pi_star = pikl_soft_value_np(q_poison, pi_b, lam, legal_mask=legal)
        assert v_pikl.shape == (3, 4) and pi_star.shape == (3, 4, 7)
        assert bool(np.all(np.isfinite(v_pikl))) and bool(np.all(np.isfinite(pi_star)))
        assert bool(np.all(pi_star[~active] == 0.0))
        np.testing.assert_allclose(np.sum(pi_star, axis=-1), 1.0, atol=1.0e-13)
        assert bool(np.all(v_pikl >= v_blind_ref - 1.0e-12))
        assert bool(np.all(v_pikl <= v_max_ref + 1.0e-12))
        if prev_v is not None:
            assert bool(np.all(v_pikl <= prev_v + 1.0e-12))
        prev_v = v_pikl
        if 0.0 < lam < 1.0e5:
            pos = pi_star > 0.0
            ratio = np.where(pos, pi_star / np.where(pos, pi_norm, 1.0), 1.0)
            kl = np.sum(np.where(pos, pi_star * np.log(ratio), 0.0), axis=-1)
            primal = np.sum(pi_star * np.where(active, q_b, 0.0), axis=-1) - lam * kl
            np.testing.assert_allclose(v_pikl, primal, atol=1.0e-11, rtol=1.0e-11)

    # Exact lam -> 0+ limit (prior-weighted argmax tie split) and lam -> +inf limit.
    q_tie = np.array([2.0, 2.0, -5.0, 99.0], dtype=np.float64)
    pi_tie = np.array([0.2, 0.6, 0.2, 0.0], dtype=np.float64)
    v0, p0 = pikl_soft_value_np(q_tie, pi_tie, 0.0)
    v_tiny, p_tiny = pikl_soft_value_np(q_tie, pi_tie, 1.0e-8)
    np.testing.assert_allclose(v0, 2.0, atol=1.0e-14)
    np.testing.assert_allclose(v_tiny, 2.0, atol=1.0e-7)
    np.testing.assert_allclose(p0, np.array([0.25, 0.75, 0.0, 0.0]), atol=1.0e-14)
    np.testing.assert_allclose(p_tiny, p0, atol=1.0e-12)
    v_inf, p_inf = pikl_soft_value_np(q_tie, pi_tie, math.inf)
    v_huge, p_huge = pikl_soft_value_np(q_tie, pi_tie, 1.0e18)
    np.testing.assert_allclose(v_inf, 0.6, atol=1.0e-14)
    np.testing.assert_allclose(v_huge, 0.6, atol=1.0e-12)
    np.testing.assert_allclose(p_huge, p_inf, atol=1.0e-12)

    # Extreme +/-1e4 scale stability, 1e308 prior overflow safety & subnormal underflow refresh.
    q_ext = np.array([[-1.0e4, 1.0e4, 0.0], [1.0e4 - 1.0, 1.0e4, 1.0e4 - 2.0]])
    pi_ext = np.array([[0.3, 0.2, 0.5], [0.25, 0.5, 0.25]])
    for lam in (1.0e-3, 1.0, 1.0e5):
        v_e, p_e = pikl_soft_value_np(q_ext, pi_ext, lam)
        v_sh, p_sh = pikl_soft_value_np(q_ext + 37.5, pi_ext, lam)
        np.testing.assert_allclose(v_sh, v_e + 37.5, atol=1.0e-9, rtol=1.0e-11)
        np.testing.assert_allclose(p_sh, p_e, atol=1.0e-12)

    v_big_p, p_big_p = pikl_soft_value_np(np.array([1.0, 3.0, 2.0]), np.full(3, 1.0e308), 0.5)
    v_ref_p, p_ref_p = pikl_soft_value_np(np.array([1.0, 3.0, 2.0]), np.ones(3), 0.5)
    np.testing.assert_allclose(v_big_p, v_ref_p, atol=1.0e-13)
    np.testing.assert_allclose(p_big_p, p_ref_p, atol=1.0e-13)
    v_sub, p_sub = pikl_soft_value_np(np.array([1.5, -np.inf]), np.array([1.0e308, 5.0e-324]), 0.5)
    np.testing.assert_allclose(v_sub, 1.5, atol=1.0e-14)
    np.testing.assert_allclose(p_sub, np.array([1.0, 0.0]), atol=1.0e-14)
    v_all_sub, p_all_sub = pikl_soft_value_np(np.array([1.0, 2.0]), np.array([5e-324, 5e-324]), 1.0)
    assert bool(np.isfinite(v_all_sub)) and bool(np.all(np.isfinite(p_all_sub)))
    with pytest.raises(ValueError):
        pikl_soft_value_np(q_tie, pi_tie, -0.1)
    with pytest.raises(ValueError):
        pikl_soft_value_np(q_tie, np.zeros(4), 1.0)


def test_threat_voi2_exact_sandwich_and_mahjong_safe_tile_option_value() -> None:
    """Test 2: Lean #175 witness, sandwich, option value, SPARTA, 1e308 & NaN/-inf guards."""
    w_wit = np.array([0.6, 0.4], dtype=np.float64)
    res_wit = threat_voi2_backup_np(
        w_wit,
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        np.ones((1, 1)),
        w_wit[None, None, :],
        np.array([[[1.0 - 1.0e-12, 1.0e-12]]]),
        np.array([[[[-8.0, 6.0], [-1.0, 0.0]]]]),
        pikl_lam=0.0,
    )
    np.testing.assert_allclose(res_wit.q1[0, 0, 0], -12.0 / 5.0, atol=1.0e-14)
    np.testing.assert_allclose(res_wit.q0_blind[0], -12.0 / 5.0, atol=1.0e-10)
    np.testing.assert_allclose(res_wit.q0[0], -3.0 / 5.0, atol=1.0e-14)
    np.testing.assert_allclose(res_wit.q0_fusion[0], 9.0 / 5.0, atol=1.0e-14)
    np.testing.assert_allclose(res_wit.voi_gain[0], 9.0 / 5.0, atol=1.0e-10)
    np.testing.assert_allclose(res_wit.fusion_gap_removed[0], 12.0 / 5.0, atol=1.0e-14)

    # Zero-fusion-gap characterization + support-matched v1_fusion ignoring zero-prior action.
    res_dom = threat_voi2_backup_np(
        w_wit,
        np.zeros((1, 2)),
        np.zeros((1, 2)),
        np.ones((1, 1)),
        w_wit[None, None, :],
        np.array([[[0.5, 0.5, 0.0]]]),
        np.array([[[[-8.0, 1.0], [-1.0, 4.0], [1.0e6, 1.0e6]]]]),
        pikl_lam=0.0,
    )
    np.testing.assert_allclose(res_dom.fusion_gap_removed[0], 0.0, atol=1.0e-14)

    # Random multi-candidate threat roots + 1e308 weight scaling + inactive/zero-weight NaN/-inf.
    rng = np.random.default_rng(11702)
    k0, n_b, k1, n_w = 5, 12, 4, 32
    w0 = rng.dirichlet(np.ones(n_w))
    term_imm = (rng.random((k0, n_w)) < 0.15).astype(np.float64)
    term_imm[-1, :] = 1.0  # 100% immediate terminal action (p_surv == 0.0).
    v_imm = -4.0 - 4.0 * rng.random((k0, n_w))
    v_imm[term_imm == 0.0] = np.nan
    p_obs = rng.dirichlet(np.ones(n_b), size=k0)
    p_obs[0, -1], p_obs[-1, :] = 0.0, 0.0
    w1 = rng.dirichlet(np.ones(n_w), size=(k0, n_b))
    w1[0, -1, :], w1[-1, :, :], w1[1, 0, 0] = 0.0, 0.0, 0.0
    pi_b1 = rng.dirichlet(np.ones(k1), size=(k0, n_b))
    pi_b1[-1, :, :] = 0.0
    v_ply2 = rng.standard_normal((k0, n_b, k1, n_w)) * 3.0
    v_ply2[-1, :, :, :] = np.nan
    v_ply2[0, -1, :, :] = -np.inf
    v_ply2[1, 0, :, 0] = np.nan

    for lam in (0.0, 0.05, 0.5, 10.0, math.inf):
        res = threat_voi2_backup_np(w0, term_imm, v_imm, p_obs, w1, pi_b1, v_ply2, pikl_lam=lam)
        assert bool(np.all(np.isfinite(res.q0))) and bool(np.all(np.isfinite(res.q1)))
        assert bool(np.all(res.q0_blind <= res.q0 + 1.0e-12))
        assert bool(np.all(res.q0 <= res.q0_fusion + 1.0e-12))
        np.testing.assert_allclose(res.q0_blind + res.voi_gain, res.q0, atol=1.0e-12)
        np.testing.assert_allclose(res.q0 + res.fusion_gap_removed, res.q0_fusion, atol=1.0e-12)

    sc = 1.0e308
    res_base = threat_voi2_backup_np(w0, term_imm, v_imm, p_obs, w1, pi_b1, v_ply2, pikl_lam=0.2)
    res_sc = threat_voi2_backup_np(
        w0 * sc, term_imm, v_imm, p_obs * sc, w1 * sc, pi_b1 * sc, v_ply2, pikl_lam=0.2
    )
    np.testing.assert_allclose(res_sc.q0, res_base.q0, atol=1.0e-11)

    # Mahjong safe-tile option value flip & SPARTA blueprint-deviation guard.
    w0_m, term_m = np.array([0.2, 0.8]), np.array([[1.0, 0.0], [0.0, 0.0]])
    v_imm_m, p_obs_m = np.array([[-8.0, 0.0], [0.0, 0.0]]), np.full((2, 2), 0.5)
    w1_m = np.array([[[0.0, 1.0], [0.0, 1.0]], [[1.0, 0.0], [0.0, 1.0]]])
    pi_b1_m, v_ply2_m = np.full((2, 2, 2), 0.5), np.zeros((2, 2, 2, 2))
    v_ply2_m[0, :, :, :] = 2.1
    v_ply2_m[1, 0, 0, :], v_ply2_m[1, 0, 1, :] = -6.0, -0.4
    v_ply2_m[1, 1, 0, :], v_ply2_m[1, 1, 1, :] = 3.0, -0.4

    res_opt = threat_voi2_backup_np(
        w0_m, term_m, v_imm_m, p_obs_m, w1_m, pi_b1_m, v_ply2_m, pikl_lam=0.2
    )
    assert res_opt.q0_blind[0] > res_opt.q0_blind[1] and res_opt.q0[1] > res_opt.q0[0]
    assert res_opt.voi_gain[1] > 1.0 and res_opt.chosen_idx == 1 and res_opt.deviated_from_blueprint
    margin = res_opt.margin_over_blueprint
    res_hold = threat_voi2_backup_np(
        w0_m, term_m, v_imm_m, p_obs_m, w1_m, pi_b1_m, v_ply2_m, pikl_lam=0.2, dev_delta=margin
    )
    res_dev = threat_voi2_backup_np(
        w0_m,
        term_m,
        v_imm_m,
        p_obs_m,
        w1_m,
        pi_b1_m,
        v_ply2_m,
        pikl_lam=0.2,
        dev_delta=margin - 1e-6,
    )
    assert res_hold.chosen_idx == 0 and not res_hold.deviated_from_blueprint
    assert res_dev.chosen_idx == 1 and res_dev.deviated_from_blueprint
    with pytest.raises(TypeError):
        threat_voi2_backup_np(
            w0_m, term_m, v_imm_m, p_obs_m, w1_m, pi_b1_m, v_ply2_m, root_blueprint_idx=True
        )
    with pytest.raises(TypeError):
        threat_voi2_backup_np(
            w0_m,
            term_m,
            v_imm_m,
            p_obs_m,
            w1_m,
            pi_b1_m,
            v_ply2_m,
            root_blueprint_idx=0.0,  # type: ignore[arg-type]
        )


def test_abd_restricted_nash_concavity_monotonicity_and_softmin_bounds() -> None:
    """Test 3: Lean #176 sandwich, monotonicity, concavity, brittle rejection & extreme guards."""
    rng = np.random.default_rng(11703)
    u, v = rng.standard_normal((8, 5)) * 3.0, rng.standard_normal((8, 5)) * 3.0
    base_idx, u_min = 1, np.min(u, axis=1)

    r0 = abd_restricted_nash_score_np(u, base_idx=base_idx, p_robust=0.0)
    r1 = abd_restricted_nash_score_np(u, base_idx=base_idx, p_robust=1.0)
    rp1 = abd_restricted_nash_score_np(u, base_idx=base_idx, p_robust=0.20)
    rp2 = abd_restricted_nash_score_np(u, base_idx=base_idx, p_robust=0.65)
    np.testing.assert_allclose(r0.q_abd, u[:, base_idx], atol=1.0e-14)
    np.testing.assert_allclose(r1.q_abd, u_min, atol=1.0e-14)
    assert bool(np.all(u_min <= rp1.q_abd + 1.0e-14)) and bool(
        np.all(rp1.q_abd <= u[:, base_idx] + 1e-14)
    )
    np.testing.assert_allclose(
        rp1.q_abd - rp2.q_abd, (0.65 - 0.20) * (u[:, base_idx] - u_min), atol=1.0e-13
    )

    alpha, mix = 0.37, 0.37 * u + 0.63 * v
    for beta, mode in ((None, "lse_avg"), (2.0, "lse_avg"), (2.0, "lse")):
        ru = abd_restricted_nash_score_np(
            u, base_idx=base_idx, p_robust=0.35, softmin_beta=beta, softmin_mode=mode
        )
        rv = abd_restricted_nash_score_np(
            v, base_idx=base_idx, p_robust=0.35, softmin_beta=beta, softmin_mode=mode
        )
        rm = abd_restricted_nash_score_np(
            mix, base_idx=base_idx, p_robust=0.35, softmin_beta=beta, softmin_mode=mode
        )
        assert bool(np.all(alpha * ru.q_abd + (1.0 - alpha) * rv.q_abd <= rm.q_abd + 1.0e-12))

    q_port = np.array([[-3.20, 0.55, 0.45], [0.10, 0.50, 0.35], [-0.80, 0.15, 0.20]])
    assert abd_restricted_nash_score_np(q_port, base_idx=1, p_robust=0.0).chosen_idx == 0
    res_rob = abd_restricted_nash_score_np(q_port, base_idx=1, p_robust=0.25)
    assert res_rob.chosen_idx == 1 and res_rob.worst_mode_idx.tolist() == [0, 0, 0]
    assert res_rob.robustness_penalty[0] > res_rob.robustness_penalty[1]

    n_p, p_rob = u.shape[1], 0.30
    q_hard = abd_restricted_nash_score_np(u, base_idx=base_idx, p_robust=p_rob).q_abd
    q_const = np.array([[7.25, 7.25, 7.25], [-4.5, -4.5, -4.5]])
    for beta in (1.0e-6, 0.25, 2.0, 25.0, 1.0e6):
        gap = math.log(float(n_p)) / beta
        r_avg = abd_restricted_nash_score_np(
            u, base_idx=base_idx, p_robust=p_rob, softmin_beta=beta
        )
        r_boltz = abd_restricted_nash_score_np(
            u, base_idx=base_idx, p_robust=p_rob, softmin_beta=beta, softmin_mode="boltzmann"
        )
        r_lse = abd_restricted_nash_score_np(
            u, base_idx=base_idx, p_robust=p_rob, softmin_beta=beta, softmin_mode="lse"
        )
        assert bool(np.all(u_min - 1e-12 <= r_boltz.q_worst))
        assert bool(np.all(r_boltz.q_worst <= r_avg.q_worst + 1e-11))
        assert bool(np.all(r_avg.q_worst <= u_min + gap + 1e-11))
        assert bool(np.all(q_hard - 1e-12 <= r_boltz.q_abd))
        assert bool(np.all(r_boltz.q_abd <= r_avg.q_abd + 1e-11))
        assert bool(np.all(r_avg.q_abd <= q_hard + p_rob * gap + 1e-11))
        assert bool(np.all(u_min - gap - 1e-11 <= r_lse.q_worst))
        assert bool(np.all(r_lse.q_worst <= u_min + 1e-12))
        np.testing.assert_allclose(r_avg.q_worst - r_lse.q_worst, gap, atol=1.0e-9, rtol=1.0e-9)
        np.testing.assert_allclose(
            abd_restricted_nash_score_np(q_const, p_robust=p_rob, softmin_beta=beta).q_worst,
            q_const[:, 0],
            atol=1.0e-14,
        )
        np.testing.assert_allclose(
            abd_restricted_nash_score_np(
                u + 19.5, base_idx=base_idx, p_robust=p_rob, softmin_beta=beta
            ).q_worst,
            r_avg.q_worst + 19.5,
            atol=1.0e-10,
        )

    # Extreme +/-1e308 boltzmann overflow guard, subnormal beta=5e-324, P==1 & bool/float index.
    q_ext = np.array([[-1.0e308, 1.0e308], [1.0e4 - 0.5, 1.0e4]])
    rb_ext = abd_restricted_nash_score_np(q_ext, softmin_beta=1.0, softmin_mode="boltzmann")
    assert bool(np.all(np.isfinite(rb_ext.q_worst))) and rb_ext.q_worst[0] == -1.0e308
    r_sub = abd_restricted_nash_score_np(
        u, base_idx=base_idx, p_robust=p_rob, softmin_beta=5.0e-324
    )
    np.testing.assert_allclose(r_sub.q_worst, np.mean(u, axis=1), atol=1.0e-13)
    q_p1 = np.array([[1.2], [-3.4], [0.0]])
    for beta, mode in ((None, "lse_avg"), (5.0e-324, "lse_avg"), (2.0, "boltzmann"), (2.0, "lse")):
        rp = abd_restricted_nash_score_np(q_p1, base_idx=0, softmin_beta=beta, softmin_mode=mode)
        np.testing.assert_allclose(rp.q_abd, q_p1[:, 0], atol=1.0e-14)
    with pytest.raises(TypeError):
        abd_restricted_nash_score_np(q_port, base_idx=False)
    with pytest.raises(TypeError):
        abd_restricted_nash_score_np(q_port, base_idx=1.0)  # type: ignore[arg-type]


def test_multifidelity_crn_zero_bias_and_2x_speedup_variance_law() -> None:
    """Test 4: 5,000-trial zero bias, 2.55x VRF, Cauchy guard, scale invariance & outlier LOO."""
    rng = np.random.default_rng(11704)
    n_trials, k_arms, m_hf, m_extra = 5000, 3, 16, 48
    m_total, rho_target = m_hf + m_extra, 0.90
    q_true, sigmas = np.array([-0.35, 0.15, 0.60]), np.array([0.45, 0.30, 0.55])
    gamma_nl = np.array([0.20, -0.22, 0.18])
    delta_n = np.sqrt(1.0 - rho_target * rho_target - 2.0 * gamma_nl * gamma_nl)
    lf_scale = np.array([1.25, 0.80, 1.50])
    vrf_theory = 1.0 / (1.0 - (float(m_extra) / float(m_total)) * (rho_target * rho_target))

    q_mf_all, q_hf_all = np.empty((n_trials, k_arms)), np.empty((n_trials, k_arms))
    var_mf_hat, var_opt_hat = np.empty((n_trials, k_arms)), np.empty((n_trials, k_arms))

    for t in range(n_trials):
        z_c, e_c = rng.standard_normal((k_arms, m_hf)), rng.standard_normal((k_arms, m_hf))
        y_hf = q_true[:, None] + sigmas[:, None] * z_c
        y_lf_c = 10.0 + lf_scale[:, None] * (
            rho_target * z_c + gamma_nl[:, None] * (z_c * z_c) + delta_n[:, None] * e_c
        )
        z_e, e_e = rng.standard_normal((k_arms, m_extra)), rng.standard_normal((k_arms, m_extra))
        y_lf_e = 10.0 + lf_scale[:, None] * (
            rho_target * z_e + gamma_nl[:, None] * (z_e * z_e) + delta_n[:, None] * e_e
        )
        res = multifidelity_crn_estimate_np(y_hf, y_lf_c, y_lf_e, beta_mode="cross_fit")
        q_mf_all[t], q_hf_all[t] = res.q_mf, res.q_hf
        var_mf_hat[t], var_opt_hat[t] = res.var_mf, res.var_mf_opt
        if t == 0:
            q_ref, c_ref = _brute_force_loo_mf_crn(y_hf, y_lf_c, y_lf_e, 4.0)
            np.testing.assert_allclose(res.q_mf, q_ref, atol=1.0e-12, rtol=1.0e-12)
            np.testing.assert_allclose(res.c_opt, c_ref, atol=1.0e-12, rtol=1.0e-12)
            r_ols = multifidelity_crn_estimate_np(y_hf, y_lf_c, y_lf_e, beta_mode="ols")
            y_lf_all = np.concatenate([y_lf_c, y_lf_e], axis=1)
            q_dir = np.mean(y_hf, axis=1) - r_ols.c_opt * (
                np.mean(y_lf_c, axis=1) - np.mean(y_lf_all, axis=1)
            )
            np.testing.assert_allclose(r_ols.q_mf, q_dir, atol=1.0e-13, rtol=1.0e-13)

    bias = np.mean(q_mf_all, axis=0) - q_true
    se = np.std(q_mf_all, axis=0, ddof=1) / math.sqrt(n_trials)
    assert bool(np.all(np.abs(bias) < 3.0 * se)), f"bias={bias}, 3*SE={3.0 * se}"

    emp_var_hf, emp_var_mf = np.var(q_hf_all, axis=0, ddof=1), np.var(q_mf_all, axis=0, ddof=1)
    emp_vrf = emp_var_hf / emp_var_mf
    assert bool(np.all(np.abs(emp_vrf - vrf_theory) / vrf_theory < 0.10)), f"emp_vrf={emp_vrf}"
    np.testing.assert_allclose(np.mean(var_mf_hat, axis=0), emp_var_mf, rtol=0.06)
    np.testing.assert_allclose(np.mean(var_opt_hat, axis=0), emp_var_hf / vrf_theory, rtol=0.10)

    # Cauchy dof <= 2 guard: m=1..4 zero c_opt in cross_fit; m=1..3 zero c_opt in ols/shrunk_ols.
    for m_s in (1, 2, 3, 4):
        yh_s, ylc_s = rng.standard_normal((2, m_s)), rng.standard_normal((2, m_s))
        yle_s = rng.standard_normal((2, 12))
        rc = multifidelity_crn_estimate_np(yh_s, ylc_s, yle_s, beta_mode="cross_fit")
        np.testing.assert_allclose(rc.c_opt, np.zeros(2), atol=1.0e-15)
        np.testing.assert_allclose(rc.q_mf, rc.q_hf, atol=1.0e-15)
        if m_s <= 3:
            for mode in ("ols", "shrunk_ols"):
                ro = multifidelity_crn_estimate_np(yh_s, ylc_s, yle_s, beta_mode=mode)
                np.testing.assert_allclose(ro.c_opt, np.zeros(2), atol=1.0e-15)

    # Scale invariance (1e-13, 1e-9), constant 1e14+0.1 guard, shrink_prior_n=0 continuity & outlier.
    yh0 = rng.standard_normal((2, 16))
    ylc0 = 0.85 * yh0 + 0.25 * rng.standard_normal((2, 16))
    yle0 = 0.85 * rng.standard_normal((2, 48)) + 0.25 * rng.standard_normal((2, 48))
    r_unit = multifidelity_crn_estimate_np(yh0, ylc0, yle0)
    for sc in (1.0e-13, 1.0e-9):
        r_sc = multifidelity_crn_estimate_np(yh0 * sc, ylc0 * sc, yle0 * sc)
        np.testing.assert_allclose(r_sc.rho, r_unit.rho, atol=1.0e-12)
        np.testing.assert_allclose(r_sc.c_opt, r_unit.c_opt, atol=1.0e-12)
        np.testing.assert_allclose(r_sc.vrf, r_unit.vrf, rtol=1.0e-12)
    r_c14 = multifidelity_crn_estimate_np(
        yh0, np.full((2, 16), 1.0e14 + 0.1), np.full((2, 48), 1.0e14 + 0.1)
    )
    np.testing.assert_allclose(r_c14.c_opt, np.zeros(2), atol=1.0e-15)
    np.testing.assert_allclose(r_c14.q_mf, r_c14.q_hf, atol=1.0e-14)
    np.testing.assert_allclose(r_c14.vrf, np.ones(2), atol=1.0e-14)
    r_p0 = multifidelity_crn_estimate_np(yh0, ylc0, yle0, shrink_prior_n=0.0)
    r_pe = multifidelity_crn_estimate_np(yh0, ylc0, yle0, shrink_prior_n=1.0e-12)
    np.testing.assert_allclose(r_p0.c_opt, r_pe.c_opt, atol=1.0e-10)
    yh_out, ylc_out = yh0.copy(), ylc0.copy()
    yh_out[0, 0], ylc_out[1, 3] = 1.0e14, -1.0e14
    r_out = multifidelity_crn_estimate_np(yh_out, ylc_out, yle0)
    q_oref, c_oref = _brute_force_loo_mf_crn(yh_out, ylc_out, yle0, 4.0)
    np.testing.assert_allclose(r_out.c_opt, c_oref, atol=1.0e-12, rtol=1.0e-12)
    np.testing.assert_allclose(r_out.q_mf, q_oref, atol=1.0e-10, rtol=1.0e-12)
    r_empty = multifidelity_crn_estimate_np(yh0, ylc0, np.empty((2, 0), dtype=np.float64))
    np.testing.assert_allclose(r_empty.q_mf, r_empty.q_hf, atol=1.0e-14)
    np.testing.assert_allclose(r_empty.vrf, np.ones(2), atol=1.0e-14)
    with pytest.raises(ValueError):
        multifidelity_crn_estimate_np(yh0, ylc0[:, :4], np.zeros((2, 8)))
    with pytest.raises(ValueError):
        multifidelity_crn_estimate_np(yh0, ylc0, np.zeros((2, 8)), beta_mode="bad")  # type: ignore[arg-type]
