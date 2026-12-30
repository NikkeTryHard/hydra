"""Fast CPU pytest suite for `hydra3_v8.wol_pf_reweight` (Wave-118F Track C)."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.legacy.wol_pf_reweight import (  # noqa: E402
    eps_tempered_action_loglik_np,
    fit_wol_pf_ood_cv_np,
    wol_pf_reweight_np,
)


def _naive_eps_loglik_ref(
    logits: np.ndarray,
    legal_mask: np.ndarray,
    obs_action_idx: int,
    temp: float,
    eps_mix: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Explicit per-world FP64 reference for moderate logits."""
    n_worlds = logits.shape[0]
    ell = np.full(n_worlds, -np.inf, dtype=np.float64)
    sv = legal_mask[:, obs_action_idx].copy()
    for m in range(n_worlds):
        if not sv[m]:
            continue
        idx = np.flatnonzero(legal_mask[m])
        z_m = logits[m, idx] / temp
        z_m = z_m - float(np.max(z_m))
        sm = np.exp(z_m)
        sm = sm / float(np.sum(sm))
        p_tilde = (1.0 - eps_mix) * sm + eps_mix / float(idx.size)
        obs_pos = int(np.flatnonzero(idx == obs_action_idx)[0])
        ell[m] = math.log(float(p_tilde[obs_pos])) - math.log(float(np.max(p_tilde)))
    return ell, sv


def test_eps_tempered_loglik_bounds_illegal_mask_and_layer1_physics() -> None:
    """Test 1: pure-NumPy isolation, mode norm, lower bound, NaN/-inf immunity, Layer-1 physics."""
    src_path = Path(__file__).resolve().parents[1] / "wol_pf_reweight.py"
    tree = ast.parse(src_path.read_text("utf-8"))
    imported = {
        a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
    } | {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert imported.isdisjoint({"jax", "jaxlib", "torch", "cupy", "flax", "optax", "scipy"})

    rng = np.random.default_rng(11901)
    n_worlds, n_act, obs = 48, 14, 3
    logits = rng.standard_normal((n_worlds, n_act)) * 3.0
    legal = rng.random((n_worlds, n_act)) > 0.25
    legal[:32, obs] = True
    legal[32:44, obs] = False
    legal[44:, :] = False  # zero legal actions
    legal[0, :] = False
    legal[0, obs] = True  # single legal action
    logits[1, obs] = float(np.max(logits[1, legal[1]])) + 1.0  # strict mode

    poison = logits.copy()
    for k, (r, c) in enumerate(np.argwhere(~legal)):
        poison[r, c] = (np.nan, -np.inf, np.inf)[k % 3]

    ell_clean, sv_clean = eps_tempered_action_loglik_np(logits, legal, obs, temp=1.5, eps_mix=0.05)
    ell_poison, sv_poison = eps_tempered_action_loglik_np(
        poison, legal, obs, temp=1.5, eps_mix=0.05
    )
    ell_ref, sv_ref = _naive_eps_loglik_ref(logits, legal, obs, temp=1.5, eps_mix=0.05)
    np.testing.assert_array_equal(sv_clean, sv_ref)
    np.testing.assert_array_equal(sv_poison, sv_clean)
    np.testing.assert_array_equal(ell_poison, ell_clean)
    np.testing.assert_allclose(ell_clean[sv_clean], ell_ref[sv_clean], atol=1.0e-13, rtol=1.0e-13)
    assert bool(np.all(ell_clean[sv_clean] <= 0.0)) and ell_clean[0] == 0.0 and ell_clean[1] == 0.0
    assert bool(np.all(~sv_clean[32:])) and bool(np.all(np.isneginf(ell_clean[~sv_clean])))
    lb = np.log(0.05 / np.sum(legal, axis=1, dtype=np.float64)[sv_clean])
    assert bool(np.all(ell_clean[sv_clean] >= lb))

    # Extreme +/-1e5 and +/-1e308 logits + high temp (P1-1: divide before subtract; finite clamp).
    z_ext = np.zeros((4, 10), dtype=np.float64)
    z_ext[:, 0], z_ext[:, obs] = 1.0e5, -1.0e5
    m_ext = np.ones((4, 10), dtype=bool)
    m_ext[3, obs] = False
    ell_ext, sv_ext = eps_tempered_action_loglik_np(z_ext, m_ext, obs, temp=1.5, eps_mix=0.05)
    assert bool(np.all(sv_ext[:3])) and not bool(sv_ext[3]) and bool(np.isneginf(ell_ext[3]))
    assert bool(np.all(np.isfinite(ell_ext[:3]))) and bool(
        np.all(ell_ext[:3] >= math.log(0.05 / 10.0))
    )
    ell_e0, _ = eps_tempered_action_loglik_np(z_ext, m_ext, obs, temp=2.0, eps_mix=0.0)
    np.testing.assert_allclose(ell_e0[:3], -1.0e5, rtol=1.0e-13)
    ell_e1, sv_e1 = eps_tempered_action_loglik_np(z_ext, m_ext, obs, temp=1.5, eps_mix=1.0)
    assert bool(np.all(ell_e1[:3] == 0.0)) and not bool(sv_e1[3]) and bool(np.isneginf(ell_e1[3]))

    z_big = np.array([[1.0e308, -1.0e308], [1.0e308, 1.0e308]], dtype=np.float64)
    m_big = np.ones((2, 2), dtype=bool)
    ell_hi_t, sv_hi_t = eps_tempered_action_loglik_np(z_big, m_big, 1, temp=1.0e308, eps_mix=0.0)
    assert bool(np.all(sv_hi_t))
    np.testing.assert_allclose(ell_hi_t, np.array([-2.0, 0.0]), rtol=1.0e-13, atol=1.0e-13)
    ell_clamp, sv_clamp = eps_tempered_action_loglik_np(z_big, m_big, 1, temp=1.0, eps_mix=0.0)
    assert bool(np.all(sv_clamp)) and bool(np.all(np.isfinite(ell_clamp)))
    r_pipe = wol_pf_reweight_np(np.zeros(2), ell_clamp, sv_clamp)
    assert bool(np.all(np.isfinite(r_pipe.w1))) and r_pipe.ess_ratio >= 0.50

    # Fail-closed validation (bounds + strict bool/complex/mask dtypes).
    with pytest.raises(ValueError, match="temp"):
        eps_tempered_action_loglik_np(logits, legal, obs, temp=0.0)
    with pytest.raises(ValueError, match="eps_mix"):
        eps_tempered_action_loglik_np(logits, legal, obs, eps_mix=1.01)
    with pytest.raises(TypeError, match="obs_action_idx"):
        eps_tempered_action_loglik_np(logits, legal, True)
    with pytest.raises(TypeError, match="temp"):
        eps_tempered_action_loglik_np(logits, legal, obs, temp=complex(1.5, 0.0))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real numeric"):
        eps_tempered_action_loglik_np(logits.astype(np.complex128), legal, obs)
    with pytest.raises(TypeError, match="real numeric"):
        eps_tempered_action_loglik_np(legal, legal, obs)
    with pytest.raises(TypeError, match="bool dtype"):
        eps_tempered_action_loglik_np(logits, legal.astype(np.float64), obs)
    bad_z = logits.copy()
    bad_z[0, obs] = np.nan
    with pytest.raises(ValueError, match="finite"):
        eps_tempered_action_loglik_np(bad_z, legal, obs)


def test_wol_pf_bounded_pif_prevents_s6_ood_collapse() -> None:
    """Test 2: S6-style OOD surprise collapses naive Bayes to ~6% ESS; WoL-PF holds >=50%."""
    n_worlds, n_act, obs = 192, 14, 0
    legal = np.ones((n_worlds, n_act), dtype=bool)
    logits = np.zeros((n_worlds, n_act), dtype=np.float64)
    logits[:180, obs] = math.log(1.0e-5) - math.log((1.0 - 1.0e-5) / (n_act - 1))
    logits[180:, obs] = math.log(0.25) - math.log(0.75 / (n_act - 1))
    log_w0 = np.zeros(n_worlds, dtype=np.float64)

    ell_naive, sv_naive = eps_tempered_action_loglik_np(logits, legal, obs, temp=1.0, eps_mix=0.0)
    res_naive = wol_pf_reweight_np(
        log_w0, ell_naive, sv_naive, beta_max=1.0, q_scale=1.0e9, ess_floor_ratio=0.0
    )
    assert 11.5 <= res_naive.ess_after <= 12.5 and res_naive.ess_ratio < 0.07

    ell_pf, sv_pf = eps_tempered_action_loglik_np(logits, legal, obs, temp=1.5, eps_mix=0.05)
    res_pf = wol_pf_reweight_np(
        log_w0, ell_pf, sv_pf, beta_max=1.0, q_scale=2.0, ess_floor_ratio=0.50
    )
    assert res_pf.d_bar > 1.5 and 0.0 < res_pf.gamma_s < 0.75
    assert res_pf.ess_before == pytest.approx(192.0, abs=1.0e-12)
    assert res_pf.ess_after >= 0.50 * res_pf.ess_before and res_pf.ess_ratio >= 0.50
    assert float(np.sum(res_pf.w1[180:])) > 12.0 / 192.0
    np.testing.assert_allclose(np.sum(res_pf.w1), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(np.exp(res_pf.log_w1), res_pf.w1, atol=1.0e-14)

    # Bounded PIF check across severities 2 -> 1000: IMQ gamma_s * d_bar < beta_max * q_scale^2,
    # gamma_s damps monotonically, floor actively binds on extreme surprise, and gamma_eff * |ell|
    # stays strictly bounded.
    gammas: list[float] = []
    swings: list[float] = []
    for severity in (2.0, 10.0, 50.0, 200.0, 1000.0):
        ell_sev = np.full(n_worlds, -severity, dtype=np.float64)
        ell_sev[180:] = 0.0
        r_sev = wol_pf_reweight_np(
            log_w0, ell_sev, None, beta_max=1.0, q_scale=2.0, ess_floor_ratio=0.50
        )
        gammas.append(r_sev.gamma_s)
        swings.append(r_sev.gamma_eff * severity)
        assert r_sev.gamma_s * r_sev.d_bar < 4.0  # strict IMQ bound: beta_max * q_scale^2
        assert r_sev.ess_after >= 96.0 and r_sev.ess_ratio >= 0.50
        if severity >= 10.0:
            assert r_sev.floor_active and r_sev.gamma_eff < r_sev.gamma_s
    assert all(gammas[i + 1] <= gammas[i] for i in range(len(gammas) - 1))
    assert max(swings) < 4.5

    # Tight bisection accuracy when Layer-4 floor actively binds.
    ell_bind = np.full(n_worlds, -12.0, dtype=np.float64)
    ell_bind[180:] = 0.0
    r_bind = wol_pf_reweight_np(
        log_w0, ell_bind, None, beta_max=1.0, q_scale=10.0, ess_floor_ratio=0.50, bisect_iters=24
    )
    assert r_bind.floor_active and r_bind.gamma_eff < r_bind.gamma_s
    assert 0.50 <= r_bind.ess_ratio <= 0.50 + 1.0e-5


def test_wol_pf_extracts_signal_on_plausible_separating_moves_and_edge_cases() -> None:
    """Test 3: ID signal, partial -inf, fallback, 1e308/overflow, multi-modal, fail-closed."""
    n_worlds = 192
    log_w0 = np.zeros(n_worlds, dtype=np.float64)
    ell_id = np.concatenate([np.zeros(96), np.full(96, -1.8)])
    res_id = wol_pf_reweight_np(log_w0, ell_id, beta_max=1.0, q_scale=2.0, ess_floor_ratio=0.50)
    assert not res_id.floor_active and res_id.gamma_eff == res_id.gamma_s
    assert res_id.gamma_eff > 0.80 and res_id.ess_ratio > 0.65
    assert float(np.sum(res_id.w1[:96])) > 0.80

    # Partial -inf in log_w0 + partial struct_valid=False + all_struct_rejected fallback.
    lw_part = np.zeros(64, dtype=np.float64)
    lw_part[:10] = -np.inf
    sv_part = np.ones(64, dtype=bool)
    sv_part[10:20] = False
    ell_part = np.linspace(-2.0, 0.0, 64, dtype=np.float64)
    ell_part[10:20] = -np.inf
    res_part = wol_pf_reweight_np(lw_part, ell_part, sv_part)
    assert not res_part.all_struct_rejected and bool(np.all(np.isneginf(res_part.log_w1[:20])))
    assert bool(np.all(res_part.w1[:20] == 0.0)) and res_part.ess_before == pytest.approx(44.0)
    np.testing.assert_allclose(np.sum(res_part.w1), 1.0, atol=1.0e-14)

    sv_none = np.zeros(64, dtype=bool)
    sv_none[:10] = True
    res_fb = wol_pf_reweight_np(lw_part, np.full(64, -np.inf), sv_none)
    assert res_fb.all_struct_rejected and not res_fb.floor_active and math.isinf(res_fb.d_bar)
    assert res_fb.gamma_s == 0.0 and res_fb.gamma_eff == 0.0 and res_fb.ess_ratio == 1.0
    assert bool(np.all(np.isneginf(res_fb.log_w1[:10])))
    np.testing.assert_allclose(res_fb.w1[10:], 1.0 / 54.0, atol=1.0e-14)

    # beta_max=0.0, ess_floor_ratio=1.0 (uniform, constant, and non-uniform ESS lift).
    res_b0 = wol_pf_reweight_np(lw_part, ell_part, sv_part, beta_max=0.0)
    assert res_b0.gamma_s == 0.0 and res_b0.gamma_eff == 0.0 and not res_b0.floor_active
    np.testing.assert_allclose(res_b0.w1[20:], 1.0 / 44.0, atol=1.0e-14)
    res_f1 = wol_pf_reweight_np(log_w0, ell_id, ess_floor_ratio=1.0)
    assert res_f1.floor_active and res_f1.ess_after >= res_f1.ess_before and res_f1.ess_ratio >= 1.0
    np.testing.assert_allclose(res_f1.w1, 1.0 / n_worlds, atol=1.0e-6)
    res_const = wol_pf_reweight_np(log_w0, np.full(n_worlds, -1.25), ess_floor_ratio=1.0)
    assert not res_const.floor_active and res_const.ess_ratio == pytest.approx(1.0, abs=1.0e-14)
    res_lift = wol_pf_reweight_np(
        np.log(np.array([0.95, 0.05])), np.array([-2.0, 0.0]), ess_floor_ratio=1.0
    )
    assert not res_lift.floor_active and res_lift.ess_after > res_lift.ess_before

    # 1e308 shift invariance + P0-1/P1-2 extreme overflow regressions.
    rng = np.random.default_rng(11903)
    lw_nu = rng.standard_normal(48) * 1.5
    lw_nu[:4] = -np.inf
    ell_nu = -np.abs(rng.standard_normal(48))
    ref_nu = wol_pf_reweight_np(lw_nu, ell_nu)
    for shift in (math.log(1.0e308), -math.log(1.0e308)):
        got = wol_pf_reweight_np(np.where(np.isfinite(lw_nu), lw_nu + shift, -np.inf), ell_nu)
        np.testing.assert_allclose(got.w1, ref_nu.w1, atol=1.0e-13)
        np.testing.assert_allclose(got.log_w1[4:], ref_nu.log_w1[4:], atol=1.0e-12)
        assert got.d_bar == pytest.approx(ref_nu.d_bar, rel=1.0e-12, abs=1.0e-12)
    ref_uni = wol_pf_reweight_np(lw_part, ell_part, sv_part)
    for big in (1.0e308, -1.0e308):
        got_big = wol_pf_reweight_np(
            np.where(np.isfinite(lw_part), big, -np.inf), ell_part, sv_part
        )
        np.testing.assert_allclose(got_big.w1, ref_uni.w1, atol=1.0e-14)
        np.testing.assert_allclose(got_big.log_w1[20:], ref_uni.log_w1[20:], atol=1.0e-13)

    # P0-1: [1e308, -1e308] + beta_max=2.0 cancels to exact [0.5, 0.5] (no -inf - (-inf) NaN).
    r_ovf = wol_pf_reweight_np(
        np.array([1.0e308, -1.0e308]),
        np.array([-1.0e308, 0.0]),
        beta_max=2.0,
        q_scale=1.0e200,
        ess_floor_ratio=0.50,
    )
    assert bool(np.all(np.isfinite(r_ovf.w1))) and math.isfinite(r_ovf.ess_after)
    np.testing.assert_allclose(r_ovf.w1, np.array([0.5, 0.5]), atol=1.0e-14)
    assert r_ovf.ess_after == pytest.approx(2.0, abs=1.0e-12) and r_ovf.ess_ratio >= 0.50

    # P1-2: beta_max=1e308 bisection midpoint `lo + 0.5 * (hi - lo)` stays finite.
    r_huge_b = wol_pf_reweight_np(
        np.zeros(8), np.linspace(0.0, -4.0, 8), beta_max=1.0e308, q_scale=1.0e200, bisect_iters=64
    )
    assert r_huge_b.floor_active and math.isfinite(r_huge_b.gamma_eff)
    assert math.isfinite(r_huge_b.ess_after) and r_huge_b.ess_ratio >= 0.50

    # P2-1: Multi-modal non-uniform prior ESS floor sweep (200 adversarial roots, 0 violations).
    for _ in range(200):
        lw_mm = rng.normal(0.0, 4.0, size=32)
        ell_mm = -rng.exponential(3.0, size=32)
        r_mm = wol_pf_reweight_np(lw_mm, ell_mm, beta_max=2.0, q_scale=5.0, ess_floor_ratio=0.50)
        assert bool(np.all(np.isfinite(r_mm.w1))) and r_mm.ess_ratio >= 0.50
        assert r_mm.ess_after >= 0.50 * r_mm.ess_before

    # Fail-closed validation (bounds + strict bool/complex/mask dtypes).
    for bad_kw in (
        {"q_scale": 0.0},
        {"q_scale": -2.0},
        {"q_scale": math.nan},
        {"beta_max": -0.1},
        {"ess_floor_ratio": 1.1},
        {"bisect_iters": 0},
    ):
        with pytest.raises(ValueError):
            wol_pf_reweight_np(log_w0, ell_id, **bad_kw)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="beta_max"):
        wol_pf_reweight_np(log_w0, ell_id, beta_max=complex(1.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real numeric"):
        wol_pf_reweight_np(np.array([0.0 + 0.0j, 0.0 + 0.0j]), np.zeros(2))
    with pytest.raises(TypeError, match="real numeric"):
        wol_pf_reweight_np(np.array([True, False]), np.zeros(2))
    with pytest.raises(TypeError, match="bool dtype"):
        wol_pf_reweight_np(np.zeros(4), np.zeros(4), np.array([1.0, 1.0, 0.0, 1.0]))
    with pytest.raises(ValueError, match="finite"):
        wol_pf_reweight_np(np.full(8, -np.inf), np.zeros(8))
    with pytest.raises(ValueError, match="NaN"):
        wol_pf_reweight_np(np.array([0.0, np.nan]), np.zeros(2))
    with pytest.raises(ValueError, match=r"<= 0\.0"):
        wol_pf_reweight_np(np.zeros(4), np.array([0.0, 0.2, -1.0, -0.5]))
    with pytest.raises(ValueError, match="finite"):
        wol_pf_reweight_np(np.zeros(4), np.array([0.0, -np.inf, -1.0, -0.5]))


def test_wol_pf_leave_one_bot_out_cv_calibration() -> None:
    """Test 4: LOBO cross-bot CV beats naive Bayes & prior, zero leakage, P0-2 & dtype guards."""
    rng = np.random.default_rng(11904)
    n_bots, roots_per_bot, n_worlds = 3, 90, 96
    r_total = n_bots * roots_per_bot

    log_w0 = np.zeros((r_total, n_worlds), dtype=np.float64)
    ell_plus = np.zeros((r_total, n_worlds), dtype=np.float64)
    world_event = np.zeros((r_total, n_worlds), dtype=np.float64)
    y_true = np.zeros(r_total, dtype=np.float64)
    bot_ids = np.repeat(np.arange(n_bots, dtype=np.int64), roots_per_bot)

    for b, (rate, sev) in enumerate(zip((0.24, 0.28, 0.22), (11.0, 12.5, 10.0))):
        for k in range(roots_per_bot):
            r = b * roots_per_bot + k
            y_r = float(k % 2)
            y_true[r] = y_r
            half = n_worlds // 2
            world_event[r, :half] = 0.88 if y_r == 1.0 else 0.12
            world_event[r, half:] = 0.12 if y_r == 1.0 else 0.88
            if rng.random() < rate:
                ell_plus[r, :] = -sev + rng.uniform(-0.3, 0.0, size=n_worlds)
                ell_plus[r, -6:] = rng.uniform(-0.15, 0.0, size=6)
            else:
                ell_plus[r, :half] = rng.uniform(-0.35, 0.0, size=half)
                ell_plus[r, half:] = rng.uniform(-2.2, -1.2, size=half)

    naive_nlls = np.empty(r_total, dtype=np.float64)
    naive_ess = np.empty(r_total, dtype=np.float64)
    for r in range(r_total):
        rn = wol_pf_reweight_np(
            log_w0[r], ell_plus[r], beta_max=1.0, q_scale=1.0e9, ess_floor_ratio=0.0
        )
        p_n = float(np.clip(np.dot(rn.w1, world_event[r]), 1.0e-6, 1.0 - 1.0e-6))
        naive_nlls[r] = -(y_true[r] * math.log(p_n) + (1.0 - y_true[r]) * math.log(1.0 - p_n))
        naive_ess[r] = rn.ess_ratio
    naive_macro_nll = float(np.mean([np.mean(naive_nlls[bot_ids == b]) for b in range(n_bots)]))
    assert float(np.min(naive_ess)) < 0.10
    prior_nll = math.log(2.0)

    cv = fit_wol_pf_ood_cv_np(
        log_w0,
        ell_plus,
        world_event,
        y_true,
        bot_ids,
        beta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
        q_scale_grid=(0.5, 1.0, 2.0, 4.0),
        ess_floor_ratio=0.50,
    )
    assert len(cv.folds) == 3 and len(cv.grid) == 20
    assert cv.best_beta_max > 0.0 and math.isfinite(cv.best_q_scale)
    assert cv.lobo_min_ess_ratio >= 0.50 and cv.lobo_p01_ess_ratio >= 0.50
    assert cv.best_min_ess_ratio >= 0.50 and cv.best_p01_ess_ratio >= 0.50
    assert cv.lobo_nll < naive_macro_nll - 0.15 and cv.lobo_nll < prior_nll - 0.10
    for fold in cv.folds:
        bot_naive = float(np.mean(naive_nlls[bot_ids == fold.bot_id]))
        assert fold.heldout_min_ess_ratio >= 0.50 and fold.heldout_p01_ess_ratio >= 0.50
        assert fold.heldout_nll < bot_naive - 0.10 and fold.heldout_nll < prior_nll - 0.08

    # Direct LOBO no-leak mutation test: corrupting bot 0's labels/events must not change fold 0's
    # selected (beta_max, q_scale).
    y_mut, we_mut = y_true.copy(), world_event.copy()
    m0 = bot_ids == 0
    y_mut[m0] = 1.0 - y_mut[m0]
    we_mut[m0] = 1.0 - we_mut[m0]
    cv_mut = fit_wol_pf_ood_cv_np(
        log_w0,
        ell_plus,
        we_mut,
        y_mut,
        bot_ids,
        beta_grid=(0.0, 0.25, 0.5, 0.75, 1.0),
        q_scale_grid=(0.5, 1.0, 2.0, 4.0),
        ess_floor_ratio=0.50,
    )
    assert cv_mut.folds[0].selected_beta_max == cv.folds[0].selected_beta_max
    assert cv_mut.folds[0].selected_q_scale == cv.folds[0].selected_q_scale

    # P0-2: exact 0/1 predictions with minimum valid prob_eps=eps_mach stay finite; 1e-17 rejected.
    we_ext = np.round(world_event)
    cv_eps = fit_wol_pf_ood_cv_np(
        log_w0[:180],
        ell_plus[:180],
        we_ext[:180],
        y_true[:180],
        bot_ids[:180],
        beta_grid=(0.0, 0.5),
        q_scale_grid=(1.0, 2.0),
        prob_eps=float(np.finfo(np.float64).eps),
    )
    assert math.isfinite(cv_eps.lobo_nll) and math.isfinite(cv_eps.best_nll)

    # 3D multi-tile world_event [R, N, K] with partial -inf dead worlds.
    we3 = np.stack([world_event, 1.0 - world_event], axis=-1)
    y3 = np.stack([y_true, 1.0 - y_true], axis=-1)
    lw_dead = log_w0.copy()
    lw_dead[:, 0] = -np.inf
    cv3 = fit_wol_pf_ood_cv_np(
        lw_dead, ell_plus, we3, y3, bot_ids, beta_grid=(0.0, 0.5, 1.0), q_scale_grid=(1.0, 2.0)
    )
    assert cv3.lobo_min_ess_ratio >= 0.50 and cv3.lobo_nll < prior_nll - 0.10

    # Fail-closed CV validation (single bot, empty grid, P0-2 prob_eps, P2-2 uint64, strict dtypes).
    with pytest.raises(ValueError, match="at least 2"):
        fit_wol_pf_ood_cv_np(log_w0, ell_plus, world_event, y_true, np.zeros(r_total, dtype=int))
    with pytest.raises(ValueError, match="beta_grid"):
        fit_wol_pf_ood_cv_np(log_w0, ell_plus, world_event, y_true, bot_ids, beta_grid=())
    with pytest.raises(ValueError, match="prob_eps"):
        fit_wol_pf_ood_cv_np(log_w0, ell_plus, world_event, y_true, bot_ids, prob_eps=0.5)
    with pytest.raises(ValueError, match="prob_eps"):
        fit_wol_pf_ood_cv_np(log_w0, ell_plus, world_event, y_true, bot_ids, prob_eps=1.0e-17)
    u64_bots = np.full(r_total, np.uint64(1 << 63), dtype=np.uint64)
    u64_bots[:10] = np.uint64(0)
    with pytest.raises(ValueError, match="uint64"):
        fit_wol_pf_ood_cv_np(log_w0, ell_plus, world_event, y_true, u64_bots)
    with pytest.raises(TypeError, match="bool dtype"):
        fit_wol_pf_ood_cv_np(
            log_w0, ell_plus, world_event, y_true, bot_ids, struct_valid=np.ones_like(log_w0)
        )
