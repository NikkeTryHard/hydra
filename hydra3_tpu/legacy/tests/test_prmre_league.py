"""Fast CPU-only unit tests for Hydra3 v8 PR-MRE water-filling & correlated 1v3 league solver.

Pure FP64 NumPy test suite verifying zero JAX/GPU/TPU import, exact LP global optimality
against 10,000 feasible simplex perturbations, rare-outlier DRO over-hedging prevention,
smooth log-space dual KKT convergence, LCB 1v3 regret damping, and Hamilton apportionment.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

_MODULE_PATH = Path(__file__).resolve().parents[2] / "hydra3_tpu" / "legacy" / "prmre_league.py"

if TYPE_CHECKING:
    from hydra3_tpu.legacy.prmre_league import (
        compute_1v3_regret_ledger,
        plan_correlated_1v3_schedule,
        solve_prmre_waterfill,
    )
else:
    _spec = importlib.util.spec_from_file_location("hydra3_tpu_prmre_league", _MODULE_PATH)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    compute_1v3_regret_ledger = _mod.compute_1v3_regret_ledger
    plan_correlated_1v3_schedule = _mod.plan_correlated_1v3_schedule
    solve_prmre_waterfill = _mod.solve_prmre_waterfill


def _sample_feasible_simplex_points(
    rng: np.random.Generator,
    prior: np.ndarray,
    rare_mask: np.ndarray,
    tv_budget: float,
    rare_cap: float,
    min_floor: float,
    n_points: int,
    anchor: np.ndarray,
) -> np.ndarray:
    """Generate `n_points` diverse feasible points (interior + boundary-biased) in O(n_points)."""
    k = prior.size
    free_mass = 1.0 - float(k) * min_floor
    pts: list[np.ndarray] = []

    def _project_and_collect(cands: np.ndarray) -> None:
        # Enforce rare cap by transferring excess rare mass onto non-rare entries.
        if bool(np.any(rare_mask)):
            r_idx = np.flatnonzero(rare_mask)
            c_idx = np.flatnonzero(~rare_mask)
            r_sum = np.sum(cands[:, r_idx], axis=1)
            over = r_sum > rare_cap
            if bool(np.any(over)):
                r_slack = np.sum(cands[over][:, r_idx] - min_floor, axis=1)
                target_slack = rare_cap - float(r_idx.size) * min_floor
                scale = np.where(r_slack > 0.0, target_slack / np.maximum(r_slack, 1.0e-30), 0.0)
                excess = r_sum[over] - rare_cap
                cands[np.ix_(over, r_idx)] = (
                    min_floor + (cands[np.ix_(over, r_idx)] - min_floor) * scale[:, None]
                )
                c_w = rng.dirichlet(np.ones(c_idx.size), size=int(np.sum(over)))
                cands[np.ix_(over, c_idx)] += excess[:, None] * c_w

        # Pull candidates radially toward `anchor` (known feasible) if TV exceeds budget.
        tv = 0.5 * np.sum(np.abs(cands - prior[None, :]), axis=1)
        over_tv = tv > tv_budget
        if bool(np.any(over_tv)):
            a_tv = 0.5 * float(np.sum(np.abs(anchor - prior)))
            denom = np.maximum(tv[over_tv] - a_tv, 1.0e-15)
            alpha = np.clip((tv_budget - a_tv) / denom, 0.0, 1.0) * rng.uniform(
                0.85, 1.0, size=int(np.sum(over_tv))
            )
            cands[over_tv] = anchor[None, :] + alpha[:, None] * (cands[over_tv] - anchor[None, :])

        # Exact feasibility filter guarantees every retained sample obeys every constraint.
        ok = (
            (np.abs(np.sum(cands, axis=1) - 1.0) <= 1.0e-11)
            & (np.min(cands, axis=1) >= min_floor - 1.0e-12)
            & (0.5 * np.sum(np.abs(cands - prior[None, :]), axis=1) <= tv_budget + 1.0e-12)
        )
        if bool(np.any(rare_mask)):
            ok &= np.sum(cands[:, rare_mask], axis=1) <= rare_cap + 1.0e-12
        if bool(np.any(ok)):
            pts.append(cands[ok])

    # Mix broad Dirichlet, peaky vertex-seeking Dirichlet, and local perturbations near `anchor`.
    batch = max(n_points // 2, 2000)
    while sum(p.shape[0] for p in pts) < n_points:
        c_broad = min_floor + free_mass * rng.dirichlet(np.ones(k), size=batch)
        c_peaky = min_floor + free_mass * rng.dirichlet(np.full(k, 0.15), size=batch)
        noise = rng.normal(0.0, 0.05, size=(batch, k))
        noise -= np.mean(noise, axis=1, keepdims=True)
        c_local = np.maximum(anchor[None, :] + noise, min_floor)
        c_local = min_floor + free_mass * (
            (c_local - min_floor)
            / np.maximum(np.sum(c_local - min_floor, axis=1, keepdims=True), 1.0e-15)
        )
        _project_and_collect(np.vstack((c_broad, c_peaky, c_local)))
    return np.vstack(pts)[:n_points]


def test_prmre_waterfill_exact_lp_optimality_and_constraints() -> None:
    """Prove exact global LP optimality against 10,000 feasible perturbations and zero JAX import."""
    tree = ast.parse(_MODULE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("jax") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("jax")

    rng = np.random.default_rng(20261227)
    scenarios = [
        # Regime 2: rare outlier dominates regrets, rare cap binding, min_floor active, prior below floor.
        (
            np.array([2.4, 0.7, 3.1, 0.2, 8.5, 1.5], dtype=np.float64),
            np.array([0.22, 0.25, 0.01, 0.22, 0.18, 0.12], dtype=np.float64),
            np.array([False, False, False, False, True, False], dtype=np.bool_),
            0.35,
            0.15,
            0.03,
        ),
        # Regime 1: rare cap unsaturated (rare has cheap item cheaper than common).
        (
            np.array([10.0, 0.1, 4.5, 3.8], dtype=np.float64),
            np.array([0.05, 0.05, 0.45, 0.45], dtype=np.float64),
            np.array([True, True, False, False], dtype=np.bool_),
            0.10,
            0.20,
            0.0,
        ),
        # Subcase G1: highest regret in non-rare common set, prior rare exceeds delta.
        (
            np.array([5.0, 1.0, 0.5, 3.0, 2.0], dtype=np.float64),
            np.array([0.15, 0.20, 0.20, 0.25, 0.20], dtype=np.float64),
            np.array([False, False, False, True, True], dtype=np.bool_),
            0.40,
            0.18,
            0.02,
        ),
        # Tied maxima with no-rare mask.
        (
            np.array([4.0, 4.0, 1.0, 1.0], dtype=np.float64),
            np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64),
            np.array([False, False, False, False], dtype=np.bool_),
            0.30,
            0.15,
            0.05,
        ),
    ]

    for idx, (regrets, prior, rmask, tv_b, delta, floor) in enumerate(scenarios):
        res = solve_prmre_waterfill(
            regrets,
            prior,
            shift_budget_tv=tv_b,
            rare_cap_delta=delta,
            rare_mask=rmask,
            min_floor=floor,
            temperature=0.0,
        )
        assert res.sum_err <= 1.0e-12
        assert res.tv_used <= tv_b + 1.0e-12
        assert res.min_weight >= floor - 1.0e-12
        if bool(np.any(rmask)):
            assert res.rare_mass <= delta + 1.0e-12
        assert res.kkt_residual <= 1.0e-12
        assert abs(res.expected_regret - float(np.dot(res.mu, regrets))) <= 1.0e-14
        assert abs(res.uniform_regret - float(np.mean(regrets))) <= 1.0e-14
        assert abs(res.dro_maxmin_regret - float(np.max(regrets))) <= 1.0e-14

        n_samples = 10_000 if idx == 0 else 2_500
        feas = _sample_feasible_simplex_points(
            rng, prior, rmask, tv_b, delta, floor, n_samples, anchor=res.mu
        )
        assert feas.shape[0] == n_samples
        max_feas_regret = float(np.max(feas @ regrets))
        assert res.expected_regret >= max_feas_regret - 1.0e-12, (
            f"scenario {idx}: LP expected_regret {res.expected_regret:.12f} < "
            f"feasible sample max {max_feas_regret:.12f}"
        )


def test_prmre_prevents_dro_overhedging_on_rare_pathological_archetype() -> None:
    """PR-MRE caps rare outlier <= delta while concentrating shift budget on top plausible opp."""
    # Archetypes: [S4 Guardian, East Aggro, 3-Copy Exploiter, Historical, Pathological Outlier]
    regrets = np.array([1.8, 1.1, 2.6, 0.4, 10.0], dtype=np.float64)
    rare_mask = np.array([False, False, False, False, True], dtype=np.bool_)

    # Case A: uniform prior (outlier starts at 0.20 > 0.15 rare cap -> trimmed to 0.15).
    res_unif = solve_prmre_waterfill(
        regrets,
        prior_mu=None,
        shift_budget_tv=0.35,
        rare_cap_delta=0.15,
        rare_mask=rare_mask,
    )
    expected_unif = np.array([0.20, 0.10, 0.55, 0.00, 0.15], dtype=np.float64)
    assert np.allclose(res_unif.mu, expected_unif, atol=1.0e-12)
    assert res_unif.dro_maxmin_regret == pytest.approx(10.0, abs=1.0e-12)
    assert res_unif.rare_mass <= 0.15 + 1.0e-12
    assert res_unif.mu[4] == pytest.approx(0.15, abs=1.0e-12)
    assert int(np.argmax(res_unif.mu)) == 2  # 3-Copy Exploiter dominates plausible mass
    assert res_unif.expected_regret < res_unif.dro_maxmin_regret
    assert res_unif.regret_gain_vs_prior > 0.0
    assert res_unif.tv_used == pytest.approx(0.35, abs=1.0e-12)

    # Case B: typicality prior (outlier starts at 0.05 < 0.15 -> capped at 0.15, +0.25 to Exploiter).
    prior_typ = np.array([0.25, 0.25, 0.25, 0.20, 0.05], dtype=np.float64)
    res_typ = solve_prmre_waterfill(
        regrets,
        prior_mu=prior_typ,
        shift_budget_tv=0.35,
        rare_cap_delta=0.15,
        rare_mask=rare_mask,
    )
    expected_typ = np.array([0.25, 0.10, 0.50, 0.00, 0.15], dtype=np.float64)
    assert np.allclose(res_typ.mu, expected_typ, atol=1.0e-12)
    assert res_typ.rare_mass == pytest.approx(0.15, abs=1.0e-12)
    assert res_typ.mu[2] == pytest.approx(0.50, abs=1.0e-12)
    assert res_typ.expected_regret < res_typ.dro_maxmin_regret
    assert res_typ.regret_gain_vs_prior > 0.0


def test_prmre_smooth_temperature_and_edge_cases() -> None:
    """Verify smooth T -> 0+ convergence, KKT feasibility, edge cases, and fail-closed errors."""
    regrets = np.array([1.8, 1.1, 2.6, 0.4, 10.0], dtype=np.float64)
    prior = np.array([0.25, 0.25, 0.25, 0.20, 0.05], dtype=np.float64)
    rare_mask = np.array([False, False, False, False, True], dtype=np.bool_)
    lp_res = solve_prmre_waterfill(
        regrets,
        prior,
        shift_budget_tv=0.35,
        rare_cap_delta=0.15,
        rare_mask=rare_mask,
        min_floor=0.02,
        temperature=0.0,
    )

    prev_exp = -np.inf
    last_mu = lp_res.mu
    for temp in (2.0, 0.5, 0.1, 1.0e-2, 1.0e-4, 1.0e-6):
        sm = solve_prmre_waterfill(
            regrets,
            prior,
            shift_budget_tv=0.35,
            rare_cap_delta=0.15,
            rare_mask=rare_mask,
            min_floor=0.02,
            temperature=temp,
        )
        assert sm.sum_err <= 1.0e-12
        assert sm.tv_used <= 0.35 + 1.0e-12
        assert sm.rare_mass <= 0.15 + 1.0e-12
        assert sm.min_weight >= 0.02 - 1.0e-12
        assert sm.kkt_residual <= 1.0e-11
        assert sm.expected_regret >= prev_exp - 1.0e-11
        assert sm.expected_regret <= lp_res.expected_regret + 1.0e-12
        # Entropy-regularized objective must beat or equal the LP vertex.
        ent_sm = -float(np.sum(sm.mu * np.log(np.maximum(sm.mu, 1.0e-300))))
        ent_lp = -float(np.sum(lp_res.mu * np.log(np.maximum(lp_res.mu, 1.0e-300))))
        assert (
            sm.expected_regret + temp * ent_sm >= lp_res.expected_regret + temp * ent_lp - 1.0e-11
        )
        prev_exp = sm.expected_regret
        last_mu = sm.mu

    assert np.allclose(last_mu, lp_res.mu, atol=1.0e-4)
    assert abs(prev_exp - lp_res.expected_regret) < 1.0e-4

    # Edge cases: K=1, equal regrets, zero TV budget, no-rare vs all-rare.
    r_k1 = solve_prmre_waterfill(np.array([3.2]), temperature=0.1)
    assert np.allclose(r_k1.mu, [1.0], atol=1.0e-15) and r_k1.tv_used == 0.0

    p_eq = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)
    r_eq = solve_prmre_waterfill(np.full(4, 2.5), p_eq, shift_budget_tv=0.25, temperature=0.0)
    assert np.allclose(r_eq.mu, p_eq, atol=1.0e-14) and r_eq.tv_used <= 1.0e-14

    r_tv0 = solve_prmre_waterfill(
        regrets, prior, shift_budget_tv=0.0, rare_mask=rare_mask, temperature=0.2
    )
    assert np.allclose(r_tv0.mu, prior, atol=1.0e-14) and r_tv0.tv_used == 0.0

    r_none = solve_prmre_waterfill(regrets, prior, rare_mask=None)
    r_false = solve_prmre_waterfill(regrets, prior, rare_mask=np.zeros(5, dtype=np.bool_))
    assert np.allclose(r_none.mu, r_false.mu, atol=1.0e-14)

    r_all_rare = solve_prmre_waterfill(
        regrets, prior, rare_mask=np.ones(5, dtype=np.bool_), rare_cap_delta=1.0
    )
    assert r_all_rare.rare_mass == pytest.approx(1.0, abs=1.0e-12)

    # Fail-closed invalid inputs.
    with pytest.raises(ValueError):
        solve_prmre_waterfill(regrets, min_floor=0.25)  # 0.25 * 5 = 1.25 > 1.0
    with pytest.raises(ValueError):
        solve_prmre_waterfill(regrets, rare_mask=np.ones(5, dtype=np.bool_), rare_cap_delta=0.15)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(np.array([1.0, np.nan, 0.5]))
    with pytest.raises(ValueError):
        solve_prmre_waterfill(np.array([1.0, np.inf, 0.5]))
    with pytest.raises(ValueError):
        solve_prmre_waterfill(regrets, prior, shift_budget_tv=-0.01)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(regrets, prior, temperature=-0.1)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(regrets, prior, rare_cap_delta=1.2)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(regrets, np.array([0.5, 0.5, 0.5, 0.5, 0.5]))  # sum != 1
    with pytest.raises(ValueError):
        solve_prmre_waterfill(regrets, prior, rare_mask=np.array([0, 0, 0, 0, 1]))  # non-bool
    with pytest.raises(ValueError):
        # Prior puts 0.20 on rare outlier, delta=0.15 -> min TV is 0.05 > 0.01 budget.
        solve_prmre_waterfill(
            regrets, None, shift_budget_tv=0.01, rare_cap_delta=0.15, rare_mask=rare_mask
        )


def test_1v3_regret_ledger_and_correlated_schedule_apportionment() -> None:
    """Verify LCB noise damping, solo_gap, mode-fraction validation, and Hamilton accuracy."""
    u_1v3 = np.array([-0.30, -2.20, 0.80, -1.40, -0.10], dtype=np.float64)
    se_1v3 = np.array([0.80, 0.30, 0.20, 0.40, 0.50], dtype=np.float64)
    u_3v1 = np.array([0.20, 0.10, 1.10, 0.50, 0.05], dtype=np.float64)

    ledger = compute_1v3_regret_ledger(u_1v3, se_1v3, u_3v1=u_3v1, v_ref=0.0, lcb_z=0.5)
    expected_regrets = np.array([0.0, 2.05, 0.0, 1.20, 0.0], dtype=np.float64)
    assert np.allclose(ledger.regrets, expected_regrets, atol=1.0e-12)
    assert np.allclose(ledger.raw_regrets, [0.30, 2.20, 0.0, 1.40, 0.10], atol=1.0e-12)
    assert ledger.solo_gap is not None
    assert np.allclose(ledger.solo_gap, u_3v1 - u_1v3, atol=1.0e-12)
    assert ledger.worst_archetype_idx == 1
    assert np.array_equal(ledger.noise_suppressed_mask, [True, False, False, False, True])

    # Vector v_ref and omitted u_3v1.
    ledger_v = compute_1v3_regret_ledger(
        u_1v3, se_1v3, v_ref=np.array([0.5, 0.0, 1.0, 0.0, 0.0]), lcb_z=1.0
    )
    assert ledger_v.solo_gap is None
    assert np.allclose(ledger_v.regrets, [0.0, 1.90, 0.0, 1.00, 0.0], atol=1.0e-12)

    with pytest.raises(ValueError):
        compute_1v3_regret_ledger(u_1v3, np.array([-0.1, 0.1, 0.1, 0.1, 0.1]))
    with pytest.raises(ValueError):
        compute_1v3_regret_ledger(u_1v3, se_1v3, lcb_z=-0.5)

    # End-to-end PR-MRE -> Hamilton correlated 1v3 chunk planner.
    prmre = solve_prmre_waterfill(ledger.regrets, shift_budget_tv=0.35, min_floor=0.05)
    sched = plan_correlated_1v3_schedule(
        prmre.mu, sp_frac=0.50, corr_1v3_frac=0.35, mixed_frac=0.15, num_chunks=16
    )
    assert (sched.n_sp_chunks, sched.n_corr_1v3_chunks, sched.n_mixed_chunks) == (8, 6, 2)
    assert len(sched.chunk_modes) == 16
    assert int(np.sum(sched.corr_archetype_counts)) == sched.n_corr_1v3_chunks
    for mode, arch in zip(sched.chunk_modes, sched.chunk_archetypes, strict=True):
        if mode == "corr_1v3":
            assert 0 <= int(arch) < prmre.mu.size
        else:
            assert int(arch) == -1
    assert sched.max_abs_err <= (1.0 / float(sched.n_corr_1v3_chunks)) + 1.0e-12

    # Determinism + multi-chunk Hamilton accuracy sweep.
    sched_dup = plan_correlated_1v3_schedule(prmre.mu, num_chunks=16)
    assert sched.chunk_modes == sched_dup.chunk_modes
    assert np.array_equal(sched.chunk_archetypes, sched_dup.chunk_archetypes)

    for n_chunks in (4, 8, 16, 32, 64):
        s = plan_correlated_1v3_schedule(prmre.mu, num_chunks=n_chunks)
        assert s.n_sp_chunks + s.n_corr_1v3_chunks + s.n_mixed_chunks == n_chunks
        assert int(np.sum(s.corr_archetype_counts)) == s.n_corr_1v3_chunks
        if s.n_corr_1v3_chunks > 0:
            assert s.max_abs_err <= (1.0 / float(s.n_corr_1v3_chunks)) + 1.0e-12
            assert abs(float(np.sum(s.empirical_mu)) - 1.0) <= 1.0e-12

    # Edge case: 0% correlated 1v3 chunks (pure self-play + mixed).
    s_zero = plan_correlated_1v3_schedule(
        prmre.mu, sp_frac=0.80, corr_1v3_frac=0.0, mixed_frac=0.20, num_chunks=10
    )
    assert s_zero.n_corr_1v3_chunks == 0 and bool(np.all(s_zero.chunk_archetypes == -1))

    # Fail-closed validation on mode fractions and num_chunks.
    with pytest.raises(ValueError):
        plan_correlated_1v3_schedule(prmre.mu, sp_frac=0.50, corr_1v3_frac=0.40, mixed_frac=0.20)
    with pytest.raises(ValueError):
        plan_correlated_1v3_schedule(prmre.mu, sp_frac=-0.10, corr_1v3_frac=0.60, mixed_frac=0.50)
    with pytest.raises(ValueError):
        plan_correlated_1v3_schedule(prmre.mu, num_chunks=0)
    with pytest.raises(ValueError):
        plan_correlated_1v3_schedule(prmre.mu, num_chunks=True)


def _assert_smooth_kkt_stationarity(
    mu: np.ndarray,
    prior: np.ndarray,
    r: np.ndarray,
    rmask: np.ndarray,
    floor: float,
    temp: float,
    dual_tv: float,
    dual_rare: float,
    tol: float = 1.0e-10,
) -> None:
    """Independent primal-dual KKT stationarity check: exists nu in [max_i L_i, min_i U_i]."""
    pos = mu > 0.0
    m, p = mu[pos], prior[pos]
    s = (r[pos] - float(np.max(r))) - np.where(rmask[pos], dual_rare, 0.0) - temp * np.log(m)
    hl = 0.5 * dual_tv
    at_f = m <= floor + 1.0e-12
    mc = np.where(at_f, floor, m)
    low = np.where(mc < p - 1.0e-12, s + hl, s - hl)
    high = np.where(at_f, np.inf, np.where(mc > p + 1.0e-12, s - hl, s + hl))
    scale = max(1.0, dual_tv, dual_rare, float(np.max(r) - np.min(r)), temp)
    assert max(0.0, float(np.max(low)) - float(np.min(high))) / scale <= tol


def test_prmre_audit_regressions_kkt_stiff_affine_bool_and_types() -> None:
    """Regression suite for all Wave-119G P0/P1/P2 audit fixes."""
    # P0-1: stiff r_span / temp (temp=1e-12, r~1e12, floor>0) and high temp=1e6.
    r_big = np.array([1.0, 2.0, 5.0, 0.5, 9.0], dtype=np.float64) * 1.0e12
    prior5 = np.array([0.22, 0.23, 0.25, 0.20, 0.10], dtype=np.float64)
    rmask5 = np.array([False, False, False, False, True], dtype=np.bool_)
    lp_big = solve_prmre_waterfill(
        r_big, prior5, shift_budget_tv=0.30, rare_cap_delta=0.15, rare_mask=rmask5, min_floor=0.04
    )
    stiff = solve_prmre_waterfill(
        r_big,
        prior5,
        shift_budget_tv=0.30,
        rare_cap_delta=0.15,
        rare_mask=rmask5,
        min_floor=0.04,
        temperature=1.0e-12,
    )
    assert np.allclose(stiff.mu, lp_big.mu, atol=1.0e-14)
    assert stiff.min_weight >= 0.04 - 1.0e-12 and stiff.kkt_residual <= 1.0e-12

    r_base = np.array([1.8, 1.1, 2.6, 0.4, 10.0], dtype=np.float64)
    hi_t = solve_prmre_waterfill(
        r_base,
        prior5,
        shift_budget_tv=0.25,
        rare_cap_delta=0.15,
        rare_mask=rmask5,
        min_floor=0.03,
        temperature=1.0e6,
    )
    assert hi_t.sum_err <= 1.0e-12 and hi_t.kkt_residual <= 1.0e-11
    _assert_smooth_kkt_stationarity(
        hi_t.mu, prior5, r_base, rmask5, 0.03, 1.0e6, hi_t.dual_tv, hi_t.dual_rare
    )

    # P0-2: exact dual_rare & KKT stationarity on flat plateaus and floor-clamped rare caps.
    # (a) Floor-clamped rare cap: delta == n_rare * floor (rare mass pinned at floor=0.05).
    r_fc = np.array([1.0, 2.5, 0.2, 8.0, 9.5], dtype=np.float64)
    p_fc = np.array([0.25, 0.25, 0.20, 0.15, 0.15], dtype=np.float64)
    rm_fc = np.array([False, False, False, True, True], dtype=np.bool_)
    res_fc = solve_prmre_waterfill(
        r_fc,
        p_fc,
        shift_budget_tv=0.35,
        rare_cap_delta=0.10,
        rare_mask=rm_fc,
        min_floor=0.05,
        temperature=0.3,
    )
    assert np.allclose(res_fc.mu[rm_fc], [0.05, 0.05], atol=1.0e-12)
    assert res_fc.dual_rare > 0.0 and res_fc.kkt_residual <= 1.0e-11
    _assert_smooth_kkt_stationarity(
        res_fc.mu, p_fc, r_fc, rm_fc, 0.05, 0.3, res_fc.dual_tv, res_fc.dual_rare
    )

    # (b) Flat plateau on rare subset: delta == sum(prior[rm_plat]) with active TV dual.
    p_pl = np.array([0.30, 0.25, 0.25, 0.10, 0.10], dtype=np.float64)
    res_pl = solve_prmre_waterfill(
        r_fc,
        p_pl,
        shift_budget_tv=0.10,
        rare_cap_delta=0.20,
        rare_mask=rm_fc,
        min_floor=0.02,
        temperature=0.2,
    )
    assert res_pl.rare_mass <= 0.20 + 1.0e-12 and res_pl.kkt_residual <= 1.0e-11
    _assert_smooth_kkt_stationarity(
        res_pl.mu, p_pl, r_fc, rm_fc, 0.02, 0.2, res_pl.dual_tv, res_pl.dual_rare
    )

    # P1-3: exact LP affine scale & offset invariance across 1e-15, 1e12, and 1e12 + 0.005.
    r_int = np.array([1.0, 2.0, 5.0, 0.0, 9.0], dtype=np.float64)
    lp_ref = solve_prmre_waterfill(
        r_int, prior5, shift_budget_tv=0.30, rare_cap_delta=0.15, rare_mask=rmask5, min_floor=0.02
    )
    for scale, offset in ((1.0e-15, 0.0), (1.0e12, 0.0), (0.005, 1.0e12)):
        r_aff = offset + scale * r_int
        lp_aff = solve_prmre_waterfill(
            r_aff,
            prior5,
            shift_budget_tv=0.30,
            rare_cap_delta=0.15,
            rare_mask=rmask5,
            min_floor=0.02,
        )
        assert np.allclose(lp_aff.mu, lp_ref.mu, atol=1.0e-12)
        assert lp_aff.expected_regret == pytest.approx(float(np.dot(lp_aff.mu, r_aff)), rel=1.0e-12)
        assert lp_aff.dro_maxmin_regret == pytest.approx(float(np.max(r_aff)), rel=1.0e-12)
    # Smooth mode on large offset 1e12 + 0.005*r stays KKT-exact.
    sm_off = solve_prmre_waterfill(
        1.0e12 + 0.005 * r_int,
        prior5,
        shift_budget_tv=0.30,
        rare_cap_delta=0.15,
        rare_mask=rmask5,
        min_floor=0.02,
        temperature=0.01,
    )
    assert sm_off.kkt_residual <= 1.0e-11

    # P1-4: tv_b == tv_min avoids 1-ULP dual_tv saturation & preserves KKT stationarity.
    p_tmin = np.array([0.55, 0.02, 0.15, 0.27, 0.01], dtype=np.float64)
    fl_tmin = 0.06
    tv_min = float(np.sum(np.maximum(fl_tmin - p_tmin, 0.0)))
    r_tmin = np.array([1.0, 0.0, 0.0, 3.0, -2.0], dtype=np.float64)
    res_tmin = solve_prmre_waterfill(
        r_tmin, p_tmin, shift_budget_tv=tv_min, min_floor=fl_tmin, temperature=1.0e-6
    )
    assert res_tmin.kkt_residual <= 1.0e-10
    assert res_tmin.dual_tv < 5.0 * float(np.max(r_tmin) - np.min(r_tmin))
    _assert_smooth_kkt_stationarity(
        res_tmin.mu,
        p_tmin,
        r_tmin,
        np.zeros(5, dtype=np.bool_),
        fl_tmin,
        1.0e-6,
        res_tmin.dual_tv,
        res_tmin.dual_rare,
    )
    # Exact tv_b == 0.0 convention reports dual_tv == 0.0, dual_rare == 0.0.
    res_tv0 = solve_prmre_waterfill(r_int, prior5, shift_budget_tv=0.0, temperature=0.2)
    assert res_tv0.dual_tv == 0.0 and res_tv0.dual_rare == 0.0

    # P1-5: reject bool / np.bool_ in _scalar and _finite_1d across all public entrypoints.
    bad_bool_arr: Any = np.array([True, False, True], dtype=np.bool_)
    bad_mixed_list: Any = [1.0, True, 0.5]
    bad_true: Any = True
    bad_np_bool: Any = np.bool_(True)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(bad_bool_arr)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(bad_mixed_list)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(r_int, shift_budget_tv=bad_true)
    with pytest.raises(ValueError):
        solve_prmre_waterfill(r_int, temperature=bad_np_bool)
    with pytest.raises(ValueError):
        compute_1v3_regret_ledger(bad_bool_arr, np.ones(3))
    with pytest.raises(ValueError):
        compute_1v3_regret_ledger(np.zeros(3), np.ones(3), lcb_z=bad_true)
    with pytest.raises(ValueError):
        compute_1v3_regret_ledger(np.zeros(3), np.ones(3), v_ref=bad_true)
    with pytest.raises(ValueError):
        compute_1v3_regret_ledger(np.zeros(3), np.ones(3), v_ref=np.array(False))
    with pytest.raises(ValueError):
        compute_1v3_regret_ledger(np.zeros(3), np.ones(3), v_ref=bad_mixed_list)
    with pytest.raises(ValueError):
        plan_correlated_1v3_schedule(bad_bool_arr)
    with pytest.raises(ValueError):
        plan_correlated_1v3_schedule(prior5, num_chunks=bad_np_bool)

    # P2-6 & P2-7: np.int64 num_chunks, mode_p renorm near 1.0+eps, and list/0D v_ref.
    s_np_int = plan_correlated_1v3_schedule(
        prior5,
        sp_frac=0.50 + 2.0e-10,
        corr_1v3_frac=0.35 + 2.0e-10,
        mixed_frac=0.15 + 2.0e-10,
        num_chunks=np.int64(16),
    )
    assert isinstance(s_np_int.num_chunks, int) and s_np_int.num_chunks == 16
    assert s_np_int.n_sp_chunks + s_np_int.n_corr_1v3_chunks + s_np_int.n_mixed_chunks == 16

    u1 = np.array([-0.5, -1.5, 0.2], dtype=np.float64)
    se1 = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    led_list = compute_1v3_regret_ledger(u1, se1, v_ref=[0.0, 0.5, 1.0], lcb_z=0.5)
    assert np.allclose(led_list.regrets, [0.4, 1.9, 0.7], atol=1.0e-12)
    led_0d = compute_1v3_regret_ledger(u1, se1, v_ref=np.array(0.5), lcb_z=0.5)
    assert np.allclose(led_0d.regrets, [0.9, 1.9, 0.2], atol=1.0e-12)
