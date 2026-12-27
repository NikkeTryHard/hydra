"""CPU verification suite for Report #8 §§3.2-3.5 single-switch search & option-value bracket."""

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

from hydra3_v8.report8_primitives import single_switch_estimate_np  # noqa: E402
from hydra3_v8.single_switch_search import (  # noqa: E402
    compute_info_level_bracket_np,
    fit_and_crossfit_legal_switch_rule_np,
    predict_legal_switch_actions_np,
    run_sparse_single_switch_root_np,
)


def test_info_level_bracket_sandwich_and_report8_counterexample() -> None:
    """Reproduce Report #8 §3.2 2-game counterexample and fuzz stratum-consistent legal masks."""
    g = 1.75
    y_pair = np.array([[0.0, 2.0 * g], [0.0, -2.0 * g]], dtype=np.float64)
    all_legal = np.ones((2, 2), dtype=bool)
    w_eq = np.array([0.5, 0.5], dtype=np.float64)

    imm = compute_info_level_bracket_np(
        y_pair, np.array([0, 0]), all_legal, world_weights=w_eq, num_strata=1
    )
    assert math.isclose(imm.v_coarse, 0.0, abs_tol=1.0e-14)
    assert math.isclose(imm.v_legal, 0.0, abs_tol=1.0e-14)
    assert math.isclose(imm.v_hidden, g, abs_tol=1.0e-14)
    assert math.isclose(imm.delta_legal, 0.0, abs_tol=1.0e-14)
    assert math.isclose(imm.delta_private, g, abs_tol=1.0e-14)
    assert math.isclose(imm.recoverable_share, 0.0, abs_tol=1.0e-14) and imm.has_global_legal_action

    def_obs = compute_info_level_bracket_np(
        y_pair, np.array([0, 1]), all_legal, world_weights=w_eq, num_strata=2
    )
    assert math.isclose(def_obs.v_coarse, 0.0, abs_tol=1.0e-14)
    assert math.isclose(def_obs.v_legal, g, abs_tol=1.0e-14)
    assert math.isclose(def_obs.v_hidden, g, abs_tol=1.0e-14)
    assert math.isclose(def_obs.delta_legal, g, abs_tol=1.0e-14)
    assert math.isclose(def_obs.delta_private, 0.0, abs_tol=1.0e-14)
    assert math.isclose(def_obs.recoverable_share, 1.0, abs_tol=1.0e-14)
    assert math.isclose(imm.total_gap, def_obs.total_gap, abs_tol=1.0e-14)

    # Disjoint observation-dependent legality: no single action is legal everywhere.
    y_disj = np.array(
        [
            [1.0, 2.0, -np.inf, np.nan],
            [3.0, 0.5, -np.inf, np.nan],
            [np.nan, -np.inf, 4.0, 1.0],
            [np.nan, -np.inf, 2.0, 5.0],
        ],
        dtype=np.float64,
    )
    m_disj = np.array(
        [
            [True, True, False, False],
            [True, True, False, False],
            [False, False, True, True],
            [False, False, True, True],
        ],
        dtype=bool,
    )
    br_disj = compute_info_level_bracket_np(y_disj, np.array([0, 0, 1, 1]), m_disj)
    assert not br_disj.has_global_legal_action and br_disj.coarse_action == 0
    assert br_disj.v_coarse <= br_disj.v_legal <= br_disj.v_hidden
    assert br_disj.stratum_best_actions[0] in (0, 1) and br_disj.stratum_best_actions[1] in (2, 3)

    # Fuzz 60 random stratum-consistent legal masks (covering disjoint & overlapping strata).
    rng = np.random.default_rng(3208)
    for trial in range(60):
        n_w, n_a, n_s = int(rng.integers(8, 48)), int(rng.integers(2, 9)), int(rng.integers(2, 7))
        y_rand, s_ids = rng.normal(0.0, 2.0, size=(n_w, n_a)), rng.integers(0, n_s, size=n_w)
        p_leg = 0.45 if trial % 2 == 0 else 0.25
        s_masks = rng.random((n_s, n_a)) < p_leg
        for s in range(n_s):
            if not bool(np.any(s_masks[s])):
                s_masks[s, int(rng.integers(0, n_a))] = True
        l_mask = s_masks[s_ids]
        if trial % 3 == 0:
            y_rand = np.where(l_mask, y_rand, -np.inf)
        weights = rng.exponential(scale=1.0, size=n_w)
        if trial % 5 == 0:
            weights[0] = 0.0
        br = compute_info_level_bracket_np(
            y_rand, s_ids, l_mask, world_weights=weights, num_strata=n_s + 1
        )
        assert br.v_coarse <= br.v_legal + 1.0e-12 and br.v_legal <= br.v_hidden + 1.0e-12
        assert br.delta_legal >= 0.0 and br.delta_private >= 0.0
        if br.total_gap > 0.0:
            assert 0.0 <= br.recoverable_share <= 1.0
        assert br.stratum_best_actions[n_s] == -1 and br.stratum_weights[n_s] == 0.0


def test_crossfit_legal_switch_rule_kills_winners_curse_and_finds_real_signal() -> None:
    """Verify cross-fitting eliminates Gaussian winner's curse and recovers sparse threat signal."""
    rng = np.random.default_rng(3435)
    n_clusters, per_cluster, f_dim, n_act = 200, 4, 36, 6
    n_rows = n_clusters * per_cluster
    cluster_ids = np.repeat(np.arange(n_clusters, dtype=np.int64), per_cluster)
    obs_noise = rng.normal(0.0, 1.0, size=(n_rows, f_dim))
    legal_noise = np.ones((n_rows, n_act), dtype=bool)
    actor_noise = np.zeros(n_rows, dtype=np.int64)
    cl_shock = rng.normal(0.0, 0.5, size=(n_clusters, n_act))[cluster_ids]
    dy_noise = cl_shock + rng.normal(0.0, 1.0, size=(n_rows, n_act))
    dy_noise[:, 0] = 0.0

    null_res = fit_and_crossfit_legal_switch_rule_np(
        obs_noise, legal_noise, actor_noise, dy_noise, cluster_ids, n_folds=5, l2_reg=1.0
    )
    assert null_res.naive_insample_gain > 0.20 and null_res.naive_insample_gain > 4.0 * null_res.se
    assert null_res.optimism_gap > 0.20 and abs(null_res.mean_gain) < 3.0 * null_res.se
    assert null_res.n_clusters == n_clusters and null_res.n_folds == 5
    for k in range(null_res.n_folds):
        val_cl = set(cluster_ids[null_res.fold_ids == k].tolist())
        trn_cl = set(cluster_ids[null_res.fold_ids != k].tolist())
        assert val_cl and trn_cl and val_cl.isdisjoint(trn_cl)

    n_cl_s, per_cl_s, n_act_s = 180, 5, 4
    n_s = n_cl_s * per_cl_s
    cl_s = np.repeat(np.arange(n_cl_s, dtype=np.int64), per_cl_s)
    is_threat = (rng.random(n_s) < 0.20).astype(np.float64)
    tile_danger = is_threat * rng.uniform(0.6, 1.4, size=n_s)
    obs_sig = np.column_stack(
        [np.ones(n_s), is_threat, tile_danger, rng.normal(0.0, 1.0, (n_s, 4))]
    )
    legal_sig = np.ones((n_s, n_act_s), dtype=bool)
    legal_sig[rng.random(n_s) < 0.25, 3] = False
    actor_sig = np.zeros(n_s, dtype=np.int64)
    dy_sig = np.zeros((n_s, n_act_s), dtype=np.float64)
    dy_sig[:, 1] = -0.35 + 1.45 * is_threat + 0.65 * tile_danger + rng.normal(0.0, 0.55, size=n_s)
    dy_sig[:, 2] = -0.45 + 0.10 * is_threat + rng.normal(0.0, 0.55, size=n_s)
    dy_sig[:, 3] = np.where(
        legal_sig[:, 3], -0.40 + 0.20 * is_threat + rng.normal(0.0, 0.55, size=n_s), np.nan
    )
    sig_res = fit_and_crossfit_legal_switch_rule_np(
        obs_sig, legal_sig, actor_sig, dy_sig, cl_s, n_folds=5, l2_reg=5.0, min_margin=0.05
    )
    assert sig_res.z_score > 4.0 and sig_res.mean_gain > 0.20
    assert 0.05 < sig_res.disagreement_rate < 0.35
    assert bool(np.all(legal_sig[np.arange(n_s), sig_res.oof_actions]))
    assert bool(np.all(legal_sig[np.arange(n_s), sig_res.insample_actions]))
    for k in range(sig_res.n_folds):
        assert set(cl_s[sig_res.fold_ids == k].tolist()).isdisjoint(
            set(cl_s[sig_res.fold_ids != k].tolist())
        )
    dup_act = predict_legal_switch_actions_np(
        np.vstack([obs_sig[:10], obs_sig[:10]]),
        np.vstack([legal_sig[:10], legal_sig[:10]]),
        np.concatenate([actor_sig[:10], actor_sig[:10]]),
        sig_res.w_full,
        min_margin=0.05,
    )
    assert np.array_equal(dup_act[:10], dup_act[10:])


def test_sparse_single_switch_root_unbiased_and_beats_uniform_forking() -> None:
    """Verify MC unbiasedness, >=85% fork savings, NaN zero-leakage, and MSE win over uniform."""
    rng = np.random.default_rng(3300)
    k_worlds, n_trials = 64, 3000
    disagree_mask = np.zeros(k_worlds, dtype=bool)
    dis_idx = np.array([2, 7, 13, 19, 25, 31, 38, 44, 52, 60], dtype=np.int64)
    disagree_mask[dis_idx] = True

    y0 = rng.normal(0.0, 1.0, size=k_worlds)
    true_sigma = np.zeros(k_worlds, dtype=np.float64)
    true_sigma[dis_idx] = np.array([0.05, 0.08, 0.12, 0.20, 0.35, 0.60, 1.10, 1.80, 2.80, 4.20])
    pred_s2 = true_sigma * true_sigma
    fork_cost = np.ones(k_worlds, dtype=np.float64)
    raw_w = rng.lognormal(mean=0.0, sigma=0.35, size=k_worlds)
    w = raw_w / float(np.sum(raw_w))

    signs = np.array([-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0])
    delta_true = np.zeros(k_worlds, dtype=np.float64)
    delta_true[dis_idx] = signs * true_sigma[dis_idx]
    y1_true = y0 + delta_true
    q1_true = float(np.dot(w, y1_true))

    full_dis = run_sparse_single_switch_root_np(
        y0, y1_true, disagree_mask, pred_s2, fork_cost, budget_frac=0.20, world_weights=w
    )
    assert full_dis.n_forks == 10 and math.isclose(full_dis.q1_hat, q1_true, abs_tol=1.0e-13)
    assert full_dis.var_reduction_vs_uniform_all == 1.0 and full_dis.var_hat_ht == 0.0

    budget_frac = 0.075
    probe = run_sparse_single_switch_root_np(
        y0, y1_true, disagree_mask, pred_s2, fork_cost, budget_frac=budget_frac, world_weights=w
    )
    assert bool(np.all(probe.rho_opt[~disagree_mask] == 0.0))
    assert probe.expected_fork_cost_frac <= budget_frac + 1.0e-12
    assert bool(np.all(np.isnan(probe.y1_forked_masked[~probe.fork_mask])))
    assert probe.var_reduction_vs_uniform_disagree > 0.30
    assert probe.var_reduction_vs_uniform_all > probe.var_reduction_vs_uniform_disagree

    probe_nan = run_sparse_single_switch_root_np(
        y0,
        np.where(probe.fork_mask, y1_true, np.nan),
        disagree_mask,
        pred_s2,
        fork_cost,
        budget_frac=budget_frac,
        world_weights=w,
    )
    assert probe_nan.q1_hat == probe.q1_hat and np.array_equal(probe_nan.y_hat, probe.y_hat)
    called_idx: list[np.ndarray] = []

    def _lazy(idx: np.ndarray) -> np.ndarray:
        called_idx.append(idx.copy())
        return y1_true[idx]

    probe_lazy = run_sparse_single_switch_root_np(
        y0, _lazy, disagree_mask, pred_s2, fork_cost, budget_frac=budget_frac, world_weights=w
    )
    assert probe_lazy.q1_hat == probe.q1_hat
    if probe.n_forks > 0:
        assert len(called_idx) == 1 and np.array_equal(
            called_idx[0], np.flatnonzero(probe.fork_mask)
        )

    q1_opt, q1_udis, q1_uall = np.empty(n_trials), np.empty(n_trials), np.empty(n_trials)
    forks_opt, var_ht_samples = np.empty(n_trials, dtype=np.int64), np.empty(n_trials)
    rho_udis, rho_uall = probe.rho_uniform_disagree, probe.rho_uniform_all
    mc_rng = np.random.default_rng(7700)
    for t in range(n_trials):
        res_t = run_sparse_single_switch_root_np(
            y0,
            y1_true,
            disagree_mask,
            pred_s2,
            fork_cost,
            budget_frac=budget_frac,
            world_weights=w,
            seed=t,
        )
        q1_opt[t], forks_opt[t], var_ht_samples[t] = res_t.q1_hat, res_t.n_forks, res_t.var_hat_ht
        m_udis = (rho_udis > 0.0) & (mc_rng.random(k_worlds) < rho_udis)
        ht_d = single_switch_estimate_np(y0, np.where(m_udis, y1_true, np.nan), m_udis, rho_udis)
        q1_udis[t] = float(np.dot(w, ht_d.y_hat))
        m_uall = (rho_uall > 0.0) & (mc_rng.random(k_worlds) < rho_uall)
        ht_a = single_switch_estimate_np(y0, np.where(m_uall, y1_true, np.nan), m_uall, rho_uall)
        q1_uall[t] = float(np.dot(w, ht_a.y_hat))

    se_opt = float(np.std(q1_opt, ddof=1) / math.sqrt(n_trials))
    assert abs(float(np.mean(q1_opt)) - q1_true) < 3.0 * se_opt
    assert 1.0 - float(np.mean(forks_opt)) / float(k_worlds) > 0.90
    mse_opt = float(np.mean((q1_opt - q1_true) ** 2))
    mse_udis = float(np.mean((q1_udis - q1_true) ** 2))
    mse_uall = float(np.mean((q1_uall - q1_true) ** 2))
    assert mse_opt < 0.65 * mse_udis and mse_opt < 0.20 * mse_uall
    se_vhat = float(np.std(var_ht_samples, ddof=1) / math.sqrt(n_trials))
    assert abs(float(np.mean(var_ht_samples)) - probe.pred_var_opt) < 3.5 * se_vhat


def test_fail_closed_validation() -> None:
    """Reject invalid n_folds, budget_frac, NaN/Inf, non-bool masks, bools, and uint64 overflow."""
    mod_path = _REPO_ROOT / "hydra3_v8" / "single_switch_search.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith(("jax", "torch")) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(("jax", "torch"))

    y2, s2, m2 = np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([0, 1]), np.ones((2, 2), dtype=bool)
    for bad in (np.array([[np.nan, 1.0], [0.0, 1.0]]), np.array([[np.inf, 1.0], [0.0, 1.0]])):
        with pytest.raises(ValueError):
            compute_info_level_bracket_np(bad, s2, m2)
    with pytest.raises(TypeError):
        compute_info_level_bracket_np(y2, s2, np.ones((2, 2), dtype=np.int64))
    with pytest.raises(TypeError):
        compute_info_level_bracket_np(np.ones((2, 2), dtype=bool), s2, m2)
    with pytest.raises(TypeError):
        compute_info_level_bracket_np(y2, np.array([False, True], dtype=bool), m2)
    with pytest.raises(TypeError):
        compute_info_level_bracket_np(y2, s2, m2, world_weights=np.array([True, True], dtype=bool))
    with pytest.raises(TypeError):
        compute_info_level_bracket_np(y2, s2, m2, num_strata=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_info_level_bracket_np(y2, s2, np.array([[False, False], [True, True]]))
    # P1-7: reject uint64 overflow (> int64 max) in integer arrays.
    u64_ov = np.array([0, (1 << 63) + 5], dtype=np.uint64)
    with pytest.raises(ValueError):
        compute_info_level_bracket_np(y2, u64_ov, m2)

    x = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.5]])
    leg, a0 = np.ones((4, 2), dtype=bool), np.zeros(4, dtype=np.int64)
    dy = np.array([[0.0, 0.5], [0.0, -0.5], [0.0, 0.2], [0.0, -0.1]])
    cl = np.array([0, 1, 2, 3], dtype=np.int64)
    with pytest.raises(ValueError):
        fit_and_crossfit_legal_switch_rule_np(x, leg, a0, dy, cl, n_folds=1)
    with pytest.raises(TypeError):
        fit_and_crossfit_legal_switch_rule_np(x, leg, a0, dy, cl, n_folds=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        fit_and_crossfit_legal_switch_rule_np(x, leg, a0, dy, cl, l2_reg=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        fit_and_crossfit_legal_switch_rule_np(x, leg, a0, dy, cl, n_folds=2, l2_reg=0.0)
    with pytest.raises(ValueError):
        fit_and_crossfit_legal_switch_rule_np(x, leg, a0, dy, cl, n_folds=2, min_margin=-0.1)
    with pytest.raises(ValueError):
        fit_and_crossfit_legal_switch_rule_np(
            np.array([[np.nan, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.5]]),
            leg,
            a0,
            dy,
            cl,
            n_folds=2,
        )
    with pytest.raises(ValueError):
        fit_and_crossfit_legal_switch_rule_np(
            x, leg, a0, np.array([[0.1, 0.5], [0.0, -0.5], [0.0, 0.2], [0.0, -0.1]]), cl, n_folds=2
        )
    with pytest.raises(TypeError):
        fit_and_crossfit_legal_switch_rule_np(
            np.ones((4, 2), dtype=bool), leg, a0, dy, cl, n_folds=2
        )
    with pytest.raises(TypeError):
        fit_and_crossfit_legal_switch_rule_np(x, leg.astype(np.int64), a0, dy, cl, n_folds=2)
    with pytest.raises(ValueError):
        fit_and_crossfit_legal_switch_rule_np(
            x, leg, a0, dy, np.array([0, 1, 2, 1 << 63], dtype=np.uint64), n_folds=2
        )
    # P2-2: reject F == 0 in predict_legal_switch_actions_np.
    with pytest.raises(ValueError):
        predict_legal_switch_actions_np(np.empty((4, 0)), leg, a0, np.empty((0, 2)))

    y0_v, y1_v = np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.5, 1.5, 2.5, 3.5])
    dm = np.array([True, False, True, False], dtype=bool)
    ps2, fc = np.array([1.0, 0.0, 4.0, 0.0]), np.ones(4)
    for bf in (-0.05, 1.05):
        with pytest.raises(ValueError):
            run_sparse_single_switch_root_np(y0_v, y1_v, dm, ps2, fc, budget_frac=bf)
    for bad_dm in (dm.astype(np.int64), dm.astype(np.float64)):
        with pytest.raises(TypeError):
            run_sparse_single_switch_root_np(y0_v, y1_v, bad_dm, ps2, fc)
    with pytest.raises(TypeError):
        run_sparse_single_switch_root_np(np.ones(4, dtype=bool), y1_v, dm, ps2, fc)
    with pytest.raises(TypeError):
        run_sparse_single_switch_root_np(y0_v, np.ones(4, dtype=bool), dm, ps2, fc)
    with pytest.raises(TypeError):
        run_sparse_single_switch_root_np(y0_v, y1_v, dm, ps2, fc, budget_frac=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        run_sparse_single_switch_root_np(y0_v, y1_v, dm, ps2, fc, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_sparse_single_switch_root_np(np.array([np.nan, 1.0, 2.0, 3.0]), y1_v, dm, ps2, fc)
    with pytest.raises(ValueError):
        run_sparse_single_switch_root_np(y0_v, y1_v, dm, np.array([np.inf, 0.0, 1.0, 0.0]), fc)
    with pytest.raises(ValueError):
        run_sparse_single_switch_root_np(
            y0_v, np.array([np.nan, 1.5, np.nan, 3.5]), dm, ps2, fc, budget_frac=1.0
        )


def test_wave124e_hostile_audit_regressions() -> None:
    """Regression suite covering all Wave-124E P0/P1/P2 math, measurability, and FP64 boundaries."""
    # P0-1: zero budget or zero pred_s2 on active disagreeing worlds fails closed; w=1e-165 keeps rho>0.
    y0, y1 = np.array([0.0, 0.0]), np.array([1.0, 1.0])
    dm2, fc2 = np.array([True, True]), np.array([1.0, 1.0])
    with pytest.raises(ValueError):
        run_sparse_single_switch_root_np(y0, y1, dm2, np.array([1.0, 1.0]), fc2, budget_frac=0.0)
    with pytest.raises(ValueError):
        run_sparse_single_switch_root_np(y0, y1, dm2, np.array([1.0, 0.0]), fc2, budget_frac=0.5)
    # budget_frac=0.0 remains valid when zero active disagreeing worlds exist.
    no_dis = run_sparse_single_switch_root_np(
        y0, y1, np.array([False, False]), np.array([0.0, 0.0]), fc2, budget_frac=0.0
    )
    assert no_dis.n_forks == 0 and no_dis.q1_hat == 0.0
    tiny_w = run_sparse_single_switch_root_np(
        y0,
        y1,
        dm2,
        np.array([1.0, 1.0]),
        fc2,
        budget_frac=0.5,
        world_weights=np.array([1.0, 1e-165]),
    )
    assert bool(np.all(tiny_w.rho_opt > 0.0)) and bool(np.all(tiny_w.rho_uniform_disagree > 0.0))

    # P0-2: non-constant legal_mask inside an active stratum must fail closed.
    with pytest.raises(ValueError):
        compute_info_level_bracket_np(
            np.array([[10.0, 0.0], [0.0, 10.0]]),
            np.array([0, 0]),
            np.array([[True, False], [False, True]]),
        )

    # P1-1 & P1-2: catastrophic cancellation & DBL_MAX overflow in recoverable_share (exact 2/3).
    y_canc = np.array([[1.0e12, 1.0e12 + 1.0], [-1.0e12, -1.0e12 + 1.0]])
    br_c = compute_info_level_bracket_np(y_canc, np.array([0, 0]), np.ones((2, 2), dtype=bool))
    assert math.isclose(br_c.delta_legal, 0.0, abs_tol=1.0e-12)
    y_ov = np.full((4, 4), -1.6e308, dtype=np.float64)
    np.fill_diagonal(y_ov, 1.6e308)
    br_ov = compute_info_level_bracket_np(y_ov, np.array([0, 0, 1, 2]), np.ones((4, 4), dtype=bool))
    assert math.isinf(br_ov.total_gap)
    assert math.isclose(br_ov.recoverable_share, 2.0 / 3.0, abs_tol=1.0e-12)

    # P1-3: overflow-proof world_weights=[1e308, 1e308] and fork_cost=[1e308, 1e308].
    br_w = compute_info_level_bracket_np(
        np.array([[0.0, 2.0], [0.0, -2.0]]),
        np.array([0, 1]),
        np.ones((2, 2), dtype=bool),
        world_weights=np.array([1.0e308, 1.0e308]),
    )
    assert math.isclose(br_w.v_legal, 1.0, abs_tol=1.0e-12)
    r_bigc = run_sparse_single_switch_root_np(
        y0,
        y1,
        dm2,
        np.array([1.0, 4.0]),
        np.array([1.0e308, 1.0e308]),
        budget_frac=0.5,
        world_weights=np.array([1.0e308, 1.0e308]),
    )
    assert math.isclose(r_bigc.expected_fork_cost_frac, 0.5, abs_tol=1.0e-12)

    # P1-4: exact-zero clusters (z=0.0, never +11.18) and constant positive gain (z=+inf, never 1e16).
    n_c = 10
    x_z = np.ones((n_c * 3, 1))
    m_z = np.ones((n_c * 3, 2), dtype=bool)
    a0_z = np.zeros(n_c * 3, dtype=np.int64)
    cl_z = np.repeat(np.arange(n_c, dtype=np.int64), 3)
    dy_const = np.column_stack([np.zeros(n_c * 3), np.full(n_c * 3, 0.3)])
    r_const = fit_and_crossfit_legal_switch_rule_np(x_z, m_z, a0_z, dy_const, cl_z, n_folds=5)
    assert r_const.se == 0.0 and math.isinf(r_const.z_score) and r_const.z_score > 0.0
    dy_zero = np.column_stack([np.zeros(n_c * 3), np.tile([0.1, 0.2, -0.3], n_c)])
    r_zero = fit_and_crossfit_legal_switch_rule_np(x_z, m_z, a0_z, dy_zero, cl_z, n_folds=5)
    assert r_zero.se == 0.0 and r_zero.z_score == 0.0

    # P1-5: SVD ridge on 1e155/1e308 & ill-conditioned X, plus overflow-safe predict_legal_switch.
    x_ill = np.array([[1.0, 1.0 + 1e-10], [2.0, 2.0], [3.0, 3.0 - 1e-10], [4.0, 4.0 + 2e-10]])
    r_ill = fit_and_crossfit_legal_switch_rule_np(
        x_ill * 1.0e155,
        np.ones((4, 2), dtype=bool),
        np.zeros(4, dtype=np.int64),
        np.array([[0.0, 1.0e308], [0.0, 1.0e308], [0.0, 1.0e308], [0.0, 1.0e308]]),
        np.array([0, 1, 2, 3]),
        n_folds=2,
        l2_reg=1.0,
    )
    assert bool(np.all(np.isfinite(r_ill.w_full))) and math.isfinite(r_ill.mean_gain)
    pred_ov = predict_legal_switch_actions_np(
        np.full((2, 2), 1.0e200),
        np.ones((2, 2), dtype=bool),
        np.zeros(2, dtype=np.int64),
        np.array([[0.0, 1.0e200], [0.0, 1.0e200]]),
    )
    assert np.array_equal(pred_ov, np.array([1, 1]))

    # P1-6 & P2-2: var_hat_ht=0 at rho=1 and finite at rho<1 with |diff|=1e155; budget_frac=1e-320.
    r_155 = run_sparse_single_switch_root_np(
        np.array([0.0, 0.0]),
        np.array([1.0e155, -1.0e155]),
        dm2,
        np.array([1.0, 1.0]),
        fc2,
        budget_frac=1.0,
    )
    assert r_155.var_hat_ht == 0.0 and math.isfinite(r_155.q1_hat)
    r_155_lt1 = run_sparse_single_switch_root_np(
        np.array([0.0, 0.0]),
        np.array([1.0e155, 0.0]),
        dm2,
        np.array([1.0e8, 1.0]),
        fc2,
        budget_frac=0.75,
        world_weights=np.array([1.0e-4, 1.0 - 1.0e-4]),
        seed=0,
    )
    assert bool(r_155_lt1.fork_mask[0]) and r_155_lt1.rho_opt[0] < 1.0
    assert math.isfinite(r_155_lt1.var_hat_ht) and r_155_lt1.var_hat_ht > 0.0
    r_tinyb = run_sparse_single_switch_root_np(
        y0, y1, dm2, np.array([1.0, 4.0]), fc2, budget_frac=1.0e-320
    )
    assert math.isinf(r_tinyb.pred_var_opt) and r_tinyb.var_reduction_vs_uniform_disagree == 0.0

    # P1-A: large cluster count (4x5000) preserves genuine small cluster SE (not false +inf).
    per_c = 5000
    cl_a = np.repeat(np.arange(4, dtype=np.int64), per_c)
    mu_a = np.repeat(np.array([1.0e-12, 1.0e-12, 1.0e-12, 5.0e-12]), per_c)
    osc_a = np.tile(np.array([1.0, -1.0]), 2 * per_c)
    dy_a = np.column_stack([np.zeros(4 * per_c), osc_a + mu_a])
    r_a = fit_and_crossfit_legal_switch_rule_np(
        np.ones((4 * per_c, 1)),
        np.ones((4 * per_c, 2), dtype=bool),
        np.zeros(4 * per_c, dtype=np.int64),
        dy_a,
        cl_a,
        n_folds=2,
    )
    assert math.isfinite(r_a.z_score) and math.isclose(r_a.se, 1.0e-12, rel_tol=1.0e-2)
    assert math.isclose(r_a.z_score, 2.0, rel_tol=1.0e-2)

    # P1-B: inactive w=0 world at 1e308 alongside active 1e-20 world triggers zero overflow warning.
    br_inact = compute_info_level_bracket_np(
        np.array([[1.0e308, 1.0e308], [1.0e-20, 2.0e-20]]),
        np.array([0, 1]),
        np.ones((2, 2), dtype=bool),
        world_weights=np.array([0.0, 1.0]),
    )
    assert math.isclose(br_inact.v_legal, 2.0e-20, rel_tol=1.0e-12)

    # P1-C: collinear X at 1e158 (tiny reg_eff > 0) zeros roundoff singular value cleanly.
    x_col = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]]) * 1.0e158
    dy_col = np.array([[0.0, 1.0], [0.0, 2.0], [0.0, 3.0], [0.0, 4.0]])
    r_col = fit_and_crossfit_legal_switch_rule_np(
        x_col,
        np.ones((4, 2), dtype=bool),
        np.zeros(4, dtype=np.int64),
        dy_col,
        np.array([0, 1, 2, 3]),
        n_folds=2,
        l2_reg=1.0,
    )
    assert np.allclose(r_col.w_full[:, 1], np.array([0.5e-158, 0.5e-158]), rtol=1.0e-10, atol=0.0)
