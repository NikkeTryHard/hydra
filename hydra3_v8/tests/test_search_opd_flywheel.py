"""CPU-only verification suite for Report #8 §4 & Wave-118F search-to-0-ply OPD flywheel."""

from __future__ import annotations

import ast
import inspect
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.search_opd_flywheel import (  # noqa: E402
    audit_post_rl_action_retention_np,
    build_split_bank_teacher_targets_np,
    sample_sha_world_budgets_np,
)


def test_sha_world_budgets_bounds_alignment_and_mean() -> None:
    """Verify SHA bounds, step alignment, reproducibility, and mean preservation."""
    src_p = _REPO_ROOT / "hydra3_v8" / "search_opd_flywheel.py"
    tree = ast.parse(src_p.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("jax") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("jax")

    for step in (4, 8):
        b1 = sample_sha_world_budgets_np(
            8192, mean_k=64.0, std_k=16.0, k_min=32, k_max=96, step=step, seed=122
        )
        b2 = sample_sha_world_budgets_np(
            8192, mean_k=64.0, std_k=16.0, k_min=32, k_max=96, step=step, seed=122
        )
        b_other = sample_sha_world_budgets_np(
            8192, mean_k=64.0, std_k=16.0, k_min=32, k_max=96, step=step, seed=123
        )
        assert b1.dtype == np.int32
        assert b1.shape == (8192,)
        assert np.array_equal(b1, b2)
        assert not np.array_equal(b1, b_other)
        assert int(np.min(b1)) >= 32
        assert int(np.max(b1)) <= 96
        assert bool(np.all(b1 % step == 0))
        assert abs(float(np.mean(b1)) - 64.0) <= 1.0
        # Non-trivial stochastic jitter across the support.
        assert 10.0 < float(np.std(b1)) < 17.0

    # Asymmetric support [32, 128] still preserves mean_k = 64.0 at zero extra expected cost.
    b_asym = sample_sha_world_budgets_np(
        8192, mean_k=64.0, std_k=16.0, k_min=32, k_max=128, step=8, seed=7
    )
    assert int(np.min(b_asym)) >= 32
    assert int(np.max(b_asym)) <= 128
    assert bool(np.all(b_asym % 8 == 0))
    assert abs(float(np.mean(b_asym)) - 64.0) <= 1.0

    # Degenerate singleton grid returns exact constant budget.
    b_single = sample_sha_world_budgets_np(
        16, mean_k=64.0, std_k=8.0, k_min=64, k_max=64, step=4, seed=0
    )
    assert np.array_equal(b_single, np.full(16, 64, dtype=np.int32))


def test_split_bank_teacher_eliminates_winners_curse_and_preserves_tail() -> None:
    """Prove zero winner's-curse bias under pure noise and tail/entropy preservation on signal."""
    # Compliance contract: zero outcome/hidden-hand/var-keyword fields in public signature.
    sig = inspect.signature(build_split_bank_teacher_targets_np)
    forbidden_names = {"outcome", "reward", "hidden_hand", "real_hand", "oracle", "catastrophic"}
    for name, param in sig.parameters.items():
        assert param.kind not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
        assert not any(bad in name.lower() for bad in forbidden_names)

    rng = np.random.default_rng(1224)
    n_roots = 2000
    sigma = 0.25
    pi_2 = np.tile(np.array([[0.60, 0.40]], dtype=np.float64), (n_roots, 1))
    q_bank_a = rng.normal(0.0, sigma, size=(n_roots, 2))
    q_bank_b = rng.normal(0.0, sigma, size=(n_roots, 2))
    se_pair = np.full((n_roots, 2), math.sqrt(2.0) * sigma, dtype=np.float64)

    # Naive same-bank nomination has exact theoretical winner's-curse bias +sigma / sqrt(pi).
    a_nom_naive = np.argmax(q_bank_a, axis=1)
    naive_adv = q_bank_a[np.arange(n_roots), a_nom_naive] - q_bank_a[:, 0]
    expected_naive_bias = sigma / math.sqrt(math.pi)
    naive_se = float(np.std(naive_adv, ddof=1) / math.sqrt(n_roots))
    assert abs(float(np.mean(naive_adv)) - expected_naive_bias) < 3.0 * naive_se
    assert float(np.mean(naive_adv)) > 0.12

    # Split-bank confirmation eliminates maximization bias identically (|mean| < 3 * SE).
    res_noise = build_split_bank_teacher_targets_np(
        pi_2, q_bank_a, q_bank_b, se_pair, tau=0.05, ar_lambda=0.65, ar_clip=5.0, z_min=1.0
    )
    assert res_noise.compliance_verified is True
    assert abs(res_noise.mean_confirmed_adv_nom) < 3.0 * res_noise.se_confirmed_adv_nom
    assert 0.45 < res_noise.override_rate < 0.55
    assert res_noise.override_confirmation_rate < 0.25

    # True-signal roots with 6 actions (1 illegal, 3 unsearched legal tail actions).
    n_sig = 256
    legal_mask = np.tile(np.array([[True, True, True, True, True, False]]), (n_sig, 1))
    pi_sig = np.tile(np.array([[0.48, 0.22, 0.14, 0.10, 0.06, 0.0]], dtype=np.float64), (n_sig, 1))
    q_true = np.array([0.0, 0.22, -0.05, -0.08, -0.10, 9.99], dtype=np.float64)
    q_a_sig = q_true[None, :] + rng.normal(0.0, 0.02, size=(n_sig, 6))
    q_b_sig = q_true[None, :] + rng.normal(0.0, 0.02, size=(n_sig, 6))
    se_sig = np.full(n_sig, 0.02 * math.sqrt(2.0), dtype=np.float64)

    res_ar = build_split_bank_teacher_targets_np(
        pi_sig,
        q_a_sig,
        q_b_sig,
        se_sig,
        tau=0.05,
        ar_lambda=0.65,
        ar_clip=5.0,
        z_min=1.0,
        legal_mask=legal_mask,
    )
    res_full = build_split_bank_teacher_targets_np(
        pi_sig,
        q_a_sig,
        q_b_sig,
        se_sig,
        tau=0.05,
        ar_lambda=1.0,
        ar_clip=5.0,
        z_min=1.0,
        legal_mask=legal_mask,
    )

    # Illegal action (index 5) gets zero mass and is never nominated despite huge Q=9.99.
    assert np.all(res_ar.a_nominated == 1)
    assert np.all(res_ar.pi_target[:, 5] == 0.0)
    assert np.allclose(np.sum(res_ar.pi_target, axis=1), 1.0, atol=1.0e-14)
    assert res_ar.override_rate == 1.0
    assert res_ar.override_confirmation_rate > 0.99
    assert res_ar.expected_confirmed_value_gain > 0.05
    assert res_ar.full_bank_b_value_gain > 0.05
    assert res_ar.max_abs_log_ratio <= 2.0 * 0.65 * 5.0 + 1.0e-12

    # Contractive ar_lambda=0.65 preserves strictly more unsearched tail mass & entropy than 1.0.
    tail_ar = np.sum(res_ar.pi_target[:, 2:5], axis=1)
    tail_full = np.sum(res_full.pi_target[:, 2:5], axis=1)
    assert bool(np.all(tail_ar > 0.0))
    assert float(np.mean(tail_ar)) > float(np.mean(tail_full)) * 2.0
    assert res_ar.mean_entropy_target > res_full.mean_entropy_target
    assert res_ar.entropy_ratio > res_full.entropy_ratio

    # Exact prior ratios among unsearched tail actions [2, 3, 4] are preserved identically.
    ratios_target = res_ar.pi_target[:, 2:5] / np.sum(
        res_ar.pi_target[:, 2:5], axis=1, keepdims=True
    )
    ratios_prior = pi_sig[:, 2:5] / np.sum(pi_sig[:, 2:5], axis=1, keepdims=True)
    assert np.allclose(ratios_target, ratios_prior, atol=1.0e-14)

    # Zero SE safely uses sigma0 floor without division by zero.
    res_zero_se = build_split_bank_teacher_targets_np(
        pi_sig[:8],
        q_a_sig[:8],
        q_b_sig[:8],
        np.zeros((8, 6), dtype=np.float64),
        legal_mask=legal_mask[:8],
    )
    assert bool(np.all(np.isfinite(res_zero_se.z_scores)))
    assert bool(np.all(res_zero_se.snr_weights > 0.999))


def test_post_rl_retention_audit_exact_lean185_certificates_and_gates() -> None:
    """Verify Lean #185 bounds, 51/49 vs 70/30 411x gap, gates, and 500 random distributions."""
    # (a) Tiny drift strictly inside kappa_min -> 0% flips, 100% retained, all gates PASS.
    p_stu = np.array(
        [
            [0.70, 0.20, 0.10, 0.0],
            [0.65, 0.25, 0.10, 0.0],
            [0.80, 0.12, 0.08, 0.0],
            [0.60, 0.30, 0.10, 0.0],
        ],
        dtype=np.float64,
    )
    p_tiny = np.array(
        [
            [0.695, 0.204, 0.101, 0.0],
            [0.646, 0.253, 0.101, 0.0],
            [0.796, 0.123, 0.081, 0.0],
            [0.596, 0.303, 0.101, 0.0],
        ],
        dtype=np.float64,
    )
    mask_3 = np.tile(np.array([[True, True, True, False]]), (4, 1))
    vals_4 = np.array([1.2, 0.8, 2.0, 1.5], dtype=np.float64)

    res_tiny = audit_post_rl_action_retention_np(
        p_stu, p_tiny, vals_4, legal_mask=mask_3, min_retention_frac=0.80, min_entropy_ratio=0.90
    )
    assert bool(np.all(res_tiny.kl_forward < res_tiny.kappa_f_min))
    assert bool(np.all(res_tiny.kl_reverse < res_tiny.kappa_r_min))
    assert res_tiny.flip_rate == 0.0
    assert res_tiny.realized_loss == 0.0
    assert res_tiny.realized_retained_frac == 1.0
    assert res_tiny.certified_retained_frac > 0.95
    assert res_tiny.entropy_ratio >= 0.95
    assert res_tiny.gate_pass is True
    assert res_tiny.certified_gate_pass is True

    # (b) Close 51/49 flips under tiny KL while 70/30 survives (exact ~411.4x forward-KL gap).
    p_pair = np.array([[0.51, 0.49], [0.70, 0.30]], dtype=np.float64)
    q_pair = np.array([[0.48, 0.52], [0.67, 0.33]], dtype=np.float64)
    res_pair = audit_post_rl_action_retention_np(
        p_pair, q_pair, np.array([1.0, 1.0], dtype=np.float64)
    )
    radius_gap = float(res_pair.kappa_f_min[1] / res_pair.kappa_f_min[0])
    assert 410.0 < radius_gap < 413.0
    assert bool(res_pair.flipped_mask[0]) is True
    assert bool(res_pair.flipped_mask[1]) is False
    assert float(res_pair.kl_forward[0]) > float(res_pair.kappa_f_min[0])
    assert float(res_pair.kl_forward[1]) < float(res_pair.kappa_f_min[1])
    assert res_pair.realized_retained_frac == 0.5
    assert res_pair.gate_pass is False

    # (c) Large drift breaks the 80% retention gate (gate_pass == False).
    p_post_bad = np.array(
        [
            [0.20, 0.70, 0.10, 0.0],
            [0.25, 0.65, 0.10, 0.0],
            [0.15, 0.75, 0.10, 0.0],
            [0.58, 0.32, 0.10, 0.0],
        ],
        dtype=np.float64,
    )
    res_bad = audit_post_rl_action_retention_np(p_stu, p_post_bad, vals_4, legal_mask=mask_3)
    assert res_bad.realized_retained_frac < 0.80
    assert res_bad.retention_gate_pass is False
    assert res_bad.gate_pass is False
    assert res_bad.certified_gate_pass is False

    # Entropy collapse fails Wave-118F entropy gate even with 100% action retention.
    p_sharp = np.array(
        [
            [0.999, 0.0005, 0.0005, 0.0],
            [0.999, 0.0005, 0.0005, 0.0],
            [0.999, 0.0005, 0.0005, 0.0],
            [0.999, 0.0005, 0.0005, 0.0],
        ],
        dtype=np.float64,
    )
    res_ent = audit_post_rl_action_retention_np(p_stu, p_sharp, vals_4, legal_mask=mask_3)
    assert res_ent.realized_retained_frac == 1.0
    assert res_ent.retention_gate_pass is True
    assert res_ent.entropy_gate_pass is False
    assert res_ent.gate_pass is False

    # (d) 500 random distributions (+ boundary/midpoint/deterministic/forced-action edge cases).
    rng = np.random.default_rng(18522)
    n_rand = 500
    k_act = 6
    p_rand = rng.dirichlet(np.ones(k_act), size=n_rand)
    g_rand = rng.gamma(np.maximum(0.25, 6.0 * p_rand))
    q_rand = g_rand / np.sum(g_rand, axis=1, keepdims=True)
    v_rand = rng.uniform(0.0, 3.0, size=n_rand)
    res_rand = audit_post_rl_action_retention_np(p_rand, q_rand, v_rand)
    assert res_rand.realized_loss <= res_rand.upper_bound_f + 1.0e-12
    assert res_rand.realized_loss <= res_rand.upper_bound_r + 1.0e-12
    assert res_rand.certified_retained_frac <= res_rand.realized_retained_frac + 1.0e-12
    assert math.isclose(
        res_rand.certified_retained_frac,
        max(res_rand.certified_retained_frac_f, res_rand.certified_retained_frac_r),
        abs_tol=1.0e-15,
    )
    # Every sentinel with D_F < kappa_F or D_R < kappa_R must strictly retain argmax.
    safe_f = res_rand.kl_forward < res_rand.kappa_f_min - 1.0e-12
    safe_r = res_rand.kl_reverse < res_rand.kappa_r_min - 1.0e-12
    assert not bool(np.any(res_rand.flipped_mask[safe_f | safe_r]))

    # Deterministic support-dropping (+inf KL), exact q_mid tie flip, and 1-legal forced turn.
    p_edge = np.array([[1.0, 0.0, 0.0], [0.3, 0.7, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    q_edge = np.array([[0.0, 1.0, 0.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    m_edge = np.array([[True, True, False], [True, True, False], [True, False, False]])
    res_edge = audit_post_rl_action_retention_np(
        p_edge, q_edge, np.array([1.0, 2.0, 1.5]), legal_mask=m_edge
    )
    assert math.isinf(float(res_edge.kl_forward[0]))
    assert math.isinf(float(res_edge.kl_reverse[0]))
    assert bool(res_edge.flipped_mask[1]) is True
    assert math.isclose(
        float(res_edge.kl_forward[1]), float(res_edge.kappa_f_min[1]), rel_tol=1.0e-12
    )
    assert math.isinf(float(res_edge.kappa_f_min[2]))
    assert res_edge.realized_loss <= res_edge.upper_bound_f + 1.0e-12
    assert res_edge.realized_loss <= res_edge.upper_bound_r + 1.0e-12


def test_fail_closed_validation() -> None:
    """Reject invalid hyperparameters, negative values, NaN/Inf, zero-mass rows, and bools."""
    pi_ok = np.array([[0.6, 0.4], [0.3, 0.7]], dtype=np.float64)
    q_ok = np.array([[0.1, 0.2], [0.3, 0.1]], dtype=np.float64)
    se_ok = np.array([[0.05, 0.05], [0.05, 0.05]], dtype=np.float64)
    v_ok = np.array([1.0, 2.0], dtype=np.float64)

    # SHA validation: k_min > k_max, non-positive std_k, empty grid, bools, NaN/Inf.
    with pytest.raises(ValueError):
        sample_sha_world_budgets_np(10, k_min=96, k_max=32)
    with pytest.raises(ValueError):
        sample_sha_world_budgets_np(10, std_k=0.0)
    with pytest.raises(ValueError):
        sample_sha_world_budgets_np(10, mean_k=math.nan)
    with pytest.raises(ValueError):
        sample_sha_world_budgets_np(10, mean_k=math.inf)
    with pytest.raises(ValueError):
        sample_sha_world_budgets_np(10, k_min=33, k_max=35, step=4)
    with pytest.raises(TypeError):
        sample_sha_world_budgets_np(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sample_sha_world_budgets_np(10, seed=False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        sample_sha_world_budgets_np(10, mean_k=True)  # type: ignore[arg-type]

    # Split-bank teacher validation: ar_lambda, tau, NaN/Inf, zero-mass legal row, bools, kwargs.
    with pytest.raises(ValueError):
        build_split_bank_teacher_targets_np(pi_ok, q_ok, q_ok, se_ok, ar_lambda=1.05)
    with pytest.raises(ValueError):
        build_split_bank_teacher_targets_np(pi_ok, q_ok, q_ok, se_ok, ar_lambda=0.0)
    with pytest.raises(ValueError):
        build_split_bank_teacher_targets_np(pi_ok, q_ok, q_ok, se_ok, tau=0.0)
    with pytest.raises(ValueError):
        build_split_bank_teacher_targets_np(pi_ok, q_ok, q_ok, se_ok, tau=-0.1)
    with pytest.raises(ValueError):
        build_split_bank_teacher_targets_np(
            pi_ok, np.array([[math.nan, 0.2], [0.3, 0.1]]), q_ok, se_ok
        )
    with pytest.raises(ValueError):
        build_split_bank_teacher_targets_np(
            pi_ok, q_ok, np.array([[math.inf, 0.2], [0.3, 0.1]]), se_ok
        )
    with pytest.raises(ValueError):
        build_split_bank_teacher_targets_np(
            np.array([[0.0, 1.0], [0.5, 0.5]]),
            q_ok,
            q_ok,
            se_ok,
            legal_mask=np.array([[True, False], [True, True]]),
        )
    with pytest.raises(TypeError):
        build_split_bank_teacher_targets_np(pi_ok, q_ok, q_ok, se_ok, ar_lambda=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_split_bank_teacher_targets_np(
            np.array([[True, False], [False, True]]), q_ok, q_ok, se_ok
        )
    with pytest.raises(TypeError):
        build_split_bank_teacher_targets_np(
            pi_ok,
            q_ok,
            q_ok,
            se_ok,
            hidden_hand=np.zeros((2, 2)),  # type: ignore[call-arg]
        )

    # Retention audit validation: negative sentinel_values, NaN/Inf, zero-sum, overflow, bools.
    with pytest.raises(ValueError):
        audit_post_rl_action_retention_np(pi_ok, pi_ok, np.array([-0.1, 1.0]))
    with pytest.raises(ValueError):
        audit_post_rl_action_retention_np(pi_ok, pi_ok, np.array([0.0, 0.0]))
    with pytest.raises(ValueError):
        audit_post_rl_action_retention_np(pi_ok, pi_ok, np.array([1.0e308, 1.0e308]))
    with pytest.raises(ValueError):
        audit_post_rl_action_retention_np(pi_ok, pi_ok, np.array([math.nan, 1.0]))
    with pytest.raises(ValueError):
        audit_post_rl_action_retention_np(np.array([[math.inf, 0.0], [0.5, 0.5]]), pi_ok, v_ok)
    with pytest.raises(TypeError):
        audit_post_rl_action_retention_np(pi_ok, pi_ok, np.array([True, False]))
    with pytest.raises(TypeError):
        audit_post_rl_action_retention_np(pi_ok, pi_ok, v_ok, min_retention_frac=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        audit_post_rl_action_retention_np(pi_ok, pi_ok, v_ok, legal_mask=np.array([[1, 1], [1, 1]]))


def test_hostile_numerical_and_edge_regressions() -> None:
    """Cover Wave-123F hostile audit P0/P1/P2 numerical, support, and boundary regressions."""
    # P0 #1 & P0 #2: extreme tiny/huge std_k on off-grid mean_k=65.0 (no NaN, no crash, no hang).
    for sd in (1.0e-12, 1.0e-160, 1.0e-300, 1.0e155, 1.0e200):
        b_ext = sample_sha_world_budgets_np(
            4096, mean_k=65.0, std_k=sd, k_min=32, k_max=96, step=4, seed=42
        )
        assert b_ext.dtype == np.int32
        assert int(np.min(b_ext)) >= 32 and int(np.max(b_ext)) <= 96
        assert bool(np.all(b_ext % 4 == 0))
        if sd <= 1.0e-12:
            # Tiny std concentrates strictly on straddling pair {64, 68} with 75%/25% weights.
            assert set(np.unique(b_ext).tolist()).issubset({64, 68})
            assert abs(float(np.mean(b_ext)) - 65.0) <= 0.2
        else:
            assert abs(float(np.mean(b_ext)) - 65.0) <= 1.2

    # P0 #1 on-grid tiny std_k and P2 #9 large INT32_MAX-adjacent k_min/k_max centered mean check.
    b_ongrid = sample_sha_world_budgets_np(
        64, mean_k=64.0, std_k=1.0e-160, k_min=32, k_max=96, step=4, seed=1
    )
    assert np.array_equal(b_ongrid, np.full(64, 64, dtype=np.int32))
    k_lo, k_hi = 2147483627, 2147483647
    b_huge = sample_sha_world_budgets_np(
        2048, mean_k=2147483636.0, std_k=4.0, k_min=k_lo, k_max=k_hi, step=4, seed=9
    )
    assert int(np.min(b_huge)) >= k_lo and int(np.max(b_huge)) <= k_hi
    assert bool(np.all(b_huge % 4 == 0))
    assert abs(float(np.mean(b_huge.astype(np.float64) - 2147483636.0))) <= 0.5

    # P0 #3: overflow-free z^2/(z^2+z_min^2) for sigma0=1e-160 and extreme q_b=[-1e308, 1e308].
    pi_2 = np.array([[0.7, 0.3]], dtype=np.float64)
    q_a_ov = np.array([[0.0, 1.0]], dtype=np.float64)
    res_tiny_s0 = build_split_bank_teacher_targets_np(
        pi_2, q_a_ov, np.array([[0.0, 0.2]]), np.array([[0.0, 0.0]]), sigma0=1.0e-160, z_min=1.0
    )
    assert bool(np.all(np.isfinite(res_tiny_s0.pi_target)))
    assert math.isclose(float(res_tiny_s0.snr_weights[0]), 1.0, abs_tol=1.0e-15)

    res_huge_q = build_split_bank_teacher_targets_np(
        pi_2, q_a_ov, np.array([[-1.0e308, 1.0e308]]), np.array([[1.0, 1.0]]), z_min=1.0
    )
    assert bool(np.all(np.isfinite(res_huge_q.pi_target)))
    assert math.isclose(float(np.sum(res_huge_q.pi_target[0])), 1.0, abs_tol=1.0e-14)
    assert math.isclose(float(res_huge_q.snr_weights[0]), 1.0, abs_tol=1.0e-15)

    # P1 #5: zero-prior legal action is excluded from nomination (no phantom overrides).
    res_zp = build_split_bank_teacher_targets_np(
        np.array([[0.7, 0.3, 0.0]]),
        np.array([[0.2, 0.1, 99.0]]),
        np.array([[0.2, 0.1, 99.0]]),
        np.array([[0.05, 0.05, 0.05]]),
    )
    assert int(res_zp.a_nominated[0]) == 0
    assert res_zp.override_rate == 0.0
    assert res_zp.override_confirmation_rate == 0.0
    assert np.allclose(res_zp.pi_target, np.array([[0.7, 0.3, 0.0]]), atol=1.0e-15)

    # P1 #6: -inf and NaN on illegal (~legal_mask) slots in q_a, q_b, and 2D se_b pass cleanly.
    res_ill = build_split_bank_teacher_targets_np(
        np.array([[0.6, 0.4, 0.0, 0.0]]),
        np.array([[0.0, 0.3, -math.inf, math.nan]]),
        np.array([[0.0, 0.25, math.nan, -math.inf]]),
        np.array([[0.02, 0.02, math.nan, -1.0]]),
        legal_mask=np.array([[True, True, False, False]]),
    )
    assert int(res_ill.a_nominated[0]) == 1
    assert bool(np.all(np.isfinite(res_ill.pi_target)))
    assert res_ill.pi_target[0, 2] == 0.0 and res_ill.pi_target[0, 3] == 0.0

    # P1 #7: subnormal legal prior mass underflowing in pi_t passes exact log-space AR-OPD bound.
    sub = float(np.nextafter(0.0, 1.0))
    pi_sub = np.array([[0.6, 0.4, sub]], dtype=np.float64)
    pi_sub /= np.sum(pi_sub, axis=1, keepdims=True)
    res_sub = build_split_bank_teacher_targets_np(
        pi_sub,
        np.array([[0.0, 1.0, -1.0]]),
        np.array([[0.0, 0.5, -1.0]]),
        np.array([[0.02, 0.02, 0.02]]),
    )
    assert bool(np.all(np.isfinite(res_sub.pi_target)))
    assert res_sub.max_abs_log_ratio <= 2.0 * 0.65 * 5.0 + 1.0e-12

    # P2 #10a: exact Bank-A Q tie with incumbent a_inc preserves a_inc (zero spurious override).
    res_tie = build_split_bank_teacher_targets_np(
        np.array([[0.3, 0.7]]),
        np.array([[0.5, 0.5]]),
        np.array([[0.9, 0.1]]),
        np.array([[0.01, 0.01]]),
    )
    assert int(res_tie.a_incumbent[0]) == 1 and int(res_tie.a_nominated[0]) == 1
    assert res_tie.override_rate == 0.0

    # P0 #4: exact boundary flip at |r|~1.2e-4 (unit weight) and near-deterministic at v=1e6.
    eps_b = 6.173879e-5
    p_bnd = np.array([[0.5 - eps_b, 0.5 + eps_b]], dtype=np.float64)
    q_mid = np.array([[0.5, 0.5]], dtype=np.float64)
    for v_scale in (1.0, 1.0e6):
        res_bnd = audit_post_rl_action_retention_np(p_bnd, q_mid, np.array([v_scale]))
        assert bool(res_bnd.flipped_mask[0]) is True
        assert res_bnd.realized_loss <= res_bnd.upper_bound_f + 1.0e-12 * max(1.0, v_scale)
        assert res_bnd.realized_loss <= res_bnd.upper_bound_r + 1.0e-12 * max(1.0, v_scale)

    p_nd = np.array([[1.0e-15, 1.0 - 1.0e-15]], dtype=np.float64)
    res_nd = audit_post_rl_action_retention_np(p_nd, q_mid, np.array([1.0e6]))
    assert bool(res_nd.flipped_mask[0]) is True
    assert res_nd.realized_loss <= res_nd.upper_bound_f + 1.0e-6
    assert res_nd.realized_loss <= res_nd.upper_bound_r + 1.0e-6
