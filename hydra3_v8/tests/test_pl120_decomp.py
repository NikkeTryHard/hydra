"""Unit tests for 3-threshold PL120 decomposition (Thm 89) & 4x4 assignment critic (Thm 90)."""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.pl120_decomp import (  # noqa: E402
    HYDRA_ARENA_CONSTANT_SUM,
    HYDRA_ARENA_UTILITY,
    PL120_RAW_WEIGHTS,
    PL120_WEIGHTS,
    S4_PERM_MATRICES,
    S4_PERMS,
    assignment_cross_entropy_and_grad,
    assignment_perm24_probs,
    assignment_rank_marginals,
    compare_eval_jsons,
    decompose_eval_json,
    decompose_pl120_from_rank_probs,
    project_assignment_gauge,
    recover_raw_rank_probs_from_eval_dict,
)

_S5_JSON = _REPO_ROOT / "v8/evals/p1_wave18_live/s5_real_wave18_open_infonce_2k_mortal.json"
_S4_JSON = _REPO_ROOT / "v8/evals/p1_wave18_live/s4_real_wave18_nwm_open_rank1_2k_mortal.json"
_G1792_2K_JSON = (
    _REPO_ROOT
    / "v7/v7.2/runs/official_zero_rl_14m/v74_fix16_textbook_5m_rl_ext/evals"
    / "screen_s2_ext_actor.eval_ema_vs_mortal0308_2048g_s81000.json"
)
_G1792_8K_MORTAL_JSON = (
    _REPO_ROOT
    / "v7/v7.2/runs/official_zero_rl_14m/v74_fix16_textbook_5m_rl_ext/evals"
    / "eval_s2_ext_0ply_actor.eval_ema_vs_mortal0308_8192g_s91000.json"
)
_G1792_8K_EPS_JSON = (
    _REPO_ROOT
    / "v7/v7.2/runs/official_zero_rl_14m/v74_fix16_textbook_5m_rl_ext/evals"
    / "eval_s2_ext_0ply_actor.eval_ema_vs_epsilon760_8192g_s91000.json"
)
_G1792_8K_H711_JSON = (
    _REPO_ROOT
    / "v7/v7.2/runs/official_zero_rl_14m/v74_fix16_textbook_5m_rl_ext/evals"
    / "eval_s2_ext_0ply_actor.eval_ema_vs_v71_8192g_s91000.json"
)


def _brute_force_assignment(A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Explicit 24-term reference for `assignment_perm24_probs` & `assignment_rank_marginals`."""
    scores = np.array(
        [
            sum(float(A[i, sigma[i]]) for i in range(4))
            for sigma in itertools.permutations(range(4))
        ],
        dtype=np.float64,
    )
    m = float(np.max(scores))
    log_z = m + math.log(float(np.sum(np.exp(scores - m))))
    log_p = scores - log_z
    p = np.exp(log_p)
    marg = np.zeros((4, 4), dtype=np.float64)
    for k, sigma in enumerate(itertools.permutations(range(4))):
        for i in range(4):
            marg[i, sigma[i]] += p[k]
    return log_p, p, marg


def test_pl120_decomp_vertices_uniform_and_random_batches() -> None:
    # Uniform (0.25, 0.25, 0.25, 0.25) gives exact 0 on every component.
    u_res = decompose_pl120_from_rank_probs([0.25, 0.25, 0.25, 0.25])
    assert float(u_res.pl120_first) == 0.0
    assert float(u_res.pl120_top2) == 0.0
    assert float(u_res.pl120_avoid4) == 0.0
    assert float(u_res.pl120_total) == 0.0
    assert u_res.max_identity_abs_err == 0.0

    # Pure simplex corners must match exact centered PL120 payoffs (90, 50, -10, -130).
    corners = np.eye(4, dtype=np.float64)
    c_res = decompose_pl120_from_rank_probs(corners)
    np.testing.assert_allclose(c_res.pl120_total, PL120_WEIGHTS, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(c_res.pl120_first, [30.0, -10.0, -10.0, -10.0], atol=1.0e-12)
    np.testing.assert_allclose(c_res.pl120_top2, [30.0, 30.0, -30.0, -30.0], atol=1.0e-12)
    np.testing.assert_allclose(c_res.pl120_avoid4, [30.0, 30.0, 30.0, -90.0], atol=1.0e-12)
    assert c_res.max_identity_abs_err < 1.0e-12

    # Random batch [B, 4] and [B1, B2, 4] simplex draws.
    rng = np.random.default_rng(8901)
    probs = rng.dirichlet(np.ones(4), size=4096)
    res = decompose_pl120_from_rank_probs(probs)
    assert res.pl120_total.shape == (4096,)
    assert res.max_identity_abs_err < 1.0e-12
    expected_from_raw = 120.0 * (probs @ PL120_RAW_WEIGHTS)
    expected_from_norm = 100.0 * (probs @ HYDRA_ARENA_UTILITY - 0.1)
    np.testing.assert_allclose(res.pl120_total, expected_from_raw, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(res.pl120_total, expected_from_norm, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(res.first + res.top2 + res.avoid4, res.total, atol=1.0e-12, rtol=0.0)

    # Empty batch and 3D batch shapes.
    empty = decompose_pl120_from_rank_probs(np.empty((0, 4), dtype=np.float64))
    assert empty.pl120_total.shape == (0,)
    assert empty.max_identity_abs_err == 0.0

    probs_3d = rng.dirichlet(np.ones(4), size=(5, 7))
    res_3d = decompose_pl120_from_rank_probs(probs_3d)
    assert res_3d.pl120_total.shape == (5, 7)
    assert res_3d.max_identity_abs_err < 1.0e-12


def test_pl120_decomp_validation_errors() -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        decompose_pl120_from_rank_probs([0.3, 0.3, 0.3, 0.3])
    with pytest.raises(ValueError, match="trailing dim 4"):
        decompose_pl120_from_rank_probs([0.5, 0.5])
    with pytest.raises(ValueError, match="non-finite"):
        decompose_pl120_from_rank_probs([0.25, math.nan, 0.25, 0.5])
    with pytest.raises(ValueError, match="negative entry"):
        decompose_pl120_from_rank_probs([-0.05, 0.55, 0.25, 0.25], check_nonnegative=True)


def test_decompose_eval_json_s5_s4_and_report5_reproduction() -> None:
    assert _S5_JSON.is_file(), f"Missing S5 eval JSON: {_S5_JSON}"
    assert _S4_JSON.is_file(), f"Missing S4 eval JSON: {_S4_JSON}"

    s5 = decompose_eval_json(_S5_JSON)
    s4 = decompose_eval_json(_S4_JSON)

    # Exact AIVAT & raw consistency against saved eval JSON fields.
    assert s5.aivat_applied is True
    assert s5.aivat is not None and s5.raw is not None
    assert s5.aivat_vs_saved_abs_err is not None and s5.aivat_vs_saved_abs_err < 1.0e-12
    assert s5.raw_vs_saved_abs_err is not None and s5.raw_vs_saved_abs_err < 1.0e-12
    assert s5.aivat.max_identity_abs_err < 1.0e-12
    assert s5.raw.max_identity_abs_err < 1.0e-12
    # Recovered raw rank distribution on 2048 games must yield exact integer rank counts.
    s5_counts = s5.raw.rank_probs * 2048.0
    np.testing.assert_allclose(s5_counts, np.round(s5_counts), atol=1.0e-9)

    assert s4.aivat_applied is True
    assert s4.aivat is not None and s4.raw is not None
    assert s4.aivat_vs_saved_abs_err is not None and s4.aivat_vs_saved_abs_err < 1.0e-12
    assert s4.raw_vs_saved_abs_err is not None and s4.raw_vs_saved_abs_err < 1.0e-12
    s4_counts = s4.raw.rank_probs * 2048.0
    np.testing.assert_allclose(s4_counts, np.round(s4_counts), atol=1.0e-9)

    # Reproduce Report #5 §1.3 S5 breakdown (+0.612 / +2.500 / +2.167 -> +5.279).
    assert math.isclose(s5.first, 0.61191898361422, abs_tol=1.0e-9)
    assert math.isclose(s5.top2, 2.500339803818992, abs_tol=1.0e-9)
    assert math.isclose(s5.avoid4, 2.166892771895472, abs_tol=1.0e-9)
    assert math.isclose(s5.total, 5.279151559328691, abs_tol=1.0e-12)

    # Reproduce Report #5 §1.3 S5 minus S4 paired diff (+0.072 +/- 1.833 AIVAT, -1.504 +/- 2.249 raw).
    s5_vs_s4 = decompose_eval_json(_S5_JSON, _S4_JSON)
    assert s5_vs_s4.pairing_valid is True
    assert s5_vs_s4.paired_n_quads == 256
    assert s5_vs_s4.paired_aivat_diff is not None and s5_vs_s4.paired_aivat_se is not None
    assert s5_vs_s4.paired_raw_diff is not None and s5_vs_s4.paired_raw_se is not None
    assert round(s5_vs_s4.paired_aivat_diff, 3) == 0.072
    assert round(s5_vs_s4.paired_aivat_se, 3) == 1.833
    assert round(s5_vs_s4.paired_raw_diff, 3) == -1.504
    assert round(s5_vs_s4.paired_raw_se, 3) == 2.249
    assert math.isclose(
        s5_vs_s4.diff_first + s5_vs_s4.diff_top2 + s5_vs_s4.diff_avoid4,
        s5_vs_s4.diff_total,
        abs_tol=1.0e-12,
    )
    assert math.isclose(s5_vs_s4.diff_total, s5_vs_s4.paired_aivat_diff, abs_tol=1.0e-11)

    # Reproduce Report #5 §1.3 S5 minus g1792 when the baseline JSON is present locally.
    if _G1792_2K_JSON.is_file():
        s5_vs_g = compare_eval_jsons(_S5_JSON, _G1792_2K_JSON)
        assert s5_vs_g.pairing_valid is True
        assert s5_vs_g.paired_n_quads == 256
        assert s5_vs_g.paired_aivat_diff is not None and s5_vs_g.paired_aivat_se is not None
        assert s5_vs_g.paired_raw_diff is not None and s5_vs_g.paired_raw_se is not None
        assert round(s5_vs_g.b.first, 3) == 0.400
        assert round(s5_vs_g.b.top2, 3) == 1.464
        assert round(s5_vs_g.b.avoid4, 3) == 2.964
        assert round(s5_vs_g.diff_first, 3) == 0.212
        assert round(s5_vs_g.diff_top2, 3) == 1.037
        assert round(s5_vs_g.diff_avoid4, 3) == -0.797
        assert round(s5_vs_g.paired_aivat_diff, 3) == 0.452
        assert round(s5_vs_g.paired_aivat_se, 3) == 1.772
        assert round(s5_vs_g.paired_raw_diff, 3) == 0.195
        assert round(s5_vs_g.paired_raw_se, 3) == 2.052

    # Reproduce Report #5 §1.1 8,192-game g1792 three-bot table when present locally.
    for path, exp in (
        (_G1792_8K_MORTAL_JSON, (0.438, 1.424, 1.365, 3.227)),
        (_G1792_8K_EPS_JSON, (0.181, -0.596, -2.205, -2.620)),
        (_G1792_8K_H711_JSON, (-0.422, -1.062, -2.475, -3.959)),
    ):
        if path.is_file():
            br = decompose_eval_json(path)
            assert (round(br.first, 3), round(br.top2, 3), round(br.avoid4, 3)) == exp[:3]
            assert round(br.total, 3) == exp[3]
            assert br.aivat_vs_saved_abs_err is not None and br.aivat_vs_saved_abs_err < 1.0e-12


def test_decompose_eval_json_synthetic_raw_and_non_aivat(tmp_path: Path) -> None:
    p_raw = np.array([0.30, 0.26, 0.24, 0.20], dtype=np.float64)
    rec_no_aivat = {
        "aivat_applied": False,
        "use_aivat": False,
        "games_completed": 1000,
        "rank_rates": p_raw.tolist(),
        "arena_pl_raw": float(PL120_RAW_WEIGHTS @ p_raw),
    }
    p_file = tmp_path / "no_aivat.json"
    p_file.write_text(json.dumps(rec_no_aivat), encoding="utf-8")
    br = decompose_eval_json(p_file)
    assert br.aivat_applied is False
    assert br.aivat is None
    assert br.raw is not None
    assert br.primary == br.raw
    assert br.raw_vs_saved_abs_err is not None and br.raw_vs_saved_abs_err < 1.0e-12

    # Explicit raw_rank_rates and rank_counts recovery paths.
    rec_explicit = {"aivat_applied": True, "raw_rank_rates": p_raw.tolist()}
    np.testing.assert_allclose(recover_raw_rank_probs_from_eval_dict(rec_explicit), p_raw)
    rec_counts = {"aivat_applied": True, "rank_counts": [300, 260, 240, 200]}
    np.testing.assert_allclose(recover_raw_rank_probs_from_eval_dict(rec_counts), p_raw)


def test_assignment_perm24_and_marginals_match_bruteforce_and_constant_sum() -> None:
    assert len(S4_PERMS) == 24
    assert S4_PERM_MATRICES.shape == (24, 4, 4)

    # Zero matrix gives exact uniform 1/24 permutation distribution and 1/4 marginals.
    log_p0, p0 = assignment_perm24_probs(np.zeros((4, 4), dtype=np.float64))
    np.testing.assert_allclose(p0, np.full(24, 1.0 / 24.0), atol=1.0e-15)
    np.testing.assert_allclose(log_p0, np.full(24, -math.log(24.0)), atol=1.0e-15)
    m0, v0 = assignment_rank_marginals(np.zeros((4, 4), dtype=np.float64))
    np.testing.assert_allclose(m0, np.full((4, 4), 0.25), atol=1.0e-15)
    np.testing.assert_allclose(v0, np.full(4, 0.1), atol=1.0e-15)
    assert math.isclose(float(np.sum(v0)), HYDRA_ARENA_CONSTANT_SUM, abs_tol=1.0e-15)

    # Batched [B1, B2, 4, 4] verification against explicit 24-term reference.
    rng = np.random.default_rng(9001)
    A_batch = rng.normal(0.0, 2.5, size=(3, 5, 4, 4))
    log_p, p = assignment_perm24_probs(A_batch)
    M, V = assignment_rank_marginals(A_batch)

    assert log_p.shape == (3, 5, 24)
    assert p.shape == (3, 5, 24)
    assert M.shape == (3, 5, 4, 4)
    assert V.shape == (3, 5, 4)

    np.testing.assert_allclose(np.sum(p, axis=-1), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(M, axis=-1), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(M, axis=-2), 1.0, atol=1.0e-14)
    assert bool(np.all(M >= 0.0)) and bool(np.all(M <= 1.0 + 1.0e-15))
    np.testing.assert_allclose(np.sum(V, axis=-1), HYDRA_ARENA_CONSTANT_SUM, atol=1.0e-14)
    np.testing.assert_allclose(V, M @ HYDRA_ARENA_UTILITY, atol=1.0e-15)

    for b1 in range(3):
        for b2 in range(5):
            ref_lp, ref_p, ref_m = _brute_force_assignment(A_batch[b1, b2])
            np.testing.assert_allclose(log_p[b1, b2], ref_lp, atol=1.0e-13)
            np.testing.assert_allclose(p[b1, b2], ref_p, atol=1.0e-13)
            np.testing.assert_allclose(M[b1, b2], ref_m, atol=1.0e-13)

    # Custom utility vector still satisfies exact constant-sum sum_i V_i == sum_r u_r.
    u_custom = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)
    _, V_custom = assignment_rank_marginals(A_batch, utility=u_custom)
    np.testing.assert_allclose(np.sum(V_custom, axis=-1), float(np.sum(u_custom)), atol=1.0e-12)

    # Empty batch support and extreme logit stability.
    lp_empty, p_empty = assignment_perm24_probs(np.empty((0, 4, 4), dtype=np.float64))
    m_empty, v_empty = assignment_rank_marginals(np.empty((0, 4, 4), dtype=np.float64))
    assert lp_empty.shape == (0, 24) and p_empty.shape == (0, 24)
    assert m_empty.shape == (0, 4, 4) and v_empty.shape == (0, 4)

    A_huge = 500.0 * S4_PERM_MATRICES[17]
    lp_h, p_h = assignment_perm24_probs(A_huge)
    assert bool(np.all(np.isfinite(lp_h))) and bool(np.all(np.isfinite(p_h)))
    assert math.isclose(float(p_h[17]), 1.0, abs_tol=1.0e-15)


def test_assignment_gauge_invariance_9dof_exact_and_large_shifts() -> None:
    # Verify rank of the double-centering projection on R^{4x4} is exactly 9 (16 - 7 gauge DoF).
    basis = np.eye(16, dtype=np.float64).reshape(16, 4, 4)
    proj = project_assignment_gauge(basis).reshape(16, 16)
    rank = int(np.linalg.matrix_rank(proj, tol=1.0e-12))
    assert rank == 9
    # Projection is symmetric idempotent (P^2 = P, P^T = P).
    np.testing.assert_allclose(proj @ proj, proj, atol=1.0e-14)
    np.testing.assert_allclose(proj.T, proj, atol=1.0e-14)

    # Exact dyadic shift produces literally 0.0 change in P, M, V, loss, and grad.
    A_dyadic = np.array(
        [
            [0.5, -0.25, 0.125, 0.0],
            [-0.5, 0.75, -0.125, 0.25],
            [0.25, 0.0, 0.5, -0.75],
            [-0.25, -0.5, -0.5, 0.5],
        ],
        dtype=np.float64,
    )
    row_dyadic = np.array([2.0, -4.0, 8.0, -1.0], dtype=np.float64)
    col_dyadic = np.array([-2.0, 1.0, -0.5, 4.0], dtype=np.float64)
    A_shifted_dyadic = A_dyadic + row_dyadic[:, None] + col_dyadic[None, :]

    lp1, p1 = assignment_perm24_probs(A_dyadic)
    lp2, p2 = assignment_perm24_probs(A_shifted_dyadic)
    m1, v1 = assignment_rank_marginals(A_dyadic)
    m2, v2 = assignment_rank_marginals(A_shifted_dyadic)
    loss1, grad1 = assignment_cross_entropy_and_grad(A_dyadic, 11)
    loss2, grad2 = assignment_cross_entropy_and_grad(A_shifted_dyadic, 11)

    assert np.array_equal(lp1, lp2)
    assert np.array_equal(p1, p2)
    assert np.array_equal(m1, m2)
    assert np.array_equal(v1, v2)
    assert np.array_equal(loss1, loss2)
    assert np.array_equal(grad1, grad2)

    # Batched arbitrary continuous row/column shifts preserve all outputs to float64 precision.
    rng = np.random.default_rng(9002)
    A = rng.normal(0.0, 1.5, size=(32, 4, 4))
    rows = rng.normal(0.0, 25.0, size=(32, 4))
    cols = rng.normal(0.0, 25.0, size=(32, 4))
    A_shift = A + rows[:, :, None] + cols[:, None, :]

    # Random Birkhoff-polytope doubly-stochastic targets via convex combinations of S_4 matrices.
    q_tgt = rng.dirichlet(np.ones(24), size=32)
    M_tgt = np.einsum("bk,kir->bir", q_tgt, S4_PERM_MATRICES)

    lp_a, p_a = assignment_perm24_probs(A)
    lp_b, p_b = assignment_perm24_probs(A_shift)
    m_a, v_a = assignment_rank_marginals(A)
    m_b, v_b = assignment_rank_marginals(A_shift)
    loss_a, grad_a = assignment_cross_entropy_and_grad(A, M_tgt)
    loss_b, grad_b = assignment_cross_entropy_and_grad(A_shift, M_tgt)

    np.testing.assert_allclose(lp_a, lp_b, atol=1.0e-12)
    np.testing.assert_allclose(p_a, p_b, atol=1.0e-13)
    np.testing.assert_allclose(m_a, m_b, atol=1.0e-13)
    np.testing.assert_allclose(v_a, v_b, atol=1.0e-13)
    np.testing.assert_allclose(loss_a, loss_b, atol=1.0e-12)
    np.testing.assert_allclose(grad_a, grad_b, atol=1.0e-13)
    # Analytical gradient always lies strictly in the 9-DoF double-centered subspace.
    np.testing.assert_allclose(np.sum(grad_a, axis=-1), 0.0, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(grad_a, axis=-2), 0.0, atol=1.0e-14)


def test_assignment_cross_entropy_targets_and_finite_diff_gradient() -> None:
    rng = np.random.default_rng(9003)
    A = rng.normal(0.0, 1.2, size=(4, 4))
    perm_idx = 13
    perm_vec = np.array(S4_PERMS[perm_idx], dtype=np.int32)
    perm_onehot24 = np.zeros(24, dtype=np.float64)
    perm_onehot24[perm_idx] = 1.0
    perm_mat = S4_PERM_MATRICES[perm_idx]

    # All four target representations must produce identical loss and gradient for a pure perm.
    l_idx, g_idx = assignment_cross_entropy_and_grad(A, perm_idx)
    l_vec, g_vec = assignment_cross_entropy_and_grad(A, perm_vec)
    l_p24, g_p24 = assignment_cross_entropy_and_grad(A, perm_onehot24)
    l_mat, g_mat = assignment_cross_entropy_and_grad(A, perm_mat)

    log_p, _ = assignment_perm24_probs(A)
    expected_nll = -float(log_p[perm_idx])
    for loss, grad in ((l_idx, g_idx), (l_vec, g_vec), (l_p24, g_p24), (l_mat, g_mat)):
        assert loss.shape == ()
        assert grad.shape == (4, 4)
        assert math.isclose(float(loss), expected_nll, abs_tol=1.0e-13)
        np.testing.assert_allclose(grad, g_idx, atol=1.0e-14)

    # Central finite-difference check of dL/dA against analytical M - target_marginal for BOTH
    # pure permutation targets and interior doubly-stochastic marginals.
    q_soft = rng.dirichlet(np.ones(24))
    M_soft = np.einsum("k,kir->ir", q_soft, S4_PERM_MATRICES)
    l_q, g_q = assignment_cross_entropy_and_grad(A, q_soft)
    l_m, g_m = assignment_cross_entropy_and_grad(A, M_soft)
    np.testing.assert_allclose(l_q, l_m, atol=1.0e-14)
    np.testing.assert_allclose(g_q, g_m, atol=1.0e-14)
    # Exact cross-entropy -sum_sigma q(sigma) log P(sigma).
    np.testing.assert_allclose(l_q, -float(np.sum(q_soft * log_p)), atol=1.0e-13)

    eps = 1.0e-6
    for target in (perm_idx, M_soft):
        _, g_ana = assignment_cross_entropy_and_grad(A, target)
        g_num = np.zeros((4, 4), dtype=np.float64)
        for i in range(4):
            for r in range(4):
                A_plus = A.copy()
                A_minus = A.copy()
                A_plus[i, r] += eps
                A_minus[i, r] -= eps
                lp_val, _ = assignment_cross_entropy_and_grad(A_plus, target)
                lm_val, _ = assignment_cross_entropy_and_grad(A_minus, target)
                g_num[i, r] = (float(lp_val) - float(lm_val)) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_num, atol=1.0e-8, rtol=1.0e-8)

    # Verify batch_shape == (4,) has zero ambiguity across all 4 target shapes.
    A4 = rng.normal(0.0, 1.0, size=(4, 4, 4))
    idx4 = np.array([0, 5, 12, 23], dtype=np.int32)
    vec4 = np.array([S4_PERMS[i] for i in idx4], dtype=np.int32)
    p24_4 = np.eye(24, dtype=np.float64)[idx4]
    mat4 = S4_PERM_MATRICES[idx4]
    l4_idx, g4_idx = assignment_cross_entropy_and_grad(A4, idx4)
    l4_vec, g4_vec = assignment_cross_entropy_and_grad(A4, vec4)
    l4_p24, g4_p24 = assignment_cross_entropy_and_grad(A4, p24_4)
    l4_mat, g4_mat = assignment_cross_entropy_and_grad(A4, mat4)
    for l4, g4 in ((l4_vec, g4_vec), (l4_p24, g4_p24), (l4_mat, g4_mat)):
        np.testing.assert_allclose(l4, l4_idx, atol=1.0e-14)
        np.testing.assert_allclose(g4, g4_idx, atol=1.0e-14)


def test_assignment_mle_recovers_interior_doubly_stochastic_marginal() -> None:
    # By exponential-family convexity / Birkhoff duality (Report #5 §8.2), minimizing L(A, T)
    # for any strictly positive doubly-stochastic T recovers M(A*) == T uniquely on the 9-DoF space.
    rng = np.random.default_rng(9004)
    q = rng.dirichlet(np.full(24, 2.0))
    T = np.einsum("k,kir->ir", q, S4_PERM_MATRICES)

    A = np.zeros((4, 4), dtype=np.float64)
    for _ in range(300):
        _, grad = assignment_cross_entropy_and_grad(A, T)
        A = A - 2.0 * grad
    M_fit, V_fit = assignment_rank_marginals(A)
    np.testing.assert_allclose(M_fit, T, atol=1.0e-11)
    np.testing.assert_allclose(V_fit, T @ HYDRA_ARENA_UTILITY, atol=1.0e-11)


def test_assignment_validation_errors() -> None:
    A = np.zeros((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="4, 4"):
        assignment_perm24_probs(np.zeros((3, 4)))
    with pytest.raises(ValueError, match=r"0\.\.23"):
        assignment_cross_entropy_and_grad(A, 24)
    with pytest.raises(ValueError, match="bijection"):
        assignment_cross_entropy_and_grad(A, np.array([0, 0, 2, 3], dtype=np.int32))
    with pytest.raises(ValueError, match="doubly stochastic"):
        bad_m = np.full((4, 4), 0.25, dtype=np.float64)
        bad_m[0, 0] = 0.5
        bad_m[0, 1] = 0.0
        assignment_cross_entropy_and_grad(A, bad_m)


def test_regression_assignment_nll_nonnegative_under_extreme_logits() -> None:
    """Regression [P1-4]: NLL stays >= 0.0 (no -1 ULP dip) under extreme +-1e4 logits."""
    rng = np.random.default_rng(9042)
    B = 512
    A_ext = rng.uniform(-1.0e4, 1.0e4, size=(B, 4, 4))
    log_p, _ = assignment_perm24_probs(A_ext)
    best_idx = np.argmax(log_p, axis=-1)
    best_vec = np.asarray([S4_PERMS[int(k)] for k in best_idx], dtype=np.int64)
    best_p24 = np.eye(24, dtype=np.float64)[best_idx]
    best_mat = S4_PERM_MATRICES[best_idx]

    for target in (best_idx, best_vec, best_p24, best_mat):
        loss, grad = assignment_cross_entropy_and_grad(A_ext, target)
        assert loss.shape == (B,)
        assert bool(np.all(np.isfinite(loss)))
        assert bool(np.all(loss >= 0.0))
        assert bool(np.all(np.isfinite(grad)))

    # Single unbatched extreme matrix also returns 0-D ndarray with exact loss >= 0.0.
    loss_1, grad_1 = assignment_cross_entropy_and_grad(A_ext[0], int(best_idx[0]))
    assert isinstance(loss_1, np.ndarray) and loss_1.shape == ()
    assert float(loss_1) >= 0.0
    assert bool(np.all(np.isfinite(grad_1)))


def test_regression_as_vec4_accepts_1d_numpy_array_and_rejects_bad_shapes() -> None:
    """Regression [P2-2]: recover_raw_rank_probs_from_eval_dict accepts 1D np.ndarray."""
    p_raw = np.array([0.30, 0.26, 0.24, 0.20], dtype=np.float64)
    rec = {"rank_rates": p_raw, "aivat_applied": False}
    recovered = recover_raw_rank_probs_from_eval_dict(rec)
    assert recovered is not None
    np.testing.assert_allclose(recovered, p_raw, atol=0.0, rtol=0.0)

    br = decompose_eval_json(rec)
    assert br.raw is not None
    np.testing.assert_allclose(br.raw.rank_probs, p_raw, atol=0.0, rtol=0.0)

    # Also verify raw_rank_rates & rank_counts as np.ndarray, and reject 0D/2D/non-finite arrays.
    rec_explicit = {"raw_rank_rates": p_raw.copy(), "aivat_applied": True}
    np.testing.assert_allclose(recover_raw_rank_probs_from_eval_dict(rec_explicit), p_raw)
    rec_counts = {"rank_counts": np.array([300, 260, 240, 200], dtype=np.int64)}
    np.testing.assert_allclose(recover_raw_rank_probs_from_eval_dict(rec_counts), p_raw)

    assert recover_raw_rank_probs_from_eval_dict({"rank_rates": np.array(0.25)}) is None
    assert recover_raw_rank_probs_from_eval_dict({"rank_rates": np.zeros((4, 2))}) is None
    assert (
        recover_raw_rank_probs_from_eval_dict({"rank_rates": np.array([0.25, 0.25, 0.5])}) is None
    )
    assert (
        recover_raw_rank_probs_from_eval_dict({"rank_rates": np.array([0.25, math.nan, 0.25, 0.5])})
        is None
    )
