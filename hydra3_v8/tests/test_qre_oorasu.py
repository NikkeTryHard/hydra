"""Tests for the 16-profile 4-player Oorasu QRE solver & contraction certificates."""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.qre_oorasu import (  # noqa: E402
    HYDRA_ARENA_CONSTANT_SUM,
    HYDRA_ARENA_UTILITY,
    _resolvent_refine_batch,
    analyze_kingmaking,
    aposteriori_qre_bound,
    compute_contraction_certificate,
    compute_interaction_matrix,
    compute_mixed_diff_matrix,
    compute_unilateral_regret,
    expected_action_payoffs,
    expected_payoffs_and_advantages,
    qre_sigmoid,
    qre_step,
    solve_qre_4p,
    verify_constant_sum_arena,
    weighted_norm,
)


def _brute_force_expected_payoffs(U: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reference explicit 16-profile enumeration for exactness cross-checks."""
    eu = np.zeros(4, dtype=np.float64)
    adv = np.zeros(4, dtype=np.float64)
    for a0, a1, a2, a3 in itertools.product((0, 1), repeat=4):
        actions = (a0, a1, a2, a3)
        w_all = 1.0
        for j, aj in enumerate(actions):
            w_all *= p[j] if aj == 1 else (1.0 - p[j])
        for i in range(4):
            eu[i] += w_all * U[i, a0, a1, a2, a3]

    for i in range(4):
        for opp_bits in itertools.product((0, 1), repeat=3):
            w_opp = 1.0
            a_push = [0, 0, 0, 0]
            a_fold = [0, 0, 0, 0]
            a_push[i] = 1
            a_fold[i] = 0
            pos = 0
            for j in range(4):
                if j == i:
                    continue
                bit = opp_bits[pos]
                pos += 1
                a_push[j] = bit
                a_fold[j] = bit
                w_opp *= p[j] if bit == 1 else (1.0 - p[j])
            adv[i] += w_opp * (
                U[i, a_push[0], a_push[1], a_push[2], a_push[3]]
                - U[i, a_fold[0], a_fold[1], a_fold[2], a_fold[3]]
            )
    return eu, adv


def test_sigmoid_lipschitz_quarter_and_stability() -> None:
    rng = np.random.default_rng(7901)
    x = rng.normal(0.0, 4.0, size=5000)
    y = rng.normal(0.0, 4.0, size=5000)
    sx = qre_sigmoid(x)
    sy = qre_sigmoid(y)
    assert np.all((sx > 0.0) & (sx < 1.0))
    assert np.all(np.abs(sx - sy) <= 0.25 * np.abs(x - y) + 1.0e-15)

    # Extreme logits must never overflow or produce warnings/NaNs.
    extreme = np.array([-1.0e9, -1000.0, -50.0, 0.0, 50.0, 1000.0, 1.0e9], dtype=np.float64)
    se = qre_sigmoid(extreme)
    assert np.all(np.isfinite(se))
    assert se[0] == 0.0
    assert se[3] == 0.5
    assert se[-1] == 1.0


def test_expected_payoffs_matches_bruteforce_16_profiles() -> None:
    rng = np.random.default_rng(7902)
    for _ in range(25):
        U = rng.normal(0.0, 2.0, size=(4, 2, 2, 2, 2))
        p = rng.uniform(0.0, 1.0, size=4)
        eu_ref, adv_ref = _brute_force_expected_payoffs(U, p)
        eu, adv = expected_payoffs_and_advantages(U, p)
        eu_fold, eu_push = expected_action_payoffs(U, p)
        np.testing.assert_allclose(eu, eu_ref, rtol=1.0e-13, atol=1.0e-13)
        np.testing.assert_allclose(adv, adv_ref, rtol=1.0e-13, atol=1.0e-13)
        np.testing.assert_allclose(eu_push - eu_fold, adv, rtol=1.0e-13, atol=1.0e-13)
        np.testing.assert_allclose(
            (1.0 - p) * eu_fold + p * eu_push, eu, rtol=1.0e-13, atol=1.0e-13
        )


def test_thm79_mixed_diff_lipschitz_bound_500_random_games() -> None:
    """Test 1: Exact numerical verification of Thm 79 across 500 random 4-player games."""
    rng = np.random.default_rng(7903)
    B = 500
    U = rng.normal(0.0, 1.5, size=(B, 4, 2, 2, 2, 2))
    inv_tau = rng.uniform(0.2, 5.0, size=(B, 4))
    log_prior = rng.normal(0.0, 1.0, size=(B, 4))
    p = rng.uniform(0.0, 1.0, size=(B, 4))
    q = rng.uniform(0.0, 1.0, size=(B, 4))

    C = compute_mixed_diff_matrix(U)
    M = compute_interaction_matrix(U, inv_tau)
    assert C.shape == (B, 4, 4)
    assert M.shape == (B, 4, 4)
    np.testing.assert_array_equal(np.diagonal(M, axis1=1, axis2=2), 0.0)
    assert np.all(M >= 0.0)

    _, adv_p = expected_payoffs_and_advantages(U, p)
    _, adv_q = expected_payoffs_and_advantages(U, q)
    dp = np.abs(p - q)
    adv_bound = np.einsum("bij,bj->bi", C, dp)
    assert np.all(np.abs(adv_p - adv_q) <= adv_bound + 1.0e-12)

    Fp = qre_step(U, p, inv_tau=inv_tau, log_prior_odds=log_prior)
    Fq = qre_step(U, q, inv_tau=inv_tau, log_prior_odds=log_prior)
    assert np.all((Fp >= 0.0) & (Fp <= 1.0))
    f_bound = np.einsum("bij,bj->bi", M, dp)
    # Zero violations of |F_i(p) - F_i(q)| <= sum_j M_{ij} |p_j - q_j| across all 500 x 4 entries.
    assert np.all(np.abs(Fp - Fq) <= f_bound + 1.0e-13)


def test_thm80_contraction_certificate_uniqueness_and_aposteriori_bound() -> None:
    """Test 2: Thm 80 certificate, 5-seed uniqueness (< 1e-12), and exact per-iter error bound."""
    rng = np.random.default_rng(8001)
    # Construct a genuinely interactive but contractive 4-player game (0.3 < c < 0.85).
    U = rng.normal(0.0, 0.35, size=(4, 2, 2, 2, 2))
    inv_tau = np.array([1.4, 1.2, 1.5, 1.3], dtype=np.float64)
    log_prior = np.array([0.2, -0.3, 0.1, -0.15], dtype=np.float64)

    M = compute_interaction_matrix(U, inv_tau)
    c, w, certified = compute_contraction_certificate(M)
    assert bool(certified)
    assert 0.0 < float(c) < 1.0
    assert np.all(w > 0.0)
    np.testing.assert_allclose(float(w.sum()), 1.0, rtol=1.0e-14, atol=1.0e-14)
    # Collatz-Wielandt certificate M w <= c w holds without underestimate.
    assert np.all(M @ w <= float(c) * w)

    # 5 completely different random initializations must all converge to the same unique p*.
    inits = rng.uniform(0.0, 1.0, size=(5, 4))
    inits[0] = np.array([0.0, 0.0, 0.0, 0.0])
    inits[1] = np.array([1.0, 1.0, 1.0, 1.0])
    sols = [
        solve_qre_4p(
            U, inv_tau=inv_tau, log_prior_odds=log_prior, p0=p0, max_iters=128, tol=1.0e-14
        )
        for p0 in inits
    ]
    p_star = sols[0].p_eq
    for res in sols:
        assert bool(res.certified)
        assert bool(res.converged)
        assert float(res.residual_inf) <= 1.0e-14
        assert float(np.max(np.abs(res.p_eq - p_star))) < 1.0e-12

    # Check exact Thm 80 a posteriori bound at EVERY Picard iteration k = 0..20 from a far start.
    p_k = np.array([0.05, 0.95, 0.1, 0.9], dtype=np.float64)
    init_err_w = float(weighted_norm(p_k - p_star, w))
    for k in range(21):
        F_pk = qre_step(U, p_k, inv_tau=inv_tau, log_prior_odds=log_prior)
        true_err_w = float(weighted_norm(p_k - p_star, w))
        apost_k = float(aposteriori_qre_bound(p_k, F_pk, w, c))
        # Exact Thm 80c a posteriori bound and Thm 80b geometric rate.
        assert true_err_w <= apost_k + 1.0e-14
        assert true_err_w <= (float(c) ** k) * init_err_w + 1.0e-13
        p_k = F_pk


def test_thm80_kingmaking_one_directional_corollary_and_detector() -> None:
    """Test 3: One-directional kingmaking game (indifferent j flips Hero, strictly triangular M)."""
    # Seat 3 (4th place kingmaker) is strictly indifferent (U_3 = 0 identically -> |A_3| = 0),
    # while seat 3's push/fold has huge one-directional swing on Hero (seat 0) that flips
    # Hero's optimal action (A_0(a_3=1) = +6.0 > 0, A_0(a_3=0) = -4.0 < 0).
    # Seats 1 and 2 have fixed non-interactive preferences, so M is strictly triangular with
    # M[0, 3] = 0.25 * inv_tau_0 * 10.0 = 5.0 >= 1 (unweighted L_inf FAILS, yet rho(M) = 0!).
    U = np.zeros((4, 2, 2, 2, 2), dtype=np.float64)
    for a0, a1, a2, a3 in itertools.product((0, 1), repeat=4):
        # Hero (seat 0): if seat 3 pushes (a3=1), push pays +6.0 vs fold 0.0;
        # if seat 3 folds (a3=0), push pays -4.0 vs fold 0.0.
        if a0 == 1:
            U[0, a0, a1, a2, a3] = 6.0 if a3 == 1 else -4.0
        else:
            U[0, a0, a1, a2, a3] = 0.0
        # Seats 1 and 2 have mild independent payoffs (no cross-player mixed differences).
        U[1, a0, a1, a2, a3] = 0.4 if a1 == 1 else 0.0
        U[2, a0, a1, a2, a3] = -0.3 if a2 == 1 else 0.0
        # Seat 3 (kingmaker): constant utility -> exact indifference (A_3 == 0).
        U[3, a0, a1, a2, a3] = 0.2

    inv_tau = np.array([2.0, 1.0, 1.0, 1.0], dtype=np.float64)
    M = compute_interaction_matrix(U, inv_tau)

    # Confirm unweighted L_inf fails (M[0, 3] = 5.0 >= 1.0), while M is strictly triangular (rho = 0).
    assert float(M[0, 3]) == pytest.approx(5.0)
    assert float(np.sum(M[0, :])) >= 1.0
    np.testing.assert_array_equal(M[3, :], 0.0)
    assert float(np.max(np.abs(np.linalg.eigvals(M)))) == pytest.approx(0.0, abs=1.0e-14)

    # Contraction certificate still certifies strict contraction & unique QRE!
    res = solve_qre_4p(U, inv_tau=inv_tau, p0=np.array([0.05, 0.95, 0.95, 0.05]))
    assert bool(res.certified)
    assert bool(res.converged)
    assert float(res.c_modulus) < 1.0e-3
    assert np.all(M @ res.weights <= float(res.c_modulus) * res.weights)
    assert float(res.residual_inf) <= 1.0e-12
    assert float(res.aposteriori_bound) <= 1.0e-11
    # Exact analytical QRE: p_3 = sigmoid(0) = 0.5 -> A_0 = 0.5*(6) + 0.5*(-4) = +1.0 -> p_0 = sig(2).
    assert float(res.p_eq[3]) == pytest.approx(0.5, abs=1.0e-13)
    assert float(res.hero_push_adv) == pytest.approx(1.0, abs=1.0e-13)
    assert float(res.p_eq[0]) == pytest.approx(float(qre_sigmoid(2.0)), abs=1.0e-13)

    # Kingmaking detector catches seat 3's indifference, large K_{3->H}^eps, and Hero action flip.
    km = analyze_kingmaking(U, inv_tau=inv_tau, eps=1.0e-3, base_result=res)
    assert bool(km.certified)
    assert bool(km.opp_indifferent[2])  # index 2 == seat 3
    assert float(km.opp_advantage[2]) == pytest.approx(0.0, abs=1.0e-14)
    assert float(km.kingmaking_width[2]) > 5.0
    assert bool(km.hero_action_flips_kingmaking[2])
    assert bool(km.one_directional[2])
    assert bool(km.any_hero_flip)
    # Seats 1 and 2 have zero kingmaking width on Hero.
    assert float(km.kingmaking_width[0]) == pytest.approx(0.0, abs=1.0e-14)
    assert float(km.kingmaking_width[1]) == pytest.approx(0.0, abs=1.0e-14)


def test_opponent_rationality_sensitivity_detects_hero_flip() -> None:
    """Sweeping opponent inv_tau across [0.5x, 1.0x, 2.0x] detects a Hero optimal-action flip."""
    # Seat 1 has positive advantage A_1 = +1.0, so p_1(scale) = sigmoid(scale * inv_tau_1 * 1.0).
    # At scale=0.5 (inv_tau_1=1.0 -> 0.5): p_1 = sigmoid(0.5) = 0.6225.
    # At scale=2.0 (inv_tau_1=1.0 -> 2.0): p_1 = sigmoid(2.0) = 0.8808.
    # Hero wants to push iff p_1 > 0.75: A_0(p_1) = 4 * (p_1 - 0.75).
    U = np.zeros((4, 2, 2, 2, 2), dtype=np.float64)
    for a0, a1, a2, a3 in itertools.product((0, 1), repeat=4):
        U[0, a0, a1, a2, a3] = (1.0 if a1 == 1 else -3.0) if a0 == 1 else 0.0
        U[1, a0, a1, a2, a3] = 1.0 if a1 == 1 else 0.0

    km = analyze_kingmaking(U, inv_tau=1.0, eps=1.0e-3)
    assert bool(km.rationality_hero_flips[0])  # index 0 == seat 1
    assert float(km.rationality_hero_adv[0, 0]) < 0.0  # 0.5x -> fold
    assert float(km.rationality_hero_adv[0, 2]) > 0.0  # 2.0x -> push
    assert bool(km.any_hero_flip)


def test_non_contractive_cyclic_4p_matching_pennies() -> None:
    """Test 4: Non-contractive cyclic 4-player game (c > 1): uncertified, zero NaN/Inf, clean output."""
    # 4-player directed matching-pennies cycle:
    #   seat 0 wants to match seat 1; seat 1 wants to match seat 2;
    #   seat 2 wants to match seat 3; seat 3 wants to MISMATCH seat 0 (negative feedback loop!).
    # Mixed second difference C_{i, (i+1)%4} = 4.0; at inv_tau = 4.0, M is a 4-cycle with
    # entries 0.25 * 4.0 * 4.0 = 4.0 -> spectral radius rho(M) = 4.0 >> 1 (Hopf-unstable Picard).
    U = np.zeros((4, 2, 2, 2, 2), dtype=np.float64)
    for a0, a1, a2, a3 in itertools.product((0, 1), repeat=4):
        actions = (a0, a1, a2, a3)
        for i in range(3):
            U[i, a0, a1, a2, a3] = 1.0 if actions[i] == actions[i + 1] else -1.0
        U[3, a0, a1, a2, a3] = 1.0 if actions[3] != actions[0] else -1.0

    inv_tau = np.full(4, 4.0, dtype=np.float64)
    M = compute_interaction_matrix(U, inv_tau)
    c, w, certified = compute_contraction_certificate(M)
    assert not bool(certified)
    assert float(c) >= 4.0 - 1.0e-12
    assert np.all(np.isfinite(w)) and np.all(w > 0.0)
    assert np.all(M @ w <= float(c) * w)

    # Start away from the symmetric equilibrium (0.5, 0.5, 0.5, 0.5) to exercise damping fallback.
    res = solve_qre_4p(
        U,
        inv_tau=inv_tau,
        p0=np.array([0.85, 0.20, 0.75, 0.30], dtype=np.float64),
        max_iters=64,
    )
    assert not bool(res.certified)
    assert float(res.c_modulus) > 1.0
    assert np.all(np.isfinite(res.p_eq))
    assert np.all((res.p_eq >= 0.0) & (res.p_eq <= 1.0))
    assert np.isfinite(res.residual_inf) and float(res.residual_inf) >= 0.0
    assert np.isfinite(res.residual_w) and float(res.residual_w) >= 0.0
    assert np.isfinite(res.c_modulus)
    assert np.all(np.isfinite(res.weights)) and np.all(res.weights > 0.0)
    assert np.isfinite(res.hero_push_adv)
    assert np.isfinite(res.hero_eu_push)
    assert np.isfinite(res.hero_eu_fold)
    assert np.all(np.isfinite(res.unilateral_regret)) and np.all(res.unilateral_regret >= 0.0)
    # When uncertified, aposteriori_bound explicitly reports +inf (no false guarantee).
    assert np.isinf(res.aposteriori_bound)

    # Verify standalone §16 unilateral regret helper matches result.
    regret_direct = compute_unilateral_regret(U, res.p_eq)
    np.testing.assert_allclose(regret_direct, res.unilateral_regret, rtol=1.0e-13, atol=1.0e-13)


def test_zero_matrix_and_constant_sum_arena() -> None:
    """Zero interaction gives exact c = 0.0; Arena rank distributions preserve constant sum 0.4."""
    M_zero = np.zeros((4, 4), dtype=np.float64)
    c, w, cert = compute_contraction_certificate(M_zero)
    assert float(c) == 0.0
    assert bool(cert)
    np.testing.assert_allclose(w, np.full(4, 0.25))

    # Build 16-profile expected Arena payoffs from random distributions over all 24 rank perms S_4.
    rng = np.random.default_rng(8005)
    perms = list(itertools.permutations(range(4)))
    perm_payoffs = np.array([[HYDRA_ARENA_UTILITY[r] for r in perm] for perm in perms])  # (24, 4)

    B = 16
    U_arena = np.empty((B, 4, 2, 2, 2, 2), dtype=np.float64)
    for b in range(B):
        weights = rng.dirichlet(np.ones(24), size=16)  # (16, 24)
        exp_u = weights @ perm_payoffs  # (16, 4)
        U_arena[b] = exp_u.T.reshape(4, 2, 2, 2, 2)

    chk = verify_constant_sum_arena(U_arena)
    assert np.all(chk.is_constant_sum)
    assert np.all(chk.matches_expected_sum)
    np.testing.assert_allclose(chk.mean_sum, HYDRA_ARENA_CONSTANT_SUM, atol=1.0e-12)
    np.testing.assert_allclose(chk.max_abs_sum, HYDRA_ARENA_CONSTANT_SUM, atol=1.0e-12)
    assert float(np.max(chk.max_abs_dev_expected)) < 1.0e-12

    # Centered zero-sum shift has max |sum_i U_i(a)| == 0.
    chk_zero = verify_constant_sum_arena(U_arena[0] - 0.1, expected_sum=0.0)
    assert bool(chk_zero.is_constant_sum)
    assert bool(chk_zero.matches_expected_sum)
    assert float(chk_zero.max_abs_sum) < 1.0e-12


def test_batched_throughput_1024_oorasu_roots_under_50ms() -> None:
    """Test 5: B = 1024 Oorasu roots solve in < 50 ms (< 50 us/root) in pure NumPy."""
    rng = np.random.default_rng(8006)
    B = 1024
    # Realistic Oorasu payoff scale (~Arena utility differences in [-1.2, 1.0]).
    U = rng.normal(0.0, 0.25, size=(B, 4, 2, 2, 2, 2))
    inv_tau = rng.uniform(0.8, 2.0, size=(B, 4))
    log_prior = rng.normal(0.0, 0.5, size=(B, 4))

    # Warm up NumPy / BLAS dispatch once.
    warm = solve_qre_4p(U[:16], inv_tau=inv_tau[:16], log_prior_odds=log_prior[:16])
    assert warm.p_eq.shape == (16, 4)

    t0 = time.perf_counter()
    res = solve_qre_4p(U, inv_tau=inv_tau, log_prior_odds=log_prior)
    elapsed_ms = (time.perf_counter() - t0) * 1.0e3

    assert res.p_eq.shape == (B, 4)
    assert np.all(np.isfinite(res.p_eq))
    assert np.all(np.isfinite(res.residual_inf))
    # All certified roots must have finite, valid a posteriori bounds and full convergence.
    assert bool(np.any(res.certified))
    assert np.all(res.converged[res.certified])
    assert np.all(np.isfinite(res.aposteriori_bound[res.certified]))
    assert elapsed_ms < 50.0, f"Batched B={B} solve took {elapsed_ms:.2f} ms (budget < 50 ms)"


def test_contraction_certificate_reducible_cyclic_and_boundary_matrices() -> None:
    """Stress-test certificate on reducible close-block, cyclic, huge kingmaking, and rho=1."""
    # 1. Two reducible 2x2 blocks with close spectral radii (0.95 vs 0.96) + huge coupling 100.
    M_close = np.array(
        [
            [0.0, 0.95, 100.0, 0.0],
            [0.95, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.96],
            [0.0, 0.0, 0.96, 0.0],
        ],
        dtype=np.float64,
    )
    c, w, cert = compute_contraction_certificate(M_close)
    assert bool(cert)
    assert 0.96 <= float(c) < 1.0
    assert np.all(w > 0.0) and np.all(M_close @ w <= float(c) * w)

    # 2. Asymmetric 4-cycle with row sum 10.0 >> 1 yet spectral radius sqrt(10 * 0.081) = 0.9 < 1.
    M_cycle = np.array(
        [
            [0.0, 10.0, 0.0, 0.0],
            [0.0, 0.0, 0.081, 0.0],
            [0.0, 0.0, 0.0, 10.0],
            [0.081, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    c2, w2, cert2 = compute_contraction_certificate(M_cycle)
    assert bool(cert2)
    assert 0.9 - 1.0e-12 <= float(c2) < 0.91
    assert np.all(M_cycle @ w2 <= float(c2) * w2)

    # 3. Lean thm80_kingmaking_one_directional_corollary: K = 1e6, 3x3 subblock rho = 0.8.
    M_km = np.array(
        [
            [0.0, 0.4, 0.4, 1.0e6],
            [0.4, 0.0, 0.4, 1.0e6],
            [0.4, 0.4, 0.0, 1.0e6],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    c3, w3, cert3 = compute_contraction_certificate(M_km)
    assert bool(cert3)
    assert 0.8 <= float(c3) < 1.0
    assert np.all(w3 > 0.0) and np.all(M_km @ w3 <= float(c3) * w3)

    # 4. Exact boundary rho = 1.0 must NOT be certified.
    M_bdy = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    c4, w4, cert4 = compute_contraction_certificate(M_bdy)
    assert not bool(cert4)
    assert float(c4) >= 1.0
    assert np.all(M_bdy @ w4 <= float(c4) * w4)


def test_kingmaking_exact_report4_section13_and_batched_parity() -> None:
    """Verify exact closed-form K_{j->H}^eps against Report #4 §13 and batched/unbatched parity."""
    # Report #4 §13 table: seat 1 gets 0.601 (push) vs 0.600 (fold) => |A_1| = 0.001,
    # while Hero gets +0.350 (seat 1 pushes) vs -0.150 (seat 1 folds) regardless of Hero's action.
    U = np.zeros((4, 2, 2, 2, 2), dtype=np.float64)
    for a0, a1, a2, a3 in itertools.product((0, 1), repeat=4):
        U[0, a0, a1, a2, a3] = 0.350 if a1 == 1 else -0.150
        U[1, a0, a1, a2, a3] = 0.601 if a1 == 1 else 0.600

    km_full = analyze_kingmaking(U, inv_tau=1.0, eps=1.0e-3)
    assert bool(km_full.opp_indifferent[0])
    assert float(km_full.kingmaking_width[0]) == pytest.approx(0.500, abs=1.0e-12)
    np.testing.assert_allclose(km_full.opp_near_opt_bounds[0], [0.0, 1.0], atol=1.0e-12)

    # Half-epsilon shrinks S_1(eps) to [0.5, 1.0], cutting K_{1->H}^eps cleanly in half to 0.250.
    km_half = analyze_kingmaking(U, inv_tau=1.0, eps=5.0e-4)
    assert not bool(km_half.opp_indifferent[0])
    assert float(km_half.kingmaking_width[0]) == pytest.approx(0.250, abs=1.0e-12)
    np.testing.assert_allclose(km_half.opp_near_opt_bounds[0], [0.5, 1.0], atol=1.0e-12)

    # Zero epsilon pins S_1(0) = {1.0}, so width is 0.
    km_zero = analyze_kingmaking(U, inv_tau=1.0, eps=0.0)
    assert float(km_zero.kingmaking_width[0]) == pytest.approx(0.0, abs=1.0e-14)

    # Batched vs unbatched parity on random games.
    rng = np.random.default_rng(8011)
    U_batch = rng.normal(0.0, 0.3, size=(8, 4, 2, 2, 2, 2))
    inv_batch = rng.uniform(0.5, 2.0, size=(8, 4))
    km_b = analyze_kingmaking(U_batch, inv_tau=inv_batch, eps=0.05)
    assert km_b.kingmaking_width.shape == (8, 3)
    assert km_b.rationality_hero_adv.shape == (8, 3, 3)
    for b in range(8):
        km_1 = analyze_kingmaking(U_batch[b], inv_tau=inv_batch[b], eps=0.05)
        np.testing.assert_allclose(km_b.kingmaking_width[b], km_1.kingmaking_width, atol=1.0e-13)
        np.testing.assert_allclose(
            km_b.rationality_hero_adv[b], km_1.rationality_hero_adv, atol=1.0e-13
        )
        np.testing.assert_array_equal(km_b.one_directional[b], km_1.one_directional)


def test_empty_batch_and_input_validation() -> None:
    """Empty batches return clean empty arrays; invalid inputs raise ValueError."""
    U_empty = np.empty((0, 4, 2, 2, 2, 2), dtype=np.float64)
    res_e = solve_qre_4p(U_empty)
    assert res_e.p_eq.shape == (0, 4)
    assert res_e.certified.shape == (0,)
    km_e = analyze_kingmaking(U_empty)
    assert km_e.kingmaking_width.shape == (0, 3)
    chk_e = verify_constant_sum_arena(U_empty)
    assert chk_e.is_constant_sum.shape == (0,)

    U_ok = np.zeros((4, 2, 2, 2, 2), dtype=np.float64)
    with pytest.raises(ValueError, match="strictly positive"):
        solve_qre_4p(U_ok, inv_tau=0.0)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_interaction_matrix(U_ok, inv_tau=-1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        compute_contraction_certificate(np.array([[0.0, -0.1], [0.1, 0.0]]))
    with pytest.raises(ValueError, match="strictly positive"):
        weighted_norm(np.ones(4), np.array([1.0, 0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="\\[0, 1\\]"):
        expected_payoffs_and_advantages(U_ok, np.array([1.2, 0.5, 0.5, 0.5]))
    U_nan = U_ok.copy()
    U_nan[0, 0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        solve_qre_4p(U_nan)


def test_regression_reducible_zero_block_high_power_iters_no_underflow() -> None:
    """Regression [P1-2a]: isolated zero block with high power_iters must not underflow to NaN."""
    M_red = np.array(
        [
            [0.0, 0.9, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    for iters in (700, 2000):
        c, w, cert = compute_contraction_certificate(M_red, power_iters=iters)
        assert bool(cert)
        assert np.isfinite(c)
        assert 0.9 - 1.0e-12 <= float(c) < 1.0
        assert np.all(np.isfinite(w)) and np.all(w > 0.0)
        np.testing.assert_allclose(float(w.sum()), 1.0, atol=1.0e-14)
        assert np.all(M_red @ w <= float(c) * w)

    # Direct check that _resolvent_refine_batch replaces an invalid NaN / zero-weight seed.
    w_bad = np.array([[0.5, 0.5, 0.0, 0.0]], dtype=np.float64)
    c_bad = np.array([np.nan], dtype=np.float64)
    w_ref, c_ref = _resolvent_refine_batch(M_red[None, :, :], w_bad, c_bad)
    assert np.isfinite(c_ref[0]) and 0.9 - 1.0e-12 <= float(c_ref[0]) < 1.0
    assert np.all(np.isfinite(w_ref[0])) and np.all(w_ref[0] > 0.0)
    assert np.all(M_red @ w_ref[0] <= float(c_ref[0]) * w_ref[0] + 1.0e-15)


def test_regression_aposteriori_qre_bound_rejects_negative_modulus() -> None:
    """Regression [P1-2b]: aposteriori_qre_bound rejects negative (and NaN) contraction modulus."""
    p = np.full(4, 0.5, dtype=np.float64)
    fp = np.array([0.55, 0.45, 0.5, 0.5], dtype=np.float64)
    w = np.full(4, 0.25, dtype=np.float64)

    with pytest.raises(ValueError, match="Contraction modulus c must be >= 0"):
        aposteriori_qre_bound(p, fp, w, -0.1)
    with pytest.raises(ValueError, match="Contraction modulus c must be >= 0"):
        aposteriori_qre_bound(p[None, :], fp[None, :], w[None, :], np.array([-1.0e-9]))
    with pytest.raises(ValueError, match="Contraction modulus c must be >= 0"):
        aposteriori_qre_bound(p, fp, w, np.nan)

    # Non-negative boundary c = 0.0 and c >= 1.0 remain valid.
    np.testing.assert_allclose(
        aposteriori_qre_bound(p, fp, w, 0.0), weighted_norm(fp - p, w), atol=1.0e-15
    )
    assert np.isinf(aposteriori_qre_bound(p, fp, w, 1.0))
    assert np.isinf(aposteriori_qre_bound(p, fp, w, np.inf))


def test_regression_solve_qre_4p_no_overdamping_on_tight_certified_contraction() -> None:
    """Regression [P2-4]: certified contraction with 0.99 <= c < 1.0 stays undamped at alpha=1."""
    # Two-seat coordination subgame: C_{01} = C_{10} = 4 * 0.995 = 3.98, inv_tau = 1.0
    # => M_{01} = M_{10} = 0.995 => exact contraction modulus c = 0.995 in [0.99, 1.0).
    a_val = 0.995
    U = np.zeros((4, 2, 2, 2, 2), dtype=np.float64)
    for a0, a1, a2, a3 in itertools.product((0, 1), repeat=4):
        payoff = a_val if a0 == a1 else -a_val
        U[0, a0, a1, a2, a3] = payoff
        U[1, a0, a1, a2, a3] = payoff

    p0 = np.array([0.501, 0.501, 0.5, 0.5], dtype=np.float64)
    n_steps = 64
    res = solve_qre_4p(U, inv_tau=1.0, p0=p0, max_iters=n_steps, tol=1.0e-15)
    assert bool(res.certified)
    assert 0.99 < float(res.c_modulus) < 1.0

    # Compare against exact undamped Picard iteration F^{n_steps}(p0).
    p_picard = p0.copy()
    for _ in range(n_steps):
        p_picard = qre_step(U, p_picard, inv_tau=1.0)
    fp_picard = qre_step(U, p_picard, inv_tau=1.0)
    res_w_picard = float(weighted_norm(fp_picard - p_picard, res.weights))

    np.testing.assert_allclose(res.p_eq, p_picard, atol=1.0e-14, rtol=0.0)
    assert float(res.residual_w) <= res_w_picard + 1.0e-14
    init_res_w = float(weighted_norm(qre_step(U, p0, inv_tau=1.0) - p0, res.weights))
    assert float(res.residual_w) <= (float(res.c_modulus) ** n_steps) * init_res_w + 1.0e-14
