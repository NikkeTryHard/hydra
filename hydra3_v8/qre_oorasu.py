"""16-Profile 4-Player Oorasu QRE Solver, Contraction Certificate & Kingmaking Detector.

Pure NumPy vectorized implementation of Hydra3 v8 Deep Report #4 Part IV (§12-§16),
backed 1:1 by the machine-verified Lean 4 proofs in
`experiments/lean/HydraProofs/V8MultiplayerQreContract.lean`:

  - `sigmoid_lipschitz_quarter`: exact global 1/4-Lipschitz logistic sigmoid.
  - `thm79_qre_mixed_diff_lipschitz_bound`: exact mixed second-difference
    interaction matrix `M_{ij} = 0.25 * inv_tau_i * C_{ij}` (`M_{ii} = 0`)
    bounding `|F_i(p) - F_i(q)| <= sum_j M_{ij} |p_j - q_j|`.
  - `thm80_weighted_norm_contraction_unique_qre_and_aposteriori_bound`:
    strictly positive weight certificate `w > 0`, `M w <= c w` (`c < 1`) giving
    unique interior QRE `p*`, geometric Picard convergence, and exact a posteriori
    error bound `||p - p*||_w <= ||F(p) - p||_w / (1 - c)`.
  - `thm80_kingmaking_one_directional_corollary`: one-directional kingmaking
    admits certified strict contraction even when unweighted L_inf fails, paired
    with exact kingmaking width `K_{j->H}^eps` and opponent rationality sweeps.
  - `hydra_arena_utility_constant_sum_4p`: constant-sum verification for Hydra's
    4-player Arena utility `u = (1.0, 0.6, 0.0, -1.2)` (sum `0.4 = 2/5`).

Tensor conventions:
  - Payoff tensor `U` has shape `(4, 2, 2, 2, 2)` (single game) or
    `(B, 4, 2, 2, 2, 2)` (batched), indexed `U[..., i, a0, a1, a2, a3]` with
    seat `0` = Hero, seats `1, 2, 3` = opponents, and action `0` = fold/safe,
    `1` = push/attack.
  - Strategy vector `p` has shape `(4,)` or `(B, 4)` in `[0, 1]^4`, where `p[..., i]`
    is seat `i`'s probability of action `1` (push/attack).
  - Rationality `inv_tau = 1 / tau > 0` matches Lean's `1 / tau_i` scaling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

NUM_PLAYERS: int = 4
NUM_ACTIONS: int = 2
NUM_PROFILES: int = 16
HYDRA_ARENA_UTILITY: np.ndarray = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64)
HYDRA_ARENA_CONSTANT_SUM: float = 0.4

_FLIP_SIGN_TOL: float = 1.0e-12
_ONE_DIR_TOL: float = 1.0e-12
_WELL_COND_MIN_W: float = 1.0e-10


@dataclass(frozen=True, slots=True)
class QreSolveResult:
    """Structured output bundle for the 4-player 16-profile QRE fixed-point solver."""

    p_eq: np.ndarray
    residual_inf: np.ndarray
    residual_w: np.ndarray
    aposteriori_bound: np.ndarray
    c_modulus: np.ndarray
    weights: np.ndarray
    certified: np.ndarray
    hero_push_adv: np.ndarray
    hero_eu_push: np.ndarray
    hero_eu_fold: np.ndarray
    converged: np.ndarray
    unilateral_regret: np.ndarray
    iters: np.ndarray


@dataclass(frozen=True, slots=True)
class KingmakingAnalysis:
    """Kingmaking width, one-directional stability, and opponent rationality sensitivity."""

    kingmaking_width: np.ndarray
    kingmaking_adv_swing: np.ndarray
    kingmaking_pure_width: np.ndarray
    opp_indifferent: np.ndarray
    opp_advantage: np.ndarray
    opp_near_opt_bounds: np.ndarray
    hero_action_flips_kingmaking: np.ndarray
    one_directional: np.ndarray
    rationality_scales: tuple[float, ...]
    rationality_hero_adv: np.ndarray
    rationality_hero_flips: np.ndarray
    c_modulus: np.ndarray
    certified: np.ndarray
    max_kingmaking_width: np.ndarray
    any_hero_flip: np.ndarray


@dataclass(frozen=True, slots=True)
class ConstantSumCheckResult:
    """Diagnostic result for the 4-player constant-sum Arena utility invariant."""

    max_abs_sum: np.ndarray
    max_abs_dev_expected: np.ndarray
    mean_sum: np.ndarray
    max_spread: np.ndarray
    is_constant_sum: np.ndarray
    matches_expected_sum: np.ndarray


def qre_sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Numerically stable logistic sigmoid `1 / (1 + exp(-x))` for arbitrarily large logits."""
    x_arr = np.asarray(x, dtype=np.float64)
    # Using exp(-|x|) keeps the exponent <= 0 everywhere, preventing overflow warnings.
    z = np.exp(-np.abs(x_arr))
    return np.where(x_arr >= 0.0, 1.0, z) / (1.0 + z)


def _sq(arr: np.ndarray, unbatched: bool) -> np.ndarray:
    return np.asarray(arr[0], dtype=arr.dtype) if unbatched else arr


def _normalize_payoffs(U: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(U, dtype=np.float64)
    if arr.ndim == 5 and arr.shape == (4, 2, 2, 2, 2):
        unbatched = True
        out = arr[None, ...]
    elif arr.ndim == 6 and arr.shape[1:] == (4, 2, 2, 2, 2):
        unbatched = False
        out = arr
    else:
        raise ValueError(f"Expected U shape (4, 2, 2, 2, 2) or (B, 4, 2, 2, 2, 2), got {arr.shape}")
    if not bool(np.all(np.isfinite(out))):
        raise ValueError("Payoff tensor U contains non-finite values")
    return out, unbatched


def _normalize_seat_vec(
    val: np.ndarray | float | None,
    *,
    name: str,
    default: float | None = None,
    strictly_positive: bool = False,
    unit_interval: bool = False,
) -> tuple[np.ndarray, bool]:
    if val is None:
        if default is None:
            raise ValueError(f"{name} must not be None")
        return np.full((1, 4), float(default), dtype=np.float64), True
    arr = np.asarray(val, dtype=np.float64)
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{name} contains non-finite values")
    if strictly_positive and not bool(np.all(arr > 0.0)):
        raise ValueError(f"{name} must be strictly positive (> 0)")
    if unit_interval and not bool(np.all((arr >= 0.0) & (arr <= 1.0))):
        raise ValueError(f"{name} must lie in [0, 1]")
    if arr.ndim == 0:
        return np.full((1, 4), float(arr), dtype=np.float64), True
    if arr.ndim == 1 and arr.shape == (4,):
        return arr[None, :], True
    if arr.ndim == 2 and arr.shape[1] == 4:
        return arr, False
    raise ValueError(f"Expected {name} scalar, shape (4,), or shape (B, 4), got {arr.shape}")


def _broadcast_batch(
    U_b: np.ndarray,
    u_unbatched: bool,
    *vecs: tuple[np.ndarray, bool],
) -> tuple[int, bool, np.ndarray, list[np.ndarray]]:
    unbatched = u_unbatched and all(flag for _, flag in vecs)
    sizes = [U_b.shape[0], *(v.shape[0] for v, _ in vecs)]
    non_unit = {s for s in sizes if s != 1}
    if len(non_unit) > 1:
        raise ValueError(f"Incompatible batch sizes across inputs: {sizes}")
    batch_size = 0 if 0 in sizes else (next(iter(non_unit)) if non_unit else 1)

    U_out = np.broadcast_to(U_b, (batch_size, 4, 2, 2, 2, 2)) if U_b.shape[0] != batch_size else U_b
    vecs_out = [
        np.broadcast_to(v, (batch_size, 4)) if v.shape[0] != batch_size else v for v, _ in vecs
    ]
    return batch_size, unbatched, U_out, vecs_out


def _extract_action_tables(U_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract contiguous `(B, 4, 8)` fold (`a_i=0`) and push (`a_i=1`) opponent payoff tables."""
    batch_size = U_b.shape[0]
    u_fold = np.empty((batch_size, 4, 8), dtype=np.float64)
    u_push = np.empty((batch_size, 4, 8), dtype=np.float64)
    u_fold[:, 0, :] = U_b[:, 0, 0, :, :, :].reshape(batch_size, 8)
    u_push[:, 0, :] = U_b[:, 0, 1, :, :, :].reshape(batch_size, 8)
    u_fold[:, 1, :] = U_b[:, 1, :, 0, :, :].reshape(batch_size, 8)
    u_push[:, 1, :] = U_b[:, 1, :, 1, :, :].reshape(batch_size, 8)
    u_fold[:, 2, :] = U_b[:, 2, :, :, 0, :].reshape(batch_size, 8)
    u_push[:, 2, :] = U_b[:, 2, :, :, 1, :].reshape(batch_size, 8)
    u_fold[:, 3, :] = U_b[:, 3, :, :, :, 0].reshape(batch_size, 8)
    u_push[:, 3, :] = U_b[:, 3, :, :, :, 1].reshape(batch_size, 8)
    return u_fold, u_push


def _opponent_profile_weights(p_b: np.ndarray) -> np.ndarray:
    """Compute exact product Bernoulli opponent-profile weights `W_opp[b, i, 8]`."""
    batch_size = p_b.shape[0]
    p0, p1, p2, p3 = p_b[:, 0], p_b[:, 1], p_b[:, 2], p_b[:, 3]
    q0, q1, q2, q3 = 1.0 - p0, 1.0 - p1, 1.0 - p2, 1.0 - p3

    w01 = np.stack((q0 * q1, q0 * p1, p0 * q1, p0 * p1), axis=-1)
    w23 = np.stack((q2 * q3, q2 * p3, p2 * q3, p2 * p3), axis=-1)

    w_opp = np.empty((batch_size, 4, 8), dtype=np.float64)
    # Seat 0 sees (a1, a2, a3); seat 1 sees (a0, a2, a3).
    w_opp[:, 0, :4] = q1[:, None] * w23
    w_opp[:, 0, 4:] = p1[:, None] * w23
    w_opp[:, 1, :4] = q0[:, None] * w23
    w_opp[:, 1, 4:] = p0[:, None] * w23
    # Seat 2 sees (a0, a1, a3); seat 3 sees (a0, a1, a2).
    w_opp[:, 2, 0::2] = w01 * q3[:, None]
    w_opp[:, 2, 1::2] = w01 * p3[:, None]
    w_opp[:, 3, 0::2] = w01 * q2[:, None]
    w_opp[:, 3, 1::2] = w01 * p2[:, None]
    return w_opp


def _qre_step_from_diff(
    diff_table: np.ndarray,
    p_b: np.ndarray,
    inv_tau_b: np.ndarray,
    log_prior_b: np.ndarray,
) -> np.ndarray:
    w_opp = _opponent_profile_weights(p_b)
    adv = np.einsum("bik,bik->bi", w_opp, diff_table)
    return qre_sigmoid(log_prior_b + inv_tau_b * adv)


def expected_action_payoffs(U: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact `E[U_i(0, p_{-i})]` and `E[U_i(1, p_{-i})]` for all 4 seats."""
    U_b, u_unbatched = _normalize_payoffs(U)
    p_b, p_unbatched = _normalize_seat_vec(p, name="p", unit_interval=True)
    _, unbatched, U_b, (p_b,) = _broadcast_batch(U_b, u_unbatched, (p_b, p_unbatched))

    u_fold, u_push = _extract_action_tables(U_b)
    w_opp = _opponent_profile_weights(p_b)
    eu_fold = np.einsum("bik,bik->bi", w_opp, u_fold)
    eu_push = np.einsum("bik,bik->bi", w_opp, u_push)
    return _sq(eu_fold, unbatched), _sq(eu_push, unbatched)


def expected_payoffs_and_advantages(
    U: np.ndarray,
    p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact expected utility `E[U_i | p]` and advantage `A_i(p_{-i})` for all 4 seats."""
    U_b, u_unbatched = _normalize_payoffs(U)
    p_b, p_unbatched = _normalize_seat_vec(p, name="p", unit_interval=True)
    _, unbatched, U_b, (p_b,) = _broadcast_batch(U_b, u_unbatched, (p_b, p_unbatched))

    u_fold, u_push = _extract_action_tables(U_b)
    w_opp = _opponent_profile_weights(p_b)
    eu_fold = np.einsum("bik,bik->bi", w_opp, u_fold)
    eu_push = np.einsum("bik,bik->bi", w_opp, u_push)
    eu = (1.0 - p_b) * eu_fold + p_b * eu_push
    # Subtract inside the expectation so large constant offsets cancel cleanly (matches Lean).
    adv = np.einsum("bik,bik->bi", w_opp, u_push - u_fold)
    return _sq(eu, unbatched), _sq(adv, unbatched)


def qre_step(
    U: np.ndarray,
    p: np.ndarray,
    inv_tau: np.ndarray | float = 1.0,
    log_prior_odds: np.ndarray | float | None = None,
) -> np.ndarray:
    """Apply one QRE fixed-point operator step `F_i(p) = sigmoid(b0_i + inv_tau_i * A_i(p_{-i}))`."""
    U_b, u_unbatched = _normalize_payoffs(U)
    p_b, p_unbatched = _normalize_seat_vec(p, name="p", unit_interval=True)
    inv_b, t_unbatched = _normalize_seat_vec(inv_tau, name="inv_tau", strictly_positive=True)
    prior_b, b_unbatched = _normalize_seat_vec(log_prior_odds, name="log_prior_odds", default=0.0)
    _, unbatched, U_b, (p_b, inv_b, prior_b) = _broadcast_batch(
        U_b, u_unbatched, (p_b, p_unbatched), (inv_b, t_unbatched), (prior_b, b_unbatched)
    )

    u_fold, u_push = _extract_action_tables(U_b)
    out = _qre_step_from_diff(u_push - u_fold, p_b, inv_b, prior_b)
    return _sq(out, unbatched)


def compute_mixed_diff_matrix(U: np.ndarray) -> np.ndarray:
    """Compute exact worst-case mixed second-difference matrix `C_{ij}` (`C_{ii} = 0`, Thm 79)."""
    U_b, unbatched = _normalize_payoffs(U)
    C = np.zeros((U_b.shape[0], 4, 4), dtype=np.float64)
    for i in range(4):
        u_i = U_b[:, i, :, :, :, :]
        diff_i = np.take(u_i, 1, axis=1 + i) - np.take(u_i, 0, axis=1 + i)
        others = [k for k in range(4) if k != i]
        for pos, j in enumerate(others):
            sec = np.take(diff_i, 1, axis=1 + pos) - np.take(diff_i, 0, axis=1 + pos)
            C[:, i, j] = np.max(np.abs(sec), axis=(1, 2))
    return _sq(C, unbatched)


def compute_interaction_matrix(
    U: np.ndarray,
    inv_tau: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Compute exact QRE Lipschitz interaction matrix `M_{ij} = 0.25 * inv_tau_i * C_{ij}` (Thm 79)."""
    U_b, u_unbatched = _normalize_payoffs(U)
    inv_b, t_unbatched = _normalize_seat_vec(inv_tau, name="inv_tau", strictly_positive=True)
    _, unbatched, U_b, (inv_b,) = _broadcast_batch(U_b, u_unbatched, (inv_b, t_unbatched))

    C = compute_mixed_diff_matrix(U_b)
    M = 0.25 * inv_b[:, :, None] * C
    idx = np.arange(4)
    M[:, idx, idx] = 0.0
    return _sq(M, unbatched)


def weighted_norm(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Positive-weighted `L_inf` norm `||v||_w = max_i (|v_i| / w_i)` matching Lean `wNorm`."""
    v_arr = np.asarray(v, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    if not bool(np.all(np.isfinite(w_arr))) or not bool(np.all(w_arr > 0.0)):
        raise ValueError("Weight vector w must be strictly positive and finite")
    return np.asarray(np.max(np.abs(v_arr) / w_arr, axis=-1), dtype=np.float64)


def aposteriori_qre_bound(
    p: np.ndarray,
    F_p: np.ndarray,
    w: np.ndarray,
    c: np.ndarray | float,
) -> np.ndarray:
    """Exact Thm 80 a posteriori bound `||F(p) - p||_w / (1 - c)` (`+inf` when `c >= 1`)."""
    p_arr = np.asarray(p, dtype=np.float64)
    fp_arr = np.asarray(F_p, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    if not bool(np.all(c_arr >= 0.0)):
        raise ValueError("Contraction modulus c must be >= 0")
    res_w = weighted_norm(fp_arr - p_arr, w_arr)
    safe_denom = np.where(c_arr < 1.0, 1.0 - c_arr, 1.0)
    return np.asarray(np.where(c_arr < 1.0, res_w / safe_denom, np.inf), dtype=np.float64)


def _resolvent_refine_batch(
    M_sub: np.ndarray,
    w_init: np.ndarray,
    c_init: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine contraction weights via Neumann resolvent `(s I - M)^{-1} 1` for reducible/tight M."""
    k_count, n = M_sub.shape[0], M_sub.shape[1]
    rho = np.max(np.abs(np.linalg.eigvals(M_sub)), axis=-1)

    eye = np.eye(n, dtype=np.float64)[None, :, :]
    ones = np.ones((k_count, n, 1), dtype=np.float64)

    best_w = w_init.copy()
    best_c = c_init.copy()
    best_invalid = (~np.isfinite(best_c)) | np.any(
        (~np.isfinite(best_w)) | (best_w <= 0.0), axis=-1
    )
    best_well_cond = (~best_invalid) & (best_w.min(axis=-1) >= _WELL_COND_MIN_W)

    # Try tight shift first, then progressively looser shifts inside (rho, 1) for huge kingmaking.
    for frac in (1.0e-4, 1.0e-2, 0.25, 0.5, 0.9):
        s_contract = np.maximum(rho + np.minimum(frac, frac * (1.0 - rho)), 1.0e-5)
        s_noncontract = rho * (1.0 + 1.0e-4) + 1.0e-4
        s = np.where(rho < 1.0, s_contract, s_noncontract)
        A = s[:, None, None] * eye - M_sub
        try:
            sol = np.linalg.solve(A, ones)[..., 0]
        except np.linalg.LinAlgError:
            sol = np.full((k_count, n), np.nan, dtype=np.float64)
            for idx in range(k_count):
                try:
                    sol[idx] = np.linalg.solve(A[idx], ones[idx, :, 0])
                except np.linalg.LinAlgError:
                    continue

        valid = np.all(np.isfinite(sol) & (sol > 0.0), axis=-1)
        if not bool(np.any(valid)):
            continue
        safe_sum = np.where(valid, sol.sum(axis=-1), 1.0)
        safe_sol = np.where(valid[:, None], sol, 1.0)
        w_cand = safe_sol / safe_sum[:, None]
        valid = valid & np.all(np.isfinite(w_cand) & (w_cand > 0.0), axis=-1)
        if not bool(np.any(valid)):
            continue
        safe_w = np.where(valid[:, None], w_cand, 1.0)
        mw_cand = np.einsum("bij,bj->bi", M_sub, safe_w)
        c_cand = np.max(mw_cand / safe_w, axis=-1)
        valid = valid & np.isfinite(c_cand)
        cand_well_cond = valid & (w_cand.min(axis=-1) >= _WELL_COND_MIN_W)

        unlocks_cert = valid & (~best_invalid) & (c_cand < 1.0) & (best_c >= 1.0)
        both_cert = valid & (~best_invalid) & (c_cand < 1.0) & (best_c < 1.0)
        better_cond_cert = both_cert & cand_well_cond & (~best_well_cond)
        tighter_same_tier = (
            valid
            & (~best_invalid)
            & (c_cand < best_c)
            & (cand_well_cond | (~best_well_cond))
            & ((c_cand < 1.0) | (best_c >= 1.0))
        )
        take = (valid & best_invalid) | unlocks_cert | better_cond_cert | tighter_same_tier
        if bool(np.any(take)):
            best_w = np.where(take[:, None], w_cand, best_w)
            best_c = np.where(take, c_cand, best_c)
            best_invalid = np.where(take, False, best_invalid)
            best_well_cond = np.where(take, cand_well_cond, best_well_cond)

    return best_w, best_c


def compute_contraction_certificate(
    M: np.ndarray,
    *,
    power_iters: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute positive weight certificate `(c, w, certified)` satisfying `M w <= c w` (Thm 80).

    Uses shifted Perron-Frobenius iteration on `M + eps * I`, refined by exact
    Neumann resolvent solves `(s I - M)^{-1} 1` for reducible, cyclic, or
    strictly triangular kingmaking matrices. The returned modulus `c` is always
    verified via the exact Collatz-Wielandt upper bound `max_i ((M w)_i / w_i)`
    so `M w <= c w` holds bit-for-bit in IEEE-754 float64.
    """
    M_arr = np.asarray(M, dtype=np.float64)
    if M_arr.ndim == 2 and M_arr.shape[0] == M_arr.shape[1] and M_arr.shape[0] > 0:
        M_b, unbatched = M_arr[None, :, :], True
    elif M_arr.ndim == 3 and M_arr.shape[1] == M_arr.shape[2] and M_arr.shape[1] > 0:
        M_b, unbatched = M_arr, False
    else:
        raise ValueError(f"Expected non-empty square M (N, N) or (B, N, N), got {M_arr.shape}")

    if not bool(np.all(np.isfinite(M_b))) or not bool(np.all(M_b >= 0.0)):
        raise ValueError("Interaction matrix M must be finite and entrywise nonnegative")

    batch_size, n = M_b.shape[0], M_b.shape[1]
    if batch_size == 0:
        return (
            np.empty((0,), dtype=np.float64),
            np.empty((0, n), dtype=np.float64),
            np.empty((0,), dtype=bool),
        )

    max_row = M_b.sum(axis=-1).max(axis=-1)
    is_zero = max_row == 0.0
    shift = 0.5 * np.maximum(max_row, 1.0e-12)
    w = np.full((batch_size, n), 1.0 / float(n), dtype=np.float64)
    for _ in range(max(1, int(power_iters))):
        w_next = np.einsum("bij,bj->bi", M_b, w) + shift[:, None] * w
        w_sum = w_next.sum(axis=-1, keepdims=True)
        w_norm = w_next / np.where(is_zero[:, None] | (w_sum <= 0.0), 1.0, w_sum)
        # Guard reducible zero blocks against subnormal underflow to 0.0 on high power_iters.
        keep_step = (
            (~is_zero) & np.all(np.isfinite(w_norm), axis=-1) & (w_norm.min(axis=-1) >= 1.0e-100)
        )
        if not bool(np.any(keep_step)):
            break
        w = np.where(keep_step[:, None], w_norm, w)

    mw = np.einsum("bij,bj->bi", M_b, w)
    ratios = np.where(is_zero[:, None], 0.0, mw / w)
    c_hi = ratios.max(axis=-1)
    c_lo = ratios.min(axis=-1)

    resolved_contract = (
        (c_hi < 1.0) & ((c_hi - c_lo) <= 1.0e-4) & (w.min(axis=-1) >= _WELL_COND_MIN_W)
    )
    resolved_noncontract = (
        (c_lo >= 1.0) & ((c_hi - c_lo) <= 1.0e-4) & (w.min(axis=-1) >= _WELL_COND_MIN_W)
    )
    need_refine = (~is_zero) & (~resolved_contract) & (~resolved_noncontract)
    if bool(np.any(need_refine)):
        w_ref, _ = _resolvent_refine_batch(M_b[need_refine], w[need_refine], c_hi[need_refine])
        w[need_refine] = w_ref

    # Recompute exact Collatz-Wielandt upper bound and guard against 1-ULP round-down.
    mw = np.einsum("bij,bj->bi", M_b, w)
    c = np.where(is_zero, 0.0, np.max(mw / w, axis=-1))
    for _ in range(4):
        viol = (~is_zero) & np.any(mw > c[:, None] * w, axis=-1)
        if not bool(np.any(viol)):
            break
        c = np.where(viol, np.nextafter(c, np.inf), c)

    certified = c < 1.0
    return _sq(c, unbatched), _sq(w, unbatched), _sq(certified, unbatched)


def compute_unilateral_regret(U: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Compute exact §16 unilateral deviation regret `max_{a_i} E[U_i(a_i, p_{-i})] - E[U_i | p]`."""
    U_b, u_unbatched = _normalize_payoffs(U)
    p_b, p_unbatched = _normalize_seat_vec(p, name="p", unit_interval=True)
    _, unbatched, U_b, (p_b,) = _broadcast_batch(U_b, u_unbatched, (p_b, p_unbatched))

    u_fold, u_push = _extract_action_tables(U_b)
    adv = np.einsum("bik,bik->bi", _opponent_profile_weights(p_b), u_push - u_fold)
    regret = np.where(adv >= 0.0, (1.0 - p_b) * adv, -p_b * adv)
    return _sq(regret, unbatched)


def solve_qre_4p(
    U: np.ndarray,
    inv_tau: np.ndarray | float = 1.0,
    log_prior_odds: np.ndarray | float | None = None,
    *,
    p0: np.ndarray | None = None,
    max_iters: int = 64,
    tol: float = 1.0e-12,
    damping_alpha: float = 0.5,
) -> QreSolveResult:
    """Solve 4-player 16-profile QRE with Thm 79-80 contraction certificate and adaptive damping."""
    if max_iters < 0:
        raise ValueError(f"max_iters must be >= 0, got {max_iters}")
    if tol < 0.0 or not np.isfinite(tol):
        raise ValueError(f"tol must be finite and >= 0, got {tol}")
    if not (0.0 < damping_alpha <= 1.0):
        raise ValueError(f"damping_alpha must be in (0, 1], got {damping_alpha}")

    U_b, u_unbatched = _normalize_payoffs(U)
    inv_b, t_unbatched = _normalize_seat_vec(inv_tau, name="inv_tau", strictly_positive=True)
    prior_b, b_unbatched = _normalize_seat_vec(log_prior_odds, name="log_prior_odds", default=0.0)
    p0_b, p0_unbatched = _normalize_seat_vec(p0, name="p0", default=0.5, unit_interval=True)
    batch_size, unbatched, U_b, (inv_b, prior_b, p0_b) = _broadcast_batch(
        U_b,
        u_unbatched,
        (inv_b, t_unbatched),
        (prior_b, b_unbatched),
        (p0_b, p0_unbatched),
    )

    if batch_size == 0:
        e_b = np.empty((0,), dtype=np.float64)
        e_b4 = np.empty((0, 4), dtype=np.float64)
        e_bool = np.empty((0,), dtype=bool)
        return QreSolveResult(
            e_b4,
            e_b,
            e_b,
            e_b,
            e_b,
            e_b4,
            e_bool,
            e_b,
            e_b,
            e_b,
            e_bool,
            e_b4,
            np.empty((0,), dtype=np.int32),
        )

    u_fold, u_push = _extract_action_tables(U_b)
    diff_table = u_push - u_fold
    M = compute_interaction_matrix(U_b, inv_b)
    c_mod, weights, certified = compute_contraction_certificate(M)

    p = p0_b.copy()
    F_p = _qre_step_from_diff(diff_table, p, inv_b, prior_b)
    diff = F_p - p
    res_inf = np.max(np.abs(diff), axis=-1)
    res_w = weighted_norm(diff, weights)

    best_p, best_F_p, best_res_inf = p.copy(), F_p.copy(), res_inf.copy()
    prev_res_inf, prev_res_w = res_inf.copy(), res_w.copy()
    alpha = np.ones(batch_size, dtype=np.float64)
    converged = res_inf <= tol
    iters = np.zeros(batch_size, dtype=np.int32)

    for it in range(1, max_iters + 1):
        act = np.flatnonzero(~converged)
        if act.size == 0:
            break

        p_act = p[act] + alpha[act, None] * diff[act]
        F_act = _qre_step_from_diff(diff_table[act], p_act, inv_b[act], prior_b[act])
        diff_act = F_act - p_act
        res_inf_act = np.max(np.abs(diff_act), axis=-1)
        res_w_act = weighted_norm(diff_act, weights[act])

        p[act] = p_act
        F_p[act] = F_act
        diff[act] = diff_act
        iters[act] = it

        improved = res_inf_act < best_res_inf[act]
        if bool(np.any(improved)):
            imp_idx = act[improved]
            best_p[imp_idx] = p_act[improved]
            best_F_p[imp_idx] = F_act[improved]
            best_res_inf[imp_idx] = res_inf_act[improved]

        # Thm 80 guarantees monotone wNorm contraction at alpha = 1.0 for every certified game
        # (including 0.99 <= c < 1.0); never over-damp certified contractions unless wNorm rises.
        stalled = np.where(
            certified[act],
            res_w_act > prev_res_w[act],
            res_inf_act >= 0.99 * prev_res_inf[act],
        )
        if bool(np.any(stalled)):
            st_idx = act[stalled]
            a_cur = alpha[st_idx]
            alpha[st_idx] = np.where(
                a_cur > damping_alpha, damping_alpha, np.maximum(0.05, 0.5 * a_cur)
            )

        prev_res_inf[act] = res_inf_act
        prev_res_w[act] = res_w_act
        converged[act] = res_inf_act <= tol

    use_final = converged | certified
    p_eq = np.where(use_final[:, None], p, best_p)
    F_eq = np.where(use_final[:, None], F_p, best_F_p)
    diff_eq = F_eq - p_eq
    residual_inf = np.max(np.abs(diff_eq), axis=-1)
    residual_w = weighted_norm(diff_eq, weights)
    apost = aposteriori_qre_bound(p_eq, F_eq, weights, c_mod)

    w_opp = _opponent_profile_weights(p_eq)
    eu_fold = np.einsum("bik,bik->bi", w_opp, u_fold)
    eu_push = np.einsum("bik,bik->bi", w_opp, u_push)
    adv = np.einsum("bik,bik->bi", w_opp, diff_table)
    unilateral_regret = np.where(adv >= 0.0, (1.0 - p_eq) * adv, -p_eq * adv)

    return QreSolveResult(
        p_eq=_sq(p_eq, unbatched),
        residual_inf=_sq(residual_inf, unbatched),
        residual_w=_sq(residual_w, unbatched),
        aposteriori_bound=_sq(apost, unbatched),
        c_modulus=_sq(c_mod, unbatched),
        weights=_sq(weights, unbatched),
        certified=_sq(certified, unbatched),
        hero_push_adv=_sq(adv[:, 0], unbatched),
        hero_eu_push=_sq(eu_push[:, 0], unbatched),
        hero_eu_fold=_sq(eu_fold[:, 0], unbatched),
        converged=_sq(converged, unbatched),
        unilateral_regret=_sq(unilateral_regret, unbatched),
        iters=_sq(iters, unbatched),
    )


def analyze_kingmaking(
    U: np.ndarray,
    inv_tau: np.ndarray | float = 1.0,
    log_prior_odds: np.ndarray | float | None = None,
    *,
    eps: float = 1.0e-3,
    rationality_scales: Sequence[float] = (0.5, 1.0, 2.0),
    base_result: QreSolveResult | None = None,
    max_iters: int = 64,
    tol: float = 1.0e-12,
) -> KingmakingAnalysis:
    """Measure kingmaking width `K_{j->H}^eps`, one-directional stability, and rationality flips."""
    if eps < 0.0 or not np.isfinite(eps):
        raise ValueError(f"eps must be finite and >= 0, got {eps}")
    scales = tuple(float(s) for s in rationality_scales)
    if not scales or any((not np.isfinite(s)) or s <= 0.0 for s in scales):
        raise ValueError(f"rationality_scales must be non-empty positive floats, got {scales}")

    U_b, u_unbatched = _normalize_payoffs(U)
    inv_b, t_unbatched = _normalize_seat_vec(inv_tau, name="inv_tau", strictly_positive=True)
    prior_b, b_unbatched = _normalize_seat_vec(log_prior_odds, name="log_prior_odds", default=0.0)
    batch_size, unbatched, U_b, (inv_b, prior_b) = _broadcast_batch(
        U_b, u_unbatched, (inv_b, t_unbatched), (prior_b, b_unbatched)
    )

    if base_result is None:
        base = solve_qre_4p(U_b, inv_b, prior_b, max_iters=max_iters, tol=tol)
        p_eq, c_mod, certified, base_hero_adv = (
            base.p_eq,
            base.c_modulus,
            base.certified,
            base.hero_push_adv,
        )
    else:
        p_eq = np.atleast_2d(np.asarray(base_result.p_eq, dtype=np.float64))
        c_mod = np.atleast_1d(np.asarray(base_result.c_modulus, dtype=np.float64))
        certified = np.atleast_1d(np.asarray(base_result.certified, dtype=bool))
        base_hero_adv = np.atleast_1d(np.asarray(base_result.hero_push_adv, dtype=np.float64))
        if p_eq.shape != (batch_size, 4):
            raise ValueError(
                f"base_result.p_eq shape {p_eq.shape} does not match batch size {batch_size}"
            )

    u_fold, u_push = _extract_action_tables(U_b)
    diff_table = u_push - u_fold
    adv_all = np.einsum("bik,bik->bi", _opponent_profile_weights(p_eq), diff_table)
    opp_adv = adv_all[:, 1:4]
    # Scale-relative boundary slack absorbs 1-ULP decimal-to-binary error (e.g. 0.601 - 0.600)
    # while staying identically 0.0 when eps == 0.0.
    eps_tol = eps * (1.0 + 1.0e-12)
    opp_indiff = np.abs(opp_adv) <= eps_tol

    # Exact closed-form S_j(eps) = {p_j in [0, 1] : regret_j(p_j) <= eps}.
    abs_opp_adv = np.abs(opp_adv)
    span = np.where(
        abs_opp_adv <= eps_tol,
        1.0,
        np.minimum(1.0, eps / np.where(abs_opp_adv > eps_tol, abs_opp_adv, 1.0)),
    )
    lo = np.where(opp_adv > eps_tol, 1.0 - span, 0.0)
    hi = np.where(opp_adv < -eps_tol, span, 1.0)
    opp_bounds = np.stack((lo, hi), axis=-1)

    km_width = np.empty((batch_size, 3), dtype=np.float64)
    km_adv_swing = np.empty((batch_size, 3), dtype=np.float64)
    km_pure_width = np.empty((batch_size, 3), dtype=np.float64)
    hero_flips_km = np.empty((batch_size, 3), dtype=bool)
    hero_u_fold, hero_u_push, hero_diff = u_fold[:, 0, :], u_push[:, 0, :], diff_table[:, 0, :]
    p0_hero = p_eq[:, 0]

    for idx_j, seat_j in enumerate((1, 2, 3)):
        p_lo, p_hi = p_eq.copy(), p_eq.copy()
        p_lo[:, seat_j] = lo[:, idx_j]
        p_hi[:, seat_j] = hi[:, idx_j]
        w_lo = _opponent_profile_weights(p_lo)[:, 0, :]
        w_hi = _opponent_profile_weights(p_hi)[:, 0, :]

        eu_fold_lo = np.einsum("bk,bk->b", w_lo, hero_u_fold)
        eu_push_lo = np.einsum("bk,bk->b", w_lo, hero_u_push)
        eu_fold_hi = np.einsum("bk,bk->b", w_hi, hero_u_fold)
        eu_push_hi = np.einsum("bk,bk->b", w_hi, hero_u_push)

        eu_lo = (1.0 - p0_hero) * eu_fold_lo + p0_hero * eu_push_lo
        eu_hi = (1.0 - p0_hero) * eu_fold_hi + p0_hero * eu_push_hi
        adv_lo = np.einsum("bk,bk->b", w_lo, hero_diff)
        adv_hi = np.einsum("bk,bk->b", w_hi, hero_diff)

        km_width[:, idx_j] = np.abs(eu_hi - eu_lo)
        km_adv_swing[:, idx_j] = np.abs(adv_hi - adv_lo)
        km_pure_width[:, idx_j] = np.maximum(
            np.abs(eu_push_hi - eu_push_lo), np.abs(eu_fold_hi - eu_fold_lo)
        )
        hero_flips_km[:, idx_j] = (np.maximum(adv_lo, adv_hi) > _FLIP_SIGN_TOL) & (
            np.minimum(adv_lo, adv_hi) < -_FLIP_SIGN_TOL
        )

    M = compute_interaction_matrix(U_b, inv_b)
    opp_in_feedback = np.max(M[:, 1:4, :], axis=-1)
    one_directional = (opp_in_feedback <= _ONE_DIR_TOL) & (
        (M[:, 0, 1:4] > _ONE_DIR_TOL) | (km_width > _ONE_DIR_TOL) | (km_pure_width > _ONE_DIR_TOL)
    )

    rat_hero_adv = np.empty((batch_size, 3, len(scales)), dtype=np.float64)
    for idx_j, seat_j in enumerate((1, 2, 3)):
        for s_idx, scale in enumerate(scales):
            if scale == 1.0:
                rat_hero_adv[:, idx_j, s_idx] = base_hero_adv
                continue
            inv_mod = inv_b.copy()
            inv_mod[:, seat_j] *= scale
            res_s = solve_qre_4p(U_b, inv_mod, prior_b, p0=p_eq, max_iters=max_iters, tol=tol)
            rat_hero_adv[:, idx_j, s_idx] = res_s.hero_push_adv

    rat_flips = (np.max(rat_hero_adv, axis=-1) > _FLIP_SIGN_TOL) & (
        np.min(rat_hero_adv, axis=-1) < -_FLIP_SIGN_TOL
    )
    max_km = np.max(km_width, axis=-1)
    any_flip = np.any(hero_flips_km | rat_flips, axis=-1)

    return KingmakingAnalysis(
        kingmaking_width=_sq(km_width, unbatched),
        kingmaking_adv_swing=_sq(km_adv_swing, unbatched),
        kingmaking_pure_width=_sq(km_pure_width, unbatched),
        opp_indifferent=_sq(opp_indiff, unbatched),
        opp_advantage=_sq(opp_adv, unbatched),
        opp_near_opt_bounds=_sq(opp_bounds, unbatched),
        hero_action_flips_kingmaking=_sq(hero_flips_km, unbatched),
        one_directional=_sq(one_directional, unbatched),
        rationality_scales=scales,
        rationality_hero_adv=_sq(rat_hero_adv, unbatched),
        rationality_hero_flips=_sq(rat_flips, unbatched),
        c_modulus=_sq(c_mod, unbatched),
        certified=_sq(certified, unbatched),
        max_kingmaking_width=_sq(max_km, unbatched),
        any_hero_flip=_sq(any_flip, unbatched),
    )


def verify_constant_sum_arena(
    U: np.ndarray,
    *,
    expected_sum: float = HYDRA_ARENA_CONSTANT_SUM,
    tol: float = 1.0e-9,
) -> ConstantSumCheckResult:
    """Verify 4-player constant-sum Arena utility (`hydra_arena_utility_constant_sum_4p`)."""
    U_b, unbatched = _normalize_payoffs(U)
    profile_sums = np.sum(U_b, axis=1).reshape(U_b.shape[0], NUM_PROFILES)
    max_abs_sum = np.max(np.abs(profile_sums), axis=-1)
    max_abs_dev = np.max(np.abs(profile_sums - float(expected_sum)), axis=-1)
    mean_sum = np.mean(profile_sums, axis=-1)
    max_spread = np.max(profile_sums, axis=-1) - np.min(profile_sums, axis=-1)

    return ConstantSumCheckResult(
        max_abs_sum=_sq(max_abs_sum, unbatched),
        max_abs_dev_expected=_sq(max_abs_dev, unbatched),
        mean_sum=_sq(mean_sum, unbatched),
        max_spread=_sq(max_spread, unbatched),
        is_constant_sum=_sq(max_spread <= tol, unbatched),
        matches_expected_sum=_sq(max_abs_dev <= tol, unbatched),
    )
