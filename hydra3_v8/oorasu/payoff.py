"""Payoff tensors, profile weights, and static QRE primitives for 4-player Oorasu games."""

from __future__ import annotations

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


def compute_unilateral_regret(U: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Compute exact §16 unilateral deviation regret `max_{a_i} E[U_i(a_i, p_{-i})] - E[U_i | p]`."""
    U_b, u_unbatched = _normalize_payoffs(U)
    p_b, p_unbatched = _normalize_seat_vec(p, name="p", unit_interval=True)
    _, unbatched, U_b, (p_b,) = _broadcast_batch(U_b, u_unbatched, (p_b, p_unbatched))

    u_fold, u_push = _extract_action_tables(U_b)
    adv = np.einsum("bik,bik->bi", _opponent_profile_weights(p_b), u_push - u_fold)
    regret = np.where(adv >= 0.0, (1.0 - p_b) * adv, -p_b * adv)
    return _sq(regret, unbatched)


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
