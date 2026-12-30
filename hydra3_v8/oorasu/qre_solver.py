"""Contraction certificates, 4-player QRE fixed-point solver, and kingmaking detector."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from hydra3_v8.oorasu.payoff import (
    _FLIP_SIGN_TOL,
    _ONE_DIR_TOL,
    _WELL_COND_MIN_W,
    KingmakingAnalysis,
    QreSolveResult,
    _broadcast_batch,
    _extract_action_tables,
    _normalize_payoffs,
    _normalize_seat_vec,
    _opponent_profile_weights,
    _qre_step_from_diff,
    _sq,
    aposteriori_qre_bound,
    compute_interaction_matrix,
    weighted_norm,
)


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
