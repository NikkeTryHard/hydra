"""Deep Report #5 single-intervention diagnostics, responsibilities, and cohort evaluation.

Pure-NumPy empirical/theoretical ESS diagnostics (Theorem 84), Rao-Blackwellized
intervention responsibilities (Theorem 85), gate-gradient helpers (Theorem 87), and
frozen-hanchan reference cohort aggregation (section 4.4).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hydra3_v8.rl.single_interv.scheduler import CategoryBudgetSpec


@dataclass(frozen=True)
class EssMetrics:
    """Empirical and theoretical defensive-mixture ESS diagnostics (section 3.2, Thm 84)."""

    n_trajectories: int
    eps: float
    mean_weight: float
    second_moment: float
    min_weight: float
    max_weight: float
    theoretical_max_weight: float
    weight_bound_satisfied: bool
    ess: float
    ess_frac: float
    theoretical_pop_ess_floor: float
    meets_pop_floor: bool


def compute_ess_metrics(
    w_traj: np.ndarray,
    eps: float,
    *,
    bound_tol: float = 1.0e-12,
    floor_tol: float = 0.0,
) -> EssMetrics:
    """Compute empirical ESS fraction and verify Theorem 84 population lower bound `1 - eps`."""
    eps_f = float(eps)
    if not math.isfinite(eps_f) or not (0.0 <= eps_f < 1.0):
        raise ValueError(f"eps must lie in [0, 1), got {eps}")
    w = np.asarray(w_traj, dtype=np.float64).reshape(-1)
    n = int(w.shape[0])
    if n == 0:
        raise ValueError("w_traj must be nonempty")
    if bool(np.any(~np.isfinite(w))):
        raise ValueError("w_traj contains non-finite values")

    max_bound = 1.0 / (1.0 - eps_f)
    pop_floor = 1.0 - eps_f
    mean_w = float(np.mean(w))
    m2 = float(np.mean(w * w))
    min_w = float(np.min(w))
    max_w = float(np.max(w))
    ess_frac = (mean_w * mean_w / m2) if m2 > 0.0 else 0.0
    ess = ess_frac * float(n)
    bound_ok = bool((min_w > 0.0) and (max_w <= max_bound + bound_tol))
    floor_ok = bool(ess_frac >= pop_floor - floor_tol)

    return EssMetrics(
        n_trajectories=n,
        eps=eps_f,
        mean_weight=mean_w,
        second_moment=m2,
        min_weight=min_w,
        max_weight=max_w,
        theoretical_max_weight=max_bound,
        weight_bound_satisfied=bound_ok,
        ess=ess,
        ess_frac=ess_frac,
        theoretical_pop_ess_floor=pop_floor,
        meets_pop_floor=floor_ok,
    )


def compute_intervention_responsibilities(
    alpha_seq: np.ndarray,
    l_seq: np.ndarray,
    d_term: np.ndarray | float,
) -> np.ndarray:
    """Compute exact Rao-Blackwell intervention responsibilities `psi_t = alpha_t * L_t / D_T`.

    Satisfies `psi_t >= 0` and `sum_t psi_t <= 1` pointwise (Theorem 85), enabling
    evidence recovery from every trajectory (including ordinary non-intervened hanchans).
    """
    a = np.asarray(alpha_seq, dtype=np.float64)
    ell = np.asarray(l_seq, dtype=np.float64)
    if a.shape != ell.shape or a.ndim not in (1, 2):
        raise ValueError(f"alpha_seq {a.shape} and l_seq {ell.shape} must be matching 1D or 2D")
    if bool(np.any(a < 0.0)) or bool(np.any(ell < 0.0)):
        raise ValueError("alpha_seq and l_seq must be nonnegative")

    dt = np.asarray(d_term, dtype=np.float64)
    if bool(np.any(dt <= 0.0)) or bool(np.any(~np.isfinite(dt))):
        raise ValueError("d_term must be strictly positive and finite")

    if a.ndim == 2:
        if dt.ndim == 0:
            dt_exp = dt
        elif dt.shape == (a.shape[0],):
            dt_exp = dt[:, None]
        elif dt.shape == a.shape:
            dt_exp = dt
        else:
            raise ValueError(f"d_term shape {dt.shape} incompatible with alpha_seq {a.shape}")
    else:
        if dt.ndim != 0 and dt.shape != a.shape:
            raise ValueError(f"d_term shape {dt.shape} incompatible with 1D alpha_seq {a.shape}")
        dt_exp = dt

    return (a * ell) / dt_exp


def compute_balanced_gate_delta_hat(
    chosen_group: np.ndarray,
    y_return: np.ndarray,
    baseline: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Compute balanced binary-gate estimate `2 * (2*G_t - 1) * (Y - B)` (`0` outside gate)."""
    grp = np.asarray(chosen_group, dtype=np.int64)
    y = np.asarray(y_return, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    sign = np.where(grp == 1, 2.0, np.where(grp == 0, -2.0, 0.0))
    return sign * (y - b)


def compute_within_group_kl(
    p_group: np.ndarray | float,
    pref_group: np.ndarray | float,
) -> np.ndarray:
    """Compute exact conditional reverse KL `D_KL(q || q_ref)` within one semantic group.

    Accepts normalized conditional distributions, unnormalized group probability slices,
    masked full-action probability vectors, or scalar singletons (returning exact `0.0`).
    """
    p = np.asarray(p_group, dtype=np.float64)
    pr = np.asarray(pref_group, dtype=np.float64)
    if p.shape != pr.shape:
        raise ValueError(f"p_group shape {p.shape} must match pref_group shape {pr.shape}")
    if bool(np.any(~np.isfinite(p))) or bool(np.any(~np.isfinite(pr))):
        raise ValueError("Group probabilities must be finite")
    if bool(np.any(p < 0.0)) or bool(np.any(pr < 0.0)):
        raise ValueError("Group probabilities must be nonnegative")

    if p.ndim == 0:
        if float(p) <= 0.0 or float(pr) <= 0.0:
            raise ValueError("Singleton group probabilities must be strictly positive")
        return np.asarray(0.0, dtype=np.float64)

    sum_p = np.sum(p, axis=-1, keepdims=True)
    sum_pr = np.sum(pr, axis=-1, keepdims=True)
    if bool(np.any(sum_p <= 0.0)) or bool(np.any(sum_pr <= 0.0)):
        raise ValueError("Each semantic group must have strictly positive total probability mass")

    q = p / sum_p
    qr = pr / sum_pr
    if bool(np.any((q > 0.0) & (qr <= 0.0))):
        raise ValueError("Reference policy has zero probability on an action supported by pi0")

    pos = q > 0.0
    safe_q = np.where(pos, q, 1.0)
    safe_qr = np.where(pos, qr, 1.0)
    terms = np.where(pos, q * (np.log(safe_q) - np.log(safe_qr)), 0.0)
    return np.asarray(np.sum(terms, axis=-1), dtype=np.float64)


def compute_rnad_gate_kl_term(
    z: np.ndarray | float,
    z_ref: np.ndarray | float,
    pi0_g0: np.ndarray | float,
    pi0_g1: np.ndarray | float,
    piref_g0: np.ndarray | float,
    piref_g1: np.ndarray | float,
) -> np.ndarray:
    """Compute exact Theorem 87 reverse-KL gate factor `K_gate = (z - z_ref) + K_1 - K_0`.

    Satisfies `d/dz D_KL(pi_z || pi_ref) = m * p * (1 - p) * K_gate`, with `K_1 = K_0 = 0`
    identically on singleton matched Riichi/dama pairs (`|G_0| = |G_1| = 1`).
    """
    zf = np.asarray(z, dtype=np.float64)
    zrf = np.asarray(z_ref, dtype=np.float64)
    k0 = compute_within_group_kl(pi0_g0, piref_g0)
    k1 = compute_within_group_kl(pi0_g1, piref_g1)
    return np.asarray((zf - zrf) + k1 - k0, dtype=np.float64)


def compute_gate_gradient_replacement(
    psi_t: np.ndarray | float,
    m: np.ndarray | float,
    p: np.ndarray | float,
    delta_hat_term: np.ndarray | float,
    delta_hat_prod: np.ndarray | float,
    k_gate: np.ndarray | float,
    beta_kl: float,
    kappa: float = 1.0,
    c_scale: float = 0.25,
) -> np.ndarray:
    """Compute exact §5.4 non-double-counting regularized gate-gradient replacement (Thm 87).

    Evaluates the scalar coefficient multiplying `grad_theta z`:

        g_extra = kappa * psi_t * (
            c_scale * delta_hat_term
            - H * delta_hat_prod
            - beta_kl * (c_scale - H) * k_gate
        ),

    where `H = m * p * (1 - p)`. Adding `E_q[g_extra]` to the base regularized gradient
    `H * (Delta_prod - beta_kl * K_gate)` yields the exact convex interpolation
    `(1 - kappa * alpha) * H * (Delta_prod - beta_kl * K_gate)
     + kappa * alpha * c_scale * (Delta_term - beta_kl * K_gate)`.
    """
    if not math.isfinite(beta_kl) or beta_kl < 0.0:
        raise ValueError(f"beta_kl must be finite and >= 0, got {beta_kl}")
    if not math.isfinite(kappa) or kappa < 0.0:
        raise ValueError(f"kappa must be finite and >= 0, got {kappa}")
    if not math.isfinite(c_scale) or c_scale <= 0.0:
        raise ValueError(f"c_scale must be finite and > 0, got {c_scale}")

    psi = np.asarray(psi_t, dtype=np.float64)
    mf = np.asarray(m, dtype=np.float64)
    pf = np.asarray(p, dtype=np.float64)
    d_term = np.asarray(delta_hat_term, dtype=np.float64)
    d_prod = np.asarray(delta_hat_prod, dtype=np.float64)
    kg = np.asarray(k_gate, dtype=np.float64)

    h_curv = mf * pf * (1.0 - pf)
    bracket = (
        float(c_scale) * d_term - h_curv * d_prod - float(beta_kl) * (float(c_scale) - h_curv) * kg
    )
    return np.asarray(float(kappa) * psi * bracket, dtype=np.float64)


@dataclass(frozen=True)
class FrozenHanchanRecord:
    """Complete frozen-policy hanchan record for exact reference evaluation (§4.4)."""

    actor_version: int
    seat_ids: np.ndarray
    active_learner_mask: np.ndarray
    cat_ids: np.ndarray
    alpha_seq: np.ndarray
    l_seq: np.ndarray
    chosen_group: np.ndarray
    logp_pi0: np.ndarray
    w_prefix_before: np.ndarray
    w_prefix_after: np.ndarray
    d_term: float
    w_term: float
    terminal_returns_4: np.ndarray
    intervened_step: int = -1


@dataclass(frozen=True)
class FrozenHanchanCohortSummary:
    """Exact fixed-match-count (`1/N`) reference summary across completed frozen hanchans."""

    n_hanchans: int
    actor_version: int
    ess_metrics: EssMetrics
    mean_return_4: np.ndarray
    se_return_4: np.ndarray
    rb_gate_adv_by_cat: np.ndarray
    rb_gate_se_by_cat: np.ndarray
    rb_alpha_mass_by_cat: np.ndarray
    max_psi_sum: float


def evaluate_frozen_hanchan_cohort(
    records: Sequence[FrozenHanchanRecord],
    spec: CategoryBudgetSpec,
    *,
    baselines: Sequence[np.ndarray] | None = None,
) -> FrozenHanchanCohortSummary:
    """Validate and aggregate a frozen-hanchan reference cohort using exact `1/N` scaling (§4.4)."""
    n_h = len(records)
    if n_h == 0:
        raise ValueError("Frozen-hanchan cohort must contain at least one completed record")
    if baselines is not None and len(baselines) != n_h:
        raise ValueError(f"baselines length {len(baselines)} must match records length {n_h}")

    version0 = records[0].actor_version
    w_terms = np.empty((n_h,), dtype=np.float64)
    weighted_returns = np.empty((n_h, 4), dtype=np.float64)
    n_c = spec.n_cats
    rb_per_hanchan = np.zeros((n_h, n_c), dtype=np.float64)
    alpha_mass = np.zeros((n_h, n_c), dtype=np.float64)
    max_psi_sum = 0.0

    for idx, rec in enumerate(records):
        if rec.actor_version != version0:
            raise ValueError(
                f"Mixed actor versions in frozen cohort: expected {version0}, got {rec.actor_version}"
            )
        if rec.d_term <= 0.0 or not math.isfinite(rec.d_term):
            raise ValueError(f"Record {idx} has invalid d_term={rec.d_term}")
        expected_w = 1.0 / rec.d_term
        if abs(rec.w_term - expected_w) > 1.0e-12 * max(1.0, expected_w):
            raise ValueError(
                f"Record {idx} w_term={rec.w_term} disagrees with 1/d_term={expected_w}"
            )
        if rec.terminal_returns_4.shape != (4,):
            raise ValueError(
                f"Record {idx} terminal_returns_4 must have shape (4,), got {rec.terminal_returns_4.shape}"
            )
        w_terms[idx] = rec.w_term
        weighted_returns[idx] = rec.w_term * rec.terminal_returns_4

        psi = compute_intervention_responsibilities(rec.alpha_seq, rec.l_seq, rec.d_term)
        psi_sum = float(np.sum(psi))
        if psi_sum > 1.0 + 1.0e-12:
            raise ValueError(f"Record {idx} violated Theorem 85 sum(psi) <= 1: got {psi_sum}")
        max_psi_sum = max(max_psi_sum, psi_sum)

        seats = np.asarray(rec.seat_ids, dtype=np.int64)
        valid_seat = (seats >= 0) & (seats < 4)
        y_step = np.where(valid_seat, rec.terminal_returns_4[np.clip(seats, 0, 3)], 0.0)
        b_step = (
            np.asarray(baselines[idx], dtype=np.float64)
            if baselines is not None
            else np.zeros_like(y_step)
        )
        delta_hat = compute_balanced_gate_delta_hat(rec.chosen_group, y_step, b_step)
        cids = np.asarray(rec.cat_ids, dtype=np.int64)
        active_mask = np.asarray(rec.active_learner_mask, dtype=bool)
        if active_mask.shape != cids.shape:
            raise ValueError(
                f"Record {idx} active_learner_mask shape {active_mask.shape} "
                f"must match cat_ids shape {cids.shape}"
            )
        for cat in range(n_c):
            cmask = (cids == cat) & active_mask
            if bool(np.any(cmask)):
                rb_per_hanchan[idx, cat] = float(np.sum(psi[cmask] * delta_hat[cmask]))
                alpha_mass[idx, cat] = float(np.sum(rec.w_term * rec.alpha_seq[cmask]))

    ess = compute_ess_metrics(w_terms, spec.eps)
    if not ess.weight_bound_satisfied:
        raise ValueError(
            f"Frozen cohort violated Theorem 83 weight ceiling {spec.max_weight:.6f}: "
            f"observed max={ess.max_weight:.6f}"
        )

    mean_ret = np.mean(weighted_returns, axis=0)
    se_ret = (
        np.std(weighted_returns, axis=0, ddof=1) / math.sqrt(n_h)
        if n_h > 1
        else np.zeros((4,), dtype=np.float64)
    )
    rb_mean = np.mean(rb_per_hanchan, axis=0)
    rb_se = (
        np.std(rb_per_hanchan, axis=0, ddof=1) / math.sqrt(n_h)
        if n_h > 1
        else np.zeros((n_c,), dtype=np.float64)
    )
    alpha_mean = np.mean(alpha_mass, axis=0)

    return FrozenHanchanCohortSummary(
        n_hanchans=n_h,
        actor_version=version0,
        ess_metrics=ess,
        mean_return_4=mean_ret,
        se_return_4=se_ret,
        rb_gate_adv_by_cat=rb_mean,
        rb_gate_se_by_cat=rb_se,
        rb_alpha_mass_by_cat=alpha_mean,
        max_psi_sum=max_psi_sum,
    )
