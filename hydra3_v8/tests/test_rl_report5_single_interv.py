"""Verification suite for Deep Report #5 §§2-5 (Lean 4 Theorems 82-88).

Tests exact algebraic identities, finite-difference derivatives, strict Riichi/dama
pair matching, and 60,000-trajectory Monte Carlo unbiasedness/variance/ESS properties
for `hydra3_v8/rl_report5_single_interv.py`.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.rl_report5_single_interv import (  # noqa: E402
    ACTION_RIICHI_DISCARD_FIRST,
    ACTION_RIICHI_TSUMOGIRI,
    ACTION_SELF_KAN_FIRST,
    ACTION_TSUMO,
    ACTION_TSUMOGIRI,
    CAT_CALL_PASS,
    CAT_KAN,
    CAT_NONE,
    CAT_RIICHI_DAMA,
    TILE37_RED_5M,
    TILE37_RED_5P,
    TILE37_RED_5S,
    CategoryBudgetSpec,
    FrozenHanchanRecord,
    TableExplorationState,
    begin_rollout_segment,
    build_balanced_gate_policy,
    compute_balanced_gate_delta_hat,
    compute_corrected_ppo_surrogate,
    compute_ess_metrics,
    compute_gate_gradient_replacement,
    compute_intervention_responsibilities,
    compute_prefix_weighted_semi_mdp_gae,
    compute_rnad_gate_kl_term,
    compute_within_group_kl,
    evaluate_frozen_hanchan_cohort,
    match_strict_riichi_dama_pairs,
    partial_gate_policy_from_z,
    partial_gate_score,
    query_table_intervention,
    reset_completed_tables,
    step_table_scheduler,
)


@dataclass(frozen=True)
class _FourSeatMdp:
    """Small exact-DP-solvable 4-seat MDP with partial-mass gates (`G0={0}`, `G1={1}`)."""

    horizon: int
    n_states: int
    n_actions: int
    cat_by_step: np.ndarray  # [T] int64
    seat_by_step: np.ndarray  # [T] int64
    pi0: np.ndarray  # [T, S, A] float64
    trans: np.ndarray  # [T, S, A, S] float64
    step_reward: np.ndarray  # [T, S, A, 4] float64
    term_reward: np.ndarray  # [S, 4] float64
    init_state_probs: np.ndarray  # [S] float64


def _make_four_seat_mdp(horizon: int = 12) -> _FourSeatMdp:
    """Build a non-trivial 4-seat MDP where intervening on one seat alters all 4 returns."""
    rng = np.random.default_rng(5082)
    n_s = 4
    n_a = 4
    cat_by_step = np.arange(horizon, dtype=np.int64) % 4
    seat_by_step = np.arange(horizon, dtype=np.int64) % 4

    # Construct state-dependent policies with rare G1 (`p ~ 0.04..0.12`) and outside mass `1-m`.
    pi0 = np.zeros((horizon, n_s, n_a), dtype=np.float64)
    for t in range(horizon):
        for s in range(n_s):
            m = 0.40 + 0.08 * ((t + s) % 4)
            p = 0.05 + 0.02 * ((t * 3 + s) % 4)
            g1 = m * p
            g0 = m * (1.0 - p)
            rem = 1.0 - m
            frac_a2 = 0.4 + 0.1 * (s % 3)
            pi0[t, s] = [g0, g1, rem * frac_a2, rem * (1.0 - frac_a2)]

    # Action-coupled transitions so an early intervention shifts the whole future trajectory.
    trans = rng.dirichlet(np.array([1.2, 1.0, 0.9, 1.1]), size=(horizon, n_s, n_a))
    # Action 1 (rare G1) strongly favors higher states and boosts rewards across seats.
    for t in range(horizon):
        for s in range(n_s):
            trans[t, s, 1] = np.array([0.05, 0.10, 0.25, 0.60], dtype=np.float64)
            trans[t, s, 0] = np.array([0.45, 0.30, 0.15, 0.10], dtype=np.float64)

    step_reward = np.zeros((horizon, n_s, n_a, 4), dtype=np.float64)
    for t in range(horizon):
        actor = int(seat_by_step[t])
        for s in range(n_s):
            # Acting seat's choice affects all 4 seats (cross-seat coupling like Mahjong).
            base = 0.12 * (s - 1.5)
            for a in range(n_a):
                a_bonus = 0.55 if a == 1 else (-0.10 if a == 0 else 0.05 * (a - 2))
                for seat in range(4):
                    sign = 1.0 if seat == actor else -0.35 + 0.20 * ((seat - actor) % 4 == 1)
                    step_reward[t, s, a, seat] = (
                        0.08 + base * (0.5 if seat == actor else -0.2) + (sign * a_bonus)
                    )

    term_reward = np.array(
        [
            [0.20, 0.60, 0.90, 1.40],
            [1.10, 0.30, 0.70, 0.50],
            [0.40, 1.20, 0.35, 0.85],
            [1.35, 0.45, 1.05, 0.25],
        ],
        dtype=np.float64,
    )
    init_state_probs = np.array([0.35, 0.25, 0.25, 0.15], dtype=np.float64)
    return _FourSeatMdp(
        horizon=horizon,
        n_states=n_s,
        n_actions=n_a,
        cat_by_step=cat_by_step,
        seat_by_step=seat_by_step,
        pi0=pi0,
        trans=trans,
        step_reward=step_reward,
        term_reward=term_reward,
        init_state_probs=init_state_probs,
    )


def _solve_mdp_exact_values(mdp: _FourSeatMdp) -> np.ndarray:
    """Exact backward DP `V[t, s, seat] = E_{p0}[sum_{u>=t} r_u + term_reward | S_t = s]`."""
    t_len = mdp.horizon
    v = np.zeros((t_len + 1, mdp.n_states, 4), dtype=np.float64)
    v[t_len] = mdp.term_reward
    for t in range(t_len - 1, -1, -1):
        # next_val[s, a, seat] = sum_{s'} P[t, s, a, s'] * V[t+1, s', seat]
        next_val = np.einsum("ijk,kl->ijl", mdp.trans[t], v[t + 1])
        q_val = mdp.step_reward[t] + next_val
        v[t] = np.einsum("ij,ijl->il", mdp.pi0[t], q_val)
    return v


def _sample_categorical_batch(rng: np.random.Generator, probs: np.ndarray) -> np.ndarray:
    """Vectorized categorical draw from row-normalized `[B, K]` probabilities."""
    cdf = np.cumsum(probs, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random(probs.shape[0], dtype=np.float64)[:, None]
    return np.argmax(u < cdf, axis=-1).astype(np.int64)


def _fourth_order_fd(fn, x: float, h: float = 1.0e-4) -> float:
    """Fourth-order central finite difference for machine-tight derivative checks."""
    return (-fn(x + 2.0 * h) + 8.0 * fn(x + h) - 8.0 * fn(x - h) + fn(x - 2.0 * h)) / (12.0 * h)


def test_thm82_83_84_single_u_mc_truncation_bias_chunk_and_persistence() -> None:
    """Test 1: 60k-trajectory 4-seat MDP verifying Thms 82, 83, 84, §4.4 chunk, and persistence."""
    mdp = _make_four_seat_mdp(horizon=12)
    spec = CategoryBudgetSpec()
    assert math.isclose(spec.eps, 0.25, rel_tol=0.0, abs_tol=1.0e-15)
    assert math.isclose(spec.max_weight, 4.0 / 3.0, rel_tol=0.0, abs_tol=1.0e-15)
    assert math.isclose(spec.min_ess_frac, 0.75, rel_tol=0.0, abs_tol=1.0e-15)

    # Exact algebraic Thm 82 check: survival `prod(1 - h_s) == 1 - A_{t-1}` and `surv * h_t == alpha_t`.
    cat_k_det = np.zeros((spec.n_cats,), dtype=np.int64)
    a_prev = 0.0
    surv = 1.0
    exact_alphas = np.zeros((mdp.horizon,), dtype=np.float64)
    exact_hazards = np.zeros((mdp.horizon,), dtype=np.float64)
    intervals: list[tuple[float, float]] = []
    for t in range(mdp.horizon):
        c = int(mdp.cat_by_step[t])
        alpha_t = float(spec.geom_alpha(np.array([c]), np.array([cat_k_det[c]]))[0])
        h_t = alpha_t / (1.0 - a_prev)
        assert math.isclose(surv, 1.0 - a_prev, abs_tol=1.0e-15)
        assert math.isclose(surv * h_t, alpha_t, abs_tol=1.0e-15)
        assert 0.0 <= h_t < 1.0
        intervals.append((a_prev, a_prev + alpha_t))
        surv *= 1.0 - h_t
        a_prev += alpha_t
        cat_k_det[c] += 1
        exact_alphas[t] = alpha_t
        exact_hazards[t] = h_t
    assert a_prev <= spec.eps + 1.0e-15
    for i in range(len(intervals) - 1):
        assert intervals[i][1] <= intervals[i + 1][0] + 1.0e-15
    assert intervals[-1][1] < 1.0

    # Precompute balanced exploratory policy `b_t` for every (t, s) on G0={0}, G1={1}.
    mask_g0 = np.array([True, False, False, False], dtype=bool)
    mask_g1 = np.array([False, True, False, False], dtype=bool)
    b_pol = np.zeros_like(mdp.pi0)
    log_g0_tab = np.zeros((mdp.horizon, mdp.n_states), dtype=np.float64)
    log_g1_tab = np.zeros((mdp.horizon, mdp.n_states), dtype=np.float64)
    for t in range(mdp.horizon):
        for s in range(mdp.n_states):
            gate = build_balanced_gate_policy(mdp.pi0[t, s], mask_g0, mask_g1)
            b_pol[t, s] = gate.b
            log_g0_tab[t, s] = float(gate.log_pi0_g0)
            log_g1_tab[t, s] = float(gate.log_pi0_g1)

    n_traj = 60_000
    t_split = 4  # Mid-hanchan generation boundary for §4.4 conditional chunk check.
    rng = np.random.default_rng(20261226)
    state_tbl = TableExplorationState.init(n_traj, rng, spec)
    states = _sample_categorical_batch(rng, np.broadcast_to(mdp.init_state_probs, (n_traj, 4)))

    # Also run an independent conditional-hazard sampler to prove exact distributional equivalence.
    rng_haz = np.random.default_rng(20261227)
    haz_intervened = np.zeros((n_traj,), dtype=bool)
    haz_step_hits = np.zeros((mdp.horizon,), dtype=np.int64)

    returns_full = np.zeros((n_traj, 4), dtype=np.float64)
    returns_cont = np.zeros((n_traj, 4), dtype=np.float64)
    state_at_split = np.zeros((n_traj,), dtype=np.int64)
    spent_at_split = np.zeros((n_traj,), dtype=bool)

    # Biased truncation accumulators to prove Theorem 83 post-intervention invariant.
    a_trunc_both = np.zeros((n_traj,), dtype=np.float64)
    b_trunc_both = np.zeros((n_traj,), dtype=np.float64)
    b_trunc_only = np.zeros((n_traj,), dtype=np.float64)
    post_res_both = np.zeros((n_traj,), dtype=np.float64)
    post_res_b = np.zeros((n_traj,), dtype=np.float64)
    single_u_hits = np.zeros((mdp.horizon,), dtype=np.int64)

    for t in range(mdp.horizon):
        if t == t_split:
            state_at_split = states.copy()
            state_tbl = begin_rollout_segment(state_tbl)
            spent_at_split = state_tbl.seg_spent_at_start.copy()

        cat_vec = np.full((n_traj,), int(mdp.cat_by_step[t]), dtype=np.int64)
        q_pre = query_table_intervention(state_tbl, cat_vec)
        np.testing.assert_allclose(q_pre.alpha_t, exact_alphas[t], atol=1.0e-15)
        np.testing.assert_allclose(q_pre.h_actual, exact_hazards[t], atol=1.0e-15)

        # Conditional-hazard twin draw at exact `h_actual`.
        haz_fire = (~haz_intervened) & (rng_haz.random(n_traj) < exact_hazards[t])
        haz_step_hits[t] = int(np.sum(haz_fire))
        haz_intervened |= haz_fire

        probs_act = np.where(q_pre.trigger_now[:, None], b_pol[t, states], mdp.pi0[t, states])
        actions = _sample_categorical_batch(rng, probs_act)
        chosen_grp = np.where(actions == 0, 0, np.where(actions == 1, 1, -1))

        already_intervened_before = state_tbl.intervened.copy()
        res = step_table_scheduler(
            state_tbl,
            cat_vec,
            log_g0_tab[t, states],
            log_g1_tab[t, states],
            chosen_grp,
        )
        state_tbl = res.state
        single_u_hits[t] = int(np.sum(res.trigger_now))

        # Update biased truncated trackers (stopping strictly after the realized intervention).
        keep = ~already_intervened_before
        a_trunc_both = np.where(keep, a_trunc_both + res.alpha_t, a_trunc_both)
        b_trunc_both = np.where(keep, b_trunc_both + res.alpha_t * res.l_t, b_trunc_both)
        b_trunc_only = np.where(keep, b_trunc_only + res.alpha_t * res.l_t, b_trunc_only)
        post_res_both += np.where(already_intervened_before, res.alpha_t * (res.l_t - 1.0), 0.0)
        post_res_b += np.where(already_intervened_before, res.alpha_t * res.l_t, 0.0)

        step_r = mdp.step_reward[t, states, actions]
        returns_full += step_r
        if t >= t_split:
            returns_cont += step_r
        states = _sample_categorical_batch(rng, mdp.trans[t, states, actions])

    returns_full += mdp.term_reward[states]
    returns_cont += mdp.term_reward[states]

    # 1. Single-U and conditional-hazard intervention frequencies both match exact `alpha_t`.
    for t in range(mdp.horizon):
        se_hit = math.sqrt(exact_alphas[t] * (1.0 - exact_alphas[t]) / n_traj)
        assert abs(single_u_hits[t] / n_traj - exact_alphas[t]) < 3.0 * se_hit
        assert abs(haz_step_hits[t] / n_traj - exact_alphas[t]) < 3.0 * se_hit
    # Total ordinary-hanchan fraction matches `1 - A_T`.
    p_ord = 1.0 - a_prev
    se_ord = math.sqrt(p_ord * (1.0 - p_ord) / n_traj)
    assert abs(float(np.mean(~state_tbl.intervened)) - p_ord) < 2.5 * se_ord
    assert abs(float(np.mean(~haz_intervened)) - p_ord) < 2.5 * se_ord

    # 2. Theorem 83 ceiling `W_T <= 4/3` & Theorem 84 ESS >= 0.74 (pop floor 0.75 at eps=0.25).
    w_term = state_tbl.w_cum
    ess = compute_ess_metrics(w_term, spec.eps)
    assert ess.weight_bound_satisfied
    assert ess.max_weight <= (4.0 / 3.0) + 1.0e-12
    assert ess.ess_frac >= 0.74
    se_w = float(np.std(w_term, ddof=1) / math.sqrt(n_traj))
    assert abs(ess.mean_weight - 1.0) < 2.5 * se_w

    # 3. Full post-intervention accumulation is unbiased (< 2.5 SE); truncating B_t biases > 5 SE.
    v_exact = _solve_mdp_exact_values(mdp)
    exact_e_ret = mdp.init_state_probs @ v_exact[0]  # [4]
    for seat in range(4):
        est_vec = w_term * returns_full[:, seat]
        mean_est = float(np.mean(est_vec))
        se_est = float(np.std(est_vec, ddof=1) / math.sqrt(n_traj))
        assert abs(mean_est - float(exact_e_ret[seat])) < 2.5 * se_est

    d_trunc_b = (1.0 - state_tbl.a_cum) + b_trunc_only
    w_trunc_b = 1.0 / d_trunc_b
    est_trunc_b = w_trunc_b * returns_full[:, 0]
    se_tb = float(np.std(est_trunc_b, ddof=1) / math.sqrt(n_traj))
    z_trunc_b = abs(float(np.mean(est_trunc_b)) - float(exact_e_ret[0])) / se_tb
    assert z_trunc_b > 5.0
    se_wtb = float(np.std(w_trunc_b, ddof=1) / math.sqrt(n_traj))
    assert abs(float(np.mean(w_trunc_b)) - 1.0) / se_wtb > 10.0

    # Verify exact Lean Theorem 83(b) pointwise post-intervention truncation residuals.
    d_trunc_both = (1.0 - a_trunc_both) + b_trunc_both
    np.testing.assert_allclose(state_tbl.d_cum - d_trunc_b, post_res_b, atol=1.0e-14)
    np.testing.assert_allclose(state_tbl.d_cum - d_trunc_both, post_res_both, atol=1.0e-14)
    has_post_b = post_res_b > 1.0e-12
    assert int(np.sum(has_post_b)) > 2_000
    assert bool(np.all(d_trunc_b[has_post_b] < state_tbl.d_cum[has_post_b]))
    has_post_ne = np.abs(post_res_both) > 1.0e-12
    assert int(np.sum(has_post_ne)) > 2_000
    assert bool(np.all(d_trunc_both[has_post_ne] != state_tbl.d_cum[has_post_ne]))

    # 4. Conditional chunk correction `D_segment` (§4.4) recovers exact mid-match continuation.
    w_seg = state_tbl.w_seg
    d_seg = state_tbl.d_seg
    assert bool(np.all(w_seg > 0.0))
    assert float(np.max(w_seg)) <= spec.max_weight + 1.0e-12

    # Unspent tables at generation boundary: exact conditional continuation expectation.
    unspent = ~spent_at_split
    n_unsp = int(np.sum(unspent))
    assert n_unsp > 40_000
    a_start_val = float(state_tbl.a_start[unspent][0])
    assert a_start_val > 0.0
    assert float(np.max(w_seg[unspent])) <= (1.0 - a_start_val) / (1.0 - spec.eps) + 1.0e-12
    se_wseg = float(np.std(w_seg[unspent], ddof=1) / math.sqrt(n_unsp))
    assert abs(float(np.mean(w_seg[unspent])) - 1.0) < 2.5 * se_wseg

    # Centered continuation residual: `E[W_seg * Y_cont - V(t_split, S_split) | unspent] == 0`.
    for seat in range(4):
        true_cond_v = v_exact[t_split, state_at_split[unspent], seat]
        err_vec = w_seg[unspent] * returns_cont[unspent, seat] - true_cond_v
        se_c = float(np.std(err_vec, ddof=1) / math.sqrt(n_unsp))
        assert abs(float(np.mean(err_vec))) < 2.5 * se_c

    # Already-spent tables at generation boundary: exact D_seg == W_seg == 1.0 & ordinary play.
    assert int(np.sum(spent_at_split)) > 1_000
    np.testing.assert_allclose(d_seg[spent_at_split], 1.0, atol=1.0e-15)
    np.testing.assert_allclose(w_seg[spent_at_split], 1.0, atol=1.0e-15)
    err_spent = (
        returns_cont[spent_at_split, 0] - v_exact[t_split, state_at_split[spent_at_split], 0]
    )
    se_sp = float(np.std(err_spent, ddof=1) / math.sqrt(int(np.sum(spent_at_split))))
    assert abs(float(np.mean(err_spent))) < 2.5 * se_sp

    # 5. Physical-table persistence across kyoku/compaction/serialization; reset ONLY on hanchan_done.
    small = TableExplorationState.init(6, np.random.default_rng(77), spec)
    small = step_table_scheduler(
        small,
        np.array([0, 1, 2, 3, -1, 0], dtype=np.int64),
        np.full(6, math.log(0.4)),
        np.full(6, math.log(0.1)),
        np.array([0, 1, -1, 0, -1, 1], dtype=np.int64),
    ).state
    restored = TableExplorationState.from_dict(small.to_dict())
    np.testing.assert_allclose(restored.u_draw, small.u_draw, atol=0.0)
    np.testing.assert_allclose(restored.a_cum, small.a_cum, atol=0.0)
    np.testing.assert_allclose(restored.b_cum, small.b_cum, atol=0.0)
    np.testing.assert_array_equal(restored.cat_k, small.cat_k)

    perm = np.array([5, 3, 1, 4, 2, 0], dtype=np.intp)
    reordered = small.reorder(perm)
    np.testing.assert_allclose(reordered.u_draw, small.u_draw[perm], atol=0.0)
    np.testing.assert_allclose(reordered.b_cum, small.b_cum[perm], atol=0.0)

    done_mask = np.array([False, True, False, False, True, False], dtype=bool)
    after_reset = reset_completed_tables(small, done_mask, np.random.default_rng(99))
    keep_mask = ~done_mask
    np.testing.assert_allclose(after_reset.u_draw[keep_mask], small.u_draw[keep_mask], atol=0.0)
    np.testing.assert_allclose(after_reset.a_cum[keep_mask], small.a_cum[keep_mask], atol=0.0)
    np.testing.assert_allclose(after_reset.b_cum[keep_mask], small.b_cum[keep_mask], atol=0.0)
    np.testing.assert_array_equal(after_reset.cat_k[keep_mask], small.cat_k[keep_mask])
    np.testing.assert_allclose(after_reset.a_cum[done_mask], 0.0, atol=0.0)
    np.testing.assert_allclose(after_reset.b_cum[done_mask], 0.0, atol=0.0)
    np.testing.assert_array_equal(after_reset.cat_k[done_mask], 0)
    assert not bool(np.any(after_reset.intervened[done_mask]))

    # 6. Ineligible steps (`CAT_NONE`) leave A_t, B_t, cat_k, and intervened strictly unchanged.
    inelig_res = step_table_scheduler(
        small,
        np.full(6, CAT_NONE, dtype=np.int64),
        np.full(6, -np.inf),
        np.full(6, -np.inf),
        np.full(6, -1, dtype=np.int64),
    )
    np.testing.assert_allclose(inelig_res.alpha_t, 0.0, atol=0.0)
    np.testing.assert_allclose(inelig_res.h_actual, 0.0, atol=0.0)
    assert not bool(np.any(inelig_res.trigger_now))
    np.testing.assert_allclose(inelig_res.state.a_cum, small.a_cum, atol=0.0)
    np.testing.assert_allclose(inelig_res.state.b_cum, small.b_cum, atol=0.0)
    np.testing.assert_array_equal(inelig_res.state.cat_k, small.cat_k)
    np.testing.assert_array_equal(inelig_res.state.intervened, small.intervened)


def test_thm85_86_rao_blackwell_rare_riichi_gate_and_fisher_fd() -> None:
    """Test 2: 60k-trajectory partial-mass (m=0.35, p=0.02) RB estimator + Thm 86 FD check."""
    # Part A: 60,000-trajectory Monte Carlo on partial-mass (m=0.35, p=0.02) rare Riichi gate.
    n_traj = 60_000
    spec = CategoryBudgetSpec()
    m_rii = 0.35
    p_rii = 0.02
    pi0_rii = np.array(
        [m_rii * (1.0 - p_rii), m_rii * p_rii, 0.30, 0.20, 0.15],
        dtype=np.float64,
    )
    mask_g0_rii = np.array([True, False, False, False, False], dtype=bool)
    mask_g1_rii = np.array([False, True, False, False, False], dtype=bool)
    gate_rii = build_balanced_gate_policy(pi0_rii, mask_g0_rii, mask_g1_rii)
    b_rii, m_out, p_out, z_out = gate_rii
    assert math.isclose(float(m_out), m_rii, abs_tol=1.0e-15)
    assert math.isclose(float(p_out), p_rii, abs_tol=1.0e-15)
    assert math.isclose(float(z_out), math.log(p_rii / (1.0 - p_rii)), abs_tol=1.0e-14)
    assert math.isclose(float(gate_rii.H), m_rii * p_rii * (1.0 - p_rii), abs_tol=1.0e-15)
    np.testing.assert_allclose(b_rii, [0.5, 0.5, 0.0, 0.0, 0.0], atol=1.0e-15)

    # Surrounding steps (t=0 Call/Pass, t=2 Kan) ensure non-trivial multi-step D_T & psi_t.
    pi0_other = np.array([0.45, 0.15, 0.25, 0.15], dtype=np.float64)
    m0_oth = np.array([True, False, False, False], dtype=bool)
    m1_oth = np.array([False, True, False, False], dtype=bool)
    gate_oth = build_balanced_gate_policy(pi0_other, m0_oth, m1_oth)

    rng = np.random.default_rng(8586)
    tbl = TableExplorationState.init(n_traj, rng, spec)
    alpha_hist = np.zeros((n_traj, 3), dtype=np.float64)
    l_hist = np.zeros((n_traj, 3), dtype=np.float64)
    trig_hist = np.zeros((n_traj, 3), dtype=bool)
    grp_hist = np.full((n_traj, 3), -1, dtype=np.int64)
    act_hist = np.zeros((n_traj, 3), dtype=np.int64)

    step_cfgs = [
        (CAT_CALL_PASS, pi0_other, gate_oth),
        (CAT_RIICHI_DAMA, pi0_rii, gate_rii),
        (CAT_KAN, pi0_other, gate_oth),
    ]
    for t, (cat_id, pi0_t, gate_t) in enumerate(step_cfgs):
        cat_vec = np.full((n_traj,), cat_id, dtype=np.int64)
        q_pre = query_table_intervention(tbl, cat_vec)
        probs = np.where(q_pre.trigger_now[:, None], gate_t.b[None, :], pi0_t[None, :])
        acts = _sample_categorical_batch(rng, probs)
        grp = np.where(acts == 0, 0, np.where(acts == 1, 1, -1))
        res = step_table_scheduler(
            tbl,
            cat_vec,
            np.full((n_traj,), float(gate_t.log_pi0_g0)),
            np.full((n_traj,), float(gate_t.log_pi0_g1)),
            grp,
        )
        tbl = res.state
        alpha_hist[:, t] = res.alpha_t
        l_hist[:, t] = res.l_t
        trig_hist[:, t] = res.trigger_now
        grp_hist[:, t] = grp
        act_hist[:, t] = acts

    # Action-value model for t*=1: Q_G1 - Q_G0 = 0.65 (independent of t=0,2 noise in expectation).
    q_rii_true = np.array([0.20, 0.85, 0.30, 0.10, -0.05], dtype=np.float64)
    r_other_0 = np.array([0.05, -0.05, 0.02, -0.02], dtype=np.float64)
    r_other_2 = np.array([-0.03, 0.06, 0.01, -0.01], dtype=np.float64)
    y_return = (
        r_other_0[act_hist[:, 0]]
        + q_rii_true[act_hist[:, 1]]
        + r_other_2[act_hist[:, 2]]
        + rng.normal(0.0, 0.15, size=n_traj)
    )
    baseline = 0.35 + 0.5 * r_other_0[act_hist[:, 0]]  # Action-independent pre-t* baseline B.

    psi = compute_intervention_responsibilities(alpha_hist, l_hist, tbl.d_cum)
    assert bool(np.all(psi >= 0.0))
    assert float(np.max(np.sum(psi, axis=1))) <= 1.0 + 1.0e-12

    # Verify ordinary non-intervened trajectories contribute strictly positive psi_t*.
    ord_in_gate = (~tbl.intervened) & ((grp_hist[:, 1] == 0) | (grp_hist[:, 1] == 1))
    assert int(np.sum(ord_in_gate)) > 10_000
    assert float(np.min(psi[ord_in_gate, 1])) > 0.0

    delta_hat_1 = compute_balanced_gate_delta_hat(grp_hist[:, 1], y_return, baseline)
    est_rb = psi[:, 1] * delta_hat_1
    est_ind = trig_hist[:, 1].astype(np.float64) * delta_hat_1

    alpha_rii = spec.riichi_dama * spec.h_g
    exact_target = alpha_rii * (q_rii_true[1] - q_rii_true[0])
    se_rb = float(np.std(est_rb, ddof=1) / math.sqrt(n_traj))
    se_ind = float(np.std(est_ind, ddof=1) / math.sqrt(n_traj))
    assert abs(float(np.mean(est_rb)) - exact_target) < 2.5 * se_rb
    assert abs(float(np.mean(est_ind)) - exact_target) < 2.5 * se_ind

    # Rao-Blackwell strictly reduces variance vs indicator-only estimator.
    var_rb = float(np.var(est_rb, ddof=1))
    var_ind = float(np.var(est_ind, ddof=1))
    assert var_rb < 0.75 * var_ind

    # Part B: Exact finite-difference check of Theorem 86 on multi-action partial gate.
    mg0 = np.array([True, True, False, False, False, False], dtype=bool)
    mg1 = np.array([False, False, True, True, False, False], dtype=bool)
    c0 = np.array([0.35, 0.65, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c1 = np.array([0.0, 0.0, 0.25, 0.75, 0.0, 0.0], dtype=np.float64)
    pi_out = np.array([0.0, 0.0, 0.0, 0.0, 0.40, 0.25], dtype=np.float64)
    q_vec = np.array([-0.40, 0.20, 0.90, 0.30, 0.15, -0.25], dtype=np.float64)
    z0 = math.log(p_rii / (1.0 - p_rii))

    pi_z0 = partial_gate_policy_from_z(z0, m_rii, c0, c1, pi_out, mg0, mg1)
    assert math.isclose(float(np.sum(pi_z0)), 1.0, abs_tol=1.0e-15)
    gate_multi = build_balanced_gate_policy(pi_z0, mg0, mg1)
    assert math.isclose(float(gate_multi.m), m_rii, abs_tol=1.0e-15)
    assert math.isclose(float(gate_multi.p), p_rii, abs_tol=1.0e-15)
    assert math.isclose(float(gate_multi.z), z0, abs_tol=1.0e-14)

    q_g0 = float(np.sum(c0 * q_vec))
    q_g1 = float(np.sum(c1 * q_vec))
    exact_h = m_rii * p_rii * (1.0 - p_rii)

    def obj_j(z_val: float) -> float:
        return float(
            np.dot(partial_gate_policy_from_z(z_val, m_rii, c0, c1, pi_out, mg0, mg1), q_vec)
        )

    fd_dj_dz = _fourth_order_fd(obj_j, z0)
    assert abs(fd_dj_dz - exact_h * (q_g1 - q_g0)) < 1.0e-10

    score_z0 = partial_gate_score(mg0, mg1, p_rii)
    for a_idx in range(6):

        def log_pi_a(z_val: float, idx: int = a_idx) -> float:
            return math.log(
                float(partial_gate_policy_from_z(z_val, m_rii, c0, c1, pi_out, mg0, mg1)[idx])
            )

        assert abs(_fourth_order_fd(log_pi_a, z0) - float(score_z0[a_idx])) < 1.0e-10

    assert abs(float(np.dot(pi_z0, score_z0))) < 1.0e-14
    fisher_z = float(np.dot(pi_z0, score_z0 * score_z0))
    assert abs(fisher_z - exact_h) < 1.0e-14
    assert abs(fisher_z - float(gate_multi.fisher)) < 1.0e-14
    assert abs(fd_dj_dz / fisher_z - (q_g1 - q_g0)) < 1.0e-10


def test_thm87_reverse_kl_gate_derivative_singleton_and_no_double_count() -> None:
    """Test 3: Exact Thm 87 FD check on Call/Pass & Riichi/Dama + §5.4 interpolation identity."""
    # Case 1: Multi-action Call/Pass (`|G1|=4` calls, `|G0|=1` pass, `|out|=2`, so K1 != 0, K0 == 0).
    mg0_cp = np.array([True, False, False, False, False, False, False], dtype=bool)
    mg1_cp = np.array([False, True, True, True, True, False, False], dtype=bool)
    m_cp, m_ref_cp = 0.62, 0.54
    p_cp, p_ref_cp = 0.18, 0.31
    z_cp = math.log(p_cp / (1.0 - p_cp))
    z_ref_cp = math.log(p_ref_cp / (1.0 - p_ref_cp))

    c0_cp = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c1_cp = np.array([0.0, 0.45, 0.25, 0.20, 0.10, 0.0, 0.0], dtype=np.float64)
    c1_ref_cp = np.array([0.0, 0.15, 0.30, 0.25, 0.30, 0.0, 0.0], dtype=np.float64)
    out_cp = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.16], dtype=np.float64)
    out_ref_cp = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.26, 0.20], dtype=np.float64)
    pi_ref_cp = partial_gate_policy_from_z(
        z_ref_cp, m_ref_cp, c0_cp, c1_ref_cp, out_ref_cp, mg0_cp, mg1_cp
    )

    def kl_cp(z_val: float) -> float:
        pi_z = partial_gate_policy_from_z(z_val, m_cp, c0_cp, c1_cp, out_cp, mg0_cp, mg1_cp)
        return float(np.sum(pi_z * (np.log(pi_z) - np.log(pi_ref_cp))))

    k0_cp = float(compute_within_group_kl(c0_cp[mg0_cp], c0_cp[mg0_cp]))
    k1_cp = float(compute_within_group_kl(c1_cp[mg1_cp], c1_ref_cp[mg1_cp]))
    assert k0_cp == 0.0
    assert k1_cp > 0.10

    pi_cp = partial_gate_policy_from_z(z_cp, m_cp, c0_cp, c1_cp, out_cp, mg0_cp, mg1_cp)
    k_gate_cp = float(
        compute_rnad_gate_kl_term(
            z_cp, z_ref_cp, pi_cp[mg0_cp], pi_cp[mg1_cp], pi_ref_cp[mg0_cp], pi_ref_cp[mg1_cp]
        )
    )
    # Masked full-vector form must give the identical K_gate.
    k_gate_cp_masked = float(
        compute_rnad_gate_kl_term(
            z_cp,
            z_ref_cp,
            np.where(mg0_cp, pi_cp, 0.0),
            np.where(mg1_cp, pi_cp, 0.0),
            np.where(mg0_cp, pi_ref_cp, 0.0),
            np.where(mg1_cp, pi_ref_cp, 0.0),
        )
    )
    assert abs(k_gate_cp - k_gate_cp_masked) < 1.0e-15
    assert abs(k_gate_cp - ((z_cp - z_ref_cp) + k1_cp - k0_cp)) < 1.0e-14

    h_cp = m_cp * p_cp * (1.0 - p_cp)
    fd_kl_cp = _fourth_order_fd(kl_cp, z_cp)
    assert abs(fd_kl_cp - h_cp * k_gate_cp) < 1.0e-10
    # Dropping K1 - K0 fails by exactly H * |K1 - K0|.
    assert abs((fd_kl_cp - h_cp * (z_cp - z_ref_cp)) - h_cp * k1_cp) < 1.0e-10

    # Case 2: Both G0 and G1 multi-action (K0 != 0 and K1 != 0).
    mg0_m = np.array([True, True, False, False, False], dtype=bool)
    mg1_m = np.array([False, False, True, True, False], dtype=bool)
    c0_m = np.array([0.80, 0.20, 0.0, 0.0, 0.0], dtype=np.float64)
    c0_rm = np.array([0.30, 0.70, 0.0, 0.0, 0.0], dtype=np.float64)
    c1_m = np.array([0.0, 0.0, 0.25, 0.75, 0.0], dtype=np.float64)
    c1_rm = np.array([0.0, 0.0, 0.60, 0.40, 0.0], dtype=np.float64)
    out_m = np.array([0.0, 0.0, 0.0, 0.0, 0.45], dtype=np.float64)
    out_rm = np.array([0.0, 0.0, 0.0, 0.0, 0.35], dtype=np.float64)
    m_m, m_rm = 0.55, 0.65
    z_m, z_rm = -0.8, 0.4
    p_m = 1.0 / (1.0 + math.exp(-z_m))
    pi_rm = partial_gate_policy_from_z(z_rm, m_rm, c0_rm, c1_rm, out_rm, mg0_m, mg1_m)

    def kl_m(z_val: float) -> float:
        pi_z = partial_gate_policy_from_z(z_val, m_m, c0_m, c1_m, out_m, mg0_m, mg1_m)
        return float(np.sum(pi_z * (np.log(pi_z) - np.log(pi_rm))))

    k_gate_m = float(
        compute_rnad_gate_kl_term(z_m, z_rm, c0_m[mg0_m], c1_m[mg1_m], c0_rm[mg0_m], c1_rm[mg1_m])
    )
    assert abs(_fourth_order_fd(kl_m, z_m) - m_m * p_m * (1.0 - p_m) * k_gate_m) < 1.0e-10

    # Case 3: Singleton Riichi/Dama pair (`|G0| = |G1| = 1`): exact K0 = K1 = 0.
    mg0_rd = np.array([True, False, False, False], dtype=bool)
    mg1_rd = np.array([False, True, False, False], dtype=bool)
    c0_rd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c1_rd = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    out_rd = np.array([0.0, 0.0, 0.40, 0.25], dtype=np.float64)
    out_rrd = np.array([0.0, 0.0, 0.35, 0.20], dtype=np.float64)
    m_rd, m_rrd = 0.35, 0.45
    z_rd, z_rrd = -3.2, -1.5
    p_rd = 1.0 / (1.0 + math.exp(-z_rd))
    pi_rd = partial_gate_policy_from_z(z_rd, m_rd, c0_rd, c1_rd, out_rd, mg0_rd, mg1_rd)
    pi_rrd = partial_gate_policy_from_z(z_rrd, m_rrd, c0_rd, c1_rd, out_rrd, mg0_rd, mg1_rd)

    assert float(compute_within_group_kl(pi_rd[mg0_rd], pi_rrd[mg0_rd])) == 0.0
    assert float(compute_within_group_kl(pi_rd[mg1_rd], pi_rrd[mg1_rd])) == 0.0
    assert float(compute_within_group_kl(float(pi_rd[0]), float(pi_rrd[0]))) == 0.0
    k_gate_rd = float(
        compute_rnad_gate_kl_term(
            z_rd, z_rrd, pi_rd[mg0_rd], pi_rd[mg1_rd], pi_rrd[mg0_rd], pi_rrd[mg1_rd]
        )
    )
    assert abs(k_gate_rd - (z_rd - z_rrd)) < 1.0e-15

    def kl_rd(z_val: float) -> float:
        pi_z = partial_gate_policy_from_z(z_val, m_rd, c0_rd, c1_rd, out_rd, mg0_rd, mg1_rd)
        return float(np.sum(pi_z * (np.log(pi_z) - np.log(pi_rrd))))

    assert (
        abs(_fourth_order_fd(kl_rd, z_rd) - m_rd * p_rd * (1.0 - p_rd) * (z_rd - z_rrd)) < 1.0e-10
    )

    # Part B: Exact §5.4 non-double-counting interpolation identity (< 1e-12) across 1,000 random points.
    rng = np.random.default_rng(8700)
    n_pts = 1000
    alpha = rng.uniform(0.0, 0.25, size=n_pts)
    m_arr = rng.uniform(0.05, 1.0, size=n_pts)
    p_arr = rng.uniform(0.005, 0.995, size=n_pts)
    d_prod = rng.normal(0.0, 1.5, size=n_pts)
    d_term = rng.normal(0.0, 1.5, size=n_pts)
    kg_arr = rng.normal(0.0, 2.0, size=n_pts)
    beta_kl = 0.07
    kappa = 0.85
    c_scale = 0.25

    h_arr = m_arr * p_arr * (1.0 - p_arr)
    g_base = h_arr * (d_prod - beta_kl * kg_arr)
    g_extra = compute_gate_gradient_replacement(
        alpha, m_arr, p_arr, d_term, d_prod, kg_arr, beta_kl, kappa=kappa, c_scale=c_scale
    )
    lhs = g_base + g_extra
    rhs = (1.0 - kappa * alpha) * h_arr * (d_prod - beta_kl * kg_arr) + (
        kappa * alpha * c_scale * (d_term - beta_kl * kg_arr)
    )
    assert float(np.max(np.abs(lhs - rhs))) < 1.0e-12

    # Equilibrium fixed-point preservation: `Delta_prod == Delta_term == beta * K_gate => g_extra == 0`.
    d_eq = beta_kl * kg_arr
    g_eq = compute_gate_gradient_replacement(
        alpha, m_arr, p_arr, d_eq, d_eq, kg_arr, beta_kl, kappa=kappa, c_scale=c_scale
    )
    assert float(np.max(np.abs(g_eq))) < 1.0e-14


def test_thm88_prefix_semi_mdp_gae_and_external_ppo_weighting() -> None:
    """Test 4: 60k-traj prefix-weighted 4-seat semi-MDP GAE + external vs internal PPO clipping."""
    # Part A: Exact Lean Theorem 88(b) 2-trajectory counterexample for internal vs external clipping.
    p2 = np.array([0.5, 0.5], dtype=np.float64)
    q2 = np.array([3.0 / 8.0, 5.0 / 8.0], dtype=np.float64)
    w2 = p2 / q2  # (4/3, 4/5)
    a2 = np.array([1.0, 1.0], dtype=np.float64)
    zeros2 = np.zeros((2,), dtype=np.float64)

    ext_res = compute_corrected_ppo_surrogate(
        logp_theta=zeros2,
        logp_pi0=zeros2,
        advantages=a2,
        w_traj=w2,
        clip_eps=0.2,
        adv_clamp=1.0,
        kl_pi_ref=zeros2,
        w_prefix=w2,
        beta_kl=0.0,
        norm_denom=1.0,
    )
    e_q_ext = float(np.sum(q2 * (-ext_res.per_step_pg)))
    e_p0_true = float(np.sum(p2 * np.clip(a2, -1.0, 1.0)))
    e_q_push_inside = float(np.sum(q2 * np.clip(w2 * a2, -1.0, 1.0)))
    assert abs(e_q_ext - e_p0_true) < 1.0e-15
    assert abs((e_q_push_inside - e_p0_true) - (-1.0 / 8.0)) < 1.0e-15

    # Part B: 60,000-trajectory 4-seat semi-MDP GAE & four-policy PPO surrogate verification.
    # Use 20 steps (5 decisions per seat) with rare late strategic gates (p=0.005) and dedicated
    # early/late categories (total eps=0.25, matching Report #5 §2.3) so late-match weight noise
    # clearly separates prefix-weighted GAE variance from terminal W_T variance.
    base_mdp = _make_four_seat_mdp(horizon=20)
    pi0_rare = base_mdp.pi0.copy()
    for t in range(4, base_mdp.horizon):
        for s in range(base_mdp.n_states):
            m_late = 0.50
            p_late = 0.005
            pi0_rare[t, s] = [m_late * (1.0 - p_late), m_late * p_late, 0.25, 0.25]
    cat_sched = np.array([0, 1, 0, 1] + [2, 3] * 8, dtype=np.int64)
    mdp = _FourSeatMdp(
        horizon=base_mdp.horizon,
        n_states=base_mdp.n_states,
        n_actions=base_mdp.n_actions,
        cat_by_step=cat_sched,
        seat_by_step=base_mdp.seat_by_step,
        pi0=pi0_rare,
        trans=base_mdp.trans,
        step_reward=base_mdp.step_reward,
        term_reward=base_mdp.term_reward,
        init_state_probs=base_mdp.init_state_probs,
    )
    spec = CategoryBudgetSpec(
        eps_cats=(0.04, 0.04, 0.085, 0.085),
        h_cats=(0.50, 0.50, 0.35, 0.35),
        names=("early_a", "early_b", "late_a", "late_b"),
    )
    assert math.isclose(spec.eps, 0.25, abs_tol=1.0e-15)
    n_traj = 60_000
    gamma_kyoku = 0.90
    lam_gae = 0.70
    gl_step = gamma_kyoku * lam_gae

    # Exact semi-MDP gamma-discounted critic with mild realistic error (TD residuals nonzero).
    p_step = np.einsum("tij,tijk->tik", mdp.pi0, mdp.trans)  # [T, S, S]
    r_step_exp = np.einsum("tij,tijl->til", mdp.pi0, mdp.step_reward)  # [T, S, 4]
    v_semi = np.zeros((mdp.horizon + 1, mdp.n_states, 4), dtype=np.float64)
    for t in range(mdp.horizon - 1, -1, -1):
        seat = int(mdp.seat_by_step[t])
        t_next = t + 4
        t_end = min(t_next, mdp.horizon)
        cont = (
            gamma_kyoku * v_semi[t_next, :, seat]
            if t_next < mdp.horizon
            else mdp.term_reward[:, seat].copy()
        )
        for u in range(t_end - 1, t, -1):
            cont = r_step_exp[u, :, seat] + p_step[u] @ cont
        v_semi[t, :, seat] = r_step_exp[t, :, seat] + p_step[t] @ cont
    rng_v = np.random.default_rng(8801)
    v_hat = 0.95 * v_semi + rng_v.normal(0.0, 0.03, size=v_semi.shape)
    v_hat[mdp.horizon] = 0.0  # Terminal bootstrap is identically 0.

    # Seat `i` acts at `t = i, i + 4, ..., i + 16` (5 genuine decisions per seat).
    # Policy score feature `f(t, s, a)` = `1[a == 1] - pi0(1 | t, s)` (zero-mean gate logit score).
    score_table = np.zeros((mdp.horizon, mdp.n_states, mdp.n_actions), dtype=np.float64)
    for t in range(mdp.horizon):
        for s in range(mdp.n_states):
            score_table[t, s] = (np.arange(mdp.n_actions) == 1).astype(np.float64) - mdp.pi0[
                t, s, 1
            ]

    # Exact forward state distribution `rho[t, s] = P_{p0}(S_t = s)`.
    rho = np.zeros((mdp.horizon + 1, mdp.n_states), dtype=np.float64)
    rho[0] = mdp.init_state_probs
    for t in range(mdp.horizon):
        rho[t + 1] = rho[t] @ p_step[t]

    e_delta_sa = np.zeros((mdp.horizon, mdp.n_states, mdp.n_actions), dtype=np.float64)
    e_gae_sa = np.zeros((mdp.horizon, mdp.n_states, mdp.n_actions), dtype=np.float64)
    # Work backward from `t = T - 1` down to `0`.
    for t in range(mdp.horizon - 1, -1, -1):
        seat = int(mdp.seat_by_step[t])
        t_next = t + 4
        t_end = min(t_next, mdp.horizon)
        # Compute expected cumulative seat reward over steps `u = t+1 .. t_end-1` + bootstrap at `t_end`,
        # starting from state `s'` at time `t + 1`.
        cont_val = (
            gamma_kyoku * v_hat[t_next, :, seat]
            if t_next < mdp.horizon
            else mdp.term_reward[:, seat].copy()
        )
        for u in range(t_end - 1, t, -1):
            cont_val = r_step_exp[u, :, seat] + p_step[u] @ cont_val
        e_delta_sa[t] = (
            mdp.step_reward[t, :, :, seat] + mdp.trans[t] @ cont_val - v_hat[t, :, seat][:, None]
        )

        if t_next < mdp.horizon:
            # Propagate `E[A_{t_next} | S_{t_next}]` backward to `t + 1`.
            a_next_state = np.sum(mdp.pi0[t_next] * e_gae_sa[t_next], axis=-1)
            for u in range(t_next - 1, t, -1):
                a_next_state = p_step[u] @ a_next_state
            e_gae_sa[t] = e_delta_sa[t] + gl_step * (mdp.trans[t] @ a_next_state)
        else:
            e_gae_sa[t] = e_delta_sa[t]

    exact_gae_grad = np.einsum(
        "ts,tsa,tsa,tsa->t", rho[: mdp.horizon], mdp.pi0, score_table, e_gae_sa
    )

    # Also build separate `pi_theta` and `pi_ref` to test four-policy PPO surrogate & reverse-KL.
    logits_0 = np.log(mdp.pi0)
    rng_pol = np.random.default_rng(8802)
    logits_th = logits_0 + rng_pol.normal(0.0, 0.22, size=logits_0.shape)
    logits_ref = logits_0 + rng_pol.normal(0.0, 0.18, size=logits_0.shape)

    def _softmax(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=-1, keepdims=True)

    pi_th = _softmax(logits_th)
    pi_ref = _softmax(logits_ref)
    kl_table = np.sum(pi_th * (np.log(pi_th) - np.log(pi_ref)), axis=-1)  # [T, S]
    exact_kl_mean = float(np.mean(np.sum(rho[: mdp.horizon] * kl_table, axis=-1)))

    # Simulate 60,000 trajectories under single-intervention scheduler.
    mask_g0 = np.array([True, False, False, False], dtype=bool)
    mask_g1 = np.array([False, True, False, False], dtype=bool)
    b_pol = np.zeros_like(mdp.pi0)
    log_g0_tab = np.zeros((mdp.horizon, mdp.n_states), dtype=np.float64)
    log_g1_tab = np.zeros((mdp.horizon, mdp.n_states), dtype=np.float64)
    for t in range(mdp.horizon):
        for s in range(mdp.n_states):
            gt = build_balanced_gate_policy(mdp.pi0[t, s], mask_g0, mask_g1)
            b_pol[t, s] = gt.b
            log_g0_tab[t, s] = float(gt.log_pi0_g0)
            log_g1_tab[t, s] = float(gt.log_pi0_g1)

    rng = np.random.default_rng(8803)
    tbl = TableExplorationState.init(n_traj, rng, spec)
    states_hist = np.zeros((n_traj, mdp.horizon + 1), dtype=np.int64)
    actions_hist = np.zeros((n_traj, mdp.horizon), dtype=np.int64)
    w_before_hist = np.zeros((n_traj, mdp.horizon), dtype=np.float64)
    w_after_hist = np.zeros((n_traj, mdp.horizon), dtype=np.float64)
    step_r_hist = np.zeros((n_traj, mdp.horizon, 4), dtype=np.float64)

    cur_s = _sample_categorical_batch(rng, np.broadcast_to(mdp.init_state_probs, (n_traj, 4)))
    states_hist[:, 0] = cur_s
    for t in range(mdp.horizon):
        cat_vec = np.full((n_traj,), int(mdp.cat_by_step[t]), dtype=np.int64)
        q_pre = query_table_intervention(tbl, cat_vec)
        probs = np.where(q_pre.trigger_now[:, None], b_pol[t, cur_s], mdp.pi0[t, cur_s])
        acts = _sample_categorical_batch(rng, probs)
        grp = np.where(acts == 0, 0, np.where(acts == 1, 1, -1))
        res = step_table_scheduler(tbl, cat_vec, log_g0_tab[t, cur_s], log_g1_tab[t, cur_s], grp)
        tbl = res.state
        actions_hist[:, t] = acts
        w_before_hist[:, t] = res.w_prev
        w_after_hist[:, t] = res.w_t
        step_r_hist[:, t] = mdp.step_reward[t, cur_s, acts]
        cur_s = _sample_categorical_batch(rng, mdp.trans[t, cur_s, acts])
        states_hist[:, t + 1] = cur_s

    # Build 4-seat semi-MDP TD residuals `delta_t` and exact measurability prefix weights `W_{e_t}`.
    deltas = np.zeros((n_traj, mdp.horizon), dtype=np.float64)
    gamma_lam = np.zeros((n_traj, mdp.horizon), dtype=np.float64)
    w_prefix_e = np.zeros((n_traj, mdp.horizon), dtype=np.float64)
    seat_ids = np.broadcast_to(mdp.seat_by_step[None, :], (n_traj, mdp.horizon)).copy()

    for t in range(mdp.horizon):
        seat = int(mdp.seat_by_step[t])
        t_next = t + 4
        t_end = min(t_next, mdp.horizon)
        e_idx = t_end - 1  # Exact joint step after which `delta_t` is fully measurable.
        r_chunk = np.sum(step_r_hist[:, t:t_end, seat], axis=1)
        if t_next < mdp.horizon:
            boot = gamma_kyoku * v_hat[t_next, states_hist[:, t_next], seat]
            gamma_lam[:, t] = gl_step
        else:
            boot = mdp.term_reward[states_hist[:, mdp.horizon], seat]
            gamma_lam[:, t] = 0.0
        deltas[:, t] = r_chunk + boot - v_hat[t, states_hist[:, t], seat]
        w_prefix_e[:, t] = w_after_hist[:, e_idx]

    adv_prefix = compute_prefix_weighted_semi_mdp_gae(deltas, gamma_lam, w_prefix_e, seat_ids)
    adv_raw = compute_prefix_weighted_semi_mdp_gae(
        deltas, gamma_lam, np.ones_like(w_prefix_e), seat_ids
    )

    scores = np.empty((n_traj, mdp.horizon), dtype=np.float64)
    logp_th_arr = np.empty((n_traj, mdp.horizon), dtype=np.float64)
    logp_0_arr = np.empty((n_traj, mdp.horizon), dtype=np.float64)
    kl_arr = np.empty((n_traj, mdp.horizon), dtype=np.float64)
    for t in range(mdp.horizon):
        s_t = states_hist[:, t]
        a_t = actions_hist[:, t]
        scores[:, t] = score_table[t, s_t, a_t]
        logp_th_arr[:, t] = np.log(pi_th[t, s_t, a_t])
        logp_0_arr[:, t] = np.log(mdp.pi0[t, s_t, a_t])
        kl_arr[:, t] = kl_table[t, s_t]

    w_term = tbl.w_cum
    grad_prefix = scores * adv_prefix
    grad_term = w_term[:, None] * scores * adv_raw

    # Check unbiasedness on all 12 steps (all 4 seats) and strictly lower variance on early steps.
    for t in range(mdp.horizon):
        se_p = float(np.std(grad_prefix[:, t], ddof=1) / math.sqrt(n_traj))
        se_t = float(np.std(grad_term[:, t], ddof=1) / math.sqrt(n_traj))
        assert abs(float(np.mean(grad_prefix[:, t])) - float(exact_gae_grad[t])) < 2.5 * se_p
        assert abs(float(np.mean(grad_term[:, t])) - float(exact_gae_grad[t])) < 2.5 * se_t
    # Early decisions (t=0..3, one per seat) have strictly lower variance with prefix weights.
    for t_early in range(4):
        assert float(np.var(grad_prefix[:, t_early], ddof=1)) < float(
            np.var(grad_term[:, t_early], ddof=1)
        )

    # Verify four-policy PPO surrogate & reverse-KL weighting vs ground truth from an on-policy draw.
    clip_eps = 0.15
    adv_clamp = 0.50
    beta_kl = 0.05
    ppo_res = compute_corrected_ppo_surrogate(
        logp_theta=logp_th_arr,
        logp_pi0=logp_0_arr,
        advantages=adv_raw,
        w_traj=w_term,
        clip_eps=clip_eps,
        adv_clamp=adv_clamp,
        kl_pi_ref=kl_arr,
        w_prefix=w_before_hist,
        beta_kl=beta_kl,
        dual_clip=2.0,
    )

    # Prefix-weighted reverse-KL is unbiased (< 2.5 SE) and lower variance than terminal-weighted KL.
    kl_pref_per_traj = np.mean(w_before_hist * kl_arr, axis=1)
    kl_term_per_traj = np.mean(w_term[:, None] * kl_arr, axis=1)
    se_kl_p = float(np.std(kl_pref_per_traj, ddof=1) / math.sqrt(n_traj))
    assert abs(ppo_res.loss_kl - beta_kl * exact_kl_mean) < 2.5 * beta_kl * se_kl_p
    assert float(np.var(kl_pref_per_traj, ddof=1)) < float(np.var(kl_term_per_traj, ddof=1))

    # Independent high-precision on-policy reference (120k trajectories under pi_0) for nonlinear PPO.
    n_ref = 120_000
    rng_ref = np.random.default_rng(8804)
    s_ref = np.zeros((n_ref, mdp.horizon + 1), dtype=np.int64)
    a_ref = np.zeros((n_ref, mdp.horizon), dtype=np.int64)
    r_ref = np.zeros((n_ref, mdp.horizon, 4), dtype=np.float64)
    cs = _sample_categorical_batch(rng_ref, np.broadcast_to(mdp.init_state_probs, (n_ref, 4)))
    s_ref[:, 0] = cs
    for t in range(mdp.horizon):
        ac = _sample_categorical_batch(rng_ref, mdp.pi0[t, cs])
        a_ref[:, t] = ac
        r_ref[:, t] = mdp.step_reward[t, cs, ac]
        cs = _sample_categorical_batch(rng_ref, mdp.trans[t, cs, ac])
        s_ref[:, t + 1] = cs
    d_ref = np.zeros((n_ref, mdp.horizon), dtype=np.float64)
    gl_ref = np.zeros((n_ref, mdp.horizon), dtype=np.float64)
    for t in range(mdp.horizon):
        seat = int(mdp.seat_by_step[t])
        tn = t + 4
        te = min(tn, mdp.horizon)
        rc = np.sum(r_ref[:, t:te, seat], axis=1)
        if tn < mdp.horizon:
            bt = gamma_kyoku * v_hat[tn, s_ref[:, tn], seat]
            gl_ref[:, t] = gl_step
        else:
            bt = mdp.term_reward[s_ref[:, mdp.horizon], seat]
        d_ref[:, t] = rc + bt - v_hat[t, s_ref[:, t], seat]
    adv_ref = compute_prefix_weighted_semi_mdp_gae(
        d_ref,
        gl_ref,
        np.ones_like(d_ref),
        np.broadcast_to(mdp.seat_by_step[None, :], (n_ref, mdp.horizon)),
    )
    lp_th_ref = np.empty((n_ref, mdp.horizon), dtype=np.float64)
    lp_0_ref = np.empty((n_ref, mdp.horizon), dtype=np.float64)
    for t in range(mdp.horizon):
        lp_th_ref[:, t] = np.log(pi_th[t, s_ref[:, t], a_ref[:, t]])
        lp_0_ref[:, t] = np.log(mdp.pi0[t, s_ref[:, t], a_ref[:, t]])
    ref_ppo = compute_corrected_ppo_surrogate(
        logp_theta=lp_th_ref,
        logp_pi0=lp_0_ref,
        advantages=adv_ref,
        w_traj=np.ones((n_ref,), dtype=np.float64),
        clip_eps=clip_eps,
        adv_clamp=adv_clamp,
        kl_pi_ref=np.zeros_like(lp_th_ref),
        w_prefix=np.ones_like(lp_th_ref),
        beta_kl=0.0,
        dual_clip=2.0,
    )
    pg_per_traj = np.mean(ppo_res.per_step_pg, axis=1)
    ref_per_traj = np.mean(ref_ppo.per_step_pg, axis=1)
    se_diff = math.sqrt(
        float(np.var(pg_per_traj, ddof=1)) / n_traj + float(np.var(ref_per_traj, ddof=1)) / n_ref
    )
    assert abs(ppo_res.loss_pg - ref_ppo.loss_pg) < 2.5 * se_diff

    # Pushing W_T inside advantage clamp biases the surrogate (> 5 SE on shifted clamped advantage).
    # Use `adv_pos = adv_raw + 0.6` (mostly near the +0.5 clamp boundary) so nonlinearity bites hard.
    adv_shifted = adv_raw + 0.6
    adv_shifted_ref = adv_ref + 0.6
    ext_shift = compute_corrected_ppo_surrogate(
        logp_th_arr,
        logp_0_arr,
        adv_shifted,
        w_term,
        clip_eps,
        adv_clamp,
        kl_arr,
        w_before_hist,
        0.0,
    )
    ref_shift = compute_corrected_ppo_surrogate(
        lp_th_ref,
        lp_0_ref,
        adv_shifted_ref,
        np.ones((n_ref,), dtype=np.float64),
        clip_eps,
        adv_clamp,
        np.zeros_like(lp_th_ref),
        np.ones_like(lp_th_ref),
        0.0,
    )
    # Wrongly push W_T inside advantage clamp (pass w_traj=1 outside, w_term*adv inside).
    bad_inside = compute_corrected_ppo_surrogate(
        logp_th_arr,
        logp_0_arr,
        w_term[:, None] * adv_shifted,
        np.ones((n_traj,), dtype=np.float64),
        clip_eps,
        adv_clamp,
        kl_arr,
        w_before_hist,
        0.0,
    )
    # Wrongly clip W_T at 1.0.
    bad_clip_w = compute_corrected_ppo_surrogate(
        logp_th_arr,
        logp_0_arr,
        adv_shifted,
        np.minimum(w_term, 1.0),
        clip_eps,
        adv_clamp,
        kl_arr,
        w_before_hist,
        0.0,
    )
    se_s = math.sqrt(
        float(np.var(np.mean(ext_shift.per_step_pg, axis=1), ddof=1)) / n_traj
        + float(np.var(np.mean(ref_shift.per_step_pg, axis=1), ddof=1)) / n_ref
    )
    assert abs(ext_shift.loss_pg - ref_shift.loss_pg) < 2.5 * se_s
    se_bad_in = math.sqrt(
        float(np.var(np.mean(bad_inside.per_step_pg, axis=1), ddof=1)) / n_traj
        + float(np.var(np.mean(ref_shift.per_step_pg, axis=1), ddof=1)) / n_ref
    )
    assert abs(bad_inside.loss_pg - ref_shift.loss_pg) > 5.0 * se_bad_in
    se_bad_cw = math.sqrt(
        float(np.var(np.mean(bad_clip_w.per_step_pg, axis=1), ddof=1)) / n_traj
        + float(np.var(np.mean(ref_shift.per_step_pg, axis=1), ddof=1)) / n_ref
    )
    assert abs(bad_clip_w.loss_pg - ref_shift.loss_pg) > 5.0 * se_bad_cw

    # Forced-action pass-through (`valid_mask=False`) and `hanchan_done` reset in semi-MDP GAE.
    d_toy = np.array([1.0, 99.0, 2.0, 3.0, 5.0], dtype=np.float64)
    gl_toy = np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    w_toy = np.array([1.2, 1.0, 0.8, 1.0, 0.9], dtype=np.float64)
    seat_toy = np.array([0, 0, 0, 1, 0], dtype=np.int64)
    vm_toy = np.array([True, False, True, True, True], dtype=bool)
    done_toy = np.array([False, False, False, True, False], dtype=bool)
    adv_toy = compute_prefix_weighted_semi_mdp_gae(
        d_toy, gl_toy, w_toy, seat_toy, valid_mask=vm_toy, hanchan_done=done_toy
    )
    # Step 1 is forced (ignored); step 3 ends hanchan so step 4 does not bleed back into step 2!
    expected_toy = np.array(
        [1.2 * 1.0 + 0.5 * (0.8 * 2.0), 0.0, 0.8 * 2.0, 1.0 * 3.0, 0.9 * 5.0],
        dtype=np.float64,
    )
    np.testing.assert_allclose(adv_toy, expected_toy, atol=1.0e-15)


def test_strict_riichi_dama_pair_matcher_and_frozen_cohort() -> None:
    """Test 5: Strict Riichi/dama pair matcher (red-5 & provenance) + frozen-hanchan cohort."""
    # 1. Reject red-5 vs black-5 mismatch (both share face 4 = 5m!).
    # Candidates: dama red 0m (34), riichi black 5m (87+4=91), unrelated discard 1m (0), self-kan (37).
    cands_red_mismatch = np.array(
        [TILE37_RED_5M, ACTION_RIICHI_DISCARD_FIRST + 4, 0, ACTION_SELF_KAN_FIRST],
        dtype=np.int64,
    )
    m_red_mis = match_strict_riichi_dama_pairs(cands_red_mismatch)
    assert not bool(m_red_mis.eligible)
    assert m_red_mis.pairs == ()
    assert not bool(np.any(m_red_mis.mask_g0))
    assert not bool(np.any(m_red_mis.mask_g1))

    # Reverse red mismatch: dama black 5m (4) vs riichi red 0m (87+34=121).
    cands_red_mismatch_rev = np.array(
        [4, ACTION_RIICHI_DISCARD_FIRST + TILE37_RED_5M, 12],
        dtype=np.int64,
    )
    assert not bool(match_strict_riichi_dama_pairs(cands_red_mismatch_rev).eligible)

    # 2. Reject tedashi vs tsumogiri mismatch even when drawn_tile37 has identical face AND red flag!
    cands_prov_mis_1 = np.array([4, ACTION_RIICHI_TSUMOGIRI, 10], dtype=np.int64)
    assert not bool(
        match_strict_riichi_dama_pairs(cands_prov_mis_1, drawn_tile37=np.array(4)).eligible
    )
    cands_prov_mis_2 = np.array(
        [ACTION_TSUMOGIRI, ACTION_RIICHI_DISCARD_FIRST + 4, 10], dtype=np.int64
    )
    assert not bool(
        match_strict_riichi_dama_pairs(cands_prov_mis_2, drawn_tile37=np.array(4)).eligible
    )
    cands_prov_mis_red = np.array([TILE37_RED_5P, ACTION_RIICHI_TSUMOGIRI], dtype=np.int64)
    assert not bool(
        match_strict_riichi_dama_pairs(
            cands_prov_mis_red, drawn_tile37=np.array(TILE37_RED_5P)
        ).eligible
    )

    # 3. Accept exact matches: black-5 tedashi, red-5 tedashi, and tsumogiri (each strictly singleton).
    # Also include unmatched discards (0, 27) and self-kan (37) — must NEVER leak into G0 or G1!
    cands_multi = np.array(
        [
            0,  # 0: unmatched non-tenpai discard
            4,  # 1: dama black 5m (tedashi)
            TILE37_RED_5M,  # 2: dama red 0m (tedashi)
            ACTION_TSUMOGIRI,  # 3: dama tsumogiri
            ACTION_RIICHI_DISCARD_FIRST + 4,  # 4: riichi black 5m (tedashi)
            ACTION_RIICHI_DISCARD_FIRST + TILE37_RED_5M,  # 5: riichi red 0m (tedashi)
            ACTION_RIICHI_TSUMOGIRI,  # 6: riichi tsumogiri
            ACTION_SELF_KAN_FIRST,  # 7: unmatched kan
        ],
        dtype=np.int64,
    )
    pi0_multi = np.array([0.25, 0.10, 0.18, 0.05, 0.08, 0.22, 0.07, 0.05], dtype=np.float64)
    m_ok = match_strict_riichi_dama_pairs(
        cands_multi, pi0=pi0_multi, drawn_tile37=np.array(TILE37_RED_5S)
    )
    assert bool(m_ok.eligible)
    assert m_ok.pairs == ((1, 4), (2, 5), (3, 6))
    # Highest combined mass pair is (2, 5): 0.18 + 0.22 = 0.40 > (1, 4)=0.18 > (3, 6)=0.12.
    assert int(m_ok.selected_dama_slot) == 2
    assert int(m_ok.selected_riichi_slot) == 5
    assert int(np.sum(m_ok.mask_g0)) == 1
    assert int(np.sum(m_ok.mask_g1)) == 1
    assert bool(m_ok.mask_g0[2]) and bool(m_ok.mask_g1[5])
    # Unmatched actions (0, 7) are strictly excluded from all_dama/all_riichi.
    assert not bool(m_ok.all_dama_mask[0]) and not bool(m_ok.all_dama_mask[7])

    # 4. Exclude legal Tsumo turns by default (§2.4).
    cands_tsumo = np.array([4, ACTION_RIICHI_DISCARD_FIRST + 4, ACTION_TSUMO], dtype=np.int64)
    assert not bool(match_strict_riichi_dama_pairs(cands_tsumo).eligible)
    assert bool(match_strict_riichi_dama_pairs(cands_tsumo, exclude_win_turns=False).eligible)

    # 5. Explicit descriptor mode (batched [B=2, K=4]) rejecting red/provenance mismatches.
    faces_b = np.array([[4, 4, 4, 4], [13, 13, 13, 13]], dtype=np.int64)
    red_b = np.array([[False, True, False, False], [True, True, False, False]], dtype=bool)
    tsu_b = np.array([[False, False, True, False], [False, False, False, True]], dtype=bool)
    rii_b = np.array([[False, True, True, False], [False, True, False, True]], dtype=bool)
    # Row 0: slot 0 (black tedashi dama) vs slot 1 (red tedashi riichi) & slot 2 (black tsumogiri riichi) -> NO match!
    # Row 1: slot 0 (red tedashi dama) <-> slot 1 (red tedashi riichi) -> exact match!
    m_desc = match_strict_riichi_dama_pairs(
        face=faces_b, is_red=red_b, is_tsumogiri=tsu_b, is_riichi=rii_b
    )
    np.testing.assert_array_equal(m_desc.eligible, [False, True])
    assert m_desc.pairs == ((), ((0, 1),))
    np.testing.assert_array_equal(m_desc.selected_dama_slot, [-1, 0])
    np.testing.assert_array_equal(m_desc.selected_riichi_slot, [-1, 1])

    # 6. Frozen-hanchan cohort contract validation & fixed-match-count evaluation (§4.4).
    spec = CategoryBudgetSpec()
    rec_a = FrozenHanchanRecord(
        actor_version=42,
        seat_ids=np.array([0, 1, 2, 3], dtype=np.int64),
        active_learner_mask=np.array([True, True, True, False], dtype=bool),
        cat_ids=np.array([CAT_RIICHI_DAMA, CAT_CALL_PASS, CAT_NONE, CAT_KAN], dtype=np.int64),
        alpha_seq=np.array([0.02, 0.02, 0.0, 0.00625], dtype=np.float64),
        l_seq=np.array([1.25, 0.80, 0.0, 2.0], dtype=np.float64),
        chosen_group=np.array([0, 1, -1, 1], dtype=np.int64),
        logp_pi0=np.array([-0.5, -1.2, -0.3, -1.5], dtype=np.float64),
        w_prefix_before=np.array([1.0, 0.995, 0.999, 0.999], dtype=np.float64),
        w_prefix_after=np.array([0.995, 0.999, 0.999, 0.993], dtype=np.float64),
        d_term=1.0 - (0.02 + 0.02 + 0.00625) + (0.02 * 1.25 + 0.02 * 0.80 + 0.00625 * 2.0),
        w_term=1.0 / (1.0 - (0.02 + 0.02 + 0.00625) + (0.02 * 1.25 + 0.02 * 0.80 + 0.00625 * 2.0)),
        terminal_returns_4=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64),
        intervened_step=-1,
    )
    summary = evaluate_frozen_hanchan_cohort([rec_a, rec_a], spec)
    assert summary.n_hanchans == 2
    assert summary.actor_version == 42
    assert summary.ess_metrics.weight_bound_satisfied
    assert summary.max_psi_sum <= 1.0 + 1.0e-12
    np.testing.assert_allclose(summary.mean_return_4, rec_a.w_term * rec_a.terminal_returns_4)

    # Reject mixed actor versions in a frozen cohort.
    rec_bad_ver = FrozenHanchanRecord(
        actor_version=43,
        seat_ids=rec_a.seat_ids,
        active_learner_mask=rec_a.active_learner_mask,
        cat_ids=rec_a.cat_ids,
        alpha_seq=rec_a.alpha_seq,
        l_seq=rec_a.l_seq,
        chosen_group=rec_a.chosen_group,
        logp_pi0=rec_a.logp_pi0,
        w_prefix_before=rec_a.w_prefix_before,
        w_prefix_after=rec_a.w_prefix_after,
        d_term=rec_a.d_term,
        w_term=rec_a.w_term,
        terminal_returns_4=rec_a.terminal_returns_4,
    )
    with pytest.raises(ValueError, match="Mixed actor versions"):
        evaluate_frozen_hanchan_cohort([rec_a, rec_bad_ver], spec)


def test_wave44b_scheduler_log_space_alpha_l_and_zero_eps_no_nan() -> None:
    """Wave-44B P0: log-space `alpha_l_t` prevents `0 * inf = NaN` and keeps tiny `alpha_t * exp(720)` finite."""
    # 1. `eps == 0.0` with `chosen_lp == -750.0` (`l_t = +inf`): exact `0.0`, zero NaN, zero warnings.
    spec_zero = CategoryBudgetSpec(eps_cats=(0.0,), h_cats=(0.25,))
    st0 = TableExplorationState.init(2, np.random.default_rng(4410), spec_zero)
    res0 = step_table_scheduler(
        st0,
        np.array([0, 0], dtype=np.int64),
        np.array([-750.0, -0.5], dtype=np.float64),
        np.array([-0.5, -750.0], dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(res0.state.b_cum)))
    assert bool(np.all(np.isfinite(res0.d_t)))
    assert bool(np.all(np.isfinite(res0.w_t)))
    np.testing.assert_allclose(res0.state.b_cum, 0.0, atol=0.0)
    np.testing.assert_allclose(res0.d_t, 1.0, atol=0.0)
    np.testing.assert_allclose(res0.w_t, 1.0, atol=0.0)

    # 2. Huge `cat_k` where `alpha_t` underflows to `0.0` + `chosen_lp = -750.0`: zero NaN.
    spec_std = CategoryBudgetSpec(eps_cats=(0.08,), h_cats=(0.25,))
    st_under = TableExplorationState(
        u_draw=np.array([0.5], dtype=np.float64),
        a_cum=np.array([0.08], dtype=np.float64),
        b_cum=np.array([0.0], dtype=np.float64),
        cat_k=np.array([[5000]], dtype=np.int64),
        intervened=np.array([False], dtype=bool),
        a_start=np.array([0.0], dtype=np.float64),
        b_seg=np.array([0.0], dtype=np.float64),
        seg_spent_at_start=np.array([False], dtype=bool),
        spec=spec_std,
    )
    res_under = step_table_scheduler(
        st_under,
        np.array([0], dtype=np.int64),
        np.array([-750.0], dtype=np.float64),
        np.array([-0.5], dtype=np.float64),
        np.array([0], dtype=np.int64),
    )
    assert float(res_under.alpha_t[0]) == 0.0
    assert bool(np.isfinite(res_under.state.b_cum[0])) and float(res_under.state.b_cum[0]) == 0.0
    assert bool(np.isfinite(res_under.w_t[0]))

    # 3. Tiny positive `alpha_t` (`cat_k = 2000`, `alpha_t ~ 2.9e-252`) with `chosen_lp = -720.0`:
    # `exp(log_l_raw)` overflows to `+inf`, yet log-space `alpha_t * l_t` stays exact and finite!
    st_tiny = TableExplorationState(
        u_draw=np.array([0.99], dtype=np.float64),
        a_cum=np.array([0.08], dtype=np.float64),
        b_cum=np.array([0.0], dtype=np.float64),
        cat_k=np.array([[2000]], dtype=np.int64),
        intervened=np.array([False], dtype=bool),
        a_start=np.array([0.0], dtype=np.float64),
        b_seg=np.array([0.0], dtype=np.float64),
        seg_spent_at_start=np.array([False], dtype=bool),
        spec=spec_std,
    )
    res_tiny = step_table_scheduler(
        st_tiny,
        np.array([0], dtype=np.int64),
        np.array([-720.0], dtype=np.float64),
        np.array([-0.5], dtype=np.float64),
        np.array([0], dtype=np.int64),
    )
    alpha_val = float(res_tiny.alpha_t[0])
    assert alpha_val > 0.0
    expected_al = math.exp(math.log(alpha_val) - math.log(2.0) + 720.0)
    assert math.isfinite(expected_al) and expected_al > 0.0
    assert math.isfinite(float(res_tiny.state.b_cum[0]))
    assert abs(float(res_tiny.state.b_cum[0]) - expected_al) <= 1.0e-12 * expected_al


def test_wave44b_scheduler_a_cum_no_overshoot_and_both_group_validation() -> None:
    """Wave-44B P1+P2: `a_cum` never overshoots `spec.eps` over 1,000 steps; both `lp0/lp1` validated."""
    # 1. Single-category and multi-category budgets near `eps = 1 - 1e-15` over 1,000 steps.
    for spec in (
        CategoryBudgetSpec(eps_cats=(1.0 - 1.0e-15,), h_cats=(0.3,)),
        CategoryBudgetSpec(eps_cats=(0.3, 0.3, 0.3, 0.1 - 1.0e-15), h_cats=(0.3, 0.3, 0.3, 0.3)),
    ):
        st = TableExplorationState.init(2, np.random.default_rng(4411), spec)
        lp = np.full(2, math.log(0.4), dtype=np.float64)
        grp = np.array([-1, -1], dtype=np.int64)
        for t in range(1000):
            cid = np.full(2, t % spec.n_cats, dtype=np.int64)
            res = step_table_scheduler(st, cid, lp, lp, grp)
            st = res.state
            assert bool(np.all(st.a_cum <= spec.eps))
            assert bool(np.all(st.a_cum < 1.0))
            assert bool(np.all(np.isfinite(res.h_actual)))
            assert bool(np.all(res.d_t >= 1.0 - spec.eps))
            assert bool(np.all(res.w_t <= spec.max_weight))

    # 2. Both-group finiteness and `<= 1e-12` validation even when unselected or outside gate.
    st_v = TableExplorationState.init(1, np.random.default_rng(4412), CategoryBudgetSpec())
    cid_elig = np.array([0], dtype=np.int64)
    for bad_lp0, bad_lp1, grp_val in (
        (-np.inf, -0.5, 1),
        (-0.5, -np.inf, 0),
        (np.nan, -0.5, -1),
        (-0.5, np.inf, -1),
        (1.0e-6, -0.5, 1),
        (-0.5, 0.25, -1),
    ):
        with pytest.raises(ValueError, match="log-probabilities"):
            step_table_scheduler(
                st_v,
                cid_elig,
                np.array([bad_lp0], dtype=np.float64),
                np.array([bad_lp1], dtype=np.float64),
                np.array([grp_val], dtype=np.int64),
            )

    # Ineligible steps still safely ignore non-finite or positive dummy log-probabilities.
    res_inelig = step_table_scheduler(
        st_v,
        np.array([CAT_NONE], dtype=np.int64),
        np.array([-np.inf], dtype=np.float64),
        np.array([np.nan], dtype=np.float64),
        np.array([-1], dtype=np.int64),
    )
    assert float(res_inelig.w_t[0]) == 1.0


def test_wave44b_frozen_cohort_integer_active_learner_mask() -> None:
    """Wave-44B P0/P1: `uint8`/`int64` `active_learner_mask` coerces to bool without fancy-index bug."""
    spec = CategoryBudgetSpec()
    alpha_seq = np.array([0.02, 0.015, 0.01, 0.00625], dtype=np.float64)
    l_seq = np.array([1.4, 0.75, 2.2, 0.9], dtype=np.float64)
    d_term = 1.0 - float(np.sum(alpha_seq)) + float(np.sum(alpha_seq * l_seq))
    w_term = 1.0 / d_term

    def _make_rec(mask: np.ndarray) -> FrozenHanchanRecord:
        return FrozenHanchanRecord(
            actor_version=7,
            seat_ids=np.array([0, 1, 2, 3], dtype=np.int64),
            active_learner_mask=mask,
            cat_ids=np.array([CAT_RIICHI_DAMA, CAT_CALL_PASS, CAT_NONE, CAT_KAN], dtype=np.int64),
            alpha_seq=alpha_seq,
            l_seq=l_seq,
            chosen_group=np.array([0, 1, -1, 1], dtype=np.int64),
            logp_pi0=np.array([-0.5, -1.2, -0.3, -1.5], dtype=np.float64),
            w_prefix_before=np.ones(4, dtype=np.float64),
            w_prefix_after=np.ones(4, dtype=np.float64),
            d_term=d_term,
            w_term=w_term,
            terminal_returns_4=np.array([1.2, -0.4, 0.3, -1.1], dtype=np.float64),
        )

    ref_sum = evaluate_frozen_hanchan_cohort([_make_rec(np.array([True, True, True, False]))], spec)
    for int_dtype in (np.uint8, np.int32, np.int64):
        int_mask = np.array([1, 1, 1, 0], dtype=int_dtype)
        got = evaluate_frozen_hanchan_cohort([_make_rec(int_mask)], spec)
        np.testing.assert_allclose(got.rb_gate_adv_by_cat, ref_sum.rb_gate_adv_by_cat, atol=0.0)
        np.testing.assert_allclose(got.rb_alpha_mass_by_cat, ref_sum.rb_alpha_mass_by_cat, atol=0.0)

    with pytest.raises(ValueError, match="active_learner_mask shape"):
        evaluate_frozen_hanchan_cohort([_make_rec(np.array([True, False]))], spec)


def test_wave44b_ppo_surrogate_inf_ratio_zero_adv_and_nonfinite_weights() -> None:
    """Wave-44B P1: `ratio=+inf` with `adv==0` yields exact 0 (no NaN); non-finite weights rejected."""
    lp_th = np.array([800.0, 800.0, 800.0, 0.0], dtype=np.float64)
    lp_0 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    adv = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float64)
    w_traj = np.array([1.2, 1.1, 0.9, 1.0], dtype=np.float64)
    kl = np.array([0.05, 0.1, 0.2, 0.0], dtype=np.float64)
    w_pref = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    res = compute_corrected_ppo_surrogate(
        lp_th,
        lp_0,
        adv,
        w_traj,
        clip_eps=0.2,
        adv_clamp=1.0,
        kl_pi_ref=kl,
        w_prefix=w_pref,
        beta_kl=0.1,
        dual_clip=3.0,
    )
    assert math.isfinite(res.loss_total)
    assert math.isfinite(res.loss_pg)
    assert bool(np.all(np.isfinite(res.surrogate_unweighted)))
    assert bool(np.all(np.isfinite(res.per_step_pg)))
    assert float(res.surrogate_unweighted[0]) == 0.0
    assert abs(float(res.surrogate_unweighted[1]) - 1.2 * 0.5) < 1.0e-15
    assert abs(float(res.surrogate_unweighted[2]) - 3.0 * (-0.5)) < 1.0e-15

    # Reject NaN / +inf in `w_traj` or `w_prefix` on active steps.
    for bad_w in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            compute_corrected_ppo_surrogate(
                lp_0, lp_0, adv, np.array([bad_w, 1.0, 1.0, 1.0]), 0.2, 1.0, kl, w_pref, 0.1
            )
        with pytest.raises(ValueError, match="finite"):
            compute_corrected_ppo_surrogate(
                lp_0, lp_0, adv, w_traj, 0.2, 1.0, kl, np.array([1.0, bad_w, 1.0, 1.0]), 0.1
            )

    # Inactive (`active_mask=False`) padding slots may hold non-finite weights safely.
    mask = np.array([True, True, True, False], dtype=bool)
    res_masked = compute_corrected_ppo_surrogate(
        lp_0,
        lp_0,
        adv,
        np.array([1.0, 1.0, 1.0, np.nan]),
        0.2,
        1.0,
        kl,
        np.array([1.0, 1.0, 1.0, np.inf]),
        0.1,
        active_mask=mask,
    )
    assert math.isfinite(res_masked.loss_total)


def test_wave44b_strict_riichi_dama_positive_pi0_and_stable_fisher() -> None:
    """Wave-44B P1+P2: strict Riichi/dama requires positive `pi0` on both sides; exact `fisher` at 1e-20."""
    # 1. Pair (0, 1) has `(0.8, 0.0)` and pair (2, 3) has `(0.1, 0.1)`: must select `(2, 3)`.
    cands = np.array(
        [4, ACTION_RIICHI_DISCARD_FIRST + 4, 5, ACTION_RIICHI_DISCARD_FIRST + 5],
        dtype=np.int64,
    )
    pi0 = np.array([0.8, 0.0, 0.1, 0.1], dtype=np.float64)
    m = match_strict_riichi_dama_pairs(cands, pi0=pi0)
    assert bool(m.eligible)
    assert m.pairs == ((2, 3),)
    assert int(m.selected_dama_slot) == 2
    assert int(m.selected_riichi_slot) == 3
    gate_sel = build_balanced_gate_policy(pi0, m.mask_g0, m.mask_g1)
    assert abs(float(gate_sel.m) - 0.2) < 1.0e-15

    # When only zero-mass or non-finite pairs exist, turn is strictly ineligible.
    for bad_pi0 in (
        np.array([0.8, 0.0], dtype=np.float64),
        np.array([0.0, 0.8], dtype=np.float64),
        np.array([np.nan, 0.5], dtype=np.float64),
        np.array([np.inf, 0.5], dtype=np.float64),
    ):
        m_bad = match_strict_riichi_dama_pairs(cands[:2], pi0=bad_pi0)
        assert not bool(m_bad.eligible)
        assert m_bad.pairs == ()

    # 2. Extreme probability imbalance `pi0 = [1e-20, 0.5, 0.5 - 1e-20]`: exact Fisher = 1e-20, not 0.0.
    g0 = np.array([True, False, False], dtype=bool)
    g1 = np.array([False, True, False], dtype=bool)
    for pi_ext in (
        np.array([1.0e-20, 0.5, 0.5 - 1.0e-20], dtype=np.float64),
        np.array([0.5, 1.0e-20, 0.5 - 1.0e-20], dtype=np.float64),
    ):
        gate = build_balanced_gate_policy(pi_ext, g0, g1)
        assert abs(float(gate.fisher) - 1.0e-20) < 1.0e-32
        assert float(gate.H) == float(gate.fisher)

    # Even 1e-200 stays positive and exact without overflow or cancellation.
    gate_200 = build_balanced_gate_policy(np.array([1.0e-200, 0.5, 0.5], dtype=np.float64), g0, g1)
    assert abs(float(gate_200.fisher) - 1.0e-200) < 1.0e-212
