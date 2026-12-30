"""Verification suite for Deep Report #5 §§2-5 (Lean 4 Theorems 82-88).

Tests exact algebraic identities, finite-difference derivatives, strict Riichi/dama
pair matching, and 60,000-trajectory Monte Carlo unbiasedness/variance/ESS properties
for `hydra3_v8/rl_report5_single_interv.py`.
"""

from __future__ import annotations

try:
    from _rl_report5_single_interv_common import (
        CAT_CALL_PASS,
        CAT_KAN,
        CAT_NONE,
        CAT_RIICHI_DAMA,
        CategoryBudgetSpec,
        TableExplorationState,
        _fourth_order_fd,
        _make_four_seat_mdp,
        _sample_categorical_batch,
        _solve_mdp_exact_values,
        begin_rollout_segment,
        build_balanced_gate_policy,
        compute_balanced_gate_delta_hat,
        compute_ess_metrics,
        compute_intervention_responsibilities,
        math,
        np,
        partial_gate_policy_from_z,
        partial_gate_score,
        query_table_intervention,
        reset_completed_tables,
        step_table_scheduler,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._rl_report5_single_interv_common import (
        CAT_CALL_PASS,
        CAT_KAN,
        CAT_NONE,
        CAT_RIICHI_DAMA,
        CategoryBudgetSpec,
        TableExplorationState,
        _fourth_order_fd,
        _make_four_seat_mdp,
        _sample_categorical_batch,
        _solve_mdp_exact_values,
        begin_rollout_segment,
        build_balanced_gate_policy,
        compute_balanced_gate_delta_hat,
        compute_ess_metrics,
        compute_intervention_responsibilities,
        math,
        np,
        partial_gate_policy_from_z,
        partial_gate_score,
        query_table_intervention,
        reset_completed_tables,
        step_table_scheduler,
    )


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
