from __future__ import annotations

try:
    from _rl_report5_single_interv_common import (
        CategoryBudgetSpec,
        TableExplorationState,
        _FourSeatMdp,
        _make_four_seat_mdp,
        _sample_categorical_batch,
        build_balanced_gate_policy,
        compute_corrected_ppo_surrogate,
        compute_prefix_weighted_semi_mdp_gae,
        math,
        np,
        query_table_intervention,
        step_table_scheduler,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._rl_report5_single_interv_common import (
        CategoryBudgetSpec,
        TableExplorationState,
        _FourSeatMdp,
        _make_four_seat_mdp,
        _sample_categorical_batch,
        build_balanced_gate_policy,
        compute_corrected_ppo_surrogate,
        compute_prefix_weighted_semi_mdp_gae,
        math,
        np,
        query_table_intervention,
        step_table_scheduler,
    )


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
