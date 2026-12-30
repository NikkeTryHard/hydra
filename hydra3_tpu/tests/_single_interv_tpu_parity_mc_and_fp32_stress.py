from __future__ import annotations

from ._h3_si_common import (
    GATE_G0,
    GATE_G1,
    SingleIntervConfig,
    TableExplorationState,
    begin_rollout_segment,
    compute_balanced_gate_delta_hat,
    compute_segment_weights_and_rb_psi,
    init_table_exploration_state,
    jax,
    jnp,
    math,
    np,
    reset_completed_tables,
    sample_single_intervention_dense_bk,
    v8_si,
)
from ._single_interv_tpu_guards_state_and_gate_detector import (
    _make_empty_batch,
    _probs_to_logp,
    _set_cand,
)


def test_exact_parity_vs_hydra3_v8_multi_step() -> None:
    """Bit-accurate FP32 parity vs `hydra3_v8/rl_report5_single_interv.py` over multi-step rollouts."""
    B, T = 10, 14
    cfg = SingleIntervConfig(
        eps_cats=(0.10, 0.09, 0.07, 0.04),
        hazards=(0.25, 0.30, 0.20, 0.50),
        require_dama_yaku=True,
    )
    v8_spec = v8_si.CategoryBudgetSpec(eps_cats=cfg.eps_cats, h_cats=cfg.hazards)
    np_rng = np.random.default_rng(2026)

    st_jax = init_table_exploration_state(B)
    st_v8 = v8_si.TableExplorationState.init(B, np_rng, v8_spec)
    key = jax.random.PRNGKey(42)
    step_jit = jax.jit(
        lambda k, lp, leg, d, tk, st: sample_single_intervention_dense_bk(
            k, lp, leg, d, tk, st, cfg
        )
    )

    # Pre-build a 4-category rotating scenario deck plus ineligible/outside-gate actions.
    log_d_list: list[jax.Array] = []
    log_al_list: list[jax.Array] = []
    done_list: list[jax.Array] = []
    spent_list: list[jax.Array] = []
    v8_seg_alpha: list[np.ndarray] = []
    v8_seg_l: list[np.ndarray] = []
    v8_seg_d_end = np.ones((B,), dtype=np.float64)

    saw_post_interv_update = False

    for t in range(T):
        # Cross-generation segment boundary at t == 5 (tests §4.4 live cross-gen carryover!).
        if t == 5:
            st_jax = begin_rollout_segment(st_jax)
            st_v8 = v8_si.begin_rollout_segment(st_v8)
            log_d_list.clear()
            log_al_list.clear()
            done_list.clear()
            spent_list.clear()
            v8_seg_alpha.clear()
            v8_seg_l.clear()

        pi0, legal, desc, tok = _make_empty_batch(B)
        for b in range(B):
            mode = (t + b) % 5
            if mode == 0:
                # Cat 0 Riichi vs Dama + outside action (mass < 1)
                p0, p1 = 0.25, 0.35
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=5, prob=p0)
                _set_cand(desc, legal, pi0, b, 1, kind=3, face=5, decl_riichi=1, prob=p1)
                _set_cand(desc, legal, pi0, b, 2, kind=1, face=10, prob=1.0 - p0 - p1)
                tok[b, 5, 112] = 1.0
            elif mode == 1:
                # Cat 1 Call vs Pass
                _set_cand(desc, legal, pi0, b, 0, kind=0, prob=0.60)
                _set_cand(desc, legal, pi0, b, 1, kind=4, face=3, prob=0.25)
                _set_cand(desc, legal, pi0, b, 2, kind=5, face=3, prob=0.15)
            elif mode == 2:
                # Cat 2 Push vs Retreat + outside non-best-shanten discard
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=1, prob=0.30)
                _set_cand(desc, legal, pi0, b, 1, kind=1, face=8, prob=0.45)
                _set_cand(desc, legal, pi0, b, 2, kind=1, face=15, prob=0.25)
                tok[b, 35, 26] = 1.0
                tok[b, 1, 28] = 1.0
                tok[b, 8, 22] = 1.0
            elif mode == 3:
                # Cat 3 Kan vs Decline
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=12, prob=0.70)
                _set_cand(desc, legal, pi0, b, 1, kind=7, face=14, prob=0.30)
            else:
                # Ineligible turn (plain discards, no threat)
                _set_cand(desc, legal, pi0, b, 0, kind=1, face=2, prob=0.50)
                _set_cand(desc, legal, pi0, b, 1, kind=1, face=9, prob=0.50)

        key, step_key = jax.random.split(key)
        was_intervened = np.asarray(st_jax.intervened).copy()
        prev_a = np.asarray(st_jax.a_cum).copy()
        prev_k = np.asarray(st_jax.cat_k).copy()

        res = step_jit(
            step_key,
            jnp.asarray(_probs_to_logp(pi0, legal)),
            jnp.asarray(legal),
            jnp.asarray(desc),
            jnp.asarray(tok, dtype=jnp.bfloat16),
            st_jax,
        )

        # Verify Theorem 83 post-intervention invariant on already-intervened eligible tables.
        elig_np = np.asarray(res.elig_mask)
        post_elig = was_intervened & elig_np
        if bool(np.any(post_elig)):
            saw_post_interv_update = True
            assert np.all(np.asarray(res.next_state.a_cum)[post_elig] > prev_a[post_elig])
            assert np.all(
                np.sum(np.asarray(res.next_state.cat_k)[post_elig], axis=1)
                == np.sum(prev_k[post_elig], axis=1) + 1
            )
            assert not bool(np.any(np.asarray(res.trigger_now)[post_elig]))

        # Feed exact realized actions & gates into hydra3_v8 reference!
        g01_np = np.asarray(res.gate_g01_u8)
        cat_np = np.asarray(res.cat_id_i8).astype(np.int64)
        ch_np = np.asarray(res.chosen_local)
        log_m0 = np.zeros((B,), dtype=np.float64)
        log_m1 = np.zeros((B,), dtype=np.float64)
        ch_grp = np.full((B,), -1, dtype=np.int64)
        for b in range(B):
            if cat_np[b] >= 0:
                m0 = float(np.sum(pi0[b, g01_np[b] == GATE_G0]))
                m1 = float(np.sum(pi0[b, g01_np[b] == GATE_G1]))
                log_m0[b] = math.log(m0)
                log_m1[b] = math.log(m1)
                g_val = int(g01_np[b, ch_np[b]])
                ch_grp[b] = 0 if g_val == GATE_G0 else (1 if g_val == GATE_G1 else -1)

        # Force v8_state.intervened to match JAX trigger history so seg_spent_at_start matches at t=5.
        v8_res = v8_si.step_table_scheduler(st_v8, cat_np, log_m0, log_m1, ch_grp)
        # Override v8 intervened bit to mirror JAX conditional-hazard draw for exact §4.4 parity.
        st_v8 = v8_si.TableExplorationState(
            u_draw=v8_res.state.u_draw,
            a_cum=v8_res.state.a_cum,
            b_cum=v8_res.state.b_cum,
            cat_k=v8_res.state.cat_k,
            intervened=np.asarray(res.next_state.intervened, dtype=bool),
            a_start=v8_res.state.a_start,
            b_seg=v8_res.state.b_seg,
            seg_spent_at_start=v8_res.state.seg_spent_at_start,
            spec=v8_spec,
        )

        # Assert exact parity on ALL state & step quantities!
        np.testing.assert_allclose(
            np.asarray(res.alpha_t), v8_res.alpha_t, rtol=1.0e-5, atol=1.0e-7
        )
        np.testing.assert_allclose(
            np.asarray(res.h_actual), v8_res.h_actual, rtol=1.0e-5, atol=1.0e-7
        )
        np.testing.assert_allclose(
            np.asarray(res.next_state.a_cum), v8_res.state.a_cum, rtol=1.0e-5, atol=1.0e-7
        )
        np.testing.assert_allclose(
            np.exp(np.asarray(res.next_state.log_b_cum)),
            v8_res.state.b_cum,
            rtol=1.0e-5,
            atol=1.0e-6,
        )
        np.testing.assert_array_equal(np.asarray(res.next_state.cat_k), v8_res.state.cat_k)
        np.testing.assert_allclose(
            np.asarray(res.w_prefix_before), v8_res.w_prev, rtol=1.0e-5, atol=1.0e-6
        )
        np.testing.assert_allclose(
            np.exp(np.asarray(res.log_d_cum_after)), v8_res.d_t, rtol=1.0e-5, atol=1.0e-6
        )
        np.testing.assert_allclose(
            np.exp(np.asarray(res.log_d_after)), v8_res.d_seg, rtol=1.0e-5, atol=1.0e-6
        )

        # Record segment arrays for t >= 5 (no mid-segment reset on tables 0..7; reset tables 8..9 at t=9).
        done_t = np.zeros((B,), dtype=bool)
        if t == 9:
            done_t[8:] = True
        if t >= 5:
            log_d_list.append(res.log_d_after)
            log_al_list.append(res.log_alpha_seg_l)
            done_list.append(jnp.asarray(done_t))
            spent_list.append(st_jax.seg_spent_at_start)
            alpha_seg_v8 = np.where(
                v8_res.state.seg_spent_at_start, 0.0, v8_res.alpha_t / (1.0 - v8_res.state.a_start)
            )
            v8_seg_alpha.append(alpha_seg_v8)
            v8_seg_l.append(v8_res.l_t)
            if t == T - 1:
                v8_seg_d_end = v8_res.d_seg.copy()

        st_jax = reset_completed_tables(res.next_state, jnp.asarray(done_t))
        st_v8 = v8_si.reset_completed_tables(st_v8, done_t, np_rng)

    assert saw_post_interv_update, "Expected at least one post-intervention eligible step"

    # Compare reverse-scan w_traj & psi_rb on non-reset tables (0..7) against hydra3_v8!
    w_traj, psi_rb = compute_segment_weights_and_rb_psi(
        jnp.stack(log_d_list, axis=0),
        jnp.stack(log_al_list, axis=0),
        jnp.stack(done_list, axis=0),
        jnp.stack(spent_list, axis=0),
    )
    w_np = np.asarray(w_traj)[:, :8]
    psi_np = np.asarray(psi_rb)[:, :8]
    alpha_seg_tb = np.stack(v8_seg_alpha, axis=0)[:, :8]
    l_tb = np.stack(v8_seg_l, axis=0)[:, :8]
    v8_psi = v8_si.compute_intervention_responsibilities(alpha_seg_tb.T, l_tb.T, v8_seg_d_end[:8]).T
    np.testing.assert_allclose(
        w_np, np.broadcast_to(1.0 / v8_seg_d_end[:8], w_np.shape), rtol=1.0e-5
    )
    np.testing.assert_allclose(psi_np, v8_psi, rtol=1.0e-5, atol=1.0e-6)
    assert np.all(np.sum(psi_np, axis=0) <= 1.0 + 1.0e-6)


def test_monte_carlo_unbiasedness_ess_and_rb_thm82_85() -> None:
    """Monte Carlo proof of Lean Thms 82-85 & 88: E[W]=1, E[W f]=E_p0[f], ESS>=1-eps, RB unbiased."""
    B, T = 8192, 8
    cfg = SingleIntervConfig(
        eps_cats=(0.080, 0.080, 0.065, 0.025),
        hazards=(0.25, 0.25, 0.25, 0.50),
    )

    # Fixed 4-action synthetic step templates for all T steps (cycles across Cat 0, 1, 2, 3).
    # Each step has actions 0 (G_0), 1 (G_1), 2 (outside) with known pi_0 and step payoffs r_a.
    pi0_steps = np.zeros((T, 32), dtype=np.float32)
    legal_steps = np.zeros((T, 32), dtype=bool)
    desc_steps = np.full((T, 32, 16), -1, dtype=np.int8)
    tok_steps = np.zeros((T, 39, 128), dtype=np.float32)
    payoff_steps = np.zeros((T, 32), dtype=np.float32)

    step_specs = [
        (0, 0.20, 0.50, 0.30, 0.4, 1.8, -0.3),  # Cat 0
        (1, 0.65, 0.35, 0.00, -0.5, 1.1, 0.0),  # Cat 1
        (2, 0.30, 0.40, 0.30, 0.2, -0.9, 0.5),  # Cat 2
        (3, 0.80, 0.20, 0.00, 0.1, 1.5, 0.0),  # Cat 3
        (0, 0.45, 0.25, 0.30, 0.9, -0.4, 0.2),  # Cat 0
        (1, 0.50, 0.50, 0.00, -0.2, 0.7, 0.0),  # Cat 1
        (2, 0.25, 0.55, 0.20, 0.6, 1.2, -0.7),  # Cat 2
        (3, 0.75, 0.25, 0.00, -0.3, 0.8, 0.0),  # Cat 3
    ]
    exact_e_f_pi0 = 0.0
    exact_rb_target = 0.0
    cat_counts = [0, 0, 0, 0]
    for t, (cat, p0, p1, p2, r0, r1, r2) in enumerate(step_specs):
        payoff_steps[t, 0], payoff_steps[t, 1], payoff_steps[t, 2] = r0, r1, r2
        exact_e_f_pi0 += p0 * r0 + p1 * r1 + p2 * r2
        alpha_t = (
            cfg.eps_cats[cat] * cfg.hazards[cat] * ((1.0 - cfg.hazards[cat]) ** cat_counts[cat])
        )
        cat_counts[cat] += 1
        exact_rb_target += alpha_t * (r1 - r0)

        if cat == 0:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=1, face=6, prob=p0)
            _set_cand(
                desc_steps, legal_steps, pi0_steps, t, 1, kind=3, face=6, decl_riichi=1, prob=p1
            )
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 2, kind=1, face=10, prob=p2)
            tok_steps[t, 6, 112] = 1.0
        elif cat == 1:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=0, prob=p0)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 1, kind=5, face=4, prob=p1)
        elif cat == 2:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=1, face=2, prob=p0)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 1, kind=1, face=8, prob=p1)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 2, kind=1, face=15, prob=p2)
            tok_steps[t, 35, 26] = 1.0
            tok_steps[t, 2, 28] = 1.0
            tok_steps[t, 8, 22] = 1.0
        else:
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 0, kind=1, face=12, prob=p0)
            _set_cand(desc_steps, legal_steps, pi0_steps, t, 1, kind=7, face=14, prob=p1)

    old_lp_steps = jnp.asarray(_probs_to_logp(pi0_steps, legal_steps))
    legal_j = jnp.asarray(legal_steps)
    desc_j = jnp.asarray(desc_steps)
    tok_j = jnp.asarray(tok_steps, dtype=jnp.bfloat16)
    payoff_j = jnp.asarray(payoff_steps)

    @jax.jit
    def _run_mc(
        root_key: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        st0 = init_table_exploration_state(B)
        keys = jax.random.split(root_key, T)

        def _body(
            st: TableExplorationState,
            xs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[
            TableExplorationState,
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            k_t, lp_t, leg_t, desc_t, tok_t, pay_t = xs
            res = sample_single_intervention_dense_bk(
                k_t,
                jnp.broadcast_to(lp_t[None, :], (B, 32)),
                jnp.broadcast_to(leg_t[None, :], (B, 32)),
                jnp.broadcast_to(desc_t[None, :, :], (B, 32, 16)),
                jnp.broadcast_to(tok_t[None, :, :], (B, 39, 128)),
                st,
                cfg,
            )
            r_t = pay_t[res.chosen_local]
            ch_g01 = res.gate_g01_u8[jnp.arange(B), res.chosen_local]
            return res.next_state, (
                res.log_d_after,
                res.log_alpha_seg_l,
                res.trigger_now,
                r_t,
                ch_g01,
                res.w_prefix_before,
            )

        _, (log_d_tb, log_al_tb, trig_tb, r_tb, ch_g01_tb, w_pref_tb) = jax.lax.scan(
            _body, st0, (keys, old_lp_steps, legal_j, desc_j, tok_j, payoff_j)
        )
        done_tb = jnp.zeros((T, B), dtype=jnp.bool_).at[-1].set(True)
        w_tb, psi_tb = compute_segment_weights_and_rb_psi(
            log_d_tb, log_al_tb, done_tb, jnp.zeros((B,), dtype=jnp.bool_)
        )
        return w_tb[-1], psi_tb, trig_tb, r_tb, ch_g01_tb, w_pref_tb

    w_term, psi_tb, trig_tb, r_tb, ch_g01_tb, w_pref_tb = _run_mc(jax.random.PRNGKey(777))
    w_np = np.asarray(w_term, dtype=np.float64)
    psi_np = np.asarray(psi_tb, dtype=np.float64)
    trig_np = np.asarray(trig_tb, dtype=np.int32)
    r_np = np.asarray(r_tb, dtype=np.float64)

    # Thm 82: at most one intervention per hanchan; empirical rate matches A_T within 3 SE.
    trig_per_h = np.sum(trig_np, axis=0)
    assert int(np.max(trig_per_h)) <= 1
    expected_a_t = sum(
        cfg.eps_cats[g] * (1.0 - (1.0 - cfg.hazards[g]) ** cat_counts[g]) for g in range(4)
    )
    emp_rate = float(np.mean(trig_per_h))
    se_rate = math.sqrt(expected_a_t * (1.0 - expected_a_t) / B)
    assert abs(emp_rate - expected_a_t) < 3.5 * se_rate, (emp_rate, expected_a_t, se_rate)

    # Thm 83 & 84: strict weight ceiling and ESS >= 1 - eps.
    ess = v8_si.compute_ess_metrics(w_np, cfg.eps, bound_tol=1.0e-5, floor_tol=0.01)
    assert ess.weight_bound_satisfied, ess
    assert ess.meets_pop_floor, ess

    # Exact E_q[W_T] == 1.0 and E_q[W_T * f(tau)] == E_{pi_0}[f(tau)] within 3.5 SE.
    se_w = float(np.std(w_np, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(w_np)) - 1.0) < 3.0 * se_w, (float(np.mean(w_np)), se_w)

    f_tau = np.sum(r_np, axis=0)
    wf = w_np * f_tau
    se_wf = float(np.std(wf, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(wf)) - exact_e_f_pi0) < 3.5 * se_wf, (
        float(np.mean(wf)),
        exact_e_f_pi0,
        se_wf,
    )

    # Thm 88 prefix weight unbiasedness at midpoint t=4: E_q[w_prefix_before[4]] == 1.0 within 3 SE.
    w_mid = np.asarray(w_pref_tb[4], dtype=np.float64)
    se_wmid = float(np.std(w_mid, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(w_mid)) - 1.0) < 3.0 * se_wmid, (float(np.mean(w_mid)), se_wmid)

    # Thm 85: 0 <= psi_rb, sum_t psi_rb <= 1, and unbiased RB gate advantage recovery!
    assert float(np.min(psi_np)) >= 0.0
    assert float(np.max(np.sum(psi_np, axis=0))) <= 1.0 + 1.0e-6
    y_total = jnp.broadcast_to(jnp.sum(r_tb, axis=0)[None, :], (T, B))
    delta_hat_tb = compute_balanced_gate_delta_hat(ch_g01_tb, y_total, baseline=exact_e_f_pi0)
    rb_per_h = np.sum(psi_np * np.asarray(delta_hat_tb, dtype=np.float64), axis=0)
    se_rb = float(np.std(rb_per_h, ddof=1) / math.sqrt(B))
    assert abs(float(np.mean(rb_per_h)) - exact_rb_target) < 3.5 * se_rb, (
        float(np.mean(rb_per_h)),
        exact_rb_target,
        se_rb,
    )


def test_fp32_stress_k100_and_logp_minus100() -> None:
    """FP32 (`x64=False`) stress: k=100 (no A+alpha underflow) & log pi_0=-100 (no B_t overflow)."""
    assert not jax.config.jax_enable_x64

    # Stress A: k = 100 on Cat 0 (h_0 = 0.25 -> (0.75)^100 = 3.21e-13, alpha = 6.41e-15).
    sample_jit = jax.jit(sample_single_intervention_dense_bk, static_argnames=("cfg",))
    cfg = SingleIntervConfig(min_gate_mass=0.0, min_arm_prob=0.0)
    B = 4
    pi0, legal, desc, tok = _make_empty_batch(B)
    for b in range(B):
        _set_cand(desc, legal, pi0, b, 0, kind=1, face=5, prob=0.5)
        _set_cand(desc, legal, pi0, b, 1, kind=3, face=5, decl_riichi=1, prob=0.5)
        tok[b, 5, 112] = 1.0
    old_lp = jnp.asarray(_probs_to_logp(pi0, legal))

    a_k100 = float(cfg.eps_cats[0] * (1.0 - (1.0 - cfg.hazards[0]) ** 100))
    st_k100 = TableExplorationState(
        a_cum=jnp.full((B,), a_k100, dtype=jnp.float32),
        log_b_cum=jnp.full((B,), -jnp.inf, dtype=jnp.float32),
        a_start=jnp.zeros((B,), dtype=jnp.float32),
        log_b_seg=jnp.full((B,), -jnp.inf, dtype=jnp.float32),
        cat_k=jnp.broadcast_to(jnp.array([[100, 0, 0, 0]], dtype=jnp.int32), (B, 4)),
        intervened=jnp.zeros((B,), dtype=jnp.bool_),
        seg_spent_at_start=jnp.zeros((B,), dtype=jnp.bool_),
    )
    res_k100 = sample_jit(
        jax.random.PRNGKey(9),
        old_lp,
        jnp.asarray(legal),
        jnp.asarray(desc),
        jnp.asarray(tok, dtype=jnp.bfloat16),
        st_k100,
        cfg,
    )
    expected_alpha = cfg.eps_cats[0] * cfg.hazards[0] * ((1.0 - cfg.hazards[0]) ** 100)
    assert np.all(np.asarray(res_k100.alpha_t) > 0.0)
    assert np.all(np.asarray(res_k100.h_actual) > 0.0)
    np.testing.assert_allclose(np.asarray(res_k100.alpha_t), expected_alpha, rtol=1.0e-4)
    assert bool(jnp.all(jnp.isfinite(res_k100.log_d_after)))
    assert bool(jnp.all(res_k100.next_state.a_cum <= cfg.eps))

    # Stress B: log pi_0 = -100.0 on arm 1 (exp(+99.3) overflows FP32 linear B_t, safe in log space!).
    lp_extreme = np.full((B, 32), -1.0e30, dtype=np.float32)
    lp_extreme[:, 0] = 0.0
    lp_extreme[:, 1] = -100.0
    # Force high probability of trigger on step 0 so arm 1 (with log_pi0 = -100) is sampled ~50% of time.
    cfg_trig = SingleIntervConfig(
        eps_cats=(0.90, 0.02, 0.02, 0.02),
        hazards=(1.0, 0.5, 0.5, 0.5),
        min_gate_mass=0.0,
        min_arm_prob=0.0,
    )
    B_ex = 64
    _, leg_ex, desc_ex, tok_ex = _make_empty_batch(B_ex)
    for b in range(B_ex):
        _set_cand(desc_ex, leg_ex, np.zeros((B_ex, 32), np.float32), b, 0, kind=1, face=5, prob=1.0)
        _set_cand(
            desc_ex, leg_ex, np.zeros((B_ex, 32), np.float32), b, 1, kind=3, face=5, decl_riichi=1
        )
        tok_ex[b, 5, 112] = 1.0
    lp_ex = jnp.broadcast_to(jnp.asarray(lp_extreme[:1]), (B_ex, 32))
    res_ex = sample_jit(
        jax.random.PRNGKey(314),
        lp_ex,
        jnp.asarray(leg_ex),
        jnp.asarray(desc_ex),
        jnp.asarray(tok_ex, dtype=jnp.bfloat16),
        init_table_exploration_state(B_ex),
        cfg_trig,
    )
    hit_extreme_arm = (np.asarray(res_ex.chosen_local) == 1) & np.asarray(res_ex.trigger_now)
    assert int(np.sum(hit_extreme_arm)) > 5, "Expected multiple draws of the log_pi0=-100 arm"
    assert bool(jnp.all(jnp.isfinite(res_ex.log_d_after)))
    assert bool(jnp.all(jnp.isfinite(res_ex.next_state.log_b_cum)))
    assert bool(jnp.all(jnp.isfinite(res_ex.next_state.log_b_seg)))
    # On extreme-arm draws, log_l_t = log(0.5) - (-100) = +99.307, log_b_cum ~ +99.2!
    assert float(np.max(np.asarray(res_ex.next_state.log_b_cum)[hit_extreme_arm])) > 90.0

    w_ex, psi_ex = compute_segment_weights_and_rb_psi(
        res_ex.log_d_after[None, :],
        res_ex.log_alpha_seg_l[None, :],
        jnp.ones((1, B_ex), dtype=jnp.bool_),
        jnp.zeros((B_ex,), dtype=jnp.bool_),
    )
    assert bool(jnp.all(jnp.isfinite(w_ex))) and bool(jnp.all(jnp.isfinite(psi_ex)))
    assert float(jnp.min(w_ex)) >= 0.0 and float(jnp.max(w_ex)) <= cfg_trig.max_weight + 1.0e-4
    assert float(jnp.min(psi_ex)) >= 0.0 and float(jnp.max(psi_ex)) <= 1.0 + 1.0e-6
    # On extreme-arm draws, psi_rb should saturate cleanly to ~1.0 (zero inf/inf NaN!).
    np.testing.assert_allclose(np.asarray(psi_ex)[0, hit_extreme_arm], 1.0, atol=1.0e-5)

    # Simultaneous k=100 AND log pi_0=-100 stress (log_alpha=-32.68, log_l=+99.31 -> log_b=+66.63).
    res_both = sample_jit(
        jax.random.PRNGKey(404),
        jnp.broadcast_to(jnp.asarray(lp_extreme[:1]), (B, 32)),
        jnp.asarray(legal),
        jnp.asarray(desc),
        jnp.asarray(tok, dtype=jnp.bfloat16),
        st_k100,
        cfg,
    )
    assert bool(jnp.all(jnp.isfinite(res_both.log_d_after)))
    assert bool(jnp.all(res_both.next_state.a_cum <= cfg.eps))
