from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        _MockZeroRlPool,
        evaluate_h2h_tpu,
        generation_schedule,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        payoff_vector,
        privq_minibatch_loss,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        _MockZeroRlPool,
        evaluate_h2h_tpu,
        generation_schedule,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        payoff_vector,
        privq_minibatch_loss,
        time,
    )


def test_6_tv_leak_bernoulli_league_forks_accum_vrpo() -> None:
    t0 = time.perf_counter()
    # 6a. 1/8 held-out TV leak zeroed in privq_minibatch_loss (exact 0.0 grad diff!)
    q_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True)
    rl_q = V72RlConfig(tv_critic_slots=4)
    qp = init_model_params(q_cfg, seed=51)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    rng = np.random.default_rng(52)
    B = 8
    tok_p = jnp.asarray(
        rng.normal(0, 0.2, (B, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    priv_e = jnp.asarray(rng.normal(0, 0.2, (B, 39, 16)).astype(np.float32), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    ch_d = jnp.zeros((B, 16), dtype=jnp.int8).at[:, 1].set(1)
    ret_a = jnp.asarray(rng.normal(0, 0.5, (B,)).astype(np.float32))
    rk4_a = (
        jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)).at[0].set(0.0)
    )  # lane 0 held out!
    hlg_a = jnp.asarray(rng.normal(0, 3000.0, (B,)).astype(np.float32))
    hlgm_a = jnp.ones((B,), dtype=jnp.float32).at[0].set(0.0)
    # Perturb held-out lane 0 return & hlg wildly -> must have EXACT 0.0 effect on loss & grad!
    ret_b = ret_a.at[0].set(999.0)
    hlg_b = hlg_a.at[0].set(-99999.0)
    (la, aux_a), ga = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_q,
            tokens_priv_bf16=tok_p,
            tokens_priv_extra_bf16=priv_e,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_d,
            returns=ret_a,
            rank4_soft_tgt=rk4_a,
            hlgauss_tgt=hlg_a,
            hlgauss_mask=hlgm_a,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    (lb, _), gb = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_q,
            tokens_priv_bf16=tok_p,
            tokens_priv_extra_bf16=priv_e,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_d,
            returns=ret_b,
            rank4_soft_tgt=rk4_a,
            hlgauss_tgt=hlg_b,
            hlgauss_mask=hlgm_a,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    g_diff = max(float(jnp.max(jnp.abs(ga[k] - gb[k]))) for k in qp)
    assert abs(float(la) - float(lb)) == 0.0 and g_diff == 0.0, (
        f"Held-out lane leaked into critic grad: {g_diff}"
    )
    assert "critic_ev" in aux_a and "critic_bias" in aux_a

    # 6b. Flat-Pool Horizon-Independent Stratified Bernoulli G1-TV: 0% leakage & linear length scaling!
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    ring = TerminalVerifiedRing(
        1, 16, u4_np, capacity=4096, unif_eval_cap=4096, seed=61, p_calib=0.10, c_tv=0.05
    )
    z_tok = np.zeros((16, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
    z_pe = np.zeros((16, 39, 16), dtype=np.uint16)
    z_ev = np.zeros((16, 72), dtype=np.uint32)
    z_el = np.ones((16,), dtype=np.int32)
    z_cd = np.zeros((16, 16), dtype=np.int8)
    z_st = np.zeros((16,), dtype=np.int32)
    z_lc = np.full((16,), 4, dtype=np.int32)
    z_co = np.zeros((16,), dtype=np.uint8)
    z_ro = np.zeros((16,), dtype=np.uint8)
    td_short = np.zeros((16,), dtype=np.bool_)
    td_short[[0, 1, 2, 3]] = True  # lane 0 heldout, lanes 1..3 train (short 40-tick hanchans)
    td_long = np.zeros((16,), dtype=np.bool_)
    td_long[[8, 9, 10, 11]] = True  # lane 8 heldout, lanes 9..11 train (long 160-tick hanchans)
    rk4_id = np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (16, 1))
    short_u = short_v = long_u = long_v = 0
    n_short_ep = n_long_ep = 0
    for _ in range(4):
        for tk in range(160):
            ring.capture_step(0, z_tok, z_pe, z_ev, z_el, z_cd, z_st, z_lc, z_co, z_ro)
            if (tk % 40) == 39:
                u0, v0 = ring.u_committed_total, ring.v_committed_total
                ring.commit_terminals(0, td_short, rk4_id)
                short_u += ring.u_committed_total - u0
                short_v += ring.v_committed_total - v0
                n_short_ep += 1
        u0, v0 = ring.u_committed_total, ring.v_committed_total
        ring.commit_terminals(0, td_long, rk4_id)
        long_u += ring.u_committed_total - u0
        long_v += ring.v_committed_total - v0
        n_long_ep += 1
    # Per-hanchan mean committed samples: 160-tick hanchan commits ~4x as many as 40-tick hanchan!
    mean_short_v = short_v / float(n_short_ep)
    mean_long_v = long_v / float(n_long_ep)
    mean_short_u = short_u / float(n_short_ep)
    mean_long_u = long_u / float(n_long_ep)
    ratio_v = mean_long_v / max(mean_short_v, 1e-6)
    assert 2.5 < ratio_v < 6.0, (
        f"Bernoulli TV failed linear length scaling: short/ep={mean_short_v:.2f}, long/ep={mean_long_v:.2f}"
    )
    assert mean_long_u > 2.0 * mean_short_u, (
        f"Held-out Bernoulli TV failed length scaling: short_u/ep={mean_short_u:.2f}, long_u/ep={mean_long_u:.2f}"
    )

    # 6c. Persistent hanchan-scoped league + fork hero_mask/held-out exclusion + actor_accum_gens=2 + eval_ema
    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    rl_acc = V72RlConfig(
        gens=100,
        batch_per_cohort=16,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        actor_accum_gens=2,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.375,
        league_table_mix=(0.25, 0.25, 0.25, 0.25),
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=64,
        tv_batch_size=16,
        tv_min_fill=16,
        tv_p_calib=1.0,
        tv_c_train=1.0,
        eval_ema_beta=0.996,
        ema_beta=0.9606,
        adaptive_dr_cstar=True,
        crn_group=4,
        use_vgrp=True,
        critic_lr_exp=0.5,
        decay_clip=True,
    )
    ap = init_model_params(a_cfg, seed=71)
    qp2 = init_model_params(q_cfg, seed=72)
    opp_a = init_model_params(a_cfg, seed=73)
    opp_b = init_model_params(a_cfg, seed=74)
    # Lanes 0..7 NEVER terminate; lanes 8..15 terminate -> lanes 0..7 must keep EXACT seat_hero_mask!
    term_mask = np.array([False] * 8 + [True] * 8, dtype=np.bool_)
    pool = _MockZeroRlPool(batch=16, num_cohorts=3, term_lanes=term_mask)
    st = make_initial_train_state(ap, qp2, a_cfg, q_cfg, seed=75)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_acc, pack_steps=2, seed=76)

    st, m1 = tr.run_generation(
        st, pool, gen=1, league_pool=[opp_a, opp_b], league_opp_weights=np.array([0.4, 0.6])
    )
    assert tr._seat_hero_mask is not None
    hm_g1_ongoing = [hm[:8].copy() for hm in tr._seat_hero_mask]
    assert m1["actor_stepped"] == 0.0 and m1["actor_opt_steps"] == 0.0, (
        "actor_accum_gens=2 stepped early on gen 1!"
    )

    st, m2 = tr.run_generation(
        st, pool, gen=2, league_pool=[opp_a, opp_b], league_opp_weights=np.array([0.4, 0.6])
    )
    assert m2["actor_stepped"] == 1.0 and m2["actor_opt_steps"] == 1.0, (
        "actor_accum_gens=2 failed to step on gen 2!"
    )
    assert m2["league_mid_hanchan_scrambles"] == 0.0
    for c_i in range(2):
        assert np.array_equal(tr._seat_hero_mask[c_i][:8], hm_g1_ongoing[c_i]), (
            "Mid-hanchan seat mask scrambled!"
        )
    # Verify NO held-out quad (((c*16 + lane) >> 2) & 7 == 0 under crn_group=4) was ever snapshotted for forks!
    for sc, sidx in pool.saved_fork_snaps:
        for lane in sidx.tolist():
            assert (((sc * 16 + lane) >> 2) & 7) != 0, (
                f"Held-out TV quad lane {lane} leaked into fork snap!"
            )
    # Verify decoupled eval_ema != actor_ema after actor step
    ev_p = tr.get_eval_actor(st)
    ema_diff = max(float(jnp.max(jnp.abs(ev_p[k] - st.actor_ema[k]))) for k in ev_p)
    assert ema_diff > 0.0, "Decoupled eval_ema did not diverge from faster actor_ema!"
    # Verify rich telemetry keys
    for tk in (
        "critic_ev",
        "critic_bias",
        "actor_ema_rel_diff",
        "event_gru_norm",
        "ent_disc",
        "cstar_cat_0",
        "cstar_cat_3",
        "crn_loo_beta",
        "league_1v3_frac",
    ):
        assert tk in m2 and np.isfinite(m2[tk]), f"Missing telemetry {tk}"
    # Verify VRPO v2 two-timescale LR + decay_clip
    s_early = generation_schedule(50, rl_acc)
    s_late = generation_schedule(100, rl_acc)
    assert s_late["critic_lr"] / rl_acc.critic_lr > s_late["actor_lr"] / rl_acc.actor_lr
    assert s_late["clip_lo"] < s_early["clip_lo"]
    print(
        f"[PASS] 6. 1/8 TV leak=0, Bernoulli ratio={ratio_v:.2f}x, 0 mid-hanchan scrambles, accum=2, eval_ema, VRPO [{time.perf_counter() - t0:.2f}s]"
    )


def test_7_eval_tpu_timeout_rank_rates_indep_seeds() -> None:
    t0 = time.perf_counter()
    import train_tpu_v72  # type: ignore[import-not-found]

    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=81)
    opp = init_model_params(a_cfg, seed=82)
    # 16 lanes = 4 quads; lane 0..3 time out (rank == -1), quads 1..3 finish cleanly!
    pool_to = _MockZeroRlPool(batch=16, num_cohorts=2, timeout_lane0=True)
    ev = evaluate_h2h_tpu(
        ap,
        opp,
        a_cfg,
        pool_to,
        cohort=0,
        eval_seed=81000,
        num_quads_per_dir=4,
        indep_dir_seeds=True,
        max_steps=10,
    )
    assert ev["games_timed_out"] == 8, (
        f"Expected 8 timed-out games (4 per dir), got {ev['games_timed_out']}"
    )
    assert ev["games_completed"] == 24, f"Expected 24 completed games, got {ev['games_completed']}"
    assert np.isfinite(ev["arena_pl120"]) and abs(sum(ev["rank_rates"]) - 1.0) < 1e-5
    # Verify VR-1A indep_dir_seeds passed swap_seats=False then swap_seats=True
    assert any(not c[2] and c[3] for c in pool_to.eval_seed_calls)
    assert any(c[2] and c[3] for c in pool_to.eval_seed_calls)
    # Verify start_gen pool seed salting prevents gen-1 wall replay on resume
    s1 = train_tpu_v72.derive_pool_seed(92500, 1)
    s2 = train_tpu_v72.derive_pool_seed(92500, 161)
    assert s1 == 92500 and s2 != s1 and s2 > 0
    print(
        f"[PASS] 7. eval_tpu timeout guard (to={ev['games_timed_out']}, comp={ev['games_completed']}), rank_rates, indep_dir_seeds [{time.perf_counter() - t0:.2f}s]"
    )
