from __future__ import annotations

try:
    from _vr3_zero_bias_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        BootRawPacket,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        StepOutcome,
        V72RlConfig,
        _tiny_actor_cfg,
        _tiny_privq_cfg,
        compute_draw_cv37_trace,
        draw_cv37_centered_mse_loss,
        draw_cv37_forward,
        extract_chosen_sc_mid_act,
        forward_model,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        lax,
        math,
        mock,
        np,
        privq_minibatch_loss,
        split_draw_cv37_own_opp,
    )
except ModuleNotFoundError:
    from tests._vr3_zero_bias_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        Any,
        BootRawPacket,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        StepOutcome,
        V72RlConfig,
        _tiny_actor_cfg,
        _tiny_privq_cfg,
        compute_draw_cv37_trace,
        draw_cv37_centered_mse_loss,
        draw_cv37_forward,
        extract_chosen_sc_mid_act,
        forward_model,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        lax,
        math,
        mock,
        np,
        privq_minibatch_loss,
        split_draw_cv37_own_opp,
    )


def test_draw_cv37_single_pass_privq_loss_parity_and_zero_leak() -> None:
    """Single-pass privq_minibatch_loss matches two-pass <1e-6, leaks 0.0 grad, calls forward_model 1x."""
    from hydra3_tpu import rl_loss as rl_mod

    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=True)
    rng = np.random.default_rng(808)
    q_params = init_model_params(q_cfg, seed=809)
    q_params["draw_cv37.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.25, size=q_params["draw_cv37.w_out"].shape).astype(np.float32)
    )
    q_params["draw_cv37.b_out"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=q_params["draw_cv37.b_out"].shape).astype(np.float32)
    )
    q_params["draw_cv37.w_red5"] = jnp.asarray(
        rng.normal(0.0, 0.2, size=q_params["draw_cv37.w_red5"].shape).astype(np.float32)
    )

    B = 4
    tok_pub = jnp.asarray(
        rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    tok_priv_ex = jnp.asarray(
        rng.normal(0.0, 0.25, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    ch_desc = np.zeros((B, 16), dtype=np.int8)
    ch_desc[:, 0] = np.arange(B, dtype=np.int8)
    ch_desc[:, 1] = 1
    ch_desc[:, 3] = np.array([0, 4, 13, 22], dtype=np.int8)
    ch_desc_j = jnp.asarray(ch_desc)
    returns = jnp.asarray(rng.normal(0.0, 0.5, size=(B,)).astype(np.float32))
    rk4_tgt = np.zeros((B, 4, 4), dtype=np.float32)
    for b_i in range(B):
        rk4_tgt[b_i, :, b_i % 4] = 1.0
    rk4_tgt_j = jnp.asarray(rk4_tgt)
    hlg_tgt = jnp.asarray(rng.normal(0.0, 3500.0, size=(B,)).astype(np.float32))
    hlg_mask = jnp.ones((B,), dtype=jnp.float32)
    u4 = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)

    obs_d = jnp.array([2, 13, 35, -1], dtype=jnp.int8)
    u37_d = jnp.asarray(rng.integers(1, 5, size=(B, 37)).astype(np.uint8))
    seat_d = jnp.array([0, 1, 2, 3], dtype=jnp.uint8)
    val_d = jnp.array([True, True, True, False], dtype=jnp.bool_)
    tgt_dv4_d = jnp.asarray(rng.normal(0.0, 0.6, size=(B, 4)).astype(np.float32))
    dcv_batch = (obs_d, u37_d, seat_d, val_d, tgt_dv4_d)

    rl_dcv = V72RlConfig(
        gens=1,
        batch_per_cohort=B,
        num_cohorts=1,
        horizon=4,
        draw_cv37_weight=0.25,
        privq_factorization_a=True,
    )

    fwd_calls = 0
    orig_fwd = rl_mod.forward_model

    def _counting_fwd(*f_args: Any, **f_kwargs: Any) -> Any:
        nonlocal fwd_calls
        fwd_calls += 1
        return orig_fwd(*f_args, **f_kwargs)

    with mock.patch.object(rl_mod, "forward_model", side_effect=_counting_fwd):
        (loss_1p, aux_1p), g_1p = jax.value_and_grad(
            lambda p: privq_minibatch_loss(
                p,
                q_cfg,
                rl_dcv,
                tokens_priv_bf16=tok_pub,
                tokens_priv_extra_bf16=tok_priv_ex,
                events_u32=ev,
                event_lens=el,
                chosen_desc_i8=ch_desc_j,
                returns=returns,
                rank4_soft_tgt=rk4_tgt_j,
                hlgauss_tgt=hlg_tgt,
                hlgauss_mask=hlg_mask,
                u4=u4,
                draw_cv37_batch=dcv_batch,
            ),
            has_aux=True,
        )(q_params)
    assert fwd_calls == 1, f"Single-pass DrawCV-37 must call forward_model 1x, got {fwd_calls}"

    def _two_pass_loss(p: dict[str, jax.Array]) -> tuple[jax.Array, dict[str, jax.Array]]:
        l_base, aux_base = privq_minibatch_loss(
            p,
            q_cfg,
            rl_dcv,
            tokens_priv_bf16=tok_pub,
            tokens_priv_extra_bf16=tok_priv_ex,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            returns=returns,
            rank4_soft_tgt=rk4_tgt_j,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            draw_cv37_batch=None,
        )
        enc_out = forward_model(
            p,
            q_cfg,
            tok_pub,
            tokens_priv_extra_bf16=tok_priv_ex,
            events_u32=ev,
            event_lens=el,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        sc_mid = extract_chosen_sc_mid_act(
            p, q_cfg, lax.stop_gradient(enc_out.encoded), ch_desc_j, None
        )
        d_hat = draw_cv37_forward(p, enc_out.encoded, sc_mid)
        l_dcv = draw_cv37_centered_mse_loss(d_hat, obs_d, u37_d, seat_d, val_d, tgt_dv4_d)
        l_tot = l_base + jnp.float32(rl_dcv.draw_cv37_weight) * l_dcv
        return l_tot, {**aux_base, "loss_draw_cv37": l_dcv, "loss_critic": l_tot}

    (loss_2p, aux_2p), g_2p = jax.value_and_grad(_two_pass_loss, has_aux=True)(q_params)
    assert abs(float(loss_1p) - float(loss_2p)) < 1.0e-6
    assert abs(float(aux_1p["loss_draw_cv37"]) - float(aux_2p["loss_draw_cv37"])) < 1.0e-6
    assert float(aux_1p["loss_draw_cv37"]) > 1.0e-4
    for k in q_params:
        diff_k = float(jnp.max(jnp.abs(g_1p[k] - g_2p[k])))
        assert diff_k < 1.0e-6, f"Single-pass vs two-pass grad mismatch on {k}: {diff_k}"

    # Verify exact 0.0 gradient leak into backbone/scorer and non-zero grad on draw_cv37.*
    g_base = jax.grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_dcv,
            tokens_priv_bf16=tok_pub,
            tokens_priv_extra_bf16=tok_priv_ex,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            returns=returns,
            rank4_soft_tgt=rk4_tgt_j,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            draw_cv37_batch=None,
        )[0]
    )(q_params)
    for k in q_params:
        if k.startswith("draw_cv37."):
            assert float(jnp.max(jnp.abs(g_base[k]))) == 0.0
        else:
            leak_k = float(jnp.max(jnp.abs(g_1p[k] - g_base[k])))
            assert leak_k == 0.0, f"DrawCV-37 leaked gradient {leak_k} into {k}!"
    assert float(jnp.max(jnp.abs(g_1p["draw_cv37.w_out"]))) > 1.0e-5


def test_draw_cv37_trainer_2col_sign_parity_and_fact_a_guard() -> None:
    """Trainer sweep emits 2-col (own, opp) with unified obs-E sign, and guards privq_factorization_a."""
    a_cfg = _tiny_actor_cfg()
    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=True)

    # 1. privq_factorization_a=False MUST raise ValueError when draw_cv37_weight > 0
    rl_bad = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        draw_cv37_weight=0.25,
        privq_factorization_a=False,
    )
    raised = False
    try:
        Hydra3TpuTrainer(a_cfg, q_cfg, rl_bad, pack_steps=2, seed=901, auto_warmup_compile=False)
    except ValueError as exc:
        raised = "privq_factorization_a" in str(exc)
    assert raised, "Expected ValueError when draw_cv37_weight > 0 with privq_factorization_a=False"

    # 2. Valid trainer wires 2-col DrawCV-37 estimator and sweep produces exact obs - E split
    rl_ok = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        aivat_in_rl=True,
        aivat_v28=True,
        imag_deal_m=4,
        draw_cv37_weight=0.25,
        privq_factorization_a=True,
        kl_ema_beta=0.0,
        unify_trunc_head=False,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_ok, pack_steps=2, seed=902, auto_warmup_compile=False
    )
    assert trainer._vr2_estimator is not None
    assert trainer._vr2_estimator.draw_cv37_cols == 2
    assert trainer._vr2_dim == 28 + 1 + 2

    rng = np.random.default_rng(903)
    ap = init_model_params(a_cfg, seed=904)
    qp = init_model_params(q_cfg, seed=905)
    qp["draw_cv37.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.35, size=qp["draw_cv37.w_out"].shape).astype(np.float32)
    )
    qp["draw_cv37.b_out"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=qp["draw_cv37.b_out"].shape).astype(np.float32)
    )

    T, Bc = 2, 4
    B_micro = T * Bc  # pack_steps=2 -> n_grp_total=1, B_micro=8
    tok_pub = jnp.asarray(
        rng.normal(0.0, 0.25, size=(1, B_micro, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    priv_ex = jnp.asarray(
        rng.normal(0.0, 0.25, size=(1, B_micro, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    desc_bk = np.zeros((1, B_micro, 32, 16), dtype=np.int8)
    for k_i in range(4):
        desc_bk[:, :, k_i, 0] = k_i
        desc_bk[:, :, k_i, 1] = 1
        desc_bk[:, :, k_i, 3] = k_i * 5
    actor_seat = np.arange(B_micro, dtype=np.int32).reshape(1, B_micro) & 3
    pkts_all = PackedRolloutGroup(
        tok_pub_bf16=tok_pub,
        priv_extra_bf16=priv_ex,
        events_u32=jnp.zeros((1, B_micro, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((1, B_micro), dtype=jnp.int32),
        desc_bk=jnp.asarray(desc_bk),
        legal_counts=jnp.full((1, B_micro), 4, dtype=jnp.int32),
        b1_cd1_u8=jnp.zeros((1, B_micro, 4, 37), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((1, B_micro, 3, 2), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((1, B_micro, 3, 2), dtype=jnp.uint32),
        actor_seat=jnp.asarray(actor_seat),
    )
    ch_local = jnp.asarray(rng.integers(0, 4, size=(1, B_micro)), dtype=jnp.int32)
    old_lp = (
        jnp.full((1, B_micro, 32), -1.0e30, dtype=jnp.float32)
        .at[:, :, :4]
        .set(jnp.float32(math.log(0.25)))
    )
    hero_all = jnp.ones((1, B_micro), dtype=jnp.bool_)

    obs_tb = jnp.asarray(rng.integers(0, 37, size=(T, Bc)), dtype=jnp.int8)
    u37_tb = jnp.asarray(rng.integers(1, 5, size=(T, Bc, 37)), dtype=jnp.uint8)
    is_new_tb = jnp.ones((T, Bc), dtype=jnp.uint8)
    draw_seat_tb = jnp.asarray(
        ((np.arange(T)[:, None] + np.arange(Bc)[None, :] + 1) & 3), jnp.uint8
    )
    outcomes_tb = StepOutcome(
        term_done=jnp.zeros((T, Bc), dtype=jnp.bool_),
        kyoku_done=jnp.zeros((T, Bc), dtype=jnp.bool_),
        term_rank4=jnp.zeros((T, Bc, 4), dtype=jnp.int32),
        ds4_pts=jnp.zeros((T, Bc, 4), dtype=jnp.float32),
        draw_obs_tile37=obs_tb,
        draw_u37_u8=u37_tb,
        draw_is_new=is_new_tb,
        draw_seat=draw_seat_tb,
    )
    boot_pkt = BootRawPacket(
        tok_pub_pad128_u16=jnp.zeros((Bc, SEQ_LEN, 128), dtype=jnp.uint16),
        priv_extra_u16=jnp.zeros((Bc, SEQ_LEN, PRIV_EXTRA_COLS), dtype=jnp.uint16),
        events_u32=jnp.zeros((Bc, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((Bc,), dtype=jnp.int32),
        actor_seat=jnp.arange(Bc, dtype=jnp.int32) & 3,
    )

    sweep_out = trainer._sweep_and_gae_no_ema(
        ap, qp, pkts_all, ch_local, old_lp, hero_all, outcomes_tb, (boot_pkt,)
    )
    draw_cv37_tb = sweep_out[-2]
    assert draw_cv37_tb.shape == (T, Bc, 4, 2), f"Expected (T, B, 4, 2), got {draw_cv37_tb.shape}"

    # Direct obs - E reference via compute_draw_cv37_trace + split_draw_cv37_own_opp
    ch_desc_ref = desc_bk[0, np.arange(B_micro), np.asarray(ch_local[0])]
    q_ref_out = forward_model(
        qp,
        q_cfg,
        tok_pub[0],
        tokens_priv_extra_bf16=priv_ex[0],
        events_u32=pkts_all.events_u32[0],
        event_lens=pkts_all.event_lens[0],
        desc_bk=pkts_all.desc_bk[0],
        legal_counts=pkts_all.legal_counts[0],
        return_dense_bk=True,
        u4=trainer.u4,
        skip_belief_heads=True,
    )
    sc_mid_ref = extract_chosen_sc_mid_act(qp, q_cfg, q_ref_out.encoded, jnp.asarray(ch_desc_ref))
    d_hat_ref = draw_cv37_forward(qp, q_ref_out.encoded, sc_mid_ref)
    delta_abs_ref = compute_draw_cv37_trace(
        d_hat_ref,
        obs_tb.reshape(B_micro),
        u37_tb.reshape(B_micro, 37),
        draw_seat_tb.reshape(B_micro),
        jnp.ones((B_micro,), dtype=jnp.bool_),
        actor_seat_b=pkts_all.actor_seat[0],
    )
    ref_tb = split_draw_cv37_own_opp(delta_abs_ref, draw_seat_tb.reshape(B_micro)).reshape(
        T, Bc, 4, 2
    )
    assert float(jnp.max(jnp.abs(draw_cv37_tb))) > 1.0e-4
    np.testing.assert_allclose(
        np.asarray(draw_cv37_tb), np.asarray(ref_tb), atol=1.0e-5, rtol=1.0e-5
    )


def test_draw_cv37_replay_slot_guard_zero_loss_and_grad() -> None:
    """Out-of-slot g_idx or slot_start=-1 masks val_b==False -> exact 0.0 loss_draw_cv37 & 0.0 grad."""
    a_cfg = _tiny_actor_cfg()
    q_cfg = _tiny_privq_cfg(enable_draw_cv37_head=True)
    rl_rep = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_replay_gens=2,
        critic_replay_passes=1,
        draw_cv37_weight=0.25,
        privq_factorization_a=True,
        critic_wd=0.0,
        region_b_wd=0.0,
        muon_wd=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        aivat_in_rl=False,
        unify_trunc_head=False,
    )
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_rep, pack_steps=2, seed=910, auto_warmup_compile=False
    )
    rng = np.random.default_rng(911)
    qp0 = init_model_params(q_cfg, seed=912)
    qp0["draw_cv37.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.3, size=qp0["draw_cv37.w_out"].shape).astype(np.float32)
    )
    qp0["draw_cv37.b_out"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=qp0["draw_cv37.b_out"].shape).astype(np.float32)
    )

    n_onpol_g = trainer._crit_n_grp_total
    s_total = 2 * n_onpol_g
    B_micro = trainer.pack_steps * trainer.rl_cfg.batch_per_cohort
    rk4_1h = np.zeros((s_total, B_micro, 4, 4), dtype=np.float32)
    rk4_1h[:, :, :, 0] = 1.0
    ch_desc = np.zeros((s_total, B_micro, 16), dtype=np.int8)
    ch_desc[:, :, 1] = 1
    crit_slab = CriticReplayGroup(
        tok_pub_bf16=jnp.asarray(
            rng.normal(0.0, 0.25, size=(s_total, B_micro, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(
                np.float32
            ),
            dtype=jnp.bfloat16,
        ),
        priv_extra_bf16=jnp.asarray(
            rng.normal(0.0, 0.25, size=(s_total, B_micro, SEQ_LEN, PRIV_EXTRA_COLS)).astype(
                np.float32
            ),
            dtype=jnp.bfloat16,
        ),
        events_u32=jnp.zeros((s_total, B_micro, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((s_total, B_micro), dtype=jnp.int32),
        chosen_desc_i8=jnp.asarray(ch_desc),
        returns=jnp.asarray(rng.normal(0.0, 0.4, size=(s_total, B_micro)).astype(np.float32)),
        rank4_soft_tgt=jnp.asarray(rk4_1h),
        hlgauss_tgt=jnp.asarray(
            rng.normal(0.0, 3000.0, size=(s_total, B_micro)).astype(np.float32)
        ),
        hlgauss_mask=jnp.ones((s_total, B_micro), dtype=jnp.float32),
    )
    dcv_base = (
        jnp.asarray(rng.integers(0, 37, size=(n_onpol_g, B_micro)), dtype=jnp.int8),
        jnp.asarray(rng.integers(1, 5, size=(n_onpol_g, B_micro, 37)), dtype=jnp.uint8),
        jnp.asarray(rng.integers(0, 4, size=(n_onpol_g, B_micro)), dtype=jnp.uint8),
        jnp.ones((n_onpol_g, B_micro), dtype=jnp.bool_),
        jnp.asarray(rng.normal(0.0, 0.7, size=(n_onpol_g, B_micro, 4)).astype(np.float32)),
    )

    def _run_case(grp_idx_val: int, slot_start_val: int) -> tuple[dict[str, jax.Array], float]:
        p_in = jax.tree.map(lambda x: jnp.array(x, copy=True), qp0)
        opt_in = init_opt_state(p_in, q_cfg, use_muon=True, opt_mode="muon")
        new_p, _, mb_aux, *_ = trainer._critic_mb_step(
            p_in,
            opt_in,
            crit_slab,
            jnp.full((trainer._crit_n_grp_mb,), grp_idx_val, dtype=jnp.int32),
            jnp.float32(1.0e-2),
            None,
            jnp.int32(1),
            jnp.bool_(False),
            jax.random.PRNGKey(0),
            jnp.int32(1),
            jnp.float32(0.0),
            None,
            jnp.bool_(False),
            None,
            None,
            None,
            None,
            dcv_base + (jnp.int32(slot_start_val),),
        )
        return new_p, float(mb_aux["loss_draw_cv37"])

    # Case A: in-slot (g_idx=0, slot_start=0) -> active DrawCV-37 loss & non-zero draw_cv37 update
    p_in_slot, l_in_slot = _run_case(0, 0)
    assert l_in_slot > 1.0e-4, f"Expected active DrawCV-37 loss in-slot, got {l_in_slot}"
    assert float(jnp.max(jnp.abs(p_in_slot["draw_cv37.w_out"] - qp0["draw_cv37.w_out"]))) > 1.0e-5

    # Case B: out-of-slot g_idx (g_idx=n_onpol_g, slot_start=0) -> exact 0.0 loss & 0.0 grad
    p_out_slot, l_out_slot = _run_case(n_onpol_g, 0)
    assert l_out_slot == 0.0, f"Expected exact 0.0 out-of-slot DrawCV-37 loss, got {l_out_slot}"
    for k in qp0:
        if k.startswith("draw_cv37."):
            np.testing.assert_array_equal(np.asarray(p_out_slot[k]), np.asarray(qp0[k]))

    # Case C: replay pass (g_idx=0, slot_start=-1) -> exact 0.0 loss & 0.0 grad
    p_replay, l_replay = _run_case(0, -1)
    assert l_replay == 0.0, f"Expected exact 0.0 replay DrawCV-37 loss, got {l_replay}"
    for k in qp0:
        if k.startswith("draw_cv37."):
            np.testing.assert_array_equal(np.asarray(p_replay[k]), np.asarray(qp0[k]))
