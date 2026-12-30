from __future__ import annotations

try:
    from _wave145_trainer_packed_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        WIRE_VERSION_V72,
        Any,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        Path,
        TerminalVerifiedRing,
        V72RlConfig,
        _assert_raises,
        _flat_raw_k_split_bounds,
        _flat_slice_start,
        _flat_total_words,
        _make_lean_raw1_slices,
        _make_raw_k_slices,
        _make_synthetic_packed_batch,
        _make_tiny_model_cfgs,
        default_max_events_for_wire,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        pack_rollout_infer_params,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._wave145_trainer_packed_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        WIRE_VERSION_V72,
        Any,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        Path,
        TerminalVerifiedRing,
        V72RlConfig,
        _assert_raises,
        _flat_raw_k_split_bounds,
        _flat_slice_start,
        _flat_total_words,
        _make_lean_raw1_slices,
        _make_raw_k_slices,
        _make_synthetic_packed_batch,
        _make_tiny_model_cfgs,
        default_max_events_for_wire,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        pack_rollout_infer_params,
        tempfile,
    )


def test_forward_and_actor_critic_mb_step_parity(tmp_path: Path | None = None) -> None:
    """Verify packed vs unpacked parity across forward_model, raw1 rollout/pipe, actor_mb_step, critic_mb_step, S3 replay, and TV ring."""
    actor_cfg, privq_cfg = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V72)
    bc = 4
    n_cohorts = 1
    horizon = 4
    pack_steps = 2
    b_micro = pack_steps * bc  # 8
    n_grp = (n_cohorts * horizon) // pack_steps  # 2
    max_ev = default_max_events_for_wire(WIRE_VERSION_V72)

    base_rl_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": bc,
        "num_cohorts": n_cohorts,
        "horizon": horizon,
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "q_rk4_weight": 0.0,
        "q_mse_weight": 0.0,
        "rank4_weight": 1.0,
        "hlgauss_weight": 0.15,
        "s3_privq_replay": True,
        "critic_replay_gens": 2,
        "tv_critic_slots": 0,
    }
    rl_unp = V72RlConfig(**base_rl_kw, packed_tok_pub=False)
    rl_pk = V72RlConfig(**base_rl_kw, packed_tok_pub=True)

    ap = init_model_params(actor_cfg, seed=11)
    qp = init_model_params(privq_cfg, seed=22)
    state_unp = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=33, use_muon=False, opt_mode="adamw"
    )
    state_pk = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=33, use_muon=False, opt_mode="adamw"
    )

    tr_unp = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_unp, pack_steps=pack_steps, auto_warmup_compile=False
    )
    tr_pk = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_pk, pack_steps=pack_steps, auto_warmup_compile=False
    )

    n_tot = n_grp * b_micro
    tile_np, meta_u16, tok_bf16 = _make_synthetic_packed_batch(n_tot, seed=555)
    tile_all = jnp.asarray(tile_np, dtype=jnp.uint32).reshape(n_grp, b_micro, TOK_TILE_U32_COLS)
    meta_all = jax.lax.bitcast_convert_type(
        jnp.asarray(meta_u16, dtype=jnp.uint16), jnp.bfloat16
    ).reshape(n_grp, b_micro, TOK_META_ROWS, 128)
    tok_all = tok_bf16.reshape(n_grp, b_micro, 39, PUBLIC_WIRE_WIDTH)

    rng = np.random.default_rng(77)
    priv_all = jnp.asarray(
        rng.normal(0.0, 0.3, size=(n_grp, b_micro, 39, PRIV_EXTRA_COLS)), dtype=jnp.bfloat16
    )
    ev_all = jnp.zeros((n_grp, b_micro, max_ev), dtype=jnp.uint32)
    el_all = jnp.zeros((n_grp, b_micro), dtype=jnp.int32)
    desc_np = np.zeros((n_grp, b_micro, 32, 16), dtype=np.int8)
    for g in range(n_grp):
        for i in range(b_micro):
            for k in range(6):
                desc_np[g, i, k, 0] = k
                desc_np[g, i, k, 1] = 1
                desc_np[g, i, k, 3] = (i + k) % 34
    desc_all = jnp.asarray(desc_np, dtype=jnp.int8)
    lc_all = jnp.full((n_grp, b_micro), 6, dtype=jnp.int32)
    seat_all = jnp.asarray(rng.integers(0, 4, size=(n_grp, b_micro), dtype=np.int32))
    dummy_b1 = jnp.zeros((n_grp, 1, 1, 1), dtype=jnp.uint8)
    dummy_b2 = jnp.zeros((n_grp, 1, 1, 1), dtype=jnp.uint32)

    # 1. forward_model 0-ULP parity
    fwd_u = forward_model(
        state_unp.actor,
        actor_cfg,
        tok_all[0],
        events_u32=ev_all[0],
        event_lens=el_all[0],
        desc_bk=desc_all[0],
        legal_counts=lc_all[0],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    fwd_p = forward_model(
        state_pk.actor,
        actor_cfg,
        None,
        tokens_packed=(tile_all[0], meta_all[0]),
        events_u32=ev_all[0],
        event_lens=el_all[0],
        desc_bk=desc_all[0],
        legal_counts=lc_all[0],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert fwd_u.action_logits is not None and fwd_p.action_logits is not None
    assert float(jnp.max(jnp.abs(fwd_u.action_logits - fwd_p.action_logits))) == 0.0

    # 2. raw1_selfplay rollout + stack_and_pack + pipe_privq + pipe_actor parity
    sl_u = _make_raw_k_slices(1, bc, wire_version=WIRE_VERSION_V72, packed_tok_pub=False)
    sl_p = _make_raw_k_slices(1, bc, wire_version=WIRE_VERSION_V72, packed_tok_pub=True)
    _, sl_u_lean, _, _, _, _ = _make_lean_raw1_slices(sl_u, bc)
    _, sl_p_lean, _, _, _, _ = _make_lean_raw1_slices(sl_p, bc)
    _, s_tok_u, _, s_priv_u, _, s_tail_u = _flat_raw_k_split_bounds(sl_u_lean, bc)
    _, s_meta_p, _, s_priv_p, _, s_tail_p = _flat_raw_k_split_bounds(sl_p_lean, bc)

    def _fill_step_bufs(step_idx: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        g_i, off_i = divmod(step_idx * bc, b_micro)
        u_arr = np.zeros((_flat_total_words(sl_u_lean),), dtype=np.uint32)
        p_arr = np.zeros((_flat_total_words(sl_p_lean),), dtype=np.uint32)
        tok_s = np.asarray(
            jax.lax.bitcast_convert_type(tok_all[g_i, off_i : off_i + bc], jnp.uint16)
        )
        tile_s = np.asarray(tile_all[g_i, off_i : off_i + bc], dtype=np.uint32)
        meta_s = np.asarray(
            jax.lax.bitcast_convert_type(meta_all[g_i, off_i : off_i + bc], jnp.uint16)
        )
        priv_s = np.asarray(
            jax.lax.bitcast_convert_type(priv_all[g_i, off_i : off_i + bc], jnp.uint16)
        )
        desc_s = np.asarray(desc_all[g_i, off_i : off_i + bc], dtype=np.int8)
        lc_s = np.asarray(lc_all[g_i, off_i : off_i + bc], dtype=np.int32)
        seat_s = np.asarray(seat_all[g_i, off_i : off_i + bc], dtype=np.int32)

        u_arr[s_tok_u : s_tok_u + (bc * 39 * 128) // 2] = tok_s.view(np.uint32).reshape(-1)
        u_arr[s_priv_u : s_priv_u + (bc * 39 * PRIV_EXTRA_COLS) // 2] = priv_s.view(
            np.uint32
        ).reshape(-1)
        p_arr[s_meta_p : s_meta_p + (bc * TOK_META_ROWS * 128) // 2] = meta_s.view(
            np.uint32
        ).reshape(-1)
        p_arr[s_priv_p : s_priv_p + (bc * 39 * PRIV_EXTRA_COLS) // 2] = priv_s.view(
            np.uint32
        ).reshape(-1)
        s_t_p = _flat_slice_start(sl_p_lean, "tok_tile_u32")
        p_arr[s_t_p : s_t_p + bc * TOK_TILE_U32_COLS] = tile_s.reshape(-1)

        for arr, sl in ((u_arr, sl_u_lean), (p_arr, sl_p_lean)):
            s_d = _flat_slice_start(sl, "desc_bk")
            arr[s_d : s_d + (bc * 32 * 16) // 4] = desc_s.view(np.uint32).reshape(-1)
            s_l = _flat_slice_start(sl, "legal_counts")
            arr[s_l : s_l + bc] = lc_s.view(np.uint32)
            s_a = _flat_slice_start(sl, "actor_seat")
            arr[s_a : s_a + bc] = seat_s.view(np.uint32)

        bf_dt = np.dtype(jnp.bfloat16)
        return (
            jnp.asarray(u_arr[:s_tail_u].view(bf_dt)),
            jnp.asarray(u_arr[s_tail_u:]),
            jnp.asarray(p_arr[:s_tail_p].view(bf_dt)),
            jnp.asarray(p_arr[s_tail_p:]),
        )

    steps = [_fill_step_bufs(s) for s in range(n_cohorts * horizon)]
    a_inf = pack_rollout_infer_params(state_unp.actor, actor_cfg)
    ro_u = tr_unp._get_rollout_step_selfplay_raw1_fn(sl_u_lean)
    ro_p = tr_pk._get_rollout_step_selfplay_raw1_fn(sl_p_lean)
    rk_raw = jax.random.key_data(jax.random.key(99))
    _, ch_u0, lp_u0 = ro_u(a_inf, steps[0][0], steps[0][1], rk_raw, jnp.float32(1.0))
    _, ch_p0, lp_p0 = ro_p(a_inf, steps[0][2], steps[0][3], rk_raw, jnp.float32(1.0))
    assert np.array_equal(np.asarray(ch_u0), np.asarray(ch_p0))
    assert float(jnp.max(jnp.abs(lp_u0 - lp_p0))) == 0.0

    pq_pipe_u = tr_unp._get_pipe_privq_group_fn(
        "raw1_selfplay", slices=sl_u_lean, k_pipe=pack_steps
    )
    pq_pipe_p = tr_pk._get_pipe_privq_group_fn("raw1_selfplay", slices=sl_p_lean, k_pipe=pack_steps)
    v_u = pq_pipe_u(
        state_unp.privq_ema,
        tuple(s[0] for s in steps[:pack_steps]),
        tuple(s[1] for s in steps[:pack_steps]),
        None,
    )
    v_p = pq_pipe_p(
        state_pk.privq_ema,
        tuple(s[2] for s in steps[:pack_steps]),
        tuple(s[3] for s in steps[:pack_steps]),
        None,
    )
    assert float(jnp.max(jnp.abs(v_u - v_p))) == 0.0

    ae_pipe_u = tr_unp._get_pipe_actor_ema_group_fn(
        "raw1_selfplay", slices=sl_u_lean, k_pipe=pack_steps
    )
    ae_pipe_p = tr_pk._get_pipe_actor_ema_group_fn(
        "raw1_selfplay", slices=sl_p_lean, k_pipe=pack_steps
    )
    ones_bm = jnp.ones((b_micro,), dtype=jnp.bool_)
    ema_u = ae_pipe_u(
        state_unp.actor_ema,
        tuple(s[0] for s in steps[:pack_steps]),
        tuple(s[1] for s in steps[:pack_steps]),
        ones_bm,
    )
    ema_p = ae_pipe_p(
        state_pk.actor_ema,
        tuple(s[2] for s in steps[:pack_steps]),
        tuple(s[3] for s in steps[:pack_steps]),
        ones_bm,
    )
    assert float(jnp.max(jnp.abs(ema_u - ema_p))) == 0.0

    pack_p = tr_pk._get_stack_and_pack_raw1_selfplay_fn(sl_p_lean)
    pkts_packed, _, _, _ = pack_p(
        tuple(s[2] for s in steps),
        tuple(s[3] for s in steps),
        tuple(jnp.zeros((bc,), dtype=jnp.int32) for _ in steps),
        tuple(jnp.zeros((bc, 32), dtype=jnp.float32) for _ in steps),
    )
    assert pkts_packed.tok_pub_bf16 is None
    assert pkts_packed.tok_tile_u32 is not None and pkts_packed.tok_meta_bf16 is not None
    assert pkts_packed.tok_tile_u32.shape == (n_grp, b_micro, TOK_TILE_U32_COLS)
    assert pkts_packed.tok_meta_bf16.shape == (n_grp, b_micro, TOK_META_ROWS, 128)

    # 3. actor_mb_step gradient & loss/kl_ema parity
    pkts_unp = PackedRolloutGroup(
        tok_pub_bf16=tok_all,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        desc_bk=desc_all,
        legal_counts=lc_all,
        b1_cd1_u8=dummy_b1,
        b2_wait_u32=dummy_b2,
        b2_danger_u32=dummy_b2,
        actor_seat=seat_all,
    )
    pkts_pk = PackedRolloutGroup(
        tok_pub_bf16=None,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        desc_bk=desc_all,
        legal_counts=lc_all,
        b1_cd1_u8=dummy_b1,
        b2_wait_u32=dummy_b2,
        b2_danger_u32=dummy_b2,
        actor_seat=seat_all,
        tok_tile_u32=tile_all,
        tok_meta_bf16=meta_all,
    )

    ch_all = jnp.asarray(rng.integers(0, 6, size=(n_grp, b_micro), dtype=np.int32))
    old_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro, 32)).astype(np.float32))
    v_bk_all = jnp.arange(32, dtype=jnp.int32)[None, None, :] < lc_all[:, :, None]
    old_lp_all = jnp.where(
        v_bk_all,
        jax.nn.log_softmax(jnp.where(v_bk_all, old_logits, -1.0e30), axis=-1),
        -1.0e30,
    )
    ema_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro, 32)).astype(np.float32))
    ema_lp_all = jnp.where(
        v_bk_all,
        jax.nn.log_softmax(jnp.where(v_bk_all, ema_logits, -1.0e30), axis=-1),
        -1.0e30,
    )
    q_all = jnp.zeros((n_grp, b_micro, 32), dtype=jnp.float32)
    hero_all = jnp.ones((n_grp, b_micro), dtype=jnp.bool_)
    adv_all = jnp.asarray(rng.normal(0.0, 1.0, size=(n_grp, b_micro)).astype(np.float32))
    rk4_all = jax.nn.softmax(
        jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro, 4, 4)).astype(np.float32)),
        axis=-1,
    )
    hlg_all = jnp.asarray(rng.normal(0.0, 5000.0, size=(n_grp, b_micro)).astype(np.float32))
    hlgm_all = jnp.ones((n_grp, b_micro), dtype=jnp.float32)
    mb_idx = jnp.arange(n_grp, dtype=jnp.int32)

    a_new_u, _, aux_u, gn_u, _, _, nf_u = tr_unp._actor_mb_step(
        jax.tree.map(jnp.copy, state_unp.actor),
        jax.tree.map(jnp.copy, state_unp.actor_opt),
        pkts_unp,
        ch_all,
        old_lp_all,
        ema_lp_all,
        q_all,
        hero_all,
        adv_all,
        rk4_all,
        hlg_all,
        hlgm_all,
        mb_idx,
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(0.0),
        jnp.float32(1.0e-3),
    )
    a_new_p, _, aux_p, gn_p, _, _, nf_p = tr_pk._actor_mb_step(
        jax.tree.map(jnp.copy, state_pk.actor),
        jax.tree.map(jnp.copy, state_pk.actor_opt),
        pkts_pk,
        ch_all,
        old_lp_all,
        ema_lp_all,
        q_all,
        hero_all,
        adv_all,
        rk4_all,
        hlg_all,
        hlgm_all,
        mb_idx,
        jnp.float32(0.0),
        jnp.float32(1.0),
        jnp.float32(0.0),
        jnp.float32(1.0e-3),
    )
    assert not bool(nf_u) and not bool(nf_p)
    assert abs(float(aux_u["loss_total"]) - float(aux_p["loss_total"])) < 1.0e-5
    assert abs(float(aux_u["loss_pg"]) - float(aux_p["loss_pg"])) < 1.0e-5
    assert abs(float(aux_u["kl_ema"]) - float(aux_p["kl_ema"])) < 1.0e-5
    assert abs(float(gn_u) - float(gn_p)) < 1.0e-5
    max_a_diff = max(float(jnp.max(jnp.abs(a_new_u[k] - a_new_p[k]))) for k in state_unp.actor)
    assert max_a_diff < 1.0e-5, f"actor_mb_step param diff {max_a_diff}"

    # 4. critic_mb_step + ContiguousCriticReplayRing + s3_privq_replay=True parity
    ch_desc_all = desc_all[:, :, 0, :]
    ret_all = jnp.asarray(rng.normal(0.0, 0.5, size=(n_grp, b_micro)).astype(np.float32))
    slab_u = CriticReplayGroup(
        tok_pub_bf16=tok_all,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        chosen_desc_i8=ch_desc_all,
        returns=ret_all,
        rank4_soft_tgt=rk4_all,
        hlgauss_tgt=hlg_all,
        hlgauss_mask=hlgm_all,
    )
    slab_p = CriticReplayGroup(
        tok_pub_bf16=None,
        priv_extra_bf16=priv_all,
        events_u32=ev_all,
        event_lens=el_all,
        chosen_desc_i8=ch_desc_all,
        returns=ret_all,
        rank4_soft_tgt=rk4_all,
        hlgauss_tgt=hlg_all,
        hlgauss_mask=hlgm_all,
        tok_tile_u32=tile_all,
        tok_meta_bf16=meta_all,
    )
    dev = jax.devices()[0]
    ring_u = ContiguousCriticReplayRing(2, n_grp)
    ring_p = ContiguousCriticReplayRing(2, n_grp)
    ring_u.push_generation_slab(slab_u, dev)
    ring_p.push_generation_slab(slab_p, dev)
    assert ring_p.slab is not None and ring_p.slab.tok_pub_bf16 is None
    assert ring_p.allocated_bytes < ring_u.allocated_bytes

    tv_k = jax.random.key(42)
    q_new_u, _, c_aux_u, _, cgn_u, _, _, cnf_u = tr_unp._critic_mb_step(
        jax.tree.map(jnp.copy, state_unp.privq),
        jax.tree.map(jnp.copy, state_unp.privq_opt),
        ring_u.slab,
        mb_idx,
        jnp.float32(1.0e-3),
        None,
        jnp.int32(1),
        jnp.bool_(False),
        tv_k,
        jnp.int32(0),
        jnp.float32(0.0),
        None,
        jnp.bool_(False),
    )
    q_new_p, _, c_aux_p, _, cgn_p, _, _, cnf_p = tr_pk._critic_mb_step(
        jax.tree.map(jnp.copy, state_pk.privq),
        jax.tree.map(jnp.copy, state_pk.privq_opt),
        ring_p.slab,
        mb_idx,
        jnp.float32(1.0e-3),
        None,
        jnp.int32(1),
        jnp.bool_(False),
        tv_k,
        jnp.int32(0),
        jnp.float32(0.0),
        None,
        jnp.bool_(False),
    )
    assert not bool(cnf_u) and not bool(cnf_p)
    assert abs(float(c_aux_u["loss_critic"]) - float(c_aux_p["loss_critic"])) < 1.0e-5
    assert abs(float(cgn_u) - float(cgn_p)) < 1.0e-5
    max_q_diff = max(float(jnp.max(jnp.abs(q_new_u[k] - q_new_p[k]))) for k in state_unp.privq)
    assert max_q_diff < 1.0e-5, f"critic_mb_step s3_privq_replay param diff {max_q_diff}"

    # 5. TerminalVerifiedRing packed capture, commit, save/load, sync, and tv_unif_eval parity
    u4_np = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    tv_u = TerminalVerifiedRing(
        1, 8, u4_np, capacity=256, unif_eval_cap=256, seed=5, use_cpp_bridge=False
    )
    tv_p = TerminalVerifiedRing(
        1,
        8,
        u4_np,
        capacity=256,
        unif_eval_cap=256,
        seed=5,
        use_cpp_bridge=False,
        packed_tok_pub=True,
    )
    idx_cap = np.arange(8, dtype=np.int32)
    priv_8 = np.asarray(jax.lax.bitcast_convert_type(priv_all[0], jnp.uint16))
    ev_8 = np.asarray(ev_all[0])
    el_8 = np.asarray(el_all[0])
    cd_8 = np.asarray(ch_desc_all[0])
    st_8 = np.asarray(seat_all[0], dtype=np.int8)
    tok_8 = np.asarray(jax.lax.bitcast_convert_type(tok_all[0], jnp.uint16))
    tv_u.store_captured_rows(0, idx_cap, tok_8, priv_8, ev_8, el_8, cd_8, st_8)
    tv_p.store_captured_rows(
        0, idx_cap, (tile_np[:8], meta_u16[:8]), priv_8, ev_8, el_8, cd_8, st_8
    )
    td = np.ones((8,), dtype=np.bool_)
    rk4_term = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (8, 1))
    assert tv_u.commit_terminals(0, td, rk4_term) == 8
    assert tv_p.commit_terminals(0, td, rk4_term) == 8
    assert tv_p.v_fill == tv_u.v_fill and tv_p.u_fill == tv_u.u_fill

    with tempfile.TemporaryDirectory() as td_str:
        npz_path = (tmp_path if tmp_path is not None else Path(td_str)) / "tv_packed.npz"
        tv_p.save_state_npz(npz_path)
        tv_p2 = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=5,
            use_cpp_bridge=False,
            packed_tok_pub=True,
        )
        assert tv_p2.load_state_npz(npz_path) is True

        # API guards: capture_uniform_cpp_into (non-packed pool), capture_step, and empty cross-mode load_state_npz.
        _assert_raises(
            ValueError,
            "packed pool",
            lambda: tv_p.capture_uniform_cpp_into(None, 0, np.zeros((8,), dtype=np.int32)),
        )
        _assert_raises(
            ValueError,
            "capture_step",
            lambda: tv_p.capture_step(
                0,
                tok_8,
                priv_8,
                ev_8,
                el_8,
                cd_8,
                st_8,
                np.full((8,), 4, dtype=np.int32),
                np.zeros((8,), dtype=np.uint8),
                np.zeros((8,), dtype=np.uint8),
            ),
        )
        tv_cap_step = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=9,
            c_tv=1.0,
            p_calib=1.0,
            use_cpp_bridge=False,
            packed_tok_pub=True,
        )
        tv_cap_step.capture_step(
            0,
            (tile_np[:8], meta_u16[:8]),
            priv_8,
            ev_8,
            el_8,
            cd_8,
            st_8,
            np.full((8,), 4, dtype=np.int32),
            np.zeros((8,), dtype=np.uint8),
            np.zeros((8,), dtype=np.uint8),
        )
        assert tv_cap_step.pending_count() == 8

        # Empty cross-mode load_state_npz must return False in BOTH directions.
        empty_pk = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=1,
            use_cpp_bridge=False,
            packed_tok_pub=True,
        )
        empty_unp = TerminalVerifiedRing(
            1,
            8,
            u4_np,
            capacity=256,
            unif_eval_cap=256,
            seed=1,
            use_cpp_bridge=False,
            packed_tok_pub=False,
        )
        empty_pk_npz = (tmp_path if tmp_path is not None else Path(td_str)) / "empty_pk.npz"
        empty_unp_npz = (tmp_path if tmp_path is not None else Path(td_str)) / "empty_unp.npz"
        empty_pk.save_state_npz(empty_pk_npz)
        empty_unp.save_state_npz(empty_unp_npz)
        assert empty_unp.load_state_npz(empty_pk_npz) is False
        assert empty_pk.load_state_npz(empty_unp_npz) is False
        assert empty_pk.load_state_npz(empty_pk_npz) is True
        assert empty_unp.load_state_npz(empty_unp_npz) is True
    assert tv_p2.v_fill == tv_p.v_fill and tv_p2.u_fill == tv_p.u_fill
    ring_dev = tv_p2.sync_verified_to_device(dev)
    assert ring_dev[0].shape == (256, TOK_TILE_U32_COLS) and ring_dev[0].dtype == jnp.uint32
    assert ring_dev[1].shape == (256, TOK_META_ROWS, 128) and ring_dev[1].dtype == jnp.bfloat16

    ub_u = tv_u.sample_uniform_eval_batch_split(4, dev)
    ub_p = tv_p.sample_uniform_eval_batch_split(4, dev)
    ev_aux_u = tr_unp._tv_unif_eval(state_unp.privq_ema, *ub_u)
    ev_aux_p = tr_pk._tv_unif_eval(state_pk.privq_ema, (ub_p[0], ub_p[1]), *ub_p[2:])
    assert abs(float(ev_aux_u["tv_v_rk4_ce"]) - float(ev_aux_p["tv_v_rk4_ce"])) < 1.0e-5
