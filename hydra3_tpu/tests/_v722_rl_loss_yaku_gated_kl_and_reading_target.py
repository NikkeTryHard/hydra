from __future__ import annotations

try:
    from _v722_rl_loss_common import (
        PRIV_EXTRA_COLS,
        SEQ_LEN,
        V72RlConfig,
        _conditional_riichi_dama_fkl_dense,
        _conditional_riichi_dama_fkl_ragged,
        _f32_to_bf16_u16,
        _make_actor_batch,
        _tiny_actor_cfg,
        _tiny_privq_cfg,
        actor_minibatch_loss,
        ensure_reading_head_params,
        init_model_params,
        jax,
        jnp,
        math,
        np,
        payoff_vector,
        privq_minibatch_loss,
        privq_tql_attn_entropy_loss,
        reading_target_aux_loss,
    )
except ModuleNotFoundError:
    from tests._v722_rl_loss_common import (
        PRIV_EXTRA_COLS,
        SEQ_LEN,
        V72RlConfig,
        _conditional_riichi_dama_fkl_dense,
        _conditional_riichi_dama_fkl_ragged,
        _f32_to_bf16_u16,
        _make_actor_batch,
        _tiny_actor_cfg,
        _tiny_privq_cfg,
        actor_minibatch_loss,
        ensure_reading_head_params,
        init_model_params,
        jax,
        jnp,
        math,
        np,
        payoff_vector,
        privq_minibatch_loss,
        privq_tql_attn_entropy_loss,
        reading_target_aux_loss,
    )


def test_one_sided_yaku_gated_kl_riichi_dama() -> None:
    """3. Algo-BUG-2 one-sided yaku-gated kl_riichi_dama (dense, ragged & actor_minibatch_loss)."""
    # 4 states:
    # 0: dama_yaku_live=0.0 (zero-yaku tenpai, p_d < 0.15) -> 0.0 loss, 0.0 grad!
    # 1: dama_yaku_live=1.0, p_d >= 0.15 (p_d ~= 0.50) -> 0.0 loss, 0.0 grad (zero restoring pull!)
    # 2: dama_yaku_live=1.0, p_d < 0.15 (p_d ~= 0.018) -> positive loss, pulls Dama UP, Riichi DOWN!
    # 3: has_win=True, dama_yaku_live=1.0, p_d < 0.15 -> 0.0 loss, 0.0 grad!
    desc = np.full((4, 32, 16), -1, dtype=np.int8)
    lc = np.array([4, 4, 4, 5], dtype=np.int32)
    for b in range(4):
        desc[b, 0, [1, 3, 6]] = [3, 5, 1]  # Riichi(face=5)
        desc[b, 1, [1, 3, 6]] = [1, 5, 0]  # Dama(face=5)
        desc[b, 2, [1, 3, 6]] = [1, 12, 0]  # Junk fold(face=12)
        desc[b, 3, [1, 3, 6]] = [7, 20, 0]  # Ankan(face=20)
    desc[3, 4, [1, 3, 6]] = [10, 5, 0]  # Tsumo win

    z = (
        jnp.zeros((4, 32), dtype=jnp.float32)
        .at[0, 0]
        .set(3.0)
        .at[0, 1]
        .set(-1.0)  # p_d = sigmoid(-4) ~= 0.018
        .at[1, 0]
        .set(0.0)
        .at[1, 1]
        .set(0.0)  # p_d = 0.50 >= 0.15
        .at[2, 0]
        .set(3.0)
        .at[2, 1]
        .set(-1.0)  # p_d = sigmoid(-4) ~= 0.018 < 0.15
        .at[3, 0]
        .set(3.0)
        .at[3, 1]
        .set(-1.0)  # has_win=True
    )
    yaku34 = (
        jnp.zeros((4, 34), dtype=jnp.float32).at[1, 5].set(1.0).at[2, 5].set(1.0).at[3, 5].set(1.0)
    )
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < jnp.asarray(lc)[:, None]
    desc_j = jnp.asarray(desc)
    kind = desc_j[:, :, 1].astype(jnp.int32)
    face = desc_j[:, :, 3].astype(jnp.int32)
    decl = desc_j[:, :, 6].astype(jnp.int32)
    has_win = jnp.any(valid & ((kind == 9) | (kind == 10)), axis=-1)

    p_t = 0.15
    loss_d, act_d = _conditional_riichi_dama_fkl_dense(
        z, valid, kind, face, decl, has_win, p_t, dama_yaku_live_34=yaku34, one_sided=True
    )
    g_d = jax.grad(
        lambda zz: jnp.sum(
            _conditional_riichi_dama_fkl_dense(
                zz, valid, kind, face, decl, has_win, p_t, dama_yaku_live_34=yaku34, one_sided=True
            )[0]
        )
    )(z)

    # Row 0 (zero-yaku): inactive, 0.0 loss, 0.0 grad
    assert not bool(act_d[0])
    assert float(loss_d[0]) == 0.0
    assert float(jnp.max(jnp.abs(g_d[0]))) == 0.0
    # Row 1 (yaku-live, p_d=0.50 >= 0.15): active, 0.0 loss, 0.0 grad (no pull back to Riichi!)
    assert bool(act_d[1])
    assert float(loss_d[1]) == 0.0
    assert float(jnp.max(jnp.abs(g_d[1]))) == 0.0
    # Row 2 (yaku-live, p_d < 0.15): positive loss, Dama grad < 0, Riichi grad > 0, junk/ankan == 0
    assert bool(act_d[2])
    expected_l2 = math.log(p_t) - float(jax.nn.log_sigmoid(jnp.float32(-4.0)))
    assert abs(float(loss_d[2]) - expected_l2) < 1.0e-5
    assert float(g_d[2, 1]) < 0.0, f"Expected Dama logit pull UP (grad < 0), got {g_d[2, 1]}"
    assert float(g_d[2, 0]) > 0.0, f"Expected Riichi logit pull DOWN (grad > 0), got {g_d[2, 0]}"
    assert abs(float(g_d[2, 0] + g_d[2, 1])) < 1.0e-6
    assert float(g_d[2, 2]) == 0.0 and float(g_d[2, 3]) == 0.0
    # Row 3 (has_win): inactive, 0.0 loss, 0.0 grad
    assert not bool(act_d[3])
    assert float(loss_d[3]) == 0.0
    assert float(jnp.max(jnp.abs(g_d[3]))) == 0.0

    # Dense vs ragged exact parity
    g_rag_l, desc_rag_l, z_rag_l = [], [], []
    for b in range(4):
        for k in range(int(lc[b])):
            g_rag_l.append(b)
            desc_rag_l.append(desc[b, k])
            z_rag_l.append(float(z[b, k]))
    g_rag = jnp.asarray(g_rag_l, dtype=jnp.int32)
    z_rag = jnp.asarray(z_rag_l, dtype=jnp.float32)
    desc_rag = jnp.asarray(np.stack(desc_rag_l, axis=0), dtype=jnp.int8)
    valid_rag = jnp.ones((len(g_rag_l),), dtype=jnp.bool_)
    loss_r, act_r = _conditional_riichi_dama_fkl_ragged(
        z_rag,
        valid_rag,
        g_rag,
        g_rag,
        desc_rag,
        has_win,
        4,
        p_t,
        dama_yaku_live_34=yaku34,
        one_sided=True,
    )
    assert bool(jnp.array_equal(act_d, act_r))
    assert float(jnp.max(jnp.abs(loss_d - loss_r))) < 1.0e-6

    # End-to-end actor_minibatch_loss wiring with uint16-packed tokens_bf16 col 112
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=51)
    batch = _make_actor_batch(b_sz=4, seed=53, lc_vals=lc.tolist(), as_u16=False)
    tok_np = np.array(batch["tokens_bf16"].astype(jnp.float32), copy=True)
    tok_np[:, 0:34, 112] = 0.0  # all zero-yaku -> kl_riichi_dama must be exact 0.0!
    batch["tokens_bf16"] = _f32_to_bf16_u16(tok_np)
    batch["desc_bk"] = desc_j
    rl_rd_os = V72RlConfig(
        kl_riichi_dama_beta=0.05,
        p_dama_target=0.15,
        kl_riichi_dama_one_sided=True,
    )
    _, aux_zero_yaku = actor_minibatch_loss(params, cfg, rl_rd_os, **batch)
    assert float(aux_zero_yaku["kl_riichi_dama"]) == 0.0


def test_reading_target_and_privq_tql_losses() -> None:
    """4. reading_target_aux_loss & privq_tql_attn_entropy_loss (standalone + model wiring)."""
    rng = np.random.default_rng(61)
    B = 4
    opp_out = jnp.asarray(rng.normal(scale=0.5, size=(B, 3, 8)), dtype=jnp.float32)
    tile_out = jnp.asarray(rng.normal(scale=0.5, size=(B, 34, 3)), dtype=jnp.float32)
    priv_np = np.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32)
    priv_np[:, 35:38, 0] = rng.integers(0, 7, size=(B, 3)) / 7.0  # shanten / 7
    priv_np[:, 35:38, 2] = (rng.random((B, 3)) > 0.6).astype(np.float32)  # tenpai
    priv_np[:, 35:38, 10] = (rng.random((B, 3)) > 0.8).astype(np.float32)  # dama tenpai
    priv_np[:, 35:38, 11] = rng.uniform(0.0, 0.75, size=(B, 3))  # opp dora
    priv_np[:, 35:38, 12] = rng.uniform(0.0, 0.5, size=(B, 3))  # opp live waits
    priv_np[:, 0:34, 11] = (rng.random((B, 34)) > 0.85).astype(np.float32)  # danger mask
    priv_np[:, 0:34, 12] = priv_np[:, 0:34, 11] * rng.uniform(0.125, 0.75, size=(B, 34))
    priv_np[:, 0:34, 13] = (rng.random((B, 34)) > 0.9).astype(np.float32)  # any rii wait
    priv_np[:, 0:34, 14] = (rng.random((B, 34)) > 0.92).astype(np.float32)  # any dama wait
    priv_bf16 = jnp.asarray(priv_np, dtype=jnp.bfloat16)
    priv_u16 = _f32_to_bf16_u16(priv_np)
    hero_mask = jnp.array([True, False, True, False], dtype=jnp.bool_)

    (l_bf, aux_bf), (g_opp, g_tile) = jax.value_and_grad(
        lambda o, t: reading_target_aux_loss(o, t, priv_bf16, hero_mask),
        argnums=(0, 1),
        has_aux=True,
    )(opp_out, tile_out)
    l_u16, _ = reading_target_aux_loss(opp_out, tile_out, priv_u16, hero_mask)
    assert math.isfinite(float(l_bf)) and float(l_bf) > 0.0
    assert abs(float(l_bf - l_u16)) < 1.0e-6, "bf16 vs u16 bitcast parity mismatch"
    for k in ("loss_reading", "reading_tenpai_bce", "reading_shanten_ce", "reading_dpts_huber"):
        assert k in aux_bf and math.isfinite(float(aux_bf[k]))
    assert bool(jnp.all(jnp.isfinite(g_opp))) and bool(jnp.all(jnp.isfinite(g_tile)))
    # Non-hero rows 1 & 3 must have EXACT 0.0 gradient!
    assert float(jnp.max(jnp.abs(g_opp[1]))) == 0.0 and float(jnp.max(jnp.abs(g_opp[3]))) == 0.0
    assert float(jnp.max(jnp.abs(g_tile[1]))) == 0.0 and float(jnp.max(jnp.abs(g_tile[3]))) == 0.0
    # Hero rows 0 & 2 must have non-zero gradients
    assert float(jnp.max(jnp.abs(g_opp[0]))) > 0.0 and float(jnp.max(jnp.abs(g_tile[0]))) > 0.0

    # All-False hero mask => exact 0.0 loss & 0.0 grad
    zero_mask = jnp.zeros((B,), dtype=jnp.bool_)
    (l_z, _), (gz_opp, gz_tile) = jax.value_and_grad(
        lambda o, t: reading_target_aux_loss(o, t, priv_bf16, zero_mask),
        argnums=(0, 1),
        has_aux=True,
    )(opp_out, tile_out)
    assert float(l_z) == 0.0
    assert float(jnp.max(jnp.abs(gz_opp))) == 0.0 and float(jnp.max(jnp.abs(gz_tile))) == 0.0

    # Verify 4x danger weighting on tile_dpts_out[:, :, 0]
    priv_w_test = np.zeros((1, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32)
    priv_w_test[0, 0, 11] = 1.0  # tile 0 danger (4x)
    priv_w_test[0, 1, 11] = 0.0  # tile 1 safe (1x)
    tile_w_in = jnp.zeros((1, 34, 3), dtype=jnp.float32).at[0, 0, 0].set(0.1).at[0, 1, 0].set(0.1)
    g_w_tile = jax.grad(
        lambda t: reading_target_aux_loss(
            jnp.zeros((1, 3, 8), dtype=jnp.float32),
            t,
            jnp.asarray(priv_w_test, dtype=jnp.bfloat16),
            jnp.ones((1,), dtype=jnp.bool_),
        )[0]
    )(tile_w_in)
    assert abs(float(g_w_tile[0, 0, 0]) / float(g_w_tile[0, 1, 0]) - 4.0) < 1.0e-5

    # End-to-end actor_minibatch_loss wiring with real Track A ensure_reading_head_params
    a_cfg = _tiny_actor_cfg(depth=1)
    a_params = ensure_reading_head_params(init_model_params(a_cfg, seed=67), a_cfg)
    a_batch = _make_actor_batch(b_sz=B, seed=69)
    rl_read = V72RlConfig(reading_target_weight=0.10)
    (l_read_tot, aux_read), g_read = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, a_cfg, rl_read, tokens_priv_extra_bf16=priv_u16, **a_batch
        ),
        has_aux=True,
    )(a_params)
    assert math.isfinite(float(l_read_tot))
    assert "loss_reading" in aux_read and float(aux_read["loss_reading"]) > 0.0
    for rk in (
        "reading.w_opp_seat",
        "reading.b_opp_seat",
        "reading.w_tile_dpts",
        "reading.b_tile_dpts",
    ):
        assert bool(jnp.all(jnp.isfinite(g_read[rk])))
        assert float(jnp.max(jnp.abs(g_read[rk]))) > 0.0, f"Zero grad on {rk}"

    # 4b. privq_tql_attn_entropy_loss standalone + end-to-end privq_minibatch_loss wiring
    ent_above = jnp.array([0.20, 0.30, 0.45, 0.55, 0.60, 0.70], dtype=jnp.float32)
    (l_ab, aux_ab), g_ab = jax.value_and_grad(
        lambda e: privq_tql_attn_entropy_loss(e, target=0.45, start_layer=2), has_aux=True
    )(ent_above)
    assert float(l_ab) == 0.0 and float(jnp.max(jnp.abs(g_ab))) == 0.0
    for i in range(6):
        assert f"privq_attn_ent_l{i}" in aux_ab
    assert "loss_privq_tql_ent" in aux_ab

    ent_low = jnp.array([0.20, 0.30, 0.50, 0.35, 0.30, 0.45], dtype=jnp.float32)
    (l_lo, _), g_lo = jax.value_and_grad(
        lambda e: privq_tql_attn_entropy_loss(e, target=0.45, start_layer=2), has_aux=True
    )(ent_low)
    expected_tql = (0.0 + 0.10**2 + 0.15**2 + 0.0) / 4.0
    assert abs(float(l_lo) - expected_tql) < 1.0e-6
    assert float(g_lo[0]) == 0.0 and float(g_lo[1]) == 0.0 and float(g_lo[2]) == 0.0
    assert float(g_lo[3]) < 0.0 and float(g_lo[4]) < 0.0

    # End-to-end privq_minibatch_loss wiring with Track A privq_tql_attn_entropy_probe
    q_cfg = _tiny_privq_cfg(depth=3)
    q_params = init_model_params(q_cfg, seed=71)
    tok_pub = a_batch["tokens_bf16"]
    ev_u32 = a_batch["events_u32"]
    ev_len = a_batch["event_lens"]
    ch_desc = a_batch["desc_bk"][:, 0, :]
    u4 = payoff_vector("arena")
    # Use target=0.999 so L2 entropy is guaranteed < target for non-zero gradient check
    rl_tql = V72RlConfig(privq_tql_attn_ent_beta=0.5, privq_tql_attn_ent_target=0.999)
    tql_sub = (tok_pub[:2], priv_u16[:2], ev_u32[:2], ev_len[:2])
    (l_q, aux_q), g_q = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_tql,
            tokens_priv_bf16=tok_pub,
            tokens_priv_extra_bf16=priv_bf16,
            events_u32=ev_u32,
            event_lens=ev_len,
            chosen_desc_i8=ch_desc,
            returns=jnp.zeros((B,), dtype=jnp.float32),
            rank4_soft_tgt=jnp.full((B, 4, 4), 0.25, dtype=jnp.float32),
            hlgauss_tgt=jnp.zeros((B,), dtype=jnp.float32),
            hlgauss_mask=jnp.ones((B,), dtype=jnp.float32),
            u4=u4,
            tql_sub_batch=tql_sub,
        ),
        has_aux=True,
    )(q_params)
    assert math.isfinite(float(l_q))
    assert float(aux_q["loss_privq_tql_ent"]) > 0.0
    assert "privq_attn_ent_l0" in aux_q and "privq_attn_ent_l2" in aux_q
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(g_q))
