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
        actor_minibatch_loss,
        ensure_reading_head_params,
        generation_schedule,
        init_model_params,
        itertools,
        jax,
        jnp,
        math,
        np,
        opd_buffer_minibatch_loss,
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
        actor_minibatch_loss,
        ensure_reading_head_params,
        generation_schedule,
        init_model_params,
        itertools,
        jax,
        jnp,
        math,
        np,
        opd_buffer_minibatch_loss,
        reading_target_aux_loss,
    )


def test_opd_buffer_loss_and_opd_p0_p1_fixes() -> None:
    """5. opd_buffer_minibatch_loss + OPD-P0-6, OPD-P1-6, OPD-P1-7, OPD-P1-9 fixes."""
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=81)
    B = 6
    batch = _make_actor_batch(b_sz=B, seed=83, lc_vals=[4, 5, 3, 4, 4, 4], as_u16=True)

    # Get live actor logits to construct exact drift / retention / override tests
    from hydra3_tpu.model import forward_model

    out0 = forward_model(
        params,
        cfg,
        batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out0.action_logits is not None
    cur_logits = out0.action_logits.astype(jnp.float32)
    lc = batch["legal_counts"]
    valid_bk = jnp.arange(32)[None, :] < lc[:, None]
    cur_t1 = jnp.argmax(jnp.where(valid_bk, cur_logits, -1.0e30), axis=-1)

    # Construct sigma_star:
    # rows 0, 1: overrides (row 0 matches cur_t1 -> retained; row 1 shifts to (cur_t1+1)%lc -> unretained)
    # rows 2, 3, 4: non-override anchors
    # row 5: invalid padded row (valid_row_mask=False)
    sig_np = np.zeros((B, 32), dtype=np.float32)
    for b in range(B):
        k_n = int(lc[b])
        t1 = int(cur_t1[b])
        tgt = t1 if b == 0 else ((t1 + 1) % k_n)
        sig_np[b, :k_n] = 0.05 / max(k_n - 1, 1)
        sig_np[b, tgt] = 0.95
    sigma_star = jnp.asarray(sig_np, dtype=jnp.float32)
    q_comp = jnp.where(valid_bk, sigma_star * 0.5, 0.0)
    ov_mask = jnp.array([True, True, False, False, False, True], dtype=jnp.bool_)
    dq_gain = jnp.array([0.02, 0.06, 0.0, 0.0, 0.0, 0.10], dtype=jnp.float32)
    gamma_p = jnp.array([1.0, 0.8, 1.0, 0.5, 1.0, 1.0], dtype=jnp.float32)
    valid_rows = jnp.array([True, True, True, True, True, False], dtype=jnp.bool_)

    rl_buf = V72RlConfig(opd_buffer_anchor_weight=0.35, opd_skew_alpha=0.10)
    # 5a. Zero KL drift when old_logits == cur_logits; exact 0.5 override retention (row 0 vs row 1)
    (l_buf, aux_buf), g_buf = jax.value_and_grad(
        lambda p: opd_buffer_minibatch_loss(
            p,
            cfg,
            rl_buf,
            tok_pub_u16=batch["tokens_bf16"],
            events_u32=batch["events_u32"],
            event_lens=batch["event_lens"],
            desc_bk=batch["desc_bk"],
            legal_counts=lc,
            sigma_star=sigma_star,
            q_completed=q_comp,
            old_logits=cur_logits,
            override_mask=ov_mask,
            dq_gain=dq_gain,
            gamma_purif=gamma_p,
            valid_row_mask=valid_rows,
        ),
        has_aux=True,
    )(params)
    assert math.isfinite(float(l_buf)) and float(l_buf) > 0.0
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree.leaves(g_buf))
    assert float(aux_buf["opd_buf_kl_drift"]) < 1.0e-6
    assert abs(float(aux_buf["opd_buf_ov_retention"]) - 0.5) < 1.0e-6
    assert abs(float(aux_buf["opd_buf_active_rows"]) - 5.0) < 1.0e-6
    assert float(aux_buf["opd_buf_g_sq"]) > 0.0

    # Perturbed old_logits => strictly positive opd_buf_kl_drift
    old_shifted = cur_logits.at[:, 0].add(1.5)
    _, aux_drift = opd_buffer_minibatch_loss(
        params,
        cfg,
        rl_buf,
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=old_shifted,
        override_mask=ov_mask,
        dq_gain=dq_gain,
        gamma_purif=gamma_p,
        valid_row_mask=valid_rows,
    )
    assert float(aux_drift["opd_buf_kl_drift"]) > 0.05

    # EV-gain scaling check on pure override batch: dq_gain 0.02 (w=1.0) vs 0.06 (w=3.0) => exact 3x!
    ov_only = jnp.ones((B,), dtype=jnp.bool_)
    l_ev1, aux_ev1 = opd_buffer_minibatch_loss(
        params,
        cfg,
        rl_buf,
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=ov_only,
        dq_gain=jnp.full((B,), 0.02, dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    l_ev3, aux_ev3 = opd_buffer_minibatch_loss(
        params,
        cfg,
        rl_buf,
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=ov_only,
        dq_gain=jnp.full((B,), 0.06, dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    assert abs(float(l_ev3) / float(l_ev1) - 3.0) < 1.0e-5
    assert abs(float(aux_ev3["opd_buf_g_sq"]) / float(aux_ev1["opd_buf_g_sq"]) - 9.0) < 1.0e-4

    # Anchor weight check on pure anchor batch: anchor_weight 0.35 vs 0.70 => exact 2x!
    anc_only = jnp.zeros((B,), dtype=jnp.bool_)
    l_anc1, _ = opd_buffer_minibatch_loss(
        params,
        cfg,
        V72RlConfig(opd_buffer_anchor_weight=0.35),
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=anc_only,
        dq_gain=jnp.zeros((B,), dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    l_anc2, _ = opd_buffer_minibatch_loss(
        params,
        cfg,
        V72RlConfig(opd_buffer_anchor_weight=0.70),
        tok_pub_u16=batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=lc,
        sigma_star=sigma_star,
        q_completed=q_comp,
        old_logits=cur_logits,
        override_mask=anc_only,
        dq_gain=jnp.zeros((B,), dtype=jnp.float32),
        gamma_purif=jnp.ones((B,), dtype=jnp.float32),
        valid_row_mask=valid_rows,
    )
    assert abs(float(l_anc2) / float(l_anc1) - 2.0) < 1.0e-5

    # 5b. OPD-P1-6 (kl_ema masking), OPD-P1-7 (opd_g_opd_sq / opd_g_pg_sq), OPD-P0-6 (q_completed),
    #     OPD-P1-9 (100% override routing to EV-weighted ST-FKL even when q_at_tgt >= 0.15)
    b_opd = _make_actor_batch(b_sz=4, seed=91, lc_vals=[4, 4, 4, 4])
    # Set prior best = slot 0, target override = slot 1 (with moderate prior prob ~0.30 >= 0.15!)
    lp_mod = jnp.where(
        jnp.arange(32)[None, :] < 4,
        jnp.log(jnp.array([0.45, 0.30, 0.15, 0.10] + [1.0e-30] * 28, dtype=jnp.float32))[None, :],
        -1.0e30,
    )
    b_opd["old_logp"] = lp_mod
    b_opd["chosen_local"] = jnp.array([1, 1, 0, 0], dtype=jnp.int32)
    b_opd["adv_td"] = jnp.array([0.40, 0.20, -0.35, -0.15], dtype=jnp.float32)
    # 1-ply rollout q_priv is INVERTED (slot 1 < slot 0), while search q_completed is POSITIVE (slot 1 > slot 0)
    q_1ply = jnp.zeros((4, 32), dtype=jnp.float32).at[:, 0].set(0.5).at[:, 1].set(0.1)
    q_search = (
        jnp.zeros((4, 32), dtype=jnp.float32)
        .at[:, 0]
        .set(0.1)
        .at[:, 1]
        .set(jnp.array([0.50, 0.30, 0.45, 0.25], dtype=jnp.float32))
    )
    b_opd["q_priv"] = q_1ply
    sig_opd = jnp.zeros((4, 32), dtype=jnp.float32).at[:, 0].set(0.15).at[:, 1].set(0.85)
    hard_all = jnp.ones((4,), dtype=jnp.bool_)

    # OPD-P1-6: with opd_lambda=1.0 on all hard rows, changing ema_logp MUST produce 0.0 loss diff!
    rl_p16 = V72RlConfig(opd_mode="1ply", opd_lambda=1.0, kl_ema_beta=0.25, kl_ema_forward=True)
    b_opd_ema2 = dict(b_opd)
    b_opd_ema2["ema_logp"] = jnp.where(
        jnp.arange(32)[None, :] < 4,
        jnp.log(jnp.array([0.05, 0.05, 0.05, 0.85] + [1.0e-30] * 28, dtype=jnp.float32))[None, :],
        -1.0e30,
    )
    l_e1, _ = actor_minibatch_loss(
        params, cfg, rl_p16, opd_sigma_star=sig_opd, opd_hard_mask=hard_all, **b_opd
    )
    l_e2, _ = actor_minibatch_loss(
        params, cfg, rl_p16, opd_sigma_star=sig_opd, opd_hard_mask=hard_all, **b_opd_ema2
    )
    assert abs(float(l_e1 - l_e2)) < 1.0e-6, (
        f"OPD-P1-6 kl_ema leaked on hard rows: {float(l_e1 - l_e2)}"
    )

    # OPD-P0-6 + P1-7 + P1-9
    rl_p09 = V72RlConfig(opd_mode="1ply", opd_lambda=0.70, opd_ts_override_fkl=True)
    _, aux_1ply = actor_minibatch_loss(
        params,
        cfg,
        rl_p09,
        opd_sigma_star=sig_opd,
        opd_hard_mask=hard_all,
        **b_opd,
    )
    _, aux_search = actor_minibatch_loss(
        params,
        cfg,
        rl_p09,
        opd_sigma_star=sig_opd,
        opd_hard_mask=hard_all,
        opd_q_completed_bk=q_search,
        opd_override_mask=hard_all,
        opd_dq_gain=jnp.array([0.04, 0.04, 0.04, 0.04], dtype=jnp.float32),
        opd_gamma_purif=jnp.ones((4,), dtype=jnp.float32),
        **b_opd,
    )
    # OPD-P0-6: cal_sx flips from negative (inverted 1-ply q_priv) to positive (search q_completed)
    assert float(aux_1ply["opd_cal_sx"]) < 0.0
    assert float(aux_search["opd_cal_sx"]) > 0.0
    # OPD-P1-7: exact global RMS sufficient statistics exported & match opd_grad_ratio
    assert "opd_g_opd_sq" in aux_search and "opd_g_pg_sq" in aux_search
    ratio_check = math.sqrt(float(aux_search["opd_g_opd_sq"])) / max(
        math.sqrt(float(aux_search["opd_g_pg_sq"])), 1.0e-12
    )
    assert abs(ratio_check - float(aux_search["opd_grad_ratio"])) < 1.0e-5
    # OPD-P1-9: 100% of SPARTA-accepted overrides routed to ST-FKL regardless of prior prob >= 0.15
    assert abs(float(aux_search["opd_ts_fkl_rate"]) - 1.0) < 1.0e-6


def test_one_sided_kl_riichi_dama_mixed_face_symmetry() -> None:
    """6. Mixed-face symmetry: zero-yaku Riichi(A) gets exact 0.0 grad when yaku Dama(B) exists."""
    # Row 0: face A=5 (zero-yaku: Riichi(5) + Dama(5)), face B=8 (yaku-live: Riichi(8) + Dama(8)),
    #        plus junk fold Discard(12). Only face B may compete; Riichi(5) must get exact 0.0 grad.
    # Row 1: face A=5 (zero-yaku: Riichi(5) + Dama(5)), face B=8 (yaku-live: Dama(8) ONLY, no Riichi(8)).
    #        Must be completely inactive with exact 0.0 loss and 0.0 grad.
    desc = np.full((2, 32, 16), -1, dtype=np.int8)
    lc = np.array([5, 4], dtype=np.int32)
    desc[0, 0, [1, 3, 6]] = [3, 5, 1]  # Riichi(A=5), zero-yaku
    desc[0, 1, [1, 3, 6]] = [1, 5, 0]  # Dama(A=5), zero-yaku
    desc[0, 2, [1, 3, 6]] = [3, 8, 1]  # Riichi(B=8), yaku-live
    desc[0, 3, [1, 3, 6]] = [1, 8, 0]  # Dama(B=8), yaku-live
    desc[0, 4, [1, 3, 6]] = [1, 12, 0]  # Junk fold(12)

    desc[1, 0, [1, 3, 6]] = [3, 5, 1]  # Riichi(A=5), zero-yaku
    desc[1, 1, [1, 3, 6]] = [1, 5, 0]  # Dama(A=5), zero-yaku
    desc[1, 2, [1, 3, 6]] = [1, 8, 0]  # Dama(B=8), yaku-live (no matching Riichi(8))
    desc[1, 3, [1, 3, 6]] = [1, 12, 0]  # Junk fold(12)

    z = (
        jnp.zeros((2, 32), dtype=jnp.float32)
        .at[0, 0]
        .set(4.0)
        .at[0, 1]
        .set(-2.0)
        .at[0, 2]
        .set(2.0)
        .at[0, 3]
        .set(-2.0)  # p_d(B) = sigmoid(-4.0) ~= 0.018 < 0.15
        .at[1, 0]
        .set(3.0)
        .at[1, 1]
        .set(-1.0)
        .at[1, 2]
        .set(-2.0)
    )
    yaku34 = jnp.zeros((2, 34), dtype=jnp.float32).at[0, 8].set(1.0).at[1, 8].set(1.0)
    valid = jnp.arange(32, dtype=jnp.int32)[None, :] < jnp.asarray(lc)[:, None]
    desc_j = jnp.asarray(desc)
    kind = desc_j[:, :, 1].astype(jnp.int32)
    face = desc_j[:, :, 3].astype(jnp.int32)
    decl = desc_j[:, :, 6].astype(jnp.int32)
    has_win = jnp.zeros((2,), dtype=jnp.bool_)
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

    expected_l0 = math.log(p_t) - float(jax.nn.log_sigmoid(jnp.float32(-4.0)))
    assert bool(act_d[0]) and (not bool(act_d[1]))
    assert abs(float(loss_d[0]) - expected_l0) < 1.0e-5
    assert float(loss_d[1]) == 0.0
    # Zero-yaku Riichi(A), zero-yaku Dama(A), and junk fold MUST receive exact 0.0 grad!
    assert float(g_d[0, 0]) == 0.0, f"Zero-yaku Riichi(A) got non-zero grad: {g_d[0, 0]}"
    assert float(g_d[0, 1]) == 0.0, f"Zero-yaku Dama(A) got non-zero grad: {g_d[0, 1]}"
    assert float(g_d[0, 4]) == 0.0
    # Yaku-bearing face B competes symmetrically: Riichi(B) pulled down, Dama(B) pulled up
    assert float(g_d[0, 2]) > 0.0 and float(g_d[0, 3]) < 0.0
    assert abs(float(g_d[0, 2] + g_d[0, 3])) < 1.0e-6
    assert float(jnp.max(jnp.abs(g_d[1]))) == 0.0

    # Ragged parity for both loss and per-candidate gradient
    g_rag_l, desc_rag_l, z_rag_l = [], [], []
    for b in range(2):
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
        2,
        p_t,
        dama_yaku_live_34=yaku34,
        one_sided=True,
    )
    g_r = jax.grad(
        lambda zz: jnp.sum(
            _conditional_riichi_dama_fkl_ragged(
                zz,
                valid_rag,
                g_rag,
                g_rag,
                desc_rag,
                has_win,
                2,
                p_t,
                dama_yaku_live_34=yaku34,
                one_sided=True,
            )[0]
        )
    )(z_rag)

    assert bool(jnp.array_equal(act_d, act_r))
    assert float(jnp.max(jnp.abs(loss_d - loss_r))) < 1.0e-6
    assert float(g_r[0]) == 0.0, f"Ragged zero-yaku Riichi(A) got non-zero grad: {g_r[0]}"
    assert float(g_r[1]) == 0.0
    assert float(g_r[4]) == 0.0
    assert float(g_r[2]) > 0.0 and float(g_r[3]) < 0.0
    assert abs(float(g_r[2] - g_d[0, 2])) < 1.0e-6
    assert abs(float(g_r[3] - g_d[0, 3])) < 1.0e-6
    assert float(jnp.max(jnp.abs(g_r[5:]))) == 0.0


def test_reading_target_balanced_prior_init_and_cosine_anneal() -> None:
    """7. ReadingTarget prior-bias init, balanced 8-term weighting, and cosine schedule anneal."""
    cfg = _tiny_actor_cfg(depth=1)
    exp_b_opp = np.asarray([-2.0, -2.0, -1.0, -0.5, 1.0, -3.5, 0.15, 0.01], dtype=np.float32)
    exp_b_tile = np.asarray([0.01, -3.5, -3.5], dtype=np.float32)

    p_init = init_model_params(cfg, seed=101, include_reading_heads=True)
    p_ens = ensure_reading_head_params(init_model_params(cfg, seed=101), cfg)
    for p_cur in (p_init, p_ens):
        assert float(jnp.max(jnp.abs(p_cur["reading.w_opp_seat"]))) == 0.0
        assert float(jnp.max(jnp.abs(p_cur["reading.w_tile_dpts"]))) == 0.0
        assert np.allclose(np.asarray(p_cur["reading.b_opp_seat"]), exp_b_opp, atol=1.0e-7)
        assert np.allclose(np.asarray(p_cur["reading.b_tile_dpts"]), exp_b_tile, atol=1.0e-7)

    # Pre-existing reading biases must be preserved untouched by ensure_reading_head_params
    p_trained = dict(p_ens)
    custom_b = jnp.full((8,), 0.42, dtype=jnp.float32)
    p_trained["reading.b_opp_seat"] = custom_b
    p_kept = ensure_reading_head_params(p_trained, cfg)
    assert np.array_equal(np.asarray(p_kept["reading.b_opp_seat"]), np.asarray(custom_b))

    # Balanced 8-term weighting: l_shanten down-weighted 0.25x vs l_tenpai and 16x vs l_dpts_huber
    priv_np = np.zeros((1, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32)
    opp_in = jnp.zeros((1, 3, 8), dtype=jnp.float32)
    tile_in = jnp.zeros((1, 34, 3), dtype=jnp.float32).at[0, :, 0].set(0.1)
    hero_m = jnp.ones((1,), dtype=jnp.bool_)
    (l_bal, aux_bal), (g_opp, g_tile) = jax.value_and_grad(
        lambda o, t: reading_target_aux_loss(
            o, t, jnp.asarray(priv_np, dtype=jnp.bfloat16), hero_m
        ),
        argnums=(0, 1),
        has_aux=True,
    )(opp_in, tile_in)
    assert math.isfinite(float(l_bal)) and float(l_bal) > 0.0
    for k in (
        "loss_reading",
        "reading_tenpai_bce",
        "reading_shanten_ce",
        "reading_dama_tenpai_bce",
        "reading_dpts_huber",
        "reading_rii_wait_bce",
    ):
        assert k in aux_bal and math.isfinite(float(aux_bal[k]))
    # Exact analytical weights: tenpai = 1/8, shanten = 0.25/8, dpts_huber = 4/8
    tenpai_w = float(jnp.sum(g_opp[0, :, 0])) / 0.5
    shanten_w = float(jnp.sum(g_opp[0, :, 1])) / (-0.75)
    dpts_w = float(jnp.sum(g_tile[0, :, 0])) / 0.1
    assert abs(tenpai_w - 0.125) < 1.0e-5, f"Unexpected tenpai weight: {tenpai_w}"
    assert abs(shanten_w - 0.03125) < 1.0e-5, f"Unexpected shanten weight: {shanten_w}"
    assert abs(dpts_w - 0.5) < 1.0e-5, f"Unexpected dpts_huber weight: {dpts_w}"

    # generation_schedule: constant when reading_target_end < 0, smooth cosine when >= 0
    rl_const = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        reading_target_weight=0.04,
        reading_target_end=-1.0,
    )
    for g_chk in (1, 640, 1280):
        assert (
            abs(float(generation_schedule(g_chk, rl_const)["reading_target_weight"]) - 0.04) < 1e-7
        )

    rl_cos = V72RlConfig(
        gens=1280,
        stage_target_gens=1280,
        critic_warmup_gens=0,
        reading_target_weight=0.10,
        reading_target_end=0.015,
    )
    gens_probe = (1, 320, 640, 960, 1280)
    vals = [
        float(generation_schedule(g_chk, rl_cos)["reading_target_weight"]) for g_chk in gens_probe
    ]
    assert abs(vals[0] - 0.10) < 1.0e-7
    assert abs(vals[-1] - 0.015) < 1.0e-7
    for prev_v, next_v in itertools.pairwise(vals):
        assert prev_v > next_v, f"Expected monotonic cosine anneal, got {vals}"
    expected_mid = 0.015 + (0.10 - 0.015) * 0.5 * (1.0 + math.cos(math.pi * (639.0 / 1279.0)))
    assert abs(vals[2] - expected_mid) < 1.0e-6

    # actor_minibatch_loss respects dynamic scalar reading_target_weight argument
    batch = _make_actor_batch(b_sz=4, seed=103)
    priv_u16 = _f32_to_bf16_u16(np.repeat(priv_np, 4, axis=0))
    l_hi, aux_hi = actor_minibatch_loss(
        p_ens,
        cfg,
        rl_cos,
        tokens_priv_extra_bf16=priv_u16,
        reading_target_weight=jnp.float32(0.10),
        **batch,
    )
    l_lo, aux_lo = actor_minibatch_loss(
        p_ens,
        cfg,
        rl_cos,
        tokens_priv_extra_bf16=priv_u16,
        reading_target_weight=jnp.float32(0.015),
        **batch,
    )
    assert abs(float(aux_hi["loss_reading"] - aux_lo["loss_reading"])) < 1.0e-6
    assert abs(float(l_hi - l_lo) - (0.10 - 0.015) * float(aux_hi["loss_reading"])) < 1.0e-5
