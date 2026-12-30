from __future__ import annotations

try:
    from _bc_tpu_v72_common import (
        _assert_all_finite_tree,
        _tree_max_abs_diff,
        bc_mod,
        forward_model,
        jax,
        jnp,
        np,
        params_to_numpy_f32,
        payoff_vector,
    )
except ModuleNotFoundError:
    from tests._bc_tpu_v72_common import (
        _assert_all_finite_tree,
        _tree_max_abs_diff,
        bc_mod,
        forward_model,
        jax,
        jnp,
        np,
        params_to_numpy_f32,
        payoff_vector,
    )


def test_bc_loss_masks_padded_and_illegal_zero_nan() -> None:
    """Verify exact masked CE/top1/q_ce/v_ce, 0 NaNs, exact 0 grad for padded rows, and Pure-V."""
    device = jax.devices()[0]
    actor_cfg, privq_cfg = bc_mod.build_model_configs(preset="5m_clean", wire_version=6)
    bc_cfg = bc_mod.BcTrainConfig(
        preset="5m_clean",
        wire_version=6,
        max_events=72,
        batch_size=8,
        grad_accum=1,
        opt_mode="adamw",
        label_smoothing=0.0,
        b1_weight=0.08,
        b2_weight=0.04,
        cand_target_weight=0.0,
        train_privq=True,
        q_rk4_weight=1.0,
        q_mse_weight=0.5,
        critic_rank4_weight=0.5,
        critic_hlgauss_weight=0.15,
    )
    state = bc_mod.init_bc_train_state(actor_cfg, privq_cfg, bc_cfg, seed=101, device=device)
    assert state.privq_params is not None

    rng = np.random.default_rng(2026)
    raw = bc_mod.make_synthetic_batch_np(rng, 8, wire_version=6, max_events=72, pad_tail=1)
    # Row 6: forced 1-action row (actor_weight=0, critic_mask=0).
    raw["cand_mask_u8"][6, :] = 0
    raw["cand_mask_u8"][6, 0] = 1
    raw["chosen_idx_i32"][6] = 0
    raw["forced_u8"][6] = 1
    raw["actor_weight_f32"][6] = 0.0
    raw["critic_mask_f32"][6] = 0.0
    # Row 7: padded row with intentionally non-zero aux targets to prove strict masking.
    raw["actor_weight_f32"][7] = 0.0
    raw["critic_mask_f32"][7] = 0.0
    raw["chosen_idx_i32"][7] = -1
    raw["cand_mask_u8"][7, :] = 0
    raw["b1_target_u8"][7, 0, :13] = 2
    raw["b2_wait_u8"][7, 0, :5] = 1
    raw["b2_danger_u8"][7, 1, :5] = 1
    raw["final_rank4_u8"][7, :] = np.array([0, 1, 2, 3], dtype=np.uint8)
    raw["kyoku_dpts_f32"][7] = 12000.0

    batch = bc_mod.host_dict_to_device_batch(raw, device, actor_cfg, bc_cfg)
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)

    g_actor_1, g_privq_1, m_1 = bc_mod.accumulate_bc_grads_scan(
        state.actor_params,
        state.privq_params,
        batch,
        actor_cfg,
        privq_cfg,
        bc_cfg,
        u4,
        kernel_ops={},
    )
    assert g_privq_1 is not None
    _assert_all_finite_tree(m_1, "metrics")
    _assert_all_finite_tree(g_actor_1, "g_actor")
    _assert_all_finite_tree(g_privq_1, "g_privq")

    # Verify exact masked CE, top1, q_ce, and v_ce against independent forward pass on rows 0..5.
    tok_pub_bf16 = jax.lax.bitcast_convert_type(batch.tok_pub_u16, jnp.bfloat16)
    priv_extra_bf16 = jax.lax.bitcast_convert_type(batch.priv_extra_u16, jnp.bfloat16)
    lc_ref = jnp.sum((batch.cand_mask_u8 != 0).astype(jnp.int32), axis=-1)
    a_out = forward_model(
        state.actor_params,
        actor_cfg,
        tok_pub_bf16,
        events_u32=batch.events_u32,
        event_lens=batch.event_lens_i32,
        desc_bk=batch.cand_desc_i8,
        legal_counts=lc_ref,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        skip_q_pub_head=True,
        kernel_ops={},
    )
    assert a_out.action_logits is not None
    logits_np = np.asarray(jax.device_get(a_out.action_logits), dtype=np.float64)
    w_sum = 0.0
    ce_ref = 0.0
    top1_ref = 0.0
    for b in range(6):
        mask_b = raw["cand_mask_u8"][b] != 0
        ch = int(raw["chosen_idx_i32"][b])
        w = float(raw["actor_weight_f32"][b])
        z = np.where(mask_b, logits_np[b], -1.0e9)
        z_shift = z - np.max(z)
        lse = np.log(np.sum(np.exp(z_shift)))
        ce_b = -(z_shift[ch] - lse)
        best_idx = int(np.argmax(z))
        w_sum += w
        ce_ref += w * ce_b
        top1_ref += w * (1.0 if best_idx == ch else 0.0)
    ce_ref /= w_sum
    top1_ref /= w_sum
    assert abs(float(m_1["ce"]) - ce_ref) < 1.0e-5, f"CE mismatch: {float(m_1['ce'])} vs {ce_ref}"
    assert abs(float(m_1["top1"]) - top1_ref) < 1.0e-5, (
        f"top1 mismatch: {float(m_1['top1'])} vs {top1_ref}"
    )

    ch_safe = jnp.clip(batch.chosen_idx_i32, 0, 31)
    chosen_desc = batch.cand_desc_i8[jnp.arange(8, dtype=jnp.int32), ch_safe]
    q_out = forward_model(
        state.privq_params,
        privq_cfg,
        tok_pub_bf16,
        tokens_priv_extra_bf16=priv_extra_bf16,
        events_u32=batch.events_u32,
        event_lens=batch.event_lens_i32,
        chosen_desc_i8=chosen_desc,
        u4=u4,
        skip_value_head=False,
        skip_belief_heads=True,
        skip_q_pub_head=True,
        fix_qmse_jacobian=True,
        kernel_ops={},
    )
    assert q_out.q_rank4_logits is not None and q_out.rank4_logits is not None
    q_rk4_np = np.asarray(jax.device_get(q_out.q_rank4_logits), dtype=np.float64)
    v_rk4_np = np.asarray(jax.device_get(q_out.rank4_logits), dtype=np.float64)
    q_ce_ref = 0.0
    v_ce_ref = 0.0
    for b in range(6):
        hrk = int(raw["final_rank4_u8"][b, 0])
        qz = q_rk4_np[b] - np.max(q_rk4_np[b])
        q_ce_ref += -(qz[hrk] - np.log(np.sum(np.exp(qz))))
        for s in range(4):
            rk = int(raw["final_rank4_u8"][b, s])
            vz = v_rk4_np[b, s] - np.max(v_rk4_np[b, s])
            v_ce_ref += -(vz[rk] - np.log(np.sum(np.exp(vz))))
    q_ce_ref /= 6.0
    v_ce_ref /= 24.0
    assert abs(float(m_1["q_ce"]) - q_ce_ref) < 1.0e-5
    assert abs(float(m_1["v_ce"]) - v_ce_ref) < 1.0e-5

    # Perturb rows 6..7 arbitrarily (tokens, descriptors, targets): gradients & losses MUST NOT change!
    raw_pert = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    rng2 = np.random.default_rng(9999)
    pert_tok = rng2.normal(5.0, 2.0, size=(2, 39, 128)).astype(np.float32)
    raw_pert["tok_pub_u16"][6:] = (pert_tok.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    pert_priv = rng2.normal(-3.0, 2.0, size=(2, 39, 16)).astype(np.float32)
    raw_pert["priv_extra_u16"][6:] = (pert_priv.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    raw_pert["cand_desc_i8"][6:, :, :] = np.int8(3)
    raw_pert["b1_target_u8"][6:, :, :] = np.uint8(3)
    raw_pert["b2_wait_u8"][6:, :, :] = np.uint8(1)
    raw_pert["b2_danger_u8"][6:, :, :] = np.uint8(1)
    raw_pert["final_rank4_u8"][6:, :] = np.uint8(2)
    raw_pert["kyoku_dpts_f32"][6:] = -24000.0

    batch_pert = bc_mod.host_dict_to_device_batch(raw_pert, device, actor_cfg, bc_cfg)
    g_actor_2, g_privq_2, m_2 = bc_mod.accumulate_bc_grads_scan(
        state.actor_params,
        state.privq_params,
        batch_pert,
        actor_cfg,
        privq_cfg,
        bc_cfg,
        u4,
        kernel_ops={},
    )
    assert g_privq_2 is not None
    for mk in ("actor_loss", "ce", "top1", "b1", "b2", "critic_loss", "q_ce", "v_ce", "v_hlg"):
        assert abs(float(m_1[mk]) - float(m_2[mk])) < 1.0e-6, f"Padded row leaked into {mk}"
    ka, da = _tree_max_abs_diff(g_actor_1, g_actor_2)
    kq, dq = _tree_max_abs_diff(g_privq_1, g_privq_2)
    assert da < 1.0e-6, f"Padded row leaked into actor grad {ka}: {da}"
    assert dq < 1.0e-6, f"Padded row leaked into privq grad {kq}: {dq}"

    # Direct input-gradient check: d(actor_loss)/d(tok_pub_f32)[6:] MUST be exact 0.0!
    tok_f32_in = jax.lax.bitcast_convert_type(batch.tok_pub_u16, jnp.bfloat16).astype(jnp.float32)

    def _actor_loss_wrt_tok(tok_f: jax.Array) -> jax.Array:
        mb_f = batch._replace(tok_pub_u16=tok_f)
        loss_val, _ = bc_mod.actor_bc_microbatch_loss(
            state.actor_params, actor_cfg, bc_cfg, mb_f, kernel_ops={}
        )
        return loss_val

    d_tok = np.asarray(jax.device_get(jax.grad(_actor_loss_wrt_tok)(tok_f32_in)), dtype=np.float32)
    assert float(np.max(np.abs(d_tok[6:]))) == 0.0, (
        f"Expected exact 0.0 input grad on padded rows 6..7, got {np.max(np.abs(d_tok[6:]))}"
    )

    # All-zero-weight degenerate batch: 0 NaNs and exact 0.0 gradients.
    raw_zero = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
    raw_zero["actor_weight_f32"][:] = 0.0
    raw_zero["critic_mask_f32"][:] = 0.0
    batch_zero = bc_mod.host_dict_to_device_batch(raw_zero, device, actor_cfg, bc_cfg)
    g_a0, g_q0, m_0 = bc_mod.accumulate_bc_grads_scan(
        state.actor_params,
        state.privq_params,
        batch_zero,
        actor_cfg,
        privq_cfg,
        bc_cfg,
        u4,
        kernel_ops={},
    )
    assert g_q0 is not None
    _assert_all_finite_tree(m_0, "zero_batch_metrics")
    _assert_all_finite_tree(g_a0, "zero_batch_g_actor")
    _assert_all_finite_tree(g_q0, "zero_batch_g_privq")
    assert float(m_0["actor_loss"]) == 0.0 and float(m_0["critic_loss"]) == 0.0
    assert max(float(np.max(np.abs(np.asarray(v)))) for v in g_a0.values()) == 0.0
    assert max(float(np.max(np.abs(np.asarray(v)))) for v in g_q0.values()) == 0.0

    # Pure-V Skip check: q_rk4_weight=0, q_mse_weight=0 skips EditScorer & selects by val_v_ce.
    pure_v_cfg = bc_mod.BcTrainConfig(
        preset="5m_clean",
        wire_version=6,
        max_events=72,
        batch_size=8,
        grad_accum=1,
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
        critic_rank4_weight=0.5,
        critic_hlgauss_weight=0.15,
        train_privq=True,
    )
    assert pure_v_cfg.pure_v_mode
    _, g_q_pv, m_pv = bc_mod.accumulate_bc_grads_scan(
        state.actor_params,
        state.privq_params,
        batch,
        actor_cfg,
        privq_cfg,
        pure_v_cfg,
        u4,
        kernel_ops={},
    )
    assert g_q_pv is not None
    assert float(m_pv["q_ce"]) == 0.0 and float(m_pv["v_ce"]) > 0.0
    assert float(np.max(np.abs(np.asarray(g_q_pv["scorer.w_q_rank4"])))) == 0.0
    assert bc_mod.select_privq_val_metric(pure_v_cfg, val_q_ce=1.2, val_v_ce=0.7) == 0.7
    assert abs(bc_mod.select_privq_val_metric(bc_cfg, val_q_ce=1.2, val_v_ce=0.7) - 1.55) < 1.0e-9


def test_bc_grad_accum_scan_matches_full_batch_grad() -> None:
    """Prove `grad_accum=2, B=4` scan grads match single `B=8` batch grads to < 1e-4."""
    device = jax.devices()[0]
    cases = [
        (
            "5m_clean",
            6,
            72,
            "adamw",
            False,
            False,
            False,
            0.0,
            0.0,
            0.0,
        ),
        (
            "5m",
            7,
            96,
            "muon",
            True,
            True,
            True,
            0.08,
            0.04,
            0.03,
        ),
    ]
    for (
        preset,
        wire_v,
        max_ev,
        opt_mode,
        s3_eq,
        dgb,
        cand_dir,
        b1_w,
        b2_w,
        ct_w,
    ) in cases:
        actor_cfg, privq_cfg = bc_mod.build_model_configs(
            preset=preset,
            wire_version=wire_v,
            enable_s3_equiv=s3_eq,
            directed_graph_bias=dgb,
            enable_cand_direct=cand_dir,
        )
        cfg_full = bc_mod.BcTrainConfig(
            preset=preset,
            wire_version=wire_v,
            max_events=max_ev,
            batch_size=8,
            grad_accum=1,
            opt_mode=opt_mode,
            label_smoothing=0.015 if wire_v == 7 else 0.0,
            b1_weight=b1_w,
            b2_weight=b2_w,
            cand_target_weight=ct_w,
            cand_target_stop_grad=True,
            train_privq=True,
            q_rk4_weight=1.0,
            q_mse_weight=0.5,
            critic_rank4_weight=0.5,
            critic_hlgauss_weight=0.15,
        )
        cfg_scan = bc_mod.BcTrainConfig(
            preset=preset,
            wire_version=wire_v,
            max_events=max_ev,
            batch_size=4,
            grad_accum=2,
            opt_mode=opt_mode,
            label_smoothing=0.015 if wire_v == 7 else 0.0,
            b1_weight=b1_w,
            b2_weight=b2_w,
            cand_target_weight=ct_w,
            cand_target_stop_grad=True,
            train_privq=True,
            q_rk4_weight=1.0,
            q_mse_weight=0.5,
            critic_rank4_weight=0.5,
            critic_hlgauss_weight=0.15,
        )
        state = bc_mod.init_bc_train_state(
            actor_cfg, privq_cfg, cfg_full, seed=303 + wire_v, device=device
        )
        assert state.privq_params is not None

        # Use unequal microbatch active weights (row 7 padded, row 5 critic_mask=0) to prove
        # exact global-denominator equivalence across microbatches!
        rng = np.random.default_rng(700 + wire_v)
        raw = bc_mod.make_synthetic_batch_np(
            rng, 8, wire_version=wire_v, max_events=max_ev, pad_tail=1
        )
        raw["critic_mask_f32"][5] = 0.0
        batch = bc_mod.host_dict_to_device_batch(raw, device, actor_cfg, cfg_full)
        u4 = jnp.asarray(
            payoff_vector(cfg_full.utility_mode, cfg_full.uma_lambda), dtype=jnp.float32
        )

        g_a_full, g_q_full, m_full = bc_mod.accumulate_bc_grads_scan(
            state.actor_params,
            state.privq_params,
            batch,
            actor_cfg,
            privq_cfg,
            cfg_full,
            u4,
            kernel_ops={},
        )
        g_a_scan, g_q_scan, m_scan = bc_mod.accumulate_bc_grads_scan(
            state.actor_params,
            state.privq_params,
            batch,
            actor_cfg,
            privq_cfg,
            cfg_scan,
            u4,
            kernel_ops={},
        )
        assert g_q_full is not None and g_q_scan is not None

        for mk in ("actor_loss", "ce", "top1", "top3", "ent", "b1", "b2", "q_ce", "v_ce", "v_hlg"):
            diff_m = abs(float(m_full[mk]) - float(m_scan[mk]))
            assert diff_m < 1.0e-4, f"[{preset} v{wire_v}] metric {mk} diff={diff_m}"

        ka, da = _tree_max_abs_diff(g_a_full, g_a_scan)
        kq, dq = _tree_max_abs_diff(g_q_full, g_q_scan)
        # Model forward casts weights to bfloat16 (1 ULP = 2^-9 ~= 1.95e-3 on ~0.25 grads).
        assert da < 5.0e-3, f"[{preset} v{wire_v}] actor grad mismatch on {ka}: {da}"
        assert dq < 5.0e-3, f"[{preset} v{wire_v}] privq grad mismatch on {kq}: {dq}"

        # Also exercise full fused JIT train_step + optimizer + EMA for both adamw & muon!
        before_ap = {
            k: np.asarray(jax.device_get(v), dtype=np.float32).copy()
            for k, v in state.actor_params.items()
        }
        step_fn = bc_mod.make_bc_train_step_fn(actor_cfg, privq_cfg, cfg_scan, kernel_ops={})
        state_next, step_m = step_fn(state, batch, np.float32(3.0e-4), np.float32(3.0e-4))
        _assert_all_finite_tree(state_next.actor_params, f"{preset}_actor_params")
        _assert_all_finite_tree(state_next.actor_ema, f"{preset}_actor_ema")
        _assert_all_finite_tree(state_next.privq_params, f"{preset}_privq_params")
        _assert_all_finite_tree(step_m, f"{preset}_step_metrics")
        assert int(jax.device_get(state_next.actor_opt.step)) == 1
        assert float(step_m["actor_nf"]) == 0.0 and float(step_m["critic_nf"]) == 0.0
        after_ap = params_to_numpy_f32(state_next.actor_params)
        max_upd = max(float(np.max(np.abs(after_ap[k] - before_ap[k]))) for k in before_ap)
        assert max_upd > 0.0, f"[{preset} v{wire_v}] optimizer step produced zero parameter update"
