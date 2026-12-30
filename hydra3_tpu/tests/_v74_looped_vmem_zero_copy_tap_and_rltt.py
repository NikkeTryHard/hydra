from __future__ import annotations

try:
    from _v74_looped_vmem_parity_common import (
        SEQ_LEN,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        V72RlConfig,
        _backbone_from_res0_looped_ref,
        _backbone_s01_keys,
        _f32,
        _make_nontrivial_looped_params,
        _make_v73_batch,
        _make_v74_cfg,
        _max_abs,
        _rel,
        actor_minibatch_loss,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        backbone_vert_train_prestacked_sb,
        build_edge_type_39x39_directed,
        jax,
        jnp,
        lax,
        make_backbone_vert_train_op,
        make_kernel_ops,
        make_rollout_mega_6l_op,
        np,
        pack_games_3_3d,
        pack_rollout_weights,
        rollout_mega_6l_prestacked,
        rollout_mega_6l_prestacked_sb,
        stack_backbone_weights_stage01,
        unpack_games_3_3d,
        unstack_backbone_dweights_stage01,
    )
except ModuleNotFoundError:
    from tests._v74_looped_vmem_parity_common import (
        SEQ_LEN,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        V72RlConfig,
        _backbone_from_res0_looped_ref,
        _backbone_s01_keys,
        _f32,
        _make_nontrivial_looped_params,
        _make_v73_batch,
        _make_v74_cfg,
        _max_abs,
        _rel,
        actor_minibatch_loss,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        backbone_vert_train_prestacked_sb,
        build_edge_type_39x39_directed,
        jax,
        jnp,
        lax,
        make_backbone_vert_train_op,
        make_kernel_ops,
        make_rollout_mega_6l_op,
        np,
        pack_games_3_3d,
        pack_rollout_weights,
        rollout_mega_6l_prestacked,
        rollout_mega_6l_prestacked_sb,
        stack_backbone_weights_stage01,
        unpack_games_3_3d,
        unstack_backbone_dweights_stage01,
    )


def test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad() -> None:
    """Verify true with_rec_loops(K-1) enc_tap readout & stop_grad_tap_tail across C=2 and C=0."""
    edge_np = build_edge_type_39x39_directed()
    bvt_op = make_backbone_vert_train_op(edge_np, interpret=True)
    ro_op = make_rollout_mega_6l_op(edge_np, interpret=True)
    tr_ops, _ = make_kernel_ops("tier2", interpret=True, directed_graph_bias=True)
    rng = np.random.default_rng(7403)
    B = 16

    zeros_bk = jnp.zeros((B, 32), dtype=jnp.float32)
    b1_tgt = jnp.zeros((B, 4, 37), dtype=jnp.uint8).at[:, 0, 0].set(1)
    b2_u64 = jnp.zeros((B, 3, 2), dtype=jnp.uint32)
    rk4_tgt = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    hlg_tgt = jnp.linspace(-8000.0, 8000.0, B, dtype=jnp.float32)
    hlg_m = jnp.ones((B,), dtype=jnp.float32)

    def _check_preset(preset: str, seed: int) -> None:
        cfg = _make_v74_cfg(preset)
        cfg_k1 = cfg.with_rec_loops(1)
        cfg_k3 = cfg.with_rec_loops(3)
        assert cfg.loop_boundary_stage(0) == 1
        assert cfg_k3.loop_boundary_stage(1) == 2

        params = _make_nontrivial_looped_params(cfg, seed=seed)
        bb_keys = sorted(_backbone_s01_keys(cfg))
        bb_key_set = set(bb_keys)
        sw = stack_backbone_weights_stage01(params, edge_np, cfg=cfg)
        rsw = pack_rollout_weights(params, cfg, edge_type_39=edge_np)

        r0 = jnp.asarray(
            rng.normal(0.0, 0.4, (B, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )
        r0_sb, n_sb, _ = pack_games_3_3d(r0, align_sb=8)
        dy_enc = jnp.asarray(
            rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )
        dy_tap = jnp.asarray(
            rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg.width)).astype(np.float32), dtype=jnp.bfloat16
        )
        batch = _make_v73_batch(B, seed=404 if preset == "5m_loop222" else 405)

        # 1. End-to-end backbone_forward enc_tap parity across XLA, BVT, Rollout vs with_rec_loops(1)
        enc_k1_e2e_ref = backbone_forward(
            params,
            cfg_k1,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
        )
        enc_k2_e2e_ref = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
        )
        enc_xla, tap_xla = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
            tap_stage=1,
        )
        assert _max_abs(enc_k2_e2e_ref, enc_xla) == 0.0, f"{preset}: XLA enc drift with tap_stage=1"
        assert _max_abs(enc_k1_e2e_ref, tap_xla) == 0.0, (
            f"{preset}: XLA enc_tap != backbone_forward(with_rec_loops(1))"
        )

        enc_bvt_e2e, tap_bvt_e2e = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"backbone_vert_train": bvt_op},
            tap_stage=1,
        )
        enc_ro_e2e, tap_ro_e2e = backbone_forward(
            params,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
            tap_stage=1,
        )
        assert _rel(enc_k2_e2e_ref, enc_bvt_e2e) < 1.5e-2
        assert _rel(enc_k1_e2e_ref, tap_bvt_e2e) < 1.5e-2, (
            f"{preset}: BVT enc_tap vs K=1 rel={_rel(enc_k1_e2e_ref, tap_bvt_e2e):.4e}"
        )
        assert _rel(enc_k1_e2e_ref, tap_ro_e2e) < 1.5e-2, (
            f"{preset}: Rollout enc_tap vs K=1 rel={_rel(enc_k1_e2e_ref, tap_ro_e2e):.4e}"
        )
        assert _rel(tap_bvt_e2e, tap_ro_e2e) < 8.0e-3, (
            f"{preset}: BVT vs Rollout enc_tap rel={_rel(tap_bvt_e2e, tap_ro_e2e):.4e}"
        )

        # Bit-exact flat == hoisted enc_tap parity (with raw backbone keys stripped like trainer/eval)
        hoisted_bvt_p: dict[str, Any] = {k: v for k, v in params.items() if k not in bb_key_set}
        hoisted_bvt_p["_stacked_backbone_w"] = sw
        hoisted_ro_p: dict[str, Any] = {k: v for k, v in params.items() if k not in bb_key_set}
        hoisted_ro_p["_stacked_rollout_w"] = rsw
        enc_bvt_h, tap_bvt_h = backbone_forward(
            hoisted_bvt_p,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"backbone_vert_train": bvt_op},
            tap_stage=1,
        )
        enc_ro_h, tap_ro_h = backbone_forward(
            hoisted_ro_p,
            cfg,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
            tap_stage=1,
        )
        assert _max_abs(enc_bvt_e2e, enc_bvt_h) == 0.0
        assert _max_abs(tap_bvt_e2e, tap_bvt_h) == 0.0, f"{preset}: BVT flat != hoisted enc_tap"
        assert _max_abs(enc_ro_e2e, enc_ro_h) == 0.0
        assert _max_abs(tap_ro_e2e, tap_ro_h) == 0.0, f"{preset}: Rollout flat != hoisted enc_tap"

        # 2. Direct r0_sb parity + K_test=3 tap_stage=2 matching with_rec_loops(2)
        enc_k2_r0_ref = _backbone_from_res0_looped_ref(params, cfg, r0, edge_np)
        enc_k1_r0_ref = _backbone_from_res0_looped_ref(params, cfg_k1, r0, edge_np)
        assert isinstance(enc_k2_r0_ref, jax.Array) and isinstance(enc_k1_r0_ref, jax.Array)

        enc_sb, tap_sb = backbone_vert_train_prestacked_sb(
            sw, cfg, r0_sb, edge_np, op=bvt_op, tap_stage=1
        )
        enc_ro_sb, tap_ro_tuple = rollout_mega_6l_prestacked_sb(
            rsw, r0_sb, cfg, edge_np, op=ro_op, tap_stages=(1,)
        )
        assert len(tap_ro_tuple) == 1
        assert _rel(enc_sb, enc_ro_sb) < 8.0e-3
        assert _rel(tap_sb, tap_ro_tuple[0]) < 8.0e-3
        enc_bvt = unpack_games_3_3d(enc_sb, n_sb, B)
        tap_bvt = unpack_games_3_3d(tap_sb, n_sb, B)
        assert _rel(enc_k2_r0_ref, enc_bvt) < 1.5e-2
        assert _rel(enc_k1_r0_ref, tap_bvt) < 1.5e-2

        rsw_k3 = pack_rollout_weights(params, cfg_k3, edge_type_39=edge_np)
        sw_k3 = stack_backbone_weights_stage01(params, edge_np, cfg=cfg_k3)
        _, tap_k3_xla = backbone_forward(
            params,
            cfg_k3,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
            tap_stage=2,
        )
        assert _max_abs(enc_k2_e2e_ref, tap_k3_xla) == 0.0, (
            f"{preset}: K_test=3 XLA tap_stage=2 != with_rec_loops(2)"
        )
        _, tap_k3_ro_t = rollout_mega_6l_prestacked(
            rsw_k3, r0, cfg_k3, edge_np, op=ro_op, tap_stages=(2,)
        )
        _, tap_k3_bvt = backbone_vert_train_prestacked(
            sw_k3, cfg_k3, r0, edge_np, op=bvt_op, tap_stage=2
        )
        assert _rel(enc_k2_r0_ref, tap_k3_ro_t[0]) < 1.5e-2, (
            f"{preset}: K_test=3 Rollout tap_stage=2 != with_rec_loops(2)"
        )
        assert _rel(enc_k2_r0_ref, tap_k3_bvt) < 1.5e-2, (
            f"{preset}: K_test=3 BVT tap_stage=2 != with_rec_loops(2)"
        )
        assert _rel(tap_k3_bvt, tap_k3_ro_t[0]) < 8.0e-3

        # 3. Joint F+B gradient parity with stop_grad_tap_tail=True & bit-exact flat == hoisted grads
        coda_phys = set(range(cfg.rec_core_start + cfg.rec_core_len, cfg.depth))
        coda_start_exec = cfg.rec_core_start + cfg.rec_loops * cfg.rec_core_len
        tail_q_keys = {f"attnres.q.{s}" for s in range(2 * coda_start_exec, 2 * cfg.eff_depth + 1)}

        def _sg_tail_params(p: ParamsDict) -> ParamsDict:
            return {
                k: (
                    lax.stop_gradient(v)
                    if (
                        any(k.startswith(f"layers.{pl}.") for pl in coda_phys)
                        or (k in tail_q_keys)
                        or k == "final_norm.gamma"
                    )
                    else v
                )
                for k, v in p.items()
            }

        def _ref_joint(p: ParamsDict, rr: jax.Array) -> jax.Array:
            e_r = _backbone_from_res0_looped_ref(p, cfg, rr, edge_np)
            t_r = _backbone_from_res0_looped_ref(_sg_tail_params(p), cfg_k1, rr, edge_np)
            assert isinstance(e_r, jax.Array) and isinstance(t_r, jax.Array)
            return jnp.sum(_f32(e_r) * _f32(dy_enc)) + jnp.sum(_f32(t_r) * _f32(dy_tap))

        def _bvt_joint_flat(p: ParamsDict, rr: jax.Array) -> jax.Array:
            e_u, t_u = backbone_vert_train(
                p, cfg, rr, edge_np, op=bvt_op, tap_stage=1, stop_grad_tap_tail=True
            )
            return jnp.sum(_f32(e_u) * _f32(dy_enc)) + jnp.sum(_f32(t_u) * _f32(dy_tap))

        def _bvt_joint_pre(s: Any, rr: jax.Array) -> jax.Array:
            e_u, t_u = backbone_vert_train_prestacked(
                s, cfg, rr, edge_np, op=bvt_op, tap_stage=1, stop_grad_tap_tail=True
            )
            return jnp.sum(_f32(e_u) * _f32(dy_enc)) + jnp.sum(_f32(t_u) * _f32(dy_tap))

        gp_ref, dr0_ref = jax.grad(_ref_joint, argnums=(0, 1))(params, r0)
        gp_flat, dr0_flat = jax.grad(_bvt_joint_flat, argnums=(0, 1))(params, r0)
        gsw_pre, dr0_pre = jax.grad(_bvt_joint_pre, argnums=(0, 1))(sw, r0)
        gp_pre = unstack_backbone_dweights_stage01(
            gsw_pre, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
        )

        assert _max_abs(dr0_flat, dr0_pre) == 0.0, f"{preset}: tap joint flat != hoisted d_res0"
        for k in bb_keys:
            assert _max_abs(gp_flat[k], gp_pre[k]) == 0.0, (
                f"{preset}: tap joint flat != hoisted grad on {k}"
            )
        assert _rel(dr0_ref, dr0_pre) < 3.0e-2, (
            f"{preset}: joint d_res0 rel={_rel(dr0_ref, dr0_pre)}"
        )
        for k in bb_keys:
            if k == "attnres.q.0":
                assert float(jnp.max(jnp.abs(_f32(gp_pre[k])))) == 0.0
                continue
            rl = _rel(gp_ref[k], gp_pre[k])
            assert rl < 4.0e-2, f"{preset}: tap_stage=1 joint grad mismatch on {k}: rel={rl:.4e}"

        # Pure tap-only loss (stop_grad_tap_tail=True): exact 0.0 on Coda/Loop1/tail-q/final_norm,
        # non-zero & matching reference oracle on Prelude/Loop0 layers.{0..3}.* and attnres.q.{1..7}
        def _ref_tap_only(p: ParamsDict, rr: jax.Array) -> jax.Array:
            t_r = _backbone_from_res0_looped_ref(_sg_tail_params(p), cfg_k1, rr, edge_np)
            assert isinstance(t_r, jax.Array)
            return jnp.sum(_f32(t_r) * _f32(dy_tap))

        def _bvt_tap_only(s: Any, rr: jax.Array) -> jax.Array:
            sb_in, ns, b_sz = pack_games_3_3d(rr, align_sb=8)
            _, t_sb = backbone_vert_train_prestacked_sb(
                s, cfg, sb_in, edge_np, op=bvt_op, tap_stage=1, stop_grad_tap_tail=True
            )
            return jnp.sum(_f32(unpack_games_3_3d(t_sb, ns, b_sz)) * _f32(dy_tap))

        gp_tap_ref, dr0_tap_ref = jax.grad(_ref_tap_only, argnums=(0, 1))(params, r0)
        gsw_tap, dr0_tap = jax.grad(_bvt_tap_only, argnums=(0, 1))(sw, r0)
        g_tap_only = unstack_backbone_dweights_stage01(
            gsw_tap, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
        )
        assert _rel(dr0_tap_ref, dr0_tap) < 3.0e-2

        zero_keys = [
            "final_norm.gamma",
            "rec.loop_emb.1",
            *(k for k in bb_keys if k.startswith("rec.exec.1.")),
            *(k for k in bb_keys if any(k.startswith(f"layers.{pl}.") for pl in coda_phys)),
            *(f"attnres.q.{s}" for s in range(8, 2 * cfg.eff_depth + 1)),
        ]
        for k_zero in zero_keys:
            assert float(jnp.max(jnp.abs(_f32(g_tap_only[k_zero])))) == 0.0, (
                f"{preset}: expected exact 0.0 tap-only grad on {k_zero}"
            )
        nz_keys = [
            *(k for k in bb_keys if any(k.startswith(f"layers.{pl}.") for pl in range(4))),
            *(f"attnres.q.{s}" for s in range(1, 8)),
        ]
        for k_nz in nz_keys:
            assert float(jnp.linalg.norm(_f32(g_tap_only[k_nz]))) > 1.0e-5, (
                f"{preset}: expected non-zero tap-only grad on {k_nz}"
            )
            rl = _rel(gp_tap_ref[k_nz], g_tap_only[k_nz])
            assert rl < 4.0e-2, f"{preset}: tap-only grad mismatch on {k_nz}: rel={rl:.4e}"

        # 4. Part B: RLTT intermediate self-distillation stop_gradient isolation in actor_minibatch_loss
        for label, ops in (("xla", {}), ("tier2", tr_ops)):
            rl_off = V72RlConfig(
                wire_version=WIRE_VERSION_V73,
                skip_actor_value_head=True,
                loop_kd_weight=0.0,
            )
            rl_on = V72RlConfig(
                wire_version=WIRE_VERSION_V73,
                skip_actor_value_head=True,
                loop_kd_weight=0.25,
            )

            def _run_loss(p: ParamsDict, rcfg: V72RlConfig, _ops: dict[str, Any] = ops):
                return actor_minibatch_loss(
                    p,
                    cfg,
                    rcfg,
                    tokens_bf16=batch["tok_pub"],
                    tokens_ext_bf16=batch["tok_ext"],
                    events_u32=batch["events"],
                    event_lens=batch["event_lens"],
                    desc_bk=batch["desc_bk"],
                    cand_feat_bf16=batch["cand_feat"],
                    legal_counts=batch["legal_counts"],
                    chosen_flat=jnp.zeros((B,), dtype=jnp.int32),
                    chosen_local=jnp.zeros((B,), dtype=jnp.int32),
                    old_logp=zeros_bk,
                    ema_logp=zeros_bk,
                    q_priv=zeros_bk,
                    adv_td=jnp.ones((B,), dtype=jnp.float32) * 0.1,
                    hero_mask=jnp.ones((B,), dtype=jnp.bool_),
                    b1_target_u8=b1_tgt,
                    b2_wait_u64=b2_u64,
                    b2_danger_u64=b2_u64,
                    rank4_soft_tgt=rk4_tgt,
                    hlgauss_tgt=hlg_tgt,
                    hlgauss_mask=hlg_m,
                    alpha_q=jnp.float32(0.5),
                    ent_scale=jnp.float32(0.0),
                    skip_actor_value_head=True,
                    kernel_ops=_ops,
                )

            (_, _), g_off = jax.value_and_grad(_run_loss, has_aux=True)(params, rl_off)
            (l_on, aux_on), g_on = jax.value_and_grad(_run_loss, has_aux=True)(params, rl_on)
            assert bool(jnp.isfinite(l_on))
            assert "rltt_kl_k1_k2" in aux_on and float(aux_on["rltt_kl_k1_k2"]) > 0.0
            assert "rltt_early_exit_1e3" in aux_on and bool(
                jnp.isfinite(aux_on["rltt_early_exit_1e3"])
            )

            g_diff = {k: _f32(g_on[k]) - _f32(g_off[k]) for k in params}
            rltt_zero_keys = [
                *zero_keys,
                *(k for k in params if k.startswith("scorer.")),
            ]
            for k_zero in rltt_zero_keys:
                assert float(jnp.max(jnp.abs(g_diff[k_zero]))) == 0.0, (
                    f"[{preset}:{label}] RLTT leaked gradient into {k_zero}!"
                )
            for k_up in ("layers.0.w_qgkv", "layers.1.w_o", "layers.2.w_qgkv", "layers.3.w_down"):
                assert float(jnp.linalg.norm(g_diff[k_up])) > 1.0e-6, (
                    f"[{preset}:{label}] RLTT produced zero gradient on {k_up}!"
                )
            for s in range(1, 8):
                assert float(jnp.linalg.norm(g_diff[f"attnres.q.{s}"])) > 1.0e-6, (
                    f"[{preset}:{label}] RLTT produced zero gradient on attnres.q.{s}!"
                )
        print(f"[PASS] tap_stage=1 enc_tap + K_test=3 tap_stage=2 + RLTT isolation ({preset})")

    for preset_name, preset_seed in (("5m_loop222", 313), ("w384_loop220", 314)):
        _check_preset(preset_name, preset_seed)
    print("[PASS] test_looped_vmem_zero_copy_tap_stage_and_rltt_stop_grad")
