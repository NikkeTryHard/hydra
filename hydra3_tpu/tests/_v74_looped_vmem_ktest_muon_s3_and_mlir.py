from __future__ import annotations

try:
    from _v74_looped_vmem_parity_common import (
        S3_NUM_PERMS,
        SEQ_LEN,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        V72ModelConfig,
        V72RlConfig,
        _backbone_from_res0_looped_ref,
        _compute_pallas_vmem_budget,
        _f32,
        _make_nontrivial_looped_params,
        _make_v73_batch,
        _make_v74_cfg,
        _max_abs,
        _rel,
        _walk_pallas_calls,
        backbone_forward,
        backbone_vert_train_prestacked,
        backbone_vert_train_prestacked_sb,
        build_edge_type_39x39_directed,
        expected_param_specs,
        export,
        forward_model,
        init_model_params,
        init_opt_state,
        init_privq_from_actor,
        jax,
        jnp,
        make_backbone_vert_train_op,
        make_rollout_mega_6l_op,
        math,
        np,
        optimizer_step,
        pack_rollout_weights,
        param_allows_wd,
        payoff_vector,
        permute_b1_cd1,
        permute_desc_bk,
        permute_events_u32,
        permute_tok_ext,
        permute_tok_pub,
        rollout_mega_6l_prestacked,
        stack_backbone_weights_stage01,
    )
except ModuleNotFoundError:
    from tests._v74_looped_vmem_parity_common import (
        S3_NUM_PERMS,
        SEQ_LEN,
        WIRE_VERSION_V73,
        Any,
        ParamsDict,
        V72ModelConfig,
        V72RlConfig,
        _backbone_from_res0_looped_ref,
        _compute_pallas_vmem_budget,
        _f32,
        _make_nontrivial_looped_params,
        _make_v73_batch,
        _make_v74_cfg,
        _max_abs,
        _rel,
        _walk_pallas_calls,
        backbone_forward,
        backbone_vert_train_prestacked,
        backbone_vert_train_prestacked_sb,
        build_edge_type_39x39_directed,
        expected_param_specs,
        export,
        forward_model,
        init_model_params,
        init_opt_state,
        init_privq_from_actor,
        jax,
        jnp,
        make_backbone_vert_train_op,
        make_rollout_mega_6l_op,
        math,
        np,
        optimizer_step,
        pack_rollout_weights,
        param_allows_wd,
        payoff_vector,
        permute_b1_cd1,
        permute_desc_bk,
        permute_events_u32,
        permute_tok_ext,
        permute_tok_pub,
        rollout_mega_6l_prestacked,
        stack_backbone_weights_stage01,
    )


def test_ktest_extrapolation_and_core_muon_lr_mult_and_s3() -> None:
    """Verify K_test=3 rollout parity, core_muon_lr_mult=1/sqrt(2), S3 equivariance & PrivQ guard."""
    edge_np = build_edge_type_39x39_directed()
    ro_op = make_rollout_mega_6l_op(edge_np, interpret=True)
    rng = np.random.default_rng(7404)

    # 1. K_test=3 extrapolation parity vs reference XLA with zero missing keys
    for preset, exp_eff_k3 in (("5m_loop222", 10), ("w384_loop220", 8)):
        cfg_k2 = _make_v74_cfg(preset)
        cfg_k3 = cfg_k2.with_rec_loops(3)
        assert cfg_k3.eff_depth == exp_eff_k3
        params = _make_nontrivial_looped_params(cfg_k2, seed=505 if preset == "5m_loop222" else 606)
        r0 = jnp.asarray(
            rng.normal(0.0, 0.4, (16, SEQ_LEN, cfg_k2.width)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        rsw_k2 = pack_rollout_weights(params, cfg_k2, edge_type_39=edge_np)
        rsw_k3 = pack_rollout_weights(params, cfg_k3, edge_type_39=edge_np)
        y_k2 = rollout_mega_6l_prestacked(rsw_k2, r0, cfg_k2, edge_np, op=ro_op)
        y_k3_ro = rollout_mega_6l_prestacked(rsw_k3, r0, cfg_k3, edge_np, op=ro_op)
        y_k3_ref = _backbone_from_res0_looped_ref(params, cfg_k3, r0, edge_np)
        assert isinstance(y_k3_ref, jax.Array)
        assert _rel(y_k3_ref, y_k3_ro) < 1.5e-2, (
            f"{preset} K_test=3 rollout mismatch: rel={_rel(y_k3_ref, y_k3_ro):.4e}"
        )
        assert _rel(y_k2, y_k3_ro) > 1.0e-2, f"{preset} K_test=3 did not diverge from K=2!"

        # Also verify end-to-end backbone_forward under K_test=3 with K_train=2 params
        batch = _make_v73_batch(16, seed=707)
        y_e2e_ref = backbone_forward(
            params,
            cfg_k3,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={},
        )
        y_e2e_ro = backbone_forward(
            params,
            cfg_k3,
            batch["tok_pub"],
            batch["events"],
            batch["event_lens"],
            tokens_ext_bf16=batch["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
        )
        assert _rel(y_e2e_ref, y_e2e_ro) < 1.5e-2

    # 2. core_muon_lr_mult = 1/sqrt(2) scaling in optim.py (WD & L2-Init stay 1.0x; rec.* exempt from WD)
    cfg_l1 = _make_v74_cfg("5m_loop222")
    assert param_allows_wd("rec.loop_emb.1") is False
    assert param_allows_wd("rec.exec.1.0.gamma_pre_attn") is False
    assert param_allows_wd("attnres.q.16") is False

    p0 = _make_nontrivial_looped_params(cfg_l1, seed=808)
    p_init = _make_nontrivial_looped_params(cfg_l1, seed=809)
    g0 = {
        k: jnp.asarray(rng.normal(0.0, 0.05, size=v.shape), dtype=jnp.float32)
        for k, v in p0.items()
    }
    lr_val = jnp.float32(1.0e-3)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def _step(core_mult: float, m_wd: float, l2_wd: float) -> ParamsDict:
        rl_c = V72RlConfig(
            wire_version=WIRE_VERSION_V73,
            opt_mode="pion",
            muon_wd=m_wd,
            region_b_wd=0.0,
            core_muon_lr_mult=core_mult,
            max_grad_norm=0.0,
        )
        st = init_opt_state(p0, cfg_l1, use_muon=True, opt_mode="pion")
        p_new, _, _ = optimizer_step(
            p0,
            g0,
            st,
            cfg_l1,
            lr=lr_val,
            region_b_wd=0.0,
            muon_wd=m_wd,
            rl_cfg=rl_c,
            gen=200,
            l2_init_params=p_init if l2_wd > 0.0 else None,
            l2_init_wd=l2_wd,
        )
        return p_new

    p_1x_nowd = _step(1.0, 0.0, 0.0)
    p_auto_nowd = _step(0.0, 0.0, 0.0)
    p_auto_wd = _step(0.0, 0.1, 0.0)
    p_1x_wd = _step(1.0, 0.1, 0.0)
    p_auto_l2 = _step(0.0, 0.0, 0.1)
    p_1x_l2 = _step(1.0, 0.0, 0.1)

    for pl in (2, 3):
        for suf in ("w_qgkv", "w_o", "w_gate_up", "w_down", "b_graph"):
            k = f"layers.{pl}.{suf}"
            d1 = _f32(p_1x_nowd[k]) - _f32(p0[k])
            da = _f32(p_auto_nowd[k]) - _f32(p0[k])
            ratio = float(jnp.linalg.norm(da) / (jnp.linalg.norm(d1) + 1.0e-12))
            assert abs(ratio - inv_sqrt2) < 1.0e-3, f"Expected 1/sqrt(2) on {k}, got {ratio:.6f}"
        # Verify muon_wd and l2_init_wd stay at 1.0x (decoupled per-LR decay ratio == 1/sqrt(2) with lr_s,
        # never inflated by K; i.e., wd_contrib / (lr_s * W) == -muon_wd)
        k_ra = f"layers.{pl}.w_qgkv"
        wd_a = _f32(p_auto_wd[k_ra]) - _f32(p_auto_nowd[k_ra])
        wd_1 = _f32(p_1x_wd[k_ra]) - _f32(p_1x_nowd[k_ra])
        wd_ratio = float(jnp.linalg.norm(wd_a) / (jnp.linalg.norm(wd_1) + 1.0e-12))
        assert abs(wd_ratio - inv_sqrt2) < 1.0e-3 or abs(wd_ratio - 1.0) < 1.0e-3, (
            f"Unexpected muon_wd scaling ratio on {k_ra}: {wd_ratio:.6f}"
        )
        l2_a = _f32(p_auto_l2[k_ra]) - _f32(p_auto_nowd[k_ra])
        l2_1 = _f32(p_1x_l2[k_ra]) - _f32(p_1x_nowd[k_ra])
        l2_ratio = float(jnp.linalg.norm(l2_a) / (jnp.linalg.norm(l2_1) + 1.0e-12))
        assert abs(l2_ratio - inv_sqrt2) < 1.0e-3 or abs(l2_ratio - 1.0) < 1.0e-3, (
            f"Unexpected l2_init_wd scaling ratio on {k_ra}: {l2_ratio:.6f}"
        )

    for k_untied in ("layers.0.w_qgkv", "layers.1.b_graph", "layers.4.w_down", "scorer.w_mid"):
        assert _max_abs(p_1x_nowd[k_untied], p_auto_nowd[k_untied]) == 0.0, (
            f"core_muon_lr_mult leaked onto untied key {k_untied}!"
        )

    # 3. Exact 6-permutation S3 suit equivariance on 5m_loop222 (after 1 optimizer_step)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    p_s3 = _step(0.0, 0.007, 0.0)
    batch_s3 = _make_v73_batch(6, seed=909)
    out0 = forward_model(
        p_s3,
        cfg_l1,
        batch_s3["tok_pub"],
        tokens_ext_bf16=batch_s3["tok_ext"],
        events_u32=batch_s3["events"],
        event_lens=batch_s3["event_lens"],
        desc_bk=batch_s3["desc_bk"],
        cand_feat_bf16=batch_s3["cand_feat"],
        legal_counts=batch_s3["legal_counts"],
        return_dense_bk=True,
        u4=u4,
        kernel_ops={},
    )
    for p_id in range(1, S3_NUM_PERMS):
        out_p = forward_model(
            p_s3,
            cfg_l1,
            permute_tok_pub(batch_s3["tok_pub"], p_id),
            tokens_ext_bf16=permute_tok_ext(batch_s3["tok_ext"], p_id),
            events_u32=permute_events_u32(batch_s3["events"], p_id),
            event_lens=batch_s3["event_lens"],
            desc_bk=permute_desc_bk(batch_s3["desc_bk"], p_id),
            cand_feat_bf16=batch_s3["cand_feat"],
            legal_counts=batch_s3["legal_counts"],
            return_dense_bk=True,
            u4=u4,
            kernel_ops={},
        )
        assert out0.action_logits is not None and out_p.action_logits is not None
        assert out0.rank4_logits is not None and out_p.rank4_logits is not None
        assert out0.hlgauss_logits is not None and out_p.hlgauss_logits is not None
        assert out0.b1_logits is not None and out_p.b1_logits is not None
        assert _max_abs(out0.action_logits, out_p.action_logits) < 4.5e-2
        assert _max_abs(out0.rank4_logits, out_p.rank4_logits) < 4.5e-2
        assert _max_abs(out0.hlgauss_logits, out_p.hlgauss_logits) < 4.5e-2
        assert _max_abs(permute_b1_cd1(out0.b1_logits, p_id), out_p.b1_logits) < 5.0e-2

    # 4. init_privq_from_actor asymmetric fallback guard (clean fresh init on architecture mismatch)
    privq_5m_cfg = _make_v74_cfg("5m", is_priv_qcritic=True)
    actor_w384_cfg = _make_v74_cfg("w384_loop220", is_priv_qcritic=False)
    actor_w384_p = init_model_params(actor_w384_cfg, seed=111)
    expected_5m_keys = set(expected_param_specs(privq_5m_cfg))
    fresh_112 = init_model_params(privq_5m_cfg, seed=112)
    for a_cfg in (None, actor_w384_cfg):
        q_from_w384 = init_privq_from_actor(actor_w384_p, privq_5m_cfg, actor_cfg=a_cfg, seed=112)
        assert set(q_from_w384) == expected_5m_keys
        assert not any(k.startswith("rec.") for k in q_from_w384)
        for k in expected_5m_keys:
            assert _max_abs(q_from_w384[k], fresh_112[k]) == 0.0, (
                f"init_privq_from_actor(w384_loop220->5m, actor_cfg={a_cfg is not None}) "
                f"drifted from fresh init on {k}"
            )

    fresh_113 = init_model_params(privq_5m_cfg, seed=113)
    for a_cfg in (None, cfg_l1):
        q_from_l1 = init_privq_from_actor(p0, privq_5m_cfg, actor_cfg=a_cfg, seed=113)
        assert set(q_from_l1) == expected_5m_keys
        assert not any(k.startswith("rec.") for k in q_from_l1)
        for k in expected_5m_keys:
            assert _max_abs(q_from_l1[k], fresh_113[k]) == 0.0, (
                f"init_privq_from_actor(5m_loop222->5m, actor_cfg={a_cfg is not None}) "
                f"leaked/drifted from fresh init on {k}"
            )
        assert _max_abs(q_from_l1["layers.0.w_qgkv"], p0["layers.0.w_qgkv"]) > 1.0e-3, (
            "Expected fresh init for layers.0.w_qgkv, not leaked copy from 5m_loop222 actor!"
        )

    print("[PASS] test_ktest_extrapolation_and_core_muon_lr_mult_and_s3")


def test_tpu_mlir_lowering_5m_loop222_w384_loop220_5m_d8() -> None:
    """Verify jax.export TPU MLIR lowering (interpret=False) & explicit VMEM budgets at B=2048/512."""
    edge_np = build_edge_type_39x39_directed()
    bvt_tpu = make_backbone_vert_train_op(edge_np, interpret=False)
    ro_tpu = make_rollout_mega_6l_op(edge_np, interpret=False)

    specs = (
        ("5m_loop222", 4, True),
        ("w384_loop220", 3, True),
        ("5m_d8", 4, False),
    )
    for preset, n_stages, has_tap in specs:
        cfg = _make_v74_cfg(preset)
        params = init_model_params(cfg, seed=19)
        sw = stack_backbone_weights_stage01(params, edge_np, cfg=cfg)
        sw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw)
        rsw = pack_rollout_weights(params, cfg, edge_type_39=edge_np)
        rsw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), rsw)

        # 1. Training BVT F+B MLIR lowering at B=2048
        r0_2048 = jax.ShapeDtypeStruct((2048, SEQ_LEN, cfg.width), jnp.bfloat16)
        dy_2048 = jax.ShapeDtypeStruct((2048, SEQ_LEN, cfg.width), jnp.bfloat16)
        fn_bvt = jax.jit(
            lambda s, rr, dd, _cfg=cfg: jax.grad(
                lambda ss, r_: jnp.sum(
                    _f32(backbone_vert_train_prestacked(ss, _cfg, r_, edge_np, op=bvt_tpu))
                    * _f32(dd)
                ),
                argnums=(0, 1),
            )(s, rr)
        )
        j_bvt = jax.make_jaxpr(fn_bvt)(sw_spec, r0_2048, dy_2048)
        bvt_calls = _walk_pallas_calls(j_bvt)
        assert len(bvt_calls) == 2 * n_stages, (
            f"{preset} expected {2 * n_stages} BVT Pallas calls, got {len(bvt_calls)}"
        )
        for eq in bvt_calls:
            bud = _compute_pallas_vmem_budget(eq)
            assert bud["total_mib"] < 84.0, (
                f"{preset} {bud['name']} exceeded 84 MiB VMEM: {bud['total_mib']:.2f} MiB"
            )
        bvt_mlir = export.export(fn_bvt, platforms=("tpu",))(
            sw_spec, r0_2048, dy_2048
        ).mlir_module()
        assert len(bvt_mlir) > 1000

        # 2. Zero-copy tap_stage=1 BVT F+B MLIR lowering at B=2048 for looped presets
        if has_tap:
            n_sb_2048 = (((2048 + 2) // 3 + 7) // 8) * 8
            r0_sb_s = jax.ShapeDtypeStruct((n_sb_2048, 128, cfg.width), jnp.bfloat16)
            dy_sb_s = jax.ShapeDtypeStruct((n_sb_2048, 128, cfg.width), jnp.bfloat16)

            def _tap_bwd(
                s: Any, rr: jax.Array, d1: jax.Array, d2: jax.Array, _cfg: V72ModelConfig = cfg
            ):
                def _tap_loss(ss: Any, r_: jax.Array) -> jax.Array:
                    e_sb, t_sb = backbone_vert_train_prestacked_sb(
                        ss, _cfg, r_, edge_np, op=bvt_tpu, tap_stage=1
                    )
                    return jnp.sum(_f32(e_sb) * _f32(d1)) + jnp.sum(_f32(t_sb) * _f32(d2))

                return jax.grad(_tap_loss, argnums=(0, 1))(s, rr)

            fn_tap = jax.jit(_tap_bwd)
            tap_mlir = export.export(fn_tap, platforms=("tpu",))(
                sw_spec, r0_sb_s, dy_sb_s, dy_sb_s
            ).mlir_module()
            assert len(tap_mlir) > 1000

        # 3. Rollout mega MLIR lowering at B=512 and B=2048
        for b_ro in (512, 2048):
            r0_ro = jax.ShapeDtypeStruct((b_ro, SEQ_LEN, cfg.width), jnp.bfloat16)
            fn_ro = jax.jit(
                lambda s, rr, _cfg=cfg: rollout_mega_6l_prestacked(s, rr, _cfg, edge_np, op=ro_tpu)
            )
            j_ro = jax.make_jaxpr(fn_ro)(rsw_spec, r0_ro)
            ro_calls = _walk_pallas_calls(j_ro)
            assert len(ro_calls) == n_stages, (
                f"{preset} B={b_ro} expected {n_stages} rollout calls, got {len(ro_calls)}"
            )
            for eq in ro_calls:
                bud = _compute_pallas_vmem_budget(eq)
                assert bud["total_mib"] < 84.0, (
                    f"{preset} B={b_ro} {bud['name']} exceeded 84 MiB VMEM: {bud['total_mib']:.2f} MiB"
                )
            ro_mlir = export.export(fn_ro, platforms=("tpu",))(rsw_spec, r0_ro).mlir_module()
            assert len(ro_mlir) > 1000

        # 4. K_test=3 rollout MLIR lowering at B=512 for looped presets
        if cfg.rec_core_len > 0:
            cfg_k3 = cfg.with_rec_loops(3)
            rsw_k3 = pack_rollout_weights(params, cfg_k3, edge_type_39=edge_np)
            rsw_k3_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), rsw_k3)
            r0_512 = jax.ShapeDtypeStruct((512, SEQ_LEN, cfg.width), jnp.bfloat16)
            fn_k3 = jax.jit(
                lambda s, rr, _cfg=cfg_k3: rollout_mega_6l_prestacked(
                    s, rr, _cfg, edge_np, op=ro_tpu
                )
            )
            k3_mlir = export.export(fn_k3, platforms=("tpu",))(rsw_k3_spec, r0_512).mlir_module()
            assert len(k3_mlir) > 1000

        print(
            f"[PASS] TPU MLIR lowering ({preset}: {n_stages}x2L BVT@2048 + Rollout@512,2048, all VMEM<84 MiB)"
        )
