from __future__ import annotations

try:
    from _v74_looped_vmem_parity_common import (
        SEQ_LEN,
        WIRE_VERSION_V73,
        StackedBackboneStage01Weights,
        StackedRolloutWeights,
        V72ModelConfig,
        _backbone_from_res0_looped_ref,
        _backbone_s01_keys,
        _f32,
        _make_nontrivial_looped_params,
        _make_v73_batch,
        _make_v74_cfg,
        _max_abs,
        _rel,
        attnres_source_slots,
        attnres_stage_base_slots,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        build_edge_type_39x39_directed,
        count_params,
        infer_model_cfg_from_ckpt,
        init_model_params,
        jax,
        jnp,
        make_backbone_vert_train_op,
        make_rollout_mega_6l_op,
        np,
        pack_rollout_weights,
        replace,
        rollout_mega_6l_prestacked,
        stack_backbone_weights_stage01,
        supports_vertical_vmem_backbone,
        unstack_backbone_dweights_stage01,
    )
except ModuleNotFoundError:
    from tests._v74_looped_vmem_parity_common import (
        SEQ_LEN,
        WIRE_VERSION_V73,
        StackedBackboneStage01Weights,
        StackedRolloutWeights,
        V72ModelConfig,
        _backbone_from_res0_looped_ref,
        _backbone_s01_keys,
        _f32,
        _make_nontrivial_looped_params,
        _make_v73_batch,
        _make_v74_cfg,
        _max_abs,
        _rel,
        attnres_source_slots,
        attnres_stage_base_slots,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        build_edge_type_39x39_directed,
        count_params,
        infer_model_cfg_from_ckpt,
        init_model_params,
        jax,
        jnp,
        make_backbone_vert_train_op,
        make_rollout_mega_6l_op,
        np,
        pack_rollout_weights,
        replace,
        rollout_mega_6l_prestacked,
        stack_backbone_weights_stage01,
        supports_vertical_vmem_backbone,
        unstack_backbone_dweights_stage01,
    )


def test_pinned_prelude_loopres_slots_and_presets() -> None:
    """Verify LoopRes pinned-prelude slots, exact param counts, eligibility gate & ckpt infer."""
    # Exact stage base slots for max_sources=4 with pin_prelude=True
    assert attnres_stage_base_slots(0, 4, pin_prelude=True) == (0,)
    assert attnres_stage_base_slots(1, 4, pin_prelude=True) == (0, 4)
    assert attnres_stage_base_slots(2, 4, pin_prelude=True) == (0, 4, 8)
    assert attnres_stage_base_slots(3, 4, pin_prelude=True) == (0, 4, 12)
    assert attnres_stage_base_slots(4, 4, pin_prelude=True) == (0, 4, 16)
    assert attnres_stage_base_slots(5, 4, pin_prelude=True) == (0, 4, 20)
    # Unpinned sliding window drops 4 once stage >= 3
    assert attnres_stage_base_slots(3, 4, pin_prelude=False) == (0, 8, 12)

    # Exact FIN slots with max_sources=4, pin_prelude=True
    assert attnres_source_slots(8, 4, max_sources=4, pin_prelude=True) == [0, 4, 8]
    assert attnres_source_slots(12, 6, max_sources=4, pin_prelude=True) == [0, 4, 8, 12]
    assert attnres_source_slots(16, 8, max_sources=4, pin_prelude=True) == [0, 4, 12, 16]
    assert attnres_source_slots(20, 10, max_sources=4, pin_prelude=True) == [0, 4, 16, 20]
    assert attnres_source_slots(24, 12, max_sources=4, pin_prelude=True) == [0, 4, 20, 24]

    # Legacy 5m and 14m (eff_d=6, max_sources=8, pin_prelude=False) remain 100% bit-identical
    expected_legacy_6l = {
        0: [0],
        1: [0, 1],
        2: [0, 2],
        3: [0, 3],
        4: [0, 4],
        5: [0, 4, 5],
        6: [0, 4, 6],
        7: [0, 4, 7],
        8: [0, 4, 8],
        9: [0, 4, 8, 9],
        10: [0, 4, 8, 10],
        11: [0, 4, 8, 11],
        12: [0, 4, 8, 12],
    }
    for sub, exp in expected_legacy_6l.items():
        assert attnres_source_slots(sub, 6) == exp

    # ns <= 4 everywhere across K in (2, 3, 4) for 5m_loop222, w384_loop220, and 5m_d8
    expected_counts = {
        "5m_loop222": 5_538_002,
        "w384_loop220": 8_837_202,
        "5m_d8": 6_979_730,
    }
    for preset, exp_n in expected_counts.items():
        cfg = _make_v74_cfg(preset)
        assert cfg.attnres_max_sources == 4
        assert cfg.pin_prelude_attnres is True
        assert supports_vertical_vmem_backbone(cfg) is True

        params = init_model_params(cfg, seed=7)
        got_n = count_params(params)
        assert got_n == exp_n, f"{preset} param count={got_n}, expected {exp_n}"

        k_list = (2, 3, 4) if cfg.rec_core_len > 0 else (1,)
        for k_val in k_list:
            cfg_k = cfg.with_rec_loops(k_val)
            assert supports_vertical_vmem_backbone(cfg_k) is True
            for sub in range(2 * cfg_k.eff_depth + 1):
                slots = attnres_source_slots(
                    sub,
                    cfg_k.eff_depth,
                    max_sources=cfg_k.attnres_max_sources,
                    pin_prelude=cfg_k.pin_prelude_attnres,
                )
                assert len(slots) <= 4, f"{preset} K={k_val} sub={sub} exceeded ns<=4: {slots}"

        # Verify loop_boundary_stage and untied norm key routing
        if cfg.rec_core_len > 0:
            assert cfg.loop_boundary_stage(0) == 1
            assert cfg.untie_loop_norms is True
            assert cfg.norm_key_for_exec(2, "gamma_pre_attn") == "layers.2.gamma_pre_attn"
            assert cfg.norm_key_for_exec(4, "gamma_pre_attn") == "rec.exec.1.0.gamma_pre_attn"
            assert cfg.norm_key_for_exec(5, "gamma_pre_ffn") == "rec.exec.1.1.gamma_pre_ffn"
            assert cfg.loop_emb_key_for_exec(4) == "rec.loop_emb.1"
            assert cfg.loop_emb_key_for_exec(2) is None
        else:
            assert cfg.loop_boundary_stage(0) is None
            assert cfg.untie_loop_norms is False

        # infer_model_cfg_from_ckpt: metadata["arch"]-first AND shape-inferred roundtrip
        shapes = {k: tuple(int(d) for d in v.shape) for k, v in params.items()}
        for meta in (
            {"arch": preset, "enable_s3_equiv": "true"},
            {"enable_s3_equiv": "true"},
        ):
            rebuilt = infer_model_cfg_from_ckpt(
                params.keys(),
                shapes,
                preset="auto",
                is_priv_qcritic=False,
                metadata=meta,
            )
            assert rebuilt == cfg, (
                f"Roundtrip mismatch for {preset} (meta={meta}): {rebuilt} != {cfg}"
            )

    # Verify illegal configs are rejected by supports_vertical_vmem_backbone
    cfg_18m = V72ModelConfig.from_preset("18m", wire_version=WIRE_VERSION_V73)
    assert supports_vertical_vmem_backbone(cfg_18m) is False
    assert supports_vertical_vmem_backbone(replace(cfg_18m, width=320, heads=5)) is False
    print("[PASS] test_pinned_prelude_loopres_slots_and_presets")


def test_looped_vmem_fwd_bwd_parity_5m_loop222_and_w384_loop220() -> None:
    """Verify full Fwd+Bwd parity (detect_races=True) on 5m_loop222 (4x2L) and w384_loop220 (3x2L)."""
    edge_np = build_edge_type_39x39_directed()
    bvt_op = make_backbone_vert_train_op(edge_np, interpret=True)
    ro_op = make_rollout_mega_6l_op(edge_np, interpret=True)
    rng = np.random.default_rng(7402)

    for preset in ("5m_loop222", "w384_loop220"):
        cfg = _make_v74_cfg(preset)
        params = _make_nontrivial_looped_params(cfg, seed=101 if preset == "5m_loop222" else 202)
        sw = stack_backbone_weights_stage01(params, edge_np, cfg=cfg)
        assert isinstance(sw, StackedBackboneStage01Weights)
        assert sw.loop_emb_t_all is not None
        rsw = pack_rollout_weights(params, cfg, edge_type_39=edge_np)
        assert isinstance(rsw, StackedRolloutWeights)
        assert rsw.loop_emb_t_all is not None

        bb_keys = sorted(_backbone_s01_keys(cfg))
        probe_un = unstack_backbone_dweights_stage01(
            sw, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
        )
        assert set(probe_un) == set(bb_keys), (
            f"{preset} unstack key drift: "
            f"extra={set(probe_un) - set(bb_keys)}, missing={set(bb_keys) - set(probe_un)}"
        )

        # End-to-end backbone_forward consistency check (B=16)
        batch16 = _make_v73_batch(16, seed=303)
        y_e2e_xla = backbone_forward(
            params,
            cfg,
            batch16["tok_pub"],
            batch16["events"],
            batch16["event_lens"],
            tokens_ext_bf16=batch16["tok_ext"],
            kernel_ops={},
        )
        y_e2e_bvt = backbone_forward(
            params,
            cfg,
            batch16["tok_pub"],
            batch16["events"],
            batch16["event_lens"],
            tokens_ext_bf16=batch16["tok_ext"],
            kernel_ops={"backbone_vert_train": bvt_op},
        )
        y_e2e_ro = backbone_forward(
            params,
            cfg,
            batch16["tok_pub"],
            batch16["events"],
            batch16["event_lens"],
            tokens_ext_bf16=batch16["tok_ext"],
            kernel_ops={"rollout_mega_6l": ro_op},
        )
        # Under CPU Pallas interpret=True, XLA:CPU multi-output reduction fusion for BVT's lse_out
        # can differ by 1 FP32 ULP in softmax max/scale vs rollout (same on HEAD), flipping <=1 BF16 ULP.
        assert _rel(y_e2e_ro, y_e2e_bvt) < 8.0e-3, (
            f"{preset} e2e rollout != bvt: rel={_rel(y_e2e_ro, y_e2e_bvt):.4e} "
            f"max_abs={_max_abs(y_e2e_ro, y_e2e_bvt):.4e}"
        )
        assert _rel(y_e2e_xla, y_e2e_bvt) < 1.5e-2, (
            f"{preset} e2e backbone_forward rel={_rel(y_e2e_xla, y_e2e_bvt)}"
        )

        # Direct r0 Fwd + full Bwd (including B=20 non-multiple-of-3 padding!)
        for B in (16, 20):
            r0 = jnp.asarray(
                rng.normal(0.0, 0.4, (B, SEQ_LEN, cfg.width)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            dy = jnp.asarray(
                rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg.width)).astype(np.float32),
                dtype=jnp.bfloat16,
            )

            y_ref = _backbone_from_res0_looped_ref(params, cfg, r0, edge_np)
            assert isinstance(y_ref, jax.Array)
            y_ro = rollout_mega_6l_prestacked(rsw, r0, cfg, edge_np, op=ro_op)
            y_bvt = backbone_vert_train_prestacked(sw, cfg, r0, edge_np, op=bvt_op)
            assert _rel(y_ro, y_bvt) < 8.0e-3, (
                f"{preset} B={B}: rollout_mega_6l_prestacked != backbone_vert_train_prestacked "
                f"rel={_rel(y_ro, y_bvt):.4e} max_abs={_max_abs(y_ro, y_bvt):.4e}"
            )
            f_rel = _rel(y_ref, y_bvt)
            assert f_rel < 1.5e-2, f"{preset} B={B} fwd rel={f_rel}"

            # Flat grad vs hoisted prestacked unstack_dweights bit-exact equality
            gp_flat, dr0_flat = jax.grad(
                lambda p, rr, _dy=dy, _cfg=cfg: jnp.sum(
                    _f32(backbone_vert_train(p, _cfg, rr, edge_np, op=bvt_op)) * _f32(_dy)
                ),
                argnums=(0, 1),
            )(params, r0)
            gsw_pre, dr0_pre = jax.grad(
                lambda s, rr, _dy=dy, _cfg=cfg: jnp.sum(
                    _f32(backbone_vert_train_prestacked(s, _cfg, rr, edge_np, op=bvt_op))
                    * _f32(_dy)
                ),
                argnums=(0, 1),
            )(sw, r0)
            gp_un = unstack_backbone_dweights_stage01(
                gsw_pre, edge_np, n_edges=cfg.graph_edge_types, cfg=cfg
            )
            assert _max_abs(dr0_flat, dr0_pre) == 0.0, f"{preset} B={B} flat vs prestacked d_res0"
            for k in bb_keys:
                assert _max_abs(gp_flat[k], gp_un[k]) == 0.0, (
                    f"{preset} B={B} flat vs hoisted grad mismatch on {k}"
                )

            # Full backward parity against reference XLA jax.grad on EVERY backbone parameter & d_res0
            gp_ref, dr0_ref = jax.grad(
                lambda p, rr, _dy=dy, _cfg=cfg: jnp.sum(
                    _f32(_backbone_from_res0_looped_ref(p, _cfg, rr, edge_np)) * _f32(_dy)
                ),
                argnums=(0, 1),
            )(params, r0)
            dr0_rel = _rel(dr0_ref, dr0_pre)
            assert dr0_rel < 3.0e-2, f"{preset} B={B} d_res0 rel={dr0_rel}"

            worst_k, worst_rel = "", 0.0
            for k in bb_keys:
                if k == "attnres.q.0":
                    assert float(jnp.max(jnp.abs(_f32(gp_un[k])))) == 0.0
                    continue
                rl = _rel(gp_ref[k], gp_un[k])
                if rl > worst_rel:
                    worst_rel, worst_k = rl, k
                assert rl < 4.0e-2, f"{preset} B={B} grad mismatch on {k}: rel={rl:.4e}"

            assert float(jnp.linalg.norm(_f32(gp_un["rec.loop_emb.1"]))) > 1.0e-5
            assert float(jnp.linalg.norm(_f32(gp_un["rec.exec.1.0.gamma_pre_attn"]))) > 1.0e-5
            print(
                f"[PASS] {preset} B={B:2d}: fwd_rel={f_rel:.2e}, d_res0_rel={dr0_rel:.2e}, "
                f"worst_dW={worst_k}:{worst_rel:.2e} ({len(bb_keys)} keys bit-exact flat==hoisted)"
            )
