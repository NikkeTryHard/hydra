from __future__ import annotations

try:
    from _mini_v73_vmem_common import (
        MAX_EVENTS_V72,
        PUBLIC_WIRE_WIDTH,
        READOUT_MODE_PER_TILE,
        SEQ_LEN,
        WIRE_VERSION_V72,
        Any,
        ParamsDict,
        V72ModelConfig,
        _backbone_s01_keys,
        _grad_cos_rel,
        _make_nontrivial_params,
        _make_synthetic_v6_batch,
        _max_abs,
        count_params,
        eval_infer_params_to_dict,
        expected_param_specs,
        export,
        forward_model,
        infer_preset_from_ckpt,
        init_model_params,
        jax,
        jax_mesh,
        jnp,
        make_kernel_ops,
        np,
        pack_eval_infer_params,
        pack_rollout_infer_params,
        payoff_vector,
        rollout_infer_params_to_dict,
        supports_vertical_vmem_backbone,
    )
except ModuleNotFoundError:
    from tests._mini_v73_vmem_common import (
        MAX_EVENTS_V72,
        PUBLIC_WIRE_WIDTH,
        READOUT_MODE_PER_TILE,
        SEQ_LEN,
        WIRE_VERSION_V72,
        Any,
        ParamsDict,
        V72ModelConfig,
        _backbone_s01_keys,
        _grad_cos_rel,
        _make_nontrivial_params,
        _make_synthetic_v6_batch,
        _max_abs,
        count_params,
        eval_infer_params_to_dict,
        expected_param_specs,
        export,
        forward_model,
        infer_preset_from_ckpt,
        init_model_params,
        jax,
        jax_mesh,
        jnp,
        make_kernel_ops,
        np,
        pack_eval_infer_params,
        pack_rollout_infer_params,
        payoff_vector,
        rollout_infer_params_to_dict,
        supports_vertical_vmem_backbone,
    )


def test_fast12m_v6_clean_scaling_arm_parity_and_mlir() -> None:
    """Verify fast12m (6Lx384x1024, H=6, hd=64, AR=False, wire_v6) params, TPU v6e MLIR & parity."""
    # 1. Exact analytical parameter counts & vertical-VMEM contract (edit_scorer + per_tile)
    cfg_edit = V72ModelConfig.from_preset("fast12m", wire_version=WIRE_VERSION_V72)
    assert (
        cfg_edit.width == 384
        and cfg_edit.depth == 6
        and cfg_edit.heads == 6
        and cfg_edit.head_dim == 64
        and cfg_edit.ff_dim == 1024
        and (not cfg_edit.enable_attn_res)
        and cfg_edit.enable_event_gru
        and cfg_edit.wire_version == WIRE_VERSION_V72
        and cfg_edit.max_events == MAX_EVENTS_V72
    )
    assert supports_vertical_vmem_backbone(cfg_edit), (
        "fast12m (v6 edit_scorer) must support vertical VMEM backbone"
    )
    specs_edit = expected_param_specs(cfg_edit)
    n_edit = int(sum(int(np.prod(s)) for s in specs_edit.values()))
    assert n_edit == 13_684_226, f"fast12m v6 edit_scorer param count {n_edit} != 13684226"
    assert infer_preset_from_ckpt(specs_edit.keys(), specs_edit) == "fast12m"
    assert not any(k.startswith("attnres.q.") for k in specs_edit)
    bb_keys_edit = _backbone_s01_keys(cfg_edit)
    assert len(bb_keys_edit) == cfg_edit.depth * 9 + 1 and set(bb_keys_edit).issubset(specs_edit)

    cfg_pt = V72ModelConfig.from_preset(
        "fast12m", wire_version=WIRE_VERSION_V72, readout_mode=READOUT_MODE_PER_TILE
    )
    assert cfg_pt.uses_per_tile_readout
    assert supports_vertical_vmem_backbone(cfg_pt), (
        "fast12m (v6 per_tile) must support vertical VMEM backbone"
    )
    specs_pt = expected_param_specs(cfg_pt)
    n_pt = int(sum(int(np.prod(s)) for s in specs_pt.values()))
    assert n_pt == 12_941_977, f"fast12m v6 per_tile param count {n_pt} != 12941977"
    assert infer_preset_from_ckpt(specs_pt.keys(), specs_pt) == "fast12m"

    cfg_privq = V72ModelConfig.from_preset(
        "fast12m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V72
    )
    assert supports_vertical_vmem_backbone(cfg_privq)
    specs_privq = expected_param_specs(cfg_privq)
    assert infer_preset_from_ckpt(specs_privq.keys(), specs_privq) == "fast12m"

    params_edit = _make_nontrivial_params(cfg_edit, seed=1206)
    assert count_params(params_edit) == 13_684_226
    params_pt = init_model_params(cfg_pt, seed=1207, zero_init_v73=False)
    assert count_params(params_pt) == 12_941_977
    for cfg_arm, p_arm in ((cfg_edit, params_edit), (cfg_pt, params_pt)):
        ev_inf = pack_eval_infer_params(p_arm, cfg_arm, None)
        assert ev_inf.event_gru is not None
        assert "attnres.q.0" not in eval_infer_params_to_dict(ev_inf)
        ro_inf = pack_rollout_infer_params(p_arm, cfg_arm, None)
        assert ro_inf.event_gru is not None
        assert "attnres.q.0" not in rollout_infer_params_to_dict(ro_inf)

    # 2. Tier-2 TPU v6e (TPU v6 lite) MLIR lowering export at B=2048 train F+B AND B=512 rollout
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    tr_ops_tpu, ro_ops_tpu = make_kernel_ops("tier2", interpret=False)
    mega_tpu = ro_ops_tpu["rollout_mega_6l"]

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    tok_2048 = _s((2048, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ev_2048 = _s((2048, MAX_EVENTS_V72), jnp.uint32)
    el_2048 = _s((2048,), jnp.int32)
    dbk_2048 = _s((2048, 32, 16), jnp.int8)
    lc_2048 = _s((2048,), jnp.int32)
    u4_s = _s((4,), jnp.float32)

    tok_512 = _s((512, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ev_512 = _s((512, MAX_EVENTS_V72), jnp.uint32)
    el_512 = _s((512,), jnp.int32)
    dbk_512 = _s((512, 32, 16), jnp.int8)
    lc_512 = _s((512,), jnp.int32)

    for arm_tag, cfg_arm, specs_arm in (
        ("edit_scorer", cfg_edit, specs_edit),
        ("per_tile", cfg_pt, specs_pt),
    ):
        p_arm_s = {k: _s(sh, jnp.float32) for k, sh in specs_arm.items()}
        sw_ro_arm = jax.eval_shape(
            lambda p, _c=cfg_arm: mega_tpu.pack_weights(p, _c),
            p_arm_s,
        )
        p_ro_s = {**p_arm_s, "_stacked_rollout_w": _tsds(sw_ro_arm)}

        def _train_fb_2048(
            p: ParamsDict,
            tok: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            dbk: jax.Array,
            lc: jax.Array,
            u4_a: jax.Array,
            _cfg: V72ModelConfig = cfg_arm,
        ) -> ParamsDict:
            def _loss(pp: ParamsDict) -> jax.Array:
                out = forward_model(
                    pp,
                    _cfg,
                    tok,
                    events_u32=ev,
                    event_lens=el,
                    desc_bk=dbk,
                    legal_counts=lc,
                    return_dense_bk=True,
                    u4=u4_a,
                    kernel_ops=tr_ops_tpu,
                )
                assert (
                    out.action_logits is not None
                    and out.rank4_logits is not None
                    and out.hlgauss_logits is not None
                    and out.b1_logits is not None
                    and out.b2_wait_logits is not None
                    and out.b2_danger_logits is not None
                )
                return (
                    jnp.mean(out.action_logits)
                    + jnp.mean(out.rank4_logits)
                    + jnp.mean(out.hlgauss_logits)
                    + 0.25 * jnp.mean(out.b1_logits)
                    + 0.25 * jnp.mean(out.b2_wait_logits)
                    + 0.25 * jnp.mean(out.b2_danger_logits)
                )

            return jax.grad(_loss)(p)

        def _rollout_512(
            p: ParamsDict,
            tok: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            dbk: jax.Array,
            lc: jax.Array,
            _cfg: V72ModelConfig = cfg_arm,
        ) -> jax.Array:
            out = forward_model(
                p,
                _cfg,
                tok,
                events_u32=ev,
                event_lens=el,
                desc_bk=dbk,
                legal_counts=lc,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                kernel_ops=ro_ops_tpu,
            )
            assert out.action_logits is not None
            return out.action_logits

        with jax.sharding.use_abstract_mesh(mesh):
            mlir_tr = export.export(jax.jit(_train_fb_2048), platforms=("tpu",))(
                p_arm_s, tok_2048, ev_2048, el_2048, dbk_2048, lc_2048, u4_s
            ).mlir_module()
            mlir_ro = export.export(jax.jit(_rollout_512), platforms=("tpu",))(
                p_ro_s, tok_512, ev_512, el_512, dbk_512, lc_512
            ).mlir_module()

        assert len(mlir_tr) > 1000, f"fast12m {arm_tag} B=2048 MLIR too short"
        assert "stablehlo.custom_call @tpu_custom_call" in mlir_tr
        assert "hydra_bvt_noar_d6_1x6_fwd" in mlir_tr, (
            f"fast12m {arm_tag} missing hydra_bvt_noar_d6_1x6_fwd in B=2048 MLIR"
        )
        assert "86x1024x384xbf16" in mlir_tr and "43x2048x384xbf16" not in mlir_tr, (
            f"fast12m {arm_tag} must use Dual-512 (86x1024x384) in B=2048 Train FWD"
        )
        for stg in range(3):
            assert f"hydra_bvt_noar_d6_s{stg}_dual512_bwd" in mlir_tr, (
                f"fast12m {arm_tag} missing hydra_bvt_noar_d6_s{stg}_dual512_bwd in B=2048 MLIR"
            )

        assert len(mlir_ro) > 1000, f"fast12m {arm_tag} B=512 rollout MLIR too short"
        assert "stablehlo.custom_call @tpu_custom_call" in mlir_ro
        assert "hydra_rollout_noar_d6_1x6" in mlir_ro, (
            f"fast12m {arm_tag} missing hydra_rollout_noar_d6_1x6 in B=512 MLIR"
        )
        assert "22x1024x384xbf16" in mlir_ro and "11x2048x384xbf16" not in mlir_ro, (
            f"fast12m {arm_tag} must use IMEM-clean Dual-512 22x1024x384 tile in B=512 rollout MLIR"
        )

    # 3. CPU interpret=True Fwd + Bwd parity against XLA reference (B=12, matching _MINI_PRESETS)
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    ro_ops_untiled = {**ro_ops, "use_tiled_enc_sb": False}
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    B = 12  # n_sb = 4 (exact single m_tile=512 tile on CPU interpret=True)
    batch = _make_synthetic_v6_batch(B=B, seed=12060)
    valid_k = jnp.arange(32, dtype=jnp.int32)[None, :] < batch["legal_counts"][:, None]

    common_kw: dict[str, Any] = {
        "events_u32": batch["events"],
        "event_lens": batch["event_lens"],
        "desc_bk": batch["desc_bk"],
        "legal_counts": batch["legal_counts"],
        "return_dense_bk": True,
        "u4": u4,
    }
    out_xla = forward_model(params_edit, cfg_edit, batch["tok_pub"], kernel_ops={}, **common_kw)
    out_mega = forward_model(
        params_edit, cfg_edit, batch["tok_pub"], kernel_ops=ro_ops_untiled, **common_kw
    )
    out_ro_sb = forward_model(
        params_edit, cfg_edit, batch["tok_pub"], kernel_ops=ro_ops, **common_kw
    )
    out_tr_sb = forward_model(
        params_edit, cfg_edit, batch["tok_pub"], kernel_ops=tr_ops, **common_kw
    )

    for tag, out_k in (
        ("rollout_mega_direct", out_mega),
        ("rollout_can_tiled_sb", out_ro_sb),
        ("bvt_can_tiled_sb", out_tr_sb),
    ):
        assert out_xla.action_logits is not None and out_k.action_logits is not None
        act_ref = jnp.where(valid_k, out_xla.action_logits, 0.0)
        act_got = jnp.where(valid_k, out_k.action_logits, 0.0)
        assert bool(jnp.all(jnp.isfinite(act_got))), f"fast12m v6 {tag} NaN action_logits"
        d_act = _max_abs(act_ref, act_got)
        tol_act = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(act_ref))))
        assert d_act < tol_act, f"fast12m v6 {tag} action_logits diff={d_act} >= {tol_act:.4f}"

        assert out_xla.rank4_logits is not None and out_k.rank4_logits is not None
        d_rk4 = _max_abs(out_xla.rank4_logits, out_k.rank4_logits)
        tol_rk4 = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.rank4_logits))))
        assert d_rk4 < tol_rk4, f"fast12m v6 {tag} rank4_logits diff={d_rk4} >= {tol_rk4:.4f}"

        assert out_xla.hlgauss_logits is not None and out_k.hlgauss_logits is not None
        d_hlg = _max_abs(out_xla.hlgauss_logits, out_k.hlgauss_logits)
        tol_hlg = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.hlgauss_logits))))
        assert d_hlg < tol_hlg, f"fast12m v6 {tag} hlgauss_logits diff={d_hlg} >= {tol_hlg:.4f}"

        assert out_xla.b1_logits is not None and out_k.b1_logits is not None
        d_b1 = _max_abs(out_xla.b1_logits, out_k.b1_logits)
        tol_b1 = max(8.0e-2, 2.0e-2 * float(jnp.max(jnp.abs(out_xla.b1_logits))))
        assert d_b1 < tol_b1, f"fast12m v6 {tag} b1_logits diff={d_b1} >= {tol_b1:.4f}"

        assert out_xla.b2_wait_logits is not None and out_k.b2_wait_logits is not None
        d_b2w = _max_abs(out_xla.b2_wait_logits, out_k.b2_wait_logits)
        tol_b2w = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_wait_logits))))
        assert d_b2w < tol_b2w, f"fast12m v6 {tag} b2_wait_logits diff={d_b2w} >= {tol_b2w:.4f}"

        assert out_xla.b2_danger_logits is not None and out_k.b2_danger_logits is not None
        d_b2d = _max_abs(out_xla.b2_danger_logits, out_k.b2_danger_logits)
        tol_b2d = max(5.0e-2, 1.5e-2 * float(jnp.max(jnp.abs(out_xla.b2_danger_logits))))
        assert d_b2d < tol_b2d, f"fast12m v6 {tag} b2_danger_logits diff={d_b2d} >= {tol_b2d:.4f}"

    assert out_ro_sb.action_logits is not None and out_tr_sb.action_logits is not None
    ro_act = jnp.where(valid_k, out_ro_sb.action_logits, 0.0)
    tr_act = jnp.where(valid_k, out_tr_sb.action_logits, 0.0)
    d_ro_tr = _max_abs(ro_act, tr_act)
    tol_ro_tr = max(2.0e-2, 1.0e-2 * float(jnp.max(jnp.abs(ro_act))))
    assert d_ro_tr < tol_ro_tr, (
        f"fast12m v6 rollout vs bvt action_logits diff={d_ro_tr} >= {tol_ro_tr:.4f}"
    )

    mega = ro_ops["rollout_mega_6l"]
    sw_ro = mega.pack_weights(params_edit, cfg_edit)
    eval_inf = pack_eval_infer_params(params_edit, cfg_edit, sw_ro)
    out_inf = forward_model(
        eval_infer_params_to_dict(eval_inf),
        cfg_edit,
        batch["tok_pub"],
        events_u32=batch["events"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    )
    assert out_inf.action_logits is not None
    d_inf = _max_abs(ro_act, jnp.where(valid_k, out_inf.action_logits, 0.0))
    assert d_inf == 0.0, f"fast12m v6 EvalInferParams packed mismatch: {d_inf}"

    # Backward gradient parity (XLA vs tier2 BVT + hoisted stack/unstack round-trip)
    rng_w = np.random.default_rng(12061)
    w_act = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 32)), dtype=jnp.float32) * valid_k
    w_rk4 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 4)), dtype=jnp.float32)
    w_hlg = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 21)), dtype=jnp.float32)
    w_b1 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 4, 37)), dtype=jnp.float32)
    w_b2 = jnp.asarray(rng_w.normal(0.0, 1.0, size=(B, 3, 34)), dtype=jnp.float32)

    def _make_v6_loss(kops_in: dict[str, Any]):
        def _loss(p: ParamsDict) -> jax.Array:
            out = forward_model(
                p,
                cfg_edit,
                batch["tok_pub"],
                events_u32=batch["events"],
                event_lens=batch["event_lens"],
                desc_bk=batch["desc_bk"],
                legal_counts=batch["legal_counts"],
                return_dense_bk=True,
                u4=u4,
                kernel_ops=kops_in,
            )
            assert (
                out.action_logits is not None
                and out.rank4_logits is not None
                and out.hlgauss_logits is not None
                and out.b1_logits is not None
                and out.b2_wait_logits is not None
                and out.b2_danger_logits is not None
            )
            return (
                jnp.mean(jnp.where(valid_k, out.action_logits, 0.0) * w_act)
                + jnp.mean(out.rank4_logits * w_rk4)
                + jnp.mean(out.hlgauss_logits * w_hlg)
                + 0.25 * jnp.mean(out.b1_logits * w_b1)
                + 0.25 * jnp.mean(out.b2_wait_logits * w_b2)
                + 0.25 * jnp.mean(out.b2_danger_logits * w_b2)
            )

        return _loss

    loss_xla_fn = _make_v6_loss({})
    loss_t2_fn = _make_v6_loss(tr_ops)
    g_xla = jax.grad(loss_xla_fn)(params_edit)
    g_t2 = jax.grad(loss_t2_fn)(params_edit)
    assert set(g_xla) == set(g_t2) == set(params_edit)

    bb_keys = frozenset(bb_keys_edit)
    bb_vert_op = tr_ops["backbone_vert_train"]
    sw_h = bb_vert_op.stack_weights(params_edit, cfg=cfg_edit)
    nbb_h = {k: v for k, v in params_edit.items() if k not in bb_keys}
    g_sw_h, g_nbb_h = jax.grad(
        lambda sw_a, nbb_a, _fn=loss_t2_fn: _fn({**nbb_a, "_stacked_backbone_w": sw_a}),
        argnums=(0, 1),
    )(sw_h, nbb_h)
    g_bb_h = bb_vert_op.unstack_dweights(g_sw_h)
    if len(g_bb_h) != len(bb_keys):
        g_bb_h = {k: g_bb_h[k] for k in bb_keys}
    g_hoisted = {**g_nbb_h, **g_bb_h}

    ref_bb_flat: list[jax.Array] = []
    got_bb_flat: list[jax.Array] = []
    for k in sorted(params_edit):
        gr = g_xla[k]
        gt = g_t2[k]
        gh = g_hoisted[k]
        assert gr.shape == gt.shape == gh.shape
        assert bool(jnp.all(jnp.isfinite(gt))), f"fast12m v6 {k} non-finite grad"
        assert _max_abs(gt, gh) < 1.0e-5, (
            f"fast12m v6 hoisted grad mismatch on {k}: {_max_abs(gt, gh)}"
        )
        na, cos, rel, max_d = _grad_cos_rel(gr, gt)
        if k in bb_keys:
            ref_bb_flat.append(gr.astype(jnp.float32).reshape(-1))
            got_bb_flat.append(gt.astype(jnp.float32).reshape(-1))
        if k in (
            "stem.w",
            "stem.pos_emb",
            "stem.gamma",
            "final_norm.gamma",
        ) or k.endswith((".w_qgkv", ".w_o", ".w_gate_up", ".w_down", ".b_graph")):
            assert na > 1.0e-6, f"fast12m v6 expected non-zero grad on {k}"
        if na > 1.0e-3:
            assert (cos > 0.985 and rel < 0.12) or max_d < 3.0e-2, (
                f"fast12m v6 grad mismatch on {k}: "
                f"norm={na:.3e}, cos={cos:.5f}, rel={rel:.4f}, max_abs={max_d:.4e}"
            )
        else:
            assert max_d < 3.0e-2, f"fast12m v6 small-grad mismatch on {k}: max_abs={max_d:.4e}"

    _, bb_cos, bb_rel, _ = _grad_cos_rel(jnp.concatenate(ref_bb_flat), jnp.concatenate(got_bb_flat))
    assert bb_cos > 0.998 and bb_rel < 0.05, (
        f"fast12m v6 aggregate backbone grad mismatch: cos={bb_cos:.6f}, rel={bb_rel:.4f}"
    )
