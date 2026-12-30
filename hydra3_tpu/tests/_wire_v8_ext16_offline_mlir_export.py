from __future__ import annotations

try:
    from _wire_v8_ext16_common import (
        MAX_EVENTS_V8,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_EXT_COLS_V8,
        WIRE_VERSION_V8,
        Any,
        ParamsDict,
        V72ModelConfig,
        expected_param_specs,
        export,
        forward_model,
        jax,
        jax_mesh,
        jnp,
        make_kernel_ops,
    )
except ModuleNotFoundError:
    from tests._wire_v8_ext16_common import (
        MAX_EVENTS_V8,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_EXT_COLS_V8,
        WIRE_VERSION_V8,
        Any,
        ParamsDict,
        V72ModelConfig,
        expected_param_specs,
        export,
        forward_model,
        jax,
        jax_mesh,
        jnp,
        make_kernel_ops,
    )


def test_5_offline_tpu_v6e_mlir_export_v8() -> None:
    """Offline TPU v6e MLIR export of 5m_clean wire_version=8 (B=2048 train fwd+bwd & B=512 ro)."""
    cfg_v8 = V72ModelConfig.from_preset("5m_clean", wire_version=WIRE_VERSION_V8)
    specs_v8 = expected_param_specs(cfg_v8)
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

    p_s = {k: _s(sh, jnp.float32) for k, sh in specs_v8.items()}
    sw_ro = jax.eval_shape(lambda p: mega_tpu.pack_weights(p, cfg_v8), p_s)
    p_ro_s = {**p_s, "_stacked_rollout_w": _tsds(sw_ro)}

    tok_2048 = _s((2048, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ext_2048 = _s((2048, SEQ_LEN, TOK_EXT_COLS_V8), jnp.uint16)
    ev_2048 = _s((2048, MAX_EVENTS_V8), jnp.uint32)
    el_2048 = _s((2048,), jnp.int32)
    dbk_2048 = _s((2048, 32, 16), jnp.int8)
    lc_2048 = _s((2048,), jnp.int32)
    u4_s = _s((4,), jnp.float32)

    tok_512 = _s((512, SEQ_LEN, PUBLIC_WIRE_WIDTH), jnp.uint16)
    ext_512 = _s((512, SEQ_LEN, TOK_EXT_COLS_V8), jnp.uint16)
    ev_512 = _s((512, MAX_EVENTS_V8), jnp.uint32)
    el_512 = _s((512,), jnp.int32)
    dbk_512 = _s((512, 32, 16), jnp.int8)
    lc_512 = _s((512,), jnp.int32)

    def _train_fb_2048(
        p: ParamsDict,
        tok: jax.Array,
        ext: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        dbk: jax.Array,
        lc: jax.Array,
        u4_a: jax.Array,
    ) -> ParamsDict:
        def _loss(pp: ParamsDict) -> jax.Array:
            out = forward_model(
                pp,
                cfg_v8,
                tok,
                tokens_ext_bf16=ext,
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
        ext: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        dbk: jax.Array,
        lc: jax.Array,
    ) -> jax.Array:
        out = forward_model(
            p,
            cfg_v8,
            tok,
            tokens_ext_bf16=ext,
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
            p_s, tok_2048, ext_2048, ev_2048, el_2048, dbk_2048, lc_2048, u4_s
        ).mlir_module()
        mlir_ro = export.export(jax.jit(_rollout_512), platforms=("tpu",))(
            p_ro_s, tok_512, ext_512, ev_512, el_512, dbk_512, lc_512
        ).mlir_module()

    assert len(mlir_tr) > 1000
    assert "stablehlo.custom_call @tpu_custom_call" in mlir_tr
    assert "hydra_bvt_noar_d6_1x6_fwd" in mlir_tr
    for stg in range(2):
        assert f"hydra_bvt_noar_d6_2x3_s{stg}_dual512_bwd" in mlir_tr
    assert len(mlir_ro) > 1000
    assert "stablehlo.custom_call @tpu_custom_call" in mlir_ro
    # W=256 D=6 AR=False uses the single fused 1x6L rollout kernel (`hydra_rollout_noar_d6_1x6`).
    assert "hydra_rollout_noar_d6_1x6" in mlir_ro
    print(
        f"[PASS] Test 5: Offline TPU v6e 5m_clean wire_version=8 MLIR export "
        f"(train_fb_2048={len(mlir_tr):,}B, rollout_512={len(mlir_ro):,}B)"
    )
