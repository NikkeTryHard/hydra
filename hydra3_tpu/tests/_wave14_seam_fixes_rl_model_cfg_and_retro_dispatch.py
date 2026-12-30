from __future__ import annotations

try:
    from _wave14_seam_fixes_common import (
        Any,
        Path,
        V72ModelConfig,
        _DummyEgOp,
        _select_event_gru_fused_40_op,
        _tiny_cfgs,
        forward_model,
        init_model_params,
        jax,
        jnp,
        np,
        params_to_numpy_f32,
        rl_mod,
        save_safetensors_numpy,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._wave14_seam_fixes_common import (
        Any,
        Path,
        V72ModelConfig,
        _DummyEgOp,
        _select_event_gru_fused_40_op,
        _tiny_cfgs,
        forward_model,
        init_model_params,
        jax,
        jnp,
        np,
        params_to_numpy_f32,
        rl_mod,
        save_safetensors_numpy,
        tempfile,
    )


def test_resolve_rl_model_configs_auto_syncs_init_actor_meta() -> None:
    """resolve_rl_model_configs auto-syncs s3/dgb/boardmix/cand_direct/wire_version from --init-actor."""
    rich_cfg = V72ModelConfig.from_preset(
        "4m",
        wire_version=7,
        enable_s3_equiv=True,
        directed_graph_bias=True,
        enable_boardmix=True,
        enable_cand_direct=True,
    )
    rich_np = params_to_numpy_f32(init_model_params(rich_cfg, seed=401))
    rich_meta = {
        "arch": "4m",
        "wire_version": "7",
        "enable_s3_equiv": "true",
        "directed_graph_bias": "true",
        "enable_boardmix": "true",
        "enable_cand_direct": "true",
    }
    base_argv = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/w24_sync", "--preset", "4m"]

    with tempfile.TemporaryDirectory(prefix="w24_init_actor_") as td:
        td_p = Path(td)
        ckpt_rich = td_p / "actor_rich.safetensors"
        save_safetensors_numpy(ckpt_rich, rich_np, metadata=rich_meta)

        args_auto = rl_mod.parse_args(base_argv)
        a_cfg, q_cfg = rl_mod.resolve_rl_model_configs(args_auto, init_actor_path=str(ckpt_rich))
        assert a_cfg.wire_version == 7
        assert a_cfg.enable_s3_equiv is True
        assert a_cfg.directed_graph_bias is True
        assert a_cfg.enable_boardmix is True
        assert a_cfg.enable_cand_direct is True
        assert q_cfg.wire_version == 7
        assert q_cfg.enable_s3_equiv is True
        assert q_cfg.directed_graph_bias is True
        assert q_cfg.enable_boardmix is True
        assert q_cfg.enable_cand_direct is False

        # Legacy `s3_equiv` metadata alias must also auto-sync cleanly.
        ckpt_alias = td_p / "actor_s3_alias.safetensors"
        save_safetensors_numpy(
            ckpt_alias,
            {"w": np.zeros((2,), dtype=np.float32)},
            metadata={"s3_equiv": "1"},
        )
        args_alias = rl_mod.parse_args(base_argv)
        a_alias, q_alias = rl_mod.resolve_rl_model_configs(
            args_alias, init_actor_path=str(ckpt_alias)
        )
        assert a_alias.enable_s3_equiv is True
        assert q_alias.enable_s3_equiv is True

        # Explicit CLI overrides must still take precedence over checkpoint metadata.
        args_override = rl_mod.parse_args(
            [*base_argv, "--no-s3-equiv", "--no-directed-graph-bias", "--wire-version", "6"]
        )
        a_ovr, q_ovr = rl_mod.resolve_rl_model_configs(
            args_override, init_actor_path=str(ckpt_rich)
        )
        assert a_ovr.enable_s3_equiv is False
        assert a_ovr.directed_graph_bias is False
        assert a_ovr.wire_version == 6
        assert a_ovr.enable_cand_direct is False
        assert q_ovr.enable_s3_equiv is False
        assert q_ovr.wire_version == 6


def test_model_strict_retro_event_pool_dispatch() -> None:
    """model.py refuses retro_event_pool=True kernel ops for retro_event_pool=False models."""
    b_sz, width = 2, 64
    calls: dict[str, int] = {"retro": 0, "non_retro": 0}
    retro_op = _DummyEgOp(
        jnp.full((b_sz, 39, width), 7.0, dtype=jnp.bfloat16),
        jnp.full((b_sz, 40, width), 7.0, dtype=jnp.bfloat16),
        calls,
        "retro",
        retro_event_pool=True,
    )
    non_retro_only = _DummyEgOp(
        jnp.zeros((b_sz, 39, width), dtype=jnp.bfloat16),
        jnp.zeros((b_sz, 40, width), dtype=jnp.bfloat16),
        calls,
        "non_retro",
        retro_event_pool=False,
    )
    non_retro_with_retro = _DummyEgOp(
        jnp.zeros((b_sz, 39, width), dtype=jnp.bfloat16),
        jnp.zeros((b_sz, 40, width), dtype=jnp.bfloat16),
        calls,
        "non_retro",
        retro_event_pool=False,
        retro=retro_op,
    )

    # 1. Strict selector checks across event_gru_fused_40 and event_gru_fused.
    assert _select_event_gru_fused_40_op({"event_gru_fused_40": retro_op}, want_retro=False) is None
    assert _select_event_gru_fused_40_op({"event_gru_fused": retro_op}, want_retro=False) is None
    assert (
        _select_event_gru_fused_40_op({"event_gru_fused_40": non_retro_only}, want_retro=True)
        is None
    )
    assert (
        _select_event_gru_fused_40_op({"event_gru_fused_40": non_retro_with_retro}, want_retro=True)
        is retro_op
    )
    sel_fb = _select_event_gru_fused_40_op(
        {"event_gru_fused_40": retro_op, "event_gru_fused": non_retro_only},
        want_retro=False,
    )
    assert sel_fb == non_retro_only.padded_40

    # 2. End-to-end forward_model (non-tiled path) refuses retro_op when cfg.retro_event_pool=False.
    a_cfg, _ = _tiny_cfgs(retro=False)
    params = init_model_params(a_cfg, seed=501)
    tok = jnp.zeros((b_sz, 39, 128), dtype=jnp.bfloat16)
    ev = jnp.ones((b_sz, 72), dtype=jnp.uint32)
    el = jnp.full((b_sz,), 4, dtype=jnp.int32)
    desc = jnp.zeros((b_sz, 32, 16), dtype=jnp.int8)
    lc = jnp.full((b_sz,), 2, dtype=jnp.int32)

    out_ref = forward_model(
        params,
        a_cfg,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc,
        legal_counts=lc,
        return_dense_bk=True,
    )
    out_guarded = forward_model(
        params,
        a_cfg,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc,
        legal_counts=lc,
        return_dense_bk=True,
        kernel_ops={"event_gru_fused": retro_op},
    )
    assert calls["retro"] == 0, "retro_event_pool=True op must NOT run for retro_event_pool=False!"
    assert out_ref.action_logits is not None and out_guarded.action_logits is not None
    assert np.array_equal(np.asarray(out_ref.action_logits), np.asarray(out_guarded.action_logits))

    # 3. End-to-end forward_model (can_tiled_sb=True path) skips retro event_gru_fused_40
    #    and falls through cleanly to non-retro event_gru_fused.padded_40.
    tiled_cfg = V72ModelConfig(
        preset="4m",
        width=128,
        depth=4,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=False,
        enable_attn_res=False,
        retro_event_pool=False,
    )
    t_params = init_model_params(tiled_cfg, seed=502)
    t_calls: dict[str, int] = {"retro": 0, "non_retro": 0}
    t_retro_op = _DummyEgOp(
        jnp.full((b_sz, 39, 128), 9.0, dtype=jnp.bfloat16),
        jnp.full((b_sz, 40, 128), 9.0, dtype=jnp.bfloat16),
        t_calls,
        "retro",
        retro_event_pool=True,
    )
    t_non_retro_op = _DummyEgOp(
        jnp.zeros((b_sz, 39, 128), dtype=jnp.bfloat16),
        jnp.zeros((b_sz, 40, 128), dtype=jnp.bfloat16),
        t_calls,
        "non_retro",
        retro_event_pool=False,
    )

    def _stub_stem_pack_3g(
        _p: Any,
        _c: Any,
        tok_pub: jax.Array,
        eg_40: jax.Array | None,
        **_kw: Any,
    ) -> tuple[jax.Array, int, int]:
        assert eg_40 is not None
        orig_b = int(tok_pub.shape[0])
        r0_sb = jnp.zeros((1, 128, 128), dtype=jnp.bfloat16)
        r0_sb = r0_sb.at[0, :40, :].set(eg_40[0])
        return r0_sb, 1, orig_b

    class _StubBackboneVert:
        def stack_weights(self, _p: Any, cfg: Any = None) -> None:
            del cfg

        def prestacked_sb(self, _sw: Any, _cfg: Any, r0_sb: jax.Array) -> jax.Array:
            return r0_sb

    _ = forward_model(
        t_params,
        tiled_cfg,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc,
        legal_counts=lc,
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops={
            "use_tiled_enc_sb": True,
            "stem_pack_3g": _stub_stem_pack_3g,
            "backbone_vert_fn": _StubBackboneVert(),
            "event_gru_fused_40": t_retro_op,
            "event_gru_fused": t_non_retro_op,
        },
    )
    assert t_calls["retro"] == 0, "Tiled path dispatched retro_event_pool=True op for retro=False!"
    assert t_calls["non_retro"] == 1, "Tiled path did not fall back to non-retro padded_40 op!"
