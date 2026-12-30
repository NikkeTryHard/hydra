from __future__ import annotations

try:
    from _critic_perm24_birkhoff_common import (
        Path,
        V72ModelConfig,
        _load_train_tpu_v72_module,
        _make_synthetic_privq_inputs,
        boot_val_infer_params_to_dict,
        compute_canary_logit_hash,
        expected_param_specs,
        forward_model,
        infer_model_cfg_from_ckpt,
        init_model_params,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        pack_boot_val_infer_params,
        save_safetensors_params,
        st_safe_open,
        tempfile,
        value_head_forward,
    )
except ModuleNotFoundError:
    from tests._critic_perm24_birkhoff_common import (
        Path,
        V72ModelConfig,
        _load_train_tpu_v72_module,
        _make_synthetic_privq_inputs,
        boot_val_infer_params_to_dict,
        compute_canary_logit_hash,
        expected_param_specs,
        forward_model,
        infer_model_cfg_from_ckpt,
        init_model_params,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        pack_boot_val_infer_params,
        save_safetensors_params,
        st_safe_open,
        tempfile,
        value_head_forward,
    )


def test_safetensors_roundtrip_infer_cfg_boot_val_and_cli() -> None:
    """Test 4: Safetensors round-trip, infer_model_cfg_from_ckpt, BootValInferParams, and CLI."""
    rng = np.random.default_rng(20260728)
    tmod = _load_train_tpu_v72_module()

    with tempfile.TemporaryDirectory(prefix="test_critic_perm24_") as td:
        tmp = Path(td)
        for perm24_flag in (True, False):
            cfg = V72ModelConfig.from_preset(
                "4m_nogru", is_priv_qcritic=True, critic_perm24=perm24_flag
            )
            params = init_model_params(cfg, seed=101 + int(perm24_flag))
            if perm24_flag:
                params["critic.w_perm24"] = jnp.asarray(
                    rng.normal(0.0, 0.2, size=(24, cfg.width)).astype(np.float32)
                )
                params["critic.b_perm24"] = jnp.asarray(
                    rng.normal(0.0, 0.1, size=(24,)).astype(np.float32)
                )
            canary_before = compute_canary_logit_hash(params, cfg)
            ckpt_path = tmp / f"privq_perm24_{int(perm24_flag)}.safetensors"
            save_safetensors_params(ckpt_path, params, cfg=cfg)

            meta = load_safetensors_metadata(ckpt_path)
            if perm24_flag:
                assert meta.get("critic_perm24") == "true"
            else:
                assert "critic_perm24" not in meta

            with st_safe_open(str(ckpt_path), framework="numpy") as fh:
                keys = list(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
                raw_meta = dict(fh.metadata() or {})

            # Auto-detect works BOTH with metadata and with metadata=None (keys-only)
            cfg_meta = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=True, metadata=raw_meta
            )
            cfg_keys = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=True, metadata=None
            )
            for inf_cfg in (cfg_meta, cfg_keys):
                assert inf_cfg.critic_perm24 is perm24_flag
                assert inf_cfg.uses_critic_perm24 is perm24_flag

            loaded = load_safetensors_params(ckpt_path, cfg_meta, strict=True)
            assert set(loaded) == set(params)
            for k in params:
                np.testing.assert_array_equal(np.asarray(loaded[k]), np.asarray(params[k]))
            assert compute_canary_logit_hash(loaded, cfg_meta) == canary_before

            # Strict fail-closed on opposite critic_perm24 setting
            opp_cfg = V72ModelConfig.from_preset(
                "4m_nogru", is_priv_qcritic=True, critic_perm24=not perm24_flag
            )
            try:
                load_safetensors_params(ckpt_path, opp_cfg, strict=True)
                raise AssertionError("Expected KeyError on mismatched critic_perm24 strict load")
            except KeyError:
                pass

            # BootValInferParams pack -> unpack round-trip (inside jax.jit + forward parity)
            tok, ev, el, _ = _make_synthetic_privq_inputs(rng, cfg, 4)

            @jax.jit
            def _boot_fwd(
                p_in: dict[str, jax.Array],
                c: V72ModelConfig = cfg,
                t_in: jax.Array = tok,
                ev_in: jax.Array = ev,
                el_in: jax.Array = el,
            ) -> jax.Array:
                inf = pack_boot_val_infer_params(p_in, c, None)
                unpacked = boot_val_infer_params_to_dict(inf)
                out = forward_model(
                    unpacked,
                    c,
                    t_in,
                    events_u32=ev_in,
                    event_lens=el_in,
                    skip_belief_heads=True,
                    kernel_ops={},
                )
                assert out.rank4_logits is not None
                return out.rank4_logits

            boot_inf = pack_boot_val_infer_params(loaded, cfg, None)
            boot_d = boot_val_infer_params_to_dict(boot_inf)
            if perm24_flag:
                assert "critic.w_perm24" in boot_d and "critic.b_perm24" in boot_d
                assert "critic.w_rank4" not in boot_d and "critic.b_rank4" not in boot_d
            else:
                assert "critic.w_rank4" in boot_d and "critic.b_rank4" in boot_d
                assert "critic.w_perm24" not in boot_d and "critic.b_perm24" not in boot_d

            ref_out = forward_model(
                loaded,
                cfg,
                tok,
                events_u32=ev,
                event_lens=el,
                skip_belief_heads=True,
                kernel_ops={},
            )
            assert ref_out.rank4_logits is not None
            np.testing.assert_allclose(
                np.asarray(_boot_fwd(loaded)), np.asarray(ref_out.rank4_logits), atol=1.0e-6
            )

        # CLI & auto-detection checks in train_tpu_v72.py
        base_argv = ["--tables-dir", str(tmp), "--out-dir", str(tmp / "out")]
        args_default = tmod.parse_args(base_argv)
        assert args_default.critic_perm24 is False
        assert "critic_perm24" not in args_default._explicit_arch_flags

        args_flag = tmod.parse_args([*base_argv, "--critic-perm24"])
        assert args_flag.critic_perm24 is True
        assert "critic_perm24" in args_flag._explicit_arch_flags

        perm24_ckpt = tmp / "privq_perm24_1.safetensors"
        assert (
            tmod.resolve_privq_critic_perm24(args_default, init_privq_path=str(perm24_ckpt)) is True
        )
        assert args_default.critic_perm24 is True

        # Resume arch flag restoration
        args_resume = tmod.parse_args(base_argv)
        tmod._reconcile_resume_arch_flags(args_resume, {"critic_perm24": True}, {}, resume_dir=tmp)
        assert args_resume.critic_perm24 is True


def test_zero_regression_when_critic_perm24_false() -> None:
    """Test 5: Zero regression when critic_perm24=False and Actor isolation."""
    rng = np.random.default_rng(20260729)
    cfg_priv_off = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    assert cfg_priv_off.critic_perm24 is False
    assert cfg_priv_off.uses_critic_perm24 is False

    p_priv = init_model_params(cfg_priv_off, seed=55)
    assert "critic.w_rank4" in p_priv and "critic.b_rank4" in p_priv
    assert "critic.w_perm24" not in p_priv and "critic.b_perm24" not in p_priv

    tok, ev, el, ch_desc = _make_synthetic_privq_inputs(rng, cfg_priv_off, 6)
    out = forward_model(
        p_priv,
        cfg_priv_off,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out.perm24_logits is None
    assert out.rank4_logits is not None and out.rank4_logits.shape == (6, 4, 4)

    # Default 2-tuple return contract of value_head_forward remains intact
    rk4_2, hlg_2 = value_head_forward(p_priv, cfg_priv_off, out.encoded)
    np.testing.assert_allclose(np.asarray(rk4_2), np.asarray(out.rank4_logits), atol=1.0e-6)
    assert out.hlgauss_logits is not None
    np.testing.assert_allclose(np.asarray(hlg_2), np.asarray(out.hlgauss_logits), atol=1.0e-6)

    # Actor config always keeps critic.w_rank4 untouched even if critic_perm24=True is passed
    cfg_actor = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False, critic_perm24=True)
    assert cfg_actor.uses_critic_perm24 is False
    specs_actor = expected_param_specs(cfg_actor)
    assert "critic.w_rank4" in specs_actor and "critic.b_rank4" in specs_actor
    assert "critic.w_perm24" not in specs_actor and "critic.b_perm24" not in specs_actor
