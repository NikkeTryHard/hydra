from __future__ import annotations

try:
    from _v8_kl_bc_anchor_common import (
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _assert_raises,
        _kl_ema_for_gen,
        _load_train_tpu_v72_module,
        generation_schedule,
        init_model_params,
        jax,
        jnp,
        load_safetensors_params,
        make_initial_train_state,
        math,
        np,
        params_to_numpy_f32,
        tempfile,
        update_ema,
    )
except ModuleNotFoundError:
    from tests._v8_kl_bc_anchor_common import (
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _assert_raises,
        _kl_ema_for_gen,
        _load_train_tpu_v72_module,
        generation_schedule,
        init_model_params,
        jax,
        jnp,
        load_safetensors_params,
        make_initial_train_state,
        math,
        np,
        params_to_numpy_f32,
        tempfile,
        update_ema,
    )


def test_frozen_bc_routing_and_independent_ema_updates() -> None:
    """Verify kl_ref_frozen_bc pins kl_ref_params to BC while actor_ema & eval_ema track cleanly."""
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=1280,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
        ema_beta=0.80,
        eval_ema_beta=0.90,
        ref_reset_every=0,
    )
    bc_params = init_model_params(actor_cfg, seed=101)
    privq_params = init_model_params(privq_cfg, seed=102)
    bc_snapshot_np = params_to_numpy_f32(bc_params)

    # Fail closed if init_actor_kl_ref is omitted when kl_ref_frozen_bc=True
    with _assert_raises(ValueError, match="init_actor_kl_ref"):
        Hydra3TpuTrainer(
            actor_cfg,
            privq_cfg,
            rl_cfg,
            pack_steps=1,
            auto_warmup_compile=False,
            init_actor_kl_ref=None,
        )

    dev = jax.devices()[0]
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=1,
        device=dev,
        auto_warmup_compile=False,
        init_actor_kl_ref=bc_params,
    )
    assert trainer._use_dynamic_kl_ema is True

    state = make_initial_train_state(
        bc_params,
        privq_params,
        actor_cfg,
        privq_cfg,
        seed=7,
        device=dev,
        use_muon=False,
        opt_mode="adamw",
    )
    trainer.set_eval_actor(state.actor_ema)

    # Simulate multiple actor updates and EMA updates (eval smoothers move; BC anchor stays locked)
    cur_actor = jax.tree.map(lambda x: x + jnp.asarray(0.5, dtype=x.dtype), state.actor)
    cur_ema = state.actor_ema
    cur_eval_ema = trainer._actor_eval_ema
    assert cur_eval_ema is not None
    for gen in (1, 2, 10, 256):
        cur_ema = update_ema(cur_ema, cur_actor, rl_cfg.ema_beta)
        cur_eval_ema = update_ema(cur_eval_ema, cur_actor, rl_cfg.eval_ema_beta)
        trainer._actor_eval_ema = cur_eval_ema
        state = state._replace(actor=cur_actor, actor_ema=cur_ema)

        kl_ref = trainer._resolve_kl_ref_params(state, critic_only=False)
        assert kl_ref is trainer._actor_kl_ref
        assert kl_ref is not state.actor_ema
        assert trainer._should_sync_kl_ref(actor_stepped=True, gen=gen) is False

        kl_ref_np = params_to_numpy_f32(kl_ref)
        ema_np = params_to_numpy_f32(state.actor_ema)
        eval_ema_np = params_to_numpy_f32(cur_eval_ema)
        for k, v_bc in bc_snapshot_np.items():
            np.testing.assert_array_equal(kl_ref_np[k], v_bc)
        assert float(np.max(np.abs(ema_np["stem.w"] - bc_snapshot_np["stem.w"]))) > 0.1
        assert float(np.max(np.abs(eval_ema_np["stem.w"] - bc_snapshot_np["stem.w"]))) > 0.05

    # Contrast with legacy mode: routes to state.actor_ema and refreshes sync_kl_ref
    legacy_rl = V72RlConfig(
        gens=1280,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.005,
        kl_ema_forward=True,
        kl_ref_frozen_bc=False,
        ref_reset_every=0,
    )
    legacy_trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        legacy_rl,
        pack_steps=1,
        device=dev,
        auto_warmup_compile=False,
    )
    assert legacy_trainer._resolve_kl_ref_params(state, critic_only=False) is state.actor_ema
    assert legacy_trainer._should_sync_kl_ref(actor_stepped=True, gen=1) is True


def test_resume_bundle_preserves_frozen_kl_ref(tmp_path: Path | None = None) -> None:
    """Verify atomic resume_bundle round-trip preserves SHA-256 and exact frozen BC KL-ref weights."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory(prefix="test_v8_kl_bc_res_") as td:
            test_resume_bundle_preserves_frozen_kl_ref(Path(td))
        return
    tmod = _load_train_tpu_v72_module()
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False)
    bc_params = init_model_params(actor_cfg, seed=201)
    trained_params = jax.tree.map(lambda x: x + jnp.asarray(0.25, dtype=x.dtype), bc_params)
    bc_np = params_to_numpy_f32(bc_params)
    trained_np = params_to_numpy_f32(trained_params)

    out_dir = tmp_path / "run_out"
    bundle_dir = out_dir / "resume_bundle"
    out_dir.mkdir(parents=True)

    tmod.save_resume_bundle_atomic(
        out_dir=out_dir,
        bundle_dir=bundle_dir,
        model_blobs=[("actor.latest.safetensors", trained_np, {"gen": "160"})],
        opt_blobs=[],
        ts_dict={"gen": 160},
        meta_dict={"gen": 160},
        bundle_only_model_blobs=[
            (
                "actor.kl_ref.safetensors",
                bc_np,
                {"gen": "0", "is_ema": "false", "ema_kind": "kl_ref_frozen_bc"},
            )
        ],
    )

    assert tmod._find_resume_kl_ref(out_dir) == bundle_dir / "actor.kl_ref.safetensors"
    loaded = tmod.load_and_verify_resume_bundle(out_dir)
    verified = loaded["verified_paths"]
    assert "actor.kl_ref.safetensors" in verified
    restored_kl_ref = load_safetensors_params(
        verified["actor.kl_ref.safetensors"], actor_cfg, strict=True
    )
    restored_np = params_to_numpy_f32(restored_kl_ref)
    for k, v_bc in bc_np.items():
        np.testing.assert_array_equal(restored_np[k], v_bc)
    assert float(np.max(np.abs(restored_np["stem.w"] - trained_np["stem.w"]))) > 0.2


def test_kl_ema_for_gen_critic_warmup_and_rl_gen_clock() -> None:
    """Verify _kl_ema_for_gen holds peak during critic_only=True and decays strictly on rl_gen."""
    cfg_cw = V72RlConfig(
        gens=4096,
        critic_warmup_gens=64,
        lr_warmup_gens=32,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    # Entire critic-only phase (gen 0..64) must hold peak alpha_0 = 0.025
    for g in (0, 1, 32, 64):
        sc = generation_schedule(g, cfg_cw)
        assert bool(sc["critic_only"]) is True
        assert math.isclose(_kl_ema_for_gen(g, cfg_cw, sched=sc), 0.025, abs_tol=1.0e-12)

    # Actor LR warmup phase after critic warmup (rl_gen 1..32 => gen 65..96) also holds peak 0.025
    for g in (65, 80, 96):
        sc = generation_schedule(g, cfg_cw)
        assert bool(sc["critic_only"]) is False
        assert math.isclose(_kl_ema_for_gen(g, cfg_cw, sched=sc), 0.025, abs_tol=1.0e-12)

    # Decay starts at rl_gen = 33 (gen = 97 => g_post = 1) and reaches g_post = 256 at gen = 352
    exp_g97 = 0.025 / ((1.0 + 1.0 / 256.0) ** 0.3)
    got_g97 = _kl_ema_for_gen(97, cfg_cw)
    assert got_g97 < 0.025
    assert math.isclose(got_g97, exp_g97, abs_tol=1.0e-12)
    assert math.isclose(_kl_ema_for_gen(352, cfg_cw), 0.025 / (2.0**0.3), abs_tol=1.0e-12)

    # Zero lr_warmup_gens with critic_warmup_gens=64: holds through gen=65 (rl_gen=1), decays at gen=66
    cfg_cw_no_lrw = V72RlConfig(
        gens=4096,
        critic_warmup_gens=64,
        lr_warmup_gens=0,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    for g in (1, 64, 65):
        assert math.isclose(_kl_ema_for_gen(g, cfg_cw_no_lrw), 0.025, abs_tol=1.0e-12)
    assert math.isclose(
        _kl_ema_for_gen(66, cfg_cw_no_lrw),
        0.025 / ((1.0 + 1.0 / 256.0) ** 0.3),
        abs_tol=1.0e-12,
    )
    assert math.isclose(_kl_ema_for_gen(321, cfg_cw_no_lrw), 0.025 / (2.0**0.3), abs_tol=1.0e-12)

    # Explicit critic_only=True schedule override holds peak regardless of rl_gen/stage_gen
    assert math.isclose(
        _kl_ema_for_gen(
            500,
            cfg_cw,
            sched={"critic_only": True, "rl_gen": 436, "stage_gen": 500, "kickstart_beta": 0.0},
        ),
        0.025,
        abs_tol=1.0e-12,
    )

    # Stage-relative clock combined with critic_warmup_gens
    cfg_staged_cw = V72RlConfig(
        gens=4096,
        stage_start_gen=1000,
        stage_target_gens=3096,
        critic_warmup_gens=64,
        lr_warmup_gens=32,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    assert math.isclose(_kl_ema_for_gen(1064, cfg_staged_cw), 0.025, abs_tol=1.0e-12)
    assert math.isclose(_kl_ema_for_gen(1096, cfg_staged_cw), 0.025, abs_tol=1.0e-12)
    assert math.isclose(_kl_ema_for_gen(1352, cfg_staged_cw), 0.025 / (2.0**0.3), abs_tol=1.0e-12)
