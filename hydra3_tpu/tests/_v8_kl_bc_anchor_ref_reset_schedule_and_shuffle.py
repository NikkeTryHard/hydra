from __future__ import annotations

try:
    from _v8_kl_bc_anchor_common import (
        Any,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _actor_minibatch_group_indices,
        _aggregate_actor_aux_host,
        _kl_ema_for_gen,
        _load_train_tpu_v72_module,
        _TinyMockPool,
        generation_schedule,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        math,
        np,
        save_safetensors_numpy,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._v8_kl_bc_anchor_common import (
        Any,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _actor_minibatch_group_indices,
        _aggregate_actor_aux_host,
        _kl_ema_for_gen,
        _load_train_tpu_v72_module,
        _TinyMockPool,
        generation_schedule,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        math,
        np,
        save_safetensors_numpy,
        tempfile,
    )


def test_new_stage_rejects_stale_non_frozen_kl_ref(tmp_path: Path | None = None) -> None:
    """Verify cross-dir --new-stage rejects stale non-kl_ref_frozen_bc actor.kl_ref.safetensors."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory(prefix="test_v8_kl_bc_new_stage_") as td:
            test_new_stage_rejects_stale_non_frozen_kl_ref(Path(td))
        return
    tmod = _load_train_tpu_v72_module()
    bc_actor = tmp_path / "bc_actor.safetensors"
    explicit_bc = tmp_path / "explicit_bc.safetensors"
    dummy_tensors = {"w": np.zeros((2,), dtype=np.float32)}
    save_safetensors_numpy(bc_actor, dummy_tensors, metadata={"ema_kind": "latest"})
    save_safetensors_numpy(explicit_bc, dummy_tensors, metadata={"ema_kind": "latest"})

    stale_kl_ref = tmp_path / "stale_rnad" / "resume_bundle" / "actor.kl_ref.safetensors"
    stale_kl_ref.parent.mkdir(parents=True)
    save_safetensors_numpy(
        stale_kl_ref, dummy_tensors, metadata={"ema_kind": "kl_ref", "gen": "256"}
    )

    missing_meta_kl_ref = tmp_path / "missing_meta" / "resume_bundle" / "actor.kl_ref.safetensors"
    missing_meta_kl_ref.parent.mkdir(parents=True)
    save_safetensors_numpy(missing_meta_kl_ref, dummy_tensors, metadata={})

    frozen_kl_ref = tmp_path / "prev_frozen" / "resume_bundle" / "actor.kl_ref.safetensors"
    frozen_kl_ref.parent.mkdir(parents=True)
    save_safetensors_numpy(
        frozen_kl_ref, dummy_tensors, metadata={"ema_kind": "kl_ref_frozen_bc", "gen": "0"}
    )

    # Stale NashPG/R-NaD kl_ref must be rejected and fall back cleanly to --init-actor
    resolved, reason = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(stale_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved == str(bc_actor)
    assert reason == "rejected_stale_ema_kind:kl_ref"

    # Without --init-actor, stale kl_ref resolves to "" (fails closed downstream)
    resolved_empty, reason_empty = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(stale_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path="",
    )
    assert resolved_empty == ""
    assert reason_empty == "rejected_stale_ema_kind:kl_ref"

    # Missing ema_kind metadata is also rejected cleanly
    resolved_missing, reason_missing = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(missing_meta_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved_missing == str(bc_actor)
    assert reason_missing == "rejected_stale_ema_kind:missing"

    # Authentic kl_ref_frozen_bc is preserved across multi-stage Frozen-BC continuations
    resolved_frozen, reason_frozen = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(frozen_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved_frozen == str(frozen_kl_ref)
    assert reason_frozen == "reused_frozen_bc_kl_ref"

    # Explicit --kl-ref-ckpt always wins over any resumed kl_ref
    resolved_exp, reason_exp = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(stale_kl_ref),
        explicit_kl_ref_ckpt=str(explicit_bc),
        kl_ref_frozen_bc=True,
        init_actor_path=str(bc_actor),
    )
    assert resolved_exp == str(explicit_bc)
    assert reason_exp == "explicit_kl_ref_ckpt"

    # Non-frozen new stage always clears carried-over kl_ref
    resolved_non_frozen, reason_non_frozen = tmod._resolve_new_stage_kl_ref_path(
        init_kl_ref_path=str(frozen_kl_ref),
        explicit_kl_ref_ckpt="",
        kl_ref_frozen_bc=False,
        init_actor_path=str(bc_actor),
    )
    assert resolved_non_frozen == ""
    assert reason_non_frozen == "cleared_non_frozen"


def test_periodic_ref_reset_skips_gen1_and_syncs_at_cadence() -> None:
    """Verify ref_reset_every=256 does NOT sync at gen=1 and syncs at gen=256."""
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False)
    privq_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=True)
    rnad_rl = V72RlConfig(
        gens=1280,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.025,
        kl_ema_forward=False,
        kl_ref_frozen_bc=False,
        ref_reset_every=256,
    )
    dev = jax.devices()[0]
    rnad_trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rnad_rl,
        pack_steps=1,
        device=dev,
        auto_warmup_compile=False,
    )
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=True, gen=1) is False
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=True, gen=255) is False
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=False, gen=256) is False
    assert rnad_trainer._should_sync_kl_ref(actor_stepped=True, gen=256) is True


def test_generation_schedule_honors_kl_ema_g0_directly() -> None:
    """Verify optim.generation_schedule is the single source of truth for kl_ema_g0 > 0."""
    cfg = V72RlConfig(
        gens=18432,
        critic_warmup_gens=32,
        lr_warmup_gens=40,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.3,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
        kl_ref_frozen_bc=True,
    )
    for g in (0, 1, 32, 33, 72, 73, 328, 1280, 18432):
        sc = generation_schedule(g, cfg)
        got = float(sc["kl_ema_beta"])
        if bool(sc["critic_only"]):
            expected = 0.025
        else:
            g_post = max(0, int(sc["rl_gen"]) - 40)
            expected = max(0.004, 0.025 * ((256.0 / (256.0 + float(g_post))) ** 0.3))
        assert math.isclose(got, expected, rel_tol=0.0, abs_tol=1.0e-12), (
            f"g={g}: got={got} expected={expected}"
        )
        assert math.isclose(got, _kl_ema_for_gen(g, cfg), rel_tol=0.0, abs_tol=1.0e-12)

    cfg_floor = V72RlConfig(
        gens=18432,
        critic_warmup_gens=0,
        lr_warmup_gens=0,
        kl_ema_beta=0.025,
        kl_ema_end=0.004,
        kl_ema_power=0.5,
        kl_ema_g0=256.0,
        kl_ema_forward=False,
    )
    assert math.isclose(
        float(generation_schedule(18432, cfg_floor)["kl_ema_beta"]), 0.004, abs_tol=1.0e-12
    )
    assert math.isclose(
        float(generation_schedule(257, cfg_floor)["kl_ema_beta"]),
        0.025 * ((256.0 / 512.0) ** 0.5),
        abs_tol=1.0e-12,
    )


def test_shuffled_minibatch_permutation_and_averaged_actor_aux() -> None:
    """Verify shuffled (cohort, time_block) minibatching and full-gen averaged actor_aux."""
    n_cohorts = 2
    n_grp_per_cohort = 16
    n_grp_total = n_cohorts * n_grp_per_cohort
    n_mb = 4

    chunks_g1_e0 = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=1, epoch=0)
    chunks_g1_e0_rep = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=1, epoch=0)
    chunks_g1_e1 = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=1, epoch=1)
    chunks_g2_e0 = _actor_minibatch_group_indices(n_grp_total, n_mb, seed=2026, gen=2, epoch=0)

    # Exact bijection over [0, n_grp_total) and deterministic repeatability
    assert len(chunks_g1_e0) == n_mb
    for a, b in zip(chunks_g1_e0, chunks_g1_e0_rep, strict=True):
        assert a.dtype == np.int32 and a.shape == (n_grp_total // n_mb,)
        np.testing.assert_array_equal(a, b)
    flat_all = np.concatenate(chunks_g1_e0, axis=0)
    np.testing.assert_array_equal(np.sort(flat_all), np.arange(n_grp_total, dtype=np.int32))
    assert not np.array_equal(flat_all, np.concatenate(chunks_g1_e1, axis=0))
    assert not np.array_equal(flat_all, np.concatenate(chunks_g2_e0, axis=0))

    # Every minibatch mixes cohorts (unlike unshuffled [C0, C0, C1, C1])
    mixed_count = sum(
        1
        for ch in chunks_g1_e0
        if bool(np.any(ch < n_grp_per_cohort) and np.any(ch >= n_grp_per_cohort))
    )
    assert mixed_count >= 3, f"Expected shuffled minibatches to mix cohorts, got {mixed_count}/4"

    # num_minibatches == 1 preserves identity order
    ident = _actor_minibatch_group_indices(n_grp_total, 1, seed=2026, gen=5, epoch=0)
    assert len(ident) == 1
    np.testing.assert_array_equal(ident[0], np.arange(n_grp_total, dtype=np.int32))

    # Host aux averaging computes exact mean across all minibatches (NOT last mb only)
    mb_dicts = [
        {"clip_frac": 0.10, "approx_kl": 0.004, "entropy": 1.20, "kl_ema": 0.010, "opd_cal_n": 3.0},
        {"clip_frac": 0.20, "approx_kl": 0.008, "entropy": 1.10, "kl_ema": 0.020, "opd_cal_n": 5.0},
        {"clip_frac": 0.30, "approx_kl": 0.012, "entropy": 1.00, "kl_ema": 0.030, "opd_cal_n": 2.0},
        {"clip_frac": 0.40, "approx_kl": 0.016, "entropy": 0.90, "kl_ema": 0.040, "opd_cal_n": 4.0},
    ]
    agg = _aggregate_actor_aux_host(mb_dicts, ppo_epochs=1, num_minibatches=4)
    assert math.isclose(agg["clip_frac"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(agg["approx_kl"], 0.010, abs_tol=1.0e-12)
    assert math.isclose(agg["entropy"], 1.05, abs_tol=1.0e-12)
    assert math.isclose(agg["kl_ema"], 0.025, abs_tol=1.0e-12)
    assert math.isclose(agg["opd_cal_n"], 14.0, abs_tol=1.0e-12)

    # End-to-end trainer spy verifying shuffled int32[n_grp_mb] dispatch & averaged metrics
    actor_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    privq_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=4,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        fork_max_count=0,
        tv_critic_slots=0,
        critic_replay_gens=0,
    )
    dev = jax.devices()[0]
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=1,
        device=dev,
        seed=2026,
        auto_warmup_compile=False,
    )
    pool = _TinyMockPool(num_cohorts=2, batch_per_cohort=4)
    ap = init_model_params(actor_cfg, seed=31)
    qp = init_model_params(privq_cfg, seed=32)
    state = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=33, device=dev, use_muon=False, opt_mode="adamw"
    )

    seen_grp_idx: list[np.ndarray] = []
    seen_clip_fracs: list[float] = []
    orig_actor_mb = trainer._actor_mb_step

    def _spy_actor_mb(*args: Any, **kwargs: Any) -> Any:
        idx_arg = np.asarray(args[12], dtype=np.int32)
        seen_grp_idx.append(idx_arg.copy())
        res = orig_actor_mb(*args, **kwargs)
        mb_i = len(seen_clip_fracs)
        fake_cf = jnp.float32(0.05 * (mb_i + 1))
        seen_clip_fracs.append(float(fake_cf))
        new_aux = {**res[2], "clip_frac": fake_cf}
        return (res[0], res[1], new_aux, res[3], res[4], res[5], res[6])

    trainer._actor_mb_step = _spy_actor_mb
    state, metrics = trainer.run_generation(state, pool, 1)
    assert len(seen_grp_idx) == 4
    expected_chunks = _actor_minibatch_group_indices(16, 4, seed=2026, gen=1, epoch=0)
    for got_c, exp_c in zip(seen_grp_idx, expected_chunks, strict=True):
        np.testing.assert_array_equal(got_c, exp_c)
    assert math.isclose(
        float(metrics["actor/clip_frac"]),
        float(np.mean(seen_clip_fracs)),
        abs_tol=1.0e-6,
    ), f"Expected mean clip_frac {np.mean(seen_clip_fracs)}, got {metrics['actor/clip_frac']}"
    assert not math.isclose(float(metrics["actor/clip_frac"]), seen_clip_fracs[-1], abs_tol=1.0e-3)
