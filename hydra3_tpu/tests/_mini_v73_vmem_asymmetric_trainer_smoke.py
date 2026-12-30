from __future__ import annotations

try:
    from _mini_v73_vmem_common import (
        WIRE_VERSION_V73,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _SyntheticV7Pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        make_kernel_ops,
        np,
    )
except ModuleNotFoundError:
    from tests._mini_v73_vmem_common import (
        WIRE_VERSION_V73,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _SyntheticV7Pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        make_kernel_ops,
        np,
    )


def test_asymmetric_mini_trainer_2gen_smoke() -> None:
    """2-gen asymmetric Hydra3TpuTrainer smoke: 5m_clean Actor + 4m PrivQ (wire_version=7)."""
    actor_cfg = V72ModelConfig.from_preset(
        "5m_clean", is_priv_qcritic=False, wire_version=WIRE_VERSION_V73
    )
    privq_cfg = V72ModelConfig.from_preset(
        "4m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73
    )
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_replay_passes=0,
        frozen_league_frac=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        wire_version=WIRE_VERSION_V73,
    )

    # First verify tier2 trainer unlocks vertical VMEM packing & hoisting on asymmetric mini pair
    # AND with enable_event_gru=False (4m_nogru PrivQ).
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=True)
    nogru_q_cfg = V72ModelConfig.from_preset(
        "4m_nogru", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73
    )
    t_tier2 = Hydra3TpuTrainer(
        actor_cfg,
        nogru_q_cfg,
        rl_cfg,
        pack_steps=2,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        auto_warmup_compile=False,
    )
    try:
        assert t_tier2._can_pack_a and t_tier2._can_pack_q
        assert t_tier2._can_hoist_actor_bb and t_tier2._can_hoist_privq_bb
    finally:
        t_tier2.close()

    # Now run a full 2-generation asymmetric smoke on XLA CPU (5m_clean Actor + 4m PrivQ)
    dev = jax.devices()[0]
    a_init = init_model_params(actor_cfg, seed=101, zero_init_v73=False)
    q_init = init_model_params(privq_cfg, seed=202, zero_init_v73=False)
    a_before = {k: np.asarray(v, dtype=np.float32).copy() for k, v in a_init.items()}
    q_before = {k: np.asarray(v, dtype=np.float32).copy() for k, v in q_init.items()}

    state = make_initial_train_state(a_init, q_init, actor_cfg, privq_cfg, seed=303, device=dev)
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=2,
        device=dev,
        seed=303,
        auto_warmup_compile=False,
    )
    pool = _SyntheticV7Pool(rl_cfg.batch_per_cohort, rl_cfg.num_cohorts, seed=404)
    try:
        for gen in (1, 2):
            state, metrics = trainer.run_generation(state, pool, gen=gen)
            assert metrics["nonfinite"] == 0.0, f"gen {gen} hit nonfinite={metrics['nonfinite']}"
            assert np.isfinite(metrics["actor/loss_total"]), f"gen {gen} actor loss non-finite"
            assert np.isfinite(metrics["critic/loss_critic"]), f"gen {gen} critic loss non-finite"
            assert "ev_trunc_rate" in metrics and 0.0 <= metrics["ev_trunc_rate"] <= 1.0, (
                f"gen {gen} invalid ev_trunc_rate={metrics.get('ev_trunc_rate')!r}"
            )
            for k, v in state.actor.items():
                assert bool(jnp.all(jnp.isfinite(v))), f"gen {gen} actor.{k} non-finite"
            for k, v in state.privq.items():
                assert bool(jnp.all(jnp.isfinite(v))), f"gen {gen} privq.{k} non-finite"
    finally:
        trainer.close()

    # Verify non-zero parameter updates across both asymmetric networks (6L Actor + 4L PrivQ)
    a_delta = max(
        float(np.max(np.abs(np.asarray(state.actor[k], dtype=np.float32) - a_before[k])))
        for k in ("layers.0.w_qgkv", "layers.5.w_down", "stem.w", "scorer.w_mid")
    )
    q_delta = max(
        float(np.max(np.abs(np.asarray(state.privq[k], dtype=np.float32) - q_before[k])))
        for k in ("layers.0.w_qgkv", "layers.3.w_down", "stem.w", "scorer.w_q_rank4")
    )
    assert a_delta > 0.0, f"Expected non-zero 5m_clean Actor update, got {a_delta}"
    assert q_delta > 0.0, f"Expected non-zero 4m PrivQ update, got {q_delta}"
    assert "layers.5.w_down" in state.actor and "layers.5.w_down" not in state.privq
    assert "attnres.q.0" not in state.actor and "attnres.q.0" not in state.privq
