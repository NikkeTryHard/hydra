from __future__ import annotations

try:
    from _qboost4_and_s3_replay_common import (
        _TPU_PKG_ROOT,
        MAX_EVENTS_V73,
        WIRE_VERSION_V73,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _as_params_dict,
        _load_script_module,
        _TinyV73MockPool,
        init_model_params,
        jax,
        make_initial_train_state,
        np,
        pack_rollout_infer_params,
        rollout_infer_params_to_dict,
        sys,
        time,
    )
except ModuleNotFoundError:
    from tests._qboost4_and_s3_replay_common import (
        _TPU_PKG_ROOT,
        MAX_EVENTS_V73,
        WIRE_VERSION_V73,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _as_params_dict,
        _load_script_module,
        _TinyV73MockPool,
        init_model_params,
        jax,
        make_initial_train_state,
        np,
        pack_rollout_infer_params,
        rollout_infer_params_to_dict,
        sys,
        time,
    )


def test_trainer_qboost4_and_s3_replay_wire_v7() -> None:
    """End-to-end 2-gen CPU Hydra3TpuTrainer smoke test for --qboost-4seat + --s3-privq-replay on v7.3."""
    t0 = time.perf_counter()

    # 1. Verify CLI flags in train_tpu_v72.py (default-OFF + unlocked --qboost-4seat & --s3-privq-replay)
    tmod = _load_script_module(
        "train_tpu_v72_qb4_s3", _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
    )
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        args_default = tmod.parse_args()
        assert args_default.qboost_4seat is False
        assert args_default.s3_privq_replay is False

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--qboost-4seat",
            "--s3-privq-replay",
        ]
        args_on = tmod.parse_args()
        assert args_on.qboost_4seat is True
        assert args_on.s3_privq_replay is True
    finally:
        sys.argv = orig_argv

    # 2. Verify RolloutInferParams preserves scorer.w_q_rank4_opp/b_q_rank4_opp iff enable_qboost_4seat
    actor_cfg = V72ModelConfig(
        preset="tiny_qb4_s3",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=False,
        enable_event_gru=True,
        enable_attn_res=True,
        enable_graph_bias=True,
        wire_version=WIRE_VERSION_V73,
    )
    privq_cfg_on = V72ModelConfig(
        preset="tiny_qb4_s3",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=True,
        enable_event_gru=True,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=True,
        wire_version=WIRE_VERSION_V73,
    )
    privq_cfg_off = V72ModelConfig(
        preset="tiny_qb4_s3",
        width=128,
        depth=2,
        heads=2,
        ff_dim=256,
        is_priv_qcritic=True,
        enable_event_gru=True,
        enable_attn_res=True,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_qboost_4seat=False,
        wire_version=WIRE_VERSION_V73,
    )

    ap = init_model_params(actor_cfg, seed=101, zero_init_v73=False)
    qp_on = init_model_params(privq_cfg_on, seed=102, zero_init_v73=False)
    qp_off = init_model_params(privq_cfg_off, seed=102, zero_init_v73=False)

    inf_on = pack_rollout_infer_params(qp_on, privq_cfg_on)
    assert inf_on.scorer_w_q_rank4_opp is not None and inf_on.scorer_b_q_rank4_opp is not None
    dict_on = rollout_infer_params_to_dict(inf_on)
    assert "scorer.w_q_rank4_opp" in dict_on and "scorer.b_q_rank4_opp" in dict_on
    assert "scorer.w_q_rank4_opp" in _as_params_dict(inf_on)

    inf_off = pack_rollout_infer_params(qp_off, privq_cfg_off)
    assert inf_off.scorer_w_q_rank4_opp is None and inf_off.scorer_b_q_rank4_opp is None
    dict_off = rollout_infer_params_to_dict(inf_off)
    assert "scorer.w_q_rank4_opp" not in dict_off and "scorer.b_q_rank4_opp" not in dict_off

    # 3. 2-generation tiny end-to-end Hydra3TpuTrainer run with enable_qboost_4seat=True,
    #    s3_privq_replay=True, critic_replay_gens=2, critic_replay_passes=1, wire_version=7.
    rl_on = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        lr_warmup_gens=1,
        alpha_q_start=0.5,
        alpha_q_end=1.0,
        alpha_q_warmup_gens=1,
        use_muon=False,
        opt_mode="adamw",
        critic_replay_gens=2,
        critic_replay_passes=1,
        s3_privq_replay=True,
        tv_critic_slots=0,
        fork_max_count=0,
        wire_version=WIRE_VERSION_V73,
    )
    rl_no_s3 = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        lr_warmup_gens=1,
        alpha_q_start=0.5,
        alpha_q_end=1.0,
        alpha_q_warmup_gens=1,
        use_muon=False,
        opt_mode="adamw",
        critic_replay_gens=2,
        critic_replay_passes=1,
        s3_privq_replay=False,
        tv_critic_slots=0,
        fork_max_count=0,
        wire_version=WIRE_VERSION_V73,
    )

    state0 = make_initial_train_state(ap, qp_on, actor_cfg, privq_cfg_on, seed=303, use_muon=False)
    w_opp_init = np.array(jax.device_get(state0.privq["scorer.w_q_rank4_opp"]), copy=True)
    b_opp_init = np.array(jax.device_get(state0.privq["scorer.b_q_rank4_opp"]), copy=True)
    assert float(np.max(np.abs(w_opp_init))) == 0.0
    assert float(np.max(np.abs(b_opp_init))) == 0.0

    trainer = Hydra3TpuTrainer(
        actor_cfg, privq_cfg_on, rl_on, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    pool = _TinyV73MockPool(num_cohorts=1, batch=4, seed=505)
    try:
        wt_on = trainer.warmup_compile(state0, max_workers=1, force_on_cpu=True)
        assert "compile_sweep_and_gae_full_s" in wt_on and "compile_critic_mb_step_s" in wt_on

        state1, m1 = trainer.run_generation(state0, pool, gen=1)
        stem_w_gen1_s3 = np.array(jax.device_get(state1.privq["stem.w"]), copy=True)
        state2, m2 = trainer.run_generation(state1, pool, gen=2)

        assert trainer._replay_ring.slab is not None
        assert trainer._replay_ring.slab.tok_ext_bf16 is not None
        assert trainer._replay_ring.slab.chosen_cand_feat_bf16 is not None
        assert trainer._replay_ring.slab.events_u32.shape[-1] == MAX_EVENTS_V73
        assert trainer.critic_opt_steps == 3, (
            f"Expected 3 critic steps (gen1 + gen2 + gen2 replay), got {trainer.critic_opt_steps}"
        )
    finally:
        trainer.close()

    for g_idx, m in ((1, m1), (2, m2)):
        assert m["nonfinite"] == 0.0, f"Gen {g_idx} produced non-finite gradients!"
        assert "critic/q_opp_rk4_ce" in m and "q_opp_rk4_ce" in m
        assert np.isfinite(m["q_opp_rk4_ce"]) and m["q_opp_rk4_ce"] > 0.0, (
            f"Gen {g_idx} invalid q_opp_rk4_ce={m['q_opp_rk4_ce']}"
        )
        assert np.isfinite(m["critic/loss_critic"]) and np.isfinite(m["actor/loss_total"])
    assert m2["replay_gens_fill"] == 2.0

    w_opp_after = np.asarray(jax.device_get(state2.privq["scorer.w_q_rank4_opp"]), dtype=np.float32)
    b_opp_after = np.asarray(jax.device_get(state2.privq["scorer.b_q_rank4_opp"]), dtype=np.float32)
    assert np.all(np.isfinite(w_opp_after)) and np.all(np.isfinite(b_opp_after))
    w_opp_delta = float(np.linalg.norm(w_opp_after - w_opp_init))
    b_opp_delta = float(np.linalg.norm(b_opp_after - b_opp_init))
    assert w_opp_delta > 0.0, "Zero gradient flow into scorer.w_q_rank4_opp!"
    assert b_opp_delta > 0.0, "Zero gradient flow into scorer.b_q_rank4_opp!"

    # 4. Prove s3_privq_replay=True actively permutes PrivQ inputs vs s3_privq_replay=False
    #    (non-S3-symmetric random init -> distinct PrivQ parameter updates) and warmup_compile
    #    stays clean for default-OFF (enable_qboost_4seat=False, s3_privq_replay=False).
    state0_nos3 = make_initial_train_state(
        ap, qp_on, actor_cfg, privq_cfg_on, seed=303, use_muon=False
    )
    trainer_nos3 = Hydra3TpuTrainer(
        actor_cfg, privq_cfg_on, rl_no_s3, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    pool_nos3 = _TinyV73MockPool(num_cohorts=1, batch=4, seed=505)
    try:
        state1_nos3, m1_nos3 = trainer_nos3.run_generation(state0_nos3, pool_nos3, gen=1)
    finally:
        trainer_nos3.close()
    assert m1_nos3["nonfinite"] == 0.0
    stem_w_gen1_nos3 = np.asarray(jax.device_get(state1_nos3.privq["stem.w"]), dtype=np.float32)
    s3_stem_diff = float(np.max(np.abs(stem_w_gen1_s3 - stem_w_gen1_nos3)))
    assert s3_stem_diff > 0.0, "s3_privq_replay=True had zero effect on PrivQ stem.w update!"

    state0_off = make_initial_train_state(
        ap, qp_off, actor_cfg, privq_cfg_off, seed=303, use_muon=False
    )
    trainer_off = Hydra3TpuTrainer(
        actor_cfg, privq_cfg_off, rl_no_s3, pack_steps=2, seed=404, auto_warmup_compile=False
    )
    try:
        wt_off = trainer_off.warmup_compile(state0_off, max_workers=1, force_on_cpu=True)
        assert "compile_sweep_and_gae_full_s" in wt_off and "compile_critic_mb_step_s" in wt_off
    finally:
        trainer_off.close()

    print(
        "[PASS] test_trainer_qboost4_and_s3_replay_wire_v7 "
        f"(q_opp_ce={m1['q_opp_rk4_ce']:.4f}->{m2['q_opp_rk4_ce']:.4f}, "
        f"||dw_opp||={w_opp_delta:.5f}, s3_stem_diff={s3_stem_diff:.6f}) "
        f"[{time.perf_counter() - t0:.2f}s]",
        flush=True,
    )
