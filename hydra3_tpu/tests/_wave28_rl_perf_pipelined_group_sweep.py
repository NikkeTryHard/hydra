from __future__ import annotations

try:
    from _wave28_rl_perf_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _make_part_slices,
        _make_raw_k_slices,
        _MockFlatRawKPool,
        _tiny_cfgs,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
    )
except ModuleNotFoundError:
    from tests._wave28_rl_perf_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _make_part_slices,
        _make_raw_k_slices,
        _MockFlatRawKPool,
        _tiny_cfgs,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
    )


def _assert_pipelined_vs_post_parity(
    *,
    tag: str,
    wire_version: int,
    readout_mode: str,
    enable_s3_equiv: bool,
    use_league: bool,
    critic_warmup_gens: int,
    kl_ref_frozen_bc: bool,
    ref_reset_every: int,
    gen: int,
) -> None:
    a_cfg, q_cfg = _tiny_cfgs(
        wire_version=wire_version,
        readout_mode=readout_mode,
        enable_s3_equiv=enable_s3_equiv,
    )
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=critic_warmup_gens,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=not kl_ref_frozen_bc,
        kl_ref_frozen_bc=kl_ref_frozen_bc,
        ref_reset_every=ref_reset_every,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        frozen_league_frac=0.25 if use_league else 0.0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15) if use_league else None,
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=2841)
    qp = init_model_params(q_cfg, seed=2842)
    kl_init = init_model_params(a_cfg, seed=2843) if kl_ref_frozen_bc else None
    opp_p = init_model_params(a_cfg, seed=2844) if use_league else None
    st_pipe = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2845, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_ref = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2845, device=dev, use_muon=False, opt_mode="adamw"
    )

    tr_pipe = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        device=dev,
        seed=2846,
        auto_warmup_compile=False,
        init_actor_kl_ref=kl_init,
    )
    tr_ref = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        device=dev,
        seed=2846,
        auto_warmup_compile=False,
        init_actor_kl_ref=kl_init,
    )
    tr_pipe._enable_pipelined_sweep = True
    tr_ref._enable_pipelined_sweep = False

    cap_pipe: dict[str, np.ndarray] = {}
    cap_ref: dict[str, np.ndarray] = {}

    need_ema = (gen > critic_warmup_gens) and (rl_cfg.kl_ema_beta > 0.0)
    orig_pipe_post = tr_pipe._get_sweep_post_gae_pipelined_fn(need_ema, False)

    def _wrap_pipe(*args: Any, **kwargs: Any) -> Any:
        out = orig_pipe_post(*args, **kwargs)
        cap_pipe["ema"] = np.asarray(out[0], dtype=np.float32)
        cap_pipe["adv"] = np.asarray(out[2], dtype=np.float32)
        cap_pipe["v_state"] = np.asarray(out[9], dtype=np.float32)
        return out

    tr_pipe._sweep_pipe_post_cache[(need_ema, False)] = _wrap_pipe

    def _wrap_ref(orig_fn: Any) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            out = orig_fn(*args, **kwargs)
            cap_ref["ema"] = np.asarray(out[0], dtype=np.float32)
            cap_ref["adv"] = np.asarray(out[2], dtype=np.float32)
            cap_ref["v_state"] = np.asarray(out[9], dtype=np.float32)
            return out

        return _inner

    tr_ref._sweep_and_gae_full = _wrap_ref(tr_ref._sweep_and_gae_full)
    tr_ref._sweep_and_gae_no_ema = _wrap_ref(tr_ref._sweep_and_gae_no_ema)
    if tr_ref._sweep_and_gae_ema_compact is not None:
        tr_ref._sweep_and_gae_ema_compact = _wrap_ref(tr_ref._sweep_and_gae_ema_compact)
    if tr_ref._sweep_and_gae_ema_compact_sp is not None:
        tr_ref._sweep_and_gae_ema_compact_sp = _wrap_ref(tr_ref._sweep_and_gae_ema_compact_sp)

    pool_pipe = _MockFlatRawKPool(
        num_cohorts=2, batch_per_cohort=64, wire_version=wire_version, seed=2847
    )
    pool_ref = _MockFlatRawKPool(
        num_cohorts=2, batch_per_cohort=64, wire_version=wire_version, seed=2847
    )
    try:
        st_out_p, m_p = tr_pipe.run_generation(st_pipe, pool_pipe, gen=gen, league_opp=opp_p)
        st_out_r, m_r = tr_ref.run_generation(st_ref, pool_ref, gen=gen, league_opp=opp_p)
        assert tr_pipe._last_gen_used_pipelined_sweep, f"[{tag}] expected pipelined sweep active!"
        assert tr_pipe._last_gen_pipelined_groups == 4
        assert not tr_ref._last_gen_used_pipelined_sweep

        v_diff = float(np.max(np.abs(cap_pipe["v_state"] - cap_ref["v_state"])))
        ema_diff = float(np.max(np.abs(cap_pipe["ema"] - cap_ref["ema"])))
        adv_diff = float(np.max(np.abs(cap_pipe["adv"] - cap_ref["adv"])))
        assert v_diff <= 1.0e-6, f"[{tag}] v_state max_abs_diff={v_diff}"
        assert ema_diff <= 1.0e-6, f"[{tag}] ema_logp max_abs_diff={ema_diff}"
        assert adv_diff <= 1.0e-6, f"[{tag}] adv_td max_abs_diff={adv_diff}"
        if not need_ema:
            assert float(np.max(np.abs(cap_pipe["ema"]))) == 0.0

        max_actor_d = 0.0
        for k in st_out_p.actor:
            d = float(jnp.max(jnp.abs(st_out_p.actor[k] - st_out_r.actor[k])))
            max_actor_d = max(max_actor_d, d)
            assert d <= 1.0e-6, f"[{tag}] actor[{k}] max_abs_diff={d}"
        max_privq_d = 0.0
        for k in st_out_p.privq:
            d = float(jnp.max(jnp.abs(st_out_p.privq[k] - st_out_r.privq[k])))
            max_privq_d = max(max_privq_d, d)
            assert d <= 1.0e-6, f"[{tag}] privq[{k}] max_abs_diff={d}"
        checked_metrics = 0
        for mk in sorted(m_p):
            if mk.startswith(("actor/", "critic/")) and (mk in m_r):
                dm = abs(float(m_p[mk]) - float(m_r[mk]))
                assert dm <= 1.0e-6, f"[{tag}] metric[{mk}] differed: {dm}"
                checked_metrics += 1
        assert checked_metrics >= 3, (
            f"[{tag}] expected >=3 actor/critic metrics, got {checked_metrics}"
        )
        print(
            f"  [PARITY {tag}] v_diff={v_diff:.2e} ema_diff={ema_diff:.2e} "
            f"adv_diff={adv_diff:.2e} actor_diff={max_actor_d:.2e} privq_diff={max_privq_d:.2e} "
            f"metrics_checked={checked_metrics}"
        )
    finally:
        tr_pipe.close()
        tr_ref.close()


def test_4_pipelined_per_group_sweep_bit_exact_parity() -> None:
    """Prove bit-exact / <1e-6 parity for pipelined per-group sweep + fallback & warmup_compile."""
    # 4a. Phase-2A League flat_split_bf16 (v7.3 wire, edit_scorer, ref_reset_every=2)
    _assert_pipelined_vs_post_parity(
        tag="league_v7_edit_refreset",
        wire_version=7,
        readout_mode="edit_scorer",
        enable_s3_equiv=False,
        use_league=True,
        critic_warmup_gens=0,
        kl_ref_frozen_bc=False,
        ref_reset_every=2,
        gen=1,
    )
    # 4b. Self-play raw1_selfplay (v6 wire, per_tile readout, S3-equiv, frozen BC KL-ref)
    _assert_pipelined_vs_post_parity(
        tag="selfplay_v6_pertile_s3_frozenbc",
        wire_version=6,
        readout_mode="per_tile",
        enable_s3_equiv=True,
        use_league=False,
        critic_warmup_gens=0,
        kl_ref_frozen_bc=True,
        ref_reset_every=0,
        gen=1,
    )
    # 4c. Critic-warmup gen (need_actor_ema=False -> privq-only pipelined sweep)
    _assert_pipelined_vs_post_parity(
        tag="league_critic_warmup_no_ema",
        wire_version=7,
        readout_mode="edit_scorer",
        enable_s3_equiv=False,
        use_league=True,
        critic_warmup_gens=1,
        kl_ref_frozen_bc=False,
        ref_reset_every=0,
        gen=1,
    )

    # 4d. Safe fallback when use_q_boost=True (pure_v_sweep=False)
    a_cfg, q_cfg = _tiny_cfgs(wire_version=7)
    rl_qb = V72RlConfig(
        gens=2,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=True,
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=2851)
    qp = init_model_params(q_cfg, seed=2852)
    st_qb = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2853, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_qb = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_qb, pack_steps=2, device=dev, seed=2854, auto_warmup_compile=False
    )
    pool_qb = _MockFlatRawKPool(num_cohorts=2, batch_per_cohort=64, wire_version=7, seed=2855)
    try:
        assert not tr_qb._pure_v_sweep
        tr_qb.run_generation(st_qb, pool_qb, gen=1, league_opp=ap)
        assert not tr_qb._last_gen_used_pipelined_sweep
    finally:
        tr_qb.close()

    # 4e. Verify warmup_compile lowers & compiles lean b1/b2 + pipelined sweep cleanly on CPU
    rl_wu = V72RlConfig(
        gens=2,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )
    st_wu = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2857, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_wu = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_wu, pack_steps=2, device=dev, seed=2856, auto_warmup_compile=False
    )
    try:
        timings = tr_wu.warmup_compile(
            st_wu,
            league_opp=ap,
            use_host_partition=True,
            use_flat_rollout=True,
            use_flat_raw_k=True,
            flat_part_slices_fn=_make_part_slices,
            flat_part4_slices_fn=None,
            flat_raw_k_slices_fn=_make_raw_k_slices,
            has_raw_k_slot_views=True,
            force_on_cpu=True,
        )
        assert "compile_pipe_privq_group_s" in timings
        assert "compile_pipe_actor_ema_group_s" in timings
        assert "compile_sweep_post_gae_pipe_ema_s" in timings
    finally:
        tr_wu.close()
