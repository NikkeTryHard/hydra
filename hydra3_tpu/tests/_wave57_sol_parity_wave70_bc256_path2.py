from __future__ import annotations

try:
    from _wave57_sol_parity_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _block_if_not_ready,
        _fast_cfgs,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        os,
    )
except ModuleNotFoundError:
    from tests._wave57_sol_parity_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _block_if_not_ready,
        _fast_cfgs,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        os,
    )


def test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile() -> None:
    """Verify Wave-70 Pass-5: Path-2 Bc=256 3-opp parity + zero-recompile overflow warmup."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    # Wave-65-Audit P2-5: _block_if_not_ready(None) fast-path must be a safe no-op.
    _block_if_not_ready(None)

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 256
    C = 2
    T = 16
    K = 8  # Path-2: Bc=256, K=8 -> K_pipe=2, B_pipe=512, B_micro=2048
    wire_v = 7
    dev = jax.devices()[0]
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)
    ap = init_model_params(a_cfg, seed=7001)
    qp = init_model_params(q_cfg, seed=7002)
    opps_3 = [init_model_params(a_cfg, seed=7003 + i) for i in range(3)]

    rl_path2 = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=4,
        tv_critic_cap=512,
        tv_batch_size=32,
        tv_min_fill=32,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        tv_c_train=0.40,
        tv_p_calib=0.40,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )

    st_f = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=7010, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_r = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=7010, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_f = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_path2, pack_steps=K, device=dev, seed=7011, auto_warmup_compile=False
    )
    tr_r = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_path2, pack_steps=K, device=dev, seed=7011, auto_warmup_compile=False
    )
    prev_disable_env = os.environ.get("HYDRA3_DISABLE_1BARRIER_STEP_PACK")
    try:
        # (a) Verify Path-2 Bc=256 geometry & zero-hero-overflow capacities
        assert tr_f._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 2, (
            f"Expected K_pipe=2 for Bc=256, K=8; got "
            f"{tr_f._resolve_pipe_k(can_pipeline=True, pipe_mode='flat_split_bf16')}"
        )
        assert tr_f._b_hero_3 == 256, f"Expected _b_hero_3==256 (0% hero ovf), got {tr_f._b_hero_3}"
        assert tr_f._b_hero in (252, 256), f"Expected _b_hero in (252, 256), got {tr_f._b_hero}"
        assert K * Bc == 2048
        assert (C * 512) // K == 128

        pool_f = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=7012,
            wire_version=wire_v,
        )
        pool_r = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=7012,
            wire_version=wire_v,
        )
        os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = "0"
        st_f, m_f = tr_f.run_generation(st_f, pool_f, gen=1, league_pool=opps_3)
        os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = "1"
        st_r, m_r = tr_r.run_generation(st_r, pool_r, gen=1, league_pool=opps_3)

        assert tr_f._last_gen_used_1barrier_3opp_step_pack is True
        assert tr_f._last_gen_used_pipelined_sweep is True
        assert tr_f._last_gen_pipelined_k == 2
        assert tr_r._last_gen_used_1barrier_3opp_step_pack is False
        assert tr_r._last_gen_used_pipelined_sweep is True
        assert m_f["nonfinite"] == 0.0 and m_r["nonfinite"] == 0.0

        actor_diff = max(float(jnp.max(jnp.abs(st_f.actor[k] - st_r.actor[k]))) for k in st_f.actor)
        privq_diff = max(float(jnp.max(jnp.abs(st_f.privq[k] - st_r.privq[k]))) for k in st_f.privq)
        assert actor_diff == 0.0, f"Path-2 Bc=256 1-barrier actor diff={actor_diff}"
        assert privq_diff == 0.0, f"Path-2 Bc=256 1-barrier privq diff={privq_diff}"
        assert tr_f._tv_ring is not None and tr_r._tv_ring is not None
        _assert_tv_rings_bit_exact(tr_f._tv_ring, tr_r._tv_ring, tag="w70_bc256_path2")
        print(
            "  [PASS-a] Path-2 Bc=256 C=2 T=16 K=8 (K_pipe=2, B_pipe=512, "
            f"_b_hero_3={tr_f._b_hero_3}, _b_hero={tr_f._b_hero}, "
            "1-barrier vs 2-barrier diff=0.00e+00)"
        )
    finally:
        if prev_disable_env is None:
            os.environ.pop("HYDRA3_DISABLE_1BARRIER_STEP_PACK", None)
        else:
            os.environ["HYDRA3_DISABLE_1BARRIER_STEP_PACK"] = prev_disable_env
        tr_f.close()
        tr_r.close()

    # (b) Verify warmup_compile pre-warms full_w8 + ovf_merge_slot + ovf_pad_lp + _actor_ro
    # and delivers ZERO mid-run cache misses & ZERO lazy _pack_actor_ro calls on forced multi_slot_ovf!
    rl_ovf = V72RlConfig(
        gens=1,
        batch_per_cohort=128,
        num_cohorts=2,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.70, 0.10, 0.05, 0.15),
    )
    st_w = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=7020, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr_w = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_ovf, pack_steps=4, device=dev, seed=7021, auto_warmup_compile=False
    )
    try:
        # Install a lightweight spy _pack_actor_ro to prove warmup_compile pre-packs & caches
        # state.actor so run_generation never lazily calls _pack_actor_ro during overflow ticks.
        pack_ro_calls = 0
        orig_pack_actor_ro = tr_w._pack_actor_ro

        def _spy_pack_actor_ro(p: dict[str, jax.Array]) -> dict[str, jax.Array]:
            nonlocal pack_ro_calls
            pack_ro_calls += 1
            if orig_pack_actor_ro is not None:
                return orig_pack_actor_ro(p)
            return p

        tr_w._pack_actor_ro = _spy_pack_actor_ro
        assert tr_w._rollout_step_league_full_w8._cache_size() == 0
        assert tr_w._ovf_merge_slot._cache_size() == 0
        assert tr_w._ovf_pad_lp._cache_size() == 0

        orig_strag = tr_w._b_strag
        tr_w._b_strag = 0
        try:
            timings = tr_w.warmup_compile(
                st_w,
                league_opp=opps_3[0],
                use_host_partition=True,
                use_flat_rollout=True,
                use_flat_raw_k=True,
                flat_part_slices_fn=mext.flat_part_slices,
                flat_part4_slices_fn=mext.flat_part4_slices,
                flat_raw_k_slices_fn=mext.flat_raw_k_slices,
                has_raw_k_slot_views=True,
                use_flat_rollout_split=True,
                force_on_cpu=True,
            )
        finally:
            tr_w._b_strag = orig_strag

        assert "compile_rollout_league_full_s" in timings
        assert "compile_ovf_merge_slot_s" in timings
        assert "compile_ovf_pad_lp_s" in timings
        assert "prime_ovf_dispatch_s" in timings
        assert tr_w._actor_ro_cache is not None and tr_w._actor_ro_cache[0] is st_w.actor
        assert pack_ro_calls == 1, f"Expected 1 warmup _pack_actor_ro call, got {pack_ro_calls}"

        full_cs_before = tr_w._rollout_step_league_full_w8._cache_size()
        merge_cs_before = tr_w._ovf_merge_slot._cache_size()
        pad_cs_before = tr_w._ovf_pad_lp._cache_size()
        assert full_cs_before == 1, f"Expected full_w8 cache_size==1, got {full_cs_before}"
        assert merge_cs_before == 1, f"Expected ovf_merge_slot cache_size==1, got {merge_cs_before}"
        assert pad_cs_before == 1, f"Expected ovf_pad_lp cache_size==1, got {pad_cs_before}"

        # Force every tick through multi_slot_ovf / full_league_ovf (valid positive 24-aligned cap
        # far below E[n_hero]~107 on Bc=128) and verify 0 mid-run cache misses & 0 lazy actor packs.
        tr_w._b_hero_3 = 24
        tr_w._b_hero = 24
        pool_ovf = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=128,
            num_cohorts=2,
            num_threads=2,
            seed=7022,
            wire_version=wire_v,
        )
        # Count _pack_actor_ro calls for state.actor only (opp slots pack once upfront pre-rollout).
        actor_pack_during_roll = 0
        orig_with_ro = tr_w._with_actor_ro

        def _spy_with_actor_ro(p: dict[str, jax.Array], *, cache_kind: str = "") -> Any:
            nonlocal actor_pack_during_roll
            if cache_kind == "actor" and (
                tr_w._actor_ro_cache is None or tr_w._actor_ro_cache[0] is not p
            ):
                actor_pack_during_roll += 1
            return orig_with_ro(p, cache_kind=cache_kind)

        tr_w._with_actor_ro = _spy_with_actor_ro  # type: ignore[method-assign]
        _, m_ovf = tr_w.run_generation(st_w, pool_ovf, gen=1, league_pool=opps_3)
        assert m_ovf["nonfinite"] == 0.0
        assert actor_pack_during_roll == 0, (
            f"Expected 0 lazy _actor_ro packs during forced overflow gen, got {actor_pack_during_roll}"
        )
        assert tr_w._rollout_step_league_full_w8._cache_size() == full_cs_before, (
            "Mid-run cache miss on _rollout_step_league_full_w8 during forced overflow!"
        )
        assert tr_w._ovf_merge_slot._cache_size() == merge_cs_before, (
            "Mid-run cache miss on _ovf_merge_slot during forced overflow!"
        )
        assert tr_w._ovf_pad_lp._cache_size() == pad_cs_before, (
            "Mid-run cache miss on _ovf_pad_lp during forced overflow!"
        )
        print(
            "  [PASS-b] warmup_compile zero-recompile overflow priming "
            f"(full_w8/merge/pad cache_size={full_cs_before}/{merge_cs_before}/{pad_cs_before} "
            f"-> unchanged across forced multi_slot_ovf, lazy_actor_ro_packs=0, "
            f"prime_s={timings['prime_ovf_dispatch_s']:.3f})"
        )
    finally:
        tr_w.close()
    print("[PASS] test_j_wave70_pass5_bc256_path2_and_zero_ovf_recompile")
