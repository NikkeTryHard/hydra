from __future__ import annotations

try:
    from _wave57_sol_parity_common import (
        Any,
        Hydra3TpuTrainer,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _prep_south4_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
    )
except ModuleNotFoundError:
    from tests._wave57_sol_parity_common import (
        Any,
        Hydra3TpuTrainer,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        _assert_tv_rings_bit_exact,
        _prep_south4_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
    )


def test_h_phase2b_all_arms_wave57_sol_integration() -> None:
    """Verify combined Phase-2B Arm A through Wave-57 SOL + TvHostRingBridge wire_version=8 parity."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    T = 8
    K = 4
    wire_v = 8

    # Part 1: Arm A combined Phase-2B E2E through Wave-57 SOL stack
    # (wire_version=8 + retro_event_pool + retro_event_residual + critic_assign4x4
    #  + single_interv_eps=0.25 + rb_gate_kappa=0.0 + Pure-TV skip_priv_extra + 1-barrier)
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_v,
        readout_mode="edit_scorer",
        enable_event_gru=True,
        retro_event_pool=True,
        retro_event_residual=True,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_v,
        readout_mode="edit_scorer",
        enable_event_gru=True,
        retro_event_pool=True,
        retro_event_residual=True,
        critic_assign4x4=True,
        is_priv_qcritic=True,
    )
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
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
        critic_rollout_weight=0.0,
        critic_replay_gens=0,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=16,
        tv_min_fill=1,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        tv_c_train=0.50,
        tv_p_calib=0.50,
        fork_max_count=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
        wire_version=wire_v,
        single_interv_eps=0.25,
        rb_gate_kappa=0.0,
    )

    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5801)
    qp = init_model_params(q_cfg, seed=5802)
    opp0 = jax.device_put(init_model_params(a_cfg, seed=5803), dev)
    st = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5804, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5805, auto_warmup_compile=False
    )
    try:
        assert tr._tv_ring is not None
        assert tr._tv_ring._cpp_bridge is not None
        assert tr._tv_ring._cpp_bridge.is_pool_bound
        assert tr._tv_ring._cpp_bridge.is_rings_bound
        assert tr._tv_ring.v_tok_ext is not None
        assert tr._tv_ring.v_tok_ext.shape == (tr._tv_ring.cap, 39, 16)
        assert tr._tv_ring.v_ch_cf is None
        assert tr._tv_ring.u_ch_cf is None
        assert tr._tv_ring.v_fill == 0

        timings = tr.warmup_compile(
            st,
            league_opp=opp0,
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
        for req_key in (
            "compile_rollout_league_flat_split_bf16_s",
            "compile_stack_and_pack_raw_groups_nopriv_s",
            "compile_sweep_post_gae_pipe_ema_noslab_s",
            "compile_actor_mb_step_nopriv_s",
            "compile_si_begin_segment_s",
            "compile_si_reset_tables_s",
            "compile_si_update_chunk_s",
            "compile_si_concat_cohorts_s",
        ):
            assert req_key in timings, (
                f"Missing warmup_compile key {req_key}; got {sorted(timings)}"
            )

        pool = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5806,
            wire_version=wire_v,
        )
        _prep_south4_pool(
            pool,
            num_cohorts=C,
            batch_per_cohort=Bc,
            seed_base=58000,
            warmup_steps=72,
        )

        metrics_by_gen: dict[int, dict[str, Any]] = {}
        skip_priv_by_gen: dict[int, bool] = {}
        for gen_i in (1, 2):
            st, m = tr.run_generation(st, pool, gen=gen_i, league_opp=opp0)
            metrics_by_gen[gen_i] = m
            skip_priv_by_gen[gen_i] = tr._last_gen_skipped_priv_extra
            assert tr._last_gen_used_1barrier_step_pack is True, (
                f"gen {gen_i}: expected 1-barrier step_encode_and_pack_flat_split"
            )
            assert tr._last_gen_used_pipelined_sweep is True, (
                f"gen {gen_i}: expected pipelined sweep ON"
            )
            assert tr._pure_v_sweep is True, f"gen {gen_i}: expected _pure_v_sweep=True"
            assert m["nonfinite"] == 0.0, f"gen {gen_i}: nonfinite={m['nonfinite']}"
            assert 0.0 < m["si_w_traj_max"] <= (4.0 / 3.0) + 1.0e-5, (
                f"gen {gen_i}: si_w_traj_max={m['si_w_traj_max']}"
            )
            assert m["si_ess_frac"] >= 0.75 - 1.0e-4, f"gen {gen_i}: si_ess_frac={m['si_ess_frac']}"
            assert (
                tr._tv_ring._cpp_bridge is not None
                and tr._tv_ring._cpp_bridge.is_pool_bound
                and tr._tv_ring._cpp_bridge.is_rings_bound
            )
            assert tr._tv_ring.v_tok_ext is not None and tr._tv_ring.v_tok_ext.shape[-1] == 16
            assert all(bool(jnp.all(jnp.isfinite(v))) for v in st.actor.values()), (
                f"gen {gen_i}: non-finite actor weight"
            )
            assert all(bool(jnp.all(jnp.isfinite(v))) for v in st.privq.values()), (
                f"gen {gen_i}: non-finite privq weight"
            )
            if gen_i == 1:
                assert tr._tv_ring.pending_count() > 0 or tr._tv_ring.v_fill > 0, (
                    "gen 1 must capture TV snapshots into TvHostRingBridge"
                )
                assert tr._last_gen_skipped_priv_extra is False, (
                    f"gen 1 expected pre-TV full slab (v_fill={tr._tv_ring.v_fill})"
                )
            else:
                assert tr._tv_ring.v_fill >= tr._tv_min_fill, (
                    f"gen 2 must cross _tv_min_fill={tr._tv_min_fill}, got v_fill={tr._tv_ring.v_fill}"
                )
                assert tr._last_gen_skipped_priv_extra is True, (
                    f"gen 2 must flip skip_crit_slab & skip_priv_extra=True "
                    f"(v_fill={tr._tv_ring.v_fill}, tv_min_fill={tr._tv_min_fill})"
                )

        assert int(np.count_nonzero(tr._tv_ring.v_tok_ext[: tr._tv_ring.v_fill])) > 0, (
            "Expected non-zero wire_version=8 v_tok_ext rows committed via TvHostRingBridge"
        )
        m2 = metrics_by_gen[2]
        print(
            "[PASS] test_h_phase2b_arm_a_wave57_sol "
            f"(v_fill={tr._tv_ring.v_fill}, skip_priv={skip_priv_by_gen[1]}->{skip_priv_by_gen[2]}, "
            f"si_w_max={m2['si_w_traj_max']:.4f}, si_ess={m2['si_ess_frac']:.4f}, "
            f"warmup_s={timings.get('total_s', 0.0):.2f})"
        )
    finally:
        tr.close()

    # Part 2: Direct TvHostRingBridge wire_version=8 (tok_ext [cap, 39, 16], ch_cand_feat=None)
    # capture+commit 0.00e+00 bitwise parity vs bridge-disabled ring (single + multi-utility)
    u4_def = np.array([1.0, 0.25, -0.35, -0.90], dtype=np.float32)
    mu_table = np.array(
        [
            [1.0, 0.25, -0.35, -0.90],
            [0.9, 0.40, -0.10, -1.20],
            [1.5, 0.00, -0.50, -1.00],
            [0.6, 0.30, 0.10, -1.00],
        ],
        dtype=np.float32,
    )
    bc_ar = np.arange(Bc, dtype=np.int32)
    for mu_mode in (False, True):
        pool_v8 = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5810 + int(mu_mode),
            wire_version=wire_v,
        )
        _prep_south4_pool(
            pool_v8,
            num_cohorts=C,
            batch_per_cohort=Bc,
            seed_base=58100 + int(mu_mode) * 997,
            warmup_steps=46,
        )
        r_bridge = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5811,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=True,
        )
        r_legacy = TerminalVerifiedRing(
            C,
            Bc,
            u4_def,
            capacity=256,
            unif_eval_cap=256,
            seed=5811,
            p_calib=0.75,
            c_tv=0.75,
            crn_group=1,
            wire_version=wire_v,
            multi_utility=mu_mode,
            uniform_train=True,
            use_cpp_bridge=False,
        )
        assert (
            r_bridge._cpp_bridge is not None
            and r_bridge._cpp_bridge.is_pool_bound
            and r_bridge._cpp_bridge.is_rings_bound
        )
        assert r_legacy._cpp_bridge is None
        assert r_bridge.v_tok_ext is not None and r_bridge.v_tok_ext.shape == (256, 39, 16)
        assert r_bridge.u_tok_ext is not None and r_bridge.u_tok_ext.shape == (256, 39, 16)
        assert r_bridge.v_ch_cf is None and r_bridge.u_ch_cf is None
        assert r_bridge._pool_ch_cf is None
        assert r_legacy.v_ch_cf is None and r_legacy.u_ch_cf is None

        # Exercise -1 free-slot exhaustion grow+rebind retry on wire_version=8 too
        init_pool_cap = r_bridge._pool_cap
        r_bridge._free_top = 2
        r_legacy._free_top = 2

        mu_rng = np.random.default_rng(5812)
        prof_by_c = [mu_rng.integers(0, 4, size=(Bc, 4), dtype=np.int32) for _ in range(C)]
        hero_rng = np.random.default_rng(5813)

        for t_i in range(24):
            for c_i in range(C):
                v = pool_v8.views(c_i)
                lc = np.maximum(np.asarray(v["legal_counts"], dtype=np.int32), 1)
                ch = ((bc_ar + t_i * 3 + c_i) % lc).astype(np.int32)
                hmask = hero_rng.random(Bc) < 0.80
                prof_arg = prof_by_c[c_i] if mu_mode else None
                tab_arg = mu_table if mu_mode else None
                n_b = r_bridge.capture_uniform_cpp_into(
                    pool_v8,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                n_l = r_legacy.capture_uniform_cpp_into(
                    pool_v8,
                    c_i,
                    ch,
                    hero_mask=hmask,
                    u4_seat_prof_c=prof_arg,
                    mu_u4_table=tab_arg,
                )
                assert n_b == n_l, f"v8 mu={mu_mode} t={t_i} c={c_i}: n_sel {n_b} != {n_l}"
                act = np.asarray(v["cand_action_id_bk"][bc_ar, ch], dtype=np.int32)
                pool_v8.step_and_encode(c_i, act, True, True, skip_compact=True)
                vn = pool_v8.views(c_i)
                td = np.asarray(vn["term_done"], dtype=np.bool_)
                if bool(np.any(td)):
                    rk4 = np.asarray(vn["term_rank4"], dtype=np.int32)
                    c_b = r_bridge.commit_terminals(c_i, td, rk4)
                    c_l = r_legacy.commit_terminals(c_i, td, rk4)
                    assert c_b == c_l, f"v8 mu={mu_mode} t={t_i} c={c_i}: commit {c_b} != {c_l}"

        synth_rk4 = np.tile(np.array([[2, 0, 3, 1]], dtype=np.int32), (Bc, 1))
        all_td = np.ones((Bc,), dtype=np.bool_)
        for c_i in range(C):
            assert r_bridge.commit_terminals(c_i, all_td, synth_rk4) == r_legacy.commit_terminals(
                c_i, all_td, synth_rk4
            )
        assert r_bridge._pool_cap > init_pool_cap, "Expected v8 -1 free-slot grow+rebind retry"
        assert r_bridge.v_committed_total > r_bridge.cap
        assert r_bridge.u_committed_total > r_bridge.unif_cap
        assert int(np.count_nonzero(r_bridge.v_tok_ext)) > 0
        assert int(np.count_nonzero(r_bridge.u_tok_ext)) > 0
        _assert_tv_rings_bit_exact(r_bridge, r_legacy, tag=f"tv_bridge_v8_mu={mu_mode}")

    print(
        "[PASS] test_h_phase2b_all_arms_wave57_sol_integration "
        "(Arm A 2-gen + TvHostRingBridge wire_version=8 0.00e+00 bitwise parity)"
    )
