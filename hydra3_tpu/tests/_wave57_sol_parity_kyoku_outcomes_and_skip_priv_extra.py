from __future__ import annotations

try:
    from _wave57_sol_parity_common import (
        SCORE_UNIT_PTS,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _accumulate_hero_kyoku_outcomes,
        _fast_cfgs,
        _put_one,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
        time,
    )
except ModuleNotFoundError:
    from tests._wave57_sol_parity_common import (
        SCORE_UNIT_PTS,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _accumulate_hero_kyoku_outcomes,
        _fast_cfgs,
        _put_one,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        os,
        time,
    )


def test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu() -> None:
    """Verify end-of-gen _accumulate_hero_kyoku_outcomes 0-diff, 512-batch league ring, & ds4*100."""
    rng = np.random.default_rng(5731)
    C, T, Bc = 4, 64, 128
    outs_kd = rng.random((C, T, Bc)) < 0.03
    outs_ds4_raw = np.zeros((C, T, Bc, 4), dtype=np.float32)
    kd_ron = np.zeros((C, T, Bc), dtype=np.uint8)
    kd_open = rng.integers(0, 16, size=(C, T, Bc), dtype=np.uint8)
    kd_dama = rng.integers(0, 16, size=(C, T, Bc), dtype=np.uint8)
    kd_hm = rng.random((C, T, Bc, 4)) < 0.75

    # Populate diverse Ron, double-Ron, triple-Ron, Tsumo, and mock-zero kyoku settlements.
    for c in range(C):
        for t in range(T):
            idx = np.flatnonzero(outs_kd[c, t])
            for k_i, lane in enumerate(idx.tolist()):
                mode = k_i % 5
                if mode == 0:  # 1v1 Ron
                    outs_ds4_raw[c, t, lane] = [80.0, 0.0, -80.0, 0.0]
                    kd_ron[c, t, lane] = 1
                elif mode == 1:  # double Ron
                    outs_ds4_raw[c, t, lane] = [39.0, 52.0, -91.0, 0.0]
                    kd_ron[c, t, lane] = 1
                elif mode == 2:  # triple Ron
                    outs_ds4_raw[c, t, lane] = [20.0, 30.0, 40.0, -90.0]
                    kd_ron[c, t, lane] = 1
                elif mode == 3:  # Tsumo (3 losers)
                    outs_ds4_raw[c, t, lane] = [80.0, -40.0, -20.0, -20.0]
                    kd_ron[c, t, lane] = 0
                else:  # mock-zero Ron fallback
                    outs_ds4_raw[c, t, lane] = [0.0, 0.0, 0.0, 0.0]
                    kd_ron[c, t, lane] = 1

    # Reference: per-tick _accumulate_hero_kyoku_outcomes (with * SCORE_UNIT_PTS)
    t_ref0 = time.perf_counter()
    ref_hk = ref_hf = ref_hd = 0
    ref_hdl = 0.0
    for c in range(C):
        for t in range(T):
            idx = np.flatnonzero(outs_kd[c, t])
            if idx.size > 0:
                hk, hf, hd, hdl = _accumulate_hero_kyoku_outcomes(
                    outs_ds4_raw[c, t, idx] * SCORE_UNIT_PTS,
                    kd_ron[c, t, idx] > 0,
                    kd_hm[c, t, idx],
                    kyoku_open_mask_kd=kd_open[c, t, idx],
                    kyoku_dama_win_mask_kd=kd_dama[c, t, idx],
                )
                ref_hk += hk
                ref_hf += hf
                ref_hd += hd
                ref_hdl += hdl
    ms_ref_kd = (time.perf_counter() - t_ref0) * 1000.0

    # Batched end-of-gen call directly on raw unscaled outs_ds4_raw (exact sign invariance!)
    t_bat0 = time.perf_counter()
    kd_flat = np.flatnonzero(outs_kd.reshape(-1))
    bat_hk, bat_hf, bat_hd, bat_hdl = _accumulate_hero_kyoku_outcomes(
        outs_ds4_raw.reshape(-1, 4)[kd_flat],
        kd_ron.reshape(-1)[kd_flat] > 0,
        kd_hm.reshape(-1, 4)[kd_flat],
        kyoku_open_mask_kd=kd_open.reshape(-1)[kd_flat],
        kyoku_dama_win_mask_kd=kd_dama.reshape(-1)[kd_flat],
    )
    ms_bat_kd = (time.perf_counter() - t_bat0) * 1000.0
    assert (bat_hk, bat_hf, bat_hd, bat_hdl) == (ref_hk, ref_hf, ref_hd, ref_hdl), (
        f"Batched kyoku mismatch: {(bat_hk, bat_hf, bat_hd, bat_hdl)} vs "
        f"{(ref_hk, ref_hf, ref_hd, ref_hdl)}"
    )

    # Verify TPU _scale_ds4_pts exact 0.00e+00 parity vs host np.multiply(..., SCORE_UNIT_PTS)
    a_cfg, q_cfg = _fast_cfgs(wire_version=7)
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=128,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=4, device=dev, seed=5732, auto_warmup_compile=False
    )
    try:
        ds4_in = rng.standard_normal((8, 128, 4)).astype(np.float32)
        ds4_host = np.empty_like(ds4_in)
        np.multiply(ds4_in, SCORE_UNIT_PTS, out=ds4_host)
        ds4_tpu = np.asarray(tr._scale_ds4_pts(_put_one(ds4_in, tr._sharding, is_cpu=True)))
        assert np.array_equal(ds4_tpu, ds4_host), "TPU ds4 * 100.0 not bitwise exact"

        # Verify 512-batch pre-sampled _sample_league_tables: distribution, quad roll, & RNG reset!
        tr._league_rng = np.random.default_rng(5733)
        hms_a: list[np.ndarray] = []
        soss_a: list[np.ndarray] = []
        t_lg0 = time.perf_counter()
        for _ in range(400):
            hm_i, sos_i = tr._sample_league_tables(
                2, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=False
            )
            hms_a.append(hm_i)
            soss_a.append(sos_i)
        ms_lg = (time.perf_counter() - t_lg0) * 1000.0
        hm_cat_a = np.concatenate(hms_a, axis=0)
        sos_cat_a = np.concatenate(soss_a, axis=0)
        assert np.array_equal(hm_cat_a, sos_cat_a == -1)

        # Resetting _league_rng MUST invalidate the 512-batch cache and reproduce 100% identically!
        tr._league_rng = np.random.default_rng(5733)
        hms_b = [
            tr._sample_league_tables(2, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=False)
            for _ in range(400)
        ]
        assert np.array_equal(hm_cat_a, np.concatenate([x[0] for x in hms_b], axis=0))
        assert np.array_equal(sos_cat_a, np.concatenate([x[1] for x in hms_b], axis=0))

        # Check CRN quad alignment rolling invariant: row k == np.roll(row 0, k)
        hm_q, sos_q = tr._sample_league_tables(
            4, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=True
        )
        for k in range(4):
            assert np.array_equal(sos_q[k], np.roll(sos_q[0], k))
            assert np.array_equal(hm_q[k], sos_q[k] == -1)

        # Check exact statistical mix on 8,000 tables (0.60, 0.25, 0.05, 0.10)
        hm_stat, _ = tr._sample_league_tables(8000, 3, palette=(0, 1, 2), opp_mass=1.0)
        n_opps = np.sum(~hm_stat, axis=1)
        emp = np.array([float(np.mean(n_opps == k)) for k in range(4)])
        exp = np.array([0.60, 0.25, 0.05, 0.10])
        assert float(np.max(np.abs(emp - exp))) < 0.02, f"Mix drift: emp={emp} vs exp={exp}"
        print(
            "[PASS] test_e_batched_kyoku_outcomes_league_ring_and_ds4_tpu "
            f"(kyoku 0-diff: batched={ms_bat_kd:.2f} ms vs per_tick={ms_ref_kd:.2f} ms "
            f"[{ms_ref_kd / max(ms_bat_kd, 1e-6):.1f}x], 400x league_sample={ms_lg:.2f} ms)"
        )
    finally:
        tr.close()


def test_f_skip_priv_extra_pure_tv_parity_and_guards() -> None:
    """Verify skip_priv_extra=True exact 0.00e+00 actor & critic parity + reading-target guard."""
    import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    T = 16
    K = 8
    wire_v = 7
    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v)

    rl_pure_tv = V72RlConfig(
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
        tv_critic_cap=512,
        tv_batch_size=32,
        tv_min_fill=32,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        tv_c_train=0.30,
        tv_p_calib=0.30,
        fork_max_count=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5741)
    qp = init_model_params(q_cfg, seed=5742)
    opp0 = init_model_params(a_cfg, seed=5743)
    st_skip = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5744, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_keep = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5744, device=dev, use_muon=False, opt_mode="adamw"
    )

    tr_skip = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_pure_tv, pack_steps=K, device=dev, seed=5745, auto_warmup_compile=False
    )
    tr_keep = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_pure_tv, pack_steps=K, device=dev, seed=5745, auto_warmup_compile=False
    )
    try:
        assert tr_skip._can_skip_crit_slab_pure_tv is True
        assert tr_skip._use_reading_target is False
        # Pre-fill both TV rings identically past tv_min_fill=32 so skip_crit_slab activates on Gen 1!
        for tr_cur in (tr_skip, tr_keep):
            assert tr_cur._tv_ring is not None
            tr_cur._tv_ring.v_fill = 64
            tr_cur._tv_ring.v_ptr = 64
            tr_cur._tv_ring.v_committed_total = 64
            tr_cur._tv_ring._v_dirty_count = 64
            tr_cur._tv_ring.v_rk4[:64, :, 0] = 1.0
            tr_cur._tv_ring.v_ret[:64] = 1.0

        # Force tr_keep to keep priv_extra_bf16 while still skipping crit_slab (via _get_stack_and_pack wrapper)
        orig_pack_keep = tr_keep._get_stack_and_pack_raw_groups_flat_fn

        def _force_keep_priv(*args: Any, **kwargs: Any) -> Any:
            kwargs["skip_priv_extra"] = False
            return orig_pack_keep(*args, **kwargs)

        tr_keep._get_stack_and_pack_raw_groups_flat_fn = _force_keep_priv  # type: ignore[method-assign]

        pool_s = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5746,
            wire_version=wire_v,
        )
        pool_k = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5746,
            wire_version=wire_v,
        )

        st_out_s, m_s = tr_skip.run_generation(st_skip, pool_s, gen=1, league_opp=opp0)
        st_out_k, m_k = tr_keep.run_generation(st_keep, pool_k, gen=1, league_opp=opp0)
        assert tr_skip._last_gen_used_pipelined_sweep is True
        assert tr_skip._last_gen_skipped_priv_extra is True
        assert tr_keep._last_gen_skipped_priv_extra is False
        assert m_s["nonfinite"] == 0.0 and m_k["nonfinite"] == 0.0

        max_a = max(
            float(jnp.max(jnp.abs(st_out_s.actor[k] - st_out_k.actor[k]))) for k in st_out_s.actor
        )
        max_q = max(
            float(jnp.max(jnp.abs(st_out_s.privq[k] - st_out_k.privq[k]))) for k in st_out_s.privq
        )
        assert max_a == 0.0, f"skip_priv_extra actor weight diff={max_a}"
        assert max_q == 0.0, f"skip_priv_extra privq weight diff={max_q}"

        # Verify warmup_compile pre-lowers nopriv pack, sweep, actor, and scale_ds4_pts cleanly!
        orig_strag = tr_skip._b_strag
        tr_skip._b_strag = 0
        try:
            timings = tr_skip.warmup_compile(
                st_out_s,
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
        finally:
            tr_skip._b_strag = orig_strag
        assert "compile_stack_and_pack_raw_groups_nopriv_s" in timings
        assert "compile_sweep_post_gae_pipe_ema_noslab_s" in timings
        assert "compile_actor_mb_step_nopriv_s" in timings
        assert "compile_scale_ds4_pts_s" in timings

        # Verify safety guard: when reading_target_weight > 0.0, priv_extra_bf16 MUST NOT be skipped!
        rl_rt = V72RlConfig(
            **{
                **rl_pure_tv.__dict__,
                "reading_target_weight": 0.05,
            }
        )
        tr_rt = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_rt, pack_steps=K, device=dev, seed=5747, auto_warmup_compile=False
        )
        try:
            assert tr_rt._use_reading_target is True
            assert tr_rt._tv_ring is not None
            tr_rt._tv_ring.v_fill = 64
            tr_rt._tv_ring.v_ptr = 64
            tr_rt._tv_ring.v_committed_total = 64
            tr_rt._tv_ring._v_dirty_count = 64
            tr_rt._tv_ring.v_rk4[:64, :, 0] = 1.0
            tr_rt._tv_ring.v_ret[:64] = 1.0
            st_rt = make_initial_train_state(
                ap, qp, a_cfg, q_cfg, seed=5750, device=dev, use_muon=False, opt_mode="adamw"
            )
            pool_rt = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5751,
                wire_version=wire_v,
            )
            _, m_rt = tr_rt.run_generation(st_rt, pool_rt, gen=1, league_opp=opp0)
            assert tr_rt._last_gen_skipped_priv_extra is False
            assert m_rt["nonfinite"] == 0.0
        finally:
            tr_rt.close()

        print(
            "[PASS] test_f_skip_priv_extra_pure_tv_parity_and_guards "
            f"(actor_diff={max_a:.2e}, privq_diff={max_q:.2e}, reading_guard=OK, warmup_nopriv=OK)"
        )
    finally:
        tr_skip.close()
        tr_keep.close()
