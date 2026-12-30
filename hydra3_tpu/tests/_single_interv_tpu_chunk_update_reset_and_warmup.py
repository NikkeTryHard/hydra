from __future__ import annotations

from ._h3_si_common import (
    Any,
    SingleIntervConfig,
    TableExplorationState,
    init_table_exploration_state,
    jax,
    jnp,
    json,
    np,
    sample_single_intervention_dense_bk,
)
from ._single_interv_tpu_guards_state_and_gate_detector import (
    _make_empty_batch,
    _probs_to_logp,
    _set_cand,
)


def test_phase2b_chunk_update_and_concat_hlo_and_parity() -> None:
    """Phase-2B (C=2, T=1024, Bc=128, K_stage=4): <=20 concat leaves, <50 KiB HLO, 0.00e+00 parity."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.trainer import Hydra3TpuTrainer, SingleIntervStepRec

    C, T, Bc, K = 2, 1024, 128, 8
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    rl_p2b = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        single_interv_eps=0.25,
        rb_gate_kappa=0.25,
        wire_version=6,
    )
    dev = jax.devices()[0]
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_p2b, pack_steps=K, device=dev, seed=5601, auto_warmup_compile=False
    )
    try:
        assert not hasattr(tr, "_stack_si_raw_fn"), (
            "Legacy 14,338-leaf _stack_si_raw_fn must be gone"
        )
        K_stage = tr._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16")
        assert K_stage == 4, f"Expected Phase-2B K_stage=4, got {K_stage}"
        K_si = tr._resolve_si_chunk_k(K_stage)
        assert K_si == 4, f"Expected K_si=4, got {K_si}"

        sh = jax.sharding.SingleDeviceSharding(dev)

        def _sds(shape: tuple[int, ...], dtype: Any) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, jnp.dtype(dtype), sharding=sh)

        step_sds = SingleIntervStepRec(
            log_d_after=_sds((Bc,), jnp.float32),
            log_alpha_seg_l=_sds((Bc,), jnp.float32),
            w_prefix_before=_sds((Bc,), jnp.float32),
            gate_g01_u8=_sds((Bc, 32), jnp.uint8),
            cat_id_i8=_sds((Bc,), jnp.int8),
            elig_mask=_sds((Bc,), jnp.bool_),
            trigger_now=_sds((Bc,), jnp.bool_),
        )
        buf_sds = SingleIntervStepRec(
            log_d_after=_sds((T, Bc), jnp.float32),
            log_alpha_seg_l=_sds((T, Bc), jnp.float32),
            w_prefix_before=_sds((T, Bc), jnp.float32),
            gate_g01_u8=_sds((T, Bc, 32), jnp.uint8),
            cat_id_i8=_sds((T, Bc), jnp.int8),
            elig_mask=_sds((T, Bc), jnp.bool_),
            trigger_now=_sds((T, Bc), jnp.bool_),
        )
        spent_sds = tuple(_sds((Bc,), jnp.bool_) for _ in range(C))
        bufs_sds = tuple(buf_sds for _ in range(C))

        # 1. Verify si_concat_cohorts has <= 20 leaves (16) and < 50 KiB StableHLO at full Phase-2B scale.
        concat_leaves = len(jax.tree.leaves((bufs_sds, spent_sds)))
        assert concat_leaves <= 20, f"si_concat_cohorts leaf count {concat_leaves} > 20"
        lo_concat = tr._si_concat_cohorts_fn.lower(bufs_sds, spent_sds)
        concat_hlo_bytes = len(lo_concat.as_text("stablehlo").encode("utf-8"))
        assert concat_hlo_bytes < 50 * 1024, (
            f"si_concat_cohorts StableHLO too big: {concat_hlo_bytes} B"
        )

        # 2. Verify si_update_chunk has 36 tiny leaves (7 buf + 28 chunk + 1 start) and < 50 KiB StableHLO.
        upd_fn = tr._get_si_update_chunk_fn(K_si)
        chunk_sds = tuple(step_sds for _ in range(K_si))
        s_i32 = _sds((), jnp.int32)
        upd_leaves = len(jax.tree.leaves((buf_sds, chunk_sds, s_i32)))
        assert upd_leaves == 7 + 7 * K_si + 1, f"Unexpected si_update_chunk leaves: {upd_leaves}"
        lo_upd = upd_fn.lower(buf_sds, chunk_sds, s_i32)
        upd_hlo_bytes = len(lo_upd.as_text("stablehlo").encode("utf-8"))
        assert upd_hlo_bytes < 50 * 1024, f"si_update_chunk StableHLO too big: {upd_hlo_bytes} B"
        print(
            f"[SI-HLO Phase-2B C={C} T={T} Bc={Bc} K_stage={K_si}] "
            f"concat: {concat_leaves} leaves, {concat_hlo_bytes} B StableHLO; "
            f"update_chunk: {upd_leaves} leaves, {upd_hlo_bytes} B StableHLO"
        )

        # 3. Bit-exact 0.00e+00 parity vs naive jnp.stack on ALL 8 SingleIntervRawAll fields!
        rng = np.random.default_rng(5602)
        T_par = 16
        rl_par = V72RlConfig(
            **{**rl_p2b.__dict__, "horizon": T_par},
        )
        tr_par = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_par, pack_steps=4, device=dev, seed=5603, auto_warmup_compile=False
        )
        try:
            tr_par._ensure_si_cohort_bufs()
            upd_par = tr_par._get_si_update_chunk_fn(4)
            starts_par = tr_par._get_si_chunk_starts_d(4)
            recs_by_c: list[list[SingleIntervStepRec]] = [[] for _ in range(C)]
            for c_i in range(C):
                for _t_i in range(T_par):
                    rec_t = SingleIntervStepRec(
                        log_d_after=jax.device_put(
                            rng.normal(0.0, 0.5, (Bc,)).astype(np.float32), sh
                        ),
                        log_alpha_seg_l=jax.device_put(
                            np.where(
                                rng.random((Bc,)) < 0.3,
                                rng.normal(-2.0, 1.0, (Bc,)),
                                -np.inf,
                            ).astype(np.float32),
                            sh,
                        ),
                        w_prefix_before=jax.device_put(
                            rng.uniform(0.5, 1.33, (Bc,)).astype(np.float32), sh
                        ),
                        gate_g01_u8=jax.device_put(
                            rng.integers(0, 3, size=(Bc, 32), dtype=np.uint8), sh
                        ),
                        cat_id_i8=jax.device_put(
                            rng.integers(-1, 4, size=(Bc,), dtype=np.int8), sh
                        ),
                        elig_mask=jax.device_put(rng.random((Bc,)) < 0.4, sh),
                        trigger_now=jax.device_put(rng.random((Bc,)) < 0.1, sh),
                    )
                    recs_by_c[c_i].append(rec_t)
                for p_i in range(T_par // 4):
                    chunk_t = tuple(recs_by_c[c_i][p_i * 4 : (p_i + 1) * 4])
                    tr_par._si_cohort_bufs[c_i] = upd_par(
                        tr_par._si_cohort_bufs[c_i], chunk_t, starts_par[p_i]
                    )
            spent_list = tuple(jax.device_put(rng.random((Bc,)) < 0.25, sh) for _ in range(C))
            chunked_raw = tr_par._si_concat_cohorts_fn(tuple(tr_par._si_cohort_bufs), spent_list)
            flat_recs = [r for c_i in range(C) for r in recs_by_c[c_i]]
            naive_fields = {
                "log_d_after": jnp.stack([r.log_d_after for r in flat_recs], axis=0),
                "log_alpha_seg_l": jnp.stack([r.log_alpha_seg_l for r in flat_recs], axis=0),
                "w_prefix_before": jnp.stack([r.w_prefix_before for r in flat_recs], axis=0),
                "gate_g01_u8": jnp.stack([r.gate_g01_u8 for r in flat_recs], axis=0),
                "cat_id_i8": jnp.stack([r.cat_id_i8 for r in flat_recs], axis=0),
                "elig_mask": jnp.stack([r.elig_mask for r in flat_recs], axis=0),
                "trigger_now": jnp.stack([r.trigger_now for r in flat_recs], axis=0),
                "seg_spent_init": jnp.stack(spent_list, axis=0),
            }
            for fname, exp_arr in naive_fields.items():
                got_arr = getattr(chunked_raw, fname)
                np.testing.assert_array_equal(np.asarray(got_arr), np.asarray(exp_arr))
        finally:
            tr_par.close()
    finally:
        tr.close()


def test_reset_single_interv_state_and_seg_prefix_consistency() -> None:
    """Verify reset_single_interv_state() clears stale state and w_prefix uses w_seg_prefix_before."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.trainer import Hydra3TpuTrainer, _sample_single_interv_hero_step

    Bc, C = 8, 2
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    rl_si = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=8,
        ppo_epochs=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        single_interv_eps=0.25,
        wire_version=6,
    )
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    tr_src = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_si, pack_steps=4, device=dev, seed=5610, auto_warmup_compile=False
    )
    tr_res = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_si, pack_steps=4, device=dev, seed=5610, auto_warmup_compile=False
    )
    tr_off = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        V72RlConfig(**{**rl_si.__dict__, "single_interv_eps": 0.0}),
        pack_steps=4,
        device=dev,
        seed=5610,
        auto_warmup_compile=False,
    )
    try:
        # 1. Populate stale mid-hanchan state, export -> restore -> reset_single_interv_state().
        for c_i in range(C):
            tr_src._si_state[c_i] = TableExplorationState(
                a_cum=jax.device_put(np.full((Bc,), 0.15, dtype=np.float32), sh),
                log_b_cum=jax.device_put(np.full((Bc,), -1.25, dtype=np.float32), sh),
                a_start=jax.device_put(np.full((Bc,), 0.08, dtype=np.float32), sh),
                log_b_seg=jax.device_put(np.full((Bc,), -2.0, dtype=np.float32), sh),
                cat_k=jax.device_put(np.full((Bc, 4), 2, dtype=np.int32), sh),
                intervened=jax.device_put(np.ones((Bc,), dtype=np.bool_), sh),
                seg_spent_at_start=jax.device_put(np.ones((Bc,), dtype=np.bool_), sh),
            )
            tr_src._si_pending_term_done[c_i][:] = True

        reloaded = json.loads(json.dumps(tr_src.export_trainer_state(), allow_nan=False))
        tr_res.restore_trainer_state(reloaded)
        # Before reset: restored state preserves mid-hanchan values for in-process callers.
        assert bool(np.all(np.asarray(tr_res._si_state[0].intervened)))
        assert bool(np.all(tr_res._si_pending_term_done[0]))

        # After reset_single_interv_state(): exact East-1 zero state!
        tr_res.reset_single_interv_state()
        fresh = init_table_exploration_state(Bc)
        for c_i in range(C):
            for fld in (
                "a_cum",
                "log_b_cum",
                "a_start",
                "log_b_seg",
                "cat_k",
                "intervened",
                "seg_spent_at_start",
            ):
                np.testing.assert_array_equal(
                    np.asarray(getattr(tr_res._si_state[c_i], fld)),
                    np.asarray(getattr(fresh, fld)),
                )
            assert not bool(np.any(tr_res._si_pending_term_done[c_i]))
        # Safe no-op when single_interv is disabled.
        tr_off.reset_single_interv_state()

        # 2. Fix 4: _sample_single_interv_hero_step records w_prefix_before == res.w_seg_prefix_before.
        si_cfg = SingleIntervConfig()
        pi0, legal, desc, tok = _make_empty_batch(Bc)
        for b in range(Bc):
            _set_cand(desc, legal, pi0, b, 0, kind=1, face=5, prob=0.4)
            _set_cand(desc, legal, pi0, b, 1, kind=3, face=5, decl_riichi=1, prob=0.6)
            tok[b, 5, 112] = 1.0
        logits_j = jnp.asarray(_probs_to_logp(pi0, legal))
        lc_j = jnp.full((Bc,), 2, dtype=jnp.int32)
        desc_j = jnp.asarray(desc)
        tok_j = jnp.asarray(tok, dtype=jnp.bfloat16)
        pend_z = jnp.zeros((Bc,), dtype=jnp.bool_)
        ho_z = jnp.zeros((Bc,), dtype=jnp.bool_)
        key = jax.random.PRNGKey(5611)

        # Case A (a_start == 0, seg_spent_at_start == False, log_b_seg == log_b_cum): 0.00e+00 identical!
        st_zero_start = TableExplorationState(
            a_cum=jnp.full((Bc,), 0.10, dtype=jnp.float32),
            log_b_cum=jnp.full((Bc,), -1.8, dtype=jnp.float32),
            a_start=jnp.zeros((Bc,), dtype=jnp.float32),
            log_b_seg=jnp.full((Bc,), -1.8, dtype=jnp.float32),
            cat_k=jnp.ones((Bc, 4), dtype=jnp.int32),
            intervened=jnp.zeros((Bc,), dtype=jnp.bool_),
            seg_spent_at_start=jnp.zeros((Bc,), dtype=jnp.bool_),
        )
        res_ref_a = sample_single_intervention_dense_bk(
            key, logits_j, jnp.asarray(legal), desc_j, tok_j, st_zero_start, si_cfg
        )
        _, _, _, rec_dense_a = _sample_single_interv_hero_step(
            key, logits_j, lc_j, desc_j, tok_j, st_zero_start, pend_z, ho_z, si_cfg
        )
        np.testing.assert_array_equal(
            np.asarray(rec_dense_a.w_prefix_before), np.asarray(res_ref_a.w_prefix_before)
        )
        np.testing.assert_array_equal(
            np.asarray(rec_dense_a.w_prefix_before), np.asarray(res_ref_a.w_seg_prefix_before)
        )

        # Case B (cross-gen segment a_start > 0, plus pre-spent lanes): equals w_seg_prefix_before!
        st_cross = TableExplorationState(
            a_cum=jnp.full((Bc,), 0.18, dtype=jnp.float32),
            log_b_cum=jnp.full((Bc,), -1.2, dtype=jnp.float32),
            a_start=jnp.full((Bc,), 0.12, dtype=jnp.float32),
            log_b_seg=jnp.full((Bc,), -3.0, dtype=jnp.float32),
            cat_k=jnp.full((Bc, 4), 2, dtype=jnp.int32),
            intervened=jnp.array([True, False, True, False, True, False, True, False]),
            seg_spent_at_start=jnp.array([True, False, True, False, True, False, True, False]),
        )
        res_ref_b = sample_single_intervention_dense_bk(
            key, logits_j, jnp.asarray(legal), desc_j, tok_j, st_cross, si_cfg
        )
        _, _, _, rec_dense_b = _sample_single_interv_hero_step(
            key, logits_j, lc_j, desc_j, tok_j, st_cross, pend_z, ho_z, si_cfg
        )
        np.testing.assert_array_equal(
            np.asarray(rec_dense_b.w_prefix_before), np.asarray(res_ref_b.w_seg_prefix_before)
        )
        assert not np.allclose(
            np.asarray(rec_dense_b.w_prefix_before), np.asarray(res_ref_b.w_prefix_before)
        )
        # Pre-spent lanes get exact 1.0 under segment-conditional measure P(. | s_start)!
        np.testing.assert_array_equal(np.asarray(rec_dense_b.w_prefix_before)[0::2], 1.0)

        # Also verify the partitioned `hero_gids != None` branch!
        gids = jnp.array([0, 1, 2, 3, Bc, Bc, Bc, Bc], dtype=jnp.int32)
        _, _, _, rec_part_b = _sample_single_interv_hero_step(
            key, logits_j, lc_j, desc_j, tok_j, st_cross, pend_z, ho_z, si_cfg, hero_gids=gids
        )
        np.testing.assert_array_equal(
            np.asarray(rec_part_b.w_prefix_before)[:4],
            np.asarray(res_ref_b.w_seg_prefix_before)[:4],
        )
        np.testing.assert_array_equal(np.asarray(rec_part_b.w_prefix_before)[4:], 1.0)
    finally:
        tr_src.close()
        tr_res.close()
        tr_off.close()


def test_warmup_compile_single_interv_and_boot_kernels() -> None:
    """Verify warmup_compile pre-lowers si_begin_segment, si_reset_tables, chunk/concat & boot JITs."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.safetensors_io import init_model_params
    from hydra3_tpu.trainer import Hydra3TpuTrainer, make_initial_train_state
    from tests.test_wave28_rl_perf import _make_part_slices, _make_raw_k_slices

    Bc, C, T, K = 64, 2, 16, 4
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    rl_wu = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
        unify_trunc_head=True,
        single_interv_eps=0.25,
        rb_gate_kappa=0.25,
        wire_version=6,
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5620)
    qp = init_model_params(q_cfg, seed=5621)
    opp_p = init_model_params(a_cfg, seed=5622)
    st = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5623, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_wu, pack_steps=K, device=dev, seed=5624, auto_warmup_compile=False
    )
    try:
        timings = tr.warmup_compile(
            st,
            league_opp=opp_p,
            use_host_partition=True,
            use_flat_rollout=True,
            use_flat_raw_k=True,
            flat_part_slices_fn=_make_part_slices,
            flat_raw_k_slices_fn=_make_raw_k_slices,
            use_flat_rollout_split=True,
            max_workers=4,
            force_on_cpu=True,
        )
        for req_key in (
            "compile_si_begin_segment_s",
            "compile_si_reset_tables_s",
            "compile_si_update_chunk_s",
            "compile_si_concat_cohorts_s",
            "compile_rollout_league_flat_split_bf16_s",
            "compile_rollout_league_flat_split_bf16_boot_s",
        ):
            assert req_key in timings, f"Missing warmup key {req_key}; got {sorted(timings)}"
        if "compile_rollout_league_3opp_flat_split_bf16_s" in timings:
            assert "compile_rollout_league_3opp_flat_split_bf16_boot_s" in timings
        assert "compile_stack_si_raw_s" not in timings
    finally:
        tr.close()
