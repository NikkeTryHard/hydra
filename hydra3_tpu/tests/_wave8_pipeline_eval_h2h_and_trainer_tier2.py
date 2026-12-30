from __future__ import annotations

from ._h3_w8p_common import (
    _TABLES_DIR,
    Any,
    Hydra3TpuTrainer,
    V72ModelConfig,
    V72RlConfig,
    _f32,
    _get_dual_greedy_step_full_fn,
    _get_dual_greedy_step_part_fn,
    compact_partition_sizes,
    evaluate_h2h_tpu,
    forward_model,
    init_model_params,
    jax,
    jnp,
    make_initial_train_state,
    make_kernel_ops,
    mext,
    np,
)
from ._wave8_pipeline_dispatch_vmem_and_pad128 import _max_abs


def test_eval_h2h_host_partition_and_2cohort_parity() -> None:
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    hero_p = init_model_params(a_cfg, seed=71)
    opp_p = init_model_params(a_cfg, seed=72)
    _, ro_ops = make_kernel_ops("tier2", interpret=True)

    # Part A: Single-step parity at B=64 with real MahCuTpuPool (XLA bit-exact 64/64 + tier2 detect_races=True!)
    B = 64
    B_maj, B_min = compact_partition_sizes(B, 0.25)
    assert (B_maj, B_min) == (60, 36) and compact_partition_sizes(512, 0.25) == (432, 180)
    pool = mext.MahCuTpuPool(_TABLES_DIR, B, 4, 4, 888, 0, 16)
    pool.reset_eval_quads(2, 81000, 0, False)
    v = pool.views(2)
    seat_rot = np.arange(B, dtype=np.int32) & 3
    use_minor = v["actor_seat"] == seat_rot
    part = pool.pack_partitioned_step(2, use_minor, B_maj, B_min)
    assert part["fits"]

    # A1. XLA single-step must be 64/64 bit-exact
    fn_part_xla = _get_dual_greedy_step_part_fn(a_cfg, B, B_maj, B_min, {}, "cpu")
    fn_full_xla = _get_dual_greedy_step_full_fn(a_cfg, B, {}, "cpu", use_desc_bk=True)
    ch_part_xla = fn_part_xla(
        opp_p,
        hero_p,
        jnp.asarray(part["maj_tok_pad128_u16"]),
        jnp.asarray(part["maj_events_u32"]),
        jnp.asarray(part["maj_event_lens"]),
        jnp.asarray(part["maj_desc_bk"]),
        jnp.asarray(part["maj_legal_counts"]),
        jnp.asarray(part["min_tok_pad128_u16"]),
        jnp.asarray(part["min_events_u32"]),
        jnp.asarray(part["min_event_lens"]),
        jnp.asarray(part["min_desc_bk"]),
        jnp.asarray(part["min_legal_counts"]),
        jnp.asarray(part["inv_slot"]),
        jnp.asarray(part["use_minor_u8"]),
    )
    ch_full_xla = fn_full_xla(
        opp_p,
        hero_p,
        jnp.asarray(v["tok_pub_pad128_u16"]),
        jnp.asarray(v["events_u32"]),
        jnp.asarray(v["event_lens"]),
        jnp.asarray(v["desc_bk"]),
        jnp.asarray(v["legal_counts"]),
        jnp.asarray(use_minor),
    )
    assert bool(jnp.all(ch_part_xla == ch_full_xla)), (
        f"XLA single-step eval action mismatch: {int(jnp.sum(ch_part_xla != ch_full_xla))}/64"
    )

    # A2. Tier-2 Wave-8 Pallas (interpret=True, detect_races=True) logit & non-tied action parity
    # (3-game packed BF16 softmax reduction order across slot%3 can nudge random-init ties by ~4e-3)
    ma_p = forward_model(
        opp_p,
        a_cfg,
        jnp.asarray(part["maj_tok_pad128_u16"]),
        events_u32=jnp.asarray(part["maj_events_u32"]),
        event_lens=jnp.asarray(part["maj_event_lens"]),
        desc_bk=jnp.asarray(part["maj_desc_bk"]),
        legal_counts=jnp.asarray(part["maj_legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    mi_p = forward_model(
        hero_p,
        a_cfg,
        jnp.asarray(part["min_tok_pad128_u16"]),
        events_u32=jnp.asarray(part["min_events_u32"]),
        event_lens=jnp.asarray(part["min_event_lens"]),
        desc_bk=jnp.asarray(part["min_desc_bk"]),
        legal_counts=jnp.asarray(part["min_legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    comb = jnp.where(
        jnp.asarray(part["use_minor_u8"]) != 0,
        jnp.asarray(part["inv_slot"]) + B_maj,
        jnp.asarray(part["inv_slot"]),
    )
    l_part_t2 = jnp.concatenate([ma_p, mi_p], axis=0)[comb]
    ma_f = forward_model(
        opp_p,
        a_cfg,
        jnp.asarray(v["tok_pub_pad128_u16"]),
        events_u32=jnp.asarray(v["events_u32"]),
        event_lens=jnp.asarray(v["event_lens"]),
        desc_bk=jnp.asarray(v["desc_bk"]),
        legal_counts=jnp.asarray(v["legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    mi_f = forward_model(
        hero_p,
        a_cfg,
        jnp.asarray(v["tok_pub_pad128_u16"]),
        events_u32=jnp.asarray(v["events_u32"]),
        event_lens=jnp.asarray(v["event_lens"]),
        desc_bk=jnp.asarray(v["desc_bk"]),
        legal_counts=jnp.asarray(v["legal_counts"]),
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=ro_ops,
    ).action_logits
    l_full_t2 = jnp.where(jnp.asarray(use_minor)[:, None], mi_f, ma_f)
    t2_logit_diff = _max_abs(l_part_t2, l_full_t2)
    assert t2_logit_diff < 1e-2, f"Tier-2 partitioned vs full logit diff too high: {t2_logit_diff}"

    fn_part = _get_dual_greedy_step_part_fn(a_cfg, B, B_maj, B_min, ro_ops, "cpu")
    ch_part = fn_part(
        opp_p,
        hero_p,
        jnp.asarray(part["maj_tok_pad128_u16"]),
        jnp.asarray(part["maj_events_u32"]),
        jnp.asarray(part["maj_event_lens"]),
        jnp.asarray(part["maj_desc_bk"]),
        jnp.asarray(part["maj_legal_counts"]),
        jnp.asarray(part["min_tok_pad128_u16"]),
        jnp.asarray(part["min_events_u32"]),
        jnp.asarray(part["min_event_lens"]),
        jnp.asarray(part["min_desc_bk"]),
        jnp.asarray(part["min_legal_counts"]),
        jnp.asarray(part["inv_slot"]),
        jnp.asarray(part["use_minor_u8"]),
    )
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < jnp.asarray(v["legal_counts"], dtype=jnp.int32)[:, None]
    ch_from_l = jnp.argmax(jnp.where(valid_bk, l_part_t2, -1.0e30), axis=-1).astype(jnp.int32)
    assert bool(jnp.all(ch_part == ch_from_l)), "Compiled _dual_greedy_step_part != direct argmax!"
    ch_full_t2 = jnp.argmax(jnp.where(valid_bk, l_full_t2, -1.0e30), axis=-1).astype(jnp.int32)
    # Every game whose top1-top2 margin exceeds 2*t2_logit_diff must match identically
    sorted_f = np.sort(np.asarray(jnp.where(valid_bk, l_full_t2, -1.0e30)), axis=-1)
    margins = sorted_f[:, -1] - sorted_f[:, -2]
    clear = margins > (2.0 * t2_logit_diff + 1e-4)
    assert bool(np.all(np.asarray(ch_part)[clear] == np.asarray(ch_full_t2)[clear]))

    # Part B: Full bidirectional evaluate_h2h_tpu parity (host-partitioned 2-cohort vs unpartitioned 1-cohort!)
    # Use a compact 2L-64W config under XLA so all 128 full real MahCu hanchans finish in ~5s on CPU
    # (Part A already verified full 14m tier2 detect_races=True!).
    f_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    fh = init_model_params(f_cfg, seed=81)
    fo = init_model_params(f_cfg, seed=82)

    ev_w8 = evaluate_h2h_tpu(
        fh, fo, f_cfg, pool, cohort=2, cohort2=3, eval_seed=81000, num_quads_per_dir=16
    )

    class _NoPartPoolProxy:
        """Proxy hiding pack_partitioned_step to force full unpartitioned single-cohort reference."""

        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.batch_per_cohort = inner.batch_per_cohort
            self.num_cohorts = 3  # forces single-cohort

        def reset_eval_quads(self, *a, **kw):
            return self._inner.reset_eval_quads(*a, **kw)

        def step_and_encode(self, *a, **kw):
            return self._inner.step_and_encode(*a, **kw)

        def views(self, c: int):
            return self._inner.views(c)

    ev_ref = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        _NoPartPoolProxy(pool),
        cohort=2,
        cohort2=None,
        eval_seed=81000,
        num_quads_per_dir=16,
    )
    assert ev_w8["games"] == 128 and ev_ref["games"] == 128
    assert abs(ev_w8["arena_pl120"] - ev_ref["arena_pl120"]) < 1e-6, (
        f"Eval PL120 mismatch: w8={ev_w8['arena_pl120']} vs ref={ev_ref['arena_pl120']}"
    )
    assert ev_w8["quad_pl120_net"] == ev_ref["quad_pl120_net"], "Per-quad PL120 diverged!"
    assert ev_w8["rank_rates"] == ev_ref["rank_rates"]
    assert abs(ev_w8["call_rate"] - ev_ref["call_rate"]) < 1e-9
    assert abs(ev_w8["riichi_rate"] - ev_ref["riichi_rate"]) < 1e-9
    print(
        f"[PASS] 4. eval_tpu Wave-8 host-partition + 2-cohort ping-pong parity | "
        f"XLA 64/64 exact, 14m tier2 max_logit_diff={t2_logit_diff:.2e} | "
        f"128g H2H PL120={ev_w8['arena_pl120']:+.2f} (0.00 diff vs ref)"
    )


def test_2cohort_vs_1cohort_crn_fork_parity() -> None:
    f_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        batch_per_cohort=12,
        num_cohorts=2,
        horizon=2,
        num_minibatches=2,
        fork_max_count=6,
        fork_horizon=4,
        fork_waves=2,
    )
    ap = init_model_params(f_cfg, seed=91)
    qp = init_model_params(q_cfg, seed=92)
    tr = Hydra3TpuTrainer(f_cfg, q_cfg, rl_cfg, pack_steps=1, seed=555, auto_warmup_compile=False)

    pool = mext.MahCuTpuPool(_TABLES_DIR, 12, 4, 4, 666, 0, 16)
    pool.reset_cohort(0, True)
    pool.save_fork_snaps(0, np.arange(6, dtype=np.int32), 0)
    unif = np.array([True, True, False, False, False, False], dtype=np.bool_)
    ref_aids = np.full((6,), -1, dtype=np.int32)

    fb_2c = tr._run_crn_forks(
        ap, qp, pool, gen=3, num_pairs=6, unif_mask_np=unif, ref_action_ids_np=ref_aids
    )

    class _3CohortProxy:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.batch_per_cohort = inner.batch_per_cohort
            self.num_cohorts = 3

        def materialize_crn_forks(
            self, dst_c: int, num_pairs: int, seed: int, enc_priv: bool = True
        ):
            return self._inner.materialize_crn_forks(dst_c, num_pairs, seed, enc_priv, 0)

        def step_and_encode(self, *a, **kw):
            return self._inner.step_and_encode(*a, **kw)

        def encode_priv_only(self, *a, **kw):
            return self._inner.encode_priv_only(*a, **kw)

        def views(self, c: int):
            return self._inner.views(c)

    fb_1c = tr._run_crn_forks(
        ap,
        qp,
        _3CohortProxy(pool),
        gen=3,
        num_pairs=6,
        unif_mask_np=unif,
        ref_action_ids_np=ref_aids,
    )
    for idx, name in enumerate(
        ("tok", "priv", "ev", "el", "desc_ch", "desc_alt", "dg_p", "valid_p", "unif")
    ):
        diff = float(jnp.max(jnp.abs(_f32(fb_2c[idx]) - _f32(fb_1c[idx]))))
        assert diff < 1e-6, f"2-cohort vs 1-cohort CRN fork mismatch on {name}: diff={diff}"
    print(
        "[PASS] 5. 2-Cohort Ping-Pong CRN Forks + vectorized root selection == 1-Cohort (max diff < 1e-6)"
    )


def test_end_to_end_trainer_tier2_and_warmup_zero_recompile() -> None:
    # End-to-end 3-gen Hydra3TpuTrainer.run_generation on real C++ MahCuTpuPool (Bc=64, 4 cohorts):
    # exercises host AVX-512 pack_partitioned_step, 128-aligned u16 H2D, desc_bk, 2-cohort ping-pong
    # CRN forks, CriticReplayRing, exact 1x/gen unified fori_loop G1-TV, AND warmup_compile 0-recompile!
    # (Full 14m tier2 detect_races=True forward+backward+eval kernels are already verified in Tests 2, 3, 4
    # and full 14m production TPU v6e StableHLO IR is audited in Test 7.)
    f_a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    f_q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    rl_64 = V72RlConfig(
        gens=3,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=2,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        fork_max_count=8,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=64,  # == B_micro (pack_steps=1 * Bc=64) -> unified fori_loop TV!
        tv_min_fill=16,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    pool64 = mext.MahCuTpuPool(_TABLES_DIR, 64, 4, 4, 1234, 0, 16)
    pool64.reset_cohort(0, True)
    pool64.reset_cohort(1, True)
    ap_f = init_model_params(f_a_cfg, seed=101)
    qp_f = init_model_params(f_q_cfg, seed=102)
    opp_f = init_model_params(f_a_cfg, seed=103)
    st64 = make_initial_train_state(ap_f, qp_f, f_a_cfg, f_q_cfg, seed=104)
    tr64 = Hydra3TpuTrainer(
        f_a_cfg, f_q_cfg, rl_64, pack_steps=1, seed=105, auto_warmup_compile=False
    )
    assert tr64._use_unified_tv

    wt = tr64.warmup_compile(
        st64,
        league_opp=opp_f,
        use_host_partition=True,
        use_2cohort_forks=True,
        include_tv_unif_eval=False,
        max_workers=2,
        force_on_cpu=True,
    )
    assert wt["num_kernels"] >= 8.0 and wt["total_s"] > 0.0

    # Verify warmed executables hit cache with 0 recompile during Gen 1, Gen 2 & Gen 3!
    import logging

    compile_logs: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            compile_logs.append(record.getMessage())

    jax_logger = logging.getLogger("jax._src.interpreters.pxla")
    handler = _ListHandler()
    jax_logger.addHandler(handler)
    prev_log = jax.config.jax_log_compiles
    jax.config.update("jax_log_compiles", True)
    try:
        st64, m1 = tr64.run_generation(st64, pool64, gen=1, league_opp=opp_f)
        # Seed TV ring before Gen 2 & Gen 3 so we verify exact 1x/gen unified G1-TV step count!
        assert tr64._tv_ring is not None
        if tr64._tv_ring.v_fill < tr64._tv_min_fill:
            v0_t = pool64.views(0)
            for _i in range(tr64._tv_min_fill):
                tr64._tv_ring.v_tok_pub[_i] = v0_t["tok_pub_u16"][_i]
                tr64._tv_ring.v_priv_ex[_i] = v0_t["priv_extra_u16"][_i]
                tr64._tv_ring.v_events[_i] = v0_t["events_u32"][_i]
                tr64._tv_ring.v_ev_lens[_i] = v0_t["event_lens"][_i]
                tr64._tv_ring.v_ch_desc[_i] = v0_t["desc_bk"][_i, 0]
                tr64._tv_ring.v_ret[_i] = float(tr64.u4_np[_i & 3])
                tr64._tv_ring.v_rk4[_i] = np.eye(4, dtype=np.float32)
            tr64._tv_ring.v_fill = tr64._tv_min_fill
            tr64._tv_ring._v_dirty_count = tr64._tv_ring.cap
        st64, m2 = tr64.run_generation(st64, pool64, gen=2, league_opp=opp_f)
        st64, m3 = tr64.run_generation(st64, pool64, gen=3, league_opp=opp_f)
    finally:
        jax.config.update("jax_log_compiles", prev_log)
        jax_logger.removeHandler(handler)

    for g_idx, m in ((1, m1), (2, m2), (3, m3)):
        assert m["nonfinite_steps"] == 0.0, f"gen {g_idx} nonfinite={m['nonfinite_steps']}"
        assert m["ep0_init_kl"] < 1e-4, f"gen {g_idx} ep0_init_kl={m['ep0_init_kl']}"
        assert m["fork_valid_n"] > 0.0, f"gen {g_idx} fork_valid_n={m['fork_valid_n']}"
    assert m2["tv_active"] == 1.0 and int(m2["tv_opt_steps"]) == int(m1["tv_opt_steps"]) + 1, (
        f"Expected exact 1x/gen TV step in Gen 2! m1={m1['tv_opt_steps']}, m2={m2['tv_opt_steps']}"
    )
    assert m3["tv_active"] == 1.0 and int(m3["tv_opt_steps"]) == int(m2["tv_opt_steps"]) + 1, (
        f"Expected exact 1x/gen TV step in Gen 3! m2={m2['tv_opt_steps']}, m3={m3['tv_opt_steps']}"
    )
    assert m3["replay_gens_fill"] == 2.0
    warmed_names = (
        "rollout_step_league_part_compact_fn",
        "actor_mb_step_fn",
        "critic_mb_step_fn",
        "fork_grad_fn",
        "fork_actor_step_fn",
        "fork_privq_root_fn",
        "fork_boot_val_fn",
    )
    recompiled = [
        nm for nm in warmed_names if any(f"Compiling jit({nm})" in ln for ln in compile_logs)
    ]
    assert not recompiled, (
        f"Warmed JITs unexpectedly recompiled during run_generation: {recompiled}"
    )
    print(
        f"[PASS] 6. End-to-End Wave-8 Trainer (3 gens, Bc=64, 4 cohorts, League+Replay+1x/gen TV+2C Forks) | "
        f"warmup_compile 0/{len(warmed_names)} recompiles | "
        f"ep0_kl={m1['ep0_init_kl']:.2e}/{m2['ep0_init_kl']:.2e}/{m3['ep0_init_kl']:.2e} | "
        f"tv_steps={int(m1['tv_opt_steps'])}->{int(m2['tv_opt_steps'])}->{int(m3['tv_opt_steps'])}, nf=0"
    )
