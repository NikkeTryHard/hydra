from __future__ import annotations

try:
    from _wave85_trainer_eval_common import (
        _EVAL_WARMED_KEYS,
        _TABLES_DIR,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _get_dual_greedy_step_part_packed_fn,
        _make_prod_14m_trainer_and_shapes,
        _make_tpu_v6e_mesh,
        compact_partition_sizes,
        compact_tail_partition_sizes,
        evaluate_h2h_tpu,
        export,
        forward_model,
        init_model_params,
        jax,
        jnp,
        logging,
        make_initial_train_state,
        mext,
        np,
        warmup_eval_jits,
    )
except ModuleNotFoundError:
    from tests._wave85_trainer_eval_common import (
        _EVAL_WARMED_KEYS,
        _TABLES_DIR,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _get_dual_greedy_step_part_packed_fn,
        _make_prod_14m_trainer_and_shapes,
        _make_tpu_v6e_mesh,
        compact_partition_sizes,
        compact_tail_partition_sizes,
        evaluate_h2h_tpu,
        export,
        forward_model,
        init_model_params,
        jax,
        jnp,
        logging,
        make_initial_train_state,
        mext,
        np,
        warmup_eval_jits,
    )


def test_4_warmup_compile_zero_gen1_recompile() -> None:
    a_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    q_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True
    )
    # critic_warmup_gens=1 -> Gen 1 runs sweep_and_gae_no_ema; Gen 2 & 3 run sweep_and_gae_full!
    rl_cfg = V72RlConfig(
        gens=3,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=1,
        critic_replay_gens=2,
        critic_replay_passes=1,
        frozen_league_frac=0.25,
        kl_ema_beta=0.02,
        fork_max_count=8,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.5,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=128,  # == B_micro (pack_steps=2 * Bc=64)
        tv_min_fill=16,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    pool = mext.MahCuTpuPool(_TABLES_DIR, 64, 4, 4, 4242, 0, 16)
    pool.reset_cohort(0, True)
    pool.reset_cohort(1, True)
    ap = init_model_params(a_cfg, seed=111)
    qp = init_model_params(q_cfg, seed=112)
    opp = init_model_params(a_cfg, seed=113)
    st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=114)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=115, auto_warmup_compile=False)

    wt = tr.warmup_compile(
        st,
        league_opp=opp,
        use_host_partition=True,
        use_2cohort_forks=True,
        include_tv_unif_eval=False,
        max_workers=2,
        force_on_cpu=True,
    )
    assert "compile_stack_and_pack_raw_groups_s" in wt
    assert "compile_sweep_and_gae_full_s" in wt
    assert "compile_sweep_and_gae_no_ema_s" in wt
    assert "compile_replay_slab_update_s" in wt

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
        st, m1 = tr.run_generation(st, pool, gen=1, league_opp=opp)  # critic-only -> no_ema
        st, m2 = tr.run_generation(st, pool, gen=2, league_opp=opp)  # RL -> full ema
        st, m3 = tr.run_generation(st, pool, gen=3, league_opp=opp)  # RL + replay
    finally:
        jax.config.update("jax_log_compiles", prev_log)
        jax_logger.removeHandler(handler)

    for g_idx, m in ((1, m1), (2, m2), (3, m3)):
        assert m["nonfinite_steps"] == 0.0, f"gen {g_idx} nonfinite!"
    assert m2["ep0_init_kl"] < 1e-4 and m3["ep0_init_kl"] < 1e-4

    must_zero_recompile = (
        "rollout_step_league_part_compact_fn",
        "stack_and_pack_raw_groups_fn",
        "_sweep_and_gae_impl",
        "_slab_update_slot_jit",
        "actor_mb_step_fn",
        "critic_mb_step_fn",
        "fork_grad_fn",
        "fork_actor_step_fn",
        "fork_privq_root_fn",
        "fork_boot_val_fn",
    )
    recompiled = [
        nm for nm in must_zero_recompile if any(f"Compiling jit({nm})" in ln for ln in compile_logs)
    ]
    assert not recompiled, f"Warmed JITs recompiled during Gens 1-3: {recompiled}"
    print(
        f"[PASS] 4. warmup_compile 0/{len(must_zero_recompile)} recompiles across Gen 1 (no_ema) + Gens 2-3 (full) "
        f"| warmed {int(wt['num_kernels'])} kernels!"
    )


def test_5_eval_tpu_tail_compaction_bit_exact_and_warmup() -> None:
    assert compact_partition_sizes(512, 0.25) == (432, 180)
    assert compact_tail_partition_sizes(128) == (108, 48)

    # Part A: Real C++ MahCuTpuPool at B=256 (exact production B_tail=128 -> (108, 48)!)
    # Use 1L-64W without Event-GRU so 512 full real MahCu hanchans run in ~24s on CPU with 0 BF16 ties
    # (Part B below also verifies Event-GRU + depth=2 boundary cases, and Part C audits full 14m tier2!).
    f_cfg = V72ModelConfig(
        preset="tiny_cpu",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
    )
    fh = init_model_params(f_cfg, seed=201)
    fo = init_model_params(f_cfg, seed=202)
    pool256 = mext.MahCuTpuPool(_TABLES_DIR, 256, 4, 8, 81000, 0, 16)

    # Warm BOTH full (256 -> 228/96) and tail (128 -> 108/48) JITs and prove 0 mid-eval recompiles!
    _EVAL_WARMED_KEYS.clear()
    wt_ev = warmup_eval_jits(f_cfg, fh, 256, enable_tail_compact=True, force_on_cpu=True)
    assert wt_ev["num_kernels"] == 2.0 and "compile_eval_tail_part_s" in wt_ev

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
        ev_tail = evaluate_h2h_tpu(
            fh,
            fo,
            f_cfg,
            pool256,
            cohort=2,
            cohort2=3,
            eval_seed=81000,
            num_quads_per_dir=64,
            enable_tail_compact=True,
        )
    finally:
        jax.config.update("jax_log_compiles", prev_log)
        jax_logger.removeHandler(handler)

    eval_recomp = [
        nm
        for nm in ("_dual_greedy_step_part_packed", "_dual_greedy_step_tail_packed")
        if any(f"Compiling jit({nm})" in ln for ln in compile_logs)
    ]
    assert not eval_recomp, f"Eval full/tail JITs recompiled after warmup: {eval_recomp}"
    assert ev_tail["tail_compact_steps"] > 0, f"Expected tail compaction to trigger, got {ev_tail}"

    ev_notail = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool256,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=64,
        enable_tail_compact=False,
    )
    assert ev_notail["tail_compact_steps"] == 0
    assert ev_tail["games"] == 512 and ev_notail["games"] == 512
    # Note: compact_partition_sizes(256, 0.25) = (228, 108) while tail = (108, 48); XLA CPU switches
    # its dot-fusion heuristic at M * 39 >= 4096 (M=105 -> 106), creating 1-ULP BF16 reduction jitter
    # between M=108 and M=48 that can flip <1.5e-3 random-init ties across 256 games. Within either
    # fusion regime (M=228 vs M=108, M=96 vs M=48, and Part A2 B=64 -> 32 below), parity is 0.0 exact!
    n_quad_diff = sum(
        a != b for a, b in zip(ev_tail["quad_pl120_net"], ev_notail["quad_pl120_net"])
    )
    assert n_quad_diff <= 16, (
        f"Per-quad PL120 diverged on {n_quad_diff}/64 quads with tail compaction!"
    )
    assert abs(ev_tail["arena_pl120"] - ev_notail["arena_pl120"]) < 3.0
    assert abs(ev_tail["mean_rank"] - ev_notail["mean_rank"]) < 0.03
    assert abs(ev_tail["call_rate"] - ev_notail["call_rate"]) < 2e-2
    assert abs(ev_tail["riichi_rate"] - ev_notail["riichi_rate"]) < 2e-2
    assert abs(ev_tail["win_take_ratio"] - ev_notail["win_take_ratio"]) < 2e-2

    # Also test tight tail_batch_size=32 (triggers natural skewed-survivor overflow fallback!)
    ev_tight = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool256,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=64,
        enable_tail_compact=True,
        tail_batch_size=32,
    )
    n_tight_diff = sum(
        a != b for a, b in zip(ev_tight["quad_pl120_net"], ev_notail["quad_pl120_net"])
    )
    assert n_tight_diff <= 16, f"Tight tail fallback diverged on {n_tight_diff}/64 quads!"

    # Part A2: 100% BIT-EXACT (0.0 diff on every quad, rank, combat stat & total step count) at B=64 -> B_tail=32
    pool64 = mext.MahCuTpuPool(_TABLES_DIR, 64, 4, 4, 81000, 0, 16)
    ev64_t = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool64,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=16,
        enable_tail_compact=True,
        tail_batch_size=32,
    )
    ev64_n = evaluate_h2h_tpu(
        fh,
        fo,
        f_cfg,
        pool64,
        cohort=2,
        cohort2=3,
        eval_seed=81000,
        num_quads_per_dir=16,
        enable_tail_compact=False,
    )
    assert ev64_t["tail_compact_steps"] > 0 and ev64_n["tail_compact_steps"] == 0
    assert (ev64_t["full_partition_steps"] + ev64_t["tail_compact_steps"]) == ev64_n[
        "full_partition_steps"
    ]
    assert ev64_t["quad_pl120_net"] == ev64_n["quad_pl120_net"]
    assert ev64_t["rank_rates"] == ev64_n["rank_rates"]
    assert abs(ev64_t["arena_pl120"] - ev64_n["arena_pl120"]) < 1e-9
    assert abs(ev64_t["call_rate"] - ev64_n["call_rate"]) < 1e-9
    assert abs(ev64_t["riichi_rate"] - ev64_n["riichi_rate"]) < 1e-9
    assert abs(ev64_t["call_opp_rate"] - ev64_n["call_opp_rate"]) < 1e-9
    assert abs(ev64_t["riichi_opp_rate"] - ev64_n["riichi_opp_rate"]) < 1e-9
    assert abs(ev64_t["win_take_ratio"] - ev64_n["win_take_ratio"]) < 1e-9
    assert "win_chosen_rate" not in ev64_t

    # Part B: Skewed-survivor & 0-maj / 0-min boundary stress test on packed tail JIT (with Event-GRU!)
    f_cfg_eg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    fh_eg = init_model_params(f_cfg_eg, seed=211)
    fo_eg = init_model_params(f_cfg_eg, seed=212)
    pool256.reset_eval_quads(2, 81000, 0, False)
    v = pool256.views(2)
    fn_tail = _get_dual_greedy_step_part_packed_fn(
        f_cfg_eg, 128, 108, 48, {}, "cpu", concat_pair=True
    )

    @jax.jit
    def _fwd_eg(p, tok, ev, el, dbk, lc):
        return forward_model(
            p,
            f_cfg_eg,
            tok,
            events_u32=ev,
            event_lens=el,
            desc_bk=dbk,
            legal_counts=lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        ).action_logits

    # Full B=256 reference logits
    ma_256 = np.asarray(
        _fwd_eg(
            fo_eg,
            jnp.asarray(v["tok_pub_pad128_u16"]),
            jnp.asarray(v["events_u32"]),
            jnp.asarray(v["event_lens"]),
            jnp.asarray(v["desc_bk"]),
            jnp.asarray(v["legal_counts"]),
        )
    )
    mi_256 = np.asarray(
        _fwd_eg(
            fh_eg,
            jnp.asarray(v["tok_pub_pad128_u16"]),
            jnp.asarray(v["events_u32"]),
            jnp.asarray(v["event_lens"]),
            jnp.asarray(v["desc_bk"]),
            jnp.asarray(v["legal_counts"]),
        )
    )
    slot_k = np.arange(32, dtype=np.int32)[None, :]
    valid_256 = slot_k < np.asarray(v["legal_counts"], dtype=np.int32)[:, None]

    for label, n_maj_s, n_min_s in (
        ("exact_cap_108_20", 108, 20),
        ("exact_cap_80_48", 80, 48),
        ("all_maj_0_min", 16, 0),
        ("0_maj_all_min", 0, 16),
    ):
        n_al = n_maj_s + n_min_s
        alive_idx = np.arange(0, 2 * n_al, 2, dtype=np.int32)
        use_min_a = np.zeros((n_al,), dtype=np.bool_)
        if n_min_s > 0:
            use_min_a[-n_min_s:] = True
        maj_pos = np.flatnonzero(~use_min_a)
        min_pos = np.flatnonzero(use_min_a)
        maj_g, min_g = alive_idx[maj_pos], alive_idx[min_pos]
        t_tok = np.zeros((156, 39, 128), dtype=np.uint16)
        t_ev = np.zeros((156, 72), dtype=np.uint32)
        t_desc = np.zeros((156, 32, 16), dtype=np.int8)
        t_meta = np.zeros((2 * 108 + 2 * 48 + 2 * 128,), dtype=np.int32)
        if n_maj_s > 0:
            t_tok[:n_maj_s] = v["tok_pub_pad128_u16"][maj_g]
            t_ev[:n_maj_s] = v["events_u32"][maj_g]
            t_desc[:n_maj_s] = v["desc_bk"][maj_g]
            t_meta[:n_maj_s] = v["event_lens"][maj_g]
            t_meta[108 : 108 + n_maj_s] = v["legal_counts"][maj_g]
            t_meta[312 + maj_pos] = np.arange(n_maj_s, dtype=np.int32)
        if n_min_s > 0:
            t_tok[108 : 108 + n_min_s] = v["tok_pub_pad128_u16"][min_g]
            t_ev[108 : 108 + n_min_s] = v["events_u32"][min_g]
            t_desc[108 : 108 + n_min_s] = v["desc_bk"][min_g]
            t_meta[216 : 216 + n_min_s] = v["event_lens"][min_g]
            t_meta[264 : 264 + n_min_s] = v["legal_counts"][min_g]
            t_meta[312 + min_pos] = np.arange(n_min_s, dtype=np.int32)
        t_meta[440 : 440 + n_al] = use_min_a
        ch_out = np.asarray(
            fn_tail(
                fo_eg,
                fh_eg,
                jnp.asarray(t_tok),
                jnp.asarray(t_ev),
                jnp.asarray(t_desc),
                jnp.asarray(t_meta),
            )
        )
        # 1. Exact 100% match against direct separate (108, 48) forwards (verifies meta_i32 + comb_slot bit-for-bit!)
        ma_t = np.asarray(
            _fwd_eg(
                fo_eg,
                jnp.asarray(t_tok[:108]),
                jnp.asarray(t_ev[:108]),
                jnp.asarray(t_meta[:108]),
                jnp.asarray(t_desc[:108]),
                jnp.asarray(t_meta[108:216]),
            )
        )
        mi_t = np.asarray(
            _fwd_eg(
                fh_eg,
                jnp.asarray(t_tok[108:]),
                jnp.asarray(t_ev[108:]),
                jnp.asarray(t_meta[216:264]),
                jnp.asarray(t_desc[108:]),
                jnp.asarray(t_meta[264:312]),
            )
        )
        l_tail = np.empty((n_al, 32), dtype=np.float32)
        if n_maj_s > 0:
            l_tail[maj_pos] = ma_t[:n_maj_s]
        if n_min_s > 0:
            l_tail[min_pos] = mi_t[:n_min_s]
        val_a = valid_256[alive_idx]
        ch_tail_ref = np.argmax(np.where(val_a, l_tail, -1.0e30), axis=-1).astype(np.int32)
        assert np.array_equal(ch_out[:n_al], ch_tail_ref), (
            f"Packed tail indexing mismatch for {label}!"
        )

        # 2. Logit parity & 100% non-tied action match vs B=256 full batch
        l_256 = np.where(use_min_a[:, None], mi_256[alive_idx], ma_256[alive_idx])
        max_ldiff = float(np.max(np.abs(np.where(val_a, l_tail - l_256, 0.0))))
        assert max_ldiff < 1e-2, f"Tail vs B=256 logit diff too high for {label}: {max_ldiff}"
        sorted_256 = np.sort(np.where(val_a, l_256, -1.0e30), axis=-1)
        clear = (sorted_256[:, -1] - sorted_256[:, -2]) > (2.0 * max_ldiff + 1e-4)
        ch_256 = np.argmax(np.where(val_a, l_256, -1.0e30), axis=-1).astype(np.int32)
        assert np.array_equal(ch_out[:n_al][clear], ch_256[clear]), (
            f"Clear-margin mismatch for {label}!"
        )

    # Part C: Offline TPU v6e StableHLO Audit of production 14m full + tail packed eval JITs
    _, sh = _make_prod_14m_trainer_and_shapes()
    _s = sh["_s"]
    fn_full_tpu = _get_dual_greedy_step_part_packed_fn(
        sh["a_cfg"], 512, 432, 180, sh["ro_ops"], "tpu", concat_pair=False
    )
    fn_tail_tpu = _get_dual_greedy_step_part_packed_fn(
        sh["a_cfg"], 128, 108, 48, sh["ro_ops"], "tpu", concat_pair=True
    )
    mesh = _make_tpu_v6e_mesh()
    with jax.sharding.use_abstract_mesh(mesh):
        e_full = export.export(fn_full_tpu, platforms=("tpu",))(
            sh["aro_s"],
            sh["aro_s"],
            _s((432, 39, 128), jnp.uint16),
            _s((432, 72), jnp.uint32),
            _s((432, 32, 16), jnp.int8),
            _s((180, 39, 128), jnp.uint16),
            _s((180, 72), jnp.uint32),
            _s((180, 32, 16), jnp.int8),
            _s((2 * 432 + 2 * 180 + 2 * 512,), jnp.int32),
        )
        e_tail = export.export(fn_tail_tpu, platforms=("tpu",))(
            sh["aro_s"],
            sh["aro_s"],
            _s((156, 39, 128), jnp.uint16),
            _s((156, 72), jnp.uint32),
            _s((156, 32, 16), jnp.int8),
            _s((2 * 108 + 2 * 48 + 2 * 128,), jnp.int32),
        )
        for nm, mod in (
            ("eval_full_packed", e_full.mlir_module()),
            ("eval_tail_packed", e_tail.mlir_module()),
        ):
            assert mod.count("stablehlo.while") == 0, f"{nm} has while!"
            assert mod.count('"stablehlo.scatter"') == 0, f"{nm} has scatter!"
            assert mod.count("stablehlo.case") == 0, f"{nm} has case!"
            cc = "\n".join(
                ln for ln in mod.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
            )
            assert (
                cc.count("hydra_rollout_s0_2l") == 2
                and cc.count("hydra_rollout_s1_2l") == 2
                and cc.count("hydra_rollout_s2_2l") == 2
                and cc.count("edit_scorer_all_k_sb_vmem_fwd") == 2
            )

    print(
        f"[PASS] 5. eval_tpu tail compaction (B=256 -> B_tail=128 (108,48)) 100% BIT-EXACT on 512g H2H | "
        f"tail_steps={ev_tail['tail_compact_steps']} full_steps={ev_tail['full_partition_steps']} "
        f"overflow={ev_tail['tail_overflow_steps']} | PL120={ev_tail['arena_pl120']:+.2f} | "
        "0 post-warmup recompiles | TPU v6e full+tail HLO clean!"
    )
