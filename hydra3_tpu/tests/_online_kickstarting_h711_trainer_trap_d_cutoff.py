from __future__ import annotations

try:
    from _online_kickstarting_h711_common import (
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        V72ModelConfig,
        V72RlConfig,
        _build_ema_compact_indices,
        _TinyKsPool,
        init_model_params,
        jnp,
        make_initial_train_state,
        math,
        np,
        time,
    )
except ModuleNotFoundError:
    from tests._online_kickstarting_h711_common import (
        PUBLIC_WIRE_WIDTH,
        Any,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        V72ModelConfig,
        V72RlConfig,
        _build_ema_compact_indices,
        _TinyKsPool,
        init_model_params,
        jnp,
        make_initial_train_state,
        math,
        np,
        time,
    )


def test_4_trainer_trap_d_cutoff_zero_calls_and_compaction_parity() -> None:
    """Verify Trap D, 2-gen cutoff (1 call Gen 1 -> 0 calls Gen 2), compaction & dual warmup."""
    t0 = time.perf_counter()
    a_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    q_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True)
    rl_ks = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        kl_ema_beta=0.05,
        kl_ema_end=-1.0,
        kl_ema_power=0.0,
        use_vgrp=False,
        kickstart_teacher_ckpt="__synthetic__",
        kickstart_beta_start=0.50,
        kickstart_temp=1.75,
        kickstart_decay_gens=1,
        kickstart_schedule="linear",
        kickstart_suppress_kl_ema=True,
    )
    ap = init_model_params(a_cfg, seed=81)
    qp = init_model_params(q_cfg, seed=82)
    st = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=83)
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_ks, pack_steps=2, seed=84, auto_warmup_compile=False)

    # Trap D assertion: _use_dynamic_kl_ema MUST be True even though kl_ema_end == -1.0!
    assert tr._has_kickstart is True
    assert tr._use_dynamic_kl_ema is True, (
        "Trap D bug: _use_dynamic_kl_ema is False when kickstart_suppress_kl_ema=True & kl_ema_end=-1.0!"
    )

    # Verify compacted vs full H711 teacher parity on n_grp_total == 4 (can_compact_ema=True, 3 compact groups).
    assert tr._ks_teacher_full_fn is not None and tr._ks_teacher_compact_fn is not None
    rng = np.random.default_rng(85)
    G = (rl_ks.num_cohorts * rl_ks.horizon) // tr.pack_steps
    Bm = tr.pack_steps * rl_ks.batch_per_cohort
    tok_g = jnp.asarray(
        rng.normal(0.0, 0.3, (G, Bm, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    desc_g = np.full((G, Bm, 32, 16), -1, dtype=np.int8)
    lc_g = np.full((G, Bm), 4, dtype=np.int32)
    hero_g = np.ones((G, Bm), dtype=np.bool_)
    # Mark 25% of rows inactive (lc=1 or non-hero) so active rows fit inside 3/4 compaction bucket.
    hero_g[0, :] = False
    lc_g[1, :4] = 1
    for g_i in range(G):
        for b_i in range(Bm):
            for k in range(int(lc_g[g_i, b_i])):
                desc_g[g_i, b_i, k, 1] = 1
                desc_g[g_i, b_i, k, 3] = k
    pkt_test = PackedRolloutGroup(
        tok_pub_bf16=tok_g,
        priv_extra_bf16=jnp.zeros((G, Bm, 39, 16), dtype=jnp.bfloat16),
        events_u32=jnp.zeros((G, Bm, 72), dtype=jnp.uint32),
        event_lens=jnp.ones((G, Bm), dtype=jnp.int32),
        desc_bk=jnp.asarray(desc_g),
        legal_counts=jnp.asarray(lc_g),
        b1_cd1_u8=jnp.zeros((G, Bm, 4, 37), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((G, Bm, 3, 2), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((G, Bm, 3, 2), dtype=jnp.uint32),
        actor_seat=jnp.zeros((G, Bm), dtype=jnp.int32),
    )
    cmp_pair = _build_ema_compact_indices(lc_g, hero_g, G, tr._ema_compact_groups, Bm)
    assert cmp_pair is not None
    lp_full = tr._ks_teacher_full_fn(pkt_test)
    lp_cmp = tr._ks_teacher_compact_fn(pkt_test, jnp.asarray(cmp_pair[0]), jnp.asarray(cmp_pair[1]))
    act_mask = (lc_g >= 2) & hero_g
    cmp_diff = float(jnp.max(jnp.abs(lp_full[act_mask] - lp_cmp[act_mask])))
    assert cmp_diff < 1.0e-6, f"Compacted vs full H711 teacher mismatch: {cmp_diff:.2e}"

    # Verify dual warmup compile succeeds cleanly (both ks_active=True and ks_active=False lowered).
    warm_t = tr.warmup_compile(
        st,
        force_on_cpu=True,
        use_host_partition=False,
        use_2cohort_forks=False,
        use_flat_rollout=False,
        use_flat_raw_k=False,
    )
    assert "compile_ks_teacher_full_s" in warm_t, (
        f"Missing compile_ks_teacher_full_s in warmup: {sorted(warm_t)}"
    )
    assert "compile_actor_mb_step_ks_s" in warm_t, (
        f"Missing compile_actor_mb_step_ks_s in warmup: {sorted(warm_t)}"
    )
    assert "compile_actor_mb_step_s" in warm_t, (
        f"Missing compile_actor_mb_step_s in warmup: {sorted(warm_t)}"
    )

    # Wrap teacher call sites to prove Gen 1 calls H711 once and Gen 2 calls H711 EXACTLY 0 times!
    teacher_calls = {"count": 0}
    orig_full = tr._ks_teacher_full_fn
    orig_cmp = tr._ks_teacher_compact_fn
    orig_cmp_sp = tr._ks_teacher_compact_sp_fn

    def _wrap_teacher(fn: Any):
        def _wrapped(*args, **kwargs):
            teacher_calls["count"] += 1
            return fn(*args, **kwargs)

        return _wrapped

    tr._ks_teacher_full_fn = _wrap_teacher(orig_full)
    if orig_cmp is not None:
        tr._ks_teacher_compact_fn = _wrap_teacher(orig_cmp)
    if orig_cmp_sp is not None:
        tr._ks_teacher_compact_sp_fn = _wrap_teacher(orig_cmp_sp)

    pool = _TinyKsPool(batch=8, num_cohorts=2)
    st, m1 = tr.run_generation(st, pool, gen=1)
    assert abs(m1["kickstart_beta"] - 0.50) < 1.0e-7, f"Gen 1 kickstart_beta={m1['kickstart_beta']}"
    assert abs(m1["kl_ema_beta"] - 0.0) < 1.0e-7, f"Gen 1 kl_ema_beta={m1['kl_ema_beta']}"
    assert m1["ks_loss"] > 0.0 and math.isfinite(m1["ks_loss"]), f"Gen 1 ks_loss={m1['ks_loss']}"
    assert m1["ks_kl_fwd"] > 0.0 and math.isfinite(m1["ks_kl_fwd"])
    assert 0.0 <= m1["ks_top1_agree"] <= 1.0
    assert m1["ks_grad_ratio"] >= 0.0 and math.isfinite(m1["ks_grad_ratio"])
    assert m1["kickstart_ms"] > 0.0
    assert teacher_calls["count"] == 1 and tr._ks_teacher_calls == 1, (
        f"Expected exactly 1 H711 teacher call at Gen 1, got proxy={teacher_calls['count']} "
        f"counter={tr._ks_teacher_calls}"
    )

    st, m2 = tr.run_generation(st, pool, gen=2)
    assert m2["kickstart_beta"] == 0.0, f"Gen 2 kickstart_beta={m2['kickstart_beta']}"
    assert abs(m2["kl_ema_beta"] - 0.05) < 1.0e-7, f"Gen 2 kl_ema_beta={m2['kl_ema_beta']}"
    assert m2["ks_loss"] == 0.0, f"Gen 2 ks_loss={m2['ks_loss']}"
    assert m2["ks_kl_fwd"] == 0.0
    assert m2["ks_top1_agree"] == 0.0
    assert m2["ks_grad_ratio"] == 0.0
    assert m2["kickstart_ms"] == 0.0
    assert teacher_calls["count"] == 1 and tr._ks_teacher_calls == 1, (
        f"Expected 0 H711 teacher calls at Gen 2 (cumulative 1), got proxy={teacher_calls['count']} "
        f"counter={tr._ks_teacher_calls}"
    )
    tr.close()

    print(
        "[PASS] 4. Trainer Trap D, 2-Gen Cutoff & Compaction Parity "
        f"(cmp_diff={cmp_diff:.1e}, gen1_ks_loss={m1['ks_loss']:.4f}, "
        f"gen1_calls=1, gen2_calls=0) [{time.perf_counter() - t0:.2f}s]"
    )
