from __future__ import annotations

try:
    from _wave28_rl_perf_common import (
        CAND_FEAT_COLS_V73,
        PRIV_EXTRA_COLS,
        TOK_EXT_COLS_V73,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        V72RlConfig,
        _build_ema_compact_indices,
        _build_raw_k_slot_views,
        _compute_ema_compact_groups,
        _flat_raw_k_split_bounds,
        _make_lean_raw_k_slices,
        _make_raw_k_slices,
        _MockFlatRawKPool,
        _suspend_cyclic_gc,
        _tiny_cfgs,
        _unpack_flat_raw_k_split_bf16,
        gc,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
    )
except ModuleNotFoundError:
    from tests._wave28_rl_perf_common import (
        CAND_FEAT_COLS_V73,
        PRIV_EXTRA_COLS,
        TOK_EXT_COLS_V73,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        V72RlConfig,
        _build_ema_compact_indices,
        _build_raw_k_slot_views,
        _compute_ema_compact_groups,
        _flat_raw_k_split_bounds,
        _make_lean_raw_k_slices,
        _make_raw_k_slices,
        _MockFlatRawKPool,
        _suspend_cyclic_gc,
        _tiny_cfgs,
        _unpack_flat_raw_k_split_bf16,
        gc,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
    )


def test_1_ema_compact_groups_sizing_and_zero_overflow() -> None:
    """Verify dynamic `_ema_compact_groups` across Phase-2A (0.1625), 0.0, 0.25, 0.30, 0.50."""
    # Exact sizing table for production n_groups = 128
    assert _compute_ema_compact_groups(128, 0.0) == 120
    assert _compute_ema_compact_groups(128, 0.1625) == 108
    assert _compute_ema_compact_groups(128, 0.25) == 96
    assert _compute_ema_compact_groups(128, 0.30) == 92
    assert _compute_ema_compact_groups(128, 0.50) == 64

    # Backward compatibility for legacy 32-group and 8-group tests at f=0.25
    assert _compute_ema_compact_groups(32, 0.25) == 24
    assert _compute_ema_compact_groups(8, 0.25) == 6

    # Tiny n_groups = 4 & 2 stay safe with zero crashes
    assert _compute_ema_compact_groups(4, 0.0) == 3
    assert _compute_ema_compact_groups(4, 0.1625) == 4
    assert _compute_ema_compact_groups(4, 0.30) == 3
    assert _compute_ema_compact_groups(4, 0.50) == 2
    assert _compute_ema_compact_groups(2, 0.1625) == 2

    # Prove ZERO overflow at Phase-2A (128 groups x 2048 = 262,144 rows, 209,700 active hero = 80.0%)
    n_grp = 128
    B_m = 2048
    n_tot = n_grp * B_m
    rng = np.random.default_rng(2811)
    lc_flat = np.full((n_tot,), 4, dtype=np.int32)
    hero_flat = np.zeros((n_tot,), dtype=np.bool_)
    active_idx = rng.choice(n_tot, size=209_700, replace=False)
    hero_flat[active_idx] = True
    lc_2d = lc_flat.reshape(n_grp, B_m)
    hero_2d = hero_flat.reshape(n_grp, B_m)

    # Old fixed 96-group bucket overflows on Phase-2A (196,608 < 209,700)
    assert _build_ema_compact_indices(lc_2d, hero_2d, n_grp, 96, B_m) is None
    # New dynamic 108-group bucket fits cleanly (221,184 > 209,700, 0% overflow, -15.6% FLOPs)
    g108 = _compute_ema_compact_groups(n_grp, 0.1625)
    pair_ok = _build_ema_compact_indices(lc_2d, hero_2d, n_grp, g108, B_m)
    assert pair_ok is not None
    assert pair_ok[0].shape == (108, B_m) and pair_ok[1].shape == (n_grp, B_m)

    # Verify Hydra3TpuTrainer wires `_league_eff_opp_frac` into `_ema_compact_groups` cleanly
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    for n_g_test, mix_t, exp_g, exp_can in (
        (128, (0.70, 0.10, 0.05, 0.15), 108, True),
        (128, (0.0, 0.0, 0.0, 0.0), 120, True),
        (4, (0.70, 0.10, 0.05, 0.15), 4, False),
        (4, (0.0, 0.0, 0.40, 0.60), 2, True),
    ):
        is_sp = sum(mix_t) == 0.0
        rl_cfg = V72RlConfig(
            gens=2,
            batch_per_cohort=4,
            num_cohorts=2,
            horizon=n_g_test // 2,
            ppo_epochs=1,
            critic_epochs=1,
            num_minibatches=1,
            use_muon=False,
            opt_mode="adamw",
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            b1_weight=0.0,
            b2_weight=0.0,
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            frozen_league_frac=0.0 if is_sp else 0.25,
            league_table_mix=None if is_sp else mix_t,
        )
        tr = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=1, seed=2812, auto_warmup_compile=False
        )
        try:
            assert tr._ema_compact_groups == exp_g, (
                f"n_g={n_g_test} mix={mix_t}: got {tr._ema_compact_groups}, expected {exp_g}"
            )
            assert tr._can_compact_ema is exp_can
            if exp_can:
                assert tr._sweep_and_gae_ema_compact is not None
            else:
                assert tr._sweep_and_gae_ema_compact is None
            if is_sp:
                assert tr._ema_compact_groups_sp == 120
                assert tr._sweep_and_gae_ema_compact_sp is not None
        finally:
            tr.close()


def test_2_dead_belief_staging_skip_and_bit_exact_updates() -> None:
    """Verify lean raw-K omits 51.4 MB/gen of dead b1/b2 & produces bit-exact actor/critic updates."""
    # 2a. Exact 196 B/row = 51.38 MB/gen (at 128 x 2048 = 262,144 rows) layout compaction proof
    for wv in (6, 7):
        sl_full = _make_raw_k_slices(16, 128, wire_version=wv)
        can_lean, sl_lean, lean_end = _make_lean_raw_k_slices(sl_full, 2048)
        assert can_lean
        saved_words = int(sl_full["total_words"]) - lean_end
        # 37 + 6 + 6 = 49 u32 words/row -> 49 * 2048 = 100,352 words = 401,408 B/group -> 51.38 MB/gen
        assert saved_words == 49 * 2048
        assert saved_words * 4 * 128 == 51_380_224
        can_sp_f, _, _, _, _, st_f = _flat_raw_k_split_bounds(sl_full, 2048)
        can_sp_l, _, _, _, _, st_l = _flat_raw_k_split_bounds(sl_lean, 2048)
        assert can_sp_f and can_sp_l and (st_f == st_l)

    # 2b. Bit-exact raw-K staging & split-BF16 unpack (with poisoned b1/b2 proving zero reads)
    K, Bc, G = 2, 8, 2
    B_m = K * Bc
    sl_f = _make_raw_k_slices(K, Bc, wire_version=7)
    can_l, sl_l, lean_end = _make_lean_raw_k_slices(sl_f, B_m)
    assert can_l
    _, _, _, _, _, s_tail = _flat_raw_k_split_bounds(sl_f, B_m)
    bf16_dt = np.dtype(jnp.bfloat16)
    rng = np.random.default_rng(2821)

    bf_full_g: list[jax.Array] = []
    tail_full_g: list[jax.Array] = []
    bf_lean_g: list[jax.Array] = []
    tail_lean_g: list[jax.Array] = []
    for _ in range(G):
        raw_f = np.zeros((int(sl_f["total_words"]),), dtype=np.uint32)
        raw_l = np.zeros((int(sl_f["total_words"]),), dtype=np.uint32)
        vf = _build_raw_k_slot_views(raw_f, sl_f, K, Bc, wire_version=7, skip_belief_targets=False)
        vl = _build_raw_k_slot_views(raw_l, sl_l, K, Bc, wire_version=7, skip_belief_targets=True)
        for k_slot in range(K):
            tok = rng.normal(0.0, 0.3, (Bc, 39, 128)).astype(bf16_dt).view(np.uint16)
            priv = rng.normal(0.0, 0.3, (Bc, 39, PRIV_EXTRA_COLS)).astype(bf16_dt).view(np.uint16)
            ev = rng.integers(0, 1000, (Bc, 96), dtype=np.uint32)
            el = rng.integers(1, 20, (Bc,), dtype=np.int32)
            dbk = rng.integers(-1, 34, (Bc, 32, 16), dtype=np.int8)
            lc = rng.integers(1, 7, (Bc,), dtype=np.int32)
            b1 = rng.integers(0, 3, (Bc, 4, 37), dtype=np.uint8)
            b2w = rng.integers(0, 1 << 30, (Bc, 6), dtype=np.uint32)
            b2d = rng.integers(0, 1 << 30, (Bc, 6), dtype=np.uint32)
            seat = rng.integers(0, 4, (Bc,), dtype=np.int32)
            ext = rng.normal(0.0, 0.2, (Bc, 39, TOK_EXT_COLS_V73)).astype(bf16_dt).view(np.uint16)
            cf = rng.normal(0.0, 0.2, (Bc, 32, CAND_FEAT_COLS_V73)).astype(bf16_dt).view(np.uint16)
            for idx_c, arr_c in (
                (0, tok),
                (1, priv),
                (2, ev),
                (3, el),
                (4, dbk),
                (5, lc),
                (9, seat),
                (10, ext),
                (11, cf),
            ):
                np.copyto(vf[idx_c][k_slot], arr_c)
                np.copyto(vl[idx_c][k_slot], arr_c)
            np.copyto(vf[6][k_slot], b1)
            np.copyto(vf[7][k_slot], b2w)
            np.copyto(vf[8][k_slot], b2d)
        bf_full_g.append(jnp.asarray(raw_f[:s_tail].view(bf16_dt).copy()))
        tail_full_g.append(jnp.asarray(raw_f[s_tail:].copy()))
        bf_lean_g.append(jnp.asarray(raw_l[:s_tail].view(bf16_dt).copy()))
        tail_lean_g.append(jnp.asarray(raw_l[s_tail:lean_end].copy()))

    pk_full = _unpack_flat_raw_k_split_bf16(
        tuple(bf_full_g),
        tuple(tail_full_g),
        G,
        B_m,
        sl_f,
        wire_version=7,
        skip_belief_targets=False,
    )
    pk_lean = _unpack_flat_raw_k_split_bf16(
        tuple(bf_lean_g), tuple(tail_lean_g), G, B_m, sl_l, wire_version=7, skip_belief_targets=True
    )
    assert pk_lean.b1_cd1_u8.shape == (G, 1, 1, 1)
    assert pk_lean.b2_wait_u32.shape == (G, 1, 1, 1)
    assert pk_lean.b2_danger_u32.shape == (G, 1, 1, 1)
    for fld in (
        "tok_pub_bf16",
        "priv_extra_bf16",
        "events_u32",
        "event_lens",
        "desc_bk",
        "legal_counts",
        "actor_seat",
        "tok_ext_bf16",
        "cand_feat_bf16",
    ):
        a_f = getattr(pk_full, fld)
        a_l = getattr(pk_lean, fld)
        assert np.array_equal(np.asarray(a_f), np.asarray(a_l)), f"Field {fld} mismatch!"

    # 2c. End-to-end actor_mb_step & run_generation bit-exact parity (full b1/b2 vs lean dummy b1/b2)
    a_cfg, q_cfg = _tiny_cfgs(wire_version=7)
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=64,
        num_cohorts=2,
        horizon=4,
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
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=2822)
    qp = init_model_params(q_cfg, seed=2823)
    st_clean = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2824, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_poison = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=2824, device=dev, use_muon=False, opt_mode="adamw"
    )
    opp_p = init_model_params(a_cfg, seed=2825)

    tr_a = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=2826, auto_warmup_compile=False
    )
    tr_b = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=2826, auto_warmup_compile=False
    )
    assert tr_a._skip_belief_targets and tr_b._skip_belief_targets
    # Direct actor_mb_step parity: full non-zero b1/b2 tensors vs lean (G,1,1,1) dummy tensors
    pk_mb_full = PackedRolloutGroup(
        tok_pub_bf16=jnp.concatenate([pk_full.tok_pub_bf16] * 2, axis=0),
        priv_extra_bf16=jnp.concatenate([pk_full.priv_extra_bf16] * 2, axis=0),
        events_u32=jnp.concatenate([pk_full.events_u32] * 2, axis=0),
        event_lens=jnp.concatenate([pk_full.event_lens] * 2, axis=0),
        desc_bk=jnp.concatenate([pk_full.desc_bk] * 2, axis=0),
        legal_counts=jnp.concatenate([pk_full.legal_counts] * 2, axis=0),
        b1_cd1_u8=jnp.concatenate([pk_full.b1_cd1_u8] * 2, axis=0),
        b2_wait_u32=jnp.concatenate([pk_full.b2_wait_u32] * 2, axis=0),
        b2_danger_u32=jnp.concatenate([pk_full.b2_danger_u32] * 2, axis=0),
        actor_seat=jnp.concatenate([pk_full.actor_seat] * 2, axis=0),
        tok_ext_bf16=jnp.concatenate([pk_full.tok_ext_bf16] * 2, axis=0)
        if pk_full.tok_ext_bf16 is not None
        else None,
        cand_feat_bf16=jnp.concatenate([pk_full.cand_feat_bf16] * 2, axis=0)
        if pk_full.cand_feat_bf16 is not None
        else None,
    )
    pk_mb_lean = pk_mb_full._replace(
        b1_cd1_u8=jnp.zeros((4, 1, 1, 1), dtype=jnp.uint8),
        b2_wait_u32=jnp.zeros((4, 1, 1, 1), dtype=jnp.uint32),
        b2_danger_u32=jnp.zeros((4, 1, 1, 1), dtype=jnp.uint32),
    )
    ch_d = jnp.zeros((4, B_m), dtype=jnp.int32)
    old_d = jnp.full((4, B_m, 32), -2.0, dtype=jnp.float32)
    ema_d = jnp.full((4, B_m, 32), -2.0, dtype=jnp.float32)
    q_d = jnp.zeros((4, B_m, 32), dtype=jnp.float32)
    hero_d = jnp.ones((4, B_m), dtype=jnp.bool_)
    adv_d = jnp.asarray(rng.normal(0.0, 0.5, (4, B_m)), dtype=jnp.float32)
    rk4_d = jnp.full((4, B_m, 4, 4), 0.25, dtype=jnp.float32)
    hlg_d = jnp.zeros((4, B_m), dtype=jnp.float32)
    hlgm_d = jnp.ones((4, B_m), dtype=jnp.float32)
    idx_d = jnp.arange(4, dtype=jnp.int32)
    out_mb_full = tr_a._actor_mb_step(
        jax.tree.map(jnp.copy, st_clean.actor),
        jax.tree.map(jnp.copy, st_clean.actor_opt),
        pk_mb_full,
        ch_d,
        old_d,
        ema_d,
        q_d,
        hero_d,
        adv_d,
        rk4_d,
        hlg_d,
        hlgm_d,
        idx_d,
        jnp.float32(1e-4),
        jnp.float32(0.0),
        jnp.float32(0.01),
        jnp.float32(0.0),
    )
    out_mb_lean = tr_a._actor_mb_step(
        jax.tree.map(jnp.copy, st_clean.actor),
        jax.tree.map(jnp.copy, st_clean.actor_opt),
        pk_mb_lean,
        ch_d,
        old_d,
        ema_d,
        q_d,
        hero_d,
        adv_d,
        rk4_d,
        hlg_d,
        hlgm_d,
        idx_d,
        jnp.float32(1e-4),
        jnp.float32(0.0),
        jnp.float32(0.01),
        jnp.float32(0.0),
    )
    for k in out_mb_full[0]:
        diff_p = float(jnp.max(jnp.abs(out_mb_full[0][k] - out_mb_lean[0][k])))
        assert diff_p == 0.0, (
            f"actor_mb_step param {k} differed between full vs lean b1/b2: {diff_p}"
        )
    assert "loss_total" in out_mb_full[2] and "loss_pg" in out_mb_full[2]
    for k in out_mb_full[2]:
        diff_l = float(jnp.max(jnp.abs(out_mb_full[2][k] - out_mb_lean[2][k])))
        assert diff_l == 0.0, f"actor_mb_step aux[{k}] differed: {diff_l}"

    # Full run_generation parity: clean b1/b2 vs poisoned b1/b2 (proving dead buffers are never read)
    enc_belief_flags: list[bool] = []
    pool_clean = _MockFlatRawKPool(
        num_cohorts=2,
        batch_per_cohort=64,
        wire_version=7,
        seed=2827,
        poison_belief_reads=False,
        record_encode_belief=enc_belief_flags,
    )
    pool_poison = _MockFlatRawKPool(
        num_cohorts=2, batch_per_cohort=64, wire_version=7, seed=2827, poison_belief_reads=True
    )
    try:
        st_out_a, m_a = tr_a.run_generation(st_clean, pool_clean, gen=1, league_opp=opp_p)
        st_out_b, m_b = tr_b.run_generation(st_poison, pool_poison, gen=1, league_opp=opp_p)
        assert tr_a._last_gen_skipped_belief_targets and tr_b._last_gen_skipped_belief_targets
        assert len(enc_belief_flags) == 8 and all(eb is False for eb in enc_belief_flags), (
            f"Expected encode_belief=False forwarded to step_and_encode, got {enc_belief_flags}"
        )
        for k in st_out_a.actor:
            d = float(jnp.max(jnp.abs(st_out_a.actor[k] - st_out_b.actor[k])))
            assert d == 0.0, f"Actor param {k} differed with poisoned dead b1/b2: {d}"
        for k in st_out_a.privq:
            d = float(jnp.max(jnp.abs(st_out_a.privq[k] - st_out_b.privq[k])))
            assert d == 0.0, f"PrivQ param {k} differed with poisoned dead b1/b2: {d}"
        assert m_a["actor/loss_total"] == m_b["actor/loss_total"]
    finally:
        tr_a.close()
        tr_b.close()


def test_3_gc_guard_disables_during_rollout_and_restores_on_exception() -> None:
    """Verify `_suspend_cyclic_gc` disables GC during rollout and restores state even on error."""
    orig_gc = gc.isenabled()
    try:
        # Case A: GC initially enabled -> disabled inside, restored on normal exit & exception
        gc.enable()
        assert gc.isenabled()
        with _suspend_cyclic_gc():
            assert not gc.isenabled()
        assert gc.isenabled()

        raised = False
        try:
            with _suspend_cyclic_gc():
                assert not gc.isenabled()
                raise RuntimeError("boom")
        except RuntimeError:
            raised = True
        assert raised and gc.isenabled()

        # Case B: GC initially disabled -> stays disabled inside and after normal exit & exception
        gc.disable()
        assert not gc.isenabled()
        with _suspend_cyclic_gc():
            assert not gc.isenabled()
        assert not gc.isenabled()

        raised = False
        try:
            with _suspend_cyclic_gc():
                assert not gc.isenabled()
                raise ValueError("boom2")
        except ValueError:
            raised = True
        assert raised and (not gc.isenabled())

        # Case C: Real Hydra3TpuTrainer.run_generation disables GC inside step_and_encode & restores
        gc.enable()
        a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
        rl_cfg = V72RlConfig(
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
            b1_weight=0.0,
            b2_weight=0.0,
            tv_critic_slots=0,
            fork_max_count=0,
            critic_replay_gens=0,
            frozen_league_frac=0.0,
        )
        dev = jax.devices()[0]
        ap = init_model_params(a_cfg, seed=2831)
        qp = init_model_params(q_cfg, seed=2832)
        st = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=2833, device=dev, use_muon=False, opt_mode="adamw"
        )
        tr = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=2834, auto_warmup_compile=False
        )
        try:
            gc_flags_ok: list[bool] = []
            pool_ok = _MockFlatRawKPool(
                num_cohorts=2,
                batch_per_cohort=64,
                wire_version=6,
                seed=2835,
                record_gc_enabled=gc_flags_ok,
            )
            st_after_ok, _ = tr.run_generation(st, pool_ok, gen=1)
            assert len(gc_flags_ok) == 8 and all(not flg for flg in gc_flags_ok)
            assert gc.isenabled(), "GC was not re-enabled after normal run_generation!"

            gc_flags_err: list[bool] = []
            pool_err = _MockFlatRawKPool(
                num_cohorts=2,
                batch_per_cohort=64,
                wire_version=6,
                seed=2836,
                fail_on_step=2,
                record_gc_enabled=gc_flags_err,
            )
            failed = False
            try:
                tr.run_generation(st_after_ok, pool_err, gen=2)
            except RuntimeError as exc:
                failed = "injected rollout step failure" in str(exc)
            assert failed
            assert len(gc_flags_err) >= 3 and all(not flg for flg in gc_flags_err)
            assert gc.isenabled(), "GC was not re-enabled after rollout exception!"
        finally:
            tr.close()
    finally:
        if orig_gc:
            gc.enable()
        else:
            gc.disable()
