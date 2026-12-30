from __future__ import annotations

from ._wave52_sol_jax_utils import (
    PUBLIC_WIRE_WIDTH,
    Any,
    Hydra3TpuTrainer,
    V72RlConfig,
    _choose_n_sub_6g_all_k,
    _make_raw_k_slices,
    _MockFlatRawKPool,
    _put_one,
    jax,
    jnp,
    np,
    time,
)
from ._wave52_sol_kpipe_parity import _fast_cfgs, _fill_raw_k_slab, _StampedFlatRawKPool
from ._wave52_sol_parity_config_and_kernel_utils import (
    PRIV_EXTRA_COLS,
    _choose_fused_bt,
    _make_lean_raw_k_slices,
    _make_part_slices,
    _put_tuple,
    compact_partition_sizes,
    init_model_params,
)
from ._wave52_sol_parity_trainer_utils import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    _active_opp_slots_tick,
    _is_cpu_device,
    _put_raw_step,
    make_initial_train_state,
)


def test_b_compact_partition_sizes_120_and_overflow_fallback() -> None:
    """Verify B_hero=120 tile divisibility (40 SBs = 5 Dual-512 tiles) & overflow fallback parity."""
    b_hero, b_opp = compact_partition_sizes(128, 0.1625)
    assert (b_hero, b_opp) == (120, 48), f"Expected (120, 48), got {(b_hero, b_opp)}"
    assert b_hero % 3 == 0 and (b_hero // 3) == 40
    assert (b_hero // 3) % 8 == 0
    assert b_hero % 12 == 0 and b_hero % 24 == 0
    assert b_opp % 3 == 0 and (b_opp // 3) == 16 and (b_opp // 3) % 8 == 0

    bt_gru, b_pad_gru = _choose_fused_bt(b_hero, 384)
    assert (bt_gru, b_pad_gru) == (128, 128)
    assert _choose_n_sub_6g_all_k(b_hero // 3) == 4

    assert compact_partition_sizes(64, 0.25) == (60, 36)
    assert compact_partition_sizes(128, 0.25) == (120, 60)
    assert compact_partition_sizes(256, 0.25) == (228, 108)
    assert compact_partition_sizes(512, 0.25) == (432, 180)
    assert compact_partition_sizes(1024, 0.25) == (840, 336)

    a_cfg, q_cfg = _fast_cfgs(wire_version=7, readout_mode="edit_scorer")
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=128,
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
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5221)
    opp_p = init_model_params(a_cfg, seed=5223)
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=4, device=dev, seed=5224, auto_warmup_compile=False
    )
    try:
        assert abs(tr._league_eff_opp_frac - 0.1625) < 1.0e-9
        assert (tr._b_hero, tr._b_opp) == (120, 48)
        assert tr._b_hero_3 == 120

        pool = _MockFlatRawKPool(num_cohorts=2, batch_per_cohort=128, wire_version=7, seed=5225)
        is_frz = np.zeros((128,), dtype=np.bool_)
        is_frz[[7, 41, 119]] = True
        _, n_maj, n_min, ovf, _, _ = pool.pack_rollout_step_flat_u32(
            0, is_frz, tr._b_hero, tr._b_opp
        )
        assert ovf and n_maj == 125 and n_min == 3

        v0 = pool.views(0)
        a_ro = tr._with_actor_ro(ap, cache_kind="actor")
        o_ro = tr._with_actor_ro(opp_p, cache_kind="opp_ovf")
        rk = jax.random.key(5226)
        pkt_d = _put_raw_step(v0, tr._sharding, dummy_belief_dev=tr._dummy_belief_dev)
        frz_d = _put_one(is_frz, tr._sharding, is_cpu=tr._is_cpu)
        _, ch_ovf, lp_ovf, hero_ovf = tr._rollout_step_league_full_w8(a_ro, o_ro, pkt_d, rk, frz_d)

        is_frz_ok = np.zeros((128,), dtype=np.bool_)
        is_frz_ok[:20] = True
        flat_u32, nm_ok, nn_ok, ovf_ok, maj_g, min_g = pool.pack_rollout_step_flat_u32(
            0, is_frz_ok, tr._b_hero, tr._b_opp
        )
        assert (not ovf_ok) and nm_ok == 108 and nn_ok == 20
        flat_fn = tr._get_rollout_step_league_flat_u32_fn(
            _make_part_slices(tr._b_hero, tr._b_opp, wire_version=7)
        )
        a_inf = tr._with_actor_infer(ap, cache_kind="actor")
        o_inf = tr._with_actor_infer(opp_p, cache_kind="opp_ok")
        _, _both_ch, both_lp = flat_fn(
            a_inf,
            o_inf,
            _put_one(flat_u32, tr._sharding, is_cpu=tr._is_cpu),
            rk,
            tr._temp_one_d,
        )
        comb = np.empty((128,), dtype=np.int32)
        comb[maj_g[:nm_ok]] = np.arange(nm_ok, dtype=np.int32)
        comb[min_g[:nn_ok]] = np.arange(nn_ok, dtype=np.int32) + tr._b_hero
        unpart_lp = np.asarray(both_lp, dtype=np.float32)[comb]
        # Compare compact (B_hero=120, B_opp=48) vs (B_hero=128, B_opp=48) on identical RolloutInferParams!
        flat_u32_128, nm_128, nn_128, ovf_128, maj_128, min_128 = pool.pack_rollout_step_flat_u32(
            0, is_frz_ok, 128, 48
        )
        assert not ovf_128
        orig_bh, orig_bo, orig_tot = tr._b_hero, tr._b_opp, tr._flat_league_total_rows
        try:
            tr._b_hero, tr._b_opp, tr._flat_league_total_rows = 128, 48, 176
            flat_fn_128 = tr._get_rollout_step_league_flat_u32_fn(
                _make_part_slices(128, 48, wire_version=7)
            )
        finally:
            tr._b_hero, tr._b_opp, tr._flat_league_total_rows = orig_bh, orig_bo, orig_tot
        _, _, both_lp_128 = flat_fn_128(
            a_inf,
            o_inf,
            _put_one(flat_u32_128, tr._sharding, is_cpu=tr._is_cpu),
            rk,
            tr._temp_one_d,
        )
        comb_128 = np.empty((128,), dtype=np.int32)
        comb_128[maj_128[:nm_128]] = np.arange(nm_128, dtype=np.int32)
        comb_128[min_128[:nn_128]] = np.arange(nn_128, dtype=np.int32) + 128
        ref_lp_128 = np.asarray(both_lp_128, dtype=np.float32)[comb_128]
        lp_diff_ok = float(np.max(np.abs(unpart_lp - ref_lp_128)))
        assert lp_diff_ok <= 1.0e-5, f"B_hero=120 compact vs 128 flat logp diff={lp_diff_ok}"
        assert bool(np.array_equal(np.asarray(hero_ovf), ~is_frz))
        assert ch_ovf.shape == (128,) and lp_ovf.shape == (128, 32)
        print(
            "[PASS] test_b_compact_partition_sizes_120_and_overflow_fallback "
            f"(B_hero=120/40SB/5tiles, compact_vs_128_lp_diff={lp_diff_ok:.2e})"
        )
    finally:
        tr.close()


def test_c_one_opp_fast_path_and_is_cpu_cache() -> None:
    """Verify 1-opp active slot fast-path vs np.unique across n_frz in {0, 1, 64, 128} & _put_one."""
    rng = np.random.default_rng(5231)
    for n_frz in (0, 1, 64, 128):
        seat_slot = np.full((128,), -1, dtype=np.int32)
        if n_frz > 0:
            idx = rng.choice(128, size=n_frz, replace=False)
            seat_slot[idx] = 0
        is_frz = seat_slot != -1
        got = _active_opp_slots_tick(seat_slot, is_frz, n_opp=1, has_evicted_stragglers=False)
        ref = (
            np.unique(seat_slot[is_frz]) if bool(np.any(is_frz)) else np.empty((0,), dtype=np.int32)
        )
        assert np.array_equal(got, ref) and got.dtype == np.int32, (
            f"1-opp mismatch at n_frz={n_frz}: got={got}, ref={ref}"
        )

    seat_ev = np.full((128,), -1, dtype=np.int32)
    seat_ev[0:5] = 0
    seat_ev[10:12] = -2
    is_frz_ev = seat_ev != -1
    got_ev = _active_opp_slots_tick(seat_ev, is_frz_ev, n_opp=1, has_evicted_stragglers=True)
    assert np.array_equal(got_ev, np.array([-2, 0], dtype=np.int32))

    seat_m = np.full((128,), -1, dtype=np.int32)
    seat_m[0:10] = 2
    seat_m[10:20] = 0
    is_frz_m = seat_m != -1
    got_m = _active_opp_slots_tick(seat_m, is_frz_m, n_opp=3, has_evicted_stragglers=False)
    assert np.array_equal(got_m, np.array([0, 2], dtype=np.int32))

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    assert _is_cpu_device(dev) is True
    assert _is_cpu_device(sh) is True
    assert _is_cpu_device(sh) is True
    src = np.arange(32, dtype=np.int32)
    d_one = _put_one(src, sh, is_cpu=True)
    d_tup = _put_tuple((src,), sh, is_cpu=True)[0]
    src[:] = -999
    assert np.array_equal(np.asarray(d_one), np.arange(32, dtype=np.int32))
    assert np.array_equal(np.asarray(d_tup), np.arange(32, dtype=np.int32))
    print("[PASS] test_c_one_opp_fast_path_and_is_cpu_cache")


def test_d_chunked_unpart_both_lp_bit_exact_parity() -> None:
    """Verify per-chunk pre-unpartitioned both_lp vs legacy 2,048-buffer stack_and_pack (0.00e+00)."""
    a_cfg, q_cfg = _fast_cfgs(wire_version=7, readout_mode="edit_scorer")
    Bc = 128
    C = 1
    T = 16
    K = 16
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5241, auto_warmup_compile=False
    )
    try:
        R = tr._flat_league_total_rows
        rng = np.random.default_rng(5242)

        # 1. Exact 2,048-step (512 chunks x K_stage=4) production-size both_lp parity check!
        n_steps_prod = 2048
        k_st = 4
        n_chunks_prod = n_steps_prod // k_st
        unpart_fn = tr._get_unpart_both_lp_chunk_fn(k_st)
        both_lp_np = rng.standard_normal((n_steps_prod, R, 32)).astype(np.float32)
        both_lp_np[:, :, 20:] = np.float32(-1.0e30)
        cs_all = rng.integers(0, R, size=(n_steps_prod, Bc), dtype=np.int32)
        both_lp_list = [jnp.asarray(both_lp_np[s_i]) for s_i in range(n_steps_prod)]

        ref_old = np.asarray(
            jax.vmap(lambda lp, cs: lp[cs])(jnp.asarray(both_lp_np), jnp.asarray(cs_all)),
            dtype=np.float32,
        ).reshape(128, 2048, 32)

        chunk_outs = [
            unpart_fn(
                tuple(both_lp_list[p * k_st : (p + 1) * k_st]),
                jnp.asarray(cs_all[p * k_st : (p + 1) * k_st]),
            )
            for p in range(n_chunks_prod)
        ]
        new_old = np.asarray(jnp.stack(chunk_outs, axis=0), dtype=np.float32).reshape(128, 2048, 32)
        assert np.array_equal(new_old, ref_old), (
            f"2048-step chunked old_lp differed: max_err={float(np.max(np.abs(new_old - ref_old)))}"
        )

        # 2. Full stack_and_pack_raw_groups_flat_fn (k_stage=4, pre_unpart_old_lp=True) vs
        #    legacy stack_and_pack_raw_groups_flat_fn (k_stage=16, pre_unpart_old_lp=False)!
        n_steps = C * T
        max_ev = a_cfg.max_events
        tok_all = np.zeros((n_steps, Bc, 39, 128), dtype=np.uint16)
        tok_all[:, :, :, :PUBLIC_WIRE_WIDTH] = (
            rng.standard_normal((n_steps, Bc, 39, PUBLIC_WIRE_WIDTH))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        priv_all = (
            rng.standard_normal((n_steps, Bc, 39, PRIV_EXTRA_COLS))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        ev_all = rng.integers(0, 1000, size=(n_steps, Bc, max_ev), dtype=np.uint32)
        el_all = rng.integers(0, max_ev + 1, size=(n_steps, Bc), dtype=np.int32)
        dbk_all = rng.integers(-10, 34, size=(n_steps, Bc, 32, 16), dtype=np.int8)
        lc_all = rng.integers(1, 16, size=(n_steps, Bc), dtype=np.int32)
        seat_all = rng.integers(0, 4, size=(n_steps, Bc), dtype=np.int32)
        ext_all = (
            rng.standard_normal((n_steps, Bc, 39, TOK_EXT_COLS_V73))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        cf_all = (
            rng.standard_normal((n_steps, Bc, 32, CAND_FEAT_COLS_V73))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        ch_all = jnp.asarray(rng.integers(0, 16, size=(1, K * Bc), dtype=np.int32))
        hero_all = jnp.asarray(rng.random((1, K * Bc)) > 0.1625)

        _, sl16, _ = _make_lean_raw_k_slices(_make_raw_k_slices(16, Bc, 7), 16 * Bc)
        _, sl4, _ = _make_lean_raw_k_slices(_make_raw_k_slices(4, Bc, 7), 4 * Bc)
        legacy_fn = tr._get_stack_and_pack_raw_groups_flat_fn(
            sl16, use_both_lp=True, split_bf16=True, skip_belief_targets=True
        )
        new_fn = tr._get_stack_and_pack_raw_groups_flat_fn(
            sl4,
            use_both_lp=True,
            split_bf16=True,
            skip_belief_targets=True,
            k_stage=4,
            pre_unpart_old_lp=True,
        )

        b_g, t_g = _fill_raw_k_slab(
            sl16,
            16,
            Bc,
            tok_all,
            priv_all,
            ev_all,
            el_all,
            dbk_all,
            lc_all,
            seat_all,
            ext_all,
            cf_all,
        )
        bf16_16s, tail_16s = [jnp.asarray(b_g)], [jnp.asarray(t_g)]

        bf16_4s, tail_4s = [], []
        for p in range(4):
            s0, s1 = p * 4, (p + 1) * 4
            b_p, t_p = _fill_raw_k_slab(
                sl4,
                4,
                Bc,
                tok_all[s0:s1],
                priv_all[s0:s1],
                ev_all[s0:s1],
                el_all[s0:s1],
                dbk_all[s0:s1],
                lc_all[s0:s1],
                seat_all[s0:s1],
                ext_all[s0:s1],
                cf_all[s0:s1],
            )
            bf16_4s.append(jnp.asarray(b_p))
            tail_4s.append(jnp.asarray(t_p))

        lp_16 = tuple(both_lp_list[:n_steps])
        cs_16 = cs_all[:n_steps]
        old_4 = tuple(
            unpart_fn(lp_16[p * 4 : (p + 1) * 4], jnp.asarray(cs_16[p * 4 : (p + 1) * 4]))
            for p in range(4)
        )

        pkts_leg, ch_leg, old_leg, hero_leg = legacy_fn(
            tuple(bf16_16s), tuple(tail_16s), ch_all, lp_16, jnp.asarray(cs_16), hero_all
        )
        pkts_new, ch_new, old_new, hero_new = new_fn(
            tuple(bf16_4s), tuple(tail_4s), ch_all, old_4, hero_all
        )
        assert np.array_equal(np.asarray(ch_new), np.asarray(ch_leg))
        assert np.array_equal(np.asarray(old_new), np.asarray(old_leg))
        assert np.array_equal(np.asarray(hero_new), np.asarray(hero_leg))
        for lf_n, lf_l in zip(jax.tree.leaves(pkts_new), jax.tree.leaves(pkts_leg), strict=True):
            assert np.array_equal(np.asarray(lf_n), np.asarray(lf_l)), (
                f"PackedRolloutGroup mismatch: shape={lf_n.shape}, dtype={lf_n.dtype}"
            )
        print("[PASS] test_d_chunked_unpart_both_lp_bit_exact_parity (0.00e+00 bitwise exact)")
    finally:
        tr.close()


def test_e_double_buffer_staging_slot_isolation() -> None:
    """Stress-test decoupled _stage_worker + _raw_h2d_exec 2-slot ring across 4 chunks/cohort."""
    a_cfg, q_cfg = _fast_cfgs(wire_version=7, readout_mode="edit_scorer")
    Bc = 128
    C = 2
    T = 16  # 4 chunks of K_stage=4 per cohort -> 2 full reuse cycles of slot 0 and slot 1!
    K = 8
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5251)
    qp = init_model_params(q_cfg, seed=5252)
    opp_p = init_model_params(a_cfg, seed=5253)
    st = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5254, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5255, auto_warmup_compile=False
    )

    captured_pkts: list[Any] = []
    orig_get_pack = tr._get_stack_and_pack_raw_groups_flat_fn

    def _spy_get_pack(*args: Any, **kwargs: Any) -> Any:
        fn = orig_get_pack(*args, **kwargs)

        def _wrapped(*f_args: Any, **f_kwargs: Any) -> Any:
            res = fn(*f_args, **f_kwargs)
            captured_pkts.append(res[0])
            return res

        return _wrapped

    tr._get_stack_and_pack_raw_groups_flat_fn = _spy_get_pack  # type: ignore[method-assign]

    orig_raw_exec = tr._raw_h2d_exec
    assert orig_raw_exec is not None
    raw_h2d_calls = 0

    class _DelayedRawH2dExec:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal raw_h2d_calls
            nm = getattr(fn, "__name__", "")
            if nm.startswith("_h2d_raw_slot"):
                raw_h2d_calls += 1

            def _slow() -> Any:
                if nm.startswith("_h2d_raw_slot"):
                    time.sleep(0.002)
                return fn(*args, **kwargs)

            return orig_raw_exec.submit(_slow)

        def shutdown(self, wait: bool = True) -> None:
            orig_raw_exec.shutdown(wait=wait)

    tr._raw_h2d_exec = _DelayedRawH2dExec()  # type: ignore[assignment]
    pool = _StampedFlatRawKPool(num_cohorts=C, batch_per_cohort=Bc, wire_version=7, seed=5256)
    try:
        tr.run_generation(st, pool, gen=1, league_opp=opp_p)
        assert tr._last_gen_pipelined_k == 4
        assert raw_h2d_calls == (C * T) // 4, (
            f"Expected {(C * T) // 4} raw H2Ds, got {raw_h2d_calls}"
        )
        assert len(captured_pkts) == 1
        pkts = captured_pkts[0]

        got_tok = np.asarray(
            jax.lax.bitcast_convert_type(pkts.tok_pub_bf16, jnp.uint16), dtype=np.uint16
        ).reshape(C, T, Bc, 39, PUBLIC_WIRE_WIDTH)
        got_ev = np.asarray(pkts.events_u32, dtype=np.uint32).reshape(C, T, Bc, a_cfg.max_events)
        got_seat = np.asarray(pkts.actor_seat, dtype=np.int32).reshape(C, T, Bc)

        for c in range(C):
            exp_tok = np.stack(pool._stamped_tok[c][:T], axis=0)
            exp_ev = np.stack(pool._stamped_ev[c][:T], axis=0)
            exp_seat = np.stack(pool._stamped_seat[c][:T], axis=0)
            assert np.array_equal(got_tok[c], exp_tok), (
                f"Slot overwrite corruption in tok cohort {c}"
            )
            assert np.array_equal(got_ev[c], exp_ev), f"Slot overwrite corruption in ev cohort {c}"
            assert np.array_equal(got_seat[c], exp_seat), (
                f"Slot overwrite corruption in seat cohort {c}"
            )
        print(
            "[PASS] test_e_double_buffer_staging_slot_isolation "
            f"(raw_h2d_calls={raw_h2d_calls}, 0 corrupt rows across {C * T * Bc} rows)"
        )
    finally:
        tr._raw_h2d_exec = orig_raw_exec
        tr.close()


class _LegacyFlatPoolProxy:
    """Thin proxy over real MahCuTpuPool hiding Wave-52A fused/split APIs to verify exact parity."""

    _HIDDEN = frozenset(
        {
            "pack_and_stage_flat_u32",
            "pack_and_stage_flat_split",
            "pack_and_stage_flat_3opp_u32",
            "pack_and_stage_flat_3opp_split",
            "get_raw_k_split_u16_u32",
            "select_tv_uniform_into",
        }
    )

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name in self._HIDDEN:
            raise AttributeError(name)
        return getattr(self._inner, name)
