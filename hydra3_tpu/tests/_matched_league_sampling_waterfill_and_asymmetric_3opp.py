from __future__ import annotations

try:
    from _matched_league_sampling_common import (
        _REPO_ROOT,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assign_3opp_buckets_u8,
        _binom_tail_gt,
        _flat_part4_split_bounds,
        _make_league_trainer,
        _tiny_cfgs,
        _TinyNoTermMockPool,
        compute_3opp_bucket_caps,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
    )
except ModuleNotFoundError:
    from tests._matched_league_sampling_common import (
        _REPO_ROOT,
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assign_3opp_buckets_u8,
        _binom_tail_gt,
        _flat_part4_split_bounds,
        _make_league_trainer,
        _tiny_cfgs,
        _TinyNoTermMockPool,
        compute_3opp_bucket_caps,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
    )


def test_waterfill_pps_palette_invariants_all_k_and_skewed_simplexes() -> None:
    """Exact water-filling PPS preserves sum(p_pal)==1, distinct slots, and exact marginal w_i."""
    cases: list[tuple[str, list[float]]] = [
        ("k1", [1.0]),
        ("k2_skew", [0.80, 0.20]),
        ("k2_even", [0.50, 0.50]),
        ("k3_skew90", [0.90, 0.05, 0.05]),
        ("k3_order4", [0.70, 0.20, 0.10]),
        ("k3_unif", [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]),
        ("k4_skew70", [0.70, 0.15, 0.10, 0.05]),
        ("k4_extreme95", [0.95, 0.02, 0.02, 0.01]),
        ("k4_unpinned", [0.30, 0.30, 0.20, 0.20]),
        ("k5_two_pinned", [0.45, 0.40, 0.05, 0.05, 0.05]),
        ("k6_one_pinned", [0.55, 0.15, 0.10, 0.08, 0.07, 0.05]),
        ("k8_long_tail", [0.40, 0.20, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04]),
        ("k5_sparse_zeros", [0.70, 0.0, 0.20, 0.0, 0.10]),
    ]
    tr = _make_league_trainer(seed=11302)
    try:
        for name, w_list in cases:
            w = np.asarray(w_list, dtype=np.float64)
            w = w / float(np.sum(w))
            k = int(w.size)
            k_pos = int(np.sum(w > 1.0e-12))
            n_draws = 20_000 if k_pos >= 4 else 1_000
            marg_accum = np.zeros(k, dtype=np.float64)
            # Adversarial deficit array should never distort exact weighted marginals.
            adv_def = np.arange(k, dtype=np.float64) * 100.0
            for _ in range(n_draws):
                pal, p_pal = tr._draw_cohort_palette(k, opp_weights=w, deficit=adv_def)
                assert len(pal) == 3 and len(p_pal) == 3, f"{name}: bad tuple len"
                assert len(set(pal)) == min(k_pos, 3), (
                    f"{name}: expected {min(k_pos, 3)} distinct slots, got pal={pal}"
                )
                assert all(0.0 <= float(q) <= 1.0 for q in p_pal), f"{name}: bad p_pal={p_pal}"
                assert abs(float(sum(p_pal)) - 1.0) < 1.0e-12, (
                    f"{name}: sum(p_pal)={sum(p_pal):.16f} != 1.0"
                )
                for s_j, q_j in zip(pal, p_pal, strict=True):
                    marg_accum[int(s_j)] += float(q_j)
            emp_marg = marg_accum / float(n_draws)
            max_err = float(np.max(np.abs(emp_marg - w)))
            tol = 1.0e-12 if k_pos <= 3 else 0.008
            assert max_err < tol, (
                f"{name}: marginal mismatch max_err={max_err:.6f} >= {tol} "
                f"(emp={np.round(emp_marg, 5)}, target={np.round(w, 5)})"
            )
    finally:
        tr.close()


def test_weighted_table_sampling_exact_marginals_hom_and_mix() -> None:
    """Monte Carlo seat shares over 20,000 draws match w_i within < 0.008 on BOTH hom and mix."""
    cases: list[tuple[str, list[float]]] = [
        ("k1", [1.0]),
        ("k2", [0.75, 0.25]),
        ("k3_skew90", [0.90, 0.05, 0.05]),
        ("k4_skew70", [0.70, 0.15, 0.10, 0.05]),
        ("k5_two_pinned", [0.45, 0.40, 0.05, 0.05, 0.05]),
        ("k6_skew", [0.50, 0.18, 0.12, 0.08, 0.07, 0.05]),
        ("k8_skew", [0.42, 0.18, 0.12, 0.08, 0.07, 0.05, 0.04, 0.04]),
    ]
    n_draws = 20_000
    for mixed_frac, mode_tag in ((0.0, "hom"), (1.0, "mix")):
        tr = _make_league_trainer(
            league_mixed_table_frac=mixed_frac,
            league_table_mix=(0.0, 0.0, 0.0, 1.0),
            seed=11310 + int(mixed_frac * 100),
        )
        try:
            for name, w_list in cases:
                w = np.asarray(w_list, dtype=np.float64)
                w = w / float(np.sum(w))
                k = int(w.size)
                k_pos = int(np.sum(w > 1.0e-12))
                counts = np.zeros(k, dtype=np.int64)
                if k_pos <= 3:
                    # K <= 3 palette is deterministic; draw all 20,000 tables in one vectorized call.
                    pal, p_pal = tr._draw_cohort_palette(k, opp_weights=w)
                    hm, sos = tr._sample_league_tables(
                        n_draws, k, palette=pal, palette_probs=p_pal, opp_mass=1.0
                    )
                    assert np.array_equal(hm, sos == -1)
                    opp_vals = sos[sos >= 0]
                    counts += np.bincount(opp_vals, minlength=k)
                    if mixed_frac == 0.0:
                        # Homogeneous: all 3 opponent seats on every table share one slot.
                        opp_rows = sos[~hm].reshape(n_draws, 3)
                        assert bool(np.all(opp_rows == opp_rows[:, :1]))
                else:
                    # K >= 4: 20,000 independent cohort palette draws (4 tables/cohort -> 0.008 > 4.5 SE).
                    for _ in range(n_draws):
                        pal, p_pal = tr._draw_cohort_palette(k, opp_weights=w)
                        hm, sos = tr._sample_league_tables(
                            4, k, palette=pal, palette_probs=p_pal, opp_mass=1.0
                        )
                        opp_vals = sos[sos >= 0]
                        for sv in opp_vals.tolist():
                            counts[int(sv)] += 1
                        if mixed_frac == 0.0:
                            opp_rows = sos[~hm].reshape(4, 3)
                            assert bool(np.all(opp_rows == opp_rows[:, :1]))
                emp = counts.astype(np.float64) / float(np.sum(counts))
                max_err = float(np.max(np.abs(emp - w)))
                assert max_err < 0.008, (
                    f"{mode_tag}/{name}: empirical seat share drift max_err={max_err:.5f} >= 0.008 "
                    f"(emp={np.round(emp, 5)}, target={np.round(w, 5)})"
                )
        finally:
            tr.close()

    # Backwards compatibility: palette_probs=None defaults to exact uniform [1/3, 1/3, 1/3].
    tr_u = _make_league_trainer(
        league_mixed_table_frac=0.5,
        league_table_mix=(0.0, 0.0, 0.0, 1.0),
        seed=11399,
    )
    try:
        # 80,000 CRN-aligned games == 20,000 independent 4-seat quads.
        hm_u, sos_u = tr_u._sample_league_tables(
            80_000, 3, palette=(0, 1, 2), opp_mass=1.0, crn_quad_aligned=True
        )
        assert np.array_equal(hm_u, sos_u == -1)
        opp_u = sos_u[sos_u >= 0]
        emp_u = np.bincount(opp_u, minlength=3).astype(np.float64) / float(opp_u.size)
        assert float(np.max(np.abs(emp_u - (1.0 / 3.0)))) < 0.008
    finally:
        tr_u.close()


def test_asymmetric_3opp_bucket_caps_and_overflow_rate() -> None:
    """Asymmetric (B_o0, B_o1, B_o2) gives < 1e-4 overflow on w=[0.70, 0.20, 0.10] (eff_opp_p=0.27075)."""
    # Uniform / None must stay bit-identical to legacy symmetric bucket caps.
    bh_128, bo_128 = compute_3opp_bucket_caps(128, 0.1625, None)
    assert bh_128 == 120 and bo_128 == (24, 24, 24)
    bh_256, bo_256 = compute_3opp_bucket_caps(256, 0.1625, None)
    assert bh_256 == 256 and bo_256 == (48, 48, 48)
    bh_u3, bo_u3 = compute_3opp_bucket_caps(256, 0.27075, [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    bh_none, bo_none = compute_3opp_bucket_caps(256, 0.27075, None)
    assert bh_u3 == bh_none == 240
    assert bo_u3 == bo_none == (48, 48, 48)

    # Report #7 Order 4 target: w = [0.70, 0.20, 0.10], eff_opp_p = 0.27075.
    w = [0.70, 0.20, 0.10]
    eff_opp_p = 0.27075
    rng = np.random.default_rng(11355)
    for bc in (64, 128, 256, 512):
        b_h3, (b_o0, b_o1, b_o2) = compute_3opp_bucket_caps(bc, eff_opp_p, w)
        assert b_h3 % 24 == 0 or b_h3 == bc
        assert all((b % 24 == 0 and b >= 24) for b in (b_o0, b_o1, b_o2))
        assert b_o0 >= b_o1 >= b_o2
        if bc == 256:
            assert b_h3 == 240
            assert (b_o0, b_o1, b_o2) == (96, 48, 24)

        # Exact union bound on Binomial bucket tails must be << 1e-4.
        p_ovf_ub = sum(
            _binom_tail_gt(bc, eff_opp_p * wj, cap_j)
            for wj, cap_j in zip(w, (b_o0, b_o1, b_o2), strict=True)
        )
        assert p_ovf_ub < 1.0e-4, f"Bc={bc}: Binomial tail union bound {p_ovf_ub:.3e} >= 1e-4"

        # Monte Carlo verification on 100,000 multinomial ticks (matching C++ descending sort).
        p4 = [1.0 - eff_opp_p, eff_opp_p * 0.70, eff_opp_p * 0.20, eff_opp_p * 0.10]
        draws = rng.multinomial(bc, p4, size=100_000)
        hero_ovf = draws[:, 0] > b_h3
        opp_sorted = np.sort(draws[:, 1:], axis=1)[:, ::-1]
        opp_ovf = (opp_sorted[:, 0] > b_o0) | (opp_sorted[:, 1] > b_o1) | (opp_sorted[:, 2] > b_o2)
        emp_ovf = float(np.mean(hero_ovf | opp_ovf))
        assert emp_ovf < 1.0e-4, f"Bc={bc}: empirical overflow rate {emp_ovf:.6e} >= 1e-4"

    # Trainer wiring preserves asymmetric caps from `league_opp_weights` kwarg.
    # mix = (0.378, 0.25, 0.273, 0.099) -> eff_opp_p = 0.25*0.25 + 0.5*0.273 + 0.75*0.099 = 0.27325
    tr = _make_league_trainer(
        batch_per_cohort=256,
        league_table_mix=(0.378, 0.25, 0.273, 0.099),
        league_opp_weights=[0.70, 0.20, 0.10],
        seed=11356,
    )
    try:
        assert tr._b_hero_3 == 240
        assert tr._b_opp_3_caps == (96, 48, 24)
        assert tr._b_opp_3 == 96
        assert tr._flat_league_total_rows >= 240 + 96 + 48 + 24 + tr._b_strag
    finally:
        tr.close()

    # K=4 / K=5 water-filling bucket sizing reflects true conditional palette shares:
    # K=4 [0.70, 0.15, 0.10, 0.05] -> q=(0.70, 0.15, 0.15): E+4.25*std = 10.40+13.42 = 23.82 -> 24.
    _, caps_k4 = compute_3opp_bucket_caps(256, 0.27075, [0.70, 0.15, 0.10, 0.05])
    assert caps_k4 == (96, 24, 24)
    _, caps_k5 = compute_3opp_bucket_caps(256, 0.27075, [0.45, 0.40, 0.05, 0.05, 0.05])
    assert caps_k5 == (72, 72, 24)


def test_asymmetric_flat_part4_cpp_and_jax_3opp_rollout_compat() -> None:
    """Verify C++ FlatPart4Buffer + JAX rollout_step_league_3opp_flat_split_bf16_fn accept asymmetric caps."""
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        return

    bc = 64
    a_cfg, q_cfg = _tiny_cfgs(wire_version=7)
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=bc,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.378, 0.25, 0.273, 0.099),
        kl_ema_beta=0.0,
        wire_version=7,
    )
    tr = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        seed=11360,
        auto_warmup_compile=False,
        league_opp_weights=[0.70, 0.20, 0.10],
    )
    try:
        b_h = tr._b_hero_3
        b_o0, b_o1, b_o2 = tr._b_opp_3_caps
        assert (b_h, b_o0, b_o1, b_o2) == (64, 48, 24, 24)
        slices = mext.flat_part4_slices(b_h, b_o0, b_o1, b_o2, 7)
        can_split, s_tail = _flat_part4_split_bounds(slices, b_h, b_o0, b_o1, b_o2)
        assert can_split and s_tail > 0

        pool = mext.MahCuTpuPool(
            str(_REPO_ROOT / "mahcu" / "assets"),
            batch_per_cohort=bc,
            num_cohorts=2,
            num_threads=2,
            seed=11361,
            wire_version=7,
        )
        # Put 30 games in hero (0), 26 in o0 (1), 5 in o1 (2), 3 in o2 (3) — exercises b_o0 > b_o1!
        bid = np.zeros((bc,), dtype=np.uint8)
        bid[30:56] = 1
        bid[56:61] = 2
        bid[61:64] = 3
        comb = np.zeros((bc,), dtype=np.int32)
        bf16_u16, tail_u32, counts4, ovf, *_ = pool.pack_and_stage_flat_3opp_split(
            0, bid, b_h, b_o0, b_o1, b_o2, comb_out=comb
        )
        assert not ovf
        assert tuple(int(x) for x in counts4) == (30, 26, 5, 3)
        assert int(comb[30]) == b_h
        assert int(comb[56]) == b_h + b_o0
        assert int(comb[61]) == b_h + b_o0 + b_o1

        fn_3opp = tr._get_rollout_step_league_3opp_flat_split_bf16_fn(slices, with_si=False)
        ap = init_model_params(a_cfg, seed=11362)
        a_inf = tr._with_actor_infer(ap)
        rk = jax.random.key_data(jax.random.key(11363))
        _, all_ch, all_lp = fn_3opp(
            a_inf,
            a_inf,
            a_inf,
            a_inf,
            jnp.asarray(bf16_u16.view(np.dtype(jnp.bfloat16))),
            jnp.asarray(tail_u32),
            rk,
            jnp.float32(1.0),
        )
        assert all_ch.shape == (tr._flat_league_total_rows,)
        assert all_lp.shape == (tr._flat_league_total_rows, 32)
        assert bool(jnp.all(jnp.isfinite(all_lp)))
    finally:
        tr.close()


def test_pure_tv_refill_guard_skips_critic_mb_fn_when_tv_inactive() -> None:
    """critic_rollout_weight==0 & not tv_active skips critic_mb_fn; critic_rollout_weight>0 stays untouched."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    rl_pure_tv = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        use_q_boost=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        critic_rollout_weight=0.0,
        critic_replay_gens=0,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=16,
        tv_min_fill=64,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        fork_max_count=0,
        kl_ema_beta=0.0,
    )
    ap = init_model_params(a_cfg, seed=11380)
    qp = init_model_params(q_cfg, seed=11381)
    st0 = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=11382, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_pure_tv, pack_steps=2, seed=11383, auto_warmup_compile=False
    )
    pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=11384)
    try:
        critic_calls = 0
        orig_get_crit = tr._get_critic_mb_step_fn

        def _counting_get_crit(pion_act: bool, hb_act: bool) -> Any:
            fn = orig_get_crit(pion_act, hb_act)

            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                nonlocal critic_calls
                critic_calls += 1
                return fn(*args, **kwargs)

            return _wrapped

        tr._get_critic_mb_step_fn = _counting_get_crit  # type: ignore[method-assign]

        privq_before = {k: np.array(v, copy=True) for k, v in st0.privq.items()}
        st1, m1 = tr.run_generation(st0, pool, gen=1)
        assert m1["nonfinite"] == 0.0
        assert m1["tv_active"] == 0.0
        assert m1["actor_stepped"] == 1.0
        assert critic_calls == 0, (
            f"Expected 0 critic_mb_fn calls during TV refill, got {critic_calls}"
        )
        assert tr.critic_opt_steps == 0
        assert tr.tv_opt_steps == 0
        for k, arr_before in privq_before.items():
            assert np.array_equal(np.asarray(st1.privq[k]), arr_before), (
                f"Warm-started privq[{k}] mutated while TV ring was refilling!"
            )

        # Once TV ring fills past tv_min_fill, critic_mb_fn activates cleanly on pure TV (crit_slab=None).
        assert tr._tv_ring is not None
        tr._tv_ring.v_fill = 64
        tr._tv_ring.v_ptr = 64
        tr._tv_ring.v_committed_total = 64
        tr._tv_ring._v_dirty_count = 64
        tr._tv_ring.v_rk4[:64, :, 0] = 1.0
        tr._tv_ring.v_ret[:64] = 1.0
        st2, m2 = tr.run_generation(st1, pool, gen=2)
        assert m2["nonfinite"] == 0.0
        assert m2["tv_active"] == 1.0
        assert critic_calls == 1
        assert tr.critic_opt_steps == 1
        assert tr.tv_opt_steps == 1
        assert np.isfinite(m2["critic/q_act_rk4_ce"])
        assert any(
            not np.array_equal(np.asarray(st2.privq[k]), arr_before)
            for k, arr_before in privq_before.items()
        )
    finally:
        tr.close()

    # Rollout-critic path (critic_rollout_weight > 0, e.g. from_scratch) remains 100% untouched.
    rl_ro = V72RlConfig(**{**rl_pure_tv.__dict__, "critic_rollout_weight": 1.0})
    tr_ro = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_ro, pack_steps=2, seed=11385, auto_warmup_compile=False
    )
    try:
        st_ro0 = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=11386, use_muon=False, opt_mode="adamw"
        )
        _, m_ro = tr_ro.run_generation(st_ro0, pool, gen=1)
        assert m_ro["nonfinite"] == 0.0
        assert m_ro["tv_active"] == 0.0
        assert tr_ro.critic_opt_steps == 1
        assert np.isfinite(m_ro["critic/q_act_rk4_ce"])
    finally:
        tr_ro.close()


def test_asymmetric_3opp_sibling_bucket_spill_zero_spurious_stragglers() -> None:
    """n_distinct in {1, 2} spills to sibling buckets before straggling (0 spurious stragglers)."""
    # Case A: n_distinct == 2 with asymmetric caps (96, 48, 24), cnt(s0)=80, cnt(s1)=16.
    bc = 256
    seat_slot = np.full((bc,), -1, dtype=np.int32)
    seat_slot[:80] = 0
    seat_slot[80:96] = 1
    is_frz = seat_slot >= 0
    ordered = [(80, 0), (16, 1)]
    bid2, strag2, b_slots2 = _assign_3opp_buckets_u8(
        is_frz, seat_slot, ordered, (0, 1, 2), 96, 48, 24
    )
    assert b_slots2 == (0, 1, 0)
    assert strag2 == []
    assert int(np.sum(bid2 == 255)) == 0
    assert int(np.sum(bid2 == 1)) == 56
    assert int(np.sum(bid2 == 2)) == 16
    assert int(np.sum(bid2 == 3)) == 24
    assert int(np.sum(bid2 == 0)) == bc - 96

    # Case A overflow: cnt(s0)=130 > 96+24=120 -> fills both sibling buckets (96, 24) and spills only 10.
    seat_slot_ov = np.full((bc,), -1, dtype=np.int32)
    seat_slot_ov[:130] = 0
    seat_slot_ov[130:140] = 1
    bid2_ov, strag2_ov, _ = _assign_3opp_buckets_u8(
        seat_slot_ov >= 0, seat_slot_ov, [(130, 0), (10, 1)], (0, 1, 2), 96, 48, 24
    )
    assert int(np.sum(bid2_ov == 1)) == 96
    assert int(np.sum(bid2_ov == 2)) == 10
    assert int(np.sum(bid2_ov == 3)) == 24
    assert int(np.sum(bid2_ov == 255)) == 10
    assert len(strag2_ov) == 1 and strag2_ov[0][0] == 0 and int(np.sum(strag2_ov[0][1])) == 10

    # Case B: n_distinct == 1 with asymmetric caps (72, 24, 72), cnt(s0)=120 <= 168 -> 0 stragglers.
    seat_slot1 = np.full((bc,), -1, dtype=np.int32)
    seat_slot1[:120] = 0
    bid1, strag1, b_slots1 = _assign_3opp_buckets_u8(
        seat_slot1 >= 0, seat_slot1, [(120, 0)], (0, 1, 2), 72, 24, 72
    )
    assert b_slots1 == (0, 0, 0)
    assert strag1 == []
    assert int(np.sum(bid1 == 255)) == 0
    assert int(np.sum(bid1 == 1)) <= 72
    assert int(np.sum(bid1 == 2)) == 24
    assert int(np.sum(bid1 == 3)) <= 72
    assert int(np.sum(bid1 == 1) + np.sum(bid1 == 2) + np.sum(bid1 == 3)) == 120

    # Case B overflow: cnt(s0)=180 > 72+24+72=168 -> fills all 3 buckets (72, 24, 72) and spills only 12.
    seat_slot1_ov = np.full((bc,), -1, dtype=np.int32)
    seat_slot1_ov[:180] = 0
    bid1_ov, strag1_ov, _ = _assign_3opp_buckets_u8(
        seat_slot1_ov >= 0, seat_slot1_ov, [(180, 0)], (0, 1, 2), 72, 24, 72
    )
    assert int(np.sum(bid1_ov == 1)) == 72
    assert int(np.sum(bid1_ov == 2)) == 24
    assert int(np.sum(bid1_ov == 3)) == 72
    assert int(np.sum(bid1_ov == 255)) == 12
    assert len(strag1_ov) == 1 and strag1_ov[0][0] == 0 and int(np.sum(strag1_ov[0][1])) == 12
