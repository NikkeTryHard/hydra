from __future__ import annotations

try:
    from _fix4_stage2c_tpu_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _make_flat_part_slices,
        _MockPool,
        _tiny_cfgs,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        tmod,
    )
except ModuleNotFoundError:
    from tests._fix4_stage2c_tpu_common import (
        Any,
        Hydra3TpuTrainer,
        V72RlConfig,
        _make_flat_part_slices,
        _MockPool,
        _tiny_cfgs,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        tmod,
    )


def test_strag_scatter_zero_clobber_math() -> None:
    """Verify B_strag=96 zero-clobber scatter math with n_dom=130, n_strag=5 in B_hero=432, B_opp=192."""
    B_hero, B_opp, B_strag = 432, 192, 96
    total_cap = B_hero + B_opp  # 624
    n_dom = 130
    n_strag = 5
    write_off = B_hero + n_dom  # 562; note 562 + 96 = 658 > 624!

    # 1. Pure scatter math check (proves zero overwrite of live s_dom rows [528..561])
    both_ch_init = jnp.arange(total_cap, dtype=jnp.int32) + jnp.int32(1000)
    both_lp_init = jnp.broadcast_to(
        jnp.arange(total_cap, dtype=jnp.float32)[:, None], (total_cap, 32)
    )
    s_ch_in = jnp.arange(B_strag, dtype=jnp.int32) + jnp.int32(9000)
    s_lp_in = jnp.full((B_strag, 32), -7.5, dtype=jnp.float32)

    ar_s = jnp.arange(B_strag, dtype=jnp.int32)
    dst = jnp.where(ar_s < jnp.int32(n_strag), jnp.int32(write_off) + ar_s, jnp.int32(total_cap))
    both_ch_out = both_ch_init.at[dst].set(s_ch_in, mode="drop")
    both_lp_out = both_lp_init.at[dst, :].set(s_lp_in, mode="drop")

    assert np.array_equal(np.asarray(both_ch_out[:B_hero]), np.asarray(both_ch_init[:B_hero]))
    assert np.array_equal(
        np.asarray(both_ch_out[B_hero:write_off]), np.asarray(both_ch_init[B_hero:write_off])
    )
    assert np.array_equal(
        np.asarray(both_ch_out[write_off : write_off + n_strag]), np.asarray(s_ch_in[:n_strag])
    )
    assert np.array_equal(
        np.asarray(both_ch_out[write_off + n_strag :]),
        np.asarray(both_ch_init[write_off + n_strag :]),
    )
    assert np.array_equal(
        np.asarray(both_lp_out[B_hero:write_off]), np.asarray(both_lp_init[B_hero:write_off])
    )
    assert np.allclose(np.asarray(both_lp_out[write_off : write_off + n_strag]), -7.5)
    assert np.array_equal(
        np.asarray(both_lp_out[write_off + n_strag :]),
        np.asarray(both_lp_init[write_off + n_strag :]),
    )

    # 2. Real trainer `_get_rollout_step_strag_scatter_u32_fn` JIT check with donated buffers
    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        frozen_league_frac=0.25,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=42, auto_warmup_compile=False)
    try:
        tr._b_hero = B_hero
        tr._b_opp = B_opp
        slices = _make_flat_part_slices(B_strag, 0)
        strag_fn = tr._get_rollout_step_strag_scatter_u32_fn(B_strag, slices)

        flat_u32 = np.zeros((slices["total_words"][1],), dtype=np.uint32)
        s_md = slices["maj_desc_bk_i8"][0]
        desc_buf = (
            flat_u32[s_md : s_md + (B_strag * 32 * 16) // 4].view(np.int8).reshape(B_strag, 32, 16)
        )
        desc_buf[:, 0, 1] = 1
        desc_buf[:, 1, 1] = 2
        desc_buf[:, 2, 1] = 3
        s_meta = slices["meta_i32"][0]
        meta_i32 = flat_u32[s_meta : s_meta + 2 * B_strag].view(np.int32)
        meta_i32[B_strag : B_strag + n_strag] = 3
        meta_i32[B_strag + n_strag : 2 * B_strag] = 1

        opp_p = init_model_params(a_cfg, seed=7)
        opp_inf = tr._with_actor_infer(opp_p)
        ch_in = jnp.array(both_ch_init, copy=True)
        lp_in = jnp.array(both_lp_init, copy=True)
        _, ch_res, lp_res = strag_fn(
            opp_inf,
            jnp.asarray(flat_u32),
            ch_in,
            lp_in,
            jnp.int32(write_off),
            jnp.int32(n_strag),
            jax.random.key(123),
            jnp.float32(1.0),
        )
        ch_np = np.asarray(ch_res)
        lp_np = np.asarray(lp_res)
        assert np.array_equal(ch_np[:write_off], np.asarray(both_ch_init[:write_off]))
        assert np.array_equal(
            ch_np[write_off + n_strag :], np.asarray(both_ch_init[write_off + n_strag :])
        )
        assert np.all(
            (ch_np[write_off : write_off + n_strag] >= 0)
            & (ch_np[write_off : write_off + n_strag] < 3)
        )
        assert np.array_equal(lp_np[:write_off], np.asarray(both_lp_init[:write_off]))
        assert np.allclose(
            np.sum(np.exp(lp_np[write_off : write_off + n_strag, :3]), axis=-1), 1.0, atol=1e-5
        )
    finally:
        tr.close()

    # 3. Verify compact `_b_strag` formula at production Bc=512 (both 0.25 and 0.375 league frac)
    rl_512 = V72RlConfig(
        gens=4,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        frozen_league_frac=0.25,
    )
    tr_512 = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_512, pack_steps=2, seed=43, auto_warmup_compile=False
    )
    try:
        expected_strag = max(96, (((tr_512._b_opp // 2) + 23) // 24) * 24)
        assert tr_512._b_strag == expected_strag == 96
    finally:
        tr_512.close()


def test_drain_gated_rotation_p2_new_05_and_pl120_telemetry() -> None:
    """Verify Bucket-2 [Bc,4] palette persistence, T-L6 non-blocking rotation, T-L5 eviction, and per-seat PL120."""
    assert V72RlConfig().league_rotate_gens == 64 or V72RlConfig().league_rotate_gens == 24
    assert V72RlConfig().league_pfsp_mode == "adaptive"

    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=32,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        frozen_league_frac=0.25,
        league_rotate_gens=4,
        league_mixed_table_frac=0.0,
        league_deficit_draw_prob=0.0,
        kl_ema_beta=0.0,
    )
    tr1 = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=55, auto_warmup_compile=False)
    tr2 = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=56, auto_warmup_compile=False)
    try:
        tr1._cohort_palette = [(2, 2, 2), (3, 3, 3)]
        tr1._cohort_cur_opp_slot = [2, 3]
        tr1._cohort_last_rot_gen = [10, 12]
        exported = tr1.export_trainer_state()
        assert exported["cohort_cur_opp_slot"] == [2, 3]
        assert exported["cohort_palette"] == [[2, 2, 2], [3, 3, 3]]
        assert exported["cohort_last_rot_gen"] == [10, 12]

        tr2.restore_trainer_state(exported)
        assert tr2._cohort_slot_restored is True
        tr2._ensure_persistent_league_state(4)
        assert tr2._cohort_cur_opp_slot == [2, 3], "P2-NEW-05: restored slots overwritten!"
        assert tr2._seat_opp_slot is not None and tr2._seat_hero_mask is not None
        assert bool(np.all(tr2._seat_opp_slot[0][~tr2._seat_hero_mask[0]] == 2))
        assert bool(np.all(tr2._seat_opp_slot[1][~tr2._seat_hero_mask[1]] == 3))

        # Inject 1 undrained straggler table (slot 1) in cohort 0; T-L6 MUST still rotate cleanly!
        # Set exact [Bc, 4] seat_opp_slot rows on cohort 0 to test 1v3, 3v1, 2v2, and 4-self PL120 math
        sos0 = np.full((8, 4), -1, dtype=np.int32)
        sos0[0] = [-1, 1, 1, 1]  # straggler from prior slot 1
        sos0[1] = [-1, 2, 2, 2]  # 1v3: hero at seat 0
        sos0[2] = [-1, -1, -1, 2]  # 3v1: opp at seat 3
        sos0[3] = [-1, -1, 2, 2]  # 2v2: heroes at seats 0, 1
        sos0[4] = [-1, -1, -1, -1]  # 4-self: must be excluded
        tr2._seat_opp_slot[0] = sos0
        tr2._seat_hero_mask[0] = sos0 < 0

        td0 = np.zeros((8,), dtype=np.uint8)
        td0[[1, 2, 3, 4]] = 1
        rk4 = np.tile(np.array([0, 1, 2, 3], dtype=np.int32)[None, :], (8, 1))
        # Lane 1 (1v3, slot 2): hero seat 0 finishes 1st (+90) -> diff_pl120 = +90.0
        rk4[1] = [0, 1, 2, 3]
        # Lane 2 (3v1, slot 2): opp seat 3 finishes 4th (-130) -> diff_pl120 = +130.0
        rk4[2] = [0, 1, 2, 3]
        # Lane 3 (2v2, slot 2): heroes seats 0,1 finish 1st,2nd (+90,+50) -> 0.75*(70-(-70)) = +105.0
        rk4[3] = [0, 1, 2, 3]
        # Lane 4 (4-self): ignored
        rk4[4] = [3, 2, 1, 0]

        pool = _MockPool(2, 8, term_steps={(0, 0): (td0, rk4)})
        ap = init_model_params(a_cfg, seed=1)
        qp = init_model_params(q_cfg, seed=2)
        opps = [init_model_params(a_cfg, seed=10 + i) for i in range(4)]
        state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=3)

        state, _ = tr2.run_generation(
            state,
            pool,
            gen=20,
            league_pool=opps,
            league_opp_weights=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        )
        # T-L6: BOTH cohort 0 (despite live straggler at lane 0) and cohort 1 rotate at gen 20!
        assert tr2._cohort_cur_opp_slot[0] == 0
        assert tr2._cohort_last_rot_gen[0] == 20
        assert tr2._cohort_cur_opp_slot[1] == 0
        assert tr2._cohort_last_rot_gen[1] == 20
        # Verify exact online 1v3-equiv per-seat PL120 accumulation for slot 2 (90 + 130 + 105 = 325 over 3.0 games)
        assert 2 in tr2.last_league_slot_stats
        s2_sum, s2_cnt = tr2.last_league_slot_stats[2]
        assert abs(float(s2_cnt) - 3.0) < 1e-6, (
            f"Expected 3.0 mixed games for slot 2 (4-self excluded), got {s2_cnt}"
        )
        assert abs(s2_sum - 325.0) < 1e-6, f"Expected 325.0 PL120 sum, got {s2_sum}"

        # T-L5: evicting live straggler slot 1 preserves it under sentinel <= -2 instead of remapping!
        tr2.on_league_evict(1, 3, evicted_params=opps[1])
        assert int(tr2._seat_opp_slot[0][0, 1]) <= -2
        assert int(tr2._seat_opp_slot[0][0, 1]) in tr2._evicted_straggler_pool
    finally:
        tr1.close()
        tr2.close()


def test_adaptive_pfsp_shrinkage_floor_relaxation_and_eviction() -> None:
    """Verify SHOR-PSRO EB shrinkage, hard-first ordering, 0.04/0.02 floors, 0.65->0.40 relaxation, and 4D eviction."""
    # 1. Unseen slots (games=0) => pl_hat=0 => equal weights within each tier
    w_init = tmod._compute_pfsp_weights(
        5,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[0.0] * 5,
        slot_games=[0.0] * 5,
        mode="adaptive",
    )
    assert abs(float(np.sum(w_init)) - 1.0) < 1e-12
    assert abs(float(np.sum(w_init[:3])) - 0.65) < 1e-9
    assert np.allclose(w_init[:3], 0.65 / 3.0, atol=1e-9)
    assert np.allclose(w_init[3:], 0.35 / 2.0, atol=1e-9)

    # 2. EB shrinkage: small N (50 games at +40) shrinks more than large N (2000 games at +40)
    w_eb = tmod._compute_pfsp_weights(
        2,
        anchor_weight=0.65,
        has_anchor=False,
        n_anchors=0,
        slot_pl_sum=[50 * 40.0, 2000 * 40.0],
        slot_games=[50.0, 2000.0],
        mode="adaptive",
    )
    assert w_eb[0] > w_eb[1], f"EB shrinkage failed: {w_eb}"

    # 3. Hard-first ordering + pinned anchor floor (0.04) + dominance-gated dynamic pruning (0.0 on +150 farm-bot)
    w_hard = tmod._compute_pfsp_weights(
        6,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[-40 * 1000.0, 0.0, 150 * 1000.0, -20 * 1000.0, 0.0, 150 * 1000.0],
        slot_games=[1000.0] * 6,
        mode="adaptive",
    )
    assert abs(float(np.sum(w_hard)) - 1.0) < 1e-12
    assert abs(float(np.sum(w_hard[:3])) - 0.65) < 1e-9
    assert w_hard[0] > w_hard[1] > w_hard[2] >= 0.04 - 1e-9
    assert w_hard[3] > w_hard[4] > w_hard[5] == 0.0

    # 4. Tiered anchor mass linear auto-relaxation: 0.65 -> 0.40 when min(pl_hat[:k_anc]) > 25.0
    g_big = 100000.0
    w_mid = tmod._compute_pfsp_weights(
        5,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[37.5 * (g_big + 50.0), 60.0 * g_big, 80.0 * g_big, 0.0, 0.0],
        slot_games=[g_big, g_big, g_big, 100.0, 100.0],
        mode="adaptive",
    )
    assert abs(float(np.sum(w_mid[:3])) - 0.525) < 1e-3, f"Expected ~0.525, got {np.sum(w_mid[:3])}"

    w_hi = tmod._compute_pfsp_weights(
        5,
        anchor_weight=0.65,
        has_anchor=True,
        n_anchors=3,
        slot_pl_sum=[70.0 * g_big, 80.0 * g_big, 90.0 * g_big, 0.0, 0.0],
        slot_games=[g_big, g_big, g_big, 100.0, 100.0],
        mode="adaptive",
    )
    assert abs(float(np.sum(w_hi[:3])) - 0.40) < 1e-9, f"Expected 0.40, got {np.sum(w_hi[:3])}"
    assert np.all(w_hi[:3] >= 0.04 - 1e-9) and np.all(w_hi[3:] >= 0.02 - 1e-9)

    # 5. Update window cap + eviction sync + 4D style nearest-neighbor eviction
    pl_sum = [100.0, 200.0, 300.0, 400.0]
    eff_n = [10.0, 20.0, 30.0, 40.0]
    games: list[float] = [10.0, 20.0, 30.0, 40.0]
    target_g = [10.0, 20.0, 30.0, 40.0]
    style4 = [
        [0.38, 0.14, 0.01, 0.14],  # pinned anchor 0 (Kagashi)
        [0.24, 0.22, 0.02, 0.13],  # dynamic 1 (clone of newest!)
        [0.20, 0.18, 0.12, 0.10],  # dynamic 2 (unique Dama style)
        [0.241, 0.221, 0.020, 0.130],  # newest slot 3 (excluded from eviction)
    ]
    assert tmod._select_4d_style_evict_idx(style4, n_pinned_anchors=1) == 1
    tmod._update_league_slot_stats(pl_sum, eff_n, games, {1: (9000.0, 900.0)}, max_eff_n=600.0)
    assert abs(eff_n[1] - 600.0) < 1e-9
    assert abs(games[1] - 920.0) < 1e-9
    assert abs(pl_sum[1] / eff_n[1] - (9200.0 / 920.0)) < 1e-9
    tmod._evict_league_slot_stats(pl_sum, eff_n, games, 1, target_g, style4)
    assert len(pl_sum) == len(eff_n) == len(games) == len(target_g) == len(style4) == 3
    assert games == [10.0, 30.0, 40.0]


def test_open_win_bonus_gating() -> None:
    """Verify open_win_bonus=0.0 has 0 effect and >0.0 rewards ONLY open winning seats."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_off = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        open_win_bonus=0.0,
    )
    rl_on = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        open_win_bonus=0.08,
    )
    tr_off = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_off, pack_steps=2, seed=71, auto_warmup_compile=False
    )
    tr_on = Hydra3TpuTrainer(a_cfg, q_cfg, rl_on, pack_steps=2, seed=71, auto_warmup_compile=False)
    try:
        ap = init_model_params(a_cfg, seed=11)
        qp = init_model_params(q_cfg, seed=12)
        st_off = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=13)
        st_on = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=13)

        # 4 lanes at step 0:
        # lane 0: open seat 0 wins (ds4[0]=+80, wch=1) -> +0.08 bonus!
        # lane 1: closed seat 0 wins (om=0, ds4[0]=+80, wch=1) -> 0.0 bonus
        # lane 2: open seat 0 loses (om=1, ds4[0]=-80, wch=1) -> 0.0 bonus
        # lane 3: open seat 0 draw tenpai payment (om=1, ds4[0]=+15, wch=0) -> 0.0 bonus
        om = np.array([0b0001, 0b0000, 0b0001, 0b0001], dtype=np.uint8)
        wch = np.array([1, 1, 1, 0], dtype=np.uint8)
        ds4 = np.array(
            [
                [80.0, -80.0, 0.0, 0.0],
                [80.0, -80.0, 0.0, 0.0],
                [-80.0, 80.0, 0.0, 0.0],
                [15.0, -15.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        # Pin actor_seat = 0 on all lanes so seat 0's return reflects exact step-0 reward!
        pool_off = _MockPool(1, 4, open_win_steps={(0, 0): (om, wch, ds4)})
        pool_on = _MockPool(1, 4, open_win_steps={(0, 0): (om, wch, ds4)})
        pool_off.views(0)["actor_seat"][:] = 0
        pool_on.views(0)["actor_seat"][:] = 0

        # P1-03: open_win_bonus is zero-sum (+b winner, -b/3 others) on Actor GAE advantage ONLY;
        # PrivQ placement targets (`out[6].returns`) remain 100% untainted (diff == 0.0).
        captured_ret: dict[str, np.ndarray] = {}
        captured_adv: dict[str, np.ndarray] = {}
        orig_sweep_off = tr_off._sweep_and_gae_no_ema
        orig_sweep_on = tr_on._sweep_and_gae_no_ema

        def _wrap(tag: str, fn: Any):
            def _wrapped(*args: Any, **kwargs: Any):
                out = fn(*args, **kwargs)
                outcomes_arg = args[6]
                if tag == "off":
                    assert outcomes_arg.open_win4 is None, "Expected open_win4=None when bonus=0.0!"
                else:
                    assert outcomes_arg.open_win4 is not None
                    ow = np.asarray(outcomes_arg.open_win4)
                    expected_t0 = np.zeros((4, 4), dtype=np.bool_)
                    expected_t0[0, 0] = True
                    assert np.array_equal(ow[0], expected_t0), f"Bad open_win4 mask: {ow[0]}"
                captured_ret[tag] = np.asarray(out[6].returns).reshape(2, 4).copy()
                captured_adv[tag] = np.asarray(out[2]).reshape(2, 4).copy()
                return out

            return _wrapped

        tr_off._sweep_and_gae_no_ema = _wrap("off", orig_sweep_off)
        tr_on._sweep_and_gae_no_ema = _wrap("on", orig_sweep_on)
        tr_off.run_generation(st_off, pool_off, gen=1)
        tr_on.run_generation(st_on, pool_on, gen=1)

        ret_diff = captured_ret["on"][0] - captured_ret["off"][0]
        assert np.allclose(ret_diff, 0.0, atol=1e-6), (
            f"P1-03: PrivQ returns must stay pure placement, got {ret_diff}"
        )
        adv_diff = captured_adv["on"][0] - captured_adv["off"][0]
        assert abs(float(adv_diff[0]) - 0.08) < 1e-5, (
            f"Expected +0.08 zero-sum actor advantage on open-win lane 0, got {adv_diff}"
        )
        assert np.allclose(adv_diff[1:], 0.0, atol=1e-6), (
            f"Expected 0.0 on non-open-win lanes: {adv_diff}"
        )
    finally:
        tr_off.close()
        tr_on.close()
