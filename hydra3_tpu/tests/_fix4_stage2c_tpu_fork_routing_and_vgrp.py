from __future__ import annotations

try:
    from _fix4_stage2c_tpu_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        Any,
        H3GrpOracle,
        Hydra3TpuTrainer,
        V72RlConfig,
        _build_batched_vgrp_rp,
        _MockPool,
        _tiny_cfgs,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
        init_model_params,
        jnp,
        make_initial_train_state,
        np,
        payoff_vector,
        privq_fork_pair_loss,
        sys,
        tmod,
    )
except ModuleNotFoundError:
    from tests._fix4_stage2c_tpu_common import (
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        Any,
        H3GrpOracle,
        Hydra3TpuTrainer,
        V72RlConfig,
        _build_batched_vgrp_rp,
        _MockPool,
        _tiny_cfgs,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
        init_model_params,
        jnp,
        make_initial_train_state,
        np,
        payoff_vector,
        privq_fork_pair_loss,
        sys,
        tmod,
    )


def test_vgrp_for_forks_and_min_round_ch20_preservation() -> None:
    """Verify vgrp_for_forks decoupling, vgrp_min_round=7 filtering, kd_vgrp, and Ch-20 preservation."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_fk = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=1,
        horizon=2,
        ppo_epochs=1,
        num_minibatches=1,
        use_vgrp=False,
        vgrp_for_forks=True,
        fork_stop_at_kyoku=True,
        vgrp_min_round=7,
    )
    tr_fk = Hydra3TpuTrainer(a_cfg, q_cfg, rl_fk, pack_steps=2, seed=81, auto_warmup_compile=False)
    try:
        assert tr_fk._vgrp_oracle is not None, "P0-05: vgrp_for_forks must load H3GrpOracle!"
    finally:
        tr_fk.close()

    # 1. `_build_batched_vgrp_rp` respects `min_round=7` (East-1..South-3 zeroed, South-4 populated)
    oracle = H3GrpOracle(None)
    sc_pts = np.array(
        [[35000.0, 25000.0, 22000.0, 18000.0], [31000.0, 27000.0, 23000.0, 19000.0]],
        dtype=np.float32,
    )
    rk_v = np.array([(3 << 8) | 0, (7 << 8) | 1], dtype=np.int32)  # East-4 (3) vs South-4 (7)
    kyo_v = np.zeros((2,), dtype=np.int32)
    idlr_v = np.zeros((2,), dtype=np.int32)
    k_idx = np.array([0, 1], dtype=np.int32)
    vgrp_req = [[(1, k_idx, sc_pts, rk_v, kyo_v, idlr_v)]]

    rp_min7 = _build_batched_vgrp_rp(oracle, vgrp_req, 1, 3, 2, min_round=7)
    assert float(np.sum(rp_min7[1, 0])) == 0.0, "round=3 (<7) must stay zeroed!"
    assert abs(float(np.sum(rp_min7[1, 1])) - 4.0) < 1e-5, (
        "round=7 (>=7) must be doubly-stochastic!"
    )

    # 2. `compute_semimdp_gae` with `kd_vgrp` never overwrites round<7 rows with 0.0
    T_g, B_g = 3, 2
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    actor_seat = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    rewards4 = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32)
    ds4_pts = jnp.zeros((T_g, B_g, 4), dtype=jnp.float32)
    term_done = jnp.zeros((T_g, B_g), dtype=jnp.bool_)
    kyoku_done = jnp.array([[False, False], [True, True], [False, False]], dtype=jnp.bool_)
    term_rk4 = jnp.zeros((T_g, B_g, 4), dtype=jnp.int32)
    v_exp = jnp.full((T_g, B_g), 0.1, dtype=jnp.float32)
    q_ch = jnp.full((T_g, B_g), 0.15, dtype=jnp.float32)
    boot_rp = jnp.broadcast_to(
        jnp.array(
            [
                [0.6, 0.2, 0.1, 0.1],
                [0.2, 0.5, 0.2, 0.1],
                [0.1, 0.2, 0.5, 0.2],
                [0.1, 0.1, 0.2, 0.6],
            ],
            dtype=jnp.float32,
        )[None, :, :],
        (B_g, 4, 4),
    )

    gae_no_vgrp = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        kyoku_vgrp_rp_abs=None,
        vgrp_blend=1.0,
    )
    gae_min7 = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        kyoku_vgrp_rp_abs=jnp.asarray(rp_min7),
        vgrp_blend=1.0,
    )
    # Lane 0 (round=3 < 7 => vgrp_rp zeroed): MUST match no-VGRP bit-exact!
    assert np.allclose(
        np.asarray(gae_min7.returns[:, 0]), np.asarray(gae_no_vgrp.returns[:, 0]), atol=1e-6
    )
    assert np.allclose(
        np.asarray(gae_min7.rank4_soft_tgt[:, 0]),
        np.asarray(gae_no_vgrp.rank4_soft_tgt[:, 0]),
        atol=1e-6,
    )
    # Lane 1 (round=7 >= 7 => vgrp_rp active): step 0/1 rank4_soft_tgt replaced by vgrp_rp!
    assert np.allclose(np.asarray(gae_min7.rank4_soft_tgt[1, 1]), rp_min7[1, 1], atol=1e-6)

    # 3. `compute_vr2_trace_and_gram` preserves VR-2 Ch-20 on round<7 and truncates on round>=7!
    delta_ch = jnp.zeros((T_g, B_g, 4, 21), dtype=jnp.float32)
    delta_ch = delta_ch.at[1, :, 0, 20].set(0.5)
    w_lag = jnp.zeros((21,), dtype=jnp.float32).at[20].set(1.0)
    hero_tb = jnp.ones((T_g, B_g), dtype=jnp.bool_)
    lc_tb = jnp.full((T_g, B_g), 2, dtype=jnp.int32)
    desc_bk_tb = jnp.zeros((T_g, B_g, 32, 16), dtype=jnp.int8)
    old_lp_tb = jnp.full((T_g, B_g, 32), -1e30, dtype=jnp.float32).at[:, :, :2].set(np.log(0.5))
    q_priv_tb = jnp.zeros((T_g, B_g, 32), dtype=jnp.float32)
    ch_local_tb = jnp.zeros((T_g, B_g), dtype=jnp.int32)
    adv_raw = jnp.zeros((T_g, B_g), dtype=jnp.float32)

    adv_no_vgrp, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=actor_seat,
        term_done_tb=term_done,
        kyoku_done_tb=kyoku_done,
        delta_ch_tb=delta_ch,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_bk_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_priv_tb,
        ch_local_tb=ch_local_tb,
        dr_control_variate=False,
        use_vgrp=False,
        vgrp_blend=0.0,
    )
    adv_min7, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=actor_seat,
        term_done_tb=term_done,
        kyoku_done_tb=kyoku_done,
        delta_ch_tb=delta_ch,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_bk_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_priv_tb,
        ch_local_tb=ch_local_tb,
        dr_control_variate=False,
        use_vgrp=True,
        vgrp_blend=1.0,
        kyoku_vgrp_rp_abs=jnp.asarray(rp_min7),
    )
    # Lane 0 (round < 7): Ch-20 100% preserved (+0.5 at step 1)!
    assert abs(float(adv_min7[1, 0]) - 0.5) < 1e-6
    assert np.allclose(np.asarray(adv_min7[:, 0]), np.asarray(adv_no_vgrp[:, 0]), atol=1e-6)
    # Lane 1 (round >= 7): Ch-20 truncated to 0.0 when vgrp_blend == 1.0!
    assert abs(float(adv_min7[1, 1])) < 1e-6


def test_p1_16_fail_fast_fork_stop_without_vgrp() -> None:
    """Verify P1-16 fail-fast ValueError in both Hydra3TpuTrainer.__init__ and CLI parse_args."""
    a_cfg, q_cfg = _tiny_cfgs()
    bad_rl = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        fork_stop_at_kyoku=True,
        use_vgrp=False,
        vgrp_for_forks=False,
    )
    raised = False
    try:
        Hydra3TpuTrainer(a_cfg, q_cfg, bad_rl, pack_steps=2, seed=91, auto_warmup_compile=False)
    except ValueError as exc:
        raised = "vgrp" in str(exc).lower()
    assert raised, "Expected fail-fast ValueError for fork_stop_at_kyoku without V_GRP!"

    # Valid with vgrp_for_forks=True
    ok_rl = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        fork_stop_at_kyoku=True,
        use_vgrp=False,
        vgrp_for_forks=True,
    )
    tr_ok = Hydra3TpuTrainer(a_cfg, q_cfg, ok_rl, pack_steps=2, seed=92, auto_warmup_compile=False)
    tr_ok.close()

    # CLI parse_args check + new Fix #4 / Stage 2C flags and defaults
    orig_argv = list(sys.argv)
    try:
        sys.argv = ["train_tpu_v72.py", "--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
        args_def = tmod.parse_args()
        assert args_def.league_rotate_gens == 24
        assert args_def.league_pfsp_mode == "adaptive"
        assert args_def.open_win_bonus == 0.0
        assert args_def.vgrp_for_forks is False
        assert args_def.vgrp_min_round == 0
        assert args_def.fork_waves == 8

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--fork-stop-at-kyoku",
        ]
        cli_raised = False
        try:
            tmod.parse_args()
        except ValueError:
            cli_raised = True
        assert cli_raised, "Expected CLI ValueError on --fork-stop-at-kyoku without V_GRP!"

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--fork-stop-at-kyoku",
            "--vgrp-for-forks",
            "--vgrp-min-round",
            "7",
            "--fork-waves",
            "9",
            "--open-win-bonus",
            "0.08",
            "--league-pfsp-mode",
            "static",
        ]
        args_ok = tmod.parse_args()
        assert args_ok.vgrp_for_forks is True
        assert args_ok.vgrp_min_round == 7
        assert args_ok.fork_waves == 9
        assert abs(args_ok.open_win_bonus - 0.08) < 1e-9
        assert args_ok.league_pfsp_mode == "static"
    finally:
        sys.argv = orig_argv


def test_p1_15_fork_routed_to_replay_pass_0() -> None:
    """Verify P1-15: 1/1 critic + mb=1 + tv_active + replay routes fork_grad_fn onto rp_i==0."""
    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        kl_ema_beta=0.0,
        critic_replay_gens=2,
        critic_replay_passes=1,
        tv_critic_slots=2,
        tv_critic_cap=32,
        tv_batch_size=4,
        tv_min_fill=4,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
        tv_c_train=1.0,
        tv_p_calib=0.0,
        fork_max_count=4,
        fork_horizon=2,
        fork_waves=2,
        fork_pair_weight=0.25,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=101, auto_warmup_compile=False)
    try:
        ap = init_model_params(a_cfg, seed=21)
        qp = init_model_params(q_cfg, seed=22)
        state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=23)

        td_all = np.ones((8,), dtype=np.uint8)
        rk4_all = np.tile(np.array([0, 1, 2, 3], dtype=np.int32)[None, :], (8, 1))
        pool = _MockPool(
            4,
            8,
            term_steps={(0, 2): (td_all, rk4_all), (1, 2): (td_all, rk4_all)},
        )

        # Gen 1 fills replay slot 0 and commits TV rows into tv_ring
        state, _ = tr.run_generation(state, pool, gen=1)
        assert tr._tv_ring is not None and tr._tv_ring.v_fill >= 4

        # Spy on critic_mb_step calls during Gen 2 (now replay_ring.num_gens == 2 and tv_active!)
        step_log: list[tuple[bool, bool]] = []
        orig_crit_step = tr._critic_mb_step

        def _spy_crit_step(*args: Any, **kwargs: Any):
            # arg 7 = tv_flag_in (unified TV), arg 12 = extra_flag_in (separate TV / Fork)
            tv_flag = bool(np.asarray(args[7]))
            extra_flag = bool(np.asarray(args[12]))
            step_log.append((tv_flag, extra_flag))
            return orig_crit_step(*args, **kwargs)

        fork_calls: list[int] = []
        orig_fork_grad = tr._fork_grad_fn

        def _spy_fork_grad(*args: Any, **kwargs: Any):
            fork_calls.append(len(step_log))
            return orig_fork_grad(*args, **kwargs)

        tr._critic_mb_step = _spy_crit_step
        tr._fork_grad_fn = _spy_fork_grad

        pool2 = _MockPool(
            4,
            8,
            term_steps={(0, 2): (td_all, rk4_all), (1, 2): (td_all, rk4_all)},
        )
        state, m2 = tr.run_generation(state, pool2, gen=2)
        assert m2["tv_active"] == 1.0
        assert len(step_log) == 2, f"Expected 1 online + 1 replay critic step, got {step_log}"
        # Fork must fire AFTER online step 0 (before replay step 1), NOT on step 0!
        assert fork_calls == [1], (
            f"P1-15 failed: fork_grad_fn ran before step {fork_calls} (expected [1])"
        )
        # Step 1 (replay rp_i == 0) must have extra_flag=True and tv_flag=False
        assert step_log[1] == (False, True), (
            f"Expected replay step (tv=False, extra=True), got {step_log[1]}"
        )
        assert "fork_loss" in m2 and "fork_unif_nz" in m2
    finally:
        tr.close()


def test_p1_19_fork_unif_nz_and_alert_gate() -> None:
    """Verify P1-19 `fork_unif_nz` emission on all-tie vs non-zero forks and alert suppression."""
    _, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(gens=4, batch_per_cohort=8, num_cohorts=2, horizon=4)
    qp = init_model_params(q_cfg, seed=31)
    P = 8
    tok = jnp.zeros((P, 39, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16)
    priv = jnp.zeros((P, 39, PRIV_EXTRA_COLS), dtype=jnp.bfloat16)
    ev = jnp.zeros((P, 72), dtype=jnp.uint32)
    el = jnp.zeros((P,), dtype=jnp.int32)
    desc_ch = jnp.zeros((P, 16), dtype=jnp.int8).at[:, 1].set(1)
    desc_alt = jnp.zeros((P, 16), dtype=jnp.int8).at[:, 1].set(2)
    valid_p = jnp.ones((P,), dtype=jnp.bool_)
    unif_m = jnp.array([True, True, True, True, False, False, False, False], dtype=jnp.bool_)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # All-tie batch: dg_target == 0 everywhere => fork_unif_nz == 0.0, fork_unif_valid == 4.0
    _, aux_tie = privq_fork_pair_loss(
        qp,
        q_cfg,
        rl_cfg,
        tokens_priv_bf16=tok,
        tokens_priv_extra_bf16=priv,
        events_u32=ev,
        event_lens=el,
        desc_ch_i8=desc_ch,
        desc_alt_i8=desc_alt,
        dg_target=jnp.zeros((P,), dtype=jnp.float32),
        valid_pair=valid_p,
        unif_mask=unif_m,
        u4=u4,
    )
    assert float(aux_tie["fork_unif_valid"]) == 4.0
    assert float(aux_tie["fork_unif_nz"]) == 0.0
    assert float(aux_tie["fork_sign_acc"]) == 0.0

    # Mixed batch: 3 non-zero uniform targets out of 4
    dg_mix = jnp.array([0.2, -0.3, 0.0, 0.4, 0.5, -0.5, 0.0, 0.0], dtype=jnp.float32)
    _, aux_mix = privq_fork_pair_loss(
        qp,
        q_cfg,
        rl_cfg,
        tokens_priv_bf16=tok,
        tokens_priv_extra_bf16=priv,
        events_u32=ev,
        event_lens=el,
        desc_ch_i8=desc_ch,
        desc_alt_i8=desc_alt,
        dg_target=dg_mix,
        valid_pair=valid_p,
        unif_mask=unif_m,
        u4=u4,
    )
    assert float(aux_mix["fork_unif_valid"]) == 4.0
    assert float(aux_mix["fork_unif_nz"]) == 3.0

    # `_check_alerts` must NOT alert on all-tie gens (`fork_unif_nz == 0.0`)
    base_tie = {
        "gen": 100.0,
        "actor_stepped": 1.0,
        "actor/entropy": 0.8,
        "fork_unif_valid": 32.0,
        "fork_unif_nz": 0.0,
        "fork_sign_acc": 0.0,
        "fork_gap_slope": -0.1,
    }
    hist_tie = [{**base_tie, "gen": float(95 + i)} for i in range(5)]
    al_tie = tmod._check_alerts(base_tie, hist_tie)
    fork_rules_tie = [a["rule"] for a in al_tie if "fork_sign" in a["rule"]]
    assert not fork_rules_tie, f"False fork alert fired on all-tie batch: {al_tie}"

    # `_check_alerts` MUST require the widened 20-gen window (>= 16 valid logs, >= 256 unif_nz
    # pairs, median slope < 0.0, and strat_fork_sign_acc < 0.50 confirmation when present)
    base_bad = {
        **base_tie,
        "fork_unif_nz": 16.0,
        "fork_sign_acc": 0.30,
        "fork_gap_slope": -0.25,
        "strat_fork_sign_acc": 0.42,
        "fork_strat_valid": 48.0,
    }
    # Short 5-gen window must NOT false-RED
    hist_short = [{**base_bad, "gen": float(95 + i)} for i in range(5)]
    al_short = tmod._check_alerts(base_bad, hist_short)
    assert not any(a["rule"] == "fork_sign_inverted" for a in al_short), (
        f"Unexpected RED fork_sign_inverted on short 5-gen window: {al_short}"
    )

    # Low total fork_unif_nz (< 256 pairs across 20 gens) must NOT false-RED
    base_low_n = {**base_bad, "fork_unif_nz": 8.0}
    hist_low_n = [{**base_low_n, "gen": float(81 + i)} for i in range(19)]
    al_low_n = tmod._check_alerts(base_low_n, hist_low_n)
    assert not any(a["rule"] == "fork_sign_inverted" for a in al_low_n), (
        f"Unexpected RED fork_sign_inverted with < 256 pairs: {al_low_n}"
    )

    # Full 20-gen window (>= 16 valid logs, 320 >= 256 unif_nz pairs, median slope < 0, strat < 0.50)
    hist_bad = [{**base_bad, "gen": float(81 + i)} for i in range(19)]
    al_bad = tmod._check_alerts(base_bad, hist_bad)
    assert any(a["level"] == "RED" and a["rule"] == "fork_sign_inverted" for a in al_bad), (
        f"Expected RED fork_sign_inverted alert, got {al_bad}"
    )

    # When strategic fork sign acc is healthy (>= 0.50), RED must NOT fire (YELLOW only)
    base_strat_ok = {**base_bad, "strat_fork_sign_acc": 0.55}
    hist_strat_ok = [{**base_strat_ok, "gen": float(81 + i)} for i in range(19)]
    al_strat_ok = tmod._check_alerts(base_strat_ok, hist_strat_ok)
    assert not any(a["rule"] == "fork_sign_inverted" for a in al_strat_ok), (
        f"Unexpected RED fork_sign_inverted when strat_fork_sign_acc >= 0.50: {al_strat_ok}"
    )
    assert any(a["level"] == "YELLOW" and a["rule"] == "fork_sign_low" for a in al_strat_ok), (
        f"Expected YELLOW fork_sign_low when strat_fork_sign_acc >= 0.50, got {al_strat_ok}"
    )
