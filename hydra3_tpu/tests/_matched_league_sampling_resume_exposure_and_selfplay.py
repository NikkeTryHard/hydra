from __future__ import annotations

try:
    from _matched_league_sampling_common import (
        _TRAIN_RL_DIR,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assign_exact_table_counts,
        _ExposureMockPool,
        _make_league_trainer,
        _tiny_cfgs,
        _TinyNoTermMockPool,
        compute_generation_exposure_metrics,
        init_model_params,
        logging,
        make_initial_train_state,
        np,
        pytest,
    )
except ModuleNotFoundError:
    from tests._matched_league_sampling_common import (
        _TRAIN_RL_DIR,
        Hydra3TpuTrainer,
        V72RlConfig,
        _assign_exact_table_counts,
        _ExposureMockPool,
        _make_league_trainer,
        _tiny_cfgs,
        _TinyNoTermMockPool,
        compute_generation_exposure_metrics,
        init_model_params,
        logging,
        make_initial_train_state,
        np,
        pytest,
    )


def test_legacy_checkpoint_resume_recomputes_cohort_palette_probs() -> None:
    """Restoring a legacy checkpoint without cohort_palette_probs refreshes p_pal immediately on Gen 1."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    rl_cfg = V72RlConfig(
        gens=32,
        batch_per_cohort=8,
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
        frozen_league_frac=0.25,
        league_rotate_gens=64,
        kl_ema_beta=0.0,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, seed=11390, auto_warmup_compile=False)
    pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=11391)
    try:
        # Simulate legacy trainer_state JSON (has cohort_palette, no cohort_palette_probs, mid-rotation).
        legacy_state = tr.export_trainer_state()
        legacy_state["cohort_palette"] = [[0, 1, 2], [1, 2, 3]]
        legacy_state["cohort_last_rot_gen"] = [10, 10]
        legacy_state.pop("cohort_palette_probs", None)
        tr.restore_trainer_state(legacy_state)
        assert tr._cohort_palette_probs_restored is False
        assert tr._cohort_palette_probs == [
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        ]

        ap = init_model_params(a_cfg, seed=11392)
        qp = init_model_params(q_cfg, seed=11393)
        opps = [init_model_params(a_cfg, seed=11400 + i) for i in range(4)]
        st = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=11394, use_muon=False, opt_mode="adamw"
        )
        w4 = np.array([0.70, 0.15, 0.10, 0.05], dtype=np.float64)
        st, m = tr.run_generation(st, pool, gen=15, league_pool=opps, league_opp_weights=w4)
        assert m["nonfinite"] == 0.0
        assert tr._cohort_palette_probs_restored is True
        # Exact water-filling for [0.70, 0.15, 0.10, 0.05] pins slots 0 & 1 -> p_pal == (0.70, 0.15, 0.15).
        for c in range(2):
            assert abs(tr._cohort_palette_probs[c][0] - 0.70) < 1.0e-9
            assert abs(tr._cohort_palette_probs[c][1] - 0.15) < 1.0e-9
            assert abs(tr._cohort_palette_probs[c][2] - 0.15) < 1.0e-9
    finally:
        tr.close()


def test_train_tpu_v72_new_stage_eval_ema_and_static_weights_wiring() -> None:
    """Verify --new-stage preserves explicit --init-eval-ema and static weights disable deficit."""
    src = "\n".join(path.read_text(encoding="utf-8") for path in sorted(_TRAIN_RL_DIR.glob("*.py")))
    assert 'init_eval_ema_path = str(args.init_eval_ema or "").strip()' in src
    assert "league_opp_weights=static_league_opp_weights," in src
    assert "if (league_pool and static_league_opp_weights is None)" in src


def test_live_exposure_telemetry_exact_mixes_and_zero_double_dilution() -> None:
    """Verify exact Report #8 §1.4 exposure shares, zero double-dilution, and live trainer metrics."""
    mix_cases: list[
        tuple[str, tuple[float, float, float, float], tuple[int, int, int, int], float]
    ] = [
        ("prop_50_0_15_35", (0.50, 0.0, 0.15, 0.35), (30, 0, 9, 21), 7.0 / 53.0),
        ("solo55_45_0_0_55", (0.45, 0.0, 0.0, 0.55), (27, 0, 0, 33), 11.0 / 47.0),
        ("order4_50_167_083_25", (0.50, 1.0 / 6.0, 1.0 / 12.0, 0.25), (30, 10, 5, 15), 3.0 / 35.0),
    ]

    # 1. Pure host helper: verify exact shares for BOTH all-4-seat buffers and learner-only rows
    # with forced/padded active_mask=False entries (proving ZERO double-dilution!).
    for name, probs4, counts4, exp_solo in mix_cases:
        # (a) All-4-seat rollout buffer with 25% forced (lc < 2) active_mask=False turns.
        tt_all_parts: list[np.ndarray] = []
        mask_all_parts: list[np.ndarray] = []
        for tid, (nt, nl) in enumerate(zip(counts4, (4, 3, 2, 1), strict=True)):
            if nt == 0:
                continue
            tt_all_parts.append(np.full(nt * 4 * 20, tid, dtype=np.uint8))
            act = np.tile(np.repeat(np.arange(4), 20), nt) < nl
            act &= (np.tile(np.arange(20), 4 * nt) % 4) != 0
            mask_all_parts.append(act)
        tt_all = np.concatenate(tt_all_parts)
        mask_all = np.concatenate(mask_all_parts)
        for tp_arg in (probs4, None):
            m_all = compute_generation_exposure_metrics(
                tt_all, mask_all, table_probs=tp_arg, all_seat_rows=True
            )
            assert m_all["exp_solo_row_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m_all["exp_solo_pg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m_all["exp_solo_reg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m_all["exp_solo_theoretical_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert abs(m_all["exp_solo_pg_delta"]) < 1e-14, name
            assert m_all["exp_max_pg_reg_share_gap"] == 0.0, name
            assert m_all["exp_active_rows_total"] == float(np.sum(mask_all)), name
            assert (
                m_all["exp_4v0_pg_share"]
                + m_all["exp_3v1_pg_share"]
                + m_all["exp_2v2_pg_share"]
                + m_all["exp_1v3_pg_share"]
            ) == pytest.approx(1.0, abs=1e-14), name

        # (b) Learner-only rows with 20% forced/padded active_mask=False (ZERO double-dilution!).
        tt_learn = np.concatenate(
            [
                np.full(nt * nl * 25, tid, dtype=np.int64)
                for tid, (nt, nl) in enumerate(zip(counts4, (4, 3, 2, 1), strict=True))
                if nt > 0
            ]
        )
        mask_learn = np.ones(tt_learn.size, dtype=np.bool_)
        mask_learn[::5] = False
        m_learn = compute_generation_exposure_metrics(
            tt_learn, mask_learn, table_probs=None, all_seat_rows=False
        )
        assert m_learn["exp_solo_pg_share"] == pytest.approx(exp_solo, abs=1e-14), name
        assert m_learn["exp_solo_theoretical_share"] == pytest.approx(exp_solo, abs=1e-14), name
        assert abs(m_learn["exp_solo_pg_delta"]) < 1e-14, name

    # Decimal Order-4 (50, 16.67, 8.33, 25) matches 0.08571 cleanly.
    m_empty = compute_generation_exposure_metrics(
        np.zeros((2, 4, 8), dtype=np.uint8),
        np.zeros((2, 4, 8), dtype=np.bool_),
        table_probs=(0.50, 0.1667, 0.0833, 0.25),
        all_seat_rows=True,
    )
    assert m_empty["exp_active_rows_total"] == 0.0
    assert m_empty["exp_solo_pg_share"] == 0.0
    assert m_empty["exp_solo_theoretical_share"] == pytest.approx(0.0857133061, abs=1e-6)

    # 2. End-to-end Hydra3TpuTrainer.run_generation across all 3 mixes with 50% forced lc=1 ticks.
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    opp = init_model_params(a_cfg, seed=12512)
    for idx, (name, probs4, counts4, exp_solo) in enumerate(mix_cases):
        ap = init_model_params(a_cfg, seed=12510)
        qp = init_model_params(q_cfg, seed=12511)
        st_cur = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=12513 + idx, use_muon=False, opt_mode="adamw"
        )
        rl_cfg = V72RlConfig(
            gens=4,
            batch_per_cohort=30,
            num_cohorts=2,
            horizon=8,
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
            league_table_mix=probs4,
            kl_ema_beta=0.0,
        )
        tr = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=4, seed=12520 + idx, auto_warmup_compile=False
        )
        pool = _ExposureMockPool(num_cohorts=2, batch=30, forced_after_step=4, seed=12530 + idx)
        try:
            _assign_exact_table_counts(tr, counts4)
            _, m = tr.run_generation(st_cur, pool, gen=1, league_pool=[opp])
            exp_active = float(4 * counts4[0] + 3 * counts4[1] + 2 * counts4[2] + 1 * counts4[3])
            assert m["nonfinite"] == 0.0
            assert m["exp_active_rows_total"] == exp_active, name
            assert m["exp_solo_row_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m["exp_solo_pg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m["exp_solo_reg_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert m["exp_solo_theoretical_share"] == pytest.approx(exp_solo, abs=1e-14), name
            assert abs(m["exp_solo_pg_delta"]) < 1e-14, name
            assert m["exp_max_pg_reg_share_gap"] == 0.0, name
            assert m["exp_4v0_pg_share"] == pytest.approx(4 * counts4[0] / exp_active, abs=1e-14)
            assert m["exp_3v1_pg_share"] == pytest.approx(3 * counts4[1] / exp_active, abs=1e-14)
            assert m["exp_2v2_pg_share"] == pytest.approx(2 * counts4[2] / exp_active, abs=1e-14)
            assert m["exp_1v3_pg_share"] == pytest.approx(1 * counts4[3] / exp_active, abs=1e-14)
        finally:
            tr.close()

    # 3. Live mid-rollout hanchan termination: 4v0 on ticks 0..3 -> resamples to 1v3 on ticks 4..7.
    rl_mid = V72RlConfig(
        gens=4,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=8,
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
        league_table_mix=(0.0, 0.0, 0.0, 1.0),
        kl_ema_beta=0.0,
    )
    tr_mid = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_mid, pack_steps=4, seed=12540, auto_warmup_compile=False
    )
    pool_mid = _ExposureMockPool(num_cohorts=2, batch=8, term_at_step=3, seed=12541)
    st_mid = make_initial_train_state(
        init_model_params(a_cfg, seed=12542),
        init_model_params(q_cfg, seed=12543),
        a_cfg,
        q_cfg,
        seed=12544,
        use_muon=False,
        opt_mode="adamw",
    )
    try:
        # Start all 16 lanes as 4v0; after tick 3 term_done resamples every lane into 1v3.
        _assign_exact_table_counts(tr_mid, (16, 0, 0, 0))
        _, m_mid = tr_mid.run_generation(st_mid, pool_mid, gen=1, league_pool=[opp])
        assert m_mid["nonfinite"] == 0.0
        # Ticks 0..3: 16 * 4 = 64 active 4v0 rows; ticks 4..7: 16 * 1 = 16 active 1v3 rows.
        assert m_mid["exp_active_rows_total"] == 80.0
        assert m_mid["exp_4v0_pg_share"] == pytest.approx(0.8, abs=1e-14)
        assert m_mid["exp_1v3_pg_share"] == pytest.approx(0.2, abs=1e-14)
        assert m_mid["exp_solo_pg_share"] == pytest.approx(0.2, abs=1e-14)
        assert m_mid["exp_solo_theoretical_share"] == pytest.approx(1.0, abs=1e-14)
        assert m_mid["exp_solo_pg_delta"] == pytest.approx(-0.8, abs=1e-14)
    finally:
        tr_mid.close()


def test_pure_4v0_selfplay_no_exposure_warning_and_backward_compat(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Pure 4v0 self-play emits zero solo-dilution warnings and keeps metrics backward-compatible."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    for idx, mix_val in enumerate((None, (1.0, 0.0, 0.0, 0.0))):
        st_sp = make_initial_train_state(
            init_model_params(a_cfg, seed=12550),
            init_model_params(q_cfg, seed=12551),
            a_cfg,
            q_cfg,
            seed=12552 + idx,
            use_muon=False,
            opt_mode="adamw",
        )
        rl_sp = V72RlConfig(
            gens=2,
            batch_per_cohort=8,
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
            frozen_league_frac=0.0,
            league_table_mix=mix_val,
            kl_ema_beta=0.0,
        )
        pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=12555 + idx)
        with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
            caplog.clear()
            tr = Hydra3TpuTrainer(
                a_cfg, q_cfg, rl_sp, pack_steps=2, seed=12560 + idx, auto_warmup_compile=False
            )
            try:
                assert tr._league_theo_solo_share == 0.0
                assert tr._solo_exposure_warned is False
                _, m = tr.run_generation(st_sp, pool, gen=1)
                assert m["nonfinite"] == 0.0
                assert m["league_1v3_frac"] == 0.0
                assert m["league_opp_frac"] == 0.0
                assert m["league_mid_hanchan_scrambles"] == 0.0
                assert not any(k.startswith("exp_") for k in m), (
                    f"Pure 4v0 self-play leaked exposure keys: {[k for k in m if k.startswith('exp_')]}"
                )
            finally:
                tr.close()
        exp_warns = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
        assert len(exp_warns) == 0, f"Unexpected solo dilution warning in pure 4v0: {exp_warns}"


def test_solo_exposure_dilution_warning_threshold_and_once_guard(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Diluted league (<15% solo share) logs once; >=15% or p_solo==0 logs none; opp_mass guarded."""
    a_cfg, q_cfg = _tiny_cfgs(wire_version=6)
    ap = init_model_params(a_cfg, seed=12570)
    qp = init_model_params(q_cfg, seed=12571)
    opp = init_model_params(a_cfg, seed=12572)
    st0 = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=12573, use_muon=False, opt_mode="adamw"
    )
    pool = _TinyNoTermMockPool(num_cohorts=2, batch=8, seed=12574)

    # 1. Diluted Order-4 (p_solo=0.25 -> 8.57% < 15%): warns ONCE at gen 0, never spams gen 1..2.
    with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
        caplog.clear()
        tr_dil = _make_league_trainer(
            batch_per_cohort=8,
            league_table_mix=(0.50, 1.0 / 6.0, 1.0 / 12.0, 0.25),
            seed=12575,
        )
        try:
            assert tr_dil._league_theo_solo_share == pytest.approx(3.0 / 35.0, abs=1e-14)
            assert tr_dil._solo_exposure_warned is True
            warns_init = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_init) == 1
            assert "8.57%" in warns_init[0].getMessage()
            assert "15.0%" in warns_init[0].getMessage()
            st1, m1 = tr_dil.run_generation(st0, pool, gen=1, league_pool=[opp])
            _, m2 = tr_dil.run_generation(st1, pool, gen=2, league_pool=[opp])
            assert m1["nonfinite"] == 0.0 and m2["nonfinite"] == 0.0
            warns_after = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_after) == 1, (
                f"Expected single one-time warning, got {len(warns_after)}"
            )
        finally:
            tr_dil.close()

    # 2. Sufficient solo share (p_solo=0.55 -> 23.40% >= 15%): ZERO warnings across init + gens.
    st_ok = make_initial_train_state(
        init_model_params(a_cfg, seed=12570),
        init_model_params(q_cfg, seed=12571),
        a_cfg,
        q_cfg,
        seed=12578,
        use_muon=False,
        opt_mode="adamw",
    )
    with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
        caplog.clear()
        tr_ok = _make_league_trainer(
            batch_per_cohort=8,
            league_table_mix=(0.45, 0.0, 0.0, 0.55),
            seed=12576,
        )
        try:
            assert tr_ok._league_theo_solo_share == pytest.approx(11.0 / 47.0, abs=1e-14)
            assert tr_ok._solo_exposure_warned is False
            st1, m1 = tr_ok.run_generation(st_ok, pool, gen=1, league_pool=[opp])
            assert m1["nonfinite"] == 0.0
            assert m1["exp_solo_theoretical_share"] == pytest.approx(11.0 / 47.0, abs=1e-14)
            warns_ok = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_ok) == 0, f"Unexpected warning for 23.4% solo share: {warns_ok}"

            # Dynamic opp_mass=0.30 drops effective solo share to 0.165 / 3.505 = 4.71% < 15% -> warns once!
            w_low = np.array([0.30], dtype=np.float64)
            st2, m2 = tr_ok.run_generation(
                st1, pool, gen=2, league_pool=[opp], league_opp_weights=w_low
            )
            _, m3 = tr_ok.run_generation(
                st2, pool, gen=3, league_pool=[opp], league_opp_weights=w_low
            )
            assert m2["nonfinite"] == 0.0 and m3["nonfinite"] == 0.0
            assert m2["exp_solo_theoretical_share"] == pytest.approx(0.165 / 3.505, abs=1e-14)
            warns_dyn = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_dyn) == 1
            assert "4.71%" in warns_dyn[0].getMessage()
        finally:
            tr_ok.close()

    # 3. Mixed league with p_solo=0.0 triggers NO spurious solo-dilution warning.
    with caplog.at_level(logging.WARNING, logger="hydra3_tpu.trainer"):
        caplog.clear()
        tr_nosolo = _make_league_trainer(
            batch_per_cohort=8,
            league_table_mix=(0.50, 0.25, 0.25, 0.0),
            seed=12577,
        )
        try:
            assert tr_nosolo._league_theo_solo_share == 0.0
            assert tr_nosolo._solo_exposure_warned is False
            warns_ns = [r for r in caplog.records if "[EXPOSURE]" in r.getMessage()]
            assert len(warns_ns) == 0
        finally:
            tr_nosolo.close()
