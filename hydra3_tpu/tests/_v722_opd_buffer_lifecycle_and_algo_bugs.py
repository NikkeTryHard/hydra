from __future__ import annotations

try:
    from _v722_opd_buffer_and_bugs_common import (
        _TPU_PKG_ROOT,
        OPD_SHARD_KEYS,
        Hydra3TpuTrainer,
        OpdShardBuffer,
        Path,
        V72ModelConfig,
        _accumulate_hero_kyoku_outcomes,
        _f32_to_bf16_u16,
        _load_script_module,
        _select_prism_bifurcation_slots,
        _write_mock_opd_shard,
        build_commitment_gate_q_beh_bk,
        init_model_params,
        jax,
        jnp,
        np,
        params_to_numpy_f32,
        sample_gumbel_with_commit_floor_dense_bk,
        save_safetensors_numpy,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._v722_opd_buffer_and_bugs_common import (
        _TPU_PKG_ROOT,
        OPD_SHARD_KEYS,
        Hydra3TpuTrainer,
        OpdShardBuffer,
        Path,
        V72ModelConfig,
        _accumulate_hero_kyoku_outcomes,
        _f32_to_bf16_u16,
        _load_script_module,
        _select_prism_bifurcation_slots,
        _write_mock_opd_shard,
        build_commitment_gate_q_beh_bk,
        init_model_params,
        jax,
        jnp,
        np,
        params_to_numpy_f32,
        sample_gumbel_with_commit_floor_dense_bk,
        save_safetensors_numpy,
        tempfile,
    )


def test_opd_shard_buffer_lifecycle() -> None:
    """Verify 12-key shard loading, 50/50 stratification, padding, retirement, and hot-reload."""
    with tempfile.TemporaryDirectory(prefix="hydra3_opd_buf_") as td:
        sdir = Path(td)
        # Empty dir returns None cleanly.
        buf = OpdShardBuffer(sdir, max_passes=2.0, override_frac=0.50, seed=17)
        assert buf.sample_batch(16) is None
        tel0 = buf.telemetry()
        assert tel0["active_shards"] == 0 and tel0["total_active_roots"] == 0

        # Incomplete .tmp files must be skipped.
        (sdir / ".shard_0000.tmp.1234.npz").write_bytes(b"corrupt")
        (sdir / "shard_0099.tmp.npz").write_bytes(b"corrupt")
        assert buf.poll() == 0

        # Write shard_0000 with 40 rows (20 overrides, 20 non-overrides) and test exact 50/50 split.
        _write_mock_opd_shard(sdir, 0, n_rows=40, n_override=20, seed=101)
        b1 = buf.sample_batch(20)
        assert b1 is not None
        for k in OPD_SHARD_KEYS:
            assert k in b1
        assert b1["valid_row_mask"].shape == (20,)
        assert bool(np.all(b1["valid_row_mask"]))
        assert int(np.sum(b1["override_mask"])) == 10
        assert int(np.sum(~b1["override_mask"])) == 10

        # Test graceful padding when requested batch_size exceeds stratum sizes.
        b_pad = buf.sample_batch(64)
        assert b_pad is not None
        assert b_pad["tok_pub_u16"].shape == (64, 39, 128)
        assert int(np.sum(b_pad["valid_row_mask"])) == 40
        assert not bool(np.any(b_pad["valid_row_mask"][40:]))
        # 20 + 40 = 60 draws / 40 rows = 1.5 passes (< 2.0), still active.
        tel_mid = buf.telemetry()
        assert tel_mid["active_shards"] == 1
        assert abs(float(tel_mid["mean_passes"]) - 1.5) < 1.0e-6

        # One more draw of 20 reaches 80 / 40 = 2.0 >= max_passes -> retired immediately!
        b2 = buf.sample_batch(20)
        assert b2 is not None
        tel_ret = buf.telemetry()
        assert tel_ret["active_shards"] == 0
        assert tel_ret["retired_shards"] == 1
        assert tel_ret["total_active_roots"] == 0
        # Polling again must NEVER reload the retired shard.
        assert buf.sample_batch(20) is None
        assert buf.telemetry()["retired_shards"] == 1

        # Hot-reload newly arriving shard_0001.npz seamlessly.
        _write_mock_opd_shard(sdir, 1, n_rows=24, n_override=8, seed=102)
        b3 = buf.sample_batch(20)
        assert b3 is not None
        # Target 10 ov + 10 non-ov, only 8 ov available -> 8 ov + 10 non-ov = 18 valid, 2 padded.
        assert int(np.sum(b3["valid_row_mask"])) == 18
        v_mask = b3["valid_row_mask"]
        assert int(np.sum(b3["override_mask"][v_mask])) == 8
        assert int(np.sum(~b3["override_mask"][v_mask])) == 10

        # Export & restore preserves retired_names and samples_drawn across restarts.
        st = buf.export_state()
        buf2 = OpdShardBuffer(sdir, max_passes=2.0, override_frac=0.50, seed=19)
        buf2.restore_state(st)
        tel_r = buf2.telemetry()
        assert tel_r["retired_shards"] == 1
        assert tel_r["active_shards"] == 1
        assert abs(float(tel_r["mean_passes"]) - (18.0 / 24.0)) < 1.0e-6


def test_opd_shard_buffer_max_ov_passes_and_state_compat() -> None:
    """Verify per-stratum `max_ov_passes` cap, fallback, retirement, telemetry, and state compat."""
    with tempfile.TemporaryDirectory(prefix="hydra3_opd_ovcap_") as td:
        sdir = Path(td)
        # 4% override stratum (4 overrides, 96 non-overrides) that would otherwise get 20x+ passes.
        _write_mock_opd_shard(sdir, 0, n_rows=100, n_override=4, seed=201)
        buf = OpdShardBuffer(sdir, max_passes=5.5, max_ov_passes=4.0, override_frac=0.50, seed=31)
        assert abs(float(buf.telemetry()["opd_buf_mean_ov_passes"]) - 0.0) < 1.0e-6

        # First 4 batches (target 8 ov + 8 non) draw all 4 overrides + 8 non-overrides each.
        for step_i in range(1, 5):
            b = buf.sample_batch(16)
            assert b is not None
            vm = b["valid_row_mask"]
            assert int(np.sum(vm)) == 12
            assert int(np.sum(b["override_mask"][vm])) == 4
            assert int(np.sum(~b["override_mask"][vm])) == 8
            tel = buf.telemetry()
            assert abs(float(tel["opd_buf_mean_ov_passes"]) - float(step_i)) < 1.0e-6
            assert tel["active_shards"] == 1

        # Once ov_passes >= 4.0 while overall passes < 5.5, stop drawing overrides and fall back
        # to non-override rows without incrementing ov_passes any further.
        for _ in range(2):
            b_fb = buf.sample_batch(16)
            assert b_fb is not None
            vm_fb = b_fb["valid_row_mask"]
            assert int(np.sum(vm_fb)) == 16
            assert int(np.sum(b_fb["override_mask"][vm_fb])) == 0
            assert int(np.sum(~b_fb["override_mask"][vm_fb])) == 16
            tel_fb = buf.telemetry()
            assert abs(float(tel_fb["opd_buf_mean_ov_passes"]) - 4.0) < 1.0e-6
            assert tel_fb["active_shards"] == 1

        # State export/restore round-trip preserves ov_samples_drawn & non_samples_drawn.
        st = buf.export_state()
        assert st["samples_drawn"]["shard_0000.npz"] == 80
        assert st["ov_samples_drawn"]["shard_0000.npz"] == 16
        assert st["non_samples_drawn"]["shard_0000.npz"] == 64

        buf_rt = OpdShardBuffer(
            sdir, max_passes=5.5, max_ov_passes=4.0, override_frac=0.50, seed=32
        )
        buf_rt.restore_state(st)
        tel_rt = buf_rt.telemetry()
        assert abs(float(tel_rt["mean_passes"]) - 0.80) < 1.0e-6
        assert abs(float(tel_rt["opd_buf_mean_ov_passes"]) - 4.0) < 1.0e-6
        b_rt = buf_rt.sample_batch(16)
        assert b_rt is not None
        vm_rt = b_rt["valid_row_mask"]
        assert int(np.sum(vm_rt)) == 16
        assert int(np.sum(b_rt["override_mask"][vm_rt])) == 0
        assert abs(float(buf_rt.telemetry()["opd_buf_mean_ov_passes"]) - 4.0) < 1.0e-6

        # Backward-compat restore of legacy state lacking ov_samples_drawn / non_samples_drawn.
        legacy_state = {"retired_names": [], "samples_drawn": {"shard_0000.npz": 50}}
        buf_leg = OpdShardBuffer(
            sdir, max_passes=5.5, max_ov_passes=4.0, override_frac=0.50, seed=33
        )
        buf_leg.restore_state(legacy_state)
        tel_leg = buf_leg.telemetry()
        assert abs(float(tel_leg["mean_passes"]) - 0.50) < 1.0e-6
        assert abs(float(tel_leg["opd_buf_mean_ov_passes"]) - 0.0) < 1.0e-6
        b_leg = buf_leg.sample_batch(16)
        assert b_leg is not None
        assert int(np.sum(b_leg["override_mask"][b_leg["valid_row_mask"]])) == 4
        assert abs(float(buf_leg.telemetry()["opd_buf_mean_ov_passes"]) - 1.0) < 1.0e-6

        # max_ov_passes <= 0.0 disables the per-stratum cap.
        buf_uncapped = OpdShardBuffer(
            sdir, max_passes=5.5, max_ov_passes=0.0, override_frac=0.50, seed=34
        )
        for _ in range(6):
            b_u = buf_uncapped.sample_batch(16)
            assert b_u is not None
            assert int(np.sum(b_u["override_mask"][b_u["valid_row_mask"]])) == 4
        assert abs(float(buf_uncapped.telemetry()["opd_buf_mean_ov_passes"]) - 6.0) < 1.0e-6

    # All-override shard (len(non_idx) == 0) retires immediately once ov_passes >= max_ov_passes.
    with tempfile.TemporaryDirectory(prefix="hydra3_opd_ovonly_") as td_ov:
        sdir_ov = Path(td_ov)
        _write_mock_opd_shard(sdir_ov, 0, n_rows=8, n_override=8, seed=202)
        buf_ov = OpdShardBuffer(
            sdir_ov, max_passes=10.0, max_ov_passes=4.0, override_frac=0.50, seed=35
        )
        for _ in range(8):
            b_ov = buf_ov.sample_batch(8)
            assert b_ov is not None
            assert int(np.sum(b_ov["override_mask"][b_ov["valid_row_mask"]])) == 4
        tel_done = buf_ov.telemetry()
        assert tel_done["active_shards"] == 0
        assert tel_done["retired_shards"] == 1
        assert buf_ov.sample_batch(8) is None


def test_algo_bug1_style4_unification_and_metadata() -> None:
    """Verify unified 1-player Hero style4 extraction, legacy sanitation, and actor ckpt stamping."""
    tmod = _load_script_module("train_tpu_v72_bug1", _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py")

    # 1. Unified extraction ignores per-opp call_rate/riichi_rate & 4-player dealin_per_kyoku
    #    when 1-player hero_* metrics are present.
    m = {
        "call_rate": 0.125,  # per-opp (legacy)
        "riichi_rate": 0.900,  # per-opp (legacy)
        "dealin_per_kyoku": 0.510,  # 4-player table Ron (legacy)
        "table_ron_per_kyoku": 0.510,
        "hero_call_rate": 0.31,
        "hero_riichi_rate": 0.22,
        "hero_dama_win_share": 0.11,
        "hero_dealin_per_kyoku": 0.125,
    }
    s4 = tmod._extract_style4_from_metrics(m)
    assert np.allclose(s4, [0.31, 0.22, 0.11, 0.125], atol=1.0e-6), f"Got {s4}"

    # 2. Legacy dict without hero_* sanitizes corrupted per-opp riichi (>0.55) and 4P Ron (>0.30).
    m_legacy = {
        "call_rate": 0.125,
        "riichi_rate": 0.900,
        "dealin_per_kyoku": 0.52,
    }
    s4_leg = tmod._extract_style4_from_metrics(m_legacy)
    assert abs(s4_leg[0] - 0.25) < 1.0e-6
    assert abs(s4_leg[1] - 0.20) < 1.0e-6
    assert abs(s4_leg[3] - 0.13) < 1.0e-6

    # 3. Metadata stamping & readback on actor.*.safetensors + legacy S2C metadata sanitation.
    tiny_cfg = V72ModelConfig(preset="tiny", width=64, depth=1, heads=1, ff_dim=128)
    params = init_model_params(tiny_cfg, seed=7)
    with tempfile.TemporaryDirectory(prefix="hydra3_style4_") as td:
        p_new = Path(td) / "actor.ema.safetensors"
        meta_new = tmod._build_ckpt_metadata(
            git_sha="deadbeef",
            preset="tiny",
            backend="xla",
            is_ema=True,
            ema_kind="train_ema",
            gen=10,
            total_decisions=1000,
            opt_mode="pion",
            use_muon=True,
            style4=s4,
        )
        assert "style4" in meta_new and meta_new["style4_version"] == tmod._STYLE4_VERSION
        save_safetensors_numpy(p_new, params_to_numpy_f32(params), metadata=meta_new)
        read_new = tmod._extract_style4_from_metadata(p_new)
        assert np.allclose(read_new, [0.31, 0.22, 0.11, 0.125], atol=1.0e-5)

        # Legacy corrupted S2C anchor metadata (no style4_version) is sanitized automatically.
        p_old = Path(td) / "legacy_snap.safetensors"
        save_safetensors_numpy(
            p_old,
            params_to_numpy_f32(params),
            metadata={"style4": "[0.1254, 0.9004, 0.02, 0.5106]"},
        )
        read_old = tmod._extract_style4_from_metadata(p_old)
        assert read_old[1] <= 0.30 and abs(read_old[3] - 0.5106 * 0.25) < 1.0e-4


def test_algo_bug3_prism_unif_bypass_yaku_gate_and_k3() -> None:
    """Verify PRISM skips unif_mask, gates Regime-2 on col 112 >= 0.5, and fixes Triangle K=3."""
    P, K = 4, 32
    logits = np.full((P, K), -20.0, dtype=np.float32)
    qvals = np.zeros((P, K), dtype=np.float32)
    lcs = np.array([4, 4, 4, 4], dtype=np.int32)
    desc = np.zeros((P, K, 16), dtype=np.int8)
    aids = np.tile(np.arange(K, dtype=np.int32)[None, :], (P, 1))
    tok_f32 = np.zeros((P, 39, 128), dtype=np.float32)

    # Row 0: Call vs Pass, BUT unif_mask[0] = True -> PRISM MUST NOT touch base_k0/base_k1!
    desc[0, 0, 1] = 0  # PASS
    desc[0, 1, 1] = 1  # alt
    desc[0, 2, 1] = 5  # PON
    logits[0, :4] = [0.0, -0.1, -8.0, -9.0]

    # Row 1: Tenpai Riichi vs Dama with ZERO yaku (tok[:, face, 112] == 0.0) -> MUST NOT ban Riichi!
    desc[1, 0, 1], desc[1, 0, 3], desc[1, 0, 6] = 3, 5, 1  # RIICHI face 5
    desc[1, 1, 1], desc[1, 1, 3], desc[1, 1, 6] = 3, 6, 1  # RIICHI face 6
    desc[1, 2, 1], desc[1, 2, 3], desc[1, 2, 6] = 1, 5, 0  # DAMA face 5 (0 yaku)
    desc[1, 3, 1], desc[1, 3, 3], desc[1, 3, 6] = 1, 7, 0  # non-tenpai discard
    logits[1, :4] = [0.0, -0.2, -8.0, -9.0]

    # Row 2: Tenpai Riichi vs Dama WITH live yaku on face 5 (col 112 = 1.0) & face 6 (col 112 = 1.0)
    desc[2, 0, 1], desc[2, 0, 3], desc[2, 0, 6] = 3, 5, 1  # RIICHI face 5
    desc[2, 1, 1], desc[2, 1, 3], desc[2, 1, 6] = 3, 6, 1  # RIICHI face 6
    desc[2, 2, 1], desc[2, 2, 3], desc[2, 2, 6] = 1, 5, 0  # yaku-valid DAMA face 5
    desc[2, 3, 1], desc[2, 3, 3], desc[2, 3, 6] = (
        1,
        6,
        0,
    )  # yaku-valid DAMA face 6 (for K=3 branch 2)
    tok_f32[2, 5, 112] = 1.0
    tok_f32[2, 6, 112] = 1.0
    logits[2, :4] = [0.0, -0.2, -5.0, -6.0]
    qvals[2, :4] = [0.0, -1.0, 0.1, 2.0]  # forces K=3 to prefer slot 3 as k_2 when using critic top

    # Row 3: Yaku-valid Riichi vs Dama, BUT unif_mask[3] = True -> PRISM bypassed!
    desc[3] = desc[2]
    tok_f32[3, 5, 112] = 1.0
    logits[3, :4] = [0.0, -0.2, -5.0, -6.0]

    tok_u16 = _f32_to_bf16_u16(tok_f32)
    base_k0 = np.array([0, 0, 0, 0], dtype=np.int32)
    base_k1 = np.array([1, 1, 1, 1], dtype=np.int32)
    unif_mask = np.array([True, False, False, True], dtype=np.bool_)

    k0, k1, forced, d0, d1 = _select_prism_bifurcation_slots(
        logits,
        lcs,
        desc,
        base_k0,
        base_k1,
        tok_pub_root=tok_u16,
        unif_mask=unif_mask,
        return_dama_flags=True,
    )
    assert np.array_equal(forced, np.array([False, False, True, False]))
    assert (int(k0[0]), int(k1[0])) == (0, 1)  # unif_mask bypassed!
    assert (int(k0[1]), int(k1[1])) == (0, 1) and (not d0[1]) and (not d1[1])  # zero-yaku bypassed!
    assert (int(k0[2]), int(k1[2])) == (0, 2) and (not d0[2]) and bool(d1[2])  # yaku-valid forced!
    assert (int(k0[3]), int(k1[3])) == (0, 1) and (not d0[3]) and (not d1[3])  # unif_mask bypassed!

    # Verify Triangle K=3 sets dama_is_k2=True when branch 2 is also a yaku-valid Dama discard.
    rng = np.random.default_rng(7)
    res_k3 = Hydra3TpuTrainer._select_fork_root_actions_k3_vec(
        logits,
        qvals,
        lcs,
        aids,
        desc,
        rng,
        None,
        prism_regime_splits=True,
        tok_pub_root=tok_u16,
        unif_mask=unif_mask,
        return_dama_flags=True,
    )
    _a0, _a1, a2, _, _, _, _, _, forced3, dk0, dk1, dk2 = res_k3
    assert np.array_equal(forced3, np.array([False, False, True, False]))
    assert not bool(dk0[1] or dk1[1] or dk2[1])
    assert bool(dk1[2]) and not bool(dk0[2])
    # If branch 2 selected slot 3 (yaku-valid Dama face 6), dk2[2] must be True; if slot 1 (Riichi), False.
    assert bool(dk2[2]) == (int(a2[2]) == 3)
    assert not bool(dk0[3] or dk1[3] or dk2[3])


def test_algo_bug4_hero_dealin_and_alerts() -> None:
    """Verify exact 1-player hero_dealin_per_kyoku vs table_ron_per_kyoku and alert thresholds."""
    tmod = _load_script_module("train_tpu_v72_bug4", _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py")

    # 5 kyoku-done rows:
    # 0: Single Ron (seat 0 wins +8000, seat 2 deals in -8000)
    # 1: Double Ron (seats 0, 1 win +4000/+2000, seat 3 deals in -6000)
    # 2: Tsumo (seat 1 wins +6000, seats 0, 2, 3 pay -2000 each -> 0 deal-in!)
    # 3: 3-tenpai Ryukyoku (seats 0, 1, 2 +1000, seat 3 -3000, step_ron=False -> 0 deal-in!)
    # 4: Triple Ron (seats 0, 1, 2 +2000, seat 3 -6000, step_ron=True -> 1 deal-in by seat 3!)
    ds4 = np.array(
        [
            [8000.0, 0.0, -8000.0, 0.0],
            [4000.0, 2000.0, 0.0, -6000.0],
            [-2000.0, 6000.0, -2000.0, -2000.0],
            [1000.0, 1000.0, 1000.0, -3000.0],
            [2000.0, 2000.0, 2000.0, -6000.0],
        ],
        dtype=np.float32,
    )
    ron_kd = np.array([True, True, False, False, True], dtype=np.bool_)
    open_mask = np.array([0b0101, 0b0010, 0b0001, 0b1000, 0b0000], dtype=np.uint8)
    dama_mask = np.zeros((5, 4), dtype=np.uint8)
    dama_mask[0, 0] = 1  # seat 0 won dama

    # Self-play (all 4 seats Hero): 20 player-kyokus, 3 deal-ins (rows 0, 1, 4), 5 open hands, 1 dama.
    hk, hf, hd, hdl = _accumulate_hero_kyoku_outcomes(
        ds4, ron_kd, None, kyoku_open_mask_kd=open_mask, kyoku_dama_win_mask_kd=dama_mask
    )
    assert hk == 20 and hf == 5 and hd == 1 and abs(hdl - 3.0) < 1.0e-6

    # 1v3 League (Hero is ONLY seat 2 across all 5 kyokus):
    # Hero dealt in ONLY on row 0 (not row 1 or 4 where seat 3 dealt in!), open on row 0, 0 dama.
    hm_1v3 = np.zeros((5, 4), dtype=np.bool_)
    hm_1v3[:, 2] = True
    hk_l, hf_l, hd_l, hdl_l = _accumulate_hero_kyoku_outcomes(
        ds4, ron_kd, hm_1v3, kyoku_open_mask_kd=open_mask, kyoku_dama_win_mask_kd=dama_mask
    )
    assert hk_l == 5 and hf_l == 1 and hd_l == 0 and abs(hdl_l - 1.0) < 1.0e-6

    # Alert calibration: healthy S2C rates (hero 0.13, table_ron 0.52) produce ZERO dealin alerts!
    base_m = {
        "gen": 200.0,
        "from_scratch": False,
        "actor_stepped": 1.0,
        "actor/entropy": 0.70,
        "kyokus_done": 100.0,
        "hero_dealin_per_kyoku": 0.13,
        "table_ron_per_kyoku": 0.52,
        "dealin_per_kyoku": 0.52,
    }
    hist4 = [{**base_m, "gen": float(196 + i)} for i in range(4)]
    al_ok = tmod._check_alerts(base_m, hist4)
    assert not any("dealin" in a["rule"] for a in al_ok), f"Unexpected false dealin alert: {al_ok}"

    # Elevated hero_dealin_per_kyoku > 0.18 fires YELLOW dealin_drift_warn even when table_ron <= 0.58!
    m_h_warn = {**base_m, "hero_dealin_per_kyoku": 0.19, "table_ron_per_kyoku": 0.50}
    h_warn = [{**m_h_warn, "gen": float(196 + i)} for i in range(4)]
    al_hw = tmod._check_alerts(m_h_warn, h_warn)
    assert any(a["level"] == "YELLOW" and a["rule"] == "dealin_drift_warn" for a in al_hw)

    # Elevated table_ron_per_kyoku > 0.58 fires YELLOW dealin_drift_warn!
    m_t_warn = {**base_m, "hero_dealin_per_kyoku": 0.13, "table_ron_per_kyoku": 0.60}
    t_warn = [{**m_t_warn, "gen": float(196 + i)} for i in range(4)]
    al_tw = tmod._check_alerts(m_t_warn, t_warn)
    assert any(a["level"] == "YELLOW" and a["rule"] == "dealin_drift_warn" for a in al_tw)

    # Extreme hero_dealin_per_kyoku > 0.22 fires RED dealin_spike!
    m_h_red = {**base_m, "hero_dealin_per_kyoku": 0.24, "table_ron_per_kyoku": 0.52}
    h_red = [{**m_h_red, "gen": float(196 + i)} for i in range(4)]
    al_hr = tmod._check_alerts(m_h_red, h_red)
    assert any(a["level"] == "RED" and a["rule"] == "dealin_spike" for a in al_hr)


def test_q_beh_commit_floor_builder() -> None:
    """Verify commitment-gate q_beh distribution sums to 1.0, hits floors, and no-ops at 0.0."""
    B, K = 6, 32
    logits = np.full((B, K), -30.0, dtype=np.float32)
    lcs = np.array([3, 3, 3, 3, 3, 3], dtype=np.int32)
    desc = np.zeros((B, K, 16), dtype=np.int8)
    tok = np.zeros((B, 39, 128), dtype=np.float32)

    # Row 0: Claim turn (PASS + CHI + PON), collapsed Call mass (~1e-4) -> lifted >= 0.025
    desc[0, 0, 1] = 0  # PASS
    desc[0, 1, 1] = 4  # CHI
    desc[0, 2, 1] = 5  # PON (preferred over CHI)
    logits[0, :3] = [0.0, -10.0, -9.0]

    # Row 1: Yaku-valid Riichi vs Dama tenpai (col 112 = 1.0), collapsed Dama -> lifted >= 0.025
    desc[1, 0, 1], desc[1, 0, 3], desc[1, 0, 6] = 3, 4, 1
    desc[1, 1, 1], desc[1, 1, 3], desc[1, 1, 6] = 1, 4, 0
    desc[1, 2, 1], desc[1, 2, 3], desc[1, 2, 6] = 1, 9, 0
    tok[1, 4, 112] = 1.0
    logits[1, :3] = [0.0, -12.0, -15.0]

    # Row 2: Zero-yaku Riichi vs Dama tenpai (col 112 = 0.0) -> MUST NOT lift!
    desc[2] = desc[1]
    logits[2, :3] = [0.0, -12.0, -15.0]

    # Row 3: CertBottom suicide-win (tok[38, 114] = 1.0, TSUMO + 2 discards) -> non-win lifted >= 0.025
    desc[3, 0, 1] = 10  # TSUMO
    desc[3, 1, 1] = 1  # discard A
    desc[3, 2, 1] = 1  # discard B
    tok[3, 38, 114] = 1.0
    logits[3, :3] = [0.0, -11.0, -12.0]

    # Row 4: Normal win (tok[38, 114]=0, tok[38, 116]=0) -> MUST NOT lift non-win!
    desc[4] = desc[3]
    logits[4, :3] = [0.0, -11.0, -12.0]

    # Row 5: Opponent claim turn (hero_mask[5] = False) -> MUST NOT lift!
    desc[5] = desc[0]
    logits[5, :3] = [0.0, -10.0, -9.0]

    hero_mask = jnp.array([True, True, True, True, True, False], dtype=jnp.bool_)
    tok_u16 = jnp.asarray(_f32_to_bf16_u16(tok))
    logits_j = jnp.asarray(logits)
    lcs_j = jnp.asarray(lcs)
    desc_j = jnp.asarray(desc)

    # Exact no-op at commit_floor == 0.0
    q0, p0 = build_commitment_gate_q_beh_bk(
        logits_j, lcs_j, desc_j, tok_u16, 0.0, hero_mask=hero_mask
    )
    assert np.allclose(np.asarray(q0), np.asarray(p0), atol=1.0e-7)

    # Active floor = 0.025
    fl = 0.025
    q, p = build_commitment_gate_q_beh_bk(logits_j, lcs_j, desc_j, tok_u16, fl, hero_mask=hero_mask)
    q_np = np.asarray(q)
    p_np = np.asarray(p)
    assert np.allclose(np.sum(q_np, axis=-1), 1.0, atol=1.0e-6)
    assert np.all(q_np[:, 3:] == 0.0)
    # Row 0 (Claim): Call mass lifted to 0.025, PON > CHI preserved!
    assert abs(float(q_np[0, 1] + q_np[0, 2]) - fl) < 1.0e-5
    assert q_np[0, 2] > q_np[0, 1] > 0.0
    # Row 1 (Yaku-valid Dama): Dama slot lifted to 0.025!
    assert abs(float(q_np[1, 1]) - fl) < 1.0e-5
    # Row 2 (Zero-yaku tenpai): unchanged!
    assert np.allclose(q_np[2], p_np[2], atol=1.0e-7)
    # Row 3 (CertBottom suicide-win): Non-win mass lifted to 0.025!
    assert abs(float(q_np[3, 1] + q_np[3, 2]) - fl) < 1.0e-5
    # Row 4 (Normal win): unchanged!
    assert np.allclose(q_np[4], p_np[4], atol=1.0e-7)
    # Row 5 (Opponent): unchanged!
    assert np.allclose(q_np[5], p_np[5], atol=1.0e-7)
    # Importance ratio p_old / q_beh strictly bounded by 1 / (1 - fl)!
    valid_m = np.arange(K)[None, :] < lcs[:, None]
    ratios = np.where(valid_m & (q_np > 1.0e-12), p_np / np.maximum(q_np, 1.0e-12), 1.0)
    assert float(np.max(ratios)) <= (1.0 / (1.0 - fl)) + 1.0e-5

    # Sampler returns legal indices and exact log p_old
    ch, old_lp = sample_gumbel_with_commit_floor_dense_bk(
        jax.random.key(42), logits_j, lcs_j, desc_j, tok_u16, fl, hero_mask=hero_mask
    )
    assert np.all((np.asarray(ch) >= 0) & (np.asarray(ch) < lcs))
    assert np.allclose(np.exp(np.asarray(old_lp)[:, :3]), p_np[:, :3], atol=1.0e-5)
