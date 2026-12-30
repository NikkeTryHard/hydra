from __future__ import annotations

try:
    from _bernoulli_ep_hook_common import (
        Any,
        _encode_lr_masks_u32,
        bernoulli_deviance_trust_region_ep,
        bfe,
        math,
        np,
        pytest,
        rt,
        sv8,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._bernoulli_ep_hook_common import (
        Any,
        _encode_lr_masks_u32,
        bernoulli_deviance_trust_region_ep,
        bfe,
        math,
        np,
        pytest,
        rt,
        sv8,
    )


def test_v8_search_engine_bernoulli_ep_phys_exec_and_b2_danger_forwarding() -> None:
    cfg_on = sv8.V8SearchConfig(
        cand_ckpt="c.pt",
        opp_ckpt="o.pt",
        k_worlds=8,
        safebayes_eta=0.25,
        bernoulli_ep_tau=2.0,
        bernoulli_ep_eta=0.70,
    )
    eng = sv8.V8SearchEngine(
        cfg=cfg_on,
        mext=object(),
        eval_pool=object(),
        sp=object(),
        root_actor_fn=lambda *_a, **_kw: {},
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(),
        wave_cap=16,
        u4_payoff=np.asarray([1.5, 0.5, -0.5, -1.5], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        assert eng._phys_exec is not None
    finally:
        eng.close()

    cfg_off = sv8.V8SearchConfig(
        cand_ckpt="c.pt",
        opp_ckpt="o.pt",
        k_worlds=8,
        safebayes_eta=0.25,
        bernoulli_ep_tau=0.0,
    )
    eng_off = sv8.V8SearchEngine(
        cfg=cfg_off,
        mext=object(),
        eval_pool=object(),
        sp=object(),
        root_actor_fn=lambda *_a, **_kw: {},
        portfolio_infer_params=(),
        portfolio_rollout_jits=(),
        pub_splits={},
        rollout_buckets=(),
        wave_cap=16,
        u4_payoff=np.asarray([1.5, 0.5, -0.5, -1.5], dtype=np.float32),
        sharding=None,
        b2_logit_bias=0.0,
        is_cpu=True,
    )
    try:
        assert eng_off._phys_exec is None
    finally:
        eng_off.close()


def test_bernoulli_ep_7d_tenpai_exact_riichi_decoupling_true_tilt_and_wiring() -> None:
    rng = np.random.default_rng(1147)
    g_sz, k_sz = 4, 64
    lw_in = rng.normal(loc=0.0, scale=0.75, size=(g_sz, k_sz)).astype(np.float64)
    wv = np.ones((g_sz, k_sz), dtype=np.uint8)
    wv[0, -3:] = 0
    lw_in[0, -1] = np.nan

    faces_pool = [0, 4, 13, 22, 31, 32, 33]
    lr_3 = np.zeros((g_sz, k_sz, 3), dtype=np.uint64)
    ten_3 = np.zeros((g_sz, k_sz, 3), dtype=bool)
    rii_3 = np.zeros((g_sz, k_sz, 3), dtype=bool)
    for g in range(g_sz):
        for k in range(k_sz):
            for opp in range(3):
                if g == 0 and opp == 0:
                    # Root 0 opp 0: Riichi opponent (bit 7=1 and is_tenpai=1 identically).
                    rii_3[g, k, opp] = True
                    ten_3[g, k, opp] = True
                elif g == 3:
                    # Root 3: all opponents Riichi -> clean no-op when non-discard.
                    rii_3[g, k, opp] = True
                    ten_3[g, k, opp] = True
                else:
                    p_t = 0.25 if opp == 0 else (0.45 if opp == 1 else 0.15)
                    ten_3[g, k, opp] = bool(rng.random() < p_t)
                mask = np.uint64(0)
                if ten_3[g, k, opp]:
                    for f in faces_pool:
                        if rng.random() < 0.28:
                            mask |= np.uint64(1) << np.uint64(f)
                lr_3[g, k, opp] = mask

    phys_u32 = _encode_lr_masks_u32(lr_3)
    phys_u32[..., 2] |= ten_3.astype(np.uint32) << np.uint32(4)
    phys_u32[..., 2] |= rii_3.astype(np.uint32) << np.uint32(7)

    lr_true_3 = np.zeros((g_sz, 3), dtype=np.uint64)
    lr_true_3[0, 1] = np.uint64(1) << np.uint64(4)
    lr_true_3[2, 0] = (np.uint64(1) << np.uint64(13)) | (np.uint64(1) << np.uint64(33))
    ten_true_3 = np.asarray(
        [
            [True, True, False],
            [True, False, True],
            [True, False, True],
            [True, True, True],
        ],
        dtype=bool,
    )
    rii_true_3 = np.asarray(
        [
            [True, False, False],
            [False, False, False],
            [False, False, False],
            [True, True, True],
        ],
        dtype=bool,
    )
    phys_true_u32 = _encode_lr_masks_u32(lr_true_3)
    phys_true_u32[..., 2] |= ten_true_3.astype(np.uint32) << np.uint32(4)
    phys_true_u32[..., 2] |= rii_true_3.astype(np.uint32) << np.uint32(7)

    b2_danger = np.full((g_sz, 3, 34), 0.03, dtype=np.float64)
    b2_danger[0, 1, 4] = 0.62
    b2_danger[0, 2, 33] = 0.48
    b2_danger[2, 0, 13] = 0.55
    b2_danger[2, 2, 32] = 0.35

    # Root 0: opp 0 Riichi (must be excluded even if q in (0,1)), opp 1=0.60, opp 2=0.35.
    # Root 1 (non-discard): opp 0=0.58 active, opp 1=5e-5 (<=1e-4 excluded), opp 2=1-5e-5 excluded.
    # Root 2 (full 7-D): 4 distinct discard faces + 3 active non-Riichi opponents!
    # Root 3 (non-discard, all Riichi): clean no-op!
    b2_ten_direct = np.asarray(
        [
            [0.85, 0.60, 0.35],
            [0.58, 5.0e-5, 1.0 - 5.0e-5],
            [0.48, 0.22, 0.67],
            [0.50, 0.50, 0.50],
        ],
        dtype=np.float64,
    )
    sl_faces = np.asarray(
        [
            [4, 31, 33, 4],
            [-1, -1, -1, -1],
            [0, 13, 32, 33],
            [-1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    temp = 1.25
    tau = 2.0
    eta_ess = 0.70

    # 1) include_tenpai=False is 100% bit-identical to 4-D Bernoulli-EP.
    lw_4d_a, tilt_4d_a = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        phys_true_u32=phys_true_u32,
    )
    lw_4d_b, tilt_4d_b = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        phys_true_u32=phys_true_u32,
        include_tenpai=False,
        b2_tenpai_h=b2_ten_direct,
    )
    assert np.array_equal(lw_4d_a, lw_4d_b)
    assert np.array_equal(tilt_4d_a, tilt_4d_b)

    # 2) Missing b2_tenpai_h raises when include_tenpai=True and tau > 0.
    with pytest.raises(ValueError, match="bernoulli_ep_include_tenpai=True requires calibrated"):
        rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            include_tenpai=True,
            b2_tenpai_h=None,
        )

    # 3) 7-D Bernoulli-EP matches bernoulli_deviance_trust_region_ep to < 1e-12 & exact true_tilt.
    tel_7d = sv8.V8SearchTelemetry()
    lw_7d, tilt_7d = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        telemetry=tel_7d,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_ten_direct,
    )
    assert tel_7d.bernoulli_ep_roots == 3  # roots 0, 1 (pure tenpai), 2 (7-D); root 3 is no-op!
    assert not np.array_equal(lw_7d, lw_4d_a)

    p_prior, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, temp)
    p_after, _, _ = rt._softmax_valid_p_norm_np(wv, lw_7d, 1.0)
    b2_any = 1.0 - np.prod(1.0 - np.clip(b2_danger, 0.0, 1.0), axis=1)
    lr_any = lr_3[..., 0] | lr_3[..., 1] | lr_3[..., 2]
    lr_true_any = lr_true_3[..., 0] | lr_true_3[..., 1] | lr_true_3[..., 2]

    # Root 3: clean no-op.
    assert np.allclose(p_after[3], p_prior[3], atol=1.0e-15, rtol=0.0)
    assert tilt_7d[3] == 0.0

    expected_specs = (
        (0, [4, 31, 33], [1, 2]),
        (1, [], [0]),
        (2, [0, 13, 32, 33], [0, 1, 2]),
    )
    for g, exp_faces, exp_opps in expected_specs:
        cols_phi: list[np.ndarray] = []
        cols_m: list[np.ndarray] = []
        cols_true: list[np.ndarray] = []
        if exp_faces:
            bits_u = np.left_shift(np.uint64(1), np.asarray(exp_faces, dtype=np.uint64))
            cols_phi.append(((lr_any[g, :, None] & bits_u[None, :]) != np.uint64(0)).astype(float))
            cols_m.append(b2_any[g, exp_faces])
            cols_true.append(((lr_true_any[g] & bits_u) != np.uint64(0)).astype(float))
        if exp_opps:
            cols_phi.append(ten_3[g][:, exp_opps].astype(float))
            cols_m.append(b2_ten_direct[g, exp_opps])
            cols_true.append(ten_true_3[g, exp_opps].astype(float))
        phi_ref = np.concatenate(cols_phi, axis=1)
        m_ref = np.concatenate(cols_m, axis=0)
        phi_t_ref = np.concatenate(cols_true, axis=0)
        ep_ref = bernoulli_deviance_trust_region_ep(
            p_prior[g], phi_ref, m_ref, tau=tau, eta_ess=eta_ess
        )
        assert np.max(np.abs(p_after[g] - ep_ref.p_tilde)) < 1.0e-12
        assert abs(tilt_7d[g] - float(phi_t_ref @ ep_ref.lam_eff)) < 1.0e-14
        assert np.all(lw_7d[g, ~valid[g]] == -np.inf)

    # 4) Constant tenpai=1 seat (even if bit 7 not set) is automatically decoupled cleanly.
    phys_no_bit7 = phys_u32.copy()
    phys_no_bit7[0, :, 0, 2] &= ~np.uint32(1 << 7)
    lw_nob7, tilt_nob7 = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_no_bit7,
        b2_danger,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_ten_direct,
    )
    assert np.allclose(lw_nob7[0, valid[0]], lw_7d[0, valid[0]], atol=1.0e-12, rtol=0.0)
    assert abs(tilt_nob7[0] - tilt_7d[0]) < 1.0e-12

    # 5) 3D b2_wait_probs decoding matches C++ compute_b2_cal_row (NWM sum & legacy biased BCE).
    b2_nwm_34 = np.repeat(b2_ten_direct[:, :, None] / 34.0, 34, axis=2)
    assert np.allclose(
        rt.compute_b2_tenpai_probs_np(b2_nwm_34, b2_is_nwm=True), b2_ten_direct, atol=1.0e-12
    )
    lw_nwm, tilt_nwm = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_nwm_34,
        b2_is_nwm=True,
    )
    assert np.allclose(lw_nwm[valid], lw_7d[valid], atol=1.0e-12, rtol=0.0)
    assert np.allclose(tilt_nwm, tilt_7d, atol=1.0e-12, rtol=0.0)

    bias_leg = -math.log(4.0)
    b2_leg_34 = rng.uniform(0.01, 0.25, size=(g_sz, 3, 34)).astype(np.float32)
    pc = np.clip(b2_leg_34.astype(np.float64), 1.0e-6, 1.0 - 1.0e-6)
    cal = 1.0 / (1.0 + np.exp(-(np.log(pc / (1.0 - pc)) + bias_leg)))
    exp_ten_leg = np.clip(1.0 - np.prod(1.0 - cal, axis=-1), 0.0, 1.0)
    assert np.allclose(
        rt.compute_b2_tenpai_probs_np(b2_leg_34, b2_logit_bias=bias_leg, b2_is_nwm=False),
        exp_ten_leg,
        atol=1.0e-14,
    )

    # 6) End-to-end sample_hard_worlds & _sample_diagnose_bank_chunk 7-D wiring.
    w_raw = np.zeros((g_sz, k_sz, 4, 37), dtype=np.uint8)
    tok_h = np.zeros((g_sz, 128, 112), dtype=np.uint16)
    sb_list = [f"r{i}".encode() for i in range(g_sz)]
    ll_raw = np.clip(np.where(np.isfinite(lw_in), lw_in, 0.0), -12.0, 12.0)

    class _FakeMext7D:
        def sample_conserved_worlds_b1_b2_batch(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "worlds_4x37": w_raw.copy(),
                "world_valid": wv.copy(),
                "log_lik_delta": ll_raw.copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(self, *_a: Any, **_kw: Any) -> np.ndarray:
            return phys_u32.copy()

    cfg_7d = sv8.V8SearchConfig(
        cand_ckpt="c.pt",
        opp_ckpt="o.pt",
        k_worlds=k_sz,
        bernoulli_ep_tau=tau,
        bernoulli_ep_eta=eta_ess,
        bernoulli_ep_include_tenpai=True,
    )
    tel_shw = sv8.V8SearchTelemetry()
    _, _, wt_shw = rt.sample_hard_worlds(
        cfg=cfg_7d,
        mext=_FakeMext7D(),
        sp=object(),
        telemetry=tel_shw,
        b2_logit_bias=bias_leg,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=b2_nwm_34.astype(np.float32),
        enc_h=None,
        seed_u64=777,
        b2_is_nwm=True,
        shortlist_tile_faces=sl_faces,
        b2_danger_h=b2_danger,
    )
    lw_shw_ref, tilt_shw_ref = rt.apply_bernoulli_ep_np(
        ll_raw,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=1.0,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_nwm_34.astype(np.float32),
        b2_logit_bias=0.0,
        b2_is_nwm=True,
    )
    p_shw = wt_shw / np.maximum(np.sum(wt_shw, axis=1, keepdims=True), 1.0e-300)
    p_shw_ref, _, _ = rt._softmax_valid_p_norm_np(wv, lw_shw_ref, 1.0)
    assert tel_shw.bernoulli_ep_roots == 3
    assert np.max(np.abs(p_shw - p_shw_ref)) < 1.0e-12

    class _FakeModNwm:
        infonce_jit = None
        infonce_params = None
        infonce_use_physics = False
        infonce_meta = None
        sharding = None

        def __init__(self) -> None:
            self.hero_meta = {"b2_mode": "norm_wait_mass"}

    res_diag_7d = bfe._sample_diagnose_bank_chunk(
        cfg=cfg_7d,
        mext=_FakeMext7D(),
        sp=object(),
        mod=_FakeModNwm(),
        b2_bias=bias_leg,
        sb_c=sb_list,
        tok_c=tok_h,
        b1_c=None,
        b2_c=b2_nwm_34.astype(np.float32),
        enc_c=None,
        sc_true_ic_c=None,
        seed_c=777,
        ctm=np.zeros((g_sz, 34), dtype=np.uint8),
        sl_faces=sl_faces,
        sb_sn=None,
        sb_mk=None,
        w_true_c=np.zeros((g_sz, 4, 37), dtype=np.uint8),
        phys_true_c=phys_true_u32,
        wtv_c=np.ones((g_sz,), dtype=np.uint8),
        u4=np.asarray([1.5, 0.5, -0.5, -1.5], dtype=np.float32),
        b2d_c=b2_danger,
    )
    assert np.array_equal(res_diag_7d["scores_bank"], lw_shw_ref)
    assert np.allclose(res_diag_7d["score_true"], tilt_shw_ref, atol=1.0e-14, rtol=0.0)

    # 7) _sample_worlds_semi_oracle_chunk raises cleanly when include_tenpai=True & b2_c=None.
    with pytest.raises(ValueError, match="bernoulli_ep_include_tenpai=True requires calibrated"):
        bfe._sample_worlds_semi_oracle_chunk(
            cfg=cfg_7d,
            mext=_FakeMext7D(),
            sp=object(),
            mod=_FakeModNwm(),
            b2_bias=bias_leg,
            sb_c=sb_list,
            tok_c=tok_h,
            b1_c=None,
            b2_c=None,
            enc_c=None,
            seed_c=777,
            ctm=np.zeros((g_sz, 34), dtype=np.uint8),
            sl_mask=np.zeros((g_sz, 34), dtype=np.uint8),
            sb_sn=None,
            sb_mk=None,
            w_true_c=np.zeros((g_sz, 4, 37), dtype=np.uint8),
            phys_true_c=phys_true_u32,
            wtv_c=np.ones((g_sz,), dtype=np.uint8),
            mode="tenpai_non_rii",
            shortlist_tile_faces=sl_faces,
            b2d_c=b2_danger,
        )
