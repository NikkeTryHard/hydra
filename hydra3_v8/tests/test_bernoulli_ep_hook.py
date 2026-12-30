"""Unit tests for opt-in 4-D / 7-D Bernoulli-Deviance Trust-Region EP integration."""

from __future__ import annotations

try:
    from _bernoulli_ep_hook_common import (
        Any,
        Path,
        _make_synthetic_batch,
        bernoulli_deviance_trust_region_ep,
        bfe,
        math,
        np,
        pytest,
        re,
        rt,
        sv8,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._bernoulli_ep_hook_common import (
        Any,
        Path,
        _make_synthetic_batch,
        bernoulli_deviance_trust_region_ep,
        bfe,
        math,
        np,
        pytest,
        re,
        rt,
        sv8,
    )


def test_bernoulli_ep_tau_zero_is_bit_exact_noop() -> None:
    lw_in, wv, phys_u32, phys_true_u32, _, sl_faces = _make_synthetic_batch()
    lw_f32 = lw_in.astype(np.float32)

    out = rt.apply_bernoulli_ep_np(lw_f32, wv, None, None, sl_faces, tau=0.0, eta_ess=0.70)
    assert out is lw_f32
    assert np.array_equal(out, lw_f32, equal_nan=True)

    out_pair, tilt = rt.apply_bernoulli_ep_np(
        lw_f32,
        wv,
        phys_u32,
        None,
        sl_faces,
        tau=0.0,
        eta_ess=0.70,
        phys_true_u32=phys_true_u32,
    )
    assert out_pair is lw_f32
    assert tilt.shape == (lw_f32.shape[0],)
    assert tilt.dtype == np.float64
    assert np.all(tilt == 0.0)


def test_bernoulli_ep_exact_match_trust_region_dedup_and_noop_roots() -> None:
    lw_in, wv, phys_u32, phys_true_u32, b2_danger, sl_faces = _make_synthetic_batch()
    temp = 1.35
    tau = 2.0
    eta_ess = 0.70
    tel = sv8.V8SearchTelemetry()

    lw_out, true_tilt = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        telemetry=tel,
        phys_true_u32=phys_true_u32,
    )
    assert lw_out.shape == lw_in.shape
    assert true_tilt.shape == (lw_in.shape[0],)

    p_prior, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, temp)
    p_after, _, _ = rt._softmax_valid_p_norm_np(wv, lw_out, 1.0)
    b2_any = 1.0 - np.prod(1.0 - np.clip(b2_danger, 0.0, 1.0), axis=1)

    w1 = phys_u32[..., 1].astype(np.uint64)
    lr_hi = ((phys_u32[..., 2] >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    lr_3 = w1 | (lr_hi << np.uint64(32))
    lr_any = lr_3[..., 0] | lr_3[..., 1] | lr_3[..., 2]

    pt_w1 = phys_true_u32[..., 1].astype(np.uint64)
    pt_hi = ((phys_true_u32[..., 2] >> np.uint32(2)) & np.uint32(3)).astype(np.uint64)
    pt_lr3 = pt_w1 | (pt_hi << np.uint64(32))
    lr_true_any = pt_lr3[..., 0] | pt_lr3[..., 1] | pt_lr3[..., 2]

    # Root 1 has all -1 shortlist slots (non-discard root): clean no-op.
    assert np.allclose(p_after[1], p_prior[1], atol=1.0e-15, rtol=0.0)
    assert true_tilt[1] == 0.0
    assert tel.bernoulli_ep_roots == 2

    # Roots 0 and 2 match bernoulli_deviance_trust_region_ep to < 1e-12.
    for g, expected_faces in ((0, [4, 31, 33]), (2, [13, 32, 0])):
        bits_u = np.left_shift(np.uint64(1), np.asarray(expected_faces, dtype=np.uint64))
        phi_g = ((lr_any[g, :, None] & bits_u[None, :]) != np.uint64(0)).astype(np.float64)
        ep_ref = bernoulli_deviance_trust_region_ep(
            p_prior[g], phi_g, b2_any[g, expected_faces], tau=tau, eta_ess=eta_ess
        )
        assert np.max(np.abs(p_after[g] - ep_ref.p_tilde)) < 1.0e-12
        exp_true_tilt = float(
            ((lr_true_any[g] & bits_u) != np.uint64(0)).astype(np.float64) @ ep_ref.lam_eff
        )
        assert abs(true_tilt[g] - exp_true_tilt) < 1.0e-14
        pos = p_after[g] > 0.0
        kl_g = float(np.sum(p_after[g, pos] * np.log(p_after[g, pos] / p_prior[g, pos])))
        assert kl_g <= eta_ess + 1.0e-11
        assert np.all(lw_out[g, ~valid[g]] == -np.inf)

    # Deduplication: [4, 31, 33, 4] matches [4, 31, 33, -1] bit-for-bit.
    sl_dedup = sl_faces.copy()
    sl_dedup[0] = np.asarray([4, 31, 33, -1], dtype=np.int32)
    lw_dedup, tilt_dedup = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_dedup,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        phys_true_u32=phys_true_u32,
    )
    assert np.array_equal(lw_out, lw_dedup)
    assert np.array_equal(true_tilt, tilt_dedup)

    # 2D union danger input [G, 34] matches 3D per-opp [G, 3, 34] input.
    lw_2d, tilt_2d = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_any,
        sl_faces,
        tau=tau,
        eta_ess=eta_ess,
        temp=temp,
        phys_true_u32=phys_true_u32,
    )
    assert np.array_equal(lw_out, lw_2d)
    assert np.array_equal(true_tilt, tilt_2d)

    # Strict trust region check with small eta_ess triggers trust_region_active.
    tel_tr = sv8.V8SearchTelemetry()
    lw_tr = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=5.0,
        eta_ess=0.05,
        temp=temp,
        telemetry=tel_tr,
    )
    p_tr, _, _ = rt._softmax_valid_p_norm_np(wv, lw_tr, 1.0)
    assert tel_tr.bernoulli_ep_tr_hits >= 1
    for g in (0, 2):
        pos = p_tr[g] > 0.0
        kl_g = float(np.sum(p_tr[g, pos] * np.log(p_tr[g, pos] / p_prior[g, pos])))
        assert kl_g <= 0.05 + 1.0e-11


def test_bernoulli_ep_missing_b2_danger_raises() -> None:
    lw_in, wv, phys_u32, _, _, sl_faces = _make_synthetic_batch()
    with pytest.raises(
        ValueError,
        match=re.escape(
            "bernoulli_ep_tau > 0.0 requires calibrated b2_danger_probs; "
            "refusing to substitute b2_wait_probs."
        ),
    ):
        rt.apply_bernoulli_ep_np(lw_in, wv, phys_u32, None, sl_faces, tau=2.0, eta_ess=0.70)


def test_bernoulli_ep_config_validation_cli_and_telemetry_gating(
    capsys: pytest.CaptureFixture[str],
) -> None:
    base = sv8.V8SearchConfig(cand_ckpt="c.pt", opp_ckpt="o.pt")
    assert base.bernoulli_ep_tau == 0.0
    assert base.bernoulli_ep_eta == 0.70
    assert base.bernoulli_ep_include_tenpai is False
    base.validate()

    sv8.V8SearchConfig(
        cand_ckpt="c.pt", opp_ckpt="o.pt", bernoulli_ep_tau=2.0, bernoulli_ep_eta=math.inf
    ).validate()
    sv8.V8SearchConfig(
        cand_ckpt="c.pt",
        opp_ckpt="o.pt",
        bernoulli_ep_tau=2.0,
        bernoulli_ep_eta=0.0,
        bernoulli_ep_include_tenpai=True,
    ).validate()

    for bad_kw in (
        {"bernoulli_ep_tau": -0.1},
        {"bernoulli_ep_tau": math.nan},
        {"bernoulli_ep_tau": math.inf},
        {"bernoulli_ep_eta": -0.01},
        {"bernoulli_ep_eta": math.nan},
        {"bernoulli_ep_eta": -math.inf},
    ):
        with pytest.raises(ValueError):
            sv8.V8SearchConfig(cand_ckpt="c.pt", opp_ckpt="o.pt", **bad_kw).validate()

    # Telemetry & summary gating: omitted when bernoulli_ep_roots == 0, emitted when > 0.
    tel_zero = sv8.V8SearchTelemetry()
    d_zero = tel_zero.to_dict()
    assert not any(k.startswith("bernoulli_ep_") for k in d_zero)
    summ_zero = rt.build_v8_summary_dict(
        {"games": 1},
        d_zero,
        base,
        vgrp_path=Path("vgrp.bin"),
        portfolio_paths=("c.pt",),
        infonce_use_physics=False,
        b2_bias=0.0,
    )
    assert summ_zero["search_bernoulli_ep_tau"] == 0.0
    assert summ_zero["search_bernoulli_ep_eta"] == 0.70
    assert summ_zero["search_bernoulli_ep_include_tenpai"] is False
    assert not any(k.startswith("bernoulli_ep_") for k in summ_zero["search_telemetry"])

    rt.print_tick_progress(1, 0.5, d_zero)
    rt.print_v8_summary(summ_zero)
    out_zero = capsys.readouterr().out
    assert "bep=" not in out_zero

    tel_on = sv8.V8SearchTelemetry(
        bernoulli_ep_roots=4,
        bernoulli_ep_kl_sum=1.2,
        bernoulli_ep_tr_hits=1,
        bernoulli_ep_ess_ratio_sum=3.2,
    )
    d_on = tel_on.to_dict()
    assert d_on["bernoulli_ep_roots"] == 4
    assert d_on["bernoulli_ep_tr_hits"] == 1
    assert abs(d_on["bernoulli_ep_kl_mean"] - 0.3) < 1.0e-12
    assert abs(d_on["bernoulli_ep_tr_hit_rate"] - 0.25) < 1.0e-12
    assert abs(d_on["bernoulli_ep_ess_ratio_mean"] - 0.8) < 1.0e-12

    rt.print_tick_progress(1, 0.5, d_on)
    rt.print_v8_summary(d_on)
    out_on = capsys.readouterr().out
    assert out_on.count("bep=4(kl=0.300,tr=25.0%,ess=0.800)") == 2

    # CLI parsers (search_v8_tpu, blind_fork_eval compare & diagnose-gap).
    ns_s = sv8.build_arg_parser().parse_args(
        [
            "--cand-ckpt",
            "c.pt",
            "--opp-ckpt",
            "o.pt",
            "--bernoulli-ep-tau",
            "2.0",
            "--bernoulli-ep-eta",
            "0.55",
            "--bernoulli-ep-include-tenpai",
        ]
    )
    assert ns_s.bernoulli_ep_tau == 2.0
    assert ns_s.bernoulli_ep_eta == 0.55
    assert ns_s.bernoulli_ep_include_tenpai is True

    ns_cmp = bfe.build_arg_parser().parse_args(
        [
            "compare",
            "--cand-ckpt",
            "c.pt",
            "--bank",
            "b.npz",
            "--bernoulli-ep-tau",
            "2.0",
            "--bernoulli-ep-eta",
            "0.70",
            "--bernoulli-ep-include-tenpai",
        ]
    )
    assert ns_cmp.bernoulli_ep_tau == 2.0
    assert ns_cmp.bernoulli_ep_eta == 0.70
    assert ns_cmp.bernoulli_ep_include_tenpai is True

    ns_gap = bfe.build_arg_parser().parse_args(
        [
            "diagnose-gap",
            "--cand-ckpt",
            "c.pt",
            "--bank",
            "b.npz",
            "--bernoulli-ep-tau",
            "1.5",
            "--bernoulli-ep-eta",
            "0.80",
            "--bernoulli-ep-include-tenpai",
        ]
    )
    assert ns_gap.bernoulli_ep_tau == 1.5
    assert ns_gap.bernoulli_ep_eta == 0.80
    assert ns_gap.bernoulli_ep_include_tenpai is True

    # Blind-Fork JSON override key validation.
    bfe._validate_cfg_override_keys(
        {
            "bernoulli_ep_tau": 2.0,
            "bernoulli_ep_eta": 0.70,
            "bernoulli_ep_include_tenpai": True,
        }
    )


def test_sample_hard_worlds_and_diagnose_bank_chunk_bernoulli_ep_wiring() -> None:
    lw_in, wv, phys_u32, phys_true_u32, b2_danger, sl_faces = _make_synthetic_batch(seed=202)
    g_sz, k_sz = lw_in.shape
    w_raw = np.zeros((g_sz, k_sz, 4, 37), dtype=np.uint8)
    tok_h = np.zeros((g_sz, 128, 112), dtype=np.uint16)
    sb_list = [b"r0", b"r1", b"r2"]
    ll_raw = np.clip(np.where(np.isfinite(lw_in), lw_in, 0.0), -12.0, 12.0)

    class _FakeMext:
        def __init__(self) -> None:
            self.phys_calls = 0

        def sample_conserved_worlds_b1_b2_batch(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            return {
                "worlds_4x37": w_raw.copy(),
                "world_valid": wv.copy(),
                "log_lik_delta": ll_raw.copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(self, *_a: Any, **_kw: Any) -> np.ndarray:
            self.phys_calls += 1
            return phys_u32.copy()

    # 1) sample_hard_worlds with tau=0.0: 0 physics calls and ignores b2_danger_h=None.
    mext_off = _FakeMext()
    cfg_off = sv8.V8SearchConfig(cand_ckpt="c.pt", opp_ckpt="o.pt", k_worlds=k_sz)
    tel_off = sv8.V8SearchTelemetry()
    _, _, wt_off = rt.sample_hard_worlds(
        cfg=cfg_off,
        mext=mext_off,
        sp=object(),
        telemetry=tel_off,
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=123,
        shortlist_tile_faces=sl_faces,
        b2_danger_h=None,
    )
    assert mext_off.phys_calls == 0
    assert tel_off.bernoulli_ep_roots == 0

    # 2) sample_hard_worlds with tau=2.0: triggers physics and tilts weights identically to hook.
    mext_on = _FakeMext()
    cfg_on = sv8.V8SearchConfig(
        cand_ckpt="c.pt",
        opp_ckpt="o.pt",
        k_worlds=k_sz,
        bernoulli_ep_tau=2.0,
        bernoulli_ep_eta=0.70,
    )
    tel_on = sv8.V8SearchTelemetry()
    _, _, wt_on = rt.sample_hard_worlds(
        cfg=cfg_on,
        mext=mext_on,
        sp=object(),
        telemetry=tel_on,
        b2_logit_bias=0.0,
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=123,
        shortlist_tile_faces=sl_faces,
        b2_danger_h=b2_danger,
    )
    assert mext_on.phys_calls == 1
    assert tel_on.bernoulli_ep_roots == 2
    p_on = wt_on / np.maximum(np.sum(wt_on, axis=1, keepdims=True), 1.0e-300)
    lw_ref = rt.apply_bernoulli_ep_np(
        ll_raw, wv, phys_u32, b2_danger, sl_faces, tau=2.0, eta_ess=0.70, temp=1.0
    )
    p_ref, _, _ = rt._softmax_valid_p_norm_np(wv, lw_ref, 1.0)
    assert np.max(np.abs(p_on - p_ref)) < 1.0e-12
    assert not np.allclose(wt_on[0], wt_off[0])

    # 3) _sample_diagnose_bank_chunk tilts both scores_bank and score_true symmetrically.
    class _FakeMod:
        infonce_jit = None
        infonce_params = None
        infonce_use_physics = False
        infonce_meta = None
        hero_meta = None
        sharding = None

    mext_diag = _FakeMext()
    res_diag = bfe._sample_diagnose_bank_chunk(
        cfg=cfg_on,
        mext=mext_diag,
        sp=object(),
        mod=_FakeMod(),
        b2_bias=0.0,
        sb_c=sb_list,
        tok_c=tok_h,
        b1_c=None,
        b2_c=None,
        enc_c=None,
        sc_true_ic_c=None,
        seed_c=123,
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
    lw_exp, tilt_exp = rt.apply_bernoulli_ep_np(
        ll_raw,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=2.0,
        eta_ess=0.70,
        temp=1.0,
        phys_true_u32=phys_true_u32,
    )
    assert np.array_equal(res_diag["scores_bank"], lw_exp)
    assert np.allclose(res_diag["score_true"], tilt_exp, atol=1.0e-14, rtol=0.0)

    # 4) _sample_worlds_semi_oracle_chunk fails fast if b2d_c is None when tau > 0.0.
    with pytest.raises(
        ValueError,
        match=re.escape(
            "bernoulli_ep_tau > 0.0 requires calibrated b2_danger_probs; "
            "refusing to substitute b2_wait_probs."
        ),
    ):
        bfe._sample_worlds_semi_oracle_chunk(
            cfg=cfg_on,
            mext=_FakeMext(),
            sp=object(),
            mod=_FakeMod(),
            b2_bias=0.0,
            sb_c=sb_list,
            tok_c=tok_h,
            b1_c=None,
            b2_c=None,
            enc_c=None,
            seed_c=123,
            ctm=np.zeros((g_sz, 34), dtype=np.uint8),
            sl_mask=np.zeros((g_sz, 34), dtype=np.uint8),
            sb_sn=None,
            sb_mk=None,
            w_true_c=np.zeros((g_sz, 4, 37), dtype=np.uint8),
            phys_true_c=phys_true_u32,
            wtv_c=np.ones((g_sz,), dtype=np.uint8),
            mode="all_opp_ron",
            shortlist_tile_faces=sl_faces,
            b2d_c=None,
        )

    # 5) sample_hard_worlds InfoNCE path with infonce_temp != 1.0 sets resamp_temp=1.0 after EP.
    mext_ic = _FakeMext()
    cfg_ic = sv8.V8SearchConfig(
        cand_ckpt="c.pt",
        opp_ckpt="o.pt",
        k_worlds=16,
        k_prop=k_sz,
        infonce_temp=1.4,
        bernoulli_ep_tau=2.0,
        bernoulli_ep_eta=0.70,
    )
    tel_ic = sv8.V8SearchTelemetry()
    sc_ic_f32 = ll_raw.astype(np.float32)
    w_ic, wv_ic, wt_ic = rt.sample_hard_worlds(
        cfg=cfg_ic,
        mext=mext_ic,
        sp=object(),
        telemetry=tel_ic,
        b2_logit_bias=0.0,
        infonce_score_fn=lambda _p, _e, _w, _ph=None: sc_ic_f32,
        infonce_params={"p": 1},
        infonce_use_physics=False,
        sharding=None,
        sb_list=sb_list,
        tok_h=tok_h,
        b1_h=None,
        b2_h=None,
        enc_h=np.zeros((g_sz, 4), dtype=np.float32),
        seed_u64=123,
        shortlist_tile_faces=sl_faces,
        b2_danger_h=b2_danger,
        precomputed_sc_ic=sc_ic_f32,
    )
    assert mext_ic.phys_calls == 1
    assert tel_ic.bernoulli_ep_roots == 2
    assert w_ic.shape == (g_sz, 16, 4, 37)
    assert wv_ic.shape == (g_sz, 16)
    assert wt_ic.shape == (g_sz, 16)
