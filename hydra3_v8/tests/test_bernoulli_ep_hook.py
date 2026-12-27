"""Unit tests for opt-in 4-D / 7-D Bernoulli-Deviance Trust-Region EP integration."""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8 import _runtime as rt  # noqa: E402
from hydra3_v8 import blind_fork_eval as bfe  # noqa: E402
from hydra3_v8 import search_v8_tpu as sv8  # noqa: E402
from hydra3_v8.diag_s7_replica_and_dr import bernoulli_deviance_trust_region_ep  # noqa: E402


def _encode_lr_masks_u32(lr_3_u64: np.ndarray) -> np.ndarray:
    """Encode `[..., 3]` uint64 legal-ron bitmasks into `[..., 3, 4]` uint32 physics words."""
    lr = np.asarray(lr_3_u64, dtype=np.uint64)
    phys = np.zeros((*lr.shape, 4), dtype=np.uint32)
    phys[..., 1] = (lr & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    lr_hi = ((lr >> np.uint64(32)) & np.uint64(3)).astype(np.uint32)
    phys[..., 2] = lr_hi << np.uint32(2)
    return phys


def _make_synthetic_batch(
    seed: int = 110,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    g_sz, k_sz = 3, 48
    lw_in = rng.normal(loc=0.0, scale=0.8, size=(g_sz, k_sz)).astype(np.float64)
    wv = np.ones((g_sz, k_sz), dtype=np.uint8)
    wv[0, -4:] = 0
    lw_in[0, -2:] = np.nan
    wv[2, -2:] = 0

    faces_pool = [0, 4, 13, 31, 32, 33]
    lr_3 = np.zeros((g_sz, k_sz, 3), dtype=np.uint64)
    for g in range(g_sz):
        for k in range(k_sz):
            for opp in range(3):
                mask = np.uint64(0)
                for f in faces_pool:
                    p_hit = 0.20 if (g == 0 and f in (4, 33)) else 0.12
                    if rng.random() < p_hit:
                        mask |= np.uint64(1) << np.uint64(f)
                lr_3[g, k, opp] = mask
    phys_u32 = _encode_lr_masks_u32(lr_3)

    lr_true_3 = np.zeros((g_sz, 3), dtype=np.uint64)
    lr_true_3[0, 1] = (np.uint64(1) << np.uint64(4)) | (np.uint64(1) << np.uint64(33))
    lr_true_3[1, 0] = np.uint64(1) << np.uint64(32)
    lr_true_3[2, 2] = np.uint64(1) << np.uint64(13)
    phys_true_u32 = _encode_lr_masks_u32(lr_true_3)

    b2_danger = np.full((g_sz, 3, 34), 0.02, dtype=np.float64)
    b2_danger[0, 0, 4] = 0.72
    b2_danger[0, 1, 33] = 0.65
    b2_danger[0, 2, 31] = 0.01
    b2_danger[2, 0, 13] = 0.40
    b2_danger[2, 2, 32] = 0.05

    sl_faces = np.asarray(
        [
            [4, 31, 33, 4],
            [-1, -1, -1, -1],
            [13, 32, -1, 0],
        ],
        dtype=np.int32,
    )
    return lw_in, wv, phys_u32, phys_true_u32, b2_danger, sl_faces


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


def _make_mixed_4d_7d_parity_batch(
    g_sz: int = 32,
    k_sz: int = 96,
    seed: int = 12307,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Construct mixed 4-D / 7-D batch covering active TR, zero-active roots, and invalid worlds."""
    rng = np.random.default_rng(seed)
    lw_in = rng.normal(loc=0.0, scale=0.85, size=(g_sz, k_sz)).astype(np.float64)
    wv = np.ones((g_sz, k_sz), dtype=np.uint8)

    # Root 0: invalid worlds + NaN in lw_in; Root 3: all-invalid zero-mass root.
    wv[0, -7:] = 0
    lw_in[0, -3:] = np.nan
    wv[3, :] = 0
    lw_in[3, :] = -np.inf
    for g in range(6, g_sz, 5):
        wv[g, -4:] = 0
        lw_in[g, -2:] = np.nan

    faces_pool = [0, 4, 8, 13, 18, 22, 31, 32, 33]
    lr_3 = np.zeros((g_sz, k_sz, 3), dtype=np.uint64)
    ten_3 = np.zeros((g_sz, k_sz, 3), dtype=bool)
    rii_3 = np.zeros((g_sz, k_sz, 3), dtype=bool)
    for g in range(g_sz):
        for opp in range(3):
            is_rii = (g == 1) or (g % 7 == 0 and opp == 0)
            if is_rii:
                rii_3[g, :, opp] = True
                ten_3[g, :, opp] = True
            else:
                p_t = 0.18 + 0.15 * opp
                ten_3[g, :, opp] = rng.random(k_sz) < p_t
            for k in range(k_sz):
                if ten_3[g, k, opp]:
                    mask = np.uint64(0)
                    for f in faces_pool:
                        if rng.random() < 0.24:
                            mask |= np.uint64(1) << np.uint64(f)
                    lr_3[g, k, opp] = mask

    phys_u32 = _encode_lr_masks_u32(lr_3)
    phys_u32[..., 2] |= ten_3.astype(np.uint32) << np.uint32(4)
    phys_u32[..., 2] |= rii_3.astype(np.uint32) << np.uint32(7)

    lr_true_3 = np.zeros((g_sz, 3), dtype=np.uint64)
    ten_true_3 = np.zeros((g_sz, 3), dtype=bool)
    rii_true_3 = np.zeros((g_sz, 3), dtype=bool)
    for g in range(g_sz):
        for opp in range(3):
            is_rii = (g == 1) or (g % 7 == 0 and opp == 0)
            rii_true_3[g, opp] = is_rii
            ten_true_3[g, opp] = True if is_rii else bool(rng.random() < 0.45)
            if ten_true_3[g, opp]:
                mask = np.uint64(0)
                for f in faces_pool:
                    if rng.random() < 0.30:
                        mask |= np.uint64(1) << np.uint64(f)
                lr_true_3[g, opp] = mask
    phys_true_u32 = _encode_lr_masks_u32(lr_true_3)
    phys_true_u32[..., 2] |= ten_true_3.astype(np.uint32) << np.uint32(4)
    phys_true_u32[..., 2] |= rii_true_3.astype(np.uint32) << np.uint32(7)

    b2_danger = rng.uniform(0.01, 0.22, size=(g_sz, 3, 34)).astype(np.float64)
    for g in range(0, g_sz, 2):
        b2_danger[g, 0, 4] = 0.78
        b2_danger[g, 1, 33] = 0.68

    b2_ten = rng.uniform(0.15, 0.80, size=(g_sz, 3)).astype(np.float64)
    # Root 2: non-discard root with extreme tenpai probs (excluded -> zero-active).
    b2_ten[2] = np.asarray([5.0e-5, 1.0 - 5.0e-5, 0.0], dtype=np.float64)

    sl_faces = np.full((g_sz, 4), -1, dtype=np.int32)
    for g in range(g_sz):
        if g in (1, 2):
            # Root 1 (all Riichi) & Root 2 (extreme b2_ten): zero-active in both 4-D & 7-D.
            continue
        if g % 4 == 0:
            # Duplicate face entry to verify deduplication parity.
            sl_faces[g] = np.asarray([4, 31, 33, 4], dtype=np.int32)
        elif g % 4 == 1:
            # Pure non-discard root (0 Ron faces, up to 3 tenpai in 7-D; zero-active in 4-D).
            continue
        elif g % 4 == 2:
            sl_faces[g] = np.asarray([0, 13, 32, 33], dtype=np.int32)
        else:
            sl_faces[g] = np.asarray([8, 18, -1, 22], dtype=np.int32)

    return lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces


def test_bernoulli_ep_cpp_fast_path_dispatch_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify apply_bernoulli_ep_np C++ packing, force_python, and fallback without C++ build."""
    lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces = (
        _make_mixed_4d_7d_parity_batch(g_sz=8, k_sz=48, seed=12301)
    )
    calls: list[dict[str, Any]] = []

    def _stub_bernoulli_ep_batch(
        p_prior_f64: np.ndarray,
        phi_u8_or_f64: np.ndarray,
        q_target_f64: np.ndarray,
        m_per_root_i32: np.ndarray,
        tau_scalar: float,
        eta_ess: float,
        max_iter: int = 40,
        tol: float = 1.0e-12,
        num_threads: int = 0,
    ) -> dict[str, np.ndarray]:
        assert p_prior_f64.flags.c_contiguous and p_prior_f64.dtype == np.float64
        assert phi_u8_or_f64.flags.c_contiguous and phi_u8_or_f64.dtype == np.uint8
        assert q_target_f64.flags.c_contiguous and q_target_f64.dtype == np.float64
        assert m_per_root_i32.flags.c_contiguous and m_per_root_i32.dtype == np.int32
        g_act, m_stride, k_sz = phi_u8_or_f64.shape
        assert p_prior_f64.shape == (g_act, k_sz)
        assert q_target_f64.shape == (g_act, m_stride)
        assert m_per_root_i32.shape == (g_act,)
        calls.append(
            {
                "g_act": g_act,
                "m_stride": m_stride,
                "k_sz": k_sz,
                "tau": tau_scalar,
                "eta": eta_ess,
                "max_iter": max_iter,
                "tol": tol,
                "num_threads": num_threads,
            }
        )
        delta_lw = np.zeros((g_act, k_sz), dtype=np.float64)
        lam_eff = np.zeros((g_act, m_stride), dtype=np.float64)
        kl_div = np.zeros((g_act,), dtype=np.float64)
        ess_ratio = np.zeros((g_act,), dtype=np.float64)
        tr_active = np.zeros((g_act,), dtype=np.uint8)
        converged = np.ones((g_act,), dtype=np.uint8)
        for i in range(g_act):
            mi = int(m_per_root_i32[i])
            phi_km = phi_u8_or_f64[i, :mi, :].T.astype(np.float64)
            ep = bernoulli_deviance_trust_region_ep(
                p_prior_f64[i],
                phi_km,
                q_target_f64[i, :mi],
                tau=tau_scalar,
                eta_ess=eta_ess,
                max_iter=max_iter,
                tol=tol,
            )
            delta_lw[i] = phi_km @ ep.lam_eff
            lam_eff[i, :mi] = ep.lam_eff
            kl_div[i] = ep.kl_div
            ess_ratio[i] = ep.ess_ratio
            tr_active[i] = np.uint8(1 if ep.trust_region_active else 0)
            converged[i] = np.uint8(1 if ep.converged else 0)
        return {
            "delta_lw_f64": delta_lw,
            "lam_eff_f64": lam_eff,
            "kl_div_f64": kl_div,
            "ess_ratio_f64": ess_ratio,
            "tr_active_u8": tr_active,
            "converged_u8": converged,
        }

    monkeypatch.setitem(
        sys.modules,
        "_mahcu_tpu_ext",
        SimpleNamespace(bernoulli_ep_batch=_stub_bernoulli_ep_batch),
    )

    for inc_ten, tau, eta_ess in ((False, 3.0, 0.12), (True, 3.5, 0.10)):
        calls.clear()
        tel_fast = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_fast, tilt_fast = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.2,
            telemetry=tel_fast,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
        )
        assert len(calls) == 1
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.2,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )
        assert len(calls) == 1
        _, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, 1.2)
        assert np.all(lw_fast[~valid] == -np.inf)
        assert np.max(np.abs(lw_fast[valid] - lw_py[valid])) <= 1.0e-13
        assert np.max(np.abs(tilt_fast - tilt_py)) <= 1.0e-13
        assert tel_fast.bernoulli_ep_roots == tel_py.bernoulli_ep_roots
        assert tel_fast.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_fast.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) <= 1.0e-13
        assert (
            abs(tel_fast.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) <= 1.0e-13
        )

    # Fallback when m_max > 8 (exceeds C++ kMaxConstraints=8): must stay in Python.
    calls.clear()
    sl_wide = np.broadcast_to(np.arange(9, dtype=np.int32)[None, :], (8, 9)).copy()
    lw_w_auto = rt.apply_bernoulli_ep_np(
        lw_in, wv, phys_u32, b2_danger, sl_wide, tau=2.0, eta_ess=0.70
    )
    lw_w_py = rt.apply_bernoulli_ep_np(
        lw_in, wv, phys_u32, b2_danger, sl_wide, tau=2.0, eta_ess=0.70, force_python=True
    )
    assert len(calls) == 0
    assert np.array_equal(lw_w_auto, lw_w_py)

    # Fallback when an older _mahcu_tpu_ext module lacks bernoulli_ep_batch.
    monkeypatch.setitem(sys.modules, "_mahcu_tpu_ext", SimpleNamespace())
    lw_old, tilt_old = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=2.0,
        eta_ess=0.70,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_ten,
    )
    lw_ref, tilt_ref = rt.apply_bernoulli_ep_np(
        lw_in,
        wv,
        phys_u32,
        b2_danger,
        sl_faces,
        tau=2.0,
        eta_ess=0.70,
        phys_true_u32=phys_true_u32,
        include_tenpai=True,
        b2_tenpai_h=b2_ten,
        force_python=True,
    )
    assert np.array_equal(lw_old, lw_ref)
    assert np.array_equal(tilt_old, tilt_ref)


def test_bernoulli_ep_cpp_vs_python_parity() -> None:
    """Compare C++ _mahcu_tpu_ext.bernoulli_ep_batch fast-path vs force_python=True (<= 1e-11)."""
    cpp_fn = rt._get_cpp_bernoulli_ep_batch()
    if cpp_fn is None:
        pytest.skip("_mahcu_tpu_ext.bernoulli_ep_batch not available in current build")

    lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces = (
        _make_mixed_4d_7d_parity_batch(g_sz=32, k_sz=96, seed=12307)
    )
    temp = 1.15
    _, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, temp)

    # Test mixed 4-D & 7-D across unconstrained, active trust-region, eta=0, and eta=+inf.
    cases = (
        (False, 2.0, 0.70),
        (False, 4.5, 0.06),
        (True, 2.0, 0.70),
        (True, 4.5, 0.08),
        (True, 2.5, 0.0),
        (True, 2.5, math.inf),
    )
    saw_tr_hit = False
    for inc_ten, tau, eta_ess in cases:
        tel_cpp = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_cpp, tilt_cpp = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=temp,
            telemetry=tel_cpp,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=False,
        )
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_danger,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=temp,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )

        assert np.all(lw_cpp[~valid] == -np.inf)
        assert np.all(lw_py[~valid] == -np.inf)
        assert float(np.max(np.abs(lw_cpp[valid] - lw_py[valid]))) <= 1.0e-11
        assert float(np.max(np.abs(tilt_cpp - tilt_py))) <= 1.0e-11
        # Zero-active roots (1, 2, 3) must remain exact no-ops.
        for g_zero in (1, 2, 3):
            assert tilt_cpp[g_zero] == 0.0
            assert tilt_py[g_zero] == 0.0
        assert tel_cpp.bernoulli_ep_roots == tel_py.bernoulli_ep_roots
        assert tel_cpp.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_cpp.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) <= 1.0e-11
        assert (
            abs(tel_cpp.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) <= 1.0e-11
        )
        if tel_cpp.bernoulli_ep_tr_hits > 0:
            saw_tr_hit = True
    assert saw_tr_hit

    # Direct C++ entrypoint check: uint8 vs float64 phi & 1T vs 4T determinism.
    p_prior, _, _ = rt._softmax_valid_p_norm_np(wv, lw_in, temp)
    rng = np.random.default_rng(12399)
    g_d, m_d, k_d = 24, 7, 96
    phi_u8 = (rng.random((g_d, m_d, k_d)) < 0.25).astype(np.uint8)
    phi_f64 = phi_u8.astype(np.float64)
    q_d = rng.uniform(0.05, 0.85, size=(g_d, m_d)).astype(np.float64)
    m_d_arr = np.asarray([0, 1, 4, 7] * (g_d // 4), dtype=np.int32)
    p_d = np.ascontiguousarray(p_prior[:g_d], dtype=np.float64)
    p_d[3] = np.full((k_d,), 1.0 / float(k_d), dtype=np.float64)

    out_u8_1t = cpp_fn(p_d, phi_u8, q_d, m_d_arr, 3.0, 0.15, 40, 1.0e-12, 1)
    out_u8_4t = cpp_fn(p_d, phi_u8, q_d, m_d_arr, 3.0, 0.15, 40, 1.0e-12, 4)
    out_f64_4t = cpp_fn(p_d, phi_f64, q_d, m_d_arr, 3.0, 0.15, 40, 1.0e-12, 4)
    for key in (
        "delta_lw_f64",
        "lam_eff_f64",
        "kl_div_f64",
        "ess_ratio_f64",
        "tr_active_u8",
        "converged_u8",
    ):
        assert np.array_equal(out_u8_1t[key], out_u8_4t[key])
        assert np.max(np.abs(out_u8_4t[key].astype(float) - out_f64_4t[key].astype(float))) <= 1e-12
    assert bool(np.all(out_u8_4t["converged_u8"] == 1))
    assert np.all(out_u8_4t["delta_lw_f64"][m_d_arr == 0] == 0.0)
    assert np.all(out_u8_4t["lam_eff_f64"][m_d_arr == 0] == 0.0)


def test_bernoulli_ep_genbutsu_boundary_cpp_vs_python_parity() -> None:
    """Genbutsu/boundary b2_danger in {0.0, 1.0} & steep targets match C++ vs Python (max_iter=40)."""
    if rt._get_cpp_bernoulli_ep_batch() is None:
        pytest.skip("_mahcu_tpu_ext.bernoulli_ep_batch not available in current build")

    lw_in, wv, phys_u32, phys_true_u32, b2_danger, b2_ten, sl_faces = (
        _make_mixed_4d_7d_parity_batch(g_sz=20, k_sz=96, seed=12345)
    )
    _, _, valid = rt._softmax_valid_p_norm_np(wv, lw_in, 1.0)

    # 1) Exact genbutsu (0.0) & certain-ron (1.0) at tau=1.0 plus steep interior targets: < 1e-9.
    b2_b01 = b2_danger.copy()
    b2_steep = b2_danger.copy()
    for g in range(20):
        b2_b01[g, :, 4] = 0.0
        b2_b01[g, :, 31] = 1.0 if (g % 2 == 0) else 0.0
        b2_steep[g, :, 4] = 1.0e-4
        b2_steep[g, :, 31] = 0.999 if (g % 2 == 0) else 1.0e-4
        b2_steep[g, :, 33] = 0.995 if (g % 3 == 0) else 5.0e-4
        b2_steep[g, :, 13] = 1.0e-4
        b2_steep[g, :, 32] = 0.999

    for b2_case, inc_ten, tau, eta_ess in (
        (b2_b01, False, 1.0, 0.70),
        (b2_b01, True, 1.0, 0.50),
        (b2_b01, True, 1.0, math.inf),
        (b2_steep, False, 2.0, 0.70),
        (b2_steep, True, 3.0, 0.50),
    ):
        tel_cpp = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_cpp, tilt_cpp = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_case,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_cpp,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=False,
        )
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_case,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )
        p_cpp, _, _ = rt._softmax_valid_p_norm_np(wv, lw_cpp, 1.0)
        p_py, _, _ = rt._softmax_valid_p_norm_np(wv, lw_py, 1.0)
        assert np.all(lw_cpp[~valid] == -np.inf)
        assert np.all(lw_py[~valid] == -np.inf)
        assert float(np.max(np.abs(p_cpp - p_py))) < 1.0e-9
        assert float(np.max(np.abs(lw_cpp[valid] - lw_py[valid]))) < 1.0e-9
        assert float(np.max(np.abs(tilt_cpp - tilt_py))) < 1.0e-9
        assert tel_cpp.bernoulli_ep_roots == tel_py.bernoulli_ep_roots
        assert tel_cpp.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_cpp.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) < 1.0e-9
        assert abs(tel_cpp.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) < 1.0e-9

    # 2) Extreme conflicting {0.0, 1.0} boundaries at tau=2.0..3.0 (previously drifted > 5.0 at
    # max_iter=12; with max_iter=40 posterior probs/KL/ESS match < 1e-9 and logits < 1e-6).
    b2_extreme = b2_danger.copy()
    for g in range(20):
        b2_extreme[g, :, 4] = 0.0
        b2_extreme[g, :, 31] = 1.0 if (g % 2 == 0) else 0.0
        b2_extreme[g, :, 33] = 0.999 if (g % 3 == 0) else 0.0
        b2_extreme[g, :, 13] = 0.0
        b2_extreme[g, :, 32] = 1.0
        b2_extreme[g, :, 0] = 1.0e-4
    for inc_ten, tau, eta_ess in ((False, 2.5, 0.70), (True, 3.0, 0.50)):
        tel_cpp = sv8.V8SearchTelemetry()
        tel_py = sv8.V8SearchTelemetry()
        lw_cpp, tilt_cpp = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_extreme,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_cpp,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=False,
        )
        lw_py, tilt_py = rt.apply_bernoulli_ep_np(
            lw_in,
            wv,
            phys_u32,
            b2_extreme,
            sl_faces,
            tau=tau,
            eta_ess=eta_ess,
            temp=1.0,
            telemetry=tel_py,
            phys_true_u32=phys_true_u32,
            include_tenpai=inc_ten,
            b2_tenpai_h=b2_ten if inc_ten else None,
            force_python=True,
        )
        p_cpp, _, _ = rt._softmax_valid_p_norm_np(wv, lw_cpp, 1.0)
        p_py, _, _ = rt._softmax_valid_p_norm_np(wv, lw_py, 1.0)
        assert float(np.max(np.abs(p_cpp - p_py))) < 1.0e-9
        assert float(np.max(np.abs(lw_cpp[valid] - lw_py[valid]))) < 1.0e-6
        assert float(np.max(np.abs(tilt_cpp - tilt_py))) < 1.0e-6
        assert tel_cpp.bernoulli_ep_tr_hits == tel_py.bernoulli_ep_tr_hits
        assert abs(tel_cpp.bernoulli_ep_kl_sum - tel_py.bernoulli_ep_kl_sum) < 1.0e-9
        assert abs(tel_cpp.bernoulli_ep_ess_ratio_sum - tel_py.bernoulli_ep_ess_ratio_sum) < 1.0e-9


def test_get_cpp_bernoulli_ep_batch_none_teardown_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Setting sys.modules['_mahcu_tpu_ext']=None must not poison future lazy imports."""
    baseline_fn = rt._get_cpp_bernoulli_ep_batch()

    # 1) Cold-state block via sys.modules[name]=None -> teardown -> lazy import recovers cleanly
    # (mocking importlib.import_module avoids re-running nanobind PyInit on an already-loaded .so).
    import_calls = 0

    def _fake_fn(*_a: Any, **_kw: Any) -> dict[str, np.ndarray]:
        return {}

    fake_mod = SimpleNamespace(bernoulli_ep_batch=_fake_fn)
    real_import_module = rt.importlib.import_module

    with monkeypatch.context() as mp_cold:

        def _fake_import_ok(name: str, package: str | None = None) -> Any:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                mp_cold.setitem(sys.modules, name, fake_mod)
                return fake_mod
            return real_import_module(name, package)

        mp_cold.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_cold.setattr(rt, "_CPP_BEP_TRIED_IMPORT", False)
        mp_cold.setattr(rt.importlib, "import_module", _fake_import_ok)

        path_before = list(sys.path)
        with monkeypatch.context() as mp_block:
            mp_block.setitem(sys.modules, "_mahcu_tpu_ext", None)
            assert rt._get_cpp_bernoulli_ep_batch() is None
            assert rt._CPP_BEP_TRIED_IMPORT is False
            assert import_calls == 0
            assert sys.path == path_before

        # Teardown deletes None from sys.modules; lazy import must recover cleanly.
        assert rt._get_cpp_bernoulli_ep_batch() is _fake_fn
        assert import_calls == 1
        assert rt._CPP_BEP_TRIED_IMPORT is False

        # Second call hits sys.modules fast-path without re-importing.
        assert rt._get_cpp_bernoulli_ep_batch() is _fake_fn
        assert import_calls == 1

    # 2) Genuine ImportError caches _CPP_BEP_TRIED_IMPORT=True so repeat calls do not retry.
    fail_calls = 0

    def _fake_import_err(name: str, package: str | None = None) -> Any:
        nonlocal fail_calls
        if name == "_mahcu_tpu_ext":
            fail_calls += 1
            raise ImportError("simulated missing _mahcu_tpu_ext")
        return real_import_module(name, package)

    with monkeypatch.context() as mp_err:
        mp_err.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_err.setattr(rt, "_CPP_BEP_TRIED_IMPORT", False)
        mp_err.setattr(rt.importlib, "import_module", _fake_import_err)
        assert rt._get_cpp_bernoulli_ep_batch() is None
        assert rt._CPP_BEP_TRIED_IMPORT is True
        assert fail_calls == 1
        assert rt._get_cpp_bernoulli_ep_batch() is None
        assert fail_calls == 1

    # 3) Live teardown on the real module preserves original binding without re-running PyInit.
    with monkeypatch.context() as mp_live_block:
        mp_live_block.setitem(sys.modules, "_mahcu_tpu_ext", None)
        assert rt._get_cpp_bernoulli_ep_batch() is None
    assert rt._get_cpp_bernoulli_ep_batch() is baseline_fn


def test_get_cpp_bernoulli_ep_batch_pep489_concurrent_first_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PEP 489 multi-phase concurrent first import blocks racers until exec_module finishes."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    real_import_module = rt.importlib.import_module
    phase1_inserted = threading.Event()
    allow_phase2 = threading.Event()
    import_calls = 0

    def _fake_fn(*_a: object, **_kw: object) -> dict[str, np.ndarray]:
        return {}

    half_mod = SimpleNamespace()

    with monkeypatch.context() as mp_race:

        def _two_phase_import(name: str, package: str | None = None) -> object:
            nonlocal import_calls
            if name == "_mahcu_tpu_ext":
                import_calls += 1
                # Phase 1: module object placed in sys.modules before exec_module binds symbols.
                mp_race.setitem(sys.modules, name, half_mod)
                phase1_inserted.set()
                assert allow_phase2.wait(timeout=5.0)
                # Phase 2: exec_module finishes binding bernoulli_ep_batch.
                half_mod.bernoulli_ep_batch = _fake_fn
                return half_mod
            return real_import_module(name, package)

        mp_race.delitem(sys.modules, "_mahcu_tpu_ext", raising=False)
        mp_race.setattr(rt, "_CPP_BEP_TRIED_IMPORT", False)
        mp_race.setattr(rt.importlib, "import_module", _two_phase_import)

        n_racers = 5
        racers_started = threading.Barrier(n_racers + 1)

        def _racer() -> object:
            assert phase1_inserted.wait(timeout=5.0)
            racers_started.wait(timeout=5.0)
            return rt._get_cpp_bernoulli_ep_batch()

        with ThreadPoolExecutor(max_workers=n_racers + 1) as ex:
            first_fut = ex.submit(rt._get_cpp_bernoulli_ep_batch)
            racer_futs = [ex.submit(_racer) for _ in range(n_racers)]
            try:
                assert phase1_inserted.wait(timeout=5.0)
                racers_started.wait(timeout=5.0)
                time.sleep(0.02)
                # No racer may finish early with None while exec_module is in progress.
                assert not any(f.done() for f in racer_futs)
            finally:
                allow_phase2.set()
            results = [first_fut.result(timeout=5.0)] + [f.result(timeout=5.0) for f in racer_futs]

        assert import_calls == 1
        assert len(results) == n_racers + 1
        assert all(fn is _fake_fn for fn in results)
        assert rt._CPP_BEP_TRIED_IMPORT is False
