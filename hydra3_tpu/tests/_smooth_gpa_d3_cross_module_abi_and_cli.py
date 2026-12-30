from __future__ import annotations

try:
    from _smooth_gpa_and_d3_common import (
        Path,
        Vr2AivatEstimator,
        _build_otb_phi_state_tb,
        _tiny_privq_cfg,
        compute_vr2_trace_and_gram,
        draw_cv37_centered_mse_loss,
        draw_cv37_forward,
        extract_chosen_sc_mid_act,
        importlib,
        init_model_params,
        jnp,
        np,
        sys,
    )
except ModuleNotFoundError:
    from tests._smooth_gpa_and_d3_common import (
        Path,
        Vr2AivatEstimator,
        _build_otb_phi_state_tb,
        _tiny_privq_cfg,
        compute_vr2_trace_and_gram,
        draw_cv37_centered_mse_loss,
        draw_cv37_forward,
        extract_chosen_sc_mid_act,
        importlib,
        init_model_params,
        jnp,
        np,
        sys,
    )


def test_vr3_draw_cv37_and_otb_cross_module_abi() -> None:
    # End-to-end ABI integration smoke test across W4-2 (model.py), W4-4 (rl_loss/tpu_buffers), and W4-5 (trainer)
    qcfg = _tiny_privq_cfg(enable_draw_cv37_head=True)
    qp = init_model_params(qcfg, seed=123)
    B, T = 4, 3
    rng = np.random.default_rng(777)
    enc = jnp.asarray(rng.normal(0.0, 0.2, size=(B, 39, 64)).astype(np.float32)).astype(
        jnp.bfloat16
    )
    ch_desc = jnp.zeros((B, 16), dtype=jnp.int8)
    sc_mid = extract_chosen_sc_mid_act(qp, qcfg, enc, ch_desc, None)
    assert sc_mid.shape == (B, 64)
    d_hat = draw_cv37_forward(qp, enc, sc_mid)
    assert d_hat.shape == (B, 37, 4)

    obs = jnp.array([0, 4, 34, -1], dtype=jnp.int8)
    u37 = jnp.ones((B, 37), dtype=jnp.uint8)
    seat = jnp.array([0, 1, 2, 3], dtype=jnp.uint8)
    valid = jnp.array([True, True, True, False], dtype=jnp.bool_)
    tgt_dv4 = jnp.asarray(rng.normal(0.0, 0.1, size=(B, 4)).astype(np.float32))
    l_dcv = draw_cv37_centered_mse_loss(d_hat, obs, u37, seat, valid, tgt_dv4)
    assert bool(jnp.isfinite(l_dcv))

    # Test compute_vr2_trace_and_gram with opp_cv4_cat_tb + draw_cv37_tb + otb_phi_state_tb + aivat_oos_shrink
    est = Vr2AivatEstimator(
        imag_deal_m=4,
        aivat_cols=28,
        opp_cv4_cat=True,
        draw_cv37_cols=1,
        otb_state_dim=11,
        aivat_oos_shrink=True,
    )
    assert est.dim == 28 + 1 + 4 + 1
    assert est.w_state_lag is not None and est.w_state_lag.shape == (11,)

    tok_pub_tb = jnp.zeros((T, B, 39, 128), dtype=jnp.bfloat16)
    desc_bk_tb = jnp.zeros((T, B, 32, 16), dtype=jnp.int8)
    lc_tb = jnp.full((T, B), 4, dtype=jnp.int32)
    old_lp_tb = jnp.where(
        jnp.arange(32)[None, None, :] < 4, jnp.log(jnp.float32(0.25)), jnp.float32(-1e30)
    )
    q_priv_tb = jnp.asarray(rng.normal(0.0, 0.1, size=(T, B, 32)).astype(np.float32))
    phi_st = _build_otb_phi_state_tb(
        tok_pub_tb,
        desc_bk_tb,
        lc_tb,
        old_lp_tb,
        q_priv_tb,
        jnp.zeros((T, B), dtype=jnp.float32),
        jnp.ones((4,), dtype=jnp.float32),
    )
    assert phi_st.shape == (T, B, 11)

    adv_out, gxtx, gxty, gcnt, vr_fac, vr3_aux = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(rng.normal(0.0, 0.2, size=(T, B)).astype(np.float32)),
        actor_seat_tb=jnp.zeros((T, B), dtype=jnp.int32),
        term_done_tb=jnp.zeros((T, B), dtype=jnp.bool_),
        kyoku_done_tb=jnp.zeros((T, B), dtype=jnp.bool_),
        delta_ch_tb=jnp.asarray(rng.normal(0.0, 0.05, size=(T, B, 4, 29)).astype(np.float32)),
        w_lag=jnp.asarray(est.w_lag),
        hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_bk_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_priv_tb,
        ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
        opp_cv4_cat_tb=jnp.asarray(rng.normal(0.0, 0.05, size=(T, B, 4)).astype(np.float32)),
        draw_cv37_tb=jnp.asarray(rng.normal(0.0, 0.05, size=(T, B, 4)).astype(np.float32)),
        otb_phi_state_tb=phi_st,
        aivat_oos_shrink=True,
        lagged_w_state=jnp.asarray(est.w_state_lag),
        gamma_chance_lag=jnp.float32(est.gamma_chance_lag),
        gamma_state_lag=jnp.float32(est.gamma_state_lag),
        return_vr3_aux=True,
    )
    assert adv_out.shape == (T, B)
    assert gxtx.shape == (est.dim, est.dim)
    assert gxty.shape == (est.dim,)
    assert vr3_aux["state_xtx"].shape == (11, 11)
    assert vr3_aux["state_xty"].shape == (11,)
    assert bool(jnp.isfinite(vr_fac))
    est.update_from_gram(np.asarray(gxtx), np.asarray(gxty), float(gcnt))
    est.update_state_from_gram(
        np.asarray(vr3_aux["state_xtx"]),
        np.asarray(vr3_aux["state_xty"]),
        float(vr3_aux["state_cnt"]),
    )
    g_ch, g_st = est.update_oos_shrinkage(
        float(vr3_aux["cov_oos_chance"]),
        float(vr3_aux["var_oos_chance"]),
        float(vr3_aux["cov_oos_state"]),
        float(vr3_aux["var_oos_state"]),
    )
    assert 0.0 <= g_ch <= 1.0 and 0.0 <= g_st <= 1.0


def test_train_tpu_cli_wave4_flags() -> None:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_cli_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    argv = [
        "train_tpu_v72.py",
        "--tables-dir",
        "/tmp/tables",
        "--out-dir",
        "/tmp/out",
        "--edm2-snap-every",
        "320",
        "--edm2-max-snaps",
        "12",
        "--actor-qpub-rank4-weight",
        "0.05",
        "--actor-qpub-p0",
        "0.05",
        "--actor-qpub-mode",
        "taken_only",
        "--actor-vh-priv-blend",
        "0.5",
        "--imag-deal-anti",
        "--aivat-v28",
        "--aivat-use-vgrp",
        "--aivat-vgrp-ckpt",
        "/tmp/vgrp.bin",
        "--aivat-oos-shrink",
        "--vr3-opp-cv-4cat",
        "--vr3-otb-baseline",
        "--draw-cv37-weight",
        "0.25",
        "--draw-cv37-lr-mult",
        "2.5",
        "--s34-reset-prob",
        "0.5",
        "--s34-archive-cap",
        "4096",
        "--actor-gpa-mu-x",
        "0.9866",
        "--actor-gpa-mu-y",
        "0.65",
        "--use-hbspo",
        "--hbspo-eps-mult",
        "1.45",
        "--hbspo-r-max",
        "2.2",
        "--ema-beta-start",
        "0.9606",
        "--ema-beta-ramp-gens",
        "640",
    ]
    old_argv = sys.argv
    try:
        sys.argv = argv
        args = mod.parse_args()
    finally:
        sys.argv = old_argv

    assert args.edm2_snap_every == 320
    assert args.edm2_max_snaps == 12
    assert abs(args.actor_qpub_rank4_weight - 0.05) < 1e-7
    assert abs(args.actor_qpub_p0 - 0.05) < 1e-7
    assert args.actor_qpub_mode == "taken_only"
    assert abs(args.actor_vh_priv_blend - 0.5) < 1e-7
    assert args.imag_deal_anti is True
    assert args.aivat_v28 is True
    assert args.aivat_use_vgrp is True
    assert args.aivat_vgrp_ckpt == "/tmp/vgrp.bin"
    assert args.aivat_oos_shrink is True
    assert args.vr3_opp_cv_4cat is True
    assert args.vr3_otb_baseline is True
    assert abs(args.draw_cv37_weight - 0.25) < 1e-7
    assert abs(args.draw_cv37_lr_mult - 2.5) < 1e-7
    assert abs(args.s34_reset_prob - 0.5) < 1e-7
    assert args.s34_archive_cap == 4096
    assert abs(args.actor_gpa_mu_x - 0.9866) < 1e-7
    assert abs(args.actor_gpa_mu_y - 0.65) < 1e-7
    assert args.use_hbspo is True
    assert abs(args.hbspo_eps_mult - 1.45) < 1e-7
    assert abs(args.hbspo_r_max - 2.2) < 1e-7
    assert abs(args.ema_beta_start - 0.9606) < 1e-7
    assert args.ema_beta_ramp_gens == 640
