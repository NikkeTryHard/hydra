from __future__ import annotations

try:
    from _wave14_seam_fixes_common import (
        _ADAMW_PACK_MAX_ELEMS,
        READOUT_MODE_EDIT,
        READOUT_MODE_PER_TILE,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _apply_nap_w_out_cap,
        _cautious_adamw_tensor,
        _tiny_cfgs,
        eval_ema_warmup_beta,
        init_model_params,
        init_opt_state,
        jnp,
        np,
        optimizer_step,
        params_to_numpy_f32,
        recover_gpa_primal_x,
        rl_mod,
        save_safetensors_numpy,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._wave14_seam_fixes_common import (
        _ADAMW_PACK_MAX_ELEMS,
        READOUT_MODE_EDIT,
        READOUT_MODE_PER_TILE,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _apply_nap_w_out_cap,
        _cautious_adamw_tensor,
        _tiny_cfgs,
        eval_ema_warmup_beta,
        init_model_params,
        init_opt_state,
        jnp,
        np,
        optimizer_step,
        params_to_numpy_f32,
        recover_gpa_primal_x,
        rl_mod,
        save_safetensors_numpy,
        tempfile,
    )


def test_ref_reset_every_forward_kl_guard() -> None:
    """--ref-reset-every > 0 with active KL must fail closed under Forward-KL and pass with Reverse-KL."""
    base_argv = ["--tables-dir", "mahcu/assets", "--out-dir", "/tmp/w20_ref_reset"]

    # Default --kl-ema-forward=True and --kl-ema-beta=0.005 must raise ValueError.
    raised_default = False
    try:
        rl_mod.parse_args([*base_argv, "--ref-reset-every", "256"])
    except ValueError as exc:
        msg = str(exc)
        raised_default = ("--ref-reset-every > 0" in msg) and ("--no-kl-ema-forward" in msg)
    assert raised_default, "Expected ValueError on --ref-reset-every > 0 with default Forward-KL"

    # Explicit --kl-ema-forward must also raise ValueError.
    raised_explicit = False
    try:
        rl_mod.parse_args(
            [
                *base_argv,
                "--ref-reset-every",
                "64",
                "--kl-ema-forward",
                "--kl-ema-beta",
                "0.01",
            ]
        )
    except ValueError as exc:
        raised_explicit = "--no-kl-ema-forward" in str(exc)
    assert raised_explicit, "Expected ValueError on --ref-reset-every > 0 with --kl-ema-forward"

    # Reverse-KL (--no-kl-ema-forward) must pass cleanly.
    args_rev = rl_mod.parse_args([*base_argv, "--ref-reset-every", "256", "--no-kl-ema-forward"])
    assert args_rev.ref_reset_every == 256
    assert args_rev.kl_ema_forward is False

    # Disabled KL (--kl-ema-beta 0.0, constant --kl-ema-end -1.0) must pass cleanly.
    args_zero_kl = rl_mod.parse_args(
        [
            *base_argv,
            "--ref-reset-every",
            "256",
            "--kl-ema-forward",
            "--kl-ema-beta",
            "0.0",
            "--kl-ema-end",
            "-1.0",
            "--kl-ema-power",
            "0.0",
        ]
    )
    assert args_zero_kl.ref_reset_every == 256
    assert args_zero_kl.kl_ema_beta == 0.0
    assert args_zero_kl.kl_ema_end == -1.0

    # Cosine ramp-up (--kl-ema-beta 0.0, --kl-ema-end 0.01, --kl-ema-power 0.0) activates KL and
    # must fail closed under Forward-KL.
    raised_ramp = False
    try:
        rl_mod.parse_args(
            [
                *base_argv,
                "--ref-reset-every",
                "256",
                "--kl-ema-forward",
                "--kl-ema-beta",
                "0.0",
                "--kl-ema-end",
                "0.01",
                "--kl-ema-power",
                "0.0",
            ]
        )
    except ValueError as exc:
        raised_ramp = "--no-kl-ema-forward" in str(exc)
    assert raised_ramp, "Expected ValueError on Forward-KL cosine ramp-up with --ref-reset-every"

    # Same cosine ramp-up with Reverse-KL (--no-kl-ema-forward) must pass cleanly.
    args_rev_ramp = rl_mod.parse_args(
        [
            *base_argv,
            "--ref-reset-every",
            "256",
            "--no-kl-ema-forward",
            "--kl-ema-beta",
            "0.0",
            "--kl-ema-end",
            "0.01",
            "--kl-ema-power",
            "0.0",
        ]
    )
    assert args_rev_ramp.ref_reset_every == 256
    assert args_rev_ramp.kl_ema_forward is False
    assert args_rev_ramp.kl_ema_end == 0.01


def test_check_alerts_kl_ema_frozen_bc_thresholds() -> None:
    """_check_alerts relaxes kl_ema thresholds to YELLOW>0.75 / RED>1.50 when kl_ref_frozen_bc=True."""

    def _window(kl_val: float) -> tuple[dict[str, float], list[dict[str, float]]]:
        hist = [
            {"gen": float(g), "actor_stepped": 1.0, "actor/entropy": 0.80, "kl_ema": kl_val}
            for g in range(56, 60)
        ]
        cur = {"gen": 60.0, "actor_stepped": 1.0, "actor/entropy": 0.80, "kl_ema": kl_val}
        return cur, hist

    cur_050, hist_050 = _window(0.50)
    al_default = rl_mod._check_alerts(cur_050, hist_050)
    assert any(a["level"] == "RED" and a["rule"] == "kl_ema_divergence" for a in al_default)
    al_non_frozen = rl_mod._check_alerts(cur_050, hist_050, kl_ref_frozen_bc=False)
    assert any(a["level"] == "RED" and a["rule"] == "kl_ema_divergence" for a in al_non_frozen)
    al_frozen_ok = rl_mod._check_alerts(cur_050, hist_050, kl_ref_frozen_bc=True)
    assert al_frozen_ok == [], f"Expected zero alerts at kl_ema=0.50 frozen-BC, got {al_frozen_ok}"

    cur_085, hist_085 = _window(0.85)
    al_frozen_yel = rl_mod._check_alerts(cur_085, hist_085, kl_ref_frozen_bc=True)
    assert len(al_frozen_yel) == 1
    assert al_frozen_yel[0]["level"] == "YELLOW"
    assert al_frozen_yel[0]["rule"] == "kl_ema_spike"

    cur_160, hist_160 = _window(1.60)
    al_frozen_red = rl_mod._check_alerts(cur_160, hist_160, kl_ref_frozen_bc=True)
    assert len(al_frozen_red) == 1
    assert al_frozen_red[0]["level"] == "RED"
    assert al_frozen_red[0]["rule"] == "kl_ema_divergence"


def test_standalone_init_eval_ema_preserves_warmed_steps() -> None:
    """Standalone --init-eval-ema must seed eval_ema_steps >= 1000; fresh init stays 0; resume restores exact."""
    dummy_eval_ema = {"w": jnp.ones((2,), dtype=jnp.float32)}
    assert rl_mod._resolve_initial_eval_ema_steps(None, start_gen=1) == 0
    assert rl_mod._resolve_initial_eval_ema_steps(None, start_gen=500) == 0
    assert rl_mod._resolve_initial_eval_ema_steps(dummy_eval_ema, start_gen=1) == 1000
    assert rl_mod._resolve_initial_eval_ema_steps(dummy_eval_ema, start_gen=1500) == 1500

    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=16,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        num_minibatches=2,
        eval_ema_beta=0.996,
    )
    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=1, auto_warmup_compile=False)

    # Fresh warm-start (ap_eval_ema is None) -> steps=0 -> beta=0.10 warmup ramp.
    fresh_steps = rl_mod._resolve_initial_eval_ema_steps(None, start_gen=1)
    tr.set_eval_actor(dummy_eval_ema, steps=fresh_steps)
    assert tr._eval_ema_steps == 0
    assert abs(eval_ema_warmup_beta(0.996, tr._eval_ema_steps) - 0.10) < 1.0e-9

    # Standalone --init-eval-ema -> steps >= 1000 -> beta > 0.99 (preserves pre-warmed weights).
    warmed_steps = rl_mod._resolve_initial_eval_ema_steps(dummy_eval_ema, start_gen=1)
    tr.set_eval_actor(dummy_eval_ema, steps=warmed_steps)
    assert tr._eval_ema_steps == 1000
    assert eval_ema_warmup_beta(0.996, tr._eval_ema_steps) > 0.99

    # Explicit --resume-dir restore_trainer_state still overrides with persisted eval_ema_steps.
    tr.restore_trainer_state({"eval_ema_steps": 42})
    assert tr._eval_ema_steps == 42


def test_league_anchor_cfg_compat_fail_closed() -> None:
    """_validate_league_anchor_cfg_compat rejects cross-arch/readout/retro/s3 anchors and passes exact matches."""
    edit_cfg = V72ModelConfig.from_preset("4m", readout_mode=READOUT_MODE_EDIT)
    edit_retro_cfg = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, retro_event_pool=True
    )
    edit_s3_cfg = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_EDIT, enable_s3_equiv=True
    )
    pt20_cfg = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_PER_TILE, readout_tile_slots=20
    )
    pt16_cfg = V72ModelConfig.from_preset(
        "4m", readout_mode=READOUT_MODE_PER_TILE, readout_tile_slots=16
    )
    pt20_retro_s3_cfg = V72ModelConfig.from_preset(
        "4m",
        readout_mode=READOUT_MODE_PER_TILE,
        readout_tile_slots=20,
        retro_event_pool=True,
        enable_s3_equiv=True,
    )

    edit_np = params_to_numpy_f32(init_model_params(edit_cfg, seed=101))
    pt20_np = params_to_numpy_f32(init_model_params(pt20_cfg, seed=102))
    pt16_np = params_to_numpy_f32(init_model_params(pt16_cfg, seed=103))

    with tempfile.TemporaryDirectory(prefix="w24_league_") as td:
        td_p = Path(td)
        p_edit = td_p / "edit.safetensors"
        p_edit_retro = td_p / "edit_retro.safetensors"
        p_edit_s3 = td_p / "edit_s3.safetensors"
        p_pt20 = td_p / "pt20.safetensors"
        p_pt16 = td_p / "pt16.safetensors"
        p_pt20_rs3 = td_p / "pt20_rs3.safetensors"

        save_safetensors_numpy(p_edit, edit_np, cfg=edit_cfg)
        save_safetensors_numpy(p_edit_retro, edit_np, cfg=edit_retro_cfg)
        save_safetensors_numpy(p_edit_s3, edit_np, cfg=edit_s3_cfg)
        save_safetensors_numpy(p_pt20, pt20_np, cfg=pt20_cfg)
        save_safetensors_numpy(p_pt16, pt16_np, cfg=pt16_cfg)
        save_safetensors_numpy(p_pt20_rs3, pt20_np, cfg=pt20_retro_s3_cfg)

        # Matching anchors must pass cleanly.
        rl_mod._validate_league_anchor_cfg_compat(str(p_edit), edit_cfg)
        rl_mod._validate_league_anchor_cfg_compat(str(p_pt20_rs3), pt20_retro_s3_cfg)

        # Mismatch cases must raise ValueError naming anchor path, mismatched field, and --eval-ref-ckpt.
        mismatch_cases = [
            (p_pt20, edit_cfg, "readout_mode"),
            (p_edit, pt20_cfg, "readout_mode"),
            (p_pt16, pt20_cfg, "readout_tile_slots"),
            (p_edit_retro, edit_cfg, "retro_event_pool"),
            (p_edit, edit_retro_cfg, "retro_event_pool"),
            (p_edit_s3, edit_cfg, "enable_s3_equiv"),
        ]
        for anc_p, act_cfg, expected_field in mismatch_cases:
            raised = False
            try:
                rl_mod._validate_league_anchor_cfg_compat(str(anc_p), act_cfg)
            except ValueError as exc:
                msg = str(exc)
                raised = (
                    (str(anc_p) in msg) and (expected_field in msg) and ("--eval-ref-ckpt" in msg)
                )
            assert raised, (
                f"Expected ValueError mentioning {anc_p}, {expected_field}, and --eval-ref-ckpt"
            )


def test_optim_zero_grad_scorer_wd_protection() -> None:
    """Zero-grad scorer.* stays bit-exact under Pure-V BC while nonzero-grad scorer.* gets normal WD."""
    q_cfg = V72ModelConfig(
        preset="5m_clean",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_s3_equiv=False,
    )
    params = init_model_params(q_cfg, seed=201)
    rng = np.random.default_rng(202)
    for k in list(params):
        if k.startswith("scorer."):
            params[k] = jnp.asarray(rng.normal(0.0, 0.25, size=params[k].shape), dtype=jnp.float32)

    assert int(params["scorer.w_tile_prim"].size) >= _ADAMW_PACK_MAX_ELEMS
    assert int(params["scorer.w_out"].size) < _ADAMW_PACK_MAX_ELEMS
    assert int(params["scorer.w_q_rank4"].size) < _ADAMW_PACK_MAX_ELEMS

    orig_scorer = {k: np.array(v, copy=True) for k, v in params.items() if k.startswith("scorer.")}
    l2_anchor = {k: v + jnp.float32(0.5) for k, v in params.items()}

    # 1. Pure-V BC zero-grad protection across both AdamW and Muon (including L2-Init).
    for opt_mode in ("adamw", "muon"):
        rl_cfg = V72RlConfig(
            opt_mode=opt_mode,
            use_muon=(opt_mode == "muon"),
            cautious_wd=False,
            cautious_adam_mask=False,
            enable_hyperball=False,
        )
        opt_st = init_opt_state(params, q_cfg, use_muon=(opt_mode == "muon"), rl_cfg=rl_cfg)
        grads = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}
        grads["critic.w_in"] = jnp.asarray(
            rng.normal(0.0, 0.05, size=params["critic.w_in"].shape), dtype=jnp.float32
        )
        grads["layers.0.w_o"] = jnp.asarray(
            rng.normal(0.0, 0.05, size=params["layers.0.w_o"].shape), dtype=jnp.float32
        )
        cur_p, cur_st = params, opt_st
        for _ in range(5):
            cur_p, cur_st, om = optimizer_step(
                cur_p,
                grads,
                cur_st,
                q_cfg,
                lr=jnp.float32(1.0e-2),
                region_b_wd=0.05,
                muon_wd=0.05,
                rl_cfg=rl_cfg,
                l2_init_params=l2_anchor,
                l2_init_wd=0.05,
            )
            assert not bool(om.nonfinite)
        for k, expected in orig_scorer.items():
            assert np.array_equal(np.array(cur_p[k]), expected), (
                f"Zero-grad {k} decayed under opt_mode={opt_mode}"
            )

    # 2. Active nonzero-grad scorer.* (both large >=4096 and packed <4096) receives exact normal WD.
    rl_aw = V72RlConfig(
        opt_mode="adamw",
        use_muon=False,
        cautious_wd=False,
        cautious_adam_mask=False,
        enable_hyperball=False,
        max_grad_norm=0.0,
    )
    opt_aw = init_opt_state(params, q_cfg, use_muon=False, rl_cfg=rl_aw)
    grads_act = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in params.items()}
    grads_act["scorer.w_tile_prim"] = jnp.asarray(
        rng.normal(0.0, 0.05, size=params["scorer.w_tile_prim"].shape), dtype=jnp.float32
    )
    grads_act["scorer.w_out"] = jnp.asarray(
        rng.normal(0.0, 0.05, size=params["scorer.w_out"].shape), dtype=jnp.float32
    )
    lr = jnp.float32(5.0e-3)
    wd = 0.05
    p_wd, _, om_wd = optimizer_step(
        params, grads_act, opt_aw, q_cfg, lr=lr, region_b_wd=wd, rl_cfg=rl_aw
    )
    p_nowd, _, _ = optimizer_step(
        params, grads_act, opt_aw, q_cfg, lr=lr, region_b_wd=0.0, rl_cfg=rl_aw
    )
    assert not bool(om_wd.nonfinite)
    # Untouched sibling scorer.w_q_rank4 stays bit-exact.
    assert np.array_equal(np.array(p_wd["scorer.w_q_rank4"]), orig_scorer["scorer.w_q_rank4"])
    # Active scorer keys match ungated AdamW bit-for-bit and differ from wd=0.0.
    t_f = jnp.float32(1.0)
    bc1_inv = 1.0 / (1.0 - (rl_aw.adam_beta1**t_f))
    bc2_inv = 1.0 / (1.0 - (rl_aw.adam_beta2**t_f))
    for k in ("scorer.w_tile_prim", "scorer.w_out"):
        ref_p, _, _ = _cautious_adamw_tensor(
            params[k],
            grads_act[k],
            opt_aw.adam_m[k],
            opt_aw.adam_v[k],
            lr=lr,
            wd=wd,
            beta1=rl_aw.adam_beta1,
            beta2=rl_aw.adam_beta2,
            eps=rl_aw.adam_eps,
            bc1_inv=bc1_inv,
            bc2_inv=bc2_inv,
            gate_wd_on_nonzero_grad=False,
        )
        assert np.array_equal(np.array(p_wd[k]), np.array(ref_p)), f"Active {k} WD mismatch"
        assert not np.array_equal(np.array(p_wd[k]), np.array(p_nowd[k]))


def test_nap_w_out_cap_per_tile_readout() -> None:
    """_apply_nap_w_out_cap, optimizer_step, and recover_gpa_primal_x cap readout.w_tile & w_glob rows."""
    cap = 0.65
    pt_cfg = V72ModelConfig(
        preset="5m_clean",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        readout_mode=READOUT_MODE_PER_TILE,
        readout_tile_slots=20,
    )
    params = init_model_params(pt_cfg, seed=301)
    assert "scorer.w_out" not in params
    assert "readout.w_tile" in params and "readout.w_glob" in params

    # Build unit-norm rows scaled to exact targets below/above cap.
    rng = np.random.default_rng(302)
    raw_tile = rng.normal(0.0, 1.0, size=params["readout.w_tile"].shape).astype(np.float32)
    raw_tile /= np.linalg.norm(raw_tile, axis=-1, keepdims=True)
    tile_targets = np.array([0.40 if (i % 2 == 0) else 1.50 for i in range(20)], dtype=np.float32)
    w_tile_in = jnp.asarray(raw_tile * tile_targets[:, None])

    raw_glob = rng.normal(0.0, 1.0, size=params["readout.w_glob"].shape).astype(np.float32)
    raw_glob /= np.linalg.norm(raw_glob, axis=-1, keepdims=True)
    glob_targets = np.array([0.35, 1.40, 0.50, 2.00], dtype=np.float32)
    w_glob_in = jnp.asarray(raw_glob * glob_targets[:, None])

    # Direct helper check.
    capped_tile = np.asarray(_apply_nap_w_out_cap(w_tile_in, cap))
    capped_glob = np.asarray(_apply_nap_w_out_cap(w_glob_in, cap))
    np.testing.assert_allclose(
        np.linalg.norm(capped_tile, axis=-1), np.minimum(tile_targets, cap), atol=1.0e-5
    )
    np.testing.assert_allclose(
        np.linalg.norm(capped_glob, axis=-1), np.minimum(glob_targets, cap), atol=1.0e-5
    )

    # End-to-end optimizer_step with Smooth GPA enabled + recover_gpa_primal_x.
    p_in = {**params, "readout.w_tile": w_tile_in, "readout.w_glob": w_glob_in}
    g_zero = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in p_in.items()}
    rl_gpa = V72RlConfig(
        opt_mode="adamw",
        use_muon=False,
        region_b_wd=0.0,
        nap_w_out_cap=cap,
        actor_gpa_mu_x=0.5,
        actor_gpa_mu_y=0.5,
    )
    opt_st = init_opt_state(p_in, pt_cfg, use_muon=False, rl_cfg=rl_gpa)
    p_out, opt_out, om = optimizer_step(
        p_in,
        g_zero,
        opt_st,
        pt_cfg,
        lr=jnp.float32(1.0e-3),
        region_b_wd=0.0,
        rl_cfg=rl_gpa,
    )
    assert not bool(om.nonfinite)
    assert opt_out.gpa_z is not None
    for arr_tile, arr_glob in (
        (p_out["readout.w_tile"], p_out["readout.w_glob"]),
        (opt_out.gpa_z["readout.w_tile"], opt_out.gpa_z["readout.w_glob"]),
    ):
        np.testing.assert_allclose(
            np.linalg.norm(np.asarray(arr_tile), axis=-1),
            np.minimum(tile_targets, cap),
            atol=1.0e-5,
        )
        np.testing.assert_allclose(
            np.linalg.norm(np.asarray(arr_glob), axis=-1),
            np.minimum(glob_targets, cap),
            atol=1.0e-5,
        )

    # recover_gpa_primal_x extrapolates x = 2*y - z beyond cap; re-projection must enforce cap.
    y_ext = {
        **params,
        "readout.w_tile": jnp.asarray(raw_tile * np.float32(0.60)),
        "readout.w_glob": jnp.asarray(raw_glob * np.float32(0.60)),
    }
    z_zero = {k: jnp.zeros_like(v, dtype=jnp.float32) for k, v in y_ext.items()}
    x_rec = recover_gpa_primal_x(y_ext, z_zero, mu_y=0.5, cfg=pt_cfg, rl_cfg=rl_gpa)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(x_rec["readout.w_tile"]), axis=-1), cap, atol=1.0e-5
    )
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(x_rec["readout.w_glob"]), axis=-1), cap, atol=1.0e-5
    )
