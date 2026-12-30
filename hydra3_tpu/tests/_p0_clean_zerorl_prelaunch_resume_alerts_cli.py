from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        _REPO_ROOT,
        Path,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        apply_crn_group_loo,
        init_model_params,
        init_opt_state,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        math,
        np,
        opt_state_to_numpy,
        param_allows_wd,
        params_to_numpy_f32,
        payoff_vector,
        resolve_opt_mode,
        save_safetensors_numpy,
        sys,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        _REPO_ROOT,
        Path,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        apply_crn_group_loo,
        init_model_params,
        init_opt_state,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        math,
        np,
        opt_state_to_numpy,
        param_allows_wd,
        params_to_numpy_f32,
        payoff_vector,
        resolve_opt_mode,
        save_safetensors_numpy,
        sys,
        time,
    )


def test_12_prelaunch_resume_wd_crn_alerts_and_cli() -> None:
    """Fast CPU unit tests for P0-05/06/09/11/14 & P1-01/12/13/16b/17/29 pre-launch fixes."""
    import importlib.util
    import json
    import tempfile

    t0 = time.perf_counter()
    script_path = _REPO_ROOT / "hydra3_tpu" / "scripts" / "train_tpu_v72.py"
    spec = importlib.util.spec_from_file_location("train_tpu_v72_unit", str(script_path))
    assert spec is not None and spec.loader is not None
    tmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tmod)

    # 1. P1-12: param_allows_wd 4-key CUDA parity exemption + scratch init row-L2 w_sb1/2 + eff_depth
    for exempt_k in (
        "critic.pma_seeds",
        "scorer.null_prim",
        "scorer.null_seat",
        "scorer.edit_red_emb",
    ):
        assert param_allows_wd(exempt_k) is False, f"{exempt_k} must be WD-exempt!"
    assert param_allows_wd("scorer.w_out") is True
    assert param_allows_wd("layers.0.w_qgkv") is True

    cfg_14 = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    p14 = init_model_params(cfg_14, seed=701)
    for sb_k in ("critic.w_sb1", "critic.w_sb2"):
        row_norms = np.linalg.norm(np.asarray(p14[sb_k], dtype=np.float64), axis=-1)
        assert float(np.max(np.abs(row_norms - 1.0))) < 1e-4, (
            f"{sb_k} not row-L2 normalized at init!"
        )
    cfg_rec = V72ModelConfig.from_preset("14m_rec", is_priv_qcritic=False)
    p_rec = init_model_params(cfg_rec, seed=702)
    # 14m_rec has depth=6, eff_depth=9 -> w_o std = 1 / sqrt(2 * 9 * 384) ~= 0.01203 (vs depth=6 0.01473)
    wo_std = float(np.std(np.asarray(p_rec["layers.0.w_o"], dtype=np.float64)))
    exp_std = 1.0 / math.sqrt(2.0 * cfg_rec.eff_depth * cfg_rec.width)
    assert abs(wo_std - exp_std) / exp_std < 0.05, (
        f"14m_rec w_o std={wo_std} vs eff_depth {exp_std}"
    )

    # 2. P0-06: rank4_soft_ce_loss exact active-mask normalization (100% vs 7/8 vs 1/4)
    from hydra3_tpu.rl_loss import rank4_soft_ce_loss

    logits_r = jnp.tile(jnp.array([[[0.5, -0.2, 0.1, -0.4]]] * 4, dtype=jnp.float32), (8, 1, 1))
    tgt_r = jnp.tile(jnp.array([[[1.0, 0.0, 0.0, 0.0]]] * 4, dtype=jnp.float32), (8, 1, 1))
    loss_full = float(rank4_soft_ce_loss(logits_r, tgt_r))
    tgt_78 = tgt_r.at[0].set(0.0)
    tgt_14 = tgt_r.at[2:].set(0.0)
    assert abs(float(rank4_soft_ce_loss(logits_r, tgt_78)) - loss_full) < 1e-6
    assert abs(float(rank4_soft_ce_loss(logits_r, tgt_14)) - loss_full) < 1e-6
    assert float(rank4_soft_ce_loss(logits_r, jnp.zeros_like(tgt_r))) == 0.0

    # 3. P0-05 & P1-13/P1-15: CLI VR-1 individual boolean flags + alpha_q_warmup_gens=40 + clean_adamw
    assert V72RlConfig().alpha_q_warmup_gens == 40
    cfg_ca = V72RlConfig(opt_mode="clean_adamw")
    assert cfg_ca.opt_mode == "adamw" and cfg_ca.use_muon is False
    assert cfg_ca.cautious_adam_mask is False and cfg_ca.cautious_wd is False
    assert resolve_opt_mode(cfg_ca) == "adamw"
    cfg_caut = V72RlConfig(opt_mode="cautious_adamw")
    assert (
        cfg_caut.use_muon is False
        and cfg_caut.cautious_adam_mask is True
        and cfg_caut.cautious_wd is True
    )
    cfg_caut_no_wd = V72RlConfig(opt_mode="cautious_adamw", cautious_wd=False)
    assert (
        cfg_caut_no_wd.use_muon is False
        and cfg_caut_no_wd.cautious_adam_mask is True
        and cfg_caut_no_wd.cautious_wd is False
    )

    old_argv = sys.argv
    try:
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/unused_tables",
            "--out-dir",
            "/tmp/unused_out",
            "--opt-mode",
            "clean_adamw",
            "--live-vpi",
            "--no-unify-trunc-head",
            "--adaptive-dr-cstar",
            "--no-fix-qmse-jacobian",
        ]
        pa = tmod.parse_args()
        assert pa.opt_mode == "adamw" and pa.alpha_q_warmup_gens == 40
        assert pa.live_vpi is True and pa.unify_trunc_head is False
        assert pa.adaptive_dr_cstar is True and pa.fix_qmse_jacobian is False
        assert pa.tv_c_train == 0.0012
        # Override one flag OFF inside --wave9-vr-pack
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            "/tmp/unused_tables",
            "--out-dir",
            "/tmp/unused_out",
            "--wave9-vr-pack",
            "--no-live-vpi",
        ]
        pa2 = tmod.parse_args()
        assert (
            pa2.live_vpi is False
            and pa2.adaptive_dr_cstar is True
            and pa2.fix_qmse_jacobian is True
        )
    finally:
        sys.argv = old_argv

    # 4. P0-09: _check_alerts() calibration (no false RED on approx_kl=0.06, 1-gen gn=60, scratch hlgauss, tv_unif_n<128)
    m_ok = {
        "gen": 60.0,
        "from_scratch": True,
        "actor_stepped": 1.0,
        "actor/entropy": 1.4,
        "actor/approx_kl": 0.06,
        "kl_ema": 0.12,
        "actor_grad_norm": 60.0,
        "critic_grad_norm": 5.0,
        "adv_std": 0.15,
        "critic/v_hlg_ce": 1.2431,
        "tv_unif/tv_q_rk4_ce": 1.60,
        "tv_unif_n": 32.0,
        "dealin_per_kyoku": 0.60,
        "kyokus_done": 100.0,
    }
    al_ok = tmod._check_alerts(m_ok, [])
    red_rules = [a["rule"] for a in al_ok if a["level"] == "RED"]
    assert not red_rules, f"Unexpected false RED alerts: {al_ok}"
    # 2 consecutive gens with grad_norm > 50 triggers RED; approx_kl > 0.50 triggers RED
    al_2 = tmod._check_alerts({**m_ok, "gen": 61.0, "actor/approx_kl": 0.55}, [m_ok])
    red2 = {a["rule"] for a in al_2 if a["level"] == "RED"}
    assert "grad_norm_explode" in red2 and "approx_kl_explode" in red2
    # adv_std=0 when actor_stepped=0 must NOT fire RED
    al_wu = tmod._check_alerts(
        {"gen": 35.0, "actor_stepped": 0.0, "adv_std": 0.0},
        [
            {"gen": 33.0, "actor_stepped": 0.0, "adv_std": 0.0},
            {"gen": 34.0, "actor_stepped": 0.0, "adv_std": 0.0},
        ],
    )
    assert not any(a["rule"] == "adv_std_collapse_or_explode" for a in al_wu)

    # 5. P0-11, P0-14, P1-17: Atomic resume_bundle staging, immutable eval_ref, fail-closed SHA-256
    tiny_cfg = V72ModelConfig(
        preset="tiny_cpu", width=64, depth=1, heads=1, ff_dim=128, is_priv_qcritic=False
    )
    ap0 = init_model_params(tiny_cfg, seed=801)
    ap1 = init_model_params(tiny_cfg, seed=802)
    aopt0 = init_opt_state(ap0, tiny_cfg, use_muon=False)
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)
    tv_r = TerminalVerifiedRing(1, 8, u4_np, capacity=16, unif_eval_cap=16, seed=803)
    with tempfile.TemporaryDirectory(prefix="hydra3_resume_unit_") as td:
        out_d = Path(td)
        b_d = out_d / "resume_bundle"
        b_d.mkdir(parents=True, exist_ok=True)
        # Persist Gen-0 immutable eval_ref.safetensors
        ref_p = b_d / "eval_ref.safetensors"
        save_safetensors_numpy(
            ref_p,
            params_to_numpy_f32(ap0),
            metadata={"ema_kind": "eval_ref", "gen": "0"},
            privq_factorization_a=True,
        )
        assert load_safetensors_metadata(ref_p)["privq_factorization_a"] == "true"

        st_tv = out_d / "tv_tmp.npz"
        tv_r.save_state_npz(st_tv)
        hashes = tmod.save_resume_bundle_atomic(
            out_dir=out_d,
            bundle_dir=b_d,
            model_blobs=[
                (
                    "actor.latest.safetensors",
                    params_to_numpy_f32(ap1),
                    {"gen": "320", "privq_factorization_a": "true"},
                ),
                (
                    "actor.ema.safetensors",
                    params_to_numpy_f32(ap1),
                    {"gen": "320", "privq_factorization_a": "true"},
                ),
            ],
            opt_blobs=[("actor_opt.safetensors", opt_state_to_numpy(aopt0), {"gen": "320"})],
            ts_dict={"gen": 320, "from_scratch": True, "best_s1_pl120": 42.0},
            meta_dict={"gen": 320, "from_scratch": True, "privq_factorization_a": True},
            tv_ring_staged_path=st_tv,
            eval_ref_src=ref_p,
        )
        assert not (out_d / "resume_bundle.tmp").exists()
        assert (b_d / "CURRENT").read_text(encoding="utf-8").strip() == "320"
        assert "eval_ref.safetensors" in hashes and "tv_ring_state.npz" in hashes
        assert "actor_opt.safetensors" in hashes

        # Verify immutable eval_ref matches Gen-0 ap0 (NOT trained ap1!)
        loaded_info = tmod.load_and_verify_resume_bundle(out_d)
        assert loaded_info["gen"] == 320 and loaded_info["from_scratch"] is True
        ref_loaded = load_safetensors_params(
            loaded_info["verified_paths"]["eval_ref.safetensors"], tiny_cfg
        )
        for k in ap0:
            assert float(jnp.max(jnp.abs(ref_loaded[k] - ap0[k]))) == 0.0

        # Fail-closed P0-14: missing ANY manifest file MUST raise FileNotFoundError
        (b_d / "actor_opt.safetensors").unlink()
        try:
            tmod.load_and_verify_resume_bundle(out_d)
            raise AssertionError("Expected FileNotFoundError on missing actor_opt.safetensors!")
        except FileNotFoundError:
            pass

        # Re-save cleanly, then test corrupted SHA-256 -> RuntimeError
        tmod.save_resume_bundle_atomic(
            out_dir=out_d,
            bundle_dir=b_d,
            model_blobs=[("actor.latest.safetensors", params_to_numpy_f32(ap1), {"gen": "321"})],
            opt_blobs=[("actor_opt.safetensors", opt_state_to_numpy(aopt0), {"gen": "321"})],
            ts_dict={"gen": 321, "from_scratch": True},
            meta_dict={"gen": 321, "from_scratch": True},
            tv_ring_staged_path=st_tv,
            eval_ref_src=b_d / "eval_ref.safetensors",
        )
        bad_bytes = bytearray((b_d / "tv_ring_state.npz").read_bytes())
        bad_bytes[0] ^= 0xFF
        (b_d / "tv_ring_state.npz").write_bytes(bytes(bad_bytes))
        try:
            tmod.load_and_verify_resume_bundle(out_d)
            raise AssertionError("Expected RuntimeError on corrupted tv_ring_state.npz SHA-256!")
        except RuntimeError:
            pass

        # Mismatched trainer_state["gen"] != checkpoint_meta["gen"] MUST raise RuntimeError
        ts_p = b_d / "trainer_state.json"
        ts_obj = json.loads(ts_p.read_text(encoding="utf-8"))
        ts_obj["gen"] = 999
        ts_p.write_text(json.dumps(ts_obj), encoding="utf-8")
        try:
            tmod.load_and_verify_resume_bundle(out_d)
            raise AssertionError("Expected RuntimeError on trainer_state/meta gen mismatch!")
        except RuntimeError:
            pass

    # 6. P1-01: crn_group=1 no-op & crn_key=-1 (1v3 quad) disable
    adv_t = jnp.ones((4, 8), dtype=jnp.float32)
    ck_neg = jnp.full((4, 8), -1, dtype=jnp.int32)
    act_t = jnp.ones((4, 8), dtype=jnp.bool_)
    adv_1, b1, m1 = apply_crn_group_loo(adv_t, ck_neg, act_t, crn_group=1)
    assert float(jnp.max(jnp.abs(adv_1 - adv_t))) == 0.0 and float(b1) == 0.0 and float(m1) == 0.0
    adv_neg, _, m_neg = apply_crn_group_loo(adv_t, ck_neg, act_t, crn_group=4)
    assert float(jnp.max(jnp.abs(adv_neg - adv_t))) == 0.0 and float(m_neg) == 0.0

    print(
        f"[PASS] 12. Pre-Launch Gate Unit Tests (WD 4-key, row-L2 init, eff_depth, rank4 active-norm, "
        f"CLI VR-1/clean_adamw, alerts, atomic resume/fail-closed SHA/eval_ref, CRN-1v3) [{time.perf_counter() - t0:.2f}s]"
    )
