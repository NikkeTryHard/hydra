from __future__ import annotations

try:
    from _stage1_zeroparam_rl_common import (
        _TPU_ROOT,
        Any,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _dense_to_ragged,
        _load_train_tpu_v72_module,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_semimdp_gae,
        extract_frob_norms_jax,
        init_model_params,
        jax,
        jnp,
        math,
        np,
        safe_frob_norm_jax,
    )
except ModuleNotFoundError:
    from tests._stage1_zeroparam_rl_common import (
        _TPU_ROOT,
        Any,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _dense_to_ragged,
        _load_train_tpu_v72_module,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_semimdp_gae,
        extract_frob_norms_jax,
        init_model_params,
        jax,
        jnp,
        math,
        np,
        safe_frob_norm_jax,
    )


def test_decoupled_gae_lambda_critic_and_pure_zerorl_safety_guards() -> None:
    """Verify gae_lambda_critic independence and all 3 Pure Zero-RL --from-scratch safety guards."""
    t_len, b_sz = 16, 4
    rng = np.random.default_rng(13408)
    actor_seat = jnp.asarray(
        np.tile(np.arange(4, dtype=np.int32)[:, None], (t_len // 4, b_sz))[:t_len, :b_sz]
    )
    rewards4 = jnp.asarray(rng.normal(0.0, 0.2, (t_len, b_sz, 4)), dtype=jnp.float32)
    ds4_pts = jnp.zeros((t_len, b_sz, 4), dtype=jnp.float32)
    term_done = jnp.zeros((t_len, b_sz), dtype=jnp.bool_).at[-1, :].set(True)
    kyoku_done = jnp.zeros((t_len, b_sz), dtype=jnp.bool_).at[7, :].set(True).at[-1, :].set(True)
    term_rk4 = jnp.tile(jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)[None, None, :], (t_len, b_sz, 1))
    v_exp = jnp.asarray(rng.normal(0.0, 0.5, (t_len, b_sz)), dtype=jnp.float32)
    q_ch = v_exp + jnp.asarray(rng.normal(0.0, 0.1, (t_len, b_sz)), dtype=jnp.float32)
    boot_rp = jnp.full((b_sz, 4, 4), 0.25, dtype=jnp.float32)
    u4 = jnp.asarray([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)

    out_c1 = compute_semimdp_gae(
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
        gamma=1.0,
        gae_lambda=0.95,
        gae_lambda_critic=1.0,
        use_q_boost=False,
    )
    out_c05 = compute_semimdp_gae(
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
        gamma=1.0,
        gae_lambda=0.95,
        gae_lambda_critic=0.5,
        use_q_boost=False,
    )
    assert bool(jnp.array_equal(out_c1.adv_td, out_c05.adv_td))
    assert float(jnp.max(jnp.abs(out_c1.returns - out_c05.returns))) > 1.0e-2

    mod = _load_train_tpu_v72_module()

    # Guard (a): "none" / "null" (case-insensitive) optional ckpt normalization.
    for raw in ("", "  ", "none", "None", "NONE", "null", "NULL", " Null "):
        assert mod._normalize_optional_ckpt_path(raw) == ""
    assert mod._normalize_optional_ckpt_path("/tmp/actor.safetensors") == "/tmp/actor.safetensors"

    parsed = mod.parse_args(
        [
            "--tables-dir",
            "/tmp/t",
            "--out-dir",
            "/tmp/o",
            "--init-actor",
            "NONE",
            "--init-privq",
            "null",
            "--init-actor-ema",
            "None",
            "--init-privq-ema",
            "NULL",
            "--init-eval-ema",
            "none",
            "--kl-ref-ckpt",
            "Null",
            "--eval-ref-ckpt",
            "none",
        ]
    )
    for attr in (
        "init_actor",
        "init_privq",
        "init_actor_ema",
        "init_privq_ema",
        "init_eval_ema",
        "kl_ref_ckpt",
        "eval_ref_ckpt",
    ):
        assert getattr(parsed, attr) == "", f"{attr} was not normalized: {getattr(parsed, attr)!r}"

    # Guard (b): entropy_explosion ceiling 2.80 ONLY when from_scratch and g < 64.
    def _rules(m: dict[str, Any]) -> set[tuple[str, str]]:
        return {(a["level"], a["rule"]) for a in mod._check_alerts(m)}

    m_ent_265_s1 = {"gen": 1, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.65}
    m_ent_265_s63 = {"gen": 63, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.65}
    m_ent_285_s63 = {"gen": 63, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.85}
    m_ent_265_s64 = {"gen": 64, "from_scratch": True, "actor_stepped": 1.0, "actor/entropy": 2.65}
    m_ent_265_bc = {"gen": 1, "from_scratch": False, "actor_stepped": 1.0, "actor/entropy": 2.65}
    assert ("RED", "entropy_explosion") not in _rules(m_ent_265_s1)
    assert ("RED", "entropy_explosion") not in _rules(m_ent_265_s63)
    assert ("RED", "entropy_explosion") in _rules(m_ent_285_s63)
    assert ("RED", "entropy_explosion") in _rules(m_ent_265_s64)
    assert ("RED", "entropy_explosion") in _rules(m_ent_265_bc)

    # Guard (c): critic_divergence starts at g >= 100 ONLY when from_scratch (else g >= 50).
    m_cd_s50 = {"gen": 50, "from_scratch": True, "critic/q_act_rk4_ce": 1.50}
    m_cd_s99 = {"gen": 99, "from_scratch": True, "critic/q_act_rk4_ce": 1.50}
    m_cd_s100 = {"gen": 100, "from_scratch": True, "critic/q_act_rk4_ce": 1.50}
    m_cd_bc50 = {"gen": 50, "from_scratch": False, "critic/q_act_rk4_ce": 1.50}
    assert ("RED", "critic_divergence") not in _rules(m_cd_s50)
    assert ("RED", "critic_divergence") not in _rules(m_cd_s99)
    assert ("RED", "critic_divergence") in _rules(m_cd_s100)
    assert ("RED", "critic_divergence") in _rules(m_cd_bc50)
    assert math.isfinite(float(out_c1.adv_td[0, 0]))


def test_wave135c_hostile_audit_regressions() -> None:
    """Regression suite for all 4 Wave-135C hostile-audit defects (1 CRITICAL, 1 MAJOR, 2 MINOR)."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=13501)

    # Defect 1a (CRITICAL): valid_bk == True non-chosen slot with old_logp == -inf under BOTH
    # Pure-V (alpha_q=0.0) and DR (alpha_q=0.5), dense [B, 32] & ragged [TC], with cispo_weight=1.0.
    for alpha_q_val in (0.0, 0.5):
        batch_inf, _, _ = _make_dense_batch(
            params,
            cfg,
            b_sz=4,
            seed=13502,
            lc_vals=[4, 5, 4, 3],
            hero_vals=[True, True, True, True],
            target_ratios=[1.4, 0.7, 1.8, 0.9],
            adv_vals=[1.2, -0.9, 0.6, -0.5],
            alpha_q=alpha_q_val,
        )
        old_inf_np = np.array(batch_inf["old_logp"], dtype=np.float32, copy=True)
        ch_np = np.asarray(batch_inf["chosen_local"], dtype=np.int32)
        for b in range(4):
            non_ch = (int(ch_np[b]) + 1) % int(batch_inf["legal_counts"][b])
            old_inf_np[b, non_ch] = -np.inf
        batch_inf["old_logp"] = jnp.asarray(old_inf_np)
        batch_inf["ema_logp"] = jnp.asarray(old_inf_np)
        rag_inf = _dense_to_ragged(batch_inf)

        rl_inf = V72RlConfig(
            clip_lo=0.20,
            clip_hi=0.28,
            cispo_weight=1.0,
            kl_ema_beta=0.0,
            kl_old_beta=0.0,
            b1_weight=0.0,
            b2_weight=0.0,
            rank4_weight=0.0,
            hlgauss_weight=0.0,
            use_q_boost=alpha_q_val > 0.0,
            alpha_q_start=alpha_q_val,
            alpha_q_end=alpha_q_val,
            dr_control_variate=alpha_q_val > 0.0,
        )
        (ld, ad), gd = jax.value_and_grad(
            lambda p, r=rl_inf, b=batch_inf: actor_minibatch_loss(p, cfg, r, **b), has_aux=True
        )(params)
        (lr, ar), gr = jax.value_and_grad(
            lambda p, r=rl_inf, b=rag_inf: actor_minibatch_loss(p, cfg, r, **b), has_aux=True
        )(params)
        assert bool(jnp.isfinite(ld)) and bool(jnp.isfinite(lr))
        assert abs(float(ld) - float(lr)) < 1.0e-5
        assert all(not bool(jnp.isnan(v)) for v in ad.values())
        assert all(not bool(jnp.isnan(v)) for v in ar.values())
        for k_fin in (
            "loss_total",
            "loss_pg",
            "clip_frac",
            "clip_frac_low",
            "clip_frac_high",
            "dual_clip_frac",
            "ratio_dev_mean",
        ):
            assert bool(jnp.isfinite(ad[k_fin])) and bool(jnp.isfinite(ar[k_fin]))
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in gd.values())
        assert all(bool(jnp.all(jnp.isfinite(v))) for v in gr.values())
        for k in params:
            assert float(jnp.max(jnp.abs(gd[k] - gr[k]))) < 1.0e-5

    # Defect 1b (CRITICAL): hero_mask == False inactive row with old_logp[b, chosen] == -inf,
    # adv_td[b] == 0.0, opd_lambda == 0.25, cispo_weight == 1.0 (covers main loss & _pg_logits_loss).
    batch_opd, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=4,
        seed=13503,
        lc_vals=[4, 4, 4, 4],
        hero_vals=[True, True, True, False],
        target_ratios=[1.5, 0.7, 1.1, 1.0],
        adv_vals=[1.0, -0.8, 0.5, 0.0],
        alpha_q=0.0,
    )
    old_opd_np = np.array(batch_opd["old_logp"], dtype=np.float32, copy=True)
    ch_inact = int(batch_opd["chosen_local"][3])
    old_opd_np[3, ch_inact] = -np.inf
    batch_opd["old_logp"] = jnp.asarray(old_opd_np)
    batch_opd["ema_logp"] = jnp.asarray(old_opd_np)
    sigma_star = np.zeros((4, 32), dtype=np.float32)
    sigma_star[:, :4] = 0.25
    rl_opd = V72RlConfig(
        clip_lo=0.20,
        clip_hi=0.28,
        cispo_weight=1.0,
        opd_lambda=0.25,
        opd_loss_scale=0.04,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        rank4_weight=0.0,
        hlgauss_weight=0.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        dr_control_variate=False,
    )
    (l_opd, aux_opd), g_opd = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p,
            cfg,
            rl_opd,
            opd_sigma_star=jnp.asarray(sigma_star),
            opd_hard_mask=jnp.asarray([True, True, False, True]),
            **batch_opd,
        ),
        has_aux=True,
    )(params)
    assert bool(jnp.isfinite(l_opd))
    assert all(bool(jnp.isfinite(v)) for v in aux_opd.values())
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in g_opd.values())
    assert float(aux_opd["opd_g_pg_sq"]) > 0.0

    # Defect 2 (MAJOR): enable_s3_equiv=True, b1_weight>0, nap_shrink_beta=0.25 preserves BOTH
    # exact S3-tying AND exact Frobenius norm on belief.w_b1_red5.
    rng = np.random.default_rng(13504)
    r_dim, w_dim = 16, 32
    base_slice = rng.normal(0.0, 0.2, (r_dim, w_dim)).astype(np.float32)
    s3_red5 = np.concatenate([base_slice, base_slice, base_slice], axis=0)
    s3_init_p = {
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.2, (64, w_dim)), dtype=jnp.float32),
        "belief.w_b1_red5": jnp.asarray(s3_red5, dtype=jnp.float32),
    }
    s3_init_n = extract_frob_norms_jax(s3_init_p)
    s3_drifted = {k: v * 2.2 for k, v in s3_init_p.items()}

    dev = jax.devices()[0]
    stub_s3: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub_s3.actor_cfg = V72ModelConfig(**{**cfg.__dict__, "enable_s3_equiv": True})
    stub_s3.privq_cfg = V72ModelConfig(
        **{**cfg.__dict__, "is_priv_qcritic": True, "enable_s3_equiv": True}
    )
    stub_s3.rl_cfg = V72RlConfig(
        nap_every=1,
        nap_target="actor",
        nap_shrink_beta=0.25,
        b1_weight=0.10,
        b2_weight=0.0,
        skip_actor_value_head=True,
    )
    stub_s3._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub_s3._nap_project_actor_fn = None
    stub_s3._nap_project_privq_fn = None

    nap_s3_fn = Hydra3TpuTrainer._get_nap_project_fn(stub_s3, is_privq=False)
    out_s3 = nap_s3_fn(
        {k: jnp.array(v, copy=True) for k, v in s3_drifted.items()},
        s3_init_n,
        jax.random.PRNGKey(135),
    )
    w_r5 = out_s3["belief.w_b1_red5"]
    ratio_r5 = float(safe_frob_norm_jax(w_r5)) / float(s3_init_n["belief.w_b1_red5"])
    assert abs(ratio_r5 - 1.0) < 1.0e-5, f"belief.w_b1_red5 norm ratio drifted: {ratio_r5}"
    sl0, sl1, sl2 = w_r5[0:r_dim], w_r5[r_dim : 2 * r_dim], w_r5[2 * r_dim : 3 * r_dim]
    assert bool(jnp.array_equal(sl0, sl1)) and bool(jnp.array_equal(sl0, sl2))

    # Defect 3 (MINOR): verify stage_gen modulo cadence in trainer package (not global gen modulo).
    trainer_dir = _TPU_ROOT / "hydra3_tpu" / "trainer"
    trainer_src = "\n".join(
        src_path.read_text(encoding="utf-8") for src_path in sorted(trainer_dir.rglob("*.py"))
    )
    trainer_src = trainer_src.replace('ctx["stage_gen"]', "stage_gen").replace(
        'ctx["rl_cfg"]', "rl_cfg"
    )
    assert "(stage_gen % rl_cfg.nap_every == 0)" in trainer_src
    assert "(gen % rl_cfg.nap_every == 0)" not in trainer_src

    # Defect 4 (MINOR): Pure-V PrivQ excludes dead scorer.* leaves under nap_shrink_beta > 0.
    privq_init_p = {
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.2, (64, w_dim)), dtype=jnp.float32),
        "critic.w_in": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
        "scorer.w_glob": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
        "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.25, (w_dim,)), dtype=jnp.float32),
        "scorer.w_q_rank4": jnp.asarray(rng.normal(0.0, 0.25, (4, w_dim)), dtype=jnp.float32),
    }
    privq_init_n = extract_frob_norms_jax(privq_init_p)
    privq_drifted = {k: v * 2.0 for k, v in privq_init_p.items()}
    stub_pq: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub_pq.actor_cfg = cfg
    stub_pq.privq_cfg = V72ModelConfig(**{**cfg.__dict__, "is_priv_qcritic": True})
    stub_pq.rl_cfg = V72RlConfig(
        nap_every=1,
        nap_target="critic",
        nap_shrink_beta=0.25,
        use_q_boost=False,
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
    )
    stub_pq._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub_pq._nap_project_actor_fn = None
    stub_pq._nap_project_privq_fn = None

    nap_pq_fn = Hydra3TpuTrainer._get_nap_project_fn(stub_pq, is_privq=True)
    out_pq = nap_pq_fn(
        {k: jnp.array(v, copy=True) for k, v in privq_drifted.items()},
        privq_init_n,
        jax.random.PRNGKey(270),
    )
    for k, v_d in privq_drifted.items():
        if k.startswith("scorer."):
            assert bool(jnp.array_equal(out_pq[k], v_d)), f"dead PrivQ leaf moved: {k}"
    assert (
        abs(
            float(safe_frob_norm_jax(out_pq["layers.0.w_qgkv"]))
            - float(privq_init_n["layers.0.w_qgkv"])
        )
        < 1.0e-5
    )
    assert (
        abs(float(safe_frob_norm_jax(out_pq["critic.w_in"])) - float(privq_init_n["critic.w_in"]))
        < 1.0e-5
    )
