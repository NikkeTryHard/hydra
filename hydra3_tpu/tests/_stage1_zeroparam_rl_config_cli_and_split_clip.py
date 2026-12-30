from __future__ import annotations

try:
    from _stage1_zeroparam_rl_common import (
        DEFAULT_READOUT_KEYS,
        Any,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _aggregate_actor_aux_host,
        _assert_raises_ve,
        _dense_to_ragged,
        _load_train_tpu_v72_module,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        apply_nap_and_readout_cap_jax,
        extract_frob_norms_jax,
        forward_model,
        init_model_params,
        jax,
        jnp,
        np,
        safe_frob_norm_jax,
    )
except ModuleNotFoundError:
    from tests._stage1_zeroparam_rl_common import (
        DEFAULT_READOUT_KEYS,
        Any,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _aggregate_actor_aux_host,
        _assert_raises_ve,
        _dense_to_ragged,
        _load_train_tpu_v72_module,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        apply_nap_and_readout_cap_jax,
        extract_frob_norms_jax,
        forward_model,
        init_model_params,
        jax,
        jnp,
        np,
        safe_frob_norm_jax,
    )


def test_config_and_cli_defaults_and_validation() -> None:
    """Verify exact Stage-1 V72RlConfig defaults, validation, and train_tpu_v72 CLI parsing."""
    cfg = V72RlConfig()
    assert cfg.gae_lambda_critic == 1.0
    assert cfg.cispo_weight == 0.0
    assert cfg.cispo_eps_lo == -1.0
    assert cfg.cispo_eps_hi == -1.0
    assert cfg.nap_every == 0
    assert cfg.nap_target == "actor"
    assert cfg.nap_shrink_beta == 0.0
    assert cfg.nap_start_gen == 0

    _assert_raises_ve(V72RlConfig, gae_lambda_critic=1.1, match="gae_lambda_critic")
    _assert_raises_ve(V72RlConfig, cispo_weight=-0.1, match="cispo_weight")
    _assert_raises_ve(V72RlConfig, cispo_eps_lo=0.0, match="cispo_eps_lo")
    _assert_raises_ve(V72RlConfig, cispo_eps_lo=1.0, match="cispo_eps_lo")
    _assert_raises_ve(V72RlConfig, cispo_weight=0.5, use_hbspo=True, match="use_hbspo")
    _assert_raises_ve(V72RlConfig, nap_every=-1, match="nap_every")
    _assert_raises_ve(V72RlConfig, nap_target="unknown", match="nap_target")
    _assert_raises_ve(V72RlConfig, nap_shrink_beta=1.0, match="nap_shrink_beta")
    _assert_raises_ve(V72RlConfig, nap_start_gen=-2, match="nap_start_gen")
    _assert_raises_ve(V72RlConfig, nap_every=1, enable_hyperball=True, match="enable_hyperball")
    _assert_raises_ve(
        V72RlConfig, nap_every=1, actor_gpa_mu_x=0.98, actor_gpa_mu_y=0.65, match="Smooth GPA"
    )

    mod = _load_train_tpu_v72_module()
    base_argv = ["--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
    a_def = mod.parse_args(base_argv)
    assert a_def.gae_lambda_critic == 1.0
    assert a_def.cispo_weight == 0.0
    assert a_def.cispo_eps_lo == -1.0
    assert a_def.cispo_eps_hi == -1.0
    assert a_def.nap_every == 0
    assert a_def.nap_target == "actor"
    assert a_def.nap_shrink_beta == 0.0
    assert a_def.nap_start_gen == 0

    a_custom = mod.parse_args(
        base_argv
        + [
            "--gae-lambda-critic",
            "0.95",
            "--cispo-weight",
            "0.5",
            "--cispo-eps-lo",
            "0.15",
            "--cispo-eps-hi",
            "0.25",
            "--nap-every",
            "16",
            "--nap-target",
            "both",
            "--nap-shrink-beta",
            "0.05",
            "--nap-start-gen",
            "32",
        ]
    )
    assert a_custom.gae_lambda_critic == 0.95
    assert a_custom.cispo_weight == 0.5
    assert a_custom.cispo_eps_lo == 0.15
    assert a_custom.cispo_eps_hi == 0.25
    assert a_custom.nap_every == 16
    assert a_custom.nap_target == "both"
    assert a_custom.nap_shrink_beta == 0.05
    assert a_custom.nap_start_gen == 32

    _assert_raises_ve(
        mod.parse_args, base_argv + ["--cispo-weight", "1.0", "--use-hbspo"], match="use-hbspo"
    )
    _assert_raises_ve(
        mod.parse_args,
        base_argv + ["--nap-every", "4", "--enable-hyperball"],
        match="enable-hyperball",
    )


def test_cispo_default_off_parity_gradient_identity_and_dr() -> None:
    """Verify bit-exact cispo_weight=0 parity, nonzero clipped-ratio CISPO grad, blend & DR."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=13401)

    rl_base = V72RlConfig(
        clip_lo=0.20,
        clip_hi=0.28,
        dual_clip=2.0,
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

    # 1. All-clipped large-ratio batch (r=2.0 > 1.28 with adv > 0, and r=0.5 < 0.80 with adv < 0)
    # plus inactive lc=1 and hero=False rows and -inf padded invalid old_logp.
    ratios_clip = [2.0, 1.9, 0.5, 0.45, 2.0, 2.0]
    advs_clip = [1.5, 0.8, -1.2, -0.9, 2.0, 1.0]
    batch_clip, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=6,
        seed=13402,
        lc_vals=[4, 5, 4, 4, 4, 1],
        hero_vals=[True, True, True, True, False, True],
        target_ratios=ratios_clip,
        adv_vals=advs_clip,
        alpha_q=0.0,
        poison_invalid_old_lp=True,
    )

    # Bit-exact default-off parity: cispo_weight=0.0 with explicit eps still does zero CISPO work.
    rl_off_explicit = V72RlConfig(
        **{**rl_base.__dict__, "cispo_weight": 0.0, "cispo_eps_lo": 0.10, "cispo_eps_hi": 0.10}
    )
    (l0, aux0), g0 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_base, **batch_clip), has_aux=True
    )(params)
    (l0b, aux0b), g0b = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_off_explicit, **batch_clip), has_aux=True
    )(params)
    assert bool(jnp.array_equal(l0, l0b))
    for k in aux0:
        assert bool(jnp.array_equal(aux0[k], aux0b[k])), f"aux mismatch on {k}"
    for k in params:
        assert bool(jnp.array_equal(g0[k], g0b[k])), f"grad mismatch on {k}"

    # Under standard PPO (dual_clip=0.0 so negative-adv rows stay clipped at 1-eps_lo without
    # triggering dual clip floor), EVERY active row is clipped -> exact 0.0 policy gradient!
    rl_ppo_nocap = V72RlConfig(**{**rl_base.__dict__, "dual_clip": 0.0})
    rl_cispo_full = V72RlConfig(**{**rl_ppo_nocap.__dict__, "cispo_weight": 1.0})
    rl_cispo_half = V72RlConfig(**{**rl_ppo_nocap.__dict__, "cispo_weight": 0.5})
    rl_cispo_blend = V72RlConfig(**{**rl_ppo_nocap.__dict__, "cispo_weight": 0.35})

    (l_ppo, _aux_ppo), g_ppo = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_ppo_nocap, **batch_clip), has_aux=True
    )(params)
    (l_cis, aux_cis), g_cis = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_full, **batch_clip), has_aux=True
    )(params)
    (l_half, _), g_half = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_half, **batch_clip), has_aux=True
    )(params)
    (l_bld, _), g_bld = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_blend, **batch_clip), has_aux=True
    )(params)

    max_ppo_grad = max(float(jnp.max(jnp.abs(v))) for v in g_ppo.values())
    max_cis_grad = max(float(jnp.max(jnp.abs(v))) for v in g_cis.values())
    assert max_ppo_grad == 0.0
    assert max_cis_grad > 1.0e-3
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in g_cis.values())
    assert float(aux_cis["dual_clip_frac"]) == 0.0
    assert abs(float(l_half) - (0.5 * float(l_ppo) + 0.5 * float(l_cis))) < 1.0e-6
    assert abs(float(l_bld) - (0.65 * float(l_ppo) + 0.35 * float(l_cis))) < 1.0e-6
    for k in params:
        # Power-of-two weight 0.5 shifts only BF16 exponent -> exact <1e-6 gradient identity.
        assert float(jnp.max(jnp.abs(g_half[k] - (0.5 * g_ppo[k] + 0.5 * g_cis[k])))) < 1.0e-6
        expected_g = 0.65 * g_ppo[k] + 0.35 * g_cis[k]
        l2_exp = float(jnp.linalg.norm(expected_g))
        if l2_exp > 1.0e-7:
            assert float(jnp.linalg.norm(g_bld[k] - expected_g)) / l2_exp < 1.5e-2
        else:
            assert float(jnp.max(jnp.abs(g_bld[k] - expected_g))) < 1.0e-6

    # Exact CISPO gradient identity vs analytic stop_gradient(clip(r, r_lo, r_hi)) * logp * adv
    # directly through scorer.w_out.
    def _ref_cispo_loss(p: dict[str, jax.Array]) -> jax.Array:
        out_f = forward_model(
            p,
            cfg,
            batch_clip["tokens_bf16"],
            events_u32=batch_clip["events_u32"],
            event_lens=batch_clip["event_lens"],
            desc_bk=batch_clip["desc_bk"],
            legal_counts=batch_clip["legal_counts"],
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
        )
        assert out_f.action_logits is not None
        lcs = batch_clip["legal_counts"].astype(jnp.int32)
        valid = jnp.arange(32, dtype=jnp.int32)[None, :] < lcs[:, None]
        lp = jnp.where(valid, jax.nn.log_softmax(jnp.where(valid, out_f.action_logits, -1e30)), 0.0)
        ch_m = jnp.arange(32, dtype=jnp.int32)[None, :] == batch_clip["chosen_local"][:, None]
        ch_lp = jnp.sum(jnp.where(ch_m & valid, lp, 0.0), axis=-1)
        ch_old = jnp.sum(
            jnp.where(ch_m & valid, jnp.where(valid, batch_clip["old_logp"], 0.0), 0.0), axis=-1
        )
        r = jnp.exp(jnp.clip(ch_lp - ch_old, -20.0, 20.0))
        act = (lcs >= 2) & batch_clip["hero_mask"]
        adv = batch_clip["adv_td"]
        w_is = jax.lax.stop_gradient(jnp.clip(r, 1.0 - 0.20, 1.0 + 0.28))
        return -jnp.sum(jnp.where(act, w_is * ch_lp * adv, 0.0)) / jnp.sum(act.astype(jnp.float32))

    g_ref = jax.grad(_ref_cispo_loss)(params)
    for k in params:
        assert float(jnp.max(jnp.abs(g_cis[k] - g_ref[k]))) < 1.0e-5, f"CISPO grad drift on {k}"

    # Value-alignment check: at r == 1.0, loss_pg with cispo_weight=1.0 equals PPO loss_pg.
    batch_onpol, _, _ = _make_dense_batch(
        params, cfg, b_sz=4, seed=13403, lc_vals=[4, 4, 4, 4], target_ratios=None
    )
    _, aux_on_ppo = actor_minibatch_loss(params, cfg, rl_ppo_nocap, **batch_onpol)
    _, aux_on_cis = actor_minibatch_loss(params, cfg, rl_cispo_full, **batch_onpol)
    assert abs(float(aux_on_ppo["loss_pg"]) - float(aux_on_cis["loss_pg"])) < 1.0e-6

    # Explicit cispo_eps_lo / cispo_eps_hi override clip_lo / clip_hi.
    rl_cispo_tight = V72RlConfig(
        **{**rl_cispo_full.__dict__, "cispo_eps_lo": 0.05, "cispo_eps_hi": 0.05}
    )
    (_, aux_tight), g_tight = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_cispo_tight, **batch_clip), has_aux=True
    )(params)
    assert float(jnp.max(jnp.abs(g_tight["scorer.w_out"] - g_cis["scorer.w_out"]))) > 1.0e-4
    assert abs(float(aux_tight["clip_frac"]) - 1.0) < 1.0e-6

    # Dense [B, 32] vs Ragged [TC] parity with DR control variate active (alpha_q=0.5).
    batch_dr, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=6,
        seed=13404,
        lc_vals=[4, 5, 3, 4, 5, 1],
        hero_vals=[True, True, True, True, False, True],
        target_ratios=[1.5, 0.7, 1.05, 0.95, 1.8, 1.0],
        adv_vals=[1.0, -0.8, 0.5, -0.4, 2.0, 0.3],
        alpha_q=0.5,
    )
    rag_dr = _dense_to_ragged(batch_dr)
    rl_dr_cispo = V72RlConfig(
        **{
            **rl_ppo_nocap.__dict__,
            "dr_control_variate": True,
            "use_q_boost": True,
            "alpha_q_start": 0.5,
            "alpha_q_end": 0.5,
            "cispo_weight": 0.6,
        }
    )
    (ld, ad), gd = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_dr_cispo, **batch_dr), has_aux=True
    )(params)
    (lr, ar), gr = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_dr_cispo, **rag_dr), has_aux=True
    )(params)
    assert abs(float(ld) - float(lr)) < 1.0e-5
    for k in ("clip_frac", "clip_frac_low", "clip_frac_high", "loss_pg"):
        assert abs(float(ad[k]) - float(ar[k])) < 1.0e-6
    for k in params:
        assert float(jnp.max(jnp.abs(gd[k] - gr[k]))) < 1.0e-5


def test_split_clip_frac_low_and_high_telemetry_consistency() -> None:
    """Verify signed PPO/DAPO vs unsigned CISPO split clip_frac_low / clip_frac_high telemetry."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=13405)
    # 5 active rows covering all 4 ratio-vs-adv quadrants + 1 unclipped row, plus 1 inactive row.
    # clip_lo=0.20 (r_lo=0.80), clip_hi=0.28 (r_hi=1.28):
    # row 0: r=0.60 (<0.80), adv=-1.0  -> PPO low=True,  high=False | CISPO low=True,  high=False
    # row 1: r=0.60 (<0.80), adv=+1.0  -> PPO low=False, high=False | CISPO low=True,  high=False
    # row 2: r=1.60 (>1.28), adv=+1.0  -> PPO low=False, high=True  | CISPO low=False, high=True
    # row 3: r=1.60 (>1.28), adv=-1.0  -> PPO low=False, high=False | CISPO low=False, high=True
    # row 4: r=1.00 (in),    adv=+1.0  -> PPO low=False, high=False | CISPO low=False, high=False
    # row 5: hero=False (ignored despite r=2.0)
    batch, _, _ = _make_dense_batch(
        params,
        cfg,
        b_sz=6,
        seed=13406,
        lc_vals=[4, 4, 4, 4, 4, 4],
        hero_vals=[True, True, True, True, True, False],
        target_ratios=[0.60, 0.60, 1.60, 1.60, 1.00, 2.00],
        adv_vals=[-1.0, 1.0, 1.0, -1.0, 1.0, 1.0],
    )
    rag = _dense_to_ragged(batch)
    rl_ppo = V72RlConfig(
        clip_lo=0.20,
        clip_hi=0.28,
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
    )
    rl_cispo = V72RlConfig(**{**rl_ppo.__dict__, "cispo_weight": 1.0})

    _, aux_ppo_d = actor_minibatch_loss(params, cfg, rl_ppo, **batch)
    _, aux_ppo_r = actor_minibatch_loss(params, cfg, rl_ppo, **rag)
    assert abs(float(aux_ppo_d["clip_frac"]) - 0.8) < 1.0e-6
    assert abs(float(aux_ppo_d["clip_frac_low"]) - 0.2) < 1.0e-6
    assert abs(float(aux_ppo_d["clip_frac_high"]) - 0.2) < 1.0e-6
    assert (
        float(aux_ppo_d["clip_frac_low"]) + float(aux_ppo_d["clip_frac_high"])
        <= float(aux_ppo_d["clip_frac"]) + 1.0e-6
    )
    for k in ("clip_frac", "clip_frac_low", "clip_frac_high"):
        assert abs(float(aux_ppo_d[k]) - float(aux_ppo_r[k])) < 1.0e-6

    _, aux_cis_d = actor_minibatch_loss(params, cfg, rl_cispo, **batch)
    _, aux_cis_r = actor_minibatch_loss(params, cfg, rl_cispo, **rag)
    assert abs(float(aux_cis_d["clip_frac"]) - 0.8) < 1.0e-6
    assert abs(float(aux_cis_d["clip_frac_low"]) - 0.4) < 1.0e-6
    assert abs(float(aux_cis_d["clip_frac_high"]) - 0.4) < 1.0e-6
    assert (
        abs(
            (float(aux_cis_d["clip_frac_low"]) + float(aux_cis_d["clip_frac_high"]))
            - float(aux_cis_d["clip_frac"])
        )
        < 1.0e-6
    )
    assert float(aux_cis_d["dual_clip_frac"]) == 0.0
    for k in ("clip_frac", "clip_frac_low", "clip_frac_high"):
        assert abs(float(aux_cis_d[k]) - float(aux_cis_r[k])) < 1.0e-6

    agg = _aggregate_actor_aux_host(
        [
            {"clip_frac": 0.8, "clip_frac_low": 0.2, "clip_frac_high": 0.4},
            {"clip_frac": 0.4, "clip_frac_low": 0.0, "clip_frac_high": 0.2},
        ],
        ppo_epochs=1,
        num_minibatches=2,
    )
    assert abs(agg["clip_frac_low"] - 0.1) < 1.0e-6
    assert abs(agg["clip_frac_high"] - 0.3) < 1.0e-6


def test_nap_readout_keys_exclude_prefixes_and_trainer_state_roundtrip() -> None:
    """Verify w_q_rank4* readout classification, exclude_prefixes under shrink_beta>0 & trainer hook."""
    for rk in ("w_q_rank4", "w_q_rank4_opp", "w_q_pub_rank4"):
        assert rk in DEFAULT_READOUT_KEYS

    rng = np.random.default_rng(13407)
    init_p = {
        "layers.0.w_qgkv": jnp.asarray(rng.normal(0.0, 0.2, (64, 32)), dtype=jnp.float32),
        "scorer.w_glob": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "scorer.w_out": jnp.asarray(rng.normal(0.0, 0.25, (32,)), dtype=jnp.float32),
        "scorer.w_q_rank4": jnp.asarray(rng.normal(0.0, 0.25, (4, 32)), dtype=jnp.float32),
        "scorer.w_q_rank4_opp": jnp.asarray(rng.normal(0.0, 0.25, (12, 32)), dtype=jnp.float32),
        "scorer.w_q_pub_rank4": jnp.asarray(rng.normal(0.0, 0.25, (4, 32)), dtype=jnp.float32),
        "critic.w_in": jnp.asarray(rng.normal(0.0, 0.2, (32, 32)), dtype=jnp.float32),
        "critic.w_rank4": jnp.asarray(rng.normal(0.0, 0.2, (16, 32)), dtype=jnp.float32),
        "critic.w_hlgauss": jnp.asarray(rng.normal(0.0, 0.2, (21, 32)), dtype=jnp.float32),
        "belief.w_b1_seat": jnp.asarray(rng.normal(0.0, 0.2, (16, 32)), dtype=jnp.float32),
        "belief.w_b2_wait": jnp.asarray(rng.normal(0.0, 0.2, (3, 32)), dtype=jnp.float32),
        "belief.w_b2_danger": jnp.asarray(rng.normal(0.0, 0.2, (3, 32)), dtype=jnp.float32),
    }
    init_n = extract_frob_norms_jax(init_p)
    drifted = {k: v * 2.5 for k, v in init_p.items()}

    # readout_max_norm=None leaves ALL readout heads (including w_q_rank4*) untouched while
    # projecting 2D trunk weights back to exact init_norms.
    proj = apply_nap_and_readout_cap_jax(drifted, init_n, readout_max_norm=None)
    for k_ro in (
        "scorer.w_out",
        "scorer.w_q_rank4",
        "scorer.w_q_rank4_opp",
        "scorer.w_q_pub_rank4",
        "critic.w_rank4",
        "critic.w_hlgauss",
        "belief.w_b2_wait",
        "belief.w_b2_danger",
    ):
        assert bool(jnp.array_equal(proj[k_ro], drifted[k_ro])), f"readout altered: {k_ro}"
    for k_tr in ("layers.0.w_qgkv", "scorer.w_glob", "critic.w_in", "belief.w_b1_seat"):
        assert abs(float(safe_frob_norm_jax(proj[k_tr])) - float(init_n[k_tr])) < 1.0e-5

    # exclude_prefixes=("belief.", "critic.") prevents ANY perturbation even with shrink_beta > 0.
    proj_ex = apply_nap_and_readout_cap_jax(
        drifted,
        init_n,
        readout_max_norm=None,
        exclude_prefixes=("belief.", "critic."),
        shrink_beta=0.25,
        rng_key=jax.random.PRNGKey(134),
    )
    for k, v_d in drifted.items():
        if k.startswith(("belief.", "critic.")):
            assert bool(jnp.array_equal(proj_ex[k], v_d)), f"frozen leaf moved: {k}"
    assert (
        abs(
            float(safe_frob_norm_jax(proj_ex["layers.0.w_qgkv"])) - float(init_n["layers.0.w_qgkv"])
        )
        < 1.0e-5
    )
    assert not bool(jnp.allclose(proj_ex["layers.0.w_qgkv"], proj["layers.0.w_qgkv"]))

    # Passing "belief." / "critic." via exclude_key_substrings also guards frozen readouts.
    proj_sub = apply_nap_and_readout_cap_jax(
        drifted,
        init_n,
        readout_max_norm=None,
        exclude_key_substrings=("embed", "emb", "belief.", "critic."),
        shrink_beta=0.25,
        rng_key=jax.random.PRNGKey(134),
    )
    for k, v_d in drifted.items():
        if k.startswith(("belief.", "critic.")):
            assert bool(jnp.array_equal(proj_sub[k], v_d)), f"frozen sub leaf moved: {k}"

    # Verify trainer helper methods directly (donated JIT + frozen-head exclusion + norm roundtrip).
    stub: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub.actor_cfg = _tiny_actor_cfg()
    stub.privq_cfg = V72ModelConfig(**{**stub.actor_cfg.__dict__, "is_priv_qcritic": True})
    stub.rl_cfg = V72RlConfig(
        nap_every=1,
        nap_target="actor",
        nap_shrink_beta=0.1,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
    )
    dev = jax.devices()[0]
    stub._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub._actor_nap_init_norms = None
    stub._privq_nap_init_norms = None
    stub._nap_project_actor_fn = None
    stub._nap_project_privq_fn = None

    norms_d = Hydra3TpuTrainer._ensure_nap_init_norms(stub, None, init_p)
    stub._actor_nap_init_norms = norms_d
    exported = {k: float(v) for k, v in stub._actor_nap_init_norms.items()}
    stub._actor_nap_init_norms = None
    Hydra3TpuTrainer.set_nap_init_norms(stub, actor_norms=exported, force=True)
    assert stub._actor_nap_init_norms is not None
    assert all(abs(float(stub._actor_nap_init_norms[k]) - exported[k]) < 1.0e-6 for k in exported)

    nap_fn = Hydra3TpuTrainer._get_nap_project_fn(stub, is_privq=False)
    drifted_copy = {k: jnp.array(v, copy=True) for k, v in drifted.items()}
    out_tr = nap_fn(drifted_copy, stub._actor_nap_init_norms, jax.random.PRNGKey(9))
    for k, v_d in drifted.items():
        if k.startswith(("belief.", "critic.")):
            assert bool(jnp.array_equal(out_tr[k], v_d))
    assert (
        abs(float(safe_frob_norm_jax(out_tr["layers.0.w_qgkv"])) - float(init_n["layers.0.w_qgkv"]))
        < 1.0e-5
    )
