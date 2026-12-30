from __future__ import annotations

try:
    from _stage1_zeroparam_rl_common import (
        Any,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _assert_raises_ve,
        _load_train_tpu_v72_module,
        _tiny_actor_cfg,
        apply_singular_clip_jax,
        extract_frob_norms_jax,
        init_model_params,
        jax,
        jnp,
        np,
        safe_frob_norm_jax,
    )
except ModuleNotFoundError:
    from tests._stage1_zeroparam_rl_common import (
        Any,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _assert_raises_ve,
        _load_train_tpu_v72_module,
        _tiny_actor_cfg,
        apply_singular_clip_jax,
        extract_frob_norms_jax,
        init_model_params,
        jax,
        jnp,
        np,
        safe_frob_norm_jax,
    )


def test_singular_clip_default_off_5m_clean_kappa_and_trainer_hook() -> None:
    """Verify SingularClip default-off validation, 5m_clean 35-matrix kappa<=4.0, and trainer hook."""
    # 1. Config & CLI defaults and validation.
    cfg_def = V72RlConfig()
    assert cfg_def.singular_clip_every == 0
    assert cfg_def.singular_clip_cmax == 2.0
    _assert_raises_ve(V72RlConfig, singular_clip_every=-1, match="singular_clip_every")
    _assert_raises_ve(V72RlConfig, singular_clip_cmax=0.99, match="singular_clip_cmax")
    _assert_raises_ve(
        V72RlConfig, singular_clip_every=64, enable_hyperball=True, match="enable_hyperball"
    )
    _assert_raises_ve(
        V72RlConfig,
        singular_clip_every=64,
        actor_gpa_mu_x=0.98,
        actor_gpa_mu_y=0.65,
        match="Smooth GPA",
    )

    mod = _load_train_tpu_v72_module()
    base_argv = ["--tables-dir", "/tmp/t", "--out-dir", "/tmp/o"]
    a_def = mod.parse_args(base_argv)
    assert a_def.singular_clip_every == 0 and a_def.singular_clip_cmax == 2.0
    a_on = mod.parse_args(
        base_argv + ["--singular-clip-every", "64", "--singular-clip-cmax", "2.5"]
    )
    assert a_on.singular_clip_every == 64 and a_on.singular_clip_cmax == 2.5
    _assert_raises_ve(
        mod.parse_args,
        base_argv + ["--singular-clip-every", "64", "--enable-hyperball"],
        match="enable-hyperball",
    )

    # 2. Full 5m_clean Actor (102 tensors) anisotropic collapse -> all 35 projected 2D trunk
    # matrices satisfy kappa <= c_max^2 = 4.0 while readouts & excluded belief./critic. stay bit-identical.
    actor_5m_cfg = V72ModelConfig.from_preset("5m_clean", is_priv_qcritic=False)
    p_5m = init_model_params(actor_5m_cfg, seed=13601)
    assert len(p_5m) == 102
    # Add PrivQ readout keys + an exact zero 2D leaf + an extreme 1e20 matrix to cover all edge cases.
    rng = np.random.default_rng(13602)
    aniso_p: dict[str, jax.Array] = {}
    for k, v in p_5m.items():
        if v.ndim == 2:
            # Make every 2D leaf strongly ill-conditioned (rank-1 spike + tiny floor).
            u_col = jnp.asarray(rng.normal(0.0, 1.0, (v.shape[0], 1)), dtype=jnp.float32)
            v_row = jnp.asarray(rng.normal(0.0, 1.0, (1, v.shape[1])), dtype=jnp.float32)
            aniso_p[k] = (v.astype(jnp.float32) * 1.0e-3 + 5.0 * (u_col @ v_row)).astype(v.dtype)
        else:
            aniso_p[k] = v
    aniso_p["scorer.w_q_rank4"] = jnp.asarray(rng.normal(0.0, 5.0, (4, 256)), dtype=jnp.float32)
    aniso_p["scorer.w_q_rank4_opp"] = jnp.asarray(
        rng.normal(0.0, 5.0, (12, 256)), dtype=jnp.float32
    )
    aniso_p["scorer.w_q_pub_rank4"] = jnp.asarray(rng.normal(0.0, 5.0, (4, 256)), dtype=jnp.float32)
    aniso_p["scorer.w_zero_init"] = jnp.zeros((16, 16), dtype=jnp.float32)
    aniso_p["layers.0.w_huge"] = jnp.full((8, 8), 1.0e20, dtype=jnp.float32)

    clipped = apply_singular_clip_jax(
        aniso_p,
        c_max=2.0,
        exclude_prefixes=("belief.", "critic."),
    )
    n_projected_5m = 0
    for k, orig in aniso_p.items():
        out_v = clipped[k]
        assert out_v.dtype == orig.dtype and bool(jnp.all(jnp.isfinite(out_v)))
        if k in p_5m and (not bool(jnp.array_equal(out_v, orig))):
            n_projected_5m += 1
            s_vals = np.linalg.svd(np.asarray(out_v, dtype=np.float32), compute_uv=False)
            assert float(s_vals[0]) <= 2.0 + 1.0e-4, f"{k} s_max={s_vals[0]}"
            assert float(s_vals[-1]) >= 0.5 - 1.0e-4, f"{k} s_min={s_vals[-1]}"
            assert float(s_vals[0] / s_vals[-1]) <= 4.0 + 1.0e-3, f"{k} kappa too high"
    assert n_projected_5m == 35, (
        f"Expected 35 projected 5m_clean trunk 2D matrices, got {n_projected_5m}"
    )

    # Readouts, excluded belief./critic., embeddings, 1D norms, biases, and exact zero 2D stay bit-identical.
    for k_keep in (
        "scorer.w_out",
        "critic.w_in",
        "critic.w_rank4",
        "critic.w_hlgauss",
        "scorer.w_q_rank4",
        "scorer.w_q_rank4_opp",
        "scorer.w_q_pub_rank4",
        "belief.w_b1_seat",
        "belief.w_b1_red5",
        "belief.w_b2_wait",
        "belief.w_b2_danger",
        "stem.pos_emb",
        "event_gru.emb_table",
        "layers.0.b_graph",
        "scorer.w_zero_init",
    ):
        assert bool(jnp.array_equal(clipped[k_keep], aniso_p[k_keep])), (
            f"untouched leaf changed: {k_keep}"
        )
    s_huge = np.linalg.svd(
        np.asarray(clipped["layers.0.w_huge"], dtype=np.float32), compute_uv=False
    )
    assert float(s_huge[0]) <= 2.0 + 1.0e-4 and float(s_huge[-1]) >= 0.5 - 1.0e-4

    # 3. Trainer donated JIT hook: SingularClip before NaP preserves BOTH kappa<=4.0 AND exact NaP norm,
    # preserves S3 tying on belief.w_b1_red5, and skips dead PrivQ scorer.* under Pure-V.
    tiny_cfg = _tiny_actor_cfg()
    dev = jax.devices()[0]
    w_dim = 32
    r_dim = 8
    base_sl = rng.normal(0.0, 0.2, (r_dim, w_dim)).astype(np.float32)
    small_p = {
        "layers.0.w_qgkv": jnp.asarray(
            rng.normal(0.0, 1e-3, (64, w_dim))
            + 6.0 * rng.normal(0.0, 1.0, (64, 1)) @ rng.normal(0.0, 1.0, (1, w_dim)),
            dtype=jnp.float32,
        ),
        "belief.w_b1_red5": jnp.asarray(
            np.concatenate([base_sl, base_sl, base_sl], axis=0), dtype=jnp.float32
        ),
        "critic.w_in": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
        "scorer.w_glob": jnp.asarray(rng.normal(0.0, 0.2, (w_dim, w_dim)), dtype=jnp.float32),
    }
    small_n = extract_frob_norms_jax(small_p)

    stub: Any = Hydra3TpuTrainer.__new__(Hydra3TpuTrainer)
    stub.actor_cfg = V72ModelConfig(**{**tiny_cfg.__dict__, "enable_s3_equiv": True})
    stub.privq_cfg = V72ModelConfig(**{**tiny_cfg.__dict__, "is_priv_qcritic": True})
    stub.rl_cfg = V72RlConfig(
        nap_every=1,
        singular_clip_every=1,
        singular_clip_cmax=2.0,
        b1_weight=0.10,
        b2_weight=0.0,
        skip_actor_value_head=True,
        use_q_boost=False,
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
    )
    stub._sharding = jax.sharding.SingleDeviceSharding(dev)
    stub._nap_project_actor_fn = None
    stub._nap_project_privq_fn = None
    stub._singular_clip_actor_fn = None
    stub._singular_clip_privq_fn = None

    sclip_a = Hydra3TpuTrainer._get_singular_clip_fn(stub, is_privq=False)
    nap_a = Hydra3TpuTrainer._get_nap_project_fn(stub, is_privq=False)
    out_sc = sclip_a({k: jnp.array(v, copy=True) for k, v in small_p.items()})
    out_both = nap_a(out_sc, small_n)
    s_qgkv = np.linalg.svd(
        np.asarray(out_both["layers.0.w_qgkv"], dtype=np.float32), compute_uv=False
    )
    assert float(s_qgkv[0] / s_qgkv[-1]) <= 4.0 + 1.0e-3
    assert (
        abs(
            float(safe_frob_norm_jax(out_both["layers.0.w_qgkv"]))
            / float(small_n["layers.0.w_qgkv"])
            - 1.0
        )
        < 1.0e-5
    )
    r5 = out_both["belief.w_b1_red5"]
    assert bool(jnp.array_equal(r5[:r_dim], r5[r_dim : 2 * r_dim]))
    assert bool(jnp.array_equal(r5[:r_dim], r5[2 * r_dim : 3 * r_dim]))
    assert bool(jnp.array_equal(out_both["critic.w_in"], small_p["critic.w_in"]))

    sclip_q = Hydra3TpuTrainer._get_singular_clip_fn(stub, is_privq=True)
    out_q = sclip_q({k: jnp.array(v, copy=True) for k, v in small_p.items()})
    assert bool(jnp.array_equal(out_q["scorer.w_glob"], small_p["scorer.w_glob"]))
