from __future__ import annotations

try:
    from _abc_synergy_common import (
        DRAW_CV37_KEYS,
        S3_TILE37_GATHER,
        S3_TOKEN39_GATHER,
        SEQ_LEN,
        _actor_cfg,
        _edit_scorer_chosen_mid_act,
        _make_synth_batch,
        _privq_cfg,
        draw_cv37_forward,
        expected_param_specs,
        extract_chosen_sc_mid_act,
        init_model_params,
        jax,
        jnp,
        muon_slice_map,
        np,
        param_allows_wd,
    )
except ModuleNotFoundError:
    from tests._abc_synergy_common import (
        DRAW_CV37_KEYS,
        S3_TILE37_GATHER,
        S3_TOKEN39_GATHER,
        SEQ_LEN,
        _actor_cfg,
        _edit_scorer_chosen_mid_act,
        _make_synth_batch,
        _privq_cfg,
        draw_cv37_forward,
        expected_param_specs,
        extract_chosen_sc_mid_act,
        init_model_params,
        jax,
        jnp,
        muon_slice_map,
        np,
        param_allows_wd,
    )


def test_draw_cv37_zero_init_stop_gradient_and_extract_mid_act() -> None:
    cfg_q = _privq_cfg(enable_draw_cv37_head=True)
    cfg_a = _actor_cfg(enable_actor_q_pub_rank4=False)
    specs_q = expected_param_specs(cfg_q)
    specs_a = expected_param_specs(cfg_a)

    W = cfg_q.width
    assert specs_q["draw_cv37.w_ctx"] == (128, 2 * W)
    assert specs_q["draw_cv37.b_ctx"] == (128,)
    assert specs_q["draw_cv37.w_tile"] == (128, W)
    assert specs_q["draw_cv37.w_red5"] == (128, 128)
    assert specs_q["draw_cv37.w_out"] == (4, 128)
    assert specs_q["draw_cv37.b_out"] == (4,)
    for k in DRAW_CV37_KEYS:
        assert k not in specs_a
        assert k not in muon_slice_map(cfg_q)
    for wk in ("draw_cv37.w_ctx", "draw_cv37.w_tile", "draw_cv37.w_red5", "draw_cv37.w_out"):
        assert param_allows_wd(wk) is True
    for bk in ("draw_cv37.b_ctx", "draw_cv37.b_out"):
        assert param_allows_wd(bk) is False

    p_q = init_model_params(cfg_q, seed=71)
    rng = np.random.default_rng(73)
    B = 4
    enc_priv = jnp.asarray(
        rng.normal(0.0, 0.5, (B, SEQ_LEN, W)).astype(np.float32), dtype=jnp.bfloat16
    )
    batch = _make_synth_batch(cfg_q, batch_size=B, seed=79)

    # Verify extract_chosen_sc_mid_act on BOTH unpacked [B, 39, W] and packed [n_sb, 128, W]
    sc_mid_unpacked = extract_chosen_sc_mid_act(
        p_q, cfg_q, enc_priv, batch["chosen_desc_i8"], batch["chosen_cand_feat"]
    )
    sc_mid_ref = _edit_scorer_chosen_mid_act(
        p_q,
        cfg_q,
        enc_priv,
        batch["chosen_desc_i8"],
        chosen_cand_feat_bf16=batch["chosen_cand_feat"],
    )
    assert sc_mid_unpacked.shape == (B, W)
    assert float(jnp.max(jnp.abs(sc_mid_unpacked - sc_mid_ref))) == 0.0

    # Pack B=4 games into n_sb=2 superblocks [2, 128, W] (3 games per SB -> 117 tokens + 11 pad)
    enc_pad6 = jnp.concatenate([enc_priv, jnp.zeros((2, SEQ_LEN, W), dtype=jnp.bfloat16)], axis=0)
    enc_sb = jnp.pad(enc_pad6.reshape(2, 3 * SEQ_LEN, W), ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)))
    sc_mid_packed = extract_chosen_sc_mid_act(
        p_q, cfg_q, enc_sb, batch["chosen_desc_i8"], batch["chosen_cand_feat"]
    )
    assert float(jnp.max(jnp.abs(sc_mid_packed - sc_mid_unpacked))) == 0.0

    # Zero-init output MUST be exact 0.0 AND draw_cv37.w_out MUST get non-zero grad on step 0
    d_hat_zero = draw_cv37_forward(p_q, enc_priv, sc_mid_unpacked)
    assert d_hat_zero.shape == (B, 37, 4)
    assert d_hat_zero.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(d_hat_zero))) == 0.0

    target = jnp.asarray(rng.normal(0.0, 1.0, (B, 37, 4)), dtype=jnp.float32)

    def _mse(params_in: dict[str, jax.Array], enc_in: jax.Array, sc_in: jax.Array) -> jax.Array:
        pred = draw_cv37_forward(params_in, enc_in, sc_in)
        return jnp.mean((pred - target) ** 2)

    g_p0, g_enc0, g_sc0 = jax.grad(_mse, argnums=(0, 1, 2))(p_q, enc_priv, sc_mid_unpacked)
    assert float(jnp.max(jnp.abs(g_p0["draw_cv37.w_out"]))) > 1.0e-4
    assert float(jnp.max(jnp.abs(g_enc0))) == 0.0
    assert float(jnp.max(jnp.abs(g_sc0))) == 0.0

    # Non-zero w_out/b_out: MUST still have exact 0.0 gradient w.r.t. enc_priv & chosen_sc_mid_act!
    p_nz = dict(p_q)
    p_nz["draw_cv37.w_out"] = jnp.asarray(rng.normal(0.0, 0.2, (4, 128)), dtype=jnp.float32)
    p_nz["draw_cv37.b_out"] = jnp.asarray([0.1, -0.2, 0.3, -0.1], dtype=jnp.float32)
    g_p, g_enc, g_sc = jax.grad(_mse, argnums=(0, 1, 2))(p_nz, enc_priv, sc_mid_unpacked)
    assert float(jnp.max(jnp.abs(g_enc))) == 0.0
    assert float(jnp.max(jnp.abs(g_sc))) == 0.0
    for k in DRAW_CV37_KEYS:
        assert bool(jnp.all(jnp.isfinite(g_p[k]))), f"Non-finite grad on {k}"
        assert float(jnp.max(jnp.abs(g_p[k]))) > 1.0e-5, f"Vanished grad on {k}"

    # Verify draw_cv37_forward accepts packed enc_sb identically to unpacked enc_priv
    d_unpacked = draw_cv37_forward(p_nz, enc_priv, sc_mid_unpacked)
    d_packed = draw_cv37_forward(p_nz, enc_sb, sc_mid_unpacked)
    assert float(jnp.max(jnp.abs(d_unpacked - d_packed))) == 0.0


def test_draw_cv37_s3c_equivariance_all_6_perms() -> None:
    cfg_q = _privq_cfg(enable_draw_cv37_head=True)
    p_q = init_model_params(cfg_q, seed=83)
    rng = np.random.default_rng(89)
    p_q["draw_cv37.w_out"] = jnp.asarray(rng.normal(0.0, 0.3, (4, 128)), dtype=jnp.float32)
    p_q["draw_cv37.b_out"] = jnp.asarray([0.2, -0.1, 0.05, -0.15], dtype=jnp.float32)

    B = 4
    W = cfg_q.width
    enc_priv = jnp.asarray(
        rng.normal(0.0, 0.7, (B, SEQ_LEN, W)).astype(np.float32), dtype=jnp.bfloat16
    )
    sc_mid = jnp.asarray(rng.normal(0.0, 0.7, (B, W)).astype(np.float32), dtype=jnp.bfloat16)

    base_out = draw_cv37_forward(p_q, enc_priv, sc_mid)  # [B, 37, 4]
    assert base_out.shape == (B, 37, 4)

    # Confirm red-5 slots 34, 35, 36 are genuinely distinct so permutation test is non-trivial
    assert float(jnp.max(jnp.abs(base_out[:, 34, :] - base_out[:, 35, :]))) > 1.0e-3
    assert float(jnp.max(jnp.abs(base_out[:, 35, :] - base_out[:, 36, :]))) > 1.0e-3

    for perm_id in range(6):
        tok_gather = jnp.asarray(S3_TOKEN39_GATHER[perm_id], dtype=jnp.int32)
        tile37_gather = jnp.asarray(S3_TILE37_GATHER[perm_id], dtype=jnp.int32)
        enc_perm = enc_priv[:, tok_gather, :]
        out_perm = draw_cv37_forward(p_q, enc_perm, sc_mid)
        expected_perm = base_out[:, tile37_gather, :]

        diff_all = float(jnp.max(jnp.abs(out_perm - expected_perm)))
        diff_34 = float(jnp.max(jnp.abs(out_perm[:, :34, :] - expected_perm[:, :34, :])))
        diff_red5 = float(jnp.max(jnp.abs(out_perm[:, 34:37, :] - expected_perm[:, 34:37, :])))
        assert diff_all < 1.0e-5, f"perm_id={perm_id} max_diff={diff_all}"
        assert diff_34 < 1.0e-5, f"perm_id={perm_id} faces34 max_diff={diff_34}"
        assert diff_red5 < 1.0e-5, f"perm_id={perm_id} red5 max_diff={diff_red5}"
