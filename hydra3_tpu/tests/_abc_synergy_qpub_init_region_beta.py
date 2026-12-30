from __future__ import annotations

try:
    from _abc_synergy_common import (
        ACTOR_Q_PUB_RANK4_KEYS,
        V72ModelConfig,
        _actor_cfg,
        _make_synth_batch,
        expected_param_specs,
        forward_model,
        init_model_params,
        jnp,
        muon_slice_map,
        np,
        param_allows_wd,
    )
except ModuleNotFoundError:
    from tests._abc_synergy_common import (
        ACTOR_Q_PUB_RANK4_KEYS,
        V72ModelConfig,
        _actor_cfg,
        _make_synth_batch,
        expected_param_specs,
        forward_model,
        init_model_params,
        jnp,
        muon_slice_map,
        np,
        param_allows_wd,
    )


def test_abc1b_param_specs_init_and_region_b() -> None:
    cfg_on = V72ModelConfig.from_preset(
        "5m_clean",
        is_priv_qcritic=False,
        wire_version=7,
        enable_cand_direct=True,
        enable_actor_q_pub_rank4=True,
    )
    cfg_off = V72ModelConfig.from_preset(
        "5m_clean",
        is_priv_qcritic=False,
        wire_version=7,
        enable_cand_direct=True,
        enable_actor_q_pub_rank4=False,
    )
    cfg_q = V72ModelConfig.from_preset(
        "5m_clean",
        is_priv_qcritic=True,
        wire_version=7,
        enable_actor_q_pub_rank4=True,
    )

    specs_on = expected_param_specs(cfg_on)
    specs_off = expected_param_specs(cfg_off)
    specs_q = expected_param_specs(cfg_q)

    assert specs_on["scorer.w_q_pub_rank4"] == (4, cfg_on.width)
    assert specs_on["scorer.b_q_pub_rank4"] == (4,)
    for k in ACTOR_Q_PUB_RANK4_KEYS:
        assert k not in specs_off
        assert k not in specs_q

    slices = muon_slice_map(cfg_on)
    for k in ACTOR_Q_PUB_RANK4_KEYS:
        assert k not in slices
    assert param_allows_wd("scorer.w_q_pub_rank4") is True
    assert param_allows_wd("scorer.b_q_pub_rank4") is False

    p_on = init_model_params(cfg_on, seed=7)
    p_off = init_model_params(cfg_off, seed=7)
    assert float(jnp.max(jnp.abs(p_on["scorer.w_q_pub_rank4"]))) == 0.0
    assert float(jnp.max(jnp.abs(p_on["scorer.b_q_pub_rank4"]))) == 0.0
    for k, v_off in p_off.items():
        assert float(jnp.max(jnp.abs(p_on[k] - v_off))) == 0.0


def test_abc1b_zero_init_identity_and_skip_q_pub_head() -> None:
    cfg_off = _actor_cfg(enable_actor_q_pub_rank4=False, enable_cand_direct=True)
    cfg_on = _actor_cfg(enable_actor_q_pub_rank4=True, enable_cand_direct=True)
    p_off = init_model_params(cfg_off, seed=11)
    p_on = init_model_params(cfg_on, seed=11)
    rng = np.random.default_rng(19)
    w_cd = jnp.asarray(rng.normal(0.0, 0.4, p_off["scorer.w_cand_direct"].shape), dtype=jnp.float32)
    p_off["scorer.w_cand_direct"] = w_cd
    p_on["scorer.w_cand_direct"] = w_cd

    batch = _make_synth_batch(cfg_on, batch_size=2, seed=21)
    u4_per_sample = jnp.asarray([[1.0, 0.6, 0.0, -1.2], [1.4, 0.1, -0.3, -0.8]], dtype=jnp.float32)

    out_off = forward_model(
        p_off,
        cfg_off,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    out_on = forward_model(
        p_on,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
    )

    assert out_off.action_logits is not None and out_on.action_logits is not None
    assert float(jnp.max(jnp.abs(out_off.action_logits - out_on.action_logits))) == 0.0
    assert out_off.actor_q_pub_rank4_logits is None
    assert out_on.q_rank4_logits is None
    assert out_on.actor_q_pub_rank4_logits is not None
    assert out_on.actor_q_pub_rank4_logits.shape == (2, 32, 4)
    assert float(jnp.max(jnp.abs(out_on.actor_q_pub_rank4_logits))) == 0.0

    # Non-zero Q_pub weights still leave action_logits bit-exact and skip_q_pub_head=True is no-op
    p_nz = dict(p_on)
    p_nz["scorer.w_q_pub_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.25, (4, cfg_on.width)), dtype=jnp.float32
    )
    p_nz["scorer.b_q_pub_rank4"] = jnp.asarray([0.3, -0.1, 0.2, -0.4], dtype=jnp.float32)

    out_nz = forward_model(
        p_nz,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    out_skip = forward_model(
        p_nz,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_bk=batch["desc_bk"],
        cand_feat_bf16=batch["cand_feat_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        u4=u4_per_sample,
        skip_value_head=True,
        skip_belief_heads=True,
        skip_q_pub_head=True,
    )
    assert out_nz.action_logits is not None and out_skip.action_logits is not None
    assert float(jnp.max(jnp.abs(out_nz.action_logits - out_off.action_logits))) == 0.0
    assert float(jnp.max(jnp.abs(out_skip.action_logits - out_off.action_logits))) == 0.0
    assert out_skip.actor_q_pub_rank4_logits is None
    assert out_nz.actor_q_pub_rank4_logits is not None
    assert float(jnp.max(jnp.abs(out_nz.actor_q_pub_rank4_logits))) > 0.05

    # Verify illegal slots strictly masked to 0.0 in dense output
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    illegal = slot_k >= batch["legal_counts"][:, None]
    assert (
        float(jnp.max(jnp.abs(jnp.where(illegal[..., None], out_nz.actor_q_pub_rank4_logits, 0.0))))
        == 0.0
    )

    # Verify ragged [TC, 4] output shape and parity with dense [B, 32, 4]
    out_rag = forward_model(
        p_nz,
        cfg_on,
        batch["tok"],
        tokens_ext_bf16=batch["tok_ext"],
        desc_i8=batch["desc_i8"],
        cand_game_id=batch["cand_game_id"],
        cand_feat_bf16=batch["cand_feat_tc"],
        cand_offsets=batch["cand_offsets"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=False,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out_rag.actor_q_pub_rank4_logits is not None
    assert out_rag.actor_q_pub_rank4_logits.shape == (batch["desc_i8"].shape[0], 4)
    lc0 = int(batch["legal_counts"][0])
    assert (
        float(
            jnp.max(
                jnp.abs(
                    out_rag.actor_q_pub_rank4_logits[:lc0]
                    - out_nz.actor_q_pub_rank4_logits[0, :lc0]
                )
            )
        )
        < 1.0e-5
    )
