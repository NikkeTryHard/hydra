from __future__ import annotations

try:
    from _s4_v73_zero_init_common import (
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V72,
        MAX_EVENTS_V73,
        TOK_EXT_COLS_V73,
        V73_WIRE_KEYS,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _make_synthetic_batch,
        _tiny_cfg,
        actor_minibatch_loss,
        compute_canary_logit_hash,
        expected_param_specs,
        forward_model,
        generation_schedule,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_opt_state_safetensors,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        optimizer_step,
        payoff_vector,
        privq_minibatch_loss,
        privq_tql_attn_entropy_probe,
        save_opt_state_safetensors,
        save_safetensors_params,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._s4_v73_zero_init_common import (
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V72,
        MAX_EVENTS_V73,
        TOK_EXT_COLS_V73,
        V73_WIRE_KEYS,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        Hydra3TpuTrainer,
        Path,
        V72ModelConfig,
        V72RlConfig,
        _make_synthetic_batch,
        _tiny_cfg,
        actor_minibatch_loss,
        compute_canary_logit_hash,
        expected_param_specs,
        forward_model,
        generation_schedule,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_opt_state_safetensors,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        optimizer_step,
        payoff_vector,
        privq_minibatch_loss,
        privq_tql_attn_entropy_probe,
        save_opt_state_safetensors,
        save_safetensors_params,
        tempfile,
    )


def test_config_param_delta_and_hyperball_guard() -> None:
    cfg_v6 = V72ModelConfig.from_preset("21m")
    cfg_v7 = V72ModelConfig.from_preset("21m", wire_version=WIRE_VERSION_V73)
    assert cfg_v6.wire_version == WIRE_VERSION_V72
    assert cfg_v6.max_events == MAX_EVENTS_V72 == 72
    assert cfg_v6.tok_ext_cols == 0 and cfg_v6.cand_feat_cols == 0
    assert not cfg_v6.is_v73_wire

    assert cfg_v7.wire_version == WIRE_VERSION_V73
    assert cfg_v7.max_events == MAX_EVENTS_V73 == 96
    assert cfg_v7.tok_ext_cols == TOK_EXT_COLS_V73 == 16
    assert cfg_v7.cand_feat_cols == CAND_FEAT_COLS_V73 == 16
    assert cfg_v7.is_v73_wire

    specs_a6 = expected_param_specs(cfg_v6)
    specs_a7 = expected_param_specs(cfg_v7)
    assert len(specs_a6) == 115, f"Expected 115 v6 Actor keys, got {len(specs_a6)}"
    assert len(specs_a7) == 119, f"Expected 119 v7 Actor keys, got {len(specs_a7)}"
    assert set(specs_a7) - set(specs_a6) == set(V73_WIRE_KEYS)

    n_a6 = sum(int(np.prod(s)) for s in specs_a6.values())
    n_a7 = sum(int(np.prod(s)) for s in specs_a7.values())
    assert n_a7 - n_a6 == 280_064, f"Expected +280,064 params for 21m, got +{n_a7 - n_a6}"

    specs_q6 = expected_param_specs(V72ModelConfig.from_preset("21m", is_priv_qcritic=True))
    specs_q7 = expected_param_specs(
        V72ModelConfig.from_preset("21m", is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    )
    n_q6 = sum(int(np.prod(s)) for s in specs_q6.values())
    n_q7 = sum(int(np.prod(s)) for s in specs_q7.values())
    assert n_q7 - n_q6 == 280_064

    try:
        V72RlConfig(wire_version=WIRE_VERSION_V73, enable_hyperball=True)
    except ValueError:
        pass
    else:
        raise AssertionError("V72RlConfig must reject enable_hyperball=True with wire_version=7")

    tiny_v7 = _tiny_cfg(wire_version=WIRE_VERSION_V73)
    p_tiny = init_model_params(tiny_v7, seed=1)
    opt_tiny = init_opt_state(p_tiny, tiny_v7, use_muon=True, opt_mode="pion")
    grads_zero = jax.tree.map(jnp.zeros_like, p_tiny)
    rl_hb_v6 = V72RlConfig(wire_version=WIRE_VERSION_V72, enable_hyperball=True)
    try:
        optimizer_step(
            p_tiny, grads_zero, opt_tiny, tiny_v7, lr=1e-4, region_b_wd=0.0, rl_cfg=rl_hb_v6
        )
    except ValueError:
        pass
    else:
        raise AssertionError("optimizer_step must reject enable_hyperball=True with wire_version=7")

    try:
        Hydra3TpuTrainer(
            tiny_v7,
            _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73),
            rl_hb_v6,
            pack_steps=1,
            auto_warmup_compile=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Hydra3TpuTrainer must reject enable_hyperball=True with wire_v7")


def test_wire_v6_to_v7_zero_init_exact_parity() -> None:
    rng = np.random.default_rng(12345)
    a_cfg6 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V72)
    q_cfg6 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V72)
    a_cfg7 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    q_cfg7 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)

    a_p6 = init_model_params(a_cfg6, seed=101)
    q_p6 = dict(init_model_params(q_cfg6, seed=202))
    q_p6["scorer.w_q_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.2, size=q_p6["scorer.w_q_rank4"].shape), dtype=jnp.float32
    )
    a_opt6 = init_opt_state(a_p6, a_cfg6, use_muon=True, opt_mode="pion")
    q_opt6 = init_opt_state(q_p6, q_cfg6, use_muon=True, opt_mode="pion")
    # Populate non-zero moments in v6 opt_state to prove 100% moment preservation on upgrade.
    a_opt6 = a_opt6._replace(
        step=jnp.int32(42),
        muon_m={k: jnp.full_like(v, 0.125) for k, v in a_opt6.muon_m.items()},
        adam_m={k: jnp.full_like(v, -0.25) for k, v in a_opt6.adam_m.items()},
        adam_v={k: jnp.full_like(v, 0.5) for k, v in a_opt6.adam_v.items()},
    )
    q_opt6 = q_opt6._replace(
        step=jnp.int32(84),
        muon_m={k: jnp.full_like(v, 0.0625) for k, v in q_opt6.muon_m.items()},
        adam_m={k: jnp.full_like(v, 0.1875) for k, v in q_opt6.adam_m.items()},
        adam_v={k: jnp.full_like(v, 0.375) for k, v in q_opt6.adam_v.items()},
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        save_safetensors_params(tmp_p / "actor_v6.safetensors", a_p6, cfg=a_cfg6)
        save_safetensors_params(tmp_p / "privq_v6.safetensors", q_p6, cfg=q_cfg6)
        save_opt_state_safetensors(tmp_p / "actor_opt_v6.safetensors", a_opt6)
        save_opt_state_safetensors(tmp_p / "privq_opt_v6.safetensors", q_opt6)

        meta6 = load_safetensors_metadata(tmp_p / "actor_v6.safetensors")
        assert meta6["wire_version"] == "6" and meta6["max_events"] == "72"

        a_p7 = load_safetensors_params(tmp_p / "actor_v6.safetensors", a_cfg7, strict=True)
        q_p7 = load_safetensors_params(tmp_p / "privq_v6.safetensors", q_cfg7, strict=True)
        a_opt7 = load_opt_state_safetensors(
            tmp_p / "actor_opt_v6.safetensors", a_p7, a_cfg7, use_muon=True, opt_mode="pion"
        )
        q_opt7 = load_opt_state_safetensors(
            tmp_p / "privq_opt_v6.safetensors", q_p7, q_cfg7, use_muon=True, opt_mode="pion"
        )

        # Save upgraded v7 checkpoint and verify metadata stamps.
        save_safetensors_params(tmp_p / "actor_v7.safetensors", a_p7, cfg=a_cfg7)
        meta7 = load_safetensors_metadata(tmp_p / "actor_v7.safetensors")
        assert meta7["wire_version"] == "7" and meta7["max_events"] == "96"

    for k in V73_WIRE_KEYS:
        assert k in a_p7 and k in q_p7
        assert a_p7[k].dtype == jnp.float32 and q_p7[k].dtype == jnp.float32
        assert float(jnp.max(jnp.abs(a_p7[k]))) == 0.0
        assert float(jnp.max(jnp.abs(q_p7[k]))) == 0.0
    for k, v6 in a_p6.items():
        assert np.array_equal(np.asarray(a_p7[k]), np.asarray(v6))
    for k, v6 in q_p6.items():
        assert np.array_equal(np.asarray(q_p7[k]), np.asarray(v6))

    assert int(a_opt7.step) == 42 and int(q_opt7.step) == 84
    assert "scorer.w_hero_seat" in a_opt7.muon_m and "scorer.w_hero_seat" in q_opt7.muon_m
    assert float(jnp.max(jnp.abs(a_opt7.muon_m["scorer.w_hero_seat"]))) == 0.0
    for k_rb in ("stem.w_ext", "scorer.chi_geom_emb", "scorer.w_cand_feat"):
        assert k_rb in a_opt7.adam_m and k_rb in a_opt7.adam_v
        assert float(jnp.max(jnp.abs(a_opt7.adam_m[k_rb]))) == 0.0
        assert float(jnp.max(jnp.abs(a_opt7.adam_v[k_rb]))) == 0.0
    for k, v6 in a_opt6.muon_m.items():
        assert np.array_equal(np.asarray(a_opt7.muon_m[k]), np.asarray(v6))
    for k, v6 in a_opt6.adam_m.items():
        assert np.array_equal(np.asarray(a_opt7.adam_m[k]), np.asarray(v6))

    # Build batch with ev_len <= 72, wild tok_ext/cand_feat (std=20.0), and padded 96-len events
    # with garbage values in slots 72..95 (must be masked out by event_lens!).
    batch = _make_synthetic_batch(rng, B=4, max_events=72, ev_len_hi=72, ext_std=20.0)
    ev72 = jnp.asarray(batch["events"], dtype=jnp.uint32)
    ev96_np = np.zeros((4, 96), dtype=np.uint32)
    ev96_np[:, :72] = batch["events"]
    ev96_np[:, 72:] = rng.integers(1, 0xFFFF, size=(4, 24), dtype=np.uint32)
    ev96 = jnp.asarray(ev96_np, dtype=jnp.uint32)
    el = jnp.asarray(batch["event_lens"], dtype=jnp.int32)
    tok = jnp.asarray(batch["tok_pub"], dtype=jnp.bfloat16)
    priv_ex = jnp.asarray(batch["tok_priv_ex"], dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(batch["tok_ext"], dtype=jnp.bfloat16)
    cand_feat = jnp.asarray(batch["cand_feat"], dtype=jnp.bfloat16)
    desc_bk = jnp.asarray(batch["desc_bk"], dtype=jnp.int8)
    lcs = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    out_a6 = forward_model(
        a_p6,
        a_cfg6,
        tok,
        events_u32=ev72,
        event_lens=el,
        desc_bk=desc_bk,
        legal_counts=lcs,
        return_dense_bk=True,
    )
    out_a7 = forward_model(
        a_p7,
        a_cfg7,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=ev96,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
    )
    assert out_a6.action_logits is not None and out_a7.action_logits is not None
    assert out_a6.rank4_logits is not None and out_a7.rank4_logits is not None
    max_d_act = float(jnp.max(jnp.abs(out_a7.action_logits - out_a6.action_logits)))
    max_d_rk4 = float(jnp.max(jnp.abs(out_a7.rank4_logits - out_a6.rank4_logits)))
    assert max_d_act == 0.0, f"Expected exact 0.0 Actor logit delta, got {max_d_act}"
    assert max_d_rk4 == 0.0, f"Expected exact 0.0 Actor rank4 delta, got {max_d_rk4}"

    out_q6_allk = forward_model(
        q_p6,
        q_cfg6,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        events_u32=ev72,
        event_lens=el,
        desc_bk=desc_bk,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    out_q7_allk = forward_model(
        q_p7,
        q_cfg7,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        tokens_ext_bf16=tok_ext,
        events_u32=ev96,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    assert out_q6_allk.action_logits is not None and out_q7_allk.action_logits is not None
    max_d_q_allk = float(jnp.max(jnp.abs(out_q7_allk.action_logits - out_q6_allk.action_logits)))
    assert max_d_q_allk == 0.0, f"Expected exact 0.0 PrivQ All-K delta, got {max_d_q_allk}"

    ch_desc = desc_bk[:, 2, :]
    ch_cf = cand_feat[:, 2, :]
    out_q6_ch = forward_model(
        q_p6,
        q_cfg6,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        events_u32=ev72,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        u4=u4,
    )
    out_q7_ch = forward_model(
        q_p7,
        q_cfg7,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        tokens_ext_bf16=tok_ext,
        events_u32=ev96,
        event_lens=el,
        chosen_desc_i8=ch_desc,
        chosen_cand_feat_bf16=ch_cf,
        u4=u4,
    )
    assert out_q6_ch.action_logits is not None and out_q7_ch.action_logits is not None
    assert out_q6_ch.q_rank4_logits is not None and out_q7_ch.q_rank4_logits is not None
    max_d_q_ch = float(jnp.max(jnp.abs(out_q7_ch.action_logits - out_q6_ch.action_logits)))
    max_d_qrk4_ch = float(jnp.max(jnp.abs(out_q7_ch.q_rank4_logits - out_q6_ch.q_rank4_logits)))
    assert max_d_q_ch == 0.0, f"Expected exact 0.0 PrivQ Chosen delta, got {max_d_q_ch}"
    assert max_d_qrk4_ch == 0.0, f"Expected exact 0.0 PrivQ Chosen rk4 delta, got {max_d_qrk4_ch}"

    tql6 = privq_tql_attn_entropy_probe(q_p6, q_cfg6, tok, priv_ex, ev72, el)
    tql7 = privq_tql_attn_entropy_probe(
        q_p7, q_cfg7, tok, priv_ex, ev96, el, tokens_ext_bf16=tok_ext
    )
    assert len(tql6) == len(tql7)
    for e6, e7 in zip(tql6, tql7):
        assert float(jnp.max(jnp.abs(e7 - e6))) == 0.0

    # Canary logit hash must match identically between v6 and Gen-0 upgraded v7.
    h6 = compute_canary_logit_hash(a_p6, a_cfg6)
    h7 = compute_canary_logit_hash(a_p7, a_cfg7)
    assert h6 == h7, f"Canary logit hash mismatch on Gen-0 zero-init: v6={h6} vs v7={h7}"


def test_one_step_symmetry_breaking_and_lr_mult() -> None:
    rng = np.random.default_rng(54321)
    a_cfg = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    q_cfg = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    rl_m1 = V72RlConfig(
        wire_version=WIRE_VERSION_V73,
        opt_mode="pion",
        v73_new_layer_lr_mult=1.0,
        v73_new_layer_warmup_gens=320,
    )
    rl_m3 = V72RlConfig(
        wire_version=WIRE_VERSION_V73,
        opt_mode="pion",
        v73_new_layer_lr_mult=3.0,
        v73_new_layer_warmup_gens=320,
    )

    # Check linear warmup schedule decay: 3.0 -> 1.0 over stage_gen in [1..320].
    s_g1 = generation_schedule(1, rl_m3)
    s_mid = generation_schedule(161, rl_m3)
    s_end = generation_schedule(321, rl_m3)
    assert abs(float(s_g1["v73_new_layer_lr_mult"]) - 3.0) < 1e-6
    assert abs(float(s_mid["v73_new_layer_lr_mult"]) - 2.0) < 1e-6
    assert abs(float(s_end["v73_new_layer_lr_mult"]) - 1.0) < 1e-6

    B = 4
    batch = _make_synthetic_batch(rng, B=B, max_events=96, ev_len_hi=90, ext_std=1.5)
    tok = jnp.asarray(batch["tok_pub"], dtype=jnp.bfloat16)
    priv_ex = jnp.asarray(batch["tok_priv_ex"], dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(batch["tok_ext"], dtype=jnp.bfloat16)
    cand_feat = jnp.asarray(batch["cand_feat"], dtype=jnp.bfloat16)
    ev = jnp.asarray(batch["events"], dtype=jnp.uint32)
    el = jnp.asarray(batch["event_lens"], dtype=jnp.int32)
    desc_bk = jnp.asarray(batch["desc_bk"], dtype=jnp.int8)
    lcs = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    a_p0 = init_model_params(a_cfg, seed=7)
    a_opt0 = init_opt_state(a_p0, a_cfg, use_muon=True, opt_mode="pion")
    old_lp = jnp.where(
        jnp.arange(32)[None, :] < lcs[:, None],
        jnp.float32(-np.log(6.0)),
        jnp.float32(-1.0e30),
    )
    q_priv = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 32)), dtype=jnp.float32)
    adv_td = jnp.asarray([0.6, -0.4, 0.8, -0.5], dtype=jnp.float32)
    ch_loc = jnp.asarray([1, 2, 3, 0], dtype=jnp.int32)
    hero_m = jnp.ones((B,), dtype=jnp.bool_)
    rk4_t = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    hlg_t = jnp.zeros((B,), dtype=jnp.float32)
    hlg_m = jnp.ones((B,), dtype=jnp.float32)
    b1_t = jnp.zeros((B, 4, 37), dtype=jnp.uint8)
    b2_w = jnp.zeros((B, 3, 2), dtype=jnp.uint32)
    b2_d = jnp.zeros((B, 3, 2), dtype=jnp.uint32)

    def _actor_loss_fn(p):
        return actor_minibatch_loss(
            p,
            a_cfg,
            rl_m1,
            tokens_bf16=tok,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            desc_bk=desc_bk,
            cand_feat_bf16=cand_feat,
            legal_counts=lcs,
            chosen_local=ch_loc,
            old_logp=old_lp,
            ema_logp=old_lp,
            q_priv=q_priv,
            adv_td=adv_td,
            hero_mask=hero_m,
            rank4_soft_tgt=rk4_t,
            hlgauss_tgt=hlg_t,
            hlgauss_mask=hlg_m,
            b1_target_u8=b1_t,
            b2_wait_u64=b2_w,
            b2_danger_u64=b2_d,
            alpha_q=0.5,
            ent_scale=1.0,
            kl_unif_beta=0.0,
        )

    (_, _), g_a = jax.value_and_grad(_actor_loss_fn, has_aux=True)(a_p0)
    a_p1_m1, _, om1 = optimizer_step(
        a_p0,
        g_a,
        a_opt0,
        a_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m1,
        v73_new_layer_lr_mult=1.0,
    )
    a_p1_m3, _, om3 = optimizer_step(
        a_p0,
        g_a,
        a_opt0,
        a_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m3,
        v73_new_layer_lr_mult=3.0,
    )
    assert not bool(om1.nonfinite) and not bool(om3.nonfinite)
    for k in V73_WIRE_KEYS:
        gn = float(jnp.linalg.norm(g_a[k]))
        w1_n = float(jnp.linalg.norm(a_p1_m1[k]))
        w3_n = float(jnp.linalg.norm(a_p1_m3[k]))
        assert gn > 0.0, f"Actor {k} zero gradient!"
        assert w1_n > 0.0 and w3_n > 0.0, f"Actor {k} stayed zero after 1 step!"
        assert bool(jnp.all(jnp.isfinite(a_p1_m1[k]))) and bool(jnp.all(jnp.isfinite(a_p1_m3[k])))
        ratio = w3_n / w1_n
        assert abs(ratio - 3.0) < 1.0e-3, f"Actor {k} mult=3/mult=1 ratio={ratio:.6f} != 3.0"
    for k_old in ("stem.w", "scorer.w_glob", "layers.0.w_qgkv"):
        d1 = float(jnp.linalg.norm(a_p1_m1[k_old] - a_p0[k_old]))
        d3 = float(jnp.linalg.norm(a_p1_m3[k_old] - a_p0[k_old]))
        assert d1 > 0.0 and abs((d3 / d1) - 1.0) < 1.0e-5, f"Existing key {k_old} affected by mult!"

    # PrivQ 1-step symmetry breaking from a trained S3 PrivQ checkpoint upgraded to v7 (non-zero
    # existing scorer.w_q_rank4, exact zero-init on all 4 V73_WIRE_KEYS, Chi-L/M/R in rows 0..2).
    q_p0 = dict(init_model_params(q_cfg, seed=11))
    q_p0["scorer.w_q_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.1, size=q_p0["scorer.w_q_rank4"].shape), dtype=jnp.float32
    )
    for k in V73_WIRE_KEYS:
        assert float(jnp.max(jnp.abs(q_p0[k]))) == 0.0
    q_opt0 = init_opt_state(q_p0, q_cfg, use_muon=True, opt_mode="pion")
    ch_desc_q = jnp.stack([desc_bk[0, 1], desc_bk[1, 2], desc_bk[2, 3], desc_bk[3, 0]], axis=0)
    ch_cf_q = jnp.stack(
        [cand_feat[0, 1], cand_feat[1, 2], cand_feat[2, 3], cand_feat[3, 0]], axis=0
    )
    rets_q = jnp.asarray([0.8, -0.6, 0.3, -0.2], dtype=jnp.float32)
    rk4_q_t = jnp.broadcast_to(jnp.asarray([0.70, 0.15, 0.10, 0.05], dtype=jnp.float32), (B, 4, 4))

    def _privq_loss_fn(p):
        return privq_minibatch_loss(
            p,
            q_cfg,
            rl_m1,
            tokens_priv_bf16=tok,
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_q,
            chosen_cand_feat_bf16=ch_cf_q,
            returns=rets_q,
            rank4_soft_tgt=rk4_q_t,
            hlgauss_tgt=hlg_t,
            hlgauss_mask=hlg_m,
            u4=u4,
        )

    (_, _), g_q = jax.value_and_grad(_privq_loss_fn, has_aux=True)(q_p0)
    q_p1_m1, _, qom1 = optimizer_step(
        q_p0,
        g_q,
        q_opt0,
        q_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m1,
        v73_new_layer_lr_mult=1.0,
    )
    q_p1_m3, _, qom3 = optimizer_step(
        q_p0,
        g_q,
        q_opt0,
        q_cfg,
        lr=1.0e-3,
        region_b_wd=0.0,
        rl_cfg=rl_m3,
        v73_new_layer_lr_mult=3.0,
    )
    assert not bool(qom1.nonfinite) and not bool(qom3.nonfinite)
    for k in V73_WIRE_KEYS:
        gn = float(jnp.linalg.norm(g_q[k]))
        w1_n = float(jnp.linalg.norm(q_p1_m1[k]))
        w3_n = float(jnp.linalg.norm(q_p1_m3[k]))
        assert gn > 0.0, f"PrivQ {k} zero gradient!"
        assert w1_n > 0.0 and w3_n > 0.0, f"PrivQ {k} stayed zero after 1 step!"
        ratio = w3_n / w1_n
        assert abs(ratio - 3.0) < 1.0e-3, f"PrivQ {k} mult=3/mult=1 ratio={ratio:.6f} != 3.0"
