from __future__ import annotations

try:
    from _s4_v73_zero_init_common import (
        _TPU_PKG_ROOT,
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        V73_WIRE_KEYS,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        OpdShardBuffer,
        Path,
        TerminalVerifiedRing,
        V72RlConfig,
        _f32_to_bf16_u16,
        _load_script_module,
        _make_synthetic_batch,
        _pack_ev,
        _tiny_cfg,
        boot_val_infer_params_to_dict,
        count_params,
        ensure_v73_wire_params,
        eval_infer_params_to_dict,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        opd_buffer_minibatch_loss,
        pack_boot_val_infer_params,
        pack_eval_infer_params,
        payoff_vector,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._s4_v73_zero_init_common import (
        _TPU_PKG_ROOT,
        CAND_FEAT_COLS_V73,
        MAX_EVENTS_V73,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_EXT_COLS_V73,
        V73_WIRE_KEYS,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        ContiguousCriticReplayRing,
        CriticReplayGroup,
        Hydra3TpuTrainer,
        OpdShardBuffer,
        Path,
        TerminalVerifiedRing,
        V72RlConfig,
        _f32_to_bf16_u16,
        _load_script_module,
        _make_synthetic_batch,
        _pack_ev,
        _tiny_cfg,
        boot_val_infer_params_to_dict,
        count_params,
        ensure_v73_wire_params,
        eval_infer_params_to_dict,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        opd_buffer_minibatch_loss,
        pack_boot_val_infer_params,
        pack_eval_infer_params,
        payoff_vector,
        tempfile,
    )


def test_privq_allk_chosen_parity_and_chi_geom() -> None:
    rng = np.random.default_rng(77777)
    q_cfg = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    q_p = dict(init_model_params(q_cfg, seed=31))
    q_p["scorer.w_q_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.2, size=q_p["scorer.w_q_rank4"].shape), dtype=jnp.float32
    )
    # Give ALL 4 new v7.3 weights strong non-zero random values.
    for k in V73_WIRE_KEYS:
        q_p[k] = jnp.asarray(rng.normal(0.0, 0.35, size=q_p[k].shape), dtype=jnp.float32)

    B = 4
    batch = _make_synthetic_batch(rng, B=B, max_events=96, ev_len_hi=96, ext_std=1.5)
    # Force ev_len = 88 (> 72) to verify events in slots 72..87 are processed.
    batch["event_lens"][:] = 88
    tok = jnp.asarray(batch["tok_pub"], dtype=jnp.bfloat16)
    priv_ex = jnp.asarray(batch["tok_priv_ex"], dtype=jnp.bfloat16)
    tok_ext = jnp.asarray(batch["tok_ext"], dtype=jnp.bfloat16)
    cand_feat = jnp.asarray(batch["cand_feat"], dtype=jnp.bfloat16)
    ev = jnp.asarray(batch["events"], dtype=jnp.uint32)
    el = jnp.asarray(batch["event_lens"], dtype=jnp.int32)
    desc_bk = jnp.asarray(batch["desc_bk"], dtype=jnp.int8)
    lcs = jnp.asarray(batch["legal_counts"], dtype=jnp.int32)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    out_allk = forward_model(
        q_p,
        q_cfg,
        tok,
        tokens_priv_extra_bf16=priv_ex,
        tokens_ext_bf16=tok_ext,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
        u4=u4,
    )
    assert out_allk.action_logits is not None
    for slot in range(6):
        out_ch = forward_model(
            q_p,
            q_cfg,
            tok,
            tokens_priv_extra_bf16=priv_ex,
            tokens_ext_bf16=tok_ext,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=desc_bk[:, slot, :],
            chosen_cand_feat_bf16=cand_feat[:, slot, :],
            u4=u4,
        )
        assert out_ch.action_logits is not None
        diff = float(jnp.max(jnp.abs(out_allk.action_logits[:, slot] - out_ch.action_logits)))
        assert diff < 1.0e-5, f"All-K vs Chosen mismatch at slot {slot}: max_diff={diff}"

    # Verify Chi-L/M/R pure-descriptor geometry produces distinct logits when cand_feat is identical.
    cf_same = jnp.broadcast_to(cand_feat[:, 1:2, :], cand_feat.shape)
    a_cfg = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    a_p = dict(init_model_params(a_cfg, seed=55))
    a_p["scorer.chi_geom_emb"] = jnp.asarray(
        np.vstack(
            [
                np.full((a_cfg.width,), 1.0, dtype=np.float32),
                np.full((a_cfg.width,), -1.0, dtype=np.float32),
                np.full((a_cfg.width,), 2.5, dtype=np.float32),
            ]
        )
    )
    # Zero rf0/rf1 tile contributions by using identical encoded or checking delta vs zero chi_geom_emb.
    a_p_zero_chi = dict(a_p)
    a_p_zero_chi["scorer.chi_geom_emb"] = jnp.zeros_like(a_p["scorer.chi_geom_emb"])
    lg_chi = forward_model(
        a_p,
        a_cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cf_same,
        legal_counts=lcs,
        return_dense_bk=True,
    ).action_logits
    lg_no_chi = forward_model(
        a_p_zero_chi,
        a_cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=ev,
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cf_same,
        legal_counts=lcs,
        return_dense_bk=True,
    ).action_logits
    assert lg_chi is not None and lg_no_chi is not None
    chi_delta = np.asarray(lg_chi - lg_no_chi)
    # Non-Chi slots (0=discard, 4=pon, 5=riichi) must have exact 0.0 chi_geom delta!
    assert float(np.max(np.abs(chi_delta[:, [0, 4, 5]]))) == 0.0
    # Chi-L (1), Chi-M (2), Chi-R (3) must all have non-zero and mutually distinct deltas!
    assert float(np.max(np.abs(chi_delta[:, 1] - chi_delta[:, 2]))) > 1.0e-3
    assert float(np.max(np.abs(chi_delta[:, 2] - chi_delta[:, 3]))) > 1.0e-3
    assert float(np.max(np.abs(chi_delta[:, 1] - chi_delta[:, 3]))) > 1.0e-3

    # Verify events in slots 72..87 genuinely influence logits when event_lens == 88.
    ev_mod = np.array(batch["events"], copy=True)
    ev_mod[:, 72:88] = np.uint32(_pack_ev(2, 15, 1, 3))
    lg_ev_mod = forward_model(
        a_p,
        a_cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=jnp.asarray(ev_mod, dtype=jnp.uint32),
        event_lens=el,
        desc_bk=desc_bk,
        cand_feat_bf16=cf_same,
        legal_counts=lcs,
        return_dense_bk=True,
    ).action_logits
    assert lg_ev_mod is not None
    assert float(jnp.max(jnp.abs(lg_ev_mod - lg_chi))) > 1.0e-5


def test_buffers_opd_shards_and_trainer_v7_upgrade() -> None:
    rng = np.random.default_rng(98765)
    dev = jax.devices()[0]
    u4_np = np.asarray(payoff_vector("arena"), dtype=np.float32)

    # 1. ContiguousCriticReplayRing v7 roundtrip
    B_m = 4
    G_n = 2
    ring = ContiguousCriticReplayRing(max_gens=2, groups_per_gen=G_n)
    slab = CriticReplayGroup(
        tok_pub_bf16=jnp.zeros((G_n, B_m, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16),
        priv_extra_bf16=jnp.zeros((G_n, B_m, SEQ_LEN, PRIV_EXTRA_COLS), dtype=jnp.bfloat16),
        events_u32=jnp.ones((G_n, B_m, MAX_EVENTS_V73), dtype=jnp.uint32),
        event_lens=jnp.full((G_n, B_m), 80, dtype=jnp.int32),
        chosen_desc_i8=jnp.zeros((G_n, B_m, 16), dtype=jnp.int8),
        returns=jnp.zeros((G_n, B_m), dtype=jnp.float32),
        rank4_soft_tgt=jnp.full((G_n, B_m, 4, 4), 0.25, dtype=jnp.float32),
        hlgauss_tgt=jnp.zeros((G_n, B_m), dtype=jnp.float32),
        hlgauss_mask=jnp.ones((G_n, B_m), dtype=jnp.float32),
        tok_ext_bf16=jnp.ones((G_n, B_m, SEQ_LEN, TOK_EXT_COLS_V73), dtype=jnp.bfloat16),
        chosen_cand_feat_bf16=jnp.full((G_n, B_m, CAND_FEAT_COLS_V73), 2.0, dtype=jnp.bfloat16),
    )
    slot0 = ring.push_generation_slab(slab, dev)
    assert slot0 == 0 and ring.slab is not None
    assert ring.slab.events_u32.shape == (4, B_m, 96)
    assert ring.slab.tok_ext_bf16 is not None
    assert ring.slab.chosen_cand_feat_bf16 is not None
    assert float(jnp.mean(ring.slab.chosen_cand_feat_bf16[:G_n])) == 2.0

    # 2. TerminalVerifiedRing v7 capture, commit, device sync, uniform split, & npz save/load
    tv7 = TerminalVerifiedRing(
        num_cohorts=1,
        batch_per_cohort=8,
        u4=u4_np,
        slots_per_lane=2,
        capacity=32,
        seed=99,
        wire_version=WIRE_VERSION_V73,
    )
    idx_lanes = np.arange(8, dtype=np.int32)
    tok_s = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(8, SEQ_LEN, PUBLIC_WIRE_WIDTH)))
    priv_s = _f32_to_bf16_u16(rng.normal(0.0, 0.5, size=(8, SEQ_LEN, PRIV_EXTRA_COLS)))
    ext_s = _f32_to_bf16_u16(rng.normal(0.0, 1.0, size=(8, SEQ_LEN, TOK_EXT_COLS_V73)))
    cf_s = _f32_to_bf16_u16(rng.normal(0.0, 1.0, size=(8, CAND_FEAT_COLS_V73)))
    ev_s = rng.integers(1, 1000, size=(8, 96), dtype=np.uint32)
    el_s = np.full((8,), 85, dtype=np.int32)
    cd_s = np.zeros((8, 16), dtype=np.int8)
    seat_s = np.zeros((8,), dtype=np.int8)
    tv7.store_captured_rows(0, idx_lanes, tok_s, priv_s, ev_s, el_s, cd_s, seat_s, ext_s, cf_s)
    rk4 = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (8, 1))
    n_ver = tv7.commit_terminals(0, np.ones((8,), dtype=np.bool_), rk4)
    assert n_ver == 8 and tv7.v_fill == 7 and tv7.u_fill == 1
    dev_ring = tv7.sync_verified_to_device(dev)
    assert len(dev_ring) == 9
    assert dev_ring[2].shape == (tv7.cap, 96)
    assert dev_ring[7].shape == (tv7.cap, SEQ_LEN, TOK_EXT_COLS_V73)
    assert dev_ring[8].shape == (tv7.cap, CAND_FEAT_COLS_V73)
    ub = tv7.sample_uniform_eval_batch_split(4, dev)
    assert len(ub) == 9 and ub[2].shape == (4, 96) and ub[7].shape == (4, SEQ_LEN, 16)

    with tempfile.TemporaryDirectory() as tmp:
        npz7 = Path(tmp) / "tv_v7.npz"
        tv7.save_state_npz(npz7)
        tv7_reloaded = TerminalVerifiedRing(
            1, 8, u4_np, slots_per_lane=2, capacity=32, seed=99, wire_version=WIRE_VERSION_V73
        )
        tv7_reloaded.load_state_npz(npz7)
        assert tv7_reloaded.v_fill == 7 and tv7_reloaded.u_fill == 1
        assert tv7_reloaded.v_tok_ext is not None and tv7.v_tok_ext is not None
        assert np.array_equal(tv7_reloaded.v_tok_ext[:7], tv7.v_tok_ext[:7])
        assert tv7_reloaded.v_ch_cf is not None and tv7.v_ch_cf is not None
        assert np.array_equal(tv7_reloaded.v_ch_cf[:7], tv7.v_ch_cf[:7])

        # Loading a v6 ring snapshot into a v7 ring must reset cleanly without raising.
        tv6 = TerminalVerifiedRing(1, 8, u4_np, slots_per_lane=2, capacity=32, wire_version=6)
        npz6 = Path(tmp) / "tv_v6.npz"
        tv6.save_state_npz(npz6)
        tv7_reloaded.load_state_npz(npz6)
        assert tv7_reloaded.v_fill == 0 and tv7_reloaded.u_fill == 0

        # 3. OpdShardWriter(wire_version=7) -> OpdShardBuffer(wire_version=7) -> opd_buffer_minibatch_loss
        eval_search_mod = _load_script_module(
            "eval_search_tpu", _TPU_PKG_ROOT / "scripts" / "eval_search_tpu.py"
        )
        shard_dir = Path(tmp) / "opd_shards_v7"
        writer = eval_search_mod.OpdShardWriter(
            shard_dir, shard_size=8, wire_version=WIRE_VERSION_V73
        )
        b_opd = _make_synthetic_batch(rng, B=8, max_events=96, ev_len_hi=90, ext_std=1.5)
        tok128 = np.zeros((8, SEQ_LEN, 128), dtype=np.float32)
        tok128[:, :, :PUBLIC_WIRE_WIDTH] = b_opd["tok_pub"]
        sigma_star = np.zeros((8, 32), dtype=np.float32)
        sigma_star[:, :6] = 1.0 / 6.0
        q_comp = rng.normal(0.0, 0.3, size=(8, 32)).astype(np.float32)
        old_lg = rng.normal(0.0, 0.5, size=(8, 32)).astype(np.float32)
        ov_m = np.array([True, False, True, False, True, False, True, False], dtype=np.bool_)
        writer.append(
            tok_pub_128=tok128,
            events_u32=b_opd["events"],
            event_lens=b_opd["event_lens"],
            desc_bk=b_opd["desc_bk"],
            legal_counts=b_opd["legal_counts"],
            sigma_star=sigma_star,
            q_completed=q_comp,
            old_logits=old_lg,
            override_mask=ov_m,
            dq_gain=np.full((8,), 0.04, dtype=np.float32),
            gamma_purif=np.ones((8,), dtype=np.float32),
            delta_jensen=np.full((8,), 0.01, dtype=np.float32),
            tok_ext_u16=_f32_to_bf16_u16(b_opd["tok_ext"]),
            cand_feat_u16=_f32_to_bf16_u16(b_opd["cand_feat"]),
        )
        writer.flush()
        assert writer.shards_written == 1 and writer.total_written == 8

        buf = OpdShardBuffer(shard_dir, wire_version=WIRE_VERSION_V73, seed=13)
        samp = buf.sample_batch(4)
        assert samp is not None
        assert samp["events_u32"].shape == (4, 96)
        assert samp["tok_ext_u16"].shape == (4, SEQ_LEN, TOK_EXT_COLS_V73)
        assert samp["cand_feat_u16"].shape == (4, 32, CAND_FEAT_COLS_V73)

        a_cfg7 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
        rl7 = V72RlConfig(wire_version=WIRE_VERSION_V73)
        a_p7 = init_model_params(a_cfg7, seed=44)

        def _opd_loss(p):
            return opd_buffer_minibatch_loss(
                p,
                a_cfg7,
                rl7,
                tok_pub_u16=jnp.asarray(samp["tok_pub_u16"]),
                events_u32=jnp.asarray(samp["events_u32"]),
                event_lens=jnp.asarray(samp["event_lens"]),
                desc_bk=jnp.asarray(samp["desc_bk"]),
                legal_counts=jnp.asarray(samp["legal_counts"]),
                sigma_star=jnp.asarray(samp["sigma_star"]),
                q_completed=jnp.asarray(samp["q_completed"]),
                old_logits=jnp.asarray(samp["old_logits"]),
                override_mask=jnp.asarray(samp["override_mask"]),
                dq_gain=jnp.asarray(samp["dq_gain"]),
                gamma_purif=jnp.asarray(samp["gamma_purif"]),
                tok_ext_u16=jnp.asarray(samp["tok_ext_u16"]),
                cand_feat_u16=jnp.asarray(samp["cand_feat_u16"]),
                valid_row_mask=jnp.asarray(samp["valid_row_mask"]),
            )

        (l_opd, _), g_opd = jax.value_and_grad(_opd_loss, has_aux=True)(a_p7)
        assert bool(jnp.isfinite(l_opd))
        for k in V73_WIRE_KEYS:
            assert float(jnp.linalg.norm(g_opd[k])) > 0.0, f"Buffer-OPD {k} got zero grad!"

    # 4. EvalInferParams / BootValInferParams roundtrip & Trainer v6->v7 league anchor auto-upgrade
    a_cfg6 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V72)
    q_cfg6 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V72)
    a_cfg7 = _tiny_cfg(is_priv_qcritic=False, wire_version=WIRE_VERSION_V73)
    q_cfg7 = _tiny_cfg(is_priv_qcritic=True, wire_version=WIRE_VERSION_V73)
    a_p6 = init_model_params(a_cfg6, seed=71)
    q_p6 = init_model_params(q_cfg6, seed=72)
    a_p7_up = ensure_v73_wire_params(a_p6, a_cfg7)
    q_p7_up = ensure_v73_wire_params(q_p6, q_cfg7)

    eval_inf = pack_eval_infer_params(a_p7_up, a_cfg7, None)
    eval_dict = eval_infer_params_to_dict(eval_inf)
    for k in V73_WIRE_KEYS:
        assert k in eval_dict
    boot_inf = pack_boot_val_infer_params(q_p7_up, q_cfg7, None)
    boot_dict = boot_val_infer_params_to_dict(boot_inf)
    assert "stem.w_ext" in boot_dict

    rl_tiny = V72RlConfig(
        wire_version=WIRE_VERSION_V73,
        num_cohorts=1,
        batch_per_cohort=4,
        horizon=2,
        num_minibatches=1,
        tv_critic_slots=0,
        fork_max_count=0,
        v73_new_layer_lr_mult=2.0,
    )
    trainer = Hydra3TpuTrainer(a_cfg7, q_cfg7, rl_tiny, pack_steps=1, auto_warmup_compile=False)
    opp_inf = trainer._get_opp_infer_for_slot(0, a_p6)
    assert opp_inf.stem_w_ext is not None
    assert opp_inf.scorer_w_hero_seat is not None
    assert opp_inf.scorer_chi_geom_emb is not None
    assert opp_inf.scorer_w_cand_feat is not None
    # Verify identity cache hit on same wire_v6 dict reference.
    assert trainer._get_opp_infer_for_slot(0, a_p6) is opp_inf

    # Verify _ensure_opt_state_compat upgrades a wire_v6 TrainState cleanly to wire_v7.
    st6 = make_initial_train_state(a_p6, q_p6, a_cfg6, q_cfg6, device=dev)
    st7 = trainer._ensure_opt_state_compat(st6)
    for k in V73_WIRE_KEYS:
        assert k in st7.actor and k in st7.actor_ema and k in st7.privq and k in st7.privq_ema
    assert "scorer.w_hero_seat" in st7.actor_opt.muon_m
    assert "stem.w_ext" in st7.actor_opt.adam_m
    assert count_params(st7.actor) > count_params(st6.actor)


def test_v73_scratch_init_opt_in() -> None:
    """Verify zero_init_v73=True preserves exact zeros while zero_init_v73=False uses native Gen-0 scales."""
    cfg_a = _tiny_cfg(wire_version=WIRE_VERSION_V73, is_priv_qcritic=False)
    p_zero = init_model_params(cfg_a, seed=31, zero_init_v73=True)
    p_scratch = init_model_params(cfg_a, seed=31, zero_init_v73=False)
    for k in V73_WIRE_KEYS:
        assert float(np.max(np.abs(np.asarray(p_zero[k])))) == 0.0, f"{k} must stay zero by default"
        arr = np.asarray(p_scratch[k], dtype=np.float32)
        assert np.all(np.isfinite(arr))
        rms = float(np.sqrt(np.mean(arr * arr)))
        assert 0.005 < rms < 0.25, f"unexpected scratch init RMS for {k}: {rms}"
