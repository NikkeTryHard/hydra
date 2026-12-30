from __future__ import annotations

try:
    from _bc_tpu_v72_common import (
        Path,
        _tree_max_abs_diff,
        argparse,
        bc_mod,
        dataclasses,
        infer_model_cfg_from_ckpt,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        params_to_numpy_f32,
        payoff_vector,
        rl_mod,
        save_safetensors_numpy,
        st_safe_open,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._bc_tpu_v72_common import (
        Path,
        _tree_max_abs_diff,
        argparse,
        bc_mod,
        dataclasses,
        infer_model_cfg_from_ckpt,
        jax,
        jnp,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        params_to_numpy_f32,
        payoff_vector,
        rl_mod,
        save_safetensors_numpy,
        st_safe_open,
        tempfile,
    )


def test_bc_checkpoint_roundtrip_5m_clean_v6_and_5m_v7() -> None:
    """Verify actor.best + privq.best safetensors and metadata round-trip with exact equality."""
    device = jax.devices()[0]
    configs = [
        (
            "5m_clean",
            6,
            72,
            "adamw",
            False,
            False,
            False,
            True,
            0.0,
        ),
        (
            "5m",
            7,
            96,
            "muon",
            True,
            True,
            True,
            True,
            0.03,
        ),
    ]
    with tempfile.TemporaryDirectory(prefix="hydra3_bc_tpu_test_") as td:
        tmp_dir = Path(td)
        for (
            preset,
            wire_v,
            max_ev,
            opt_mode,
            s3_eq,
            dgb,
            cand_dir,
            fact_a,
            ct_w,
        ) in configs:
            actor_cfg, privq_cfg = bc_mod.build_model_configs(
                preset=preset,
                wire_version=wire_v,
                enable_s3_equiv=s3_eq,
                directed_graph_bias=dgb,
                enable_cand_direct=cand_dir,
            )
            bc_cfg = bc_mod.BcTrainConfig(
                preset=preset,
                wire_version=wire_v,
                max_events=max_ev,
                privq_factorization_a=fact_a,
                batch_size=4,
                grad_accum=2,
                opt_mode=opt_mode,
                cand_target_weight=ct_w,
                train_privq=True,
            )
            state = bc_mod.init_bc_train_state(
                actor_cfg, privq_cfg, bc_cfg, seed=505 + wire_v, device=device
            )
            assert state.privq_ema is not None

            sub = tmp_dir / f"{preset}_v{wire_v}"
            sub.mkdir(parents=True, exist_ok=True)
            actor_path = sub / "actor.best.safetensors"
            privq_path = sub / "privq.best.safetensors"

            a_canary = bc_mod.save_bc_checkpoint(
                actor_path,
                state.actor_ema,
                actor_cfg,
                bc_cfg,
                git_sha="deadbeef1234",
                step=42,
                total_decisions=344064,
                is_ema=True,
                ema_kind="best",
            )
            q_canary = bc_mod.save_bc_checkpoint(
                privq_path,
                state.privq_ema,
                privq_cfg,
                bc_cfg,
                git_sha="deadbeef1234",
                step=42,
                total_decisions=344064,
                is_ema=True,
                ema_kind="best",
            )
            assert len(a_canary) == 16 and len(q_canary) == 16

            # Inspect metadata & verify infer_model_cfg_from_ckpt + strict reload equality.
            a_meta = load_safetensors_metadata(actor_path)
            q_meta = load_safetensors_metadata(privq_path)
            assert a_meta["arch"] == preset
            assert a_meta["wire_version"] == str(wire_v)
            assert a_meta["max_events"] == str(max_ev)
            assert a_meta["enable_attn_res"] == ("true" if actor_cfg.enable_attn_res else "false")
            assert a_meta["enable_s3_equiv"] == ("true" if s3_eq else "false")
            assert a_meta["directed_graph_bias"] == ("true" if dgb else "false")
            assert a_meta["enable_cand_direct"] == ("true" if cand_dir else "false")
            assert a_meta["privq_factorization_a"] == "false"
            assert a_meta["enable_dist_q_rank4"] == "false"
            assert a_meta["backend"] == "tpu"
            assert a_meta["canary_logit_hash"] == a_canary

            assert q_meta["arch"] == preset
            assert q_meta["wire_version"] == str(wire_v)
            assert q_meta["max_events"] == str(max_ev)
            assert q_meta["enable_attn_res"] == ("true" if privq_cfg.enable_attn_res else "false")
            assert q_meta["enable_s3_equiv"] == ("true" if s3_eq else "false")
            assert q_meta["directed_graph_bias"] == ("true" if dgb else "false")
            assert q_meta["enable_cand_direct"] == "false"
            assert q_meta["privq_factorization_a"] == ("true" if fact_a else "false")
            assert q_meta["enable_dist_q_rank4"] == "true"
            assert q_meta["backend"] == "tpu"
            assert q_meta["canary_logit_hash"] == q_canary

            with st_safe_open(str(actor_path), framework="numpy") as f:
                a_keys = list(f.keys())
                a_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in a_keys}
            inferred_a = infer_model_cfg_from_ckpt(
                a_keys, a_shapes, is_priv_qcritic=False, metadata=a_meta
            )
            assert inferred_a == actor_cfg, f"Actor cfg mismatch: {inferred_a} vs {actor_cfg}"

            with st_safe_open(str(privq_path), framework="numpy") as f:
                q_keys = list(f.keys())
                q_shapes = {k: tuple(int(d) for d in f.get_slice(k).get_shape()) for k in q_keys}
            inferred_q = infer_model_cfg_from_ckpt(
                q_keys, q_shapes, is_priv_qcritic=True, metadata=q_meta
            )
            assert inferred_q == privq_cfg, f"PrivQ cfg mismatch: {inferred_q} vs {privq_cfg}"

            reloaded_a = load_safetensors_params(actor_path, inferred_a, strict=True)
            reloaded_q = load_safetensors_params(privq_path, inferred_q, strict=True)
            orig_a_np = params_to_numpy_f32(state.actor_ema)
            orig_q_np = params_to_numpy_f32(state.privq_ema)
            rel_a_np = params_to_numpy_f32(reloaded_a)
            rel_q_np = params_to_numpy_f32(reloaded_q)

            assert set(orig_a_np) == set(rel_a_np)
            assert set(orig_q_np) == set(rel_q_np)
            for k in orig_a_np:
                assert np.array_equal(orig_a_np[k], rel_a_np[k]), f"Actor tensor {k} mismatch"
            for k in orig_q_np:
                assert np.array_equal(orig_q_np[k], rel_q_np[k]), f"PrivQ tensor {k} mismatch"


def test_compact_privq_parity_and_ema_warmup() -> None:
    """Verify split Actor + compacted PrivQ parity vs inline joint step, EMA warmup, and WSD steps."""
    device = jax.devices()[0]
    actor_cfg, privq_cfg = bc_mod.build_model_configs(preset="5m_clean", wire_version=6)
    bc_cfg = bc_mod.BcTrainConfig(
        preset="5m_clean",
        wire_version=6,
        max_events=72,
        batch_size=8,
        grad_accum=2,
        opt_mode="adamw",
        actor_lr=3.0e-4,
        critic_lr=3.0e-4,
        ema_beta=0.995,
        privq_ema_beta=0.99,
        train_privq=True,
        q_rk4_weight=1.0,
        q_mse_weight=0.5,
        critic_rank4_weight=0.5,
        critic_hlgauss_weight=0.15,
    )
    actor_bc_cfg = dataclasses.replace(bc_cfg, train_privq=False)

    # Construct a 16-row synthetic batch (2x8) with sparse ~25% (4/16) active critic rows.
    rng = np.random.default_rng(20261225)
    raw_full = bc_mod.make_synthetic_batch_np(rng, 16, wire_version=6, max_events=72, pad_tail=0)
    active_idx = np.array([1, 5, 10, 14], dtype=np.int64)
    raw_full["critic_mask_f32"][:] = 0.0
    raw_full["critic_mask_f32"][active_idx] = 1.0

    # Actor-only host dict drops priv_extra_u16 (matching C++ compact PrivQ prefetcher contract).
    raw_actor_only = {
        k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw_full.items()
    }
    raw_actor_only["priv_extra_u16"] = None

    # Compacted PrivQ host dict contains ONLY the 4 active critic rows.
    pq_keys = (
        "tok_pub_u16",
        "priv_extra_u16",
        "tok_ext_u16",
        "cand_feat_u16",
        "events_u32",
        "event_lens_i32",
        "cand_desc_i8",
        "cand_mask_u8",
        "chosen_idx_i32",
        "final_rank4_u8",
        "kyoku_dpts_f32",
        "critic_mask_f32",
    )
    raw_pq: dict[str, object] = {"slot_id": 0, "valid_count": int(active_idx.size), "mismatches": 0}
    for k in pq_keys:
        val = raw_full.get(k)
        raw_pq[k] = val[active_idx].copy() if isinstance(val, np.ndarray) else None

    inline_batch = bc_mod.host_dict_to_device_batch(raw_full, device, actor_cfg, bc_cfg)
    actor_batch = bc_mod.host_dict_to_device_batch(raw_actor_only, device, actor_cfg, actor_bc_cfg)
    assert actor_batch.priv_extra_u16 is None
    pq_batch = bc_mod.host_privq_dict_to_device_batch(raw_pq, device, privq_cfg, bc_cfg)

    inline_state = bc_mod.init_bc_train_state(actor_cfg, privq_cfg, bc_cfg, seed=777, device=device)
    assert inline_state.privq_params is not None and inline_state.privq_ema is not None
    actor_state = bc_mod.init_bc_train_state(actor_cfg, None, actor_bc_cfg, seed=777, device=device)
    assert actor_state.privq_params is None
    pq_state = bc_mod.init_bc_privq_state(privq_cfg, bc_cfg, seed=777, device=device)

    init_a_np = params_to_numpy_f32(inline_state.actor_params)
    init_q_np = params_to_numpy_f32(inline_state.privq_params)

    # 1) Direct gradient parity (< 5e-3 BF16 tolerance) between inline joint & compacted PrivQ.
    u4 = jnp.asarray(payoff_vector(bc_cfg.utility_mode, bc_cfg.uma_lambda), dtype=jnp.float32)
    g_a_inl, g_q_inl, m_inl_g = bc_mod.accumulate_bc_grads_scan(
        inline_state.actor_params,
        inline_state.privq_params,
        inline_batch,
        actor_cfg,
        privq_cfg,
        bc_cfg,
        u4,
        kernel_ops={},
    )
    assert g_q_inl is not None
    g_a_spl, g_q_spl_none, m_spl_g = bc_mod.accumulate_bc_grads_scan(
        actor_state.actor_params,
        None,
        actor_batch,
        actor_cfg,
        None,
        actor_bc_cfg,
        u4,
        kernel_ops={},
    )
    assert g_q_spl_none is None
    pq_denoms = bc_mod.compute_privq_denoms(pq_batch)
    (_, pq_aux_g), g_q_cmp = jax.value_and_grad(
        lambda p: bc_mod.privq_bc_microbatch_loss(
            p, privq_cfg, bc_cfg, pq_batch, u4, pq_denoms, kernel_ops={}
        ),
        has_aux=True,
    )(pq_state.privq_params)
    ka_g, da_g = _tree_max_abs_diff(g_a_inl, g_a_spl)
    kq_g, dq_g = _tree_max_abs_diff(g_q_inl, g_q_cmp)
    assert da_g < 5.0e-3, f"Actor grad parity diff on {ka_g}: {da_g}"
    assert dq_g < 5.0e-3, f"PrivQ grad parity diff on {kq_g}: {dq_g}"
    assert abs(float(m_inl_g["ce"]) - float(m_spl_g["ce"])) < 1.0e-4
    assert abs(float(m_inl_g["critic_loss"]) - float(pq_aux_g["critic_loss"])) < 1.0e-4

    # 2) Full fused JIT step parity with host np.float32 LRs.
    inline_step_fn = bc_mod.make_bc_train_step_fn(actor_cfg, privq_cfg, bc_cfg, kernel_ops={})
    actor_step_fn = bc_mod.make_bc_train_step_fn(actor_cfg, None, actor_bc_cfg, kernel_ops={})
    privq_step_fn = bc_mod.make_bc_privq_step_fn(privq_cfg, bc_cfg, kernel_ops={})

    lr_f32 = np.float32(3.0e-4)
    inline_next, m_inl = inline_step_fn(inline_state, inline_batch, lr_f32, lr_f32)
    actor_next, m_act = actor_step_fn(actor_state, actor_batch, lr_f32, lr_f32)
    pq_next, m_pq = privq_step_fn(pq_state, pq_batch, lr_f32)

    assert inline_next.privq_params is not None and inline_next.privq_ema is not None
    assert int(jax.device_get(pq_next.step)) == 1
    assert float(m_act["actor_nf"]) == 0.0 and float(m_pq["critic_nf"]) == 0.0

    for mk in ("ce", "smooth_ce", "top1", "top3", "ent", "actor_gn"):
        diff = abs(float(m_inl[mk]) - float(m_act[mk]))
        assert diff < 1.0e-4, f"Actor step metric {mk} diff={diff}"
    for mk in ("critic_loss", "q_ce", "q_mse", "v_ce", "v_hlg", "critic_gn"):
        diff = abs(float(m_inl[mk]) - float(m_pq[mk]))
        assert diff < 1.0e-4, f"PrivQ step metric {mk} diff={diff}"

    ka_p, da_p = _tree_max_abs_diff(inline_next.actor_params, actor_next.actor_params)
    ka_e, da_e = _tree_max_abs_diff(inline_next.actor_ema, actor_next.actor_ema)
    kq_p, dq_p = _tree_max_abs_diff(inline_next.privq_params, pq_next.privq_params)
    kq_e, dq_e = _tree_max_abs_diff(inline_next.privq_ema, pq_next.privq_ema)
    assert da_p < 5.0e-3, f"Actor param parity diff on {ka_p}: {da_p}"
    assert da_e < 5.0e-3, f"Actor EMA parity diff on {ka_e}: {da_e}"
    assert dq_p < 5.0e-3, f"PrivQ param parity diff on {kq_p}: {dq_p}"
    assert dq_e < 5.0e-3, f"PrivQ EMA parity diff on {kq_e}: {dq_e}"

    # 3) Cold-start step-1 EMA bias correction: eff_beta = (1 + 1) / (1 + 10) = 2/11 (~0.1818).
    beta_step1 = 2.0 / 11.0
    one_m_beta1 = 1.0 - beta_step1
    for label, init_np, p1_tree, ema1_tree in (
        ("actor_split", init_a_np, actor_next.actor_params, actor_next.actor_ema),
        ("privq_inline", init_q_np, inline_next.privq_params, inline_next.privq_ema),
        ("privq_compact", init_q_np, pq_next.privq_params, pq_next.privq_ema),
    ):
        p1_np = params_to_numpy_f32(p1_tree)
        ema1_np = params_to_numpy_f32(ema1_tree)
        worst_ema_err = 0.0
        moved_ratios: list[float] = []
        for k in init_np:
            expected_ema = beta_step1 * init_np[k] + one_m_beta1 * p1_np[k]
            err = float(np.max(np.abs(ema1_np[k] - expected_ema)))
            worst_ema_err = max(worst_ema_err, err)
            step_delta = np.abs(p1_np[k] - init_np[k])
            max_delta = float(np.max(step_delta))
            if max_delta > 1.0e-5:
                idx = int(np.argmax(step_delta))
                ema_delta = float(np.abs(ema1_np[k].reshape(-1)[idx] - init_np[k].reshape(-1)[idx]))
                moved_ratios.append(ema_delta / max_delta)
        assert worst_ema_err < 1.0e-6, f"[{label}] EMA warmup formula mismatch: {worst_ema_err}"
        assert moved_ratios, f"[{label}] expected non-zero step-1 param update"
        assert all(abs(r - one_m_beta1) < 1.0e-3 for r in moved_ratios), (
            f"[{label}] expected ~81.8% EMA move on step 1, got {moved_ratios[:4]}"
        )

    # 4) Verify WSD sched_total_steps estimator (590 drop-forced / 620 raw, NOT legacy 210) & CLI defaults.
    cli_defaults = bc_mod.parse_args([])
    assert cli_defaults.drop_forced is True
    assert cli_defaults.privq_batch_size == 2048
    assert cli_defaults.sched_total_steps == 0

    est_drop = bc_mod.estimate_sched_total_steps(
        train_games=100_000,
        epochs=2,
        global_batch=8192,
        max_steps=0,
        sched_total_steps=0,
        drop_forced=True,
    )
    est_raw = bc_mod.estimate_sched_total_steps(
        train_games=100_000,
        epochs=2,
        global_batch=8192,
        max_steps=0,
        sched_total_steps=0,
        drop_forced=False,
    )
    legacy_bug_210 = (100_000 * 210 * 2) // 8192
    assert est_drop == (100_000 * 590 * 2) // 8192
    assert est_raw == (100_000 * 620 * 2) // 8192
    assert est_drop > 2 * legacy_bug_210
    assert (
        bc_mod.estimate_sched_total_steps(
            train_games=100_000,
            epochs=2,
            global_batch=8192,
            max_steps=500,
            sched_total_steps=0,
            drop_forced=True,
        )
        == 500
    )
    assert (
        bc_mod.estimate_sched_total_steps(
            train_games=100_000,
            epochs=2,
            global_batch=8192,
            max_steps=500,
            sched_total_steps=12345,
            drop_forced=True,
        )
        == 12345
    )


def test_init_privq_factorization_a_guard() -> None:
    """Verify `train_tpu_v72._guard_init_privq_factorization_a` auto-enables Fact-A & fails closed on Fact-B."""
    with tempfile.TemporaryDirectory(prefix="hydra3_privq_guard_test_") as td:
        tmp = Path(td)
        dummy_tensors = {"w": np.zeros((2, 2), dtype=np.float32)}
        p_fa = tmp / "privq_fact_a.safetensors"
        p_fb = tmp / "privq_fact_b.safetensors"
        p_none = tmp / "privq_no_meta.safetensors"
        save_safetensors_numpy(
            p_fa,
            dummy_tensors,
            metadata={"privq_factorization_a": "true"},
            privq_factorization_a=True,
        )
        save_safetensors_numpy(
            p_fb,
            dummy_tensors,
            metadata={"privq_factorization_a": "false"},
            privq_factorization_a=False,
        )
        save_safetensors_numpy(p_none, dummy_tensors, metadata={})

        # Fact-A checkpoint + CLI False -> auto-enable True.
        ns1 = argparse.Namespace(privq_factorization_a=False)
        rl_mod._guard_init_privq_factorization_a(ns1, init_privq_path=str(p_fa))
        assert ns1.privq_factorization_a is True

        # Fact-B checkpoint + CLI True -> fail closed with ValueError.
        ns2 = argparse.Namespace(privq_factorization_a=True)
        raised = False
        try:
            rl_mod._guard_init_privq_factorization_a(ns2, init_privq_path=str(p_fb))
        except ValueError:
            raised = True
        assert raised, (
            "Expected fail-closed ValueError for Fact-B ckpt with --privq-factorization-a=True"
        )

        # Matching Fact-B + CLI False -> no-op.
        ns3 = argparse.Namespace(privq_factorization_a=False)
        rl_mod._guard_init_privq_factorization_a(ns3, init_privq_path=str(p_fb))
        assert ns3.privq_factorization_a is False

        # Missing file or missing metadata key -> graceful no-op.
        ns4 = argparse.Namespace(privq_factorization_a=False)
        rl_mod._guard_init_privq_factorization_a(
            ns4, init_privq_path=str(tmp / "does_not_exist.st")
        )
        assert ns4.privq_factorization_a is False

        ns5 = argparse.Namespace(privq_factorization_a=True)
        rl_mod._guard_init_privq_factorization_a(ns5, init_privq_path=str(p_none))
        assert ns5.privq_factorization_a is True
