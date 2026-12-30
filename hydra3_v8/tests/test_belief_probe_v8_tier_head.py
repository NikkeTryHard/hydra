from __future__ import annotations

try:
    from _belief_probe_v8_common import (
        BELIEF_KEYS,
        TIER_INIT_BIAS,
        TIER_KEYS,
        Path,
        TierHeadEvalAccum,
        TierStatsAccum,
        _assert_raises,
        _init_5m_or_mock_actor,
        _make_report2_wait_value_batch,
        build_arg_parser,
        compute_tier_head_metrics,
        cosine_lr,
        expected_ron_pts_from_tier_probs,
        format_calibration_summary,
        hash_non_belief_params,
        init_probe_opt_state,
        init_tier_head_params,
        jax,
        jnp,
        math,
        np,
        read_safetensors_meta_and_tensors,
        save_tier_probe_checkpoint,
        tempfile,
        tier_anchored_ce_loss,
        tier_head_forward,
        tier_probs_from_logits,
        tier_train_step_on_enc,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._belief_probe_v8_common import (
        BELIEF_KEYS,
        TIER_INIT_BIAS,
        TIER_KEYS,
        Path,
        TierHeadEvalAccum,
        TierStatsAccum,
        _assert_raises,
        _init_5m_or_mock_actor,
        _make_report2_wait_value_batch,
        build_arg_parser,
        compute_tier_head_metrics,
        cosine_lr,
        expected_ron_pts_from_tier_probs,
        format_calibration_summary,
        hash_non_belief_params,
        init_probe_opt_state,
        init_tier_head_params,
        jax,
        jnp,
        math,
        np,
        read_safetensors_meta_and_tensors,
        save_tier_probe_checkpoint,
        tempfile,
        tier_anchored_ce_loss,
        tier_head_forward,
        tier_probs_from_logits,
        tier_train_step_on_enc,
    )


def test_tier_head_anchored_softmax_exact_grad_and_param_budget() -> None:
    """Test 7: Arm-4 anchored 3x34x4 tier head probs, exact gradient, zero-NaN & 2,313 params."""
    ap = build_arg_parser()
    assert ap.parse_args(["--actor-ckpt", "a.st", "--out-dir", "out"]).train_tier_head is False
    assert (
        ap.parse_args(
            ["--actor-ckpt", "a.st", "--out-dir", "out", "--train-tier-head"]
        ).train_tier_head
        is True
    )

    tp = init_tier_head_params(256)
    assert set(tp.keys()) == set(TIER_KEYS)
    assert tp["belief.w_b2_tier"].shape == (9, 256)
    assert tp["belief.b_b2_tier"].shape == (9,)
    np.testing.assert_allclose(np.asarray(tp["belief.b_b2_tier"]), TIER_INIT_BIAS, atol=1.0e-6)
    total_params = sum(int(np.prod(v.shape)) for v in tp.values())
    assert total_params == 2313

    rng = np.random.default_rng(20261226)
    b_sz = 6
    z_np = rng.normal(0.0, 2.0, size=(b_sz, 3, 34, 3)).astype(np.float32)
    z_np[0, 0, 0, :] = np.array([-40.0, -40.0, -40.0], dtype=np.float32)
    z_np[0, 1, 2, :] = np.array([35.0, -35.0, 10.0], dtype=np.float32)
    z_np[1, 2, 33, :] = np.array([-20.0, 0.0, 25.0], dtype=np.float32)

    tgt_np = rng.integers(0, 4, size=(b_sz, 3, 34), dtype=np.int32)
    tgt_np[0, 0, 0] = 0
    tgt_np[0, 1, 2] = 1
    tgt_np[1, 2, 33] = 3
    hm_np = np.array([True, True, False, True, True, False], dtype=np.bool_)

    z_j, tgt_j, hm_j = jnp.asarray(z_np), jnp.asarray(tgt_np), jnp.asarray(hm_np)
    q = tier_probs_from_logits(z_j)
    assert q.shape == (b_sz, 3, 34, 4)
    assert bool(jnp.all(jnp.isfinite(q)))
    np.testing.assert_allclose(np.asarray(jnp.sum(q, axis=-1)), 1.0, atol=1.0e-6)

    # Exact formula check on non-extreme entry: q_0 = 1/(1+sum e^z_m), q_m = e^z_m/(1+sum e^z_m).
    z_ref = z_np[2, 1, 7].astype(np.float64)
    denom = 1.0 + float(np.sum(np.exp(z_ref)))
    exp_q = np.array([1.0, *np.exp(z_ref)], dtype=np.float64) / denom
    np.testing.assert_allclose(np.asarray(q[2, 1, 7]), exp_q, atol=1.0e-6)

    # Exact gradient check: dL/dz_m == (w / (3 * 34 * sum(w))) * (q_m - 1[tgt == m]).
    loss_val = tier_anchored_ce_loss(z_j, tgt_j, hm_j)
    assert math.isfinite(float(loss_val)) and float(loss_val) > 0.0
    g_auto = jax.grad(lambda zz: tier_anchored_ce_loss(zz, tgt_j, hm_j))(z_j)
    assert bool(jnp.all(jnp.isfinite(g_auto)))
    oh_nz = (tgt_j[..., None] == jnp.arange(1, 4, dtype=jnp.int32)[None, None, None, :]).astype(
        jnp.float32
    )
    w = hm_j.astype(jnp.float32)
    scale = w[:, None, None, None] / (jnp.sum(w) * 3.0 * 34.0)
    g_exact = scale * (q[..., 1:4] - oh_nz)
    np.testing.assert_allclose(np.asarray(g_auto), np.asarray(g_exact), atol=1.0e-6)

    # Zero-mask safety: exact 0.0 loss and 0.0 grad, zero NaNs.
    z_hm = jnp.zeros((b_sz,), dtype=jnp.bool_)
    assert float(tier_anchored_ce_loss(z_j, tgt_j, z_hm)) == 0.0
    g_zero = jax.grad(lambda zz: tier_anchored_ce_loss(zz, tgt_j, z_hm))(z_j)
    assert bool(jnp.all(g_zero == 0.0)) and bool(jnp.all(jnp.isfinite(g_zero)))

    # Expected settlement points check for both (3, 4) and (3, 3) tier_mean_pts shapes.
    t_means_34 = np.array(
        [
            [0.0, 1300.0, 5200.0, 8000.0],
            [0.0, 2000.0, 5800.0, 12000.0],
            [0.0, 1500.0, 4800.0, 8000.0],
        ],
        dtype=np.float32,
    )
    epts_34 = expected_ron_pts_from_tier_probs(q, t_means_34)
    epts_33 = expected_ron_pts_from_tier_probs(q, t_means_34[:, 1:4])
    assert epts_34.shape == (b_sz, 3, 34)
    np.testing.assert_allclose(np.asarray(epts_34), np.asarray(epts_33), atol=1.0e-5)
    manual = np.sum(np.asarray(q)[..., 1:4] * t_means_34[None, :, None, 1:4], axis=-1)
    np.testing.assert_allclose(np.asarray(epts_34), manual, rtol=1.0e-5, atol=1.0e-3)


def test_tier_head_beats_factored_baseline_on_report2_wait_value_correlation() -> None:
    """Test 8: Arm-4 tier head converges & beats value-blind p_danger * mean_pts MSE by >50%."""
    actor_params, cfg, width = _init_5m_or_mock_actor(seed=29)
    trunk_sha = hash_non_belief_params(actor_params)
    arm3_p = {k: jnp.array(actor_params[k], copy=True) for k in BELIEF_KEYS}
    tier_p = init_tier_head_params(width)
    tier_o = init_probe_opt_state(tier_p)

    step_tier_jit = jax.jit(
        lambda p, o, e, t, hm, lr: tier_train_step_on_enc(
            p, o, e, t, hm, lr, wd=1.0e-4, grad_clip=1.0
        )
    )

    rng = np.random.default_rng(704501)
    t_stats = TierStatsAccum()
    n_steps = 220
    losses: list[float] = []
    for st_i in range(1, n_steps + 1):
        enc, rtier, rpts, _, _ = _make_report2_wait_value_batch(rng, 64, width)
        t_stats.update(rtier, rpts)
        lr_v = cosine_lr(st_i, n_steps, peak=8.0e-2, min_lr=5.0e-3, warmup=10)
        tier_p, tier_o, m = step_tier_jit(
            tier_p,
            tier_o,
            jnp.asarray(enc, jnp.bfloat16),
            jnp.asarray(rtier),
            jnp.ones((64,), jnp.bool_),
            jnp.float32(lr_v),
        )
        losses.append(float(m["arm4_tier_loss"]))

    assert math.isfinite(losses[0]) and losses[-1] < losses[0] * 0.35
    tier_means, global_mean_pts = t_stats.finalize()
    np.testing.assert_allclose(tier_means[:, 1], 1300.0, atol=1.0)
    np.testing.assert_allclose(tier_means[:, 2], 5200.0, atol=1.0)
    np.testing.assert_allclose(tier_means[:, 3], 8000.0, atol=1.0)

    # Held-out evaluation: compare Arm-4 anchored 3x34x4 head vs oracle value-blind factored MSE!
    val_rng = np.random.default_rng(704601)
    enc_v, rtier_v, rpts_v, _, true_pd_v = _make_report2_wait_value_batch(val_rng, 256, width)
    q_v = tier_probs_from_logits(tier_head_forward(tier_p, jnp.asarray(enc_v, jnp.bfloat16)))
    metrics = compute_tier_head_metrics(
        q_v, true_pd_v, rtier_v, rpts_v, tier_means, global_mean_pts
    )

    assert metrics["count"] == 256 * 3 * 34
    assert all(c > 0 for c in metrics["tier_counts"])
    assert metrics["tier_nll"] < 0.05
    assert metrics["tier_brier"] < 0.02
    assert metrics["settlement_pts_mse"] < metrics["factored_pts_mse"] * 0.5
    assert metrics["settlement_pts_mse_gain_pct"] > 50.0

    # Streaming accumulator parity (1-row chunks match batch compute_tier_head_metrics to 1e-10).
    acc = TierHeadEvalAccum(tier_means, global_mean_pts)
    q_v_np = np.asarray(q_v)
    for i in range(16):
        acc.update(
            q_v_np[i : i + 1],
            true_pd_v[i : i + 1],
            rtier_v[i : i + 1],
            rpts_v[i : i + 1],
        )
    batch_16 = compute_tier_head_metrics(
        q_v_np[:16], true_pd_v[:16], rtier_v[:16], rpts_v[:16], tier_means, global_mean_pts
    )
    stream_16 = acc.finalize()
    assert abs(stream_16["tier_nll"] - batch_16["tier_nll"]) < 1.0e-10
    assert abs(stream_16["tier_brier"] - batch_16["tier_brier"]) < 1.0e-10
    assert abs(stream_16["settlement_pts_mse"] - batch_16["settlement_pts_mse"]) < 1.0e-8
    assert abs(stream_16["factored_pts_mse"] - batch_16["factored_pts_mse"]) < 1.0e-8

    # Summary formatter displays arm4_tier when present.
    summary = format_calibration_summary({"ood": {"arm4_tier": metrics}})
    assert "arm4_tier" in summary and "pts_mse=" in summary and "factored=" in summary

    # Checkpoint round-trip: belief_nwm_tier.safetensors preserves bit-exact frozen trunk + meta.
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tier_ckpt = save_tier_probe_checkpoint(
            actor_params, cfg, {"source": "unit_test"}, trunk_sha, arm3_p, tier_p, td_p
        )
        assert tier_ckpt.name == "belief_nwm_tier.safetensors"
        t_meta, t_tensors = read_safetensors_meta_and_tensors(tier_ckpt)
        assert t_meta["b2_mode"] == "norm_wait_mass"
        assert t_meta["b2_tier_mode"] == "anchored_3x34x4"
        assert t_meta["trunk_sha256"] == trunk_sha
        assert "belief.w_b2_tier" in t_tensors and "belief.b_b2_tier" in t_tensors
        assert t_tensors["belief.w_b2_tier"].shape == (9, width)
        assert t_tensors["belief.b_b2_tier"].shape == (9,)
        assert hash_non_belief_params(t_tensors) == trunk_sha
        for k, orig in actor_params.items():
            if not k.startswith("belief."):
                np.testing.assert_array_equal(t_tensors[k], np.asarray(orig))
        # Wave-34A P1-1 regression: strict=True loaders MUST ignore optional belief.w/b_b2_tier keys.
        from hydra3_tpu.safetensors_io import load_safetensors_params

        loaded_strict = load_safetensors_params(tier_ckpt, cfg, strict=True)
        assert "belief.w_b2_tier" not in loaded_strict
        assert "belief.b_b2_tier" not in loaded_strict
        np.testing.assert_array_equal(
            np.asarray(loaded_strict["stem.gamma"]), np.asarray(actor_params["stem.gamma"])
        )

        tampered = {**actor_params, "stem.gamma": actor_params["stem.gamma"] + jnp.float32(1.0e-5)}
        _assert_raises(
            RuntimeError,
            "Trunk mutated",
            save_tier_probe_checkpoint,
            tampered,
            cfg,
            {},
            trunk_sha,
            arm3_p,
            tier_p,
            td_p / "bad",
        )
