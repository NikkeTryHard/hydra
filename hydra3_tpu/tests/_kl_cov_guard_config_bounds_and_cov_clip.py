from __future__ import annotations

try:
    from _kl_cov_guard_common import (
        Any,
        V72RlConfig,
        _compute_on_policy_logp_bk,
        _dense_to_ragged,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_kl_cov_penalty,
        init_model_params,
        jax,
        jnp,
        kl_cov_selection_mask,
        kl_cov_selection_weights,
        math,
        np,
    )
except ModuleNotFoundError:
    from tests._kl_cov_guard_common import (
        Any,
        V72RlConfig,
        _compute_on_policy_logp_bk,
        _dense_to_ragged,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_kl_cov_penalty,
        init_model_params,
        jax,
        jnp,
        kl_cov_selection_mask,
        kl_cov_selection_weights,
        math,
        np,
    )


def test_config_defaults_and_bounds() -> None:
    """V72RlConfig defaults KL-Cov off and enforces mode, coef, and on-policy no-op guards."""
    cfg_default = V72RlConfig()
    assert cfg_default.kl_cov_frac == 0.0
    assert cfg_default.kl_cov_coef == 0.0
    assert cfg_default.kl_cov_mode == "clip_cov"

    for ok_kw in (
        {"kl_cov_frac": 0.0, "kl_cov_coef": 0.0},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.0, "kl_cov_mode": "clip_cov"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 0.5, "kl_cov_mode": "CLIP_COV"},
        {"kl_cov_frac": 1.0, "kl_cov_coef": 0.0, "kl_cov_mode": "clip_cov"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 2.5, "kl_cov_mode": "ema"},
        {"kl_cov_frac": 0.0, "kl_cov_coef": 2.5, "kl_cov_mode": "old"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 0.0, "kl_cov_mode": "old"},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.0, "kl_cov_mode": "old", "ppo_epochs": 2},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.0, "kl_cov_mode": "old", "num_minibatches": 2},
    ):
        cfg_ok = V72RlConfig(**ok_kw)
        assert cfg_ok.kl_cov_frac == ok_kw["kl_cov_frac"]
        assert cfg_ok.kl_cov_coef == ok_kw["kl_cov_coef"]
        if "kl_cov_mode" in ok_kw:
            assert cfg_ok.kl_cov_mode == str(ok_kw["kl_cov_mode"]).lower()

    for bad_kw in (
        {"kl_cov_frac": -1.0e-6},
        {"kl_cov_frac": 1.0001},
        {"kl_cov_frac": float("nan")},
        {"kl_cov_frac": float("inf")},
        {"kl_cov_frac": float("-inf")},
        {"kl_cov_coef": -1.0e-6},
        {"kl_cov_coef": float("nan")},
        {"kl_cov_coef": float("inf")},
        {"kl_cov_coef": float("-inf")},
        {"kl_cov_mode": "unknown"},
        # clip_cov enforces coef in [0.0, 1.0]
        {"kl_cov_mode": "clip_cov", "kl_cov_coef": 1.01},
        {"kl_cov_frac": 0.002, "kl_cov_coef": 1.5, "kl_cov_mode": "clip_cov"},
        # mode="old" MUST fail fast when ppo_epochs == 1 and num_minibatches == 1
        {
            "kl_cov_mode": "old",
            "kl_cov_frac": 0.002,
            "kl_cov_coef": 1.0,
            "ppo_epochs": 1,
            "num_minibatches": 1,
        },
    ):
        raised = False
        try:
            V72RlConfig(**bad_kw)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for V72RlConfig({bad_kw})"

    # actor_minibatch_loss fails closed when kl_cov_mode="ema" is active and ema_logp is None.
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1150)
    batch_no_ema = _make_dense_batch(b_sz=4, seed=1150)
    batch_no_ema["ema_logp"] = None
    rl_ema_active = V72RlConfig(
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        dr_control_variate=False,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_cov_frac=0.25,
        kl_cov_coef=1.0,
        kl_cov_mode="ema",
    )
    raised_ema = False
    try:
        actor_minibatch_loss(params, cfg, rl_ema_active, **batch_no_ema)
    except ValueError:
        raised_ema = True
    assert raised_ema, "Expected ValueError for kl_cov_mode='ema' with ema_logp=None"


def test_bit_exact_disabled_parity() -> None:
    """Disabled KL-Cov matches HEAD bit-for-bit (atol=0, rtol=0) and omits kl_cov_* aux keys."""
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1151)
    dense_batch = _make_dense_batch(b_sz=8, seed=1152, lc_vals=[4, 5, 1, 6, 4, 3, 5, 2])
    ragged_batch = _dense_to_ragged(dense_batch)

    base_kw: dict[str, Any] = {
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
    }
    rl_ref = V72RlConfig(**base_kw)
    disabled_variants = (
        ("clip_zero_coef", V72RlConfig(**base_kw, kl_cov_frac=0.25, kl_cov_coef=0.0)),
        ("clip_zero_frac", V72RlConfig(**base_kw, kl_cov_frac=0.0, kl_cov_coef=0.5)),
        (
            "ema_zero_frac",
            V72RlConfig(**base_kw, kl_cov_frac=0.0, kl_cov_coef=2.0, kl_cov_mode="ema"),
        ),
        (
            "old_zero_coef",
            V72RlConfig(**base_kw, kl_cov_frac=0.25, kl_cov_coef=0.0, kl_cov_mode="old"),
        ),
    )

    for batch_kind, batch in (("dense", dense_batch), ("ragged", ragged_batch)):
        (l_ref, aux_ref), g_ref = jax.value_and_grad(
            lambda p, b=batch: actor_minibatch_loss(p, cfg, rl_ref, **b), has_aux=True
        )(params)
        for key in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
            assert key not in aux_ref, f"Disabled aux must omit {key} ({batch_kind})"

        for label, rl_dis in disabled_variants:
            (l_dis, aux_dis), g_dis = jax.value_and_grad(
                lambda p, b=batch, r=rl_dis: actor_minibatch_loss(p, cfg, r, **b), has_aux=True
            )(params)
            np.testing.assert_array_equal(np.asarray(l_dis), np.asarray(l_ref))
            assert set(aux_dis) == set(aux_ref)
            for k_aux, v_ref in aux_ref.items():
                np.testing.assert_array_equal(np.asarray(aux_dis[k_aux]), np.asarray(v_ref))
            for k_p in params:
                np.testing.assert_array_equal(
                    np.asarray(g_dis[k_p]),
                    np.asarray(g_ref[k_p]),
                    err_msg=f"Bit-exact grad drift ({batch_kind}, {label}) on {k_p}",
                )


def test_selection_weights_top_k_fractional_and_shape_validation() -> None:
    """Exact top-k positive-cov selection, fractional small-batch scaling, and shape checks."""
    # Upfront shape mismatch checks (even when frac == 0.0 / coef == 0.0).
    a4 = jnp.zeros((4,), dtype=jnp.float32)
    a22 = jnp.zeros((2, 2), dtype=jnp.float32)
    b4 = jnp.ones((4,), dtype=jnp.bool_)
    for fn_call in (
        lambda: kl_cov_selection_weights(a4, a22, b4, kl_cov_frac=0.0),
        lambda: kl_cov_selection_weights(a4, a4, b4.reshape(2, 2), kl_cov_frac=0.25),
        lambda: kl_cov_selection_mask(a22, a4, b4, kl_cov_frac=0.25),
        lambda: compute_kl_cov_penalty(a4, a4, a22, b4, kl_cov_frac=0.0, kl_cov_coef=0.0),
        lambda: compute_kl_cov_penalty(a4, a22, a4, b4, kl_cov_frac=0.25, kl_cov_coef=1.0),
    ):
        raised = False
        try:
            fn_call()
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on shape mismatch"

    # 6 valid tokens + 4 invalid padded tokens (including extreme/NaN/Inf sentinels).
    # Valid sums: sum(old_lp[0:6]) = -6.0 -> mean = -1.0; sum(adv[0:6]) = 0.0 -> mean = 0.0.
    # Expected valid covs:
    #   idx 0: (+0.9)*(+3.0) = +2.70  (rank 1, positive)
    #   idx 1: (-0.8)*(-2.0) = +1.60  (rank 2, positive)
    #   idx 2: (+0.5)*(+1.0) = +0.50  (rank 4, positive)
    #   idx 3: (+0.2)*(-0.5) = -0.10  (negative -> entropy-increasing, never selected)
    #   idx 4: (-0.4)*(+0.5) = -0.20  (negative -> entropy-increasing, never selected)
    #   idx 5: (-0.4)*(-2.0) = +0.80  (rank 3, positive)
    old_lp = jnp.array(
        [-0.1, -1.8, -0.5, -0.8, -1.4, -1.4, 1.0e6, float("nan"), float("inf"), -1.0e6],
        dtype=jnp.float32,
    )
    adv = jnp.array(
        [3.0, -2.0, 1.0, -0.5, 0.5, -2.0, 1.0e6, float("nan"), float("inf"), -1.0e6],
        dtype=jnp.float32,
    )
    valid = jnp.array(
        [True, True, True, True, True, True, False, False, False, False],
        dtype=jnp.bool_,
    )
    expected_cov = np.array([2.70, 1.60, 0.50, -0.10, -0.20, 0.80, 0.0, 0.0, 0.0, 0.0], np.float32)

    # frac = 1/3 -> frac * n_valid = 2.0 -> exact top 2 positive valid indices {0, 1} with weight 1.0
    w2, cov2 = kl_cov_selection_weights(old_lp, adv, valid, kl_cov_frac=1.0 / 3.0)
    np.testing.assert_allclose(np.asarray(cov2), expected_cov, atol=1.0e-5)
    np.testing.assert_array_equal(
        np.asarray(w2),
        np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    # frac = 0.5 -> round(6 * 0.5) = 3 -> exact top 3 positive valid indices {0, 1, 5}
    mask3, _ = kl_cov_selection_mask(old_lp, adv, valid, kl_cov_frac=0.5)
    np.testing.assert_array_equal(
        np.asarray(mask3),
        np.array([True, True, False, False, False, True, False, False, False, False]),
    )

    # frac = 1.0 -> negative-cov tokens {3, 4} MUST NOT be selected
    mask_all_pos, _ = kl_cov_selection_mask(old_lp, adv, valid, kl_cov_frac=1.0)
    np.testing.assert_array_equal(
        np.asarray(mask_all_pos),
        np.array([True, True, True, False, False, True, False, False, False, False]),
    )

    # P1 fractional weight check: frac * n_valid = 0.25 (n_valid=6, frac=0.25/6)
    frac_sub = 0.25 / 6.0
    w_sub, _ = kl_cov_selection_weights(old_lp, adv, valid, kl_cov_frac=frac_sub)
    expected_w_sub = np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(np.asarray(w_sub), expected_w_sub, rtol=1.0e-6, atol=1.0e-6)
    assert math.isclose(float(jnp.sum(w_sub)) / 6.0, frac_sub, rel_tol=1.0e-6, abs_tol=1.0e-7)

    kl_vals = jnp.array([0.4, 0.2, 0.9, 5.0, 7.0, 0.3, 100.0, 200.0, 300.0, 400.0], jnp.float32)
    loss_sub, met_sub = compute_kl_cov_penalty(
        old_lp, adv, kl_vals, valid, kl_cov_frac=frac_sub, kl_cov_coef=1.5
    )
    assert math.isclose(float(loss_sub), 1.5 * (0.25 * 0.4) / 6.0, rel_tol=1.0e-6, abs_tol=1.0e-7)
    assert math.isclose(float(met_sub["kl_cov_active_frac"]), frac_sub, rel_tol=1.0e-6)
    assert math.isclose(float(met_sub["kl_cov_pos_cov_mean"]), 2.70, rel_tol=1.0e-5)

    # P1 realistic 1v3 league microbatch check: B=512, n_valid=435, frac=0.001 -> mass=0.435
    rng_lg = np.random.default_rng(118)
    old_lg = jnp.asarray(rng_lg.normal(-1.0, 0.8, size=(512,)).astype(np.float32))
    adv_lg = jnp.asarray(rng_lg.normal(0.0, 1.0, size=(512,)).astype(np.float32))
    val_lg = jnp.arange(512) < 435
    w_lg, _ = kl_cov_selection_weights(old_lg, adv_lg, val_lg, kl_cov_frac=0.001)
    assert math.isclose(float(jnp.sum(w_lg)), 0.435, rel_tol=1.0e-5, abs_tol=1.0e-6)
    assert math.isclose(float(jnp.sum(w_lg)) / 435.0, 0.001, rel_tol=1.0e-5, abs_tol=1.0e-7)

    # Exact token-mean penalty scaling and permutation invariance on 2D [2, 5] layout.
    loss_1d, met_1d = compute_kl_cov_penalty(
        old_lp, adv, kl_vals, valid, kl_cov_frac=1.0 / 3.0, kl_cov_coef=1.5
    )
    expected_loss = 1.5 * (0.4 + 0.2) / 6.0
    assert math.isclose(float(loss_1d), expected_loss, rel_tol=1.0e-6, abs_tol=1.0e-6)
    assert math.isclose(float(met_1d["kl_cov_active_frac"]), 2.0 / 6.0, rel_tol=1.0e-6)
    assert math.isclose(float(met_1d["kl_cov_pos_cov_mean"]), 0.5 * (2.70 + 1.60), rel_tol=1.0e-5)

    perm = np.array([7, 5, 1, 8, 3, 0, 9, 2, 6, 4], dtype=np.int32)
    loss_2d, met_2d = compute_kl_cov_penalty(
        old_lp[perm].reshape(2, 5),
        adv[perm].reshape(2, 5),
        kl_vals[perm].reshape(2, 5),
        valid[perm].reshape(2, 5),
        kl_cov_frac=1.0 / 3.0,
        kl_cov_coef=1.5,
    )
    assert math.isclose(float(loss_2d), float(loss_1d), rel_tol=1.0e-6, abs_tol=1.0e-6)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        assert math.isclose(float(met_2d[k_m]), float(met_1d[k_m]), rel_tol=1.0e-6, abs_tol=1.0e-6)


def test_on_policy_theta_eq_old_clip_cov_and_ema() -> None:
    """Under strict 1-step on-policy (theta == theta_old, ep=1, mb=1), clip_cov & ema actively damp."""
    # 1. Exact logit-space on-policy check (logits_new == logits_old):
    #    - clip_cov damps top-cov tokens' PPO gradients by (1 - coef * top_weight) and leaves
    #      low/negative-cov token gradients BIT-EXACT unchanged.
    #    - ema applies nonzero Forward-KL(pi_ema || pi_new) damping ONLY on top-cov tokens and
    #      leaves low/negative-cov token gradients BIT-EXACT unchanged.
    b_sz = 8
    chosen = jnp.zeros((b_sz,), dtype=jnp.int32)
    valid = jnp.ones((b_sz,), dtype=jnp.bool_)
    logits_onpol = jnp.array(
        [
            [2.0, 0.0, 0.0, 0.0],  # high p(a0), high +adv -> top 1 +cov
            [1.6, 0.0, 0.0, 0.0],  # high p(a0), high +adv -> top 2 +cov
            [-0.5, 0.5, 0.5, 0.5],  # low p(a0), +adv -> negative cov
            [-0.6, 0.5, 0.5, 0.5],  # low p(a0), +adv -> negative cov
            [-0.2, 0.2, 0.2, 0.2],  # low p(a0), slight -adv -> small +cov
            [-0.1, 0.2, 0.2, 0.2],  # low p(a0), slight -adv -> small +cov
            [1.2, 0.0, 0.0, 0.0],  # high p(a0), -adv -> negative cov
            [1.0, 0.0, 0.0, 0.0],  # high p(a0), -adv -> negative cov
        ],
        dtype=jnp.float32,
    )
    old_lp_bk = jax.nn.log_softmax(logits_onpol, axis=-1)
    ch_old_lp = old_lp_bk[jnp.arange(b_sz), chosen]
    # Slightly less confident EMA policy (represents lagged R-NaD anchor before recent sharpening).
    ema_lp_bk = jax.nn.log_softmax(logits_onpol * jnp.float32(0.5), axis=-1)
    p_ema_bk = jnp.exp(ema_lp_bk)
    adv = jnp.array([2.5, 2.0, 0.8, 0.6, -0.1, -0.1, -2.5, -3.2], dtype=jnp.float32)

    top_w, _ = kl_cov_selection_weights(ch_old_lp, adv, valid, kl_cov_frac=0.25)
    np.testing.assert_array_equal(
        np.asarray(top_w),
        np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )

    def _ppo_per_row(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        ch_lp = lp[jnp.arange(b_sz), chosen]
        ratio = jnp.exp(ch_lp - ch_old_lp)
        surr = jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.28) * adv)
        return -surr

    g_ppo = np.asarray(jax.grad(lambda z: jnp.mean(_ppo_per_row(z)))(logits_onpol))
    g_clip_half = np.asarray(
        jax.grad(lambda z: jnp.mean(_ppo_per_row(z) * (1.0 - 0.5 * top_w)))(logits_onpol)
    )
    g_clip_full = np.asarray(
        jax.grad(lambda z: jnp.mean(_ppo_per_row(z) * (1.0 - 1.0 * top_w)))(logits_onpol)
    )

    def _ppo_plus_ema_cov(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        kl_ema = jnp.sum(p_ema_bk * (ema_lp_bk - lp), axis=-1)
        l_kc, _ = compute_kl_cov_penalty(
            ch_old_lp, adv, kl_ema, valid, kl_cov_frac=0.25, kl_cov_coef=1.0
        )
        return jnp.mean(_ppo_per_row(z)) + l_kc

    g_ema_cov = np.asarray(jax.grad(_ppo_plus_ema_cov)(logits_onpol))

    for idx in (0, 1):
        np.testing.assert_allclose(g_clip_half[idx], 0.5 * g_ppo[idx], rtol=1.0e-6, atol=1.0e-6)
        np.testing.assert_array_equal(g_clip_full[idx], np.zeros((4,), dtype=np.float32))
        delta_ema = g_ema_cov[idx] - g_ppo[idx]
        # EMA is less peaked than logits_onpol, so Forward-KL(pi_ema || pi_new) opposes PPO push.
        assert float(np.dot(delta_ema, g_ppo[idx])) < 0.0, (idx, delta_ema, g_ppo[idx])
        assert float(np.linalg.norm(g_ema_cov[idx])) < float(np.linalg.norm(g_ppo[idx]))
    for idx in range(2, b_sz):
        np.testing.assert_array_equal(g_clip_half[idx], g_ppo[idx])
        np.testing.assert_array_equal(g_clip_full[idx], g_ppo[idx])
        np.testing.assert_array_equal(g_ema_cov[idx], g_ppo[idx])

    # 2. End-to-end actor_minibatch_loss with TRUE on-policy old_logp from forward_model(params)!
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1181)
    params = {**params, "scorer.w_out": params["scorer.w_out"] * jnp.float32(10.0)}
    params_ema = init_model_params(cfg, seed=1182)
    params_ema = {**params_ema, "scorer.w_out": params_ema["scorer.w_out"] * jnp.float32(5.0)}

    dense_base = _make_dense_batch(b_sz=8, seed=1183, lc_vals=[4, 5, 3, 6, 4, 3, 5, 4])
    onpol_old_lp = _compute_on_policy_logp_bk(params, cfg, dense_base)
    onpol_ema_lp = _compute_on_policy_logp_bk(params_ema, cfg, dense_base)
    dense_onpol = {**dense_base, "old_logp": onpol_old_lp, "ema_logp": onpol_ema_lp}
    ragged_onpol = _dense_to_ragged(dense_onpol)

    common_onpol: dict[str, Any] = {
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.0,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
    }
    rl_base = V72RlConfig(**common_onpol)
    rl_clip = V72RlConfig(
        **common_onpol, kl_cov_frac=0.25, kl_cov_coef=0.75, kl_cov_mode="clip_cov"
    )
    rl_ema = V72RlConfig(**common_onpol, kl_cov_frac=0.25, kl_cov_coef=1.0, kl_cov_mode="ema")
    rl_ema_2x = V72RlConfig(**common_onpol, kl_cov_frac=0.25, kl_cov_coef=2.0, kl_cov_mode="ema")

    (l_base, _), g_base = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_base, **dense_onpol), has_aux=True
    )(params)
    (l_clip, aux_clip), g_clip = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_clip, **dense_onpol), has_aux=True
    )(params)
    (l_clip_rag, aux_clip_rag), g_clip_rag = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_clip, **ragged_onpol), has_aux=True
    )(params)
    (l_ema, aux_ema), g_ema = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_ema, **dense_onpol), has_aux=True
    )(params)
    (l_ema_rag, aux_ema_rag), g_ema_rag = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_ema, **ragged_onpol), has_aux=True
    )(params)
    l_ema_2x, aux_ema_2x = actor_minibatch_loss(params, cfg, rl_ema_2x, **dense_onpol)

    # Confirm genuine on-policy batch: approx_kl ~ 0.0!
    assert abs(float(aux_clip["approx_kl"])) < 1.0e-5

    # clip_cov actively damps on-policy gradients and matches dense vs ragged!
    assert float(aux_clip["kl_cov_loss"]) == 0.0
    assert 0.0 < float(aux_clip["kl_cov_active_frac"]) <= 0.25 + 1.0e-6
    assert float(aux_clip["kl_cov_pos_cov_mean"]) > 0.0
    g_clip_shift = max(float(jnp.max(jnp.abs(g_clip[k] - g_base[k]))) for k in params)
    assert g_clip_shift > 1.0e-4, f"clip_cov must damp on-policy grads, got shift={g_clip_shift}"
    np.testing.assert_allclose(float(l_clip_rag), float(l_clip), rtol=1.0e-5, atol=1.0e-5)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        np.testing.assert_allclose(
            float(aux_clip_rag[k_m]), float(aux_clip[k_m]), rtol=1.0e-5, atol=1.0e-5
        )
    max_clip_rag_diff = max(float(jnp.max(jnp.abs(g_clip_rag[k] - g_clip[k]))) for k in params)
    assert max_clip_rag_diff < 1.0e-4, f"clip_cov dense/ragged grad diff: {max_clip_rag_diff}"

    # ema mode actively damps on-policy gradients via D_KL(pi_ema || pi_new) & scales linearly!
    assert float(aux_ema["kl_cov_loss"]) > 1.0e-5
    assert 0.0 < float(aux_ema["kl_cov_active_frac"]) <= 0.25 + 1.0e-6
    assert float(aux_ema["kl_cov_pos_cov_mean"]) > 0.0
    np.testing.assert_allclose(
        float(l_ema - l_base), float(aux_ema["kl_cov_loss"]), rtol=1.0e-5, atol=1.0e-6
    )
    np.testing.assert_allclose(
        float(aux_ema_2x["kl_cov_loss"]),
        2.0 * float(aux_ema["kl_cov_loss"]),
        rtol=1.0e-5,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        float(l_ema_2x - l_base), 2.0 * float(l_ema - l_base), rtol=1.0e-5, atol=1.0e-6
    )
    g_ema_shift = max(float(jnp.max(jnp.abs(g_ema[k] - g_base[k]))) for k in params)
    assert g_ema_shift > 1.0e-4, f"ema mode must damp on-policy grads, got shift={g_ema_shift}"
    np.testing.assert_allclose(float(l_ema_rag), float(l_ema), rtol=1.0e-5, atol=1.0e-5)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        np.testing.assert_allclose(
            float(aux_ema_rag[k_m]), float(aux_ema[k_m]), rtol=1.0e-5, atol=1.0e-5
        )
    max_ema_rag_diff = max(float(jnp.max(jnp.abs(g_ema_rag[k] - g_ema[k]))) for k in params)
    assert max_ema_rag_diff < 1.0e-4, f"ema mode dense/ragged grad diff: {max_ema_rag_diff}"
