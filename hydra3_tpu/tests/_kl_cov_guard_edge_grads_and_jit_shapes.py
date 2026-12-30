from __future__ import annotations

try:
    from _kl_cov_guard_common import (
        Any,
        V72RlConfig,
        _dense_to_ragged,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_kl_cov_penalty,
        init_model_params,
        jax,
        jnp,
        math,
        np,
    )
except ModuleNotFoundError:
    from tests._kl_cov_guard_common import (
        Any,
        V72RlConfig,
        _dense_to_ragged,
        _make_dense_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_kl_cov_penalty,
        init_model_params,
        jax,
        jnp,
        math,
        np,
    )


def test_edge_cases_zero_nan_inf_grads_and_neg_inf_double_where() -> None:
    """Zero NaN/Inf under n_valid==0, neg-cov, ties, extreme logits, and valid old_lp=-inf."""

    def _loss_and_grad(
        old_lp: jax.Array,
        adv: jax.Array,
        logits: jax.Array,
        old_dist_lp: jax.Array,
        valid: jax.Array,
        *,
        frac: float = 0.25,
        coef: float = 1.0,
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        def _fn(z: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            lp_new = jax.nn.log_softmax(z, axis=-1)
            p_old = jnp.exp(old_dist_lp)
            kl_b = jnp.sum(p_old * (old_dist_lp - lp_new), axis=-1)
            return compute_kl_cov_penalty(
                old_lp, adv, kl_b, valid, kl_cov_frac=frac, kl_cov_coef=coef
            )

        (val, met), grad = jax.value_and_grad(_fn, has_aux=True)(logits)
        return val, met, grad

    b_sz = 6
    logits_base = jnp.linspace(-1.0, 1.0, b_sz * 4, dtype=jnp.float32).reshape(b_sz, 4)
    old_dist_lp = jax.nn.log_softmax(logits_base * 0.5, axis=-1)

    # 1. n_valid == 0 (all invalid, including NaN/Inf old_lp/adv sentinels)
    val0, met0, grad0 = _loss_and_grad(
        jnp.full((b_sz,), float("nan"), dtype=jnp.float32),
        jnp.full((b_sz,), float("inf"), dtype=jnp.float32),
        logits_base,
        old_dist_lp,
        jnp.zeros((b_sz,), dtype=jnp.bool_),
    )
    assert float(val0) == 0.0
    assert float(met0["kl_cov_active_frac"]) == 0.0
    assert float(met0["kl_cov_pos_cov_mean"]) == 0.0
    assert bool(jnp.all(jnp.isfinite(grad0)))
    np.testing.assert_array_equal(np.asarray(grad0), np.zeros((b_sz, 4), dtype=np.float32))

    # 2. All-negative covariance (strictly anti-correlated logp and adv -> entropy-increasing)
    old_lp_neg = jnp.array([-0.1, -0.4, -0.7, -1.3, -1.6, -1.9], dtype=jnp.float32)
    adv_neg = jnp.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=jnp.float32)
    val_neg, met_neg, grad_neg = _loss_and_grad(
        old_lp_neg, adv_neg, logits_base, old_dist_lp, jnp.ones((b_sz,), dtype=jnp.bool_)
    )
    assert float(val_neg) == 0.0
    assert float(met_neg["kl_cov_active_frac"]) == 0.0
    assert float(met_neg["kl_cov_pos_cov_mean"]) == 0.0
    np.testing.assert_array_equal(np.asarray(grad_neg), np.zeros((b_sz, 4), dtype=np.float32))

    # 3. All-identical positive covariance ties (exact IEEE-754 binary floats -> every cov == +0.5)
    old_lp_tie = jnp.array([-0.25, -1.25, -0.25, -1.25, -0.25, -1.25], dtype=jnp.float32)
    adv_tie = jnp.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=jnp.float32)
    val_tie, met_tie, grad_tie = _loss_and_grad(
        old_lp_tie, adv_tie, logits_base, old_dist_lp, jnp.ones((b_sz,), dtype=jnp.bool_), frac=0.25
    )
    assert math.isfinite(float(val_tie)) and float(val_tie) > 0.0
    assert math.isclose(float(met_tie["kl_cov_active_frac"]), 1.0, rel_tol=1.0e-6)
    assert math.isclose(float(met_tie["kl_cov_pos_cov_mean"]), 0.5, rel_tol=1.0e-6)
    assert bool(jnp.all(jnp.isfinite(grad_tie)))

    # 4. All-zero covariance ties (constant adv -> cov == 0.0 everywhere -> none selected)
    val_zero, met_zero, grad_zero = _loss_and_grad(
        old_lp_tie,
        jnp.ones((b_sz,), dtype=jnp.float32),
        logits_base,
        old_dist_lp,
        jnp.ones((b_sz,), dtype=jnp.bool_),
    )
    assert float(val_zero) == 0.0
    assert float(met_zero["kl_cov_active_frac"]) == 0.0
    np.testing.assert_array_equal(np.asarray(grad_zero), np.zeros((b_sz, 4), dtype=np.float32))

    # 5. Extreme logits (+500 / -500) -> finite Forward-KL loss and bounded [-1, 1] logit gradient
    logits_ext = jnp.array(
        [
            [500.0, -500.0, 0.0, -250.0],
            [-500.0, 500.0, -100.0, 0.0],
            [400.0, 400.0, -400.0, -400.0],
            [-300.0, 0.0, 300.0, -300.0],
            [250.0, -250.0, 250.0, -250.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    val_ext, _, grad_ext = _loss_and_grad(
        old_lp_tie, adv_tie, logits_ext, old_dist_lp, jnp.ones((b_sz,), dtype=jnp.bool_), frac=0.5
    )
    assert math.isfinite(float(val_ext)) and float(val_ext) > 0.0
    assert bool(jnp.all(jnp.isfinite(grad_ext)))
    assert float(jnp.max(jnp.abs(grad_ext))) <= 1.0 + 1.0e-6

    # 6. End-to-end actor_minibatch_loss with n_valid == 0, extreme uncapped logits, AND
    #    explicit valid-action old_lp == -inf / ema_lp == -inf double-where guard across all modes!
    cfg_uncapped = _tiny_actor_cfg(logit_softcap=0.0)
    params_ext = init_model_params(cfg_uncapped, seed=1156)
    params_ext = {**params_ext, "scorer.w_out": params_ext["scorer.w_out"] * jnp.float32(250.0)}

    base_edge_kw: dict[str, Any] = {
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.0,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "kl_cov_frac": 0.25,
    }
    mode_cfgs = (
        V72RlConfig(**base_edge_kw, kl_cov_coef=0.8, kl_cov_mode="clip_cov"),
        V72RlConfig(**base_edge_kw, kl_cov_coef=1.0, kl_cov_mode="ema"),
        V72RlConfig(**base_edge_kw, kl_cov_coef=1.0, kl_cov_mode="old", ppo_epochs=2),
    )

    batch_no_hero = _make_dense_batch(b_sz=4, seed=1157, hero_vals=[False, False, False, False])
    batch_lc1 = _make_dense_batch(b_sz=4, seed=1158, lc_vals=[1, 1, 1, 1])
    batch_ext = _make_dense_batch(b_sz=4, seed=1159, lc_vals=[4, 5, 3, 4])

    for rl_m in mode_cfgs:
        (l_nh, aux_nh), g_nh = jax.value_and_grad(
            lambda p, r=rl_m: actor_minibatch_loss(p, cfg_uncapped, r, **batch_no_hero),
            has_aux=True,
        )(params_ext)
        assert float(l_nh) == 0.0
        assert float(aux_nh["kl_cov_loss"]) == 0.0
        assert float(aux_nh["kl_cov_active_frac"]) == 0.0
        assert float(aux_nh["kl_cov_pos_cov_mean"]) == 0.0
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_nh))

        (l_lc1, aux_lc1), g_lc1 = jax.value_and_grad(
            lambda p, r=rl_m: actor_minibatch_loss(p, cfg_uncapped, r, **batch_lc1),
            has_aux=True,
        )(params_ext)
        assert float(l_lc1) == 0.0
        assert float(aux_lc1["kl_cov_loss"]) == 0.0
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_lc1))

        (l_e, aux_e), g_e = jax.value_and_grad(
            lambda p, r=rl_m: actor_minibatch_loss(p, cfg_uncapped, r, **batch_ext),
            has_aux=True,
        )(params_ext)
        assert math.isfinite(float(l_e))
        assert math.isfinite(float(aux_e["kl_cov_loss"]))
        assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_e))

    # P2-4 explicit regression: valid legal action has old_lp = -inf and ema_lp = -inf
    # (pos_old == False / pos_ema == False on valid slot) -> strictly finite loss & grads!
    old_inf = np.asarray(batch_ext["old_logp"]).copy()
    ema_inf = np.asarray(batch_ext["ema_logp"]).copy()
    ch_arr = np.asarray(batch_ext["chosen_local"], dtype=np.int32)
    lc_arr = np.asarray(batch_ext["legal_counts"], dtype=np.int32)
    for b in range(4):
        other_k = (int(ch_arr[b]) + 1) % int(lc_arr[b])
        old_inf[b, other_k] = -np.inf
        ema_inf[b, other_k] = -np.inf
    batch_neg_inf = {
        **batch_ext,
        "old_logp": jnp.asarray(old_inf, dtype=jnp.float32),
        "ema_logp": jnp.asarray(ema_inf, dtype=jnp.float32),
    }
    rag_neg_inf = _dense_to_ragged(batch_neg_inf)

    cfg_std = _tiny_actor_cfg()
    params_std = init_model_params(cfg_std, seed=1162)
    for rl_m in mode_cfgs:
        for b_kind, b_in in (("dense", batch_neg_inf), ("ragged", rag_neg_inf)):
            (l_inf, aux_inf), g_inf = jax.value_and_grad(
                lambda p, r=rl_m, bi=b_in: actor_minibatch_loss(p, cfg_std, r, **bi),
                has_aux=True,
            )(params_std)
            assert math.isfinite(float(l_inf)), (rl_m.kl_cov_mode, b_kind, l_inf)
            assert math.isfinite(float(aux_inf["kl_cov_loss"])), (rl_m.kl_cov_mode, b_kind)
            assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_inf)), (
                f"Non-finite gradient under valid old_lp/ema_lp == -inf ({rl_m.kl_cov_mode}, {b_kind})"
            )


def test_selective_gradient_damping_old_mode_multi_mb() -> None:
    """Multi-mb KL-Cov ('old') damps ONLY high-positive-cov tokens vs global entropy bonus."""
    b_sz = 8
    chosen = jnp.zeros((b_sz,), dtype=jnp.int32)
    valid = jnp.ones((b_sz,), dtype=jnp.bool_)

    logits_old = jnp.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [1.6, 0.0, 0.0, 0.0],
            [-0.5, 0.5, 0.5, 0.5],
            [-0.6, 0.5, 0.5, 0.5],
            [-0.2, 0.2, 0.2, 0.2],
            [-0.1, 0.2, 0.2, 0.2],
            [1.2, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    old_lp_bk = jax.nn.log_softmax(logits_old, axis=-1)
    p_old_bk = jnp.exp(old_lp_bk)
    ch_old_lp = old_lp_bk[jnp.arange(b_sz), chosen]
    adv = jnp.array([2.5, 2.0, 0.8, 0.6, -0.1, -0.1, -2.5, -3.2], dtype=jnp.float32)

    def _ppo_loss(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        ch_lp = lp[jnp.arange(b_sz), chosen]
        ratio = jnp.exp(ch_lp - ch_old_lp)
        surr = jnp.minimum(ratio * adv, jnp.clip(ratio, 0.8, 1.28) * adv)
        return -jnp.mean(surr)

    # Shift logits one small PPO step away from logits_old (as on mb >= 1 / ep >= 1).
    logits_new = logits_old - jnp.float32(0.4) * jax.grad(_ppo_loss)(logits_old)

    def _ppo_plus_kl_cov(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        kl_fwd = jnp.sum(p_old_bk * (old_lp_bk - lp), axis=-1)
        l_kc, _ = compute_kl_cov_penalty(
            ch_old_lp, adv, kl_fwd, valid, kl_cov_frac=0.25, kl_cov_coef=1.0
        )
        return _ppo_loss(z) + l_kc

    def _ppo_plus_global_ent(z: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z, axis=-1)
        ent = -jnp.sum(jnp.exp(lp) * lp, axis=-1)
        return _ppo_loss(z) - jnp.float32(0.05) * jnp.mean(ent)

    g_ppo = np.asarray(jax.grad(_ppo_loss)(logits_new))
    g_klcov = np.asarray(jax.grad(_ppo_plus_kl_cov)(logits_new))
    g_ent = np.asarray(jax.grad(_ppo_plus_global_ent)(logits_new))

    for idx in (0, 1):
        delta_g = g_klcov[idx] - g_ppo[idx]
        assert float(np.dot(delta_g, g_ppo[idx])) < 0.0, (idx, delta_g, g_ppo[idx])
        assert float(np.linalg.norm(g_klcov[idx])) < float(np.linalg.norm(g_ppo[idx]))
        assert g_ppo[idx, 0] < 0.0 and delta_g[0] > 0.0

    for idx in range(2, b_sz):
        np.testing.assert_array_equal(g_klcov[idx], g_ppo[idx])
        assert float(np.linalg.norm(g_ent[idx] - g_ppo[idx])) > 1.0e-5

    # End-to-end actor_minibatch_loss dense vs ragged parity & linear scaling for mode="old".
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1153)
    params = {**params, "scorer.w_out": params["scorer.w_out"] * jnp.float32(12.0)}
    dense_batch = _make_dense_batch(b_sz=8, seed=1154, lc_vals=[4, 5, 3, 6, 4, 3, 5, 4])
    ragged_batch = _dense_to_ragged(dense_batch)

    common_rl: dict[str, Any] = {
        "ppo_epochs": 2,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.0,
        "ent_cat_weights": (0.0, 0.0, 0.0, 0.0),
        "dr_control_variate": False,
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
    }
    rl_off = V72RlConfig(**common_rl, kl_cov_frac=0.0, kl_cov_coef=0.0, kl_cov_mode="old")
    rl_c1 = V72RlConfig(**common_rl, kl_cov_frac=0.25, kl_cov_coef=1.0, kl_cov_mode="old")
    rl_c2 = V72RlConfig(**common_rl, kl_cov_frac=0.25, kl_cov_coef=2.5, kl_cov_mode="old")

    (l_off, _), g_off = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_off, **dense_batch), has_aux=True
    )(params)
    (l_c1, aux_c1), g_c1 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_c1, **dense_batch), has_aux=True
    )(params)
    l_c2, aux_c2 = actor_minibatch_loss(params, cfg, rl_c2, **dense_batch)
    (l_rag, aux_rag), g_rag = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_c1, **ragged_batch), has_aux=True
    )(params)

    assert float(aux_c1["kl_cov_loss"]) > 1.0e-5
    assert 0.0 < float(aux_c1["kl_cov_active_frac"]) <= 0.25 + 1.0e-6
    assert float(aux_c1["kl_cov_pos_cov_mean"]) > 0.0
    np.testing.assert_allclose(
        float(l_c1 - l_off), float(aux_c1["kl_cov_loss"]), rtol=1.0e-5, atol=1.0e-6
    )
    np.testing.assert_allclose(
        float(aux_c2["kl_cov_loss"]), 2.5 * float(aux_c1["kl_cov_loss"]), rtol=1.0e-5, atol=1.0e-6
    )
    np.testing.assert_allclose(
        float(l_c2 - l_off), 2.5 * float(l_c1 - l_off), rtol=1.0e-5, atol=1.0e-6
    )

    np.testing.assert_allclose(float(l_rag), float(l_c1), rtol=1.0e-5, atol=1.0e-5)
    for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
        np.testing.assert_allclose(
            float(aux_rag[k_m]), float(aux_c1[k_m]), rtol=1.0e-5, atol=1.0e-5
        )
    max_g_diff = max(float(jnp.max(jnp.abs(g_rag[k_p] - g_c1[k_p]))) for k_p in params)
    assert max_g_diff < 1.0e-4, f"Dense vs ragged KL-Cov grad diff too large: {max_g_diff}"
    g_shift = max(float(jnp.max(jnp.abs(g_c1[k_p] - g_off[k_p]))) for k_p in params)
    assert g_shift > 1.0e-4, f"Expected KL-Cov to modify actor gradients, got {g_shift}"


def test_jax_jit_static_shape_compilation() -> None:
    """jax.jit compiles cleanly with static shapes across dynamic n_valid counts for all 3 modes."""
    b_sz = 16

    @jax.jit
    def _jit_kl_cov(
        old_lp: jax.Array,
        adv: jax.Array,
        kl_vals: jax.Array,
        valid: jax.Array,
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        def _loss(kv: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            return compute_kl_cov_penalty(
                old_lp, adv, kv, valid, kl_cov_frac=0.125, kl_cov_coef=1.0
            )

        (loss_v, met_v), grad_v = jax.value_and_grad(_loss, has_aux=True)(kl_vals)
        return loss_v, met_v, grad_v

    rng = np.random.default_rng(1159)
    old_lp = jnp.asarray(rng.normal(-1.0, 0.7, size=(b_sz,)).astype(np.float32))
    adv = jnp.asarray(rng.normal(0.0, 1.0, size=(b_sz,)).astype(np.float32))
    kl_vals = jnp.asarray(np.abs(rng.normal(0.0, 0.2, size=(b_sz,))).astype(np.float32))

    # Vary dynamic n_valid from 0 to B (including sub-1 frac*n_valid = 0.125 and 0.375!).
    for n_val in (0, 1, 3, 8, 12, b_sz):
        valid = jnp.arange(b_sz) < n_val
        l_jit, m_jit, g_jit = _jit_kl_cov(old_lp, adv, kl_vals, valid)
        l_eager, m_eager = compute_kl_cov_penalty(
            old_lp, adv, kl_vals, valid, kl_cov_frac=0.125, kl_cov_coef=1.0
        )
        np.testing.assert_allclose(float(l_jit), float(l_eager), rtol=1.0e-6, atol=1.0e-6)
        for k_m in ("kl_cov_loss", "kl_cov_active_frac", "kl_cov_pos_cov_mean"):
            np.testing.assert_allclose(
                float(m_jit[k_m]), float(m_eager[k_m]), rtol=1.0e-6, atol=1.0e-6
            )
        assert bool(jnp.all(jnp.isfinite(g_jit)))

    # End-to-end jax.jit(jax.value_and_grad(actor_minibatch_loss)) for clip_cov, ema, and old.
    cfg = _tiny_actor_cfg()
    params = init_model_params(cfg, seed=1160)
    batch_base = _make_dense_batch(b_sz=8, seed=1161)

    jit_rl_cfgs = (
        V72RlConfig(
            b1_weight=0.0,
            b2_weight=0.0,
            kl_ema_beta=0.0,
            ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
            dr_control_variate=False,
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            kl_cov_frac=0.25,
            kl_cov_coef=0.5,
            kl_cov_mode="clip_cov",
        ),
        V72RlConfig(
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
        ),
        V72RlConfig(
            ppo_epochs=2,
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
            kl_cov_mode="old",
        ),
    )

    for rl_cfg in jit_rl_cfgs:

        @jax.jit
        def _jit_actor_step(
            p: dict[str, jax.Array],
            hero_m: jax.Array,
            _rc: V72RlConfig = rl_cfg,
        ) -> tuple[jax.Array, dict[str, jax.Array], dict[str, jax.Array]]:
            b_in = {**batch_base, "hero_mask": hero_m}
            (loss_v, aux_v), grads_v = jax.value_and_grad(
                lambda prm: actor_minibatch_loss(prm, cfg, _rc, **b_in), has_aux=True
            )(p)
            return loss_v, aux_v, grads_v

        for n_hero in (0, 2, 5, 8):
            hero_m = jnp.arange(8) < n_hero
            l_j, a_j, g_j = _jit_actor_step(params, hero_m)
            assert math.isfinite(float(l_j))
            assert math.isfinite(float(a_j["kl_cov_loss"]))
            assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(g_j))
            if n_hero == 0:
                assert float(a_j["kl_cov_loss"]) == 0.0
                assert float(a_j["kl_cov_active_frac"]) == 0.0
