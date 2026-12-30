from __future__ import annotations

from ._h3_ca4_common import (
    _CALIB_MOD_CACHE,
    _TPU_PKG_ROOT,
    _TRAIN_MOD_CACHE,
    HYDRA_ARENA_CONSTANT_SUM,
    HYDRA_ARENA_UTILITY,
    S4_PERM_MATRICES,
    SEQ_LEN,
    Any,
    Path,
    V72ModelConfig,
    assignment4x4_perm24_and_marginals,
    assignment_cross_entropy_and_grad,
    assignment_perm24_probs,
    assignment_rank_marginals,
    count_params,
    critic_assign4x4_ce_loss,
    expected_param_specs,
    importlib,
    infer_model_cfg_from_ckpt,
    init_model_params,
    jax,
    jnp,
    load_safetensors_metadata,
    load_safetensors_params,
    math,
    np,
    payoff_vector,
    project_assignment_gauge,
    rank4_soft_ce_loss,
    save_safetensors_params,
    st_safe_open,
    sys,
    tempfile,
    value_head_forward,
    value_head_forward_sb,
)


def _load_train_tpu_v72_module() -> Any:
    global _TRAIN_MOD_CACHE
    if _TRAIN_MOD_CACHE is None:
        script_path = _TPU_PKG_ROOT / "scripts" / "train_tpu_v72.py"
        spec = importlib.util.spec_from_file_location("train_tpu_v72_assign4x4_test", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _TRAIN_MOD_CACHE = mod
    return _TRAIN_MOD_CACHE


def _load_privq_calib_module() -> Any:
    global _CALIB_MOD_CACHE
    if _CALIB_MOD_CACHE is None:
        script_path = _TPU_PKG_ROOT / "legacy" / "scripts" / "train_privq_search_calib.py"
        spec = importlib.util.spec_from_file_location(
            "train_privq_search_calib_assign4x4_test", script_path
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _CALIB_MOD_CACHE = mod
    return _CALIB_MOD_CACHE


def _make_tiny_cfg(
    *,
    is_priv_qcritic: bool = True,
    critic_assign4x4: bool = False,
    critic_perm24: bool = False,
) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_assign4x4",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=is_priv_qcritic,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        critic_perm24=critic_perm24,
        critic_assign4x4=critic_assign4x4,
    )


@jax.jit
def _jit_assign_vmap_loss(a_batch: jax.Array, tgt: jax.Array) -> jax.Array:
    return jax.vmap(lambda x: critic_assign4x4_ce_loss(x, tgt))(a_batch)


def _central_fd_grad(
    x_np: np.ndarray,
    tgt_j: jax.Array,
    *,
    eps: float = 3.0e-3,
) -> np.ndarray:
    flat_x = x_np.reshape(-1)
    n = flat_x.size
    eye = np.eye(n, dtype=np.float32) * np.float32(eps)
    xp = (flat_x[None, :] + eye).reshape((n, *x_np.shape))
    xm = (flat_x[None, :] - eye).reshape((n, *x_np.shape))
    fp = np.asarray(_jit_assign_vmap_loss(jnp.asarray(xp), tgt_j), dtype=np.float32)
    fm = np.asarray(_jit_assign_vmap_loss(jnp.asarray(xm), tgt_j), dtype=np.float32)
    return ((fp - fm) / np.float32(2.0 * eps)).reshape(x_np.shape)


def test_a_doubly_stochastic_and_constant_sum() -> None:
    """Test (a): Doubly stochastic marginals (< 1e-6), constant-sum V=M@u (0.4), zero new params."""
    rng = np.random.default_rng(20261226)
    u_arena = np.asarray(HYDRA_ARENA_UTILITY, dtype=np.float32)
    u_tenhou7 = payoff_vector("tenhou", lambda_4th=9.0)

    # Check zero, moderate, and sharp high-variance logits (both unbatched [4, 4] and batched [B, 4, 4])
    test_batches = [
        np.zeros((4, 4), dtype=np.float32),
        rng.normal(0.0, 1.5, size=(16, 4, 4)).astype(np.float32),
        rng.normal(0.0, 4.0, size=(16, 4, 4)).astype(np.float32),
    ]
    for a_np in test_batches:
        a_c, s_24, log_q24, m_jax = assignment4x4_perm24_and_marginals(jnp.asarray(a_np))
        m_np = np.asarray(m_jax, dtype=np.float32)
        assert s_24.shape == (*a_np.shape[:-2], 24)
        assert log_q24.shape == (*a_np.shape[:-2], 24)
        assert m_np.shape == a_np.shape
        assert float(np.min(m_np)) >= -1.0e-7

        row_err = float(np.max(np.abs(np.sum(m_np, axis=-1) - 1.0)))
        col_err = float(np.max(np.abs(np.sum(m_np, axis=-2) - 1.0)))
        assert row_err < 1.0e-6, f"row sum error {row_err}"
        assert col_err < 1.0e-6, f"col sum error {col_err}"

        # Exact double-centering on A_c
        ac_np = np.asarray(a_c, dtype=np.float32)
        assert float(np.max(np.abs(np.sum(ac_np, axis=-1)))) < 1.0e-5
        assert float(np.max(np.abs(np.sum(ac_np, axis=-2)))) < 1.0e-5

        # Constant-sum V = M @ u (Arena sum == 0.4, Tenhou 7d sum == 0.0)
        v_arena = np.sum(m_np * u_arena, axis=-1)
        assert float(np.max(np.abs(np.sum(v_arena, axis=-1) - HYDRA_ARENA_CONSTANT_SUM))) < 1.0e-6
        v_t7 = np.sum(m_np * u_tenhou7, axis=-1)
        assert float(np.max(np.abs(np.sum(v_t7, axis=-1) - float(np.sum(u_tenhou7))))) < 1.0e-6

        # Downstream softmax(log(clip(M, 1e-7, 1.0))) reproduces M and constant-sum V
        rk4_logits = jnp.log(jnp.clip(m_jax, 1.0e-7, 1.0))
        m_via_sm = np.asarray(jax.nn.softmax(rk4_logits, axis=-1), dtype=np.float32)
        np.testing.assert_allclose(m_via_sm, m_np, atol=1.0e-6)
        v_via_sm = np.sum(m_via_sm * u_arena, axis=-1)
        assert float(np.max(np.abs(np.sum(v_via_sm, axis=-1) - HYDRA_ARENA_CONSTANT_SUM))) < 1.0e-6

    # Zero new parameters and exact value_head_forward / value_head_forward_sb parity
    cfg_on = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=True)
    cfg_off = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=False)
    assert expected_param_specs(cfg_on) == expected_param_specs(cfg_off)
    p_on = init_model_params(cfg_on, seed=17)
    p_off = init_model_params(cfg_off, seed=17)
    assert count_params(p_on) == count_params(p_off)
    p_on["critic.w_rank4"] = jnp.asarray(
        rng.normal(0.0, 2.0, size=(16, cfg_on.width)).astype(np.float32)
    )
    p_on["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 1.5, size=(16,)).astype(np.float32))

    B = 7
    enc = jnp.asarray(
        rng.normal(0.0, 0.5, size=(B, SEQ_LEN, cfg_on.width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    rk4, hlg, p24, a4 = value_head_forward(
        p_on, cfg_on, enc, return_perm24=True, return_assign4x4=True
    )
    assert p24 is None
    assert a4 is not None and a4.shape == (B, 4, 4)
    assert rk4.shape == (B, 4, 4)
    m_vh = np.asarray(jax.nn.softmax(rk4, axis=-1), dtype=np.float32)
    assert float(np.max(np.abs(np.sum(m_vh, axis=-1) - 1.0))) < 1.0e-6
    assert float(np.max(np.abs(np.sum(m_vh, axis=-2) - 1.0))) < 1.0e-6
    v_vh = np.sum(m_vh * u_arena[None, None, :], axis=-1)
    assert float(np.max(np.abs(np.sum(v_vh, axis=-1) - HYDRA_ARENA_CONSTANT_SUM))) < 1.0e-6

    n_sb = (B + 2) // 3
    enc_np = np.asarray(enc, dtype=np.float32)
    enc_sb = np.zeros((n_sb, 128, cfg_on.width), dtype=np.float32)
    for b_i in range(B):
        sb_i, slot = divmod(b_i, 3)
        enc_sb[sb_i, slot * SEQ_LEN : (slot + 1) * SEQ_LEN, :] = enc_np[b_i]
    rk4_sb, hlg_sb, p24_sb, a4_sb = value_head_forward_sb(
        p_on,
        cfg_on,
        jnp.asarray(enc_sb, dtype=jnp.bfloat16),
        B,
        use_pallas=False,
        return_perm24=True,
        return_assign4x4=True,
    )
    assert p24_sb is None and a4_sb is not None
    np.testing.assert_allclose(np.asarray(rk4_sb), np.asarray(rk4), atol=1.0e-4)
    np.testing.assert_allclose(np.asarray(hlg_sb), np.asarray(hlg), atol=1.0e-4)
    np.testing.assert_allclose(np.asarray(a4_sb), np.asarray(a4), atol=1.0e-4)


def test_b_exact_parity_against_pl120_decomp() -> None:
    """Test (b): Exact < 1e-6 parity against hydra3_v8/pl120_decomp.py and A=0 scale calibration."""
    rng = np.random.default_rng(20261227)
    a_np = rng.normal(0.0, 2.0, size=(24, 4, 4)).astype(np.float32)
    a_jax = jnp.asarray(a_np)

    a_c, _, log_q24, m_jax = assignment4x4_perm24_and_marginals(a_jax)
    ref_ac = project_assignment_gauge(a_np)
    ref_log_q24, _ = assignment_perm24_probs(a_np)
    ref_m, ref_v = assignment_rank_marginals(a_np)

    np.testing.assert_allclose(np.asarray(a_c), ref_ac, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(log_q24), ref_log_q24, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(m_jax), ref_m, atol=1.0e-6)
    got_v = np.asarray(m_jax, dtype=np.float64) @ HYDRA_ARENA_UTILITY
    np.testing.assert_allclose(got_v, ref_v, atol=1.0e-6)

    # Exact permutation targets across all 24 permutations in S_4
    perm_targets = S4_PERM_MATRICES.astype(np.float32)
    ref_losses, ref_grads = assignment_cross_entropy_and_grad(a_np, perm_targets)
    got_loss, got_grad = jax.value_and_grad(
        lambda x: critic_assign4x4_ce_loss(x, jnp.asarray(perm_targets), scale=0.25)
    )(a_jax)
    assert math.isclose(float(got_loss), float(0.25 * np.mean(ref_losses)), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(got_grad), (0.25 / 24.0) * ref_grads, atol=1.0e-6)

    # Doubly-stochastic soft targets (random convex combinations of S_4 permutations, same B=24 shape)
    w_raw = rng.exponential(1.0, size=(24, 24))
    w_q24 = w_raw / np.sum(w_raw, axis=-1, keepdims=True)
    m_ds_soft = np.einsum("bk,kir->bir", w_q24, S4_PERM_MATRICES).astype(np.float32)
    a_soft_np = rng.normal(0.0, 1.8, size=(24, 4, 4)).astype(np.float32)
    ref_l_ds, ref_g_ds = assignment_cross_entropy_and_grad(a_soft_np, m_ds_soft)
    got_l_ds, got_g_ds = jax.value_and_grad(
        lambda x: critic_assign4x4_ce_loss(x, jnp.asarray(m_ds_soft), scale=0.25)
    )(jnp.asarray(a_soft_np))
    assert math.isclose(float(got_l_ds), float(0.25 * np.mean(ref_l_ds)), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(got_g_ds), (0.25 / 24.0) * ref_g_ds, atol=1.0e-6)

    # Verify scale=0.25 matches 4-seat-mean rank4_soft_ce_loss gradient norm 1.000x at A=0
    a_zero = jnp.zeros((24, 4, 4), dtype=jnp.float32)
    g_assign_0 = np.asarray(
        jax.grad(lambda x: critic_assign4x4_ce_loss(x, jnp.asarray(perm_targets), scale=0.25))(
            a_zero
        ),
        dtype=np.float32,
    )
    g_rk4_0 = np.asarray(
        jax.grad(lambda x: rank4_soft_ce_loss(x, jnp.asarray(perm_targets)))(a_zero),
        dtype=np.float32,
    )
    np.testing.assert_allclose(g_assign_0, g_rk4_0, atol=1.0e-7)
    norm_ratio = float(np.linalg.norm(g_assign_0) / np.linalg.norm(g_rk4_0))
    assert math.isclose(norm_ratio, 1.0, abs_tol=1.0e-6)


def test_c_exact_9dof_gauge_invariance() -> None:
    """Test (c): Exact 9-DoF gauge invariance under A + row[:, None] + col[None, :] (< 1e-5)."""
    rng = np.random.default_rng(20261228)
    B = 12
    a_np = rng.normal(0.0, 2.0, size=(B, 4, 4)).astype(np.float32)
    row_shift = rng.normal(0.0, 8.0, size=(B, 4, 1)).astype(np.float32)
    col_shift = rng.normal(0.0, 8.0, size=(B, 1, 4)).astype(np.float32)
    a_shifted = a_np + row_shift + col_shift

    ac_1, s_1, lq_1, m_1 = assignment4x4_perm24_and_marginals(jnp.asarray(a_np))
    ac_2, s_2, lq_2, m_2 = assignment4x4_perm24_and_marginals(jnp.asarray(a_shifted))
    np.testing.assert_allclose(np.asarray(ac_1), np.asarray(ac_2), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(s_1), np.asarray(s_2), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(lq_1), np.asarray(lq_2), atol=1.0e-5)
    np.testing.assert_allclose(np.asarray(m_1), np.asarray(m_2), atol=1.0e-6)

    tgt = jnp.asarray(S4_PERM_MATRICES[rng.integers(0, 24, size=(B,))], dtype=jnp.float32)
    l_1, g_1 = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt))(jnp.asarray(a_np))
    l_2, g_2 = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt))(
        jnp.asarray(a_shifted)
    )
    assert math.isclose(float(l_1), float(l_2), abs_tol=1.0e-5)
    np.testing.assert_allclose(np.asarray(g_1), np.asarray(g_2), atol=1.0e-5)

    # Analytical gradient is strictly orthogonal to row/col gauge subspace
    g1_np = np.asarray(g_1, dtype=np.float32)
    assert float(np.max(np.abs(np.sum(g1_np, axis=-1)))) < 1.0e-6
    assert float(np.max(np.abs(np.sum(g1_np, axis=-2)))) < 1.0e-6


def test_d_gradient_fd_autodiff_soft_fallback_and_zero_rows() -> None:
    """Test (d): Central FD & autodiff parity (< 1e-4), non-DS soft fallback, all-zero rows."""
    rng = np.random.default_rng(20261229)

    # 1. Exact perm + doubly-stochastic soft rows: custom_vjp vs JAX autodiff vs central FD
    a_ds = rng.normal(0.0, 1.3, size=(4, 4, 4)).astype(np.float32)
    w_q = rng.dirichlet(np.ones(24), size=(2,))
    ds_soft = np.einsum("bk,kir->bir", w_q, S4_PERM_MATRICES).astype(np.float32)
    tgt_ds = np.concatenate([S4_PERM_MATRICES[[3, 19]].astype(np.float32), ds_soft], axis=0)
    tgt_ds_j = jnp.asarray(tgt_ds)

    def _pure_autodiff_ds(x: jax.Array) -> jax.Array:
        a_c, s_24, _, _ = assignment4x4_perm24_and_marginals(x)
        lse = jax.nn.logsumexp(s_24, axis=-1)
        dot = jnp.sum(a_c * tgt_ds_j, axis=(-2, -1))
        return jnp.float32(0.25) * jnp.mean(lse - dot)

    l_vjp, g_vjp = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_ds_j))(
        jnp.asarray(a_ds)
    )
    l_ad, g_ad = jax.value_and_grad(_pure_autodiff_ds)(jnp.asarray(a_ds))
    g_fd = _central_fd_grad(a_ds, tgt_ds_j)

    assert math.isclose(float(l_vjp), float(l_ad), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_vjp), np.asarray(g_ad), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_vjp), g_fd, atol=1.0e-4)

    # 2. Non-doubly-stochastic soft targets (same B=4 shape -> zero recompile): exact fallback + FD
    a_soft = rng.normal(0.0, 1.0, size=(4, 4, 4)).astype(np.float32)
    tgt_nonds = np.array(
        [
            [
                [0.7, 0.2, 0.1, 0.0],
                [0.6, 0.2, 0.1, 0.1],
                [0.5, 0.3, 0.1, 0.1],
                [0.4, 0.3, 0.2, 0.1],
            ],
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.0, 0.0, 0.0, 0.0],
                [0.2, 0.5, 0.2, 0.1],
                [0.0, 0.0, 0.0, 0.0],
            ],
            [
                [0.25, 0.25, 0.25, 0.25],
                [0.8, 0.1, 0.05, 0.05],
                [0.8, 0.1, 0.05, 0.05],
                [0.8, 0.1, 0.05, 0.05],
            ],
            [
                [0.5, 0.5, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.5],
                [0.2, 0.3, 0.2, 0.3],
            ],
        ],
        dtype=np.float32,
    )
    tgt_nonds_j = jnp.asarray(tgt_nonds)

    def _ref_soft_fallback(x: jax.Array) -> jax.Array:
        _, _, _, m = assignment4x4_perm24_and_marginals(x)
        return rank4_soft_ce_loss(jnp.log(jnp.clip(m, 1.0e-7, 1.0)), tgt_nonds_j)

    l_fb, g_fb = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_nonds_j))(
        jnp.asarray(a_soft)
    )
    l_ref_fb, g_ref_fb = jax.value_and_grad(_ref_soft_fallback)(jnp.asarray(a_soft))
    g_fb_fd = _central_fd_grad(a_soft, tgt_nonds_j)
    assert math.isclose(float(l_fb), float(l_ref_fb), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_fb), np.asarray(g_ref_fb), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_fb), g_fb_fd, atol=1.0e-4)

    # 3. Mixed batch (DS + non-DS soft + all-zero held-out rows): FD parity + exact 0.0 held-out grad
    a_mix = rng.normal(0.0, 1.1, size=(4, 4, 4)).astype(np.float32)
    tgt_mix = np.zeros((4, 4, 4), dtype=np.float32)
    tgt_mix[0] = S4_PERM_MATRICES[7].astype(np.float32)
    tgt_mix[1] = tgt_nonds[0]
    tgt_mix[2] = ds_soft[0]
    # tgt_mix[3] stays all-zero (held-out lane)
    tgt_mix_j = jnp.asarray(tgt_mix)

    l_mix, g_mix = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_mix_j))(
        jnp.asarray(a_mix)
    )
    g_mix_fd = _central_fd_grad(a_mix, tgt_mix_j)
    np.testing.assert_allclose(np.asarray(g_mix), g_mix_fd, atol=1.0e-4)
    np.testing.assert_array_equal(np.asarray(g_mix[3]), np.zeros((4, 4), dtype=np.float32))

    # Mutating logits of held-out zero row produces exact 0.0 loss and grad delta
    a_mix_mut = a_mix.copy()
    a_mix_mut[3] = rng.normal(0.0, 25.0, size=(4, 4)).astype(np.float32)
    l_mix_mut, g_mix_mut = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_mix_j))(
        jnp.asarray(a_mix_mut)
    )
    assert float(l_mix_mut) == float(l_mix)
    np.testing.assert_array_equal(np.asarray(g_mix_mut), np.asarray(g_mix))

    # 4. All-zero batch gives exact 0.0 loss & exact 0.0 gradient; extreme sharp DS logits have zero NaNs
    l_zero, g_zero = jax.value_and_grad(
        lambda x: critic_assign4x4_ce_loss(x, jnp.zeros((4, 4, 4), dtype=jnp.float32))
    )(jnp.asarray(a_mix))
    assert float(l_zero) == 0.0
    np.testing.assert_array_equal(np.asarray(g_zero), np.zeros((4, 4, 4), dtype=np.float32))

    a_sharp = jnp.asarray(rng.normal(0.0, 40.0, size=(8, 4, 4)).astype(np.float32))
    t_sharp = jnp.asarray(S4_PERM_MATRICES[:8].astype(np.float32))
    l_sharp, g_sharp = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, t_sharp))(a_sharp)
    assert math.isfinite(float(l_sharp)) and float(l_sharp) >= 0.0
    assert bool(jnp.all(jnp.isfinite(g_sharp)))


def test_e_config_mutual_exclusion_and_safetensors_roundtrip() -> None:
    """Test (e): Mutual-exclusion fail-closed, safetensors metadata save & infer round-trip, CLI."""
    tmod = _load_train_tpu_v72_module()

    # Config mutual-exclusion fail-closed
    for factory in (
        lambda: V72ModelConfig(is_priv_qcritic=True, critic_perm24=True, critic_assign4x4=True),
        lambda: V72ModelConfig.from_preset(
            "4m_nogru", is_priv_qcritic=True, critic_perm24=True, critic_assign4x4=True
        ),
        lambda: V72ModelConfig(is_priv_qcritic=False, critic_perm24=True, critic_assign4x4=True),
    ):
        try:
            factory()
            raise AssertionError("Expected ValueError when both critic_perm24 and critic_assign4x4")
        except ValueError:
            pass

    # Actor isolation when critic_assign4x4=True on non-privq config
    actor_cfg = V72ModelConfig.from_preset("4m_nogru", is_priv_qcritic=False, critic_assign4x4=True)
    assert actor_cfg.uses_critic_assign4x4 is False

    with tempfile.TemporaryDirectory(prefix="test_critic_assign4x4_") as td:
        tmp = Path(td)
        for assign_flag in (True, False):
            cfg = V72ModelConfig.from_preset(
                "4m_nogru", is_priv_qcritic=True, critic_assign4x4=assign_flag
            )
            assert cfg.uses_critic_assign4x4 is assign_flag
            params = init_model_params(cfg, seed=200 + int(assign_flag))
            ckpt_path = tmp / f"privq_assign4x4_{int(assign_flag)}.safetensors"
            save_safetensors_params(ckpt_path, params, cfg=cfg)

            meta = load_safetensors_metadata(ckpt_path)
            if assign_flag:
                assert meta.get("critic_assign4x4") == "true"
            else:
                assert "critic_assign4x4" not in meta

            with st_safe_open(str(ckpt_path), framework="numpy") as fh:
                keys = list(fh.keys())
                shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
                raw_meta = dict(fh.metadata() or {})

            inf_cfg = infer_model_cfg_from_ckpt(
                keys, shapes, preset="auto", is_priv_qcritic=True, metadata=raw_meta
            )
            assert inf_cfg.critic_assign4x4 is assign_flag
            assert inf_cfg.uses_critic_assign4x4 is assign_flag
            assert inf_cfg.critic_perm24 is False

            loaded = load_safetensors_params(ckpt_path, inf_cfg, strict=True)
            assert set(loaded) == set(params)
            for k in params:
                np.testing.assert_array_equal(np.asarray(loaded[k]), np.asarray(params[k]))

            # Verify _cfg_meta_flags + _build_ckpt_metadata round-trip
            built_meta = tmod._build_ckpt_metadata(
                git_sha="deadbeef",
                preset="4m_nogru",
                backend="xla",
                is_ema=False,
                ema_kind="privq",
                gen=1,
                total_decisions=65536,
                opt_mode="adamw",
                use_muon=False,
                **tmod._cfg_meta_flags(cfg),
            )
            if assign_flag:
                assert built_meta.get("critic_assign4x4") == "true"
            else:
                assert "critic_assign4x4" not in built_meta

        # CLI checks in train_tpu_v72.py
        base_argv = ["--tables-dir", str(tmp), "--out-dir", str(tmp / "out")]
        args_default = tmod.parse_args(base_argv)
        assert args_default.critic_assign4x4 is False
        assert "critic_assign4x4" not in args_default._explicit_arch_flags

        args_flag = tmod.parse_args([*base_argv, "--critic-assign4x4"])
        assert args_flag.critic_assign4x4 is True
        assert "critic_assign4x4" in args_flag._explicit_arch_flags

        try:
            tmod.parse_args([*base_argv, "--critic-perm24", "--critic-assign4x4"])
            raise AssertionError("Expected ValueError on --critic-perm24 + --critic-assign4x4")
        except ValueError:
            pass

        assign_ckpt = tmp / "privq_assign4x4_1.safetensors"
        assert (
            tmod.resolve_privq_critic_assign4x4(args_default, init_privq_path=str(assign_ckpt))
            is True
        )
        assert args_default.critic_assign4x4 is True

        args_resume = tmod.parse_args(base_argv)
        tmod._reconcile_resume_arch_flags(
            args_resume, {"critic_assign4x4": True}, {}, resume_dir=tmp
        )
        assert args_resume.critic_assign4x4 is True
