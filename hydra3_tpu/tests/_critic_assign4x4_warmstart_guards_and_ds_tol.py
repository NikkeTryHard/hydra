from __future__ import annotations

from ._critic_assign4x4_birkhoff_gauge_and_config import _load_train_tpu_v72_module, _make_tiny_cfg
from ._h3_ca4_common import (
    PRIV_WIRE_WIDTH,
    S4_PERM_MATRICES,
    SEQ_LEN,
    Path,
    V72RlConfig,
    assignment4x4_perm24_and_marginals,
    critic_assign4x4_ce_loss,
    forward_model,
    init_model_params,
    jax,
    jnp,
    math,
    np,
    payoff_vector,
    privq_minibatch_loss,
    privq_tv_loss,
    rank4_soft_ce_loss,
    save_safetensors_params,
    tempfile,
    value_head_forward,
)


def test_f_warmstart_065_rescale_helper() -> None:
    """Test (f): One-time 0.65x warm-start rescale reduces CE shock and is no-op on assign4x4 ckpt."""
    rng = np.random.default_rng(20261230)
    tmod = _load_train_tpu_v72_module()

    # Construct mid-skewed Bayes-optimal independent-softmax `bc_privq` logits A_bc = log(M_true)
    # for true doubly-stochastic state marginals M_true: plugging independent log(M_true) directly
    # into the permanent energy over-sharpens marginals, and the verified 0.65x warm-start rescale
    # strictly lowers the initial assign4x4 CE shock.
    B = 64
    a_true = rng.normal(0.0, 1.2, size=(B, 4, 4)).astype(np.float32)
    _, _, _, m_true_j = assignment4x4_perm24_and_marginals(jnp.asarray(a_true))
    a_bc = jnp.log(jnp.clip(m_true_j, 1.0e-6, 1.0))
    ce_unscaled = float(critic_assign4x4_ce_loss(a_bc, m_true_j))
    ce_rescaled = float(
        critic_assign4x4_ce_loss(
            a_bc * jnp.float32(tmod.CRITIC_ASSIGN4X4_WARMSTART_SCALE), m_true_j
        )
    )
    assert ce_rescaled < ce_unscaled, (
        "Expected 0.65x warm-start rescale to reduce CE shock: "
        f"ce_rescaled={ce_rescaled:.4f} >= ce_unscaled={ce_unscaled:.4f}"
    )

    cfg_assign = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=True)
    cfg_plain = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=False)
    p_src = init_model_params(cfg_plain, seed=31)
    p_src["critic.w_rank4"] = jnp.asarray(
        rng.normal(0.0, 1.0, size=(16, cfg_plain.width)).astype(np.float32)
    )
    p_src["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 0.5, size=(16,)).astype(np.float32))

    with tempfile.TemporaryDirectory(prefix="test_assign4x4_warmstart_") as td:
        tmp = Path(td)
        plain_ckpt = tmp / "bc_privq_plain.safetensors"
        assign_ckpt = tmp / "privq_already_assign4x4.safetensors"
        save_safetensors_params(plain_ckpt, p_src, cfg=cfg_plain)
        save_safetensors_params(assign_ckpt, p_src, cfg=cfg_assign)

        # 1. Non-assign4x4 source ckpt + fresh warm-start -> applies exact 0.65x rescale
        p_out, applied = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_assign, source_ckpt_path=str(plain_ckpt), is_resume=False
        )
        assert applied is True
        np.testing.assert_allclose(
            np.asarray(p_out["critic.w_rank4"]),
            np.asarray(p_src["critic.w_rank4"]) * 0.65,
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.asarray(p_out["critic.b_rank4"]),
            np.asarray(p_src["critic.b_rank4"]) * 0.65,
            atol=1.0e-6,
        )
        for k in p_src:
            if k not in ("critic.w_rank4", "critic.b_rank4"):
                np.testing.assert_array_equal(np.asarray(p_out[k]), np.asarray(p_src[k]))

        # 2. Already-assign4x4 source ckpt -> strict no-op
        p_noop_meta, applied_meta = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_assign, source_ckpt_path=str(assign_ckpt), is_resume=False
        )
        assert applied_meta is False
        np.testing.assert_array_equal(
            np.asarray(p_noop_meta["critic.w_rank4"]), np.asarray(p_src["critic.w_rank4"])
        )
        np.testing.assert_array_equal(
            np.asarray(p_noop_meta["critic.b_rank4"]), np.asarray(p_src["critic.b_rank4"])
        )

        # 3. Resume -> strict no-op even if source lacks assign4x4 metadata
        p_noop_res, applied_res = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_assign, source_ckpt_path=str(plain_ckpt), is_resume=True
        )
        assert applied_res is False
        np.testing.assert_array_equal(
            np.asarray(p_noop_res["critic.w_rank4"]), np.asarray(p_src["critic.w_rank4"])
        )

        # 4. Disabled critic_assign4x4 -> strict no-op
        p_noop_off, applied_off = tmod.maybe_rescale_privq_assign4x4_warmstart(
            p_src, cfg_plain, source_ckpt_path=str(plain_ckpt), is_resume=False
        )
        assert applied_off is False
        np.testing.assert_array_equal(
            np.asarray(p_noop_off["critic.w_rank4"]), np.asarray(p_src["critic.w_rank4"])
        )


def test_g_zero_delta_regression_when_disabled() -> None:
    """Test (g): Exact zero-delta regression when critic_assign4x4=False and wired loss parity."""
    rng = np.random.default_rng(20261231)
    B = 4
    cfg_off = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=False)
    cfg_on = _make_tiny_cfg(is_priv_qcritic=True, critic_assign4x4=True)
    p = init_model_params(cfg_off, seed=77)
    p["critic.w_rank4"] = jnp.asarray(
        rng.normal(0.0, 0.8, size=(16, cfg_off.width)).astype(np.float32)
    )
    p["critic.b_rank4"] = jnp.asarray(rng.normal(0.0, 0.4, size=(16,)).astype(np.float32))

    tok = jnp.asarray(
        rng.normal(0.0, 0.35, size=(B, SEQ_LEN, PRIV_WIRE_WIDTH)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev = jnp.zeros((B, cfg_off.max_events), dtype=jnp.uint32)
    el = jnp.zeros((B,), dtype=jnp.int32)
    ch_desc = np.full((B, 16), -1, dtype=np.int8)
    ch_desc[:, 0] = 0
    ch_desc[:, 1] = 1
    ch_desc[:, 3] = 0
    ch_desc[:, 7] = 0
    ch_desc_j = jnp.asarray(ch_desc)

    out_off = forward_model(
        p,
        cfg_off,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_off.assign4x4_logits is None
    assert out_off.perm24_logits is None
    assert out_off.rank4_logits is not None and out_off.hlgauss_logits is not None

    # Backward-compatible 2-tuple and 3-tuple return contracts of value_head_forward stay intact
    rk4_2, hlg_2 = value_head_forward(p, cfg_off, out_off.encoded)
    rk4_3, hlg_3, p24_3 = value_head_forward(p, cfg_off, out_off.encoded, return_perm24=True)
    assert p24_3 is None
    np.testing.assert_array_equal(np.asarray(rk4_2), np.asarray(out_off.rank4_logits))
    np.testing.assert_array_equal(np.asarray(rk4_3), np.asarray(out_off.rank4_logits))
    np.testing.assert_array_equal(np.asarray(hlg_2), np.asarray(out_off.hlgauss_logits))
    np.testing.assert_array_equal(np.asarray(hlg_3), np.asarray(out_off.hlgauss_logits))

    # Wired privq_minibatch_loss and privq_tv_loss exact checks for both off and on
    rl_cfg = V72RlConfig(
        q_rk4_weight=0.0,
        q_mse_weight=0.0,
        hlgauss_weight=0.0,
        rank4_weight=1.0,
    )
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)
    term_oh = jnp.asarray(S4_PERM_MATRICES[[1, 6, 14, 22]].astype(np.float32))
    term_ret = jnp.sum(term_oh[:, 0, :] * u4[None, :], axis=-1)
    hlg_tgt = jnp.zeros((B,), dtype=jnp.float32)
    hlg_mask = jnp.zeros((B,), dtype=jnp.float32)

    l_mb_off, aux_mb_off = privq_minibatch_loss(
        p,
        cfg_off,
        rl_cfg,
        tokens_priv_bf16=tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        returns=term_ret,
        rank4_soft_tgt=term_oh,
        hlgauss_tgt=hlg_tgt,
        hlgauss_mask=hlg_mask,
        u4=u4,
        kernel_ops={},
    )
    ref_rk4_off = float(rank4_soft_ce_loss(out_off.rank4_logits, term_oh))
    assert math.isclose(float(l_mb_off), ref_rk4_off, abs_tol=1.0e-6)
    assert math.isclose(float(aux_mb_off["v_rk4_ce"]), ref_rk4_off, abs_tol=1.0e-6)

    out_on = forward_model(
        p,
        cfg_on,
        tok,
        events_u32=ev,
        event_lens=el,
        chosen_desc_i8=ch_desc_j,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_on.assign4x4_logits is not None and out_on.perm24_logits is None
    (l_mb_on, aux_mb_on), g_mb_on = jax.value_and_grad(
        lambda params: privq_minibatch_loss(
            params,
            cfg_on,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            returns=term_ret,
            rank4_soft_tgt=term_oh,
            hlgauss_tgt=hlg_tgt,
            hlgauss_mask=hlg_mask,
            u4=u4,
            kernel_ops={},
        ),
        has_aux=True,
    )(p)
    ref_assign_on = float(critic_assign4x4_ce_loss(out_on.assign4x4_logits, term_oh))
    assert math.isclose(float(l_mb_on), ref_assign_on, abs_tol=1.0e-6)
    assert math.isclose(float(aux_mb_on["v_rk4_ce"]), ref_assign_on, abs_tol=1.0e-6)
    assert bool(jnp.all(jnp.isfinite(g_mb_on["critic.w_rank4"])))
    assert float(jnp.linalg.norm(g_mb_on["critic.w_rank4"])) > 1.0e-5

    (l_tv_on, aux_tv_on), g_tv_on = jax.value_and_grad(
        lambda params: privq_tv_loss(
            params,
            cfg_on,
            rl_cfg,
            tokens_priv_bf16=tok,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc_j,
            term_returns=term_ret,
            term_rank4_onehot=term_oh,
            u4=u4,
            kernel_ops={},
        ),
        has_aux=True,
    )(p)
    assert math.isclose(float(l_tv_on), ref_assign_on, abs_tol=1.0e-6)
    assert math.isclose(float(aux_tv_on["tv_v_rk4_ce"]), ref_assign_on, abs_tol=1.0e-6)
    assert bool(jnp.all(jnp.isfinite(g_tv_on["critic.w_rank4"])))

    # Actor with critic_assign4x4=True has exact bit-identical value_head outputs to False
    cfg_act_off = _make_tiny_cfg(is_priv_qcritic=False, critic_assign4x4=False)
    cfg_act_on = _make_tiny_cfg(is_priv_qcritic=False, critic_assign4x4=True)
    p_act = init_model_params(cfg_act_off, seed=88)
    enc_act = jnp.asarray(
        rng.normal(0.0, 0.35, size=(B, SEQ_LEN, cfg_act_off.width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    rk4_a_off, hlg_a_off, p24_a_off, a4_a_off = value_head_forward(
        p_act, cfg_act_off, enc_act, return_perm24=True, return_assign4x4=True
    )
    rk4_a_on, hlg_a_on, p24_a_on, a4_a_on = value_head_forward(
        p_act, cfg_act_on, enc_act, return_perm24=True, return_assign4x4=True
    )
    assert p24_a_off is None and p24_a_on is None
    assert a4_a_off is None and a4_a_on is None
    np.testing.assert_array_equal(np.asarray(rk4_a_off), np.asarray(rk4_a_on))
    np.testing.assert_array_equal(np.asarray(hlg_a_off), np.asarray(hlg_a_on))


def test_h_p1_1_double_where_nan_inf_guard_and_p2_c_ds_tol() -> None:
    """Test (h): P1-1 double-where blocks NaN/Inf grads from masked rows; P2-C 1e-4 DS tol."""
    rng = np.random.default_rng(20270101)

    # P1-1: Row 0 is a valid exact permutation target; Row 1 is a masked-out all-zero row
    # whose logits contain NaN, +Inf, and -Inf. Both forward loss and every grad entry must
    # stay strictly finite, with exact 0.0 gradient on row 1 and zero bleed onto row 0.
    a_clean = np.zeros((2, 4, 4), dtype=np.float32)
    a_clean[0] = rng.normal(0.0, 1.5, size=(4, 4)).astype(np.float32)
    a_clean[1] = rng.normal(0.0, 1.5, size=(4, 4)).astype(np.float32)
    a_poison = a_clean.copy()
    a_poison[1, 0, :] = np.nan
    a_poison[1, 1, :] = np.inf
    a_poison[1, 2, :] = -np.inf
    a_poison[1, 3, 0] = np.nan
    a_poison[1, 3, 1] = np.inf

    tgt = np.zeros((2, 4, 4), dtype=np.float32)
    tgt[0] = S4_PERM_MATRICES[11].astype(np.float32)
    tgt_j = jnp.asarray(tgt)

    l_clean, g_clean = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_j))(
        jnp.asarray(a_clean)
    )
    l_poison, g_poison = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_j))(
        jnp.asarray(a_poison)
    )
    assert math.isfinite(float(l_poison))
    assert math.isclose(float(l_poison), float(l_clean), abs_tol=1.0e-7)
    g_poison_np = np.asarray(g_poison, dtype=np.float32)
    assert bool(np.all(np.isfinite(g_poison_np))), f"Non-finite gradient detected: {g_poison_np}"
    np.testing.assert_array_equal(g_poison_np[1], np.zeros((4, 4), dtype=np.float32))
    np.testing.assert_allclose(
        g_poison_np[0], np.asarray(g_clean[0], dtype=np.float32), atol=1.0e-7
    )

    # Also verify non-DS soft row + masked-out NaN/Inf row together stay strictly finite
    a_mix = np.zeros((3, 4, 4), dtype=np.float32)
    a_mix[0] = rng.normal(0.0, 1.2, size=(4, 4)).astype(np.float32)
    a_mix[1] = rng.normal(0.0, 1.2, size=(4, 4)).astype(np.float32)
    a_mix[2] = np.array(
        [
            [np.nan, np.inf, -np.inf, 0.0],
            [np.inf, np.nan, 0.0, -np.inf],
            [-np.inf, 0.0, np.nan, np.inf],
            [1.0, -1.0, np.inf, np.nan],
        ],
        dtype=np.float32,
    )
    tgt_mix = np.zeros((3, 4, 4), dtype=np.float32)
    tgt_mix[0] = S4_PERM_MATRICES[5].astype(np.float32)
    tgt_mix[1] = np.array(
        [
            [0.7, 0.2, 0.1, 0.0],
            [0.6, 0.2, 0.1, 0.1],
            [0.5, 0.3, 0.1, 0.1],
            [0.4, 0.3, 0.2, 0.1],
        ],
        dtype=np.float32,
    )
    l_mix, g_mix = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, jnp.asarray(tgt_mix)))(
        jnp.asarray(a_mix)
    )
    assert math.isfinite(float(l_mix))
    g_mix_np = np.asarray(g_mix, dtype=np.float32)
    assert bool(np.all(np.isfinite(g_mix_np)))
    np.testing.assert_array_equal(g_mix_np[2], np.zeros((4, 4), dtype=np.float32))

    # P2-C: Slightly misnormalized target (5e-4 sum error, between 1e-4 and 1e-3) must NOT
    # enter the DS branch; it must route cleanly to the marginal soft-CE fallback.
    a_tol = jnp.asarray(rng.normal(0.0, 1.4, size=(1, 4, 4)).astype(np.float32))
    tgt_drift = S4_PERM_MATRICES[0:1].astype(np.float32).copy()
    tgt_drift[0, 0, 1] += np.float32(5.0e-4)  # row 0 sum = 1.0005, col 1 sum = 1.0005
    tgt_drift_j = jnp.asarray(tgt_drift)

    def _ref_soft_fallback(x: jax.Array) -> jax.Array:
        _, _, _, marg = assignment4x4_perm24_and_marginals(x)
        return rank4_soft_ce_loss(jnp.log(jnp.clip(marg, 1.0e-7, 1.0)), tgt_drift_j)

    l_drift, g_drift = jax.value_and_grad(lambda x: critic_assign4x4_ce_loss(x, tgt_drift_j))(a_tol)
    l_fb, g_fb = jax.value_and_grad(_ref_soft_fallback)(a_tol)
    assert math.isclose(float(l_drift), float(l_fb), abs_tol=1.0e-6)
    np.testing.assert_allclose(np.asarray(g_drift), np.asarray(g_fb), atol=1.0e-6)
