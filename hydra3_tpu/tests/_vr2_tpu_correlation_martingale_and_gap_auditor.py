from __future__ import annotations

try:
    from _vr2_tpu_common import (
        _TABLES_DIR,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        VR2_RIDGE_DIM,
        Hydra3TpuTrainer,
        V72RlConfig,
        Vr2AivatEstimator,
        _tiny_model_cfg,
        actor_minibatch_loss,
        compute_vr2_trace_and_gram,
        init_model_params,
        jax,
        jnp,
        json,
        np,
        payoff_vector,
        privq_minibatch_loss,
        solve_vr2_ridge_corr,
        sys,
        train_tpu_v72,
    )
except ModuleNotFoundError:
    from tests._vr2_tpu_common import (
        _TABLES_DIR,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        VR2_RIDGE_DIM,
        Hydra3TpuTrainer,
        V72RlConfig,
        Vr2AivatEstimator,
        _tiny_model_cfg,
        actor_minibatch_loss,
        compute_vr2_trace_and_gram,
        init_model_params,
        jax,
        jnp,
        json,
        np,
        payoff_vector,
        privq_minibatch_loss,
        solve_vr2_ridge_corr,
        sys,
        train_tpu_v72,
    )


def test_vr2_correlation_cholesky_heterogeneous_scale() -> None:
    """Correlation-Cholesky ridge recovers exact OLS across 1000x channel scale ratio."""
    rng = np.random.default_rng(2026)
    n_samples = 4096
    scales = np.ones((VR2_RIDGE_DIM,), dtype=np.float64)
    scales[0] = 1000.0  # 1000x larger than ch 1
    scales[1] = 1.0
    scales[2] = 10.0
    scales[5] = 0.0  # inactive channel must stay exact 0.0
    scales[20] = 0.5  # ch 20 opening-deal residual

    x_base = rng.normal(0.0, 1.0, size=(n_samples, VR2_RIDGE_DIM))
    # Inject strong off-diagonal correlation between ch 0 and ch 1
    x_base[:, 1] = 0.6 * x_base[:, 0] + 0.8 * x_base[:, 1]
    x = x_base * scales[None, :]

    w_true = np.zeros((VR2_RIDGE_DIM,), dtype=np.float64)
    w_true[0] = 1.0e-3  # O(1) variance contribution (1e-3 * 1000 = 1.0)
    w_true[1] = -1.50  # O(1) variance contribution (-1.5 * 1.0 = -1.5)
    w_true[2] = 0.08  # O(1) variance contribution (0.08 * 10.0 = 0.8)
    w_true[20] = 0.80

    # Target convention matches CUDA: adv + w^T x has minimal variance => xty = X^T (-adv)
    adv = -(x @ w_true) + rng.normal(0.0, 1.0e-3, size=(n_samples,))
    xtx = x.T @ x
    xty = x.T @ (-adv)

    w_corr, w_l2, active_ch = solve_vr2_ridge_corr(
        xtx, xty, float(n_samples), max_abs_w=4.0, corr_ridge=0.002
    )
    assert active_ch == VR2_RIDGE_DIM - 1
    assert w_corr[5] == 0.0
    assert np.isfinite(w_l2) and w_l2 > 0.0
    assert abs(float(w_corr[0]) - w_true[0]) < 1.0e-4
    assert abs(float(w_corr[1]) - w_true[1]) < 2.0e-2
    assert abs(float(w_corr[2]) - w_true[2]) < 5.0e-3
    assert abs(float(w_corr[20]) - w_true[20]) < 2.0e-2

    # Prove naive trace-scaled isotropic ridge crushes the 1000x smaller channel (ch 1)
    ridge_iso = 0.002 * (float(np.trace(xtx)) / float(VR2_RIDGE_DIM))
    w_iso = np.linalg.solve(xtx + ridge_iso * np.eye(VR2_RIDGE_DIM), xty)
    assert abs(float(w_iso[1])) < 0.05 * abs(w_true[1]), (
        f"Expected isotropic ridge to crush ch 1, got {w_iso[1]} vs {w_true[1]}"
    )

    # Guard checks: insufficient samples (< 16) returns zero vector, clamp respects max_abs_w
    w_small, l2_small, act_small = solve_vr2_ridge_corr(xtx, xty, 8.0)
    assert act_small == 0 and l2_small == 0.0 and np.all(w_small == 0.0)
    w_clamp, _, _ = solve_vr2_ridge_corr(
        xtx, xty * 100.0, float(n_samples), max_abs_w=1.25, corr_ridge=0.002
    )
    assert float(np.max(np.abs(w_clamp))) <= 1.25 + 1.0e-6


def test_vr2_martingale_zero_bias_and_variance_drop() -> None:
    """Zero-mean chance deltas yield unbiased control variate and strictly >1.0 out-of-sample VR."""
    rng = np.random.default_rng(77)
    T, B = 16, 64
    gamma, lam = 1.0, 0.95
    w_secret = np.zeros((VR2_RIDGE_DIM,), dtype=np.float32)
    w_secret[0] = 0.9
    w_secret[3] = -0.6
    w_secret[20] = 0.8

    def _make_batch(seed_i: int):
        r = np.random.default_rng(seed_i)
        seat = (np.arange(T)[:, None] + np.arange(B)[None, :]) & 3
        term = np.zeros((T, B), dtype=np.bool_)
        term[T // 2, ::4] = True
        kyoku = term.copy()
        delta = r.normal(0.0, 0.4, size=(T, B, 4, VR2_RIDGE_DIM)).astype(np.float32)
        # Exact backward trace of delta with w_secret produces correlated zero-mean chance noise
        _, _, _, _, _ = compute_vr2_trace_and_gram(
            adv_raw_tb=jnp.zeros((T, B), dtype=jnp.float32),
            actor_seat_tb=jnp.asarray(seat, dtype=jnp.int32),
            term_done_tb=jnp.asarray(term),
            kyoku_done_tb=jnp.asarray(kyoku),
            delta_ch_tb=jnp.asarray(delta),
            w_lag=jnp.asarray(w_secret),
            hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
            legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
            desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
            old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
            q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
            ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
            gamma=gamma,
            gae_lambda=lam,
            dr_control_variate=False,
        )
        # Obtain exact trace `c_noise = dot(w_secret, X)` by passing adv_raw = 0
        c_noise, _, _, _, _ = compute_vr2_trace_and_gram(
            adv_raw_tb=jnp.zeros((T, B), dtype=jnp.float32),
            actor_seat_tb=jnp.asarray(seat, dtype=jnp.int32),
            term_done_tb=jnp.asarray(term),
            kyoku_done_tb=jnp.asarray(kyoku),
            delta_ch_tb=jnp.asarray(delta),
            w_lag=jnp.asarray(w_secret),
            hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
            legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
            desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
            old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
            q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
            ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
            gamma=gamma,
            gae_lambda=lam,
            dr_control_variate=False,
        )
        # True advantage has -c_noise luck plus small independent signal
        indep = r.normal(0.0, 0.2, size=(T, B)).astype(np.float32)
        adv_raw = -np.asarray(c_noise, dtype=np.float32) + indep
        return seat, term, kyoku, delta, adv_raw

    est = Vr2AivatEstimator(imag_deal_m=4, corr_ridge=0.002, ema_beta=0.85, max_abs_w=4.0)
    # Gen 1: fit estimator on batch 1
    s1, td1, kd1, d1, adv1 = _make_batch(101)
    _, g_xtx1, g_xty1, g_cnt1, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv1),
        actor_seat_tb=jnp.asarray(s1, dtype=jnp.int32),
        term_done_tb=jnp.asarray(td1),
        kyoku_done_tb=jnp.asarray(kd1),
        delta_ch_tb=jnp.asarray(d1),
        w_lag=jnp.asarray(est.w_lag),
        hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
        legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
        desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
        old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
        q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
        ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
        gamma=gamma,
        gae_lambda=lam,
        dr_control_variate=False,
    )
    w_l2, active_ch = est.update_from_gram(np.asarray(g_xtx1), np.asarray(g_xty1), float(g_cnt1))
    assert w_l2 > 0.5 and active_ch == VR2_RIDGE_DIM

    # Gen 2: evaluate STRICTLY OUT-OF-SAMPLE lagged w_lag on fresh batch 2
    s2, td2, kd2, d2, adv2 = _make_batch(202)
    adv2_vr2, _, _, _, vr_fac2 = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv2),
        actor_seat_tb=jnp.asarray(s2, dtype=jnp.int32),
        term_done_tb=jnp.asarray(td2),
        kyoku_done_tb=jnp.asarray(kd2),
        delta_ch_tb=jnp.asarray(d2),
        w_lag=jnp.asarray(est.w_lag),
        hero_tb=jnp.ones((T, B), dtype=jnp.bool_),
        legal_counts_tb=jnp.full((T, B), 4, dtype=jnp.int32),
        desc_bk_tb=jnp.zeros((T, B, 32, 16), dtype=jnp.int8),
        old_lp_tb=jnp.full((T, B, 32), np.log(0.25), dtype=jnp.float32),
        q_priv_tb=jnp.zeros((T, B, 32), dtype=jnp.float32),
        ch_local_tb=jnp.zeros((T, B), dtype=jnp.int32),
        gamma=gamma,
        gae_lambda=lam,
        dr_control_variate=False,
    )
    ctrl = np.asarray(adv2_vr2, dtype=np.float32) - adv2
    assert abs(float(np.mean(ctrl))) < 0.15, f"Control variate mean drifted: {np.mean(ctrl)}"
    assert float(vr_fac2) > 5.0, f"Expected strong out-of-sample VR, got {float(vr_fac2)}"
    assert float(np.var(np.asarray(adv2_vr2))) < 0.25 * float(np.var(adv2))

    # Estimator JSON persistence bit-exact check
    blob = json.loads(json.dumps(est.export_state()))
    est2 = Vr2AivatEstimator(imag_deal_m=4)
    est2.restore_state(blob)
    np.testing.assert_allclose(est2.G, est.G, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(est2.b, est.b, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(est2.w_lag, est.w_lag, rtol=0.0, atol=0.0)
    assert est2.n == est.n and est2.has_gram == est.has_gram
    del rng


def test_gap_auditor_guards_and_heads() -> None:
    """Verify Strategy Fusion adv_spread_filter_q guard, --wave9-vr-pack cleanup, q_rank4_opp 1/3 CE, and regret_logits."""
    a_cfg = _tiny_model_cfg(is_priv_qcritic=False, depth=1, enable_event_gru=False)
    q_cfg = _tiny_model_cfg(
        is_priv_qcritic=True, enable_qboost_4seat=True, depth=1, enable_event_gru=False
    )
    ap = init_model_params(a_cfg, seed=11)
    qp = init_model_params(q_cfg, seed=12)
    u4 = jnp.asarray(payoff_vector("arena"), dtype=jnp.float32)

    # 1. Fail-fast guard on hidden-world adv_spread_filter_q > 0 (Theorem G6/CF1)
    bad_rl = V72RlConfig(
        gens=2,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        num_minibatches=1,
        adv_spread_filter_q=0.5,
    )
    B = 4
    tok = jnp.zeros((B, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=jnp.bfloat16)
    priv = jnp.zeros((B, SEQ_LEN, PRIV_EXTRA_COLS), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    dbk = jnp.zeros((B, 32, 16), dtype=jnp.int8)
    lc = jnp.full((B,), 4, dtype=jnp.int32)
    ch = jnp.zeros((B,), dtype=jnp.int32)
    lp = jnp.full((B, 32), np.log(0.25), dtype=jnp.float32)
    rk4 = jnp.broadcast_to(jnp.array([0.25, 0.25, 0.25, 0.25], dtype=jnp.float32), (B, 4, 4))
    z_b = jnp.zeros((B,), dtype=jnp.float32)

    try:
        actor_minibatch_loss(
            ap,
            a_cfg,
            bad_rl,
            tokens_bf16=tok,
            events_u32=ev,
            event_lens=el,
            desc_bk=dbk,
            legal_counts=lc,
            chosen_local=ch,
            old_logp=lp,
            ema_logp=lp,
            q_priv=jnp.zeros((B, 32), dtype=jnp.float32),
            adv_td=z_b,
            hero_mask=jnp.ones((B,), dtype=jnp.bool_),
            rank4_soft_tgt=rk4,
            hlgauss_tgt=z_b,
            hlgauss_mask=z_b,
            b1_target_u8=jnp.ones((B, 4, 37), dtype=jnp.uint8),
            b2_wait_u64=jnp.zeros((B, 3, 2), dtype=jnp.uint32),
            b2_danger_u64=jnp.zeros((B, 3, 2), dtype=jnp.uint32),
            alpha_q=jnp.float32(1.0),
            ent_scale=jnp.float32(1.0),
        )
        raise AssertionError(
            "Expected ValueError for adv_spread_filter_q > 0 in actor_minibatch_loss"
        )
    except ValueError as exc:
        assert "Strategy Fusion" in str(exc) or "adv_spread_filter_q" in str(exc)

    try:
        Hydra3TpuTrainer(a_cfg, q_cfg, bad_rl, pack_steps=2, auto_warmup_compile=False)
        raise AssertionError("Expected ValueError for adv_spread_filter_q > 0 in Hydra3TpuTrainer")
    except ValueError as exc:
        assert "Strategy Fusion" in str(exc) or "adv_spread_filter_q" in str(exc)

    # 2. --wave9-vr-pack selects proven unbiased VR-2 and excludes Kuba / K=3 / ASI-PPI
    old_argv = sys.argv
    try:
        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            _TABLES_DIR,
            "--out-dir",
            "/home/cachybtw/tmp/unused_vr2_cli_check",
            "--wave9-vr-pack",
        ]
        parsed = train_tpu_v72.parse_args()
        assert parsed.aivat_in_rl is True
        assert parsed.imag_deal_m == 4
        assert parsed.fork_per_seat_draw_queues is True
        assert parsed.kuba_baseline is False
        assert parsed.fork_triangle_k3 is False
        assert parsed.fork_asi_ppi is False

        sys.argv = [
            "train_tpu_v72.py",
            "--tables-dir",
            _TABLES_DIR,
            "--out-dir",
            "/home/cachybtw/tmp/unused_vr2_cli_check",
            "--adv-spread-filter-q",
            "0.5",
        ]
        try:
            train_tpu_v72.parse_args()
            raise AssertionError("Expected ValueError for --adv-spread-filter-q 0.5")
        except ValueError as exc:
            assert "Strategy Fusion" in str(exc)
    finally:
        sys.argv = old_argv

    # 3. q_rank4_opp 1/3 CE scale + live regret_logits supervision in privq_minibatch_loss
    ch_desc = jnp.zeros((B, 16), dtype=jnp.int8)
    rk4_oh = jnp.zeros((B, 4, 4), dtype=jnp.float32).at[:, 0, 0].set(1.0)
    rk4_oh = rk4_oh.at[:, 1, 1].set(1.0).at[:, 2, 2].set(1.0).at[:, 3, 3].set(1.0)
    ret = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)

    rl_reg_on = V72RlConfig(regret_head=True, regret_weight=1.0, regret_gauge_weight=0.05)
    rl_reg_off = V72RlConfig(regret_head=False)

    (_, aux_on), g_on = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_reg_on,
            tokens_priv_bf16=tok,
            tokens_priv_extra_bf16=priv,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=ret,
            rank4_soft_tgt=rk4_oh,
            hlgauss_tgt=z_b,
            hlgauss_mask=z_b,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    # Zero-initialized w_q_rank4_opp / b_q_rank4_opp => uniform softmax => exact log(4) per seat;
    # scaled by 1/3 across 3 opp seats => exact log(4)!
    assert "q_opp_rk4_ce" in aux_on
    assert abs(float(aux_on["q_opp_rk4_ce"]) - float(np.log(4.0))) < 1.0e-5
    assert float(jnp.linalg.norm(g_on["scorer.b_q_rank4_opp"])) > 1.0e-4
    assert "regret_loss" in aux_on and float(aux_on["regret_loss"]) > 0.0
    assert float(jnp.linalg.norm(g_on["scorer.b_out"])) > 1.0e-5

    (_, aux_off), g_off = jax.value_and_grad(
        lambda p: privq_minibatch_loss(
            p,
            q_cfg,
            rl_reg_off,
            tokens_priv_bf16=tok,
            tokens_priv_extra_bf16=priv,
            events_u32=ev,
            event_lens=el,
            chosen_desc_i8=ch_desc,
            returns=ret,
            rank4_soft_tgt=rk4_oh,
            hlgauss_tgt=z_b,
            hlgauss_mask=z_b,
            u4=u4,
        ),
        has_aux=True,
    )(qp)
    assert "regret_loss" not in aux_off
    assert float(jnp.linalg.norm(g_off["scorer.b_out"])) == 0.0
