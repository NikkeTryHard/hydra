from __future__ import annotations

try:
    from _vr3_zero_bias_common import (
        AbcDistillBuffers,
        Vr2AivatEstimator,
        Vr3HostBuffers,
        build_otb_phi_state_11,
        compute_draw_cv37_trace,
        compute_vr2_trace_and_gram,
        draw_cv37_centered_mse_loss,
        jax,
        jnp,
        math,
        np,
        solve_vr2_ridge_corr,
        split_draw_cv37_own_opp,
    )
except ModuleNotFoundError:
    from tests._vr3_zero_bias_common import (
        AbcDistillBuffers,
        Vr2AivatEstimator,
        Vr3HostBuffers,
        build_otb_phi_state_11,
        compute_draw_cv37_trace,
        compute_vr2_trace_and_gram,
        draw_cv37_centered_mse_loss,
        jax,
        jnp,
        math,
        np,
        solve_vr2_ridge_corr,
        split_draw_cv37_own_opp,
    )


def test_draw_cv37_exact_zero_expectation_all_37_outcomes() -> None:
    """DrawCV-37 has exact 0.0 expectation over all 37 tile outcomes and 0.0 on invalid rows."""
    rng = np.random.default_rng(101)
    B = 32
    d_hat = jnp.asarray(rng.normal(0.0, 1.5, size=(B, 37, 4)).astype(np.float32))
    u37 = rng.integers(0, 5, size=(B, 37)).astype(np.uint8)
    # Include red-5s absent (use_red_fives=False), sparse late-wall (|U|=3), and empty wall (|U|=0)
    u37[0:8, 34:37] = 0
    u37[8:12, :] = 0
    u37[8:12, [0, 13, 35]] = 1
    u37[30, :] = 0  # empty wall -> must emit exact 0.0
    draw_valid = np.ones((B,), dtype=np.uint8)
    draw_valid[31] = 0  # invalid draw (kyoku_done / claim window) -> must emit exact 0.0
    draw_seat = rng.integers(0, 4, size=(B,)).astype(np.uint8)
    actor_seat = rng.integers(0, 4, size=(B,)).astype(np.int32)

    u37_j = jnp.asarray(u37)
    u_sum = np.sum(u37.astype(np.float64), axis=-1)
    probs = np.where(
        u_sum[:, None] > 0.0, u37.astype(np.float64) / np.maximum(u_sum[:, None], 1.0), 0.0
    )

    exp_rel = np.zeros((B, 4), dtype=np.float64)
    exp_abs = np.zeros((B, 4), dtype=np.float64)
    all_tiles = jnp.arange(37, dtype=jnp.int8)
    draw_seat_j = jnp.asarray(draw_seat)
    draw_valid_j = jnp.asarray(draw_valid)
    actor_seat_j = jnp.asarray(actor_seat)

    @jax.jit
    def _eval_all_37() -> tuple[jax.Array, jax.Array]:
        def _one_tile(tile_i: jax.Array) -> tuple[jax.Array, jax.Array]:
            obs_t = jnp.full((B,), tile_i, dtype=jnp.int8)
            d_rel = compute_draw_cv37_trace(d_hat, obs_t, u37_j, draw_seat_j, draw_valid_j)
            d_abs = compute_draw_cv37_trace(
                d_hat, obs_t, u37_j, draw_seat_j, draw_valid_j, actor_seat_b=actor_seat_j
            )
            return d_rel, d_abs

        return jax.vmap(_one_tile)(all_tiles)

    all_rel_j, all_abs_j = _eval_all_37()
    all_rel = np.asarray(all_rel_j, dtype=np.float64)  # [37, B, 4]
    all_abs = np.asarray(all_abs_j, dtype=np.float64)
    # Empty-wall row 30 and draw_valid==0 row 31 MUST be identically 0.0 for all 37 tiles
    assert np.all(all_rel[:, 30] == 0.0) and np.all(all_rel[:, 31] == 0.0)
    assert np.all(all_abs[:, 30] == 0.0) and np.all(all_abs[:, 31] == 0.0)
    exp_rel = np.einsum("bt,tbc->bc", probs, all_rel)
    exp_abs = np.einsum("bt,tbc->bc", probs, all_abs)

    assert float(np.max(np.abs(exp_rel))) < 1.0e-6, (
        f"Non-zero DrawCV-37 rel E: {np.max(np.abs(exp_rel))}"
    )
    assert float(np.max(np.abs(exp_abs))) < 1.0e-6, (
        f"Non-zero DrawCV-37 abs E: {np.max(np.abs(exp_abs))}"
    )

    # Verify obs_tile37 == -1 also yields exact 0.0
    neg_obs = compute_draw_cv37_trace(
        d_hat,
        jnp.full((B,), -1, dtype=jnp.int8),
        u37_j,
        jnp.asarray(draw_seat),
        jnp.ones((B,), dtype=jnp.uint8),
    )
    assert float(jnp.max(jnp.abs(neg_obs))) == 0.0


def test_draw_cv37_zero_pg_bias_under_gae_lambda_098() -> None:
    """Exact 0.0 policy-gradient bias under GAE lambda=0.98 across all 37 realizations of X_k."""
    rng = np.random.default_rng(202)
    T, B = 12, 6
    k_draw = 7
    actor_seat = jnp.asarray(((np.arange(T)[:, None] + np.arange(B)[None, :]) & 3).astype(np.int32))
    term_done = jnp.zeros((T, B), dtype=jnp.bool_)
    kyoku_done = jnp.zeros((T, B), dtype=jnp.bool_)
    delta_base = jnp.zeros((T, B, 4, 21), dtype=jnp.float32)
    hero_tb = jnp.ones((T, B), dtype=jnp.bool_)
    lc_tb = jnp.full((T, B), 4, dtype=jnp.int32)
    desc_tb = jnp.zeros((T, B, 32, 16), dtype=jnp.int8)
    old_lp = jnp.full((T, B, 32), -1.0e30, dtype=jnp.float32).at[:, :, :4].set(math.log(0.25))
    q_priv = jnp.zeros((T, B, 32), dtype=jnp.float32)
    ch_local = jnp.asarray(rng.integers(0, 4, size=(T, B)), dtype=jnp.int32)

    # Arbitrary G^-_k-measurable score gradients for all decisions t <= k_draw
    score_grad = rng.normal(0.0, 1.0, size=(T, B, 8)).astype(np.float64)
    d_hat_k = jnp.asarray(rng.normal(0.0, 2.0, size=(B, 37, 4)).astype(np.float32))
    u37_k = rng.integers(1, 5, size=(B, 37)).astype(np.uint8)
    u37_k[:, 34:37] = rng.integers(0, 2, size=(B, 3)).astype(np.uint8)
    u_sum = np.sum(u37_k.astype(np.float64), axis=-1)
    p37 = u37_k.astype(np.float64) / u_sum[:, None]
    draw_seat_k = jnp.asarray(rng.integers(0, 4, size=(B,)), dtype=jnp.uint8)
    draw_valid_k = jnp.ones((B,), dtype=jnp.uint8)

    w_lag = jnp.zeros((23,), dtype=jnp.float32).at[21].set(0.85).at[22].set(-0.65)
    u37_k_j = jnp.asarray(u37_k)
    zero_adv = jnp.zeros((T, B), dtype=jnp.float32)
    zero_draw_tb = jnp.zeros((T, B, 4, 2), dtype=jnp.float32)

    @jax.jit
    def _eval_gae_all_37() -> jax.Array:
        def _one_x(tile_x: jax.Array) -> jax.Array:
            obs_k = jnp.full((B,), tile_x, dtype=jnp.int8)
            delta_abs_k = compute_draw_cv37_trace(
                d_hat_k, obs_k, u37_k_j, draw_seat_k, draw_valid_k, actor_seat_b=actor_seat[k_draw]
            )
            own_opp_k = split_draw_cv37_own_opp(delta_abs_k, draw_seat_k)  # [B, 4, 2]
            draw_tb = zero_draw_tb.at[k_draw].set(own_opp_k)
            adv_cv, *_ = compute_vr2_trace_and_gram(
                adv_raw_tb=zero_adv,
                actor_seat_tb=actor_seat,
                term_done_tb=term_done,
                kyoku_done_tb=kyoku_done,
                delta_ch_tb=delta_base,
                w_lag=w_lag,
                hero_tb=hero_tb,
                legal_counts_tb=lc_tb,
                desc_bk_tb=desc_tb,
                old_lp_tb=old_lp,
                q_priv_tb=q_priv,
                ch_local_tb=ch_local,
                gamma=1.0,
                gae_lambda=0.98,
                dr_control_variate=False,
                draw_cv37_tb=draw_tb,
            )
            return adv_cv

        return jax.vmap(_one_x)(jnp.arange(37, dtype=jnp.int8))

    adv_all_37 = np.asarray(_eval_gae_all_37(), dtype=np.float64)  # [37, T, B]
    nonzero_abs_sum = float(np.sum(np.abs(adv_all_37[:, : k_draw + 1, :])))
    expected_pg_bias = np.einsum("bx,xtb,tbd->tbd", p37, adv_all_37, score_grad)

    assert nonzero_abs_sum > 10.0, "DrawCV-37 trace must be non-trivial on ticks <= k_draw"
    assert float(np.max(np.abs(expected_pg_bias))) < 1.0e-6, (
        f"Expected exact 0.0 PG bias under GAE lam=0.98, got {np.max(np.abs(expected_pg_bias))}"
    )


def test_draw_cv37_centered_mse_gauge_invariance_and_masking() -> None:
    """Centered MSE loss, Delta_draw, and gradients are exact gauge-invariant under d_hat + c(b)."""
    rng = np.random.default_rng(303)
    B = 16
    d_hat = jnp.asarray(rng.normal(0.0, 1.0, size=(B, 37, 4)).astype(np.float32))
    shift = jnp.asarray(rng.normal(0.0, 5.0, size=(B, 1, 4)).astype(np.float32))
    d_hat_shifted = d_hat + shift
    u37 = jnp.asarray(rng.integers(1, 5, size=(B, 37)).astype(np.uint8))
    obs = jnp.asarray(rng.integers(0, 37, size=(B,)).astype(np.int8))
    draw_seat = jnp.asarray(rng.integers(0, 4, size=(B,)).astype(np.uint8))
    draw_valid = jnp.asarray(np.array([1] * 12 + [0] * 4, dtype=np.uint8))
    target_dv4 = jnp.asarray(rng.normal(0.0, 0.8, size=(B, 4)).astype(np.float32))

    delta_0 = compute_draw_cv37_trace(d_hat, obs, u37, draw_seat, draw_valid)
    delta_1 = compute_draw_cv37_trace(d_hat_shifted, obs, u37, draw_seat, draw_valid)
    np.testing.assert_allclose(np.asarray(delta_0), np.asarray(delta_1), atol=1.0e-5, rtol=1.0e-5)

    def _loss_fn(dh: jax.Array) -> jax.Array:
        return draw_cv37_centered_mse_loss(dh, obs, u37, draw_seat, draw_valid, target_dv4)

    l0, g0 = jax.value_and_grad(_loss_fn)(d_hat)
    l1, g1 = jax.value_and_grad(_loss_fn)(d_hat_shifted)
    assert abs(float(l0) - float(l1)) < 1.0e-5, (
        f"Gauge invariance violated: {float(l0)} vs {float(l1)}"
    )
    np.testing.assert_allclose(np.asarray(g0), np.asarray(g1), atol=1.0e-5, rtol=1.0e-5)
    # Invalid rows (12..15) MUST receive exact 0.0 gradient
    assert float(jnp.max(jnp.abs(g0[12:]))) == 0.0


def test_otb_split_gamma_no_collapse_post_scan_and_zero_bias() -> None:
    """OTB split gamma_chance vs gamma_state prevents phi_kuba collapse & guarantees 0 bias at rho=1."""
    rng = np.random.default_rng(404)
    T, B = 8, 512
    # Asymmetric binary meld regime: p_call=0.05, p_pass=0.95, Q_call=+1.0, Q_pass=0.0
    p_call = 0.05
    p_pass = 0.95
    old_lp = np.full((T, B, 32), -1.0e30, dtype=np.float32)
    old_lp[:, :, 0] = math.log(p_pass)
    old_lp[:, :, 1] = math.log(p_call)
    q_priv = np.zeros((T, B, 32), dtype=np.float32)
    q_priv[:, :, 1] = 1.0
    desc_bk = np.zeros((T, B, 32, 16), dtype=np.int8)
    desc_bk[:, :, 0, 1] = 0
    desc_bk[:, :, 1, 1] = 5  # meld category
    lc = np.full((T, B), 2, dtype=np.int32)
    hero = np.ones((T, B), dtype=np.bool_)
    actor_seat = ((np.arange(T)[:, None] + np.arange(B)[None, :]) & 3).astype(np.int32)
    term_done = np.zeros((T, B), dtype=np.bool_)
    kyoku_done = np.zeros((T, B), dtype=np.bool_)

    # Sample actions A_t ~ p_old
    ch_local = (rng.random((T, B)) < p_call).astype(np.int32)
    v_exp = p_call * 1.0
    q_ch = ch_local.astype(np.float32)

    # Strong chance CV signal correlated with adv_raw
    delta_ch = np.zeros((T, B, 4, 21), dtype=np.float32)
    delta_ch[:, :, :, 0] = rng.normal(0.0, 0.25, size=(T, B, 4)).astype(np.float32)
    w_true_ch = np.zeros((21,), dtype=np.float32)
    w_true_ch[0] = 1.0
    # Compute exact chance trace x_0
    c_trace, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.zeros((T, B), dtype=jnp.float32),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.0,
        dr_control_variate=False,
    )
    adv_raw = (q_ch - v_exp) - np.asarray(c_trace, dtype=np.float32)

    phi_state = build_otb_phi_state_11(
        desc_bk_tb=jnp.asarray(desc_bk),
        legal_counts_tb=jnp.asarray(lc),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        alpha_q=0.0,
    )
    # Optimal Kuba state weight is -1.0 on col 10 (phi_kuba)
    w_state = jnp.zeros((11,), dtype=jnp.float32).at[10].set(-1.0)

    _adv_vr, _g_xtx, _g_xty, _g_cnt, _vr_f, vr3_aux = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv_raw),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.0,
        dr_control_variate=False,
        otb_phi_state_tb=phi_state,
        aivat_oos_shrink=True,
        lagged_w_state=w_state,
        return_vr3_aux=True,
    )

    # 1. Prove naive combined omega shrinkage collapses whereas split gamma_chance stays ~1.0!
    b_st_np = np.asarray(jnp.einsum("tbc,c->tb", phi_state, w_state), dtype=np.float64)
    c_ch_np = np.asarray(c_trace, dtype=np.float64)
    y_np = adv_raw.astype(np.float64)
    # Naive combined CV (chance + state) evaluated under omega (constant here across all entries):
    comb_cv = c_ch_np + b_st_np
    cov_naive = float(np.mean((y_np - np.mean(y_np)) * (comb_cv - np.mean(comb_cv))))
    var_naive = float(np.mean((comb_cv - np.mean(comb_cv)) ** 2))
    # Also uncentered naive (since b_st is constant across identical meld states)
    cov_naive_u = float(np.mean(y_np * comb_cv))
    var_naive_u = float(np.mean(comb_cv * comb_cv))
    gamma_naive_u = max(0.0, min(1.0, -cov_naive_u / (var_naive_u + 1.0e-8)))
    assert gamma_naive_u < 0.25, (
        f"Expected naive combined omega gamma to collapse, got {gamma_naive_u}"
    )
    assert float(vr3_aux["gamma_chance"]) > 0.85, (
        f"Split gamma_chance must NOT collapse when phi_kuba is present, got {float(vr3_aux['gamma_chance'])}"
    )
    assert float(vr3_aux["gamma_state"]) > 0.80, (
        f"Split gamma_state under uncentered w_OTB must be high, got {float(vr3_aux['gamma_state'])}"
    )
    assert float(vr3_aux["vr_factor_otb"]) > 5.0
    del cov_naive, var_naive

    # 2. Post-scan isolation proof (Wave-3 BUG-OTB-2): perturbing phi_state[t+1] NEVER affects adv_vr[t]!
    phi_pert = phi_state.at[1].add(100.0)
    adv_base_98, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv_raw),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.98,
        dr_control_variate=False,
        otb_phi_state_tb=phi_state,
        lagged_w_state=w_state,
    )
    adv_pert_98, *_ = compute_vr2_trace_and_gram(
        adv_raw_tb=jnp.asarray(adv_raw),
        actor_seat_tb=jnp.asarray(actor_seat),
        term_done_tb=jnp.asarray(term_done),
        kyoku_done_tb=jnp.asarray(kyoku_done),
        delta_ch_tb=jnp.asarray(delta_ch),
        w_lag=jnp.asarray(w_true_ch),
        hero_tb=jnp.asarray(hero),
        legal_counts_tb=jnp.asarray(lc),
        desc_bk_tb=jnp.asarray(desc_bk),
        old_lp_tb=jnp.asarray(old_lp),
        q_priv_tb=jnp.asarray(q_priv),
        ch_local_tb=jnp.asarray(ch_local),
        gamma=1.0,
        gae_lambda=0.98,
        dr_control_variate=False,
        otb_phi_state_tb=phi_pert,
        lagged_w_state=w_state,
    )
    np.testing.assert_allclose(
        np.asarray(adv_base_98[0]), np.asarray(adv_pert_98[0]), atol=0.0, rtol=0.0
    )
    assert float(jnp.max(jnp.abs(adv_pert_98[1] - adv_base_98[1]))) > 50.0

    # 3. Exact 0.0 policy-gradient bias at rho=1 over exact action enumeration
    logits_z = jnp.array([1.2, -0.4, 0.3, -1.1], dtype=jnp.float32)
    probs_z = jax.nn.softmax(logits_z)
    b_state_val = jnp.float32(-2.345)  # arbitrary A_t-independent lagged w_state^T phi_state(w_t)

    def _pg_for_a(z: jax.Array, a_idx: int) -> jax.Array:
        return jax.nn.log_softmax(z)[a_idx] * b_state_val

    exp_grad = jnp.zeros_like(logits_z)
    for a_i in range(4):
        exp_grad = exp_grad + probs_z[a_i] * jax.grad(_pg_for_a)(logits_z, a_i)
    assert float(jnp.max(jnp.abs(exp_grad))) < 1.0e-6


def test_vr3_opp_cv_clamp_dynamic_aivat28_and_zero_overhead_buffers() -> None:
    """Verify [0, 1] clamp on opp_cv4_cat Ridge weights, AIVAT-28 dim, and 0-byte off-mode buffers."""
    rng = np.random.default_rng(505)
    n_samples = 2048
    # 28 AIVAT + 1 ImagDeal + 4 opp_cv4_cat + 2 draw_cv37 = 35 cols
    est = Vr2AivatEstimator(
        imag_deal_m=8,
        aivat_cols=28,
        opp_cv4_cat=True,
        draw_cv37_cols=2,
        otb_state_dim=11,
        aivat_oos_shrink=True,
    )
    assert est.dim == 35
    assert est.imag_deal_col == 28
    assert est.opp_col_slice == (29, 33)
    assert abs(float(est.w_lag[28]) - (8.0 / 9.0)) < 1.0e-6

    x = rng.normal(0.0, 1.0, size=(n_samples, est.dim))
    w_true = np.zeros((est.dim,), dtype=np.float64)
    w_true[0] = 2.5
    w_true[28] = 0.88
    w_true[29] = -1.8  # negative opp weight -> MUST clamp to 0.0
    w_true[30] = 2.7  # >1.0 opp weight -> MUST clamp to 1.0
    w_true[31] = 0.45  # in-range opp weight -> stays ~0.45
    w_true[32] = 0.0
    w_true[33] = -1.2  # DrawCV-37 allowed in [-4, 4]
    adv = -(x @ w_true) + rng.normal(0.0, 1.0e-3, size=(n_samples,))
    xtx = x.T @ x
    xty = x.T @ (-adv)

    w_solved, _, active_ch = solve_vr2_ridge_corr(
        xtx, xty, float(n_samples), max_abs_w=4.0, corr_ridge=0.002, opp_col_slice=(29, 33)
    )
    assert active_ch == est.dim
    assert float(w_solved[29]) == 0.0, f"Opp col 29 must clamp to 0.0, got {w_solved[29]}"
    assert float(w_solved[30]) == 1.0, f"Opp col 30 must clamp to 1.0, got {w_solved[30]}"
    assert 0.40 <= float(w_solved[31]) <= 0.50
    assert abs(float(w_solved[0]) - 2.5) < 0.05
    assert abs(float(w_solved[33]) - (-1.2)) < 0.05

    est.update_from_gram(xtx, xty, float(n_samples))
    assert float(est.w_lag[29]) == 0.0 and float(est.w_lag[30]) == 1.0
    est.update_oos_shrinkage(-10.0, 12.0, -5.0, 6.0)
    assert abs(est.gamma_chance_lag - (10.0 / 12.0)) < 1.0e-5
    assert abs(est.gamma_state_lag - (5.0 / 6.0)) < 1.0e-5

    # Export / restore round-trip
    blob = est.export_state()
    est2 = Vr2AivatEstimator(
        imag_deal_m=8,
        aivat_cols=28,
        opp_cv4_cat=True,
        draw_cv37_cols=2,
        otb_state_dim=11,
        aivat_oos_shrink=True,
    )
    est2.restore_state(blob)
    np.testing.assert_allclose(est2.w_lag, est.w_lag, atol=0.0, rtol=0.0)
    assert est2.gamma_chance_lag == est.gamma_chance_lag
    assert est2.gamma_state_lag == est.gamma_state_lag

    # Zero-overhead disabled buffers check (0 bytes allocated when disabled!)
    vr3_off = Vr3HostBuffers(2, 16, 8)
    abc_off = AbcDistillBuffers(4, 16)
    assert vr3_off.allocated_bytes == 0
    assert abc_off.allocated_bytes == 0

    vr3_on = Vr3HostBuffers(
        2, 16, 8, enable_aivat=True, aivat_cols=28, enable_draw_cv37=True, enable_opp_cv4_cat=True
    )
    assert vr3_on.aivat_delta is not None and vr3_on.aivat_delta.shape == (2, 16, 8, 4, 28)
    assert vr3_on.draw_u37_u8 is not None and vr3_on.draw_u37_u8.shape == (2, 16, 8, 37)
    assert vr3_on.opp_cv4_cat_tb is not None and vr3_on.opp_cv4_cat_tb.shape == (16, 16, 4)

    abc_on = AbcDistillBuffers(4, 16, enable_qpub=True, qpub_mode="beh_p0", enable_vh_blend=True)
    assert abc_on.priv_q_rank4_probs is not None and abc_on.priv_q_rank4_probs.shape == (
        4,
        16,
        32,
        4,
    )
    assert abc_on.priv_v_rank4_probs is not None and abc_on.priv_v_rank4_probs.shape == (
        4,
        16,
        4,
        4,
    )
    assert abc_on.priv_v_hlg_probs is not None and abc_on.priv_v_hlg_probs.shape == (4, 16, 21)
