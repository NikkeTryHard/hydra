from __future__ import annotations

try:
    from _v722_rl_loss_common import (
        V72RlConfig,
        _dense_to_ragged,
        _eval_ppo_surr,
        _make_actor_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
        init_model_params,
        jax,
        jnp,
        math,
        np,
        payoff_vector,
    )
except ModuleNotFoundError:
    from tests._v722_rl_loss_common import (
        V72RlConfig,
        _dense_to_ragged,
        _eval_ppo_surr,
        _make_actor_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        compute_semimdp_gae,
        compute_vr2_trace_and_gram,
        init_model_params,
        jax,
        jnp,
        math,
        np,
        payoff_vector,
    )


def test_p_gated_symmetric_dr_zero_bias_and_vr2_cstar_parity() -> None:
    """1. Per-action p-gated symmetric DR exact zero-bias (<1e-6), dense/ragged, cstar & VR-2."""
    # 1a. Exact Jacobian zero-bias identity across asymmetric PPO clip & rare/common p_old
    p_old = jnp.array([0.72, 0.247, 0.030, 0.003], dtype=jnp.float32)
    old_lp = jnp.log(p_old)
    logits = old_lp + jnp.array([0.07, -0.05, 0.09, -0.08], dtype=jnp.float32)  # off-policy!
    a_q = jnp.array([0.12, -0.25, 0.45, -0.80], dtype=jnp.float32)
    p0 = 0.05
    w_q_scalar = jnp.float32(0.85)
    phi = jnp.minimum(jnp.float32(1.0), p_old / jnp.float32(p0))
    assert abs(float(phi[0]) - 1.0) < 1.0e-7
    assert abs(float(phi[2]) - 0.6) < 1.0e-6
    assert abs(float(phi[3]) - 0.06) < 1.0e-6
    w_q_k = w_q_scalar * phi

    def _dr_cv_for_action(z: jax.Array, a_idx: int) -> jax.Array:
        lp = jax.nn.log_softmax(z)
        ratio = jnp.exp(lp - old_lp)
        ratio_c = jnp.clip(ratio, 0.96, 1.06)
        h_q, _ = _eval_ppo_surr(ratio, ratio_c, a_q, dual_clip=3.0)
        return w_q_k[a_idx] * h_q[a_idx] - jnp.sum(p_old * w_q_k * h_q)

    exp_grad = jnp.zeros_like(logits)
    for a_i in range(4):
        g_a = jax.grad(lambda z, idx=a_i: _dr_cv_for_action(z, idx))(logits)
        exp_grad = exp_grad + p_old[a_i] * g_a
    max_bias = float(jnp.max(jnp.abs(exp_grad)))
    assert max_bias < 1.0e-6, f"p-gated symmetric DR bias too large: {max_bias}"

    # 1b. End-to-end actor_minibatch_loss dense vs ragged parity + cstar phi_bk scaling
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=31)
    batch = _make_actor_batch(b_sz=4, seed=33, lc_vals=[4, 5, 3, 4])
    # Force one rare action with p_old << 0.05 in every row
    p_custom = np.zeros((4, 32), dtype=np.float32)
    p_custom[0, :4] = [0.80, 0.167, 0.030, 0.003]
    p_custom[1, :5] = [0.70, 0.25, 0.03, 0.015, 0.005]
    p_custom[2, :3] = [0.95, 0.045, 0.005]
    p_custom[3, :4] = [0.60, 0.37, 0.025, 0.005]
    valid_m = np.arange(32)[None, :] < np.asarray(batch["legal_counts"])[:, None]
    batch["old_logp"] = jnp.asarray(
        np.where(valid_m, np.log(np.maximum(p_custom, 1.0e-30)), -1.0e30), dtype=jnp.float32
    )
    batch["chosen_local"] = jnp.array([3, 4, 2, 3], dtype=jnp.int32)  # rare actions chosen!

    rl_gated = V72RlConfig(
        dr_control_variate=True,
        adaptive_dr_cstar=True,
        dr_p_gate_p0=0.05,
        clip_lo=0.04,
        clip_hi=0.06,
        dual_clip=3.0,
    )
    rl_ungated = V72RlConfig(
        dr_control_variate=True,
        adaptive_dr_cstar=True,
        dr_p_gate_p0=0.0,
        clip_lo=0.04,
        clip_hi=0.06,
        dual_clip=3.0,
    )
    cstar_in = jnp.array([0.85, 0.85, 0.65, 0.80], dtype=jnp.float32)

    (l_d, aux_d), g_d = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_gated, cstar_cat=cstar_in, **batch),
        has_aux=True,
    )(params)
    rag_batch = _dense_to_ragged(batch)
    (l_r, aux_r), g_r = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_gated, cstar_cat=cstar_in, **rag_batch),
        has_aux=True,
    )(params)
    assert abs(float(l_d - l_r)) < 1.0e-5, f"Dense/ragged loss diff: {abs(float(l_d - l_r))}"
    assert float(jnp.max(jnp.abs(aux_d["cstar_num4"] - aux_r["cstar_num4"]))) < 1.0e-5
    assert float(jnp.max(jnp.abs(aux_d["cstar_den4"] - aux_r["cstar_den4"]))) < 1.0e-5
    g_diff = max(
        float(jnp.max(jnp.abs(gd - gr)))
        for gd, gr in zip(jax.tree.leaves(g_d), jax.tree.leaves(g_r), strict=True)
    )
    assert g_diff < 1.0e-4, f"Dense/ragged grad diff: {g_diff}"

    # Verify cstar_den4 shrinks on rare actions under dr_p_gate_p0=0.05 vs 0.0
    _, aux_un = actor_minibatch_loss(params, cfg, rl_ungated, cstar_cat=cstar_in, **batch)
    assert float(jnp.sum(aux_d["cstar_den4"])) < float(jnp.sum(aux_un["cstar_den4"])) * 0.5

    # 1c. compute_vr2_trace_and_gram dr_phi_ch matches dr_p_gate_p0 identically
    T, B, K_ch = 3, 4, 4
    rng = np.random.default_rng(39)
    adv_raw = jnp.asarray(rng.normal(scale=0.4, size=(T, B)), dtype=jnp.float32)
    seat_tb = jnp.zeros((T, B), dtype=jnp.int32)
    td_tb = jnp.zeros((T, B), dtype=jnp.bool_)
    kd_tb = jnp.zeros((T, B), dtype=jnp.bool_)
    dch_tb = jnp.asarray(rng.normal(scale=0.2, size=(T, B, 4, K_ch)), dtype=jnp.float32)
    w_lag = jnp.zeros((K_ch,), dtype=jnp.float32)
    hero_tb = jnp.ones((T, B), dtype=jnp.bool_)
    lc_tb = jnp.broadcast_to(batch["legal_counts"][None, :], (T, B))
    desc_tb = jnp.broadcast_to(batch["desc_bk"][None, :, :, :], (T, B, 32, 16))
    old_lp_tb = jnp.broadcast_to(batch["old_logp"][None, :, :], (T, B, 32))
    q_tb = jnp.broadcast_to(batch["q_priv"][None, :, :], (T, B, 32))
    ch_tb = jnp.broadcast_to(batch["chosen_local"][None, :], (T, B))

    p_ch_tb = jnp.asarray(
        np.broadcast_to(p_custom[np.arange(4), np.asarray(batch["chosen_local"])][None, :], (T, B))
    )
    phi_ch_tb = jnp.minimum(jnp.float32(1.0), p_ch_tb / jnp.float32(0.05))
    _, xtx_phi, xty_phi, _, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td_tb,
        kyoku_done_tb=kd_tb,
        delta_ch_tb=dch_tb,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_tb,
        ch_local_tb=ch_tb,
        dr_control_variate=True,
        alpha_q=1.0,
        dr_phi_ch=phi_ch_tb,
    )
    _, xtx_p0, xty_p0, _, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td_tb,
        kyoku_done_tb=kd_tb,
        delta_ch_tb=dch_tb,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_tb,
        ch_local_tb=ch_tb,
        dr_control_variate=True,
        alpha_q=1.0,
        dr_p_gate_p0=0.05,
    )
    _, _, xty_un, _, _ = compute_vr2_trace_and_gram(
        adv_raw_tb=adv_raw,
        actor_seat_tb=seat_tb,
        term_done_tb=td_tb,
        kyoku_done_tb=kd_tb,
        delta_ch_tb=dch_tb,
        w_lag=w_lag,
        hero_tb=hero_tb,
        legal_counts_tb=lc_tb,
        desc_bk_tb=desc_tb,
        old_lp_tb=old_lp_tb,
        q_priv_tb=q_tb,
        ch_local_tb=ch_tb,
        dr_control_variate=True,
        alpha_q=1.0,
    )
    assert float(jnp.max(jnp.abs(xtx_phi - xtx_p0))) < 1.0e-6
    assert float(jnp.max(jnp.abs(xty_phi - xty_p0))) < 1.0e-6
    assert float(jnp.max(jnp.abs(xty_phi - xty_un))) > 1.0e-4


def test_decoupled_off_policy_ppo_is_mc_and_vtrace_gae() -> None:
    """2. Wave-3 Decoupled Off-Policy PPO IS 20k-sample MC proof + V-trace compute_semimdp_gae."""
    # 2a. 20,000-sample MC test matching Wave-3 Override #1 regime
    p_rare = 0.003
    q_rare = 0.025
    p_old = np.array([1.0 - p_rare, p_rare], dtype=np.float64)
    q_beh = np.array([1.0 - q_rare, q_rare], dtype=np.float64)
    rho_off = np.clip(p_old / q_beh, 0.0, 2.0)  # [1.022564, 0.12]
    p0 = 0.05
    w_q = 0.90 * np.minimum(1.0, p_old / p0)  # [0.90, 0.054]
    r_lo, r_hi = 0.96, 1.06

    def _run_mc(
        a_star_rare: float,
        *,
        q_bias: float,
        sigma: float,
        n_batches: int = 20_000,
        batch_n: int = 50,
        seed: int = 2026,
    ) -> tuple[float, float, float, float]:
        rng = np.random.default_rng(seed)
        # Centered true advantages under p_old: E_{p_old}[A*] = 0
        a_star_0 = -p_rare * a_star_rare / (1.0 - p_rare)
        a_true = np.array([a_star_0, a_star_rare], dtype=np.float64)
        q_hat = np.array([a_star_0, a_star_rare + q_bias], dtype=np.float64)
        v_hat = float(np.dot(p_old, q_hat))
        a_q = q_hat - v_hat

        # Analytical epoch-0 decoupled DR ascent gradient on rare logit z_1:
        # d(-L)/dz_1 = rho_off[a] * (A_eff - w_q[a] * a_q[a]) * (I(a=1) - p_1)
        #            + sum_k p_old[k] * w_q[k] * a_q[k] * (I(k=1) - p_1)
        dr_const = float(
            p_old[0] * w_q[0] * a_q[0] * (-p_rare) + p_old[1] * w_q[1] * a_q[1] * (1.0 - p_rare)
        )
        # Vectorized 20,000 batches of size batch_n sampled from q_beh
        is_rare = rng.random((n_batches, batch_n)) < q_rare
        noise = rng.normal(0.0, sigma, size=(n_batches, batch_n))
        a_idx = is_rare.astype(np.int32)
        adv_sample = a_true[a_idx] + noise
        score_1 = np.where(is_rare, 1.0 - p_rare, -p_rare)
        # Decoupled Off-Policy PPO IS (r_ppo == 1.0 at epoch 0 -> unclipped!)
        g_dec_samples = rho_off[a_idx] * (adv_sample - w_q[a_idx] * a_q[a_idx]) * score_1 + dr_const
        g_batch = np.mean(g_dec_samples, axis=-1)

        # Contrast: buggy naive h_DAPO(r_beh, A) at epoch 0 (r_beh[rare] = 0.12 << 0.96 clips A<0!)
        r_beh_s = rho_off[a_idx]
        # Derivative of min(r*A, clip(r, r_lo, r_hi)*A) w.r.t. r is 0 when clipped:
        active_naive = np.where(adv_sample >= 0.0, r_beh_s <= r_hi, r_beh_s >= r_lo).astype(
            np.float64
        )
        g_naive_samples = active_naive * r_beh_s * adv_sample * score_1
        mean_naive = float(np.mean(g_naive_samples))

        # Running Adam (beta1=0.90, beta2=0.95) expectation over batch stream
        beta1, beta2, eps = 0.90, 0.95, 1.0e-8
        m, v = 0.0, 0.0
        adam_steps = np.empty(n_batches, dtype=np.float64)
        for i in range(n_batches):
            gi = float(g_batch[i])
            m = beta1 * m + (1.0 - beta1) * gi
            v = beta2 * v + (1.0 - beta2) * gi * gi
            m_hat = m / (1.0 - beta1 ** (i + 1))
            v_hat_t = v / (1.0 - beta2 ** (i + 1))
            adam_steps[i] = m_hat / (math.sqrt(v_hat_t) + eps)

        return (
            float(np.mean(g_batch)),
            float(np.mean(np.sign(g_batch))),
            float(np.mean(adam_steps[100:])),
            mean_naive,
        )

    # Negative-EV rare actions: Decoupled IS stays strictly negative (zero sign-flip!),
    # while naive h_DAPO(pi/q_beh) flips to the WRONG positive sign!
    for a_neg in (-0.15, -0.30):
        mean_g, e_sign, e_adam, mean_naive = _run_mc(a_neg, q_bias=-0.10, sigma=0.35, seed=2026)
        exact_true = p_rare * a_neg * (1.0 - p_rare)
        assert mean_g < 0.0, f"Sign flip on A*={a_neg}: mean_g={mean_g}"
        assert abs(mean_g - exact_true) < 1.0e-4, (
            f"Biased mean_g={mean_g:.6f} vs exact={exact_true:.6f}"
        )
        assert e_sign < 0.0, f"E[sign] flipped on A*={a_neg}: {e_sign}"
        assert e_adam < 0.0, f"E[Adam] flipped on A*={a_neg}: {e_adam}"
        assert mean_naive > 0.0, (
            f"Sanity check: naive h_DAPO(pi/q_beh) should flip sign: {mean_naive}"
        )

    # Positive-EV rare action with pessimistic critic bias: BOTH E[sign] and E[Adam] strictly > 0!
    mean_pos, e_sign_pos, e_adam_pos, _ = _run_mc(+0.08, q_bias=-0.55, sigma=0.80, seed=2027)
    assert mean_pos > 0.0, f"Expected positive mean_g for A*=+0.08, got {mean_pos}"
    assert e_sign_pos > 0.0, f"Expected positive E[sign] for A*=+0.08, got {e_sign_pos}"
    assert e_adam_pos > 0.0, f"Expected positive E[Adam] for A*=+0.08, got {e_adam_pos}"

    # 2b. Exact epoch-0 unbiasedness: FP32 logit-space (<1e-6) + actor_minibatch_loss BF16 + ragged
    p0_vec = jnp.array([0.70, 0.297, 0.003], dtype=jnp.float32)
    qbeh_vec = jnp.array([0.685, 0.290, 0.025], dtype=jnp.float32)
    old_lp_vec = jnp.log(p0_vec)
    rho_vec = jnp.clip(p0_vec / qbeh_vec, 0.0, 2.0)
    phi_vec = jnp.minimum(jnp.float32(1.0), p0_vec / jnp.float32(0.05))
    wq_vec = jnp.float32(0.85) * phi_vec
    adv_vec = jnp.array([0.25, -0.40, -0.30], dtype=jnp.float32)
    aq_vec = jnp.array([0.10, -0.15, -0.60], dtype=jnp.float32)

    def _pg_logit_loss(z: jax.Array, a_idx: int, rho_s: jax.Array) -> jax.Array:
        lp = jax.nn.log_softmax(z)
        rat = jnp.exp(lp - old_lp_vec)
        rat_c = jnp.clip(rat, 0.96, 1.06)
        h_q, _ = _eval_ppo_surr(rat, rat_c, aq_vec, dual_clip=3.0)
        h_dapo, _ = _eval_ppo_surr(rat[a_idx], rat_c[a_idx], adv_vec[a_idx], dual_clip=3.0)
        return -rho_s * h_dapo + rho_s * wq_vec[a_idx] * h_q[a_idx] - jnp.sum(p0_vec * wq_vec * h_q)

    g_on_fp32 = jnp.zeros_like(old_lp_vec)
    g_of_fp32 = jnp.zeros_like(old_lp_vec)
    for a_i in range(3):
        g_on_fp32 = g_on_fp32 + p0_vec[a_i] * jax.grad(
            lambda z, idx=a_i: _pg_logit_loss(z, idx, jnp.float32(1.0))
        )(old_lp_vec)
        g_of_fp32 = g_of_fp32 + qbeh_vec[a_i] * jax.grad(
            lambda z, idx=a_i: _pg_logit_loss(z, idx, rho_vec[idx])
        )(old_lp_vec)
    assert float(jnp.max(jnp.abs(g_on_fp32 - g_of_fp32))) < 1.0e-6

    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=41)
    batch = _make_actor_batch(b_sz=2, seed=43, lc_vals=[3, 3])
    from hydra3_tpu.model import forward_model

    out0 = forward_model(
        params,
        cfg,
        batch["tokens_bf16"],
        events_u32=batch["events_u32"],
        event_lens=batch["event_lens"],
        desc_bk=batch["desc_bk"],
        legal_counts=batch["legal_counts"],
        return_dense_bk=True,
        skip_value_head=True,
        skip_belief_heads=True,
    )
    assert out0.action_logits is not None
    valid_bk = jnp.arange(32)[None, :] < batch["legal_counts"][:, None]
    lp0 = jnp.where(
        valid_bk,
        jax.nn.log_softmax(jnp.where(valid_bk, out0.action_logits, -1.0e30), axis=-1),
        -1.0e30,
    )
    p0_bk = jnp.where(valid_bk, jnp.exp(lp0), 0.0)
    unif3 = jnp.where(valid_bk, jnp.float32(1.0 / 3.0), jnp.float32(0.0))
    q_beh_bk = 0.8 * p0_bk + 0.2 * unif3
    batch["old_logp"] = lp0
    batch["ema_logp"] = lp0
    rl_off_is = V72RlConfig(
        dr_control_variate=True,
        dr_p_gate_p0=0.05,
        clip_lo=0.04,
        clip_hi=0.06,
        dual_clip=3.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
    )
    adv_table = jnp.array([[0.25, -0.40, 0.15], [-0.30, 0.50, -0.20]], dtype=jnp.float32)

    # Exact FP32 loss expectation & BF16 parameter-grad expectation match on row 0
    b0 = {
        k: (v[0:1] if isinstance(v, jax.Array) and v.ndim >= 1 and v.shape[0] == 2 else v)
        for k, v in batch.items()
    }
    q0 = q_beh_bk[0:1]
    l_on_exp = 0.0
    l_of_exp = 0.0
    g_onpol_exp = jax.tree.map(jnp.zeros_like, params)
    g_offis_exp = jax.tree.map(jnp.zeros_like, params)
    for a_i in range(3):
        b_r = dict(b0)
        b_r["chosen_local"] = jnp.array([a_i], dtype=jnp.int32)
        b_r["adv_td"] = adv_table[0:1, a_i]
        l_on, g_on = jax.value_and_grad(
            lambda p, br=b_r: actor_minibatch_loss(p, cfg, rl_off_is, **br)[0]
        )(params)
        l_of, g_of = jax.value_and_grad(
            lambda p, br=b_r: actor_minibatch_loss(p, cfg, rl_off_is, q_beh_bk=q0, **br)[0]
        )(params)
        w_on = float(p0_bk[0, a_i])
        w_of = float(q_beh_bk[0, a_i])
        l_on_exp += w_on * float(l_on)
        l_of_exp += w_of * float(l_of)
        g_onpol_exp = jax.tree.map(lambda acc, g, w=w_on: acc + w * g, g_onpol_exp, g_on)
        g_offis_exp = jax.tree.map(lambda acc, g, w=w_of: acc + w * g, g_offis_exp, g_of)

    assert abs(l_on_exp - l_of_exp) < 1.0e-6, (
        f"FP32 expected loss mismatch: {l_on_exp} vs {l_of_exp}"
    )
    g_on_norm = math.sqrt(sum(float(jnp.sum(g * g)) for g in jax.tree.leaves(g_onpol_exp)))
    g_diff_norm = math.sqrt(
        sum(
            float(jnp.sum((a - b) * (a - b)))
            for a, b in zip(jax.tree.leaves(g_onpol_exp), jax.tree.leaves(g_offis_exp), strict=True)
        )
    )
    assert g_diff_norm / max(g_on_norm, 1.0e-12) < 1.0e-2, (
        f"BF16 param-grad relative mismatch: {g_diff_norm / max(g_on_norm, 1e-12)}"
    )

    # Dense vs ragged parity with q_beh_bk active
    l_q_dense, _ = actor_minibatch_loss(params, cfg, rl_off_is, q_beh_bk=q_beh_bk, **batch)
    rag_b = _dense_to_ragged(batch)
    q_beh_rag = jnp.concatenate([q_beh_bk[0, :3], q_beh_bk[1, :3]], axis=0)
    l_q_rag, _ = actor_minibatch_loss(params, cfg, rl_off_is, q_beh_bk=q_beh_rag, **rag_b)
    assert abs(float(l_q_dense - l_q_rag)) < 1.0e-5

    # 2c. V-trace compute_semimdp_gae trace-cutting check
    T, B = 4, 3
    u4 = payoff_vector("arena")
    seat = jnp.zeros((T, B), dtype=jnp.int32)  # seat 0 acts every step
    rew4 = jnp.zeros((T, B, 4), dtype=jnp.float32).at[2, :, 0].set(1.0)  # +1.0 shock at t=2
    ds4 = jnp.zeros((T, B, 4), dtype=jnp.float32)
    td = jnp.zeros((T, B), dtype=jnp.bool_)
    kd = jnp.zeros((T, B), dtype=jnp.bool_)
    trk = jnp.zeros((T, B, 4), dtype=jnp.int32)
    v_exp = jnp.array(
        [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3], [0.4, 0.4, 0.4]], dtype=jnp.float32
    )
    q_ch = v_exp + jnp.float32(0.05)
    boot_rp = jnp.full((B, 4, 4), 0.25, dtype=jnp.float32)
    boot_v = jnp.zeros((B, 4), dtype=jnp.float32)

    gae_none = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew4,
        ds4_pts=ds4,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.9,
        gae_lambda_critic=1.0,
        use_q_boost=True,
        boot_v_exp_abs=boot_v,
    )
    # q_beh_is_ratio == 1.0 everywhere => bit-exact match to None
    gae_ones = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew4,
        ds4_pts=ds4,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.9,
        gae_lambda_critic=1.0,
        use_q_boost=True,
        boot_v_exp_abs=boot_v,
        q_beh_is_ratio=jnp.ones((T, B), dtype=jnp.float32),
    )
    assert float(jnp.max(jnp.abs(gae_none.adv_td - gae_ones.adv_td))) == 0.0
    assert float(jnp.max(jnp.abs(gae_none.returns - gae_ones.returns))) == 0.0

    # Lane 0: c_2 = 0.0 (cuts t=2 shock completely at t=1); Lane 1: c_2 = 0.25; Lane 2: c_2 = 2.5 (capped at 1.0)
    is_rat = jnp.ones((T, B), dtype=jnp.float32)
    is_rat = is_rat.at[2, 0].set(0.0).at[2, 1].set(0.25).at[2, 2].set(2.5)
    gae_cut = compute_semimdp_gae(
        actor_seat=seat,
        rewards4=rew4,
        ds4_pts=ds4,
        term_done=td,
        kyoku_done=kd,
        term_rank4_abs=trk,
        v_exp=v_exp,
        q_chosen=q_ch,
        boot_rp_abs=boot_rp,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.9,
        gae_lambda_critic=1.0,
        use_q_boost=True,
        boot_v_exp_abs=boot_v,
        q_beh_is_ratio=is_rat,
    )
    # At t=1, lane 0 (c_2=0.0) has exact 1-step advantage v_exp[2]-v_exp[1] and return v_exp[2]
    assert abs(float(gae_cut.adv_td[1, 0]) - (0.3 - 0.2)) < 1.0e-6
    assert abs(float(gae_cut.returns[1, 0]) - 0.3) < 1.0e-6
    # Lane 2 (c_2=2.5 clipped to 1.0) matches gae_none identically
    assert float(jnp.max(jnp.abs(gae_cut.adv_td[:, 2] - gae_none.adv_td[:, 2]))) < 1.0e-6
    assert float(jnp.max(jnp.abs(gae_cut.returns[:, 2] - gae_none.returns[:, 2]))) < 1.0e-6
    # Lane 1 (c_2=0.25) linearly interpolates 0.25 of the future trace between lane 0 and lane 2
    expected_adv_11 = float(gae_cut.adv_td[1, 0]) + 0.25 * float(
        gae_cut.adv_td[1, 2] - gae_cut.adv_td[1, 0]
    )
    assert abs(float(gae_cut.adv_td[1, 1]) - expected_adv_11) < 1.0e-6
