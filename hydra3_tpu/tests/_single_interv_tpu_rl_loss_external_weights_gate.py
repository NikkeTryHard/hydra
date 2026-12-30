from __future__ import annotations

from ._h3_si_common import CAT_RIICHI_DAMA, GATE_G0, GATE_G1, Any, jax, jnp, math, np


def test_rl_loss_single_interv_external_weights_and_rb_gate() -> None:
    """Verify `actor_minibatch_loss` single-interv external W_T, prefix W_{t-1}, and §5.4 RB gate."""
    from hydra3_tpu.config import V72ModelConfig, V72RlConfig
    from hydra3_tpu.rl_loss import SingleIntervActorBatch, actor_minibatch_loss
    from hydra3_tpu.safetensors_io import init_model_params

    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=6,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    params = init_model_params(a_cfg, seed=5401)
    B, K = 8, 32
    rng = np.random.default_rng(5402)
    tok = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 128)), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    lc = jnp.full((B,), 4, dtype=jnp.int32)
    desc = np.full((B, K, 16), -1, dtype=np.int8)
    for b in range(B):
        desc[b, 0, [0, 1, 3, 4, 5, 6]] = [0, 1, 5, 0, 0, 0]
        desc[b, 1, [0, 1, 3, 4, 5, 6]] = [1, 3, 5, 0, 0, 1]
        desc[b, 2, [0, 1, 3, 4, 5, 6]] = [2, 1, 10, 0, 0, 0]
        desc[b, 3, [0, 1, 3, 4, 5, 6]] = [3, 1, 12, 0, 0, 0]
    desc_j = jnp.asarray(desc)
    ch_local = jnp.array([0, 1, 0, 1, 2, 1, 0, 1], dtype=jnp.int32)

    old_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    ema_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    for b in range(B):
        p0 = np.array([0.30, 0.25, 0.25, 0.20], dtype=np.float32)
        pe = np.array([0.20, 0.35, 0.25, 0.20], dtype=np.float32)
        old_lp[b, :4] = np.log(p0)
        ema_lp[b, :4] = np.log(pe)
    old_lp_j = jnp.asarray(old_lp)
    ema_lp_j = jnp.asarray(ema_lp)
    q_zero = jnp.zeros((B, K), dtype=jnp.float32)
    adv_td = jnp.array([2.5, -1.8, 6.5, -7.0, 0.4, 1.2, -0.9, 0.7], dtype=jnp.float32)
    hero_m = jnp.array([True, True, True, True, True, True, False, True], dtype=jnp.bool_)
    rk4 = jnp.zeros((B, 4, 4), dtype=jnp.float32)
    hlg = jnp.zeros((B,), dtype=jnp.float32)
    hlgm = jnp.zeros((B,), dtype=jnp.float32)
    b1 = jnp.zeros((B, 4, 37), dtype=jnp.uint8)
    b2 = jnp.zeros((B, 3, 2), dtype=jnp.uint32)

    rl_base = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        adv_clip=5.0,
        adv_fixed_scale=0.25,
    )
    common_kw: dict[str, Any] = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": desc_j,
        "legal_counts": lc,
        "chosen_local": ch_local,
        "old_logp": old_lp_j,
        "ema_logp": ema_lp_j,
        "q_priv": q_zero,
        "adv_td": adv_td,
        "hero_mask": hero_m,
        "rank4_soft_tgt": rk4,
        "hlgauss_tgt": hlg,
        "hlgauss_mask": hlgm,
        "b1_target_u8": b1,
        "b2_wait_u64": b2,
        "b2_danger_u64": b2,
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
        "skip_actor_value_head": True,
    }

    # 1. si_batch=None -> exact 0.00e+00 parity and zero si_* telemetry.
    (l0, aux0), g0 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_base, **common_kw), has_aux=True
    )(params)
    for k_si in (
        "si_w_traj_mean",
        "si_w_traj_max",
        "si_ess_frac",
        "si_psi_sum",
        "si_rb_loss",
        "si_rb_tr_clip_frac",
    ):
        assert float(aux0[k_si]) == 0.0, (k_si, aux0[k_si])

    g01 = np.zeros((B, K), dtype=np.uint8)
    g01[:, 0] = GATE_G0
    g01[:, 1] = GATE_G1
    g01_j = jnp.asarray(g01)
    cat_j = jnp.full((B,), CAT_RIICHI_DAMA, dtype=jnp.int8)
    ret_term = jnp.array([1.0, -0.6, 0.8, -1.2, 0.2, 0.9, -0.4, 0.5], dtype=jnp.float32)
    v_state = jnp.array([0.1, 0.0, 0.2, -0.1, 0.0, 0.2, 0.0, 0.1], dtype=jnp.float32)

    # 2. External w_traj outside BOTH PPO ratio & advantage clips + prefix w_prefix on Reverse-KL!
    rl_si_no_rb = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        adv_clip=5.0,
        adv_fixed_scale=0.25,
        single_interv_eps=0.25,
        rb_gate_kappa=0.0,
    )
    si_unit = SingleIntervActorBatch(
        w_traj=jnp.ones((B,), dtype=jnp.float32),
        w_prefix=jnp.ones((B,), dtype=jnp.float32),
        psi_rb=jnp.zeros((B,), dtype=jnp.float32),
        gate_g01_u8=g01_j,
        ret_term=ret_term,
        v_state=v_state,
        cat_id_i8=cat_j,
    )
    (l1, aux1), g1 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_si_no_rb, si_batch=si_unit, **common_kw),
        has_aux=True,
    )(params)
    assert abs(float(l1) - float(l0)) < 1.0e-6
    assert abs(float(aux1["si_w_traj_mean"]) - 1.0) < 1.0e-6
    assert abs(float(aux1["si_ess_frac"]) - 1.0) < 1.0e-6
    for k_p in params:
        np.testing.assert_allclose(np.asarray(g1[k_p]), np.asarray(g0[k_p]), atol=1.0e-6)

    # Scaling w_traj by 1.25 and w_prefix by 0.80 scales loss_pg by 1.25x (even on clipped adv_td=6.5!)
    # and scales kl_ema by 0.80x EXACTLY!
    si_scaled = SingleIntervActorBatch(
        w_traj=jnp.full((B,), 1.25, dtype=jnp.float32),
        w_prefix=jnp.full((B,), 0.80, dtype=jnp.float32),
        psi_rb=jnp.full((B,), 0.15, dtype=jnp.float32),
        gate_g01_u8=g01_j,
        ret_term=ret_term,
        v_state=v_state,
        cat_id_i8=cat_j,
    )
    l_sc, aux_sc = actor_minibatch_loss(params, a_cfg, rl_si_no_rb, si_batch=si_scaled, **common_kw)
    np.testing.assert_allclose(float(aux_sc["loss_pg"]), 1.25 * float(aux0["loss_pg"]), rtol=1.0e-5)
    np.testing.assert_allclose(float(aux_sc["kl_ema"]), 0.80 * float(aux0["kl_ema"]), rtol=1.0e-5)
    assert float(aux_sc["si_rb_loss"]) == 0.0
    assert abs(float(aux_sc["si_w_traj_max"]) - 1.25) < 1.0e-6
    assert abs(float(aux_sc["si_psi_sum"]) - 7.0 * 0.15) < 1.0e-5  # 7 active hero rows

    # 3. rb_gate_kappa > 0.0 adds non-zero finite RB gate loss & gradients!
    rl_si_rb = V72RlConfig(
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        adv_clip=5.0,
        adv_fixed_scale=0.25,
        single_interv_eps=0.25,
        rb_gate_kappa=0.50,
    )
    (l_rb_tot, aux_rb), g_rb = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, a_cfg, rl_si_rb, si_batch=si_scaled, **common_kw),
        has_aux=True,
    )(params)
    assert math.isfinite(float(l_rb_tot))
    assert float(aux_rb["si_rb_loss"]) != 0.0
    np.testing.assert_allclose(
        float(l_rb_tot) - float(l_sc), float(aux_rb["si_rb_loss"]), atol=1.0e-5
    )
    grad_diff_norm = math.sqrt(
        sum(
            float(jnp.sum((g_rb[k_p] - g1[k_p]) ** 2))
            for k_p in params
            if jnp.all(jnp.isfinite(g_rb[k_p]))
        )
    )
    assert all(bool(jnp.all(jnp.isfinite(g_rb[k_p]))) for k_p in params)
    assert grad_diff_norm > 1.0e-4
