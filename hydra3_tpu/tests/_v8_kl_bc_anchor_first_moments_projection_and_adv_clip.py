from __future__ import annotations

try:
    from _v8_kl_bc_anchor_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _project_v4_constant_sum,
        _reset_opt_first_moments,
        _TinyMockPool,
        actor_minibatch_loss,
        compute_semimdp_gae,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        make_initial_train_state,
        math,
        np,
        param_allows_wd,
        params_to_numpy_f32,
    )
except ModuleNotFoundError:
    from tests._v8_kl_bc_anchor_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        V72ModelConfig,
        V72RlConfig,
        _project_v4_constant_sum,
        _reset_opt_first_moments,
        _TinyMockPool,
        actor_minibatch_loss,
        compute_semimdp_gae,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        make_initial_train_state,
        math,
        np,
        param_allows_wd,
        params_to_numpy_f32,
    )


def test_periodic_ref_reset_snapshots_actor_p_and_zeros_first_moments() -> None:
    """Verify NashPG/ProRL periodic reset snapshots actor_p (not actor_ema) and zeros adam_m/muon_m."""
    actor_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    privq_cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=True)
    dev = jax.devices()[0]

    # 1. Direct optimizer first-moment reset test for both AdamW and Muon hybrid states
    for use_muon, opt_mode in ((False, "adamw"), (True, "muon")):
        p = init_model_params(actor_cfg, seed=41)
        opt = init_opt_state(p, actor_cfg, use_muon=use_muon, opt_mode=opt_mode)
        opt_filled = opt._replace(
            step=jnp.int32(42),
            muon_m=jax.tree.map(lambda x: jnp.full_like(x, 0.75), opt.muon_m),
            adam_m=jax.tree.map(lambda x: jnp.full_like(x, -0.50), opt.adam_m),
            adam_v=jax.tree.map(lambda x: jnp.full_like(x, 0.25), opt.adam_v),
        )
        opt_reset = _reset_opt_first_moments(opt_filled)
        assert int(opt_reset.step) == 42
        for k, v in opt_reset.adam_m.items():
            assert float(jnp.max(jnp.abs(v))) == 0.0, f"adam_m[{k}] not zeroed ({opt_mode})"
        for k, v in opt_reset.muon_m.items():
            assert float(jnp.max(jnp.abs(v))) == 0.0, f"muon_m[{k}] not zeroed ({opt_mode})"
        for v in opt_reset.adam_v.values():
            assert float(jnp.min(v)) == 0.25 and float(jnp.max(v)) == 0.25

    # 2. End-to-end trainer run with ref_reset_every=2 (AdamW + decoupled eval_ema)
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=4,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        actor_lr=1.0e-3,
        use_muon=False,
        opt_mode="adamw",
        kl_ema_beta=0.02,
        kl_ema_forward=False,
        kl_ref_frozen_bc=False,
        ref_reset_every=2,
        ema_beta=0.992,
        eval_ema_beta=0.995,
        b1_weight=0.0,
        b2_weight=0.0,
        fork_max_count=0,
        tv_critic_slots=0,
        critic_replay_gens=0,
    )
    trainer = Hydra3TpuTrainer(
        actor_cfg,
        privq_cfg,
        rl_cfg,
        pack_steps=1,
        device=dev,
        seed=55,
        auto_warmup_compile=False,
    )
    pool = _TinyMockPool(num_cohorts=2, batch_per_cohort=4)
    ap = init_model_params(actor_cfg, seed=56)
    qp = init_model_params(privq_cfg, seed=57)
    state = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=58, device=dev, use_muon=False, opt_mode="adamw"
    )
    # Seed distinct non-zero actor vs lagging actor_ema/eval_ema and non-zero moments
    shifted_actor = jax.tree.map(lambda x: x + jnp.asarray(0.25, dtype=x.dtype), state.actor)
    seeded_opt = state.actor_opt._replace(
        step=jnp.int32(5),
        adam_m=jax.tree.map(lambda x: jnp.full_like(x, 0.3), state.actor_opt.adam_m),
        adam_v=jax.tree.map(lambda x: jnp.full_like(x, 0.4), state.actor_opt.adam_v),
    )
    state = state._replace(actor=shifted_actor, actor_opt=seeded_opt)
    trainer.set_eval_actor(state.actor_ema)
    assert trainer._actor_eval_ema is not None

    # Gen 1: no reset yet -> adam_m remains non-zero
    state, _ = trainer.run_generation(state, pool, 1)
    assert int(state.actor_opt.step) == 6
    assert max(float(jnp.max(jnp.abs(v))) for v in state.actor_opt.adam_m.values()) > 0.0

    # Gen 2: ref_reset_every=2 fires -> kl_ref == actor_p (!= actor_ema), adam_m == 0, adam_v > 0, step == 7
    state, _ = trainer.run_generation(state, pool, 2)
    assert trainer._actor_kl_ref is not None
    assert trainer._last_kl_ref_gen == 2
    assert int(state.actor_opt.step) == 7
    kl_ref_np = params_to_numpy_f32(trainer._actor_kl_ref)
    actor_np = params_to_numpy_f32(state.actor)
    ema_np = params_to_numpy_f32(state.actor_ema)
    eval_ema_np = params_to_numpy_f32(trainer._actor_eval_ema)
    for k in actor_np:
        np.testing.assert_array_equal(kl_ref_np[k], actor_np[k])
    assert float(np.max(np.abs(kl_ref_np["stem.w"] - ema_np["stem.w"]))) > 0.1
    assert float(np.max(np.abs(kl_ref_np["stem.w"] - eval_ema_np["stem.w"]))) > 0.1
    assert max(float(jnp.max(jnp.abs(v))) for v in state.actor_opt.adam_m.values()) == 0.0
    assert min(float(jnp.min(v)) for v in state.actor_opt.adam_v.values()) > 0.0


def test_boot_rp_tot_constant_sum_hyperplane_projection() -> None:
    """Verify _project_v4_constant_sum matches v4 - (mean(v4) - mean(u4)) for boot_rp_tot & multi-utility."""
    u4 = jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32)  # sum = 0.4, mean = 0.1
    # Construct deliberately non-doubly-stochastic [B, 4, 4] rank probs (all seats biased toward 1st)
    rp_raw = jnp.array(
        [
            [
                [0.60, 0.20, 0.10, 0.10],
                [0.50, 0.25, 0.15, 0.10],
                [0.40, 0.30, 0.20, 0.10],
                [0.30, 0.30, 0.20, 0.20],
            ],
            [
                [0.10, 0.10, 0.20, 0.60],
                [0.10, 0.20, 0.20, 0.50],
                [0.15, 0.15, 0.30, 0.40],
                [0.20, 0.20, 0.30, 0.30],
            ],
        ],
        dtype=jnp.float32,
    )
    v4_raw = jnp.sum(rp_raw * u4[None, None, :], axis=-1)
    expected = v4_raw - (jnp.mean(v4_raw, axis=-1, keepdims=True) - jnp.mean(u4))
    got = _project_v4_constant_sum(rp_raw, u4)
    np.testing.assert_allclose(np.asarray(got), np.asarray(expected), atol=1.0e-6)
    # Exact constant-sum invariant: sum_s V_s == sum(u4) for every row
    np.testing.assert_allclose(
        np.asarray(jnp.sum(got, axis=-1)),
        np.full((2,), float(jnp.sum(u4)), dtype=np.float32),
        atol=1.0e-6,
    )

    # Multi-utility guard: row 0 homogeneous (projected), row 1 heterogeneous (unprojected)
    u4_alt = jnp.array([1.2, 0.4, -0.2, -1.4], dtype=jnp.float32)
    u4_seat_b44 = jnp.stack(
        [
            jnp.broadcast_to(u4[None, :], (4, 4)),
            jnp.stack([u4, u4_alt, u4, u4_alt], axis=0),
        ],
        axis=0,
    )
    got_mu = _project_v4_constant_sum(rp_raw, u4, u4_seat_b44)
    v4_mu_raw = jnp.sum(rp_raw * u4_seat_b44, axis=-1)
    np.testing.assert_allclose(np.asarray(got_mu[0]), np.asarray(expected[0]), atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(got_mu[1]), np.asarray(v4_mu_raw[1]), atol=1.0e-6)

    # Zero horizon-boundary mismatch inside compute_semimdp_gae when v_state == projected boot
    T, B = 2, 2
    actor_seat = jnp.zeros((T, B), dtype=jnp.int32)
    rewards4 = jnp.zeros((T, B, 4), dtype=jnp.float32)
    ds4_pts = jnp.zeros((T, B, 4), dtype=jnp.float32)
    term_done = jnp.zeros((T, B), dtype=jnp.bool_)
    kyoku_done = jnp.zeros((T, B), dtype=jnp.bool_)
    term_rk4 = jnp.zeros((T, B, 4), dtype=jnp.int32)
    v_proj_s0 = jnp.broadcast_to(got[:, 0][None, :], (T, B))
    gae_proj = compute_semimdp_gae(
        actor_seat=actor_seat,
        rewards4=rewards4,
        ds4_pts=ds4_pts,
        term_done=term_done,
        kyoku_done=kyoku_done,
        term_rank4_abs=term_rk4,
        v_exp=v_proj_s0,
        q_chosen=v_proj_s0,
        boot_rp_abs=rp_raw,
        u4=u4,
        gamma=1.0,
        gae_lambda=0.95,
        use_q_boost=False,
        boot_v_exp_abs=got,
    )
    # Constant V_s across boundary -> exact 0.0 TD error at truncated horizon!
    np.testing.assert_allclose(np.asarray(gae_proj.adv_td), np.zeros((T, B)), atol=1.0e-6)


def test_rl_loss_adv_clip_pg_denom_and_simbav2_wd_exemption() -> None:
    """Verify adv_eff clipping, skip_bh n_act normalization, and critic.w_sb1/2 WD exemption."""
    assert param_allows_wd("critic.w_sb1") is False
    assert param_allows_wd("critic.w_sb2") is False
    assert param_allows_wd("critic.w_in") is True

    cfg = V72ModelConfig(width=64, depth=2, heads=1, ff_dim=128, is_priv_qcritic=False)
    params = init_model_params(cfg, seed=71)
    B = 4
    rng = np.random.default_rng(72)
    tok = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, PUBLIC_WIRE_WIDTH)), dtype=jnp.bfloat16)
    ev = jnp.zeros((B, 72), dtype=jnp.uint32)
    el = jnp.ones((B,), dtype=jnp.int32)
    desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(4):
            desc_bk[b, k, 1] = 1
            desc_bk[b, k, 3] = k
    lc_all_act = jnp.array([4, 4, 4, 4], dtype=jnp.int32)
    lc_half_forced = jnp.array([4, 4, 1, 1], dtype=jnp.int32)
    old_lp = jnp.full((B, 32), -math.log(4.0), dtype=jnp.float32)
    ema_lp = jnp.full((B, 32), -math.log(4.0) - 0.1, dtype=jnp.float32)
    q_priv = jnp.zeros((B, 32), dtype=jnp.float32)
    hero = jnp.ones((B,), dtype=jnp.bool_)
    common = {
        "tokens_bf16": tok,
        "events_u32": ev,
        "event_lens": el,
        "desc_bk": jnp.asarray(desc_bk),
        "chosen_local": jnp.zeros((B,), dtype=jnp.int32),
        "old_logp": old_lp,
        "ema_logp": ema_lp,
        "q_priv": q_priv,
        "hero_mask": hero,
        "rank4_soft_tgt": jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32)[None], (B, 4, 4)),
        "hlgauss_tgt": jnp.zeros((B,), dtype=jnp.float32),
        "hlgauss_mask": jnp.zeros((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.zeros((B, 4, 37), dtype=jnp.uint8),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.0),
        "ent_scale": jnp.float32(0.0),
    }

    # 1. adv_eff clipped to [-adv_clip, +adv_clip]
    rl_clip = V72RlConfig(
        adv_clip=5.0,
        adv_fixed_scale=1.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.0,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
    )
    adv_at_bound = jnp.array([5.0, -5.0, 5.0, -5.0], dtype=jnp.float32)
    adv_outlier = jnp.array([50.0, -50.0, 50.0, -50.0], dtype=jnp.float32)
    l_bound, _ = actor_minibatch_loss(
        params, cfg, rl_clip, legal_counts=lc_all_act, adv_td=adv_at_bound, **common
    )
    l_outlier, _ = actor_minibatch_loss(
        params, cfg, rl_clip, legal_counts=lc_all_act, adv_td=adv_outlier, **common
    )
    assert math.isclose(float(l_bound), float(l_outlier), abs_tol=1.0e-6)

    # 2. skip_bh=True divides both l_pg and l_reg by n_act so forced lc=1 rows don't dilute scale
    rl_skip = V72RlConfig(
        adv_clip=5.0,
        adv_fixed_scale=1.0,
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.05,
        kl_ema_forward=False,
        kl_old_beta=0.0,
        kl_unif_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
    )
    # Duplicate rows 0..1 across all 4 slots so mean over active rows [0,1] == mean over [0,1,2,3]
    dup_idx = jnp.array([0, 1, 0, 1], dtype=jnp.int32)
    common_dup = {
        k: (v[dup_idx] if isinstance(v, jax.Array) and v.ndim >= 1 and v.shape[0] == B else v)
        for k, v in common.items()
    }
    adv_dup = jnp.array([0.8, -0.4, 0.8, -0.4], dtype=jnp.float32)
    l_4act, aux_4act = actor_minibatch_loss(
        params, cfg, rl_skip, legal_counts=lc_all_act, adv_td=adv_dup, **common_dup
    )
    l_2act, aux_2act = actor_minibatch_loss(
        params, cfg, rl_skip, legal_counts=lc_half_forced, adv_td=adv_dup, **common_dup
    )
    assert math.isclose(float(aux_4act["loss_pg"]), float(aux_2act["loss_pg"]), abs_tol=1.0e-5)
    assert math.isclose(float(l_4act), float(l_2act), abs_tol=1.0e-5)
