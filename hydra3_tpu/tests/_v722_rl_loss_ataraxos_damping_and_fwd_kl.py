from __future__ import annotations

try:
    from _v722_rl_loss_common import (
        V72RlConfig,
        _dense_to_ragged,
        _make_actor_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        generation_schedule,
        init_model_params,
        itertools,
        jax,
        jnp,
    )
except ModuleNotFoundError:
    from tests._v722_rl_loss_common import (
        V72RlConfig,
        _dense_to_ragged,
        _make_actor_batch,
        _tiny_actor_cfg,
        actor_minibatch_loss,
        generation_schedule,
        init_model_params,
        itertools,
        jax,
        jnp,
    )


def test_ataraxos_coupled_dynamic_damping_schedule_and_fwd_kl_scaling() -> None:
    """8. Ataraxos coupled dynamic damping (clip_power/clip_min, kl_ema_power, fwd-KL scale)."""
    # 8a. Legacy defaults preserve exact legacy schedules bit-for-bit
    rl_default = V72RlConfig()
    assert rl_default.clip_power == 0.0
    assert rl_default.clip_min == 0.015
    assert rl_default.kl_ema_power == 0.0
    assert rl_default.kl_unif_fwd_scale_end == 1.0

    rl_legacy_const = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        clip_lo=0.04,
        clip_hi=0.06,
        decay_clip=False,
        kl_ema_beta=0.005,
        kl_ema_end=-1.0,
    )
    for g_chk in (1, 40, 160, 640, 1280):
        sc = generation_schedule(g_chk, rl_legacy_const)
        assert float(sc["clip_lo"]) == 0.04
        assert float(sc["clip_hi"]) == 0.06
        assert float(sc["kl_ema_beta"]) == 0.005
        assert float(sc["kl_unif_fwd_scale"]) == 1.0

    rl_legacy_decay = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        schedule_mode="cosine",
        actor_lr=1.0e-4,
        lr_min_ratio=0.10,
        clip_lo=0.04,
        clip_hi=0.06,
        decay_clip=True,
        kl_ema_beta=0.005,
        kl_ema_end=0.0005,
    )
    sc_end_leg = generation_schedule(1280, rl_legacy_decay)
    # actor_lr_ratio = 0.10 -> 0.04*0.10=0.004 and 0.06*0.10=0.006 both clamp at legacy floor 0.015
    assert float(sc_end_leg["clip_lo"]) == 0.015
    assert float(sc_end_leg["clip_hi"]) == 0.015
    assert abs(float(sc_end_leg["kl_ema_beta"]) - 0.0005) < 1.0e-12
    assert float(sc_end_leg["kl_unif_fwd_scale"]) == 1.0

    # 8b. Exact Ataraxos coupled power-law mode
    rl_ataraxos = V72RlConfig(
        gens=5000,
        stage_target_gens=5000,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        schedule_mode="powerlaw",
        lr_power=1.0,
        lr_min_ratio=0.01,
        actor_lr=8.0e-5,
        critic_lr=1.0e-4,
        critic_lr_exp=0.5,
        clip_lo=0.03,
        clip_hi=0.045,
        clip_power=1.0,
        clip_min=0.005,
        kl_ema_beta=0.005,
        kl_ema_end=0.0005,
        kl_ema_power=0.5,
        kl_unif_power=0.3,
        kl_unif_fwd_scale_end=0.25,
    )
    for g_w in (1, 20, 40):
        sc_w = generation_schedule(g_w, rl_ataraxos)
        assert float(sc_w["clip_lo"]) == 0.03
        assert float(sc_w["clip_hi"]) == 0.045
        assert float(sc_w["kl_ema_beta"]) == 0.005
        assert float(sc_w["kl_unif_fwd_scale"]) == 1.0

    probe_gens = (40, 80, 160, 320, 640, 1280, 4000, 5000)
    clip_los: list[float] = []
    clip_his: list[float] = []
    kl_emas: list[float] = []
    fwd_scales: list[float] = []
    for g_chk in probe_gens:
        sc = generation_schedule(g_chk, rl_ataraxos)
        c_lo = float(sc["clip_lo"])
        c_hi = float(sc["clip_hi"])
        k_ema = float(sc["kl_ema_beta"])
        f_sc = float(sc["kl_unif_fwd_scale"])
        clip_los.append(c_lo)
        clip_his.append(c_hi)
        kl_emas.append(k_ema)
        fwd_scales.append(f_sc)

        r_lin = 40.0 / float(g_chk)
        assert abs(c_lo - max(0.005, 0.03 * r_lin)) < 1.0e-12
        assert abs(c_hi - max(0.005, 0.045 * r_lin)) < 1.0e-12
        assert abs(k_ema - max(0.0005, 0.005 * (r_lin**0.5))) < 1.0e-12
        assert abs(f_sc - max(0.25, r_lin**0.3)) < 1.0e-12

    for seq in (clip_los, clip_his, kl_emas, fwd_scales):
        for prev_v, next_v in itertools.pairwise(seq):
            assert prev_v >= next_v - 1.0e-12, f"Expected monotonic non-increasing decay: {seq}"

    # Verify clip decays strictly below legacy 0.015 floor down to exact 0.005 floor
    assert clip_los[2] < 0.015 and clip_his[2] < 0.015
    assert clip_los[-1] == 0.005 and clip_his[-1] == 0.005
    # Verify kl_ema decays as t^-0.5 down to exact 0.0005 floor
    assert abs(kl_emas[2] - 0.0025) < 1.0e-12
    assert abs(kl_emas[4] - 0.00125) < 1.0e-12
    assert kl_emas[-1] == 0.0005
    # Verify fwd-KL scale decays down to exact 0.25 floor
    assert fwd_scales[2] < 1.0 and fwd_scales[-1] == 0.25

    # Edge cases: kl_ema_beta <= 0 -> 0.0; kl_ema_end == 0 -> unfloored; WSD clip_power; cosine fwd-KL
    rl_zero_ema = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        kl_ema_beta=0.0,
        kl_ema_end=0.0005,
        kl_ema_power=0.5,
    )
    assert float(generation_schedule(160, rl_zero_ema)["kl_ema_beta"]) == 0.0

    rl_unfloored_ema = V72RlConfig(
        gens=5000,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        kl_ema_beta=0.005,
        kl_ema_end=0.0,
        kl_ema_power=0.5,
    )
    assert abs(float(generation_schedule(4000, rl_unfloored_ema)["kl_ema_beta"]) - 0.0005) < 1.0e-12
    assert (
        abs(float(generation_schedule(16000, rl_unfloored_ema)["kl_ema_beta"]) - 0.00025) < 1.0e-12
    )

    rl_wsd_clip = V72RlConfig(
        gens=1280,
        critic_warmup_gens=0,
        lr_warmup_gens=40,
        schedule_mode="wsd",
        wsd_stable_frac=0.82,
        actor_lr=1.0e-4,
        clip_lo=0.03,
        clip_hi=0.045,
        clip_power=1.0,
        clip_min=0.005,
    )
    sc_wsd_mid = generation_schedule(320, rl_wsd_clip)
    assert abs(float(sc_wsd_mid["actor_lr"]) - 1.0e-4) < 1.0e-12
    assert abs(float(sc_wsd_mid["clip_lo"]) - 0.005) < 1.0e-12
    assert abs(float(sc_wsd_mid["clip_hi"]) - (0.045 * 40.0 / 320.0)) < 1.0e-12

    rl_cos_fwd = V72RlConfig(
        gens=1280,
        stage_target_gens=1280,
        critic_warmup_gens=0,
        kl_unif_power=0.0,
        kl_unif_fwd_scale_end=0.25,
    )
    assert abs(float(generation_schedule(1, rl_cos_fwd)["kl_unif_fwd_scale"]) - 1.0) < 1.0e-12
    assert abs(float(generation_schedule(1280, rl_cos_fwd)["kl_unif_fwd_scale"]) - 0.25) < 1.0e-12

    # Config validation rejects negative damping knobs
    for bad_kw in (
        {"clip_power": -0.1},
        {"clip_min": -0.001},
        {"kl_ema_power": -0.5},
        {"kl_unif_fwd_scale_end": -0.25},
    ):
        raised = False
        try:
            V72RlConfig(**bad_kw)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad_kw}"

    # 8c. actor_minibatch_loss Forward-KL term scales linearly with kl_unif_fwd_scale (dense + ragged)
    cfg = _tiny_actor_cfg(depth=1)
    params = init_model_params(cfg, seed=107)
    # Sharpen scorer.w_out so policy is decisively non-uniform and KL(U || pi) is well above noise
    params = {**params, "scorer.w_out": params["scorer.w_out"] * jnp.float32(15.0)}
    batch = _make_actor_batch(b_sz=4, seed=109, lc_vals=[4, 5, 3, 4])
    rl_nofwd = V72RlConfig(
        kl_unif_fwd_cat_weights=(0.0, 0.0, 0.0, 0.0),
        kl_ema_beta=0.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        b1_weight=0.0,
        b2_weight=0.0,
    )
    rl_fwd = V72RlConfig(
        kl_unif_fwd_cat_weights=(0.02, 0.02, 0.04, 0.01),
        kl_ema_beta=0.0,
        ent_cat_weights=(0.0, 0.0, 0.0, 0.0),
        b1_weight=0.0,
        b2_weight=0.0,
    )

    (l_base, _), g_base = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_nofwd, **batch), has_aux=True
    )(params)
    (l_10, aux_10), g_10 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_fwd, **batch), has_aux=True
    )(params)
    l_none, _ = actor_minibatch_loss(params, cfg, rl_fwd, kl_unif_fwd_scale=None, **batch)
    (l_025, aux_025), g_025 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(
            p, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.25), **batch
        ),
        has_aux=True,
    )(params)
    (l_000, aux_000), g_000 = jax.value_and_grad(
        lambda p: actor_minibatch_loss(p, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.0), **batch),
        has_aux=True,
    )(params)

    l_025_py, _ = actor_minibatch_loss(params, cfg, rl_fwd, kl_unif_fwd_scale=0.25, **batch)

    fwd_delta_10 = float(l_10 - l_base)
    assert fwd_delta_10 > 1.0e-4, f"Expected strictly positive Forward-KL loss, got {fwd_delta_10}"
    assert float(l_10) == float(l_none)
    assert abs(float(l_025 - l_025_py)) < 1.0e-6
    assert abs(float(l_000 - l_base)) < 1.0e-6
    assert abs(float(l_025 - l_base) - 0.25 * fwd_delta_10) < 1.0e-6
    assert abs(float(aux_10["kl_unif_fwd"] - aux_025["kl_unif_fwd"])) < 1.0e-6
    assert abs(float(aux_10["kl_unif_fwd"] - aux_000["kl_unif_fwd"])) < 1.0e-6

    g_zero_diff = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(jax.tree.leaves(g_000), jax.tree.leaves(g_base), strict=True)
    )
    assert g_zero_diff < 1.0e-4, f"Expected zero Forward-KL grad at scale=0.0, got {g_zero_diff}"
    b_out_lin_diff = float(
        jnp.max(
            jnp.abs(
                (g_025["scorer.b_out"] - g_base["scorer.b_out"])
                - 0.25 * (g_10["scorer.b_out"] - g_base["scorer.b_out"])
            )
        )
    )
    assert b_out_lin_diff < 1.0e-7, (
        f"Expected exact FP32 0.25x Forward-KL scaling on scorer.b_out, got {b_out_lin_diff}"
    )
    g_lin_diff = max(
        float(jnp.max(jnp.abs((g25 - gb) - 0.25 * (g10 - gb))))
        for g25, g10, gb in zip(
            jax.tree.leaves(g_025), jax.tree.leaves(g_10), jax.tree.leaves(g_base), strict=True
        )
    )
    assert g_lin_diff < 1.0e-3, (
        f"Expected 0.25x Forward-KL grad scaling within BF16 backward ULP, got {g_lin_diff}"
    )

    # Ragged path linear scaling parity
    rag_batch = _dense_to_ragged(batch)
    l_rag_025, _ = actor_minibatch_loss(
        params, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.25), **rag_batch
    )
    l_rag_000, _ = actor_minibatch_loss(
        params, cfg, rl_fwd, kl_unif_fwd_scale=jnp.float32(0.0), **rag_batch
    )
    assert abs(float(l_rag_025 - l_025)) < 1.0e-5
    assert abs(float(l_rag_000 - l_base)) < 1.0e-5
