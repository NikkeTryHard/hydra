from __future__ import annotations

try:
    from _wave9_vr1_bet12_common import (
        PUBLIC_WIRE_WIDTH,
        Any,
        BootRawPacket,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        StepOutcome,
        V72ModelConfig,
        V72RlConfig,
        export,
        init_model_params,
        init_opt_state,
        jax,
        jax_mesh,
        jnp,
        make_kernel_ops,
        time,
    )
except ModuleNotFoundError:
    from tests._wave9_vr1_bet12_common import (
        PUBLIC_WIRE_WIDTH,
        Any,
        BootRawPacket,
        Hydra3TpuTrainer,
        PackedRolloutGroup,
        StepOutcome,
        V72ModelConfig,
        V72RlConfig,
        export,
        init_model_params,
        init_opt_state,
        jax,
        jax_mesh,
        jnp,
        make_kernel_ops,
        time,
    )


def test_3_offline_tpu_v6e_hlo_hygiene(*, full_export: bool = False) -> None:
    t0 = time.perf_counter()
    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=2560,
        batch_per_cohort=512,
        num_cohorts=2,
        horizon=64,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=2,
        critic_warmup_gens=0,
        critic_replay_gens=4,
        critic_replay_passes=3,
        frozen_league_frac=0.25,
        fork_max_count=256,
        fork_horizon=16,
        fork_waves=8,
        fork_pair_weight=1.0,
        live_vpi=True,
        kuba_baseline=True,
        adaptive_dr_cstar=True,
        fix_qmse_jacobian=True,
        unify_trunc_head=True,
        fork_delta_p=True,
        fork_triangle_k3=True,
        fork_stop_at_kyoku=True,
        vgrp_for_forks=True,
        fork_asi_ppi=True,
        adv_spread_filter_q=0.0,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=False)
    tr = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=4,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        seed=91000,
        auto_warmup_compile=False,
    )
    P, B_f, k_br = tr._fork_shapes(use_2c=True)
    assert (P, B_f, k_br) == (168, 256, 3), (
        f"Expected (168, 256, 3) for 14m K=3, got {(P, B_f, k_br)}"
    )

    qp = init_model_params(q_cfg, seed=2)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    qp_s = _tsds(qp)
    sf32 = _s((), jnp.float32)

    fork_b_s = (
        _s((P, 39, 128), jnp.uint16),
        _s((P, 39, 16), jnp.uint16),
        _s((P, 72), jnp.uint32),
        _s((P,), jnp.int32),
        _s((P, 16), jnp.int8),
        _s((P, 16), jnp.int8),
        _s((P,), jnp.float32),
        _s((P,), jnp.bool_),
        _s((P,), jnp.bool_),
        _s((P, 4), jnp.float32),
        _s((P,), jnp.float32),
        _s((P, 16), jnp.int8),
        _s((P, 4), jnp.float32),
        _s((P, 4), jnp.float32),
        _s((P,), jnp.float32),
        _s((P,), jnp.float32),
        _s((P,), jnp.bool_),
    )

    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    with jax.sharding.use_abstract_mesh(mesh):
        mlir_fk = export.export(tr._fork_grad_fn, platforms=("tpu",))(
            qp_s, fork_b_s, sf32
        ).mlir_module()

    # fork_grad_fn (Bet #1 4D Δp + K=3 + Zero-Copy enc_sb + Bet #2 IPW):
    # zero [168,39,384], zero scatter, 1 shared backbone, 3 edit_scorer_chosen_sb_vmem fwd+bwd!
    assert "168x39x384" not in mlir_fk, (
        "fork_grad_fn materialized [168, 39, 384] instead of zero-copy enc_sb!"
    )
    assert mlir_fk.count('"stablehlo.scatter"') == 0, "fork_grad_fn emitted scatter!"
    cc_fk = "\n".join(
        ln for ln in mlir_fk.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
    )
    assert cc_fk.count("hydra_stem_pack_3g_fwd") == 1
    assert (
        cc_fk.count("hydra_bvt_s0_fwd") == 1
        and cc_fk.count("hydra_bvt_s1_fwd") == 1
        and cc_fk.count("hydra_bvt_s2_fwd") == 1
    )
    assert cc_fk.count("edit_scorer_chosen_sb_vmem_fwd") == 3
    assert cc_fk.count("edit_scorer_chosen_sb_vmem_bwd") == 3

    extra_msg = ""
    if full_export:
        ap = init_model_params(a_cfg, seed=1)
        a_opt = init_opt_state(ap, a_cfg)
        mega = ro_ops["rollout_mega_6l"]
        a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
        q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)
        ap_s, aopt_s = _tsds(ap), _tsds(a_opt)
        aro_s = {**ap_s, "_stacked_rollout_w": _tsds(a_sw)}
        qro_s = {**qp_s, "_stacked_rollout_w": _tsds(q_sw)}
        si32, sbool = _s((), jnp.int32), _s((), jnp.bool_)
        ng, Bm, Bc = 32, 2048, 512
        pkts_all_s = PackedRolloutGroup(
            tok_pub_bf16=_s((ng, Bm, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
            priv_extra_bf16=_s((ng, Bm, 39, 16), jnp.bfloat16),
            events_u32=_s((ng, Bm, 72), jnp.uint32),
            event_lens=_s((ng, Bm), jnp.int32),
            desc_bk=_s((ng, Bm, 32, 16), jnp.int8),
            legal_counts=_s((ng, Bm), jnp.int32),
            b1_cd1_u8=_s((ng, Bm, 4, 37), jnp.uint8),
            b2_wait_u32=_s((ng, Bm, 3, 2), jnp.uint32),
            b2_danger_u32=_s((ng, Bm, 3, 2), jnp.uint32),
            actor_seat=_s((ng, Bm), jnp.int32),
        )
        outcomes_s = StepOutcome(
            term_done=_s((128, Bc), jnp.bool_),
            kyoku_done=_s((128, Bc), jnp.bool_),
            term_rank4=_s((128, Bc, 4), jnp.int32),
            ds4_pts=_s((128, Bc, 4), jnp.float32),
        )
        boot_s = tuple(
            BootRawPacket(
                tok_pub_pad128_u16=_s((Bc, 39, 128), jnp.uint16),
                priv_extra_u16=_s((Bc, 39, 16), jnp.uint16),
                events_u32=_s((Bc, 72), jnp.uint32),
                event_lens=_s((Bc,), jnp.int32),
                actor_seat=_s((Bc,), jnp.int32),
                desc_bk=_s((Bc, 32, 16), jnp.int8),
                legal_counts=_s((Bc,), jnp.int32),
                boot_beh_lp=_s((Bc, 32), jnp.float32),
            )
            for _ in range(2)
        )
        with jax.sharding.use_abstract_mesh(mesh):
            mlir_sw = export.export(tr._sweep_and_gae_full, platforms=("tpu",))(
                aro_s,
                qro_s,
                pkts_all_s,
                _s((ng, Bm), jnp.int32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm), jnp.bool_),
                outcomes_s,
                boot_s,
                sbool,
            ).mlir_module()
            mlir_act = export.export(tr._actor_mb_step, platforms=("tpu",))(
                ap_s,
                aopt_s,
                pkts_all_s,
                _s((ng, Bm), jnp.int32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm, 32), jnp.float32),
                _s((ng, Bm), jnp.bool_),
                _s((ng, Bm), jnp.float32),
                _s((ng, Bm, 4, 4), jnp.float32),
                _s((ng, Bm), jnp.float32),
                _s((ng, Bm), jnp.float32),
                si32,
                sf32,
                sf32,
                sf32,
                sf32,
                _s((4,), jnp.float32),
                sf32,
            ).mlir_module()
        assert (
            "2048x39x384" not in mlir_sw
            and "1024x39x384" not in mlir_sw
            and "1536x39x" not in mlir_sw
        )
        assert mlir_sw.count("stablehlo.case") == 0 and mlir_sw.count('"stablehlo.scatter"') == 0
        cc_sw = "\n".join(
            ln for ln in mlir_sw.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
        )
        assert (
            cc_sw.count("hydra_rollout_s0_2l") == 3
            and cc_sw.count("hydra_rollout_s1_2l") == 3
            and cc_sw.count("hydra_rollout_s2_2l") == 3
        )
        assert cc_sw.count("edit_scorer_all_k_sb_vmem_fwd") == 3
        assert mlir_act.count('"stablehlo.scatter"') == 0 and mlir_act.count("stablehlo.case") == 0
        extra_msg = " + sweep_and_gae(3x enc_sb, 0 2048x39x384) + actor_mb_step(0 scatter)"

    print(
        "[PASS] 3. Offline TPU v6e 14m tier2 StableHLO audit (fork K=3 P=168 B_f=256: "
        f"0 [168,39,384], 0 scatter, 1 shared bvt + 3 chosen_sb{extra_msg}) [{time.perf_counter() - t0:.2f}s]"
    )
