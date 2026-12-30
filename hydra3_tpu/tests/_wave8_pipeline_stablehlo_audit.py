from __future__ import annotations

from ._h3_w8p_common import (
    PUBLIC_WIRE_WIDTH,
    Any,
    BootRawPacket,
    CriticReplayGroup,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    PartitionedLeagueStep,
    StepOutcome,
    V72ModelConfig,
    V72RlConfig,
    _get_dual_greedy_step_part_fn,
    export,
    init_model_params,
    init_opt_state,
    jax,
    jax_mesh,
    jnp,
    make_kernel_ops,
)


def test_offline_tpu_v6e_stablehlo_audit() -> None:
    """Export production 14m Wave-8 JITs (`B_micro=2048, B_hero=432, B_opp=180, P=256`) to TPU v6e."""
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )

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
        critic_replay_gens=4,
        critic_replay_passes=3,
        frozen_league_frac=0.25,
        fork_max_count=256,
        fork_horizon=16,
        fork_waves=8,
        fork_pair_weight=1.0,
        tv_critic_slots=4,
        tv_critic_cap=16384,
        tv_batch_size=2048,
        tv_min_fill=2048,
        tv_critic_weight=0.25,
        tv_critic_passes=1,
    )
    tr_ops, ro_ops = make_kernel_ops("tier2", interpret=False)
    trainer = Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=4,
        kernel_ops=tr_ops,
        rollout_kernel_ops=ro_ops,
        seed=91000,
        auto_warmup_compile=False,
    )
    assert (trainer._b_hero, trainer._b_opp) == (432, 180)
    assert trainer._sweep_b_act == 1536
    assert trainer._use_unified_tv

    # Construct abstract ShapeDtypeStructs matching exact 14m production tensors
    ap = init_model_params(a_cfg, seed=1)
    qp = init_model_params(q_cfg, seed=2)
    a_opt = init_opt_state(ap, a_cfg)
    q_opt = init_opt_state(qp, q_cfg)
    mega = ro_ops["rollout_mega_6l"]
    a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
    q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)

    def _tsds(tree: Any) -> Any:
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    ap_s = _tsds(ap)
    qp_s = _tsds(qp)
    aopt_s = _tsds(a_opt)
    qopt_s = _tsds(q_opt)
    aro_s = {**ap_s, "_stacked_rollout_w": _tsds(a_sw)}
    qro_s = {**qp_s, "_stacked_rollout_w": _tsds(q_sw)}
    rk_s = jax.ShapeDtypeStruct((), jax.random.key(0).dtype)
    sf32 = jax.ShapeDtypeStruct((), jnp.float32)
    si32 = jax.ShapeDtypeStruct((), jnp.int32)
    sbool = jax.ShapeDtypeStruct((), jnp.bool_)

    def _s(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, dt)

    n_grp_total, n_grp_mb, B_micro, Bc = 32, 16, 2048, 512
    B_hero, B_opp, P = 432, 180, 256

    pkts_all_s = PackedRolloutGroup(
        tok_pub_bf16=_s((n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((n_grp_total, B_micro, 39, 16), jnp.bfloat16),
        events_u32=_s((n_grp_total, B_micro, 72), jnp.uint32),
        event_lens=_s((n_grp_total, B_micro), jnp.int32),
        desc_bk=_s((n_grp_total, B_micro, 32, 16), jnp.int8),
        legal_counts=_s((n_grp_total, B_micro), jnp.int32),
        b1_cd1_u8=_s((n_grp_total, B_micro, 4, 37), jnp.uint8),
        b2_wait_u32=_s((n_grp_total, B_micro, 3, 2), jnp.uint32),
        b2_danger_u32=_s((n_grp_total, B_micro, 3, 2), jnp.uint32),
        actor_seat=_s((n_grp_total, B_micro), jnp.int32),
    )
    crit_slab_s = CriticReplayGroup(
        tok_pub_bf16=_s((4 * n_grp_total, B_micro, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((4 * n_grp_total, B_micro, 39, 16), jnp.bfloat16),
        events_u32=_s((4 * n_grp_total, B_micro, 72), jnp.uint32),
        event_lens=_s((4 * n_grp_total, B_micro), jnp.int32),
        chosen_desc_i8=_s((4 * n_grp_total, B_micro, 16), jnp.int8),
        returns=_s((4 * n_grp_total, B_micro), jnp.float32),
        rank4_soft_tgt=_s((4 * n_grp_total, B_micro, 4, 4), jnp.float32),
        hlgauss_tgt=_s((4 * n_grp_total, B_micro), jnp.float32),
        hlgauss_mask=_s((4 * n_grp_total, B_micro), jnp.float32),
    )
    tv_ring_s = (
        _s((16384, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        _s((16384, 39, 16), jnp.bfloat16),
        _s((16384, 72), jnp.uint32),
        _s((16384,), jnp.int32),
        _s((16384, 16), jnp.int8),
        _s((16384,), jnp.float32),
        _s((16384, 4, 4), jnp.float32),
    )
    part_s = PartitionedLeagueStep(
        maj_tok_pad128_u16=_s((B_hero, 39, 128), jnp.uint16),
        maj_events_u32=_s((B_hero, 72), jnp.uint32),
        maj_event_lens=_s((B_hero,), jnp.int32),
        maj_desc_bk=_s((B_hero, 32, 16), jnp.int8),
        maj_legal_counts=_s((B_hero,), jnp.int32),
        min_tok_pad128_u16=_s((B_opp, 39, 128), jnp.uint16),
        min_events_u32=_s((B_opp, 72), jnp.uint32),
        min_event_lens=_s((B_opp,), jnp.int32),
        min_desc_bk=_s((B_opp, 32, 16), jnp.int8),
        min_legal_counts=_s((B_opp,), jnp.int32),
        inv_slot=_s((Bc,), jnp.int32),
        use_minor_u8=_s((Bc,), jnp.uint8),
        priv_extra_u16=_s((Bc, 39, 16), jnp.uint16),
        b1_cd1_u8=_s((Bc, 4, 37), jnp.uint8),
        b2_wait_u32=_s((Bc, 3, 2), jnp.uint32),
        b2_danger_u32=_s((Bc, 3, 2), jnp.uint32),
        actor_seat=_s((Bc,), jnp.int32),
    )
    boot_s = tuple(
        BootRawPacket(
            tok_pub_pad128_u16=_s((Bc, 39, 128), jnp.uint16),
            priv_extra_u16=_s((Bc, 39, 16), jnp.uint16),
            events_u32=_s((Bc, 72), jnp.uint32),
            event_lens=_s((Bc,), jnp.int32),
            actor_seat=_s((Bc,), jnp.int32),
        )
        for _ in range(2)
    )
    outcomes_s = StepOutcome(
        term_done=_s((128, Bc), jnp.bool_),
        kyoku_done=_s((128, Bc), jnp.bool_),
        term_rank4=_s((128, Bc, 4), jnp.int32),
        ds4_pts=_s((128, Bc, 4), jnp.float32),
    )
    eval_part_fn = _get_dual_greedy_step_part_fn(a_cfg, Bc, B_hero, B_opp, ro_ops, "tpu")

    def _audit_mlir(name: str, mlir: str) -> dict[str, Any]:
        n_bytes = len(mlir)
        n_while = mlir.count("stablehlo.while")
        n_scatter = mlir.count('"stablehlo.scatter"')
        n_gather = mlir.count('"stablehlo.gather"')
        n_case = mlir.count("stablehlo.case")
        cc_lines = [
            ln for ln in mlir.splitlines() if "stablehlo.custom_call @tpu_custom_call" in ln
        ]
        n_tpu_cc = len(cc_lines)
        cc_blob = "\n".join(cc_lines)
        counts = {
            "bvt_s0_fwd": cc_blob.count("hydra_bvt_s0_fwd"),
            "bvt_s1_fwd": cc_blob.count("hydra_bvt_s1_fwd"),
            "bvt_s2_fwd": cc_blob.count("hydra_bvt_s2_fwd"),
            "bvt_s2_bwd": cc_blob.count("hydra_bvt_s2_bwd"),
            "bvt_s1_bwd": cc_blob.count("hydra_bvt_s1_bwd"),
            "bvt_s0_bwd": cc_blob.count("hydra_bvt_s0_bwd"),
            "rollout_s0": cc_blob.count("hydra_rollout_s0_2l"),
            "rollout_s1": cc_blob.count("hydra_rollout_s1_2l"),
            "rollout_s2": cc_blob.count("hydra_rollout_s2_2l"),
            "edit_all_k_fwd": cc_blob.count("edit_scorer_all_k_sb_vmem_fwd"),
            "edit_all_k_bwd": cc_blob.count("edit_scorer_all_k_sb_vmem_bwd"),
            "edit_chosen_sb_fwd": cc_blob.count("edit_scorer_chosen_sb_vmem_fwd"),
            "edit_chosen_sb_bwd": cc_blob.count("edit_scorer_chosen_sb_vmem_bwd"),
            "edit_chosen_vmem_fwd": cc_blob.count("edit_scorer_chosen_vmem_fwd"),
            "edit_chosen_vmem_bwd": cc_blob.count("edit_scorer_chosen_vmem_bwd"),
            "edit_chosen_fwd": (
                cc_blob.count("edit_scorer_chosen_sb_vmem_fwd")
                + cc_blob.count("edit_scorer_chosen_vmem_fwd")
            ),
            "edit_chosen_bwd": (
                cc_blob.count("edit_scorer_chosen_sb_vmem_bwd")
                + cc_blob.count("edit_scorer_chosen_vmem_bwd")
            ),
            "egru": sum(1 for ln in cc_lines if "event_gru" in ln or "egru" in ln),
        }
        assert "searchsorted" not in mlir, f"{name} contains searchsorted!"
        assert "edit_scorer_sc" not in mlir, f"{name} contains legacy edit_scorer_sc!"
        return {
            "name": name,
            "bytes": n_bytes,
            "tpu_cc": n_tpu_cc,
            "while": n_while,
            "scatter": n_scatter,
            "gather": n_gather,
            "case": n_case,
            "counts": counts,
        }

    # Export each production JIT inside the TPU v6 lite abstract mesh
    # Note: wrap functions that close over CPU `u4` inside a TPU-neutral lambda? Wait: `u4` is a 4-float constant!
    # We replace trainer.u4 temporarily or construct cleanly inside the abstract mesh so constants have no CPU sharding.
    results: list[dict[str, Any]] = []
    with jax.sharding.use_abstract_mesh(mesh):
        # Export critic_mb_step_fn
        e_crit = export.export(trainer._critic_mb_step, platforms=("tpu",))(
            qp_s,
            qopt_s,
            crit_slab_s,
            _s((n_grp_mb,), jnp.int32),
            sf32,
            tv_ring_s,
            si32,
            sbool,
            rk_s,
            si32,
            sf32,
            qp_s,
            sbool,
        )
        r_crit = _audit_mlir("critic_mb_step_fn", e_crit.mlir_module())
        # CRITICAL: EXACTLY 1 Pass-3.5 3x2L backbone_vert_train F+B call site (NOT 2, NOT 3!)
        assert r_crit["counts"]["bvt_s0_fwd"] == 1, f"critic bvt_s0_fwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s1_fwd"] == 1, f"critic bvt_s1_fwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s2_fwd"] == 1, f"critic bvt_s2_fwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s2_bwd"] == 1, f"critic bvt_s2_bwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s1_bwd"] == 1, f"critic bvt_s1_bwd={r_crit['counts']}"
        assert r_crit["counts"]["bvt_s0_bwd"] == 1, f"critic bvt_s0_bwd={r_crit['counts']}"
        assert (
            r_crit["counts"]["edit_chosen_sb_fwd"] == 1
            and r_crit["counts"]["edit_chosen_sb_bwd"] == 1
            and r_crit["counts"]["edit_chosen_fwd"] == 1
            and r_crit["counts"]["edit_chosen_bwd"] == 1
        )
        assert r_crit["scatter"] == 0, (
            f"Unexpected scatter in critic_mb_step_fn: {r_crit['scatter']}"
        )
        results.append(r_crit)

        # Export actor_mb_step_fn
        e_act = export.export(trainer._actor_mb_step, platforms=("tpu",))(
            ap_s,
            aopt_s,
            pkts_all_s,
            _s((n_grp_total, B_micro), jnp.int32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro), jnp.bool_),
            _s((n_grp_total, B_micro), jnp.float32),
            _s((n_grp_total, B_micro, 4, 4), jnp.float32),
            _s((n_grp_total, B_micro), jnp.float32),
            _s((n_grp_total, B_micro), jnp.float32),
            si32,
            sf32,
            sf32,
            sf32,
            sf32,
        )
        r_act = _audit_mlir("actor_mb_step_fn", e_act.mlir_module())
        assert (
            r_act["counts"]["bvt_s0_fwd"] == 1
            and r_act["counts"]["bvt_s2_fwd"] == 1
            and r_act["counts"]["bvt_s2_bwd"] == 1
            and r_act["counts"]["bvt_s0_bwd"] == 1
        )
        assert r_act["counts"]["edit_all_k_fwd"] == 1 and r_act["counts"]["edit_all_k_bwd"] == 1
        assert r_act["scatter"] == 0, f"Unexpected scatter in actor_mb_step_fn: {r_act['scatter']}"
        results.append(r_act)

        # Export sweep_and_gae_compact
        e_sw = export.export(trainer._sweep_and_gae_compact, platforms=("tpu",))(
            aro_s,
            qro_s,
            pkts_all_s,
            _s((n_grp_total, B_micro), jnp.int32),
            _s((n_grp_total, B_micro, 32), jnp.float32),
            _s((n_grp_total, B_micro), jnp.bool_),
            outcomes_s,
            boot_s,
            sbool,
        )
        r_sw = _audit_mlir("sweep_and_gae_compact", e_sw.mlir_module())
        # Exactly 3 Pass-3.5 3x2L rollout calls (actor_ema, privq_ema, boot — NOT 4!)
        assert (
            r_sw["counts"]["rollout_s0"] == 3
            and r_sw["counts"]["rollout_s1"] == 3
            and r_sw["counts"]["rollout_s2"] == 3
        ), f"Expected 3x 3x2L rollout in sweep, got {r_sw['counts']}"
        assert r_sw["counts"]["edit_all_k_fwd"] == 2
        results.append(r_sw)

        # Export rollout_step_league_part_compact
        e_ro = export.export(trainer._rollout_step_league_part_compact, platforms=("tpu",))(
            aro_s, aro_s, part_s, rk_s
        )
        r_ro = _audit_mlir("rollout_step_league_part", e_ro.mlir_module())
        assert r_ro["while"] == 0 and r_ro["scatter"] == 0 and r_ro["case"] == 0, (
            f"Bad rollout IR: {r_ro}"
        )
        assert (
            r_ro["counts"]["rollout_s0"] == 2
            and r_ro["counts"]["rollout_s1"] == 2
            and r_ro["counts"]["rollout_s2"] == 2
            and r_ro["counts"]["edit_all_k_fwd"] == 2
        )
        results.append(r_ro)

        # Export eval_tpu _dual_greedy_step_part
        e_ev = export.export(eval_part_fn, platforms=("tpu",))(
            aro_s,
            aro_s,
            part_s.maj_tok_pad128_u16,
            part_s.maj_events_u32,
            part_s.maj_event_lens,
            part_s.maj_desc_bk,
            part_s.maj_legal_counts,
            part_s.min_tok_pad128_u16,
            part_s.min_events_u32,
            part_s.min_event_lens,
            part_s.min_desc_bk,
            part_s.min_legal_counts,
            part_s.inv_slot,
            part_s.use_minor_u8,
        )
        r_ev = _audit_mlir("_dual_greedy_step_part", e_ev.mlir_module())
        assert r_ev["while"] == 0 and r_ev["scatter"] == 0 and r_ev["case"] == 0, (
            f"Bad eval IR: {r_ev}"
        )
        assert (
            r_ev["counts"]["rollout_s0"] == 2
            and r_ev["counts"]["rollout_s1"] == 2
            and r_ev["counts"]["rollout_s2"] == 2
            and r_ev["counts"]["edit_all_k_fwd"] == 2
        )
        results.append(r_ev)

        # Export fork_grad_fn + fork_actor_step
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
        )
        e_fg = export.export(trainer._fork_grad_fn, platforms=("tpu",))(qp_s, fork_b_s, sf32)
        r_fg = _audit_mlir("fork_grad_fn", e_fg.mlir_module())
        assert (
            r_fg["counts"]["bvt_s0_fwd"] == 1
            and r_fg["counts"]["bvt_s2_fwd"] == 1
            and r_fg["counts"]["edit_chosen_vmem_fwd"] == 2
            and r_fg["counts"]["edit_chosen_vmem_bwd"] == 2
            and r_fg["counts"]["edit_chosen_fwd"] == 2
            and r_fg["counts"]["edit_chosen_bwd"] == 2
        )
        assert r_fg["while"] == 0 and r_fg["scatter"] == 0
        results.append(r_fg)

        e_fa = export.export(trainer._fork_actor_step, platforms=("tpu",))(
            aro_s,
            _s((P, 39, 128), jnp.uint16),
            _s((P, 72), jnp.uint32),
            _s((P,), jnp.int32),
            _s((P, 32, 16), jnp.int8),
            _s((P,), jnp.int32),
        )
        r_fa = _audit_mlir("fork_actor_step", e_fa.mlir_module())
        assert r_fa["while"] == 0 and r_fa["scatter"] == 0 and r_fa["case"] == 0
        assert (
            r_fa["counts"]["rollout_s0"] == 1
            and r_fa["counts"]["rollout_s1"] == 1
            and r_fa["counts"]["rollout_s2"] == 1
            and r_fa["counts"]["edit_all_k_fwd"] == 1
        )
        results.append(r_fa)

    total_kb = sum(r["bytes"] for r in results) / 1024.0
    print("\n[PASS] 7. Offline TPU v6e StableHLO Audit (14m Production Shapes):")
    for r in results:
        c = r["counts"]
        print(
            f"  - {r['name']:26s} | {r['bytes'] / 1024.0:7.1f} KiB | tpu_cc={r['tpu_cc']:2d} | "
            f"while={r['while']} scatter={r['scatter']} gather={r['gather']:2d} case={r['case']} | "
            f"bvt={c['bvt_s0_fwd']}/{c['bvt_s2_bwd']} mega={c['rollout_s0']} "
            f"es_k={c['edit_all_k_fwd']}/{c['edit_all_k_bwd']} es_ch={c['edit_chosen_fwd']}/{c['edit_chosen_bwd']}"
        )
    print(
        f"  TOTAL StableHLO MLIR across all 7 production JITs: {total_kb / 1024.0:.2f} MiB (vs Wave-7 27.1 MiB!)"
    )
