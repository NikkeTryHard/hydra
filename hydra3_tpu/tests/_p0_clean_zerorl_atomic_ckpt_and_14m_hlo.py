from __future__ import annotations

try:
    from _p0_clean_zerorl_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        Path,
        StepOutcome,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        compute_canary_logit_hash,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_opt_state_safetensors,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        payoff_vector,
        save_opt_state_safetensors,
        save_safetensors_params,
        tempfile,
        time,
    )
except ModuleNotFoundError:
    from tests._p0_clean_zerorl_common import (
        PUBLIC_WIRE_WIDTH,
        Hydra3TpuTrainer,
        Path,
        StepOutcome,
        TerminalVerifiedRing,
        V72ModelConfig,
        V72RlConfig,
        compute_canary_logit_hash,
        init_model_params,
        init_opt_state,
        jax,
        jnp,
        load_opt_state_safetensors,
        load_safetensors_metadata,
        load_safetensors_params,
        np,
        payoff_vector,
        save_opt_state_safetensors,
        save_safetensors_params,
        tempfile,
        time,
    )


def test_8_atomic_safetensors_opt_state_tv_roundtrip() -> None:
    t0 = time.perf_counter()
    a_cfg = V72ModelConfig.from_preset("fast12m", is_priv_qcritic=False)
    ap = init_model_params(a_cfg, seed=91)
    canary = compute_canary_logit_hash(ap, a_cfg)
    assert len(canary) == 16

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_m = td_p / "actor.ema.safetensors"
        meta_in = {
            "git_sha": "deadbeef",
            "arch": "fast12m",
            "is_ema": "true",
            "b1_norm_unseen": "true",
            "canary_logit_hash": canary,
        }
        save_safetensors_params(p_m, ap, metadata=meta_in)
        assert not list(td_p.glob("*.tmp.*")), "Atomic save left stray .tmp file!"
        meta_out = load_safetensors_metadata(p_m)
        for k, v in meta_in.items():
            assert meta_out.get(k) == v, f"Metadata mismatch for {k}: {meta_out.get(k)}"
        ap_rt = load_safetensors_params(p_m, a_cfg, strict=True)
        assert compute_canary_logit_hash(ap_rt, a_cfg) == canary

        # Round-trip opt_state for BOTH use_muon=True and use_muon=False!
        for um in (True, False):
            opt0 = init_opt_state(ap, a_cfg, use_muon=um)
            opt0 = opt0._replace(step=jnp.int32(42))
            p_o = td_p / f"opt_{um}.safetensors"
            save_opt_state_safetensors(p_o, opt0, metadata={"use_muon": str(um)})
            opt1 = load_opt_state_safetensors(p_o, ap, a_cfg, use_muon=um)
            assert int(opt1.step) == 42
            assert set(opt1.muon_m) == set(opt0.muon_m)
            assert set(opt1.adam_m) == set(opt0.adam_m)

        # Round-trip TV ring state
        u4 = np.asarray(payoff_vector("arena"), dtype=np.float32)
        r0 = TerminalVerifiedRing(
            1, 8, u4, capacity=32, unif_eval_cap=32, seed=92, p_calib=1.0, c_tv=1.0
        )
        r0.capture_step(
            0,
            np.zeros((8, 39, PUBLIC_WIRE_WIDTH), np.uint16),
            np.zeros((8, 39, 16), np.uint16),
            np.zeros((8, 72), np.uint32),
            np.ones((8,), np.int32),
            np.zeros((8, 16), np.int8),
            np.zeros((8,), np.int32),
            np.full((8,), 4, np.int32),
            np.zeros((8,), np.uint8),
            np.zeros((8,), np.uint8),
        )
        r0.commit_terminals(
            0, np.ones((8,), dtype=np.bool_), np.tile(np.array([0, 1, 2, 3], np.int32), (8, 1))
        )
        tv_npz = td_p / "tv_ring_state.npz"
        r0.save_state_npz(tv_npz)
        r1 = TerminalVerifiedRing(
            1, 8, u4, capacity=32, unif_eval_cap=32, seed=92, p_calib=1.0, c_tv=1.0
        )
        r1.load_state_npz(tv_npz)
        assert (
            r1.v_fill == r0.v_fill
            and r1.u_fill == r0.u_fill
            and r1.verified_total == r0.verified_total
        )
    print(
        f"[PASS] 8. Atomic safetensors + __metadata__ + canary={canary} + opt_state + tv_ring round-trip [{time.perf_counter() - t0:.2f}s]"
    )


def test_9_offline_tpu_v6e_14m_tier2_hlo_hygiene() -> None:
    t0 = time.perf_counter()
    from hydra3_tpu.kernels.dispatch import make_kernel_ops
    from hydra3_tpu.trainer import BootRawPacket, PackedRolloutGroup
    from jax import export as jax_export
    from jax._src import mesh as jax_mesh

    a_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    q_cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=True)
    tr_ops, ro_ops = make_kernel_ops("tier2")

    def _s(shape, dtype):
        return jax.ShapeDtypeStruct(shape, jnp.dtype(dtype))

    def _ts(tree):
        return jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), tree)

    ap = init_model_params(a_cfg, seed=101)
    qp = init_model_params(q_cfg, seed=102)
    s_i32 = _s((), jnp.int32)
    s_f32 = _s((), jnp.float32)
    s_bool = _s((), jnp.bool_)
    B_m = 2048
    n_grp = 32  # 2 cohorts * 64 horizon / 4 pack_steps

    pkts_sds = PackedRolloutGroup(
        tok_pub_bf16=_s((n_grp, B_m, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
        priv_extra_bf16=_s((n_grp, B_m, 39, 16), jnp.bfloat16),
        events_u32=_s((n_grp, B_m, 72), jnp.uint32),
        event_lens=_s((n_grp, B_m), jnp.int32),
        desc_bk=_s((n_grp, B_m, 32, 16), jnp.int8),
        legal_counts=_s((n_grp, B_m), jnp.int32),
        b1_cd1_u8=_s((n_grp, B_m, 4, 37), jnp.uint8),
        b2_wait_u32=_s((n_grp, B_m, 3, 2), jnp.uint32),
        b2_danger_u32=_s((n_grp, B_m, 3, 2), jnp.uint32),
        actor_seat=_s((n_grp, B_m), jnp.int32),
    )
    ch_sds = _s((n_grp, B_m), jnp.int32)
    old_sds = _s((n_grp, B_m, 32), jnp.float32)
    hero_sds = _s((n_grp, B_m), jnp.bool_)

    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    mega = ro_ops["rollout_mega_6l"]
    a_sw = jax.eval_shape(lambda p: mega.pack_weights(p, a_cfg), ap)
    q_sw = jax.eval_shape(lambda p: mega.pack_weights(p, q_cfg), qp)

    for opt_mode, use_muon in (("pion", True), ("adamw", False)):
        rl_c = V72RlConfig(
            gens=2560,
            batch_per_cohort=512,
            num_cohorts=2,
            horizon=64,
            ppo_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=use_muon,
            opt_mode=opt_mode,
            muon_bf16_ns=False,
            kl_ema_forward=True,
            crn_group=4,
        )
        tr = Hydra3TpuTrainer(
            a_cfg,
            q_cfg,
            rl_c,
            pack_steps=4,
            kernel_ops=tr_ops,
            rollout_kernel_ops=ro_ops,
            auto_warmup_compile=False,
        )
        opt_a = init_opt_state(ap, a_cfg, use_muon=use_muon)
        with jax.sharding.use_abstract_mesh(mesh):
            exp = jax_export.export(tr._actor_mb_step, platforms=("tpu",))(
                _ts(ap),
                _ts(opt_a),
                pkts_sds,
                ch_sds,
                old_sds,
                old_sds,
                old_sds,
                hero_sds,
                _s((n_grp, B_m), jnp.float32),
                _s((n_grp, B_m, 4, 4), jnp.float32),
                _s((n_grp, B_m), jnp.float32),
                _s((n_grp, B_m), jnp.float32),
                s_i32,
                s_f32,
                s_f32,
                s_f32,
                s_f32,
            )
            hlo = exp.mlir_module()
        assert '"stablehlo.scatter"' not in hlo, (
            f"{opt_mode} actor_mb_step emitted stablehlo.scatter!"
        )
        assert "stablehlo.case" not in hlo, f"{opt_mode} actor_mb_step emitted stablehlo.case!"

        if opt_mode == "pion":
            boot_s = BootRawPacket(
                tok_pub_pad128_u16=_s((512, 39, 128), jnp.uint16),
                priv_extra_u16=_s((512, 39, 16), jnp.uint16),
                events_u32=_s((512, 72), jnp.uint32),
                event_lens=_s((512,), jnp.int32),
                actor_seat=_s((512,), jnp.int32),
            )
            out_s = StepOutcome(
                term_done=_s((128, 512), jnp.bool_),
                kyoku_done=_s((128, 512), jnp.bool_),
                term_rank4=_s((128, 512, 4), jnp.int32),
                ds4_pts=_s((128, 512, 4), jnp.float32),
                crn_key=_s((128, 512), jnp.int32),
            )
            ap_ro_s = {**_ts(ap), "_stacked_rollout_w": _ts(a_sw)}
            qp_ro_s = {**_ts(qp), "_stacked_rollout_w": _ts(q_sw)}
            with jax.sharding.use_abstract_mesh(mesh):
                exp_sw = jax_export.export(tr._sweep_and_gae_full, platforms=("tpu",))(
                    ap_ro_s,
                    qp_ro_s,
                    pkts_sds,
                    ch_sds,
                    old_sds,
                    hero_sds,
                    out_s,
                    (boot_s, boot_s),
                    s_bool,
                )
                sw_hlo = exp_sw.mlir_module()
            assert "2048x39x384" not in sw_hlo, "sweep_and_gae materialized [2048,39,384]!"
            assert '"stablehlo.scatter"' not in sw_hlo, "sweep_and_gae emitted stablehlo.scatter!"
            assert "stablehlo.case" not in sw_hlo, "sweep_and_gae emitted stablehlo.case!"

            # Also verify PrivQ critic_mb_step at [39, 128] + [39, 16] = [39, 144] lowers with 0 scatter & 0 [2048,39,384]
            from hydra3_tpu.tpu_buffers import CriticReplayGroup

            opt_q = init_opt_state(qp, q_cfg, use_muon=True)
            c_slab_s = CriticReplayGroup(
                tok_pub_bf16=_s((n_grp, B_m, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16),
                priv_extra_bf16=_s((n_grp, B_m, 39, 16), jnp.bfloat16),
                events_u32=_s((n_grp, B_m, 72), jnp.uint32),
                event_lens=_s((n_grp, B_m), jnp.int32),
                chosen_desc_i8=_s((n_grp, B_m, 16), jnp.int8),
                returns=_s((n_grp, B_m), jnp.float32),
                rank4_soft_tgt=_s((n_grp, B_m, 4, 4), jnp.float32),
                hlgauss_tgt=_s((n_grp, B_m), jnp.float32),
                hlgauss_mask=_s((n_grp, B_m), jnp.float32),
            )
            rk_s = jax.eval_shape(jax.random.key, 0)
            with jax.sharding.use_abstract_mesh(mesh):
                exp_c = jax_export.export(tr._critic_mb_step, platforms=("tpu",))(
                    _ts(qp),
                    _ts(opt_q),
                    c_slab_s,
                    _s((n_grp,), jnp.int32),
                    s_f32,
                    None,
                    s_i32,
                    s_bool,
                    rk_s,
                    s_i32,
                    s_f32,
                    None,
                    s_bool,
                )
                c_hlo = exp_c.mlir_module()
            assert "2048x39x384" not in c_hlo, "critic_mb_step materialized [2048,39,384]!"
            assert '"stablehlo.scatter"' not in c_hlo, "critic_mb_step emitted stablehlo.scatter!"
            assert "stablehlo.case" not in c_hlo, "critic_mb_step emitted stablehlo.case!"

    print(
        f"[PASS] 9. Offline TPU v6e 14m tier2 StableHLO hygiene ([39,128]/[39,144], pion + adamw + critic + crn_group=4): 0 [2048,39,384], 0 scatter [{time.perf_counter() - t0:.2f}s]"
    )
