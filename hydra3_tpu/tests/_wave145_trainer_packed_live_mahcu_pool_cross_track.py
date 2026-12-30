from __future__ import annotations

try:
    from _wave145_trainer_packed_common import (
        WIRE_VERSION_V72,
        Any,
        Hydra3TpuTrainer,
        Path,
        V72RlConfig,
        _assert_raises,
        _make_tiny_model_cfgs,
        create_mahcu_tpu_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        sys,
        unpack_tok_pub_packed_jax,
    )
except ModuleNotFoundError:
    from tests._wave145_trainer_packed_common import (
        WIRE_VERSION_V72,
        Any,
        Hydra3TpuTrainer,
        Path,
        V72RlConfig,
        _assert_raises,
        _make_tiny_model_cfgs,
        create_mahcu_tpu_pool,
        init_model_params,
        jax,
        jnp,
        make_initial_train_state,
        np,
        sys,
        unpack_tok_pub_packed_jax,
    )


def test_live_mahcu_tpu_pool_cross_track_parity() -> None:
    """Live `_mahcu_tpu_ext.MahCuTpuPool` Pure-V E2E packed vs unpacked 0-ULP parity + mismatch guards."""
    repo_root = Path(__file__).resolve().parents[2]
    build_tpu = repo_root / "build" / "hydra3-tpu"
    if build_tpu.is_dir() and str(build_tpu) not in sys.path:
        sys.path.insert(0, str(build_tpu))
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        print("[SKIP] _mahcu_tpu_ext not available in this Python environment")
        return

    tables_dir = repo_root / "mahcu" / "assets"
    if not tables_dir.is_dir():
        print(f"[SKIP] tables_dir missing: {tables_dir}")
        return

    bc = 64
    n_cohorts = 1
    horizon = 4
    pack_steps = 2
    b_micro = pack_steps * bc  # 128
    actor_cfg, privq_cfg = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V72)

    base_kw: dict[str, Any] = {
        "gens": 4,
        "batch_per_cohort": bc,
        "num_cohorts": n_cohorts,
        "horizon": horizon,
        "ppo_epochs": 1,
        "num_minibatches": 1,
        "use_muon": False,
        "opt_mode": "adamw",
        "use_q_boost": False,
        "alpha_q_start": 0.0,
        "alpha_q_end": 0.0,
        "b1_weight": 0.0,
        "b2_weight": 0.0,
        "kl_ema_beta": 0.01,
        "q_rk4_weight": 0.0,
        "q_mse_weight": 0.0,
        "rank4_weight": 1.0,
        "hlgauss_weight": 0.15,
        "tv_critic_slots": 4,
        "tv_critic_cap": 256,
        "tv_batch_size": b_micro,
        "tv_min_fill": b_micro,
        "tv_critic_weight": 0.25,
        "tv_critic_passes": 1,
        "tv_c_train": 1.0,
        "tv_p_calib": 1.0,
        "tv_uniform_train": False,
        "critic_rollout_weight": 1.0,
    }
    rl_unp = V72RlConfig(**base_kw, packed_tok_pub=False)
    rl_pk = V72RlConfig(**base_kw, packed_tok_pub=True)

    pool_unp = create_mahcu_tpu_pool(
        mext.MahCuTpuPool, str(tables_dir), bc, n_cohorts, 2, 14501, 0, 16, packed_tok_pub=False
    )
    pool_pk = create_mahcu_tpu_pool(
        mext.MahCuTpuPool, str(tables_dir), bc, n_cohorts, 2, 14501, 0, 16, packed_tok_pub=True
    )
    pool_unp.reset_cohort(0, True)
    pool_pk.reset_cohort(0, True)

    ap = init_model_params(actor_cfg, seed=101)
    qp = init_model_params(privq_cfg, seed=202)
    st_unp = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=303, use_muon=False, opt_mode="adamw"
    )
    st_pk = make_initial_train_state(
        ap, qp, actor_cfg, privq_cfg, seed=303, use_muon=False, opt_mode="adamw"
    )

    tr_unp = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_unp, pack_steps=pack_steps, auto_warmup_compile=False
    )
    tr_pk = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, rl_pk, pack_steps=pack_steps, auto_warmup_compile=False
    )
    try:
        # Match CPU bridge state so identical select_capture_indices RNG yields identical TV rings.
        assert tr_unp._tv_ring is not None and tr_pk._tv_ring is not None
        tr_unp._tv_ring.unbind()

        # Both mismatch directions MUST raise ValueError immediately before touching buffers!
        _assert_raises(
            ValueError,
            "packed_tok_pub mismatch",
            lambda: tr_pk.run_generation(st_pk, pool_unp, gen=1),
        )
        _assert_raises(
            ValueError,
            "packed_tok_pub mismatch",
            lambda: tr_unp.run_generation(st_unp, pool_pk, gen=1),
        )

        # Gen 1: live Pure-V pipelined + lean raw1_selfplay rollout & actor/critic update parity.
        st_unp, _ = tr_unp.run_generation(st_unp, pool_unp, gen=1)
        st_pk, _ = tr_pk.run_generation(st_pk, pool_pk, gen=1)
        assert tr_pk._last_gen_used_pipelined_sweep is True
        assert tr_pk._last_gen_used_lean_raw1 is True

        max_a1 = max(
            float(jnp.max(jnp.abs(st_unp.actor[k] - st_pk.actor[k]))) for k in st_unp.actor
        )
        max_q1 = max(
            float(jnp.max(jnp.abs(st_unp.privq[k] - st_pk.privq[k]))) for k in st_unp.privq
        )
        assert max_a1 == 0.0, f"Gen 1 actor mismatch: {max_a1}"
        assert max_q1 == 0.0, f"Gen 1 privq mismatch: {max_q1}"

        # Deterministically commit captured TV snapshots on both rings to trigger live TV delta sync,
        # unified TV critic_mb_step, and tv_unif_eval on Gen 2!
        td_all = np.ones((bc,), dtype=np.bool_)
        rk4_all = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (bc, 1))
        n_c_u = tr_unp._tv_ring.commit_terminals(0, td_all, rk4_all)
        n_c_p = tr_pk._tv_ring.commit_terminals(0, td_all, rk4_all)
        assert n_c_u == n_c_p and tr_pk._tv_ring.v_fill >= b_micro

        vf = tr_pk._tv_ring.v_fill
        assert tr_pk._tv_ring.v_tok_tile is not None and tr_pk._tv_ring.v_tok_meta is not None
        v_unp_bf16 = jax.lax.bitcast_convert_type(
            jnp.asarray(tr_unp._tv_ring.v_tok_pub[:vf]), jnp.bfloat16
        )
        v_pk_bf16 = unpack_tok_pub_packed_jax(
            jnp.asarray(tr_pk._tv_ring.v_tok_tile[:vf]),
            jnp.asarray(tr_pk._tv_ring.v_tok_meta[:vf]),
        )
        v_ring_diff = float(
            jnp.max(jnp.abs(v_unp_bf16.astype(jnp.float32) - v_pk_bf16.astype(jnp.float32)))
        )
        assert v_ring_diff == 0.0, f"TV v_ring unpack diff: {v_ring_diff}"

        # Gen 2: exercises TV sync_verified_to_device + unified TV inside critic_mb_step!
        st_unp, _ = tr_unp.run_generation(st_unp, pool_unp, gen=2)
        st_pk, _ = tr_pk.run_generation(st_pk, pool_pk, gen=2)
        max_a2 = max(
            float(jnp.max(jnp.abs(st_unp.actor[k] - st_pk.actor[k]))) for k in st_unp.actor
        )
        max_q2 = max(
            float(jnp.max(jnp.abs(st_unp.privq[k] - st_pk.privq[k]))) for k in st_unp.privq
        )
        assert max_a2 == 0.0, f"Gen 2 (with TV) actor mismatch: {max_a2}"
        assert max_q2 == 0.0, f"Gen 2 (with TV) privq mismatch: {max_q2}"

        # Verify delta sync + tv_unif_eval exact parity on live committed held-out TV entries.
        tr_unp._tv_ring.commit_terminals(0, td_all, rk4_all)
        tr_pk._tv_ring.commit_terminals(0, td_all, rk4_all)
        assert tr_pk._tv_ring.u_fill > 0 and tr_pk._tv_ring.u_fill == tr_unp._tv_ring.u_fill
        dev = jax.devices()[0]
        tr_pk._tv_ring.sync_verified_to_device(dev)
        assert tr_pk._tv_ring._sync_delta_chunks >= 1
        ub_u = tr_unp._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ub_p = tr_pk._tv_ring.sample_uniform_eval_batch_split(8, dev)
        ev_u = tr_unp._tv_unif_eval(st_unp.privq_ema, *ub_u)
        ev_p = tr_pk._tv_unif_eval(st_pk.privq_ema, (ub_p[0], ub_p[1]), *ub_p[2:])
        assert float(jnp.abs(ev_u["tv_v_rk4_ce"] - ev_p["tv_v_rk4_ce"])) == 0.0
    finally:
        tr_unp.close()
        tr_pk.close()
