from __future__ import annotations

try:
    from _vr2_tpu_common import (
        _TABLES_DIR,
        MULTI_UTILITY_PROFILES,
        VR2_RIDGE_DIM,
        Hydra3TpuTrainer,
        V72RlConfig,
        _SyntheticVr2Pool,
        _tiny_model_cfg,
        _try_load_native_mext,
        init_model_params,
        jax,
        jnp,
        json,
        make_initial_train_state,
        np,
        reprice_q4_rel_from_rank4,
        reprice_q_rank4_st,
        train_tpu_v72,
    )
except ModuleNotFoundError:
    from tests._vr2_tpu_common import (
        _TABLES_DIR,
        MULTI_UTILITY_PROFILES,
        VR2_RIDGE_DIM,
        Hydra3TpuTrainer,
        V72RlConfig,
        _SyntheticVr2Pool,
        _tiny_model_cfg,
        _try_load_native_mext,
        init_model_params,
        jax,
        jnp,
        json,
        make_initial_train_state,
        np,
        reprice_q4_rel_from_rank4,
        reprice_q_rank4_st,
        train_tpu_v72,
    )


def test_pool_compat_old_and_new_so() -> None:
    """Graceful fallback for old .so when aivat_in_rl=False; fail-fast when aivat_in_rl=True."""

    class _OldPool:
        def __init__(
            self,
            tables_dir: str,
            b: int,
            c: int,
            t: int,
            s: int,
            r: int,
            tc: int,
            *,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
        ) -> None:
            self.kwargs = (tables_dir, b, c, t, s, r, tc, privq_factorization_a, crn_group)

    class _NewPool:
        fork_per_seat_draw_queues = True
        enable_aivat_vr2 = False

        def __init__(
            self,
            tables_dir: str,
            b: int,
            c: int,
            t: int,
            s: int,
            r: int,
            tc: int,
            *,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
            fork_per_seat_draw_queues: bool = True,
            enable_aivat_vr2: bool = False,
        ) -> None:
            self.psq = fork_per_seat_draw_queues
            self.vr2 = enable_aivat_vr2

    p_old = train_tpu_v72.create_mahcu_tpu_pool(
        _OldPool, _TABLES_DIR, 8, 2, 2, 1, 0, 16, enable_aivat_vr2=False
    )
    assert p_old.kwargs[1] == 8

    try:
        train_tpu_v72.create_mahcu_tpu_pool(
            _OldPool, _TABLES_DIR, 8, 2, 2, 1, 0, 16, enable_aivat_vr2=True
        )
        raise AssertionError("Expected RuntimeError for aivat_in_rl=True on old pool class")
    except RuntimeError as exc:
        assert "enable_aivat_vr2" in str(exc)

    p_new = train_tpu_v72.create_mahcu_tpu_pool(
        _NewPool,
        _TABLES_DIR,
        8,
        2,
        2,
        1,
        0,
        16,
        fork_per_seat_draw_queues=False,
        enable_aivat_vr2=True,
    )
    assert p_new.psq is False and p_new.vr2 is True


def test_vr2_disabled_zero_overhead_invariants() -> None:
    """When aivat_in_rl=False, zero VR-2 buffers/JITs/resume keys are created."""
    a_cfg = _tiny_model_cfg(is_priv_qcritic=False)
    q_cfg = _tiny_model_cfg(is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=3,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        aivat_in_rl=False,
    )
    trainer = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=2, auto_warmup_compile=False)
    try:
        assert trainer._vr2_estimator is None
        assert trainer._vr2_apply_and_gram is None
        assert trainer._imag_deal_val_chunk is None
        assert "aivat_G" not in trainer.export_trainer_state()
    finally:
        trainer.close()


def test_vr2_end_to_end_3gen_smoke_and_zero_recompiles() -> None:
    """3-gen CPU smoke test with aivat_in_rl=True, imag_deal_m=2, fork_per_seat_draw_queues=True."""
    a_cfg = _tiny_model_cfg(is_priv_qcritic=False)
    q_cfg = _tiny_model_cfg(is_priv_qcritic=True)
    rl_cfg = V72RlConfig(
        gens=3,
        batch_per_cohort=8,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_replay_passes=0,
        tv_critic_slots=0,
        fork_max_count=0,
        aivat_in_rl=True,
        imag_deal_m=2,
        aivat_ridge=0.002,
        aivat_ema_beta=0.85,
        fork_per_seat_draw_queues=True,
    )
    ap = init_model_params(a_cfg, seed=101)
    qp = init_model_params(q_cfg, seed=102)
    dev = jax.devices()[0]
    state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=303, device=dev)
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=303, auto_warmup_compile=False
    )

    mext = _try_load_native_mext()
    if mext is not None:
        pool = train_tpu_v72.create_mahcu_tpu_pool(
            mext.MahCuTpuPool,
            _TABLES_DIR,
            rl_cfg.batch_per_cohort,
            rl_cfg.num_cohorts,
            2,
            777,
            0,
            16,
            privq_factorization_a=False,
            crn_group=1,
            fork_per_seat_draw_queues=rl_cfg.fork_per_seat_draw_queues,
            enable_aivat_vr2=rl_cfg.aivat_in_rl,
        )
        assert pool.enable_aivat_vr2 is True
        assert pool.fork_per_seat_draw_queues is True
        for c in range(rl_cfg.num_cohorts):
            pool.reset_cohort(c, True)
    else:
        pool = _SyntheticVr2Pool(
            rl_cfg.batch_per_cohort,
            rl_cfg.num_cohorts,
            seed=777,
            fork_per_seat_draw_queues=rl_cfg.fork_per_seat_draw_queues,
            enable_aivat_vr2=rl_cfg.aivat_in_rl,
        )

    def _cache_counts() -> dict[str, int]:
        out: dict[str, int] = {}
        for nm in (
            "_vr2_apply_and_gram",
            "_imag_deal_val_chunk",
            "_sweep_and_gae_full",
            "_actor_mb_step",
            "_critic_mb_step",
        ):
            fn = getattr(trainer, nm, None)
            if fn is not None and hasattr(fn, "_cache_size"):
                out[nm] = int(fn._cache_size())
        return out

    try:
        # Exercise fixed-shape imag_deal_val_chunk directly on real opening deals (2 varying counts)
        if mext is not None and trainer._imag_deal_val_chunk is not None:
            boot_inf = trainer._with_privq_boot_infer(state.privq_ema)
            cb = trainer._imag_chunk_b
            for m_test in (1, 2):
                im = pool.materialize_imag_deals(
                    0,
                    imag_deal_m=m_test,
                    seed=99 + m_test,
                    include_real=True,
                    only_kyoku_done=False,
                )
                assert int(im["n_imag"]) > 0
                take = min(cb, int(im["n_imag"]))
                pb_tok, pb_priv, pb_ev, pb_el, pb_seat = trainer._get_imag_pad_bufs()
                pb_tok[:take] = im["tok_pub_pad128_u16"][:take]
                pb_tok[take:] = 0
                pb_priv[:take] = im["priv_extra_u16"][:take]
                pb_priv[take:] = 0
                pb_ev[:take] = im["events_u32"][:take]
                pb_ev[take:] = 0
                pb_el[:take] = np.asarray(im["event_lens"][:take], dtype=np.int32)
                pb_el[take:] = 0
                pb_seat[:take] = np.asarray(im["seat_ids"][:take], dtype=np.int32)
                pb_seat[take:] = 0
                v_out = np.asarray(
                    trainer._imag_deal_val_chunk(
                        boot_inf,
                        jnp.asarray(pb_tok),
                        jnp.asarray(pb_priv),
                        jnp.asarray(pb_ev),
                        jnp.asarray(pb_el),
                        jnp.asarray(pb_seat),
                    ),
                    dtype=np.float32,
                )
                assert v_out.shape == (cb, 4) and bool(np.all(np.isfinite(v_out[:take])))

        caches_after_gen2: dict[str, int] = {}
        last_m: dict[str, float] = {}
        for gen in (1, 2, 3):
            state, m = trainer.run_generation(state, pool, gen=gen)
            last_m = m
            assert m["nonfinite"] == 0.0
            assert np.isfinite(m["actor/loss_total"])
            assert np.isfinite(m["critic/loss_critic"])
            assert np.isfinite(m["aivat_w_l2"]) and m["aivat_w_l2"] > 0.0
            assert m["aivat_n_imag_kyoku"] >= 0.0
            assert np.isfinite(m["aivat_ch20_std"]) and m["aivat_ch20_std"] >= 0.0
            assert np.isfinite(m["aivat_vr_factor"]) and m["aivat_vr_factor"] > 0.0
            assert np.isfinite(m["aivat_ms"]) and m["aivat_ms"] >= 0.0
            assert m["aivat_active_ch"] > 0.0
            if gen == 2:
                caches_after_gen2 = _cache_counts()
            elif gen == 3:
                caches_after_gen3 = _cache_counts()
                assert caches_after_gen3 == caches_after_gen2, (
                    "Unexpected XLA recompile between gen 2 and gen 3: "
                    f"{caches_after_gen2} -> {caches_after_gen3}"
                )

        assert last_m["aivat_w_l2"] > 0.0

        # Resume-bundle persistence exact round-trip check
        exported = json.loads(json.dumps(trainer.export_trainer_state()))
        for key in ("aivat_G", "aivat_b", "aivat_w", "aivat_n"):
            assert key in exported
        assert len(exported["aivat_G"]) == VR2_RIDGE_DIM
        assert len(exported["aivat_G"][0]) == VR2_RIDGE_DIM
        assert len(exported["aivat_b"]) == VR2_RIDGE_DIM
        assert len(exported["aivat_w"]) == VR2_RIDGE_DIM

        trainer2 = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=2, device=dev, seed=303, auto_warmup_compile=False
        )
        try:
            trainer2.restore_trainer_state(exported)
            assert trainer._vr2_estimator is not None and trainer2._vr2_estimator is not None
            np.testing.assert_allclose(
                trainer2._vr2_estimator.G, trainer._vr2_estimator.G, rtol=0.0, atol=0.0
            )
            np.testing.assert_allclose(
                trainer2._vr2_estimator.b, trainer._vr2_estimator.b, rtol=0.0, atol=0.0
            )
            np.testing.assert_allclose(
                trainer2._vr2_estimator.w_lag, trainer._vr2_estimator.w_lag, rtol=0.0, atol=0.0
            )
            assert trainer2._vr2_estimator.n == trainer._vr2_estimator.n
        finally:
            trainer2.close()
    finally:
        trainer.close()


def test_reprice_q_rank4_and_q4_rel_multi_utility_parity() -> None:
    """Verify per-sample 2D/3D `reprice_q_rank4_st` and per-relative-seat `reprice_q4_rel_from_rank4`."""
    rng = np.random.default_rng(202612)
    B, K_act = 8, 6
    profs = np.asarray(list(MULTI_UTILITY_PROFILES.values()), dtype=np.float32)  # [4, 4]
    u4_b4 = profs[np.arange(B) % len(profs)]  # [B, 4]
    q_b4 = rng.normal(0.0, 1.5, size=(B, 4)).astype(np.float32)
    # Force sample 0 saturated at top vertex and sample 1 saturated at bottom vertex to test per-sample clamp
    q_b4[0] = np.array([20.0, -20.0, -20.0, -20.0], dtype=np.float32)
    q_b4[1] = np.array([-20.0, -20.0, -20.0, 20.0], dtype=np.float32)
    dq_b = np.array([-1.0, 1.0, 0.5, -0.5, 0.3, -0.7, 0.2, -0.4], dtype=np.float32)

    q_b4_j = jnp.asarray(q_b4)
    u4_b4_j = jnp.asarray(u4_b4)
    dq_b_j = jnp.asarray(dq_b)

    out_2d = reprice_q_rank4_st(q_b4_j, u4_b4_j, eta=0.25)
    g_2d = jax.grad(lambda q: jnp.sum(reprice_q_rank4_st(q, u4_b4_j, eta=0.25) * dq_b_j))(q_b4_j)
    for i in range(B):
        u_i = u4_b4_j[i]
        dq_i = dq_b_j[i]
        ref_v = reprice_q_rank4_st(q_b4_j[i], u_i, eta=0.25)
        ref_g = jax.grad(lambda q, _u=u_i, _d=dq_i: reprice_q_rank4_st(q, _u, eta=0.25) * _d)(
            q_b4_j[i]
        )
        np.testing.assert_allclose(np.asarray(out_2d[i]), np.asarray(ref_v), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(g_2d[i]), np.asarray(ref_g), rtol=0.0, atol=1e-6)

    # 3D [B, K_act, 4] repriced with [B, 4] broadcast
    q_bk4 = jnp.asarray(rng.normal(0.0, 1.2, size=(B, K_act, 4)).astype(np.float32))
    dq_bk = jnp.asarray(rng.normal(0.0, 1.0, size=(B, K_act)).astype(np.float32))
    out_3d = reprice_q_rank4_st(q_bk4, u4_b4_j, eta=0.25)
    g_3d = jax.grad(lambda q: jnp.sum(reprice_q_rank4_st(q, u4_b4_j, eta=0.25) * dq_bk))(q_bk4)
    for i in range(B):
        u_i = u4_b4_j[i]
        dq_k_i = dq_bk[i]
        ref_v3 = reprice_q_rank4_st(q_bk4[i], u_i, eta=0.25)
        ref_g3 = jax.grad(
            lambda q, _u=u_i, _d=dq_k_i: jnp.sum(reprice_q_rank4_st(q, _u, eta=0.25) * _d)
        )(q_bk4[i])
        np.testing.assert_allclose(np.asarray(out_3d[i]), np.asarray(ref_v3), rtol=0.0, atol=1e-6)
        np.testing.assert_allclose(np.asarray(g_3d[i]), np.asarray(ref_g3), rtol=0.0, atol=1e-6)

    # reprice_q4_rel_from_rank4 with per-relative-seat u4 [B, 4_rel, 4_rank] on both [B, 4] and [B, K_act, 4]
    u4_rel4 = jnp.asarray(
        np.stack([profs[(np.arange(B) + r) % len(profs)] for r in range(4)], axis=1)
    )  # [B, 4_rel, 4_rank]
    q_opp_b34 = jnp.asarray(rng.normal(0.0, 1.0, size=(B, 3, 4)).astype(np.float32))
    q4_b = reprice_q4_rel_from_rank4(q_b4_j, q_opp_b34, u4_rel4)
    q4_b_flat = reprice_q4_rel_from_rank4(q_b4_j, q_opp_b34.reshape(B, 12), u4_rel4)
    np.testing.assert_allclose(np.asarray(q4_b), np.asarray(q4_b_flat), rtol=0.0, atol=1e-6)
    p0 = jax.nn.softmax(q_b4_j, axis=-1)
    p_opp = jax.nn.softmax(q_opp_b34, axis=-1)
    np.testing.assert_allclose(
        np.asarray(q4_b[:, 0]),
        np.asarray(jnp.sum(p0 * u4_rel4[:, 0, :], axis=-1)),
        rtol=0.0,
        atol=1e-6,
    )
    for r in range(1, 4):
        np.testing.assert_allclose(
            np.asarray(q4_b[:, r]),
            np.asarray(jnp.sum(p_opp[:, r - 1, :] * u4_rel4[:, r, :], axis=-1)),
            rtol=0.0,
            atol=1e-6,
        )

    q_opp_bk34 = jnp.asarray(rng.normal(0.0, 1.0, size=(B, K_act, 3, 4)).astype(np.float32))
    vmask = jnp.asarray(np.arange(K_act)[None, :] < (np.arange(B) % K_act + 1)[:, None])
    q4_bk = reprice_q4_rel_from_rank4(q_bk4, q_opp_bk34, u4_rel4, valid_mask=vmask)
    for i in range(B):
        for k in range(K_act):
            if bool(vmask[i, k]):
                ref_r0 = jnp.sum(jax.nn.softmax(q_bk4[i, k]) * u4_rel4[i, 0])
                np.testing.assert_allclose(
                    float(q4_bk[i, k, 0]), float(ref_r0), rtol=0.0, atol=1e-6
                )
                for r in range(1, 4):
                    ref_rr = jnp.sum(jax.nn.softmax(q_opp_bk34[i, k, r - 1]) * u4_rel4[i, r])
                    np.testing.assert_allclose(
                        float(q4_bk[i, k, r]), float(ref_rr), rtol=0.0, atol=1e-6
                    )
            else:
                np.testing.assert_allclose(
                    np.asarray(q4_bk[i, k]), np.zeros((4,), dtype=np.float32), rtol=0.0, atol=0.0
                )
