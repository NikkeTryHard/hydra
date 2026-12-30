from __future__ import annotations

from hydra3_tpu.tpu_buffers import tpu_tok16_bf16_format

from ._h3_w144c_common import (
    Any,
    Hydra3TpuTrainer,
    TerminalVerifiedRing,
    V72RlConfig,
    _FastSerialWorker,
    crit_slab_out_shardings,
    init_model_params,
    make_initial_train_state,
    np,
    time,
)
from ._wave144c_trainer_async_tv_worker_and_raw1_slices import (
    _env_override,
    _FinalTickTerminalPoolProxy,
    _make_pool,
    _max_tree_abs_diff,
    _reset_trainer_gen_state,
    _tiny_cfgs,
)


def test_3_pipe_k_and_league_post_rollout_compacted_actor_ema() -> None:
    """Verify `_resolve_pipe_k` matrix + league deferred compacted `actor_ema` routing & parity."""

    class _DummyCfg:
        def __init__(self, Bc: int, T: int) -> None:
            self.batch_per_cohort = Bc
            self.horizon = T

    class _DummyTrainer:
        _resolve_pipe_k = Hydra3TpuTrainer._resolve_pipe_k
        _should_defer_actor_ema_compact = Hydra3TpuTrainer._should_defer_actor_ema_compact

        def __init__(
            self,
            Bc: int,
            T: int,
            K: int,
            *,
            eff_opp_frac: float = 0.0,
            can_compact_ema: bool = True,
        ) -> None:
            self.rl_cfg = _DummyCfg(Bc, T)
            self.pack_steps = K
            self._league_eff_opp_frac = eff_opp_frac
            self._can_compact_ema = can_compact_ema

    dt256 = _DummyTrainer(256, 512, 8)
    dt128 = _DummyTrainer(128, 1024, 16)
    dt64 = _DummyTrainer(64, 16, 4)

    with _env_override(HYDRA3_PIPE_K=None):
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 8
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="raw1_selfplay") == 8
        assert dt256._resolve_pipe_k(can_pipeline=False, pipe_mode="flat_split_bf16") == 8
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="raw_step_group") == 8
        assert dt128._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 16

    with _env_override(HYDRA3_PIPE_K="2"):
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 2
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="raw1_selfplay") == 2
        assert dt128._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 2

    with _env_override(HYDRA3_PIPE_K="4"):
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 4
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="raw1_selfplay") == 4

    with _env_override(HYDRA3_PIPE_K="8"):
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 8

    # Clamping above B_pipe=2048 ceiling (`16 * 256 = 4096 -> clamped to 8`)
    with _env_override(HYDRA3_PIPE_K="16"):
        assert dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 8

    # Non-divisor of T steps down cleanly (`T=16, req=6 -> 4`)
    with _env_override(HYDRA3_PIPE_K="6"):
        assert dt64._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16") == 4

    for bad_k in ("0", "not_an_int"):
        with _env_override(HYDRA3_PIPE_K=bad_k):
            got_err = False
            try:
                dt256._resolve_pipe_k(can_pipeline=True, pipe_mode="flat_split_bf16")
            except ValueError as exc:
                assert "HYDRA3_PIPE_K" in str(exc)
                got_err = True
            assert got_err, f"expected ValueError for HYDRA3_PIPE_K={bad_k!r}"

    # Gating matrix for `_should_defer_actor_ema_compact`
    dt_low = _DummyTrainer(256, 512, 8, eff_opp_frac=0.10, can_compact_ema=True)
    dt_lg = _DummyTrainer(256, 512, 8, eff_opp_frac=0.375, can_compact_ema=True)
    with _env_override(HYDRA3_DEFER_LEAGUE_ACTOR_EMA=None):
        assert not dt_low._should_defer_actor_ema_compact(use_league=True, need_actor_ema=True)
        assert not dt_lg._should_defer_actor_ema_compact(use_league=False, need_actor_ema=True)
        assert not dt_lg._should_defer_actor_ema_compact(use_league=True, need_actor_ema=False)
        assert dt_lg._should_defer_actor_ema_compact(use_league=True, need_actor_ema=True)
    with _env_override(HYDRA3_DEFER_LEAGUE_ACTOR_EMA="0"):
        assert not dt_lg._should_defer_actor_ema_compact(use_league=True, need_actor_ema=True)

    # End-to-end League `eff_opp_frac=0.375` parity across rollout vs deferred compact vs K_pipe=8 vs overflow
    # Use `n_grp_total=16` (`K=2, T=16`) so `_compute_ema_compact_groups(16, 0.375) == 12`
    # cleanly exercises the compacted bucket (`post_actor_ema_groups=12`) without small-N variance
    # overflow, while `force_overflow=True` (`1`) explicitly tests the `-1` full-scan fallback.
    C, Bc, T, K = 2, 64, 16, 2
    a_cfg, q_cfg = _tiny_cfgs(wire_version=8)
    rl_cfg = V72RlConfig(
        num_cohorts=C,
        batch_per_cohort=Bc,
        horizon=T,
        ppo_epochs=1,
        num_minibatches=2,
        critic_epochs=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        frozen_league_frac=0.375,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.02,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        adaptive_dr_cstar=False,
        tv_critic_slots=0,
        fork_max_count=0,
        aivat_in_rl=False,
        crn_group=4,
        use_q_boost=False,
    )
    actor_p = init_model_params(a_cfg, seed=31)
    opp_p = init_model_params(a_cfg, seed=32)
    privq_p = init_model_params(q_cfg, seed=33)

    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=19, auto_warmup_compile=False)
    orig_compact_groups = tr._ema_compact_groups

    def _run_league(
        *,
        defer_env: str,
        pipe_k_env: str | None,
        force_overflow: bool = False,
    ) -> tuple[Any, dict[str, float], bool, bool, int]:
        _reset_trainer_gen_state(tr, C)
        tr._ema_compact_groups = 1 if force_overflow else orig_compact_groups
        with _env_override(
            HYDRA3_DEFER_LEAGUE_ACTOR_EMA=defer_env,
            HYDRA3_PIPE_K=pipe_k_env,
        ):
            st = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=19)
            pool = _make_pool(C, Bc, seed=808, wire_version=8)
            st_out, metrics = tr.run_generation(st, pool, gen=1, league_pool=[opp_p])
            return (
                st_out,
                metrics,
                tr._last_gen_used_pipelined_sweep,
                tr._last_gen_deferred_league_actor_ema,
                tr._last_gen_pipelined_k,
            )

    try:
        st_roll, m_roll, p_roll, d_roll, k_roll = _run_league(defer_env="0", pipe_k_env=None)
        st_cmp, m_cmp, p_cmp, d_cmp, k_cmp = _run_league(defer_env="1", pipe_k_env=None)
        st_k8, m_k8, p_k8, d_k8, k_k8 = _run_league(defer_env="1", pipe_k_env="8")
        st_ovf, m_ovf, p_ovf, d_ovf, _ = _run_league(
            defer_env="1", pipe_k_env=None, force_overflow=True
        )
        assert p_roll is True and d_roll is False and k_roll == K
        assert p_cmp is True and d_cmp is True and k_cmp == K
        assert p_k8 is True and d_k8 is True and k_k8 == 8
        assert p_ovf is True and d_ovf is True
        assert 0 < orig_compact_groups < ((C * T) // K)
        assert (True, False, orig_compact_groups) in tr._sweep_pipe_post_cache
        assert (True, False, -1) in tr._sweep_pipe_post_cache

        for tag, st_cand, m_cand in (
            ("compact", st_cmp, m_cmp),
            ("k_pipe=8", st_k8, m_k8),
            ("overflow_full", st_ovf, m_ovf),
        ):
            d_actor = _max_tree_abs_diff(st_cand.actor, st_roll.actor)
            d_privq = _max_tree_abs_diff(st_cand.privq, st_roll.privq)
            assert d_actor <= 1.0e-5, f"{tag} actor diff={d_actor}"
            assert d_privq <= 1.0e-5, f"{tag} privq diff={d_privq}"
            assert abs(m_cand["kl_ema"] - m_roll["kl_ema"]) <= 1.0e-5, (
                f"{tag} kl_ema mismatch: {m_cand['kl_ema']} vs {m_roll['kl_ema']}"
            )
            print(
                f"  [{tag}] actor_diff={d_actor:.2e}, privq_diff={d_privq:.2e}, "
                f"kl_ema_diff={abs(m_cand['kl_ema'] - m_roll['kl_ema']):.2e}"
            )
    finally:
        tr.close()
    print("[PASS] test_3_pipe_k_and_league_post_rollout_compacted_actor_ema")


def test_4_tv_min_fill_transition_gen_and_post_rollout_exception_drain() -> None:
    """Verify transition-gen `tv_min_fill` sync==async parity (50ms delay) & post-rollout exception drain."""
    C, Bc, T, K = 2, 64, 8, 4
    a_cfg, q_cfg = _tiny_cfgs(wire_version=8)
    rl_cfg = V72RlConfig(
        num_cohorts=C,
        batch_per_cohort=Bc,
        horizon=T,
        ppo_epochs=1,
        num_minibatches=2,
        critic_epochs=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_rollout_weight=0.0,
        frozen_league_frac=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.02,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        adaptive_dr_cstar=False,
        tv_critic_slots=4,
        tv_critic_cap=256,
        tv_batch_size=32,
        tv_min_fill=32,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_c_train=1.0,
        tv_p_calib=0.10,
        tv_uniform_train=True,
        fork_max_count=0,
        aivat_in_rl=False,
        crn_group=4,
        use_q_boost=False,
    )
    actor_p = init_model_params(a_cfg, seed=41)
    privq_p = init_model_params(q_cfg, seed=42)

    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=29, auto_warmup_compile=False)
    assert tr._can_skip_crit_slab_pure_tv is True
    assert tr._tv_ring is not None and isinstance(tr._tv_worker, _FastSerialWorker)

    def _prefill_ring_below_min(ring: TerminalVerifiedRing) -> None:
        n_pre = rl_cfg.tv_min_fill - 1
        ring.v_fill = n_pre
        ring.v_ptr = n_pre
        ring.v_committed_total = n_pre
        ring.verified_total = n_pre
        ring.v_ev_lens[:n_pre] = 1
        ring.v_rk4[:n_pre, :, 0] = 1.0
        ring._v_dirty_start = 0
        ring._v_dirty_count = n_pre

    try:
        # Part A: Async run with 50ms-delayed commit_terminals crossing tv_min_fill on final tick
        _prefill_ring_below_min(tr._tv_ring)
        orig_commit = tr._tv_ring.commit_terminals
        delayed_calls = 0

        def _delayed_commit(cohort: int, term_done: np.ndarray, term_rank4: np.ndarray) -> int:
            nonlocal delayed_calls
            delayed_calls += 1
            time.sleep(0.05)
            return orig_commit(cohort, term_done, term_rank4)

        tr._tv_ring.commit_terminals = _delayed_commit  # type: ignore[method-assign]
        st_async = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=29)
        pool_async = _FinalTickTerminalPoolProxy(
            _make_pool(C, Bc, seed=909, wire_version=8), trigger_step=T
        )
        st_async_out, m_async = tr.run_generation(st_async, pool_async, gen=1)
        assert delayed_calls > 0
        assert tr._last_gen_used_pipelined_sweep is True
        assert tr._last_gen_skipped_priv_extra is True
        async_v_fill = tr._tv_ring.v_fill
        assert async_v_fill >= tr._tv_min_fill

        # Sync reference run with identical seed/pool/pre-fill (no _tv_worker)
        _reset_trainer_gen_state(tr, C)
        saved_worker = tr._tv_worker
        tr._tv_worker = None
        tr._tv_ring.close()
        tr._tv_ring = TerminalVerifiedRing(
            C,
            Bc,
            tr.u4_np,
            slots_per_lane=rl_cfg.tv_critic_slots,
            capacity=rl_cfg.tv_critic_cap,
            seed=tr.seed + 77,
            p_calib=rl_cfg.tv_p_calib,
            c_tv=rl_cfg.tv_c_train,
            crn_group=rl_cfg.crn_group,
            wire_version=tr._wire_version,
            multi_utility=tr._use_multi_utility,
            uniform_train=True,
        )
        _prefill_ring_below_min(tr._tv_ring)
        st_sync = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=29)
        pool_sync = _FinalTickTerminalPoolProxy(
            _make_pool(C, Bc, seed=909, wire_version=8), trigger_step=T
        )
        st_sync_out, m_sync = tr.run_generation(st_sync, pool_sync, gen=1)
        assert tr._last_gen_skipped_priv_extra is True
        assert tr._tv_ring.v_fill == async_v_fill
        assert m_async["tv_verified_gen"] == m_sync["tv_verified_gen"] > 0.0
        assert _max_tree_abs_diff(st_async_out.actor, st_sync_out.actor) == 0.0
        assert _max_tree_abs_diff(st_async_out.privq, st_sync_out.privq) == 0.0
        assert _max_tree_abs_diff(st_async_out.actor_ema, st_sync_out.actor_ema) == 0.0

        # Part B: Post-rollout exception drains in-flight deferred tv_commit_futs before unwinding
        _reset_trainer_gen_state(tr, C)
        tr._tv_worker = saved_worker
        # Keep v_fill >= tv_min_fill so tv_commit_futs stay deferred past skip_crit_slab check
        assert tr._tv_ring.v_fill >= tr._tv_min_fill
        orig_commit_b = tr._tv_ring.commit_terminals
        commit_started = 0
        commit_finished = 0

        def _slow_commit_b(cohort: int, term_done: np.ndarray, term_rank4: np.ndarray) -> int:
            nonlocal commit_started, commit_finished
            commit_started += 1
            time.sleep(0.04)
            n_v = orig_commit_b(cohort, term_done, term_rank4)
            commit_finished += 1
            return n_v

        tr._tv_ring.commit_terminals = _slow_commit_b  # type: ignore[method-assign]
        orig_post_fn = tr._get_sweep_post_gae_pipelined_fn

        def _boom_post_fn(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("synthetic post-rollout sweep failure")

        tr._get_sweep_post_gae_pipelined_fn = _boom_post_fn  # type: ignore[method-assign]
        try:
            st_err = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=29)
            pool_err = _FinalTickTerminalPoolProxy(
                _make_pool(C, Bc, seed=909, wire_version=8), trigger_step=T
            )
            caught = False
            try:
                tr.run_generation(st_err, pool_err, gen=1)
            except RuntimeError as exc:
                assert "synthetic post-rollout sweep failure" in str(exc)
                caught = True
            assert caught, "expected post-rollout RuntimeError to propagate"
            assert commit_started > 0 and commit_finished == commit_started, (
                f"in-flight tv_commit_futs were not drained on post-rollout exception: "
                f"started={commit_started}, finished={commit_finished}"
            )
        finally:
            tr._get_sweep_post_gae_pipelined_fn = orig_post_fn  # type: ignore[method-assign]
    finally:
        tr.close()
    print("[PASS] test_4_tv_min_fill_transition_gen_and_post_rollout_exception_drain")


def test_5_wave147e_donated_raw1_ring_format_and_warmup() -> None:
    """Verify Wave-147E Win B donated raw1 ring vs HYDRA3_PIPE_K=2 parity, Win C layouts, and warmup."""
    C, Bc, T, K = 2, 64, 16, 4
    a_cfg, q_cfg = _tiny_cfgs(wire_version=8)
    actor_p = init_model_params(a_cfg, seed=1471)
    privq_p = init_model_params(q_cfg, seed=1472)

    for packed in (False, True):
        rl_cfg = V72RlConfig(
            num_cohorts=C,
            batch_per_cohort=Bc,
            horizon=T,
            ppo_epochs=1,
            num_minibatches=2,
            critic_epochs=1,
            critic_warmup_gens=0,
            critic_replay_gens=0,
            critic_rollout_weight=0.0,
            frozen_league_frac=0.0,
            b1_weight=0.0,
            b2_weight=0.0,
            kl_ema_beta=0.02,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            adaptive_dr_cstar=False,
            tv_critic_slots=4,
            tv_critic_cap=256,
            tv_batch_size=K * Bc,
            tv_min_fill=K * Bc,
            tv_critic_weight=1.0,
            tv_critic_passes=1,
            tv_uniform_train=True,
            fork_max_count=0,
            aivat_in_rl=False,
            crn_group=4,
            use_q_boost=False,
            packed_tok_pub=packed,
            wire_version=8,
            use_muon=False,
            opt_mode="adamw",
        )
        tr = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=147, auto_warmup_compile=False
        )
        try:
            # Win C: verify exact zero-bloat Format(Layout(...)) pins
            tok16_fmt = tpu_tok16_bf16_format(tr._sharding)
            assert tok16_fmt.layout.major_to_minor == (0, 2, 3, 1)
            assert tok16_fmt.layout.tiling == ((8, 128), (2, 1))
            assert tr._u32_3d_fmt.layout.major_to_minor == (0, 1, 2)
            assert tr._u32_3d_fmt.layout.tiling == ((8, 128),)
            assert tr._desc_i8_fmt.layout.major_to_minor == (0, 2, 3, 1)
            assert tr._desc_i8_fmt.layout.tiling == ((8, 128), (4, 1))
            assert tr._pkts_all_out_s.priv_extra_bf16 == tok16_fmt
            assert tr._pkts_all_out_s.tok_ext_bf16 == tok16_fmt
            assert tr._pkts_all_out_s.events_u32 == tr._u32_3d_fmt
            assert tr._pkts_all_out_s.desc_bk == tr._desc_i8_fmt
            assert tr._pkts_all_packed_out_s.tok_tile_u32 == tr._u32_3d_fmt
            cs_out = crit_slab_out_shardings(tr._sharding, has_v73_ext=True, packed_tok_pub=packed)
            assert cs_out.events_u32 == tr._u32_3d_fmt
            assert (
                (cs_out.tok_tile_u32 == tr._u32_3d_fmt) if packed else (cs_out.tok_tile_u32 is None)
            )

            # Win B: warmup_compile lowers donated ring + pkt_group sweeps + Win C/D together
            st_wu = make_initial_train_state(
                actor_p, privq_p, a_cfg, q_cfg, seed=147, use_muon=False, opt_mode="adamw"
            )
            with _env_override(HYDRA3_PIPE_K=None):
                timings = tr.warmup_compile(
                    st_wu,
                    use_flat_rollout=True,
                    force_on_cpu=True,
                )
            assert "compile_alloc_raw1_ring_s" in timings
            assert "compile_pack_store_raw1_k_s" in timings
            assert "compile_pipe_privq_pkt_s" in timings
            assert "compile_pipe_actor_ema_pkt_s" in timings
            assert "compile_alloc_raw1_ring_nopriv_s" in timings
            assert "compile_pack_store_raw1_k_nopriv_s" in timings

            # Win B: E2E parity — donated pre-packed ring (default K_pipe=K) vs legacy HYDRA3_PIPE_K=2
            _reset_trainer_gen_state(tr, C)
            with _env_override(HYDRA3_PIPE_K=None):
                st_ring = make_initial_train_state(
                    actor_p, privq_p, a_cfg, q_cfg, seed=147, use_muon=False, opt_mode="adamw"
                )
                pool_ring = _make_pool(
                    C, Bc, seed=14700 + int(packed), wire_version=8, packed_tok_pub=packed
                )
                st_ring, m_ring = tr.run_generation(st_ring, pool_ring, gen=1)
                assert tr._last_gen_used_pipelined_sweep is True
                assert tr._last_gen_used_donated_raw1_ring is True
                assert tr._last_gen_pipelined_k == K

            _reset_trainer_gen_state(tr, C)
            with _env_override(HYDRA3_PIPE_K="2"):
                st_leg = make_initial_train_state(
                    actor_p, privq_p, a_cfg, q_cfg, seed=147, use_muon=False, opt_mode="adamw"
                )
                pool_leg = _make_pool(
                    C, Bc, seed=14700 + int(packed), wire_version=8, packed_tok_pub=packed
                )
                st_leg, m_leg = tr.run_generation(st_leg, pool_leg, gen=1)
                assert tr._last_gen_used_pipelined_sweep is True
                assert tr._last_gen_used_donated_raw1_ring is False
                assert tr._last_gen_pipelined_k == 2

            d_actor = _max_tree_abs_diff(st_ring.actor, st_leg.actor)
            d_privq = _max_tree_abs_diff(st_ring.privq, st_leg.privq)
            d_kl = abs(float(m_ring["kl_ema"]) - float(m_leg["kl_ema"]))
            assert d_actor <= 1.0e-6, f"packed={packed} actor diff={d_actor}"
            assert d_privq <= 1.0e-6, f"packed={packed} privq diff={d_privq}"
            assert d_kl <= 1.0e-6, f"packed={packed} kl_ema diff={d_kl}"
            print(
                f"  [packed={packed}] donated_ring vs HYDRA3_PIPE_K=2: "
                f"actor={d_actor:.2e}, privq={d_privq:.2e}, kl={d_kl:.2e}"
            )
        finally:
            tr.close()
    print("[PASS] test_5_wave147e_donated_raw1_ring_format_and_warmup")
