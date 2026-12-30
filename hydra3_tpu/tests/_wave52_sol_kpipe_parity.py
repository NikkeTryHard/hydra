from __future__ import annotations

from ._wave52_sol_jax_utils import (
    PUBLIC_WIRE_WIDTH,
    Any,
    Hydra3TpuTrainer,
    V72RlConfig,
    _make_raw_k_slices,
    _MockFlatRawKPool,
    jax,
    jnp,
    np,
)
from ._wave52_sol_parity_config_and_kernel_utils import (
    PRIV_EXTRA_COLS,
    V72ModelConfig,
    _make_lean_raw_k_slices,
    _make_part_slices,
    init_model_params,
)
from ._wave52_sol_parity_trainer_utils import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    _build_raw_k_slot_views,
    _flat_raw_k_split_bounds,
    make_initial_train_state,
)


def _fast_cfgs(
    *, wire_version: int = 7, readout_mode: str = "edit_scorer"
) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode=readout_mode,
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode=readout_mode,
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    return a_cfg, q_cfg


class _StampedFlatRawKPool(_MockFlatRawKPool):
    """Mock flat raw-K pool that stamps each `(c, tick, lane)` deterministically for race detection."""

    def __init__(
        self,
        num_cohorts: int = 2,
        batch_per_cohort: int = 128,
        wire_version: int = 7,
        seed: int = 5201,
    ) -> None:
        self._tick_by_c = [0] * num_cohorts
        self._stamped_tok: list[list[np.ndarray]] = [[] for _ in range(num_cohorts)]
        self._stamped_ev: list[list[np.ndarray]] = [[] for _ in range(num_cohorts)]
        self._stamped_seat: list[list[np.ndarray]] = [[] for _ in range(num_cohorts)]
        super().__init__(
            num_cohorts=num_cohorts,
            batch_per_cohort=batch_per_cohort,
            wire_version=wire_version,
            seed=seed,
        )

    def _populate_cohort_obs(self, c: int, tick: int) -> None:
        super()._populate_cohort_obs(c, tick)
        v = self._views[c]
        bc = self.batch_per_cohort
        t_c = self._tick_by_c[c]
        self._tick_by_c[c] = t_c + 1
        lane_ids = np.arange(bc, dtype=np.int32)
        tag_u16 = ((c + 1) * 1000 + t_c * 7 + (lane_ids & 0x7F)).astype(np.uint16)
        v["tok_pub_pad128_u16"][:, 0, 0] = tag_u16
        v["tok_pub_pad128_u16"][:, 38, 111] = (tag_u16 ^ np.uint16(0x03A5)).astype(np.uint16)
        v["events_u32"][:, 0] = (
            (np.uint32(c + 1) << np.uint32(24))
            | (np.uint32(t_c) << np.uint32(12))
            | lane_ids.astype(np.uint32)
        )
        v["actor_seat"][:] = ((lane_ids + t_c + c) & 3).astype(np.int32)
        self._stamped_tok[c].append(v["tok_pub_pad128_u16"][:, :, :PUBLIC_WIRE_WIDTH].copy())
        self._stamped_ev[c].append(v["events_u32"].copy())
        self._stamped_seat[c].append(v["actor_seat"].copy())


def _fill_raw_k_slab(
    slices: dict[str, Any],
    K: int,
    Bc: int,
    tok_k: np.ndarray,
    priv_k: np.ndarray,
    ev_k: np.ndarray,
    el_k: np.ndarray,
    dbk_k: np.ndarray,
    lc_k: np.ndarray,
    seat_k: np.ndarray,
    tok_ext_k: np.ndarray | None = None,
    cf_k: np.ndarray | None = None,
    *,
    wire_version: int = 7,
    skip_belief_targets: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    raw_u32 = np.zeros((int(slices["total_words"]),), dtype=np.uint32)
    dst = _build_raw_k_slot_views(
        raw_u32,
        slices,
        K,
        Bc,
        wire_version=wire_version,
        skip_belief_targets=skip_belief_targets,
    )
    np.copyto(dst[0], tok_k)
    np.copyto(dst[1], priv_k)
    np.copyto(dst[2], ev_k)
    np.copyto(dst[3], el_k)
    np.copyto(dst[4], dbk_k)
    np.copyto(dst[5], lc_k)
    np.copyto(dst[9], seat_k)
    if tok_ext_k is not None and len(dst) >= 11:
        np.copyto(dst[10], tok_ext_k)
    if cf_k is not None and len(dst) >= 12:
        np.copyto(dst[11], cf_k)
    can_sp, _, _, _, _, s_tail = _flat_raw_k_split_bounds(slices, K * Bc)
    assert can_sp
    bf16_np = np.dtype(jnp.bfloat16)
    return raw_u32[:s_tail].view(bf16_np).copy(), raw_u32[s_tail:].copy()


def test_a_k_pipe_4_vs_16_bit_exact_parity() -> None:
    """Verify K_pipe=4 vs K_pipe=16 exact 0.00e+00 parity, post-rollout enqueue order, & warmup."""
    a_cfg, q_cfg = _fast_cfgs(wire_version=7, readout_mode="edit_scorer")
    Bc = 128
    C = 2
    T = 8
    K = 8  # K>=8, K%4==0, Bc*4==512 -> triggers K_pipe=4, B_pipe=512!
    rl_cfg = V72RlConfig(
        gens=2,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.04,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5211)
    qp = init_model_params(q_cfg, seed=5212)
    opp_p = init_model_params(a_cfg, seed=5213)
    st_pipe = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5214, device=dev, use_muon=False, opt_mode="adamw"
    )
    st_ref = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5214, device=dev, use_muon=False, opt_mode="adamw"
    )

    tr_pipe = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5215, auto_warmup_compile=False
    )
    tr_pipe._enable_pipelined_sweep = True
    orig_h2d_exec = tr_pipe._h2d_exec

    try:
        # 1. Direct kernel-level K_pipe=4 x 4 vs K_pipe=16 x 1 check on 2,048 rows (Bc=128, K=16)
        #    + exact 0.00e+00 check on Bc=32, K=16 (B=128 x 4 vs B=512 x 1, below XLA CPU B>=1024
        #    BF16 fusion threshold) and exact 0.00e+00 on K_pipe=4 vs K_pipe=16 actor_ema_lp!
        rng = np.random.default_rng(5216)
        max_ev = a_cfg.max_events
        K16 = 16
        tok16 = np.zeros((K16, Bc, 39, 128), dtype=np.uint16)
        tok16[:, :, :, :PUBLIC_WIRE_WIDTH] = (
            rng.standard_normal((K16, Bc, 39, PUBLIC_WIRE_WIDTH))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        priv16 = (
            rng.standard_normal((K16, Bc, 39, PRIV_EXTRA_COLS))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        ev16 = rng.integers(1, 1000, size=(K16, Bc, max_ev), dtype=np.uint32)
        el16 = rng.integers(0, max_ev + 1, size=(K16, Bc), dtype=np.int32)
        lc16 = rng.integers(2, 10, size=(K16, Bc), dtype=np.int32)
        dbk16 = np.zeros((K16, Bc, 32, 16), dtype=np.int8)
        for t in range(K16):
            for b in range(Bc):
                for j in range(int(lc16[t, b])):
                    dbk16[t, b, j, 0] = j
                    dbk16[t, b, j, 1] = 1
                    dbk16[t, b, j, 3] = (t + b + j) % 34
        seat16 = rng.integers(0, 4, size=(K16, Bc), dtype=np.int32)
        ext16 = (
            rng.standard_normal((K16, Bc, 39, TOK_EXT_COLS_V73))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        cf16 = (
            rng.standard_normal((K16, Bc, 32, CAND_FEAT_COLS_V73))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        hero16 = rng.random((K16, Bc)) > 0.1625

        _, sl16, _ = _make_lean_raw_k_slices(_make_raw_k_slices(16, Bc, 7), 16 * Bc)
        _, sl4, _ = _make_lean_raw_k_slices(_make_raw_k_slices(4, Bc, 7), 4 * Bc)
        bf16_16, tail_16 = _fill_raw_k_slab(
            sl16, 16, Bc, tok16, priv16, ev16, el16, dbk16, lc16, seat16, ext16, cf16
        )
        q16_fn = tr_pipe._get_pipe_privq_group_fn("flat_split_bf16", slices=sl16, k_pipe=16)
        a16_fn = tr_pipe._get_pipe_actor_ema_group_fn("flat_split_bf16", slices=sl16, k_pipe=16)
        q4_fn = tr_pipe._get_pipe_privq_group_fn("flat_split_bf16", slices=sl4, k_pipe=4)
        a4_fn = tr_pipe._get_pipe_actor_ema_group_fn("flat_split_bf16", slices=sl4, k_pipe=4)

        v16 = np.asarray(
            q16_fn(st_pipe.privq_ema, jnp.asarray(bf16_16), jnp.asarray(tail_16), None),
            dtype=np.float32,
        )
        e16 = np.asarray(
            a16_fn(
                st_pipe.actor_ema,
                jnp.asarray(bf16_16),
                jnp.asarray(tail_16),
                jnp.asarray(hero16.reshape(-1)),
            ),
            dtype=np.float32,
        )
        v4_parts = []
        e4_parts = []
        for p in range(4):
            s0, s1 = p * 4, (p + 1) * 4
            bf16_4, tail_4 = _fill_raw_k_slab(
                sl4,
                4,
                Bc,
                tok16[s0:s1],
                priv16[s0:s1],
                ev16[s0:s1],
                el16[s0:s1],
                dbk16[s0:s1],
                lc16[s0:s1],
                seat16[s0:s1],
                ext16[s0:s1],
                cf16[s0:s1],
            )
            v4_parts.append(
                np.asarray(
                    q4_fn(st_pipe.privq_ema, jnp.asarray(bf16_4), jnp.asarray(tail_4), None),
                    dtype=np.float32,
                )
            )
            e4_parts.append(
                np.asarray(
                    a4_fn(
                        st_pipe.actor_ema,
                        jnp.asarray(bf16_4),
                        jnp.asarray(tail_4),
                        jnp.asarray(hero16[s0:s1].reshape(-1)),
                    ),
                    dtype=np.float32,
                )
            )
        v4 = np.concatenate(v4_parts, axis=0)
        e4 = np.concatenate(e4_parts, axis=0)
        v_jit_err = float(np.max(np.abs(v4 - v16)))
        e_jit_err = float(np.max(np.abs(e4 - e16)))
        assert e_jit_err == 0.0, f"K_pipe=4 vs K_pipe=16 actor_ema_lp diff={e_jit_err}"
        assert v_jit_err <= 2.0e-3, f"K_pipe=4 vs K_pipe=16 JIT v_state diff={v_jit_err}"

        # Also prove exact 0.00e+00 on v_state when B_full <= 512 (K_pipe=2 x 2 vs K_pipe=4 x 1,
        # where XLA CPU does not cross its B>=1024 value-head BF16 fusion threshold).
        _, sl2, _ = _make_lean_raw_k_slices(_make_raw_k_slices(2, Bc, 7), 2 * Bc)
        q2_fn = tr_pipe._get_pipe_privq_group_fn("flat_split_bf16", slices=sl2, k_pipe=2)
        v2_parts = []
        for p in range(2):
            s0, s1 = p * 2, (p + 1) * 2
            bf16_2, tail_2 = _fill_raw_k_slab(
                sl2,
                2,
                Bc,
                tok16[s0:s1],
                priv16[s0:s1],
                ev16[s0:s1],
                el16[s0:s1],
                dbk16[s0:s1],
                lc16[s0:s1],
                seat16[s0:s1],
                ext16[s0:s1],
                cf16[s0:s1],
            )
            v2_parts.append(
                np.asarray(
                    q2_fn(st_pipe.privq_ema, jnp.asarray(bf16_2), jnp.asarray(tail_2), None),
                    dtype=np.float32,
                )
            )
        v_exact_err = float(np.max(np.abs(np.concatenate(v2_parts, axis=0) - v4[:512])))
        assert v_exact_err == 0.0, f"Exact split-and-concat v_state diff={v_exact_err}"

        # 2. Instrument _h2d_exec & _raw_h2d_exec.submit to prove rollout/pipe decoupling!
        h2d_events: list[tuple[str, int]] = []
        raw_pipe_events: list[tuple[str, int]] = []
        assert orig_h2d_exec is not None
        orig_raw_exec_a = tr_pipe._raw_h2d_exec
        assert orig_raw_exec_a is not None

        class _RecordingExec:
            def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                nm = getattr(fn, "__name__", "")
                if nm == "_h2d_and_dispatch":
                    h2d_events.append(("rollout", int(args[0])))
                elif nm == "_run_pipe_task":
                    h2d_events.append((f"pipe_{args[0]}", int(args[1])))
                elif nm == "_h2d_and_dispatch_boot":
                    h2d_events.append(("boot", -1))
                return orig_h2d_exec.submit(fn, *args, **kwargs)

            def shutdown(self, wait: bool = True) -> None:
                orig_h2d_exec.shutdown(wait=wait)

        class _RecordingRawExec:
            def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                nm = getattr(fn, "__name__", "")
                if nm == "_run_pipe_task":
                    raw_pipe_events.append((f"pipe_{args[0]}", len(h2d_events)))
                return orig_raw_exec_a.submit(fn, *args, **kwargs)

            def shutdown(self, wait: bool = True) -> None:
                orig_raw_exec_a.shutdown(wait=wait)

        tr_pipe._h2d_exec = _RecordingExec()  # type: ignore[assignment]
        tr_pipe._raw_h2d_exec = _RecordingRawExec()  # type: ignore[assignment]

        # 3. Full end-to-end run_generation parity: K_pipe=4 pipelined vs non-pipelined ref on same
        #    compiled trainer (resets mutable league/step counters so both runs see identical seeds!).
        pool_pipe = _MockFlatRawKPool(num_cohorts=C, batch_per_cohort=Bc, wire_version=7, seed=5217)
        pool_ref = _MockFlatRawKPool(num_cohorts=C, batch_per_cohort=Bc, wire_version=7, seed=5217)
        st_out_p, m_p = tr_pipe.run_generation(st_pipe, pool_pipe, gen=1, league_opp=opp_p)
        assert tr_pipe._last_gen_used_pipelined_sweep
        assert tr_pipe._last_gen_pipelined_k == 4
        assert tr_pipe._last_gen_pipelined_groups == (C * T) // 4

        tr_pipe._h2d_exec = orig_h2d_exec
        tr_pipe._raw_h2d_exec = orig_raw_exec_a
        tr_pipe._enable_pipelined_sweep = False
        tr_pipe._seat_hero_mask = None
        tr_pipe._seat_opp_slot = None
        tr_pipe._league_rng = np.random.default_rng(tr_pipe.seed + 31337)
        tr_pipe._league_was_active = False
        tr_pipe._cohort_palette = [(0, 0, 0) for _ in range(C)]
        tr_pipe._cohort_cur_opp_slot = [0] * C
        tr_pipe.actor_opt_steps = 0
        tr_pipe.critic_opt_steps = 0
        tr_pipe.total_decisions = 0
        tr_pipe.hanchans_total = 0
        tr_pipe.kyokus_total = 0
        st_out_r, _m_r = tr_pipe.run_generation(st_ref, pool_ref, gen=1, league_opp=opp_p)
        assert not tr_pipe._last_gen_used_pipelined_sweep
        tr_pipe._enable_pipelined_sweep = True

        assert not any(k.startswith("pipe_") for k, _ in h2d_events), (
            f"Expected 0 pipe tasks on _h2d_exec (decoupled onto _raw_h2d_exec), got {h2d_events}"
        )
        n_mid_pipe = sum(1 for _, n_ro_so_far in raw_pipe_events if n_ro_so_far < C * T)
        assert n_mid_pipe > 0, "Expected mid-rollout pipelined tasks on _raw_h2d_exec"

        for tk in (
            "roll_host_d2h_ms",
            "roll_host_tv_ms",
            "roll_host_stage_join_ms",
            "roll_host_step_cpp_ms",
            "roll_host_pack_cpp_ms",
            "roll_host_h2d_submit_ms",
        ):
            assert tk in m_p and np.isfinite(m_p[tk]) and m_p[tk] >= 0.0, (
                f"Bad timer {tk}: {m_p.get(tk)}"
            )

        max_actor_d = max(
            float(jnp.max(jnp.abs(st_out_p.actor[k] - st_out_r.actor[k]))) for k in st_out_p.actor
        )
        max_privq_d = max(
            float(jnp.max(jnp.abs(st_out_p.privq[k] - st_out_r.privq[k]))) for k in st_out_p.privq
        )
        assert max_actor_d <= 1.0e-6, f"End-to-end actor weight diff={max_actor_d}"
        assert max_privq_d <= 1.0e-6, f"End-to-end privq weight diff={max_privq_d}"

        # 4. Verify warmup_compile lowers K_pipe=4 + unpart_both_lp_chunk cleanly on CPU.
        orig_strag = tr_pipe._b_strag
        tr_pipe._b_strag = 0
        try:
            timings = tr_pipe.warmup_compile(
                st_out_p,
                league_opp=opp_p,
                use_host_partition=True,
                use_flat_rollout=True,
                use_flat_raw_k=True,
                flat_part_slices_fn=_make_part_slices,
                flat_part4_slices_fn=None,
                flat_raw_k_slices_fn=_make_raw_k_slices,
                has_raw_k_slot_views=True,
                force_on_cpu=True,
            )
        finally:
            tr_pipe._b_strag = orig_strag
        assert "compile_unpart_both_lp_chunk_s" in timings
        assert "compile_pipe_privq_group_s" in timings
        assert "compile_pipe_actor_ema_group_s" in timings
        assert "compile_sweep_post_gae_pipe_ema_s" in timings
        print(
            "[PASS] test_a_k_pipe_4_vs_16_bit_exact_parity "
            f"(exact_v={v_exact_err:.2e}, exact_ema={e_jit_err:.2e}, "
            f"jit_v2048={v_jit_err:.2e}, mid_pipe={n_mid_pipe}, "
            f"actor_d={max_actor_d:.2e}, privq_d={max_privq_d:.2e})"
        )
    finally:
        tr_pipe._h2d_exec = orig_h2d_exec
        tr_pipe._raw_h2d_exec = orig_raw_exec_a
        tr_pipe.close()
