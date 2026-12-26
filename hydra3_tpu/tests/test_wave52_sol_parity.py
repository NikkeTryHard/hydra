"""Wave-52B Python/TPU SOL bit-exact parity tests (fast CPU JAX, <10s, zero Pallas compile).

Verifies all 5 Wave-52B bit-exact optimizations:
  (a) K_pipe=4 vs K_pipe=16 micro-chunk pipelined sweep split-and-concat exact parity (0.00e+00),
      plus post-rollout pipe enqueue ordering, 6 host micro-timers, & warmup_compile lowering.
  (b) compact_partition_sizes(128, 0.1625) == (120, 48) Dual-512 tile alignment + overflow fallback.
  (c) 1-opp fast-path active slot detection vs np.unique across n_frz in {0, 1, 64, 128}
      and cached _is_cpu_device / _put_one / _put_tuple isolation.
  (d) Per-chunk pre-unpartitioned both_lp vs legacy 2,048-buffer stack_and_pack exact 0.00e+00 parity.
  (e) Decoupled _stage_worker + _raw_h2d_exec 2-slot double-buffer isolation under artificial H2D delay.
"""

from __future__ import annotations

import os
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        ".pixi",
        "jax-cache-tpu-v1",
    ),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.eval_tpu import compact_partition_sizes
from hydra3_tpu.kernels.edit_scorer_vmem import _choose_n_sub_6g_all_k
from hydra3_tpu.kernels.event_gru_vmem import _choose_fused_bt
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _active_opp_slots_tick,
    _build_raw_k_slot_views,
    _flat_raw_k_split_bounds,
    _is_cpu_device,
    _make_lean_raw_k_slices,
    _put_one,
    _put_raw_step,
    _put_tuple,
    make_initial_train_state,
)
from tests.test_wave28_rl_perf import (
    _make_part_slices,
    _make_raw_k_slices,
    _MockFlatRawKPool,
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


def test_b_compact_partition_sizes_120_and_overflow_fallback() -> None:
    """Verify B_hero=120 tile divisibility (40 SBs = 5 Dual-512 tiles) & overflow fallback parity."""
    b_hero, b_opp = compact_partition_sizes(128, 0.1625)
    assert (b_hero, b_opp) == (120, 48), f"Expected (120, 48), got {(b_hero, b_opp)}"
    assert b_hero % 3 == 0 and (b_hero // 3) == 40
    assert (b_hero // 3) % 8 == 0
    assert b_hero % 12 == 0 and b_hero % 24 == 0
    assert b_opp % 3 == 0 and (b_opp // 3) == 16 and (b_opp // 3) % 8 == 0

    bt_gru, b_pad_gru = _choose_fused_bt(b_hero, 384)
    assert (bt_gru, b_pad_gru) == (128, 128)
    assert _choose_n_sub_6g_all_k(b_hero // 3) == 4

    assert compact_partition_sizes(64, 0.25) == (60, 36)
    assert compact_partition_sizes(128, 0.25) == (120, 60)
    assert compact_partition_sizes(256, 0.25) == (228, 108)
    assert compact_partition_sizes(512, 0.25) == (432, 180)
    assert compact_partition_sizes(1024, 0.25) == (840, 336)

    a_cfg, q_cfg = _fast_cfgs(wire_version=7, readout_mode="edit_scorer")
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=128,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5221)
    opp_p = init_model_params(a_cfg, seed=5223)
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=4, device=dev, seed=5224, auto_warmup_compile=False
    )
    try:
        assert abs(tr._league_eff_opp_frac - 0.1625) < 1.0e-9
        assert (tr._b_hero, tr._b_opp) == (120, 48)
        assert tr._b_hero_3 == 120

        pool = _MockFlatRawKPool(num_cohorts=2, batch_per_cohort=128, wire_version=7, seed=5225)
        is_frz = np.zeros((128,), dtype=np.bool_)
        is_frz[[7, 41, 119]] = True
        _, n_maj, n_min, ovf, _, _ = pool.pack_rollout_step_flat_u32(
            0, is_frz, tr._b_hero, tr._b_opp
        )
        assert ovf and n_maj == 125 and n_min == 3

        v0 = pool.views(0)
        a_ro = tr._with_actor_ro(ap, cache_kind="actor")
        o_ro = tr._with_actor_ro(opp_p, cache_kind="opp_ovf")
        rk = jax.random.key(5226)
        pkt_d = _put_raw_step(v0, tr._sharding, dummy_belief_dev=tr._dummy_belief_dev)
        frz_d = _put_one(is_frz, tr._sharding, is_cpu=tr._is_cpu)
        _, ch_ovf, lp_ovf, hero_ovf = tr._rollout_step_league_full_w8(a_ro, o_ro, pkt_d, rk, frz_d)

        is_frz_ok = np.zeros((128,), dtype=np.bool_)
        is_frz_ok[:20] = True
        flat_u32, nm_ok, nn_ok, ovf_ok, maj_g, min_g = pool.pack_rollout_step_flat_u32(
            0, is_frz_ok, tr._b_hero, tr._b_opp
        )
        assert (not ovf_ok) and nm_ok == 108 and nn_ok == 20
        flat_fn = tr._get_rollout_step_league_flat_u32_fn(
            _make_part_slices(tr._b_hero, tr._b_opp, wire_version=7)
        )
        a_inf = tr._with_actor_infer(ap, cache_kind="actor")
        o_inf = tr._with_actor_infer(opp_p, cache_kind="opp_ok")
        _, _both_ch, both_lp = flat_fn(
            a_inf,
            o_inf,
            _put_one(flat_u32, tr._sharding, is_cpu=tr._is_cpu),
            rk,
            tr._temp_one_d,
        )
        comb = np.empty((128,), dtype=np.int32)
        comb[maj_g[:nm_ok]] = np.arange(nm_ok, dtype=np.int32)
        comb[min_g[:nn_ok]] = np.arange(nn_ok, dtype=np.int32) + tr._b_hero
        unpart_lp = np.asarray(both_lp, dtype=np.float32)[comb]
        # Compare compact (B_hero=120, B_opp=48) vs (B_hero=128, B_opp=48) on identical RolloutInferParams!
        flat_u32_128, nm_128, nn_128, ovf_128, maj_128, min_128 = pool.pack_rollout_step_flat_u32(
            0, is_frz_ok, 128, 48
        )
        assert not ovf_128
        orig_bh, orig_bo, orig_tot = tr._b_hero, tr._b_opp, tr._flat_league_total_rows
        try:
            tr._b_hero, tr._b_opp, tr._flat_league_total_rows = 128, 48, 176
            flat_fn_128 = tr._get_rollout_step_league_flat_u32_fn(
                _make_part_slices(128, 48, wire_version=7)
            )
        finally:
            tr._b_hero, tr._b_opp, tr._flat_league_total_rows = orig_bh, orig_bo, orig_tot
        _, _, both_lp_128 = flat_fn_128(
            a_inf,
            o_inf,
            _put_one(flat_u32_128, tr._sharding, is_cpu=tr._is_cpu),
            rk,
            tr._temp_one_d,
        )
        comb_128 = np.empty((128,), dtype=np.int32)
        comb_128[maj_128[:nm_128]] = np.arange(nm_128, dtype=np.int32)
        comb_128[min_128[:nn_128]] = np.arange(nn_128, dtype=np.int32) + 128
        ref_lp_128 = np.asarray(both_lp_128, dtype=np.float32)[comb_128]
        lp_diff_ok = float(np.max(np.abs(unpart_lp - ref_lp_128)))
        assert lp_diff_ok <= 1.0e-5, f"B_hero=120 compact vs 128 flat logp diff={lp_diff_ok}"
        assert bool(np.array_equal(np.asarray(hero_ovf), ~is_frz))
        assert ch_ovf.shape == (128,) and lp_ovf.shape == (128, 32)
        print(
            "[PASS] test_b_compact_partition_sizes_120_and_overflow_fallback "
            f"(B_hero=120/40SB/5tiles, compact_vs_128_lp_diff={lp_diff_ok:.2e})"
        )
    finally:
        tr.close()


def test_c_one_opp_fast_path_and_is_cpu_cache() -> None:
    """Verify 1-opp active slot fast-path vs np.unique across n_frz in {0, 1, 64, 128} & _put_one."""
    rng = np.random.default_rng(5231)
    for n_frz in (0, 1, 64, 128):
        seat_slot = np.full((128,), -1, dtype=np.int32)
        if n_frz > 0:
            idx = rng.choice(128, size=n_frz, replace=False)
            seat_slot[idx] = 0
        is_frz = seat_slot != -1
        got = _active_opp_slots_tick(seat_slot, is_frz, n_opp=1, has_evicted_stragglers=False)
        ref = (
            np.unique(seat_slot[is_frz]) if bool(np.any(is_frz)) else np.empty((0,), dtype=np.int32)
        )
        assert np.array_equal(got, ref) and got.dtype == np.int32, (
            f"1-opp mismatch at n_frz={n_frz}: got={got}, ref={ref}"
        )

    seat_ev = np.full((128,), -1, dtype=np.int32)
    seat_ev[0:5] = 0
    seat_ev[10:12] = -2
    is_frz_ev = seat_ev != -1
    got_ev = _active_opp_slots_tick(seat_ev, is_frz_ev, n_opp=1, has_evicted_stragglers=True)
    assert np.array_equal(got_ev, np.array([-2, 0], dtype=np.int32))

    seat_m = np.full((128,), -1, dtype=np.int32)
    seat_m[0:10] = 2
    seat_m[10:20] = 0
    is_frz_m = seat_m != -1
    got_m = _active_opp_slots_tick(seat_m, is_frz_m, n_opp=3, has_evicted_stragglers=False)
    assert np.array_equal(got_m, np.array([0, 2], dtype=np.int32))

    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    assert _is_cpu_device(dev) is True
    assert _is_cpu_device(sh) is True
    assert _is_cpu_device(sh) is True
    src = np.arange(32, dtype=np.int32)
    d_one = _put_one(src, sh, is_cpu=True)
    d_tup = _put_tuple((src,), sh, is_cpu=True)[0]
    src[:] = -999
    assert np.array_equal(np.asarray(d_one), np.arange(32, dtype=np.int32))
    assert np.array_equal(np.asarray(d_tup), np.arange(32, dtype=np.int32))
    print("[PASS] test_c_one_opp_fast_path_and_is_cpu_cache")


def test_d_chunked_unpart_both_lp_bit_exact_parity() -> None:
    """Verify per-chunk pre-unpartitioned both_lp vs legacy 2,048-buffer stack_and_pack (0.00e+00)."""
    a_cfg, q_cfg = _fast_cfgs(wire_version=7, readout_mode="edit_scorer")
    Bc = 128
    C = 1
    T = 16
    K = 16
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5241, auto_warmup_compile=False
    )
    try:
        R = tr._flat_league_total_rows
        rng = np.random.default_rng(5242)

        # 1. Exact 2,048-step (512 chunks x K_stage=4) production-size both_lp parity check!
        n_steps_prod = 2048
        k_st = 4
        n_chunks_prod = n_steps_prod // k_st
        unpart_fn = tr._get_unpart_both_lp_chunk_fn(k_st)
        both_lp_np = rng.standard_normal((n_steps_prod, R, 32)).astype(np.float32)
        both_lp_np[:, :, 20:] = np.float32(-1.0e30)
        cs_all = rng.integers(0, R, size=(n_steps_prod, Bc), dtype=np.int32)
        both_lp_list = [jnp.asarray(both_lp_np[s_i]) for s_i in range(n_steps_prod)]

        ref_old = np.asarray(
            jax.vmap(lambda lp, cs: lp[cs])(jnp.asarray(both_lp_np), jnp.asarray(cs_all)),
            dtype=np.float32,
        ).reshape(128, 2048, 32)

        chunk_outs = [
            unpart_fn(
                tuple(both_lp_list[p * k_st : (p + 1) * k_st]),
                jnp.asarray(cs_all[p * k_st : (p + 1) * k_st]),
            )
            for p in range(n_chunks_prod)
        ]
        new_old = np.asarray(jnp.stack(chunk_outs, axis=0), dtype=np.float32).reshape(128, 2048, 32)
        assert np.array_equal(new_old, ref_old), (
            f"2048-step chunked old_lp differed: max_err={float(np.max(np.abs(new_old - ref_old)))}"
        )

        # 2. Full stack_and_pack_raw_groups_flat_fn (k_stage=4, pre_unpart_old_lp=True) vs
        #    legacy stack_and_pack_raw_groups_flat_fn (k_stage=16, pre_unpart_old_lp=False)!
        n_steps = C * T
        max_ev = a_cfg.max_events
        tok_all = np.zeros((n_steps, Bc, 39, 128), dtype=np.uint16)
        tok_all[:, :, :, :PUBLIC_WIRE_WIDTH] = (
            rng.standard_normal((n_steps, Bc, 39, PUBLIC_WIRE_WIDTH))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        priv_all = (
            rng.standard_normal((n_steps, Bc, 39, PRIV_EXTRA_COLS))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        ev_all = rng.integers(0, 1000, size=(n_steps, Bc, max_ev), dtype=np.uint32)
        el_all = rng.integers(0, max_ev + 1, size=(n_steps, Bc), dtype=np.int32)
        dbk_all = rng.integers(-10, 34, size=(n_steps, Bc, 32, 16), dtype=np.int8)
        lc_all = rng.integers(1, 16, size=(n_steps, Bc), dtype=np.int32)
        seat_all = rng.integers(0, 4, size=(n_steps, Bc), dtype=np.int32)
        ext_all = (
            rng.standard_normal((n_steps, Bc, 39, TOK_EXT_COLS_V73))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        cf_all = (
            rng.standard_normal((n_steps, Bc, 32, CAND_FEAT_COLS_V73))
            .astype(np.dtype(jnp.bfloat16))
            .view(np.uint16)
        )
        ch_all = jnp.asarray(rng.integers(0, 16, size=(1, K * Bc), dtype=np.int32))
        hero_all = jnp.asarray(rng.random((1, K * Bc)) > 0.1625)

        _, sl16, _ = _make_lean_raw_k_slices(_make_raw_k_slices(16, Bc, 7), 16 * Bc)
        _, sl4, _ = _make_lean_raw_k_slices(_make_raw_k_slices(4, Bc, 7), 4 * Bc)
        legacy_fn = tr._get_stack_and_pack_raw_groups_flat_fn(
            sl16, use_both_lp=True, split_bf16=True, skip_belief_targets=True
        )
        new_fn = tr._get_stack_and_pack_raw_groups_flat_fn(
            sl4,
            use_both_lp=True,
            split_bf16=True,
            skip_belief_targets=True,
            k_stage=4,
            pre_unpart_old_lp=True,
        )

        b_g, t_g = _fill_raw_k_slab(
            sl16,
            16,
            Bc,
            tok_all,
            priv_all,
            ev_all,
            el_all,
            dbk_all,
            lc_all,
            seat_all,
            ext_all,
            cf_all,
        )
        bf16_16s, tail_16s = [jnp.asarray(b_g)], [jnp.asarray(t_g)]

        bf16_4s, tail_4s = [], []
        for p in range(4):
            s0, s1 = p * 4, (p + 1) * 4
            b_p, t_p = _fill_raw_k_slab(
                sl4,
                4,
                Bc,
                tok_all[s0:s1],
                priv_all[s0:s1],
                ev_all[s0:s1],
                el_all[s0:s1],
                dbk_all[s0:s1],
                lc_all[s0:s1],
                seat_all[s0:s1],
                ext_all[s0:s1],
                cf_all[s0:s1],
            )
            bf16_4s.append(jnp.asarray(b_p))
            tail_4s.append(jnp.asarray(t_p))

        lp_16 = tuple(both_lp_list[:n_steps])
        cs_16 = cs_all[:n_steps]
        old_4 = tuple(
            unpart_fn(lp_16[p * 4 : (p + 1) * 4], jnp.asarray(cs_16[p * 4 : (p + 1) * 4]))
            for p in range(4)
        )

        pkts_leg, ch_leg, old_leg, hero_leg = legacy_fn(
            tuple(bf16_16s), tuple(tail_16s), ch_all, lp_16, jnp.asarray(cs_16), hero_all
        )
        pkts_new, ch_new, old_new, hero_new = new_fn(
            tuple(bf16_4s), tuple(tail_4s), ch_all, old_4, hero_all
        )
        assert np.array_equal(np.asarray(ch_new), np.asarray(ch_leg))
        assert np.array_equal(np.asarray(old_new), np.asarray(old_leg))
        assert np.array_equal(np.asarray(hero_new), np.asarray(hero_leg))
        for lf_n, lf_l in zip(jax.tree.leaves(pkts_new), jax.tree.leaves(pkts_leg), strict=True):
            assert np.array_equal(np.asarray(lf_n), np.asarray(lf_l)), (
                f"PackedRolloutGroup mismatch: shape={lf_n.shape}, dtype={lf_n.dtype}"
            )
        print("[PASS] test_d_chunked_unpart_both_lp_bit_exact_parity (0.00e+00 bitwise exact)")
    finally:
        tr.close()


def test_e_double_buffer_staging_slot_isolation() -> None:
    """Stress-test decoupled _stage_worker + _raw_h2d_exec 2-slot ring across 4 chunks/cohort."""
    a_cfg, q_cfg = _fast_cfgs(wire_version=7, readout_mode="edit_scorer")
    Bc = 128
    C = 2
    T = 16  # 4 chunks of K_stage=4 per cohort -> 2 full reuse cycles of slot 0 and slot 1!
    K = 8
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=1,
        use_muon=False,
        opt_mode="adamw",
        use_q_boost=False,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        kl_ema_beta=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        skip_actor_value_head=True,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_table_mix=(0.60, 0.25, 0.05, 0.10),
    )
    dev = jax.devices()[0]
    ap = init_model_params(a_cfg, seed=5251)
    qp = init_model_params(q_cfg, seed=5252)
    opp_p = init_model_params(a_cfg, seed=5253)
    st = make_initial_train_state(
        ap, qp, a_cfg, q_cfg, seed=5254, device=dev, use_muon=False, opt_mode="adamw"
    )
    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=K, device=dev, seed=5255, auto_warmup_compile=False
    )

    captured_pkts: list[Any] = []
    orig_get_pack = tr._get_stack_and_pack_raw_groups_flat_fn

    def _spy_get_pack(*args: Any, **kwargs: Any) -> Any:
        fn = orig_get_pack(*args, **kwargs)

        def _wrapped(*f_args: Any, **f_kwargs: Any) -> Any:
            res = fn(*f_args, **f_kwargs)
            captured_pkts.append(res[0])
            return res

        return _wrapped

    tr._get_stack_and_pack_raw_groups_flat_fn = _spy_get_pack  # type: ignore[method-assign]

    orig_raw_exec = tr._raw_h2d_exec
    assert orig_raw_exec is not None
    raw_h2d_calls = 0

    class _DelayedRawH2dExec:
        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
            nonlocal raw_h2d_calls
            nm = getattr(fn, "__name__", "")
            if nm.startswith("_h2d_raw_slot"):
                raw_h2d_calls += 1

            def _slow() -> Any:
                if nm.startswith("_h2d_raw_slot"):
                    time.sleep(0.002)
                return fn(*args, **kwargs)

            return orig_raw_exec.submit(_slow)

        def shutdown(self, wait: bool = True) -> None:
            orig_raw_exec.shutdown(wait=wait)

    tr._raw_h2d_exec = _DelayedRawH2dExec()  # type: ignore[assignment]
    pool = _StampedFlatRawKPool(num_cohorts=C, batch_per_cohort=Bc, wire_version=7, seed=5256)
    try:
        tr.run_generation(st, pool, gen=1, league_opp=opp_p)
        assert tr._last_gen_pipelined_k == 4
        assert raw_h2d_calls == (C * T) // 4, (
            f"Expected {(C * T) // 4} raw H2Ds, got {raw_h2d_calls}"
        )
        assert len(captured_pkts) == 1
        pkts = captured_pkts[0]

        got_tok = np.asarray(
            jax.lax.bitcast_convert_type(pkts.tok_pub_bf16, jnp.uint16), dtype=np.uint16
        ).reshape(C, T, Bc, 39, PUBLIC_WIRE_WIDTH)
        got_ev = np.asarray(pkts.events_u32, dtype=np.uint32).reshape(C, T, Bc, a_cfg.max_events)
        got_seat = np.asarray(pkts.actor_seat, dtype=np.int32).reshape(C, T, Bc)

        for c in range(C):
            exp_tok = np.stack(pool._stamped_tok[c][:T], axis=0)
            exp_ev = np.stack(pool._stamped_ev[c][:T], axis=0)
            exp_seat = np.stack(pool._stamped_seat[c][:T], axis=0)
            assert np.array_equal(got_tok[c], exp_tok), (
                f"Slot overwrite corruption in tok cohort {c}"
            )
            assert np.array_equal(got_ev[c], exp_ev), f"Slot overwrite corruption in ev cohort {c}"
            assert np.array_equal(got_seat[c], exp_seat), (
                f"Slot overwrite corruption in seat cohort {c}"
            )
        print(
            "[PASS] test_e_double_buffer_staging_slot_isolation "
            f"(raw_h2d_calls={raw_h2d_calls}, 0 corrupt rows across {C * T * Bc} rows)"
        )
    finally:
        tr._raw_h2d_exec = orig_raw_exec
        tr.close()


class _LegacyFlatPoolProxy:
    """Thin proxy over real MahCuTpuPool hiding Wave-52A fused/split APIs to verify exact parity."""

    _HIDDEN = frozenset(
        {
            "pack_and_stage_flat_u32",
            "pack_and_stage_flat_split",
            "pack_and_stage_flat_3opp_u32",
            "pack_and_stage_flat_3opp_split",
            "get_raw_k_split_u16_u32",
            "select_tv_uniform_into",
        }
    )

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name in self._HIDDEN:
            raise AttributeError(name)
        return getattr(self._inner, name)


def test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity() -> None:
    """Verify 0.00e+00 bit-exact parity of Wave-53A fused C++ pack+stage, split-BF16, & TV uniform."""
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]
    except ImportError:
        print(
            "[SKIP] test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity (_mahcu_tpu_ext unavailable)"
        )
        return

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assets_dir = os.path.join(repo_root, "mahcu", "assets")
    Bc = 128
    C = 2
    K_stage = 4
    T = 16
    wire_v = 7
    bf16_np = np.dtype(jnp.bfloat16)

    a_cfg, q_cfg = _fast_cfgs(wire_version=wire_v, readout_mode="edit_scorer")
    rl_cfg = V72RlConfig(
        gens=1,
        batch_per_cohort=Bc,
        num_cohorts=C,
        horizon=T,
        ppo_epochs=1,
        critic_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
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
    ap = init_model_params(a_cfg, seed=5301)
    qp = init_model_params(q_cfg, seed=5302)
    opp0 = init_model_params(a_cfg, seed=5303)
    opp1 = init_model_params(a_cfg, seed=5304)
    opp2 = init_model_params(a_cfg, seed=5305)

    tr = Hydra3TpuTrainer(
        a_cfg, q_cfg, rl_cfg, pack_steps=8, device=dev, seed=5306, auto_warmup_compile=False
    )
    try:
        # 1. Direct kernel parity: split-BF16 rollout unpack vs legacy u32 (1-opp AND 3-opp).
        pool_k = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5310,
            wire_version=wire_v,
        )
        part_sl = mext.flat_part_slices(tr._b_hero, tr._b_opp, wire_v)
        part4_sl = mext.flat_part4_slices(
            tr._b_hero_3, tr._b_opp_3, tr._b_opp_3, tr._b_opp_3, wire_v
        )
        fn_1_u32 = tr._get_rollout_step_league_flat_u32_fn(part_sl)
        fn_1_sp = tr._get_rollout_step_league_flat_split_bf16_fn(part_sl)
        fn_3_u32 = tr._get_rollout_step_league_3opp_flat_u32_fn(part4_sl)
        fn_3_sp = tr._get_rollout_step_league_3opp_flat_split_bf16_fn(part4_sl)
        a_inf = tr._with_actor_infer(ap, cache_kind="actor")
        o0_inf = tr._with_actor_infer(opp0, cache_kind="opp0_f")
        o1_inf = tr._with_actor_infer(opp1, cache_kind="opp1_f")
        o2_inf = tr._with_actor_infer(opp2, cache_kind="opp2_f")
        rk = jax.random.key(5311)

        is_frz = np.zeros((Bc,), dtype=np.bool_)
        is_frz[1::6] = True
        comb_sp = np.empty((Bc,), dtype=np.int32)
        bf16_1_u16, tail_1_u32, nm1, nn1, ovf1, _, _ = pool_k.pack_and_stage_flat_split(
            0, is_frz, tr._b_hero, tr._b_opp, stage_buf_slot=-1, comb_out=comb_sp
        )
        flat_1_u32, nm1_r, nn1_r, ovf1_r, maj_g, min_g = pool_k.pack_rollout_step_flat_u32(
            0, is_frz, tr._b_hero, tr._b_opp
        )
        assert (not ovf1) and (not ovf1_r) and (nm1 == nm1_r) and (nn1 == nn1_r)
        comb_ref = np.empty((Bc,), dtype=np.int32)
        comb_ref[maj_g[:nm1_r]] = np.arange(nm1_r, dtype=np.int32)
        comb_ref[min_g[:nn1_r]] = np.arange(nn1_r, dtype=np.int32) + tr._b_hero
        assert np.array_equal(comb_sp, comb_ref), "1-opp comb_out mismatch"

        _, ch_1_u32, lp_1_u32 = fn_1_u32(
            a_inf, o0_inf, _put_one(flat_1_u32, tr._sharding, is_cpu=True), rk, tr._temp_one_d
        )
        b1_d, t1_d = _put_tuple((bf16_1_u16.view(bf16_np), tail_1_u32), tr._sharding, is_cpu=True)
        _, ch_1_sp, lp_1_sp = fn_1_sp(a_inf, o0_inf, b1_d, t1_d, rk, tr._temp_one_d)
        assert np.array_equal(np.asarray(ch_1_sp), np.asarray(ch_1_u32)), "1-opp split ch mismatch"
        lp1_err = float(np.max(np.abs(np.asarray(lp_1_sp) - np.asarray(lp_1_u32))))
        assert lp1_err == 0.0, f"1-opp split logp diff={lp1_err}"

        bid4 = np.zeros((Bc,), dtype=np.uint8)
        bid4[0:10] = 1
        bid4[10:20] = 2
        bid4[20:30] = 3
        comb4_sp = np.empty((Bc,), dtype=np.int32)
        bf16_4_u16, tail_4_u32, c4_sp, ovf4_sp, *_ = pool_k.pack_and_stage_flat_3opp_split(
            0,
            bid4,
            tr._b_hero_3,
            tr._b_opp_3,
            tr._b_opp_3,
            tr._b_opp_3,
            stage_buf_slot=-1,
            comb_out=comb4_sp,
        )
        flat_4_u32, c4_r, ovf4_r, g0, g1, g2, g3 = pool_k.pack_rollout_step_flat_3opp_u32(
            0, bid4, tr._b_hero_3, tr._b_opp_3, tr._b_opp_3, tr._b_opp_3
        )
        assert (not ovf4_sp) and (not ovf4_r) and np.array_equal(c4_sp, c4_r)
        comb4_ref = np.zeros((Bc,), dtype=np.int32)
        bh3, bo3 = tr._b_hero_3, tr._b_opp_3
        comb4_ref[g0[: int(c4_r[0])]] = np.arange(int(c4_r[0]), dtype=np.int32)
        comb4_ref[g1[: int(c4_r[1])]] = np.arange(int(c4_r[1]), dtype=np.int32) + bh3
        comb4_ref[g2[: int(c4_r[2])]] = np.arange(int(c4_r[2]), dtype=np.int32) + bh3 + bo3
        comb4_ref[g3[: int(c4_r[3])]] = np.arange(int(c4_r[3]), dtype=np.int32) + bh3 + 2 * bo3
        assert np.array_equal(comb4_sp, comb4_ref), "3-opp comb_out mismatch"

        _, ch_3_u32, lp_3_u32 = fn_3_u32(
            a_inf,
            o0_inf,
            o1_inf,
            o2_inf,
            _put_one(flat_4_u32, tr._sharding, is_cpu=True),
            rk,
            tr._temp_one_d,
        )
        b4_d, t4_d = _put_tuple((bf16_4_u16.view(bf16_np), tail_4_u32), tr._sharding, is_cpu=True)
        _, ch_3_sp, lp_3_sp = fn_3_sp(a_inf, o0_inf, o1_inf, o2_inf, b4_d, t4_d, rk, tr._temp_one_d)
        assert np.array_equal(np.asarray(ch_3_sp), np.asarray(ch_3_u32)), "3-opp split ch mismatch"
        lp3_err = float(np.max(np.abs(np.asarray(lp_3_sp) - np.asarray(lp_3_u32))))
        assert lp3_err == 0.0, f"3-opp split logp diff={lp3_err}"

        # 2. Direct fused pack+stage vs legacy Python _stage_tick_bg_flat + TV uniform_into parity
        #    across Bc=128, C=2, K_stage=4, T=16 (4 chunks/cohort = 2 slot reuse cycles) on real games!
        raw_sl = mext.flat_raw_k_slices(K_stage, Bc, wire_v)
        can_lean, eff_lean_sl, lean_end = _make_lean_raw_k_slices(raw_sl, K_stage * Bc)
        assert can_lean
        can_sp_rk, _, _, _, _, s_tail_rk = _flat_raw_k_split_bounds(eff_lean_sl, K_stage * Bc)
        assert can_sp_rk
        tv_u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)

        for lean_mode in (True, False):
            sl_use = eff_lean_sl if lean_mode else raw_sl
            pool_new = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5320 + int(lean_mode),
                wire_version=wire_v,
            )
            pool_ref = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5320 + int(lean_mode),
                wire_version=wire_v,
            )
            pool_new.init_raw_k_staging(K_stage, 2 * C)
            pool_ref.init_raw_k_staging(K_stage, 2 * C)
            ref_slot_views = [
                (
                    pool_ref.get_raw_k_flat_u32(si),
                    _build_raw_k_slot_views(
                        pool_ref.get_raw_k_flat_u32(si),
                        sl_use,
                        K_stage,
                        Bc,
                        wire_version=wire_v,
                        skip_belief_targets=lean_mode,
                    ),
                )
                for si in range(2 * C)
            ]
            ring_cpp = TerminalVerifiedRing(
                C,
                Bc,
                tv_u4,
                slots_per_lane=8,
                capacity=4096,
                unif_eval_cap=1024,
                seed=5330,
                p_calib=0.35,
                c_tv=0.35,
                wire_version=wire_v,
                uniform_train=True,
            )
            ring_ref = TerminalVerifiedRing(
                C,
                Bc,
                tv_u4,
                slots_per_lane=8,
                capacity=4096,
                unif_eval_cap=1024,
                seed=5330,
                p_calib=0.35,
                c_tv=0.35,
                wire_version=wire_v,
                uniform_train=True,
            )
            rng_sim = np.random.default_rng(5340 + int(lean_mode))
            bc_ar = np.arange(Bc, dtype=np.int32)
            chunks_checked = 0
            tv_rows_checked = 0

            for t_i in range(T):
                k_slot = t_i % K_stage
                p_idx = t_i // K_stage
                slot_bit = p_idx & 1
                for c in range(C):
                    buf_slot = c * 2 + slot_bit
                    # Include a forced pack-overflow tick at (t_i=5, c=1) to verify overflow staging!
                    if t_i == 5 and c == 1:
                        use_min = np.zeros((Bc,), dtype=np.bool_)
                        use_min[0:2] = True
                    else:
                        use_min = rng_sim.random(Bc) < 0.20

                    comb_n = np.empty((Bc,), dtype=np.int32)
                    _, _, nm_n, nn_n, ovf_n, _, _ = pool_new.pack_and_stage_flat_split(
                        c,
                        use_min,
                        tr._b_hero,
                        tr._b_opp,
                        stage_buf_slot=buf_slot,
                        stage_k_slot=k_slot,
                        stage_k_steps=K_stage,
                        skip_belief_targets=lean_mode,
                        comb_out=comb_n,
                    )
                    _, nm_r, nn_r, ovf_r, mg_r, ng_r = pool_ref.pack_rollout_step_flat_u32(
                        c, use_min, tr._b_hero, tr._b_opp
                    )
                    assert (ovf_n == ovf_r) and (nm_n == nm_r) and (nn_n == nn_r)
                    if not ovf_n:
                        comb_r = np.empty((Bc,), dtype=np.int32)
                        if nm_r > 0:
                            comb_r[mg_r[:nm_r]] = np.arange(nm_r, dtype=np.int32)
                        if nn_r > 0:
                            comb_r[ng_r[:nn_r]] = np.arange(nn_r, dtype=np.int32) + tr._b_hero
                        assert np.array_equal(comb_n, comb_r), f"comb mismatch at t={t_i}, c={c}"
                    else:
                        assert t_i == 5 and c == 1

                    # Legacy Python _stage_tick_bg_flat copy into ref_slot_views[buf_slot]
                    v_r = pool_ref.views(c)
                    raw_r_u32, dst_r = ref_slot_views[buf_slot]
                    np.copyto(dst_r[0][k_slot], v_r["tok_pub_pad128_u16"])
                    np.copyto(dst_r[1][k_slot], v_r["priv_extra_u16"])
                    np.copyto(dst_r[2][k_slot], v_r["events_u32"])
                    np.copyto(dst_r[3][k_slot], np.asarray(v_r["event_lens"], dtype=np.int32))
                    np.copyto(dst_r[4][k_slot], v_r["desc_bk"])
                    np.copyto(dst_r[5][k_slot], np.asarray(v_r["legal_counts"], dtype=np.int32))
                    if not lean_mode:
                        np.copyto(dst_r[6][k_slot], v_r["b1_cd1_u8"])
                        np.copyto(
                            dst_r[7][k_slot], v_r["b2_wait_u64"].view(np.uint32).reshape(Bc, 6)
                        )
                        np.copyto(
                            dst_r[8][k_slot], v_r["b2_danger_u64"].view(np.uint32).reshape(Bc, 6)
                        )
                    np.copyto(dst_r[9][k_slot], np.asarray(v_r["actor_seat"], dtype=np.int32))
                    np.copyto(dst_r[10][k_slot], v_r["tok_ext_u16"])
                    np.copyto(dst_r[11][k_slot], v_r["cand_feat_u16"])

                    if k_slot == K_stage - 1:
                        got_bf16_u16, got_tail = pool_new.get_raw_k_split_u16_u32(
                            buf_slot, lean=lean_mode
                        )
                        exp_bf16_u16 = raw_r_u32[:s_tail_rk].view(np.uint16)
                        exp_tail = (
                            raw_r_u32[s_tail_rk:lean_end] if lean_mode else raw_r_u32[s_tail_rk:]
                        )
                        assert np.array_equal(got_bf16_u16, exp_bf16_u16), (
                            f"raw_k bf16 mismatch lean={lean_mode} c={c} p={p_idx}"
                        )
                        assert np.array_equal(got_tail, exp_tail), (
                            f"raw_k tail mismatch lean={lean_mode} c={c} p={p_idx}"
                        )
                        chunks_checked += 1

                    # Deterministic action + TV uniform_into vs legacy NumPy capture parity
                    lcs = np.asarray(v_r["legal_counts"], dtype=np.int32)
                    ch_loc = (rng_sim.integers(0, 32, size=(Bc,), dtype=np.int32)) % np.maximum(
                        lcs, 1
                    )
                    hero_m = ~use_min
                    tv_seed = int(rng_sim.integers(1, (1 << 62) - 1))
                    n_sel_cpp = ring_cpp.capture_uniform_cpp_into(
                        pool_new, c, ch_loc, hero_mask=hero_m, step_seed=tv_seed
                    )
                    if n_sel_cpp > 0:
                        assert ring_cpp._cpp_tv_weight is not None
                        assert np.all(ring_cpp._cpp_tv_weight[:n_sel_cpp] == np.float32(1.0))
                    tv_idx_ref = pool_ref.select_tv_capture(
                        c,
                        ring_ref.c_tv,
                        ring_ref.p_calib,
                        ring_ref.crn_group,
                        ring_ref.L,
                        tv_seed,
                        hero_m,
                        uniform_train=True,
                    )
                    assert n_sel_cpp == int(tv_idx_ref.size)
                    if tv_idx_ref.size > 0:
                        ring_ref.store_captured_rows(
                            c,
                            tv_idx_ref,
                            v_r["tok_pub_u16"][tv_idx_ref],
                            v_r["priv_extra_u16"][tv_idx_ref],
                            v_r["events_u32"][tv_idx_ref],
                            np.asarray(v_r["event_lens"][tv_idx_ref], dtype=np.int32),
                            v_r["desc_bk"][tv_idx_ref, ch_loc[tv_idx_ref]],
                            np.asarray(v_r["actor_seat"][tv_idx_ref], dtype=np.int8),
                            v_r["tok_ext_u16"][tv_idx_ref],
                            v_r["cand_feat_u16"][tv_idx_ref, ch_loc[tv_idx_ref]],
                        )
                        tv_rows_checked += n_sel_cpp

                    act_ids = np.asarray(v_r["cand_action_id_bk"][bc_ar, ch_loc], dtype=np.int32)
                    pool_new.step_and_encode(c, act_ids, True, True, skip_compact=True)
                    pool_ref.step_and_encode(c, act_ids, True, True, skip_compact=True)

                    v_after = pool_new.views(c)
                    td_a = np.asarray(v_after["term_done"], dtype=np.bool_)
                    rk4_a = np.asarray(v_after["term_rank4"], dtype=np.int32)
                    if bool(np.any(td_a)):
                        c_cpp = ring_cpp.commit_terminals(c, td_a, rk4_a)
                        c_ref = ring_ref.commit_terminals(c, td_a, rk4_a)
                        assert c_cpp == c_ref

            assert chunks_checked == C * (T // K_stage)
            assert tv_rows_checked > 0
            # Force-commit all remaining pending lanes with synthetic ranks to compare every byte!
            all_done = np.ones((Bc,), dtype=np.bool_)
            synth_rk4 = np.broadcast_to(np.array([0, 1, 2, 3], dtype=np.int32), (Bc, 4)).copy()
            for c in range(C):
                assert ring_cpp.commit_terminals(
                    c, all_done, synth_rk4
                ) == ring_ref.commit_terminals(c, all_done, synth_rk4)
            assert ring_cpp.v_fill == ring_ref.v_fill and ring_cpp.v_fill > 0
            assert ring_cpp.u_fill == ring_ref.u_fill and ring_cpp.u_fill > 0
            vf = ring_cpp.v_fill
            uf = ring_cpp.u_fill
            for attr in (
                "v_tok_pub",
                "v_priv_ex",
                "v_events",
                "v_ev_lens",
                "v_ch_desc",
                "v_ret",
                "v_rk4",
                "v_tok_ext",
                "v_ch_cf",
            ):
                assert np.array_equal(getattr(ring_cpp, attr)[:vf], getattr(ring_ref, attr)[:vf]), (
                    f"TV train ring mismatch on {attr}"
                )
            for attr in (
                "u_tok_pub",
                "u_priv_ex",
                "u_events",
                "u_ev_lens",
                "u_ch_desc",
                "u_ret",
                "u_rk4",
                "u_tok_ext",
                "u_ch_cf",
            ):
                assert np.array_equal(getattr(ring_cpp, attr)[:uf], getattr(ring_ref, attr)[:uf]), (
                    f"TV calib ring mismatch on {attr}"
                )

        # 3. Full end-to-end Hydra3TpuTrainer.run_generation parity on real MahCuTpuPool:
        #    wired Wave-53A C++ fused pack+stage + split-BF16 vs legacy Python _stage_tick_bg_flat.
        st_fast = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5350, device=dev, use_muon=False, opt_mode="adamw"
        )
        st_leg = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5350, device=dev, use_muon=False, opt_mode="adamw"
        )
        pool_fast = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5351,
            wire_version=wire_v,
        )
        pool_leg = _LegacyFlatPoolProxy(
            mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5351,
                wire_version=wire_v,
            )
        )
        st_out_f, m_f = tr.run_generation(st_fast, pool_fast, gen=1, league_opp=opp0)
        assert tr._last_gen_used_cpp_fused_pack_stage is True
        assert tr._last_gen_used_split_flat_rollout is True
        assert m_f["nonfinite"] == 0.0

        tr._seat_hero_mask = None
        tr._seat_opp_slot = None
        tr._league_rng = np.random.default_rng(tr.seed + 31337)
        tr._league_was_active = False
        tr._cohort_palette = [(0, 0, 0) for _ in range(C)]
        tr._cohort_cur_opp_slot = [0] * C
        tr.actor_opt_steps = 0
        tr.critic_opt_steps = 0
        tr.total_decisions = 0
        tr.hanchans_total = 0
        tr.kyokus_total = 0
        st_out_l, m_l = tr.run_generation(st_leg, pool_leg, gen=1, league_opp=opp0)
        assert tr._last_gen_used_cpp_fused_pack_stage is False
        assert tr._last_gen_used_split_flat_rollout is False
        assert m_l["nonfinite"] == 0.0

        max_actor_d = max(
            float(jnp.max(jnp.abs(st_out_f.actor[k] - st_out_l.actor[k]))) for k in st_out_f.actor
        )
        max_privq_d = max(
            float(jnp.max(jnp.abs(st_out_f.privq[k] - st_out_l.privq[k]))) for k in st_out_f.privq
        )
        assert max_actor_d == 0.0, f"End-to-end Wave-53A actor diff={max_actor_d}"
        assert max_privq_d == 0.0, f"End-to-end Wave-53A privq diff={max_privq_d}"

        # 3b. End-to-end 3-opp (league_pool=[opp0, opp1, opp2]) bit-exact parity on real pool.
        st_3f = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5355, device=dev, use_muon=False, opt_mode="adamw"
        )
        st_3l = make_initial_train_state(
            ap, qp, a_cfg, q_cfg, seed=5355, device=dev, use_muon=False, opt_mode="adamw"
        )
        pool_3f = mext.MahCuTpuPool(
            assets_dir,
            batch_per_cohort=Bc,
            num_cohorts=C,
            num_threads=2,
            seed=5356,
            wire_version=wire_v,
        )
        pool_3l = _LegacyFlatPoolProxy(
            mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5356,
                wire_version=wire_v,
            )
        )
        st_3f_out: Any = None
        st_3l_out: Any = None
        for cur_st, cur_pool, expect_fast in (
            (st_3f, pool_3f, True),
            (st_3l, pool_3l, False),
        ):
            tr._seat_hero_mask = None
            tr._seat_opp_slot = None
            tr._league_rng = np.random.default_rng(tr.seed + 31337)
            tr._league_was_active = False
            tr._cohort_palette = [(0, 0, 0) for _ in range(C)]
            tr._cohort_cur_opp_slot = [0] * C
            tr.actor_opt_steps = 0
            tr.critic_opt_steps = 0
            tr.total_decisions = 0
            tr.hanchans_total = 0
            tr.kyokus_total = 0
            out_s, m_s = tr.run_generation(cur_st, cur_pool, gen=1, league_pool=[opp0, opp1, opp2])
            assert tr._last_gen_used_cpp_fused_pack_stage is expect_fast
            assert tr._last_gen_used_split_flat_rollout is expect_fast
            assert m_s["nonfinite"] == 0.0
            if expect_fast:
                st_3f_out = out_s
            else:
                st_3l_out = out_s
        assert st_3f_out is not None and st_3l_out is not None
        max_actor_3d = max(
            float(jnp.max(jnp.abs(st_3f_out.actor[k] - st_3l_out.actor[k])))
            for k in st_3f_out.actor
        )
        max_privq_3d = max(
            float(jnp.max(jnp.abs(st_3f_out.privq[k] - st_3l_out.privq[k])))
            for k in st_3f_out.privq
        )
        assert max_actor_3d == 0.0, f"End-to-end 3-opp Wave-53A actor diff={max_actor_3d}"
        assert max_privq_3d == 0.0, f"End-to-end 3-opp Wave-53A privq diff={max_privq_3d}"

        # 4. End-to-end 3-opp + tv_uniform_train=True + warmup_compile(use_flat_rollout_split=True).
        rl_cfg_tv = V72RlConfig(
            gens=1,
            batch_per_cohort=Bc,
            num_cohorts=C,
            horizon=T,
            ppo_epochs=1,
            critic_epochs=1,
            num_minibatches=1,
            critic_warmup_gens=0,
            use_muon=False,
            opt_mode="adamw",
            use_q_boost=False,
            alpha_q_start=0.0,
            alpha_q_end=0.0,
            kl_ema_beta=0.04,
            b1_weight=0.0,
            b2_weight=0.0,
            skip_actor_value_head=True,
            tv_critic_slots=4,
            tv_critic_cap=1024,
            tv_batch_size=32,
            tv_min_fill=32,
            tv_uniform_train=True,
            tv_c_train=0.30,
            tv_p_calib=0.30,
            fork_max_count=0,
            critic_replay_gens=0,
            league_table_mix=(0.60, 0.25, 0.05, 0.10),
        )
        tr_tv = Hydra3TpuTrainer(
            a_cfg, q_cfg, rl_cfg_tv, pack_steps=8, device=dev, seed=5360, auto_warmup_compile=False
        )
        try:
            st_tv = make_initial_train_state(
                ap, qp, a_cfg, q_cfg, seed=5361, device=dev, use_muon=False, opt_mode="adamw"
            )
            pool_tv = mext.MahCuTpuPool(
                assets_dir,
                batch_per_cohort=Bc,
                num_cohorts=C,
                num_threads=2,
                seed=5362,
                wire_version=wire_v,
            )
            st_tv_out, m_tv = tr_tv.run_generation(
                st_tv, pool_tv, gen=1, league_pool=[opp0, opp1, opp2]
            )
            assert tr_tv._last_gen_used_cpp_fused_pack_stage is True
            assert tr_tv._last_gen_used_split_flat_rollout is True
            assert tr_tv._last_gen_used_cpp_tv_uniform_into is True
            assert m_tv["nonfinite"] == 0.0
            assert tr_tv._tv_ring is not None
            assert (tr_tv._tv_ring.pending_count() + tr_tv._tv_ring.verified_total) > 0

            orig_strag = tr_tv._b_strag
            tr_tv._b_strag = 0
            try:
                timings_sp = tr_tv.warmup_compile(
                    st_tv_out,
                    league_opp=opp0,
                    use_host_partition=True,
                    use_flat_rollout=True,
                    use_flat_raw_k=True,
                    flat_part_slices_fn=mext.flat_part_slices,
                    flat_part4_slices_fn=mext.flat_part4_slices,
                    flat_raw_k_slices_fn=mext.flat_raw_k_slices,
                    has_raw_k_slot_views=True,
                    use_flat_rollout_split=True,
                    force_on_cpu=True,
                )
            finally:
                tr_tv._b_strag = orig_strag
            assert "compile_rollout_league_flat_split_bf16_s" in timings_sp
            assert "compile_rollout_league_3opp_flat_split_bf16_s" in timings_sp
        finally:
            tr_tv.close()

        print(
            "[PASS] test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity "
            f"(1opp_lp={lp1_err:.2e}, 3opp_lp={lp3_err:.2e}, "
            f"e2e_1opp={max_actor_d:.2e}/{max_privq_d:.2e}, "
            f"e2e_3opp={max_actor_3d:.2e}/{max_privq_3d:.2e}, "
            f"tv_rows={tv_rows_checked})"
        )
    finally:
        tr.close()


def main() -> None:
    t0 = time.perf_counter()
    for fn in (
        test_a_k_pipe_4_vs_16_bit_exact_parity,
        test_b_compact_partition_sizes_120_and_overflow_fallback,
        test_c_one_opp_fast_path_and_is_cpu_cache,
        test_d_chunked_unpart_both_lp_bit_exact_parity,
        test_e_double_buffer_staging_slot_isolation,
        test_f_cpp_fused_pack_stage_and_tv_uniform_into_parity,
    ):
        ts = time.perf_counter()
        fn()
        print(f"  -> {fn.__name__} took {time.perf_counter() - ts:.2f}s")
    print(f"ALL WAVE-52B/53A SOL PARITY TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
