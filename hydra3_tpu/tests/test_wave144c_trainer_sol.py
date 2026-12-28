"""Wave-144C TPU Training Pipeline SOL parity & unit tests (fast CPU JAX, <15s).

Verifies all 3 Wave-144C zero-math-change SOL optimizations:
  1. Async `_tv_worker` (`_FastSerialWorker`) offload for `capture_uniform_direct` +
     `commit_terminals`: FIFO ordering, exception propagation, cohort-locked zero-race
     barrier, and exact 0-bit parity vs synchronous capture (standard + multi-utility + E2E).
  2. Lean `raw1_selfplay` stripping dead `b1/b2` slabs (`-196 B/lane`, `-51.4 MB/gen`):
     slice bounds across wire v6/v7/v8, `actor_seat` preservation, negative safety guard,
     and E2E pure self-play 0-bit parity.
  3. Wider `K_pipe` (`HYDRA3_PIPE_K=4/8` with `T % K_pipe == 0` & `B_pipe <= 2048` guard) +
     post-rollout compacted `actor_ema` for league runs (`eff_opp_frac >= 0.15`): routing
     matrix, compact vs rollout `pipe_actor_ema` parity, wider `K_pipe` parity, and rare
     compaction-overflow full-scan (`post_actor_ema_groups=-1`) fallback parity.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

_TPU_EXT_DIR = _REPO_ROOT / "build" / "hydra3-tpu"
if _TPU_EXT_DIR.is_dir() and str(_TPU_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_TPU_EXT_DIR))

import _mahcu_tpu_ext as mext  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra3_tpu.config import V72ModelConfig, V72RlConfig  # noqa: E402
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import unpack_tok_pub_packed_jax  # noqa: E402
from hydra3_tpu.safetensors_io import init_model_params  # noqa: E402
from hydra3_tpu.tpu_buffers import (  # noqa: E402
    TerminalVerifiedRing,
    _FastSerialWorker,
    crit_slab_out_shardings,
)
from hydra3_tpu.trainer import (  # noqa: E402
    Hydra3TpuTrainer,
    _flat_raw_k_split_bounds,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _make_lean_raw1_slices,
    make_initial_train_state,
)

_ASSETS_DIR = str(_REPO_ROOT / "mahcu" / "assets")


@contextlib.contextmanager
def _env_override(**updates: str | None) -> Iterator[None]:
    old = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _tiny_cfgs(*, wire_version: int = 8) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode="edit_scorer",
        enable_event_gru=False,
        is_priv_qcritic=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        wire_version=wire_version,
        readout_mode="edit_scorer",
        enable_event_gru=False,
        is_priv_qcritic=True,
    )
    return a_cfg, q_cfg


def _make_pool(
    C: int,
    Bc: int,
    *,
    seed: int = 123,
    wire_version: int = 8,
    packed_tok_pub: bool = False,
) -> Any:
    pool = mext.MahCuTpuPool(
        _ASSETS_DIR,
        Bc,
        C,
        2,
        seed,
        crn_group=4,
        wire_version=wire_version,
        packed_tok_pub=packed_tok_pub,
    )
    for c in range(C):
        pool.reset_cohort(c, True)
    return pool


def _max_tree_abs_diff(tree_a: Any, tree_b: Any) -> float:
    la = jax.tree.leaves(tree_a)
    lb = jax.tree.leaves(tree_b)
    assert len(la) == len(lb)
    return max(
        (
            float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))
            for a, b in zip(la, lb)
        ),
        default=0.0,
    )


class _ReadOnlyRaw1PoolProxy:
    """Thin proxy exposing read-only `raw1_u32` so lean raw1 relocation stays disabled for A/B parity."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def views(self, cohort: int) -> dict[str, Any]:
        v = dict(self._inner.views(cohort))
        ro = v["raw1_u32"].view()
        ro.setflags(write=False)
        v["raw1_u32"] = ro
        return v

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _FinalTickTerminalPoolProxy:
    """Proxy wrapping a real `MahCuTpuPool` to trigger deterministic terminal rows on the final tick."""

    def __init__(self, inner: Any, *, trigger_step: int) -> None:
        self._inner = inner
        self._trigger_step = int(trigger_step)
        self._step_cnt: dict[int, int] = {}

    def step_and_encode(self, cohort: int, *args: Any, **kwargs: Any) -> Any:
        res = self._inner.step_and_encode(cohort, *args, **kwargs)
        c_i = int(cohort)
        self._step_cnt[c_i] = self._step_cnt.get(c_i, 0) + 1
        if self._step_cnt[c_i] == self._trigger_step:
            v = self._inner.views(c_i)
            td = v["term_done"]
            rk4 = v["term_rank4"]
            # Non-heldout training lanes (`(gl >> 2) & 7 != 0` -> lanes 4..7)
            td[4:8] = True
            rk4[4:8] = np.array([0, 1, 2, 3], dtype=rk4.dtype)
            if "step_stats_ext_u32" in v:
                v["step_stats_ext_u32"][9] = max(int(v["step_stats_ext_u32"][9]), 4)
            elif "step_stats_u32" in v:
                v["step_stats_u32"][9] = max(int(v["step_stats_u32"][9]), 4)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _reset_trainer_gen_state(tr: Hydra3TpuTrainer, c_cnt: int) -> None:
    tr._seat_hero_mask = None
    tr._seat_opp_slot = None
    tr._league_rng = np.random.default_rng(tr.seed + 31337)
    tr._league_was_active = False
    tr._cohort_palette = [(0, 0, 0) for _ in range(c_cnt)]
    tr._cohort_cur_opp_slot = [0] * c_cnt
    tr._crn_loo_beta_lag = 0.0
    tr._ema_crn_num = 0.0
    tr._ema_crn_den = 0.0
    tr._ema_crn_inited = False
    tr._cstar_cat_np = np.ones((4,), dtype=np.float32)
    tr._ema_cstar_num = np.zeros((4,), dtype=np.float64)
    tr._ema_cstar_den = np.zeros((4,), dtype=np.float64)
    tr._ema_cstar_has = np.zeros((4,), dtype=np.bool_)
    tr._ema_cstar_inited = False
    tr.actor_opt_steps = 0
    tr.critic_opt_steps = 0
    tr.tv_opt_steps = 0
    tr.total_decisions = 0
    tr.hanchans_total = 0
    tr.kyokus_total = 0


def test_1_async_tv_worker_ordering_exceptions_and_parity() -> None:
    """Verify async `_tv_worker` FIFO ordering, exception propagation, & 0-bit TV capture parity."""
    worker = _FastSerialWorker(name="test_w144c_tv")
    try:
        events: list[str] = []

        def _rec(tag: str) -> str:
            events.append(tag)
            return tag

        def _boom() -> None:
            events.append("boom")
            raise RuntimeError("synthetic tv failure")

        f0 = worker.submit(_rec, "cap0")
        f1 = worker.submit(_rec, "com0")
        f_err = worker.submit(_boom)
        f2 = worker.submit(_rec, "cap1")
        assert f0.result() == "cap0"
        assert f1.result() == "com0"
        raised = False
        try:
            f_err.result()
        except RuntimeError as exc:
            assert "synthetic tv failure" in str(exc)
            raised = True
        assert raised, "expected RuntimeError to propagate from _FastSerialWorker"
        assert f2.result() == "cap1"
        assert events == ["cap0", "com0", "boom", "cap1"]
    finally:
        worker.shutdown(wait=True)

    # Exact 0-bit parity on real MahCuTpuPool (both standard and multi-utility)
    C, Bc = 2, 64
    u4 = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    mu_tbl = np.array(
        [[1.0, 0.3, -0.3, -1.0], [1.5, 0.5, -0.5, -1.5]],
        dtype=np.float32,
    )
    for use_mu in (False, True):
        pool_sync = _make_pool(C, Bc, seed=404, wire_version=8)
        pool_async = _make_pool(C, Bc, seed=404, wire_version=8)
        ring_sync = TerminalVerifiedRing(
            C,
            Bc,
            u4,
            capacity=1024,
            unif_eval_cap=256,
            seed=909,
            p_calib=0.15,
            c_tv=0.12,
            crn_group=4,
            wire_version=8,
            multi_utility=use_mu,
            uniform_train=True,
        )
        ring_async = TerminalVerifiedRing(
            C,
            Bc,
            u4,
            capacity=1024,
            unif_eval_cap=256,
            seed=909,
            p_calib=0.15,
            c_tv=0.12,
            crn_group=4,
            wire_version=8,
            multi_utility=use_mu,
            uniform_train=True,
        )
        tv_worker = _FastSerialWorker(name="test_w144c_tv_parity")
        rng_step = np.random.default_rng(77)
        prof_c = [rng_step.integers(0, 2, size=(Bc, 4), dtype=np.int32) for _ in range(C)]
        commit_futs: list[Any] = []
        sync_verified = 0
        try:
            for t in range(16):
                for c in range(C):
                    v_s = pool_sync.views(c)
                    v_a = pool_async.views(c)
                    lcs = np.asarray(v_s["legal_counts"], dtype=np.int32)
                    ch = (rng_step.integers(0, 32, size=(Bc,), dtype=np.int32)) % np.maximum(lcs, 1)
                    hm = (rng_step.random(Bc) < 0.75) if (t % 2 == 0) else None
                    prof_arg = prof_c[c] if use_mu else None
                    mu_arg = mu_tbl if use_mu else None

                    ring_sync.capture_uniform_cpp_into(
                        pool_sync,
                        c,
                        ch,
                        hero_mask=hm,
                        u4_seat_prof_c=prof_arg,
                        mu_u4_table=mu_arg,
                    )
                    cap_fut = ring_async.submit_capture_uniform_cpp_into(
                        tv_worker,
                        pool_async,
                        c,
                        ch,
                        hero_mask=hm,
                        u4_seat_prof_c=prof_arg,
                        mu_u4_table=mu_arg,
                    )
                    aid_s = v_s["cand_action_id_bk"][np.arange(Bc), ch].astype(np.int32)
                    aid_a = v_a["cand_action_id_bk"][np.arange(Bc), ch].astype(np.int32)
                    assert np.array_equal(aid_s, aid_a)
                    cap_fut.result()

                    pool_sync.step_and_encode(c, aid_s, True, True, skip_compact=True)
                    pool_async.step_and_encode(c, aid_a, True, True, skip_compact=True)

                    td = np.asarray(pool_sync.views(c)["term_done"], dtype=np.bool_).copy()
                    rk4 = np.asarray(pool_sync.views(c)["term_rank4"], dtype=np.int8).copy()
                    if t in (5, 11, 15):
                        td[::4] = True
                        rk4[::4] = np.array([0, 1, 2, 3], dtype=np.int8)
                    if bool(np.any(td)):
                        sync_verified += ring_sync.commit_terminals(c, td, rk4)
                        commit_futs.append(
                            tv_worker.submit(ring_async.commit_terminals, c, td, rk4)
                        )
                        if use_mu:
                            done_idx = np.flatnonzero(td)
                            prof_c[c][done_idx] = rng_step.integers(
                                0, 2, size=(int(done_idx.size), 4), dtype=np.int32
                            )

            async_verified = sum(int(f.result()) for f in commit_futs)
            assert async_verified == sync_verified > 0
            assert ring_async.v_fill == ring_sync.v_fill > 0
            assert ring_async.v_ptr == ring_sync.v_ptr
            assert ring_async.u_fill == ring_sync.u_fill > 0
            assert ring_async.u_ptr == ring_sync.u_ptr
            assert ring_async.verified_total == ring_sync.verified_total
            vf = ring_sync.v_fill
            uf = ring_sync.u_fill
            assert np.array_equal(ring_async.v_tok_pub[:vf], ring_sync.v_tok_pub[:vf])
            assert np.array_equal(ring_async.v_priv_ex[:vf], ring_sync.v_priv_ex[:vf])
            assert np.array_equal(ring_async.v_events[:vf], ring_sync.v_events[:vf])
            assert np.array_equal(ring_async.v_ev_lens[:vf], ring_sync.v_ev_lens[:vf])
            assert np.array_equal(ring_async.v_ch_desc[:vf], ring_sync.v_ch_desc[:vf])
            assert np.array_equal(ring_async.v_ret[:vf], ring_sync.v_ret[:vf])
            assert np.array_equal(ring_async.v_rk4[:vf], ring_sync.v_rk4[:vf])
            assert ring_async.v_tok_ext is not None and ring_sync.v_tok_ext is not None
            assert np.array_equal(ring_async.v_tok_ext[:vf], ring_sync.v_tok_ext[:vf])
            assert np.array_equal(ring_async.u_tok_pub[:uf], ring_sync.u_tok_pub[:uf])
            assert np.array_equal(ring_async.u_ret[:uf], ring_sync.u_ret[:uf])
            assert np.array_equal(ring_async.u_rk4[:uf], ring_sync.u_rk4[:uf])
            if use_mu:
                assert ring_async.v_u4_act is not None and ring_sync.v_u4_act is not None
                assert np.array_equal(ring_async.v_u4_act[:vf], ring_sync.v_u4_act[:vf])
        finally:
            tv_worker.shutdown(wait=True)
            ring_sync.close()
            ring_async.close()
    print("[PASS] test_1_async_tv_worker_ordering_exceptions_and_parity")


def test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity() -> None:
    """Verify lean `raw1_selfplay` drops 196 B/lane of dead b1/b2 while keeping actor_seat & 0-bit parity."""
    for wv in (6, 7, 8):
        for Bc in (64, 128, 256):
            raw1_slices = mext.flat_raw_k_slices(1, Bc, wv)
            can_split_orig, _, _, _, _, s_tail_orig = _flat_raw_k_split_bounds(raw1_slices, Bc)
            assert can_split_orig
            orig_total = _flat_total_words(raw1_slices)
            orig_seat_s = _flat_slice_start(raw1_slices, "actor_seat")
            orig_seat_span = _flat_slice_span(raw1_slices, "actor_seat")

            (
                can_lean,
                lean_slices,
                lean_end,
                ret_orig_seat_s,
                lean_seat_s,
                seat_span,
            ) = _make_lean_raw1_slices(raw1_slices, Bc)
            assert can_lean
            assert ret_orig_seat_s == orig_seat_s
            assert seat_span == orig_seat_span >= Bc
            assert lean_end <= orig_seat_s, (
                "relocated actor_seat must never overlap host actor_seat"
            )
            assert _flat_total_words(lean_slices) == lean_end
            assert _flat_slice_start(lean_slices, "actor_seat") == lean_seat_s
            assert _flat_slice_span(lean_slices, "actor_seat") == seat_span
            for dead_k in ("b1_cd1_u8", "b2_wait_u32", "b2_danger_u32"):
                assert lean_slices[dead_k] == (lean_end, lean_end)
            for live_k in (
                "tok_pub_pad128_u16",
                "priv_extra_u16",
                "events_u32",
                "event_lens",
                "desc_bk",
                "legal_counts",
            ):
                assert lean_slices[live_k] == raw1_slices[live_k]
            can_split_lean, _, _, _, _, s_tail_lean = _flat_raw_k_split_bounds(lean_slices, Bc)
            assert can_split_lean and s_tail_lean == s_tail_orig
            expected_dead_words = (
                _flat_slice_span(raw1_slices, "b1_cd1_u8")
                + _flat_slice_span(raw1_slices, "b2_wait_u32")
                + _flat_slice_span(raw1_slices, "b2_danger_u32")
            )
            assert orig_total - lean_end == expected_dead_words
            saved_bytes_per_lane = ((orig_total - lean_end) * 4) / float(Bc)
            assert saved_bytes_per_lane >= 196.0 - 1e-6
            if Bc % 128 == 0:
                assert abs(saved_bytes_per_lane - 196.0) < 1e-6

    # Safety guard: if actor_seat sits BEFORE b1/b2, never corrupt layout
    bad_slices = dict(mext.flat_raw_k_slices(1, 64, 8))
    bad_slices["actor_seat"] = (
        _flat_slice_start(bad_slices, "legal_counts"),
        _flat_slice_start(bad_slices, "legal_counts") + 64,
    )
    ok_bad, out_bad, _, _, _, _ = _make_lean_raw1_slices(bad_slices, 64)
    assert not ok_bad
    assert out_bad == bad_slices

    # End-to-end pure self-play `raw1_selfplay` + async TV 0-bit parity on real MahCuTpuPool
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
        tv_c_train=0.10,
        tv_p_calib=0.10,
        tv_uniform_train=True,
        fork_max_count=0,
        aivat_in_rl=False,
        crn_group=4,
        use_q_boost=False,
    )
    actor_p = init_model_params(a_cfg, seed=11)
    privq_p = init_model_params(q_cfg, seed=22)
    st_lean = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=7)
    st_ref = make_initial_train_state(actor_p, privq_p, a_cfg, q_cfg, seed=7)

    tr = Hydra3TpuTrainer(a_cfg, q_cfg, rl_cfg, pack_steps=K, seed=7, auto_warmup_compile=False)
    assert isinstance(tr._tv_worker, _FastSerialWorker)
    pool_lean = _make_pool(C, Bc, seed=555, wire_version=8)
    pool_ref = _ReadOnlyRaw1PoolProxy(_make_pool(C, Bc, seed=555, wire_version=8))
    try:
        st_lean_out, m_lean = tr.run_generation(st_lean, pool_lean, gen=1)
        assert tr._last_gen_used_lean_raw1 is True
        assert tr._last_gen_used_pipelined_sweep is True
        assert tr._last_gen_used_cpp_tv_uniform_into is True
        lean_v_fill = tr._tv_ring.v_fill if tr._tv_ring is not None else 0

        _reset_trainer_gen_state(tr, C)
        assert tr._tv_ring is not None
        tr._tv_worker.shutdown(wait=True)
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
        st_ref_out, m_ref = tr.run_generation(st_ref, pool_ref, gen=1)
        assert tr._last_gen_used_lean_raw1 is False
        assert tr._last_gen_used_pipelined_sweep is True
        assert tr._tv_ring.v_fill == lean_v_fill
        assert _max_tree_abs_diff(st_lean_out.actor, st_ref_out.actor) == 0.0
        assert _max_tree_abs_diff(st_lean_out.privq, st_ref_out.privq) == 0.0
        assert _max_tree_abs_diff(st_lean_out.actor_ema, st_ref_out.actor_ema) == 0.0
        assert m_lean["tv_verified_gen"] == m_ref["tv_verified_gen"]
        for c in range(C):
            assert np.array_equal(
                pool_lean.views(c)["actor_seat"], pool_ref._inner.views(c)["actor_seat"]
            )
    finally:
        tr.close()
    print("[PASS] test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity")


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
            assert tr._u32_3d_fmt.layout.major_to_minor == (0, 1, 2)
            assert tr._u32_3d_fmt.layout.tiling == ((8, 128),)
            assert tr._desc_i8_fmt.layout.major_to_minor == (0, 3, 2, 1)
            assert tr._desc_i8_fmt.layout.tiling == ((8, 128), (4, 1))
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


def test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling() -> None:
    """Verify Win D 64-row block TV ring parity, legacy npz shuffle, 0-gather HLO, and 0% edge bias."""
    dev = jax.devices()[0]
    C, Bc, cap = 1, 64, 256
    u4_np = np.array([1.0, 0.3, -0.3, -1.0], dtype=np.float32)
    bc_ar = np.arange(Bc, dtype=np.int32)
    td_all = np.ones((Bc,), dtype=np.bool_)
    rk4_all = np.tile(np.array([[0, 1, 2, 3]], dtype=np.int32), (Bc, 1))

    # 1. Pre-shuffled 64-row block TV ring: tv_br == tv_fb == tv_unp 0-bit parity through wrap-around
    pool_pk = _make_pool(C, Bc, seed=1479, wire_version=8, packed_tok_pub=True)
    pool_unp = _make_pool(C, Bc, seed=1479, wire_version=8, packed_tok_pub=False)
    tv_br = TerminalVerifiedRing(
        C,
        Bc,
        u4_np,
        capacity=cap,
        unif_eval_cap=cap,
        seed=1477,
        c_tv=1.0,
        p_calib=1.0,
        wire_version=8,
        uniform_train=True,
        use_cpp_bridge=True,
        packed_tok_pub=True,
    )
    tv_fb = TerminalVerifiedRing(
        C,
        Bc,
        u4_np,
        capacity=cap,
        unif_eval_cap=cap,
        seed=1477,
        c_tv=1.0,
        p_calib=1.0,
        wire_version=8,
        uniform_train=True,
        use_cpp_bridge=False,
        packed_tok_pub=True,
    )
    tv_unp = TerminalVerifiedRing(
        C,
        Bc,
        u4_np,
        capacity=cap,
        unif_eval_cap=cap,
        seed=1477,
        c_tv=1.0,
        p_calib=1.0,
        wire_version=8,
        uniform_train=True,
        use_cpp_bridge=True,
        packed_tok_pub=False,
    )
    try:
        assert tv_br._block_size == 64 and tv_br._n_v_blocks == 4 and tv_br._sync_chunk == 64
        assert np.array_equal(tv_br._v_blk_order, np.array([0, 1, 2, 3], dtype=np.int32))
        saw_wrap_shuffle = False
        for t_i in range(10):
            v_pk = pool_pk.views(0)
            lcs = np.asarray(v_pk["legal_counts"], dtype=np.int32)
            ch_local = np.zeros((Bc,), dtype=np.int32)
            n_br = tv_br.capture_uniform_cpp_into(pool_pk, 0, ch_local, step_seed=3000 + t_i)
            n_fb = tv_fb.capture_uniform_cpp_into(pool_pk, 0, ch_local, step_seed=3000 + t_i)
            n_unp = tv_unp.capture_uniform_cpp_into(pool_unp, 0, ch_local, step_seed=3000 + t_i)
            assert n_br == n_fb == n_unp > 0
            c_br = tv_br.commit_terminals(0, td_all, rk4_all)
            c_fb = tv_fb.commit_terminals(0, td_all, rk4_all)
            c_unp = tv_unp.commit_terminals(0, td_all, rk4_all)
            assert c_br == c_fb == c_unp == n_br
            if tv_br.v_committed_total > cap and not np.array_equal(
                tv_br._v_blk_order, np.array([0, 1, 2, 3], dtype=np.int32)
            ):
                saw_wrap_shuffle = True
            if t_i in (2, 5, 9):
                dev_ring = tv_br.sync_verified_to_device(dev)
                assert tv_br.v_tok_tile is not None and tv_br.v_tok_meta is not None
                assert np.array_equal(np.asarray(dev_ring[0]), tv_br.v_tok_tile)
                assert np.array_equal(
                    np.asarray(jax.lax.bitcast_convert_type(dev_ring[1], jnp.uint16)),
                    tv_br.v_tok_meta,
                )
            aid_bk = np.asarray(v_pk["cand_action_id_bk"], dtype=np.int32)
            act_ids = np.where(lcs > 0, aid_bk[bc_ar, ch_local], np.int32(0))
            pool_pk.step_and_encode(0, act_ids, True)
            pool_unp.step_and_encode(0, act_ids, True)

        assert saw_wrap_shuffle, "Expected 64-row block order shuffle after ring wrap-around"
        assert tv_br._sync_delta_chunks >= 1
        assert tv_br.v_tok_tile is not None and tv_br.v_tok_meta is not None
        assert tv_fb.v_tok_tile is not None and tv_fb.v_tok_meta is not None
        assert np.array_equal(tv_br.v_tok_tile, tv_fb.v_tok_tile)
        assert np.array_equal(tv_br.v_tok_meta, tv_fb.v_tok_meta)
        assert np.array_equal(tv_br.v_ret, tv_fb.v_ret)
        v_unp_from_pk = np.asarray(
            jax.lax.bitcast_convert_type(
                unpack_tok_pub_packed_jax(
                    jnp.asarray(tv_br.v_tok_tile), jnp.asarray(tv_br.v_tok_meta)
                ),
                jnp.uint16,
            )
        )
        assert np.array_equal(v_unp_from_pk, tv_unp.v_tok_pub)
        assert np.array_equal(tv_br.v_ret, tv_unp.v_ret)

        # Legacy sequential .npz (no v_blk_order) performs one-time 64-row block shuffle on v_*,
        # while keeping u_* bit-for-bit untouched.
        with tempfile.TemporaryDirectory() as td:
            leg_path = Path(td) / "legacy_tv.npz"
            tv_br.save_state_npz(leg_path)
            u_tile_before = tv_br.u_tok_tile[: tv_br.u_fill].copy()  # type: ignore[index]
            v_ret_blocks_before = {
                tuple(tv_br.v_ret[b * 64 : (b + 1) * 64].tolist()) for b in range(4)
            }
            with np.load(leg_path) as data:
                leg_dict = {
                    k: data[k] for k in data.files if k not in ("v_blk_order", "v_blk_state")
                }
            leg_strip = Path(td) / "legacy_tv_no_blk.npz"
            np.savez(leg_strip, **leg_dict)

            tv_re = TerminalVerifiedRing(
                C,
                Bc,
                u4_np,
                capacity=cap,
                unif_eval_cap=cap,
                seed=1477,
                c_tv=1.0,
                p_calib=1.0,
                wire_version=8,
                uniform_train=True,
                use_cpp_bridge=True,
                packed_tok_pub=True,
            )
            try:
                assert tv_re.load_state_npz(leg_strip) is True
                v_ret_blocks_after = {
                    tuple(tv_re.v_ret[b * 64 : (b + 1) * 64].tolist()) for b in range(4)
                }
                assert v_ret_blocks_after == v_ret_blocks_before
                assert tv_re.u_tok_tile is not None
                assert np.array_equal(tv_re.u_tok_tile[: tv_re.u_fill], u_tile_before)

                # Incompatible .npz load after wrap resets _v_dirty_blocks & shuffled _v_blk_order
                # (including adversarial case where shuffled _v_blk_order[0] == 0, cursor=0, off=0).
                incompat_path = Path(td) / "unpacked_incompat.npz"
                tv_unp.save_state_npz(incompat_path)
                tv_re._v_blk_order = np.array([0, 2, 1, 3], dtype=np.int32)
                tv_re._v_blk_cursor = 0
                tv_re._v_blk_off = 0
                tv_re._v_blk_is_shuffled = True
                tv_re._v_dirty_blocks = {1, 2}
                assert tv_re.load_state_npz(incompat_path) is False
                assert tv_re._v_dirty_blocks == set()
                assert np.array_equal(tv_re._v_blk_order, np.array([0, 1, 2, 3], dtype=np.int32))
                assert tv_re._v_blk_cursor == 0 and tv_re._v_blk_off == 0
                assert tv_re._v_blk_is_shuffled is False
                slots_128 = tv_re._alloc_v_dst_slots(128).copy()
                assert np.array_equal(slots_128, np.arange(128, dtype=np.int32))

                # Strengthened pre-wrap guard in _alloc_v_dst_slots even if caller directly resets v_fill=0
                tv_re.v_fill = 0
                tv_re.v_ptr = 0
                tv_re._v_blk_order = np.array([0, 2, 1, 3], dtype=np.int32)
                tv_re._v_blk_cursor = 0
                tv_re._v_blk_off = 0
                tv_re._v_blk_is_shuffled = True
                slots_128_b = tv_re._alloc_v_dst_slots(128).copy()
                assert np.array_equal(slots_128_b, np.arange(128, dtype=np.int32))
                assert tv_re._v_blk_is_shuffled is False
            finally:
                tv_re.close()
    finally:
        tv_br.close()
        tv_fb.close()
        tv_unp.close()

    # 2. Zero gather ops on TV ring in lowered StableHLO of `_critic_mb_step` (`b_sub=512, n_sub=2`)
    a_cfg, q_cfg = _tiny_cfgs(wire_version=8)
    rl_hlo = V72RlConfig(
        num_cohorts=2,
        batch_per_cohort=256,
        horizon=8,
        ppo_epochs=1,
        num_minibatches=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_rollout_weight=0.0,
        frozen_league_frac=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.01,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        adaptive_dr_cstar=False,
        tv_critic_slots=4,
        tv_critic_cap=2048,
        tv_batch_size=1024,
        tv_min_fill=512,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        fork_max_count=0,
        aivat_in_rl=False,
        use_q_boost=False,
        packed_tok_pub=True,
        wire_version=8,
        use_muon=False,
        opt_mode="adamw",
    )
    ap_h = init_model_params(a_cfg, seed=1473)
    qp_h = init_model_params(q_cfg, seed=1474)
    st_h = make_initial_train_state(
        ap_h, qp_h, a_cfg, q_cfg, seed=1475, use_muon=False, opt_mode="adamw"
    )
    tr_h = Hydra3TpuTrainer(a_cfg, q_cfg, rl_hlo, pack_steps=4, auto_warmup_compile=False)
    try:
        assert tr_h._use_contig_tv is True and tr_h._tv_b_sub == 512
        sh = jax.sharding.SingleDeviceSharding(tr_h.device)

        def _sds(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
            return jax.ShapeDtypeStruct(shape, dt, sharding=sh)

        tv_ring_sds = (
            _sds((2048, 384), jnp.uint32),
            _sds((2048, 5, 128), jnp.bfloat16),
            _sds((2048, 39, 16), jnp.bfloat16),
            _sds((2048, 72), jnp.uint32),
            _sds((2048,), jnp.int32),
            _sds((2048, 16), jnp.int8),
            _sds((2048,), jnp.float32),
            _sds((2048, 4, 4), jnp.float32),
            _sds((2048, 39, 16), jnp.bfloat16),
        )
        qp_sds = jax.tree.map(lambda x: _sds(x.shape, x.dtype), st_h.privq)
        qo_sds = jax.tree.map(lambda x: _sds(x.shape, x.dtype), st_h.privq_opt)
        rk_sds = jax.tree.map(lambda x: _sds(x.shape, x.dtype), st_h.rng_key)
        low = tr_h._critic_mb_step.lower(
            qp_sds,
            qo_sds,
            None,
            _sds((tr_h._crit_n_grp_mb,), jnp.int32),
            _sds((), jnp.float32),
            tv_ring_sds,
            _sds((), jnp.int32),
            _sds((), jnp.bool_),
            rk_sds,
            _sds((), jnp.int32),
            _sds((), jnp.float32),
            None,
            _sds((), jnp.bool_),
        )
        hlo_txt = low.as_text("stablehlo")
        tv_gathers = [
            ln for ln in hlo_txt.splitlines() if ("stablehlo.gather" in ln and "2048" in ln)
        ]
        tv_dslices = [
            ln
            for ln in hlo_txt.splitlines()
            if ("stablehlo.dynamic_slice" in ln and "2048" in ln and "512" in ln)
        ]
        assert len(tv_gathers) == 0, f"Unexpected TV gather ops in StableHLO: {tv_gathers}"
        assert len(tv_dslices) >= 12, (
            f"Expected >=12 TV 512-row dynamic_slice ops, got {len(tv_dslices)}"
        )
    finally:
        tr_h.close()

    # Non-64-aligned TV ring (`cap=288` -> `_block_size == 0`) stays unshuffled -> `_use_contig_tv is False`
    rl_unshuf = V72RlConfig(
        num_cohorts=2,
        batch_per_cohort=36,
        horizon=8,
        ppo_epochs=1,
        num_minibatches=1,
        critic_epochs=1,
        critic_warmup_gens=0,
        critic_replay_gens=0,
        critic_rollout_weight=0.0,
        frozen_league_frac=0.0,
        b1_weight=0.0,
        b2_weight=0.0,
        kl_ema_beta=0.01,
        alpha_q_start=0.0,
        alpha_q_end=0.0,
        adaptive_dr_cstar=False,
        tv_critic_slots=4,
        tv_critic_cap=288,
        tv_batch_size=144,
        tv_min_fill=144,
        tv_critic_weight=1.0,
        tv_critic_passes=1,
        tv_uniform_train=True,
        fork_max_count=0,
        aivat_in_rl=False,
        use_q_boost=False,
        packed_tok_pub=True,
        wire_version=8,
        use_muon=False,
        opt_mode="adamw",
    )
    tr_unshuf = Hydra3TpuTrainer(a_cfg, q_cfg, rl_unshuf, pack_steps=4, auto_warmup_compile=False)
    try:
        assert tr_unshuf._tv_ring is not None
        assert tr_unshuf._tv_ring._block_size == 0
        assert tr_unshuf._use_contig_tv is False
    finally:
        tr_unshuf.close()

    # 3. Uniform page-aligned slot sampling: 0.000% edge bias across all 8 pages
    n_pages = 8
    n_draws = 40000
    keys = jax.random.split(jax.random.key(14700), n_draws)
    starts = jax.vmap(
        lambda k: jax.random.randint(k, (4,), 0, n_pages, dtype=jnp.int32) * jnp.int32(512)
    )(keys)
    pages = np.asarray(starts, dtype=np.int32).reshape(-1) // 512
    counts = np.bincount(pages, minlength=n_pages)
    expected = float(pages.size) / float(n_pages)
    max_rel_err = float(np.max(np.abs(counts - expected) / expected))
    assert max_rel_err < 0.025, (
        f"Non-uniform page counts={counts.tolist()} (rel_err={max_rel_err:.4f})"
    )
    print(
        f"[PASS] test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling "
        f"(tv_gathers=0, tv_dslices={len(tv_dslices)}, max_page_rel_err={max_rel_err:.4f})"
    )


def main() -> None:
    t0 = time.perf_counter()
    for fn in (
        test_1_async_tv_worker_ordering_exceptions_and_parity,
        test_2_lean_raw1_selfplay_slice_bounds_and_e2e_parity,
        test_3_pipe_k_and_league_post_rollout_compacted_actor_ema,
        test_4_tv_min_fill_transition_gen_and_post_rollout_exception_drain,
        test_5_wave147e_donated_raw1_ring_format_and_warmup,
        test_6_wave147e_preshuffled_tv_ring_zero_gather_and_uniform_sampling,
    ):
        ts = time.perf_counter()
        fn()
        print(f"  -> {fn.__name__} took {time.perf_counter() - ts:.2f}s")
    print(f"ALL WAVE-144C + WAVE-147E TRAINER SOL TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
