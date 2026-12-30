"""CPU regression tests proving deterministic GenerationState teardown and zero HBM leak."""

# ruff: noqa: E402
from __future__ import annotations

import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")

import contextlib
import gc
import sys
import time
import weakref
from collections.abc import Iterator
from typing import Any

import jax
import numpy as np

_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, SEQ_LEN, V72ModelConfig, V72RlConfig
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _run_generation_body_method,
    make_initial_train_state,
)
from hydra3_tpu.trainer.generation.state import GenerationState


def _tiny_cfg(*, priv: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        width=64, depth=2, heads=1, ff_dim=128, wire_version=6, is_priv_qcritic=priv
    )


def _tiny_rl(**extra: Any) -> V72RlConfig:
    kw: dict[str, Any] = {"gens": 12, "batch_per_cohort": 8, "num_cohorts": 2, "horizon": 4}
    kw |= {"num_minibatches": 1, "ppo_epochs": 1, "critic_epochs": 1, "critic_warmup_gens": 0}
    kw |= {"critic_replay_gens": 0, "use_vgrp": False, "use_q_boost": False}
    kw |= {"alpha_q_start": 0.0, "alpha_q_end": 0.0, "skip_actor_value_head": True}
    kw |= {"b1_weight": 0.0, "b2_weight": 0.0, "kl_ema_beta": 0.01, "kl_ema_end": 0.01}
    kw |= {"actor_lr": 1.0e-3, "critic_lr": 1.0e-3, **extra}
    return V72RlConfig(**kw)


class _TinyWirePool:
    """Minimal deterministic CPU pool supporting optional step failure injection."""

    def __init__(
        self, batch: int = 8, num_cohorts: int = 2, *, fail_on_step: int | None = None
    ) -> None:
        self.batch_per_cohort, self.num_cohorts = batch, num_cohorts
        self._fail_on_step = fail_on_step
        self._step = [0] * num_cohorts
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B, st = self.batch_per_cohort, self._step[c]
        rng = np.random.default_rng(700 + c * 67 + st * 13)
        lcs = np.full((B,), 4, np.int32)
        lcs[0] = 1
        dbk, aids = np.full((B, 32, 16), -1, np.int8), np.full((B, 32), -1, np.int32)
        for b in range(B):
            for k in range(int(lcs[b])):
                dbk[b, k, 1], dbk[b, k, 3], aids[b, k] = 1, k, k
        b1 = np.zeros((B, 4, 37), np.uint8)
        b1[:, :, :8] = 1
        term = np.full((B,), int(st > 0 and st % 2 == 0), np.uint8)
        tp = rng.integers(0x3C00, 0x3E00, (B, SEQ_LEN, PUBLIC_WIRE_WIDTH), np.uint16)
        ds4 = rng.normal(0.0, 2500.0, (B, 4)).astype(np.float32)
        ds4 -= np.mean(ds4, axis=1, keepdims=True)
        rk4 = np.stack([np.roll(np.arange(4, dtype=np.int8), (b + c + st) & 3) for b in range(B)])
        v: dict[str, np.ndarray] = {"tok_pub_u16": tp, "tok_pub_pad128_u16": tp.copy()}
        v["priv_extra_u16"] = rng.integers(0x3C00, 0x3E00, (B, SEQ_LEN, 16), np.uint16)
        v["events_u32"] = rng.integers(0, 64, (B, 72), np.uint32)
        v["event_lens"] = np.full((B,), 4, np.int32)
        v |= {"desc_bk": dbk, "cand_action_id_bk": aids, "legal_counts": lcs, "b1_cd1_u8": b1}
        v["b2_wait_u64"] = np.zeros((B, 3), np.uint64)
        v["b2_danger_u64"] = np.zeros((B, 3), np.uint64)
        v["actor_seat"] = (np.arange(B, dtype=np.int32) + st) & 3
        v["prev_actor_seat"] = np.arange(B, dtype=np.int32) & 3
        v |= {"term_done": term, "kyoku_done": term, "term_rank4": rk4, "ds4_pts": ds4}
        v["scores4"], v["quad_gen"] = np.full((B, 4), 250, np.int32), np.ones((B,), np.int32)
        v |= {k: np.zeros((B,), np.int32) for k in ("round_key", "init_dealer", "kyotaku")}
        v |= {k: np.ones((B,), np.uint8) for k in ("step_call_opp", "step_riichi_opp")}
        u0 = ("step_call_chosen", "step_riichi_ch", "step_win_legal", "step_win_chosen")
        v |= {k: np.zeros((B,), np.uint8) for k in (*u0, "step_ron", "step_tsumo", "is_terminated")}
        return v

    def reset_cohort(self, c: int, *_a: Any, **_kw: Any) -> None:
        self._step[c], self._views[c] = 0, self._make_view(c)

    def step_and_encode(self, c: int, *_a: Any, **_kw: Any) -> None:
        self._step[c] += 1
        if self._fail_on_step is not None and self._step[c] >= self._fail_on_step:
            raise RuntimeError(f"injected rollout failure at cohort={c} step={self._step[c]}")
        self._views[c] = self._make_view(c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


@contextlib.contextmanager
def _track_generation_states() -> Iterator[list[weakref.ref[GenerationState]]]:
    refs: list[weakref.ref[GenerationState]] = []
    orig_cls = _run_generation_body_method.GenerationState

    def _factory(*args: Any, **kwargs: Any) -> GenerationState:
        obj = orig_cls(*args, **kwargs)
        refs.append(weakref.ref(obj))
        return obj

    _run_generation_body_method.GenerationState = _factory  # type: ignore[misc]
    try:
        yield refs
    finally:
        _run_generation_body_method.GenerationState = orig_cls


def _live_array_stats() -> tuple[int, int]:
    live = jax.live_arrays()
    return len(live), sum(int(a.nbytes) for a in live)


def _expect_runtime_error(fn: Any, match: str) -> None:
    try:
        fn()
    except RuntimeError as exc:
        assert match in str(exc), f"Expected {match!r} in {exc!r}"
        return
    raise AssertionError(f"Expected RuntimeError matching {match!r}")


def _make_trainer_and_state(seed_base: int) -> tuple[Hydra3TpuTrainer, Any]:
    a_cfg, q_cfg = _tiny_cfg(priv=False), _tiny_cfg(priv=True)
    ap, qp = init_model_params(a_cfg, seed=seed_base), init_model_params(q_cfg, seed=seed_base + 1)
    state = make_initial_train_state(ap, qp, a_cfg, q_cfg, seed=seed_base + 2)
    trainer = Hydra3TpuTrainer(
        a_cfg, q_cfg, _tiny_rl(), pack_steps=2, seed=seed_base + 3, auto_warmup_compile=False
    )
    return trainer, state


def test_1_twelve_generations_zero_ctx_and_live_array_leak() -> None:
    """Verify deterministic ctx teardown and constant live_arrays across 12 generations."""
    trainer, state = _make_trainer_and_state(1101)
    pool = _TinyWirePool()
    base_stats: tuple[int, int] | None = None
    try:
        with _track_generation_states() as ctx_refs:
            for gen in range(1, 13):
                state, _metrics = trainer.run_generation(state, pool, gen=gen)
                alive = sum(ref() is not None for ref in ctx_refs)
                assert alive == 0, f"GenerationState leaked at gen={gen}: alive={alive}"
                if gen == 3:
                    base_stats = _live_array_stats()
                elif gen in (6, 9, 12):
                    assert base_stats is not None
                    cur_stats = _live_array_stats()
                    assert cur_stats == base_stats, (
                        f"live_arrays drifted at gen={gen}: cur={cur_stats} vs base={base_stats}"
                    )
            assert len(ctx_refs) == 12
        gc.collect()
        assert base_stats is not None
        after_gc_stats = _live_array_stats()
        assert after_gc_stats == base_stats, (
            f"live_arrays drifted after gc.collect(): cur={after_gc_stats} vs base={base_stats}"
        )
    finally:
        trainer.close()


def test_2_exception_exit_frees_ctx_and_pipe_defaults_clean() -> None:
    """Verify mid-generation RuntimeError frees ctx immediately and pipe defaults hold no weights."""
    trainer, state = _make_trainer_and_state(1201)
    checked_pipe_defaults = False

    def _audit_and_fail(_trainer: Any, ctx: Any) -> Any:
        nonlocal checked_pipe_defaults
        defaults = getattr(ctx._run_pipe_task, "__defaults__", None) or ()
        assert not any(isinstance(v, (dict, jax.Array)) for v in defaults), (
            f"_run_pipe_task defaults captured weight/array refs: {[type(v) for v in defaults]}"
        )
        checked_pipe_defaults = True
        raise RuntimeError("injected post-sweep failure")

    try:
        with _track_generation_states() as ctx_refs:
            _expect_runtime_error(
                lambda: trainer.run_generation(
                    state, _TinyWirePool(), gen=1, pre_actor_audit_fn=_audit_and_fail
                ),
                "injected post-sweep failure",
            )
            assert checked_pipe_defaults
            alive_post_sweep = sum(ref() is not None for ref in ctx_refs)
            assert alive_post_sweep == 0, f"ctx leaked on post-sweep exception: {alive_post_sweep}"

            _expect_runtime_error(
                lambda: trainer.run_generation(state, _TinyWirePool(fail_on_step=1), gen=2),
                "injected rollout failure",
            )
            alive_rollout = sum(ref() is not None for ref in ctx_refs)
            assert alive_rollout == 0, f"ctx leaked on mid-rollout exception: {alive_rollout}"
            assert len(ctx_refs) == 2
    finally:
        trainer.close()


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _t0 = time.perf_counter()
            _fn()
            print(f"[PASS] {_name} ({time.perf_counter() - _t0:.2f}s)", flush=True)
