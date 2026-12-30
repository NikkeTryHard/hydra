"""CPU-only unit tests for Wave-113C matched weighted league sampling, asymmetric 3-opp buckets, and Pure-TV refill guard.

Covers:
- Exact water-filling PPS + Madow palette sampling (`_draw_cohort_palette`) across K=1..8 and
  skewed simplexes (`sum(p_pal) == 1.0`, `len(set(pal)) == min(K_pos, 3)`, exact marginal `w_i`).
- Weighted table sampling (`_sample_league_tables`, `_sample_league_tables_batch_vec`) preserving
  exact marginal seat shares on BOTH homogeneous and heterogeneous (`is_mixed=True`) halves, plus
  uniform `p_pal=None` backward compatibility.
- Asymmetric 24-aligned `(B_o0, B_o1, B_o2)` 3-opp bucket sizing (`compute_3opp_bucket_caps`)
  achieving `< 1e-4` overflow on `w = [0.70, 0.20, 0.10]` (`eff_opp_p = 0.27075`) and end-to-end
  C++ `FlatPart4Buffer` + JAX `rollout_step_league_3opp_flat_split_bf16_fn` compatibility.
- Pure-TV refill guard skipping `critic_mb_fn` completely when `critic_rollout_weight == 0.0` and
  `not tv_active` while leaving `critic_rollout_weight > 0` paths untouched.
- `train_tpu_v72.py` wiring for `league_opp_weights`, static-weight deficit suppression, and
  `--new-stage` preserving explicit `--init-eval-ema`.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import importlib.machinery
import importlib.util
import logging
import math
import sys
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_TPU_PKG_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _TPU_PKG_ROOT.parent
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

# Allow running under `.pixi/envs/default/bin/pytest` without optional `safetensors`.
if "safetensors" not in sys.modules and importlib.util.find_spec("safetensors") is None:
    _st_mod = types.ModuleType("safetensors")
    _st_np_mod = types.ModuleType("safetensors.numpy")
    _st_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors", loader=None)
    _st_np_mod.__spec__ = importlib.machinery.ModuleSpec("safetensors.numpy", loader=None)
    _st_mod.__dict__["safe_open"] = None
    _st_mod.__dict__["numpy"] = _st_np_mod
    _st_np_mod.__dict__["load_file"] = None
    _st_np_mod.__dict__["save_file"] = None
    sys.modules["safetensors"] = _st_mod
    sys.modules["safetensors.numpy"] = _st_np_mod

from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    _assign_3opp_buckets_u8,
    _flat_part4_split_bounds,
    compute_3opp_bucket_caps,
    compute_generation_exposure_metrics,
    make_initial_train_state,
)

_TRAIN_RL_DIR = _TPU_PKG_ROOT / "hydra3_tpu" / "cli" / "train_rl"


def _tiny_cfgs(*, wire_version: int = 6) -> tuple[V72ModelConfig, V72ModelConfig]:
    a_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        wire_version=wire_version,
        enable_event_gru=False,
        enable_graph_bias=False,
    )
    q_cfg = V72ModelConfig(
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        wire_version=wire_version,
        enable_event_gru=False,
        enable_graph_bias=False,
    )
    return a_cfg, q_cfg


def _make_league_trainer(
    *,
    batch_per_cohort: int = 16,
    league_mixed_table_frac: float = 0.5,
    league_table_mix: tuple[float, float, float, float] | None = (0.0, 0.0, 0.0, 1.0),
    league_opp_weights: list[float] | np.ndarray | None = None,
    seed: int = 11301,
) -> Hydra3TpuTrainer:
    a_cfg, q_cfg = _tiny_cfgs()
    rl_cfg = V72RlConfig(
        gens=4,
        batch_per_cohort=batch_per_cohort,
        num_cohorts=2,
        horizon=4,
        ppo_epochs=1,
        num_minibatches=1,
        critic_warmup_gens=0,
        use_muon=False,
        opt_mode="adamw",
        b1_weight=0.0,
        b2_weight=0.0,
        tv_critic_slots=0,
        fork_max_count=0,
        critic_replay_gens=0,
        league_mixed_table_frac=league_mixed_table_frac,
        league_table_mix=league_table_mix,
        kl_ema_beta=0.0,
    )
    return Hydra3TpuTrainer(
        a_cfg,
        q_cfg,
        rl_cfg,
        pack_steps=2,
        seed=seed,
        auto_warmup_compile=False,
        league_opp_weights=league_opp_weights,
    )


def _binom_tail_gt(n: int, p: float, cap: int) -> float:
    """Exact P(Binomial(n, p) > cap) in float64."""
    if cap >= n:
        return 0.0
    if cap < 0:
        return 1.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0 if n > cap else 0.0
    q = 1.0 - p
    total = 0.0
    for k in range(cap + 1, n + 1):
        log_pmf = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
        log_pmf += k * math.log(p) + (n - k) * math.log(q)
        total += math.exp(log_pmf)
    return total


class _TinyNoTermMockPool:
    """Minimal CPU mock pool with zero terminal hanchans so tv_ring stays unfilled on Gen 1."""

    def __init__(self, *, num_cohorts: int = 2, batch: int = 8, seed: int = 11370) -> None:
        self.num_cohorts = num_cohorts
        self.batch = batch
        self._rng = np.random.default_rng(seed)
        self._views: list[dict[str, np.ndarray]] = [self._make_views(c) for c in range(num_cohorts)]

    def _make_views(self, cohort: int) -> dict[str, np.ndarray]:
        b = self.batch
        rng = np.random.default_rng(11370 + cohort)
        tok = rng.normal(0.0, 0.1, size=(b, 39, 128)).astype(np.float32)
        tok_bf = jnp.asarray(tok, dtype=jnp.bfloat16)
        tok_u16 = np.asarray(jax.lax.bitcast_convert_type(tok_bf, jnp.uint16), dtype=np.uint16)
        priv_u16 = np.zeros((b, 39, 16), dtype=np.uint16)
        desc_bk = np.zeros((b, 32, 16), dtype=np.int8)
        for k in range(4):
            desc_bk[:, k, 0] = k
        return {
            "tok_pub_pad128_u16": tok_u16,
            "priv_extra_u16": priv_u16,
            "events_u32": np.zeros((b, 72), dtype=np.uint32),
            "event_lens": np.zeros((b,), dtype=np.int32),
            "desc_bk": desc_bk,
            "cand_action_id_bk": np.broadcast_to(
                np.arange(32, dtype=np.int32)[None, :], (b, 32)
            ).copy(),
            "legal_counts": np.full((b,), 4, dtype=np.int32),
            "actor_seat": np.zeros((b,), dtype=np.int32),
            "b1_cd1_u8": np.zeros((b, 4, 37), dtype=np.uint8),
            "b2_wait_u32": np.zeros((b, 6), dtype=np.uint32),
            "b2_danger_u32": np.zeros((b, 6), dtype=np.uint32),
            "term_done": np.zeros((b,), dtype=np.uint8),
            "kyoku_done": np.zeros((b,), dtype=np.uint8),
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int32), (b, 1)),
            "ds4_pts": np.zeros((b, 4), dtype=np.float32),
            "step_stats_u32": np.zeros((10,), dtype=np.uint32),
        }

    def views(self, cohort: int) -> dict[str, np.ndarray]:
        return self._views[cohort]

    def step_and_encode(
        self, cohort: int, _actions: Any, _encode_priv: bool = True, _auto_reset: bool = True
    ) -> int:
        v = self._views[cohort]
        v["actor_seat"][:] = (v["actor_seat"] + 1) & 3
        return int(self.batch * 4)


class _ExposureMockPool(_TinyNoTermMockPool):
    """Deterministic CPU mock pool with configurable forced turns (lc=1) and optional mid-gen term."""

    def __init__(
        self,
        *,
        num_cohorts: int = 2,
        batch: int = 30,
        forced_after_step: int | None = None,
        term_at_step: int | None = None,
        seed: int = 12500,
    ) -> None:
        super().__init__(num_cohorts=num_cohorts, batch=batch, seed=seed)
        self._forced_after_step = forced_after_step
        self._term_at_step = term_at_step
        self._step_c = [0] * num_cohorts

    def step_and_encode(
        self, cohort: int, _actions: Any, _encode_priv: bool = True, _auto_reset: bool = True
    ) -> int:
        v = self._views[cohort]
        cur_step = self._step_c[cohort]
        self._step_c[cohort] = cur_step + 1
        v["actor_seat"][:] = (v["actor_seat"] + 1) & 3
        if self._forced_after_step is not None and (cur_step + 1) >= self._forced_after_step:
            v["legal_counts"][:] = 1
        else:
            v["legal_counts"][:] = 4
        if self._term_at_step is not None and cur_step == self._term_at_step:
            v["term_done"][:] = 1
            v["step_stats_u32"][9] = self.batch
        else:
            v["term_done"][:] = 0
            v["step_stats_u32"][9] = 0
        return int(self.batch * 4)


def _assign_exact_table_counts(tr: Hydra3TpuTrainer, counts4: tuple[int, int, int, int]) -> None:
    """Deterministically set per-table `(4v0, 3v1, 2v2, 1v3)` seat masks across cohorts."""
    c_num = tr.rl_cfg.num_cohorts
    bc = tr.rl_cfg.batch_per_cohort
    assert sum(counts4) == c_num * bc
    rows_sos: list[np.ndarray] = []
    for n_opp, cnt in enumerate(counts4):
        for _ in range(cnt):
            row = np.full((4,), -1, dtype=np.int32)
            if n_opp > 0:
                row[4 - n_opp :] = 0
            rows_sos.append(row)
    all_sos = np.stack(rows_sos, axis=0).reshape(c_num, bc, 4)
    tr._seat_opp_slot = [all_sos[c].copy() for c in range(c_num)]
    tr._seat_hero_mask = [(all_sos[c] == -1).copy() for c in range(c_num)]


__all__ = [
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_TRAIN_RL_DIR",
    "Any",
    "Hydra3TpuTrainer",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_ExposureMockPool",
    "_TinyNoTermMockPool",
    "_assign_3opp_buckets_u8",
    "_assign_exact_table_counts",
    "_binom_tail_gt",
    "_flat_part4_split_bounds",
    "_make_league_trainer",
    "_tiny_cfgs",
    "annotations",
    "compute_3opp_bucket_caps",
    "compute_generation_exposure_metrics",
    "importlib",
    "init_model_params",
    "jax",
    "jnp",
    "logging",
    "make_initial_train_state",
    "math",
    "np",
    "os",
    "pytest",
    "sys",
    "types",
]
