"""Fast CPU verification suite for TPU Online Forward-KL Kickstarting (Hydra 7.1.1 -> v7.2/v7.3).

Run strictly on CPU (< 15s total):
1. Trap B wire-v4/v7 bit-exact parity: `_tok_pub_v73_to_v71_bf16` vs C++ `encode_v71_single`
   on real mid-game MahCu states (with verified non-zero seat cols 61..63) + `MahCuTpuPool` v7.3.
2. Exact Forward-KL loss, closed-form vs autodiff logit gradient `(ks_beta / n_hero) * (pi - p_T)`,
   win-turn inclusion, illegal/opponent/lc=0/lc=1 exact-zero & zero-NaN safety, and `ks_grad_ratio`.
3. Config validation, linear/cosine schedule, `kl_ema` suppression (`0 -> 0.5 -> 1.0`), and
   Trap D dynamic `kl_ema` wiring (`_use_dynamic_kl_ema` True even when `kl_ema_end == -1.0`).
4. End-to-end 2-gen `Hydra3TpuTrainer` cutoff proof (`kickstart_decay_gens=1`): H711 teacher runs
   once at Gen 1 (`kickstart_beta == 0.5`, `ks_loss > 0`) and 0 times at Gen 2 (`kickstart_beta == 0`,
   `ks_loss == 0`), plus compacted-vs-full teacher parity and dual warmup compilation.
"""

# ruff: noqa: E402
from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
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

import importlib
import math
import sys
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
if str(_TPU_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_TPU_PKG_ROOT))

import hydra3_tpu.rl_loss as _rl_loss_mod
from hydra3_tpu.config import (
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.ext.hydra711_net import (
    Hydra711Config,
    hydra711_forward_batch,
    init_synthetic_hydra711_params,
)
from hydra3_tpu.optim import generation_schedule
from hydra3_tpu.rl_loss import actor_minibatch_loss
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    _build_ema_compact_indices,
    _tok_pub_v73_to_v71_bf16,
    make_initial_train_state,
)


def _import_mext() -> Any:
    """Import `_mahcu_tpu_ext` from local build paths when present."""
    for cand in (
        _REPO_ROOT / "build" / "hydra3-tpu",
        _REPO_ROOT / "hydra3_tpu" / "cpp" / "build",
    ):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))
    return importlib.import_module("_mahcu_tpu_ext")


def _resolve_tables_dir() -> str:
    for cand in (
        _REPO_ROOT / "mahcu" / "assets",
        _REPO_ROOT / "assets",
    ):
        if (cand / "shanten_cache.bin").is_file():
            return str(cand)
    raise FileNotFoundError("Could not locate mahcu shanten tables directory")


def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """Exact bitcast of BF16-representable float32 values to uint16 BF16 bits."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    return (u32 >> np.uint32(16)).astype(np.uint16)


class _TinyKsPool:
    """Fast deterministic mock pool for 2-gen CPU kickstarting cutoff & compaction tests."""

    def __init__(self, batch: int = 8, num_cohorts: int = 2) -> None:
        self.batch_per_cohort = batch
        self.num_cohorts = num_cohorts
        self._step = [0] * num_cohorts
        self._views = [self._make_view(c) for c in range(num_cohorts)]

    def _make_view(self, c: int) -> dict[str, np.ndarray]:
        B = self.batch_per_cohort
        rng = np.random.default_rng(700 + c * 53 + self._step[c])
        lcs = np.full((B,), 4, dtype=np.int32)
        lcs[0] = 1  # include forced single-action row to exercise active-hero compaction
        desc_bk = np.full((B, 32, 16), -1, dtype=np.int8)
        aids_bk = np.full((B, 32), -1, dtype=np.int32)
        for b in range(B):
            for k in range(int(lcs[b])):
                desc_bk[b, k, 1] = 1
                desc_bk[b, k, 3] = k
                aids_bk[b, k] = k
        b1 = np.zeros((B, 4, 37), dtype=np.uint8)
        b1[:, :, 0:8] = 1
        term = np.zeros((B,), dtype=np.uint8)
        if self._step[c] > 0 and (self._step[c] % 2 == 0):
            term[:] = 1
        tok_pub = rng.integers(0x3C00, 0x3E00, size=(B, 39, PUBLIC_WIRE_WIDTH), dtype=np.uint16)
        return {
            "tok_pub_u16": tok_pub,
            "tok_pub_pad128_u16": tok_pub.copy(),
            "priv_extra_u16": rng.integers(0x3C00, 0x3E00, size=(B, 39, 16), dtype=np.uint16),
            "events_u32": np.zeros((B, 72), dtype=np.uint32),
            "event_lens": np.ones((B,), dtype=np.int32),
            "desc_bk": desc_bk,
            "cand_action_id_bk": aids_bk,
            "legal_counts": lcs,
            "b1_cd1_u8": b1,
            "b2_wait_u64": np.zeros((B, 3), dtype=np.uint64),
            "b2_danger_u64": np.zeros((B, 3), dtype=np.uint64),
            "actor_seat": (np.arange(B, dtype=np.int32) + self._step[c]) & 3,
            "prev_actor_seat": np.arange(B, dtype=np.int32) & 3,
            "term_done": term,
            "kyoku_done": term,
            "term_rank4": np.tile(np.array([0, 1, 2, 3], dtype=np.int8), (B, 1)),
            "ds4_pts": np.zeros((B, 4), dtype=np.float32),
            "scores4": np.full((B, 4), 250, dtype=np.int32),
            "quad_gen": np.ones((B,), dtype=np.int32),
            "round_key": np.zeros((B,), dtype=np.int32),
            "init_dealer": np.zeros((B,), dtype=np.int32),
            "kyotaku": np.zeros((B,), dtype=np.int32),
            "step_call_opp": np.ones((B,), dtype=np.uint8),
            "step_call_chosen": np.zeros((B,), dtype=np.uint8),
            "step_riichi_opp": np.ones((B,), dtype=np.uint8),
            "step_riichi_ch": np.zeros((B,), dtype=np.uint8),
            "step_win_legal": np.zeros((B,), dtype=np.uint8),
            "step_win_chosen": np.zeros((B,), dtype=np.uint8),
            "step_ron": np.zeros((B,), dtype=np.uint8),
            "step_tsumo": np.zeros((B,), dtype=np.uint8),
            "is_terminated": np.zeros((B,), dtype=np.uint8),
        }

    def reset_cohort(self, c: int, encode_priv: bool = True, skip_compact: bool = False) -> None:
        del encode_priv, skip_compact
        self._step[c] = 0
        self._views[c] = self._make_view(c)

    def step_and_encode(
        self,
        c: int,
        acts: np.ndarray,
        encode_priv: bool = True,
        auto_reset: bool = True,
        skip_compact: bool = False,
    ) -> None:
        del acts, encode_priv, auto_reset, skip_compact
        self._step[c] += 1
        self._views[c] = self._make_view(c)

    def views(self, c: int) -> dict[str, np.ndarray]:
        return self._views[c]


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "Any",
    "Hydra3TpuTrainer",
    "Hydra711Config",
    "PackedRolloutGroup",
    "Path",
    "V72ModelConfig",
    "V72RlConfig",
    "_TinyKsPool",
    "_build_ema_compact_indices",
    "_f32_to_bf16_u16",
    "_import_mext",
    "_resolve_tables_dir",
    "_rl_loss_mod",
    "_tok_pub_v73_to_v71_bf16",
    "actor_minibatch_loss",
    "annotations",
    "generation_schedule",
    "hydra711_forward_batch",
    "importlib",
    "init_model_params",
    "init_synthetic_hydra711_params",
    "jax",
    "jnp",
    "make_initial_train_state",
    "math",
    "np",
    "os",
    "sys",
    "time",
]
