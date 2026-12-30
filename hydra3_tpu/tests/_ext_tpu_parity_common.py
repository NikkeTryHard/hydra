from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import importlib
import json
import math
import re
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.ext.epsilon_net import (
    EPS_CAND_CODES,
    EPS_EXPECTED_PARAMS,
    EPS_EXPECTED_TENSORS,
    EPS_FIXED,
    EPS_GATE_KINDS,
    EpsilonPrismParams,
    count_epsilon_params,
    epsilon_forward_batch,
    epsilon_forward_single,
    get_epsilon_forward_jit,
    load_epsilon_v760_params,
)
from hydra3_tpu.ext.eval_ext_tpu import (
    AIVAT_CHANNELS,
    EvalCombatCounts,
    ExtEvalConfig,
    build_eval_json_summary,
    combine_bidirectional_quads_with_diag,
    evaluate_ext_tpu,
)
from hydra3_tpu.ext.hydra711_net import (
    V71_ACTION_WIDTH,
    V71_LOGIT_SOFTCAP,
    V71_MAX_LEGAL_CANDS,
    V71_SEQ_LEN,
    V71_TOKEN_WIDTH,
    Hydra711Params,
    hydra711_forward_batch,
    init_synthetic_hydra711_params,
    load_hydra711_params,
    make_hydra711_jit,
    pack_hydra711_params,
)
from hydra3_tpu.ext.mortal_b54_vmem import (
    MORTAL_CONV_CH,
    MORTAL_NUM_BLOCKS,
    MORTAL_SEQ_LEN,
    mortal_b54_pallas,
    pack_mortal_b54_vmem_weights,
)
from hydra3_tpu.ext.mortal_net import (
    MORTAL_ACT_SPACE,
    MORTAL_EXPECTED_TENSORS,
    MORTAL_FALLBACK_ACT,
    MORTAL_ILLEGAL_Q,
    MORTAL_IN_CH,
    MortalV4Params,
    expected_mortal_v4_specs,
    load_mortal_v4_params,
    make_synthetic_mortal_v4_params,
    mortal_v4_forward_xla,
    mortal_v4_head_dqn,
    mortal_v4_stem,
    mortal_v4_trunk_xla,
)
from hydra3_tpu.safetensors_io import init_model_params, load_safetensors_params

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLES_DIR = REPO_ROOT / "mahcu" / "assets"
DEFAULT_MORTAL_CKPT = REPO_ROOT / "v7" / "v7.2" / "eval" / "ext_weights" / "mortal_0308.safetensors"
DEFAULT_EPSILON_CKPT = (
    REPO_ROOT / "v7" / "v7.2" / "eval" / "ext_weights" / "epsilon_v760.weights.bin"
)
DEFAULT_V71_CKPT = (
    REPO_ROOT / "v7" / "v7.1" / "runs" / "champion_v711_phase5e_ema" / "latest.ema.safetensors"
)
DEFAULT_V72_CAND_CKPT = (
    REPO_ROOT
    / "v7"
    / "v7.2"
    / "runs"
    / "official_zero_rl_14m"
    / "zero_rl_s1_14m"
    / "actor.ema.safetensors"
)
DEFAULT_V72_OPP_CKPT = (
    REPO_ROOT
    / "v7"
    / "v7.2"
    / "runs"
    / "official_zero_rl_14m"
    / "zero_rl_s2_14m"
    / "actor.ema.safetensors"
)
DEFAULT_CUDA_HYDRA3_BIN = REPO_ROOT / "build" / "hydra3" / "hydra3_cpp" / "hydra3"
DEFAULT_CUDA_PARITY_TOOL = REPO_ROOT / "build" / "hydra3" / "hydra3_cpp" / "hydra3_ext_parity_tool"
CLEARML_EVAL_LOG_SCRIPT = REPO_ROOT / "scripts" / "v72_clearml_eval_log.py"

_NON_DETERMINISTIC_KEYS: frozenset[str] = frozenset({"wall_sec", "eval_wall_s", "games_per_sec"})


@dataclass(frozen=True)
class ParityTolerances:
    """CUDA vs TPU E2E parity tolerances (exact when zero BF16/TF32 tie-flips occur)."""

    max_pl120_diff: float = 30.0
    max_mean_rank_diff: float = 0.35
    max_mean_score_diff: float = 3500.0
    max_rank_rate_diff: float = 0.25
    max_combat_rate_diff: float = 0.12


class _RecordingLogger:
    """In-memory ClearML logger stub validating every emitted chart is finite."""

    def __init__(self) -> None:
        self.scalars: list[tuple[str, str, float, int]] = []

    def report_scalar(self, *, title: str, series: str, value: float, iteration: int) -> None:
        fv = float(value)
        assert math.isfinite(fv), f"Non-finite ClearML scalar {title}/{series}={fv}"
        self.scalars.append((title, series, fv, int(iteration)))


class _SyntheticEpsilonAdapter:
    """Drop-in opponent adapter fallback when `epsilon_v760.weights.bin` is absent."""

    def __init__(self, params: EpsilonPrismParams, precision: str, device: jax.Device) -> None:
        self.params = jax.device_put(params, jax.sharding.SingleDeviceSharding(device))
        self.sharding = jax.sharding.SingleDeviceSharding(device)
        self.jit_fn = get_epsilon_forward_jit(precision=precision)

    def put_and_launch(self, prep: dict[str, Any], is_cpu: bool) -> jax.Array | None:
        if int(prep.get("n_opp", 0)) <= 0:
            return None
        batch = {
            k: jax.device_put(np.array(v, copy=True) if is_cpu else v, self.sharding)
            if isinstance(v, np.ndarray)
            else v
            for k, v in prep["opp_batch"].items()
        }
        _, best_idx = self.jit_fn(self.params, batch)
        return best_idx

    def warmup_buckets(self, buckets: Sequence[int], p2_buckets: Sequence[int]) -> None:
        del buckets, p2_buckets


def _import_ext_eval_pool() -> Any:
    """Import `_mahcu_tpu_ext.ExtEvalPool`, probing common local build paths if needed."""
    candidates = [
        REPO_ROOT / "build" / "hydra3-tpu",
        REPO_ROOT / "hydra3_tpu" / "cpp" / "build",
    ]
    for cand in candidates:
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.append(str(cand))
    mext: Any = importlib.import_module("_mahcu_tpu_ext")
    pool_cls = getattr(mext, "ExtEvalPool", None)
    if pool_cls is None:
        raise AttributeError("`_mahcu_tpu_ext.ExtEvalPool` is missing from extension module")
    return pool_cls


def _import_clearml_eval_log() -> Any:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.append(scripts_dir)
    return importlib.import_module("v72_clearml_eval_log")


def _cuda_subprocess_env() -> dict[str, str]:
    """Return environment with RTX 5070 visible to CUDA binaries while keeping host JAX on CPU."""
    env = dict(os.environ)
    env.pop("JAX_PLATFORMS", None)
    if env.get("CUDA_VISIBLE_DEVICES", "") == "":
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


__all__ = [
    "AIVAT_CHANNELS",
    "CLEARML_EVAL_LOG_SCRIPT",
    "DEFAULT_CUDA_HYDRA3_BIN",
    "DEFAULT_CUDA_PARITY_TOOL",
    "DEFAULT_EPSILON_CKPT",
    "DEFAULT_MORTAL_CKPT",
    "DEFAULT_TABLES_DIR",
    "DEFAULT_V71_CKPT",
    "DEFAULT_V72_CAND_CKPT",
    "DEFAULT_V72_OPP_CKPT",
    "EPS_CAND_CODES",
    "EPS_EXPECTED_PARAMS",
    "EPS_EXPECTED_TENSORS",
    "EPS_FIXED",
    "EPS_GATE_KINDS",
    "MORTAL_ACT_SPACE",
    "MORTAL_CONV_CH",
    "MORTAL_EXPECTED_TENSORS",
    "MORTAL_FALLBACK_ACT",
    "MORTAL_ILLEGAL_Q",
    "MORTAL_IN_CH",
    "MORTAL_NUM_BLOCKS",
    "MORTAL_SEQ_LEN",
    "REPO_ROOT",
    "V71_ACTION_WIDTH",
    "V71_LOGIT_SOFTCAP",
    "V71_MAX_LEGAL_CANDS",
    "V71_SEQ_LEN",
    "V71_TOKEN_WIDTH",
    "_NON_DETERMINISTIC_KEYS",
    "Any",
    "EpsilonPrismParams",
    "EvalCombatCounts",
    "ExtEvalConfig",
    "Hydra711Params",
    "Mapping",
    "MortalV4Params",
    "ParityTolerances",
    "Path",
    "Sequence",
    "V72ModelConfig",
    "_RecordingLogger",
    "_SyntheticEpsilonAdapter",
    "_cuda_subprocess_env",
    "_import_clearml_eval_log",
    "_import_ext_eval_pool",
    "argparse",
    "build_eval_json_summary",
    "combine_bidirectional_quads_with_diag",
    "count_epsilon_params",
    "dataclass",
    "epsilon_forward_batch",
    "epsilon_forward_single",
    "evaluate_ext_tpu",
    "expected_mortal_v4_specs",
    "get_epsilon_forward_jit",
    "hydra711_forward_batch",
    "importlib",
    "init_model_params",
    "init_synthetic_hydra711_params",
    "jax",
    "jnp",
    "json",
    "load_epsilon_v760_params",
    "load_hydra711_params",
    "load_mortal_v4_params",
    "load_safetensors_params",
    "make_hydra711_jit",
    "make_synthetic_mortal_v4_params",
    "math",
    "mortal_b54_pallas",
    "mortal_v4_forward_xla",
    "mortal_v4_head_dqn",
    "mortal_v4_stem",
    "mortal_v4_trunk_xla",
    "np",
    "os",
    "pack_hydra711_params",
    "pack_mortal_b54_vmem_weights",
    "re",
    "struct",
    "subprocess",
    "sys",
    "tempfile",
    "time",
]
