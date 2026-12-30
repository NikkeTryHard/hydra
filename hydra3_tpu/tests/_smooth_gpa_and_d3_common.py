from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig, V72RlConfig
from hydra3_tpu.model import draw_cv37_forward, extract_chosen_sc_mid_act
from hydra3_tpu.optim import (
    generation_schedule,
    init_opt_state,
    optimizer_step,
    recover_gpa_primal_x,
)
from hydra3_tpu.rl_loss import compute_vr2_trace_and_gram, draw_cv37_centered_mse_loss
from hydra3_tpu.s3_symmetry import project_s3_equiv_params
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import TerminalVerifiedRing, Vr2AivatEstimator
from hydra3_tpu.trainer import (
    Hydra3TpuTrainer,
    S34OorasuReplayArchive,
    _build_otb_phi_state_tb,
    ensure_draw_cv37_params,
    prune_edm2_step_snapshots,
)


def _assert_raises_value_error(match_substr: str, fn: Any) -> None:
    try:
        fn()
    except ValueError as exc:
        if match_substr not in str(exc):
            raise AssertionError(
                f"Expected ValueError matching {match_substr!r}, got {str(exc)!r}"
            ) from exc
        return
    raise AssertionError(f"Expected ValueError matching {match_substr!r}, but no exception raised")


def _tiny_actor_cfg(*, enable_s3_equiv: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=False,
        wire_version=6,
        enable_s3_equiv=enable_s3_equiv,
    )


def _tiny_privq_cfg(*, enable_draw_cv37_head: bool = False) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=False,
        wire_version=6,
        enable_draw_cv37_head=enable_draw_cv37_head,
    )


def _tiny_params(cfg: V72ModelConfig, seed: int = 0) -> dict[str, jax.Array]:
    return init_model_params(cfg, seed=seed)


def _tiny_grads(params: dict[str, jax.Array], seed: int = 1) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    return {
        k: jnp.asarray(rng.normal(0.0, 0.05, size=v.shape).astype(np.float32))
        for k, v in params.items()
    }


__all__ = [
    "Any",
    "Hydra3TpuTrainer",
    "Path",
    "S34OorasuReplayArchive",
    "TerminalVerifiedRing",
    "V72ModelConfig",
    "V72RlConfig",
    "Vr2AivatEstimator",
    "_assert_raises_value_error",
    "_build_otb_phi_state_tb",
    "_tiny_actor_cfg",
    "_tiny_grads",
    "_tiny_params",
    "_tiny_privq_cfg",
    "compute_vr2_trace_and_gram",
    "draw_cv37_centered_mse_loss",
    "draw_cv37_forward",
    "ensure_draw_cv37_params",
    "extract_chosen_sc_mid_act",
    "generation_schedule",
    "importlib",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "np",
    "optimizer_step",
    "os",
    "project_s3_equiv_params",
    "prune_edm2_step_snapshots",
    "recover_gpa_primal_x",
    "sys",
    "tempfile",
]
