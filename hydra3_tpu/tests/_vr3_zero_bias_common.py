"""Exhaustive fast CPU zero-bias & P0-invariant tests for VR-3, ABC-1b/2, DrawCV-37, and h_BSPO_v2.

Verifies every Wave-3 hostile audit invariant:
1. DrawCV-37: exact 0.0 expectation over all 37 outcomes (< 1e-6), exact 0.0 policy-gradient
   bias under GAE lambda=0.98, exact centered-MSE gauge invariance (d_hat + c(b)), and exact
   zeroing on invalid/empty-wall ticks.
2. OTB + VR-3: split gamma_chance (omega) vs gamma_state (uncentered w_OTB) preventing
   gamma_chance collapse when phi_kuba is present, post-scan isolation of otb_phi_state_tb,
   exact 0.0 gradient bias at rho=1, [0.0, 1.0] clamp on opp_cv4_cat Ridge weights, dynamic
   aivat_cols (20/28), and 0-byte overhead when Vr3HostBuffers / AbcDistillBuffers are disabled.
3. ABC-1b & ABC-2: exact beh_p0 pi_old*min(1, pi_old/p0) and taken_only soft-CE weights,
   actor_qpub_active warmup gating, and Wave-3 BUG-ABC2-2 valid_rk4 / hlgauss_mask isolation
   so held-out 1/8 TV rows (qsum==0) stay exact 0.0 loss & grad even at beta=0.5..0.9.
4. h_BSPO_v2: exact <= 3|x| logit-gradient bound on BOTH x > 0 and x < 0 up to r = 50.0,
   C^1 continuity across r = r_max = 2.0 (zero cliff), non-zero restoring pullback at r = 50.0,
   and exact zero-bias DR cancellation E[grad h_BSPO(r(a), Q-V)] == sum_a p_old(a) grad h_BSPO.
5. bench_grad_snr_tpu.py: exact split-batch SNR recovery and paired zero-bias t-test sensitivity.
"""

from __future__ import annotations

# ruff: noqa: E402  # Pin CPU platform before importing JAX
import math
import os
import sys
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"))
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "1.0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_PKG_ROOT = _REPO_ROOT / "hydra3_tpu"
_TPU_SCRIPTS_DIR = _TPU_PKG_ROOT / "scripts"
_TPU_LEGACY_SCRIPTS_DIR = _TPU_PKG_ROOT / "legacy" / "scripts"
for _p in (str(_TPU_PKG_ROOT), str(_TPU_SCRIPTS_DIR), str(_TPU_LEGACY_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_grad_snr_tpu as snr_bench  # type: ignore[import-not-found]
import jax
import jax.numpy as jnp
import numpy as np
import train_tpu_v72  # type: ignore[import-not-found]
from hydra3_tpu.config import (
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    SEQ_LEN,
    V72ModelConfig,
    V72RlConfig,
)
from hydra3_tpu.model import (
    draw_cv37_forward,
    extract_chosen_sc_mid_act,
    forward_model,
)
from hydra3_tpu.optim import init_opt_state
from hydra3_tpu.rl_loss import (
    _eval_hbspo_surr,
    actor_minibatch_loss,
    actor_qpub_rank4_distill_loss,
    build_otb_phi_state_11,
    compute_draw_cv37_trace,
    compute_vr2_trace_and_gram,
    draw_cv37_centered_mse_loss,
    hlgauss_soft_blend_ce_loss,
    privq_minibatch_loss,
    rank4_soft_blend_ce_loss,
    split_draw_cv37_own_opp,
)
from hydra3_tpu.safetensors_io import init_model_params
from hydra3_tpu.tpu_buffers import (
    AbcDistillBuffers,
    CriticReplayGroup,
    Vr2AivatEstimator,
    Vr3HostBuffers,
    solve_vr2_ridge_corr,
)
from hydra3_tpu.trainer import (
    BootRawPacket,
    Hydra3TpuTrainer,
    PackedRolloutGroup,
    StepOutcome,
    make_initial_train_state,
)
from jax import lax


def _tiny_actor_cfg() -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_vr3",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=False,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
    )


def _make_dense_actor_batch(B: int = 8, seed: int = 42) -> dict[str, jax.Array]:
    rng = np.random.default_rng(seed)
    tok = rng.normal(0.0, 0.2, size=(B, SEQ_LEN, PUBLIC_WIRE_WIDTH)).astype(np.float32)
    desc_bk = np.zeros((B, 32, 16), dtype=np.int8)
    lc = np.full((B,), 4, dtype=np.int32)
    for k in range(4):
        desc_bk[:, k, 0] = k
        desc_bk[:, k, 1] = 1
    raw_old = rng.normal(0.0, 0.8, size=(B, 4)).astype(np.float32)
    old_lp = np.full((B, 32), -1.0e30, dtype=np.float32)
    old_lp[:, :4] = raw_old - np.log(np.sum(np.exp(raw_old), axis=-1, keepdims=True))
    q_priv = np.zeros((B, 32), dtype=np.float32)
    q_priv[:, :4] = rng.normal(0.0, 0.6, size=(B, 4)).astype(np.float32)
    rk4_tgt = np.zeros((B, 4, 4), dtype=np.float32)
    rk4_tgt[:, :, 0] = 0.25
    rk4_tgt[:, :, 1] = 0.25
    rk4_tgt[:, :, 2] = 0.25
    rk4_tgt[:, :, 3] = 0.25
    b1_tgt = np.zeros((B, 4, 37), dtype=np.uint8)
    b1_tgt[:, :, 0] = 1
    return {
        "tokens_bf16": jnp.asarray(tok, dtype=jnp.bfloat16),
        "events_u32": jnp.zeros((B, 72), dtype=jnp.uint32),
        "event_lens": jnp.ones((B,), dtype=jnp.int32),
        "desc_bk": jnp.asarray(desc_bk),
        "legal_counts": jnp.asarray(lc),
        "chosen_local": jnp.asarray(rng.integers(0, 4, size=(B,)), dtype=jnp.int32),
        "old_logp": jnp.asarray(old_lp),
        "ema_logp": jnp.asarray(old_lp),
        "q_priv": jnp.asarray(q_priv),
        "adv_td": jnp.asarray(rng.normal(0.0, 0.7, size=(B,)).astype(np.float32)),
        "hero_mask": jnp.ones((B,), dtype=jnp.bool_),
        "rank4_soft_tgt": jnp.asarray(rk4_tgt),
        "hlgauss_tgt": jnp.asarray(rng.normal(0.0, 4000.0, size=(B,)).astype(np.float32)),
        "hlgauss_mask": jnp.ones((B,), dtype=jnp.float32),
        "b1_target_u8": jnp.asarray(b1_tgt),
        "b2_wait_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "b2_danger_u64": jnp.zeros((B, 3, 2), dtype=jnp.uint32),
        "alpha_q": jnp.float32(0.5),
        "ent_scale": jnp.float32(0.0),
    }


def _tiny_privq_cfg(*, enable_draw_cv37_head: bool = True) -> V72ModelConfig:
    return V72ModelConfig(
        preset="tiny_vr3_q",
        width=64,
        depth=1,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=False,
        enable_attn_res=False,
        enable_graph_bias=True,
        enable_dist_q_rank4=True,
        enable_draw_cv37_head=enable_draw_cv37_head,
    )


__all__ = [
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "SEQ_LEN",
    "_REPO_ROOT",
    "_TPU_LEGACY_SCRIPTS_DIR",
    "_TPU_PKG_ROOT",
    "_TPU_SCRIPTS_DIR",
    "AbcDistillBuffers",
    "Any",
    "BootRawPacket",
    "CriticReplayGroup",
    "Hydra3TpuTrainer",
    "PackedRolloutGroup",
    "Path",
    "StepOutcome",
    "V72ModelConfig",
    "V72RlConfig",
    "Vr2AivatEstimator",
    "Vr3HostBuffers",
    "_eval_hbspo_surr",
    "_make_dense_actor_batch",
    "_tiny_actor_cfg",
    "_tiny_privq_cfg",
    "actor_minibatch_loss",
    "actor_qpub_rank4_distill_loss",
    "annotations",
    "build_otb_phi_state_11",
    "compute_draw_cv37_trace",
    "compute_vr2_trace_and_gram",
    "draw_cv37_centered_mse_loss",
    "draw_cv37_forward",
    "extract_chosen_sc_mid_act",
    "forward_model",
    "hlgauss_soft_blend_ce_loss",
    "init_model_params",
    "init_opt_state",
    "jax",
    "jnp",
    "lax",
    "make_initial_train_state",
    "math",
    "mock",
    "np",
    "os",
    "privq_minibatch_loss",
    "rank4_soft_blend_ce_loss",
    "snr_bench",
    "solve_vr2_ridge_corr",
    "split_draw_cv37_own_opp",
    "sys",
    "train_tpu_v72",
]
