"""Bit-exact F32 safetensors I/O, parameter inventory, initialization, and Region-A/B partitioning.

1:1 compatible with hydra3_cpp/cuda/v72/runtime/v72_model_params.cu.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as st_load_numpy
from safetensors.numpy import save_file as st_save_numpy

from .config import (
    ACTION_KIND_COUNT,
    BELIEF_RANK,
    EVENT_CONV_KERNEL,
    EVENT_DIM,
    EVENT_EMB_ROWS,
    GRAPH_EDGE_TYPES,
    HL_GAUSS_BINS,
    PMA_SEEDS,
    SCALAR_FLAG_COUNT,
    SEQ_LEN,
    V72ModelConfig,
)

ParamsDict = dict[str, jax.Array]


def expected_param_specs(cfg: V72ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered {safetensors_key: shape} matching build_layout in v72_model_params.cu."""
    W = cfg.width
    H = cfg.heads
    F = cfg.ff_dim
    D = cfg.depth
    specs: dict[str, tuple[int, ...]] = {}

    # Region A — Muon 2D Matrices (row-major [out, in])
    for l in range(D):
        specs[f"layers.{l}.w_qgkv"] = (4 * W, W)
        specs[f"layers.{l}.w_o"] = (W, W)
        specs[f"layers.{l}.w_gate_up"] = (2 * F, W)
        specs[f"layers.{l}.w_down"] = (W, F)
    specs["scorer.w_tile_prim"] = (W, W)
    specs["scorer.w_tile_edit"] = (W, W)
    specs["scorer.w_seat"] = (W, W)
    specs["scorer.w_glob"] = (W, W)
    specs["scorer.w_mid"] = (W, W)
    specs["critic.w_in"] = (W, 4 * W)
    specs["critic.w_sb1"] = (W, W)
    specs["critic.w_sb2"] = (W, W)

    # Region B — Stem, Event-GRU, Norms, AttnRes, Scorer/Critic/Belief heads
    specs["stem.w"] = (W, cfg.wire_width)
    specs["stem.pos_emb"] = (SEQ_LEN, W)
    specs["stem.gamma"] = (W,)

    if cfg.enable_event_gru:
        specs["event_gru.emb_table"] = (EVENT_EMB_ROWS, EVENT_DIM)
        specs["event_gru.dw1_w"] = (EVENT_CONV_KERNEL, EVENT_DIM)
        specs["event_gru.dw1_b"] = (EVENT_DIM,)
        specs["event_gru.dw2_w"] = (EVENT_CONV_KERNEL, EVENT_DIM)
        specs["event_gru.dw2_b"] = (EVENT_DIM,)
        specs["event_gru.gru_wx"] = (EVENT_DIM, 3 * EVENT_DIM)
        specs["event_gru.gru_wh"] = (EVENT_DIM, 3 * EVENT_DIM)
        specs["event_gru.gru_bx"] = (3 * EVENT_DIM,)
        specs["event_gru.gru_bh"] = (3 * EVENT_DIM,)
        specs["event_gru.w_out_proj"] = (W, 2 * EVENT_DIM)

    for l in range(D):
        specs[f"layers.{l}.gamma_pre_attn"] = (W,)
        specs[f"layers.{l}.gamma_q"] = (W,)
        specs[f"layers.{l}.gamma_k"] = (W,)
        if cfg.enable_graph_bias:
            specs[f"layers.{l}.b_graph"] = (H, GRAPH_EDGE_TYPES)
        specs[f"layers.{l}.gamma_pre_ffn"] = (W,)

    if cfg.enable_attn_res:
        for sub in range(cfg.num_attnres_queries):
            specs[f"attnres.q.{sub}"] = (W,)

    if cfg.rec_core_len > 0 and cfg.rec_loops > 1:
        for p in range(1, cfg.rec_loops):
            specs[f"rec.loop_emb.{p}"] = (W,)

    specs["final_norm.gamma"] = (W,)

    # EditScorer Region-B params
    specs["scorer.kind_emb"] = (ACTION_KIND_COUNT, W)
    specs["scorer.scal_emb"] = (SCALAR_FLAG_COUNT, W)
    specs["scorer.null_prim"] = (W,)
    specs["scorer.null_seat"] = (W,)
    specs["scorer.edit_cnt_emb"] = (4, W)
    specs["scorer.edit_red_emb"] = (W,)
    specs["scorer.b"] = (W,)
    specs["scorer.b_mid"] = (W,)
    specs["scorer.w_out"] = (W,)
    specs["scorer.b_out"] = (1,)
    if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4:
        specs["scorer.w_q_rank4"] = (4, W)
        specs["scorer.b_q_rank4"] = (4,)

    # ValueHead Region-B params
    specs["critic.pma_seeds"] = (PMA_SEEDS, W)
    specs["critic.b_in"] = (W,)
    specs["critic.alpha_sb1"] = (1,)
    specs["critic.alpha_sb2"] = (1,)
    specs["critic.w_rank4"] = (16, W)
    specs["critic.b_rank4"] = (16,)
    specs["critic.w_hlgauss"] = (HL_GAUSS_BINS, W)
    specs["critic.b_hlgauss"] = (HL_GAUSS_BINS,)

    # BeliefHeads Region-B params (Actor only)
    if not cfg.is_priv_qcritic:
        specs["belief.w_b1_seat"] = (BELIEF_RANK, W)
        specs["belief.w_b1_tile"] = (BELIEF_RANK, W)
        specs["belief.w_b1_red5"] = (3 * BELIEF_RANK, W)
        specs["belief.b1_bias"] = (4, 37)
        specs["belief.w_b2_wait"] = (3, W)
        specs["belief.b_b2_wait"] = (3,)
        specs["belief.w_b2_danger"] = (3, W)
        specs["belief.b_b2_danger"] = (3,)

    return specs


def muon_slice_map(cfg: V72ModelConfig) -> dict[str, int]:
    """Return {key: num_slices} for every Region-A Muon 2D matrix (v72_model_params.cu:205-222)."""
    slices: dict[str, int] = {}
    for l in range(cfg.depth):
        slices[f"layers.{l}.w_qgkv"] = 4
        slices[f"layers.{l}.w_o"] = 1
        slices[f"layers.{l}.w_gate_up"] = 2
        slices[f"layers.{l}.w_down"] = 1
    for k in (
        "scorer.w_tile_prim",
        "scorer.w_tile_edit",
        "scorer.w_seat",
        "scorer.w_glob",
        "scorer.w_mid",
        "critic.w_in",
        "critic.w_sb1",
        "critic.w_sb2",
    ):
        slices[k] = 1
    return slices


def count_params(params: dict[str, Any]) -> int:
    return int(sum(int(np.prod(v.shape)) for v in params.values()))


def init_model_params(cfg: V72ModelConfig, seed: int = 42) -> ParamsDict:
    """Initialize FP32 master parameters matching allocate_and_init in v72_model_params.cu:481-527."""
    rng = np.random.default_rng(seed)
    specs = expected_param_specs(cfg)
    D = cfg.depth
    W = cfg.width
    F = cfg.ff_dim
    res_scale = 1.0 / math.sqrt(2.0 * D)

    out: dict[str, np.ndarray] = {}
    for key, shape in specs.items():
        if key.endswith(".gamma") or ".gamma_" in key:
            arr = np.ones(shape, dtype=np.float32)
        elif (
            key.endswith((".b", ".b_mid", ".b_out", ".b_in", ".b_rank4", ".b_hlgauss", ".b_q_rank4"))
            or key.endswith((".dw1_b", ".dw2_b", ".gru_bx", ".gru_bh", ".b_graph", ".b1_bias", ".b_b2_wait", ".b_b2_danger"))
            or key.startswith("attnres.q.")
            or key.startswith("rec.loop_emb.")
            or key == "scorer.w_q_rank4"
            or (key == "scorer.w_out" and cfg.is_priv_qcritic)
        ):
            arr = np.zeros(shape, dtype=np.float32)
        elif key in ("critic.alpha_sb1", "critic.alpha_sb2"):
            arr = np.full(shape, 0.1, dtype=np.float32)
        elif key == "event_gru.w_out_proj":
            std = res_scale / math.sqrt(2.0 * EVENT_DIM)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key.endswith(".w_o"):
            std = res_scale / math.sqrt(W)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key.endswith(".w_down"):
            std = res_scale / math.sqrt(F)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key == "scorer.w_tile_edit":
            std = 0.25 / math.sqrt(W)
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif len(shape) == 2:
            fan_in = shape[1]
            std = 1.0 / math.sqrt(float(fan_in))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        else:
            # 1D embeddings (null_prim, null_seat, edit_red_emb, actor scorer.w_out)
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        out[key] = arr

    return {k: jnp.asarray(v, dtype=jnp.float32) for k, v in out.items()}


def load_safetensors_params(
    path: str | Path,
    cfg: V72ModelConfig,
    *,
    strict: bool = True,
) -> ParamsDict:
    """Load F32 CUDA safetensors checkpoint into a JAX FP32 master parameter dict."""
    raw = st_load_numpy(str(path))
    specs = expected_param_specs(cfg)
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    if strict and (missing or extra):
        raise KeyError(
            f"Safetensors key mismatch for {path}: missing={missing[:8]} ({len(missing)}), "
            f"extra={extra[:8]} ({len(extra)})"
        )
    params: ParamsDict = {}
    for key, expected_shape in specs.items():
        if key not in raw:
            continue
        arr = raw[key]
        if tuple(arr.shape) != expected_shape:
            raise ValueError(f"Shape mismatch for {key}: got {arr.shape}, expected {expected_shape}")
        params[key] = jnp.asarray(arr, dtype=jnp.float32)
    return params


def params_to_numpy_f32(params: ParamsDict) -> dict[str, np.ndarray]:
    """Single batched device_get of a parameter dict into C-contiguous host float32 numpy arrays.

    CRITICAL: On TPU XLA, transposed weights like `stem.w` may return as Fortran-ordered
    (F_CONTIGUOUS, C_CONTIGUOUS=False) numpy arrays from `jax.device_get`. `safetensors.numpy.save_file`
    dumps raw buffer bytes without converting F-order to C-order, silently scrambling the tensor!
    Always force `np.ascontiguousarray(..., dtype=np.float32)` before serialization.
    """
    clean = {k: v for k, v in params.items() if not k.startswith("_")}
    host = jax.device_get(clean)
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in host.items()}


def save_safetensors_numpy(path: str | Path, np_dict: dict[str, np.ndarray]) -> None:
    """Atomically write C-contiguous host float32 numpy arrays to a CUDA-compatible F32 safetensors file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c_dict = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in np_dict.items()}
    tmp_path = path.with_name(path.name + ".tmp")
    st_save_numpy(c_dict, str(tmp_path))
    os.replace(tmp_path, path)


def save_safetensors_params(path: str | Path, params: ParamsDict) -> None:
    """Save JAX FP32 master parameters as a CUDA-compatible F32 safetensors checkpoint."""
    save_safetensors_numpy(path, params_to_numpy_f32(params))
