"""Bit-exact F32 safetensors I/O, parameter inventory, initialization, and Region-A/B partitioning.

1:1 compatible with hydra3_cpp/cuda/v72/runtime/v72_model_params.cu.
"""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open as st_safe_open
from safetensors.numpy import load_file as st_load_numpy
from safetensors.numpy import save_file as st_save_numpy

from .config import (
    ACTION_KIND_COUNT,
    BELIEF_RANK,
    BOARDMIX_CHANNELS,
    CAND_TARGET_DIM,
    EVENT_CONV_KERNEL,
    EVENT_DIM,
    EVENT_EMB_ROWS,
    HL_GAUSS_BINS,
    LEGACY_PRIV_WIRE_WIDTH,
    LEGACY_PUBLIC_WIRE_WIDTH,
    LEGACY_V5_PRIV_WIRE_WIDTH,
    LEGACY_V5_PUBLIC_WIRE_WIDTH,
    MAX_ATTNRES_SOURCES,
    PMA_SEEDS,
    PRIV_WIRE_WIDTH,
    PUBLIC_WIRE_WIDTH,
    READOUT_GLOB_SLOTS,
    READOUT_MODE_PER_TILE,
    SCALAR_FLAG_COUNT,
    SEQ_LEN,
    WIRE_VERSION_V8,
    WIRE_VERSION_V72,
    WIRE_VERSION_V73,
    V72ModelConfig,
    default_max_events_for_wire,
)
from .s3_symmetry import project_s3_equiv_params

ParamsDict = dict[str, jax.Array]


READING_HEAD_KEYS: tuple[str, ...] = (
    "reading.w_opp_seat",
    "reading.b_opp_seat",
    "reading.w_tile_dpts",
    "reading.b_tile_dpts",
)
_OPTIONAL_READING_HEAD_KEYS: frozenset[str] = frozenset(READING_HEAD_KEYS)

# Empirical logit(p_prior) / mean biases for Actor ReadingTarget aux heads so newly attached
# heads start near marginal target frequencies while keeping w_* == 0.0 (exact 0.0 trunk/logit
# delta at step 0, avoiding the early 3.7x global-clip crush on sparse negative targets).
_READING_HEAD_INIT_B_OPP_SEAT: np.ndarray = np.asarray(
    [-2.0, -2.0, -1.0, -0.5, 1.0, -3.5, 0.15, 0.01], dtype=np.float32
)
_READING_HEAD_INIT_B_TILE_DPTS: np.ndarray = np.asarray([0.01, -3.5, -3.5], dtype=np.float32)


def _initial_reading_head_array(key: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return zero weights and prior-calibrated biases for Actor ReadingTarget heads."""
    if key == "reading.b_opp_seat":
        arr = _READING_HEAD_INIT_B_OPP_SEAT.copy()
        assert arr.shape == shape
        return arr
    if key == "reading.b_tile_dpts":
        arr = _READING_HEAD_INIT_B_TILE_DPTS.copy()
        assert arr.shape == shape
        return arr
    return np.zeros(shape, dtype=np.float32)


TOK_EXT_WIRE_KEYS: tuple[str, ...] = ("stem.w_ext",)
_OPTIONAL_TOK_EXT_WIRE_KEYS: frozenset[str] = frozenset(TOK_EXT_WIRE_KEYS)

V73_WIRE_KEYS: tuple[str, ...] = (
    "stem.w_ext",
    "scorer.w_hero_seat",
    "scorer.chi_geom_emb",
    "scorer.w_cand_feat",
)
_OPTIONAL_V73_WIRE_KEYS: frozenset[str] = frozenset(V73_WIRE_KEYS)


def _optional_wire_ext_keys(cfg: V72ModelConfig) -> frozenset[str]:
    """Return optional zero-init wire extension keys allowed when upgrading a v6 checkpoint."""
    if cfg.uses_v73_scorer:
        return _OPTIONAL_V73_WIRE_KEYS
    if cfg.has_tok_ext:
        return _OPTIONAL_TOK_EXT_WIRE_KEYS
    return frozenset()


RETRO_RESIDUAL_KEYS: tuple[str, ...] = (
    "event_gru.retro_alpha",
    "event_gru.w_censor",
)
_OPTIONAL_RETRO_RESIDUAL_KEYS: frozenset[str] = frozenset(RETRO_RESIDUAL_KEYS)

READOUT_PER_TILE_KEYS: tuple[str, ...] = (
    "readout.w_tile",
    "readout.b_tile",
    "readout.w_glob",
    "readout.b_glob",
)

BOARDMIX_BASE_KEYS: tuple[str, ...] = (
    "stem.bm_in",
    "stem.bm_dw0",
    "stem.bm_dw1",
    "stem.bm_dw2",
    "stem.bm_dw3",
    "stem.bm_pw0",
    "stem.bm_pw1",
    "stem.bm_pw2",
    "stem.bm_pw3",
    "stem.bm_g0",
    "stem.bm_g1",
    "stem.bm_g2",
    "stem.bm_g3",
    "stem.bm_gpool",
    "stem.bm_out",
)
CAND_DIRECT_KEY: str = "scorer.w_cand_direct"
CAND_TARGET_KEYS: tuple[str, ...] = ("cand_target.w", "cand_target.b")
_OPTIONAL_CAND_TARGET_KEYS: frozenset[str] = frozenset(CAND_TARGET_KEYS)

ACTOR_Q_PUB_RANK4_KEYS: tuple[str, ...] = (
    "scorer.w_q_pub_rank4",
    "scorer.b_q_pub_rank4",
)
_OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS: frozenset[str] = frozenset(ACTOR_Q_PUB_RANK4_KEYS)

BELIEF_B2_TIER_KEYS: tuple[str, ...] = ("belief.w_b2_tier", "belief.b_b2_tier")
_OPTIONAL_BELIEF_B2_TIER_KEYS: frozenset[str] = frozenset(BELIEF_B2_TIER_KEYS)

DRAW_CV37_DIM: int = 128
DRAW_CV37_KEYS: tuple[str, ...] = (
    "draw_cv37.w_ctx",
    "draw_cv37.b_ctx",
    "draw_cv37.w_tile",
    "draw_cv37.w_red5",
    "draw_cv37.w_out",
    "draw_cv37.b_out",
)
_OPTIONAL_DRAW_CV37_KEYS: frozenset[str] = frozenset(DRAW_CV37_KEYS)


def actor_q_pub_rank4_param_specs(cfg: V72ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered {safetensors_key: shape} for Actor ABC-1b Q_pub_rank4 aux head."""
    if cfg.is_priv_qcritic or cfg.uses_per_tile_readout:
        return {}
    W = cfg.width
    return {
        "scorer.w_q_pub_rank4": (4, W),
        "scorer.b_q_pub_rank4": (4,),
    }


def draw_cv37_param_specs(cfg: V72ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered {safetensors_key: shape} for PrivQ VR-3 DrawCV-37 detached head."""
    if not cfg.is_priv_qcritic:
        return {}
    W = cfg.width
    D = DRAW_CV37_DIM
    return {
        "draw_cv37.w_ctx": (D, 2 * W),
        "draw_cv37.b_ctx": (D,),
        "draw_cv37.w_tile": (D, W),
        "draw_cv37.w_red5": (D, D),
        "draw_cv37.w_out": (4, D),
        "draw_cv37.b_out": (4,),
    }


def _initial_draw_cv37_array(
    key: str,
    shape: tuple[int, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Return fan-in hidden weights and exact-zero bias/output tensors for DrawCV-37."""
    if key in ("draw_cv37.b_ctx", "draw_cv37.w_out", "draw_cv37.b_out"):
        return np.zeros(shape, dtype=np.float32)
    fan_in = int(shape[1])
    std = 1.0 / math.sqrt(float(fan_in))
    return rng.normal(0.0, std, size=shape).astype(np.float32)


def boardmix_param_specs(cfg: V72ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered {safetensors_key: shape} for opt-in BoardMix stem parameters."""
    if not cfg.enable_boardmix:
        return {}
    C = BOARDMIX_CHANNELS
    W = cfg.width
    specs: dict[str, tuple[int, ...]] = {"stem.bm_in": (C, cfg.wire_width)}
    if cfg.has_tok_ext:
        specs["stem.bm_ext"] = (C, cfg.tok_ext_cols)
    for i in range(4):
        specs[f"stem.bm_dw{i}"] = (3, C)
        specs[f"stem.bm_pw{i}"] = (C, C)
        specs[f"stem.bm_g{i}"] = (C,)
    specs["stem.bm_gpool"] = (C, 2 * C)
    specs["stem.bm_out"] = (W, C)
    return specs


def cand_target_param_specs(cfg: V72ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered {safetensors_key: shape} for Actor zero-init CandTarget aux head."""
    if cfg.is_priv_qcritic:
        return {}
    W = cfg.width
    return {
        "cand_target.w": (CAND_TARGET_DIM, W),
        "cand_target.b": (CAND_TARGET_DIM,),
    }


def v73_wire_param_specs(cfg: V72ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered {safetensors_key: shape} for zero-init wire extension params (v7.3 & v8)."""
    if not cfg.has_tok_ext:
        return {}
    W = cfg.width
    specs: dict[str, tuple[int, ...]] = {"stem.w_ext": (W, cfg.tok_ext_cols)}
    if cfg.uses_v73_scorer and (not cfg.uses_per_tile_readout):
        specs["scorer.w_hero_seat"] = (W, W)
        specs["scorer.chi_geom_emb"] = (3, W)
        specs["scorer.w_cand_feat"] = (W, cfg.cand_feat_cols)
    return specs


def reading_head_param_specs(cfg: V72ModelConfig) -> dict[str, tuple[int, ...]]:
    """Return ordered {safetensors_key: shape} for Actor zero-init ReadingTarget aux heads."""
    if cfg.is_priv_qcritic:
        return {}
    W = cfg.width
    return {
        "reading.w_opp_seat": (8, W),
        "reading.b_opp_seat": (8,),
        "reading.w_tile_dpts": (3, W),
        "reading.b_tile_dpts": (3,),
    }


def expected_param_specs(
    cfg: V72ModelConfig,
    *,
    include_reading_heads: bool = False,
    include_cand_target_head: bool = False,
) -> dict[str, tuple[int, ...]]:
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
    if not cfg.uses_per_tile_readout:
        specs["scorer.w_tile_prim"] = (W, W)
        specs["scorer.w_tile_edit"] = (W, W)
        specs["scorer.w_seat"] = (W, W)
        specs["scorer.w_glob"] = (W, W)
        if cfg.uses_v73_scorer:
            specs["scorer.w_hero_seat"] = (W, W)
        specs["scorer.w_mid"] = (W, W)
    specs["critic.w_in"] = (W, 4 * W)
    specs["critic.w_sb1"] = (W, W)
    specs["critic.w_sb2"] = (W, W)

    # Region B — Stem, Event-GRU, Norms, AttnRes, Scorer/Critic/Belief heads
    specs["stem.w"] = (W, cfg.wire_width)
    if cfg.has_tok_ext:
        specs["stem.w_ext"] = (W, cfg.tok_ext_cols)
    specs["stem.pos_emb"] = (SEQ_LEN, W)
    specs["stem.gamma"] = (W,)
    if cfg.enable_boardmix:
        specs.update(boardmix_param_specs(cfg))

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
        if cfg.retro_event_residual:
            specs["event_gru.retro_alpha"] = (EVENT_DIM,)
            specs["event_gru.w_censor"] = (W,)

    for l in range(D):
        specs[f"layers.{l}.gamma_pre_attn"] = (W,)
        specs[f"layers.{l}.gamma_q"] = (W,)
        specs[f"layers.{l}.gamma_k"] = (W,)
        if cfg.enable_graph_bias:
            specs[f"layers.{l}.b_graph"] = (H, cfg.graph_edge_types)
        specs[f"layers.{l}.gamma_pre_ffn"] = (W,)

    if cfg.enable_attn_res:
        for sub in range(cfg.num_attnres_queries):
            specs[f"attnres.q.{sub}"] = (W,)

    if cfg.rec_core_len > 0 and cfg.rec_loops > 1:
        for p in range(1, cfg.rec_loops):
            specs[f"rec.loop_emb.{p}"] = (W,)
        if cfg.untie_loop_norms:
            for local_l in range(cfg.rec_core_len):
                specs[f"rec.exec.1.{local_l}.gamma_pre_attn"] = (W,)
                specs[f"rec.exec.1.{local_l}.gamma_q"] = (W,)
                specs[f"rec.exec.1.{local_l}.gamma_k"] = (W,)
                specs[f"rec.exec.1.{local_l}.gamma_pre_ffn"] = (W,)

    specs["final_norm.gamma"] = (W,)

    if cfg.uses_per_tile_readout:
        # Mikiri Shared Per-Tile Action Readout (Region-B FP32 AdamW, 4 tensors, zero scorer.*)
        specs["readout.w_tile"] = (int(cfg.readout_tile_slots), W)
        specs["readout.b_tile"] = (int(cfg.readout_tile_slots),)
        specs["readout.w_glob"] = (READOUT_GLOB_SLOTS, W)
        specs["readout.b_glob"] = (READOUT_GLOB_SLOTS,)
    else:
        # EditScorer Region-B params
        specs["scorer.kind_emb"] = (ACTION_KIND_COUNT, W)
        specs["scorer.scal_emb"] = (SCALAR_FLAG_COUNT, W)
        specs["scorer.null_prim"] = (W,)
        specs["scorer.null_seat"] = (W,)
        specs["scorer.edit_cnt_emb"] = (4, W)
        specs["scorer.edit_red_emb"] = (W,)
        if cfg.uses_v73_scorer:
            specs["scorer.chi_geom_emb"] = (3, W)
            specs["scorer.w_cand_feat"] = (W, cfg.cand_feat_cols)
            if cfg.enable_cand_direct and (not cfg.is_priv_qcritic):
                specs[CAND_DIRECT_KEY] = (ACTION_KIND_COUNT, cfg.cand_feat_cols)
        specs["scorer.b"] = (W,)
        specs["scorer.b_mid"] = (W,)
        specs["scorer.w_out"] = (W,)
        specs["scorer.b_out"] = (1,)
        if cfg.is_priv_qcritic and cfg.enable_dist_q_rank4:
            specs["scorer.w_q_rank4"] = (4, W)
            specs["scorer.b_q_rank4"] = (4,)
            if cfg.enable_qboost_4seat:
                specs["scorer.w_q_rank4_opp"] = (12, W)
                specs["scorer.b_q_rank4_opp"] = (12,)
        if (not cfg.is_priv_qcritic) and cfg.enable_actor_q_pub_rank4:
            specs.update(actor_q_pub_rank4_param_specs(cfg))

    # ValueHead Region-B params
    specs["critic.pma_seeds"] = (PMA_SEEDS, W)
    specs["critic.b_in"] = (W,)
    specs["critic.alpha_sb1"] = (1,)
    specs["critic.alpha_sb2"] = (1,)
    if cfg.uses_critic_perm24:
        specs["critic.w_perm24"] = (24, W)
        specs["critic.b_perm24"] = (24,)
    else:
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
        if include_reading_heads:
            specs.update(reading_head_param_specs(cfg))
        if include_cand_target_head:
            specs.update(cand_target_param_specs(cfg))
    elif cfg.enable_draw_cv37_head:
        specs.update(draw_cv37_param_specs(cfg))

    return specs


def muon_slice_map(cfg: V72ModelConfig) -> dict[str, int]:
    """Return {key: num_slices} for every Region-A Muon 2D matrix (v72_model_params.cu:205-222)."""
    slices: dict[str, int] = {}
    for l in range(cfg.depth):
        slices[f"layers.{l}.w_qgkv"] = 4
        slices[f"layers.{l}.w_o"] = 1
        slices[f"layers.{l}.w_gate_up"] = 2
        slices[f"layers.{l}.w_down"] = 1
    if not cfg.uses_per_tile_readout:
        for k in (
            "scorer.w_tile_prim",
            "scorer.w_tile_edit",
            "scorer.w_seat",
            "scorer.w_glob",
            "scorer.w_mid",
        ):
            slices[k] = 1
        if cfg.uses_v73_scorer:
            slices["scorer.w_hero_seat"] = 1
    for k in (
        "critic.w_in",
        "critic.w_sb1",
        "critic.w_sb2",
    ):
        slices[k] = 1
    return slices


def count_params(params: dict[str, Any]) -> int:
    return int(sum(int(np.prod(v.shape)) for v in params.values()))


def init_model_params(
    cfg: V72ModelConfig,
    seed: int = 42,
    *,
    include_reading_heads: bool = False,
    include_cand_target_head: bool = False,
    zero_init_v73: bool = True,
) -> ParamsDict:
    """Initialize FP32 master parameters matching allocate_and_init in v72_model_params.cu:481-527."""
    rng = np.random.default_rng(seed)
    specs = expected_param_specs(
        cfg,
        include_reading_heads=include_reading_heads,
        include_cand_target_head=include_cand_target_head,
    )
    eff_d = cfg.eff_depth
    W = cfg.width
    F = cfg.ff_dim
    res_scale = 1.0 / math.sqrt(2.0 * float(eff_d))

    out: dict[str, np.ndarray] = {}
    for key, shape in specs.items():
        if (
            key.endswith(".gamma")
            or ".gamma_" in key
            or key in ("stem.bm_g0", "stem.bm_g1", "stem.bm_g2", "stem.bm_g3")
        ):
            arr = np.ones(shape, dtype=np.float32)
        elif key in _OPTIONAL_READING_HEAD_KEYS:
            arr = _initial_reading_head_array(key, shape)
        elif key in _OPTIONAL_DRAW_CV37_KEYS:
            arr = _initial_draw_cv37_array(key, shape, rng)
        elif (
            key.endswith(
                (
                    ".b",
                    ".b_mid",
                    ".b_out",
                    ".b_in",
                    ".b_rank4",
                    ".b_perm24",
                    ".b_hlgauss",
                    ".b_q_rank4",
                    ".b_q_rank4_opp",
                    ".b_q_pub_rank4",
                    ".dw1_b",
                    ".dw2_b",
                    ".gru_bx",
                    ".gru_bh",
                    ".b_graph",
                    ".b1_bias",
                    ".b_b2_wait",
                    ".b_b2_danger",
                    ".b_tile",
                    ".b_glob",
                )
            )
            or key.startswith(("attnres.q.", "rec.loop_emb."))
            or key
            in (
                "scorer.w_q_rank4",
                "scorer.w_q_rank4_opp",
                "scorer.w_q_pub_rank4",
                "critic.w_perm24",
                "stem.bm_ext",
                "stem.bm_out",
                CAND_DIRECT_KEY,
                "cand_target.w",
                "cand_target.b",
                "event_gru.retro_alpha",
                "event_gru.w_censor",
            )
            or (zero_init_v73 and key in _OPTIONAL_V73_WIRE_KEYS)
            or (key == "scorer.w_out" and cfg.is_priv_qcritic)
        ):
            arr = np.zeros(shape, dtype=np.float32)
        elif key in ("stem.bm_dw0", "stem.bm_dw1", "stem.bm_dw2", "stem.bm_dw3"):
            arr = rng.normal(0.0, 0.1, size=shape).astype(np.float32)
            arr[1, :] += np.float32(1.0)
        elif key == "stem.w_ext":
            # Native Gen-0 scratch init matching concatenated stem.w variance (1 / sqrt(wire + ext)).
            std = 1.0 / math.sqrt(float(cfg.wire_width + cfg.tok_ext_cols))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key == "scorer.chi_geom_emb":
            # Native Gen-0 scratch init matching scorer.kind_emb / edit_cnt_emb (std = 0.02).
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif key == "scorer.w_cand_feat":
            # Native Gen-0 scratch init balanced against O(1) 16-col cand_feat inputs (0.25 / sqrt(16)).
            std = 0.25 / math.sqrt(float(cfg.cand_feat_cols))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        elif key in ("critic.alpha_sb1", "critic.alpha_sb2"):
            arr = np.full(shape, 0.1, dtype=np.float32)
        elif key in ("event_gru.dw1_w", "event_gru.dw2_w"):
            # Causal-Dirac init (v7.2.1): N(0, 0.08) across k=0..4 plus +sqrt(2) on newest tap k=4.
            # Breaks Kaiming sqrt(2/5)'s 99.3% AdamW freeze while avoiding double-SiLU attenuation.
            arr = rng.normal(0.0, 0.08, size=shape).astype(np.float32)
            arr[EVENT_CONV_KERNEL - 1, :] += np.float32(math.sqrt(2.0))
        elif key in ("event_gru.gru_wx", "event_gru.gru_wh"):
            # True fan_in = EVENT_DIM (128), not fan_out (384)
            std = 1.0 / math.sqrt(float(EVENT_DIM))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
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
        elif key in ("scorer.w_out", "readout.w_tile", "readout.w_glob"):
            # Near-uniform PPO small output-head init (std = 0.02, matching CUDA v72_model_params.cu).
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        elif len(shape) == 2:
            fan_in = shape[1]
            std = 1.0 / math.sqrt(float(fan_in))
            arr = rng.normal(0.0, std, size=shape).astype(np.float32)
        else:
            # 1D embeddings (null_prim, null_seat, edit_red_emb)
            arr = rng.normal(0.0, 0.02, size=shape).astype(np.float32)
        out[key] = arr

    # SimBaV2 unit-sphere row L2 normalization at scratch init (before copying to EMA), matching CUDA.
    eps = float(cfg.rms_eps)
    for sb_key in ("critic.w_sb1", "critic.w_sb2"):
        if sb_key in out:
            w_sb = out[sb_key]
            row_inv = 1.0 / np.sqrt(np.sum(w_sb * w_sb, axis=-1, keepdims=True) + eps)
            out[sb_key] = (w_sb * row_inv).astype(np.float32)

    res = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in out.items()}
    if cfg.enable_s3_equiv:
        res = project_s3_equiv_params(res)
    return res


def ensure_cand_target_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor params with zero-init CandTarget aux head ensured.

    Existing `cand_target.*` tensors are shape-verified and preserved untouched; missing
    tensors are initialized to exact float32 zeros (`max|Delta policy_logit| == 0.0`).
    """
    if cfg.is_priv_qcritic:
        raise ValueError(
            "ensure_cand_target_params requires an Actor config (is_priv_qcritic=False)"
        )
    out: ParamsDict = dict(params)
    for key, expected_shape in cand_target_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


def ensure_actor_q_pub_rank4_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor params with zero-init ABC-1b Q_pub_rank4 head ensured."""
    if cfg.is_priv_qcritic:
        raise ValueError(
            "ensure_actor_q_pub_rank4_params requires an Actor config (is_priv_qcritic=False)"
        )
    out: ParamsDict = dict(params)
    for key, expected_shape in actor_q_pub_rank4_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


def ensure_draw_cv37_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    seed: int = 20260737,
) -> ParamsDict:
    """Return a shallow copy of PrivQ params with zero-output DrawCV-37 head ensured."""
    if not cfg.is_priv_qcritic:
        raise ValueError("ensure_draw_cv37_params requires a PrivQ config (is_priv_qcritic=True)")
    out: ParamsDict = dict(params)
    rng = np.random.default_rng(seed)
    for key, expected_shape in draw_cv37_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.asarray(
                _initial_draw_cv37_array(key, expected_shape, rng), dtype=jnp.float32
            )
    return out


def ensure_reading_head_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor params with ReadingTarget heads ensured.

    Existing `reading.*` tensors (e.g. from a resumed 119-key checkpoint) are shape-verified and
    preserved untouched; missing `reading.w_*` tensors are initialized to exact float32 zeros
    (`max|Delta policy_logit| == 0.0` and zero initial trunk gradient at Gen 0) and missing
    `reading.b_*` tensors are initialized to empirical `logit(p_prior)` biases.
    """
    if cfg.is_priv_qcritic:
        raise ValueError(
            "ensure_reading_head_params requires an Actor config (is_priv_qcritic=False)"
        )
    out: ParamsDict = dict(params)
    for key, expected_shape in reading_head_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.asarray(
                _initial_reading_head_array(key, expected_shape), dtype=jnp.float32
            )
    return out


def ensure_v73_wire_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of Actor or PrivQ params with exact zero-init v7.3 wire tensors ensured.

    Existing v7.3 tensors (`stem.w_ext`, `scorer.w_hero_seat`, `scorer.chi_geom_emb`,
    `scorer.w_cand_feat`) are shape-verified and preserved untouched; missing tensors are
    initialized to exact float32 zeros so upgrading a `wire_v6` checkpoint gives exact
    `max|Delta logit| == 0.0` at Gen 0. No-op when `cfg.wire_version < 7`.
    """
    out: ParamsDict = dict(params)
    for key, expected_shape in v73_wire_param_specs(cfg).items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


def ensure_retro_residual_params(params: ParamsDict, cfg: V72ModelConfig) -> ParamsDict:
    """Return a shallow copy of params with zero-init `retro_alpha` / `w_censor` ensured.

    Existing `event_gru.retro_alpha` / `event_gru.w_censor` tensors are shape-verified and
    preserved untouched; missing tensors are initialized to exact float32 zeros so upgrading a
    non-residual checkpoint gives exact `max|Delta logit| == 0.0` at step 0. No-op when
    `not (cfg.enable_event_gru and cfg.retro_event_residual)`.
    """
    out: ParamsDict = dict(params)
    if not (cfg.enable_event_gru and cfg.retro_event_residual):
        return out
    expected = {
        "event_gru.retro_alpha": (EVENT_DIM,),
        "event_gru.w_censor": (cfg.width,),
    }
    for key, expected_shape in expected.items():
        if key in out:
            if tuple(out[key].shape) != expected_shape:
                raise ValueError(
                    f"Shape mismatch for {key}: got {out[key].shape}, expected {expected_shape}"
                )
        else:
            out[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
    return out


_OPTIONAL_QBOOST_4SEAT_KEYS: frozenset[str] = frozenset(
    ("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
)
_PRIVQ_SKIP_FROM_ACTOR_KEYS: frozenset[str] = frozenset(
    (
        "scorer.w_out",
        "scorer.b_out",
        "scorer.w_q_rank4",
        "scorer.b_q_rank4",
        "scorer.w_q_rank4_opp",
        "scorer.b_q_rank4_opp",
    )
)
_GIT_SHA_CACHE: str | None = None


def _expand_legacy_stem_w(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    *,
    is_priv_qcritic: bool,
    ckpt_is_actor: bool = False,
) -> np.ndarray | None:
    """Zero-init expand legacy stem.w (v4 [W,96]/[W,104] & v5 [W,112]/[W,128] -> [W,128]/[W,144])."""
    if arr.ndim != 2 or len(expected_shape) != 2 or arr.shape[0] != expected_shape[0]:
        return None
    d_ckpt = int(arr.shape[1])
    d_tgt = int(expected_shape[1])
    if (not is_priv_qcritic) and d_tgt == PUBLIC_WIRE_WIDTH:
        if d_ckpt == LEGACY_V5_PUBLIC_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_V5_PUBLIC_WIRE_WIDTH] = arr
            return out
        if d_ckpt == LEGACY_PUBLIC_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_PUBLIC_WIRE_WIDTH] = arr
            return out
        return None
    if is_priv_qcritic and (not ckpt_is_actor) and d_tgt == PRIV_WIRE_WIDTH:
        if d_ckpt == LEGACY_V5_PRIV_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_V5_PUBLIC_WIRE_WIDTH] = arr[:, :LEGACY_V5_PUBLIC_WIRE_WIDTH]
            out[
                :,
                PUBLIC_WIRE_WIDTH : PUBLIC_WIRE_WIDTH
                + (LEGACY_V5_PRIV_WIRE_WIDTH - LEGACY_V5_PUBLIC_WIRE_WIDTH),
            ] = arr[:, LEGACY_V5_PUBLIC_WIRE_WIDTH:LEGACY_V5_PRIV_WIRE_WIDTH]
            return out
        if d_ckpt == LEGACY_PRIV_WIRE_WIDTH:
            out = np.zeros(expected_shape, dtype=np.float32)
            out[:, :LEGACY_PUBLIC_WIRE_WIDTH] = arr[:, :LEGACY_PUBLIC_WIRE_WIDTH]
            out[
                :,
                PUBLIC_WIRE_WIDTH : PUBLIC_WIRE_WIDTH
                + (LEGACY_PRIV_WIRE_WIDTH - LEGACY_PUBLIC_WIRE_WIDTH),
            ] = arr[:, LEGACY_PUBLIC_WIRE_WIDTH:LEGACY_PRIV_WIRE_WIDTH]
            return out
        return None
    return None


def init_privq_from_actor(
    actor_params: ParamsDict,
    privq_cfg: V72ModelConfig,
    *,
    actor_cfg: V72ModelConfig | None = None,
    seed: int = 42,
) -> ParamsDict:
    """Warm-start PrivQCritic from Actor params when architectures match; else return fresh init."""
    if not privq_cfg.is_priv_qcritic:
        raise ValueError("init_privq_from_actor requires privq_cfg.is_priv_qcritic=True")
    dst = init_model_params(privq_cfg, seed=seed)
    if actor_cfg is not None:
        if (
            actor_cfg.width != privq_cfg.width
            or actor_cfg.depth != privq_cfg.depth
            or actor_cfg.heads != privq_cfg.heads
            or actor_cfg.ff_dim != privq_cfg.ff_dim
            or actor_cfg.enable_event_gru != privq_cfg.enable_event_gru
            or actor_cfg.enable_graph_bias != privq_cfg.enable_graph_bias
            or actor_cfg.enable_attn_res != privq_cfg.enable_attn_res
            or actor_cfg.rec_core_start != privq_cfg.rec_core_start
            or actor_cfg.rec_core_len != privq_cfg.rec_core_len
            or actor_cfg.rec_loops != privq_cfg.rec_loops
            or actor_cfg.untie_loop_norms != privq_cfg.untie_loop_norms
            or actor_cfg.attnres_max_sources != privq_cfg.attnres_max_sources
            or actor_cfg.pin_prelude_attnres != privq_cfg.pin_prelude_attnres
        ):
            return dst
    else:
        # Infer architecture compatibility directly from actor parameter shapes/keys.
        stem_w = actor_params.get("stem.w")
        if stem_w is None or stem_w.ndim != 2 or int(stem_w.shape[0]) != privq_cfg.width:
            return dst
        w_down0 = actor_params.get("layers.0.w_down")
        if (
            w_down0 is None
            or w_down0.ndim != 2
            or int(w_down0.shape[0]) != privq_cfg.width
            or int(w_down0.shape[1]) != privq_cfg.ff_dim
        ):
            return dst
        bg0 = actor_params.get("layers.0.b_graph")
        if privq_cfg.enable_graph_bias != (bg0 is not None):
            return dst
        if bg0 is not None and (bg0.ndim < 2 or int(bg0.shape[0]) != privq_cfg.heads):
            return dst
        max_l = -1
        ar_q_cnt = 0
        for k in actor_params:
            if k.startswith("layers.") and k.endswith(".w_down"):
                mid = k[len("layers.") : -len(".w_down")]
                if mid.isdigit():
                    max_l = max(max_l, int(mid))
            elif k.startswith("attnres.q.") and k[len("attnres.q.") :].isdigit():
                ar_q_cnt += 1
        if (max_l + 1) != privq_cfg.depth:
            return dst
        if ("event_gru.emb_table" in actor_params) != privq_cfg.enable_event_gru:
            return dst
        if ("attnres.q.0" in actor_params) != privq_cfg.enable_attn_res:
            return dst
        if privq_cfg.enable_attn_res and ar_q_cnt != privq_cfg.num_attnres_queries:
            return dst
        privq_has_rec = privq_cfg.rec_core_len > 0 and privq_cfg.rec_loops > 1
        actor_has_rec = any(k.startswith("rec.loop_emb.") for k in actor_params)
        if actor_has_rec != privq_has_rec:
            return dst
        actor_has_untie = any(k.startswith("rec.exec.1.") for k in actor_params)
        if actor_has_untie != (privq_has_rec and privq_cfg.untie_loop_norms):
            return dst

    for key, dst_arr in list(dst.items()):
        if key in _PRIVQ_SKIP_FROM_ACTOR_KEYS or key not in actor_params:
            continue
        src_arr = actor_params[key]
        if key in ("stem.w", "stem.bm_in"):
            if (
                src_arr.ndim != 2
                or src_arr.shape[0] != dst_arr.shape[0]
                or src_arr.shape[1] > dst_arr.shape[1]
            ):
                raise ValueError(
                    f"init_privq_from_actor {key} shape mismatch: actor={src_arr.shape}, privq={dst_arr.shape}"
                )
            w_new = jnp.zeros(dst_arr.shape, dtype=jnp.float32)
            w_new = w_new.at[:, : src_arr.shape[1]].set(src_arr.astype(jnp.float32))
            dst[key] = w_new
        elif tuple(src_arr.shape) == tuple(dst_arr.shape):
            dst[key] = jnp.array(src_arr, dtype=jnp.float32, copy=True)
    return dst


def get_git_sha() -> str:
    """Return short git SHA of the current repository (cached once per process)."""
    global _GIT_SHA_CACHE
    if _GIT_SHA_CACHE is not None:
        return _GIT_SHA_CACHE
    env_sha = os.environ.get("HYDRA3_GIT_SHA", "").strip()
    if env_sha and env_sha.lower() != "unknown":
        _GIT_SHA_CACHE = env_sha
        return _GIT_SHA_CACHE
    pkg_dir = Path(__file__).resolve().parents[1]
    repo_root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            timeout=3.0,
        )
        sha = out.decode("utf-8", errors="ignore").strip()
        if sha:
            _GIT_SHA_CACHE = sha
            return _GIT_SHA_CACHE
    except (OSError, subprocess.SubprocessError):
        pass
    for marker in (pkg_dir / ".git_sha", repo_root / ".git_sha"):
        try:
            if marker.exists():
                sha = marker.read_text(encoding="utf-8").strip()
                if sha and sha.lower() != "unknown":
                    _GIT_SHA_CACHE = sha
                    return _GIT_SHA_CACHE
        except OSError:
            pass
    _GIT_SHA_CACHE = "unknown"
    return _GIT_SHA_CACHE


def load_safetensors_metadata(path: str | Path) -> dict[str, str]:
    """Read embedded safetensors `__metadata__` dictionary without loading tensor payloads."""
    with st_safe_open(str(path), framework="numpy") as f:
        meta = f.metadata()
    return dict(meta) if meta else {}


def load_safetensors_params(
    path: str | Path,
    cfg: V72ModelConfig,
    *,
    strict: bool = True,
    include_reading_heads: bool | None = None,
    include_cand_target_head: bool | None = None,
) -> ParamsDict:
    """Load F32 CUDA safetensors checkpoint into a JAX FP32 master parameter dict.

    For Actor checkpoints (`cfg.is_priv_qcritic=False`), seamlessly supports optional
    `reading.*` and `cand_target.*` auxiliary heads:
    - `include_*=None` (default): loads optional head keys if present in file, omits if absent.
    - `include_*=True`: always includes them, initializing missing tensors to zero / prior biases.
    - `include_*=False`: always omits them, ignoring extra keys if present in file.
    """
    raw = st_load_numpy(str(path))
    ckpt_is_actor = "belief.w_b1_seat" in raw
    reading_specs = reading_head_param_specs(cfg)
    has_any_reading = (not cfg.is_priv_qcritic) and any(k in raw for k in reading_specs)
    if include_reading_heads is None:
        want_reading = has_any_reading
    else:
        want_reading = bool(include_reading_heads) and (not cfg.is_priv_qcritic)
    cand_target_specs = cand_target_param_specs(cfg)
    has_any_cand_target = (not cfg.is_priv_qcritic) and any(k in raw for k in cand_target_specs)
    if include_cand_target_head is None:
        want_cand_target = has_any_cand_target
    else:
        want_cand_target = bool(include_cand_target_head) and (not cfg.is_priv_qcritic)
    specs = expected_param_specs(
        cfg,
        include_reading_heads=want_reading,
        include_cand_target_head=want_cand_target,
    )
    missing = [k for k in specs if k not in raw]
    extra = [k for k in raw if k not in specs]
    # Symmetric CUDA parity (v72_model_params.cu:1368-1376):
    # - Loading 4-seat qboost ckpt with enable_qboost_4seat=False drops optional opp keys.
    # - Loading standard PrivQ ckpt with enable_qboost_4seat=True zero-inits optional opp keys.
    if cfg.is_priv_qcritic:
        if cfg.enable_qboost_4seat:
            missing = [k for k in missing if k not in _OPTIONAL_QBOOST_4SEAT_KEYS]
        else:
            extra = [k for k in extra if k not in _OPTIONAL_QBOOST_4SEAT_KEYS]
        if cfg.enable_draw_cv37_head:
            missing = [k for k in missing if k not in _OPTIONAL_DRAW_CV37_KEYS]
        else:
            extra = [k for k in extra if k not in _OPTIONAL_DRAW_CV37_KEYS]
    else:
        if cfg.enable_actor_q_pub_rank4:
            missing = [k for k in missing if k not in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS]
        else:
            extra = [k for k in extra if k not in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS]
        if include_reading_heads is True:
            missing = [k for k in missing if k not in _OPTIONAL_READING_HEAD_KEYS]
        elif include_reading_heads is False:
            extra = [k for k in extra if k not in _OPTIONAL_READING_HEAD_KEYS]
        if include_cand_target_head is True:
            missing = [k for k in missing if k not in _OPTIONAL_CAND_TARGET_KEYS]
        elif include_cand_target_head is False:
            extra = [k for k in extra if k not in _OPTIONAL_CAND_TARGET_KEYS]
        extra = [k for k in extra if k not in _OPTIONAL_BELIEF_B2_TIER_KEYS]
    opt_wire_keys = _optional_wire_ext_keys(cfg)
    if opt_wire_keys:
        missing = [k for k in missing if k not in opt_wire_keys]
    if cfg.enable_event_gru and cfg.retro_event_residual:
        missing = [k for k in missing if k not in _OPTIONAL_RETRO_RESIDUAL_KEYS]
    if strict and (missing or extra):
        raise KeyError(
            f"Safetensors key mismatch for {path}: missing={missing[:8]} ({len(missing)}), "
            f"extra={extra[:8]} ({len(extra)})"
        )
    params: ParamsDict = {}
    draw_cv37_rng = np.random.default_rng(20260737)
    for key, expected_shape in specs.items():
        if key not in raw:
            if (
                (not cfg.is_priv_qcritic)
                and (include_reading_heads is True)
                and key in _OPTIONAL_READING_HEAD_KEYS
            ):
                params[key] = jnp.asarray(
                    _initial_reading_head_array(key, expected_shape), dtype=jnp.float32
                )
            elif (
                cfg.is_priv_qcritic
                and cfg.enable_draw_cv37_head
                and key in _OPTIONAL_DRAW_CV37_KEYS
            ):
                params[key] = jnp.asarray(
                    _initial_draw_cv37_array(key, expected_shape, draw_cv37_rng),
                    dtype=jnp.float32,
                )
            elif (
                (
                    (not cfg.is_priv_qcritic)
                    and (include_cand_target_head is True)
                    and key in _OPTIONAL_CAND_TARGET_KEYS
                )
                or (
                    (not cfg.is_priv_qcritic)
                    and cfg.enable_actor_q_pub_rank4
                    and key in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS
                )
                or (
                    cfg.is_priv_qcritic
                    and cfg.enable_qboost_4seat
                    and key in _OPTIONAL_QBOOST_4SEAT_KEYS
                )
                or (key in opt_wire_keys)
                or (
                    cfg.enable_event_gru
                    and cfg.retro_event_residual
                    and key in _OPTIONAL_RETRO_RESIDUAL_KEYS
                )
            ):
                params[key] = jnp.zeros(expected_shape, dtype=jnp.float32)
            continue
        arr = raw[key]
        if arr.dtype != np.float32:
            raise ValueError(f"Dtype mismatch for {key}: got {arr.dtype}, expected float32")
        if tuple(arr.shape) != expected_shape:
            expanded = (
                _expand_legacy_stem_w(
                    arr,
                    expected_shape,
                    is_priv_qcritic=cfg.is_priv_qcritic,
                    ckpt_is_actor=ckpt_is_actor,
                )
                if key == "stem.w"
                else None
            )
            if expanded is None:
                raise ValueError(
                    f"Shape mismatch for {key}: got {arr.shape}, expected {expected_shape}"
                )
            arr = expanded
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite weights detected in {path} tensor {key!r}")
        params[key] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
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


def verify_numpy_params_for_save(np_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Enforce C-contiguity, exact F32 dtype, and finite norms before writing any checkpoint."""
    c_dict: dict[str, np.ndarray] = {}
    for k, v in np_dict.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not arr.flags.c_contiguous:
            raise ValueError(f"Save canary failed: tensor {k!r} is not C-contiguous")
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Save canary failed: non-finite value in tensor {k!r}")
        c_dict[k] = arr
    return c_dict


def _atomic_save_safetensors(
    path: str | Path,
    tensors: dict[str, np.ndarray],
    metadata: dict[str, str] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean_meta = {str(k): str(v) for k, v in metadata.items()} if metadata else None
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        st_save_numpy(tensors, str(tmp_path), metadata=clean_meta)
        with open(tmp_path, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        try:
            dir_fd = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def save_safetensors_numpy(
    path: str | Path,
    np_dict: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
    privq_factorization_a: bool | None = None,
    cfg: V72ModelConfig | None = None,
) -> None:
    """Atomically write C-contiguous finite F32 arrays to safetensors (`*.tmp.<pid>` + `fsync` + `os.replace`)."""
    c_dict = verify_numpy_params_for_save(np_dict)
    meta_out: dict[str, str] = dict(metadata) if metadata is not None else {}
    if cfg is not None:
        meta_out["wire_version"] = str(int(cfg.wire_version))
        meta_out["max_events"] = str(int(cfg.max_events))
        meta_out["enable_s3_equiv"] = "true" if cfg.enable_s3_equiv else "false"
        if cfg.uses_per_tile_readout:
            meta_out["readout_mode"] = str(cfg.readout_mode)
            meta_out["readout_tile_slots"] = str(int(cfg.readout_tile_slots))
        if cfg.uses_critic_perm24:
            meta_out["critic_perm24"] = "true"
        if cfg.uses_critic_assign4x4:
            meta_out["critic_assign4x4"] = "true"
        if cfg.retro_event_pool:
            meta_out["retro_event_pool"] = "true"
        if cfg.retro_event_residual:
            meta_out["retro_event_residual"] = "true"
        if cfg.rec_core_len > 0 or cfg.rec_loops > 1 or cfg.rec_core_start != 0:
            meta_out["rec_core_start"] = str(int(cfg.rec_core_start))
            meta_out["rec_core_len"] = str(int(cfg.rec_core_len))
            meta_out["rec_loops"] = str(int(cfg.rec_loops))
        if cfg.untie_loop_norms:
            meta_out["untie_loop_norms"] = "true"
        if cfg.attnres_max_sources != MAX_ATTNRES_SOURCES:
            meta_out["attnres_max_sources"] = str(int(cfg.attnres_max_sources))
        if cfg.pin_prelude_attnres:
            meta_out["pin_prelude_attnres"] = "true"
    else:
        has_v73_scorer = any(
            k in c_dict for k in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat")
        )
        has_stem_ext = "stem.w_ext" in c_dict
        if has_v73_scorer:
            inferred_wv = WIRE_VERSION_V73
        elif has_stem_ext:
            inferred_wv = WIRE_VERSION_V8
        else:
            inferred_wv = WIRE_VERSION_V72
        meta_out.setdefault("wire_version", str(inferred_wv))
        meta_out.setdefault("max_events", str(default_max_events_for_wire(inferred_wv)))
        if "readout.w_tile" in c_dict:
            meta_out.setdefault("readout_mode", READOUT_MODE_PER_TILE)
            meta_out.setdefault("readout_tile_slots", str(int(c_dict["readout.w_tile"].shape[0])))
        if "critic.w_perm24" in c_dict:
            meta_out.setdefault("critic_perm24", "true")
        if ("event_gru.retro_alpha" in c_dict) or ("event_gru.w_censor" in c_dict):
            meta_out.setdefault("retro_event_residual", "true")
    if privq_factorization_a is not None:
        meta_out["privq_factorization_a"] = "true" if privq_factorization_a else "false"
    _atomic_save_safetensors(path, c_dict, metadata=meta_out)


def save_safetensors_params(
    path: str | Path,
    params: ParamsDict,
    *,
    metadata: dict[str, str] | None = None,
    privq_factorization_a: bool | None = None,
    cfg: V72ModelConfig | None = None,
) -> None:
    """Save JAX FP32 master parameters as an atomic CUDA-compatible F32 safetensors checkpoint."""
    save_safetensors_numpy(
        path,
        params_to_numpy_f32(params),
        metadata=metadata,
        privq_factorization_a=privq_factorization_a,
        cfg=cfg,
    )


def compute_canary_logit_hash(
    params: ParamsDict | dict[str, np.ndarray],
    cfg: V72ModelConfig,
) -> str:
    """Compute deterministic fixed-input forward logit hash for save-time TPU/CUDA parity canary.

    Uses a fixed synthetic B=1 state containing a kPubEvChi (kind=3) event and 4 legal actions,
    verifies finite outputs, and hashes rounded FP32 action logits + value logits into a 16-hex digest.
    For `wire_version >= 7`, generates fixed `tok_ext` and `cand_feat` inputs after `tok` so a
    zero-init upgraded `wire_v6` checkpoint produces the exact same canary hash as under `wire_v6`.
    """
    from .model import forward_model

    rng = np.random.default_rng(20260720)
    tok = jnp.asarray(
        rng.normal(0.0, 0.25, (1, SEQ_LEN, cfg.wire_width)).astype(np.float32), dtype=jnp.bfloat16
    )
    tok_ext: jax.Array | None = None
    cand_feat: jax.Array | None = None
    if cfg.has_tok_ext:
        tok_ext = jnp.asarray(
            rng.normal(0.0, 0.25, (1, SEQ_LEN, cfg.tok_ext_cols)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
    if cfg.has_cand_feat:
        cand_feat = jnp.asarray(
            rng.normal(0.0, 0.25, (1, 32, cfg.cand_feat_cols)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
    ev = np.zeros((1, cfg.max_events), dtype=np.uint32)
    # Include a discard (kind=1) and a kPubEvChi (kind=3, tile=4, meld_lo=3) so Event-GRU Chi is exercised!
    ev[0, 0] = np.uint32((0 & 3) | (1 << 2) | (4 << 6) | (0 << 12) | (1 << 13) | (0 << 16))
    ev[0, 1] = np.uint32((1 & 3) | (3 << 2) | (4 << 6) | (0 << 12) | (2 << 13) | (3 << 16))
    el = jnp.asarray([2], dtype=jnp.int32)
    desc_bk = np.full((1, 32, 16), -1, dtype=np.int8)
    for k in range(4):
        desc_bk[0, k, 0] = k
        desc_bk[0, k, 1] = 1
        desc_bk[0, k, 3] = k * 4
        desc_bk[0, k, 7] = k * 4
    lcs = jnp.asarray([4], dtype=jnp.int32)
    p_jax = {
        k: (
            v
            if isinstance(v, jax.Array)
            else jnp.asarray(np.ascontiguousarray(v, dtype=np.float32))
        )
        for k, v in params.items()
        if not k.startswith("_")
    }
    out = forward_model(
        p_jax,
        cfg,
        tok,
        tokens_ext_bf16=tok_ext,
        events_u32=jnp.asarray(ev),
        event_lens=el,
        desc_bk=jnp.asarray(desc_bk),
        cand_feat_bf16=cand_feat,
        legal_counts=lcs,
        return_dense_bk=True,
        skip_value_head=False,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out.action_logits is not None and out.rank4_logits is not None
    a_np = np.asarray(jax.device_get(out.action_logits[0, :4]), dtype=np.float32)
    r_np = np.asarray(jax.device_get(out.rank4_logits[0, 0, :]), dtype=np.float32)
    if not (bool(np.all(np.isfinite(a_np))) and bool(np.all(np.isfinite(r_np)))):
        raise ValueError("Canary forward check failed: non-finite logits!")
    # Quantize to 1e-3 to stay robust to benign BF16 rounding while catching any layout/transpose corruption
    q_vec = np.round(np.concatenate([a_np, r_np], axis=0), 3).astype(np.float32)
    return hashlib.sha256(np.ascontiguousarray(q_vec).tobytes()).hexdigest()[:16]


def opt_state_to_numpy(opt_state: Any) -> dict[str, np.ndarray]:
    """Snapshot an `OptState` into a flat host dict ready for atomic safetensors serialization."""
    step_i = int(np.asarray(jax.device_get(opt_state.step)).reshape(-1)[0])
    host_muon = jax.device_get(opt_state.muon_m)
    host_am = jax.device_get(opt_state.adam_m)
    host_av = jax.device_get(opt_state.adam_v)
    raw_hb = getattr(opt_state, "hyperball_r", None)
    host_hb = jax.device_get(raw_hb) if raw_hb is not None else None
    raw_gpa = getattr(opt_state, "gpa_z", None)
    host_gpa = jax.device_get(raw_gpa) if raw_gpa is not None else None
    out: dict[str, np.ndarray] = {"__opt__.step": np.array([step_i], dtype=np.int64)}
    for k, v in host_muon.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in opt_state.muon_m[{k!r}]")
        out[f"muon_m.{k}"] = arr
    for k, v in host_am.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in opt_state.adam_m[{k!r}]")
        out[f"adam_m.{k}"] = arr
    for k, v in host_av.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value in opt_state.adam_v[{k!r}]")
        out[f"adam_v.{k}"] = arr
    if host_hb is not None:
        for k, v in host_hb.items():
            arr = np.ascontiguousarray(v, dtype=np.float32)
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite value in opt_state.hyperball_r[{k!r}]")
            out[f"hyperball_r.{k}"] = arr
    if host_gpa is not None:
        for k, v in host_gpa.items():
            arr = np.ascontiguousarray(v, dtype=np.float32)
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite value in opt_state.gpa_z[{k!r}]")
            out[f"gpa_z.{k}"] = arr
    return out


def save_opt_state_numpy(
    path: str | Path,
    opt_np: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Atomically write a host `opt_state` numpy dict to `opt_state.safetensors`."""
    c_dict: dict[str, np.ndarray] = {}
    for k, v in opt_np.items():
        if k == "__opt__.step":
            c_dict[k] = np.ascontiguousarray(v, dtype=np.int64)
        else:
            arr = np.ascontiguousarray(v, dtype=np.float32)
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite optimizer tensor {k!r}")
            c_dict[k] = arr
    _atomic_save_safetensors(path, c_dict, metadata=metadata)


def save_opt_state_safetensors(
    path: str | Path,
    opt_state: Any,
    *,
    metadata: dict[str, str] | None = None,
) -> None:
    """Atomically persist `OptState` (`step`, `muon_m`, `adam_m`, `adam_v`) for zero-shock resume."""
    save_opt_state_numpy(path, opt_state_to_numpy(opt_state), metadata=metadata)


def load_opt_state_safetensors(
    path: str | Path,
    params: ParamsDict,
    cfg: V72ModelConfig,
    *,
    use_muon: bool = True,
    strict: bool = True,
    device: jax.Device | None = None,
    enable_hyperball: bool | None = None,
    opt_mode: str = "muon",
    pion_warmup_adam: bool | None = None,
    enable_smooth_gpa: bool | None = None,
) -> Any:
    """Load `OptState` from `opt_state.safetensors`, verifying keys/finiteness and expanding legacy `stem.w`."""
    from .optim import OptState, init_opt_state

    raw = st_load_numpy(str(path))
    ckpt_is_actor = ("belief.w_b1_seat" in raw) or any(
        f"{pref}.belief.w_b1_seat" in raw for pref in ("muon_m", "adam_m", "adam_v", "gpa_z")
    )
    slices_cfg = muon_slice_map(cfg)
    has_hb_raw = any(k.startswith("hyperball_r.") for k in raw)
    has_gpa_raw = any(k.startswith("gpa_z.") for k in raw)
    has_ra_adam_raw = bool(use_muon and any(f"adam_m.{k}" in raw for k in slices_cfg))
    eff_hb = has_hb_raw if enable_hyperball is None else bool(enable_hyperball)
    eff_gpa = (
        (has_gpa_raw and (not cfg.is_priv_qcritic))
        if enable_smooth_gpa is None
        else bool(enable_smooth_gpa and (not cfg.is_priv_qcritic))
    )
    eff_pw = has_ra_adam_raw if pion_warmup_adam is None else bool(pion_warmup_adam)
    template = init_opt_state(
        params,
        cfg,
        use_muon=use_muon,
        enable_hyperball=eff_hb,
        opt_mode=opt_mode,
        pion_warmup_adam=eff_pw,
        enable_smooth_gpa=eff_gpa,
    )
    if "__opt__.step" in raw:
        step_val = int(np.asarray(raw["__opt__.step"]).reshape(-1)[0])
    else:
        if strict:
            raise KeyError(f"Missing '__opt__.step' in {path}")
        step_val = 0

    def _load_bucket(
        prefix: str,
        tmpl: ParamsDict,
        *,
        allow_missing_ra: bool = False,
        allow_all_missing: bool = False,
    ) -> ParamsDict:
        res: ParamsDict = {}
        for k, v_tmpl in tmpl.items():
            rk = f"{prefix}.{k}"
            if rk not in raw:
                if allow_all_missing:
                    res[k] = v_tmpl
                    continue
                if (
                    cfg.is_priv_qcritic
                    and cfg.enable_qboost_4seat
                    and k in _OPTIONAL_QBOOST_4SEAT_KEYS
                ):
                    res[k] = v_tmpl
                    continue
                if (
                    cfg.is_priv_qcritic
                    and cfg.enable_draw_cv37_head
                    and k in _OPTIONAL_DRAW_CV37_KEYS
                ):
                    res[k] = v_tmpl
                    continue
                if (not cfg.is_priv_qcritic) and (
                    k in _OPTIONAL_READING_HEAD_KEYS
                    or k in _OPTIONAL_CAND_TARGET_KEYS
                    or (cfg.enable_actor_q_pub_rank4 and k in _OPTIONAL_ACTOR_Q_PUB_RANK4_KEYS)
                ):
                    res[k] = v_tmpl
                    continue
                if k in _optional_wire_ext_keys(cfg):
                    res[k] = v_tmpl
                    continue
                if (
                    cfg.enable_event_gru
                    and cfg.retro_event_residual
                    and (k in _OPTIONAL_RETRO_RESIDUAL_KEYS)
                ):
                    res[k] = v_tmpl
                    continue
                if allow_missing_ra and (k in slices_cfg):
                    res[k] = v_tmpl
                    continue
                if strict:
                    raise KeyError(f"Missing optimizer tensor {rk!r} in {path}")
                res[k] = v_tmpl
                continue
            arr = raw[rk]
            if tuple(arr.shape) != tuple(v_tmpl.shape):
                expanded = (
                    _expand_legacy_stem_w(
                        arr,
                        tuple(int(d) for d in v_tmpl.shape),
                        is_priv_qcritic=cfg.is_priv_qcritic,
                        ckpt_is_actor=ckpt_is_actor,
                    )
                    if k == "stem.w"
                    else None
                )
                if expanded is None:
                    raise ValueError(
                        f"Shape mismatch for {rk!r}: got {arr.shape}, expected {v_tmpl.shape}"
                    )
                arr = expanded
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite optimizer tensor {rk!r} in {path}")
            res[k] = jnp.asarray(np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32)
        return res

    hb_loaded: ParamsDict | None = None
    if template.hyperball_r is not None:
        hb_loaded = {}
        for k, v_tmpl in template.hyperball_r.items():
            rk = f"hyperball_r.{k}"
            if rk not in raw:
                hb_loaded[k] = v_tmpl
                continue
            arr = raw[rk]
            if tuple(arr.shape) != tuple(v_tmpl.shape):
                if strict:
                    raise ValueError(
                        f"Shape mismatch for {rk!r}: got {arr.shape}, expected {v_tmpl.shape}"
                    )
                hb_loaded[k] = v_tmpl
                continue
            if not bool(np.all(np.isfinite(arr))):
                raise ValueError(f"Non-finite optimizer tensor {rk!r} in {path}")
            hb_loaded[k] = jnp.asarray(
                np.ascontiguousarray(arr, dtype=np.float32), dtype=jnp.float32
            )

    gpa_z_loaded: ParamsDict | None = (
        _load_bucket("gpa_z", template.gpa_z, allow_all_missing=(not has_gpa_raw))
        if template.gpa_z is not None
        else None
    )

    opt = OptState(
        step=jnp.int32(step_val),
        muon_m=_load_bucket("muon_m", template.muon_m),
        adam_m=_load_bucket(
            "adam_m", template.adam_m, allow_missing_ra=(eff_pw and not has_ra_adam_raw)
        ),
        adam_v=_load_bucket(
            "adam_v", template.adam_v, allow_missing_ra=(eff_pw and not has_ra_adam_raw)
        ),
        hyperball_r=hb_loaded,
        gpa_z=gpa_z_loaded,
    )
    return jax.device_put(opt, device) if device is not None else opt
