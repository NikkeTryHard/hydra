from __future__ import annotations

import math
from typing import Any

import jax
import numpy as np

from ..config import (
    ACTION_KIND_COUNT,
    BELIEF_RANK,
    BOARDMIX_CHANNELS,
    CAND_TARGET_DIM,
    EVENT_CONV_KERNEL,
    EVENT_DIM,
    EVENT_EMB_ROWS,
    HL_GAUSS_BINS,
    PMA_SEEDS,
    READOUT_GLOB_SLOTS,
    SCALAR_FLAG_COUNT,
    SEQ_LEN,
    V72ModelConfig,
)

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

_OPTIONAL_QBOOST_4SEAT_KEYS: frozenset[str] = frozenset(
    ("scorer.w_q_rank4_opp", "scorer.b_q_rank4_opp")
)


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
