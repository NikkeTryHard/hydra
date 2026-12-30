"""Configuration, presets, static Mahjong graph topology, and TPU capability detection.

Matches hydra3_cpp/include/hydra3/v72/v72_config.hpp, v72_model.hpp, and
v8_attn_common.cuh bit-for-bit.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

from . import (
    constants,
    graph_edges,
    model_cfg,
    model_ckpt,
    rl_cfg,
    tpu_caps,
    wire_layout,
)

ACTION_KIND_COUNT = constants.ACTION_KIND_COUNT
BELIEF_RANK = constants.BELIEF_RANK
BOARDMIX_CHANNELS = constants.BOARDMIX_CHANNELS
CAND_TARGET_DIM = constants.CAND_TARGET_DIM
EDM2_MAX_SIGMA_REL = constants.EDM2_MAX_SIGMA_REL
EVENT_CONV_KERNEL = constants.EVENT_CONV_KERNEL
EVENT_DIM = constants.EVENT_DIM
EVENT_EMB_ROWS = constants.EVENT_EMB_ROWS
GRAPH_EDGE_TYPES = constants.GRAPH_EDGE_TYPES
GRAPH_EDGE_TYPES_DIRECTED = constants.GRAPH_EDGE_TYPES_DIRECTED
HEAD_DIM = constants.HEAD_DIM
HL_GAUSS_BINS = constants.HL_GAUSS_BINS
HL_GAUSS_MAX = constants.HL_GAUSS_MAX
HL_GAUSS_MIN = constants.HL_GAUSS_MIN
HL_GAUSS_SIGMA = constants.HL_GAUSS_SIGMA
K_SUBS_PER_BLK = constants.K_SUBS_PER_BLK
MAX_ATTNRES_SOURCES = constants.MAX_ATTNRES_SOURCES
MULTI_UTILITY_PROFILES = constants.MULTI_UTILITY_PROFILES
PION_PROMO = constants.PION_PROMO
PION_SUPP = constants.PION_SUPP
PMA_SEEDS = constants.PMA_SEEDS
POLAR_EXPRESS_5 = constants.POLAR_EXPRESS_5
READOUT_GLOB_SLOTS = constants.READOUT_GLOB_SLOTS
READOUT_MODE_EDIT = constants.READOUT_MODE_EDIT
READOUT_MODE_PER_TILE = constants.READOUT_MODE_PER_TILE
RED5_FACES = constants.RED5_FACES
SCALAR_FLAG_COUNT = constants.SCALAR_FLAG_COUNT
SCORE_UNIT_PTS = constants.SCORE_UNIT_PTS
VR2_AIVAT_CHANNELS = constants.VR2_AIVAT_CHANNELS
VR2_RIDGE_DIM = constants.VR2_RIDGE_DIM
KernelBackend = constants.KernelBackend
UtilityMode = constants.UtilityMode
edm2_key_for_sigma = constants.edm2_key_for_sigma
hlgauss_bin_edges = constants.hlgauss_bin_edges
parse_edm2_sigmas = constants.parse_edm2_sigmas
parse_multi_utility_mix = constants.parse_multi_utility_mix
payoff_vector = constants.payoff_vector
payoff_vector_f64 = constants.payoff_vector_f64
resolve_default_vgrp_ckpt = constants.resolve_default_vgrp_ckpt
attnres_source_slots = graph_edges.attnres_source_slots
attnres_stage_base_slots = graph_edges.attnres_stage_base_slots
build_edge_type_39x39 = graph_edges.build_edge_type_39x39
build_edge_type_39x39_directed = graph_edges.build_edge_type_39x39_directed
PRESETS = model_cfg.PRESETS
V72ModelConfig = model_cfg.V72ModelConfig
make_v72_model_config = model_cfg.make_v72_model_config
supports_vertical_vmem_backbone = model_cfg.supports_vertical_vmem_backbone
_ckpt_matches_preset = model_ckpt._ckpt_matches_preset
infer_model_cfg_from_ckpt = model_ckpt.infer_model_cfg_from_ckpt
infer_preset_from_ckpt = model_ckpt.infer_preset_from_ckpt
V72RlConfig = rl_cfg.V72RlConfig
TpuKernelConfig = tpu_caps.TpuKernelConfig
detect_tpu_kernel_config = tpu_caps.detect_tpu_kernel_config
resolve_tpu_backend = tpu_caps.resolve_tpu_backend
CAND_FEAT_COLS_V73 = wire_layout.CAND_FEAT_COLS_V73
LEGACY_PRIV_EXTRA_COLS = wire_layout.LEGACY_PRIV_EXTRA_COLS
LEGACY_PRIV_WIRE_WIDTH = wire_layout.LEGACY_PRIV_WIRE_WIDTH
LEGACY_PUBLIC_WIRE_WIDTH = wire_layout.LEGACY_PUBLIC_WIRE_WIDTH
LEGACY_V5_PRIV_WIRE_WIDTH = wire_layout.LEGACY_V5_PRIV_WIRE_WIDTH
LEGACY_V5_PUBLIC_WIRE_WIDTH = wire_layout.LEGACY_V5_PUBLIC_WIRE_WIDTH
MAX_EVENTS = wire_layout.MAX_EVENTS
MAX_EVENTS_V8 = wire_layout.MAX_EVENTS_V8
MAX_EVENTS_V72 = wire_layout.MAX_EVENTS_V72
MAX_EVENTS_V73 = wire_layout.MAX_EVENTS_V73
PRIV_EXTRA_COLS = wire_layout.PRIV_EXTRA_COLS
PRIV_WIRE_WIDTH = wire_layout.PRIV_WIRE_WIDTH
PUBLIC_WIRE_WIDTH = wire_layout.PUBLIC_WIRE_WIDTH
SEQ_LEN = wire_layout.SEQ_LEN
TOK_EXT_COLS_V8 = wire_layout.TOK_EXT_COLS_V8
TOK_EXT_COLS_V73 = wire_layout.TOK_EXT_COLS_V73
WIRE_VERSION_V8 = wire_layout.WIRE_VERSION_V8
WIRE_VERSION_V72 = wire_layout.WIRE_VERSION_V72
WIRE_VERSION_V73 = wire_layout.WIRE_VERSION_V73
default_max_events_for_wire = wire_layout.default_max_events_for_wire
wire_has_cand_feat = wire_layout.wire_has_cand_feat
wire_has_tok_ext = wire_layout.wire_has_tok_ext


_SUBMODULE_NAMES = [
    "constants",
    "wire_layout",
    "graph_edges",
    "model_cfg",
    "model_ckpt",
    "rl_cfg",
    "rl_validation",
    "tpu_caps",
]


def __getattr__(name: str) -> Any:
    for sub in _SUBMODULE_NAMES:
        mod = import_module(f".{sub}", __name__)
        if hasattr(mod, name):
            return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
