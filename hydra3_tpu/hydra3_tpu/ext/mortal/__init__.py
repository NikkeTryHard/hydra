"""Mortal v4 FP32/TF32/BF16 JAX neural backbone + Dueling DQN."""

from __future__ import annotations

from pathlib import Path as Path
from typing import Any as Any
from typing import NamedTuple as NamedTuple

import jax as jax
import jax.numpy as jnp
import numpy as np
from jax import lax as lax
from safetensors.numpy import load_file as st_load_numpy

from hydra3_tpu.ext.mortal import blocks as blocks
from hydra3_tpu.ext.mortal import infer as infer
from hydra3_tpu.ext.mortal import weights as weights
from hydra3_tpu.ext.mortal.blocks import _conv1d_k3_pad1_nlc as _conv1d_k3_pad1_nlc
from hydra3_tpu.ext.mortal.blocks import _linear_f32 as _linear_f32
from hydra3_tpu.ext.mortal.blocks import _mortal_dqn_from_hc_flat as _mortal_dqn_from_hc_flat
from hydra3_tpu.ext.mortal.blocks import _mortal_v4_head_dqn_tiled as _mortal_v4_head_dqn_tiled
from hydra3_tpu.ext.mortal.blocks import _precision_spec as _precision_spec
from hydra3_tpu.ext.mortal.blocks import mish_f32 as mish_f32
from hydra3_tpu.ext.mortal.blocks import (
    mortal_v4_forward_xla as mortal_v4_forward_xla,
)
from hydra3_tpu.ext.mortal.blocks import mortal_v4_head_dqn as mortal_v4_head_dqn
from hydra3_tpu.ext.mortal.blocks import mortal_v4_stem as mortal_v4_stem
from hydra3_tpu.ext.mortal.blocks import mortal_v4_trunk_xla as mortal_v4_trunk_xla
from hydra3_tpu.ext.mortal.infer import _is_tpu_target as _is_tpu_target
from hydra3_tpu.ext.mortal.infer import _mortal_v4_stem_packed as _mortal_v4_stem_packed
from hydra3_tpu.ext.mortal.infer import _mortal_v4_stem_tiled as _mortal_v4_stem_tiled
from hydra3_tpu.ext.mortal.infer import _parse_packed_obs_3d as _parse_packed_obs_3d
from hydra3_tpu.ext.mortal.infer import mortal_v4_forward as mortal_v4_forward
from hydra3_tpu.ext.mortal.infer import mortal_v4_forward_packed as mortal_v4_forward_packed
from hydra3_tpu.ext.mortal.infer import pack_mortal_obs_np as pack_mortal_obs_np
from hydra3_tpu.ext.mortal.infer import unpack_mortal_obs_packed as unpack_mortal_obs_packed
from hydra3_tpu.ext.mortal.weights import _LOG2E as _LOG2E
from hydra3_tpu.ext.mortal.weights import MORTAL_ACT_SPACE as MORTAL_ACT_SPACE
from hydra3_tpu.ext.mortal.weights import MORTAL_DQN_OUT as MORTAL_DQN_OUT
from hydra3_tpu.ext.mortal.weights import MORTAL_EXPECTED_TENSORS as MORTAL_EXPECTED_TENSORS
from hydra3_tpu.ext.mortal.weights import MORTAL_FALLBACK_ACT as MORTAL_FALLBACK_ACT
from hydra3_tpu.ext.mortal.weights import MORTAL_FC_DIM as MORTAL_FC_DIM
from hydra3_tpu.ext.mortal.weights import MORTAL_FLAT_DIM as MORTAL_FLAT_DIM
from hydra3_tpu.ext.mortal.weights import MORTAL_HEAD_CH as MORTAL_HEAD_CH
from hydra3_tpu.ext.mortal.weights import MORTAL_ILLEGAL_Q as MORTAL_ILLEGAL_Q
from hydra3_tpu.ext.mortal.weights import MortalV4Params as MortalV4Params
from hydra3_tpu.ext.mortal.weights import _split_conv_k3_to_taps as _split_conv_k3_to_taps
from hydra3_tpu.ext.mortal.weights import expected_mortal_v4_specs as expected_mortal_v4_specs
from hydra3_tpu.ext.mortal.weights import load_mortal_v4_params as load_mortal_v4_params
from hydra3_tpu.ext.mortal.weights import (
    make_synthetic_mortal_v4_params as make_synthetic_mortal_v4_params,
)
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_CA_HIDDEN as MORTAL_CA_HIDDEN
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_CONV_CH as MORTAL_CONV_CH
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_IN_CH as MORTAL_IN_CH
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_NUM_BLOCKS as MORTAL_NUM_BLOCKS
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_PACKED_BIN_BITS as MORTAL_PACKED_BIN_BITS
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_PACKED_BIN_CH as MORTAL_PACKED_BIN_CH
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_PACKED_BIN_WORDS as MORTAL_PACKED_BIN_WORDS
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_PACKED_CONT_CH as MORTAL_PACKED_CONT_CH
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_PACKED_SEGMENTS as MORTAL_PACKED_SEGMENTS
from hydra3_tpu.ext.mortal_b54_vmem import MORTAL_SEQ_LEN as MORTAL_SEQ_LEN
from hydra3_tpu.ext.mortal_b54_vmem import MortalB54VmemWeights as MortalB54VmemWeights
from hydra3_tpu.ext.mortal_b54_vmem import choose_mortal_bt_c as choose_mortal_bt_c
from hydra3_tpu.ext.mortal_b54_vmem import mortal_b54_pallas_tiled as mortal_b54_pallas_tiled
from hydra3_tpu.ext.mortal_b54_vmem import (
    pack_mortal_stem_split_weights as pack_mortal_stem_split_weights,
)

_SUBMODULES = (weights, blocks, infer)
_REEXPORTED = (jnp, np, st_load_numpy)

__all__ = [
    "MORTAL_ACT_SPACE",
    "MORTAL_CA_HIDDEN",
    "MORTAL_CONV_CH",
    "MORTAL_DQN_OUT",
    "MORTAL_EXPECTED_TENSORS",
    "MORTAL_FALLBACK_ACT",
    "MORTAL_FC_DIM",
    "MORTAL_FLAT_DIM",
    "MORTAL_HEAD_CH",
    "MORTAL_ILLEGAL_Q",
    "MORTAL_IN_CH",
    "MORTAL_NUM_BLOCKS",
    "MORTAL_PACKED_BIN_CH",
    "MORTAL_PACKED_BIN_WORDS",
    "MORTAL_PACKED_CONT_CH",
    "MORTAL_PACKED_SEGMENTS",
    "MORTAL_SEQ_LEN",
    "MortalV4Params",
    "expected_mortal_v4_specs",
    "load_mortal_v4_params",
    "make_synthetic_mortal_v4_params",
    "mish_f32",
    "mortal_v4_forward",
    "mortal_v4_forward_packed",
    "mortal_v4_forward_xla",
    "mortal_v4_head_dqn",
    "mortal_v4_stem",
    "mortal_v4_trunk_xla",
    "pack_mortal_obs_np",
    "unpack_mortal_obs_packed",
]
