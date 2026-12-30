"""TPU v6e S39 packed-kernel package (attention, PMA-4, BeliefHeads)."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.config import BELIEF_RANK, RED5_FACES, SEQ_LEN
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.attn_s39.attn3_ar_fwd import (
    make_attn3_fused_ar_op,
    make_attn_s39_packed_op,
    make_attn_s39_prepacked_op,
)
from hydra3_tpu.kernels.arch.v6e.attn_s39.ops import (
    _belief_sb_bwd_pallas,
    _belief_sb_fwd_pallas,
    _belief_sb_proj_pallas_bwd,
    _belief_sb_proj_pallas_fwd,
    _belief_sb_proj_pallas_impl,
    _pma4_sb_bwd_pallas,
    _pma4_sb_fwd_pallas,
    _pma4_sb_pool_pallas_bwd,
    _pma4_sb_pool_pallas_fwd,
    _pma4_sb_pool_pallas_impl,
    _unpack_belief_sb_outputs,
    belief_heads_sb_proj_pallas,
    pma4_sb_pool_pallas,
)
from hydra3_tpu.kernels.arch.v6e.attn_s39.pack_utils import (
    _BELIEF_G_ZR_NP,
    _BELIEF_S_R5_T_NP,
    _BELIEF_TILE_MASK_NP,
    _LN2,
    _LOG2E,
    _PMA4_VALID_16X128_NP,
    _build_belief_sb_tables,
    _build_packed_128_tables,
    _build_pma4_valid_16x128,
    _choose_head_sb_tile,
    _init_2sb_zero_blocks,
    pack_games_3_3d,
    pack_games_6_3d,
    unpack_games_3_3d,
    unpack_games_6_3d,
)
from hydra3_tpu.kernels.arch.v6e.attn_s39.s39_bwd import _attn3_fused_ar_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.attn_s39.s39_fwd import _attn3_fused_ar_fwd_pallas

__all__ = [
    "BELIEF_RANK",
    "RED5_FACES",
    "SEQ_LEN",
    "_BELIEF_G_ZR_NP",
    "_BELIEF_S_R5_T_NP",
    "_BELIEF_TILE_MASK_NP",
    "_LN2",
    "_LOG2E",
    "_PMA4_VALID_16X128_NP",
    "_attn3_fused_ar_bwd_pallas",
    "_attn3_fused_ar_fwd_pallas",
    "_belief_sb_bwd_pallas",
    "_belief_sb_fwd_pallas",
    "_belief_sb_proj_pallas_bwd",
    "_belief_sb_proj_pallas_fwd",
    "_belief_sb_proj_pallas_impl",
    "_build_belief_sb_tables",
    "_build_packed_128_tables",
    "_build_pma4_valid_16x128",
    "_choose_head_sb_tile",
    "_init_2sb_zero_blocks",
    "_pma4_sb_bwd_pallas",
    "_pma4_sb_fwd_pallas",
    "_pma4_sb_pool_pallas_bwd",
    "_pma4_sb_pool_pallas_fwd",
    "_pma4_sb_pool_pallas_impl",
    "_unpack_belief_sb_outputs",
    "belief_heads_sb_proj_pallas",
    "jax",
    "jnp",
    "lax",
    "make_attn3_fused_ar_op",
    "make_attn_s39_packed_op",
    "make_attn_s39_prepacked_op",
    "make_tpu_compiler_params",
    "math",
    "np",
    "pack_games_3_3d",
    "pack_games_6_3d",
    "partial",
    "pl",
    "pltpu",
    "pma4_sb_pool_pallas",
    "unpack_games_3_3d",
    "unpack_games_6_3d",
]
