"""PMA-4 pooling and BeliefHeads Pallas ops for S39 packed 3-game kernels."""

from __future__ import annotations

from hydra3_tpu.kernels.arch.v6e.attn_s39.ops.belief import (
    _belief_sb_proj_pallas_bwd,
    _belief_sb_proj_pallas_fwd,
    _belief_sb_proj_pallas_impl,
    _unpack_belief_sb_outputs,
    belief_heads_sb_proj_pallas,
)
from hydra3_tpu.kernels.arch.v6e.attn_s39.ops.belief_bwd import _belief_sb_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.attn_s39.ops.belief_fwd import _belief_sb_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.attn_s39.ops.pma4 import (
    _pma4_sb_bwd_pallas,
    _pma4_sb_fwd_pallas,
    _pma4_sb_pool_pallas_bwd,
    _pma4_sb_pool_pallas_fwd,
    _pma4_sb_pool_pallas_impl,
    pma4_sb_pool_pallas,
)

__all__ = [
    "_belief_sb_bwd_pallas",
    "_belief_sb_fwd_pallas",
    "_belief_sb_proj_pallas_bwd",
    "_belief_sb_proj_pallas_fwd",
    "_belief_sb_proj_pallas_impl",
    "_pma4_sb_bwd_pallas",
    "_pma4_sb_fwd_pallas",
    "_pma4_sb_pool_pallas_bwd",
    "_pma4_sb_pool_pallas_fwd",
    "_pma4_sb_pool_pallas_impl",
    "_unpack_belief_sb_outputs",
    "belief_heads_sb_proj_pallas",
    "pma4_sb_pool_pallas",
]
