from __future__ import annotations

import os
from typing import Any, Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _EMB_ROWS,
    _N_CHUNKS,
    _SEQ_LEN,
    _SEQ_PAD,
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _T_TOTAL,
    _choose_bt,
    _choose_fused_bt,
    _choose_tb_bt,
    _event_gru_dual256_enabled,
    _event_gru_sort_lens_enabled,
    _gru_fused_bwd_vpu_cohort,
    _gru_fused_bwd_vpu_step,
    _gru_fused_fwd_vpu_cohort,
    _gru_fused_fwd_vpu_step,
    _lp_kw,
    _resolve_interpret_arg,
    _scatter_ab_rows,
    _sum_v,
    _t_chunks_24,
    _tile_max_len_i32,
    _zero_2d_tiled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.dual256_bwd import _fused_event_gru_bwd_dual256_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.dual256_fwd import _fused_event_gru_fwd_dual256_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_3g_bwd import _fused_event_gru_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_3g_fwd import _fused_event_gru_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.fused_op import make_event_gru_fused_vmem_op
from hydra3_tpu.kernels.arch.v6e.event_gru.ops import (
    _CACHED_FUSED_OPS,
    event_gru_fused_vmem,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.prep import _prep_fused_inputs
from hydra3_tpu.kernels.arch.v6e.event_gru.recurrence_bwd import (
    _gru_bwd_pallas,
    _gru_tb_bwd_vpu_cohort,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.recurrence_fwd import (
    _gru_fwd_pallas,
    _gru_tb_fwd_vpu_cohort,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import (
    _apply_retro_obs_3g,
    _apply_retro_slot0_3g,
    _build_3g_retro_masks,
    _build_a_both_3g_T_into,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import (
    _build_3g_scatter_tables,
    _pack_scatter_meta_n,
    compute_next_info,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.tb_bwd import make_event_gru_vmem_op
from hydra3_tpu.kernels.arch.v6e.event_gru.tb_fwd import make_event_gru_vmem_tb_op
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import (
    _build_oh128_unpack_tables,
    _unpack_oh128_chunk_into,
)

__all__ = [
    "_CACHED_FUSED_OPS",
    "_EMB_ROWS",
    "_N_CHUNKS",
    "_SEQ_LEN",
    "_SEQ_PAD",
    "_SUPPORTED_T_TOTALS",
    "_T_CHUNK",
    "_T_TOTAL",
    "Any",
    "Literal",
    "_apply_retro_obs_3g",
    "_apply_retro_slot0_3g",
    "_build_3g_retro_masks",
    "_build_3g_scatter_tables",
    "_build_a_both_3g_T_into",
    "_build_oh128_unpack_tables",
    "_choose_bt",
    "_choose_fused_bt",
    "_choose_tb_bt",
    "_event_gru_dual256_enabled",
    "_event_gru_sort_lens_enabled",
    "_fused_event_gru_bwd_dual256_pallas",
    "_fused_event_gru_bwd_pallas",
    "_fused_event_gru_fwd_dual256_pallas",
    "_fused_event_gru_fwd_pallas",
    "_gru_bwd_pallas",
    "_gru_fused_bwd_vpu_cohort",
    "_gru_fused_bwd_vpu_step",
    "_gru_fused_fwd_vpu_cohort",
    "_gru_fused_fwd_vpu_step",
    "_gru_fwd_pallas",
    "_gru_tb_bwd_vpu_cohort",
    "_gru_tb_fwd_vpu_cohort",
    "_lp_kw",
    "_pack_scatter_meta_n",
    "_prep_fused_inputs",
    "_resolve_interpret_arg",
    "_scatter_ab_rows",
    "_sum_v",
    "_t_chunks_24",
    "_tile_max_len_i32",
    "_unpack_oh128_chunk_into",
    "_zero_2d_tiled",
    "compute_next_info",
    "event_gru_fused_vmem",
    "jax",
    "jnp",
    "lax",
    "make_event_gru_fused_vmem_op",
    "make_event_gru_vmem_op",
    "make_event_gru_vmem_tb_op",
    "make_tpu_compiler_params",
    "os",
    "overload",
    "pl",
    "pltpu",
]
