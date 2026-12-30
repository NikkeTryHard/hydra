from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN, V72ModelConfig
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _EMB_ROWS,
    _SEQ_PAD,
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _T_TOTAL,
    _gru_fused_bwd_vpu_cohort,
    _gru_fused_fwd_vpu_cohort,
    _lp_kw,
    _resolve_interpret_arg,
    _scatter_ab_rows,
    _sum_v,
    _t_chunks_24,
    _tile_max_len_i32,
    _zero_2d_tiled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.retro import (
    _apply_retro_obs_3g,
    _build_a_both_3g_T_into,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.scatter import (
    _build_3g_scatter_tables,
    _pack_scatter_meta_n,
    compute_next_info,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_api import (
    estimate_event_gru_stem_packed_vmem_mib,
    event_gru_stem_packed_vmem,
    event_gru_stem_packed_vmem_op,
    supports_event_gru_stem_packed,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_bwd import _event_gru_stem_packed_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import (
    _B_TAIL,
    _BT_DUAL256,
    _HALF_BT,
    _N_24,
    _N_TAIL,
    _ROWS_24,
    _SUPPORTED_K_PUB,
    _VMEM_SUPPORT_MAX_MIB,
    _pack_r0_8_tail_to_sb_stage,
    _pack_r0_24_to_sb_stage,
    _rmsnorm_bwd_n_games,
    _rmsnorm_fwd_n_games,
    _sum40_to_8,
    _tile_info_smem,
    _unpack_dr0_sb_to_24,
    _unpack_packed_n_to_tok40,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_fwd import _event_gru_stem_packed_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_ops import (
    _event_gru_stem_packed_fwd,
    _event_gru_stem_packed_op,
    _prep_gru_stem_inputs,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_vjp_bwd import _event_gru_stem_packed_bwd
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import (
    _build_oh128_unpack_tables,
    _unpack_oh128_chunk_into,
)
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    _PACKED_FEAT_LUT_U32_NP,
    PACKED_FEAT_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    _apply_dama_4g_to_feat_buf,
    _apply_dama_tail_to_feat_buf,
    _as_u16_tokens,
    _extract_w07_pair4g,
    _log_bytes,
    _phys_bytes,
    _roll,
    _unpack_128_rows_to_feat_buf,
)

__all__ = [
    "PACKED_FEAT_LUT_ROWS",
    "SEQ_LEN",
    "TOK_META_ROWS",
    "TOK_TILE_U32_COLS",
    "_BT_DUAL256",
    "_B_TAIL",
    "_EMB_ROWS",
    "_HALF_BT",
    "_N_24",
    "_N_TAIL",
    "_PACKED_FEAT_LUT_U32_NP",
    "_ROWS_24",
    "_SEQ_PAD",
    "_SUPPORTED_K_PUB",
    "_SUPPORTED_T_TOTALS",
    "_T_CHUNK",
    "_T_TOTAL",
    "_VMEM_SUPPORT_MAX_MIB",
    "Any",
    "V72ModelConfig",
    "_apply_dama_4g_to_feat_buf",
    "_apply_dama_tail_to_feat_buf",
    "_apply_retro_obs_3g",
    "_as_u16_tokens",
    "_build_3g_scatter_tables",
    "_build_a_both_3g_T_into",
    "_build_oh128_unpack_tables",
    "_event_gru_stem_packed_bwd",
    "_event_gru_stem_packed_bwd_pallas",
    "_event_gru_stem_packed_fwd",
    "_event_gru_stem_packed_fwd_pallas",
    "_event_gru_stem_packed_op",
    "_extract_w07_pair4g",
    "_gru_fused_bwd_vpu_cohort",
    "_gru_fused_fwd_vpu_cohort",
    "_log_bytes",
    "_lp_kw",
    "_pack_r0_8_tail_to_sb_stage",
    "_pack_r0_24_to_sb_stage",
    "_pack_scatter_meta_n",
    "_phys_bytes",
    "_prep_gru_stem_inputs",
    "_resolve_interpret_arg",
    "_rmsnorm_bwd_n_games",
    "_rmsnorm_fwd_n_games",
    "_roll",
    "_scatter_ab_rows",
    "_sum40_to_8",
    "_sum_v",
    "_t_chunks_24",
    "_tile_info_smem",
    "_tile_max_len_i32",
    "_unpack_128_rows_to_feat_buf",
    "_unpack_dr0_sb_to_24",
    "_unpack_oh128_chunk_into",
    "_unpack_packed_n_to_tok40",
    "_zero_2d_tiled",
    "compute_next_info",
    "estimate_event_gru_stem_packed_vmem_mib",
    "event_gru_stem_packed_vmem",
    "event_gru_stem_packed_vmem_op",
    "jax",
    "jnp",
    "lax",
    "make_tpu_compiler_params",
    "partial",
    "pl",
    "pltpu",
    "supports_event_gru_stem_packed",
]
