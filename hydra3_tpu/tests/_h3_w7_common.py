from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import V72ModelConfig
from hydra3_tpu.kernels.edit_scorer_sc import (
    _sc_gather_rows_impl,
    _sc_scatter_add_rows_impl,
    edit_scorer_all_k,
    edit_scorer_chosen,
    edit_scorer_compact,
    has_sparsecore,
    is_sparsecore_available,
    make_edit_scorer_ops,
)
from hydra3_tpu.kernels.event_gru_vmem import (
    _choose_bt,
    _choose_fused_bt,
    event_gru_fused_vmem,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
)
from hydra3_tpu.kernels.stem_pack_3g_vmem import stem_pack_3g_vmem
from hydra3_tpu.model import (
    _bf16,
    _decode_edit_desc,
    _f32,
    _tile37_to_face,
    edit_scorer_chosen_forward,
    edit_scorer_forward,
    event_gru_forward,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import export, lax

_EG_KEYS = (
    "event_gru.emb_table",
    "event_gru.dw1_w",
    "event_gru.dw1_b",
    "event_gru.dw2_w",
    "event_gru.dw2_b",
    "event_gru.gru_wx",
    "event_gru.gru_wh",
    "event_gru.gru_bx",
    "event_gru.gru_bh",
    "event_gru.w_out_proj",
)

__all__ = [
    "_EG_KEYS",
    "V72ModelConfig",
    "_bf16",
    "_choose_bt",
    "_choose_fused_bt",
    "_decode_edit_desc",
    "_f32",
    "_sc_gather_rows_impl",
    "_sc_scatter_add_rows_impl",
    "_tile37_to_face",
    "edit_scorer_all_k",
    "edit_scorer_chosen",
    "edit_scorer_chosen_forward",
    "edit_scorer_compact",
    "edit_scorer_forward",
    "event_gru_forward",
    "event_gru_fused_vmem",
    "export",
    "has_sparsecore",
    "init_model_params",
    "is_sparsecore_available",
    "jax",
    "jnp",
    "lax",
    "make_edit_scorer_ops",
    "make_event_gru_fused_vmem_op",
    "make_event_gru_vmem_tb_op",
    "np",
    "os",
    "stem_pack_3g_vmem",
]
