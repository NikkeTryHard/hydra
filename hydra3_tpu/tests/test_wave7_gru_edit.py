"""Wave-7 Rank 3 & Rank 4 unit & parity test suite (Event-GRU VMEM + Compact/SC EditScorer).

Run strictly with JAX_PLATFORMS=cpu so local RTX 5070 GPU is never touched:
    JAX_PLATFORMS=cpu PYTHONPATH=hydra3_tpu python3 hydra3_tpu/tests/test_wave7_gru_edit.py
    JAX_PLATFORMS=cpu pytest hydra3_tpu/tests/test_wave7_gru_edit.py hydra3_tpu/tests/test_tier2_pallas.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from tests._h3_w7_common import (
    _EG_KEYS,
    V72ModelConfig,
    _bf16,
    _choose_bt,
    _choose_fused_bt,
    _decode_edit_desc,
    _f32,
    _sc_gather_rows_impl,
    _sc_scatter_add_rows_impl,
    _tile37_to_face,
    edit_scorer_all_k,
    edit_scorer_chosen,
    edit_scorer_chosen_forward,
    edit_scorer_compact,
    edit_scorer_forward,
    event_gru_forward,
    event_gru_fused_vmem,
    export,
    has_sparsecore,
    init_model_params,
    is_sparsecore_available,
    jax,
    jnp,
    lax,
    make_edit_scorer_ops,
    make_event_gru_fused_vmem_op,
    make_event_gru_vmem_tb_op,
    np,
    stem_pack_3g_vmem,
)
from tests._wave7_gru_edit_chosen_and_sparsecore_mlir import (
    test_edit_scorer_chosen_and_sparsecore_mlir,
)
from tests._wave7_gru_edit_gru_bf16_small_bt_and_compact import (
    test_edit_scorer_compact_fp32_bf16_and_overflow,
    test_event_gru_fused_vmem_bf16_b16_b256_and_mlir,
    test_event_gru_fused_vmem_small_bt_32_64,
)
from tests._wave7_gru_edit_k2_recurrence_and_gru_fp32 import (
    _make_edit_batch,
    _make_eg_params,
    _make_rich_events,
    _make_scorer_params,
    _max_abs,
    _pack_event,
    _ref_edit_scorer_pure_fp32,
    _ref_event_gru_pure_fp32,
    _rel,
    test_event_gru_fused_vmem_exact_fp32_all_grads,
    test_k2_v3_recurrence_bt256_chunked_dwh_and_mlir,
)

__all__ = [
    "_EG_KEYS",
    "V72ModelConfig",
    "_bf16",
    "_choose_bt",
    "_choose_fused_bt",
    "_decode_edit_desc",
    "_f32",
    "_make_edit_batch",
    "_make_eg_params",
    "_make_rich_events",
    "_make_scorer_params",
    "_max_abs",
    "_pack_event",
    "_ref_edit_scorer_pure_fp32",
    "_ref_event_gru_pure_fp32",
    "_rel",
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
    "test_edit_scorer_chosen_and_sparsecore_mlir",
    "test_edit_scorer_compact_fp32_bf16_and_overflow",
    "test_event_gru_fused_vmem_bf16_b16_b256_and_mlir",
    "test_event_gru_fused_vmem_exact_fp32_all_grads",
    "test_event_gru_fused_vmem_small_bt_32_64",
    "test_k2_v3_recurrence_bt256_chunked_dwh_and_mlir",
]


if __name__ == "__main__":
    test_k2_v3_recurrence_bt256_chunked_dwh_and_mlir()
    test_event_gru_fused_vmem_exact_fp32_all_grads()
    test_event_gru_fused_vmem_bf16_b16_b256_and_mlir()
    test_event_gru_fused_vmem_small_bt_32_64()
    test_edit_scorer_compact_fp32_bf16_and_overflow()
    test_edit_scorer_chosen_and_sparsecore_mlir()
    print("ALL HYDRA3_TPU WAVE-7 EVENT-GRU & EDITSCORER TESTS PASSED!")
