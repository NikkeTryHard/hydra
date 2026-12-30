"""Wave-8.5 TPU v6e SOL Verification Suite for `rollout_mega_6l` and `backbone_vert_train`.

Verifies all 5 MLIR-proven Wave-8.5 fixes:
1. Pure-NT Full `m_tile=512` layout (`fuse_transposed_lhs=False`, ZERO 256-splitting,
   ZERO `transpose_lhs_hint = true`, ZERO Q/K/V/G/dQ/dK/dV/dG `tpu.transpose` ops).
2. ZERO weight hoisting & ZERO full-tile VREG spills.
3. ZERO inner `lax.fori_loop` / ZERO `scf.for` / ZERO `tpu.late_unroll`.
4. Fused VPU `rstd(cur) + dot(q_sub, cur)` -> ZERO `(8, 384) @ (384, 256)` cur-source MXU pushes.
5. Hoisted `stack_backbone_weights_stage01` / `unstack_backbone_dweights_stage01` (exact FP32
   gradient accumulation inside `trainer.py`'s `lax.scan`, bit-exact parity vs flat path) +
   zero-copy `(n_tiles, W, m_tile)` tiled inter-stage layout.

Run with:
    PYTHONPATH=hydra3_tpu JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/tests/test_wave85_backbone.py
    # or: PYTHONPATH=hydra3_tpu JAX_PLATFORMS=cpu pytest hydra3_tpu/tests/test_wave85_backbone.py
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._h3_w85b_boot import _REPO_TPU_ROOT
from tests._h3_w85b_common import (
    PUBLIC_WIRE_WIDTH,
    Any,
    StackedBackboneStage01Weights,
    StackedRolloutWeights,
    V72ModelConfig,
    _bf16,
    _block_attnres,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _rmsnorm_bf16,
    attnres_source_slots,
    backbone_vert_train,
    backbone_vert_train_prestacked,
    backbone_vert_train_prestacked_sb,
    base64,
    belief_heads_forward,
    belief_heads_forward_sb,
    build_edge_type_39x39,
    init_model_params,
    ir,
    jax,
    jax_mlir,
    jnp,
    json,
    lax,
    make_backbone_vert_train_op,
    make_rollout_mega_6l_op,
    mosaic_tpu,
    np,
    os,
    passmanager,
    rollout_mega_6l_prestacked,
    rollout_mega_6l_prestacked_sb,
    stack_backbone_weights_stage01,
    stem_pack_3g_vmem,
    time,
    unpack_games_3_3d,
    unstack_backbone_dweights_stage01,
)
from tests._wave85_backbone_mosaic_vmem_and_padding import (
    test_pass35_align8_padding_and_assertions,
    test_prelaunch_vmem_cap_and_dispatch_interpret,
    test_wave85_mosaic_mlir_and_vmem_audit_b2048,
)
from tests._wave85_backbone_rollout_and_train_parity import (
    _backbone_from_res0_ref,
    _compute_pallas_vmem_budget,
    _extract_canonicalized_mosaic_mlir,
    _max_abs,
    _rel,
    _walk_pallas_calls,
    test_backbone_vert_train_wave85_fwd_bwd_parity,
    test_rollout_mega_6l_wave85_parity,
)

__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_REPO_TPU_ROOT",
    "Any",
    "Path",
    "StackedBackboneStage01Weights",
    "StackedRolloutWeights",
    "V72ModelConfig",
    "_backbone_from_res0_ref",
    "_bf16",
    "_block_attnres",
    "_compute_pallas_vmem_budget",
    "_extract_canonicalized_mosaic_mlir",
    "_f32",
    "_gemm_bf16",
    "_gemm_bf16_to_f32",
    "_max_abs",
    "_rel",
    "_rmsnorm_bf16",
    "_walk_pallas_calls",
    "attnres_source_slots",
    "backbone_vert_train",
    "backbone_vert_train_prestacked",
    "backbone_vert_train_prestacked_sb",
    "base64",
    "belief_heads_forward",
    "belief_heads_forward_sb",
    "build_edge_type_39x39",
    "init_model_params",
    "ir",
    "jax",
    "jax_mlir",
    "jnp",
    "json",
    "lax",
    "make_backbone_vert_train_op",
    "make_rollout_mega_6l_op",
    "mosaic_tpu",
    "np",
    "os",
    "passmanager",
    "rollout_mega_6l_prestacked",
    "rollout_mega_6l_prestacked_sb",
    "stack_backbone_weights_stage01",
    "stem_pack_3g_vmem",
    "sys",
    "test_backbone_vert_train_wave85_fwd_bwd_parity",
    "test_pass35_align8_padding_and_assertions",
    "test_prelaunch_vmem_cap_and_dispatch_interpret",
    "test_rollout_mega_6l_wave85_parity",
    "test_wave85_mosaic_mlir_and_vmem_audit_b2048",
    "time",
    "unpack_games_3_3d",
    "unstack_backbone_dweights_stage01",
]


if __name__ == "__main__":
    test_prelaunch_vmem_cap_and_dispatch_interpret()
    test_wave85_mosaic_mlir_and_vmem_audit_b2048()
    test_pass35_align8_padding_and_assertions()
    test_rollout_mega_6l_wave85_parity()
    test_backbone_vert_train_wave85_fwd_bwd_parity()
    print("\nALL WAVE-8.5 / PASS-3.5 BACKBONE + ROLLOUT TESTS PASSED!")
