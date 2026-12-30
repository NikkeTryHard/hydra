"""Pure-CPU unit tests for the standalone online S_3 suit symmetry module (wire_version=6, 7).

Tests all 6 S_3 permutations (plus all 36 group-closure pairs) across all 7 wire tensor
types on both synthetic edge-case tensors and live `wire_version=7` batches encoded by
`MahCuTpuPool`.
"""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._h3_s3_boot import _REPO_ROOT, _TPU_PKG_ROOT
from tests._h3_s3_common import (
    _TABLES_DIR,
    CAND_FEAT_COLS_V73,
    GREEN_COL_IDX,
    GREEN_FACES,
    LEGACY_V5_PUBLIC_WIRE_WIDTH,
    MAX_EVENTS_V72,
    MAX_EVENTS_V73,
    MELD_KIND_COLS,
    MELD_SUIT_COLS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    S3_ACTION_ID_LUT,
    S3_COMPOSE,
    S3_DESC_FACE_LUT,
    S3_GREEN_MASK_34,
    S3_INV_PERM_IDS,
    S3_INV_PERMS,
    S3_MELD_SUIT_IDX_LUT,
    S3_MELD_SUIT_LUT,
    S3_NUM_PERMS,
    S3_PERMS,
    S3_TILE37_GATHER,
    S3_TILE37_LUT,
    S3_TOKEN39_GATHER,
    SEQ_LEN,
    SUIT_DISC_COL_START,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V73,
    Any,
    _decode_chi_geom_onehot,
    build_edge_type_39x39,
    compose_perm_id,
    importlib,
    invert_perm_id,
    jax,
    jnp,
    np,
    os,
    permute_b1_cd1,
    permute_b2_mask_u32,
    permute_desc_bk,
    permute_events_u32,
    permute_priv_extra,
    permute_privq_batch,
    permute_tok_ext,
    permute_tok_pub,
    unpack_b2_bits,
)
from tests._s3_symmetry_events_desc_bk_and_real_pool import (
    test_jit_batched_per_sample_and_privq_batch,
    test_real_mahcu_tpu_pool_wire_v7,
    test_synthetic_events_u32_and_desc_bk,
)
from tests._s3_symmetry_tables_tok_pub_and_ext import (
    _bf16_u16_to_f32,
    _bit_equal,
    _build_synthetic_tok_pub,
    _f32_to_bf16_u16,
    _import_mahcu_tpu_ext,
    _pack_pub_event,
    _popcount_u32,
    _tile37_to_face_np,
    test_static_tables_and_group_axioms,
    test_synthetic_tok_ext_priv_extra_b1_b2,
    test_synthetic_tok_pub_all_traps_and_dtypes,
)

__all__ = [
    "CAND_FEAT_COLS_V73",
    "GREEN_COL_IDX",
    "GREEN_FACES",
    "LEGACY_V5_PUBLIC_WIRE_WIDTH",
    "MAX_EVENTS_V72",
    "MAX_EVENTS_V73",
    "MELD_KIND_COLS",
    "MELD_SUIT_COLS",
    "PRIV_EXTRA_COLS",
    "PUBLIC_WIRE_WIDTH",
    "S3_ACTION_ID_LUT",
    "S3_COMPOSE",
    "S3_DESC_FACE_LUT",
    "S3_GREEN_MASK_34",
    "S3_INV_PERMS",
    "S3_INV_PERM_IDS",
    "S3_MELD_SUIT_IDX_LUT",
    "S3_MELD_SUIT_LUT",
    "S3_NUM_PERMS",
    "S3_PERMS",
    "S3_TILE37_GATHER",
    "S3_TILE37_LUT",
    "S3_TOKEN39_GATHER",
    "SEQ_LEN",
    "SUIT_DISC_COL_START",
    "TOK_EXT_COLS_V73",
    "WIRE_VERSION_V73",
    "_REPO_ROOT",
    "_TABLES_DIR",
    "_TPU_PKG_ROOT",
    "Any",
    "Path",
    "_bf16_u16_to_f32",
    "_bit_equal",
    "_build_synthetic_tok_pub",
    "_decode_chi_geom_onehot",
    "_f32_to_bf16_u16",
    "_import_mahcu_tpu_ext",
    "_pack_pub_event",
    "_popcount_u32",
    "_tile37_to_face_np",
    "build_edge_type_39x39",
    "compose_perm_id",
    "importlib",
    "invert_perm_id",
    "jax",
    "jnp",
    "main",
    "np",
    "os",
    "permute_b1_cd1",
    "permute_b2_mask_u32",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_priv_extra",
    "permute_privq_batch",
    "permute_tok_ext",
    "permute_tok_pub",
    "sys",
    "test_jit_batched_per_sample_and_privq_batch",
    "test_real_mahcu_tpu_pool_wire_v7",
    "test_static_tables_and_group_axioms",
    "test_synthetic_events_u32_and_desc_bk",
    "test_synthetic_tok_ext_priv_extra_b1_b2",
    "test_synthetic_tok_pub_all_traps_and_dtypes",
    "unpack_b2_bits",
]


def main() -> int:
    tests = (
        test_static_tables_and_group_axioms,
        test_synthetic_tok_pub_all_traps_and_dtypes,
        test_synthetic_tok_ext_priv_extra_b1_b2,
        test_synthetic_events_u32_and_desc_bk,
        test_jit_batched_per_sample_and_privq_batch,
        test_real_mahcu_tpu_pool_wire_v7,
    )
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} S_3 symmetry tests PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
