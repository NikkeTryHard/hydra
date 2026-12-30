#!/usr/bin/env python3
"""Standalone sibling-branch model merger for Hydra3 v7.2 / 7.3-Mini checkpoints (MRG-3).

Supports three shared-anchor branch merging algorithms in pure Python stdlib + NumPy:
  1. ``slerp``   : WARP layerwise task-vector SLERP (M=2) / order-invariant spherical Karcher
                   mean (M>2) + LITI outer step (arXiv:2406.16768), preserving S3-C equivariance.
  2. ``bone``    : Bone Soups B^{-1} mu multi-utility inversion (arXiv:2502.10762) with optional
                   conservative convex control export.
  3. ``regmean`` : RegMean++ sequential prefix activation-Gram merge (arXiv:2508.03121) using exact
                   5m / 5m_clean tensor keys, mean-shift bias alignment, S3 red-5 Gram
                   symmetrization before FP64 Cholesky, and post-layer S3 projection.

Strictly rejects independent from-scratch seeds via shared-anchor compatibility and generation
checks, applies post-merge S3-C projection and SimBaV2 unit-sphere row renormalization, and runs
a built-in S3 equivariance verification (< 1e-5) before atomic FP32 safetensors export.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from _merge_v72 import (  # noqa: E402
    DEFAULT_MIN_ANCHOR_GEN,
    DEFAULT_REGMEAN_ALPHA,
    DEFAULT_S3_TOL,
    PARENT_SHA_META_KEYS,
    REGMEAN_ALPHA_MAX,
    REGMEAN_ALPHA_MIN,
    S3_PERMS,
    SCORER_SHARED_BIAS_WEIGHTS,
    RegMeanLayerSpec,
    _attnres_source_slots,
    _block_attnres_np,
    _build_cal_prefix_stats_fn,
    _build_npz_gram_stats_fn,
    _cholesky_solve_f64,
    _finalize_and_write_merged,
    _from_out_in_f64,
    _gram_and_mean_from_acts,
    _layer_group,
    _load_npz_dict,
    _parse_args,
    _parse_float_list,
    _rmsnorm_np,
    _sigmoid_np,
    _silu_np,
    _slerp_vectors_f64,
    _softmax_np,
    _to_out_in_f64,
    build_regmean_layer_plan,
    compute_task_vector_diagnostics,
    main,
    merge_bone_tensors,
    merge_regmean_tensors,
    merge_slerp_tensors,
    project_s3_equiv_numpy,
    regmean_merge_linear_f64,
    regmean_merge_s3_red5_f64,
    shrink_gram_f64,
    solve_bone_soup_weights,
    validate_branch_ancestry,
    verify_s3_equivariance,
)

__all__ = (
    "DEFAULT_MIN_ANCHOR_GEN",
    "DEFAULT_REGMEAN_ALPHA",
    "DEFAULT_S3_TOL",
    "PARENT_SHA_META_KEYS",
    "REGMEAN_ALPHA_MAX",
    "REGMEAN_ALPHA_MIN",
    "S3_PERMS",
    "SCORER_SHARED_BIAS_WEIGHTS",
    "RegMeanLayerSpec",
    "_attnres_source_slots",
    "_block_attnres_np",
    "_build_cal_prefix_stats_fn",
    "_build_npz_gram_stats_fn",
    "_cholesky_solve_f64",
    "_finalize_and_write_merged",
    "_from_out_in_f64",
    "_gram_and_mean_from_acts",
    "_layer_group",
    "_load_npz_dict",
    "_parse_args",
    "_parse_float_list",
    "_rmsnorm_np",
    "_sigmoid_np",
    "_silu_np",
    "_slerp_vectors_f64",
    "_softmax_np",
    "_to_out_in_f64",
    "build_regmean_layer_plan",
    "compute_task_vector_diagnostics",
    "main",
    "merge_bone_tensors",
    "merge_regmean_tensors",
    "merge_slerp_tensors",
    "project_s3_equiv_numpy",
    "regmean_merge_linear_f64",
    "regmean_merge_s3_red5_f64",
    "shrink_gram_f64",
    "solve_bone_soup_weights",
    "validate_branch_ancestry",
    "verify_s3_equivariance",
)


if __name__ == "__main__":
    raise SystemExit(main())
