#!/usr/bin/env python3
"""FP64 uniform and Wortsman greedy model-soup builder for Hydra3 v7.2 checkpoints.

Uses pure Python stdlib + NumPy via ``scripts/_common/safetensors_io.py`` so it runs
identically on local workstations, DeltaAI GH200, and Google Colab TPU v6e-1.
"""

from __future__ import annotations

from _make_soup_v72 import (
    BOOL_META_KEYS,
    COMPAT_META_KEYS,
    DEFAULT_BASIN_STEP_COS_MAX,
    DEFAULT_MIN_GAIN,
    DEFAULT_SNAPSHOT_GLOB,
    EMA_META_KEYS,
    INCOMPATIBLE_FORMATS,
    PRESERVE_META_KEYS,
    REQUIRED_COMPAT_META_KEYS,
    SIMBAV2_RMS_EPS,
    SIMBAV2_ROW_UNIT_KEYS,
    STRIP_META_KEYS,
    _extract_gen,
    _has_nonzero_simbav2_rows,
    _inspect_checkpoint,
    _load_f32_tensors,
    _natural_sort_key,
    _norm_meta_val,
    _parse_args,
    _renorm_simbav2_rows_f64,
    _run_eval_cmd,
    average_v72_checkpoints,
    compute_basin_diagnostics,
    discover_snapshots,
    main,
    read_safetensors_header,
    read_tensor_f32,
    run_greedy_soup,
    sha256_file,
    validate_v72_candidates,
    write_safetensors_atomic,
)

__all__ = [
    "BOOL_META_KEYS",
    "COMPAT_META_KEYS",
    "DEFAULT_BASIN_STEP_COS_MAX",
    "DEFAULT_MIN_GAIN",
    "DEFAULT_SNAPSHOT_GLOB",
    "EMA_META_KEYS",
    "INCOMPATIBLE_FORMATS",
    "PRESERVE_META_KEYS",
    "REQUIRED_COMPAT_META_KEYS",
    "SIMBAV2_RMS_EPS",
    "SIMBAV2_ROW_UNIT_KEYS",
    "STRIP_META_KEYS",
    "_extract_gen",
    "_has_nonzero_simbav2_rows",
    "_inspect_checkpoint",
    "_load_f32_tensors",
    "_natural_sort_key",
    "_norm_meta_val",
    "_parse_args",
    "_renorm_simbav2_rows_f64",
    "_run_eval_cmd",
    "average_v72_checkpoints",
    "compute_basin_diagnostics",
    "discover_snapshots",
    "main",
    "read_safetensors_header",
    "read_tensor_f32",
    "run_greedy_soup",
    "sha256_file",
    "validate_v72_candidates",
    "write_safetensors_atomic",
]

if __name__ == "__main__":
    raise SystemExit(main())
