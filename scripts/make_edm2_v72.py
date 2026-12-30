#!/usr/bin/env python3
"""Post-hoc power-function EMA synthesis for Hydra3 v7.2 checkpoints (Karras et al., EDM2).

Implements Karras et al. (arXiv:2312.02696v2, Sec. 3.1-3.2 Eqs. 1-2 & Appendix Eqs. 121-127,
151, Algorithms 2-3) in pure Python stdlib + NumPy using shared safetensors validation and
FP64 accumulation helpers from ``scripts/make_soup_v72.py``.

Given K >= 2 power-EMA snapshots recorded at step t (e.g. sigma_rel = 0.05, 0.10) or across
multiple training steps, solves exact affine synthesis weights (sum(w) == 1.0, allowing signed
negative weights for sharper profiles such as sigma_rel = 0.03) and atomically writes
C-contiguous FP32 safetensors checkpoints for arbitrary target sigma_rel values.
"""

from __future__ import annotations

from _make_edm2_v72 import (
    _SIGMA_COMPACT_RE,
    _SIGMA_DEC_RE,
    DEFAULT_EDM2_GLOB,
    DEFAULT_MAX_W_L2,
    EDM2_BODY_EXACT_KEYS,
    EDM2_BODY_PREFIXES,
    EDM2_HEAD_PREFIXES,
    MAX_SIGMA_REL,
    PRESERVE_META_KEYS,
    SIMBAV2_RMS_EPS,
    SIMBAV2_ROW_UNIT_KEYS,
    STRIP_META_KEYS,
    _cap_affine_weight_l2,
    _extract_gen,
    _has_nonzero_simbav2_rows,
    _load_f32_tensors,
    _norm_meta_val,
    _parse_args,
    _parse_float_list,
    _renorm_simbav2_rows_f64,
    _select_anchor_index,
    _synthesize_dual_sigma_v72,
    average_v72_checkpoints,
    discover_snapshots,
    edm2_exp_to_sigma_rel,
    edm2_power_ema_beta,
    edm2_sigma_rel_to_gamma,
    edm2_sigma_str,
    infer_source_sigma,
    infer_source_steps,
    main,
    parse_sigma_from_label,
    partition_dual_sigma_keys,
    power_function_correlation,
    power_function_response,
    sha256_file,
    solve_edm2_posthoc_weights,
    synthesize_edm2_v72,
    validate_v72_candidates,
    write_safetensors_atomic,
)

__all__ = [
    "DEFAULT_EDM2_GLOB",
    "DEFAULT_MAX_W_L2",
    "EDM2_BODY_EXACT_KEYS",
    "EDM2_BODY_PREFIXES",
    "EDM2_HEAD_PREFIXES",
    "MAX_SIGMA_REL",
    "PRESERVE_META_KEYS",
    "SIMBAV2_RMS_EPS",
    "SIMBAV2_ROW_UNIT_KEYS",
    "STRIP_META_KEYS",
    "_SIGMA_COMPACT_RE",
    "_SIGMA_DEC_RE",
    "_cap_affine_weight_l2",
    "_extract_gen",
    "_has_nonzero_simbav2_rows",
    "_load_f32_tensors",
    "_norm_meta_val",
    "_parse_args",
    "_parse_float_list",
    "_renorm_simbav2_rows_f64",
    "_select_anchor_index",
    "_synthesize_dual_sigma_v72",
    "average_v72_checkpoints",
    "discover_snapshots",
    "edm2_exp_to_sigma_rel",
    "edm2_power_ema_beta",
    "edm2_sigma_rel_to_gamma",
    "edm2_sigma_str",
    "infer_source_sigma",
    "infer_source_steps",
    "main",
    "parse_sigma_from_label",
    "partition_dual_sigma_keys",
    "power_function_correlation",
    "power_function_response",
    "sha256_file",
    "solve_edm2_posthoc_weights",
    "synthesize_edm2_v72",
    "validate_v72_candidates",
    "write_safetensors_atomic",
]


if __name__ == "__main__":
    raise SystemExit(main())
