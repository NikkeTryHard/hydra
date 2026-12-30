"""Fast pure-Python unit tests for 3-threshold PL120 decomposition in TPU external eval."""

from __future__ import annotations

import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests._eval_pl120_decomp_combat_counts_31slot import (
    test_eval_combat_counts_31_slot_avoid4_buckets_and_add,
)
from tests._eval_pl120_decomp_uniform_vertices_and_summary import (
    _assert_raises,
    _capture_print_summary,
    _get_eval_cli_mod,
    _get_eval_ext_mod,
    _get_v8_pl120_mod,
    _load_module_from_path,
    _minimal_legacy_summary,
    test_build_eval_json_summary_attaches_aivat_and_raw_pl120_decomp,
    test_decompose_pl120_matches_v8_reference_dirichlet_and_real_rates,
    test_decompose_pl120_rejects_malformed_and_nonfinite_inputs,
    test_decompose_pl120_uniform_and_pure_vertices,
    test_eval_combat_counts_legacy_15_slot_zero_pad_compat,
    test_hydra3_tpu_eval_ext_has_no_hydra3_v8_import,
    test_print_summary_with_and_without_pl120_decomp,
)
from tests._h3_pl120_boot import _REPO_ROOT, _TPU_PKG_ROOT
from tests._h3_pl120_common import (
    _EVAL_EXT_CLI_PATH,
    _EVAL_EXT_MOD_PATH,
    _EVAL_EXT_PKG_DIR,
    _V8_PL120_PATH,
    Any,
    Callable,
    ast,
    contextlib,
    importlib,
    io,
    json,
    math,
    np,
    os,
    types,
)

__all__ = [
    "_EVAL_EXT_CLI_PATH",
    "_EVAL_EXT_MOD_PATH",
    "_EVAL_EXT_PKG_DIR",
    "_REPO_ROOT",
    "_TPU_PKG_ROOT",
    "_V8_PL120_PATH",
    "Any",
    "Callable",
    "Path",
    "_assert_raises",
    "_capture_print_summary",
    "_get_eval_cli_mod",
    "_get_eval_ext_mod",
    "_get_v8_pl120_mod",
    "_load_module_from_path",
    "_minimal_legacy_summary",
    "ast",
    "contextlib",
    "importlib",
    "io",
    "json",
    "main",
    "math",
    "np",
    "os",
    "sys",
    "test_build_eval_json_summary_attaches_aivat_and_raw_pl120_decomp",
    "test_decompose_pl120_matches_v8_reference_dirichlet_and_real_rates",
    "test_decompose_pl120_rejects_malformed_and_nonfinite_inputs",
    "test_decompose_pl120_uniform_and_pure_vertices",
    "test_eval_combat_counts_31_slot_avoid4_buckets_and_add",
    "test_eval_combat_counts_legacy_15_slot_zero_pad_compat",
    "test_hydra3_tpu_eval_ext_has_no_hydra3_v8_import",
    "test_print_summary_with_and_without_pl120_decomp",
    "types",
]


def main() -> int:
    for fn in (
        test_decompose_pl120_uniform_and_pure_vertices,
        test_decompose_pl120_matches_v8_reference_dirichlet_and_real_rates,
        test_decompose_pl120_rejects_malformed_and_nonfinite_inputs,
        test_build_eval_json_summary_attaches_aivat_and_raw_pl120_decomp,
        test_print_summary_with_and_without_pl120_decomp,
        test_hydra3_tpu_eval_ext_has_no_hydra3_v8_import,
        test_eval_combat_counts_legacy_15_slot_zero_pad_compat,
        test_eval_combat_counts_31_slot_avoid4_buckets_and_add,
    ):
        fn()
        print(f"PASS: {fn.__name__}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
