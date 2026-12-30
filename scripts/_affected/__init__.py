"""Package split from the former `_affected_tests` module."""

from __future__ import annotations

import argparse
import json
import os
import subprocess as subprocess
from collections.abc import Sequence

from .cpp_tokens import (
    _DEFINE_NAME_RE,
    _DIR_KW_RE,
    _GTEST_FILTER_PREFIX,
    _HWS_RE,
    _IDENT_RE,
    _LIT_PREFIXES,
    _NUM_RE,
    _PUNC2,
    _PUNC3,
    _PUNC4,
    _UNSUPPORTED_GTEST_MACROS,
    _CppToken,
    _extract_gtest_filter,
    _gtest_filter_matches,
    _gtest_pattern_matches,
    _GTestSpan,
    _match_line_splice,
    _match_lit_prefix,
    _parse_gtest_spans,
    _ParsedGTestFile,
    _scan_block_comment,
    _scan_directive,
    _scan_line_comment,
    _scan_raw_string,
    _tokenize_cpp23,
    is_comment_or_ws_only_cpp_diff,
)
from .git_diff import (
    _BUILT_GIT_DIFF_SHA_RE,
    _BUILT_GIT_DIRTY_RE,
    _BUILT_GIT_SHA_RE,
    _CODE_EXTS,
    _CPP_CUDA_EXTS,
    _HEADER_EXTS,
    _HEX_SHA_RE,
    _HUNK_RE,
    _apply_built_sha_drift,
    _find_containing_span,
    _git_rev_parse,
    _git_show_text,
    _git_tracked_dirty_diff_sha256,
    _git_z_paths,
    _hunk_overlaps_directive,
    _is_comment_only_changed_file,
    _is_gtest_source,
    _parse_porcelain_z,
    _read_build_info_git_state,
    _read_built_git_sha,
    _read_diff_pair,
    _resolve_diff_endpoints,
    _split_git_range,
    compute_effective_affected_ref,
    detect_changed_files,
    narrow_gtest_cases_for_diff,
)
from .ninja_graph import (
    _AMPERE_ARCH_RE,
    _GLOBAL_TRIGGER_BASENAMES,
    _GLOBAL_TRIGGER_FILES,
    _GLOBAL_TRIGGER_PREFIXES,
    _GRAPH_EDGE_RE,
    _GRAPH_NODE_RE,
    _HOPPER_ARCH_RE,
    _HYGIENE_TRIGGER_FILES,
    _bfs_reachable,
    _extract_ctest_bin,
    _extract_unbuilt_ctest_bin,
    _global_trigger_reason,
    _is_inactive_arch_file,
    _read_configured_cuda_archs,
    build_ctest_regex,
    parse_ninja_deps,
    parse_ninja_graph,
)
from .resolver import (
    resolve_affected_binaries,
    resolve_affected_ctests,
)
from .tpu_map import (
    _RUST_BC_MANIFEST,
    _RUST_BC_STATICLIB,
    _TPU_HOST_TEST_SRCS,
    _TPU_SHARED_CORE_EXT_FILES,
    _TPU_SHARED_CORE_EXT_PREFIXES,
    TPU_CPU_CORE_TESTS,
    TPU_CPU_EXT_TESTS,
    TPU_HOST_TEST_BINS,
    AffectedPlan,
    _fallback_all_tpu_tests,
    _is_tpu_ext_file,
    _is_tpu_shared_core_ext_file,
    _run_all_tpu_tests,
    find_repo_root,
    is_rust_bc_source,
    rebuild_rust_bc,
    resolve_affected_non_ctest,
    resolve_affected_tpu_host_bins,
    rust_bc_staleness,
)

__all__ = [
    "TPU_CPU_CORE_TESTS",
    "TPU_CPU_EXT_TESTS",
    "TPU_HOST_TEST_BINS",
    "_AMPERE_ARCH_RE",
    "_BUILT_GIT_DIFF_SHA_RE",
    "_BUILT_GIT_DIRTY_RE",
    "_BUILT_GIT_SHA_RE",
    "_CODE_EXTS",
    "_CPP_CUDA_EXTS",
    "_DEFINE_NAME_RE",
    "_DIR_KW_RE",
    "_GLOBAL_TRIGGER_BASENAMES",
    "_GLOBAL_TRIGGER_FILES",
    "_GLOBAL_TRIGGER_PREFIXES",
    "_GRAPH_EDGE_RE",
    "_GRAPH_NODE_RE",
    "_GTEST_FILTER_PREFIX",
    "_HEADER_EXTS",
    "_HEX_SHA_RE",
    "_HOPPER_ARCH_RE",
    "_HUNK_RE",
    "_HWS_RE",
    "_HYGIENE_TRIGGER_FILES",
    "_IDENT_RE",
    "_LIT_PREFIXES",
    "_NUM_RE",
    "_PUNC2",
    "_PUNC3",
    "_PUNC4",
    "_RUST_BC_MANIFEST",
    "_RUST_BC_STATICLIB",
    "_TPU_HOST_TEST_SRCS",
    "_TPU_SHARED_CORE_EXT_FILES",
    "_TPU_SHARED_CORE_EXT_PREFIXES",
    "_UNSUPPORTED_GTEST_MACROS",
    "AffectedPlan",
    "_CppToken",
    "_GTestSpan",
    "_ParsedGTestFile",
    "_apply_built_sha_drift",
    "_bfs_reachable",
    "_cli_main",
    "_extract_ctest_bin",
    "_extract_gtest_filter",
    "_extract_unbuilt_ctest_bin",
    "_fallback_all_tpu_tests",
    "_find_containing_span",
    "_git_rev_parse",
    "_git_show_text",
    "_git_tracked_dirty_diff_sha256",
    "_git_z_paths",
    "_global_trigger_reason",
    "_gtest_filter_matches",
    "_gtest_pattern_matches",
    "_hunk_overlaps_directive",
    "_is_comment_only_changed_file",
    "_is_gtest_source",
    "_is_inactive_arch_file",
    "_is_tpu_ext_file",
    "_is_tpu_shared_core_ext_file",
    "_match_line_splice",
    "_match_lit_prefix",
    "_parse_gtest_spans",
    "_parse_porcelain_z",
    "_read_build_info_git_state",
    "_read_built_git_sha",
    "_read_configured_cuda_archs",
    "_read_diff_pair",
    "_resolve_diff_endpoints",
    "_run_all_tpu_tests",
    "_scan_block_comment",
    "_scan_directive",
    "_scan_line_comment",
    "_scan_raw_string",
    "_split_git_range",
    "_tokenize_cpp23",
    "build_ctest_regex",
    "compute_effective_affected_ref",
    "detect_changed_files",
    "find_repo_root",
    "is_comment_or_ws_only_cpp_diff",
    "is_rust_bc_source",
    "narrow_gtest_cases_for_diff",
    "parse_ninja_deps",
    "parse_ninja_graph",
    "rebuild_rust_bc",
    "resolve_affected_binaries",
    "resolve_affected_ctests",
    "resolve_affected_non_ctest",
    "resolve_affected_tpu_host_bins",
    "rust_bc_staleness",
    "subprocess",
]


def _cli_main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Inspect affected CTests, GPU binaries, and TPU/script suites for a git diff."
    )
    ap.add_argument(
        "--build-dir",
        default="build/hydra3",
        help="CMake/Ninja build directory (default: build/hydra3)",
    )
    ap.add_argument(
        "--ref",
        default=None,
        help="Git ref or range (default: uncommitted working tree or HEAD~1..HEAD)",
    )
    ap.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Explicit repo-relative file paths for dry-run non-CTest TPU/script resolution",
    )
    args = ap.parse_args(argv)
    repo = find_repo_root(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if args.files is not None:
        script_hit, tpu_tests, tpu_host_hit = resolve_affected_non_ctest(args.files)
        host_bins = resolve_affected_tpu_host_bins(args.files)
        print(
            json.dumps(
                {
                    "changed_files": list(args.files),
                    "affected_script_tests": script_hit,
                    "affected_tpu_tests": list(tpu_tests),
                    "affected_tpu_host": tpu_host_hit,
                    "affected_tpu_host_bins": list(host_bins),
                },
                indent=2,
            )
        )
        return 0
    bdir = args.build_dir if os.path.isabs(args.build_dir) else os.path.join(repo, args.build_dir)
    plan = resolve_affected_ctests(repo, bdir, args.ref, auto_rebuild_rust=False)
    print(
        json.dumps(
            {
                "run_all": plan.run_all,
                "reason": plan.reason,
                "diff_label": plan.diff_label,
                "changed_files": list(plan.changed_files),
                "affected_bins": sorted(plan.affected_bins),
                "affected_gtest_filters": {
                    k: list(v) for k, v in sorted(plan.affected_gtest_filters.items())
                },
                "affected_ctests_count": len(plan.affected_ctests),
                "total_ctests": plan.total_ctests,
                "affected_script_tests": plan.affected_script_tests,
                "affected_tpu_tests": list(plan.affected_tpu_tests),
                "affected_tpu_host": plan.affected_tpu_host,
                "affected_tpu_host_bins": list(plan.affected_tpu_host_bins),
            },
            indent=2,
        )
    )
    return 0
