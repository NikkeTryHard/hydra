"""Unit and integration tests for exact Ninja + Git diff affected-test resolution."""

from __future__ import annotations

import _affected_tests_common as _common
from _affected_tests_build_and_runtime import (
    test_p1_03_build_affected_survives_build_info_gen_overwrite_all_4_scenarios,
    test_p1_04_test_tpu_host_bash_set_e_aborts_on_cmake_failure,
    test_p2_02_and_p2_19_run_test_fast_double_signal_and_rc0_orphan_cleanup,
    test_p2_16_dirty_build_clean_revert_vs_dirty_loop_and_lexer_and_ext_triggers,
)
from _affected_tests_build_graph_live import (
    test_resolve_affected_real_build_graph_and_live_ctest_regex,
)
from _affected_tests_check_all_guards import (
    test_p1_har_01_and_p2_har_05_check_all_strips_affected_and_bad_memcheck_env,
    test_p2_17_and_swarm2_p1_03_check_all_and_lint_all_guards,
)
from _affected_tests_cpp_narrowing import (
    test_gtest_filter_matches_exact_and_negative_batches,
    test_is_comment_or_ws_only_cpp_diff_false_cases,
    test_is_comment_or_ws_only_cpp_diff_true_cases,
    test_narrow_gtest_cases_for_diff_body_only_and_fail_safes,
)
from _affected_tests_dirty_sha import (
    test_p1_har_02_dirty_lagging_sha_fails_safe_and_prebuild_dirty_mismatch_live,
)
from _affected_tests_git_ninja import (
    test_build_ctest_regex_uses_kwsys_capturing_group_and_escapes_dots,
    test_extract_user_regex_supports_all_ctest_forms,
    test_inactive_arch_check_respects_configured_cuda_archs,
    test_parse_ninja_deps_normalizes_relative_and_filters_system_headers,
    test_parse_ninja_graph_and_bfs_transitivity,
    test_parse_porcelain_z_handles_renames_deletes_untracked_and_spaces,
    test_resolve_affected_fails_safe_on_global_triggers,
)
from _affected_tests_guards_and_lexer import (
    test_p1_har_07_built_sha_drift_dirty_clean_and_corrupt,
    test_p2_06_gpu_sched_global_trigger_and_check_all_guards,
    test_p2_13_directive_digit_sep_raw_string_line_splice_and_partial_macro_narrowing,
    test_resolve_affected_ctests_not_built_zero_spill_and_other_guards,
    test_swarm2_num_re_exponent_sign_tokenization,
)
from _affected_tests_memcheck_and_ext import (
    test_p2_har_01_04_06_memcheck_ref_ext_required_and_not_built_ext_triggers,
)
from _affected_tests_mps_and_sanitizers import (
    test_p2_03_and_p2_19_mps_cvd_spec_and_nvml_sched,
    test_p2_05_p2_16b_p2_18_and_swarm2_p1_04_gpu_sanitizers,
)
from _affected_tests_signals_and_env_cache import (
    test_p2_har_02_03_07_08_and_p3_har_02_mt_signals_uuid_mps_and_env_cache,
)
from _affected_tests_sources_and_changes import (
    test_detect_changed_files_root_clean_range_and_worktree,
    test_header_soundness_guards_unbuilt_target_and_incomplete_deps,
    test_rust_bc_source_and_staleness_and_missing_lib_guard,
    test_subfile_layers_integrate_with_resolve_affected_binaries_and_ctests,
    test_tpu_host_and_non_ctest_resolution,
)

ROOT = _common.ROOT
SCRIPTS_DIR = _common.SCRIPTS_DIR

_EXPORTED_TESTS = (
    test_parse_porcelain_z_handles_renames_deletes_untracked_and_spaces,
    test_parse_ninja_deps_normalizes_relative_and_filters_system_headers,
    test_parse_ninja_graph_and_bfs_transitivity,
    test_build_ctest_regex_uses_kwsys_capturing_group_and_escapes_dots,
    test_extract_user_regex_supports_all_ctest_forms,
    test_inactive_arch_check_respects_configured_cuda_archs,
    test_resolve_affected_fails_safe_on_global_triggers,
    test_resolve_affected_real_build_graph_and_live_ctest_regex,
    test_is_comment_or_ws_only_cpp_diff_true_cases,
    test_is_comment_or_ws_only_cpp_diff_false_cases,
    test_narrow_gtest_cases_for_diff_body_only_and_fail_safes,
    test_gtest_filter_matches_exact_and_negative_batches,
    test_subfile_layers_integrate_with_resolve_affected_binaries_and_ctests,
    test_rust_bc_source_and_staleness_and_missing_lib_guard,
    test_header_soundness_guards_unbuilt_target_and_incomplete_deps,
    test_tpu_host_and_non_ctest_resolution,
    test_detect_changed_files_root_clean_range_and_worktree,
    test_resolve_affected_ctests_not_built_zero_spill_and_other_guards,
    test_p1_har_07_built_sha_drift_dirty_clean_and_corrupt,
    test_swarm2_num_re_exponent_sign_tokenization,
    test_p2_13_directive_digit_sep_raw_string_line_splice_and_partial_macro_narrowing,
    test_p2_06_gpu_sched_global_trigger_and_check_all_guards,
    test_p1_03_build_affected_survives_build_info_gen_overwrite_all_4_scenarios,
    test_p2_16_dirty_build_clean_revert_vs_dirty_loop_and_lexer_and_ext_triggers,
    test_p1_04_test_tpu_host_bash_set_e_aborts_on_cmake_failure,
    test_p2_02_and_p2_19_run_test_fast_double_signal_and_rc0_orphan_cleanup,
    test_p2_03_and_p2_19_mps_cvd_spec_and_nvml_sched,
    test_p2_05_p2_16b_p2_18_and_swarm2_p1_04_gpu_sanitizers,
    test_p2_17_and_swarm2_p1_03_check_all_and_lint_all_guards,
    test_p1_har_01_and_p2_har_05_check_all_strips_affected_and_bad_memcheck_env,
    test_p1_har_02_dirty_lagging_sha_fails_safe_and_prebuild_dirty_mismatch_live,
    test_p2_har_01_04_06_memcheck_ref_ext_required_and_not_built_ext_triggers,
    test_p2_har_02_03_07_08_and_p3_har_02_mt_signals_uuid_mps_and_env_cache,
)


def __getattr__(name: str):
    return getattr(_common, name)
