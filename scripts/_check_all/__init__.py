"""Parallel full-verification runner: build once, then (static || tests || scripts || TPU CPU), then GPU sanitizers."""

from __future__ import annotations

import argparse
import fcntl
import glob
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress

from _affected_tests import (
    TPU_CPU_CORE_TESTS,
    TPU_CPU_EXT_TESTS,
    TPU_HOST_TEST_BINS,
    _global_trigger_reason,
    compute_effective_affected_ref,
    detect_changed_files,
    find_repo_root,
    rebuild_rust_bc,
    resolve_affected_binaries,
    resolve_affected_ctests,
    resolve_affected_non_ctest,
    resolve_affected_tpu_host_bins,
    rust_bc_staleness,
)
from _mem_guard import ensure_mem_guarded_scope, read_effective_headroom_mib
from run_gpu_sanitizers import (
    _cmake_caches_compatible_for_memcheck,
)
from run_gpu_sanitizers import (
    build_jobs as _build_sanitizer_jobs,
)

from .cli import main
from .config import (
    _TPU_CPP_SRC_EXTS,
    _TPU_EXT_REQUIRED_TESTS,
    TPU_EXT_TARGET,
    _bounded_build_jobs,
    _build_child_env,
    _cmake_bool_is_off,
    _memcheck_cache_matches,
    _read_cmake_cache,
    _resolve_memcheck_build_dir,
    report,
    run_captured,
)
from .gates import _resolve_non_ctest_scope, _run_script_tests
from .prebuild import (
    _memcheck_gpu_bins,
    _prebuild,
    _prebuild_memcheck,
    _prewarm_ctest_discovery,
)
from .tpu_host import (
    _find_configured_tpu_build_dir,
    _find_mahcu_tpu_ext_dir,
    _find_tpu_host_bin,
    _is_cmake_configured,
    _newest_tpu_cpp_source_mtime_ns,
    _prebuild_tpu,
    _run_tpu_host_tests,
    _tpu_build_dir_candidates,
    _tpu_cmake_has_target,
)
from .tpu_python import (
    _find_tpu_python,
    _has_mahcu_tpu_ext,
    _run_tpu_python_tests,
    _tpu_cpu_env,
)

__all__ = [
    "TPU_CPU_CORE_TESTS",
    "TPU_CPU_EXT_TESTS",
    "TPU_EXT_TARGET",
    "TPU_HOST_TEST_BINS",
    "_TPU_CPP_SRC_EXTS",
    "_TPU_EXT_REQUIRED_TESTS",
    "ExitStack",
    "Mapping",
    "Sequence",
    "ThreadPoolExecutor",
    "_bounded_build_jobs",
    "_build_child_env",
    "_build_sanitizer_jobs",
    "_cmake_bool_is_off",
    "_cmake_caches_compatible_for_memcheck",
    "_find_configured_tpu_build_dir",
    "_find_mahcu_tpu_ext_dir",
    "_find_tpu_host_bin",
    "_find_tpu_python",
    "_global_trigger_reason",
    "_has_mahcu_tpu_ext",
    "_is_cmake_configured",
    "_memcheck_cache_matches",
    "_memcheck_gpu_bins",
    "_newest_tpu_cpp_source_mtime_ns",
    "_prebuild",
    "_prebuild_memcheck",
    "_prebuild_tpu",
    "_prewarm_ctest_discovery",
    "_read_cmake_cache",
    "_resolve_memcheck_build_dir",
    "_resolve_non_ctest_scope",
    "_run_script_tests",
    "_run_tpu_host_tests",
    "_run_tpu_python_tests",
    "_tpu_build_dir_candidates",
    "_tpu_cmake_has_target",
    "_tpu_cpu_env",
    "argparse",
    "compute_effective_affected_ref",
    "detect_changed_files",
    "ensure_mem_guarded_scope",
    "fcntl",
    "find_repo_root",
    "glob",
    "main",
    "os",
    "read_effective_headroom_mib",
    "rebuild_rust_bc",
    "report",
    "resolve_affected_binaries",
    "resolve_affected_ctests",
    "resolve_affected_non_ctest",
    "resolve_affected_tpu_host_bins",
    "run_captured",
    "rust_bc_staleness",
    "shutil",
    "subprocess",
    "suppress",
    "sys",
    "time",
]
