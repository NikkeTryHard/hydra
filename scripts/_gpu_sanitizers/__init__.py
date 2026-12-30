#!/usr/bin/env python3
"""Self-adapting two-phase parallel GPU compute-sanitizer runner under CUDA MPS.

Key speed, safety & future-proofing mechanisms (100% lossless bug coverage):
1. Dynamic GTest discovery (`--gtest_list_tests`) automatically picks up added,
   renamed, or modified tests across every binary without manual config edits.
2. Persistent rolling per-test timing DB (`sanitizer_cache/timings.json`) drives
   global Longest-Processing-Time-First (LPT) scheduling and adaptive sharding:
   heavy tests run solo so they never create serial tails, while fast tests
   bin-pack into balanced shards (`<= target_s`) to amortize process/patching cost.
3. Semantic ELF64 code+fatbin content hashing excludes `.hydra3_build_info`,
   `.comment`, `.note.gnu.build-id`, and `.debug_*`, so non-CUDA commits never
   invalidate cached GPU sanitizer results while any code/fatbin edit does.
4. Lossless CUDA 13.x Compute Sanitizer accelerations (auto-probed via `--help`):
   - Optional `--memcheck-build-dir` runs Phase-1 `memcheck` on `-fdevice-sanitize=memcheck`
     (cuCatch compile-time instrumentation: ~10x faster + stronger fat-pointer/SMEM OOB).
   - `--track-stream-ordered-races no` on binaries without multi-stream `cudaMallocAsync`
     (eliminates CUDA 13.1+ 3x-31x default slowdown with zero coverage loss).
   - `--force-synchronization-limit 8` on `racecheck` bounds host trace RAM from
     25-37 GiB down to <2-3 GiB with 100% full hazard precision.
   - `--show-backtrace no` on passing sweeps with automatic `--show-backtrace yes`
     (and serial non-MPS) retry on any failing shard.
   - `--check-warpgroup-mma no` on non-Hopper GPUs (`compute_cap != 9.0`),
     Linux UDS transport (`NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE=uds`),
     `CUDA_MODULE_LOADING=LAZY`, `CUDA_CACHE_MAXSIZE=4294967296` (4 GiB),
     `HYDRA3_DISABLE_LT_AUTOTUNE=1`, and `HYDRA3_CUBLAS_FAST_PROBE=1`.
5. Live cgroup v2 + host RAM user-scope guard (`scripts/_mem_guard.py`) + per-test
   heavy-VRAM exclusivity so parallel sanitizers never OOM host RAM or 12 GiB VRAM.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from functools import cache

from _affected_tests import (
    compute_effective_affected_ref,
    detect_changed_files,
    find_repo_root,
    rebuild_rust_bc,
    resolve_affected_binaries,
    rust_bc_staleness,
)
from _gpu_sched import (
    CompletedJob,
    JobEstimate,
    NvmlMonitor,
    ResourceStatsDB,
    RunningJob,
    format_resource_hog_summary,
    pick_admissible_index,
)
from _mem_guard import (
    default_reserve_mib,
    ensure_mem_guarded_scope,
    read_effective_headroom_mib,
)
from _mps import (
    active_gpu_selector,
    apply_fast_cuda_env,
    apply_mps_mem_limit,
    defer_termination_signals,
    mps_session,
    mps_terminate_client_tree,
    strip_mps_env,
)

from .cli import main
from .elf_cache import (
    _IGNORED_ELF_SECTIONS,
    _RUNNER_CONTROL_ENV_KEYS,
    _ambient_hydra_env,
    _can_waive_mps_flake,
    _elf_code_sha256_impl,
    _ext_weights_sig,
    _file_sha256,
    _has_gtest_failure,
    _has_gtest_skip,
    _has_sanitizer_error,
    _san_env_sig,
    _unit_cache_key,
    _update_timings,
    _write_cache_marker,
    load_timings,
    save_timings,
)
from .job_specs import (
    HEAVY_VRAM_BINS,
    HEAVY_VRAM_TESTS,
    BaseJob,
    ShardJob,
    _env_tag,
    _list_gtest_cases,
    _prior_dt,
    _rel_bin,
    _resolve_racecheck_launch_count,
    _timing_key,
    build_jobs,
    discover_all_cases,
)
from .memcheck_sync import (
    _GTEST_FAIL_RE,
    _GTEST_SKIP_RE,
    _MPS_FLAKE_RE,
    _NON_GTEST_FAIL_RE,
    _SAN_FINDING_RE,
    _SAN_VER_RE,
    ASYNC_ALLOC_BINS,
    COMMON,
    EXT_PARITY_LONG_RC,
    EXT_WEIGHTS_BINS,
    G4W3_RC,
    G4W4_RC,
    G4W6_RC,
    RC_KNS,
    V7RL_RC,
    V71RL_FAST_SYNC_INIT,
    V71RL_RC,
    V72EVAL_FAST_SYNC_INIT,
    V72EVAL_LONG_RC,
    V72RL_FAST_SYNC_INIT,
    V72RL_LONG_RC,
    V72SEARCH_R34_FAST_SYNC_INIT,
    V72SEARCH_R34_LONG_RC,
    V72SLICE9_LONG_RC,
    SanCaps,
    _cmake_caches_compatible_for_memcheck,
    _effective_rc_kns,
    _nvidia_smi_id_args,
    _parse_san_version,
    _probe_san_caps,
    _probe_san_caps_cached,
    _read_cmake_cache,
    _targets_hopper,
    _tracks_stream_ordered_races,
)
from .phase import _run_phase
from .runner import (
    _NINJA_BENIGN_LINE_RE,
    _NINJA_VERIFY_GLOBS_RE,
    _auto_detect_fresh_mc_dir,
    _build_ninja_bins,
    _build_san_cmd,
    _kill_proc_group,
    _ninja_has_pending_work,
    run_shard,
)
from .sharding import (
    _avail_ram_mb,
    _effective_shard_timeout,
    _gpu_vram_mb,
    _is_heavy_vram_shard,
    expand_shards,
)

__all__ = [
    "ASYNC_ALLOC_BINS",
    "COMMON",
    "EXT_PARITY_LONG_RC",
    "EXT_WEIGHTS_BINS",
    "G4W3_RC",
    "G4W4_RC",
    "G4W6_RC",
    "HEAVY_VRAM_BINS",
    "HEAVY_VRAM_TESTS",
    "RC_KNS",
    "V7RL_RC",
    "V71RL_FAST_SYNC_INIT",
    "V71RL_RC",
    "V72EVAL_FAST_SYNC_INIT",
    "V72EVAL_LONG_RC",
    "V72RL_FAST_SYNC_INIT",
    "V72RL_LONG_RC",
    "V72SEARCH_R34_FAST_SYNC_INIT",
    "V72SEARCH_R34_LONG_RC",
    "V72SLICE9_LONG_RC",
    "_GTEST_FAIL_RE",
    "_GTEST_SKIP_RE",
    "_IGNORED_ELF_SECTIONS",
    "_MPS_FLAKE_RE",
    "_NINJA_BENIGN_LINE_RE",
    "_NINJA_VERIFY_GLOBS_RE",
    "_NON_GTEST_FAIL_RE",
    "_RUNNER_CONTROL_ENV_KEYS",
    "_SAN_FINDING_RE",
    "_SAN_VER_RE",
    "BaseJob",
    "Callable",
    "CompletedJob",
    "JobEstimate",
    "NvmlMonitor",
    "ResourceStatsDB",
    "RunningJob",
    "SanCaps",
    "ShardJob",
    "ThreadPoolExecutor",
    "_ambient_hydra_env",
    "_auto_detect_fresh_mc_dir",
    "_avail_ram_mb",
    "_build_ninja_bins",
    "_build_san_cmd",
    "_can_waive_mps_flake",
    "_cmake_caches_compatible_for_memcheck",
    "_effective_rc_kns",
    "_effective_shard_timeout",
    "_elf_code_sha256_impl",
    "_env_tag",
    "_ext_weights_sig",
    "_file_sha256",
    "_gpu_vram_mb",
    "_has_gtest_failure",
    "_has_gtest_skip",
    "_has_sanitizer_error",
    "_is_heavy_vram_shard",
    "_kill_proc_group",
    "_list_gtest_cases",
    "_ninja_has_pending_work",
    "_nvidia_smi_id_args",
    "_parse_san_version",
    "_prior_dt",
    "_probe_san_caps",
    "_probe_san_caps_cached",
    "_read_cmake_cache",
    "_rel_bin",
    "_resolve_racecheck_launch_count",
    "_run_phase",
    "_san_env_sig",
    "_targets_hopper",
    "_timing_key",
    "_tracks_stream_ordered_races",
    "_unit_cache_key",
    "_update_timings",
    "_write_cache_marker",
    "active_gpu_selector",
    "apply_fast_cuda_env",
    "apply_mps_mem_limit",
    "argparse",
    "build_jobs",
    "cache",
    "compute_effective_affected_ref",
    "dataclass",
    "default_reserve_mib",
    "defer_termination_signals",
    "detect_changed_files",
    "discover_all_cases",
    "ensure_mem_guarded_scope",
    "expand_shards",
    "find_repo_root",
    "format_resource_hog_summary",
    "hashlib",
    "json",
    "load_timings",
    "main",
    "mps_session",
    "mps_terminate_client_tree",
    "nullcontext",
    "os",
    "pick_admissible_index",
    "re",
    "read_effective_headroom_mib",
    "rebuild_rust_bc",
    "resolve_affected_binaries",
    "run_shard",
    "rust_bc_staleness",
    "save_timings",
    "shutil",
    "signal",
    "strip_mps_env",
    "struct",
    "subprocess",
    "suppress",
    "sys",
    "tempfile",
    "threading",
    "time",
    "traceback",
]
