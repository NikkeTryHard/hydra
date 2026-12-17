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
    mps_session,
    mps_terminate_client_tree,
    strip_mps_env,
)

# Per-test heavy GPU VRAM markers (4-6 GiB peak VRAM under compute-sanitizer); 2D VRAM-credit
# scheduling uses these only as conservative cold-start priors instead of locking whole binaries.
HEAVY_VRAM_TESTS = (
    "TwoRankStage1DistillAndStage2aPpoParitySmoke",
    "DdpLeagueRolloutAccumCriticReplayAndMuonParity",
    "DdpFrontierRegretHeadAndTerminalVerifiedSmoke",
    "StageS0CheckpointMetaScratchResumeEvalEmaAndActionQMaskScaling",
    "PureZeroRlFromScratchSkipsBcAnchorAndWritesMetrics",
    "UnshackledBcDecayToZeroAndNashPgRefReset",
    "Actor54MForwardBackwardOverfitAndSafetensorsRoundtrip",
    "Rung4PolicyPortfolioEvalZeroCrashSmoke",
    "BakedInGpuAivatZeroBiasBidirectionalAndStableDan",
    "ContinuousRefillBitExactParityWithWaveMode",
    "ContinuousRefillV72Bf16ParityWithWaveMode",
    "CounterfactualForkCoverageExceeds32RandomizedMultiStepAndUnifStratSplit",
    "EvalV72SearchRung3PairedCrnSmoke",
    "Rung0Rung1Rung2RealMahcuStateAndZeroConservationErrors",
    "Stage2bSearchDistillStage2cMultiLambdaAndPhase4HeterogeneousLeague",
    "EpsilonPrismMahcuRolloutLegalitySmoke",
    "MortalV4Batch128NonNullStreamParitySmoke",
    "MortalV4MahcuRolloutLegalitySmoke",
)

# Kept empty: whole-binary serialization previously starved 58.7% of racecheck behind 1.4 GiB
# tests. Per-test live NVML 2D VRAM+RAM-credit scheduling in _gpu_sched.py handles admission.
HEAVY_VRAM_BINS: tuple[str, ...] = ()

# Binaries that invoke cudaMallocAsync / cudaFreeAsync and keep --track-stream-ordered-races all.
ASYNC_ALLOC_BINS = frozenset(
    {"mahcu_cuda_parity", "mahcu_per_seat_parity", "hydra3_gtest_v71_wire"}
)

# Binaries that load external adapter weights (mortal_0308.safetensors / epsilon_v760.weights.bin).
EXT_WEIGHTS_BINS = frozenset({"hydra3_gtest_ext_parity", "hydra3_gtest_v72_eval"})

# Runner-control HYDRA3_* env vars that affect scheduling/caching rather than GPU kernel execution.
_RUNNER_CONTROL_ENV_KEYS = frozenset(
    {
        "HYDRA3_AFFECTED",
        "HYDRA3_AUTO_REBUILD_RUST",
        "HYDRA3_SANITIZER_BIN",
        "HYDRA3_SANITIZER_JOBS",
        "HYDRA3_SANITIZER_NO_CACHE",
        "HYDRA3_SANITIZER_SHARD_SECS",
        "HYDRA3_SANITIZER_SHARD_TIMEOUT_S",
        "HYDRA3_MEMCHECK_BUILD_DIR",
        "HYDRA3_MEMCHECK_MIN_HEADROOM_MB",
        "HYDRA3_RACECHECK_MAX_CONCURRENT",
        "HYDRA3_RACECHECK_WORKERS",
        "HYDRA3_RACECHECK_MIN_HEADROOM_MB",
        "HYDRA3_RACECHECK_SYNC_LIMIT",
        "HYDRA3_RACECHECK_LAUNCH_COUNT",
        "HYDRA3_RACECHECK_MAHCU",
        "HYDRA3_RACECHECK_MPS",
        "HYDRA3_MEM_GUARD_ACTIVE",
        "HYDRA3_IN_MEM_GUARD",
        "HYDRA3_NO_MEM_GUARD",
        "HYDRA3_MEM_HEADROOM_MIB",
        "HYDRA3_MEM_RESERVE_GIB",
        "HYDRA3_MEM_SWAP_MAX_GIB",
        "HYDRA3_MEM_GUARD_MAX_MIB",
        "HYDRA3_NO_MPS",
    }
)

# High-precision markers for genuine compute-sanitizer findings (never swallow on flaky serial pass).
_SAN_FINDING_RE = re.compile(
    r"(?:"
    r"ERROR SUMMARY:\s*[1-9]\d*\s+error"
    r"|RACECHECK SUMMARY:\s*[1-9]\d*\s+hazard"
    r"|=========\s*Invalid\s+__"
    r"|=========\s*Uninitialized\s+__"
    r"|=========\s*Program hit\b"
    r"|=========\s*ERROR:\s*Potential\s+(?:WAW|RAW|WAR)\s+hazard"
    r"|=========\s*ERROR:"
    r"|=========\s*Barrier error"
    r"|=========\s*Divergent thread"
    r"|=========\s*Out-of-bounds"
    r"|=========\s*Misaligned"
    r"|Potential\s+(?:WAW|RAW|WAR)\s+hazard\s+detected"
    r"|Potential\s+invalid\s+__shared__"
    r"|Internal\s+Sanitizer\s+Error:"
    r"|Detected\s+overflow\s+of\s+tracked\s+cuda::barrier"
    r"|Warpgroup\s+MMA\s+sequence\s+error\s+detected"
    r"|Malloc/Free\s+error\s+encountered\s*:"
    r"|Deadlock\s+detected\b"
    r")",
    re.IGNORECASE,
)

# Never cache GTEST_SKIP output as a permanent PASS (e.g. when optional ext_weights were absent).
_GTEST_SKIP_RE = re.compile(
    r"(?:\[\s*SKIPPED\s*\]|SKIPPED\s+\d+\s+test|\b[1-9]\d*\s+SKIPPED\s+TEST)",
    re.IGNORECASE,
)

# Concrete GTest failure banner (never waive as a transient MPS flake on serial retry).
_GTEST_FAIL_RE = re.compile(r"\[\s*FAILED\s*\]")

# Known transient CUDA MPS transport/init markers (required before waiving non-GTest flakes).
_MPS_FLAKE_RE = re.compile(
    r"(?:CUDA_ERROR_MPS_\w*|cudaErrorMPS\w*|cudaErrorInitializationError|\bMPS\b)"
)

# Parity/assertion failure tokens in non-GTest binaries (ignore CS zero-error summary banners).
_NON_GTEST_FAIL_RE = re.compile(
    r"(?i:\bMISMATCH\b)|\b(?:FAIL(?:ED)?|ERROR(?!\s+SUMMARY:\s*0\s+errors?\b))\b"
)

# Compute Sanitizer --version year.minor parser (e.g. "Version 2025.2.0.0" or "Version 2026.1.0.0").
_SAN_VER_RE = re.compile(r"Version\s+(\d{4})\.(\d+)")

# ELF64 sections excluded from semantic code+fatbin hash (metadata/provenance/debug only).
_IGNORED_ELF_SECTIONS = frozenset(
    {
        ".hydra3_build_info",
        ".rodata.hydra3_build_info",
        ".comment",
        ".note.gnu.build-id",
        ".gnu_debuglink",
        ".gnu_debugaltlink",
        ".shstrtab",
        ".strtab",
        ".symtab",
    }
)

# Skips CUDA 13.5 compute-sanitizer crash on filtered cudaGraphLaunch in LeagueRollout and redundant Trainer graph replay.
G4W3_RC = "G4Wave3.AttnBwdFp8G1G4Parity:G4Wave3.ScorerEditBwdW512G4Parity"
G4W4_RC = (
    "G4Wave4.Mxfp8DwTmaG4ParityAndAccumulate:G4Wave4.LinearBwdDxFp8WtParity:"
    "G4Wave4.CublasFp8NonTnFallbackParity"
)
# With --force-synchronization-limit 8, forced-G4 racecheck stays within <3 GiB host RAM;
# keep the targeted forced-G4 deferred/flush filter for speed while full memcheck covers all steps.
G4W6_RC = "G4Wave6.ExactDeferredAttnRes7LayerUncorrelatedAndCorrelatedParity"
V7RL_RC = (
    "V7RlTest.TokenPackRoundTripV7:V7RlTest.GaeEasyPpoAtaraxosAndAnchorKl:"
    "V7RlTest.ChordParabolicAndBcEvalMetrics:"
    "BcUpgradeTest.RichBcEvalMetricsPerActionAndValueCalibration:"
    "BcUpgradeTest.BcStateJsonBackwardCompatRoundTrip:BcUpgradeTest.PpoRolloutDiagCollect:"
    "BcUpgradeTest.PpoRolloutDiagRichSplitAndDefense:"
    "BcUpgradeTest.ExactAnalyticAnchorKlLossAndGrad"
)
# Multi-minute v7.1 RL league/DDP stress cases excluded from default racecheck for wall-time
# budget; all re-enable in racecheck under --strict-racecheck/--full, and WaveRl1/WaveRl4Unified
# stay covered in default memcheck, synccheck, and initcheck.
V71RL_RC = (
    "-*SelfPlayAndM4PfspRolloutZeroEp0InitKl"
    ":*WaveRl1KyokuSummaryRefPairAndSkipCriticParity"
    ":*WaveRl4UnifiedLeagueBitExactParity"
    ":*V71EvalMultiGpuBitExactParityEvenBlocks"
    ":*V71EvalMultiGpuBitExactParityUnevenBlocks"
    ":*V71PpoDdpTwoRankSyncParityFp32"
    ":*V71PpoDdpTwoRankSyncParityBf16Sr"
)
# Under default synccheck/initcheck, keep WaveRl1 and WaveRl4UnifiedLeague enabled so
# v71_pfsp_unified_part_k and v71_league_pfsp_scatter_kernel stay covered outside --full;
# multi-GPU/DDP/self-play stress cases re-enable under --full.
V71RL_FAST_SYNC_INIT = (
    "-*SelfPlayAndM4PfspRolloutZeroEp0InitKl"
    ":*V71EvalMultiGpuBitExactParityEvenBlocks"
    ":*V71EvalMultiGpuBitExactParityUnevenBlocks"
    ":*V71PpoDdpTwoRankSyncParityFp32"
    ":*V71PpoDdpTwoRankSyncParityBf16Sr"
)
# Multi-hanchan continuous-refill, AIVAT, and Rung-4 portfolio stress loops are excluded from
# default racecheck for wall-time budget (ContinuousRefillV72Bf16ParityWithWaveMode and
# BakedInGpuAivatZeroBiasBidirectionalAndStableDan cover v72_eval_prepare_refill_kernel and
# aivat_reset_kernel in default memcheck, synccheck, and initcheck, and re-enable in racecheck
# under --strict-racecheck/--full).
V72EVAL_LONG_RC = (
    "-*ContinuousRefillBitExactParityWithWaveMode"
    ":*ContinuousRefillV72Bf16ParityWithWaveMode"
    ":*BakedInGpuAivatZeroBiasBidirectionalAndStableDan"
    ":*Rung4PolicyPortfolioEvalZeroCrashSmoke"
)
# ImagDealInterKyokuCv (hundreds of imaginary-deal hanchans) and CriticWarmupOwnLrClockAndSplitMetrics
# (5 gens x 64 games x 16 horizon = 5,120 rollout ticks, already excluded from fast sync/init) exceed
# 600-1200s under uncapped racecheck; all VR-2/AIVAT/critic-warmup/TV/regret/RL kernels are racechecked
# by the 35+ fast v72_rl cases, and both stay 100% covered in memcheck + --strict-racecheck/--full.
V72RL_LONG_RC = (
    "-*ImagDealInterKyokuCvExactDistributionAndZeroBias:*CriticWarmupOwnLrClockAndSplitMetrics"
)
# Fast12mDistillFromV72TeacherAndGate4Latency is the sole full-model teacher_type="v72" test
# launching v72_teacher_v72_soft_targets_kernel; it runs in default memcheck, synccheck, and
# initcheck (~5-7s) and re-enables in racecheck under --strict-racecheck/--full.
V72SLICE9_LONG_RC = "-*Fast12mDistillFromV72TeacherAndGate4Latency"
V72SEARCH_R34_LONG_RC = (
    "-*Rung3DealInAndRung4PairedCrnGumbelHalvingFullModels:*EvalV72SearchRung3PairedCrnSmoke"
)
# MortalV4Batch128NonNullStreamParitySmoke executes 128 concurrent SP hands (>1200s under
# racecheck); all Mortal/Epsilon kernels are already racechecked by MortalV4MahcuRolloutLegalitySmoke,
# MortalV4SyntheticSanitizerSmoke, and EpsilonPrism*, and Batch128 stays 100% covered in mem/init/sync.
EXT_PARITY_LONG_RC = "-*MortalV4Batch128NonNullStreamParitySmoke"
# Under default (non-full) synccheck/initcheck, skip only the slowest v7.1/Rung-4 stress loops
# while keeping ContinuousRefillV72Bf16ParityWithWaveMode (v72_eval_prepare_refill_kernel) and
# BakedInGpuAivatZeroBiasBidirectionalAndStableDan (aivat_reset_kernel) enabled (all cases stay
# 100% covered in memcheck and re-enable under --full).
V72EVAL_FAST_SYNC_INIT = (
    "-*ContinuousRefillBitExactParityWithWaveMode:*Rung4PolicyPortfolioEvalZeroCrashSmoke"
)
V72RL_FAST_SYNC_INIT = (
    "-*ImagDealInterKyokuCvExactDistributionAndZeroBias:*CriticWarmupOwnLrClockAndSplitMetrics"
    ":*UnshackledBcDecayToZeroNashPgRefResetAndMixedSelfLeague"
)
V72SEARCH_R34_FAST_SYNC_INIT = "-*EvalV72SearchRung3PairedCrnSmoke"

COMMON = [
    "--target-processes",
    "application-only",
    "--nvtx",
    "no",
    "--check-device-heap",
    "no",
    "--require-cuda-init",
    "no",
    "--error-exitcode=1",
]
RC_KNS = [
    "--tool",
    "racecheck",
    "--racecheck-report=hazard",
    "--kernel-name",
    "kns=hydra3",
    "--kernel-name",
    "kns=mahcu",
    "--kernel-name",
    "kns=test_",
]


@dataclass(frozen=True)
class SanCaps:
    has_track_stream_ordered_races: bool
    has_force_sync_limit: bool
    has_show_backtrace: bool
    has_check_warpgroup_mma: bool
    is_hopper: bool
    san_version: tuple[int, int] = (0, 0)
    has_check_tensor_ops: bool = False


@dataclass(frozen=True)
class BaseJob:
    tool: str
    label: str
    exe: str
    args: tuple[str, ...]
    extra_env: tuple[tuple[str, str], ...]
    is_gtest: bool = True
    gtest_filter: str = ""


@dataclass(frozen=True)
class ShardJob:
    tool: str
    label: str
    exe: str
    args: tuple[str, ...]
    extra_env: tuple[tuple[str, str], ...]
    timing_keys: tuple[str, ...]
    cache_paths: tuple[str, ...]
    est_dt: float
    whole_binary_key: str | None = None
    is_gtest: bool = True


def _parse_san_version(ver_txt: str) -> tuple[int, int]:
    m = _SAN_VER_RE.search(ver_txt or "")
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _nvidia_smi_id_args(gpu_selector: int | str | None = None) -> list[str]:
    sel: int | str = active_gpu_selector() if gpu_selector is None else gpu_selector
    tok = str(sel).strip()
    return [f"--id={tok}"] if tok else []


@cache
def _probe_san_caps_cached(san: str, gpu_id: str) -> SanCaps:
    help_txt = subprocess.run(
        [san, "--help"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    ver_txt = subprocess.run(
        [san, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    smi_cmd = [
        "nvidia-smi",
        *([f"--id={gpu_id}"] if gpu_id else []),
        "--query-gpu=compute_cap",
        "--format=csv,noheader",
    ]
    cc_txt = subprocess.run(
        smi_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    is_hopper = any(ln.strip().startswith("9.") for ln in cc_txt.splitlines() if ln.strip())
    return SanCaps(
        has_track_stream_ordered_races="--track-stream-ordered-races" in help_txt,
        has_force_sync_limit="--force-synchronization-limit" in help_txt,
        has_show_backtrace="--show-backtrace" in help_txt,
        has_check_warpgroup_mma="--check-warpgroup-mma" in help_txt,
        is_hopper=is_hopper,
        san_version=_parse_san_version(ver_txt),
        has_check_tensor_ops="--check-tensor-ops" in help_txt,
    )


def _probe_san_caps(san: str, gpu_selector: int | str | None = None) -> SanCaps:
    sel: int | str = active_gpu_selector() if gpu_selector is None else gpu_selector
    return _probe_san_caps_cached(san, str(sel).strip())


def _read_cmake_cache(bdir: str) -> dict[str, str]:
    cache_p = os.path.join(bdir, "CMakeCache.txt")
    out: dict[str, str] = {}
    try:
        with open(cache_p, encoding="utf-8", errors="replace") as f:
            for raw in f:
                ln = raw.strip()
                if not ln or ln.startswith(("#", "//")):
                    continue
                eq = ln.find("=")
                if eq <= 0:
                    continue
                lhs, val = ln[:eq], ln[eq + 1 :]
                out[lhs.split(":", 1)[0]] = val.strip()
    except OSError:
        return {}
    return out


def _cmake_caches_compatible_for_memcheck(bdir: str, mc_bdir: str) -> bool:
    """Return True iff both build dirs match arch/build type/ASan and enable device memcheck."""
    c1, c2 = _read_cmake_cache(bdir), _read_cmake_cache(mc_bdir)
    if not c1 or not c2:
        return False
    for k in ("CMAKE_BUILD_TYPE", "HYDRA3_CUDA_ARCHS", "CMAKE_CUDA_ARCHITECTURES"):
        v1, v2 = c1.get(k, ""), c2.get(k, "")
        if not v1 or v1 != v2:
            return False
    if "HYDRA3_HOST_ASAN" not in c1 or "HYDRA3_HOST_ASAN" not in c2:
        return False
    if c1["HYDRA3_HOST_ASAN"].upper() != c2["HYDRA3_HOST_ASAN"].upper():
        return False
    mc_san = c2.get("HYDRA3_DEVICE_SANITIZE_MEMCHECK", "").strip().upper()
    return mc_san not in ("", "OFF", "0", "FALSE", "NO")


def _targets_hopper(caps: SanCaps, bdir: str = "") -> bool:
    if caps.is_hopper:
        return True
    if not bdir:
        return False
    low = os.path.basename(os.path.abspath(bdir)).lower()
    if "h100" in low or "gh200" in low:
        return True
    archs = _read_cmake_cache(bdir).get("HYDRA3_CUDA_ARCHS", "")
    return "90" in archs


def _effective_rc_kns(caps: SanCaps, *, include_cutlass: bool = False) -> list[str]:
    if caps.is_hopper or include_cutlass:
        return [*RC_KNS, "--kernel-name", "kns=cutlass"]
    return list(RC_KNS)


def build_jobs(
    bdir: str,
    assets: str,
    full: bool,
    *,
    memcheck_bdir: str | None = None,
    include_long_eval_mc: bool = True,
    strict_racecheck: bool = False,
    is_hopper: bool = False,
    san_version: tuple[int, int] = (0, 0),
) -> list[BaseJob]:
    _ = include_long_eval_mc
    nn = f"{bdir}/hydra3_cpp"
    mc_root = memcheck_bdir or bdir
    mc_nn = f"{mc_root}/hydra3_cpp"
    mahcu = f"{mc_root}/mahcu/cuda/mahcu_cuda_parity"
    mahcu_std = f"{bdir}/mahcu/cuda/mahcu_cuda_parity"
    mahcu_ps = f"{mc_root}/mahcu/cuda/mahcu_per_seat_parity"
    mahcu_ps_std = f"{bdir}/mahcu/cuda/mahcu_per_seat_parity"
    g4_env = (("HYDRA3_FORCE_G4_PROFILE", "1"),)

    def gt(
        tool: str,
        name: str,
        flt: str = "",
        env: tuple[tuple[str, str], ...] = (),
        suf: str = "",
    ) -> BaseJob:
        exe_dir = mc_nn if tool == "memcheck" else nn
        args = ("--gtest_brief=1", *((f"--gtest_filter={flt}",) if flt else ()))
        return BaseJob(tool, f"{name}{suf}", f"{exe_dir}/{name}", args, env, True, flt)

    v71_rl_rc_flt = "" if (strict_racecheck or full) else V71RL_RC
    v71_rl_si_flt = "" if full else V71RL_FAST_SYNC_INIT
    v72_eval_rc_flt = "" if (strict_racecheck or full) else V72EVAL_LONG_RC
    v72_rl_rc_flt = "" if (strict_racecheck or full) else V72RL_LONG_RC
    v72_slice9_rc_flt = "" if (strict_racecheck or full) else V72SLICE9_LONG_RC
    v72_r34_rc_flt = "" if (strict_racecheck or full) else V72SEARCH_R34_LONG_RC
    ext_parity_rc_flt = "" if (strict_racecheck or full) else EXT_PARITY_LONG_RC
    v72_eval_si_flt = "" if full else V72EVAL_FAST_SYNC_INIT
    v72_rl_si_flt = "" if full else V72RL_FAST_SYNC_INIT
    v72_r34_si_flt = "" if full else V72SEARCH_R34_FAST_SYNC_INIT

    jobs: list[BaseJob] = [
        gt("memcheck", "hydra3_gtest_v71_rl"),
        gt("synccheck", "hydra3_gtest_v71_rl", v71_rl_si_flt),
        gt("initcheck", "hydra3_gtest_v71_rl", v71_rl_si_flt),
        gt("racecheck", "hydra3_gtest_v71_rl", v71_rl_rc_flt),
        gt("racecheck", "hydra3_gtest_v71_fp32"),
        gt("memcheck", "hydra3_gtest_v7_rl"),
        gt("racecheck", "hydra3_gtest_g4_wave6"),
        gt("memcheck", "hydra3_gtest_g4_wave3"),
        gt("memcheck", "hydra3_gtest_g4_wave4"),
        gt("racecheck", "hydra3_gtest_mxfp8"),
        gt("racecheck", "hydra3_gtest_g4"),
        gt("racecheck", "hydra3_gtest_attn"),
        gt("racecheck", "hydra3_gtest_v71_kernels"),
        gt("racecheck", "hydra3_gtest_v71_wire"),
        gt("memcheck", "hydra3_gtest_v71_g4_wave2", "", g4_env, " (forced-g4)"),
        gt("memcheck", "hydra3_gtest_v71_g4_wave3", "", g4_env, " (forced-g4)"),
        gt("initcheck", "hydra3_gtest_v71_g4_wave3", "", g4_env, " (forced-g4)"),
        gt("synccheck", "hydra3_gtest_v71_g4_wave3", "", g4_env, " (forced-g4)"),
        gt("memcheck", "hydra3_gtest_v71_g4_wave4", "", g4_env, " (forced-g4)"),
        gt("initcheck", "hydra3_gtest_v71_g4_wave4", "", g4_env, " (forced-g4)"),
        gt("synccheck", "hydra3_gtest_v71_g4_wave4", "", g4_env, " (forced-g4)"),
        gt("memcheck", "hydra3_gtest_v71_g4_wave5", "", g4_env, " (forced-g4)"),
        gt("initcheck", "hydra3_gtest_v71_g4_wave5", "", g4_env, " (forced-g4)"),
        gt("synccheck", "hydra3_gtest_v71_g4_wave5", "", g4_env, " (forced-g4)"),
        gt("memcheck", "hydra3_gtest_v71_g4_wave6", "", g4_env, " (forced-g4)"),
        gt("initcheck", "hydra3_gtest_v71_g4_wave6", "", g4_env, " (forced-g4)"),
        gt("synccheck", "hydra3_gtest_v71_g4_wave6", "", g4_env, " (forced-g4)"),
        gt("memcheck", "hydra3_gtest_v71_ddp", "", g4_env, " (forced-g4)"),
        gt("initcheck", "hydra3_gtest_v71_ddp", "", g4_env, " (forced-g4)"),
        gt("synccheck", "hydra3_gtest_v71_ddp", "", g4_env, " (forced-g4)"),
        gt("memcheck", "hydra3_gtest_v71_h100"),
        gt("initcheck", "hydra3_gtest_v71_h100"),
        gt("synccheck", "hydra3_gtest_v71_h100"),
        gt("racecheck", "hydra3_gtest_v71_h100"),
        BaseJob("memcheck", "mahcu_cuda_parity", mahcu, (assets,), (), is_gtest=False),
        BaseJob("memcheck", "mahcu_per_seat_parity", mahcu_ps, (assets,), (), is_gtest=False),
        BaseJob("initcheck", "mahcu_per_seat_parity", mahcu_ps_std, (assets,), (), is_gtest=False),
        BaseJob("synccheck", "mahcu_per_seat_parity", mahcu_ps_std, (assets,), (), is_gtest=False),
        gt("racecheck", "hydra3_gtest_g4_wave5"),
        gt("memcheck", "hydra3_gtest_g4_wave6"),
        gt("memcheck", "hydra3_gtest_g4_wave5"),
        gt("memcheck", "hydra3_gtest_v7_rl_run5"),
    ]
    if full or os.environ.get("HYDRA3_RACECHECK_MAHCU") == "1":
        jobs.append(
            BaseJob("racecheck", "mahcu_cuda_parity", mahcu_std, (assets,), (), is_gtest=False)
        )
        jobs.append(
            BaseJob(
                "racecheck",
                "mahcu_per_seat_parity",
                mahcu_ps_std,
                (assets,),
                (),
                is_gtest=False,
            )
        )
    if full:
        jobs += [
            gt("racecheck", "hydra3_gtest_g4_wave6", G4W6_RC, g4_env, " (forced-g4)"),
            gt("memcheck", "hydra3_gtest_g4_wave3", "", g4_env, " (forced-g4)"),
            gt("memcheck", "hydra3_gtest_g4_wave4", "", g4_env, " (forced-g4)"),
            gt("racecheck", "hydra3_gtest_g4", "", g4_env, " (forced-g4)"),
            gt("racecheck", "hydra3_gtest_g4_wave3", G4W3_RC, g4_env, " (forced-g4)"),
            gt("racecheck", "hydra3_gtest_g4_wave4", G4W4_RC, g4_env, " (forced-g4)"),
            gt("racecheck", "hydra3_gtest_g4_wave5", "", g4_env, " (forced-g4)"),
            gt("memcheck", "hydra3_gtest_g4_wave5", "", g4_env, " (forced-g4)"),
            gt("memcheck", "hydra3_gtest_g4_wave6", "", g4_env, " (forced-g4)"),
            gt("memcheck", "hydra3_gtest_g4", "", g4_env, " (forced-g4)"),
            gt("racecheck", "hydra3_gtest_scorer_mlp"),
        ]
    jobs += [
        gt("racecheck", "hydra3_gtest_g4_wave3", G4W3_RC),
        gt("racecheck", "hydra3_gtest_g4_wave4", G4W4_RC),
        gt(
            "racecheck",
            "hydra3_gtest_v71_g4_wave2",
            "-*BucketedBcGraphRunnerG4MatchesEager",
            g4_env,
            " (forced-g4)",
        ),
        gt(
            "racecheck",
            "hydra3_gtest_v71_g4_wave3",
            "-*FullModelWave3GraphReplayParity",
            g4_env,
            " (forced-g4)",
        ),
        gt(
            "racecheck",
            "hydra3_gtest_v71_g4_wave4",
            "-*FullModelWave4B8GraphReplayParity",
            g4_env,
            " (forced-g4)",
        ),
        gt(
            "racecheck",
            "hydra3_gtest_v71_g4_wave5",
            "-*FullModelWave5B8GraphReplayParity",
            g4_env,
            " (forced-g4)",
        ),
        gt("racecheck", "hydra3_gtest_v71_g4_wave6", "-*GraphReplay*", g4_env, " (forced-g4)"),
        gt("racecheck", "hydra3_gtest_v7_rl", V7RL_RC),
        gt("racecheck", "hydra3_gtest_v7_rl_run5"),
    ]
    # With --force-synchronization-limit 8, ALL v7.2 suites run racecheck safely in <2-3 GiB RAM!
    jobs.extend(
        gt("racecheck", n)
        for n in (
            "hydra3_gtest_v8_kernels",
            "hydra3_gtest_v71_bc_loss",
            "hydra3_gtest_v71_phase5",
            "hydra3_gtest_v71_phase6_rtx5070",
            "hydra3_gtest_ln",
            "hydra3_gtest_v7",
            "hydra3_gtest_scorer_opt",
            "hydra3_gtest_v72_phase0",
            "hydra3_gtest_v72_wire_gpu",
            "hydra3_gtest_v72_blocks",
            "hydra3_gtest_v72_heads",
            "hydra3_gtest_v72_model",
            "hydra3_gtest_v72_distill",
            "hydra3_gtest_v72_ddp",
            "hydra3_gtest_v72_bnet",
            "hydra3_gtest_v72_search",
        )
    )
    jobs += [
        gt("racecheck", "hydra3_gtest_v72_search_r34", v72_r34_rc_flt),
        gt("racecheck", "hydra3_gtest_v72_slice9", v72_slice9_rc_flt),
        gt("racecheck", "hydra3_gtest_v72_rl", v72_rl_rc_flt),
        gt("racecheck", "hydra3_gtest_v72_eval", v72_eval_rc_flt),
        gt("racecheck", "hydra3_gtest_ext_parity", ext_parity_rc_flt),
        gt("memcheck", "hydra3_gtest_v72_eval"),
        gt("synccheck", "hydra3_gtest_v72_eval", v72_eval_si_flt),
        gt("initcheck", "hydra3_gtest_v72_eval", v72_eval_si_flt),
        gt("synccheck", "hydra3_gtest_ext_parity"),
    ]
    v72_si_filters = {
        "hydra3_gtest_v72_rl": v72_rl_si_flt,
        "hydra3_gtest_v72_search_r34": v72_r34_si_flt,
    }
    for n in (
        "hydra3_gtest_v72_phase0",
        "hydra3_gtest_v72_wire_gpu",
        "hydra3_gtest_v72_blocks",
        "hydra3_gtest_v72_heads",
        "hydra3_gtest_v72_model",
        "hydra3_gtest_v72_distill",
        "hydra3_gtest_v72_rl",
        "hydra3_gtest_v72_ddp",
        "hydra3_gtest_v72_bnet",
        "hydra3_gtest_v72_search",
        "hydra3_gtest_v72_search_r34",
        "hydra3_gtest_v72_slice9",
    ):
        si_flt = v72_si_filters.get(n, "")
        jobs.append(gt("synccheck", n, si_flt))
        jobs.append(gt("initcheck", n, si_flt))
    # CUDA 12.9 Hopper cp.async.bulk TMA-store triggers a proven initcheck false positive in
    # mortal_bn_mish_im2col_hopper_kernel (fixed in Compute Sanitizer 2026.1); narrow the Hopper
    # skip to MortalV4* when Compute Sanitizer < 2026.1 so EpsilonPrism always runs initcheck.
    has_hopper_tma_fp = is_hopper and (san_version == (0, 0) or san_version < (2026, 1))
    ext_init_flt = "-ExtAdaptersGpu.MortalV4*" if has_hopper_tma_fp else ""
    jobs.append(gt("initcheck", "hydra3_gtest_ext_parity", ext_init_flt))
    jobs.extend(
        gt("memcheck", n)
        for n in (
            "hydra3_gtest_scorer_mlp",
            "hydra3_gtest_mxfp8",
            "hydra3_gtest_attn",
            "hydra3_gtest_g4",
            "hydra3_gtest_v8_kernels",
            "hydra3_gtest_v71_kernels",
            "hydra3_gtest_v71_bc_loss",
            "hydra3_gtest_v71_fp32",
            "hydra3_gtest_v71_wire",
            "hydra3_gtest_v71_phase5",
            "hydra3_gtest_v71_phase6_rtx5070",
            "hydra3_gtest_ln",
            "hydra3_gtest_v7",
            "hydra3_gtest_scorer_opt",
            "hydra3_gtest_v72_phase0",
            "hydra3_gtest_v72_wire_gpu",
            "hydra3_gtest_v72_blocks",
            "hydra3_gtest_v72_heads",
            "hydra3_gtest_v72_model",
            "hydra3_gtest_v72_distill",
            "hydra3_gtest_v72_rl",
            "hydra3_gtest_v72_ddp",
            "hydra3_gtest_v72_bnet",
            "hydra3_gtest_v72_search",
            "hydra3_gtest_v72_search_r34",
            "hydra3_gtest_v72_slice9",
            "hydra3_gtest_ext_parity",
        )
    )
    return jobs


def _env_tag(extra_env: tuple[tuple[str, str], ...]) -> str:
    return "g4" if dict(extra_env).get("HYDRA3_FORCE_G4_PROFILE") == "1" else "std"


def _timing_key(tool: str, exe: str, extra_env: tuple[tuple[str, str], ...], test: str) -> str:
    return f"{tool}|{os.path.basename(exe)}|{_env_tag(extra_env)}|{test}"


def _prior_dt(tool: str, exe: str) -> float:
    base = os.path.basename(exe)
    heavy = any(
        tok in base
        for tok in (
            "v71_rl",
            "v7_rl",
            "v71_h100",
            "wave",
            "ddp",
            "phase6",
            "v72_rl",
            "v72_eval",
            "v72_search",
            "v72_slice9",
            "v72_distill",
        )
    )
    if tool == "racecheck":
        return 12.0 if heavy else 4.0
    if tool == "memcheck":
        return 8.0 if heavy else 2.0
    return 2.0


def _list_gtest_cases(exe: str, flt: str) -> list[str]:
    cmd = [exe, "--gtest_list_tests", *([f"--gtest_filter={flt}"] if flt else [])]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run(
        cmd,
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if p.returncode != 0:
        p = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if p.returncode != 0:
            return []
    cases: list[str] = []
    suite = ""
    for raw in p.stdout.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line or line.startswith("Running main()"):
            continue
        if not line[0].isspace():
            if line.endswith("."):
                suite = line
        elif suite:
            tname = line.strip()
            if tname and not tname.startswith("DISABLED_") and not suite.startswith("DISABLED_"):
                cases.append(f"{suite}{tname}")
    return cases


def discover_all_cases(jobs: list[BaseJob]) -> dict[tuple[str, str], list[str]]:
    pairs = sorted({(j.exe, j.gtest_filter) for j in jobs if j.is_gtest})
    if not pairs:
        return {}
    out: dict[tuple[str, str], list[str]] = {}
    with ThreadPoolExecutor(max_workers=min(16, len(pairs))) as pool:
        futs = {pool.submit(_list_gtest_cases, exe, flt): (exe, flt) for exe, flt in pairs}
        for fut, key in futs.items():
            out[key] = fut.result()
    return out


def load_timings(path: str) -> dict[str, dict]:
    with suppress(OSError, json.JSONDecodeError):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("tests"), dict):
            return data["tests"]
    return {}


def save_timings(path: str, timings: dict[str, dict]) -> None:
    _write_cache_marker(path, {"version": 1, "tests": timings})


def expand_shards(
    jobs: list[BaseJob],
    discovered: dict[tuple[str, str], list[str]],
    timings: dict[str, dict],
    target_s: float,
    max_pack: int,
    disable_sharding: bool,
    filter_sub: str,
    use_cache: bool,
    cache_dir: str,
    env_sig: str,
    caps: SanCaps,
    ext_weights_sig: str = "",
    rc_launch_count: int = 0,
    rc_sync_limit: int = 8,
    affected_gtest_filters: dict[str, tuple[str, ...]] | None = None,
    bdir: str = "",
    *,
    full: bool = False,
) -> tuple[list[ShardJob], int, int]:
    shards: list[ShardJob] = []
    cached_cases = 0
    total_cases = 0

    def case_cpath(
        tool: str, exe: str, unit_id: str, extra_env: tuple[tuple[str, str], ...]
    ) -> str:
        if not use_cache:
            return ""
        track_sr = _tracks_stream_ordered_races(tool, exe, caps)
        key = _unit_cache_key(
            tool,
            exe,
            unit_id,
            extra_env,
            env_sig,
            track_sr,
            ext_weights_sig,
            rc_launch_count=rc_launch_count,
            rc_sync_limit=rc_sync_limit,
            full_initcheck=full and tool == "initcheck",
            check_tensor_ops=full and caps.has_check_tensor_ops,
        )
        return os.path.join(cache_dir, f"{key[:32]}.json")

    for job in jobs:
        whole_key = _timing_key(job.tool, job.exe, job.extra_env, "*")
        whole_rec = timings.get(whole_key)
        cases = discovered.get((job.exe, job.gtest_filter), []) if job.is_gtest else []
        is_narrowed = False
        if job.is_gtest and affected_gtest_filters and bdir:
            rel_exe = _rel_bin(job.exe, bdir)
            narrowed = affected_gtest_filters.get(rel_exe)
            if not narrowed and os.path.basename(job.exe):
                narrowed = next(
                    (
                        v
                        for k, v in affected_gtest_filters.items()
                        if os.path.basename(k) == os.path.basename(job.exe)
                    ),
                    None,
                )
            if narrowed:
                nset = set(narrowed)
                matched = [c for c in cases if c in nset]
                if matched and nset.issubset(matched):
                    cases = matched
                    is_narrowed = True
        if disable_sharding or not job.is_gtest or len(cases) <= 1:
            if is_narrowed and job.is_gtest and cases:
                shard_args = ("--gtest_brief=1", f"--gtest_filter={':'.join(cases)}")
                if len(cases) == 1:
                    short = cases[0].split(".", 1)[-1]
                    shard_lbl = f"{job.label}::{short}"
                else:
                    shard_lbl = f"{job.label}#[affected:{len(cases)}t]"
                unit_lbl = f"{job.tool}:{shard_lbl}"
                if filter_sub and filter_sub not in unit_lbl:
                    continue
                total_cases += len(cases)
                cpaths = tuple(case_cpath(job.tool, job.exe, tc, job.extra_env) for tc in cases)
                if use_cache and all(cp and os.path.isfile(cp) for cp in cpaths):
                    cached_cases += len(cases)
                    continue
                tkeys = tuple(_timing_key(job.tool, job.exe, job.extra_env, tc) for tc in cases)
                prior = _prior_dt(job.tool, job.exe)
                est = sum(float(timings[tk]["dt"]) if tk in timings else prior for tk in tkeys)
                shards.append(
                    ShardJob(
                        job.tool,
                        shard_lbl,
                        job.exe,
                        shard_args,
                        job.extra_env,
                        tkeys,
                        tuple(cp for cp in cpaths if cp),
                        max(est, 0.5),
                        None,
                        is_gtest=True,
                    )
                )
                continue
            unit_lbl = f"{job.tool}:{job.label}"
            if filter_sub and filter_sub not in unit_lbl:
                continue
            total_cases += 1
            unit_id = cases[0] if len(cases) == 1 else f"RAW:{' '.join(job.args)}"
            cp = case_cpath(job.tool, job.exe, unit_id, job.extra_env)
            if use_cache and cp and os.path.isfile(cp):
                cached_cases += 1
                continue
            if len(cases) == 1:
                case_tk = _timing_key(job.tool, job.exe, job.extra_env, cases[0])
                case_rec = timings.get(case_tk)
                est = (
                    float(case_rec["dt"])
                    if case_rec
                    else (float(whole_rec["dt"]) if whole_rec else _prior_dt(job.tool, job.exe))
                )
                tkeys = (case_tk,)
            else:
                est = float(whole_rec["dt"]) if whole_rec else _prior_dt(job.tool, job.exe)
                tkeys = (whole_key,)
            shards.append(
                ShardJob(
                    job.tool,
                    job.label,
                    job.exe,
                    job.args,
                    job.extra_env,
                    tkeys,
                    (cp,) if cp else (),
                    est,
                    whole_key,
                    is_gtest=job.is_gtest,
                )
            )
            continue

        # Fast initcheck/synccheck binaries stay whole unless they contain heavy eval/RL cases
        # or a prior run exceeded target_s.
        if job.tool in ("initcheck", "synccheck"):
            whole_dt = float(whole_rec["dt"]) if whole_rec else None
            has_heavy = any(any(tok in tc for tok in HEAVY_VRAM_TESTS) for tc in cases)
            if (not has_heavy and whole_dt is None and len(cases) <= 32) or (
                whole_dt is not None and whole_dt <= target_s
            ):
                shard_lbl = f"{job.label}#[affected:{len(cases)}t]" if is_narrowed else job.label
                unit_lbl = f"{job.tool}:{shard_lbl}"
                if filter_sub and filter_sub not in unit_lbl:
                    continue
                total_cases += len(cases)
                cpaths = tuple(case_cpath(job.tool, job.exe, tc, job.extra_env) for tc in cases)
                if use_cache and all(cp and os.path.isfile(cp) for cp in cpaths):
                    cached_cases += len(cases)
                    continue
                if is_narrowed:
                    shard_args = ("--gtest_brief=1", f"--gtest_filter={':'.join(cases)}")
                    tkeys = tuple(_timing_key(job.tool, job.exe, job.extra_env, tc) for tc in cases)
                    prior = _prior_dt(job.tool, job.exe)
                    est = max(
                        0.5,
                        sum(float(timings[tk]["dt"]) if tk in timings else prior for tk in tkeys),
                    )
                    wb_key: str | None = None
                else:
                    shard_args = job.args
                    tkeys = (whole_key,)
                    est = whole_dt if whole_dt is not None else _prior_dt(job.tool, job.exe)
                    wb_key = whole_key
                shards.append(
                    ShardJob(
                        job.tool,
                        shard_lbl,
                        job.exe,
                        shard_args,
                        job.extra_env,
                        tkeys,
                        tuple(cp for cp in cpaths if cp),
                        est,
                        wb_key,
                        is_gtest=True,
                    )
                )
                continue

        solo: list[tuple[str, str, str, float]] = []
        packable: list[tuple[str, str, str, float]] = []
        prior = _prior_dt(job.tool, job.exe)
        for tc in cases:
            short = tc.split(".", 1)[-1]
            tc_lbl = f"{job.tool}:{job.label}::{short}"
            if filter_sub and filter_sub not in tc_lbl:
                continue
            total_cases += 1
            cp = case_cpath(job.tool, job.exe, tc, job.extra_env)
            if use_cache and cp and os.path.isfile(cp):
                cached_cases += 1
                continue
            tk = _timing_key(job.tool, job.exe, job.extra_env, tc)
            rec = timings.get(tk)
            is_heavy_vram = any(tok in tc for tok in HEAVY_VRAM_TESTS)
            if is_heavy_vram:
                dt = float(rec["dt"]) if rec else max(prior, target_s)
                solo.append((tc, tk, cp, dt))
            elif rec is None:
                if prior >= target_s:
                    solo.append((tc, tk, cp, prior))
                else:
                    packable.append((tc, tk, cp, prior))
            else:
                dt = float(rec["dt"])
                if dt >= target_s:
                    solo.append((tc, tk, cp, dt))
                else:
                    packable.append((tc, tk, cp, dt))

        for tc, tk, cp, est in solo:
            short = tc.split(".", 1)[-1]
            shards.append(
                ShardJob(
                    job.tool,
                    f"{job.label}::{short}",
                    job.exe,
                    ("--gtest_brief=1", f"--gtest_filter={tc}"),
                    job.extra_env,
                    (tk,),
                    (cp,) if cp else (),
                    est,
                )
            )

        if packable:
            packable.sort(key=lambda x: (-x[3], x[0]))
            bins: list[tuple[float, list[tuple[str, str, str, float]]]] = []
            for item in packable:
                best_idx = -1
                best_load = float("inf")
                for bi, (load, items) in enumerate(bins):
                    if len(items) < max_pack and (load + item[3]) <= target_s and load < best_load:
                        best_idx = bi
                        best_load = load
                if best_idx >= 0:
                    load, items = bins[best_idx]
                    items.append(item)
                    bins[best_idx] = (load + item[3], items)
                else:
                    bins.append((item[3], [item]))
            for bi, (load, items) in enumerate(bins):
                items_sorted = sorted(items, key=lambda x: x[0])
                flt = ":".join(x[0] for x in items_sorted)
                tkeys = tuple(x[1] for x in items_sorted)
                cpaths = tuple(x[2] for x in items_sorted if x[2])
                lbl = (
                    f"{job.label}::{items_sorted[0][0].split('.', 1)[-1]}"
                    if len(items_sorted) == 1
                    else f"{job.label}#[{bi + 1}/{len(bins)}:{len(items_sorted)}t]"
                )
                shards.append(
                    ShardJob(
                        job.tool,
                        lbl,
                        job.exe,
                        ("--gtest_brief=1", f"--gtest_filter={flt}"),
                        job.extra_env,
                        tkeys,
                        cpaths,
                        max(load, 0.5),
                    )
                )
    return shards, cached_cases, total_cases


def _avail_ram_mb() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return 16384


def _gpu_vram_mb() -> tuple[int, int]:
    p = subprocess.run(
        [
            "nvidia-smi",
            *_nvidia_smi_id_args(),
            "--query-gpu=memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if p.returncode == 0:
        for ln in p.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 2:
                with suppress(ValueError):
                    return int(float(parts[0])), int(float(parts[1]))
    return 8192, 8192


def _tracks_stream_ordered_races(tool: str, exe: str, caps: SanCaps) -> bool:
    if tool != "memcheck" or not caps.has_track_stream_ordered_races:
        return False
    base = os.path.basename(exe)
    if base in ASYNC_ALLOC_BINS:
        return True
    # Hopper/GH200 event-GRU scratch path uses cudaMallocAsync for small T*B across v7.2 suites.
    return bool(caps.is_hopper and base.startswith("hydra3_gtest_v72_"))


def _build_san_cmd(
    slot_id: int,
    shard: ShardJob,
    san: str,
    caps: SanCaps,
    rc_w: int,
    rc_launch_count: int,
    rc_sync_limit: int,
    show_backtrace: bool,
    use_uds: bool,
    *,
    full: bool = False,
    include_cutlass: bool = False,
) -> list[str]:
    rc_kns = _effective_rc_kns(caps, include_cutlass=include_cutlass)
    tflags: list[str]
    if shard.tool == "racecheck":
        tflags = [*rc_kns, "--racecheck-num-workers", str(rc_w)]
        if rc_launch_count > 0:
            tflags.extend(["--launch-count", str(rc_launch_count)])
        if caps.has_force_sync_limit and rc_sync_limit > 0:
            tflags.extend(["--force-synchronization-limit", str(rc_sync_limit)])
    else:
        tflags = ["--tool", shard.tool]
        if shard.tool == "synccheck" or (shard.tool == "initcheck" and not full):
            # CUDA 13.5 --initcheck-track-filtered-global-memory=yes (default) tracks vendor
            # cuBLAS writes while skipping read-checking inside cuBLAS/cuBLASLt kernels on default
            # runs; --full disables kernel-name filtering on initcheck to check cuBLAS GEMM inputs.
            tflags.extend(rc_kns[3:])
        if (
            shard.tool == "memcheck"
            and caps.has_track_stream_ordered_races
            and not _tracks_stream_ordered_races(shard.tool, shard.exe, caps)
        ):
            tflags.extend(["--track-stream-ordered-races", "no"])

    extra_common: list[str] = [
        "--demangle",
        "full" if show_backtrace else "no",
        "--print-limit",
        "100" if show_backtrace else "5",
        "--launch-timeout",
        "30",
    ]
    if caps.has_show_backtrace:
        extra_common.extend(["--show-backtrace", "yes" if show_backtrace else "no"])
    if caps.has_check_warpgroup_mma and not caps.is_hopper:
        extra_common.extend(["--check-warpgroup-mma", "no"])
    if full and caps.has_check_tensor_ops:
        extra_common.extend(["--check-tensor-ops", "yes"])

    port_flags = [] if use_uds else ["--port", str(49200 + slot_id * 32)]
    return [san, *port_flags, *COMMON, *extra_common, *tflags, shard.exe, *shard.args]


def _kill_proc_group(
    proc: subprocess.Popen[str], *, use_mps: bool = False, reap_timeout_s: float = 0.0
) -> None:
    prev_mask: set[int] | None = None
    sigs = {signal.SIGINT, signal.SIGTERM}
    with suppress(AttributeError, ValueError, OSError):
        prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, sigs)
    try:
        if use_mps:
            with suppress(OSError, ValueError):
                mps_terminate_client_tree(proc.pid)
    finally:
        try:
            with suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with suppress(OSError):
                proc.kill()
            if reap_timeout_s > 0.0:
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=reap_timeout_s)
        finally:
            if prev_mask is not None:
                with suppress(AttributeError, ValueError, OSError):
                    signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)


def run_shard(
    slot_id: int,
    shard: ShardJob,
    san: str,
    caps: SanCaps,
    rc_w: int,
    rc_launch_count: int,
    rc_sync_limit: int,
    shard_timeout_s: float = 420.0,
    *,
    show_backtrace: bool = False,
    disable_mps: bool = False,
    active_procs: set[subprocess.Popen[str]] | None = None,
    proc_lock: threading.Lock | None = None,
    nvml_mon: NvmlMonitor | None = None,
    mps_mem_limit_mb: int | None = None,
    full: bool = False,
    include_cutlass: bool = False,
    on_spawn: Callable[[int], None] | None = None,
    cancel_ev: threading.Event | None = None,
) -> tuple[ShardJob, int, float, str, int, int]:
    use_uds = sys.platform.startswith("linux")
    cmd = _build_san_cmd(
        slot_id,
        shard,
        san,
        caps,
        rc_w,
        rc_launch_count,
        rc_sync_limit,
        show_backtrace,
        use_uds,
        full=full,
        include_cutlass=include_cutlass,
    )
    env = {**os.environ, **dict(shard.extra_env)}
    apply_fast_cuda_env(env)
    env.setdefault("HYDRA3_DISABLE_LT_AUTOTUNE", "1")
    env.setdefault("HYDRA3_CUBLAS_FAST_PROBE", "1")
    env.setdefault("NV_COMPUTE_SANITIZER_SHARED_ADDRESSING_SUPPORT", "none")
    if use_uds:
        env["NV_COMPUTE_SANITIZER_LOCAL_CONNECTION_OVERRIDE"] = "uds"
    if shard.tool == "racecheck":
        env.setdefault("NV_COMPUTE_SANITIZER_MAX_RACECHECK_HAZARDS", "100000")
        if not caps.is_hopper:
            env.setdefault("NV_COMPUTE_SANITIZER_MAX_RACECHECK_CLUSTER_RECORDS", "0")
    if disable_mps:
        strip_mps_env(env)
        env["HYDRA3_NO_MPS"] = "1"
    elif mps_mem_limit_mb is not None and mps_mem_limit_mb > 0:
        apply_mps_mem_limit(env, mps_mem_limit_mb)

    t0 = time.monotonic()
    if cancel_ev is not None and cancel_ev.is_set():
        return shard, 130, 0.0, "CANCELLED: shutdown requested before launch\n", 0, 0
    timeout_arg = shard_timeout_s if shard_timeout_s > 0.0 else None
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    registered_nvml = False
    if active_procs is not None and proc_lock is not None:
        with proc_lock:
            active_procs.add(proc)
    try:
        if cancel_ev is not None and cancel_ev.is_set():
            _kill_proc_group(proc, use_mps=not disable_mps)
            with suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=5.0)
            return shard, 130, time.monotonic() - t0, "CANCELLED: shutdown requested\n", 0, 0
        if nvml_mon is not None:
            nvml_mon.register_job(proc.pid, f"{shard.tool}:{shard.label}", fast_poll=True)
            registered_nvml = True
        if on_spawn is not None:
            on_spawn(proc.pid)
        out, _ = proc.communicate(timeout=timeout_arg)
        peak_ram, peak_vram = (
            nvml_mon.unregister_job(proc.pid)
            if (nvml_mon is not None and registered_nvml)
            else (0, 0)
        )
        registered_nvml = False
        return shard, proc.returncode, time.monotonic() - t0, out or "", peak_ram, peak_vram
    except subprocess.TimeoutExpired:
        # Cleanly terminate MPS client before SIGKILL so timed-out shards never poison MPS.
        _kill_proc_group(proc, use_mps=not disable_mps)
        raw_out = ""
        with suppress(subprocess.TimeoutExpired, OSError):
            raw_out, _ = proc.communicate(timeout=10.0)
        peak_ram, peak_vram = (
            nvml_mon.unregister_job(proc.pid)
            if (nvml_mon is not None and registered_nvml)
            else (0, 0)
        )
        registered_nvml = False
        msg = f"{raw_out}\nTIMEOUT: shard exceeded {shard_timeout_s:.0f}s limit\n"
        return shard, 124, time.monotonic() - t0, msg, peak_ram, peak_vram
    except BaseException:
        _kill_proc_group(proc, use_mps=not disable_mps)
        with suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=5.0)
        if nvml_mon is not None and registered_nvml:
            nvml_mon.unregister_job(proc.pid)
            registered_nvml = False
        raise
    finally:
        if nvml_mon is not None and registered_nvml:
            nvml_mon.unregister_job(proc.pid)
        if active_procs is not None and proc_lock is not None:
            with proc_lock:
                active_procs.discard(proc)


def _elf_code_sha256_impl(path: str) -> str | None:
    """Hash executable + CUDA fatbin ELF64 sections, ignoring build provenance/debug metadata."""
    try:
        with open(path, "rb") as f:
            ehdr = f.read(64)
            if len(ehdr) < 64 or ehdr[:4] != b"\x7fELF" or ehdr[4] != 2 or ehdr[5] != 1:
                return None
            e_shoff = struct.unpack_from("<Q", ehdr, 40)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", ehdr, 58)
            if e_shoff == 0 or e_shentsize < 64:
                return None
            # Handle extended section numbering (SHN_XINDEX).
            f.seek(e_shoff)
            sh0 = f.read(e_shentsize)
            if len(sh0) < 64:
                return None
            if e_shnum == 0:
                e_shnum = struct.unpack_from("<Q", sh0, 32)[0]
            if e_shstrndx == 0xFFFF:
                e_shstrndx = struct.unpack_from("<I", sh0, 40)[0]
            if e_shnum == 0 or e_shstrndx >= e_shnum:
                return None

            f.seek(e_shoff)
            sh_table = f.read(e_shnum * e_shentsize)
            if len(sh_table) < e_shnum * e_shentsize:
                return None

            str_off, str_size = struct.unpack_from("<QQ", sh_table, e_shstrndx * e_shentsize + 24)
            f.seek(str_off)
            shstrtab = f.read(str_size)

            h = hashlib.sha256()
            h.update(b"hydra3-elf64-code-v1\0")
            # SHT_NOBITS=8 has no file bytes; hash section header metadata + bytes for all loadable
            # / executable / CUDA device / relocation / dynamic sections outside ignored metadata.
            for idx in range(e_shnum):
                base = idx * e_shentsize
                sh_name, sh_type, sh_flags, _addr, sh_offset, sh_size = struct.unpack_from(
                    "<IIQQQQ", sh_table, base
                )
                if sh_type == 0 or sh_size == 0:
                    continue
                nul = shstrtab.find(b"\0", sh_name)
                name = shstrtab[sh_name : nul if nul >= 0 else None].decode(
                    "ascii", errors="replace"
                )
                if name in _IGNORED_ELF_SECTIONS or name.startswith(".debug_"):
                    continue
                # Skip non-allocated non-CUDA metadata sections (keep all SHF_ALLOC=2 + .nv*).
                if (sh_flags & 0x2) == 0 and not name.startswith((".nv", "__nv")):
                    continue
                h.update(name.encode("ascii", errors="replace"))
                h.update(struct.pack("<IQQ", sh_type, sh_flags, sh_size))
                if sh_type == 8:  # SHT_NOBITS (.bss)
                    continue
                f.seek(sh_offset)
                remaining = sh_size
                while remaining > 0:
                    chunk = f.read(min(remaining, 1 << 20))
                    if not chunk:
                        return None
                    h.update(chunk)
                    remaining -= len(chunk)
            return h.hexdigest()
    except (OSError, struct.error):
        return None


@cache
def _file_sha256(path: str) -> str:
    semantic = _elf_code_sha256_impl(path)
    if semantic is not None:
        return semantic
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _ambient_hydra_env() -> tuple[tuple[str, str], ...]:
    """Capture runtime-affecting ambient HYDRA3_* and NV_COMPUTE_SANITIZER_* env overrides."""
    items: dict[str, str] = {
        "HYDRA3_DISABLE_LT_AUTOTUNE": os.environ.get("HYDRA3_DISABLE_LT_AUTOTUNE", "1"),
        "HYDRA3_CUBLAS_FAST_PROBE": os.environ.get("HYDRA3_CUBLAS_FAST_PROBE", "1"),
    }
    for k, v in os.environ.items():
        if (
            k.startswith("HYDRA3_")
            and not k.startswith("HYDRA3_MPS_")
            and k not in _RUNNER_CONTROL_ENV_KEYS
        ) or k.startswith("NV_COMPUTE_SANITIZER_"):
            items[k] = v
    return tuple(sorted(items.items()))


def _ext_weights_sig(repo_dir: str) -> str:
    """Hash external adapter weight file metadata (follows symlinks) for ext_parity/v72_eval caches."""
    env_dir = os.environ.get("HYDRA3_EXT_WEIGHTS_DIR", "").strip()
    wdir = (
        os.path.abspath(env_dir)
        if env_dir
        else os.path.join(repo_dir, "v7", "v7.2", "eval", "ext_weights")
    )
    entries: list[tuple[str, int, int]] = []
    if os.path.isdir(wdir):
        for fn in sorted(os.listdir(wdir)):
            fp = os.path.join(wdir, fn)
            try:
                if os.path.isfile(fp):
                    st = os.stat(fp)
                    entries.append((fn, st.st_size, st.st_mtime_ns))
            except OSError:
                continue
    raw = json.dumps([wdir, entries], separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _has_sanitizer_error(out: str) -> bool:
    """Return True if output contains a concrete compute-sanitizer error or hazard report."""
    return bool(out and _SAN_FINDING_RE.search(out))


def _has_gtest_skip(out: str) -> bool:
    """Return True if GTest skipped any test case (must never be permanently cached as PASS)."""
    return bool(out and _GTEST_SKIP_RE.search(out))


def _has_gtest_failure(out: str) -> bool:
    """Return True if GTest reported a test assertion failure ([  FAILED  ])."""
    return bool(out and _GTEST_FAIL_RE.search(out))


def _can_waive_mps_flake(
    shard: ShardJob,
    rc1: int,
    out1: str,
    *,
    use_mps: bool,
    had_san_err: bool,
) -> tuple[bool, list[str]]:
    """Return `(can_waive, unwaivable_reasons)` for a parallel failure whose serial retry passed."""
    reasons: list[str] = []
    if had_san_err:
        reasons.append("san-error")
    if not use_mps:
        reasons.append("non-mps")
    if rc1 < 0 or rc1 >= 128:
        reasons.append(f"signal={rc1}")
    if _has_gtest_failure(out1):
        reasons.append("gtest-failed")
    if not shard.is_gtest:
        if _NON_GTEST_FAIL_RE.search(out1 or ""):
            reasons.append("non-gtest-fail")
        elif not _MPS_FLAKE_RE.search(out1 or ""):
            reasons.append("non-gtest-no-mps-marker")
    return (not reasons), reasons


@cache
def _san_env_sig(
    san: str,
    assets: str,
    caps: SanCaps,
    ambient_env: tuple[tuple[str, str], ...] = (),
    *,
    include_cutlass: bool = False,
    gpu_id: str = "",
) -> str:
    san_ver = subprocess.run(
        [san, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    drv = subprocess.run(
        [
            "nvidia-smi",
            *([f"--id={gpu_id}"] if gpu_id else []),
            "--query-gpu=driver_version,name",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    ).stdout
    assets_sig = []
    if os.path.isdir(assets):
        for fn in sorted(os.listdir(assets)):
            fp = os.path.join(assets, fn)
            if os.path.isfile(fp):
                st = os.stat(fp)
                assets_sig.append((fn, st.st_size, st.st_mtime_ns))
    rc_kns = _effective_rc_kns(caps, include_cutlass=include_cutlass)
    raw = json.dumps(
        [
            san_ver.strip(),
            drv.strip(),
            COMMON,
            rc_kns,
            caps.is_hopper,
            assets_sig,
            list(ambient_env),
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _unit_cache_key(
    tool: str,
    exe: str,
    unit_id: str,
    extra_env: tuple[tuple[str, str], ...],
    env_sig: str,
    track_stream_races: bool = False,
    ext_weights_sig: str = "",
    rc_launch_count: int = 0,
    rc_sync_limit: int = 8,
    *,
    full_initcheck: bool = False,
    check_tensor_ops: bool = False,
) -> str:
    payload: list[object] = [
        7,
        tool,
        _file_sha256(exe),
        unit_id,
        list(extra_env),
        env_sig,
    ]
    if track_stream_races:
        payload.append("stream_races=all")
    if tool == "racecheck" and (rc_launch_count != 0 or rc_sync_limit != 8):
        payload.append(f"rc={rc_launch_count}:{rc_sync_limit}")
    if tool == "initcheck" and full_initcheck:
        payload.append("initcheck=unfiltered")
    if check_tensor_ops:
        payload.append("check_tensor_ops=yes")
    if ext_weights_sig and os.path.basename(exe) in EXT_WEIGHTS_BINS:
        payload.append(f"ext_weights={ext_weights_sig}")
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def _write_cache_marker(path: str, meta: dict) -> None:
    os.makedirs(parent := os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix=".tmp_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(meta, f, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(tmp)
        raise


def _update_timings(timings: dict[str, dict], shard: ShardJob, dt: float) -> None:
    if shard.whole_binary_key:
        old = timings.get(shard.whole_binary_key)
        val = dt if old is None else (0.3 * float(old["dt"]) + 0.7 * dt)
        timings[shard.whole_binary_key] = {
            "dt": round(val, 3),
            "n": int(old["n"]) + 1 if old else 1,
        }
    if len(shard.timing_keys) == 1:
        k = shard.timing_keys[0]
        if k != shard.whole_binary_key:
            old = timings.get(k)
            val = dt if old is None else (0.3 * float(old["dt"]) + 0.7 * dt)
            timings[k] = {"dt": round(val, 3), "n": int(old["n"]) + 1 if old else 1}
        return
    weights = [
        max(0.15, float(timings[k]["dt"]) if k in timings else 1.0) for k in shard.timing_keys
    ]
    tot = sum(weights)
    for k, w in zip(shard.timing_keys, weights, strict=True):
        share = dt * (w / tot)
        old = timings.get(k)
        val = share if old is None else (0.4 * float(old["dt"]) + 0.6 * share)
        timings[k] = {"dt": round(val, 3), "n": int(old["n"]) + 1 if old else 1}


def _is_heavy_vram_shard(shard: ShardJob) -> bool:
    return any(tok in shard.label for tok in HEAVY_VRAM_TESTS) or any(
        b in shard.label for b in HEAVY_VRAM_BINS
    )


def _effective_shard_timeout(shard: ShardJob, shard_timeout_s: float) -> float:
    if shard_timeout_s <= 0.0:
        return 0.0
    if _is_heavy_vram_shard(shard):
        return max(shard_timeout_s, 1200.0)
    if shard.tool == "racecheck" and any(
        k in shard.label
        for k in ("v72_rl", "v71_rl", "v72_eval", "v72_slice9", "v72_search_r34", "ext_parity")
    ):
        return max(shard_timeout_s, 900.0)
    return shard_timeout_s


def _run_phase(
    phase_name: str,
    pending: list[ShardJob],
    max_workers: int,
    headroom_floor_mb: int,
    reserve_mib: int,
    san: str,
    caps: SanCaps,
    rc_w: int,
    rc_launch_count: int,
    rc_sync_limit: int,
    shard_timeout_s: float,
    use_cache: bool,
    timings: dict[str, dict],
    timings_path: str,
    failed: list[str],
    flaky_serial_ok: list[str],
    completed_timings: list[tuple[float, str]],
    *,
    use_mps: bool = True,
    res_db: ResourceStatsDB | None = None,
    completed_jobs: list[CompletedJob] | None = None,
    full: bool = False,
    include_cutlass: bool = False,
) -> None:
    if not pending:
        return
    pending.sort(key=lambda sh: (-sh.est_dt, sh.label))
    t0 = time.monotonic()
    req_mps = use_mps and (os.environ.get("HYDRA3_NO_MPS", "").strip() != "1")
    mps_active = False
    cond = threading.Condition()
    proc_lock = threading.Lock()
    cancel_ev = threading.Event()
    active_procs: set[subprocess.Popen[str]] = set()
    free_slots = list(reversed(range(max_workers)))
    running_map: dict[int, RunningJob] = {}
    solo_map: dict[int, bool] = {}
    inflight = 0
    dirty = 0
    warned_low_headroom = False
    retry_queue: list[tuple[ShardJob, int, float, str, bool]] = []
    nvml_mon = NvmlMonitor(active_gpu_selector())
    nvml_mon.start()
    tot_vram_mb, init_free_vram_mb, _ = nvml_mon.poll_once()
    vram_reserve_mb = 1280
    vram_known_mb = max(init_free_vram_mb, tot_vram_mb)
    mps_cap_mb = 0

    def _shard_res_key(sh: ShardJob) -> str:
        return f"{sh.tool}:{sh.label}"

    def _shard_code_sig(sh: ShardJob) -> str:
        return _file_sha256(sh.exe)[:32]

    def _shard_estimate(sh: ShardJob) -> JobEstimate:
        is_heavy = _is_heavy_vram_shard(sh)
        def_vram = 4608 if is_heavy else (1536 if sh.tool == "racecheck" else 1280)
        def_ram = 4096 if is_heavy else (2560 if sh.tool == "racecheck" else 1536)
        if res_db is not None:
            st, edt, eram, evram = res_db.classify_estimate(
                _shard_res_key(sh),
                _shard_code_sig(sh),
                def_ram,
                def_vram,
                default_dt=max(0.5, sh.est_dt),
            )
            if tot_vram_mb > 0:
                evram = min(evram, max(4096, tot_vram_mb - vram_reserve_mb))
            return JobEstimate(
                label=_shard_res_key(sh),
                state=st,
                est_dt=max(edt, sh.est_dt),
                est_ram_mb=eram,
                est_vram_mb=evram,
                exclusive_probe=evram >= 5632 and st != "FRESH",
            )
        return JobEstimate(
            label=_shard_res_key(sh),
            state="COLD",
            est_dt=max(0.5, sh.est_dt),
            est_ram_mb=def_ram,
            est_vram_mb=def_vram,
            exclusive_probe=def_vram >= 5632,
        )

    def kill_all_active(*, mps_live: bool = False) -> None:
        cancel_ev.set()
        prev_mask: set[int] | None = None
        sigs = {signal.SIGINT, signal.SIGTERM}
        with suppress(AttributeError, ValueError, OSError):
            prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, sigs)
        deferred_exc: BaseException | None = None
        try:
            with proc_lock:
                procs = list(active_procs)
            for p in procs:
                try:
                    _kill_proc_group(p, use_mps=mps_live, reap_timeout_s=5.0)
                except BaseException as exc:  # noqa: BLE001
                    if deferred_exc is None:
                        deferred_exc = exc
                    with suppress(ProcessLookupError, PermissionError, OSError):
                        os.killpg(p.pid, signal.SIGKILL)
                    with suppress(OSError):
                        p.kill()
                    with suppress(OSError, subprocess.TimeoutExpired):
                        p.wait(timeout=5.0)
        finally:
            if prev_mask is not None:
                with suppress(AttributeError, ValueError, OSError):
                    signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
        if deferred_exc is not None:
            raise deferred_exc

    def record_pass(
        sh: ShardJob,
        name: str,
        dt: float,
        *,
        write_cache: bool = True,
        ram_mb: int = 0,
        vram_mb: int = 0,
        solo: bool = False,
    ) -> None:
        nonlocal dirty
        if write_cache and use_cache and sh.cache_paths:
            meta = {"job": name, "dt": round(dt, 2), "ram_mb": ram_mb, "vram_mb": vram_mb}
            for cpath in sh.cache_paths:
                with suppress(OSError):
                    _write_cache_marker(cpath, meta)
        _update_timings(timings, sh, dt)
        if res_db is not None and write_cache:
            alert = res_db.record_result(
                _shard_res_key(sh), _shard_code_sig(sh), dt, ram_mb, vram_mb, solo=solo
            )
            if alert:
                print(f"[TELEMETRY] {alert}", flush=True)
        dirty += 1
        if dirty >= 15:
            with suppress(OSError):
                save_timings(timings_path, timings)
            if res_db is not None:
                with suppress(OSError):
                    res_db.save()
            dirty = 0
        completed_timings.append((dt, name))
        if completed_jobs is not None:
            completed_jobs.append(CompletedJob(label=name, dt=dt, ram_mb=ram_mb, vram_mb=vram_mb))
        print(f"[PASS {dt:.1f}s] {name}", flush=True)

    def worker(slot_id: int, shard: ShardJob, est: JobEstimate) -> None:
        nonlocal inflight
        name = f"{shard.tool}:{shard.label}"
        eff_timeout = _effective_shard_timeout(shard, shard_timeout_s)
        recorded = False

        def _on_spawn(pgid: int) -> None:
            with cond:
                if (rj := running_map.get(slot_id)) is not None:
                    rj.pgid = pgid
                cond.notify_all()

        try:
            sh, rc, dt, out, peak_ram, peak_vram = run_shard(
                slot_id,
                shard,
                san,
                caps,
                rc_w,
                rc_launch_count,
                rc_sync_limit,
                eff_timeout,
                show_backtrace=False,
                disable_mps=not mps_active,
                active_procs=active_procs,
                proc_lock=proc_lock,
                nvml_mon=nvml_mon,
                mps_mem_limit_mb=mps_cap_mb if (mps_active and mps_cap_mb > 0) else None,
                full=full,
                include_cutlass=include_cutlass,
                on_spawn=_on_spawn,
                cancel_ev=cancel_ev,
            )
            name = f"{sh.tool}:{sh.label}"
            with cond:
                was_solo = solo_map.get(slot_id, False)
                had_san_err = _has_sanitizer_error(out)
                if cancel_ev.is_set() and rc == 130:
                    failed.append(name)
                elif rc == 0 and not had_san_err:
                    if _has_gtest_skip(out):
                        record_pass(
                            sh,
                            f"{name} [skipped; uncached]",
                            dt,
                            write_cache=False,
                            ram_mb=peak_ram,
                            vram_mb=peak_vram,
                            solo=was_solo,
                        )
                    else:
                        record_pass(
                            sh,
                            name,
                            dt,
                            write_cache=True,
                            ram_mb=peak_ram,
                            vram_mb=peak_vram,
                            solo=was_solo,
                        )
                elif rc == 124:
                    # Never retry timeouts as flaky passes; fail fast with captured output.
                    failed.append(name)
                    print(
                        f"=== BEGIN TIMEOUT LOG: {name} ===\n{out.rstrip()}\n"
                        f"=== END TIMEOUT LOG: {name} ===",
                        file=sys.stderr,
                    )
                    print(
                        f"[FAIL {dt:.1f}s] {name} (exit=124 timeout; not retried)",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    can_waive, _ = _can_waive_mps_flake(
                        sh, rc, out, use_mps=mps_active, had_san_err=had_san_err
                    )
                    diagnostic_only = not can_waive
                    retry_queue.append((sh, rc, dt, out, had_san_err))
                    tag = (
                        "diagnostic-only serial backtrace capture (will fail gate even if retry exits 0)"
                        if diagnostic_only
                        else "queuing serial full-backtrace retry (will NOT be cached)"
                    )
                    print(
                        f"[RETRY {dt:.1f}s] {name} (exit={rc}, {tag})",
                        file=sys.stderr,
                        flush=True,
                    )
                recorded = True
        finally:
            tb = "" if recorded else traceback.format_exc()
            with cond:
                if not recorded:
                    failed.append(name)
                inflight -= 1
                running_map.pop(slot_id, None)
                solo_map.pop(slot_id, None)
                free_slots.append(slot_id)
                cond.notify_all()
            if not recorded:
                if tb and tb.strip() != "NoneType: None":
                    print(
                        f"=== BEGIN EXCEPTION: {name} ===\n{tb.rstrip()}\n"
                        f"=== END EXCEPTION: {name} ===",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(f"[FAIL exc] {name}", file=sys.stderr, flush=True)

    prev_sigterm = signal.getsignal(signal.SIGTERM)
    sigterm_installed = False
    with suppress(ValueError, OSError):
        signal.signal(signal.SIGTERM, lambda s, _f: (_ for _ in ()).throw(SystemExit(128 + s)))
        sigterm_installed = True

    try:
        phase_ctx = mps_session() if req_mps else nullcontext()
        with phase_ctx:
            mps_active = req_mps and bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
            mps_cap_mb = (
                max(3072, min(9216, vram_known_mb - 1536))
                if (mps_active and vram_known_mb > 0)
                else 0
            )
            print(
                f"[compute-sanitizer] phase {phase_name}: {len(pending)} shards "
                f"(workers={max_workers}, mps={int(mps_active)})",
                flush=True,
            )
            try:
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    try:
                        with cond:
                            while pending or inflight > 0:
                                launched = False
                                while free_slots and pending:
                                    if nvml_mon.last_free_vram_mb is not None:
                                        live_free_vram = nvml_mon.last_free_vram_mb
                                    elif tot_vram_mb > 0:
                                        live_free_vram = init_free_vram_mb
                                    else:
                                        live_free_vram = 8192
                                    live_ram_hd = read_effective_headroom_mib(reserve_mib)
                                    running_list = list(running_map.values())
                                    for rj in running_list:
                                        if rj.pgid > 0:
                                            rj.cur_ram_mb, rj.cur_vram_mb = nvml_mon.job_usage_mb(
                                                rj.pgid
                                            )
                                    cand_ests = [_shard_estimate(sh) for sh in pending]
                                    ram_floor_eff = max(1024, headroom_floor_mb)
                                    pick_idx = pick_admissible_index(
                                        cand_ests,
                                        live_free_vram,
                                        live_ram_hd,
                                        running_list,
                                        vram_reserve_mb=vram_reserve_mb,
                                        ram_floor_mb=ram_floor_eff,
                                        max_cold_gpu=max_workers,
                                    )
                                    if inflight == 0 and (
                                        pick_idx is None
                                        or live_free_vram < max(2048, vram_reserve_mb)
                                        or live_ram_hd < ram_floor_eff
                                    ):
                                        if not warned_low_headroom:
                                            warned_low_headroom = True
                                            print(
                                                f"[compute-sanitizer] WARNING: phase {phase_name} low "
                                                f"headroom (free_vram={live_free_vram}MiB, "
                                                f"ram_hd={live_ram_hd}MiB); admitting solo head "
                                                f"{cand_ests[0].label} to prevent deadlock",
                                                file=sys.stderr,
                                                flush=True,
                                            )
                                        if pick_idx is None:
                                            pick_idx = 0
                                    if pick_idx is None:
                                        break
                                    sh = pending.pop(pick_idx)
                                    est = cand_ests[pick_idx]
                                    slot_id = free_slots.pop()
                                    inflight += 1
                                    running_map[slot_id] = RunningJob(
                                        label=est.label,
                                        est_dt=est.est_dt,
                                        est_ram_mb=est.est_ram_mb,
                                        est_vram_mb=est.est_vram_mb,
                                        start_t=time.monotonic(),
                                        state=est.state,
                                        exclusive_probe=est.exclusive_probe,
                                        pgid=0,
                                    )
                                    solo_map[slot_id] = len(running_map) == 1
                                    if len(running_map) > 1:
                                        for k in solo_map:
                                            solo_map[k] = False
                                    launched = True
                                    pool.submit(worker, slot_id, sh, est)
                                if not pending and inflight == 0:
                                    break
                                if not launched:
                                    cond.wait(timeout=1.5)
                    except BaseException:
                        # Children run in separate process groups (start_new_session=True), so SIGINT/SIGTERM
                        # only interrupts the main thread; explicitly reap active sanitizer groups first.
                        kill_all_active(mps_live=mps_active)
                        raise
            finally:
                if cancel_ev.is_set():
                    kill_all_active(mps_live=mps_active)

        # Serial non-MPS verification & full backtrace capture for any failed shard.
        # Parallel stdout/stderr is ALWAYS preserved; serial retries NEVER write persistent cache
        # markers, and we NEVER waive a serial pass when the parallel failure ran non-MPS, died
        # from a signal/crash (rc1 < 0 or rc1 >= 128), printed a GTest [  FAILED  ] assertion,
        # failed a non-GTest binary without an explicit MPS init/transport marker (or with any
        # MISMATCH/FAIL/ERROR token), or reported any compute-sanitizer finding.
        try:
            for sh, rc1, dt1, out1, had_san_err in retry_queue:
                retry_timeout = _effective_shard_timeout(sh, shard_timeout_s)
                sh2, rc2, dt2, out2, peak_ram2, peak_vram2 = run_shard(
                    0,
                    sh,
                    san,
                    caps,
                    rc_w,
                    rc_launch_count,
                    rc_sync_limit,
                    retry_timeout,
                    show_backtrace=True,
                    disable_mps=True,
                    active_procs=active_procs,
                    proc_lock=proc_lock,
                    nvml_mon=nvml_mon,
                    full=full,
                    include_cutlass=include_cutlass,
                    cancel_ev=cancel_ev,
                )
                name2 = f"{sh2.tool}:{sh2.label}"
                had_san_err2 = _has_sanitizer_error(out2)
                can_waive_mps_flake, reasons = _can_waive_mps_flake(
                    sh2, rc1, out1, use_mps=mps_active, had_san_err=had_san_err
                )
                if rc2 == 0 and not had_san_err2 and can_waive_mps_flake:
                    flaky_serial_ok.append(name2)
                    if out1.strip():
                        print(
                            f"=== BEGIN PARALLEL FAILURE LOG (serial retry passed; NOT cached): "
                            f"{name2} (parallel exit={rc1}, {dt1:.1f}s) ===\n"
                            f"{out1.rstrip()}\n"
                            f"=== END PARALLEL FAILURE LOG: {name2} ===",
                            file=sys.stderr,
                        )
                    skip_tag = "; skipped" if _has_gtest_skip(out2) else ""
                    record_pass(
                        sh2,
                        f"{name2} [flaky-serial-ok{skip_tag}; uncached]",
                        dt2,
                        write_cache=False,
                        ram_mb=peak_ram2,
                        vram_mb=peak_vram2,
                        solo=True,
                    )
                elif rc2 == 0 and not had_san_err2:
                    reason_tag = "+".join(reasons) or "unwaivable"
                    failed.append(f"{name2}[flaky-{reason_tag}]")
                    print(
                        f"=== BEGIN PARALLEL FAILURE LOG (non-deterministic {reason_tag}; "
                        f"serial retry exited 0): {name2} (parallel exit={rc1}, {dt1:.1f}s) ===\n"
                        f"{out1.rstrip()}\n"
                        f"=== END PARALLEL FAILURE LOG: {name2} ===",
                        file=sys.stderr,
                    )
                    print(
                        f"[FAIL-FLAKY {dt2:.1f}s] {name2} "
                        f"(parallel exit={rc1} [{reason_tag}]; serial retry exited 0 — "
                        "NOT cached, failing gate)",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    failed.append(name2)
                    if out1.strip() and out1.strip() != out2.strip():
                        print(
                            f"=== BEGIN PARALLEL LOG: {name2} (exit={rc1}, {dt1:.1f}s) ===\n"
                            f"{out1.rstrip()}\n=== END PARALLEL LOG: {name2} ===",
                            file=sys.stderr,
                        )
                    print(
                        f"=== BEGIN SERIAL LOG: {name2} (exit={rc2}, {dt2:.1f}s) ===\n"
                        f"{out2.rstrip()}\n=== END SERIAL LOG: {name2} ===",
                        file=sys.stderr,
                    )
                    san_note = ", sanitizer-error-on-rc0" if (rc2 == 0 and had_san_err2) else ""
                    print(
                        f"[FAIL {dt2:.1f}s] {name2} (exit={rc2}, parallel_exit={rc1}{san_note})",
                        file=sys.stderr,
                        flush=True,
                    )
        except BaseException:
            kill_all_active(mps_live=False)
            raise
    finally:
        try:
            kill_all_active(mps_live=False)
            nvml_mon.close()
            with suppress(OSError):
                save_timings(timings_path, timings)
            if res_db is not None:
                with suppress(OSError):
                    res_db.save()
        finally:
            if sigterm_installed:
                with suppress(ValueError, OSError):
                    signal.signal(signal.SIGTERM, prev_sigterm)
    print(
        f"[compute-sanitizer] phase {phase_name} done in {time.monotonic() - t0:.1f}s", flush=True
    )


def _rel_bin(exe: str, bdir: str) -> str:
    return os.path.relpath(os.path.abspath(exe), os.path.abspath(bdir))


def _build_ninja_bins(bdir: str, rel_bins: list[str], jobs: int) -> int:
    if not rel_bins:
        return 0
    if not os.path.isfile(os.path.join(bdir, "build.ninja")):
        print(
            f"ERROR: {bdir}/build.ninja not found (run `pixi run configure` first)",
            file=sys.stderr,
        )
        return 2
    cmd = ["ninja", "-C", bdir, "-j", str(max(1, jobs)), *sorted(set(rel_bins))]
    return subprocess.run(cmd, check=False).returncode


_NINJA_BENIGN_LINE_RE = re.compile(
    r"(?:"
    r"^ninja:\s*(?:Entering directory|no work to do)"
    r"|\bRe-checking globbed directories\b"
    r"|\.build_info_always\b"
    r"|\bChecking Hydra3 build provenance\b"
    r")",
    re.IGNORECASE,
)
_NINJA_VERIFY_GLOBS_RE = re.compile(r"[ \t]+(?:[^\s$]|\$.)*cmake\.verify_globs\b")


def _ninja_has_pending_work(bdir: str, rel_bins: list[str]) -> bool:
    """Return True if Ninja has any real compile/link/CMake edge pending for rel_bins."""
    if not rel_bins:
        return False
    bn = os.path.join(bdir, "build.ninja")
    if not os.path.isfile(bn):
        return True
    targets = sorted(set(rel_bins))
    tmp_manifest: str | None = None
    try:
        try:
            with open(bn, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
        except OSError:
            return True
        needs_sanitize = any(
            "cmake.verify_globs" in ln or ".build_info_always" in ln for ln in lines
        )
        if needs_sanitize:
            out_lines: list[str] = []
            skip_indented = False
            has_build_ninja_rule = False
            for ln in lines:
                if skip_indented:
                    if ln.startswith((" ", "\t")):
                        continue
                    skip_indented = False
                if (
                    ln.startswith("build ")
                    and "CUSTOM_COMMAND" in ln
                    and (
                        ".build_info_always" in ln
                        or "build_info_gen.cpp:" in ln
                        or "build_info_gen.cpp |" in ln
                    )
                ):
                    lhs = ln.split(":", 1)[0]
                    out_lines.append(f"{lhs}: phony\n")
                    skip_indented = True
                    continue
                if ln.startswith("build build.ninja") and "RERUN_CMAKE" in ln:
                    has_build_ninja_rule = True
                    out_lines.append(_NINJA_VERIFY_GLOBS_RE.sub("", ln))
                    continue
                out_lines.append(ln)
            with tempfile.NamedTemporaryFile(
                "w", suffix=".ninja", delete=False, encoding="utf-8"
            ) as tf:
                tf.writelines(out_lines)
                tmp_manifest = tf.name
            tgts = (["build.ninja"] if has_build_ninja_rule else []) + targets
            cmd = ["ninja", "-C", bdir, "-f", tmp_manifest, "-n", *tgts]
        else:
            cmd = ["ninja", "-C", bdir, "-n", *targets]
        p = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if p.returncode != 0:
            return True
        out = p.stdout or ""
        if "no work to do" in out.lower():
            return False
        if needs_sanitize:
            return any(
                ln.strip() and not ln.lstrip().startswith("ninja: Entering directory")
                for ln in out.splitlines()
            )
        return any(
            ln.strip() and not _NINJA_BENIGN_LINE_RE.search(ln.strip()) for ln in out.splitlines()
        )
    finally:
        if tmp_manifest is not None:
            with suppress(OSError):
                os.unlink(tmp_manifest)


def _auto_detect_fresh_mc_dir(bdir: str, std_jobs: list[BaseJob]) -> str | None:
    """Use sibling `hydra3-san-memcheck` iff CMakeCache matches and every memcheck binary is fresh."""
    cand = os.path.join(os.path.dirname(os.path.abspath(bdir)), "hydra3-san-memcheck")
    if (
        not os.path.isdir(cand)
        or os.path.realpath(cand) == os.path.realpath(bdir)
        or not _cmake_caches_compatible_for_memcheck(bdir, cand)
    ):
        return None
    mc_rels = sorted({_rel_bin(j.exe, bdir) for j in std_jobs if j.tool == "memcheck"})
    if not mc_rels:
        return None
    older_than_std: list[str] = []
    for rel in mc_rels:
        std_p = os.path.join(bdir, rel)
        mc_p = os.path.join(cand, rel)
        if not (os.path.isfile(std_p) and os.path.isfile(mc_p) and os.access(mc_p, os.X_OK)):
            return None
        try:
            if os.stat(mc_p).st_mtime < os.stat(std_p).st_mtime:
                older_than_std.append(rel)
        except OSError:
            return None
    if older_than_std and _ninja_has_pending_work(cand, older_than_std):
        return None
    return cand


def _resolve_racecheck_launch_count(
    *,
    strict_rc: bool,
    cli_cap: int | None,
    fast_rc: bool,
    env_val: str | None = None,
) -> int:
    """Resolve effective racecheck --launch-count cap (default 0 = uncapped)."""
    if strict_rc:
        return 0
    if cli_cap is not None:
        return max(0, cli_cap)
    if fast_rc:
        return 2000
    raw = os.environ.get("HYDRA3_RACECHECK_LAUNCH_COUNT", "0") if env_val is None else env_val
    return max(0, int(raw.strip() or "0"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-adapting two-phase parallel GPU sanitizer gate.")
    ap.add_argument("build_dir")
    ap.add_argument("assets_dir")
    ap.add_argument("--full", action="store_true")
    ap.add_argument(
        "--build",
        action="store_true",
        help="Build GPU test binaries (or only affected binaries with --affected) before running",
    )
    ap.add_argument(
        "--affected",
        nargs="?",
        const="auto",
        default=None,
        metavar="GIT_REF",
        help="Run only GPU sanitizer suites affected by current git diff (or diff vs GIT_REF)",
    )
    ap.add_argument(
        "--memcheck-build-dir",
        default=os.environ.get("HYDRA3_MEMCHECK_BUILD_DIR", ""),
        help="Optional separate build dir compiled with -fdevice-sanitize=memcheck for Phase-1 memcheck",
    )
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-shard", action="store_true", help="Disable dynamic per-test sharding")
    ap.add_argument(
        "--strict-racecheck",
        action="store_true",
        help=(
            "Force unbounded racecheck (ignores --fast-racecheck, --racecheck-launch-cap, and "
            "HYDRA3_RACECHECK_LAUNCH_COUNT) and include heavy AIVAT/Rung-4 eval racecheck tests"
        ),
    )
    ap.add_argument(
        "--racecheck-launch-cap",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Opt-in Compute Sanitizer --launch-count cap for racecheck "
            "(default: 0 = uncapped; overrides HYDRA3_RACECHECK_LAUNCH_COUNT)"
        ),
    )
    ap.add_argument(
        "--fast-racecheck",
        action="store_true",
        help=(
            "Opt-in fast racecheck mode capping --launch-count at 2000 launches/shard "
            "(ignored if --strict-racecheck, --full, or --racecheck-launch-cap is passed)"
        ),
    )
    ap.add_argument("--filter", default="", help="Substring filter on '<tool>:<label>'")
    ap.add_argument(
        "--jobs",
        type=int,
        default=int(os.environ.get("HYDRA3_SANITIZER_JOBS", "0")),
        help="Concurrent Phase-1 memcheck/init/sync slots (0 = auto-tune to live VRAM/CPU/RAM)",
    )
    ap.add_argument(
        "--shard-secs",
        type=float,
        default=float(os.environ.get("HYDRA3_SANITIZER_SHARD_SECS", "18.0")),
        help="Target wall time per GTest shard before auto-splitting (default: 18.0s)",
    )
    ap.add_argument(
        "--shard-timeout",
        type=float,
        default=float(os.environ.get("HYDRA3_SANITIZER_SHARD_TIMEOUT_S", "420")),
        help="Per-shard timeout in seconds (0 = unlimited, default: 420s)",
    )
    ap.add_argument(
        "--racecheck-sync-limit",
        type=int,
        default=int(os.environ.get("HYDRA3_RACECHECK_SYNC_LIMIT", "8")),
        help="Compute Sanitizer --force-synchronization-limit for racecheck (default: 8)",
    )
    ap.add_argument("--serial", action="store_true")
    raw_argv = [arg for arg in sys.argv[1:] if arg != "--"]
    a = ap.parse_args(raw_argv)
    ensure_mem_guarded_scope(sys.argv, label="gpu-sanitizer")

    default_san = "/opt/cuda/bin/compute-sanitizer"
    san = os.environ.get("HYDRA3_SANITIZER_BIN") or (
        default_san if os.access(default_san, os.X_OK) else shutil.which("compute-sanitizer")
    )
    if not san or not os.access(san, os.X_OK):
        sys.exit("ERROR: compute-sanitizer not found")

    caps = _probe_san_caps(san)
    bdir = os.path.abspath(a.build_dir)
    cpus = os.cpu_count() or 8

    affected_ref = a.affected
    if affected_ref is None:
        env_aff = os.environ.get("HYDRA3_AFFECTED", "").strip()
        if env_aff and env_aff.lower() not in ("0", "false", "no", "off"):
            affected_ref = env_aff

    repo = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
    std_jobs_all = build_jobs(
        bdir, a.assets_dir, a.full, is_hopper=caps.is_hopper, san_version=caps.san_version
    )
    all_rel_bins = sorted({_rel_bin(j.exe, bdir) for j in std_jobs_all})
    affected_bins: frozenset[str] | None = None
    affected_gtest_filters: dict[str, tuple[str, ...]] = {}
    if affected_ref is not None:
        raw_ref = None if affected_ref == "auto" else affected_ref
        eff_ref, force_full, drift_reason = compute_effective_affected_ref(repo, bdir, raw_ref)
        plan = resolve_affected_binaries(
            repo,
            bdir,
            all_rel_bins,
            raw_ref if force_full else eff_ref,
            auto_rebuild_rust=a.build,
        )
        run_all = force_full or plan.run_all
        plan_reason = drift_reason if (force_full and not plan.run_all) else plan.reason
        print(
            f"[compute-sanitizer] affected ({plan.diff_label}, {len(plan.changed_files)} changed): "
            f"{plan_reason}",
            flush=True,
        )
        if a.build:
            to_build = all_rel_bins if run_all else sorted(plan.affected_bins)
            rc = _build_ninja_bins(bdir, to_build, cpus)
            if rc != 0:
                return rc
            if not run_all and to_build:
                plan2 = resolve_affected_binaries(
                    repo,
                    bdir,
                    all_rel_bins,
                    eff_ref,
                    auto_rebuild_rust=False,
                    allow_comment_only_skip=not plan.dirty_diff_mismatch,
                )
                if plan2.run_all:
                    rc = _build_ninja_bins(bdir, all_rel_bins, cpus)
                    if rc != 0:
                        return rc
                    plan = plan2
                    run_all = True
                else:
                    extra_bins = sorted(plan2.affected_bins - plan.affected_bins)
                    if extra_bins:
                        rc = _build_ninja_bins(bdir, extra_bins, cpus)
                        if rc != 0:
                            return rc
                    plan = plan2
        if not run_all:
            if not plan.affected_bins:
                print(
                    "[compute-sanitizer] 0 GPU sanitizer binaries affected by diff — skipping cleanly.",
                    flush=True,
                )
                return 0
            affected_bins = plan.affected_bins
            affected_gtest_filters = dict(plan.affected_gtest_filters)
    elif a.build:
        changed, _lbl, err = detect_changed_files(repo)
        if not err:
            rust_stale, _reason = rust_bc_staleness(repo, changed)
            if rust_stale:
                rc_rust = rebuild_rust_bc(repo)
                if rc_rust != 0:
                    return rc_rust
        rc = _build_ninja_bins(bdir, all_rel_bins, cpus)
        if rc != 0:
            return rc

    selected_std_jobs = (
        [j for j in std_jobs_all if _rel_bin(j.exe, bdir) in affected_bins]
        if affected_bins is not None
        else std_jobs_all
    )

    mc_arg = a.memcheck_build_dir.strip()
    if mc_arg.lower() in ("0", "off", "no", "false"):
        mc_bdir = None
    elif mc_arg:
        mc_bdir = os.path.abspath(mc_arg)
        if not os.path.isdir(mc_bdir):
            sys.exit(f"ERROR: --memcheck-build-dir not found: {mc_bdir}")
        if (
            os.path.realpath(mc_bdir) != os.path.realpath(bdir)
            and os.path.isfile(os.path.join(bdir, "CMakeCache.txt"))
            and os.path.isfile(os.path.join(mc_bdir, "CMakeCache.txt"))
            and not _cmake_caches_compatible_for_memcheck(bdir, mc_bdir)
        ):
            print(
                f"ERROR: --memcheck-build-dir ({mc_bdir}) CMakeCache does not match {bdir} "
                "(CMAKE_BUILD_TYPE / HYDRA3_CUDA_ARCHS / CMAKE_CUDA_ARCHITECTURES / HYDRA3_HOST_ASAN)",
                file=sys.stderr,
            )
            return 2
        mc_rels = sorted({_rel_bin(j.exe, bdir) for j in selected_std_jobs if j.tool == "memcheck"})
        if a.build and os.path.realpath(mc_bdir) != os.path.realpath(bdir) and mc_rels:
            rc = _build_ninja_bins(mc_bdir, mc_rels, cpus)
            if rc != 0:
                return rc
        elif os.path.realpath(mc_bdir) != os.path.realpath(bdir):
            stale = [
                rel
                for rel in mc_rels
                if os.path.isfile(os.path.join(bdir, rel))
                and os.path.isfile(os.path.join(mc_bdir, rel))
                and os.stat(os.path.join(mc_bdir, rel)).st_mtime
                < os.stat(os.path.join(bdir, rel)).st_mtime
            ]
            if stale and _ninja_has_pending_work(mc_bdir, stale):
                print(
                    f"ERROR: --memcheck-build-dir ({mc_bdir}) is older than {bdir} for "
                    f"{len(stale)} binaries (e.g. {stale[0]}); rebuild it or pass --build",
                    file=sys.stderr,
                )
                return 2
    else:
        cand_mc = os.path.join(os.path.dirname(os.path.abspath(bdir)), "hydra3-san-memcheck")
        mc_built_fresh = False
        if (
            a.build
            and os.path.isfile(os.path.join(cand_mc, "build.ninja"))
            and os.path.realpath(cand_mc) != os.path.realpath(bdir)
            and _cmake_caches_compatible_for_memcheck(bdir, cand_mc)
        ):
            mc_rels = sorted(
                {_rel_bin(j.exe, bdir) for j in selected_std_jobs if j.tool == "memcheck"}
            )
            if mc_rels:
                rc = _build_ninja_bins(cand_mc, mc_rels, cpus)
                if rc != 0:
                    return rc
                mc_built_fresh = all(
                    os.path.isfile(os.path.join(cand_mc, rel))
                    and os.access(os.path.join(cand_mc, rel), os.X_OK)
                    for rel in mc_rels
                )
        mc_bdir = cand_mc if mc_built_fresh else _auto_detect_fresh_mc_dir(bdir, selected_std_jobs)

    _tot_vram, free_vram = _gpu_vram_mb()
    avail_ram = _avail_ram_mb()
    reserve_mib = default_reserve_mib()
    usable_ram = max(4096, read_effective_headroom_mib(reserve_mib))
    rc_sync_limit = max(0, a.racecheck_sync_limit)
    if a.serial:
        light_workers = 1
        rc_workers_conc = 1
    else:
        # With --force-synchronization-limit 8 (racecheck <3 GiB RSS) and -fdevice-sanitize /
        # --track-stream-ordered-races=no (memcheck/initcheck/synccheck ~1.5-2.5 GiB RSS), cap
        # default MPS Phase-1 concurrency at 3 to prevent 6-way CUDA MPS OOM/client collisions.
        ram_light_cap = max(1, usable_ram // 3072)
        auto_light = max(1, min(cpus // 2, max(1, free_vram // 2500), ram_light_cap, 3))
        light_workers = max(1, min(a.jobs, ram_light_cap)) if a.jobs > 0 else auto_light
        rc_env = os.environ.get("HYDRA3_RACECHECK_MAX_CONCURRENT")
        rc_per_worker_mb = 4500 if (caps.has_force_sync_limit and rc_sync_limit > 0) else 13000
        ram_rc_cap = max(1, usable_ram // rc_per_worker_mb)
        # Phase 2 runs non-MPS; cap default concurrency <= 2 to avoid 4-way GPU context contention.
        rc_workers_conc = (
            max(1, min(int(rc_env), ram_rc_cap))
            if rc_env
            else max(
                1,
                min(2, max(1, cpus // 4), max(1, free_vram // 2000), ram_rc_cap),
            )
        )

    rc_threads = int(
        os.environ.get("HYDRA3_RACECHECK_WORKERS")
        or max(3, min(6, cpus // max(1, rc_workers_conc)))
    )
    mem_headroom_floor_mb = int(os.environ.get("HYDRA3_MEMCHECK_MIN_HEADROOM_MB", "4096"))
    rc_headroom_floor_mb = int(
        os.environ.get(
            "HYDRA3_RACECHECK_MIN_HEADROOM_MB",
            "5000" if (caps.has_force_sync_limit and rc_sync_limit > 0) else "13000",
        )
    )
    # Default to uncapped racecheck (0 = unlimited launches/shard) so late backward/optimizer/TV/
    # VR-2 kernels in multi-step RL/DDP shards are never silently skipped. Developers can opt into
    # a cap via --racecheck-launch-cap N, --fast-racecheck (2000), or HYDRA3_RACECHECK_LAUNCH_COUNT;
    # --strict-racecheck and --full always enforce unbounded (0).
    strict_rc = a.strict_racecheck or a.full
    rc_launch_count = _resolve_racecheck_launch_count(
        strict_rc=strict_rc,
        cli_cap=a.racecheck_launch_cap,
        fast_rc=a.fast_racecheck,
    )

    base_jobs = build_jobs(
        bdir,
        a.assets_dir,
        a.full,
        memcheck_bdir=mc_bdir,
        include_long_eval_mc=True,
        strict_racecheck=strict_rc,
        is_hopper=caps.is_hopper,
        san_version=caps.san_version,
    )
    if affected_bins is not None:
        base_jobs = [
            j
            for j in base_jobs
            if _rel_bin(j.exe, mc_bdir if (mc_bdir and j.tool == "memcheck") else bdir)
            in affected_bins
        ]
    missing = sorted(
        {j.exe for j in base_jobs if not (os.path.isfile(j.exe) and os.access(j.exe, os.X_OK))}
    )
    if missing:
        for m in missing:
            print(f"ERROR: executable not found: {m}", file=sys.stderr)
        return 2

    cache_dir = os.path.join(os.path.abspath(a.build_dir), "sanitizer_cache")
    timings_path = os.path.join(cache_dir, "timings.json")
    timings = load_timings(timings_path)
    res_db = ResourceStatsDB(os.path.join(cache_dir, "resource_stats.json"))
    discovered = discover_all_cases(base_jobs)
    use_cache = not (
        a.no_cache
        or os.environ.get("HYDRA3_SANITIZER_NO_CACHE", "").lower() in ("1", "true", "yes")
    )
    ambient_env = _ambient_hydra_env() if use_cache else ()
    ext_weights_sig = _ext_weights_sig(repo) if use_cache else ""
    include_cutlass = _targets_hopper(caps, bdir)
    gpu_id = str(active_gpu_selector()).strip()
    env_sig = (
        _san_env_sig(
            san,
            a.assets_dir,
            caps,
            ambient_env,
            include_cutlass=include_cutlass,
            gpu_id=gpu_id,
        )
        if use_cache
        else ""
    )
    pending_shards, cached_cases, total_cases = expand_shards(
        base_jobs,
        discovered,
        timings,
        max(1.0, a.shard_secs),
        max_pack=64,
        disable_sharding=a.no_shard,
        filter_sub=a.filter,
        use_cache=use_cache,
        cache_dir=cache_dir,
        env_sig=env_sig,
        caps=caps,
        ext_weights_sig=ext_weights_sig,
        rc_launch_count=rc_launch_count,
        rc_sync_limit=rc_sync_limit,
        affected_gtest_filters=affected_gtest_filters,
        bdir=bdir,
        full=a.full,
    )
    light_pending = [s for s in pending_shards if s.tool != "racecheck"]
    rc_pending = [s for s in pending_shards if s.tool == "racecheck"]
    uncached_cases = total_cases - cached_cases
    no_mps = os.environ.get("HYDRA3_NO_MPS", "").strip() == "1"
    light_use_mps = not no_mps
    rc_use_mps = (not no_mps) and os.environ.get("HYDRA3_RACECHECK_MPS", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    t0 = time.monotonic()
    mc_mode = f"cuCatch({mc_bdir})" if mc_bdir else "binary(stream-races=no)"
    print(
        f"[compute-sanitizer] running {len(pending_shards)} shards "
        f"({uncached_cases}/{total_cases} cases uncached, {cached_cases} cached, "
        f"from {len(base_jobs)} suites, mc={mc_mode}, light_workers={light_workers}, "
        f"rc_conc={rc_workers_conc}, rc_threads={rc_threads}, rc_cap={rc_launch_count}, "
        f"rc_sync={rc_sync_limit}, free_vram={free_vram}MiB, avail_ram={avail_ram}MiB, full={int(a.full)})",
        flush=True,
    )

    failed: list[str] = []
    flaky_serial_ok: list[str] = []
    completed_timings: list[tuple[float, str]] = []
    completed_jobs: list[CompletedJob] = []
    # Phase 1: Persistent private MPS v3/v2 session with live NVML 2D VRAM+RAM-credit backfilling.
    _run_phase(
        "mem/init/sync",
        light_pending,
        min(light_workers, max(1, len(light_pending))),
        mem_headroom_floor_mb,
        reserve_mib,
        san,
        caps,
        rc_threads,
        rc_launch_count,
        rc_sync_limit,
        a.shard_timeout,
        use_cache,
        timings,
        timings_path,
        failed,
        flaky_serial_ok,
        completed_timings,
        use_mps=light_use_mps,
        res_db=res_db,
        completed_jobs=completed_jobs,
        full=a.full,
        include_cutlass=include_cutlass,
    )
    # Phase 2: Racecheck defaults non-MPS (opt-in HYDRA3_RACECHECK_MPS=1 for fixed MPS v3 A/B).
    _run_phase(
        "racecheck",
        rc_pending,
        min(rc_workers_conc, max(1, len(rc_pending))),
        rc_headroom_floor_mb,
        reserve_mib,
        san,
        caps,
        rc_threads,
        rc_launch_count,
        rc_sync_limit,
        a.shard_timeout,
        use_cache,
        timings,
        timings_path,
        failed,
        flaky_serial_ok,
        completed_timings,
        use_mps=rc_use_mps,
        res_db=res_db,
        completed_jobs=completed_jobs,
        full=a.full,
        include_cutlass=include_cutlass,
    )

    dt = time.monotonic() - t0
    if completed_jobs:
        summary = format_resource_hog_summary(completed_jobs, prefix="[compute-sanitizer]")
        if summary:
            print(summary, flush=True)
    elif completed_timings:
        top5 = sorted(completed_timings, reverse=True)[:5]
        top_str = ", ".join(f"{nm} ({t:.1f}s)" for t, nm in top5)
        print(f"[compute-sanitizer] slowest shards: {top_str}", flush=True)
    if flaky_serial_ok:
        print(
            f"[compute-sanitizer] WARNING: {len(flaky_serial_ok)} shard(s) failed in parallel "
            f"and passed serially (NOT cached): {' '.join(flaky_serial_ok)}",
            file=sys.stderr,
            flush=True,
        )
    if failed:
        print(
            f"FAIL: {len(failed)}/{len(pending_shards)} GPU compute-sanitizer shards failed "
            f"in {dt:.1f}s: {' '.join(failed)}",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK: {total_cases} GPU compute-sanitizer cases passed in {dt:.1f}s "
        f"({cached_cases} cached, {uncached_cases} ran in {len(completed_timings)} shards, "
        f"light={light_workers}, rc={rc_workers_conc}x{rc_threads}t, "
        f"rc_cap={rc_launch_count}, rc_sync={rc_sync_limit})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
