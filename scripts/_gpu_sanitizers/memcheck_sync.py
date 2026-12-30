"""Compute Sanitizer capability probing, CMake compatibility, and mode filters."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from functools import cache

from _mps import active_gpu_selector

# Binaries that invoke cudaMallocAsync / cudaFreeAsync and keep --track-stream-ordered-races all.
ASYNC_ALLOC_BINS = frozenset(
    {"mahcu_cuda_parity", "mahcu_per_seat_parity", "hydra3_gtest_v71_wire"}
)

# Binaries that load external adapter weights (mortal_0308.safetensors / epsilon_v760.weights.bin).
EXT_WEIGHTS_BINS = frozenset({"hydra3_gtest_ext_parity", "hydra3_gtest_v72_eval"})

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


def _tracks_stream_ordered_races(tool: str, exe: str, caps: SanCaps) -> bool:
    if tool != "memcheck" or not caps.has_track_stream_ordered_races:
        return False
    base = os.path.basename(exe)
    if base in ASYNC_ALLOC_BINS:
        return True
    # Hopper/GH200 event-GRU scratch path uses cudaMallocAsync for small T*B across v7.2 suites.
    return bool(caps.is_hopper and base.startswith("hydra3_gtest_v72_"))
