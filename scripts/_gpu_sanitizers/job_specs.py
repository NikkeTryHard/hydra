"""Sanitizer job specifications, GTest case discovery, and timing keys."""

from __future__ import annotations

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .memcheck_sync import (
    EXT_PARITY_LONG_RC,
    G4W3_RC,
    G4W4_RC,
    G4W6_RC,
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


def _rel_bin(exe: str, bdir: str) -> str:
    return os.path.relpath(os.path.abspath(exe), os.path.abspath(bdir))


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
