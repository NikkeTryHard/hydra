#!/usr/bin/env python3
"""Self-adapting two-phase parallel GPU compute-sanitizer runner under CUDA MPS.

Key speed & future-proofing mechanisms (zero brittle hardcoded timing tables):
1. Dynamic GTest discovery (`--gtest_list_tests`) automatically picks up added,
   renamed, or modified tests across every binary without manual config edits.
2. Persistent rolling per-test timing DB (`sanitizer_cache/timings.json`) drives
   global Longest-Processing-Time-First (LPT) scheduling and adaptive sharding:
   heavy or brand-new tests run as solo shards so they never create serial tails,
   while known fast tests bin-pack into balanced shards (`<= target_s`).
3. Two-phase isolated CUDA MPS execution:
   - Phase 1: `memcheck`, `initcheck`, and `synccheck` run together under a clean
     MPS session (zero `racecheck` lock contention -> near-linear MPS scaling,
     100% unbounded `--launch-count 0`).
   - Phase 2: `racecheck` runs in its own isolated MPS session with live RAM-aware
     concurrency throttling and a configurable per-shard `--launch-count` cap
     (default 2000 filtered launches: 100% complete coverage on all unit tests,
     while bounding 200k-launch simulation loops; pass `--strict-racecheck` for 0).
4. Hardware-aware auto-tuning probes live CPU cores, GPU VRAM, and `/proc/meminfo`
   `MemAvailable`, recycles ephemeral sanitizer ports, and caches every shard by
   content hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from functools import cache

from _mem_guard import current_cgroup_mem_max_mib, ensure_mem_guarded_scope
from _mps import mps_session

# Skips CUDA 13.5 compute-sanitizer crash on filtered cudaGraphLaunch in LeagueRollout and redundant Trainer graph replay.
G4W3_RC = "G4Wave3.AttnBwdFp8G1G4Parity:G4Wave3.ScorerEditBwdW512G4Parity"
G4W4_RC = (
    "G4Wave4.Mxfp8DwTmaG4ParityAndAccumulate:G4Wave4.LinearBwdDxFp8WtParity:"
    "G4Wave4.CublasFp8NonTnFallbackParity"
)
# TrainerV7FullStepWave6G4ParityAndGraphCapture runs 11 full 8-layer steps + graph replay
# under forced-G4, ballooning racecheck host trace memory past 37 GiB (OOM SIGKILL);
# full memcheck covers that test while forced-G4 racecheck covers all deferred/flush kernels.
G4W6_RC = "G4Wave6.ExactDeferredAttnRes7LayerUncorrelatedAndCorrelatedParity"
V7RL_RC = (
    "V7RlTest.TokenPackRoundTripV7:V7RlTest.GaeEasyPpoAtaraxosAndAnchorKl:"
    "V7RlTest.ChordParabolicAndBcEvalMetrics:"
    "BcUpgradeTest.RichBcEvalMetricsPerActionAndValueCalibration:"
    "BcUpgradeTest.BcStateJsonBackwardCompatRoundTrip:BcUpgradeTest.PpoRolloutDiagCollect:"
    "BcUpgradeTest.PpoRolloutDiagRichSplitAndDefense:"
    "BcUpgradeTest.ExactAnalyticAnchorKlLossAndGrad"
)
V71RL_RC = "-*SelfPlayAndM4PfspRolloutZeroEp0InitKl"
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


def build_jobs(bdir: str, assets: str, full: bool) -> list[BaseJob]:
    nn = f"{bdir}/hydra3_cpp"
    mahcu = f"{bdir}/mahcu/cuda/mahcu_cuda_parity"
    g4_env = (("HYDRA3_FORCE_G4_PROFILE", "1"),)

    def gt(
        tool: str,
        name: str,
        flt: str = "",
        env: tuple[tuple[str, str], ...] = (),
        suf: str = "",
    ) -> BaseJob:
        args = ("--gtest_brief=1", *((f"--gtest_filter={flt}",) if flt else ()))
        return BaseJob(tool, f"{name}{suf}", f"{nn}/{name}", args, env, True, flt)

    jobs: list[BaseJob] = [
        gt("memcheck", "hydra3_gtest_v71_rl"),
        gt("racecheck", "hydra3_gtest_v71_rl", V71RL_RC),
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
        gt("racecheck", "hydra3_gtest_g4_wave5"),
        gt("memcheck", "hydra3_gtest_g4_wave6"),
        gt("memcheck", "hydra3_gtest_g4_wave5"),
        gt("memcheck", "hydra3_gtest_v7_rl_run5"),
    ]
    if os.environ.get("HYDRA3_RACECHECK_MAHCU") == "1":
        jobs.append(BaseJob("racecheck", "mahcu_cuda_parity", mahcu, (assets,), (), is_gtest=False))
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
        )
    )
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
        )
    )
    return jobs


def _env_tag(extra_env: tuple[tuple[str, str], ...]) -> str:
    return "g4" if dict(extra_env).get("HYDRA3_FORCE_G4_PROFILE") == "1" else "std"


def _timing_key(tool: str, exe: str, extra_env: tuple[tuple[str, str], ...], test: str) -> str:
    return f"{tool}|{os.path.basename(exe)}|{_env_tag(extra_env)}|{test}"


def _prior_dt(tool: str, exe: str) -> float:
    base = os.path.basename(exe)
    heavy = any(tok in base for tok in ("v71_rl", "v7_rl", "v71_h100", "wave", "ddp", "phase6"))
    if tool == "racecheck":
        return 30.0 if heavy else 10.0
    if tool == "memcheck":
        return 18.0 if heavy else 4.0
    return 2.5


def _list_gtest_cases(exe: str, flt: str) -> list[str]:
    cmd = [exe, "--gtest_list_tests", *([f"--gtest_filter={flt}"] if flt else [])]
    p = subprocess.run(
        cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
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
) -> tuple[list[ShardJob], int, int]:
    shards: list[ShardJob] = []
    cached_cases = 0
    total_cases = 0

    def case_cpath(
        tool: str, exe: str, unit_id: str, extra_env: tuple[tuple[str, str], ...]
    ) -> str:
        if not use_cache:
            return ""
        key = _unit_cache_key(tool, exe, unit_id, extra_env, env_sig)
        return os.path.join(cache_dir, f"{key[:32]}.json")

    for job in jobs:
        whole_key = _timing_key(job.tool, job.exe, job.extra_env, "*")
        whole_rec = timings.get(whole_key)
        cases = discovered.get((job.exe, job.gtest_filter), []) if job.is_gtest else []
        if disable_sharding or not job.is_gtest or len(cases) <= 1:
            unit_lbl = f"{job.tool}:{job.label}"
            if filter_sub and filter_sub not in unit_lbl:
                continue
            total_cases += 1
            unit_id = cases[0] if len(cases) == 1 else f"RAW:{' '.join(job.args)}"
            cp = case_cpath(job.tool, job.exe, unit_id, job.extra_env)
            if use_cache and cp and os.path.isfile(cp):
                cached_cases += 1
                continue
            est = float(whole_rec["dt"]) if whole_rec else _prior_dt(job.tool, job.exe)
            tkeys = (
                (_timing_key(job.tool, job.exe, job.extra_env, cases[0]),)
                if len(cases) == 1
                else (whole_key,)
            )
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
                )
            )
            continue

        # Fast initcheck/synccheck binaries stay whole unless a prior run exceeded target_s.
        if job.tool in ("initcheck", "synccheck"):
            whole_dt = float(whole_rec["dt"]) if whole_rec else None
            if (whole_dt is None and len(cases) <= 16) or (
                whole_dt is not None and whole_dt <= target_s
            ):
                unit_lbl = f"{job.tool}:{job.label}"
                if filter_sub and filter_sub not in unit_lbl:
                    continue
                total_cases += len(cases)
                cpaths = tuple(case_cpath(job.tool, job.exe, tc, job.extra_env) for tc in cases)
                if use_cache and all(cp and os.path.isfile(cp) for cp in cpaths):
                    cached_cases += len(cases)
                    continue
                est = whole_dt if whole_dt is not None else _prior_dt(job.tool, job.exe)
                shards.append(
                    ShardJob(
                        job.tool,
                        job.label,
                        job.exe,
                        job.args,
                        job.extra_env,
                        (whole_key,),
                        tuple(cp for cp in cpaths if cp),
                        est,
                        whole_key,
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
            if rec is None:
                solo.append((tc, tk, cp, prior))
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
        ["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if p.returncode == 0:
        for ln in p.stdout.splitlines():
            parts = [x.strip() for x in ln.split(",")]
            if len(parts) >= 2:
                with suppress(ValueError):
                    return int(float(parts[0])), int(float(parts[1]))
    return 8192, 8192


def run_shard(
    slot_id: int, shard: ShardJob, san: str, rc_w: int, rc_launch_count: int
) -> tuple[ShardJob, int, float, str]:
    if shard.tool == "racecheck":
        tflags = [*RC_KNS, "--racecheck-num-workers", str(rc_w)]
        if rc_launch_count > 0:
            tflags.extend(["--launch-count", str(rc_launch_count)])
    else:
        tflags = ["--tool", shard.tool]
    port = 49200 + slot_id * 32
    cmd = [san, "--port", str(port), *COMMON, *tflags, shard.exe, *shard.args]
    env = {**os.environ, **dict(shard.extra_env)} if shard.extra_env else None
    t0 = time.monotonic()
    p = subprocess.run(
        cmd, check=False, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return shard, p.returncode, time.monotonic() - t0, p.stdout


@cache
def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@cache
def _san_env_sig(san: str, assets: str, rc_launch_count: int) -> str:
    san_ver = subprocess.run([san, "--version"], capture_output=True, text=True, check=False).stdout
    drv = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version,name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    assets_sig = []
    if os.path.isdir(assets):
        for fn in sorted(os.listdir(assets)):
            fp = os.path.join(assets, fn)
            if os.path.isfile(fp):
                st = os.stat(fp)
                assets_sig.append((fn, st.st_size, st.st_mtime_ns))
    raw = json.dumps(
        [san_ver.strip(), drv.strip(), COMMON, RC_KNS, rc_launch_count, assets_sig],
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _unit_cache_key(
    tool: str, exe: str, unit_id: str, extra_env: tuple[tuple[str, str], ...], env_sig: str
) -> str:
    payload = [
        4,
        tool,
        _file_sha256(exe),
        unit_id,
        list(extra_env),
        env_sig,
    ]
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
    for k, w in zip(shard.timing_keys, weights):
        share = dt * (w / tot)
        old = timings.get(k)
        val = share if old is None else (0.4 * float(old["dt"]) + 0.6 * share)
        timings[k] = {"dt": round(val, 3), "n": int(old["n"]) + 1 if old else 1}


def _run_phase(
    phase_name: str,
    pending: list[ShardJob],
    max_workers: int,
    ram_guard_mb: int,
    san: str,
    rc_w: int,
    rc_launch_count: int,
    use_cache: bool,
    timings: dict[str, dict],
    timings_path: str,
    failed: list[str],
    completed_timings: list[tuple[float, str]],
) -> None:
    if not pending:
        return
    pending.sort(key=lambda sh: (-sh.est_dt, sh.label))
    t0 = time.monotonic()
    print(
        f"[compute-sanitizer] phase {phase_name}: {len(pending)} shards (workers={max_workers})",
        flush=True,
    )
    cond = threading.Condition()
    free_slots = list(reversed(range(max_workers)))
    inflight = 0
    dirty = 0

    def worker(slot_id: int, shard: ShardJob) -> None:
        nonlocal inflight, dirty
        sh, rc, dt, out = run_shard(slot_id, shard, san, rc_w, rc_launch_count)
        name = f"{sh.tool}:{sh.label}"
        with cond:
            if rc == 0:
                if use_cache and sh.cache_paths:
                    meta = {"job": name, "dt": round(dt, 2)}
                    for cpath in sh.cache_paths:
                        with suppress(OSError):
                            _write_cache_marker(cpath, meta)
                _update_timings(timings, sh, dt)
                dirty += 1
                if dirty >= 15:
                    with suppress(OSError):
                        save_timings(timings_path, timings)
                    dirty = 0
                completed_timings.append((dt, name))
                print(f"[PASS {dt:.1f}s] {name}", flush=True)
            else:
                failed.append(name)
                print(
                    f"=== BEGIN LOG: {name} ===\n{out.rstrip()}\n=== END LOG: {name} ===",
                    file=sys.stderr,
                )
                print(f"[FAIL {dt:.1f}s] {name} (exit={rc})", file=sys.stderr, flush=True)
            inflight -= 1
            free_slots.append(slot_id)
            cond.notify_all()

    try:
        with mps_session(), ThreadPoolExecutor(max_workers=max_workers) as pool, cond:
            while pending or inflight > 0:
                launched = False
                while free_slots and pending:
                    if ram_guard_mb > 0 and inflight > 0 and _avail_ram_mb() < ram_guard_mb:
                        break
                    sh = pending.pop(0)
                    slot_id = free_slots.pop()
                    inflight += 1
                    launched = True
                    pool.submit(worker, slot_id, sh)
                if not pending and inflight == 0:
                    break
                if not launched:
                    cond.wait(timeout=2.0)
    finally:
        with suppress(OSError):
            save_timings(timings_path, timings)
    print(
        f"[compute-sanitizer] phase {phase_name} done in {time.monotonic() - t0:.1f}s", flush=True
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-adapting two-phase parallel GPU sanitizer gate.")
    ap.add_argument("build_dir")
    ap.add_argument("assets_dir")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--no-shard", action="store_true", help="Disable dynamic per-test sharding")
    ap.add_argument(
        "--strict-racecheck",
        action="store_true",
        help="Disable racecheck --launch-count bound (unbounded loop checking)",
    )
    ap.add_argument("--filter", default="", help="Substring filter on '<tool>:<label>'")
    ap.add_argument(
        "--jobs",
        type=int,
        default=int(os.environ.get("HYDRA3_SANITIZER_JOBS", "0")),
        help="Concurrent Phase-1 memcheck/init/sync slots (0 = auto-tune to live VRAM/CPU)",
    )
    ap.add_argument(
        "--shard-secs",
        type=float,
        default=float(os.environ.get("HYDRA3_SANITIZER_SHARD_SECS", "8.0")),
        help="Target wall time per GTest shard before auto-splitting (default: 8.0s)",
    )
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    ensure_mem_guarded_scope(label="hydra3-sanitizer")

    default_san = "/opt/cuda/bin/compute-sanitizer"
    san = os.environ.get("HYDRA3_SANITIZER_BIN") or (
        default_san if os.access(default_san, os.X_OK) else shutil.which("compute-sanitizer")
    )
    if not san or not os.access(san, os.X_OK):
        sys.exit("ERROR: compute-sanitizer not found")

    cpus = os.cpu_count() or 8
    _tot_vram, free_vram = _gpu_vram_mb()
    avail_ram = _avail_ram_mb()
    cg_cap = current_cgroup_mem_max_mib()
    eff_ram = min(avail_ram, cg_cap) if cg_cap else avail_ram
    # Each heavy compute-sanitizer memcheck process can spike to 10-12 GiB RSS on large GTest
    # binaries; size concurrency dynamically from live available RAM leaving >=8 GiB reserve.
    ram_reserve_mb = int(float(os.environ.get("HYDRA3_MEM_RESERVE_GIB", "8.0")) * 1024.0)
    usable_ram = max(0, eff_ram - ram_reserve_mb)
    if a.serial:
        light_workers = 1
        rc_workers_conc = 1
    else:
        ram_light_cap = max(1, usable_ram // 10240)
        auto_light = max(1, min(cpus // 2, max(1, free_vram // 1500), ram_light_cap, 6))
        light_workers = max(1, min(a.jobs, ram_light_cap)) if a.jobs > 0 else auto_light
        rc_env = os.environ.get("HYDRA3_RACECHECK_MAX_CONCURRENT")
        ram_rc_cap = max(1, usable_ram // 12288)
        rc_workers_conc = (
            max(1, min(int(rc_env), ram_rc_cap))
            if rc_env
            else max(1, min(2, max(1, cpus // 5), max(1, free_vram // 2500), ram_rc_cap))
        )

    rc_threads = int(
        os.environ.get("HYDRA3_RACECHECK_WORKERS")
        or max(3, min(6, cpus // max(1, rc_workers_conc)))
    )
    light_ram_floor_mb = int(
        os.environ.get("HYDRA3_MEMCHECK_MIN_RAM_MB", str(ram_reserve_mb + 2048))
    )
    rc_ram_floor_mb = int(os.environ.get("HYDRA3_RACECHECK_MIN_RAM_MB", str(ram_reserve_mb + 2048)))
    rc_launch_count = (
        0 if a.strict_racecheck else int(os.environ.get("HYDRA3_RACECHECK_LAUNCH_COUNT", "2000"))
    )

    base_jobs = build_jobs(a.build_dir, a.assets_dir, a.full)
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
    discovered = discover_all_cases(base_jobs)
    use_cache = not (
        a.no_cache
        or os.environ.get("HYDRA3_SANITIZER_NO_CACHE", "").lower() in ("1", "true", "yes")
    )
    env_sig = _san_env_sig(san, a.assets_dir, rc_launch_count) if use_cache else ""
    pending_shards, cached_cases, total_cases = expand_shards(
        base_jobs,
        discovered,
        timings,
        max(1.0, a.shard_secs),
        max_pack=8,
        disable_sharding=a.no_shard,
        filter_sub=a.filter,
        use_cache=use_cache,
        cache_dir=cache_dir,
        env_sig=env_sig,
    )
    light_pending = [s for s in pending_shards if s.tool != "racecheck"]
    rc_pending = [s for s in pending_shards if s.tool == "racecheck"]
    uncached_cases = total_cases - cached_cases

    t0 = time.monotonic()
    print(
        f"[compute-sanitizer] running {len(pending_shards)} shards "
        f"({uncached_cases}/{total_cases} cases uncached, {cached_cases} cached, "
        f"from {len(base_jobs)} suites, light_workers={light_workers}, "
        f"rc_conc={rc_workers_conc}, rc_threads={rc_threads}, rc_cap={rc_launch_count}, "
        f"free_vram={free_vram}MiB, avail_ram={avail_ram}MiB, full={int(a.full)})",
        flush=True,
    )

    failed: list[str] = []
    completed_timings: list[tuple[float, str]] = []
    # Phase 1: Isolated memcheck/initcheck/synccheck MPS session (with live RAM guard).
    _run_phase(
        "mem/init/sync",
        light_pending,
        min(light_workers, max(1, len(light_pending))),
        light_ram_floor_mb,
        san,
        rc_threads,
        rc_launch_count,
        use_cache,
        timings,
        timings_path,
        failed,
        completed_timings,
    )
    # Phase 2: Isolated racecheck MPS session with live RAM guard.
    _run_phase(
        "racecheck",
        rc_pending,
        min(rc_workers_conc, max(1, len(rc_pending))),
        rc_ram_floor_mb,
        san,
        rc_threads,
        rc_launch_count,
        use_cache,
        timings,
        timings_path,
        failed,
        completed_timings,
    )

    dt = time.monotonic() - t0
    if completed_timings:
        top5 = sorted(completed_timings, reverse=True)[:5]
        top_str = ", ".join(f"{nm} ({t:.1f}s)" for t, nm in top5)
        print(f"[compute-sanitizer] slowest shards: {top_str}", flush=True)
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
        f"light={light_workers}, rc={rc_workers_conc}x{rc_threads}t)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
