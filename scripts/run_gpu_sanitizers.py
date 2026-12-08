#!/usr/bin/env python3
"""Parallel GPU compute-sanitizer memcheck, racecheck, initcheck, and synccheck runner under CUDA MPS."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import suppress
from functools import cache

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


def build_jobs(bdir: str, assets: str, full: bool) -> list[tuple[str, str, str, list[str], dict]]:
    nn, mahcu, g4_env = (
        f"{bdir}/hydra3_cpp",
        f"{bdir}/mahcu/cuda/mahcu_cuda_parity",
        {"HYDRA3_FORCE_G4_PROFILE": "1"},
    )

    def gt(tool: str, name: str, flt: str = "", env: dict | None = None, suf: str = ""):
        args = ["--gtest_brief=1", *([f"--gtest_filter={flt}"] if flt else [])]
        return (tool, f"{name}{suf}", f"{nn}/{name}", args, env or {})

    # True LPT order (profiled wall times desc) so long-tail jobs start at t=0
    # and short jobs completely backfill behind them under CUDA MPS.
    jobs = [
        gt("memcheck", "hydra3_gtest_v71_rl"),
        gt("racecheck", "hydra3_gtest_v71_fp32"),
        gt("memcheck", "hydra3_gtest_v7_rl"),
        gt("racecheck", "hydra3_gtest_g4_wave6"),
        gt("memcheck", "hydra3_gtest_g4_wave3"),
        gt("memcheck", "hydra3_gtest_g4_wave4"),
        gt("racecheck", "hydra3_gtest_mxfp8"),
        gt("racecheck", "hydra3_gtest_g4"),
        gt("racecheck", "hydra3_gtest_attn"),
        gt("racecheck", "hydra3_gtest_v71_kernels"),
        gt("racecheck", "hydra3_gtest_v71_rl", V71RL_RC),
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
        ("memcheck", "mahcu_cuda_parity", mahcu, [assets], {}),
        gt("racecheck", "hydra3_gtest_g4_wave5"),
        gt("memcheck", "hydra3_gtest_g4_wave6"),
        gt("memcheck", "hydra3_gtest_g4_wave5"),
        gt("memcheck", "hydra3_gtest_v7_rl_run5"),
    ]
    if os.environ.get("HYDRA3_RACECHECK_MAHCU") == "1":
        jobs.append(("racecheck", "mahcu_cuda_parity", mahcu, [assets], {}))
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
        gt(
            "racecheck",
            "hydra3_gtest_v71_g4_wave6",
            "-*GraphReplay*",
            g4_env,
            " (forced-g4)",
        ),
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


def run_job(idx: int, job: tuple, san: str, rc_w: int) -> tuple[str, int, float, str]:
    tool, label, exe, args, extra_env = job
    tflags = (
        [*RC_KNS, "--racecheck-num-workers", str(rc_w)] if tool == "racecheck" else ["--tool", tool]
    )
    cmd = [san, "--port", str(49200 + idx * 32), *COMMON, *tflags, exe, *args]
    env = {**os.environ, **extra_env} if extra_env else None
    t0 = time.monotonic()
    p = subprocess.run(
        cmd, check=False, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    return f"{tool}:{label}", p.returncode, time.monotonic() - t0, p.stdout


@cache
def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@cache
def _san_env_sig(san: str, assets: str) -> str:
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
        [san_ver.strip(), drv.strip(), COMMON, RC_KNS, assets_sig], separators=(",", ":")
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _job_cache_key(job: tuple, env_sig: str) -> str:
    tool, _label, exe, args, extra_env = job
    payload = [1, tool, _file_sha256(exe), args, sorted(extra_env.items()), env_sig]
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Parallel GPU compute-sanitizer gate.")
    ap.add_argument("build_dir")
    ap.add_argument("assets_dir")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--filter", default="", help="Substring filter on '<tool>:<label>'")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("HYDRA3_SANITIZER_JOBS", "4")))
    ap.add_argument("--serial", action="store_true")
    a = ap.parse_args()
    default_san = "/opt/cuda/bin/compute-sanitizer"
    san = os.environ.get("HYDRA3_SANITIZER_BIN") or (
        default_san if os.access(default_san, os.X_OK) else shutil.which("compute-sanitizer")
    )
    if not san or not os.access(san, os.X_OK):
        sys.exit("ERROR: compute-sanitizer not found")
    jobs = 1 if a.serial else max(1, a.jobs)
    rc_w = int(os.environ.get("HYDRA3_RACECHECK_WORKERS") or max(1, (os.cpu_count() or 8) // jobs))
    queue = build_jobs(a.build_dir, a.assets_dir, a.full)
    if a.filter:
        queue = [j for j in queue if a.filter in f"{j[0]}:{j[1]}"]
    missing = sorted(
        {j[2] for j in queue if not (os.path.isfile(j[2]) and os.access(j[2], os.X_OK))}
    )
    if missing:
        for m in missing:
            print(f"ERROR: executable not found: {m}", file=sys.stderr)
        return 2
    use_cache = not (
        a.no_cache
        or os.environ.get("HYDRA3_SANITIZER_NO_CACHE", "").lower() in ("1", "true", "yes")
    )
    cache_dir = os.path.join(os.path.abspath(a.build_dir), "sanitizer_cache")
    env_sig = _san_env_sig(san, a.assets_dir) if use_cache else ""
    to_run: list[tuple[int, tuple, str]] = []
    cached_n = 0
    for i, j in enumerate(queue):
        key = _job_cache_key(j, env_sig) if use_cache else ""
        cpath = os.path.join(cache_dir, f"{key[:32]}.json") if use_cache else ""
        if use_cache and os.path.isfile(cpath):
            cached_n += 1
        else:
            to_run.append((i, j, cpath))
    t0 = time.monotonic()
    print(
        f"[compute-sanitizer] running {len(to_run)}/{len(queue)} jobs "
        f"({cached_n} cached, jobs={jobs}, rc_workers={rc_w}, full={int(a.full)})",
        flush=True,
    )
    failed = []
    if to_run:
        with mps_session(), ThreadPoolExecutor(max_workers=min(jobs, len(to_run))) as pool:
            futs = {pool.submit(run_job, i, j, san, rc_w): cpath for i, j, cpath in to_run}
            for fut in as_completed(futs):
                name, rc, dt, out = fut.result()
                cpath = futs[fut]
                if rc == 0:
                    if use_cache and cpath:
                        with suppress(OSError):
                            _write_cache_marker(cpath, {"job": name, "dt": round(dt, 2)})
                    print(f"[PASS {dt:.1f}s] {name}", flush=True)
                else:
                    failed.append(name)
                    print(
                        f"=== BEGIN LOG: {name} ===\n{out.rstrip()}\n=== END LOG: {name} ===",
                        file=sys.stderr,
                    )
                    print(f"[FAIL {dt:.1f}s] {name} (exit={rc})", file=sys.stderr, flush=True)
    dt = time.monotonic() - t0
    if failed:
        print(
            f"FAIL: {len(failed)}/{len(queue)} GPU compute-sanitizer jobs failed in {dt:.1f}s: {' '.join(failed)}",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK: {len(queue)} GPU compute-sanitizer jobs passed in {dt:.1f}s "
        f"({cached_n} cached, {len(to_run)} ran, jobs={jobs}, rc_workers={rc_w})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
