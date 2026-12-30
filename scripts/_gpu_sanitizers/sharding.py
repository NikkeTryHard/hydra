"""Adaptive GTest sharding and host/GPU resource probes."""

from __future__ import annotations

import os
import subprocess
from contextlib import suppress

from .elf_cache import _unit_cache_key
from .job_specs import (
    HEAVY_VRAM_BINS,
    HEAVY_VRAM_TESTS,
    BaseJob,
    ShardJob,
    _prior_dt,
    _rel_bin,
    _timing_key,
)
from .memcheck_sync import (
    SanCaps,
    _nvidia_smi_id_args,
    _tracks_stream_ordered_races,
)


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
