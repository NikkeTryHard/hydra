"""Command-line entrypoint for the GPU compute-sanitizer gate."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time

import _gpu_sanitizers as _pkg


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
    _pkg.ensure_mem_guarded_scope(sys.argv, label="gpu-sanitizer")

    default_san = "/opt/cuda/bin/compute-sanitizer"
    san = os.environ.get("HYDRA3_SANITIZER_BIN") or (
        default_san if os.access(default_san, os.X_OK) else shutil.which("compute-sanitizer")
    )
    if not san or not os.access(san, os.X_OK):
        sys.exit("ERROR: compute-sanitizer not found")

    caps = _pkg._probe_san_caps(san)
    bdir = os.path.abspath(a.build_dir)
    cpus = os.cpu_count() or 8

    affected_ref = a.affected
    if affected_ref is None:
        env_aff = os.environ.get("HYDRA3_AFFECTED", "").strip()
        if env_aff and env_aff.lower() not in ("0", "false", "no", "off"):
            affected_ref = env_aff

    repo = _pkg.find_repo_root(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    std_jobs_all = _pkg.build_jobs(
        bdir, a.assets_dir, a.full, is_hopper=caps.is_hopper, san_version=caps.san_version
    )
    all_rel_bins = sorted({_pkg._rel_bin(j.exe, bdir) for j in std_jobs_all})
    affected_bins: frozenset[str] | None = None
    affected_gtest_filters: dict[str, tuple[str, ...]] = {}
    if affected_ref is not None:
        raw_ref = None if affected_ref == "auto" else affected_ref
        eff_ref, force_full, drift_reason = _pkg.compute_effective_affected_ref(repo, bdir, raw_ref)
        plan = _pkg.resolve_affected_binaries(
            repo,
            bdir,
            all_rel_bins,
            raw_ref,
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
            rc = _pkg._build_ninja_bins(bdir, to_build, cpus)
            if rc != 0:
                return rc
            if not run_all and to_build:
                plan2 = _pkg.resolve_affected_binaries(
                    repo,
                    bdir,
                    all_rel_bins,
                    eff_ref,
                    auto_rebuild_rust=False,
                    allow_comment_only_skip=not plan.dirty_diff_mismatch,
                )
                if plan2.run_all:
                    rc = _pkg._build_ninja_bins(bdir, all_rel_bins, cpus)
                    if rc != 0:
                        return rc
                    plan = plan2
                    run_all = True
                else:
                    extra_bins = sorted(plan2.affected_bins - plan.affected_bins)
                    if extra_bins:
                        rc = _pkg._build_ninja_bins(bdir, extra_bins, cpus)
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
        changed, _lbl, err = _pkg.detect_changed_files(repo)
        if not err:
            rust_stale, _reason = _pkg.rust_bc_staleness(repo, changed)
            if rust_stale:
                rc_rust = _pkg.rebuild_rust_bc(repo)
                if rc_rust != 0:
                    return rc_rust
        rc = _pkg._build_ninja_bins(bdir, all_rel_bins, cpus)
        if rc != 0:
            return rc

    selected_std_jobs = (
        [j for j in std_jobs_all if _pkg._rel_bin(j.exe, bdir) in affected_bins]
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
            and not _pkg._cmake_caches_compatible_for_memcheck(bdir, mc_bdir)
        ):
            print(
                f"ERROR: --memcheck-build-dir ({mc_bdir}) CMakeCache does not match {bdir} "
                "(CMAKE_BUILD_TYPE / HYDRA3_CUDA_ARCHS / CMAKE_CUDA_ARCHITECTURES / HYDRA3_HOST_ASAN)",
                file=sys.stderr,
            )
            return 2
        mc_rels = sorted(
            {_pkg._rel_bin(j.exe, bdir) for j in selected_std_jobs if j.tool == "memcheck"}
        )
        if a.build and os.path.realpath(mc_bdir) != os.path.realpath(bdir) and mc_rels:
            rc = _pkg._build_ninja_bins(mc_bdir, mc_rels, cpus)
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
            if stale and _pkg._ninja_has_pending_work(mc_bdir, stale):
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
            and _pkg._cmake_caches_compatible_for_memcheck(bdir, cand_mc)
        ):
            mc_rels = sorted(
                {_pkg._rel_bin(j.exe, bdir) for j in selected_std_jobs if j.tool == "memcheck"}
            )
            if mc_rels:
                rc = _pkg._build_ninja_bins(cand_mc, mc_rels, cpus)
                if rc != 0:
                    return rc
                mc_built_fresh = all(
                    os.path.isfile(os.path.join(cand_mc, rel))
                    and os.access(os.path.join(cand_mc, rel), os.X_OK)
                    for rel in mc_rels
                )
        mc_bdir = (
            cand_mc if mc_built_fresh else _pkg._auto_detect_fresh_mc_dir(bdir, selected_std_jobs)
        )

    _tot_vram, free_vram = _pkg._gpu_vram_mb()
    avail_ram = _pkg._avail_ram_mb()
    reserve_mib = _pkg.default_reserve_mib()
    usable_ram = max(4096, _pkg.read_effective_headroom_mib(reserve_mib))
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
    rc_launch_count = _pkg._resolve_racecheck_launch_count(
        strict_rc=strict_rc,
        cli_cap=a.racecheck_launch_cap,
        fast_rc=a.fast_racecheck,
    )

    base_jobs = _pkg.build_jobs(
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
            if _pkg._rel_bin(j.exe, mc_bdir if (mc_bdir and j.tool == "memcheck") else bdir)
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
    timings = _pkg.load_timings(timings_path)
    res_db = _pkg.ResourceStatsDB(os.path.join(cache_dir, "resource_stats.json"))
    discovered = _pkg.discover_all_cases(base_jobs)
    use_cache = not (
        a.no_cache
        or os.environ.get("HYDRA3_SANITIZER_NO_CACHE", "").lower() in ("1", "true", "yes")
    )
    ambient_env = _pkg._ambient_hydra_env() if use_cache else ()
    ext_weights_sig = _pkg._ext_weights_sig(repo) if use_cache else ""
    include_cutlass = _pkg._targets_hopper(caps, bdir)
    gpu_id = str(_pkg.active_gpu_selector()).strip()
    env_sig = (
        _pkg._san_env_sig(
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
    pending_shards, cached_cases, total_cases = _pkg.expand_shards(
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
    completed_jobs: list[_pkg.CompletedJob] = []
    # Phase 1: Persistent private MPS v3/v2 session with live NVML 2D VRAM+RAM-credit backfilling.
    _pkg._run_phase(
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
    _pkg._run_phase(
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
        summary = _pkg.format_resource_hog_summary(completed_jobs, prefix="[compute-sanitizer]")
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
