#!/usr/bin/env python3
"""Run ctest in parallel under CUDA MPS inside a live-RAM-calibrated systemd user scope.

Supports exact compiler-dependency affected-only testing via `--affected [GIT_REF]` (or
`HYDRA3_AFFECTED=1|<ref>`), which resolves affected binaries from Git diff + Ninja's
`.ninja_deps`/`build.ninja` graph, builds only those targets when `--build` is passed, and
fails safe to the full suite on build-config, asset, harness, or unindexed header changes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

from _affected_tests import build_ctest_regex, find_repo_root, resolve_affected_ctests
from _mem_guard import ensure_mem_guarded_scope
from _mps import apply_fast_cuda_env, mps_session


def _build_targets(build_dir: str, targets: list[str] | None, jobs: int) -> int:
    if not os.path.isfile(os.path.join(build_dir, "build.ninja")):
        print(
            f"ERROR: {build_dir}/build.ninja not found (run `pixi run configure` first)",
            file=sys.stderr,
        )
        return 2
    if targets is None:
        cmd = ["cmake", "--build", build_dir, "-j", str(max(1, jobs))]
    elif not targets:
        return 0
    else:
        cmd = ["ninja", "-C", build_dir, "-j", str(max(1, jobs)), *targets]
    return subprocess.run(cmd, check=False).returncode


def _extract_user_regex(extra: list[str]) -> tuple[list[str], str | None]:
    """Pop any `-R` / `--tests-regex` from forwarded CTest args so `--affected` can intersect it."""
    rest: list[str] = []
    user_rx: str | None = None
    idx = 0
    while idx < len(extra):
        tok = extra[idx]
        if tok in ("-R", "--tests-regex") and idx + 1 < len(extra):
            user_rx = extra[idx + 1]
            idx += 2
            continue
        if tok.startswith("--tests-regex="):
            user_rx = tok.split("=", 1)[1]
            idx += 1
            continue
        if tok.startswith("-R") and len(tok) > 2:
            user_rx = tok[2:]
            idx += 1
            continue
        rest.append(tok)
        idx += 1
    return rest, user_rx


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ctest in parallel under CUDA MPS.")
    ap.add_argument("build_dir")
    ap.add_argument("resource_spec_file")
    ap.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 8)
    ap.add_argument(
        "--build",
        action="store_true",
        help="Build test targets (or only affected targets with --affected) before running ctest",
    )
    ap.add_argument(
        "--affected",
        nargs="?",
        const="auto",
        default=None,
        metavar="GIT_REF",
        help="Run only CTests affected by current git diff (or diff vs GIT_REF)",
    )
    raw_argv = [arg for arg in sys.argv[1:] if arg != "--"]
    args, extra = ap.parse_known_args(raw_argv)
    ensure_mem_guarded_scope(sys.argv, label="test-fast")

    bdir = os.path.abspath(args.build_dir)
    affected_ref = args.affected
    if affected_ref is None:
        env_aff = os.environ.get("HYDRA3_AFFECTED", "").strip()
        if env_aff and env_aff.lower() not in ("0", "false", "no", "off"):
            affected_ref = env_aff

    ctest_extra = list(extra)
    if affected_ref is not None:
        repo = find_repo_root(os.path.dirname(os.path.abspath(__file__)))
        plan = resolve_affected_ctests(
            repo,
            bdir,
            None if affected_ref == "auto" else affected_ref,
            auto_rebuild_rust=args.build,
        )
        print(
            f"[test-fast] affected ({plan.diff_label}, {len(plan.changed_files)} changed): "
            f"{plan.reason}",
            flush=True,
        )
        if args.build:
            targets = None if plan.run_all else sorted(plan.affected_bins)
            rc = _build_targets(bdir, targets, args.jobs)
            if rc != 0:
                return rc
            if not plan.run_all and targets:
                # Re-resolve after Ninja refreshes .ninja_deps in case an edited header added includes.
                plan2 = resolve_affected_ctests(
                    repo,
                    bdir,
                    None if affected_ref == "auto" else affected_ref,
                    auto_rebuild_rust=False,
                )
                if plan2.run_all:
                    rc = _build_targets(bdir, None, args.jobs)
                    if rc != 0:
                        return rc
                    plan = plan2
                else:
                    extra_bins = sorted(plan2.affected_bins - plan.affected_bins)
                    if extra_bins:
                        rc = _build_targets(bdir, extra_bins, args.jobs)
                        if rc != 0:
                            return rc
                    plan = plan2
        if not plan.run_all:
            ctest_extra, user_rx = _extract_user_regex(ctest_extra)
            selected = list(plan.affected_ctests)
            if user_rx is not None:
                try:
                    compiled = re.compile(user_rx)
                except re.error as exc:
                    print(
                        f"ERROR: [test-fast] invalid -R regex {user_rx!r}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 2
                selected = [name for name in selected if compiled.search(name)]
            if not selected:
                if user_rx is not None:
                    print(
                        f"ERROR: [test-fast] -R {user_rx!r} matched 0 affected CTests "
                        f"(out of {len(plan.affected_ctests)} affected)",
                        file=sys.stderr,
                        flush=True,
                    )
                    return 8
                extra_suites: list[str] = []
                if plan.affected_script_tests:
                    extra_suites.append("pixi run test-scripts")
                if plan.affected_tpu_tests or plan.affected_tpu_host:
                    extra_suites.append("pixi run test-tpu")
                if extra_suites:
                    print(
                        "[test-fast] 0 CTests affected by diff "
                        f"(non-CTest checks affected: {', '.join(extra_suites)}; "
                        "run `pixi run check-all --affected`).",
                        flush=True,
                    )
                else:
                    print("[test-fast] 0 CTests affected by diff — skipping cleanly.", flush=True)
                return 0
            if user_rx is not None or len(selected) < plan.total_ctests:
                ctest_extra.extend(["--no-tests=error", "-R", build_ctest_regex(selected)])
    elif args.build:
        rc = _build_targets(bdir, None, args.jobs)
        if rc != 0:
            return rc

    if not any(tok == "--no-tests" or tok.startswith("--no-tests=") for tok in ctest_extra):
        ctest_extra.append("--no-tests=error")

    # Lossless cold-start acceleration for short-lived GPU test processes:
    # skip 144-launch/192-MiB cold SM120 cuBLASLt autotune sweeps and use fast cuBLAS probes.
    apply_fast_cuda_env(os.environ)
    os.environ.setdefault("HYDRA3_DISABLE_LT_AUTOTUNE", "1")
    os.environ.setdefault("HYDRA3_CUBLAS_FAST_PROBE", "1")
    cmd = [
        "ctest",
        "--output-on-failure",
        "--progress",
        "-j",
        str(max(1, args.jobs)),
        "--resource-spec-file",
        os.path.abspath(args.resource_spec_file),
        *ctest_extra,
    ]
    with mps_session():
        return subprocess.run(cmd, check=False, cwd=bdir).returncode


if __name__ == "__main__":
    raise SystemExit(main())
