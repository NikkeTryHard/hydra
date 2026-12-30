#!/usr/bin/env python3
"""Run all Hydra3 static analysis, lint, typecheck, Rust, and script test gates in parallel."""

from __future__ import annotations

import concurrent.futures
import fcntl
import os
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path

from _mem_guard import ensure_mem_guarded_scope, read_effective_headroom_mib

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_MANIFEST = "native/bc/Cargo.toml"
RUST_CLIPPY_TARGET_DIR = "native/bc/target/clippy"


@dataclass(frozen=True, slots=True)
class CheckSpec:
    name: str
    cmd: list[str]
    env: dict[str, str] | None = None


def _find_shell_scripts() -> list[str]:
    """Match `find scripts hydra3_tpu legacy -maxdepth 3 ( -name *.sh -o -name *.slurm )`."""
    found: list[str] = []
    for rel_root in ("scripts", "hydra3_tpu", "legacy"):
        root = REPO_ROOT / rel_root
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            cur = Path(dirpath)
            depth = len(cur.relative_to(root).parts)
            if depth >= 2:
                dirnames.clear()
            for fname in filenames:
                if fname.endswith((".sh", ".slurm")):
                    found.append(str((cur / fname).relative_to(REPO_ROOT)))
    found.sort()
    return found


def _build_rust_test_check() -> CheckSpec:
    if shutil.which("cargo-nextest"):
        return CheckSpec(
            "rust-test",
            [
                "cargo",
                "nextest",
                "run",
                "--manifest-path",
                RUST_MANIFEST,
                "--no-fail-fast",
            ],
        )
    return CheckSpec(
        "rust-test",
        [
            "cargo",
            "test",
            "--manifest-path",
            RUST_MANIFEST,
            "--lib",
            "--tests",
            "--bins",
        ],
        env={"CARGO_TEST_FORCE": "1"},
    )


def _bounded_build_jobs() -> int:
    cpus = max(1, os.cpu_count() or 8)
    headroom_gib = max(1, read_effective_headroom_mib() // 1024)
    return max(1, min(cpus, 10, headroom_gib // 2))


def _prewarm_ctest_discovery(bdir: Path) -> None:
    """Serialize PRE_TEST discovery once so concurrent CTest queries never race `*_tests.cmake`."""
    if not (bdir / "CTestTestfile.cmake").is_file():
        return
    ctest_bin = shutil.which("ctest")
    if not ctest_bin:
        return
    lock_path = bdir / ".ctest_discovery.lock"
    with ExitStack() as stack:
        try:
            lock_f = stack.enter_context(open(lock_path, "a+", encoding="utf-8"))
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
        except OSError:
            stack.close()
        with suppress(OSError):
            subprocess.run(
                [ctest_bin, "--test-dir", str(bdir), "-N"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )


def _build_checks() -> list[CheckSpec]:
    py = sys.executable
    build_jobs = _bounded_build_jobs()
    shell_scripts = _find_shell_scripts()
    lint_shell_cmd = ["shellcheck", "-S", "warning", *shell_scripts] if shell_scripts else ["true"]
    return [
        CheckSpec(
            "lint-cpp",
            [
                "cmake",
                "--build",
                "build/hydra3",
                "-j",
                str(build_jobs),
                "--target",
                "hydra3_cppcheck",
                "hydra3_clang_tidy",
                "cppcheck",
            ],
        ),
        _build_rust_test_check(),
        CheckSpec(
            "rust-clippy",
            [
                "cargo",
                "clippy",
                "--manifest-path",
                RUST_MANIFEST,
                "--all-targets",
                "--target-dir",
                RUST_CLIPPY_TARGET_DIR,
                "--",
                "-D",
                "warnings",
            ],
        ),
        CheckSpec(
            "lint-tpu-cpp",
            [
                "cppcheck",
                "-j",
                "12",
                "--cppcheck-build-dir=build/cppcheck-tpu-cache",
                "--enable=warning,performance,portability",
                "--check-level=normal",
                "--std=c++23",
                "--error-exitcode=1",
                "--inline-suppr",
                "--quiet",
                "-U__CUDACC__",
                "-U__CUDA_ARCH__",
                "-D__AVX2__",
                "-D__SSE4_1__",
                "-D__SSSE3__",
                "-D__SSE2__",
                "-I",
                "hydra3_tpu/cpp",
                "-I",
                "mahcu/include",
                "hydra3_tpu/cpp",
            ],
        ),
        CheckSpec("typecheck", ["pyrefly", "check"]),
        CheckSpec(
            "rust-fmt",
            ["cargo", "fmt", "--manifest-path", RUST_MANIFEST, "--", "--check"],
        ),
        CheckSpec("hygiene", [py, "scripts/check_code_hygiene.py"]),
        CheckSpec("phase11-clean", [py, "scripts/check_phase11_clean.py", "--summary"]),
        CheckSpec(
            "lint",
            [
                "ruff",
                "check",
                "--cache-dir",
                ".ruff_cache/check",
                "scripts",
                "tests/engine_parity.py",
                "mahcu/tests",
                "mahcu/bench",
                "mahcu/tools",
                "hydra3_tpu",
                "hydra3_v8",
                ".githooks/pre-commit",
            ],
        ),
        CheckSpec(
            "format-check",
            [
                "ruff",
                "format",
                "--check",
                "--cache-dir",
                ".ruff_cache/format",
                "scripts",
                "tests/engine_parity.py",
                "mahcu/tests",
                "mahcu/bench",
                "mahcu/tools",
                "hydra3_tpu",
                "hydra3_v8",
                ".githooks/pre-commit",
            ],
        ),
        CheckSpec("lint-shell", lint_shell_cmd),
        CheckSpec(
            "lint-toml",
            ["taplo", "check", "pyproject.toml", RUST_MANIFEST, ".cargo/config.toml"],
        ),
        CheckSpec("test-scripts", [py, "-m", "pytest", "-q", "scripts/cluster", "legacy/cluster"]),
    ]


def _run_one(check: CheckSpec) -> tuple[str, int, float, str]:
    t0 = time.monotonic()
    env = {**os.environ, **check.env} if check.env else None
    try:
        res = subprocess.run(
            check.cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        return check.name, 127, time.monotonic() - t0, str(exc)
    return check.name, res.returncode, time.monotonic() - t0, res.stdout or ""


def main() -> int:
    ensure_mem_guarded_scope(sys.argv, label="lint-all")
    (REPO_ROOT / "build" / "cppcheck-tpu-cache").mkdir(parents=True, exist_ok=True)
    checks = _build_checks()
    initial_checks = [c for c in checks if c.name != "test-scripts"]
    deferred_checks = [c for c in checks if c.name == "test-scripts"]
    has_lint_cpp = any(c.name == "lint-cpp" for c in initial_checks)
    max_workers = min(len(checks), max(4, (os.cpu_count() or 8) // 2))
    t_start = time.monotonic()
    results: list[tuple[str, int, float, str]] = []
    deferred_submitted = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        pending: set[concurrent.futures.Future[tuple[str, int, float, str]]] = {
            pool.submit(_run_one, check) for check in initial_checks
        }
        if not has_lint_cpp and deferred_checks:
            _prewarm_ctest_discovery(REPO_ROOT / "build" / "hydra3")
            for check in deferred_checks:
                pending.add(pool.submit(_run_one, check))
            deferred_submitted = True
        while pending:
            done, pending = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED
            )
            for fut in done:
                name, rc, dt, out = fut.result()
                results.append((name, rc, dt, out))
                tag = "PASS" if rc == 0 else f"FAIL(rc={rc})"
                print(f"[lint-all] {tag:<12} {name:<14} ({dt:.2f}s)", flush=True)
                if name == "lint-cpp" and deferred_checks and not deferred_submitted:
                    _prewarm_ctest_discovery(REPO_ROOT / "build" / "hydra3")
                    for check in deferred_checks:
                        pending.add(pool.submit(_run_one, check))
                    deferred_submitted = True

    failed = [(name, rc, out) for name, rc, _, out in results if rc != 0]
    wall = time.monotonic() - t_start
    if failed:
        for name, rc, out in sorted(failed):
            print(f"\n[lint-all] FAILURE OUTPUT: {name} (rc={rc})", file=sys.stderr)
            print(out.rstrip(), file=sys.stderr)
        print(
            f"[lint-all] FAILED ({len(failed)}/{len(checks)} checks failed in {wall:.2f}s)",
            file=sys.stderr,
        )
        return 1
    print(f"[lint-all] ALL {len(checks)}/{len(checks)} CHECKS PASSED in {wall:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
