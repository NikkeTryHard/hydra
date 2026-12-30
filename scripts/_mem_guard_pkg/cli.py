"""CLI entrypoint and signal-forwarding command execution for the live-RAM memory guard."""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import sys
from contextlib import suppress

from .guard import (
    ALT_GUARD_ACTIVE_ENV,
    GUARD_ACTIVE_ENV,
    MIN_BUDGET_MIB,
    NO_GUARD_ENV,
    OOM_SCORE_ADJ_DEFAULT,
    RESERVE_GIB_ENV,
    _build_guarded_cmd_with_max,
    _resolve_reserve_mib,
    is_mem_guard_active,
    raise_oom_score_adj,
)


def _normalize_exit_code(rc: int) -> int:
    """Convert negative subprocess signal return codes to POSIX 128 + signum (e.g. -9 -> 137)."""
    return 128 - rc if rc < 0 else rc


def _run_forwarding_signals(cmd: list[str], env: dict[str, str]) -> int:
    """Run `cmd` forwarding SIGTERM/SIGINT so terminating the wrapper never orphans scope jobs."""
    try:
        proc = subprocess.Popen(cmd, env=env)
    except FileNotFoundError:
        print(f"ERROR: [mem-guard] command not found: {cmd[0]}", file=sys.stderr, flush=True)
        return 127
    except PermissionError:
        print(f"ERROR: [mem-guard] permission denied: {cmd[0]}", file=sys.stderr, flush=True)
        return 126

    prev_handlers: dict[int, object] = {}

    def _forward(signum: int, _frame: object) -> None:
        with suppress(ProcessLookupError, OSError):
            proc.send_signal(signum)

    for sig in (signal.SIGTERM, signal.SIGINT):
        with suppress(ValueError, OSError):
            prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, _forward)
    try:
        while True:
            try:
                rc = proc.wait()
                return _normalize_exit_code(rc)
            except KeyboardInterrupt:
                with suppress(ProcessLookupError, OSError):
                    proc.send_signal(signal.SIGINT)
    finally:
        for sig, prev in prev_handlers.items():
            with suppress(ValueError, OSError):
                signal.signal(sig, prev)  # type: ignore[arg-type]


def _exec_or_run(cmd: list[str], env: dict[str, str], *, allow_exec: bool) -> int:
    if allow_exec:
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            os.execvpe(cmd[0], cmd, env)
        except FileNotFoundError:
            print(f"ERROR: [mem-guard] command not found: {cmd[0]}", file=sys.stderr, flush=True)
            return 127
        except PermissionError:
            print(f"ERROR: [mem-guard] permission denied: {cmd[0]}", file=sys.stderr, flush=True)
            return 126
    return _run_forwarding_signals(cmd, env)


def main(argv: list[str] | None = None, *, allow_exec: bool = False) -> int:
    ap = argparse.ArgumentParser(
        description="Run a command inside a live-RAM-calibrated systemd user scope (OOM-safe)."
    )
    ap.add_argument(
        "--reserve-gib",
        type=float,
        default=None,
        help="Desktop RAM headroom to keep free in GiB (default: ~13%% of RAM, clamped 5-10 GiB).",
    )
    ap.add_argument(
        "--swap-max",
        default=None,
        help="Cgroup MemorySwapMax value (default: 0 to prevent swap thrashing).",
    )
    ap.add_argument(
        "--swap-max-gib",
        type=float,
        default=None,
        help="Max swap GiB allowed for this scope (compatibility alias for --swap-max).",
    )
    ap.add_argument(
        "--oom-adj",
        type=int,
        default=OOM_SCORE_ADJ_DEFAULT,
        help=f"Process oom_score_adj (default: {OOM_SCORE_ADJ_DEFAULT}).",
    )
    ap.add_argument(
        "--min-budget-mib",
        type=int,
        default=MIN_BUDGET_MIB,
        help=f"Minimum MemoryMax floor in MiB when host RAM allows (default: {MIN_BUDGET_MIB}).",
    )
    ap.add_argument("--label", default="cli", help="Short label for systemd scope description.")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (prefix with --).")
    args = ap.parse_args(argv)
    cmd = list(args.cmd)
    while cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("missing command after --")

    if args.swap_max is not None and args.swap_max_gib is not None:
        ap.error("--swap-max and --swap-max-gib are mutually exclusive")
    if args.reserve_gib is not None and not (
        math.isfinite(args.reserve_gib) and args.reserve_gib > 0.0
    ):
        ap.error("--reserve-gib must be a finite positive number")
    if args.swap_max_gib is not None and not (
        math.isfinite(args.swap_max_gib) and args.swap_max_gib >= 0.0
    ):
        ap.error("--swap-max-gib must be a finite non-negative number")
    if not (-1000 <= args.oom_adj <= 1000):
        ap.error("--oom-adj must be between -1000 and 1000")
    if args.min_budget_mib < 1024:
        ap.error("--min-budget-mib must be at least 1024")

    raise_oom_score_adj(args.oom_adj)
    reserve_mib = _resolve_reserve_mib(None, args.reserve_gib)
    env = {**os.environ}
    if args.reserve_gib is not None:
        env[RESERVE_GIB_ENV] = f"{args.reserve_gib:.3f}"
    if os.environ.get(NO_GUARD_ENV, "").lower() in ("1", "true", "yes") or is_mem_guard_active():
        return _exec_or_run(cmd, env, allow_exec=allow_exec)
    try:
        wrapped, note, mem_max_mib, uses_scope = _build_guarded_cmd_with_max(
            cmd,
            label=args.label,
            reserve_mib=reserve_mib,
            swap_max=args.swap_max,
            swap_max_gib=args.swap_max_gib,
            oom_score_adj=args.oom_adj,
            min_budget_mib=args.min_budget_mib,
        )
    except RuntimeError as exc:
        print(f"ERROR: [mem-guard] {exc}", file=sys.stderr, flush=True)
        return 2
    if uses_scope:
        env[GUARD_ACTIVE_ENV] = "1"
        env[ALT_GUARD_ACTIVE_ENV] = "1"
        env["HYDRA3_MEM_GUARD_MAX_MIB"] = str(mem_max_mib)
    print(note, flush=True)
    return _exec_or_run(wrapped, env, allow_exec=allow_exec)
