#!/usr/bin/env python3
"""Dynamic live-RAM cgroup v2 user-scope OOM guard for heavy builds, tests, and sanitizers.

Reads live `/proc/meminfo` (`MemTotal`, `MemAvailable`), reserves desktop/session headroom
(default ~8 GiB on 62 GiB hosts, clamped to 5-10 GiB, overrideable via `--reserve-gib` /
`HYDRA3_MEM_RESERVE_GIB` / `HYDRA3_MEM_HEADROOM_MIB`), raises `/proc/self/oom_score_adj` to 900
(inherited by all children so any OOM kills the job before desktop/session processes at
oom_score_adj=200), and wraps commands inside a transient `systemd-run --user --scope` with
`MemoryAccounting=yes`, `MemoryMax`, `MemoryHigh`, `MemorySwapMax=0`, `OOMPolicy=kill`, and
`--expand-environment=no`.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import signal
import subprocess
import sys
from contextlib import suppress
from pathlib import Path

GUARD_ACTIVE_ENV = "HYDRA3_MEM_GUARD_ACTIVE"
ALT_GUARD_ACTIVE_ENV = "HYDRA3_IN_MEM_GUARD"
NO_GUARD_ENV = "HYDRA3_NO_MEM_GUARD"
HEADROOM_ENV = "HYDRA3_MEM_HEADROOM_MIB"
RESERVE_GIB_ENV = "HYDRA3_MEM_RESERVE_GIB"
SWAP_MAX_GIB_ENV = "HYDRA3_MEM_SWAP_MAX_GIB"
SHARED_SLICE = "hydra3-jobs.slice"
OOM_SCORE_ADJ_DEFAULT = 900
MIN_BUDGET_MIB = 4096

# Compatibility aliases for callers expecting the main-branch constant names.
ENV_ACTIVE = ALT_GUARD_ACTIVE_ENV
ENV_RESERVE_GIB = RESERVE_GIB_ENV
ENV_SWAP_MAX_GIB = SWAP_MAX_GIB_ENV
ENV_DISABLE = NO_GUARD_ENV
DEFAULT_RESERVE_GIB = 8.0
DEFAULT_SWAP_MAX_GIB = 0.0


def is_mem_guard_active() -> bool:
    """Return True if already running inside a memory-guarded scope."""
    return os.environ.get(GUARD_ACTIVE_ENV) == "1" or os.environ.get(ALT_GUARD_ACTIVE_ENV) == "1"


def read_meminfo_mib() -> tuple[int, int]:
    """Return (MemTotal_MiB, MemAvailable_MiB) from /proc/meminfo."""
    total_kib = 0
    avail_kib = 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    total_kib = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kib = int(line.split()[1])
    except (OSError, ValueError):
        pass
    total_mib = total_kib // 1024 if total_kib > 0 else 16384
    avail_mib = avail_kib // 1024 if avail_kib > 0 else max(4096, total_mib // 2)
    return total_mib, avail_mib


def current_cgroup_mem_max_mib() -> int | None:
    """Return tightest active cgroup v2 `memory.max` in MiB across ancestors, or None."""
    try:
        cg_text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        cg_rel = ""
        for line in cg_text.splitlines():
            if line.startswith("0::"):
                cg_rel = line[3:].strip().lstrip("/")
                break
        if not cg_rel:
            return None
        cg_root = Path("/sys/fs/cgroup")
        cur_dir = cg_root / cg_rel
        best: int | None = None
        while True:
            max_p = cur_dir / "memory.max"
            if max_p.is_file():
                max_raw = max_p.read_text(encoding="utf-8").strip()
                if max_raw and max_raw != "max":
                    mib = int(max_raw) // (1024 * 1024)
                    best = mib if best is None else min(best, mib)
            if cur_dir == cg_root or cur_dir.parent == cur_dir:
                break
            cur_dir = cur_dir.parent
        return best
    except (OSError, ValueError):
        return None


def read_cgroup_headroom_mib() -> int | None:
    """Return tightest cgroup v2 memory headroom (memory.max - memory.current) in MiB across ancestors."""
    try:
        cg_text = Path("/proc/self/cgroup").read_text(encoding="utf-8")
        cg_rel = ""
        for line in cg_text.splitlines():
            if line.startswith("0::"):
                cg_rel = line[3:].strip().lstrip("/")
                break
        if not cg_rel:
            return None
        cg_root = Path("/sys/fs/cgroup")
        cur_dir = cg_root / cg_rel
        min_headroom: int | None = None
        while True:
            max_p = cur_dir / "memory.max"
            cur_p = cur_dir / "memory.current"
            if max_p.is_file() and cur_p.is_file():
                max_raw = max_p.read_text(encoding="utf-8").strip()
                if max_raw and max_raw != "max":
                    cur_raw = cur_p.read_text(encoding="utf-8").strip()
                    hr = max(0, (int(max_raw) - int(cur_raw)) // (1024 * 1024))
                    min_headroom = hr if min_headroom is None else min(min_headroom, hr)
            if cur_dir == cg_root or cur_dir.parent == cur_dir:
                break
            cur_dir = cur_dir.parent
        return min_headroom
    except (OSError, ValueError):
        return None


def read_effective_headroom_mib(reserve_mib: int | None = None) -> int:
    """Return effective usable RAM headroom (MiB) bounded by both host reserve and cgroup v2 cap."""
    total_mib, avail_mib = read_meminfo_mib()
    res_mib = default_reserve_mib(total_mib) if reserve_mib is None else max(2048, reserve_mib)
    host_headroom = max(0, avail_mib - res_mib)
    cg_headroom = read_cgroup_headroom_mib()
    if cg_headroom is not None:
        return min(host_headroom, cg_headroom)
    return host_headroom


def default_reserve_mib(total_mib: int | None = None) -> int:
    """Compute desktop breathing-room reserve in MiB (default 5-10 GiB scaled by host RAM)."""
    gib_val = os.environ.get(RESERVE_GIB_ENV, "").strip()
    if gib_val:
        with suppress(ValueError, OverflowError):
            parsed = float(gib_val)
            if math.isfinite(parsed) and parsed > 0.0:
                return max(2048, int(parsed * 1024.0))
    env_val = os.environ.get(HEADROOM_ENV, "").strip()
    if env_val:
        with suppress(ValueError, OverflowError):
            return max(2048, int(env_val))
    if total_mib is None:
        total_mib, _ = read_meminfo_mib()
    # ~13% of host RAM clamped to [5 GiB, 10 GiB] (~8 GiB on a 62 GiB workstation).
    return max(5120, min(10240, total_mib // 8))


def compute_scope_limits_mib(
    reserve_mib: int | None = None,
    min_limit_mib: int = MIN_BUDGET_MIB,
) -> tuple[int, int, int, int]:
    """Return (avail_mib, reserve_mib, mem_high_mib, mem_max_mib) from live RAM & cgroup caps.

    Raises RuntimeError if live MemAvailable (or ancestor cgroup headroom) cannot satisfy
    reserve + min_limit_mib so heavy workloads never breach the workstation desktop reserve.
    """
    total_mib, avail_mib = read_meminfo_mib()
    res_mib = default_reserve_mib(total_mib) if reserve_mib is None else max(2048, reserve_mib)
    host_budget_mib = avail_mib - res_mib
    cg_headroom_mib = read_cgroup_headroom_mib()
    budget_mib = (
        min(host_budget_mib, cg_headroom_mib) if cg_headroom_mib is not None else host_budget_mib
    )
    if budget_mib < min_limit_mib:
        cg_note = (
            f", cgroup_headroom={cg_headroom_mib / 1024.0:.1f}GiB"
            if cg_headroom_mib is not None
            else ""
        )
        raise RuntimeError(
            f"Refusing to start heavy job: MemAvailable={avail_mib / 1024.0:.1f}GiB{cg_note} is "
            f"too low to preserve reserve={res_mib / 1024.0:.1f}GiB + "
            f"min_budget={min_limit_mib / 1024.0:.1f}GiB "
            f"(usable={budget_mib / 1024.0:.1f}GiB; set {NO_GUARD_ENV}=1 or adjust "
            "--reserve-gib/--min-budget-mib only if intentional)."
        )
    mem_max_mib = budget_mib
    mem_high_mib = max(1024, mem_max_mib - min(2048, max(512, mem_max_mib // 10)))
    return avail_mib, res_mib, mem_high_mib, mem_max_mib


def raise_oom_score_adj(score: int = OOM_SCORE_ADJ_DEFAULT) -> int | None:
    """Raise current process oom_score_adj (never lowers); inherited by child processes."""
    path = Path("/proc/self/oom_score_adj")
    try:
        cur = int(path.read_text(encoding="utf-8").strip())
        if cur >= score:
            return cur
        path.write_text(str(score), encoding="utf-8")
        return score
    except (OSError, ValueError):
        return None


def _resolve_reserve_mib(reserve_mib: int | None, reserve_gib: float | None) -> int | None:
    if reserve_mib is not None:
        return reserve_mib
    if reserve_gib is None:
        return None
    if not (math.isfinite(reserve_gib) and reserve_gib > 0.0):
        raise ValueError("reserve_gib must be a finite positive number")
    return max(2048, round(reserve_gib * 1024.0))


def _resolve_swap_max(swap_max: str | None, swap_max_gib: float | None) -> str:
    if swap_max is not None:
        return swap_max
    if swap_max_gib is not None:
        if not (math.isfinite(swap_max_gib) and swap_max_gib >= 0.0):
            raise ValueError("swap_max_gib must be a finite non-negative number")
        mib = round(swap_max_gib * 1024.0)
        return f"{mib}M" if mib > 0 else "0"
    env_swap = os.environ.get(SWAP_MAX_GIB_ENV, "").strip()
    if env_swap:
        with suppress(ValueError, OverflowError):
            parsed = float(env_swap)
            if math.isfinite(parsed) and parsed > 0.0:
                return f"{round(parsed * 1024.0)}M"
    return "0"


def _slice_cgroup_dir(slice_name: str = SHARED_SLICE) -> Path:
    """Resolve the systemd cgroup v2 directory for a (possibly hyphenated) user slice."""
    uid = os.getuid()
    base = Path(f"/sys/fs/cgroup/user.slice/user-{uid}.slice/user@{uid}.service")
    stem = slice_name.removesuffix(".slice")
    parts = [p for p in stem.split("-") if p]
    cur = base
    for idx in range(len(parts)):
        cur = cur / ("-".join(parts[: idx + 1]) + ".slice")
    return cur


def _read_slice_current_mib(slice_name: str = SHARED_SLICE) -> int:
    """Return current combined memory usage (MiB) of the shared systemd user slice, or 0."""
    cur_p = _slice_cgroup_dir(slice_name) / "memory.current"
    try:
        raw = cur_p.read_text(encoding="utf-8").strip()
        return max(0, int(raw) // (1024 * 1024))
    except (OSError, ValueError):
        return 0


def _configure_shared_slice_cap(
    mem_max_mib: int,
    swap_spec: str,
    slice_name: str = SHARED_SLICE,
) -> int:
    """Apply combined runtime cap to SHARED_SLICE so concurrent guarded jobs cannot double-spend."""
    slice_cur_mib = _read_slice_current_mib(slice_name)
    slice_max_mib = max(slice_cur_mib + mem_max_mib, slice_cur_mib + 1024)
    cg_max_mib = current_cgroup_mem_max_mib()
    if cg_max_mib is not None:
        slice_max_mib = min(slice_max_mib, cg_max_mib)
    slice_max_mib = max(mem_max_mib, slice_max_mib)
    slice_high_mib = max(1024, slice_max_mib - min(2048, max(512, slice_max_mib // 10)))
    sctl = shutil.which("systemctl")
    if sctl:
        with suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(
                [
                    sctl,
                    "--user",
                    "set-property",
                    "--runtime",
                    slice_name,
                    "MemoryAccounting=yes",
                    f"MemoryMax={slice_max_mib}M",
                    f"MemoryHigh={slice_high_mib}M",
                    f"MemorySwapMax={swap_spec}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
    return slice_max_mib


def _probe_systemd_user_scope() -> tuple[str | None, bool]:
    """Return (systemd_run_path, supports_expand_environment_no)."""
    srun = shutil.which("systemd-run")
    if not srun:
        return None, False
    if not os.environ.get("XDG_RUNTIME_DIR") and not Path(f"/run/user/{os.getuid()}/bus").exists():
        return None, False
    base_props = [
        "--user",
        "--scope",
        f"--slice={SHARED_SLICE}",
        "--quiet",
        "--collect",
        "-p",
        "MemoryAccounting=yes",
        "-p",
        "MemoryMax=1024M",
        "-p",
        "MemoryHigh=512M",
        "-p",
        "MemorySwapMax=0",
        "-p",
        "OOMPolicy=kill",
    ]
    for with_no_expand in (True, False):
        cmd = [
            srun,
            *base_props,
            *(["--expand-environment=no"] if with_no_expand else []),
            "--",
            "/bin/true",
        ]
        try:
            probe = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None, False
        if probe.returncode == 0:
            return srun, with_no_expand
    return None, False


def _build_guarded_cmd_with_max(
    cmd: list[str],
    *,
    label: str = "hydra3-job",
    reserve_mib: int | None = None,
    reserve_gib: float | None = None,
    swap_max: str | None = None,
    swap_max_gib: float | None = None,
    oom_score_adj: int = OOM_SCORE_ADJ_DEFAULT,
    min_budget_mib: int = MIN_BUDGET_MIB,
) -> tuple[list[str], str, int, bool]:
    res_override = _resolve_reserve_mib(reserve_mib, reserve_gib)
    swap_spec = _resolve_swap_max(swap_max, swap_max_gib)
    avail_mib, res_mib, mem_high_mib, mem_max_mib = compute_scope_limits_mib(
        res_override, min_limit_mib=min_budget_mib
    )
    inner = list(cmd)
    choom = shutil.which("choom")
    if choom:
        inner = [choom, "-n", str(oom_score_adj), "--", *inner]
        oom_note = f"oom_score_adj={oom_score_adj} (choom)"
    else:
        oom_note = f"oom_score_adj={oom_score_adj} (no choom)"

    srun, no_expand = _probe_systemd_user_scope()
    if srun is None:
        note = (
            f"[mem-guard] {label}: systemd --user scope unavailable "
            f"(avail={avail_mib / 1024:.1f}GiB, {oom_note})"
        )
        return inner, note, mem_max_mib, False

    slice_max_mib = _configure_shared_slice_cap(mem_max_mib, swap_spec)
    unit_desc = f"Hydra3 memory-guarded {label}"
    wrapped = [
        srun,
        "--user",
        "--scope",
        f"--slice={SHARED_SLICE}",
        "--quiet",
        "--collect",
        f"--description={unit_desc}",
        *(["--expand-environment=no"] if no_expand else []),
        "-p",
        "MemoryAccounting=yes",
        "-p",
        f"MemoryMax={mem_max_mib}M",
        "-p",
        f"MemoryHigh={mem_high_mib}M",
        "-p",
        f"MemorySwapMax={swap_spec}",
        "-p",
        "OOMPolicy=kill",
        "--",
        *inner,
    ]
    note = (
        f"[mem-guard] {label}: avail={avail_mib / 1024:.1f}GiB reserve={res_mib / 1024:.1f}GiB -> "
        f"MemoryMax={mem_max_mib / 1024:.1f}GiB MemoryHigh={mem_high_mib / 1024:.1f}GiB "
        f"slice={SHARED_SLICE}({slice_max_mib / 1024:.1f}GiB) "
        f"MemorySwapMax={swap_spec} {oom_note}"
    )
    return wrapped, note, mem_max_mib, True


def build_guarded_cmd(
    cmd: list[str],
    *,
    label: str = "hydra3-job",
    reserve_mib: int | None = None,
    reserve_gib: float | None = None,
    swap_max: str | None = None,
    swap_max_gib: float | None = None,
    oom_score_adj: int = OOM_SCORE_ADJ_DEFAULT,
    min_budget_mib: int = MIN_BUDGET_MIB,
) -> tuple[list[str], str]:
    """Wrap `cmd` in `systemd-run --user --scope --collect` + `choom` calibrated to live RAM."""
    wrapped, note, _mem_max_mib, _uses_scope = _build_guarded_cmd_with_max(
        cmd,
        label=label,
        reserve_mib=reserve_mib,
        reserve_gib=reserve_gib,
        swap_max=swap_max,
        swap_max_gib=swap_max_gib,
        oom_score_adj=oom_score_adj,
        min_budget_mib=min_budget_mib,
    )
    return wrapped, note


def ensure_mem_guarded_scope(
    argv: list[str] | None = None,
    *,
    label: str = "hydra3-job",
    reserve_mib: int | None = None,
    reserve_gib: float | None = None,
    swap_max: str | None = None,
    swap_max_gib: float | None = None,
    oom_score_adj: int = OOM_SCORE_ADJ_DEFAULT,
    min_budget_mib: int = MIN_BUDGET_MIB,
) -> None:
    """Re-exec the current Python script inside a memory-guarded user scope (idempotent)."""
    raise_oom_score_adj(oom_score_adj)
    if os.environ.get(NO_GUARD_ENV, "").lower() in ("1", "true", "yes"):
        return
    if is_mem_guard_active():
        return

    res_override = _resolve_reserve_mib(reserve_mib, reserve_gib)
    cmd = [sys.executable, *(sys.argv if argv is None else argv)]
    try:
        wrapped, note, mem_max_mib, uses_scope = _build_guarded_cmd_with_max(
            cmd,
            label=label,
            reserve_mib=res_override,
            swap_max=swap_max,
            swap_max_gib=swap_max_gib,
            oom_score_adj=oom_score_adj,
            min_budget_mib=min_budget_mib,
        )
    except RuntimeError as exc:
        print(f"ERROR: [mem-guard] {exc}", file=sys.stderr, flush=True)
        raise SystemExit(2) from exc
    print(note, flush=True)
    if not uses_scope:
        return
    os.environ[GUARD_ACTIVE_ENV] = "1"
    os.environ[ALT_GUARD_ACTIVE_ENV] = "1"
    os.environ["HYDRA3_MEM_GUARD_MAX_MIB"] = str(mem_max_mib)
    if res_override is not None:
        os.environ[RESERVE_GIB_ENV] = f"{res_override / 1024.0:.3f}"
    os.execv(wrapped[0], wrapped)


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


if __name__ == "__main__":
    raise SystemExit(main(allow_exec=True))
