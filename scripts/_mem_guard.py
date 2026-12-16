#!/usr/bin/env python3
"""Dynamic RAM-aware systemd user-scope OOM guard for heavy local workstation workloads.

Prevents heavy local builds, tests, compute-sanitizer shards, evals, or JAX/Python jobs
from exhausting workstation RAM + swap and triggering a global OOM kill of the desktop
session, browser, PipeWire, ClearML, or `hydra3-riichi-dev.service`.

How it works:
1. Reads live `MemAvailable`, `MemTotal`, and `SwapFree` from `/proc/meminfo`.
2. Always reserves a desktop breathing-room floor (default `8.0 GiB`, configurable via
   `--reserve-gib` or `HYDRA3_MEM_RESERVE_GIB`, within the 5–10 GiB workstation guideline)
   without artificially over-constraining when abundant RAM is free.
3. Re-execs (or launches) the command inside a `systemd-run --user --scope` cgroup v2 unit
   with `MemoryAccounting=yes`, `MemoryHigh`, `MemoryMax`, `MemorySwapMax`, and
   `choom -n 900` (`oom_score_adj = +900`) so any memory blowup kills ONLY this job scope.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ENV_ACTIVE = "HYDRA3_IN_MEM_GUARD"
ENV_RESERVE_GIB = "HYDRA3_MEM_RESERVE_GIB"
ENV_SWAP_MAX_GIB = "HYDRA3_MEM_SWAP_MAX_GIB"
ENV_DISABLE = "HYDRA3_NO_MEM_GUARD"
DEFAULT_RESERVE_GIB = 8.0
DEFAULT_SWAP_MAX_GIB = 4.0
MIN_BUDGET_MIB = 4096


def read_meminfo_mib() -> tuple[int, int, int]:
    """Return `(mem_total_mib, mem_avail_mib, swap_free_mib)` from `/proc/meminfo`."""
    vals: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                vals[parts[0][:-1]] = int(parts[1]) // 1024
    except OSError:
        return (0, 0, 0)
    return (
        vals.get("MemTotal", 0),
        vals.get("MemAvailable", 0),
        vals.get("SwapFree", 0),
    )


def current_cgroup_mem_max_mib() -> int | None:
    """Return active cgroup v2 `memory.max` in MiB if capped, else `None`."""
    try:
        cg_lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
        rel = ""
        for ln in cg_lines:
            if ln.startswith("0::"):
                rel = ln[3:].strip()
                break
        if not rel:
            return None
        cur = Path("/sys/fs/cgroup") / rel.lstrip("/")
        best: int | None = None
        for _ in range(16):
            mf = cur / "memory.max"
            if mf.is_file():
                txt = mf.read_text(encoding="utf-8").strip()
                if txt and txt != "max":
                    mib = int(txt) // (1024 * 1024)
                    best = mib if best is None else min(best, mib)
            if cur == Path("/sys/fs/cgroup"):
                break
            cur = cur.parent
        return best
    except OSError:
        return None
    except ValueError:
        return None


def compute_scope_limits(
    reserve_gib: float = DEFAULT_RESERVE_GIB,
    swap_max_gib: float = DEFAULT_SWAP_MAX_GIB,
    min_budget_mib: int = MIN_BUDGET_MIB,
) -> tuple[int, int, int, int]:
    """Compute `(mem_high_mib, mem_max_mib, swap_max_mib, mem_avail_mib)` dynamically.

    Raises `RuntimeError` if live available RAM is too low to preserve the desktop reserve.
    """
    _tot_mib, avail_mib, swap_free_mib = read_meminfo_mib()
    if avail_mib <= 0:
        raise RuntimeError("Cannot read MemAvailable from /proc/meminfo")
    reserve_mib = max(2048, round(reserve_gib * 1024.0))
    budget_mib = avail_mib - reserve_mib
    if budget_mib < min_budget_mib:
        raise RuntimeError(
            f"Refusing to start heavy job: MemAvailable={avail_mib / 1024.0:.1f} GiB is too low "
            f"to keep reserve={reserve_gib:.1f} GiB + min_budget={min_budget_mib / 1024.0:.1f} GiB."
        )
    mem_max_mib = budget_mib
    mem_high_mib = max(min_budget_mib - 1024, mem_max_mib - 2048)
    req_swap_mib = max(0, round(swap_max_gib * 1024.0))
    swap_cap_mib = min(req_swap_mib, max(1024, swap_free_mib // 4)) if req_swap_mib > 0 else 0
    return (mem_high_mib, mem_max_mib, swap_cap_mib, avail_mib)


def _systemd_user_available() -> bool:
    if not shutil.which("systemd-run"):
        return False
    return bool(os.environ.get("XDG_RUNTIME_DIR") or Path(f"/run/user/{os.getuid()}/bus").exists())


def build_guarded_cmd(
    cmd: list[str],
    *,
    reserve_gib: float = DEFAULT_RESERVE_GIB,
    swap_max_gib: float = DEFAULT_SWAP_MAX_GIB,
    oom_score_adj: int = 900,
    label: str = "hydra3-work",
    min_budget_mib: int = MIN_BUDGET_MIB,
) -> tuple[list[str], str]:
    """Wrap `cmd` inside a dynamically-sized systemd user scope + `choom` OOM score."""
    mem_high_mib, mem_max_mib, swap_max_mib, avail_mib = compute_scope_limits(
        reserve_gib=reserve_gib,
        swap_max_gib=swap_max_gib,
        min_budget_mib=min_budget_mib,
    )
    inner = list(cmd)
    choom = shutil.which("choom")
    if choom:
        inner = [choom, "-n", str(oom_score_adj), "--", *inner]

    if _systemd_user_available():
        wrapped = [
            "systemd-run",
            "--user",
            "--scope",
            "--quiet",
            "--collect",
            f"--description=Hydra3 OOM-guarded {label}",
            "-p",
            "MemoryAccounting=yes",
            "-p",
            f"MemoryHigh={mem_high_mib}M",
            "-p",
            f"MemoryMax={mem_max_mib}M",
            "-p",
            f"MemorySwapMax={swap_max_mib}M",
            "--",
            *inner,
        ]
        desc = (
            f"[mem-guard:{label}] scope MemoryHigh={mem_high_mib / 1024.0:.1f}GiB "
            f"MemoryMax={mem_max_mib / 1024.0:.1f}GiB MemorySwapMax={swap_max_mib / 1024.0:.1f}GiB "
            f"OOMScoreAdjust={oom_score_adj} (avail={avail_mib / 1024.0:.1f}GiB, "
            f"reserve={reserve_gib:.1f}GiB)"
        )
        return wrapped, desc

    desc = (
        f"[mem-guard:{label}] no systemd user bus; applying choom={oom_score_adj} only "
        f"(avail={avail_mib / 1024.0:.1f}GiB)"
    )
    return inner, desc


def ensure_mem_guarded_scope(
    *,
    reserve_gib: float | None = None,
    swap_max_gib: float | None = None,
    oom_score_adj: int = 900,
    label: str = "hydra3-work",
    min_budget_mib: int = MIN_BUDGET_MIB,
) -> None:
    """Re-exec the current Python process inside a bounded systemd user scope if not already capped."""
    if os.environ.get(ENV_DISABLE, "").lower() in ("1", "true", "yes"):
        return
    if os.environ.get(ENV_ACTIVE) == "1" or current_cgroup_mem_max_mib() is not None:
        return
    if not _systemd_user_available():
        return

    res_g = (
        reserve_gib
        if reserve_gib is not None
        else float(os.environ.get(ENV_RESERVE_GIB, str(DEFAULT_RESERVE_GIB)))
    )
    swp_g = (
        swap_max_gib
        if swap_max_gib is not None
        else float(os.environ.get(ENV_SWAP_MAX_GIB, str(DEFAULT_SWAP_MAX_GIB)))
    )
    wrapped, desc = build_guarded_cmd(
        [sys.executable, *sys.argv],
        reserve_gib=res_g,
        swap_max_gib=swp_g,
        oom_score_adj=oom_score_adj,
        label=label,
        min_budget_mib=min_budget_mib,
    )
    print(desc, flush=True)
    env = dict(os.environ)
    env[ENV_ACTIVE] = "1"
    env["HYDRA3_MEM_GUARD_MAX_MIB"] = str(compute_scope_limits(res_g, swp_g, min_budget_mib)[1])
    rc = subprocess.run(wrapped, env=env, check=False).returncode
    raise SystemExit(rc)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run any heavy command inside a dynamic RAM-aware systemd user scope."
    )
    ap.add_argument(
        "--reserve-gib",
        type=float,
        default=float(os.environ.get(ENV_RESERVE_GIB, str(DEFAULT_RESERVE_GIB))),
        help="GiB of RAM to keep free for desktop/OS/services (default: 8.0)",
    )
    ap.add_argument(
        "--swap-max-gib",
        type=float,
        default=float(os.environ.get(ENV_SWAP_MAX_GIB, str(DEFAULT_SWAP_MAX_GIB))),
        help="Max swap GiB allowed for this scope (default: 4.0)",
    )
    ap.add_argument("--oom-adj", type=int, default=900, help="oom_score_adj (default: 900)")
    ap.add_argument("--label", default="hydra3-cmd", help="Scope description label")
    ap.add_argument("--min-budget-mib", type=int, default=MIN_BUDGET_MIB)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        ap.error("Missing command after --")

    if os.environ.get(ENV_ACTIVE) == "1" or current_cgroup_mem_max_mib() is not None:
        return subprocess.run(cmd, check=False).returncode

    wrapped, desc = build_guarded_cmd(
        cmd,
        reserve_gib=args.reserve_gib,
        swap_max_gib=args.swap_max_gib,
        oom_score_adj=args.oom_adj,
        label=args.label,
        min_budget_mib=args.min_budget_mib,
    )
    print(desc, flush=True)
    env = dict(os.environ)
    env[ENV_ACTIVE] = "1"
    return subprocess.run(wrapped, env=env, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
