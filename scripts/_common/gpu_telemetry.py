"""Canonical nvidia-smi telemetry sampling and legacy/modern schema normalization."""

from __future__ import annotations

import contextlib
import subprocess
from typing import Any

from .jsonl_io import as_float, as_int

NVIDIA_SMI_QUERY = (
    "index,utilization.gpu,utilization.memory,memory.used,memory.total,"
    "power.draw,power.limit,temperature.gpu,clocks.current.sm,clocks.current.memory,"
    "pcie.link.gen.current,pcie.link.width.current,clocks_event_reasons.active"
)


def parse_throttle_bits(raw: Any) -> int:
    """Parse nvidia-smi throttle bitmask from hex string, decimal string, or int."""
    if raw is None or isinstance(raw, bool):
        return 0
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if not s:
        return 0
    try:
        return int(s, 16) if s.lower().startswith("0x") else int(s)
    except ValueError:
        return 0


def gpu_index(entry: dict[str, Any], default: int = 0) -> int:
    """Extract GPU index accepting both modern `'index'` and legacy Stage-1A/1B `'idx'`."""
    raw = entry.get("index")
    if raw is None:
        raw = entry.get("idx")
    idx = as_int(raw)
    return default if idx is None else idx


def gpu_throttle_hex(entry: dict[str, Any]) -> str:
    """Extract throttle hex string accepting both `'throttle_hex'` and legacy `'throttle_bits'`."""
    raw_hex = entry.get("throttle_hex")
    if raw_hex is not None and str(raw_hex).strip():
        return str(raw_hex).strip()
    if "throttle_bits" in entry and entry["throttle_bits"] is not None:
        return hex(parse_throttle_bits(entry["throttle_bits"]))
    return "0x0"


def normalize_gpu_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a GPU telemetry entry populated with canonical index and throttle keys."""
    out = dict(entry)
    idx = gpu_index(entry, 0)
    th_hex = gpu_throttle_hex(entry)
    th_bits = (
        parse_throttle_bits(entry["throttle_bits"])
        if "throttle_bits" in entry and entry["throttle_bits"] is not None
        else parse_throttle_bits(th_hex)
    )
    out["index"] = idx
    out["idx"] = idx
    out["throttle_bits"] = th_bits
    out["throttle_hex"] = th_hex
    return out


def sample_nvidia_smi_gpus(timeout_s: float = 10.0) -> list[dict[str, Any]]:
    """Query local NVIDIA GPUs via nvidia-smi and return normalized per-GPU records."""
    gpus: list[dict[str, Any]] = []
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={NVIDIA_SMI_QUERY}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        for ln in proc.stdout.strip().splitlines():
            parts = [c.strip() for c in ln.split(",")]
            if len(parts) < 13:
                continue
            idx = as_int(parts[0])
            if idx is None:
                continue
            th_bits = parse_throttle_bits(parts[12])
            gpus.append(
                {
                    "index": idx,
                    "idx": idx,
                    "util_pct": as_float(parts[1]),
                    "mem_util_pct": as_float(parts[2]),
                    "mem_used_mib": as_float(parts[3]),
                    "mem_total_mib": as_float(parts[4]),
                    "power_w": as_float(parts[5]),
                    "power_limit_w": as_float(parts[6]),
                    "temp_c": as_float(parts[7]),
                    "sm_clk_mhz": as_float(parts[8]),
                    "mem_clk_mhz": as_float(parts[9]),
                    "pcie_gen": as_float(parts[10]),
                    "pcie_width": as_float(parts[11]),
                    "throttle_bits": th_bits,
                    "throttle_hex": hex(th_bits),
                }
            )
    return gpus
