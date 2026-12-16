"""Safe JSONL parsing, numeric coercion, newline-aligned chunking, and atomic JSON writes."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

_NUM_ERRS = (TypeError, ValueError, OverflowError)


def as_float(v: Any) -> float | None:
    """Convert v to a finite float, explicitly rejecting None, bool, and NaN/Inf."""
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
    except _NUM_ERRS:
        return None
    return fv if math.isfinite(fv) else None


def as_float_or(v: Any, default: float) -> float:
    """Convert v to a finite float, returning default ONLY when v is missing/invalid (never on 0.0)."""
    fv = as_float(v)
    return default if fv is None else fv


def as_int(v: Any) -> int | None:
    """Convert v to an int via finite float, explicitly rejecting None and bool."""
    fv = as_float(v)
    if fv is None:
        return None
    try:
        return int(fv)
    except _NUM_ERRS:
        return None


def align_jsonl_chunk(data: bytes) -> bytes:
    """Return the longest prefix of `data` ending on a newline (`b'\\n'`), or `b''` if none."""
    if not data or data.endswith(b"\n"):
        return data
    last_nl = data.rfind(b"\n")
    return data[: last_nl + 1] if last_nl >= 0 else b""


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write a pretty-printed JSON dict using a PID-scoped sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def iter_jsonl_dicts(path: Path) -> Iterator[dict[str, Any]]:
    """Yield decoded JSON object records from a JSONL file, skipping malformed lines."""
    if not path.exists():
        return
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            ln = raw.strip()
            if not ln.startswith("{"):
                continue
            try:
                rec = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec
