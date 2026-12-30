"""Filesystem and subprocess I/O helpers for BC training."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from hydra3_tpu.safetensors_io import get_git_sha

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _resolve_git_sha() -> str:
    env_sha = os.environ.get("HYDRA3_GIT_SHA", "").strip()
    if env_sha and env_sha.lower() != "unknown":
        return env_sha
    sha = get_git_sha()
    if sha and sha.lower() != "unknown":
        return sha
    for cwd_cand in (_REPO_ROOT, Path.cwd()):
        try:
            out = subprocess.check_output(
                ["git", "rev-parse", "--short=12", "HEAD"],
                cwd=str(cwd_cand),
                stderr=subprocess.DEVNULL,
                timeout=3.0,
            )
            got = out.decode("utf-8", errors="ignore").strip()
            if got:
                return got
        except (OSError, subprocess.SubprocessError):
            continue
    return "unknown"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            with contextlib.suppress(OSError):
                tmp.unlink()
        raise


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=False) + "\n")
        f.flush()
