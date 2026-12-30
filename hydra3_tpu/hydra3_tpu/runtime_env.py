"""Hardware-aware TPU runtime environment setup (single source of truth, pre-JAX import).

Every production entrypoint must configure `LIBTPU_INIT_ARGS` and XLA cache env vars
BEFORE importing `jax`. The `--xla_tpu_scoped_vmem_limit_kib=98304` override is only
valid on TPU v6e (92 MiB VMEM); TPU v5e has 16 MiB VMEM and must never receive the v6e
flag blindly (it would crash or degrade Mosaic compilation). Set `HYDRA3_TPU_CHIP=v5e`
on v5e hosts (or tick `resolve_tpu_chip` in future host probes).
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_V6E_SCOPED_VMEM_KIB = 98304
V5E_VMEM_MIB = 16
V6E_VMEM_MIB = 92
_SCOPED_VMEM_FLAG = "--xla_tpu_scoped_vmem_limit_kib"
_SCOPED_VMEM_RE = re.compile(r"--xla_tpu_scoped_vmem_limit_kib(?:=|\s+)(\d+)")
_CHIP_ALIASES = {
    "v6e": "v6e",
    "v6e-1": "v6e",
    "v5e": "v5e",
    "v5e-1": "v5e",
}


def resolve_tpu_chip(explicit: str | None = None) -> str:
    """Return normalized target chip (`v6e` or `v5e`) from arg or `HYDRA3_TPU_CHIP`."""
    raw = (explicit if explicit is not None else os.environ.get("HYDRA3_TPU_CHIP", "")).strip()
    return _CHIP_ALIASES.get(raw.lower(), "v6e")


def scoped_vmem_kib_for_chip(chip: str) -> int | None:
    """Return the default scoped VMEM kib for `chip`, or None when XLA auto-sizing is safer."""
    if resolve_tpu_chip(chip) == "v5e":
        return None
    return DEFAULT_V6E_SCOPED_VMEM_KIB


def parse_scoped_vmem_kib(argv: Sequence[str]) -> int | None:
    """Extract `--scoped-vmem-kib[= ]N` from argv before full argparse runs."""
    for idx, arg in enumerate(argv):
        if arg.startswith("--scoped-vmem-kib="):
            try:
                return int(arg.split("=", 1)[1])
            except ValueError:
                return None
        if arg == "--scoped-vmem-kib" and idx + 1 < len(argv):
            try:
                return int(argv[idx + 1])
            except ValueError:
                return None
    return None


def configure_tpu_runtime_env(
    argv: Sequence[str] | None = None,
    *,
    chip: str | None = None,
    default_scoped_vmem_kib: int = DEFAULT_V6E_SCOPED_VMEM_KIB,
) -> str | None:
    """Inject scoped-VMEM flag into `LIBTPU_INIT_ARGS` before importing JAX.

    - An existing `--xla_tpu_scoped_vmem_limit_kib` value is preserved (idempotent).
    - Explicit `--scoped-vmem-kib=N` is honored on any chip.
    - Otherwise TPU v5e (16 MiB VMEM) is skipped; v6e (and unlabeled hosts for
      backwards compatibility with CPU tests) receives `default_scoped_vmem_kib`.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    cur = os.environ.get("LIBTPU_INIT_ARGS", "")
    existing = _SCOPED_VMEM_RE.search(cur)
    if existing is not None:
        return existing.group(1)
    explicit = parse_scoped_vmem_kib(args)
    if explicit is None:
        resolved = resolve_tpu_chip(chip)
        if resolved == "v5e":
            return None
        explicit = int(default_scoped_vmem_kib)
    os.environ["LIBTPU_INIT_ARGS"] = f"{cur} {_SCOPED_VMEM_FLAG}={explicit}".strip()
    return str(explicit)


def configure_xla_cache_env(*, default_cache_dir: str | Path | None = None) -> None:
    """Apply persistent XLA compilation-cache defaults when a cache dir is active."""
    if default_cache_dir is not None:
        os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(default_cache_dir))
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
        os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
        os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")


__all__ = [
    "DEFAULT_V6E_SCOPED_VMEM_KIB",
    "V5E_VMEM_MIB",
    "V6E_VMEM_MIB",
    "configure_tpu_runtime_env",
    "configure_xla_cache_env",
    "parse_scoped_vmem_kib",
    "resolve_tpu_chip",
    "scoped_vmem_kib_for_chip",
]
