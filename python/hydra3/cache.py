"""Persistent compilation caches and multi-core compiler defaults.

Must be invoked before importing ``torch`` or ``jax`` so both runtimes pick up
cache directories and XLA parallel-compilation flags at process startup.
"""

import os
from pathlib import Path


def _cache_disabled() -> bool:
    return os.environ.get("HYDRA3_CACHE", "1").strip().lower() in ("0", "false", "no", "off")


def cache_root() -> Path | None:
    """Return the persistent cache root, or ``None`` when caching is disabled."""
    if _cache_disabled():
        return None
    override = os.environ.get("HYDRA3_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    # Prefer the repo's ignored .pixi/ directory when running from a checkout so
    # repeated CLI runs share caches alongside pixi's test caches.
    repo_pixi = Path(__file__).resolve().parents[2] / ".pixi"
    if repo_pixi.is_dir():
        return repo_pixi / "hydra3-cache"
    return Path.home() / ".cache" / "hydra3"


def jax_aot_cache_dir() -> Path | None:
    """Return the writable directory for serialized JAX GPU executables."""
    root = cache_root()
    if root is None:
        return None
    target = root / "jax-aot"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return target


def bc_manifest_cache_dir() -> Path | None:
    """Return the writable directory for cached deduplicated BC corpus manifests."""
    root = cache_root()
    if root is None:
        return None
    target = root / "manifests"
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return target


def configure_runtime_caches() -> Path | None:
    """Populate default persistent cache and parallel-compile environment knobs."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    xla_flags = os.environ.get("XLA_FLAGS", "")
    additions: list[str] = []
    if "--xla_gpu_command_buffer_update_mode=" not in xla_flags:
        additions.append("--xla_gpu_command_buffer_update_mode=SKIP_TEMP")
    if "--xla_gpu_force_compilation_parallelism=" not in xla_flags:
        cpus = os.cpu_count() or 1
        if cpus > 1:
            additions.append(f"--xla_gpu_force_compilation_parallelism={cpus}")
    if additions:
        os.environ["XLA_FLAGS"] = f"{xla_flags} {' '.join(additions)}".strip()

    root = cache_root()
    if root is None:
        return None
    subdirs = {
        "jax": root / "jax",
        "torchinductor": root / "torchinductor",
        "triton": root / "triton",
        "jax-aot": root / "jax-aot",
    }
    try:
        for path in subdirs.values():
            path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None

    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(subdirs["jax"]))
    os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(subdirs["torchinductor"]))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    os.environ.setdefault("TRITON_CACHE_DIR", str(subdirs["triton"]))
    return root
