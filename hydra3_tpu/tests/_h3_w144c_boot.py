from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
_REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault(
    "JAX_COMPILATION_CACHE_DIR",
    str(_REPO_ROOT / ".pixi" / "jax-cache-tpu-v1"),
)
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS", "0")
os.environ.setdefault("JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES", "-1")
os.environ.setdefault("JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "all")
os.environ.setdefault("JAX_COMPILATION_CACHE_MAX_SIZE", "4294967296")
_TPU_EXT_DIR = _REPO_ROOT / "build" / "hydra3-tpu"
if _TPU_EXT_DIR.is_dir() and str(_TPU_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_TPU_EXT_DIR))
