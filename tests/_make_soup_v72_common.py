"""Fast CPU unit tests for Stage-3 model soup, post-hoc EDM2 synthesis, and vgrp/EDM2 config."""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

np = importlib.import_module("numpy")
pytest = importlib.import_module("pytest")
edm2_mod = importlib.import_module("make_edm2_v72")
soup_mod = importlib.import_module("make_soup_v72")
_mod = importlib.import_module("_common.safetensors_io")
read_safetensors_header = _mod.read_safetensors_header
read_tensor_f32 = _mod.read_tensor_f32
write_safetensors_atomic = _mod.write_safetensors_atomic


def _make_meta(
    *,
    gen: int = 100,
    total_decisions: int = 6_553_600,
    ema_kind: str = "latest",
    is_ema: str = "false",
    git_sha: str = "beeca3d4",
    arch: str = "21m",
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    meta: dict[str, str] = {
        "arch": arch,
        "backend": "tier2",
        "b1_norm_unseen": "true",
        "b1_norm_90": "exact_n_unseen",
        "git_sha": git_sha,
        "opt_mode": "pion",
        "privq_factorization_a": "true",
        "use_muon": "true",
        "wire_version": "6",
        "wire_features_v2": "true",
        "ema_kind": ema_kind,
        "is_ema": is_ema,
        "gen": str(gen),
        "total_decisions": str(total_decisions),
        "canary_logit_hash": f"stale_hash_{gen}",
    }
    if extra:
        meta.update(extra)
    return meta


def _write_ckpt(
    path: Path,
    tensors: dict[str, np.ndarray],
    meta: dict[str, str],
) -> Path:
    write_safetensors_atomic(
        path,
        {k: np.asarray(v, dtype=np.float32) for k, v in tensors.items()},
        meta,
    )
    return path


def _load_ckpt(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    info, meta, data_start = read_safetensors_header(path)
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as fh:
        for k, entry in info.items():
            tensors[k] = read_tensor_f32(fh, data_start, entry, k, path).copy()
    return tensors, meta


def _load_tpu_config_module() -> Any:
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    tpu_root = _REPO_ROOT / "hydra3_tpu"
    if str(tpu_root) not in sys.path:
        sys.path.insert(0, str(tpu_root))
    import hydra3_tpu.config as cfg_mod

    return cfg_mod


__all__ = [
    "_REPO_ROOT",
    "_SCRIPTS_DIR",
    "Any",
    "Path",
    "_load_ckpt",
    "_load_tpu_config_module",
    "_make_meta",
    "_write_ckpt",
    "edm2_mod",
    "json",
    "math",
    "np",
    "os",
    "pytest",
    "read_safetensors_header",
    "read_tensor_f32",
    "soup_mod",
    "sys",
    "write_safetensors_atomic",
]
