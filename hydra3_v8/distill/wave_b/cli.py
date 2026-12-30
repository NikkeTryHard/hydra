"""Report #9 Wave B search-to-actor distillation checkpoint output."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from hydra3_v8.distill.wave_b.targets import _BOOL_M1, _BOOL_M2


def save_distilled_checkpoint(
    path: str | Path,
    params: Mapping[str, Any],
    cfg: Any,
    *,
    base_meta: Mapping[str, str] | None = None,
    git_sha: str = "unknown",
    step: int = 0,
    total_decisions: int = 0,
    mode: str = "full_actor",
    parent_ckpt: str = "",
    compute_canary: bool = True,
) -> str:
    """Save `save_bc_checkpoint`-compatible F32 safetensors checkpoint with canary logit hash."""
    import jax
    from hydra3_tpu.safetensors_io import compute_canary_logit_hash, save_safetensors_numpy

    np_dict = {
        k: np.ascontiguousarray(jax.device_get(v) if isinstance(v, jax.Array) else v, np.float32)
        for k, v in params.items()
        if not k.startswith("_")
    }
    if bad := [k for k, a in np_dict.items() if not bool(np.all(np.isfinite(a)))]:
        raise ValueError(f"Non-finite parameter tensor {bad[0]!r} cannot be saved")
    meta = dict(base_meta) if base_meta is not None else {}
    meta.update({k: "true" if getattr(cfg, k) else "false" for k in (*_BOOL_M1, *_BOOL_M2)})
    meta["arch"], meta["wire_version"] = str(cfg.preset), str(int(cfg.wire_version))
    meta["max_events"], meta["backend"], meta["utility_mode"] = (
        str(int(cfg.max_events)),
        "tpu",
        "arena",
    )
    meta["opt_mode"], meta["use_muon"], meta["is_ema"] = "adamw", "false", "false"
    meta["wire_features_v2"], meta["distill_wave"] = "true", "r9_wave_b"
    meta["git_sha"], meta["ema_kind"] = str(git_sha), f"distill_r9_wave_b_{mode}"
    meta["distill_mode"], meta["step"], meta["gen"] = str(mode), str(int(step)), str(int(step))
    meta["total_decisions"] = str(int(total_decisions))
    if parent_ckpt:
        meta["parent_ckpt"] = str(parent_ckpt)
    for k, v in (
        ("privq_factorization_a", "false"),
        ("enable_dist_q_rank4", "false"),
        ("b1_norm_unseen", "true"),
        ("b1_norm_90", "exact_n_unseen"),
        ("b2_pos_weight", "1.0"),
    ):
        meta.setdefault(k, v)
    canary = compute_canary_logit_hash(np_dict, cfg) if compute_canary else ""
    if canary:
        meta["canary_logit_hash"] = canary
    save_safetensors_numpy(Path(path), np_dict, metadata=meta, privq_factorization_a=None, cfg=cfg)
    return canary
