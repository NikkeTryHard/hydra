"""Hydra3 v7.2 eval-v72 ClearML logging package."""

from __future__ import annotations

import os
from pathlib import Path

from .clearml_io import (
    _log_scalar,
    _scale120,
    log_composite_and_dual_ruler,
    log_eval_record,
)
from .cli import _git_and_gpu_env, main
from .collect import (
    S1_CANONICAL_REF,
    compute_dual_ruler_verdict,
    compute_paired_composite_se,
    extract_pl120_and_se,
)

__all__ = (
    "S1_CANONICAL_REF",
    "_git_and_gpu_env",
    "_log_scalar",
    "_scale120",
    "compute_dual_ruler_verdict",
    "compute_paired_composite_se",
    "extract_pl120_and_se",
    "log_composite_and_dual_ruler",
    "log_eval_record",
    "main",
)

if "CLEARML_CONFIG_FILE" not in os.environ:
    _default_conf = Path.home() / "tmp" / "clearml-server" / "client.conf"
    if _default_conf.exists():
        os.environ["CLEARML_CONFIG_FILE"] = str(_default_conf)
