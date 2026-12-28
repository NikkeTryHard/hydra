"""Hydra3 v8 Clean Minimal God-Equation Search Engine package."""

from __future__ import annotations

import os
from importlib import import_module
from typing import Any

os.environ.setdefault("JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS", "1")

__all__ = [
    "V8SearchConfig",
    "V8SearchDecision",
    "V8SearchEngine",
    "V8SearchTelemetry",
    "assign_world_portfolio_models",
    "build_arg_parser",
    "build_shortlist",
    "evaluate_search_v8_tpu",
    "parse_rollout_portfolio",
    "plan_seq_halving_stages",
    "resolve_b2_logit_bias",
    "resolve_vgrp_ckpt_path",
    "select_v8_search_action",
    "select_v8_seq_halving",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        return getattr(import_module(".search_v8_tpu", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
