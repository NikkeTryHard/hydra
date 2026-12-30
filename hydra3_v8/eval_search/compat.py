"""Runtime import compatibility and entrypoint patch-surface resolution."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

try:
    from hydra3_v8._runtime import b1_sinkhorn_probs_from_logits
except ImportError:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from hydra3_v8._runtime import b1_sinkhorn_probs_from_logits

_b1_sinkhorn_probs = b1_sinkhorn_probs_from_logits

_SCRIPT_SURFACE_NAMES: tuple[str, ...] = ("eval_search_tpu", "eval_search_tpu_sentinel")


def _script_surface() -> Any | None:
    for mod_name in _SCRIPT_SURFACE_NAMES:
        mod = sys.modules.get(mod_name)
        if mod is not None and bool(getattr(mod, "_EVAL_SEARCH_CLI_SURFACE", False)):
            return mod
    return None


def resolve_patchable(name: str, fallback: Any) -> Any:
    surface = _script_surface()
    if surface is not None and hasattr(surface, name):
        return getattr(surface, name)
    return fallback
