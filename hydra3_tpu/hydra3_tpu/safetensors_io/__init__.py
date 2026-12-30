"""Bit-exact F32 safetensors I/O, parameter inventory, initialization, and Region-A/B partitioning.

1:1 compatible with hydra3_cpp/cuda/v72/runtime/v72_model_params.cu.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from . import init, io, opt_state, specs

_SUBMODULES = (specs, init, io, opt_state)


_PUBLIC = (
    "ACTOR_Q_PUB_RANK4_KEYS",
    "BELIEF_B2_TIER_KEYS",
    "BOARDMIX_BASE_KEYS",
    "CAND_DIRECT_KEY",
    "CAND_TARGET_KEYS",
    "DRAW_CV37_DIM",
    "DRAW_CV37_KEYS",
    "READING_HEAD_KEYS",
    "READOUT_PER_TILE_KEYS",
    "RETRO_RESIDUAL_KEYS",
    "TOK_EXT_WIRE_KEYS",
    "V73_WIRE_KEYS",
    "actor_q_pub_rank4_param_specs",
    "boardmix_param_specs",
    "cand_target_param_specs",
    "compute_canary_logit_hash",
    "count_params",
    "draw_cv37_param_specs",
    "ensure_actor_q_pub_rank4_params",
    "ensure_cand_target_params",
    "ensure_draw_cv37_params",
    "ensure_reading_head_params",
    "ensure_retro_residual_params",
    "ensure_v73_wire_params",
    "expected_param_specs",
    "get_git_sha",
    "init_model_params",
    "init_privq_from_actor",
    "load_opt_state_safetensors",
    "load_safetensors_metadata",
    "load_safetensors_params",
    "muon_slice_map",
    "opt_state_to_numpy",
    "params_to_numpy_f32",
    "reading_head_param_specs",
    "save_opt_state_numpy",
    "save_opt_state_safetensors",
    "save_safetensors_numpy",
    "save_safetensors_params",
    "v73_wire_param_specs",
    "verify_numpy_params_for_save",
)
__all__ = list(_PUBLIC)


class _SafetensorsIoModule(types.ModuleType):
    """Forward facade reads and monkeypatch writes to the implementation modules."""

    _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, bool, Any]]]

    def __getattr__(self, name: str) -> Any:
        for mod in _SUBMODULES:
            try:
                return getattr(mod, name)
            except AttributeError:
                continue
        raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__setattr__(name, value)
            return
        orig_map: dict[str, list[tuple[types.ModuleType, bool, Any]]] | None = self.__dict__.get(
            "_orig_sub_attrs"
        )
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_sub_attrs", orig_map)
        record_orig = name not in orig_map
        saved: list[tuple[types.ModuleType, bool, Any]] = []
        for mod in _SUBMODULES:
            if name in mod.__dict__:
                if record_orig:
                    saved.append((mod, True, mod.__dict__[name]))
                setattr(mod, name, value)
        if record_orig and saved:
            orig_map[name] = saved
        elif not record_orig:
            existing = orig_map[name]
            if all(existed and value is orig for _, existed, orig in existing):
                orig_map.pop(name, None)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__delattr__(name)
            return
        orig_map: dict[str, list[tuple[types.ModuleType, bool, Any]]] | None = self.__dict__.get(
            "_orig_sub_attrs"
        )
        saved = orig_map.pop(name, None) if orig_map is not None else None
        if name in self.__dict__ or saved is None:
            super().__delattr__(name)
        if saved is not None:
            for mod, existed, orig in saved:
                if existed:
                    setattr(mod, name, orig)
                elif name in mod.__dict__:
                    delattr(mod, name)


_facade_mod = sys.modules[__name__]
object.__setattr__(_facade_mod, "_orig_sub_attrs", {})
_facade_mod.__class__ = _SafetensorsIoModule


def __dir__() -> list[str]:
    return sorted(set(globals()) | {name for mod in _SUBMODULES for name in dir(mod)})
