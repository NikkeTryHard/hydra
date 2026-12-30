"""Lazy re-export facade for the split mini no-AttnRes rollout kernel package."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

_PACKAGE = "hydra3_tpu.kernels.arch.v6e.rollout"
_MODULES = ("mini_vh_epilogue", "mini_kernel", "mini_op")


def _submodule(mod: str) -> types.ModuleType:
    return importlib.import_module(f"{_PACKAGE}.{mod}")


def __getattr__(name: str) -> Any:
    for mod in _MODULES:
        target = _submodule(mod)
        if hasattr(target, name):
            value = getattr(target, name)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_PUBLIC = (
    "StackedMiniNoArRolloutWeights",
    "StackedMiniValueHeadWeights",
    "estimate_mini_rollout_vmem_mib",
    "make_rollout_mini_noar_op",
    "pack_mini_rollout_weights",
    "pack_mini_value_head_weights",
    "rollout_mini_noar",
    "rollout_mini_noar_prestacked",
    "rollout_mini_noar_prestacked_sb",
)
__all__ = list(_PUBLIC)


def __dir__() -> list[str]:
    return sorted(
        set(globals()) | set(_PUBLIC) | {n for mod in _MODULES for n in dir(_submodule(mod))}
    )


class _FacadeModule(types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, bool, Any]]]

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
        # Phase 1: import ALL backing submodules before any setattr mutation.
        loaded = [_submodule(mod) for mod in _MODULES]
        targets: list[tuple[types.ModuleType, str]] = []
        seen: set[tuple[int, str]] = set()
        for target in loaded:
            key = (id(target), name)
            if key in seen:
                continue
            seen.add(key)
            if name in vars(target):
                targets.append((target, name))
        # Phase 2: record pre-patch originals, then apply setattr or restore-and-pop.
        if record_orig:
            saved: list[tuple[types.ModuleType, bool, Any]] = [
                (target, True, vars(target)[target_attr]) for target, target_attr in targets
            ]
            if saved:
                orig_map[name] = saved
            for target, target_attr in targets:
                setattr(target, target_attr, value)
        else:
            existing = orig_map[name]
            if all(existed and value is orig for _, existed, orig in existing):
                for target, _, orig in existing:
                    setattr(target, name, orig)
                orig_map.pop(name, None)
            else:
                for target, target_attr in targets:
                    setattr(target, target_attr, value)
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
            for target, existed, orig in saved:
                if existed:
                    setattr(target, name, orig)
                elif name in vars(target):
                    delattr(target, name)


_facade_mod = sys.modules[__name__]
object.__setattr__(_facade_mod, "_orig_sub_attrs", {})
_facade_mod.__class__ = _FacadeModule
