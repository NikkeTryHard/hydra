"""Offline Blind-Fork Decision Evaluator, Gap Attribution, and Belief Calibration.

Pure-CPU statistical primitives, Soft Entropy Balancing, frozen-scale 6D `dep_phys`
residual CV, Stage-0/Stage-1 `diagnose-gap` attribution, and TPU v6e-1 subcommands
(`collect`, `compare`, `calibrate-sb`, `diagnose-gap`) requiring zero C++ edits.
"""

from __future__ import annotations

import sys
import types as _types
from importlib import import_module as _import_module
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8 import blind_fork as _blind_fork_pkg
from hydra3_v8.blind_fork.cli import main

__all__ = _blind_fork_pkg.__all__

for _name in _blind_fork_pkg.__all__:
    globals()[_name] = getattr(_blind_fork_pkg, _name)


_MISSING: object = object()
_TARGET_PKG_NAME = "hydra3_v8.blind_fork"


def _collect_targets(self_mod: _types.ModuleType) -> list[_types.ModuleType]:
    target_pkg = (
        sys.modules.get(_TARGET_PKG_NAME)
        if _TARGET_PKG_NAME in sys.modules
        else _import_module(_TARGET_PKG_NAME)
    )
    targets: list[_types.ModuleType] = []
    seen: set[int] = set()
    for mod in (target_pkg, _blind_fork_pkg):
        if not isinstance(mod, _types.ModuleType):
            continue
        mod_id = id(mod)
        if mod is self_mod or mod_id in seen:
            continue
        seen.add(mod_id)
        targets.append(mod)
    return targets


def _restore_target_attr(
    mod: _types.ModuleType,
    name: str,
    existed_in_dict: bool,
    orig: object,
) -> None:
    if existed_in_dict:
        setattr(mod, name, orig)
    elif type(mod) is _types.ModuleType:
        mod.__dict__.pop(name, None)
    elif name in mod.__dict__ or (
        isinstance(mod.__dict__.get("_orig_sub_attrs"), dict)
        and name in mod.__dict__["_orig_sub_attrs"]
    ):
        delattr(mod, name)


class _BlindForkEvalReexportModule(_types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[_types.ModuleType, bool, object]]]

    def __getattr__(self, name: str) -> object:
        return getattr(_blind_fork_pkg, name)

    def __setattr__(self, name: str, value: object) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__setattr__(name, value)
            return
        targets = _collect_targets(self)
        orig_map: dict[str, list[tuple[_types.ModuleType, bool, object]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_sub_attrs", orig_map)
        if name not in orig_map:
            saved: list[tuple[_types.ModuleType, bool, object]] = []
            for mod in targets:
                existed_in_dict = name in mod.__dict__
                orig_val = mod.__dict__[name] if existed_in_dict else getattr(mod, name, _MISSING)
                saved.append((mod, existed_in_dict, orig_val))
            if saved:
                orig_map[name] = saved
            for mod in targets:
                setattr(mod, name, value)
        else:
            saved = orig_map[name]
            if all(value is orig for _, _, orig in saved):
                for mod, existed_in_dict, orig in saved:
                    _restore_target_attr(mod, name, existed_in_dict, orig)
                orig_map.pop(name, None)
            else:
                saved_ids = {id(mod) for mod, _, _ in saved}
                for mod in targets:
                    if id(mod) not in saved_ids:
                        existed_in_dict = name in mod.__dict__
                        orig_val = (
                            mod.__dict__[name] if existed_in_dict else getattr(mod, name, _MISSING)
                        )
                        saved.append((mod, existed_in_dict, orig_val))
                        saved_ids.add(id(mod))
                for mod, _, _ in saved:
                    setattr(mod, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__delattr__(name)
            return
        orig_map: dict[str, list[tuple[_types.ModuleType, bool, object]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        saved = orig_map.pop(name, None) if orig_map is not None else None
        if saved is not None:
            for mod, existed_in_dict, orig in saved:
                _restore_target_attr(mod, name, existed_in_dict, orig)
        if name in self.__dict__ or saved is None:
            super().__delattr__(name)


_module = sys.modules[__name__]
object.__setattr__(_module, "_orig_sub_attrs", {})
_module.__class__ = _BlindForkEvalReexportModule


if __name__ == "__main__":
    raise SystemExit(main())
