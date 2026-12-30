"""Hydra3 v8 Clean Minimal God-Equation Full-Kyoku CRN Search Engine (TPU v6e-1).

Flat KL-anchored full-kyoku CRN rollout search:
    Q_hat_CRN(a) = sum_k w[k] * V_GRP(Rollout_{pi_{k % P}}(a; world_k)) / sum_k w[k]
    a*           = argmax_{a in A_cand} [ Q_hat_CRN(a) + tau * log pi_0(a) ]

Invariants: blind-policy full-kyoku rollouts to terminal latch, fail-fast H3GRP2 V_GRP
(zero analytical fallback / neural open-leaf critic), and 1-to-3 checkpoint portfolio
partitioned by world (`k % P`) so every candidate faces identical `(world, policy)` pairs.
"""

from __future__ import annotations

import sys
import types as _types
from importlib import import_module as _import_module
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hydra3_v8 import search as _search_pkg
from hydra3_v8.search.cli import main

__all__ = _search_pkg.__all__

for _name in _search_pkg.__all__:
    globals()[_name] = getattr(_search_pkg, _name)


_MISSING: object = object()
_TARGET_PKG_NAME = "hydra3_v8.search"


def _collect_targets(self_mod: _types.ModuleType) -> list[_types.ModuleType]:
    target_pkg = (
        sys.modules.get(_TARGET_PKG_NAME)
        if _TARGET_PKG_NAME in sys.modules
        else _import_module(_TARGET_PKG_NAME)
    )
    targets: list[_types.ModuleType] = []
    seen: set[int] = set()
    for mod in (target_pkg, _search_pkg):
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


class _SearchV8TpuReexportModule(_types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[_types.ModuleType, bool, object]]]

    def __getattr__(self, name: str) -> object:
        return getattr(_search_pkg, name)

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
_module.__class__ = _SearchV8TpuReexportModule


if __name__ == "__main__":
    raise SystemExit(main())
