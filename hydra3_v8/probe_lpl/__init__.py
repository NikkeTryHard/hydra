"""Evaluation & L_PL fitting probe for 3-seat Scarcity Joint DFA proposals."""

from __future__ import annotations

import sys as _sys
import types as _types
from importlib import import_module as _import_module

from hydra3_v8.probe_lpl import cli as _cli
from hydra3_v8.probe_lpl import core as _core
from hydra3_v8.probe_lpl import coverage as _coverage
from hydra3_v8.probe_lpl.cli import (
    _format_table,
    build_arg_parser,
    main,
)
from hydra3_v8.probe_lpl.core import (
    _ACTOR,
    _BITS,
    _CORE,
    _DISC,
    _ORPH,
    _RED5,
    _apply_theta,
    _c,
    _eval_lpl,
    _import_mext,
    _lbfgs,
    _pack_genb,
    _witness_phys,
    b1_marginals_from_theta,
    compute_b1_base_theta,
    fit_lpl_affine_and_linear_theta,
    split_train_val_by_group,
    worlds_34_to_4x37,
)
from hydra3_v8.probe_lpl.coverage import (
    _ess_stats,
    _load_real_bank,
    build_synthetic_conserved_bank,
    eval_scarcity_proposal_coverage,
)

_MISSING: object = object()
_PKG_NAME = "hydra3_v8.probe_lpl"
_SUBMODULE_PREFIX = "hydra3_v8.probe_lpl."
_SUBMODULES: tuple[str, ...] = ("core", "coverage", "cli")


def _collect_targets(self_mod: _types.ModuleType, name: str) -> list[_types.ModuleType]:
    loaded: list[_types.ModuleType] = []
    pkg_mod = (
        _sys.modules.get(_PKG_NAME) if _PKG_NAME in _sys.modules else _import_module(_PKG_NAME)
    )
    if isinstance(pkg_mod, _types.ModuleType):
        loaded.append(pkg_mod)
    for sub in _SUBMODULES:
        full_name = f"{_SUBMODULE_PREFIX}{sub}"
        mod = (
            _sys.modules.get(full_name) if full_name in _sys.modules else _import_module(full_name)
        )
        if isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    loaded.extend((_core, _coverage, _cli))
    for mod_name, mod in list(_sys.modules.items()):
        if mod_name.startswith(_SUBMODULE_PREFIX) and isinstance(mod, _types.ModuleType):
            loaded.append(mod)
    targets: list[_types.ModuleType] = []
    seen: set[int] = set()
    for mod in loaded:
        mod_id = id(mod)
        if mod is self_mod or mod_id in seen:
            continue
        seen.add(mod_id)
        if name in mod.__dict__:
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


class _ProbeReexportModule(_types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[_types.ModuleType, bool, object]]]

    def __setattr__(self, name: str, value: object) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
            super().__setattr__(name, value)
            return
        targets = _collect_targets(self, name)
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


_module = _sys.modules[__name__]
object.__setattr__(_module, "_orig_sub_attrs", {})
_module.__class__ = _ProbeReexportModule

__all__ = [
    "_ACTOR",
    "_BITS",
    "_CORE",
    "_DISC",
    "_ORPH",
    "_RED5",
    "_apply_theta",
    "_c",
    "_ess_stats",
    "_eval_lpl",
    "_format_table",
    "_import_mext",
    "_lbfgs",
    "_load_real_bank",
    "_pack_genb",
    "_witness_phys",
    "b1_marginals_from_theta",
    "build_arg_parser",
    "build_synthetic_conserved_bank",
    "compute_b1_base_theta",
    "eval_scarcity_proposal_coverage",
    "fit_lpl_affine_and_linear_theta",
    "main",
    "split_train_val_by_group",
    "worlds_34_to_4x37",
]
