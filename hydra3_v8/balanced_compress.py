"""Backwards-compatible facade for the split `hydra3_v8.compress` package."""

from __future__ import annotations

import importlib
import sys as _sys
import types as _types
from importlib import import_module as _import_module

from hydra3_v8 import compress as _compress_pkg
from hydra3_v8.compress import (
    _CPP_RC_TRIED_IMPORT,
    _PIVOT_REL_TOL,
    TwoStageCompressionResult,
    _apply_stratified_slot_order_1d,
    _apply_stratified_slot_order_batch,
    _batch_box_flight_np,
    _batch_reduce_groups_np,
    _box_flight_1d,
    _box_flight_tableau_window_1d,
    _compress_batch_box_split_hetero_band,
    _compress_batch_box_split_same_r,
    _compress_batch_tree_fast,
    _compress_box_split_1d,
    _extract_independent_rows,
    _get_cpp_rank_cube_batch,
    _normalize_features_1d,
    _prune_globally_collinear_cols,
    _soft_placement_utility_np,
    build_action_diff_compression_features_np,
    build_mahjong_compression_features_np,
    compress_worlds_two_stage_np,
    compute_compression_ess_stats,
    compute_per_action_settlement_control_np,
    order_slots_stratified_prefix_np,
    randomized_moment_compress_1d,
    randomized_moment_compress_batch,
)

__all__ = [
    "_CPP_RC_TRIED_IMPORT",
    "_PIVOT_REL_TOL",
    "TwoStageCompressionResult",
    "_apply_stratified_slot_order_1d",
    "_apply_stratified_slot_order_batch",
    "_batch_box_flight_np",
    "_batch_reduce_groups_np",
    "_box_flight_1d",
    "_box_flight_tableau_window_1d",
    "_compress_batch_box_split_hetero_band",
    "_compress_batch_box_split_same_r",
    "_compress_batch_tree_fast",
    "_compress_box_split_1d",
    "_extract_independent_rows",
    "_get_cpp_rank_cube_batch",
    "_normalize_features_1d",
    "_prune_globally_collinear_cols",
    "_soft_placement_utility_np",
    "build_action_diff_compression_features_np",
    "build_mahjong_compression_features_np",
    "compress_worlds_two_stage_np",
    "compute_compression_ess_stats",
    "compute_per_action_settlement_control_np",
    "importlib",
    "order_slots_stratified_prefix_np",
    "randomized_moment_compress_1d",
    "randomized_moment_compress_batch",
]

_MISSING: object = object()
_SUBMODULE_PREFIX = "hydra3_v8.compress."
_LIVE_TABLEAU = "hydra3_v8.compress.tableau_1d"
_SUBMODULES: tuple[str, ...] = (
    "box_flight_1d",
    "box_flight_batch",
    "box_split_hetero",
    "box_split_same_r",
    "mahjong_features",
    "moment_compress",
    "tableau_1d",
    "tree_reduce",
    "two_stage",
)


def __getattr__(name: str) -> object:
    return getattr(_compress_pkg, name)


def _collect_targets(self_mod: _types.ModuleType, name: str) -> list[_types.ModuleType]:
    loaded: list[_types.ModuleType] = []
    if name != "_CPP_RC_TRIED_IMPORT":
        loaded.append(_compress_pkg)
    for sub in _SUBMODULES:
        full_name = f"{_SUBMODULE_PREFIX}{sub}"
        mod = (
            _sys.modules.get(full_name) if full_name in _sys.modules else _import_module(full_name)
        )
        if isinstance(mod, _types.ModuleType):
            loaded.append(mod)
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


class _ReexportModule(_types.ModuleType):
    _orig_sub_attrs: dict[str, list[tuple[_types.ModuleType, bool, object]]]

    def __getattribute__(self, name: str) -> object:
        if name == "_CPP_RC_TRIED_IMPORT":
            tableau = _sys.modules.get(_LIVE_TABLEAU)
            if tableau is None:
                tableau = _import_module(_LIVE_TABLEAU)
            return getattr(tableau, name)
        return super().__getattribute__(name)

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
_module.__class__ = _ReexportModule
