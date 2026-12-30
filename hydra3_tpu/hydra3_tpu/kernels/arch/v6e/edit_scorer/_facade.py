"""Lazy attribute-forwarding module facade helper for split TPU kernel modules."""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

_PKG_PREFIX = "hydra3_tpu.kernels.arch.v6e.edit_scorer"


_INTERNAL_ATTRS = frozenset({"_facade_modules", "_facade_aliases", "_orig_sub_attrs"})
_MISSING = object()


class _LazyFacade(types.ModuleType):
    _facade_modules: dict[str, str]
    _facade_aliases: dict[str, str]
    _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, str, bool, Any]]]

    def __getattr__(self, name: str) -> Any:
        target = self._facade_modules.get(name)
        if target is not None:
            mod = importlib.import_module(f"{_PKG_PREFIX}.{target}")
            try:
                value = getattr(mod, name)
            except AttributeError as exc:
                raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}") from exc
        else:
            spec = self._facade_aliases.get(name)
            if spec is None:
                raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")
            modpath, sep, attr = spec.partition(":")
            mod = importlib.import_module(modpath)
            value = getattr(mod, attr) if sep else mod
        self.__dict__[name] = value
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        if (name.startswith("__") and name.endswith("__")) or name in _INTERNAL_ATTRS:
            super().__setattr__(name, value)
            return
        orig_map: dict[str, list[tuple[types.ModuleType, str, bool, Any]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_sub_attrs", orig_map)
        record_orig = name not in orig_map

        # Phase 1: import and collect ALL target modules (incl. external aliases) before setattr.
        raw_targets: list[tuple[types.ModuleType, str]] = []
        target = self._facade_modules.get(name)
        if target is not None:
            raw_targets.append((importlib.import_module(f"{_PKG_PREFIX}.{target}"), name))
        else:
            spec = self._facade_aliases.get(name)
            if spec is not None:
                modpath, sep, attr = spec.partition(":")
                if sep:
                    raw_targets.append((importlib.import_module(modpath), attr))
        loaded_subs = [
            importlib.import_module(f"{_PKG_PREFIX}.{sub_name}")
            for sub_name in dict.fromkeys(self._facade_modules.values())
        ]
        for sub in loaded_subs:
            if name in sub.__dict__:
                raw_targets.append((sub, name))

        # Phase 2: deduplicate by (id(mod), target_attr), record originals, then mutate/restore.
        targets: list[tuple[types.ModuleType, str]] = []
        seen: set[tuple[int, str]] = set()
        for mod, target_attr in raw_targets:
            key = (id(mod), target_attr)
            if key not in seen:
                seen.add(key)
                targets.append((mod, target_attr))

        if record_orig:
            saved: list[tuple[types.ModuleType, str, bool, Any]] = []
            for mod, target_attr in targets:
                existed_in_dict = target_attr in mod.__dict__
                resolved_orig = (
                    mod.__dict__[target_attr]
                    if existed_in_dict
                    else getattr(mod, target_attr, _MISSING)
                )
                saved.append((mod, target_attr, existed_in_dict, resolved_orig))
            if saved:
                orig_map[name] = saved
            for mod, target_attr in targets:
                setattr(mod, target_attr, value)
        else:
            existing = orig_map[name]
            if all(orig is not _MISSING and value is orig for _, _, _, orig in existing):
                for mod, target_attr, existed_in_dict, orig in existing:
                    if existed_in_dict:
                        setattr(mod, target_attr, orig)
                    else:
                        mod.__dict__.pop(target_attr, None)
                orig_map.pop(name, None)
            else:
                for mod, target_attr in targets:
                    setattr(mod, target_attr, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name in _INTERNAL_ATTRS:
            super().__delattr__(name)
            return
        orig_map: dict[str, list[tuple[types.ModuleType, str, bool, Any]]] | None = (
            self.__dict__.get("_orig_sub_attrs")
        )
        saved = orig_map.pop(name, None) if orig_map is not None else None
        if name in self.__dict__ or saved is None:
            super().__delattr__(name)
        if saved is not None:
            for mod, target_attr, existed_in_dict, orig in saved:
                if existed_in_dict:
                    setattr(mod, target_attr, orig)
                else:
                    mod.__dict__.pop(target_attr, None)

    def __dir__(self) -> list[str]:
        return sorted(set(self.__dict__) | set(self._facade_modules) | set(self._facade_aliases))


def make_facade(
    namespace: dict[str, Any],
    *,
    modules: dict[str, str],
    aliases: dict[str, str],
) -> None:
    """Attach lazy attribute forwarding to the module described by `namespace`."""
    module = sys.modules[namespace["__name__"]]
    object.__setattr__(module, "_facade_modules", modules)
    object.__setattr__(module, "_facade_aliases", aliases)
    object.__setattr__(module, "_orig_sub_attrs", {})
    module.__class__ = _LazyFacade
