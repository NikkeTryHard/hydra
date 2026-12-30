"""Compatibility facade for the frozen legacy `stem_pack_3g_vmem` kernel implementation."""

from __future__ import annotations

import sys
import types

from .legacy import stem_pack_3g_vmem as _legacy

for _name in dir(_legacy):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_legacy, _name)
__all__ = [name for name in dir(_legacy) if not name.startswith("__")]

_MISSING = object()


def __getattr__(name: str) -> object:
    return getattr(_legacy, name)


class _FacadeModule(types.ModuleType):
    _orig_legacy_attrs: dict[str, object]

    def __setattr__(self, name: str, value: object) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_legacy_attrs":
            super().__setattr__(name, value)
            return
        orig_map: dict[str, object] | None = self.__dict__.get("_orig_legacy_attrs")
        if orig_map is None:
            orig_map = {}
            object.__setattr__(self, "_orig_legacy_attrs", orig_map)
        record_orig = name not in orig_map
        if record_orig:
            orig_map[name] = _legacy.__dict__.get(name, _MISSING)
            setattr(_legacy, name, value)
        else:
            orig = orig_map[name]
            if orig is not _MISSING and value is orig:
                setattr(_legacy, name, orig)
                orig_map.pop(name, None)
            else:
                setattr(_legacy, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        if (name.startswith("__") and name.endswith("__")) or name == "_orig_legacy_attrs":
            super().__delattr__(name)
            return
        orig_map: dict[str, object] | None = self.__dict__.get("_orig_legacy_attrs")
        has_saved = False
        orig: object = _MISSING
        if orig_map is not None and name in orig_map:
            has_saved = True
            orig = orig_map.pop(name)
        if name in self.__dict__ or not has_saved:
            super().__delattr__(name)
        if has_saved:
            if orig is _MISSING:
                if name in _legacy.__dict__:
                    delattr(_legacy, name)
            else:
                setattr(_legacy, name, orig)


_facade_mod = sys.modules[__name__]
object.__setattr__(_facade_mod, "_orig_legacy_attrs", {})
_facade_mod.__class__ = _FacadeModule


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_legacy)))
