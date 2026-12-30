"""Lazy attribute-forwarding facade helpers for split backbone kernel modules."""

from __future__ import annotations

import sys
from importlib import import_module
from types import ModuleType


def setup(module_name: str, submodules: tuple[str, ...], all_names: list[str]) -> None:
    """Install lazy re-exports and patch propagation on an existing facade module."""
    mod = sys.modules[module_name]
    package = mod.__package__

    def _load() -> tuple[ModuleType, ...]:
        return tuple(import_module(f"{package}.arch.v6e.backbone.{n}") for n in submodules)

    def __getattr__(name: str) -> object:
        for sub in _load():
            try:
                value = getattr(sub, name)
            except AttributeError:
                continue
            mod.__dict__[name] = value
            return value
        raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

    def __dir__() -> list[str]:
        return sorted({*mod.__dict__, *all_names, *(n for sub in _load() for n in dir(sub))})

    class _FacadeModule(ModuleType):
        _orig_sub_attrs: dict[str, list[tuple[ModuleType, bool, object]]]

        def __setattr__(self, name: str, value: object) -> None:
            if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
                super().__setattr__(name, value)
                return
            orig_map: dict[str, list[tuple[ModuleType, bool, object]]] | None = self.__dict__.get(
                "_orig_sub_attrs"
            )
            if orig_map is None:
                orig_map = {}
                object.__setattr__(self, "_orig_sub_attrs", orig_map)
            record_orig = name not in orig_map
            saved: list[tuple[ModuleType, bool, object]] = []
            seen: set[int] = set()
            for sub in _load():
                if id(sub) in seen:
                    continue
                seen.add(id(sub))
                if name in sub.__dict__:
                    if record_orig:
                        saved.append((sub, True, sub.__dict__[name]))
                    setattr(sub, name, value)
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
            orig_map: dict[str, list[tuple[ModuleType, bool, object]]] | None = self.__dict__.get(
                "_orig_sub_attrs"
            )
            saved = orig_map.pop(name, None) if orig_map is not None else None
            if name in self.__dict__ or saved is None:
                super().__delattr__(name)
            if saved is not None:
                for sub, existed, orig in saved:
                    if existed:
                        setattr(sub, name, orig)
                    elif name in sub.__dict__:
                        delattr(sub, name)

    mod.__dict__["__getattr__"] = __getattr__
    mod.__dict__["__dir__"] = __dir__
    mod.__all__ = all_names
    object.__setattr__(mod, "_orig_sub_attrs", {})
    mod.__class__ = _FacadeModule
