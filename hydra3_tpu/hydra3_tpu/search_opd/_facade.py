from __future__ import annotations

import sys
import types
from importlib import import_module
from typing import Any


def install_forwarder(
    module_name: str,
    package: str | None,
    exports: dict[str, str],
    submodules: tuple[str, ...],
) -> None:
    """Route post-import attribute assignments on a facade to its owning submodules."""
    module = sys.modules[module_name]
    pkg = package or module_name.rpartition(".")[0]

    class _FacadeModule(types.ModuleType):
        _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, bool, Any]]]

        def __setattr__(self, name: str, value: object) -> None:
            if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
                super().__setattr__(name, value)
                return
            orig_map: dict[str, list[tuple[types.ModuleType, bool, Any]]] | None = (
                self.__dict__.get("_orig_sub_attrs")
            )
            if orig_map is None:
                orig_map = {}
                object.__setattr__(self, "_orig_sub_attrs", orig_map)
            record_orig = name not in orig_map
            saved: list[tuple[types.ModuleType, bool, Any]] = []
            seen: set[int] = set()
            owner_rel = exports.get(name)
            targets: list[tuple[types.ModuleType, bool]] = []
            if owner_rel is not None:
                owner_mod = import_module(owner_rel, pkg)
                seen.add(id(owner_mod))
                targets.append((owner_mod, True))
            for sub in submodules:
                sub_mod = import_module(f".search_opd.{sub}", pkg)
                if id(sub_mod) not in seen:
                    seen.add(id(sub_mod))
                    targets.append((sub_mod, False))
            for sub_mod, is_owner in targets:
                if is_owner or name in sub_mod.__dict__:
                    if record_orig:
                        existed = name in sub_mod.__dict__
                        saved.append((sub_mod, existed, sub_mod.__dict__.get(name)))
                    setattr(sub_mod, name, value)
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
            orig_map: dict[str, list[tuple[types.ModuleType, bool, Any]]] | None = (
                self.__dict__.get("_orig_sub_attrs")
            )
            saved = orig_map.pop(name, None) if orig_map is not None else None
            if name in self.__dict__ or saved is None:
                super().__delattr__(name)
            if saved is not None:
                for sub_mod, existed, orig in saved:
                    if existed:
                        setattr(sub_mod, name, orig)
                    elif name in sub_mod.__dict__:
                        delattr(sub_mod, name)

    if "__all__" not in module.__dict__:
        object.__setattr__(
            module,
            "__all__",
            sorted(name for name in exports if not name.startswith("_")),
        )
    object.__setattr__(module, "_orig_sub_attrs", {})
    module.__class__ = _FacadeModule
