"""Package facade preserving the original hydra3_tpu.s3_symmetry module API."""

from __future__ import annotations

import sys
import types
from typing import Any

from . import ops, tables

_SUBMODULES = (tables, ops)


class _S3SymmetryModule(types.ModuleType):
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
_facade_mod.__class__ = _S3SymmetryModule


def __dir__() -> list[str]:
    return sorted(set(globals()) | {name for mod in _SUBMODULES for name in dir(mod)})


__all__ = [
    "GREEN_COL_IDX",
    "GREEN_FACES",
    "MELD_KIND_COLS",
    "MELD_SUIT_COLS",
    "S3_ACTION_ID_LUT",
    "S3_COMPOSE",
    "S3_DESC_FACE_LUT",
    "S3_GREEN_MASK_34",
    "S3_INV_PERMS",
    "S3_INV_PERM_IDS",
    "S3_MELD_SUIT_IDX_LUT",
    "S3_MELD_SUIT_LUT",
    "S3_NUM_PERMS",
    "S3_PERMS",
    "S3_TILE37_GATHER",
    "S3_TILE37_LUT",
    "S3_TOKEN39_GATHER",
    "SUIT_DISC_COL_START",
    "compose_perm_id",
    "invert_perm_id",
    "permute_b1_cd1",
    "permute_b2_mask_u32",
    "permute_desc_bk",
    "permute_events_u32",
    "permute_priv_extra",
    "permute_privq_batch",
    "permute_tok_ext",
    "permute_tok_pub",
    "permute_tok_pub_packed",
    "project_s3_equiv_grads",
    "project_s3_equiv_params",
    "sanitize_tok_pub_s3",
    "sanitize_tok_pub_s3_packed",
]
