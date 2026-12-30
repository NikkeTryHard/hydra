"""Kernel 3 (Wave-7 SOL): Zero-Spill Sub-Tiled Fused Block-AttnRes + RMSNorm + SwiGLU FFN + ResAdd.

Wave-7 TPU v6e hardware upgrades over Wave-5/6:
- Zero-Spill `m_sub=256` outer pipeline + `(v_rows=32/64, 128)` VPU sub-tiling:
  * Replaces Wave-5/6's un-subtiled `m_tile=1024` VPU body (which held `M=4` `xs` = 6 MiB
    and `gu/g/u/sig/silu/d_act/dsilu` = 28 MiB = 1,024+ VREGs live -> catastrophic VMEM spills!)
    with on-demand `s_refs[k]` reloads and register-safe `(32, 128)` / `(64, 128)` VPU chunks
    (peak `<= 16` VREGs Fwd, `<= 24` VREGs Bwd -> ZERO spills inside v6e's 32-VREG file!).
  * Python-unrolls the `m_tile // m_sub` (4) outer FFN chunks and `W // 128` (3) W-chunks so
    Mosaic TPU LLO software-pipelines MXU `w_gate_up`, VPU SwiGLU, MXU `w_down`, and DMA.
- Pre-summed `3x128` W=384 chunks in AttnRes & Pre-FFN RMSNorm before ONE 128-lane XLU
  reduction (3.0x fewer XLU ops!).
- Folds the 11-token `117/128` superblock `dy` pad-mask directly INSIDE `_ffn_fused_ar_bwd_pallas`
  (eliminating the standalone XLA `dy` pad-mask HBM copy = 810 MB/step saved!).
- Zero-duplicate-VMEM `dW` accumulators: `out_specs` live in `pltpu.HBM` and flush once at
  `pid == n_tiles - 1` via `pltpu.make_async_copy`, cutting `dW` VMEM in half!
- Keeps selective remat (`w_gate_up`) strictly inside VMEM (zero HBM `gu` spill!).
"""

from __future__ import annotations

import sys
import types
from importlib import import_module as _import_module
from typing import Any as _Any

_EXPORTS_BY_NAME: dict[str, str] = {
    "partial": ".op",
    "jax": ".fwd",
    "jnp": ".fwd",
    "lax": ".fwd",
    "make_tpu_compiler_params": ".fwd",
    "pl": ".fwd",
    "pltpu": ".fwd",
    "_LOG2E": ".fwd",
    "_choose_tiles": ".op",
    "_ffn_fused_ar_fwd_pallas": ".fwd",
    "_ffn_fused_ar_bwd_pallas": ".bwd",
    "make_ffn_fused_ar_op": ".op",
    "make_ffn_selremat_op": ".op",
}


def __getattr__(name: str) -> _Any:
    mod = _EXPORTS_BY_NAME.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_import_module(mod, __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS_BY_NAME))


_MISSING = object()


def _install_forwarder(module_name: str, exports: dict[str, str]) -> None:
    module = sys.modules[module_name]
    package = module.__package__ or module_name.rpartition(".")[0]
    submodules = tuple(dict.fromkeys(exports.values()))

    class _FacadeModule(types.ModuleType):
        _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, bool, _Any]]]

        def __setattr__(self, name: str, value: object) -> None:
            if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
                super().__setattr__(name, value)
                return
            orig_map: dict[str, list[tuple[types.ModuleType, bool, _Any]]] | None = (
                self.__dict__.get("_orig_sub_attrs")
            )
            if orig_map is None:
                orig_map = {}
                object.__setattr__(self, "_orig_sub_attrs", orig_map)
            record_orig = name not in orig_map

            # Phase 1: import ALL backing submodules before any setattr mutation.
            owner = exports.get(name)
            rel_order = tuple(dict.fromkeys(r for r in (owner, *submodules) if r is not None))
            loaded = [(rel, _import_module(rel, package)) for rel in rel_order]
            targets: list[tuple[types.ModuleType, str]] = []
            seen: set[tuple[int, str]] = set()
            for rel, mod in loaded:
                key = (id(mod), name)
                if key in seen:
                    continue
                if rel == owner or name in mod.__dict__:
                    seen.add(key)
                    targets.append((mod, name))

            # Phase 2: record pre-patch originals, then apply setattr or restore-and-pop.
            if record_orig:
                saved: list[tuple[types.ModuleType, bool, _Any]] = []
                for mod, target_attr in targets:
                    existed = target_attr in mod.__dict__
                    orig = (
                        mod.__dict__[target_attr]
                        if existed
                        else getattr(mod, target_attr, _MISSING)
                    )
                    saved.append((mod, existed, orig))
                if saved:
                    orig_map[name] = saved
                for mod, target_attr in targets:
                    setattr(mod, target_attr, value)
            else:
                existing = orig_map[name]
                if all(orig is not _MISSING and value is orig for _, _, orig in existing):
                    for mod, existed, orig in existing:
                        if existed:
                            setattr(mod, name, orig)
                        else:
                            mod.__dict__.pop(name, None)
                    orig_map.pop(name, None)
                else:
                    for mod, target_attr in targets:
                        setattr(mod, target_attr, value)
            super().__setattr__(name, value)

        def __delattr__(self, name: str) -> None:
            if (name.startswith("__") and name.endswith("__")) or name == "_orig_sub_attrs":
                super().__delattr__(name)
                return
            orig_map: dict[str, list[tuple[types.ModuleType, bool, _Any]]] | None = (
                self.__dict__.get("_orig_sub_attrs")
            )
            saved = orig_map.pop(name, None) if orig_map is not None else None
            if name in self.__dict__ or saved is None:
                super().__delattr__(name)
            if saved is not None:
                for mod, existed, orig in saved:
                    if existed:
                        setattr(mod, name, orig)
                    else:
                        mod.__dict__.pop(name, None)

    object.__setattr__(module, "_orig_sub_attrs", {})
    module.__class__ = _FacadeModule


_install_forwarder(__name__, _EXPORTS_BY_NAME)
__all__ = [name for name in _EXPORTS_BY_NAME if not name.startswith("_")]
