"""Vertically fused VMEM-resident Pallas Mosaic TPU v6e-1 kernel for Mortal v4 (`b54c256`).

Keeps the entire FP32 residual stream `[B_tile, 34, 256]` resident in VMEM across all 54
pre-activation residual blocks (zero HBM activation round-trips across 54 blocks), using:
- Full-cohort fused 3-tap Conv1d GEMM (`[M, 256] @ [256, 768]`) using native hardware 6-pass
  FP32 (`HIGHEST`), 3-pass TF32 (`HIGH`), or BF16 (`DEFAULT`) with 1x weight HBM DMA
  (`1.50 MiB`/block), 1x VMEM weight load per conv, and zero inner `scf.for` barriers inside
  the block body so Mosaic's LLO scheduler overlaps `MXU(A) || VPU(B)` <-> `MXU(B) || VPU(A)`
  continuously across base-pointer-disjoint cohorts (`bt_c=64/32/16/8`).
- Single-block `lax.fori_loop(0, num_blocks, ...)` with dynamic `slot = blk & 1` weight ring
  (2x smaller IMEM than duplicated pair loops) plus compact looped Prologue A and Epilogue B.
- VREG-safe `v = min(16, bt_c)` VPU chunks (`<= 21` peak live VREGs, zero VPU spills) and
  register-fused ChannelAttention (`conv1` shift-add + avg/max reduce -> 16-ch MLP with fused
  `sa || sm` Mish -> `vtanh` sigmoid gate with zero `ca_in` VMEM scratch).
- Optional fused `stem_3tap=True` prologue ingesting `[n_tiles, 2, 34*bt_c, 768]` directly from
  `mortal_v4_stem_packed` into `y3` scratch, eliminating all XLA stem tap-shift HBM round-trips.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

_PUBLIC = (
    "MORTAL_CA_HIDDEN",
    "MORTAL_CA_PAD",
    "MORTAL_CONV_CH",
    "MORTAL_IN_CH",
    "MORTAL_NUM_BLOCKS",
    "MORTAL_PACKED_BIN_BITS",
    "MORTAL_PACKED_BIN_CH",
    "MORTAL_PACKED_BIN_WORDS",
    "MORTAL_PACKED_CONT_CH",
    "MORTAL_PACKED_SEGMENTS",
    "MORTAL_SEQ_LEN",
    "MortalB54VmemWeights",
    "choose_mortal_bt_c",
    "estimate_mortal_vmem_mib",
    "mortal_b54_pallas",
    "mortal_b54_pallas_tiled",
    "pack_mortal_b54_vmem_weights",
    "pack_mortal_stem_split_weights",
)
__all__ = list(_PUBLIC)


class _MortalB54VmemFacade(types.ModuleType):
    """Compatibility gateway; dynamic import keeps ext root free of arch.v6e imports."""

    _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, bool, Any]]]

    def __getattr__(self, name: str) -> Any:
        pkg = importlib.import_module(".arch.v6e.mortal_vmem", __package__)
        return getattr(pkg, name)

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
        seen: set[int] = set()
        pkg = importlib.import_module(".arch.v6e.mortal_vmem", __package__)
        for mod in (pkg, *pkg._SUBMODULES):
            if id(mod) in seen:
                continue
            seen.add(id(mod))
            if name in vars(mod):
                if record_orig:
                    saved.append((mod, True, vars(mod)[name]))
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
                elif name in vars(mod):
                    delattr(mod, name)


_facade_mod = sys.modules[__name__]
object.__setattr__(_facade_mod, "_orig_sub_attrs", {})
_facade_mod.__class__ = _MortalB54VmemFacade


def __dir__() -> list[str]:
    pkg = importlib.import_module(".arch.v6e.mortal_vmem", __package__)
    return sorted(set(globals()) | set(dir(pkg)))
