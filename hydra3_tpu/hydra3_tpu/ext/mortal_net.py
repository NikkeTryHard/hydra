"""Mortal v4 (`0308`, `b54c256`) FP32/TF32/BF16 JAX neural backbone + Dueling DQN.

Bit-exact JAX counterpart to `hydra3_cpp/cuda/ext/mortal_v4_net.cu` and
`scripts/export_ext_weights.py`:
- Loads all 549 FP32 tensors from `mortal_0308.safetensors` with strict key, shape, dtype,
  and finiteness verification.
- Pre-stacks all 54 residual blocks along axis 0 and pre-splits every `Conv1d(k=3, pad=1)`
  weight `(Cout, 3 * Cin)` into contiguous 3-tap matmul matrices `[3, Cin, Cout]`, turning
  every convolution into 3 MXU-friendly GEMMs with zero `im2col` HBM copies.
- `mortal_v4_forward_xla` runs the exact 54-block trunk via `jax.lax.scan` (< 3s compile).
- `mortal_v4_forward` dispatches the 54-block trunk to the vertically fused VMEM-resident
  Pallas Mosaic TPU kernel (`mortal_b54_pallas`) on TPU whenever `use_pallas=True` and
  `B % 16 == 0`, with seamless fallback to `mortal_v4_forward_xla`.
- `mortal_v4_forward_packed` runs a zero-concat permuted 3-pass BF16 binary + FP32 continuous
  split-stem directly in tiled trunk layout (zero `concatenate.1`, zero `copy.20/21/22`).
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

_PUBLIC = (
    "MORTAL_ACT_SPACE",
    "MORTAL_CA_HIDDEN",
    "MORTAL_CONV_CH",
    "MORTAL_DQN_OUT",
    "MORTAL_EXPECTED_TENSORS",
    "MORTAL_FALLBACK_ACT",
    "MORTAL_FC_DIM",
    "MORTAL_FLAT_DIM",
    "MORTAL_HEAD_CH",
    "MORTAL_ILLEGAL_Q",
    "MORTAL_IN_CH",
    "MORTAL_NUM_BLOCKS",
    "MORTAL_PACKED_BIN_CH",
    "MORTAL_PACKED_BIN_WORDS",
    "MORTAL_PACKED_CONT_CH",
    "MORTAL_PACKED_SEGMENTS",
    "MORTAL_SEQ_LEN",
    "MortalV4Params",
    "expected_mortal_v4_specs",
    "load_mortal_v4_params",
    "make_synthetic_mortal_v4_params",
    "mish_f32",
    "mortal_v4_forward",
    "mortal_v4_forward_packed",
    "mortal_v4_forward_xla",
    "mortal_v4_head_dqn",
    "mortal_v4_stem",
    "mortal_v4_trunk_xla",
    "pack_mortal_obs_np",
    "unpack_mortal_obs_packed",
)
__all__ = list(_PUBLIC)


class _MortalNetFacade(types.ModuleType):
    """Lazy compatibility facade forwarding reads and monkeypatch writes to `ext.mortal`."""

    _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, bool, Any]]]

    def __getattr__(self, name: str) -> Any:
        pkg = importlib.import_module(".mortal", __package__)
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
        pkg = importlib.import_module(".mortal", __package__)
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
_facade_mod.__class__ = _MortalNetFacade


def __dir__() -> list[str]:
    pkg = importlib.import_module(".mortal", __package__)
    return sorted(set(globals()) | set(dir(pkg)))
