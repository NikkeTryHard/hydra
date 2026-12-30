"""Unified Double-Buffered Ping/Pong Canonical 8,192g TPU External Evaluator (ADR-V72-054).

Supports all 4 canonical opponents natively on TPU v6e-1 with zero local RTX 5070 dependency:
  - `mortal0308` (FP32 default, or TF32/BF16) via `hydra3_tpu.ext.mortal_net`
  - `epsilon760` (TF32 default, or FP32/BF16) via `hydra3_tpu.ext.epsilon_net`
  - `v71`        (Hydra 7.1.1 BF16 default, or TF32/FP32) via `hydra3_tpu.ext.hydra711_net`
  - `v72`        (Hydra 7.2 BF16 Pallas Tier-2) via `hydra3_tpu.model` / `eval_tpu`

Provides:
  - Exact 1:1 CUDA statistical certification (`v72_eval_stats.cpp` + `v72_eval_stats_aivat.cpp`):
    K=8 cross-fitted simplex-preserving zero-intercept 20-ch AIVAT ridge with Sherman-Morrison
    LOO-PRESS, exact Student-t 95% CIs, Welch-Satterthwaite bidirectional df, Anytime-Valid
    AsympCS 95% bounds, Delta-Method Stable Dan SEs, Hotelling T^2 omnibus zero-bias guard,
    Hausman drift z, pure 1v3 `combat` + `combat_3v1` + `combat_all`, and 100% ClearML-compatible
    JSON output (`scripts/v72_clearml_eval_log.py` / `v7/v7.2/infra/clearml_v72_tailer.py`).
  - Double-buffered 2-cohort CPU||TPU ping-pong engine overlapping multi-threaded C++ host
    step/obs/SP encoding (`ThreadPoolExecutor(max_workers=1)`) with async TPU JIT execution.
  - Fixed static `B_nn` buckets (`128 / 256 / 384 / 512 / 576|640 / 1024`) for zero XLA recompiles.
  - Optional steady-state XProf capture (`profile_xprof_dir`).
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any


class _EvalExtTpuFacade(types.ModuleType):
    """Lazy compatibility facade forwarding reads and monkeypatch writes to `ext.eval_ext`."""

    _orig_sub_attrs: dict[str, list[tuple[types.ModuleType, bool, Any]]]

    def __getattr__(self, name: str) -> Any:
        pkg = importlib.import_module(".eval_ext", __package__)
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
        pkg = importlib.import_module(".eval_ext", __package__)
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
_facade_mod.__class__ = _EvalExtTpuFacade


def __dir__() -> list[str]:
    pkg = importlib.import_module(".eval_ext", __package__)
    return sorted(set(globals()) | set(dir(pkg)))
