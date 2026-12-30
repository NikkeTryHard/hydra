"""Compatibility facade for the refactored `ffn_selremat` kernel package."""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import Any as _Any

from .common.ffn_selremat import _install_forwarder

_EXPORTS_BY_NAME: dict[str, str] = {
    "partial": ".common.ffn_selremat.op",
    "jax": ".common.ffn_selremat.fwd",
    "jnp": ".common.ffn_selremat.fwd",
    "lax": ".common.ffn_selremat.fwd",
    "make_tpu_compiler_params": ".common.ffn_selremat.fwd",
    "pl": ".common.ffn_selremat.fwd",
    "pltpu": ".common.ffn_selremat.fwd",
    "_LOG2E": ".common.ffn_selremat.fwd",
    "_choose_tiles": ".common.ffn_selremat.op",
    "_ffn_fused_ar_fwd_pallas": ".common.ffn_selremat.fwd",
    "_ffn_fused_ar_bwd_pallas": ".common.ffn_selremat.bwd",
    "make_ffn_fused_ar_op": ".common.ffn_selremat.op",
    "make_ffn_selremat_op": ".common.ffn_selremat.op",
}


def __getattr__(name: str) -> _Any:
    mod = _EXPORTS_BY_NAME.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_import_module(mod, __package__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS_BY_NAME))


_install_forwarder(__name__, _EXPORTS_BY_NAME)
__all__ = [name for name in _EXPORTS_BY_NAME if not name.startswith("_")]
