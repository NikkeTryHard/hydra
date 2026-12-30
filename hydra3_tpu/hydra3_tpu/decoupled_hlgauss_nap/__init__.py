"""Pure-JAX Decoupled-GAE, HL-Gauss/Rank-4, NaP, and DAPO/CISPO package facade."""

from __future__ import annotations

from importlib import import_module as _import_module
from re import findall as _findall
from typing import Any

if not __package__:
    import sys as _sys
    from pathlib import Path as _Path

    __path__ = [str(_Path(__file__).resolve().parent)]
    __package__ = __name__
    if __name__ not in _sys.modules:
        import types as _types

        _mod = _types.ModuleType(__name__)
        _mod.__path__ = __path__
        _sys.modules[__name__] = _mod

_LAZY_EXPORTS = {
    "._gae_hlgauss": _findall(
        r"\S+",
        "DEFAULT_RANK4_UTILITIES DEFAULT_READOUT_KEYS DEFAULT_EXCLUDE_LEAF_NAMES "
        "VAPO_DEFAULT_ALPHA_LEN _LOG_RATIO_CLIP _F32 _is_bool_scalar _check_int _check_float "
        "_is_array_like _safe_frob_parts safe_frob_norm_jax extract_frob_norms_jax _masked_mean "
        "_episode_lengths_from_dones compute_decoupled_gae_jax _validate_hl_cfg "
        "hl_gauss_targets_jax hl_gauss_ce_loss_and_expectation_jax rank4_ce_loss_and_utility_jax "
        "math Sequence Any jax jnp lax",
    ),
    "._nap_policy": _findall(
        r"\S+",
        "_scale_frob _is_bias_leaf _matches_readout _resolve_target_norm "
        "apply_nap_and_readout_cap_jax apply_singular_clip_jax _policy_prep _policy_metrics "
        "_top_adv_mask dapo_clip_higher_loss_jax cispo_policy_loss_jax contextlib",
    ),
}

_EXPORTS_BY_NAME = {name: mod for mod, group in _LAZY_EXPORTS.items() for name in group}


def __getattr__(name: str) -> Any:
    mod = _EXPORTS_BY_NAME.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(_import_module(mod, __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS_BY_NAME))


__all__ = [name for name in _EXPORTS_BY_NAME if not name.startswith("_")]
