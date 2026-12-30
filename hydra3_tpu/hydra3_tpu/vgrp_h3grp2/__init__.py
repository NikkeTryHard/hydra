"""H3GRP2 V_GRP value model package facade preserving the original module API."""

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
    "._core": _findall(
        r"\S+",
        "H3GRP2_MAGIC H3GRP2_VERSION H3GRP2_IN_DIM H3GRP2_H1 H3GRP2_H2 H3GRP2_OUT_DIM "
        "H3GRP2_HEADER_STRUCT H3GRP2_HEADER_BYTES H3GRP2_PARAM_COUNT H3GRP2_BIN_BYTES "
        "H3GRP2_SUDDEN_DEATH_ROUNDS H3GRP2_TARGET_SCORE K_PERMS_24 _build_perm24_matrix "
        "_PERM24_MAT_4X4_NP _K_PERMS_24_NP _H3GRP2_SPEC H3Grp2Params H3Grp2TrainState "
        "perm4_to_index ranks4_to_perm_index init_wind_from_dealer encode_h3grp2_features "
        "h3grp2_featurize scores_to_ranks4 agari_game_ends_jax h3grp2_plackett_luce_probs24 "
        "init_h3grp2_params init_h3grp2_state h3grp2_logits h3grp2_probs24 "
        "perms24_to_marginals4x4 reprice_marginals4x4 math struct NamedTuple jax jnp np "
        "UtilityMode payoff_vector",
    ),
    "._train": _findall(
        r"\S+",
        "h3grp2_predict h3grp2_predict_post_kyoku h3grp2_train_step _validate_h3grp2_numpy "
        "save_h3grp2_bin load_h3grp2_bin save_h3grp2_safetensors load_h3grp2_safetensors "
        "contextlib os Path Any st_load_numpy get_git_sha load_safetensors_metadata "
        "save_safetensors_numpy",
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
