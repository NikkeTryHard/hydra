"""Compatibility gateway for Hydra 7.1.1 policy inference (split into ext.hydra711)."""

from __future__ import annotations

import importlib
from typing import Any

_MODS = {
    "weights": (
        "json math dataclass Path NamedTuple jax jnp np st_safe_open st_load_numpy "
        "V71_SEQ_LEN V71_TILE_FACES V71_SEAT_TOKENS V71_SELF_SEAT_TOKEN V71_MATCH_TOKEN "
        "V71_TOKEN_WIDTH V71_ACTION_WIDTH V71_ACTION_KIND_COUNT V71_MAX_LEGAL_CANDS "
        "V71_SCALAR_FLAG_COUNT V71_LOGIT_SOFTCAP V71_RMS_EPS _VALID_PRECS Hydra711Config "
        "Hydra711Params expected_v71_safetensors_specs _validate_v71_config "
        "_parse_v71_metadata_config load_hydra711_config pack_hydra711_params "
        "init_synthetic_hydra711_params load_hydra711_params_and_config load_hydra711_params "
        "_normalize_precision"
    ),
    "backbone": (
        "_linear _bmm_nn _rmsnorm _source_rstd _attnres_rmsnorm_list _attnres_rmsnorm "
        "_is_tpu_target _hydra711_encoder_xla"
    ),
    "scorer": "_decode_v71_descriptors _score_candidates_factored _score_candidates_direct",
    "infer": "Any lax hydra711_forward_batch hydra711_forward_pallas make_hydra711_jit",
    "vmem": (
        "V711_DEPTH V711_FF V711_HEADS V711_SEQ_LEN V711_WIDTH Hydra711ScorerVmemWeights "
        "Hydra711VmemWeights hydra711_edit_scorer_vmem_pallas hydra711_rollout_pallas "
        "hydra711_rollout_pallas_tiled hydra711_stem_pack_3g_pallas "
        "pack_hydra711_scorer_vmem_weights pack_hydra711_vmem_weights"
    ),
}
_NAMES = {name: mod for mod, names in _MODS.items() for name in names.split()}


def __getattr__(name: str) -> Any:
    try:
        mod = _NAMES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    if mod == "vmem":
        # Compatibility gateway to the split ext.arch.v6e VMEM package.
        module = importlib.import_module(".hydra711_rollout_vmem", __package__)
    else:
        module = importlib.import_module(f".hydra711.{mod}", __package__)
    value = getattr(module, name)
    globals()[name] = value
    return value


_ALL_NAMES = (
    "V71_ACTION_KIND_COUNT",
    "V71_ACTION_WIDTH",
    "V71_LOGIT_SOFTCAP",
    "V71_MATCH_TOKEN",
    "V71_MAX_LEGAL_CANDS",
    "V71_RMS_EPS",
    "V71_SCALAR_FLAG_COUNT",
    "V71_SEAT_TOKENS",
    "V71_SELF_SEAT_TOKEN",
    "V71_SEQ_LEN",
    "V71_TILE_FACES",
    "V71_TOKEN_WIDTH",
    "Hydra711Config",
    "Hydra711Params",
    "Hydra711ScorerVmemWeights",
    "Hydra711VmemWeights",
    "expected_v71_safetensors_specs",
    "hydra711_forward_batch",
    "hydra711_forward_pallas",
    "init_synthetic_hydra711_params",
    "load_hydra711_config",
    "load_hydra711_params",
    "load_hydra711_params_and_config",
    "make_hydra711_jit",
    "pack_hydra711_params",
    "pack_hydra711_scorer_vmem_weights",
    "pack_hydra711_vmem_weights",
)
__all__ = [name for name in _ALL_NAMES if name]
