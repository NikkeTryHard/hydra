"""Compatibility gateway for Hydra 7.1.1 VMEM Pallas kernels (split into arch.v6e.hydra711_vmem)."""

from __future__ import annotations

import importlib
from typing import Any

_MODS = {
    "pack_weights": (
        "math Any NamedTuple jax jnp lax V711_SEQ_LEN V711_TILE_FACES V711_SEAT_TOKENS "
        "V711_SELF_SEAT_TOKEN V711_MATCH_TOKEN V711_TOKEN_WIDTH V711_MAX_LEGAL_CANDS "
        "V711_ACTION_KIND_COUNT V711_SCALAR_FLAG_COUNT V711_DEPTH V711_WIDTH V711_HEADS "
        "V711_HEAD_DIM V711_FF V711_NUM_SOURCES V711_NUM_QUERIES _LOG2E _INV_W _INV_SQRT_W "
        "_INV_HD _SCALE_LOG2 _OFF_G_PA _OFF_G_Q _OFF_G_K _OFF_G_POST_A _VEC_ATTN_ROWS "
        "_FF_OFF_G_PF _FF_OFF_G_POST_F _FF_OFF_FF0_B _VEC_FF_ROWS _VEC_ROWS choose_v711_sb_c "
        "Hydra711VmemWeights pack_hydra711_vmem_weights _init_paired_2sb_zeros _Stage4LCohort "
        "_q_row_for_s Hydra711ScorerVmemWeights pack_hydra711_scorer_vmem_weights "
        "_tile_cand_words_u32 _pack_v71_cands_4words_u32 _pack_own_cr_sub "
        "_decode_v71_compact_tile"
    ),
    "stem_attn": (
        "make_tpu_compiler_params pl pltpu _pack_v0_3g_bf16 _unpack_3g _row_valid_mask_64 "
        "hydra711_rollout_pallas hydra711_stem_pack_3g_pallas"
    ),
    "op": (
        "np _lp_kw _sum8 _sum4 _tile8 _tile4 _fast_sigmoid_tanh _gelu_exact_vpu "
        "_build_mask_128_np _build_sel_ctx_40_np _MASK_128_NP _SEL_CTX_40_NP"
    ),
    "mega_kernel": (
        "_hydra711_stage_4l_vmem_pallas _hydra711_2x4l_vmem_pallas hydra711_rollout_pallas_tiled"
    ),
    "": "_ScorerSlot hydra711_edit_scorer_vmem_pallas",
}
_PREFIX = ".arch.v6e.hydra711_vmem"
_NAMES = {name: mod for mod, names in _MODS.items() for name in names.split()}


def __getattr__(name: str) -> Any:
    try:
        mod = _NAMES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    # Compatibility gateway: dispatch lazily to the ext.arch.v6e VMEM package.
    suffix = f"{_PREFIX}.{mod}" if mod else _PREFIX
    module = importlib.import_module(suffix, __package__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_NAMES))


_ALL_NAMES = (
    "V711_DEPTH",
    "V711_FF",
    "V711_HEADS",
    "V711_HEAD_DIM",
    "V711_NUM_QUERIES",
    "V711_NUM_SOURCES",
    "V711_SEQ_LEN",
    "V711_WIDTH",
    "Hydra711ScorerVmemWeights",
    "Hydra711VmemWeights",
    "choose_v711_sb_c",
    "hydra711_edit_scorer_vmem_pallas",
    "hydra711_rollout_pallas",
    "hydra711_rollout_pallas_tiled",
    "hydra711_stem_pack_3g_pallas",
    "pack_hydra711_scorer_vmem_weights",
    "pack_hydra711_vmem_weights",
)
__all__ = [name for name in _ALL_NAMES if name]
