"""Packed rollout and boot-value inference parameter structs."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax

from ..config import (
    V72ModelConfig,
)
from ..eval_tpu import (
    _EVENT_GRU_KEYS,
    _NON_BACKBONE_PREFIXES,
    EvalInferParams,
)
from ..model import ParamsDict
from ..safetensors_io import (
    BOARDMIX_BASE_KEYS,
)
from .raw_views import RolloutInferParams, rollout_infer_params_to_dict


def _rollout_to_eval_infer(inf: RolloutInferParams) -> EvalInferParams:
    """Zero-copy view of `RolloutInferParams` as `EvalInferParams` for external `search_opd_tpu`."""
    return EvalInferParams(
        stacked_w=inf.stacked_w,
        raw_backbone=inf.raw_backbone,
        stem_w=inf.stem_w,
        stem_pos_emb=inf.stem_pos_emb,
        stem_gamma=inf.stem_gamma,
        event_gru=inf.event_gru,
        scorer_w_tile_prim=inf.scorer_w_tile_prim,
        scorer_w_tile_edit=inf.scorer_w_tile_edit,
        scorer_w_seat=inf.scorer_w_seat,
        scorer_w_glob=inf.scorer_w_glob,
        scorer_w_mid=inf.scorer_w_mid,
        scorer_b_mid=inf.scorer_b_mid,
        scorer_w_out=inf.scorer_w_out,
        scorer_b_out=inf.scorer_b_out,
        scorer_shared_35=inf.scorer_shared_35,
        scorer_w_q_rank4=inf.scorer_w_q_rank4,
        scorer_b_q_rank4=inf.scorer_b_q_rank4,
        stem_w_ext=inf.stem_w_ext,
        scorer_w_hero_seat=inf.scorer_w_hero_seat,
        scorer_chi_geom_emb=inf.scorer_chi_geom_emb,
        scorer_w_cand_feat=inf.scorer_w_cand_feat,
        stem_boardmix=inf.stem_boardmix,
        stem_bm_ext=inf.stem_bm_ext,
        scorer_w_cand_direct=inf.scorer_w_cand_direct,
        readout_w_tile=inf.readout_w_tile,
        readout_b_tile=inf.readout_b_tile,
        readout_w_glob=inf.readout_w_glob,
        readout_b_glob=inf.readout_b_glob,
        retro_alpha=inf.retro_alpha,
        w_censor=inf.w_censor,
    )


_CRITIC_HEAD_KEYS: tuple[str, ...] = (
    "critic.pma_seeds",
    "critic.w_in",
    "critic.b_in",
    "critic.w_sb1",
    "critic.alpha_sb1",
    "critic.w_sb2",
    "critic.alpha_sb2",
    "critic.w_rank4",
    "critic.b_rank4",
    "critic.w_hlgauss",
    "critic.b_hlgauss",
)
_CRITIC_HEAD_KEYS_PERM24: tuple[str, ...] = (
    "critic.pma_seeds",
    "critic.w_in",
    "critic.b_in",
    "critic.w_sb1",
    "critic.alpha_sb1",
    "critic.w_sb2",
    "critic.alpha_sb2",
    "critic.w_perm24",
    "critic.b_perm24",
    "critic.w_hlgauss",
    "critic.b_hlgauss",
)


class BootValInferParams(NamedTuple):
    """Slim 36-leaf PyTree for PrivQ ValueHead bootstrap (`_fork_boot_val`: 0 scorer/belief leaves)."""

    stacked_w: Any
    raw_backbone: ParamsDict | None
    stem_w: jax.Array
    stem_pos_emb: jax.Array
    stem_gamma: jax.Array
    event_gru: tuple[jax.Array, ...] | None
    critic_head: tuple[jax.Array, ...]
    stem_w_ext: jax.Array | None = None
    stem_boardmix: tuple[jax.Array, ...] | None = None
    stem_bm_ext: jax.Array | None = None
    retro_alpha: jax.Array | None = None
    w_censor: jax.Array | None = None


def pack_boot_val_infer_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    stacked_w: Any = None,
) -> BootValInferParams:
    """Build slim 36-leaf `BootValInferParams` for `_fork_boot_val` (+1 `stem_w_ext` on v7.3)."""
    sw = stacked_w if stacked_w is not None else params.get("_stacked_rollout_w")
    raw_bb: ParamsDict | None = (
        None
        if sw is not None
        else {k: v for k, v in params.items() if not k.startswith(_NON_BACKBONE_PREFIXES)}
    )
    eg: tuple[jax.Array, ...] | None = (
        tuple(params[k] for k in _EVENT_GRU_KEYS)
        if (cfg.enable_event_gru and ("event_gru.emb_table" in params))
        else None
    )
    eg_retro_alpha: jax.Array | None = (
        params.get("event_gru.retro_alpha")
        if (cfg.enable_event_gru and cfg.retro_event_residual)
        else None
    )
    eg_w_censor: jax.Array | None = (
        params.get("event_gru.w_censor")
        if (cfg.enable_event_gru and cfg.retro_event_residual)
        else None
    )
    bm: tuple[jax.Array, ...] | None = (
        tuple(params[k] for k in BOARDMIX_BASE_KEYS)
        if (cfg.enable_boardmix and all(k in params for k in BOARDMIX_BASE_KEYS))
        else None
    )
    bm_ext: jax.Array | None = (
        params.get("stem.bm_ext") if (bm is not None and cfg.enable_boardmix) else None
    )
    crit_keys = _CRITIC_HEAD_KEYS_PERM24 if cfg.uses_critic_perm24 else _CRITIC_HEAD_KEYS
    crit_h = tuple(params[k] for k in crit_keys)
    return BootValInferParams(
        stacked_w=sw,
        raw_backbone=raw_bb,
        stem_w=params["stem.w"],
        stem_pos_emb=params["stem.pos_emb"],
        stem_gamma=params["stem.gamma"],
        event_gru=eg,
        critic_head=crit_h,
        stem_w_ext=params.get("stem.w_ext"),
        stem_boardmix=bm,
        stem_bm_ext=bm_ext,
        retro_alpha=eg_retro_alpha,
        w_censor=eg_w_censor,
    )


def boot_val_infer_params_to_dict(inf: BootValInferParams) -> ParamsDict:
    """Zero-runtime-cost trace-time view of `BootValInferParams` as a `ParamsDict`."""
    d: ParamsDict = {}
    if inf.raw_backbone is not None:
        d.update(inf.raw_backbone)
    if inf.stacked_w is not None:
        d["_stacked_rollout_w"] = inf.stacked_w
    d["stem.w"] = inf.stem_w
    d["stem.pos_emb"] = inf.stem_pos_emb
    d["stem.gamma"] = inf.stem_gamma
    if inf.stem_w_ext is not None:
        d["stem.w_ext"] = inf.stem_w_ext
    if inf.stem_boardmix is not None:
        for k, arr in zip(BOARDMIX_BASE_KEYS, inf.stem_boardmix, strict=True):
            d[k] = arr
    if inf.stem_bm_ext is not None:
        d["stem.bm_ext"] = inf.stem_bm_ext
    if inf.event_gru is not None:
        for k, arr in zip(_EVENT_GRU_KEYS, inf.event_gru):
            d[k] = arr
    if inf.retro_alpha is not None:
        d["event_gru.retro_alpha"] = inf.retro_alpha
    if inf.w_censor is not None:
        d["event_gru.w_censor"] = inf.w_censor
    crit_keys = (
        _CRITIC_HEAD_KEYS_PERM24
        if (len(inf.critic_head) >= 9 and int(inf.critic_head[7].shape[0]) == 24)
        else _CRITIC_HEAD_KEYS
    )
    for k, arr in zip(crit_keys, inf.critic_head, strict=True):
        d[k] = arr
    return d


def _as_params_dict(
    p: RolloutInferParams | EvalInferParams | BootValInferParams | ParamsDict,
) -> ParamsDict:
    if isinstance(p, (RolloutInferParams, EvalInferParams)):
        return rollout_infer_params_to_dict(p)
    if isinstance(p, BootValInferParams):
        return boot_val_infer_params_to_dict(p)
    return p
