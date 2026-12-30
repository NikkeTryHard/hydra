"""Rollout inference parameter views and packing helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import (
    V72ModelConfig,
)
from ..eval_tpu import (
    _EVENT_GRU_KEYS,
    _NON_BACKBONE_PREFIXES,
    EvalInferParams,
    _call_slices_fn,
    eval_infer_params_to_dict,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS as _TOK_META_ROWS,
)
from ..model import ParamsDict
from ..safetensors_io import (
    BOARDMIX_BASE_KEYS,
    CAND_DIRECT_KEY,
)


def _is_packed_raw_slices(slices: Mapping[str, Any]) -> bool:
    """Return True iff `slices` uses Wave-145 bit-packed `(tok_tile_u32, tok_meta_u16)` layout."""
    return bool(slices.get("packed_tok_pub", False)) or (
        ("tok_tile_u32" in slices) and ("tok_meta_u16" in slices)
    )


def _call_raw_k_slices_fn(
    fn: Any,
    k_steps: int,
    bc: int,
    *,
    wire_version: int = 6,
    packed_tok_pub: bool = False,
) -> dict[str, Any]:
    """Call `flat_raw_k_slices` forwarding `packed_tok_pub=True` only when enabled."""
    if not packed_tok_pub:
        return _call_slices_fn(fn, k_steps, bc, wire_version=wire_version)
    try:
        return fn(k_steps, bc, wire_version=int(wire_version), packed_tok_pub=True)
    except TypeError as exc:
        raise RuntimeError(
            "packed_tok_pub=True requires _mahcu_tpu_ext flat_raw_k_slices(..., packed_tok_pub=True); "
            "rebuild hydra3_tpu/cpp before running with --packed-tok-pub."
        ) from exc


def _extract_packed_col112_f32(tok_tile_u32: jax.Array) -> jax.Array:
    """Extract dense `col112` (`dama_yaku_live_frac`) `[..., 34]` f32 from `S2[104..120]`."""
    u32 = jnp.uint32
    lead = tok_tile_u32.shape[:-1]
    pairs = tok_tile_u32[..., 360:377].astype(u32)
    lo = lax.bitcast_convert_type(pairs << u32(16), jnp.float32)
    hi = lax.bitcast_convert_type(pairs & u32(0xFFFF0000), jnp.float32)
    return jnp.stack([lo, hi], axis=-1).reshape((*lead, 34))


def stamp_delta_u4(
    tok_or_meta: Any,
    du4: Any,
    *,
    n_rows: int | None = None,
) -> Any:
    """Stamp Hero `delta_u4` `[N, 4]` onto match row 38 `91:95` (`tok_pub[:, 38, 91:95]` or `tok_meta[:, 4, 91:95]`).

    Mutates NumPy arrays in-place (returning the array) and returns an updated JAX array for JAX inputs.
    """
    n_r = int(tok_or_meta.shape[-2])
    if n_r == 39:
        row_idx = 38
    elif n_r == _TOK_META_ROWS:
        row_idx = 4
    else:
        raise ValueError(
            f"stamp_delta_u4 expects token rows 39 (unpacked) or {_TOK_META_ROWS} (packed), "
            f"got shape {tok_or_meta.shape}"
        )
    N = int(du4.shape[0]) if n_rows is None else int(n_rows)
    if N <= 0:
        return tok_or_meta
    if isinstance(tok_or_meta, np.ndarray):
        vals_np = np.asarray(du4[:N])
        if tok_or_meta.dtype == np.uint16 and vals_np.dtype != np.uint16:
            vals_np = vals_np.astype(np.dtype(jnp.bfloat16)).view(np.uint16)
        elif tok_or_meta.dtype != vals_np.dtype:
            vals_np = vals_np.astype(tok_or_meta.dtype)
        tok_or_meta[:N, row_idx, 91:95] = vals_np
        return tok_or_meta
    vals_j = jnp.asarray(du4[:N])
    if tok_or_meta.dtype == jnp.uint16 and vals_j.dtype != jnp.uint16:
        vals_j = lax.bitcast_convert_type(vals_j.astype(jnp.bfloat16), jnp.uint16)
    elif tok_or_meta.dtype != vals_j.dtype:
        vals_j = vals_j.astype(tok_or_meta.dtype)
    return tok_or_meta.at[:N, row_idx, 91:95].set(vals_j)


def _build_otb_phi_state_tb(
    tok_pub_tb: jax.Array,  # [T, B, 39, W] or packed tok_meta [T, B, 5, W] bf16/u16
    desc_bk_tb: jax.Array,  # [T, B, 32, 16] i8
    legal_counts_tb: jax.Array,  # [T, B] i32
    old_lp_tb: jax.Array,  # [T, B, 32] f32
    q_priv_tb: jax.Array,  # [T, B, 32] f32
    v_state_tb: jax.Array | None,  # [T, B] f32 or None
    cstar_cat: jax.Array | None,  # [4] f32 or None
) -> jax.Array:
    """Build strictly A_t-independent post-scan 11-dim OTB state/Kuba baseline features `[T, B, 11]`."""
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, None, :]
    lc_i32 = legal_counts_tb.astype(jnp.int32)
    valid_bk = slot_k < lc_i32[:, :, None]
    p_raw = jnp.where(valid_bk, jnp.exp(old_lp_tb.astype(jnp.float32)), jnp.float32(0.0))
    z_old = jnp.sum(p_raw, axis=-1)
    p_old = jnp.where(
        valid_bk,
        jnp.where(
            z_old[:, :, None] > 1.0e-7, p_raw / jnp.maximum(z_old[:, :, None], 1.0e-30), p_raw
        ),
        jnp.float32(0.0),
    )
    q_f = q_priv_tb.astype(jnp.float32)
    v_exp = jnp.sum(p_old * q_f, axis=-1)
    p2 = p_old * p_old
    sum_p2 = jnp.sum(p2, axis=-1)
    one_m_s2 = jnp.float32(1.0) - sum_p2
    b_kuba = jnp.where(
        one_m_s2 > jnp.float32(1.0e-4),
        ((jnp.float32(1.0) + sum_p2) * v_exp - jnp.float32(2.0) * jnp.sum(p2 * q_f, axis=-1))
        / jnp.maximum(one_m_s2, jnp.float32(1.0e-4)),
        v_exp,
    )

    kind_bk = desc_bk_tb[:, :, :, 1].astype(jnp.int32)
    has_rii = jnp.any(valid_bk & (kind_bk == 3), axis=-1)
    has_mld = jnp.any(valid_bk & (kind_bk >= 4) & (kind_bk <= 8), axis=-1)
    has_dsc = jnp.any(valid_bk & ((kind_bk == 1) | (kind_bk == 2)), axis=-1)
    cat = jnp.where(has_rii, 1, jnp.where(has_mld, 2, jnp.where(has_dsc, 0, 3)))
    cat_oh = jax.nn.one_hot(cat, 4, dtype=jnp.float32)  # [T, B, 4]
    c_k = (
        cstar_cat.astype(jnp.float32)[cat]
        if cstar_cat is not None
        else jnp.ones_like(v_exp, dtype=jnp.float32)
    )
    phi_kuba = (jnp.float32(1.0) - c_k) * (b_kuba - v_exp)
    v_diff = (
        (v_state_tb.astype(jnp.float32) - v_exp)
        if v_state_tb is not None
        else jnp.zeros_like(v_exp)
    )
    tok_f = (
        lax.bitcast_convert_type(tok_pub_tb, jnp.bfloat16).astype(jnp.float32)
        if tok_pub_tb.dtype == jnp.uint16
        else tok_pub_tb.astype(jnp.float32)
    )
    row_off = 0 if int(tok_f.shape[-2]) == _TOK_META_ROWS else 34
    wall_rem = tok_f[:, :, row_off + 4, 89]
    is_dealer = tok_f[:, :, row_off + 0, 4]
    any_opp_rii = jnp.max(tok_f[:, :, row_off + 1 : row_off + 4, 26], axis=-1)
    ones_tb = jnp.ones_like(v_exp, dtype=jnp.float32)
    return jnp.concatenate(
        [
            ones_tb[..., None],
            cat_oh,
            v_exp[..., None],
            v_diff[..., None],
            wall_rem[..., None],
            is_dealer[..., None],
            any_opp_rii[..., None],
            phi_kuba[..., None],
        ],
        axis=-1,
    )


def _backbone_s01_keys(cfg: V72ModelConfig) -> tuple[str, ...]:
    """Return exact parameter keys owned by `StackedBackboneStage01Weights` for `cfg`."""
    layer_fields: tuple[str, ...] = (
        "w_qgkv",
        "w_o",
        "w_gate_up",
        "w_down",
        "gamma_pre_attn",
        "gamma_q",
        "gamma_k",
        "gamma_pre_ffn",
    )
    if cfg.enable_graph_bias:
        layer_fields = (*layer_fields, "b_graph")
    keys = [f"layers.{layer}.{field}" for layer in range(cfg.depth) for field in layer_fields]
    if cfg.enable_attn_res:
        keys.extend(f"attnres.q.{sub}" for sub in range(cfg.num_attnres_queries))
    if cfg.rec_core_len > 0 and cfg.rec_loops > 1:
        keys.extend(f"rec.loop_emb.{lp}" for lp in range(1, cfg.rec_loops))
        if getattr(cfg, "untie_loop_norms", False):
            for local_l in range(cfg.rec_core_len):
                for nf in ("gamma_pre_attn", "gamma_q", "gamma_k", "gamma_pre_ffn"):
                    keys.append(f"rec.exec.1.{local_l}.{nf}")
    keys.append("final_norm.gamma")
    return tuple(keys)


# Backwards-compatible alias for the depth=6 Block-AttnRes 68-key set
_BACKBONE_S01_KEYS: frozenset[str] = frozenset(_backbone_s01_keys(V72ModelConfig()))


class RolloutInferParams(NamedTuple):
    """Slim rollout inference PyTree (34 Actor / 36 PrivQ edit_scorer; 29 Actor per_tile)."""

    stacked_w: Any
    raw_backbone: ParamsDict | None
    stem_w: jax.Array
    stem_pos_emb: jax.Array
    stem_gamma: jax.Array
    event_gru: tuple[jax.Array, ...] | None
    scorer_w_tile_prim: jax.Array | None = None
    scorer_w_tile_edit: jax.Array | None = None
    scorer_w_seat: jax.Array | None = None
    scorer_w_glob: jax.Array | None = None
    scorer_w_mid: jax.Array | None = None
    scorer_b_mid: jax.Array | None = None
    scorer_w_out: jax.Array | None = None
    scorer_b_out: jax.Array | None = None
    scorer_shared_35: jax.Array | None = None
    scorer_w_q_rank4: jax.Array | None = None
    scorer_b_q_rank4: jax.Array | None = None
    stem_w_ext: jax.Array | None = None
    scorer_w_hero_seat: jax.Array | None = None
    scorer_chi_geom_emb: jax.Array | None = None
    scorer_w_cand_feat: jax.Array | None = None
    scorer_w_q_rank4_opp: jax.Array | None = None
    scorer_b_q_rank4_opp: jax.Array | None = None
    stem_boardmix: tuple[jax.Array, ...] | None = None
    stem_bm_ext: jax.Array | None = None
    scorer_w_cand_direct: jax.Array | None = None
    readout_w_tile: jax.Array | None = None
    readout_b_tile: jax.Array | None = None
    readout_w_glob: jax.Array | None = None
    readout_b_glob: jax.Array | None = None
    retro_alpha: jax.Array | None = None
    w_censor: jax.Array | None = None


def _has_qboost4_params(params: ParamsDict, cfg: V72ModelConfig) -> bool:
    return bool(
        cfg.is_priv_qcritic
        and cfg.enable_dist_q_rank4
        and cfg.enable_qboost_4seat
        and ("scorer.w_q_rank4_opp" in params)
        and ("scorer.b_q_rank4_opp" in params)
    )


def pack_rollout_infer_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    stacked_w: Any = None,
) -> RolloutInferParams:
    """Build slim `RolloutInferParams` (edit_scorer or per_tile; preserves optional qboost4)."""
    s35 = None if cfg.uses_per_tile_readout else _pack_scorer_shared_35(params)
    return _build_rollout_infer_from_packed(params, cfg, stacked_w, s35)


def rollout_infer_params_to_dict(inf: RolloutInferParams | EvalInferParams) -> ParamsDict:
    """Zero-runtime-cost trace-time view of `RolloutInferParams` as a `ParamsDict`."""
    if isinstance(inf, EvalInferParams):
        return eval_infer_params_to_dict(inf)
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
    if inf.readout_w_tile is not None:
        d["readout.w_tile"] = inf.readout_w_tile
    if inf.readout_b_tile is not None:
        d["readout.b_tile"] = inf.readout_b_tile
    if inf.readout_w_glob is not None:
        d["readout.w_glob"] = inf.readout_w_glob
    if inf.readout_b_glob is not None:
        d["readout.b_glob"] = inf.readout_b_glob
    if inf.scorer_w_tile_prim is not None:
        d["scorer.w_tile_prim"] = inf.scorer_w_tile_prim
    if inf.scorer_w_tile_edit is not None:
        d["scorer.w_tile_edit"] = inf.scorer_w_tile_edit
    if inf.scorer_w_seat is not None:
        d["scorer.w_seat"] = inf.scorer_w_seat
    if inf.scorer_w_glob is not None:
        d["scorer.w_glob"] = inf.scorer_w_glob
    if inf.scorer_w_hero_seat is not None:
        d["scorer.w_hero_seat"] = inf.scorer_w_hero_seat
    if inf.scorer_w_mid is not None:
        d["scorer.w_mid"] = inf.scorer_w_mid
    if inf.scorer_b_mid is not None:
        d["scorer.b_mid"] = inf.scorer_b_mid
    if inf.scorer_w_out is not None:
        d["scorer.w_out"] = inf.scorer_w_out
    if inf.scorer_b_out is not None:
        d["scorer.b_out"] = inf.scorer_b_out
    if inf.scorer_shared_35 is not None:
        s35 = inf.scorer_shared_35
        d["scorer.b"] = s35[0]
        d["scorer.null_prim"] = s35[1]
        d["scorer.null_seat"] = s35[2]
        d["scorer.kind_emb"] = s35[3:16]
        d["scorer.scal_emb"] = s35[16:30]
        d["scorer.edit_cnt_emb"] = s35[30:34]
        d["scorer.edit_red_emb"] = s35[34]
    if inf.scorer_chi_geom_emb is not None:
        d["scorer.chi_geom_emb"] = inf.scorer_chi_geom_emb
    if inf.scorer_w_cand_feat is not None:
        d["scorer.w_cand_feat"] = inf.scorer_w_cand_feat
    if inf.scorer_w_cand_direct is not None:
        d[CAND_DIRECT_KEY] = inf.scorer_w_cand_direct
    if inf.scorer_w_q_rank4 is not None and inf.scorer_b_q_rank4 is not None:
        d["scorer.w_q_rank4"] = inf.scorer_w_q_rank4
        d["scorer.b_q_rank4"] = inf.scorer_b_q_rank4
    if inf.scorer_w_q_rank4_opp is not None and inf.scorer_b_q_rank4_opp is not None:
        d["scorer.w_q_rank4_opp"] = inf.scorer_w_q_rank4_opp
        d["scorer.b_q_rank4_opp"] = inf.scorer_b_q_rank4_opp
    return d


def _pack_scorer_shared_35(params: ParamsDict) -> jax.Array:
    """Concatenate the 7 small EditScorer embeddings into one `[35, W]` F32 leaf."""
    return jnp.concatenate(
        [
            params["scorer.b"][None, :],
            params["scorer.null_prim"][None, :],
            params["scorer.null_seat"][None, :],
            params["scorer.kind_emb"],
            params["scorer.scal_emb"],
            params["scorer.edit_cnt_emb"],
            params["scorer.edit_red_emb"][None, :],
        ],
        axis=0,
    )


def _build_rollout_infer_from_packed(
    params: ParamsDict,
    cfg: V72ModelConfig,
    stacked_w: Any,
    shared_35: jax.Array | None,
) -> RolloutInferParams:
    """Zero-kernel pure-Python assembly of `RolloutInferParams` from pre-packed `(stacked_w, shared_35)`."""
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
    if cfg.uses_per_tile_readout:
        return RolloutInferParams(
            stacked_w=sw,
            raw_backbone=raw_bb,
            stem_w=params["stem.w"],
            stem_pos_emb=params["stem.pos_emb"],
            stem_gamma=params["stem.gamma"],
            event_gru=eg,
            stem_w_ext=params.get("stem.w_ext"),
            stem_boardmix=bm,
            stem_bm_ext=bm_ext,
            readout_w_tile=params["readout.w_tile"],
            readout_b_tile=params["readout.b_tile"],
            readout_w_glob=params["readout.w_glob"],
            readout_b_glob=params["readout.b_glob"],
            retro_alpha=eg_retro_alpha,
            w_censor=eg_w_censor,
        )
    has_q4 = cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params)
    has_q4_opp = _has_qboost4_params(params, cfg)
    w_cand_direct: jax.Array | None = (
        params.get(CAND_DIRECT_KEY) if (not cfg.is_priv_qcritic) else None
    )
    return RolloutInferParams(
        stacked_w=sw,
        raw_backbone=raw_bb,
        stem_w=params["stem.w"],
        stem_pos_emb=params["stem.pos_emb"],
        stem_gamma=params["stem.gamma"],
        event_gru=eg,
        scorer_w_tile_prim=params["scorer.w_tile_prim"],
        scorer_w_tile_edit=params["scorer.w_tile_edit"],
        scorer_w_seat=params["scorer.w_seat"],
        scorer_w_glob=params["scorer.w_glob"],
        scorer_w_mid=params["scorer.w_mid"],
        scorer_b_mid=params["scorer.b_mid"],
        scorer_w_out=params["scorer.w_out"],
        scorer_b_out=params["scorer.b_out"],
        scorer_shared_35=shared_35,
        scorer_w_q_rank4=params["scorer.w_q_rank4"] if has_q4 else None,
        scorer_b_q_rank4=params["scorer.b_q_rank4"] if has_q4 else None,
        stem_w_ext=params.get("stem.w_ext"),
        scorer_w_hero_seat=params.get("scorer.w_hero_seat"),
        scorer_chi_geom_emb=params.get("scorer.chi_geom_emb"),
        scorer_w_cand_feat=params.get("scorer.w_cand_feat"),
        scorer_w_q_rank4_opp=params["scorer.w_q_rank4_opp"] if has_q4_opp else None,
        scorer_b_q_rank4_opp=params["scorer.b_q_rank4_opp"] if has_q4_opp else None,
        stem_boardmix=bm,
        stem_bm_ext=bm_ext,
        scorer_w_cand_direct=w_cand_direct,
        retro_alpha=eg_retro_alpha,
        w_censor=eg_w_censor,
    )
