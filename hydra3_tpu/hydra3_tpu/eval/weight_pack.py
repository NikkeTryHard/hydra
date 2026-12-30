"""Slim parameter packing and flat uint32 step unpacking utilities for H2H eval."""

from __future__ import annotations

import inspect
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    V72ModelConfig,
    default_max_events_for_wire,
    supports_vertical_vmem_backbone,
)
from ..model import ParamsDict
from ..safetensors_io import BOARDMIX_BASE_KEYS, CAND_DIRECT_KEY

_EVAL_JIT_CACHE: dict[tuple[Any, ...], Any] = {}
_EVAL_WARMED_KEYS: set[tuple[Any, ...]] = set()
_PACK_WEIGHTS_CACHE: dict[tuple[Any, ...], Any] = {}
_PACK_EVAL_INFER_CACHE: dict[tuple[Any, ...], Any] = {}

_EVENT_GRU_KEYS: tuple[str, ...] = (
    "event_gru.emb_table",
    "event_gru.dw1_w",
    "event_gru.dw1_b",
    "event_gru.dw2_w",
    "event_gru.dw2_b",
    "event_gru.gru_wx",
    "event_gru.gru_wh",
    "event_gru.gru_bx",
    "event_gru.gru_bh",
    "event_gru.w_out_proj",
)

_BOARDMIX_BASE_KEYS: tuple[str, ...] = BOARDMIX_BASE_KEYS

_NON_BACKBONE_PREFIXES: tuple[str, ...] = (
    "stem.",
    "event_gru.",
    "scorer.",
    "readout.",
    "critic.",
    "belief.",
    "reading.",
    "cand_target.",
    "draw_cv37.",
    "_",
)

_TRAIN_ONLY_AUX_DROP_KEYS: frozenset[str] = frozenset(
    (
        "scorer.w_q_pub_rank4",
        "scorer.b_q_pub_rank4",
    )
)

_TRAIN_ONLY_AUX_DROP_PREFIXES: tuple[str, ...] = (
    "reading.",
    "cand_target.",
    "draw_cv37.",
)


def strip_train_only_aux_params(params: ParamsDict) -> ParamsDict:
    """Drop train-only auxiliary head tensors so 0-ply eval/search incurs 0.0 ms overhead."""
    return {
        k: v
        for k, v in params.items()
        if (k not in _TRAIN_ONLY_AUX_DROP_KEYS)
        and (not k.startswith(_TRAIN_ONLY_AUX_DROP_PREFIXES))
    }


class EvalInferParams(NamedTuple):
    """Slim PyTree carrying ONLY leaves read by Actor/PrivQ policy inference.

    Drops all 68 raw backbone weights (replaced by `stacked_w`), 11 ValueHead weights, and 8
    BeliefHead weights. For `edit_scorer` (34 Actor / 36 PrivQ leaves), packs the 7 shared
    EditScorer embeddings into ONE `[35, W]` F32 leaf (`scorer_shared_35`), cutting
    `PjitFunction::ParseArguments` leaves from 127 -> 34 (~3.7x!). For `per_tile` readout
    (29 Actor leaves), populates `readout_{w,b}_{tile,glob}` and leaves all `scorer_*` fields
    as `None`. When `stacked_w is None` (XLA / small depth tests), `raw_backbone` carries the
    unstacked layer/attnres/final_norm weights transparently.
    """

    stacked_w: Any  # StackedRolloutWeights (12 leaves) or None
    raw_backbone: ParamsDict | None  # None when stacked_w is active; else backbone-only dict
    stem_w: jax.Array
    stem_pos_emb: jax.Array
    stem_gamma: jax.Array
    event_gru: tuple[jax.Array, ...] | None  # 10 leaves when enable_event_gru else None
    scorer_w_tile_prim: jax.Array | None = None
    scorer_w_tile_edit: jax.Array | None = None
    scorer_w_seat: jax.Array | None = None
    scorer_w_glob: jax.Array | None = None
    scorer_w_mid: jax.Array | None = None
    scorer_b_mid: jax.Array | None = None
    scorer_w_out: jax.Array | None = None
    scorer_b_out: jax.Array | None = None
    scorer_shared_35: jax.Array | None = None  # [35, W] f32 packing 7 shared EditScorer embeddings
    scorer_w_q_rank4: jax.Array | None = None
    scorer_b_q_rank4: jax.Array | None = None
    stem_w_ext: jax.Array | None = None
    scorer_w_hero_seat: jax.Array | None = None
    scorer_chi_geom_emb: jax.Array | None = None
    scorer_w_cand_feat: jax.Array | None = None
    stem_boardmix: tuple[jax.Array, ...] | None = None
    stem_bm_ext: jax.Array | None = None
    scorer_w_cand_direct: jax.Array | None = None
    readout_w_tile: jax.Array | None = None
    readout_b_tile: jax.Array | None = None
    readout_w_glob: jax.Array | None = None
    readout_b_glob: jax.Array | None = None
    retro_alpha: jax.Array | None = None
    w_censor: jax.Array | None = None


def pack_eval_infer_params(
    params: ParamsDict,
    cfg: V72ModelConfig,
    stacked_w: Any = None,
) -> EvalInferParams:
    """Build slim `EvalInferParams` (34 Actor / 36 PrivQ leaves on v6; 29 leaves on per_tile)."""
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
        tuple(params[k] for k in _BOARDMIX_BASE_KEYS)
        if (cfg.enable_boardmix and all(k in params for k in _BOARDMIX_BASE_KEYS))
        else None
    )
    bm_ext: jax.Array | None = (
        params.get("stem.bm_ext") if (bm is not None and cfg.enable_boardmix) else None
    )
    if cfg.uses_per_tile_readout:
        return EvalInferParams(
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
    shared_35 = jnp.concatenate(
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
    has_q4 = cfg.is_priv_qcritic and cfg.enable_dist_q_rank4 and ("scorer.w_q_rank4" in params)
    w_cand_direct: jax.Array | None = (
        params.get(CAND_DIRECT_KEY) if (not cfg.is_priv_qcritic) else None
    )
    return EvalInferParams(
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
        stem_boardmix=bm,
        stem_bm_ext=bm_ext,
        scorer_w_cand_direct=w_cand_direct,
        retro_alpha=eg_retro_alpha,
        w_censor=eg_w_censor,
    )


def eval_infer_params_to_dict(inf: EvalInferParams) -> ParamsDict:
    """Zero-runtime-cost trace-time view of `EvalInferParams` as a `ParamsDict` for `forward_model`."""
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
        for k, arr in zip(_BOARDMIX_BASE_KEYS, inf.stem_boardmix, strict=True):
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
    return d


def _try_import_mext() -> Any | None:
    try:
        import _mahcu_tpu_ext as mext  # type: ignore[import-not-found]

        return mext
    except ImportError:
        return None


def _get_flat_part_slices_fn(pool: Any = None) -> Any | None:
    mext = _try_import_mext()
    if mext is not None and hasattr(mext, "flat_part_slices"):
        return mext.flat_part_slices
    if pool is not None and hasattr(pool, "flat_part_slices"):
        return pool.flat_part_slices
    return None


def _flat_slice_start(slices: dict[str, Any], key: str) -> int:
    v = slices[key]
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _flat_total_words(slices: dict[str, Any]) -> int:
    tw = slices["total_words"]
    if isinstance(tw, (tuple, list)):
        return int(tw[1]) if len(tw) >= 2 else int(tw[0])
    return int(tw)


def _flat_slices_cache_key(slices: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    out = []
    for k in sorted(slices.keys()):
        v = slices[k]
        out.append((str(k), tuple(int(x) for x in v) if isinstance(v, (tuple, list)) else int(v)))
    return tuple(out)


def _call_slices_fn(fn: Any, *args: Any, wire_version: int = 6) -> dict[str, Any]:
    """Call C++ `flat_*_slices` helper with `wire_version` when supported (backward-compat for v6)."""
    wv = int(wire_version)
    if wv != WIRE_VERSION_V72:
        return fn(*args, wire_version=wv)
    try:
        return fn(*args, wire_version=wv)
    except TypeError:
        return fn(*args)


def _flat_slice_span(slices: dict[str, Any], key: str) -> int:
    if key not in slices:
        return 0
    v = slices[key]
    return (int(v[1]) - int(v[0])) if isinstance(v, (tuple, list)) and len(v) >= 2 else 0


def _flat_slice_max_events(slices: dict[str, Any], wire_version: int = 6) -> int:
    if "max_events" in slices:
        return int(slices["max_events"])
    if "wire_version" in slices:
        return default_max_events_for_wire(int(slices["wire_version"]))
    return default_max_events_for_wire(int(wire_version))


def unpack_flat_part_u32(
    flat_u32: jax.Array,
    b_maj: int,
    b_min: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Unpack ONE flat 1D `uint32` buffer into partitioned `(maj_*, min_*)` tensors inside JIT.

    Zero PJRT `XlaLinearize` 2D/3D CPU transposes on host because H2D is a single 1D uint32 vector.
    Slices exact element counts from each `(s, e)` range so aligned/padded C++ layouts unpack cleanly.
    """
    BM = int(b_maj)
    BN = int(b_min)
    max_ev = _flat_slice_max_events(slices, wire_version)

    s_mt = _flat_slice_start(slices, "maj_tok_u16")
    n_mt = (BM * 39 * 128) // 2
    maj_tok = lax.bitcast_convert_type(flat_u32[s_mt : s_mt + n_mt], jnp.uint16).reshape(
        BM, 39, 128
    )

    s_nt = _flat_slice_start(slices, "min_tok_u16")
    n_nt = (BN * 39 * 128) // 2
    min_tok = lax.bitcast_convert_type(flat_u32[s_nt : s_nt + n_nt], jnp.uint16).reshape(
        BN, 39, 128
    )

    s_me = _flat_slice_start(slices, "maj_ev_u32")
    maj_ev = flat_u32[s_me : s_me + BM * max_ev].reshape(BM, max_ev)

    s_ne = _flat_slice_start(slices, "min_ev_u32")
    min_ev = flat_u32[s_ne : s_ne + BN * max_ev].reshape(BN, max_ev)

    s_md = _flat_slice_start(slices, "maj_desc_bk_i8")
    n_md = (BM * 32 * 16) // 4
    maj_desc = lax.bitcast_convert_type(flat_u32[s_md : s_md + n_md], jnp.int8).reshape(BM, 32, 16)

    s_nd = _flat_slice_start(slices, "min_desc_bk_i8")
    n_nd = (BN * 32 * 16) // 4
    min_desc = lax.bitcast_convert_type(flat_u32[s_nd : s_nd + n_nd], jnp.int8).reshape(BN, 32, 16)

    s_meta = _flat_slice_start(slices, "meta_i32")
    n_meta = 2 * BM + 2 * BN
    meta = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + n_meta], jnp.int32)
    maj_el = meta[0:BM]
    maj_lc = meta[BM : 2 * BM]
    min_el = meta[2 * BM : 2 * BM + BN]
    min_lc = meta[2 * BM + BN : n_meta]
    return (
        maj_tok,
        maj_ev,
        maj_el,
        maj_desc,
        maj_lc,
        min_tok,
        min_ev,
        min_el,
        min_desc,
        min_lc,
    )


def unpack_flat_part_v73_u32(
    flat_u32: jax.Array,
    b_maj: int,
    b_min: int,
    slices: dict[str, Any],
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Unpack optional v7.3 `(maj_tok_ext, min_tok_ext, maj_cand_feat, min_cand_feat)` from flat_part."""
    BM = int(b_maj)
    BN = int(b_min)
    n_m_ext = (BM * 39 * TOK_EXT_COLS_V73) // 2
    n_n_ext = (BN * 39 * TOK_EXT_COLS_V73) // 2
    n_m_cf = (BM * 32 * CAND_FEAT_COLS_V73) // 2
    n_n_cf = (BN * 32 * CAND_FEAT_COLS_V73) // 2

    maj_ext: jax.Array | None = None
    if BM > 0 and _flat_slice_span(slices, "maj_tok_ext_u16") >= n_m_ext:
        s = _flat_slice_start(slices, "maj_tok_ext_u16")
        maj_ext = lax.bitcast_convert_type(flat_u32[s : s + n_m_ext], jnp.uint16).reshape(
            BM, 39, TOK_EXT_COLS_V73
        )
    min_ext: jax.Array | None = None
    if BN > 0 and _flat_slice_span(slices, "min_tok_ext_u16") >= n_n_ext:
        s = _flat_slice_start(slices, "min_tok_ext_u16")
        min_ext = lax.bitcast_convert_type(flat_u32[s : s + n_n_ext], jnp.uint16).reshape(
            BN, 39, TOK_EXT_COLS_V73
        )
    maj_cf: jax.Array | None = None
    if BM > 0 and _flat_slice_span(slices, "maj_cand_feat_u16") >= n_m_cf:
        s = _flat_slice_start(slices, "maj_cand_feat_u16")
        maj_cf = lax.bitcast_convert_type(flat_u32[s : s + n_m_cf], jnp.uint16).reshape(
            BM, 32, CAND_FEAT_COLS_V73
        )
    min_cf: jax.Array | None = None
    if BN > 0 and _flat_slice_span(slices, "min_cand_feat_u16") >= n_n_cf:
        s = _flat_slice_start(slices, "min_cand_feat_u16")
        min_cf = lax.bitcast_convert_type(flat_u32[s : s + n_n_cf], jnp.uint16).reshape(
            BN, 32, CAND_FEAT_COLS_V73
        )
    return maj_ext, min_ext, maj_cf, min_cf


def _supports_skip_compact(pool: Any) -> bool:
    fn = getattr(pool, "step_and_encode", None)
    if fn is None:
        return False
    if "skip_compact" in (getattr(fn, "__doc__", "") or ""):
        return True
    try:
        return "skip_compact" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _supports_compute_aivat(pool: Any) -> bool:
    fn = getattr(pool, "step_and_encode", None)
    if fn is None:
        return False
    if "compute_aivat" in (getattr(fn, "__doc__", "") or ""):
        return True
    try:
        return "compute_aivat" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def compact_partition_sizes(batch_size: int, p_min: float = 0.25) -> tuple[int, int]:
    """Compute 12-aligned `(B_maj, B_min)` host-partition capacities (`< 3e-7` overflow at `B >= 512`).

    For `B=512, p_min=0.25` returns `(432, 180)`; for `B=1024` returns `(840, 336)`;
    for `B=128, p_min=0.1625` returns `(120, 48)` (`40` SBs = `5` Dual-512 tiles vs `6` for `128`,
    `+3.07 sigma` = `99.89%` hit rate with exact `full_league_ovf` fallback);
    for `B=64` returns `(60, 36)`; for `B < 64` returns `(B, B)`.
    """
    B = int(batch_size)
    if B < 64:
        return B, B
    p = min(max(float(p_min), 0.01), 0.99)
    std = math.sqrt(B * p * (1.0 - p))
    k_maj = 4.85 if B >= 256 else (3.0 if B >= 128 else 3.4)
    k_min = 5.2 if B >= 128 else 3.4
    raw_maj = math.ceil(B * (1.0 - p) + k_maj * std)
    raw_min = math.ceil(B * p + k_min * std)
    b_maj = min(B, ((raw_maj + 11) // 12) * 12)
    b_min = min(B, ((raw_min + 11) // 12) * 12)
    return b_maj, b_min


def compact_tail_partition_sizes(tail_batch_size: int = 128) -> tuple[int, int]:
    """Compute 12-aligned `(B_tail_maj, B_tail_min)` capacities for dead-game tail compaction.

    For production `B_tail=128` (`B >= 256` once `n_alive <= 128`), returns `(108, 48)`:
    - `108 = 9*12`, `48 = 4*12` (`3.92x` fewer games than `(432, 180)`, exact `rollout_mega_6l` tiling).
    - `> 99.2%` fit even at `n_alive = 128` (`108 = 96 + 2.45 sigma`, `48 = 32 + 3.27 sigma`),
      with 100% safe fallback to full `(B_maj, B_min)` on any skewed survivor overflow.
    """
    bt = int(tail_batch_size)
    if bt == 128:
        return 108, 48
    if bt < 24:
        return bt, bt
    b_maj = min(bt, ((math.ceil(bt * 0.84) + 11) // 12) * 12)
    b_min = min(bt, ((math.ceil(bt * 0.375) + 11) // 12) * 12)
    return b_maj, b_min


def _rkops_cache_key(rkops: dict[str, Any]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((str(k), id(v)) for k, v in rkops.items()))


def _get_pack_weights_fn(actor_cfg: V72ModelConfig, mega: Any, platform: str) -> Any:
    key = (actor_cfg, id(mega), platform)
    fn = _PACK_WEIGHTS_CACHE.get(key)
    if fn is None:
        fn = jax.jit(lambda p: mega.pack_weights(p, actor_cfg))
        _PACK_WEIGHTS_CACHE[key] = fn
    return fn


def _get_pack_eval_infer_fn(actor_cfg: V72ModelConfig, mega: Any | None, platform: str) -> Any:
    use_mega = (
        mega is not None
        and hasattr(mega, "pack_weights")
        and supports_vertical_vmem_backbone(actor_cfg)
        and actor_cfg.enable_graph_bias
    )
    key = (actor_cfg, id(mega) if use_mega else 0, platform)
    fn = _PACK_EVAL_INFER_CACHE.get(key)
    if fn is None:
        if use_mega:
            fn = jax.jit(
                lambda p: pack_eval_infer_params(p, actor_cfg, mega.pack_weights(p, actor_cfg))
            )
        else:
            fn = jax.jit(lambda p: pack_eval_infer_params(p, actor_cfg, None))
        _PACK_EVAL_INFER_CACHE[key] = fn
    return fn


def _select_greedy_with_opt_agari_cert(
    logits_bk: jax.Array,
    desc_bk: jax.Array,
    lcs: jax.Array,
    tok_pub: jax.Array,
    *,
    apply_cert: bool = False,
) -> jax.Array:
    """Select greedy legal action index `[B]` i32 with optional RC-7 AgariOrder.CERTIFIED mask."""
    lc_i32 = lcs.astype(jnp.int32)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid = slot_k < lc_i32[:, None]
    lg_f = logits_bk.astype(jnp.float32)
    if (not apply_cert) or int(tok_pub.shape[-1]) < 117:
        return jnp.argmax(jnp.where(valid, lg_f, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)
    from ..search_opd_tpu import extract_public_turn_flags

    flags = extract_public_turn_flags(desc_bk, lc_i32, tok_pub)
    raw_cb = flags.cert_bottom_mask & valid & (lc_i32[:, None] >= 2)
    suppress_cb = raw_cb & jnp.any(valid & (~raw_cb), axis=-1, keepdims=True)
    act_ok = valid & (~suppress_cb)
    ct_ok = flags.cert_top_mask & valid
    has_ct = jnp.any(ct_ok, axis=-1, keepdims=True)
    eff_mask = jnp.where(has_ct, ct_ok, act_ok)
    return jnp.argmax(jnp.where(eff_mask, lg_f, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)
