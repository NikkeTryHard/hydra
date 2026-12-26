"""Fast Duplicate-Deal Bidirectional TPU H2H Evaluator (v6e-1 ~150-250 games/s).

Evaluates any candidate Actor EMA checkpoint against a reference Actor EMA (e.g. zero_rl_s1_14m
or prior Stage-2 champion) using exact duplicate-deal 4-seat quads (1v3 + 3v1 bidirectional)
with Student-t 95% CIs on Arena PL120, Tenhou pt7d, pt9d_rel, Mean Rank, and combat style stats.
"""

from __future__ import annotations

import inspect
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .config import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
    WIRE_VERSION_V72,
    V72ModelConfig,
    default_max_events_for_wire,
    supports_vertical_vmem_backbone,
    wire_has_tok_ext,
)
from .model import ParamsDict, forward_model
from .safetensors_io import BOARDMIX_BASE_KEYS, CAND_DIRECT_KEY, ensure_v73_wire_params

# Exact integer payouts (match eval-v72 / clearml_v72_tailer.py!)
_PL120_U = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float64)
_PT7D_U = np.array([90.0, 45.0, 0.0, -135.0], dtype=np.float64)
_PT9D_U = np.array([90.0, 45.0, 0.0, -165.0], dtype=np.float64)
_PT9D_REL_U = _PT9D_U - float(np.mean(_PT9D_U))  # {+97.5, +52.5, +7.5, -157.5}, exact zero-sum!


def _t_crit_95(df: int) -> float:
    """Two-sided 95% Student-t critical value (exact Cornish-Fisher approximation for df>=8)."""
    if df <= 1:
        return 12.706
    if df == 2:
        return 4.303
    if df < 8:
        tbl = {3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
        return tbl[df]
    z = 1.959963984540054
    g1 = (z**3 + z) / 4.0
    g2 = (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / 96.0
    return z + g1 / df + g2 / (df * df)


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
    from .search_opd_tpu import extract_public_turn_flags

    flags = extract_public_turn_flags(desc_bk, lc_i32, tok_pub)
    raw_cb = flags.cert_bottom_mask & valid & (lc_i32[:, None] >= 2)
    suppress_cb = raw_cb & jnp.any(valid & (~raw_cb), axis=-1, keepdims=True)
    act_ok = valid & (~suppress_cb)
    ct_ok = flags.cert_top_mask & valid
    has_ct = jnp.any(ct_ok, axis=-1, keepdims=True)
    eff_mask = jnp.where(has_ct, ct_ok, act_ok)
    return jnp.argmax(jnp.where(eff_mask, lg_f, jnp.float32(-1.0e30)), axis=-1).astype(jnp.int32)


def _get_dual_greedy_step_part_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    b_maj: int,
    b_min: int,
    rkops: dict[str, Any],
    platform: str,
    *,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Wave-8 host-partitioned dual greedy step (ZERO lax.cond, ZERO argsort, ZERO TPU gather_fusion)."""
    B = int(batch_size)
    BM = int(b_maj)
    BN = int(b_min)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    key: tuple[Any, ...] = (
        "part",
        maj_cfg,
        B,
        BM,
        BN,
        maj_ops_key,
        platform,
        cert_maj,
        cert_min,
    )
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj

    @jax.jit
    def _dual_greedy_step_part(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        maj_tok_pad128_u16: jax.Array,
        maj_ev: jax.Array,
        maj_el: jax.Array,
        maj_desc_bk: jax.Array,
        maj_lcs: jax.Array,
        min_tok_pad128_u16: jax.Array,
        min_ev: jax.Array,
        min_el: jax.Array,
        min_desc_bk: jax.Array,
        min_lcs: jax.Array,
        inv_slot: jax.Array,
        use_minor_u8: jax.Array,
    ) -> jax.Array:
        ma_logits = forward_model(
            major_p,
            maj_cfg,
            maj_tok_pad128_u16,
            events_u32=maj_ev,
            event_lens=maj_el,
            desc_bk=maj_desc_bk,
            legal_counts=maj_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        ).action_logits
        mi_logits = forward_model(
            minor_p,
            min_cfg,
            min_tok_pad128_u16,
            events_u32=min_ev,
            event_lens=min_el,
            desc_bk=min_desc_bk,
            legal_counts=min_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        ).action_logits
        assert ma_logits is not None and mi_logits is not None

        ch_maj = _select_greedy_with_opt_agari_cert(
            ma_logits, maj_desc_bk, maj_lcs, maj_tok_pad128_u16, apply_cert=cert_maj
        )
        ch_min = _select_greedy_with_opt_agari_cert(
            mi_logits, min_desc_bk, min_lcs, min_tok_pad128_u16, apply_cert=cert_min
        )
        both_ch = jnp.concatenate([ch_maj, ch_min], axis=0)
        comb_slot = jnp.where(
            use_minor_u8 != 0,
            inv_slot.astype(jnp.int32) + jnp.int32(BM),
            inv_slot.astype(jnp.int32),
        )
        return both_ch[comb_slot]

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_part
    return _dual_greedy_step_part


def _get_dual_greedy_step_part_packed_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    b_maj: int,
    b_min: int,
    rkops: dict[str, Any],
    platform: str,
    *,
    concat_pair: bool = False,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Wave-8.5 packed-metadata dual greedy step (cuts `device_put` arrays from 12 -> 7 or 4!).

    Packs all 6 tiny 1D int32 vectors (`maj_el, maj_lcs, min_el, min_lcs, inv_slot, use_minor`)
    into ONE contiguous `meta_i32 [2*BM + 2*BN + 2*B]` buffer. When `concat_pair=True` (tail
    bucket), `maj` and `min` tensors are concatenated along axis 0 (`[BM+BN, ...]`) so each step
    issues ONLY 4 `device_put` calls (`-67%` Python/PJRT dispatch overhead!).
    """
    B = int(batch_size)
    BM = int(b_maj)
    BN = int(b_min)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    mode = "part_packed_cat" if concat_pair else "part_packed"
    key: tuple[Any, ...] = (
        mode,
        maj_cfg,
        B,
        BM,
        BN,
        maj_ops_key,
        platform,
        cert_maj,
        cert_min,
    )
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj
    o_maj_lc = BM
    o_min_el = 2 * BM
    o_min_lc = 2 * BM + BN
    o_inv = 2 * BM + 2 * BN
    o_use = o_inv + B

    def _run_dual(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        maj_tok: jax.Array,
        maj_ev: jax.Array,
        maj_desc: jax.Array,
        min_tok: jax.Array,
        min_ev: jax.Array,
        min_desc: jax.Array,
        meta_i32: jax.Array,
    ) -> jax.Array:
        maj_el = meta_i32[0:o_maj_lc]
        maj_lcs = meta_i32[o_maj_lc:o_min_el]
        min_el = meta_i32[o_min_el:o_min_lc]
        min_lcs = meta_i32[o_min_lc:o_inv]
        inv_slot = meta_i32[o_inv:o_use]
        use_minor = meta_i32[o_use : o_use + B]

        ma_logits = forward_model(
            major_p,
            maj_cfg,
            maj_tok,
            events_u32=maj_ev,
            event_lens=maj_el,
            desc_bk=maj_desc,
            legal_counts=maj_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        ).action_logits
        mi_logits = forward_model(
            minor_p,
            min_cfg,
            min_tok,
            events_u32=min_ev,
            event_lens=min_el,
            desc_bk=min_desc,
            legal_counts=min_lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        ).action_logits
        assert ma_logits is not None and mi_logits is not None

        ch_maj = _select_greedy_with_opt_agari_cert(
            ma_logits, maj_desc, maj_lcs, maj_tok, apply_cert=cert_maj
        )
        ch_min = _select_greedy_with_opt_agari_cert(
            mi_logits, min_desc, min_lcs, min_tok, apply_cert=cert_min
        )
        both_ch = jnp.concatenate([ch_maj, ch_min], axis=0)
        comb_slot = jnp.where(use_minor != 0, inv_slot + jnp.int32(BM), inv_slot)
        return both_ch[comb_slot]

    if concat_pair:

        @jax.jit
        def _dual_greedy_step_tail_packed(
            major_p: ParamsDict,
            minor_p: ParamsDict,
            both_tok_pad128_u16: jax.Array,
            both_ev: jax.Array,
            both_desc_bk: jax.Array,
            meta_i32: jax.Array,
        ) -> jax.Array:
            return _run_dual(
                major_p,
                minor_p,
                both_tok_pad128_u16[:BM],
                both_ev[:BM],
                both_desc_bk[:BM],
                both_tok_pad128_u16[BM:],
                both_ev[BM:],
                both_desc_bk[BM:],
                meta_i32,
            )

        _EVAL_JIT_CACHE[key] = _dual_greedy_step_tail_packed
        return _dual_greedy_step_tail_packed

    @jax.jit
    def _dual_greedy_step_part_packed(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        maj_tok_pad128_u16: jax.Array,
        maj_ev: jax.Array,
        maj_desc_bk: jax.Array,
        min_tok_pad128_u16: jax.Array,
        min_ev: jax.Array,
        min_desc_bk: jax.Array,
        meta_i32: jax.Array,
    ) -> jax.Array:
        return _run_dual(
            major_p,
            minor_p,
            maj_tok_pad128_u16,
            maj_ev,
            maj_desc_bk,
            min_tok_pad128_u16,
            min_ev,
            min_desc_bk,
            meta_i32,
        )

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_part_packed
    return _dual_greedy_step_part_packed


def _get_dual_greedy_step_flat_u32_fn(
    actor_cfg: V72ModelConfig,
    b_maj: int,
    b_min: int,
    slices: dict[str, Any],
    rkops: dict[str, Any],
    platform: str,
    *,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Wave-8.5C Flat 1D uint32 + Slim EvalInferParams dual greedy step (1 H2D, 1 D2H!).

    Accepts ONE flat 1D `uint32` vector (`flat_u32`) + two slim `EvalInferParams` NamedTuples
    (34 leaves each vs 127-leaf dicts), unpacks via `unpack_flat_part_u32` (zero PJRT 2D/3D CPU
    transposes!), and returns ONE concatenated `[b_maj + b_min]` int32 action vector
    `[maj_act | min_act]` for a single tiny D2H transfer per step (~2.4 KiB full / ~0.6 KiB tail).
    """
    BM = int(b_maj)
    BN = int(b_min)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    slices_frozen = dict(slices)
    key: tuple[Any, ...] = (
        "flat_u32",
        maj_cfg,
        BM,
        BN,
        _flat_slices_cache_key(slices_frozen),
        maj_ops_key,
        platform,
        cert_maj,
        cert_min,
    )
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj
    pool_wire_v = max(int(maj_cfg.wire_version), int(min_cfg.wire_version))

    @jax.jit
    def _dual_greedy_step_flat_u32(
        major_inf: EvalInferParams,
        minor_inf: EvalInferParams,
        flat_u32: jax.Array,
    ) -> jax.Array:
        (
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
        ) = unpack_flat_part_u32(flat_u32, BM, BN, slices_frozen, wire_version=pool_wire_v)
        maj_ext, min_ext, maj_cf, min_cf = (
            unpack_flat_part_v73_u32(flat_u32, BM, BN, slices_frozen)
            if wire_has_tok_ext(pool_wire_v)
            else (None, None, None, None)
        )
        major_p = eval_infer_params_to_dict(major_inf)
        minor_p = eval_infer_params_to_dict(minor_inf)

        ma_logits = forward_model(
            major_p,
            maj_cfg,
            maj_tok,
            tokens_ext_bf16=maj_ext if maj_cfg.has_tok_ext else None,
            events_u32=(
                maj_ev[:, : maj_cfg.max_events] if maj_ev.shape[1] != maj_cfg.max_events else maj_ev
            ),
            event_lens=maj_el,
            desc_bk=maj_desc,
            cand_feat_bf16=maj_cf if maj_cfg.has_cand_feat else None,
            legal_counts=maj_lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        ).action_logits
        mi_logits = forward_model(
            minor_p,
            min_cfg,
            min_tok,
            tokens_ext_bf16=min_ext if min_cfg.has_tok_ext else None,
            events_u32=(
                min_ev[:, : min_cfg.max_events] if min_ev.shape[1] != min_cfg.max_events else min_ev
            ),
            event_lens=min_el,
            desc_bk=min_desc,
            cand_feat_bf16=min_cf if min_cfg.has_cand_feat else None,
            legal_counts=min_lc,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        ).action_logits
        assert ma_logits is not None and mi_logits is not None

        ch_maj = _select_greedy_with_opt_agari_cert(
            ma_logits, maj_desc, maj_lc, maj_tok, apply_cert=cert_maj
        )
        ch_min = _select_greedy_with_opt_agari_cert(
            mi_logits, min_desc, min_lc, min_tok, apply_cert=cert_min
        )
        return jnp.concatenate([ch_maj, ch_min], axis=0)

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_flat_u32
    return _dual_greedy_step_flat_u32


def warmup_eval_jits(
    actor_cfg: V72ModelConfig,
    sample_ro_params: ParamsDict | EvalInferParams,
    batch_size: int,
    *,
    rollout_kernel_ops: dict[str, Any] | None = None,
    device: jax.Device | None = None,
    enable_tail_compact: bool = True,
    tail_batch_size: int | None = None,
    use_flat_u32: bool | None = None,
    flat_part_slices_fn: Any = None,
    force_on_cpu: bool = False,
    agari_certified: bool = False,
    opp_cfg: V72ModelConfig | None = None,
    sample_opp_ro_params: ParamsDict | EvalInferParams | None = None,
    opp_rollout_kernel_ops: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Serial `.lower()` -> concurrent `.compile()` of full + tail eval JITs (0 mid-eval stalls!).

    Automatically selects Wave-8.5C flat-u32 + slim `EvalInferParams` JITs whenever
    `_mahcu_tpu_ext.flat_part_slices` is available (compiling BOTH full `(432, 180)` and tail
    `(108, 48)` concurrently in `ThreadPoolExecutor(max_workers=2)`), falling back cleanly to
    legacy `part_packed` JITs otherwise.
    """
    dev = device or jax.devices()[0]
    if dev.platform == "cpu" and not force_on_cpu:
        return {"skipped_cpu": 1.0, "total_s": 0.0}

    B = int(batch_size)
    if B < 64:
        return {"skipped_small_b": 1.0, "total_s": 0.0}

    rkops = rollout_kernel_ops or {}
    eff_opp_cfg = opp_cfg if opp_cfg is not None else actor_cfg
    opp_rkops = opp_rollout_kernel_ops if opp_rollout_kernel_ops is not None else rkops
    is_cross_arch = (eff_opp_cfg != actor_cfg) or (
        _rkops_cache_key(opp_rkops) != _rkops_cache_key(rkops)
    )
    B_maj, B_min = compact_partition_sizes(B, 0.25)
    B_tail = (
        int(tail_batch_size)
        if tail_batch_size is not None
        else (128 if (enable_tail_compact and B >= 256) else 0)
    )
    if (not enable_tail_compact) or B_tail <= 0 or B_tail >= B:
        B_tail = 0
    B_tail_maj, B_tail_min = compact_tail_partition_sizes(B_tail) if B_tail > 0 else (0, 0)

    fps_fn = flat_part_slices_fn if flat_part_slices_fn is not None else _get_flat_part_slices_fn()
    flat_mode = bool(
        (fps_fn is not None) if use_flat_u32 is None else (use_flat_u32 and fps_fn is not None)
    )

    warm_key: tuple[Any, ...] = (
        "flat_u32" if flat_mode else "part_packed",
        actor_cfg,
        B,
        B_maj,
        B_min,
        B_tail,
        B_tail_maj,
        B_tail_min,
        _rkops_cache_key(rkops),
        dev.platform,
        bool(agari_certified),
    )
    if is_cross_arch:
        warm_key = (*warm_key, eff_opp_cfg, _rkops_cache_key(opp_rkops))
    if warm_key in _EVAL_WARMED_KEYS:
        return {"cached": 1.0, "total_s": 0.0}

    t0 = time.perf_counter()
    sh = jax.sharding.SingleDeviceSharding(dev)

    def _sds(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(shape, jnp.dtype(dt), sharding=sh)

    def _to_inf_sds(p_obj: ParamsDict | EvalInferParams, cfg_p: V72ModelConfig) -> Any:
        if isinstance(p_obj, EvalInferParams):
            return jax.tree.map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh),
                p_obj,
            )
        raw_sds = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), p_obj)
        inf_shape = jax.eval_shape(
            lambda p: pack_eval_infer_params(p, cfg_p, p.get("_stacked_rollout_w")),
            raw_sds,
        )
        return jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh),
            inf_shape,
        )

    jobs: list[tuple[str, Any]] = []
    if flat_mode:
        assert fps_fn is not None
        hero_inf_sds = _to_inf_sds(sample_ro_params, actor_cfg)
        opp_inf_sds = (
            _to_inf_sds(sample_opp_ro_params, eff_opp_cfg)
            if (is_cross_arch and sample_opp_ro_params is not None)
            else hero_inf_sds
        )
        if is_cross_arch:
            dir_specs: tuple[tuple[Any, ...], ...] = (
                (
                    "1v3",
                    eff_opp_cfg,
                    actor_cfg,
                    opp_rkops,
                    rkops,
                    opp_inf_sds,
                    hero_inf_sds,
                    False,
                    bool(agari_certified),
                ),
                (
                    "3v1",
                    actor_cfg,
                    eff_opp_cfg,
                    rkops,
                    opp_rkops,
                    hero_inf_sds,
                    opp_inf_sds,
                    bool(agari_certified),
                    False,
                ),
            )
        elif agari_certified:
            dir_specs = (
                (
                    "1v3",
                    actor_cfg,
                    actor_cfg,
                    rkops,
                    rkops,
                    hero_inf_sds,
                    hero_inf_sds,
                    False,
                    True,
                ),
                (
                    "3v1",
                    actor_cfg,
                    actor_cfg,
                    rkops,
                    rkops,
                    hero_inf_sds,
                    hero_inf_sds,
                    True,
                    False,
                ),
            )
        else:
            dir_specs = (
                ("", actor_cfg, actor_cfg, rkops, rkops, hero_inf_sds, hero_inf_sds, False, False),
            )

        full_slices = _call_slices_fn(fps_fn, B_maj, B_min, wire_version=actor_cfg.wire_version)
        tail_slices = (
            _call_slices_fn(fps_fn, B_tail_maj, B_tail_min, wire_version=actor_cfg.wire_version)
            if B_tail > 0
            else None
        )
        for tag, mj_cfg, mn_cfg, mj_ops, mn_ops, mj_sds, mn_sds, c_maj, c_min in dir_specs:
            sfx = f"_{tag}" if tag else ""
            fn_full_f = _get_dual_greedy_step_flat_u32_fn(
                mj_cfg,
                B_maj,
                B_min,
                full_slices,
                mj_ops,
                dev.platform,
                apply_cert_maj=c_maj,
                apply_cert_min=c_min,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            jobs.append(
                (
                    f"eval_full_part{sfx}",
                    fn_full_f.lower(
                        mj_sds,
                        mn_sds,
                        _sds((_flat_total_words(full_slices),), jnp.uint32),
                    ),
                )
            )
            if B_tail > 0 and tail_slices is not None:
                fn_tail_f = _get_dual_greedy_step_flat_u32_fn(
                    mj_cfg,
                    B_tail_maj,
                    B_tail_min,
                    tail_slices,
                    mj_ops,
                    dev.platform,
                    apply_cert_maj=c_maj,
                    apply_cert_min=c_min,
                    minor_cfg=mn_cfg,
                    minor_rkops=mn_ops,
                )
                jobs.append(
                    (
                        f"eval_tail_part{sfx}",
                        fn_tail_f.lower(
                            mj_sds,
                            mn_sds,
                            _sds((_flat_total_words(tail_slices),), jnp.uint32),
                        ),
                    )
                )
    else:
        assert not isinstance(sample_ro_params, EvalInferParams)
        max_ev = actor_cfg.max_events
        hero_p_sds = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh), sample_ro_params
        )
        opp_p_sds = (
            jax.tree.map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sh), sample_opp_ro_params
            )
            if (is_cross_arch and sample_opp_ro_params is not None)
            else hero_p_sds
        )
        if is_cross_arch:
            dir_specs_p: tuple[tuple[Any, ...], ...] = (
                (
                    "1v3",
                    eff_opp_cfg,
                    actor_cfg,
                    opp_rkops,
                    rkops,
                    opp_p_sds,
                    hero_p_sds,
                    False,
                    bool(agari_certified),
                ),
                (
                    "3v1",
                    actor_cfg,
                    eff_opp_cfg,
                    rkops,
                    opp_rkops,
                    hero_p_sds,
                    opp_p_sds,
                    bool(agari_certified),
                    False,
                ),
            )
        elif agari_certified:
            dir_specs_p = (
                ("1v3", actor_cfg, actor_cfg, rkops, rkops, hero_p_sds, hero_p_sds, False, True),
                ("3v1", actor_cfg, actor_cfg, rkops, rkops, hero_p_sds, hero_p_sds, True, False),
            )
        else:
            dir_specs_p = (
                ("", actor_cfg, actor_cfg, rkops, rkops, hero_p_sds, hero_p_sds, False, False),
            )
        for tag, mj_cfg, mn_cfg, mj_ops, mn_ops, mj_sds, mn_sds, c_maj, c_min in dir_specs_p:
            sfx = f"_{tag}" if tag else ""
            fn_full = _get_dual_greedy_step_part_packed_fn(
                mj_cfg,
                B,
                B_maj,
                B_min,
                mj_ops,
                dev.platform,
                concat_pair=False,
                apply_cert_maj=c_maj,
                apply_cert_min=c_min,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            jobs.append(
                (
                    f"eval_full_part{sfx}",
                    fn_full.lower(
                        mj_sds,
                        mn_sds,
                        _sds((B_maj, 39, 128), jnp.uint16),
                        _sds((B_maj, max_ev), jnp.uint32),
                        _sds((B_maj, 32, 16), jnp.int8),
                        _sds((B_min, 39, 128), jnp.uint16),
                        _sds((B_min, max_ev), jnp.uint32),
                        _sds((B_min, 32, 16), jnp.int8),
                        _sds((2 * B_maj + 2 * B_min + 2 * B,), jnp.int32),
                    ),
                )
            )
            if B_tail > 0:
                fn_tail = _get_dual_greedy_step_part_packed_fn(
                    mj_cfg,
                    B_tail,
                    B_tail_maj,
                    B_tail_min,
                    mj_ops,
                    dev.platform,
                    concat_pair=True,
                    apply_cert_maj=c_maj,
                    apply_cert_min=c_min,
                    minor_cfg=mn_cfg,
                    minor_rkops=mn_ops,
                )
                bt_tot = B_tail_maj + B_tail_min
                jobs.append(
                    (
                        f"eval_tail_part{sfx}",
                        fn_tail.lower(
                            mj_sds,
                            mn_sds,
                            _sds((bt_tot, 39, 128), jnp.uint16),
                            _sds((bt_tot, max_ev), jnp.uint32),
                            _sds((bt_tot, 32, 16), jnp.int8),
                            _sds((2 * B_tail_maj + 2 * B_tail_min + 2 * B_tail,), jnp.int32),
                        ),
                    )
                )

    timings: dict[str, float] = {"num_kernels": float(len(jobs))}

    def _compile_one(nm: str, lo: Any) -> tuple[str, float]:
        tc0 = time.perf_counter()
        lo.compile()
        return nm, time.perf_counter() - tc0

    with ThreadPoolExecutor(max_workers=max(1, min(4, len(jobs)))) as ex:
        for nm, dt in [f.result() for f in [ex.submit(_compile_one, n, l) for n, l in jobs]]:
            timings[f"compile_{nm}_s"] = dt

    _EVAL_WARMED_KEYS.add(warm_key)
    timings["total_s"] = time.perf_counter() - t0
    return timings


def _get_dual_greedy_step_full_fn(
    actor_cfg: V72ModelConfig,
    batch_size: int,
    rkops: dict[str, Any],
    platform: str,
    *,
    use_desc_bk: bool,
    apply_cert_maj: bool = False,
    apply_cert_min: bool = False,
    minor_cfg: V72ModelConfig | None = None,
    minor_rkops: dict[str, Any] | None = None,
) -> Any:
    """Lazy full-batch dual greedy fallback (rare `<3e-7` host-partition overflow or small `B < 64`)."""
    B = int(batch_size)
    cert_maj = bool(apply_cert_maj)
    cert_min = bool(apply_cert_min)
    maj_cfg = actor_cfg
    min_cfg = minor_cfg if minor_cfg is not None else actor_cfg
    maj_ops_key = _rkops_cache_key(rkops)
    min_ops_src = minor_rkops if minor_rkops is not None else rkops
    min_ops_key = _rkops_cache_key(min_ops_src)
    cross_arch = (min_cfg != maj_cfg) or (min_ops_key != maj_ops_key)
    mode = "full_bk" if use_desc_bk else "full_legacy"
    key: tuple[Any, ...] = (mode, maj_cfg, B, maj_ops_key, platform, cert_maj, cert_min)
    if cross_arch:
        key = (*key, min_cfg, min_ops_key)
    fn = _EVAL_JIT_CACHE.get(key)
    if fn is not None:
        return fn

    rkops_maj = dict(rkops)
    rkops_min = dict(min_ops_src) if cross_arch else rkops_maj

    if use_desc_bk:

        @jax.jit
        def _dual_greedy_step_full_bk(
            major_p: ParamsDict,
            minor_p: ParamsDict,
            tok_pad128_u16: jax.Array,
            ev: jax.Array,
            el: jax.Array,
            desc_bk: jax.Array,
            lcs: jax.Array,
            use_minor: jax.Array,
            tok_ext_u16: jax.Array | None = None,
            cand_feat_u16: jax.Array | None = None,
        ) -> jax.Array:
            ma_o = forward_model(
                major_p,
                maj_cfg,
                tok_pad128_u16,
                tokens_ext_bf16=tok_ext_u16 if maj_cfg.has_tok_ext else None,
                events_u32=(
                    ev[:, : maj_cfg.max_events] if ev.shape[1] != maj_cfg.max_events else ev
                ),
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_u16 if maj_cfg.has_cand_feat else None,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                skip_q_pub_head=True,
                kernel_ops=rkops_maj,
            )
            mi_o = forward_model(
                minor_p,
                min_cfg,
                tok_pad128_u16,
                tokens_ext_bf16=tok_ext_u16 if min_cfg.has_tok_ext else None,
                events_u32=(
                    ev[:, : min_cfg.max_events] if ev.shape[1] != min_cfg.max_events else ev
                ),
                event_lens=el,
                desc_bk=desc_bk,
                cand_feat_bf16=cand_feat_u16 if min_cfg.has_cand_feat else None,
                legal_counts=lcs,
                return_dense_bk=True,
                skip_value_head=True,
                skip_belief_heads=True,
                skip_q_pub_head=True,
                kernel_ops=rkops_min,
            )
            assert ma_o.action_logits is not None and mi_o.action_logits is not None
            if cert_maj or cert_min:
                ch_maj = _select_greedy_with_opt_agari_cert(
                    ma_o.action_logits, desc_bk, lcs, tok_pad128_u16, apply_cert=cert_maj
                )
                ch_min = _select_greedy_with_opt_agari_cert(
                    mi_o.action_logits, desc_bk, lcs, tok_pad128_u16, apply_cert=cert_min
                )
                return jnp.where(use_minor, ch_min, ch_maj)
            logits = jnp.where(use_minor[:, None], mi_o.action_logits, ma_o.action_logits)
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
            return jnp.argmax(jnp.where(valid_bk, logits, -1.0e30), axis=-1).astype(jnp.int32)

        _EVAL_JIT_CACHE[key] = _dual_greedy_step_full_bk
        return _dual_greedy_step_full_bk

    @jax.jit
    def _dual_greedy_step_full_legacy(
        major_p: ParamsDict,
        minor_p: ParamsDict,
        tok_u16: jax.Array,
        ev: jax.Array,
        el: jax.Array,
        desc: jax.Array,
        gid: jax.Array,
        offs: jax.Array,
        lcs: jax.Array,
        use_minor: jax.Array,
    ) -> jax.Array:
        ma_o = forward_model(
            major_p,
            maj_cfg,
            tok_u16,
            events_u32=ev[:, : maj_cfg.max_events] if ev.shape[1] != maj_cfg.max_events else ev,
            event_lens=el,
            desc_i8=desc,
            cand_game_id=gid,
            cand_offsets=offs,
            legal_counts=lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_maj,
        )
        mi_o = forward_model(
            minor_p,
            min_cfg,
            tok_u16,
            events_u32=ev[:, : min_cfg.max_events] if ev.shape[1] != min_cfg.max_events else ev,
            event_lens=el,
            desc_i8=desc,
            cand_game_id=gid,
            cand_offsets=offs,
            legal_counts=lcs,
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            skip_q_pub_head=True,
            kernel_ops=rkops_min,
        )
        assert ma_o.action_logits is not None and mi_o.action_logits is not None
        if cert_maj or cert_min:
            slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
            flat_idx = jnp.minimum(offs.astype(jnp.int32)[:, None] + slot_k, desc.shape[0] - 1)
            desc_bk_leg = desc[flat_idx]
            ch_maj = _select_greedy_with_opt_agari_cert(
                ma_o.action_logits, desc_bk_leg, lcs, tok_u16, apply_cert=cert_maj
            )
            ch_min = _select_greedy_with_opt_agari_cert(
                mi_o.action_logits, desc_bk_leg, lcs, tok_u16, apply_cert=cert_min
            )
            return jnp.where(use_minor, ch_min, ch_maj)
        logits = jnp.where(use_minor[:, None], mi_o.action_logits, ma_o.action_logits)
        slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
        valid_bk = slot_k < lcs.astype(jnp.int32)[:, None]
        return jnp.argmax(jnp.where(valid_bk, logits, -1.0e30), axis=-1).astype(jnp.int32)

    _EVAL_JIT_CACHE[key] = _dual_greedy_step_full_legacy
    return _dual_greedy_step_full_legacy


def evaluate_h2h_tpu(
    hero_params: ParamsDict,
    opp_params: ParamsDict,
    actor_cfg: V72ModelConfig,
    pool: Any,
    *,
    opp_cfg: V72ModelConfig | None = None,
    cohort: int = 2,
    cohort2: int | None = None,
    eval_seed: int = 81000,
    num_quads_per_dir: int = 256,
    rollout_kernel_ops: dict[str, Any] | None = None,
    device: jax.Device | None = None,
    enable_tail_compact: bool = True,
    tail_batch_size: int | None = None,
    indep_dir_seeds: bool = True,
    max_steps: int = 4096,
    enable_aivat: bool = False,
    agari_certified: bool = False,
    dual_agari_report: bool = False,
) -> dict[str, Any]:
    """Run exact duplicate-deal bidirectional H2H (num_quads_per_dir*4*2 games total).

    Uses Wave-8.5C flat 1D `uint32` host partitioning (`pack_eval_step_flat_u32`, 1 H2D + 1 D2H
    per step, zero PJRT 2D/3D CPU transposes), slim 34-leaf `EvalInferParams`, dead-game tail
    compaction (`n_alive <= 128 -> (108, 48)` when `B >= 256`), parallel full+tail cold warmup,
    `skip_compact=True` when supported, and 2-cohort CPU-TPU ping-pong overlap. Supports optional
    cross-architecture `opp_cfg != actor_cfg` (packing and forwarding hero and opponent with their
    respective configs). When `dual_agari_report=True`, runs raw followed by
    `+AgariOrder.CERTIFIED` on identical `eval_seed` and attaches `agari_certified_eval` and
    `agari_certified_delta_pl120`.
    """
    if dual_agari_report:
        raw_res = evaluate_h2h_tpu(
            hero_params,
            opp_params,
            actor_cfg,
            pool,
            opp_cfg=opp_cfg,
            cohort=cohort,
            cohort2=cohort2,
            eval_seed=eval_seed,
            num_quads_per_dir=num_quads_per_dir,
            rollout_kernel_ops=rollout_kernel_ops,
            device=device,
            enable_tail_compact=enable_tail_compact,
            tail_batch_size=tail_batch_size,
            indep_dir_seeds=indep_dir_seeds,
            max_steps=max_steps,
            enable_aivat=enable_aivat,
            agari_certified=False,
            dual_agari_report=False,
        )
        cert_res = evaluate_h2h_tpu(
            hero_params,
            opp_params,
            actor_cfg,
            pool,
            opp_cfg=opp_cfg,
            cohort=cohort,
            cohort2=cohort2,
            eval_seed=eval_seed,
            num_quads_per_dir=num_quads_per_dir,
            rollout_kernel_ops=rollout_kernel_ops,
            device=device,
            enable_tail_compact=enable_tail_compact,
            tail_batch_size=tail_batch_size,
            indep_dir_seeds=indep_dir_seeds,
            max_steps=max_steps,
            enable_aivat=enable_aivat,
            agari_certified=True,
            dual_agari_report=False,
        )
        raw_res["agari_certified_eval"] = cert_res
        raw_res["agari_certified_delta_pl120"] = float(cert_res["arena_pl120"]) - float(
            raw_res["arena_pl120"]
        )
        return raw_res

    t0 = time.perf_counter()
    dev = device or jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)
    is_cpu = dev.platform == "cpu"
    B = int(pool.batch_per_cohort)
    assert B % 4 == 0
    quads_per_wave = B // 4
    n_waves = max(1, (num_quads_per_dir + quads_per_wave - 1) // quads_per_wave)
    actual_quads = n_waves * quads_per_wave
    rkops = rollout_kernel_ops or {}
    eff_opp_cfg = opp_cfg if opp_cfg is not None else actor_cfg

    # Commit both param dicts to `dev` so 1v3 (opp, hero) and 3v1 (hero, opp) share ONE executable
    # whenever `eff_opp_cfg == actor_cfg`. Drop train-only auxiliary heads (ABC-1b Q_pub_rank4,
    # DrawCV-37, ReadingTarget, CandTarget) so 0-ply eval never allocates or runs them (0.0 ms).
    hero_params = strip_train_only_aux_params(hero_params)
    opp_params = strip_train_only_aux_params(opp_params)
    # Auto zero-init upgrade `wire_v6` checkpoints (e.g. s1_ref) when evaluating under `wire_v7`/`wire_v8`.
    if actor_cfg.has_tok_ext:
        hero_params = ensure_v73_wire_params(hero_params, actor_cfg)
        if not eff_opp_cfg.has_tok_ext:
            eff_opp_cfg = replace(eff_opp_cfg, wire_version=actor_cfg.wire_version)
        opp_params = ensure_v73_wire_params(opp_params, eff_opp_cfg)
    elif eff_opp_cfg.has_tok_ext:
        opp_params = ensure_v73_wire_params(opp_params, eff_opp_cfg)
    hero_p = jax.device_put(hero_params, sh)
    opp_p = jax.device_put(opp_params, sh)

    if rkops and (eff_opp_cfg.directed_graph_bias != actor_cfg.directed_graph_bias):
        from .kernels.dispatch import make_kernel_ops

        inferred_backend = (
            "tier2" if "rollout_mega_6l" in rkops else ("tier15" if "attn_s39" in rkops else "xla")
        )
        _, opp_rkops = make_kernel_ops(
            "xla" if is_cpu else inferred_backend,  # type: ignore[arg-type]
            directed_graph_bias=eff_opp_cfg.directed_graph_bias,
        )
    else:
        opp_rkops = rkops

    mega_hero = rkops.get("rollout_mega_6l")
    mega_opp = opp_rkops.get("rollout_mega_6l")
    fps_fn = _get_flat_part_slices_fn(pool)
    has_flat_eval = (fps_fn is not None) and hasattr(pool, "pack_eval_step_flat_u32") and (B >= 64)
    has_host_part = has_flat_eval or (
        (not actor_cfg.has_tok_ext)
        and (not eff_opp_cfg.has_tok_ext)
        and hasattr(pool, "pack_partitioned_step")
        and (B >= 64)
    )

    hero_inf: EvalInferParams | None = None
    opp_inf: EvalInferParams | None = None
    if has_flat_eval:
        # Pack slim 34-leaf EvalInferParams (+ vertical rollout weights) ONCE via cached JIT!
        pack_inf_hero = _get_pack_eval_infer_fn(actor_cfg, mega_hero, dev.platform)
        pack_inf_opp = (
            pack_inf_hero
            if (eff_opp_cfg == actor_cfg and mega_opp is mega_hero)
            else _get_pack_eval_infer_fn(eff_opp_cfg, mega_opp, dev.platform)
        )
        hero_inf = pack_inf_hero(hero_p)
        opp_inf = pack_inf_opp(opp_p)
        hero_ro: ParamsDict = (
            {**hero_p, "_stacked_rollout_w": hero_inf.stacked_w}
            if hero_inf.stacked_w is not None
            else hero_p
        )
        opp_ro: ParamsDict = (
            {**opp_p, "_stacked_rollout_w": opp_inf.stacked_w}
            if opp_inf.stacked_w is not None
            else opp_p
        )
    else:
        if (
            mega_hero is not None
            and hasattr(mega_hero, "pack_weights")
            and supports_vertical_vmem_backbone(actor_cfg)
            and actor_cfg.enable_graph_bias
        ):
            pack_fn_h = _get_pack_weights_fn(actor_cfg, mega_hero, dev.platform)
            hero_ro = {**hero_p, "_stacked_rollout_w": pack_fn_h(hero_p)}
        else:
            hero_ro = hero_p
        if (
            mega_opp is not None
            and hasattr(mega_opp, "pack_weights")
            and supports_vertical_vmem_backbone(eff_opp_cfg)
            and eff_opp_cfg.enable_graph_bias
        ):
            pack_fn_o = _get_pack_weights_fn(eff_opp_cfg, mega_opp, dev.platform)
            opp_ro = {**opp_p, "_stacked_rollout_w": pack_fn_o(opp_p)}
        else:
            opp_ro = opp_p

    B_maj, B_min = compact_partition_sizes(B, 0.25) if has_host_part else (B, B)
    B_tail = (
        int(tail_batch_size)
        if tail_batch_size is not None
        else (128 if (enable_tail_compact and has_host_part and B >= 256) else 0)
    )
    use_tail_compact = bool(enable_tail_compact and has_host_part and (0 < B_tail < B))
    B_tail_maj, B_tail_min = compact_tail_partition_sizes(B_tail) if use_tail_compact else (0, 0)

    _eval_pool_wire_v = max(int(actor_cfg.wire_version), int(eff_opp_cfg.wire_version))
    _full_slices_eval = (
        _call_slices_fn(fps_fn, B_maj, B_min, wire_version=_eval_pool_wire_v)
        if has_flat_eval
        else None
    )
    _tail_slices_eval = (
        _call_slices_fn(fps_fn, B_tail_maj, B_tail_min, wire_version=_eval_pool_wire_v)
        if (has_flat_eval and use_tail_compact)
        else None
    )
    # Direction 0 (1v3): major==Opp, minor==Hero; Direction 1 (3v1): major==Hero, minor==Opp.
    _dir_cert_flags: tuple[tuple[bool, bool], tuple[bool, bool]] = (
        (False, bool(agari_certified)),
        (bool(agari_certified), False),
    )
    _dir_cfgs: tuple[
        tuple[V72ModelConfig, V72ModelConfig], tuple[V72ModelConfig, V72ModelConfig]
    ] = (
        (eff_opp_cfg, actor_cfg),
        (actor_cfg, eff_opp_cfg),
    )
    _dir_ops: tuple[
        tuple[dict[str, Any], dict[str, Any]], tuple[dict[str, Any], dict[str, Any]]
    ] = (
        (opp_rkops, rkops),
        (rkops, opp_rkops),
    )
    _dual_greedy_full_flat_dir = tuple(
        (
            _get_dual_greedy_step_flat_u32_fn(
                mj_cfg,
                B_maj,
                B_min,
                _full_slices_eval,
                mj_ops,
                dev.platform,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (has_flat_eval and _full_slices_eval is not None)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )
    _dual_greedy_tail_flat_dir = tuple(
        (
            _get_dual_greedy_step_flat_u32_fn(
                mj_cfg,
                B_tail_maj,
                B_tail_min,
                _tail_slices_eval,
                mj_ops,
                dev.platform,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (has_flat_eval and use_tail_compact and _tail_slices_eval is not None)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )
    _dual_greedy_part_packed_dir = tuple(
        (
            _get_dual_greedy_step_part_packed_fn(
                mj_cfg,
                B,
                B_maj,
                B_min,
                mj_ops,
                dev.platform,
                concat_pair=False,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (has_host_part and not has_flat_eval)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )
    _dual_greedy_tail_packed_dir = tuple(
        (
            _get_dual_greedy_step_part_packed_fn(
                mj_cfg,
                B_tail,
                B_tail_maj,
                B_tail_min,
                mj_ops,
                dev.platform,
                concat_pair=True,
                apply_cert_maj=cmaj,
                apply_cert_min=cmin,
                minor_cfg=mn_cfg,
                minor_rkops=mn_ops,
            )
            if (use_tail_compact and not has_flat_eval)
            else None
        )
        for (cmaj, cmin), (mj_cfg, mn_cfg), (mj_ops, mn_ops) in zip(
            _dir_cert_flags, _dir_cfgs, _dir_ops, strict=True
        )
    )

    # Parallel cold warmup on live TPU so full + tail buckets compile concurrently (0 mid-eval stall!)
    if has_host_part and not is_cpu:
        warmup_eval_jits(
            actor_cfg,
            hero_inf if (has_flat_eval and hero_inf is not None) else hero_ro,
            B,
            rollout_kernel_ops=rkops,
            device=dev,
            enable_tail_compact=use_tail_compact,
            tail_batch_size=B_tail if use_tail_compact else 0,
            use_flat_u32=has_flat_eval,
            flat_part_slices_fn=fps_fn,
            agari_certified=bool(agari_certified),
            opp_cfg=eff_opp_cfg,
            sample_opp_ro_params=(opp_inf if (has_flat_eval and opp_inf is not None) else opp_ro),
            opp_rollout_kernel_ops=opp_rkops,
        )

    seat_rot = np.arange(B, dtype=np.int32) & 3  # game 4*q+k has hero (1v3) or opp (3v1) at seat k
    jobs: list[tuple[int, int]] = [(direction, w) for direction in (0, 1) for w in range(n_waves)]

    if cohort2 is None and int(getattr(pool, "num_cohorts", cohort + 1)) > cohort + 1:
        cohort2 = cohort + 1
    use_pingpong = (cohort2 is not None) and (cohort2 != cohort) and (len(jobs) >= 2)
    cohorts = [cohort, cohort2] if use_pingpong else [cohort]
    n_slots = len(cohorts)

    # Native C++ MahCuTpuPool slabs are fixed-address for the pool lifetime; caching views
    # avoids ~4,000 nanobind 30-ndarray dict reconstructions per eval!
    is_native_pool = type(pool).__module__ == "_mahcu_tpu_ext"
    cached_views: dict[int, dict[str, Any]] = (
        {c: pool.views(c) for c in cohorts} if is_native_pool else {}
    )

    def _get_views(c: int) -> dict[str, Any]:
        return cached_views[c] if is_native_pool else pool.views(c)

    sample_v0 = _get_views(cohorts[0])
    use_skip_compact = _supports_skip_compact(pool) and ("desc_bk" in sample_v0)
    use_compute_aivat_kw = _supports_compute_aivat(pool)
    step_extra_kw: dict[str, Any] = {}
    if use_skip_compact:
        step_extra_kw["skip_compact"] = True
    if use_compute_aivat_kw:
        step_extra_kw["compute_aivat"] = bool(enable_aivat)

    hero_calls_dir = [0, 0]
    hero_call_opps_dir = [0, 0]
    hero_riichis_dir = [0, 0]
    hero_riichi_opps_dir = [0, 0]
    hero_wins_dir = [0, 0]
    hero_win_opps_dir = [0, 0]
    hero_fuuro_kyokus_dir = [0, 0]
    hero_seat_kyokus_dir = [0, 0]
    total_kyokus = 0
    full_part_steps = 0
    tail_compact_steps = 0
    tail_overflow_steps = 0

    def _put_one(arr: np.ndarray) -> jax.Array:
        if is_cpu:
            return jax.device_put(np.array(arr, copy=True), sh)
        return jax.device_put(arr, sh)

    def _put_tuple(raw_in: tuple[Any, ...]) -> tuple[jax.Array, ...]:
        if is_cpu:
            return jax.device_put(
                tuple(np.array(x, copy=True) if isinstance(x, np.ndarray) else x for x in raw_in),
                sh,
            )
        return jax.device_put(raw_in, sh)

    # Pre-allocated per-slot host staging buffers (zero per-step allocations!)
    slot_acts: list[np.ndarray] = [np.zeros((B,), dtype=np.int32) for _ in range(n_slots)]
    slot_n_alive: list[int] = [B] * n_slots
    slot_meta_full: list[np.ndarray] = (
        [np.empty((2 * B_maj + 2 * B_min + 2 * B,), dtype=np.int32) for _ in range(n_slots)]
        if (has_host_part and not has_flat_eval)
        else []
    )
    max_ev_eval = actor_cfg.max_events
    if use_tail_compact and not has_flat_eval:
        bt_tot = B_tail_maj + B_tail_min
        slot_tail_tok = [np.zeros((bt_tot, 39, 128), dtype=np.uint16) for _ in range(n_slots)]
        slot_tail_ev = [np.zeros((bt_tot, max_ev_eval), dtype=np.uint32) for _ in range(n_slots)]
        slot_tail_desc = [np.zeros((bt_tot, 32, 16), dtype=np.int8) for _ in range(n_slots)]
        slot_tail_meta = [
            np.zeros((2 * B_tail_maj + 2 * B_tail_min + 2 * B_tail,), dtype=np.int32)
            for _ in range(n_slots)
        ]
    else:
        slot_tail_tok = []
        slot_tail_ev = []
        slot_tail_desc = []
        slot_tail_meta = []

    f_o_maj_lc = B_maj
    f_o_min_el = 2 * B_maj
    f_o_min_lc = 2 * B_maj + B_min
    f_o_inv = 2 * B_maj + 2 * B_min
    f_o_use = f_o_inv + B

    t_o_maj_lc = B_tail_maj
    t_o_min_el = 2 * B_tail_maj
    t_o_min_lc = 2 * B_tail_maj + B_tail_min
    t_o_inv = 2 * B_tail_maj + 2 * B_tail_min
    t_o_use = t_o_inv + B_tail

    def _prep_step_inputs(
        s: int,
        c: int,
        direction: int,
        done_mask: np.ndarray,
        v: dict[str, Any] | None = None,
    ) -> tuple[str, Any, Any, tuple[jax.Array, ...], np.ndarray, Any]:
        nonlocal full_part_steps, tail_compact_steps, tail_overflow_steps
        if v is None:
            v = _get_views(c)
        actor_seat = v["actor_seat"]
        if direction == 0:
            is_hero = actor_seat == seat_rot
            major_p, minor_p, use_minor = opp_ro, hero_ro, is_hero
            major_inf, minor_inf = opp_inf, hero_inf
        else:
            is_hero = actor_seat != seat_rot
            major_p, minor_p, use_minor = hero_ro, opp_ro, ~is_hero
            major_inf, minor_inf = hero_inf, opp_inf

        # Wave-8.5C Flat 1D uint32 path (1 H2D, 1 D2H, 34-leaf EvalInferParams, C++ tail + full!)
        if has_flat_eval:
            if use_tail_compact and slot_n_alive[s] <= B_tail:
                flat_u32, n_maj, n_min, overflow, maj_gids, min_gids, _n_alive = (
                    pool.pack_eval_step_flat_u32(c, use_minor, done_mask, B_tail_maj, B_tail_min)
                )
                if not overflow:
                    nm_i = int(n_maj)
                    nn_i = int(n_min)
                    maj_g = np.array(maj_gids[:nm_i], dtype=np.int32, copy=True)
                    min_g = np.array(min_gids[:nn_i], dtype=np.int32, copy=True)
                    tail_compact_steps += 1
                    return (
                        "tail_flat",
                        major_inf,
                        minor_inf,
                        (_put_one(flat_u32),),
                        is_hero,
                        (B_tail_maj, nm_i, nn_i, maj_g, min_g),
                    )
                tail_overflow_steps += 1

            flat_u32, n_maj, n_min, overflow, maj_gids, min_gids, _n_alive = (
                pool.pack_eval_step_flat_u32(c, use_minor, done_mask, B_maj, B_min)
            )
            if not overflow:
                nm_i = int(n_maj)
                nn_i = int(n_min)
                maj_g = np.array(maj_gids[:nm_i], dtype=np.int32, copy=True)
                min_g = np.array(min_gids[:nn_i], dtype=np.int32, copy=True)
                full_part_steps += 1
                return (
                    "full_flat",
                    major_inf,
                    minor_inf,
                    (_put_one(flat_u32),),
                    is_hero,
                    (B_maj, nm_i, nn_i, maj_g, min_g),
                )

        # Legacy Wave-8.5 dead-game tail compaction (mock / pre-8.5C C++ pool fallback)
        if (
            (not has_flat_eval)
            and use_tail_compact
            and ("tok_pub_pad128_u16" in v)
            and ("desc_bk" in v)
        ):
            lcs_v = v["legal_counts"]
            alive_idx = np.flatnonzero((~done_mask) & (lcs_v > 0))
            n_alive = int(alive_idx.size)
            if 0 < n_alive <= B_tail:
                use_min_a = use_minor[alive_idx]
                maj_pos = np.flatnonzero(~use_min_a)
                min_pos = np.flatnonzero(use_min_a)
                n_maj = int(maj_pos.size)
                n_min = int(min_pos.size)
                if n_maj <= B_tail_maj and n_min <= B_tail_min:
                    maj_g = alive_idx[maj_pos]
                    min_g = alive_idx[min_pos]
                    t_tok = slot_tail_tok[s]
                    t_ev = slot_tail_ev[s]
                    t_desc = slot_tail_desc[s]
                    t_meta = slot_tail_meta[s]

                    tok_src = v["tok_pub_pad128_u16"]
                    ev_src = v["events_u32"]
                    desc_src = v["desc_bk"]
                    el_src = v["event_lens"]

                    if n_maj > 0:
                        t_tok[:n_maj] = tok_src[maj_g]
                        t_ev[:n_maj] = ev_src[maj_g]
                        t_desc[:n_maj] = desc_src[maj_g]
                    if n_maj < B_tail_maj:
                        t_tok[n_maj:B_tail_maj] = 0
                        t_ev[n_maj:B_tail_maj] = 0
                        t_desc[n_maj:B_tail_maj] = 0

                    m0 = B_tail_maj
                    if n_min > 0:
                        t_tok[m0 : m0 + n_min] = tok_src[min_g]
                        t_ev[m0 : m0 + n_min] = ev_src[min_g]
                        t_desc[m0 : m0 + n_min] = desc_src[min_g]
                    if n_min < B_tail_min:
                        t_tok[m0 + n_min :] = 0
                        t_ev[m0 + n_min :] = 0
                        t_desc[m0 + n_min :] = 0

                    t_meta.fill(0)
                    if n_maj > 0:
                        t_meta[0:n_maj] = el_src[maj_g]
                        t_meta[t_o_maj_lc : t_o_maj_lc + n_maj] = lcs_v[maj_g]
                        t_meta[t_o_inv + maj_pos] = np.arange(n_maj, dtype=np.int32)
                    if n_min > 0:
                        t_meta[t_o_min_el : t_o_min_el + n_min] = el_src[min_g]
                        t_meta[t_o_min_lc : t_o_min_lc + n_min] = lcs_v[min_g]
                        t_meta[t_o_inv + min_pos] = np.arange(n_min, dtype=np.int32)
                    t_meta[t_o_use : t_o_use + n_alive] = use_min_a

                    tail_compact_steps += 1
                    return (
                        "tail_packed",
                        major_p,
                        minor_p,
                        _put_tuple((t_tok, t_ev, t_desc, t_meta)),
                        is_hero,
                        alive_idx,
                    )
                tail_overflow_steps += 1

        if has_host_part and (not has_flat_eval):
            part = pool.pack_partitioned_step(c, use_minor, B_maj, B_min)
            if part["fits"]:
                meta = slot_meta_full[s]
                meta[0:f_o_maj_lc] = part["maj_event_lens"]
                meta[f_o_maj_lc:f_o_min_el] = part["maj_legal_counts"]
                meta[f_o_min_el:f_o_min_lc] = part["min_event_lens"]
                meta[f_o_min_lc:f_o_inv] = part["min_legal_counts"]
                meta[f_o_inv:f_o_use] = part["inv_slot"]
                meta[f_o_use:] = part["use_minor_u8"]
                raw_in = (
                    part["maj_tok_pad128_u16"],
                    part["maj_events_u32"],
                    part["maj_desc_bk"],
                    part["min_tok_pad128_u16"],
                    part["min_events_u32"],
                    part["min_desc_bk"],
                    meta,
                )
                full_part_steps += 1
                return "part_packed", major_p, minor_p, _put_tuple(raw_in), is_hero, None

        if ("desc_bk" in v) and ("tok_pub_pad128_u16" in v):
            raw_in_list: list[Any] = [
                v["tok_pub_pad128_u16"],
                v["events_u32"],
                np.asarray(v["event_lens"], dtype=np.int32),
                v["desc_bk"],
                np.asarray(v["legal_counts"], dtype=np.int32),
                use_minor,
            ]
            if (actor_cfg.has_tok_ext or eff_opp_cfg.has_tok_ext) and (
                "tok_ext_u16" in v or "cand_feat_u16" in v
            ):
                raw_in_list.append(v.get("tok_ext_u16"))
                raw_in_list.append(v.get("cand_feat_u16"))
            return "full_bk", major_p, minor_p, _put_tuple(tuple(raw_in_list)), is_hero, None

        raw_in = (
            v["tok_pub_u16"],
            v["events_u32"],
            np.asarray(v["event_lens"], dtype=np.int32),
            v["desc_compact"],
            v["cand_game_id"],
            np.asarray(v["cand_offsets"], dtype=np.int32),
            np.asarray(v["legal_counts"], dtype=np.int32),
            use_minor,
        )
        return "full_legacy", major_p, minor_p, _put_tuple(raw_in), is_hero, None

    job_iter = iter(jobs)
    slot_job: list[tuple[int, int] | None] = [None] * n_slots
    slot_ranks: list[np.ndarray] = [np.full((B, 4), -1, dtype=np.int32) for _ in range(n_slots)]
    slot_done: list[np.ndarray] = [np.zeros((B,), dtype=np.bool_) for _ in range(n_slots)]
    slot_seat_open: list[np.ndarray] = [np.zeros((B, 4), dtype=np.bool_) for _ in range(n_slots)]
    slot_steps: list[int] = [0] * n_slots
    slot_ready_in: list[tuple[str, Any, Any, tuple[jax.Array, ...], np.ndarray, Any] | None] = [
        None
    ] * n_slots
    slot_pending: list[tuple[str, jax.Array, np.ndarray, Any] | None] = [None] * n_slots
    completed_ranks: dict[tuple[int, int], np.ndarray] = {}

    # VR-1A (ADR-V72-038): exact CUDA eval_quad_seed parity (v72_eval_stats.hpp:16-25)
    _DIR_3V1_SALT = 0x3F1B72D19E3779B9
    _reset_eval_fn = getattr(pool, "reset_eval_quads", None)
    _has_native_indep_seed = False
    if _reset_eval_fn is not None:
        if "indep_dir_seeds" in (getattr(_reset_eval_fn, "__doc__", "") or ""):
            _has_native_indep_seed = True
        else:
            try:
                _has_native_indep_seed = (
                    "indep_dir_seeds" in inspect.signature(_reset_eval_fn).parameters
                )
            except (TypeError, ValueError):
                _has_native_indep_seed = False

    def _dir_seed(direction: int) -> int:
        if indep_dir_seeds and direction == 1:
            return (int(eval_seed) ^ _DIR_3V1_SALT) & 0xFFFFFFFFFFFFFFFF
        return int(eval_seed) & 0xFFFFFFFFFFFFFFFF

    def _load_next_job(s: int) -> bool:
        nxt = next(job_iter, None)
        if nxt is None:
            slot_job[s] = None
            slot_ready_in[s] = None
            slot_pending[s] = None
            return False
        direction, w = nxt
        c = cohorts[s]
        if _has_native_indep_seed:
            pool.reset_eval_quads(
                c,
                int(eval_seed) & 0xFFFFFFFFFFFFFFFF,
                int(w * quads_per_wave),
                False,
                use_skip_compact,
                direction == 1,
                bool(indep_dir_seeds),
            )
        else:
            pool.reset_eval_quads(c, _dir_seed(direction), int(w * quads_per_wave), False)
        slot_job[s] = nxt
        slot_ranks[s] = np.full((B, 4), -1, dtype=np.int32)
        slot_done[s] = np.zeros((B,), dtype=np.bool_)
        slot_seat_open[s].fill(False)
        slot_n_alive[s] = B
        slot_steps[s] = 0
        slot_ready_in[s] = _prep_step_inputs(s, c, direction, slot_done[s])
        slot_pending[s] = None
        return True

    def _launch_slot(s: int) -> None:
        inp = slot_ready_in[s]
        if inp is not None:
            job_s = slot_job[s]
            assert job_s is not None
            dir_s = int(job_s[0])
            cmaj_s, cmin_s = _dir_cert_flags[dir_s]
            mode, major_p, minor_p, d_in, is_hero, extra_meta = inp
            if mode == "tail_flat":
                fn_tf = _dual_greedy_tail_flat_dir[dir_s]
                assert fn_tf is not None
                ch_d = fn_tf(major_p, minor_p, d_in[0])
            elif mode == "full_flat":
                fn_ff = _dual_greedy_full_flat_dir[dir_s]
                assert fn_ff is not None
                ch_d = fn_ff(major_p, minor_p, d_in[0])
            elif mode == "tail_packed":
                fn_tp = _dual_greedy_tail_packed_dir[dir_s]
                assert fn_tp is not None
                ch_d = fn_tp(major_p, minor_p, *d_in)
            elif mode == "part_packed":
                fn_pp = _dual_greedy_part_packed_dir[dir_s]
                assert fn_pp is not None
                ch_d = fn_pp(major_p, minor_p, *d_in)
            elif mode == "full_bk":
                mj_cfg_s, mn_cfg_s = _dir_cfgs[dir_s]
                mj_ops_s, mn_ops_s = _dir_ops[dir_s]
                fn_full = _get_dual_greedy_step_full_fn(
                    mj_cfg_s,
                    B,
                    mj_ops_s,
                    dev.platform,
                    use_desc_bk=True,
                    apply_cert_maj=cmaj_s,
                    apply_cert_min=cmin_s,
                    minor_cfg=mn_cfg_s,
                    minor_rkops=mn_ops_s,
                )
                ch_d = fn_full(major_p, minor_p, *d_in)
            else:
                mj_cfg_s, mn_cfg_s = _dir_cfgs[dir_s]
                mj_ops_s, mn_ops_s = _dir_ops[dir_s]
                fn_leg = _get_dual_greedy_step_full_fn(
                    mj_cfg_s,
                    B,
                    mj_ops_s,
                    dev.platform,
                    use_desc_bk=False,
                    apply_cert_maj=cmaj_s,
                    apply_cert_min=cmin_s,
                    minor_cfg=mn_cfg_s,
                    minor_rkops=mn_ops_s,
                )
                ch_d = fn_leg(major_p, minor_p, *d_in)
            slot_pending[s] = (mode, ch_d, is_hero, extra_meta)
            slot_ready_in[s] = None

    def _finish_step_slot(s: int) -> None:
        nonlocal total_kyokus
        pend = slot_pending[s]
        if pend is None:
            return
        mode, ch_d, is_hero, extra_meta = pend
        slot_pending[s] = None
        c = cohorts[s]
        job = slot_job[s]
        assert job is not None
        direction, _w = job
        ch_local = np.asarray(jax.device_get(ch_d), dtype=np.int32)
        v = _get_views(c)
        done_mask = slot_done[s]
        acts = slot_acts[s]
        acts.fill(0)

        hero_gids_fast: np.ndarray | None = None
        aid_bk = v.get("cand_action_id_bk")
        if mode in ("full_flat", "tail_flat"):
            bm_cap, n_maj, n_min, maj_g, min_g = extra_meta
            if aid_bk is not None:
                if n_maj > 0:
                    acts[maj_g] = aid_bk[maj_g, ch_local[:n_maj]]
                if n_min > 0:
                    acts[min_g] = aid_bk[min_g, ch_local[bm_cap : bm_cap + n_min]]
            elif use_skip_compact:
                dbk = v["desc_bk"]
                if n_maj > 0:
                    acts[maj_g] = dbk[maj_g, ch_local[:n_maj], 0].view(np.uint8)
                if n_min > 0:
                    acts[min_g] = dbk[min_g, ch_local[bm_cap : bm_cap + n_min], 0].view(np.uint8)
            else:
                offs = v["cand_offsets"]
                act_ids = v["cand_action_id"]
                if n_maj > 0:
                    acts[maj_g] = act_ids[offs[maj_g] + ch_local[:n_maj]]
                if n_min > 0:
                    acts[min_g] = act_ids[offs[min_g] + ch_local[bm_cap : bm_cap + n_min]]
            # Direction 0 (1v3): minor==hero -> min_g; Direction 1 (3v1): major==hero -> maj_g!
            hero_gids_fast = min_g if direction == 0 else maj_g
            alive = None
        else:
            lcs = v["legal_counts"]
            alive = (~done_mask) & (lcs > 0)
            if aid_bk is not None and mode != "full_legacy":
                if extra_meta is not None:
                    if extra_meta.size:
                        acts[extra_meta] = aid_bk[extra_meta, ch_local[: extra_meta.size]]
                elif np.any(alive):
                    aidx = np.flatnonzero(alive)
                    acts[aidx] = aid_bk[aidx, ch_local[aidx]]
            elif use_skip_compact and mode != "full_legacy":
                dbk = v["desc_bk"]
                if extra_meta is not None:
                    if extra_meta.size:
                        acts[extra_meta] = dbk[extra_meta, ch_local[: extra_meta.size], 0].view(
                            np.uint8
                        )
                elif np.any(alive):
                    aidx = np.flatnonzero(alive)
                    acts[aidx] = dbk[aidx, ch_local[aidx], 0].view(np.uint8)
            else:
                offs = v["cand_offsets"]
                act_ids = v["cand_action_id"]
                if extra_meta is not None:
                    if extra_meta.size:
                        acts[extra_meta] = act_ids[
                            offs[extra_meta] + ch_local[: extra_meta.size]
                        ].astype(np.int32)
                elif np.any(alive):
                    aidx = np.flatnonzero(alive)
                    acts[aidx] = act_ids[offs[aidx] + ch_local[aidx]].astype(np.int32)

        pre_step_actor_seat = (
            np.array(v["actor_seat"], copy=True)
            if (
                v.get("kyoku_open_mask") is None
                and v.get("prev_actor_seat") is None
                and "actor_seat" in v
            )
            else None
        )
        if step_extra_kw:
            pool.step_and_encode(c, acts, False, False, **step_extra_kw)
        else:
            pool.step_and_encode(c, acts, False, False)
        vn = _get_views(c)

        # Accumulate hero combat style stats ONLY on active hero lanes (separated by 1v3 vs 3v1!)
        if hero_gids_fast is not None:
            if hero_gids_fast.size > 0:
                hero_call_opps_dir[direction] += int(vn["step_call_opp"][hero_gids_fast].sum())
                hero_calls_dir[direction] += int(vn["step_call_chosen"][hero_gids_fast].sum())
                hero_riichi_opps_dir[direction] += int(vn["step_riichi_opp"][hero_gids_fast].sum())
                hero_riichis_dir[direction] += int(vn["step_riichi_ch"][hero_gids_fast].sum())
                hero_win_opps_dir[direction] += int(vn["step_win_legal"][hero_gids_fast].sum())
                hero_wins_dir[direction] += int(vn["step_win_chosen"][hero_gids_fast].sum())
        else:
            assert alive is not None
            h_alive = alive & is_hero
            if np.any(h_alive):
                hero_call_opps_dir[direction] += int(np.sum(vn["step_call_opp"][h_alive]))
                hero_calls_dir[direction] += int(np.sum(vn["step_call_chosen"][h_alive]))
                hero_riichi_opps_dir[direction] += int(np.sum(vn["step_riichi_opp"][h_alive]))
                hero_riichis_dir[direction] += int(np.sum(vn["step_riichi_ch"][h_alive]))
                hero_win_opps_dir[direction] += int(np.sum(vn["step_win_legal"][h_alive]))
                hero_wins_dir[direction] += int(np.sum(vn["step_win_chosen"][h_alive]))

        # Track open-hand (!is_concealed) state per seat and count fuuro kyokus at kyoku end
        # (matches ext_eval_pool_tpu.hpp:394-397 instead of summing raw call actions).
        active_lanes = ~done_mask
        open_mask_arr = vn.get("kyoku_open_mask")
        if open_mask_arr is None:
            called_idx = np.flatnonzero(active_lanes & (vn["step_call_chosen"] > 0))
            if called_idx.size > 0:
                prev_seats = vn.get("prev_actor_seat")
                if prev_seats is not None:
                    slot_seat_open[s][called_idx, prev_seats[called_idx] & 3] = True
                elif pre_step_actor_seat is not None:
                    slot_seat_open[s][called_idx, pre_step_actor_seat[called_idx] & 3] = True

        kd_idx = np.flatnonzero(active_lanes & (vn["kyoku_done"] > 0))
        alive_kd = int(kd_idx.size)
        if alive_kd > 0:
            total_kyokus += alive_kd
            k_seats = seat_rot[kd_idx]
            if open_mask_arr is not None:
                km = open_mask_arr[kd_idx]
                if direction == 0:
                    hero_fuuro_kyokus_dir[0] += int(((km >> k_seats) & 1).sum())
                    hero_seat_kyokus_dir[0] += alive_kd
                else:
                    all_open = (km & 1) + ((km >> 1) & 1) + ((km >> 2) & 1) + ((km >> 3) & 1)
                    opp_open = (km >> k_seats) & 1
                    hero_fuuro_kyokus_dir[1] += int((all_open - opp_open).sum())
                    hero_seat_kyokus_dir[1] += 3 * alive_kd
            else:
                so = slot_seat_open[s]
                if direction == 0:
                    hero_fuuro_kyokus_dir[0] += int(so[kd_idx, k_seats].sum())
                    hero_seat_kyokus_dir[0] += alive_kd
                else:
                    all_open = so[kd_idx].sum(axis=1)
                    opp_open = so[kd_idx, k_seats].astype(np.int32)
                    hero_fuuro_kyokus_dir[1] += int((all_open - opp_open).sum())
                    hero_seat_kyokus_dir[1] += 3 * alive_kd
                so[kd_idx, :] = False

        td = vn["term_done"]
        if td.any():
            newly = (td > 0) & (~done_mask)
            if newly.any():
                nidx = np.flatnonzero(newly)
                slot_ranks[s][nidx] = vn["term_rank4"][nidx]
                done_mask[nidx] = True
                slot_n_alive[s] -= int(nidx.size)

        slot_steps[s] += 1
        if slot_n_alive[s] <= 0 or slot_steps[s] >= max_steps:
            completed_ranks[job] = slot_ranks[s].copy()
            _load_next_job(s)
        else:
            slot_ready_in[s] = _prep_step_inputs(s, c, direction, done_mask, v=vn)

    for s in range(n_slots):
        _load_next_job(s)

    if n_slots == 2:
        # 2-cohort CPU-TPU ping-pong: keep TPU executing slot `cur` while Genoa CPU steps `other`!
        _launch_slot(0)
        cur = 1
        while any(j is not None for j in slot_job):
            other = 1 - cur
            if slot_ready_in[cur] is not None:
                _launch_slot(cur)
            if slot_pending[other] is not None:
                _finish_step_slot(other)
            cur = other
    else:
        while slot_job[0] is not None:
            _launch_slot(0)
            _finish_step_slot(0)

    quad_pl120_1v3: list[float] = []
    quad_pl120_3v1: list[float] = []
    quad_pt7d_1v3: list[float] = []
    quad_pt7d_3v1: list[float] = []
    quad_pt9d_1v3: list[float] = []
    quad_pt9d_3v1: list[float] = []
    quad_mr_1v3: list[float] = []
    quad_mr_3v1: list[float] = []
    quad_rates_1v3: list[np.ndarray] = []
    quad_rates_3v1_opp: list[np.ndarray] = []
    quad_complete_mask: dict[int, list[bool]] = {0: [], 1: []}
    completed_games = 0
    timed_out_games = 0

    for direction in (0, 1):  # 0 = 1v3 (1 hero vs 3 opp), 1 = 3v1 (3 hero vs 1 opp)
        for w in range(n_waves):
            final_ranks = completed_ranks[(direction, w)]
            # Aggregate per duplicate-deal quad (4 games per quad), guarding strictly against
            # timed-out games (rank == -1 or out of 0..3; NEVER index _PL120_U[-1]!).
            # Direction 0 (1v3): unique seat k is Hero -> Hero's 1-seat payout & 4-rank vector.
            # Direction 1 (3v1): unique seat k is Opponent -> Opponent's 1-seat payout & 4-rank vector
            # (matching CUDA v72_eval_stats.cpp:937-965 1:1!).
            for q in range(quads_per_wave):
                q_ok = True
                pl_q = pt7_q = pt9_q = mr_q = 0.0
                r_cnt = np.zeros(4, dtype=np.float64)
                for k in range(4):
                    g = 4 * q + k
                    rk = int(final_ranks[g, k])  # rank of unique seat k
                    if rk < 0 or rk > 3:
                        q_ok = False
                        timed_out_games += 1
                    else:
                        completed_games += 1
                        pl_q += _PL120_U[rk]
                        pt7_q += _PT7D_U[rk]
                        pt9_q += _PT9D_REL_U[rk]
                        mr_q += rk + 1.0
                        r_cnt[rk] += 1.0
                quad_complete_mask[direction].append(q_ok)
                if not q_ok:
                    continue
                if direction == 0:
                    quad_pl120_1v3.append(pl_q / 4.0)
                    quad_pt7d_1v3.append(pt7_q / 4.0)
                    quad_pt9d_1v3.append(pt9_q / 4.0)
                    quad_mr_1v3.append(mr_q / 4.0)
                    quad_rates_1v3.append(r_cnt / 4.0)
                else:
                    quad_pl120_3v1.append(pl_q / 4.0)
                    quad_pt7d_3v1.append(pt7_q / 4.0)
                    quad_pt9d_3v1.append(pt9_q / 4.0)
                    quad_mr_3v1.append(mr_q / 4.0)
                    quad_rates_3v1_opp.append(r_cnt / 4.0)

    # In legacy coupled-seed mode (indep_dir_seeds=False), keep only paired quads valid in BOTH dirs
    if not indep_dir_seeds:
        pair_ok = [a and b for a, b in zip(quad_complete_mask[0], quad_complete_mask[1])]
        idx0 = [i for i, ok in enumerate(quad_complete_mask[0]) if ok]
        idx1 = [i for i, ok in enumerate(quad_complete_mask[1]) if ok]
        keep0 = [pos for pos, q_i in enumerate(idx0) if pair_ok[q_i]]
        keep1 = [pos for pos, q_i in enumerate(idx1) if pair_ok[q_i]]
        quad_pl120_1v3 = [quad_pl120_1v3[i] for i in keep0]
        quad_pt7d_1v3 = [quad_pt7d_1v3[i] for i in keep0]
        quad_pt9d_1v3 = [quad_pt9d_1v3[i] for i in keep0]
        quad_mr_1v3 = [quad_mr_1v3[i] for i in keep0]
        quad_rates_1v3 = [quad_rates_1v3[i] for i in keep0]
        quad_pl120_3v1 = [quad_pl120_3v1[i] for i in keep1]
        quad_pt7d_3v1 = [quad_pt7d_3v1[i] for i in keep1]
        quad_pt9d_3v1 = [quad_pt9d_3v1[i] for i in keep1]
        quad_mr_3v1 = [quad_mr_3v1[i] for i in keep1]
        quad_rates_3v1_opp = [quad_rates_3v1_opp[i] for i in keep1]

    q_pl_1 = np.asarray(quad_pl120_1v3, dtype=np.float64)
    q_pl_3_opp = np.asarray(quad_pl120_3v1, dtype=np.float64)
    q_pt7_1 = np.asarray(quad_pt7d_1v3, dtype=np.float64)
    q_pt7_3_opp = np.asarray(quad_pt7d_3v1, dtype=np.float64)
    q_pt9_1 = np.asarray(quad_pt9d_1v3, dtype=np.float64)
    q_pt9_3_opp = np.asarray(quad_pt9d_3v1, dtype=np.float64)
    q_mr_1 = np.asarray(quad_mr_1v3, dtype=np.float64)
    q_mr_3_opp = np.asarray(quad_mr_3v1, dtype=np.float64)

    nq1 = int(q_pl_1.size)
    nq3 = int(q_pl_3_opp.size)
    nq = min(nq1, nq3)

    # Exact per-direction & symmetric bidirectional rank_rates (v72_eval_stats.cpp:937-962; ZERO 2x dilution!)
    p1_mean = (
        np.mean(np.stack(quad_rates_1v3, axis=0), axis=0)
        if quad_rates_1v3
        else np.full(4, 0.25, dtype=np.float64)
    )
    p3_mean = (
        np.mean(np.stack(quad_rates_3v1_opp, axis=0), axis=0)
        if quad_rates_3v1_opp
        else np.full(4, 0.25, dtype=np.float64)
    )
    rank_rates_net = 0.25 + 0.5 * (p1_mean - p3_mean)

    def _stats_1d(arr: np.ndarray) -> tuple[float, float, float, float, float, float]:
        if arr.size == 0:
            return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1) / math.sqrt(arr.size)) if arr.size > 1 else 0.0
        tc = _t_crit_95(int(arr.size) - 1)
        p05 = float(np.percentile(arr, 5))
        p95 = float(np.percentile(arr, 95))
        return m, se, m - tc * se, m + tc * se, p05, p95

    def _stats_bidir(
        a1: np.ndarray, a3: np.ndarray, *, is_mr: bool = False
    ) -> tuple[float, float, float, float, float, float, np.ndarray]:
        n_pair = min(a1.size, a3.size)
        q_net = (
            0.5 * (a1[:n_pair] + (5.0 - a3[:n_pair]))
            if is_mr
            else 0.5 * (a1[:n_pair] - a3[:n_pair])
        )
        if a1.size == 0 or a3.size == 0:
            base = 2.5 if is_mr else 0.0
            return base, 0.0, base, base, base, base, q_net
        if indep_dir_seeds:
            m1 = float(np.mean(a1))
            m3 = float(np.mean(a3))
            m = 0.5 * (m1 + (5.0 - m3)) if is_mr else 0.5 * (m1 - m3)
            v1 = float(np.var(a1, ddof=1) / a1.size) if a1.size > 1 else 0.0
            v3 = float(np.var(a3, ddof=1) / a3.size) if a3.size > 1 else 0.0
            se = 0.5 * math.sqrt(max(0.0, v1 + v3))
            df1 = max(1, int(a1.size) - 1)
            df3 = max(1, int(a3.size) - 1)
            denom = (v1 * v1) / float(df1) + (v3 * v3) / float(df3)
            w_df = round(((v1 + v3) ** 2) / denom) if denom > 1.0e-18 else max(1, n_pair - 1)
            tc = _t_crit_95(max(1, w_df))
            p05 = float(np.percentile(q_net, 5)) if q_net.size > 0 else m
            p95 = float(np.percentile(q_net, 95)) if q_net.size > 0 else m
            return m, se, m - tc * se, m + tc * se, p05, p95, q_net
        m, se, lo, hi, p05, p95 = _stats_1d(q_net)
        return m, se, lo, hi, p05, p95, q_net

    pl_m, pl_se, pl_lo, pl_hi, pl_p05, pl_p95, q_pl_net = _stats_bidir(q_pl_1, q_pl_3_opp)
    pt7_m, pt7_se, pt7_lo, pt7_hi, pt7_p05, pt7_p95, _ = _stats_bidir(q_pt7_1, q_pt7_3_opp)
    pt9_m, pt9_se, pt9_lo, pt9_hi, _, _, _ = _stats_bidir(q_pt9_1, q_pt9_3_opp)
    mr_m, mr_se, mr_lo, mr_hi, mr_p05, mr_p95, _ = _stats_bidir(q_mr_1, q_mr_3_opp, is_mr=True)
    pl1_m, pl1_se, _, _, _, _ = _stats_1d(q_pl_1)
    pl3_m, pl3_se, _, _, _, _ = _stats_1d(q_pl_3_opp)

    wall_s = time.perf_counter() - t0
    total_games = actual_quads * 4 * 2

    hero_kyokus_1v3 = int(hero_seat_kyokus_dir[0])
    hero_kyokus_3v1 = int(hero_seat_kyokus_dir[1])
    hero_seat_kyokus = hero_kyokus_1v3 + hero_kyokus_3v1
    hero_fuuro_all = int(hero_fuuro_kyokus_dir[0] + hero_fuuro_kyokus_dir[1])
    hero_calls_all = int(hero_calls_dir[0] + hero_calls_dir[1])
    hero_call_opps_all = int(hero_call_opps_dir[0] + hero_call_opps_dir[1])
    hero_riichis_all = int(hero_riichis_dir[0] + hero_riichis_dir[1])
    hero_riichi_opps_all = int(hero_riichi_opps_dir[0] + hero_riichi_opps_dir[1])
    hero_wins_all = int(hero_wins_dir[0] + hero_wins_dir[1])
    hero_win_opps_all = int(hero_win_opps_dir[0] + hero_win_opps_dir[1])

    call_rate_1v3 = float(hero_fuuro_kyokus_dir[0]) / float(max(hero_kyokus_1v3, 1))
    call_rate_3v1 = float(hero_fuuro_kyokus_dir[1]) / float(max(hero_kyokus_3v1, 1))
    call_rate_all = float(hero_fuuro_all) / float(max(hero_seat_kyokus, 1))
    riichi_rate_1v3 = float(hero_riichis_dir[0]) / float(max(hero_kyokus_1v3, 1))
    riichi_rate_3v1 = float(hero_riichis_dir[1]) / float(max(hero_kyokus_3v1, 1))
    riichi_rate_all = float(hero_riichis_all) / float(max(hero_seat_kyokus, 1))
    call_opp_rate_1v3 = float(hero_calls_dir[0]) / float(max(hero_call_opps_dir[0], 1))
    call_opp_rate_3v1 = float(hero_calls_dir[1]) / float(max(hero_call_opps_dir[1], 1))
    riichi_opp_rate_1v3 = float(hero_riichis_dir[0]) / float(max(hero_riichi_opps_dir[0], 1))
    riichi_opp_rate_3v1 = float(hero_riichis_dir[1]) / float(max(hero_riichi_opps_dir[1], 1))

    return {
        "eval_seed": int(eval_seed),
        "indep_dir_seeds": bool(indep_dir_seeds),
        "opp_type": "s1_h2h",
        "bidirectional": True,
        "aivat_applied": False,
        "agari_certified": bool(agari_certified),
        "games": int(total_games),
        "games_completed": int(completed_games),
        "games_timed_out": int(timed_out_games),
        "quads_per_dir": int(nq),
        "games_per_sec": float(completed_games) / max(wall_s, 1.0e-6),
        "wall_s": float(wall_s),
        "arena_pl120": pl_m,
        "arena_pl120_se": pl_se,
        "arena_pl120_ci95_lo": pl_lo,
        "arena_pl120_ci95_hi": pl_hi,
        "arena_pl120_1v3": pl1_m,
        "arena_pl120_3v1": -pl3_m,
        "arena_pl_raw": pl_m / 120.0,
        "arena_pl_raw_se": pl_se / 120.0,
        "arena_pl_raw_ci95_lo": pl_lo / 120.0,
        "arena_pl_raw_ci95_hi": pl_hi / 120.0,
        "arena_pl_raw_p05": pl_p05 / 120.0,
        "arena_pl_raw_p95": pl_p95 / 120.0,
        "dir_1v3": {
            "games": int(nq1 * 4),
            "quads": int(nq1),
            "arena_pl_raw": pl1_m / 120.0,
            "arena_pl_raw_se": pl1_se / 120.0,
            "rank_rates": [float(p1_mean[r]) for r in range(4)],
            "hero_kyokus": hero_kyokus_1v3,
            "call_rate": call_rate_1v3,
            "riichi_rate": riichi_rate_1v3,
            "call_opp_rate": call_opp_rate_1v3,
            "riichi_opp_rate": riichi_opp_rate_1v3,
        },
        "dir_3v1_opp": {
            "games": int(nq3 * 4),
            "quads": int(nq3),
            "arena_pl_raw": pl3_m / 120.0,
            "arena_pl_raw_se": pl3_se / 120.0,
            "rank_rates": [float(p3_mean[r]) for r in range(4)],
            "hero_kyokus": hero_kyokus_3v1,
            "hero_call_rate": call_rate_3v1,
            "hero_riichi_rate": riichi_rate_3v1,
            "hero_call_opp_rate": call_opp_rate_3v1,
            "hero_riichi_opp_rate": riichi_opp_rate_3v1,
        },
        "pt_7d": pt7_m,
        "pt_7d_se": pt7_se,
        "pt_7d_ci95_lo": pt7_lo,
        "pt_7d_ci95_hi": pt7_hi,
        "pt_7d_p05": pt7_p05,
        "pt_7d_p95": pt7_p95,
        "pt7d": pt7_m,
        "pt7d_se": pt7_se,
        "pt_9d_rel": pt9_m,
        "pt_9d_rel_se": pt9_se,
        "pt_9d_rel_ci95_lo": pt9_lo,
        "pt_9d_rel_ci95_hi": pt9_hi,
        "pt9d_rel": pt9_m,
        "mean_rank": mr_m,
        "mean_rank_se": mr_se,
        "mean_rank_ci95_lo": mr_lo,
        "mean_rank_ci95_hi": mr_hi,
        "mean_rank_p05": mr_p05,
        "mean_rank_p95": mr_p95,
        "rank_rates": [float(rank_rates_net[r]) for r in range(4)],
        "call_rate": call_rate_1v3 if hero_kyokus_1v3 > 0 else call_rate_all,
        "riichi_rate": riichi_rate_1v3 if hero_kyokus_1v3 > 0 else riichi_rate_all,
        "call_rate_1v3": call_rate_1v3,
        "call_rate_3v1": call_rate_3v1,
        "call_rate_all": call_rate_all,
        "riichi_rate_1v3": riichi_rate_1v3,
        "riichi_rate_3v1": riichi_rate_3v1,
        "riichi_rate_all": riichi_rate_all,
        "call_opp_rate": float(hero_calls_all) / float(max(hero_call_opps_all, 1)),
        "riichi_opp_rate": float(hero_riichis_all) / float(max(hero_riichi_opps_all, 1)),
        "win_take_ratio": float(hero_wins_all) / float(max(hero_win_opps_all, 1)),
        "hero_kyokus": int(hero_seat_kyokus),
        "hero_kyokus_1v3": hero_kyokus_1v3,
        "hero_kyokus_3v1": hero_kyokus_3v1,
        "full_partition_steps": int(full_part_steps),
        "tail_compact_steps": int(tail_compact_steps),
        "tail_overflow_steps": int(tail_overflow_steps),
        "quad_pl120_net": [round(float(x), 4) for x in q_pl_net],
    }


run_v72_h2h_eval_tpu = evaluate_h2h_tpu
