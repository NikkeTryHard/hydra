"""Raw-K flat-buffer unpacking helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    TOK_EXT_COLS_V73,
)
from ..eval_tpu import (
    _flat_slice_max_events,
    _flat_slice_start,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS as _TOK_META_ROWS,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS,
)
from ..rl_loss import (
    H3GrpOracle,
)
from .packets import PackedRolloutGroup
from .raw_unpack_k_views import _flat_raw_k_split_bounds, _flat_raw_k_v73_bf16_bounds
from .raw_views import _is_packed_raw_slices


def _unpack_one_flat_raw_k_split_bf16(
    bf16_g: jax.Array,  # [2 * s_tail] bf16
    tail_g: jax.Array,  # [total_words - s_tail] u32
    B_micro: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
    need_priv: bool = True,
    need_actor: bool = True,
) -> tuple[
    jax.Array | tuple[jax.Array, jax.Array],
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
    """Single-group zero-bitcast unpack of `(bf16_g, tail_g)` for pipelined per-group sweeps."""
    M = int(B_micro)
    max_ev = _flat_slice_max_events(slices, wire_version)
    is_packed = _is_packed_raw_slices(slices)
    _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(slices, M)
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    s_tok_bf = s_tok * 2
    if is_packed:
        tok_meta_bf = bf16_g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, _TOK_META_ROWS, 128)
        s_tile = _flat_slice_start(slices, "tok_tile_u32") - s_tail
        tok_tile_u32 = tail_g[s_tile : s_tile + M * _TOK_TILE_U32_COLS].reshape(
            M, _TOK_TILE_U32_COLS
        )
        tok_bf: jax.Array | tuple[jax.Array, jax.Array] = (tok_tile_u32, tok_meta_bf)
    elif n_tok_bf == (M * 39 * 128):
        tok_bf = bf16_g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, 128)[
            :, :, :PUBLIC_WIRE_WIDTH
        ]
    else:
        tok_bf = bf16_g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, PUBLIC_WIRE_WIDTH)
    priv_bf = (
        bf16_g[s_priv * 2 : s_priv * 2 + n_priv_bf].reshape(M, 39, PRIV_EXTRA_COLS)
        if need_priv
        else None
    )
    tok_ext_bf = (
        bf16_g[s_ext * 2 : s_ext * 2 + n_ext_bf].reshape(M, 39, TOK_EXT_COLS_V73)
        if has_ext
        else None
    )
    cand_feat_bf = (
        bf16_g[s_cf * 2 : s_cf * 2 + n_cf_bf].reshape(M, 32, CAND_FEAT_COLS_V73)
        if (has_cf and need_actor)
        else None
    )
    s_ev = _flat_slice_start(slices, "events_u32") - s_tail
    events_u32 = tail_g[s_ev : s_ev + M * max_ev].reshape(M, max_ev)
    s_el = _flat_slice_start(slices, "event_lens") - s_tail
    event_lens = lax.bitcast_convert_type(tail_g[s_el : s_el + M], jnp.int32)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    if need_actor:
        s_dbk = _flat_slice_start(slices, dbk_key) - s_tail
        desc_bk: jax.Array | None = lax.bitcast_convert_type(
            tail_g[s_dbk : s_dbk + (M * 32 * 16) // 4], jnp.int8
        ).reshape(M, 32, 16)
        s_lc = _flat_slice_start(slices, "legal_counts") - s_tail
        legal_counts: jax.Array | None = lax.bitcast_convert_type(
            tail_g[s_lc : s_lc + M], jnp.int32
        )
    else:
        desc_bk = None
        legal_counts = None
    if need_priv:
        s_seat = _flat_slice_start(slices, "actor_seat") - s_tail
        actor_seat: jax.Array | None = lax.bitcast_convert_type(
            tail_g[s_seat : s_seat + M], jnp.int32
        )
    else:
        actor_seat = None
    return (
        tok_bf,
        priv_bf,
        tok_ext_bf,
        cand_feat_bf,
        events_u32,
        event_lens,
        desc_bk,
        legal_counts,
        actor_seat,
    )


def _unpack_one_flat_raw_k_u32(
    raw_g: jax.Array,  # [total_words] u32
    B_micro: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
    need_priv: bool = True,
    need_actor: bool = True,
) -> tuple[
    jax.Array | tuple[jax.Array, jax.Array],
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
    jax.Array,
    jax.Array,
    jax.Array | None,
    jax.Array | None,
    jax.Array | None,
]:
    """Single-group unpack of a 1D uint32 `raw_k` slab for pipelined per-group sweeps."""
    M = int(B_micro)
    max_ev = _flat_slice_max_events(slices, wire_version)
    if _is_packed_raw_slices(slices):
        s_meta = _flat_slice_start(slices, "tok_meta_u16")
        tok_meta_bf = lax.bitcast_convert_type(
            raw_g[s_meta : s_meta + (M * _TOK_META_ROWS * 128) // 2], jnp.bfloat16
        ).reshape(M, _TOK_META_ROWS, 128)
        s_tile = _flat_slice_start(slices, "tok_tile_u32")
        tok_tile_u32 = raw_g[s_tile : s_tile + M * _TOK_TILE_U32_COLS].reshape(
            M, _TOK_TILE_U32_COLS
        )
        tok_bf: jax.Array | tuple[jax.Array, jax.Array] = (tok_tile_u32, tok_meta_bf)
    else:
        tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in slices else "tok_pub_u16"
        s_tok = _flat_slice_start(slices, tok_key)
        v_tok = slices[tok_key]
        tok_span = (
            (int(v_tok[1]) - int(v_tok[0])) if isinstance(v_tok, (tuple, list)) else (M * 39 * 64)
        )
        n_tok_128 = (M * 39 * 128) // 2
        n_tok_pub = (M * 39 * PUBLIC_WIRE_WIDTH) // 2
        if tok_key == "tok_pub_pad128_u16" or tok_span >= n_tok_128:
            tok_u16 = lax.bitcast_convert_type(
                raw_g[s_tok : s_tok + n_tok_128], jnp.uint16
            ).reshape(M, 39, 128)
            tok_bf = lax.bitcast_convert_type(tok_u16[:, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16)
        else:
            tok_bf = lax.bitcast_convert_type(
                raw_g[s_tok : s_tok + n_tok_pub], jnp.bfloat16
            ).reshape(M, 39, PUBLIC_WIRE_WIDTH)
    if need_priv:
        s_priv = _flat_slice_start(slices, "priv_extra_u16")
        priv_bf: jax.Array | None = lax.bitcast_convert_type(
            raw_g[s_priv : s_priv + (M * 39 * PRIV_EXTRA_COLS) // 2], jnp.bfloat16
        ).reshape(M, 39, PRIV_EXTRA_COLS)
    else:
        priv_bf = None
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    tok_ext_bf = (
        lax.bitcast_convert_type(raw_g[s_ext : s_ext + n_ext_bf // 2], jnp.bfloat16).reshape(
            M, 39, TOK_EXT_COLS_V73
        )
        if has_ext
        else None
    )
    cand_feat_bf = (
        lax.bitcast_convert_type(raw_g[s_cf : s_cf + n_cf_bf // 2], jnp.bfloat16).reshape(
            M, 32, CAND_FEAT_COLS_V73
        )
        if (has_cf and need_actor)
        else None
    )
    s_ev = _flat_slice_start(slices, "events_u32")
    events_u32 = raw_g[s_ev : s_ev + M * max_ev].reshape(M, max_ev)
    s_el = _flat_slice_start(slices, "event_lens")
    event_lens = lax.bitcast_convert_type(raw_g[s_el : s_el + M], jnp.int32)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    if need_actor:
        s_dbk = _flat_slice_start(slices, dbk_key)
        desc_bk: jax.Array | None = lax.bitcast_convert_type(
            raw_g[s_dbk : s_dbk + (M * 32 * 16) // 4], jnp.int8
        ).reshape(M, 32, 16)
        s_lc = _flat_slice_start(slices, "legal_counts")
        legal_counts: jax.Array | None = lax.bitcast_convert_type(raw_g[s_lc : s_lc + M], jnp.int32)
    else:
        desc_bk = None
        legal_counts = None
    if need_priv:
        s_seat = _flat_slice_start(slices, "actor_seat")
        actor_seat: jax.Array | None = lax.bitcast_convert_type(
            raw_g[s_seat : s_seat + M], jnp.int32
        )
    else:
        actor_seat = None
    return (
        tok_bf,
        priv_bf,
        tok_ext_bf,
        cand_feat_bf,
        events_u32,
        event_lens,
        desc_bk,
        legal_counts,
        actor_seat,
    )


def _build_batched_vgrp_rp(
    oracle: H3GrpOracle,
    vgrp_req_c: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]],
    num_cohorts: int,
    horizon: int,
    bc: int,
    *,
    min_round: int = 0,
) -> np.ndarray:
    """Deferred single-batch H3GrpOracle evaluation across all non-terminal kyoku boundaries."""
    vgrp_all = np.zeros((num_cohorts * horizon, bc, 4, 4), dtype=np.float32)
    step_list: list[np.ndarray] = []
    lane_list: list[np.ndarray] = []
    sc_list: list[np.ndarray] = []
    rk_list: list[np.ndarray] = []
    kyo_list: list[np.ndarray] = []
    idlr_list: list[np.ndarray] = []
    for c in range(num_cohorts):
        base_s = c * horizon
        for t_local, k_idx, sc_pts, rk_v, kyo_v, idlr_v in vgrp_req_c[c]:
            step_list.append(np.full((k_idx.size,), base_s + t_local, dtype=np.int32))
            lane_list.append(k_idx)
            sc_list.append(sc_pts)
            rk_list.append(rk_v)
            kyo_list.append(kyo_v)
            idlr_list.append(idlr_v)
    if sc_list:
        step_all = np.concatenate(step_list, axis=0)
        lane_all = np.concatenate(lane_list, axis=0)
        sc_all = np.concatenate(sc_list, axis=0)
        rk_all = np.concatenate(rk_list, axis=0)
        kyo_all = np.concatenate(kyo_list, axis=0)
        idlr_all = np.concatenate(idlr_list, axis=0)
        rounds_all = rk_all >> 8
        min_r = int(min_round)
        if min_r > 0:
            keep = rounds_all >= min_r
            if not np.any(keep):
                return vgrp_all
            step_all = step_all[keep]
            lane_all = lane_all[keep]
            sc_all = sc_all[keep]
            rk_all = rk_all[keep]
            rounds_all = rounds_all[keep]
            kyo_all = kyo_all[keep]
            idlr_all = idlr_all[keep]
        rp_all = oracle.predict_marginals_batch(
            sc_all, rounds_all, rk_all & 0xFF, kyo_all, idlr_all
        )
        vgrp_all[step_all, lane_all] = rp_all
    return vgrp_all


def _build_ema_compact_indices(
    lc_flat_np: np.ndarray,
    hero_flat_np: np.ndarray,
    n_grp_total: int,
    n_compact_grp: int,
    B_micro: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build static-bucket `(gather_idx [G_c, B_m], inv_idx [G, B_m])` for active-hero actor_ema.

    Returns `None` when active hero rows exceed `n_compact_grp * B_micro`, triggering safe
    fallback to the full `n_grp_total`-chunk `actor_ema` sweep (2 static shapes max, 0 recompiles).
    """
    n_tot = int(n_grp_total) * int(B_micro)
    k_cap = int(n_compact_grp) * int(B_micro)
    active_flat = (lc_flat_np.reshape(n_tot) >= 2) & hero_flat_np.reshape(n_tot).astype(
        np.bool_, copy=False
    )
    act_idx = np.flatnonzero(active_flat).astype(np.int32)
    n_act = int(act_idx.size)
    if n_act > k_cap:
        return None
    gather_idx = np.zeros((k_cap,), dtype=np.int32)
    if n_act > 0:
        gather_idx[:n_act] = act_idx
    inv_idx = np.full((n_tot,), k_cap, dtype=np.int32)
    if n_act > 0:
        inv_idx[act_idx] = np.arange(n_act, dtype=np.int32)
    return gather_idx.reshape(n_compact_grp, B_micro), inv_idx.reshape(n_grp_total, B_micro)


def _unpack_flat_raw_k_batch(
    flat_all: jax.Array,  # [n_grp_total, total_words] u32
    n_grp_total: int,
    B_micro: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
    skip_belief_targets: bool = False,
    skip_priv_extra: bool = False,
    out_groups: int | None = None,
    out_b_micro: int | None = None,
) -> PackedRolloutGroup:
    """Zero-gather vectorized unpack of `[n_grp_total, total_words]` C++ raw-K flat uint32 slabs."""
    G = int(n_grp_total)
    M = int(B_micro)
    out_G = G if out_groups is None else int(out_groups)
    out_M = M if out_b_micro is None else int(out_b_micro)
    assert G * M == out_G * out_M, (
        f"raw_k batch unpack row mismatch: {G} * {M} != {out_G} * {out_M}"
    )
    max_ev = _flat_slice_max_events(slices, wire_version)
    tok_bf: jax.Array | None
    tok_tile_u32: jax.Array | None = None
    tok_meta_bf: jax.Array | None = None
    if _is_packed_raw_slices(slices):
        tok_bf = None
        s_meta = _flat_slice_start(slices, "tok_meta_u16")
        tok_meta_bf = lax.bitcast_convert_type(
            flat_all[:, s_meta : s_meta + (M * _TOK_META_ROWS * 128) // 2], jnp.bfloat16
        ).reshape(out_G, out_M, _TOK_META_ROWS, 128)
        s_tile = _flat_slice_start(slices, "tok_tile_u32")
        tok_tile_u32 = flat_all[:, s_tile : s_tile + M * _TOK_TILE_U32_COLS].reshape(
            out_G, out_M, _TOK_TILE_U32_COLS
        )
    else:
        tok_key = "tok_pub_pad128_u16" if "tok_pub_pad128_u16" in slices else "tok_pub_u16"
        s_tok = _flat_slice_start(slices, tok_key)
        v_tok = slices[tok_key]
        tok_span = (
            (int(v_tok[1]) - int(v_tok[0])) if isinstance(v_tok, (tuple, list)) else (M * 39 * 64)
        )
        n_tok_128 = (M * 39 * 128) // 2
        n_tok_pub = (M * 39 * PUBLIC_WIRE_WIDTH) // 2
        if tok_key == "tok_pub_pad128_u16" or tok_span >= n_tok_128:
            tok_u16 = lax.bitcast_convert_type(
                flat_all[:, s_tok : s_tok + n_tok_128], jnp.uint16
            ).reshape(out_G, out_M, 39, 128)
            tok_bf = lax.bitcast_convert_type(tok_u16[:, :, :, :PUBLIC_WIRE_WIDTH], jnp.bfloat16)
        else:
            tok_bf = lax.bitcast_convert_type(
                flat_all[:, s_tok : s_tok + n_tok_pub], jnp.bfloat16
            ).reshape(out_G, out_M, 39, PUBLIC_WIRE_WIDTH)

    if skip_priv_extra:
        priv_bf: jax.Array | None = None
    else:
        s_priv = _flat_slice_start(slices, "priv_extra_u16")
        priv_bf = lax.bitcast_convert_type(
            flat_all[:, s_priv : s_priv + (M * 39 * PRIV_EXTRA_COLS) // 2], jnp.bfloat16
        ).reshape(out_G, out_M, 39, PRIV_EXTRA_COLS)

    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    tok_ext_bf: jax.Array | None = None
    cand_feat_bf: jax.Array | None = None
    if has_ext:
        tok_ext_bf = lax.bitcast_convert_type(
            flat_all[:, s_ext : s_ext + n_ext_bf // 2], jnp.bfloat16
        ).reshape(out_G, out_M, 39, TOK_EXT_COLS_V73)
    if has_cf:
        cand_feat_bf = lax.bitcast_convert_type(
            flat_all[:, s_cf : s_cf + n_cf_bf // 2], jnp.bfloat16
        ).reshape(out_G, out_M, 32, CAND_FEAT_COLS_V73)

    s_ev = _flat_slice_start(slices, "events_u32")
    events_u32 = flat_all[:, s_ev : s_ev + M * max_ev].reshape(out_G, out_M, max_ev)

    s_el = _flat_slice_start(slices, "event_lens")
    event_lens = lax.bitcast_convert_type(flat_all[:, s_el : s_el + M], jnp.int32).reshape(
        out_G, out_M
    )

    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key)
    desc_bk = lax.bitcast_convert_type(
        flat_all[:, s_dbk : s_dbk + (M * 32 * 16) // 4], jnp.int8
    ).reshape(out_G, out_M, 32, 16)

    s_lc = _flat_slice_start(slices, "legal_counts")
    legal_counts = lax.bitcast_convert_type(flat_all[:, s_lc : s_lc + M], jnp.int32).reshape(
        out_G, out_M
    )

    if skip_belief_targets:
        b1_cd1_u8 = jnp.zeros((out_G, 1, 1, 1), dtype=jnp.uint8)
        b2_wait_u32 = jnp.zeros((out_G, 1, 1, 1), dtype=jnp.uint32)
        b2_danger_u32 = jnp.zeros((out_G, 1, 1, 1), dtype=jnp.uint32)
    else:
        s_b1 = _flat_slice_start(slices, "b1_cd1_u8")
        b1_cd1_u8 = lax.bitcast_convert_type(flat_all[:, s_b1 : s_b1 + M * 37], jnp.uint8).reshape(
            out_G, out_M, 4, 37
        )

        s_b2w = _flat_slice_start(slices, "b2_wait_u32")
        b2_wait_u32 = flat_all[:, s_b2w : s_b2w + M * 6].reshape(out_G, out_M, 3, 2)

        s_b2d = _flat_slice_start(slices, "b2_danger_u32")
        b2_danger_u32 = flat_all[:, s_b2d : s_b2d + M * 6].reshape(out_G, out_M, 3, 2)

    s_seat = _flat_slice_start(slices, "actor_seat")
    actor_seat = lax.bitcast_convert_type(flat_all[:, s_seat : s_seat + M], jnp.int32).reshape(
        out_G, out_M
    )

    return PackedRolloutGroup(
        tok_pub_bf16=tok_bf,
        priv_extra_bf16=priv_bf,
        events_u32=events_u32,
        event_lens=event_lens,
        desc_bk=desc_bk,
        legal_counts=legal_counts,
        b1_cd1_u8=b1_cd1_u8,
        b2_wait_u32=b2_wait_u32,
        b2_danger_u32=b2_danger_u32,
        actor_seat=actor_seat,
        tok_ext_bf16=tok_ext_bf,
        cand_feat_bf16=cand_feat_bf,
        tok_tile_u32=tok_tile_u32,
        tok_meta_bf16=tok_meta_bf,
    )
