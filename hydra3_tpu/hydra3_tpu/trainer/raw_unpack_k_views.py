"""Raw-K slot view construction and slice bounds helpers."""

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
    _flat_slice_span,
    _flat_slice_start,
    _try_import_mext,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS as _TOK_META_ROWS,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS,
)
from .packets import PackedRolloutGroup
from .raw_views import _is_packed_raw_slices


def _build_raw_k_slot_views(
    raw_u32: np.ndarray,
    slices: dict[str, Any],
    K: int,
    Bc: int,
    *,
    wire_version: int = 6,
    skip_belief_targets: bool = False,
) -> tuple[np.ndarray, ...]:
    """Pre-slice contiguous `(K, Bc, ...)` views into a C++ `raw_k` 1D uint32 slab (10 v6 / 12 v7)."""
    M = int(K) * int(Bc)
    max_ev = _flat_slice_max_events(slices, wire_version)
    is_packed = _is_packed_raw_slices(slices)
    s_priv = _flat_slice_start(slices, "priv_extra_u16")
    s_ev = _flat_slice_start(slices, "events_u32")
    s_el = _flat_slice_start(slices, "event_lens")
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key)
    s_lc = _flat_slice_start(slices, "legal_counts")
    s_seat = _flat_slice_start(slices, "actor_seat")
    if skip_belief_targets:
        b1_view = np.empty((0,), dtype=np.uint8)
        b2w_view = np.empty((0,), dtype=np.uint32)
        b2d_view = np.empty((0,), dtype=np.uint32)
    else:
        s_b1 = _flat_slice_start(slices, "b1_cd1_u8")
        s_b2w = _flat_slice_start(slices, "b2_wait_u32")
        s_b2d = _flat_slice_start(slices, "b2_danger_u32")
        b1_view = raw_u32[s_b1 : s_b1 + M * 37].view(np.uint8).reshape(K, Bc, 4, 37)
        b2w_view = raw_u32[s_b2w : s_b2w + M * 6].reshape(K, Bc, 6)
        b2d_view = raw_u32[s_b2d : s_b2d + M * 6].reshape(K, Bc, 6)
    if is_packed:
        s_meta = _flat_slice_start(slices, "tok_meta_u16")
        s_tile = _flat_slice_start(slices, "tok_tile_u32")
        tok_view: np.ndarray = (
            raw_u32[s_meta : s_meta + (M * _TOK_META_ROWS * 128) // 2]
            .view(np.uint16)
            .reshape(K, Bc, _TOK_META_ROWS, 128)
        )
        tile_view_opt: tuple[np.ndarray, ...] = (
            raw_u32[s_tile : s_tile + M * _TOK_TILE_U32_COLS].reshape(K, Bc, _TOK_TILE_U32_COLS),
        )
    else:
        s_tok = _flat_slice_start(slices, "tok_pub_pad128_u16")
        tok_view = (
            raw_u32[s_tok : s_tok + (M * 39 * 128) // 2].view(np.uint16).reshape(K, Bc, 39, 128)
        )
        tile_view_opt = ()
    base: tuple[np.ndarray, ...] = (
        tok_view,
        raw_u32[s_priv : s_priv + (M * 39 * PRIV_EXTRA_COLS) // 2]
        .view(np.uint16)
        .reshape(K, Bc, 39, PRIV_EXTRA_COLS),
        raw_u32[s_ev : s_ev + M * max_ev].reshape(K, Bc, max_ev),
        raw_u32[s_el : s_el + M].view(np.int32).reshape(K, Bc),
        raw_u32[s_dbk : s_dbk + (M * 32 * 16) // 4].view(np.int8).reshape(K, Bc, 32, 16),
        raw_u32[s_lc : s_lc + M].view(np.int32).reshape(K, Bc),
        b1_view,
        b2w_view,
        b2d_view,
        raw_u32[s_seat : s_seat + M].view(np.int32).reshape(K, Bc),
    ) + tile_view_opt
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    if has_ext:
        base = base + (
            raw_u32[s_ext : s_ext + n_ext_bf // 2]
            .view(np.uint16)
            .reshape(K, Bc, 39, TOK_EXT_COLS_V73),
        )
    if has_cf:
        base = base + (
            raw_u32[s_cf : s_cf + n_cf_bf // 2]
            .view(np.uint16)
            .reshape(K, Bc, 32, CAND_FEAT_COLS_V73),
        )
    return base


def _get_flat_raw_k_slices_fn(pool: Any = None) -> Any | None:
    mext = _try_import_mext()
    if mext is not None and hasattr(mext, "flat_raw_k_slices"):
        return mext.flat_raw_k_slices
    if pool is not None and hasattr(pool, "flat_raw_k_slices"):
        return pool.flat_raw_k_slices
    return None


def _flat_raw_k_v73_bf16_bounds(
    slices: dict[str, Any], B_micro: int
) -> tuple[bool, int, int, bool, int, int]:
    """Return `(has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf)` for optional v7.3/v8 prefix slabs."""
    M = int(B_micro)
    n_ext_words = (M * 39 * TOK_EXT_COLS_V73) // 2
    n_cf_words = (M * 32 * CAND_FEAT_COLS_V73) // 2
    has_ext = (n_ext_words > 0) and (_flat_slice_span(slices, "tok_ext_u16") >= n_ext_words)
    has_cf = (n_cf_words > 0) and (_flat_slice_span(slices, "cand_feat_u16") >= n_cf_words)
    s_ext = _flat_slice_start(slices, "tok_ext_u16") if has_ext else 0
    s_cf = _flat_slice_start(slices, "cand_feat_u16") if has_cf else 0
    return (
        has_ext,
        s_ext,
        n_ext_words * 2 if has_ext else 0,
        has_cf,
        s_cf,
        n_cf_words * 2 if has_cf else 0,
    )


def _flat_raw_k_split_bounds(
    slices: dict[str, Any], B_micro: int
) -> tuple[bool, int, int, int, int, int]:
    """Compute zero-copy host split bounds `(can_split, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail)`.

    Splits `raw_k` flat buffer into contiguous 1D `bfloat16` token/priv/(v7.3 ext+cand_feat) prefix
    (`[0 : s_tail * 2]`) and small `uint32` metadata tail (`[s_tail : total_words]`), eliminating
    width-changing `u32 -> u16` SparseCore format calls and `broadcast.12/18` stalls on TPU v6e!
    When `slices` uses packed `tok_pub` (`"packed_tok_pub": True` / `"tok_meta_u16"` + `"tok_tile_u32"`),
    `s_tok` / `n_tok_bf` describe the `[B, 5, 128]` BF16 `tok_meta_u16` prefix (`7.8x` smaller!) and
    `tok_tile_u32` lives at the start of the `uint32` tail (`>= s_tail`).
    """
    M = int(B_micro)
    is_packed = _is_packed_raw_slices(slices)
    s_priv = _flat_slice_start(slices, "priv_extra_u16")
    n_priv_words = (M * 39 * PRIV_EXTRA_COLS) // 2
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    if is_packed:
        s_tok = _flat_slice_start(slices, "tok_meta_u16")
        n_tok_words = (M * _TOK_META_ROWS * 128) // 2
        tail_keys: tuple[str, ...] = (
            "tok_tile_u32",
            "events_u32",
            "event_lens",
            dbk_key,
            "legal_counts",
            "b1_cd1_u8",
            "b2_wait_u32",
            "b2_danger_u32",
            "actor_seat",
        )
        s_tail = min(_flat_slice_start(slices, k) for k in tail_keys)
        s_tile = _flat_slice_start(slices, "tok_tile_u32")
        tile_span = _flat_slice_span(slices, "tok_tile_u32")
        meta_span = _flat_slice_span(slices, "tok_meta_u16")
        can_split = (
            s_tok >= 0
            and meta_span >= n_tok_words
            and (s_tok + n_tok_words) <= s_tail
            and s_priv >= 0
            and (s_priv + n_priv_words) <= s_tail
            and s_tile >= s_tail
            and tile_span >= (M * _TOK_TILE_U32_COLS)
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
        is_pad128 = tok_key == "tok_pub_pad128_u16" or tok_span >= n_tok_128
        n_tok_words = n_tok_128 if is_pad128 else n_tok_pub
        tail_keys = (
            "events_u32",
            "event_lens",
            dbk_key,
            "legal_counts",
            "b1_cd1_u8",
            "b2_wait_u32",
            "b2_danger_u32",
            "actor_seat",
        )
        s_tail = min(_flat_slice_start(slices, k) for k in tail_keys)
        can_split = (
            s_tok >= 0
            and (s_tok + n_tok_words) <= s_tail
            and s_priv >= 0
            and (s_priv + n_priv_words) <= s_tail
        )
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    if has_ext:
        can_split = can_split and s_ext >= 0 and (s_ext + n_ext_bf // 2) <= s_tail
    if has_cf:
        can_split = can_split and s_cf >= 0 and (s_cf + n_cf_bf // 2) <= s_tail
    return can_split, s_tok, n_tok_words * 2, s_priv, n_priv_words * 2, s_tail


def _unpack_desc_bk_from_u32_flat(
    d_u32: jax.Array,
    out_g: int,
    out_m: int,
) -> jax.Array:
    """Zero-bloat little-endian u32 -> `[out_g, out_m, 32, 16]` i8 unpack matching `{1,3,2,0}` layout."""
    w = jnp.swapaxes(d_u32.reshape(out_g, out_m, 128), 1, 2).reshape(out_g, 32, 4, out_m)
    shifts = jnp.array([0, 8, 16, 24], dtype=jnp.uint32)[None, None, None, :, None]
    b_u8 = ((w[:, :, :, None, :] >> shifts) & jnp.uint32(0xFF)).astype(jnp.uint8)
    b_i8 = lax.bitcast_convert_type(b_u8, jnp.int8).reshape(out_g, 32, 16, out_m)
    return jnp.transpose(b_i8, (0, 3, 1, 2))


def _unpack_bf16_col16_steps(
    bf16_steps: tuple[jax.Array, ...],
    start: int,
    span: int,
    out_g: int,
    out_m: int,
    dim_mid: int,
    dim_last: int,
) -> jax.Array:
    """Zero-bloat 16-col BF16 unpack `[out_g, out_m, dim_mid, dim_last]` matching `{1,3,2,0}` layout."""
    flat = jnp.stack([g[start : start + span] for g in bf16_steps], axis=0)
    x_gcm = jnp.swapaxes(flat.reshape(out_g, out_m, dim_mid * dim_last), 1, 2)
    return jnp.transpose(x_gcm.reshape(out_g, dim_mid, dim_last, out_m), (0, 3, 1, 2))


def _unpack_flat_raw_k_split_bf16(
    flat_bf16_groups: tuple[jax.Array, ...],  # G * [2 * s_tail] bf16
    flat_tail_groups: tuple[jax.Array, ...],  # G * [total_words - s_tail] u32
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
    """Zero-width-bitcast unpack of split 1D `bf16` token prefix + 1D `u32` metadata tail."""
    G = int(n_grp_total)
    M = int(B_micro)
    out_G = G if out_groups is None else int(out_groups)
    out_M = M if out_b_micro is None else int(out_b_micro)
    assert G * M == out_G * out_M, f"raw_k unpack row mismatch: {G} * {M} != {out_G} * {out_M}"
    max_ev = _flat_slice_max_events(slices, wire_version)
    is_packed = _is_packed_raw_slices(slices)
    _, s_tok, n_tok_bf, s_priv, n_priv_bf, s_tail = _flat_raw_k_split_bounds(slices, M)
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, M)
    s_tok_bf = s_tok * 2
    s_priv_bf = s_priv * 2
    is_pad128 = (not is_packed) and (n_tok_bf == (M * 39 * 128))

    tok_bf: jax.Array | None
    tok_meta_bf: jax.Array | None = None
    if is_packed:
        tok_bf = None
        tok_meta_bf = jnp.stack(
            [
                g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, _TOK_META_ROWS, 128)
                for g in flat_bf16_groups
            ],
            axis=0,
        ).reshape(out_G, out_M, _TOK_META_ROWS, 128)
    elif is_pad128:
        tok_bf = jnp.stack(
            [
                g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, 128)[:, :, :PUBLIC_WIRE_WIDTH]
                for g in flat_bf16_groups
            ],
            axis=0,
        ).reshape(out_G, out_M, 39, PUBLIC_WIRE_WIDTH)
    else:
        tok_bf = jnp.stack(
            [
                g[s_tok_bf : s_tok_bf + n_tok_bf].reshape(M, 39, PUBLIC_WIRE_WIDTH)
                for g in flat_bf16_groups
            ],
            axis=0,
        ).reshape(out_G, out_M, 39, PUBLIC_WIRE_WIDTH)
    priv_bf: jax.Array | None = (
        None
        if skip_priv_extra
        else _unpack_bf16_col16_steps(
            flat_bf16_groups, s_priv_bf, n_priv_bf, out_G, out_M, 39, PRIV_EXTRA_COLS
        )
    )
    tok_ext_bf: jax.Array | None = (
        _unpack_bf16_col16_steps(
            flat_bf16_groups, s_ext * 2, n_ext_bf, out_G, out_M, 39, TOK_EXT_COLS_V73
        )
        if has_ext
        else None
    )
    cand_feat_bf: jax.Array | None = (
        _unpack_bf16_col16_steps(
            flat_bf16_groups, s_cf * 2, n_cf_bf, out_G, out_M, 32, CAND_FEAT_COLS_V73
        )
        if has_cf
        else None
    )

    tail_all = jnp.stack(flat_tail_groups, axis=0)
    tok_tile_u32: jax.Array | None = None
    if is_packed:
        s_tile = _flat_slice_start(slices, "tok_tile_u32") - s_tail
        tok_tile_u32 = tail_all[:, s_tile : s_tile + M * _TOK_TILE_U32_COLS].reshape(
            out_G, out_M, _TOK_TILE_U32_COLS
        )
    s_ev = _flat_slice_start(slices, "events_u32") - s_tail
    events_u32 = tail_all[:, s_ev : s_ev + M * max_ev].reshape(out_G, out_M, max_ev)

    s_el = _flat_slice_start(slices, "event_lens") - s_tail
    event_lens = lax.bitcast_convert_type(tail_all[:, s_el : s_el + M], jnp.int32).reshape(
        out_G, out_M
    )

    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key) - s_tail
    desc_bk = _unpack_desc_bk_from_u32_flat(
        tail_all[:, s_dbk : s_dbk + (M * 32 * 16) // 4], out_G, out_M
    )

    s_lc = _flat_slice_start(slices, "legal_counts") - s_tail
    legal_counts = lax.bitcast_convert_type(tail_all[:, s_lc : s_lc + M], jnp.int32).reshape(
        out_G, out_M
    )

    if skip_belief_targets:
        b1_cd1_u8 = jnp.zeros((out_G, 1, 1, 1), dtype=jnp.uint8)
        b2_wait_u32 = jnp.zeros((out_G, 1, 1, 1), dtype=jnp.uint32)
        b2_danger_u32 = jnp.zeros((out_G, 1, 1, 1), dtype=jnp.uint32)
    else:
        s_b1 = _flat_slice_start(slices, "b1_cd1_u8") - s_tail
        b1_cd1_u8 = lax.bitcast_convert_type(tail_all[:, s_b1 : s_b1 + M * 37], jnp.uint8).reshape(
            out_G, out_M, 4, 37
        )

        s_b2w = _flat_slice_start(slices, "b2_wait_u32") - s_tail
        b2_wait_u32 = tail_all[:, s_b2w : s_b2w + M * 6].reshape(out_G, out_M, 3, 2)

        s_b2d = _flat_slice_start(slices, "b2_danger_u32") - s_tail
        b2_danger_u32 = tail_all[:, s_b2d : s_b2d + M * 6].reshape(out_G, out_M, 3, 2)

    s_seat = _flat_slice_start(slices, "actor_seat") - s_tail
    actor_seat = lax.bitcast_convert_type(tail_all[:, s_seat : s_seat + M], jnp.int32).reshape(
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
