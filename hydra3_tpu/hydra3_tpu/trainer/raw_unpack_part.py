"""Flat partition rollout unpacking helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from ..config import (
    CAND_FEAT_COLS_V73,
    TOK_EXT_COLS_V73,
)
from ..eval_tpu import (
    _flat_slice_max_events,
    _flat_slice_span,
    _flat_slice_start,
    _flat_total_words,
    _try_import_mext,
)


def _get_flat_part4_slices_fn(pool: Any = None) -> Any | None:
    mext = _try_import_mext()
    if mext is not None and hasattr(mext, "flat_part4_slices"):
        return mext.flat_part4_slices
    if pool is not None and hasattr(pool, "flat_part4_slices"):
        return pool.flat_part4_slices
    return None


def _flat4_total_words(slices: dict[str, Any]) -> int:
    if "total_u32" in slices:
        tw = slices["total_u32"]
        return int(tw[1]) if isinstance(tw, (tuple, list)) and len(tw) >= 2 else int(tw)
    return _flat_total_words(slices)


def _unpack_flat_part4_u32(
    flat_u32: jax.Array,
    b_h: int,
    b_o0: int,
    b_o1: int,
    b_o2: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
]:
    """Unpack ONE flat 1D `uint32` (`flat_part4_slices`) into 4 bucket tuples `(tok, ev, el, desc, lc)`."""
    bs = (int(b_h), int(b_o0), int(b_o1), int(b_o2))
    prefixes = ("h", "o0", "o1", "o2")
    max_ev = _flat_slice_max_events(slices, wire_version)
    s_meta = _flat_slice_start(slices, "meta")
    n_meta = 2 * sum(bs)
    meta = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + n_meta], jnp.int32)
    out_buckets: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] = []
    moff = 0
    for b_k, pfx in zip(bs, prefixes):
        s_t = _flat_slice_start(slices, f"{pfx}_tok")
        tok_k = lax.bitcast_convert_type(
            flat_u32[s_t : s_t + (b_k * 39 * 128) // 2], jnp.uint16
        ).reshape(b_k, 39, 128)
        s_e = _flat_slice_start(slices, f"{pfx}_ev")
        ev_k = flat_u32[s_e : s_e + b_k * max_ev].reshape(b_k, max_ev)
        s_d = _flat_slice_start(slices, f"{pfx}_desc")
        desc_k = lax.bitcast_convert_type(
            flat_u32[s_d : s_d + (b_k * 32 * 16) // 4], jnp.int8
        ).reshape(b_k, 32, 16)
        el_k = meta[moff : moff + b_k]
        lc_k = meta[moff + b_k : moff + 2 * b_k]
        moff += 2 * b_k
        out_buckets.append((tok_k, ev_k, el_k, desc_k, lc_k))
    return out_buckets[0], out_buckets[1], out_buckets[2], out_buckets[3]


def _unpack_flat_part4_v73_u32(
    flat_u32: jax.Array,
    b_h: int,
    b_o0: int,
    b_o1: int,
    b_o2: int,
    slices: dict[str, Any],
) -> tuple[
    tuple[jax.Array | None, jax.Array | None],
    tuple[jax.Array | None, jax.Array | None],
    tuple[jax.Array | None, jax.Array | None],
    tuple[jax.Array | None, jax.Array | None],
]:
    """Unpack optional v7.3 `(tok_ext_k, cand_feat_k)` pairs for all 4 buckets of `flat_part4`."""
    bs = (int(b_h), int(b_o0), int(b_o1), int(b_o2))
    prefixes = ("h", "o0", "o1", "o2")
    out: list[tuple[jax.Array | None, jax.Array | None]] = []
    for b_k, pfx in zip(bs, prefixes):
        ext_key = f"{pfx}_tok_ext" if f"{pfx}_tok_ext" in slices else f"{pfx}_tok_ext_u16"
        cf_key = f"{pfx}_cand_feat" if f"{pfx}_cand_feat" in slices else f"{pfx}_cand_feat_u16"
        n_ext = (b_k * 39 * TOK_EXT_COLS_V73) // 2
        n_cf = (b_k * 32 * CAND_FEAT_COLS_V73) // 2
        ext_k: jax.Array | None = None
        if b_k > 0 and _flat_slice_span(slices, ext_key) >= n_ext:
            s_ext = _flat_slice_start(slices, ext_key)
            ext_k = lax.bitcast_convert_type(flat_u32[s_ext : s_ext + n_ext], jnp.uint16).reshape(
                b_k, 39, TOK_EXT_COLS_V73
            )
        cf_k: jax.Array | None = None
        if b_k > 0 and _flat_slice_span(slices, cf_key) >= n_cf:
            s_cf = _flat_slice_start(slices, cf_key)
            cf_k = lax.bitcast_convert_type(flat_u32[s_cf : s_cf + n_cf], jnp.uint16).reshape(
                b_k, 32, CAND_FEAT_COLS_V73
            )
        out.append((ext_k, cf_k))
    return out[0], out[1], out[2], out[3]


def _flat_part_split_bounds(slices: dict[str, Any], b_maj: int, b_min: int) -> tuple[bool, int]:
    """Return `(can_split, s_tail_u32)` for 2-bucket `flat_part` split-BF16 zero-bitcast H2D."""
    BM = int(b_maj)
    BN = int(b_min)
    req_tail = ("maj_ev_u32", "min_ev_u32", "maj_desc_bk_i8", "min_desc_bk_i8", "meta_i32")
    if any(k not in slices for k in ("maj_tok_u16", "min_tok_u16") + req_tail):
        return False, 0
    s_tail = _flat_slice_start(slices, "maj_ev_u32")
    if s_tail <= 0 or any(_flat_slice_start(slices, k) < s_tail for k in req_tail):
        return False, 0
    s_mt = _flat_slice_start(slices, "maj_tok_u16")
    s_nt = _flat_slice_start(slices, "min_tok_u16")
    n_mt = (BM * 39 * 128) // 2
    n_nt = (BN * 39 * 128) // 2
    ok = (s_mt >= 0) and (s_mt + n_mt <= s_tail) and (s_nt >= 0) and (s_nt + n_nt <= s_tail)
    for k, n_w in (
        ("maj_tok_ext_u16", (BM * 39 * TOK_EXT_COLS_V73) // 2),
        ("min_tok_ext_u16", (BN * 39 * TOK_EXT_COLS_V73) // 2),
        ("maj_cand_feat_u16", (BM * 32 * CAND_FEAT_COLS_V73) // 2),
        ("min_cand_feat_u16", (BN * 32 * CAND_FEAT_COLS_V73) // 2),
    ):
        if k in slices and n_w > 0 and _flat_slice_span(slices, k) >= n_w:
            s_k = _flat_slice_start(slices, k)
            ok = ok and (s_k >= 0) and (s_k + n_w <= s_tail)
    return ok, (s_tail if ok else 0)


def _flat_part4_split_bounds(
    slices: dict[str, Any], b_h: int, b_o0: int, b_o1: int, b_o2: int
) -> tuple[bool, int]:
    """Return `(can_split, s_tail_u32)` for 4-bucket `flat_part4` split-BF16 zero-bitcast H2D."""
    bs = (int(b_h), int(b_o0), int(b_o1), int(b_o2))
    prefixes = ("h", "o0", "o1", "o2")
    req_tail = (
        "h_ev",
        "o0_ev",
        "o1_ev",
        "o2_ev",
        "h_desc",
        "o0_desc",
        "o1_desc",
        "o2_desc",
        "meta",
    )
    if any(k not in slices for k in ("h_tok", "o0_tok", "o1_tok", "o2_tok") + req_tail):
        return False, 0
    s_tail = _flat_slice_start(slices, "h_ev")
    if s_tail <= 0 or any(_flat_slice_start(slices, k) < s_tail for k in req_tail):
        return False, 0
    ok = True
    for b_k, pfx in zip(bs, prefixes):
        s_t = _flat_slice_start(slices, f"{pfx}_tok")
        n_t = (b_k * 39 * 128) // 2
        ok = ok and (s_t >= 0) and (s_t + n_t <= s_tail)
        ext_key = f"{pfx}_tok_ext" if f"{pfx}_tok_ext" in slices else f"{pfx}_tok_ext_u16"
        n_ext = (b_k * 39 * TOK_EXT_COLS_V73) // 2
        if b_k > 0 and _flat_slice_span(slices, ext_key) >= n_ext:
            s_ext = _flat_slice_start(slices, ext_key)
            ok = ok and (s_ext >= 0) and (s_ext + n_ext <= s_tail)
        cf_key = f"{pfx}_cand_feat" if f"{pfx}_cand_feat" in slices else f"{pfx}_cand_feat_u16"
        n_cf = (b_k * 32 * CAND_FEAT_COLS_V73) // 2
        if b_k > 0 and _flat_slice_span(slices, cf_key) >= n_cf:
            s_cf = _flat_slice_start(slices, cf_key)
            ok = ok and (s_cf >= 0) and (s_cf + n_cf <= s_tail)
    return ok, (s_tail if ok else 0)


def _unpack_flat_part_split_bf16(
    flat_bf16: jax.Array,
    flat_tail: jax.Array,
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
    """Zero-width-bitcast unpack of split `(bf16_prefix, u32_tail)` 2-bucket `flat_part`."""
    BM = int(b_maj)
    BN = int(b_min)
    max_ev = _flat_slice_max_events(slices, wire_version)
    s_tail = _flat_slice_start(slices, "maj_ev_u32")

    s_mt_bf = _flat_slice_start(slices, "maj_tok_u16") * 2
    maj_tok = flat_bf16[s_mt_bf : s_mt_bf + BM * 39 * 128].reshape(BM, 39, 128)

    s_nt_bf = _flat_slice_start(slices, "min_tok_u16") * 2
    min_tok = flat_bf16[s_nt_bf : s_nt_bf + BN * 39 * 128].reshape(BN, 39, 128)

    s_me = _flat_slice_start(slices, "maj_ev_u32") - s_tail
    maj_ev = flat_tail[s_me : s_me + BM * max_ev].reshape(BM, max_ev)

    s_ne = _flat_slice_start(slices, "min_ev_u32") - s_tail
    min_ev = flat_tail[s_ne : s_ne + BN * max_ev].reshape(BN, max_ev)

    s_md = _flat_slice_start(slices, "maj_desc_bk_i8") - s_tail
    maj_desc = lax.bitcast_convert_type(
        flat_tail[s_md : s_md + (BM * 32 * 16) // 4], jnp.int8
    ).reshape(BM, 32, 16)

    s_nd = _flat_slice_start(slices, "min_desc_bk_i8") - s_tail
    min_desc = lax.bitcast_convert_type(
        flat_tail[s_nd : s_nd + (BN * 32 * 16) // 4], jnp.int8
    ).reshape(BN, 32, 16)

    s_meta = _flat_slice_start(slices, "meta_i32") - s_tail
    n_meta = 2 * BM + 2 * BN
    meta = lax.bitcast_convert_type(flat_tail[s_meta : s_meta + n_meta], jnp.int32)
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


def _unpack_flat_part_v73_split_bf16(
    flat_bf16: jax.Array,
    b_maj: int,
    b_min: int,
    slices: dict[str, Any],
) -> tuple[jax.Array | None, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Zero-bitcast v7.3/v8 `(maj_ext, min_ext, maj_cf, min_cf)` from split-BF16 `flat_part`."""
    BM = int(b_maj)
    BN = int(b_min)
    n_m_ext_w = (BM * 39 * TOK_EXT_COLS_V73) // 2
    n_n_ext_w = (BN * 39 * TOK_EXT_COLS_V73) // 2
    n_m_cf_w = (BM * 32 * CAND_FEAT_COLS_V73) // 2
    n_n_cf_w = (BN * 32 * CAND_FEAT_COLS_V73) // 2

    maj_ext: jax.Array | None = None
    if BM > 0 and _flat_slice_span(slices, "maj_tok_ext_u16") >= n_m_ext_w:
        s = _flat_slice_start(slices, "maj_tok_ext_u16") * 2
        maj_ext = flat_bf16[s : s + BM * 39 * TOK_EXT_COLS_V73].reshape(BM, 39, TOK_EXT_COLS_V73)
    min_ext: jax.Array | None = None
    if BN > 0 and _flat_slice_span(slices, "min_tok_ext_u16") >= n_n_ext_w:
        s = _flat_slice_start(slices, "min_tok_ext_u16") * 2
        min_ext = flat_bf16[s : s + BN * 39 * TOK_EXT_COLS_V73].reshape(BN, 39, TOK_EXT_COLS_V73)
    maj_cf: jax.Array | None = None
    if BM > 0 and _flat_slice_span(slices, "maj_cand_feat_u16") >= n_m_cf_w:
        s = _flat_slice_start(slices, "maj_cand_feat_u16") * 2
        maj_cf = flat_bf16[s : s + BM * 32 * CAND_FEAT_COLS_V73].reshape(BM, 32, CAND_FEAT_COLS_V73)
    min_cf: jax.Array | None = None
    if BN > 0 and _flat_slice_span(slices, "min_cand_feat_u16") >= n_n_cf_w:
        s = _flat_slice_start(slices, "min_cand_feat_u16") * 2
        min_cf = flat_bf16[s : s + BN * 32 * CAND_FEAT_COLS_V73].reshape(BN, 32, CAND_FEAT_COLS_V73)
    return maj_ext, min_ext, maj_cf, min_cf
