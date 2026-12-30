"""flat_pub runtime helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_FLAT_W_TOK_U32: int = 39 * 64
_FLAT_W_TOK_TILE_U32: int = 384
_FLAT_W_TOK_META_U32: int = 320
_FLAT_W_EXT_U32: int = 39 * 8
_FLAT_W_CF_U32: int = 32 * 8
_FLAT_W_DB_U32: int = 32 * 4


def _is_packed_pub_slices(sl: Mapping[str, Any]) -> bool:
    """Return True iff `sl` encodes non-empty bit-packed `(tok_tile_u32, tok_meta_u16)` tokens."""
    if "packed_tok_pub" in sl and not bool(sl["packed_tok_pub"]):
        return False
    start_len = _slices_use_start_len(sl)
    if ("tok_tile_u32" in sl) and ("tok_meta_u16" in sl):
        return (
            _slice_span_u32(sl, "tok_tile_u32", start_len=start_len) > 0
            and _slice_span_u32(sl, "tok_meta_u16", start_len=start_len) > 0
        )
    if ("maj_tok_tile_u32" in sl) and ("maj_tok_meta_u16" in sl):
        return (
            _slice_span_u32(sl, "maj_tok_tile_u32", start_len=start_len) > 0
            and _slice_span_u32(sl, "maj_tok_meta_u16", start_len=start_len) > 0
        )
    return False


def _slices_use_start_len(sl: Mapping[str, Any]) -> bool:
    """Return True when slice tuples use `(start_u32, count_u32)` rather than `(start, end)`."""
    for k, v in sl.items():
        if k == "total_words":
            continue
        if isinstance(v, (tuple, list)) and len(v) >= 2:
            a, b_val = int(v[0]), int(v[1])
            if a > 0 and 0 < b_val < a:
                return True
    return False


def _slice_start_u32(sl: Mapping[str, Any], key: str) -> int:
    v = sl[key]
    return int(v[0]) if isinstance(v, (tuple, list)) else int(v)


def _slice_span_u32(sl: Mapping[str, Any], key: str, *, start_len: bool) -> int:
    if key not in sl:
        return 0
    v = sl[key]
    if not isinstance(v, (tuple, list)) or len(v) < 2:
        return 0
    a, b_val = int(v[0]), int(v[1])
    if b_val <= 0:
        return 0
    if start_len:
        return b_val
    return max(0, b_val - a)


def _slice_total_words(sl: Mapping[str, Any]) -> int:
    tw = sl["total_words"]
    return int(tw[1]) if isinstance(tw, (tuple, list)) and len(tw) >= 2 else int(tw)


def _find_slice_key(
    sl: Mapping[str, Any],
    candidates: Sequence[str],
    *,
    min_span: int = 0,
    start_len: bool = False,
) -> str | None:
    for key in candidates:
        if key not in sl:
            continue
        if min_span <= 0 or _slice_span_u32(sl, key, start_len=start_len) >= min_span:
            return key
    return None


def _get_rollout_pub_slices(
    mext: Any,
    bucket: int,
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> Mapping[str, Any] | None:
    """Fetch SoA rollout slice metadata from `sp.flat_pub_slices` or `mext.flat_*_slices`."""
    b = int(bucket)
    wv = int(wire_v)
    if b <= 0:
        return None
    if sp is not None:
        sp_packed = getattr(sp, "packed_tok_pub", None)
        if isinstance(sp_packed, bool) and sp_packed != bool(packed_tok_pub):
            raise ValueError(
                f"SearchPool packed_tok_pub={sp_packed} disagrees with requested "
                f"packed_tok_pub={bool(packed_tok_pub)}"
            )
        sp_wv = getattr(sp, "wire_version", None)
        if isinstance(sp_wv, int) and (not isinstance(sp_wv, bool)) and int(sp_wv) != wv:
            raise ValueError(
                f"SearchPool wire_version={int(sp_wv)} disagrees with requested wire_version={wv}"
            )
    if not packed_tok_pub:
        fn = getattr(mext, "flat_part_slices", None)
        if fn is None:
            return None
        try:
            sl = fn(b, 0, wire_version=wv)
        except TypeError:
            if wv != 6:
                return None
            sl = fn(b, 0)
        return sl if isinstance(sl, Mapping) else None

    if wv not in (6, 8):
        raise ValueError(f"--packed-tok-pub requires --wire-version in (6, 8), got {wv}")

    sp_fn = getattr(sp, "flat_pub_slices", None) if sp is not None else None
    if callable(sp_fn):
        for args, kw in (((b,), {}), ((b,), {"wire_version": wv})):
            try:
                sl_sp = sp_fn(*args, **kw)
            except TypeError:
                continue
            if isinstance(sl_sp, Mapping):
                if not _is_packed_pub_slices(sl_sp):
                    raise ValueError(
                        f"sp.flat_pub_slices({b}) returned unpacked layout while "
                        "packed_tok_pub=True was requested"
                    )
                return sl_sp

    pub_fn = getattr(mext, "flat_pub_slices", None) if mext is not None else None
    if callable(pub_fn):
        pub_calls: tuple[tuple[tuple[Any, ...], dict[str, Any]], ...] = (
            (
                ((b,), {"wire_version": wv, "packed_tok_pub": True}),
                ((b,), {"packed_tok_pub": True}),
                ((b,), {"wire_version": wv}),
                ((b,), {}),
            )
            if wv == 6
            else (
                ((b,), {"wire_version": wv, "packed_tok_pub": True}),
                ((b,), {"wire_version": wv}),
            )
        )
        for args, kw in pub_calls:
            try:
                sl_pub = pub_fn(*args, **kw)
            except TypeError:
                continue
            if isinstance(sl_pub, Mapping) and _is_packed_pub_slices(sl_pub):
                return sl_pub

    part_fn = getattr(mext, "flat_part_slices", None) if mext is not None else None
    if callable(part_fn):
        part_calls: tuple[tuple[tuple[Any, ...], dict[str, Any]], ...] = (
            (
                ((b, 0), {"wire_version": wv, "packed_tok_pub": True}),
                ((b, 0), {"packed_tok_pub": True}),
            )
            if wv == 6
            else (((b, 0), {"wire_version": wv, "packed_tok_pub": True}),)
        )
        for args, kw in part_calls:
            try:
                sl_part = part_fn(*args, **kw)
            except TypeError:
                continue
            if isinstance(sl_part, Mapping) and _is_packed_pub_slices(sl_part):
                return sl_part
    return None


@dataclass(frozen=True)
class FlatPubLayout:
    """SoA `uint32` word offsets for a flat public rollout buffer (unpacked or packed)."""

    bucket: int
    s_tok: int
    s_ext: int
    s_cf: int
    s_ev: int
    s_db: int
    s_meta: int
    w_ev: int
    tot_w: int
    s_tok_tile: int = -1
    s_tok_meta: int = -1
    s_lc: int = -1

    @property
    def is_packed(self) -> bool:
        return self.s_tok_tile >= 0 and self.s_tok_meta >= 0

    @property
    def eff_s_lc(self) -> int:
        return self.s_lc if self.s_lc >= 0 else (self.s_meta + self.bucket)


def resolve_flat_pub_layout(
    mext: Any,
    bucket: int,
    wire_v: int,
    *,
    packed_tok_pub: bool = False,
    sp: Any = None,
) -> FlatPubLayout | None:
    """Resolve SoA `uint32` offsets for `flat_part_slices` or packed `flat_pub_slices`."""
    b = int(bucket)
    wv = int(wire_v)
    if b <= 0:
        return None
    if packed_tok_pub and wv not in (6, 8):
        return None
    sl = _get_rollout_pub_slices(mext, b, wv, packed_tok_pub=packed_tok_pub, sp=sp)
    if sl is None or "total_words" not in sl:
        return None

    start_len = _slices_use_start_len(sl)
    tot_w = _slice_total_words(sl)
    w_ev = 96 if wv == 7 else 72
    is_packed = _is_packed_pub_slices(sl)
    if packed_tok_pub and not is_packed:
        return None

    ev_key = _find_slice_key(sl, ("maj_ev_u32", "events_u32", "ev_u32"))
    db_key = _find_slice_key(sl, ("maj_desc_bk_i8", "desc_bk", "desc_bk_i8"))
    if ev_key is None or db_key is None:
        return None
    s_ev = _slice_start_u32(sl, ev_key)
    s_db = _slice_start_u32(sl, db_key)
    if "event_lens" in sl and "legal_counts" in sl:
        s_meta = _slice_start_u32(sl, "event_lens")
        s_lc = _slice_start_u32(sl, "legal_counts")
    elif "meta_i32" in sl:
        s_meta = _slice_start_u32(sl, "meta_i32")
        s_lc = s_meta + b
    else:
        return None

    if is_packed:
        tt_key = "tok_tile_u32" if "tok_tile_u32" in sl else "maj_tok_tile_u32"
        tm_key = "tok_meta_u16" if "tok_meta_u16" in sl else "maj_tok_meta_u16"
        s_tok = -1
        s_tok_tile = _slice_start_u32(sl, tt_key)
        s_tok_meta = _slice_start_u32(sl, tm_key)
    else:
        tok_key = _find_slice_key(sl, ("maj_tok_u16", "tok_pub"))
        if tok_key is None:
            return None
        s_tok = _slice_start_u32(sl, tok_key)
        s_tok_tile = -1
        s_tok_meta = -1

    ext_key = (
        _find_slice_key(
            sl,
            ("maj_tok_ext_u16", "tok_ext", "tok_ext_u16"),
            min_span=b * _FLAT_W_EXT_U32,
            start_len=start_len,
        )
        if wv in (7, 8)
        else None
    )
    cf_key = (
        _find_slice_key(
            sl,
            ("maj_cand_feat_u16", "cand_feat", "cand_feat_u16"),
            min_span=b * _FLAT_W_CF_U32,
            start_len=start_len,
        )
        if (wv == 7 and not is_packed)
        else None
    )
    s_ext = _slice_start_u32(sl, ext_key) if ext_key is not None else -1
    s_cf = _slice_start_u32(sl, cf_key) if cf_key is not None else -1
    if (wv in (7, 8) and s_ext < 0) or (wv == 7 and (not is_packed) and s_cf < 0):
        return None

    tok_ok = (
        (
            s_tok_tile >= 0
            and s_tok_meta >= 0
            and s_tok_tile + b * _FLAT_W_TOK_TILE_U32 <= tot_w
            and s_tok_meta + b * _FLAT_W_TOK_META_U32 <= tot_w
        )
        if is_packed
        else (s_tok >= 0 and s_tok + b * _FLAT_W_TOK_U32 <= tot_w)
    )
    if (
        (not tok_ok)
        or s_ev + b * w_ev > tot_w
        or s_db + b * _FLAT_W_DB_U32 > tot_w
        or s_meta + b > tot_w
        or s_lc + b > tot_w
        or (s_ext >= 0 and s_ext + b * _FLAT_W_EXT_U32 > tot_w)
        or (s_cf >= 0 and s_cf + b * _FLAT_W_CF_U32 > tot_w)
    ):
        return None
    return FlatPubLayout(
        bucket=b,
        s_tok=s_tok,
        s_ext=s_ext,
        s_cf=s_cf,
        s_ev=s_ev,
        s_db=s_db,
        s_meta=s_meta,
        w_ev=w_ev,
        tot_w=tot_w,
        s_tok_tile=s_tok_tile,
        s_tok_meta=s_tok_meta,
        s_lc=s_lc,
    )


def pack_coalesced_flat_pub_u32(
    items: Sequence[tuple[np.ndarray, FlatPubLayout, int]],
    dst: FlatPubLayout,
) -> np.ndarray:
    """Pack active rows from multiple SoA `flat_u32` slot buffers into one bucketed buffer."""
    out = np.zeros((dst.tot_w,), dtype=np.uint32)
    b_d = dst.bucket
    w_ev = dst.w_ev
    dst_s_lc = dst.eff_s_lc
    off = 0
    for flat_s, ls, n_r in items:
        if n_r <= 0:
            continue
        if n_r > ls.bucket:
            raise ValueError(f"Source rows ({n_r}) exceed source bucket ({ls.bucket})")
        if (
            ls.w_ev != w_ev
            or ls.is_packed != dst.is_packed
            or (ls.s_ext >= 0) != (dst.s_ext >= 0)
            or (ls.s_cf >= 0) != (dst.s_cf >= 0)
        ):
            raise ValueError(f"Incompatible FlatPubLayout between src={ls} and dst={dst}")
        if off + n_r > b_d:
            raise ValueError(f"Coalesced rows ({off + n_r}) exceed destination bucket ({b_d})")
        if dst.is_packed:
            out[
                dst.s_tok_tile + off * _FLAT_W_TOK_TILE_U32 : dst.s_tok_tile
                + (off + n_r) * _FLAT_W_TOK_TILE_U32
            ] = flat_s[ls.s_tok_tile : ls.s_tok_tile + n_r * _FLAT_W_TOK_TILE_U32]
            out[
                dst.s_tok_meta + off * _FLAT_W_TOK_META_U32 : dst.s_tok_meta
                + (off + n_r) * _FLAT_W_TOK_META_U32
            ] = flat_s[ls.s_tok_meta : ls.s_tok_meta + n_r * _FLAT_W_TOK_META_U32]
        else:
            out[dst.s_tok + off * _FLAT_W_TOK_U32 : dst.s_tok + (off + n_r) * _FLAT_W_TOK_U32] = (
                flat_s[ls.s_tok : ls.s_tok + n_r * _FLAT_W_TOK_U32]
            )
        if dst.s_ext >= 0 and ls.s_ext >= 0:
            out[dst.s_ext + off * _FLAT_W_EXT_U32 : dst.s_ext + (off + n_r) * _FLAT_W_EXT_U32] = (
                flat_s[ls.s_ext : ls.s_ext + n_r * _FLAT_W_EXT_U32]
            )
        if dst.s_cf >= 0 and ls.s_cf >= 0:
            out[dst.s_cf + off * _FLAT_W_CF_U32 : dst.s_cf + (off + n_r) * _FLAT_W_CF_U32] = flat_s[
                ls.s_cf : ls.s_cf + n_r * _FLAT_W_CF_U32
            ]
        out[dst.s_ev + off * w_ev : dst.s_ev + (off + n_r) * w_ev] = flat_s[
            ls.s_ev : ls.s_ev + n_r * w_ev
        ]
        out[dst.s_db + off * _FLAT_W_DB_U32 : dst.s_db + (off + n_r) * _FLAT_W_DB_U32] = flat_s[
            ls.s_db : ls.s_db + n_r * _FLAT_W_DB_U32
        ]
        ls_s_lc = ls.eff_s_lc
        out[dst.s_meta + off : dst.s_meta + off + n_r] = flat_s[ls.s_meta : ls.s_meta + n_r]
        out[dst_s_lc + off : dst_s_lc + off + n_r] = flat_s[ls_s_lc : ls_s_lc + n_r]
        off += n_r
    if off < b_d:
        out[dst_s_lc + off : dst_s_lc + b_d] = np.uint32(1)
    return out
