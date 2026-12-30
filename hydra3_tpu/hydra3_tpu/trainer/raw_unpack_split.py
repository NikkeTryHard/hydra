"""Split raw/actor rollout unpacking and D2H helpers."""

from __future__ import annotations

import contextlib
import gc
import math
from collections import deque
from collections.abc import Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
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
    unpack_flat_part_v73_u32,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_META_ROWS as _TOK_META_ROWS,
)
from ..kernels.stem_pack_3g_packed_vmem import (
    TOK_TILE_U32_COLS as _TOK_TILE_U32_COLS,
)
from .raw_unpack_k_views import _flat_raw_k_split_bounds, _flat_raw_k_v73_bf16_bounds
from .raw_views import _is_packed_raw_slices


def _unpack_flat_part4_split_bf16(
    flat_bf16: jax.Array,
    flat_tail: jax.Array,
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
    """Zero-width-bitcast unpack of split `(bf16_prefix, u32_tail)` 4-bucket `flat_part4`."""
    bs = (int(b_h), int(b_o0), int(b_o1), int(b_o2))
    prefixes = ("h", "o0", "o1", "o2")
    max_ev = _flat_slice_max_events(slices, wire_version)
    s_tail = _flat_slice_start(slices, "h_ev")
    s_meta = _flat_slice_start(slices, "meta") - s_tail
    n_meta = 2 * sum(bs)
    meta = lax.bitcast_convert_type(flat_tail[s_meta : s_meta + n_meta], jnp.int32)
    out_buckets: list[tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] = []
    moff = 0
    for b_k, pfx in zip(bs, prefixes):
        s_t_bf = _flat_slice_start(slices, f"{pfx}_tok") * 2
        tok_k = flat_bf16[s_t_bf : s_t_bf + b_k * 39 * 128].reshape(b_k, 39, 128)
        s_e = _flat_slice_start(slices, f"{pfx}_ev") - s_tail
        ev_k = flat_tail[s_e : s_e + b_k * max_ev].reshape(b_k, max_ev)
        s_d = _flat_slice_start(slices, f"{pfx}_desc") - s_tail
        desc_k = lax.bitcast_convert_type(
            flat_tail[s_d : s_d + (b_k * 32 * 16) // 4], jnp.int8
        ).reshape(b_k, 32, 16)
        el_k = meta[moff : moff + b_k]
        lc_k = meta[moff + b_k : moff + 2 * b_k]
        moff += 2 * b_k
        out_buckets.append((tok_k, ev_k, el_k, desc_k, lc_k))
    return out_buckets[0], out_buckets[1], out_buckets[2], out_buckets[3]


def _unpack_flat_part4_v73_split_bf16(
    flat_bf16: jax.Array,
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
    """Zero-bitcast v7.3/v8 `(tok_ext_k, cand_feat_k)` pairs from split-BF16 `flat_part4`."""
    bs = (int(b_h), int(b_o0), int(b_o1), int(b_o2))
    prefixes = ("h", "o0", "o1", "o2")
    out: list[tuple[jax.Array | None, jax.Array | None]] = []
    for b_k, pfx in zip(bs, prefixes):
        ext_key = f"{pfx}_tok_ext" if f"{pfx}_tok_ext" in slices else f"{pfx}_tok_ext_u16"
        cf_key = f"{pfx}_cand_feat" if f"{pfx}_cand_feat" in slices else f"{pfx}_cand_feat_u16"
        n_ext_w = (b_k * 39 * TOK_EXT_COLS_V73) // 2
        n_cf_w = (b_k * 32 * CAND_FEAT_COLS_V73) // 2
        ext_k: jax.Array | None = None
        if b_k > 0 and _flat_slice_span(slices, ext_key) >= n_ext_w:
            s_ext = _flat_slice_start(slices, ext_key) * 2
            ext_k = flat_bf16[s_ext : s_ext + b_k * 39 * TOK_EXT_COLS_V73].reshape(
                b_k, 39, TOK_EXT_COLS_V73
            )
        cf_k: jax.Array | None = None
        if b_k > 0 and _flat_slice_span(slices, cf_key) >= n_cf_w:
            s_cf = _flat_slice_start(slices, cf_key) * 2
            cf_k = flat_bf16[s_cf : s_cf + b_k * 32 * CAND_FEAT_COLS_V73].reshape(
                b_k, 32, CAND_FEAT_COLS_V73
            )
        out.append((ext_k, cf_k))
    return out[0], out[1], out[2], out[3]


def _decode_win_mask4(arr: Any, seat_bit_shifts: np.ndarray | None) -> np.ndarray:
    """Decode `[Bc, 4]` uint8 win mask (or 1D `[Bc]` 4-bit fallback) to `[Bc, 4]` bool."""
    raw = np.asarray(arr, dtype=np.uint8)
    if raw.ndim == 2 and raw.shape[-1] == 4:
        return raw > 0
    shifts = (
        seat_bit_shifts if seat_bit_shifts is not None else np.arange(4, dtype=np.uint8)[None, :]
    )
    return ((raw[:, None] >> shifts) & np.uint8(1)) != 0


def _unpack_flat_slice_actor_u32(
    flat_u32: jax.Array,
    b_len: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Unpack single-policy flat 1D `uint32` (`flat_part_slices(b_len, 0)`) inside JIT."""
    BM = int(b_len)
    max_ev = _flat_slice_max_events(slices, wire_version)
    s_mt = _flat_slice_start(slices, "maj_tok_u16")
    tok = lax.bitcast_convert_type(
        flat_u32[s_mt : s_mt + (BM * 39 * 128) // 2], jnp.uint16
    ).reshape(BM, 39, 128)
    s_me = _flat_slice_start(slices, "maj_ev_u32")
    ev = flat_u32[s_me : s_me + BM * max_ev].reshape(BM, max_ev)
    s_md = _flat_slice_start(slices, "maj_desc_bk_i8")
    desc = lax.bitcast_convert_type(flat_u32[s_md : s_md + (BM * 32 * 16) // 4], jnp.int8).reshape(
        BM, 32, 16
    )
    s_meta = _flat_slice_start(slices, "meta_i32")
    meta = lax.bitcast_convert_type(flat_u32[s_meta : s_meta + 2 * BM], jnp.int32)
    return tok, ev, meta[0:BM], desc, meta[BM : 2 * BM]


def _unpack_flat_slice_actor_v73_u32(
    flat_u32: jax.Array,
    b_len: int,
    slices: dict[str, Any],
) -> tuple[jax.Array | None, jax.Array | None]:
    """Unpack optional v7.3 `(tok_ext_u16, cand_feat_u16)` from `flat_part_slices(b_len, 0)`."""
    maj_ext, _, maj_cf, _ = unpack_flat_part_v73_u32(flat_u32, b_len, 0, slices)
    return maj_ext, maj_cf


def _unpack_flat_raw1_actor_packed_split_bf16(
    flat_bf16: jax.Array,
    flat_tail: jax.Array,
    Bc: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-bitcast packed actor slice from single-upload raw-1 split-BF16 tick buffer."""
    B = int(Bc)
    max_ev = _flat_slice_max_events(slices, wire_version)
    _, s_meta, n_meta_bf, _, _, s_tail = _flat_raw_k_split_bounds(slices, B)
    s_meta_bf = s_meta * 2
    tok_meta_bf16 = flat_bf16[s_meta_bf : s_meta_bf + n_meta_bf].reshape(B, _TOK_META_ROWS, 128)
    s_tile = _flat_slice_start(slices, "tok_tile_u32") - s_tail
    tok_tile_u32 = flat_tail[s_tile : s_tile + B * _TOK_TILE_U32_COLS].reshape(
        B, _TOK_TILE_U32_COLS
    )
    s_ev = _flat_slice_start(slices, "events_u32") - s_tail
    ev = flat_tail[s_ev : s_ev + B * max_ev].reshape(B, max_ev)
    s_el = _flat_slice_start(slices, "event_lens") - s_tail
    el = lax.bitcast_convert_type(flat_tail[s_el : s_el + B], jnp.int32)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key) - s_tail
    desc = lax.bitcast_convert_type(
        flat_tail[s_dbk : s_dbk + (B * 32 * 16) // 4], jnp.int8
    ).reshape(B, 32, 16)
    s_lc = _flat_slice_start(slices, "legal_counts") - s_tail
    lcs = lax.bitcast_convert_type(flat_tail[s_lc : s_lc + B], jnp.int32)
    return tok_tile_u32, tok_meta_bf16, ev, el, desc, lcs


def _unpack_flat_raw1_actor_split_bf16(
    flat_bf16: jax.Array,
    flat_tail: jax.Array,
    Bc: int,
    slices: dict[str, Any],
    *,
    wire_version: int = 6,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Zero-bitcast actor slice from single-upload raw-1 split-BF16 tick buffer."""
    B = int(Bc)
    max_ev = _flat_slice_max_events(slices, wire_version)
    _, s_tok, n_tok_bf, _, _, s_tail = _flat_raw_k_split_bounds(slices, B)
    s_tok_bf = s_tok * 2
    tok_p128 = flat_bf16[s_tok_bf : s_tok_bf + n_tok_bf].reshape(B, 39, 128)
    s_ev = _flat_slice_start(slices, "events_u32") - s_tail
    ev = flat_tail[s_ev : s_ev + B * max_ev].reshape(B, max_ev)
    s_el = _flat_slice_start(slices, "event_lens") - s_tail
    el = lax.bitcast_convert_type(flat_tail[s_el : s_el + B], jnp.int32)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    s_dbk = _flat_slice_start(slices, dbk_key) - s_tail
    desc = lax.bitcast_convert_type(
        flat_tail[s_dbk : s_dbk + (B * 32 * 16) // 4], jnp.int8
    ).reshape(B, 32, 16)
    s_lc = _flat_slice_start(slices, "legal_counts") - s_tail
    lcs = lax.bitcast_convert_type(flat_tail[s_lc : s_lc + B], jnp.int32)
    return tok_p128, ev, el, desc, lcs


def _unpack_flat_raw1_actor_v73_split_bf16(
    flat_bf16: jax.Array,
    Bc: int,
    slices: dict[str, Any],
) -> tuple[jax.Array | None, jax.Array | None]:
    """Zero-bitcast v7.3/v8 `(tok_ext_bf16, cand_feat_bf16)` slice from split-BF16 raw-1 buffer."""
    B = int(Bc)
    has_ext, s_ext, n_ext_bf, has_cf, s_cf, n_cf_bf = _flat_raw_k_v73_bf16_bounds(slices, B)
    tok_ext = (
        flat_bf16[s_ext * 2 : s_ext * 2 + n_ext_bf].reshape(B, 39, TOK_EXT_COLS_V73)
        if has_ext
        else None
    )
    cand_feat = (
        flat_bf16[s_cf * 2 : s_cf * 2 + n_cf_bf].reshape(B, 32, CAND_FEAT_COLS_V73)
        if has_cf
        else None
    )
    return tok_ext, cand_feat


def _fast_p95(vals: deque[float]) -> float:
    """Exact linear-interpolation 95th percentile matching `np.percentile(..., 95)` in ~1 us."""
    n = len(vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(vals[0])
    s = sorted(vals)
    pos = 0.95 * float(n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - float(lo)
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _prefetch_d2h(arr: jax.Array) -> None:
    """Initiate non-blocking async D2H DMA immediately after TPU kernel enqueue."""
    fn = getattr(arr, "copy_to_host_async", None)
    if fn is not None:
        fn()


@contextlib.contextmanager
def _suspend_cyclic_gc() -> Iterator[None]:
    """Disable Python cyclic GC during hot rollout loops and always restore original state."""
    gc_was_enabled = gc.isenabled()
    if gc_was_enabled:
        gc.disable()
    try:
        yield
    finally:
        if gc_was_enabled:
            gc.enable()


def _compute_ema_compact_groups(n_grp_total: int, eff_opp_frac: float) -> int:
    """Compute static active-hero EMA compaction bucket count from league opponent fraction.

    With effective opponent fraction `f`, active hero turns (`lc >= 2 & hero`) cover
    `~(1 - f) * 0.955` of rollout rows. Scaling `(1 - f) * 0.995` provides ~4% headroom
    above expected active density, rounded up to a multiple of 4 (for `n_grp_total >= 16`)
    so Phase-2A (`f=0.1625`, `n=128`) selects `108/128` (0% overflow) while `f=0.25`
    preserves exact 3/4 (`96/128`, `24/32`, `6/8`) and `f>=0.30` compacts further.
    """
    n_g = int(n_grp_total)
    if n_g < 4:
        return n_g
    f = min(max(float(eff_opp_frac), 0.0), 0.75)
    if f <= 0.0:
        return max(1, (n_g * 15) // 16)
    step = 4 if n_g >= 16 else 1
    min_g = 16 if n_g >= 32 else 1
    raw = math.ceil(float(n_g) * (1.0 - f) * 0.995 / float(step)) * step
    return min(n_g, max(min_g, raw))


def _make_lean_raw_k_slices(
    slices: dict[str, Any], B_micro: int
) -> tuple[bool, dict[str, Any], int]:
    """Relocate `actor_seat` ahead of dead `b1/b2` slabs when belief losses are disabled.

    Omits `49 * B_micro` uint32 words (`196 B/row`, `51.4 MB/gen` at `262k` rows) from both
    host staging `np.copyto` and PCIe H2D DMA while preserving exact 128-word alignment.
    """
    orig_total = _flat_total_words(slices)
    dbk_key = "desc_bk" if "desc_bk" in slices else "desc_bk_i8"
    is_packed = _is_packed_raw_slices(slices)
    keep_keys: tuple[str, ...] = (
        ("tok_tile_u32", "events_u32", "event_lens", dbk_key, "legal_counts")
        if is_packed
        else ("events_u32", "event_lens", dbk_key, "legal_counts")
    )
    if any(
        k not in slices
        for k in keep_keys + ("b1_cd1_u8", "b2_wait_u32", "b2_danger_u32", "actor_seat")
    ):
        return False, slices, orig_total
    s_b1 = _flat_slice_start(slices, "b1_cd1_u8")
    s_b2w = _flat_slice_start(slices, "b2_wait_u32")
    s_b2d = _flat_slice_start(slices, "b2_danger_u32")
    min_dead_start = min(s_b1, s_b2w, s_b2d)
    keep_max_end = max(
        _flat_slice_start(slices, k) + _flat_slice_span(slices, k) for k in keep_keys
    )
    seat_span = _flat_slice_span(slices, "actor_seat")
    lean_seat_start = min_dead_start
    lean_end = lean_seat_start + seat_span
    if not (keep_max_end <= min_dead_start and seat_span >= int(B_micro) and lean_end < orig_total):
        return False, slices, orig_total
    lean = dict(slices)
    lean["actor_seat"] = (lean_seat_start, lean_end)
    lean["b1_cd1_u8"] = (lean_end, lean_end)
    lean["b2_wait_u32"] = (lean_end, lean_end)
    lean["b2_danger_u32"] = (lean_end, lean_end)
    lean["total_words"] = lean_end
    return True, lean, lean_end


def _make_lean_raw1_slices(
    slices: dict[str, Any], Bc: int
) -> tuple[bool, dict[str, Any], int, int, int, int]:
    """Build lean `raw1_selfplay` slices relocating `actor_seat` ahead of dead `b1/b2`.

    Returns `(can_lean, eff_slices, lean_end, orig_seat_start, lean_seat_start, seat_span)`.
    Verifies non-overlapping relocation (`lean_end <= orig_seat_start`) so copying `actor_seat`
    into the dead `b1_cd1_u8` window leaves `v_c["actor_seat"]` intact for all host readers and
    preserves `s_tail` for zero-copy split-BF16 H2D upload (`-196 B/lane`, `-51.4 MB/gen`).
    """
    orig_total = _flat_total_words(slices)
    orig_seat_start = _flat_slice_start(slices, "actor_seat") if "actor_seat" in slices else 0
    seat_span = _flat_slice_span(slices, "actor_seat") if "actor_seat" in slices else 0
    ok, lean, lean_end = _make_lean_raw_k_slices(slices, Bc)
    if not ok:
        return False, slices, orig_total, orig_seat_start, orig_seat_start, seat_span
    lean_seat_start = _flat_slice_start(lean, "actor_seat")
    can_split_orig, _, _, _, _, s_tail_orig = _flat_raw_k_split_bounds(slices, Bc)
    can_split_lean, _, _, _, _, s_tail_lean = _flat_raw_k_split_bounds(lean, Bc)
    if not (
        can_split_orig
        and can_split_lean
        and s_tail_orig == s_tail_lean
        and lean_seat_start >= s_tail_lean
        and lean_end <= orig_seat_start
    ):
        return False, slices, orig_total, orig_seat_start, orig_seat_start, seat_span
    return True, lean, lean_end, orig_seat_start, lean_seat_start, seat_span
