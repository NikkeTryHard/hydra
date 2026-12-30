from __future__ import annotations

from typing import Literal, overload

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_LEN,
    _T_TOTAL,
)


@overload
def compute_next_info(
    events_u32: jax.Array, event_lens: jax.Array, *, return_has_next: Literal[False] = False
) -> jax.Array: ...


@overload
def compute_next_info(
    events_u32: jax.Array, event_lens: jax.Array, *, return_has_next: Literal[True]
) -> tuple[jax.Array, jax.Array]: ...


def compute_next_info(
    events_u32: jax.Array,
    event_lens: jax.Array,
    *,
    return_has_next: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Compute exact retrospective next-informative event index `[B, T]` int32 (+ optional `c_t`).

    For each valid event `t < lens[b]`:
      - `t_last_valid = max(lens[b] - 1, 0)` (strictly `< lens[b]` when `lens[b] > 0`, never `T - 1`).
      - If `kind[t] in {0, 9}` (`Pad` or `DoraReveal`): `has_next[b, t] = False`,
        `next_info[b, t] = t_last_valid`.
      - Else (`1 <= kind[t] <= 8`): smallest `t' >= start_search` with `t' < lens[b]`,
        `rel_seat[t'] == rel_seat[t]`, and `kind[t'] in {1, 3, 4, 5, 6, 7, 8}` (`DiscTed`,
        `Chi`, `Pon`, `Daiminkan`, `Kakan`, `Ankan`, `Riichi`; excluding `Pad=0`, `DiscTsumo=2`,
        `DoraReveal=9`), where `start_search = t + 2` if `kind[t] == 8` (skips the paired
        Riichi declaration discard at `t + 1`) else `t + 1`.
      - Uses sentinel `T` in the reverse `associative_scan` so `has_next = is_player_ev & (raw_next < lens)`
        distinguishes a genuine informative event at `t' == lens[b] - 1` (`c_t = 1`) from a
        right-censored fallback (`c_t = 0`), while `next_info = where(has_next, raw_next, t_last_valid)`
        remains 100% bit-identical for legacy callers.
    Depends ONLY on `(rel_seat, kind, lens)` — 100% strictly S3 suit-equivariant.
    """
    B, T = events_u32.shape
    packed = events_u32.astype(jnp.uint32)
    lens = jnp.clip(event_lens.astype(jnp.int32), 0, T)
    t_last = jnp.maximum(lens - jnp.int32(1), jnp.int32(0))  # [B] i32

    rel_seat = (packed & jnp.uint32(3)).astype(jnp.int32)  # [B, T]
    raw_kind = ((packed >> jnp.uint32(2)) & jnp.uint32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)  # [B, T]

    t_idx = jnp.arange(T, dtype=jnp.int32)[None, :]  # [1, T]
    t_valid = t_idx < lens[:, None]  # [B, T]
    is_info_any = t_valid & (kind >= 1) & (kind <= 8) & (kind != 2)  # [B, T]

    t_idx_tb = jnp.arange(T, dtype=jnp.int32)[:, None]  # [T, 1]
    t_last_1b = t_last[None, :]  # [1, B]
    lens_1b = lens[None, :]  # [1, B]
    rel_tb = jnp.swapaxes(rel_seat, 0, 1)  # [T, B]
    info_tb = jnp.swapaxes(is_info_any, 0, 1)  # [T, B]
    seats_4 = jnp.arange(4, dtype=jnp.int32)[:, None, None]  # [4, 1, 1]
    is_info_4tb = info_tb[None, :, :] & (rel_tb[None, :, :] == seats_4)  # [4, T, B]
    sentinel = jnp.int32(T)
    cand_4tb = jnp.where(is_info_4tb, t_idx_tb[None, :, :], sentinel)

    # Parallel reverse suffix-min: next_ge[s, t, b] = min {t' >= t : is_info[s, t', b]} U {T}
    next_ge_4tb = lax.associative_scan(jnp.minimum, cand_4tb, axis=1, reverse=True)

    pad1 = jnp.full((4, 1, B), sentinel, dtype=jnp.int32)
    next_p1_4tb = jnp.concatenate([next_ge_4tb[:, 1:, :], pad1], axis=1) if T >= 1 else next_ge_4tb
    if T >= 2:
        pad2 = jnp.full((4, 2, B), sentinel, dtype=jnp.int32)
        next_p2_4tb = jnp.concatenate([next_ge_4tb[:, 2:, :], pad2], axis=1)
    else:
        next_p2_4tb = jnp.full((4, T, B), sentinel, dtype=jnp.int32)

    s0 = rel_tb == 0
    s1 = rel_tb == 1
    s2 = rel_tb == 2
    p1_tb = jnp.where(
        s0,
        next_p1_4tb[0],
        jnp.where(s1, next_p1_4tb[1], jnp.where(s2, next_p1_4tb[2], next_p1_4tb[3])),
    )
    p2_tb = jnp.where(
        s0,
        next_p2_4tb[0],
        jnp.where(s1, next_p2_4tb[1], jnp.where(s2, next_p2_4tb[2], next_p2_4tb[3])),
    )
    kind_tb = jnp.swapaxes(kind, 0, 1)
    t_valid_tb = jnp.swapaxes(t_valid, 0, 1)

    is_player_ev = t_valid_tb & (kind_tb >= 1) & (kind_tb <= 8)
    raw_next_tb = jnp.where(kind_tb == 8, p2_tb, p1_tb)
    has_next_tb = is_player_ev & (raw_next_tb < lens_1b)
    next_tb = jnp.where(has_next_tb, raw_next_tb, t_last_1b)
    next_bt = jnp.swapaxes(next_tb, 0, 1)
    if return_has_next:
        return next_bt, jnp.swapaxes(has_next_tb, 0, 1)
    return next_bt


def _pack_scatter_meta_n(
    ev_n: jax.Array,  # [N, 128] u32 (N % 8 == 0)
    ln_n: jax.Array,  # [N, 128] i32 (N % 8 == 0)
    *,
    t_total: int = _T_TOTAL,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
) -> jax.Array:
    """Bit-pack `(face+1) | (seat_code<<6) | (1<<9) [| ((next_info+1)<<10) [| (c_t<<17)]]` into u32."""
    u32 = jnp.uint32
    t128 = jnp.arange(128, dtype=jnp.int32)[None, :]
    t_act = (t128 < ln_n) & (t128 < t_total)
    rel_seat = (ev_n & u32(3)).astype(jnp.int32)
    raw_kind = ((ev_n >> u32(2)) & u32(15)).astype(jnp.int32)
    kind = jnp.where(raw_kind > 9, 0, raw_kind)
    tile37 = jnp.minimum(((ev_n >> u32(6)) & u32(63)).astype(jnp.int32), 37)
    face = jnp.where(
        tile37 < 34,
        tile37,
        jnp.where(tile37 == 34, 4, jnp.where(tile37 == 35, 13, jnp.where(tile37 == 36, 22, -1))),
    )
    sc_valid = t_act & (kind != 0)
    # DoraReveal (kind == 9) skips seat tokens 34..37
    seat_code = jnp.where(kind <= 8, rel_seat + 1, 0)
    if retro_residual:
        next_idx = ((ev_n >> u32(22)) & u32(0x7F)).astype(jnp.int32)
        c_bit = ((ev_n >> u32(29)) & u32(1)).astype(jnp.int32)
        packed = (
            (face + 1) | (seat_code << 6) | (1 << 9) | ((next_idx + 1) << 10) | (c_bit << 17)
        ).astype(u32)
    elif retro_event_pool:
        next_idx = ((ev_n >> u32(22)) & u32(0x7F)).astype(jnp.int32)
        packed = ((face + 1) | (seat_code << 6) | (1 << 9) | ((next_idx + 1) << 10)).astype(u32)
    else:
        packed = ((face + 1) | (seat_code << 6) | (1 << 9)).astype(u32)
    return jnp.where(sc_valid, packed, u32(0))


def _build_3g_scatter_tables() -> tuple[
    jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
]:
    """Static `(1, 128)` tables for 1-XLU 3-game `[72, 128]` scatter mask construction.

    3-game column layout (`128` lanes = `3*40 + 8` pad):
      cols   0..38  : game 0 tokens 0..38 (col  39 = pad)
      cols  40..78  : game 1 tokens 0..38 (col  79 = pad)
      cols  80..118 : game 2 tokens 0..38 (col 119 = pad)
      cols 120..127 : pad
    Within each game's 39 tokens:
      ctok  0..33 : face + 1   (shift 0, mask 63, target ctok + 1 in 1..34)
      ctok 34..37 : seat_code  (shift 6, mask  7, target ctok - 33 in 1..4)
      ctok 38     : glob_bit   (shift 9, mask  1, target 1)
      pad cols    : mask 0, target 99 (never matches)
    """
    c_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
    ctok = jnp.where(
        c_idx < 40,
        c_idx,
        jnp.where(c_idx < 80, c_idx - 40, jnp.where(c_idx < 120, c_idx - 80, 99)),
    )
    ctok = jnp.where(ctok < _SEQ_LEN, ctok, 99)

    sc_shift = jnp.where(
        ctok < 34,
        0,
        jnp.where(ctok < 38, 6, jnp.where(ctok == 38, 9, 0)),
    ).astype(jnp.uint32)
    sc_mask = jnp.where(
        ctok < 34,
        63,
        jnp.where(ctok < 38, 7, jnp.where(ctok == 38, 1, 0)),
    ).astype(jnp.uint32)
    sc_target = jnp.where(
        ctok < 34,
        ctok + 1,
        jnp.where(ctok < 38, ctok - 33, jnp.where(ctok == 38, 1, 99)),
    ).astype(jnp.uint32)

    gm0_f = (c_idx < 40).astype(jnp.float32)
    gm1_f = ((c_idx >= 40) & (c_idx < 80)).astype(jnp.float32)
    gm2_f = ((c_idx >= 80) & (c_idx < 120)).astype(jnp.float32)
    return sc_shift, sc_mask, sc_target, gm0_f, gm1_f, gm2_f
