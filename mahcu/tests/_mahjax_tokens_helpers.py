from __future__ import annotations

import jax
import jax.numpy as jnp
from model_schema import (
    TILE_FACES,
    TOKEN_COUNT,
    TOKEN_WIDTH,
)

WIRE_ID = "mahjax.red_4p.v1"
MAHJAX_WIRE_VERSION = 1
TOKEN_SHAPE = (TOKEN_COUNT, TOKEN_WIDTH)

# MahJax 0.3.3 constants.  Action values are the public state/action-stream ids.
_ACTION_HISTORY_CAP = 200
_NUM_TILE_TYPES_WITH_RED = 37
_MAX_RIVER = 24
_MAX_MELDS = 4
_MAX_MELD_TILES = 4
_MAX_DORA = 5
_OWN_COPIES = 4
_RED_FIVE_FACES = (4, 13, 22)

_ACTION_SELF_KAN_FIRST = 37
_ACTION_SELF_KAN_LAST = 71
_ACTION_TSUMOGIRI = 71
_ACTION_RIICHI = 72
_ACTION_TSUMO = 73
_ACTION_PON = 75
_ACTION_PON_RED = 76
_ACTION_OPEN_KAN = 77
_ACTION_CHI_L = 78
_ACTION_CHI_R_RED = 83

_DISCARD_CANDIDATES = 4 * _MAX_RIVER
_MELD_CANDIDATES = 4 * _MAX_MELDS * _MAX_MELD_TILES
_PUBLIC_CANDIDATES = _DISCARD_CANDIDATES + _MELD_CANDIDATES + _MAX_DORA
_POSITION_SCALE = float(_ACTION_HISTORY_CAP + 1)
_SORT_POSITION_BASE = _ACTION_HISTORY_CAP + 2
_KEY_INF = 0x7FFFFFFF

# River bit layout in mahjax.common.tile.
_TILE_MASK = 0x3F
_BIT_RIICHI = 0x40
_BIT_GRAY = 0x80
_BIT_TSUMOGIRI = 0x100
_MT_SHIFT = 11
_EMPTY_RIVER = 0xFFFF
_EMPTY_MELD = 0xFFFF


def _relative(seat: jax.Array, actor: jax.Array) -> jax.Array:
    return jnp.mod(seat - actor, 4).astype(jnp.int32)


def _to_tile_type(tile: jax.Array) -> jax.Array:
    tile = jnp.asarray(tile, dtype=jnp.int32)
    return jnp.where(
        tile == 34,
        4,
        jnp.where(tile == 35, 13, jnp.where(tile == 36, 22, tile)),
    )


def _to_red_tile(tile_type: jax.Array) -> jax.Array:
    return jnp.where(
        tile_type == 4,
        34,
        jnp.where(tile_type == 13, 35, jnp.where(tile_type == 22, 36, tile_type)),
    )


def _select_public_min4_and_counts(
    pub_faces: jax.Array,
    pub_present: jax.Array,
    pub_red: jax.Array,
    pub_sort_key: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-pass fused min-4 selection and visible/red counting per tile face.

    Avoids materializing a ``[34, 301]`` score matrix in DRAM (which previously cost
    165 MiB of XLA temporaries and 4 DRAM passes per turn). Tie-breaking compares
    ``(key, index)`` lexicographically, matching sequential ``argmax`` wire order.
    """
    face_ids = jnp.arange(TILE_FACES, dtype=jnp.int32)[:, None]
    match = pub_present[None, :] & (pub_faces[None, :] == face_ids)
    k0 = jnp.where(match, pub_sort_key[None, :], jnp.int32(_KEY_INF))
    i0 = jnp.where(
        match,
        jnp.broadcast_to(
            jnp.arange(_PUBLIC_CANDIDATES, dtype=jnp.int32)[None, :],
            (TILE_FACES, _PUBLIC_CANDIDATES),
        ),
        jnp.int32(_PUBLIC_CANDIDATES),
    )
    inf_arr = jnp.full((TILE_FACES, _PUBLIC_CANDIDATES), _KEY_INF, dtype=jnp.int32)
    pad_idx = jnp.full((TILE_FACES, _PUBLIC_CANDIDATES), _PUBLIC_CANDIDATES, dtype=jnp.int32)
    cnt_elem = match.astype(jnp.int32)
    red_elem = (match & pub_red[None, :]).astype(jnp.int32)

    def _lt(ka: jax.Array, ia: jax.Array, kb: jax.Array, ib: jax.Array) -> jax.Array:
        return (ka < kb) | ((ka == kb) & (ia < ib))

    def _insert(
        a0: jax.Array,
        a1: jax.Array,
        a2: jax.Array,
        a3: jax.Array,
        b0: jax.Array,
        b1: jax.Array,
        b2: jax.Array,
        b3: jax.Array,
        kx: jax.Array,
        ix: jax.Array,
    ) -> tuple[
        jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array
    ]:
        c0 = _lt(kx, ix, a0, b0)
        c1 = _lt(kx, ix, a1, b1)
        c2 = _lt(kx, ix, a2, b2)
        c3 = _lt(kx, ix, a3, b3)
        return (
            jnp.where(c0, kx, a0),
            jnp.where(c0, a0, jnp.where(c1, kx, a1)),
            jnp.where(c1, a1, jnp.where(c2, kx, a2)),
            jnp.where(c2, a2, jnp.where(c3, kx, a3)),
            jnp.where(c0, ix, b0),
            jnp.where(c0, b0, jnp.where(c1, ix, b1)),
            jnp.where(c1, b1, jnp.where(c2, ix, b2)),
            jnp.where(c2, b2, jnp.where(c3, ix, b3)),
        )

    def combine(a: tuple[jax.Array, ...], b: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        ka0, ka1, ka2, ka3, ia0, ia1, ia2, ia3, cnt_a, red_a = a
        kb0, kb1, kb2, kb3, ib0, ib1, ib2, ib3, cnt_b, red_b = b
        r = _insert(ka0, ka1, ka2, ka3, ia0, ia1, ia2, ia3, kb0, ib0)
        r = _insert(*r, kb1, ib1)
        r = _insert(*r, kb2, ib2)
        r = _insert(*r, kb3, ib3)
        return (*r, cnt_a + cnt_b, red_a + red_b)

    init = (
        (jnp.int32(_KEY_INF),) * 4
        + (jnp.int32(_PUBLIC_CANDIDATES),) * 4
        + (jnp.int32(0), jnp.int32(0))
    )
    out = jax.lax.reduce(
        (k0, inf_arr, inf_arr, inf_arr, i0, pad_idx, pad_idx, pad_idx, cnt_elem, red_elem),
        init,
        combine,
        (1,),
    )
    ks = jnp.stack(out[:4], axis=1)
    idxs = jnp.stack(out[4:8], axis=1)
    valid = ks != _KEY_INF
    return jnp.where(valid, idxs, 0), valid, out[8], out[9]


def _rank_of(scores: jax.Array, init_wind: jax.Array) -> jax.Array:
    better = (
        (scores[None, :] > scores[:, None])
        | ((scores[None, :] == scores[:, None]) & (init_wind[None, :] < init_wind[:, None]))
    ).sum(axis=1)
    return better.astype(jnp.int32) + 1


def _event_positions(player: jax.Array, event: jax.Array, capacity: int) -> jax.Array:
    """Map each seat's local event number to its one-based public history position."""
    seats = jnp.arange(4, dtype=jnp.int32)
    by_player = event[:, None] & (player[:, None] == seats)
    prior = jnp.cumsum(by_player, axis=0) - 1
    # Non-events and slots beyond capacity have no destination. Clamping them
    # onto the last slot would overwrite a real discard or meld timestamp.
    slot = jnp.where(by_player, prior, capacity)
    position = jnp.arange(1, player.size + 1, dtype=jnp.int32)[:, None]
    return jnp.zeros((4, capacity), jnp.int32).at[seats, slot].set(position, mode="drop")
