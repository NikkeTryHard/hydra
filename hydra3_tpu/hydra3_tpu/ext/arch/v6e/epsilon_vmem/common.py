"""Shared constants, relational LUTs, and packing helpers for Epsilon VMEM kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

EPS_FIXED: int = 39
EPS_HEADS: int = 8
EPS_HEAD_DIM: int = 16
EPS_ATTN_DIM: int = 128
EPS_CAND_CODES: int = 109
EPS_REL_ATTR_W: int = 9
EPS_REL_VOCAB: int = 112
_LOG2E: float = 1.4426950408889634
EPS_HIDDEN: int = 256
EPS_FFN: int = 512
EPS_GATE_KINDS: int = 6


def _build_tile_rel_lut_np() -> tuple[np.ndarray, np.ndarray]:
    """Build exact `[35, 35]` `s1` and `s2` LUTs matching `eps_tile_rel_23` verbatim."""
    s1 = np.zeros((35, 35), dtype=np.int32)
    s2 = np.zeros((35, 35), dtype=np.int32)
    for u in range(1, 35):
        q = u - 1
        for v in range(1, 35):
            k = v - 1
            if q == k:
                r = 0
            elif q < 27 and k < 27:
                if (q // 9) == (k // 9):
                    d = k - q
                    r = (d + 9) if d < 0 else (d + 8)
                else:
                    r = 17 if (q % 9) == (k % 9) else 18
            elif q < 27 or k < 27:
                r = 22
            elif q < 31 and k < 31:
                r = 19
            elif q >= 31 and k >= 31:
                r = 20
            else:
                r = 21
            if r < 15:
                s1[u, v] = r + 1
            else:
                s2[u, v] = r - 14
    return s1, s2


def _build_own_rel_lut_np() -> np.ndarray:
    """Build exact `[5, 5]` `s3` owner-relation LUT matching `build_rel_codes_matrix` verbatim."""
    s3 = np.zeros((5, 5), dtype=np.int32)
    for oq in range(5):
        for ok in range(5):
            if oq > 0 and ok > 0:
                s3[oq, ok] = 1 + ((ok - oq + 4) & 3)
            elif oq == 0 and ok > 0:
                s3[oq, ok] = 4 + ok
            elif oq > 0 and ok == 0:
                s3[oq, ok] = 8 + oq
    return s3


_TILE_S1_LUT_NP, _TILE_S2_LUT_NP = _build_tile_rel_lut_np()
_OWN_S3_LUT_NP = _build_own_rel_lut_np()


def _phase_jnp(ev: jax.Array, rk: jax.Array) -> jax.Array:
    """Exact phase(ev, rk) matching `build_rel_codes_matrix` in `ext_epsilon_tpu.hpp`."""
    return jnp.where(
        rk > 0,
        jnp.int32(1) + (ev >= rk).astype(jnp.int32) + (ev > rk).astype(jnp.int32),
        jnp.int32(0),
    )


def rel_attr_to_rel_codes(
    rel_attr: jax.Array,
    valid_seq: jax.Array | None = None,
) -> jax.Array:
    """Convert compact `rel_attr [B, S, 9]` to bit-exact `rel_codes [B, S, S, 2]` int16.

    Matches `build_rel_codes_matrix` (`ext_epsilon_tpu.hpp:1259-1360`) bit-for-bit across all
    7 relational nibble slots `(s0..s6)` and padded rows/cols (`q >= valid_seq` or `k >= valid_seq`).
    """
    a = jnp.asarray(rel_attr, dtype=jnp.int32)
    bsz, s_len, _ = a.shape
    pos = jnp.arange(s_len, dtype=jnp.int32)
    t_type = jnp.where(
        pos == 0,
        jnp.int32(0),
        jnp.where(pos < 5, jnp.int32(1), jnp.where(pos < EPS_FIXED, jnp.int32(2), jnp.int32(3))),
    )
    tq = t_type[None, :, None]
    tk = t_type[None, None, :]

    aq0 = jnp.clip(a[:, :, 0], 0, 34)[:, :, None]
    ak0 = jnp.clip(a[:, :, 0], 0, 34)[:, None, :]
    oq = jnp.clip(a[:, :, 1], 0, 4)[:, :, None]
    ok = jnp.clip(a[:, :, 1], 0, 4)[:, None, :]
    aq2 = a[:, :, 2][:, :, None]
    ak2 = a[:, :, 2][:, None, :]
    ak3 = a[:, :, 3][:, None, :]
    aq4 = a[:, :, 4][:, :, None]
    aq5 = a[:, :, 5][:, :, None]
    ak5 = a[:, :, 5][:, None, :]
    e_plus_1 = a[:, 0, 2][:, None, None]

    s0 = jnp.int32(4) * tq + tk

    s1_lut = jnp.asarray(_TILE_S1_LUT_NP, dtype=jnp.int32)
    s2_lut = jnp.asarray(_TILE_S2_LUT_NP, dtype=jnp.int32)
    s3_lut = jnp.asarray(_OWN_S3_LUT_NP, dtype=jnp.int32)
    s1 = s1_lut[aq0, ak0]
    s2 = s2_lut[aq0, ak0]
    s3 = s3_lut[oq, ok]

    after_last = ((aq4 > 0) & (ak2 > aq4)).astype(jnp.int32)
    s4_ev = jnp.int32(1) + _phase_jnp(ak2, ak3) + jnp.int32(4) * after_last
    s4_seat = jnp.int32(9) + _phase_jnp(aq2, ak3)
    s4 = jnp.where(tk == 3, s4_ev, jnp.where((tq == 3) & (tk == 1), s4_seat, jnp.int32(0)))

    d = ak2 - aq2
    mag = jnp.abs(d)
    stp = (
        (mag >= 1).astype(jnp.int32)
        + (mag >= 2).astype(jnp.int32)
        + (mag >= 4).astype(jnp.int32)
        + (mag >= 8).astype(jnp.int32)
    )
    sgn = jnp.where(d > 0, jnp.int32(1), jnp.where(d < 0, jnp.int32(-1), jnp.int32(0)))
    s5_ee = jnp.int32(5) + sgn * stp
    age = e_plus_1 - ak2
    s5_fe = (
        jnp.int32(10)
        + (age >= 5).astype(jnp.int32)
        + (age >= 9).astype(jnp.int32)
        + (age >= 17).astype(jnp.int32)
    )
    s5 = jnp.where(
        (tq == 3) & (tk == 3), s5_ee, jnp.where((tq != 3) & (tk == 3), s5_fe, jnp.int32(0))
    )

    fwd = (aq5 > 0) & (aq5 == ak2)
    bwd = (~fwd) & (ak5 > 0) & (ak5 == aq2)
    s6_ee = fwd.astype(jnp.int32) + jnp.int32(2) * bwd.astype(jnp.int32)

    ak_saf = jnp.where(
        oq == 2,
        a[:, None, :, 6],
        jnp.where(oq == 3, a[:, None, :, 7], jnp.where(oq == 4, a[:, None, :, 8], jnp.int32(0))),
    )
    aq_saf = jnp.where(
        ok == 2,
        a[:, :, None, 6],
        jnp.where(ok == 3, a[:, :, None, 7], jnp.where(ok == 4, a[:, :, None, 8], jnp.int32(0))),
    )
    s6 = jnp.where(
        (tq == 3) & (tk == 3),
        s6_ee,
        jnp.where(
            (tq == 1) & (tk == 2) & (oq >= 2),
            jnp.int32(3) + ak_saf,
            jnp.where(
                (tq == 2) & (tk == 1) & (ok >= 2),
                jnp.int32(7) + aq_saf,
                jnp.int32(0),
            ),
        ),
    )

    u16 = jnp.uint16
    w0 = (
        (s0.astype(jnp.uint32) & jnp.uint32(0xF))
        | ((s1.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(4))
        | ((s2.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(8))
        | ((s3.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(12))
    ).astype(u16)
    w1 = (
        (s4.astype(jnp.uint32) & jnp.uint32(0xF))
        | ((s5.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(4))
        | ((s6.astype(jnp.uint32) & jnp.uint32(0xF)) << jnp.uint32(8))
    ).astype(u16)
    codes = jnp.stack([w0.astype(jnp.int16), w1.astype(jnp.int16)], axis=-1)
    if valid_seq is not None:
        vs = jnp.asarray(valid_seq, dtype=jnp.int32).reshape(bsz, 1, 1)
        mask = (pos[None, :, None] < vs) & (pos[None, None, :] < vs)
        codes = jnp.where(mask[..., None], codes, jnp.int16(0))
    return codes


def _vperm_axis1(tbl: jax.Array, idx: jax.Array) -> jax.Array:
    """Hardware TPU XLU `tpu.dynamic_gather` along `axis=1` (`[R, 128]` with `0..127` indices)."""
    dnums = lax.GatherDimensionNumbers(
        offset_dims=(),
        collapsed_slice_dims=(1,),
        start_index_map=(1,),
        operand_batching_dims=(0,),
        start_indices_batching_dims=(0,),
    )
    return lax.gather(
        tbl,
        idx[..., None],
        dnums,
        (1, 1),
        mode=lax.GatherScatterMode.PROMISE_IN_BOUNDS,
    )


def _select4(
    idx: jax.Array,
    c0: jax.Array,
    c1: jax.Array,
    c2: jax.Array,
    c3: jax.Array,
) -> jax.Array:
    """Branchless 4-way VPU select for `idx` in `{0, 1, 2, 3}` (0 VREGs for SMEM scalars)."""
    return jnp.where(
        idx >= 2,
        jnp.where(idx >= 3, c3, c2),
        jnp.where(idx >= 1, c1, c0),
    )


def _pack_8_rows(
    r0: jax.Array,
    r1: jax.Array,
    r2: jax.Array,
    r3: jax.Array,
    r4: jax.Array,
    r5: jax.Array,
    r6: jax.Array,
    r7: jax.Array,
) -> jax.Array:
    """Pack eight `(1, 128)` f32 rows into one `(8, 128)` VREG via pure `(8, 128)` VPU selects."""
    sub = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
    lo = jnp.where(
        sub >= 2,
        jnp.where(sub >= 3, jnp.broadcast_to(r3, (8, 128)), jnp.broadcast_to(r2, (8, 128))),
        jnp.where(sub >= 1, jnp.broadcast_to(r1, (8, 128)), jnp.broadcast_to(r0, (8, 128))),
    )
    hi = jnp.where(
        sub >= 6,
        jnp.where(sub >= 7, jnp.broadcast_to(r7, (8, 128)), jnp.broadcast_to(r6, (8, 128))),
        jnp.where(sub >= 5, jnp.broadcast_to(r5, (8, 128)), jnp.broadcast_to(r4, (8, 128))),
    )
    return jnp.where(sub >= 4, hi, lo)


def _choose_bt(count: int, max_bt: int) -> int:
    """Pick largest power-of-two tile `<= max_bt` dividing `count` cleanly."""
    bt = min(max_bt, max(1, count))
    while bt > 1:
        if count % bt == 0:
            return bt
        bt //= 2
    return 1


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _make_k_strips(s8: int) -> tuple[tuple[int, int], ...]:
    """Partition `0..s8` into `<= 64`-row 8-aligned strips never crossing `128`-row boundaries."""
    strips: list[tuple[int, int]] = []
    if s8 <= 0:
        return ()
    first8 = min(8, s8)
    strips.append((0, first8))
    cur = first8
    if cur < min(32, s8):
        nxt = min(32, s8)
        strips.append((cur, nxt))
        cur = nxt
    while cur < s8:
        chunk_end = ((cur // 128) + 1) * 128
        nxt = min(cur + 64, chunk_end, s8)
        strips.append((cur, nxt))
        cur = nxt
    return tuple(strips)
