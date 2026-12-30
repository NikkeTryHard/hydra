from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru.common import _T_CHUNK


def _build_oh128_unpack_tables() -> tuple[jax.Array, jax.Array, jax.Array]:
    """Static `(1, 128)` u32 `(shift, mask, target)` tables for 3-op branchless 6-hot unpack.

    Column layout matching `model.py` (`event_gru_detail.cuh:67-86`) bit-for-bit:
      cols  0..3  : rel_seat + 1 (bits  0..2 , shift  0, mask  7, target  1..4 )
      col   4     : kind == 0    (always invalid since ev_valid = (kind != 0); mask 0, target 99)
      cols  5..13 : kind         (bits  3..6 , shift  3, mask 15, target  1..9 )
      cols 14..51 : tile37 + 1   (bits  7..12, shift  7, mask 63, target  1..38)
      cols 52..59 : turn_b + 1   (bits 13..16, shift 13, mask 15, target  1..8 )
      cols 60..61 : post_rii + 1 (bits 17..18, shift 17, mask  3, target  1..2 )
      cols 62..65 : chi_geom + 1 (bits 19..21, shift 19, mask  7, target  1..4 )
      cols 66..127: zero pad     (mask 0, target 99)
    When `kind == 0`, packed word is `0`, which never matches any non-zero target.
    """
    c = jnp.arange(128, dtype=jnp.int32)
    shift = jnp.where(
        c < 4,
        0,
        jnp.where(
            (c >= 5) & (c <= 13),
            3,
            jnp.where(
                (c >= 14) & (c <= 51),
                7,
                jnp.where(
                    (c >= 52) & (c <= 59),
                    13,
                    jnp.where(
                        (c >= 60) & (c <= 61),
                        17,
                        jnp.where((c >= 62) & (c <= 65), 19, 0),
                    ),
                ),
            ),
        ),
    ).astype(jnp.uint32)[None, :]
    mask = jnp.where(
        c < 4,
        7,
        jnp.where(
            (c >= 5) & (c <= 13),
            15,
            jnp.where(
                (c >= 14) & (c <= 51),
                63,
                jnp.where(
                    (c >= 52) & (c <= 59),
                    15,
                    jnp.where(
                        (c >= 60) & (c <= 61),
                        3,
                        jnp.where((c >= 62) & (c <= 65), 7, 0),
                    ),
                ),
            ),
        ),
    ).astype(jnp.uint32)[None, :]
    target = jnp.where(
        c < 4,
        c + 1,
        jnp.where(
            (c >= 5) & (c <= 13),
            c - 4,
            jnp.where(
                (c >= 14) & (c <= 51),
                c - 13,
                jnp.where(
                    (c >= 52) & (c <= 59),
                    c - 51,
                    jnp.where(
                        (c >= 60) & (c <= 61),
                        c - 59,
                        jnp.where((c >= 62) & (c <= 65), c - 61, 99),
                    ),
                ),
            ),
        ),
    ).astype(jnp.uint32)[None, :]
    return shift, mask, target


def _unpack_oh128_chunk_into(
    ev_tb_buf,
    oh128_dst,
    t_base: Any,
    dst_row_base: Any,
    oh_shift: jax.Array,
    oh_mask: jax.Array,
    oh_target: jax.Array,
    *,
    bt: int,
    mat_dtype: Any = jnp.bfloat16,
    col_base: int = 0,
    dst_slot: Any = None,
) -> None:
    """Zero-spill 3-op branchless unpack of `[8, bt]` u32 into `oh128_dst[dst_row_base:+8*bt, 128]`.

    Pre-cleans all 6 fields into 22 bits on 1-VREG `(8, 128)` tiles (`0` iff `kind == 0`),
    performs one XLU `(128, 128)` transpose per `(k, 128)` in registers (zero `pk_tr_buf` VMEM
    roundtrip!), and evaluates `(((p >> oh_shift) & oh_mask) == oh_target)` on
    `(min(64, bt), 128)` slices (3 VALU ops vs 29, peak <= 27 VREGs, zero 1D/3D reshapes).
    """
    u32 = jnp.uint32
    q_step = min(64, bt)
    q_end = min(bt, 128)

    for c0 in range(0, max(bt, 128), 128):
        pk_8 = ev_tb_buf[pl.ds(t_base, _T_CHUNK), pl.ds(col_base + c0, 128)]  # [8, 128]
        rel_seat = (pk_8 & u32(3)).astype(jnp.int32)
        raw_kind = ((pk_8 >> u32(2)) & u32(15)).astype(jnp.int32)
        kind = jnp.where(raw_kind > 9, 0, raw_kind)
        tile37 = jnp.minimum(((pk_8 >> u32(6)) & u32(63)).astype(jnp.int32), 37)
        post_rii = ((pk_8 >> u32(12)) & u32(1)).astype(jnp.int32)
        turn_b = ((pk_8 >> u32(13)) & u32(7)).astype(jnp.int32)
        meld_lo = ((pk_8 >> u32(16)) & u32(63)).astype(jnp.int32)

        face = jnp.where(
            tile37 < 34,
            tile37,
            jnp.where(
                tile37 == 34, 4, jnp.where(tile37 == 35, 13, jnp.where(tile37 == 36, 22, -1))
            ),
        )
        diff = face - meld_lo
        chi_ok = (
            (kind == 3) & (face >= 0) & (face < 27) & (meld_lo < 27) & (diff >= 0) & (diff <= 2)
        )
        chi_geom = jnp.where(chi_ok, diff + 1, 0)

        packed6_raw = (
            (rel_seat + 1).astype(u32)
            | (kind.astype(u32) << u32(3))
            | ((tile37 + 1).astype(u32) << u32(7))
            | ((turn_b + 1).astype(u32) << u32(13))
            | ((post_rii + 1).astype(u32) << u32(17))
            | ((chi_geom + 1).astype(u32) << u32(19))
        )
        packed6 = jnp.where(kind != 0, packed6_raw, u32(0))

        for k in range(_T_CHUNK):
            pk_tr = jnp.swapaxes(jnp.broadcast_to(packed6[k : k + 1, :], (128, 128)), 0, 1)
            row_k = dst_row_base + k * bt + c0
            for q in range(0, q_end, q_step):
                p = pk_tr[q : q + q_step, :]
                oh = (((p >> oh_shift) & oh_mask) == oh_target).astype(mat_dtype)
                if dst_slot is None:
                    oh128_dst[pl.ds(row_k + q, q_step), :] = oh
                else:
                    oh128_dst[dst_slot, pl.ds(row_k + q, q_step), :] = oh
