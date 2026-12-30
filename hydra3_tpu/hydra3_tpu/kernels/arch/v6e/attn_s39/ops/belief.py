"""BeliefHeads op packing, custom VJP and public wrapper."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp

from hydra3_tpu.config import BELIEF_RANK, SEQ_LEN
from hydra3_tpu.kernels.arch.v6e.attn_s39.ops.belief_bwd import _belief_sb_bwd_pallas
from hydra3_tpu.kernels.arch.v6e.attn_s39.ops.belief_fwd import _belief_sb_fwd_pallas
from hydra3_tpu.kernels.arch.v6e.attn_s39.pack_utils import (
    _BELIEF_G_ZR_NP,
    _BELIEF_S_R5_T_NP,
    _BELIEF_TILE_MASK_NP,
    _choose_head_sb_tile,
)


def _unpack_belief_sb_outputs(
    b1_16x128: jax.Array, b2_8x128: jax.Array, n_sb: int, orig_B: int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    b1_g0 = b1_16x128[:, 0:4, 0:37]
    b1_g1 = b1_16x128[:, 4:8, 39:76]
    b1_g2 = b1_16x128[:, 8:12, 78:115]
    b1_raw = jnp.stack([b1_g0, b1_g1, b1_g2], axis=1).reshape(n_sb * 3, 4, 37)[:orig_B]

    b2_6 = jnp.swapaxes(
        b2_8x128[:, 0:6, : 3 * SEQ_LEN].reshape(n_sb, 6, 3, SEQ_LEN)[:, :, :, :34], 1, 2
    ).reshape(n_sb * 3, 6, 34)[:orig_B]
    return b1_raw, b2_6[:, 0:3, :], b2_6[:, 3:6, :]


@partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8))
def _belief_sb_proj_pallas_impl(
    enc_sb: jax.Array,
    w_b1_tile: jax.Array,
    w_b2_wait: jax.Array,
    w_b2_danger: jax.Array,
    w_b1_seat: jax.Array,
    w_b1_red5: jax.Array,
    orig_B: int,
    interpret: bool,
    wr5_is_3d: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    del wr5_is_3d
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0 and BELIEF_RANK == 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_r = 1.0 / math.sqrt(float(BELIEF_RANK))

    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    wt = w_b1_tile.astype(jnp.bfloat16)
    wb2 = jnp.concatenate(
        [
            w_b2_wait.astype(jnp.bfloat16),
            w_b2_danger.astype(jnp.bfloat16),
            jnp.zeros((2, W), dtype=jnp.bfloat16),
        ],
        axis=0,
    )
    ws = w_b1_seat.astype(jnp.bfloat16)
    wr5 = w_b1_red5.astype(jnp.bfloat16).reshape(3, BELIEF_RANK, W)
    g_zr = jnp.asarray(_BELIEF_G_ZR_NP, dtype=jnp.bfloat16)
    s_r5_t = jnp.asarray(_BELIEF_S_R5_T_NP, dtype=jnp.bfloat16)
    tile_mask = jnp.asarray(_BELIEF_TILE_MASK_NP, dtype=jnp.float32)

    b1_16, b2_8 = _belief_sb_fwd_pallas(
        enc_2d,
        wt,
        wb2,
        ws,
        wr5[0],
        wr5[1],
        wr5[2],
        g_zr,
        s_r5_t,
        tile_mask,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_r=inv_sqrt_r,
        interpret=interpret,
    )
    return _unpack_belief_sb_outputs(b1_16, b2_8, n_sb, orig_B)


def _belief_sb_proj_pallas_fwd(
    enc_sb: jax.Array,
    w_b1_tile: jax.Array,
    w_b2_wait: jax.Array,
    w_b2_danger: jax.Array,
    w_b1_seat: jax.Array,
    w_b1_red5: jax.Array,
    orig_B: int,
    interpret: bool,
    wr5_is_3d: bool,
):
    del wr5_is_3d
    n_sb, s_sb, W = enc_sb.shape
    assert s_sb == 128 and W % 128 == 0 and BELIEF_RANK == 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_r = 1.0 / math.sqrt(float(BELIEF_RANK))

    enc_2d = enc_sb.astype(jnp.bfloat16).reshape(n_sb * 128, W)
    wt = w_b1_tile.astype(jnp.bfloat16)
    wb2 = jnp.concatenate(
        [
            w_b2_wait.astype(jnp.bfloat16),
            w_b2_danger.astype(jnp.bfloat16),
            jnp.zeros((2, W), dtype=jnp.bfloat16),
        ],
        axis=0,
    )
    ws = w_b1_seat.astype(jnp.bfloat16)
    wr5 = w_b1_red5.astype(jnp.bfloat16).reshape(3, BELIEF_RANK, W)
    g_zr = jnp.asarray(_BELIEF_G_ZR_NP, dtype=jnp.bfloat16)
    s_r5_t = jnp.asarray(_BELIEF_S_R5_T_NP, dtype=jnp.bfloat16)
    tile_mask = jnp.asarray(_BELIEF_TILE_MASK_NP, dtype=jnp.float32)

    b1_16, b2_8 = _belief_sb_fwd_pallas(
        enc_2d,
        wt,
        wb2,
        ws,
        wr5[0],
        wr5[1],
        wr5[2],
        g_zr,
        s_r5_t,
        tile_mask,
        n_sb=n_sb,
        sb_tile=sb_tile,
        inv_sqrt_r=inv_sqrt_r,
        interpret=interpret,
    )
    outs = _unpack_belief_sb_outputs(b1_16, b2_8, n_sb, orig_B)
    dt_carriers = (
        jnp.empty((0,), dtype=enc_sb.dtype),
        jnp.empty((0,), dtype=w_b1_tile.dtype),
        jnp.empty((0,), dtype=w_b2_wait.dtype),
        jnp.empty((0,), dtype=w_b2_danger.dtype),
        jnp.empty((0,), dtype=w_b1_seat.dtype),
        jnp.empty((0,), dtype=w_b1_red5.dtype),
    )
    return outs, (enc_2d, wt, wb2, ws, wr5, dt_carriers)


def _belief_sb_proj_pallas_bwd(orig_B: int, interpret: bool, wr5_is_3d: bool, res, g_outs):
    enc_2d, wt, wb2, ws, wr5, dt_carriers = res
    dt_enc, dt_wt, dt_w2w, dt_w2d, dt_ws, dt_wr5 = dt_carriers
    g_b1, g_b2w, g_b2d = g_outs
    W = enc_2d.shape[1]
    n_sb = enc_2d.shape[0] // 128
    sb_tile = _choose_head_sb_tile(n_sb)
    inv_sqrt_r = 1.0 / math.sqrt(float(BELIEF_RANK))

    pad_b = n_sb * 3 - orig_B
    gb1_s = g_b1.astype(jnp.float32) * inv_sqrt_r
    gb1_3 = (jnp.pad(gb1_s, ((0, pad_b), (0, 0), (0, 0))) if pad_b > 0 else gb1_s).reshape(
        n_sb, 3, 4, 37
    )
    db1_16 = jnp.concatenate(
        [
            jnp.pad(gb1_3[:, 0, :, :], ((0, 0), (0, 0), (0, 91))),
            jnp.pad(gb1_3[:, 1, :, :], ((0, 0), (0, 0), (39, 52))),
            jnp.pad(gb1_3[:, 2, :, :], ((0, 0), (0, 0), (78, 13))),
            jnp.zeros((n_sb, 4, 128), dtype=jnp.float32),
        ],
        axis=1,
    ).astype(jnp.bfloat16)

    gb2w_3 = (jnp.pad(g_b2w, ((0, pad_b), (0, 0), (0, 0))) if pad_b > 0 else g_b2w).reshape(
        n_sb, 3, 3, 34
    )
    gb2d_3 = (jnp.pad(g_b2d, ((0, pad_b), (0, 0), (0, 0))) if pad_b > 0 else g_b2d).reshape(
        n_sb, 3, 3, 34
    )
    gb2_6 = jnp.swapaxes(jnp.concatenate([gb2w_3, gb2d_3], axis=2), 1, 2)
    gb2_117 = jnp.pad(gb2_6, ((0, 0), (0, 0), (0, 0), (0, 5))).reshape(n_sb, 6, 3 * SEQ_LEN)
    db2_8 = jnp.pad(gb2_117, ((0, 0), (0, 2), (0, 11))).astype(jnp.bfloat16)

    g_zr = jnp.asarray(_BELIEF_G_ZR_NP, dtype=jnp.bfloat16)
    s_r5_t = jnp.asarray(_BELIEF_S_R5_T_NP, dtype=jnp.bfloat16)
    tile_mask = jnp.asarray(_BELIEF_TILE_MASK_NP, dtype=jnp.float32)

    denc_2d, dwt, dwb2, dws, dwr0, dwr1, dwr2 = _belief_sb_bwd_pallas(
        enc_2d,
        db1_16,
        db2_8,
        wt,
        wb2,
        ws,
        wr5[0],
        wr5[1],
        wr5[2],
        g_zr,
        s_r5_t,
        tile_mask,
        n_sb=n_sb,
        sb_tile=sb_tile,
        interpret=interpret,
    )
    d_enc_sb = denc_2d.reshape(n_sb, 128, W).astype(dt_enc.dtype)
    d_wr5_3d = jnp.stack([dwr0, dwr1, dwr2], axis=0)
    d_wr5 = (d_wr5_3d if wr5_is_3d else d_wr5_3d.reshape(3 * BELIEF_RANK, W)).astype(dt_wr5.dtype)
    return (
        d_enc_sb,
        dwt.astype(dt_wt.dtype),
        dwb2[0:3, :].astype(dt_w2w.dtype),
        dwb2[3:6, :].astype(dt_w2d.dtype),
        dws.astype(dt_ws.dtype),
        d_wr5,
    )


_belief_sb_proj_pallas_impl.defvjp(_belief_sb_proj_pallas_fwd, _belief_sb_proj_pallas_bwd)


def belief_heads_sb_proj_pallas(
    enc_sb: jax.Array,
    w_b1_tile: jax.Array,
    w_b2_wait: jax.Array,
    w_b2_danger: jax.Array,
    w_b1_seat: jax.Array,
    w_b1_red5: jax.Array,
    orig_B: int,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-HBM-read fused BeliefHeads projections `[n_sb, 128, W] -> (b1_raw, b2w_raw, b2d_raw)`."""
    return _belief_sb_proj_pallas_impl(
        enc_sb,
        w_b1_tile,
        w_b2_wait,
        w_b2_danger,
        w_b1_seat,
        w_b1_red5,
        int(orig_B),
        bool(interpret),
        bool(w_b1_red5.ndim == 3),
    )
