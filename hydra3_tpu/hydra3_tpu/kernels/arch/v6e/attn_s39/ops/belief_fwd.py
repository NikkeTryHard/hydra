"""Packed 3-game BeliefHeads forward Pallas kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _belief_sb_fwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    w_b1_tile: jax.Array,  # [128, W] bf16
    w_b2_8w: jax.Array,  # [8, W] bf16
    w_b1_seat: jax.Array,  # [128, W] bf16
    w_r5_0: jax.Array,  # [128, W] bf16
    w_r5_1: jax.Array,  # [128, W] bf16
    w_r5_2: jax.Array,  # [128, W] bf16
    g_zr: jax.Array,  # [40, 128] bf16
    s_r5_t: jax.Array,  # [24, 128] bf16
    tile_mask: jax.Array,  # [128, 128] f32
    *,
    n_sb: int,
    sb_tile: int,
    inv_sqrt_r: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Single-HBM-read fused BeliefHeads forward directly on packed `enc_sb [n_sb, 128, W]`."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _fwd_kernel(
        enc_ref,
        wt_ref,
        wb2_ref,
        ws_ref,
        wr0_ref,
        wr1_ref,
        wr2_ref,
        gzr_ref,
        sr5t_ref,
        tmask_ref,
        b1_out_ref,
        b2_out_ref,
        b1_t_buf,
        zones_buf,
        r5_0_buf,
        r5_1_buf,
        r5_2_buf,
        b1_seat_buf,
        b1_r5_0_buf,
        b1_r5_1_buf,
        b1_r5_2_buf,
    ):
        wt = wt_ref[...]
        wb2 = wb2_ref[...]
        ws = ws_ref[...]
        wr0 = wr0_ref[...]
        wr1 = wr1_ref[...]
        wr2 = wr2_ref[...]
        gzr = gzr_ref[...]
        sr5t = sr5t_ref[...]
        tmask_b = tmask_ref[...] > 0.0

        # 1. Tile B1 + B2 projections in full 256-row MXU tiles (reads enc_ref ONCE from VMEM!)
        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                r0 = p * 256
                enc_2 = enc_ref[r0 : r0 + 256, :]
                b1_t_buf[r0 : r0 + 256, :] = lax.dot_general(
                    enc_2, wt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                b2_2 = lax.dot_general(
                    wb2, enc_2, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                b2_out_ref[2 * p, :, :] = b2_2[:, 0:128]
                b2_out_ref[2 * p + 1, :, :] = b2_2[:, 128:256]
        else:
            for s in range(sb_tile):
                r0 = s * 128
                enc_s = enc_ref[r0 : r0 + 128, :]
                b1_t_buf[r0 : r0 + 128, :] = lax.dot_general(
                    enc_s, wt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                b2_out_ref[s, :, :] = lax.dot_general(
                    wb2, enc_s, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )

        # 2. Extract 12 zone + 9 red5 tokens per superblock via static binary G_zr [40, 128]
        for s in range(sb_tile):
            r0 = s * 128
            zr_40 = lax.dot_general(
                gzr,
                enc_ref[r0 : r0 + 128, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).astype(jnp.bfloat16)
            zones_buf[s * 16 : (s + 1) * 16, :] = zr_40[0:16, :]
            r5_0_buf[s * 8 : (s + 1) * 8, :] = zr_40[16:24, :]
            r5_1_buf[s * 8 : (s + 1) * 8, :] = zr_40[24:32, :]
            r5_2_buf[s * 8 : (s + 1) * 8, :] = zr_40[32:40, :]

        # 3. Batched zone + red5 rank-128 projections across entire tile
        b1_seat_buf[...] = lax.dot_general(
            zones_buf[...], ws, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_0_buf[...] = lax.dot_general(
            r5_0_buf[...], wr0, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_1_buf[...] = lax.dot_general(
            r5_1_buf[...], wr1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        b1_r5_2_buf[...] = lax.dot_general(
            r5_2_buf[...], wr2, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        # 4. Place red5 into contiguous slots (34..36, 73..75, 112..114) and run bilinear B1 dot
        for s in range(sb_tile):
            r0 = s * 128
            r5_24 = jnp.concatenate(
                [
                    b1_r5_0_buf[s * 8 : (s + 1) * 8, :],
                    b1_r5_1_buf[s * 8 : (s + 1) * 8, :],
                    b1_r5_2_buf[s * 8 : (s + 1) * 8, :],
                ],
                axis=0,
            )
            r5_placed = lax.dot_general(
                sr5t, r5_24, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            b1_tile_128 = jnp.where(tmask_b, b1_t_buf[r0 : r0 + 128, :], r5_placed)
            b1_seat_s = b1_seat_buf[s * 16 : (s + 1) * 16, :]
            b1_out_ref[s, :, :] = (
                lax.dot_general(
                    b1_seat_s,
                    b1_tile_128,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                * inv_sqrt_r
            )

    scratch = (
        pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _fwd_kernel,
        name="hydra_belief_sb_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_sb, 16, 128), jnp.float32),
            jax.ShapeDtypeStruct((n_sb, 8, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((128, W), lambda i: (0, 0)),
            pl.BlockSpec((40, 128), lambda i: (0, 0)),
            pl.BlockSpec((24, 128), lambda i: (0, 0)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((sb_tile, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((sb_tile, 8, 128), lambda i: (i, 0, 0)),
        ),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(enc_2d, w_b1_tile, w_b2_8w, w_b1_seat, w_r5_0, w_r5_1, w_r5_2, g_zr, s_r5_t, tile_mask)
