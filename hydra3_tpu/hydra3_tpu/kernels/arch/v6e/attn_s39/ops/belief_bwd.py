"""Packed 3-game BeliefHeads backward Pallas kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _belief_sb_bwd_pallas(
    enc_2d: jax.Array,  # [n_sb * 128, W] bf16
    db1_16x128: jax.Array,  # [n_sb, 16, 128] bf16 (pre-scaled by 1/sqrt(128))
    db2_8x128: jax.Array,  # [n_sb, 8, 128] bf16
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
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-HBM-read/write fused BeliefHeads backward directly on packed `enc_sb [n_sb, 128, W]`."""
    W = enc_2d.shape[1]
    n_tiles = n_sb // sb_tile
    m_tile = sb_tile * 128

    def _bwd_kernel(
        enc_ref,
        db1_ref,
        db2_ref,
        wt_ref,
        wb2_ref,
        ws_ref,
        wr0_ref,
        wr1_ref,
        wr2_ref,
        gzr_ref,
        sr5t_ref,
        tmask_ref,
        denc_out_ref,
        dwt_out,
        dwb2_out,
        dws_out,
        dwr0_out,
        dwr1_out,
        dwr2_out,
        dwt_acc,
        dwb2_acc,
        dws_acc,
        dwr0_acc,
        dwr1_acc,
        dwr2_acc,
        b1_t_buf,
        zones_buf,
        r5_0_buf,
        r5_1_buf,
        r5_2_buf,
        b1_seat_buf,
        b1_r5_0_buf,
        b1_r5_1_buf,
        b1_r5_2_buf,
        db1_t34_buf,
        db1_seat_buf,
        dr5_0_buf,
        dr5_1_buf,
        dr5_2_buf,
        d_zones_buf,
        d_r5_0_buf,
        d_r5_1_buf,
        d_r5_2_buf,
        d_chunk_buf,
        tmp_buf,
        dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwt_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwb2_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dws_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwr0_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwr1_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dwr2_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)

        wt = wt_ref[...]
        wb2 = wb2_ref[...]
        ws = ws_ref[...]
        wr0 = wr0_ref[...]
        wr1 = wr1_ref[...]
        wr2 = wr2_ref[...]
        gzr = gzr_ref[...]
        sr5t = sr5t_ref[...]
        tmask_b = tmask_ref[...] > 0.0

        # 1. Recompute tile/zone/red5 rank-128 activations in VMEM (zero saved HBM activations!)
        if sb_tile % 2 == 0:
            for p in range(sb_tile // 2):
                r0 = p * 256
                enc_2 = enc_ref[r0 : r0 + 256, :]
                b1_t_buf[r0 : r0 + 256, :] = lax.dot_general(
                    enc_2, wt, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
        else:
            for s in range(sb_tile):
                r0 = s * 128
                b1_t_buf[r0 : r0 + 128, :] = lax.dot_general(
                    enc_ref[r0 : r0 + 128, :],
                    wt,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)

        for s in range(sb_tile):
            r0 = s * 128
            enc_s = enc_ref[r0 : r0 + 128, :]
            zr_40 = lax.dot_general(
                gzr, enc_s, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            zones_buf[s * 16 : (s + 1) * 16, :] = zr_40[0:16, :]
            r5_0_buf[s * 8 : (s + 1) * 8, :] = zr_40[16:24, :]
            r5_1_buf[s * 8 : (s + 1) * 8, :] = zr_40[24:32, :]
            r5_2_buf[s * 8 : (s + 1) * 8, :] = zr_40[32:40, :]

            # Accumulate dw_b2_8w while enc_s is live (peak 6 VREGs)
            dwb2_acc[...] = dwb2_acc[...] + lax.dot_general(
                db2_ref[s, :, :],
                enc_s,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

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

        # 2. Bilinear B1 backward per superblock -> split into d_b1_t34, d_b1_seat, d_r5_0/1/2
        z128_bf = jnp.zeros((128, 128), dtype=jnp.bfloat16)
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
            db1_s = db1_ref[s, :, :]

            db1_seat_buf[s * 16 : (s + 1) * 16, :] = lax.dot_general(
                db1_s, b1_tile_128, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            db1_tile_bf = lax.dot_general(
                db1_s, b1_seat_s, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            dr5_24 = lax.dot_general(
                sr5t, db1_tile_bf, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            dr5_0_buf[s * 8 : (s + 1) * 8, :] = dr5_24[0:8, :]
            dr5_1_buf[s * 8 : (s + 1) * 8, :] = dr5_24[8:16, :]
            dr5_2_buf[s * 8 : (s + 1) * 8, :] = dr5_24[16:24, :]
            db1_t34_buf[r0 : r0 + 128, :] = jnp.where(tmask_b, db1_tile_bf, z128_bf)

        # 3. Zero-spill 128-col chunked weight gradient accumulations (peak <= 16 VREGs!)
        for c in range(0, W, 128):
            tmp_buf[...] = lax.dot_general(
                db1_t34_buf[...],
                enc_ref[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwt_acc[0:64, c : c + 128] = dwt_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwt_acc[64:128, c : c + 128] = dwt_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                db1_seat_buf[...],
                zones_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dws_acc[0:64, c : c + 128] = dws_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dws_acc[64:128, c : c + 128] = dws_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                dr5_0_buf[...],
                r5_0_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwr0_acc[0:64, c : c + 128] = dwr0_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwr0_acc[64:128, c : c + 128] = dwr0_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                dr5_1_buf[...],
                r5_1_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwr1_acc[0:64, c : c + 128] = dwr1_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwr1_acc[64:128, c : c + 128] = dwr1_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

            tmp_buf[...] = lax.dot_general(
                dr5_2_buf[...],
                r5_2_buf[:, c : c + 128],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dwr2_acc[0:64, c : c + 128] = dwr2_acc[0:64, c : c + 128] + tmp_buf[0:64, :]
            dwr2_acc[64:128, c : c + 128] = dwr2_acc[64:128, c : c + 128] + tmp_buf[64:128, :]

        # 4. Batched zone + red5 backprop -> [sb_tile * 16/8, W] bf16
        d_zones_buf[...] = lax.dot_general(
            db1_seat_buf[...], ws, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        d_r5_0_buf[...] = lax.dot_general(
            dr5_0_buf[...], wr0, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        d_r5_1_buf[...] = lax.dot_general(
            dr5_1_buf[...], wr1, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        d_r5_2_buf[...] = lax.dot_general(
            dr5_2_buf[...], wr2, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

        # 5. Assemble d_enc_sb [m_tile, W] bf16 in 128-col zero-spill chunks (SINGLE HBM write!)
        for s in range(sb_tile):
            r0 = s * 128
            db1_t34_s = db1_t34_buf[r0 : r0 + 128, :]
            db2_s = db2_ref[s, :, :]
            d_zr_40 = jnp.concatenate(
                [
                    d_zones_buf[s * 16 : (s + 1) * 16, :],
                    d_r5_0_buf[s * 8 : (s + 1) * 8, :],
                    d_r5_1_buf[s * 8 : (s + 1) * 8, :],
                    d_r5_2_buf[s * 8 : (s + 1) * 8, :],
                ],
                axis=0,
            )
            for c in range(0, W, 128):
                d_chunk_buf[...] = lax.dot_general(
                    db1_t34_s,
                    wt[:, c : c + 128],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                tmp_buf[...] = lax.dot_general(
                    db2_s,
                    wb2[:, c : c + 128],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                d_chunk_buf[0:64, :] = d_chunk_buf[0:64, :] + tmp_buf[0:64, :]
                d_chunk_buf[64:128, :] = d_chunk_buf[64:128, :] + tmp_buf[64:128, :]
                tmp_buf[...] = lax.dot_general(
                    gzr,
                    d_zr_40[:, c : c + 128],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                denc_out_ref[r0 : r0 + 64, c : c + 128] = (
                    d_chunk_buf[0:64, :] + tmp_buf[0:64, :]
                ).astype(jnp.bfloat16)
                denc_out_ref[r0 + 64 : r0 + 128, c : c + 128] = (
                    d_chunk_buf[64:128, :] + tmp_buf[64:128, :]
                ).astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            pairs = (
                (dwt_acc, dwt_out),
                (dwb2_acc, dwb2_out),
                (dws_acc, dws_out),
                (dwr0_acc, dwr0_out),
                (dwr1_acc, dwr1_out),
                (dwr2_acc, dwr2_out),
            )
            cps = [
                pltpu.make_async_copy(src_r, dst_r, dma_sem.at[idx])
                for idx, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in cps:
                cp.start()
            for cp in cps:
                cp.wait()

    scratch = (
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((128, W), jnp.float32),
        pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, 128), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 16, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((sb_tile * 8, W), jnp.bfloat16),
        pltpu.VMEM((128, 128), jnp.float32),
        pltpu.VMEM((128, 128), jnp.float32),
        pltpu.SemaphoreType.DMA((6,)),
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_belief_sb_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_sb * 128, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
            jax.ShapeDtypeStruct((128, W), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_tile, 16, 128), lambda i: (i, 0, 0)),
            pl.BlockSpec((sb_tile, 8, 128), lambda i: (i, 0, 0)),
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
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(
        enc_2d,
        db1_16x128,
        db2_8x128,
        w_b1_tile,
        w_b2_8w,
        w_b1_seat,
        w_r5_0,
        w_r5_1,
        w_r5_2,
        g_zr,
        s_r5_t,
        tile_mask,
    )
