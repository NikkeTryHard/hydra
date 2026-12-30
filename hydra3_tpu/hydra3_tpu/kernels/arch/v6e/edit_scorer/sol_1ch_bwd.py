from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _fast_sigmoid_tanh,
    _make_sg_block_masks_8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_common import (
    _G_SUB_SB,
    _K_HALF,
    _R_DESC_HALF,
    _build_tpe_with_sg_and_sh35,
    _decode_half_compact_sb,
    _expand_half_with_shared35_into_mboth,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_fwd import _run_l1_half_fwd


def _run_l2_and_l1_bwd_half(
    h1_t_ref,
    dsilu_a_ref,
    dy_8xnc_ref,
    mid_t_buf,
    dv_t_buf,
    dh1_t_buf,
    da_buf,
    wmid_ref,
    bmid_t_ref,
    wout_t_ref,
    dwmid_acc,
    dbmid_t_acc,
    dwout_t_acc,
    *,
    n_cand_half: int,
    W: int,
) -> None:
    """Layer-2 FWD+BWD with fused VPU `w_out`/`b_mid` grads -> `da_buf [n_cand_half, W]` bf16."""
    dot_kw = {"preferred_element_type": jnp.float32}
    h1_t_v = h1_t_ref[...]
    mid_t_buf[...] = lax.dot_general(
        wmid_ref[...], h1_t_v, (((1,), (0,)), ((), ())), **dot_kw
    ).astype(jnp.bfloat16)

    for c0 in range(0, n_cand_half, 128):
        dy_8 = dy_8xnc_ref[:, c0 : c0 + 128]
        dy_64 = jnp.concatenate([dy_8, dy_8, dy_8, dy_8, dy_8, dy_8, dy_8, dy_8], axis=0)
        for w0 in range(0, W, 64):
            v64 = (
                mid_t_buf[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                + h1_t_ref[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                + bmid_t_ref[w0 : w0 + 64, :]
            )
            sig = _fast_sigmoid_tanh(v64)
            h2_bf = (v64 * sig).astype(jnp.bfloat16).astype(jnp.float32)
            dsilu_v = (sig * (1.0 + v64 * (1.0 - sig))).astype(jnp.bfloat16).astype(jnp.float32)
            dwout_t_acc[w0 : w0 + 64, :] = dwout_t_acc[w0 : w0 + 64, :] + h2_bf * dy_64
            dv_64 = (dy_64 * wout_t_ref[w0 : w0 + 64, :]) * dsilu_v
            dbmid_t_acc[w0 : w0 + 64, :] = dbmid_t_acc[w0 : w0 + 64, :] + dv_64
            dv_t_buf[w0 : w0 + 64, c0 : c0 + 128] = dv_64.astype(jnp.bfloat16)

    dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
        dv_t_buf[...], h1_t_v, (((1,), (1,)), ((), ())), **dot_kw
    )
    dh1_t_buf[...] = lax.dot_general(
        wmid_ref[...], dv_t_buf[...], (((0,), (0,)), ((), ())), **dot_kw
    )

    # Transpose `(dh1_t + dv_t)` [W, n_cand_half] -> [n_cand_half, W] (12 BF16 XLUs = 0.42 us)
    # and multiply by cached `dsilu_a` into `da_buf`.
    for r0 in range(0, n_cand_half, 128):
        for c0 in range(0, W, 128):
            dh1_128 = dh1_t_buf[c0 : c0 + 128, r0 : r0 + 128] + dv_t_buf[
                c0 : c0 + 128, r0 : r0 + 128
            ].astype(jnp.float32)
            dh1_t_128 = jnp.swapaxes(dh1_128, 0, 1)
            da_buf[r0 : r0 + 128, c0 : c0 + 128] = (
                dh1_t_128 * dsilu_a_ref[r0 : r0 + 128, c0 : c0 + 128].astype(jnp.float32)
            ).astype(jnp.bfloat16)


def _edit_scorer_actor1ch_sol_bwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] bf16
    desc_lo: jax.Array,  # [n_tiles, 4, 8, 128] u32
    desc_hi: jax.Array,  # [n_tiles, 4, 8, 128] u32
    tile_has_hi: jax.Array,  # [n_tiles] i32 (SMEM)
    h1_lo_t: jax.Array,  # [n_tiles, W, n_cand_half] bf16 (saved from train _fwd!)
    dsilu_lo: jax.Array,  # [n_tiles, n_cand_half, W] bf16 (saved from train _fwd!)
    dy_lo_8: jax.Array,  # [n_tiles, 8, n_cand_half] f32
    dy_hi_8: jax.Array,  # [n_tiles, 8, n_cand_half] f32
    w_tpe: jax.Array,  # [2*W, W] bf16
    w_sg: jax.Array,  # [2*W, W] bf16
    w_mid: jax.Array,  # [W, W] bf16
    b_mid_t: jax.Array,  # [W, 128] f32
    sh_blk_6x8: jax.Array,  # [6, 8, W] bf16
    w_out_t: jax.Array,  # [W, 128] f32
    *,
    n_sub: int,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    sb_tile = 2 * n_sub
    n_sb, _, W = enc_sb.shape
    n_tiles = n_sb // sb_tile
    n_cand_half = n_sub * _G_SUB_SB * _K_HALF
    n_tok = sb_tile * 128
    n_sg = sb_tile * 24

    def _kernel(*args):
        (
            enc_ref,
            dlo_ref,
            dhi_ref,
            has_hi_smem,
            h1_lo_t_ref,
            dsilu_lo_ref,
            dylo_ref,
            dyhi_ref,
            wtpe_ref,
            wsg_ref,
            wmid_ref,
            bmid_t_ref,
            sh_blk_ref,
            wout_t_ref,
        ) = args[0:14]
        (
            denc_out,
            dwtpe_out,
            dwsg_out,
            dwmid_out,
            dbmid_t_out,
            dsh_blk_out,
            dwout_t_out,
        ) = args[14:21]
        (
            tpe_buf,
            sg_raw_buf,
            meta_buf,
            tr_buf,
            mboth_buf,
            da_buf,
            hi_h1_t_buf,
            hi_dsilu_buf,
            mid_t_buf,
            dv_t_buf,
            dh1_t_buf,
            dwtpe_acc,
            dwsg_acc,
            dwmid_acc,
            dbmid_t_acc,
            dsh_blk_acc,
            dwout_t_acc,
        ) = args[21:38]
        assert len(args) == 38

        dot_kw = {"preferred_element_type": jnp.float32}
        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            dwtpe_acc[...] = jnp.zeros((2 * W, W), dtype=jnp.float32)
            dwsg_acc[...] = jnp.zeros((2 * W, W), dtype=jnp.float32)
            dwmid_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)
            dbmid_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dsh_blk_acc[...] = jnp.zeros((6, 8, W), dtype=jnp.float32)
            dwout_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)

        has_hi = has_hi_smem[bi]
        r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        m_sh0 = r8 >= 5
        m_sh2 = (r8 >= 2) & (r8 <= 6)
        m_sh3 = (r8 >= 1) & (r8 <= 5)
        z8_bf = jnp.zeros((8, 128), dtype=jnp.bfloat16)
        z8_f32 = jnp.zeros((8, 128), dtype=jnp.float32)

        def _accum_dsh_f32(dt_b_f32: jax.Array) -> None:
            """Accumulate all 35 folded `shared_35` rows in exact FP32 directly from `dt_b`."""
            for c in range(0, W, 128):
                dsh_blk_acc[0, :, c : c + 128] = dsh_blk_acc[0, :, c : c + 128] + jnp.where(
                    m_sh0, dt_b_f32[112:120, c : c + 128], z8_f32
                )
                dsh_blk_acc[1, :, c : c + 128] = (
                    dsh_blk_acc[1, :, c : c + 128] + dt_b_f32[120:128, c : c + 128]
                )
                dsh_blk_acc[2, :, c : c + 128] = dsh_blk_acc[2, :, c : c + 128] + jnp.where(
                    m_sh2, dt_b_f32[128 + 32 : 128 + 40, c : c + 128], z8_f32
                )
                dsh_blk_acc[3, :, c : c + 128] = dsh_blk_acc[3, :, c : c + 128] + jnp.where(
                    m_sh3, dt_b_f32[128 + 72 : 128 + 80, c : c + 128], z8_f32
                )
                dsh_blk_acc[4, :, c : c + 128] = (
                    dsh_blk_acc[4, :, c : c + 128] + dt_b_f32[128 + 112 : 128 + 120, c : c + 128]
                )
                dsh_blk_acc[5, :, c : c + 128] = (
                    dsh_blk_acc[5, :, c : c + 128] + dt_b_f32[128 + 120 : 128 + 128, c : c + 128]
                )

        # 1. Rare K=16..31 half (~9% of tiles): remat tpe + hi L1/L2 BWD -> write dt_hi into tpe_buf!
        @pl.when(has_hi != 0)
        def _bwd_hi():
            _build_tpe_with_sg_and_sh35(
                enc_ref,
                wtpe_ref,
                wsg_ref,
                sh_blk_ref,
                tpe_buf,
                sg_raw_buf,
                da_buf,
                sb_tile=sb_tile,
                W=W,
            )
            _decode_half_compact_sb(dhi_ref, meta_buf, n_cand_half=n_cand_half)
            _expand_half_with_shared35_into_mboth(
                meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half
            )
            _run_l1_half_fwd(
                tpe_buf,
                mboth_buf,
                da_buf,
                hi_h1_t_buf,
                hi_dsilu_buf,
                sb_tile=sb_tile,
                n_cand_half=n_cand_half,
                W=W,
            )
            _run_l2_and_l1_bwd_half(
                hi_h1_t_buf,
                hi_dsilu_buf,
                dyhi_ref,
                mid_t_buf,
                dv_t_buf,
                dh1_t_buf,
                da_buf,
                wmid_ref,
                bmid_t_ref,
                wout_t_ref,
                dwmid_acc,
                dbmid_t_acc,
                dwout_t_acc,
                n_cand_half=n_cand_half,
                W=W,
            )
            for b in range(sb_tile):
                dt_b = lax.dot_general(
                    mboth_buf[b * 48 : (b + 1) * 48, :],
                    da_buf[b * 48 : (b + 1) * 48, :],
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                _accum_dsh_f32(dt_b)
                dt_bf = dt_b.astype(jnp.bfloat16)
                tpe_buf[b * 128 : (b + 1) * 128, 0:W] = dt_bf[0:128, :]
                tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W] = dt_bf[128:256, :]

        # 2. Common K=0..15 half (ZERO Phase-1 remat! Uses saved h1_lo_t + dsilu_lo!)
        _run_l2_and_l1_bwd_half(
            h1_lo_t_ref,
            dsilu_lo_ref,
            dylo_ref,
            mid_t_buf,
            dv_t_buf,
            dh1_t_buf,
            da_buf,
            wmid_ref,
            bmid_t_ref,
            wout_t_ref,
            dwmid_acc,
            dbmid_t_acc,
            dwout_t_acc,
            n_cand_half=n_cand_half,
            W=W,
        )
        _decode_half_compact_sb(dlo_ref, meta_buf, n_cand_half=n_cand_half)
        _expand_half_with_shared35_into_mboth(meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half)

        @pl.when(has_hi == 0)
        def _scatter_lo_overwrite():
            for b in range(sb_tile):
                dt_b = lax.dot_general(
                    mboth_buf[b * 48 : (b + 1) * 48, :],
                    da_buf[b * 48 : (b + 1) * 48, :],
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                _accum_dsh_f32(dt_b)
                dt_bf = dt_b.astype(jnp.bfloat16)
                tpe_buf[b * 128 : (b + 1) * 128, 0:W] = dt_bf[0:128, :]
                tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W] = dt_bf[128:256, :]
                o = b * 24
                sg_raw_buf[o : o + 8, :] = enc_ref[b, 32:40, :]
                sg_raw_buf[o + 8 : o + 16, :] = enc_ref[b, 72:80, :]
                sg_raw_buf[o + 16 : o + 24, :] = enc_ref[b, 112:120, :]

        @pl.when(has_hi != 0)
        def _scatter_lo_add():
            for b in range(sb_tile):
                dt_b = lax.dot_general(
                    mboth_buf[b * 48 : (b + 1) * 48, :],
                    da_buf[b * 48 : (b + 1) * 48, :],
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                _accum_dsh_f32(dt_b)
                tpe_buf[b * 128 : (b + 1) * 128, 0:W] = (
                    tpe_buf[b * 128 : (b + 1) * 128, 0:W].astype(jnp.float32) + dt_b[0:128, :]
                ).astype(jnp.bfloat16)
                tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W] = (
                    tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W].astype(jnp.float32)
                    + dt_b[128:256, :]
                ).astype(jnp.bfloat16)

        # 3. Extract seat/glob & zero seat/glob + all 35 folded `shared_35` rows (exact 0 leakage!)
        m_seat_8, m_glob_8, _ = _make_sg_block_masks_8()

        # Reuse dead `da_buf[0:n_sg]` for d_seat and `hi_dsilu_buf[0:n_sg]` for d_glob
        for b in range(sb_tile):
            r_sb = b * 128
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                ms = m_seat_8[blk]
                mg = m_glob_8[blk]
                msg = ms | mg
                for c in range(0, W, 128):
                    v = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128]
                    da_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(ms, v, z8_bf)
                    hi_dsilu_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(
                        mg, v, z8_bf
                    )
                    z_mask = (msg | m_sh0) if blk == 2 else msg
                    tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128] = jnp.where(
                        z_mask, z8_bf, v
                    )
            for c in range(0, W, 128):
                tpe_buf[r_sb + 120 : r_sb + 128, c : c + 128] = z8_bf
                v2 = tpe_buf[r_sb + 32 : r_sb + 40, W + c : W + c + 128]
                tpe_buf[r_sb + 32 : r_sb + 40, W + c : W + c + 128] = jnp.where(m_sh2, z8_bf, v2)
                v3 = tpe_buf[r_sb + 72 : r_sb + 80, W + c : W + c + 128]
                tpe_buf[r_sb + 72 : r_sb + 80, W + c : W + c + 128] = jnp.where(m_sh3, z8_bf, v3)
                tpe_buf[r_sb + 112 : r_sb + 120, W + c : W + c + 128] = z8_bf
                tpe_buf[r_sb + 120 : r_sb + 128, W + c : W + c + 128] = z8_bf

        # 4. Backprop token & seat/glob projections -> dwtpe, dwsg, denc_out
        dwtpe_acc[...] = dwtpe_acc[...] + lax.dot_general(
            tpe_buf[...], enc_ref[...].reshape(n_tok, W), (((0,), (0,)), ((), ())), **dot_kw
        )
        dsg_all = jnp.concatenate([da_buf[0:n_sg, :], hi_dsilu_buf[0:n_sg, :]], axis=1)
        dwsg_acc[...] = dwsg_acc[...] + lax.dot_general(
            dsg_all, sg_raw_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        denc_out[...] = (
            lax.dot_general(tpe_buf[...], wtpe_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            .astype(jnp.bfloat16)
            .reshape(sb_tile, 128, W)
        )
        da_buf[0:n_sg, :] = lax.dot_general(
            dsg_all, wsg_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(jnp.bfloat16)
        for b in range(sb_tile):
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                msg = m_seat_8[blk] | m_glob_8[blk]
                for c in range(0, W, 128):
                    d_sg_v = da_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                    d_enc_v = denc_out[b, off_sb : off_sb + 8, c : c + 128]
                    denc_out[b, off_sb : off_sb + 8, c : c + 128] = jnp.where(msg, d_sg_v, d_enc_v)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtpe_out[...] = dwtpe_acc[...]
            dwsg_out[...] = dwsg_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_t_out[...] = dbmid_t_acc[...]
            dsh_blk_out[...] = dsh_blk_acc[...]
            dwout_t_out[...] = dwout_t_acc[...]

    in_specs = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec((None, W, n_cand_half), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_cand_half, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
        pl.BlockSpec((6, 8, W), lambda bi: (0, 0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
    ]
    out_shapes = (
        jax.ShapeDtypeStruct((n_sb, 128, W), jnp.bfloat16),
        jax.ShapeDtypeStruct((2 * W, W), jnp.float32),
        jax.ShapeDtypeStruct((2 * W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
        jax.ShapeDtypeStruct((6, 8, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
    )
    out_specs = (
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
        pl.BlockSpec((6, 8, W), lambda bi: (0, 0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
    )
    h1_rows = max(n_cand_half, 2 * n_sg)
    scratch = (
        pltpu.VMEM((n_tok, 2 * W), jnp.bfloat16),  # tpe_buf
        pltpu.VMEM((n_sg, W), jnp.bfloat16),  # sg_raw_buf
        pltpu.VMEM((2, _R_DESC_HALF, 128), jnp.uint32),  # meta_buf
        pltpu.VMEM((2, 128, 128), jnp.uint32),  # tr_buf
        pltpu.VMEM((n_cand_half, 256), jnp.bfloat16),  # mboth_buf
        pltpu.VMEM((h1_rows, W), jnp.bfloat16),  # da_buf
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),  # hi_h1_t_buf
        pltpu.VMEM((n_cand_half, W), jnp.bfloat16),  # hi_dsilu_buf
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),  # mid_t_buf
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),  # dv_t_buf
        pltpu.VMEM((W, n_cand_half), jnp.float32),  # dh1_t_buf
        pltpu.VMEM((2 * W, W), jnp.float32),  # dwtpe_acc
        pltpu.VMEM((2 * W, W), jnp.float32),  # dwsg_acc
        pltpu.VMEM((W, W), jnp.float32),  # dwmid_acc
        pltpu.VMEM((W, 128), jnp.float32),  # dbmid_t_acc
        pltpu.VMEM((6, 8, W), jnp.float32),  # dsh_blk_acc
        pltpu.VMEM((W, 128), jnp.float32),  # dwout_t_acc
    )
    interp_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"hydra_es_sol1ch_bwd_s{n_sub}",
        out_shape=out_shapes,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(("arbitrary",), interpret=interpret),
        interpret=interp_arg,
    )(
        enc_sb,
        desc_lo,
        desc_hi,
        tile_has_hi,
        h1_lo_t,
        dsilu_lo,
        dy_lo_8,
        dy_hi_8,
        w_tpe,
        w_sg,
        w_mid,
        b_mid_t,
        sh_blk_6x8,
        w_out_t,
    )
