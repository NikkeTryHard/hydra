from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _fast_sigmoid_tanh,
    _make_sg_block_masks_8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_common import (
    _G_SUB_SB,
    _K_HALF,
    _R_DESC_HALF,
    _sum8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_common import (
    _accum_dsh_and_dbsc_f32_v73,
    _build_tpe_with_sg_and_sh37_v73,
    _decode_half_compact_sb_v73,
    _expand_half_with_shared37_into_mboth,
    _extract_sg_and_zero_dead_v73,
    _sum_sublanes_8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.sol_1ch_v73_fwd import _run_l1_half_fwd_v73


def _run_l2_and_l1_bwd_half_v73(
    h1_t_ref,
    aux_ref,
    rstd_8_ref,
    ah_col_buf,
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
    pre_rmsnorm: bool,
    fp32_head: bool,
) -> None:
    """Layer-2 FWD+BWD + optional FP32 head & lane-local Pre-RMSNorm L1 BWD -> `da_buf` bf16."""
    dot_kw = {"preferred_element_type": jnp.float32}
    h1_t_v = h1_t_ref[...]
    mid_t_buf[...] = lax.dot_general(
        wmid_ref[...], h1_t_v, (((1,), (0,)), ((), ())), **dot_kw
    ).astype(jnp.bfloat16)

    for c0 in range(0, n_cand_half, 128):
        dy_8 = dy_8xnc_ref[:, c0 : c0 + 128]
        dy_64 = jnp.concatenate([dy_8] * 8, axis=0)
        for w0 in range(0, W, 64):
            v64 = (
                mid_t_buf[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                + h1_t_ref[w0 : w0 + 64, c0 : c0 + 128].astype(jnp.float32)
                + bmid_t_ref[w0 : w0 + 64, :]
            )
            sig = _fast_sigmoid_tanh(v64)
            h2_f = v64 * sig
            dsilu_v = sig * (1.0 + v64 * (1.0 - sig))
            if not fp32_head:
                h2_f = h2_f.astype(jnp.bfloat16).astype(jnp.float32)
                dsilu_v = dsilu_v.astype(jnp.bfloat16).astype(jnp.float32)
            dwout_t_acc[w0 : w0 + 64, :] = dwout_t_acc[w0 : w0 + 64, :] + h2_f * dy_64
            dv_64 = (dy_64 * wout_t_ref[w0 : w0 + 64, :]) * dsilu_v
            dbmid_t_acc[w0 : w0 + 64, :] = dbmid_t_acc[w0 : w0 + 64, :] + dv_64
            dv_t_buf[w0 : w0 + 64, c0 : c0 + 128] = dv_64.astype(jnp.bfloat16)

    dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
        dv_t_buf[...], h1_t_v, (((1,), (1,)), ((), ())), **dot_kw
    )
    dh1_t_buf[...] = lax.dot_general(
        wmid_ref[...], dv_t_buf[...], (((0,), (0,)), ((), ())), **dot_kw
    )

    if pre_rmsnorm:
        inv_w = jnp.float32(1.0 / float(W))
        for c0 in range(0, n_cand_half, 128):
            for w0 in range(0, W, 128):
                ah_col_buf[w0 : w0 + 128, :] = jnp.swapaxes(
                    aux_ref[c0 : c0 + 128, w0 : w0 + 128], 0, 1
                )
            dot_8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for w0 in range(0, W, 64):
                dh1_64 = dh1_t_buf[w0 : w0 + 64, c0 : c0 + 128] + dv_t_buf[
                    w0 : w0 + 64, c0 : c0 + 128
                ].astype(jnp.float32)
                ah_64 = ah_col_buf[w0 : w0 + 64, :].astype(jnp.float32)
                sig_ah = _fast_sigmoid_tanh(ah_64)
                dah_64 = dh1_64 * (sig_ah * (1.0 + ah_64 * (1.0 - sig_ah)))
                dh1_t_buf[w0 : w0 + 64, c0 : c0 + 128] = dah_64
                dot_8 = dot_8 + _sum8(dah_64 * ah_64)
            cbar_8 = _sum_sublanes_8(dot_8) * inv_w
            cbar_64 = jnp.concatenate([cbar_8] * 8, axis=0)
            rstd_8 = rstd_8_ref[:, c0 : c0 + 128]
            rstd_64 = jnp.concatenate([rstd_8] * 8, axis=0)
            for w0 in range(0, W, 64):
                dah_64 = dh1_t_buf[w0 : w0 + 64, c0 : c0 + 128]
                ah_64 = ah_col_buf[w0 : w0 + 64, :].astype(jnp.float32)
                da_64 = rstd_64 * (dah_64 - ah_64 * cbar_64)
                dv_t_buf[w0 : w0 + 64, c0 : c0 + 128] = da_64.astype(jnp.bfloat16)
            for w0 in range(0, W, 128):
                da_buf[c0 : c0 + 128, w0 : w0 + 128] = jnp.swapaxes(
                    dv_t_buf[w0 : w0 + 128, c0 : c0 + 128], 0, 1
                )
    else:
        for r0 in range(0, n_cand_half, 128):
            for c0 in range(0, W, 128):
                dh1_128 = dh1_t_buf[c0 : c0 + 128, r0 : r0 + 128] + dv_t_buf[
                    c0 : c0 + 128, r0 : r0 + 128
                ].astype(jnp.float32)
                dh1_t_128 = jnp.swapaxes(dh1_128, 0, 1)
                da_buf[r0 : r0 + 128, c0 : c0 + 128] = (
                    dh1_t_128 * aux_ref[r0 : r0 + 128, c0 : c0 + 128].astype(jnp.float32)
                ).astype(jnp.bfloat16)


def _edit_scorer_actor1ch_sol_v73_bwd_pallas(
    enc_sb: jax.Array,
    desc_lo: jax.Array,
    desc_hi: jax.Array,
    tile_has_hi: jax.Array,
    h1_lo_t: jax.Array,
    aux_lo: jax.Array,
    dy_lo_8: jax.Array,
    dy_hi_8: jax.Array,
    w_tpe: jax.Array,
    w_sg: jax.Array,
    w_mid: jax.Array,
    b_mid_t: jax.Array,
    b_scorer_8: jax.Array,
    sh_blk_6x8: jax.Array,
    w_out_t: jax.Array,
    *,
    n_sub: int,
    has_v73: bool,
    pre_rmsnorm: bool,
    fp32_head: bool,
    rms_eps: float,
    rstd_lo_8: jax.Array | None = None,
    cf_lo: jax.Array | None = None,
    cf_hi: jax.Array | None = None,
    w_cf_t: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, ...]:
    sb_tile = 2 * n_sub
    n_sb, _, W = enc_sb.shape
    n_tiles = n_sb // sb_tile
    n_cand_half = n_sub * _G_SUB_SB * _K_HALF
    n_tok = sb_tile * 128
    n_sg = sb_tile * 24
    w_sg_rows = 3 * W if has_v73 else 2 * W
    assert w_sg.shape == (w_sg_rows, W), f"w_sg {w_sg.shape} != {(w_sg_rows, W)}"
    if pre_rmsnorm:
        assert rstd_lo_8 is not None
    if has_v73:
        assert cf_lo is not None and cf_hi is not None and w_cf_t is not None

    def _kernel(*args):
        (
            enc_ref,
            dlo_ref,
            dhi_ref,
            has_hi_smem,
            h1_lo_t_ref,
            aux_lo_ref,
            dylo_ref,
            dyhi_ref,
            wtpe_ref,
            wsg_ref,
            wmid_ref,
            bmid_t_ref,
            bsc_8_ref,
            sh_blk_ref,
            wout_t_ref,
        ) = args[0:15]
        pos = 15
        rstd_lo_8_ref = args[pos] if pre_rmsnorm else None
        pos += 1 if pre_rmsnorm else 0
        if has_v73:
            cf_lo_ref, cf_hi_ref, wcf_t_ref = args[pos : pos + 3]
            pos += 3
        else:
            cf_lo_ref = cf_hi_ref = wcf_t_ref = None

        (
            denc_out,
            dwtpe_out,
            dwsg_out,
            dwmid_out,
            dbmid_t_out,
            dbsc_8_out,
            dsh_blk_out,
            dwout_t_out,
        ) = args[pos : pos + 8]
        pos += 8
        dwcf_t_out = args[pos] if has_v73 else None
        pos += 1 if has_v73 else 0

        (
            tpe_buf,
            sg_raw_buf,
            meta_buf,
            tr_buf,
            mboth_buf,
            da_buf,
            hi_h1_t_buf,
            hi_aux_buf,
            mid_t_buf,
            dv_t_buf,
            dh1_t_buf,
            dwtpe_acc,
            dwsg_acc,
            dwmid_acc,
            dbmid_t_acc,
            dbsc_acc,
            dsh_blk_acc,
            dwout_t_acc,
        ) = args[pos : pos + 18]
        pos += 18
        if has_v73:
            hero_tmp_buf, dwcf_t_acc = args[pos : pos + 2]
            pos += 2
        else:
            hero_tmp_buf = dwcf_t_acc = None
        if pre_rmsnorm:
            hi_rstd_8_buf, rstd_stage_buf, ah_col_buf = args[pos : pos + 3]
            pos += 3
        else:
            hi_rstd_8_buf = rstd_stage_buf = ah_col_buf = None
        assert pos == len(args)

        dot_kw = {"preferred_element_type": jnp.float32}
        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            dwtpe_acc[...] = jnp.zeros((2 * W, W), dtype=jnp.float32)
            dwsg_acc[...] = jnp.zeros((w_sg_rows, W), dtype=jnp.float32)
            dwmid_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)
            dbmid_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dbsc_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_blk_acc[...] = jnp.zeros((6, 8, W), dtype=jnp.float32)
            dwout_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            if has_v73:
                dwcf_t_acc[...] = jnp.zeros((_CAND_FEAT_COLS, W), dtype=jnp.float32)

        has_hi = has_hi_smem[bi]
        m_seat_8, m_glob_8, _ = _make_sg_block_masks_8()
        r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        m_sh0 = r8 >= 5
        m_sh2 = (r8 >= 2) & (r8 <= 6)
        m_sh3 = (r8 >= 1) & (r8 <= 5)
        z8_bf = jnp.zeros((8, 128), dtype=jnp.bfloat16)
        z8_f32 = jnp.zeros((8, 128), dtype=jnp.float32)

        # 1. Rare K=16..31 half (~9% of tiles): remat tpe + hi L1/L2 BWD -> write dt_hi into tpe_buf
        @pl.when(has_hi != 0)
        def _bwd_hi():
            _build_tpe_with_sg_and_sh37_v73(
                enc_ref,
                wtpe_ref,
                wsg_ref,
                bsc_8_ref,
                sh_blk_ref,
                tpe_buf,
                sg_raw_buf,
                da_buf,
                hero_tmp_buf,
                sb_tile=sb_tile,
                W=W,
                has_v73=has_v73,
            )
            _decode_half_compact_sb_v73(dhi_ref, meta_buf, n_cand_half=n_cand_half, has_v73=has_v73)
            _expand_half_with_shared37_into_mboth(
                meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half, has_v73=has_v73
            )
            _run_l1_half_fwd_v73(
                tpe_buf,
                mboth_buf,
                da_buf,
                hi_h1_t_buf,
                hi_aux_buf,
                rstd_stage_buf,
                hi_rstd_8_buf,
                cf_hi_ref,
                wcf_t_ref,
                sb_tile=sb_tile,
                n_cand_half=n_cand_half,
                W=W,
                has_v73=has_v73,
                pre_rmsnorm=pre_rmsnorm,
                rms_eps=rms_eps,
            )
            _run_l2_and_l1_bwd_half_v73(
                hi_h1_t_buf,
                hi_aux_buf,
                hi_rstd_8_buf,
                ah_col_buf,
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
                pre_rmsnorm=pre_rmsnorm,
                fp32_head=fp32_head,
            )
            if has_v73:
                dwcf_t_acc[...] = dwcf_t_acc[...] + lax.dot_general(
                    cf_hi_ref[...], da_buf[0:n_cand_half, :], (((0,), (0,)), ((), ())), **dot_kw
                )
            for b in range(sb_tile):
                dt_b = lax.dot_general(
                    mboth_buf[b * 48 : (b + 1) * 48, :],
                    da_buf[b * 48 : (b + 1) * 48, :],
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                _accum_dsh_and_dbsc_f32_v73(
                    dt_b, dsh_blk_acc, dbsc_acc, m_glob_8, m_sh0, m_sh2, m_sh3, z8_f32, W=W
                )
                dt_bf = dt_b.astype(jnp.bfloat16)
                tpe_buf[b * 128 : (b + 1) * 128, 0:W] = dt_bf[0:128, :]
                tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W] = dt_bf[128:256, :]

        # 2. Common K=0..15 half (zero Phase-1 remat; consumes saved h1_lo_t + aux_lo [+ rstd_lo_8])
        _run_l2_and_l1_bwd_half_v73(
            h1_lo_t_ref,
            aux_lo_ref,
            rstd_lo_8_ref,
            ah_col_buf,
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
            pre_rmsnorm=pre_rmsnorm,
            fp32_head=fp32_head,
        )
        if has_v73:
            dwcf_t_acc[...] = dwcf_t_acc[...] + lax.dot_general(
                cf_lo_ref[...], da_buf[0:n_cand_half, :], (((0,), (0,)), ((), ())), **dot_kw
            )
        _decode_half_compact_sb_v73(dlo_ref, meta_buf, n_cand_half=n_cand_half, has_v73=has_v73)
        _expand_half_with_shared37_into_mboth(
            meta_buf, tr_buf, mboth_buf, n_cand_half=n_cand_half, has_v73=has_v73
        )

        @pl.when(has_hi == 0)
        def _scatter_lo_overwrite():
            for b in range(sb_tile):
                dt_b = lax.dot_general(
                    mboth_buf[b * 48 : (b + 1) * 48, :],
                    da_buf[b * 48 : (b + 1) * 48, :],
                    (((0,), (0,)), ((), ())),
                    **dot_kw,
                )
                _accum_dsh_and_dbsc_f32_v73(
                    dt_b, dsh_blk_acc, dbsc_acc, m_glob_8, m_sh0, m_sh2, m_sh3, z8_f32, W=W
                )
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
                _accum_dsh_and_dbsc_f32_v73(
                    dt_b, dsh_blk_acc, dbsc_acc, m_glob_8, m_sh0, m_sh2, m_sh3, z8_f32, W=W
                )
                tpe_buf[b * 128 : (b + 1) * 128, 0:W] = (
                    tpe_buf[b * 128 : (b + 1) * 128, 0:W].astype(jnp.float32) + dt_b[0:128, :]
                ).astype(jnp.bfloat16)
                tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W] = (
                    tpe_buf[b * 128 : (b + 1) * 128, W : 2 * W].astype(jnp.float32)
                    + dt_b[128:256, :]
                ).astype(jnp.bfloat16)

        # 3. Extract seat/glob(+hero via _roll4_axis0) & zero all 6 dead-row blocks (zero leakage!)
        _extract_sg_and_zero_dead_v73(
            tpe_buf,
            da_buf,
            hi_aux_buf,
            hero_tmp_buf,
            m_seat_8,
            m_glob_8,
            m_sh0,
            m_sh2,
            m_sh3,
            z8_bf,
            sb_tile=sb_tile,
            W=W,
            has_v73=has_v73,
        )

        # 4. Backprop token & seat/glob(+hero) projections -> dwtpe, dwsg, denc_out
        dwtpe_acc[...] = dwtpe_acc[...] + lax.dot_general(
            tpe_buf[...], enc_ref[...].reshape(n_tok, W), (((0,), (0,)), ((), ())), **dot_kw
        )
        dsg_parts = [da_buf[0:n_sg, :], hi_aux_buf[0:n_sg, :]]
        if has_v73:
            dsg_parts.append(hero_tmp_buf[...])
        dsg_all = jnp.concatenate(dsg_parts, axis=1)
        dwsg_acc[...] = dwsg_acc[...] + lax.dot_general(
            dsg_all, sg_raw_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )
        denc_out[...] = (
            lax.dot_general(tpe_buf[...], wtpe_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            .astype(jnp.bfloat16)
            .reshape(sb_tile, 128, W)
        )
        sg_raw_buf[...] = lax.dot_general(
            dsg_all, wsg_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(jnp.bfloat16)
        for b in range(sb_tile):
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                msg = m_seat_8[blk] | m_glob_8[blk]
                for c in range(0, W, 128):
                    d_sg_v = sg_raw_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                    d_enc_v = denc_out[b, off_sb : off_sb + 8, c : c + 128]
                    denc_out[b, off_sb : off_sb + 8, c : c + 128] = jnp.where(msg, d_sg_v, d_enc_v)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtpe_out[...] = dwtpe_acc[...]
            dwsg_out[...] = dwsg_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_t_out[...] = dbmid_t_acc[...]
            dbsc_8_out[...] = dbsc_acc[...]
            dsh_blk_out[...] = dsh_blk_acc[...]
            dwout_t_out[...] = dwout_t_acc[...]
            if has_v73:
                dwcf_t_out[...] = dwcf_t_acc[...]

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec((None, 4, _R_DESC_HALF, 128), lambda bi: (bi, 0, 0, 0)),
        pl.BlockSpec(memory_space=pltpu.SMEM),
        pl.BlockSpec((None, W, n_cand_half), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, n_cand_half, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
        pl.BlockSpec((8, W), lambda bi: (0, 0)),
        pl.BlockSpec((6, 8, W), lambda bi: (0, 0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
    ]
    in_args: list[Any] = [
        enc_sb,
        desc_lo,
        desc_hi,
        tile_has_hi,
        h1_lo_t,
        aux_lo,
        dy_lo_8,
        dy_hi_8,
        w_tpe,
        w_sg,
        w_mid,
        b_mid_t,
        b_scorer_8,
        sh_blk_6x8,
        w_out_t,
    ]
    if pre_rmsnorm:
        in_specs.append(pl.BlockSpec((None, 8, n_cand_half), lambda bi: (bi, 0, 0)))
        in_args.append(rstd_lo_8)
    if has_v73:
        in_specs.extend(
            [
                pl.BlockSpec((None, n_cand_half, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((None, n_cand_half, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)),
                pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)),
            ]
        )
        in_args.extend([cf_lo, cf_hi, w_cf_t])

    out_shapes: list[Any] = [
        jax.ShapeDtypeStruct((n_sb, 128, W), jnp.bfloat16),
        jax.ShapeDtypeStruct((2 * W, W), jnp.float32),
        jax.ShapeDtypeStruct((w_sg_rows, W), jnp.float32),
        jax.ShapeDtypeStruct((W, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((6, 8, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 128), jnp.float32),
    ]
    out_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, W), lambda bi: (0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
        pl.BlockSpec((8, W), lambda bi: (0, 0)),
        pl.BlockSpec((6, 8, W), lambda bi: (0, 0, 0)),
        pl.BlockSpec((W, 128), lambda bi: (0, 0)),
    ]
    if has_v73:
        out_shapes.append(jax.ShapeDtypeStruct((_CAND_FEAT_COLS, W), jnp.float32))
        out_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))

    h1_rows = max(n_cand_half, 2 * n_sg)
    scratch: list[Any] = [
        pltpu.VMEM((n_tok, 2 * W), jnp.bfloat16),
        pltpu.VMEM((n_sg, W), jnp.bfloat16),
        pltpu.VMEM((2, _R_DESC_HALF, 128), jnp.uint32),
        pltpu.VMEM((2, 128, 128), jnp.uint32),
        pltpu.VMEM((n_cand_half, 256), jnp.bfloat16),
        pltpu.VMEM((h1_rows, W), jnp.bfloat16),
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),
        pltpu.VMEM((n_cand_half, W), jnp.bfloat16),
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),
        pltpu.VMEM((W, n_cand_half), jnp.bfloat16),
        pltpu.VMEM((W, n_cand_half), jnp.float32),
        pltpu.VMEM((2 * W, W), jnp.float32),
        pltpu.VMEM((w_sg_rows, W), jnp.float32),
        pltpu.VMEM((W, W), jnp.float32),
        pltpu.VMEM((W, 128), jnp.float32),
        pltpu.VMEM((8, W), jnp.float32),
        pltpu.VMEM((6, 8, W), jnp.float32),
        pltpu.VMEM((W, 128), jnp.float32),
    ]
    if has_v73:
        scratch.extend(
            [
                pltpu.VMEM((n_sg, W), jnp.bfloat16),
                pltpu.VMEM((_CAND_FEAT_COLS, W), jnp.float32),
            ]
        )
    if pre_rmsnorm:
        scratch.extend(
            [
                pltpu.VMEM((8, n_cand_half), jnp.float32),
                pltpu.VMEM((384, 128), jnp.float32),
                pltpu.VMEM((W, 128), jnp.bfloat16),
            ]
        )

    interp_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"hydra_es_sol1ch_v73_bwd_s{n_sub}",
        out_shape=tuple(out_shapes),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, interpret=interpret
        ),
        interpret=interp_arg,
    )(*in_args)
