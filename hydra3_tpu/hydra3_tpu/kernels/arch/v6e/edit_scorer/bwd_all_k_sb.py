from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _HEAD_CH_PAD,
    _SHARED_PAD,
    _make_sg_block_masks_8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.decode_sb import (
    _decode_all_k_compact_sb,
    _expand_all_k_sb_192,
    _make_sb_expand_consts,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.fwd_all_k_sb import (
    _silu_l1_bwd_sb_192,
    _silu_l1_fwd_sb_192,
    _silu_l2_bwd_sb_64,
    _silu_l2_fwd_sb_64,
)


def _edit_scorer_all_k_sb_bwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer HBM copy!)
    desc_w4: jax.Array,  # [n_tiles, 4, r_desc_pad, 128] u32
    dy_8xn: jax.Array,  # [n_tiles, 8, N_out] f32
    w_tpe: jax.Array,  # [2*W, W] mat_dtype ([w_tp; w_te])
    w_sg: jax.Array,  # [2*W, W] (v7.2) or [3*W, W] ([w_seat; w_glob; w_hero_seat], v7.3)
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [8, W] mat_dtype
    *,
    n_sub: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_cand, 16] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
):
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    has_v73 = cand_feat_pad is not None
    w_sg_rows = 3 * W if has_v73 else 2 * W
    assert w_sg.shape == (w_sg_rows, W), f"w_sg {w_sg.shape} != {(w_sg_rows, W)}"
    n_tiles = n_sb // sb_tile
    n_tok = sb_tile * 128
    n_cand = sb_tile * 96
    n_out = ((n_cand + 127) // 128) * 128
    n_sg = sb_tile * 24
    r_desc_raw = (n_cand + 127) // 128
    r_desc_pad = ((r_desc_raw + 7) // 8) * 8
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )

    w_tpe = w_tpe.astype(mat_dtype)
    w_sg = w_sg.astype(mat_dtype)
    w_mid = w_mid.astype(mat_dtype)
    shared_128 = shared_128.astype(mat_dtype)
    w_head_8 = w_head_8.astype(mat_dtype)
    if has_v73:
        assert w_cf_t is not None
        cand_feat_pad = cand_feat_pad.astype(mat_dtype)
        w_cf_t = w_cf_t.astype(mat_dtype)

    def _bwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dy_ref = refs[idx]
        idx += 1
        wtpe_ref = refs[idx]
        idx += 1
        wsg_ref = refs[idx]
        idx += 1
        wcf_t_ref = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        wmid_ref = refs[idx]
        idx += 1
        bmid_ref = refs[idx]
        idx += 1
        sh_ref = refs[idx]
        idx += 1
        whead_ref = refs[idx]
        idx += 1

        denc_out = refs[idx]
        idx += 1
        dwtpe_out = refs[idx]
        idx += 1
        dwsg_out = refs[idx]
        idx += 1
        dwcf_out = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_out = refs[idx]
        idx += 1
        dbmid_out = refs[idx]
        idx += 1
        dsh_out = refs[idx]
        idx += 1
        dwhead_out = refs[idx]
        idx += 1

        # Global FP32 dW accumulators
        dwtpe_acc = refs[idx]
        idx += 1
        dwsg_acc = refs[idx]
        idx += 1
        dwcf_acc = refs[idx] if has_v73 else None
        if has_v73:
            idx += 1
        dwmid_acc = refs[idx]
        idx += 1
        dbmid_acc = refs[idx]
        idx += 1
        dsh_acc = refs[idx]
        idx += 1
        dwhead_acc = refs[idx]
        idx += 1

        # Per-tile VMEM working buffers
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mboth_buf = refs[idx]
        idx += 1
        msh_buf = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sg_raw_buf = refs[idx]
        idx += 1
        a_sub_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]
        idx += 1
        h2_buf = refs[idx]
        idx += 1
        dsilu_a_buf = refs[idx]
        idx += 1
        dsilu_v_buf = refs[idx]
        idx += 1
        f32_tmp_buf = refs[idx]

        bi = pl.program_id(0)

        @pl.when(bi == 0)
        def _zero_accs():
            dwtpe_acc[...] = jnp.zeros((2 * W, W), dtype=jnp.float32)
            dwsg_acc[...] = jnp.zeros((w_sg_rows, W), dtype=jnp.float32)
            if has_v73:
                dwcf_acc[...] = jnp.zeros((W, _CAND_FEAT_COLS), dtype=jnp.float32)
            dwmid_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)
            dbmid_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dsh_acc[...] = jnp.zeros((_SHARED_PAD, W), dtype=jnp.float32)
            dwhead_acc[...] = jnp.zeros((_HEAD_CH_PAD, W), dtype=jnp.float32)

        # 1. Selective VMEM Remat: fused wtpe + 2-word decode + zero-gsg wsg (+hero) + 1-SB M_both!
        tpe_buf[...] = lax.dot_general(
            enc_ref[...].reshape(n_tok, W), wtpe_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _decode_all_k_compact_sb(
            desc_ref, meta_buf, n_cand=n_cand, r_desc_pad=r_desc_pad, include_chi_geom=has_v73
        )

        for b in range(sb_tile):
            o = b * 24
            sg_raw_buf[o : o + 8, :] = enc_ref[b, 32:40, :]
            sg_raw_buf[o + 8 : o + 16, :] = enc_ref[b, 72:80, :]
            sg_raw_buf[o + 16 : o + 24, :] = enc_ref[b, 112:120, :]

        sg_proj = lax.dot_general(
            sg_raw_buf[...], wsg_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        h1_buf[0:n_sg, :] = sg_proj[:, 0:W]
        h1_buf[n_sg : 2 * n_sg, :] = sg_proj[:, W : 2 * W]
        if has_v73:
            h1_buf[2 * n_sg : 3 * n_sg, :] = sg_proj[:, 2 * W : 3 * W]

        m_seat_8, m_glob_8, m_hero_8 = _make_sg_block_masks_8()
        for b in range(sb_tile):
            r_sb = b * 128
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                ms = m_seat_8[blk]
                mg = m_glob_8[blk]
                mh = m_hero_8[blk]
                for c in range(0, W, 128):
                    cur = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128]
                    sp_v = h1_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                    gp_v = h1_buf[n_sg + o + blk * 8 : n_sg + o + blk * 8 + 8, c : c + 128]
                    tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128] = jnp.where(
                        ms, sp_v, jnp.where(mg, gp_v, cur)
                    )
                    if has_v73:
                        cur_r = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128]
                        hp_v = h1_buf[
                            2 * n_sg + o + blk * 8 : 2 * n_sg + o + blk * 8 + 8, c : c + 128
                        ]
                        tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128] = jnp.where(
                            mh, hp_v, cur_r
                        )

        exp_consts = _make_sb_expand_consts()
        meta_cache: list[Any] = [-1, None, None]
        sh128 = sh_ref[...]
        _expand_all_k_sb_192(
            meta_buf,
            tr_buf,
            mboth_buf,
            msh_buf,
            0,
            None,
            meta_cache,
            exp_consts,
            mat_dtype=mat_dtype,
            has_v73=has_v73,
        )

        for s in range(n_sub):
            slot = s & 1
            r0_c = s * 192
            b0 = 2 * s
            b1 = b0 + 1
            t0 = jnp.concatenate(
                [
                    tpe_buf[b0 * 128 : b0 * 128 + 128, 0:W],
                    tpe_buf[b0 * 128 : b0 * 128 + 128, W : 2 * W],
                ],
                axis=0,
            )
            t1 = jnp.concatenate(
                [
                    tpe_buf[b1 * 128 : b1 * 128 + 128, 0:W],
                    tpe_buf[b1 * 128 : b1 * 128 + 128, W : 2 * W],
                ],
                axis=0,
            )
            a0 = lax.dot_general(
                mboth_buf[r0_c : r0_c + 96, :], t0, (((1,), (0,)), ((), ())), **dot_kw
            )
            a1 = lax.dot_general(
                mboth_buf[r0_c + 96 : r0_c + 192, :], t1, (((1,), (0,)), ((), ())), **dot_kw
            )
            a_sh = lax.dot_general(
                msh_buf[r0_c : r0_c + 192, :], sh128, (((1,), (0,)), ((), ())), **dot_kw
            )
            if has_v73:
                a_cf = lax.dot_general(
                    cf_ref[r0_c : r0_c + 192, :],
                    wcf_t_ref[...],
                    (((1,), (0,)), ((), ())),
                    **dot_kw,
                )
                a_sub_buf[slot, 0:96, :] = a0 + a_sh[0:96, :] + a_cf[0:96, :]
                a_sub_buf[slot, 96:192, :] = a1 + a_sh[96:192, :] + a_cf[96:192, :]
            else:
                a_sub_buf[slot, 0:96, :] = a0 + a_sh[0:96, :]
                a_sub_buf[slot, 96:192, :] = a1 + a_sh[96:192, :]

            if s + 1 < n_sub:
                _expand_all_k_sb_192(
                    meta_buf,
                    tr_buf,
                    mboth_buf,
                    msh_buf,
                    s + 1,
                    None,
                    meta_cache,
                    exp_consts,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_192(
                a_sub_buf, slot, h1_buf, r0_c, W=W, mat_dtype=mat_dtype, dsilu_out_ref=dsilu_a_buf
            )

        # Reuse dead tpe_buf[0:N_cand, 0:W] for mid (eliminates standalone mid_buf!)
        tpe_buf[0:n_cand, 0:W] = lax.dot_general(
            h1_buf[0:n_cand, :], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_sb_64(
            tpe_buf,
            h1_buf,
            bmid_ref,
            h2_buf,
            N=n_cand,
            W=W,
            mat_dtype=mat_dtype,
            dsilu_out_ref=dsilu_v_buf,
        )
        if n_out > n_cand:
            h2_buf[n_cand:n_out, :] = jnp.zeros((n_out - n_cand, W), dtype=mat_dtype)

        # 2. Backprop Head & Layer-2 SiLU (single BF16 dv_m store into h2_buf; zero FP32 dv_f store!)
        dy_m = dy_ref[...].astype(mat_dtype)
        dwhead_acc[...] = dwhead_acc[...] + lax.dot_general(
            dy_m, h2_buf[...], (((1,), (0,)), ((), ())), **dot_kw
        )
        whead_v = whead_ref[...].astype(mat_dtype)
        f32_tmp_buf[...] = lax.dot_general(dy_m, whead_v, (((0,), (0,)), ((), ())), **dot_kw)
        _silu_l2_bwd_sb_64(
            f32_tmp_buf, dsilu_v_buf, h2_buf, dbmid_acc, N=n_cand, W=W, mat_dtype=mat_dtype
        )

        # 3. Backprop L2 GEMM (reuses f32_tmp_buf for dh1_mm; h1_buf dead after dwmid!)
        dwmid_acc[...] = dwmid_acc[...] + lax.dot_general(
            h2_buf[0:n_cand, :], h1_buf[0:n_cand, :], (((0,), (0,)), ((), ())), **dot_kw
        )
        f32_tmp_buf[0:n_cand, :] = lax.dot_general(
            h2_buf[0:n_cand, :], wmid_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        )

        # 4. Software-pipelined zero-SFU L1 SiLU Bwd (writes da -> dead h1_buf!) || 1-SB M_both^T Scatter-Add!
        _silu_l1_bwd_sb_192(f32_tmp_buf, h2_buf, dsilu_a_buf, h1_buf, 0, W=W, mat_dtype=mat_dtype)
        for s in range(n_sub):
            r0_c = s * 192
            b0 = 2 * s
            b1 = b0 + 1
            dt0 = lax.dot_general(
                mboth_buf[r0_c : r0_c + 96, :],
                h1_buf[r0_c : r0_c + 96, :],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            ).astype(mat_dtype)
            tpe_buf[b0 * 128 : b0 * 128 + 128, 0:W] = dt0[0:128, :]
            tpe_buf[b0 * 128 : b0 * 128 + 128, W : 2 * W] = dt0[128:256, :]

            dt1 = lax.dot_general(
                mboth_buf[r0_c + 96 : r0_c + 192, :],
                h1_buf[r0_c + 96 : r0_c + 192, :],
                (((0,), (0,)), ((), ())),
                **dot_kw,
            ).astype(mat_dtype)
            tpe_buf[b1 * 128 : b1 * 128 + 128, 0:W] = dt1[0:128, :]
            tpe_buf[b1 * 128 : b1 * 128 + 128, W : 2 * W] = dt1[128:256, :]

            if s + 1 < n_sub:
                _silu_l1_bwd_sb_192(
                    f32_tmp_buf,
                    h2_buf,
                    dsilu_a_buf,
                    h1_buf,
                    (s + 1) * 192,
                    W=W,
                    mat_dtype=mat_dtype,
                )

        # Single batched shared-table gradient GEMM (+ cand_feat GEMM in v7.3)
        dsh_128 = lax.dot_general(
            msh_buf[...], h1_buf[0:n_cand, :], (((0,), (0,)), ((), ())), **dot_kw
        )
        dsh_acc[...] = dsh_acc[...] + dsh_128[0:_SHARED_PAD, :]
        if has_v73:
            dwcf_acc[...] = dwcf_acc[...] + lax.dot_general(
                h1_buf[0:n_cand, :], cf_ref[...], (((0,), (0,)), ((), ())), **dot_kw
            )

        # 5. Split seat & glob (and hero from T_right in v7.3) grads into dead h1/h2/dsilu_a
        #    and zero seat/glob/hero rows in tpe_buf so dwtpe_acc and denc_out have exact 0 leakage!
        z8_128 = jnp.zeros((8, 128), dtype=mat_dtype)
        for b in range(sb_tile):
            r_sb = b * 128
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                ms = m_seat_8[blk]
                mg = m_glob_8[blk]
                msg = ms | mg
                mh = m_hero_8[blk]
                for c in range(0, W, 128):
                    v = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128]
                    h1_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(ms, v, z8_128)
                    h2_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(mg, v, z8_128)
                    tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, c : c + 128] = jnp.where(
                        msg, z8_128, v
                    )
                    if has_v73:
                        v_r = tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128]
                        dsilu_a_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128] = jnp.where(
                            mh, v_r, z8_128
                        )
                        tpe_buf[r_sb + off_sb : r_sb + off_sb + 8, W + c : W + c + 128] = jnp.where(
                            mh, z8_128, v_r
                        )

        # Backprop token projections (ONE fused dwtpe + ONE fused dwsg) + direct write to denc_out!
        dwtpe_acc[...] = dwtpe_acc[...] + lax.dot_general(
            tpe_buf[...], enc_ref[...].reshape(n_tok, W), (((0,), (0,)), ((), ())), **dot_kw
        )
        if has_v73:
            dsg_all = jnp.concatenate(
                [h1_buf[0:n_sg, :], h2_buf[0:n_sg, :], dsilu_a_buf[0:n_sg, :]], axis=1
            )
        else:
            dsg_all = jnp.concatenate([h1_buf[0:n_sg, :], h2_buf[0:n_sg, :]], axis=1)
        dwsg_acc[...] = dwsg_acc[...] + lax.dot_general(
            dsg_all, sg_raw_buf[...], (((0,), (0,)), ((), ())), **dot_kw
        )

        denc_out[...] = (
            lax.dot_general(tpe_buf[...], wtpe_ref[...], (((1,), (0,)), ((), ())), **dot_kw)
            .astype(mat_dtype)
            .reshape(sb_tile, 128, W)
        )
        h1_buf[0:n_sg, :] = lax.dot_general(
            dsg_all, wsg_ref[...], (((1,), (0,)), ((), ())), **dot_kw
        ).astype(mat_dtype)

        # Merge disjoint seat+glob(+hero on m_hero subset of m_seat) grads directly into 3 aligned blocks per SB!
        for b in range(sb_tile):
            o = b * 24
            for blk, off_sb in ((0, 32), (1, 72), (2, 112)):
                msg = m_seat_8[blk] | m_glob_8[blk]
                for c in range(0, W, 128):
                    d_sg_v = h1_buf[o + blk * 8 : o + blk * 8 + 8, c : c + 128]
                    d_enc_v = denc_out[b, off_sb : off_sb + 8, c : c + 128]
                    denc_out[b, off_sb : off_sb + 8, c : c + 128] = jnp.where(msg, d_sg_v, d_enc_v)

        @pl.when(bi == n_tiles - 1)
        def _flush():
            dwtpe_out[...] = dwtpe_acc[...]
            dwsg_out[...] = dwsg_acc[...]
            if has_v73:
                dwcf_out[...] = dwcf_acc[...]
            dwmid_out[...] = dwmid_acc[...]
            dbmid_out[...] = dbmid_acc[...]
            dsh_out[...] = dsh_acc[...]
            dwhead_out[...] = dwhead_acc[...]

    in_specs: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((None, 4, r_desc_pad, 128), lambda bi: (bi, 0, 0, 0)),
    ]
    in_args: list[Any] = [enc_sb, desc_w4]
    if has_v73:
        in_specs.append(pl.BlockSpec((None, n_cand, _CAND_FEAT_COLS), lambda bi: (bi, 0, 0)))
        in_args.append(cand_feat_pad)
    in_specs.extend(
        [
            pl.BlockSpec((None, _HEAD_CH_PAD, n_out), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([dy_8xn, w_tpe, w_sg])
    if has_v73:
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.append(w_cf_t)
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((n_sb, 128, W), mat_dtype),
        jax.ShapeDtypeStruct((2 * W, W), jnp.float32),
        jax.ShapeDtypeStruct((w_sg_rows, W), jnp.float32),
    ]
    out_specs_list: list[Any] = [
        pl.BlockSpec((sb_tile, 128, W), lambda bi: (bi, 0, 0)),
        pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
        pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
    ]
    if has_v73:
        out_shape_list.append(jax.ShapeDtypeStruct((W, _CAND_FEAT_COLS), jnp.float32))
        out_specs_list.append(pl.BlockSpec((W, _CAND_FEAT_COLS), lambda bi: (0, 0)))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((W, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((_SHARED_PAD, W), jnp.float32),
            jax.ShapeDtypeStruct((_HEAD_CH_PAD, W), jnp.float32),
        ]
    )
    out_specs_list.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((_SHARED_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((_HEAD_CH_PAD, W), lambda bi: (0, 0)),
        ]
    )

    scratch_list: list[Any] = [
        pltpu.VMEM((2 * W, W), jnp.float32),  # dwtpe_acc
        pltpu.VMEM((w_sg_rows, W), jnp.float32),  # dwsg_acc
    ]
    if has_v73:
        scratch_list.append(pltpu.VMEM((W, _CAND_FEAT_COLS), jnp.float32))  # dwcf_acc
    scratch_list.extend(
        [
            pltpu.VMEM((W, W), jnp.float32),  # dwmid_acc
            pltpu.VMEM((8, W), jnp.float32),  # dbmid_acc
            pltpu.VMEM((_SHARED_PAD, W), jnp.float32),  # dsh_acc
            pltpu.VMEM((_HEAD_CH_PAD, W), jnp.float32),  # dwhead_acc
            pltpu.VMEM((2, r_desc_pad, 128), jnp.uint32),  # meta_buf
            pltpu.VMEM((2, 128, 128), jnp.uint32),  # tr_buf
            pltpu.VMEM((n_cand, 256), mat_dtype),  # mboth_buf
            pltpu.VMEM((n_cand, 128), mat_dtype),  # msh_buf
            pltpu.VMEM((n_tok, 2 * W), mat_dtype),  # tpe_buf (-> mid -> dtpe)
            pltpu.VMEM((n_sg, W), mat_dtype),  # sg_raw_buf
            pltpu.VMEM((2, 192, W), jnp.float32),  # a_sub_buf
            pltpu.VMEM((n_cand, W), mat_dtype),  # h1_buf (-> da -> dsp -> d_sg_raw)
            pltpu.VMEM((n_out, W), mat_dtype),  # h2_buf (-> dv_m -> dgp)
            pltpu.VMEM((n_cand, W), mat_dtype),  # dsilu_a_buf (-> d_hero in v7.3)
            pltpu.VMEM((n_cand, W), mat_dtype),  # dsilu_v_buf
            pltpu.VMEM((n_out, W), jnp.float32),  # f32_tmp_buf (dh2_f -> dh1_mm)
        ]
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=tuple(out_shape_list),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs_list),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=92, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
        name="edit_scorer_all_k_sb_vmem_bwd",
    )(*in_args)
