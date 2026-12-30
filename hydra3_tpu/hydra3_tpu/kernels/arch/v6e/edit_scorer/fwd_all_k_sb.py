from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.edit_scorer.common import (
    _CAND_FEAT_COLS,
    _HEAD_CH_PAD,
    _HEAD_CH_PAD_QB4,
    _fast_sigmoid_tanh,
    _make_sg_block_masks_8,
)
from hydra3_tpu.kernels.arch.v6e.edit_scorer.decode_sb import (
    _decode_all_k_compact_sb,
    _expand_all_k_sb_192,
    _make_sb_expand_consts,
)


def _silu_l1_fwd_sb_192(
    a_ref,
    a_slot: int,
    h1_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
    dsilu_out_ref: Any = None,
) -> None:
    """Zero-spill `(64, 128)` Layer-1 SiLU Fwd across 192 candidates (2 SBs, 1-op `vtanh`, BF16 `dsilu`)."""
    for q in (0, 64, 128):
        r_dst = r0 + q
        for c in range(0, W, 128):
            a_qc = a_ref[a_slot, q : q + 64, c : c + 128]
            sig_a = _fast_sigmoid_tanh(a_qc)
            h1_ref[r_dst : r_dst + 64, c : c + 128] = (a_qc * sig_a).astype(mat_dtype)
            if dsilu_out_ref is not None:
                dsilu_out_ref[r_dst : r_dst + 64, c : c + 128] = (
                    sig_a * (1.0 + a_qc * (1.0 - sig_a))
                ).astype(mat_dtype)


def _silu_l2_fwd_sb_64(
    mid_ref,
    h1_ref,
    bmid_ref,
    h2_ref,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
    h2_col_offset: int = 0,
    dsilu_out_ref: Any = None,
) -> None:
    """Zero-spill `(64, 128)` Layer-2 Residual + Bias + SiLU Fwd (1-op `vtanh`, optional BF16 `dsilu` cache)."""
    assert N % 64 == 0
    for c in range(0, W, 128):
        bm_c = bmid_ref[:, c : c + 128][None, :, :]
        c_dst = h2_col_offset + c
        for r in range(0, N, 64):
            mm_c = mid_ref[r : r + 64, c : c + 128].astype(jnp.float32)
            h1_c = h1_ref[r : r + 64, c : c + 128].astype(jnp.float32)
            v_c = ((mm_c + h1_c).reshape(8, 8, 128) + bm_c).reshape(64, 128)
            sig_v = _fast_sigmoid_tanh(v_c)
            h2_ref[r : r + 64, c_dst : c_dst + 128] = (v_c * sig_v).astype(mat_dtype)
            if dsilu_out_ref is not None:
                dsilu_out_ref[r : r + 64, c : c + 128] = (
                    sig_v * (1.0 + v_c * (1.0 - sig_v))
                ).astype(mat_dtype)


def _silu_l2_bwd_sb_64(
    dh2_f_ref,
    dsilu_v_ref,
    dv_m_ref,
    dbmid_acc,
    *,
    N: int,
    W: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill, zero-SFU `(64, 128)` Layer-2 SiLU Bwd: single BF16 `dv_m` store + register-accum `dbmid`."""
    assert N % 64 == 0
    for c in range(0, W, 128):
        db_c = jnp.zeros((8, 128), dtype=jnp.float32)
        for r in range(0, N, 64):
            dv_c = dh2_f_ref[r : r + 64, c : c + 128] * dsilu_v_ref[r : r + 64, c : c + 128].astype(
                jnp.float32
            )
            dv_m_ref[r : r + 64, c : c + 128] = dv_c.astype(mat_dtype)
            db_c = db_c + jnp.sum(dv_c.reshape(8, 8, 128), axis=0)
        dbmid_acc[:, c : c + 128] = dbmid_acc[:, c : c + 128] + db_c


def _silu_l1_bwd_sb_192(
    dh1_mm_ref,
    dv_m_ref,
    dsilu_a_ref,
    da_ref,
    r0: int,
    *,
    W: int,
    mat_dtype: Any,
) -> None:
    """Zero-spill, zero-SFU `(64, 128)` Layer-1 residual-skip + SiLU Bwd across 192 candidates (2 SBs)."""
    for q in (0, 64, 128):
        r_abs = r0 + q
        for c in range(0, W, 128):
            dh1_c = dh1_mm_ref[r_abs : r_abs + 64, c : c + 128] + dv_m_ref[
                r_abs : r_abs + 64, c : c + 128
            ].astype(jnp.float32)
            da_c = dh1_c * dsilu_a_ref[r_abs : r_abs + 64, c : c + 128].astype(jnp.float32)
            da_ref[r_abs : r_abs + 64, c : c + 128] = da_c.astype(mat_dtype)


def _edit_scorer_all_k_sb_fwd_pallas(
    enc_sb: jax.Array,  # [n_sb, 128, W] mat_dtype (ZERO outer reshape/pad/slice/concat!)
    desc_w4: jax.Array,  # [n_tiles, 4, r_desc_pad, 128] u32
    w_tpe: jax.Array,  # [2*W, W] mat_dtype ([w_tp; w_te])
    w_sg: jax.Array,  # [2*W, W] (v7.2) or [3*W, W] ([w_seat; w_glob; w_hero_seat], v7.3)
    w_mid: jax.Array,  # [W, W] mat_dtype
    b_mid_8: jax.Array,  # [8, W] f32
    shared_128: jax.Array,  # [128, W] mat_dtype
    w_head_8: jax.Array,  # [head_ch_pad, W] mat_dtype (8 default, 24 for qboost4)
    *,
    n_sub: int,
    fp32_matmul: bool = False,
    interpret: bool = False,
    cand_feat_pad: jax.Array | None = None,  # [n_tiles, n_cand, 16] mat_dtype (v7.3)
    w_cf_t: jax.Array | None = None,  # [16, W] mat_dtype (v7.3)
    head_ch_pad: int = _HEAD_CH_PAD,
) -> jax.Array:
    n_sb, s_sb, W = enc_sb.shape
    sb_tile = 2 * n_sub
    assert s_sb == 128 and (n_sb % sb_tile == 0), (
        f"enc_sb {enc_sb.shape} incompatible with sb_tile={sb_tile}"
    )
    assert head_ch_pad in (_HEAD_CH_PAD, _HEAD_CH_PAD_QB4), (
        f"Expected head_ch_pad in ({_HEAD_CH_PAD}, {_HEAD_CH_PAD_QB4}), got {head_ch_pad}"
    )
    assert w_head_8.shape == (head_ch_pad, W), (
        f"w_head shape {w_head_8.shape} != {(head_ch_pad, W)}"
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

    def _fwd_kernel(*refs):
        idx = 0
        enc_ref = refs[idx]
        idx += 1
        desc_ref = refs[idx]
        idx += 1
        cf_ref = refs[idx] if has_v73 else None
        if has_v73:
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
        out_ref = refs[idx]
        idx += 1
        meta_buf = refs[idx]
        idx += 1
        tr_buf = refs[idx]
        idx += 1
        mboth_sub = refs[idx]
        idx += 1
        msh_sub = refs[idx]
        idx += 1
        tpe_buf = refs[idx]
        idx += 1
        sg_raw_buf = refs[idx]
        idx += 1
        a_sub_buf = refs[idx]
        idx += 1
        h1_buf = refs[idx]

        # 1. Fused [N_tok, W] @ [2*W, W]^T || 2-word compact decode || zero-gsg 8-row-block seat+glob(+hero) projection!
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

        # Fused [N_sg, W] @ [2*W or 3*W, W]^T -> stage in dead h1_buf (3*N_sg = 72*sb_tile <= 96*sb_tile = N_cand!)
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

        # 2. Software-pipelined 1-SB fused M_both [96, 256] @ T_both [256, W] + shared [192, 128] @ sh128 (+ cf)!
        exp_consts = _make_sb_expand_consts()
        meta_cache: list[Any] = [-1, None, None]
        sh128 = sh_ref[...]
        _expand_all_k_sb_192(
            meta_buf,
            tr_buf,
            mboth_sub,
            msh_sub,
            0,
            0,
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
            a0 = lax.dot_general(mboth_sub[slot, 0:96, :], t0, (((1,), (0,)), ((), ())), **dot_kw)
            a1 = lax.dot_general(mboth_sub[slot, 96:192, :], t1, (((1,), (0,)), ((), ())), **dot_kw)
            a_sh = lax.dot_general(msh_sub[slot, :, :], sh128, (((1,), (0,)), ((), ())), **dot_kw)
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
                ns = s + 1
                _expand_all_k_sb_192(
                    meta_buf,
                    tr_buf,
                    mboth_sub,
                    msh_sub,
                    ns,
                    ns & 1,
                    meta_cache,
                    exp_consts,
                    mat_dtype=mat_dtype,
                    has_v73=has_v73,
                )

            _silu_l1_fwd_sb_192(a_sub_buf, slot, h1_buf, r0_c, W=W, mat_dtype=mat_dtype)

        # 3. Batched Layer-2 MLP + Head Projection (reuses dead tpe_buf[0:N_out] for [mid | h2]!)
        tpe_buf[0:n_cand, 0:W] = lax.dot_general(
            h1_buf[0:n_cand, :], wmid_ref[...], (((1,), (1,)), ((), ())), **dot_kw
        ).astype(mat_dtype)
        _silu_l2_fwd_sb_64(
            tpe_buf, h1_buf, bmid_ref, tpe_buf, N=n_cand, W=W, mat_dtype=mat_dtype, h2_col_offset=W
        )
        if n_out > n_cand:
            tpe_buf[n_cand:n_out, W : 2 * W] = jnp.zeros((n_out - n_cand, W), dtype=mat_dtype)
        whead_v = whead_ref[...].astype(mat_dtype)
        out_ref[...] = lax.dot_general(
            whead_v, tpe_buf[0:n_out, W : 2 * W], (((1,), (1,)), ((), ())), **dot_kw
        )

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
            pl.BlockSpec((2 * W, W), lambda bi: (0, 0)),
            pl.BlockSpec((w_sg_rows, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_tpe, w_sg])
    if has_v73:
        in_specs.append(pl.BlockSpec((_CAND_FEAT_COLS, W), lambda bi: (0, 0)))
        in_args.append(w_cf_t)
    in_specs.extend(
        [
            pl.BlockSpec((W, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
            pl.BlockSpec((head_ch_pad, W), lambda bi: (0, 0)),
        ]
    )
    in_args.extend([w_mid, b_mid_8, shared_128, w_head_8])

    scratch = (
        pltpu.VMEM((2, r_desc_pad, 128), jnp.uint32),  # meta_buf (2 words!)
        pltpu.VMEM((2, 128, 128), jnp.uint32),  # tr_buf (0.125 MiB!)
        pltpu.VMEM((2, 192, 256), mat_dtype),  # mboth_sub (0.188 MiB ping-pong)
        pltpu.VMEM((2, 192, 128), mat_dtype),  # msh_sub (0.094 MiB ping-pong)
        pltpu.VMEM((n_tok, 2 * W), mat_dtype),  # tpe_buf (-> reused for [mid | h2]!)
        pltpu.VMEM((n_sg, W), mat_dtype),  # sg_raw_buf
        pltpu.VMEM((2, 192, W), jnp.float32),  # a_sub_buf (0.56 MiB ping-pong)
        pltpu.VMEM((n_cand, W), mat_dtype),  # h1_buf (also staging sg_proj!)
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    k_name = (
        "edit_scorer_all_k_sb_vmem_fwd"
        if head_ch_pad == _HEAD_CH_PAD
        else "edit_scorer_all_k_sb_qb4_vmem_fwd"
    )
    return pl.pallas_call(
        _fwd_kernel,
        out_shape=jax.ShapeDtypeStruct((n_tiles, head_ch_pad, n_out), jnp.float32),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((None, head_ch_pad, n_out), lambda bi: (bi, 0, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=92, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
        name=k_name,
    )(*in_args)
