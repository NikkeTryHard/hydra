"""Backward Pallas kernel for the v6e 3-game packed stem."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu

from .common import (
    PACKED_FEAT_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
    _lp_kw,
    _row_valid_mask_64,
    _sum8,
)
from .packed_unpack import _load_eg_sb_chunk, _unpack_and_pack_to_sb


def _stem_pack_3g_packed_bwd_pallas(
    tok_tile_in: jax.Array,  # [B_tile_in, 384] uint32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    eg_in: jax.Array | None,  # [B_eg_eff, S_eg, W] bf16 or None
    d_r0_tiled: jax.Array,  # [n_tiles, sb_per_tile, 128, W] bf16
    w_pub_t: jax.Array,  # [128, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_sb: jax.Array,  # [128, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    lut_feat_u32: jax.Array,  # [456, 128] u32
    *,
    B: int,
    B_eg_eff: int,
    n_sb: int,
    sb_per_tile: int,
    W: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    S_eg: int,
    eps: float,
    s3_zero_suited_green: bool,
    single_tile_pad24: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Backward Pallas kernel: remat feature-major unpack + in-place RMSNorm Bwd + pure BF16 MXU dW."""
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    has_eg = eg_in is not None
    bg = sb_per_tile * 3
    assert 24 % bg == 0, f"bg={bg} must divide 24"
    tiles_per_24 = 24 // bg
    bg_pad8 = ((bg + 7) // 8) * 8
    n_grp4 = (bg + 3) // 4
    m_tile = sb_per_tile * 128
    n_valid_tiles = (B + bg - 1) // bg
    assert n_sb // sb_per_tile >= n_valid_tiles
    inv_w = 1.0 / float(W)
    need_b_mask = (B % bg) != 0
    eg_divisible = (not has_eg) or (B_eg_eff >= n_valid_tiles * bg)
    tile_divisible = (tok_tile_in.shape[0] % 24 == 0) and (
        tok_tile_in.shape[0] >= ((n_valid_tiles * bg + 23) // 24) * 24
    )
    disable_bc = (not need_b_mask) and eg_divisible and tile_divisible
    n_dw_outs = 3 + int(has_priv) + int(has_ext)

    def _bwd_kernel(*refs):
        idx = 0
        tile_r = refs[idx]
        idx += 1
        meta_r = refs[idx]
        idx += 1
        priv_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        eg_r = refs[idx] if has_eg else None
        if has_eg:
            idx += 1
        dr0_r = refs[idx]
        idx += 1
        wp_t_r = refs[idx]
        idx += 1
        wpr_t_r = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        wext_t_r = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pos_r = refs[idx]
        idx += 1
        gam_r = refs[idx]
        idx += 1
        lut_r = refs[idx]
        idx += 1

        d_eg_out = refs[idx] if has_eg else None
        if has_eg:
            idx += 1
        dw_pub_out = refs[idx]
        idx += 1
        dw_priv_out = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        dw_ext_out = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        dpos_sb_out = refs[idx]
        idx += 1
        dgam_8_out = refs[idx]
        idx += 1

        dw_pub_acc = refs[idx]
        idx += 1
        dw_priv_acc = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        dw_ext_acc = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        dpos_sb_acc = refs[idx]
        idx += 1
        dgam_8_acc = refs[idx]
        idx += 1
        tok_sb = refs[idx]
        idx += 1
        priv_sb = refs[idx] if has_priv else None
        if has_priv:
            idx += 1
        ext_sb = refs[idx] if has_ext else None
        if has_ext:
            idx += 1
        pre_buf = refs[idx]
        idx += 1
        s2_tr_buf = refs[idx]
        idx += 1
        feat_buf = refs[idx]
        idx += 1
        tail_bf_buf = refs[idx]
        idx += 1
        rows32_buf = refs[idx]
        idx += 1
        s2_pad_buf = refs[idx]
        idx += 1
        dma_sems = refs[idx]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dw_pub_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            if has_priv:
                dw_priv_acc[...] = jnp.zeros((W, k_priv), dtype=jnp.float32)
            if has_ext:
                dw_ext_acc[...] = jnp.zeros((W, k_ext), dtype=jnp.float32)
            dpos_sb_acc[...] = jnp.zeros((128, W), dtype=jnp.float32)
            dgam_8_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)

        _unpack_and_pack_to_sb(
            tile_r,
            meta_r,
            tok_sb,
            priv_r,
            priv_sb,
            ext_r,
            ext_sb,
            s2_tr_buf,
            feat_buf,
            tail_bf_buf,
            rows32_buf,
            s2_pad_buf,
            lut_r,
            pid,
            sb_per_tile=sb_per_tile,
            bg=bg,
            B=B,
            k_pub=k_pub,
            k_priv=k_priv,
            k_ext=k_ext,
            has_priv=has_priv,
            has_ext=has_ext,
            tiles_per_24=tiles_per_24,
            need_b_mask=need_b_mask,
            s3_zero_suited_green=s3_zero_suited_green,
        )

        sp_f32 = lax.dot_general(
            tok_sb[...], wp_t_r[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        if has_priv:
            sp_f32 = sp_f32 + lax.dot_general(
                priv_sb[...],
                wpr_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if has_ext:
            sp_f32 = sp_f32 + lax.dot_general(
                ext_sb[...],
                wext_t_r[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        pre_buf[...] = sp_f32.astype(jnp.bfloat16)

        z1_128 = jnp.zeros((1, 128), dtype=jnp.bfloat16)

        for sb in range(sb_per_tile):
            g0 = sb * 3
            s0 = sb * 128

            for c0 in range(0, W, 128):
                eg_c = (
                    _load_eg_sb_chunk(
                        eg_r, g0, c0, pid, bg=bg, B=B, S_eg=S_eg, need_b_mask=need_b_mask
                    )
                    if has_eg
                    else None
                )
                for r_off in (0, 64):
                    s_f = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(
                        jnp.float32
                    ) + pos_r[r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    if has_eg:
                        assert eg_c is not None
                        s_f = s_f + eg_c[r_off : r_off + 64, :].astype(jnp.float32)
                    pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = s_f.astype(jnp.bfloat16)

            for r_off in (0, 64):
                v_mask_b = _row_valid_mask_64(pid, g0, r_off, bg=bg, B=B, need_b_mask=need_b_mask)
                sq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    sq_acc = sq_acc + sf * sf
                rstd = lax.rsqrt(jnp.sum(sq_acc, axis=-1, keepdims=True) * inv_w + eps)

                dot_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    xu = sf * rstd
                    dy = jnp.where(
                        v_mask_b,
                        dr0_r[sb, r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32),
                        jnp.float32(0.0),
                    )
                    p = dy * xu
                    dgam_8_acc[:, c0 : c0 + 128] = dgam_8_acc[:, c0 : c0 + 128] + _sum8(p)
                    gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                    dot_acc = dot_acc + p * gh
                dot = jnp.sum(dot_acc, axis=-1, keepdims=True) * inv_w

                for c0 in range(0, W, 128):
                    sf = pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128].astype(jnp.float32)
                    xu = sf * rstd
                    dy = jnp.where(
                        v_mask_b,
                        dr0_r[sb, r_off : r_off + 64, c0 : c0 + 128].astype(jnp.float32),
                        jnp.float32(0.0),
                    )
                    gh = gam_r[0:1, c0 : c0 + 128].astype(jnp.float32)
                    d_pre = jnp.where(v_mask_b, (dy * gh - xu * dot) * rstd, jnp.float32(0.0))
                    dpos_sb_acc[r_off : r_off + 64, c0 : c0 + 128] = (
                        dpos_sb_acc[r_off : r_off + 64, c0 : c0 + 128] + d_pre
                    )
                    pre_buf[s0 + r_off : s0 + r_off + 64, c0 : c0 + 128] = d_pre.astype(
                        jnp.bfloat16
                    )

            if has_eg:
                for c0 in range(0, W, 128):
                    v_128 = pre_buf[s0 : s0 + 128, c0 : c0 + 128]
                    if S_eg == 40:
                        d_eg_out[g0, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[0:39, :], z1_128], axis=0
                        )
                        d_eg_out[g0 + 1, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[39:78, :], z1_128], axis=0
                        )
                        d_eg_out[g0 + 2, :, c0 : c0 + 128] = jnp.concatenate(
                            [v_128[78:117, :], z1_128], axis=0
                        )
                    else:
                        d_eg_out[g0, :, c0 : c0 + 128] = v_128[0:39, :]
                        d_eg_out[g0 + 1, :, c0 : c0 + 128] = v_128[39:78, :]
                        d_eg_out[g0 + 2, :, c0 : c0 + 128] = v_128[78:117, :]

        dw_pub_acc[...] = dw_pub_acc[...] + lax.dot_general(
            pre_buf[...], tok_sb[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        if has_priv:
            dw_priv_acc[...] = dw_priv_acc[...] + lax.dot_general(
                pre_buf[...],
                priv_sb[...],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        if has_ext:
            dw_ext_acc[...] = dw_ext_acc[...] + lax.dot_general(
                pre_buf[...],
                ext_sb[...],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

        @pl.when(pid == n_valid_tiles - 1)
        def _flush():
            pairs = [(dw_pub_acc, dw_pub_out)]
            if has_priv:
                pairs.append((dw_priv_acc, dw_priv_out))
            if has_ext:
                pairs.append((dw_ext_acc, dw_ext_out))
            pairs.append((dpos_sb_acc, dpos_sb_out))
            pairs.append((dgam_8_acc, dgam_8_out))
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[i])
                for i, (src_r, dst_r) in enumerate(pairs)
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    if single_tile_pad24:

        def tile_idx_map(i):
            return (0, 0)
    elif tiles_per_24 > 1:

        def tile_idx_map(i):
            return (i // tiles_per_24, 0)
    else:

        def tile_idx_map(i):
            return (i, 0)

    in_specs: list[Any] = [
        pl.BlockSpec((24, TOK_TILE_U32_COLS), tile_idx_map),
        pl.BlockSpec((bg, TOK_META_ROWS, 128), lambda i: (i, 0, 0)),
    ]
    in_args: list[Any] = [tok_tile_in, tok_meta_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_priv), lambda i: (i, 0, 0)))
        in_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec((bg, SEQ_LEN, k_ext), lambda i: (i, 0, 0)))
        in_args.append(ext_bf16)
    if has_eg:
        in_specs.append(pl.BlockSpec((bg, S_eg, W), lambda i: (i, 0, 0)))
        in_args.append(eg_in)
    in_specs.append(pl.BlockSpec((None, sb_per_tile, 128, W), lambda i: (i, 0, 0, 0)))
    in_args.append(d_r0_tiled)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(w_pub_t)
    if has_priv:
        in_specs.append(pl.BlockSpec((k_priv, W), lambda i: (0, 0)))
        in_args.append(w_priv_t)
    if has_ext:
        in_specs.append(pl.BlockSpec((k_ext, W), lambda i: (0, 0)))
        in_args.append(w_ext_t)
    in_specs.append(pl.BlockSpec((128, W), lambda i: (0, 0)))
    in_args.append(pos_sb)
    in_specs.append(pl.BlockSpec((8, W), lambda i: (0, 0)))
    in_args.append(gam_8)
    in_specs.append(pl.BlockSpec((PACKED_FEAT_LUT_ROWS, 128), lambda i: (0, 0)))
    in_args.append(lut_feat_u32)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if has_eg:
        out_shapes.append(jax.ShapeDtypeStruct((B_eg_eff, S_eg, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((bg, S_eg, W), lambda i: (i, 0, 0)))
    out_shapes.append(jax.ShapeDtypeStruct((W, 128), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    if has_priv:
        out_shapes.append(jax.ShapeDtypeStruct((W, k_priv), jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    if has_ext:
        out_shapes.append(jax.ShapeDtypeStruct((W, k_ext), jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    out_shapes.append(jax.ShapeDtypeStruct((128, W), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
    out_shapes.append(jax.ShapeDtypeStruct((8, W), jnp.float32))
    out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    scratch_shapes: list[Any] = [pltpu.VMEM((W, 128), jnp.float32)]
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((W, k_priv), jnp.float32))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((W, k_ext), jnp.float32))
    scratch_shapes.extend(
        [
            pltpu.VMEM((128, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((m_tile, 128), jnp.bfloat16),
        ]
    )
    if has_priv:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_priv), jnp.bfloat16))
    if has_ext:
        scratch_shapes.append(pltpu.VMEM((m_tile, k_ext), jnp.bfloat16))
    scratch_shapes.extend(
        [
            pltpu.VMEM((m_tile, W), jnp.bfloat16),
            pltpu.VMEM((128, 128), jnp.uint32),
            pltpu.VMEM((128, 128), jnp.bfloat16),
            pltpu.VMEM((64, 128), jnp.bfloat16),
            pltpu.VMEM((n_grp4 * 128, 128), jnp.bfloat16),
            pltpu.VMEM((bg_pad8, 128), jnp.uint32),
            pltpu.SemaphoreType.DMA((n_dw_outs,)),
        ]
    )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_stem_pack_3g_packed_bwd",
        out_shape=tuple(out_shapes),
        grid=(n_valid_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch_shapes),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            disable_bounds_checks=disable_bc,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*in_args)
