from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.config import SEQ_LEN
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_bwd_kernel import (
    _make_stem_packed_bwd_kernel,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _lp_kw,
    _resolve_interpret_arg,
    _scatter_ab_rows,
    _t_chunks_24,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.stem_packed_common import (
    _BT_DUAL256,
    _HALF_BT,
    _ROWS_24,
    _tile_info_smem,
)
from hydra3_tpu.kernels.stem_pack_3g_packed_vmem import (
    PACKED_FEAT_LUT_ROWS,
    TOK_META_ROWS,
    TOK_TILE_U32_COLS,
)


def _event_gru_stem_packed_bwd_pallas(
    ev_bt_128: jax.Array,  # [B, 128] u32
    lens_128: jax.Array,  # [B, 128] i32
    h_all_tb: jax.Array,  # [T, B, 128] mat_dtype
    tok_tile_u32: jax.Array,  # [B, 384] u32
    tok_meta_bf16: jax.Array,  # [B, 5, 128] bf16
    priv_bf16: jax.Array | None,  # [B, 39, k_priv] bf16 or None
    ext_bf16: jax.Array | None,  # [B, 39, k_ext] bf16 or None
    d_r0_sb: jax.Array,  # [n_sb, 128, W] bf16
    emb_128: jax.Array,  # [128, 128] mat_dtype
    dw1_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw1_b_8: jax.Array,  # [8, 128] f32
    dw2_w_5x8: jax.Array,  # [5, 8, 128] f32
    dw2_b_8: jax.Array,  # [8, 128] f32
    wx_m: jax.Array,  # [128, 384] mat_dtype
    wh_m: jax.Array,  # [128, 384] mat_dtype
    bx_8: jax.Array,  # [8, 384] f32
    bh_8: jax.Array,  # [8, 384] f32
    wout_m: jax.Array,  # [W, 256] mat_dtype
    w_pub_t: jax.Array,  # [128, W] bf16
    w_priv_t: jax.Array | None,  # [k_priv, W] bf16 or None
    w_ext_t: jax.Array | None,  # [k_ext, W] bf16 or None
    pos_40: jax.Array,  # [40, W] bf16
    gam_8: jax.Array,  # [8, W] bf16
    lut_feat_u32: jax.Array,  # [456, 128] u32
    *,
    t_total: int,
    k_pub: int,
    k_priv: int,
    k_ext: int,
    eps: float,
    s3_zero_suited_green: bool,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,
    w_censor_8: jax.Array | None = None,
):
    """Single-kernel Option 2C Backward: zero `d_eg_40` HBM traffic, zero carry buffer."""
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    bt = _BT_DUAL256
    half_bt = _HALF_BT
    B = ev_bt_128.shape[0]
    assert B >= bt and B % bt == 0, f"Option 2C requires B % 512 == 0, got B={B}"
    W = wout_m.shape[0]
    assert W % 128 == 0, f"Width W={W} must be divisible by 128"
    if retro_residual:
        assert retro_alpha_8 is not None and w_censor_8 is not None
    has_priv = priv_bf16 is not None
    has_ext = ext_bf16 is not None
    n_b = B // bt
    ab_rows = _scatter_ab_rows(t_total)
    t_chunks = _t_chunks_24(t_total)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_info = _tile_info_smem(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    refs = StemPackedBwdRefs(
        W=W,
        ab_rows=ab_rows,
        bt=bt,
        dot_kw=dot_kw,
        eps=eps,
        fp32_matmul=fp32_matmul,
        half_bt=half_bt,
        has_ext=has_ext,
        has_priv=has_priv,
        k_ext=k_ext,
        k_priv=k_priv,
        k_pub=k_pub,
        mat_dtype=mat_dtype,
        n_b=n_b,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        s3_zero_suited_green=s3_zero_suited_green,
        t_chunks=t_chunks,
        t_total=t_total,
    )
    _bwd_kernel = _make_stem_packed_bwd_kernel(refs)

    in_specs: list[Any] = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    ]
    call_args: list[Any] = [ev_bt_128, lens_128, h_all_tb, tok_tile_u32, tok_meta_bf16]
    if has_priv:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        call_args.append(priv_bf16)
    if has_ext:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        call_args.append(ext_bf16)
    in_specs.extend(
        [
            pl.BlockSpec(memory_space=pltpu.HBM),  # dr0_hbm_ref
            pl.BlockSpec((128, 128), lambda bi: (0, 0)),
            pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
            pl.BlockSpec((8, 128), lambda bi: (0, 0)),
            pl.BlockSpec((5, 8, 128), lambda bi: (0, 0, 0)),
            pl.BlockSpec((8, 128), lambda bi: (0, 0)),
            pl.BlockSpec((128, 384), lambda bi: (0, 0)),
            pl.BlockSpec((128, 384), lambda bi: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi: (0, 0)),
            pl.BlockSpec((8, 384), lambda bi: (0, 0)),
            pl.BlockSpec((W, 256), lambda bi: (0, 0)),
            pl.BlockSpec((128, W), lambda bi: (0, 0)),
        ]
    )
    call_args.extend(
        [
            d_r0_sb,
            emb_128,
            dw1_w_5x8,
            dw1_b_8,
            dw2_w_5x8,
            dw2_b_8,
            wx_m,
            wh_m,
            bx_8,
            bh_8,
            wout_m,
            w_pub_t,
        ]
    )
    if has_priv:
        in_specs.append(pl.BlockSpec((k_priv, W), lambda bi: (0, 0)))
        call_args.append(w_priv_t)
    if has_ext:
        in_specs.append(pl.BlockSpec((k_ext, W), lambda bi: (0, 0)))
        call_args.append(w_ext_t)
    in_specs.extend(
        [
            pl.BlockSpec((_SEQ_PAD, W), lambda bi: (0, 0)),
            pl.BlockSpec((8, W), lambda bi: (0, 0)),
            pl.BlockSpec((PACKED_FEAT_LUT_ROWS, 128), lambda bi: (0, 0)),
            pl.BlockSpec(memory_space=pltpu.SMEM),
        ]
    )
    call_args.extend([pos_40, gam_8, lut_feat_u32, tile_info])
    if retro_residual:
        in_specs.extend(
            [
                pl.BlockSpec((8, 128), lambda bi: (0, 0)),
                pl.BlockSpec((8, W), lambda bi: (0, 0)),
            ]
        )
        call_args.extend([retro_alpha_8, w_censor_8])

    out_shape_list: list[Any] = [
        jax.ShapeDtypeStruct((128, 128), jnp.float32),
        jax.ShapeDtypeStruct((5, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((8, 128), jnp.float32),
        jax.ShapeDtypeStruct((5, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((8, 128), jnp.float32),
        jax.ShapeDtypeStruct((128, 384), jnp.float32),
        jax.ShapeDtypeStruct((128, 384), jnp.float32),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),
        jax.ShapeDtypeStruct((W, 256), jnp.float32),
    ]
    if retro_residual:
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((8, 128), jnp.float32),
                jax.ShapeDtypeStruct((8, W), jnp.float32),
            ]
        )
    out_shape_list.append(jax.ShapeDtypeStruct((W, 128), jnp.float32))
    if has_priv:
        out_shape_list.append(jax.ShapeDtypeStruct((W, k_priv), jnp.float32))
    if has_ext:
        out_shape_list.append(jax.ShapeDtypeStruct((W, k_ext), jnp.float32))
    out_shape_list.extend(
        [
            jax.ShapeDtypeStruct((_SEQ_PAD, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
        ]
    )
    n_flush_sems = max(len(out_shape_list), 3)
    out_specs = tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(len(out_shape_list)))

    scratch_list: list[Any] = [
        pltpu.VMEM((128, 128), jnp.float32),
        pltpu.VMEM((5, 8, 128), jnp.float32),
        pltpu.VMEM((8, 128), jnp.float32),
        pltpu.VMEM((5, 8, 128), jnp.float32),
        pltpu.VMEM((8, 128), jnp.float32),
        pltpu.VMEM((128, 384), jnp.float32),
        pltpu.VMEM((128, 384), jnp.float32),
        pltpu.VMEM((8, 384), jnp.float32),
        pltpu.VMEM((8, 384), jnp.float32),
        pltpu.VMEM((W, 256), jnp.float32),
        pltpu.VMEM((4, 8, 128), jnp.float32),  # db4_acc
        pltpu.VMEM((W, 128), jnp.float32),  # dw_pub_acc
        pltpu.VMEM((_SEQ_PAD, W), jnp.float32),  # dpos_40_acc
        pltpu.VMEM((8, W), jnp.float32),  # dgam_8_acc
        pltpu.VMEM((128, bt), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((t_total, bt, 128), mat_dtype),  # h_tile_buf
        pltpu.VMEM((t_total, bt, 128), mat_dtype),  # dh_buf
        pltpu.VMEM((2, _T_CHUNK * bt, 128), mat_dtype),  # oh128_win
        pltpu.VMEM((2, _T_CHUNK * bt, 128), jnp.float32),  # x0_win
        pltpu.VMEM((_T_CHUNK, bt, 128), mat_dtype),  # p1_chunk
        pltpu.VMEM((_T_CHUNK, bt, 128), mat_dtype),  # p2_chunk
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_a
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_b
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_z_a
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_z_b
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_u_a
        pltpu.VMEM((half_bt, 128), jnp.float32),  # dh_u_b
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # hprev_a
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # hprev_b
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dpreh_a
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dpreh_b
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_a
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_b
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dprex_a
        pltpu.VMEM((_T_CHUNK * half_bt, 384), mat_dtype),  # dprex_b
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # xg_a_buf
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # xg_b_buf
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # u_a_buf
        pltpu.VMEM((4 * half_bt, 384), jnp.float32),  # u_b_buf
        pltpu.VMEM((_T_CHUNK * half_bt, 128), jnp.float32),  # dc2_buf
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_a
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_b
        pltpu.VMEM((384, 128), mat_dtype),  # wh_t_buf
        pltpu.VMEM((384, 128), mat_dtype),  # wx_t_buf
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # h_stage
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # dh_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((2, 256, 128), mat_dtype),  # dtok_buf
        pltpu.VMEM((_ROWS_24, 256), mat_dtype),  # eg24_buf
        pltpu.VMEM((_ROWS_24, 256), mat_dtype),  # deg24_buf
        pltpu.VMEM((2, 24, TOK_TILE_U32_COLS), jnp.uint32),  # tile_stage
        pltpu.VMEM((2, 24, TOK_META_ROWS, 128), jnp.bfloat16),  # meta_stage
        pltpu.VMEM((2, 9, 128, W), jnp.bfloat16),  # dr0_stage
        pltpu.VMEM((128, 128), jnp.uint32),  # s2_tr_buf
        pltpu.VMEM((128, 128), jnp.bfloat16),  # feat_buf
        pltpu.VMEM((64, 128), jnp.bfloat16),  # tail_bf_buf
        pltpu.VMEM((6 * 128, 128), jnp.bfloat16),  # rows32_buf
        pltpu.VMEM((24, 128), jnp.uint32),  # s2_pad_buf
        pltpu.VMEM((_ROWS_24, 128), jnp.bfloat16),  # tok_24_buf
        pltpu.VMEM((_ROWS_24, W), jnp.bfloat16),  # pre_24_buf
        pltpu.VMEM((_ROWS_24, W), jnp.bfloat16),  # aux_24_buf
        pltpu.SemaphoreType.DMA((n_flush_sems,)),  # dma_sems
    ]
    if has_priv:
        scratch_list.extend(
            [
                pltpu.VMEM((W, k_priv), jnp.float32),
                pltpu.VMEM((2, 24, SEQ_LEN, k_priv), jnp.bfloat16),
                pltpu.VMEM((_ROWS_24, k_priv), jnp.bfloat16),
            ]
        )
    if has_ext:
        scratch_list.extend(
            [
                pltpu.VMEM((W, k_ext), jnp.float32),
                pltpu.VMEM((2, 24, SEQ_LEN, k_ext), jnp.bfloat16),
                pltpu.VMEM((_ROWS_24, k_ext), jnp.bfloat16),
            ]
        )
    if retro_residual:
        scratch_list.extend(
            [
                pltpu.VMEM((8, 128), jnp.float32),
                pltpu.VMEM((8, W), jnp.float32),
                pltpu.VMEM((2, ab_rows, 128), mat_dtype),
            ]
        )

    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_event_gru_stem_packed_bwd",
        out_shape=tuple(out_shape_list),
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)
