from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_fwd_kernel import _make_fused_3g_fwd_kernel
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _T_TOTAL,
    _lp_kw,
    _resolve_interpret_arg,
    _scatter_ab_rows,
    _t_chunks_24,
    _tile_max_len_i32,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.dual256_fwd import _fused_event_gru_fwd_dual256_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gFwdRefs


def _fused_event_gru_fwd_pallas(
    ev_bt_128: jax.Array,  # [B_pad, 128] u32
    lens_128: jax.Array,  # [B_pad, 128] i32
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
    *,
    bt: int,
    t_total: int = _T_TOTAL,
    emit_h_all: bool,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,  # [8, 128] f32 (iff retro_residual)
    w_censor_8: jax.Array | None = None,  # [8, W] f32 (iff retro_residual)
    perm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array | None]:
    if bt == 512:
        return _fused_event_gru_fwd_dual256_pallas(
            ev_bt_128,
            lens_128,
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
            t_total=t_total,
            emit_h_all=emit_h_all,
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
            retro_alpha_8=retro_alpha_8,
            w_censor_8=w_censor_8,
            perm=perm,
        )
    assert t_total in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_total}"
    if retro_residual:
        assert retro_alpha_8 is not None and w_censor_8 is not None
    n_chunks = t_total // _T_CHUNK
    ab_rows = _scatter_ab_rows(t_total)
    t_chunks = _t_chunks_24(t_total)
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    ev_tb_w = max(bt, 128)
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_total)

    refs = Fused3gFwdRefs(
        W=W,
        ab_rows=ab_rows,
        bt=bt,
        dot_kw=dot_kw,
        emit_h_all=emit_h_all,
        mat_dtype=mat_dtype,
        n_chunks=n_chunks,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        t_chunks=t_chunks,
        t_total=t_total,
    )
    _fwd_kernel = _make_fused_3g_fwd_kernel(refs)

    in_specs = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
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
        pl.BlockSpec(memory_space=pltpu.SMEM),
    ]
    call_args: list[Any] = [
        ev_bt_128,
        lens_128,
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
        tile_max_len,
    ]
    if retro_residual:
        in_specs.extend(
            [
                pl.BlockSpec((8, 128), lambda bi: (0, 0)),
                pl.BlockSpec((8, W), lambda bi: (0, 0)),
            ]
        )
        call_args.extend([retro_alpha_8, w_censor_8])
    if emit_h_all:
        out_shape: Any = (
            jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype),
            jax.ShapeDtypeStruct((t_total, B_pad, 128), mat_dtype),
        )
        out_specs: Any = (
            pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0)),
            pl.BlockSpec((t_total, bt, 128), lambda bi: (0, bi, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((B_pad, _SEQ_PAD, W), mat_dtype)
        out_specs = pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0))

    scratch_list: list[Any] = [
        pltpu.VMEM((128, ev_tb_w), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # oh128_chunk_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), jnp.float32),  # x0_chunk_buf
        pltpu.VMEM((_T_CHUNK, 32, 128), jnp.float32),  # c1_stripe_buf (128 KiB)
        pltpu.VMEM((4, bt, 128), jnp.float32),  # x0_hist
        pltpu.VMEM((4, bt, 128), jnp.float32),  # c1_hist
        pltpu.VMEM((bt, 128), jnp.float32),  # h_carry
        pltpu.VMEM((bt, 128), mat_dtype),  # h_cur_m
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # c2_chunk_buf
        pltpu.VMEM((_T_CHUNK * bt, 384), jnp.float32),  # xg_buf
        pltpu.VMEM((bt, 384), jnp.float32),  # u_buf
        pltpu.VMEM((24, t_total, 128), mat_dtype),  # h_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # eg24_buf (0.47 MiB)
    ]
    if not emit_h_all:
        scratch_list.append(pltpu.VMEM((t_total, bt, 128), mat_dtype))  # h_buf

    interpret_arg = _resolve_interpret_arg(interpret)
    res = pl.pallas_call(
        _fwd_kernel,
        name="hydra_event_gru_fwd",
        out_shape=out_shape,
        grid=(n_b,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=bool(interpret),
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)
    if emit_h_all:
        return res[0], res[1]
    return res, None
