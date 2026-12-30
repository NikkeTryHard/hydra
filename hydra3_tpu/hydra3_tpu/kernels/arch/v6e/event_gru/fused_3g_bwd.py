from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_bwd_kernel import _make_fused_3g_bwd_kernel
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _SUPPORTED_T_TOTALS,
    _T_CHUNK,
    _lp_kw,
    _resolve_interpret_arg,
    _scatter_ab_rows,
    _t_chunks_24,
    _tile_max_len_i32,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.dual256_bwd import _fused_event_gru_bwd_dual256_pallas
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gBwdRefs


def _fused_event_gru_bwd_pallas(
    ev_bt_128: jax.Array,  # [B_pad, 128] u32
    lens_128: jax.Array,  # [B_pad, 128] i32
    h_all_tb: jax.Array,  # [T, B_pad, 128] mat_dtype
    d_out_pad: jax.Array,  # [B_pad, 40, W] mat_dtype (token 39 and b >= B zeroed)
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
    t_total: int | None = None,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,  # [8, 128] f32 (iff retro_residual)
    perm: jax.Array | None = None,
):
    if bt == 512:
        return _fused_event_gru_bwd_dual256_pallas(
            ev_bt_128,
            lens_128,
            h_all_tb,
            d_out_pad,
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
            fp32_matmul=fp32_matmul,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
            retro_alpha_8=retro_alpha_8,
            perm=perm,
        )
    t_eff = int(h_all_tb.shape[0]) if t_total is None else int(t_total)
    assert t_eff in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_eff}"
    if retro_residual:
        assert retro_alpha_8 is not None
    ab_rows = _scatter_ab_rows(t_eff)
    t_chunks = _t_chunks_24(t_eff)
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
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_eff)

    refs = Fused3gBwdRefs(
        W=W,
        ab_rows=ab_rows,
        bt=bt,
        dot_kw=dot_kw,
        mat_dtype=mat_dtype,
        n_b=n_b,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        t_chunks=t_chunks,
        t_eff=t_eff,
    )
    _bwd_kernel = _make_fused_3g_bwd_kernel(refs)

    in_specs = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((t_eff, bt, 128), lambda bi: (0, bi, 0)),
        pl.BlockSpec((bt, _SEQ_PAD, W), lambda bi: (bi, 0, 0)),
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
        h_all_tb,
        d_out_pad,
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
        in_specs.append(pl.BlockSpec((8, 128), lambda bi: (0, 0)))
        call_args.append(retro_alpha_8)
        out_shape_list.extend(
            [
                jax.ShapeDtypeStruct((8, 128), jnp.float32),
                jax.ShapeDtypeStruct((8, W), jnp.float32),
            ]
        )
    out_shape = tuple(out_shape_list)
    out_specs = tuple(pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(len(out_shape_list)))
    scratch_list: list[Any] = [
        # Global param gradient accumulators (~0.90 MiB total)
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
        pltpu.VMEM((4, 8, 128), jnp.float32),  # db4_acc (16 KiB)
        # Per-tile VMEM working buffers
        pltpu.VMEM((128, ev_tb_w), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # dh_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # p1_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # p2_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # x0_buf
        pltpu.VMEM((t_eff * bt, 128), mat_dtype),  # oh128_buf (pure 2D)
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_a
        pltpu.VMEM((4, bt, 128), jnp.float32),  # hist_b
        pltpu.VMEM((bt, 128), jnp.float32),  # dh_z_buf
        pltpu.VMEM((bt, 128), jnp.float32),  # dh_u_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # hprev_buf
        pltpu.VMEM((_T_CHUNK * bt, 384), mat_dtype),  # dpreh_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # c2_buf
        pltpu.VMEM((_T_CHUNK * bt, 384), mat_dtype),  # dprex_buf
        pltpu.VMEM((_T_CHUNK * bt, 128), mat_dtype),  # dx0_buf
        pltpu.VMEM((4 * bt, 384), jnp.float32),  # xg_buf (1.5 MiB)
        pltpu.VMEM((4 * bt, 384), jnp.float32),  # u_buf (1.5 MiB)
        pltpu.VMEM((_T_CHUNK * bt, 128), jnp.float32),  # dc2_buf (1.0 MiB, reused in Ph2)
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_a (192 KiB)
        pltpu.VMEM((_T_CHUNK + 4, 32, 128), jnp.float32),  # stripe_b (192 KiB)
        pltpu.VMEM((384, 128), mat_dtype),  # wh_t_buf (96 KiB)
        pltpu.VMEM((384, 128), mat_dtype),  # wx_t_buf (96 KiB)
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # h_stage
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # dh_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((2, 256, 128), mat_dtype),  # dtok_buf (0.125 MiB)
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # eg24_buf (0.47 MiB)
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # deg24_buf (0.47 MiB)
        pltpu.SemaphoreType.DMA((12 if retro_residual else 10,)),  # dma_sems
    ]
    if retro_residual:
        scratch_list.extend(
            [
                pltpu.VMEM((8, 128), jnp.float32),  # dalpha_acc (4 KiB)
                pltpu.VMEM((8, W), jnp.float32),  # dw_censor_acc (8..16 KiB)
                pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # ab_retro_buf (0.125..0.1875 MiB)
            ]
        )
    interpret_arg = _resolve_interpret_arg(interpret)
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_event_gru_bwd",
        out_shape=out_shape,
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
