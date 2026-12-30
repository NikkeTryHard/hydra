from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.event_gru._dual256_bwd_kernel import _make_dual256_bwd_kernel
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
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Dual256BwdRefs


def _fused_event_gru_bwd_dual256_pallas(
    ev_bt_128: jax.Array,  # [B_pad, 128] u32
    lens_128: jax.Array,  # [B_pad, 128] i32
    h_all_tb: jax.Array,  # [T, B_pad, 128] mat_dtype
    d_out_pad: jax.Array,  # [B_pad, 40, W] mat_dtype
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
    t_total: int | None = None,
    fp32_matmul: bool = False,
    interpret: bool | Any = False,
    lp_scheduler: bool | None = None,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    retro_alpha_8: jax.Array | None = None,
    perm: jax.Array | None = None,
):
    """Dual-256 (`bt=512 = 256A + 256B`) Fused Event-GRU Backward (`~49.7 MiB` at `W=256, T=72`).

    Uses Sliding-Window Reverse Conv Remat (eliminating 36 MiB full-T `oh128/x0/p1/p2` buffers),
    2-slot HBM-streamed `dout_stage` (with direct indexed HBM gather when `perm` is provided),
    1-slot HBM-loaded `h_tile_buf`, base-pointer-disjoint Dual-256 MXU||VPU ping-pong with pure
    register bias accumulation, exact `tile_max_len` early-exit + `max_len == 0` full-tile skip,
    and `t_chunks` scatter transpose skip.
    """
    t_eff = int(h_all_tb.shape[0]) if t_total is None else int(t_total)
    assert t_eff in _SUPPORTED_T_TOTALS, f"Unsupported Event-GRU t_total={t_eff}"
    if retro_residual:
        assert retro_alpha_8 is not None
    bt = 512
    half_bt = 256
    ab_rows = _scatter_ab_rows(t_eff)
    t_chunks = _t_chunks_24(t_eff)
    B_pad = ev_bt_128.shape[0]
    W = wout_m.shape[0]
    n_b = B_pad // bt
    use_perm_hbm = perm is not None
    mat_dtype = jnp.float32 if fp32_matmul else jnp.bfloat16
    dot_kw: dict[str, Any] = (
        {"precision": lax.Precision.HIGHEST}
        if fp32_matmul
        else {"preferred_element_type": jnp.float32}
    )
    tile_max_len = _tile_max_len_i32(lens_128, n_b=n_b, bt=bt, t_total=t_eff)

    refs = Dual256BwdRefs(
        W=W,
        ab_rows=ab_rows,
        bt=bt,
        dot_kw=dot_kw,
        half_bt=half_bt,
        mat_dtype=mat_dtype,
        n_b=n_b,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        t_chunks=t_chunks,
        t_eff=t_eff,
        use_perm_hbm=use_perm_hbm,
    )
    _bwd_kernel = _make_dual256_bwd_kernel(refs)

    in_specs = [
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec((bt, 128), lambda bi: (bi, 0)),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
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
    if use_perm_hbm:
        in_specs.append(pl.BlockSpec(memory_space=pltpu.SMEM))
        call_args.append(perm)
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
        # Global param gradient accumulators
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
        # Per-tile VMEM working buffers (~49.7 MiB total at W=256, T=72)
        pltpu.VMEM((128, bt), jnp.uint32),  # ev_tb_buf
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # h_tile_buf (1x VMEM)
        pltpu.VMEM((t_eff, bt, 128), mat_dtype),  # dh_buf
        pltpu.VMEM((2, _T_CHUNK * bt, 128), mat_dtype),  # oh128_win (2-slot sliding window)
        pltpu.VMEM((2, _T_CHUNK * bt, 128), jnp.float32),  # x0_win (2-slot f32 sliding window)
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
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_a (reused for dx0_a)
        pltpu.VMEM((_T_CHUNK * half_bt, 128), mat_dtype),  # c2_b (reused for dx0_b)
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
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # h_stage
        pltpu.VMEM((24, t_eff, 128), mat_dtype),  # dh_stage
        pltpu.VMEM((2, ab_rows, 256), mat_dtype),  # ab_buf
        pltpu.VMEM((2, ab_rows, 128), mat_dtype),  # hp_buf
        pltpu.VMEM((2, 256, 128), mat_dtype),  # dtok_buf
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # eg24_buf
        pltpu.VMEM((24 * _SEQ_PAD, 256), mat_dtype),  # deg24_buf
        pltpu.VMEM((2, 24, _SEQ_PAD, W), mat_dtype),  # dout_stage (2-slot HBM prefetch)
        pltpu.SemaphoreType.DMA((12 if retro_residual else 10,)),  # dma_sems
    ]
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
