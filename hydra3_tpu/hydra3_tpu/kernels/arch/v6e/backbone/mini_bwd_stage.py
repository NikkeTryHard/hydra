"""TPU v6e backbone Pallas kernels: mini_bwd_stage."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu

from .mini_bwd_kernel2l import _make_mini_2l_bwd_kernel
from .mini_common import _lp_kw


def _stage_bwd_2l_noar_pallas(
    stage_idx: int,
    coh_act_inputs: tuple[
        tuple[jax.Array, ...], ...
    ],  # per cohort: (h0, h1, h2, h3, h4) if is_last else (h0, h1, h2, h3)
    dh_in: jax.Array | None,  # non-last stages only: upstream [n_tiles_fwd, (2,) W, m_c] bf16
    coh_lse_inputs: tuple[jax.Array, ...],  # per cohort: lse [n_tiles_fwd, 2, sb_c, H_pad, 128]
    d_enc_tiled: jax.Array | None,  # last stage only: [n_tiles_fwd, (2,) m_c, W] bf16
    wqgkv_all,
    wqgkv_t_all,
    wo_t_all,
    wgu_all,
    wgu_t_all,
    wdn_t_all,
    gpa_t_all,
    gqt_all,
    gkt_all,
    gpf_t_all,
    gfin_t,
    bht_all,
    *,
    depth: int,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer zero-AttnRes Single-512 BWD Pallas kernel (`depth in (4, 6)`)."""
    n_stages = depth // 2
    assert depth in (4, 6) and 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    n_pairs_sb = sb_c // 2
    n_slots = 2 * n_pairs_sb
    n_coh = 2 if dual else 1
    n_tiles_fwd, W, _ = coh_act_inputs[0][0].shape
    H_pad = coh_lse_inputs[0].shape[3]
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    assert F >= W, f"Expected ff_dim F >= W (unified act_t/ag_t), got F={F}, W={W}"
    big_w = max(2 * F, 4 * W)

    has_fin = is_last
    is_s0 = stage_idx == 0
    n_dw_outs = 10 if has_fin else 9
    n_acts = len(coh_act_inputs[0])  # 5 on last stage (h0..h4), 4 on earlier stages (h0..h3)
    assert n_acts == (5 if has_fin else 4)
    n_pref = n_acts + 1  # acts + lse

    _bwd_kernel = _make_mini_2l_bwd_kernel(
        F,
        H,
        W,
        dual,
        eps,
        has_fin,
        is_s0,
        n_acts,
        n_coh,
        n_dw_outs,
        n_pairs_sb,
        n_pref,
        n_slots,
        n_tiles_fwd,
        sb_c,
    )

    # Assemble grid, specs, shapes, and call arguments
    if dual:
        grid: tuple[int, ...] = (n_tiles_fwd, 2)
        dim_sem: tuple[str, ...] = ("arbitrary", "arbitrary")

        def idx_st(ti, ci):
            return (ti, ci, 0, 0)

        def idx_w3(ti, ci):
            return (stage_idx, 0, 0)

        def idx_w4(ti, ci):
            return (stage_idx, 0, 0, 0)

        def idx_c2(ti, ci):
            return (0, 0)

        st_shape_wm: tuple[int, ...] = (n_tiles_fwd, 2, W, m_c)
        st_shape_mw: tuple[int, ...] = (n_tiles_fwd, 2, m_c, W)
        st_blk_wm: tuple[int | None, ...] = (None, None, W, m_c)
        st_blk_mw: tuple[int | None, ...] = (None, None, m_c, W)
    else:
        grid = (n_tiles_fwd,)
        dim_sem = ("arbitrary",)

        def idx_st(ti):
            return (ti, 0, 0)

        def idx_w3(ti):
            return (stage_idx, 0, 0)

        def idx_w4(ti):
            return (stage_idx, 0, 0, 0)

        def idx_c2(ti):
            return (0, 0)

        st_shape_wm = (n_tiles_fwd, W, m_c)
        st_shape_mw = (n_tiles_fwd, m_c, W)
        st_blk_wm = (None, W, m_c)
        st_blk_mw = (None, m_c, W)

    in_specs: list[Any] = []
    call_args: list[Any] = []
    for ci_i in range(n_coh):
        for arr in coh_act_inputs[ci_i]:
            if dual:
                in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
            else:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda ti: (ti, 0, 0)))
            call_args.append(arr)
    if not has_fin:
        assert dh_in is not None
        in_specs.append(pl.BlockSpec(st_blk_wm, idx_st))
        call_args.append(dh_in)
    for ci_i in range(n_coh):
        if dual:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        else:
            in_specs.append(pl.BlockSpec((None, 2, sb_c, H_pad, 128), lambda ti: (ti, 0, 0, 0, 0)))
        call_args.append(coh_lse_inputs[ci_i])
    if has_fin:
        assert d_enc_tiled is not None
        in_specs.append(pl.BlockSpec(st_blk_mw, idx_st))
        call_args.append(d_enc_tiled)

    # 2L weights (block dim 2 sliced by stage_idx)
    in_specs.extend(
        [
            pl.BlockSpec((2, 4 * W, W), idx_w3),
            pl.BlockSpec((2, W, 4 * W), idx_w3),
            pl.BlockSpec((2, W, W), idx_w3),
            pl.BlockSpec((2, 2 * F, W), idx_w3),
            pl.BlockSpec((2, W, 2 * F), idx_w3),
            pl.BlockSpec((2, F, W), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((2, H, 128, 128), idx_w4),
        ]
    )
    call_args.extend(
        [
            wqgkv_all,
            wqgkv_t_all,
            wo_t_all,
            wgu_all,
            wgu_t_all,
            wdn_t_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            bht_all,
        ]
    )
    if has_fin:
        in_specs.append(pl.BlockSpec((W, 128), idx_c2))
        call_args.append(gfin_t)

    # Single streaming gradient output + HBM dW outputs
    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        out_shapes.append(jax.ShapeDtypeStruct(st_shape_mw, jnp.bfloat16))
        out_specs.append(pl.BlockSpec(st_blk_mw, idx_st))
    else:
        out_shapes.append(jax.ShapeDtypeStruct(st_shape_wm, jnp.bfloat16))
        out_specs.append(pl.BlockSpec(st_blk_wm, idx_st))

    dw_shape_list = [
        (2, W, 4 * W),
        (2, W, W),
        (2, W, 2 * F),
        (2, W, F),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
    ]
    if has_fin:
        dw_shape_list.append((W, 128))
    dw_shape_list.append((2, H, 128, 128))

    for shp in dw_shape_list:
        out_shapes.append(jax.ShapeDtypeStruct(shp, jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    # Scratch shapes: 2L dW accums + single-512 workspace + (dual 2-slot prefetch ring) + DMA sems
    scratch_list: list[Any] = [pltpu.VMEM(shp, jnp.float32) for shp in dw_shape_list]
    scratch_list.extend(
        [
            pltpu.VMEM((W, m_c), jnp.float32),  # dh_t_acc
            pltpu.VMEM((2, 8, m_c), jnp.float32),  # rstd_buf (slot 0: rpa1, slot 1: rpa2_dot)
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t_buf
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # dy_t_buf
            pltpu.VMEM((W, m_c), jnp.float32),  # dln_t_buf
            pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_a_buf
            pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_b_buf
            pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t_buf (reused as ag_t)
            pltpu.VMEM((F, m_c), jnp.bfloat16),  # dact_t_buf (reused as dog_t)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # q_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # k_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # v_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # do_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # s_buf (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # dv_buf (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # pT_buf (2-slot)
            pltpu.VMEM((n_slots, 64, 128), jnp.float32),  # r_buf (2-slot)
            pltpu.VMEM((n_slots, 32, 128), jnp.float32),  # D_buf (2-slot)
        ]
    )
    if dual:
        for _ in range(n_acts):
            scratch_list.append(pltpu.VMEM((2, W, m_c), jnp.bfloat16))  # r_rings (2-slot)
        scratch_list.append(pltpu.VMEM((2, 2, sb_c, H_pad, 128), jnp.float32))  # lse_ring
        scratch_list.append(pltpu.SemaphoreType.DMA((2 * n_pref,)))
    scratch_list.append(pltpu.SemaphoreType.DMA((n_dw_outs,)))

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name=f"hydra_bvt_noar_d{depth}_s{stage_idx}_bwd",
        out_shape=tuple(out_shapes),
        grid=grid,
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            dim_sem,
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)
