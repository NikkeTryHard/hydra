"""TPU v6e backbone Pallas kernels: vert_bwd_stage."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu

from .vert_bwd_kernel2l import _make_vert_2l_bwd_kernel
from .vert_common import _lp_kw


def _stage_bwd_2l_pallas(
    stage_idx: int,
    n_stages: int,
    n_cache: int,
    coh_act_inputs: tuple[tuple[jax.Array, ...], ...],
    dr_inputs: tuple[jax.Array, ...],
    dr_in_present: tuple[bool, ...],
    coh_lse_inputs: tuple[jax.Array, ...],  # per cohort: lse [n_tiles_fwd, 2, sb_c, H_pad, 128]
    d_enc_tiled: jax.Array
    | None,  # last stage only: [n_tiles_fwd, 2, m_c, W] (dual) or [n_tiles_fwd, m_c, W]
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
    qar_t_all,
    qar_mat_all,
    gfin_t,
    bht_all,
    *,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    loop_emb_t_all=None,
    loop_entry_mask: tuple[bool, bool] = (False, False),
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer Single-512 BWD Pallas kernel (`0 <= stage_idx < n_stages`, VMEM <= 58 MiB).

    When `dual=True`, runs over `grid = (n_tiles_fwd, 2)` with a 100%-overlapped 2-slot async DMA
    ping-pong ring consuming `(r*_a, r*_b, lse_*_a, lse_*_b)` directly from `Nx2L` Dual-512 FWD
    with ZERO HBM copies/concats and zero dummy HBM tensors for pruned LoopRes anchors.
    """
    assert n_stages >= 2 and 0 <= stage_idx < n_stages
    assert 1 <= n_cache <= 3, f"Expected 1 <= n_cache <= 3 for LoopRes VMEM cap, got {n_cache}"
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

    has_fin = stage_idx == n_stages - 1
    is_s0 = stage_idx == 0
    n_qar = 4 * n_stages + 1
    qar_blk_idx = stage_idx
    sub_base = 4 * stage_idx
    n_qar_out = 5 if has_fin else 4
    max_M = n_cache + 1
    rpa2_slot = 1 + 3 * max_M
    meta_slots = rpa2_slot + 1
    has_loop_emb = (loop_emb_t_all is not None) and any(loop_entry_mask)
    n_dw_outs = 10 + (1 if has_fin else 0) + (1 if has_loop_emb else 0)
    n_acts = len(coh_act_inputs[0])
    n_dr_in = len(dr_inputs)
    assert len(dr_in_present) == n_cache + 1
    assert sum(1 for p in dr_in_present if p) == n_dr_in
    n_dr_out = 0 if is_s0 else n_cache
    n_pref = n_acts + 1  # acts + lse

    _bwd_kernel = _make_vert_2l_bwd_kernel(
        F,
        H,
        W,
        dr_in_present,
        dual,
        eps,
        has_fin,
        has_loop_emb,
        is_s0,
        loop_entry_mask,
        n_acts,
        n_cache,
        n_coh,
        n_dr_in,
        n_dr_out,
        n_dw_outs,
        n_pairs_sb,
        n_pref,
        n_qar_out,
        n_slots,
        n_tiles_fwd,
        rpa2_slot,
        sb_c,
        sub_base,
    )

    # Assemble grid, specs, shapes, and call arguments
    if dual:
        grid: tuple[int, ...] = (n_tiles_fwd, 2)
        dim_sem: tuple[str, ...] = ("arbitrary", "arbitrary")
        idx_st = lambda ti, ci: (ti, ci, 0, 0)
        idx_w3 = lambda ti, ci: (stage_idx, 0, 0)
        idx_w4 = lambda ti, ci: (stage_idx, 0, 0, 0)
        idx_c2 = lambda ti, ci: (0, 0)
        idx_c3 = lambda ti, ci: (0, 0, 0)
        idx_q2 = lambda ti, ci: (qar_blk_idx, 0)
        st_shape_wm: tuple[int, ...] = (n_tiles_fwd, 2, W, m_c)
        st_shape_mw: tuple[int, ...] = (n_tiles_fwd, 2, m_c, W)
        st_blk_wm: tuple[int | None, ...] = (None, None, W, m_c)
        st_blk_mw: tuple[int | None, ...] = (None, None, m_c, W)
    else:
        grid = (n_tiles_fwd,)
        dim_sem = ("arbitrary",)
        idx_st = lambda ti: (ti, 0, 0)
        idx_w3 = lambda ti: (stage_idx, 0, 0)
        idx_w4 = lambda ti: (stage_idx, 0, 0, 0)
        idx_c2 = lambda ti: (0, 0)
        idx_c3 = lambda ti: (0, 0, 0)
        idx_q2 = lambda ti: (qar_blk_idx, 0)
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
    for arr in dr_inputs:
        in_specs.append(pl.BlockSpec(st_blk_wm, idx_st))
        call_args.append(arr)
    for ci_i in range(n_coh):
        if dual:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        else:
            in_specs.append(pl.BlockSpec((None, 2, sb_c, H_pad, 128), lambda ti: (ti, 0, 0, 0, 0)))
        call_args.append(coh_lse_inputs[ci_i])
    if has_fin:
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
            pl.BlockSpec((n_qar, W, 128), idx_c3),
            pl.BlockSpec((8, W), idx_q2),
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
            qar_t_all,
            qar_mat_all,
            bht_all,
        ]
    )
    if has_fin:
        in_specs.append(pl.BlockSpec((W, 128), idx_c2))
        call_args.append(gfin_t)
    if has_loop_emb:
        in_specs.append(pl.BlockSpec((2, W, 128), idx_w3))
        call_args.append(loop_emb_t_all)

    # Streaming gradient outputs + HBM dW outputs
    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        out_shapes.append(jax.ShapeDtypeStruct(st_shape_mw, jnp.bfloat16))
        out_specs.append(pl.BlockSpec(st_blk_mw, idx_st))
    else:
        for _ in range(n_dr_out):
            out_shapes.append(jax.ShapeDtypeStruct(st_shape_wm, jnp.bfloat16))
            out_specs.append(pl.BlockSpec(st_blk_wm, idx_st))

    dw_shape_list: list[tuple[int, ...]] = [
        (2, W, 4 * W),
        (2, W, W),
        (2, W, 2 * F),
        (2, W, F),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
        (n_qar_out, W, 128),
        (2, H, 128, 128),
    ]
    if has_fin:
        dw_shape_list.append((W, 128))
    if has_loop_emb:
        dw_shape_list.append((2, W, 128))

    for shp in dw_shape_list:
        out_shapes.append(jax.ShapeDtypeStruct(shp, jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    # Scratch shapes: 2L dW accums + single-512 workspace + (dual 2-slot prefetch ring) + DMA sems
    scratch_list: list[Any] = [pltpu.VMEM(shp, jnp.float32) for shp in dw_shape_list]
    for _ in range(n_cache):
        scratch_list.append(pltpu.VMEM((W, m_c), jnp.float32))  # dr_acc_base
    scratch_list.extend(
        [
            pltpu.VMEM((W, m_c), jnp.float32),  # dcur_t_acc
            pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # rstd_cache
            pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # logits_cache
            pltpu.VMEM((W, m_c), jnp.float32),  # xin_t_buf
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t_buf
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # dy_t_buf
            pltpu.VMEM((W, m_c), jnp.float32),  # dln_t_buf
            pltpu.VMEM((meta_slots, 8, m_c), jnp.float32),  # meta_t_buf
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
            scratch_list.append(pltpu.VMEM((2, W, m_c), jnp.bfloat16))  # r_rings (2-slot!)
        scratch_list.append(pltpu.VMEM((2, 2, sb_c, H_pad, 128), jnp.float32))  # lse_ring
        scratch_list.append(pltpu.SemaphoreType.DMA((2 * n_pref,)))
    scratch_list.append(pltpu.SemaphoreType.DMA((n_dw_outs,)))

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name=f"hydra_bvt_s{stage_idx}_bwd",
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
