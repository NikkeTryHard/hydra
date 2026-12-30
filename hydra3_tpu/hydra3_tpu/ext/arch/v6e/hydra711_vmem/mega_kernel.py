"""Hydra 7.1.1 2x4L pinned-weight zero-spill VMEM backbone and rollout entrypoints."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.hydra711_vmem.op import (
    _MASK_128_NP,
    _lp_kw,
    _make_stage4l_attnres_helpers,
    _make_stage4l_core_helpers,
)
from hydra3_tpu.ext.arch.v6e.hydra711_vmem.pack_weights import (
    _FF_OFF_G_PF,
    _FF_OFF_G_POST_F,
    _INV_HD,
    _INV_SQRT_W,
    _INV_W,
    _LOG2E,
    _OFF_G_PA,
    _OFF_G_POST_A,
    _SCALE_LOG2,
    _VEC_ATTN_ROWS,
    _VEC_FF_ROWS,
    _VEC_ROWS,
    V711_FF,
    V711_NUM_QUERIES,
    V711_NUM_SOURCES,
    V711_WIDTH,
    Hydra711VmemWeights,
    _init_paired_2sb_zeros,
    _Stage4LCohort,
    pack_hydra711_vmem_weights,
)
from hydra3_tpu.ext.arch.v6e.hydra711_vmem.stem_attn import _make_stage4l_vpu_helpers
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _make_stage4l_kernel(
    *,
    stage_idx: int,
    n_slots: int,
    vpu_helpers: dict[str, Any],
    attnres_helpers: dict[str, Any],
    core_helpers: dict[str, Any],
) -> Any:
    _unpack_vec_attn = vpu_helpers["_unpack_vec_attn"]
    _unpack_vec_ff = vpu_helpers["_unpack_vec_ff"]
    _transpose_entry = vpu_helpers["_transpose_entry"]
    _prologue_rstd = vpu_helpers["_prologue_rstd"]
    _prologue_norm0 = vpu_helpers["_prologue_norm0"]
    _cache_logits_mxu_ref = vpu_helpers["_cache_logits_mxu_ref"]
    _post_norm_store_and_rstd = vpu_helpers["_post_norm_store_and_rstd"]
    _run_ar_static = attnres_helpers["_run_ar_static"]
    _run_ar_dyn_a = attnres_helpers["_run_ar_dyn_a"]
    _run_qgkv_and_ar_pair = attnres_helpers["_run_qgkv_and_ar_pair"]
    _run_ff0_and_ar_pair = attnres_helpers["_run_ff0_and_ar_pair"]
    _bias_gelu_all = core_helpers["_bias_gelu_all"]
    _attn_qkv_prep_batch = core_helpers["_attn_qkv_prep_batch"]
    _attn_qkt_slots = core_helpers["_attn_qkt_slots"]
    _attn_soft_slots = core_helpers["_attn_soft_slots"]
    _attn_pv_slots = core_helpers["_attn_pv_slots"]
    _attn_gate_batch = core_helpers["_attn_gate_batch"]
    _mxu_qgkv = core_helpers["_mxu_qgkv"]
    _mxu_wo = core_helpers["_mxu_wo"]
    _mxu_ff0 = core_helpers["_mxu_ff0"]
    _mxu_ff2 = core_helpers["_mxu_ff2"]

    def _kernel(*args: Any) -> None:
        pos = 0
        if stage_idx == 0:
            x_in_r = args[pos]
            pos += 1
            v_in_a = v_in_b = lg_in_a = lg_in_b = None
        else:
            x_in_r = None
            v_in_a, v_in_b, lg_in_a, lg_in_b = args[pos : pos + 4]
            pos += 4

        w_qgkv_r, w_o_r, w_ff0_r, w_ff2_r, vec_8_r, q_hilo_r, mask_r = args[pos : pos + 7]
        pos += 7
        if stage_idx == 1:
            g_fin_t_r = args[pos]
            pos += 1
        else:
            g_fin_t_r = None

        if stage_idx == 0:
            v_out_a, v_out_b, lg_out_a, lg_out_b = args[pos : pos + 4]
            pos += 4
            y_out_r = None
        else:
            v_out_a = v_out_b = lg_out_a = lg_out_b = None
            y_out_r = args[pos]
            pos += 1

        cohorts: list[_Stage4LCohort] = []
        for ci in range(2):
            if stage_idx == 1:
                v_hi, lg_hi = args[pos : pos + 2]
                pos += 2
                v_lo = v_in_a if ci == 0 else v_in_b
                lg_lo = lg_in_a if ci == 0 else lg_in_b
            else:
                v_hi = lg_hi = None
                v_lo = v_out_a if ci == 0 else v_out_b
                lg_lo = lg_out_a if ci == 0 else lg_out_b
            alpha_buf, xin_t, ln_t, big_t = args[pos : pos + 4]
            pos += 4
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _Stage4LCohort(
                    v_lo=v_lo,
                    v_hi=v_hi,
                    lg_lo=lg_lo,
                    lg_hi=lg_hi,
                    alpha_buf=alpha_buf,
                    xin_t=xin_t,
                    ln_t=ln_t,
                    big_t=big_t,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    s_buf=s_buf,
                    pT_buf=pT_buf,
                    coh_idx=ci,
                )
            )
        vec_attn, vec_ff = args[pos : pos + 2]
        pos += 2
        assert pos == len(args)

        ca, cb = cohorts[0], cohorts[1]

        @pl.when(pl.program_id(0) == 0)
        def _init_zeros():
            _init_paired_2sb_zeros(ca.q_mat, ca.k_mat, ca.v_mat, n_slots)
            _init_paired_2sb_zeros(cb.q_mat, cb.k_mat, cb.v_mat, n_slots)

        # Stage prologue: prepare L0 (or L4) QGKV(A, B) + qkv_prep(A, batch 0)
        _unpack_vec_attn(vec_8_r, 0, vec_attn)
        if stage_idx == 0:
            _transpose_entry(x_in_r, ca)
            rstd0_a, rs0_a = _prologue_rstd(ca)
            _cache_logits_mxu_ref(ca.v_lo, ca.lg_lo, 0, q_hilo_r, rs0_a)
            _transpose_entry(x_in_r, cb)
            rstd0_b, rs0_b = _prologue_rstd(cb)
            _cache_logits_mxu_ref(cb.v_lo, cb.lg_lo, 0, q_hilo_r, rs0_b)

            _prologue_norm0(ca, rstd0_a, vec_attn)
            _mxu_qgkv(ca, w_qgkv_r, 0)
            _prologue_norm0(cb, rstd0_b, vec_attn)
            _mxu_qgkv(cb, w_qgkv_r, 0)
            _attn_qkv_prep_batch(ca, vec_attn, 0)
        else:
            # Stage 1 inherits v_0..v_8 + lg_0..lg_8 directly from Stage 0 (0 prologue recompute!)
            _run_ar_static(ca, 8, vec_attn, _OFF_G_PA)
            _run_qgkv_and_ar_pair(
                ca,
                cb,
                w_qgkv_r,
                0,
                8,
                8,
                None,
                vec_attn,
                m_always_lo=9,
                m_max_lo=9,
                static_s=8,
            )
            _mxu_qgkv(cb, w_qgkv_r, 0)
            _attn_qkv_prep_batch(ca, vec_attn, 0)

        # Single outer 4-layer loop with exact 0%-waste AR(A) and 2-half lax.cond AR(B).
        dst_vr_a = ca.v_lo if stage_idx == 0 else ca.v_hi
        dst_vr_b = cb.v_lo if stage_idx == 0 else cb.v_hi
        dst_lr_a = ca.lg_lo if stage_idx == 0 else ca.lg_hi
        dst_lr_b = cb.lg_lo if stage_idx == 0 else cb.lg_hi
        q_blk_layer = 0 if stage_idx == 0 else 8
        ff_always_lo = 2 if stage_idx == 0 else 10
        ff_max_lo = 4 if stage_idx == 0 else 12
        ff_always_hi = 6 if stage_idx == 0 else 14
        ff_max_hi = 8 if stage_idx == 0 else 16
        na_always_lo = 3 if stage_idx == 0 else 11
        na_max_lo = 3 if stage_idx == 0 else 11
        na_always_hi = 5 if stage_idx == 0 else 13
        na_max_hi = 7 if stage_idx == 0 else 15

        def _layer_body(l_loc: Any, _: None) -> None:
            l_abs = stage_idx * 4 + l_loc
            s_ff = 2 * l_abs + 1
            s_next_a = 2 * l_abs + 2
            slot_attn = (2 * l_loc + 1) if stage_idx == 0 else (2 * l_loc)
            slot_ff = (2 * l_loc + 2) if stage_idx == 0 else (2 * l_loc + 1)
            q_off_ff = (2 * l_loc) if stage_idx == 0 else (2 * l_loc + 1)
            q_off_next_a = (2 * l_loc + 1) if stage_idx == 0 else (2 * l_loc + 2)

            # Attention Batch 0 & Batch 1 (zero `scf.for`, 100% MXU || VPU overlap!)
            _attn_qkt_slots(ca)
            _unpack_vec_ff(vec_8_r, l_loc, vec_ff)
            _attn_qkv_prep_batch(cb, vec_attn, 0)
            _attn_qkt_slots(cb)
            _attn_soft_slots(ca, mask_r)
            _attn_pv_slots(ca)
            _attn_soft_slots(cb, mask_r)
            _attn_pv_slots(cb)
            _attn_gate_batch(ca, 0)
            _attn_qkv_prep_batch(ca, vec_attn, 256)

            _attn_qkt_slots(ca)
            _attn_gate_batch(cb, 0)
            _attn_qkv_prep_batch(cb, vec_attn, 256)
            _attn_qkt_slots(cb)
            _attn_soft_slots(ca, mask_r)
            _attn_pv_slots(ca)
            _attn_soft_slots(cb, mask_r)
            _attn_pv_slots(cb)
            _attn_gate_batch(ca, 256)

            # W_o(A) || gate(B, 1) -> W_o(B) || post_norm_attn(A) -> cache_lg(A) || post_norm(B)
            _mxu_wo(ca, w_o_r, l_loc)
            _attn_gate_batch(cb, 256)
            _mxu_wo(cb, w_o_r, l_loc)
            rs_a = _post_norm_store_and_rstd(ca, vec_attn, _OFF_G_POST_A, dst_vr_a, slot_attn)
            _cache_logits_mxu_ref(dst_vr_a, dst_lr_a, slot_attn, q_hilo_r, rs_a)
            rs_b = _post_norm_store_and_rstd(cb, vec_attn, _OFF_G_POST_A, dst_vr_b, slot_attn)
            _cache_logits_mxu_ref(dst_vr_b, dst_lr_b, slot_attn, q_hilo_r, rs_b)

            # FFN: AR_ff(A) -> FF0(A)||AR_ff(B) -> FF0(B)||GELU(A) -> FF2(A)||GELU(B)
            _run_ar_dyn_a(
                ca,
                s_ff,
                q_blk_layer,
                q_off_ff,
                vec_ff,
                _FF_OFF_G_PF,
                m_always_lo=ff_always_lo,
                m_max_lo=ff_max_lo,
                m_always_hi=ff_always_hi,
                m_max_hi=ff_max_hi,
                use_hi=(l_loc >= 2),
            )
            _run_ff0_and_ar_pair(
                ca,
                cb,
                w_ff0_r,
                l_loc,
                s_ff,
                q_blk_layer,
                q_off_ff,
                vec_ff,
                m_always_lo=ff_always_lo,
                m_max_lo=ff_max_lo,
                m_always_hi=ff_always_hi,
                m_max_hi=ff_max_hi,
                use_hi=(l_loc >= 2),
            )
            _mxu_ff0(cb, w_ff0_r, l_loc)
            _bias_gelu_all(ca, vec_ff)
            _mxu_ff2(ca, w_ff2_r, l_loc)
            _bias_gelu_all(cb, vec_ff)

            # FF2(B) || post_norm_ff(A) -> cache_lg(A) || post_norm_ff(B) -> cache_lg(B)
            _mxu_ff2(cb, w_ff2_r, l_loc)
            rs_fa = _post_norm_store_and_rstd(ca, vec_ff, _FF_OFF_G_POST_F, dst_vr_a, slot_ff)
            _cache_logits_mxu_ref(dst_vr_a, dst_lr_a, slot_ff, q_hilo_r, rs_fa)
            rs_fb = _post_norm_store_and_rstd(cb, vec_ff, _FF_OFF_G_POST_F, dst_vr_b, slot_ff)
            _cache_logits_mxu_ref(dst_vr_b, dst_lr_b, slot_ff, q_hilo_r, rs_fb)

            # Bridge into next layer l_loc + 1 when l_loc < 3
            @pl.when(l_loc < 3)
            def _bridge_next():
                next_l = jnp.minimum(l_loc + 1, 3)
                _unpack_vec_attn(vec_8_r, next_l, vec_attn)
                _run_ar_dyn_a(
                    ca,
                    s_next_a,
                    q_blk_layer,
                    q_off_next_a,
                    vec_attn,
                    _OFF_G_PA,
                    m_always_lo=na_always_lo,
                    m_max_lo=na_max_lo,
                    m_always_hi=na_always_hi,
                    m_max_hi=na_max_hi,
                    use_hi=(l_loc >= 1),
                )
                _run_qgkv_and_ar_pair(
                    ca,
                    cb,
                    w_qgkv_r,
                    next_l,
                    s_next_a,
                    q_blk_layer,
                    q_off_next_a,
                    vec_attn,
                    m_always_lo=na_always_lo,
                    m_max_lo=na_max_lo,
                    m_always_hi=na_always_hi,
                    m_max_hi=na_max_hi,
                    use_hi=(l_loc >= 1),
                )
                _mxu_qgkv(cb, w_qgkv_r, next_l)
                _attn_qkv_prep_batch(ca, vec_attn, 0)

        lax.fori_loop(0, 4, _layer_body, None)

        # Stage 1 epilogue: Final Full-AttnRes (s=16, M=17; pure VPU -> exact 2-source loop)
        if stage_idx == 1:
            _run_ar_static(
                ca,
                V711_NUM_QUERIES,
                g_fin_t_r,
                0,
                transpose_out=True,
                y_out_r=y_out_r,
            )
            _run_ar_static(
                cb,
                V711_NUM_QUERIES,
                g_fin_t_r,
                0,
                transpose_out=True,
                y_out_r=y_out_r,
            )

    return _kernel


def _hydra711_stage_4l_vmem_pallas(
    stage_idx: int,
    stage_inputs: tuple[jax.Array, ...],
    w: Hydra711VmemWeights,
    mask_128: jax.Array,
    *,
    sb_c: int,
    rms_eps: float,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> Any:
    """One 4-layer pinned-weight zero-spill VMEM stage (`stage_idx=0`: L0..L3; `1`: L4..L7+fin).

    Uses a single outer `lax.fori_loop(0, 4, _layer_body)` with flat `MXU || VPU` overlap across
    Attention, PostNorm, GELU, and lock-step 256-aligned `FF0`/`QGKV` || `AR(B)`, strictly
    `<= 22` peak live VREGs everywhere (zero spills, zero `VMEM_RAW_WAIT`), exact 0%-waste
    `AR(A)`, and `<= 780 KiB` Mosaic bytecode (`~1%` IMEM DMA).
    """
    assert stage_idx in (0, 1)
    n_tiles = int(stage_inputs[0].shape[0])
    m_c = sb_c * 128
    n_pairs_sb = sb_c // 2
    n_slots = 2 * n_pairs_sb  # 4 for Dual-512, 2 for Dual-256
    n_src_max = 9 if stage_idx == 0 else V711_NUM_SOURCES
    W = V711_WIDTH
    F = V711_FF
    eps = float(rms_eps)
    inv_w = _INV_W
    inv_sqrt_w = _INV_SQRT_W
    inv_hd = _INV_HD
    scale_log2 = _SCALE_LOG2
    log2e = _LOG2E

    vpu_helpers = _make_stage4l_vpu_helpers(
        sb_c=sb_c,
        W=W,
        inv_w=inv_w,
        eps=eps,
        inv_sqrt_w=inv_sqrt_w,
        log2e=log2e,
    )
    attnres_helpers = _make_stage4l_attnres_helpers(
        sb_c=sb_c,
        W=W,
        F=F,
        inv_w=inv_w,
        eps=eps,
        vpu_helpers=vpu_helpers,
    )
    core_helpers = _make_stage4l_core_helpers(
        sb_c=sb_c,
        n_pairs_sb=n_pairs_sb,
        n_slots=n_slots,
        W=W,
        F=F,
        eps=eps,
        inv_hd=inv_hd,
        scale_log2=scale_log2,
    )
    _kernel = _make_stage4l_kernel(
        stage_idx=stage_idx,
        n_slots=n_slots,
        vpu_helpers=vpu_helpers,
        attnres_helpers=attnres_helpers,
        core_helpers=core_helpers,
    )

    # Assemble BlockSpecs & scratch buffers
    in_specs: list[Any] = []
    call_args: list[Any] = []
    if stage_idx == 0:
        in_specs.append(pl.BlockSpec((None, 2, m_c, W), lambda i: (i, 0, 0, 0)))
        call_args.append(stage_inputs[0])
    else:
        in_specs.extend(
            [
                pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
                pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
                pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
                pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
            ]
        )
        call_args.extend(stage_inputs)

    in_specs.extend(
        [
            pl.BlockSpec((4, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, W, F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((4, 8, _VEC_ROWS), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((32, W), lambda i: (0, 0)),
            pl.BlockSpec((128, 128), lambda i: (0, 0)),
        ]
    )
    call_args.extend([w.w_qgkv, w.w_o, w.w_ff0, w.w_ff2, w.vec_8, w.q_ar_hilo, mask_128])
    if stage_idx == 1:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(w.g_fin_t)

    if stage_idx == 0:
        out_shape: Any = (
            jax.ShapeDtypeStruct((n_tiles, 9, W, m_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, 9, W, m_c), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, 9, 16, m_c), jnp.float32),
            jax.ShapeDtypeStruct((n_tiles, 9, 16, m_c), jnp.float32),
        )
        out_specs: Any = (
            pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, 9, W, m_c), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, 9, 16, m_c), lambda i: (i, 0, 0, 0)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((n_tiles, 2, m_c, W), jnp.bfloat16)
        out_specs = pl.BlockSpec((None, 2, m_c, W), lambda i: (i, 0, 0, 0))

    scratch_list: list[Any] = []
    for _ in range(2):
        if stage_idx == 1:
            scratch_list.extend(
                [
                    pltpu.VMEM((8, W, m_c), jnp.bfloat16),  # v_hi (4.00 MiB)
                    pltpu.VMEM((8, 16, m_c), jnp.float32),  # lg_hi (0.50 MiB)
                ]
            )
        scratch_list.extend(
            [
                pltpu.VMEM((n_src_max, 8, m_c), jnp.float32),  # alpha_buf
                pltpu.VMEM((W, m_c), jnp.float32),  # xin_t (1.00 MiB)
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t (0.50 MiB)
                pltpu.VMEM((4 * W, m_c), jnp.bfloat16),  # big_t (2.00 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # q_mat (0.50 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # k_mat (0.50 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # v_mat (0.50 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # s_buf (1.00 MiB)
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # pT_buf (0.50 MiB)
            ]
        )
    scratch_list.extend(
        [
            pltpu.VMEM((_VEC_ATTN_ROWS, 128), jnp.float32),  # vec_attn (1.00 MiB)
            pltpu.VMEM((_VEC_FF_ROWS, 128), jnp.float32),  # vec_ff (1.19 MiB)
        ]
    )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"hydra711_s{stage_idx}_4l_vmem_bf16_mc{m_c}",
        out_shape=out_shape,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)


def _hydra711_2x4l_vmem_pallas(
    x_tiled: jax.Array,  # [n_tiles, 2, m_c, 512] bf16
    w: Hydra711VmemWeights,
    mask_128: jax.Array,
    *,
    sb_c: int,
    rms_eps: float,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Two-stage 2x4L pinned-weight zero-sync VMEM Hydra 7.1.1 BF16 backbone."""
    v08_a, v08_b, lg08_a, lg08_b = _hydra711_stage_4l_vmem_pallas(
        0,
        (x_tiled,),
        w,
        mask_128,
        sb_c=sb_c,
        rms_eps=rms_eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
    return _hydra711_stage_4l_vmem_pallas(
        1,
        (v08_a, v08_b, lg08_a, lg08_b),
        w,
        mask_128,
        sb_c=sb_c,
        rms_eps=rms_eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )


def hydra711_rollout_pallas_tiled(
    x_tiled: jax.Array,  # [n_tiles, 2, m_c, 512] bf16
    weights: Hydra711VmemWeights | Any,
    *,
    rms_eps: float = 1.0e-6,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Run 2x4L pinned-weight VMEM Hydra 7.1.1 directly on `[n_tiles, 2, m_c, 512]` BF16."""
    if x_tiled.ndim != 4 or x_tiled.shape[1] != 2 or x_tiled.shape[3] != V711_WIDTH:
        raise ValueError(f"Expected x_tiled shape [n_tiles, 2, m_c, 512], got {x_tiled.shape}")
    m_c = int(x_tiled.shape[2])
    if m_c not in (256, 512):
        raise ValueError(f"Expected m_c in (256, 512), got {m_c}")
    sb_c = m_c // 128
    packed = (
        weights if isinstance(weights, Hydra711VmemWeights) else pack_hydra711_vmem_weights(weights)
    )
    mask_128 = jnp.asarray(_MASK_128_NP, dtype=jnp.float32)
    return _hydra711_2x4l_vmem_pallas(
        x_tiled if x_tiled.dtype == jnp.bfloat16 else x_tiled.astype(jnp.bfloat16),
        packed,
        mask_128,
        sb_c=sb_c,
        rms_eps=rms_eps,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
    )
