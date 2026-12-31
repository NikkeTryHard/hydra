"""TPU v6e backbone Pallas kernels: mini_bwd_dual512."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu

from .mini_bwd_dual512_kernel import _make_mini_dual512_bwd_kernel
from .mini_bwd_ffn import _rmsnorm_bwd_accum_tile, _rmsnorm_recomp_tile
from .mini_common import _copy_t_tile, _lp_kw, _NoArBwdCohort


def _stage_bwd_dual512_noar_pallas(
    stage_idx: int,
    coh_act_inputs: tuple[tuple[jax.Array, ...], ...],
    dh_in_pair: tuple[jax.Array, jax.Array] | None,
    coh_lse_inputs: tuple[jax.Array, jax.Array],
    d_enc_tiled: jax.Array | None,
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
    stage_depth: int,
    act_layout: str,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Dual-512 (`m_tile = 1024 = 512A + 512B`) Ping-Pong BWD Pallas kernel (`2x3L` / `1x6L` / `3x2L`).

    Base-pointer-disjoint Cohort A || Cohort B VPU || MXU interleaving across FFN BWD, 2-pair
    Attention BWD, and seamless cross-layer `l_loc -> l_loc - 1` bridges, preserving exact BF16/FP32
    math and `(ti, A)` -> `(ti, B)` `dW` summation order vs Single-512 BWD.

    Exact VMEM accounting for `5m_clean` (`D=6, W=256, F=512, H=4, sb_c=4, m_c=512, n_coh=2`):
    - `2x3L` (`stage_depth=3`, default):
      * S1 (peak): `8.69` w + `10.63` dW + `14.88` 2-coh scratch + `9.19` 2x I/O = `43.38 MiB`
      * S0:        `8.63` w + `10.50` dW + `14.88` 2-coh scratch + `8.19` 2x I/O = `42.19 MiB`
    - `1x6L` (`stage_depth=6`, opt-in):
      * S0:        `17.31` w + `21.13` dW + `14.88` 2-coh scratch + `15.38` 2x I/O = `68.69 MiB`
    - `3x2L` (`stage_depth=2`, opt-in):
      * S2 (peak): `5.81` w + `7.13` dW + `14.88` 2-coh scratch + `7.13` 2x I/O = `34.94 MiB`
    """
    assert depth == 6 and stage_depth in (2, 3, 6) and depth % stage_depth == 0
    assert act_layout in ("packed_all", "packed_stage", "unpacked")
    n_stages = depth // stage_depth
    assert 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots_qk = n_pairs * n_pairs_sb
    n_coh = 2

    first_act = coh_act_inputs[0][0]
    n_tiles = first_act.shape[0]
    W = first_act.shape[-2]
    H_pad = coh_lse_inputs[0].shape[3]
    assert H % 2 == 0 and W == H * 64 and F >= W
    big_w = max(2 * F, 4 * W)

    has_fin = is_last
    is_s0 = stage_idx == 0
    n_dw_outs = 10 if has_fin else 9
    n_act_args = len(coh_act_inputs[0])

    (
        _load_mask_denc,
        _run_final_norm_bwd,
        _ffn_dy_ref,
        _vpu_ffn_prep,
        _mxu_ffn_fwd_dact,
        _mxu_ffn_dln,
        _mxu_ffn_dw,
        _vpu_ffn_ln_bwd,
        _vpu_attn_prep,
        _mxu_attn_fwd_dog,
        _mxu_attn_dwo,
        _mxu_attn_dln,
        _mxu_attn_dwqgkv,
        _vpu_attn_ln_bwd,
    ) = _make_mini_dual512_helpers(
        F,
        W,
        eps,
        is_s0,
        sb_c,
        stage_depth,
    )

    _bwd_kernel = _make_mini_dual512_bwd_kernel(
        F,
        H,
        W,
        _mxu_attn_dln,
        _mxu_attn_dwo,
        _mxu_attn_dwqgkv,
        _mxu_attn_fwd_dog,
        _mxu_ffn_dln,
        _mxu_ffn_dw,
        _mxu_ffn_fwd_dact,
        _run_final_norm_bwd,
        _vpu_attn_ln_bwd,
        _vpu_attn_prep,
        _vpu_ffn_ln_bwd,
        _vpu_ffn_prep,
        act_layout,
        eps,
        has_fin,
        is_s0,
        m_c,
        n_act_args,
        n_coh,
        n_dw_outs,
        n_pairs,
        n_pairs_sb,
        n_slots_qk,
        n_tiles,
        sb_c,
        stage_depth,
    )

    # Assemble in_specs, out_shape, out_specs, scratch_shapes, call_args
    in_specs: list[Any] = []
    call_args: list[Any] = []
    for ci in range(n_coh):
        raw_a = coh_act_inputs[ci]
        if act_layout == "packed_all":
            in_specs.append(
                pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, stage_idx, 0, 0))
            )
            call_args.append(raw_a[0])
            if has_fin:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
                call_args.append(raw_a[1])
        elif act_layout == "packed_stage":
            if has_fin:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
                call_args.append(raw_a[0])
                in_specs.append(
                    pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, 0, 0, 0))
                )
                call_args.append(raw_a[1])
            else:
                in_specs.append(
                    pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, 0, 0, 0))
                )
                call_args.append(raw_a[0])
        else:
            for arr in raw_a:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
                call_args.append(arr)

    if not has_fin:
        assert dh_in_pair is not None
        for arr in dh_in_pair:
            in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
            call_args.append(arr)

    lse_stage_idx = stage_idx if act_layout == "packed_all" else 0
    for ci in range(n_coh):
        in_specs.append(
            pl.BlockSpec(
                (None, stage_depth, sb_c, H_pad, 128), lambda i: (i, lse_stage_idx, 0, 0, 0)
            )
        )
        call_args.append(coh_lse_inputs[ci])

    if has_fin:
        assert d_enc_tiled is not None
        in_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
        call_args.append(d_enc_tiled)

    in_specs.extend(
        [
            pl.BlockSpec((stage_depth, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 4 * W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, 2 * F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 2 * F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, H, 128, 128), lambda i: (stage_idx, 0, 0, 0)),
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
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
    else:
        for _ in range(n_coh):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))

    dw_shape_list = [
        (stage_depth, W, 4 * W),
        (stage_depth, W, W),
        (stage_depth, W, 2 * F),
        (stage_depth, W, F),
        (stage_depth, W, 128),
        (stage_depth, W, 128),
        (stage_depth, W, 128),
        (stage_depth, W, 128),
    ]
    if has_fin:
        dw_shape_list.append((W, 128))
    dw_shape_list.append((stage_depth, H, 128, 128))

    for shp in dw_shape_list:
        out_shapes.append(jax.ShapeDtypeStruct(shp, jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    scratch_list: list[Any] = [pltpu.VMEM(shp, jnp.float32) for shp in dw_shape_list]
    for _ in range(n_coh):
        scratch_list.extend(
            [
                pltpu.VMEM((W, m_c), jnp.float32),  # dh_t_acc
                pltpu.VMEM((2, 8, m_c), jnp.float32),  # rstd_buf
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # dy_t
                pltpu.VMEM((W, m_c), jnp.float32),  # dln_t
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_a
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_b
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # dact_t
                pltpu.VMEM((n_slots_qk, 256, 256), jnp.bfloat16),  # q_mat
                pltpu.VMEM((n_slots_qk, 256, 256), jnp.bfloat16),  # k_mat
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # v_mat
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # do_mat
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # s_buf
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # dv_buf
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # pT_buf
                pltpu.VMEM((n_slots_qk, 64, 128), jnp.float32),  # r_buf
                pltpu.VMEM((n_pairs_sb, 32, 128), jnp.float32),  # D_buf
            ]
        )
    scratch_list.append(pltpu.SemaphoreType.DMA((n_dw_outs,)))

    if stage_depth == depth:
        k_name = f"hydra_bvt_noar_d{depth}_1x{depth}_dual512_bwd"
    elif stage_depth == 3:
        k_name = f"hydra_bvt_noar_d{depth}_2x3_s{stage_idx}_dual512_bwd"
    else:
        k_name = f"hydra_bvt_noar_d{depth}_s{stage_idx}_dual512_bwd"

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name=k_name,
        out_shape=tuple(out_shapes),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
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


def _make_mini_dual512_helpers(
    F,
    W,
    eps,
    is_s0,
    sb_c,
    stage_depth,
):
    def _load_mask_denc(c: _NoArBwdCohort, denc_r) -> None:
        tok_ok_64_f = (
            jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (64, 128)) < 117
        ).astype(jnp.float32)
        for sb in range(sb_c):
            s0 = sb * 128
            r_src = c.row_off + s0
            for ch in range(0, W, 128):
                de_bf = jnp.swapaxes(denc_r[r_src : r_src + 128, ch : ch + 128], 0, 1)
                c.dln_t[ch : ch + 64, s0 : s0 + 128] = (
                    de_bf[0:64, :].astype(jnp.float32) * tok_ok_64_f
                )
                c.dln_t[ch + 64 : ch + 128, s0 : s0 + 128] = (
                    de_bf[64:128, :].astype(jnp.float32) * tok_ok_64_f
                )

    def _run_final_norm_bwd(c: _NoArBwdCohort, denc_r, gfin_t_r, dgfin_t_acc) -> None:
        _load_mask_denc(c, denc_r)
        h_fin = c.h_acts[2 * stage_depth]
        _rmsnorm_recomp_tile(h_fin, gfin_t_r, None, None, c.rstd_buf, W=W, sb_c=sb_c, eps=eps)
        _rmsnorm_bwd_accum_tile(
            h_fin,
            gfin_t_r,
            None,
            c.dln_t,
            c.rstd_buf,
            dgfin_t_acc,
            c.dh_t_acc,
            W=W,
            sb_c=sb_c,
            init_src="zero",
        )

    def _h_slot(c: _NoArBwdCohort, idx: Any):
        return c.h_blk.at[idx] if c.h_blk is not None else c.h_acts[idx]

    def _ffn_dy_ref(c: _NoArBwdCohort, use_dh_in: bool):
        return c.dh_in if use_dh_in else c.dy_t

    def _vpu_ffn_prep(c: _NoArBwdCohort, l_loc: Any, gpf_t_r, *, use_dh_in: bool) -> None:
        if not use_dh_in:
            _copy_t_tile(c.dh_t_acc, c.dy_t, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        _rmsnorm_recomp_tile(
            _h_slot(c, 2 * l_loc + 1), gpf_t_r, l_loc, c.ln_t, c.rstd_buf, W=W, sb_c=sb_c, eps=eps
        )

    def _mxu_ffn_fwd_dact(
        c: _NoArBwdCohort, l_loc: Any, wgu_r, wdn_t_r, *, use_dh_in: bool
    ) -> None:
        dy_ref = _ffn_dy_ref(c, use_dh_in)
        c.big_a[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        c.dact_t[...] = lax.dot_general(
            wdn_t_r[l_loc, :, :],
            dy_ref[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_ffn_dln(c: _NoArBwdCohort, l_loc: Any, wgu_t_r) -> None:
        c.dln_t[...] = lax.dot_general(
            wgu_t_r[l_loc, :, :],
            c.big_b[0 : 2 * F, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_ffn_dw(
        c: _NoArBwdCohort, l_loc: Any, dwdn_acc, dwgu_t_acc, *, use_dh_in: bool
    ) -> None:
        dy_ref = _ffn_dy_ref(c, use_dh_in)
        dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
            dy_ref[...],
            c.act_t[...],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
            c.ln_t[...],
            c.big_b[0 : 2 * F, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _vpu_ffn_ln_bwd(
        c: _NoArBwdCohort, l_loc: Any, gpf_t_r, dgpf_t_acc, *, use_dh_in: bool
    ) -> None:
        _rmsnorm_bwd_accum_tile(
            _h_slot(c, 2 * l_loc + 1),
            gpf_t_r,
            l_loc,
            c.dln_t,
            c.rstd_buf,
            dgpf_t_acc,
            c.dh_t_acc,
            W=W,
            sb_c=sb_c,
            init_src=c.dh_in if use_dh_in else None,
        )

    def _vpu_attn_prep(c: _NoArBwdCohort, l_loc: Any, gpa_t_r) -> None:
        _copy_t_tile(c.dh_t_acc, c.dy_t, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        _rmsnorm_recomp_tile(
            _h_slot(c, 2 * l_loc), gpa_t_r, l_loc, c.ln_t, c.rstd_buf, W=W, sb_c=sb_c, eps=eps
        )

    def _mxu_attn_fwd_dog(c: _NoArBwdCohort, l_loc: Any, wqgkv_r, wo_t_r) -> None:
        c.big_a[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        c.dact_t[0:W, :] = lax.dot_general(
            wo_t_r[l_loc, :, :],
            c.dy_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_attn_dwo(c: _NoArBwdCohort, l_loc: Any, dwo_acc) -> None:
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            c.dy_t[...],
            c.act_t[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_attn_dln(c: _NoArBwdCohort, l_loc: Any, wqgkv_t_r) -> None:
        c.dln_t[...] = lax.dot_general(
            wqgkv_t_r[l_loc, :, :],
            c.big_b[0 : 4 * W, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_attn_dwqgkv(c: _NoArBwdCohort, l_loc: Any, dwqgkv_t_acc) -> None:
        dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
            c.ln_t[...],
            c.big_b[0 : 4 * W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _vpu_attn_ln_bwd(
        c: _NoArBwdCohort,
        l_loc: Any,
        gpa_t_r,
        dgpa_t_acc,
        dh0_out,
        *,
        is_stage_exit: bool,
    ) -> None:
        _rmsnorm_bwd_accum_tile(
            _h_slot(c, 2 * l_loc),
            gpa_t_r,
            l_loc,
            c.dln_t,
            c.rstd_buf,
            dgpa_t_acc,
            c.dh_t_acc,
            W=W,
            sb_c=sb_c,
            init_src=None,
            out_bf16=c.dh_out if (is_stage_exit and not is_s0) else None,
            transpose_out=dh0_out if (is_stage_exit and is_s0) else None,
            row_off=c.row_off,
        )

    return (
        _load_mask_denc,
        _run_final_norm_bwd,
        _ffn_dy_ref,
        _vpu_ffn_prep,
        _mxu_ffn_fwd_dact,
        _mxu_ffn_dln,
        _mxu_ffn_dw,
        _vpu_ffn_ln_bwd,
        _vpu_attn_prep,
        _mxu_attn_fwd_dog,
        _mxu_attn_dwo,
        _mxu_attn_dln,
        _mxu_attn_dwqgkv,
        _vpu_attn_ln_bwd,
    )
