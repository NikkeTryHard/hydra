"""Pallas kernel builder for the mini no-AttnRes dual-1024/dual-512 vertical rollout."""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.rollout.mini_vh_epilogue import (
    StackedMiniValueHeadWeights,
    _attn_gate_p,
    _attn_pv_p,
    _attn_qkt_p,
    _attn_qkv_prep_p,
    _attn_soft_p,
    _eval_vh_cohort,
    _init_paired_2sb_zeros,
    _NoArRolloutCohort,
    _res_add_and_rpa_cohort,
    _rmsnorm_fwd_cohort,
    _swiglu_cohort,
    _transpose_entry_cohort,
)

if TYPE_CHECKING:
    from hydra3_tpu.kernels.arch.v6e.rollout.mini_op import StackedMiniNoArRolloutWeights


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


def _stage_rollout_noar_pallas(
    stage_idx: int,
    stage_inputs: tuple[jax.Array, ...],
    sw: StackedMiniNoArRolloutWeights,
    *,
    depth: int,
    stage_depth: int,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    vh_w: StackedMiniValueHeadWeights | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one `stage_depth`-layer zero-AttnRes Rollout Pallas kernel (`1xD` fused or `2L` stage).

    Exact explicit VMEM (`5m_clean` `W=256, F=512, H=4, D=6, 1x6L`, 1-pair attention scratch):
    - Dual-1024 (`sb_c=8, m_c=1024, m_tile=2048`): `30.44 MiB` (`11.31` w + `15.12` scr + `4.00` io2x)
    - Dual-1024 + fused ValueHead (`vh_w != None`): `27.39 MiB` (`-3.05 MiB` net; `0` `enc_sb` HBM!)
    - Dual-512  (`sb_c=4, m_c=512,  m_tile=1024`): `20.88 MiB` (`11.31` w + `7.56`  scr + `2.00` io2x)
    """
    assert depth in (2, 4, 6) and stage_depth in (2, depth) and depth % stage_depth == 0
    n_stages = depth // stage_depth
    assert 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_coh = 2 if dual else 1
    use_vh = bool(is_last and (vh_w is not None))
    n_r_coh = n_pairs_sb * 8

    if stage_idx == 0:
        x_tiled = stage_inputs[0]
        n_tiles, _, W = x_tiled.shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)
    inv_sqrt_w_py = float(1.0 / math.sqrt(float(W)))

    def _mxu_wqgkv(c: _NoArRolloutCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _NoArRolloutCohort, wo_r, l_loc: int, *, compute_rpa: bool = True) -> None:
        skip_src = c.h_in_t if l_loc == 0 else c.h_t
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            skip_src, proj, c.h_t, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

    def _mxu_wgu(c: _NoArRolloutCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(
        c: _NoArRolloutCohort,
        wdn_r,
        l_loc: int,
        dst_is_stage_out: bool,
        *,
        compute_rpa: bool,
    ) -> None:
        dst = c.h_out_t if dst_is_stage_out else c.h_t
        proj = lax.dot_general(
            wdn_r[l_loc, :, :],
            c.act_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            c.h_t, proj, dst, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

    def _kernel(*args):
        pos = 0
        # 1. Stage inputs
        if stage_idx == 0:
            x_ref = args[pos]
            pos += 1
            in_h_refs: tuple[Any, ...] = ()
        else:
            x_ref = None
            in_h_refs = tuple(args[pos : pos + n_coh])
            pos += n_coh

        # 2. `stage_depth`-layer weights
        wqgkv_r, wo_r, wgu_r, wdn_r = args[pos : pos + 4]
        pos += 4
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        bht_r = args[pos]
        pos += 1
        if is_last:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None
        if use_vh:
            (
                vh_seeds_r,
                vh_win_r,
                vh_bin_r,
                vh_wsb1_r,
                vh_wsb2_r,
                vh_whead_r,
                vh_bhead_r,
                vh_alpha_r,
            ) = args[pos : pos + 8]
            pos += 8
        else:
            vh_seeds_r = vh_win_r = vh_bin_r = vh_wsb1_r = None
            vh_wsb2_r = vh_whead_r = vh_bhead_r = vh_alpha_r = None

        # 3. Stage outputs
        if is_last:
            h_outs: tuple[Any, ...] = ()
            y_ref = args[pos]
            pos += 1
        else:
            h_outs = tuple(args[pos : pos + n_coh])
            pos += n_coh
            y_ref = None

        # 4. Disjoint per-cohort scratch buffers (1-pair attention scratch + rpa_buf)
        cohorts: list[_NoArRolloutCohort] = []
        for ci in range(n_coh):
            h_t = args[pos]
            pos += 1
            ln_t, ag_t, big_t, act_t, rpa_buf = args[pos : pos + 5]
            pos += 5
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _NoArRolloutCohort(
                    h_in_t=h_t if stage_idx == 0 else in_h_refs[ci],
                    h_t=h_t,
                    h_out_t=None if is_last else h_outs[ci],
                    ln_t=ln_t,
                    ag_t=ag_t,
                    big_t=big_t,
                    act_t=act_t,
                    rpa_buf=rpa_buf,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    s_buf=s_buf,
                    pT_buf=pT_buf,
                    row_off=ci * m_c,
                )
            )
        if use_vh:
            vh_p_buf, vh_h0_buf = args[pos : pos + 2]
            pos += 2
        else:
            vh_p_buf = vh_h0_buf = None
        assert pos == len(args)

        _eval_vh = partial(
            _eval_vh_cohort,
            y_ref=y_ref,
            gfin_t_r=gfin_t_r,
            vh_seeds_r=vh_seeds_r,
            vh_win_r=vh_win_r,
            vh_bin_r=vh_bin_r,
            vh_wsb1_r=vh_wsb1_r,
            vh_wsb2_r=vh_wsb2_r,
            vh_whead_r=vh_whead_r,
            vh_bhead_r=vh_bhead_r,
            vh_alpha_r=vh_alpha_r,
            vh_p_buf=vh_p_buf,
            vh_h0_buf=vh_h0_buf,
            W=W,
            sb_c=sb_c,
            eps=eps,
            n_pairs_sb=n_pairs_sb,
            n_r_coh=n_r_coh,
            inv_sqrt_w_py=inv_sqrt_w_py,
        )

        @pl.when(pl.program_id(0) == 0)
        def _init():
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, n_pairs_sb)

        dst_out_last = not is_last

        if not dual:
            c = cohorts[0]
            if stage_idx == 0:
                _transpose_entry_cohort(x_ref, c.h_t, W=W, sb_c=sb_c, row_off=0)
            for l_loc in range(stage_depth):
                h_src_a = c.h_in_t if l_loc == 0 else c.h_t
                _rmsnorm_fwd_cohort(
                    h_src_a,
                    gpa_t_r,
                    l_loc,
                    c.ln_t,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    rpa_buf=c.rpa_buf,
                    use_precomputed_rpa=(l_loc > 0),
                )
                _mxu_wqgkv(c, wqgkv_r, l_loc)
                for p in range(n_pairs):
                    _attn_qkv_prep_p(c, gqt_r, gkt_r, l_loc, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
                    _attn_qkt_p(c, n_pairs_sb=n_pairs_sb)
                    _attn_soft_p(c, bht_r, l_loc, p, n_pairs_sb=n_pairs_sb)
                    _attn_pv_p(c, n_pairs_sb=n_pairs_sb)
                    _attn_gate_p(c, p, W=W, n_pairs_sb=n_pairs_sb)
                _mxu_wo(c, wo_r, l_loc, compute_rpa=True)
                _rmsnorm_fwd_cohort(
                    c.h_t,
                    gpf_t_r,
                    l_loc,
                    c.ln_t,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    rpa_buf=c.rpa_buf,
                    use_precomputed_rpa=True,
                )
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                has_next = l_loc + 1 < stage_depth
                _mxu_wdn(
                    c,
                    wdn_r,
                    l_loc,
                    dst_out_last if not has_next else False,
                    compute_rpa=(has_next or is_last),
                )
            if use_vh:
                _eval_vh(c, 0)
            elif is_last:
                _rmsnorm_fwd_cohort(
                    c.h_t,
                    gfin_t_r,
                    None,
                    y_ref,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    transpose_out=True,
                    row_off=0,
                    rpa_buf=c.rpa_buf,
                    use_precomputed_rpa=True,
                )
            return

        # Phase-Shifted (`ATTN(A) || FFN(B)`) Base-Pointer-Disjoint Ping-Pong Schedule
        ca, cb = cohorts[0], cohorts[1]

        def _phase_ffn_attn(
            c_ffn: _NoArRolloutCohort,
            c_attn: _NoArRolloutCohort,
            l_ffn: int,
            l_attn: int,
            *,
            advance_ffn_next: bool,
        ) -> None:
            dst_out = dst_out_last if (l_ffn == stage_depth - 1) else False
            _rmsnorm_fwd_cohort(
                c_ffn.h_t,
                gpf_t_r,
                l_ffn,
                c_ffn.ln_t,
                W=W,
                sb_c=sb_c,
                eps=eps,
                rpa_buf=c_ffn.rpa_buf,
                use_precomputed_rpa=True,
            )
            _mxu_wgu(c_ffn, wgu_r, l_ffn)
            _attn_qkv_prep_p(c_attn, gqt_r, gkt_r, l_attn, 0, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
            _attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)

            _swiglu_cohort(c_ffn.big_t, c_ffn.act_t, F=F, sb_c=sb_c)
            _mxu_wdn(c_ffn, wdn_r, l_ffn, dst_out, compute_rpa=(advance_ffn_next or is_last))
            _attn_soft_p(c_attn, bht_r, l_attn, 0, n_pairs_sb=n_pairs_sb)
            _attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)

            _attn_gate_p(c_attn, 0, W=W, n_pairs_sb=n_pairs_sb)
            if advance_ffn_next:
                _rmsnorm_fwd_cohort(
                    c_ffn.h_t,
                    gpa_t_r,
                    l_ffn + 1,
                    c_ffn.ln_t,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    rpa_buf=c_ffn.rpa_buf,
                    use_precomputed_rpa=True,
                )
                _mxu_wqgkv(c_ffn, wqgkv_r, l_ffn + 1)

            for p in range(1, n_pairs):
                _attn_qkv_prep_p(
                    c_attn, gqt_r, gkt_r, l_attn, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
                _attn_soft_p(c_attn, bht_r, l_attn, p, n_pairs_sb=n_pairs_sb)
                _attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)
                _attn_gate_p(c_attn, p, W=W, n_pairs_sb=n_pairs_sb)
            _mxu_wo(c_attn, wo_r, l_attn, compute_rpa=True)

        # Prologue: establish half-layer phase shift (`ca` finishes L0 ATTN; `cb` preps L0 wqgkv)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, ca.h_t, W=W, sb_c=sb_c, row_off=ca.row_off)
        _rmsnorm_fwd_cohort(
            ca.h_in_t,
            gpa_t_r,
            0,
            ca.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
            rpa_buf=ca.rpa_buf,
            use_precomputed_rpa=False,
        )
        _mxu_wqgkv(ca, wqgkv_r, 0)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, cb.h_t, W=W, sb_c=sb_c, row_off=cb.row_off)
        _rmsnorm_fwd_cohort(
            cb.h_in_t,
            gpa_t_r,
            0,
            cb.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
            rpa_buf=cb.rpa_buf,
            use_precomputed_rpa=False,
        )
        _mxu_wqgkv(cb, wqgkv_r, 0)
        for p in range(n_pairs):
            _attn_qkv_prep_p(ca, gqt_r, gkt_r, 0, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
            _attn_qkt_p(ca, n_pairs_sb=n_pairs_sb)
            _attn_soft_p(ca, bht_r, 0, p, n_pairs_sb=n_pairs_sb)
            _attn_pv_p(ca, n_pairs_sb=n_pairs_sb)
            _attn_gate_p(ca, p, W=W, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0, compute_rpa=True)

        # Steady-state phase-shifted loop across all layers in stage
        for l_loc in range(stage_depth):
            has_next = l_loc + 1 < stage_depth
            _phase_ffn_attn(ca, cb, l_loc, l_loc, advance_ffn_next=has_next)
            if has_next:
                _phase_ffn_attn(cb, ca, l_loc, l_loc + 1, advance_ffn_next=True)

        # Epilogue: `cb` final FFN || `ca` final_norm, then `cb` final_norm
        last_l = stage_depth - 1
        _rmsnorm_fwd_cohort(
            cb.h_t,
            gpf_t_r,
            last_l,
            cb.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
            rpa_buf=cb.rpa_buf,
            use_precomputed_rpa=True,
        )
        _mxu_wgu(cb, wgu_r, last_l)
        if use_vh:
            _eval_vh(ca, 0)
        elif is_last:
            _rmsnorm_fwd_cohort(
                ca.h_t,
                gfin_t_r,
                None,
                y_ref,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=ca.row_off,
                rpa_buf=ca.rpa_buf,
                use_precomputed_rpa=True,
            )
        _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, last_l, dst_out_last, compute_rpa=is_last)
        if use_vh:
            _eval_vh(cb, n_r_coh)
        elif is_last:
            _rmsnorm_fwd_cohort(
                cb.h_t,
                gfin_t_r,
                None,
                y_ref,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=cb.row_off,
                rpa_buf=cb.rpa_buf,
                use_precomputed_rpa=True,
            )

    # Assemble specs & call arguments
    in_specs: list[Any] = []
    call_args: list[Any] = []
    if stage_idx == 0:
        in_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
        call_args.append(stage_inputs[0])
    else:
        for arr in stage_inputs:
            in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
            call_args.append(arr)

    in_specs.extend(
        [
            pl.BlockSpec((stage_depth, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, 2 * F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, H, 128, 128), lambda i: (stage_idx, 0, 0, 0)),
        ]
    )
    call_args.extend(
        [
            sw.w_qgkv_all,
            sw.w_o_all,
            sw.w_gu_all,
            sw.w_dn_all,
            sw.g_pa_t_all,
            sw.g_q_t_all,
            sw.g_k_t_all,
            sw.g_pf_t_all,
            sw.b_h_T_all,
        ]
    )
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(sw.g_fin_t)
    if use_vh:
        assert vh_w is not None
        in_specs.extend(
            [
                pl.BlockSpec((32, W), lambda i: (0, 0)),
                pl.BlockSpec((4, W, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((8, W), lambda i: (0, 0)),
                pl.BlockSpec((W, W), lambda i: (0, 0)),
                pl.BlockSpec((W, W), lambda i: (0, 0)),
                pl.BlockSpec((128, W), lambda i: (0, 0)),
                pl.BlockSpec((8, 128), lambda i: (0, 0)),
                pl.BlockSpec((8, 128), lambda i: (0, 0)),
            ]
        )
        call_args.extend(
            [
                vh_w.seeds_32,
                vh_w.w_in_4,
                vh_w.b_in_8,
                vh_w.w_sb1,
                vh_w.w_sb2,
                vh_w.w_head_128,
                vh_w.b_head_8,
                vh_w.alpha_8,
            ]
        )

    if use_vh:
        out_rows_vh = n_coh * n_r_coh
        out_shape: Any = jax.ShapeDtypeStruct((n_tiles, out_rows_vh, 128), jnp.float32)
        out_specs: Any = pl.BlockSpec((None, out_rows_vh, 128), lambda i: (i, 0, 0))
    elif is_last:
        out_shape = jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16)
        out_specs = pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0))
    else:
        out_shape = tuple(
            jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(n_coh)
        )
        out_specs = tuple(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(n_coh))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        scratch_list.extend(
            [
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # h_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ag_t
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_t
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t
                pltpu.VMEM((2, 8, m_c), jnp.float32),  # rpa_buf / online-softmax aux
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # q_mat (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # k_mat (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # v_mat (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # s_buf (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # pT_buf (1-pair)
            ]
        )
    if use_vh:
        scratch_list.extend(
            [
                pltpu.VMEM((n_r_coh, W), jnp.bfloat16),  # vh_p_buf
                pltpu.VMEM((n_r_coh, W), jnp.float32),  # vh_h0_buf
            ]
        )

    k_suf = "_vh" if use_vh else ""
    k_name = (
        f"hydra_rollout_noar_d{depth}_1x{depth}{k_suf}"
        if stage_depth == depth
        else f"hydra_rollout_noar_d{depth}_s{stage_idx}_2l{k_suf}"
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=k_name,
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
