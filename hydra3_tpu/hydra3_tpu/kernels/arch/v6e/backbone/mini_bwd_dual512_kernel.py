"""TPU v6e backbone Pallas kernels: mini_bwd_dual512_kernel."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl, pltpu

from .mini_bwd_ffn import (
    _bwd_dual_p_dqdk,
    _bwd_dual_p_ds,
    _bwd_dual_p_dvdp,
    _bwd_dual_p_gate,
    _bwd_dual_p_pv,
    _bwd_dual_p_qk,
    _bwd_dual_p_qknb,
    _bwd_dual_p_qkt,
    _bwd_dual_p_softv,
    _swiglu_bwd_cohort,
)
from .mini_common import _copy_t_tile, _init_paired_2sb_zeros, _NoArBwdCohort


def _make_mini_dual512_bwd_kernel(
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
):
    def _bwd_kernel(*args):
        pos = 0
        # 1. Per-cohort streaming activation inputs + dh_in + LSE + d_enc
        raw_acts_per_coh = []
        for _ in range(n_coh):
            raw_acts_per_coh.append(tuple(args[pos : pos + n_act_args]))
            pos += n_act_args
        if not has_fin:
            dh_in_refs: tuple[Any, ...] = tuple(args[pos : pos + n_coh])
            pos += n_coh
        else:
            dh_in_refs = (None, None)
        lse_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if has_fin:
            denc_r = args[pos]
            pos += 1
        else:
            denc_r = None

        # 2. `stage_depth`-layer weights
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r = args[pos : pos + 6]
        pos += 6
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        bht_r = args[pos]
        pos += 1
        if has_fin:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None

        # 3. Streaming gradient output(s) + HBM dW outputs
        if is_s0:
            dh0_out = args[pos]
            pos += 1
            dh_out_refs: tuple[Any, ...] = (None, None)
        else:
            dh0_out = None
            dh_out_refs = tuple(args[pos : pos + n_coh])
            pos += n_coh

        dw_outs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs

        # 4. Shared `stage_depth`-layer FP32 dW accumulators
        dw_accs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs
        if has_fin:
            (
                dwqgkv_t_acc,
                dwo_acc,
                dwgu_t_acc,
                dwdn_acc,
                dgpa_t_acc,
                dgqt_acc,
                dgkt_acc,
                dgpf_t_acc,
                dgfin_t_acc,
                dssum_acc,
            ) = dw_accs
        else:
            (
                dwqgkv_t_acc,
                dwo_acc,
                dwgu_t_acc,
                dwdn_acc,
                dgpa_t_acc,
                dgqt_acc,
                dgkt_acc,
                dgpf_t_acc,
                dssum_acc,
            ) = dw_accs
            dgfin_t_acc = None

        # 5. Base-pointer-disjoint per-cohort workspace scratch
        # Fold `l_loc` with `lax.fori_loop` on `fast12m` (`W=384, F=1024, H=6`, `3x2L` packed_all)
        # so Mosaic stays well under TPU v6e's ~4 MiB IMEM cap (zero IMEM overlay DMA swaps) while
        # preserving 3 stages, 0 extra `dh` HBM handoffs, and straight-line 3-pair Attention BWD.
        use_layer_loop = (
            W == 384 and F == 1024 and H == 6 and stage_depth == 2 and act_layout == "packed_all"
        )
        cohorts: list[_NoArBwdCohort] = []
        for ci in range(n_coh):
            raw_a = raw_acts_per_coh[ci]
            if act_layout == "packed_all":
                h_blk = raw_a[0]
                if has_fin:
                    h_slots = (*(h_blk.at[k] for k in range(2 * stage_depth)), raw_a[1])
                else:
                    h_slots = tuple(h_blk.at[k] for k in range(2 * stage_depth))
            elif act_layout == "packed_stage":
                if has_fin:
                    h_first, h_blk = raw_a[0], raw_a[1]
                    h_slots = (h_first, *(h_blk.at[k] for k in range(2 * stage_depth)))
                else:
                    h_blk = raw_a[0]
                    h_slots = tuple(h_blk.at[k] for k in range(2 * stage_depth))
            else:
                h_slots = raw_a

            dh_t_acc, rstd_buf, ln_t, dy_t, dln_t = args[pos : pos + 5]
            pos += 5
            big_a, big_b, act_t, dact_t = args[pos : pos + 4]
            pos += 4
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf = args[pos : pos + 9]
            pos += 9
            cohorts.append(
                _NoArBwdCohort(
                    h_acts=h_slots,
                    lse_r=lse_per_coh[ci],
                    dh_in=dh_in_refs[ci],
                    dh_out=dh_out_refs[ci],
                    row_off=ci * m_c,
                    dh_t_acc=dh_t_acc,
                    rstd_buf=rstd_buf,
                    ln_t=ln_t,
                    dy_t=dy_t,
                    dln_t=dln_t,
                    big_a=big_a,
                    big_b=big_b,
                    act_t=act_t,
                    dact_t=dact_t,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    do_mat=do_mat,
                    s_buf=s_buf,
                    dv_buf=dv_buf,
                    pT_buf=pT_buf,
                    r_buf=r_buf,
                    D_buf=D_buf,
                    h_blk=raw_a[0] if use_layer_loop else None,
                )
            )

        dma_sems = args[pos]
        pos += 1
        assert pos == len(args)

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            # Zero per-layer to keep peak VREG pressure bounded even for 1x6L BWD
            z_wq = jnp.zeros((W, 4 * W), dtype=jnp.float32)
            z_wo = jnp.zeros((W, W), dtype=jnp.float32)
            z_wg = jnp.zeros((W, 2 * F), dtype=jnp.float32)
            z_wd = jnp.zeros((W, F), dtype=jnp.float32)
            z_g = jnp.zeros((W, 128), dtype=jnp.float32)
            z_ds = jnp.zeros((H, 128, 128), dtype=jnp.float32)
            for l_i in range(stage_depth):
                dwqgkv_t_acc[l_i, :, :] = z_wq
                dwo_acc[l_i, :, :] = z_wo
                dwgu_t_acc[l_i, :, :] = z_wg
                dwdn_acc[l_i, :, :] = z_wd
                dgpa_t_acc[l_i, :, :] = z_g
                dgqt_acc[l_i, :, :] = z_g
                dgkt_acc[l_i, :, :] = z_g
                dgpf_t_acc[l_i, :, :] = z_g
                dssum_acc[l_i, :, :, :] = z_ds
            if has_fin:
                dgfin_t_acc[...] = z_g
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, c.do_mat, n_slots_qk, n_pairs_sb)

        ca, cb = cohorts[0], cohorts[1]
        l_top = stage_depth - 1

        def _run_layer_core(l_loc: Any, *, use_dh_in: bool) -> None:
            # Step 1: MXU(B) FFN fwd+dact || VPU(A) SwiGLU bwd
            _mxu_ffn_fwd_dact(cb, l_loc, wgu_r, wdn_t_r, use_dh_in=use_dh_in)
            _swiglu_bwd_cohort(ca.big_a, ca.dact_t, ca.act_t, ca.big_b, F=F, sb_c=sb_c)

            # Step 2: MXU(A) FFN dln + dwdn + dwgu_t || VPU(B) SwiGLU bwd
            _mxu_ffn_dln(ca, l_loc, wgu_t_r)
            _mxu_ffn_dw(ca, l_loc, dwdn_acc, dwgu_t_acc, use_dh_in=use_dh_in)
            _swiglu_bwd_cohort(cb.big_a, cb.dact_t, cb.act_t, cb.big_b, F=F, sb_c=sb_c)

            # Step 3: MXU(B) FFN dln || VPU(A) FFN RMSNorm bwd
            _mxu_ffn_dln(cb, l_loc, wgu_t_r)
            _vpu_ffn_ln_bwd(ca, l_loc, gpf_t_r, dgpf_t_acc, use_dh_in=use_dh_in)

            # Step 4: MXU(B) FFN dwdn + dwgu_t || VPU(A) ATTN prep + VPU(B) FFN RMSNorm bwd
            _mxu_ffn_dw(cb, l_loc, dwdn_acc, dwgu_t_acc, use_dh_in=use_dh_in)
            _vpu_attn_prep(ca, l_loc, gpa_t_r)
            _vpu_ffn_ln_bwd(cb, l_loc, gpf_t_r, dgpf_t_acc, use_dh_in=use_dh_in)

            # Step 5: MXU(A) ATTN wqgkv + wo_t || VPU(B) ATTN prep
            _mxu_attn_fwd_dog(ca, l_loc, wqgkv_r, wo_t_r)
            _vpu_attn_prep(cb, l_loc, gpa_t_r)

            # Step 6: MXU(B) ATTN wqgkv + wo_t || VPU(A) QK-norm all n_pairs
            _mxu_attn_fwd_dog(cb, l_loc, wqgkv_r, wo_t_r)
            for p in range(n_pairs):
                _bwd_dual_p_qk(ca, p, l_loc, gqt_r, gkt_r, W=W, n_pairs_sb=n_pairs_sb, eps=eps)

            # Step 7: Head-pair Attention ping-pong (A || B) + overlapped dwo(A) & dwo(B)
            for p in range(n_pairs):
                _bwd_dual_p_qkt(ca, p, n_pairs_sb=n_pairs_sb)
                if p > 0:
                    _bwd_dual_p_qknb(
                        cb,
                        p - 1,
                        l_loc,
                        gqt_r,
                        gkt_r,
                        dgqt_acc,
                        dgkt_acc,
                        W=W,
                        n_pairs_sb=n_pairs_sb,
                    )
                _bwd_dual_p_qk(cb, p, l_loc, gqt_r, gkt_r, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
                _bwd_dual_p_qkt(cb, p, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_softv(ca, p, l_loc, bht_r, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_pv(ca, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_softv(cb, p, l_loc, bht_r, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_pv(cb, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_gate(ca, p, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dvdp(ca, n_pairs_sb=n_pairs_sb)
                if p == n_pairs - 1:
                    _mxu_attn_dwo(ca, l_loc, dwo_acc)
                _bwd_dual_p_gate(cb, p, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dvdp(cb, n_pairs_sb=n_pairs_sb)
                if p == n_pairs - 1:
                    _mxu_attn_dwo(cb, l_loc, dwo_acc)
                _bwd_dual_p_ds(ca, p, l_loc, dssum_acc, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dqdk(ca, p, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_ds(cb, p, l_loc, dssum_acc, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dqdk(cb, p, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_qknb(
                    ca, p, l_loc, gqt_r, gkt_r, dgqt_acc, dgkt_acc, W=W, n_pairs_sb=n_pairs_sb
                )

        if use_layer_loop:
            # Stage prologue: initialize FP32 `dh_t_acc` identically for both layers in the loop
            if has_fin:
                _run_final_norm_bwd(ca, denc_r, gfin_t_r, dgfin_t_acc)
                _run_final_norm_bwd(cb, denc_r, gfin_t_r, dgfin_t_acc)
            else:
                _copy_t_tile(ca.dh_in, ca.dh_t_acc, W=W, sb_c=sb_c, cast_dtype=jnp.float32)
                _copy_t_tile(cb.dh_in, cb.dh_t_acc, W=W, sb_c=sb_c, cast_dtype=jnp.float32)

            def _loop_layer_body(step: Any, _: None) -> None:
                l_loc = (l_top - step) if isinstance(pid, int) else (jnp.int32(l_top) - step)
                _vpu_ffn_prep(ca, l_loc, gpf_t_r, use_dh_in=False)
                _mxu_ffn_fwd_dact(ca, l_loc, wgu_r, wdn_t_r, use_dh_in=False)
                _vpu_ffn_prep(cb, l_loc, gpf_t_r, use_dh_in=False)
                _run_layer_core(l_loc, use_dh_in=False)
                _mxu_attn_dln(ca, l_loc, wqgkv_t_r)
                _bwd_dual_p_qknb(
                    cb,
                    n_pairs - 1,
                    l_loc,
                    gqt_r,
                    gkt_r,
                    dgqt_acc,
                    dgkt_acc,
                    W=W,
                    n_pairs_sb=n_pairs_sb,
                )
                _mxu_attn_dwqgkv(ca, l_loc, dwqgkv_t_acc)
                _vpu_attn_ln_bwd(ca, l_loc, gpa_t_r, dgpa_t_acc, None, is_stage_exit=False)
                _mxu_attn_dln(cb, l_loc, wqgkv_t_r)
                _mxu_attn_dwqgkv(cb, l_loc, dwqgkv_t_acc)
                _vpu_attn_ln_bwd(cb, l_loc, gpa_t_r, dgpa_t_acc, None, is_stage_exit=False)

            if isinstance(pid, int):
                for step_i in range(stage_depth):
                    _loop_layer_body(step_i, None)
            else:
                lax.fori_loop(0, stage_depth, _loop_layer_body, None)

            # Stage exit writeout (bit-exact BF16 cast / 128x128 transpose from FP32 `dh_t_acc`)
            if is_s0:
                for c in cohorts:
                    for c0 in range(0, W, 128):
                        for sb in range(sb_c):
                            s_abs = sb * 128
                            h0 = c.dh_t_acc[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.bfloat16)
                            h1 = c.dh_t_acc[c0 + 64 : c0 + 128, s_abs : s_abs + 128].astype(
                                jnp.bfloat16
                            )
                            dh0_out[c.row_off + s_abs : c.row_off + s_abs + 128, c0 : c0 + 128] = (
                                jnp.swapaxes(jnp.concatenate([h0, h1], axis=0), 0, 1)
                            )
            else:
                _copy_t_tile(ca.dh_t_acc, ca.dh_out, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
                _copy_t_tile(cb.dh_t_acc, cb.dh_out, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        else:
            top_use_dh_in = not has_fin

            # Stage prologue: VPU(A) -> MXU(A) || VPU(B)
            if has_fin:
                _run_final_norm_bwd(ca, denc_r, gfin_t_r, dgfin_t_acc)
            _vpu_ffn_prep(ca, l_top, gpf_t_r, use_dh_in=top_use_dh_in)
            _mxu_ffn_fwd_dact(ca, l_top, wgu_r, wdn_t_r, use_dh_in=top_use_dh_in)
            if has_fin:
                _run_final_norm_bwd(cb, denc_r, gfin_t_r, dgfin_t_acc)
            _vpu_ffn_prep(cb, l_top, gpf_t_r, use_dh_in=top_use_dh_in)

            # Seamless reverse layer loop (`l_top .. 0`) with 100% VPU || MXU ping-pong
            for l_loc in range(l_top, -1, -1):
                use_dh_in = (l_loc == l_top) and (not has_fin)
                is_stage_exit = l_loc == 0
                _run_layer_core(l_loc, use_dh_in=use_dh_in)

                # Step 8: ATTN epilogue + seamless cross-layer bridge (`l_loc -> l_loc - 1`)
                _mxu_attn_dln(ca, l_loc, wqgkv_t_r)
                _bwd_dual_p_qknb(
                    cb,
                    n_pairs - 1,
                    l_loc,
                    gqt_r,
                    gkt_r,
                    dgqt_acc,
                    dgkt_acc,
                    W=W,
                    n_pairs_sb=n_pairs_sb,
                )
                _mxu_attn_dwqgkv(ca, l_loc, dwqgkv_t_acc)
                _mxu_attn_dln(cb, l_loc, wqgkv_t_r)
                _vpu_attn_ln_bwd(
                    ca, l_loc, gpa_t_r, dgpa_t_acc, dh0_out, is_stage_exit=is_stage_exit
                )
                _mxu_attn_dwqgkv(cb, l_loc, dwqgkv_t_acc)
                if not is_stage_exit:
                    l_next = l_loc - 1
                    # Overlap VPU(A) next-layer FFN prep behind MXU(B) dwqgkv, then MXU(A) behind VPU(B)
                    _vpu_ffn_prep(ca, l_next, gpf_t_r, use_dh_in=False)
                    _mxu_ffn_fwd_dact(ca, l_next, wgu_r, wdn_t_r, use_dh_in=False)
                    _vpu_attn_ln_bwd(cb, l_loc, gpa_t_r, dgpa_t_acc, dh0_out, is_stage_exit=False)
                    _vpu_ffn_prep(cb, l_next, gpf_t_r, use_dh_in=False)
                else:
                    _vpu_attn_ln_bwd(cb, l_loc, gpa_t_r, dgpa_t_acc, dh0_out, is_stage_exit=True)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx])
                for idx, (src_r, dst_r) in enumerate(zip(dw_accs, dw_outs))
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    return _bwd_kernel
