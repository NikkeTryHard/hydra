"""TPU v6e backbone Pallas kernels: vert_fwd."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu

from .vert_common import (
    _cache_logits_mxu,
    _cache_rstd_vpu,
    _FwdCohort,
    _init_paired_2sb_zeros,
    _lp_kw,
    _transpose_entry_cohort,
)
from .vert_fwd_helpers import (
    _fwd_attn_gate_all,
    _fwd_attn_pv_all,
    _fwd_attn_qkt_all,
    _fwd_attn_qkv_prep_all,
    _fwd_attn_soft_all,
    _swiglu_fwd_cohort,
)
from .vert_norm_fwd import _ar_rmsnorm_fwd_cohort


def _stage_fwd_2l_pallas(
    stage_idx: int,
    n_stages: int,
    n_cache: int,
    stage_inputs: tuple[jax.Array, ...],
    wqgkv_all,
    wo_all,
    wgu_all,
    wdn_all,
    gpa_t_all,
    gqt_all,
    gkt_all,
    gpf_t_all,
    qar_t_all,
    qar_mat_all,
    bht_all,
    gfin_t,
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
    """Build one 2-layer Training FWD Pallas kernel (`0 <= stage_idx < n_stages`, Dual-512 or fallback)."""
    assert n_stages >= 2 and 0 <= stage_idx < n_stages
    assert 1 <= n_cache <= 3, f"Expected 1 <= n_cache <= 3 for LoopRes VMEM cap, got {n_cache}"
    is_s0 = stage_idx == 0
    is_last = stage_idx == n_stages - 1
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots = n_pairs * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    n_coh = 2 if dual else 1
    n_qar = 4 * n_stages + 1
    qar_blk_idx = stage_idx
    sub_base = 4 * stage_idx
    has_loop_emb = (loop_emb_t_all is not None) and any(loop_entry_mask)

    if is_s0:
        n_tiles, _, W = stage_inputs[0].shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)

    # Layer-pair schedules inside each 2-layer FWD stage:
    # (sub_a, log_a, use_prev_a, skip_a, sub_f, log_f)
    layer_cfg = (
        (sub_base, 0, False, False, sub_base + 1, 1),
        (sub_base + 2, 2, True, True, sub_base + 3, 3),
    )

    def _run_ar_a(c: _FwdCohort, l_loc: int, qar_t_r, gpa_t_r, loop_emb_t_r) -> None:
        sub_a, log_a, use_prev_a, _, _, _ = layer_cfg[l_loc]
        if use_prev_a:
            srcs = (*c.r_base, c.r_outs[1])
            cids: tuple[int | None, ...] = (*range(n_cache), None)
        else:
            srcs = c.r_base
            cids = tuple(range(n_cache))
        le_ref = loop_emb_t_r if (has_loop_emb and loop_entry_mask[l_loc]) else None
        _ar_rmsnorm_fwd_cohort(
            srcs,
            cids,
            sub_a,
            log_a,
            qar_t_r,
            gpa_t_r,
            l_loc,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            c.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
            loop_emb_t_ref=le_ref,
        )

    def _run_ar_f(c: _FwdCohort, l_loc: int, qar_t_r, gpf_t_r) -> None:
        _, _, _, _, sub_f, log_f = layer_cfg[l_loc]
        cur_ref = c.r_outs[2 * l_loc]  # r_{4s+1} / r_{4s+3}
        srcs = (*c.r_base, cur_ref)
        cids: tuple[int | None, ...] = (*range(n_cache), None)
        _ar_rmsnorm_fwd_cohort(
            srcs,
            cids,
            sub_f,
            log_f,
            qar_t_r,
            gpf_t_r,
            l_loc,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            c.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
        )

    def _mxu_wqgkv(c: _FwdCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _FwdCohort, wo_r, l_loc: int) -> None:
        _, _, _, skip_a, _, _ = layer_cfg[l_loc]
        dst = c.r_outs[2 * l_loc]
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if skip_a:
            skip_src = c.r_outs[1]  # r_{4s+2}
            dst[...] = (skip_src[...].astype(jnp.float32) + proj).astype(jnp.bfloat16)
        else:
            dst[...] = proj.astype(jnp.bfloat16)

    def _mxu_wgu(c: _FwdCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(c: _FwdCohort, wdn_r, l_loc: int) -> None:
        skip_src = c.r_outs[2 * l_loc]
        dst = c.r_outs[2 * l_loc + 1]
        dst[...] = (
            skip_src[...].astype(jnp.float32)
            + lax.dot_general(
                wdn_r[l_loc, :, :],
                c.act_t[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        ).astype(jnp.bfloat16)

    def _kernel(*args):
        pos = 0
        # 1. Stage inputs
        if is_s0:
            x_ref = args[pos]
            pos += 1
            in_r_per_coh = [() for _ in range(n_coh)]
        else:
            x_ref = None
            in_r_per_coh = []
            for _ in range(n_coh):
                in_r_per_coh.append(tuple(args[pos : pos + n_cache]))
                pos += n_cache

        # 2. Weights
        wqgkv_r, wo_r, wgu_r, wdn_r = args[pos : pos + 4]
        pos += 4
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        qar_t_r, qar8_r, bht_r = args[pos : pos + 3]
        pos += 3
        if is_last:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None
        if has_loop_emb:
            loop_emb_t_r = args[pos]
            pos += 1
        else:
            loop_emb_t_r = None

        # 3. Stage outputs: per cohort (r0 if S0) + 4 layer outs + lse_out; plus enc_out on last stage
        r0_outs_per_coh: list[Any] = []
        r_outs_per_coh: list[tuple[Any, ...]] = []
        lse_per_coh: list[Any] = []
        if is_s0:
            for _ in range(n_coh):
                r0_outs_per_coh.append(args[pos])
                pos += 1
        for _ in range(n_coh):
            r_outs_per_coh.append(tuple(args[pos : pos + 4]))
            pos += 4
        for _ in range(n_coh):
            lse_per_coh.append(args[pos])
            pos += 1
        if is_last:
            enc_out = args[pos]
            pos += 1
        else:
            enc_out = None

        # 4. Disjoint per-cohort scratch buffers
        cohorts: list[_FwdCohort] = []
        for ci in range(n_coh):
            if is_s0:
                rstd_cache = args[pos]
                pos += 1
                r_base = (r0_outs_per_coh[ci],)
            else:
                rstd_cache = None
                r_base = in_r_per_coh[ci]
            logits_cache, xin_t, ln_t, ag_t, big_t, act_t = args[pos : pos + 6]
            pos += 6
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _FwdCohort(
                    r_base=r_base,
                    r_outs=r_outs_per_coh[ci],
                    lse_out=lse_per_coh[ci],
                    rstd_cache=rstd_cache,
                    logits_cache=logits_cache,
                    xin_t=xin_t,
                    ln_t=ln_t,
                    ag_t=ag_t,
                    big_t=big_t,
                    act_t=act_t,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    s_buf=s_buf,
                    pT_buf=pT_buf,
                    row_off=ci * m_c,
                )
            )
        assert pos == len(args)

        @pl.when(pl.program_id(0) == 0)
        def _init():
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, None, n_slots)

        fin_cids: tuple[int | None, ...] = (*range(n_cache), None)

        if not dual:
            c = cohorts[0]
            if is_s0:
                _transpose_entry_cohort(x_ref, c.r_base[0], W=W, sb_c=sb_c, row_off=0)
            for slot in range(n_cache):
                rs = _cache_rstd_vpu(
                    c.r_base[slot],
                    c.rstd_cache,
                    slot,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    save_rstd=(is_s0 and slot == 0),
                )
                _cache_logits_mxu(c.r_base[slot], qar8_r, rs, c.logits_cache, slot)
            for l_loc in range(2):
                _run_ar_a(c, l_loc, qar_t_r, gpa_t_r, loop_emb_t_r)
                _mxu_wqgkv(c, wqgkv_r, l_loc)
                _fwd_attn_qkv_prep_all(
                    c, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _fwd_attn_qkt_all(c, n_slots=n_slots)
                _fwd_attn_soft_all(
                    c, bht_r, l_loc, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb
                )
                _fwd_attn_pv_all(c, n_slots=n_slots)
                _fwd_attn_gate_all(c, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _mxu_wo(c, wo_r, l_loc)
                _run_ar_f(c, l_loc, qar_t_r, gpf_t_r)
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_fwd_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                _mxu_wdn(c, wdn_r, l_loc)
            if is_last:
                _ar_rmsnorm_fwd_cohort(
                    (*c.r_base, c.r_outs[3]),
                    fin_cids,
                    sub_base + 4,
                    4,
                    qar_t_r,
                    gfin_t_r,
                    None,
                    None,
                    c.logits_cache,
                    c.xin_t,
                    enc_out,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    transpose_out=True,
                    row_off=0,
                )
            return

        # Dual-512 (512A + 512B) Base-Pointer-Disjoint VPU || MXU Ping-Pong Schedule!
        ca, cb = cohorts[0], cohorts[1]

        if is_s0:
            _transpose_entry_cohort(x_ref, ca.r_base[0], W=W, sb_c=sb_c, row_off=ca.row_off)
            rs_a = _cache_rstd_vpu(
                ca.r_base[0], ca.rstd_cache, 0, W=W, sb_c=sb_c, eps=eps, save_rstd=True
            )
            _cache_logits_mxu(ca.r_base[0], qar8_r, rs_a, ca.logits_cache, 0)
            _transpose_entry_cohort(x_ref, cb.r_base[0], W=W, sb_c=sb_c, row_off=cb.row_off)
            rs_b = _cache_rstd_vpu(
                cb.r_base[0], cb.rstd_cache, 0, W=W, sb_c=sb_c, eps=eps, save_rstd=True
            )
            _cache_logits_mxu(cb.r_base[0], qar8_r, rs_b, cb.logits_cache, 0)
        else:
            for slot in range(n_cache):
                rs_a = _cache_rstd_vpu(
                    ca.r_base[slot], None, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=False
                )
                _cache_logits_mxu(ca.r_base[slot], qar8_r, rs_a, ca.logits_cache, slot)
                rs_b = _cache_rstd_vpu(
                    cb.r_base[slot], None, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=False
                )
                _cache_logits_mxu(cb.r_base[slot], qar8_r, rs_b, cb.logits_cache, slot)

        # Layer 0
        _run_ar_a(ca, 0, qar_t_r, gpa_t_r, loop_emb_t_r)
        _mxu_wqgkv(ca, wqgkv_r, 0)
        _run_ar_a(cb, 0, qar_t_r, gpa_t_r, loop_emb_t_r)
        _mxu_wqgkv(cb, wqgkv_r, 0)
        _fwd_attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(ca, n_slots=n_slots)
        _fwd_attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(cb, n_slots=n_slots)
        _fwd_attn_soft_all(ca, bht_r, 0, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(ca, n_slots=n_slots)
        _fwd_attn_soft_all(cb, bht_r, 0, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(cb, n_slots=n_slots)
        _fwd_attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0)
        _fwd_attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 0)
        _run_ar_f(ca, 0, qar_t_r, gpf_t_r)
        _mxu_wgu(ca, wgu_r, 0)
        _run_ar_f(cb, 0, qar_t_r, gpf_t_r)
        _mxu_wgu(cb, wgu_r, 0)
        _swiglu_fwd_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 0)
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)

        # Seamless Layer 0 -> Layer 1 bridge: MXU(B): wdn(L0) || VPU(A): ar_rmsnorm(L1a)
        _mxu_wdn(cb, wdn_r, 0)
        _run_ar_a(ca, 1, qar_t_r, gpa_t_r, loop_emb_t_r)

        # Layer 1
        _mxu_wqgkv(ca, wqgkv_r, 1)
        _run_ar_a(cb, 1, qar_t_r, gpa_t_r, loop_emb_t_r)
        _mxu_wqgkv(cb, wqgkv_r, 1)
        _fwd_attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(ca, n_slots=n_slots)
        _fwd_attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(cb, n_slots=n_slots)
        _fwd_attn_soft_all(ca, bht_r, 1, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(ca, n_slots=n_slots)
        _fwd_attn_soft_all(cb, bht_r, 1, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(cb, n_slots=n_slots)
        _fwd_attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 1)
        _fwd_attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 1)
        _run_ar_f(ca, 1, qar_t_r, gpf_t_r)
        _mxu_wgu(ca, wgu_r, 1)
        _run_ar_f(cb, 1, qar_t_r, gpf_t_r)
        _mxu_wgu(cb, wgu_r, 1)
        _swiglu_fwd_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 1)
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, 1)

        if is_last:
            # Overlap sub_fin(A) behind wdn(B), then sub_fin(B)
            _ar_rmsnorm_fwd_cohort(
                (*ca.r_base, ca.r_outs[3]),
                fin_cids,
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                None,
                ca.logits_cache,
                ca.xin_t,
                enc_out,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=ca.row_off,
            )
            _ar_rmsnorm_fwd_cohort(
                (*cb.r_base, cb.r_outs[3]),
                fin_cids,
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                None,
                cb.logits_cache,
                cb.xin_t,
                enc_out,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=cb.row_off,
            )

    # Assemble specs & call arguments
    in_specs: list[Any] = []
    call_args: list[Any] = []
    if is_s0:
        in_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
        call_args.append(stage_inputs[0])
    else:
        for arr in stage_inputs:
            in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
            call_args.append(arr)

    in_specs.extend(
        [
            pl.BlockSpec((2, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, 2 * F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((n_qar, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (qar_blk_idx, 0)),
            pl.BlockSpec((2, H, 128, 128), lambda i: (stage_idx, 0, 0, 0)),
        ]
    )
    call_args.extend(
        [
            wqgkv_all,
            wo_all,
            wgu_all,
            wdn_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            qar_t_all,
            qar_mat_all,
            bht_all,
        ]
    )
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)
    if has_loop_emb:
        in_specs.append(pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)))
        call_args.append(loop_emb_t_all)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        for _ in range(n_coh):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
    for _ in range(4 * n_coh):
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
    for _ in range(n_coh):
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, 2, sb_c, H_pad, 128), jnp.float32))
        out_specs.append(pl.BlockSpec((None, 2, sb_c, H_pad, 128), lambda i: (i, 0, 0, 0, 0)))
    if is_last:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        if is_s0:
            scratch_list.append(pltpu.VMEM((1, 8, m_c), jnp.float32))  # rstd_cache (r0 only)
        scratch_list.extend(
            [
                pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # logits_cache
                pltpu.VMEM((W, m_c), jnp.float32),  # xin_t (restored!)
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ag_t
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_t
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # q_mat
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # k_mat
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # v_mat
                pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # s_buf
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # pT_buf
            ]
        )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"hydra_bvt_s{stage_idx}_fwd",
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
