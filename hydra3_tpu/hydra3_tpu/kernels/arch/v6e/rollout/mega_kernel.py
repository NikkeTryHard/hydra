"""Pallas kernel builder for the Nx2L Dual-512 mega rollout."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu
from hydra3_tpu.kernels.arch.v6e.rollout.mega_pack import (
    StackedRolloutWeights,
    _ar_rmsnorm_fwd_cohort,
    _attn_gate_all,
    _attn_pv_all,
    _attn_qkt_all,
    _attn_qkv_prep_all,
    _attn_soft_all,
    _cache_logits_mxu,
    _cache_rstd_vpu,
    _init_paired_2sb_zeros,
    _lp_kw,
    _RolloutCohort,
    _swiglu_cohort,
    _transpose_entry_cohort,
)


def _stage_rollout_2l_pallas(
    stage_idx: int,
    n_stages: int,
    n_cache: int,
    stage_inputs: tuple[jax.Array, ...],
    sw: StackedRolloutWeights,
    *,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    loop_entry_mask: tuple[bool, bool] = (False, False),
    emit_stage_out: bool | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer Rollout Pallas kernel (`0 <= stage_idx < n_stages`, Dual-512 or fallback)."""
    assert n_stages >= 2 and 0 <= stage_idx < n_stages
    assert 1 <= n_cache <= 3, f"Expected 1 <= n_cache <= 3 for LoopRes VMEM cap, got {n_cache}"
    is_s0 = stage_idx == 0
    is_last = stage_idx == n_stages - 1
    emit_out = (not is_last) if emit_stage_out is None else bool(emit_stage_out)
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots = n_pairs * n_pairs_sb
    n_coh = 2 if dual else 1
    n_qar = 4 * n_stages + 1
    qar_blk_idx = stage_idx
    sub_base = 4 * stage_idx
    has_loop_emb = (sw.loop_emb_t_all is not None) and any(loop_entry_mask)

    if is_s0:
        x_tiled = stage_inputs[0]
        n_tiles, _, W = x_tiled.shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)

    # Layer-pair schedules inside each 2-layer stage:
    # (sub_a, logit_a, skip_a, use_cur_a, sub_f, logit_f, dst_is_stage_out)
    layer_cfg = (
        (sub_base, 0, False, False, sub_base + 1, 1, False),
        (sub_base + 2, 2, True, True, sub_base + 3, 3, emit_out),
    )

    def _run_ar(
        c: _RolloutCohort,
        use_cur: bool,
        sub_idx: int,
        logit_row: int,
        qar_t_r,
        g_t_ref,
        g_layer: int | None,
        out_ref,
        *,
        transpose_out: bool = False,
        loop_emb_t_ref=None,
        cur_override=None,
    ) -> None:
        if use_cur:
            cur_ref = c.cur_t if cur_override is None else cur_override
            srcs = (*c.r_base, cur_ref)
            cids: tuple[int | None, ...] = (*range(n_cache), None)
        else:
            srcs = c.r_base
            cids = tuple(range(n_cache))
        _ar_rmsnorm_fwd_cohort(
            srcs,
            cids,
            sub_idx,
            logit_row,
            qar_t_r,
            g_t_ref,
            g_layer,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            out_ref,
            W=W,
            sb_c=sb_c,
            eps=eps,
            transpose_out=transpose_out,
            row_off=c.row_off,
            loop_emb_t_ref=loop_emb_t_ref,
        )

    def _mxu_wqgkv(c: _RolloutCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _RolloutCohort, wo_r, l_loc: int, skip_a: bool) -> None:
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if skip_a:
            c.cur_t[...] = (c.cur_t[...].astype(jnp.float32) + proj).astype(jnp.bfloat16)
        else:
            c.cur_t[...] = proj.astype(jnp.bfloat16)

    def _mxu_wgu(c: _RolloutCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(c: _RolloutCohort, wdn_r, l_loc: int, dst_is_stage_out: bool) -> None:
        dst = c.stage_out_t if dst_is_stage_out else c.cur_t
        dst[...] = (
            c.cur_t[...].astype(jnp.float32)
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

        # 3. Stage outputs
        if is_s0:
            r0_outs = args[pos : pos + n_coh]
            pos += n_coh
            r_stage_outs = args[pos : pos + n_coh]
            pos += n_coh
            y_ref = None
        elif not is_last:
            r0_outs = None
            r_stage_outs = args[pos : pos + n_coh]
            pos += n_coh
            y_ref = None
        else:
            r0_outs = None
            y_ref = args[pos]
            pos += 1
            if emit_out:
                r_stage_outs = args[pos : pos + n_coh]
                pos += n_coh
            else:
                r_stage_outs = None

        # 4. Disjoint per-cohort scratch slices
        cohorts: list[_RolloutCohort] = []
        for ci in range(n_coh):
            cur_t = args[pos]
            pos += 1
            if is_s0:
                rstd_cache = args[pos]
                pos += 1
                r_base = (r0_outs[ci],)
                stage_out_t = r_stage_outs[ci]
            else:
                rstd_cache = None
                r_base = in_r_per_coh[ci]
                stage_out_t = r_stage_outs[ci] if r_stage_outs is not None else None
            logits_cache, xin_t, ln_t, ag_t, big_t, act_t = args[pos : pos + 6]
            pos += 6
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _RolloutCohort(
                    r_base=r_base,
                    cur_t=cur_t,
                    stage_out_t=stage_out_t,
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
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, n_slots)

        le_ref_0 = loop_emb_t_r if (has_loop_emb and loop_entry_mask[0]) else None
        le_ref_1 = loop_emb_t_r if (has_loop_emb and loop_entry_mask[1]) else None

        if not dual:
            # Single-cohort fallback (tiny tests n_sb < 8)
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
                sub_a, log_a, skip_a, use_cur_a, sub_f, log_f, dst_out = layer_cfg[l_loc]
                le_ref = le_ref_0 if l_loc == 0 else le_ref_1
                _run_ar(
                    c,
                    use_cur_a,
                    sub_a,
                    log_a,
                    qar_t_r,
                    gpa_t_r,
                    l_loc,
                    c.ln_t,
                    loop_emb_t_ref=le_ref,
                )
                _mxu_wqgkv(c, wqgkv_r, l_loc)
                _attn_qkv_prep_all(
                    c, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _attn_qkt_all(c, n_slots=n_slots)
                _attn_soft_all(c, bht_r, l_loc, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _attn_pv_all(c, n_slots=n_slots)
                _attn_gate_all(c, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _mxu_wo(c, wo_r, l_loc, skip_a)
                _run_ar(c, True, sub_f, log_f, qar_t_r, gpf_t_r, l_loc, c.ln_t)
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                _mxu_wdn(c, wdn_r, l_loc, dst_out)
            if is_last:
                _run_ar(
                    c,
                    True,
                    sub_base + 4,
                    4,
                    qar_t_r,
                    gfin_t_r,
                    None,
                    y_ref,
                    transpose_out=True,
                    cur_override=c.stage_out_t if emit_out else None,
                )
            return

        # Dual-512 (512A + 512B) Base-Pointer-Disjoint VPU || MXU Ping-Pong Schedule!
        ca, cb = cohorts[0], cohorts[1]

        # Prologue: interleave entry transpose + rstd/logit caching across A || B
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

        # Layer 0 (l_loc = 0) & Layer 1 (l_loc = 1) seamlessly pipelined across A || B!
        sub_a0, log_a0, skip_a0, use_cur_a0, sub_f0, log_f0, dst_out0 = layer_cfg[0]
        sub_a1, log_a1, skip_a1, use_cur_a1, sub_f1, log_f1, dst_out1 = layer_cfg[1]

        # Layer 0: VPU(A) prep -> MXU(A)||VPU(B) -> MXU(B)||VPU(A) ...
        _run_ar(
            ca, use_cur_a0, sub_a0, log_a0, qar_t_r, gpa_t_r, 0, ca.ln_t, loop_emb_t_ref=le_ref_0
        )
        _mxu_wqgkv(ca, wqgkv_r, 0)
        _run_ar(
            cb, use_cur_a0, sub_a0, log_a0, qar_t_r, gpa_t_r, 0, cb.ln_t, loop_emb_t_ref=le_ref_0
        )
        _mxu_wqgkv(cb, wqgkv_r, 0)
        _attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(ca, n_slots=n_slots)
        _attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(cb, n_slots=n_slots)
        _attn_soft_all(ca, bht_r, 0, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(ca, n_slots=n_slots)
        _attn_soft_all(cb, bht_r, 0, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(cb, n_slots=n_slots)
        _attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0, skip_a0)
        _attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 0, skip_a0)
        _run_ar(ca, True, sub_f0, log_f0, qar_t_r, gpf_t_r, 0, ca.ln_t)
        _mxu_wgu(ca, wgu_r, 0)
        _run_ar(cb, True, sub_f0, log_f0, qar_t_r, gpf_t_r, 0, cb.ln_t)
        _mxu_wgu(cb, wgu_r, 0)
        _swiglu_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 0, dst_out0)
        _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)

        # Seamless Layer 0 -> Layer 1 bridge: MXU(B): wdn(L0) || VPU(A): ar_rmsnorm(L1a)
        _mxu_wdn(cb, wdn_r, 0, dst_out0)
        _run_ar(
            ca, use_cur_a1, sub_a1, log_a1, qar_t_r, gpa_t_r, 1, ca.ln_t, loop_emb_t_ref=le_ref_1
        )

        # Layer 1: full A || B ping-pong
        _mxu_wqgkv(ca, wqgkv_r, 1)
        _run_ar(
            cb, use_cur_a1, sub_a1, log_a1, qar_t_r, gpa_t_r, 1, cb.ln_t, loop_emb_t_ref=le_ref_1
        )
        _mxu_wqgkv(cb, wqgkv_r, 1)
        _attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(ca, n_slots=n_slots)
        _attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(cb, n_slots=n_slots)
        _attn_soft_all(ca, bht_r, 1, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(ca, n_slots=n_slots)
        _attn_soft_all(cb, bht_r, 1, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(cb, n_slots=n_slots)
        _attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 1, skip_a1)
        _attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 1, skip_a1)
        _run_ar(ca, True, sub_f1, log_f1, qar_t_r, gpf_t_r, 1, ca.ln_t)
        _mxu_wgu(ca, wgu_r, 1)
        _run_ar(cb, True, sub_f1, log_f1, qar_t_r, gpf_t_r, 1, cb.ln_t)
        _mxu_wgu(cb, wgu_r, 1)
        _swiglu_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 1, dst_out1)
        _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, 1, dst_out1)

        if is_last:
            # Overlap sub_fin(A) behind wdn(B) (just issued above!), then sub_fin(B)
            _run_ar(
                ca,
                True,
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                y_ref,
                transpose_out=True,
                cur_override=ca.stage_out_t if emit_out else None,
            )
            _run_ar(
                cb,
                True,
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                y_ref,
                transpose_out=True,
                cur_override=cb.stage_out_t if emit_out else None,
            )

    # Assemble in_specs, out_shape, out_specs, scratch_shapes, and call arguments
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
            sw.w_qgkv_all,
            sw.w_o_all,
            sw.w_gu_all,
            sw.w_dn_all,
            sw.g_pa_t_all,
            sw.g_q_t_all,
            sw.g_k_t_all,
            sw.g_pf_t_all,
            sw.q_ar_t_all,
            sw.q_ar_16,
            sw.b_h_T_all,
        ]
    )
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(sw.g_fin_t)
    if has_loop_emb:
        in_specs.append(pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)))
        call_args.append(sw.loop_emb_t_all)

    if is_s0:
        out_shape: Any = tuple(
            jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(2 * n_coh)
        )
        out_specs: Any = tuple(
            pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(2 * n_coh)
        )
    elif not is_last:
        out_shape = tuple(
            jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(n_coh)
        )
        out_specs = tuple(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(n_coh))
    elif emit_out:
        out_shape = (
            jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16),
            *(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(n_coh)),
        )
        out_specs = (
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            *(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(n_coh)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16)
        out_specs = pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        scratch_list.append(pltpu.VMEM((W, m_c), jnp.bfloat16))  # cur_t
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
        name=f"hydra_rollout_s{stage_idx}_2l",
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
