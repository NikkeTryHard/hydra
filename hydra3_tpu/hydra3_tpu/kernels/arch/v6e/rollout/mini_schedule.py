"""Rollout MXU projection helpers and all-3-pair unsplit lockstep `H=6` schedule."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.rollout.mini_vh_epilogue import (
    _attn_gate_p,
    _attn_qkv_prep_p,
    _attn_soft_p,
    _NoArRolloutCohort,
    _res_add_and_rpa_cohort,
    _rmsnorm_fwd_cohort,
    _sum8,
    _swiglu_cohort,
    _transpose_entry_cohort,
)


def _compute_rpa_cohort(src_t_ref, rpa_buf, *, W: int, sb_c: int, eps: float) -> None:
    """Pass-1 RMSNorm reciprocal-RMS into `rpa_buf[0]` (`0-ULP` identical to `_rmsnorm_fwd_cohort`)."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_c):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
        rpa_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa, (8, 128))


def _mxu_wqgkv(c: _NoArRolloutCohort, wqgkv_r, l_loc: Any, *, W: int) -> None:
    c.big_t[0 : 4 * W, :] = lax.dot_general(
        wqgkv_r[l_loc, :, :],
        c.ln_t[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)


def _mxu_wo(
    c: _NoArRolloutCohort,
    wo_r,
    l_loc: Any,
    *,
    W: int,
    sb_c: int,
    eps: float,
    compute_rpa: bool = True,
    use_h_in: bool | None = None,
) -> None:
    skip_src = c.h_in_t if (l_loc == 0 if use_h_in is None else use_h_in) else c.h_t
    proj = lax.dot_general(
        wo_r[l_loc, :, :],
        c.ag_t[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    _res_add_and_rpa_cohort(
        skip_src, proj, c.h_t, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
    )


def _mxu_wgu(c: _NoArRolloutCohort, wgu_r, l_loc: Any, *, F: int) -> None:
    c.big_t[0 : 2 * F, :] = lax.dot_general(
        wgu_r[l_loc, :, :],
        c.ln_t[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)


def _mxu_wdn(
    c: _NoArRolloutCohort,
    wdn_r,
    l_loc: Any,
    dst_is_stage_out: bool,
    *,
    W: int,
    sb_c: int,
    eps: float,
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


def _attn_qkv_prep_all(
    c: _NoArRolloutCohort,
    gqt_r,
    gkt_r,
    l_loc: Any,
    *,
    W: int,
    n_pairs: int,
    n_pairs_sb: int,
    eps: float,
    use_fori_loop: bool = True,
) -> None:
    """VPU: QK-RMSNorm + V-pack across all `n_pairs` head-pairs into `[n_slots, 256, 256]`."""
    for p in range(n_pairs):
        _attn_qkv_prep_p(
            c, gqt_r, gkt_r, l_loc, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps, slot_base=p * n_pairs_sb
        )


def _attn_qkt_all(c: _NoArRolloutCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` QK^T GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_soft_all(
    c: _NoArRolloutCohort, bht_r, l_loc: Any, *, n_pairs: int, n_pairs_sb: int
) -> None:
    """VPU: zero-spill 2-half online softmax across all `n_pairs` head-pairs."""
    for p in range(n_pairs):
        _attn_soft_p(c, bht_r, l_loc, p, n_pairs_sb=n_pairs_sb, slot_base=p * n_pairs_sb)


def _attn_pv_all(c: _NoArRolloutCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` PV GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_gate_all(c: _NoArRolloutCohort, *, W: int, n_pairs: int, n_pairs_sb: int) -> None:
    """VPU: `(32, 128)` sub-tiled output sigmoid gate across all `n_pairs` head-pairs."""
    for p in range(n_pairs):
        _attn_gate_p(c, p, W=W, n_pairs_sb=n_pairs_sb, slot_base=p * n_pairs_sb)


def _lockstep_layer_all_pairs(
    ca: _NoArRolloutCohort,
    cb: _NoArRolloutCohort,
    l_loc: Any,
    refs: tuple,
    *,
    use_h_in: bool,
    dst_out: bool,
    compute_rpa_end: bool,
    W: int,
    F: int,
    sb_c: int,
    n_pairs: int,
    n_pairs_sb: int,
    eps: float,
    use_fori_loop: bool = True,
) -> None:
    """One unsplit all-pairs lockstep `ATTN_A || ATTN_B` + `FFN_A || FFN_B` ping-pong layer."""
    wqgkv_r, wo_r, wgu_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, bht_r = refs
    n_slots = n_pairs * n_pairs_sb
    h_src_a = ca.h_in_t if use_h_in else ca.h_t
    h_src_b = cb.h_in_t if use_h_in else cb.h_t

    _rmsnorm_fwd_cohort(
        h_src_a,
        gpa_t_r,
        l_loc,
        ca.ln_t,
        W=W,
        sb_c=sb_c,
        eps=eps,
        rpa_buf=ca.rpa_buf,
        use_precomputed_rpa=True,
    )
    _mxu_wqgkv(ca, wqgkv_r, l_loc, W=W)
    _rmsnorm_fwd_cohort(
        h_src_b,
        gpa_t_r,
        l_loc,
        cb.ln_t,
        W=W,
        sb_c=sb_c,
        eps=eps,
        rpa_buf=cb.rpa_buf,
        use_precomputed_rpa=True,
    )
    _mxu_wqgkv(cb, wqgkv_r, l_loc, W=W)

    _attn_qkv_prep_all(
        ca, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
    )
    _attn_qkt_all(ca, n_slots=n_slots)
    _attn_qkv_prep_all(
        cb, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
    )
    _attn_qkt_all(cb, n_slots=n_slots)
    _attn_soft_all(ca, bht_r, l_loc, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
    _attn_pv_all(ca, n_slots=n_slots)
    _attn_soft_all(cb, bht_r, l_loc, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
    _attn_pv_all(cb, n_slots=n_slots)
    _attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
    _mxu_wo(ca, wo_r, l_loc, W=W, sb_c=sb_c, eps=eps, compute_rpa=True, use_h_in=use_h_in)
    _attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
    _mxu_wo(cb, wo_r, l_loc, W=W, sb_c=sb_c, eps=eps, compute_rpa=True, use_h_in=use_h_in)

    _rmsnorm_fwd_cohort(
        ca.h_t,
        gpf_t_r,
        l_loc,
        ca.ln_t,
        W=W,
        sb_c=sb_c,
        eps=eps,
        rpa_buf=ca.rpa_buf,
        use_precomputed_rpa=True,
    )
    _mxu_wgu(ca, wgu_r, l_loc, F=F)
    _rmsnorm_fwd_cohort(
        cb.h_t,
        gpf_t_r,
        l_loc,
        cb.ln_t,
        W=W,
        sb_c=sb_c,
        eps=eps,
        rpa_buf=cb.rpa_buf,
        use_precomputed_rpa=True,
    )
    _mxu_wgu(cb, wgu_r, l_loc, F=F)
    _swiglu_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
    _mxu_wdn(ca, wdn_r, l_loc, dst_out, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa_end)
    _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
    _mxu_wdn(cb, wdn_r, l_loc, dst_out, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa_end)


def _rollout_lockstep_all_pairs(
    ca: _NoArRolloutCohort,
    cb: _NoArRolloutCohort,
    x_ref,
    refs: tuple,
    *,
    stage_idx: int,
    stage_depth: int,
    is_last: bool,
    use_vh: bool,
    y_ref,
    gfin_t_r,
    eval_pma: Callable[[_NoArRolloutCohort, int], None],
    pma_rows_coh: int,
    W: int,
    F: int,
    sb_c: int,
    n_pairs: int,
    n_pairs_sb: int,
    eps: float,
    use_fori_loop: bool = True,
) -> None:
    """IMEM-clean all-pairs unsplit lockstep rollout (`lax.fori_loop` over `l_loc` on `1xD`)."""
    dst_out_last = not is_last
    if stage_idx == 0:
        _transpose_entry_cohort(x_ref, ca.h_t, W=W, sb_c=sb_c, row_off=ca.row_off)
        _compute_rpa_cohort(ca.h_t, ca.rpa_buf, W=W, sb_c=sb_c, eps=eps)
        _transpose_entry_cohort(x_ref, cb.h_t, W=W, sb_c=sb_c, row_off=cb.row_off)
        _compute_rpa_cohort(cb.h_t, cb.rpa_buf, W=W, sb_c=sb_c, eps=eps)
    else:
        _compute_rpa_cohort(ca.h_in_t, ca.rpa_buf, W=W, sb_c=sb_c, eps=eps)
        _compute_rpa_cohort(cb.h_in_t, cb.rpa_buf, W=W, sb_c=sb_c, eps=eps)

    if stage_idx == 0 and is_last:
        # Fused 1xD: every layer has identical refs (`h_in_t is h_t`, `dst_out=False`, `rpa=True`),
        # so emitting a single loop body via `lax.fori_loop` keeps Mosaic MLIR/IMEM ~420 KiB.
        def _layer_body(l_loc, _):
            _lockstep_layer_all_pairs(
                ca,
                cb,
                l_loc,
                refs,
                use_h_in=False,
                dst_out=False,
                compute_rpa_end=True,
                W=W,
                F=F,
                sb_c=sb_c,
                n_pairs=n_pairs,
                n_pairs_sb=n_pairs_sb,
                eps=eps,
            )

        if use_fori_loop:
            lax.fori_loop(0, stage_depth, _layer_body, None)
        else:
            for l_loc in range(stage_depth):
                _layer_body(l_loc, None)
    else:
        for l_loc in range(stage_depth):
            has_next = l_loc + 1 < stage_depth
            _lockstep_layer_all_pairs(
                ca,
                cb,
                l_loc,
                refs,
                use_h_in=(l_loc == 0 and stage_idx > 0),
                dst_out=(dst_out_last and not has_next),
                compute_rpa_end=(has_next or is_last),
                W=W,
                F=F,
                sb_c=sb_c,
                n_pairs=n_pairs,
                n_pairs_sb=n_pairs_sb,
                eps=eps,
            )

    if use_vh:
        eval_pma(ca, 0)
        eval_pma(cb, pma_rows_coh)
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
