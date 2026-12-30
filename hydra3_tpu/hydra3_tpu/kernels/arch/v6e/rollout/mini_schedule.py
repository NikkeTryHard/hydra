"""Rollout MXU projection helpers and 5-window `H=6` (`n_pairs=3`) split-GEMM schedule."""

from __future__ import annotations

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.arch.v6e.rollout.mini_vh_epilogue import (
    _attn_gate_p,
    _attn_pv_p,
    _attn_qkt_p,
    _attn_qkv_prep_p,
    _attn_soft_p,
    _NoArRolloutCohort,
    _res_add_and_rpa_cohort,
    _rmsnorm_fwd_cohort,
    _swiglu_cohort,
    _transpose_entry_cohort,
)


def _mxu_wqgkv(c: _NoArRolloutCohort, wqgkv_r, l_loc: int, *, W: int) -> None:
    c.big_t[0 : 4 * W, :] = lax.dot_general(
        wqgkv_r[l_loc, :, :],
        c.ln_t[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)


def _mxu_wqgkv_half(c: _NoArRolloutCohort, wqgkv_r, l_loc: int, half: int, *, W: int) -> None:
    r0 = half * 2 * W
    r1 = r0 + 2 * W
    c.big_t[r0:r1, :] = lax.dot_general(
        wqgkv_r[l_loc, r0:r1, :],
        c.ln_t[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)


def _mxu_wo(
    c: _NoArRolloutCohort,
    wo_r,
    l_loc: int,
    *,
    W: int,
    sb_c: int,
    eps: float,
    compute_rpa: bool = True,
) -> None:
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


def _mxu_wgu(c: _NoArRolloutCohort, wgu_r, l_loc: int, *, F: int) -> None:
    c.big_t[0 : 2 * F, :] = lax.dot_general(
        wgu_r[l_loc, :, :],
        c.ln_t[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)


def _mxu_wgu_half(c: _NoArRolloutCohort, wgu_r, l_loc: int, half: int, *, F: int) -> None:
    r0 = half * F
    r1 = r0 + F
    c.big_t[r0:r1, :] = lax.dot_general(
        wgu_r[l_loc, r0:r1, :],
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


def _rollout_prologue_n_pairs_3(
    ca: _NoArRolloutCohort,
    cb: _NoArRolloutCohort,
    x_ref,
    refs: tuple,
    *,
    stage_idx: int,
    W: int,
    sb_c: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """L0 half-layer phase-shift prologue for `H=6` (`n_pairs=3`) with split-GEMM `cb` overlap."""
    wqgkv_r, wo_r, _, _, gpa_t_r, gqt_r, gkt_r, _, bht_r = refs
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
    _mxu_wqgkv(ca, wqgkv_r, 0, W=W)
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
    _attn_qkv_prep_p(ca, gqt_r, gkt_r, 0, 0, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
    _attn_qkt_p(ca, n_pairs_sb=n_pairs_sb)
    _mxu_wqgkv_half(cb, wqgkv_r, 0, 0, W=W)
    _attn_soft_p(ca, bht_r, 0, 0, n_pairs_sb=n_pairs_sb)
    _attn_pv_p(ca, n_pairs_sb=n_pairs_sb)
    _mxu_wqgkv_half(cb, wqgkv_r, 0, 1, W=W)
    _attn_gate_p(ca, 0, W=W, n_pairs_sb=n_pairs_sb)
    for p in (1, 2):
        _attn_qkv_prep_p(ca, gqt_r, gkt_r, 0, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
        _attn_qkt_p(ca, n_pairs_sb=n_pairs_sb)
        _attn_soft_p(ca, bht_r, 0, p, n_pairs_sb=n_pairs_sb)
        _attn_pv_p(ca, n_pairs_sb=n_pairs_sb)
        _attn_gate_p(ca, p, W=W, n_pairs_sb=n_pairs_sb)
    _mxu_wo(ca, wo_r, 0, W=W, sb_c=sb_c, eps=eps, compute_rpa=True)


def _rollout_phase_ffn_attn_n_pairs_3(
    c_ffn: _NoArRolloutCohort,
    c_attn: _NoArRolloutCohort,
    l_ffn: int,
    l_attn: int,
    refs: tuple,
    *,
    dst_out: bool,
    advance_ffn_next: bool,
    is_last: bool,
    W: int,
    F: int,
    sb_c: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """5-window split-GEMM `FFN(c_ffn) || ATTN(c_attn)` phase for `H=6` (`n_pairs=3`)."""
    assert not (dst_out and advance_ffn_next)
    wqgkv_r, wo_r, wgu_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, bht_r = refs
    _attn_qkv_prep_p(c_attn, gqt_r, gkt_r, l_attn, 0, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
    _attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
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
    _mxu_wgu_half(c_ffn, wgu_r, l_ffn, 0, F=F)
    _attn_soft_p(c_attn, bht_r, l_attn, 0, n_pairs_sb=n_pairs_sb)
    _attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)
    _mxu_wgu_half(c_ffn, wgu_r, l_ffn, 1, F=F)
    _attn_gate_p(c_attn, 0, W=W, n_pairs_sb=n_pairs_sb)
    _attn_qkv_prep_p(c_attn, gqt_r, gkt_r, l_attn, 1, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
    _attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
    _swiglu_cohort(c_ffn.big_t, c_ffn.act_t, F=F, sb_c=sb_c)
    _mxu_wdn(
        c_ffn,
        wdn_r,
        l_ffn,
        dst_out,
        W=W,
        sb_c=sb_c,
        eps=eps,
        compute_rpa=(advance_ffn_next or is_last),
    )
    _attn_soft_p(c_attn, bht_r, l_attn, 1, n_pairs_sb=n_pairs_sb)
    _attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)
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
        _mxu_wqgkv_half(c_ffn, wqgkv_r, l_ffn + 1, 0, W=W)
    _attn_gate_p(c_attn, 1, W=W, n_pairs_sb=n_pairs_sb)
    _attn_qkv_prep_p(c_attn, gqt_r, gkt_r, l_attn, 2, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
    _attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
    if advance_ffn_next:
        _mxu_wqgkv_half(c_ffn, wqgkv_r, l_ffn + 1, 1, W=W)
    _attn_soft_p(c_attn, bht_r, l_attn, 2, n_pairs_sb=n_pairs_sb)
    _attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)
    _attn_gate_p(c_attn, 2, W=W, n_pairs_sb=n_pairs_sb)
    _mxu_wo(c_attn, wo_r, l_attn, W=W, sb_c=sb_c, eps=eps, compute_rpa=True)
