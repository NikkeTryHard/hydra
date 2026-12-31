"""TPU v6e backbone Pallas kernels: mini_fwd_dual1024."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu

from .mini_common import _init_paired_2sb_zeros, _lp_kw, _NoArFwdCohort, _transpose_entry_cohort
from .mini_fwd_helpers import (
    _compute_rpa_cohort,
    _fwd_attn_gate_lockstep,
    _fwd_attn_gate_p,
    _fwd_attn_pv_all,
    _fwd_attn_pv_p,
    _fwd_attn_qkt_all,
    _fwd_attn_qkt_p,
    _fwd_attn_qkv_prep_lockstep,
    _fwd_attn_qkv_prep_p,
    _fwd_attn_soft_lockstep,
    _fwd_attn_soft_p,
    _res_add_and_rpa_cohort,
    _rmsnorm_fwd_cohort,
    _swiglu_fwd_cohort,
)


def _stage_fwd_packed_noar_pallas(
    stage_idx: int,
    stage_inputs: tuple[jax.Array, ...],
    wqgkv_all,
    wo_all,
    wgu_all,
    wdn_all,
    gpa_t_all,
    gqt_all,
    gkt_all,
    gpf_t_all,
    bht_all,
    gfin_t,
    *,
    depth: int,
    stage_depth: int,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Fused `stage_depth in (3, 6)` Phase-Shifted Dual-1024/Dual-512 Training FWD Pallas kernel.

    Exact VMEM accounting for `5m_clean` (`D=6, W=256, F=512, H=4, n_coh=2`, 1-pair attention):
    - `1x6L` Dual-1024 (`stage_depth=6, sb_c=8, m_c=1024, m_tile=2048`):
      `11.31` weights + `14.12` 2-coh scratch + `30.75` 2x I/O = `56.19 MiB` (`<= 60 MiB << 92 MiB`).
      Writes split-half `[n_tiles_fwd, 2, 12, W, 512]` / `[n_tiles_fwd, 2, W, 512]` /
      `[n_tiles_fwd, 2, 6, 4, H_pad, 128]` that zero-copy reshape directly into Dual-512 `2x3L` BWD!
    - `1x6L` Dual-512  (`stage_depth=6, sb_c=4, m_c=512, m_tile=1024`):
      `11.31` weights + `7.06` 2-coh scratch + `15.38` 2x I/O = `33.75 MiB` (`<< 75 MiB << 92 MiB`).
    - `2x3L` Dual-512  (`stage_depth=3, sb_c=4`): `20.94 MiB` peak (S1), `20.88 MiB` (S0).
    - `fast12m 1x6L` Dual-512 (`W=384, F=1024, H=6, sb_c=4`, 1-loop all-3-pair lockstep + `h_cur`):
      `26.53` weights + `17.31` 2-coh scratch + `22.88` 2x I/O = `66.72 MiB` (`<= 75 MiB << 92 MiB`).
    """
    assert depth in (2, 4, 6) and stage_depth in (2, 3, 6) and depth % stage_depth == 0
    assert sb_c in (4, 8)
    split_half = sb_c == 8
    assert (not split_half) or (stage_depth == depth and stage_idx == 0 and is_last)
    n_stages = depth // stage_depth
    assert 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    H_pad = ((H + 7) // 8) * 8
    n_coh = 2

    if stage_idx == 0:
        n_tiles, _, W = stage_inputs[0].shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0 and W == H * 64
    big_w = max(2 * F, 4 * W)
    # 1-loop all-3-pair unsplit lockstep strictly for fast12m 1x6L Dual-512 Train FWD:
    # 1 unified scf.for (0 inner scf.for barriers), matching rollout/mini_schedule.py SOL (~56 us/tile).
    use_lockstep_1loop = (
        stage_idx == 0 and W == 384 and F == 1024 and H == 6 and is_last and not split_half
    )
    n_attn_slots = (n_pairs * n_pairs_sb) if use_lockstep_1loop else n_pairs_sb

    def _mxu_wqgkv(c: _NoArFwdCohort, wqgkv_r, l_loc: Any) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(
        c: _NoArFwdCohort,
        wo_r,
        l_loc: Any,
        *,
        skip_src: Any,
        dst: Any,
        compute_rpa: bool = True,
    ) -> None:
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            skip_src, proj, dst, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

    def _mxu_wgu(c: _NoArFwdCohort, wgu_r, l_loc: Any) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(
        c: _NoArFwdCohort,
        wdn_r,
        l_loc: Any,
        *,
        skip_src: Any,
        dst: Any,
        compute_rpa: bool,
    ) -> None:
        proj = lax.dot_general(
            wdn_r[l_loc, :, :],
            c.act_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            skip_src, proj, dst, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

    def _kernel(*args):
        pos = 0
        if stage_idx == 0:
            x_ref = args[pos]
            pos += 1
            in_h_refs: tuple[Any, ...] = ()
        else:
            x_ref = None
            in_h_refs = tuple(args[pos : pos + n_coh])
            pos += n_coh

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

        h_blk_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if stage_idx == 0:
            h_end_per_coh: tuple[Any, ...] = tuple(args[pos : pos + n_coh])
            pos += n_coh
        else:
            h_end_per_coh = ()
        lse_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if is_last:
            enc_out = args[pos]
            pos += 1
        else:
            enc_out = None

        static_h_slots: list[tuple[Any, ...]] = []
        h_cur_per_coh: list[Any] = []
        cohorts: list[_NoArFwdCohort] = []
        for ci in range(n_coh):
            if split_half:
                h_a, h_b = h_blk_per_coh[0], h_blk_per_coh[1]
                hf_a, hf_b = h_end_per_coh[0], h_end_per_coh[1]
                h_slots: tuple[Any, ...] = (
                    *((h_a.at[ci, k], h_b.at[ci, k]) for k in range(2 * stage_depth)),
                    (hf_a.at[ci], hf_b.at[ci]),
                )
                lse_c: Any = (lse_per_coh[0].at[ci], lse_per_coh[1].at[ci])
            elif stage_idx == 0:
                h_slots = (
                    *(h_blk_per_coh[ci].at[k] for k in range(2 * stage_depth)),
                    h_end_per_coh[ci],
                )
                lse_c = lse_per_coh[ci]
            else:
                h_slots = (
                    in_h_refs[ci],
                    *(h_blk_per_coh[ci].at[k] for k in range(2 * stage_depth)),
                )
                lse_c = lse_per_coh[ci]
            static_h_slots.append(h_slots)

            ln_t, ag_t, big_t, act_t, rpa_buf = args[pos : pos + 5]
            pos += 5
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            if use_lockstep_1loop:
                h_cur_per_coh.append(args[pos])
                pos += 1
            cohorts.append(
                _NoArFwdCohort(
                    h_in=h_slots[0],
                    h_outs=h_slots[1:],
                    lse_out=lse_c,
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
                    rpa_buf=rpa_buf,
                )
            )
        assert pos == len(args)

        @pl.when(pl.program_id(0) == 0)
        def _init():
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, None, n_attn_slots)

        ca, cb = cohorts[0], cohorts[1]
        is_eager = isinstance(pl.program_id(0), int)

        def _rmsnorm(
            src_ref,
            g_ref,
            g_layer: Any,
            out_buf,
            c: _NoArFwdCohort,
            *,
            use_precomputed_rpa: bool = True,
            transpose_out: bool = False,
            save_copy_ref: Any = None,
        ) -> None:
            _rmsnorm_fwd_cohort(
                src_ref,
                g_ref,
                g_layer,
                out_buf,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=transpose_out,
                row_off=c.row_off if transpose_out else 0,
                rpa_buf=c.rpa_buf,
                use_precomputed_rpa=use_precomputed_rpa,
                save_copy_ref=save_copy_ref,
            )

        if use_lockstep_1loop:
            h_cur_a, h_cur_b = h_cur_per_coh[0], h_cur_per_coh[1]
            _transpose_entry_cohort(x_ref, h_cur_a, W=W, sb_c=sb_c, row_off=ca.row_off)
            _compute_rpa_cohort(h_cur_a, ca.rpa_buf, W=W, sb_c=sb_c, eps=eps)
            _transpose_entry_cohort(x_ref, h_cur_b, W=W, sb_c=sb_c, row_off=cb.row_off)
            _compute_rpa_cohort(h_cur_b, cb.rpa_buf, W=W, sb_c=sb_c, eps=eps)

            def _layer_body(l_loc: Any, _: Any) -> None:
                _rmsnorm(
                    h_cur_a,
                    gpa_t_r,
                    l_loc,
                    ca.ln_t,
                    ca,
                    save_copy_ref=h_blk_per_coh[0].at[2 * l_loc],
                )
                _mxu_wqgkv(ca, wqgkv_r, l_loc)
                _rmsnorm(
                    h_cur_b,
                    gpa_t_r,
                    l_loc,
                    cb.ln_t,
                    cb,
                    save_copy_ref=h_blk_per_coh[1].at[2 * l_loc],
                )
                _mxu_wqgkv(cb, wqgkv_r, l_loc)

                _fwd_attn_qkv_prep_lockstep(
                    ca, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _fwd_attn_qkt_all(ca, n_slots=n_attn_slots)
                _fwd_attn_qkv_prep_lockstep(
                    cb, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _fwd_attn_qkt_all(cb, n_slots=n_attn_slots)
                _fwd_attn_soft_lockstep(
                    ca, bht_r, l_loc, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb
                )
                _fwd_attn_pv_all(ca, n_slots=n_attn_slots)
                _fwd_attn_soft_lockstep(
                    cb, bht_r, l_loc, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb
                )
                _fwd_attn_pv_all(cb, n_slots=n_attn_slots)
                _fwd_attn_gate_lockstep(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _mxu_wo(ca, wo_r, l_loc, skip_src=h_cur_a, dst=h_cur_a, compute_rpa=True)
                _fwd_attn_gate_lockstep(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _mxu_wo(cb, wo_r, l_loc, skip_src=h_cur_b, dst=h_cur_b, compute_rpa=True)

                _rmsnorm(
                    h_cur_a,
                    gpf_t_r,
                    l_loc,
                    ca.ln_t,
                    ca,
                    save_copy_ref=h_blk_per_coh[0].at[2 * l_loc + 1],
                )
                _mxu_wgu(ca, wgu_r, l_loc)
                _rmsnorm(
                    h_cur_b,
                    gpf_t_r,
                    l_loc,
                    cb.ln_t,
                    cb,
                    save_copy_ref=h_blk_per_coh[1].at[2 * l_loc + 1],
                )
                _mxu_wgu(cb, wgu_r, l_loc)
                _swiglu_fwd_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c, loop_f=False)
                _mxu_wdn(ca, wdn_r, l_loc, skip_src=h_cur_a, dst=h_cur_a, compute_rpa=True)
                _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c, loop_f=False)
                _mxu_wdn(cb, wdn_r, l_loc, skip_src=h_cur_b, dst=h_cur_b, compute_rpa=True)

            if is_eager:
                for l_loc in range(stage_depth):
                    _layer_body(l_loc, None)
            else:
                lax.fori_loop(0, stage_depth, _layer_body, None)

            _rmsnorm(
                h_cur_a,
                gfin_t_r,
                None,
                enc_out,
                ca,
                transpose_out=True,
                save_copy_ref=h_end_per_coh[0],
            )
            _rmsnorm(
                h_cur_b,
                gfin_t_r,
                None,
                enc_out,
                cb,
                transpose_out=True,
                save_copy_ref=h_end_per_coh[1],
            )
            return

        def _h_slot(ci: int, k: int) -> Any:
            return static_h_slots[ci][k]

        def _attn_pair_core(c_attn: _NoArFwdCohort, l_attn: int, p: int) -> None:
            _fwd_attn_qkv_prep_p(
                c_attn, gqt_r, gkt_r, l_attn, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps
            )
            _fwd_attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
            _fwd_attn_soft_p(c_attn, bht_r, l_attn, p, H_pad=H_pad, n_pairs_sb=n_pairs_sb)
            _fwd_attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)

        def _phase_ffn_attn(
            ci_ffn: int,
            ci_attn: int,
            l_ffn: int,
            l_attn: int,
            *,
            advance_ffn_next: bool,
        ) -> None:
            c_ffn, c_attn = cohorts[ci_ffn], cohorts[ci_attn]
            h_ffn_in = _h_slot(ci_ffn, 2 * l_ffn + 1)
            h_ffn_out = _h_slot(ci_ffn, 2 * l_ffn + 2)
            h_attn_in = _h_slot(ci_attn, 2 * l_attn)
            h_attn_out = _h_slot(ci_attn, 2 * l_attn + 1)

            _rmsnorm(h_ffn_in, gpf_t_r, l_ffn, c_ffn.ln_t, c_ffn)
            _mxu_wgu(c_ffn, wgu_r, l_ffn)
            _fwd_attn_qkv_prep_p(
                c_attn, gqt_r, gkt_r, l_attn, 0, W=W, n_pairs_sb=n_pairs_sb, eps=eps
            )
            _fwd_attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
            _swiglu_fwd_cohort(c_ffn.big_t, c_ffn.act_t, F=F, sb_c=sb_c)
            _mxu_wdn(
                c_ffn,
                wdn_r,
                l_ffn,
                skip_src=h_ffn_in,
                dst=h_ffn_out,
                compute_rpa=(advance_ffn_next or is_last),
            )
            _fwd_attn_soft_p(c_attn, bht_r, l_attn, 0, H_pad=H_pad, n_pairs_sb=n_pairs_sb)
            _fwd_attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)
            _fwd_attn_gate_p(c_attn, 0, W=W, n_pairs_sb=n_pairs_sb)
            if advance_ffn_next:
                _rmsnorm(h_ffn_out, gpa_t_r, l_ffn + 1, c_ffn.ln_t, c_ffn)
                _mxu_wqgkv(c_ffn, wqgkv_r, l_ffn + 1)

            for p in range(1, n_pairs):
                _attn_pair_core(c_attn, l_attn, p)
                _fwd_attn_gate_p(c_attn, p, W=W, n_pairs_sb=n_pairs_sb)
            _mxu_wo(c_attn, wo_r, l_attn, skip_src=h_attn_in, dst=h_attn_out, compute_rpa=True)

        # Prologue: establish half-layer phase shift (`ca` finishes L0 ATTN; `cb` preps L0 wqgkv)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, ca.h_in, W=W, sb_c=sb_c, row_off=ca.row_off)
        _rmsnorm(ca.h_in, gpa_t_r, 0, ca.ln_t, ca, use_precomputed_rpa=False)
        _mxu_wqgkv(ca, wqgkv_r, 0)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, cb.h_in, W=W, sb_c=sb_c, row_off=cb.row_off)
        _rmsnorm(cb.h_in, gpa_t_r, 0, cb.ln_t, cb, use_precomputed_rpa=False)
        _mxu_wqgkv(cb, wqgkv_r, 0)
        for p in range(n_pairs):
            _attn_pair_core(ca, 0, p)
            _fwd_attn_gate_p(ca, p, W=W, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0, skip_src=ca.h_in, dst=_h_slot(0, 1), compute_rpa=True)

        # Steady-state phase-shifted loop (5m_clean / 2x3L — 100% unrolled, 0 scf.for)
        for l_loc in range(stage_depth - 1):
            _phase_ffn_attn(0, 1, l_loc, l_loc, advance_ffn_next=True)
            _phase_ffn_attn(1, 0, l_loc, l_loc + 1, advance_ffn_next=True)

        last_l = stage_depth - 1
        _phase_ffn_attn(0, 1, last_l, last_l, advance_ffn_next=False)

        # Epilogue: `cb` final FFN || `ca` final_norm, then `cb` final_norm
        h_cb_ffn_in = _h_slot(1, 2 * last_l + 1)
        h_ca_end = _h_slot(0, 2 * stage_depth)
        h_cb_end = _h_slot(1, 2 * stage_depth)
        _rmsnorm(h_cb_ffn_in, gpf_t_r, last_l, cb.ln_t, cb)
        _mxu_wgu(cb, wgu_r, last_l)
        if is_last:
            _rmsnorm(h_ca_end, gfin_t_r, None, enc_out, ca, transpose_out=True)
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, last_l, skip_src=h_cb_ffn_in, dst=h_cb_end, compute_rpa=is_last)
        if is_last:
            _rmsnorm(h_cb_end, gfin_t_r, None, enc_out, cb, transpose_out=True)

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
            wqgkv_all,
            wo_all,
            wgu_all,
            wdn_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            bht_all,
        ]
    )
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if split_half:
        m_half = 512
        sb_half = 4
        for _ in range(2):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, 2, 2 * stage_depth, W, m_half), jnp.bfloat16)
            )
            out_specs.append(
                pl.BlockSpec((None, 2, 2 * stage_depth, W, m_half), lambda i: (i, 0, 0, 0, 0))
            )
        for _ in range(2):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, 2, W, m_half), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, 2, W, m_half), lambda i: (i, 0, 0, 0)))
        for _ in range(2):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, 2, stage_depth, sb_half, H_pad, 128), jnp.float32)
            )
            out_specs.append(
                pl.BlockSpec(
                    (None, 2, stage_depth, sb_half, H_pad, 128), lambda i: (i, 0, 0, 0, 0, 0)
                )
            )
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
    else:
        for _ in range(n_coh):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, 2 * stage_depth, W, m_c), jnp.bfloat16)
            )
            out_specs.append(pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, 0, 0, 0)))
        if stage_idx == 0:
            for _ in range(n_coh):
                out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
                out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
        for _ in range(n_coh):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, stage_depth, sb_c, H_pad, 128), jnp.float32)
            )
            out_specs.append(
                pl.BlockSpec((None, stage_depth, sb_c, H_pad, 128), lambda i: (i, 0, 0, 0, 0))
            )
        if is_last:
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        scratch_list.extend(
            [
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ag_t
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_t
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t
                pltpu.VMEM((2, 8, m_c), jnp.float32),  # rpa_buf / online-softmax aux
                pltpu.VMEM((n_attn_slots, 256, 256), jnp.bfloat16),  # q_mat
                pltpu.VMEM((n_attn_slots, 256, 256), jnp.bfloat16),  # k_mat
                pltpu.VMEM((n_attn_slots, 256, 256), jnp.bfloat16),  # v_mat
                pltpu.VMEM((n_attn_slots, 256, 256), jnp.float32),  # s_buf
                pltpu.VMEM((n_attn_slots, 256, 256), jnp.bfloat16),  # pT_buf
            ]
        )
        if use_lockstep_1loop:
            scratch_list.append(pltpu.VMEM((W, m_c), jnp.bfloat16))  # h_cur

    k_name = (
        f"hydra_bvt_noar_d{depth}_1x{depth}_fwd"
        if stage_depth == depth
        else f"hydra_bvt_noar_d{depth}_2x3_s{stage_idx}_fwd"
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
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
