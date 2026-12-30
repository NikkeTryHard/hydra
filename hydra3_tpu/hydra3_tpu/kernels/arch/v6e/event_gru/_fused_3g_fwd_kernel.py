from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru._fused_3g_fwd_active import (
    _make_fused_3g_fwd_run_active_tile,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _SEQ_PAD,
    _T_CHUNK,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import Fused3gFwdRefs


def _make_fused_3g_fwd_kernel(refs: Fused3gFwdRefs) -> Any:
    W = refs.W
    bt = refs.bt
    emit_h_all = refs.emit_h_all
    mat_dtype = refs.mat_dtype
    retro_residual = refs.retro_residual
    t_total = refs.t_total

    def _fwd_kernel(*kernel_refs):
        idx = 0
        (
            ev_ref,
            lens_ref,
            emb_ref,
            dw1w_ref,
            dw1b_ref,
            dw2w_ref,
            dw2b_ref,
            wx_ref,
            wh_ref,
            bx_ref,
            bh_ref,
            wout_ref,
            tile_max_len_ref,
        ) = kernel_refs[idx : idx + 13]
        idx += 13
        retro_alpha_ref: Any = None
        w_censor_ref: Any = None
        if retro_residual:
            retro_alpha_ref, w_censor_ref = kernel_refs[idx], kernel_refs[idx + 1]
            idx += 2
        if emit_h_all:
            out_ref, h_all_out_ref = kernel_refs[idx], kernel_refs[idx + 1]
            idx += 2
            h_target = h_all_out_ref
        else:
            out_ref = kernel_refs[idx]
            idx += 1
        (
            ev_tb_buf,
            oh128_chunk_buf,
            x0_chunk_buf,
            c1_stripe_buf,
            x0_hist,
            c1_hist,
            h_carry,
            h_cur_m,
            c2_chunk_buf,
            xg_buf,
            u_buf,
            h_stage,
            ab_buf,
            hp_buf,
            eg24_buf,
        ) = kernel_refs[idx : idx + 15]
        idx += 15
        if not emit_h_all:
            h_target = kernel_refs[idx]
            idx += 1
        assert idx == len(kernel_refs)
        refs.ev_ref = ev_ref
        refs.lens_ref = lens_ref
        refs.emb_ref = emb_ref
        refs.dw1w_ref = dw1w_ref
        refs.dw1b_ref = dw1b_ref
        refs.dw2w_ref = dw2w_ref
        refs.dw2b_ref = dw2b_ref
        refs.wx_ref = wx_ref
        refs.wh_ref = wh_ref
        refs.bx_ref = bx_ref
        refs.bh_ref = bh_ref
        refs.wout_ref = wout_ref
        refs.retro_alpha_ref = retro_alpha_ref
        refs.w_censor_ref = w_censor_ref
        refs.out_ref = out_ref
        refs.h_target = h_target
        refs.ev_tb_buf = ev_tb_buf
        refs.oh128_chunk_buf = oh128_chunk_buf
        refs.x0_chunk_buf = x0_chunk_buf
        refs.c1_stripe_buf = c1_stripe_buf
        refs.x0_hist = x0_hist
        refs.c1_hist = c1_hist
        refs.h_carry = h_carry
        refs.h_cur_m = h_cur_m
        refs.c2_chunk_buf = c2_chunk_buf
        refs.xg_buf = xg_buf
        refs.u_buf = u_buf
        refs.h_stage = h_stage
        refs.ab_buf = ab_buf
        refs.hp_buf = hp_buf
        refs.eg24_buf = eg24_buf

        bi = pl.program_id(0)
        max_len = tile_max_len_ref[bi]
        n_act_chunks = (max_len + jnp.int32(_T_CHUNK - 1)) >> jnp.int32(3)
        z_step = min(64, bt)
        z_m = jnp.zeros((z_step, 128), dtype=mat_dtype)
        refs.max_len = max_len
        refs.n_act_chunks = n_act_chunks
        refs.z_step = z_step
        refs.z_m = z_m

        @pl.when(n_act_chunks == 0)
        def _zero_empty_tile():
            z_g = jnp.zeros((_SEQ_PAD, 128), dtype=mat_dtype)

            def _zero_out_g(gi, _):
                for w0 in range(0, W, 128):
                    out_ref[gi, :, w0 : w0 + 128] = z_g

            lax.fori_loop(0, bt, _zero_out_g, None)
            if emit_h_all:

                def _zero_h_all_t(ti, _):
                    for r0 in range(0, bt, z_step):
                        h_target[ti, r0 : r0 + z_step, :] = z_m

                lax.fori_loop(0, t_total, _zero_h_all_t, None)

        _run_active_tile = _make_fused_3g_fwd_run_active_tile(refs)

    return _fwd_kernel
