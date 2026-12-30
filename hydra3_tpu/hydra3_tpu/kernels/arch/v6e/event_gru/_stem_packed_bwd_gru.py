from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.arch.v6e.event_gru._stem_packed_bwd_chunk import (
    _make_stem_packed_bwd_chunk_body,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.common import (
    _T_CHUNK,
    _zero_2d_tiled,
)
from hydra3_tpu.kernels.arch.v6e.event_gru.refs import StemPackedBwdRefs
from hydra3_tpu.kernels.arch.v6e.event_gru.unpack import (
    _build_oh128_unpack_tables,
    _unpack_oh128_chunk_into,
)


def _make_stem_packed_bwd_run_gru_phase3(refs: StemPackedBwdRefs) -> Any:
    bh_ref = refs.bh_ref
    bt = refs.bt
    bx_ref = refs.bx_ref
    dh_u_a = refs.dh_u_a
    dh_u_b = refs.dh_u_b
    dh_z_a = refs.dh_z_a
    dh_z_b = refs.dh_z_b
    dot_kw = refs.dot_kw
    dw1b_ref = refs.dw1b_ref
    dw1w_ref = refs.dw1w_ref
    dw2b_ref = refs.dw2b_ref
    dw2w_ref = refs.dw2w_ref
    emb_ref = refs.emb_ref
    ev_tb_buf = refs.ev_tb_buf
    half_bt = refs.half_bt
    hist_a = refs.hist_a
    hist_b = refs.hist_b
    mat_dtype = refs.mat_dtype
    n_act_chunks = refs.n_act_chunks
    oh128_win = refs.oh128_win
    wh_ref = refs.wh_ref
    wh_t_buf = refs.wh_t_buf
    wx_ref = refs.wx_ref
    wx_t_buf = refs.wx_t_buf
    x0_win = refs.x0_win

    @pl.when(n_act_chunks > 0)
    def _run_gru_phase3_bwd():
        emb_128_v = emb_ref[...]
        w1 = [dw1w_ref[j, :, :][0:1, :] for j in range(5)]
        b1 = dw1b_ref[...][0:1, :]
        w2 = [dw2w_ref[j, :, :][0:1, :] for j in range(5)]
        b2 = dw2b_ref[...][0:1, :]
        wx = wx_ref[...]
        wh = wh_ref[...]
        wh_t = wh_t_buf[...]
        wx_t = wx_t_buf[...]
        bx_r1 = bx_ref[:, 0:128][0:1, :]
        bx_z1 = bx_ref[:, 128:256][0:1, :]
        bx_n1 = bx_ref[:, 256:384][0:1, :]
        bh_r1 = bh_ref[:, 0:128][0:1, :]
        bh_z1 = bh_ref[:, 128:256][0:1, :]
        bh_n1 = bh_ref[:, 256:384][0:1, :]
        b_r1 = bx_r1 + bh_r1
        b_z1 = bx_z1 + bh_z1
        oh_shift, oh_mask, oh_target = _build_oh128_unpack_tables()

        for j in range(4):
            _zero_2d_tiled(hist_a.at[j], bt, 128, jnp.float32)
            _zero_2d_tiled(hist_b.at[j], bt, 128, jnp.float32)
        _zero_2d_tiled(dh_z_a, half_bt, 128, jnp.float32)
        _zero_2d_tiled(dh_z_b, half_bt, 128, jnp.float32)
        _zero_2d_tiled(dh_u_a, half_bt, 128, jnp.float32)
        _zero_2d_tiled(dh_u_b, half_bt, 128, jnp.float32)

        z64_m = jnp.zeros((64, 128), dtype=mat_dtype)
        z32_m = jnp.zeros((32, 128), dtype=mat_dtype)
        z32_f = jnp.zeros((32, 128), dtype=jnp.float32)
        z8 = jnp.zeros((8, 128), dtype=jnp.float32)

        def _fill_oh_x0_slot(slot: Any, chunk_idx: Any) -> None:
            t_b_c = chunk_idx * _T_CHUNK

            def _fill_cohort(ci_c, _):
                c_off = ci_c * half_bt
                win_off = ci_c * (_T_CHUNK * half_bt)
                _unpack_oh128_chunk_into(
                    ev_tb_buf,
                    oh128_win,
                    t_b_c,
                    win_off,
                    oh_shift,
                    oh_mask,
                    oh_target,
                    bt=half_bt,
                    mat_dtype=mat_dtype,
                    col_base=c_off,
                    dst_slot=slot,
                )
                for h4 in (0, 4):
                    x0_win[slot, pl.ds(win_off + h4 * half_bt, 4 * half_bt), :] = lax.dot_general(
                        oh128_win[slot, pl.ds(win_off + h4 * half_bt, 4 * half_bt), :],
                        emb_128_v,
                        (((1,), (0,)), ((), ())),
                        **dot_kw,
                    )

            lax.fori_loop(0, 2, _fill_cohort, None)

        refs._fill_oh_x0_slot = _fill_oh_x0_slot
        refs.b1 = b1
        refs.b2 = b2
        refs.b_r1 = b_r1
        refs.b_z1 = b_z1
        refs.bh_n1 = bh_n1
        refs.bx_n1 = bx_n1
        refs.w1 = w1
        refs.w2 = w2
        refs.wh = wh
        refs.wh_t = wh_t
        refs.wx = wx
        refs.wx_t = wx_t
        refs.z32_f = z32_f
        refs.z32_m = z32_m
        refs.z64_m = z64_m
        refs.z8 = z8
        _chunk_bwd_body = _make_stem_packed_bwd_chunk_body(refs)

        lax.fori_loop(0, n_act_chunks, _chunk_bwd_body, None)

    return _run_gru_phase3_bwd
