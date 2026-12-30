"""TPU v6e backbone Pallas kernels: mini_bwd_attn."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.attn_s39_packed import _LOG2E

from .mini_bwd_ffn import _rmsnorm_bwd_accum_tile, _rmsnorm_recomp_tile
from .mini_common import _copy_t_tile, _sum8


def _attn_bwd_noar_tile(
    x_ref,
    dh_t_acc,
    lse_r,  # [2, sb_c, H_pad, 128] f32
    l_loc: int,
    gpa_t_r,
    wqgkv_r,
    wqgkv_t_r,
    gqt_r,
    gkt_r,
    bht_r,
    wo_t_r,
    dgpa_t_acc,
    dwqgkv_t_acc,
    dgqt_acc,
    dgkt_acc,
    dssum_acc,
    dwo_acc,
    rstd_buf,
    ln_t_buf,
    dy_t_buf,
    dln_t_buf,
    big_a_buf,
    big_b_buf,
    act_t_buf,  # reused as ag_t [0:W, :]
    dact_t_buf,  # reused as dog_t [0:W, :]
    q_mat,
    k_mat,
    v_mat,
    do_mat,
    s_buf,
    dv_buf,
    pT_buf,
    r_buf,
    D_buf,
    *,
    W: int,
    H: int,
    sb_c: int,
    n_pairs_sb: int,
    eps: float,
    out_bf16=None,
    transpose_out=None,
) -> None:
    """Single-512 2-Slot Pipelined Attention Bwd (plain pre-norm residual, H in {4, 6, 8})."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E

    _copy_t_tile(dh_t_acc, dy_t_buf, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)

    _rmsnorm_recomp_tile(x_ref, gpa_t_r, l_loc, ln_t_buf, rstd_buf, W=W, sb_c=sb_c, eps=eps)

    big_a_buf[0 : 4 * W, :] = lax.dot_general(
        wqgkv_r[l_loc, :, :],
        ln_t_buf[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    dact_t_buf[0:W, :] = lax.dot_general(
        wo_t_r[l_loc, :, :],
        dy_t_buf[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)

    def _p_qk(p: int, buf_slot: int) -> None:
        c0 = p * 128
        for hi in (0, 1):
            r0 = hi * 64
            c_h = c0 + r0
            gq = gqt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    qh = big_a_buf[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                    r_slot = (sb_i * 2 + hi) * 8
                    r_buf[idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rq, (8, 128))
                    q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                        qh * rq * gq
                    ).astype(jnp.bfloat16)

        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            c_h = c0 + r0
            gk = gkt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    kh = big_a_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(
                        jnp.float32
                    )
                    rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                    r_slot = (4 + sb_i * 2 + hi) * 8
                    r_buf[idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rk, (8, 128))
                    k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                        kh * rk * gk
                    ).astype(jnp.bfloat16)

    def _p_qkt(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                k_mat[idx, :, :],
                q_mat[idx, :, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _p_softv(p: int, buf_slot: int) -> None:
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            sb_a = 2 * pi
            sb_b = sb_a + 1
            for sb_off, h_off, h_idx, sb_idx in (
                (0, 0, h0, sb_a),
                (0, 128, h1, sb_a),
                (128, 0, h0, sb_b),
                (128, 128, h1, sb_b),
            ):
                lse_row = lse_r[l_loc, sb_idx, :, :][h_idx : h_idx + 1, :]
                st = (
                    s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                    + bht_r[l_loc, h_idx, :, :]
                )
                pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = jnp.exp2(
                    st - lse_row
                ).astype(jnp.bfloat16)

            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                v_mat[idx, sb_off : sb_off + 64, 0:128] = big_a_buf[
                    3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
                ]
                v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = big_a_buf[
                    3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
                ]

    def _p_pv(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                v_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _p_gate(p: int, buf_slot: int) -> None:
        c0 = p * 128
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                for hi in (0, 1):
                    r0 = hi * 64
                    r1 = r0 + 64
                    o_h = s_buf[idx, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128]
                    g_h = big_a_buf[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128].astype(
                        jnp.float32
                    )
                    dog_h = dact_t_buf[c0 + r0 : c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                    sig_h = jax.nn.sigmoid(g_h)
                    act_t_buf[c0 + r0 : c0 + r1, s_abs : s_abs + 128] = (o_h * sig_h).astype(
                        jnp.bfloat16
                    )
                    do_raw_h = dog_h * sig_h
                    big_b_buf[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128] = (
                        do_raw_h * o_h * (1.0 - sig_h)
                    ).astype(jnp.bfloat16)
                    D_h = jnp.sum(_sum8(do_raw_h * o_h), axis=0, keepdims=True)
                    d_slot = (sb_i * 2 + hi) * 8
                    D_buf[idx, d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                    do_mat[idx, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(
                        jnp.bfloat16
                    )

    def _p_dvdp(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            dv_buf[idx, :, :] = lax.dot_general(
                do_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            s_buf[idx, :, :] = lax.dot_general(
                v_mat[idx, :, :],
                do_mat[idx, :, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _p_ds(p: int, buf_slot: int) -> None:
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                big_b_buf[3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128] = dv_buf[
                    idx, sb_off : sb_off + 64, 0:128
                ].astype(jnp.bfloat16)
                big_b_buf[3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128] = dv_buf[
                    idx, sb_off + 64 : sb_off + 128, 128:256
                ].astype(jnp.bfloat16)

        for h_off, h_idx, d_base in ((0, h0, 0), (128, h1, 8)):
            for half in (0, 64):
                ds_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for pi in range(n_pairs_sb):
                    idx = buf_slot * n_pairs_sb + pi
                    for sb_off, d_off in ((0, 0), (128, 16)):
                        d1 = D_buf[idx, d_base + d_off : d_base + d_off + 1, :]
                        p_h = pT_buf[
                            idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128
                        ].astype(jnp.float32)
                        dp_h = s_buf[idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        ds_h = p_h * (dp_h - d1)
                        ds_acc = ds_acc + ds_h
                        pT_buf[idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (
                            ds_h * 0.125
                        ).astype(jnp.bfloat16)
                dssum_acc[l_loc, h_idx, half : half + 64, :] = (
                    dssum_acc[l_loc, h_idx, half : half + 64, :] + ds_acc
                )

    def _p_dqdk(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                k_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dv_buf[idx, :, :] = lax.dot_general(
                q_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _p_qknb(p: int, buf_slot: int) -> None:
        c0 = p * 128
        for hi in (0, 1):
            r0 = hi * 64
            c_h = c0 + r0
            gq_bf = gqt_r[l_loc, c_h : c_h + 64, :]
            dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    r_slot = (sb_i * 2 + hi) * 8
                    rq1 = r_buf[idx, r_slot : r_slot + 1, :]
                    qu = big_a_buf[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32) * rq1
                    dqn = s_buf[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128]
                    dg_acc = dg_acc + dqn * qu
                    dqx = jnp.concatenate(
                        [
                            dqn[0:32] * gq_bf[0:32].astype(jnp.float32),
                            dqn[32:64] * gq_bf[32:64].astype(jnp.float32),
                        ],
                        axis=0,
                    )
                    qdot = jnp.sum(_sum8(dqx * qu), axis=0, keepdims=True) * inv64
                    big_b_buf[c_h : c_h + 64, s_abs : s_abs + 128] = (
                        (dqx - qu * qdot) * rq1
                    ).astype(jnp.bfloat16)
            dgqt_acc[l_loc, c_h : c_h + 64, :] = dgqt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            c_h = c0 + r0
            gk_bf = gkt_r[l_loc, c_h : c_h + 64, :]
            dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    r_slot = (4 + sb_i * 2 + hi) * 8
                    rk1 = r_buf[idx, r_slot : r_slot + 1, :]
                    ku = (
                        big_a_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(
                            jnp.float32
                        )
                        * rk1
                    )
                    dkn = dv_buf[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128]
                    dg_acc = dg_acc + dkn * ku
                    dkx = jnp.concatenate(
                        [
                            dkn[0:32] * gk_bf[0:32].astype(jnp.float32),
                            dkn[32:64] * gk_bf[32:64].astype(jnp.float32),
                        ],
                        axis=0,
                    )
                    kdot = jnp.sum(_sum8(dkx * ku), axis=0, keepdims=True) * inv64
                    big_b_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128] = (
                        (dkx - ku * kdot) * rk1
                    ).astype(jnp.bfloat16)
            dgkt_acc[l_loc, c_h : c_h + 64, :] = dgkt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

    if n_pairs == 2:
        _p_qk(0, 0)
        _p_qkt(0)
        _p_qk(1, 1)
        _p_qkt(1)
        _p_softv(0, 0)
        _p_pv(0)
        _p_softv(1, 1)
        _p_pv(1)
        _p_gate(0, 0)
        _p_dvdp(0)
        _p_gate(1, 1)
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _p_dvdp(1)
        _p_ds(0, 0)
        _p_dqdk(0)
        _p_ds(1, 1)
        _p_dqdk(1)
        _p_qknb(0, 0)
        _p_qknb(1, 1)
    elif n_pairs == 3:
        _p_qk(0, 0)
        _p_qkt(0)
        _p_qk(1, 1)
        _p_qkt(1)
        _p_softv(0, 0)
        _p_pv(0)
        _p_softv(1, 1)
        _p_pv(1)
        _p_gate(0, 0)
        _p_dvdp(0)
        _p_gate(1, 1)
        _p_dvdp(1)
        _p_ds(0, 0)
        _p_dqdk(0)
        _p_ds(1, 1)
        _p_dqdk(1)
        _p_qknb(0, 0)
        _p_qk(2, 0)
        _p_qkt(0)
        _p_qknb(1, 1)
        _p_softv(2, 0)
        _p_pv(0)
        _p_gate(2, 0)
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _p_dvdp(0)
        _p_ds(2, 0)
        _p_dqdk(0)
        _p_qknb(2, 0)
    elif n_pairs == 4:
        _p_qk(0, 0)
        _p_qkt(0)
        _p_qk(1, 1)
        _p_qkt(1)
        _p_softv(0, 0)
        _p_pv(0)
        _p_softv(1, 1)
        _p_pv(1)
        _p_gate(0, 0)
        _p_dvdp(0)
        _p_gate(1, 1)
        _p_dvdp(1)
        _p_ds(0, 0)
        _p_dqdk(0)
        _p_ds(1, 1)
        _p_dqdk(1)
        _p_qknb(0, 0)
        _p_qk(2, 0)
        _p_qkt(0)
        _p_qknb(1, 1)
        _p_qk(3, 1)
        _p_qkt(1)
        _p_softv(2, 0)
        _p_pv(0)
        _p_softv(3, 1)
        _p_pv(1)
        _p_gate(2, 0)
        _p_dvdp(0)
        _p_gate(3, 1)
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _p_dvdp(1)
        _p_ds(2, 0)
        _p_dqdk(0)
        _p_ds(3, 1)
        _p_dqdk(1)
        _p_qknb(2, 0)
        _p_qknb(3, 1)
    else:
        for p in range(n_pairs):
            _p_qk(p, 0)
            _p_qkt(0)
            _p_softv(p, 0)
            _p_pv(0)
            _p_gate(p, 0)
            _p_dvdp(0)
            _p_ds(p, 0)
            _p_dqdk(0)
            _p_qknb(p, 0)
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    dln_t_buf[...] = lax.dot_general(
        wqgkv_t_r[l_loc, :, :],
        big_b_buf[0 : 4 * W, :],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...],
        big_b_buf[0 : 4 * W, :],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    _rmsnorm_bwd_accum_tile(
        x_ref,
        gpa_t_r,
        l_loc,
        dln_t_buf,
        rstd_buf,
        dgpa_t_acc,
        dh_t_acc,
        W=W,
        sb_c=sb_c,
        init_src=None,
        out_bf16=out_bf16,
        transpose_out=transpose_out,
    )
