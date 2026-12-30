"""TPU v6e backbone Pallas kernels: mini_bwd_ffn."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels.attn_s39_packed import _LOG2E

from .mini_common import _copy_t_tile, _NoArBwdCohort, _sum8, _sum8_32


def _rmsnorm_recomp_tile(
    x_ref,
    g_t_ref,
    g_slot: int | None,
    ln_t_buf,
    rstd_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
) -> None:
    """Zero-XLU plain RMSNorm recomp storing `rstd` in `rstd_buf[0]` and optional BF16 `ln_t_buf`."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_c):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = x_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
        rstd_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))

    if ln_t_buf is not None:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_slot is None
                else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa1 = rstd_buf[0, 0:1, s0 : s0 + 128]
                xh = x_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                ln_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xh * rpa1 * gh).astype(jnp.bfloat16)


def _rmsnorm_bwd_accum_tile(
    x_ref,
    g_t_ref,
    g_slot: int | None,
    dln_t_buf,
    rstd_buf,
    dg_t_acc,
    dh_t_acc,
    *,
    W: int,
    sb_c: int,
    init_src=None,
    out_bf16=None,
    transpose_out=None,
    row_off: int = 0,
) -> None:
    """Hoisted-`gh` register-accumulated plain RMSNorm Bwd with fused residual add & optional exit."""
    inv_w = 1.0 / float(W)

    # Pass 1 (`c0` outer, step 32): hoisted `gh` + register-accumulated `dg_acc`
    dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
    for c0 in range(0, W, 32):
        gh = (
            g_t_ref[c0 : c0 + 32, :].astype(jnp.float32)
            if g_slot is None
            else g_t_ref[g_slot, c0 : c0 + 32, :].astype(jnp.float32)
        )
        dg_acc = jnp.zeros((32, 128), dtype=jnp.float32)
        for sb in range(sb_c):
            s_abs = sb * 128
            rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
            xh = x_ref[c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
            xu = xh * rpa1
            p = dln_t_buf[c0 : c0 + 32, s_abs : s_abs + 128] * xu
            dg_acc = dg_acc + p
            dot_acc8[sb] = dot_acc8[sb] + _sum8_32(p * gh)
        if g_slot is None:
            dg_t_acc[c0 : c0 + 32, :] = dg_t_acc[c0 : c0 + 32, :] + dg_acc
        else:
            dg_t_acc[g_slot, c0 : c0 + 32, :] = dg_t_acc[g_slot, c0 : c0 + 32, :] + dg_acc

    for sb in range(sb_c):
        s_abs = sb * 128
        rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
        dot_pa1 = jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * inv_w
        rpa2_dot = (rpa1 * rpa1) * dot_pa1
        rstd_buf[1, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa2_dot, (8, 128))

    if transpose_out is not None:
        for c0 in range(0, W, 128):
            gh0_bf = (
                g_t_ref[c0 : c0 + 64, :] if g_slot is None else g_t_ref[g_slot, c0 : c0 + 64, :]
            )
            gh1_bf = (
                g_t_ref[c0 + 64 : c0 + 128, :]
                if g_slot is None
                else g_t_ref[g_slot, c0 + 64 : c0 + 128, :]
            )
            for sb in range(sb_c):
                s_abs = sb * 128
                rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
                rpa2_dot = rstd_buf[1, 0:1, s_abs : s_abs + 128]
                halves = []
                for h_off, gh_bf in ((0, gh0_bf), (64, gh1_bf)):
                    ch = c0 + h_off
                    t = (
                        dln_t_buf[ch : ch + 64, s_abs : s_abs + 128] * gh_bf.astype(jnp.float32)
                    ) * rpa1
                    xh = x_ref[ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    dx = t - xh * rpa2_dot
                    if isinstance(init_src, str):
                        res = dx
                    elif init_src is None:
                        res = dh_t_acc[ch : ch + 64, s_abs : s_abs + 128] + dx
                    else:
                        res = init_src[ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32) + dx
                    halves.append(res.astype(jnp.bfloat16))
                transpose_out[row_off + s_abs : row_off + s_abs + 128, c0 : c0 + 128] = (
                    jnp.swapaxes(jnp.concatenate(halves, axis=0), 0, 1)
                )
        return

    for c0 in range(0, W, 64):
        gh = (
            g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            if g_slot is None
            else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
        )
        for sb in range(sb_c):
            s_abs = sb * 128
            rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
            rpa2_dot = rstd_buf[1, 0:1, s_abs : s_abs + 128]
            t = (dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh) * rpa1
            xh = x_ref[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
            dx = t - xh * rpa2_dot
            if isinstance(init_src, str):
                res = dx
            elif init_src is None:
                res = dh_t_acc[c0 : c0 + 64, s_abs : s_abs + 128] + dx
            else:
                res = init_src[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32) + dx
            if out_bf16 is not None:
                out_bf16[c0 : c0 + 64, s_abs : s_abs + 128] = res.astype(jnp.bfloat16)
            else:
                dh_t_acc[c0 : c0 + 64, s_abs : s_abs + 128] = res


def _swiglu_bwd_cohort(gu_t_buf, dact_t_buf, act_t_buf, dgu_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe (64, 128) Python-unrolled SwiGLU Bwd on `[2F, m_c]` (peak <= 24 VREGs)."""
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 64):
            g_v = gu_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            sig_g = jax.nn.sigmoid(g_v)
            silu_g = g_v * sig_g
            dsilu_g = sig_g * (1.0 + g_v * (1.0 - sig_g))
            u_v = gu_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (silu_g * u_v).astype(jnp.bfloat16)
            u_dsilu = u_v * dsilu_g
            da = dact_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            dgu_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (da * u_dsilu).astype(jnp.bfloat16)
            dgu_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128] = (da * silu_g).astype(jnp.bfloat16)


def _ffn_bwd_noar_tile(
    x_ref,
    dh_t_acc,
    l_loc: int,
    gpf_t_r,
    wgu_r,
    wgu_t_r,
    wdn_t_r,
    dgpf_t_acc,
    dwgu_t_acc,
    dwdn_acc,
    rstd_buf,
    ln_t_buf,
    dy_t_buf,
    dln_t_buf,
    big_a_buf,
    big_b_buf,
    act_t_buf,
    dact_t_buf,
    *,
    W: int,
    F: int,
    sb_c: int,
    eps: float,
    dy_src_bf16=None,
) -> None:
    """Single-512 Pure-NT FFN Sublayer Bwd (plain pre-norm residual)."""
    if dy_src_bf16 is None:
        _copy_t_tile(dh_t_acc, dy_t_buf, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        dy_ref = dy_t_buf
    else:
        dy_ref = dy_src_bf16

    _rmsnorm_recomp_tile(x_ref, gpf_t_r, l_loc, ln_t_buf, rstd_buf, W=W, sb_c=sb_c, eps=eps)

    big_a_buf[0 : 2 * F, :] = lax.dot_general(
        wgu_r[l_loc, :, :],
        ln_t_buf[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    dact_t_buf[...] = lax.dot_general(
        wdn_t_r[l_loc, :, :],
        dy_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)

    _swiglu_bwd_cohort(big_a_buf, dact_t_buf, act_t_buf, big_b_buf, F=F, sb_c=sb_c)

    dln_t_buf[...] = lax.dot_general(
        wgu_t_r[l_loc, :, :],
        big_b_buf[0 : 2 * F, :],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
        dy_ref[...],
        act_t_buf[...],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...],
        big_b_buf[0 : 2 * F, :],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    _rmsnorm_bwd_accum_tile(
        x_ref,
        gpf_t_r,
        l_loc,
        dln_t_buf,
        rstd_buf,
        dgpf_t_acc,
        dh_t_acc,
        W=W,
        sb_c=sb_c,
        init_src=dy_src_bf16,
    )


def _bwd_dual_p_qk(
    c: _NoArBwdCohort,
    p: int,
    l_loc: int,
    gqt_r,
    gkt_r,
    *,
    W: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """VPU: QK-RMSNorm recompute for head-pair `p` at local layer `l_loc` into cohort buffers."""
    c0 = p * 128
    inv64 = 1.0 / 64.0
    qk_base = p * n_pairs_sb
    for hi in (0, 1):
        r0 = hi * 64
        c_h = c0 + r0
        gq = gqt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                qh = c.big_a[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                r_slot = (sb_i * 2 + hi) * 8
                c.r_buf[qk_idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rq, (8, 128))
                c.q_mat[qk_idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                    qh * rq * gq
                ).astype(jnp.bfloat16)
    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        c_h = c0 + r0
        gk = gkt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                kh = c.big_a[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                r_slot = (4 + sb_i * 2 + hi) * 8
                c.r_buf[qk_idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rk, (8, 128))
                c.k_mat[qk_idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                    kh * rk * gk
                ).astype(jnp.bfloat16)


def _bwd_dual_p_qkt(c: _NoArBwdCohort, p: int, *, n_pairs_sb: int) -> None:
    """MXU: QK^T recompute for head-pair `p` (`k_mat[p]^T @ q_mat[p] -> s_buf`)."""
    qk_base = p * n_pairs_sb
    for pi in range(n_pairs_sb):
        qk_idx = qk_base + pi
        c.s_buf[pi, :, :] = lax.dot_general(
            c.k_mat[qk_idx, :, :],
            c.q_mat[qk_idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_dual_p_softv(
    c: _NoArBwdCohort, p: int, l_loc: int, bht_r, *, W: int, n_pairs_sb: int
) -> None:
    """VPU: Softmax recompute from saved LSE + V-pack for head-pair `p` at local layer `l_loc`."""
    h0 = 2 * p
    h1 = h0 + 1
    c0 = p * 128
    scale_log2 = 0.125 * _LOG2E
    for pi in range(n_pairs_sb):
        s0 = pi * 256
        sb_a = 2 * pi
        sb_b = sb_a + 1
        for sb_off, h_off, h_idx, sb_idx in (
            (0, 0, h0, sb_a),
            (0, 128, h1, sb_a),
            (128, 0, h0, sb_b),
            (128, 128, h1, sb_b),
        ):
            lse_row = c.lse_r[l_loc, sb_idx, :, :][h_idx : h_idx + 1, :]
            st = (
                c.s_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                + bht_r[l_loc, h_idx, :, :]
            )
            c.pT_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] = jnp.exp2(
                st - lse_row
            ).astype(jnp.bfloat16)
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            c.v_mat[pi, sb_off : sb_off + 64, 0:128] = c.big_a[
                3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
            ]
            c.v_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = c.big_a[
                3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
            ]


def _bwd_dual_p_pv(c: _NoArBwdCohort, *, n_pairs_sb: int) -> None:
    """MXU: PV recompute (`v_mat @ pT_buf -> s_buf`)."""
    for pi in range(n_pairs_sb):
        c.s_buf[pi, :, :] = lax.dot_general(
            c.v_mat[pi, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_dual_p_gate(c: _NoArBwdCohort, p: int, *, W: int, n_pairs_sb: int) -> None:
    """VPU: Gate fwd/bwd + `D` scalar + `do_mat` pack (reusing `dact_t`/`act_t`)."""
    c0 = p * 128
    for pi in range(n_pairs_sb):
        s0 = pi * 256
        for sb_i, sb_off in ((0, 0), (1, 128)):
            s_abs = s0 + sb_off
            for hi in (0, 1):
                r0 = hi * 64
                r1 = r0 + 64
                o_h = c.s_buf[pi, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128]
                g_h = c.big_a[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                dog_h = c.dact_t[c0 + r0 : c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                sig_h = jax.nn.sigmoid(g_h)
                c.act_t[c0 + r0 : c0 + r1, s_abs : s_abs + 128] = (o_h * sig_h).astype(jnp.bfloat16)
                do_raw_h = dog_h * sig_h
                c.big_b[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128] = (
                    do_raw_h * o_h * (1.0 - sig_h)
                ).astype(jnp.bfloat16)
                D_h = jnp.sum(_sum8(do_raw_h * o_h), axis=0, keepdims=True)
                d_slot = (sb_i * 2 + hi) * 8
                c.D_buf[pi, d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                c.do_mat[pi, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(
                    jnp.bfloat16
                )


def _bwd_dual_p_dvdp(c: _NoArBwdCohort, *, n_pairs_sb: int) -> None:
    """MXU: `dV = do_mat @ pT^T` and `dP = v_mat^T @ do_mat`."""
    for pi in range(n_pairs_sb):
        c.dv_buf[pi, :, :] = lax.dot_general(
            c.do_mat[pi, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        c.s_buf[pi, :, :] = lax.dot_general(
            c.v_mat[pi, :, :],
            c.do_mat[pi, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_dual_p_ds(
    c: _NoArBwdCohort, p: int, l_loc: int, dssum_acc, *, W: int, n_pairs_sb: int
) -> None:
    """VPU: Unpack `dV` into `big_b[3W..]`, compute `dS` into `pT_buf`, accum `dssum_acc[l_loc]`."""
    h0 = 2 * p
    h1 = h0 + 1
    c0 = p * 128
    for pi in range(n_pairs_sb):
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            c.big_b[3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128] = c.dv_buf[
                pi, sb_off : sb_off + 64, 0:128
            ].astype(jnp.bfloat16)
            c.big_b[3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128] = c.dv_buf[
                pi, sb_off + 64 : sb_off + 128, 128:256
            ].astype(jnp.bfloat16)

    for h_off, h_idx, d_base in ((0, h0, 0), (128, h1, 8)):
        for half in (0, 64):
            ds_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                for sb_off, d_off in ((0, 0), (128, 16)):
                    d1 = c.D_buf[pi, d_base + d_off : d_base + d_off + 1, :]
                    p_h = c.pT_buf[
                        pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128
                    ].astype(jnp.float32)
                    dp_h = c.s_buf[pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                    ds_h = p_h * (dp_h - d1)
                    ds_acc = ds_acc + ds_h
                    c.pT_buf[pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (
                        ds_h * 0.125
                    ).astype(jnp.bfloat16)
            dssum_acc[l_loc, h_idx, half : half + 64, :] = (
                dssum_acc[l_loc, h_idx, half : half + 64, :] + ds_acc
            )


def _bwd_dual_p_dqdk(c: _NoArBwdCohort, p: int, *, n_pairs_sb: int) -> None:
    """MXU: `dQ_norm = k_mat[p] @ dS_T` and `dK_norm = q_mat[p] @ dS_T^T`."""
    qk_base = p * n_pairs_sb
    for pi in range(n_pairs_sb):
        qk_idx = qk_base + pi
        c.s_buf[pi, :, :] = lax.dot_general(
            c.k_mat[qk_idx, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        c.dv_buf[pi, :, :] = lax.dot_general(
            c.q_mat[qk_idx, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_dual_p_qknb(
    c: _NoArBwdCohort,
    p: int,
    l_loc: int,
    gqt_r,
    gkt_r,
    dgqt_acc,
    dgkt_acc,
    *,
    W: int,
    n_pairs_sb: int,
) -> None:
    """VPU: Single-pass QK-RMSNorm Bwd with 4x hoisted BF16 `gq_bf`/`gk_bf` (peak <= 30 VREGs)."""
    c0 = p * 128
    inv64 = 1.0 / 64.0
    qk_base = p * n_pairs_sb

    for hi in (0, 1):
        r0 = hi * 64
        c_h = c0 + r0
        gq_bf = gqt_r[l_loc, c_h : c_h + 64, :]
        dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                r_slot = (sb_i * 2 + hi) * 8
                rq1 = c.r_buf[qk_idx, r_slot : r_slot + 1, :]
                qu = c.big_a[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32) * rq1
                dqn = c.s_buf[pi, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128]
                dg_acc = dg_acc + dqn * qu
                dqx = jnp.concatenate(
                    [
                        dqn[0:32] * gq_bf[0:32].astype(jnp.float32),
                        dqn[32:64] * gq_bf[32:64].astype(jnp.float32),
                    ],
                    axis=0,
                )
                qdot = jnp.sum(_sum8(dqx * qu), axis=0, keepdims=True) * inv64
                c.big_b[c_h : c_h + 64, s_abs : s_abs + 128] = ((dqx - qu * qdot) * rq1).astype(
                    jnp.bfloat16
                )
        dgqt_acc[l_loc, c_h : c_h + 64, :] = dgqt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        c_h = c0 + r0
        gk_bf = gkt_r[l_loc, c_h : c_h + 64, :]
        dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                r_slot = (4 + sb_i * 2 + hi) * 8
                rk1 = c.r_buf[qk_idx, r_slot : r_slot + 1, :]
                ku = (
                    c.big_a[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    * rk1
                )
                dkn = c.dv_buf[pi, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128]
                dg_acc = dg_acc + dkn * ku
                dkx = jnp.concatenate(
                    [
                        dkn[0:32] * gk_bf[0:32].astype(jnp.float32),
                        dkn[32:64] * gk_bf[32:64].astype(jnp.float32),
                    ],
                    axis=0,
                )
                kdot = jnp.sum(_sum8(dkx * ku), axis=0, keepdims=True) * inv64
                c.big_b[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128] = (
                    (dkx - ku * kdot) * rk1
                ).astype(jnp.bfloat16)
        dgkt_acc[l_loc, c_h : c_h + 64, :] = dgkt_acc[l_loc, c_h : c_h + 64, :] + dg_acc
