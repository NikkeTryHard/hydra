"""TPU v6e backbone Pallas kernels: mini_fwd_helpers."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl
from hydra3_tpu.kernels.attn_s39_packed import _LOG2E

from .mini_common import _h_slot_ref_and_s0, _lse_ref_and_sb, _max8, _NoArFwdCohort, _sum8


def _res_add_and_rpa_cohort(
    skip_ref,
    proj_f32: jax.Array,
    dst_ref,
    rpa_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    compute_rpa: bool,
) -> None:
    """Fused `(64, 128)` BF16 residual-add + next-RMSNorm Pass-1 (`0-ULP` bit-exact)."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_c):
        s_abs = sb * 128
        src_r, s_src = _h_slot_ref_and_s0(skip_ref, sb)
        dst_r, s_dst = _h_slot_ref_and_s0(dst_ref, sb)
        if compute_rpa:
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                h_bf = (
                    src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s_abs : s_abs + 128]
                ).astype(jnp.bfloat16)
                dst_r[c0 : c0 + 64, s_dst : s_dst + 128] = h_bf
                hf = h_bf.astype(jnp.float32)
                acc8 = acc8 + _sum8(hf * hf)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa, (8, 128))
        else:
            for c0 in range(0, W, 64):
                dst_r[c0 : c0 + 64, s_dst : s_dst + 128] = (
                    src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s_abs : s_abs + 128]
                ).astype(jnp.bfloat16)


def _compute_rpa_cohort(src_t_ref, rpa_buf, *, W: int, sb_c: int, eps: float) -> None:
    """Pass-1 RMSNorm reciprocal-RMS into `rpa_buf[0]` (`0-ULP` identical to `_rmsnorm_fwd_cohort`)."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_c):
        s_abs = sb * 128
        src_r, s_src = _h_slot_ref_and_s0(src_t_ref, sb)
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
        rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa, (8, 128))


def _rmsnorm_fwd_cohort(
    src_t_ref,
    g_t_ref,
    g_layer: Any,
    out_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    transpose_out: bool = False,
    row_off: int = 0,
    rpa_buf=None,
    use_precomputed_rpa: bool = False,
    save_copy_ref: Any = None,
) -> None:
    """Zero-XLU plain RMSNorm with hoisted `gh`, optional fused `rpa_buf`, and Dual-1024 support."""
    inv_w = 1.0 / float(W)
    rpa_list: list[jax.Array] = []
    if not use_precomputed_rpa:
        for sb in range(sb_c):
            s_abs = sb * 128
            src_r, s_src = _h_slot_ref_and_s0(src_t_ref, sb)
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                acc8 = acc8 + _sum8(xh * xh)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            if rpa_buf is not None:
                rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa, (8, 128))
            else:
                rpa_list.append(rpa)

    if transpose_out:
        for c0 in range(0, W, 128):
            gh0_bf = (
                g_t_ref[c0 : c0 + 64, :] if g_layer is None else g_t_ref[g_layer, c0 : c0 + 64, :]
            )
            gh1_bf = (
                g_t_ref[c0 + 64 : c0 + 128, :]
                if g_layer is None
                else g_t_ref[g_layer, c0 + 64 : c0 + 128, :]
            )
            for sb in range(sb_c):
                s_abs = sb * 128
                src_r, s_src = _h_slot_ref_and_s0(src_t_ref, sb)
                rpa = rpa_buf[0, 0:1, s_abs : s_abs + 128] if rpa_buf is not None else rpa_list[sb]
                x0_bf = src_r[c0 : c0 + 64, s_src : s_src + 128]
                if save_copy_ref is not None:
                    save_copy_ref[c0 : c0 + 64, s_abs : s_abs + 128] = x0_bf
                h0 = (x0_bf.astype(jnp.float32) * rpa * gh0_bf.astype(jnp.float32)).astype(
                    jnp.bfloat16
                )
                x1_bf = src_r[c0 + 64 : c0 + 128, s_src : s_src + 128]
                if save_copy_ref is not None:
                    save_copy_ref[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = x1_bf
                h1 = (x1_bf.astype(jnp.float32) * rpa * gh1_bf.astype(jnp.float32)).astype(
                    jnp.bfloat16
                )
                out_buf[row_off + s_abs : row_off + s_abs + 128, c0 : c0 + 128] = jnp.swapaxes(
                    jnp.concatenate([h0, h1], axis=0), 0, 1
                )
    else:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_layer is None
                else g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s_abs = sb * 128
                src_r, s_src = _h_slot_ref_and_s0(src_t_ref, sb)
                rpa = rpa_buf[0, 0:1, s_abs : s_abs + 128] if rpa_buf is not None else rpa_list[sb]
                xh_bf = src_r[c0 : c0 + 64, s_src : s_src + 128]
                if save_copy_ref is not None:
                    save_copy_ref[c0 : c0 + 64, s_abs : s_abs + 128] = xh_bf
                xh = xh_bf.astype(jnp.float32)
                out_buf[c0 : c0 + 64, s_abs : s_abs + 128] = (xh * rpa * gh).astype(jnp.bfloat16)


def _swiglu_fwd_cohort(big_t_buf, act_t_buf, *, F: int, sb_c: int, loop_f: bool = False) -> None:
    """VREG-safe `(32, 128)` exact SwiGLU (peak `<= 12/32` VREGs; optional `fori_loop` over F)."""
    if loop_f and not isinstance(pl.program_id(0), int):
        assert F % 64 == 0, f"loop_f=True requires F % 64 == 0, got F={F}"

        def _f_body(f_idx, _):
            f_base = f_idx * 64
            for f_off in (0, 32):
                f0 = f_base + f_off
                for sb in range(sb_c):
                    s0 = sb * 128
                    g_v = big_t_buf[pl.ds(f0, 32), s0 : s0 + 128].astype(jnp.float32)
                    u_v = big_t_buf[pl.ds(F + f0, 32), s0 : s0 + 128].astype(jnp.float32)
                    act_t_buf[pl.ds(f0, 32), s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(
                        jnp.bfloat16
                    )

        lax.fori_loop(0, F // 64, _f_body, None)
        return
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 32):
            g_v = big_t_buf[f0 : f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            u_v = big_t_buf[F + f0 : F + f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 32, s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)


def _fwd_attn_qkv_prep_p(
    c: _NoArFwdCohort,
    gqt_r,
    gkt_r,
    l_loc: Any,
    p: int,
    *,
    W: int,
    n_pairs_sb: int,
    eps: float,
    slot_base: int = 0,
) -> None:
    """VPU: 1-pair QK-RMSNorm + V-pack for head-pair `p` into `[n_slots, 256, 256]` buffers."""
    inv64 = 1.0 / 64.0
    c0 = p * 128
    for hi in (0, 1):
        r0 = hi * 64
        gq = gqt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                qh = c.big_t[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                c.q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                    qh * rq * gq
                ).astype(jnp.bfloat16)
    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        gk = gkt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                kh = c.big_t[2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                c.k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                    kh * rk * gk
                ).astype(jnp.bfloat16)
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            c.v_mat[idx, sb_off : sb_off + 64, 0:128] = c.big_t[
                3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
            ]
            c.v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = c.big_t[
                3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
            ]


def _fwd_attn_qkt_p(c: _NoArFwdCohort, *, n_pairs_sb: int, slot_base: int = 0) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` QK^T GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_soft_p(
    c: _NoArFwdCohort,
    bht_r,
    l_loc: Any,
    p: int,
    *,
    H_pad: int,
    n_pairs_sb: int,
    loop_h: bool = False,
    slot_base: int = 0,
) -> None:
    """VPU: 2-half `(64, 128)` online softmax + hoisted `b0`/`b1` + direct LSE write (0 `lse_list`)."""
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]
    h0 = 2 * p
    h1 = h0 + 1

    def _run_one_head(h_off: Any, h_idx: Any, *, init_lse_zero: bool) -> None:
        sl0 = slice(h_off, h_off + 64) if isinstance(h_off, int) else pl.ds(h_off, 64)
        sl1 = slice(h_off + 64, h_off + 128) if isinstance(h_off, int) else pl.ds(h_off + 64, 64)
        # Pass 1: hoist b0 [0:64, :] ONCE per head across all sb_c superblocks
        b0 = bht_r[l_loc, h_idx, 0:64, :]
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0_base = pi * 256
            for sb_off in (0, 128):
                s_abs = s0_base + sb_off
                s0 = c.s_buf[idx, sl0, sb_off : sb_off + 128] * scale_log2 + b0
                m0 = jnp.max(_max8(s0), axis=0, keepdims=True)
                s0_shift = jnp.where(m0 > -1.0e20, s0 - m0, jnp.float32(-1.0e9))
                e0 = jnp.exp2(s0_shift)
                l0 = jnp.sum(_sum8(e0), axis=0, keepdims=True)
                c.s_buf[idx, sl0, sb_off : sb_off + 128] = e0
                c.rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(m0, (8, 128))
                c.rpa_buf[1, :, s_abs : s_abs + 128] = jnp.broadcast_to(l0, (8, 128))

        # Pass 2: hoist b1 [64:128, :] ONCE per head; finish online rescale + direct LSE write
        b1 = bht_r[l_loc, h_idx, 64:128, :]
        for pi in range(n_pairs_sb):
            idx = slot_base + pi
            s0_base = pi * 256
            sb_a = 2 * pi
            for sb_off, sb_idx in ((0, sb_a), (128, sb_a + 1)):
                s_abs = s0_base + sb_off
                s1 = c.s_buf[idx, sl1, sb_off : sb_off + 128] * scale_log2 + b1
                m1 = jnp.max(_max8(s1), axis=0, keepdims=True)
                m0 = c.rpa_buf[0, 0:1, s_abs : s_abs + 128]
                l0 = c.rpa_buf[1, 0:1, s_abs : s_abs + 128]
                m = jnp.maximum(m0, m1)
                alpha = jnp.exp2(jnp.where(m0 > -1.0e20, m0 - m, jnp.float32(-1.0e9)))
                s1_shift = jnp.where(m > -1.0e20, s1 - m, jnp.float32(-1.0e9))
                e1 = jnp.exp2(s1_shift)
                l = alpha * l0 + jnp.sum(_sum8(e1), axis=0, keepdims=True)
                l_safe = jnp.where(l > 0.0, l, jnp.float32(1.0))
                inv_l = jnp.where(l > 0.0, lax.reciprocal(l_safe), jnp.float32(0.0))
                c.pT_buf[idx, sl1, sb_off : sb_off + 128] = (e1 * inv_l).astype(jnp.bfloat16)
                e0 = c.s_buf[idx, sl0, sb_off : sb_off + 128]
                c.pT_buf[idx, sl0, sb_off : sb_off + 128] = (e0 * (alpha * inv_l)).astype(
                    jnp.bfloat16
                )

                lse_val = jnp.where(l > 0.0, m + jnp.log2(l_safe), jnp.float32(-1.0e9))
                lse_ref, lse_sb = _lse_ref_and_sb(c.lse_out, sb_idx)
                if init_lse_zero:
                    lse_ref[l_loc, lse_sb, :, :] = jnp.where(h_rows == 0, lse_val, jnp.float32(0.0))
                else:
                    cur_lse = lse_ref[l_loc, lse_sb, :, :]
                    lse_ref[l_loc, lse_sb, :, :] = jnp.where(h_rows == h_idx, lse_val, cur_lse)

    if loop_h and not isinstance(pl.program_id(0), int):
        if p == 0:
            z_lse = jnp.zeros((H_pad, 128), dtype=jnp.float32)
            for sb_idx in range(2 * n_pairs_sb):
                lse_ref, lse_sb = _lse_ref_and_sb(c.lse_out, sb_idx)
                lse_ref[l_loc, lse_sb, :, :] = z_lse

        def _h_body(h_i, _):
            _run_one_head(h_i * 128, h0 + h_i, init_lse_zero=False)

        lax.fori_loop(0, 2, _h_body, None)
        return

    for h_off, h_idx in ((0, h0), (128, h1)):
        _run_one_head(h_off, h_idx, init_lse_zero=(h_idx == 0))


def _fwd_attn_pv_p(c: _NoArFwdCohort, *, n_pairs_sb: int, slot_base: int = 0) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` PV GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_gate_p(
    c: _NoArFwdCohort, p: int, *, W: int, n_pairs_sb: int, slot_base: int = 0
) -> None:
    """VPU: `(32, 128)` sub-tiled output sigmoid gate for head-pair `p` (`<= 12/32` VREGs)."""
    c0 = p * 128
    for pi in range(n_pairs_sb):
        idx = slot_base + pi
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            for r0 in (0, 32, 64, 96):
                o_v = c.s_buf[idx, sb_off + r0 : sb_off + r0 + 32, sb_off : sb_off + 128]
                g_v = c.big_t[W + c0 + r0 : W + c0 + r0 + 32, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                c.ag_t[c0 + r0 : c0 + r0 + 32, s_abs : s_abs + 128] = (
                    o_v * jax.nn.sigmoid(g_v)
                ).astype(jnp.bfloat16)


def _fwd_attn_qkv_prep_lockstep(
    c: _NoArFwdCohort,
    gqt_r,
    gkt_r,
    l_loc: Any,
    *,
    W: int,
    n_pairs: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """VPU: QK-RMSNorm + V-pack across all `n_pairs` into `[n_slots, 256, 256]`."""
    for p in range(n_pairs):
        _fwd_attn_qkv_prep_p(
            c, gqt_r, gkt_r, l_loc, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps, slot_base=p * n_pairs_sb
        )


def _fwd_attn_soft_lockstep(
    c: _NoArFwdCohort,
    bht_r,
    l_loc: Any,
    *,
    H_pad: int,
    n_pairs: int,
    n_pairs_sb: int,
) -> None:
    """VPU: zero-spill 2-half online softmax + direct LSE save across all `n_pairs` (0 `scf.for`)."""
    for p in range(n_pairs):
        _fwd_attn_soft_p(
            c,
            bht_r,
            l_loc,
            p,
            H_pad=H_pad,
            n_pairs_sb=n_pairs_sb,
            loop_h=False,
            slot_base=p * n_pairs_sb,
        )


def _fwd_attn_gate_lockstep(c: _NoArFwdCohort, *, W: int, n_pairs: int, n_pairs_sb: int) -> None:
    """VPU: `(32, 128)` sub-tiled output sigmoid gate across all `n_pairs`."""
    for p in range(n_pairs):
        _fwd_attn_gate_p(c, p, W=W, n_pairs_sb=n_pairs_sb, slot_base=p * n_pairs_sb)


def _fwd_attn_qkv_prep_all(
    c: _NoArFwdCohort,
    gqt_r,
    gkt_r,
    l_loc: int,
    *,
    W: int,
    n_pairs: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """VPU: QK-RMSNorm + V-pack across ALL `n_pairs` head-pairs into cohort's private buffers."""
    inv64 = 1.0 / 64.0
    for p in range(n_pairs):
        c0 = p * 128
        sb_base = p * n_pairs_sb
        for hi in (0, 1):
            r0 = hi * 64
            gq = gqt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = sb_base + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    qh = c.big_t[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                    c.q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                        qh * rq * gq
                    ).astype(jnp.bfloat16)
        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            gk = gkt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = sb_base + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    kh = c.big_t[
                        2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128
                    ].astype(jnp.float32)
                    rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                    c.k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                        kh * rk * gk
                    ).astype(jnp.bfloat16)
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                c.v_mat[idx, sb_off : sb_off + 64, 0:128] = c.big_t[
                    3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
                ]
                c.v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = c.big_t[
                    3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
                ]


def _fwd_attn_qkt_all(c: _NoArFwdCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` QK^T GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_soft_all(
    c: _NoArFwdCohort, bht_r, l_loc: int, *, H_pad: int, n_pairs: int, n_pairs_sb: int
) -> None:
    """VPU: all `n_pairs` graph-biased softmax tiles `s_buf -> pT_buf` + LSE save."""
    sb_c = 2 * n_pairs_sb
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]
    lse_list = [jnp.zeros((H_pad, 128), dtype=jnp.float32) for _ in range(sb_c)]

    for p in range(n_pairs):
        h0 = 2 * p
        h1 = h0 + 1
        sb_base = p * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            sb_a = 2 * pi
            sb_b = sb_a + 1
            for sb_off, h_off, h_idx, sb_idx in (
                (0, 0, h0, sb_a),
                (0, 128, h1, sb_a),
                (128, 0, h0, sb_b),
                (128, 128, h1, sb_b),
            ):
                st = (
                    c.s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                    + bht_r[l_loc, h_idx, :, :]
                )
                mx = jnp.max(st, axis=0, keepdims=True)
                e = jnp.exp2(st - mx)
                sm = jnp.sum(e, axis=0, keepdims=True)
                lse_val = mx + jnp.log2(sm)
                lse_list[sb_idx] = jnp.where(h_rows == h_idx, lse_val, lse_list[sb_idx])
                c.pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = (
                    e * lax.reciprocal(sm)
                ).astype(jnp.bfloat16)

    for sb in range(sb_c):
        c.lse_out[l_loc, sb, :, :] = lse_list[sb]


def _fwd_attn_pv_all(c: _NoArFwdCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` PV GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_gate_all(c: _NoArFwdCohort, *, W: int, n_pairs: int, n_pairs_sb: int) -> None:
    """VPU: all `n_pairs` output sigmoid gates `s_buf * sigmoid(G) -> ag_t`."""
    for p in range(n_pairs):
        c0 = p * 128
        sb_base = p * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                o0 = c.s_buf[idx, sb_off : sb_off + 64, sb_off : sb_off + 128]
                g0 = c.big_t[W + c0 : W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                c.ag_t[c0 : c0 + 64, s_abs : s_abs + 128] = (o0 * jax.nn.sigmoid(g0)).astype(
                    jnp.bfloat16
                )
                o1 = c.s_buf[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                g1 = c.big_t[W + c0 + 64 : W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                c.ag_t[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = (o1 * jax.nn.sigmoid(g1)).astype(
                    jnp.bfloat16
                )
