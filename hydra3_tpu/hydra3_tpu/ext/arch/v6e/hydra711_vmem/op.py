"""Hydra 7.1.1 VMEM low-level ops and 4-layer stage AttnRes/core helper factories."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.ext.arch.v6e.hydra711_vmem.pack_weights import (
    _FF_OFF_FF0_B,
    _FF_OFF_G_PF,
    _OFF_G_K,
    _OFF_G_PA,
    _OFF_G_Q,
    V711_MATCH_TOKEN,
    V711_SEAT_TOKENS,
    V711_SELF_SEAT_TOKEN,
    V711_SEQ_LEN,
    _Stage4LCohort,
)
from hydra3_tpu.kernels import pl


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure-VPU balanced 3-deep pairwise 8-VREG sum `(64, 128) -> (8, 128)` with zero XLU."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _sum4(v32: jax.Array) -> jax.Array:
    """Pure-VPU balanced 2-deep pairwise 4-VREG sum `(32, 128) -> (8, 128)` with zero XLU."""
    return (v32[0:8] + v32[8:16]) + (v32[16:24] + v32[24:32])


def _tile8(v8: jax.Array) -> jax.Array:
    """Zero-op Mosaic VREG alias repeating a pre-broadcast `(8, 128)` tile to `(64, 128)`."""
    return jnp.tile(v8, (8, 1))


def _tile4(v8: jax.Array) -> jax.Array:
    """Zero-op Mosaic VREG alias repeating a pre-broadcast `(8, 128)` tile to `(32, 128)`."""
    return jnp.tile(v8, (4, 1))


def _fast_sigmoid_tanh(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e hardware `vtanh` sigmoid (`<= 1e-7` err, eliminates `exp + div`)."""
    return jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x) + jnp.float32(0.5)


def _gelu_exact_vpu(x: jax.Array) -> jax.Array:
    """Single-EUP-op `vtanh` exact-`erff` GELU via zero-clamp odd `x^2` poly (`<= 3.34e-6` err)."""
    x2 = x * x
    poly = (
        (
            (jnp.float32(1.1209040077933403e-06) * x2 + jnp.float32(-3.060763261061052e-05)) * x2
            + jnp.float32(-0.00012473978869836276)
        )
        * x2
        + jnp.float32(0.03646856139587369)
    ) * x2 + jnp.float32(0.7978283632218675)
    return x * (jnp.float32(0.5) + jnp.float32(0.5) * jnp.tanh(x * poly))


def _build_mask_128_np() -> np.ndarray:
    """Static `[128, 128]` FP32 3-game block-diagonal attention mask (0 inside 39x39, -1e9 out)."""
    mask = np.full((128, 128), -1.0e9, dtype=np.float32)
    for g in range(3):
        o = g * V711_SEQ_LEN
        mask[o : o + V711_SEQ_LEN, o : o + V711_SEQ_LEN] = 0.0
    for r in range(3 * V711_SEQ_LEN, 128):
        mask[r, r] = 0.0
    return mask


def _build_sel_ctx_40_np() -> np.ndarray:
    """Static `[40, 256]` selector extracting 24 seats + 6 self + 6 match from 2 backbone SBs."""
    sel = np.zeros((40, 256), dtype=np.float32)
    for g in range(6):
        g_base = (128 if g >= 3 else 0) + (g % 3) * V711_SEQ_LEN
        for s in range(V711_SEAT_TOKENS):
            sel[g * V711_SEAT_TOKENS + s, g_base + V711_SELF_SEAT_TOKEN + s] = 1.0
        sel[24 + g, g_base + V711_SELF_SEAT_TOKEN] = 1.0
        sel[32 + g, g_base + V711_MATCH_TOKEN] = 1.0
    return sel


_MASK_128_NP: np.ndarray = _build_mask_128_np()
_SEL_CTX_40_NP: np.ndarray = _build_sel_ctx_40_np()


def _make_stage4l_attnres_helpers(
    *,
    sb_c: int,
    W: int,
    F: int,
    inv_w: float,
    eps: float,
    vpu_helpers: dict[str, Any],
) -> dict[str, Any]:
    _ar_softmax_static = vpu_helpers["_ar_softmax_static"]
    _ar_softmax_dyn = vpu_helpers["_ar_softmax_dyn"]
    _build_flat_src_plan = vpu_helpers["_build_flat_src_plan"]
    _ar_mix_quarter = vpu_helpers["_ar_mix_quarter"]
    _ar_mix_flat_loop = vpu_helpers["_ar_mix_flat_loop"]

    def _ar_norm_pass2(
        c: _Stage4LCohort,
        acc: tuple[jax.Array, ...],
        inv_s_tuple: tuple[jax.Array, ...],
        g_ref: Any,
        g_off: int,
        *,
        transpose_out: bool = False,
        y_out_r: Any = None,
    ) -> None:
        rpa8_list: list[jax.Array] = []
        for sb in range(sb_c):
            inv_s = inv_s_tuple[sb]
            mean_sq = jnp.sum(acc[sb], axis=0, keepdims=True) * jnp.float32(inv_w) * (inv_s * inv_s)
            rpa_eff = inv_s * lax.rsqrt(mean_sq + jnp.float32(eps))
            rpa8_list.append(jnp.broadcast_to(rpa_eff, (8, 128)))
        if transpose_out:
            for c0 in range(0, W, 128):
                for sb in range(sb_c):
                    s0 = sb * 128
                    rpa32 = _tile4(rpa8_list[sb])
                    parts = [
                        (
                            c.xin_t[c0 + off : c0 + off + 32, s0 : s0 + 128]
                            * rpa32
                            * g_ref[g_off + c0 + off : g_off + c0 + off + 32, :]
                        ).astype(jnp.bfloat16)
                        for off in (0, 32, 64, 96)
                    ]
                    y_out_r[c.coh_idx, s0 : s0 + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(parts, axis=0), 0, 1
                    )
        else:
            for c0 in range(0, W, 64):
                gh = g_ref[g_off + c0 : g_off + c0 + 64, :]
                for sb in range(sb_c):
                    s0 = sb * 128
                    rpa64 = _tile8(rpa8_list[sb])
                    c.ln_t[c0 : c0 + 64, s0 : s0 + 128] = (
                        c.xin_t[c0 : c0 + 64, s0 : s0 + 128] * rpa64 * gh
                    ).astype(jnp.bfloat16)

    def _run_ar_static(
        c: _Stage4LCohort,
        s_idx: int,
        g_ref: Any,
        g_off: int,
        *,
        transpose_out: bool = False,
        y_out_r: Any = None,
    ) -> None:
        M = s_idx + 1
        inv_s_t = _ar_softmax_static(c, s_idx)
        acc = _ar_mix_flat_loop(c, m_always=M, m_max=M, s_idx=None)
        _ar_norm_pass2(c, acc, inv_s_t, g_ref, g_off, transpose_out=transpose_out, y_out_r=y_out_r)

    def _run_ar_dyn_a(
        c: _Stage4LCohort,
        s_idx: Any,
        q_blk: int,
        q_off: Any,
        g_ref: Any,
        g_off: int,
        *,
        m_always_lo: int,
        m_max_lo: int,
        m_always_hi: int,
        m_max_hi: int,
        use_hi: Any,
    ) -> None:
        """2-half zero-inner-loop Cohort-A AttnRes + RMSNorm (`<= 22` VREGs, 0 VMEM RMW)."""
        inv_s_t = _ar_softmax_dyn(c, s_idx, q_blk, q_off, m_always=m_always_lo, m_max=m_max_hi)
        acc = lax.cond(
            use_hi,
            lambda: _ar_mix_flat_loop(c, m_always=m_always_hi, m_max=m_max_hi, s_idx=s_idx),
            lambda: _ar_mix_flat_loop(c, m_always=m_always_lo, m_max=m_max_lo, s_idx=s_idx),
        )
        _ar_norm_pass2(c, acc, inv_s_t, g_ref, g_off)

    def _run_qgkv_and_ar_pair(
        c_mxu: _Stage4LCohort,
        c_ar: _Stage4LCohort,
        w_qgkv_r: Any,
        w_l_loc: Any,
        s_idx: Any,
        q_blk: int,
        q_off: Any | None,
        vec_attn: Any,
        *,
        m_always_lo: int,
        m_max_lo: int,
        m_always_hi: int | None = None,
        m_max_hi: int | None = None,
        use_hi: Any | None = None,
        static_s: int | None = None,
    ) -> None:
        """Lock-step `QGKV(A)` (`256 + 4x384 + 256`) || `AR(B)` (softmax + mix + norm hidden!)."""
        c_mxu.big_t[0:256, :] = lax.dot_general(
            w_qgkv_r[w_l_loc, 0:256, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        if static_s is not None:
            inv_s_t = _ar_softmax_static(c_ar, static_s)
        else:
            pad_max = m_max_hi if m_max_hi is not None else m_max_lo
            inv_s_t = _ar_softmax_dyn(
                c_ar, s_idx, q_blk, q_off, m_always=m_always_lo, m_max=pad_max
            )

        def _exec_qgkv_mix(m_always: int, m_max: int) -> tuple[jax.Array, ...]:
            plan = _build_flat_src_plan(
                c_ar,
                m_always=m_always,
                m_max=m_max,
                s_idx=None if static_s is not None else s_idx,
            )
            acc0 = tuple(jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c))

            def _body_4(ci: Any, acc: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                r0 = 256 + ci * 384
                c_mxu.big_t[pl.ds(r0, 384), :] = lax.dot_general(
                    w_qgkv_r[w_l_loc, pl.ds(r0, 384), :],
                    c_mxu.ln_t[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                return _ar_mix_quarter(c_ar, ci, acc, plan, dynamic_c=True)

            return lax.fori_loop(0, 4, _body_4, acc0)

        if use_hi is not None and m_always_hi is not None and m_max_hi is not None:
            acc = lax.cond(
                use_hi,
                lambda: _exec_qgkv_mix(m_always_hi, m_max_hi),
                lambda: _exec_qgkv_mix(m_always_lo, m_max_lo),
            )
        else:
            acc = _exec_qgkv_mix(m_always_lo, m_max_lo)

        c_mxu.big_t[1792:2048, :] = lax.dot_general(
            w_qgkv_r[w_l_loc, 1792:2048, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        _ar_norm_pass2(c_ar, acc, inv_s_t, vec_attn, _OFF_G_PA)

    def _run_ff0_and_ar_pair(
        c_mxu: _Stage4LCohort,
        c_ar: _Stage4LCohort,
        w_ff0_r: Any,
        l_loc: Any,
        s_idx: Any,
        q_blk: int,
        q_off: Any,
        vec_ff: Any,
        *,
        m_always_lo: int,
        m_max_lo: int,
        m_always_hi: int,
        m_max_hi: int,
        use_hi: Any,
    ) -> None:
        """Lock-step 256-aligned `FF0(A)` (`256 + 4x256 + 128`) || `AR(B)` (100% hidden!)."""
        c_mxu.big_t[0:256, :] = lax.dot_general(
            w_ff0_r[l_loc, 0:256, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        inv_s_t = _ar_softmax_dyn(c_ar, s_idx, q_blk, q_off, m_always=m_always_lo, m_max=m_max_hi)

        def _exec_ff0_mix(m_always: int, m_max: int) -> tuple[jax.Array, ...]:
            plan = _build_flat_src_plan(c_ar, m_always=m_always, m_max=m_max, s_idx=s_idx)
            acc0 = tuple(jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c))

            def _body_4(ci: Any, acc: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                f0 = 256 + ci * 256
                c_mxu.big_t[pl.ds(f0, 256), :] = lax.dot_general(
                    w_ff0_r[l_loc, pl.ds(f0, 256), :],
                    c_mxu.ln_t[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                ).astype(jnp.bfloat16)
                return _ar_mix_quarter(c_ar, ci, acc, plan, dynamic_c=True)

            return lax.fori_loop(0, 4, _body_4, acc0)

        acc = lax.cond(
            use_hi,
            lambda: _exec_ff0_mix(m_always_hi, m_max_hi),
            lambda: _exec_ff0_mix(m_always_lo, m_max_lo),
        )
        c_mxu.big_t[1280:F, :] = lax.dot_general(
            w_ff0_r[l_loc, 1280:F, :],
            c_mxu.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        _ar_norm_pass2(c_ar, acc, inv_s_t, vec_ff, _FF_OFF_G_PF)

    return {
        "_ar_norm_pass2": _ar_norm_pass2,
        "_run_ar_static": _run_ar_static,
        "_run_ar_dyn_a": _run_ar_dyn_a,
        "_run_qgkv_and_ar_pair": _run_qgkv_and_ar_pair,
        "_run_ff0_and_ar_pair": _run_ff0_and_ar_pair,
    }


def _make_stage4l_core_helpers(
    *,
    sb_c: int,
    n_pairs_sb: int,
    n_slots: int,
    W: int,
    F: int,
    eps: float,
    inv_hd: float,
    scale_log2: float,
) -> dict[str, Any]:
    def _bias_gelu_all(c: _Stage4LCohort, vec_ff: Any) -> None:
        """Flat zero-loop 64-row exact-`erff` GELU (`<= 24` peak VREGs, 0 spills, 2x smaller MLIR)."""
        for f0 in range(0, F, 64):
            for sb in range(sb_c):
                s0 = sb * 128
                x = (
                    c.big_t[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    + vec_ff[_FF_OFF_FF0_B + f0 : _FF_OFF_FF0_B + f0 + 64, :]
                )
                c.big_t[f0 : f0 + 64, s0 : s0 + 128] = _gelu_exact_vpu(x).astype(jnp.bfloat16)

    def _attn_qkv_prep_batch(c: _Stage4LCohort, vec_attn: Any, c_base: int) -> None:
        """Flat zero-loop QK-RMSNorm + V-pack for 4 heads (`c_base` = 0 or 256)."""
        for slot_p in range(2):
            c0 = c_base + slot_p * 128
            sb_base = slot_p * n_pairs_sb
            for hi in (0, 1):
                r0 = hi * 64
                gq = vec_attn[_OFF_G_Q + c0 + r0 : _OFF_G_Q + c0 + r0 + 64, :]
                for pi in range(n_pairs_sb):
                    idx = sb_base + pi
                    s0 = pi * 256
                    for sb_off in (0, 128):
                        s_abs = s0 + sb_off
                        qh = c.big_t[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(
                            jnp.float32
                        )
                        rq = lax.rsqrt(
                            jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * jnp.float32(inv_hd)
                            + jnp.float32(eps)
                        )
                        c.q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                            qh * rq * gq
                        ).astype(jnp.bfloat16)

            for hi, k_col in ((0, 0), (1, 128)):
                r0 = hi * 64
                gk = vec_attn[_OFF_G_K + c0 + r0 : _OFF_G_K + c0 + r0 + 64, :]
                for pi in range(n_pairs_sb):
                    idx = sb_base + pi
                    s0 = pi * 256
                    for sb_off in (0, 128):
                        s_abs = s0 + sb_off
                        kh = c.big_t[
                            2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128
                        ].astype(jnp.float32)
                        rk = lax.rsqrt(
                            jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * jnp.float32(inv_hd)
                            + jnp.float32(eps)
                        )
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

    def _attn_qkt_slots(c: _Stage4LCohort) -> None:
        for idx in range(n_slots):
            c.s_buf[idx, :, :] = lax.dot_general(
                c.k_mat[idx, :, :],
                c.q_mat[idx, :, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _attn_soft_slots(c: _Stage4LCohort, mask_r: Any) -> None:
        """Zero-spill 2-half `(64, 128)` softmax (`<= 22` peak VREGs, 0 hoisted `m128`, 0 reloads)."""
        s_l2 = jnp.float32(scale_log2)
        for idx in range(n_slots):
            for sb_off, h_off in ((0, 0), (0, 128), (128, 0), (128, 128)):
                st0 = (
                    c.s_buf[idx, h_off : h_off + 64, sb_off : sb_off + 128] * s_l2 + mask_r[0:64, :]
                )
                mx0 = jnp.max(st0, axis=0, keepdims=True)
                st1 = (
                    c.s_buf[idx, h_off + 64 : h_off + 128, sb_off : sb_off + 128] * s_l2
                    + mask_r[64:128, :]
                )
                mx = jnp.maximum(mx0, jnp.max(st1, axis=0, keepdims=True))
                e0 = jnp.exp2(st0 - mx)
                sm0 = jnp.sum(e0, axis=0, keepdims=True)
                e1 = jnp.exp2(st1 - mx)
                inv_s = lax.reciprocal(sm0 + jnp.sum(e1, axis=0, keepdims=True))
                p0 = (e0 * inv_s).astype(jnp.bfloat16)
                p1 = (e1 * inv_s).astype(jnp.bfloat16)
                c.pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = jnp.concatenate(
                    [p0, p1], axis=0
                )

    def _attn_pv_slots(c: _Stage4LCohort) -> None:
        for idx in range(n_slots):
            c.s_buf[idx, :, :] = lax.dot_general(
                c.v_mat[idx, :, :],
                c.pT_buf[idx, :, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _attn_gate_batch(c: _Stage4LCohort, c_base: int) -> None:
        for slot_p in range(2):
            c0 = c_base + slot_p * 128
            sb_base = slot_p * n_pairs_sb
            for pi in range(n_pairs_sb):
                idx = sb_base + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    o0 = c.s_buf[idx, sb_off : sb_off + 64, sb_off : sb_off + 128]
                    g0 = c.big_t[W + c0 : W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    c.ln_t[c0 : c0 + 64, s_abs : s_abs + 128] = (
                        o0 * _fast_sigmoid_tanh(g0)
                    ).astype(jnp.bfloat16)
                    o1 = c.s_buf[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                    g1 = c.big_t[W + c0 + 64 : W + c0 + 128, s_abs : s_abs + 128].astype(
                        jnp.float32
                    )
                    c.ln_t[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = (
                        o1 * _fast_sigmoid_tanh(g1)
                    ).astype(jnp.bfloat16)

    def _mxu_qgkv(c: _Stage4LCohort, w_qgkv_r: Any, l_loc: Any) -> None:
        c.big_t[:, :] = lax.dot_general(
            w_qgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _Stage4LCohort, w_o_r: Any, l_loc: Any) -> None:
        c.xin_t[:, :] = lax.dot_general(
            w_o_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_ff0(c: _Stage4LCohort, w_ff0_r: Any, l_loc: Any) -> None:
        c.big_t[0:F, :] = lax.dot_general(
            w_ff0_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_ff2(c: _Stage4LCohort, w_ff2_r: Any, l_loc: Any) -> None:
        c.xin_t[:, :] = lax.dot_general(
            w_ff2_r[l_loc, :, :],
            c.big_t[0:F, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    return {
        "_bias_gelu_all": _bias_gelu_all,
        "_attn_qkv_prep_batch": _attn_qkv_prep_batch,
        "_attn_qkt_slots": _attn_qkt_slots,
        "_attn_soft_slots": _attn_soft_slots,
        "_attn_pv_slots": _attn_pv_slots,
        "_attn_gate_batch": _attn_gate_batch,
        "_mxu_qgkv": _mxu_qgkv,
        "_mxu_wo": _mxu_wo,
        "_mxu_ff0": _mxu_ff0,
        "_mxu_ff2": _mxu_ff2,
    }
