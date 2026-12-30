"""Extracted traced helpers for the fused candidate + DiscardValue Pallas kernel."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_HEADS,
    _pack_8_rows,
    _vperm_axis1,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _CAT_PAD_C,
    _COFF_DV_HID_B,
    _COFF_DV_OUT,
    _OH_FLDS_C,
    _OH_STR_C,
    _fill_onehot_128,
    _gemm_lhs_t_pallas,
    _silu_f32,
    _sum8_32,
)


def make_cdv_helpers(
    b_val_out_ref,
    ccat_ref,
    ccont_ref,
    ck_ref,
    col1,
    col32,
    cv_ref,
    dv_ex_ref,
    g_pack,
    gemm_prec,
    h_grp,
    head_prec,
    iota_c16,
    iota_c40,
    k_c,
    kf_bd_a,
    kf_bd_b,
    kv_ref,
    log2e,
    neg_inf,
    o_grp_a,
    o_grp_b,
    q_bd_a,
    q_bd_b,
    qk_code_buf,
    qk_fix_a,
    qk_fix_b,
    row_valid39,
    sh_l64_40,
    sh_r64_40,
    tc_max_i,
    tc_pad_buf,
    tc_ref,
    tc_t0_buf,
    tc_t1_buf,
    tmp128_buf,
    tp_ref,
    use_bf16,
    use_exact,
    vec_ref,
    w_c_ref,
    w_h_buf,
    w_s_buf,
    x_c_buf,
    z_40_128,
) -> tuple[Any, ...]:
    """Build the closure helpers traced by `eps_cand_dv_fused_pallas`."""

    def _cand_embed_mxu(st_slot: int, ch_dst: Any) -> None:
        sub8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
        for half in (0, 1):
            c0 = half * 128
            c1 = c0 + 128
            cat_h = ccat_ref[st_slot, :, c0:c1]
            _fill_onehot_128(cat_h, _OH_FLDS_C, _OH_STR_C, 255, x_c_buf, c0)
            f01 = jnp.where(
                sub8 == jnp.int32(0),
                jnp.broadcast_to(cat_h[4:5, :].astype(jnp.float32), (8, 128)),
                jnp.broadcast_to(cat_h[5:6, :].astype(jnp.float32), (8, 128)),
            )
            x_c_buf[_CAT_PAD_C : _CAT_PAD_C + 8, c0:c1] = jnp.where(
                sub8 < jnp.int32(2), f01, ccont_ref[st_slot, 0:8, c0:c1]
            )
            x_c_buf[_CAT_PAD_C + 8 : k_c, c0:c1] = ccont_ref[st_slot, 8:16, c0:c1]
        ch_dst[...] = _gemm_lhs_t_pallas(
            w_c_ref[...], x_c_buf[...], use_bf16=use_bf16, prec=gemm_prec
        )

    def _tile_sel_add(st_slot: int, ch_dst: Any) -> None:
        for half in (0, 1):
            c0 = half * 128
            c1 = c0 + 128
            cat_h = ccat_ref[st_slot, :, c0:c1]
            tid_1 = jnp.where(cat_h[3:4, :] > jnp.int32(0), cat_h[3:4, :], cat_h[1:2, :])
            v_tid = (tid_1 >= jnp.int32(1)) & (tid_1 <= jnp.int32(34))
            if g_pack == 4:
                base_1 = jnp.where(col1 < jnp.int32(64), jnp.int32(4), jnp.int32(68))
                tidx32 = jnp.broadcast_to(jnp.where(v_tid, tid_1 + base_1, jnp.int32(0)), (32, 128))
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    ch_dst[r0:r1, c0:c1] = ch_dst[r0:r1, c0:c1] + _vperm_axis1(
                        tp_ref[0, st_slot, r0:r1, c0:c1], tidx32
                    )
            elif g_pack == 2:
                tp_c0 = st_slot * 128
                tp_c1 = tp_c0 + 128
                base_i = jnp.int32(4 if half == 0 else 68)
                tidx32 = jnp.broadcast_to(jnp.where(v_tid, tid_1 + base_i, jnp.int32(0)), (32, 128))
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    ch_dst[r0:r1, c0:c1] = ch_dst[r0:r1, c0:c1] + _vperm_axis1(
                        tp_ref[0, 0, r0:r1, tp_c0:tp_c1], tidx32
                    )
            else:
                tp_blk = st_slot * 2 + half
                b_lo = jnp.where(col1 < jnp.int32(32), jnp.int32(4), jnp.int32(68))
                b_hi = jnp.where(col1 < jnp.int32(96), jnp.int32(4), jnp.int32(68))
                idx_lo32 = jnp.broadcast_to(jnp.where(v_tid, tid_1 + b_lo, jnp.int32(0)), (32, 128))
                idx_hi32 = jnp.broadcast_to(jnp.where(v_tid, tid_1 + b_hi, jnp.int32(0)), (32, 128))
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    v_lo = _vperm_axis1(tp_ref[0, tp_blk, r0:r1, 0:128], idx_lo32)
                    v_hi = _vperm_axis1(tp_ref[0, tp_blk, r0:r1, 128:256], idx_hi32)
                    ch_dst[r0:r1, c0:c1] = ch_dst[r0:r1, c0:c1] + jnp.where(
                        col32 < jnp.int32(64), v_lo, v_hi
                    )

    def _fill_kv_bd_from_4g(dst: Any, st_slot: int, is_v: bool, hg: int) -> None:
        r_kv = 128 if is_v else 0
        if g_pack == 2:
            c_kv = st_slot * 128
            t01 = jnp.swapaxes(kv_ref[0, 0, r_kv : r_kv + 128, c_kv : c_kv + 128], 0, 1)
            kg0 = t01[0:40, :]
            kg1 = t01[64:104, :]
            if hg == 0:
                g0_s = kg0
                g1_s = _vperm_axis1(kg1, sh_r64_40)
            else:
                g0_s = _vperm_axis1(kg0, sh_l64_40)
                g1_s = kg1
            kb = jnp.where(iota_c40 < jnp.int32(64), g0_s, g1_s)
            for hi in range(4):
                lo0 = hi * 16
                lo1 = 64 + lo0
                m = ((iota_c40 >= jnp.int32(lo0)) & (iota_c40 < jnp.int32(lo0 + 16))) | (
                    (iota_c40 >= jnp.int32(lo1)) & (iota_c40 < jnp.int32(lo1 + 16))
                )
                dst[hi * 40 : (hi + 1) * 40, :] = jnp.where(m, kb, z_40_128)
        elif g_pack == 4:
            for half_c in (0, 128):
                t_pair = jnp.swapaxes(
                    kv_ref[0, st_slot, r_kv : r_kv + 128, half_c : half_c + 128], 0, 1
                )
                kg0 = t_pair[0:40, :]
                kg1 = t_pair[64:104, :]
                if hg == 0:
                    g0_s = kg0
                    g1_s = _vperm_axis1(kg1, sh_r64_40)
                else:
                    g0_s = _vperm_axis1(kg0, sh_l64_40)
                    g1_s = kg1
                kb = jnp.where(iota_c40 < jnp.int32(64), g0_s, g1_s)
                for hi in range(4):
                    lo0 = hi * 16
                    lo1 = 64 + lo0
                    m = ((iota_c40 >= jnp.int32(lo0)) & (iota_c40 < jnp.int32(lo0 + 16))) | (
                        (iota_c40 >= jnp.int32(lo1)) & (iota_c40 < jnp.int32(lo1 + 16))
                    )
                    dst[hi * 40 : (hi + 1) * 40, half_c : half_c + 128] = jnp.where(m, kb, z_40_128)
        else:
            idx_hg = jnp.bitwise_and(iota_c40, jnp.int32(31)) + jnp.int32(hg * 32)
            mod32 = jnp.bitwise_and(iota_c40, jnp.int32(31))
            for blk_off, half_c in ((0, 0), (1, 128)):
                kv_b = st_slot * 2 + blk_off
                t01 = jnp.swapaxes(kv_ref[0, kv_b, r_kv : r_kv + 128, 0:128], 0, 1)
                t23 = jnp.swapaxes(kv_ref[0, kv_b, r_kv : r_kv + 128, 128:256], 0, 1)
                p0 = _vperm_axis1(t01[0:40, :], idx_hg)
                p1 = _vperm_axis1(t01[64:104, :], idx_hg)
                p2 = _vperm_axis1(t23[0:40, :], idx_hg)
                p3 = _vperm_axis1(t23[64:104, :], idx_hg)
                k4 = jnp.where(
                    iota_c40 < jnp.int32(64),
                    jnp.where(iota_c40 < jnp.int32(32), p0, p1),
                    jnp.where(iota_c40 < jnp.int32(96), p2, p3),
                )
                dst[0:40, half_c : half_c + 128] = jnp.where(mod32 < jnp.int32(16), k4, z_40_128)
                dst[40:80, half_c : half_c + 128] = jnp.where(mod32 >= jnp.int32(16), k4, z_40_128)

    def _fill_q_bd(dst: Any, q_buf: Any, hg: int) -> None:
        for hi in range(h_grp):
            h = hg * h_grp + hi
            ql = q_buf[h * 16 : (h + 1) * 16, 0:128]
            qr = q_buf[h * 16 : (h + 1) * 16, 128:256]
            if g_pack == 8:
                for gi in range(4):
                    lo = gi * 32
                    m = (iota_c16 >= jnp.int32(lo)) & (iota_c16 < jnp.int32(lo + 32))
                    r0 = gi * 32 + hi * 16
                    dst[r0 : r0 + 16, 0:128] = jnp.where(m, ql, jnp.float32(0.0))
                    dst[128 + r0 : 128 + r0 + 16, 128:256] = jnp.where(m, qr, jnp.float32(0.0))
            elif g_pack == 4:
                r0 = hi * 16
                dst[r0 : r0 + 16, 0:128] = jnp.where(iota_c16 < jnp.int32(64), ql, jnp.float32(0.0))
                dst[64 + r0 : 64 + r0 + 16, 0:128] = jnp.where(
                    iota_c16 >= jnp.int32(64), ql, jnp.float32(0.0)
                )
                dst[128 + r0 : 128 + r0 + 16, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64), qr, jnp.float32(0.0)
                )
                dst[192 + r0 : 192 + r0 + 16, 128:256] = jnp.where(
                    iota_c16 >= jnp.int32(64), qr, jnp.float32(0.0)
                )
            else:
                r0 = hi * 16
                dst[r0 : r0 + 16, 0:128] = ql
                dst[64 + r0 : 64 + r0 + 16, 128:256] = qr

    def _extract_vfix(ob: Any, hg: int, vfix_dst: Any) -> None:
        for hi in range(h_grp):
            h = hg * h_grp + hi
            if g_pack == 8:
                r0 = hi * 16
                l01 = jnp.where(
                    iota_c16 < jnp.int32(32),
                    ob[r0 : r0 + 16, 0:128],
                    ob[32 + r0 : 32 + r0 + 16, 0:128],
                )
                l23 = jnp.where(
                    iota_c16 < jnp.int32(96),
                    ob[64 + r0 : 64 + r0 + 16, 0:128],
                    ob[96 + r0 : 96 + r0 + 16, 0:128],
                )
                vfix_dst[h, :, 0:128] = jnp.where(iota_c16 < jnp.int32(64), l01, l23)
                r01 = jnp.where(
                    iota_c16 < jnp.int32(32),
                    ob[128 + r0 : 128 + r0 + 16, 128:256],
                    ob[160 + r0 : 160 + r0 + 16, 128:256],
                )
                r23 = jnp.where(
                    iota_c16 < jnp.int32(96),
                    ob[192 + r0 : 192 + r0 + 16, 128:256],
                    ob[224 + r0 : 224 + r0 + 16, 128:256],
                )
                vfix_dst[h, :, 128:256] = jnp.where(iota_c16 < jnp.int32(64), r01, r23)
            elif g_pack == 4:
                r0 = hi * 16
                vfix_dst[h, :, 0:128] = jnp.where(
                    iota_c16 < jnp.int32(64),
                    ob[r0 : r0 + 16, 0:128],
                    ob[64 + r0 : 64 + r0 + 16, 0:128],
                )
                vfix_dst[h, :, 128:256] = jnp.where(
                    iota_c16 < jnp.int32(64),
                    ob[128 + r0 : 128 + r0 + 16, 128:256],
                    ob[192 + r0 : 192 + r0 + 16, 128:256],
                )
            else:
                r0 = hi * 16
                vfix_dst[h, :, 0:128] = ob[r0 : r0 + 16, 0:128]
                vfix_dst[h, :, 128:256] = ob[64 + r0 : 64 + r0 + 16, 128:256]

    def _prep_tc(st_slot: int) -> None:
        tc_pad_buf[0:40, :] = jnp.clip(tc_ref[st_slot, 0:40, 0:128], jnp.int32(0), tc_max_i)
        tc_t0_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)
        tc_pad_buf[0:40, :] = jnp.clip(tc_ref[st_slot, 0:40, 128:256], jnp.int32(0), tc_max_i)
        tc_t1_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)

    def _q_ck_one(q_buf: Any, p_idx: int, qck_dst: Any) -> None:
        qck_dst[...] = lax.dot_general(
            q_buf[p_idx * 32 : (p_idx + 1) * 32, :],
            ck_ref[p_idx, :, :],
            (((0,), (0,)), ((), ())),
            precision=gemm_prec,
            preferred_element_type=jnp.float32,
        )

    def _gather_qk_code_pair(qck_buf: Any, h0: int, h1: int) -> None:
        for h_loc, c_code in ((h0, 0), (h1, 128)):
            for half, tc_t in ((0, tc_t0_buf), (1, tc_t1_buf)):
                r_cand = half * 128
                for strip in (0, 32, 64, 96):
                    qck_s = qck_buf[r_cand + strip : r_cand + strip + 32, c_code : c_code + 128]
                    tc_s = tc_t[strip : strip + 32, :]
                    tmp128_buf[strip : strip + 32, :] = _vperm_axis1(qck_s, tc_s)
                qk_code_buf[h_loc, 0:40, r_cand : r_cand + 128] = jnp.swapaxes(
                    tmp128_buf[...], 0, 1
                )[0:40, :]

    def _qk_fix_pair(st_slot: int, q_buf: Any, hga: int, hgb: int) -> None:
        _fill_kv_bd_from_4g(kf_bd_a, st_slot, False, hga)
        _fill_q_bd(q_bd_a, q_buf, hga)
        _fill_kv_bd_from_4g(kf_bd_b, st_slot, False, hgb)
        _fill_q_bd(q_bd_b, q_buf, hgb)
        qk_fix_a[...] = lax.dot_general(
            kf_bd_a[...],
            q_bd_a[...],
            (((1,), (0,)), ((), ())),
            precision=gemm_prec,
            preferred_element_type=jnp.float32,
        )
        qk_fix_b[...] = lax.dot_general(
            kf_bd_b[...],
            q_bd_b[...],
            (((1,), (0,)), ((), ())),
            precision=gemm_prec,
            preferred_element_type=jnp.float32,
        )

    def _softmax_hgrp(qk_fix_buf: Any, hg: int) -> None:
        for hi in range(h_grp):
            h = hg * h_grp + hi
            r0 = hi * 40
            r1 = r0 + 40
            for c0 in (0, 128):
                c1 = c0 + 128
                logits = jnp.where(
                    row_valid39,
                    qk_fix_buf[r0:r1, c0:c1] + qk_code_buf[h, 0:40, c0:c1],
                    neg_inf,
                )
                mx = jnp.max(logits, axis=0, keepdims=True)
                e_raw = jnp.exp(logits - mx) if use_exact else jnp.exp2((logits - mx) * log2e)
                e = jnp.where(row_valid39, e_raw, jnp.float32(0.0))
                sm = jnp.sum(e, axis=0, keepdims=True)
                w_h_buf[hg, r0:r1, c0:c1] = (e / sm) if use_exact else (e * lax.reciprocal(sm))

    def _v_fix_pair(st_slot: int, hga: int, hgb: int, vfix_dst: Any) -> None:
        _fill_kv_bd_from_4g(kf_bd_a, st_slot, True, hga)
        _fill_kv_bd_from_4g(kf_bd_b, st_slot, True, hgb)
        o_grp_a[...] = lax.dot_general(
            kf_bd_a[...],
            w_h_buf[hga, :, :],
            (((0,), (0,)), ((), ())),
            precision=gemm_prec,
            preferred_element_type=jnp.float32,
        )
        o_grp_b[...] = lax.dot_general(
            kf_bd_b[...],
            w_h_buf[hgb, :, :],
            (((0,), (0,)), ((), ())),
            precision=gemm_prec,
            preferred_element_type=jnp.float32,
        )
        _extract_vfix(o_grp_a, hga, vfix_dst)
        _extract_vfix(o_grp_b, hgb, vfix_dst)

    def _pack_ws_256() -> None:
        for c0 in (0, 128):
            c1 = c0 + 128
            for s0 in (0, 8, 16, 24, 32):
                w8_heads = [
                    w_h_buf[
                        h // h_grp,
                        (h % h_grp) * 40 + s0 : (h % h_grp) * 40 + s0 + 8,
                        c0:c1,
                    ]
                    for h in range(EPS_HEADS)
                ]
                lim_k = 7 if s0 == 32 else 8
                for k_i in range(lim_k):
                    w_s_buf[s0 + k_i, :, c0:c1] = _pack_8_rows(
                        w8_heads[0][k_i : k_i + 1, :],
                        w8_heads[1][k_i : k_i + 1, :],
                        w8_heads[2][k_i : k_i + 1, :],
                        w8_heads[3][k_i : k_i + 1, :],
                        w8_heads[4][k_i : k_i + 1, :],
                        w8_heads[5][k_i : k_i + 1, :],
                        w8_heads[6][k_i : k_i + 1, :],
                        w8_heads[7][k_i : k_i + 1, :],
                    )

    def _run_vcode_dhalf(
        st_slot: int,
        c0: int,
        d_base: int,
        vfix_src: Any,
        o_dst: Any,
    ) -> None:
        """Flat-BB 8-VREG-accumulator `v_code` for 8 dims (`d_base..d_base+7`, 0 `scf.for`)."""
        c1 = c0 + 128
        z8 = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
        cur = [z8, z8, z8, z8, z8, z8, z8, z8]
        for s0 in (0, 8, 16, 24, 32):
            tc_8 = jnp.clip(tc_ref[st_slot, s0 : s0 + 8, c0:c1], jnp.int32(0), tc_max_i)
            lim_k = 7 if s0 == 32 else 8
            for k_i in range(lim_k):
                w_s = w_s_buf[s0 + k_i, :, c0:c1]
                tc_s = jnp.broadcast_to(tc_8[k_i : k_i + 1, :], (EPS_HEADS, 128))
                for j in range(8):
                    cur[j] = cur[j] + w_s * _vperm_axis1(cv_ref[d_base + j, :, :], tc_s)
        for h in range(EPS_HEADS):
            vc_8 = _pack_8_rows(
                cur[0][h : h + 1, :],
                cur[1][h : h + 1, :],
                cur[2][h : h + 1, :],
                cur[3][h : h + 1, :],
                cur[4][h : h + 1, :],
                cur[5][h : h + 1, :],
                cur[6][h : h + 1, :],
                cur[7][h : h + 1, :],
            )
            o_dst[h * 16 + d_base : h * 16 + d_base + 8, c0:c1] = (
                vfix_src[h, d_base : d_base + 8, c0:c1] + vc_8
            )

    def _dv_epilogue_store(st_slot: int, dv_h_buf: Any) -> None:
        z1_f = jnp.zeros((1, 128), dtype=jnp.float32)
        dv_ex = dv_ex_ref[...]  # [8, 128]
        use_exact_dv = head_prec == lax.Precision.HIGHEST
        for c0 in (0, 128):
            c1 = c0 + 128
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for r0 in range(0, 256, 32):
                r1 = r0 + 32
                u = _silu_f32(
                    dv_h_buf[r0:r1, c0:c1] + vec_ref[_COFF_DV_HID_B + r0 : _COFF_DV_HID_B + r1, :],
                    use_exact=use_exact_dv,
                )
                acc8 = acc8 + _sum8_32(u * vec_ref[_COFF_DV_OUT + r0 : _COFF_DV_OUT + r1, :])
            bv = jnp.sum(acc8, axis=0, keepdims=True) + jnp.sum(
                ccont_ref[st_slot, 8:16, c0:c1] * dv_ex, axis=0, keepdims=True
            )
            b_val_out_ref[st_slot, 0:8, c0:c1] = _pack_8_rows(
                bv, z1_f, z1_f, z1_f, z1_f, z1_f, z1_f, z1_f
            )

    return (
        _cand_embed_mxu,
        _tile_sel_add,
        _fill_kv_bd_from_4g,
        _fill_q_bd,
        _extract_vfix,
        _prep_tc,
        _q_ck_one,
        _gather_qk_code_pair,
        _qk_fix_pair,
        _softmax_hgrp,
        _v_fix_pair,
        _pack_ws_256,
        _run_vcode_dhalf,
        _dv_epilogue_store,
    )
