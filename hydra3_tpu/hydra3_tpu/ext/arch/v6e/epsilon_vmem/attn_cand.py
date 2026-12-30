"""Candidate cross-attention Pallas kernels and public dispatch."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    _LOG2E,
    EPS_ATTN_DIM,
    EPS_CAND_CODES,
    EPS_FIXED,
    EPS_HEAD_DIM,
    EPS_HEADS,
    _align_up,
    _choose_bt,
    _pack_8_rows,
    _vperm_axis1,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.pack_weights import (
    _pack_qkv_heads,
    _unpack_out_heads,
)
from hydra3_tpu.kernels import make_tpu_compiler_params, pl, pltpu


def _cand_pack_params(t_max: int) -> tuple[int, int, int, int, int, int]:
    """Return `(t_slot, g_pack, h_grp, n_hgrp, m_grp, k_grp)` for `t_max <= 128`."""
    if t_max <= 32:
        # 8 games x 32 cands = 256 cols; 2 heads x 8 games x 16 dims = 256 K.
        return 32, 8, 2, 4, 80, 256
    if t_max <= 64:
        # 4 games x 64 cands = 256 cols; 4 heads x 4 games x 16 dims = 256 K.
        return 64, 4, 4, 2, 160, 256
    # 2 games x 128 cands = 256 cols; 4 heads x 2 games x 16 dims = 128 K.
    return 128, 2, 4, 2, 160, 128


def _eps_cand_cross_attn_le128_pallas(
    q_flat: jax.Array,
    k_fixed: jax.Array,
    v_fixed: jax.Array,
    safe_tc: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    *,
    code_splits: int = 2,
    attn_prec: lax.Precision = lax.Precision.HIGH,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """256-cand super-tile Dual-MXU + `(8, 128)` `vperm` `CandCrossAttn` for `t_max <= 128`."""
    _ = code_splits
    bsz, t_max, _ = q_flat.shape
    t_slot, g_pack, h_grp, n_hgrp, m_grp, k_grp = _cand_pack_params(t_max)

    b_pad = _align_up(bsz, g_pack)
    n_super = b_pad // g_pack
    if bt is not None:
        if bt <= 0 or bsz % bt != 0:
            raise ValueError(f"eps_cand_cross_attn_pallas: B={bsz} not divisible by bt={bt}")
        eff_st = _choose_bt(n_super, max(1, bt // g_pack))
    else:
        eff_st = _choose_bt(n_super, 4)
    n_tiles = n_super // eff_st

    def _pad_b(x: jax.Array) -> jax.Array:
        if b_pad == bsz:
            return x
        return jnp.pad(x, ((0, b_pad - bsz),) + ((0, 0),) * (x.ndim - 1))

    # Pack Q [B_pad, T, 128] -> [n_super, 8, 16, 256] (g_pack games x t_slot cols).
    q_h = _pack_qkv_heads(_pad_b(q_flat), t_slot, scale=0.25)  # [b_pad, 8, 16, t_slot]
    q_st = jnp.transpose(
        q_h.reshape(n_super, g_pack, EPS_HEADS, EPS_HEAD_DIM, t_slot), (0, 2, 3, 1, 4)
    ).reshape(n_super, EPS_HEADS, EPS_HEAD_DIM, 256)

    # Pack KF/VF [B_pad, 39, 8, 16] -> compact [n_super, n_hgrp, 40, k_grp] (0 wasted HBM!).
    def _pack_kv_fixed(x: jax.Array) -> jax.Array:
        xp = jnp.pad(_pad_b(x).astype(jnp.float32), ((0, 0), (0, 1), (0, 0), (0, 0)))
        # [n_super, g_pack, 40, n_hgrp, h_grp, 16] -> [n_super, n_hgrp, 40, h_grp, g_pack, 16]
        xr = xp.reshape(n_super, g_pack, 40, n_hgrp, h_grp, EPS_HEAD_DIM)
        return jnp.transpose(xr, (0, 3, 2, 4, 1, 5)).reshape(n_super, n_hgrp, 40, k_grp)

    kf_st = _pack_kv_fixed(k_fixed)
    vf_st = _pack_kv_fixed(v_fixed)

    # Pack TC [B_pad, T, 39] -> [n_super, 40, 256] int32 (key on axis 1, cand on axis 2).
    tc_p = jnp.pad(
        _pad_b(safe_tc).astype(jnp.int32),
        ((0, 0), (0, t_slot - t_max), (0, 1)),
        constant_values=jnp.int32(0),
    )  # [b_pad, t_slot, 40]
    tc_st = jnp.transpose(tc_p.reshape(n_super, 256, 40), (0, 2, 1))

    # Pinned VMEM weights:
    #   ck_pair [4, 32, 256] block-diagonal [ck_h0 (16x128), 0; 0, ck_h1 (16x128)]
    #   cv_d    [16, 8, 128] ([d, h, code]) for 1-instruction (8, 128) _vperm_axis1!
    ck_3d = cand_code_k.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    cv_3d = cand_code_v.astype(jnp.float32).reshape(EPS_CAND_CODES, EPS_HEADS, EPS_HEAD_DIM)
    ck_pad = jnp.pad(jnp.transpose(ck_3d, (1, 2, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES)))
    ck_pair = jnp.zeros((4, 32, 256), dtype=jnp.float32)
    for p in range(4):
        ck_pair = ck_pair.at[p, 0:16, 0:128].set(ck_pad[2 * p])
        ck_pair = ck_pair.at[p, 16:32, 128:256].set(ck_pad[2 * p + 1])
    cv_d = jnp.pad(
        jnp.transpose(cv_3d, (2, 1, 0)), ((0, 0), (0, 0), (0, 128 - EPS_CAND_CODES))
    )  # [16, 8, 128]

    def _kernel(
        q_ref,
        kf_ref,
        vf_ref,
        tc_ref,
        ck_ref,
        cv_ref,
        out_ref,
        tc_pad_buf,
        tc_t0_buf,
        tc_t1_buf,
        q_ck_a,
        q_ck_b,
        tmp128_buf,
        qk_code_buf,
        kf_bd_a,
        q_bd_a,
        qk_fix_a,
        o_grp_a,
        kf_bd_b,
        q_bd_b,
        qk_fix_b,
        o_grp_b,
        w_h_buf,
        vfix_buf,
        w_s_buf,
        vcode_d_buf,
    ) -> None:
        log2e = jnp.float32(_LOG2E)
        neg_inf = jnp.float32(-1.0e30)
        use_exact = attn_prec == lax.Precision.HIGHEST
        row_valid39 = lax.broadcasted_iota(jnp.int32, (40, 128), 0) < jnp.int32(EPS_FIXED)
        iota_c40 = lax.broadcasted_iota(jnp.int32, (40, 128), 1)
        iota_c16 = lax.broadcasted_iota(jnp.int32, (16, 128), 1)
        z_40_128 = jnp.zeros((40, 128), dtype=jnp.float32)

        # Pre-zero static padding bands ONCE per program.
        tc_pad_buf[40:128, :] = jnp.zeros((88, 128), dtype=jnp.int32)
        for kbd, qbd in ((kf_bd_a, q_bd_a), (kf_bd_b, q_bd_b)):
            if g_pack == 8:
                kbd[0:40, 128:256] = z_40_128
                kbd[40:80, 0:128] = z_40_128
            elif g_pack == 4:
                kbd[0:40, 128:256] = z_40_128
                kbd[40:80, 128:256] = z_40_128
                kbd[80:120, 0:128] = z_40_128
                kbd[120:160, 0:128] = z_40_128
            for r0 in range(0, k_grp, 32):
                qbd[r0 : r0 + 32, 0:128] = jnp.zeros((32, 128), dtype=jnp.float32)
                qbd[r0 : r0 + 32, 128:256] = jnp.zeros((32, 128), dtype=jnp.float32)

        def _fill_kv_bd(dst: Any, src_ref: Any, s: Any, hg: int) -> None:
            if g_pack == 8:
                dst[0:40, 0:128] = src_ref[s, hg, :, 0:128]
                dst[40:80, 128:256] = src_ref[s, hg, :, 128:256]
            elif g_pack == 4:
                sl = src_ref[s, hg, :, 0:128]
                sr = src_ref[s, hg, :, 128:256]
                dst[0:40, 0:128] = jnp.where(iota_c40 < jnp.int32(64), sl, jnp.float32(0.0))
                dst[40:80, 0:128] = jnp.where(iota_c40 >= jnp.int32(64), sl, jnp.float32(0.0))
                dst[80:120, 128:256] = jnp.where(iota_c40 < jnp.int32(64), sr, jnp.float32(0.0))
                dst[120:160, 128:256] = jnp.where(iota_c40 >= jnp.int32(64), sr, jnp.float32(0.0))
            else:
                s0 = src_ref[s, hg, :, :]
                dst[0:40, :] = jnp.where(iota_c40 < jnp.int32(32), s0, jnp.float32(0.0))
                dst[40:80, :] = jnp.where(
                    (iota_c40 >= jnp.int32(32)) & (iota_c40 < jnp.int32(64)),
                    s0,
                    jnp.float32(0.0),
                )
                dst[80:120, :] = jnp.where(
                    (iota_c40 >= jnp.int32(64)) & (iota_c40 < jnp.int32(96)),
                    s0,
                    jnp.float32(0.0),
                )
                dst[120:160, :] = jnp.where(iota_c40 >= jnp.int32(96), s0, jnp.float32(0.0))

        def _fill_q_bd(dst: Any, s: Any, hg: int) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                ql = q_ref[s, h, :, 0:128]
                qr = q_ref[s, h, :, 128:256]
                if g_pack == 8:
                    rb = hi * 128
                    for gi in range(4):
                        lo = gi * 32
                        hi_c = lo + 32
                        m = (iota_c16 >= jnp.int32(lo)) & (iota_c16 < jnp.int32(hi_c))
                        dst[rb + gi * 16 : rb + (gi + 1) * 16, 0:128] = jnp.where(
                            m, ql, jnp.float32(0.0)
                        )
                        dst[rb + (4 + gi) * 16 : rb + (5 + gi) * 16, 128:256] = jnp.where(
                            m, qr, jnp.float32(0.0)
                        )
                elif g_pack == 4:
                    rb = hi * 64
                    dst[rb : rb + 16, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    dst[rb + 16 : rb + 32, 0:128] = jnp.where(
                        iota_c16 >= jnp.int32(64), ql, jnp.float32(0.0)
                    )
                    dst[rb + 32 : rb + 48, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64), qr, jnp.float32(0.0)
                    )
                    dst[rb + 48 : rb + 64, 128:256] = jnp.where(
                        iota_c16 >= jnp.int32(64), qr, jnp.float32(0.0)
                    )
                else:
                    rb = hi * 32
                    dst[rb : rb + 16, 0:128] = ql
                    dst[rb + 16 : rb + 32, 128:256] = qr

        def _extract_vfix(ob: Any, hg: int) -> None:
            for hi in range(h_grp):
                h = hg * h_grp + hi
                if g_pack == 8:
                    rb = hi * 128
                    l01 = jnp.where(
                        iota_c16 < jnp.int32(32),
                        ob[rb : rb + 16, 0:128],
                        ob[rb + 16 : rb + 32, 0:128],
                    )
                    l23 = jnp.where(
                        iota_c16 < jnp.int32(96),
                        ob[rb + 32 : rb + 48, 0:128],
                        ob[rb + 48 : rb + 64, 0:128],
                    )
                    vfix_buf[h, :, 0:128] = jnp.where(iota_c16 < jnp.int32(64), l01, l23)
                    r01 = jnp.where(
                        iota_c16 < jnp.int32(32),
                        ob[rb + 64 : rb + 80, 128:256],
                        ob[rb + 80 : rb + 96, 128:256],
                    )
                    r23 = jnp.where(
                        iota_c16 < jnp.int32(96),
                        ob[rb + 96 : rb + 112, 128:256],
                        ob[rb + 112 : rb + 128, 128:256],
                    )
                    vfix_buf[h, :, 128:256] = jnp.where(iota_c16 < jnp.int32(64), r01, r23)
                elif g_pack == 4:
                    rb = hi * 64
                    vfix_buf[h, :, 0:128] = jnp.where(
                        iota_c16 < jnp.int32(64),
                        ob[rb : rb + 16, 0:128],
                        ob[rb + 16 : rb + 32, 0:128],
                    )
                    vfix_buf[h, :, 128:256] = jnp.where(
                        iota_c16 < jnp.int32(64),
                        ob[rb + 32 : rb + 48, 128:256],
                        ob[rb + 48 : rb + 64, 128:256],
                    )
                else:
                    rb = hi * 32
                    vfix_buf[h, :, 0:128] = ob[rb : rb + 16, 0:128]
                    vfix_buf[h, :, 128:256] = ob[rb + 16 : rb + 32, 128:256]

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
                    w = (e / sm) if use_exact else (e * lax.reciprocal(sm))
                    w_h_buf[hg, r0:r1, c0:c1] = w

        def _super_body(s: Any, _: Any) -> None:
            # 1. Transpose tc [40, 256] -> two [128_cand, 128_key] tiles ONCE across all 8 heads.
            tc_pad_buf[0:40, :] = tc_ref[s, 0:40, 0:128]
            tc_t0_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)
            tc_pad_buf[0:40, :] = tc_ref[s, 0:40, 128:256]
            tc_t1_buf[...] = jnp.swapaxes(tc_pad_buf[...], 0, 1)

            # 2. Dual-MXU q_ck [256, 32] @ [32, 256] + hardware vperm qk_code -> qk_code_buf.
            for pa, pb in ((0, 1), (2, 3)):
                qa = jnp.concatenate([q_ref[s, 2 * pa, :, :], q_ref[s, 2 * pa + 1, :, :]], axis=0)
                qb = jnp.concatenate([q_ref[s, 2 * pb, :, :], q_ref[s, 2 * pb + 1, :, :]], axis=0)
                q_ck_a[...] = lax.dot_general(
                    qa,
                    ck_ref[pa, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                q_ck_b[...] = lax.dot_general(
                    qb,
                    ck_ref[pb, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _gather_qk_code_pair(q_ck_a, 2 * pa, 2 * pa + 1)
                _gather_qk_code_pair(q_ck_b, 2 * pb, 2 * pb + 1)

            # 3. Dual-MXU paired qk_fix + zero-XLU axis=0 softmax + Dual-MXU paired v_fix.
            for hga in range(0, n_hgrp, 2):
                hgb = hga + 1
                _fill_kv_bd(kf_bd_a, kf_ref, s, hga)
                _fill_q_bd(q_bd_a, s, hga)
                _fill_kv_bd(kf_bd_b, kf_ref, s, hgb)
                _fill_q_bd(q_bd_b, s, hgb)
                qk_fix_a[...] = lax.dot_general(
                    kf_bd_a[...],
                    q_bd_a[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                qk_fix_b[...] = lax.dot_general(
                    kf_bd_b[...],
                    q_bd_b[...],
                    (((1,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _softmax_hgrp(qk_fix_a, hga)
                _softmax_hgrp(qk_fix_b, hgb)

                _fill_kv_bd(kf_bd_a, vf_ref, s, hga)
                _fill_kv_bd(kf_bd_b, vf_ref, s, hgb)
                o_grp_a[...] = lax.dot_general(
                    kf_bd_a[...],
                    w_h_buf[hga, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                o_grp_b[...] = lax.dot_general(
                    kf_bd_b[...],
                    w_h_buf[hgb, :, :],
                    (((0,), (0,)), ((), ())),
                    precision=attn_prec,
                    preferred_element_type=jnp.float32,
                )
                _extract_vfix(o_grp_a, hga)
                _extract_vfix(o_grp_b, hgb)

            # 4. Exact FP32 (8, 128) lane-parallel vperm v_code + v_fix -> out_ref.
            for c0 in (0, 128):
                c1 = c0 + 128
                # Repack w_h_buf [n_hgrp, h_grp*40, 256] -> w_s_buf [40, 8, 128].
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
                        w_s_buf[s0 + k_i, :, :] = _pack_8_rows(
                            w8_heads[0][k_i : k_i + 1, :],
                            w8_heads[1][k_i : k_i + 1, :],
                            w8_heads[2][k_i : k_i + 1, :],
                            w8_heads[3][k_i : k_i + 1, :],
                            w8_heads[4][k_i : k_i + 1, :],
                            w8_heads[5][k_i : k_i + 1, :],
                            w8_heads[6][k_i : k_i + 1, :],
                            w8_heads[7][k_i : k_i + 1, :],
                        )

                z8 = jnp.zeros((EPS_HEADS, 128), dtype=jnp.float32)
                init_acc = tuple(z8 for _ in range(EPS_HEAD_DIM))

                def _make_s8_body(col0: int, col1: int):
                    def _s8_body(blk_i: Any, acc: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
                        s0 = blk_i * 8
                        tc_8 = tc_ref[s, pl.ds(s0, 8), col0:col1]  # [8, 128] i32
                        cur = list(acc)
                        for k_i in range(8):
                            w_s = w_s_buf[s0 + k_i, :, :]  # [8, 128]
                            tc_s = jnp.broadcast_to(tc_8[k_i : k_i + 1, :], (EPS_HEADS, 128))
                            for d in range(EPS_HEAD_DIM):
                                cur[d] = cur[d] + w_s * _vperm_axis1(cv_ref[d, :, :], tc_s)
                        return tuple(cur)

                    return _s8_body

                acc_main = lax.fori_loop(0, 4, _make_s8_body(c0, c1), init_acc)
                cur_tail = list(acc_main)
                tc_tail = tc_ref[s, 32:40, c0:c1]
                for k_i in range(7):
                    w_s = w_s_buf[32 + k_i, :, :]
                    tc_s = jnp.broadcast_to(tc_tail[k_i : k_i + 1, :], (EPS_HEADS, 128))
                    for d in range(EPS_HEAD_DIM):
                        cur_tail[d] = cur_tail[d] + w_s * _vperm_axis1(cv_ref[d, :, :], tc_s)

                for d in range(EPS_HEAD_DIM):
                    vcode_d_buf[d, :, :] = cur_tail[d]

                # Repack vcode_d_buf [16, 8, 128] -> [8, 16, 128] in 8-VREG halves + add vfix_buf.
                vd_lo = [vcode_d_buf[d, :, :] for d in range(8)]
                for h in range(EPS_HEADS):
                    vc_lo = _pack_8_rows(
                        vd_lo[0][h : h + 1, :],
                        vd_lo[1][h : h + 1, :],
                        vd_lo[2][h : h + 1, :],
                        vd_lo[3][h : h + 1, :],
                        vd_lo[4][h : h + 1, :],
                        vd_lo[5][h : h + 1, :],
                        vd_lo[6][h : h + 1, :],
                        vd_lo[7][h : h + 1, :],
                    )
                    out_ref[s, h, 0:8, c0:c1] = vfix_buf[h, 0:8, c0:c1] + vc_lo
                vd_hi = [vcode_d_buf[8 + d, :, :] for d in range(8)]
                for h in range(EPS_HEADS):
                    vc_hi = _pack_8_rows(
                        vd_hi[0][h : h + 1, :],
                        vd_hi[1][h : h + 1, :],
                        vd_hi[2][h : h + 1, :],
                        vd_hi[3][h : h + 1, :],
                        vd_hi[4][h : h + 1, :],
                        vd_hi[5][h : h + 1, :],
                        vd_hi[6][h : h + 1, :],
                        vd_hi[7][h : h + 1, :],
                    )
                    out_ref[s, h, 8:16, c0:c1] = vfix_buf[h, 8:16, c0:c1] + vc_hi

        lax.fori_loop(0, eff_st, _super_body, None)

    scratch_shapes = (
        pltpu.VMEM((128, 128), jnp.int32),  # tc_pad_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t0_buf
        pltpu.VMEM((128, 128), jnp.int32),  # tc_t1_buf
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_a
        pltpu.VMEM((256, 256), jnp.float32),  # q_ck_b
        pltpu.VMEM((128, 128), jnp.float32),  # tmp128_buf
        pltpu.VMEM((EPS_HEADS, 40, 256), jnp.float32),  # qk_code_buf
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_a (reused for vf_bd_a)
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_a
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_a
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_a
        pltpu.VMEM((m_grp, k_grp), jnp.float32),  # kf_bd_b (reused for vf_bd_b)
        pltpu.VMEM((k_grp, 256), jnp.float32),  # q_bd_b
        pltpu.VMEM((m_grp, 256), jnp.float32),  # qk_fix_b
        pltpu.VMEM((k_grp, 256), jnp.float32),  # o_grp_b
        pltpu.VMEM((n_hgrp, m_grp, 256), jnp.float32),  # w_h_buf
        pltpu.VMEM((EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),  # vfix_buf
        pltpu.VMEM((40, EPS_HEADS, 128), jnp.float32),  # w_s_buf
        pltpu.VMEM((EPS_HEAD_DIM, EPS_HEADS, 128), jnp.float32),  # vcode_d_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    out_st = pl.pallas_call(
        _kernel,
        name=f"eps_cand_cross_attn_t{t_max}_gp{g_pack}_st{eff_st}",
        out_shape=jax.ShapeDtypeStruct((n_super, EPS_HEADS, EPS_HEAD_DIM, 256), jnp.float32),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((eff_st, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, n_hgrp, 40, k_grp), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, n_hgrp, 40, k_grp), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((eff_st, 40, 256), lambda i: (i, 0, 0)),
            pl.BlockSpec((4, 32, 256), lambda i: (0, 0, 0)),
            pl.BlockSpec((EPS_HEAD_DIM, EPS_HEADS, 128), lambda i: (0, 0, 0)),
        ],
        out_specs=pl.BlockSpec((eff_st, EPS_HEADS, EPS_HEAD_DIM, 256), lambda i: (i, 0, 0, 0)),
        scratch_shapes=scratch_shapes,
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=48,
            fuse_transposed_lhs=True,
            interpret=interpret,
        ),
        interpret=interpret_arg,
    )(q_st, kf_st, vf_st, tc_st, ck_pair, cv_d)

    out_g = jnp.transpose(
        out_st.reshape(n_super, EPS_HEADS, EPS_HEAD_DIM, g_pack, t_slot), (0, 3, 1, 2, 4)
    ).reshape(b_pad, EPS_HEADS, EPS_HEAD_DIM, t_slot)
    return _unpack_out_heads(out_g[:bsz], t_max)


def eps_cand_cross_attn_pallas(
    q_flat: jax.Array,
    k_fixed: jax.Array,
    v_fixed: jax.Array,
    safe_tc: jax.Array,
    cand_code_k: jax.Array,
    cand_code_v: jax.Array,
    *,
    code_splits: int = 2,
    attn_prec: lax.Precision = lax.Precision.HIGH,
    bt: int | None = None,
    interpret: bool = False,
) -> jax.Array:
    """VMEM-resident fused `CandCrossAttn` eliminating `[B*T, 39, 109]` HBM traffic.

    Uses 256-candidate super-tile Dual-MXU packing for `q_ck`, `qk_fix`, and `v_fix`, zero-XLU
    `axis=0` softmax over `[40, 128]` tiles, and exact FP32 `(8, 128)` lane-parallel
    `tpu.dynamic_gather` (`_vperm_axis1`) for `v_code` (zero `TC8`, zero `bf16_split`, zero `wtc`).
    """
    bsz, t_max, _ = q_flat.shape
    if t_max <= 128:
        return _eps_cand_cross_attn_le128_pallas(
            q_flat,
            k_fixed,
            v_fixed,
            safe_tc,
            cand_code_k,
            cand_code_v,
            code_splits=code_splits,
            attn_prec=attn_prec,
            bt=bt,
            interpret=interpret,
        )
    # General fallback for t_max > 128: tile T into 128-cand chunks along batch.
    t_pad = _align_up(t_max, 128)
    n_tc = t_pad // 128
    q_p = jnp.pad(q_flat, ((0, 0), (0, t_pad - t_max), (0, 0))).reshape(
        bsz * n_tc, 128, EPS_ATTN_DIM
    )
    tc_p = jnp.pad(safe_tc, ((0, 0), (0, t_pad - t_max), (0, 0))).reshape(
        bsz * n_tc, 128, EPS_FIXED
    )
    kf_r = jnp.repeat(k_fixed, n_tc, axis=0)
    vf_r = jnp.repeat(v_fixed, n_tc, axis=0)
    out_p = _eps_cand_cross_attn_le128_pallas(
        q_p,
        kf_r,
        vf_r,
        tc_p,
        cand_code_k,
        cand_code_v,
        code_splits=code_splits,
        attn_prec=attn_prec,
        bt=None,
        interpret=interpret,
    )
    return out_p.reshape(bsz, t_pad, EPS_ATTN_DIM)[:, :t_max, :]
