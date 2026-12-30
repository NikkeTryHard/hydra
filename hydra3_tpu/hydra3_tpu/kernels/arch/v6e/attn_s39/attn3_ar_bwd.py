"""Mosaic backward kernel body for Wave-7 zero-XLU fused AttnRes attention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl, pltpu
from hydra3_tpu.kernels.arch.v6e.attn_s39.pack_utils import _LOG2E, _init_2sb_zero_blocks


def _make_attn3_bwd_kernel(
    *,
    M,
    v_ar,
    n_pairs_sb,
    W,
    inv_w,
    eps,
    n_pairs,
    inv64,
    scale_log2,
    add_skip,
    n_tiles,
    H,
):
    def _bwd_kernel(*refs):
        s_refs = refs[:M]
        dy_ref, lse_ref, qar_ref, gpa_ref, wqgkv_ref, gqt_ref, gkt_ref, bh_ref, wo_ref = refs[
            M : M + 9
        ]
        ds_refs = refs[M + 9 : 2 * M + 9]
        dqar_out, dgpa_out, dwqgkv_t_out, dgqt_out, dgkt_out, dssum_out, dwo_out = refs[
            2 * M + 9 : 2 * M + 16
        ]
        (
            dqar_acc,
            dgpa_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            xin_sub,
            ln_sub,
            dy_sub,
            qgkv_sub,
            ag_sub,
            dog_sub,
            dqgkv_sub,
            dln_sub,
            dxin_sub,
            q_mat,
            k_mat,
            v_mat,
            do_mat,
            s_buf,
            dv_buf,
            pTf_buf,
            pT_buf,
            qu_buf,
            ku_buf,
            r_buf,
            D_buf,
            meta_buf,
            dma_sem,
        ) = refs[2 * M + 16 : 2 * M + 46]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dqar_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dgpa_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dwqgkv_t_acc[...] = jnp.zeros((W, 4 * W), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((H, 128, 128), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)
            _init_2sb_zero_blocks(q_mat, k_mat, v_mat, do_mat)

        gpa = gpa_ref[...].astype(jnp.float32)
        qar = qar_ref[...].astype(jnp.float32)
        wqgkv = wqgkv_ref[...]
        wo = wo_ref[...]
        tok_ok_96 = jnp.broadcast_to(jnp.arange(v_ar, dtype=jnp.int32)[:, None], (v_ar, 128)) < 21

        # Python-unrolled loop over 2-SB (M=256) pairs
        for pair_sb in range(n_pairs_sb):
            s0 = pair_sb * 256
            sb_a = 2 * pair_sb
            sb_b = sb_a + 1

            # 1. Zero-Spill AttnRes + Pre-Attn RMSNorm (3x128 pre-sum!) + Fused 117/128 dy pad-mask!
            for r_off in range(0, 256, v_ar):
                r_abs = s0 + r_off
                need_pad_mask = (r_off % 128) == 96
                for c in range(0, W, 128):
                    dy_c = dy_ref[r_abs : r_abs + v_ar, c : c + 128]
                    if need_pad_mask:
                        dy_c = jnp.where(tok_ok_96, dy_c.astype(jnp.float32), 0.0).astype(
                            jnp.bfloat16
                        )
                    dy_sub[r_off : r_off + v_ar, c : c + 128] = dy_c

                if M == 1:
                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xc = s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                        xin_sub[r_off : r_off + v_ar, c : c + 128] = xc
                        sq_pa = sq_pa + xc * xc
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                    meta_buf[0, r_off : r_off + v_ar, :] = jnp.broadcast_to(rstd_pa, (v_ar, 128))
                else:
                    logits = []
                    for k in range(M):
                        sq_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        dot_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            xc = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            qc = qar[:, c : c + 128][None, :, :]
                            sq_128 = sq_128 + xc * xc
                            dot_128 = dot_128 + (xc.reshape(v_ar // 8, 8, 128) * qc).reshape(
                                v_ar, 128
                            )
                        rk = lax.rsqrt(jnp.sum(sq_128, axis=-1, keepdims=True) * inv_w + eps)
                        dk = jnp.sum(dot_128, axis=-1, keepdims=True)
                        lk = dk * rk
                        meta_buf[1 + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(rk, (v_ar, 128))
                        meta_buf[1 + M + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(
                            lk, (v_ar, 128)
                        )
                        logits.append(lk)
                    mx = logits[0]
                    for k in range(1, M):
                        mx = jnp.maximum(mx, logits[k])
                    exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
                    inv_s = lax.reciprocal(sum(exps))
                    alphas = []
                    for k in range(M):
                        ak = exps[k] * inv_s
                        meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(
                            ak, (v_ar, 128)
                        )
                        alphas.append(ak)

                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xin_c = alphas[0] * s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(
                            jnp.float32
                        )
                        for k in range(1, M):
                            xin_c = xin_c + alphas[k] * s_refs[k][
                                r_abs : r_abs + v_ar, c : c + 128
                            ].astype(jnp.float32)
                        xin_sub[r_off : r_off + v_ar, c : c + 128] = xin_c
                        sq_pa = sq_pa + xin_c * xin_c
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                    meta_buf[0, r_off : r_off + v_ar, :] = jnp.broadcast_to(rstd_pa, (v_ar, 128))

                for c in range(0, W, 128):
                    xc = xin_sub[r_off : r_off + v_ar, c : c + 128]
                    gc = gpa[:, c : c + 128][None, :, :]
                    ln_sub[r_off : r_off + v_ar, c : c + 128] = (
                        ((xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc)
                        .reshape(v_ar, 128)
                        .astype(jnp.bfloat16)
                    )

            # 2. Selective VMEM Remat of w_qgkv + do_gated at M=256
            ln_s = ln_sub[...]
            dy_s = dy_sub[...]
            qgkv_sub[...] = lax.dot_general(
                ln_s, wqgkv, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            dog_sub[...] = lax.dot_general(
                dy_s, wo, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            lse_a = lse_ref[sb_a, :, :]  # [H_pad, 128]
            lse_b = lse_ref[sb_b, :, :]  # [H_pad, 128]

            # 3. Zero-XLU Transposed 2-SB Dual-Head [256, 256] Attention Backward (ZERO XLU!)
            for p in range(n_pairs):
                h0 = 2 * p
                h1 = h0 + 1
                c0 = p * 128
                gq0 = gqt_ref[c0 : c0 + 64, :].astype(jnp.float32)
                gq1 = gqt_ref[c0 + 64 : c0 + 128, :].astype(jnp.float32)
                gk0 = gkt_ref[c0 : c0 + 64, :].astype(jnp.float32)
                gk1 = gkt_ref[c0 + 64 : c0 + 128, :].astype(jnp.float32)

                # Zero-XLU Q & K RMSNorm (save q_u/k_u/rq/rk to tiny VMEM scratch -> ZERO spills!)
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    q_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128], 0, 1)
                    q0 = q_t[0:64, :].astype(jnp.float32)
                    rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
                    qu0 = q0 * rq0
                    qu_buf[sb_off : sb_off + 64, :] = qu0
                    r_buf[(sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :] = jnp.broadcast_to(rq0, (8, 128))
                    q_mat[sb_off : sb_off + 64, sb_off : sb_off + 128] = (qu0 * gq0).astype(
                        jnp.bfloat16
                    )

                    q1 = q_t[64:128, :].astype(jnp.float32)
                    rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
                    qu1 = q1 * rq1
                    qu_buf[sb_off + 64 : sb_off + 128, :] = qu1
                    r_buf[(sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :] = jnp.broadcast_to(
                        rq1, (8, 128)
                    )
                    q_mat[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (qu1 * gq1).astype(
                        jnp.bfloat16
                    )

                for sb_i, sb_off in ((0, 0), (1, 128)):
                    k_t = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128], 0, 1
                    )
                    k0 = k_t[0:64, :].astype(jnp.float32)
                    rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
                    ku0 = k0 * rk0
                    ku_buf[sb_off : sb_off + 64, :] = ku0
                    r_buf[(4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :] = jnp.broadcast_to(
                        rk0, (8, 128)
                    )
                    k_mat[sb_off : sb_off + 64, 0:128] = (ku0 * gk0).astype(jnp.bfloat16)

                    k1 = k_t[64:128, :].astype(jnp.float32)
                    rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
                    ku1 = k1 * rk1
                    ku_buf[sb_off + 64 : sb_off + 128, :] = ku1
                    r_buf[(5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :] = jnp.broadcast_to(
                        rk1, (8, 128)
                    )
                    k_mat[sb_off + 64 : sb_off + 128, 128:256] = (ku1 * gk1).astype(jnp.bfloat16)

                # MXU 1: Recompute S_T = k_mat^T @ q_mat -> exact (256, 256, 256)
                s_buf[...] = lax.dot_general(
                    k_mat[...],
                    q_mat[...],
                    (((0,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                # Zero-Spill 16-VREG Quadrant P_T = exp2(S_T - lse) (ZERO XLU!)
                for sb_off, h_off, h_idx, lse_sb in (
                    (0, 0, h0, lse_a),
                    (0, 128, h1, lse_a),
                    (128, 0, h0, lse_b),
                    (128, 128, h1, lse_b),
                ):
                    st = (
                        s_buf[h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                        + bh_ref[h_idx, :, :]
                    )
                    pTf = jnp.exp2(st - lse_sb[h_idx, :][None, :])
                    pTf_buf[h_off : h_off + 128, sb_off : sb_off + 128] = pTf
                    pT_buf[h_off : h_off + 128, sb_off : sb_off + 128] = pTf.astype(jnp.bfloat16)

                # Populate v_mat & MXU 2: O_mat = v_mat @ pT_buf -> exact (256, 256, 256)
                for sb_off in (0, 128):
                    v_t = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128], 0, 1
                    )
                    v_mat[sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
                    v_mat[sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

                s_buf[...] = lax.dot_general(
                    v_mat[...],
                    pT_buf[...],
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )

                # G1 Sigmoid Gate Backward + Zero-XLU D = sum(do_raw * o_raw, axis=0) (peak <= 22 VREGs!)
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    g_t_bf = jnp.swapaxes(
                        qgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128], 0, 1
                    )
                    dog_t_bf = jnp.swapaxes(dog_sub[sb_off : sb_off + 128, c0 : c0 + 128], 0, 1)
                    og_halves = []
                    dg_halves = []
                    for hi in (0, 1):
                        r0 = hi * 64
                        r1 = r0 + 64
                        o_h = s_buf[sb_off + r0 : sb_off + r1, sb_off : sb_off + 128]
                        g_h = g_t_bf[r0:r1, :].astype(jnp.float32)
                        sig_h = jax.nn.sigmoid(g_h)
                        og_halves.append((o_h * sig_h).astype(jnp.bfloat16))
                        dog_h = dog_t_bf[r0:r1, :].astype(jnp.float32)
                        do_raw_h = dog_h * sig_h
                        dg_halves.append((do_raw_h * o_h * (1.0 - sig_h)).astype(jnp.bfloat16))
                        D_h = jnp.sum(do_raw_h * o_h, axis=0, keepdims=True)
                        d_slot = (sb_i * 2 + hi) * 8
                        D_buf[d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                        do_mat[sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(
                            jnp.bfloat16
                        )

                    ag_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(og_halves, axis=0), 0, 1
                    )
                    dqgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(dg_halves, axis=0), 0, 1
                    )

                # MXU 3 & 4 (CONCURRENT DUAL-MXU!): dV = do_mat @ pT_buf^T || dP^T = v_mat^T @ do_mat
                do_m = do_mat[...]
                dv_buf[...] = lax.dot_general(
                    do_m, pT_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                s_buf[...] = lax.dot_general(
                    v_mat[...], do_m, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )

                # Extract dV_a & dV_b -> dqgkv_sub
                for sb_off in (0, 128):
                    dv0 = dv_buf[sb_off : sb_off + 64, 0:128].astype(jnp.bfloat16)
                    dv1 = dv_buf[sb_off + 64 : sb_off + 128, 128:256].astype(jnp.bfloat16)
                    dqgkv_sub[sb_off : sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128] = jnp.swapaxes(
                        jnp.concatenate([dv0, dv1], axis=0), 0, 1
                    )

                # Zero-Spill Half-Quadrant dS_T = P_T * (dP_T - D) ([64, 128] -> peak <= 24 VREGs!)
                for sb_off, h_off, h_idx, d_slot in (
                    (0, 0, h0, 0),
                    (0, 128, h1, 8),
                    (128, 0, h0, 16),
                    (128, 128, h1, 24),
                ):
                    D_8 = D_buf[d_slot : d_slot + 8, :]  # [8, 128]
                    for half in (0, 64):
                        p_h = pTf_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        dp_h = s_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        ds_h = p_h * (dp_h.reshape(8, 8, 128) - D_8[None, :, :]).reshape(64, 128)
                        dssum_acc[h_idx, half : half + 64, :] = (
                            dssum_acc[h_idx, half : half + 64, :] + ds_h
                        )
                        pT_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (
                            ds_h * 0.125
                        ).astype(jnp.bfloat16)

                # MXU 5 & 6 (CONCURRENT DUAL-MXU!): dQ_n = k_mat @ dsT_buf || dK_n = q_mat @ dsT_buf^T
                dsT_m = pT_buf[...]
                s_buf[...] = lax.dot_general(
                    k_mat[...], dsT_m, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
                dv_buf[...] = lax.dot_general(
                    q_mat[...], dsT_m, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )

                # Zero-XLU QK-RMSNorm Backward (axis=0 intra-lane VPU vadd, dgq_t/dgk_t in VMEM!)
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    # Q backward (head 0 + head 1)
                    dqn0 = s_buf[sb_off : sb_off + 64, sb_off : sb_off + 128]
                    qu0 = qu_buf[sb_off : sb_off + 64, :]
                    dgqt_acc[c0 : c0 + 64, :] = dgqt_acc[c0 : c0 + 64, :] + dqn0 * qu0
                    dqx0 = dqn0 * gq0
                    qdot0 = jnp.sum(dqx0 * qu0, axis=0, keepdims=True) * inv64
                    rq0_8 = r_buf[(sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :]
                    dq0 = (
                        ((dqx0 - qu0 * qdot0).reshape(8, 8, 128) * rq0_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dqn1 = s_buf[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                    qu1 = qu_buf[sb_off + 64 : sb_off + 128, :]
                    dgqt_acc[c0 + 64 : c0 + 128, :] = dgqt_acc[c0 + 64 : c0 + 128, :] + dqn1 * qu1
                    dqx1 = dqn1 * gq1
                    qdot1 = jnp.sum(dqx1 * qu1, axis=0, keepdims=True) * inv64
                    rq1_8 = r_buf[(sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :]
                    dq1 = (
                        ((dqx1 - qu1 * qdot1).reshape(8, 8, 128) * rq1_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dqgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate([dq0, dq1], axis=0), 0, 1
                    )

                    # K backward (head 0 + head 1)
                    dkn0 = dv_buf[sb_off : sb_off + 64, 0:128]
                    ku0 = ku_buf[sb_off : sb_off + 64, :]
                    dgkt_acc[c0 : c0 + 64, :] = dgkt_acc[c0 : c0 + 64, :] + dkn0 * ku0
                    dkx0 = dkn0 * gk0
                    kdot0 = jnp.sum(dkx0 * ku0, axis=0, keepdims=True) * inv64
                    rk0_8 = r_buf[(4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :]
                    dk0 = (
                        ((dkx0 - ku0 * kdot0).reshape(8, 8, 128) * rk0_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dkn1 = dv_buf[sb_off + 64 : sb_off + 128, 128:256]
                    ku1 = ku_buf[sb_off + 64 : sb_off + 128, :]
                    dgkt_acc[c0 + 64 : c0 + 128, :] = dgkt_acc[c0 + 64 : c0 + 128, :] + dkn1 * ku1
                    dkx1 = dkn1 * gk1
                    kdot1 = jnp.sum(dkx1 * ku1, axis=0, keepdims=True) * inv64
                    rk1_8 = r_buf[(5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :]
                    dk1 = (
                        ((dkx1 - ku1 * kdot1).reshape(8, 8, 128) * rk1_8[None, :, :])
                        .reshape(64, 128)
                        .astype(jnp.bfloat16)
                    )

                    dqgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128] = jnp.swapaxes(
                        jnp.concatenate([dk0, dk1], axis=0), 0, 1
                    )

            # 4. MXU w_o & w_qgkv backward at M=256 (100% MXU fill on 4W=1536!)
            dwo_acc[...] = dwo_acc[...] + lax.dot_general(
                dy_s, ag_sub[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dqgkv_s = dqgkv_sub[...]
            dwqgkv_t_acc[...] = dwqgkv_t_acc[...] + lax.dot_general(
                ln_s, dqgkv_s, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dln_sub[...] = lax.dot_general(
                dqgkv_s, wqgkv, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

            # 5. Zero-Spill Pre-Attn RMSNorm Bwd + Block-AttnRes Bwd + ResAdd pass-through!
            for r_off in range(0, 256, v_ar):
                r_abs = s0 + r_off
                rstd_pa = meta_buf[0, r_off : r_off + v_ar, :]
                dot_pa_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                for c in range(0, W, 128):
                    xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                    dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                    gc = gpa[:, c : c + 128][None, :, :]
                    dgpa_acc[:, c : c + 128] = dgpa_acc[:, c : c + 128] + jnp.sum(
                        (dln_c * xu_c).reshape(v_ar // 8, 8, 128), axis=0
                    )
                    dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                    dot_pa_128 = dot_pa_128 + dxu_c * xu_c
                dot_pa = jnp.sum(dot_pa_128, axis=-1, keepdims=True) * inv_w

                if M == 1:
                    for c in range(0, W, 128):
                        xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                        dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                        gc = gpa[:, c : c + 128][None, :, :]
                        dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                        dx_c = (dxu_c - xu_c * dot_pa) * rstd_pa
                        if add_skip:
                            dx_c = dx_c + dy_sub[r_off : r_off + v_ar, c : c + 128].astype(
                                jnp.float32
                            )
                        ds_refs[0][r_abs : r_abs + v_ar, c : c + 128] = dx_c.astype(jnp.bfloat16)
                else:
                    for c in range(0, W, 128):
                        xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                        dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                        gc = gpa[:, c : c + 128][None, :, :]
                        dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                        dxin_sub[r_off : r_off + v_ar, c : c + 128] = (
                            dxu_c - xu_c * dot_pa
                        ) * rstd_pa

                    d_alphas = []
                    for k in range(M):
                        da_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            dx_c = dxin_sub[r_off : r_off + v_ar, c : c + 128]
                            xk_c = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            da_128 = da_128 + dx_c * xk_c
                        d_alphas.append(jnp.sum(da_128, axis=-1, keepdims=True))

                    s_da = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for k in range(M):
                        ak = meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :]
                        s_da = s_da + ak * d_alphas[k]

                    for k in range(M):
                        ak = meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :]
                        rk = meta_buf[1 + k, r_off : r_off + v_ar, :]
                        lk = meta_buf[1 + M + k, r_off : r_off + v_ar, :]
                        dl_k = ak * (d_alphas[k] - s_da)
                        dl_rk = dl_k * rk
                        c_k = dl_k * lk * (rk * rk) * inv_w
                        for c in range(0, W, 128):
                            xk_c = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            dx_c = dxin_sub[r_off : r_off + v_ar, c : c + 128]
                            qc = jnp.broadcast_to(
                                qar[:, c : c + 128][None, :, :], (v_ar // 8, 8, 128)
                            ).reshape(v_ar, 128)
                            dqar_acc[:, c : c + 128] = dqar_acc[:, c : c + 128] + jnp.sum(
                                (dl_rk * xk_c).reshape(v_ar // 8, 8, 128), axis=0
                            )
                            d_sk = ak * dx_c + dl_rk * qc - c_k * xk_c
                            if add_skip and k == M - 1:
                                d_sk = d_sk + dy_sub[r_off : r_off + v_ar, c : c + 128].astype(
                                    jnp.float32
                                )
                            ds_refs[k][r_abs : r_abs + v_ar, c : c + 128] = d_sk.astype(
                                jnp.bfloat16
                            )

        @pl.when(pid == n_tiles - 1)
        def _flush():
            for src_r, dst_r in (
                (dqar_acc, dqar_out),
                (dgpa_acc, dgpa_out),
                (dwqgkv_t_acc, dwqgkv_t_out),
                (dgqt_acc, dgqt_out),
                (dgkt_acc, dgkt_out),
                (dssum_acc, dssum_out),
                (dwo_acc, dwo_out),
            ):
                cp = pltpu.make_async_copy(src_r, dst_r, dma_sem)
                cp.start()
                cp.wait()

    return _bwd_kernel
