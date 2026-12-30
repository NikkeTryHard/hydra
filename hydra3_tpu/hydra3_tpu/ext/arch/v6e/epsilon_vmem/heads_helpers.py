"""Traced cohort helpers for the fused VMEM ValueGraphHead Pallas kernel."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.ext.arch.v6e.epsilon_vmem.common import (
    EPS_GATE_KINDS,
    _pack_8_rows,
    _vperm_axis1,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.pack_weights import (
    _broadcast_col_from_row,
)
from hydra3_tpu.ext.arch.v6e.epsilon_vmem.resnet_common import (
    _gemm_pallas,
    _rmsnorm_256_vmem,
    _silu_f32,
    _sum8_32,
)


def make_vgh_helpers(
    *,
    a_max,
    ac_ref,
    ae_ref,
    ai_loc1,
    bar_idx32,
    bv_ref,
    col1,
    col32,
    col64,
    cz_ref,
    g_ex_bias_ref,
    g_hid_b_ref,
    g_norm_ref,
    g_off1,
    g_out_ref,
    g_pack,
    head_prec,
    na_ref,
    out_vals_ref,
    pid,
    row64,
    st0_t_buf,
    t_max,
    w_mat_0,
    w_mat_1,
    z64_128,
) -> tuple[Any, Any]:
    """Build the closure helpers traced by `eps_value_graph_head_pallas`."""

    def _vperm_row(row_1x128: jax.Array, idx_1x128: jax.Array) -> jax.Array:
        return _vperm_axis1(
            jnp.broadcast_to(row_1x128, (8, 128)),
            jnp.broadcast_to(idx_1x128, (8, 128)),
        )[0:1, :]

    def _prep_4g_cohort(
        slot4: int,
        cz_buf: Any,
        ch_buf: Any,
        bn_buf: Any,
        aux_buf: Any,
        meta_buf: Any,
    ) -> None:
        for half_i in (0, 1):
            c0 = half_i * 128
            c1 = c0 + 128
            ac = ac_ref[0, slot4, 0:8, c0:c1]  # [8, 128] i32
            first_t = ac[1:2, :]
            cnt_t = ac[2:3, :]
            role = ac[3:4, :]
            base_ai = ac[4:5, :]
            rep = ac[5:6, :]
            n_act = jnp.where(
                col1 < jnp.int32(64),
                na_ref[pid, slot4 * 4 + half_i * 2],
                na_ref[pid, slot4 * 4 + half_i * 2 + 1],
            )

            act_valid1 = (ai_loc1 < jnp.int32(a_max)) & (ai_loc1 < n_act)
            is_gate1 = act_valid1 & (role >= jnp.int32(1)) & (role <= jnp.int32(6))
            kind1 = jnp.clip(role - jnp.int32(1), jnp.int32(0), jnp.int32(EPS_GATE_KINDS - 1))
            use_base1 = (role == jnp.int32(1)) | (role == jnp.int32(2)) | (role == jnp.int32(5))

            safe_rep = jnp.clip(rep, jnp.int32(0), jnp.int32(a_max - 1)) + g_off1
            rep_first_t = _vperm_row(first_t, safe_rep)
            rep_cnt_t = _vperm_row(cnt_t, safe_rep)

            base_valid1 = (base_ai >= jnp.int32(0)) & (base_ai < n_act)
            safe_base_ai = jnp.clip(base_ai, jnp.int32(0), jnp.int32(a_max - 1)) + g_off1
            base_rep = _vperm_row(rep, safe_base_ai)
            base_rep_valid1 = base_valid1 & (base_rep >= jnp.int32(0)) & (base_rep < n_act)
            safe_base_rep = jnp.clip(base_rep, jnp.int32(0), jnp.int32(a_max - 1)) + g_off1
            base_t = jnp.clip(
                _vperm_row(first_t, safe_base_rep), jnp.int32(0), jnp.int32(t_max - 1)
            )

            # Extract b_val rows for g_ev (0..t_max-1) and g_od (0..t_max-1).
            if g_pack == 4:
                bv_pair = bv_ref[0, slot4, 0:8, c0:c1][0:1, :]
                b_ev = bv_pair
                b_od = _vperm_row(bv_pair, jnp.bitwise_and(col1 + jnp.int32(64), jnp.int32(127)))
                disc_t_idx = jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1)) + g_off1
                disc_b = _vperm_row(bv_pair, disc_t_idx)
                rep_t0_idx = jnp.clip(rep_first_t, jnp.int32(0), jnp.int32(t_max - 1)) + g_off1
                rep_b = _vperm_row(bv_pair, rep_t0_idx)
                base_b = jnp.where(
                    base_rep_valid1,
                    _vperm_row(bv_pair, base_t + g_off1),
                    jnp.float32(0.0),
                )
            elif g_pack == 2:
                sub_i = slot4 * 2 + half_i
                b_ev = bv_ref[0, sub_i, 0:8, 0:128][0:1, :]
                b_od = bv_ref[0, sub_i, 0:8, 128:256][0:1, :]
                dt_c = jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1))
                disc_b = jnp.where(
                    col1 < jnp.int32(64), _vperm_row(b_ev, dt_c), _vperm_row(b_od, dt_c)
                )
                rt_c = jnp.clip(rep_first_t, jnp.int32(0), jnp.int32(t_max - 1))
                rep_b = jnp.where(
                    col1 < jnp.int32(64), _vperm_row(b_ev, rt_c), _vperm_row(b_od, rt_c)
                )
                bb_raw = jnp.where(
                    col1 < jnp.int32(64), _vperm_row(b_ev, base_t), _vperm_row(b_od, base_t)
                )
                base_b = jnp.where(base_rep_valid1, bb_raw, jnp.float32(0.0))
            else:
                # g_pack == 8: slot4=0 -> cols 0:128 (g0..g3), slot4=1 -> cols 128:256 (g4..g7).
                bv_4 = bv_ref[0, 0, 0:8, slot4 * 128 : (slot4 + 1) * 128][0:1, :]
                ev_off = half_i * 64
                od_off = ev_off + 32
                b_ev = _vperm_row(bv_4, jnp.bitwise_and(col1 + jnp.int32(ev_off), jnp.int32(127)))
                b_od = _vperm_row(bv_4, jnp.bitwise_and(col1 + jnp.int32(od_off), jnp.int32(127)))
                off_g = jnp.where(col1 < jnp.int32(64), jnp.int32(ev_off), jnp.int32(od_off))
                disc_b = _vperm_row(
                    bv_4, jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1)) + off_g
                )
                rep_b = _vperm_row(
                    bv_4, jnp.clip(rep_first_t, jnp.int32(0), jnp.int32(t_max - 1)) + off_g
                )
                base_b = jnp.where(
                    base_rep_valid1, _vperm_row(bv_4, base_t + off_g), jnp.float32(0.0)
                )

            # Save per-action metadata (kind, is_gate, rep_b, base_b, base_rep_valid) in meta_buf.
            meta_buf[0:8, c0:c1] = _pack_8_rows(
                kind1.astype(jnp.float32),
                is_gate1.astype(jnp.float32),
                rep_b,
                base_b,
                base_rep_valid1.astype(jnp.float32),
                jnp.zeros((1, 128), dtype=jnp.float32),
                jnp.zeros((1, 128), dtype=jnp.float32),
                jnp.zeros((1, 128), dtype=jnp.float32),
            )

            # 1. disc_w + disc_w_t for g_ev (rows 0:64) and g_od (rows 64:128) via zero-XLU axis=0!
            is_dr1 = act_valid1 & (role == jnp.int32(0)) & (rep == ai_loc1)
            dr_val_col = _broadcast_col_from_row(
                jnp.where(is_dr1, disc_b, jnp.float32(-1.0e30))
            )  # [128, 128]
            mx_ev = jnp.max(dr_val_col[0:64, :], axis=0, keepdims=True)
            mx_od = jnp.max(dr_val_col[64:128, :], axis=0, keepdims=True)
            dmax1 = jnp.where(col1 < jnp.int32(64), mx_ev, mx_od)
            de_arg = jnp.where(is_dr1, (disc_b - dmax1) * jnp.float32(100.0), jnp.float32(-1000.0))
            dw_un = jnp.where(is_dr1, jnp.exp(de_arg), jnp.float32(0.0))
            dw_col = _broadcast_col_from_row(dw_un)
            sm_ev = jnp.sum(dw_col[0:64, :], axis=0, keepdims=True)
            sm_od = jnp.sum(dw_col[64:128, :], axis=0, keepdims=True)
            dsum1 = jnp.where(col1 < jnp.int32(64), sm_ev, sm_od)
            dw = jnp.where(
                dsum1 > jnp.float32(0.0),
                dw_un / jnp.maximum(dsum1, jnp.float32(1.0e-30)),
                jnp.float32(0.0),
            )
            dt_c1 = jnp.clip(first_t, jnp.int32(0), jnp.int32(t_max - 1))
            dt_col = _broadcast_col_from_row(dt_c1)
            dw_norm_col = _broadcast_col_from_row(dw)
            # Scatter-sum dw into t = 0..127 (axis=0 sum over 64 actions -> [1, 128] each!).
            dwt_ev = jnp.sum(
                jnp.where(dt_col[0:64, :] == col64, dw_norm_col[0:64, :], jnp.float32(0.0)),
                axis=0,
                keepdims=True,
            )
            dwt_od = jnp.sum(
                jnp.where(dt_col[64:128, :] == col64, dw_norm_col[64:128, :], jnp.float32(0.0)),
                axis=0,
                keepdims=True,
            )

            # 2. span_w_T [T_slot, 128] + disc_w_t in cols 63 / 127 -> CZ = Z @ W!
            b_ev_col = _broadcast_col_from_row(b_ev)  # [128, 128]
            b_od_col = _broadcast_col_from_row(b_od)
            dwt_ev_col = _broadcast_col_from_row(dwt_ev)
            dwt_od_col = _broadcast_col_from_row(dwt_od)
            rf_64 = jnp.broadcast_to(rep_first_t, (64, 128))
            rc_64 = jnp.broadcast_to(rep_cnt_t, (64, 128))
            r_end_64 = rf_64 + rc_64

            if g_pack == 4:
                # T_slot = 64: g_ev in [0:64, 0:64], g_od in [64:128, 64:128] of w_mat_0.
                in_s = (row64 >= rf_64) & (row64 < r_end_64) & (row64 < jnp.int32(t_max))
                sb = jnp.where(col64 < jnp.int32(64), b_ev_col[0:64, :], b_od_col[0:64, :])
                smax = jnp.max(jnp.where(in_s, sb, jnp.float32(-1.0e30)), axis=0, keepdims=True)
                se = jnp.where(
                    in_s,
                    jnp.exp(
                        jnp.where(in_s, (sb - smax) * jnp.float32(100.0), jnp.float32(-1000.0))
                    ),
                    jnp.float32(0.0),
                )
                ssum = jnp.sum(se, axis=0, keepdims=True)
                sw = se / jnp.maximum(ssum, jnp.float32(1.0e-30))
                w_top = jnp.where(
                    col64 == jnp.int32(63),
                    dwt_ev_col[0:64, :],
                    jnp.where(col64 < jnp.int32(a_max), sw, jnp.float32(0.0)),
                )
                w_bot = jnp.where(
                    col64 == jnp.int32(127),
                    dwt_od_col[0:64, :],
                    jnp.where(
                        (col64 >= jnp.int32(64)) & (col64 < jnp.int32(64 + a_max)),
                        sw,
                        jnp.float32(0.0),
                    ),
                )
                w_mat_0[0:64, :] = w_top
                w_mat_0[64:128, :] = w_bot
                cz_buf[:, c0:c1] = _gemm_pallas(
                    cz_ref[0, slot4, :, c0:c1], w_mat_0[...], use_bf16=False, prec=head_prec
                )
            elif g_pack == 2:
                # T_slot = 128: two 64-row halves -> Dual-MXU Z_ev @ w_mat_0 + Z_od @ w_mat_1!
                sub_i = slot4 * 2 + half_i
                smax = jnp.full((1, 128), -1.0e30, dtype=jnp.float32)
                for r_off in (0, 64):
                    tr = row64 + jnp.int32(r_off)
                    in_s = (tr >= rf_64) & (tr < r_end_64) & (tr < jnp.int32(t_max))
                    sb = jnp.where(
                        col64 < jnp.int32(64),
                        b_ev_col[r_off : r_off + 64, :],
                        b_od_col[r_off : r_off + 64, :],
                    )
                    smax = jnp.maximum(
                        smax,
                        jnp.max(jnp.where(in_s, sb, jnp.float32(-1.0e30)), axis=0, keepdims=True),
                    )
                ssum = jnp.zeros((1, 128), dtype=jnp.float32)
                for r_off in (0, 64):
                    tr = row64 + jnp.int32(r_off)
                    in_s = (tr >= rf_64) & (tr < r_end_64) & (tr < jnp.int32(t_max))
                    sb = jnp.where(
                        col64 < jnp.int32(64),
                        b_ev_col[r_off : r_off + 64, :],
                        b_od_col[r_off : r_off + 64, :],
                    )
                    se = jnp.where(
                        in_s,
                        jnp.exp(
                            jnp.where(in_s, (sb - smax) * jnp.float32(100.0), jnp.float32(-1000.0))
                        ),
                        jnp.float32(0.0),
                    )
                    w_mat_0[r_off : r_off + 64, :] = se
                    ssum = ssum + jnp.sum(se, axis=0, keepdims=True)
                for r_off in (0, 64):
                    se = w_mat_0[r_off : r_off + 64, :]
                    sw = se / jnp.maximum(ssum, jnp.float32(1.0e-30))
                    w_mat_0[r_off : r_off + 64, :] = jnp.where(
                        col64 == jnp.int32(63),
                        dwt_ev_col[r_off : r_off + 64, :],
                        jnp.where(col64 < jnp.int32(a_max), sw, jnp.float32(0.0)),
                    )
                    w_mat_1[r_off : r_off + 64, :] = jnp.where(
                        col64 == jnp.int32(127),
                        dwt_od_col[r_off : r_off + 64, :],
                        jnp.where(
                            (col64 >= jnp.int32(64)) & (col64 < jnp.int32(64 + a_max)),
                            sw,
                            jnp.float32(0.0),
                        ),
                    )
                ch_buf[:, c0:c1] = _gemm_pallas(
                    cz_ref[0, sub_i, :, 0:128], w_mat_0[...], use_bf16=False, prec=head_prec
                )
                bn_buf[:, c0:c1] = _gemm_pallas(
                    cz_ref[0, sub_i, :, 128:256], w_mat_1[...], use_bf16=False, prec=head_prec
                )
                for r0 in range(0, 256, 32):
                    cz_buf[r0 : r0 + 32, c0:c1] = (
                        ch_buf[r0 : r0 + 32, c0:c1] + bn_buf[r0 : r0 + 32, c0:c1]
                    )
            else:
                # g_pack == 8 (T_slot = 32): g_ev at ev_off..ev_off+32, g_od at od_off..od_off+32.
                row32 = lax.broadcasted_iota(jnp.int32, (32, 128), 0)
                rf_32 = jnp.broadcast_to(rep_first_t, (32, 128))
                r_end_32 = rf_32 + jnp.broadcast_to(rep_cnt_t, (32, 128))
                in_s = (row32 >= rf_32) & (row32 < r_end_32) & (row32 < jnp.int32(t_max))
                sb = jnp.where(col32 < jnp.int32(64), b_ev_col[0:32, :], b_od_col[0:32, :])
                smax = jnp.max(jnp.where(in_s, sb, jnp.float32(-1.0e30)), axis=0, keepdims=True)
                se = jnp.where(
                    in_s,
                    jnp.exp(
                        jnp.where(in_s, (sb - smax) * jnp.float32(100.0), jnp.float32(-1000.0))
                    ),
                    jnp.float32(0.0),
                )
                ssum = jnp.sum(se, axis=0, keepdims=True)
                sw = se / jnp.maximum(ssum, jnp.float32(1.0e-30))
                w_ev = jnp.where(
                    col32 == jnp.int32(63),
                    dwt_ev_col[0:32, :],
                    jnp.where(col32 < jnp.int32(a_max), sw, jnp.float32(0.0)),
                )
                w_od = jnp.where(
                    col32 == jnp.int32(127),
                    dwt_od_col[0:32, :],
                    jnp.where(
                        (col32 >= jnp.int32(64)) & (col32 < jnp.int32(64 + a_max)),
                        sw,
                        jnp.float32(0.0),
                    ),
                )
                w_mat_0[0:64, :] = z64_128
                w_mat_0[64:128, :] = z64_128
                ev_off = half_i * 64
                w_mat_0[ev_off : ev_off + 32, :] = w_ev
                w_mat_0[ev_off + 32 : ev_off + 64, :] = w_od
                cz_buf[:, c0:c1] = _gemm_pallas(
                    cz_ref[0, 0, :, slot4 * 128 : (slot4 + 1) * 128],
                    w_mat_0[...],
                    use_bf16=False,
                    prec=head_prec,
                )

            # 3. base_z via exact FP32 vperm (0 base_t_oh matmul!), mask by base_rep_valid.
            brv32 = jnp.broadcast_to(base_rep_valid1.astype(jnp.int32), (32, 128)) > jnp.int32(0)
            if g_pack == 4:
                bt32 = jnp.broadcast_to(base_t + g_off1, (32, 128))
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    bz = _vperm_axis1(cz_ref[0, slot4, r0:r1, c0:c1], bt32)
                    bn_buf[r0:r1, c0:c1] = jnp.where(brv32, bz, jnp.float32(0.0))
            elif g_pack == 2:
                sub_i = slot4 * 2 + half_i
                bt32 = jnp.broadcast_to(base_t, (32, 128))
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    bz_e = _vperm_axis1(cz_ref[0, sub_i, r0:r1, 0:128], bt32)
                    bz_o = _vperm_axis1(cz_ref[0, sub_i, r0:r1, 128:256], bt32)
                    bn_buf[r0:r1, c0:c1] = jnp.where(
                        brv32, jnp.where(col32 < jnp.int32(64), bz_e, bz_o), jnp.float32(0.0)
                    )
            else:
                ev_off = half_i * 64
                off_g = jnp.where(col1 < jnp.int32(64), jnp.int32(ev_off), jnp.int32(ev_off + 32))
                bt32 = jnp.broadcast_to(base_t + off_g, (32, 128))
                for r0 in range(0, 256, 32):
                    r1 = r0 + 32
                    bz = _vperm_axis1(cz_ref[0, 0, r0:r1, slot4 * 128 : (slot4 + 1) * 128], bt32)
                    bn_buf[r0:r1, c0:c1] = jnp.where(brv32, bz, jnp.float32(0.0))

            # Build aux_in [128, 128] (rows 0..59 = ae_k, rows 60..65 = kind_oh).
            ae_16 = ae_ref[0, slot4, 0:16, c0:c1]
            k_eq = [(kind1 == jnp.int32(ki)).astype(jnp.float32) for ki in range(EPS_GATE_KINDS)]
            aux_rows: list[jax.Array] = []
            for ki in range(EPS_GATE_KINDS):
                km = k_eq[ki]
                for j_i in range(10):
                    aux_rows.append(ae_16[j_i : j_i + 1, :] * km)
            for ki in range(EPS_GATE_KINDS):
                aux_rows.append(k_eq[ki])
            z1_aux = jnp.zeros((1, 128), dtype=jnp.float32)
            while len(aux_rows) < 72:
                aux_rows.append(z1_aux)
            for rb in range(0, 72, 8):
                aux_buf[rb : rb + 8, c0:c1] = _pack_8_rows(*aux_rows[rb : rb + 8])

        # RMSNorm CZ (ch_norm + bar_norm) and base_z_norm + select b_norm & apply is_gate mask.
        _rmsnorm_256_vmem(cz_buf, ch_buf, g_norm_ref, 0, 256)
        _rmsnorm_256_vmem(bn_buf, bn_buf, g_norm_ref, 0, 256)
        for half_i in (0, 1):
            c0 = half_i * 128
            c1 = c0 + 128
            ac = ac_ref[0, slot4, 0:8, c0:c1]
            role = ac[3:4, :]
            n_act = jnp.where(
                col1 < jnp.int32(64),
                na_ref[pid, slot4 * 4 + half_i * 2],
                na_ref[pid, slot4 * 4 + half_i * 2 + 1],
            )
            act_valid1 = (ai_loc1 < jnp.int32(a_max)) & (ai_loc1 < n_act)
            is_gate1 = act_valid1 & (role >= jnp.int32(1)) & (role <= jnp.int32(6))
            use_base1 = (role == jnp.int32(1)) | (role == jnp.int32(2)) | (role == jnp.int32(5))
            m_gate32 = jnp.broadcast_to(is_gate1.astype(jnp.int32), (32, 128)) > jnp.int32(0)
            m_base32 = jnp.broadcast_to(use_base1.astype(jnp.int32), (32, 128)) > jnp.int32(0)
            for r0 in range(0, 256, 32):
                r1 = r0 + 32
                ch_s = ch_buf[r0:r1, c0:c1]
                bar_s = _vperm_axis1(ch_s, bar_idx32)
                bn_s = jnp.where(m_base32, bn_buf[r0:r1, c0:c1], bar_s)
                ch_buf[r0:r1, c0:c1] = jnp.where(m_gate32, ch_s, jnp.float32(0.0))
                bn_buf[r0:r1, c0:c1] = jnp.where(m_gate32, bn_s, jnp.float32(0.0))

    def _finish_4g_cohort(slot4: int, gh_buf: Any, aux_res_buf: Any, meta_buf: Any) -> None:
        g_base = slot4 * 4
        g_ex_b = g_ex_bias_ref[...]  # [16, 128]
        z1_f = jnp.zeros((1, 128), dtype=jnp.float32)
        for half_i in (0, 1):
            c0 = half_i * 128
            c1 = c0 + 128
            meta = meta_buf[0:8, c0:c1]
            kind1 = meta[0:1, :].astype(jnp.int32)
            is_gate1 = meta[1:2, :] > jnp.float32(0.5)
            rep_b = meta[2:3, :]
            base_b = meta[3:4, :]
            brv_f = meta[4:5, :]

            k32 = jnp.broadcast_to(kind1, (32, 128))
            st0_idx32 = jnp.where(
                col32 < jnp.int32(64),
                jnp.int32(g_base + half_i * 2),
                jnp.int32(g_base + half_i * 2 + 1),
            )
            m_gate32 = jnp.broadcast_to(is_gate1.astype(jnp.int32), (32, 128)) > jnp.int32(0)

            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for r0 in range(0, 256, 32):
                r1 = r0 + 32
                st0_s = jnp.where(
                    m_gate32,
                    _vperm_axis1(st0_t_buf[r0:r1, :], st0_idx32),
                    jnp.float32(0.0),
                )
                u = _silu_f32(
                    gh_buf[r0:r1, c0:c1]
                    + st0_s
                    + g_hid_b_ref[r0:r1, :]
                    + aux_res_buf[r0:r1, c0:c1],
                    use_exact=(head_prec == lax.Precision.HIGHEST),
                )
                go_v = _vperm_axis1(g_out_ref[r0:r1, :], k32)
                acc8 = acc8 + _sum8_32(u * go_v)
            g_out_sel = jnp.sum(acc8, axis=0, keepdims=True)

            # Exact FP32 g_exact_out + g_out_bias via 16-row vperm.
            k16 = jnp.broadcast_to(kind1, (16, 128))
            ex_b_sel = _vperm_axis1(g_ex_b, k16)  # rows 0..9 = g_exact_out, row 10 = bias
            ae_16 = ae_ref[0, slot4, 0:16, c0:c1]
            g_ex_sel = jnp.sum(ae_16[0:8, :] * ex_b_sel[0:8, :], axis=0, keepdims=True) + (
                ae_16[8:9, :] * ex_b_sel[8:9, :] + ae_16[9:10, :] * ex_b_sel[9:10, :]
            )
            g_bias_sel = ex_b_sel[10:11, :]
            delta = jnp.where(is_gate1, g_bias_sel + g_out_sel + g_ex_sel, jnp.float32(0.0))

            out_vals_ref[slot4, 0:8, c0:c1] = _pack_8_rows(
                delta, rep_b, base_b, brv_f, z1_f, z1_f, z1_f, z1_f
            )

    return _prep_4g_cohort, _finish_4g_cohort
