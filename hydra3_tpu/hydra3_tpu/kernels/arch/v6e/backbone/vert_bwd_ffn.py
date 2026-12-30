"""TPU v6e backbone Pallas kernels: vert_bwd_ffn."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import lax

from hydra3_tpu.kernels import pl

from .vert_common import _copy_t_tile, _sum8_32
from .vert_norm_fwd import _ar_rmsnorm_recomp_tile


def _ar_rmsnorm_bwd_accum_tile(
    src_refs: tuple[Any, ...],
    d_dsts: tuple[tuple[Any, Any, Any], ...],
    qar_t_r,
    q_read_slot: int,
    dq_slot: int,
    g_t_ref,
    g_slot: int | None,
    dln_t_buf,
    xin_t_buf,
    meta_t_buf,
    rpa2_slot: int,
    dqar_t_acc,
    dg_t_acc,
    *,
    W: int,
    sb_c: int,
    transpose_out_m1=None,
    dloop_emb_t_acc=None,
) -> None:
    """In-Place-`dx` Hoisted-`gh`/`qh` Register-Accumulated RMSNorm + Block-AttnRes Bwd (peak <= 24 VREGs!).

    Preserves all Pass-3 BWD VPU wins inside Nx2L Single-512:
    - Pass 1 (`c0` outer, step 32): hoists `gh` outside `for sb` (4x fewer VLD+casts), accumulates
      `dg_acc` in registers across all `sb_c` SBs (1 RMW/chunk, peak <= 21 VREGs).
    - Pass 2 (`M > 1`, SB-grouped `c0` outer, step 32): hoists `gh`, computes `dx` ONCE and
      overwrites `dln_t_buf` IN-PLACE (0 extra VMEM, kills 2nd `dx` recompute & `xin_t_buf` reload!).
    - Optional `dloop_emb_t_acc` fusion: sums FP32 `dx` in `dln_t_buf` across SBs (peak 16 VREGs!).
    - Pass 3 (`M > 1`, `c0` outer, step 32): hoists `qh` outside BOTH `for sb` AND `for k` (16x fewer
      VLD+casts!), reads `dx` directly from `dln_t_buf`, accumulates `dq_acc` in registers (peak <= 23 VREGs).
    """
    M = len(src_refs)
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
            rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
            if M == 1 and dloop_emb_t_acc is None:
                xh = src_refs[0][c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
            else:
                xh = xin_t_buf[c0 : c0 + 32, s_abs : s_abs + 128]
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
        rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
        dot_pa1 = jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * inv_w
        rpa2_dot = (rpa1 * rpa1) * dot_pa1
        meta_t_buf[rpa2_slot, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa2_dot, (8, 128))

    if M == 1:
        dst_ref, init_src, out_bf16 = d_dsts[0]
        if transpose_out_m1 is not None:
            # `c0` outer (step 128): hoist `gh0_bf`/`gh1_bf` ONCE across all SBs!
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
                    rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                    rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                    halves = []
                    for h_off, gh_bf in ((0, gh0_bf), (64, gh1_bf)):
                        ch = c0 + h_off
                        t = (
                            dln_t_buf[ch : ch + 64, s_abs : s_abs + 128] * gh_bf.astype(jnp.float32)
                        ) * rpa1
                        xh = (
                            src_refs[0][ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32)
                            if dloop_emb_t_acc is None
                            else xin_t_buf[ch : ch + 64, s_abs : s_abs + 128]
                        )
                        dx = t - xh * rpa2_dot
                        if isinstance(init_src, str):
                            res = dx
                        elif init_src is None:
                            res = dst_ref[ch : ch + 64, s_abs : s_abs + 128] + dx
                        else:
                            res = (
                                init_src[ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32) + dx
                            )
                        halves.append(res.astype(jnp.bfloat16))
                    transpose_out_m1[s_abs : s_abs + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(halves, axis=0), 0, 1
                    )
            return

        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_slot is None
                else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            )
            dle_acc = (
                jnp.zeros((64, 128), dtype=jnp.float32) if dloop_emb_t_acc is not None else None
            )
            for sb in range(sb_c):
                s_abs = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                t = (dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh) * rpa1
                xh = (
                    src_refs[0][c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    if dloop_emb_t_acc is None
                    else xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128]
                )
                dx = t - xh * rpa2_dot
                if dle_acc is not None:
                    dle_acc = dle_acc + dx
                if isinstance(init_src, str):
                    res = dx
                elif init_src is None:
                    res = dst_ref[c0 : c0 + 64, s_abs : s_abs + 128] + dx
                else:
                    res = init_src[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32) + dx
                if out_bf16 is not None:
                    out_bf16[c0 : c0 + 64, s_abs : s_abs + 128] = res.astype(jnp.bfloat16)
                else:
                    dst_ref[c0 : c0 + 64, s_abs : s_abs + 128] = res
            if dloop_emb_t_acc is not None and dle_acc is not None:
                assert g_slot is not None
                dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] = (
                    dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] + dle_acc
                )
        return

    # Pass 2 (M > 1): overwrite `dln_t_buf` IN-PLACE with `dx` + hoist `gh` (SB-grouped so peak <= 24 VREGs!)
    sb_grp = 2 if (M >= 4 and sb_c > 2) else sb_c
    for sb_base in range(0, sb_c, sb_grp):
        n_g = min(sb_grp, sb_c - sb_base)
        if W >= 512 and M >= 4:
            da_init = tuple(jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(n_g * M))

            def _p2_body(ci, da_c, _sb_base=sb_base, _n_g=n_g):
                cs = pl.ds(ci * 32, 32)
                gh = (
                    g_t_ref[cs, :].astype(jnp.float32)
                    if g_slot is None
                    else g_t_ref[g_slot, cs, :].astype(jnp.float32)
                )
                da_next = []
                for gi in range(_n_g):
                    s_abs = (_sb_base + gi) * 128
                    rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                    rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                    dx = (dln_t_buf[cs, s_abs : s_abs + 128] * gh) * rpa1 - (
                        xin_t_buf[cs, s_abs : s_abs + 128] * rpa2_dot
                    )
                    dln_t_buf[cs, s_abs : s_abs + 128] = dx
                    base_idx = gi * M
                    for k in range(M):
                        xk = src_refs[k][cs, s_abs : s_abs + 128].astype(jnp.float32)
                        da_next.append(da_c[base_idx + k] + _sum8_32(dx * xk))
                return tuple(da_next)

            da_flat = lax.fori_loop(0, W // 32, _p2_body, da_init)
            da_raw = [list(da_flat[gi * M : (gi + 1) * M]) for gi in range(n_g)]
        else:
            da_raw = [
                [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(M)] for _ in range(n_g)
            ]
            for c0 in range(0, W, 32):
                gh = (
                    g_t_ref[c0 : c0 + 32, :].astype(jnp.float32)
                    if g_slot is None
                    else g_t_ref[g_slot, c0 : c0 + 32, :].astype(jnp.float32)
                )
                for gi in range(n_g):
                    s_abs = (sb_base + gi) * 128
                    rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                    rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                    dx = (dln_t_buf[c0 : c0 + 32, s_abs : s_abs + 128] * gh) * rpa1 - (
                        xin_t_buf[c0 : c0 + 32, s_abs : s_abs + 128] * rpa2_dot
                    )
                    dln_t_buf[c0 : c0 + 32, s_abs : s_abs + 128] = dx
                    for k in range(M):
                        xk = src_refs[k][c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
                        da_raw[gi][k] = da_raw[gi][k] + _sum8_32(dx * xk)

        for gi in range(n_g):
            s_abs = (sb_base + gi) * 128
            d_alphas = [jnp.sum(da_raw[gi][k], axis=0, keepdims=True) for k in range(M)]
            a_l = [meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128] for k in range(M)]
            s_da = sum(a_l[k] * d_alphas[k] for k in range(M))
            for k in range(M):
                rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
                lk = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
                dl = a_l[k] * (d_alphas[k] - s_da)
                meta_t_buf[1 + k, :, s_abs : s_abs + 128] = jnp.broadcast_to(dl * rk, (8, 128))
                meta_t_buf[1 + M + k, :, s_abs : s_abs + 128] = jnp.broadcast_to(
                    dl * lk * (rk * rk) * inv_w, (8, 128)
                )

    # Fused loop_emb gradient accumulation while dln_t_buf holds FP32 dx (peak 16 VREGs, 0 pad contamination)
    if dloop_emb_t_acc is not None:
        assert g_slot is not None
        for c0 in range(0, W, 64):
            dle_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for sb in range(sb_c):
                s_abs = sb * 128
                dle_acc = dle_acc + dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128]
            dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] = (
                dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] + dle_acc
            )

    # Pass 3 (M > 1, `c0` outer, step 32): reads in-place `dx` from `dln_t_buf`, hoists `qh` 16x!
    if W >= 512 and M >= 4:

        def _p3_body(ci, _):
            cs = pl.ds(ci * 32, 32)
            dq_acc = jnp.zeros((32, 128), dtype=jnp.float32)
            qh = qar_t_r[q_read_slot, cs, :].astype(jnp.float32)
            for sb in range(sb_c):
                s_abs = sb * 128
                dx = dln_t_buf[cs, s_abs : s_abs + 128]
                for k in range(M):
                    dst_ref, init_src, out_bf16 = d_dsts[k]
                    ak = meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128]
                    dl_rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
                    ck = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
                    xk = src_refs[k][cs, s_abs : s_abs + 128].astype(jnp.float32)
                    dq_acc = dq_acc + xk * dl_rk
                    d_s = dx * ak - xk * ck
                    if not isinstance(init_src, str):
                        if init_src is None:
                            d_s = dst_ref[cs, s_abs : s_abs + 128] + d_s
                        else:
                            d_s = init_src[cs, s_abs : s_abs + 128].astype(jnp.float32) + d_s
                    res = d_s + qh * dl_rk
                    if out_bf16 is not None:
                        out_bf16[cs, s_abs : s_abs + 128] = res.astype(jnp.bfloat16)
                    else:
                        dst_ref[cs, s_abs : s_abs + 128] = res
            dqar_t_acc[dq_slot, cs, :] = dqar_t_acc[dq_slot, cs, :] + dq_acc

        lax.fori_loop(0, W // 32, _p3_body, None)
    else:
        for c0 in range(0, W, 32):
            dq_acc = jnp.zeros((32, 128), dtype=jnp.float32)
            qh = qar_t_r[q_read_slot, c0 : c0 + 32, :].astype(jnp.float32)
            for sb in range(sb_c):
                s_abs = sb * 128
                dx = dln_t_buf[c0 : c0 + 32, s_abs : s_abs + 128]
                for k in range(M):
                    dst_ref, init_src, out_bf16 = d_dsts[k]
                    ak = meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128]
                    dl_rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
                    ck = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
                    xk = src_refs[k][c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
                    dq_acc = dq_acc + xk * dl_rk
                    d_s = dx * ak - xk * ck
                    if not isinstance(init_src, str):
                        if init_src is None:
                            d_s = dst_ref[c0 : c0 + 32, s_abs : s_abs + 128] + d_s
                        else:
                            d_s = (
                                init_src[c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
                                + d_s
                            )
                    res = d_s + qh * dl_rk
                    if out_bf16 is not None:
                        out_bf16[c0 : c0 + 32, s_abs : s_abs + 128] = res.astype(jnp.bfloat16)
                    else:
                        dst_ref[c0 : c0 + 32, s_abs : s_abs + 128] = res
            dqar_t_acc[dq_slot, c0 : c0 + 32, :] = dqar_t_acc[dq_slot, c0 : c0 + 32, :] + dq_acc


def _swiglu_bwd_cohort(gu_t_buf, dact_t_buf, act_t_buf, dgu_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe (64, 128) Python-unrolled SwiGLU Bwd on `[2F, m_c]` (peak <= 24 VREGs!)."""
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


def _ffn_bwd_sublayer_tile(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    d_dsts: tuple[tuple[Any, Any, Any], ...],
    dcur_t_acc,
    l_loc: int,
    q_read_slot: int,
    logit_row: int,
    dq_slot: int,
    qar_t_r,
    gpf_t_r,
    wgu_r,
    wgu_t_r,
    wdn_t_r,
    dqar_t_acc,
    dgpf_t_acc,
    dwgu_t_acc,
    dwdn_acc,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    ln_t_buf,
    dy_t_buf,
    dln_t_buf,
    meta_t_buf,
    rpa2_slot: int,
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
    """Single-512 Pure-NT FFN Sublayer Bwd with optional direct BF16 boundary `dy_src_bf16`."""
    if dy_src_bf16 is None:
        _copy_t_tile(dcur_t_acc, dy_t_buf, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        dy_ref = dy_t_buf
    else:
        dy_ref = dy_src_bf16

    _ar_rmsnorm_recomp_tile(
        src_refs,
        cache_ids,
        q_read_slot,
        logit_row,
        qar_t_r,
        gpf_t_r,
        l_loc,
        rstd_cache,
        logits_cache,
        xin_t_buf,
        ln_t_buf,
        meta_t_buf,
        W=W,
        sb_c=sb_c,
        eps=eps,
    )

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

    _ar_rmsnorm_bwd_accum_tile(
        src_refs,
        d_dsts,
        qar_t_r,
        q_read_slot,
        dq_slot,
        gpf_t_r,
        l_loc,
        dln_t_buf,
        xin_t_buf,
        meta_t_buf,
        rpa2_slot,
        dqar_t_acc,
        dgpf_t_acc,
        W=W,
        sb_c=sb_c,
    )
