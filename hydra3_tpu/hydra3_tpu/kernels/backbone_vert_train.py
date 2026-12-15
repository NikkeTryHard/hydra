"""Wave-7 Rank 2: 2x3L Vertical Multi-Layer Training Backbone (`L0..L2` + `L3..L5+final_norm`) for TPU v6e.

Eliminates 5.94x of backbone HBM traffic (`16.33 GB/step -> 2.75 GB/step`, `-13.58 GB/step` saved!):
- Splits the 6-layer Block-AttnRes Transformer (`14m`: `D=6, W=384, H=6, F=1024`) into TWO
  3-layer vertical Pallas stages wrapped inside ONE unified `@jax.custom_vjp`:
  * Stage 0 (`L0..L2`): reads `r0` ONCE from HBM (`1` read vs `12`); runs all 6 sublayers vertically
    in VMEM; writes `r1..r6` + `lse_012`.
  * Stage 1 (`L3..L5 + sub_fin + final_norm`): reads `r0, r4, r6` ONCE (`3` reads vs `25`); runs
    all 7 sublayers including `sub_fin` + `final_norm` vertically in VMEM; writes `r7..r12`,
    `encoded_packed`, `lse_345`.
  * Stage 1 Bwd (`final_norm + sub_fin + L5..L3`): reads `r0, r4, r6..r12, d_encoded, lse_345`
    ONCE per tile; fuses the `117/128` `d_encoded` pad-mask inside the kernel (`0` standalone XLA
    copies!); keeps `d_r0, d_r4, d_r8, d_cur` accumulation 100% in FP32 VMEM buffers; writes ONLY
    `d_r0_s1, d_r4_s1, d_r6` (`3` writes vs `25 + 15` XLA fan-in RMW passes!).
  * Stage 0 Bwd (`L2..L0`): reads `r0..r5, d_r0_s1, d_r4_s1, d_r6, lse_012` ONCE per tile;
    initializes VMEM `d_r0, d_r4, d_cur` directly from Stage 1 Bwd outputs (`0` XLA fan-in adds
    even across the Stage 1 -> Stage 0 boundary!); writes ONLY `d_r0`!
- Combines ALL Wave-7 Rank 1 silicon fixes across every sublayer:
  * ZERO XLU cross-lane reductions inside Attention Fwd & Bwd (`54/L -> 0/L`!).
  * `M=256` 2-SB Dual-Head `[256, 256] @ [256, 256]` MXU Attention (100% MXU fill, concurrent
    dual-MXU `dV || dP^T` and `dQ_n || dK_n`).
  * Zero-Spill `m_sub=256` (`v_ar=32`, `v_sw=64`) sub-tiling (`<= 24` live VREGs everywhere!).
  * Pre-summed `3x128` W=384 chunks in AttnRes & RMSNorm (3.0x fewer XLU ops).
  * Zero-duplicate-VMEM `dW` flush (`memory_space=pltpu.HBM` + `pltpu.make_async_copy`) so
    3-layer FP32 `dW` accumulators take `24.35 MiB` instead of `48.7 MiB`!
- Verified VMEM budget (`14m`, `m_tile=256`, `vmem_limit_mib=64`, `< 73,728 KiB` scoped VMEM):
  * Stage 0 Fwd: `~19.8 MiB` | Stage 1 Fwd: `~21.3 MiB`
  * Stage 0 Bwd: `~50.5 MiB` | Stage 1 Bwd: `~52.8 MiB`
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import V72ModelConfig
from . import make_tpu_compiler_params, pl, pltpu
from .attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
    _init_2sb_zero_blocks,
    pack_games_3_3d,
    unpack_games_3_3d,
)

# ---------------------------------------------------------------------------
# Reusable Zero-Spill / Zero-XLU Intra-Kernel Helpers (Python-unrolled!)
# ---------------------------------------------------------------------------

def _ar_rmsnorm_fwd_256(
    src_refs: tuple,   # M refs, each indexed [r_abs : r_abs + v_ar, c : c + 128]
    r_base: int,
    q_8w_f: jax.Array, # [8, W] f32
    g_8w_f: jax.Array, # [8, W] f32
    xin_32,            # VMEM [32, W] f32
    out_buf,           # VMEM [256, W] bf16 (or [m_tile, W] if out_base != 0)
    *,
    W: int,
    eps: float,
    out_base: int = 0,
) -> None:
    """Zero-Spill Block-AttnRes + RMSNorm on 256 rows (v_ar=32, 3x128 pre-sum -> <= 16 VREGs)."""
    M = len(src_refs)
    v_ar = 32
    inv_w = 1.0 / float(W)
    for r_off in range(0, 256, v_ar):
        r_abs = r_base + r_off
        o_abs = out_base + r_off
        if M == 1:
            sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
            for c in range(0, W, 128):
                xc = src_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                xin_32[:, c : c + 128] = xc
                sq_pa = sq_pa + xc * xc
            rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
        else:
            logits = []
            for k in range(M):
                sq_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                dot_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                for c in range(0, W, 128):
                    xc = src_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                    qc = q_8w_f[:, c : c + 128][None, :, :]
                    sq_128 = sq_128 + xc * xc
                    dot_128 = dot_128 + (xc.reshape(v_ar // 8, 8, 128) * qc).reshape(v_ar, 128)
                rk = lax.rsqrt(jnp.sum(sq_128, axis=-1, keepdims=True) * inv_w + eps)
                dk = jnp.sum(dot_128, axis=-1, keepdims=True)
                logits.append(dk * rk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas = [exps[k] * inv_s for k in range(M)]

            sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
            for c in range(0, W, 128):
                xin_c = alphas[0] * src_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                for k in range(1, M):
                    xin_c = xin_c + alphas[k] * src_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                xin_32[:, c : c + 128] = xin_c
                sq_pa = sq_pa + xin_c * xin_c
            rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)

        for c in range(0, W, 128):
            xc = xin_32[:, c : c + 128]
            gc = g_8w_f[:, c : c + 128][None, :, :]
            out_buf[o_abs : o_abs + v_ar, c : c + 128] = (
                (xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc
            ).reshape(v_ar, 128).astype(jnp.bfloat16)


def _attn_2sb_fwd_256(
    qgkv_sub,       # VMEM [256, 4W] bf16
    gqt_r,          # VMEM [3, W, 128] bf16
    gkt_r,          # VMEM [3, W, 128] bf16
    bht_r,          # VMEM [3, H, 128, 128] f32
    l_loc: int,
    ag_sub,         # VMEM [256, W] bf16
    lse_ref,        # out [sb_per_tile, 3, H_pad, 128] f32
    sb_a: int,
    sb_b: int,
    q_mat, k_mat, v_mat, s_buf, pT_buf,
    *,
    W: int,
    H: int,
    H_pad: int,
    eps: float,
) -> None:
    """Zero-XLU Transposed 2-SB Dual-Head [256, 256] Attention Forward on 256 tokens."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    lse_a: list[jax.Array] = []
    lse_b: list[jax.Array] = []

    for p in range(n_pairs):
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        gq0 = gqt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gq1 = gqt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        gk0 = gkt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gk1 = gkt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)

        for sb_off in (0, 128):
            q_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128], 0, 1)
            q0 = q_t[0:64, :].astype(jnp.float32)
            rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
            q_mat[sb_off : sb_off + 64, sb_off : sb_off + 128] = (q0 * rq0 * gq0).astype(jnp.bfloat16)

            q1 = q_t[64:128, :].astype(jnp.float32)
            rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
            q_mat[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (q1 * rq1 * gq1).astype(jnp.bfloat16)

        for sb_off in (0, 128):
            k_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128], 0, 1)
            k0 = k_t[0:64, :].astype(jnp.float32)
            rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
            k_mat[sb_off : sb_off + 64, 0:128] = (k0 * rk0 * gk0).astype(jnp.bfloat16)

            k1 = k_t[64:128, :].astype(jnp.float32)
            rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
            k_mat[sb_off + 64 : sb_off + 128, 128:256] = (k1 * rk1 * gk1).astype(jnp.bfloat16)

        s_buf[...] = lax.dot_general(
            k_mat[...], q_mat[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        for sb_off, h_off, h_idx, lse_dst in (
            (0, 0, h0, lse_a),
            (0, 128, h1, lse_a),
            (128, 0, h0, lse_b),
            (128, 128, h1, lse_b),
        ):
            st = s_buf[h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
            mx = jnp.max(st, axis=0, keepdims=True)
            e = jnp.exp2(st - mx)
            sm = jnp.sum(e, axis=0, keepdims=True)
            lse_dst.append((mx + jnp.log2(sm))[0, :])
            pT_buf[h_off : h_off + 128, sb_off : sb_off + 128] = (e * lax.reciprocal(sm)).astype(jnp.bfloat16)

        for sb_off in (0, 128):
            v_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128], 0, 1)
            v_mat[sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
            v_mat[sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

        s_buf[...] = lax.dot_general(
            v_mat[...], pT_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        for sb_off in (0, 128):
            g_t_bf = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128], 0, 1)
            o0 = s_buf[sb_off : sb_off + 64, sb_off : sb_off + 128]
            og0 = (o0 * jax.nn.sigmoid(g_t_bf[0:64, :].astype(jnp.float32))).astype(jnp.bfloat16)
            o1 = s_buf[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
            og1 = (o1 * jax.nn.sigmoid(g_t_bf[64:128, :].astype(jnp.float32))).astype(jnp.bfloat16)
            ag_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                jnp.concatenate([og0, og1], axis=0), 0, 1
            )

    while len(lse_a) < H_pad:
        lse_a.append(jnp.zeros((128,), dtype=jnp.float32))
        lse_b.append(jnp.zeros((128,), dtype=jnp.float32))
    lse_ref[sb_a, l_loc, :, :] = jnp.stack(lse_a, axis=0)
    lse_ref[sb_b, l_loc, :, :] = jnp.stack(lse_b, axis=0)


def _ffn_fwd_256(
    ln_sub, w_gu_l, w_dn_l, gu_sub, act_sub, *, F: int
) -> jax.Array:
    """Zero-Spill SwiGLU FFN on 256 tokens -> returns delta_f [256, W] f32."""
    v_sw = 64
    gu_sub[...] = lax.dot_general(
        ln_sub[...], w_gu_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    for r_off in range(0, 256, v_sw):
        for c in range(0, F, 128):
            g_v = gu_sub[r_off : r_off + v_sw, c : c + 128].astype(jnp.float32)
            silu_g = jax.nn.silu(g_v)
            u_v = gu_sub[r_off : r_off + v_sw, F + c : F + c + 128].astype(jnp.float32)
            act_sub[r_off : r_off + v_sw, c : c + 128] = (silu_g * u_v).astype(jnp.bfloat16)
    return lax.dot_general(
        act_sub[...], w_dn_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )


def _ar_rmsnorm_recomp_256(
    src_refs: tuple,
    r_base: int,
    q_8w_f: jax.Array,
    g_8w_f: jax.Array,
    xin_sub,       # VMEM [256, W] f32
    ln_sub,        # VMEM [256, W] bf16 (None to skip ln_sub write for final_norm bwd)
    meta_buf,      # VMEM [13, 256, 128] f32
    *,
    W: int,
    eps: float,
) -> None:
    """Zero-Spill recompute of Block-AttnRes + Pre-Norm on 256 rows (v_ar=32, 3x128 pre-sum!)."""
    M = len(src_refs)
    v_ar = 32
    inv_w = 1.0 / float(W)
    for r_off in range(0, 256, v_ar):
        r_abs = r_base + r_off
        if M == 1:
            sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
            for c in range(0, W, 128):
                xc = src_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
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
                    xc = src_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                    qc = q_8w_f[:, c : c + 128][None, :, :]
                    sq_128 = sq_128 + xc * xc
                    dot_128 = dot_128 + (xc.reshape(v_ar // 8, 8, 128) * qc).reshape(v_ar, 128)
                rk = lax.rsqrt(jnp.sum(sq_128, axis=-1, keepdims=True) * inv_w + eps)
                dk = jnp.sum(dot_128, axis=-1, keepdims=True)
                lk = dk * rk
                meta_buf[1 + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(rk, (v_ar, 128))
                meta_buf[1 + M + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(lk, (v_ar, 128))
                logits.append(lk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas = []
            for k in range(M):
                ak = exps[k] * inv_s
                meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :] = jnp.broadcast_to(ak, (v_ar, 128))
                alphas.append(ak)

            sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
            for c in range(0, W, 128):
                xin_c = alphas[0] * src_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                for k in range(1, M):
                    xin_c = xin_c + alphas[k] * src_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                xin_sub[r_off : r_off + v_ar, c : c + 128] = xin_c
                sq_pa = sq_pa + xin_c * xin_c
            rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
            meta_buf[0, r_off : r_off + v_ar, :] = jnp.broadcast_to(rstd_pa, (v_ar, 128))

        if ln_sub is not None:
            for c in range(0, W, 128):
                xc = xin_sub[r_off : r_off + v_ar, c : c + 128]
                gc = g_8w_f[:, c : c + 128][None, :, :]
                ln_sub[r_off : r_off + v_ar, c : c + 128] = (
                    (xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc
                ).reshape(v_ar, 128).astype(jnp.bfloat16)


def _ar_rmsnorm_bwd_accum_256(
    src_refs: tuple,
    d_dsts: tuple,       # M tuples of (dst_vmem_ref [m_tile, W] f32, is_set: bool)
    r_base: int,
    q_8w_f: jax.Array,
    g_8w_f: jax.Array,
    dln_sub,             # VMEM [256, W] f32
    xin_sub,             # VMEM [256, W] f32
    dxin_sub,            # VMEM [256, W] f32
    meta_buf,            # VMEM [13, 256, 128] f32
    dqar_acc,            # VMEM [n_q, 8, W] f32
    q_slot: int,
    dg_acc,              # VMEM [3, 8, W] or [8, W] f32
    g_slot: int | None,
    *,
    W: int,
) -> None:
    """Zero-Spill RMSNorm Bwd + Block-AttnRes Bwd accumulating directly into VMEM d_res buffers!"""
    M = len(src_refs)
    v_ar = 32
    inv_w = 1.0 / float(W)

    for r_off in range(0, 256, v_ar):
        r_abs = r_base + r_off
        rstd_pa = meta_buf[0, r_off : r_off + v_ar, :]
        dot_pa_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
        for c in range(0, W, 128):
            xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
            dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
            gc = g_8w_f[:, c : c + 128][None, :, :]
            dg_delta = jnp.sum((dln_c * xu_c).reshape(v_ar // 8, 8, 128), axis=0)
            if g_slot is None:
                dg_acc[:, c : c + 128] = dg_acc[:, c : c + 128] + dg_delta
            else:
                dg_acc[g_slot, :, c : c + 128] = dg_acc[g_slot, :, c : c + 128] + dg_delta
            dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
            dot_pa_128 = dot_pa_128 + dxu_c * xu_c
        dot_pa = jnp.sum(dot_pa_128, axis=-1, keepdims=True) * inv_w

        if M == 1:
            dst_ref, is_set = d_dsts[0]
            for c in range(0, W, 128):
                xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                gc = g_8w_f[:, c : c + 128][None, :, :]
                dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                dx_c = (dxu_c - xu_c * dot_pa) * rstd_pa
                if is_set:
                    dst_ref[r_abs : r_abs + v_ar, c : c + 128] = dx_c
                else:
                    dst_ref[r_abs : r_abs + v_ar, c : c + 128] = (
                        dst_ref[r_abs : r_abs + v_ar, c : c + 128] + dx_c
                    )
        else:
            for c in range(0, W, 128):
                xu_c = xin_sub[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                dln_c = dln_sub[r_off : r_off + v_ar, c : c + 128]
                gc = g_8w_f[:, c : c + 128][None, :, :]
                dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                dxin_sub[r_off : r_off + v_ar, c : c + 128] = (dxu_c - xu_c * dot_pa) * rstd_pa

            d_alphas = []
            for k in range(M):
                da_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                for c in range(0, W, 128):
                    dx_c = dxin_sub[r_off : r_off + v_ar, c : c + 128]
                    xk_c = src_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                    da_128 = da_128 + dx_c * xk_c
                d_alphas.append(jnp.sum(da_128, axis=-1, keepdims=True))

            s_da = jnp.zeros((v_ar, 128), dtype=jnp.float32)
            for k in range(M):
                ak = meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :]
                s_da = s_da + ak * d_alphas[k]

            for k in range(M):
                dst_ref, is_set = d_dsts[k]
                ak = meta_buf[1 + 2 * M + k, r_off : r_off + v_ar, :]
                rk = meta_buf[1 + k, r_off : r_off + v_ar, :]
                lk = meta_buf[1 + M + k, r_off : r_off + v_ar, :]
                dl_k = ak * (d_alphas[k] - s_da)
                dl_rk = dl_k * rk
                c_k = dl_k * lk * (rk * rk) * inv_w
                for c in range(0, W, 128):
                    xk_c = src_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                    dx_c = dxin_sub[r_off : r_off + v_ar, c : c + 128]
                    qc = jnp.broadcast_to(q_8w_f[:, c : c + 128][None, :, :], (v_ar // 8, 8, 128)).reshape(v_ar, 128)
                    dqar_acc[q_slot, :, c : c + 128] = dqar_acc[q_slot, :, c : c + 128] + jnp.sum(
                        (dl_rk * xk_c).reshape(v_ar // 8, 8, 128), axis=0
                    )
                    d_sk = ak * dx_c + dl_rk * qc - c_k * xk_c
                    if is_set:
                        dst_ref[r_abs : r_abs + v_ar, c : c + 128] = d_sk
                    else:
                        dst_ref[r_abs : r_abs + v_ar, c : c + 128] = (
                            dst_ref[r_abs : r_abs + v_ar, c : c + 128] + d_sk
                        )


def _ffn_bwd_sublayer_256(
    src_refs: tuple,
    d_dsts: tuple,
    d_cur_acc,       # VMEM [m_tile, W] f32 (holds dy in FP32!)
    r_base: int,
    l_loc: int,
    q_slot: int,
    qar_r, gpf_r, wgu_r, wdn_r,
    dqar_acc, dgpf_acc, dwgu_t_acc, dwdn_acc,
    xin_sub, ln_sub, dy_sub, gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub, meta_buf,
    *,
    W: int,
    F: int,
    eps: float,
) -> None:
    """Zero-Spill FFN Sublayer Backward on 256 tokens (accumulates directly into VMEM d_res & dW!)."""
    v_sw = 64
    q_8w_f = qar_r[q_slot, :, :].astype(jnp.float32)
    g_8w_f = gpf_r[l_loc, :, :].astype(jnp.float32)
    w_gu_l = wgu_r[l_loc, :, :]
    w_dn_l = wdn_r[l_loc, :, :]

    _ar_rmsnorm_recomp_256(src_refs, r_base, q_8w_f, g_8w_f, xin_sub, ln_sub, meta_buf, W=W, eps=eps)

    dy_sub[...] = d_cur_acc[r_base : r_base + 256, :].astype(jnp.bfloat16)
    ln_s = ln_sub[...]
    dy_s = dy_sub[...]
    gu_sub[...] = lax.dot_general(
        ln_s, w_gu_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dact_sub[...] = lax.dot_general(
        dy_s, w_dn_l, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    for r_off in range(0, 256, v_sw):
        for c in range(0, F, 128):
            g_v = gu_sub[r_off : r_off + v_sw, c : c + 128].astype(jnp.float32)
            sig_g = jax.nn.sigmoid(g_v)
            silu_g = g_v * sig_g
            dsilu_g = sig_g * (1.0 + g_v * (1.0 - sig_g))
            u_v = gu_sub[r_off : r_off + v_sw, F + c : F + c + 128].astype(jnp.float32)
            act_sub[r_off : r_off + v_sw, c : c + 128] = (silu_g * u_v).astype(jnp.bfloat16)
            u_dsilu = u_v * dsilu_g
            da = dact_sub[r_off : r_off + v_sw, c : c + 128]
            dgu_sub[r_off : r_off + v_sw, c : c + 128] = (da * u_dsilu).astype(jnp.bfloat16)
            dgu_sub[r_off : r_off + v_sw, F + c : F + c + 128] = (da * silu_g).astype(jnp.bfloat16)

    dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
        dy_s, act_sub[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dgu_s = dgu_sub[...]
    dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
        ln_s, dgu_s, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dln_sub[...] = lax.dot_general(
        dgu_s, w_gu_l, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    _ar_rmsnorm_bwd_accum_256(
        src_refs, d_dsts, r_base, q_8w_f, g_8w_f,
        dln_sub, xin_sub, dxin_sub, meta_buf,
        dqar_acc, q_slot, dgpf_acc, l_loc, W=W,
    )


def _attn_bwd_sublayer_256(
    src_refs: tuple,
    d_dsts: tuple,
    d_cur_acc,       # VMEM [m_tile, W] f32 (holds dy in FP32!)
    lse_ref,         # in [sb_per_tile, 3, H_pad, 128] f32
    r_base: int,
    sb_a: int,
    sb_b: int,
    l_loc: int,
    q_slot: int,
    qar_r, gpa_r, wqgkv_r, gqt_r, gkt_r, bht_r, wo_r,
    dqar_acc, dgpa_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
    xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub, dln_sub, dxin_sub,
    q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
    qu_buf, ku_buf, r_buf, D_buf, meta_buf,
    *,
    W: int,
    H: int,
    eps: float,
) -> None:
    """Zero-XLU 2-SB Dual-Head Attention Sublayer Backward on 256 tokens (VMEM d_res + dW accum!)."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E

    q_8w_f = qar_r[q_slot, :, :].astype(jnp.float32)
    g_8w_f = gpa_r[l_loc, :, :].astype(jnp.float32)
    wqgkv_l = wqgkv_r[l_loc, :, :]
    wo_l = wo_r[l_loc, :, :]

    _ar_rmsnorm_recomp_256(src_refs, r_base, q_8w_f, g_8w_f, xin_sub, ln_sub, meta_buf, W=W, eps=eps)

    dy_sub[...] = d_cur_acc[r_base : r_base + 256, :].astype(jnp.bfloat16)
    ln_s = ln_sub[...]
    dy_s = dy_sub[...]
    qgkv_sub[...] = lax.dot_general(
        ln_s, wqgkv_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dog_sub[...] = lax.dot_general(
        dy_s, wo_l, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)

    lse_a = lse_ref[sb_a, l_loc, :, :]
    lse_b = lse_ref[sb_b, l_loc, :, :]

    for p in range(n_pairs):
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        gq0 = gqt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gq1 = gqt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        gk0 = gkt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gk1 = gkt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)

        for sb_i, sb_off in ((0, 0), (1, 128)):
            q_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128], 0, 1)
            q0 = q_t[0:64, :].astype(jnp.float32)
            rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
            qu0 = q0 * rq0
            qu_buf[sb_off : sb_off + 64, :] = qu0
            r_buf[(sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :] = jnp.broadcast_to(rq0, (8, 128))
            q_mat[sb_off : sb_off + 64, sb_off : sb_off + 128] = (qu0 * gq0).astype(jnp.bfloat16)

            q1 = q_t[64:128, :].astype(jnp.float32)
            rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
            qu1 = q1 * rq1
            qu_buf[sb_off + 64 : sb_off + 128, :] = qu1
            r_buf[(sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :] = jnp.broadcast_to(rq1, (8, 128))
            q_mat[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (qu1 * gq1).astype(jnp.bfloat16)

        for sb_i, sb_off in ((0, 0), (1, 128)):
            k_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128], 0, 1)
            k0 = k_t[0:64, :].astype(jnp.float32)
            rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
            ku0 = k0 * rk0
            ku_buf[sb_off : sb_off + 64, :] = ku0
            r_buf[(4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :] = jnp.broadcast_to(rk0, (8, 128))
            k_mat[sb_off : sb_off + 64, 0:128] = (ku0 * gk0).astype(jnp.bfloat16)

            k1 = k_t[64:128, :].astype(jnp.float32)
            rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
            ku1 = k1 * rk1
            ku_buf[sb_off + 64 : sb_off + 128, :] = ku1
            r_buf[(5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :] = jnp.broadcast_to(rk1, (8, 128))
            k_mat[sb_off + 64 : sb_off + 128, 128:256] = (ku1 * gk1).astype(jnp.bfloat16)

        # MXU 1: S_T = k_mat^T @ q_mat
        s_buf[...] = lax.dot_general(
            k_mat[...], q_mat[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        for sb_off, h_off, h_idx, lse_sb in (
            (0, 0, h0, lse_a),
            (0, 128, h1, lse_a),
            (128, 0, h0, lse_b),
            (128, 128, h1, lse_b),
        ):
            st = s_buf[h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
            pTf = jnp.exp2(st - lse_sb[h_idx, :][None, :])
            pTf_buf[h_off : h_off + 128, sb_off : sb_off + 128] = pTf
            pT_buf[h_off : h_off + 128, sb_off : sb_off + 128] = pTf.astype(jnp.bfloat16)

        for sb_off in (0, 128):
            v_t = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128], 0, 1)
            v_mat[sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
            v_mat[sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

        # MXU 2: O_mat = v_mat @ pT_buf
        s_buf[...] = lax.dot_general(
            v_mat[...], pT_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        # G1 Gate Bwd + Zero-XLU D
        for sb_i, sb_off in ((0, 0), (1, 128)):
            g_t_bf = jnp.swapaxes(qgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128], 0, 1)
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
                do_mat[sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(jnp.bfloat16)

            ag_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(jnp.concatenate(og_halves, axis=0), 0, 1)
            dqgkv_sub[sb_off : sb_off + 128, W + c0 : W + c0 + 128] = jnp.swapaxes(
                jnp.concatenate(dg_halves, axis=0), 0, 1
            )

        # MXU 3 & 4 (concurrent dual-MXU): dV || dP_T
        do_m = do_mat[...]
        dv_buf[...] = lax.dot_general(
            do_m, pT_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        s_buf[...] = lax.dot_general(
            v_mat[...], do_m, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        for sb_off in (0, 128):
            dv0 = dv_buf[sb_off : sb_off + 64, 0:128].astype(jnp.bfloat16)
            dv1 = dv_buf[sb_off + 64 : sb_off + 128, 128:256].astype(jnp.bfloat16)
            dqgkv_sub[sb_off : sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128] = jnp.swapaxes(
                jnp.concatenate([dv0, dv1], axis=0), 0, 1
            )

        # Zero-Spill Half-Quadrant dS_T
        for sb_off, h_off, h_idx, d_slot in (
            (0, 0, h0, 0),
            (0, 128, h1, 8),
            (128, 0, h0, 16),
            (128, 128, h1, 24),
        ):
            D_8 = D_buf[d_slot : d_slot + 8, :]
            for half in (0, 64):
                p_h = pTf_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                dp_h = s_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                ds_h = p_h * (dp_h.reshape(8, 8, 128) - D_8[None, :, :]).reshape(64, 128)
                dssum_acc[l_loc, h_idx, half : half + 64, :] = dssum_acc[l_loc, h_idx, half : half + 64, :] + ds_h
                pT_buf[h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (ds_h * 0.125).astype(jnp.bfloat16)

        # MXU 5 & 6 (concurrent dual-MXU): dQ_n || dK_n
        dsT_m = pT_buf[...]
        s_buf[...] = lax.dot_general(
            k_mat[...], dsT_m, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        dv_buf[...] = lax.dot_general(
            q_mat[...], dsT_m, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )

        # Zero-XLU QK-RMSNorm Backward
        for sb_i, sb_off in ((0, 0), (1, 128)):
            dqn0 = s_buf[sb_off : sb_off + 64, sb_off : sb_off + 128]
            qu0 = qu_buf[sb_off : sb_off + 64, :]
            dgqt_acc[l_loc, c0 : c0 + 64, :] = dgqt_acc[l_loc, c0 : c0 + 64, :] + dqn0 * qu0
            dqx0 = dqn0 * gq0
            qdot0 = jnp.sum(dqx0 * qu0, axis=0, keepdims=True) * inv64
            rq0_8 = r_buf[(sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :]
            dq0 = ((dqx0 - qu0 * qdot0).reshape(8, 8, 128) * rq0_8[None, :, :]).reshape(64, 128).astype(jnp.bfloat16)

            dqn1 = s_buf[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
            qu1 = qu_buf[sb_off + 64 : sb_off + 128, :]
            dgqt_acc[l_loc, c0 + 64 : c0 + 128, :] = dgqt_acc[l_loc, c0 + 64 : c0 + 128, :] + dqn1 * qu1
            dqx1 = dqn1 * gq1
            qdot1 = jnp.sum(dqx1 * qu1, axis=0, keepdims=True) * inv64
            rq1_8 = r_buf[(sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :]
            dq1 = ((dqx1 - qu1 * qdot1).reshape(8, 8, 128) * rq1_8[None, :, :]).reshape(64, 128).astype(jnp.bfloat16)

            dqgkv_sub[sb_off : sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                jnp.concatenate([dq0, dq1], axis=0), 0, 1
            )

            dkn0 = dv_buf[sb_off : sb_off + 64, 0:128]
            ku0 = ku_buf[sb_off : sb_off + 64, :]
            dgkt_acc[l_loc, c0 : c0 + 64, :] = dgkt_acc[l_loc, c0 : c0 + 64, :] + dkn0 * ku0
            dkx0 = dkn0 * gk0
            kdot0 = jnp.sum(dkx0 * ku0, axis=0, keepdims=True) * inv64
            rk0_8 = r_buf[(4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :]
            dk0 = ((dkx0 - ku0 * kdot0).reshape(8, 8, 128) * rk0_8[None, :, :]).reshape(64, 128).astype(jnp.bfloat16)

            dkn1 = dv_buf[sb_off + 64 : sb_off + 128, 128:256]
            ku1 = ku_buf[sb_off + 64 : sb_off + 128, :]
            dgkt_acc[l_loc, c0 + 64 : c0 + 128, :] = dgkt_acc[l_loc, c0 + 64 : c0 + 128, :] + dkn1 * ku1
            dkx1 = dkn1 * gk1
            kdot1 = jnp.sum(dkx1 * ku1, axis=0, keepdims=True) * inv64
            rk1_8 = r_buf[(5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :]
            dk1 = ((dkx1 - ku1 * kdot1).reshape(8, 8, 128) * rk1_8[None, :, :]).reshape(64, 128).astype(jnp.bfloat16)

            dqgkv_sub[sb_off : sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128] = jnp.swapaxes(
                jnp.concatenate([dk0, dk1], axis=0), 0, 1
            )

    # w_o & w_qgkv backward
    dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
        dy_s, ag_sub[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dqgkv_s = dqgkv_sub[...]
    dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
        ln_s, dqgkv_s, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dln_sub[...] = lax.dot_general(
        dqgkv_s, wqgkv_l, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    _ar_rmsnorm_bwd_accum_256(
        src_refs, d_dsts, r_base, q_8w_f, g_8w_f,
        dln_sub, xin_sub, dxin_sub, meta_buf,
        dqar_acc, q_slot, dgpa_acc, l_loc, W=W,
    )


# ---------------------------------------------------------------------------
# Stage 0 Forward (L0..L2) & Stage 1 Forward (L3..L5 + sub_fin + final_norm)
# ---------------------------------------------------------------------------

def _stage0_fwd_pallas(
    r0_pad: jax.Array,  # [n_sb*128, W] bf16
    wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gqt_0, gkt_0, gpf_0, qar_0, bht_0,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = ((H + 7) // 8) * 8

    def _kernel(
        r0_ref, wqgkv_r, wo_r, wgu_r, wdn_r, gpa_r, gqt_r, gkt_r, gpf_r, qar_r, bht_r,
        r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, lse_out,
        r4_buf, cur_buf, xin_32, ln_sub, qgkv_sub, ag_sub, gu_sub, act_sub,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_2sb_zero_blocks(q_mat, k_mat, v_mat)

        # Schedule for Stage 0 (L0, L1, L2):
        # L0: sub0 [r0] skip=F -> r1 (cur); sub1 [r0, cur] skip=T -> r2 (cur)
        # L1: sub2 [r0, cur] skip=T -> r3 (cur); sub3 [r0, cur] skip=T -> r4 (r4_buf)
        # L2: sub4 [r0, r4] skip=F -> r5 (cur); sub5 [r0, r4, cur] skip=T -> r6 (cur)
        sched = (
            ((r0_ref,), False, r1_out, (r0_ref, cur_buf), r2_out, cur_buf),
            ((r0_ref, cur_buf), True, r3_out, (r0_ref, cur_buf), r4_out, r4_buf),
            ((r0_ref, r4_buf), False, r5_out, (r0_ref, r4_buf, cur_buf), r6_out, cur_buf),
        )

        for l_loc in range(3):
            srcs_a, skip_a, out_a, srcs_f, out_f, dst_f_buf = sched[l_loc]
            qa = qar_r[2 * l_loc, :, :].astype(jnp.float32)
            gpa = gpa_r[l_loc, :, :].astype(jnp.float32)
            qf = qar_r[2 * l_loc + 1, :, :].astype(jnp.float32)
            gpf = gpf_r[l_loc, :, :].astype(jnp.float32)
            wqgkv_l = wqgkv_r[l_loc, :, :]
            wo_l = wo_r[l_loc, :, :]
            wgu_l = wgu_r[l_loc, :, :]
            wdn_l = wdn_r[l_loc, :, :]

            # Attention sublayer over n_pairs_sb x 256 rows
            for pair_sb in range(n_pairs_sb):
                r_base = pair_sb * 256
                sb_a = 2 * pair_sb
                sb_b = sb_a + 1
                _ar_rmsnorm_fwd_256(srcs_a, r_base, qa, gpa, xin_32, ln_sub, W=W, eps=eps)
                qgkv_sub[...] = lax.dot_general(
                    ln_sub[...], wqgkv_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                _attn_2sb_fwd_256(
                    qgkv_sub, gqt_r, gkt_r, bht_r, l_loc, ag_sub, lse_out, sb_a, sb_b,
                    q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, eps=eps,
                )
                delta_a = lax.dot_general(
                    ag_sub[...], wo_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                if skip_a:
                    res_a = (cur_buf[r_base : r_base + 256, :].astype(jnp.float32) + delta_a).astype(jnp.bfloat16)
                else:
                    res_a = delta_a.astype(jnp.bfloat16)
                cur_buf[r_base : r_base + 256, :] = res_a
                out_a[r_base : r_base + 256, :] = res_a

            # FFN sublayer over n_pairs_sb x 256 rows
            for pair_sb in range(n_pairs_sb):
                r_base = pair_sb * 256
                _ar_rmsnorm_fwd_256(srcs_f, r_base, qf, gpf, xin_32, ln_sub, W=W, eps=eps)
                delta_f = _ffn_fwd_256(ln_sub, wgu_l, wdn_l, gu_sub, act_sub, F=F)
                res_f = (cur_buf[r_base : r_base + 256, :].astype(jnp.float32) + delta_f).astype(jnp.bfloat16)
                dst_f_buf[r_base : r_base + 256, :] = res_f
                out_f[r_base : r_base + 256, :] = res_f

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, 3, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((m_tile, W), jnp.bfloat16),      # r4_buf
            pltpu.VMEM((m_tile, W), jnp.bfloat16),      # cur_buf
            pltpu.VMEM((32, W), jnp.float32),           # xin_32
            pltpu.VMEM((256, W), jnp.bfloat16),         # ln_sub
            pltpu.VMEM((256, 4 * W), jnp.bfloat16),     # qgkv_sub
            pltpu.VMEM((256, W), jnp.bfloat16),         # ag_sub
            pltpu.VMEM((256, 2 * F), jnp.bfloat16),     # gu_sub
            pltpu.VMEM((256, F), jnp.bfloat16),         # act_sub
            pltpu.VMEM((256, 256), jnp.bfloat16),       # q_mat
            pltpu.VMEM((256, 256), jnp.bfloat16),       # k_mat
            pltpu.VMEM((256, 256), jnp.bfloat16),       # v_mat
            pltpu.VMEM((256, 256), jnp.float32),        # s_buf
            pltpu.VMEM((256, 256), jnp.bfloat16),       # pT_buf
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(r0_pad, wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gqt_0, gkt_0, gpf_0, qar_0, bht_0)


def _stage1_fwd_pallas(
    r0_pad, r4_pad, r6_pad,
    wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gqt_1, gkt_1, gpf_1, qar_1, gfin, bht_1,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = ((H + 7) // 8) * 8

    def _kernel(
        r0_ref, r4_ref, r6_ref,
        wqgkv_r, wo_r, wgu_r, wdn_r, gpa_r, gqt_r, gkt_r, gpf_r, qar_r, gfin_r, bht_r,
        r7_out, r8_out, r9_out, r10_out, r11_out, r12_out, enc_out, lse_out,
        r8_buf, cur_buf, xin_32, ln_sub, qgkv_sub, ag_sub, gu_sub, act_sub,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_2sb_zero_blocks(q_mat, k_mat, v_mat)
        cur_buf[...] = r6_ref[...]

        # Schedule for Stage 1 (L3, L4, L5 + sub_fin + final_norm):
        # L3: sub6 [r0, r4, cur(r6)] skip=T -> r7 (cur); sub7 [r0, r4, cur(r7)] skip=T -> r8 (r8_buf)
        # L4: sub8 [r0, r4, r8] skip=F -> r9 (cur); sub9 [r0, r4, r8, cur(r9)] skip=T -> r10 (cur)
        # L5: sub10 [r0, r4, r8, cur(r10)] skip=T -> r11 (cur); sub11 [r0, r4, r8, cur(r11)] skip=T -> r12 (cur)
        # fin: sub12 [r0, r4, r8, cur(r12)] + final_norm -> enc_out
        sched = (
            ((r0_ref, r4_ref, cur_buf), True, r7_out, (r0_ref, r4_ref, cur_buf), r8_out, r8_buf),
            ((r0_ref, r4_ref, r8_buf), False, r9_out, (r0_ref, r4_ref, r8_buf, cur_buf), r10_out, cur_buf),
            ((r0_ref, r4_ref, r8_buf, cur_buf), True, r11_out, (r0_ref, r4_ref, r8_buf, cur_buf), r12_out, cur_buf),
        )

        for l_loc in range(3):
            srcs_a, skip_a, out_a, srcs_f, out_f, dst_f_buf = sched[l_loc]
            qa = qar_r[2 * l_loc, :, :].astype(jnp.float32)
            gpa = gpa_r[l_loc, :, :].astype(jnp.float32)
            qf = qar_r[2 * l_loc + 1, :, :].astype(jnp.float32)
            gpf = gpf_r[l_loc, :, :].astype(jnp.float32)
            wqgkv_l = wqgkv_r[l_loc, :, :]
            wo_l = wo_r[l_loc, :, :]
            wgu_l = wgu_r[l_loc, :, :]
            wdn_l = wdn_r[l_loc, :, :]

            for pair_sb in range(n_pairs_sb):
                r_base = pair_sb * 256
                sb_a = 2 * pair_sb
                sb_b = sb_a + 1
                _ar_rmsnorm_fwd_256(srcs_a, r_base, qa, gpa, xin_32, ln_sub, W=W, eps=eps)
                qgkv_sub[...] = lax.dot_general(
                    ln_sub[...], wqgkv_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                _attn_2sb_fwd_256(
                    qgkv_sub, gqt_r, gkt_r, bht_r, l_loc, ag_sub, lse_out, sb_a, sb_b,
                    q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, eps=eps,
                )
                delta_a = lax.dot_general(
                    ag_sub[...], wo_l, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                if skip_a:
                    res_a = (cur_buf[r_base : r_base + 256, :].astype(jnp.float32) + delta_a).astype(jnp.bfloat16)
                else:
                    res_a = delta_a.astype(jnp.bfloat16)
                cur_buf[r_base : r_base + 256, :] = res_a
                out_a[r_base : r_base + 256, :] = res_a

            for pair_sb in range(n_pairs_sb):
                r_base = pair_sb * 256
                _ar_rmsnorm_fwd_256(srcs_f, r_base, qf, gpf, xin_32, ln_sub, W=W, eps=eps)
                delta_f = _ffn_fwd_256(ln_sub, wgu_l, wdn_l, gu_sub, act_sub, F=F)
                res_f = (cur_buf[r_base : r_base + 256, :].astype(jnp.float32) + delta_f).astype(jnp.bfloat16)
                dst_f_buf[r_base : r_base + 256, :] = res_f
                out_f[r_base : r_base + 256, :] = res_f

        # Fused sub_fin (sub=12) + final_norm -> enc_out!
        q_fin = qar_r[6, :, :].astype(jnp.float32)
        g_fin = gfin_r[...].astype(jnp.float32)
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _ar_rmsnorm_fwd_256(
                (r0_ref, r4_ref, r8_buf, cur_buf), r_base, q_fin, g_fin, xin_32, enc_out,
                W=W, eps=eps, out_base=r_base,
            )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, 3, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((7, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((m_tile, W), jnp.bfloat16),      # r8_buf
            pltpu.VMEM((m_tile, W), jnp.bfloat16),      # cur_buf
            pltpu.VMEM((32, W), jnp.float32),           # xin_32
            pltpu.VMEM((256, W), jnp.bfloat16),         # ln_sub
            pltpu.VMEM((256, 4 * W), jnp.bfloat16),     # qgkv_sub
            pltpu.VMEM((256, W), jnp.bfloat16),         # ag_sub
            pltpu.VMEM((256, 2 * F), jnp.bfloat16),     # gu_sub
            pltpu.VMEM((256, F), jnp.bfloat16),         # act_sub
            pltpu.VMEM((256, 256), jnp.bfloat16),       # q_mat
            pltpu.VMEM((256, 256), jnp.bfloat16),       # k_mat
            pltpu.VMEM((256, 256), jnp.bfloat16),       # v_mat
            pltpu.VMEM((256, 256), jnp.float32),        # s_buf
            pltpu.VMEM((256, 256), jnp.bfloat16),       # pT_buf
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(
        r0_pad, r4_pad, r6_pad,
        wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gqt_1, gkt_1, gpf_1, qar_1, gfin, bht_1,
    )


# ---------------------------------------------------------------------------
# Stage 1 Backward (final_norm + sub_fin + L5..L3) & Stage 0 Backward (L2..L0)
# ---------------------------------------------------------------------------

def _stage1_bwd_pallas(
    r0_pad, r4_pad, r6_pad, r7_pad, r8_pad, r9_pad, r10_pad, r11_pad, r12_pad,
    d_enc_pad, lse_345,
    wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gqt_1, gkt_1, gpf_1, qar_1, gfin, bht_1,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = lse_345.shape[2]

    def _bwd_kernel(
        r0_r, r4_r, r6_r, r7_r, r8_r, r9_r, r10_r, r11_r, r12_r,
        denc_r, lse_r,
        wqgkv_r, wo_r, wgu_r, wdn_r, gpa_r, gqt_r, gkt_r, gpf_r, qar_r, gfin_r, bht_r,
        dr0_out, dr4_out, dr6_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_out, dgqt_out, dgkt_out, dgpf_out, dqar_out, dgfin_out, dssum_out,
        # VMEM scratch: dW accums (single-buffered, flushed via async_copy to HBM!)
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_acc, dgqt_acc, dgkt_acc, dgpf_acc, dqar_acc, dgfin_acc, dssum_acc,
        # VMEM scratch: per-tile d_res accumulators (ZERO XLA fan-in RMW passes!)
        dr0_acc, dr4_acc, dr8_acc, dcur_acc,
        # VMEM scratch: m_sub=256 working buffers (shared across L5, L4, L3!)
        xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub,
        gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
        qu_buf, ku_buf, r_buf, D_buf, meta_buf, dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((3, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((3, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((3, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((3, W, F), dtype=jnp.float32)
            dgpa_acc[...] = jnp.zeros((3, 8, W), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgpf_acc[...] = jnp.zeros((3, 8, W), dtype=jnp.float32)
            dqar_acc[...] = jnp.zeros((7, 8, W), dtype=jnp.float32)
            dgfin_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((3, H, 128, 128), dtype=jnp.float32)
            _init_2sb_zero_blocks(q_mat, k_mat, v_mat, do_mat)

        tok_ok_96 = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32)[:, None], (32, 128)) < 21

        # 0. Fused sub_fin (sub=12) + final_norm backward (with fused 117/128 pad mask on d_enc!)
        q_fin = qar_r[6, :, :].astype(jnp.float32)
        g_fin = gfin_r[...].astype(jnp.float32)
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            for r_off in range(0, 256, 32):
                r_abs = r_base + r_off
                need_mask = (r_off % 128) == 96
                for c in range(0, W, 128):
                    de_c = denc_r[r_abs : r_abs + 32, c : c + 128].astype(jnp.float32)
                    if need_mask:
                        de_c = jnp.where(tok_ok_96, de_c, 0.0)
                    dln_sub[r_off : r_off + 32, c : c + 128] = de_c
            _ar_rmsnorm_recomp_256(
                (r0_r, r4_r, r8_r, r12_r), r_base, q_fin, g_fin, xin_sub, None, meta_buf, W=W, eps=eps
            )
            _ar_rmsnorm_bwd_accum_256(
                (r0_r, r4_r, r8_r, r12_r),
                ((dr0_acc, True), (dr4_acc, True), (dr8_acc, True), (dcur_acc, True)),
                r_base, q_fin, g_fin, dln_sub, xin_sub, dxin_sub, meta_buf,
                dqar_acc, 6, dgfin_acc, None, W=W,
            )

        # 1. Layer 5 (l_loc=2): L5f (sub=11) -> L5a (sub=10)
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _ffn_bwd_sublayer_256(
                (r0_r, r4_r, r8_r, r11_r),
                ((dr0_acc, False), (dr4_acc, False), (dr8_acc, False), (dcur_acc, False)),
                dcur_acc, r_base, 2, 5,
                qar_r, gpf_r, wgu_r, wdn_r, dqar_acc, dgpf_acc, dwgu_t_acc, dwdn_acc,
                xin_sub, ln_sub, dy_sub, gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub, meta_buf,
                W=W, F=F, eps=eps,
            )
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _attn_bwd_sublayer_256(
                (r0_r, r4_r, r8_r, r10_r),
                ((dr0_acc, False), (dr4_acc, False), (dr8_acc, False), (dcur_acc, False)),
                dcur_acc, lse_r, r_base, 2 * pair_sb, 2 * pair_sb + 1, 2, 4,
                qar_r, gpa_r, wqgkv_r, gqt_r, gkt_r, bht_r, wo_r,
                dqar_acc, dgpa_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
                xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub, dln_sub, dxin_sub,
                q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
                qu_buf, ku_buf, r_buf, D_buf, meta_buf,
                W=W, H=H, eps=eps,
            )

        # 2. Layer 4 (l_loc=1): L4f (sub=9) -> L4a (sub=8, add_skip=False) -> promote dr8_acc to dcur_acc!
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _ffn_bwd_sublayer_256(
                (r0_r, r4_r, r8_r, r9_r),
                ((dr0_acc, False), (dr4_acc, False), (dr8_acc, False), (dcur_acc, False)),
                dcur_acc, r_base, 1, 3,
                qar_r, gpf_r, wgu_r, wdn_r, dqar_acc, dgpf_acc, dwgu_t_acc, dwdn_acc,
                xin_sub, ln_sub, dy_sub, gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub, meta_buf,
                W=W, F=F, eps=eps,
            )
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _attn_bwd_sublayer_256(
                (r0_r, r4_r, r8_r),
                ((dr0_acc, False), (dr4_acc, False), (dr8_acc, False)),
                dcur_acc, lse_r, r_base, 2 * pair_sb, 2 * pair_sb + 1, 1, 2,
                qar_r, gpa_r, wqgkv_r, gqt_r, gkt_r, bht_r, wo_r,
                dqar_acc, dgpa_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
                xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub, dln_sub, dxin_sub,
                q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
                qu_buf, ku_buf, r_buf, D_buf, meta_buf,
                W=W, H=H, eps=eps,
            )
        # All consumers of r8 (sub=12,11,10,9,8) are complete -> dcur = dr8!
        dcur_acc[...] = dr8_acc[...]

        # 3. Layer 3 (l_loc=0): L3f (sub=7) -> L3a (sub=6)
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _ffn_bwd_sublayer_256(
                (r0_r, r4_r, r7_r),
                ((dr0_acc, False), (dr4_acc, False), (dcur_acc, False)),
                dcur_acc, r_base, 0, 1,
                qar_r, gpf_r, wgu_r, wdn_r, dqar_acc, dgpf_acc, dwgu_t_acc, dwdn_acc,
                xin_sub, ln_sub, dy_sub, gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub, meta_buf,
                W=W, F=F, eps=eps,
            )
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _attn_bwd_sublayer_256(
                (r0_r, r4_r, r6_r),
                ((dr0_acc, False), (dr4_acc, False), (dcur_acc, False)),
                dcur_acc, lse_r, r_base, 2 * pair_sb, 2 * pair_sb + 1, 0, 0,
                qar_r, gpa_r, wqgkv_r, gqt_r, gkt_r, bht_r, wo_r,
                dqar_acc, dgpa_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
                xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub, dln_sub, dxin_sub,
                q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
                qu_buf, ku_buf, r_buf, D_buf, meta_buf,
                W=W, H=H, eps=eps,
            )

        # Emit ONLY 3 boundary gradients (dr0_s1, dr4_s1, dr6) to HBM!
        dr0_out[...] = dr0_acc[...].astype(jnp.bfloat16)
        dr4_out[...] = dr4_acc[...].astype(jnp.bfloat16)
        dr6_out[...] = dcur_acc[...].astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            for src_r, dst_r in (
                (dwqgkv_t_acc, dwqgkv_t_out),
                (dwo_acc, dwo_out),
                (dwgu_t_acc, dwgu_t_out),
                (dwdn_acc, dwdn_out),
                (dgpa_acc, dgpa_out),
                (dgqt_acc, dgqt_out),
                (dgkt_acc, dgkt_out),
                (dgpf_acc, dgpf_out),
                (dqar_acc, dqar_out),
                (dgfin_acc, dgfin_out),
                (dssum_acc, dssum_out),
            ):
                cp = pltpu.make_async_copy(src_r, dst_r, dma_sem)
                cp.start()
                cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((3, W, 4 * W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 2 * F), jnp.float32),
            jax.ShapeDtypeStruct((3, W, F), jnp.float32),
            jax.ShapeDtypeStruct((3, 8, W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, 8, W), jnp.float32),
            jax.ShapeDtypeStruct((7, 8, W), jnp.float32),
            jax.ShapeDtypeStruct((8, W), jnp.float32),
            jax.ShapeDtypeStruct((3, H, 128, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            *[pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(10)],  # r0,r4,r6..r12, d_enc
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((7, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(11)],
        ),
        scratch_shapes=(
            # 3-layer FP32 dW accums (24.35 MiB, zero duplicate output VMEM!)
            pltpu.VMEM((3, W, 4 * W), jnp.float32),
            pltpu.VMEM((3, W, W), jnp.float32),
            pltpu.VMEM((3, W, 2 * F), jnp.float32),
            pltpu.VMEM((3, W, F), jnp.float32),
            pltpu.VMEM((3, 8, W), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, 8, W), jnp.float32),
            pltpu.VMEM((7, 8, W), jnp.float32),
            pltpu.VMEM((8, W), jnp.float32),
            pltpu.VMEM((3, H, 128, 128), jnp.float32),
            # Per-tile d_res accumulators (3.00 MiB for m_tile=512)
            pltpu.VMEM((m_tile, W), jnp.float32),
            pltpu.VMEM((m_tile, W), jnp.float32),
            pltpu.VMEM((m_tile, W), jnp.float32),
            pltpu.VMEM((m_tile, W), jnp.float32),
            # Shared m_sub=256 working scratch (9.37 MiB)
            pltpu.VMEM((256, W), jnp.float32),         # xin_sub
            pltpu.VMEM((256, W), jnp.bfloat16),        # ln_sub
            pltpu.VMEM((256, W), jnp.bfloat16),        # dy_sub
            pltpu.VMEM((256, 4 * W), jnp.bfloat16),    # qgkv_sub
            pltpu.VMEM((256, W), jnp.bfloat16),        # ag_sub
            pltpu.VMEM((256, W), jnp.bfloat16),        # dog_sub
            pltpu.VMEM((256, 4 * W), jnp.bfloat16),    # dqgkv_sub
            pltpu.VMEM((256, 2 * F), jnp.bfloat16),    # gu_sub
            pltpu.VMEM((256, F), jnp.bfloat16),        # act_sub
            pltpu.VMEM((256, F), jnp.float32),         # dact_sub
            pltpu.VMEM((256, 2 * F), jnp.bfloat16),    # dgu_sub
            pltpu.VMEM((256, W), jnp.float32),         # dln_sub
            pltpu.VMEM((256, W), jnp.float32),         # dxin_sub
            pltpu.VMEM((256, 256), jnp.bfloat16),      # q_mat
            pltpu.VMEM((256, 256), jnp.bfloat16),      # k_mat
            pltpu.VMEM((256, 256), jnp.bfloat16),      # v_mat
            pltpu.VMEM((256, 256), jnp.bfloat16),      # do_mat
            pltpu.VMEM((256, 256), jnp.float32),       # s_buf
            pltpu.VMEM((256, 256), jnp.float32),       # dv_buf
            pltpu.VMEM((256, 256), jnp.float32),       # pTf_buf
            pltpu.VMEM((256, 256), jnp.bfloat16),      # pT_buf
            pltpu.VMEM((256, 128), jnp.float32),       # qu_buf
            pltpu.VMEM((256, 128), jnp.float32),       # ku_buf
            pltpu.VMEM((64, 128), jnp.float32),        # r_buf
            pltpu.VMEM((32, 128), jnp.float32),        # D_buf
            pltpu.VMEM((13, 256, 128), jnp.float32),   # meta_buf
            pltpu.SemaphoreType.DMA,
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(
        r0_pad, r4_pad, r6_pad, r7_pad, r8_pad, r9_pad, r10_pad, r11_pad, r12_pad,
        d_enc_pad, lse_345,
        wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gqt_1, gkt_1, gpf_1, qar_1, gfin, bht_1,
    )


def _stage0_bwd_pallas(
    r0_pad, r1_pad, r2_pad, r3_pad, r4_pad, r5_pad,
    dr0_s1_pad, dr4_s1_pad, dr6_pad, lse_012,
    wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gqt_0, gkt_0, gpf_0, qar_0, bht_0,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = lse_012.shape[2]

    def _bwd_kernel(
        r0_r, r1_r, r2_r, r3_r, r4_r, r5_r,
        dr0_s1_r, dr4_s1_r, dr6_r, lse_r,
        wqgkv_r, wo_r, wgu_r, wdn_r, gpa_r, gqt_r, gkt_r, gpf_r, qar_r, bht_r,
        dr0_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_out, dgqt_out, dgkt_out, dgpf_out, dqar_out, dssum_out,
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_acc, dgqt_acc, dgkt_acc, dgpf_acc, dqar_acc, dssum_acc,
        dr0_acc, dr4_acc, dcur_acc,
        xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub,
        gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
        qu_buf, ku_buf, r_buf, D_buf, meta_buf, dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((3, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((3, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((3, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((3, W, F), dtype=jnp.float32)
            dgpa_acc[...] = jnp.zeros((3, 8, W), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgpf_acc[...] = jnp.zeros((3, 8, W), dtype=jnp.float32)
            dqar_acc[...] = jnp.zeros((6, 8, W), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((3, H, 128, 128), dtype=jnp.float32)
            _init_2sb_zero_blocks(q_mat, k_mat, v_mat, do_mat)

        # Initialize VMEM d_res directly from Stage 1 Bwd boundary outputs (ZERO XLA adds!)
        dr0_acc[...] = dr0_s1_r[...].astype(jnp.float32)
        dr4_acc[...] = dr4_s1_r[...].astype(jnp.float32)
        dcur_acc[...] = dr6_r[...].astype(jnp.float32)

        # 1. Layer 2 (l_loc=2): L2f (sub=5) -> L2a (sub=4, add_skip=False) -> promote dr4_acc to dcur_acc!
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _ffn_bwd_sublayer_256(
                (r0_r, r4_r, r5_r),
                ((dr0_acc, False), (dr4_acc, False), (dcur_acc, False)),
                dcur_acc, r_base, 2, 5,
                qar_r, gpf_r, wgu_r, wdn_r, dqar_acc, dgpf_acc, dwgu_t_acc, dwdn_acc,
                xin_sub, ln_sub, dy_sub, gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub, meta_buf,
                W=W, F=F, eps=eps,
            )
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _attn_bwd_sublayer_256(
                (r0_r, r4_r),
                ((dr0_acc, False), (dr4_acc, False)),
                dcur_acc, lse_r, r_base, 2 * pair_sb, 2 * pair_sb + 1, 2, 4,
                qar_r, gpa_r, wqgkv_r, gqt_r, gkt_r, bht_r, wo_r,
                dqar_acc, dgpa_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
                xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub, dln_sub, dxin_sub,
                q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
                qu_buf, ku_buf, r_buf, D_buf, meta_buf,
                W=W, H=H, eps=eps,
            )
        # All consumers of r4 (sub=12..4) are complete -> dcur = dr4!
        dcur_acc[...] = dr4_acc[...]

        # 2. Layer 1 (l_loc=1): L1f (sub=3) -> L1a (sub=2)
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _ffn_bwd_sublayer_256(
                (r0_r, r3_r),
                ((dr0_acc, False), (dcur_acc, False)),
                dcur_acc, r_base, 1, 3,
                qar_r, gpf_r, wgu_r, wdn_r, dqar_acc, dgpf_acc, dwgu_t_acc, dwdn_acc,
                xin_sub, ln_sub, dy_sub, gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub, meta_buf,
                W=W, F=F, eps=eps,
            )
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _attn_bwd_sublayer_256(
                (r0_r, r2_r),
                ((dr0_acc, False), (dcur_acc, False)),
                dcur_acc, lse_r, r_base, 2 * pair_sb, 2 * pair_sb + 1, 1, 2,
                qar_r, gpa_r, wqgkv_r, gqt_r, gkt_r, bht_r, wo_r,
                dqar_acc, dgpa_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
                xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub, dln_sub, dxin_sub,
                q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
                qu_buf, ku_buf, r_buf, D_buf, meta_buf,
                W=W, H=H, eps=eps,
            )

        # 3. Layer 0 (l_loc=0): L0f (sub=1) -> L0a (sub=0, M=1, add_skip=False)
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _ffn_bwd_sublayer_256(
                (r0_r, r1_r),
                ((dr0_acc, False), (dcur_acc, False)),
                dcur_acc, r_base, 0, 1,
                qar_r, gpf_r, wgu_r, wdn_r, dqar_acc, dgpf_acc, dwgu_t_acc, dwdn_acc,
                xin_sub, ln_sub, dy_sub, gu_sub, act_sub, dact_sub, dgu_sub, dln_sub, dxin_sub, meta_buf,
                W=W, F=F, eps=eps,
            )
        for pair_sb in range(n_pairs_sb):
            r_base = pair_sb * 256
            _attn_bwd_sublayer_256(
                (r0_r,),
                ((dr0_acc, False),),
                dcur_acc, lse_r, r_base, 2 * pair_sb, 2 * pair_sb + 1, 0, 0,
                qar_r, gpa_r, wqgkv_r, gqt_r, gkt_r, bht_r, wo_r,
                dqar_acc, dgpa_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
                xin_sub, ln_sub, dy_sub, qgkv_sub, ag_sub, dog_sub, dqgkv_sub, dln_sub, dxin_sub,
                q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
                qu_buf, ku_buf, r_buf, D_buf, meta_buf,
                W=W, H=H, eps=eps,
            )

        dr0_out[...] = dr0_acc[...].astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            for src_r, dst_r in (
                (dwqgkv_t_acc, dwqgkv_t_out),
                (dwo_acc, dwo_out),
                (dwgu_t_acc, dwgu_t_out),
                (dwdn_acc, dwdn_out),
                (dgpa_acc, dgpa_out),
                (dgqt_acc, dgqt_out),
                (dgkt_acc, dgkt_out),
                (dgpf_acc, dgpf_out),
                (dqar_acc, dqar_out),
                (dssum_acc, dssum_out),
            ):
                cp = pltpu.make_async_copy(src_r, dst_r, dma_sem)
                cp.start()
                cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((3, W, 4 * W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 2 * F), jnp.float32),
            jax.ShapeDtypeStruct((3, W, F), jnp.float32),
            jax.ShapeDtypeStruct((3, 8, W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, 8, W), jnp.float32),
            jax.ShapeDtypeStruct((6, 8, W), jnp.float32),
            jax.ShapeDtypeStruct((3, H, 128, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            *[pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(9)],  # r0..r5, dr0_s1, dr4_s1, dr6
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(10)],
        ),
        scratch_shapes=(
            # 3-layer FP32 dW accums (24.30 MiB)
            pltpu.VMEM((3, W, 4 * W), jnp.float32),
            pltpu.VMEM((3, W, W), jnp.float32),
            pltpu.VMEM((3, W, 2 * F), jnp.float32),
            pltpu.VMEM((3, W, F), jnp.float32),
            pltpu.VMEM((3, 8, W), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, 8, W), jnp.float32),
            pltpu.VMEM((6, 8, W), jnp.float32),
            pltpu.VMEM((3, H, 128, 128), jnp.float32),
            # Per-tile d_res accumulators (2.25 MiB for m_tile=512)
            pltpu.VMEM((m_tile, W), jnp.float32),
            pltpu.VMEM((m_tile, W), jnp.float32),
            pltpu.VMEM((m_tile, W), jnp.float32),
            # Shared m_sub=256 working scratch (9.00 MiB, n_meta=10 for M<=3)
            pltpu.VMEM((256, W), jnp.float32),
            pltpu.VMEM((256, W), jnp.bfloat16),
            pltpu.VMEM((256, W), jnp.bfloat16),
            pltpu.VMEM((256, 4 * W), jnp.bfloat16),
            pltpu.VMEM((256, W), jnp.bfloat16),
            pltpu.VMEM((256, W), jnp.bfloat16),
            pltpu.VMEM((256, 4 * W), jnp.bfloat16),
            pltpu.VMEM((256, 2 * F), jnp.bfloat16),
            pltpu.VMEM((256, F), jnp.bfloat16),
            pltpu.VMEM((256, F), jnp.float32),
            pltpu.VMEM((256, 2 * F), jnp.bfloat16),
            pltpu.VMEM((256, W), jnp.float32),
            pltpu.VMEM((256, W), jnp.float32),
            pltpu.VMEM((256, 256), jnp.bfloat16),
            pltpu.VMEM((256, 256), jnp.bfloat16),
            pltpu.VMEM((256, 256), jnp.bfloat16),
            pltpu.VMEM((256, 256), jnp.bfloat16),
            pltpu.VMEM((256, 256), jnp.float32),
            pltpu.VMEM((256, 256), jnp.float32),
            pltpu.VMEM((256, 256), jnp.float32),
            pltpu.VMEM((256, 256), jnp.bfloat16),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((256, 128), jnp.float32),
            pltpu.VMEM((64, 128), jnp.float32),
            pltpu.VMEM((32, 128), jnp.float32),
            pltpu.VMEM((10, 256, 128), jnp.float32),
            pltpu.SemaphoreType.DMA,
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(
        r0_pad, r1_pad, r2_pad, r3_pad, r4_pad, r5_pad,
        dr0_s1_pad, dr4_s1_pad, dr6_pad, lse_012,
        wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gqt_0, gkt_0, gpf_0, qar_0, bht_0,
    )


# ---------------------------------------------------------------------------
# Unified @jax.custom_vjp Wrapper (2x3L Fwd+Bwd, ZERO inter-stage XLA adds!)
# ---------------------------------------------------------------------------

def make_backbone_vert_train_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build Wave-7 Rank 2 2x3L vertical training backbone operator (depth=6, Block-AttnRes)."""
    _, mask_128_np, e128_oh_np, e39_oh_np = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_bf16 = jnp.asarray(e128_oh_np, dtype=jnp.bfloat16)  # [16, 16384]
    e39_oh_f32 = jnp.asarray(e39_oh_np, dtype=jnp.float32)      # [1521, 16]

    def _expand_b3_T(bg3: jax.Array, H: int) -> jax.Array:
        # bg3: [3, H, 16] -> [3, H, 128_key, 128_query] f32
        b_128 = (
            lax.dot_general(
                bg3.reshape(3 * H, 16).astype(jnp.bfloat16), e128_oh_bf16, (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).reshape(3, H, 128, 128)
            * jnp.float32(_LOG2E)
            + mask_128_f32[None, None, :, :]
        )
        return jnp.swapaxes(b_128, 2, 3)

    def _fold_db3_T(dssum3_T: jax.Array, H: int) -> jax.Array:
        # dssum3_T: [3, H, 128_key, 128_query] f32 -> [3, H, 16] f32
        ds_h = jnp.swapaxes(dssum3_T, 2, 3)
        d39 = (
            ds_h[:, :, 0:39, 0:39]
            + ds_h[:, :, 39:78, 39:78]
            + ds_h[:, :, 78:117, 78:117]
        )
        return lax.dot_general(
            d39.reshape(3 * H, 1521), e39_oh_f32, (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(3, H, 16)

    @partial(jax.custom_vjp, nondiff_argnums=(22, 23, 24))
    def _vert_6l_op(
        r0_sb: jax.Array,     # [n_sb, 128, W] bf16 (n_sb EVEN)
        # Stage 0 weights (L0..L2): 10 arrays
        wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
        # Stage 1 weights (L3..L5 + final_norm): 11 arrays
        wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
        H: int,
        F: int,
        eps: float,
    ) -> jax.Array:
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 2  # m_tile=256: exact M=256 MXU fill, ~52.8 MiB Stage1 Bwd VMEM, 2x smaller MLIR!
        r0_2d = r0_sb.reshape(n_sb * 128, W).astype(jnp.bfloat16)

        gpa_0_8 = jnp.broadcast_to(gpa_0.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        gqt_0 = jnp.broadcast_to(gq_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gkt_0 = jnp.broadcast_to(gk_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gpf_0_8 = jnp.broadcast_to(gpf_0.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        qar_0_8 = jnp.broadcast_to(qar_0.astype(jnp.bfloat16)[:, None, :], (6, 8, W))
        bht_0 = _expand_b3_T(bg_0, H)

        gpa_1_8 = jnp.broadcast_to(gpa_1.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        gqt_1 = jnp.broadcast_to(gq_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gkt_1 = jnp.broadcast_to(gk_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gpf_1_8 = jnp.broadcast_to(gpf_1.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        qar_1_8 = jnp.broadcast_to(qar_1.astype(jnp.bfloat16)[:, None, :], (7, 8, W))
        gfin_8 = jnp.broadcast_to(gfin.astype(jnp.bfloat16)[None, :], (8, W))
        bht_1 = _expand_b3_T(bg_1, H)

        _, _, _, r4_2d, _, r6_2d, _ = _stage0_fwd_pallas(
            r0_2d,
            wqgkv_0.astype(jnp.bfloat16), wo_0.astype(jnp.bfloat16),
            wgu_0.astype(jnp.bfloat16), wdn_0.astype(jnp.bfloat16),
            gpa_0_8, gqt_0, gkt_0, gpf_0_8, qar_0_8, bht_0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        _, _, _, _, _, _, enc_2d, _ = _stage1_fwd_pallas(
            r0_2d, r4_2d, r6_2d,
            wqgkv_1.astype(jnp.bfloat16), wo_1.astype(jnp.bfloat16),
            wgu_1.astype(jnp.bfloat16), wdn_1.astype(jnp.bfloat16),
            gpa_1_8, gqt_1, gkt_1, gpf_1_8, qar_1_8, gfin_8, bht_1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        return enc_2d.reshape(n_sb, 128, W)

    def _fwd(
        r0_sb,
        wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
        wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
        H, F, eps,
    ):
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 2  # m_tile=256: exact M=256 MXU fill, ~52.8 MiB Stage1 Bwd VMEM, 2x smaller MLIR!
        r0_2d = r0_sb.reshape(n_sb * 128, W).astype(jnp.bfloat16)

        wq0, wo0 = wqgkv_0.astype(jnp.bfloat16), wo_0.astype(jnp.bfloat16)
        wg0, wd0 = wgu_0.astype(jnp.bfloat16), wdn_0.astype(jnp.bfloat16)
        gpa_0_8 = jnp.broadcast_to(gpa_0.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        gqt_0 = jnp.broadcast_to(gq_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gkt_0 = jnp.broadcast_to(gk_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gpf_0_8 = jnp.broadcast_to(gpf_0.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        qar_0_8 = jnp.broadcast_to(qar_0.astype(jnp.bfloat16)[:, None, :], (6, 8, W))
        bht_0 = _expand_b3_T(bg_0, H)

        wq1, wo1 = wqgkv_1.astype(jnp.bfloat16), wo_1.astype(jnp.bfloat16)
        wg1, wd1 = wgu_1.astype(jnp.bfloat16), wdn_1.astype(jnp.bfloat16)
        gpa_1_8 = jnp.broadcast_to(gpa_1.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        gqt_1 = jnp.broadcast_to(gq_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gkt_1 = jnp.broadcast_to(gk_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gpf_1_8 = jnp.broadcast_to(gpf_1.astype(jnp.bfloat16)[:, None, :], (3, 8, W))
        qar_1_8 = jnp.broadcast_to(qar_1.astype(jnp.bfloat16)[:, None, :], (7, 8, W))
        gfin_8 = jnp.broadcast_to(gfin.astype(jnp.bfloat16)[None, :], (8, W))
        bht_1 = _expand_b3_T(bg_1, H)

        r1_2d, r2_2d, r3_2d, r4_2d, r5_2d, r6_2d, lse_012 = _stage0_fwd_pallas(
            r0_2d, wq0, wo0, wg0, wd0, gpa_0_8, gqt_0, gkt_0, gpf_0_8, qar_0_8, bht_0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        r7_2d, r8_2d, r9_2d, r10_2d, r11_2d, r12_2d, enc_2d, lse_345 = _stage1_fwd_pallas(
            r0_2d, r4_2d, r6_2d,
            wq1, wo1, wg1, wd1, gpa_1_8, gqt_1, gkt_1, gpf_1_8, qar_1_8, gfin_8, bht_1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )
        all_inputs = (
            r0_sb,
            wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
            wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
        )
        dt_carriers = tuple(jnp.empty((0,), dtype=a.dtype) for a in all_inputs)
        res = (
            r0_2d, r1_2d, r2_2d, r3_2d, r4_2d, r5_2d, r6_2d,
            r7_2d, r8_2d, r9_2d, r10_2d, r11_2d, r12_2d,
            lse_012, lse_345,
            wq0, wo0, wg0, wd0, gpa_0_8, gqt_0, gkt_0, gpf_0_8, qar_0_8, bht_0,
            wq1, wo1, wg1, wd1, gpa_1_8, gqt_1, gkt_1, gpf_1_8, qar_1_8, gfin_8, bht_1,
            dt_carriers,
        )
        return enc_2d.reshape(n_sb, 128, W), res

    def _bwd(H, F, eps, res, d_enc_sb):
        (
            r0_2d, r1_2d, r2_2d, r3_2d, r4_2d, r5_2d, r6_2d,
            r7_2d, r8_2d, r9_2d, r10_2d, r11_2d, r12_2d,
            lse_012, lse_345,
            wq0, wo0, wg0, wd0, gpa_0_8, gqt_0, gkt_0, gpf_0_8, qar_0_8, bht_0,
            wq1, wo1, wg1, wd1, gpa_1_8, gqt_1, gkt_1, gpf_1_8, qar_1_8, gfin_8, bht_1,
            dt_carriers,
        ) = res
        n_sb, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 2
        d_enc_2d = d_enc_sb.reshape(n_sb * 128, W).astype(jnp.bfloat16)

        (
            dr0_s1, dr4_s1, dr6,
            dwqgkv_t_1, dwo_1, dwgu_t_1, dwdn_1,
            dgpa_1_8, dgqt_1, dgkt_1, dgpf_1_8, dqar_1_8, dgfin_8, dssum_1,
        ) = _stage1_bwd_pallas(
            r0_2d, r4_2d, r6_2d, r7_2d, r8_2d, r9_2d, r10_2d, r11_2d, r12_2d,
            d_enc_2d, lse_345,
            wq1, wo1, wg1, wd1, gpa_1_8, gqt_1, gkt_1, gpf_1_8, qar_1_8, gfin_8, bht_1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )

        (
            dr0_2d,
            dwqgkv_t_0, dwo_0, dwgu_t_0, dwdn_0,
            dgpa_0_8, dgqt_0, dgkt_0, dgpf_0_8, dqar_0_8, dssum_0,
        ) = _stage0_bwd_pallas(
            r0_2d, r1_2d, r2_2d, r3_2d, r4_2d, r5_2d,
            dr0_s1, dr4_s1, dr6, lse_012,
            wq0, wo0, wg0, wd0, gpa_0_8, gqt_0, gkt_0, gpf_0_8, qar_0_8, bht_0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret,
        )

        raw_grads = (
            dr0_2d.reshape(n_sb, 128, W),
            jnp.swapaxes(dwqgkv_t_0, 1, 2), dwo_0, jnp.swapaxes(dwgu_t_0, 1, 2), dwdn_0,
            jnp.sum(dgpa_0_8, axis=1), jnp.sum(dgqt_0, axis=2), jnp.sum(dgkt_0, axis=2),
            jnp.sum(dgpf_0_8, axis=1), jnp.sum(dqar_0_8, axis=1), _fold_db3_T(dssum_0, H),
            jnp.swapaxes(dwqgkv_t_1, 1, 2), dwo_1, jnp.swapaxes(dwgu_t_1, 1, 2), dwdn_1,
            jnp.sum(dgpa_1_8, axis=1), jnp.sum(dgqt_1, axis=2), jnp.sum(dgkt_1, axis=2),
            jnp.sum(dgpf_1_8, axis=1), jnp.sum(dqar_1_8, axis=1), jnp.sum(dgfin_8, axis=0),
            _fold_db3_T(dssum_1, H),
        )
        return tuple(g.astype(dt.dtype) for g, dt in zip(raw_grads, dt_carriers))

    _vert_6l_op.defvjp(_fwd, _bwd)

    def _backbone_vert_fn(
        params: dict[str, jax.Array],
        cfg: V72ModelConfig,
        res_0: jax.Array,  # [B, 39, W] bf16
    ) -> jax.Array:
        assert cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        B, S, W = res_0.shape
        assert S == 39 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        eps = cfg.rms_eps

        align_sb = 2
        r0_sb, n_sb, _ = pack_games_3_3d(res_0, align_sb=align_sb)

        def _stk(prefix: str, ls: tuple[int, ...]) -> jax.Array:
            return jnp.stack([params[f"layers.{l}.{prefix}"] for l in ls], axis=0)

        wqgkv_0 = _stk("w_qgkv", (0, 1, 2))
        wo_0 = _stk("w_o", (0, 1, 2))
        wgu_0 = _stk("w_gate_up", (0, 1, 2))
        wdn_0 = _stk("w_down", (0, 1, 2))
        gpa_0 = _stk("gamma_pre_attn", (0, 1, 2))
        gq_0 = _stk("gamma_q", (0, 1, 2))
        gk_0 = _stk("gamma_k", (0, 1, 2))
        gpf_0 = _stk("gamma_pre_ffn", (0, 1, 2))
        qar_0 = jnp.stack([params[f"attnres.q.{s}"] for s in range(6)], axis=0)
        bg_0 = _stk("b_graph", (0, 1, 2))

        wqgkv_1 = _stk("w_qgkv", (3, 4, 5))
        wo_1 = _stk("w_o", (3, 4, 5))
        wgu_1 = _stk("w_gate_up", (3, 4, 5))
        wdn_1 = _stk("w_down", (3, 4, 5))
        gpa_1 = _stk("gamma_pre_attn", (3, 4, 5))
        gq_1 = _stk("gamma_q", (3, 4, 5))
        gk_1 = _stk("gamma_k", (3, 4, 5))
        gpf_1 = _stk("gamma_pre_ffn", (3, 4, 5))
        qar_1 = jnp.stack([params[f"attnres.q.{s}"] for s in range(6, 13)], axis=0)
        gfin = params["final_norm.gamma"]
        bg_1 = _stk("b_graph", (3, 4, 5))

        enc_sb = _vert_6l_op(
            r0_sb,
            wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
            wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
            H, F, eps,
        )
        return unpack_games_3_3d(enc_sb, n_sb, B)

    return _backbone_vert_fn
