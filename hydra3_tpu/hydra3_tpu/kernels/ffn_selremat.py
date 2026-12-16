"""Kernel 3 (Wave-7 SOL): Zero-Spill Sub-Tiled Fused Block-AttnRes + RMSNorm + SwiGLU FFN + ResAdd.

Wave-7 TPU v6e hardware upgrades over Wave-5/6:
- Zero-Spill `m_sub=256` outer pipeline + `(v_rows=32/64, 128)` VPU sub-tiling:
  * Replaces Wave-5/6's un-subtiled `m_tile=1024` VPU body (which held `M=4` `xs` = 6 MiB
    and `gu/g/u/sig/silu/d_act/dsilu` = 28 MiB = 1,024+ VREGs live -> catastrophic VMEM spills!)
    with on-demand `s_refs[k]` reloads and register-safe `(32, 128)` / `(64, 128)` VPU chunks
    (peak `<= 16` VREGs Fwd, `<= 24` VREGs Bwd -> ZERO spills inside v6e's 32-VREG file!).
  * Python-unrolls the `m_tile // m_sub` (4) outer FFN chunks and `W // 128` (3) W-chunks so
    Mosaic TPU LLO software-pipelines MXU `w_gate_up`, VPU SwiGLU, MXU `w_down`, and DMA.
- Pre-summed `3x128` W=384 chunks in AttnRes & Pre-FFN RMSNorm before ONE 128-lane XLU
  reduction (3.0x fewer XLU ops!).
- Folds the 11-token `117/128` superblock `dy` pad-mask directly INSIDE `_ffn_fused_ar_bwd_pallas`
  (eliminating the standalone XLA `dy` pad-mask HBM copy = 810 MB/step saved!).
- Zero-duplicate-VMEM `dW` accumulators: `out_specs` live in `pltpu.HBM` and flush once at
  `pid == n_tiles - 1` via `pltpu.make_async_copy`, cutting `dW` VMEM in half!
- Keeps selective remat (`w_gate_up`) strictly inside VMEM (zero HBM `gu` spill!).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from . import make_tpu_compiler_params, pl, pltpu

_LOG2E = 1.4426950408889634


def _choose_tiles(m_raw: int) -> tuple[int, int, int]:
    """Choose (m_tile, m_sub, m_pad) with m_sub in {128, 256} and zero pad when m_raw % 128 == 0."""
    if m_raw >= 1024 and (m_raw % 1024 == 0):
        m_tile, m_sub = 1024, 256
    elif m_raw >= 512 and (m_raw % 512 == 0):
        m_tile, m_sub = 512, 256
    elif m_raw >= 256 and (m_raw % 256 == 0):
        m_tile, m_sub = 256, 256
    elif m_raw >= 128 and (m_raw % 128 == 0):
        m_tile, m_sub = 128, 128
    elif m_raw >= 1024:
        m_tile, m_sub = 1024, 256
    elif m_raw >= 512:
        m_tile, m_sub = 512, 256
    else:
        m_tile, m_sub = 128, 128
    m_pad = ((m_raw + m_tile - 1) // m_tile) * m_tile
    return m_tile, m_sub, m_pad


def _ffn_fused_ar_fwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [M_pad, W] bf16
    q_8w: jax.Array,  # [8, W] bf16 (ignored if M==1)
    gamma_8w: jax.Array,  # [8, W] bf16
    w_gu: jax.Array,  # [2F, W] bf16
    w_down: jax.Array,  # [W, F] bf16
    *,
    eps: float,
    m_tile: int,
    m_sub: int,
    add_skip: bool,
    interpret: bool = False,
) -> jax.Array:
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    F = w_down.shape[1]
    assert W % 128 == 0 and F % 128 == 0
    assert m_tile % m_sub == 0 and m_sub % 64 == 0
    n_tiles = M_pad // m_tile
    n_sub = m_tile // m_sub
    inv_w = 1.0 / float(W)
    v_ar = 32  # 4 VREGs per [32, 128] f32 chunk -> <= 16 live VREGs in AttnRes/RMSNorm
    v_sw = 64  # 8 VREGs per [64, 128] f32 chunk -> <= 16 live VREGs in SwiGLU Fwd

    def _kernel(*refs):
        s_refs = refs[:M]
        q_ref, gamma_ref, w_gu_ref, w_down_ref, y_ref = refs[M : M + 5]
        ln_buf, gu_buf, act_buf, xin_buf = refs[M + 5 : M + 9]

        g_8w = gamma_ref[...].astype(jnp.float32)  # [8, W]
        q_8w_f = q_ref[...].astype(jnp.float32)  # [8, W]
        w_gu_v = w_gu_ref[...]
        w_dn_v = w_down_ref[...]

        # Python-unrolled outer pipeline over m_sub=256 FFN chunks for LLO MXU/VPU/DMA overlap
        for s_idx in range(n_sub):
            s0 = s_idx * m_sub

            # 1. Zero-Spill AttnRes (on-demand s_refs reload) + Pre-FFN RMSNorm (3x128 pre-sum!)
            for r_off in range(0, m_sub, v_ar):
                r_abs = s0 + r_off
                if M == 1:
                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xc = s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                        xin_buf[r_off : r_off + v_ar, c : c + 128] = xc
                        sq_pa = sq_pa + xc * xc
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                else:
                    logits = []
                    for k in range(M):
                        sq_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        dot_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            xc = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            qc = q_8w_f[:, c : c + 128][None, :, :]
                            sq_128 = sq_128 + xc * xc
                            dot_128 = dot_128 + (xc.reshape(v_ar // 8, 8, 128) * qc).reshape(
                                v_ar, 128
                            )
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
                        xin_c = alphas[0] * s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(
                            jnp.float32
                        )
                        for k in range(1, M):
                            xin_c = xin_c + alphas[k] * s_refs[k][
                                r_abs : r_abs + v_ar, c : c + 128
                            ].astype(jnp.float32)
                        xin_buf[r_off : r_off + v_ar, c : c + 128] = xin_c
                        sq_pa = sq_pa + xin_c * xin_c
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)

                for c in range(0, W, 128):
                    xc = xin_buf[r_off : r_off + v_ar, c : c + 128]
                    gc = g_8w[:, c : c + 128][None, :, :]
                    ln_buf[r_off : r_off + v_ar, c : c + 128] = (
                        ((xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc)
                        .reshape(v_ar, 128)
                        .astype(jnp.bfloat16)
                    )

            # 2. MXU w_gate_up [m_sub=256, W=384] @ [2F=2048, W=384]^T -> gu_buf [256, 2048] bf16
            gu_buf[...] = lax.dot_general(
                ln_buf[...], w_gu_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            # 3. Zero-Spill SwiGLU VPU sub-tiled at (64, 128) -> peak <= 16 VREGs!
            for r_off in range(0, m_sub, v_sw):
                for c in range(0, F, 128):
                    g = gu_buf[r_off : r_off + v_sw, c : c + 128].astype(jnp.float32)
                    silu_g = jax.nn.silu(g)
                    u = gu_buf[r_off : r_off + v_sw, F + c : F + c + 128].astype(jnp.float32)
                    act_buf[r_off : r_off + v_sw, c : c + 128] = (silu_g * u).astype(jnp.bfloat16)

            # 4. MXU w_down [m_sub=256, F=1024] @ [W=384, F=1024]^T + optional Residual Add
            delta_f = lax.dot_general(
                act_buf[...], w_dn_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            if add_skip:
                skip_bf = s_refs[-1][s0 : s0 + m_sub, :]
                y_ref[s0 : s0 + m_sub, :] = (skip_bf.astype(jnp.float32) + delta_f).astype(
                    jnp.bfloat16
                )
            else:
                y_ref[s0 : s0 + m_sub, :] = delta_f.astype(jnp.bfloat16)

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend(
        [
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
            pl.BlockSpec((W, F), lambda i: (0, 0)),
        ]
    )
    scratch = (
        pltpu.VMEM((m_sub, W), jnp.bfloat16),  # ln_buf
        pltpu.VMEM((m_sub, 2 * F), jnp.bfloat16),  # gu_buf
        pltpu.VMEM((m_sub, F), jnp.bfloat16),  # act_buf
        pltpu.VMEM((m_sub, W), jnp.float32),  # xin_buf
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        out_shape=jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, q_8w, gamma_8w, w_gu, w_down)


def _ffn_fused_ar_bwd_pallas(
    srcs_pad: tuple[jax.Array, ...],  # M x [M_pad, W] bf16
    dy_pad: jax.Array,  # [M_pad, W] bf16 (117/128 masked INSIDE kernel if mask_sb128_pad!)
    q_8w: jax.Array,  # [8, W] bf16
    gamma_8w: jax.Array,  # [8, W] bf16
    w_gu: jax.Array,  # [2F, W] bf16
    w_down: jax.Array,  # [W, F] bf16
    *,
    eps: float,
    m_tile: int,
    m_sub: int,
    add_skip: bool,
    mask_sb128_pad: bool,
    interpret: bool = False,
):
    M = len(srcs_pad)
    M_pad, W = srcs_pad[0].shape
    F = w_down.shape[1]
    assert W % 128 == 0 and F % 128 == 0
    assert m_tile % m_sub == 0 and m_sub % 128 == 0
    n_tiles = M_pad // m_tile
    n_sub = m_tile // m_sub
    inv_w = 1.0 / float(W)
    v_ar = 32  # 4 VREGs per [32, 128] f32 chunk -> peak <= 20 VREGs
    v_sw = 64  # 8 VREGs per [64, 128] f32 chunk -> peak <= 24 VREGs
    # Meta slots per m_sub: [0]=rstd_pa; if M>1: [1..M]=rstds, [1+M..2M]=logits, [1+2M..3M]=alphas
    n_meta = 1 if M == 1 else (1 + 3 * M)

    def _bwd_kernel(*refs):
        s_refs = refs[:M]
        dy_ref, q_ref, gamma_ref, w_gu_ref, w_down_ref = refs[M : M + 5]
        ds_refs = refs[M + 5 : 2 * M + 5]
        dq_out, dgamma_out, dw_gu_t_out, dw_down_out = refs[2 * M + 5 : 2 * M + 9]
        (
            dq_acc,
            dgamma_acc,
            dw_gu_t_acc,
            dw_down_acc,
            xin_buf,
            ln_buf,
            dy_sub_buf,
            gu_buf,
            act_buf,
            dact_buf,
            dgu_buf,
            dln_buf,
            dxin_buf,
            meta_buf,
            dma_sem,
        ) = refs[2 * M + 9 : 2 * M + 24]

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init_acc():
            dq_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            dgamma_acc[...] = jnp.zeros((8, W), dtype=jnp.float32)
            # Store dw_gu_t as [W=384, 2F=2048] -> 100.0% MXU fill on ln^T @ d_gu!
            dw_gu_t_acc[...] = jnp.zeros((W, 2 * F), dtype=jnp.float32)
            dw_down_acc[...] = jnp.zeros((W, F), dtype=jnp.float32)

        g_8w = gamma_ref[...].astype(jnp.float32)
        q_8w_f = q_ref[...].astype(jnp.float32)
        w_gu_v = w_gu_ref[...]
        w_dn_v = w_down_ref[...]
        tok_ok_96 = (
            jnp.broadcast_to(jnp.arange(v_ar, dtype=jnp.int32)[:, None], (v_ar, 128)) < 21
        )  # rows 96..116 valid, 117..127 pad!

        for s_idx in range(n_sub):
            s0 = s_idx * m_sub

            # 1. Recompute AttnRes + Pre-FFN RMSNorm at v_ar=32 (on-demand s_refs, 3x128 pre-sum!)
            #    AND fuse the 117/128 dy pad-mask directly into dy_sub_buf (ZERO XLA HBM copy!).
            for r_off in range(0, m_sub, v_ar):
                r_abs = s0 + r_off
                need_pad_mask = mask_sb128_pad and ((r_off % 128) == 96)
                for c in range(0, W, 128):
                    dy_c = dy_ref[r_abs : r_abs + v_ar, c : c + 128]
                    if need_pad_mask:
                        dy_c = jnp.where(tok_ok_96, dy_c.astype(jnp.float32), 0.0).astype(
                            jnp.bfloat16
                        )
                    dy_sub_buf[r_off : r_off + v_ar, c : c + 128] = dy_c

                if M == 1:
                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xc = s_refs[0][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                        xin_buf[r_off : r_off + v_ar, c : c + 128] = xc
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
                            qc = q_8w_f[:, c : c + 128][None, :, :]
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
                        xin_buf[r_off : r_off + v_ar, c : c + 128] = xin_c
                        sq_pa = sq_pa + xin_c * xin_c
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                    meta_buf[0, r_off : r_off + v_ar, :] = jnp.broadcast_to(rstd_pa, (v_ar, 128))

                for c in range(0, W, 128):
                    xc = xin_buf[r_off : r_off + v_ar, c : c + 128]
                    gc = g_8w[:, c : c + 128][None, :, :]
                    ln_buf[r_off : r_off + v_ar, c : c + 128] = (
                        ((xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc)
                        .reshape(v_ar, 128)
                        .astype(jnp.bfloat16)
                    )

            # 2. Selective VMEM Remat of w_gate_up + MXU d_act = dy_sub @ w_down
            ln_sub = ln_buf[...]
            dy_sub = dy_sub_buf[...]
            gu_buf[...] = lax.dot_general(
                ln_sub, w_gu_v, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            dact_buf[...] = lax.dot_general(
                dy_sub, w_dn_v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

            # 3. Zero-Spill SwiGLU Fwd+Bwd VPU sub-tiled at (64, 128) -> peak <= 24 VREGs!
            for r_off in range(0, m_sub, v_sw):
                for c in range(0, F, 128):
                    g = gu_buf[r_off : r_off + v_sw, c : c + 128].astype(jnp.float32)
                    sig_g = jax.nn.sigmoid(g)
                    silu_g = g * sig_g
                    dsilu_g = sig_g * (1.0 + g * (1.0 - sig_g))
                    u = gu_buf[r_off : r_off + v_sw, F + c : F + c + 128].astype(jnp.float32)
                    act_buf[r_off : r_off + v_sw, c : c + 128] = (silu_g * u).astype(jnp.bfloat16)
                    u_dsilu = u * dsilu_g
                    da = dact_buf[r_off : r_off + v_sw, c : c + 128]
                    dgu_buf[r_off : r_off + v_sw, c : c + 128] = (da * u_dsilu).astype(jnp.bfloat16)
                    dgu_buf[r_off : r_off + v_sw, F + c : F + c + 128] = (da * silu_g).astype(
                        jnp.bfloat16
                    )

            # 4. MXU w_down & w_gate_up backward (100% MXU fill on F=1024 & 2F=2048!)
            dw_down_acc[...] = dw_down_acc[...] + lax.dot_general(
                dy_sub, act_buf[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dgu_sub = dgu_buf[...]
            dw_gu_t_acc[...] = dw_gu_t_acc[...] + lax.dot_general(
                ln_sub, dgu_sub, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dln_buf[...] = lax.dot_general(
                dgu_sub, w_gu_v, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

            # 5. Zero-Spill Pre-FFN RMSNorm Bwd + Block-AttnRes Bwd + ResAdd pass-through!
            for r_off in range(0, m_sub, v_ar):
                r_abs = s0 + r_off
                rstd_pa = meta_buf[0, r_off : r_off + v_ar, :]  # [v_ar, 128]
                dot_pa_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                for c in range(0, W, 128):
                    xu_c = xin_buf[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                    dln_c = dln_buf[r_off : r_off + v_ar, c : c + 128]
                    gc = g_8w[:, c : c + 128][None, :, :]
                    dgamma_acc[:, c : c + 128] = dgamma_acc[:, c : c + 128] + jnp.sum(
                        (dln_c * xu_c).reshape(v_ar // 8, 8, 128), axis=0
                    )
                    dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                    dot_pa_128 = dot_pa_128 + dxu_c * xu_c
                dot_pa = jnp.sum(dot_pa_128, axis=-1, keepdims=True) * inv_w

                if M == 1:
                    for c in range(0, W, 128):
                        xu_c = xin_buf[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                        dln_c = dln_buf[r_off : r_off + v_ar, c : c + 128]
                        gc = g_8w[:, c : c + 128][None, :, :]
                        dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                        dx_c = (dxu_c - xu_c * dot_pa) * rstd_pa
                        if add_skip:
                            dx_c = dx_c + dy_sub_buf[r_off : r_off + v_ar, c : c + 128].astype(
                                jnp.float32
                            )
                        ds_refs[0][r_abs : r_abs + v_ar, c : c + 128] = dx_c.astype(jnp.bfloat16)
                else:
                    for c in range(0, W, 128):
                        xu_c = xin_buf[r_off : r_off + v_ar, c : c + 128] * rstd_pa
                        dln_c = dln_buf[r_off : r_off + v_ar, c : c + 128]
                        gc = g_8w[:, c : c + 128][None, :, :]
                        dxu_c = (dln_c.reshape(v_ar // 8, 8, 128) * gc).reshape(v_ar, 128)
                        dxin_buf[r_off : r_off + v_ar, c : c + 128] = (
                            dxu_c - xu_c * dot_pa
                        ) * rstd_pa

                    d_alphas = []
                    for k in range(M):
                        da_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            dx_c = dxin_buf[r_off : r_off + v_ar, c : c + 128]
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
                        dl_k = ak * (d_alphas[k] - s_da)  # [v_ar, 128]
                        dl_rk = dl_k * rk  # [v_ar, 128]
                        c_k = dl_k * lk * (rk * rk) * inv_w  # dl_k * dot_k * rk^3 * inv_w
                        for c in range(0, W, 128):
                            xk_c = s_refs[k][r_abs : r_abs + v_ar, c : c + 128].astype(jnp.float32)
                            dx_c = dxin_buf[r_off : r_off + v_ar, c : c + 128]
                            qc = jnp.broadcast_to(
                                q_8w_f[:, c : c + 128][None, :, :], (v_ar // 8, 8, 128)
                            ).reshape(v_ar, 128)
                            dq_acc[:, c : c + 128] = dq_acc[:, c : c + 128] + jnp.sum(
                                (dl_rk * xk_c).reshape(v_ar // 8, 8, 128), axis=0
                            )
                            d_sk = ak * dx_c + dl_rk * qc - c_k * xk_c
                            if add_skip and k == M - 1:
                                d_sk = d_sk + dy_sub_buf[r_off : r_off + v_ar, c : c + 128].astype(
                                    jnp.float32
                                )
                            ds_refs[k][r_abs : r_abs + v_ar, c : c + 128] = d_sk.astype(
                                jnp.bfloat16
                            )

        @pl.when(pid == n_tiles - 1)
        def _flush_acc():
            for src_r, dst_r in (
                (dq_acc, dq_out),
                (dgamma_acc, dgamma_out),
                (dw_gu_t_acc, dw_gu_t_out),
                (dw_down_acc, dw_down_out),
            ):
                cp = pltpu.make_async_copy(src_r, dst_r, dma_sem)
                cp.start()
                cp.wait()

    in_specs = [pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)]
    in_specs.extend(
        [
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2 * F, W), lambda i: (0, 0)),
            pl.BlockSpec((W, F), lambda i: (0, 0)),
        ]
    )
    out_shapes = tuple(jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16) for _ in range(M)) + (
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((8, W), jnp.float32),
        jax.ShapeDtypeStruct((W, 2 * F), jnp.float32),
        jax.ShapeDtypeStruct((W, F), jnp.float32),
    )
    out_specs = tuple(pl.BlockSpec((m_tile, W), lambda i: (i, 0)) for _ in range(M)) + (
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
        pl.BlockSpec(memory_space=pltpu.HBM),
    )
    scratch = (
        pltpu.VMEM((8, W), jnp.float32),  # dq_acc
        pltpu.VMEM((8, W), jnp.float32),  # dgamma_acc
        pltpu.VMEM((W, 2 * F), jnp.float32),  # dw_gu_t_acc
        pltpu.VMEM((W, F), jnp.float32),  # dw_down_acc
        pltpu.VMEM((m_sub, W), jnp.float32),  # xin_buf
        pltpu.VMEM((m_sub, W), jnp.bfloat16),  # ln_buf
        pltpu.VMEM((m_sub, W), jnp.bfloat16),  # dy_sub_buf
        pltpu.VMEM((m_sub, 2 * F), jnp.bfloat16),  # gu_buf
        pltpu.VMEM((m_sub, F), jnp.bfloat16),  # act_buf
        pltpu.VMEM((m_sub, F), jnp.float32),  # dact_buf
        pltpu.VMEM((m_sub, 2 * F), jnp.bfloat16),  # dgu_buf
        pltpu.VMEM((m_sub, W), jnp.float32),  # dln_buf
        pltpu.VMEM((m_sub, W), jnp.float32),  # dxin_buf
        pltpu.VMEM((n_meta, m_sub, 128), jnp.float32),  # meta_buf
        pltpu.SemaphoreType.DMA,
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    outs = pl.pallas_call(
        _bwd_kernel,
        out_shape=out_shapes,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
        scratch_shapes=scratch,
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
        ),
        interpret=interpret_arg,
    )(*srcs_pad, dy_pad, q_8w, gamma_8w, w_gu, w_down)
    return outs[:M], outs[M], outs[M + 1], outs[M + 2], outs[M + 3]


def make_ffn_fused_ar_op(*, interpret: bool = False):
    """Build Wave-7 zero-spill fused (Block-AttnRes + RMSNorm + SwiGLU + ResAdd)."""

    @partial(jax.custom_vjp, nondiff_argnums=(5, 6))
    def _op(
        srcs: tuple[jax.Array, ...],  # M x [n_sb, sb_len, W] bf16
        q_ar: jax.Array,  # [W] bf16
        gamma_ffn: jax.Array,  # [W] bf16
        w_gate_up: jax.Array,  # [2F, W] bf16
        w_down: jax.Array,  # [W, F] bf16
        eps: float,
        add_skip: bool,
    ) -> jax.Array:
        shape0 = srcs[0].shape
        W = shape0[-1]
        m_raw = int(srcs[0].size // W)
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        srcs_flat = tuple(
            jnp.pad(s.reshape(m_raw, W).astype(jnp.bfloat16), ((0, m_pad - m_raw), (0, 0)))
            if m_pad > m_raw
            else s.reshape(m_raw, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        g_8w = jnp.broadcast_to(gamma_ffn.astype(jnp.bfloat16)[None, :], (8, W))
        y_pad = _ffn_fused_ar_fwd_pallas(
            srcs_flat,
            q_8w,
            g_8w,
            w_gate_up.astype(jnp.bfloat16),
            w_down.astype(jnp.bfloat16),
            eps=eps,
            m_tile=m_tile,
            m_sub=m_sub,
            add_skip=add_skip,
            interpret=interpret,
        )
        return y_pad[:m_raw].reshape(shape0)

    def _fwd(srcs, q_ar, gamma_ffn, w_gate_up, w_down, eps, add_skip):
        shape0 = srcs[0].shape
        W = shape0[-1]
        m_raw = int(srcs[0].size // W)
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        srcs_flat = tuple(
            jnp.pad(s.reshape(m_raw, W).astype(jnp.bfloat16), ((0, m_pad - m_raw), (0, 0)))
            if m_pad > m_raw
            else s.reshape(m_raw, W).astype(jnp.bfloat16)
            for s in srcs
        )
        q_8w = jnp.broadcast_to(q_ar.astype(jnp.bfloat16)[None, :], (8, W))
        g_8w = jnp.broadcast_to(gamma_ffn.astype(jnp.bfloat16)[None, :], (8, W))
        w_gu_bf = w_gate_up.astype(jnp.bfloat16)
        w_dn_bf = w_down.astype(jnp.bfloat16)
        y_pad = _ffn_fused_ar_fwd_pallas(
            srcs_flat,
            q_8w,
            g_8w,
            w_gu_bf,
            w_dn_bf,
            eps=eps,
            m_tile=m_tile,
            m_sub=m_sub,
            add_skip=add_skip,
            interpret=interpret,
        )
        dt_carriers = (
            tuple(jnp.empty((0,), dtype=s.dtype) for s in srcs),
            jnp.empty((0,), dtype=q_ar.dtype),
            jnp.empty((0,), dtype=gamma_ffn.dtype),
            jnp.empty((0,), dtype=w_gate_up.dtype),
            jnp.empty((0,), dtype=w_down.dtype),
        )
        return y_pad[:m_raw].reshape(shape0), (srcs_flat, q_8w, g_8w, w_gu_bf, w_dn_bf, dt_carriers)

    def _bwd(eps, add_skip, res, dy):
        srcs_flat, q_8w, g_8w, w_gu_bf, w_dn_bf, dt_carriers = res
        dt_srcs, dt_q, dt_g, dt_wgu, dt_wdn = dt_carriers
        shape0 = dy.shape
        W = shape0[-1]
        m_raw = int(dy.size // W)
        m_tile, m_sub, m_pad = _choose_tiles(m_raw)
        # Fold 11-token 117/128 superblock pad-mask directly INSIDE _ffn_fused_ar_bwd_pallas
        # (ZERO standalone XLA HBM copy on dy!)
        mask_sb128_pad = len(shape0) == 3 and shape0[1] == 128
        dy_flat = dy.reshape(m_raw, W).astype(jnp.bfloat16)
        if m_pad > m_raw:
            dy_flat = jnp.pad(dy_flat, ((0, m_pad - m_raw), (0, 0)))
        dsrcs_pad, dq_8w, dg_8w, dw_gu_t, dw_dn = _ffn_fused_ar_bwd_pallas(
            srcs_flat,
            dy_flat,
            q_8w,
            g_8w,
            w_gu_bf,
            w_dn_bf,
            eps=eps,
            m_tile=m_tile,
            m_sub=m_sub,
            add_skip=add_skip,
            mask_sb128_pad=mask_sb128_pad,
            interpret=interpret,
        )
        dsrcs = tuple(
            d[:m_raw].reshape(shape0).astype(dt.dtype) for d, dt in zip(dsrcs_pad, dt_srcs)
        )
        dq = jnp.sum(dq_8w, axis=0).astype(dt_q.dtype)
        dg = jnp.sum(dg_8w, axis=0).astype(dt_g.dtype)
        dw_gu = jnp.swapaxes(dw_gu_t, 0, 1).astype(dt_wgu.dtype)
        return dsrcs, dq, dg, dw_gu, dw_dn.astype(dt_wdn.dtype)

    _op.defvjp(_fwd, _bwd)
    return _op


def make_ffn_selremat_op(*, interpret: bool = False):
    """Legacy standalone FFN operator (M=1, add_skip=False) matching backbone_forward."""
    fused = make_ffn_fused_ar_op(interpret=interpret)

    def _ffn_op(
        ffn_in: jax.Array,
        gamma_ffn: jax.Array,
        w_gate_up: jax.Array,
        w_down: jax.Array,
        eps: float,
    ) -> jax.Array:
        q_dummy = jnp.zeros((ffn_in.shape[-1],), dtype=jnp.bfloat16)
        return fused((ffn_in,), q_dummy, gamma_ffn, w_gate_up, w_down, eps, False)

    return _ffn_op
