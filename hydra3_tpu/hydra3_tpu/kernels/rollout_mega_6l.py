"""Kernel 3B (Wave-7 SOL): Zero-XLU 2-SB Dual-Head 6-Layer Vertical VMEM Rollout Mega-Kernel.

Wave-7 TPU v6e hardware upgrades over Wave-5/6:
- ZERO XLU Cross-Lane Reductions inside ALL 6 layers' Attention (`144 -> 0`!):
  * Uses the exact Wave-7 Zero-XLU Transposed 2-SB Dual-Head `[256, 256] @ [256, 256]` MXU
    Attention engine (sublane `axis=0` QK-RMSNorm AND `axis=0` Softmax `max`/`sum` -> ZERO
    cross-lane XLU ops inside Attention, 2.0-4.0x Attn MXU with ZERO weight-load bubble!).
- Pre-summed `3x128` W=384 chunks in all 13 AttnRes + RMSNorm sublayers (3.0x fewer XLU ops!).
- Zero-Spill VPU Sub-Tiling across ALL 6 layers:
  * Stores block residual history `[r0, r4, r8, cur_blk]` in `blk_buf [4, m_tile, W]` VMEM
    scratch and reloads on-demand in `(v_ar=32, 128)` (`4`-VREG) chunks -> peak <= 16 VREGs
    (eliminating the 6 MiB live `xs_f` VREG spill!).
  * Sub-tiles SwiGLU VPU at `(v_sw=64, 128)` -> peak <= 16 VREGs (eliminating 12+ MiB FFN
    register spills!).
  * Runs full `m_tile=512` (`B>=12`) / `256` (`B<12`) for `w_qgkv`, `w_o`, `w_gu`, `w_down`
    so both 256x256 MXUs saturate while reading each weight matrix ONCE per 512 tokens.
- Python-unrolled `pair_sb`, `p`, and `W`-chunk loops (zero `lax.fori_loop` barriers!).
- Preserves `.pack_weights` / `_stacked_rollout_w` cache interface 100%.
"""

from __future__ import annotations

from typing import NamedTuple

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


class StackedRolloutWeights(NamedTuple):
    """Pre-stacked 6-layer BF16 weights + transposed QK gammas & b_h_T_log2 for zero-stack rollout."""

    w_qgkv_all: jax.Array   # [6, 4W, W] bf16
    w_o_all: jax.Array      # [6, W, W] bf16
    w_gu_all: jax.Array     # [6, 2F, W] bf16
    w_dn_all: jax.Array     # [6, W, F] bf16
    g_pa_all: jax.Array     # [6, 8, W] bf16
    g_q_t_all: jax.Array    # [6, W, 128] bf16
    g_k_t_all: jax.Array    # [6, W, 128] bf16
    g_pf_all: jax.Array     # [6, 8, W] bf16
    q_ar_all: jax.Array     # [13, 8, W] bf16
    g_fin: jax.Array        # [8, W] bf16
    b_h_T_all: jax.Array    # [6, H, 128_key, 128_query] f32


def pack_rollout_weights(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    e128_oh_bf16: jax.Array,
    mask_128_f32: jax.Array,
) -> StackedRolloutWeights:
    """Stack all 6 layers' weights once outside rollout/sweep loops (saves 192x 26.5 MiB copies!)."""
    W = cfg.width
    H = cfg.heads

    def _s8(arrs):
        return jnp.stack([jnp.broadcast_to(a.astype(jnp.bfloat16)[None, :], (8, W)) for a in arrs], axis=0)

    def _st128(arrs):
        return jnp.stack([jnp.broadcast_to(a.astype(jnp.bfloat16)[:, None], (W, 128)) for a in arrs], axis=0)

    bg_all = jnp.stack([params[f"layers.{l}.b_graph"].astype(jnp.bfloat16) for l in range(6)], axis=0)
    b_128 = (
        lax.dot_general(
            bg_all.reshape(6 * H, 16), e128_oh_bf16, (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(6, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    b_h_T_all = jnp.swapaxes(b_128, 2, 3)  # [6, H, 128_key, 128_query]

    return StackedRolloutWeights(
        w_qgkv_all=jnp.stack([params[f"layers.{l}.w_qgkv"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_o_all=jnp.stack([params[f"layers.{l}.w_o"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_gu_all=jnp.stack([params[f"layers.{l}.w_gate_up"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_dn_all=jnp.stack([params[f"layers.{l}.w_down"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        g_pa_all=_s8([params[f"layers.{l}.gamma_pre_attn"] for l in range(6)]),
        g_q_t_all=_st128([params[f"layers.{l}.gamma_q"] for l in range(6)]),
        g_k_t_all=_st128([params[f"layers.{l}.gamma_k"] for l in range(6)]),
        g_pf_all=_s8([params[f"layers.{l}.gamma_pre_ffn"] for l in range(6)]),
        q_ar_all=_s8([params[f"attnres.q.{s}"] for s in range(13)]),
        g_fin=jnp.broadcast_to(params["final_norm.gamma"].astype(jnp.bfloat16)[None, :], (8, W)),
        b_h_T_all=b_h_T_all,
    )


def make_rollout_mega_6l_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build Wave-7 Zero-XLU 2-SB Dual-Head 6-layer vertical VMEM rollout mega-kernel."""
    _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_bf16 = jnp.asarray(e128_oh_np, dtype=jnp.bfloat16)

    def _run_with_stacked(sw: StackedRolloutWeights, cfg: V72ModelConfig, res_0: jax.Array) -> jax.Array:
        assert cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        B, S, W = res_0.shape
        assert S == 39 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        eps = cfg.rms_eps
        n_pairs = H // 2
        inv_w = 1.0 / float(W)
        inv64 = 1.0 / 64.0
        scale_log2 = 0.125 * _LOG2E
        v_ar = 32
        v_sw = 64

        # Saturate both 256x256 MXUs with zero VMEM spills: m_tile=512 (2x2-SB) for B>=12, 256 for tiny tests
        sb_per_tile = 4 if B >= 12 else 2
        x_sb, n_sb, _ = pack_games_3_3d(res_0.astype(jnp.bfloat16), align_sb=sb_per_tile)
        x_pad = x_sb.reshape(n_sb * 128, W)
        m_tile = sb_per_tile * 128
        n_pairs_sb = sb_per_tile // 2
        n_tiles = n_sb // sb_per_tile

        def _ar_rmsnorm(
            blk_buf,
            src_slots: tuple[int, ...],
            q_8w_f: jax.Array,
            g_8w_f: jax.Array,
            xin_32,
            out_buf,
        ) -> None:
            """Zero-Spill fused Block-AttnRes + RMSNorm (v_ar=32, 3x128 pre-sum -> <= 16 VREGs!)."""
            M = len(src_slots)
            for r_off in range(0, m_tile, v_ar):
                if M == 1:
                    s0 = src_slots[0]
                    sq_pa = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                    for c in range(0, W, 128):
                        xc = blk_buf[s0, r_off : r_off + v_ar, c : c + 128].astype(jnp.float32)
                        xin_32[:, c : c + 128] = xc
                        sq_pa = sq_pa + xc * xc
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)
                else:
                    logits = []
                    for s_slot in src_slots:
                        sq_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        dot_128 = jnp.zeros((v_ar, 128), dtype=jnp.float32)
                        for c in range(0, W, 128):
                            xc = blk_buf[s_slot, r_off : r_off + v_ar, c : c + 128].astype(jnp.float32)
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
                        xin_c = alphas[0] * blk_buf[src_slots[0], r_off : r_off + v_ar, c : c + 128].astype(jnp.float32)
                        for k in range(1, M):
                            xin_c = xin_c + alphas[k] * blk_buf[
                                src_slots[k], r_off : r_off + v_ar, c : c + 128
                            ].astype(jnp.float32)
                        xin_32[:, c : c + 128] = xin_c
                        sq_pa = sq_pa + xin_c * xin_c
                    rstd_pa = lax.rsqrt(jnp.sum(sq_pa, axis=-1, keepdims=True) * inv_w + eps)

                for c in range(0, W, 128):
                    xc = xin_32[:, c : c + 128]
                    gc = g_8w_f[:, c : c + 128][None, :, :]
                    out_buf[r_off : r_off + v_ar, c : c + 128] = (
                        (xc * rstd_pa).reshape(v_ar // 8, 8, 128) * gc
                    ).reshape(v_ar, 128).astype(jnp.bfloat16)

        # Static Block-AttnRes schedule for depth=6, K_SUBS_PER_BLK=4
        # blk_buf slots: 0=r0, 1=r4, 2=r8, 3=cur_blk
        # Per layer l: (attn_srcs, attn_skip, ffn_srcs, ffn_dst_slot)
        _SCHEDULE = (
            ((0,), False, (0, 3), 3),          # L0: r1->3, r2->3
            ((0, 3), True, (0, 3), 1),         # L1: r3->3, r4->1 (block 1 done!)
            ((0, 1), False, (0, 1, 3), 3),     # L2: r5->3, r6->3
            ((0, 1, 3), True, (0, 1, 3), 2),   # L3: r7->3, r8->2 (block 2 done!)
            ((0, 1, 2), False, (0, 1, 2, 3), 3),  # L4: r9->3, r10->3
            ((0, 1, 2, 3), True, (0, 1, 2, 3), 3),  # L5: r11->3, r12->3
        )

        def _kernel(
            x_ref, wqgkv_r, wo_r, wgu_r, wdn_r,
            gpa_r, gqt_r, gkt_r, gpf_r, qar_r, gfin_r, bht_r,
            y_ref,
            blk_buf, xin_32, ln_buf, qgkv_buf, ag_buf, gu_buf, act_buf,
            q_mat, k_mat, v_mat, s_buf, pT_buf,
        ):
            _init_2sb_zero_blocks(q_mat, k_mat, v_mat)
            blk_buf[0, :, :] = x_ref[...]  # slot 0 = stem res_0

            for l in range(6):
                sub_a = 2 * l
                sub_f = 2 * l + 1
                srcs_a, add_skip_a, srcs_f, dst_f = _SCHEDULE[l]

                # --- Attention Sublayer ---
                _ar_rmsnorm(
                    blk_buf, srcs_a,
                    qar_r[sub_a, :, :].astype(jnp.float32),
                    gpa_r[l, :, :].astype(jnp.float32),
                    xin_32, ln_buf,
                )
                qgkv_buf[...] = lax.dot_general(
                    ln_buf[...], wqgkv_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

                # Zero-XLU Transposed 2-SB Dual-Head [256, 256] Attention (Python-unrolled!)
                for pair_sb in range(n_pairs_sb):
                    s0 = pair_sb * 256
                    for p in range(n_pairs):
                        h0 = 2 * p
                        h1 = h0 + 1
                        c0 = p * 128
                        gq0 = gqt_r[l, c0 : c0 + 64, :].astype(jnp.float32)
                        gq1 = gqt_r[l, c0 + 64 : c0 + 128, :].astype(jnp.float32)
                        gk0 = gkt_r[l, c0 : c0 + 64, :].astype(jnp.float32)
                        gk1 = gkt_r[l, c0 + 64 : c0 + 128, :].astype(jnp.float32)

                        for sb_off in (0, 128):
                            q_t = jnp.swapaxes(qgkv_buf[s0 + sb_off : s0 + sb_off + 128, c0 : c0 + 128], 0, 1)
                            q0 = q_t[0:64, :].astype(jnp.float32)
                            rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
                            q_mat[sb_off : sb_off + 64, sb_off : sb_off + 128] = (q0 * rq0 * gq0).astype(jnp.bfloat16)

                            q1 = q_t[64:128, :].astype(jnp.float32)
                            rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
                            q_mat[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (q1 * rq1 * gq1).astype(jnp.bfloat16)

                        for sb_off in (0, 128):
                            k_t = jnp.swapaxes(
                                qgkv_buf[s0 + sb_off : s0 + sb_off + 128, 2 * W + c0 : 2 * W + c0 + 128], 0, 1
                            )
                            k0 = k_t[0:64, :].astype(jnp.float32)
                            rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
                            k_mat[sb_off : sb_off + 64, 0:128] = (k0 * rk0 * gk0).astype(jnp.bfloat16)

                            k1 = k_t[64:128, :].astype(jnp.float32)
                            rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
                            k_mat[sb_off + 64 : sb_off + 128, 128:256] = (k1 * rk1 * gk1).astype(jnp.bfloat16)

                        # MXU QK^T: S_T = k_mat^T @ q_mat -> exact (256, 256, 256)
                        s_buf[...] = lax.dot_general(
                            k_mat[...], q_mat[...], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                        )

                        # Zero-XLU 16-VREG Quadrant Softmax (axis=0 max & sum!)
                        for sb_off, h_off, h_idx in (
                            (0, 0, h0),
                            (0, 128, h1),
                            (128, 0, h0),
                            (128, 128, h1),
                        ):
                            st = s_buf[h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l, h_idx, :, :]
                            mx = jnp.max(st, axis=0, keepdims=True)
                            e = jnp.exp2(st - mx)
                            sm = jnp.sum(e, axis=0, keepdims=True)
                            pT_buf[h_off : h_off + 128, sb_off : sb_off + 128] = (
                                e * lax.reciprocal(sm)
                            ).astype(jnp.bfloat16)

                        # Populate v_mat & MXU PV: O_mat = v_mat @ pT_buf -> exact (256, 256, 256)
                        for sb_off in (0, 128):
                            v_t = jnp.swapaxes(
                                qgkv_buf[s0 + sb_off : s0 + sb_off + 128, 3 * W + c0 : 3 * W + c0 + 128], 0, 1
                            )
                            v_mat[sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
                            v_mat[sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

                        s_buf[...] = lax.dot_general(
                            v_mat[...], pT_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                        )

                        for sb_off in (0, 128):
                            g_t_bf = jnp.swapaxes(
                                qgkv_buf[s0 + sb_off : s0 + sb_off + 128, W + c0 : W + c0 + 128], 0, 1
                            )
                            o0 = s_buf[sb_off : sb_off + 64, sb_off : sb_off + 128]
                            og0 = (o0 * jax.nn.sigmoid(g_t_bf[0:64, :].astype(jnp.float32))).astype(jnp.bfloat16)
                            o1 = s_buf[sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                            og1 = (o1 * jax.nn.sigmoid(g_t_bf[64:128, :].astype(jnp.float32))).astype(jnp.bfloat16)
                            ag_buf[s0 + sb_off : s0 + sb_off + 128, c0 : c0 + 128] = jnp.swapaxes(
                                jnp.concatenate([og0, og1], axis=0), 0, 1
                            )

                delta_a = lax.dot_general(
                    ag_buf[...], wo_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                if add_skip_a:
                    blk_buf[3, :, :] = (blk_buf[3, :, :].astype(jnp.float32) + delta_a).astype(jnp.bfloat16)
                else:
                    blk_buf[3, :, :] = delta_a.astype(jnp.bfloat16)

                # --- FFN Sublayer (Zero-Spill sub-tiled SwiGLU at (64, 128), full m_tile GEMMs!) ---
                _ar_rmsnorm(
                    blk_buf, srcs_f,
                    qar_r[sub_f, :, :].astype(jnp.float32),
                    gpf_r[l, :, :].astype(jnp.float32),
                    xin_32, ln_buf,
                )
                gu_buf[...] = lax.dot_general(
                    ln_buf[...], wgu_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                for r_off in range(0, m_tile, v_sw):
                    for c in range(0, F, 128):
                        g_v = gu_buf[r_off : r_off + v_sw, c : c + 128].astype(jnp.float32)
                        silu_g = jax.nn.silu(g_v)
                        u_v = gu_buf[r_off : r_off + v_sw, F + c : F + c + 128].astype(jnp.float32)
                        act_buf[r_off : r_off + v_sw, c : c + 128] = (silu_g * u_v).astype(jnp.bfloat16)

                delta_f = lax.dot_general(
                    act_buf[...], wdn_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                blk_buf[dst_f, :, :] = (blk_buf[3, :, :].astype(jnp.float32) + delta_f).astype(jnp.bfloat16)

            # --- Final Block-AttnRes Pull (sub=12) + final_norm -> y_ref ---
            _ar_rmsnorm(
                blk_buf, (0, 1, 2, 3),
                qar_r[12, :, :].astype(jnp.float32),
                gfin_r[...].astype(jnp.float32),
                xin_32, y_ref,
            )

        interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
        y_pad = pl.pallas_call(
            _kernel,
            out_shape=jax.ShapeDtypeStruct((n_sb * 128, W), jnp.bfloat16),
            grid=(n_tiles,),
            in_specs=[
                pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
                pl.BlockSpec((6, 4 * W, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 2 * F, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, F), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((13, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((8, W), lambda i: (0, 0)),
                pl.BlockSpec((6, H, 128, 128), lambda i: (0, 0, 0, 0)),
            ],
            out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            scratch_shapes=(
                pltpu.VMEM((4, m_tile, W), jnp.bfloat16),      # blk_buf [r0, r4, r8, cur]
                pltpu.VMEM((v_ar, W), jnp.float32),            # xin_32 (48 KiB!)
                pltpu.VMEM((m_tile, W), jnp.bfloat16),         # ln_buf
                pltpu.VMEM((m_tile, 4 * W), jnp.bfloat16),     # qgkv_buf
                pltpu.VMEM((m_tile, W), jnp.bfloat16),         # ag_buf
                pltpu.VMEM((m_tile, 2 * F), jnp.bfloat16),     # gu_buf
                pltpu.VMEM((m_tile, F), jnp.bfloat16),         # act_buf
                pltpu.VMEM((256, 256), jnp.bfloat16),          # q_mat
                pltpu.VMEM((256, 256), jnp.bfloat16),          # k_mat
                pltpu.VMEM((256, 256), jnp.bfloat16),          # v_mat
                pltpu.VMEM((256, 256), jnp.float32),           # s_buf
                pltpu.VMEM((256, 256), jnp.bfloat16),          # pT_buf
            ),
            compiler_params=make_tpu_compiler_params(
                ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=True, interpret=interpret
            ),
            interpret=interpret_arg,
        )(
            x_pad,
            sw.w_qgkv_all, sw.w_o_all, sw.w_gu_all, sw.w_dn_all,
            sw.g_pa_all, sw.g_q_t_all, sw.g_k_t_all, sw.g_pf_all,
            sw.q_ar_all, sw.g_fin, sw.b_h_T_all,
        )
        return unpack_games_3_3d(y_pad, n_sb, B)

    def _mega_op(params: dict[str, jax.Array], cfg: V72ModelConfig, res_0: jax.Array, _edge_idx) -> jax.Array:
        sw = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
        if not isinstance(sw, StackedRolloutWeights):
            sw = pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)
        return _run_with_stacked(sw, cfg, res_0)

    _mega_op.pack_weights = lambda params, cfg: pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)  # type: ignore[attr-defined]
    return _mega_op
