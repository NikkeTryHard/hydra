"""Kernel 3B (Tier 2): 6-Layer Vertical VMEM Rollout Mega-Kernel for TPU v6e.

Stages ALL D=6 Transformer layers' weights (26.1 MiB BF16 for 14m / 39.8 MiB for 21m)
ONCE into VMEM at kernel entry, then streams 6-game 256-token superblocks vertically
through ALL 6 layers (Block-AttnRes -> Pre-Attn RMSNorm -> w_qgkv -> QK-RMSNorm ->
1-pass exp2 S=39 Graph-Bias G1 Attn -> w_o -> Block-AttnRes -> Pre-FFN RMSNorm ->
w_gate_up -> SwiGLU -> w_down) + Final Block-AttnRes + Final RMSNorm with ZERO
intermediate HBM activation reads or writes!

Accelerates ALL forward-only passes in Hydra3 v7.2:
  1. Rollout Actor inference
  2. Post-rollout Actor-EMA sweep
  3. Post-rollout PrivQ-EMA sweep + bootstrap
"""

from __future__ import annotations

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np

from ..config import V72ModelConfig
from . import pl, pltpu
from .attn_s39_packed import _LOG2E, _build_packed_256_tables, _pack_games_6, _unpack_games_6


def make_rollout_mega_6l_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build vertical VMEM 6-layer inference mega-kernel matching backbone_forward."""
    _, mask_256_np, e256_oh_np, _ = _build_packed_256_tables(edge_type_39)
    mask_256_f32 = jnp.asarray(mask_256_np, dtype=jnp.float32)
    e256_oh_bf16 = jnp.asarray(e256_oh_np, dtype=jnp.bfloat16)  # [16, 65536] exact 0/1

    def _mega_op(params: dict[str, jax.Array], cfg: V72ModelConfig, res_0: jax.Array, _edge_idx) -> jax.Array:
        assert cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        B, S, W = res_0.shape
        assert S == 39
        H = cfg.heads
        F = cfg.ff_dim
        eps = cfg.rms_eps
        n_pairs = H // 2

        sb_per_tile = 1
        x_pad, n_sb, _ = _pack_games_6(res_0.astype(jnp.bfloat16), sb_per_tile)
        m_tile = sb_per_tile * 256
        n_tiles = n_sb // sb_per_tile

        # Stack all 6 layers' weights cleanly along leading axis [6, ...] (DMA'd ONCE into VMEM!)
        w_qgkv_all = jnp.stack([params[f"layers.{l}.w_qgkv"].astype(jnp.bfloat16) for l in range(6)], axis=0)
        w_o_all = jnp.stack([params[f"layers.{l}.w_o"].astype(jnp.bfloat16) for l in range(6)], axis=0)
        w_gu_all = jnp.stack([params[f"layers.{l}.w_gate_up"].astype(jnp.bfloat16) for l in range(6)], axis=0)
        w_dn_all = jnp.stack([params[f"layers.{l}.w_down"].astype(jnp.bfloat16) for l in range(6)], axis=0)

        def _stack_8w(arrs):
            return jnp.stack([jnp.broadcast_to(a.astype(jnp.bfloat16)[None, :], (8, W)) for a in arrs], axis=0)

        g_pa_all = _stack_8w([params[f"layers.{l}.gamma_pre_attn"] for l in range(6)])
        g_q_all = _stack_8w([params[f"layers.{l}.gamma_q"] for l in range(6)])
        g_k_all = _stack_8w([params[f"layers.{l}.gamma_k"] for l in range(6)])
        g_pf_all = _stack_8w([params[f"layers.{l}.gamma_pre_ffn"] for l in range(6)])
        q_ar_all = _stack_8w([params[f"attnres.q.{s}"] for s in range(13)])
        g_fin = jnp.broadcast_to(params["final_norm.gamma"].astype(jnp.bfloat16)[None, :], (8, W))

        # Single zero-gather MXU matmul expands all 6 layers' b_graph [6*H, 16] -> [6, H, 256, 256] f32!
        bg_all = jnp.stack([params[f"layers.{l}.b_graph"].astype(jnp.bfloat16) for l in range(6)], axis=0)
        b_full_all = (
            lax.dot_general(
                bg_all.reshape(6 * H, 16),
                e256_oh_bf16,
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ).reshape(6, H, 256, 256)
            * jnp.float32(_LOG2E)
            + mask_256_f32[None, None, :, :]
        )  # [6, H, 256, 256] f32

        def _rmsnorm_256(x_bf: jax.Array, g_8w: jax.Array) -> jax.Array:
            xf = x_bf.astype(jnp.float32)
            rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
            return ((xf * rstd).reshape(32, 8, W) * g_8w.astype(jnp.float32)[None, :, :]).reshape(256, W).astype(jnp.bfloat16)

        def _attnres_256(srcs: list[jax.Array], q_8w: jax.Array) -> jax.Array:
            if len(srcs) == 1:
                return srcs[0]
            qf = q_8w[0:1, :].astype(jnp.float32)  # [1, W] — wait: use (32, 8, W) native broadcast!
            # Native (32, 8, W) dot without 1D->2D layout cast:
            q_v = q_8w.astype(jnp.float32)[None, :, :]  # [1, 8, W]
            logits = []
            xs_f = []
            for s_bf in srcs:
                sf = s_bf.astype(jnp.float32)
                xs_f.append(sf)
                rstd = lax.rsqrt(jnp.mean(sf * sf, axis=-1) + eps)  # [256]
                dot = jnp.sum(sf.reshape(32, 8, W) * q_v, axis=-1).reshape(256)
                logits.append(dot * rstd)
            log_st = jnp.stack(logits, axis=0)  # [M, 256]
            alpha = jax.nn.softmax(log_st, axis=0)  # [M, 256]
            acc = jnp.zeros((256, W), dtype=jnp.float32)
            for idx, sf in enumerate(xs_f):
                acc = acc + alpha[idx, :, None] * sf
            return acc.astype(jnp.bfloat16)

        def _kernel(
            x_ref, wqgkv_r, wo_r, wgu_r, wdn_r,
            gpa_r, gq_r, gk_r, gpf_r, qar_r, gfin_r, bfull_r,
            y_ref,
        ):
            col_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
            m0 = col_idx < 64
            m1 = col_idx >= 64
            scale_log2 = jnp.float32(0.125 * _LOG2E)

            for sb in range(sb_per_tile):
                sl = pl.ds(sb * 256, 256)
                stem_0 = x_ref[sl, :]  # [256, W] bf16
                blocks: list[jax.Array] = [stem_0]
                cur_blk: jax.Array | None = None

                for l in range(6):
                    sub_a = 2 * l
                    sub_f = 2 * l + 1

                    # --- Attention Sublayer ---
                    srcs_a = blocks if cur_blk is None else blocks + [cur_blk]
                    attn_in = _attnres_256(srcs_a, qar_r[sub_a, :, :])
                    ln_a = _rmsnorm_256(attn_in, gpa_r[l, :, :])

                    qgkv = lax.dot_general(
                        ln_a, wqgkv_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)

                    gq = gq_r[l, :, :].astype(jnp.float32)
                    gk = gk_r[l, :, :].astype(jnp.float32)
                    out_pairs = []
                    for p in range(n_pairs):
                        c0 = p * 128
                        q_p = qgkv[:, c0 : c0 + 128].astype(jnp.float32)
                        g_p = qgkv[:, W + c0 : W + c0 + 128].astype(jnp.float32)
                        k_p = qgkv[:, 2 * W + c0 : 2 * W + c0 + 128].astype(jnp.float32)
                        v_p = qgkv[:, 3 * W + c0 : 3 * W + c0 + 128]
                        gq_p = gq[:, c0 : c0 + 128]
                        gk_p = gk[:, c0 : c0 + 128]

                        q_sq = q_p * q_p
                        qs0 = jnp.sum(jnp.where(m0, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                        qs1 = jnp.sum(jnp.where(m1, q_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                        rq = lax.rsqrt(jnp.where(m0, qs0, qs1) + eps)
                        qn = ((q_p * rq).reshape(32, 8, 128) * gq_p[None, :, :]).reshape(256, 128).astype(jnp.bfloat16)

                        k_sq = k_p * k_p
                        ks0 = jnp.sum(jnp.where(m0, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                        ks1 = jnp.sum(jnp.where(m1, k_sq, 0.0), axis=-1, keepdims=True) * (1.0 / 64.0)
                        rk = lax.rsqrt(jnp.where(m0, ks0, ks1) + eps)
                        kn = ((k_p * rk).reshape(32, 8, 128) * gk_p[None, :, :]).reshape(256, 128).astype(jnp.bfloat16)

                        h0, h1 = 2 * p, 2 * p + 1
                        q0, k0 = jnp.where(m0, qn, jnp.bfloat16(0.0)), jnp.where(m0, kn, jnp.bfloat16(0.0))
                        s0 = lax.dot_general(q0, k0, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        s0 = s0 * scale_log2 + bfull_r[l, h0, :, :]
                        e0 = jnp.exp2(s0 - jnp.max(s0, axis=-1, keepdims=True))
                        p0 = (e0 * lax.reciprocal(jnp.sum(e0, axis=-1, keepdims=True))).astype(jnp.bfloat16)
                        o0 = lax.dot_general(p0, v_p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                        q1, k1 = jnp.where(m1, qn, jnp.bfloat16(0.0)), jnp.where(m1, kn, jnp.bfloat16(0.0))
                        s1 = lax.dot_general(q1, k1, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                        s1 = s1 * scale_log2 + bfull_r[l, h1, :, :]
                        e1 = jnp.exp2(s1 - jnp.max(s1, axis=-1, keepdims=True))
                        p1 = (e1 * lax.reciprocal(jnp.sum(e1, axis=-1, keepdims=True))).astype(jnp.bfloat16)
                        o1 = lax.dot_general(p1, v_p, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

                        o_raw = jnp.where(m0, o0, o1)
                        out_pairs.append((o_raw * jax.nn.sigmoid(g_p)).astype(jnp.bfloat16))

                    attn_gated = jnp.concatenate(out_pairs, axis=-1)
                    delta_a = lax.dot_general(
                        attn_gated, wo_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)

                    if sub_a % 4 == 0:
                        cur_blk = delta_a
                    else:
                        assert cur_blk is not None
                        cur_blk = (cur_blk.astype(jnp.float32) + delta_a.astype(jnp.float32)).astype(jnp.bfloat16)

                    # --- FFN Sublayer ---
                    srcs_f = blocks + [cur_blk]
                    ffn_in = _attnres_256(srcs_f, qar_r[sub_f, :, :])
                    ln_f = _rmsnorm_256(ffn_in, gpf_r[l, :, :])
                    gu = lax.dot_general(
                        ln_f, wgu_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)
                    act = (jax.nn.silu(gu[:, :F].astype(jnp.float32)) * gu[:, F:].astype(jnp.float32)).astype(jnp.bfloat16)
                    delta_f = lax.dot_general(
                        act, wdn_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)

                    cur_blk = (cur_blk.astype(jnp.float32) + delta_f.astype(jnp.float32)).astype(jnp.bfloat16)
                    if (sub_f + 1) % 4 == 0:
                        blocks.append(cur_blk)
                        cur_blk = None

                # --- Final AttnRes + Final RMSNorm ---
                fin_in = _attnres_256(blocks, qar_r[12, :, :])
                y_ref[sl, :] = _rmsnorm_256(fin_in, gfin_r[...])

        interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
        y_pad = pl.pallas_call(
            _kernel,
            out_shape=jax.ShapeDtypeStruct((n_sb * 256, W), jnp.bfloat16),
            grid=(n_tiles,),
            in_specs=[
                pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
                pl.BlockSpec((6, 4 * W, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 2 * F, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, F), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((13, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((8, W), lambda i: (0, 0)),
                pl.BlockSpec((6, H, 256, 256), lambda i: (0, 0, 0, 0)),
            ],
            out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
            interpret=interpret_arg,
        )(
            x_pad, w_qgkv_all, w_o_all, w_gu_all, w_dn_all,
            g_pa_all, g_q_all, g_k_all, g_pf_all, q_ar_all, g_fin, b_full_all,
        )
        return _unpack_games_6(y_pad, n_sb, B)

    return _mega_op
