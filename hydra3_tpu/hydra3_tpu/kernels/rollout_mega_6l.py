"""Kernel 3B (Wave-5/6 SOL): 6-Layer Vertical VMEM Rollout Mega-Kernel for TPU v6e.

Wave-5/6 hardware upgrades over Wave-4:
- 3-Game [128, 128] Dual-Head Paired MXU Attention (2.0x fewer MXU cycles, 2.0x fewer
  VPU/EUP/XLU elements, 16-VREG spill-free softmax, 4.0x smaller b_2h VMEM).
- Raises `m_tile` from 256 -> 512 (B<=512) / 1024 (B>=1024) via VMEM-staged `fori_loop`
  so w_qgkv, w_o, w_gu, w_down saturate BOTH 256x256 MXUs!
- Zero-stack `exp2` Block-AttnRes (eliminates `jnp.stack + jax.nn.softmax` overhead).
- Pre-stacked weight bundle helper (`pack_rollout_weights`) eliminates 192x/gen 26.1 MiB
  `jnp.stack` weight copies during Rollout & Dual-EMA Sweep!
- Full v6e Mosaic `CompilerParams` (`vmem_limit_bytes`, `XLA_TPU_FORCE_LP_LLO_SCHEDULER`,
  `disable_bounds_checks`).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np

from ..config import V72ModelConfig
from . import make_tpu_compiler_params, pl, pltpu
from .attn_s39_packed import _LOG2E, _build_packed_128_tables, pack_games_3_3d, unpack_games_3_3d


class StackedRolloutWeights(NamedTuple):
    """Pre-stacked 6-layer BF16 weights + MXU-expanded b_2h_log2 for zero-stack rollout/sweep."""

    w_qgkv_all: jax.Array   # [6, 4W, W] bf16
    w_o_all: jax.Array      # [6, W, W] bf16
    w_gu_all: jax.Array     # [6, 2F, W] bf16
    w_dn_all: jax.Array     # [6, W, F] bf16
    g_pa_all: jax.Array     # [6, 8, W] bf16
    g_q_all: jax.Array      # [6, 8, W] bf16
    g_k_all: jax.Array      # [6, 8, W] bf16
    g_pf_all: jax.Array     # [6, 8, W] bf16
    q_ar_all: jax.Array     # [13, 8, W] bf16
    g_fin: jax.Array        # [8, W] bf16
    b_2h_all: jax.Array     # [6, H//2, 128, 256] f32


def pack_rollout_weights(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    e128_oh_bf16: jax.Array,
    mask_128_f32: jax.Array,
) -> StackedRolloutWeights:
    """Stack all 6 layers' weights once outside rollout/sweep loops (saves 192x 26.1 MiB copies!)."""
    W = cfg.width
    H = cfg.heads

    def _s8(arrs):
        return jnp.stack([jnp.broadcast_to(a.astype(jnp.bfloat16)[None, :], (8, W)) for a in arrs], axis=0)

    bg_all = jnp.stack([params[f"layers.{l}.b_graph"].astype(jnp.bfloat16) for l in range(6)], axis=0)
    b_128 = (
        lax.dot_general(
            bg_all.reshape(6 * H, 16), e128_oh_bf16, (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(6, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    b_2h_all = jnp.concatenate([b_128[:, 0::2, :, :], b_128[:, 1::2, :, :]], axis=-1)  # [6, H//2, 128, 256]

    return StackedRolloutWeights(
        w_qgkv_all=jnp.stack([params[f"layers.{l}.w_qgkv"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_o_all=jnp.stack([params[f"layers.{l}.w_o"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_gu_all=jnp.stack([params[f"layers.{l}.w_gate_up"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_dn_all=jnp.stack([params[f"layers.{l}.w_down"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        g_pa_all=_s8([params[f"layers.{l}.gamma_pre_attn"] for l in range(6)]),
        g_q_all=_s8([params[f"layers.{l}.gamma_q"] for l in range(6)]),
        g_k_all=_s8([params[f"layers.{l}.gamma_k"] for l in range(6)]),
        g_pf_all=_s8([params[f"layers.{l}.gamma_pre_ffn"] for l in range(6)]),
        q_ar_all=_s8([params[f"attnres.q.{s}"] for s in range(13)]),
        g_fin=jnp.broadcast_to(params["final_norm.gamma"].astype(jnp.bfloat16)[None, :], (8, W)),
        b_2h_all=b_2h_all,
    )


def make_rollout_mega_6l_op(edge_type_39: np.ndarray, *, interpret: bool = False):
    """Build Wave-5/6 3-game Dual-Head 6-layer vertical VMEM rollout mega-kernel."""
    _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_bf16 = jnp.asarray(e128_oh_np, dtype=jnp.bfloat16)

    def _run_with_stacked(sw: StackedRolloutWeights, cfg: V72ModelConfig, res_0: jax.Array) -> jax.Array:
        assert cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        B, S, W = res_0.shape
        assert S == 39
        H = cfg.heads
        F = cfg.ff_dim
        eps = cfg.rms_eps
        n_pairs = H // 2

        # Saturate both 256x256 MXUs: m_tile=1024 for B>=1024, 512 for B>=256, 128 for tiny tests
        sb_per_tile = 8 if B >= 1024 else (4 if B >= 12 else 1)
        x_sb, n_sb, _ = pack_games_3_3d(res_0.astype(jnp.bfloat16), align_sb=sb_per_tile)
        x_pad = x_sb.reshape(n_sb * 128, W)
        m_tile = sb_per_tile * 128
        n_tiles = n_sb // sb_per_tile

        def _rmsnorm_mt(x_bf: jax.Array, g_8w: jax.Array) -> jax.Array:
            xf = x_bf.astype(jnp.float32)
            rstd = lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
            return (
                (xf * rstd).reshape(m_tile // 8, 8, W) * g_8w.astype(jnp.float32)[None, :, :]
            ).reshape(m_tile, W).astype(jnp.bfloat16)

        def _attnres_mt(srcs: list[jax.Array], q_8w: jax.Array) -> jax.Array:
            M = len(srcs)
            if M == 1:
                return srcs[0]
            qv = q_8w.astype(jnp.float32)[None, :, :]
            xs_f = []
            logits = []
            for k in range(M):
                sf = srcs[k].astype(jnp.float32)
                xs_f.append(sf)
                rk = lax.rsqrt(jnp.mean(sf * sf, axis=-1) + eps)
                dk = jnp.sum(sf.reshape(m_tile // 8, 8, W) * qv, axis=-1).reshape(m_tile)
                logits.append(dk * rk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            acc = jnp.zeros((m_tile, W), dtype=jnp.float32)
            for k in range(M):
                acc = acc + (exps[k] * inv_s)[:, None] * xs_f[k]
            return acc.astype(jnp.bfloat16)

        def _kernel(
            x_ref, wqgkv_r, wo_r, wgu_r, wdn_r,
            gpa_r, gq_r, gk_r, gpf_r, qar_r, gfin_r, b2h_r,
            y_ref, qgkv_buf, ag_buf,
        ):
            col_idx = jnp.arange(128, dtype=jnp.int32)[None, :]
            m0 = col_idx < 64
            m1 = col_idx >= 64
            scale_log2 = jnp.float32(0.125 * _LOG2E)
            inv64 = jnp.float32(1.0 / 64.0)

            stem_0 = x_ref[...]  # [m_tile, W] bf16
            blocks: list[jax.Array] = [stem_0]
            cur_blk: jax.Array | None = None

            for l in range(6):
                sub_a = 2 * l
                sub_f = 2 * l + 1

                # --- Attention Sublayer (full m_tile w_qgkv + fori_loop 3-game dual-head attn + w_o) ---
                srcs_a = blocks if cur_blk is None else blocks + [cur_blk]
                attn_in = _attnres_mt(srcs_a, qar_r[sub_a, :, :])
                ln_a = _rmsnorm_mt(attn_in, gpa_r[l, :, :])
                qgkv_buf[...] = lax.dot_general(
                    ln_a, wqgkv_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

                gq_l = gq_r[l, :, :].astype(jnp.float32)
                gk_l = gk_r[l, :, :].astype(jnp.float32)

                def _sb_attn(sb, _):
                    sl = pl.ds(sb * 128, 128)
                    qgkv = qgkv_buf[sl, :]
                    out_pairs = []
                    for p in range(n_pairs):
                        c0 = p * 128
                        q_p = qgkv[:, c0 : c0 + 128].astype(jnp.float32)
                        g_p = qgkv[:, W + c0 : W + c0 + 128].astype(jnp.float32)
                        k_p = qgkv[:, 2 * W + c0 : 2 * W + c0 + 128].astype(jnp.float32)
                        v_p = qgkv[:, 3 * W + c0 : 3 * W + c0 + 128]

                        gq_p = gq_l[:, c0 : c0 + 128]
                        gk_p = gk_l[:, c0 : c0 + 128]

                        q_sq = q_p * q_p
                        qs0 = jnp.sum(jnp.where(m0, q_sq, 0.0), axis=-1, keepdims=True) * inv64
                        qs1 = jnp.sum(jnp.where(m1, q_sq, 0.0), axis=-1, keepdims=True) * inv64
                        rq = lax.rsqrt(jnp.where(m0, qs0, qs1) + eps)
                        qn = ((q_p * rq).reshape(16, 8, 128) * gq_p[None, :, :]).reshape(128, 128).astype(jnp.bfloat16)

                        k_sq = k_p * k_p
                        ks0 = jnp.sum(jnp.where(m0, k_sq, 0.0), axis=-1, keepdims=True) * inv64
                        ks1 = jnp.sum(jnp.where(m1, k_sq, 0.0), axis=-1, keepdims=True) * inv64
                        rk = lax.rsqrt(jnp.where(m0, ks0, ks1) + eps)
                        kn = ((k_p * rk).reshape(16, 8, 128) * gk_p[None, :, :]).reshape(128, 128).astype(jnp.bfloat16)

                        k_2h = jnp.concatenate(
                            [jnp.where(m0, kn, jnp.bfloat16(0.0)), jnp.where(m1, kn, jnp.bfloat16(0.0))], axis=0
                        )
                        s_2h = (
                            lax.dot_general(qn, k_2h, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                            * scale_log2
                            + b2h_r[l, p, :, :]
                        )
                        s0 = s_2h[:, :128]
                        mx0 = jnp.max(s0, axis=-1, keepdims=True)
                        e0 = jnp.exp2(s0 - mx0)
                        p0 = (e0 * lax.reciprocal(jnp.sum(e0, axis=-1, keepdims=True))).astype(jnp.bfloat16)

                        s1 = s_2h[:, 128:]
                        mx1 = jnp.max(s1, axis=-1, keepdims=True)
                        e1 = jnp.exp2(s1 - mx1)
                        p1 = (e1 * lax.reciprocal(jnp.sum(e1, axis=-1, keepdims=True))).astype(jnp.bfloat16)

                        p_2h = jnp.concatenate([p0, p1], axis=1)
                        v_2h = jnp.concatenate(
                            [jnp.where(m0, v_p, jnp.bfloat16(0.0)), jnp.where(m1, v_p, jnp.bfloat16(0.0))], axis=0
                        )
                        o_raw = lax.dot_general(p_2h, v_2h, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
                        out_pairs.append((o_raw * jax.nn.sigmoid(g_p)).astype(jnp.bfloat16))
                    ag_buf[sl, :] = jnp.concatenate(out_pairs, axis=-1)
                    return None

                lax.fori_loop(0, sb_per_tile, _sb_attn, None)

                delta_a = lax.dot_general(
                    ag_buf[...], wo_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                if sub_a % 4 == 0:
                    cur_blk = delta_a.astype(jnp.bfloat16)
                else:
                    assert cur_blk is not None
                    cur_blk = (cur_blk.astype(jnp.float32) + delta_a).astype(jnp.bfloat16)

                # --- FFN Sublayer (full m_tile SwiGLU!) ---
                assert cur_blk is not None
                ffn_in = _attnres_mt(blocks + [cur_blk], qar_r[sub_f, :, :])
                ln_f = _rmsnorm_mt(ffn_in, gpf_r[l, :, :])
                gu = lax.dot_general(
                    ln_f, wgu_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                g_f = gu[:, :F].astype(jnp.float32)
                u_f = gu[:, F:].astype(jnp.float32)
                act = (jax.nn.silu(g_f) * u_f).astype(jnp.bfloat16)
                delta_f = lax.dot_general(
                    act, wdn_r[l, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                cur_blk = (cur_blk.astype(jnp.float32) + delta_f).astype(jnp.bfloat16)

                if (sub_f + 1) % 4 == 0:
                    blocks.append(cur_blk)
                    cur_blk = None

            srcs_fin = blocks if cur_blk is None else blocks + [cur_blk]
            fin_in = _attnres_mt(srcs_fin, qar_r[12, :, :])
            y_ref[...] = _rmsnorm_mt(fin_in, gfin_r[...])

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
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((13, 8, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((8, W), lambda i: (0, 0)),
                pl.BlockSpec((6, n_pairs, 128, 256), lambda i: (0, 0, 0, 0)),
            ],
            out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            scratch_shapes=(
                pltpu.VMEM((m_tile, 4 * W), jnp.bfloat16),
                pltpu.VMEM((m_tile, W), jnp.bfloat16),
            ),
            compiler_params=make_tpu_compiler_params(
                ("parallel",), vmem_limit_mib=64, fuse_transposed_lhs=False, interpret=interpret
            ),
            interpret=interpret_arg,
        )(
            x_pad,
            sw.w_qgkv_all, sw.w_o_all, sw.w_gu_all, sw.w_dn_all,
            sw.g_pa_all, sw.g_q_all, sw.g_k_all, sw.g_pf_all,
            sw.q_ar_all, sw.g_fin, sw.b_2h_all,
        )
        return unpack_games_3_3d(y_pad, n_sb, B)

    def _mega_op(params: dict[str, jax.Array], cfg: V72ModelConfig, res_0: jax.Array, _edge_idx) -> jax.Array:
        sw = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
        if not isinstance(sw, StackedRolloutWeights):
            sw = pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)
        return _run_with_stacked(sw, cfg, res_0)

    _mega_op.pack_weights = lambda params, cfg: pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)  # type: ignore[attr-defined]
    return _mega_op
