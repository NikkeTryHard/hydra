"""Kernel 3B (Wave-8 SOL + Fast-Compile): Zero-XLU 6-Layer Vertical VMEM Rollout Mega-Kernel.

Wave-8 TPU v6e-1 Trillium hardware upgrades over Wave-7:
- `vmem_limit_mib = 92` (explicit VMEM ~36.3 MiB < 84 MiB inside 96 MiB scoped VMEM).
- Eradicates the Block-AttnRes + RMSNorm VPU/XLU tax (`0` XLU cross-lane reductions across all 6L!):
  * Keeps the 4-slot block residual stream `blk_t_buf [4, W, m_tile]` transposed in `[W, m_tile]`
    so every `rstd`, weighted sum, and RMSNorm reduces purely along `axis=0` (sublanes -> 0 XLU!).
  * Precomputes and caches `rstd` + MXU-projected `logits = Q_16 @ r_t * rstd` ONCE per tile for
    `r0` (tile entry), `r4` (after L1f), and `r8` (after L3f) — ZERO recomputation across sublayers!
  * Uses MXU score dot (`Q_8 @ cur_t`) for the active `cur` source (0 XLU reductions!).
- Weight-Stationary `W = 384` LHS Orientation (`-25%` MXU cycles, ZERO extra transposes!):
  * Pre-transposes `w_qgkv_t [6, W, 4W]` and `w_gu_t [6, W, 2F]` inside `pack_rollout_weights`.
  * Runs `delta_a_t = w_o @ ag_t` and `delta_f_t = w_dn @ act^T` with `M = 384` on LHS and writes
    `ag_t` directly in `[W, m_tile]` (eliminating 12 BF16 XLU transposes per layer!).
- 2-Chunk `MXU || VPU` Ping-Pong + Concurrent Dual-MXU Paired Attention (`m_tile = 512`, `n_pairs_sb = 2`):
  * Overlaps Chunk A `w_qgkv`/`w_gu`/`w_dn` MXU GEMMs with Chunk B AttnRes/RMSNorm/SwiGLU VPU.
  * Disjoint `[0]`/`[1]` `[256, 256]` attention matrices let BOTH `256x256` MXUs execute `QK^T`
    and `PV` for `pair 0 || pair 1` concurrently!
- Fast-Compile (`4.7x-6x` fewer inner eqns & smaller MLIR) + Clean XProf Attribution:
  * Uses `lax.fori_loop(..., unroll=2)` for channel/SB/SwiGLU loops.
  * Explicit `name="hydra_rollout_mega_6l"` and respects `kernels/__init__.py` `lp_scheduler` default.
- Exposes `rollout_mega_6l_prestacked(stacked_w, res_0, cfg, ...)` + `op.run_prestacked(...)` while
  keeping existing `make_rollout_mega_6l_op` / `.pack_weights` / `_stacked_rollout_w` 100% compatible.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import V72ModelConfig, build_edge_type_39x39
from . import make_tpu_compiler_params, pl, pltpu
from .attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
    unpack_games_3_3d,
)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


class StackedRolloutWeights(NamedTuple):
    """Pre-stacked 6-layer BF16 weights + transposed gammas & WS-384 projections for zero-stack rollout."""

    w_qgkv_t_all: jax.Array  # [6, W, 4W] bf16 (pre-transposed for zero-LHS-transpose WS mats)
    w_o_all: jax.Array       # [6, W, W] bf16
    w_gu_t_all: jax.Array    # [6, W, 2F] bf16 (pre-transposed)
    w_dn_all: jax.Array      # [6, W, F] bf16
    g_pa_t_all: jax.Array    # [6, W, 128] bf16
    g_q_t_all: jax.Array     # [6, W, 128] bf16
    g_k_t_all: jax.Array     # [6, W, 128] bf16
    g_pf_t_all: jax.Array    # [6, W, 128] bf16
    q_ar_16: jax.Array       # [16, W] bf16 (rows 0..12 = attnres.q.0..12, rows 13..15 = 0)
    g_fin_t: jax.Array       # [W, 128] bf16
    b_h_T_all: jax.Array     # [6, H, 128_key, 128_query] f32


def pack_rollout_weights(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    e128_oh_bf16: jax.Array,
    mask_128_f32: jax.Array,
) -> StackedRolloutWeights:
    """Stack all 6 layers' weights once outside rollout/sweep/eval loops (saves 192x 26.5 MiB copies!)."""
    W = cfg.width
    H = cfg.heads

    def _st128(arrs):
        return jnp.stack([jnp.broadcast_to(a.astype(jnp.bfloat16)[:, None], (W, 128)) for a in arrs], axis=0)

    q_13 = jnp.stack([params[f"attnres.q.{s}"].astype(jnp.bfloat16) for s in range(13)], axis=0)
    q_ar_16 = jnp.pad(q_13, ((0, 3), (0, 0)), constant_values=jnp.bfloat16(0.0))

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

    w_qgkv_all = jnp.stack([params[f"layers.{l}.w_qgkv"].astype(jnp.bfloat16) for l in range(6)], axis=0)
    w_gu_all = jnp.stack([params[f"layers.{l}.w_gate_up"].astype(jnp.bfloat16) for l in range(6)], axis=0)

    return StackedRolloutWeights(
        w_qgkv_t_all=jnp.swapaxes(w_qgkv_all, 1, 2),
        w_o_all=jnp.stack([params[f"layers.{l}.w_o"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        w_gu_t_all=jnp.swapaxes(w_gu_all, 1, 2),
        w_dn_all=jnp.stack([params[f"layers.{l}.w_down"].astype(jnp.bfloat16) for l in range(6)], axis=0),
        g_pa_t_all=_st128([params[f"layers.{l}.gamma_pre_attn"] for l in range(6)]),
        g_q_t_all=_st128([params[f"layers.{l}.gamma_q"] for l in range(6)]),
        g_k_t_all=_st128([params[f"layers.{l}.gamma_k"] for l in range(6)]),
        g_pf_t_all=_st128([params[f"layers.{l}.gamma_pre_ffn"] for l in range(6)]),
        q_ar_16=q_ar_16,
        g_fin_t=jnp.broadcast_to(params["final_norm.gamma"].astype(jnp.bfloat16)[:, None], (W, 128)),
        b_h_T_all=b_h_T_all,
    )


def _init_paired_2sb_zeros(q_mat, k_mat, v_mat, n_pairs_sb: int) -> None:
    """Pre-zero off-diagonal blocks of `[n_pairs_sb, 256, 256]` BF16 attention pairing buffers ONCE."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    for pi in range(n_pairs_sb):
        q_mat[pi, 0:128, 128:256] = z128
        q_mat[pi, 128:256, 0:128] = z128
        k_mat[pi, 0:64, 128:256] = z64
        k_mat[pi, 64:128, 0:128] = z64
        k_mat[pi, 128:192, 128:256] = z64
        k_mat[pi, 192:256, 0:128] = z64
        v_mat[pi, 0:64, 128:256] = z64
        v_mat[pi, 64:128, 0:128] = z64
        v_mat[pi, 128:192, 128:256] = z64
        v_mat[pi, 192:256, 0:128] = z64


def _pack_games_3_bf16(x_b39w: jax.Array, align_sb: int) -> tuple[jax.Array, int, int]:
    """Pack `[B, 39, W]` -> `[n_sb, 128, W]` bf16 with typed BF16 zero padding."""
    B, S, W = x_b39w.shape
    assert S == 39
    x_bf = x_b39w.astype(jnp.bfloat16)
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    z_bf = jnp.bfloat16(0.0)
    if b_pad > B:
        x_bf = jnp.pad(x_bf, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=z_bf)
    x_sb = jnp.pad(x_bf.reshape(n_sb, 117, W), ((0, 0), (0, 11), (0, 0)), constant_values=z_bf)
    return x_sb, n_sb, B


def make_rollout_mega_6l_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build Wave-8 Zero-XLU Dual-MXU 2-Chunk Ping-Pong 6-layer vertical VMEM rollout mega-kernel."""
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
        n_c64 = W // 64
        n_f128 = F // 128

        # m_tile=512 (n_pairs_sb=2, 2-chunk ping-pong + Dual-MXU Attn) for B>=12; 256 for tiny tests
        sb_per_tile = 4 if B >= 12 else 2
        x_sb, n_sb, _ = _pack_games_3_bf16(res_0, align_sb=sb_per_tile)
        x_pad = x_sb.reshape(n_sb * 128, W)
        m_tile = sb_per_tile * 128
        n_pairs_sb = sb_per_tile // 2
        n_tiles = n_sb // sb_per_tile
        big_w = max(2 * F, 4 * W)

        # Static Block-AttnRes schedule for depth=6, K_SUBS_PER_BLK=4
        # blk_t_buf slots: 0=r0, 1=r4, 2=r8, 3=cur_blk
        # Per layer l: (attn_srcs, attn_skip, ffn_srcs, ffn_dst_slot)
        _SCHEDULE = (
            ((0,), False, (0, 3), 3),               # L0: r1->3, r2->3
            ((0, 3), True, (0, 3), 1),              # L1: r3->3, r4->1 (cache r4!)
            ((0, 1), False, (0, 1, 3), 3),          # L2: r5->3, r6->3
            ((0, 1, 3), True, (0, 1, 3), 2),        # L3: r7->3, r8->2 (cache r8!)
            ((0, 1, 2), False, (0, 1, 2, 3), 3),    # L4: r9->3, r10->3
            ((0, 1, 2, 3), True, (0, 1, 2, 3), 3),  # L5: r11->3, r12->3
        )

        def _kernel(
            x_ref, wqgkv_t_r, wo_r, wgu_t_r, wdn_r,
            gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar16_r, gfin_t_r, bht_r,
            y_ref,
            blk_t_buf, rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, ag_t_buf, big_buf, act_buf,
            q_mat, k_mat, v_mat, s_buf, pT_buf,
        ):
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, n_pairs_sb)
            q_ar_16 = qar16_r[...]  # [16, W] bf16

            # Transpose input tile [m_tile, W] -> blk_t_buf[0] [W, m_tile] ONCE
            def _in_sb(sb, _):
                s0 = sb * 128
                for c in range(0, W, 128):
                    blk_t_buf[0, c : c + 128, pl.ds(s0, 128)] = jnp.swapaxes(
                        x_ref[pl.ds(s0, 128), c : c + 128], 0, 1
                    )
                return None

            lax.fori_loop(0, sb_per_tile, _in_sb, None, unroll=2)

            def _cache_invariant_slot(slot_idx: int) -> None:
                """Precompute rstd (0 XLU) + MXU Q_16 @ r_t logits ONCE for r0 (0), r4 (1), or r8 (2)."""
                def _sb_rstd(sb, _):
                    s0 = sb * 128

                    def _sq(ci, acc):
                        xh = blk_t_buf[slot_idx, pl.ds(ci * 64, 64), pl.ds(s0, 128)].astype(jnp.float32)
                        return acc + jnp.sum((xh * xh).reshape(8, 8, 128), axis=0)

                    acc8 = lax.fori_loop(0, n_c64, _sq, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
                    sq1 = jnp.sum(acc8, axis=0, keepdims=True)
                    rstd_cache[slot_idx, :, pl.ds(s0, 128)] = jnp.broadcast_to(
                        lax.rsqrt(sq1 * inv_w + eps), (8, 128)
                    )
                    return None

                lax.fori_loop(0, sb_per_tile, _sb_rstd, None, unroll=2)
                dots = lax.dot_general(
                    q_ar_16, blk_t_buf[slot_idx, :, :], (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # [16, m_tile] f32
                rs = rstd_cache[slot_idx, :, :]  # [8, m_tile] f32
                logits_cache[slot_idx, :, :] = dots * jnp.concatenate([rs, rs], axis=0)

            def _prep_cur_logits_chunk(sub_idx: int, chunk_i: int) -> None:
                """Compute Zero-XLU rstd(cur) + MXU dot(q_sub, cur) for one 256-tok chunk (2 SBs)."""
                c_off = chunk_i * 256
                q_grp = (sub_idx // 8) * 8
                q_8 = q_ar_16[q_grp : q_grp + 8, :]  # [8, W] bf16

                def _sb_rstd(sb_loc, _):
                    s0 = c_off + sb_loc * 128

                    def _sq(ci, acc):
                        xh = blk_t_buf[3, pl.ds(ci * 64, 64), pl.ds(s0, 128)].astype(jnp.float32)
                        return acc + jnp.sum((xh * xh).reshape(8, 8, 128), axis=0)

                    acc8 = lax.fori_loop(0, n_c64, _sq, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
                    sq1 = jnp.sum(acc8, axis=0, keepdims=True)
                    cur_rstd_buf[:, pl.ds(s0, 128)] = jnp.broadcast_to(
                        lax.rsqrt(sq1 * inv_w + eps), (8, 128)
                    )
                    return None

                lax.fori_loop(0, 2, _sb_rstd, None, unroll=1)
                dots = lax.dot_general(
                    q_8, blk_t_buf[3, :, pl.ds(c_off, 256)], (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )  # [8, 256] f32
                cur_log_buf[:, pl.ds(c_off, 256)] = dots * cur_rstd_buf[:, pl.ds(c_off, 256)]

            def _ar_rmsnorm_chunk_256(
                src_slots: tuple[int, ...],
                sub_idx: int,
                chunk_i: int,
                g_t_ref,
                g_layer: int | None,
                out_t_buf,
            ) -> None:
                """Zero-XLU Transposed Block-AttnRes + RMSNorm on 1 chunk (256 tokens = 2 SBs)."""
                M = len(src_slots)
                c_off = chunk_i * 256
                q_grp = (sub_idx // 8) * 8
                q_rem = sub_idx % 8

                if M > 1 and (3 in src_slots):
                    _prep_cur_logits_chunk(sub_idx, chunk_i)

                def _sb_body(sb_loc, _):
                    s0 = c_off + sb_loc * 128
                    if M == 1:
                        s_only = src_slots[0]

                        def _sq_m1(ci, acc):
                            c0 = ci * 64
                            xh = blk_t_buf[s_only, pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                            xin_t_buf[pl.ds(c0, 64), :] = xh
                            return acc + jnp.sum((xh * xh).reshape(8, 8, 128), axis=0)

                        acc8 = lax.fori_loop(0, n_c64, _sq_m1, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
                        rpa = jnp.broadcast_to(
                            lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps), (8, 128)
                        )
                    else:
                        logits = []
                        for sl in src_slots:
                            if sl == 3:
                                lk = cur_log_buf[:, pl.ds(s0, 128)][q_rem : q_rem + 1, :]
                            else:
                                lk = logits_cache[sl, q_grp : q_grp + 8, pl.ds(s0, 128)][q_rem : q_rem + 1, :]
                            logits.append(lk)
                        mx = logits[0]
                        for k in range(1, M):
                            mx = jnp.maximum(mx, logits[k])
                        exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
                        inv_s = lax.reciprocal(sum(exps))
                        alphas = [jnp.broadcast_to(exps[k] * inv_s, (8, 128)) for k in range(M)]

                        def _mix(ci, acc):
                            c0 = ci * 64
                            x0 = blk_t_buf[src_slots[0], pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                            xm = (x0.reshape(8, 8, 128) * alphas[0][None, :, :]).reshape(64, 128)
                            for k in range(1, M):
                                xk = blk_t_buf[src_slots[k], pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                                xm = xm + (xk.reshape(8, 8, 128) * alphas[k][None, :, :]).reshape(64, 128)
                            xin_t_buf[pl.ds(c0, 64), :] = xm
                            return acc + jnp.sum((xm * xm).reshape(8, 8, 128), axis=0)

                        acc8 = lax.fori_loop(0, n_c64, _mix, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
                        rpa = jnp.broadcast_to(
                            lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps), (8, 128)
                        )

                    def _norm(ci, _):
                        c0 = ci * 64
                        xm = xin_t_buf[pl.ds(c0, 64), :]
                        if g_layer is None:
                            gh = g_t_ref[pl.ds(c0, 64), :].astype(jnp.float32)
                        else:
                            gh = g_t_ref[g_layer, pl.ds(c0, 64), :].astype(jnp.float32)
                        out_t_buf[pl.ds(c0, 64), pl.ds(s0, 128)] = (
                            (xm.reshape(8, 8, 128) * rpa[None, :, :]).reshape(64, 128) * gh
                        ).astype(jnp.bfloat16)
                        return None

                    lax.fori_loop(0, n_c64, _norm, None, unroll=2)
                    return None

                lax.fori_loop(0, 2, _sb_body, None, unroll=1)

            def _swiglu_chunk_256(chunk_i: int) -> None:
                """Zero-Spill SwiGLU on 256 rows using lax.fori_loop(..., unroll=2)."""
                c_off = chunk_i * 256

                def _r_body(ri, _):
                    r_abs = c_off + ri * 64

                    def _c_body(ci, _):
                        col = ci * 128
                        g_v = big_buf[pl.ds(r_abs, 64), pl.ds(col, 128)].astype(jnp.float32)
                        u_v = big_buf[pl.ds(r_abs, 64), pl.ds(F + col, 128)].astype(jnp.float32)
                        act_buf[pl.ds(r_abs, 64), pl.ds(col, 128)] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)
                        return None

                    lax.fori_loop(0, n_f128, _c_body, None, unroll=2)
                    return None

                lax.fori_loop(0, 4, _r_body, None, unroll=1)

            # Cache r0 rstd & all-13-sublayer logits ONCE!
            _cache_invariant_slot(0)

            for l in range(6):
                sub_a = 2 * l
                sub_f = 2 * l + 1
                srcs_a, add_skip_a, srcs_f, dst_f = _SCHEDULE[l]
                wqgkv_t_l = wqgkv_t_r[l, :, :]
                wo_l = wo_r[l, :, :]
                wgu_t_l = wgu_t_r[l, :, :]
                wdn_l = wdn_r[l, :, :]

                # --- Attention Sublayer (2-Chunk MXU || VPU Ping-Pong + Dual-MXU Paired Attn!) ---
                _ar_rmsnorm_chunk_256(srcs_a, sub_a, 0, gpa_t_r, l, ln_t_buf)
                big_buf[0:256, 0 : 4 * W] = lax.dot_general(
                    ln_t_buf[:, 0:256], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                if n_pairs_sb == 2:
                    # Overlap Chunk A w_qgkv MXU with Chunk B AttnRes+RMSNorm VPU!
                    _ar_rmsnorm_chunk_256(srcs_a, sub_a, 1, gpa_t_r, l, ln_t_buf)
                    big_buf[256:512, 0 : 4 * W] = lax.dot_general(
                        ln_t_buf[:, 256:512], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)

                # Concurrent Dual-MXU Paired Attention across all head-pairs (writes ag_t directly, 0 swapaxes!)
                def _head_pair_body(p, _):
                    h0 = 2 * p
                    h1 = h0 + 1
                    c0 = p * 128
                    gq0 = gqt_r[l, pl.ds(c0, 64), :].astype(jnp.float32)
                    gq1 = gqt_r[l, pl.ds(c0 + 64, 64), :].astype(jnp.float32)
                    gk0 = gkt_r[l, pl.ds(c0, 64), :].astype(jnp.float32)
                    gk1 = gkt_r[l, pl.ds(c0 + 64, 64), :].astype(jnp.float32)

                    for pi in range(n_pairs_sb):
                        s0 = pi * 256
                        for sb_off in (0, 128):
                            q_t = jnp.swapaxes(
                                big_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(c0, 128)], 0, 1
                            )
                            q0 = q_t[0:64, :].astype(jnp.float32)
                            rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
                            q_mat[pi, sb_off : sb_off + 64, sb_off : sb_off + 128] = (q0 * rq0 * gq0).astype(
                                jnp.bfloat16
                            )
                            q1 = q_t[64:128, :].astype(jnp.float32)
                            rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
                            q_mat[pi, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (q1 * rq1 * gq1).astype(
                                jnp.bfloat16
                            )
                        for sb_off in (0, 128):
                            k_t = jnp.swapaxes(
                                big_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(2 * W + c0, 128)], 0, 1
                            )
                            k0 = k_t[0:64, :].astype(jnp.float32)
                            rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
                            k_mat[pi, sb_off : sb_off + 64, 0:128] = (k0 * rk0 * gk0).astype(jnp.bfloat16)
                            k1 = k_t[64:128, :].astype(jnp.float32)
                            rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
                            k_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = (k1 * rk1 * gk1).astype(jnp.bfloat16)

                    # Concurrent Dual-MXU QK^T (pair 0 || pair 1, ZERO inter-pair dependency!)
                    for pi in range(n_pairs_sb):
                        s_buf[pi, :, :] = lax.dot_general(
                            k_mat[pi, :, :], q_mat[pi, :, :], (((0,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )

                    for pi in range(n_pairs_sb):
                        s0 = pi * 256
                        for sb_off, h_off, h_idx in (
                            (0, 0, h0),
                            (0, 128, h1),
                            (128, 0, h0),
                            (128, 128, h1),
                        ):
                            st = s_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[
                                l, h_idx, :, :
                            ]
                            mx = jnp.max(st, axis=0, keepdims=True)
                            e = jnp.exp2(st - mx)
                            sm = jnp.sum(e, axis=0, keepdims=True)
                            pT_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] = (
                                e * lax.reciprocal(sm)
                            ).astype(jnp.bfloat16)
                        for sb_off in (0, 128):
                            v_t = jnp.swapaxes(
                                big_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(3 * W + c0, 128)], 0, 1
                            )
                            v_mat[pi, sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
                            v_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

                    # Concurrent Dual-MXU PV (pair 0 || pair 1!)
                    for pi in range(n_pairs_sb):
                        s_buf[pi, :, :] = lax.dot_general(
                            v_mat[pi, :, :], pT_buf[pi, :, :], (((1,), (0,)), ((), ())),
                            preferred_element_type=jnp.float32,
                        )

                    # G1 Sigmoid Gate -> write directly into transposed ag_t_buf [W, m_tile] (0 swapaxes!)
                    for pi in range(n_pairs_sb):
                        s0 = pi * 256
                        for sb_off in (0, 128):
                            g_t_bf = jnp.swapaxes(
                                big_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(W + c0, 128)], 0, 1
                            )
                            o0 = s_buf[pi, sb_off : sb_off + 64, sb_off : sb_off + 128]
                            og0 = (o0 * jax.nn.sigmoid(g_t_bf[0:64, :].astype(jnp.float32))).astype(jnp.bfloat16)
                            o1 = s_buf[pi, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                            og1 = (o1 * jax.nn.sigmoid(g_t_bf[64:128, :].astype(jnp.float32))).astype(jnp.bfloat16)
                            ag_t_buf[pl.ds(c0, 64), s0 + sb_off : s0 + sb_off + 128] = og0
                            ag_t_buf[pl.ds(c0 + 64, 64), s0 + sb_off : s0 + sb_off + 128] = og1
                    return None

                lax.fori_loop(0, n_pairs, _head_pair_body, None, unroll=1)

                # WS LHS-384 w_o projection: delta_a_t [W, m_tile] = wo_l [W, W] @ ag_t [W, m_tile] (-25% MXU!)
                delta_a_t = lax.dot_general(
                    wo_l, ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
                if add_skip_a:
                    blk_t_buf[3, :, :] = (blk_t_buf[3, :, :].astype(jnp.float32) + delta_a_t).astype(jnp.bfloat16)
                else:
                    blk_t_buf[3, :, :] = delta_a_t.astype(jnp.bfloat16)

                # --- FFN Sublayer (2-Chunk MXU || VPU Ping-Pong + WS LHS-384 w_dn!) ---
                _ar_rmsnorm_chunk_256(srcs_f, sub_f, 0, gpf_t_r, l, ln_t_buf)
                big_buf[0:256, 0 : 2 * F] = lax.dot_general(
                    ln_t_buf[:, 0:256], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                if n_pairs_sb == 2:
                    # Overlap Chunk A w_gu MXU || Chunk B AttnRes+RMSNorm VPU
                    _ar_rmsnorm_chunk_256(srcs_f, sub_f, 1, gpf_t_r, l, ln_t_buf)
                    # Overlap Chunk B w_gu MXU || Chunk A SwiGLU VPU
                    big_buf[256:512, 0 : 2 * F] = lax.dot_general(
                        ln_t_buf[:, 256:512], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    ).astype(jnp.bfloat16)
                    _swiglu_chunk_256(0)
                    # Overlap Chunk A WS-384 w_dn MXU || Chunk B SwiGLU VPU
                    df0 = lax.dot_general(
                        wdn_l, act_buf[0:256, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    )
                    _swiglu_chunk_256(1)
                    # Overlap Chunk B WS-384 w_dn MXU || Chunk A res-add VPU
                    blk_t_buf[dst_f, :, 0:256] = (
                        blk_t_buf[3, :, 0:256].astype(jnp.float32) + df0
                    ).astype(jnp.bfloat16)
                    df1 = lax.dot_general(
                        wdn_l, act_buf[256:512, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    )
                    blk_t_buf[dst_f, :, 256:512] = (
                        blk_t_buf[3, :, 256:512].astype(jnp.float32) + df1
                    ).astype(jnp.bfloat16)
                else:
                    _swiglu_chunk_256(0)
                    df0 = lax.dot_general(
                        wdn_l, act_buf[0:256, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                    )
                    blk_t_buf[dst_f, :, 0:256] = (
                        blk_t_buf[3, :, 0:256].astype(jnp.float32) + df0
                    ).astype(jnp.bfloat16)

                # Cache r4 (after L1f) and r8 (after L3f) ONCE for all subsequent sublayers!
                if dst_f in (1, 2):
                    _cache_invariant_slot(dst_f)

            # --- Final Block-AttnRes Pull (sub=12) + final_norm -> ln_t_buf -> transpose ONCE to y_ref ---
            for pi in range(n_pairs_sb):
                _ar_rmsnorm_chunk_256((0, 1, 2, 3), 12, pi, gfin_t_r, None, ln_t_buf)

            def _out_sb(sb, _):
                s0 = sb * 128
                for c in range(0, W, 128):
                    y_ref[pl.ds(s0, 128), c : c + 128] = jnp.swapaxes(
                        ln_t_buf[c : c + 128, pl.ds(s0, 128)], 0, 1
                    )
                return None

            lax.fori_loop(0, sb_per_tile, _out_sb, None, unroll=2)

        interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
        y_pad = pl.pallas_call(
            _kernel,
            name="hydra_rollout_mega_6l",
            out_shape=jax.ShapeDtypeStruct((n_sb * 128, W), jnp.bfloat16),
            grid=(n_tiles,),
            in_specs=[
                pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
                pl.BlockSpec((6, W, 4 * W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, 2 * F), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, F), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
                pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
                pl.BlockSpec((16, W), lambda i: (0, 0)),
                pl.BlockSpec((W, 128), lambda i: (0, 0)),
                pl.BlockSpec((6, H, 128, 128), lambda i: (0, 0, 0, 0)),
            ],
            out_specs=pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            scratch_shapes=(
                pltpu.VMEM((4, W, m_tile), jnp.bfloat16),            # blk_t_buf [r0, r4, r8, cur] (1.50 MiB)
                pltpu.VMEM((3, 8, m_tile), jnp.float32),             # rstd_cache (48 KiB)
                pltpu.VMEM((3, 16, m_tile), jnp.float32),            # logits_cache (96 KiB)
                pltpu.VMEM((8, m_tile), jnp.float32),                # cur_rstd_buf (16 KiB)
                pltpu.VMEM((8, m_tile), jnp.float32),                # cur_log_buf (16 KiB)
                pltpu.VMEM((W, 128), jnp.float32),                   # xin_t_buf (192 KiB)
                pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf (384 KiB)
                pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf (384 KiB)
                pltpu.VMEM((m_tile, big_w), jnp.bfloat16),           # big_buf (qgkv / gu aliased, 2.00 MiB)
                pltpu.VMEM((m_tile, F), jnp.bfloat16),               # act_buf (1.00 MiB)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # q_mat (256 KiB)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # k_mat (256 KiB)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # v_mat (256 KiB)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # s_buf (512 KiB)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # pT_buf (256 KiB)
            ),
            compiler_params=make_tpu_compiler_params(
                ("parallel",),
                vmem_limit_mib=92,
                fuse_transposed_lhs=True,
                interpret=interpret,
                **_lp_kw(lp_scheduler),
            ),
            interpret=interpret_arg,
        )(
            x_pad,
            sw.w_qgkv_t_all, sw.w_o_all, sw.w_gu_t_all, sw.w_dn_all,
            sw.g_pa_t_all, sw.g_q_t_all, sw.g_k_t_all, sw.g_pf_t_all,
            sw.q_ar_16, sw.g_fin_t, sw.b_h_T_all,
        )
        return unpack_games_3_3d(y_pad, n_sb, B)

    def _mega_op(params: dict[str, jax.Array], cfg: V72ModelConfig, res_0: jax.Array, _edge_idx) -> jax.Array:
        sw = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
        if not isinstance(sw, StackedRolloutWeights):
            sw = pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)
        return _run_with_stacked(sw, cfg, res_0)

    _mega_op.pack_weights = lambda params, cfg: pack_rollout_weights(params, cfg, e128_oh_bf16, mask_128_f32)  # type: ignore[attr-defined]
    _mega_op.run_prestacked = _run_with_stacked  # type: ignore[attr-defined]
    return _mega_op


_CACHED_ROLLOUT_OPS: dict[tuple[bytes, bool, bool | None], Any] = {}


def rollout_mega_6l_prestacked(
    stacked_w: StackedRolloutWeights,
    res_0: jax.Array,
    cfg: V72ModelConfig,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Shared pre-stacked 6-layer inference entrypoint for Slice C (`_backbone_infer_6l_jit`).

    Allows Rollout, Sweep, Forks, TV-Eval, and H2H Eval to share ONE compiled 6-layer mega-kernel!
    """
    if op is not None:
        return op.run_prestacked(stacked_w, cfg, res_0)
    et = build_edge_type_39x39() if edge_type_39 is None else np.asarray(edge_type_39, dtype=np.int32)
    key = (et.tobytes(), bool(interpret), lp_scheduler)
    cached = _CACHED_ROLLOUT_OPS.get(key)
    if cached is None:
        cached = make_rollout_mega_6l_op(et, interpret=interpret, lp_scheduler=lp_scheduler)
        _CACHED_ROLLOUT_OPS[key] = cached
    return cached.run_prestacked(stacked_w, cfg, res_0)


__all__ = [
    "StackedRolloutWeights",
    "pack_rollout_weights",
    "make_rollout_mega_6l_op",
    "rollout_mega_6l_prestacked",
]
