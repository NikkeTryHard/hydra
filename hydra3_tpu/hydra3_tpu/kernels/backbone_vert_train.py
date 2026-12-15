"""Wave-8 Rank 1 (SOL + Fast-Compile): 2x3L Vertical Multi-Layer Training Backbone for TPU v6e-1.

Upgrades over Wave-7 (`26.95 ms/step -> ~13-14 ms/step`, `101,622 -> ~12k-16k` inner eqns):
1. Unlocks `vmem_limit_mib = 92` across all 4 stages (`< 67 MiB` max explicit VMEM -> `>= 25 MiB`
   clean LLO compiler scratch inside `96 MiB` scoped VMEM; zero Stage-1 Bwd spills!).
2. Eradicates the `6.16 ms/step` (`690 ms/gen`) Block-AttnRes + RMSNorm VPU/XLU tax:
   - Stores internal checkpoints (`r1_t..r12_t`) and inter-stage gradients (`dr0_s1_t, dr4_s1_t, dr6_t`)
     in transposed `[W, M_pad]` layout -> ZERO XLU cross-lane reductions in ANY AttnRes or RMSNorm
     (Fwd OR Bwd!) and ZERO inter-stage residual transposes!
   - Precomputes & caches `rstd` (pure `axis=0` VPU) + batched MXU AttnRes score logits
     (`qar_mat [8, W] @ r_t [W, m_tile] * rstd`) ONCE per tile for `r0`, `r4`, and `r8`
     (eliminating `26x / 16x / 10x` redundant `rstd` & `599,184` XLU reductions!).
   - Accumulates `dg` and `dqar` in VREG locals across channel/SB chunks & all `M` sources into
     transposed `[..., W, 128]` FP32 accumulators (cutting VMEM RMWs by `16x-32x` with ZERO XLU!).
3. Raises `sb_per_tile` from `2` (`m_tile=256`, `n_pairs_sb=1`) to `4` (`m_tile=512`, `n_pairs_sb=2`
   for `B >= 12`; keeps `sb_per_tile=2` for tiny `B < 12` unit tests):
   - Cuts FP32 `dW` VMEM RMW traffic in half (`K = 512` vs `256`).
   - 2-Chunk `MXU || VPU` Ping-Pong overlaps Chunk A MXU GEMMs with Chunk B AttnRes/RMSNorm/SwiGLU VPU!
4. Concurrent Dual-MXU Paired Attention (`pair 0 || pair 1`):
   - Disjoint `[2, 256, 256]` pairing buffers issue `QK^T`, `PV`, `dV || dP^T`, and `dQ_n || dK_n`
     back-to-back across both `256x256` MXUs (`100%` dual-MXU fill!) while writing `ag_t` & reading
     `dog_t` directly in transposed `[W, m_tile]` layout (18 fewer BF16 transposes per layer!).
5. Weight-Stationary `W = 384` LHS Orientation (`-25%` MXU cycles, ZERO extra XLU transposes!):
   - `w_dn` Fwd (`w_dn @ act^T`), `w_o` Fwd (`w_o @ ag_t`), `dog_t` Bwd (`w_o_t @ dy_t`),
     `dln_f_t` Bwd (`w_gu_t @ dgu^T`), `dln_a_t` Bwd (`w_qgkv_t @ dqgkv^T`), plus all 4 `dW` GEMMs
     run with `M = 384` on LHS and `256`-aligned RHS!
6. Fast-Compile (`lax.fori_loop(..., unroll=2)` / head-pair loop), explicit XProf kernel names
   (`hydra_bvt_s0_fwd`, `hydra_bvt_s1_fwd`, `hydra_bvt_s0_bwd`, `hydra_bvt_s1_bwd`), `kernels/__init__.py`
   `lp_scheduler` passthrough, and pre-stacked weight / unstacked `dW` helpers for Slice C scan hoisting:
   - `StackedBackboneStage01Weights`, `stack_backbone_weights_stage01`, `unstack_backbone_dweights_stage01`,
     `backbone_vert_train_prestacked`, `backbone_vert_train`, `make_backbone_vert_train_op`.

Verified Explicit VMEM Budget (`14m`: `W=384, H=6, H_pad=8, F=1024`, `m_tile=512`, `vmem_limit_mib=92`):
- `hydra_bvt_s0_fwd`: `24.71 MiB` (`67.29 MiB` LLO scratch)
- `hydra_bvt_s1_fwd`: `27.18 MiB` (`64.82 MiB` LLO scratch)
- `hydra_bvt_s0_bwd`: `62.66 MiB` (`29.34 MiB` LLO scratch)
- `hydra_bvt_s1_bwd`: `66.66 MiB` (`25.34 MiB` LLO scratch)
"""

from __future__ import annotations

from functools import partial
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


# ---------------------------------------------------------------------------
# Pre-Stacked Stage 0/1 Weight PyTree & Stack/Unstack Helpers (for Slice C)
# ---------------------------------------------------------------------------

class StackedBackboneStage01Weights(NamedTuple):
    """Pre-stacked 2x3L backbone weights (hoistable ONCE outside 16-step lax.scan!)."""

    # Stage 0 (L0..L2)
    wqgkv_0: jax.Array   # [3, 4W, W]
    wo_0: jax.Array      # [3, W, W]
    wgu_0: jax.Array     # [3, 2F, W]
    wdn_0: jax.Array     # [3, W, F]
    gpa_0: jax.Array     # [3, W]
    gq_0: jax.Array      # [3, W]
    gk_0: jax.Array      # [3, W]
    gpf_0: jax.Array     # [3, W]
    qar_0: jax.Array     # [6, W]
    bg_0: jax.Array      # [3, H, 16]
    # Stage 1 (L3..L5 + final_norm)
    wqgkv_1: jax.Array   # [3, 4W, W]
    wo_1: jax.Array      # [3, W, W]
    wgu_1: jax.Array     # [3, 2F, W]
    wdn_1: jax.Array     # [3, W, F]
    gpa_1: jax.Array     # [3, W]
    gq_1: jax.Array      # [3, W]
    gk_1: jax.Array      # [3, W]
    gpf_1: jax.Array     # [3, W]
    qar_1: jax.Array     # [7, W]
    gfin: jax.Array      # [W]
    bg_1: jax.Array      # [3, H, 16]


def stack_backbone_weights_stage01(blocks_weights: dict[str, jax.Array]) -> StackedBackboneStage01Weights:
    """Stack flat 6-layer param dict into `StackedBackboneStage01Weights` ONCE outside `lax.scan`."""
    def _stk(prefix: str, ls: tuple[int, ...]) -> jax.Array:
        return jnp.stack([blocks_weights[f"layers.{l}.{prefix}"] for l in ls], axis=0)

    return StackedBackboneStage01Weights(
        wqgkv_0=_stk("w_qgkv", (0, 1, 2)),
        wo_0=_stk("w_o", (0, 1, 2)),
        wgu_0=_stk("w_gate_up", (0, 1, 2)),
        wdn_0=_stk("w_down", (0, 1, 2)),
        gpa_0=_stk("gamma_pre_attn", (0, 1, 2)),
        gq_0=_stk("gamma_q", (0, 1, 2)),
        gk_0=_stk("gamma_k", (0, 1, 2)),
        gpf_0=_stk("gamma_pre_ffn", (0, 1, 2)),
        qar_0=jnp.stack([blocks_weights[f"attnres.q.{s}"] for s in range(6)], axis=0),
        bg_0=_stk("b_graph", (0, 1, 2)),
        wqgkv_1=_stk("w_qgkv", (3, 4, 5)),
        wo_1=_stk("w_o", (3, 4, 5)),
        wgu_1=_stk("w_gate_up", (3, 4, 5)),
        wdn_1=_stk("w_down", (3, 4, 5)),
        gpa_1=_stk("gamma_pre_attn", (3, 4, 5)),
        gq_1=_stk("gamma_q", (3, 4, 5)),
        gk_1=_stk("gamma_k", (3, 4, 5)),
        gpf_1=_stk("gamma_pre_ffn", (3, 4, 5)),
        qar_1=jnp.stack([blocks_weights[f"attnres.q.{s}"] for s in range(6, 13)], axis=0),
        gfin=blocks_weights["final_norm.gamma"],
        bg_1=_stk("b_graph", (3, 4, 5)),
    )


def unstack_backbone_dweights_stage01(dw_stacked: StackedBackboneStage01Weights) -> dict[str, jax.Array]:
    """Unstack `StackedBackboneStage01Weights` gradients back into flat `params` keys ONCE after `lax.scan`."""
    out: dict[str, jax.Array] = {}
    for l_loc in range(3):
        out[f"layers.{l_loc}.w_qgkv"] = dw_stacked.wqgkv_0[l_loc]
        out[f"layers.{l_loc}.w_o"] = dw_stacked.wo_0[l_loc]
        out[f"layers.{l_loc}.w_gate_up"] = dw_stacked.wgu_0[l_loc]
        out[f"layers.{l_loc}.w_down"] = dw_stacked.wdn_0[l_loc]
        out[f"layers.{l_loc}.gamma_pre_attn"] = dw_stacked.gpa_0[l_loc]
        out[f"layers.{l_loc}.gamma_q"] = dw_stacked.gq_0[l_loc]
        out[f"layers.{l_loc}.gamma_k"] = dw_stacked.gk_0[l_loc]
        out[f"layers.{l_loc}.gamma_pre_ffn"] = dw_stacked.gpf_0[l_loc]
        out[f"layers.{l_loc}.b_graph"] = dw_stacked.bg_0[l_loc]
        l_hi = l_loc + 3
        out[f"layers.{l_hi}.w_qgkv"] = dw_stacked.wqgkv_1[l_loc]
        out[f"layers.{l_hi}.w_o"] = dw_stacked.wo_1[l_loc]
        out[f"layers.{l_hi}.w_gate_up"] = dw_stacked.wgu_1[l_loc]
        out[f"layers.{l_hi}.w_down"] = dw_stacked.wdn_1[l_loc]
        out[f"layers.{l_hi}.gamma_pre_attn"] = dw_stacked.gpa_1[l_loc]
        out[f"layers.{l_hi}.gamma_q"] = dw_stacked.gq_1[l_loc]
        out[f"layers.{l_hi}.gamma_k"] = dw_stacked.gk_1[l_loc]
        out[f"layers.{l_hi}.gamma_pre_ffn"] = dw_stacked.gpf_1[l_loc]
        out[f"layers.{l_hi}.b_graph"] = dw_stacked.bg_1[l_loc]
    for s in range(6):
        out[f"attnres.q.{s}"] = dw_stacked.qar_0[s]
    for s in range(7):
        out[f"attnres.q.{s + 6}"] = dw_stacked.qar_1[s]
    out["final_norm.gamma"] = dw_stacked.gfin
    return out


# ---------------------------------------------------------------------------
# Zero-XLU Transposed Intra-Kernel Helpers (lax.fori_loop Fast-Compile!)
# ---------------------------------------------------------------------------

def _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_pairs_sb: int) -> None:
    """Pre-zero static off-diagonal blocks of `[n_pairs_sb, 256, 256]` BF16 attention matrices ONCE."""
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
        if do_mat is not None:
            do_mat[pi, 0:128, 128:256] = z128
            do_mat[pi, 128:256, 0:128] = z128


def _transpose_in_to_t(src_mw, dst_wm, *, W: int, sb_per_tile: int) -> None:
    """Transpose `[m_tile, W]` bf16 -> `[W, m_tile]` bf16 ONCE at tile entry."""
    def _sb(sb, _):
        s0 = sb * 128
        for c in range(0, W, 128):
            dst_wm[c : c + 128, pl.ds(s0, 128)] = jnp.swapaxes(src_mw[pl.ds(s0, 128), c : c + 128], 0, 1)
        return None

    lax.fori_loop(0, sb_per_tile, _sb, None, unroll=2)


def _transpose_t_to_out(src_wm, dst_mw, *, W: int, sb_per_tile: int, cast_bf16: bool = False) -> None:
    """Transpose `[W, m_tile]` -> `[m_tile, W]` bf16 ONCE at tile exit."""
    def _sb(sb, _):
        s0 = sb * 128
        for c in range(0, W, 128):
            blk = src_wm[c : c + 128, pl.ds(s0, 128)]
            if cast_bf16:
                blk = blk.astype(jnp.bfloat16)
            dst_mw[pl.ds(s0, 128), c : c + 128] = jnp.swapaxes(blk, 0, 1)
        return None

    lax.fori_loop(0, sb_per_tile, _sb, None, unroll=2)


def _cache_rstd_logits_tile(
    r_t_ref,           # VMEM [W, m_tile] bf16
    qar_mat: jax.Array,  # [8, W] bf16
    rstd_cache,        # VMEM [n_c, 8, m_tile] f32
    logits_cache,      # VMEM [n_c, 8, m_tile] f32
    cache_slot: int,
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
) -> None:
    """Precompute Zero-XLU rstd + MXU `qar_mat @ r_t` logits ONCE per tile for invariant r0/r4/r8."""
    n_c64 = W // 64
    inv_w = 1.0 / float(W)

    def _sb(sb, _):
        s0 = sb * 128

        def _sq(ci, acc):
            xh = r_t_ref[pl.ds(ci * 64, 64), pl.ds(s0, 128)].astype(jnp.float32)
            return acc + jnp.sum((xh * xh).reshape(8, 8, 128), axis=0)

        acc8 = lax.fori_loop(0, n_c64, _sq, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
        sq1 = jnp.sum(acc8, axis=0, keepdims=True)
        rstd_cache[cache_slot, :, pl.ds(s0, 128)] = jnp.broadcast_to(lax.rsqrt(sq1 * inv_w + eps), (8, 128))
        return None

    lax.fori_loop(0, sb_per_tile, _sb, None, unroll=2)
    dots = lax.dot_general(qar_mat, r_t_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    logits_cache[cache_slot, :, :] = dots * rstd_cache[cache_slot, :, :]


def _prep_cur_rstd_logits_256(
    cur_t_ref,         # VMEM [W, m_tile] bf16
    qar_mat: jax.Array,  # [8, W] bf16
    cur_rstd_buf,      # VMEM [8, m_tile] f32
    cur_log_buf,       # VMEM [8, m_tile] f32
    chunk_i: int,
    *,
    W: int,
    eps: float,
) -> None:
    """Compute Zero-XLU rstd(cur) + MXU dot(qar_mat, cur_t) for one 256-tok chunk."""
    n_c64 = W // 64
    inv_w = 1.0 / float(W)
    c_off = chunk_i * 256

    def _sb(sb_loc, _):
        s0 = c_off + sb_loc * 128

        def _sq(ci, acc):
            xh = cur_t_ref[pl.ds(ci * 64, 64), pl.ds(s0, 128)].astype(jnp.float32)
            return acc + jnp.sum((xh * xh).reshape(8, 8, 128), axis=0)

        acc8 = lax.fori_loop(0, n_c64, _sq, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
        sq1 = jnp.sum(acc8, axis=0, keepdims=True)
        cur_rstd_buf[:, pl.ds(s0, 128)] = jnp.broadcast_to(lax.rsqrt(sq1 * inv_w + eps), (8, 128))
        return None

    lax.fori_loop(0, 2, _sb, None, unroll=1)
    dots = lax.dot_general(
        qar_mat, cur_t_ref[:, pl.ds(c_off, 256)], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    cur_log_buf[:, pl.ds(c_off, 256)] = dots * cur_rstd_buf[:, pl.ds(c_off, 256)]


def _ar_rmsnorm_fwd_chunk_256(
    src_refs: tuple,        # M VMEM [W, m_tile] bf16 refs
    cache_ids: tuple,       # M entries: int cache slot for r0/r4/r8, or None for cur
    q_slot: int,
    chunk_i: int,
    qar_mat: jax.Array,     # [8, W] bf16
    g_t_ref,                # [3, W, 128] or [W, 128] bf16
    g_layer: int | None,
    rstd_cache,
    logits_cache,
    cur_rstd_buf,
    cur_log_buf,
    xin_t_128,              # VMEM [W, 128] f32
    out_t_buf,              # VMEM [W, m_tile] bf16
    *,
    W: int,
    eps: float,
) -> None:
    """Zero-XLU Transposed Block-AttnRes + RMSNorm Forward on 1 chunk (256 tokens = 2 SBs)."""
    M = len(src_refs)
    n_c64 = W // 64
    inv_w = 1.0 / float(W)
    c_off = chunk_i * 256

    if M > 1 and cache_ids[-1] is None:
        _prep_cur_rstd_logits_256(src_refs[-1], qar_mat, cur_rstd_buf, cur_log_buf, chunk_i, W=W, eps=eps)

    def _sb(sb_loc, _):
        s0 = c_off + sb_loc * 128
        if M == 1:
            def _sq_m1(ci, acc):
                c0 = ci * 64
                xh = src_refs[0][pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                xin_t_128[pl.ds(c0, 64), :] = xh
                return acc + jnp.sum((xh * xh).reshape(8, 8, 128), axis=0)

            acc8 = lax.fori_loop(0, n_c64, _sq_m1, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
            rpa = jnp.broadcast_to(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps), (8, 128))
        else:
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    lk = cur_log_buf[:, pl.ds(s0, 128)][q_slot : q_slot + 1, :]
                else:
                    lk = logits_cache[cid, :, pl.ds(s0, 128)][q_slot : q_slot + 1, :]
                logits.append(lk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas = [jnp.broadcast_to(exps[k] * inv_s, (8, 128)) for k in range(M)]

            def _mix(ci, acc):
                c0 = ci * 64
                x0 = src_refs[0][pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                xm = (x0.reshape(8, 8, 128) * alphas[0][None, :, :]).reshape(64, 128)
                for k in range(1, M):
                    xk = src_refs[k][pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                    xm = xm + (xk.reshape(8, 8, 128) * alphas[k][None, :, :]).reshape(64, 128)
                xin_t_128[pl.ds(c0, 64), :] = xm
                return acc + jnp.sum((xm * xm).reshape(8, 8, 128), axis=0)

            acc8 = lax.fori_loop(0, n_c64, _mix, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
            rpa = jnp.broadcast_to(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps), (8, 128))

        def _norm(ci, _):
            c0 = ci * 64
            xm = xin_t_128[pl.ds(c0, 64), :]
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

    lax.fori_loop(0, 2, _sb, None, unroll=1)


def _attn_paired_fwd(
    qgkv_buf,       # VMEM [m_tile, big_w] bf16 (first 4W cols)
    gqt_r,          # VMEM [3, W, 128] bf16
    gkt_r,          # VMEM [3, W, 128] bf16
    bht_r,          # VMEM [3, H, 128, 128] f32
    l_loc: int,
    ag_t_buf,       # VMEM [W, m_tile] bf16 (direct transposed write, 0 swapaxes!)
    lse_out,        # out [sb_per_tile, 3, H_pad, 128] f32
    q_mat, k_mat, v_mat, s_buf, pT_buf,  # VMEM [n_pairs_sb, 256, 256]
    *,
    W: int,
    H: int,
    H_pad: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """Concurrent Dual-MXU Paired Attention Forward (`pair 0 || pair 1`, `lax.fori_loop` over head-pairs)."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]

    # Maintain per-SB [H_pad, 128] f32 LSE registers across head-pair loop (4 VREGs total!)
    init_lse = tuple(jnp.zeros((H_pad, 128), dtype=jnp.float32) for _ in range(2 * n_pairs_sb))

    def _head_pair_body(p, lse_state):
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        gq0 = gqt_r[l_loc, pl.ds(c0, 64), :].astype(jnp.float32)
        gq1 = gqt_r[l_loc, pl.ds(c0 + 64, 64), :].astype(jnp.float32)
        gk0 = gkt_r[l_loc, pl.ds(c0, 64), :].astype(jnp.float32)
        gk1 = gkt_r[l_loc, pl.ds(c0 + 64, 64), :].astype(jnp.float32)

        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_off in (0, 128):
                q_t = jnp.swapaxes(qgkv_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(c0, 128)], 0, 1)
                q0 = q_t[0:64, :].astype(jnp.float32)
                rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
                q_mat[pi, sb_off : sb_off + 64, sb_off : sb_off + 128] = (q0 * rq0 * gq0).astype(jnp.bfloat16)
                q1 = q_t[64:128, :].astype(jnp.float32)
                rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
                q_mat[pi, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (q1 * rq1 * gq1).astype(jnp.bfloat16)
            for sb_off in (0, 128):
                k_t = jnp.swapaxes(qgkv_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(2 * W + c0, 128)], 0, 1)
                k0 = k_t[0:64, :].astype(jnp.float32)
                rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
                k_mat[pi, sb_off : sb_off + 64, 0:128] = (k0 * rk0 * gk0).astype(jnp.bfloat16)
                k1 = k_t[64:128, :].astype(jnp.float32)
                rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
                k_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = (k1 * rk1 * gk1).astype(jnp.bfloat16)

        # Concurrent Dual-MXU QK^T (pair 0 || pair 1!)
        for pi in range(n_pairs_sb):
            s_buf[pi, :, :] = lax.dot_general(
                k_mat[pi, :, :], q_mat[pi, :, :], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        lse_list = list(lse_state)
        for pi in range(n_pairs_sb):
            s0 = pi * 256
            sb_a = 2 * pi
            sb_b = sb_a + 1
            for sb_off, h_off, h_idx, sb_idx in (
                (0, 0, h0, sb_a),
                (0, 128, h1, sb_a),
                (128, 0, h0, sb_b),
                (128, 128, h1, sb_b),
            ):
                st = s_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
                mx = jnp.max(st, axis=0, keepdims=True)
                e = jnp.exp2(st - mx)
                sm = jnp.sum(e, axis=0, keepdims=True)
                lse_val = mx + jnp.log2(sm)  # [1, 128] f32
                lse_list[sb_idx] = jnp.where(h_rows == h_idx, lse_val, lse_list[sb_idx])
                pT_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] = (e * lax.reciprocal(sm)).astype(jnp.bfloat16)

            for sb_off in (0, 128):
                v_t = jnp.swapaxes(qgkv_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(3 * W + c0, 128)], 0, 1)
                v_mat[pi, sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
                v_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

        # Concurrent Dual-MXU PV (pair 0 || pair 1!)
        for pi in range(n_pairs_sb):
            s_buf[pi, :, :] = lax.dot_general(
                v_mat[pi, :, :], pT_buf[pi, :, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_off in (0, 128):
                g_t_bf = jnp.swapaxes(qgkv_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(W + c0, 128)], 0, 1)
                o0 = s_buf[pi, sb_off : sb_off + 64, sb_off : sb_off + 128]
                og0 = (o0 * jax.nn.sigmoid(g_t_bf[0:64, :].astype(jnp.float32))).astype(jnp.bfloat16)
                o1 = s_buf[pi, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                og1 = (o1 * jax.nn.sigmoid(g_t_bf[64:128, :].astype(jnp.float32))).astype(jnp.bfloat16)
                ag_t_buf[pl.ds(c0, 64), s0 + sb_off : s0 + sb_off + 128] = og0
                ag_t_buf[pl.ds(c0 + 64, 64), s0 + sb_off : s0 + sb_off + 128] = og1

        return tuple(lse_list)

    final_lse = lax.fori_loop(0, n_pairs, _head_pair_body, init_lse, unroll=1)
    for sb_idx in range(2 * n_pairs_sb):
        lse_out[sb_idx, l_loc, :, :] = final_lse[sb_idx]


def _swiglu_fwd_chunk_256(gu_buf, act_buf, chunk_i: int, *, F: int) -> None:
    """Zero-Spill SwiGLU Fwd on 256 tokens using lax.fori_loop(..., unroll=2)."""
    c_off = chunk_i * 256
    n_f128 = F // 128

    def _r_body(ri, _):
        r_abs = c_off + ri * 64

        def _c_body(ci, _):
            col = ci * 128
            g_v = gu_buf[pl.ds(r_abs, 64), pl.ds(col, 128)].astype(jnp.float32)
            u_v = gu_buf[pl.ds(r_abs, 64), pl.ds(F + col, 128)].astype(jnp.float32)
            act_buf[pl.ds(r_abs, 64), pl.ds(col, 128)] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)
            return None

        lax.fori_loop(0, n_f128, _c_body, None, unroll=2)
        return None

    lax.fori_loop(0, 4, _r_body, None, unroll=1)


def _ar_rmsnorm_recomp_chunk_256(
    src_refs: tuple,         # M VMEM [W, m_tile] bf16 refs
    cache_ids: tuple,        # M entries: int cache slot or None
    q_slot: int,
    chunk_i: int,
    qar_mat: jax.Array,      # [8, W] bf16
    g_t_ref,                 # [3, W, 128] or [W, 128] bf16
    g_layer: int | None,
    rstd_cache,
    logits_cache,
    cur_rstd_buf,
    cur_log_buf,
    xin_t_buf,               # VMEM [W, m_tile] f32
    ln_t_buf,                # VMEM [W, m_tile] bf16 or None
    meta_t_buf,              # VMEM [13 or 10, 8, m_tile] f32
    *,
    W: int,
    eps: float,
) -> None:
    """Zero-XLU Transposed Block-AttnRes + Pre-Norm Recompute on 1 chunk (256 tokens)."""
    M = len(src_refs)
    n_c64 = W // 64
    inv_w = 1.0 / float(W)
    c_off = chunk_i * 256

    if M > 1 and cache_ids[-1] is None:
        _prep_cur_rstd_logits_256(src_refs[-1], qar_mat, cur_rstd_buf, cur_log_buf, chunk_i, W=W, eps=eps)

    def _sb(sb_loc, _):
        s0 = c_off + sb_loc * 128
        if M == 1:
            def _sq_m1(ci, acc):
                c0 = ci * 64
                xh = src_refs[0][pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                xin_t_buf[pl.ds(c0, 64), pl.ds(s0, 128)] = xh
                return acc + jnp.sum((xh * xh).reshape(8, 8, 128), axis=0)

            acc8 = lax.fori_loop(0, n_c64, _sq_m1, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
            rpa = jnp.broadcast_to(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps), (8, 128))
            meta_t_buf[0, :, pl.ds(s0, 128)] = rpa
        else:
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    rk8 = cur_rstd_buf[:, pl.ds(s0, 128)]
                    lk1 = cur_log_buf[:, pl.ds(s0, 128)][q_slot : q_slot + 1, :]
                else:
                    rk8 = rstd_cache[cid, :, pl.ds(s0, 128)]
                    lk1 = logits_cache[cid, :, pl.ds(s0, 128)][q_slot : q_slot + 1, :]
                meta_t_buf[1 + k, :, pl.ds(s0, 128)] = rk8
                meta_t_buf[1 + M + k, :, pl.ds(s0, 128)] = jnp.broadcast_to(lk1, (8, 128))
                logits.append(lk1)

            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas = []
            for k in range(M):
                ak8 = jnp.broadcast_to(exps[k] * inv_s, (8, 128))
                meta_t_buf[1 + 2 * M + k, :, pl.ds(s0, 128)] = ak8
                alphas.append(ak8)

            def _mix(ci, acc):
                c0 = ci * 64
                x0 = src_refs[0][pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                xm = (x0.reshape(8, 8, 128) * alphas[0][None, :, :]).reshape(64, 128)
                for k in range(1, M):
                    xk = src_refs[k][pl.ds(c0, 64), pl.ds(s0, 128)].astype(jnp.float32)
                    xm = xm + (xk.reshape(8, 8, 128) * alphas[k][None, :, :]).reshape(64, 128)
                xin_t_buf[pl.ds(c0, 64), pl.ds(s0, 128)] = xm
                return acc + jnp.sum((xm * xm).reshape(8, 8, 128), axis=0)

            acc8 = lax.fori_loop(0, n_c64, _mix, jnp.zeros((8, 128), dtype=jnp.float32), unroll=2)
            rpa = jnp.broadcast_to(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps), (8, 128))
            meta_t_buf[0, :, pl.ds(s0, 128)] = rpa

        if ln_t_buf is not None:
            def _norm(ci, _):
                c0 = ci * 64
                xm = xin_t_buf[pl.ds(c0, 64), pl.ds(s0, 128)]
                if g_layer is None:
                    gh = g_t_ref[pl.ds(c0, 64), :].astype(jnp.float32)
                else:
                    gh = g_t_ref[g_layer, pl.ds(c0, 64), :].astype(jnp.float32)
                ln_t_buf[pl.ds(c0, 64), pl.ds(s0, 128)] = (
                    (xm.reshape(8, 8, 128) * rpa[None, :, :]).reshape(64, 128) * gh
                ).astype(jnp.bfloat16)
                return None

            lax.fori_loop(0, n_c64, _norm, None, unroll=2)
        return None

    lax.fori_loop(0, 2, _sb, None, unroll=1)


def _ar_rmsnorm_bwd_accum_chunk_256(
    src_refs: tuple,         # M VMEM [W, m_tile] bf16 refs
    d_dsts: tuple,           # M tuples of (dst_vmem_ref [W, m_tile] f32, is_set: bool)
    chunk_i: int,
    qar_t_r,                 # VMEM [n_q, W, 128] bf16
    q_slot: int,
    g_t_ref,                 # VMEM [3, W, 128] or [W, 128] bf16
    g_slot: int | None,
    dln_t_buf,               # VMEM [W, m_tile] f32
    xin_t_buf,               # VMEM [W, m_tile] f32
    dxin_t_buf,              # VMEM [W, 256] f32 (local to this 256-tok chunk!)
    meta_t_buf,              # VMEM [13 or 10, 8, m_tile] f32
    dqar_t_acc,              # VMEM [n_q, W, 128] f32
    dg_t_acc,                # VMEM [3, W, 128] or [W, 128] f32
    *,
    W: int,
) -> None:
    """Zero-XLU Transposed RMSNorm + Block-AttnRes Bwd on 256 tokens (register-accum dg & dqar!)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)
    c_off = chunk_i * 256
    s0 = c_off
    s1 = c_off + 128
    n_c32 = W // 32  # [32, 128] = 4 VREGs -> peak <= 20 VREGs, ZERO spills!

    # Pass 1: RMSNorm dg (VREG-accumulated across BOTH SBs -> 1 VMEM RMW!) + dot_pa (axis=0, 0 XLU!)
    rpa0 = meta_t_buf[0, :, pl.ds(s0, 128)]  # [8, 128]
    rpa1 = meta_t_buf[0, :, pl.ds(s1, 128)]  # [8, 128]

    def _p1_body(ci, carry):
        dot0_acc, dot1_acc = carry
        c0 = ci * 32
        if g_slot is None:
            gh = g_t_ref[pl.ds(c0, 32), :].astype(jnp.float32)
        else:
            gh = g_t_ref[g_slot, pl.ds(c0, 32), :].astype(jnp.float32)

        xu0 = (xin_t_buf[pl.ds(c0, 32), pl.ds(s0, 128)].reshape(4, 8, 128) * rpa0[None, :, :]).reshape(32, 128)
        dln0 = dln_t_buf[pl.ds(c0, 32), pl.ds(s0, 128)]
        dxu0 = dln0 * gh
        dot0_acc = dot0_acc + jnp.sum((dxu0 * xu0).reshape(4, 8, 128), axis=0)

        xu1 = (xin_t_buf[pl.ds(c0, 32), pl.ds(s1, 128)].reshape(4, 8, 128) * rpa1[None, :, :]).reshape(32, 128)
        dln1 = dln_t_buf[pl.ds(c0, 32), pl.ds(s1, 128)]
        dxu1 = dln1 * gh
        dot1_acc = dot1_acc + jnp.sum((dxu1 * xu1).reshape(4, 8, 128), axis=0)

        # Single VMEM RMW per 256 tokens (down from 8x in Wave-7!)
        dg_delta = dln0 * xu0 + dln1 * xu1
        if g_slot is None:
            dg_t_acc[pl.ds(c0, 32), :] = dg_t_acc[pl.ds(c0, 32), :] + dg_delta
        else:
            dg_t_acc[g_slot, pl.ds(c0, 32), :] = dg_t_acc[g_slot, pl.ds(c0, 32), :] + dg_delta
        return (dot0_acc, dot1_acc)

    z8 = jnp.zeros((8, 128), dtype=jnp.float32)
    dot0_8, dot1_8 = lax.fori_loop(0, n_c32, _p1_body, (z8, z8), unroll=2)
    dot_pa0 = jnp.broadcast_to(jnp.sum(dot0_8, axis=0, keepdims=True) * inv_w, (8, 128))
    dot_pa1 = jnp.broadcast_to(jnp.sum(dot1_8, axis=0, keepdims=True) * inv_w, (8, 128))

    if M == 1:
        dst_ref, is_set = d_dsts[0]

        def _p2_m1(ci, _):
            c0 = ci * 32
            if g_slot is None:
                gh = g_t_ref[pl.ds(c0, 32), :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_slot, pl.ds(c0, 32), :].astype(jnp.float32)
            for s_abs, rpa, dpa in ((s0, rpa0, dot_pa0), (s1, rpa1, dot_pa1)):
                xu = (xin_t_buf[pl.ds(c0, 32), pl.ds(s_abs, 128)].reshape(4, 8, 128) * rpa[None, :, :]).reshape(
                    32, 128
                )
                dxu = dln_t_buf[pl.ds(c0, 32), pl.ds(s_abs, 128)] * gh
                dx = ((dxu.reshape(4, 8, 128) - xu.reshape(4, 8, 128) * dpa[None, :, :]) * rpa[None, :, :]).reshape(
                    32, 128
                )
                if is_set:
                    dst_ref[pl.ds(c0, 32), pl.ds(s_abs, 128)] = dx
                else:
                    dst_ref[pl.ds(c0, 32), pl.ds(s_abs, 128)] = dst_ref[pl.ds(c0, 32), pl.ds(s_abs, 128)] + dx
            return None

        lax.fori_loop(0, n_c32, _p2_m1, None, unroll=2)
        return

    # Pass 2 (M > 1): Compute dxin_t_buf [W, 256] AND fuse d_alpha_k = sum(dxin * x_k, axis=0) in ONE pass!
    def _p2_dxin_dalpha(ci, da_carry):
        c0 = ci * 32
        if g_slot is None:
            gh = g_t_ref[pl.ds(c0, 32), :].astype(jnp.float32)
        else:
            gh = g_t_ref[g_slot, pl.ds(c0, 32), :].astype(jnp.float32)

        xu0 = (xin_t_buf[pl.ds(c0, 32), pl.ds(s0, 128)].reshape(4, 8, 128) * rpa0[None, :, :]).reshape(32, 128)
        dxu0 = dln_t_buf[pl.ds(c0, 32), pl.ds(s0, 128)] * gh
        dx0 = ((dxu0.reshape(4, 8, 128) - xu0.reshape(4, 8, 128) * dot_pa0[None, :, :]) * rpa0[None, :, :]).reshape(
            32, 128
        )
        dxin_t_buf[pl.ds(c0, 32), 0:128] = dx0

        xu1 = (xin_t_buf[pl.ds(c0, 32), pl.ds(s1, 128)].reshape(4, 8, 128) * rpa1[None, :, :]).reshape(32, 128)
        dxu1 = dln_t_buf[pl.ds(c0, 32), pl.ds(s1, 128)] * gh
        dx1 = ((dxu1.reshape(4, 8, 128) - xu1.reshape(4, 8, 128) * dot_pa1[None, :, :]) * rpa1[None, :, :]).reshape(
            32, 128
        )
        dxin_t_buf[pl.ds(c0, 32), 128:256] = dx1

        da_list = list(da_carry)
        for k in range(M):
            xk0 = src_refs[k][pl.ds(c0, 32), pl.ds(s0, 128)].astype(jnp.float32)
            xk1 = src_refs[k][pl.ds(c0, 32), pl.ds(s1, 128)].astype(jnp.float32)
            da_list[2 * k] = da_list[2 * k] + jnp.sum((dx0 * xk0).reshape(4, 8, 128), axis=0)
            da_list[2 * k + 1] = da_list[2 * k + 1] + jnp.sum((dx1 * xk1).reshape(4, 8, 128), axis=0)
        return tuple(da_list)

    da_init = tuple(z8 for _ in range(2 * M))
    da_raw = lax.fori_loop(0, n_c32, _p2_dxin_dalpha, da_init, unroll=1)

    # Softmax backward scalars per source k for sb0 & sb1 (pure [8, 128] VREGs, 0 XLU!)
    d_alphas_0 = [jnp.broadcast_to(jnp.sum(da_raw[2 * k], axis=0, keepdims=True), (8, 128)) for k in range(M)]
    d_alphas_1 = [jnp.broadcast_to(jnp.sum(da_raw[2 * k + 1], axis=0, keepdims=True), (8, 128)) for k in range(M)]

    a0_l = [meta_t_buf[1 + 2 * M + k, :, pl.ds(s0, 128)] for k in range(M)]
    a1_l = [meta_t_buf[1 + 2 * M + k, :, pl.ds(s1, 128)] for k in range(M)]
    s_da0 = sum(a0_l[k] * d_alphas_0[k] for k in range(M))
    s_da1 = sum(a1_l[k] * d_alphas_1[k] for k in range(M))

    dl_rk0_l, c_k0_l, dl_rk1_l, c_k1_l = [], [], [], []
    for k in range(M):
        rk0 = meta_t_buf[1 + k, :, pl.ds(s0, 128)]
        lk0 = meta_t_buf[1 + M + k, :, pl.ds(s0, 128)]
        dl0 = a0_l[k] * (d_alphas_0[k] - s_da0)
        dl_rk0_l.append(dl0 * rk0)
        c_k0_l.append(dl0 * lk0 * (rk0 * rk0) * inv_w)

        rk1 = meta_t_buf[1 + k, :, pl.ds(s1, 128)]
        lk1 = meta_t_buf[1 + M + k, :, pl.ds(s1, 128)]
        dl1 = a1_l[k] * (d_alphas_1[k] - s_da1)
        dl_rk1_l.append(dl1 * rk1)
        c_k1_l.append(dl1 * lk1 * (rk1 * rk1) * inv_w)

    # Pass 3: Scatter d_sk + accumulate dqar across ALL M sources & BOTH SBs in ONE VREG -> 1 VMEM RMW!
    def _p3_scatter(ci, _):
        c0 = ci * 32
        qh = qar_t_r[q_slot, pl.ds(c0, 32), :].astype(jnp.float32)
        dx0 = dxin_t_buf[pl.ds(c0, 32), 0:128]
        dx1 = dxin_t_buf[pl.ds(c0, 32), 128:256]
        dq_acc = jnp.zeros((32, 128), dtype=jnp.float32)

        for k in range(M):
            dst_ref, is_set = d_dsts[k]
            xk0 = src_refs[k][pl.ds(c0, 32), pl.ds(s0, 128)].astype(jnp.float32)
            xk1 = src_refs[k][pl.ds(c0, 32), pl.ds(s1, 128)].astype(jnp.float32)
            dq_acc = (
                dq_acc
                + (xk0.reshape(4, 8, 128) * dl_rk0_l[k][None, :, :]).reshape(32, 128)
                + (xk1.reshape(4, 8, 128) * dl_rk1_l[k][None, :, :]).reshape(32, 128)
            )
            d_s0 = (
                dx0.reshape(4, 8, 128) * a0_l[k][None, :, :]
                + qh.reshape(4, 8, 128) * dl_rk0_l[k][None, :, :]
                - xk0.reshape(4, 8, 128) * c_k0_l[k][None, :, :]
            ).reshape(32, 128)
            d_s1 = (
                dx1.reshape(4, 8, 128) * a1_l[k][None, :, :]
                + qh.reshape(4, 8, 128) * dl_rk1_l[k][None, :, :]
                - xk1.reshape(4, 8, 128) * c_k1_l[k][None, :, :]
            ).reshape(32, 128)
            if is_set:
                dst_ref[pl.ds(c0, 32), pl.ds(s0, 128)] = d_s0
                dst_ref[pl.ds(c0, 32), pl.ds(s1, 128)] = d_s1
            else:
                dst_ref[pl.ds(c0, 32), pl.ds(s0, 128)] = dst_ref[pl.ds(c0, 32), pl.ds(s0, 128)] + d_s0
                dst_ref[pl.ds(c0, 32), pl.ds(s1, 128)] = dst_ref[pl.ds(c0, 32), pl.ds(s1, 128)] + d_s1

        # 1 VMEM RMW per 256 tokens across all M sources (down from 32x in Wave-7!)
        dqar_t_acc[q_slot, pl.ds(c0, 32), :] = dqar_t_acc[q_slot, pl.ds(c0, 32), :] + dq_acc
        return None

    lax.fori_loop(0, n_c32, _p3_scatter, None, unroll=1)


def _swiglu_bwd_chunk_256(gu_buf, dact_buf, act_buf, dgu_buf, chunk_i: int, *, F: int) -> None:
    """Zero-Spill SwiGLU Bwd on 256 tokens using lax.fori_loop(..., unroll=2)."""
    c_off = chunk_i * 256
    n_f128 = F // 128

    def _r_body(ri, _):
        r_abs = c_off + ri * 64

        def _c_body(ci, _):
            col = ci * 128
            g_v = gu_buf[pl.ds(r_abs, 64), pl.ds(col, 128)].astype(jnp.float32)
            sig_g = jax.nn.sigmoid(g_v)
            silu_g = g_v * sig_g
            dsilu_g = sig_g * (1.0 + g_v * (1.0 - sig_g))
            u_v = gu_buf[pl.ds(r_abs, 64), pl.ds(F + col, 128)].astype(jnp.float32)
            act_buf[pl.ds(r_abs, 64), pl.ds(col, 128)] = (silu_g * u_v).astype(jnp.bfloat16)
            da = dact_buf[pl.ds(r_abs, 64), pl.ds(col, 128)]
            dgu_buf[pl.ds(r_abs, 64), pl.ds(col, 128)] = (da * (u_v * dsilu_g)).astype(jnp.bfloat16)
            dgu_buf[pl.ds(r_abs, 64), pl.ds(F + col, 128)] = (da * silu_g).astype(jnp.bfloat16)
            return None

        lax.fori_loop(0, n_f128, _c_body, None, unroll=2)
        return None

    lax.fori_loop(0, 4, _r_body, None, unroll=1)


def _ffn_bwd_sublayer_tile(
    src_refs: tuple,
    cache_ids: tuple,
    d_dsts: tuple,
    dcur_t_acc,          # VMEM [W, m_tile] f32 (holds dy_t in FP32!)
    l_loc: int,
    q_slot: int,
    qar_mat: jax.Array,  # [8, W] bf16
    qar_t_r, gpf_t_r, wgu_t_r, wdn_r,
    dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
    rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
    xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
    big_a_buf, big_b_buf, mid_buf, dact_buf,
    *,
    W: int,
    F: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """Wave-8 2-Chunk Ping-Pong FFN Sublayer Bwd with WS LHS-384 `dln_f_t` & `K=m_tile` `dW` GEMMs!"""
    wgu_t_l = wgu_t_r[l_loc, :, :]  # [W, 2F] bf16
    wdn_l = wdn_r[l_loc, :, :]      # [W, F] bf16
    # Snapshot full dy_t before dcur_t_acc is updated by AttnRes bwd (ZERO hazard!)
    dy_t_buf[...] = dcur_t_acc[...].astype(jnp.bfloat16)

    # Chunk 0 Recomp
    _ar_rmsnorm_recomp_chunk_256(
        src_refs, cache_ids, q_slot, 0, qar_mat, gpf_t_r, l_loc,
        rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
        xin_t_buf, ln_t_buf, meta_t_buf, W=W, eps=eps,
    )
    # Chunk 0 Fwd/Bwd projections on MXU
    big_a_buf[0:256, 0 : 2 * F] = lax.dot_general(
        ln_t_buf[:, 0:256], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dact_buf[0:256, :] = lax.dot_general(
        dy_t_buf[:, 0:256], wdn_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    if n_pairs_sb == 2:
        # Overlap Chunk 0 MXU || Chunk 1 AttnRes Recomp VPU!
        _ar_rmsnorm_recomp_chunk_256(
            src_refs, cache_ids, q_slot, 1, qar_mat, gpf_t_r, l_loc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, meta_t_buf, W=W, eps=eps,
        )
        # Overlap Chunk 1 MXU (gu, dact) || Chunk 0 SwiGLU Bwd VPU!
        big_a_buf[256:512, 0 : 2 * F] = lax.dot_general(
            ln_t_buf[:, 256:512], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        dact_buf[256:512, :] = lax.dot_general(
            dy_t_buf[:, 256:512], wdn_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        _swiglu_bwd_chunk_256(big_a_buf, dact_buf, mid_buf, big_b_buf, 0, F=F)

        # Overlap Chunk 0 WS-384 dln_f_t MXU (-25% MXU!) || Chunk 1 SwiGLU Bwd VPU!
        dln_t_buf[:, 0:256] = lax.dot_general(
            wgu_t_l, big_b_buf[0:256, 0 : 2 * F], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        _swiglu_bwd_chunk_256(big_a_buf, dact_buf, mid_buf, big_b_buf, 1, F=F)

        # Overlap Chunk 1 dln_f_t + FULL K=512 dwdn & dwgu_t MXU || Chunk 0 AttnRes Bwd VPU!
        dln_t_buf[:, 256:512] = lax.dot_general(
            wgu_t_l, big_b_buf[256:512, 0 : 2 * F], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...], mid_buf[:, 0:F], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
            ln_t_buf[...], big_b_buf[:, 0 : 2 * F], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )

        def _ar_bwd_pi(pi, _):
            _ar_rmsnorm_bwd_accum_chunk_256(
                src_refs, d_dsts, pi, qar_t_r, q_slot, gpf_t_r, l_loc,
                dln_t_buf, xin_t_buf, dxin_t_buf, meta_t_buf, dqar_t_acc, dgpf_t_acc, W=W,
            )
            return None

        lax.fori_loop(0, 2, _ar_bwd_pi, None, unroll=1)
    else:
        _swiglu_bwd_chunk_256(big_a_buf, dact_buf, mid_buf, big_b_buf, 0, F=F)
        dln_t_buf[:, 0:256] = lax.dot_general(
            wgu_t_l, big_b_buf[0:256, 0 : 2 * F], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...], mid_buf[:, 0:F], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
            ln_t_buf[...], big_b_buf[:, 0 : 2 * F], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        )
        _ar_rmsnorm_bwd_accum_chunk_256(
            src_refs, d_dsts, 0, qar_t_r, q_slot, gpf_t_r, l_loc,
            dln_t_buf, xin_t_buf, dxin_t_buf, meta_t_buf, dqar_t_acc, dgpf_t_acc, W=W,
        )


def _attn_bwd_sublayer_tile(
    src_refs: tuple,
    cache_ids: tuple,
    d_dsts: tuple,
    dcur_t_acc,          # VMEM [W, m_tile] f32
    lse_r,               # in [sb_per_tile, 3, H_pad, 128] f32
    l_loc: int,
    q_slot: int,
    qar_mat: jax.Array,  # [8, W] bf16
    qar_t_r, gpa_t_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
    dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
    rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
    xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
    big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
    q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
    qu_buf, ku_buf, r_buf, D_buf,
    *,
    W: int,
    H: int,
    H_pad: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """Wave-8 Dual-MXU Paired Attention Sublayer Bwd with WS LHS-384 `dog_t` & `dln_a_t` + `K=m_tile` `dW`!"""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]

    wqgkv_t_l = wqgkv_t_r[l_loc, :, :]  # [W, 4W] bf16
    wo_t_l = wo_t_r[l_loc, :, :]        # [W, W] bf16 (pre-transposed w_o^T!)
    dy_t_buf[...] = dcur_t_acc[...].astype(jnp.bfloat16)

    # Chunk 0 Recomp + Projections (dog_t is WS LHS-384 AND already transposed for Attn Bwd!)
    _ar_rmsnorm_recomp_chunk_256(
        src_refs, cache_ids, q_slot, 0, qar_mat, gpa_t_r, l_loc,
        rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
        xin_t_buf, ln_t_buf, meta_t_buf, W=W, eps=eps,
    )
    big_a_buf[0:256, 0 : 4 * W] = lax.dot_general(
        ln_t_buf[:, 0:256], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dog_t_buf[:, 0:256] = lax.dot_general(
        wo_t_l, dy_t_buf[:, 0:256], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    if n_pairs_sb == 2:
        _ar_rmsnorm_recomp_chunk_256(
            src_refs, cache_ids, q_slot, 1, qar_mat, gpa_t_r, l_loc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, meta_t_buf, W=W, eps=eps,
        )
        big_a_buf[256:512, 0 : 4 * W] = lax.dot_general(
            ln_t_buf[:, 256:512], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        dog_t_buf[:, 256:512] = lax.dot_general(
            wo_t_l, dy_t_buf[:, 256:512], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

    lse_sbs = tuple(lse_r[sb_i, l_loc, :, :] for sb_i in range(2 * n_pairs_sb))

    # Concurrent Dual-MXU Paired Attention Backward (`lax.fori_loop` over head-pairs -> 3x smaller MLIR!)
    def _head_pair_bwd(p, _):
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        gq0 = gqt_r[l_loc, pl.ds(c0, 64), :].astype(jnp.float32)
        gq1 = gqt_r[l_loc, pl.ds(c0 + 64, 64), :].astype(jnp.float32)
        gk0 = gkt_r[l_loc, pl.ds(c0, 64), :].astype(jnp.float32)
        gk1 = gkt_r[l_loc, pl.ds(c0 + 64, 64), :].astype(jnp.float32)

        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                q_t = jnp.swapaxes(big_a_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(c0, 128)], 0, 1)
                q0 = q_t[0:64, :].astype(jnp.float32)
                rq0 = lax.rsqrt(jnp.sum(q0 * q0, axis=0, keepdims=True) * inv64 + eps)
                qu0 = q0 * rq0
                qu_buf[pi, sb_off : sb_off + 64, :] = qu0
                r_buf[pi, (sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :] = jnp.broadcast_to(rq0, (8, 128))
                q_mat[pi, sb_off : sb_off + 64, sb_off : sb_off + 128] = (qu0 * gq0).astype(jnp.bfloat16)

                q1 = q_t[64:128, :].astype(jnp.float32)
                rq1 = lax.rsqrt(jnp.sum(q1 * q1, axis=0, keepdims=True) * inv64 + eps)
                qu1 = q1 * rq1
                qu_buf[pi, sb_off + 64 : sb_off + 128, :] = qu1
                r_buf[pi, (sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :] = jnp.broadcast_to(rq1, (8, 128))
                q_mat[pi, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (qu1 * gq1).astype(jnp.bfloat16)

            for sb_i, sb_off in ((0, 0), (1, 128)):
                k_t = jnp.swapaxes(big_a_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(2 * W + c0, 128)], 0, 1)
                k0 = k_t[0:64, :].astype(jnp.float32)
                rk0 = lax.rsqrt(jnp.sum(k0 * k0, axis=0, keepdims=True) * inv64 + eps)
                ku0 = k0 * rk0
                ku_buf[pi, sb_off : sb_off + 64, :] = ku0
                r_buf[pi, (4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :] = jnp.broadcast_to(rk0, (8, 128))
                k_mat[pi, sb_off : sb_off + 64, 0:128] = (ku0 * gk0).astype(jnp.bfloat16)

                k1 = k_t[64:128, :].astype(jnp.float32)
                rk1 = lax.rsqrt(jnp.sum(k1 * k1, axis=0, keepdims=True) * inv64 + eps)
                ku1 = k1 * rk1
                ku_buf[pi, sb_off + 64 : sb_off + 128, :] = ku1
                r_buf[pi, (5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :] = jnp.broadcast_to(rk1, (8, 128))
                k_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = (ku1 * gk1).astype(jnp.bfloat16)

        # Concurrent Dual-MXU 1: QK^T (pair 0 || pair 1!)
        for pi in range(n_pairs_sb):
            s_buf[pi, :, :] = lax.dot_general(
                k_mat[pi, :, :], q_mat[pi, :, :], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        for pi in range(n_pairs_sb):
            s0 = pi * 256
            lse_a = lse_sbs[2 * pi]
            lse_b = lse_sbs[2 * pi + 1]
            for sb_off, h_off, h_idx, lse_sb in (
                (0, 0, h0, lse_a),
                (0, 128, h1, lse_a),
                (128, 0, h0, lse_b),
                (128, 128, h1, lse_b),
            ):
                # Pure axis=0 1-VREG select for dynamic h_idx (0 XLU!)
                lse_row = jnp.sum(jnp.where(h_rows == h_idx, lse_sb, 0.0), axis=0, keepdims=True)
                st = s_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
                pTf = jnp.exp2(st - lse_row)
                pTf_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] = pTf
                pT_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] = pTf.astype(jnp.bfloat16)

            for sb_off in (0, 128):
                v_t = jnp.swapaxes(big_a_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(3 * W + c0, 128)], 0, 1)
                v_mat[pi, sb_off : sb_off + 64, 0:128] = v_t[0:64, :]
                v_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = v_t[64:128, :]

        # Concurrent Dual-MXU 2: PV (pair 0 || pair 1!)
        for pi in range(n_pairs_sb):
            s_buf[pi, :, :] = lax.dot_general(
                v_mat[pi, :, :], pT_buf[pi, :, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        # G1 Gate Bwd + Zero-XLU D (reads dog_t_buf directly, writes ag_t_buf directly — 0 swapaxes!)
        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                g_t_bf = jnp.swapaxes(big_a_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(W + c0, 128)], 0, 1)
                dog0 = dog_t_buf[pl.ds(c0, 64), s0 + sb_off : s0 + sb_off + 128].astype(jnp.float32)
                dog1 = dog_t_buf[pl.ds(c0 + 64, 64), s0 + sb_off : s0 + sb_off + 128].astype(jnp.float32)
                dg_halves = []
                for hi, dog_h in ((0, dog0), (1, dog1)):
                    r0 = hi * 64
                    r1 = r0 + 64
                    o_h = s_buf[pi, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128]
                    g_h = g_t_bf[r0:r1, :].astype(jnp.float32)
                    sig_h = jax.nn.sigmoid(g_h)
                    ag_t_buf[pl.ds(c0 + r0, 64), s0 + sb_off : s0 + sb_off + 128] = (o_h * sig_h).astype(jnp.bfloat16)
                    do_raw_h = dog_h * sig_h
                    dg_halves.append((do_raw_h * o_h * (1.0 - sig_h)).astype(jnp.bfloat16))
                    D_h = jnp.sum(do_raw_h * o_h, axis=0, keepdims=True)
                    d_slot = (sb_i * 2 + hi) * 8
                    D_buf[pi, d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                    do_mat[pi, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(jnp.bfloat16)

                big_b_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(W + c0, 128)] = jnp.swapaxes(
                    jnp.concatenate(dg_halves, axis=0), 0, 1
                )

        # Concurrent 4-Way Dual-MXU 3 & 4: dV(0..1) || dP_T(0..1)!
        for pi in range(n_pairs_sb):
            do_m = do_mat[pi, :, :]
            dv_buf[pi, :, :] = lax.dot_general(
                do_m, pT_buf[pi, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            s_buf[pi, :, :] = lax.dot_general(
                v_mat[pi, :, :], do_m, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_off in (0, 128):
                dv0 = dv_buf[pi, sb_off : sb_off + 64, 0:128].astype(jnp.bfloat16)
                dv1 = dv_buf[pi, sb_off + 64 : sb_off + 128, 128:256].astype(jnp.bfloat16)
                big_b_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(3 * W + c0, 128)] = jnp.swapaxes(
                    jnp.concatenate([dv0, dv1], axis=0), 0, 1
                )

        # Zero-Spill Half-Quadrant dS_T (register-accumulated dssum across all SBs -> 4x fewer RMWs!)
        for h_off, h_idx, d_base in ((0, h0, 0), (128, h1, 8)):
            for half in (0, 64):
                ds_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for pi in range(n_pairs_sb):
                    for sb_off, d_off in ((0, 0), (128, 16)):
                        D_8 = D_buf[pi, d_base + d_off : d_base + d_off + 8, :]
                        p_h = pTf_buf[pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        dp_h = s_buf[pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        ds_h = p_h * (dp_h.reshape(8, 8, 128) - D_8[None, :, :]).reshape(64, 128)
                        ds_acc = ds_acc + ds_h
                        pT_buf[pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (
                            ds_h * 0.125
                        ).astype(jnp.bfloat16)
                dssum_acc[l_loc, h_idx, half : half + 64, :] = (
                    dssum_acc[l_loc, h_idx, half : half + 64, :] + ds_acc
                )

        # Concurrent 4-Way Dual-MXU 5 & 6: dQ_n(0..1) || dK_n(0..1)!
        for pi in range(n_pairs_sb):
            dsT_m = pT_buf[pi, :, :]
            s_buf[pi, :, :] = lax.dot_general(
                k_mat[pi, :, :], dsT_m, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dv_buf[pi, :, :] = lax.dot_general(
                q_mat[pi, :, :], dsT_m, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )

        # Zero-XLU QK-RMSNorm Bwd (register-accum dgqt & dgkt across all SBs -> 4x fewer RMWs!)
        dgq0_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        dgq1_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        dgk0_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        dgk1_acc = jnp.zeros((64, 128), dtype=jnp.float32)

        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                dqn0 = s_buf[pi, sb_off : sb_off + 64, sb_off : sb_off + 128]
                qu0 = qu_buf[pi, sb_off : sb_off + 64, :]
                dgq0_acc = dgq0_acc + dqn0 * qu0
                dqx0 = dqn0 * gq0
                qdot0 = jnp.sum(dqx0 * qu0, axis=0, keepdims=True) * inv64
                rq0_8 = r_buf[pi, (sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :]
                dq0 = ((dqx0 - qu0 * qdot0).reshape(8, 8, 128) * rq0_8[None, :, :]).reshape(64, 128).astype(
                    jnp.bfloat16
                )

                dqn1 = s_buf[pi, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                qu1 = qu_buf[pi, sb_off + 64 : sb_off + 128, :]
                dgq1_acc = dgq1_acc + dqn1 * qu1
                dqx1 = dqn1 * gq1
                qdot1 = jnp.sum(dqx1 * qu1, axis=0, keepdims=True) * inv64
                rq1_8 = r_buf[pi, (sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :]
                dq1 = ((dqx1 - qu1 * qdot1).reshape(8, 8, 128) * rq1_8[None, :, :]).reshape(64, 128).astype(
                    jnp.bfloat16
                )

                big_b_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(c0, 128)] = jnp.swapaxes(
                    jnp.concatenate([dq0, dq1], axis=0), 0, 1
                )

                dkn0 = dv_buf[pi, sb_off : sb_off + 64, 0:128]
                ku0 = ku_buf[pi, sb_off : sb_off + 64, :]
                dgk0_acc = dgk0_acc + dkn0 * ku0
                dkx0 = dkn0 * gk0
                kdot0 = jnp.sum(dkx0 * ku0, axis=0, keepdims=True) * inv64
                rk0_8 = r_buf[pi, (4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :]
                dk0 = ((dkx0 - ku0 * kdot0).reshape(8, 8, 128) * rk0_8[None, :, :]).reshape(64, 128).astype(
                    jnp.bfloat16
                )

                dkn1 = dv_buf[pi, sb_off + 64 : sb_off + 128, 128:256]
                ku1 = ku_buf[pi, sb_off + 64 : sb_off + 128, :]
                dgk1_acc = dgk1_acc + dkn1 * ku1
                dkx1 = dkn1 * gk1
                kdot1 = jnp.sum(dkx1 * ku1, axis=0, keepdims=True) * inv64
                rk1_8 = r_buf[pi, (5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :]
                dk1 = ((dkx1 - ku1 * kdot1).reshape(8, 8, 128) * rk1_8[None, :, :]).reshape(64, 128).astype(
                    jnp.bfloat16
                )

                big_b_buf[s0 + sb_off : s0 + sb_off + 128, pl.ds(2 * W + c0, 128)] = jnp.swapaxes(
                    jnp.concatenate([dk0, dk1], axis=0), 0, 1
                )

        dgqt_acc[l_loc, pl.ds(c0, 64), :] = dgqt_acc[l_loc, pl.ds(c0, 64), :] + dgq0_acc
        dgqt_acc[l_loc, pl.ds(c0 + 64, 64), :] = dgqt_acc[l_loc, pl.ds(c0 + 64, 64), :] + dgq1_acc
        dgkt_acc[l_loc, pl.ds(c0, 64), :] = dgkt_acc[l_loc, pl.ds(c0, 64), :] + dgk0_acc
        dgkt_acc[l_loc, pl.ds(c0 + 64, 64), :] = dgkt_acc[l_loc, pl.ds(c0 + 64, 64), :] + dgk1_acc
        return None

    lax.fori_loop(0, n_pairs, _head_pair_bwd, None, unroll=1)

    # WS LHS-384 dln_a_t (-25% MXU!) + FULL K=m_tile dwo & dwqgkv_t overlapped with Chunk 0 AttnRes Bwd!
    dln_t_buf[:, 0:256] = lax.dot_general(
        wqgkv_t_l, big_b_buf[0:256, 0 : 4 * W], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    if n_pairs_sb == 2:
        dln_t_buf[:, 256:512] = lax.dot_general(
            wqgkv_t_l, big_b_buf[256:512, 0 : 4 * W], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
    dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
        dy_t_buf[...], ag_t_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...], big_b_buf[:, 0 : 4 * W], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    def _ar_bwd_attn_pi(pi, _):
        _ar_rmsnorm_bwd_accum_chunk_256(
            src_refs, d_dsts, pi, qar_t_r, q_slot, gpa_t_r, l_loc,
            dln_t_buf, xin_t_buf, dxin_t_buf, meta_t_buf, dqar_t_acc, dgpa_t_acc, W=W,
        )
        return None

    lax.fori_loop(0, n_pairs_sb, _ar_bwd_attn_pi, None, unroll=1)


# ---------------------------------------------------------------------------
# Stage 0 Forward (L0..L2) & Stage 1 Forward (L3..L5 + sub_fin + final_norm)
# ---------------------------------------------------------------------------

def _stage0_fwd_pallas(
    r0_pad: jax.Array,  # [M_pad, W] bf16
    wqgkv_t_0, wo_0, wgu_t_0, wdn_0, gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_mat_0, bht_0,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = ((H + 7) // 8) * 8
    big_w = max(2 * F, 4 * W)

    def _kernel(
        r0_ref, wqgkv_t_r, wo_r, wgu_t_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_mat_r, bht_r,
        r1_t_out, r2_t_out, r3_t_out, r4_t_out, r5_t_out, r6_t_out, lse_out,
        r0_t_buf, r4_t_buf, cur_t_buf, rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
        xin_t_128, ln_t_buf, ag_t_buf, big_buf, act_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_paired_2sb_zeros(q_mat, k_mat, v_mat, None, n_pairs_sb)
        qar_mat = qar_mat_r[...]  # [8, W] bf16

        # Transpose r0 ONCE into r0_t_buf [W, m_tile] & cache r0 rstd + all-6-sublayer logits!
        _transpose_in_to_t(r0_ref, r0_t_buf, W=W, sb_per_tile=sb_per_tile)
        _cache_rstd_logits_tile(
            r0_t_buf, qar_mat, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # Schedule for Stage 0 (L0, L1, L2):
        # (srcs_a, cids_a, skip_a, out_a, srcs_f, cids_f, out_f, dst_f_buf, cache_r4_after)
        sched = (
            ((r0_t_buf,), (0,), False, r1_t_out, (r0_t_buf, cur_t_buf), (0, None), r2_t_out, cur_t_buf, False),
            ((r0_t_buf, cur_t_buf), (0, None), True, r3_t_out, (r0_t_buf, cur_t_buf), (0, None), r4_t_out, r4_t_buf, True),
            ((r0_t_buf, r4_t_buf), (0, 1), False, r5_t_out, (r0_t_buf, r4_t_buf, cur_t_buf), (0, 1, None), r6_t_out, cur_t_buf, False),
        )

        for l_loc in range(3):
            srcs_a, cids_a, skip_a, out_a, srcs_f, cids_f, out_f, dst_f_buf, cache_r4 = sched[l_loc]
            wqgkv_t_l = wqgkv_t_r[l_loc, :, :]
            wo_l = wo_r[l_loc, :, :]
            wgu_t_l = wgu_t_r[l_loc, :, :]
            wdn_l = wdn_r[l_loc, :, :]

            # --- Attention Sublayer (2-Chunk MXU || VPU Ping-Pong + Dual-MXU Attn + WS-384 w_o!) ---
            _ar_rmsnorm_fwd_chunk_256(
                srcs_a, cids_a, 2 * l_loc, 0, qar_mat, gpa_t_r, l_loc,
                rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
            )
            big_buf[0:256, 0 : 4 * W] = lax.dot_general(
                ln_t_buf[:, 0:256], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            if n_pairs_sb == 2:
                _ar_rmsnorm_fwd_chunk_256(
                    srcs_a, cids_a, 2 * l_loc, 1, qar_mat, gpa_t_r, l_loc,
                    rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
                )
                big_buf[256:512, 0 : 4 * W] = lax.dot_general(
                    ln_t_buf[:, 256:512], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

            _attn_paired_fwd(
                big_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf, lse_out,
                q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            delta_a_t = lax.dot_general(
                wo_l, ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            if skip_a:
                res_a_t = (cur_t_buf[...].astype(jnp.float32) + delta_a_t).astype(jnp.bfloat16)
            else:
                res_a_t = delta_a_t.astype(jnp.bfloat16)
            cur_t_buf[...] = res_a_t
            out_a[...] = res_a_t

            # --- FFN Sublayer (2-Chunk MXU || VPU Ping-Pong + WS-384 w_dn!) ---
            _ar_rmsnorm_fwd_chunk_256(
                srcs_f, cids_f, 2 * l_loc + 1, 0, qar_mat, gpf_t_r, l_loc,
                rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
            )
            big_buf[0:256, 0 : 2 * F] = lax.dot_general(
                ln_t_buf[:, 0:256], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            if n_pairs_sb == 2:
                _ar_rmsnorm_fwd_chunk_256(
                    srcs_f, cids_f, 2 * l_loc + 1, 1, qar_mat, gpf_t_r, l_loc,
                    rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
                )
                big_buf[256:512, 0 : 2 * F] = lax.dot_general(
                    ln_t_buf[:, 256:512], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                _swiglu_fwd_chunk_256(big_buf, act_buf, 0, F=F)
                df0 = lax.dot_general(
                    wdn_l, act_buf[0:256, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                _swiglu_fwd_chunk_256(big_buf, act_buf, 1, F=F)
                rf0 = (cur_t_buf[:, 0:256].astype(jnp.float32) + df0).astype(jnp.bfloat16)
                dst_f_buf[:, 0:256] = rf0
                out_f[:, 0:256] = rf0
                df1 = lax.dot_general(
                    wdn_l, act_buf[256:512, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                rf1 = (cur_t_buf[:, 256:512].astype(jnp.float32) + df1).astype(jnp.bfloat16)
                dst_f_buf[:, 256:512] = rf1
                out_f[:, 256:512] = rf1
            else:
                _swiglu_fwd_chunk_256(big_buf, act_buf, 0, F=F)
                df0 = lax.dot_general(
                    wdn_l, act_buf[0:256, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                rf0 = (cur_t_buf[:, 0:256].astype(jnp.float32) + df0).astype(jnp.bfloat16)
                dst_f_buf[:, 0:256] = rf0
                out_f[:, 0:256] = rf0

            if cache_r4:
                _cache_rstd_logits_tile(
                    r4_t_buf, qar_mat, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
                )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_bvt_s0_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, 3, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((3, W, 4 * W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 2 * F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r0_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r4_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # cur_t_buf
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((8, m_tile), jnp.float32),                # cur_rstd_buf
            pltpu.VMEM((8, m_tile), jnp.float32),                # cur_log_buf
            pltpu.VMEM((W, 128), jnp.float32),                   # xin_t_128
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((m_tile, big_w), jnp.bfloat16),           # big_buf (qgkv / gu)
            pltpu.VMEM((m_tile, F), jnp.bfloat16),               # act_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # q_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # k_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # v_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # s_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # pT_buf
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(r0_pad, wqgkv_t_0, wo_0, wgu_t_0, wdn_0, gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_mat_0, bht_0)


def _stage1_fwd_pallas(
    r0_pad, r4_t_pad, r6_t_pad,
    wqgkv_t_1, wo_1, wgu_t_1, wdn_1, gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_mat_1, gfin_t, bht_1,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = ((H + 7) // 8) * 8
    big_w = max(2 * F, 4 * W)

    def _kernel(
        r0_ref, r4_t_ref, r6_t_ref,
        wqgkv_t_r, wo_r, wgu_t_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_mat_r, gfin_t_r, bht_r,
        r7_t_out, r8_t_out, r9_t_out, r10_t_out, r11_t_out, r12_t_out, enc_out, lse_out,
        r0_t_buf, r8_t_buf, cur_t_buf, rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
        xin_t_128, ln_t_buf, ag_t_buf, big_buf, act_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_paired_2sb_zeros(q_mat, k_mat, v_mat, None, n_pairs_sb)
        qar_mat = qar_mat_r[...]  # [8, W] bf16

        _transpose_in_to_t(r0_ref, r0_t_buf, W=W, sb_per_tile=sb_per_tile)
        cur_t_buf[...] = r6_t_ref[...]

        # Precompute & cache rstd + all-7-sublayer MXU logits ONCE for r0 & r4!
        _cache_rstd_logits_tile(
            r0_t_buf, qar_mat, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_ref, qar_mat, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # Schedule for Stage 1 (L3, L4, L5 + sub_fin + final_norm):
        sched = (
            ((r0_t_buf, r4_t_ref, cur_t_buf), (0, 1, None), True, r7_t_out,
             (r0_t_buf, r4_t_ref, cur_t_buf), (0, 1, None), r8_t_out, r8_t_buf, True),
            ((r0_t_buf, r4_t_ref, r8_t_buf), (0, 1, 2), False, r9_t_out,
             (r0_t_buf, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), r10_t_out, cur_t_buf, False),
            ((r0_t_buf, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), True, r11_t_out,
             (r0_t_buf, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), r12_t_out, cur_t_buf, False),
        )

        for l_loc in range(3):
            srcs_a, cids_a, skip_a, out_a, srcs_f, cids_f, out_f, dst_f_buf, cache_r8 = sched[l_loc]
            wqgkv_t_l = wqgkv_t_r[l_loc, :, :]
            wo_l = wo_r[l_loc, :, :]
            wgu_t_l = wgu_t_r[l_loc, :, :]
            wdn_l = wdn_r[l_loc, :, :]

            # Attention sublayer
            _ar_rmsnorm_fwd_chunk_256(
                srcs_a, cids_a, 2 * l_loc, 0, qar_mat, gpa_t_r, l_loc,
                rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
            )
            big_buf[0:256, 0 : 4 * W] = lax.dot_general(
                ln_t_buf[:, 0:256], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            if n_pairs_sb == 2:
                _ar_rmsnorm_fwd_chunk_256(
                    srcs_a, cids_a, 2 * l_loc, 1, qar_mat, gpa_t_r, l_loc,
                    rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
                )
                big_buf[256:512, 0 : 4 * W] = lax.dot_general(
                    ln_t_buf[:, 256:512], wqgkv_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

            _attn_paired_fwd(
                big_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf, lse_out,
                q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            delta_a_t = lax.dot_general(
                wo_l, ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            if skip_a:
                res_a_t = (cur_t_buf[...].astype(jnp.float32) + delta_a_t).astype(jnp.bfloat16)
            else:
                res_a_t = delta_a_t.astype(jnp.bfloat16)
            cur_t_buf[...] = res_a_t
            out_a[...] = res_a_t

            # FFN sublayer
            _ar_rmsnorm_fwd_chunk_256(
                srcs_f, cids_f, 2 * l_loc + 1, 0, qar_mat, gpf_t_r, l_loc,
                rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
            )
            big_buf[0:256, 0 : 2 * F] = lax.dot_general(
                ln_t_buf[:, 0:256], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            if n_pairs_sb == 2:
                _ar_rmsnorm_fwd_chunk_256(
                    srcs_f, cids_f, 2 * l_loc + 1, 1, qar_mat, gpf_t_r, l_loc,
                    rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
                )
                big_buf[256:512, 0 : 2 * F] = lax.dot_general(
                    ln_t_buf[:, 256:512], wgu_t_l, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
                _swiglu_fwd_chunk_256(big_buf, act_buf, 0, F=F)
                df0 = lax.dot_general(
                    wdn_l, act_buf[0:256, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                _swiglu_fwd_chunk_256(big_buf, act_buf, 1, F=F)
                rf0 = (cur_t_buf[:, 0:256].astype(jnp.float32) + df0).astype(jnp.bfloat16)
                dst_f_buf[:, 0:256] = rf0
                out_f[:, 0:256] = rf0
                df1 = lax.dot_general(
                    wdn_l, act_buf[256:512, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                rf1 = (cur_t_buf[:, 256:512].astype(jnp.float32) + df1).astype(jnp.bfloat16)
                dst_f_buf[:, 256:512] = rf1
                out_f[:, 256:512] = rf1
            else:
                _swiglu_fwd_chunk_256(big_buf, act_buf, 0, F=F)
                df0 = lax.dot_general(
                    wdn_l, act_buf[0:256, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
                )
                rf0 = (cur_t_buf[:, 0:256].astype(jnp.float32) + df0).astype(jnp.bfloat16)
                dst_f_buf[:, 0:256] = rf0
                out_f[:, 0:256] = rf0

            if cache_r8:
                _cache_rstd_logits_tile(
                    r8_t_buf, qar_mat, rstd_cache, logits_cache, 2, W=W, sb_per_tile=sb_per_tile, eps=eps
                )

        # Fused sub_fin (q_slot=6) + final_norm -> ln_t_buf -> transpose ONCE to enc_out!
        def _fin_fwd_pi(pi, _):
            _ar_rmsnorm_fwd_chunk_256(
                (r0_t_buf, r4_t_ref, r8_t_buf, cur_t_buf), (0, 1, 2, None), 6, pi, qar_mat, gfin_t_r, None,
                rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_128, ln_t_buf, W=W, eps=eps,
            )
            return None

        lax.fori_loop(0, n_pairs_sb, _fin_fwd_pi, None, unroll=1)
        _transpose_t_to_out(ln_t_buf, enc_out, W=W, sb_per_tile=sb_per_tile)

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_bvt_s1_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_sb, 3, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((3, W, 4 * W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 2 * F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r0_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r8_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # cur_t_buf
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((8, m_tile), jnp.float32),                # cur_rstd_buf
            pltpu.VMEM((8, m_tile), jnp.float32),                # cur_log_buf
            pltpu.VMEM((W, 128), jnp.float32),                   # xin_t_128
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((m_tile, big_w), jnp.bfloat16),           # big_buf
            pltpu.VMEM((m_tile, F), jnp.bfloat16),               # act_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # q_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # k_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # v_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # s_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # pT_buf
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
        r0_pad, r4_t_pad, r6_t_pad,
        wqgkv_t_1, wo_1, wgu_t_1, wdn_1, gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_mat_1, gfin_t, bht_1,
    )


# ---------------------------------------------------------------------------
# Stage 1 Backward (final_norm + sub_fin + L5..L3) & Stage 0 Backward (L2..L0)
# ---------------------------------------------------------------------------

def _stage1_bwd_pallas(
    r0_pad, r4_t_pad, r6_t_pad, r7_t_pad, r8_t_pad, r9_t_pad, r10_t_pad, r11_t_pad, r12_t_pad,
    d_enc_pad, lse_345,
    wqgkv_t_1, wo_t_1, wgu_t_1, wdn_1, gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = lse_345.shape[2]
    big_w = max(2 * F, 4 * W)

    def _bwd_kernel(
        r0_r, r4_t_r, r6_t_r, r7_t_r, r8_t_r, r9_t_r, r10_t_r, r11_t_r, r12_t_r,
        denc_r, lse_r,
        wqgkv_t_r, wo_t_r, wgu_t_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, gfin_t_r, bht_r,
        dr0_t_out, dr4_t_out, dr6_t_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_t_out, dgqt_out, dgkt_out, dgpf_t_out, dqar_t_out, dgfin_t_out, dssum_out,
        # VMEM scratch: dW accums (single-buffered, flushed via async_copy to HBM!)
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_t_acc, dgqt_acc, dgkt_acc, dgpf_t_acc, dqar_t_acc, dgfin_t_acc, dssum_acc,
        # VMEM scratch: per-tile transposed d_res + r0_t + rstd/logits caches
        dr0_t_acc, dr4_t_acc, dr8_t_acc, dcur_t_acc, r0_t_buf,
        rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
        # VMEM scratch: m_tile working buffers (aliased across FFN & Attn + Dual-MXU Attn!)
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
        big_a_buf, big_b_buf, mid_buf, dact_buf, ag_t_buf, dog_t_buf,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
        qu_buf, ku_buf, r_buf, D_buf, dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((3, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((3, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((3, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((3, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((7, W, 128), dtype=jnp.float32)
            dgfin_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((3, H, 128, 128), dtype=jnp.float32)
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_pairs_sb)

        qar_mat = qar_mat_r[...]  # [8, W] bf16
        _transpose_in_to_t(r0_r, r0_t_buf, W=W, sb_per_tile=sb_per_tile)

        # Precompute & cache rstd + all-7-sublayer MXU logits ONCE for r0, r4, AND r8!
        _cache_rstd_logits_tile(
            r0_t_buf, qar_mat, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_r, qar_mat, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r8_t_r, qar_mat, rstd_cache, logits_cache, 2, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # 0. Fused 117/128 pad-mask + transpose d_enc -> dln_t_buf (ZERO i1 reshapes!)
        tok_ok_128_f = (
            jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (128, 128)) < 117
        ).astype(jnp.float32)

        def _mask_denc_sb(sb, _):
            s0 = sb * 128
            for c in range(0, W, 128):
                de_t = jnp.swapaxes(denc_r[pl.ds(s0, 128), c : c + 128], 0, 1).astype(jnp.float32)
                dln_t_buf[c : c + 128, pl.ds(s0, 128)] = de_t * tok_ok_128_f
            return None

        lax.fori_loop(0, sb_per_tile, _mask_denc_sb, None, unroll=2)

        # Fused sub_fin (sub=12, q_slot=6) + final_norm backward
        def _fin_bwd_pi(pi, _):
            _ar_rmsnorm_recomp_chunk_256(
                (r0_t_buf, r4_t_r, r8_t_r, r12_t_r), (0, 1, 2, None), 6, pi, qar_mat, gfin_t_r, None,
                rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf, xin_t_buf, None, meta_t_buf, W=W, eps=eps,
            )
            _ar_rmsnorm_bwd_accum_chunk_256(
                (r0_t_buf, r4_t_r, r8_t_r, r12_t_r),
                ((dr0_t_acc, True), (dr4_t_acc, True), (dr8_t_acc, True), (dcur_t_acc, True)),
                pi, qar_t_r, 6, gfin_t_r, None,
                dln_t_buf, xin_t_buf, dxin_t_buf, meta_t_buf, dqar_t_acc, dgfin_t_acc, W=W,
            )
            return None

        lax.fori_loop(0, n_pairs_sb, _fin_bwd_pi, None, unroll=1)

        # 1. Layer 5 (l_loc=2): L5f (q_slot=5) -> L5a (q_slot=4)
        _ffn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r, r8_t_r, r11_t_r), (0, 1, 2, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 2, 5, qar_mat,
            qar_t_r, gpf_t_r, wgu_t_r, wdn_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, mid_buf, dact_buf,
            W=W, F=F, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r, r8_t_r, r10_t_r), (0, 1, 2, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, lse_r, 2, 4, qar_mat,
            qar_t_r, gpa_t_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # 2. Layer 4 (l_loc=1): L4f (q_slot=3) -> L4a (q_slot=2, skip=False) -> promote dr8_t_acc!
        _ffn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r, r8_t_r, r9_t_r), (0, 1, 2, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 1, 3, qar_mat,
            qar_t_r, gpf_t_r, wgu_t_r, wdn_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, mid_buf, dact_buf,
            W=W, F=F, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r, r8_t_r), (0, 1, 2),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False)),
            dcur_t_acc, lse_r, 1, 2, qar_mat,
            qar_t_r, gpa_t_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        dcur_t_acc[...] = dr8_t_acc[...]

        # 3. Layer 3 (l_loc=0): L3f (q_slot=1) -> L3a (q_slot=0)
        _ffn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r, r7_t_r), (0, 1, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 0, 1, qar_mat,
            qar_t_r, gpf_t_r, wgu_t_r, wdn_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, mid_buf, dact_buf,
            W=W, F=F, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r, r6_t_r), (0, 1, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, lse_r, 0, 0, qar_mat,
            qar_t_r, gpa_t_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # Emit ONLY 3 transposed boundary gradients (ZERO transposes!)
        dr0_t_out[...] = dr0_t_acc[...].astype(jnp.bfloat16)
        dr4_t_out[...] = dr4_t_acc[...].astype(jnp.bfloat16)
        dr6_t_out[...] = dcur_t_acc[...].astype(jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            for src_r, dst_r in (
                (dwqgkv_t_acc, dwqgkv_t_out),
                (dwo_acc, dwo_out),
                (dwgu_t_acc, dwgu_t_out),
                (dwdn_acc, dwdn_out),
                (dgpa_t_acc, dgpa_t_out),
                (dgqt_acc, dgqt_out),
                (dgkt_acc, dgkt_out),
                (dgpf_t_acc, dgpf_t_out),
                (dqar_t_acc, dqar_t_out),
                (dgfin_t_acc, dgfin_t_out),
                (dssum_acc, dssum_out),
            ):
                cp = pltpu.make_async_copy(src_r, dst_r, dma_sem)
                cp.start()
                cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_bvt_s1_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((W, M_pad), jnp.bfloat16),
            jax.ShapeDtypeStruct((3, W, 4 * W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 2 * F), jnp.float32),
            jax.ShapeDtypeStruct((3, W, F), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((7, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, H, 128, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),                                # r0
            *[pl.BlockSpec((W, m_tile), lambda i: (0, i)) for _ in range(8)],           # r4_t, r6_t..r12_t
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),                                # d_enc
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((3, W, 4 * W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 2 * F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((7, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            pl.BlockSpec((W, m_tile), lambda i: (0, i)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(11)],
        ),
        scratch_shapes=(
            # 3-layer FP32 dW accums (26.81 MiB, zero duplicate output VMEM!)
            pltpu.VMEM((3, W, 4 * W), jnp.float32),
            pltpu.VMEM((3, W, W), jnp.float32),
            pltpu.VMEM((3, W, 2 * F), jnp.float32),
            pltpu.VMEM((3, W, F), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((7, W, 128), jnp.float32),
            pltpu.VMEM((W, 128), jnp.float32),
            pltpu.VMEM((3, H, 128, 128), jnp.float32),
            # Per-tile d_res + r0_t + rstd/logits caches (3.50 MiB at m_tile=512)
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr0_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr4_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr8_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dcur_t_acc
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r0_t_buf
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((8, m_tile), jnp.float32),                # cur_rstd_buf
            pltpu.VMEM((8, m_tile), jnp.float32),                # cur_log_buf
            # Shared m_tile working scratch (13.38 MiB at m_tile=512 -> 66.66 MiB total < 84 MiB!)
            pltpu.VMEM((W, m_tile), jnp.float32),                # xin_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dy_t_buf
            pltpu.VMEM((W, m_tile), jnp.float32),                # dln_t_buf
            pltpu.VMEM((W, 256), jnp.float32),                   # dxin_t_buf
            pltpu.VMEM((13, 8, m_tile), jnp.float32),            # meta_t_buf
            pltpu.VMEM((m_tile, big_w), jnp.bfloat16),           # big_a_buf (qgkv / gu)
            pltpu.VMEM((m_tile, big_w), jnp.bfloat16),           # big_b_buf (dqgkv / dgu)
            pltpu.VMEM((m_tile, F), jnp.bfloat16),               # mid_buf (act)
            pltpu.VMEM((m_tile, F), jnp.float32),                # dact_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dog_t_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # q_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # k_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # v_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # do_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # s_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # dv_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # pTf_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # pT_buf
            pltpu.VMEM((n_pairs_sb, 256, 128), jnp.float32),     # qu_buf
            pltpu.VMEM((n_pairs_sb, 256, 128), jnp.float32),     # ku_buf
            pltpu.VMEM((n_pairs_sb, 64, 128), jnp.float32),      # r_buf
            pltpu.VMEM((n_pairs_sb, 32, 128), jnp.float32),      # D_buf
            pltpu.SemaphoreType.DMA,
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        r0_pad, r4_t_pad, r6_t_pad, r7_t_pad, r8_t_pad, r9_t_pad, r10_t_pad, r11_t_pad, r12_t_pad,
        d_enc_pad, lse_345,
        wqgkv_t_1, wo_t_1, wgu_t_1, wdn_1, gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
    )


def _stage0_bwd_pallas(
    r0_pad, r1_t_pad, r2_t_pad, r3_t_pad, r4_t_pad, r5_t_pad,
    dr0_s1_t_pad, dr4_s1_t_pad, dr6_t_pad, lse_012,
    wqgkv_t_0, wo_t_0, wgu_t_0, wdn_0, gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    M_pad, W = r0_pad.shape
    n_sb = M_pad // 128
    n_tiles = n_sb // sb_per_tile
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    H_pad = lse_012.shape[2]
    big_w = max(2 * F, 4 * W)

    def _bwd_kernel(
        r0_r, r1_t_r, r2_t_r, r3_t_r, r4_t_r, r5_t_r,
        dr0_s1_t_r, dr4_s1_t_r, dr6_t_r, lse_r,
        wqgkv_t_r, wo_t_r, wgu_t_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, bht_r,
        dr0_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_t_out, dgqt_out, dgkt_out, dgpf_t_out, dqar_t_out, dssum_out,
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_t_acc, dgqt_acc, dgkt_acc, dgpf_t_acc, dqar_t_acc, dssum_acc,
        dr0_t_acc, dr4_t_acc, dcur_t_acc, r0_t_buf,
        rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
        big_a_buf, big_b_buf, mid_buf, dact_buf, ag_t_buf, dog_t_buf,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
        qu_buf, ku_buf, r_buf, D_buf, dma_sem,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((3, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((3, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((3, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((3, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((3, W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((6, W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((3, H, 128, 128), dtype=jnp.float32)
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_pairs_sb)

        qar_mat = qar_mat_r[...]  # [8, W] bf16
        _transpose_in_to_t(r0_r, r0_t_buf, W=W, sb_per_tile=sb_per_tile)

        # Precompute & cache rstd + all-6-sublayer MXU logits ONCE for r0 & r4!
        _cache_rstd_logits_tile(
            r0_t_buf, qar_mat, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_r, qar_mat, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # Initialize VMEM d_res directly from Stage 1 Bwd transposed boundary outputs (ZERO transposes!)
        dr0_t_acc[...] = dr0_s1_t_r[...].astype(jnp.float32)
        dr4_t_acc[...] = dr4_s1_t_r[...].astype(jnp.float32)
        dcur_t_acc[...] = dr6_t_r[...].astype(jnp.float32)

        # 1. Layer 2 (l_loc=2): L2f (q_slot=5) -> L2a (q_slot=4, skip=False) -> promote dr4_t_acc!
        _ffn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r, r5_t_r), (0, 1, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 2, 5, qar_mat,
            qar_t_r, gpf_t_r, wgu_t_r, wdn_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, mid_buf, dact_buf,
            W=W, F=F, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_buf, r4_t_r), (0, 1),
            ((dr0_t_acc, False), (dr4_t_acc, False)),
            dcur_t_acc, lse_r, 2, 4, qar_mat,
            qar_t_r, gpa_t_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        dcur_t_acc[...] = dr4_t_acc[...]

        # 2. Layer 1 (l_loc=1): L1f (q_slot=3) -> L1a (q_slot=2)
        _ffn_bwd_sublayer_tile(
            (r0_t_buf, r3_t_r), (0, None),
            ((dr0_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 1, 3, qar_mat,
            qar_t_r, gpf_t_r, wgu_t_r, wdn_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, mid_buf, dact_buf,
            W=W, F=F, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_buf, r2_t_r), (0, None),
            ((dr0_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, lse_r, 1, 2, qar_mat,
            qar_t_r, gpa_t_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # 3. Layer 0 (l_loc=0): L0f (q_slot=1) -> L0a (q_slot=0, M=1, skip=False)
        _ffn_bwd_sublayer_tile(
            (r0_t_buf, r1_t_r), (0, None),
            ((dr0_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 0, 1, qar_mat,
            qar_t_r, gpf_t_r, wgu_t_r, wdn_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, mid_buf, dact_buf,
            W=W, F=F, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_buf,), (0,),
            ((dr0_t_acc, False),),
            dcur_t_acc, lse_r, 0, 0, qar_mat,
            qar_t_r, gpa_t_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache, cur_rstd_buf, cur_log_buf,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_buf, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # Transpose dr0_t_acc -> dr0_out [m_tile, W] bf16 ONCE on exit!
        _transpose_t_to_out(dr0_t_acc, dr0_out, W=W, sb_per_tile=sb_per_tile, cast_bf16=True)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            for src_r, dst_r in (
                (dwqgkv_t_acc, dwqgkv_t_out),
                (dwo_acc, dwo_out),
                (dwgu_t_acc, dwgu_t_out),
                (dwdn_acc, dwdn_out),
                (dgpa_t_acc, dgpa_t_out),
                (dgqt_acc, dgqt_out),
                (dgkt_acc, dgkt_out),
                (dgpf_t_acc, dgpf_t_out),
                (dqar_t_acc, dqar_t_out),
                (dssum_acc, dssum_out),
            ):
                cp = pltpu.make_async_copy(src_r, dst_r, dma_sem)
                cp.start()
                cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_bvt_s0_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((M_pad, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((3, W, 4 * W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, W), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 2 * F), jnp.float32),
            jax.ShapeDtypeStruct((3, W, F), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((6, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((3, H, 128, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),                                # r0
            *[pl.BlockSpec((W, m_tile), lambda i: (0, i)) for _ in range(8)],           # r1_t..r5_t, dr0_s1_t, dr4_s1_t, dr6_t
            pl.BlockSpec((sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((3, W, 4 * W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 2 * F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((m_tile, W), lambda i: (i, 0)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(10)],
        ),
        scratch_shapes=(
            # 3-layer FP32 dW accums (26.44 MiB)
            pltpu.VMEM((3, W, 4 * W), jnp.float32),
            pltpu.VMEM((3, W, W), jnp.float32),
            pltpu.VMEM((3, W, 2 * F), jnp.float32),
            pltpu.VMEM((3, W, F), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((3, W, 128), jnp.float32),
            pltpu.VMEM((6, W, 128), jnp.float32),
            pltpu.VMEM((3, H, 128, 128), jnp.float32),
            # Per-tile d_res + r0_t + rstd/logits caches (2.72 MiB at m_tile=512)
            pltpu.VMEM((W, m_tile), jnp.float32),
            pltpu.VMEM((W, m_tile), jnp.float32),
            pltpu.VMEM((W, m_tile), jnp.float32),
            pltpu.VMEM((W, m_tile), jnp.bfloat16),
            pltpu.VMEM((2, 8, m_tile), jnp.float32),
            pltpu.VMEM((2, 8, m_tile), jnp.float32),
            pltpu.VMEM((8, m_tile), jnp.float32),
            pltpu.VMEM((8, m_tile), jnp.float32),
            # Shared m_tile working scratch (13.33 MiB at m_tile=512 -> 62.66 MiB total < 84 MiB!)
            pltpu.VMEM((W, m_tile), jnp.float32),                # xin_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dy_t_buf
            pltpu.VMEM((W, m_tile), jnp.float32),                # dln_t_buf
            pltpu.VMEM((W, 256), jnp.float32),                   # dxin_t_buf
            pltpu.VMEM((10, 8, m_tile), jnp.float32),            # meta_t_buf (M<=3)
            pltpu.VMEM((m_tile, big_w), jnp.bfloat16),           # big_a_buf
            pltpu.VMEM((m_tile, big_w), jnp.bfloat16),           # big_b_buf
            pltpu.VMEM((m_tile, F), jnp.bfloat16),               # mid_buf
            pltpu.VMEM((m_tile, F), jnp.float32),                # dact_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dog_t_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # q_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # k_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # v_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # do_mat
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # s_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # dv_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),     # pTf_buf
            pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),    # pT_buf
            pltpu.VMEM((n_pairs_sb, 256, 128), jnp.float32),     # qu_buf
            pltpu.VMEM((n_pairs_sb, 256, 128), jnp.float32),     # ku_buf
            pltpu.VMEM((n_pairs_sb, 64, 128), jnp.float32),      # r_buf
            pltpu.VMEM((n_pairs_sb, 32, 128), jnp.float32),      # D_buf
            pltpu.SemaphoreType.DMA,
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=True,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        r0_pad, r1_t_pad, r2_t_pad, r3_t_pad, r4_t_pad, r5_t_pad,
        dr0_s1_t_pad, dr4_s1_t_pad, dr6_t_pad, lse_012,
        wqgkv_t_0, wo_t_0, wgu_t_0, wdn_0, gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
    )


# ---------------------------------------------------------------------------
# Unified @jax.custom_vjp Wrapper (2x3L Fwd+Bwd, ZERO inter-stage XLA adds!)
# ---------------------------------------------------------------------------

def _pack_games_3_typed(x_b39w: jax.Array, align_sb: int) -> tuple[jax.Array, int, int]:
    """Pack `[B, 39, W]` -> `[n_sb, 128, W]` with typed zero padding (avoids i32->bf16 cast)."""
    B, S, W = x_b39w.shape
    assert S == 39
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    z = jnp.zeros((), dtype=x_b39w.dtype)
    if b_pad > B:
        x_b39w = jnp.pad(x_b39w, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=z)
    x_sb = jnp.pad(x_b39w.reshape(n_sb, 117, W), ((0, 0), (0, 11), (0, 0)), constant_values=z)
    return x_sb, n_sb, B


def make_backbone_vert_train_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build Wave-8 Rank 1 2x3L vertical training backbone operator (depth=6, Block-AttnRes)."""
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

    def _prep_stage_views(
        W: int, H: int,
        wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
        wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
    ):
        wq0_t = jnp.swapaxes(wqgkv_0.astype(jnp.bfloat16), 1, 2)
        wo0 = wo_0.astype(jnp.bfloat16)
        wo0_t = jnp.swapaxes(wo0, 1, 2)
        wg0_t = jnp.swapaxes(wgu_0.astype(jnp.bfloat16), 1, 2)
        wd0 = wdn_0.astype(jnp.bfloat16)
        gpa_0_t = jnp.broadcast_to(gpa_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gqt_0 = jnp.broadcast_to(gq_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gkt_0 = jnp.broadcast_to(gk_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gpf_0_t = jnp.broadcast_to(gpf_0.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        qar_0_bf = qar_0.astype(jnp.bfloat16)
        qar_0_t = jnp.broadcast_to(qar_0_bf[:, :, None], (6, W, 128))
        qar_mat_0 = jnp.pad(qar_0_bf, ((0, 2), (0, 0)), constant_values=jnp.bfloat16(0.0))
        bht_0 = _expand_b3_T(bg_0, H)

        wq1_t = jnp.swapaxes(wqgkv_1.astype(jnp.bfloat16), 1, 2)
        wo1 = wo_1.astype(jnp.bfloat16)
        wo1_t = jnp.swapaxes(wo1, 1, 2)
        wg1_t = jnp.swapaxes(wgu_1.astype(jnp.bfloat16), 1, 2)
        wd1 = wdn_1.astype(jnp.bfloat16)
        gpa_1_t = jnp.broadcast_to(gpa_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gqt_1 = jnp.broadcast_to(gq_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gkt_1 = jnp.broadcast_to(gk_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        gpf_1_t = jnp.broadcast_to(gpf_1.astype(jnp.bfloat16)[:, :, None], (3, W, 128))
        qar_1_bf = qar_1.astype(jnp.bfloat16)
        qar_1_t = jnp.broadcast_to(qar_1_bf[:, :, None], (7, W, 128))
        qar_mat_1 = jnp.pad(qar_1_bf, ((0, 1), (0, 0)), constant_values=jnp.bfloat16(0.0))
        gfin_t = jnp.broadcast_to(gfin.astype(jnp.bfloat16)[:, None], (W, 128))
        bht_1 = _expand_b3_T(bg_1, H)
        return (
            wq0_t, wo0, wo0_t, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, qar_0_t, qar_mat_0, bht_0,
            wq1_t, wo1, wo1_t, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, qar_1_t, qar_mat_1, gfin_t, bht_1,
        )

    @partial(jax.custom_vjp, nondiff_argnums=(22, 23, 24))
    def _vert_6l_op(
        r0_sb: jax.Array,     # [n_sb, 128, W] bf16 (n_sb EVEN; multiple of 4 unlocks m_tile=512!)
        wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
        wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
        H: int,
        F: int,
        eps: float,
    ) -> jax.Array:
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        r0_2d = r0_sb.reshape(n_sb * 128, W).astype(jnp.bfloat16)

        (
            wq0_t, wo0, _, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, _, qar_mat_0, bht_0,
            wq1_t, wo1, _, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, _, qar_mat_1, gfin_t, bht_1,
        ) = _prep_stage_views(
            W, H,
            wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
            wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
        )
        _, _, _, r4_t, _, r6_t, _ = _stage0_fwd_pallas(
            r0_2d, wq0_t, wo0, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, qar_mat_0, bht_0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        _, _, _, _, _, _, enc_2d, _ = _stage1_fwd_pallas(
            r0_2d, r4_t, r6_t, wq1_t, wo1, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, qar_mat_1, gfin_t, bht_1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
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
        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        r0_2d = r0_sb.reshape(n_sb * 128, W).astype(jnp.bfloat16)

        (
            wq0_t, wo0, wo0_t, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, qar_0_t, qar_mat_0, bht_0,
            wq1_t, wo1, wo1_t, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, qar_1_t, qar_mat_1, gfin_t, bht_1,
        ) = _prep_stage_views(
            W, H,
            wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
            wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
        )
        r1_t, r2_t, r3_t, r4_t, r5_t, r6_t, lse_012 = _stage0_fwd_pallas(
            r0_2d, wq0_t, wo0, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, qar_mat_0, bht_0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        r7_t, r8_t, r9_t, r10_t, r11_t, r12_t, enc_2d, lse_345 = _stage1_fwd_pallas(
            r0_2d, r4_t, r6_t, wq1_t, wo1, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, qar_mat_1, gfin_t, bht_1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        all_inputs = (
            r0_sb,
            wqgkv_0, wo_0, wgu_0, wdn_0, gpa_0, gq_0, gk_0, gpf_0, qar_0, bg_0,
            wqgkv_1, wo_1, wgu_1, wdn_1, gpa_1, gq_1, gk_1, gpf_1, qar_1, gfin, bg_1,
        )
        dt_carriers = tuple(jnp.empty((0,), dtype=a.dtype) for a in all_inputs)
        res = (
            r0_2d, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t,
            r7_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            lse_012, lse_345,
            wq0_t, wo0_t, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, qar_0_t, qar_mat_0, bht_0,
            wq1_t, wo1_t, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, qar_1_t, qar_mat_1, gfin_t, bht_1,
            dt_carriers,
        )
        return enc_2d.reshape(n_sb, 128, W), res

    def _bwd(H, F, eps, res, d_enc_sb):
        (
            r0_2d, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t,
            r7_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            lse_012, lse_345,
            wq0_t, wo0_t, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, qar_0_t, qar_mat_0, bht_0,
            wq1_t, wo1_t, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, qar_1_t, qar_mat_1, gfin_t, bht_1,
            dt_carriers,
        ) = res
        n_sb, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        d_enc_2d = d_enc_sb.reshape(n_sb * 128, W).astype(jnp.bfloat16)

        (
            dr0_s1_t, dr4_s1_t, dr6_t,
            dwqgkv_t_1, dwo_1, dwgu_t_1, dwdn_1,
            dgpa_1_t, dgqt_1, dgkt_1, dgpf_1_t, dqar_1_t, dgfin_t, dssum_1,
        ) = _stage1_bwd_pallas(
            r0_2d, r4_t, r6_t, r7_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            d_enc_2d, lse_345,
            wq1_t, wo1_t, wg1_t, wd1, gpa_1_t, gqt_1, gkt_1, gpf_1_t, qar_1_t, qar_mat_1, gfin_t, bht_1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )

        (
            dr0_2d,
            dwqgkv_t_0, dwo_0, dwgu_t_0, dwdn_0,
            dgpa_0_t, dgqt_0, dgkt_0, dgpf_0_t, dqar_0_t, dssum_0,
        ) = _stage0_bwd_pallas(
            r0_2d, r1_t, r2_t, r3_t, r4_t, r5_t,
            dr0_s1_t, dr4_s1_t, dr6_t, lse_012,
            wq0_t, wo0_t, wg0_t, wd0, gpa_0_t, gqt_0, gkt_0, gpf_0_t, qar_0_t, qar_mat_0, bht_0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )

        raw_grads = (
            dr0_2d.reshape(n_sb, 128, W),
            jnp.swapaxes(dwqgkv_t_0, 1, 2), dwo_0, jnp.swapaxes(dwgu_t_0, 1, 2), dwdn_0,
            jnp.sum(dgpa_0_t, axis=2), jnp.sum(dgqt_0, axis=2), jnp.sum(dgkt_0, axis=2),
            jnp.sum(dgpf_0_t, axis=2), jnp.sum(dqar_0_t, axis=2), _fold_db3_T(dssum_0, H),
            jnp.swapaxes(dwqgkv_t_1, 1, 2), dwo_1, jnp.swapaxes(dwgu_t_1, 1, 2), dwdn_1,
            jnp.sum(dgpa_1_t, axis=2), jnp.sum(dgqt_1, axis=2), jnp.sum(dgkt_1, axis=2),
            jnp.sum(dgpf_1_t, axis=2), jnp.sum(dqar_1_t, axis=2), jnp.sum(dgfin_t, axis=1),
            _fold_db3_T(dssum_1, H),
        )
        return tuple(g.astype(dt.dtype) for g, dt in zip(raw_grads, dt_carriers))

    _vert_6l_op.defvjp(_fwd, _bwd)

    def _run_prestacked(
        stacked_w: StackedBackboneStage01Weights,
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
        align_sb = 4 if B >= 12 else 2
        r0_sb, n_sb, _ = _pack_games_3_typed(res_0, align_sb=align_sb)
        enc_sb = _vert_6l_op(
            r0_sb,
            stacked_w.wqgkv_0, stacked_w.wo_0, stacked_w.wgu_0, stacked_w.wdn_0,
            stacked_w.gpa_0, stacked_w.gq_0, stacked_w.gk_0, stacked_w.gpf_0,
            stacked_w.qar_0, stacked_w.bg_0,
            stacked_w.wqgkv_1, stacked_w.wo_1, stacked_w.wgu_1, stacked_w.wdn_1,
            stacked_w.gpa_1, stacked_w.gq_1, stacked_w.gk_1, stacked_w.gpf_1,
            stacked_w.qar_1, stacked_w.gfin, stacked_w.bg_1,
            H, F, eps,
        )
        return unpack_games_3_3d(enc_sb, n_sb, B)

    def _backbone_vert_fn(
        params: dict[str, jax.Array] | StackedBackboneStage01Weights,
        cfg: V72ModelConfig,
        res_0: jax.Array,
    ) -> jax.Array:
        if isinstance(params, StackedBackboneStage01Weights):
            return _run_prestacked(params, cfg, res_0)
        pre = params.get("_stacked_backbone_w") if isinstance(params, dict) else None
        if isinstance(pre, StackedBackboneStage01Weights):
            return _run_prestacked(pre, cfg, res_0)
        return _run_prestacked(stack_backbone_weights_stage01(params), cfg, res_0)

    _backbone_vert_fn.prestacked = _run_prestacked  # type: ignore[attr-defined]
    _backbone_vert_fn.stack_weights = stack_backbone_weights_stage01  # type: ignore[attr-defined]
    _backbone_vert_fn.unstack_dweights = unstack_backbone_dweights_stage01  # type: ignore[attr-defined]
    return _backbone_vert_fn


_CACHED_BVT_OPS: dict[tuple[bytes, bool, bool | None], Any] = {}


def _get_cached_bvt_op(
    edge_type_39: np.ndarray | None,
    *,
    interpret: bool,
    lp_scheduler: bool | None,
):
    et = build_edge_type_39x39() if edge_type_39 is None else np.asarray(edge_type_39, dtype=np.int32)
    key = (et.tobytes(), bool(interpret), lp_scheduler)
    op = _CACHED_BVT_OPS.get(key)
    if op is None:
        op = make_backbone_vert_train_op(et, interpret=interpret, lp_scheduler=lp_scheduler)
        _CACHED_BVT_OPS[key] = op
    return op


def backbone_vert_train_prestacked(
    stacked_w: StackedBackboneStage01Weights,
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Pre-stacked 2x3L training backbone entrypoint (hoist stack/unstack ONCE outside `lax.scan`!)."""
    if op is not None:
        return op.prestacked(stacked_w, cfg, res_0)
    return _get_cached_bvt_op(edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler).prestacked(
        stacked_w, cfg, res_0
    )


def backbone_vert_train(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Drop-in 2x3L training backbone entrypoint accepting a flat model `params` dict."""
    if op is not None:
        return op(params, cfg, res_0)
    return _get_cached_bvt_op(edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler)(params, cfg, res_0)


__all__ = [
    "StackedBackboneStage01Weights",
    "stack_backbone_weights_stage01",
    "unstack_backbone_dweights_stage01",
    "make_backbone_vert_train_op",
    "backbone_vert_train_prestacked",
    "backbone_vert_train",
]
