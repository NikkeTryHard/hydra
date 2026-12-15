"""Wave-8.5C SOL: Hybrid 512->256 Pipelined No-3D 2x3L Training Backbone for TPU v6e-1.

Upgrades Wave-8.5B with Hit #5 micro-architecture wins + zero-copy `r0_sb -> enc_sb`:
1. Balanced 3-deep tree `_sum8` (cuts serial 7-deep VPU add chain to depth 3 across all
   AttnRes/RMSNorm/QK-Norm Fwd & Bwd reductions).
2. Pass 3 `(64, 128)` chunking whenever `M <= 3` in `_ar_rmsnorm_bwd_accum_tile` (all of
   `s0_bwd` and L3 of `s1_bwd`, keeping `(32, 128)` for `M == 4` so VREGs stay `<= 24`).
3. Single-transpose `r0_t`: `s0_fwd` emits `r0_t (n_tiles_fwd, n_sub, W, 256)` ONCE alongside
   `r1_t..r6_t`, eliminating all 3 redundant `_transpose_in_to_t(r0)` passes in `s1_fwd`,
   `s1_bwd`, and `s0_bwd` (and removing `r0_t_buf` VMEM scratch from both Bwd kernels).
4. Overlapped HBM `dW` flush DMAs: `_stage1_bwd_pallas` (11 DMAs) and `_stage0_bwd_pallas`
   (10 DMAs) issue all `make_async_copy(...).start()` calls before awaiting `.wait()` across
   independent DMA semaphores (`pltpu.SemaphoreType.DMA((N,))`).
5. Zero-copy `r0_sb -> enc_sb` (`[n_sb, 128, W] -> [n_sb, 128, W]`) entrypoints
   (`op.prestacked_sb`, `backbone_vert_train_prestacked_sb`) eliminating `_pack_games_3_typed`
   / `unpack_games_3_3d` copies when paired with `stem_pack_3g_vmem`.
6. Retains all Wave-8.5B wins: Hybrid `m_tile_fwd=512` -> zero-copy `m_tile_bwd=256`, 2-slot
   head-pair software pipelining, native `jax.nn.sigmoid` in BWD, zero 3D reshapes, Pure-NT
   zero-loop hoisted weights (`fuse_transposed_lhs=False`, `0` `scf.for`, `0` `late_unroll`).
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
# Edge-Table Cache & Exact-VJP Graph Bias Expand / Fold Helpers
# ---------------------------------------------------------------------------

_EDGE_TABLE_CACHE: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}


def _get_edge_tables_np(edge_type_39: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return cached `(mask_128_np, e128_oh_np)` (float32 numpy arrays; safe inside any jax.jit)."""
    et = build_edge_type_39x39() if edge_type_39 is None else np.asarray(edge_type_39, dtype=np.int32)
    key = et.tobytes()
    cached = _EDGE_TABLE_CACHE.get(key)
    if cached is None:
        _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(et)
        cached = (mask_128_np.astype(np.float32), e128_oh_np.astype(np.float32))
        _EDGE_TABLE_CACHE[key] = cached
    return cached


def _fold_bht_grad_f32(g_bht: jax.Array, e128_oh_f32: jax.Array) -> jax.Array:
    """Fold natural-log `dssum [3, H, 128_k, 128_q]` -> `d_b_graph [3, H, 16]` f32."""
    H = g_bht.shape[1]
    g_b128 = jnp.swapaxes(g_bht, 2, 3)
    return lax.dot_general(
        g_b128.reshape(3 * H, 128 * 128),
        e128_oh_f32,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).reshape(3, H, 16)


@jax.custom_vjp
def _expand_b3_T_f32(bg3: jax.Array, e128_oh_f32: jax.Array, mask_128_f32: jax.Array) -> jax.Array:
    """Expand `bg3 [3, H, 16]` -> `bht [3, H, 128_key, 128_query]` f32 (`* LOG2E + mask`).

    Uses natural-log `dssum` as its cotangent (matching `_vert_6l_op`'s `_bwd` output directly)
    so neither `_bwd` nor `unstack_backbone_dweights_stage01` pays a redundant `* _LN2` / `* _LOG2E`
    round-trip, keeping flat and hoisted `b_graph` gradients bit-for-bit identical (`0.0` diff).
    """
    H = bg3.shape[1]
    b_128 = (
        lax.dot_general(
            bg3.reshape(3 * H, 16).astype(jnp.float32),
            e128_oh_f32,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(3, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    return jnp.swapaxes(b_128, 2, 3)


def _expand_b3_T_f32_fwd(bg3: jax.Array, e128_oh_f32: jax.Array, mask_128_f32: jax.Array):
    return _expand_b3_T_f32(bg3, e128_oh_f32, mask_128_f32), (e128_oh_f32, jnp.empty((0,), dtype=bg3.dtype))


def _expand_b3_T_f32_bwd(res, g_bht: jax.Array):
    e128_oh_f32, dt_bg = res
    g_bg = _fold_bht_grad_f32(g_bht, e128_oh_f32).astype(dt_bg.dtype)
    return (g_bg, None, None)


_expand_b3_T_f32.defvjp(_expand_b3_T_f32_fwd, _expand_b3_T_f32_bwd)


# ---------------------------------------------------------------------------
# Hoisted Pre-Stacked & Pre-Laid-Out Stage 0/1 Weight PyTree (ALL FP32 Leaves!)
# ---------------------------------------------------------------------------

class StackedBackboneStage01Weights(NamedTuple):
    """Pre-stacked + pre-laid-out 2x3L backbone weights (hoisted ONCE outside 16-step lax.scan!).

    All leaves remain in master FP32 so `trainer.py`'s `jax.tree.map(lambda a, g: a + g * scale, ...)`
    accumulates every gradient in full FP32 with ZERO per-microstep weight transposes, gamma/qar
    broadcasts/reductions, or graph-bias expand/fold matmuls.
    """

    # Stage 0 (L0..L2)
    wqgkv_0: jax.Array     # [3, 4W, W] (Fwd + Bwd remat; grad lives in wqgkv_t_0)
    wqgkv_t_0: jax.Array   # [3, W, 4W] (Bwd dln_a_t; carries full dW_qgkv^T grad)
    wo_0: jax.Array        # [3, W, W]  (Fwd; carries full dW_o grad)
    wo_t_0: jax.Array      # [3, W, W]  (Bwd dog_t; zero grad)
    wgu_0: jax.Array       # [3, 2F, W] (Fwd + Bwd remat; grad lives in wgu_t_0)
    wgu_t_0: jax.Array     # [3, W, 2F] (Bwd dln_f_t; carries full dW_gu^T grad)
    wdn_0: jax.Array       # [3, W, F]  (Fwd; carries full dW_dn grad)
    wdn_t_0: jax.Array     # [3, F, W]  (Bwd dact_t; zero grad)
    gpa_t_0: jax.Array     # [3, W, 128]
    gqt_0: jax.Array       # [3, W, 128]
    gkt_0: jax.Array       # [3, W, 128]
    gpf_t_0: jax.Array     # [3, W, 128]
    qar_t_0: jax.Array     # [6, W, 128]
    qar_mat_0: jax.Array   # [8, W]
    bht_0: jax.Array       # [3, H, 128_key, 128_query]
    # Stage 1 (L3..L5 + final_norm)
    wqgkv_1: jax.Array     # [3, 4W, W]
    wqgkv_t_1: jax.Array   # [3, W, 4W]
    wo_1: jax.Array        # [3, W, W]
    wo_t_1: jax.Array      # [3, W, W]
    wgu_1: jax.Array       # [3, 2F, W]
    wgu_t_1: jax.Array     # [3, W, 2F]
    wdn_1: jax.Array       # [3, W, F]
    wdn_t_1: jax.Array     # [3, F, W]
    gpa_t_1: jax.Array     # [3, W, 128]
    gqt_1: jax.Array       # [3, W, 128]
    gkt_1: jax.Array       # [3, W, 128]
    gpf_t_1: jax.Array     # [3, W, 128]
    qar_t_1: jax.Array     # [7, W, 128]
    qar_mat_1: jax.Array   # [8, W]
    gfin_t: jax.Array      # [W, 128]
    bht_1: jax.Array       # [3, H, 128_key, 128_query]


def stack_backbone_weights_stage01(
    blocks_weights: dict[str, jax.Array],
    edge_type_39: np.ndarray | None = None,
) -> StackedBackboneStage01Weights:
    """Stack AND pre-transpose/broadcast/expand flat 6L params ONCE outside `lax.scan`."""
    mask_128_np, e128_oh_np = _get_edge_tables_np(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    def _stk(prefix: str, ls: tuple[int, ...]) -> jax.Array:
        return jnp.stack([blocks_weights[f"layers.{l}.{prefix}"] for l in ls], axis=0)

    def _b128(x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(x[..., None], (*x.shape, 128))

    wq0 = _stk("w_qgkv", (0, 1, 2))
    wo0 = _stk("w_o", (0, 1, 2))
    wg0 = _stk("w_gate_up", (0, 1, 2))
    wd0 = _stk("w_down", (0, 1, 2))
    qar0 = jnp.stack([blocks_weights[f"attnres.q.{s}"] for s in range(6)], axis=0)
    bg0 = _stk("b_graph", (0, 1, 2))

    wq1 = _stk("w_qgkv", (3, 4, 5))
    wo1 = _stk("w_o", (3, 4, 5))
    wg1 = _stk("w_gate_up", (3, 4, 5))
    wd1 = _stk("w_down", (3, 4, 5))
    qar1 = jnp.stack([blocks_weights[f"attnres.q.{s}"] for s in range(6, 13)], axis=0)
    gfin = blocks_weights["final_norm.gamma"]
    bg1 = _stk("b_graph", (3, 4, 5))

    return StackedBackboneStage01Weights(
        wqgkv_0=wq0,
        wqgkv_t_0=jnp.swapaxes(wq0, 1, 2),
        wo_0=wo0,
        wo_t_0=jnp.swapaxes(wo0, 1, 2),
        wgu_0=wg0,
        wgu_t_0=jnp.swapaxes(wg0, 1, 2),
        wdn_0=wd0,
        wdn_t_0=jnp.swapaxes(wd0, 1, 2),
        gpa_t_0=_b128(_stk("gamma_pre_attn", (0, 1, 2))),
        gqt_0=_b128(_stk("gamma_q", (0, 1, 2))),
        gkt_0=_b128(_stk("gamma_k", (0, 1, 2))),
        gpf_t_0=_b128(_stk("gamma_pre_ffn", (0, 1, 2))),
        qar_t_0=_b128(qar0),
        qar_mat_0=jnp.pad(qar0, ((0, 2), (0, 0)), constant_values=jnp.zeros((), dtype=qar0.dtype)),
        bht_0=_expand_b3_T_f32(bg0, e128_oh_f32, mask_128_f32),
        wqgkv_1=wq1,
        wqgkv_t_1=jnp.swapaxes(wq1, 1, 2),
        wo_1=wo1,
        wo_t_1=jnp.swapaxes(wo1, 1, 2),
        wgu_1=wg1,
        wgu_t_1=jnp.swapaxes(wg1, 1, 2),
        wdn_1=wd1,
        wdn_t_1=jnp.swapaxes(wd1, 1, 2),
        gpa_t_1=_b128(_stk("gamma_pre_attn", (3, 4, 5))),
        gqt_1=_b128(_stk("gamma_q", (3, 4, 5))),
        gkt_1=_b128(_stk("gamma_k", (3, 4, 5))),
        gpf_t_1=_b128(_stk("gamma_pre_ffn", (3, 4, 5))),
        qar_t_1=_b128(qar1),
        qar_mat_1=jnp.pad(qar1, ((0, 1), (0, 0)), constant_values=jnp.zeros((), dtype=qar1.dtype)),
        gfin_t=_b128(gfin),
        bht_1=_expand_b3_T_f32(bg1, e128_oh_f32, mask_128_f32),
    )


def unstack_backbone_dweights_stage01(
    dw_stacked: StackedBackboneStage01Weights,
    edge_type_39: np.ndarray | None = None,
) -> dict[str, jax.Array]:
    """Unstack + transpose/reduce/fold `StackedBackboneStage01Weights` grads ONCE after `lax.scan`."""
    _, e128_oh_np = _get_edge_tables_np(edge_type_39)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    dbg_0 = _fold_bht_grad_f32(dw_stacked.bht_0, e128_oh_f32)
    dbg_1 = _fold_bht_grad_f32(dw_stacked.bht_1, e128_oh_f32)

    out: dict[str, jax.Array] = {}
    for l_loc in range(3):
        out[f"layers.{l_loc}.w_qgkv"] = dw_stacked.wqgkv_0[l_loc] + jnp.swapaxes(dw_stacked.wqgkv_t_0[l_loc], 0, 1)
        out[f"layers.{l_loc}.w_o"] = dw_stacked.wo_0[l_loc] + jnp.swapaxes(dw_stacked.wo_t_0[l_loc], 0, 1)
        out[f"layers.{l_loc}.w_gate_up"] = dw_stacked.wgu_0[l_loc] + jnp.swapaxes(dw_stacked.wgu_t_0[l_loc], 0, 1)
        out[f"layers.{l_loc}.w_down"] = dw_stacked.wdn_0[l_loc] + jnp.swapaxes(dw_stacked.wdn_t_0[l_loc], 0, 1)
        out[f"layers.{l_loc}.gamma_pre_attn"] = jnp.sum(dw_stacked.gpa_t_0[l_loc], axis=-1)
        out[f"layers.{l_loc}.gamma_q"] = jnp.sum(dw_stacked.gqt_0[l_loc], axis=-1)
        out[f"layers.{l_loc}.gamma_k"] = jnp.sum(dw_stacked.gkt_0[l_loc], axis=-1)
        out[f"layers.{l_loc}.gamma_pre_ffn"] = jnp.sum(dw_stacked.gpf_t_0[l_loc], axis=-1)
        out[f"layers.{l_loc}.b_graph"] = dbg_0[l_loc]

        l_hi = l_loc + 3
        out[f"layers.{l_hi}.w_qgkv"] = dw_stacked.wqgkv_1[l_loc] + jnp.swapaxes(dw_stacked.wqgkv_t_1[l_loc], 0, 1)
        out[f"layers.{l_hi}.w_o"] = dw_stacked.wo_1[l_loc] + jnp.swapaxes(dw_stacked.wo_t_1[l_loc], 0, 1)
        out[f"layers.{l_hi}.w_gate_up"] = dw_stacked.wgu_1[l_loc] + jnp.swapaxes(dw_stacked.wgu_t_1[l_loc], 0, 1)
        out[f"layers.{l_hi}.w_down"] = dw_stacked.wdn_1[l_loc] + jnp.swapaxes(dw_stacked.wdn_t_1[l_loc], 0, 1)
        out[f"layers.{l_hi}.gamma_pre_attn"] = jnp.sum(dw_stacked.gpa_t_1[l_loc], axis=-1)
        out[f"layers.{l_hi}.gamma_q"] = jnp.sum(dw_stacked.gqt_1[l_loc], axis=-1)
        out[f"layers.{l_hi}.gamma_k"] = jnp.sum(dw_stacked.gkt_1[l_loc], axis=-1)
        out[f"layers.{l_hi}.gamma_pre_ffn"] = jnp.sum(dw_stacked.gpf_t_1[l_loc], axis=-1)
        out[f"layers.{l_hi}.b_graph"] = dbg_1[l_loc]

    for s in range(6):
        out[f"attnres.q.{s}"] = jnp.sum(dw_stacked.qar_t_0[s], axis=-1) + dw_stacked.qar_mat_0[s]
    for s in range(7):
        out[f"attnres.q.{s + 6}"] = jnp.sum(dw_stacked.qar_t_1[s], axis=-1) + dw_stacked.qar_mat_1[s]
    out["final_norm.gamma"] = jnp.sum(dw_stacked.gfin_t, axis=-1)
    return out


# ---------------------------------------------------------------------------
# Pure-NT Zero-Loop VREG-Safe Intra-Kernel Helpers (ZERO lax.fori_loop!)
# ---------------------------------------------------------------------------

def _sum8(v64: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 3-deep tree sum `(64, 128) -> (8, 128)` with ZERO 3D reshapes."""
    return (
        (v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])
    ) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots: int) -> None:
    """Pre-zero static off-diagonal blocks of `[n_slots, 256, 256]` BF16 attention matrices ONCE."""
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    for pi in range(n_slots):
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


def _transpose_in_to_t_and_sub256(src_mw, dst_wm, dst_sub_w256, *, W: int, n_sub: int) -> None:
    """Transpose `[m_tile, W]` bf16 -> `[W, m_tile]` AND emit `[n_sub, W, 256]` ONCE at Stage 0 entry."""
    for pi in range(n_sub):
        s_base = pi * 256
        for sb_off in (0, 128):
            s0 = s_base + sb_off
            for c in range(0, W, 128):
                t128 = jnp.swapaxes(src_mw[s0 : s0 + 128, c : c + 128], 0, 1)
                dst_wm[c : c + 128, s0 : s0 + 128] = t128
                dst_sub_w256[pi, c : c + 128, sb_off : sb_off + 128] = t128


def _transpose_t_to_out(src_wm, dst_mw, *, W: int, sb_per_tile: int, cast_bf16: bool = False) -> None:
    """Transpose `[W, m_tile]` -> `[m_tile, W]` bf16 ONCE at tile exit (Python-unrolled)."""
    for sb in range(sb_per_tile):
        s0 = sb * 128
        for c in range(0, W, 128):
            blk = src_wm[c : c + 128, s0 : s0 + 128]
            if cast_bf16:
                blk = blk.astype(jnp.bfloat16)
            dst_mw[s0 : s0 + 128, c : c + 128] = jnp.swapaxes(blk, 0, 1)


def _copy_t_tile(src_wm, dst_wm, *, W: int, sb_per_tile: int, cast_dtype=None) -> None:
    """VREG-safe (64, 128) tiled VMEM copy/cast of `[W, m_tile]` (peak <= 8 VREGs, zero spills!)."""
    for sb in range(sb_per_tile):
        s0 = sb * 128
        for c0 in range(0, W, 64):
            v = src_wm[c0 : c0 + 64, s0 : s0 + 128]
            if cast_dtype is not None:
                v = v.astype(cast_dtype)
            dst_wm[c0 : c0 + 64, s0 : s0 + 128] = v


def _store_t_to_sub256(src_wm, dst_sub_w256, *, W: int, n_sub: int) -> None:
    """VREG-safe (64, 128) tiled store `[W, n_sub*256]` -> `[n_sub, W, 256]` (zero-copy BWD layout!)."""
    for pi in range(n_sub):
        s_base = pi * 256
        for sb_off in (0, 128):
            s_src = s_base + sb_off
            for c0 in range(0, W, 64):
                dst_sub_w256[pi, c0 : c0 + 64, sb_off : sb_off + 128] = src_wm[c0 : c0 + 64, s_src : s_src + 128]


def _load_sub256_to_t(src_sub_w256, dst_wm, *, W: int, n_sub: int) -> None:
    """VREG-safe (64, 128) tiled load `[n_sub, W, 256]` -> `[W, n_sub*256]`."""
    for pi in range(n_sub):
        s_base = pi * 256
        for sb_off in (0, 128):
            s_dst = s_base + sb_off
            for c0 in range(0, W, 64):
                dst_wm[c0 : c0 + 64, s_dst : s_dst + 128] = src_sub_w256[pi, c0 : c0 + 64, sb_off : sb_off + 128]


def _cache_rstd_logits_tile(
    r_t_ref,           # VMEM [W, m_tile] bf16
    qar_mat_r,         # VMEM [8, W] bf16 (indexed inline!)
    rstd_cache,        # VMEM [n_c, 8, m_tile] f32
    logits_cache,      # VMEM [n_c, 8, m_tile] f32
    cache_slot: int,
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
) -> None:
    """Precompute Zero-XLU rstd + single full-N [8, W] @ [W, m_tile] MXU logits ONCE for r0/r4/r8."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_per_tile):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = r_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        sq1 = jnp.sum(acc8, axis=0, keepdims=True)
        rstd_cache[cache_slot, :, s0 : s0 + 128] = jnp.broadcast_to(lax.rsqrt(sq1 * inv_w + eps), (8, 128))
    dots = lax.dot_general(
        qar_mat_r[...], r_t_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )  # [8, m_tile] f32 (4 VREGs)
    logits_cache[cache_slot, :, :] = dots * rstd_cache[cache_slot, :, :]


def _ar_rmsnorm_fwd_tile(
    src_refs: tuple,        # M VMEM [W, m_tile] bf16 refs
    cache_ids: tuple,       # M entries: int cache slot for r0/r4/r8, or None for cur
    q_slot: int,
    qar_t_r,                # VMEM [n_q, W, 128] bf16
    g_t_ref,                # VMEM [3, W, 128] or [W, 128] bf16
    g_layer: int | None,
    logits_cache,
    xin_t_128,              # VMEM [W, 128] f32
    out_t_buf,              # VMEM [W, m_tile] bf16
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
) -> None:
    """Zero-XLU No-3D Transposed Block-AttnRes + RMSNorm Fwd on FULL m_tile with fused VPU cur dot!"""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    for sb in range(sb_per_tile):
        s0 = sb * 128
        if M == 1:
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                xin_t_128[c0 : c0 + 64, :] = xh
                acc8 = acc8 + _sum8(xh * xh)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
        else:
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    # Fused VPU rstd(cur) + dot(q_sub, cur): 0 MXU pushes, 0 extra VMEM reads!
                    sq_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    dot_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 64):
                        xh = src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                        qh = qar_t_r[q_slot, c0 : c0 + 64, :].astype(jnp.float32)
                        sq_acc8 = sq_acc8 + _sum8(xh * xh)
                        dot_acc8 = dot_acc8 + _sum8(xh * qh)
                    cur_rstd1 = lax.rsqrt(jnp.sum(sq_acc8, axis=0, keepdims=True) * inv_w + eps)
                    lk = jnp.sum(dot_acc8, axis=0, keepdims=True) * cur_rstd1
                else:
                    lk = logits_cache[cid, :, s0 : s0 + 128][q_slot : q_slot + 1, :]
                logits.append(lk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas1 = [exps[k] * inv_s for k in range(M)]

            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[0]
                for k in range(1, M):
                    xm = xm + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[k]
                xin_t_128[c0 : c0 + 64, :] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)

        for c0 in range(0, W, 64):
            xm = xin_t_128[c0 : c0 + 64, :]
            if g_layer is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa1 * gh).astype(jnp.bfloat16)


def _attn_paired_fwd(
    qgkv_t_buf,     # VMEM [big_w, m_tile] bf16 (first 4W rows, ALREADY [feat, tok] -> 0 swapaxes!)
    gqt_r,          # VMEM [3, W, 128] bf16
    gkt_r,          # VMEM [3, W, 128] bf16
    bht_r,          # VMEM [3, H, 128, 128] f32
    l_loc: int,
    ag_t_buf,       # VMEM [W, m_tile] bf16 (direct transposed write, 0 swapaxes!)
    lse_out,        # out [n_pairs_sb, 2, 3, H_pad, 128] f32
    q_mat, k_mat, v_mat, s_buf, pT_buf,  # VMEM [2 * n_pairs_sb, 256, 256] (2-slot pipelined!)
    *,
    W: int,
    H: int,
    H_pad: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """2-Slot Double-Buffered Software-Pipelined Dual-MXU Paired Attention Fwd (ZERO swapaxes!)."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]
    lse_list = [jnp.zeros((H_pad, 128), dtype=jnp.float32) for _ in range(2 * n_pairs_sb)]

    def _qk_prep(p: int, buf_slot: int) -> None:
        c0 = p * 128
        # Load gq0/gq1 only across Q-norm loop (never hold 32 VREGs live!)
        gq0 = gqt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gq1 = gqt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                q0 = qgkv_t_buf[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq0 = lax.rsqrt(jnp.sum(_sum8(q0 * q0), axis=0, keepdims=True) * inv64 + eps)
                q_mat[idx, sb_off : sb_off + 64, sb_off : sb_off + 128] = (q0 * rq0 * gq0).astype(jnp.bfloat16)
                q1 = qgkv_t_buf[c0 + 64 : c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                rq1 = lax.rsqrt(jnp.sum(_sum8(q1 * q1), axis=0, keepdims=True) * inv64 + eps)
                q_mat[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (q1 * rq1 * gq1).astype(jnp.bfloat16)

        gk0 = gkt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gk1 = gkt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                k0 = qgkv_t_buf[2 * W + c0 : 2 * W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rk0 = lax.rsqrt(jnp.sum(_sum8(k0 * k0), axis=0, keepdims=True) * inv64 + eps)
                k_mat[idx, sb_off : sb_off + 64, 0:128] = (k0 * rk0 * gk0).astype(jnp.bfloat16)
                k1 = qgkv_t_buf[2 * W + c0 + 64 : 2 * W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                rk1 = lax.rsqrt(jnp.sum(_sum8(k1 * k1), axis=0, keepdims=True) * inv64 + eps)
                k_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = (k1 * rk1 * gk1).astype(jnp.bfloat16)

    def _qkt(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                k_mat[idx, :, :], q_mat[idx, :, :], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _soft_v(p: int, buf_slot: int) -> None:
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            sb_a = 2 * pi
            sb_b = sb_a + 1
            for sb_off, h_off, h_idx, sb_idx in (
                (0, 0, h0, sb_a),
                (0, 128, h1, sb_a),
                (128, 0, h0, sb_b),
                (128, 128, h1, sb_b),
            ):
                st = s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
                mx = jnp.max(st, axis=0, keepdims=True)
                e = jnp.exp2(st - mx)
                sm = jnp.sum(e, axis=0, keepdims=True)
                lse_val = mx + jnp.log2(sm)  # [1, 128] f32
                lse_list[sb_idx] = jnp.where(h_rows == h_idx, lse_val, lse_list[sb_idx])
                pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = (e * lax.reciprocal(sm)).astype(jnp.bfloat16)

            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                v_mat[idx, sb_off : sb_off + 64, 0:128] = qgkv_t_buf[
                    3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
                ]
                v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = qgkv_t_buf[
                    3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
                ]

    def _pv(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                v_mat[idx, :, :], pT_buf[idx, :, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _gate(p: int, buf_slot: int) -> None:
        c0 = p * 128
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                o0 = s_buf[idx, sb_off : sb_off + 64, sb_off : sb_off + 128]
                g0 = qgkv_t_buf[W + c0 : W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                ag_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] = (o0 * jax.nn.sigmoid(g0)).astype(jnp.bfloat16)
                o1 = s_buf[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                g1 = qgkv_t_buf[W + c0 + 64 : W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                ag_t_buf[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = (o1 * jax.nn.sigmoid(g1)).astype(jnp.bfloat16)

    if n_pairs == 3:
        # Exact zero-hazard 2-slot double-buffered head-pair software pipeline!
        _qk_prep(0, 0)
        _qkt(0)
        _qk_prep(1, 1)
        _qkt(1)
        _soft_v(0, 0)
        _qk_prep(2, 0)
        _pv(0)
        _soft_v(1, 1)
        _pv(1)
        _gate(0, 0)
        _qkt(0)
        _gate(1, 1)
        _soft_v(2, 0)
        _pv(0)
        _gate(2, 0)
    else:
        for p in range(n_pairs):
            _qk_prep(p, 0)
            _qkt(0)
            _soft_v(p, 0)
            _pv(0)
            _gate(p, 0)

    for pi in range(n_pairs_sb):
        lse_out[pi, 0, l_loc, :, :] = lse_list[2 * pi]
        lse_out[pi, 1, l_loc, :, :] = lse_list[2 * pi + 1]


def _swiglu_fwd_tile(gu_t_buf, act_t_buf, *, F: int, sb_per_tile: int) -> None:
    """VREG-safe (64, 128) Python-unrolled SwiGLU Fwd directly on `[2F, m_tile] -> [F, m_tile]`."""
    for sb in range(sb_per_tile):
        s0 = sb * 128
        for f0 in range(0, F, 64):
            g_v = gu_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            u_v = gu_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)


def _ar_rmsnorm_recomp_tile(
    src_refs: tuple,         # M VMEM [W, m_tile] bf16 refs
    cache_ids: tuple,        # M entries: int cache slot or None
    q_slot: int,
    qar_t_r,                 # VMEM [n_q, W, 128] bf16
    g_t_ref,                 # VMEM [3, W, 128] or [W, 128] bf16
    g_layer: int | None,
    rstd_cache,
    logits_cache,
    xin_t_buf,               # VMEM [W, m_tile] f32
    ln_t_buf,                # VMEM [W, m_tile] bf16 or None
    meta_t_buf,              # VMEM [13 or 10, 8, m_tile] f32
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
) -> None:
    """Zero-XLU No-3D Transposed Block-AttnRes + Pre-Norm Recomp with fused VPU cur dot!"""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    for sb in range(sb_per_tile):
        s0 = sb * 128
        if M == 1:
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xh
                acc8 = acc8 + _sum8(xh * xh)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))
        else:
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    # Fused VPU rstd(cur) + dot(q_sub, cur): 0 MXU pushes, 0 extra VMEM reads!
                    sq_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    dot_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 64):
                        xh = src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                        qh = qar_t_r[q_slot, c0 : c0 + 64, :].astype(jnp.float32)
                        sq_acc8 = sq_acc8 + _sum8(xh * xh)
                        dot_acc8 = dot_acc8 + _sum8(xh * qh)
                    rk1 = lax.rsqrt(jnp.sum(sq_acc8, axis=0, keepdims=True) * inv_w + eps)
                    lk1 = jnp.sum(dot_acc8, axis=0, keepdims=True) * rk1
                    rk8 = jnp.broadcast_to(rk1, (8, 128))
                else:
                    rk8 = rstd_cache[cid, :, s0 : s0 + 128]
                    lk1 = logits_cache[cid, :, s0 : s0 + 128][q_slot : q_slot + 1, :]
                meta_t_buf[1 + k, :, s0 : s0 + 128] = rk8
                meta_t_buf[1 + M + k, :, s0 : s0 + 128] = jnp.broadcast_to(lk1, (8, 128))
                logits.append(lk1)

            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas1 = []
            for k in range(M):
                ak1 = exps[k] * inv_s
                meta_t_buf[1 + 2 * M + k, :, s0 : s0 + 128] = jnp.broadcast_to(ak1, (8, 128))
                alphas1.append(ak1)

            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[0]
                for k in range(1, M):
                    xm = xm + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[k]
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))

        if ln_t_buf is not None:
            for c0 in range(0, W, 64):
                xm = xin_t_buf[c0 : c0 + 64, s0 : s0 + 128]
                if g_layer is None:
                    gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                else:
                    gh = g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
                ln_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa1 * gh).astype(jnp.bfloat16)


def _ar_rmsnorm_bwd_accum_tile(
    src_refs: tuple,         # M VMEM [W, m_tile] bf16 refs
    d_dsts: tuple,           # M tuples of (dst_vmem_ref [W, m_tile] f32, is_set: bool)
    qar_t_r,                 # VMEM [n_q, W, 128] bf16
    q_slot: int,
    g_t_ref,                 # VMEM [3, W, 128] or [W, 128] bf16
    g_slot: int | None,
    dln_t_buf,               # VMEM [W, m_tile] f32
    xin_t_buf,               # VMEM [W, m_tile] f32
    dxin_t_128,              # VMEM [W, 128] f32 (single-SB local scratch!)
    meta_t_buf,              # VMEM [13 or 10, 8, m_tile] f32
    dqar_t_acc,              # VMEM [n_q, W, 128] f32
    dg_t_acc,                # VMEM [3, W, 128] or [W, 128] f32
    *,
    W: int,
    sb_per_tile: int,
) -> None:
    """Zero-XLU No-3D Python-unrolled RMSNorm + Block-AttnRes Bwd (peak <= 23 VREGs!).

    Pass 1 (dg + dot_pa) & Pass 2 (dxin + d_alpha) use `(64, 128)` (`n_c64 = 6`, peak <= 22 VREGs).
    Pass 3 (M > 1 d_sk scatter + dqar) overwrites dead `rk/lk` slots in `meta_t_buf` with `dl_rk/c_k`
    and uses `step_c = 64` for `M <= 3` (all of `s0_bwd` & L3 of `s1_bwd`) and `step_c = 32` for
    `M == 4` (keeping peak VREGs <= 24 with zero spills).
    """
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    for sb in range(sb_per_tile):
        s_abs = sb * 128
        rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]  # [1, 128] (aligned sublane-0 slice!)

        # Pass 1: RMSNorm dg + dot_pa in (64, 128) chunks (peak <= 20 VREGs!)
        dot_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xu = xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * rpa1
            p = dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * xu  # (dln & xu dead!)
            if g_slot is None:
                dg_t_acc[c0 : c0 + 64, :] = dg_t_acc[c0 : c0 + 64, :] + p
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                dg_t_acc[g_slot, c0 : c0 + 64, :] = dg_t_acc[g_slot, c0 : c0 + 64, :] + p
                gh = g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            dot_acc8 = dot_acc8 + _sum8(p * gh)
        dot_pa1 = jnp.sum(dot_acc8, axis=0, keepdims=True) * inv_w

        if M == 1:
            dst_ref, is_set = d_dsts[0]
            for c0 in range(0, W, 64):
                if g_slot is None:
                    gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                else:
                    gh = g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
                dxu = dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh
                xu = xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * rpa1
                dx = (dxu - xu * dot_pa1) * rpa1
                if is_set:
                    dst_ref[c0 : c0 + 64, s_abs : s_abs + 128] = dx
                else:
                    dst_ref[c0 : c0 + 64, s_abs : s_abs + 128] = dst_ref[c0 : c0 + 64, s_abs : s_abs + 128] + dx
            continue

        # Pass 2 (M > 1): dxin_t_128 + d_alpha_k in (64, 128) chunks (peak <= 22 VREGs!)
        da_raw = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(M)]
        for c0 in range(0, W, 64):
            if g_slot is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            dxu = dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh
            xu = xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * rpa1
            dx = (dxu - xu * dot_pa1) * rpa1
            dxin_t_128[c0 : c0 + 64, :] = dx
            for k in range(M):
                xk = src_refs[k][c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                da_raw[k] = da_raw[k] + _sum8(dx * xk)

        # Softmax backward scalars -> store dl_rk & c_k into dead meta_t_buf[1..2M] slots (0 VREG carry!)
        d_alphas = [jnp.sum(da_raw[k], axis=0, keepdims=True) for k in range(M)]
        a_l = [meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128] for k in range(M)]
        s_da = sum(a_l[k] * d_alphas[k] for k in range(M))
        for k in range(M):
            rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
            lk = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
            dl = a_l[k] * (d_alphas[k] - s_da)
            meta_t_buf[1 + k, :, s_abs : s_abs + 128] = jnp.broadcast_to(dl * rk, (8, 128))
            meta_t_buf[1 + M + k, :, s_abs : s_abs + 128] = jnp.broadcast_to(dl * lk * (rk * rk) * inv_w, (8, 128))

        # Pass 3 (M > 1): d_sk scatter + fused dqar (`(64, 128)` for M <= 3, `(32, 128)` for M == 4!)
        step_c = 64 if (M <= 3 and W % 64 == 0) else 32
        for c0 in range(0, W, step_c):
            qh = qar_t_r[q_slot, c0 : c0 + step_c, :].astype(jnp.float32)
            dx = dxin_t_128[c0 : c0 + step_c, :]
            dq_acc = None
            for k in range(M):
                dst_ref, is_set = d_dsts[k]
                ak = meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128]
                dl_rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
                ck = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
                xk = src_refs[k][c0 : c0 + step_c, s_abs : s_abs + 128].astype(jnp.float32)
                dq_term = xk * dl_rk
                dq_acc = dq_term if dq_acc is None else (dq_acc + dq_term)
                d_s = dx * ak + qh * dl_rk - xk * ck
                if is_set:
                    dst_ref[c0 : c0 + step_c, s_abs : s_abs + 128] = d_s
                else:
                    dst_ref[c0 : c0 + step_c, s_abs : s_abs + 128] = (
                        dst_ref[c0 : c0 + step_c, s_abs : s_abs + 128] + d_s
                    )
            dqar_t_acc[q_slot, c0 : c0 + step_c, :] = dqar_t_acc[q_slot, c0 : c0 + step_c, :] + dq_acc


def _swiglu_bwd_tile(gu_t_buf, dact_t_buf, act_t_buf, dgu_t_buf, *, F: int, sb_per_tile: int) -> None:
    """VREG-safe (64, 128) Python-unrolled SwiGLU Bwd on `[2F, m_tile]` (peak <= 24 VREGs!)."""
    for sb in range(sb_per_tile):
        s0 = sb * 128
        for f0 in range(0, F, 64):
            g_v = gu_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            sig_g = jax.nn.sigmoid(g_v)
            silu_g = g_v * sig_g
            dsilu_g = sig_g * (1.0 + g_v * (1.0 - sig_g))
            u_v = gu_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (silu_g * u_v).astype(jnp.bfloat16)
            u_dsilu = u_v * dsilu_g
            da = dact_t_buf[f0 : f0 + 64, s0 : s0 + 128]
            dgu_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (da * u_dsilu).astype(jnp.bfloat16)
            dgu_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128] = (da * silu_g).astype(jnp.bfloat16)


def _ffn_bwd_sublayer_tile(
    src_refs: tuple,
    cache_ids: tuple,
    d_dsts: tuple,
    dcur_t_acc,          # VMEM [W, m_tile] f32
    l_loc: int,
    q_slot: int,
    qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r,
    dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
    rstd_cache, logits_cache,
    xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
    big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
    *,
    W: int,
    F: int,
    sb_per_tile: int,
    eps: float,
) -> None:
    """Wave-8.5 Full-512 Pure-NT FFN Sublayer Bwd (inline weights, zero 256-split, zero spills!)."""
    # VREG-safe snapshot of dy_t before AttnRes bwd updates dcur_t_acc
    _copy_t_tile(dcur_t_acc, dy_t_buf, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.bfloat16)

    # Full-tile Block-AttnRes + RMSNorm Recomp (with fused VPU cur dot!)
    _ar_rmsnorm_recomp_tile(
        src_refs, cache_ids, q_slot, qar_t_r, gpf_t_r, l_loc,
        rstd_cache, logits_cache, xin_t_buf, ln_t_buf, meta_t_buf,
        W=W, sb_per_tile=sb_per_tile, eps=eps,
    )

    # Pure-NT Full-N=m_tile remat gu_t [2F, m_tile] & dact_t [F, m_tile] (inline weights!)
    big_a_buf[0 : 2 * F, :] = lax.dot_general(
        wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dact_t_buf[...] = lax.dot_general(
        wdn_t_r[l_loc, :, :], dy_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )

    # VREG-safe Python-unrolled SwiGLU Bwd on [2F, m_tile] -> act_t [F, m_tile], dgu_t [2F, m_tile]
    _swiglu_bwd_tile(big_a_buf, dact_t_buf, act_t_buf, big_b_buf, F=F, sb_per_tile=sb_per_tile)

    # Pure-NT Full-N=m_tile dln_f_t + Full-K=m_tile WS-LHS-384 dW_dn & dW_gu_t!
    dln_t_buf[...] = lax.dot_general(
        wgu_t_r[l_loc, :, :], big_b_buf[0 : 2 * F, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
        dy_t_buf[...], act_t_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...], big_b_buf[0 : 2 * F, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )

    _ar_rmsnorm_bwd_accum_tile(
        src_refs, d_dsts, qar_t_r, q_slot, gpf_t_r, l_loc,
        dln_t_buf, xin_t_buf, dxin_t_128, meta_t_buf, dqar_t_acc, dgpf_t_acc,
        W=W, sb_per_tile=sb_per_tile,
    )


def _attn_bwd_sublayer_tile(
    src_refs: tuple,
    cache_ids: tuple,
    d_dsts: tuple,
    dcur_t_acc,          # VMEM [W, m_tile] f32
    lse_r,               # in [sb_per_tile, 3, H_pad, 128] f32
    l_loc: int,
    q_slot: int,
    qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
    dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
    rstd_cache, logits_cache,
    xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
    big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
    q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
    qu_buf, ku_buf, r_buf, D_buf,
    *,
    W: int,
    H: int,
    sb_per_tile: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """Wave-8.5B 2-Slot Pipelined No-3D Attention Sublayer Bwd (early dW_o overlap, native sigmoid!)."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E

    _copy_t_tile(dcur_t_acc, dy_t_buf, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.bfloat16)

    _ar_rmsnorm_recomp_tile(
        src_refs, cache_ids, q_slot, qar_t_r, gpa_t_r, l_loc,
        rstd_cache, logits_cache, xin_t_buf, ln_t_buf, meta_t_buf,
        W=W, sb_per_tile=sb_per_tile, eps=eps,
    )

    # Pure-NT Full-N=m_tile remat qgkv_t [4W, m_tile] & dog_t [W, m_tile] (inline weights!)
    big_a_buf[0 : 4 * W, :] = lax.dot_general(
        wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dog_t_buf[...] = lax.dot_general(
        wo_t_r[l_loc, :, :], dy_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)

    def _p_qk(p: int, buf_slot: int) -> None:
        c0 = p * 128
        # Q-norm remat (load gq0/gq1 only here — never hold live across QK^T/PV!)
        gq0 = gqt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gq1 = gqt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                q0 = big_a_buf[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq0 = lax.rsqrt(jnp.sum(_sum8(q0 * q0), axis=0, keepdims=True) * inv64 + eps)
                qu0 = q0 * rq0
                qu_buf[idx, sb_off : sb_off + 64, :] = qu0
                r_buf[idx, (sb_i * 2) * 8 : (sb_i * 2 + 1) * 8, :] = jnp.broadcast_to(rq0, (8, 128))
                q_mat[idx, sb_off : sb_off + 64, sb_off : sb_off + 128] = (qu0 * gq0).astype(jnp.bfloat16)

                q1 = big_a_buf[c0 + 64 : c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                rq1 = lax.rsqrt(jnp.sum(_sum8(q1 * q1), axis=0, keepdims=True) * inv64 + eps)
                qu1 = q1 * rq1
                qu_buf[idx, sb_off + 64 : sb_off + 128, :] = qu1
                r_buf[idx, (sb_i * 2 + 1) * 8 : (sb_i * 2 + 2) * 8, :] = jnp.broadcast_to(rq1, (8, 128))
                q_mat[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128] = (qu1 * gq1).astype(jnp.bfloat16)

        # K-norm remat (load gk0/gk1 only here!)
        gk0 = gkt_r[l_loc, c0 : c0 + 64, :].astype(jnp.float32)
        gk1 = gkt_r[l_loc, c0 + 64 : c0 + 128, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                k0 = big_a_buf[2 * W + c0 : 2 * W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rk0 = lax.rsqrt(jnp.sum(_sum8(k0 * k0), axis=0, keepdims=True) * inv64 + eps)
                ku0 = k0 * rk0
                ku_buf[idx, sb_off : sb_off + 64, :] = ku0
                r_buf[idx, (4 + sb_i * 2) * 8 : (5 + sb_i * 2) * 8, :] = jnp.broadcast_to(rk0, (8, 128))
                k_mat[idx, sb_off : sb_off + 64, 0:128] = (ku0 * gk0).astype(jnp.bfloat16)

                k1 = big_a_buf[2 * W + c0 + 64 : 2 * W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                rk1 = lax.rsqrt(jnp.sum(_sum8(k1 * k1), axis=0, keepdims=True) * inv64 + eps)
                ku1 = k1 * rk1
                ku_buf[idx, sb_off + 64 : sb_off + 128, :] = ku1
                r_buf[idx, (5 + sb_i * 2) * 8 : (6 + sb_i * 2) * 8, :] = jnp.broadcast_to(rk1, (8, 128))
                k_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = (ku1 * gk1).astype(jnp.bfloat16)

    def _p_qkt(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                k_mat[idx, :, :], q_mat[idx, :, :], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _p_softv(p: int, buf_slot: int) -> None:
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            sb_a = 2 * pi
            sb_b = sb_a + 1
            for sb_off, h_off, h_idx, sb_idx in (
                (0, 0, h0, sb_a),
                (0, 128, h1, sb_a),
                (128, 0, h0, sb_b),
                (128, 128, h1, sb_b),
            ):
                # Aligned 8-sublane load + static constant row slice (0 jnp.where, 0 XLU!)
                lse_row = lse_r[sb_idx, l_loc, :, :][h_idx : h_idx + 1, :]
                st = s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
                pTf = jnp.exp2(st - lse_row)
                pTf_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = pTf
                pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = pTf.astype(jnp.bfloat16)

            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                v_mat[idx, sb_off : sb_off + 64, 0:128] = big_a_buf[
                    3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
                ]
                v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = big_a_buf[
                    3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
                ]

    def _p_pv(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                v_mat[idx, :, :], pT_buf[idx, :, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _p_gate(p: int, buf_slot: int) -> None:
        c0 = p * 128
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                for hi in (0, 1):
                    r0 = hi * 64
                    r1 = r0 + 64
                    o_h = s_buf[idx, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128]
                    g_h = big_a_buf[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                    dog_h = dog_t_buf[c0 + r0 : c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                    sig_h = jax.nn.sigmoid(g_h)
                    ag_t_buf[c0 + r0 : c0 + r1, s_abs : s_abs + 128] = (o_h * sig_h).astype(jnp.bfloat16)
                    do_raw_h = dog_h * sig_h
                    big_b_buf[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128] = (
                        do_raw_h * o_h * (1.0 - sig_h)
                    ).astype(jnp.bfloat16)
                    D_h = jnp.sum(_sum8(do_raw_h * o_h), axis=0, keepdims=True)
                    d_slot = (sb_i * 2 + hi) * 8
                    D_buf[idx, d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                    do_mat[idx, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(jnp.bfloat16)

    def _p_dvdp(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            dv_buf[idx, :, :] = lax.dot_general(
                do_mat[idx, :, :], pT_buf[idx, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            s_buf[idx, :, :] = lax.dot_general(
                v_mat[idx, :, :], do_mat[idx, :, :], (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _p_ds(p: int, buf_slot: int) -> None:
        h0 = 2 * p
        h1 = h0 + 1
        c0 = p * 128
        # Direct transposed write of dV into big_b_buf (ZERO swapaxes, ZERO concatenate!)
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                big_b_buf[3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128] = dv_buf[
                    idx, sb_off : sb_off + 64, 0:128
                ].astype(jnp.bfloat16)
                big_b_buf[3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128] = dv_buf[
                    idx, sb_off + 64 : sb_off + 128, 128:256
                ].astype(jnp.bfloat16)

        # Zero-Spill No-3D Half-Quadrant dS_T (register-accumulated dssum across SBs!)
        for h_off, h_idx, d_base in ((0, h0, 0), (128, h1, 8)):
            for half in (0, 64):
                ds_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for pi in range(n_pairs_sb):
                    idx = buf_slot * n_pairs_sb + pi
                    for sb_off, d_off in ((0, 0), (128, 16)):
                        d1 = D_buf[idx, d_base + d_off : d_base + d_off + 1, :]
                        p_h = pTf_buf[idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        dp_h = s_buf[idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                        ds_h = p_h * (dp_h - d1)
                        ds_acc = ds_acc + ds_h
                        pT_buf[idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (
                            ds_h * 0.125
                        ).astype(jnp.bfloat16)
                dssum_acc[l_loc, h_idx, half : half + 64, :] = (
                    dssum_acc[l_loc, h_idx, half : half + 64, :] + ds_acc
                )

    def _p_dqdk(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                k_mat[idx, :, :], pT_buf[idx, :, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )
            dv_buf[idx, :, :] = lax.dot_general(
                q_mat[idx, :, :], pT_buf[idx, :, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )

    def _p_qknb(p: int, buf_slot: int) -> None:
        c0 = p * 128
        # Zero-Spill No-3D Per-Head QK-RMSNorm Bwd (register-accumulated dgqt/dgkt across SBs -> peak <= 25 VREGs!)
        # 1. Q heads h0, h1
        for hi in (0, 1):
            r0 = hi * 64
            c_h = c0 + r0
            dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                for sb_off in (0, 128):
                    dg_acc = (
                        dg_acc
                        + s_buf[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128]
                        * qu_buf[idx, sb_off + r0 : sb_off + r0 + 64, :]
                    )
            dgqt_acc[l_loc, c_h : c_h + 64, :] = dgqt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

            gq_h = gqt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    dqn = s_buf[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128]
                    qu = qu_buf[idx, sb_off + r0 : sb_off + r0 + 64, :]
                    dqx = dqn * gq_h
                    qdot = jnp.sum(_sum8(dqx * qu), axis=0, keepdims=True) * inv64
                    r_slot = (sb_i * 2 + hi) * 8
                    rq1 = r_buf[idx, r_slot : r_slot + 1, :]
                    big_b_buf[c_h : c_h + 64, s_abs : s_abs + 128] = ((dqx - qu * qdot) * rq1).astype(jnp.bfloat16)

        # 2. K heads h0, h1
        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            c_h = c0 + r0
            dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                for sb_off in (0, 128):
                    dg_acc = (
                        dg_acc
                        + dv_buf[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128]
                        * ku_buf[idx, sb_off + r0 : sb_off + r0 + 64, :]
                    )
            dgkt_acc[l_loc, c_h : c_h + 64, :] = dgkt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

            gk_h = gkt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    dkn = dv_buf[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128]
                    ku = ku_buf[idx, sb_off + r0 : sb_off + r0 + 64, :]
                    dkx = dkn * gk_h
                    kdot = jnp.sum(_sum8(dkx * ku), axis=0, keepdims=True) * inv64
                    r_slot = (4 + sb_i * 2 + hi) * 8
                    rk1 = r_buf[idx, r_slot : r_slot + 1, :]
                    big_b_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128] = (
                        (dkx - ku * kdot) * rk1
                    ).astype(jnp.bfloat16)

    if n_pairs == 3:
        # Exact zero-hazard 2-slot double-buffered head-pair BWD software pipeline!
        _p_qk(0, 0)
        _p_qkt(0)
        _p_qk(1, 1)
        _p_qkt(1)
        _p_softv(0, 0)
        _p_pv(0)
        _p_softv(1, 1)
        _p_pv(1)
        _p_gate(0, 0)
        _p_dvdp(0)
        _p_gate(1, 1)
        _p_dvdp(1)
        _p_ds(0, 0)
        _p_dqdk(0)
        _p_ds(1, 1)
        _p_dqdk(1)
        _p_qknb(0, 0)
        _p_qk(2, 0)
        _p_qkt(0)
        _p_qknb(1, 1)
        _p_softv(2, 0)
        _p_pv(0)
        _p_gate(2, 0)
        # ag_t_buf is 100% complete -> issue dW_o right here to overlap with p=2 tail!
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...], ag_t_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        _p_dvdp(0)
        _p_ds(2, 0)
        _p_dqdk(0)
        _p_qknb(2, 0)
    else:
        for p in range(n_pairs):
            _p_qk(p, 0)
            _p_qkt(0)
            _p_softv(p, 0)
            _p_pv(0)
            _p_gate(p, 0)
            _p_dvdp(0)
            _p_ds(p, 0)
            _p_dqdk(0)
            _p_qknb(p, 0)
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...], ag_t_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )

    # Pure-NT Full-N=m_tile dln_a_t + Full-K=m_tile WS-LHS-384 dW_qgkv_t!
    dln_t_buf[...] = lax.dot_general(
        wqgkv_t_r[l_loc, :, :], big_b_buf[0 : 4 * W, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...], big_b_buf[0 : 4 * W, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )

    _ar_rmsnorm_bwd_accum_tile(
        src_refs, d_dsts, qar_t_r, q_slot, gpa_t_r, l_loc,
        dln_t_buf, xin_t_buf, dxin_t_128, meta_t_buf, dqar_t_acc, dgpa_t_acc,
        W=W, sb_per_tile=sb_per_tile,
    )


# ---------------------------------------------------------------------------
# Stage 0 Forward (L0..L2) & Stage 1 Forward (L3..L5 + sub_fin + final_norm)
# ---------------------------------------------------------------------------

def _stage0_fwd_pallas(
    r0_tiled: jax.Array,  # [n_tiles, m_tile, W] bf16
    wqgkv_0, wo_0, wgu_0, wdn_0, gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    n_tiles, m_tile, W = r0_tiled.shape
    n_pairs_sb = sb_per_tile // 2
    n_sub = n_pairs_sb
    n_slots = 2 * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    big_w = max(2 * F, 4 * W)

    def _kernel(
        r0_ref, wqgkv_r, wo_r, wgu_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, bht_r,
        r0_t_out, r1_t_out, r2_t_out, r3_t_out, r4_t_out, r5_t_out, r6_t_out, lse_out,
        r0_t_buf, r4_t_buf, cur_t_buf, rstd_cache, logits_cache,
        xin_t_128, ln_t_buf, ag_t_buf, big_t_buf, act_t_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_paired_2sb_zeros(q_mat, k_mat, v_mat, None, n_slots)

        _transpose_in_to_t_and_sub256(r0_ref, r0_t_buf, r0_t_out, W=W, n_sub=n_sub)
        _cache_rstd_logits_tile(
            r0_t_buf, qar_mat_r, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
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

            # --- Attention Sublayer (FULL m_tile=512 Pure-NT + 2-Slot Pipelined Dual-MXU Attn!) ---
            _ar_rmsnorm_fwd_tile(
                srcs_a, cids_a, 2 * l_loc, qar_t_r, gpa_t_r, l_loc,
                logits_cache, xin_t_128, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 4 * W, :] = lax.dot_general(
                wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            _attn_paired_fwd(
                big_t_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf, lse_out,
                q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            if skip_a:
                cur_t_buf[...] = (
                    cur_t_buf[...].astype(jnp.float32)
                    + lax.dot_general(
                        wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    )
                ).astype(jnp.bfloat16)
            else:
                cur_t_buf[...] = lax.dot_general(
                    wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
            _store_t_to_sub256(cur_t_buf, out_a, W=W, n_sub=n_sub)

            # --- FFN Sublayer (FULL m_tile=512 Pure-NT w_gu & w_dn!) ---
            _ar_rmsnorm_fwd_tile(
                srcs_f, cids_f, 2 * l_loc + 1, qar_t_r, gpf_t_r, l_loc,
                logits_cache, xin_t_128, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 2 * F, :] = lax.dot_general(
                wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _swiglu_fwd_tile(big_t_buf, act_t_buf, F=F, sb_per_tile=sb_per_tile)
            dst_f_buf[...] = (
                cur_t_buf[...].astype(jnp.float32)
                + lax.dot_general(
                    wdn_r[l_loc, :, :], act_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            ).astype(jnp.bfloat16)
            _store_t_to_sub256(dst_f_buf, out_f, W=W, n_sub=n_sub)

            if cache_r4:
                _cache_rstd_logits_tile(
                    r4_t_buf, qar_mat_r, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
                )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_bvt_s0_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, 2, 3, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),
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
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, 2, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r0_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r4_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # cur_t_buf
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((W, 128), jnp.float32),                   # xin_t_128
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_t_buf (qgkv_t / gu_t)
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot!)
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(r0_tiled, wqgkv_0, wo_0, wgu_0, wdn_0, gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0)


def _stage1_fwd_pallas(
    r0_t_tiled, r4_t_tiled, r6_t_tiled,
    wqgkv_1, wo_1, wgu_1, wdn_1, gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    n_tiles, n_sub, W, sub_m = r0_t_tiled.shape
    assert sub_m == 256 and n_sub == sb_per_tile // 2
    m_tile = sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    big_w = max(2 * F, 4 * W)

    def _kernel(
        r0_t_ref, r4_t_ref, r6_t_ref,
        wqgkv_r, wo_r, wgu_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, gfin_t_r, bht_r,
        r7_t_out, r8_t_out, r9_t_out, r10_t_out, r11_t_out, r12_t_out, enc_out, lse_out,
        r0_t_buf, r4_t_buf, r8_t_buf, cur_t_buf, rstd_cache, logits_cache,
        xin_t_128, ln_t_buf, ag_t_buf, big_t_buf, act_t_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        _init_paired_2sb_zeros(q_mat, k_mat, v_mat, None, n_slots)

        _load_sub256_to_t(r0_t_ref, r0_t_buf, W=W, n_sub=n_sub)
        _load_sub256_to_t(r4_t_ref, r4_t_buf, W=W, n_sub=n_sub)
        _load_sub256_to_t(r6_t_ref, cur_t_buf, W=W, n_sub=n_sub)

        _cache_rstd_logits_tile(
            r0_t_buf, qar_mat_r, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_buf, qar_mat_r, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # Schedule for Stage 1 (L3, L4, L5 + sub_fin + final_norm):
        sched = (
            ((r0_t_buf, r4_t_buf, cur_t_buf), (0, 1, None), True, r7_t_out,
             (r0_t_buf, r4_t_buf, cur_t_buf), (0, 1, None), r8_t_out, r8_t_buf, True),
            ((r0_t_buf, r4_t_buf, r8_t_buf), (0, 1, 2), False, r9_t_out,
             (r0_t_buf, r4_t_buf, r8_t_buf, cur_t_buf), (0, 1, 2, None), r10_t_out, cur_t_buf, False),
            ((r0_t_buf, r4_t_buf, r8_t_buf, cur_t_buf), (0, 1, 2, None), True, r11_t_out,
             (r0_t_buf, r4_t_buf, r8_t_buf, cur_t_buf), (0, 1, 2, None), r12_t_out, cur_t_buf, False),
        )

        for l_loc in range(3):
            srcs_a, cids_a, skip_a, out_a, srcs_f, cids_f, out_f, dst_f_buf, cache_r8 = sched[l_loc]

            # Attention sublayer
            _ar_rmsnorm_fwd_tile(
                srcs_a, cids_a, 2 * l_loc, qar_t_r, gpa_t_r, l_loc,
                logits_cache, xin_t_128, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 4 * W, :] = lax.dot_general(
                wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            _attn_paired_fwd(
                big_t_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf, lse_out,
                q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            if skip_a:
                cur_t_buf[...] = (
                    cur_t_buf[...].astype(jnp.float32)
                    + lax.dot_general(
                        wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    )
                ).astype(jnp.bfloat16)
            else:
                cur_t_buf[...] = lax.dot_general(
                    wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)
            _store_t_to_sub256(cur_t_buf, out_a, W=W, n_sub=n_sub)

            # FFN sublayer
            _ar_rmsnorm_fwd_tile(
                srcs_f, cids_f, 2 * l_loc + 1, qar_t_r, gpf_t_r, l_loc,
                logits_cache, xin_t_128, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 2 * F, :] = lax.dot_general(
                wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _swiglu_fwd_tile(big_t_buf, act_t_buf, F=F, sb_per_tile=sb_per_tile)
            dst_f_buf[...] = (
                cur_t_buf[...].astype(jnp.float32)
                + lax.dot_general(
                    wdn_r[l_loc, :, :], act_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            ).astype(jnp.bfloat16)
            _store_t_to_sub256(dst_f_buf, out_f, W=W, n_sub=n_sub)

            if cache_r8:
                _cache_rstd_logits_tile(
                    r8_t_buf, qar_mat_r, rstd_cache, logits_cache, 2, W=W, sb_per_tile=sb_per_tile, eps=eps
                )

        # Fused sub_fin (q_slot=6) + final_norm -> ln_t_buf -> transpose ONCE to enc_out!
        _ar_rmsnorm_fwd_tile(
            (r0_t_buf, r4_t_buf, r8_t_buf, cur_t_buf), (0, 1, 2, None), 6, qar_t_r, gfin_t_r, None,
            logits_cache, xin_t_128, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
        )
        _transpose_t_to_out(ln_t_buf, enc_out, W=W, sb_per_tile=sb_per_tile)

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_bvt_s1_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, W, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, n_sub, 2, 3, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),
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
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, n_sub, W, 256), lambda i: (i, 0, 0, 0)),
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, n_sub, 2, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r0_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r4_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # r8_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # cur_t_buf
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((W, 128), jnp.float32),                   # xin_t_128
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_t_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot!)
        ),
        compiler_params=make_tpu_compiler_params(
            ("parallel",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        r0_t_tiled, r4_t_tiled, r6_t_tiled,
        wqgkv_1, wo_1, wgu_1, wdn_1, gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
    )


# ---------------------------------------------------------------------------
# Stage 1 Backward (final_norm + sub_fin + L5..L3) & Stage 0 Backward (L2..L0)
# ---------------------------------------------------------------------------

def _stage1_bwd_pallas(
    r0_t_tiled, r4_t_tiled, r6_t_tiled, r7_t_tiled, r8_t_tiled, r9_t_tiled, r10_t_tiled, r11_t_tiled, r12_t_tiled,
    d_enc_tiled, lse_345,
    wqgkv_1, wqgkv_t_1, wo_t_1, wgu_1, wgu_t_1, wdn_t_1,
    gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    n_tiles, W, m_tile = r0_t_tiled.shape
    assert m_tile == sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = lse_345.shape[3]
    big_w = max(2 * F, 4 * W)

    def _bwd_kernel(
        r0_t_r, r4_t_r, r6_t_r, r7_t_r, r8_t_r, r9_t_r, r10_t_r, r11_t_r, r12_t_r,
        denc_r, lse_r,
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r,
        gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, gfin_t_r, bht_r,
        dr0_t_out, dr4_t_out, dr6_t_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_t_out, dgqt_out, dgkt_out, dgpf_t_out, dqar_t_out, dgfin_t_out, dssum_out,
        # VMEM scratch: dW accums (single-buffered, flushed via overlapped async_copy to HBM!)
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_t_acc, dgqt_acc, dgkt_acc, dgpf_t_acc, dqar_t_acc, dgfin_t_acc, dssum_acc,
        # VMEM scratch: per-tile transposed d_res + rstd/logits caches (r0_t_r read directly!)
        dr0_t_acc, dr4_t_acc, dr8_t_acc, dcur_t_acc,
        rstd_cache, logits_cache,
        # VMEM scratch: m_tile working buffers (Pure-NT [feat, m_tile] layout!)
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
        big_a_buf, big_b_buf, act_t_buf, dact_t_buf, ag_t_buf, dog_t_buf,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
        qu_buf, ku_buf, r_buf, D_buf, dma_sems,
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
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots)

        # Precompute & cache rstd + all-7-sublayer full-N MXU logits ONCE for r0, r4, r8 (ZERO r0 transpose!)
        _cache_rstd_logits_tile(
            r0_t_r, qar_mat_r, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_r, qar_mat_r, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r8_t_r, qar_mat_r, rstd_cache, logits_cache, 2, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # 0. VREG-safe fused 117/128 pad-mask + transpose d_enc -> dln_t_buf (peak <= 24 VREGs!)
        tok_ok_64_f = (
            jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (64, 128)) < 117
        ).astype(jnp.float32)
        for sb in range(sb_per_tile):
            s0 = sb * 128
            for c in range(0, W, 128):
                de_bf = jnp.swapaxes(denc_r[s0 : s0 + 128, c : c + 128], 0, 1)
                dln_t_buf[c : c + 64, s0 : s0 + 128] = de_bf[0:64, :].astype(jnp.float32) * tok_ok_64_f
                dln_t_buf[c + 64 : c + 128, s0 : s0 + 128] = de_bf[64:128, :].astype(jnp.float32) * tok_ok_64_f

        # Fused sub_fin (sub=12, q_slot=6) + final_norm backward
        _ar_rmsnorm_recomp_tile(
            (r0_t_r, r4_t_r, r8_t_r, r12_t_r), (0, 1, 2, None), 6, qar_t_r, gfin_t_r, None,
            rstd_cache, logits_cache, xin_t_buf, None, meta_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
        )
        _ar_rmsnorm_bwd_accum_tile(
            (r0_t_r, r4_t_r, r8_t_r, r12_t_r),
            ((dr0_t_acc, True), (dr4_t_acc, True), (dr8_t_acc, True), (dcur_t_acc, True)),
            qar_t_r, 6, gfin_t_r, None,
            dln_t_buf, xin_t_buf, dxin_t_128, meta_t_buf, dqar_t_acc, dgfin_t_acc,
            W=W, sb_per_tile=sb_per_tile,
        )

        # 1. Layer 5 (l_loc=2): L5f (q_slot=5) -> L5a (q_slot=4)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r, r11_t_r), (0, 1, 2, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 2, 5,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r, r10_t_r), (0, 1, 2, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, lse_r, 2, 4,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # 2. Layer 4 (l_loc=1): L4f (q_slot=3) -> L4a (q_slot=2, skip=False) -> promote dr8_t_acc!
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r, r9_t_r), (0, 1, 2, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 1, 3,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r), (0, 1, 2),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dr8_t_acc, False)),
            dcur_t_acc, lse_r, 1, 2,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _copy_t_tile(dr8_t_acc, dcur_t_acc, W=W, sb_per_tile=sb_per_tile)

        # 3. Layer 3 (l_loc=0): L3f (q_slot=1) -> L3a (q_slot=0)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r7_t_r), (0, 1, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 0, 1,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r6_t_r), (0, 1, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, lse_r, 0, 0,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # VREG-safe emit of 3 transposed boundary gradients (ZERO transposes!)
        _copy_t_tile(dr0_t_acc, dr0_t_out, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.bfloat16)
        _copy_t_tile(dr4_t_acc, dr4_t_out, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.bfloat16)
        _copy_t_tile(dcur_t_acc, dr6_t_out, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.bfloat16)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx])
                for idx, (src_r, dst_r) in enumerate(
                    (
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
                    )
                )
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_bvt_s1_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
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
            *[pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)) for _ in range(9)],          # r0_t, r4_t, r6_t..r12_t
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),                               # d_enc
            pl.BlockSpec((None, sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),                                   # wqgkv_1
            pl.BlockSpec((3, W, 4 * W), lambda i: (0, 0, 0)),                                   # wqgkv_t_1
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),                                       # wo_t_1
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),                                   # wgu_1
            pl.BlockSpec((3, W, 2 * F), lambda i: (0, 0, 0)),                                   # wgu_t_1
            pl.BlockSpec((3, F, W), lambda i: (0, 0, 0)),                                       # wdn_t_1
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
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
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
            # Per-tile d_res + rstd/logits caches (r0_t_r used directly -> -0.19 MiB!)
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr0_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr4_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr8_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dcur_t_acc
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # logits_cache
            # Shared m_tile working scratch
            pltpu.VMEM((W, m_tile), jnp.float32),                # xin_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dy_t_buf
            pltpu.VMEM((W, m_tile), jnp.float32),                # dln_t_buf
            pltpu.VMEM((W, 128), jnp.float32),                   # dxin_t_128
            pltpu.VMEM((13, 8, m_tile), jnp.float32),            # meta_t_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_a_buf (qgkv_t / gu_t)
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_b_buf (dqgkv_t / dgu_t)
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((F, m_tile), jnp.float32),                # dact_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dog_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # do_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # dv_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # pTf_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 128), jnp.float32),        # qu_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 128), jnp.float32),        # ku_buf (2-slot!)
            pltpu.VMEM((n_slots, 64, 128), jnp.float32),         # r_buf (2-slot!)
            pltpu.VMEM((n_slots, 32, 128), jnp.float32),         # D_buf (2-slot!)
            pltpu.SemaphoreType.DMA((11,)),
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        r0_t_tiled, r4_t_tiled, r6_t_tiled, r7_t_tiled, r8_t_tiled, r9_t_tiled, r10_t_tiled, r11_t_tiled, r12_t_tiled,
        d_enc_tiled, lse_345,
        wqgkv_1, wqgkv_t_1, wo_t_1, wgu_1, wgu_t_1, wdn_t_1,
        gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
    )


def _stage0_bwd_pallas(
    r0_t_tiled, r1_t_tiled, r2_t_tiled, r3_t_tiled, r4_t_tiled, r5_t_tiled,
    dr0_s1_t_tiled, dr4_s1_t_tiled, dr6_t_tiled, lse_012,
    wqgkv_0, wqgkv_t_0, wo_t_0, wgu_0, wgu_t_0, wdn_t_0,
    gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    n_tiles, W, m_tile = r0_t_tiled.shape
    assert m_tile == sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = lse_012.shape[3]
    big_w = max(2 * F, 4 * W)

    def _bwd_kernel(
        r0_t_r, r1_t_r, r2_t_r, r3_t_r, r4_t_r, r5_t_r,
        dr0_s1_t_r, dr4_s1_t_r, dr6_t_r, lse_r,
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r,
        gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, bht_r,
        dr0_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_t_out, dgqt_out, dgkt_out, dgpf_t_out, dqar_t_out, dssum_out,
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_t_acc, dgqt_acc, dgkt_acc, dgpf_t_acc, dqar_t_acc, dssum_acc,
        dr0_t_acc, dr4_t_acc, dcur_t_acc,
        rstd_cache, logits_cache,
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
        big_a_buf, big_b_buf, act_t_buf, dact_t_buf, ag_t_buf, dog_t_buf,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
        qu_buf, ku_buf, r_buf, D_buf, dma_sems,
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
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots)

        # Precompute & cache rstd + all-6-sublayer full-N MXU logits ONCE for r0 & r4 (ZERO r0 transpose!)
        _cache_rstd_logits_tile(
            r0_t_r, qar_mat_r, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_r, qar_mat_r, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # VREG-safe init of VMEM d_res directly from Stage 1 Bwd transposed boundary outputs!
        _copy_t_tile(dr0_s1_t_r, dr0_t_acc, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.float32)
        _copy_t_tile(dr4_s1_t_r, dr4_t_acc, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.float32)
        _copy_t_tile(dr6_t_r, dcur_t_acc, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.float32)

        # 1. Layer 2 (l_loc=2): L2f (q_slot=5) -> L2a (q_slot=4, skip=False) -> promote dr4_t_acc!
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r5_t_r), (0, 1, None),
            ((dr0_t_acc, False), (dr4_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 2, 5,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r), (0, 1),
            ((dr0_t_acc, False), (dr4_t_acc, False)),
            dcur_t_acc, lse_r, 2, 4,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )
        _copy_t_tile(dr4_t_acc, dcur_t_acc, W=W, sb_per_tile=sb_per_tile)

        # 2. Layer 1 (l_loc=1): L1f (q_slot=3) -> L1a (q_slot=2)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r3_t_r), (0, None),
            ((dr0_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 1, 3,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r2_t_r), (0, None),
            ((dr0_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, lse_r, 1, 2,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # 3. Layer 0 (l_loc=0): L0f (q_slot=1) -> L0a (q_slot=0, M=1, skip=False)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r1_t_r), (0, None),
            ((dr0_t_acc, False), (dcur_t_acc, False)),
            dcur_t_acc, 0, 1,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r,), (0,),
            ((dr0_t_acc, False),),
            dcur_t_acc, lse_r, 0, 0,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, dxin_t_128, meta_t_buf,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pTf_buf, pT_buf,
            qu_buf, ku_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # Transpose dr0_t_acc -> dr0_out [m_tile, W] bf16 ONCE on exit!
        _transpose_t_to_out(dr0_t_acc, dr0_out, W=W, sb_per_tile=sb_per_tile, cast_bf16=True)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx])
                for idx, (src_r, dst_r) in enumerate(
                    (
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
                    )
                )
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name="hydra_bvt_s0_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16),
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
            *[pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)) for _ in range(9)],          # r0_t..r5_t, dr0_s1_t, dr4_s1_t, dr6_t
            pl.BlockSpec((None, sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (0, 0, 0)),                                   # wqgkv_0
            pl.BlockSpec((3, W, 4 * W), lambda i: (0, 0, 0)),                                   # wqgkv_t_0
            pl.BlockSpec((3, W, W), lambda i: (0, 0, 0)),                                       # wo_t_0
            pl.BlockSpec((3, 2 * F, W), lambda i: (0, 0, 0)),                                   # wgu_0
            pl.BlockSpec((3, W, 2 * F), lambda i: (0, 0, 0)),                                   # wgu_t_0
            pl.BlockSpec((3, F, W), lambda i: (0, 0, 0)),                                       # wdn_t_0
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((6, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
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
            # Per-tile d_res + rstd/logits caches (r0_t_r used directly -> -0.19 MiB!)
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr0_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr4_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dcur_t_acc
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # logits_cache
            # Shared m_tile working scratch
            pltpu.VMEM((W, m_tile), jnp.float32),                # xin_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dy_t_buf
            pltpu.VMEM((W, m_tile), jnp.float32),                # dln_t_buf
            pltpu.VMEM((W, 128), jnp.float32),                   # dxin_t_128
            pltpu.VMEM((10, 8, m_tile), jnp.float32),            # meta_t_buf (M<=3)
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_a_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_b_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((F, m_tile), jnp.float32),                # dact_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dog_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # do_mat (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # dv_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # pTf_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 128), jnp.float32),        # qu_buf (2-slot!)
            pltpu.VMEM((n_slots, 256, 128), jnp.float32),        # ku_buf (2-slot!)
            pltpu.VMEM((n_slots, 64, 128), jnp.float32),         # r_buf (2-slot!)
            pltpu.VMEM((n_slots, 32, 128), jnp.float32),         # D_buf (2-slot!)
            pltpu.SemaphoreType.DMA((10,)),
        ),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(
        r0_t_tiled, r1_t_tiled, r2_t_tiled, r3_t_tiled, r4_t_tiled, r5_t_tiled,
        dr0_s1_t_tiled, dr4_s1_t_tiled, dr6_t_tiled, lse_012,
        wqgkv_0, wqgkv_t_0, wo_t_0, wgu_0, wgu_t_0, wdn_t_0,
        gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
    )


# ---------------------------------------------------------------------------
# Unified @jax.custom_vjp Wrapper (2x3L Fwd+Bwd, ZERO HBM Re-Layout Inside Scan!)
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
    """Build Wave-8.5 Pure-NT Full-512 Zero-Transpose 2x3L vertical training backbone operator."""
    et_arr = np.asarray(edge_type_39, dtype=np.int32)

    @partial(jax.custom_vjp, nondiff_argnums=(32, 33, 34))
    def _vert_6l_op(
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; multiple of 4 unlocks m_tile=512!)
        wqgkv_0, wqgkv_t_0, wo_0, wo_t_0, wgu_0, wgu_t_0, wdn_0, wdn_t_0,
        gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
        wqgkv_1, wqgkv_t_1, wo_1, wo_t_1, wgu_1, wgu_t_1, wdn_1, wdn_t_1,
        gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
        H: int,
        F: int,
        eps: float,
    ) -> jax.Array:
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        m_tile = sb_per_tile * 128
        n_tiles = n_sb // sb_per_tile
        r0_tiled = r0_sb.reshape(n_tiles, m_tile, W).astype(jnp.bfloat16)

        r0_t, _, _, _, r4_t, _, r6_t, _ = _stage0_fwd_pallas(
            r0_tiled,
            wqgkv_0.astype(jnp.bfloat16), wo_0.astype(jnp.bfloat16),
            wgu_0.astype(jnp.bfloat16), wdn_0.astype(jnp.bfloat16),
            gpa_t_0.astype(jnp.bfloat16), gqt_0.astype(jnp.bfloat16),
            gkt_0.astype(jnp.bfloat16), gpf_t_0.astype(jnp.bfloat16),
            qar_t_0.astype(jnp.bfloat16), qar_mat_0.astype(jnp.bfloat16), bht_0.astype(jnp.float32),
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        _, _, _, _, _, _, enc_tiled, _ = _stage1_fwd_pallas(
            r0_t, r4_t, r6_t,
            wqgkv_1.astype(jnp.bfloat16), wo_1.astype(jnp.bfloat16),
            wgu_1.astype(jnp.bfloat16), wdn_1.astype(jnp.bfloat16),
            gpa_t_1.astype(jnp.bfloat16), gqt_1.astype(jnp.bfloat16),
            gkt_1.astype(jnp.bfloat16), gpf_t_1.astype(jnp.bfloat16),
            qar_t_1.astype(jnp.bfloat16), qar_mat_1.astype(jnp.bfloat16),
            gfin_t.astype(jnp.bfloat16), bht_1.astype(jnp.float32),
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        return enc_tiled.reshape(n_sb, 128, W)

    def _fwd(
        r0_sb,
        wqgkv_0, wqgkv_t_0, wo_0, wo_t_0, wgu_0, wgu_t_0, wdn_0, wdn_t_0,
        gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
        wqgkv_1, wqgkv_t_1, wo_1, wo_t_1, wgu_1, wgu_t_1, wdn_1, wdn_t_1,
        gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
        H, F, eps,
    ):
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        m_tile = sb_per_tile * 128
        n_tiles = n_sb // sb_per_tile
        r0_tiled = r0_sb.reshape(n_tiles, m_tile, W).astype(jnp.bfloat16)

        # Pure loop-invariant BF16 casts ONLY (ZERO transposes, broadcasts, or graph matmuls!)
        wq0 = wqgkv_0.astype(jnp.bfloat16)
        wq0_t = wqgkv_t_0.astype(jnp.bfloat16)
        wo0 = wo_0.astype(jnp.bfloat16)
        wo0_t = wo_t_0.astype(jnp.bfloat16)
        wg0 = wgu_0.astype(jnp.bfloat16)
        wg0_t = wgu_t_0.astype(jnp.bfloat16)
        wd0 = wdn_0.astype(jnp.bfloat16)
        wd0_t = wdn_t_0.astype(jnp.bfloat16)
        gpa0_t = gpa_t_0.astype(jnp.bfloat16)
        gq0_t = gqt_0.astype(jnp.bfloat16)
        gk0_t = gkt_0.astype(jnp.bfloat16)
        gpf0_t = gpf_t_0.astype(jnp.bfloat16)
        qar0_t = qar_t_0.astype(jnp.bfloat16)
        qarm0 = qar_mat_0.astype(jnp.bfloat16)
        bht0 = bht_0.astype(jnp.float32)

        wq1 = wqgkv_1.astype(jnp.bfloat16)
        wq1_t = wqgkv_t_1.astype(jnp.bfloat16)
        wo1 = wo_1.astype(jnp.bfloat16)
        wo1_t = wo_t_1.astype(jnp.bfloat16)
        wg1 = wgu_1.astype(jnp.bfloat16)
        wg1_t = wgu_t_1.astype(jnp.bfloat16)
        wd1 = wdn_1.astype(jnp.bfloat16)
        wd1_t = wdn_t_1.astype(jnp.bfloat16)
        gpa1_t = gpa_t_1.astype(jnp.bfloat16)
        gq1_t = gqt_1.astype(jnp.bfloat16)
        gk1_t = gkt_1.astype(jnp.bfloat16)
        gpf1_t = gpf_t_1.astype(jnp.bfloat16)
        qar1_t = qar_t_1.astype(jnp.bfloat16)
        qarm1 = qar_mat_1.astype(jnp.bfloat16)
        gfin_bf = gfin_t.astype(jnp.bfloat16)
        bht1 = bht_1.astype(jnp.float32)

        r0_t, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t, lse_012 = _stage0_fwd_pallas(
            r0_tiled, wq0, wo0, wg0, wd0, gpa0_t, gq0_t, gk0_t, gpf0_t, qar0_t, qarm0, bht0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        r7_t, r8_t, r9_t, r10_t, r11_t, r12_t, enc_tiled, lse_345 = _stage1_fwd_pallas(
            r0_t, r4_t, r6_t,
            wq1, wo1, wg1, wd1, gpa1_t, gq1_t, gk1_t, gpf1_t, qar1_t, qarm1, gfin_bf, bht1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        all_inputs = (
            r0_sb,
            wqgkv_0, wqgkv_t_0, wo_0, wo_t_0, wgu_0, wgu_t_0, wdn_0, wdn_t_0,
            gpa_t_0, gqt_0, gkt_0, gpf_t_0, qar_t_0, qar_mat_0, bht_0,
            wqgkv_1, wqgkv_t_1, wo_1, wo_t_1, wgu_1, wgu_t_1, wdn_1, wdn_t_1,
            gpa_t_1, gqt_1, gkt_1, gpf_t_1, qar_t_1, qar_mat_1, gfin_t, bht_1,
        )
        dt_carriers = tuple(jnp.empty((0,), dtype=a.dtype) for a in all_inputs)
        res = (
            r0_t, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t,
            r7_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            lse_012, lse_345,
            wq0, wq0_t, wo0_t, wg0, wg0_t, wd0_t, gpa0_t, gq0_t, gk0_t, gpf0_t, qar0_t, qarm0, bht0,
            wq1, wq1_t, wo1_t, wg1, wg1_t, wd1_t, gpa1_t, gq1_t, gk1_t, gpf1_t, qar1_t, qarm1, gfin_bf, bht1,
            dt_carriers,
        )
        return enc_tiled.reshape(n_sb, 128, W), res

    def _bwd(H, F, eps, res, d_enc_sb):
        (
            r0_t, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t,
            r7_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            lse_012, lse_345,
            wq0, wq0_t, wo0_t, wg0, wg0_t, wd0_t, gpa0_t, gq0_t, gk0_t, gpf0_t, qar0_t, qarm0, bht0,
            wq1, wq1_t, wo1_t, wg1, wg1_t, wd1_t, gpa1_t, gq1_t, gk1_t, gpf1_t, qar1_t, qarm1, gfin_bf, bht1,
            dt_carriers,
        ) = res
        n_sb, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        # Hybrid m_tile_fwd=512 -> ZERO-COPY m_tile_bwd=256 (sb_per_tile_bwd=2, 2x faster compile + >=28 MiB LLO free!)
        sb_per_tile_bwd = 2
        m_tile_bwd = 256
        n_tiles_bwd = n_sb // sb_per_tile_bwd
        H_pad = lse_345.shape[4]

        r0_bwd = r0_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        d_enc_bwd = d_enc_sb.reshape(n_tiles_bwd, m_tile_bwd, W).astype(jnp.bfloat16)
        r1_bwd = r1_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r2_bwd = r2_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r3_bwd = r3_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r4_bwd = r4_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r5_bwd = r5_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r6_bwd = r6_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r7_bwd = r7_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r8_bwd = r8_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r9_bwd = r9_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r10_bwd = r10_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r11_bwd = r11_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        r12_bwd = r12_t.reshape(n_tiles_bwd, W, m_tile_bwd)
        lse_012_bwd = lse_012.reshape(n_tiles_bwd, sb_per_tile_bwd, 3, H_pad, 128)
        lse_345_bwd = lse_345.reshape(n_tiles_bwd, sb_per_tile_bwd, 3, H_pad, 128)

        (
            dr0_s1_t, dr4_s1_t, dr6_t,
            dwqgkv_t_1, dwo_1, dwgu_t_1, dwdn_1,
            dgpa_1_t, dgqt_1, dgkt_1, dgpf_1_t, dqar_1_t, dgfin_t, dssum_1,
        ) = _stage1_bwd_pallas(
            r0_bwd, r4_bwd, r6_bwd, r7_bwd, r8_bwd, r9_bwd, r10_bwd, r11_bwd, r12_bwd,
            d_enc_bwd, lse_345_bwd,
            wq1, wq1_t, wo1_t, wg1, wg1_t, wd1_t,
            gpa1_t, gq1_t, gk1_t, gpf1_t, qar1_t, qarm1, gfin_bf, bht1,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile_bwd, interpret=interpret, lp_scheduler=lp_scheduler,
        )

        (
            dr0_tiled,
            dwqgkv_t_0, dwo_0, dwgu_t_0, dwdn_0,
            dgpa_0_t, dgqt_0, dgkt_0, dgpf_0_t, dqar_0_t, dssum_0,
        ) = _stage0_bwd_pallas(
            r0_bwd, r1_bwd, r2_bwd, r3_bwd, r4_bwd, r5_bwd,
            dr0_s1_t, dr4_s1_t, dr6_t, lse_012_bwd,
            wq0, wq0_t, wo0_t, wg0, wg0_t, wd0_t,
            gpa0_t, gq0_t, gk0_t, gpf0_t, qar0_t, qarm0, bht0,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile_bwd, interpret=interpret, lp_scheduler=lp_scheduler,
        )

        # ZERO per-microstep weight transposes, gamma sums, or graph-bias folds!
        # All reductions/transposes happen ONCE outside lax.scan inside unstack_backbone_dweights_stage01!
        z_wq = jnp.zeros((3, 4 * W, W), dtype=jnp.float32)
        z_wot = jnp.zeros((3, W, W), dtype=jnp.float32)
        z_wg = jnp.zeros((3, 2 * F, W), dtype=jnp.float32)
        z_wdt = jnp.zeros((3, F, W), dtype=jnp.float32)
        z_qarm = jnp.zeros((8, W), dtype=jnp.float32)

        raw_grads = (
            dr0_tiled.reshape(n_sb, 128, W),
            z_wq, dwqgkv_t_0, dwo_0, z_wot, z_wg, dwgu_t_0, dwdn_0, z_wdt,
            dgpa_0_t, dgqt_0, dgkt_0, dgpf_0_t, dqar_0_t, z_qarm, dssum_0,
            z_wq, dwqgkv_t_1, dwo_1, z_wot, z_wg, dwgu_t_1, dwdn_1, z_wdt,
            dgpa_1_t, dgqt_1, dgkt_1, dgpf_1_t, dqar_1_t, z_qarm, dgfin_t, dssum_1,
        )
        return tuple(g.astype(dt.dtype) for g, dt in zip(raw_grads, dt_carriers))

    _vert_6l_op.defvjp(_fwd, _bwd)

    def _run_prestacked_sb(
        stacked_w: StackedBackboneStage01Weights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; multiple of 4 unlocks m_tile=512!)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` 2x3L training backbone (ZERO pack/unpack!)."""
        assert cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        eps = cfg.rms_eps
        return _vert_6l_op(
            r0_sb,
            stacked_w.wqgkv_0, stacked_w.wqgkv_t_0, stacked_w.wo_0, stacked_w.wo_t_0,
            stacked_w.wgu_0, stacked_w.wgu_t_0, stacked_w.wdn_0, stacked_w.wdn_t_0,
            stacked_w.gpa_t_0, stacked_w.gqt_0, stacked_w.gkt_0, stacked_w.gpf_t_0,
            stacked_w.qar_t_0, stacked_w.qar_mat_0, stacked_w.bht_0,
            stacked_w.wqgkv_1, stacked_w.wqgkv_t_1, stacked_w.wo_1, stacked_w.wo_t_1,
            stacked_w.wgu_1, stacked_w.wgu_t_1, stacked_w.wdn_1, stacked_w.wdn_t_1,
            stacked_w.gpa_t_1, stacked_w.gqt_1, stacked_w.gkt_1, stacked_w.gpf_t_1,
            stacked_w.qar_t_1, stacked_w.qar_mat_1, stacked_w.gfin_t, stacked_w.bht_1,
            H, F, eps,
        )

    def _run_prestacked(
        stacked_w: StackedBackboneStage01Weights,
        cfg: V72ModelConfig,
        res_0: jax.Array,  # [B, 39, W] bf16
    ) -> jax.Array:
        B, S, _ = res_0.shape
        assert S == 39
        align_sb = 4 if B >= 12 else 2
        r0_sb, n_sb, _ = _pack_games_3_typed(res_0, align_sb=align_sb)
        enc_sb = _run_prestacked_sb(stacked_w, cfg, r0_sb)
        return unpack_games_3_3d(enc_sb, n_sb, B)

    def _stack_bound(params: dict[str, jax.Array]) -> StackedBackboneStage01Weights:
        return stack_backbone_weights_stage01(params, edge_type_39=et_arr)

    def _unstack_bound(dw_stacked: StackedBackboneStage01Weights) -> dict[str, jax.Array]:
        return unstack_backbone_dweights_stage01(dw_stacked, edge_type_39=et_arr)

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
        return _run_prestacked(_stack_bound(params), cfg, res_0)

    _backbone_vert_fn.prestacked = _run_prestacked  # type: ignore[attr-defined]
    _backbone_vert_fn.prestacked_sb = _run_prestacked_sb  # type: ignore[attr-defined]
    _backbone_vert_fn.stack_weights = _stack_bound  # type: ignore[attr-defined]
    _backbone_vert_fn.unstack_dweights = _unstack_bound  # type: ignore[attr-defined]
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


def backbone_vert_train_prestacked_sb(
    stacked_w: StackedBackboneStage01Weights,
    cfg: V72ModelConfig,
    r0_sb: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` pre-stacked 2x3L training backbone entrypoint."""
    if op is not None:
        return op.prestacked_sb(stacked_w, cfg, r0_sb)
    return _get_cached_bvt_op(edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler).prestacked_sb(
        stacked_w, cfg, r0_sb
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
    "backbone_vert_train_prestacked_sb",
    "backbone_vert_train",
]
