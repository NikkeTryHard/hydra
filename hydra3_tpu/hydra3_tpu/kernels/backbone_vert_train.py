"""Wave-9 SOL: Unified Full-512 2x3L Fwd + 3x2L Bwd Zero-Copy Training Backbone for TPU v6e-1.

Addresses XProf Hits #1 + #3 from live TPU v6e-1 hardware counter forensics (`VST = 92.2%` of
vector-issue cycles, `VMEM_RAW_WAIT = 5.58%`, `m_tile_bwd = 256` half-MXU starvation):
1. Splits 2x3L BWD (`m_tile_bwd = 256`) into 3x2L BWD (`hydra_bvt_s2_bwd` L5..L4+fin,
   `hydra_bvt_s1_bwd` L3..L2, `hydra_bvt_s0_bwd` L1..L0) at FULL `m_tile_bwd = 512`
   (`sb_per_tile = 4`, `n_pairs_sb = 2`, dual `256x256` MXU saturation, 2x fewer `dW` VMEM RMWs),
   fitting cleanly at `<= 60 MiB` explicit VMEM (`> 12 MiB` under `--scoped-vmem-kib 73728`,
   `> 32 MiB` under `vmem_limit_mib = 92`) with ZERO extra saved HBM activations.
2. Unifies FWD & BWD layout to `(n_tiles, W, m_tile)`: eliminates all 12 `_store_t_to_sub256`
   bounce-copies (`-2,304` BF16 8x128 VSTs), all 3 `_load_sub256_to_t` copies in `s1_fwd`, and
   all `r0/r4/r8/cur` scratch copies by writing directly to/from `out_specs`/`in_specs` VMEM refs.
3. Eliminates `xin_t_128` in FWD (`rstd_cache[0]` reuse on L0a + two-pass streaming with folded
   `alphas * rpa`, matching `rollout_mega_6l.py` bit-for-bit -> `ep0_init_kl -> ~0`), fuses
   `sub_fin + final_norm + exit transpose` in `s1_fwd`, and moves `_init_paired_2sb_zeros` under
   `@pl.when(pid == 0)` (`dimension_semantics=("arbitrary",)`).
4. Eliminates BWD VMEM-store & RAW bottlenecks: `c0`-outer register accumulation of `dg_t_acc`
   and `dqar_t_acc` (1 VMEM RMW per tile instead of `sb_per_tile`), deletes `dxin_t_128`, deletes
   `pTf_buf` (reads BF16 `pT_buf`), deletes `qu_buf`/`ku_buf` (single-pass `_p_qknb`), fuses BWD
   stage-boundary entry `init_src` and exit `out_bf16_ref` / `L0a` exit transpose, eliminates
   L0a `xin_t_buf` write, and stores `dact_t_buf` in BF16.
5. Preserves 100% public API compatibility (`StackedBackboneStage01Weights`,
   `stack_backbone_weights_stage01`, `unstack_backbone_dweights_stage01`,
   `make_backbone_vert_train_op`, `backbone_vert_train_prestacked`,
   `backbone_vert_train_prestacked_sb`, `backbone_vert_train`).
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


# Edge-table cache & exact-VJP graph-bias expand / fold helpers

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


def _fold_b6_grad_f32(g_bht: jax.Array, e128_oh_f32: jax.Array) -> jax.Array:
    """Fold natural-log `dssum [6, H, 128_k, 128_q]` -> `d_b_graph [6, H, 16]` f32."""
    L, H = g_bht.shape[0], g_bht.shape[1]
    g_b128 = jnp.swapaxes(g_bht, 2, 3)
    return lax.dot_general(
        g_b128.reshape(L * H, 128 * 128),
        e128_oh_f32,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).reshape(L, H, 16)


@jax.custom_vjp
def _expand_b6_T_f32(bg6: jax.Array, e128_oh_f32: jax.Array, mask_128_f32: jax.Array) -> jax.Array:
    """Expand `bg6 [6, H, 16]` -> `bht [6, H, 128_key, 128_query]` f32 (`* LOG2E + mask`).

    Uses natural-log `dssum` as its cotangent directly so flat and hoisted `b_graph` gradients are
    bit-for-bit identical (`0.0` diff) without redundant `* _LN2` / `* _LOG2E` round-trips.
    """
    L, H = bg6.shape[0], bg6.shape[1]
    b_128 = (
        lax.dot_general(
            bg6.reshape(L * H, 16).astype(jnp.float32),
            e128_oh_f32,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(L, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    return jnp.swapaxes(b_128, 2, 3)


def _expand_b6_T_f32_fwd(bg6: jax.Array, e128_oh_f32: jax.Array, mask_128_f32: jax.Array):
    return _expand_b6_T_f32(bg6, e128_oh_f32, mask_128_f32), (e128_oh_f32, jnp.empty((0,), dtype=bg6.dtype))


def _expand_b6_T_f32_bwd(res, g_bht: jax.Array):
    e128_oh_f32, dt_bg = res
    g_bg = _fold_b6_grad_f32(g_bht, e128_oh_f32).astype(dt_bg.dtype)
    return (g_bg, None, None)


_expand_b6_T_f32.defvjp(_expand_b6_T_f32_fwd, _expand_b6_T_f32_bwd)


# Hoisted pre-stacked & pre-laid-out 6-layer weight PyTree (ALL FP32 leaves!)
# Axis-0 size 6 is evenly divisible by both 3 (2x3L Fwd) and 2 (3x2L Bwd) -> zero HBM weight slicing.

class StackedBackboneStage01Weights(NamedTuple):
    """Pre-stacked + pre-laid-out 6L backbone weights (hoisted ONCE outside `lax.scan`).

    All leaves remain in master FP32 so `trainer.py`'s `jax.tree.map(lambda a, g: a + g * scale, ...)`
    accumulates every gradient in full FP32 with ZERO per-microstep weight transposes, gamma/qar
    broadcasts/reductions, or graph-bias expand/fold matmuls.
    """

    wqgkv_all: jax.Array     # [6, 4W, W] (Fwd + Bwd remat; grad lives in wqgkv_t_all)
    wqgkv_t_all: jax.Array   # [6, W, 4W] (Bwd dln_a_t; carries full dW_qgkv^T grad)
    wo_all: jax.Array        # [6, W, W]  (Fwd; carries full dW_o grad)
    wo_t_all: jax.Array      # [6, W, W]  (Bwd dog_t; zero grad)
    wgu_all: jax.Array       # [6, 2F, W] (Fwd + Bwd remat; grad lives in wgu_t_all)
    wgu_t_all: jax.Array     # [6, W, 2F] (Bwd dln_f_t; carries full dW_gu^T grad)
    wdn_all: jax.Array       # [6, W, F]  (Fwd; carries full dW_dn grad)
    wdn_t_all: jax.Array     # [6, F, W]  (Bwd dact_t; zero grad)
    gpa_t_all: jax.Array     # [6, W, 128]
    gqt_all: jax.Array       # [6, W, 128]
    gkt_all: jax.Array       # [6, W, 128]
    gpf_t_all: jax.Array     # [6, W, 128]
    qar_t_all: jax.Array     # [13, W, 128]
    qar_mat_all: jax.Array   # [16, W] (rows 0..12 = attnres.q.0..12, rows 13..15 = 0)
    gfin_t: jax.Array        # [W, 128]
    bht_all: jax.Array       # [6, H, 128_key, 128_query]


def stack_backbone_weights_stage01(
    blocks_weights: dict[str, jax.Array],
    edge_type_39: np.ndarray | None = None,
) -> StackedBackboneStage01Weights:
    """Stack AND pre-transpose/broadcast/expand flat 6L params ONCE outside `lax.scan`."""
    mask_128_np, e128_oh_np = _get_edge_tables_np(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    def _stk(prefix: str) -> jax.Array:
        return jnp.stack([blocks_weights[f"layers.{l}.{prefix}"] for l in range(6)], axis=0)

    def _b128(x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(x[..., None], (*x.shape, 128))

    wq = _stk("w_qgkv")
    wo = _stk("w_o")
    wg = _stk("w_gate_up")
    wd = _stk("w_down")
    qar = jnp.stack([blocks_weights[f"attnres.q.{s}"] for s in range(13)], axis=0)
    gfin = blocks_weights["final_norm.gamma"]
    bg = _stk("b_graph")

    return StackedBackboneStage01Weights(
        wqgkv_all=wq,
        wqgkv_t_all=jnp.swapaxes(wq, 1, 2),
        wo_all=wo,
        wo_t_all=jnp.swapaxes(wo, 1, 2),
        wgu_all=wg,
        wgu_t_all=jnp.swapaxes(wg, 1, 2),
        wdn_all=wd,
        wdn_t_all=jnp.swapaxes(wd, 1, 2),
        gpa_t_all=_b128(_stk("gamma_pre_attn")),
        gqt_all=_b128(_stk("gamma_q")),
        gkt_all=_b128(_stk("gamma_k")),
        gpf_t_all=_b128(_stk("gamma_pre_ffn")),
        qar_t_all=_b128(qar),
        qar_mat_all=jnp.pad(qar, ((0, 3), (0, 0)), constant_values=jnp.zeros((), dtype=qar.dtype)),
        gfin_t=_b128(gfin),
        bht_all=_expand_b6_T_f32(bg, e128_oh_f32, mask_128_f32),
    )


def unstack_backbone_dweights_stage01(
    dw_stacked: StackedBackboneStage01Weights,
    edge_type_39: np.ndarray | None = None,
) -> dict[str, jax.Array]:
    """Unstack + transpose/reduce/fold `StackedBackboneStage01Weights` grads ONCE after `lax.scan`."""
    _, e128_oh_np = _get_edge_tables_np(edge_type_39)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    dbg = _fold_b6_grad_f32(dw_stacked.bht_all, e128_oh_f32)

    out: dict[str, jax.Array] = {}
    for l in range(6):
        out[f"layers.{l}.w_qgkv"] = dw_stacked.wqgkv_all[l] + jnp.swapaxes(dw_stacked.wqgkv_t_all[l], 0, 1)
        out[f"layers.{l}.w_o"] = dw_stacked.wo_all[l] + jnp.swapaxes(dw_stacked.wo_t_all[l], 0, 1)
        out[f"layers.{l}.w_gate_up"] = dw_stacked.wgu_all[l] + jnp.swapaxes(dw_stacked.wgu_t_all[l], 0, 1)
        out[f"layers.{l}.w_down"] = dw_stacked.wdn_all[l] + jnp.swapaxes(dw_stacked.wdn_t_all[l], 0, 1)
        out[f"layers.{l}.gamma_pre_attn"] = jnp.sum(dw_stacked.gpa_t_all[l], axis=-1)
        out[f"layers.{l}.gamma_q"] = jnp.sum(dw_stacked.gqt_all[l], axis=-1)
        out[f"layers.{l}.gamma_k"] = jnp.sum(dw_stacked.gkt_all[l], axis=-1)
        out[f"layers.{l}.gamma_pre_ffn"] = jnp.sum(dw_stacked.gpf_t_all[l], axis=-1)
        out[f"layers.{l}.b_graph"] = dbg[l]

    for s in range(13):
        out[f"attnres.q.{s}"] = jnp.sum(dw_stacked.qar_t_all[s], axis=-1) + dw_stacked.qar_mat_all[s]
    out["final_norm.gamma"] = jnp.sum(dw_stacked.gfin_t, axis=-1)
    return out


# Pure-NT zero-loop VREG-safe intra-kernel helpers (ZERO lax.fori_loop!)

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


def _copy_t_tile(src_wm, dst_wm, *, W: int, sb_per_tile: int, cast_dtype=None) -> None:
    """VREG-safe (64, 128) tiled VMEM copy/cast of `[W, m_tile]` (peak <= 8 VREGs, zero spills)."""
    for sb in range(sb_per_tile):
        s0 = sb * 128
        for c0 in range(0, W, 64):
            v = src_wm[c0 : c0 + 64, s0 : s0 + 128]
            if cast_dtype is not None:
                v = v.astype(cast_dtype)
            dst_wm[c0 : c0 + 64, s0 : s0 + 128] = v


def _cache_rstd_logits_tile(
    r_t_ref,           # VMEM [W, m_tile] bf16
    qar_mat_r,         # VMEM [8 or 16, W] bf16
    rstd_cache,        # VMEM [n_c, 8, m_tile] f32 or None
    logits_cache,      # VMEM [n_c, 8 or 16, m_tile] f32
    cache_slot: int,
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
    double_rstd_rows: bool = False,
    save_rstd: bool = True,
) -> None:
    """Precompute Zero-XLU rstd + single full-N `[8 or 16, W] @ [W, m_tile]` MXU logits."""
    inv_w = 1.0 / float(W)
    rs_cols = []
    for sb in range(sb_per_tile):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = r_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        sq1 = jnp.sum(acc8, axis=0, keepdims=True)
        rs_sb = jnp.broadcast_to(lax.rsqrt(sq1 * inv_w + eps), (8, 128))
        rs_cols.append(rs_sb)
        if save_rstd and rstd_cache is not None:
            rstd_cache[cache_slot, :, s0 : s0 + 128] = rs_sb
    rs = jnp.concatenate(rs_cols, axis=1)  # [8, m_tile] f32 in registers (zero VMEM RAW!)
    dots = lax.dot_general(
        qar_mat_r[...], r_t_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    if double_rstd_rows:
        logits_cache[cache_slot, :, :] = dots * jnp.concatenate([rs, rs], axis=0)
    else:
        logits_cache[cache_slot, :, :] = dots * rs


def _ar_rmsnorm_fwd_tile(
    src_refs: tuple,        # M VMEM [W, m_tile] bf16 refs
    cache_ids: tuple,       # M entries: int cache slot for r0/r4/r8, or None for cur
    sub_idx: int,           # global sublayer index in 0..12
    qar_t_r,                # VMEM [13, W, 128] bf16
    g_t_ref,                # VMEM [3, W, 128] or [W, 128] bf16
    g_layer: int | None,
    rstd_cache,             # VMEM [1, 8, m_tile] f32 or None
    logits_cache,           # VMEM [n_c, 8 or 16, m_tile] f32
    out_t_buf,              # VMEM [W, m_tile] bf16 (or [m_tile, W] when transpose_out=True)
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
    transpose_out: bool = False,
) -> None:
    """Zero-XLU Zero-`xin_t_128` Streaming Block-AttnRes + RMSNorm Fwd (bit-exact vs rollout_mega_6l)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)
    q_grp = (sub_idx // 8) * 8
    q_rem = sub_idx % 8

    for sb in range(sb_per_tile):
        s0 = sb * 128
        if M == 1:
            cid0 = cache_ids[0]
            if cid0 is not None and rstd_cache is not None:
                rpa1 = rstd_cache[cid0, :, s0 : s0 + 128][0:1, :]
            else:
                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for c0 in range(0, W, 64):
                    xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    acc8 = acc8 + _sum8(xh * xh)
                rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            scaled_a = (rpa1,)
        else:
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    sq_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    dot_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 64):
                        xh = src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                        qh = qar_t_r[sub_idx, c0 : c0 + 64, :].astype(jnp.float32)
                        sq_acc8 = sq_acc8 + _sum8(xh * xh)
                        dot_acc8 = dot_acc8 + _sum8(xh * qh)
                    cur_rstd1 = lax.rsqrt(jnp.sum(sq_acc8, axis=0, keepdims=True) * inv_w + eps)
                    lk = jnp.sum(dot_acc8, axis=0, keepdims=True) * cur_rstd1
                else:
                    lk = logits_cache[cid, q_grp : q_grp + 8, s0 : s0 + 128][q_rem : q_rem + 1, :]
                logits.append(lk)
            mx = logits[0]
            for k in range(1, M):
                mx = jnp.maximum(mx, logits[k])
            exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
            inv_s = lax.reciprocal(sum(exps))
            alphas1 = [exps[k] * inv_s for k in range(M)]

            # Pass 1: RMS norm denominator without spilling FP32 xm to VMEM (0 VST!)
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[0]
                for k in range(1, M):
                    xm = xm + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[k]
                acc8 = acc8 + _sum8(xm * xm)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            scaled_a = tuple(alphas1[k] * rpa1 for k in range(M))

        # Pass 2: stream BF16 sources with folded `alphas * rpa1`, optionally fusing exit transpose
        if transpose_out:
            for c0 in range(0, W, 128):
                halves = []
                for h_off in (0, 64):
                    ch = c0 + h_off
                    xm_rpa = src_refs[0][ch : ch + 64, s0 : s0 + 128].astype(jnp.float32) * scaled_a[0]
                    for k in range(1, M):
                        xm_rpa = xm_rpa + src_refs[k][ch : ch + 64, s0 : s0 + 128].astype(jnp.float32) * scaled_a[k]
                    if g_layer is None:
                        gh = g_t_ref[ch : ch + 64, :].astype(jnp.float32)
                    else:
                        gh = g_t_ref[g_layer, ch : ch + 64, :].astype(jnp.float32)
                    halves.append((xm_rpa * gh).astype(jnp.bfloat16))
                out_t_buf[s0 : s0 + 128, c0 : c0 + 128] = jnp.swapaxes(jnp.concatenate(halves, axis=0), 0, 1)
        else:
            for c0 in range(0, W, 64):
                xm_rpa = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * scaled_a[0]
                for k in range(1, M):
                    xm_rpa = xm_rpa + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * scaled_a[k]
                if g_layer is None:
                    gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                else:
                    gh = g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
                out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm_rpa * gh).astype(jnp.bfloat16)


def _attn_paired_fwd(
    qgkv_t_buf,     # VMEM [big_w, m_tile] bf16 (first 4W rows)
    gqt_r,          # VMEM [3, W, 128] bf16
    gkt_r,          # VMEM [3, W, 128] bf16
    bht_r,          # VMEM [3, H, 128, 128] f32
    l_loc: int,
    ag_t_buf,       # VMEM [W, m_tile] bf16
    lse_out,        # out [sb_per_tile, 3, H_pad, 128] f32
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
    sb_per_tile = 2 * n_pairs_sb
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]
    lse_list = [jnp.zeros((H_pad, 128), dtype=jnp.float32) for _ in range(sb_per_tile)]

    def _qk_prep(p: int, buf_slot: int) -> None:
        c0 = p * 128
        for hi in (0, 1):
            r0 = hi * 64
            gq = gqt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    qh = qgkv_t_buf[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                    q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (qh * rq * gq).astype(
                        jnp.bfloat16
                    )

        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            gk = gkt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    kh = qgkv_t_buf[2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                    k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (kh * rk * gk).astype(
                        jnp.bfloat16
                    )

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

    for sb in range(sb_per_tile):
        lse_out[sb, l_loc, :, :] = lse_list[sb]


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
    q_read_slot: int,        # index in qar_t_r [13, W, 128]
    logit_row: int,          # row in logits_cache [n_c, 8, m_tile] (0..7)
    qar_t_r,                 # VMEM [13, W, 128] bf16
    g_t_ref,                 # VMEM [2, W, 128] or [W, 128] bf16
    g_layer: int | None,
    rstd_cache,
    logits_cache,
    xin_t_buf,               # VMEM [W, m_tile] f32
    ln_t_buf,                # VMEM [W, m_tile] bf16 or None
    meta_t_buf,              # VMEM [meta_slots, 8, m_tile] f32
    *,
    W: int,
    sb_per_tile: int,
    eps: float,
) -> None:
    """Zero-XLU No-3D Block-AttnRes + Pre-Norm Recomp (skips M==1 xin_t_buf write, hoists gh)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    for sb in range(sb_per_tile):
        s0 = sb * 128
        if M == 1:
            cid0 = cache_ids[0]
            if cid0 is not None and rstd_cache is not None:
                meta_t_buf[0, :, s0 : s0 + 128] = rstd_cache[cid0, :, s0 : s0 + 128]
            else:
                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for c0 in range(0, W, 64):
                    xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    acc8 = acc8 + _sum8(xh * xh)
                rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
                meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))
        else:
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    sq_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    dot_acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                    for c0 in range(0, W, 64):
                        xh = src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                        qh = qar_t_r[q_read_slot, c0 : c0 + 64, :].astype(jnp.float32)
                        sq_acc8 = sq_acc8 + _sum8(xh * xh)
                        dot_acc8 = dot_acc8 + _sum8(xh * qh)
                    rk1 = lax.rsqrt(jnp.sum(sq_acc8, axis=0, keepdims=True) * inv_w + eps)
                    lk1 = jnp.sum(dot_acc8, axis=0, keepdims=True) * rk1
                    rk8 = jnp.broadcast_to(rk1, (8, 128))
                else:
                    rk8 = rstd_cache[cid, :, s0 : s0 + 128]
                    lk1 = logits_cache[cid, :, s0 : s0 + 128][logit_row : logit_row + 1, :]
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

    # Hoist `gh` across all SBs AND maximize store-to-load distance on `xin_t_buf` (kills RAW stall!)
    if ln_t_buf is not None:
        for c0 in range(0, W, 64):
            if g_layer is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            for sb in range(sb_per_tile):
                s0 = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s0 : s0 + 128]
                if M == 1:
                    xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                else:
                    xm = xin_t_buf[c0 : c0 + 64, s0 : s0 + 128]
                ln_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa1 * gh).astype(jnp.bfloat16)


def _ar_rmsnorm_bwd_accum_tile(
    src_refs: tuple,         # M VMEM [W, m_tile] bf16 refs
    d_dsts: tuple,           # M tuples of (dst_acc_ref [W, m_tile] f32, init_src, out_bf16_ref)
    qar_t_r,                 # VMEM [13, W, 128] bf16
    q_read_slot: int,        # index in qar_t_r (0..12)
    dq_slot: int,            # index in dqar_t_acc
    g_t_ref,                 # VMEM [2, W, 128] or [W, 128] bf16
    g_slot: int | None,
    dln_t_buf,               # VMEM [W, m_tile] f32
    xin_t_buf,               # VMEM [W, m_tile] f32
    meta_t_buf,              # VMEM [rpa2_slot + 1, 8, m_tile] f32
    rpa2_slot: int,          # dedicated slot in meta_t_buf holding rpa1^2 * dot_pa1
    dqar_t_acc,              # VMEM [n_q_local, W, 128] f32
    dg_t_acc,                # VMEM [2, W, 128] or [W, 128] f32
    *,
    W: int,
    sb_per_tile: int,
    transpose_out_m1=None,   # optional BF16 [m_tile, W] exit ref for M==1 (L0a)
) -> None:
    """Zero-`dxin_t_128` Register-Accumulated RMSNorm + Block-AttnRes Bwd (peak <= 26 VREGs!).

    Pass 1 (`c0` outer, step 32): accumulates `dg_acc` in registers across ALL `sb_per_tile` SBs
    and issues ONE VMEM RMW to `dg_t_acc` per tile (eliminating `dg` RAW stalls & 75% of RMWs).
    Pass 2 (`M > 1`, `sb` outer): computes `da_raw` & softmax backward scalars without writing
    `dxin_t_128` (`0` FP32 VSTs for `dx`).
    Pass 3 (`M > 1`, `c0` outer, step 32): accumulates `dq_acc` in registers across ALL SBs &
    sources and issues ONE VMEM RMW to `dqar_t_acc` per tile (eliminating `dqar` RAW stalls),
    supporting fused entry `init_src` (BF16 ref / `"zero"`) and fused exit `out_bf16_ref`.
    """
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    # Pass 1: `c0` outer (step 64 -> 6 chunks, peak <= 28 VREGs!), register-accum `dg_acc`!
    dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_per_tile)]
    for c0 in range(0, W, 64):
        dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        for sb in range(sb_per_tile):
            s_abs = sb * 128
            rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
            if M == 1:
                xh = src_refs[0][c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
            else:
                xh = xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128]
            xu = xh * rpa1
            p = dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * xu
            dg_acc = dg_acc + p
            if g_slot is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            dot_acc8[sb] = dot_acc8[sb] + _sum8(p * gh)
        if g_slot is None:
            dg_t_acc[c0 : c0 + 64, :] = dg_t_acc[c0 : c0 + 64, :] + dg_acc
        else:
            dg_t_acc[g_slot, c0 : c0 + 64, :] = dg_t_acc[g_slot, c0 : c0 + 64, :] + dg_acc

    for sb in range(sb_per_tile):
        s_abs = sb * 128
        rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
        dot_pa1 = jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * inv_w
        rpa2_dot = (rpa1 * rpa1) * dot_pa1
        meta_t_buf[rpa2_slot, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa2_dot, (8, 128))

    if M == 1:
        dst_ref, init_src, out_bf16 = d_dsts[0]
        if transpose_out_m1 is not None:
            for sb in range(sb_per_tile):
                s_abs = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                for c0 in range(0, W, 128):
                    halves = []
                    for h_off in (0, 64):
                        ch = c0 + h_off
                        if g_slot is None:
                            gh = g_t_ref[ch : ch + 64, :].astype(jnp.float32)
                        else:
                            gh = g_t_ref[g_slot, ch : ch + 64, :].astype(jnp.float32)
                        t = (dln_t_buf[ch : ch + 64, s_abs : s_abs + 128] * gh) * rpa1
                        xh = src_refs[0][ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32)
                        dx = t - xh * rpa2_dot
                        if isinstance(init_src, str):
                            res = dx
                        elif init_src is None:
                            res = dst_ref[ch : ch + 64, s_abs : s_abs + 128] + dx
                        else:
                            res = init_src[ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32) + dx
                        halves.append(res.astype(jnp.bfloat16))
                    transpose_out_m1[s_abs : s_abs + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(halves, axis=0), 0, 1
                    )
            return

        for c0 in range(0, W, 64):
            if g_slot is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            for sb in range(sb_per_tile):
                s_abs = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                t = (dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh) * rpa1
                xh = src_refs[0][c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                dx = t - xh * rpa2_dot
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
        return

    # Pass 2 (M > 1): d_alpha_k + softmax backward scalars with ZERO `dxin_t_128` stores!
    for sb in range(sb_per_tile):
        s_abs = sb * 128
        rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
        rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
        da_raw = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(M)]
        for c0 in range(0, W, 64):
            if g_slot is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            t = (dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh) * rpa1
            dx = t - xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * rpa2_dot
            for k in range(M):
                xk = src_refs[k][c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                da_raw[k] = da_raw[k] + _sum8(dx * xk)

        d_alphas = [jnp.sum(da_raw[k], axis=0, keepdims=True) for k in range(M)]
        a_l = [meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128] for k in range(M)]
        s_da = sum(a_l[k] * d_alphas[k] for k in range(M))
        for k in range(M):
            rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
            lk = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
            dl = a_l[k] * (d_alphas[k] - s_da)
            meta_t_buf[1 + k, :, s_abs : s_abs + 128] = jnp.broadcast_to(dl * rk, (8, 128))
            meta_t_buf[1 + M + k, :, s_abs : s_abs + 128] = jnp.broadcast_to(dl * lk * (rk * rk) * inv_w, (8, 128))

    # Pass 3 (M > 1): `c0` outer (step 64 -> 6 chunks, peak <= 25 VREGs!), register-accum `dqar`!
    for c0 in range(0, W, 64):
        dq_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        for sb in range(sb_per_tile):
            s_abs = sb * 128
            rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
            rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
            if g_slot is None:
                gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            else:
                gh = g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            dx = (dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh) * rpa1 - (
                xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * rpa2_dot
            )
            for k in range(M):
                dst_ref, init_src, out_bf16 = d_dsts[k]
                ak = meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128]
                dl_rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
                ck = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
                xk = src_refs[k][c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                dq_acc = dq_acc + xk * dl_rk
                d_s = dx * ak - xk * ck
                if not isinstance(init_src, str):
                    if init_src is None:
                        d_s = dst_ref[c0 : c0 + 64, s_abs : s_abs + 128] + d_s
                    else:
                        d_s = init_src[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32) + d_s
                qh = qar_t_r[q_read_slot, c0 : c0 + 64, :].astype(jnp.float32)
                res = d_s + qh * dl_rk
                if out_bf16 is not None:
                    out_bf16[c0 : c0 + 64, s_abs : s_abs + 128] = res.astype(jnp.bfloat16)
                else:
                    dst_ref[c0 : c0 + 64, s_abs : s_abs + 128] = res
        dqar_t_acc[dq_slot, c0 : c0 + 64, :] = dqar_t_acc[dq_slot, c0 : c0 + 64, :] + dq_acc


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
            da = dact_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            dgu_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (da * u_dsilu).astype(jnp.bfloat16)
            dgu_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128] = (da * silu_g).astype(jnp.bfloat16)


def _ffn_bwd_sublayer_tile(
    src_refs: tuple,
    cache_ids: tuple,
    d_dsts: tuple,
    dcur_t_acc,          # VMEM [W, m_tile] f32
    l_loc: int,
    q_read_slot: int,
    logit_row: int,
    dq_slot: int,
    qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r,
    dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
    rstd_cache, logits_cache,
    xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot: int,
    big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
    *,
    W: int,
    F: int,
    sb_per_tile: int,
    eps: float,
    dy_src_bf16=None,    # optional direct BF16 boundary ref (skips dcur -> dy copy!)
) -> None:
    """Full-512 Pure-NT FFN Sublayer Bwd (inline weights, BF16 dact_t_buf, optional direct dy)."""
    if dy_src_bf16 is None:
        _copy_t_tile(dcur_t_acc, dy_t_buf, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.bfloat16)
        dy_ref = dy_t_buf
    else:
        dy_ref = dy_src_bf16

    _ar_rmsnorm_recomp_tile(
        src_refs, cache_ids, q_read_slot, logit_row, qar_t_r, gpf_t_r, l_loc,
        rstd_cache, logits_cache, xin_t_buf, ln_t_buf, meta_t_buf,
        W=W, sb_per_tile=sb_per_tile, eps=eps,
    )

    big_a_buf[0 : 2 * F, :] = lax.dot_general(
        wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dact_t_buf[...] = lax.dot_general(
        wdn_t_r[l_loc, :, :], dy_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)

    _swiglu_bwd_tile(big_a_buf, dact_t_buf, act_t_buf, big_b_buf, F=F, sb_per_tile=sb_per_tile)

    dln_t_buf[...] = lax.dot_general(
        wgu_t_r[l_loc, :, :], big_b_buf[0 : 2 * F, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
        dy_ref[...], act_t_buf[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )
    dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...], big_b_buf[0 : 2 * F, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )

    _ar_rmsnorm_bwd_accum_tile(
        src_refs, d_dsts, qar_t_r, q_read_slot, dq_slot, gpf_t_r, l_loc,
        dln_t_buf, xin_t_buf, meta_t_buf, rpa2_slot, dqar_t_acc, dgpf_t_acc,
        W=W, sb_per_tile=sb_per_tile,
    )


def _attn_bwd_sublayer_tile(
    src_refs: tuple,
    cache_ids: tuple,
    d_dsts: tuple,
    dcur_t_acc,          # VMEM [W, m_tile] f32
    lse_r,               # in [sb_per_tile, n_lse_layers, H_pad, 128] f32
    l_loc: int,
    lse_layer: int,
    q_read_slot: int,
    logit_row: int,
    dq_slot: int,
    qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
    dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
    rstd_cache, logits_cache,
    xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot: int,
    big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
    q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf,
    *,
    W: int,
    H: int,
    sb_per_tile: int,
    n_pairs_sb: int,
    eps: float,
    transpose_out_m1=None,
) -> None:
    """Full-512 2-Slot Pipelined Attention Bwd (zero `pTf_buf`, zero `qu_buf`/`ku_buf`, 1-pass QK-norm)."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E

    _copy_t_tile(dcur_t_acc, dy_t_buf, W=W, sb_per_tile=sb_per_tile, cast_dtype=jnp.bfloat16)

    _ar_rmsnorm_recomp_tile(
        src_refs, cache_ids, q_read_slot, logit_row, qar_t_r, gpa_t_r, l_loc,
        rstd_cache, logits_cache, xin_t_buf, ln_t_buf, meta_t_buf,
        W=W, sb_per_tile=sb_per_tile, eps=eps,
    )

    big_a_buf[0 : 4 * W, :] = lax.dot_general(
        wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)
    dog_t_buf[...] = lax.dot_general(
        wo_t_r[l_loc, :, :], dy_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    ).astype(jnp.bfloat16)

    def _p_qk(p: int, buf_slot: int) -> None:
        c0 = p * 128
        for hi in (0, 1):
            r0 = hi * 64
            c_h = c0 + r0
            gq = gqt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    qh = big_a_buf[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                    r_slot = (sb_i * 2 + hi) * 8
                    r_buf[idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rq, (8, 128))
                    q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (qh * rq * gq).astype(
                        jnp.bfloat16
                    )

        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            c_h = c0 + r0
            gk = gkt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    kh = big_a_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                    r_slot = (4 + sb_i * 2 + hi) * 8
                    r_buf[idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rk, (8, 128))
                    k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (kh * rk * gk).astype(
                        jnp.bfloat16
                    )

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
                lse_row = lse_r[sb_idx, lse_layer, :, :][h_idx : h_idx + 1, :]
                st = s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2 + bht_r[l_loc, h_idx, :, :]
                pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = jnp.exp2(st - lse_row).astype(jnp.bfloat16)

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

        # Read BF16 pT_buf directly and overwrite in-place with dS_T (deletes FP32 pTf_buf!)
        for h_off, h_idx, d_base in ((0, h0, 0), (128, h1, 8)):
            for half in (0, 64):
                ds_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for pi in range(n_pairs_sb):
                    idx = buf_slot * n_pairs_sb + pi
                    for sb_off, d_off in ((0, 0), (128, 16)):
                        d1 = D_buf[idx, d_base + d_off : d_base + d_off + 1, :]
                        p_h = pT_buf[idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128].astype(jnp.float32)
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
        # Single-pass QK-RMSNorm Bwd: recomputes qu/ku = big_a_buf * rq/rk (deletes qu_buf/ku_buf!)
        for hi in (0, 1):
            r0 = hi * 64
            c_h = c0 + r0
            dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    r_slot = (sb_i * 2 + hi) * 8
                    rq1 = r_buf[idx, r_slot : r_slot + 1, :]
                    qu = big_a_buf[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32) * rq1
                    dqn = s_buf[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128]
                    dg_acc = dg_acc + dqn * qu
                    dqx = dqn * gqt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
                    qdot = jnp.sum(_sum8(dqx * qu), axis=0, keepdims=True) * inv64
                    big_b_buf[c_h : c_h + 64, s_abs : s_abs + 128] = ((dqx - qu * qdot) * rq1).astype(jnp.bfloat16)
            dgqt_acc[l_loc, c_h : c_h + 64, :] = dgqt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            c_h = c0 + r0
            dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    r_slot = (4 + sb_i * 2 + hi) * 8
                    rk1 = r_buf[idx, r_slot : r_slot + 1, :]
                    ku = big_a_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(jnp.float32) * rk1
                    dkn = dv_buf[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128]
                    dg_acc = dg_acc + dkn * ku
                    dkx = dkn * gkt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
                    kdot = jnp.sum(_sum8(dkx * ku), axis=0, keepdims=True) * inv64
                    big_b_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128] = (
                        (dkx - ku * kdot) * rk1
                    ).astype(jnp.bfloat16)
            dgkt_acc[l_loc, c_h : c_h + 64, :] = dgkt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

    if n_pairs == 3:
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

    dln_t_buf[...] = lax.dot_general(
        wqgkv_t_r[l_loc, :, :], big_b_buf[0 : 4 * W, :], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...], big_b_buf[0 : 4 * W, :], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
    )

    _ar_rmsnorm_bwd_accum_tile(
        src_refs, d_dsts, qar_t_r, q_read_slot, dq_slot, gpa_t_r, l_loc,
        dln_t_buf, xin_t_buf, meta_t_buf, rpa2_slot, dqar_t_acc, dgpa_t_acc,
        W=W, sb_per_tile=sb_per_tile, transpose_out_m1=transpose_out_m1,
    )


# Stage 0 Forward (L0..L2) & Stage 1 Forward (L3..L5 + sub_fin + final_norm)

def _stage0_fwd_pallas(
    r0_tiled: jax.Array,  # [n_tiles, m_tile, W] bf16
    wqgkv_all, wo_all, wgu_all, wdn_all, gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, bht_all,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    n_tiles, m_tile, W = r0_tiled.shape
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    big_w = max(2 * F, 4 * W)

    def _kernel(
        r0_ref, wqgkv_r, wo_r, wgu_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, bht_r,
        r0_t_out, r1_t_out, r2_t_out, r3_t_out, r4_t_out, r5_t_out, r6_t_out, lse_out,
        rstd_cache, logits_cache,
        ln_t_buf, ag_t_buf, big_t_buf, act_t_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        @pl.when(pl.program_id(0) == 0)
        def _init():
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, None, n_slots)

        # Transpose input [m_tile, W] directly into r0_t_out [W, m_tile] (zero scratch copy!)
        for sb in range(sb_per_tile):
            s0 = sb * 128
            for c in range(0, W, 128):
                r0_t_out[c : c + 128, s0 : s0 + 128] = jnp.swapaxes(r0_ref[s0 : s0 + 128, c : c + 128], 0, 1)

        _cache_rstd_logits_tile(
            r0_t_out, qar_mat_r, rstd_cache, logits_cache, 0,
            W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=False, save_rstd=True,
        )

        # Direct output-ref writes eliminate ALL 6 `_store_t_to_sub256` bounce-copies + 3 scratch bufs!
        # (srcs_a, cids_a, skip_src_a, out_a, srcs_f, cids_f, out_f, cache_r4_after)
        sched = (
            ((r0_t_out,), (0,), None, r1_t_out,
             (r0_t_out, r1_t_out), (0, None), r2_t_out, False),
            ((r0_t_out, r2_t_out), (0, None), r2_t_out, r3_t_out,
             (r0_t_out, r3_t_out), (0, None), r4_t_out, True),
            ((r0_t_out, r4_t_out), (0, 1), None, r5_t_out,
             (r0_t_out, r4_t_out, r5_t_out), (0, 1, None), r6_t_out, False),
        )

        for l_loc in range(3):
            srcs_a, cids_a, skip_src_a, out_a, srcs_f, cids_f, out_f, cache_r4 = sched[l_loc]

            _ar_rmsnorm_fwd_tile(
                srcs_a, cids_a, 2 * l_loc, qar_t_r, gpa_t_r, l_loc,
                rstd_cache, logits_cache, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 4 * W, :] = lax.dot_general(
                wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            _attn_paired_fwd(
                big_t_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf, lse_out,
                q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            if skip_src_a is not None:
                out_a[...] = (
                    skip_src_a[...].astype(jnp.float32)
                    + lax.dot_general(
                        wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    )
                ).astype(jnp.bfloat16)
            else:
                out_a[...] = lax.dot_general(
                    wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

            _ar_rmsnorm_fwd_tile(
                srcs_f, cids_f, 2 * l_loc + 1, qar_t_r, gpf_t_r, l_loc,
                rstd_cache, logits_cache, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 2 * F, :] = lax.dot_general(
                wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _swiglu_fwd_tile(big_t_buf, act_t_buf, F=F, sb_per_tile=sb_per_tile)
            out_f[...] = (
                out_a[...].astype(jnp.float32)
                + lax.dot_general(
                    wdn_r[l_loc, :, :], act_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            ).astype(jnp.bfloat16)

            if cache_r4:
                _cache_rstd_logits_tile(
                    r4_t_out, qar_mat_r, None, logits_cache, 1,
                    W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=False, save_rstd=False,
                )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_bvt_s0_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, sb_per_tile, 3, H_pad, 128), jnp.float32),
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
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((1, 8, m_tile), jnp.float32),             # rstd_cache (r0 only)
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_t_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot)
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
        r0_tiled,
        wqgkv_all, wo_all, wgu_all, wdn_all,
        gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, bht_all,
    )


def _stage1_fwd_pallas(
    r0_t_tiled, r4_t_tiled, r6_t_tiled,
    wqgkv_all, wo_all, wgu_all, wdn_all, gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, gfin_t, bht_all,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    n_tiles, W, m_tile = r0_t_tiled.shape
    assert m_tile == sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    big_w = max(2 * F, 4 * W)

    def _kernel(
        r0_t_ref, r4_t_ref, r6_t_ref,
        wqgkv_r, wo_r, wgu_r, wdn_r, gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar16_r, gfin_t_r, bht_r,
        r7_t_out, r8_t_out, r9_t_out, r10_t_out, r11_t_out, r12_t_out, enc_out, lse_out,
        logits_cache,
        ln_t_buf, ag_t_buf, big_t_buf, act_t_buf,
        q_mat, k_mat, v_mat, s_buf, pT_buf,
    ):
        @pl.when(pl.program_id(0) == 0)
        def _init():
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, None, n_slots)

        # Consume r0_t_ref, r4_t_ref, r6_t_ref directly (zero _load_sub256_to_t copies!)
        _cache_rstd_logits_tile(
            r0_t_ref, qar16_r, None, logits_cache, 0,
            W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=True, save_rstd=False,
        )
        _cache_rstd_logits_tile(
            r4_t_ref, qar16_r, None, logits_cache, 1,
            W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=True, save_rstd=False,
        )

        # Direct output-ref writes eliminate ALL 6 `_store_t_to_sub256` bounce-copies + 4 scratch bufs!
        sched = (
            ((r0_t_ref, r4_t_ref, r6_t_ref), (0, 1, None), r6_t_ref, r7_t_out,
             (r0_t_ref, r4_t_ref, r7_t_out), (0, 1, None), r8_t_out, True),
            ((r0_t_ref, r4_t_ref, r8_t_out), (0, 1, 2), None, r9_t_out,
             (r0_t_ref, r4_t_ref, r8_t_out, r9_t_out), (0, 1, 2, None), r10_t_out, False),
            ((r0_t_ref, r4_t_ref, r8_t_out, r10_t_out), (0, 1, 2, None), r10_t_out, r11_t_out,
             (r0_t_ref, r4_t_ref, r8_t_out, r11_t_out), (0, 1, 2, None), r12_t_out, False),
        )

        for l_loc in range(3):
            sub_a = 6 + 2 * l_loc
            sub_f = 7 + 2 * l_loc
            srcs_a, cids_a, skip_src_a, out_a, srcs_f, cids_f, out_f, cache_r8 = sched[l_loc]

            _ar_rmsnorm_fwd_tile(
                srcs_a, cids_a, sub_a, qar_t_r, gpa_t_r, l_loc,
                None, logits_cache, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 4 * W, :] = lax.dot_general(
                wqgkv_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)

            _attn_paired_fwd(
                big_t_buf, gqt_r, gkt_r, bht_r, l_loc, ag_t_buf, lse_out,
                q_mat, k_mat, v_mat, s_buf, pT_buf, W=W, H=H, H_pad=H_pad, n_pairs_sb=n_pairs_sb, eps=eps,
            )
            if skip_src_a is not None:
                out_a[...] = (
                    skip_src_a[...].astype(jnp.float32)
                    + lax.dot_general(
                        wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                    )
                ).astype(jnp.bfloat16)
            else:
                out_a[...] = lax.dot_general(
                    wo_r[l_loc, :, :], ag_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                ).astype(jnp.bfloat16)

            _ar_rmsnorm_fwd_tile(
                srcs_f, cids_f, sub_f, qar_t_r, gpf_t_r, l_loc,
                None, logits_cache, ln_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
            )
            big_t_buf[0 : 2 * F, :] = lax.dot_general(
                wgu_r[l_loc, :, :], ln_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            ).astype(jnp.bfloat16)
            _swiglu_fwd_tile(big_t_buf, act_t_buf, F=F, sb_per_tile=sb_per_tile)
            out_f[...] = (
                out_a[...].astype(jnp.float32)
                + lax.dot_general(
                    wdn_r[l_loc, :, :], act_t_buf[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
                )
            ).astype(jnp.bfloat16)

            if cache_r8:
                _cache_rstd_logits_tile(
                    r8_t_out, qar16_r, None, logits_cache, 2,
                    W=W, sb_per_tile=sb_per_tile, eps=eps, double_rstd_rows=True, save_rstd=False,
                )

        # Fused sub_fin (sub=12) + final_norm + exit transpose directly into enc_out (bypasses ln_t_buf!)
        _ar_rmsnorm_fwd_tile(
            (r0_t_ref, r4_t_ref, r8_t_out, r12_t_out), (0, 1, 2, None), 12, qar_t_r, gfin_t_r, None,
            None, logits_cache, enc_out, W=W, sb_per_tile=sb_per_tile, eps=eps, transpose_out=True,
        )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name="hydra_bvt_s1_fwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, sb_per_tile, 3, H_pad, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((3, 4 * W, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, 2 * F, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, F), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((3, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((16, W), lambda i: (0, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((3, H, 128, 128), lambda i: (1, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0)),
        ),
        scratch_shapes=(
            pltpu.VMEM((3, 16, m_tile), jnp.float32),            # logits_cache
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_t_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf (2-slot)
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
        r0_t_tiled, r4_t_tiled, r6_t_tiled,
        wqgkv_all, wo_all, wgu_all, wdn_all,
        gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, gfin_t, bht_all,
    )


# 3x2L Backward at FULL m_tile_bwd = 512 (s2: L5..L4+fin, s1: L3..L2, s0: L1..L0)

def _stage2_bwd_pallas(
    r0_t_tiled, r4_t_tiled, r8_t_tiled, r9_t_tiled, r10_t_tiled, r11_t_tiled, r12_t_tiled,
    d_enc_tiled, lse_345,
    wqgkv_all, wqgkv_t_all, wo_t_all, wgu_all, wgu_t_all, wdn_t_all,
    gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, gfin_t, bht_all,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    """BWD Stage 2 (sub_fin + L5..L4) at FULL m_tile=512 (explicit VMEM ~58.7 MiB < 72 MiB)."""
    n_tiles, W, m_tile = r0_t_tiled.shape
    assert m_tile == sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = lse_345.shape[3]
    big_w = max(2 * F, 4 * W)
    rpa2_slot = 13

    def _bwd_kernel(
        r0_t_r, r4_t_r, r8_t_r, r9_t_r, r10_t_r, r11_t_r, r12_t_r,
        denc_r, lse_r,
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r,
        gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, gfin_t_r, bht_r,
        dr0_t_out, dr4_t_out, dr8_t_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_t_out, dgqt_out, dgkt_out, dgpf_t_out, dqar_t_out, dgfin_t_out, dssum_out,
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_t_acc, dgqt_acc, dgkt_acc, dgpf_t_acc, dqar_t_acc, dgfin_t_acc, dssum_acc,
        dr0_t_acc, dr4_t_acc, dr8_t_acc, dcur_t_acc,
        rstd_cache, logits_cache,
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf,
        big_a_buf, big_b_buf, act_t_buf, dact_t_buf, ag_t_buf, dog_t_buf,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf,
        r_buf, D_buf, dma_sems,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((2, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((2, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((2, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((2, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((5, W, 128), dtype=jnp.float32)
            dgfin_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((2, H, 128, 128), dtype=jnp.float32)
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots)

        # qar_mat_r holds rows 8..15 (q8..q12 at logit_row 0..4)
        _cache_rstd_logits_tile(
            r0_t_r, qar_mat_r, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_r, qar_mat_r, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r8_t_r, qar_mat_r, rstd_cache, logits_cache, 2, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # Fused 117/128 pad-mask + transpose d_enc -> dln_t_buf
        tok_ok_64_f = (
            jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (64, 128)) < 117
        ).astype(jnp.float32)
        for sb in range(sb_per_tile):
            s0 = sb * 128
            for c in range(0, W, 128):
                de_bf = jnp.swapaxes(denc_r[s0 : s0 + 128, c : c + 128], 0, 1)
                dln_t_buf[c : c + 64, s0 : s0 + 128] = de_bf[0:64, :].astype(jnp.float32) * tok_ok_64_f
                dln_t_buf[c + 64 : c + 128, s0 : s0 + 128] = de_bf[64:128, :].astype(jnp.float32) * tok_ok_64_f

        # 0. Fused sub_fin (sub=12, logit_row=4, dq_slot=4) + final_norm backward
        _ar_rmsnorm_recomp_tile(
            (r0_t_r, r4_t_r, r8_t_r, r12_t_r), (0, 1, 2, None), 12, 4, qar_t_r, gfin_t_r, None,
            rstd_cache, logits_cache, xin_t_buf, None, meta_t_buf, W=W, sb_per_tile=sb_per_tile, eps=eps,
        )
        _ar_rmsnorm_bwd_accum_tile(
            (r0_t_r, r4_t_r, r8_t_r, r12_t_r),
            ((dr0_t_acc, "zero", None), (dr4_t_acc, "zero", None), (dr8_t_acc, "zero", None), (dcur_t_acc, "zero", None)),
            qar_t_r, 12, 4, gfin_t_r, None,
            dln_t_buf, xin_t_buf, meta_t_buf, rpa2_slot, dqar_t_acc, dgfin_t_acc,
            W=W, sb_per_tile=sb_per_tile,
        )

        # 1. Layer 5 (l_loc=1, lse_layer=2): L5f (sub=11) -> L5a (sub=10)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r, r11_t_r), (0, 1, 2, None),
            ((dr0_t_acc, None, None), (dr4_t_acc, None, None), (dr8_t_acc, None, None), (dcur_t_acc, None, None)),
            dcur_t_acc, 1, 11, 3, 3,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r, r10_t_r), (0, 1, 2, None),
            ((dr0_t_acc, None, None), (dr4_t_acc, None, None), (dr8_t_acc, None, None), (dcur_t_acc, None, None)),
            dcur_t_acc, lse_r, 1, 2, 10, 2, 2,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # 2. Layer 4 (l_loc=0, lse_layer=1): L4f (sub=9) -> L4a (sub=8, skip=False, FUSED EXIT!)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r, r9_t_r), (0, 1, 2, None),
            ((dr0_t_acc, None, None), (dr4_t_acc, None, None), (dr8_t_acc, None, None), (dcur_t_acc, None, None)),
            dcur_t_acc, 0, 9, 1, 1,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r8_t_r), (0, 1, 2),
            ((dr0_t_acc, None, dr0_t_out), (dr4_t_acc, None, dr4_t_out), (dr8_t_acc, None, dr8_t_out)),
            dcur_t_acc, lse_r, 0, 1, 8, 0, 0,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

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
        name="hydra_bvt_s2_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((2, W, 4 * W), jnp.float32),
            jax.ShapeDtypeStruct((2, W, W), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 2 * F), jnp.float32),
            jax.ShapeDtypeStruct((2, W, F), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((5, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, H, 128, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            *[pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)) for _ in range(7)],
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((2, 4 * W, W), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, W, 4 * W), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, W, W), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, 2 * F, W), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, W, 2 * F), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, F, W), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (2, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (2, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (1, 0)),
            pl.BlockSpec((W, 128), lambda i: (0, 0)),
            pl.BlockSpec((2, H, 128, 128), lambda i: (2, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(11)],
        ),
        scratch_shapes=(
            pltpu.VMEM((2, W, 4 * W), jnp.float32),
            pltpu.VMEM((2, W, W), jnp.float32),
            pltpu.VMEM((2, W, 2 * F), jnp.float32),
            pltpu.VMEM((2, W, F), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((5, W, 128), jnp.float32),
            pltpu.VMEM((W, 128), jnp.float32),
            pltpu.VMEM((2, H, 128, 128), jnp.float32),
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr0_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr4_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr8_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dcur_t_acc
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((3, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((W, m_tile), jnp.float32),                # xin_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dy_t_buf
            pltpu.VMEM((W, m_tile), jnp.float32),                # dln_t_buf
            pltpu.VMEM((14, 8, m_tile), jnp.float32),            # meta_t_buf (M<=4 + rpa2_dot)
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_a_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_b_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # dact_t_buf (bf16)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dog_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # do_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # dv_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf
            pltpu.VMEM((n_slots, 64, 128), jnp.float32),         # r_buf
            pltpu.VMEM((n_slots, 32, 128), jnp.float32),         # D_buf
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
        r0_t_tiled, r4_t_tiled, r8_t_tiled, r9_t_tiled, r10_t_tiled, r11_t_tiled, r12_t_tiled,
        d_enc_tiled, lse_345,
        wqgkv_all, wqgkv_t_all, wo_t_all, wgu_all, wgu_t_all, wdn_t_all,
        gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, gfin_t, bht_all,
    )


def _stage1_bwd_pallas(
    r0_t_tiled, r4_t_tiled, r5_t_tiled, r6_t_tiled, r7_t_tiled,
    dr0_s2_t_tiled, dr4_s2_t_tiled, dr8_s2_t_tiled, lse_012, lse_345,
    wqgkv_all, wqgkv_t_all, wo_t_all, wgu_all, wgu_t_all, wdn_t_all,
    gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, bht_all,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    """BWD Stage 1 (L3..L2) at FULL m_tile=512 (explicit VMEM ~56.3 MiB < 72 MiB)."""
    n_tiles, W, m_tile = r0_t_tiled.shape
    assert m_tile == sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = lse_012.shape[3]
    big_w = max(2 * F, 4 * W)
    rpa2_slot = 10

    def _bwd_kernel(
        r0_t_r, r4_t_r, r5_t_r, r6_t_r, r7_t_r,
        dr0_s2_t_r, dr4_s2_t_r, dr8_s2_t_r, lse_2_r, lse_3_r,
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r,
        gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, bht_r,
        dr0_t_out, dr4_t_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_t_out, dgqt_out, dgkt_out, dgpf_t_out, dqar_t_out, dssum_out,
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_t_acc, dgqt_acc, dgkt_acc, dgpf_t_acc, dqar_t_acc, dssum_acc,
        dr0_t_acc, dr4_t_acc, dcur_t_acc,
        rstd_cache, logits_cache,
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf,
        big_a_buf, big_b_buf, act_t_buf, dact_t_buf, ag_t_buf, dog_t_buf,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf,
        r_buf, D_buf, dma_sems,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((2, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((2, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((2, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((2, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((4, W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((2, H, 128, 128), dtype=jnp.float32)
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots)

        # qar_mat_r holds rows 0..7 (q4..q7 at logit_row 4..7)
        _cache_rstd_logits_tile(
            r0_t_r, qar_mat_r, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )
        _cache_rstd_logits_tile(
            r4_t_r, qar_mat_r, rstd_cache, logits_cache, 1, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # 1. Layer 3 (l_loc=1): L3f (sub=7, FUSED ENTRY!) -> L3a (sub=6)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r7_t_r), (0, 1, None),
            ((dr0_t_acc, dr0_s2_t_r, None), (dr4_t_acc, dr4_s2_t_r, None), (dcur_t_acc, dr8_s2_t_r, None)),
            dcur_t_acc, 1, 7, 7, 3,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps, dy_src_bf16=dr8_s2_t_r,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r6_t_r), (0, 1, None),
            ((dr0_t_acc, None, None), (dr4_t_acc, None, None), (dcur_t_acc, None, None)),
            dcur_t_acc, lse_3_r, 1, 0, 6, 6, 2,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # 2. Layer 2 (l_loc=0): L2f (sub=5) -> L2a (sub=4, skip=False, FUSED EXIT!)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r, r5_t_r), (0, 1, None),
            ((dr0_t_acc, None, None), (dr4_t_acc, None, None), (dcur_t_acc, None, None)),
            dcur_t_acc, 0, 5, 5, 1,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r4_t_r), (0, 1),
            ((dr0_t_acc, None, dr0_t_out), (dr4_t_acc, None, dr4_t_out)),
            dcur_t_acc, lse_2_r, 0, 0, 4, 4, 0,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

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
        name="hydra_bvt_s1_bwd",
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_tiles, W, m_tile), jnp.bfloat16),
            jax.ShapeDtypeStruct((2, W, 4 * W), jnp.float32),
            jax.ShapeDtypeStruct((2, W, W), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 2 * F), jnp.float32),
            jax.ShapeDtypeStruct((2, W, F), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((4, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, H, 128, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            *[pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)) for _ in range(8)],
            pl.BlockSpec((None, sb_per_tile, 1, H_pad, 128), lambda i: (i, 0, 2, 0, 0)),
            pl.BlockSpec((None, sb_per_tile, 1, H_pad, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((2, 4 * W, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, W, 4 * W), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, W, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, 2 * F, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, W, 2 * F), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, F, W), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (1, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2, H, 128, 128), lambda i: (1, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(10)],
        ),
        scratch_shapes=(
            pltpu.VMEM((2, W, 4 * W), jnp.float32),
            pltpu.VMEM((2, W, W), jnp.float32),
            pltpu.VMEM((2, W, 2 * F), jnp.float32),
            pltpu.VMEM((2, W, F), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((4, W, 128), jnp.float32),
            pltpu.VMEM((2, H, 128, 128), jnp.float32),
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr0_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr4_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dcur_t_acc
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((2, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((W, m_tile), jnp.float32),                # xin_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dy_t_buf
            pltpu.VMEM((W, m_tile), jnp.float32),                # dln_t_buf
            pltpu.VMEM((11, 8, m_tile), jnp.float32),            # meta_t_buf (M<=3 + rpa2_dot)
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_a_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_b_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # dact_t_buf (bf16)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dog_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # do_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # dv_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf
            pltpu.VMEM((n_slots, 64, 128), jnp.float32),         # r_buf
            pltpu.VMEM((n_slots, 32, 128), jnp.float32),         # D_buf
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
        r0_t_tiled, r4_t_tiled, r5_t_tiled, r6_t_tiled, r7_t_tiled,
        dr0_s2_t_tiled, dr4_s2_t_tiled, dr8_s2_t_tiled, lse_012, lse_345,
        wqgkv_all, wqgkv_t_all, wo_t_all, wgu_all, wgu_t_all, wdn_t_all,
        gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, bht_all,
    )


def _stage0_bwd_pallas(
    r0_t_tiled, r1_t_tiled, r2_t_tiled, r3_t_tiled,
    dr0_s1_t_tiled, dr4_s1_t_tiled, lse_012,
    wqgkv_all, wqgkv_t_all, wo_t_all, wgu_all, wgu_t_all, wdn_t_all,
    gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, bht_all,
    *, H: int, F: int, eps: float, sb_per_tile: int, interpret: bool = False, lp_scheduler: bool | None = None,
):
    """BWD Stage 0 (L1..L0) at FULL m_tile=512 (explicit VMEM ~53.1 MiB < 72 MiB)."""
    n_tiles, W, m_tile = r0_t_tiled.shape
    assert m_tile == sb_per_tile * 128
    n_pairs_sb = sb_per_tile // 2
    n_slots = 2 * n_pairs_sb
    H_pad = lse_012.shape[3]
    big_w = max(2 * F, 4 * W)
    rpa2_slot = 7

    def _bwd_kernel(
        r0_t_r, r1_t_r, r2_t_r, r3_t_r,
        dr0_s1_t_r, dr4_s1_t_r, lse_r,
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r,
        gpa_t_r, gqt_r, gkt_r, gpf_t_r, qar_t_r, qar_mat_r, bht_r,
        dr0_out,
        dwqgkv_t_out, dwo_out, dwgu_t_out, dwdn_out,
        dgpa_t_out, dgqt_out, dgkt_out, dgpf_t_out, dqar_t_out, dssum_out,
        dwqgkv_t_acc, dwo_acc, dwgu_t_acc, dwdn_acc,
        dgpa_t_acc, dgqt_acc, dgkt_acc, dgpf_t_acc, dqar_t_acc, dssum_acc,
        dr0_t_acc, dcur_t_acc,
        rstd_cache, logits_cache,
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf,
        big_a_buf, big_b_buf, act_t_buf, dact_t_buf, ag_t_buf, dog_t_buf,
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf,
        r_buf, D_buf, dma_sems,
    ):
        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((2, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((2, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((2, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((2, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((4, W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((2, H, 128, 128), dtype=jnp.float32)
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots)

        # qar_mat_r holds rows 0..7 (q0..q3 at logit_row 0..3)
        _cache_rstd_logits_tile(
            r0_t_r, qar_mat_r, rstd_cache, logits_cache, 0, W=W, sb_per_tile=sb_per_tile, eps=eps
        )

        # 1. Layer 1 (l_loc=1, lse_layer=1): L1f (sub=3, FUSED ENTRY!) -> L1a (sub=2)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r3_t_r), (0, None),
            ((dr0_t_acc, dr0_s1_t_r, None), (dcur_t_acc, dr4_s1_t_r, None)),
            dcur_t_acc, 1, 3, 3, 3,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps, dy_src_bf16=dr4_s1_t_r,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r, r2_t_r), (0, None),
            ((dr0_t_acc, None, None), (dcur_t_acc, None, None)),
            dcur_t_acc, lse_r, 1, 1, 2, 2, 2,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
        )

        # 2. Layer 0 (l_loc=0, lse_layer=0): L0f (sub=1) -> L0a (sub=0, M=1, FUSED EXIT TRANSPOSE!)
        _ffn_bwd_sublayer_tile(
            (r0_t_r, r1_t_r), (0, None),
            ((dr0_t_acc, None, None), (dcur_t_acc, None, None)),
            dcur_t_acc, 0, 1, 1, 1,
            qar_t_r, gpf_t_r, wgu_r, wgu_t_r, wdn_t_r, dqar_t_acc, dgpf_t_acc, dwgu_t_acc, dwdn_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, act_t_buf, dact_t_buf,
            W=W, F=F, sb_per_tile=sb_per_tile, eps=eps,
        )
        _attn_bwd_sublayer_tile(
            (r0_t_r,), (0,),
            ((dr0_t_acc, None, None),),
            dcur_t_acc, lse_r, 0, 0, 0, 0, 0,
            qar_t_r, gpa_t_r, wqgkv_r, wqgkv_t_r, gqt_r, gkt_r, bht_r, wo_t_r,
            dqar_t_acc, dgpa_t_acc, dwqgkv_t_acc, dgqt_acc, dgkt_acc, dssum_acc, dwo_acc,
            rstd_cache, logits_cache,
            xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf, rpa2_slot,
            big_a_buf, big_b_buf, ag_t_buf, dog_t_buf,
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf,
            W=W, H=H, sb_per_tile=sb_per_tile, n_pairs_sb=n_pairs_sb, eps=eps,
            transpose_out_m1=dr0_out,
        )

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
            jax.ShapeDtypeStruct((2, W, 4 * W), jnp.float32),
            jax.ShapeDtypeStruct((2, W, W), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 2 * F), jnp.float32),
            jax.ShapeDtypeStruct((2, W, F), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((4, W, 128), jnp.float32),
            jax.ShapeDtypeStruct((2, H, 128, 128), jnp.float32),
        ),
        grid=(n_tiles,),
        in_specs=[
            *[pl.BlockSpec((None, W, m_tile), lambda i: (i, 0, 0)) for _ in range(6)],
            pl.BlockSpec((None, sb_per_tile, 3, H_pad, 128), lambda i: (i, 0, 0, 0, 0)),
            pl.BlockSpec((2, 4 * W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, W, 4 * W), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, W, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, 2 * F, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, W, 2 * F), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, F, W), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (0, 0)),
            pl.BlockSpec((2, H, 128, 128), lambda i: (0, 0, 0, 0)),
        ],
        out_specs=(
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            *[pl.BlockSpec(memory_space=pltpu.HBM) for _ in range(10)],
        ),
        scratch_shapes=(
            pltpu.VMEM((2, W, 4 * W), jnp.float32),
            pltpu.VMEM((2, W, W), jnp.float32),
            pltpu.VMEM((2, W, 2 * F), jnp.float32),
            pltpu.VMEM((2, W, F), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((2, W, 128), jnp.float32),
            pltpu.VMEM((4, W, 128), jnp.float32),
            pltpu.VMEM((2, H, 128, 128), jnp.float32),
            pltpu.VMEM((W, m_tile), jnp.float32),                # dr0_t_acc
            pltpu.VMEM((W, m_tile), jnp.float32),                # dcur_t_acc
            pltpu.VMEM((1, 8, m_tile), jnp.float32),             # rstd_cache
            pltpu.VMEM((1, 8, m_tile), jnp.float32),             # logits_cache
            pltpu.VMEM((W, m_tile), jnp.float32),                # xin_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ln_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dy_t_buf
            pltpu.VMEM((W, m_tile), jnp.float32),                # dln_t_buf
            pltpu.VMEM((8, 8, m_tile), jnp.float32),             # meta_t_buf (M<=2 + rpa2_dot)
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_a_buf
            pltpu.VMEM((big_w, m_tile), jnp.bfloat16),           # big_b_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # act_t_buf
            pltpu.VMEM((F, m_tile), jnp.bfloat16),               # dact_t_buf (bf16)
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # ag_t_buf
            pltpu.VMEM((W, m_tile), jnp.bfloat16),               # dog_t_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # q_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # k_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # v_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # do_mat
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # s_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),        # dv_buf
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),       # pT_buf
            pltpu.VMEM((n_slots, 64, 128), jnp.float32),         # r_buf
            pltpu.VMEM((n_slots, 32, 128), jnp.float32),         # D_buf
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
        r0_t_tiled, r1_t_tiled, r2_t_tiled, r3_t_tiled,
        dr0_s1_t_tiled, dr4_s1_t_tiled, lse_012,
        wqgkv_all, wqgkv_t_all, wo_t_all, wgu_all, wgu_t_all, wdn_t_all,
        gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, bht_all,
    )


# Unified @jax.custom_vjp wrapper (2x3L Fwd + 3x2L Bwd at full m_tile=512, zero HBM re-layout)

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
    """Build Wave-9 Full-512 2x3L Fwd + 3x2L Bwd vertical training backbone operator."""
    et_arr = np.asarray(edge_type_39, dtype=np.int32)

    @partial(jax.custom_vjp, nondiff_argnums=(17, 18, 19))
    def _vert_6l_op(
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; multiple of 4 unlocks m_tile=512!)
        wqgkv_all, wqgkv_t_all, wo_all, wo_t_all, wgu_all, wgu_t_all, wdn_all, wdn_t_all,
        gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, gfin_t, bht_all,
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

        wq = wqgkv_all.astype(jnp.bfloat16)
        wo = wo_all.astype(jnp.bfloat16)
        wg = wgu_all.astype(jnp.bfloat16)
        wd = wdn_all.astype(jnp.bfloat16)
        gpa_t = gpa_t_all.astype(jnp.bfloat16)
        gq_t = gqt_all.astype(jnp.bfloat16)
        gk_t = gkt_all.astype(jnp.bfloat16)
        gpf_t = gpf_t_all.astype(jnp.bfloat16)
        qar_t = qar_t_all.astype(jnp.bfloat16)
        qarm = qar_mat_all.astype(jnp.bfloat16)
        gfin_bf = gfin_t.astype(jnp.bfloat16)
        bht = bht_all.astype(jnp.float32)

        r0_t, _, _, _, r4_t, _, r6_t, _ = _stage0_fwd_pallas(
            r0_tiled, wq, wo, wg, wd, gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, bht,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        _, _, _, _, _, _, enc_tiled, _ = _stage1_fwd_pallas(
            r0_t, r4_t, r6_t,
            wq, wo, wg, wd, gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, gfin_bf, bht,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        return enc_tiled.reshape(n_sb, 128, W)

    def _fwd(
        r0_sb,
        wqgkv_all, wqgkv_t_all, wo_all, wo_t_all, wgu_all, wgu_t_all, wdn_all, wdn_t_all,
        gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, gfin_t, bht_all,
        H, F, eps,
    ):
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        m_tile = sb_per_tile * 128
        n_tiles = n_sb // sb_per_tile
        r0_tiled = r0_sb.reshape(n_tiles, m_tile, W).astype(jnp.bfloat16)

        wq = wqgkv_all.astype(jnp.bfloat16)
        wq_t = wqgkv_t_all.astype(jnp.bfloat16)
        wo = wo_all.astype(jnp.bfloat16)
        wo_t = wo_t_all.astype(jnp.bfloat16)
        wg = wgu_all.astype(jnp.bfloat16)
        wg_t = wgu_t_all.astype(jnp.bfloat16)
        wd = wdn_all.astype(jnp.bfloat16)
        wd_t = wdn_t_all.astype(jnp.bfloat16)
        gpa_t = gpa_t_all.astype(jnp.bfloat16)
        gq_t = gqt_all.astype(jnp.bfloat16)
        gk_t = gkt_all.astype(jnp.bfloat16)
        gpf_t = gpf_t_all.astype(jnp.bfloat16)
        qar_t = qar_t_all.astype(jnp.bfloat16)
        qarm = qar_mat_all.astype(jnp.bfloat16)
        gfin_bf = gfin_t.astype(jnp.bfloat16)
        bht = bht_all.astype(jnp.float32)

        r0_t, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t, lse_012 = _stage0_fwd_pallas(
            r0_tiled, wq, wo, wg, wd, gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, bht,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        r7_t, r8_t, r9_t, r10_t, r11_t, r12_t, enc_tiled, lse_345 = _stage1_fwd_pallas(
            r0_t, r4_t, r6_t,
            wq, wo, wg, wd, gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, gfin_bf, bht,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )
        all_inputs = (
            r0_sb,
            wqgkv_all, wqgkv_t_all, wo_all, wo_t_all, wgu_all, wgu_t_all, wdn_all, wdn_t_all,
            gpa_t_all, gqt_all, gkt_all, gpf_t_all, qar_t_all, qar_mat_all, gfin_t, bht_all,
        )
        dt_carriers = tuple(jnp.empty((0,), dtype=a.dtype) for a in all_inputs)
        res = (
            r0_t, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t,
            r7_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            lse_012, lse_345,
            wq, wq_t, wo_t, wg, wg_t, wd_t, gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, gfin_bf, bht,
            dt_carriers,
        )
        return enc_tiled.reshape(n_sb, 128, W), res

    def _bwd(H, F, eps, res, d_enc_sb):
        (
            r0_t, r1_t, r2_t, r3_t, r4_t, r5_t, r6_t,
            r7_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            lse_012, lse_345,
            wq, wq_t, wo_t, wg, wg_t, wd_t, gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, gfin_bf, bht,
            dt_carriers,
        ) = res
        n_sb, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0
        # Unified m_tile_bwd == m_tile_fwd (512 whenever n_sb%4==0): ZERO reshape/bounce!
        sb_per_tile = 4 if (n_sb % 4 == 0 and n_sb >= 4) else 2
        m_tile = sb_per_tile * 128
        n_tiles = n_sb // sb_per_tile
        d_enc_tiled = d_enc_sb.reshape(n_tiles, m_tile, W).astype(jnp.bfloat16)

        (
            dr0_s2_t, dr4_s2_t, dr8_s2_t,
            dwqgkv_t_2, dwo_2, dwgu_t_2, dwdn_2,
            dgpa_2_t, dgqt_2, dgkt_2, dgpf_2_t, dqar_2_t, dgfin_t, dssum_2,
        ) = _stage2_bwd_pallas(
            r0_t, r4_t, r8_t, r9_t, r10_t, r11_t, r12_t,
            d_enc_tiled, lse_345,
            wq, wq_t, wo_t, wg, wg_t, wd_t,
            gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, gfin_bf, bht,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )

        (
            dr0_s1_t, dr4_s1_t,
            dwqgkv_t_1, dwo_1, dwgu_t_1, dwdn_1,
            dgpa_1_t, dgqt_1, dgkt_1, dgpf_1_t, dqar_1_t, dssum_1,
        ) = _stage1_bwd_pallas(
            r0_t, r4_t, r5_t, r6_t, r7_t,
            dr0_s2_t, dr4_s2_t, dr8_s2_t, lse_012, lse_345,
            wq, wq_t, wo_t, wg, wg_t, wd_t,
            gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, bht,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )

        (
            dr0_tiled,
            dwqgkv_t_0, dwo_0, dwgu_t_0, dwdn_0,
            dgpa_0_t, dgqt_0, dgkt_0, dgpf_0_t, dqar_0_t, dssum_0,
        ) = _stage0_bwd_pallas(
            r0_t, r1_t, r2_t, r3_t,
            dr0_s1_t, dr4_s1_t, lse_012,
            wq, wq_t, wo_t, wg, wg_t, wd_t,
            gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, bht,
            H=H, F=F, eps=eps, sb_per_tile=sb_per_tile, interpret=interpret, lp_scheduler=lp_scheduler,
        )

        z_wq = jnp.zeros((6, 4 * W, W), dtype=jnp.float32)
        z_wot = jnp.zeros((6, W, W), dtype=jnp.float32)
        z_wg = jnp.zeros((6, 2 * F, W), dtype=jnp.float32)
        z_wdt = jnp.zeros((6, F, W), dtype=jnp.float32)
        z_qarm = jnp.zeros((16, W), dtype=jnp.float32)

        raw_grads = (
            dr0_tiled.reshape(n_sb, 128, W),
            z_wq,
            jnp.concatenate([dwqgkv_t_0, dwqgkv_t_1, dwqgkv_t_2], axis=0),
            jnp.concatenate([dwo_0, dwo_1, dwo_2], axis=0),
            z_wot,
            z_wg,
            jnp.concatenate([dwgu_t_0, dwgu_t_1, dwgu_t_2], axis=0),
            jnp.concatenate([dwdn_0, dwdn_1, dwdn_2], axis=0),
            z_wdt,
            jnp.concatenate([dgpa_0_t, dgpa_1_t, dgpa_2_t], axis=0),
            jnp.concatenate([dgqt_0, dgqt_1, dgqt_2], axis=0),
            jnp.concatenate([dgkt_0, dgkt_1, dgkt_2], axis=0),
            jnp.concatenate([dgpf_0_t, dgpf_1_t, dgpf_2_t], axis=0),
            jnp.concatenate([dqar_0_t, dqar_1_t, dqar_2_t], axis=0),
            z_qarm,
            dgfin_t,
            jnp.concatenate([dssum_0, dssum_1, dssum_2], axis=0),
        )
        return tuple(g.astype(dt.dtype) for g, dt in zip(raw_grads, dt_carriers))

    _vert_6l_op.defvjp(_fwd, _bwd)

    def _run_prestacked_sb(
        stacked_w: StackedBackboneStage01Weights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; multiple of 4 unlocks m_tile=512!)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` training backbone (ZERO pack/unpack!)."""
        assert cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        eps = cfg.rms_eps
        return _vert_6l_op(
            r0_sb,
            stacked_w.wqgkv_all, stacked_w.wqgkv_t_all, stacked_w.wo_all, stacked_w.wo_t_all,
            stacked_w.wgu_all, stacked_w.wgu_t_all, stacked_w.wdn_all, stacked_w.wdn_t_all,
            stacked_w.gpa_t_all, stacked_w.gqt_all, stacked_w.gkt_all, stacked_w.gpf_t_all,
            stacked_w.qar_t_all, stacked_w.qar_mat_all, stacked_w.gfin_t, stacked_w.bht_all,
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
    """Pre-stacked 6L training backbone entrypoint (hoist stack/unstack ONCE outside `lax.scan`)."""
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
    """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` pre-stacked 6L training backbone entrypoint."""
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
    """Drop-in 6L training backbone entrypoint accepting a flat model `params` dict."""
    if op is not None:
        return op(params, cfg, res_0)
    return _get_cached_bvt_op(edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler)(params, cfg, res_0)


__all__ = [
    "StackedBackboneStage01Weights",
    "backbone_vert_train",
    "backbone_vert_train_prestacked",
    "backbone_vert_train_prestacked_sb",
    "make_backbone_vert_train_op",
    "stack_backbone_weights_stage01",
    "unstack_backbone_dweights_stage01",
]
