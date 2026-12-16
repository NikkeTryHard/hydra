"""Wave-10 SOL: Dual-512 Base-Pointer-Disjoint VPU||MXU Ping-Pong 3x2L Fwd + 6x1L Bwd Training Backbone.

Upgrades `backbone_vert_train` to close all Pass-2 XProf hardware-counter gaps (48.1% Dual-MXU
serial VPU+MXU ceiling, +89 ms/gen FWD regression, and AttnRes BWD recompute/reload overhead):
1. Tier-1 Bug #1 Fix (FWD): restores FP32 `xin_t_buf [W, m_c]` per cohort with 4x hoisted `qh`
   and `gh` (matching `rollout_mega_6l.py` bit-for-bit -> `ep0_init_kl -> ~0`), eliminating two-pass
   BF16 source reloads and VALU recomputation.
2. Tier-1 Bug #2 Fix (BWD): overwrites `dln_t_buf` in-place with `dx` during Pass 2 of
   `_ar_rmsnorm_bwd_accum_cohort` (0 extra VMEM, eliminates 2nd `dx` recompute & `xin_t_buf` reload
   in Pass 3), hoists `gh` outside `for sb`, hoists `qh` outside BOTH `for sb` AND `for k` (16x
   fewer VLD+casts), and hoists `gqt_r`/`gkt_r` outside `for pi / for sb_i` in `_bwd_p_qknb`.
3. Tier-2 Option B2 Breakthrough (`m_tile = 1024 = 512A + 512B` Dual-512 Ping-Pong):
   - Block-AttnRes-aligned `3x2L` FWD (`hydra_bvt_s0_fwd` L0..L1, `hydra_bvt_s1_fwd` L2..L3,
     `hydra_bvt_s2_fwd` L4..L5+fin; `<= 40.4 MiB` explicit VMEM) + `6x1L` BWD
     (`hydra_bvt_l5_bwd` L5+fin .. `hydra_bvt_l0_bwd` L0; `<= 64.2 MiB` explicit VMEM, `>= 7.8 MiB`
     free under `--scoped-vmem-kib 73728`!).
   - Strictly base-pointer-disjoint VMEM scratch AND stage-boundary refs `(r*_a, r*_b, dr*_a, dr*_b,
     lse_*_a, lse_*_b)` for Cohort A (512) and Cohort B (512) so Mosaic proves zero alias dependency
     and co-schedules `MXU(A) || VPU(B)` <-> `MXU(B) || VPU(A)` across every GEMM & VPU sublayer,
     while halving `dW` VMEM RMW frequency again to once per 1,024 tokens.
   - Zero-padded tail invariance: inputs with `n_sb >= 8` pad cleanly to a multiple of 8 and slice
     back to `n_sb` (`0.0` input + `0.0` `d_enc` -> exact `0.0` `dW` contribution); tiny `n_sb < 8`
     tests fall back cleanly to single-cohort `m_tile = 512/256`.
4. Preserves 100% public API compatibility (`StackedBackboneStage01Weights`,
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
    et = (
        build_edge_type_39x39()
        if edge_type_39 is None
        else np.asarray(edge_type_39, dtype=np.int32)
    )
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
    return _expand_b6_T_f32(bg6, e128_oh_f32, mask_128_f32), (
        e128_oh_f32,
        jnp.empty((0,), dtype=bg6.dtype),
    )


def _expand_b6_T_f32_bwd(res, g_bht: jax.Array):
    e128_oh_f32, dt_bg = res
    g_bg = _fold_b6_grad_f32(g_bht, e128_oh_f32).astype(dt_bg.dtype)
    return (g_bg, None, None)


_expand_b6_T_f32.defvjp(_expand_b6_T_f32_fwd, _expand_b6_T_f32_bwd)


# Hoisted pre-stacked & pre-laid-out 6-layer weight PyTree (ALL FP32 leaves!)
# Axis-0 size 6 is evenly divisible by 2 (3x2L Fwd) and 1 (6x1L Bwd) -> zero HBM weight slicing.


class StackedBackboneStage01Weights(NamedTuple):
    """Pre-stacked + pre-laid-out 6L backbone weights (hoisted ONCE outside `lax.scan`).

    All leaves remain in master FP32 so `trainer.py`'s `jax.tree.map(lambda a, g: a + g * scale, ...)`
    accumulates every gradient in full FP32 with ZERO per-microstep weight transposes, gamma/qar
    broadcasts/reductions, or graph-bias expand/fold matmuls.
    """

    wqgkv_all: jax.Array  # [6, 4W, W] (Fwd + Bwd remat; grad lives in wqgkv_t_all)
    wqgkv_t_all: jax.Array  # [6, W, 4W] (Bwd dln_a_t; carries full dW_qgkv^T grad)
    wo_all: jax.Array  # [6, W, W]  (Fwd; carries full dW_o grad)
    wo_t_all: jax.Array  # [6, W, W]  (Bwd dog_t; zero grad)
    wgu_all: jax.Array  # [6, 2F, W] (Fwd + Bwd remat; grad lives in wgu_t_all)
    wgu_t_all: jax.Array  # [6, W, 2F] (Bwd dln_f_t; carries full dW_gu^T grad)
    wdn_all: jax.Array  # [6, W, F]  (Fwd; carries full dW_dn grad)
    wdn_t_all: jax.Array  # [6, F, W]  (Bwd dact_t; zero grad)
    gpa_t_all: jax.Array  # [6, W, 128]
    gqt_all: jax.Array  # [6, W, 128]
    gkt_all: jax.Array  # [6, W, 128]
    gpf_t_all: jax.Array  # [6, W, 128]
    qar_t_all: jax.Array  # [13, W, 128]
    qar_mat_all: jax.Array  # [16, W] (rows 0..12 = attnres.q.0..12, rows 13..15 = 0)
    gfin_t: jax.Array  # [W, 128]
    bht_all: jax.Array  # [6, H, 128_key, 128_query]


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
        out[f"layers.{l}.w_qgkv"] = dw_stacked.wqgkv_all[l] + jnp.swapaxes(
            dw_stacked.wqgkv_t_all[l], 0, 1
        )
        out[f"layers.{l}.w_o"] = dw_stacked.wo_all[l] + jnp.swapaxes(dw_stacked.wo_t_all[l], 0, 1)
        out[f"layers.{l}.w_gate_up"] = dw_stacked.wgu_all[l] + jnp.swapaxes(
            dw_stacked.wgu_t_all[l], 0, 1
        )
        out[f"layers.{l}.w_down"] = dw_stacked.wdn_all[l] + jnp.swapaxes(
            dw_stacked.wdn_t_all[l], 0, 1
        )
        out[f"layers.{l}.gamma_pre_attn"] = jnp.sum(dw_stacked.gpa_t_all[l], axis=-1)
        out[f"layers.{l}.gamma_q"] = jnp.sum(dw_stacked.gqt_all[l], axis=-1)
        out[f"layers.{l}.gamma_k"] = jnp.sum(dw_stacked.gkt_all[l], axis=-1)
        out[f"layers.{l}.gamma_pre_ffn"] = jnp.sum(dw_stacked.gpf_t_all[l], axis=-1)
        out[f"layers.{l}.b_graph"] = dbg[l]

    for s in range(13):
        out[f"attnres.q.{s}"] = (
            jnp.sum(dw_stacked.qar_t_all[s], axis=-1) + dw_stacked.qar_mat_all[s]
        )
    out["final_norm.gamma"] = jnp.sum(dw_stacked.gfin_t, axis=-1)
    return out


# Pure-NT zero-loop VREG-safe intra-kernel helpers (ZERO lax.fori_loop!)


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 3-deep tree sum `(64, 128) -> (8, 128)` with ZERO 3D reshapes."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _sum8_32(v32: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 2-deep tree sum `(32, 128) -> (8, 128)` with ZERO 3D reshapes."""
    return (v32[0:8] + v32[8:16]) + (v32[16:24] + v32[24:32])


def _init_paired_2sb_zeros(
    q_mat, k_mat, v_mat, do_mat, n_slots_qk: int, n_slots_vd: int | None = None
) -> None:
    """Pre-zero static off-diagonal blocks of `[n_slots, 256, 256]` BF16 attention matrices ONCE."""
    n_vd = n_slots_qk if n_slots_vd is None else n_slots_vd
    z128 = jnp.zeros((128, 128), dtype=jnp.bfloat16)
    z64 = jnp.zeros((64, 128), dtype=jnp.bfloat16)
    for pi in range(n_slots_qk):
        q_mat[pi, 0:128, 128:256] = z128
        q_mat[pi, 128:256, 0:128] = z128
        k_mat[pi, 0:64, 128:256] = z64
        k_mat[pi, 64:128, 0:128] = z64
        k_mat[pi, 128:192, 128:256] = z64
        k_mat[pi, 192:256, 0:128] = z64
    for pi in range(n_vd):
        v_mat[pi, 0:64, 128:256] = z64
        v_mat[pi, 64:128, 0:128] = z64
        v_mat[pi, 128:192, 128:256] = z64
        v_mat[pi, 192:256, 0:128] = z64
        if do_mat is not None:
            do_mat[pi, 0:128, 128:256] = z128
            do_mat[pi, 128:256, 0:128] = z128


def _copy_t_tile(src_wm, dst_wm, *, W: int, sb_c: int, cast_dtype=None) -> None:
    """VREG-safe (64, 128) tiled VMEM copy/cast of `[W, m_c]` (peak <= 8 VREGs, zero spills)."""
    for sb in range(sb_c):
        s0 = sb * 128
        for c0 in range(0, W, 64):
            v = src_wm[c0 : c0 + 64, s0 : s0 + 128]
            if cast_dtype is not None:
                v = v.astype(cast_dtype)
            dst_wm[c0 : c0 + 64, s0 : s0 + 128] = v


def _transpose_entry_cohort(x_ref, dst_r0_t, *, W: int, sb_c: int, row_off: int) -> None:
    """Transpose `[m_c, W]` slice of `x_ref` directly into `dst_r0_t [W, m_c]`."""
    for sb in range(sb_c):
        s0 = sb * 128
        r_src = row_off + s0
        for c0 in range(0, W, 128):
            dst_r0_t[c0 : c0 + 128, s0 : s0 + 128] = jnp.swapaxes(
                x_ref[r_src : r_src + 128, c0 : c0 + 128], 0, 1
            )


def _cache_rstd_vpu(
    r_t_ref,
    rstd_cache,
    cache_slot: int,
    *,
    W: int,
    sb_c: int,
    eps: float,
    save_rstd: bool = True,
) -> jax.Array:
    """VPU-only Zero-XLU pure-2D rstd returning `[8, m_c]` f32 in registers."""
    inv_w = 1.0 / float(W)
    rs_cols = []
    for sb in range(sb_c):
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
    return jnp.concatenate(rs_cols, axis=1)


def _cache_logits_mxu(r_t_ref, qar8_r, rs: jax.Array, logits_cache, cache_slot: int) -> None:
    """MXU-only `[8, W] @ [W, m_c]` cached AttnRes logits write."""
    dots = lax.dot_general(
        qar8_r[...], r_t_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
    )
    logits_cache[cache_slot, :, :] = dots * rs


# Forward Cohort Helpers (bit-exact match with rollout_mega_6l.py!)


class _FwdCohort(NamedTuple):
    """Compile-time handle grouping one FWD cohort's base-pointer-disjoint VMEM buffers."""

    r_base: tuple[Any, ...]  # (r0,) on S0; (r0, r4) on S1; (r0, r4, r8) on S2
    r_outs: tuple[Any, ...]  # (r1, r2, r3, r4) on S0; (r5..r8) on S1; (r9..r12) on S2
    lse_out: Any  # out [2, sb_c, H_pad, 128] f32
    rstd_cache: Any  # VMEM [1, 8, m_c] f32 on S0, else None
    logits_cache: Any  # VMEM [n_cache, 8, m_c] f32
    xin_t: Any  # VMEM [W, m_c] f32 (restored + full-cohort for hoisted gh!)
    ln_t: Any  # VMEM [W, m_c] bf16
    ag_t: Any  # VMEM [W, m_c] bf16
    big_t: Any  # VMEM [big_w, m_c] bf16
    act_t: Any  # VMEM [F, m_c] bf16
    q_mat: Any  # VMEM [n_slots, 256, 256] bf16 (all n_pairs buffered!)
    k_mat: Any  # VMEM [n_slots, 256, 256] bf16
    v_mat: Any  # VMEM [n_slots, 256, 256] bf16
    s_buf: Any  # VMEM [n_slots, 256, 256] f32
    pT_buf: Any  # VMEM [n_slots, 256, 256] bf16
    row_off: int  # 0 for Cohort A, 512 for Cohort B


def _ar_rmsnorm_fwd_cohort(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    sub_idx: int,
    logit_row: int,
    qar_t_r,
    g_t_ref,
    g_layer: int | None,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    out_t_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    transpose_out: bool = False,
    row_off: int = 0,
) -> None:
    """Zero-XLU FP32-`xin_t` Block-AttnRes + RMSNorm with 4x hoisted `qh` & `gh` (bit-exact vs rollout!)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    if M == 1:
        cid0 = cache_ids[0]
        if cid0 is not None and rstd_cache is not None:
            rpa_list = [
                rstd_cache[cid0, :, sb * 128 : sb * 128 + 128][0:1, :] for sb in range(sb_c)
            ]
        else:
            rpa_list = []
            for sb in range(sb_c):
                s0 = sb * 128
                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for c0 in range(0, W, 64):
                    xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    acc8 = acc8 + _sum8(xh * xh)
                rpa_list.append(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps))
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_layer is None
                else g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                xh = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xh * rpa_list[sb] * gh).astype(
                    jnp.bfloat16
                )
        return

    # Pass 0: hoist `qh` across all `sb_c` SBs for any uncached `cur` source (4x fewer qar VLDs!)
    uncached_logits: dict[int, list[jax.Array]] = {}
    for k in range(M):
        if cache_ids[k] is None:
            sq_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
            dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
            for c0 in range(0, W, 32):
                qh = qar_t_r[sub_idx, c0 : c0 + 32, :].astype(jnp.float32)
                for sb in range(sb_c):
                    s0 = sb * 128
                    xh = src_refs[k][c0 : c0 + 32, s0 : s0 + 128].astype(jnp.float32)
                    sq_acc8[sb] = sq_acc8[sb] + _sum8_32(xh * xh)
                    dot_acc8[sb] = dot_acc8[sb] + _sum8_32(xh * qh)
            lk_list = []
            for sb in range(sb_c):
                cur_rstd1 = lax.rsqrt(jnp.sum(sq_acc8[sb], axis=0, keepdims=True) * inv_w + eps)
                lk_list.append(jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * cur_rstd1)
            uncached_logits[k] = lk_list

    # Pass 1: materialize FP32 `xm` ONCE into `xin_t_buf` + compute RMS denominator
    rpa_list = []
    for sb in range(sb_c):
        s0 = sb * 128
        logits = []
        for k in range(M):
            cid = cache_ids[k]
            if cid is None:
                logits.append(uncached_logits[k][sb])
            else:
                logits.append(logits_cache[cid, :, s0 : s0 + 128][logit_row : logit_row + 1, :])
        mx = logits[0]
        for k in range(1, M):
            mx = jnp.maximum(mx, logits[k])
        exps = [jnp.exp2((logits[k] - mx) * _LOG2E) for k in range(M)]
        inv_s = lax.reciprocal(sum(exps))
        alphas = [exps[k] * inv_s for k in range(M)]

        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas[0]
            for k in range(1, M):
                xm = xm + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas[k]
            xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
            acc8 = acc8 + _sum8(xm * xm)
        rpa_list.append(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps))

    # Pass 2 (`c0` outer, `sb` inner): hoists `gh` 4x AND maximizes store-to-load distance on `xin_t_buf`!
    if transpose_out:
        for c0 in range(0, W, 128):
            gh0_bf = (
                g_t_ref[c0 : c0 + 64, :] if g_layer is None else g_t_ref[g_layer, c0 : c0 + 64, :]
            )
            gh1_bf = (
                g_t_ref[c0 + 64 : c0 + 128, :]
                if g_layer is None
                else g_t_ref[g_layer, c0 + 64 : c0 + 128, :]
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa = rpa_list[sb]
                h0 = (
                    xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] * rpa * gh0_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                h1 = (
                    xin_t_buf[c0 + 64 : c0 + 128, s0 : s0 + 128] * rpa * gh1_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                out_t_buf[row_off + s0 : row_off + s0 + 128, c0 : c0 + 128] = jnp.swapaxes(
                    jnp.concatenate([h0, h1], axis=0), 0, 1
                )
    else:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_layer is None
                else g_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                out_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (
                    xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] * rpa_list[sb] * gh
                ).astype(jnp.bfloat16)


def _swiglu_fwd_cohort(big_t_buf, act_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe (64, 128) Python-unrolled exact SwiGLU directly on `[2F, m_c] -> [F, m_c]`."""
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 64):
            g_v = big_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            u_v = big_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)


def _fwd_attn_qkv_prep_all(
    c: _FwdCohort, gqt_r, gkt_r, l_loc: int, *, W: int, n_pairs: int, n_pairs_sb: int, eps: float
) -> None:
    """VPU: QK-RMSNorm + V-pack across ALL `n_pairs` head-pairs into cohort's private buffers."""
    inv64 = 1.0 / 64.0
    for p in range(n_pairs):
        c0 = p * 128
        sb_base = p * n_pairs_sb
        for hi in (0, 1):
            r0 = hi * 64
            gq = gqt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = sb_base + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    qh = c.big_t[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                    c.q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                        qh * rq * gq
                    ).astype(jnp.bfloat16)
        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            gk = gkt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = sb_base + pi
                s0 = pi * 256
                for sb_off in (0, 128):
                    s_abs = s0 + sb_off
                    kh = c.big_t[
                        2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128
                    ].astype(jnp.float32)
                    rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                    c.k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                        kh * rk * gk
                    ).astype(jnp.bfloat16)
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                c.v_mat[idx, sb_off : sb_off + 64, 0:128] = c.big_t[
                    3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
                ]
                c.v_mat[idx, sb_off + 64 : sb_off + 128, 128:256] = c.big_t[
                    3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
                ]


def _fwd_attn_qkt_all(c: _FwdCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` QK^T GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_soft_all(
    c: _FwdCohort, bht_r, l_loc: int, *, H_pad: int, n_pairs: int, n_pairs_sb: int
) -> None:
    """VPU: all `n_pairs` graph-biased softmax tiles `s_buf -> pT_buf` + LSE save."""
    sb_c = 2 * n_pairs_sb
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]
    lse_list = [jnp.zeros((H_pad, 128), dtype=jnp.float32) for _ in range(sb_c)]

    for p in range(n_pairs):
        h0 = 2 * p
        h1 = h0 + 1
        sb_base = p * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            sb_a = 2 * pi
            sb_b = sb_a + 1
            for sb_off, h_off, h_idx, sb_idx in (
                (0, 0, h0, sb_a),
                (0, 128, h1, sb_a),
                (128, 0, h0, sb_b),
                (128, 128, h1, sb_b),
            ):
                st = (
                    c.s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                    + bht_r[l_loc, h_idx, :, :]
                )
                mx = jnp.max(st, axis=0, keepdims=True)
                e = jnp.exp2(st - mx)
                sm = jnp.sum(e, axis=0, keepdims=True)
                lse_val = mx + jnp.log2(sm)
                lse_list[sb_idx] = jnp.where(h_rows == h_idx, lse_val, lse_list[sb_idx])
                c.pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = (
                    e * lax.reciprocal(sm)
                ).astype(jnp.bfloat16)

    for sb in range(sb_c):
        c.lse_out[l_loc, sb, :, :] = lse_list[sb]


def _fwd_attn_pv_all(c: _FwdCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` PV GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_gate_all(c: _FwdCohort, *, W: int, n_pairs: int, n_pairs_sb: int) -> None:
    """VPU: all `n_pairs` output sigmoid gates `s_buf * sigmoid(G) -> ag_t`."""
    for p in range(n_pairs):
        c0 = p * 128
        sb_base = p * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                o0 = c.s_buf[idx, sb_off : sb_off + 64, sb_off : sb_off + 128]
                g0 = c.big_t[W + c0 : W + c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                c.ag_t[c0 : c0 + 64, s_abs : s_abs + 128] = (o0 * jax.nn.sigmoid(g0)).astype(
                    jnp.bfloat16
                )
                o1 = c.s_buf[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                g1 = c.big_t[W + c0 + 64 : W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                c.ag_t[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = (o1 * jax.nn.sigmoid(g1)).astype(
                    jnp.bfloat16
                )


# Backward Cohort Helpers (Tier-1 Bug #2 fixes + base-pointer-disjoint Dual-512 Ping-Pong!)


class _BwdCohort(NamedTuple):
    """Compile-time handle grouping one 1L BWD cohort's base-pointer-disjoint VMEM buffers."""

    r_base: tuple[Any, ...]  # (r0,) or (r0, r4) or (r0, r4, r8)
    r_ffn_cur: Any  # r11 (L5), r9 (L4), r7 (L3), r5 (L2), r3 (L1), r1 (L0)
    r_attn_cur: Any  # r10 (L5), None (L4), r6 (L3), None (L2), r2 (L1), None (L0)
    r_fin_cur: Any  # r12 (L5), else None
    dr_in_base: tuple[Any, ...]  # () on L5, else (dr0_in, ...)
    dcur_in: Any  # None on L5, else bf16 [W, m_c]
    lse_r: Any  # in [1, sb_c, H_pad, 128] f32
    dr_out_base: tuple[Any, ...]  # (dr0_out, ...) or () on L0
    dcur_out: Any  # dcur_out on L5/L3/L1, else None
    row_off: int  # 0 for A, 512 for B (for shared denc_r / dr0_out [m_tile, W])
    dr_acc_base: tuple[Any, ...]  # (dr0_acc, ...) f32 [W, m_c]
    dcur_acc: Any  # f32 [W, m_c]
    rstd_cache: Any  # f32 [n_cache, 8, m_c]
    logits_cache: Any  # f32 [n_cache, 8, m_c]
    xin_t: Any  # f32 [W, m_c]
    ln_t: Any  # bf16 [W, m_c]
    dy_t: Any  # bf16 [W, m_c]
    dln_t: Any  # f32 [W, m_c]
    meta_t: Any  # f32 [meta_slots, 8, m_c]
    big_a: Any  # bf16 [big_w, m_c]
    big_b: Any  # bf16 [big_w, m_c]
    act_t: Any  # bf16 [F, m_c] (reused as ag_t [0:W, :] in ATTN!)
    dact_t: Any  # bf16 [F, m_c] (reused as dog_t [0:W, :] in ATTN!)
    q_mat: Any  # bf16 [n_slots_qk, 256, 256] (3-pair!)
    k_mat: Any  # bf16 [n_slots_qk, 256, 256] (3-pair!)
    v_mat: Any  # bf16 [n_pairs_sb, 256, 256] (1-slot!)
    do_mat: Any  # bf16 [n_pairs_sb, 256, 256] (1-slot!)
    s_buf: Any  # f32  [n_pairs_sb, 256, 256] (1-slot!)
    dv_buf: Any  # f32  [n_pairs_sb, 256, 256] (1-slot!)
    pT_buf: Any  # bf16 [n_pairs_sb, 256, 256] (1-slot!)
    r_buf: Any  # f32  [n_slots_qk, 64, 128]  (3-pair!)
    D_buf: Any  # f32  [n_pairs_sb, 32, 128]  (1-slot!)


def _ar_rmsnorm_recomp_cohort(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    q_read_slot: int,
    logit_row: int,
    qar_t_r,
    g_t_ref,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    ln_t_buf,
    meta_t_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
) -> None:
    """Zero-XLU Block-AttnRes + Pre-Norm Recomp (4x hoisted `qh` & `gh`, skips M==1 xin_t write)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    if M == 1:
        cid0 = cache_ids[0]
        for sb in range(sb_c):
            s0 = sb * 128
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
        # Pass 0: hoist `qh` across all `sb_c` SBs for any uncached `cur` source (4x fewer qar VLDs!)
        uncached_rk: dict[int, list[jax.Array]] = {}
        uncached_lk: dict[int, list[jax.Array]] = {}
        for k in range(M):
            if cache_ids[k] is None:
                sq_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                for c0 in range(0, W, 32):
                    qh = qar_t_r[q_read_slot, c0 : c0 + 32, :].astype(jnp.float32)
                    for sb in range(sb_c):
                        s0 = sb * 128
                        xh = src_refs[k][c0 : c0 + 32, s0 : s0 + 128].astype(jnp.float32)
                        sq_acc8[sb] = sq_acc8[sb] + _sum8_32(xh * xh)
                        dot_acc8[sb] = dot_acc8[sb] + _sum8_32(xh * qh)
                rk_list = []
                lk_list = []
                for sb in range(sb_c):
                    rk1 = lax.rsqrt(jnp.sum(sq_acc8[sb], axis=0, keepdims=True) * inv_w + eps)
                    lk1 = jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * rk1
                    rk_list.append(jnp.broadcast_to(rk1, (8, 128)))
                    lk_list.append(lk1)
                uncached_rk[k] = rk_list
                uncached_lk[k] = lk_list

        for sb in range(sb_c):
            s0 = sb * 128
            logits = []
            for k in range(M):
                cid = cache_ids[k]
                if cid is None:
                    rk8 = uncached_rk[k][sb]
                    lk1 = uncached_lk[k][sb]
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
                    xm = (
                        xm
                        + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas1[k]
                    )
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))

    # Hoist `gh` across all SBs AND maximize store-to-load distance on `xin_t_buf`
    if ln_t_buf is not None:
        for c0 in range(0, W, 64):
            gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            for sb in range(sb_c):
                s0 = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s0 : s0 + 128]
                if M == 1:
                    xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                else:
                    xm = xin_t_buf[c0 : c0 + 64, s0 : s0 + 128]
                ln_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa1 * gh).astype(jnp.bfloat16)


def _ar_rmsnorm_bwd_accum_cohort(
    src_refs: tuple[Any, ...],
    d_dsts: tuple[tuple[Any, Any, Any], ...],
    qar_t_r,
    q_read_slot: int,
    dq_slot: int,
    g_t_ref,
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
    row_off: int = 0,
) -> None:
    """In-Place-`dx` Hoisted-`gh`/`qh` Register-Accumulated RMSNorm + Block-AttnRes Bwd (peak <= 24 VREGs!).

    Tier-1 Bug #2 fixes:
    - Pass 1 (`c0` outer, step 32): hoists `gh` outside `for sb` (4x fewer VLD+casts), accumulates
      `dg_acc` in registers across all `sb_c` SBs (1 RMW/chunk, peak <= 21 VREGs).
    - Pass 2 (`M > 1`, SB-grouped `c0` outer, step 32): hoists `gh`, computes `dx` ONCE and
      overwrites `dln_t_buf` IN-PLACE (0 extra VMEM, kills 2nd `dx` recompute & `xin_t_buf` reload!).
    - Pass 3 (`M > 1`, `c0` outer, step 32): hoists `qh` outside BOTH `for sb` AND `for k` (16x fewer
      VLD+casts!), reads `dx` directly from `dln_t_buf`, accumulates `dq_acc` in registers (peak <= 23 VREGs).
    """
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    # Pass 1 (`c0` outer, step 32): hoisted `gh` + register-accumulated `dg_acc`
    dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
    for c0 in range(0, W, 32):
        gh = g_t_ref[c0 : c0 + 32, :].astype(jnp.float32)
        dg_acc = jnp.zeros((32, 128), dtype=jnp.float32)
        for sb in range(sb_c):
            s_abs = sb * 128
            rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
            if M == 1:
                xh = src_refs[0][c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
            else:
                xh = xin_t_buf[c0 : c0 + 32, s_abs : s_abs + 128]
            xu = xh * rpa1
            p = dln_t_buf[c0 : c0 + 32, s_abs : s_abs + 128] * xu
            dg_acc = dg_acc + p
            dot_acc8[sb] = dot_acc8[sb] + _sum8_32(p * gh)
        dg_t_acc[c0 : c0 + 32, :] = dg_t_acc[c0 : c0 + 32, :] + dg_acc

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
                gh0_bf = g_t_ref[c0 : c0 + 64, :]
                gh1_bf = g_t_ref[c0 + 64 : c0 + 128, :]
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
                        xh = src_refs[0][ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32)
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
                    transpose_out_m1[row_off + s_abs : row_off + s_abs + 128, c0 : c0 + 128] = (
                        jnp.swapaxes(jnp.concatenate(halves, axis=0), 0, 1)
                    )
            return

        for c0 in range(0, W, 64):
            gh = g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            for sb in range(sb_c):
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

    # Pass 2 (M > 1): overwrite `dln_t_buf` IN-PLACE with `dx` + hoist `gh` (SB-grouped so peak <= 24 VREGs!)
    sb_grp = 2 if (M >= 4 and sb_c > 2) else sb_c
    for sb_base in range(0, sb_c, sb_grp):
        n_g = min(sb_grp, sb_c - sb_base)
        da_raw = [[jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(M)] for _ in range(n_g)]
        for c0 in range(0, W, 32):
            gh = g_t_ref[c0 : c0 + 32, :].astype(jnp.float32)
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

    # Pass 3 (M > 1, `c0` outer, step 32): reads in-place `dx` from `dln_t_buf`, hoists `qh` 16x!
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
                        d_s = init_src[c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32) + d_s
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


def _bwd_p_qk(c: _BwdCohort, p: int, gqt_r, gkt_r, *, W: int, n_pairs_sb: int, eps: float) -> None:
    """VPU: QK-RMSNorm recompute for head-pair `p` into 3-pair `q_mat/k_mat/r_buf`."""
    c0 = p * 128
    inv64 = 1.0 / 64.0
    qk_base = p * n_pairs_sb
    for hi in (0, 1):
        r0 = hi * 64
        c_h = c0 + r0
        gq = gqt_r[c_h : c_h + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                qh = c.big_a[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                r_slot = (sb_i * 2 + hi) * 8
                c.r_buf[qk_idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rq, (8, 128))
                c.q_mat[qk_idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                    qh * rq * gq
                ).astype(jnp.bfloat16)
    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        c_h = c0 + r0
        gk = gkt_r[c_h : c_h + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                kh = c.big_a[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                r_slot = (4 + sb_i * 2 + hi) * 8
                c.r_buf[qk_idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rk, (8, 128))
                c.k_mat[qk_idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                    kh * rk * gk
                ).astype(jnp.bfloat16)


def _bwd_p_qkt(c: _BwdCohort, p: int, *, n_pairs_sb: int) -> None:
    """MXU: QK^T for head-pair `p` (`k_mat[p]^T @ q_mat[p] -> s_buf`)."""
    qk_base = p * n_pairs_sb
    for pi in range(n_pairs_sb):
        qk_idx = qk_base + pi
        c.s_buf[pi, :, :] = lax.dot_general(
            c.k_mat[qk_idx, :, :],
            c.q_mat[qk_idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_p_softv(c: _BwdCohort, p: int, bht_r, *, W: int, n_pairs_sb: int) -> None:
    """VPU: Softmax recompute from saved LSE + V-pack for head-pair `p`."""
    h0 = 2 * p
    h1 = h0 + 1
    c0 = p * 128
    scale_log2 = 0.125 * _LOG2E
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
            lse_row = c.lse_r[0, sb_idx, :, :][h_idx : h_idx + 1, :]
            st = (
                c.s_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                + bht_r[h_idx, :, :]
            )
            c.pT_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] = jnp.exp2(
                st - lse_row
            ).astype(jnp.bfloat16)
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            c.v_mat[pi, sb_off : sb_off + 64, 0:128] = c.big_a[
                3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
            ]
            c.v_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = c.big_a[
                3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
            ]


def _bwd_p_pv(c: _BwdCohort, *, n_pairs_sb: int) -> None:
    """MXU: PV recompute (`v_mat @ pT_buf -> s_buf`)."""
    for pi in range(n_pairs_sb):
        c.s_buf[pi, :, :] = lax.dot_general(
            c.v_mat[pi, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_p_gate(c: _BwdCohort, p: int, *, W: int, n_pairs_sb: int) -> None:
    """VPU: Gate fwd/bwd + `D` scalar + `do_mat` pack (reusing `dact_t` as `dog_t` and `act_t` as `ag_t`)."""
    c0 = p * 128
    for pi in range(n_pairs_sb):
        s0 = pi * 256
        for sb_i, sb_off in ((0, 0), (1, 128)):
            s_abs = s0 + sb_off
            for hi in (0, 1):
                r0 = hi * 64
                r1 = r0 + 64
                o_h = c.s_buf[pi, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128]
                g_h = c.big_a[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                dog_h = c.dact_t[c0 + r0 : c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                sig_h = jax.nn.sigmoid(g_h)
                c.act_t[c0 + r0 : c0 + r1, s_abs : s_abs + 128] = (o_h * sig_h).astype(jnp.bfloat16)
                do_raw_h = dog_h * sig_h
                c.big_b[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128] = (
                    do_raw_h * o_h * (1.0 - sig_h)
                ).astype(jnp.bfloat16)
                D_h = jnp.sum(_sum8(do_raw_h * o_h), axis=0, keepdims=True)
                d_slot = (sb_i * 2 + hi) * 8
                c.D_buf[pi, d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                c.do_mat[pi, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(
                    jnp.bfloat16
                )


def _bwd_p_dvdp(c: _BwdCohort, *, n_pairs_sb: int) -> None:
    """MXU: `dV = do_mat @ pT^T` and `dP = v_mat^T @ do_mat`."""
    for pi in range(n_pairs_sb):
        c.dv_buf[pi, :, :] = lax.dot_general(
            c.do_mat[pi, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        c.s_buf[pi, :, :] = lax.dot_general(
            c.v_mat[pi, :, :],
            c.do_mat[pi, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_p_ds(c: _BwdCohort, p: int, dssum_acc, *, W: int, n_pairs_sb: int) -> None:
    """VPU: Unpack `dV` into `big_b[3W..]`, compute `dS` in-place into `pT_buf`, accum `dssum_acc`."""
    h0 = 2 * p
    h1 = h0 + 1
    c0 = p * 128
    for pi in range(n_pairs_sb):
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            c.big_b[3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128] = c.dv_buf[
                pi, sb_off : sb_off + 64, 0:128
            ].astype(jnp.bfloat16)
            c.big_b[3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128] = c.dv_buf[
                pi, sb_off + 64 : sb_off + 128, 128:256
            ].astype(jnp.bfloat16)

    for h_off, h_idx, d_base in ((0, h0, 0), (128, h1, 8)):
        for half in (0, 64):
            ds_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                for sb_off, d_off in ((0, 0), (128, 16)):
                    d1 = c.D_buf[pi, d_base + d_off : d_base + d_off + 1, :]
                    p_h = c.pT_buf[
                        pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128
                    ].astype(jnp.float32)
                    dp_h = c.s_buf[pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128]
                    ds_h = p_h * (dp_h - d1)
                    ds_acc = ds_acc + ds_h
                    c.pT_buf[pi, h_off + half : h_off + half + 64, sb_off : sb_off + 128] = (
                        ds_h * 0.125
                    ).astype(jnp.bfloat16)
            dssum_acc[h_idx, half : half + 64, :] = dssum_acc[h_idx, half : half + 64, :] + ds_acc


def _bwd_p_dqdk(c: _BwdCohort, p: int, *, n_pairs_sb: int) -> None:
    """MXU: `dQ_norm = k_mat[p] @ dS_T` and `dK_norm = q_mat[p] @ dS_T^T`."""
    qk_base = p * n_pairs_sb
    for pi in range(n_pairs_sb):
        qk_idx = qk_base + pi
        c.s_buf[pi, :, :] = lax.dot_general(
            c.k_mat[qk_idx, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        c.dv_buf[pi, :, :] = lax.dot_general(
            c.q_mat[qk_idx, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_p_qknb(
    c: _BwdCohort, p: int, gqt_r, gkt_r, dgqt_acc, dgkt_acc, *, W: int, n_pairs_sb: int
) -> None:
    """VPU: Single-pass QK-RMSNorm Bwd with 4x hoisted BF16 `gq_bf`/`gk_bf` (peak <= 30 VREGs, 0 spills!)."""
    c0 = p * 128
    inv64 = 1.0 / 64.0
    qk_base = p * n_pairs_sb

    for hi in (0, 1):
        r0 = hi * 64
        c_h = c0 + r0
        gq_bf = gqt_r[c_h : c_h + 64, :]
        dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                r_slot = (sb_i * 2 + hi) * 8
                rq1 = c.r_buf[qk_idx, r_slot : r_slot + 1, :]
                qu = c.big_a[c_h : c_h + 64, s_abs : s_abs + 128].astype(jnp.float32) * rq1
                dqn = c.s_buf[pi, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128]
                dg_acc = dg_acc + dqn * qu
                dqx = jnp.concatenate(
                    [
                        dqn[0:32] * gq_bf[0:32].astype(jnp.float32),
                        dqn[32:64] * gq_bf[32:64].astype(jnp.float32),
                    ],
                    axis=0,
                )
                qdot = jnp.sum(_sum8(dqx * qu), axis=0, keepdims=True) * inv64
                c.big_b[c_h : c_h + 64, s_abs : s_abs + 128] = ((dqx - qu * qdot) * rq1).astype(
                    jnp.bfloat16
                )
        dgqt_acc[c_h : c_h + 64, :] = dgqt_acc[c_h : c_h + 64, :] + dg_acc

    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        c_h = c0 + r0
        gk_bf = gkt_r[c_h : c_h + 64, :]
        dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
        for pi in range(n_pairs_sb):
            qk_idx = qk_base + pi
            s0 = pi * 256
            for sb_i, sb_off in ((0, 0), (1, 128)):
                s_abs = s0 + sb_off
                r_slot = (4 + sb_i * 2 + hi) * 8
                rk1 = c.r_buf[qk_idx, r_slot : r_slot + 1, :]
                ku = (
                    c.big_a[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    * rk1
                )
                dkn = c.dv_buf[pi, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128]
                dg_acc = dg_acc + dkn * ku
                dkx = jnp.concatenate(
                    [
                        dkn[0:32] * gk_bf[0:32].astype(jnp.float32),
                        dkn[32:64] * gk_bf[32:64].astype(jnp.float32),
                    ],
                    axis=0,
                )
                kdot = jnp.sum(_sum8(dkx * ku), axis=0, keepdims=True) * inv64
                c.big_b[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128] = (
                    (dkx - ku * kdot) * rk1
                ).astype(jnp.bfloat16)
        dgkt_acc[c_h : c_h + 64, :] = dgkt_acc[c_h : c_h + 64, :] + dg_acc


# Parameterized 3x2L Forward Stages (S0: L0..L1, S1: L2..L3, S2: L4..L5 + sub_fin)


def _stage_fwd_2l_pallas(
    stage_idx: int,
    stage_inputs: tuple[jax.Array, ...],
    wqgkv_all,
    wo_all,
    wgu_all,
    wdn_all,
    gpa_t_all,
    gqt_all,
    gkt_all,
    gpf_t_all,
    qar_t_all,
    qar_mat_all,
    bht_all,
    gfin_t,
    *,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer Training FWD Pallas kernel (`stage_idx` in `{0, 1, 2}`, Dual-512 or fallback)."""
    assert stage_idx in (0, 1, 2)
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots = n_pairs * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    n_coh = 2 if dual else 1
    n_cache = stage_idx + 1
    qar_blk_idx = 1 if stage_idx == 2 else 0

    if stage_idx == 0:
        n_tiles, _, W = stage_inputs[0].shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    big_w = max(2 * F, 4 * W)

    # Layer-pair schedules inside each 2-layer FWD stage:
    # (sub_a, log_a, use_prev_a, skip_a, sub_f, log_f)
    if stage_idx == 0:
        layer_cfg = (
            (0, 0, False, False, 1, 1),
            (2, 2, True, True, 3, 3),
        )
    elif stage_idx == 1:
        layer_cfg = (
            (4, 4, False, False, 5, 5),
            (6, 6, True, True, 7, 7),
        )
    else:
        layer_cfg = (
            (8, 0, False, False, 9, 1),
            (10, 2, True, True, 11, 3),
        )

    def _run_ar_a(c: _FwdCohort, l_loc: int, qar_t_r, gpa_t_r) -> None:
        sub_a, log_a, use_prev_a, _, _, _ = layer_cfg[l_loc]
        if use_prev_a:
            srcs = (*c.r_base, c.r_outs[1])
            cids: tuple[int | None, ...] = (*range(n_cache), None)
        else:
            srcs = c.r_base
            cids = tuple(range(n_cache))
        _ar_rmsnorm_fwd_cohort(
            srcs,
            cids,
            sub_a,
            log_a,
            qar_t_r,
            gpa_t_r,
            l_loc,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            c.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
        )

    def _run_ar_f(c: _FwdCohort, l_loc: int, qar_t_r, gpf_t_r) -> None:
        _, _, _, _, sub_f, log_f = layer_cfg[l_loc]
        cur_ref = c.r_outs[2 * l_loc]  # r1/r3 on S0, r5/r7 on S1, r9/r11 on S2
        srcs = (*c.r_base, cur_ref)
        cids: tuple[int | None, ...] = (*range(n_cache), None)
        _ar_rmsnorm_fwd_cohort(
            srcs,
            cids,
            sub_f,
            log_f,
            qar_t_r,
            gpf_t_r,
            l_loc,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            c.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
        )

    def _mxu_wqgkv(c: _FwdCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _FwdCohort, wo_r, l_loc: int) -> None:
        _, _, _, skip_a, _, _ = layer_cfg[l_loc]
        dst = c.r_outs[2 * l_loc]
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if skip_a:
            skip_src = c.r_outs[1]  # r2 on S0, r6 on S1, r10 on S2
            dst[...] = (skip_src[...].astype(jnp.float32) + proj).astype(jnp.bfloat16)
        else:
            dst[...] = proj.astype(jnp.bfloat16)

    def _mxu_wgu(c: _FwdCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(c: _FwdCohort, wdn_r, l_loc: int) -> None:
        skip_src = c.r_outs[2 * l_loc]
        dst = c.r_outs[2 * l_loc + 1]
        dst[...] = (
            skip_src[...].astype(jnp.float32)
            + lax.dot_general(
                wdn_r[l_loc, :, :],
                c.act_t[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
        ).astype(jnp.bfloat16)

    def _kernel(*args):
        pos = 0
        # 1. Stage inputs
        if stage_idx == 0:
            x_ref = args[pos]
            pos += 1
            in_r_per_coh = [() for _ in range(n_coh)]
        else:
            x_ref = None
            in_r_per_coh = []
            for _ in range(n_coh):
                in_r_per_coh.append(tuple(args[pos : pos + n_cache]))
                pos += n_cache

        # 2. Weights
        wqgkv_r, wo_r, wgu_r, wdn_r = args[pos : pos + 4]
        pos += 4
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        qar_t_r, qar8_r, bht_r = args[pos : pos + 3]
        pos += 3
        if stage_idx == 2:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None

        # 3. Stage outputs: per cohort (r0 if S0) + 4 layer outs + lse_out; plus enc_out on S2
        r0_outs_per_coh: list[Any] = []
        r_outs_per_coh: list[tuple[Any, ...]] = []
        lse_per_coh: list[Any] = []
        if stage_idx == 0:
            for _ in range(n_coh):
                r0_outs_per_coh.append(args[pos])
                pos += 1
        for _ in range(n_coh):
            r_outs_per_coh.append(tuple(args[pos : pos + 4]))
            pos += 4
        for _ in range(n_coh):
            lse_per_coh.append(args[pos])
            pos += 1
        if stage_idx == 2:
            enc_out = args[pos]
            pos += 1
        else:
            enc_out = None

        # 4. Disjoint per-cohort scratch buffers
        cohorts: list[_FwdCohort] = []
        for ci in range(n_coh):
            if stage_idx == 0:
                rstd_cache = args[pos]
                pos += 1
                r_base = (r0_outs_per_coh[ci],)
            else:
                rstd_cache = None
                r_base = in_r_per_coh[ci]
            logits_cache, xin_t, ln_t, ag_t, big_t, act_t = args[pos : pos + 6]
            pos += 6
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _FwdCohort(
                    r_base=r_base,
                    r_outs=r_outs_per_coh[ci],
                    lse_out=lse_per_coh[ci],
                    rstd_cache=rstd_cache,
                    logits_cache=logits_cache,
                    xin_t=xin_t,
                    ln_t=ln_t,
                    ag_t=ag_t,
                    big_t=big_t,
                    act_t=act_t,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    s_buf=s_buf,
                    pT_buf=pT_buf,
                    row_off=ci * m_c,
                )
            )
        assert pos == len(args)

        @pl.when(pl.program_id(0) == 0)
        def _init():
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, None, n_slots)

        if not dual:
            c = cohorts[0]
            if stage_idx == 0:
                _transpose_entry_cohort(x_ref, c.r_base[0], W=W, sb_c=sb_c, row_off=0)
            for slot in range(n_cache):
                rs = _cache_rstd_vpu(
                    c.r_base[slot],
                    c.rstd_cache,
                    slot,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    save_rstd=(stage_idx == 0 and slot == 0),
                )
                _cache_logits_mxu(c.r_base[slot], qar8_r, rs, c.logits_cache, slot)
            for l_loc in range(2):
                _run_ar_a(c, l_loc, qar_t_r, gpa_t_r)
                _mxu_wqgkv(c, wqgkv_r, l_loc)
                _fwd_attn_qkv_prep_all(
                    c, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _fwd_attn_qkt_all(c, n_slots=n_slots)
                _fwd_attn_soft_all(
                    c, bht_r, l_loc, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb
                )
                _fwd_attn_pv_all(c, n_slots=n_slots)
                _fwd_attn_gate_all(c, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _mxu_wo(c, wo_r, l_loc)
                _run_ar_f(c, l_loc, qar_t_r, gpf_t_r)
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_fwd_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                _mxu_wdn(c, wdn_r, l_loc)
            if stage_idx == 2:
                _ar_rmsnorm_fwd_cohort(
                    (*c.r_base, c.r_outs[3]),
                    (0, 1, 2, None),
                    12,
                    4,
                    qar_t_r,
                    gfin_t_r,
                    None,
                    None,
                    c.logits_cache,
                    c.xin_t,
                    enc_out,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    transpose_out=True,
                    row_off=0,
                )
            return

        # Dual-512 (512A + 512B) Base-Pointer-Disjoint VPU || MXU Ping-Pong Schedule!
        ca, cb = cohorts[0], cohorts[1]

        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, ca.r_base[0], W=W, sb_c=sb_c, row_off=ca.row_off)
            rs_a = _cache_rstd_vpu(
                ca.r_base[0], ca.rstd_cache, 0, W=W, sb_c=sb_c, eps=eps, save_rstd=True
            )
            _cache_logits_mxu(ca.r_base[0], qar8_r, rs_a, ca.logits_cache, 0)
            _transpose_entry_cohort(x_ref, cb.r_base[0], W=W, sb_c=sb_c, row_off=cb.row_off)
            rs_b = _cache_rstd_vpu(
                cb.r_base[0], cb.rstd_cache, 0, W=W, sb_c=sb_c, eps=eps, save_rstd=True
            )
            _cache_logits_mxu(cb.r_base[0], qar8_r, rs_b, cb.logits_cache, 0)
        else:
            for slot in range(n_cache):
                rs_a = _cache_rstd_vpu(
                    ca.r_base[slot], None, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=False
                )
                _cache_logits_mxu(ca.r_base[slot], qar8_r, rs_a, ca.logits_cache, slot)
                rs_b = _cache_rstd_vpu(
                    cb.r_base[slot], None, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=False
                )
                _cache_logits_mxu(cb.r_base[slot], qar8_r, rs_b, cb.logits_cache, slot)

        # Layer 0
        _run_ar_a(ca, 0, qar_t_r, gpa_t_r)
        _mxu_wqgkv(ca, wqgkv_r, 0)
        _run_ar_a(cb, 0, qar_t_r, gpa_t_r)
        _mxu_wqgkv(cb, wqgkv_r, 0)
        _fwd_attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(ca, n_slots=n_slots)
        _fwd_attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(cb, n_slots=n_slots)
        _fwd_attn_soft_all(ca, bht_r, 0, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(ca, n_slots=n_slots)
        _fwd_attn_soft_all(cb, bht_r, 0, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(cb, n_slots=n_slots)
        _fwd_attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0)
        _fwd_attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 0)
        _run_ar_f(ca, 0, qar_t_r, gpf_t_r)
        _mxu_wgu(ca, wgu_r, 0)
        _run_ar_f(cb, 0, qar_t_r, gpf_t_r)
        _mxu_wgu(cb, wgu_r, 0)
        _swiglu_fwd_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 0)
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)

        # Seamless Layer 0 -> Layer 1 bridge: MXU(B): wdn(L0) || VPU(A): ar_rmsnorm(L1a)
        _mxu_wdn(cb, wdn_r, 0)
        _run_ar_a(ca, 1, qar_t_r, gpa_t_r)

        # Layer 1
        _mxu_wqgkv(ca, wqgkv_r, 1)
        _run_ar_a(cb, 1, qar_t_r, gpa_t_r)
        _mxu_wqgkv(cb, wqgkv_r, 1)
        _fwd_attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(ca, n_slots=n_slots)
        _fwd_attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _fwd_attn_qkt_all(cb, n_slots=n_slots)
        _fwd_attn_soft_all(ca, bht_r, 1, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(ca, n_slots=n_slots)
        _fwd_attn_soft_all(cb, bht_r, 1, H_pad=H_pad, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _fwd_attn_pv_all(cb, n_slots=n_slots)
        _fwd_attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 1)
        _fwd_attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 1)
        _run_ar_f(ca, 1, qar_t_r, gpf_t_r)
        _mxu_wgu(ca, wgu_r, 1)
        _run_ar_f(cb, 1, qar_t_r, gpf_t_r)
        _mxu_wgu(cb, wgu_r, 1)
        _swiglu_fwd_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 1)
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, 1)

        if stage_idx == 2:
            # Overlap sub_fin(A) behind wdn(B), then sub_fin(B)
            _ar_rmsnorm_fwd_cohort(
                (*ca.r_base, ca.r_outs[3]),
                (0, 1, 2, None),
                12,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                None,
                ca.logits_cache,
                ca.xin_t,
                enc_out,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=ca.row_off,
            )
            _ar_rmsnorm_fwd_cohort(
                (*cb.r_base, cb.r_outs[3]),
                (0, 1, 2, None),
                12,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                None,
                cb.logits_cache,
                cb.xin_t,
                enc_out,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=cb.row_off,
            )

    # Assemble specs & call arguments
    in_specs: list[Any] = []
    call_args: list[Any] = []
    if stage_idx == 0:
        in_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
        call_args.append(stage_inputs[0])
    else:
        for arr in stage_inputs:
            in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
            call_args.append(arr)

    in_specs.extend(
        [
            pl.BlockSpec((2, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, 2 * F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (qar_blk_idx, 0)),
            pl.BlockSpec((2, H, 128, 128), lambda i: (stage_idx, 0, 0, 0)),
        ]
    )
    call_args.extend(
        [
            wqgkv_all,
            wo_all,
            wgu_all,
            wdn_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            qar_t_all,
            qar_mat_all,
            bht_all,
        ]
    )
    if stage_idx == 2:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if stage_idx == 0:
        for _ in range(n_coh):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
    for _ in range(4 * n_coh):
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
    for _ in range(n_coh):
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, 2, sb_c, H_pad, 128), jnp.float32))
        out_specs.append(pl.BlockSpec((None, 2, sb_c, H_pad, 128), lambda i: (i, 0, 0, 0, 0)))
    if stage_idx == 2:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        if stage_idx == 0:
            scratch_list.append(pltpu.VMEM((1, 8, m_c), jnp.float32))  # rstd_cache (r0 only)
        scratch_list.extend(
            [
                pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # logits_cache
                pltpu.VMEM((W, m_c), jnp.float32),  # xin_t (restored!)
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ag_t
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_t
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # q_mat
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # k_mat
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # v_mat
                pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # s_buf
                pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # pT_buf
            ]
        )

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=f"hydra_bvt_s{stage_idx}_fwd",
        out_shape=tuple(out_shapes),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)


# Parameterized 6x1L Backward Stages (L5+fin, L4, L3, L2, L1, L0) at Dual-512 Ping-Pong!


def _layer_bwd_1l_pallas(
    layer_idx: int,
    coh_act_inputs: tuple[
        tuple[jax.Array, ...], ...
    ],  # per cohort: (*r_base, r_ffn_cur, [r_attn_cur], [r_fin_cur])
    coh_dr_inputs: tuple[
        tuple[jax.Array, ...], ...
    ],  # per cohort: () on L5; else (*dr_in_base, dcur_in)
    coh_lse_inputs: tuple[jax.Array, ...],  # per cohort: lse_pair [n_tiles, 2, sb_c, H_pad, 128]
    d_enc_tiled: jax.Array | None,  # [n_tiles, m_tile, W] bf16 on L5 only
    wqgkv_all,
    wqgkv_t_all,
    wo_t_all,
    wgu_all,
    wgu_t_all,
    wdn_t_all,
    gpa_t_all,
    gqt_all,
    gkt_all,
    gpf_t_all,
    qar_t_all,
    qar_mat_all,
    gfin_t,
    bht_all,
    *,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 1-layer Dual-512 Ping-Pong BWD Pallas kernel (`layer_idx` in `0..5`, explicit VMEM <= 64.2 MiB)."""
    assert 0 <= layer_idx <= 5
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots_qk = n_pairs * n_pairs_sb
    n_coh = 2 if dual else 1
    n_tiles, W, _ = coh_act_inputs[0][0].shape
    H_pad = coh_lse_inputs[0].shape[3]
    big_w = max(2 * F, 4 * W)

    # Exact layer metadata
    has_fin = layer_idx == 5
    has_attn_cur = (layer_idx % 2) == 1  # L5, L3, L1 have skip_a=True -> r_attn_cur + dcur_out
    is_l0 = layer_idx == 0
    n_cache = (layer_idx // 2) + 1  # L0/L1: 1 (r0); L2/L3: 2 (r0,r4); L4/L5: 3 (r0,r4,r8)
    qar_blk_idx = 1 if layer_idx >= 4 else 0
    sub_a = 2 * layer_idx
    sub_f = sub_a + 1
    log_a = sub_a - (8 if qar_blk_idx == 1 else 0)
    log_f = sub_f - (8 if qar_blk_idx == 1 else 0)
    n_qar_out = 3 if has_fin else 2
    lse_slot = layer_idx % 2
    max_M = n_cache + 1  # 2 (L0/L1), 3 (L2/L3), 4 (L4/L5)
    rpa2_slot = 1 + 3 * max_M  # 7 (L0/L1), 10 (L2/L3), 13 (L4/L5)
    meta_slots = rpa2_slot + 1
    n_dw_outs = 11 if has_fin else 10
    n_act_per_coh = len(coh_act_inputs[0])
    n_dr_in_per_coh = len(coh_dr_inputs[0])
    n_dr_out_per_coh = 0 if is_l0 else (n_cache + (1 if has_attn_cur else 0))

    def _load_mask_denc(c: _BwdCohort, denc_r) -> None:
        tok_ok_64_f = (
            jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (64, 128)) < 117
        ).astype(jnp.float32)
        for sb in range(sb_c):
            s0 = sb * 128
            r_src = c.row_off + s0
            for ch in range(0, W, 128):
                de_bf = jnp.swapaxes(denc_r[r_src : r_src + 128, ch : ch + 128], 0, 1)
                c.dln_t[ch : ch + 64, s0 : s0 + 128] = (
                    de_bf[0:64, :].astype(jnp.float32) * tok_ok_64_f
                )
                c.dln_t[ch + 64 : ch + 128, s0 : s0 + 128] = (
                    de_bf[64:128, :].astype(jnp.float32) * tok_ok_64_f
                )

    def _run_sub_fin(c: _BwdCohort, denc_r, qar_t_r, gfin_t_r, dqar_t_acc, dgfin_t_acc) -> None:
        _load_mask_denc(c, denc_r)
        srcs_fin = (*c.r_base, c.r_fin_cur)
        cids_fin: tuple[int | None, ...] = (0, 1, 2, None)
        _ar_rmsnorm_recomp_cohort(
            srcs_fin,
            cids_fin,
            12,
            4,
            qar_t_r,
            gfin_t_r,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            None,
            c.meta_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
        )
        d_dsts_fin = tuple((acc, "zero", None) for acc in (*c.dr_acc_base, c.dcur_acc))
        _ar_rmsnorm_bwd_accum_cohort(
            srcs_fin,
            d_dsts_fin,
            qar_t_r,
            12,
            2,
            gfin_t_r,
            c.dln_t,
            c.xin_t,
            c.meta_t,
            rpa2_slot,
            dqar_t_acc,
            dgfin_t_acc,
            W=W,
            sb_c=sb_c,
        )

    def _ffn_dy_ref(c: _BwdCohort):
        return c.dy_t if has_fin else c.dcur_in

    def _vpu_ffn_prep(c: _BwdCohort, qar_t_r, gpf_t_r) -> None:
        if has_fin:
            _copy_t_tile(c.dcur_acc, c.dy_t, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        srcs_f = (*c.r_base, c.r_ffn_cur)
        cids_f: tuple[int | None, ...] = (*range(n_cache), None)
        _ar_rmsnorm_recomp_cohort(
            srcs_f,
            cids_f,
            sub_f,
            log_f,
            qar_t_r,
            gpf_t_r,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            c.ln_t,
            c.meta_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
        )

    def _mxu_ffn_fwd_dact(c: _BwdCohort, wgu_r, wdn_t_r) -> None:
        dy_ref = _ffn_dy_ref(c)
        c.big_a[0 : 2 * F, :] = lax.dot_general(
            wgu_r[...], c.ln_t[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        c.dact_t[...] = lax.dot_general(
            wdn_t_r[...], dy_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

    def _mxu_ffn_dln(c: _BwdCohort, wgu_t_r) -> None:
        c.dln_t[...] = lax.dot_general(
            wgu_t_r[...],
            c.big_b[0 : 2 * F, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_ffn_dw(c: _BwdCohort, dwdn_acc, dwgu_t_acc) -> None:
        dy_ref = _ffn_dy_ref(c)
        dwdn_acc[...] = dwdn_acc[...] + lax.dot_general(
            dy_ref[...], c.act_t[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        )
        dwgu_t_acc[...] = dwgu_t_acc[...] + lax.dot_general(
            c.ln_t[...],
            c.big_b[0 : 2 * F, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _vpu_ffn_ar_bwd(c: _BwdCohort, qar_t_r, gpf_t_r, dqar_t_acc, dgpf_t_acc) -> None:
        srcs_f = (*c.r_base, c.r_ffn_cur)
        if has_fin:
            d_dsts_f = tuple((acc, None, None) for acc in (*c.dr_acc_base, c.dcur_acc))
        else:
            d_dsts_f = tuple(
                (acc, init_r, None)
                for acc, init_r in zip((*c.dr_acc_base, c.dcur_acc), (*c.dr_in_base, c.dcur_in))
            )
        _ar_rmsnorm_bwd_accum_cohort(
            srcs_f,
            d_dsts_f,
            qar_t_r,
            sub_f,
            1,
            gpf_t_r,
            c.dln_t,
            c.xin_t,
            c.meta_t,
            rpa2_slot,
            dqar_t_acc,
            dgpf_t_acc,
            W=W,
            sb_c=sb_c,
        )

    def _vpu_attn_prep(c: _BwdCohort, qar_t_r, gpa_t_r) -> None:
        _copy_t_tile(c.dcur_acc, c.dy_t, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        if has_attn_cur:
            srcs_a = (*c.r_base, c.r_attn_cur)
            cids_a: tuple[int | None, ...] = (*range(n_cache), None)
        else:
            srcs_a = c.r_base
            cids_a = tuple(range(n_cache))
        _ar_rmsnorm_recomp_cohort(
            srcs_a,
            cids_a,
            sub_a,
            log_a,
            qar_t_r,
            gpa_t_r,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            c.ln_t,
            c.meta_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
        )

    def _mxu_attn_fwd_dog(c: _BwdCohort, wqgkv_r, wo_t_r) -> None:
        c.big_a[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[...], c.ln_t[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)
        c.dact_t[0:W, :] = lax.dot_general(
            wo_t_r[...], c.dy_t[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
        ).astype(jnp.bfloat16)

    def _mxu_attn_dwo(c: _BwdCohort, dwo_acc) -> None:
        dwo_acc[...] = dwo_acc[...] + lax.dot_general(
            c.dy_t[...],
            c.act_t[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_attn_dln(c: _BwdCohort, wqgkv_t_r) -> None:
        c.dln_t[...] = lax.dot_general(
            wqgkv_t_r[...],
            c.big_b[0 : 4 * W, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_attn_dwqgkv(c: _BwdCohort, dwqgkv_t_acc) -> None:
        dwqgkv_t_acc[...] = dwqgkv_t_acc[...] + lax.dot_general(
            c.ln_t[...],
            c.big_b[0 : 4 * W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _vpu_attn_ar_bwd(c: _BwdCohort, qar_t_r, gpa_t_r, dqar_t_acc, dgpa_t_acc, dr0_out) -> None:
        if has_attn_cur:
            srcs_a = (*c.r_base, c.r_attn_cur)
            d_dsts_a = tuple(
                (acc, None, out_r)
                for acc, out_r in zip((*c.dr_acc_base, c.dcur_acc), (*c.dr_out_base, c.dcur_out))
            )
            tr_out = None
        elif is_l0:
            srcs_a = c.r_base
            d_dsts_a = ((c.dr_acc_base[0], None, None),)
            tr_out = dr0_out
        else:
            srcs_a = c.r_base
            d_dsts_a = tuple((acc, None, out_r) for acc, out_r in zip(c.dr_acc_base, c.dr_out_base))
            tr_out = None
        _ar_rmsnorm_bwd_accum_cohort(
            srcs_a,
            d_dsts_a,
            qar_t_r,
            sub_a,
            0,
            gpa_t_r,
            c.dln_t,
            c.xin_t,
            c.meta_t,
            rpa2_slot,
            dqar_t_acc,
            dgpa_t_acc,
            W=W,
            sb_c=sb_c,
            transpose_out_m1=tr_out,
            row_off=c.row_off,
        )

    def _bwd_kernel(*args):
        pos = 0
        # 1. Per-cohort streaming inputs
        act_per_coh = []
        for _ in range(n_coh):
            act_per_coh.append(tuple(args[pos : pos + n_act_per_coh]))
            pos += n_act_per_coh
        dr_in_per_coh = []
        for _ in range(n_coh):
            dr_in_per_coh.append(tuple(args[pos : pos + n_dr_in_per_coh]))
            pos += n_dr_in_per_coh
        lse_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if has_fin:
            denc_r = args[pos]
            pos += 1
        else:
            denc_r = None

        # 2. 1-layer weights
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r = args[pos : pos + 6]
        pos += 6
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        qar_t_r, qar8_r, bht_r = args[pos : pos + 3]
        pos += 3
        if has_fin:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None

        # 3. Streaming gradient outputs + HBM dW outputs
        if is_l0:
            dr0_out = args[pos]
            pos += 1
            dr_out_per_coh = [() for _ in range(n_coh)]
        else:
            dr0_out = None
            dr_out_per_coh = []
            for _ in range(n_coh):
                dr_out_per_coh.append(tuple(args[pos : pos + n_dr_out_per_coh]))
                pos += n_dr_out_per_coh

        dw_outs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs

        # 4. Shared 1L dW accumulators
        dw_accs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs
        if has_fin:
            (
                dwqgkv_t_acc,
                dwo_acc,
                dwgu_t_acc,
                dwdn_acc,
                dgpa_t_acc,
                dgqt_acc,
                dgkt_acc,
                dgpf_t_acc,
                dqar_t_acc,
                dgfin_t_acc,
                dssum_acc,
            ) = dw_accs
        else:
            (
                dwqgkv_t_acc,
                dwo_acc,
                dwgu_t_acc,
                dwdn_acc,
                dgpa_t_acc,
                dgqt_acc,
                dgkt_acc,
                dgpf_t_acc,
                dqar_t_acc,
                dssum_acc,
            ) = dw_accs
            dgfin_t_acc = None

        # 5. Disjoint per-cohort VMEM scratch buffers
        cohorts: list[_BwdCohort] = []
        for ci in range(n_coh):
            acts = act_per_coh[ci]
            r_base = acts[0:n_cache]
            r_ffn_cur = acts[n_cache]
            a_p = n_cache + 1
            r_attn_cur = acts[a_p] if has_attn_cur else None
            if has_attn_cur:
                a_p += 1
            r_fin_cur = acts[a_p] if has_fin else None

            drs_in = dr_in_per_coh[ci]
            dr_in_base = drs_in[0:n_cache] if not has_fin else ()
            dcur_in = drs_in[n_cache] if not has_fin else None

            drs_out = dr_out_per_coh[ci]
            dr_out_base = drs_out[0:n_cache] if not is_l0 else ()
            dcur_out = drs_out[n_cache] if has_attn_cur else None

            dr_acc_base = tuple(args[pos : pos + n_cache])
            pos += n_cache
            dcur_acc = args[pos]
            pos += 1
            rstd_cache, logits_cache = args[pos : pos + 2]
            pos += 2
            xin_t, ln_t, dy_t, dln_t, meta_t = args[pos : pos + 5]
            pos += 5
            big_a, big_b, act_t, dact_t = args[pos : pos + 4]
            pos += 4
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf = args[pos : pos + 9]
            pos += 9

            cohorts.append(
                _BwdCohort(
                    r_base=r_base,
                    r_ffn_cur=r_ffn_cur,
                    r_attn_cur=r_attn_cur,
                    r_fin_cur=r_fin_cur,
                    dr_in_base=dr_in_base,
                    dcur_in=dcur_in,
                    lse_r=lse_per_coh[ci],
                    dr_out_base=dr_out_base,
                    dcur_out=dcur_out,
                    row_off=ci * m_c,
                    dr_acc_base=dr_acc_base,
                    dcur_acc=dcur_acc,
                    rstd_cache=rstd_cache,
                    logits_cache=logits_cache,
                    xin_t=xin_t,
                    ln_t=ln_t,
                    dy_t=dy_t,
                    dln_t=dln_t,
                    meta_t=meta_t,
                    big_a=big_a,
                    big_b=big_b,
                    act_t=act_t,
                    dact_t=dact_t,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    do_mat=do_mat,
                    s_buf=s_buf,
                    dv_buf=dv_buf,
                    pT_buf=pT_buf,
                    r_buf=r_buf,
                    D_buf=D_buf,
                )
            )

        dma_sems = args[pos]
        pos += 1
        assert pos == len(args)

        pid = pl.program_id(0)

        @pl.when(pid == 0)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((n_qar_out, W, 128), dtype=jnp.float32)
            if has_fin:
                dgfin_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((H, 128, 128), dtype=jnp.float32)
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, c.do_mat, n_slots_qk, n_pairs_sb)

        if not dual:
            # Single-cohort fallback (tiny tests n_sb < 8)
            c = cohorts[0]
            for slot in range(n_cache):
                rs = _cache_rstd_vpu(
                    c.r_base[slot], c.rstd_cache, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=True
                )
                _cache_logits_mxu(c.r_base[slot], qar8_r, rs, c.logits_cache, slot)
            if has_fin:
                _run_sub_fin(c, denc_r, qar_t_r, gfin_t_r, dqar_t_acc, dgfin_t_acc)
            _vpu_ffn_prep(c, qar_t_r, gpf_t_r)
            _mxu_ffn_fwd_dact(c, wgu_r, wdn_t_r)
            _swiglu_bwd_cohort(c.big_a, c.dact_t, c.act_t, c.big_b, F=F, sb_c=sb_c)
            _mxu_ffn_dln(c, wgu_t_r)
            _mxu_ffn_dw(c, dwdn_acc, dwgu_t_acc)
            _vpu_ffn_ar_bwd(c, qar_t_r, gpf_t_r, dqar_t_acc, dgpf_t_acc)

            _vpu_attn_prep(c, qar_t_r, gpa_t_r)
            _mxu_attn_fwd_dog(c, wqgkv_r, wo_t_r)
            for p in range(n_pairs):
                _bwd_p_qk(c, p, gqt_r, gkt_r, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
                _bwd_p_qkt(c, p, n_pairs_sb=n_pairs_sb)
                _bwd_p_softv(c, p, bht_r, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_pv(c, n_pairs_sb=n_pairs_sb)
                _bwd_p_gate(c, p, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_dvdp(c, n_pairs_sb=n_pairs_sb)
                _bwd_p_ds(c, p, dssum_acc, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_dqdk(c, p, n_pairs_sb=n_pairs_sb)
                _bwd_p_qknb(c, p, gqt_r, gkt_r, dgqt_acc, dgkt_acc, W=W, n_pairs_sb=n_pairs_sb)
            _mxu_attn_dwo(c, dwo_acc)
            _mxu_attn_dln(c, wqgkv_t_r)
            _mxu_attn_dwqgkv(c, dwqgkv_t_acc)
            _vpu_attn_ar_bwd(c, qar_t_r, gpa_t_r, dqar_t_acc, dgpa_t_acc, dr0_out)
        else:
            # Dual-512 (512A + 512B) Base-Pointer-Disjoint VPU || MXU Ping-Pong Schedule!
            ca, cb = cohorts[0], cohorts[1]

            # Prologue: interleaved rstd + logits caching across A || B
            for slot in range(n_cache):
                rs_a = _cache_rstd_vpu(
                    ca.r_base[slot], ca.rstd_cache, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=True
                )
                _cache_logits_mxu(ca.r_base[slot], qar8_r, rs_a, ca.logits_cache, slot)
                rs_b = _cache_rstd_vpu(
                    cb.r_base[slot], cb.rstd_cache, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=True
                )
                _cache_logits_mxu(cb.r_base[slot], qar8_r, rs_b, cb.logits_cache, slot)

            # Step 1: VPU(A) FFN prep (+ sub_fin on L5)
            if has_fin:
                _run_sub_fin(ca, denc_r, qar_t_r, gfin_t_r, dqar_t_acc, dgfin_t_acc)
            _vpu_ffn_prep(ca, qar_t_r, gpf_t_r)

            # Step 2: MXU(A): wgu + wdn_t (3,072 cyc) || VPU(B): (+ sub_fin on L5) + ffn_prep
            _mxu_ffn_fwd_dact(ca, wgu_r, wdn_t_r)
            if has_fin:
                _run_sub_fin(cb, denc_r, qar_t_r, gfin_t_r, dqar_t_acc, dgfin_t_acc)
            _vpu_ffn_prep(cb, qar_t_r, gpf_t_r)

            # Step 3: MXU(B): wgu + wdn_t (3,072 cyc) || VPU(A): swiglu_bwd
            _mxu_ffn_fwd_dact(cb, wgu_r, wdn_t_r)
            _swiglu_bwd_cohort(ca.big_a, ca.dact_t, ca.act_t, ca.big_b, F=F, sb_c=sb_c)

            # Step 4: MXU(A): wgu_t + dwdn + dwgu_t (5,120 cyc) || VPU(B): swiglu_bwd
            _mxu_ffn_dln(ca, wgu_t_r)
            _mxu_ffn_dw(ca, dwdn_acc, dwgu_t_acc)
            _swiglu_bwd_cohort(cb.big_a, cb.dact_t, cb.act_t, cb.big_b, F=F, sb_c=sb_c)

            # Step 5a: MXU(B): dln_b = wgu_t @ dgu_b (2,048 cyc) || VPU(A): ar_bwd(ffn)
            _mxu_ffn_dln(cb, wgu_t_r)
            _vpu_ffn_ar_bwd(ca, qar_t_r, gpf_t_r, dqar_t_acc, dgpf_t_acc)

            # Step 5b: MXU(B): dwdn + dwgu_t (3,072 cyc) || VPU(A): attn_prep + VPU(B): ar_bwd(ffn)
            # (Zero conflict: dwdn/dwgu read dy_b/act_b/ln_b/big_b_b; ar_bwd(B) touches dln_b/xin_b/meta_b/d*_acc_b!)
            _mxu_ffn_dw(cb, dwdn_acc, dwgu_t_acc)
            _vpu_attn_prep(ca, qar_t_r, gpa_t_r)
            _vpu_ffn_ar_bwd(cb, qar_t_r, gpf_t_r, dqar_t_acc, dgpf_t_acc)

            # Step 6: MXU(A): wqgkv + wo_t (2,048 cyc) || VPU(B): attn_prep
            _mxu_attn_fwd_dog(ca, wqgkv_r, wo_t_r)
            _vpu_attn_prep(cb, qar_t_r, gpa_t_r)

            # Step 7: MXU(B): wqgkv + wo_t (2,048 cyc) || VPU(A): QK-norm ALL n_pairs into 3-pair q_mat/k_mat!
            _mxu_attn_fwd_dog(cb, wqgkv_r, wo_t_r)
            for p in range(n_pairs):
                _bwd_p_qk(ca, p, gqt_r, gkt_r, W=W, n_pairs_sb=n_pairs_sb, eps=eps)

            # Step 8: Head-pair ping-pong (A || B) across all `n_pairs` + fused `dwo(A)` & `dwo(B)` overlap!
            for p in range(n_pairs):
                _bwd_p_qkt(ca, p, n_pairs_sb=n_pairs_sb)
                if p > 0:
                    _bwd_p_qknb(
                        cb, p - 1, gqt_r, gkt_r, dgqt_acc, dgkt_acc, W=W, n_pairs_sb=n_pairs_sb
                    )
                _bwd_p_qk(cb, p, gqt_r, gkt_r, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
                _bwd_p_qkt(cb, p, n_pairs_sb=n_pairs_sb)
                _bwd_p_softv(ca, p, bht_r, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_pv(ca, n_pairs_sb=n_pairs_sb)
                _bwd_p_softv(cb, p, bht_r, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_pv(cb, n_pairs_sb=n_pairs_sb)
                _bwd_p_gate(ca, p, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_dvdp(ca, n_pairs_sb=n_pairs_sb)
                if p == n_pairs - 1:
                    _mxu_attn_dwo(ca, dwo_acc)
                _bwd_p_gate(cb, p, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_dvdp(cb, n_pairs_sb=n_pairs_sb)
                if p == n_pairs - 1:
                    _mxu_attn_dwo(cb, dwo_acc)
                _bwd_p_ds(ca, p, dssum_acc, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_dqdk(ca, p, n_pairs_sb=n_pairs_sb)
                _bwd_p_ds(cb, p, dssum_acc, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_p_dqdk(cb, p, n_pairs_sb=n_pairs_sb)
                _bwd_p_qknb(ca, p, gqt_r, gkt_r, dgqt_acc, dgkt_acc, W=W, n_pairs_sb=n_pairs_sb)

            # Step 9: Epilogue — overlap `dln`/`dwqgkv_t` behind final `qknb(B)` and `ar_bwd(A)`/`ar_bwd(B)`!
            _mxu_attn_dln(ca, wqgkv_t_r)
            _bwd_p_qknb(
                cb, n_pairs - 1, gqt_r, gkt_r, dgqt_acc, dgkt_acc, W=W, n_pairs_sb=n_pairs_sb
            )
            _mxu_attn_dwqgkv(ca, dwqgkv_t_acc)
            _mxu_attn_dln(cb, wqgkv_t_r)
            _vpu_attn_ar_bwd(ca, qar_t_r, gpa_t_r, dqar_t_acc, dgpa_t_acc, dr0_out)
            _mxu_attn_dwqgkv(cb, dwqgkv_t_acc)
            _vpu_attn_ar_bwd(cb, qar_t_r, gpa_t_r, dqar_t_acc, dgpa_t_acc, dr0_out)

        @pl.when(pid == n_tiles - 1)
        def _flush():
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx])
                for idx, (src_r, dst_r) in enumerate(zip(dw_accs, dw_outs))
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    # Assemble in_specs, out_shape, out_specs, scratch_shapes, call_args
    in_specs: list[Any] = []
    call_args: list[Any] = []
    for ci in range(n_coh):
        for arr in coh_act_inputs[ci]:
            in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
            call_args.append(arr)
    for ci in range(n_coh):
        for arr in coh_dr_inputs[ci]:
            in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
            call_args.append(arr)
    for ci in range(n_coh):
        in_specs.append(pl.BlockSpec((None, 1, sb_c, H_pad, 128), lambda i: (i, lse_slot, 0, 0, 0)))
        call_args.append(coh_lse_inputs[ci])
    if has_fin:
        in_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
        call_args.append(d_enc_tiled)

    # 1L weights (leading layer dim squeezed via None!)
    in_specs.extend(
        [
            pl.BlockSpec((None, 4 * W, W), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, W, 4 * W), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, W, W), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, 2 * F, W), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, W, 2 * F), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, F, W), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, W, 128), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, W, 128), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, W, 128), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((None, W, 128), lambda i: (layer_idx, 0, 0)),
            pl.BlockSpec((13, W, 128), lambda i: (0, 0, 0)),
            pl.BlockSpec((8, W), lambda i: (qar_blk_idx, 0)),
            pl.BlockSpec((None, H, 128, 128), lambda i: (layer_idx, 0, 0, 0)),
        ]
    )
    call_args.extend(
        [
            wqgkv_all,
            wqgkv_t_all,
            wo_t_all,
            wgu_all,
            wgu_t_all,
            wdn_t_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            qar_t_all,
            qar_mat_all,
            bht_all,
        ]
    )
    if has_fin:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)

    # Streaming gradient outputs + HBM dW outputs
    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_l0:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
    else:
        for _ in range(n_coh * n_dr_out_per_coh):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))

    dw_shape_list = [
        (W, 4 * W),
        (W, W),
        (W, 2 * F),
        (W, F),
        (W, 128),
        (W, 128),
        (W, 128),
        (W, 128),
        (n_qar_out, W, 128),
    ]
    if has_fin:
        dw_shape_list.append((W, 128))
    dw_shape_list.append((H, 128, 128))

    for shp in dw_shape_list:
        out_shapes.append(jax.ShapeDtypeStruct(shp, jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    # Scratch shapes: shared 1L dW accumulators + disjoint per-cohort scratch + DMA sems
    scratch_list: list[Any] = [pltpu.VMEM(shp, jnp.float32) for shp in dw_shape_list]
    for _ in range(n_coh):
        for _ in range(n_cache):
            scratch_list.append(pltpu.VMEM((W, m_c), jnp.float32))  # dr_acc_base
        scratch_list.extend(
            [
                pltpu.VMEM((W, m_c), jnp.float32),  # dcur_acc
                pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # rstd_cache
                pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # logits_cache
                pltpu.VMEM((W, m_c), jnp.float32),  # xin_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # dy_t
                pltpu.VMEM((W, m_c), jnp.float32),  # dln_t
                pltpu.VMEM((meta_slots, 8, m_c), jnp.float32),  # meta_t
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_a
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_b
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t (reused as ag_t)
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # dact_t (reused as dog_t)
                pltpu.VMEM((n_slots_qk, 256, 256), jnp.bfloat16),  # q_mat (3-pair)
                pltpu.VMEM((n_slots_qk, 256, 256), jnp.bfloat16),  # k_mat (3-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # v_mat (1-slot)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # do_mat (1-slot)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # s_buf (1-slot)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # dv_buf (1-slot)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # pT_buf (1-slot)
                pltpu.VMEM((n_slots_qk, 64, 128), jnp.float32),  # r_buf (3-pair)
                pltpu.VMEM((n_pairs_sb, 32, 128), jnp.float32),  # D_buf (1-slot)
            ]
        )
    scratch_list.append(pltpu.SemaphoreType.DMA((n_dw_outs,)))

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name=f"hydra_bvt_l{layer_idx}_bwd",
        out_shape=tuple(out_shapes),
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            ("arbitrary",),
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)


# Unified @jax.custom_vjp wrapper (3x2L Fwd + 6x1L Bwd at Dual-512 m_tile=1024, zero HBM re-layout)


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


def _resolve_tiling(n_sb_orig: int) -> tuple[bool, int, int, int, int]:
    """Return `(dual, sb_c, sb_per_tile, pad_sb, n_sb_pad)` for input `n_sb_orig`."""
    if n_sb_orig >= 8:
        pad_sb = (8 - (n_sb_orig % 8)) % 8
        return True, 4, 8, pad_sb, n_sb_orig + pad_sb
    sb_c = 4 if n_sb_orig == 4 else 2
    return False, sb_c, sb_c, 0, n_sb_orig


def make_backbone_vert_train_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build Wave-10 Dual-512 Ping-Pong 3x2L Fwd + 6x1L Bwd vertical training backbone operator."""
    et_arr = np.asarray(edge_type_39, dtype=np.int32)

    def _run_fwd_stages(
        r0_sb: jax.Array,
        wq,
        wo,
        wg,
        wd,
        gpa_t,
        gq_t,
        gk_t,
        gpf_t,
        qar_t,
        qarm,
        gfin_bf,
        bht,
        H: int,
        F: int,
        eps: float,
    ):
        n_sb_orig, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig)
        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            r0_bf = jnp.pad(r0_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0))
        r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)

        s0 = _stage_fwd_2l_pallas(
            0,
            (r0_tiled,),
            wq,
            wo,
            wg,
            wd,
            gpa_t,
            gq_t,
            gk_t,
            gpf_t,
            qar_t,
            qarm,
            bht,
            None,
            H=H,
            F=F,
            eps=eps,
            sb_c=sb_c,
            dual=dual,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
        )
        if dual:
            r0_a, r0_b, r1_a, r2_a, r3_a, r4_a, r1_b, r2_b, r3_b, r4_b, lse_01_a, lse_01_b = s0
            s1 = _stage_fwd_2l_pallas(
                1,
                (r0_a, r4_a, r0_b, r4_b),
                wq,
                wo,
                wg,
                wd,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                qar_t,
                qarm,
                bht,
                None,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=True,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            r5_a, r6_a, r7_a, r8_a, r5_b, r6_b, r7_b, r8_b, lse_23_a, lse_23_b = s1
            s2 = _stage_fwd_2l_pallas(
                2,
                (r0_a, r4_a, r8_a, r0_b, r4_b, r8_b),
                wq,
                wo,
                wg,
                wd,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                qar_t,
                qarm,
                bht,
                gfin_bf,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=True,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            r9_a, r10_a, r11_a, r12_a, r9_b, r10_b, r11_b, r12_b, lse_45_a, lse_45_b, enc_tiled = s2
            saved_acts = (
                (r0_a, r1_a, r2_a, r3_a, r4_a, r5_a, r6_a, r7_a, r8_a, r9_a, r10_a, r11_a, r12_a),
                (r0_b, r1_b, r2_b, r3_b, r4_b, r5_b, r6_b, r7_b, r8_b, r9_b, r10_b, r11_b, r12_b),
            )
            saved_lses = ((lse_01_a, lse_23_a, lse_45_a), (lse_01_b, lse_23_b, lse_45_b))
        else:
            r0_a, r1_a, r2_a, r3_a, r4_a, lse_01_a = s0
            s1 = _stage_fwd_2l_pallas(
                1,
                (r0_a, r4_a),
                wq,
                wo,
                wg,
                wd,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                qar_t,
                qarm,
                bht,
                None,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=False,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            r5_a, r6_a, r7_a, r8_a, lse_23_a = s1
            s2 = _stage_fwd_2l_pallas(
                2,
                (r0_a, r4_a, r8_a),
                wq,
                wo,
                wg,
                wd,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                qar_t,
                qarm,
                bht,
                gfin_bf,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=False,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            r9_a, r10_a, r11_a, r12_a, lse_45_a, enc_tiled = s2
            saved_acts = (
                (r0_a, r1_a, r2_a, r3_a, r4_a, r5_a, r6_a, r7_a, r8_a, r9_a, r10_a, r11_a, r12_a),
            )
            saved_lses = ((lse_01_a, lse_23_a, lse_45_a),)

        enc_sb = enc_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            enc_sb = enc_sb[:n_sb_orig]
        return enc_sb, saved_acts, saved_lses

    @partial(jax.custom_vjp, nondiff_argnums=(17, 18, 19))
    def _vert_6l_op(
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; >=8 unlocks Dual-512 m_tile=1024!)
        wqgkv_all,
        wqgkv_t_all,
        wo_all,
        wo_t_all,
        wgu_all,
        wgu_t_all,
        wdn_all,
        wdn_t_all,
        gpa_t_all,
        gqt_all,
        gkt_all,
        gpf_t_all,
        qar_t_all,
        qar_mat_all,
        gfin_t,
        bht_all,
        H: int,
        F: int,
        eps: float,
    ) -> jax.Array:
        enc_sb, _, _ = _run_fwd_stages(
            r0_sb,
            wqgkv_all.astype(jnp.bfloat16),
            wo_all.astype(jnp.bfloat16),
            wgu_all.astype(jnp.bfloat16),
            wdn_all.astype(jnp.bfloat16),
            gpa_t_all.astype(jnp.bfloat16),
            gqt_all.astype(jnp.bfloat16),
            gkt_all.astype(jnp.bfloat16),
            gpf_t_all.astype(jnp.bfloat16),
            qar_t_all.astype(jnp.bfloat16),
            qar_mat_all.astype(jnp.bfloat16),
            gfin_t.astype(jnp.bfloat16),
            bht_all.astype(jnp.float32),
            H,
            F,
            eps,
        )
        return enc_sb

    def _fwd(
        r0_sb,
        wqgkv_all,
        wqgkv_t_all,
        wo_all,
        wo_t_all,
        wgu_all,
        wgu_t_all,
        wdn_all,
        wdn_t_all,
        gpa_t_all,
        gqt_all,
        gkt_all,
        gpf_t_all,
        qar_t_all,
        qar_mat_all,
        gfin_t,
        bht_all,
        H,
        F,
        eps,
    ):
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

        enc_sb, saved_acts, saved_lses = _run_fwd_stages(
            r0_sb, wq, wo, wg, wd, gpa_t, gq_t, gk_t, gpf_t, qar_t, qarm, gfin_bf, bht, H, F, eps
        )
        all_inputs = (
            r0_sb,
            wqgkv_all,
            wqgkv_t_all,
            wo_all,
            wo_t_all,
            wgu_all,
            wgu_t_all,
            wdn_all,
            wdn_t_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            qar_t_all,
            qar_mat_all,
            gfin_t,
            bht_all,
        )
        dt_carriers = tuple(jnp.empty((0,), dtype=a.dtype) for a in all_inputs)
        res = (
            saved_acts,
            saved_lses,
            wq,
            wq_t,
            wo_t,
            wg,
            wg_t,
            wd_t,
            gpa_t,
            gq_t,
            gk_t,
            gpf_t,
            qar_t,
            qarm,
            gfin_bf,
            bht,
            dt_carriers,
        )
        return enc_sb, res

    def _bwd(H, F, eps, res, d_enc_sb):
        (
            saved_acts,
            saved_lses,
            wq,
            wq_t,
            wo_t,
            wg,
            wg_t,
            wd_t,
            gpa_t,
            gq_t,
            gk_t,
            gpf_t,
            qar_t,
            qarm,
            gfin_bf,
            bht,
            dt_carriers,
        ) = res
        n_sb_orig, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig)
        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1

        d_enc_bf = d_enc_sb if d_enc_sb.dtype == jnp.bfloat16 else d_enc_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            d_enc_bf = jnp.pad(
                d_enc_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
        d_enc_tiled = d_enc_bf.reshape(n_tiles, m_tile, W)

        def _split_dr(
            outs_tuple: tuple[jax.Array, ...], n_per_coh: int
        ) -> tuple[tuple[jax.Array, ...], ...]:
            return tuple(outs_tuple[ci * n_per_coh : (ci + 1) * n_per_coh] for ci in range(n_coh))

        # Per-layer backward specifications: (layer_idx, act_indices, lse_stage_idx, n_dr_out_per_coh)
        layer_specs = (
            (5, (0, 4, 8, 11, 10, 12), 2, 4),
            (4, (0, 4, 8, 9), 2, 3),
            (3, (0, 4, 7, 6), 1, 3),
            (2, (0, 4, 5), 1, 2),
            (1, (0, 3, 2), 0, 2),
            (0, (0, 1), 0, 0),
        )

        dw_by_layer: dict[int, tuple[jax.Array, ...]] = {}
        dgfin_t: jax.Array | None = None
        dr_carry: tuple[tuple[jax.Array, ...], ...] = tuple(() for _ in range(n_coh))
        dr0_tiled: jax.Array | None = None

        for l_idx, act_idxs, lse_stg, n_dr_out in layer_specs:
            coh_acts = tuple(tuple(saved_acts[ci][k] for k in act_idxs) for ci in range(n_coh))
            coh_lses = tuple(saved_lses[ci][lse_stg] for ci in range(n_coh))
            res_l = _layer_bwd_1l_pallas(
                l_idx,
                coh_acts,
                dr_carry,
                coh_lses,
                d_enc_tiled if l_idx == 5 else None,
                wq,
                wq_t,
                wo_t,
                wg,
                wg_t,
                wd_t,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                qar_t,
                qarm,
                gfin_bf if l_idx == 5 else None,
                bht,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            if l_idx == 0:
                dr0_tiled = res_l[0]
                dw_l = res_l[1:]
            else:
                n_stream = n_coh * n_dr_out
                dr_carry = _split_dr(res_l[:n_stream], n_dr_out)
                dw_l = res_l[n_stream:]
            if l_idx == 5:
                # (dwqgkv_t, dwo, dwgu_t, dwdn, dgpa_t, dgqt, dgkt, dgpf_t, dqar_t[3], dgfin_t, dssum)
                dgfin_t = dw_l[9]
                dw_by_layer[5] = (*dw_l[:9], dw_l[10])
            else:
                dw_by_layer[l_idx] = dw_l

        assert dr0_tiled is not None and dgfin_t is not None
        dr0_sb = dr0_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            dr0_sb = dr0_sb[:n_sb_orig]

        z_wq = jnp.zeros((6, 4 * W, W), dtype=jnp.float32)
        z_wot = jnp.zeros((6, W, W), dtype=jnp.float32)
        z_wg = jnp.zeros((6, 2 * F, W), dtype=jnp.float32)
        z_wdt = jnp.zeros((6, F, W), dtype=jnp.float32)
        z_qarm = jnp.zeros((16, W), dtype=jnp.float32)

        raw_grads = (
            dr0_sb,
            z_wq,
            jnp.stack([dw_by_layer[l][0] for l in range(6)], axis=0),
            jnp.stack([dw_by_layer[l][1] for l in range(6)], axis=0),
            z_wot,
            z_wg,
            jnp.stack([dw_by_layer[l][2] for l in range(6)], axis=0),
            jnp.stack([dw_by_layer[l][3] for l in range(6)], axis=0),
            z_wdt,
            jnp.stack([dw_by_layer[l][4] for l in range(6)], axis=0),
            jnp.stack([dw_by_layer[l][5] for l in range(6)], axis=0),
            jnp.stack([dw_by_layer[l][6] for l in range(6)], axis=0),
            jnp.stack([dw_by_layer[l][7] for l in range(6)], axis=0),
            jnp.concatenate([dw_by_layer[l][8] for l in range(6)], axis=0),
            z_qarm,
            dgfin_t,
            jnp.stack([dw_by_layer[l][9] for l in range(6)], axis=0),
        )
        return tuple(g.astype(dt.dtype) for g, dt in zip(raw_grads, dt_carriers))

    _vert_6l_op.defvjp(_fwd, _bwd)

    def _run_prestacked_sb(
        stacked_w: StackedBackboneStage01Weights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; >=8 unlocks Dual-512 m_tile=1024!)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` Dual-512 training backbone."""
        assert (
            cfg.depth == 6 and cfg.rec_loops == 1 and cfg.enable_attn_res and cfg.enable_graph_bias
        )
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        eps = cfg.rms_eps
        return _vert_6l_op(
            r0_sb,
            stacked_w.wqgkv_all,
            stacked_w.wqgkv_t_all,
            stacked_w.wo_all,
            stacked_w.wo_t_all,
            stacked_w.wgu_all,
            stacked_w.wgu_t_all,
            stacked_w.wdn_all,
            stacked_w.wdn_t_all,
            stacked_w.gpa_t_all,
            stacked_w.gqt_all,
            stacked_w.gkt_all,
            stacked_w.gpf_t_all,
            stacked_w.qar_t_all,
            stacked_w.qar_mat_all,
            stacked_w.gfin_t,
            stacked_w.bht_all,
            H,
            F,
            eps,
        )

    def _run_prestacked(
        stacked_w: StackedBackboneStage01Weights,
        cfg: V72ModelConfig,
        res_0: jax.Array,  # [B, 39, W] bf16
    ) -> jax.Array:
        B, S, _ = res_0.shape
        assert S == 39
        align_sb = 8 if B >= 24 else (4 if B >= 12 else 2)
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
    et = (
        build_edge_type_39x39()
        if edge_type_39 is None
        else np.asarray(edge_type_39, dtype=np.int32)
    )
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
    return _get_cached_bvt_op(
        edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler
    ).prestacked(stacked_w, cfg, res_0)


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
    return _get_cached_bvt_op(
        edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler
    ).prestacked_sb(stacked_w, cfg, r0_sb)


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
    return _get_cached_bvt_op(edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler)(
        params, cfg, res_0
    )


__all__ = [
    "StackedBackboneStage01Weights",
    "backbone_vert_train",
    "backbone_vert_train_prestacked",
    "backbone_vert_train_prestacked_sb",
    "make_backbone_vert_train_op",
    "stack_backbone_weights_stage01",
    "unstack_backbone_dweights_stage01",
]
