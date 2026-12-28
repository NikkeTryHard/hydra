"""Wave-10 Pass-3.5+ SOL: Generalized Dual-512 Nx2L Fwd + Zero-Copy Single-512 Nx2L Bwd Backbone.

Combines Pass-3's live-XProf-proven Dual-512 FWD and BWD VPU wins with Pass-2's zero-spill,
low-HBM-traffic Single-512 BWD across ANY even `eff_depth >= 4` (`n_stages = eff_depth // 2`,
including looped transformers, untied per-execution norms, in-kernel `loop_emb` fusion,
Pinned-Prelude `LoopRes(ns <= 4)`, and zero-copy `tap_stage` for RLTT self-distillation):
1. `Nx2L` Dual-512 Ping-Pong FWD (`hydra_bvt_s{s}_fwd`, `m_tile = 1024 = 512A + 512B`):
   - Strictly base-pointer-disjoint Cohort A / Cohort B VMEM buffers & stage-boundary outputs
     `(r*_a, r*_b, lse_*_a, lse_*_b)` overlapping `MXU(A) || VPU(B)` <-> `MXU(B) || VPU(A)`.
   - Restored FP32 `xin_t_buf [W, 512]` with 4x hoisted `qh` & `gh` and optional FP32-fused
     in-kernel `loop_emb` addition, matching `rollout_mega_6l.py` bit-for-bit (`0.0` KL).
2. `Nx2L` Single-512 BWD (`hydra_bvt_s{s}_bwd`, `m_tile = 512`, `grid = (n_tiles_fwd, 2)`):
   - Zero-copy handoff from `Nx2L` Dual-512 FWD: `d_enc_sb` and `dr0_sb` reshape directly to
     `(n_tiles_fwd, 2, 512, W)` without HBM pad/slice/concat, while `(r*_a, r*_b, lse_*_a, lse_*_b)`
     stream from HBM via a 100%-overlapped 2-slot async DMA ping-pong ring.
   - Preserves ALL Pass-3 BWD VPU/VMEM wins inside 2-layer Single-512: restored FP32 `xin_t_buf`,
     in-place `dx` overwrite in `dln_t_buf`, hoisted `gh`, 16x-hoisted `qh`, register-accumulated
     `dg`/`dqar`/`dloop_emb`, 4x-hoisted BF16 `gq_bf`/`gk_bf` in `_p_qknb`, unified `act_t`/`ag_t`
     & `dact_t`/`dog_t`, and 2-slot pipelined head-pair attention BWD.
3. Zero-padded tail invariance (`align_sb = 8` for `B >= 24`, e.g., `n_sb = 688` at `B = 2048`):
   `n_sb` divides cleanly by both `8` (FWD) and `4` (BWD) -> zero outer pad/slice copies!
4. Preserves 100% public API compatibility (`StackedBackboneStage01Weights`,
   `stack_backbone_weights_stage01`, `unstack_backbone_dweights_stage01`,
   `make_backbone_vert_train_op`, `backbone_vert_train_prestacked`,
   `backbone_vert_train_prestacked_sb`, `backbone_vert_train`).
"""

from __future__ import annotations

import os
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from ..config import (
    GRAPH_EDGE_TYPES_DIRECTED,
    V72ModelConfig,
    attnres_source_slots,
    attnres_stage_base_slots,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
    supports_vertical_vmem_backbone,
)
from . import _active_scoped_vmem_mib, make_tpu_compiler_params, pl, pltpu
from .attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
    unpack_games_3_3d,
)
from .backbone_mini_noar import (
    StackedMiniNoArBackboneWeights,
    make_backbone_mini_noar_op,
    pack_mini_backbone_train_weights,
    unpack_mini_backbone_train_grads,
)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


# Edge-table cache & exact-VJP graph-bias expand / fold helpers

_EDGE_TABLE_CACHE: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}


def _get_edge_tables_np(
    edge_type_39: np.ndarray | None = None,
    *,
    n_edges: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached `(mask_128_np, e128_oh_np)` (float32 numpy arrays; safe inside any jax.jit)."""
    if edge_type_39 is not None:
        et = np.asarray(edge_type_39, dtype=np.int32)
    elif n_edges == GRAPH_EDGE_TYPES_DIRECTED:
        et = build_edge_type_39x39_directed()
    else:
        et = build_edge_type_39x39()
    key = et.tobytes()
    cached = _EDGE_TABLE_CACHE.get(key)
    if cached is None:
        _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(et)
        cached = (mask_128_np.astype(np.float32), e128_oh_np.astype(np.float32))
        _EDGE_TABLE_CACHE[key] = cached
    return cached


def _fold_b6_grad_f32(g_bht: jax.Array, e128_oh_f32: jax.Array) -> jax.Array:
    """Fold natural-log `dssum [6, H, 128_k, 128_q]` -> `d_b_graph [6, H, E]` f32."""
    L, H = g_bht.shape[0], g_bht.shape[1]
    n_edges = int(e128_oh_f32.shape[0])
    g_b128 = jnp.swapaxes(g_bht, 2, 3)
    return lax.dot_general(
        g_b128.reshape(L * H, 128 * 128),
        e128_oh_f32,
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).reshape(L, H, n_edges)


@jax.custom_vjp
def _expand_b6_T_f32(bg6: jax.Array, e128_oh_f32: jax.Array, mask_128_f32: jax.Array) -> jax.Array:
    """Expand `bg6 [6, H, E]` -> `bht [6, H, 128_key, 128_query]` f32 (`* LOG2E + mask`).

    Uses natural-log `dssum` as its cotangent directly so flat and hoisted `b_graph` gradients are
    bit-for-bit identical (`0.0` diff) without redundant `* _LN2` / `* _LOG2E` round-trips.
    """
    L, H, n_edges = bg6.shape[0], bg6.shape[1], int(bg6.shape[-1])
    b_128 = (
        lax.dot_general(
            bg6.reshape(L * H, n_edges).astype(jnp.float32),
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


# Hoisted pre-stacked & pre-laid-out Nx2L weight PyTree (ALL FP32 leaves!)
# Axis-0 size eff_d is evenly divisible by 2 (Nx2L Fwd and Nx2L Bwd) -> zero HBM weight slicing.


class StackedBackboneStage01Weights(NamedTuple):
    """Pre-stacked + pre-laid-out Nx2L backbone weights (hoisted ONCE outside `lax.scan`).

    All leaves remain in master FP32 so `trainer.py`'s `jax.tree.map(lambda a, g: a + g * scale, ...)`
    accumulates every gradient in full FP32 with ZERO per-microstep weight transposes, gamma/qar
    broadcasts/reductions, or graph-bias expand/fold matmuls. Optional trailing `loop_emb_t_all`
    stays `None` on non-looped configs (`5m`/`14m`/`5m_d8`) for zero extra leaves / zero bytes.
    """

    wqgkv_all: jax.Array  # [eff_d, 4W, W] (Fwd + Bwd remat; grad lives in wqgkv_t_all)
    wqgkv_t_all: jax.Array  # [eff_d, W, 4W] (Bwd dln_a_t; carries full dW_qgkv^T grad)
    wo_all: jax.Array  # [eff_d, W, W]  (Fwd; carries full dW_o grad)
    wo_t_all: jax.Array  # [eff_d, W, W]  (Bwd dog_t; zero grad)
    wgu_all: jax.Array  # [eff_d, 2F, W] (Fwd + Bwd remat; grad lives in wgu_t_all)
    wgu_t_all: jax.Array  # [eff_d, W, 2F] (Bwd dln_f_t; carries full dW_gu^T grad)
    wdn_all: jax.Array  # [eff_d, W, F]  (Fwd; carries full dW_dn grad)
    wdn_t_all: jax.Array  # [eff_d, F, W]  (Bwd dact_t; zero grad)
    gpa_t_all: jax.Array  # [eff_d, W, 128]
    gqt_all: jax.Array  # [eff_d, W, 128]
    gkt_all: jax.Array  # [eff_d, W, 128]
    gpf_t_all: jax.Array  # [eff_d, W, 128]
    qar_t_all: jax.Array  # [2*eff_d+1, W, 128]
    qar_mat_all: jax.Array  # [n_stages*8, W] (per-stage [8, W]: rows 0..3 / 0..4, zero-padded)
    gfin_t: jax.Array  # [W, 128]
    bht_all: jax.Array  # [eff_d, H, 128_key, 128_query]
    loop_emb_t_all: jax.Array | None = None  # [eff_d, W, 128] FP32 (None when rec_loops <= 1)


def _infer_eff_depth_from_keys(blocks_weights: dict[str, jax.Array]) -> int:
    max_q = -1
    for k in blocks_weights:
        if k.startswith("attnres.q."):
            suf = k[len("attnres.q.") :]
            if suf.isdigit():
                max_q = max(max_q, int(suf))
    if max_q >= 8 and max_q % 2 == 0:
        eff_d = max_q // 2
        if eff_d >= 4 and eff_d % 2 == 0:
            return eff_d
    return 6


def _build_per_stage_qar_mat(qar: jax.Array, n_stages: int) -> jax.Array:
    """Pack `qar [4*n_stages+1, W]` into per-stage `[n_stages*8, W]` (rows 0..3, last 0..4)."""
    z = jnp.zeros((), dtype=qar.dtype)
    blocks = []
    for s in range(n_stages):
        cnt = 5 if s == n_stages - 1 else 4
        blocks.append(jnp.pad(qar[4 * s : 4 * s + cnt], ((0, 8 - cnt), (0, 0)), constant_values=z))
    return jnp.concatenate(blocks, axis=0)


def _accum(out: dict[str, jax.Array], key: str, val: jax.Array) -> None:
    if key in out:
        out[key] = out[key] + val
    else:
        out[key] = val


def stack_backbone_weights_stage01(
    blocks_weights: dict[str, jax.Array],
    edge_type_39: np.ndarray | None = None,
    *,
    cfg: V72ModelConfig | None = None,
) -> StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights:
    """Stack AND pre-transpose/broadcast/expand flat Nx2L params ONCE outside `lax.scan`."""
    if (cfg is not None and not cfg.enable_attn_res) or ("attnres.q.0" not in blocks_weights):
        return pack_mini_backbone_train_weights(blocks_weights, edge_type_39=edge_type_39)

    eff_d = cfg.eff_depth if cfg is not None else _infer_eff_depth_from_keys(blocks_weights)
    assert eff_d >= 4 and eff_d % 2 == 0, f"Expected even eff_depth >= 4, got eff_d={eff_d}"
    n_stages = eff_d // 2
    n_qar = 2 * eff_d + 1
    phys_layers = [cfg.phys_layer_for_exec(el) if cfg is not None else el for el in range(eff_d)]

    def _stk_phys(field: str) -> jax.Array:
        return jnp.stack([blocks_weights[f"layers.{pl}.{field}"] for pl in phys_layers], axis=0)

    def _stk_norm(field: str) -> jax.Array:
        if cfg is None:
            return jnp.stack(
                [blocks_weights[f"layers.{el}.{field}"] for el in range(eff_d)], axis=0
            )
        return jnp.stack(
            [blocks_weights[cfg.norm_key_for_exec(el, field)] for el in range(eff_d)], axis=0
        )

    def _b128(x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(x[..., None], (*x.shape, 128))

    wq = _stk_phys("w_qgkv")
    wo = _stk_phys("w_o")
    wg = _stk_phys("w_gate_up")
    wd = _stk_phys("w_down")
    if cfg is not None:
        qar = jnp.stack(
            [blocks_weights[cfg.attnres_q_key_for_exec(s, blocks_weights)] for s in range(n_qar)],
            axis=0,
        )
    else:
        qar = jnp.stack([blocks_weights[f"attnres.q.{s}"] for s in range(n_qar)], axis=0)
    gfin = blocks_weights["final_norm.gamma"]
    bg = _stk_phys("b_graph")
    n_edges = int(bg.shape[-1])
    mask_128_np, e128_oh_np = _get_edge_tables_np(edge_type_39, n_edges=n_edges)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    loop_emb_t_all: jax.Array | None = None
    if cfg is not None and cfg.rec_core_len > 0 and cfg.rec_loops > 1:
        W_dim = int(gfin.shape[0])
        le_rows = []
        for el in range(eff_d):
            k_le = cfg.loop_emb_key_for_exec(el, blocks_weights)
            if k_le is not None:
                le_rows.append(
                    jnp.broadcast_to(
                        blocks_weights[k_le].astype(jnp.float32)[:, None], (W_dim, 128)
                    )
                )
            else:
                le_rows.append(jnp.zeros((W_dim, 128), dtype=jnp.float32))
        loop_emb_t_all = jnp.stack(le_rows, axis=0)

    return StackedBackboneStage01Weights(
        wqgkv_all=wq,
        wqgkv_t_all=jnp.swapaxes(wq, 1, 2),
        wo_all=wo,
        wo_t_all=jnp.swapaxes(wo, 1, 2),
        wgu_all=wg,
        wgu_t_all=jnp.swapaxes(wg, 1, 2),
        wdn_all=wd,
        wdn_t_all=jnp.swapaxes(wd, 1, 2),
        gpa_t_all=_b128(_stk_norm("gamma_pre_attn")),
        gqt_all=_b128(_stk_norm("gamma_q")),
        gkt_all=_b128(_stk_norm("gamma_k")),
        gpf_t_all=_b128(_stk_norm("gamma_pre_ffn")),
        qar_t_all=_b128(qar),
        qar_mat_all=_build_per_stage_qar_mat(qar, n_stages),
        gfin_t=_b128(gfin),
        bht_all=_expand_b6_T_f32(bg, e128_oh_f32, mask_128_f32),
        loop_emb_t_all=loop_emb_t_all,
    )


def unstack_backbone_dweights_stage01(
    dw_stacked: StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights,
    edge_type_39: np.ndarray | None = None,
    *,
    n_edges: int = 16,
    cfg: V72ModelConfig | None = None,
) -> dict[str, jax.Array]:
    """Unstack + transpose/reduce/fold `StackedBackboneStage01Weights` grads ONCE after `lax.scan`."""
    if isinstance(dw_stacked, StackedMiniNoArBackboneWeights):
        return unpack_mini_backbone_train_grads(
            dw_stacked, edge_type_39=edge_type_39, n_edges=n_edges
        )
    eff_n_edges = (
        cfg.graph_edge_types
        if (cfg is not None and edge_type_39 is None and n_edges == 16)
        else n_edges
    )
    _, e128_oh_np = _get_edge_tables_np(edge_type_39, n_edges=eff_n_edges)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    eff_d = cfg.eff_depth if cfg is not None else int(dw_stacked.wqgkv_all.shape[0])
    assert eff_d >= 4 and eff_d % 2 == 0, f"Expected even eff_depth >= 4, got eff_d={eff_d}"
    n_stages = eff_d // 2
    n_qar = 2 * eff_d + 1

    dbg = _fold_b6_grad_f32(dw_stacked.bht_all, e128_oh_f32)

    out: dict[str, jax.Array] = {}
    for el in range(eff_d):
        pl = cfg.phys_layer_for_exec(el) if cfg is not None else el
        _accum(
            out,
            f"layers.{pl}.w_qgkv",
            dw_stacked.wqgkv_all[el] + jnp.swapaxes(dw_stacked.wqgkv_t_all[el], 0, 1),
        )
        _accum(
            out,
            f"layers.{pl}.w_o",
            dw_stacked.wo_all[el] + jnp.swapaxes(dw_stacked.wo_t_all[el], 0, 1),
        )
        _accum(
            out,
            f"layers.{pl}.w_gate_up",
            dw_stacked.wgu_all[el] + jnp.swapaxes(dw_stacked.wgu_t_all[el], 0, 1),
        )
        _accum(
            out,
            f"layers.{pl}.w_down",
            dw_stacked.wdn_all[el] + jnp.swapaxes(dw_stacked.wdn_t_all[el], 0, 1),
        )
        k_pa = (
            cfg.norm_key_for_exec(el, "gamma_pre_attn")
            if cfg is not None
            else f"layers.{el}.gamma_pre_attn"
        )
        k_q = cfg.norm_key_for_exec(el, "gamma_q") if cfg is not None else f"layers.{el}.gamma_q"
        k_k = cfg.norm_key_for_exec(el, "gamma_k") if cfg is not None else f"layers.{el}.gamma_k"
        k_pf = (
            cfg.norm_key_for_exec(el, "gamma_pre_ffn")
            if cfg is not None
            else f"layers.{el}.gamma_pre_ffn"
        )
        _accum(out, k_pa, jnp.sum(dw_stacked.gpa_t_all[el], axis=-1))
        _accum(out, k_q, jnp.sum(dw_stacked.gqt_all[el], axis=-1))
        _accum(out, k_k, jnp.sum(dw_stacked.gkt_all[el], axis=-1))
        _accum(out, k_pf, jnp.sum(dw_stacked.gpf_t_all[el], axis=-1))
        _accum(out, f"layers.{pl}.b_graph", dbg[el])
        if dw_stacked.loop_emb_t_all is not None and cfg is not None and cfg.is_loop_pass_entry(el):
            lp = cfg.loop_pass_for_exec(el)
            _accum(
                out,
                f"rec.loop_emb.{lp}",
                jnp.sum(dw_stacked.loop_emb_t_all[el], axis=-1),
            )

    for s in range(n_qar):
        st = min(s // 4, n_stages - 1)
        row_m = st * 8 + (s - 4 * st)
        _accum(
            out,
            f"attnres.q.{s}",
            jnp.sum(dw_stacked.qar_t_all[s], axis=-1) + dw_stacked.qar_mat_all[row_m],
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
    loop_emb_t_ref=None,
) -> None:
    """Zero-XLU FP32-`xin_t` Block-AttnRes + RMSNorm with 4x hoisted `qh` & `gh` (bit-exact vs rollout!)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    if M == 1 and loop_emb_t_ref is None:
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

    if M == 1:
        assert g_layer is not None
        rpa_list = []
        for sb in range(sb_c):
            s0 = sb * 128
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) + loop_emb_t_ref[
                    g_layer, c0 : c0 + 64, :
                ].astype(jnp.float32)
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa_list.append(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps))
    else:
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
                    xm = (
                        xm
                        + src_refs[k][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32) * alphas[k]
                    )
                if loop_emb_t_ref is not None:
                    assert g_layer is not None
                    xm = xm + loop_emb_t_ref[g_layer, c0 : c0 + 64, :].astype(jnp.float32)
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


# Backward Single-512 Helpers (Pass-3 VPU/VMEM wins inside 3x2L Single-512 BWD!)


def _ar_rmsnorm_recomp_tile(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    q_read_slot: int,
    logit_row: int,
    qar_t_r,
    g_t_ref,
    g_slot: int | None,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    ln_t_buf,
    meta_t_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    loop_emb_t_ref=None,
) -> None:
    """Zero-XLU Block-AttnRes + Pre-Norm Recomp (4x hoisted `qh` & `gh`, skips M==1 xin_t write)."""
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    if M == 1:
        cid0 = cache_ids[0]
        if loop_emb_t_ref is not None:
            assert g_slot is not None
            for sb in range(sb_c):
                s0 = sb * 128
                acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
                for c0 in range(0, W, 64):
                    xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(
                        jnp.float32
                    ) + loop_emb_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
                    xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                    acc8 = acc8 + _sum8(xm * xm)
                rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
                meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))
        else:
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
                src_k = src_refs[k]
                sq_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
                for c0 in range(0, W, 32):
                    qh = qar_t_r[q_read_slot, c0 : c0 + 32, :].astype(jnp.float32)
                    for sb in range(sb_c):
                        s0 = sb * 128
                        xh = src_k[c0 : c0 + 32, s0 : s0 + 128].astype(jnp.float32)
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
                if loop_emb_t_ref is not None:
                    assert g_slot is not None
                    xm = xm + loop_emb_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
                xin_t_buf[c0 : c0 + 64, s0 : s0 + 128] = xm
                acc8 = acc8 + _sum8(xm * xm)
            rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            meta_t_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))

    # Hoist `gh` across all SBs AND maximize store-to-load distance on `xin_t_buf`
    if ln_t_buf is not None:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_slot is None
                else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s0 : s0 + 128]
                if M == 1 and loop_emb_t_ref is None:
                    xm = src_refs[0][c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                else:
                    xm = xin_t_buf[c0 : c0 + 64, s0 : s0 + 128]
                ln_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xm * rpa1 * gh).astype(jnp.bfloat16)


def _ar_rmsnorm_bwd_accum_tile(
    src_refs: tuple[Any, ...],
    d_dsts: tuple[tuple[Any, Any, Any], ...],
    qar_t_r,
    q_read_slot: int,
    dq_slot: int,
    g_t_ref,
    g_slot: int | None,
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
    dloop_emb_t_acc=None,
) -> None:
    """In-Place-`dx` Hoisted-`gh`/`qh` Register-Accumulated RMSNorm + Block-AttnRes Bwd (peak <= 24 VREGs!).

    Preserves all Pass-3 BWD VPU wins inside Nx2L Single-512:
    - Pass 1 (`c0` outer, step 32): hoists `gh` outside `for sb` (4x fewer VLD+casts), accumulates
      `dg_acc` in registers across all `sb_c` SBs (1 RMW/chunk, peak <= 21 VREGs).
    - Pass 2 (`M > 1`, SB-grouped `c0` outer, step 32): hoists `gh`, computes `dx` ONCE and
      overwrites `dln_t_buf` IN-PLACE (0 extra VMEM, kills 2nd `dx` recompute & `xin_t_buf` reload!).
    - Optional `dloop_emb_t_acc` fusion: sums FP32 `dx` in `dln_t_buf` across SBs (peak 16 VREGs!).
    - Pass 3 (`M > 1`, `c0` outer, step 32): hoists `qh` outside BOTH `for sb` AND `for k` (16x fewer
      VLD+casts!), reads `dx` directly from `dln_t_buf`, accumulates `dq_acc` in registers (peak <= 23 VREGs).
    """
    M = len(src_refs)
    inv_w = 1.0 / float(W)

    # Pass 1 (`c0` outer, step 32): hoisted `gh` + register-accumulated `dg_acc`
    dot_acc8 = [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(sb_c)]
    for c0 in range(0, W, 32):
        gh = (
            g_t_ref[c0 : c0 + 32, :].astype(jnp.float32)
            if g_slot is None
            else g_t_ref[g_slot, c0 : c0 + 32, :].astype(jnp.float32)
        )
        dg_acc = jnp.zeros((32, 128), dtype=jnp.float32)
        for sb in range(sb_c):
            s_abs = sb * 128
            rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
            if M == 1 and dloop_emb_t_acc is None:
                xh = src_refs[0][c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
            else:
                xh = xin_t_buf[c0 : c0 + 32, s_abs : s_abs + 128]
            xu = xh * rpa1
            p = dln_t_buf[c0 : c0 + 32, s_abs : s_abs + 128] * xu
            dg_acc = dg_acc + p
            dot_acc8[sb] = dot_acc8[sb] + _sum8_32(p * gh)
        if g_slot is None:
            dg_t_acc[c0 : c0 + 32, :] = dg_t_acc[c0 : c0 + 32, :] + dg_acc
        else:
            dg_t_acc[g_slot, c0 : c0 + 32, :] = dg_t_acc[g_slot, c0 : c0 + 32, :] + dg_acc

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
                gh0_bf = (
                    g_t_ref[c0 : c0 + 64, :] if g_slot is None else g_t_ref[g_slot, c0 : c0 + 64, :]
                )
                gh1_bf = (
                    g_t_ref[c0 + 64 : c0 + 128, :]
                    if g_slot is None
                    else g_t_ref[g_slot, c0 + 64 : c0 + 128, :]
                )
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
                        xh = (
                            src_refs[0][ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32)
                            if dloop_emb_t_acc is None
                            else xin_t_buf[ch : ch + 64, s_abs : s_abs + 128]
                        )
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
                    transpose_out_m1[s_abs : s_abs + 128, c0 : c0 + 128] = jnp.swapaxes(
                        jnp.concatenate(halves, axis=0), 0, 1
                    )
            return

        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_slot is None
                else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            )
            dle_acc = (
                jnp.zeros((64, 128), dtype=jnp.float32) if dloop_emb_t_acc is not None else None
            )
            for sb in range(sb_c):
                s_abs = sb * 128
                rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                t = (dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh) * rpa1
                xh = (
                    src_refs[0][c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    if dloop_emb_t_acc is None
                    else xin_t_buf[c0 : c0 + 64, s_abs : s_abs + 128]
                )
                dx = t - xh * rpa2_dot
                if dle_acc is not None:
                    dle_acc = dle_acc + dx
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
            if dloop_emb_t_acc is not None and dle_acc is not None:
                assert g_slot is not None
                dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] = (
                    dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] + dle_acc
                )
        return

    # Pass 2 (M > 1): overwrite `dln_t_buf` IN-PLACE with `dx` + hoist `gh` (SB-grouped so peak <= 24 VREGs!)
    sb_grp = 2 if (M >= 4 and sb_c > 2) else sb_c
    for sb_base in range(0, sb_c, sb_grp):
        n_g = min(sb_grp, sb_c - sb_base)
        if W >= 512 and M >= 4:
            da_init = tuple(jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(n_g * M))

            def _p2_body(ci, da_c, _sb_base=sb_base, _n_g=n_g):
                cs = pl.ds(ci * 32, 32)
                gh = (
                    g_t_ref[cs, :].astype(jnp.float32)
                    if g_slot is None
                    else g_t_ref[g_slot, cs, :].astype(jnp.float32)
                )
                da_next = []
                for gi in range(_n_g):
                    s_abs = (_sb_base + gi) * 128
                    rpa1 = meta_t_buf[0, 0:1, s_abs : s_abs + 128]
                    rpa2_dot = meta_t_buf[rpa2_slot, 0:1, s_abs : s_abs + 128]
                    dx = (dln_t_buf[cs, s_abs : s_abs + 128] * gh) * rpa1 - (
                        xin_t_buf[cs, s_abs : s_abs + 128] * rpa2_dot
                    )
                    dln_t_buf[cs, s_abs : s_abs + 128] = dx
                    base_idx = gi * M
                    for k in range(M):
                        xk = src_refs[k][cs, s_abs : s_abs + 128].astype(jnp.float32)
                        da_next.append(da_c[base_idx + k] + _sum8_32(dx * xk))
                return tuple(da_next)

            da_flat = lax.fori_loop(0, W // 32, _p2_body, da_init)
            da_raw = [list(da_flat[gi * M : (gi + 1) * M]) for gi in range(n_g)]
        else:
            da_raw = [
                [jnp.zeros((8, 128), dtype=jnp.float32) for _ in range(M)] for _ in range(n_g)
            ]
            for c0 in range(0, W, 32):
                gh = (
                    g_t_ref[c0 : c0 + 32, :].astype(jnp.float32)
                    if g_slot is None
                    else g_t_ref[g_slot, c0 : c0 + 32, :].astype(jnp.float32)
                )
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

    # Fused loop_emb gradient accumulation while dln_t_buf holds FP32 dx (peak 16 VREGs, 0 pad contamination)
    if dloop_emb_t_acc is not None:
        assert g_slot is not None
        for c0 in range(0, W, 64):
            dle_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for sb in range(sb_c):
                s_abs = sb * 128
                dle_acc = dle_acc + dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128]
            dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] = (
                dloop_emb_t_acc[g_slot, c0 : c0 + 64, :] + dle_acc
            )

    # Pass 3 (M > 1, `c0` outer, step 32): reads in-place `dx` from `dln_t_buf`, hoists `qh` 16x!
    if W >= 512 and M >= 4:

        def _p3_body(ci, _):
            cs = pl.ds(ci * 32, 32)
            dq_acc = jnp.zeros((32, 128), dtype=jnp.float32)
            qh = qar_t_r[q_read_slot, cs, :].astype(jnp.float32)
            for sb in range(sb_c):
                s_abs = sb * 128
                dx = dln_t_buf[cs, s_abs : s_abs + 128]
                for k in range(M):
                    dst_ref, init_src, out_bf16 = d_dsts[k]
                    ak = meta_t_buf[1 + 2 * M + k, 0:1, s_abs : s_abs + 128]
                    dl_rk = meta_t_buf[1 + k, 0:1, s_abs : s_abs + 128]
                    ck = meta_t_buf[1 + M + k, 0:1, s_abs : s_abs + 128]
                    xk = src_refs[k][cs, s_abs : s_abs + 128].astype(jnp.float32)
                    dq_acc = dq_acc + xk * dl_rk
                    d_s = dx * ak - xk * ck
                    if not isinstance(init_src, str):
                        if init_src is None:
                            d_s = dst_ref[cs, s_abs : s_abs + 128] + d_s
                        else:
                            d_s = init_src[cs, s_abs : s_abs + 128].astype(jnp.float32) + d_s
                    res = d_s + qh * dl_rk
                    if out_bf16 is not None:
                        out_bf16[cs, s_abs : s_abs + 128] = res.astype(jnp.bfloat16)
                    else:
                        dst_ref[cs, s_abs : s_abs + 128] = res
            dqar_t_acc[dq_slot, cs, :] = dqar_t_acc[dq_slot, cs, :] + dq_acc

        lax.fori_loop(0, W // 32, _p3_body, None)
    else:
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
                            d_s = (
                                init_src[c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
                                + d_s
                            )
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


def _ffn_bwd_sublayer_tile(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    d_dsts: tuple[tuple[Any, Any, Any], ...],
    dcur_t_acc,
    l_loc: int,
    q_read_slot: int,
    logit_row: int,
    dq_slot: int,
    qar_t_r,
    gpf_t_r,
    wgu_r,
    wgu_t_r,
    wdn_t_r,
    dqar_t_acc,
    dgpf_t_acc,
    dwgu_t_acc,
    dwdn_acc,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    ln_t_buf,
    dy_t_buf,
    dln_t_buf,
    meta_t_buf,
    rpa2_slot: int,
    big_a_buf,
    big_b_buf,
    act_t_buf,
    dact_t_buf,
    *,
    W: int,
    F: int,
    sb_c: int,
    eps: float,
    dy_src_bf16=None,
) -> None:
    """Single-512 Pure-NT FFN Sublayer Bwd with optional direct BF16 boundary `dy_src_bf16`."""
    if dy_src_bf16 is None:
        _copy_t_tile(dcur_t_acc, dy_t_buf, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        dy_ref = dy_t_buf
    else:
        dy_ref = dy_src_bf16

    _ar_rmsnorm_recomp_tile(
        src_refs,
        cache_ids,
        q_read_slot,
        logit_row,
        qar_t_r,
        gpf_t_r,
        l_loc,
        rstd_cache,
        logits_cache,
        xin_t_buf,
        ln_t_buf,
        meta_t_buf,
        W=W,
        sb_c=sb_c,
        eps=eps,
    )

    big_a_buf[0 : 2 * F, :] = lax.dot_general(
        wgu_r[l_loc, :, :],
        ln_t_buf[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    dact_t_buf[...] = lax.dot_general(
        wdn_t_r[l_loc, :, :],
        dy_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)

    _swiglu_bwd_cohort(big_a_buf, dact_t_buf, act_t_buf, big_b_buf, F=F, sb_c=sb_c)

    dln_t_buf[...] = lax.dot_general(
        wgu_t_r[l_loc, :, :],
        big_b_buf[0 : 2 * F, :],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
        dy_ref[...],
        act_t_buf[...],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...],
        big_b_buf[0 : 2 * F, :],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    _ar_rmsnorm_bwd_accum_tile(
        src_refs,
        d_dsts,
        qar_t_r,
        q_read_slot,
        dq_slot,
        gpf_t_r,
        l_loc,
        dln_t_buf,
        xin_t_buf,
        meta_t_buf,
        rpa2_slot,
        dqar_t_acc,
        dgpf_t_acc,
        W=W,
        sb_c=sb_c,
    )


def _attn_bwd_sublayer_tile(
    src_refs: tuple[Any, ...],
    cache_ids: tuple[int | None, ...],
    d_dsts: tuple[tuple[Any, Any, Any], ...],
    dcur_t_acc,
    lse_r,  # [2, sb_c, H_pad, 128] f32
    l_loc: int,
    q_read_slot: int,
    logit_row: int,
    dq_slot: int,
    qar_t_r,
    gpa_t_r,
    wqgkv_r,
    wqgkv_t_r,
    gqt_r,
    gkt_r,
    bht_r,
    wo_t_r,
    dqar_t_acc,
    dgpa_t_acc,
    dwqgkv_t_acc,
    dgqt_acc,
    dgkt_acc,
    dssum_acc,
    dwo_acc,
    rstd_cache,
    logits_cache,
    xin_t_buf,
    ln_t_buf,
    dy_t_buf,
    dln_t_buf,
    meta_t_buf,
    rpa2_slot: int,
    big_a_buf,
    big_b_buf,
    act_t_buf,  # reused as ag_t [0:W, :]!
    dact_t_buf,  # reused as dog_t [0:W, :]!
    q_mat,
    k_mat,
    v_mat,
    do_mat,
    s_buf,
    dv_buf,
    pT_buf,
    r_buf,
    D_buf,
    *,
    W: int,
    H: int,
    sb_c: int,
    n_pairs_sb: int,
    eps: float,
    transpose_out_m1=None,
    loop_emb_t_ref=None,
    dloop_emb_t_acc=None,
) -> None:
    """Single-512 2-Slot Pipelined Attention Bwd (unified act_t/dact_t + Pass-3 hoisted BF16 gq/gk!)."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E

    _copy_t_tile(dcur_t_acc, dy_t_buf, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)

    _ar_rmsnorm_recomp_tile(
        src_refs,
        cache_ids,
        q_read_slot,
        logit_row,
        qar_t_r,
        gpa_t_r,
        l_loc,
        rstd_cache,
        logits_cache,
        xin_t_buf,
        ln_t_buf,
        meta_t_buf,
        W=W,
        sb_c=sb_c,
        eps=eps,
        loop_emb_t_ref=loop_emb_t_ref,
    )

    big_a_buf[0 : 4 * W, :] = lax.dot_general(
        wqgkv_r[l_loc, :, :],
        ln_t_buf[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    ).astype(jnp.bfloat16)
    dact_t_buf[0:W, :] = lax.dot_general(
        wo_t_r[l_loc, :, :],
        dy_t_buf[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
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
                    q_mat[idx, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                        qh * rq * gq
                    ).astype(jnp.bfloat16)

        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            c_h = c0 + r0
            gk = gkt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    kh = big_a_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(
                        jnp.float32
                    )
                    rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                    r_slot = (4 + sb_i * 2 + hi) * 8
                    r_buf[idx, r_slot : r_slot + 8, :] = jnp.broadcast_to(rk, (8, 128))
                    k_mat[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                        kh * rk * gk
                    ).astype(jnp.bfloat16)

    def _p_qkt(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            s_buf[idx, :, :] = lax.dot_general(
                k_mat[idx, :, :],
                q_mat[idx, :, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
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
                lse_row = lse_r[l_loc, sb_idx, :, :][h_idx : h_idx + 1, :]
                st = (
                    s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                    + bht_r[l_loc, h_idx, :, :]
                )
                pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = jnp.exp2(
                    st - lse_row
                ).astype(jnp.bfloat16)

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
                v_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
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
                    g_h = big_a_buf[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128].astype(
                        jnp.float32
                    )
                    dog_h = dact_t_buf[c0 + r0 : c0 + r1, s_abs : s_abs + 128].astype(jnp.float32)
                    sig_h = jax.nn.sigmoid(g_h)
                    act_t_buf[c0 + r0 : c0 + r1, s_abs : s_abs + 128] = (o_h * sig_h).astype(
                        jnp.bfloat16
                    )
                    do_raw_h = dog_h * sig_h
                    big_b_buf[W + c0 + r0 : W + c0 + r1, s_abs : s_abs + 128] = (
                        do_raw_h * o_h * (1.0 - sig_h)
                    ).astype(jnp.bfloat16)
                    D_h = jnp.sum(_sum8(do_raw_h * o_h), axis=0, keepdims=True)
                    d_slot = (sb_i * 2 + hi) * 8
                    D_buf[idx, d_slot : d_slot + 8, :] = jnp.broadcast_to(D_h, (8, 128))
                    do_mat[idx, sb_off + r0 : sb_off + r1, sb_off : sb_off + 128] = do_raw_h.astype(
                        jnp.bfloat16
                    )

    def _p_dvdp(buf_slot: int) -> None:
        for pi in range(n_pairs_sb):
            idx = buf_slot * n_pairs_sb + pi
            dv_buf[idx, :, :] = lax.dot_general(
                do_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            s_buf[idx, :, :] = lax.dot_general(
                v_mat[idx, :, :],
                do_mat[idx, :, :],
                (((0,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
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

        for h_off, h_idx, d_base in ((0, h0, 0), (128, h1, 8)):
            for half in (0, 64):
                ds_acc = jnp.zeros((64, 128), dtype=jnp.float32)
                for pi in range(n_pairs_sb):
                    idx = buf_slot * n_pairs_sb + pi
                    for sb_off, d_off in ((0, 0), (128, 16)):
                        d1 = D_buf[idx, d_base + d_off : d_base + d_off + 1, :]
                        p_h = pT_buf[
                            idx, h_off + half : h_off + half + 64, sb_off : sb_off + 128
                        ].astype(jnp.float32)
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
                k_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            dv_buf[idx, :, :] = lax.dot_general(
                q_mat[idx, :, :],
                pT_buf[idx, :, :],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )

    def _p_qknb(p: int, buf_slot: int) -> None:
        c0 = p * 128
        # Pass-3 single-pass QK-RMSNorm Bwd with 4x hoisted BF16 gq_bf/gk_bf (peak <= 30 VREGs, 0 spills!)
        for hi in (0, 1):
            r0 = hi * 64
            c_h = c0 + r0
            gq_bf = gqt_r[l_loc, c_h : c_h + 64, :]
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
                    dqx = jnp.concatenate(
                        [
                            dqn[0:32] * gq_bf[0:32].astype(jnp.float32),
                            dqn[32:64] * gq_bf[32:64].astype(jnp.float32),
                        ],
                        axis=0,
                    )
                    qdot = jnp.sum(_sum8(dqx * qu), axis=0, keepdims=True) * inv64
                    big_b_buf[c_h : c_h + 64, s_abs : s_abs + 128] = (
                        (dqx - qu * qdot) * rq1
                    ).astype(jnp.bfloat16)
            dgqt_acc[l_loc, c_h : c_h + 64, :] = dgqt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

        for hi, k_col in ((0, 0), (1, 128)):
            r0 = hi * 64
            c_h = c0 + r0
            gk_bf = gkt_r[l_loc, c_h : c_h + 64, :]
            dg_acc = jnp.zeros((64, 128), dtype=jnp.float32)
            for pi in range(n_pairs_sb):
                idx = buf_slot * n_pairs_sb + pi
                s0 = pi * 256
                for sb_i, sb_off in ((0, 0), (1, 128)):
                    s_abs = s0 + sb_off
                    r_slot = (4 + sb_i * 2 + hi) * 8
                    rk1 = r_buf[idx, r_slot : r_slot + 1, :]
                    ku = (
                        big_a_buf[2 * W + c_h : 2 * W + c_h + 64, s_abs : s_abs + 128].astype(
                            jnp.float32
                        )
                        * rk1
                    )
                    dkn = dv_buf[idx, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128]
                    dg_acc = dg_acc + dkn * ku
                    dkx = jnp.concatenate(
                        [
                            dkn[0:32] * gk_bf[0:32].astype(jnp.float32),
                            dkn[32:64] * gk_bf[32:64].astype(jnp.float32),
                        ],
                        axis=0,
                    )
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
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _p_dvdp(0)
        _p_ds(2, 0)
        _p_dqdk(0)
        _p_qknb(2, 0)
    elif n_pairs == 4:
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
        _p_qk(3, 1)
        _p_qkt(1)
        _p_softv(2, 0)
        _p_pv(0)
        _p_softv(3, 1)
        _p_pv(1)
        _p_gate(2, 0)
        _p_dvdp(0)
        _p_gate(3, 1)
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _p_dvdp(1)
        _p_ds(2, 0)
        _p_dqdk(0)
        _p_ds(3, 1)
        _p_dqdk(1)
        _p_qknb(2, 0)
        _p_qknb(3, 1)
    elif n_pairs == 2:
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
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _p_dvdp(1)
        _p_ds(0, 0)
        _p_dqdk(0)
        _p_ds(1, 1)
        _p_dqdk(1)
        _p_qknb(0, 0)
        _p_qknb(1, 1)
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
            dy_t_buf[...],
            act_t_buf[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    dln_t_buf[...] = lax.dot_general(
        wqgkv_t_r[l_loc, :, :],
        big_b_buf[0 : 4 * W, :],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
        ln_t_buf[...],
        big_b_buf[0 : 4 * W, :],
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )

    _ar_rmsnorm_bwd_accum_tile(
        src_refs,
        d_dsts,
        qar_t_r,
        q_read_slot,
        dq_slot,
        gpa_t_r,
        l_loc,
        dln_t_buf,
        xin_t_buf,
        meta_t_buf,
        rpa2_slot,
        dqar_t_acc,
        dgpa_t_acc,
        W=W,
        sb_c=sb_c,
        transpose_out_m1=transpose_out_m1,
        dloop_emb_t_acc=dloop_emb_t_acc,
    )


# Parameterized Nx2L Forward Stages (S0 .. S_{n_stages-1} + sub_fin on last stage)


def _stage_fwd_2l_pallas(
    stage_idx: int,
    n_stages: int,
    n_cache: int,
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
    loop_emb_t_all=None,
    loop_entry_mask: tuple[bool, bool] = (False, False),
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer Training FWD Pallas kernel (`0 <= stage_idx < n_stages`, Dual-512 or fallback)."""
    assert n_stages >= 2 and 0 <= stage_idx < n_stages
    assert 1 <= n_cache <= 3, f"Expected 1 <= n_cache <= 3 for LoopRes VMEM cap, got {n_cache}"
    is_s0 = stage_idx == 0
    is_last = stage_idx == n_stages - 1
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots = n_pairs * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    n_coh = 2 if dual else 1
    n_qar = 4 * n_stages + 1
    qar_blk_idx = stage_idx
    sub_base = 4 * stage_idx
    has_loop_emb = (loop_emb_t_all is not None) and any(loop_entry_mask)

    if is_s0:
        n_tiles, _, W = stage_inputs[0].shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)

    # Layer-pair schedules inside each 2-layer FWD stage:
    # (sub_a, log_a, use_prev_a, skip_a, sub_f, log_f)
    layer_cfg = (
        (sub_base, 0, False, False, sub_base + 1, 1),
        (sub_base + 2, 2, True, True, sub_base + 3, 3),
    )

    def _run_ar_a(c: _FwdCohort, l_loc: int, qar_t_r, gpa_t_r, loop_emb_t_r) -> None:
        sub_a, log_a, use_prev_a, _, _, _ = layer_cfg[l_loc]
        if use_prev_a:
            srcs = (*c.r_base, c.r_outs[1])
            cids: tuple[int | None, ...] = (*range(n_cache), None)
        else:
            srcs = c.r_base
            cids = tuple(range(n_cache))
        le_ref = loop_emb_t_r if (has_loop_emb and loop_entry_mask[l_loc]) else None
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
            loop_emb_t_ref=le_ref,
        )

    def _run_ar_f(c: _FwdCohort, l_loc: int, qar_t_r, gpf_t_r) -> None:
        _, _, _, _, sub_f, log_f = layer_cfg[l_loc]
        cur_ref = c.r_outs[2 * l_loc]  # r_{4s+1} / r_{4s+3}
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
            skip_src = c.r_outs[1]  # r_{4s+2}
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
        if is_s0:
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
        if is_last:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None
        if has_loop_emb:
            loop_emb_t_r = args[pos]
            pos += 1
        else:
            loop_emb_t_r = None

        # 3. Stage outputs: per cohort (r0 if S0) + 4 layer outs + lse_out; plus enc_out on last stage
        r0_outs_per_coh: list[Any] = []
        r_outs_per_coh: list[tuple[Any, ...]] = []
        lse_per_coh: list[Any] = []
        if is_s0:
            for _ in range(n_coh):
                r0_outs_per_coh.append(args[pos])
                pos += 1
        for _ in range(n_coh):
            r_outs_per_coh.append(tuple(args[pos : pos + 4]))
            pos += 4
        for _ in range(n_coh):
            lse_per_coh.append(args[pos])
            pos += 1
        if is_last:
            enc_out = args[pos]
            pos += 1
        else:
            enc_out = None

        # 4. Disjoint per-cohort scratch buffers
        cohorts: list[_FwdCohort] = []
        for ci in range(n_coh):
            if is_s0:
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

        fin_cids: tuple[int | None, ...] = (*range(n_cache), None)

        if not dual:
            c = cohorts[0]
            if is_s0:
                _transpose_entry_cohort(x_ref, c.r_base[0], W=W, sb_c=sb_c, row_off=0)
            for slot in range(n_cache):
                rs = _cache_rstd_vpu(
                    c.r_base[slot],
                    c.rstd_cache,
                    slot,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    save_rstd=(is_s0 and slot == 0),
                )
                _cache_logits_mxu(c.r_base[slot], qar8_r, rs, c.logits_cache, slot)
            for l_loc in range(2):
                _run_ar_a(c, l_loc, qar_t_r, gpa_t_r, loop_emb_t_r)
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
            if is_last:
                _ar_rmsnorm_fwd_cohort(
                    (*c.r_base, c.r_outs[3]),
                    fin_cids,
                    sub_base + 4,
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

        if is_s0:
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
        _run_ar_a(ca, 0, qar_t_r, gpa_t_r, loop_emb_t_r)
        _mxu_wqgkv(ca, wqgkv_r, 0)
        _run_ar_a(cb, 0, qar_t_r, gpa_t_r, loop_emb_t_r)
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
        _run_ar_a(ca, 1, qar_t_r, gpa_t_r, loop_emb_t_r)

        # Layer 1
        _mxu_wqgkv(ca, wqgkv_r, 1)
        _run_ar_a(cb, 1, qar_t_r, gpa_t_r, loop_emb_t_r)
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

        if is_last:
            # Overlap sub_fin(A) behind wdn(B), then sub_fin(B)
            _ar_rmsnorm_fwd_cohort(
                (*ca.r_base, ca.r_outs[3]),
                fin_cids,
                sub_base + 4,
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
                fin_cids,
                sub_base + 4,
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
    if is_s0:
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
            pl.BlockSpec((n_qar, W, 128), lambda i: (0, 0, 0)),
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
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)
    if has_loop_emb:
        in_specs.append(pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)))
        call_args.append(loop_emb_t_all)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        for _ in range(n_coh):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
    for _ in range(4 * n_coh):
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
    for _ in range(n_coh):
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, 2, sb_c, H_pad, 128), jnp.float32))
        out_specs.append(pl.BlockSpec((None, 2, sb_c, H_pad, 128), lambda i: (i, 0, 0, 0, 0)))
    if is_last:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        if is_s0:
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


# Parameterized Nx2L Backward Stages (S_{n_stages-1}+fin .. S0) at Single-512!


def _stage_bwd_2l_pallas(
    stage_idx: int,
    n_stages: int,
    n_cache: int,
    coh_act_inputs: tuple[tuple[jax.Array, ...], ...],
    dr_inputs: tuple[jax.Array, ...],
    dr_in_present: tuple[bool, ...],
    coh_lse_inputs: tuple[jax.Array, ...],  # per cohort: lse [n_tiles_fwd, 2, sb_c, H_pad, 128]
    d_enc_tiled: jax.Array
    | None,  # last stage only: [n_tiles_fwd, 2, m_c, W] (dual) or [n_tiles_fwd, m_c, W]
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
    loop_emb_t_all=None,
    loop_entry_mask: tuple[bool, bool] = (False, False),
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer Single-512 BWD Pallas kernel (`0 <= stage_idx < n_stages`, VMEM <= 58 MiB).

    When `dual=True`, runs over `grid = (n_tiles_fwd, 2)` with a 100%-overlapped 2-slot async DMA
    ping-pong ring consuming `(r*_a, r*_b, lse_*_a, lse_*_b)` directly from `Nx2L` Dual-512 FWD
    with ZERO HBM copies/concats and zero dummy HBM tensors for pruned LoopRes anchors.
    """
    assert n_stages >= 2 and 0 <= stage_idx < n_stages
    assert 1 <= n_cache <= 3, f"Expected 1 <= n_cache <= 3 for LoopRes VMEM cap, got {n_cache}"
    m_c = sb_c * 128
    n_pairs_sb = sb_c // 2
    n_slots = 2 * n_pairs_sb
    n_coh = 2 if dual else 1
    n_tiles_fwd, W, _ = coh_act_inputs[0][0].shape
    H_pad = coh_lse_inputs[0].shape[3]
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    assert F >= W, f"Expected ff_dim F >= W (unified act_t/ag_t), got F={F}, W={W}"
    big_w = max(2 * F, 4 * W)

    has_fin = stage_idx == n_stages - 1
    is_s0 = stage_idx == 0
    n_qar = 4 * n_stages + 1
    qar_blk_idx = stage_idx
    sub_base = 4 * stage_idx
    n_qar_out = 5 if has_fin else 4
    max_M = n_cache + 1
    rpa2_slot = 1 + 3 * max_M
    meta_slots = rpa2_slot + 1
    has_loop_emb = (loop_emb_t_all is not None) and any(loop_entry_mask)
    n_dw_outs = 10 + (1 if has_fin else 0) + (1 if has_loop_emb else 0)
    n_acts = len(coh_act_inputs[0])
    n_dr_in = len(dr_inputs)
    assert len(dr_in_present) == n_cache + 1
    assert sum(1 for p in dr_in_present if p) == n_dr_in
    n_dr_out = 0 if is_s0 else n_cache
    n_pref = n_acts + 1  # acts + lse

    def _bwd_kernel(*args):
        pos = 0
        # 1. Activation inputs (HBM refs when dual=True; BlockSpec VMEM refs when dual=False)
        acts_per_coh = []
        for _ in range(n_coh):
            acts_per_coh.append(tuple(args[pos : pos + n_acts]))
            pos += n_acts
        dr_in_refs = tuple(args[pos : pos + n_dr_in])
        pos += n_dr_in
        lse_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if has_fin:
            denc_r = args[pos]
            pos += 1
        else:
            denc_r = None

        # 2. 2-layer weights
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
        if has_loop_emb:
            loop_emb_t_r = args[pos]
            pos += 1
        else:
            loop_emb_t_r = None

        # 3. Streaming gradient outputs + HBM dW outputs
        if is_s0:
            dr0_out = args[pos]
            pos += 1
            dr_out_refs: tuple[Any, ...] = ()
        else:
            dr0_out = None
            dr_out_refs = tuple(args[pos : pos + n_dr_out])
            pos += n_dr_out

        dw_outs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs

        # 4. 2-layer FP32 dW accumulators (base 10 always [0..9], optional dgfin_t, optional dloop_emb_t)
        dw_accs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs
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
        ) = dw_accs[:10]
        opt_pos = 10
        if has_fin:
            dgfin_t_acc = dw_accs[opt_pos]
            opt_pos += 1
        else:
            dgfin_t_acc = None
        if has_loop_emb:
            dloop_emb_t_acc = dw_accs[opt_pos]
            opt_pos += 1
        else:
            dloop_emb_t_acc = None
        assert opt_pos == n_dw_outs

        # 5. Single-512 workspace scratch buffers
        dr_acc_base = tuple(args[pos : pos + n_cache])
        pos += n_cache
        dcur_t_acc = args[pos]
        pos += 1
        rstd_cache, logits_cache = args[pos : pos + 2]
        pos += 2
        xin_t_buf, ln_t_buf, dy_t_buf, dln_t_buf, meta_t_buf = args[pos : pos + 5]
        pos += 5
        big_a_buf, big_b_buf, act_t_buf, dact_t_buf = args[pos : pos + 4]
        pos += 4
        q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf = args[pos : pos + 9]
        pos += 9

        # 6. Dual-cohort 2-slot async DMA prefetch ring (only when dual=True)
        if dual:
            r_rings = tuple(args[pos : pos + n_acts])
            pos += n_acts
            lse_ring = args[pos]
            pos += 1
            pref_sems = args[pos]
            pos += 1
        else:
            r_rings = ()
            lse_ring = None
            pref_sems = None

        dma_sems = args[pos]
        pos += 1
        assert pos == len(args)

        ti = pl.program_id(0)
        if dual:
            ci = pl.program_id(1)
            is_first = (ti == 0) & (ci == 0)
            is_last_tile = (ti == n_tiles_fwd - 1) & (ci == 1)
        else:
            ci = None
            is_first = ti == 0
            is_last_tile = ti == n_tiles_fwd - 1

        def _make_pref_copies(slot: int, t_idx):
            hbm_srcs = (*acts_per_coh[slot], lse_per_coh[slot])
            vmem_dsts = (*r_rings, lse_ring)
            sem_base = slot * n_pref
            return [
                pltpu.make_async_copy(src_h.at[t_idx], dst_v.at[slot], pref_sems.at[sem_base + k_i])
                for k_i, (src_h, dst_v) in enumerate(zip(hbm_srcs, vmem_dsts))
            ]

        @pl.when(is_first)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((2, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((2, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((2, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((2, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dqar_t_acc[...] = jnp.zeros((n_qar_out, W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((2, H, 128, 128), dtype=jnp.float32)
            if has_fin:
                dgfin_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            if has_loop_emb:
                dloop_emb_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            _init_paired_2sb_zeros(q_mat, k_mat, v_mat, do_mat, n_slots)
            if dual:
                cps = _make_pref_copies(0, 0)
                for cp in cps:
                    cp.start()
                for cp in cps:
                    cp.wait()

        if dual:

            @pl.when(ci == 0)
            def _pref_b_start():
                for cp in _make_pref_copies(1, ti):
                    cp.start()

            if n_tiles_fwd > 1:

                @pl.when((ci == 1) & (ti + 1 < n_tiles_fwd))
                def _pref_a_next_start():
                    for cp in _make_pref_copies(0, ti + 1):
                        cp.start()

            acts_cur = tuple(r.at[ci] for r in r_rings)
            lse_cur = lse_ring.at[ci]
        else:
            acts_cur = acts_per_coh[0]
            lse_cur = lse_per_coh[0]

        r_base = acts_cur[0:n_cache]
        r_low_ffn = acts_cur[n_cache]  # r_{4s+1}
        r_hi_attn = acts_cur[n_cache + 1]  # r_{4s+2}
        r_hi_ffn = acts_cur[n_cache + 2]  # r_{4s+3}
        r_fin_cur = acts_cur[n_cache + 3] if has_fin else None  # r_{4s+4}
        base_cids: tuple[int | None, ...] = tuple(range(n_cache))

        # Prologue: cache rstd + AttnRes logits ONCE for both layers in this 2L stage!
        for slot in range(n_cache):
            rs = _cache_rstd_vpu(
                r_base[slot], rstd_cache, slot, W=W, sb_c=sb_c, eps=eps, save_rstd=True
            )
            _cache_logits_mxu(r_base[slot], qar8_r, rs, logits_cache, slot)

        if has_fin:
            # Fused 117/128 pad-mask + transpose d_enc -> dln_t_buf
            tok_ok_64_f = (
                jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[None, :], (64, 128)) < 117
            ).astype(jnp.float32)
            for sb in range(sb_c):
                s0 = sb * 128
                for ch in range(0, W, 128):
                    de_bf = jnp.swapaxes(denc_r[s0 : s0 + 128, ch : ch + 128], 0, 1)
                    dln_t_buf[ch : ch + 64, s0 : s0 + 128] = (
                        de_bf[0:64, :].astype(jnp.float32) * tok_ok_64_f
                    )
                    dln_t_buf[ch + 64 : ch + 128, s0 : s0 + 128] = (
                        de_bf[64:128, :].astype(jnp.float32) * tok_ok_64_f
                    )

            # Step 0: Fused sub_fin (sub=sub_base+4, logit_row=4, dq_slot=4) + final_norm backward
            srcs_fin = (*r_base, r_fin_cur)
            if n_dr_in > 0:
                dr_fin_iter = iter(dr_in_refs)
                d_dsts_fin = tuple(
                    (acc, next(dr_fin_iter) if present else "zero", None)
                    for acc, present in zip((*dr_acc_base, dcur_t_acc), dr_in_present)
                )
            else:
                d_dsts_fin = tuple((acc, "zero", None) for acc in (*dr_acc_base, dcur_t_acc))
            _ar_rmsnorm_recomp_tile(
                srcs_fin,
                (*base_cids, None),
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                rstd_cache,
                logits_cache,
                xin_t_buf,
                None,
                meta_t_buf,
                W=W,
                sb_c=sb_c,
                eps=eps,
            )
            _ar_rmsnorm_bwd_accum_tile(
                srcs_fin,
                d_dsts_fin,
                qar_t_r,
                sub_base + 4,
                4,
                gfin_t_r,
                None,
                dln_t_buf,
                xin_t_buf,
                meta_t_buf,
                rpa2_slot,
                dqar_t_acc,
                dgfin_t_acc,
                W=W,
                sb_c=sb_c,
            )

        # Step 1: Upper layer (l_loc=1): FFN -> ATTN (skip=True)
        if has_fin:
            d_dsts_hi_f = tuple((acc, None, None) for acc in (*dr_acc_base, dcur_t_acc))
            dy_entry_bf16 = None
        else:
            dr_in_iter = iter(dr_in_refs)
            d_dsts_hi_f_list = []
            dy_entry_bf16 = None
            for idx_a, (acc, present) in enumerate(zip((*dr_acc_base, dcur_t_acc), dr_in_present)):
                if present:
                    init_r = next(dr_in_iter)
                    d_dsts_hi_f_list.append((acc, init_r, None))
                    if idx_a == n_cache:
                        dy_entry_bf16 = init_r
                else:
                    d_dsts_hi_f_list.append((acc, "zero", None))
            d_dsts_hi_f = tuple(d_dsts_hi_f_list)
            assert dy_entry_bf16 is not None, "Expected incoming stage-output gradient dr_{4*(s+1)}"

        _ffn_bwd_sublayer_tile(
            (*r_base, r_hi_ffn),
            (*base_cids, None),
            d_dsts_hi_f,
            dcur_t_acc,
            1,
            sub_base + 3,
            3,
            3,
            qar_t_r,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dqar_t_acc,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
            dy_src_bf16=dy_entry_bf16,
        )
        d_dsts_accum = tuple((acc, None, None) for acc in (*dr_acc_base, dcur_t_acc))
        _attn_bwd_sublayer_tile(
            (*r_base, r_hi_attn),
            (*base_cids, None),
            d_dsts_accum,
            dcur_t_acc,
            lse_cur,
            1,
            sub_base + 2,
            2,
            2,
            qar_t_r,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dqar_t_acc,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            q_mat,
            k_mat,
            v_mat,
            do_mat,
            s_buf,
            dv_buf,
            pT_buf,
            r_buf,
            D_buf,
            W=W,
            H=H,
            sb_c=sb_c,
            n_pairs_sb=n_pairs_sb,
            eps=eps,
            loop_emb_t_ref=loop_emb_t_r if (has_loop_emb and loop_entry_mask[1]) else None,
            dloop_emb_t_acc=dloop_emb_t_acc if (has_loop_emb and loop_entry_mask[1]) else None,
        )

        # Step 2: Lower layer (l_loc=0): FFN -> ATTN (skip=False, FUSED EXIT!)
        _ffn_bwd_sublayer_tile(
            (*r_base, r_low_ffn),
            (*base_cids, None),
            d_dsts_accum,
            dcur_t_acc,
            0,
            sub_base + 1,
            1,
            1,
            qar_t_r,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dqar_t_acc,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
        )
        if is_s0:
            d_dsts_exit: tuple[tuple[Any, Any, Any], ...] = ((dr_acc_base[0], None, None),)
        else:
            d_dsts_exit = tuple((acc, None, out_r) for acc, out_r in zip(dr_acc_base, dr_out_refs))
        _attn_bwd_sublayer_tile(
            r_base,
            base_cids,
            d_dsts_exit,
            dcur_t_acc,
            lse_cur,
            0,
            sub_base,
            0,
            0,
            qar_t_r,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dqar_t_acc,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_cache,
            logits_cache,
            xin_t_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            meta_t_buf,
            rpa2_slot,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            q_mat,
            k_mat,
            v_mat,
            do_mat,
            s_buf,
            dv_buf,
            pT_buf,
            r_buf,
            D_buf,
            W=W,
            H=H,
            sb_c=sb_c,
            n_pairs_sb=n_pairs_sb,
            eps=eps,
            transpose_out_m1=dr0_out,
            loop_emb_t_ref=loop_emb_t_r if (has_loop_emb and loop_entry_mask[0]) else None,
            dloop_emb_t_acc=dloop_emb_t_acc if (has_loop_emb and loop_entry_mask[0]) else None,
        )

        if dual:

            @pl.when(ci == 0)
            def _pref_b_wait():
                for cp in _make_pref_copies(1, ti):
                    cp.wait()

            if n_tiles_fwd > 1:

                @pl.when((ci == 1) & (ti + 1 < n_tiles_fwd))
                def _pref_a_next_wait():
                    for cp in _make_pref_copies(0, ti + 1):
                        cp.wait()

        @pl.when(is_last_tile)
        def _flush():
            copies = [
                pltpu.make_async_copy(src_r, dst_r, dma_sems.at[idx])
                for idx, (src_r, dst_r) in enumerate(zip(dw_accs, dw_outs))
            ]
            for cp in copies:
                cp.start()
            for cp in copies:
                cp.wait()

    # Assemble grid, specs, shapes, and call arguments
    if dual:
        grid: tuple[int, ...] = (n_tiles_fwd, 2)
        dim_sem: tuple[str, ...] = ("arbitrary", "arbitrary")
        idx_st = lambda ti, ci: (ti, ci, 0, 0)
        idx_w3 = lambda ti, ci: (stage_idx, 0, 0)
        idx_w4 = lambda ti, ci: (stage_idx, 0, 0, 0)
        idx_c2 = lambda ti, ci: (0, 0)
        idx_c3 = lambda ti, ci: (0, 0, 0)
        idx_q2 = lambda ti, ci: (qar_blk_idx, 0)
        st_shape_wm: tuple[int, ...] = (n_tiles_fwd, 2, W, m_c)
        st_shape_mw: tuple[int, ...] = (n_tiles_fwd, 2, m_c, W)
        st_blk_wm: tuple[int | None, ...] = (None, None, W, m_c)
        st_blk_mw: tuple[int | None, ...] = (None, None, m_c, W)
    else:
        grid = (n_tiles_fwd,)
        dim_sem = ("arbitrary",)
        idx_st = lambda ti: (ti, 0, 0)
        idx_w3 = lambda ti: (stage_idx, 0, 0)
        idx_w4 = lambda ti: (stage_idx, 0, 0, 0)
        idx_c2 = lambda ti: (0, 0)
        idx_c3 = lambda ti: (0, 0, 0)
        idx_q2 = lambda ti: (qar_blk_idx, 0)
        st_shape_wm = (n_tiles_fwd, W, m_c)
        st_shape_mw = (n_tiles_fwd, m_c, W)
        st_blk_wm = (None, W, m_c)
        st_blk_mw = (None, m_c, W)

    in_specs: list[Any] = []
    call_args: list[Any] = []
    for ci_i in range(n_coh):
        for arr in coh_act_inputs[ci_i]:
            if dual:
                in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
            else:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda ti: (ti, 0, 0)))
            call_args.append(arr)
    for arr in dr_inputs:
        in_specs.append(pl.BlockSpec(st_blk_wm, idx_st))
        call_args.append(arr)
    for ci_i in range(n_coh):
        if dual:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        else:
            in_specs.append(pl.BlockSpec((None, 2, sb_c, H_pad, 128), lambda ti: (ti, 0, 0, 0, 0)))
        call_args.append(coh_lse_inputs[ci_i])
    if has_fin:
        in_specs.append(pl.BlockSpec(st_blk_mw, idx_st))
        call_args.append(d_enc_tiled)

    # 2L weights (block dim 2 sliced by stage_idx)
    in_specs.extend(
        [
            pl.BlockSpec((2, 4 * W, W), idx_w3),
            pl.BlockSpec((2, W, 4 * W), idx_w3),
            pl.BlockSpec((2, W, W), idx_w3),
            pl.BlockSpec((2, 2 * F, W), idx_w3),
            pl.BlockSpec((2, W, 2 * F), idx_w3),
            pl.BlockSpec((2, F, W), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((2, W, 128), idx_w3),
            pl.BlockSpec((n_qar, W, 128), idx_c3),
            pl.BlockSpec((8, W), idx_q2),
            pl.BlockSpec((2, H, 128, 128), idx_w4),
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
        in_specs.append(pl.BlockSpec((W, 128), idx_c2))
        call_args.append(gfin_t)
    if has_loop_emb:
        in_specs.append(pl.BlockSpec((2, W, 128), idx_w3))
        call_args.append(loop_emb_t_all)

    # Streaming gradient outputs + HBM dW outputs
    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        out_shapes.append(jax.ShapeDtypeStruct(st_shape_mw, jnp.bfloat16))
        out_specs.append(pl.BlockSpec(st_blk_mw, idx_st))
    else:
        for _ in range(n_dr_out):
            out_shapes.append(jax.ShapeDtypeStruct(st_shape_wm, jnp.bfloat16))
            out_specs.append(pl.BlockSpec(st_blk_wm, idx_st))

    dw_shape_list: list[tuple[int, ...]] = [
        (2, W, 4 * W),
        (2, W, W),
        (2, W, 2 * F),
        (2, W, F),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
        (n_qar_out, W, 128),
        (2, H, 128, 128),
    ]
    if has_fin:
        dw_shape_list.append((W, 128))
    if has_loop_emb:
        dw_shape_list.append((2, W, 128))

    for shp in dw_shape_list:
        out_shapes.append(jax.ShapeDtypeStruct(shp, jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    # Scratch shapes: 2L dW accums + single-512 workspace + (dual 2-slot prefetch ring) + DMA sems
    scratch_list: list[Any] = [pltpu.VMEM(shp, jnp.float32) for shp in dw_shape_list]
    for _ in range(n_cache):
        scratch_list.append(pltpu.VMEM((W, m_c), jnp.float32))  # dr_acc_base
    scratch_list.extend(
        [
            pltpu.VMEM((W, m_c), jnp.float32),  # dcur_t_acc
            pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # rstd_cache
            pltpu.VMEM((n_cache, 8, m_c), jnp.float32),  # logits_cache
            pltpu.VMEM((W, m_c), jnp.float32),  # xin_t_buf
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t_buf
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # dy_t_buf
            pltpu.VMEM((W, m_c), jnp.float32),  # dln_t_buf
            pltpu.VMEM((meta_slots, 8, m_c), jnp.float32),  # meta_t_buf
            pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_a_buf
            pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_b_buf
            pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t_buf (reused as ag_t)
            pltpu.VMEM((F, m_c), jnp.bfloat16),  # dact_t_buf (reused as dog_t)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # q_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # k_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # v_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # do_mat (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # s_buf (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.float32),  # dv_buf (2-slot)
            pltpu.VMEM((n_slots, 256, 256), jnp.bfloat16),  # pT_buf (2-slot)
            pltpu.VMEM((n_slots, 64, 128), jnp.float32),  # r_buf (2-slot)
            pltpu.VMEM((n_slots, 32, 128), jnp.float32),  # D_buf (2-slot)
        ]
    )
    if dual:
        for _ in range(n_acts):
            scratch_list.append(pltpu.VMEM((2, W, m_c), jnp.bfloat16))  # r_rings (2-slot!)
        scratch_list.append(pltpu.VMEM((2, 2, sb_c, H_pad, 128), jnp.float32))  # lse_ring
        scratch_list.append(pltpu.SemaphoreType.DMA((2 * n_pref,)))
    scratch_list.append(pltpu.SemaphoreType.DMA((n_dw_outs,)))

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name=f"hydra_bvt_s{stage_idx}_bwd",
        out_shape=tuple(out_shapes),
        grid=grid,
        in_specs=in_specs,
        out_specs=tuple(out_specs),
        scratch_shapes=tuple(scratch_list),
        compiler_params=make_tpu_compiler_params(
            dim_sem,
            vmem_limit_mib=92,
            fuse_transposed_lhs=False,
            interpret=interpret,
            **_lp_kw(lp_scheduler),
        ),
        interpret=interpret_arg,
    )(*call_args)


# Unified @jax.custom_vjp wrapper (3x2L Dual-512 Fwd + 3x2L Single-512 Bwd, zero HBM re-layout)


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


def _allow_dual_512(W: int) -> bool:
    """Allow Dual-512 FWD + Single-512 BWD when W <= 384 or (W <= 512 under >= 90 MiB scoped VMEM)."""
    return W <= 384 or (W <= 512 and (_active_scoped_vmem_mib() or 0) >= 90)


def _resolve_tiling(n_sb_orig: int, W: int = 384) -> tuple[bool, int, int, int, int]:
    """Return `(dual, sb_c, sb_per_tile, pad_sb, n_sb_pad)` for input `(n_sb_orig, W)`.

    Keeps `14m` (`W=384`) on Pass-3.5 `3x2L` Dual-512 FWD + `3x2L` Single-512 BWD unchanged,
    unlocks Dual-512 FWD (`52.98 MiB`) + Single-512 BWD (`78.32 MiB <= 92 MiB`) for `21m`
    (`W=512`) whenever `--xla_tpu_scoped_vmem_limit_kib` provides >= 90 MiB scoped VMEM, and
    routes wider or un-scoped configs safely to non-dual `sb_c=2` (`63.79 MiB <= 72 MiB`).
    """
    if not _allow_dual_512(W):
        return False, 2, 2, 0, n_sb_orig
    if n_sb_orig >= 8:
        pad_sb = (8 - (n_sb_orig % 8)) % 8
        return True, 4, 8, pad_sb, n_sb_orig + pad_sb
    sb_c = 4 if n_sb_orig == 4 else 2
    return False, sb_c, sb_c, 0, n_sb_orig


def _final_ar_rmsnorm_wm_cohorts(
    src_wm_tuple: tuple[jax.Array, ...],
    q_fin_bf16: jax.Array,
    g_fin_bf16: jax.Array,
    eps: float,
    dual: bool,
) -> jax.Array:
    """Pure-JAX Block-AttnRes + final RMSNorm on `[n_tiles, n_coh, W, m_c]` cohorts -> `[n_tiles, m_tile, W]` bf16."""
    del dual
    assert len(src_wm_tuple) >= 1
    if len(src_wm_tuple) == 1:
        xm = src_wm_tuple[0].astype(jnp.float32)
    else:
        xs = jnp.stack([s.astype(jnp.float32) for s in src_wm_tuple], axis=0)
        qf = q_fin_bf16.astype(jnp.float32)[None, None, None, :, None]
        rstd = lax.rsqrt(jnp.mean(xs * xs, axis=3) + eps)
        logits = jnp.sum(xs * qf, axis=3) * rstd
        alpha = jax.nn.softmax(logits, axis=0)
        xm = jnp.sum(alpha[:, :, :, None, :] * xs, axis=0)
    gf = g_fin_bf16.astype(jnp.float32)[None, None, :, None]
    rpa = lax.rsqrt(jnp.mean(xm * xm, axis=2, keepdims=True) + eps)
    y_wm = (xm * rpa * gf).astype(jnp.bfloat16)
    n_tiles, n_coh, W, m_c = y_wm.shape
    return jnp.swapaxes(y_wm, 2, 3).reshape(n_tiles, n_coh * m_c, W)


def make_backbone_vert_train_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build Wave-10 Pass-3.5+ Dual-512 Nx2L Fwd + Single-512 Nx2L Bwd vertical training backbone operator."""
    et_arr = np.asarray(edge_type_39, dtype=np.int32)
    _mini_op = make_backbone_mini_noar_op(et_arr, interpret=interpret, lp_scheduler=lp_scheduler)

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
        le_t,
        eff_d: int,
        H: int,
        F: int,
        eps: float,
        max_sources: int,
        pin_prelude: bool,
        loop_entry_flags: tuple[bool, ...],
        tap_stage: int | None,
        coda_start_stage: int,
    ):
        n_sb_orig, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1
        n_stages = eff_d // 2

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            r0_bf = jnp.pad(r0_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0))
        r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)

        saved_acts_list: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        saved_lses_list: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        enc_tiled: jax.Array | None = None

        for s in range(n_stages):
            is_last = s == n_stages - 1
            base_slots = attnres_stage_base_slots(s, max_sources, pin_prelude=pin_prelude)
            n_cache = len(base_slots)
            stage_loop_mask = (loop_entry_flags[2 * s], loop_entry_flags[2 * s + 1])
            if s == 0:
                stage_inputs: tuple[jax.Array, ...] = (r0_tiled,)
            else:
                stage_inputs = tuple(
                    saved_acts_list[ci][slot] for ci in range(n_coh) for slot in base_slots
                )
            res_s = _stage_fwd_2l_pallas(
                s,
                n_stages,
                n_cache,
                stage_inputs,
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
                gfin_bf if is_last else None,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                loop_emb_t_all=le_t,
                loop_entry_mask=stage_loop_mask,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            pos = 0
            if s == 0:
                for ci in range(n_coh):
                    saved_acts_list[ci].append(res_s[pos])
                    pos += 1
            for ci in range(n_coh):
                saved_acts_list[ci].extend(res_s[pos : pos + 4])
                pos += 4
            for ci in range(n_coh):
                saved_lses_list[ci].append(res_s[pos])
                pos += 1
            if is_last:
                enc_tiled = res_s[pos]
                pos += 1
            assert pos == len(res_s)

        assert enc_tiled is not None
        saved_acts = tuple(tuple(a) for a in saved_acts_list)
        saved_lses = tuple(tuple(lse) for lse in saved_lses_list)

        enc_sb = enc_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            enc_sb = enc_sb[:n_sb_orig]

        tap_sb: jax.Array | None = None
        tap_coda_saved: tuple[
            tuple[tuple[tuple[jax.Array, ...], ...], tuple[jax.Array, ...]], ...
        ] = ()
        if tap_stage is not None:
            if tap_stage == n_stages - 1:
                tap_sb = enc_sb
            elif coda_start_stage == n_stages:
                tap_fin_slots = tuple(
                    attnres_source_slots(
                        4 * (tap_stage + 1),
                        2 * (tap_stage + 1),
                        max_sources=max_sources,
                        pin_prelude=pin_prelude,
                    )
                )
                src_wm_tuple = tuple(
                    jnp.stack([saved_acts[0][slot], saved_acts[1][slot]], axis=1)
                    if dual
                    else saved_acts[0][slot][:, None, :, :]
                    for slot in tap_fin_slots
                )
                enc_tap_tiled = _final_ar_rmsnorm_wm_cohorts(
                    src_wm_tuple, qar_t[-1, :, 0], gfin_bf[:, 0], eps, dual
                )
                tap_sb = enc_tap_tiled.reshape(n_sb_pad, 128, W)
                if pad_sb > 0:
                    tap_sb = tap_sb[:n_sb_orig]
            else:
                assert tap_stage < coda_start_stage, (
                    f"tap_stage={tap_stage} must be < coda_start_stage={coda_start_stage}"
                )
                tap_acts_by_slot: list[dict[int, jax.Array]] = [
                    {4 * k: saved_acts[ci][4 * k] for k in range(tap_stage + 2)}
                    for ci in range(n_coh)
                ]
                tap_coda_saved_list: list[
                    tuple[tuple[tuple[jax.Array, ...], ...], tuple[jax.Array, ...]]
                ] = []
                enc_tap_tiled = None
                for j, c_s in enumerate(range(coda_start_stage, n_stages)):
                    is_last_c = c_s == n_stages - 1
                    v_s = tap_stage + 1 + j
                    coda_base_slots = attnres_stage_base_slots(
                        v_s, max_sources, pin_prelude=pin_prelude
                    )
                    n_cache_c = len(coda_base_slots)
                    coda_inputs = tuple(
                        tap_acts_by_slot[ci][slot]
                        for ci in range(n_coh)
                        for slot in coda_base_slots
                    )
                    res_c = _stage_fwd_2l_pallas(
                        c_s,
                        n_stages,
                        n_cache_c,
                        coda_inputs,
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
                        gfin_bf if is_last_c else None,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=sb_c,
                        dual=dual,
                        loop_emb_t_all=None,
                        loop_entry_mask=(False, False),
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    pos = 0
                    r_outs_c: list[tuple[jax.Array, ...]] = []
                    for _ in range(n_coh):
                        r_outs_c.append(tuple(res_c[pos : pos + 4]))
                        pos += 4
                    lse_c = tuple(res_c[pos : pos + n_coh])
                    pos += n_coh
                    if is_last_c:
                        enc_tap_tiled = res_c[pos]
                        pos += 1
                    assert pos == len(res_c)

                    coh_acts_c = tuple(
                        (
                            *(tap_acts_by_slot[ci][slot] for slot in coda_base_slots),
                            *(r_outs_c[ci][:4] if is_last_c else r_outs_c[ci][:3]),
                        )
                        for ci in range(n_coh)
                    )
                    tap_coda_saved_list.append((coh_acts_c, lse_c))
                    if not is_last_c:
                        for ci in range(n_coh):
                            tap_acts_by_slot[ci][4 * (v_s + 1)] = r_outs_c[ci][3]
                assert enc_tap_tiled is not None
                tap_sb = enc_tap_tiled.reshape(n_sb_pad, 128, W)
                if pad_sb > 0:
                    tap_sb = tap_sb[:n_sb_orig]
                tap_coda_saved = tuple(tap_coda_saved_list)

        return enc_sb, tap_sb, saved_acts, saved_lses, tap_coda_saved

    @partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6, 7, 8, 9, 10, 11))
    def _vert_op(
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; >=8 unlocks Dual-512 m_tile=1024!)
        stacked_w: StackedBackboneStage01Weights,
        eff_d: int,
        H: int,
        F: int,
        eps: float,
        max_sources: int,
        pin_prelude: bool,
        loop_entry_flags: tuple[bool, ...],
        tap_stage: int | None,
        coda_start_stage: int,
        stop_grad_tap_tail: bool = True,
    ):
        del stop_grad_tap_tail
        le_t = (
            stacked_w.loop_emb_t_all.astype(jnp.bfloat16)
            if stacked_w.loop_emb_t_all is not None
            else None
        )
        enc_sb, tap_sb, _, _, _ = _run_fwd_stages(
            r0_sb,
            stacked_w.wqgkv_all.astype(jnp.bfloat16),
            stacked_w.wo_all.astype(jnp.bfloat16),
            stacked_w.wgu_all.astype(jnp.bfloat16),
            stacked_w.wdn_all.astype(jnp.bfloat16),
            stacked_w.gpa_t_all.astype(jnp.bfloat16),
            stacked_w.gqt_all.astype(jnp.bfloat16),
            stacked_w.gkt_all.astype(jnp.bfloat16),
            stacked_w.gpf_t_all.astype(jnp.bfloat16),
            stacked_w.qar_t_all.astype(jnp.bfloat16),
            stacked_w.qar_mat_all.astype(jnp.bfloat16),
            stacked_w.gfin_t.astype(jnp.bfloat16),
            stacked_w.bht_all.astype(jnp.float32),
            le_t,
            eff_d,
            H,
            F,
            eps,
            max_sources,
            pin_prelude,
            loop_entry_flags,
            tap_stage,
            coda_start_stage,
        )
        return enc_sb if tap_stage is None else (enc_sb, tap_sb)

    def _fwd(
        r0_sb: jax.Array,
        stacked_w: StackedBackboneStage01Weights,
        eff_d: int,
        H: int,
        F: int,
        eps: float,
        max_sources: int,
        pin_prelude: bool,
        loop_entry_flags: tuple[bool, ...],
        tap_stage: int | None,
        coda_start_stage: int,
        stop_grad_tap_tail: bool = True,
    ):
        del stop_grad_tap_tail
        wq = stacked_w.wqgkv_all.astype(jnp.bfloat16)
        wq_t = stacked_w.wqgkv_t_all.astype(jnp.bfloat16)
        wo = stacked_w.wo_all.astype(jnp.bfloat16)
        wo_t = stacked_w.wo_t_all.astype(jnp.bfloat16)
        wg = stacked_w.wgu_all.astype(jnp.bfloat16)
        wg_t = stacked_w.wgu_t_all.astype(jnp.bfloat16)
        wd = stacked_w.wdn_all.astype(jnp.bfloat16)
        wd_t = stacked_w.wdn_t_all.astype(jnp.bfloat16)
        gpa_t = stacked_w.gpa_t_all.astype(jnp.bfloat16)
        gq_t = stacked_w.gqt_all.astype(jnp.bfloat16)
        gk_t = stacked_w.gkt_all.astype(jnp.bfloat16)
        gpf_t = stacked_w.gpf_t_all.astype(jnp.bfloat16)
        qar_t = stacked_w.qar_t_all.astype(jnp.bfloat16)
        qarm = stacked_w.qar_mat_all.astype(jnp.bfloat16)
        gfin_bf = stacked_w.gfin_t.astype(jnp.bfloat16)
        bht = stacked_w.bht_all.astype(jnp.float32)
        le_t = (
            stacked_w.loop_emb_t_all.astype(jnp.bfloat16)
            if stacked_w.loop_emb_t_all is not None
            else None
        )

        enc_sb, tap_sb, saved_acts, saved_lses, tap_coda_saved = _run_fwd_stages(
            r0_sb,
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
            le_t,
            eff_d,
            H,
            F,
            eps,
            max_sources,
            pin_prelude,
            loop_entry_flags,
            tap_stage,
            coda_start_stage,
        )
        dt_r0 = jnp.empty((0,), dtype=r0_sb.dtype)
        dt_sw = jax.tree.map(lambda a: jnp.empty((0,), dtype=a.dtype), stacked_w)
        res = (
            saved_acts,
            saved_lses,
            tap_coda_saved,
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
            le_t,
            dt_r0,
            dt_sw,
        )
        out = enc_sb if tap_stage is None else (enc_sb, tap_sb)
        return out, res

    def _bwd(
        eff_d: int,
        H: int,
        F: int,
        eps: float,
        max_sources: int,
        pin_prelude: bool,
        loop_entry_flags: tuple[bool, ...],
        tap_stage: int | None,
        coda_start_stage: int,
        stop_grad_tap_tail: bool,
        res,
        cotangent,
    ):
        (
            saved_acts,
            saved_lses,
            tap_coda_saved,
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
            le_t,
            dt_r0,
            dt_sw,
        ) = res
        if tap_stage is None:
            d_enc_sb = cotangent
            d_tap_sb = None
        else:
            d_enc_sb, d_tap_sb = cotangent

        n_sb_orig, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_c = sb_c * 128
        n_tiles_fwd = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1
        n_stages = eff_d // 2

        if tap_stage is not None and tap_stage == n_stages - 1:
            assert d_tap_sb is not None
            d_enc_bf = (d_enc_sb.astype(jnp.float32) + d_tap_sb.astype(jnp.float32)).astype(
                jnp.bfloat16
            )
        else:
            d_enc_bf = d_enc_sb if d_enc_sb.dtype == jnp.bfloat16 else d_enc_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            d_enc_bf = jnp.pad(
                d_enc_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )
        # Zero-copy metadata reshape: (n_sb_pad, 128, W) -> (n_tiles_fwd, 2, 512, W) when dual=True!
        d_enc_tiled = (
            d_enc_bf.reshape(n_tiles_fwd, 2, m_c, W)
            if dual
            else d_enc_bf.reshape(n_tiles_fwd, m_c, W)
        )

        tap_dr_inject: dict[int, jax.Array] = {}
        tap_dw_by_stage: dict[int, tuple[jax.Array, ...]] = {}
        tap_dgfin_t: jax.Array | None = None
        tap_dqfin_1d: jax.Array | None = None
        tap_dgfin_1d: jax.Array | None = None

        if tap_stage is not None and tap_stage < n_stages - 1:
            assert d_tap_sb is not None
            d_tap_bf = d_tap_sb if d_tap_sb.dtype == jnp.bfloat16 else d_tap_sb.astype(jnp.bfloat16)
            if coda_start_stage == n_stages:
                tok_ok = (jnp.arange(128, dtype=jnp.int32) < 117)[None, :, None]
                d_tap_bf = jnp.where(tok_ok, d_tap_bf, jnp.bfloat16(0.0))
                if pad_sb > 0:
                    d_tap_bf = jnp.pad(
                        d_tap_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
                    )
                d_tap_tiled_fin = d_tap_bf.reshape(n_tiles_fwd, sb_per_tile * 128, W)
                tap_fin_slots = tuple(
                    attnres_source_slots(
                        4 * (tap_stage + 1),
                        2 * (tap_stage + 1),
                        max_sources=max_sources,
                        pin_prelude=pin_prelude,
                    )
                )
                src_wm_tuple = tuple(
                    jnp.stack([saved_acts[0][slot], saved_acts[1][slot]], axis=1)
                    if dual
                    else saved_acts[0][slot][:, None, :, :]
                    for slot in tap_fin_slots
                )
                _, vjp_fin = jax.vjp(
                    lambda srcs, qf, gf: _final_ar_rmsnorm_wm_cohorts(srcs, qf, gf, eps, dual),
                    src_wm_tuple,
                    qar_t[-1, :, 0].astype(jnp.float32),
                    gfin_bf[:, 0].astype(jnp.float32),
                )
                d_srcs_wm, d_qfin_1d, d_gfin_1d = vjp_fin(d_tap_tiled_fin)
                for slot, d_arr in zip(tap_fin_slots, d_srcs_wm):
                    tap_dr_inject[slot] = (
                        d_arr.astype(jnp.bfloat16)
                        if dual
                        else d_arr[:, 0, :, :].astype(jnp.bfloat16)
                    )
                if not stop_grad_tap_tail:
                    tap_dqfin_1d = d_qfin_1d.astype(jnp.float32)
                    tap_dgfin_1d = d_gfin_1d.astype(jnp.float32)
            else:
                if pad_sb > 0:
                    d_tap_bf = jnp.pad(
                        d_tap_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
                    )
                d_tap_tiled = (
                    d_tap_bf.reshape(n_tiles_fwd, 2, m_c, W)
                    if dual
                    else d_tap_bf.reshape(n_tiles_fwd, m_c, W)
                )
                coda_meta = [
                    (
                        c_s,
                        tap_stage + 1 + j,
                        attnres_stage_base_slots(
                            tap_stage + 1 + j, max_sources, pin_prelude=pin_prelude
                        ),
                    )
                    for j, c_s in enumerate(range(coda_start_stage, n_stages))
                ]
                assert len(coda_meta) == len(tap_coda_saved)
                for (c_s, v_s, coda_base_slots), (coh_acts_c, lse_c) in reversed(
                    list(zip(coda_meta, tap_coda_saved))
                ):
                    is_last_c = c_s == n_stages - 1
                    n_cache_c = len(coda_base_slots)
                    if is_last_c:
                        dr_inputs_c: tuple[jax.Array, ...] = ()
                        dr_in_present_c: tuple[bool, ...] = tuple(
                            False for _ in range(n_cache_c + 1)
                        )
                    else:
                        expected_c_slots = (*coda_base_slots, 4 * (v_s + 1))
                        dr_in_c_list: list[jax.Array] = []
                        dr_pres_c_list: list[bool] = []
                        for slot in expected_c_slots:
                            if slot in tap_dr_inject:
                                dr_in_c_list.append(tap_dr_inject.pop(slot))
                                dr_pres_c_list.append(True)
                            else:
                                dr_pres_c_list.append(False)
                        dr_inputs_c = tuple(dr_in_c_list)
                        dr_in_present_c = tuple(dr_pres_c_list)

                    res_c = _stage_bwd_2l_pallas(
                        c_s,
                        n_stages,
                        n_cache_c,
                        coh_acts_c,
                        dr_inputs_c,
                        dr_in_present_c,
                        lse_c,
                        d_tap_tiled if is_last_c else None,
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
                        gfin_bf if is_last_c else None,
                        bht,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=sb_c,
                        dual=dual,
                        loop_emb_t_all=None,
                        loop_entry_mask=(False, False),
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    dr_out_c = res_c[:n_cache_c]
                    dw_c = res_c[n_cache_c:]
                    for slot, grad_arr in zip(coda_base_slots, dr_out_c):
                        if slot in tap_dr_inject:
                            tap_dr_inject[slot] = (
                                tap_dr_inject[slot].astype(jnp.float32)
                                + grad_arr.astype(jnp.float32)
                            ).astype(jnp.bfloat16)
                        else:
                            tap_dr_inject[slot] = grad_arr
                    if not stop_grad_tap_tail:
                        tap_dw_by_stage[c_s] = dw_c[:10]
                        if is_last_c:
                            tap_dgfin_t = dw_c[10]

        dw_by_stage: dict[int, tuple[jax.Array, ...]] = {}
        dle_by_stage: dict[int, jax.Array] = {}
        dgfin_t: jax.Array | None = None
        dr_map: dict[int, jax.Array] = {}
        dr0_tiled: jax.Array | None = None

        for stg_idx in range(n_stages - 1, -1, -1):
            is_last = stg_idx == n_stages - 1
            base_slots = attnres_stage_base_slots(stg_idx, max_sources, pin_prelude=pin_prelude)
            n_cache = len(base_slots)
            stage_loop_mask = (loop_entry_flags[2 * stg_idx], loop_entry_flags[2 * stg_idx + 1])
            stage_has_le = (le_t is not None) and any(stage_loop_mask)

            if tap_stage is not None and stg_idx == tap_stage and tap_dr_inject:
                expected_tap_slots = (*base_slots, 4 * (stg_idx + 1))
                assert set(tap_dr_inject).issubset(expected_tap_slots), (
                    f"tap_dr_inject slots {sorted(tap_dr_inject)} not subset of "
                    f"expected {expected_tap_slots} at stage {stg_idx}"
                )
                for slot, d_arr in tap_dr_inject.items():
                    if slot in dr_map:
                        dr_map[slot] = (
                            dr_map[slot].astype(jnp.float32) + d_arr.astype(jnp.float32)
                        ).astype(jnp.bfloat16)
                    else:
                        dr_map[slot] = d_arr
                tap_dr_inject.clear()

            if is_last:
                fin_slot = 4 * n_stages
                if fin_slot in dr_map:
                    dr_inputs: tuple[jax.Array, ...] = (dr_map.pop(fin_slot),)
                    dr_in_present: tuple[bool, ...] = (*(False for _ in base_slots), True)
                else:
                    dr_inputs = ()
                    dr_in_present = tuple(False for _ in range(n_cache + 1))
            else:
                expected_slots = (*base_slots, 4 * (stg_idx + 1))
                dr_in_list = []
                dr_pres_list = []
                for slot in expected_slots:
                    if slot in dr_map:
                        dr_in_list.append(dr_map.pop(slot))
                        dr_pres_list.append(True)
                    else:
                        dr_pres_list.append(False)
                dr_inputs = tuple(dr_in_list)
                dr_in_present = tuple(dr_pres_list)

            sub_base = 4 * stg_idx
            act_idxs = (
                *base_slots,
                sub_base + 1,
                sub_base + 2,
                sub_base + 3,
                *((sub_base + 4,) if is_last else ()),
            )
            coh_acts = tuple(tuple(saved_acts[ci][k] for k in act_idxs) for ci in range(n_coh))
            coh_lses = tuple(saved_lses[ci][stg_idx] for ci in range(n_coh))

            res_s = _stage_bwd_2l_pallas(
                stg_idx,
                n_stages,
                n_cache,
                coh_acts,
                dr_inputs,
                dr_in_present,
                coh_lses,
                d_enc_tiled if is_last else None,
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
                gfin_bf if is_last else None,
                bht,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                loop_emb_t_all=le_t,
                loop_entry_mask=stage_loop_mask,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            if stg_idx == 0:
                dr0_tiled = res_s[0]
                dw_s = res_s[1:]
            else:
                dr_out_s = res_s[:n_cache]
                dw_s = res_s[n_cache:]
                for slot, grad_arr in zip(base_slots, dr_out_s):
                    if slot in dr_map:
                        dr_map[slot] = (
                            dr_map[slot].astype(jnp.float32) + grad_arr.astype(jnp.float32)
                        ).astype(jnp.bfloat16)
                    else:
                        dr_map[slot] = grad_arr

            dw_by_stage[stg_idx] = dw_s[:10]
            opt_idx = 10
            if is_last:
                dgfin_t = dw_s[opt_idx]
                opt_idx += 1
            if stage_has_le:
                dle_by_stage[stg_idx] = dw_s[opt_idx]
                opt_idx += 1
            assert opt_idx == len(dw_s)

        assert not dr_map, f"Unconsumed dr_map carries after stage 0: {sorted(dr_map)}"
        assert not tap_dr_inject, f"Unconsumed tap_dr_inject carries: {sorted(tap_dr_inject)}"
        assert dr0_tiled is not None and dgfin_t is not None

        if not stop_grad_tap_tail:
            for c_s, dw_c10 in tap_dw_by_stage.items():
                dw_by_stage[c_s] = tuple(a + b for a, b in zip(dw_by_stage[c_s], dw_c10))
            if tap_dgfin_t is not None:
                dgfin_t = dgfin_t + tap_dgfin_t
            if tap_dqfin_1d is not None:
                dw_last = list(dw_by_stage[n_stages - 1])
                dw_last[8] = dw_last[8].at[4, :, 0].add(tap_dqfin_1d)
                dw_by_stage[n_stages - 1] = tuple(dw_last)
            if tap_dgfin_1d is not None:
                dgfin_t = dgfin_t.at[:, 0].add(tap_dgfin_1d)

        dr0_sb = dr0_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            dr0_sb = dr0_sb[:n_sb_orig]

        d_loop_emb_t_all: jax.Array | None = None
        if dt_sw.loop_emb_t_all is not None:
            z_le2 = jnp.zeros((2, W, 128), dtype=jnp.float32)
            d_loop_emb_t_all = jnp.concatenate(
                [dle_by_stage.get(s, z_le2) for s in range(n_stages)], axis=0
            )

        raw_dsw = StackedBackboneStage01Weights(
            wqgkv_all=jnp.zeros((eff_d, 4 * W, W), dtype=jnp.float32),
            wqgkv_t_all=jnp.concatenate([dw_by_stage[s][0] for s in range(n_stages)], axis=0),
            wo_all=jnp.concatenate([dw_by_stage[s][1] for s in range(n_stages)], axis=0),
            wo_t_all=jnp.zeros((eff_d, W, W), dtype=jnp.float32),
            wgu_all=jnp.zeros((eff_d, 2 * F, W), dtype=jnp.float32),
            wgu_t_all=jnp.concatenate([dw_by_stage[s][2] for s in range(n_stages)], axis=0),
            wdn_all=jnp.concatenate([dw_by_stage[s][3] for s in range(n_stages)], axis=0),
            wdn_t_all=jnp.zeros((eff_d, F, W), dtype=jnp.float32),
            gpa_t_all=jnp.concatenate([dw_by_stage[s][4] for s in range(n_stages)], axis=0),
            gqt_all=jnp.concatenate([dw_by_stage[s][5] for s in range(n_stages)], axis=0),
            gkt_all=jnp.concatenate([dw_by_stage[s][6] for s in range(n_stages)], axis=0),
            gpf_t_all=jnp.concatenate([dw_by_stage[s][7] for s in range(n_stages)], axis=0),
            qar_t_all=jnp.concatenate([dw_by_stage[s][8] for s in range(n_stages)], axis=0),
            qar_mat_all=jnp.zeros((n_stages * 8, W), dtype=jnp.float32),
            gfin_t=dgfin_t,
            bht_all=jnp.concatenate([dw_by_stage[s][9] for s in range(n_stages)], axis=0),
            loop_emb_t_all=d_loop_emb_t_all,
        )
        dsw_cast = jax.tree.map(lambda g, dt: g.astype(dt.dtype), raw_dsw, dt_sw)
        return (dr0_sb.astype(dt_r0.dtype), dsw_cast)

    _vert_op.defvjp(_fwd, _bwd)

    def _run_prestacked_sb(
        stacked_w: StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; >=8 unlocks Dual-512 m_tile=1024!)
        *,
        tap_stage: int | None = None,
        stop_grad_tap_tail: bool = True,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` (or `(enc_sb, tap_sb)`) Dual-512 training backbone."""
        if not cfg.enable_attn_res:
            assert tap_stage is None, "tap_stage requires enable_attn_res=True"
            assert isinstance(stacked_w, StackedMiniNoArBackboneWeights)
            return _mini_op.prestacked_sb(stacked_w, cfg, r0_sb)
        assert isinstance(stacked_w, StackedBackboneStage01Weights)
        assert supports_vertical_vmem_backbone(cfg) and cfg.enable_graph_bias
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        eff_d = cfg.eff_depth
        n_stages = eff_d // 2
        assert eff_d >= 4 and eff_d % 2 == 0
        assert int(stacked_w.wqgkv_all.shape[0]) == eff_d
        assert F % 128 == 0
        assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
        assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
        assert F >= W, f"Expected ff_dim F >= W (unified act_t/ag_t), got F={F}, W={W}"
        coda_start_exec = (
            cfg.rec_core_start + cfg.rec_loops * cfg.rec_core_len
            if (cfg.rec_core_len > 0 and cfg.rec_loops > 1)
            else eff_d
        )
        if tap_stage is not None and coda_start_exec < eff_d:
            assert coda_start_exec % 2 == 0, (
                f"tap_stage requires even coda_start_exec, got {coda_start_exec}"
            )
        coda_start_stage = coda_start_exec // 2
        if tap_stage is not None:
            assert 0 <= tap_stage < n_stages, f"tap_stage={tap_stage} out of [0, {n_stages})"
            if tap_stage < n_stages - 1 and coda_start_stage < n_stages:
                assert tap_stage < coda_start_stage, (
                    f"tap_stage={tap_stage} must be < coda_start_stage={coda_start_stage} "
                    f"(or == n_stages - 1)"
                )
        loop_entry_flags = tuple(bool(cfg.is_loop_pass_entry(el)) for el in range(eff_d))
        if any(loop_entry_flags):
            assert stacked_w.loop_emb_t_all is not None, (
                "loop_emb_t_all must be populated when cfg has recurrent loop entries"
            )
        return _vert_op(
            r0_sb,
            stacked_w,
            eff_d,
            H,
            F,
            cfg.rms_eps,
            int(cfg.attnres_max_sources),
            bool(cfg.pin_prelude_attnres),
            loop_entry_flags,
            tap_stage,
            coda_start_stage,
            bool(stop_grad_tap_tail),
        )

    def _run_prestacked(
        stacked_w: StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        res_0: jax.Array,  # [B, 39, W] bf16
        *,
        tap_stage: int | None = None,
        stop_grad_tap_tail: bool = True,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        if not cfg.enable_attn_res:
            assert tap_stage is None, "tap_stage requires enable_attn_res=True"
            assert isinstance(stacked_w, StackedMiniNoArBackboneWeights)
            return _mini_op.prestacked(stacked_w, cfg, res_0)
        B, S, W = res_0.shape
        assert S == 39
        align_sb = (8 if B >= 24 else (4 if B >= 12 else 2)) if _allow_dual_512(W) else 2
        r0_sb, n_sb, _ = _pack_games_3_typed(res_0, align_sb=align_sb)
        out = _run_prestacked_sb(
            stacked_w, cfg, r0_sb, tap_stage=tap_stage, stop_grad_tap_tail=stop_grad_tap_tail
        )
        if tap_stage is None:
            assert isinstance(out, jax.Array)
            return unpack_games_3_3d(out, n_sb, B)
        enc_sb, tap_sb = out
        return unpack_games_3_3d(enc_sb, n_sb, B), unpack_games_3_3d(tap_sb, n_sb, B)

    def _stack_bound(
        params: dict[str, jax.Array],
        cfg: V72ModelConfig | None = None,
    ) -> StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights:
        return stack_backbone_weights_stage01(params, edge_type_39=et_arr, cfg=cfg)

    def _unstack_bound(
        dw_stacked: StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig | None = None,
    ) -> dict[str, jax.Array]:
        return unstack_backbone_dweights_stage01(dw_stacked, edge_type_39=et_arr, cfg=cfg)

    def _backbone_vert_fn(
        params: dict[str, jax.Array]
        | StackedBackboneStage01Weights
        | StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        res_0: jax.Array,
        *,
        tap_stage: int | None = None,
        stop_grad_tap_tail: bool = True,
    ) -> jax.Array | tuple[jax.Array, jax.Array]:
        if not cfg.enable_attn_res:
            assert tap_stage is None, "tap_stage requires enable_attn_res=True"
            return _mini_op(params, cfg, res_0)
        if isinstance(params, StackedBackboneStage01Weights):
            return _run_prestacked(
                params, cfg, res_0, tap_stage=tap_stage, stop_grad_tap_tail=stop_grad_tap_tail
            )
        pre = params.get("_stacked_backbone_w") if isinstance(params, dict) else None
        if isinstance(pre, StackedBackboneStage01Weights):
            return _run_prestacked(
                pre, cfg, res_0, tap_stage=tap_stage, stop_grad_tap_tail=stop_grad_tap_tail
            )
        return _run_prestacked(
            _stack_bound(params, cfg),
            cfg,
            res_0,
            tap_stage=tap_stage,
            stop_grad_tap_tail=stop_grad_tap_tail,
        )

    _backbone_vert_fn.prestacked = _run_prestacked  # type: ignore[attr-defined]
    _backbone_vert_fn.prestacked_sb = _run_prestacked_sb  # type: ignore[attr-defined]
    _backbone_vert_fn.stack_weights = _stack_bound  # type: ignore[attr-defined]
    _backbone_vert_fn.unstack_dweights = _unstack_bound  # type: ignore[attr-defined]
    return _backbone_vert_fn


_CACHED_BVT_OPS: dict[tuple[bytes, bool, bool | None, str, str, str], Any] = {}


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
    key = (
        et.tobytes(),
        bool(interpret),
        lp_scheduler,
        os.environ.get("HYDRA3_MINI_NOAR_DUAL512_BWD", ""),
        os.environ.get("HYDRA3_MINI_NOAR_FWD_STAGE_DEPTH", ""),
        os.environ.get("HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH", ""),
    )
    op = _CACHED_BVT_OPS.get(key)
    if op is None:
        op = make_backbone_vert_train_op(et, interpret=interpret, lp_scheduler=lp_scheduler)
        _CACHED_BVT_OPS[key] = op
    return op


def backbone_vert_train_prestacked(
    stacked_w: StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights,
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    tap_stage: int | None = None,
    stop_grad_tap_tail: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Pre-stacked Nx2L training backbone entrypoint (hoist stack/unstack ONCE outside `lax.scan`)."""
    kw: dict[str, Any] = (
        {"tap_stage": tap_stage, "stop_grad_tap_tail": stop_grad_tap_tail}
        if tap_stage is not None
        else {}
    )
    if op is not None:
        return op.prestacked(stacked_w, cfg, res_0, **kw)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_bvt_op(et, interpret=interpret, lp_scheduler=lp_scheduler).prestacked(
        stacked_w, cfg, res_0, **kw
    )


def backbone_vert_train_prestacked_sb(
    stacked_w: StackedBackboneStage01Weights | StackedMiniNoArBackboneWeights,
    cfg: V72ModelConfig,
    r0_sb: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    tap_stage: int | None = None,
    stop_grad_tap_tail: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` (or `(enc_sb, tap_sb)`) training backbone."""
    kw: dict[str, Any] = (
        {"tap_stage": tap_stage, "stop_grad_tap_tail": stop_grad_tap_tail}
        if tap_stage is not None
        else {}
    )
    if op is not None:
        return op.prestacked_sb(stacked_w, cfg, r0_sb, **kw)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_bvt_op(et, interpret=interpret, lp_scheduler=lp_scheduler).prestacked_sb(
        stacked_w, cfg, r0_sb, **kw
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
    tap_stage: int | None = None,
    stop_grad_tap_tail: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Drop-in Nx2L training backbone entrypoint accepting a flat model `params` dict."""
    kw: dict[str, Any] = (
        {"tap_stage": tap_stage, "stop_grad_tap_tail": stop_grad_tap_tail}
        if tap_stage is not None
        else {}
    )
    if op is not None:
        return op(params, cfg, res_0, **kw)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_bvt_op(et, interpret=interpret, lp_scheduler=lp_scheduler)(
        params, cfg, res_0, **kw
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
