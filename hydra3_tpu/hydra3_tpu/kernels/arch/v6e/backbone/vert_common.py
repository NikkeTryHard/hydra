"""TPU v6e backbone Pallas kernels: vert_common."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from hydra3_tpu.config import (
    GRAPH_EDGE_TYPES_DIRECTED,
    V72ModelConfig,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
)
from hydra3_tpu.kernels import _active_scoped_vmem_mib
from hydra3_tpu.kernels.attn_s39_packed import _LOG2E, _build_packed_128_tables

from .mini_common import (
    StackedMiniNoArBackboneWeights,
    pack_mini_backbone_train_weights,
    unpack_mini_backbone_train_grads,
)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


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
        return pack_mini_backbone_train_weights(blocks_weights, edge_type_39=edge_type_39, cfg=cfg)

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
    eff_n_edges = (
        cfg.graph_edge_types
        if (cfg is not None and edge_type_39 is None and n_edges == 16)
        else n_edges
    )
    if isinstance(dw_stacked, StackedMiniNoArBackboneWeights):
        return unpack_mini_backbone_train_grads(
            dw_stacked, edge_type_39=edge_type_39, n_edges=eff_n_edges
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
