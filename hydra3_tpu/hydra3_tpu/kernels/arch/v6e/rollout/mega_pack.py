"""Weight packing and shared cohort helpers for the Nx2L Dual-512 mega rollout kernel."""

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
from hydra3_tpu.kernels.arch.v6e.rollout.mini_op import (
    StackedMiniNoArRolloutWeights,
    pack_mini_rollout_weights,
)
from hydra3_tpu.kernels.attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
)


def _lp_kw(lp_scheduler: bool | None) -> dict[str, Any]:
    return {"lp_scheduler": lp_scheduler} if lp_scheduler is not None else {}


_EDGE_TABLE_CACHE: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}


def _get_edge_tables_np(
    edge_type_39: np.ndarray | None = None,
    *,
    n_edges: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached `(mask_128_np, e128_oh_np)` float32 arrays (safe inside jax.jit)."""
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


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure-VPU balanced 3-deep pairwise 8-VREG sum `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _sum8_32(v32: jax.Array) -> jax.Array:
    """Pure-VPU balanced 2-deep pairwise 4-VREG sum `(32, 128) -> (8, 128)` with zero 3D reshapes."""
    return (v32[0:8] + v32[8:16]) + (v32[16:24] + v32[24:32])


class StackedRolloutWeights(NamedTuple):
    """Pre-stacked Nx2L BF16 weights + broadcast gammas/qar for zero-transpose Pure-NT rollout."""

    w_qgkv_all: jax.Array  # [eff_d, 4W, W] bf16 (un-transposed for Pure-NT wqgkv @ ln_t!)
    w_o_all: jax.Array  # [eff_d, W, W] bf16
    w_gu_all: jax.Array  # [eff_d, 2F, W] bf16 (un-transposed for Pure-NT wgu @ ln_t!)
    w_dn_all: jax.Array  # [eff_d, W, F] bf16
    g_pa_t_all: jax.Array  # [eff_d, W, 128] bf16
    g_q_t_all: jax.Array  # [eff_d, W, 128] bf16
    g_k_t_all: jax.Array  # [eff_d, W, 128] bf16
    g_pf_t_all: jax.Array  # [eff_d, W, 128] bf16
    q_ar_t_all: jax.Array  # [2*eff_d+1, W, 128] bf16 (for fused VPU rstd+dot on cur!)
    q_ar_16: jax.Array  # [n_stages*8, W] bf16 (per-stage [8, W]: rows 0..3 / 0..4, zero-padded)
    g_fin_t: jax.Array  # [W, 128] bf16
    b_h_T_all: jax.Array  # [eff_d, H, 128_key, 128_query] f32
    loop_emb_t_all: jax.Array | None = None  # [eff_d, W, 128] bf16 (None when rec_loops <= 1)


def _build_per_stage_qar_mat_bf16(q_all: jax.Array, n_stages: int) -> jax.Array:
    """Pack `q_all [4*n_stages+1, W]` bf16 into per-stage `[n_stages*8, W]` bf16."""
    z = jnp.bfloat16(0.0)
    blocks = []
    for s in range(n_stages):
        cnt = 5 if s == n_stages - 1 else 4
        blocks.append(
            jnp.pad(q_all[4 * s : 4 * s + cnt], ((0, 8 - cnt), (0, 0)), constant_values=z)
        )
    return jnp.concatenate(blocks, axis=0)


def pack_rollout_weights(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    e128_oh_bf16: jax.Array | None = None,
    mask_128_f32: jax.Array | None = None,
    *,
    edge_type_39: np.ndarray | None = None,
) -> StackedRolloutWeights | StackedMiniNoArRolloutWeights:
    """Stack all `eff_depth` execution layers' weights once outside rollout/sweep/eval loops."""
    if not cfg.enable_attn_res:
        return pack_mini_rollout_weights(
            params, cfg, e128_oh_bf16, mask_128_f32, edge_type_39=edge_type_39
        )
    W = cfg.width
    H = cfg.heads
    eff_d = cfg.eff_depth
    assert eff_d >= 4 and eff_d % 2 == 0, f"Expected even eff_depth >= 4, got eff_d={eff_d}"
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    n_stages = eff_d // 2
    n_qar = 2 * eff_d + 1
    phys_layers = [cfg.phys_layer_for_exec(el) for el in range(eff_d)]

    def _st128(arrs):
        return jnp.stack(
            [jnp.broadcast_to(a.astype(jnp.bfloat16)[:, None], (W, 128)) for a in arrs], axis=0
        )

    q_all = jnp.stack(
        [params[cfg.attnres_q_key_for_exec(s, params)].astype(jnp.bfloat16) for s in range(n_qar)],
        axis=0,
    )
    q_ar_t_all = jnp.broadcast_to(q_all[:, :, None], (n_qar, W, 128))
    q_ar_16 = _build_per_stage_qar_mat_bf16(q_all, n_stages)

    # Match backbone_vert_train.py exactly: expand b_graph in FP32 so ep0_init_kl -> ~0.
    bg_all = jnp.stack(
        [params[f"layers.{pl}.b_graph"].astype(jnp.float32) for pl in phys_layers], axis=0
    )
    n_edges = int(bg_all.shape[-1])
    if (
        e128_oh_bf16 is None
        or mask_128_f32 is None
        or (edge_type_39 is None and int(e128_oh_bf16.shape[0]) != n_edges)
    ):
        mask_np, e128_np = _get_edge_tables_np(edge_type_39, n_edges=n_edges)
        e128_oh_bf16 = jnp.asarray(e128_np, dtype=jnp.float32)
        mask_128_f32 = jnp.asarray(mask_np, dtype=jnp.float32)
    b_128 = (
        lax.dot_general(
            bg_all.reshape(eff_d * H, n_edges),
            e128_oh_bf16.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(eff_d, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    b_h_T_all = jnp.swapaxes(b_128, 2, 3)  # [eff_d, H, 128_key, 128_query]

    loop_emb_t_all: jax.Array | None = None
    if cfg.rec_core_len > 0 and cfg.rec_loops > 1:
        le_rows = []
        for el in range(eff_d):
            k_le = cfg.loop_emb_key_for_exec(el, params)
            if k_le is not None:
                le_rows.append(
                    jnp.broadcast_to(params[k_le].astype(jnp.bfloat16)[:, None], (W, 128))
                )
            else:
                le_rows.append(jnp.zeros((W, 128), dtype=jnp.bfloat16))
        loop_emb_t_all = jnp.stack(le_rows, axis=0)

    return StackedRolloutWeights(
        w_qgkv_all=jnp.stack(
            [params[f"layers.{pl}.w_qgkv"].astype(jnp.bfloat16) for pl in phys_layers], axis=0
        ),
        w_o_all=jnp.stack(
            [params[f"layers.{pl}.w_o"].astype(jnp.bfloat16) for pl in phys_layers], axis=0
        ),
        w_gu_all=jnp.stack(
            [params[f"layers.{pl}.w_gate_up"].astype(jnp.bfloat16) for pl in phys_layers], axis=0
        ),
        w_dn_all=jnp.stack(
            [params[f"layers.{pl}.w_down"].astype(jnp.bfloat16) for pl in phys_layers], axis=0
        ),
        g_pa_t_all=_st128(
            [params[cfg.norm_key_for_exec(el, "gamma_pre_attn")] for el in range(eff_d)]
        ),
        g_q_t_all=_st128([params[cfg.norm_key_for_exec(el, "gamma_q")] for el in range(eff_d)]),
        g_k_t_all=_st128([params[cfg.norm_key_for_exec(el, "gamma_k")] for el in range(eff_d)]),
        g_pf_t_all=_st128(
            [params[cfg.norm_key_for_exec(el, "gamma_pre_ffn")] for el in range(eff_d)]
        ),
        q_ar_t_all=q_ar_t_all,
        q_ar_16=q_ar_16,
        g_fin_t=jnp.broadcast_to(
            params["final_norm.gamma"].astype(jnp.bfloat16)[:, None], (W, 128)
        ),
        b_h_T_all=b_h_T_all,
        loop_emb_t_all=loop_emb_t_all,
    )


def _init_paired_2sb_zeros(q_mat, k_mat, v_mat, n_slots: int) -> None:
    """Pre-zero off-diagonal blocks of `[n_slots, 256, 256]` BF16 attention pairing buffers ONCE."""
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


class _RolloutCohort(NamedTuple):
    """Compile-time handle grouping one cohort's base-pointer-disjoint VMEM buffers."""

    r_base: tuple[Any, ...]  # (r0,) on S0; (r0, r4) on S1; (r0, r4, r8) on S2
    cur_t: Any  # VMEM [W, m_c] bf16
    stage_out_t: Any  # r4_out on S0, r8_out on S1, None on S2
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
    row_off: int  # 0 for Cohort A, 512 for Cohort B (in [m_tile, W] x_ref/y_ref)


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
    src_t_ref,
    rstd_cache,
    cache_slot: int,
    *,
    W: int,
    sb_c: int,
    eps: float,
    save_rstd: bool = False,
) -> jax.Array:
    """VPU-only Zero-XLU pure-2D rstd returning `[8, m_c]` f32 in registers."""
    inv_w = 1.0 / float(W)
    rs_cols = []
    for sb in range(sb_c):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        sq1 = jnp.sum(acc8, axis=0, keepdims=True)
        rs_sb = jnp.broadcast_to(lax.rsqrt(sq1 * inv_w + eps), (8, 128))
        rs_cols.append(rs_sb)
        if save_rstd and rstd_cache is not None:
            rstd_cache[cache_slot, :, s0 : s0 + 128] = rs_sb
    return jnp.concatenate(rs_cols, axis=1)


def _cache_logits_mxu(src_t_ref, qar8_r, rs: jax.Array, logits_cache, cache_slot: int) -> None:
    """MXU-only `[8, W] @ [W, m_c]` cached AttnRes logits write."""
    dots = lax.dot_general(
        qar8_r[...],
        src_t_ref[...],
        (((1,), (0,)), ((), ())),
        preferred_element_type=jnp.float32,
    )
    logits_cache[cache_slot, :, :] = dots * rs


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
    """Zero-XLU FP32-`xin_t` Block-AttnRes + RMSNorm with 4x hoisted `qh` & `gh` (bit-exact vs BVT!)."""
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

        # Pass 1: compute softmax alphas + materialize FP32 `xm` ONCE into `xin_t_buf` + RMS denom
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


def _swiglu_cohort(big_t_buf, act_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe (64, 128) Python-unrolled exact SwiGLU directly on `[2F, m_c] -> [F, m_c]`."""
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 64):
            g_v = big_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            u_v = big_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)


def _attn_qkv_prep_all(
    c: _RolloutCohort,
    gqt_r,
    gkt_r,
    l_loc: int,
    *,
    W: int,
    n_pairs: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """VPU: QK-RMSNorm + V-pack across ALL `n_pairs` head-pairs into cohort's private `[n_slots, 256, 256]`."""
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


def _attn_qkt_all(c: _RolloutCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` QK^T GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_soft_all(c: _RolloutCohort, bht_r, l_loc: int, *, n_pairs: int, n_pairs_sb: int) -> None:
    """VPU: all `n_pairs` graph-biased softmax tiles `s_buf -> pT_buf`."""
    scale_log2 = 0.125 * _LOG2E
    for p in range(n_pairs):
        h0 = 2 * p
        h1 = h0 + 1
        sb_base = p * n_pairs_sb
        for pi in range(n_pairs_sb):
            idx = sb_base + pi
            for sb_off, h_off, h_idx in (
                (0, 0, h0),
                (0, 128, h1),
                (128, 0, h0),
                (128, 128, h1),
            ):
                st = (
                    c.s_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                    + bht_r[l_loc, h_idx, :, :]
                )
                mx = jnp.max(st, axis=0, keepdims=True)
                e = jnp.exp2(st - mx)
                sm = jnp.sum(e, axis=0, keepdims=True)
                c.pT_buf[idx, h_off : h_off + 128, sb_off : sb_off + 128] = (
                    e * lax.reciprocal(sm)
                ).astype(jnp.bfloat16)


def _attn_pv_all(c: _RolloutCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` PV GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_gate_all(c: _RolloutCohort, *, W: int, n_pairs: int, n_pairs_sb: int) -> None:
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
