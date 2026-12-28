"""Kernel 3B (Wave-10+ SOL): Generalized Dual-512 Base-Pointer-Disjoint Ping-Pong Nx2L Rollout Kernels.

Upgrades the vertical `rollout_mega_6l` to a generalized Nx2L Block-AttnRes-aligned Dual-512
(`m_tile = 1024 = 512A + 512B`) ping-pong architecture across ANY even `eff_depth >= 4`
(`hydra_rollout_s{s}_2l`, including looped transformers, untied per-execution norms, in-kernel
`loop_emb` fusion, Pinned-Prelude `LoopRes(ns <= 4)`, `K_test > K_train` test-time scaling, and
optional zero-copy `tap_stages` for Path-B early-exit / `K_test` diagnostics):
- Tier-1 Regression Fix #1: restores FP32 `xin_t_buf [W, 512]` per cohort (hoisting `gh` and `qh`
  4x across SBs while eliminating two-pass BF16 source reloads & VALU recomputation).
- Tier-2 Dual-512 Ping-Pong (`m_tile = 1024 = 512A + 512B`): allocates strictly base-pointer-disjoint
  VMEM scratch & stage-boundary refs `(r*_a/b)` for Cohort A and Cohort B, and interleaves
  `MXU(A) || VPU(B)` <-> `MXU(B) || VPU(A)` across every dense GEMM, head-pair attention block,
  Block-AttnRes RMSNorm (with optional FP32-fused `loop_emb`), and SwiGLU sublayer.
- Block-AttnRes-aligned Nx2L boundaries: every stage uses its own `[8, W]` `qar_mat` block
  (2x fewer logit-cache FLOPs, fixing `eff_d = 4` boundary alignment), emits only the exact block
  checkpoints (`r0, r4` from S0, `r_{4(s+1)}` from intermediate stages, `enc` from last stage),
  and keeps each kernel at 4 cohort-layers for fast compile and tight LLO scheduling.
- Zero-padded tail invariance: inputs with `n_sb >= 8` are zero-padded to a multiple of 8 and sliced
  back to `n_sb`, while tiny `n_sb < 8` tests fall back cleanly to single-cohort `m_tile = 512/256`.
- Bit-for-bit identical forward math vs `backbone_vert_train.py` (`ep0_init_kl -> ~0`).
- 100% API compatibility: `StackedRolloutWeights`, `pack_rollout_weights`,
  `make_rollout_mega_6l_op`, `.pack_weights`, `.run_prestacked`, `.run_prestacked_sb`,
  `rollout_mega_6l_prestacked`, `rollout_mega_6l_prestacked_sb`.
"""

from __future__ import annotations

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
from . import make_tpu_compiler_params, pl, pltpu
from .attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
    unpack_games_3_3d,
)
from .backbone_vert_train import _final_ar_rmsnorm_wm_cohorts
from .rollout_mini_noar import (
    StackedMiniNoArRolloutWeights,
    make_rollout_mini_noar_op,
    pack_mini_rollout_weights,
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


def _pack_games_3_bf16(x_b39w: jax.Array, align_sb: int) -> tuple[jax.Array, int, int]:
    """Pack `[B, 39, W]` -> `[n_sb, 128, W]` bf16 with typed BF16 zero padding."""
    B, S, W = x_b39w.shape
    assert S == 39
    x_bf = x_b39w if x_b39w.dtype == jnp.bfloat16 else x_b39w.astype(jnp.bfloat16)
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    b_pad = n_sb * 3
    z_bf = jnp.bfloat16(0.0)
    if b_pad > B:
        x_bf = jnp.pad(x_bf, ((0, b_pad - B), (0, 0), (0, 0)), constant_values=z_bf)
    x_sb = jnp.pad(x_bf.reshape(n_sb, 117, W), ((0, 0), (0, 11), (0, 0)), constant_values=z_bf)
    return x_sb, n_sb, B


# Shared zero-loop Pure-NT cohort helpers (100% bit-exact vs backbone_vert_train.py!)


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


# Parameterized Nx2L Rollout Stages (S0 .. S_{n_stages-1} + sub_fin on last stage)


def _stage_rollout_2l_pallas(
    stage_idx: int,
    n_stages: int,
    n_cache: int,
    stage_inputs: tuple[jax.Array, ...],
    sw: StackedRolloutWeights,
    *,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    loop_entry_mask: tuple[bool, bool] = (False, False),
    emit_stage_out: bool | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer Rollout Pallas kernel (`0 <= stage_idx < n_stages`, Dual-512 or fallback)."""
    assert n_stages >= 2 and 0 <= stage_idx < n_stages
    assert 1 <= n_cache <= 3, f"Expected 1 <= n_cache <= 3 for LoopRes VMEM cap, got {n_cache}"
    is_s0 = stage_idx == 0
    is_last = stage_idx == n_stages - 1
    emit_out = (not is_last) if emit_stage_out is None else bool(emit_stage_out)
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots = n_pairs * n_pairs_sb
    n_coh = 2 if dual else 1
    n_qar = 4 * n_stages + 1
    qar_blk_idx = stage_idx
    sub_base = 4 * stage_idx
    has_loop_emb = (sw.loop_emb_t_all is not None) and any(loop_entry_mask)

    if is_s0:
        x_tiled = stage_inputs[0]
        n_tiles, _, W = x_tiled.shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)

    # Layer-pair schedules inside each 2-layer stage:
    # (sub_a, logit_a, skip_a, use_cur_a, sub_f, logit_f, dst_is_stage_out)
    layer_cfg = (
        (sub_base, 0, False, False, sub_base + 1, 1, False),
        (sub_base + 2, 2, True, True, sub_base + 3, 3, emit_out),
    )

    def _run_ar(
        c: _RolloutCohort,
        use_cur: bool,
        sub_idx: int,
        logit_row: int,
        qar_t_r,
        g_t_ref,
        g_layer: int | None,
        out_ref,
        *,
        transpose_out: bool = False,
        loop_emb_t_ref=None,
        cur_override=None,
    ) -> None:
        if use_cur:
            cur_ref = c.cur_t if cur_override is None else cur_override
            srcs = (*c.r_base, cur_ref)
            cids: tuple[int | None, ...] = (*range(n_cache), None)
        else:
            srcs = c.r_base
            cids = tuple(range(n_cache))
        _ar_rmsnorm_fwd_cohort(
            srcs,
            cids,
            sub_idx,
            logit_row,
            qar_t_r,
            g_t_ref,
            g_layer,
            c.rstd_cache,
            c.logits_cache,
            c.xin_t,
            out_ref,
            W=W,
            sb_c=sb_c,
            eps=eps,
            transpose_out=transpose_out,
            row_off=c.row_off,
            loop_emb_t_ref=loop_emb_t_ref,
        )

    def _mxu_wqgkv(c: _RolloutCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _RolloutCohort, wo_r, l_loc: int, skip_a: bool) -> None:
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        if skip_a:
            c.cur_t[...] = (c.cur_t[...].astype(jnp.float32) + proj).astype(jnp.bfloat16)
        else:
            c.cur_t[...] = proj.astype(jnp.bfloat16)

    def _mxu_wgu(c: _RolloutCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(c: _RolloutCohort, wdn_r, l_loc: int, dst_is_stage_out: bool) -> None:
        dst = c.stage_out_t if dst_is_stage_out else c.cur_t
        dst[...] = (
            c.cur_t[...].astype(jnp.float32)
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

        # 3. Stage outputs
        if is_s0:
            r0_outs = args[pos : pos + n_coh]
            pos += n_coh
            r_stage_outs = args[pos : pos + n_coh]
            pos += n_coh
            y_ref = None
        elif not is_last:
            r0_outs = None
            r_stage_outs = args[pos : pos + n_coh]
            pos += n_coh
            y_ref = None
        else:
            r0_outs = None
            y_ref = args[pos]
            pos += 1
            if emit_out:
                r_stage_outs = args[pos : pos + n_coh]
                pos += n_coh
            else:
                r_stage_outs = None

        # 4. Disjoint per-cohort scratch slices
        cohorts: list[_RolloutCohort] = []
        for ci in range(n_coh):
            cur_t = args[pos]
            pos += 1
            if is_s0:
                rstd_cache = args[pos]
                pos += 1
                r_base = (r0_outs[ci],)
                stage_out_t = r_stage_outs[ci]
            else:
                rstd_cache = None
                r_base = in_r_per_coh[ci]
                stage_out_t = r_stage_outs[ci] if r_stage_outs is not None else None
            logits_cache, xin_t, ln_t, ag_t, big_t, act_t = args[pos : pos + 6]
            pos += 6
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _RolloutCohort(
                    r_base=r_base,
                    cur_t=cur_t,
                    stage_out_t=stage_out_t,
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
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, n_slots)

        le_ref_0 = loop_emb_t_r if (has_loop_emb and loop_entry_mask[0]) else None
        le_ref_1 = loop_emb_t_r if (has_loop_emb and loop_entry_mask[1]) else None

        if not dual:
            # Single-cohort fallback (tiny tests n_sb < 8)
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
                sub_a, log_a, skip_a, use_cur_a, sub_f, log_f, dst_out = layer_cfg[l_loc]
                le_ref = le_ref_0 if l_loc == 0 else le_ref_1
                _run_ar(
                    c,
                    use_cur_a,
                    sub_a,
                    log_a,
                    qar_t_r,
                    gpa_t_r,
                    l_loc,
                    c.ln_t,
                    loop_emb_t_ref=le_ref,
                )
                _mxu_wqgkv(c, wqgkv_r, l_loc)
                _attn_qkv_prep_all(
                    c, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _attn_qkt_all(c, n_slots=n_slots)
                _attn_soft_all(c, bht_r, l_loc, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _attn_pv_all(c, n_slots=n_slots)
                _attn_gate_all(c, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _mxu_wo(c, wo_r, l_loc, skip_a)
                _run_ar(c, True, sub_f, log_f, qar_t_r, gpf_t_r, l_loc, c.ln_t)
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                _mxu_wdn(c, wdn_r, l_loc, dst_out)
            if is_last:
                _run_ar(
                    c,
                    True,
                    sub_base + 4,
                    4,
                    qar_t_r,
                    gfin_t_r,
                    None,
                    y_ref,
                    transpose_out=True,
                    cur_override=c.stage_out_t if emit_out else None,
                )
            return

        # Dual-512 (512A + 512B) Base-Pointer-Disjoint VPU || MXU Ping-Pong Schedule!
        ca, cb = cohorts[0], cohorts[1]

        # Prologue: interleave entry transpose + rstd/logit caching across A || B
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

        # Layer 0 (l_loc = 0) & Layer 1 (l_loc = 1) seamlessly pipelined across A || B!
        sub_a0, log_a0, skip_a0, use_cur_a0, sub_f0, log_f0, dst_out0 = layer_cfg[0]
        sub_a1, log_a1, skip_a1, use_cur_a1, sub_f1, log_f1, dst_out1 = layer_cfg[1]

        # Layer 0: VPU(A) prep -> MXU(A)||VPU(B) -> MXU(B)||VPU(A) ...
        _run_ar(
            ca, use_cur_a0, sub_a0, log_a0, qar_t_r, gpa_t_r, 0, ca.ln_t, loop_emb_t_ref=le_ref_0
        )
        _mxu_wqgkv(ca, wqgkv_r, 0)
        _run_ar(
            cb, use_cur_a0, sub_a0, log_a0, qar_t_r, gpa_t_r, 0, cb.ln_t, loop_emb_t_ref=le_ref_0
        )
        _mxu_wqgkv(cb, wqgkv_r, 0)
        _attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(ca, n_slots=n_slots)
        _attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 0, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(cb, n_slots=n_slots)
        _attn_soft_all(ca, bht_r, 0, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(ca, n_slots=n_slots)
        _attn_soft_all(cb, bht_r, 0, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(cb, n_slots=n_slots)
        _attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0, skip_a0)
        _attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 0, skip_a0)
        _run_ar(ca, True, sub_f0, log_f0, qar_t_r, gpf_t_r, 0, ca.ln_t)
        _mxu_wgu(ca, wgu_r, 0)
        _run_ar(cb, True, sub_f0, log_f0, qar_t_r, gpf_t_r, 0, cb.ln_t)
        _mxu_wgu(cb, wgu_r, 0)
        _swiglu_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 0, dst_out0)
        _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)

        # Seamless Layer 0 -> Layer 1 bridge: MXU(B): wdn(L0) || VPU(A): ar_rmsnorm(L1a)
        _mxu_wdn(cb, wdn_r, 0, dst_out0)
        _run_ar(
            ca, use_cur_a1, sub_a1, log_a1, qar_t_r, gpa_t_r, 1, ca.ln_t, loop_emb_t_ref=le_ref_1
        )

        # Layer 1: full A || B ping-pong
        _mxu_wqgkv(ca, wqgkv_r, 1)
        _run_ar(
            cb, use_cur_a1, sub_a1, log_a1, qar_t_r, gpa_t_r, 1, cb.ln_t, loop_emb_t_ref=le_ref_1
        )
        _mxu_wqgkv(cb, wqgkv_r, 1)
        _attn_qkv_prep_all(
            ca, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(ca, n_slots=n_slots)
        _attn_qkv_prep_all(
            cb, gqt_r, gkt_r, 1, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
        )
        _attn_qkt_all(cb, n_slots=n_slots)
        _attn_soft_all(ca, bht_r, 1, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(ca, n_slots=n_slots)
        _attn_soft_all(cb, bht_r, 1, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _attn_pv_all(cb, n_slots=n_slots)
        _attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 1, skip_a1)
        _attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
        _mxu_wo(cb, wo_r, 1, skip_a1)
        _run_ar(ca, True, sub_f1, log_f1, qar_t_r, gpf_t_r, 1, ca.ln_t)
        _mxu_wgu(ca, wgu_r, 1)
        _run_ar(cb, True, sub_f1, log_f1, qar_t_r, gpf_t_r, 1, cb.ln_t)
        _mxu_wgu(cb, wgu_r, 1)
        _swiglu_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 1, dst_out1)
        _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, 1, dst_out1)

        if is_last:
            # Overlap sub_fin(A) behind wdn(B) (just issued above!), then sub_fin(B)
            _run_ar(
                ca,
                True,
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                y_ref,
                transpose_out=True,
                cur_override=ca.stage_out_t if emit_out else None,
            )
            _run_ar(
                cb,
                True,
                sub_base + 4,
                4,
                qar_t_r,
                gfin_t_r,
                None,
                y_ref,
                transpose_out=True,
                cur_override=cb.stage_out_t if emit_out else None,
            )

    # Assemble in_specs, out_shape, out_specs, scratch_shapes, and call arguments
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
            sw.w_qgkv_all,
            sw.w_o_all,
            sw.w_gu_all,
            sw.w_dn_all,
            sw.g_pa_t_all,
            sw.g_q_t_all,
            sw.g_k_t_all,
            sw.g_pf_t_all,
            sw.q_ar_t_all,
            sw.q_ar_16,
            sw.b_h_T_all,
        ]
    )
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(sw.g_fin_t)
    if has_loop_emb:
        in_specs.append(pl.BlockSpec((2, W, 128), lambda i: (stage_idx, 0, 0)))
        call_args.append(sw.loop_emb_t_all)

    if is_s0:
        out_shape: Any = tuple(
            jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(2 * n_coh)
        )
        out_specs: Any = tuple(
            pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(2 * n_coh)
        )
    elif not is_last:
        out_shape = tuple(
            jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(n_coh)
        )
        out_specs = tuple(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(n_coh))
    elif emit_out:
        out_shape = (
            jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16),
            *(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(n_coh)),
        )
        out_specs = (
            pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)),
            *(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(n_coh)),
        )
    else:
        out_shape = jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16)
        out_specs = pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        scratch_list.append(pltpu.VMEM((W, m_c), jnp.bfloat16))  # cur_t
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
        name=f"hydra_rollout_s{stage_idx}_2l",
        out_shape=out_shape,
        grid=(n_tiles,),
        in_specs=in_specs,
        out_specs=out_specs,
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


def make_rollout_mega_6l_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build Wave-10+ Dual-512 Ping-Pong Nx2L Pure-NT Zero-Transpose rollout operator."""
    _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)
    _mini_op = make_rollout_mini_noar_op(
        edge_type_39, interpret=interpret, lp_scheduler=lp_scheduler
    )

    def _run_with_stacked_sb(
        sw: StackedRolloutWeights | StackedMiniNoArRolloutWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN; >=8 unlocks Dual-512 m_tile=1024!)
        *,
        tap_stages: tuple[int, ...] = (),
    ) -> jax.Array | tuple[jax.Array, tuple[jax.Array, ...]]:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` (or `(enc_sb, tap_tuple)`) Nx2L rollout."""
        if not cfg.enable_attn_res:
            assert not tap_stages, "tap_stages requires enable_attn_res=True"
            assert isinstance(sw, StackedMiniNoArRolloutWeights)
            return _mini_op.run_prestacked_sb(sw, cfg, r0_sb)
        assert isinstance(sw, StackedRolloutWeights)
        assert supports_vertical_vmem_backbone(cfg) and cfg.enable_graph_bias
        n_sb_orig, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        eff_d = cfg.eff_depth
        n_stages = eff_d // 2
        assert eff_d >= 4 and eff_d % 2 == 0
        assert int(sw.w_qgkv_all.shape[0]) == eff_d
        assert F % 128 == 0
        assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
        assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
        coda_start_exec = (
            cfg.rec_core_start + cfg.rec_loops * cfg.rec_core_len
            if (cfg.rec_core_len > 0 and cfg.rec_loops > 1)
            else eff_d
        )
        if tap_stages and coda_start_exec < eff_d:
            assert coda_start_exec % 2 == 0, (
                f"tap_stages requires even coda_start_exec, got {coda_start_exec}"
            )
        coda_start_stage = coda_start_exec // 2
        for t in tap_stages:
            assert 0 <= t < n_stages, f"tap stage {t} out of [0, {n_stages})"
            if t < n_stages - 1 and coda_start_stage < n_stages:
                assert t < coda_start_stage, (
                    f"tap stage {t} must be < coda_start_stage={coda_start_stage} "
                    f"(or == n_stages - 1)"
                )
        loop_entry_flags = tuple(bool(cfg.is_loop_pass_entry(el)) for el in range(eff_d))
        if any(loop_entry_flags):
            assert sw.loop_emb_t_all is not None, (
                "loop_emb_t_all must be populated when cfg has recurrent loop entries"
            )
        eps = cfg.rms_eps

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        if n_sb_orig >= 8:
            dual = True
            sb_c = 4
            sb_per_tile = 8
            pad_sb = (8 - (n_sb_orig % 8)) % 8
            n_sb_pad = n_sb_orig + pad_sb
            if pad_sb > 0:
                r0_bf = jnp.pad(
                    r0_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
                )
        else:
            dual = False
            sb_c = 4 if n_sb_orig == 4 else 2
            sb_per_tile = sb_c
            pad_sb = 0
            n_sb_pad = n_sb_orig

        n_coh = 2 if dual else 1
        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile
        x_tiled = r0_bf.reshape(n_tiles, m_tile, W)

        r_by_slot: list[dict[int, jax.Array]] = [{} for _ in range(n_coh)]
        y_tiled: jax.Array | None = None

        for s in range(n_stages):
            is_last = s == n_stages - 1
            base_slots = attnres_stage_base_slots(
                s, cfg.attnres_max_sources, pin_prelude=cfg.pin_prelude_attnres
            )
            n_cache = len(base_slots)
            stage_loop_mask = (loop_entry_flags[2 * s], loop_entry_flags[2 * s + 1])
            emit_out = not is_last
            if s == 0:
                stage_inputs: tuple[jax.Array, ...] = (x_tiled,)
            else:
                stage_inputs = tuple(
                    r_by_slot[ci][slot] for ci in range(n_coh) for slot in base_slots
                )
            res_s = _stage_rollout_2l_pallas(
                s,
                n_stages,
                n_cache,
                stage_inputs,
                sw,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                loop_entry_mask=stage_loop_mask,
                emit_stage_out=emit_out,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            if s == 0:
                for ci in range(n_coh):
                    r_by_slot[ci][0] = res_s[ci]
                    r_by_slot[ci][4] = res_s[n_coh + ci]
            elif not is_last:
                for ci in range(n_coh):
                    r_by_slot[ci][4 * (s + 1)] = res_s[ci]
            elif emit_out:
                y_tiled = res_s[0]
                for ci in range(n_coh):
                    r_by_slot[ci][4 * (s + 1)] = res_s[1 + ci]
            else:
                y_tiled = res_s

        assert y_tiled is not None
        y_sb = y_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            y_sb = y_sb[:n_sb_orig]
        if not tap_stages:
            return y_sb

        tap_outs: list[jax.Array] = []
        for t in tap_stages:
            if t == n_stages - 1:
                tap_outs.append(y_sb)
            elif coda_start_stage == n_stages:
                tap_fin_slots = tuple(
                    attnres_source_slots(
                        4 * (t + 1),
                        2 * (t + 1),
                        max_sources=cfg.attnres_max_sources,
                        pin_prelude=cfg.pin_prelude_attnres,
                    )
                )
                src_wm_tuple = tuple(
                    jnp.stack([r_by_slot[0][slot], r_by_slot[1][slot]], axis=1)
                    if dual
                    else r_by_slot[0][slot][:, None, :, :]
                    for slot in tap_fin_slots
                )
                t_tiled = _final_ar_rmsnorm_wm_cohorts(
                    src_wm_tuple, sw.q_ar_t_all[-1, :, 0], sw.g_fin_t[:, 0], eps, dual
                )
                t_sb = t_tiled.reshape(n_sb_pad, 128, W)
                if pad_sb > 0:
                    t_sb = t_sb[:n_sb_orig]
                tap_outs.append(t_sb)
            else:
                tap_r_by_slot: list[dict[int, jax.Array]] = [
                    {4 * k: r_by_slot[ci][4 * k] for k in range(t + 2)} for ci in range(n_coh)
                ]
                t_tiled_c: jax.Array | None = None
                for j, c_s in enumerate(range(coda_start_stage, n_stages)):
                    is_last_c = c_s == n_stages - 1
                    v_s = t + 1 + j
                    coda_base_slots = attnres_stage_base_slots(
                        v_s, cfg.attnres_max_sources, pin_prelude=cfg.pin_prelude_attnres
                    )
                    n_cache_c = len(coda_base_slots)
                    coda_inputs = tuple(
                        tap_r_by_slot[ci][slot] for ci in range(n_coh) for slot in coda_base_slots
                    )
                    res_c = _stage_rollout_2l_pallas(
                        c_s,
                        n_stages,
                        n_cache_c,
                        coda_inputs,
                        sw,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=sb_c,
                        dual=dual,
                        loop_entry_mask=(False, False),
                        emit_stage_out=not is_last_c,
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    if not is_last_c:
                        for ci in range(n_coh):
                            tap_r_by_slot[ci][4 * (v_s + 1)] = res_c[ci]
                    else:
                        t_tiled_c = res_c
                assert t_tiled_c is not None
                t_sb = t_tiled_c.reshape(n_sb_pad, 128, W)
                if pad_sb > 0:
                    t_sb = t_sb[:n_sb_orig]
                tap_outs.append(t_sb)
        return y_sb, tuple(tap_outs)

    def _run_with_stacked(
        sw: StackedRolloutWeights | StackedMiniNoArRolloutWeights,
        cfg: V72ModelConfig,
        res_0: jax.Array,
        *,
        tap_stages: tuple[int, ...] = (),
    ) -> jax.Array | tuple[jax.Array, tuple[jax.Array, ...]]:
        if not cfg.enable_attn_res:
            assert not tap_stages, "tap_stages requires enable_attn_res=True"
            assert isinstance(sw, StackedMiniNoArRolloutWeights)
            return _mini_op.run_prestacked(sw, cfg, res_0)
        B, S, _ = res_0.shape
        assert S == 39
        align_sb = 8 if B >= 24 else (4 if B >= 12 else 2)
        x_sb, n_sb, _ = _pack_games_3_bf16(res_0, align_sb=align_sb)
        out = _run_with_stacked_sb(sw, cfg, x_sb, tap_stages=tap_stages)
        if not tap_stages:
            assert isinstance(out, jax.Array)
            return unpack_games_3_3d(out, n_sb, B)
        y_sb, tap_sbs = out
        return unpack_games_3_3d(y_sb, n_sb, B), tuple(
            unpack_games_3_3d(t_sb, n_sb, B) for t_sb in tap_sbs
        )

    def _mega_op(
        params: dict[str, jax.Array],
        cfg: V72ModelConfig,
        res_0: jax.Array,
        _edge_idx,
        *,
        tap_stages: tuple[int, ...] = (),
    ) -> jax.Array | tuple[jax.Array, tuple[jax.Array, ...]]:
        if not cfg.enable_attn_res:
            assert not tap_stages, "tap_stages requires enable_attn_res=True"
            return _mini_op(params, cfg, res_0, _edge_idx)
        sw = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
        if not isinstance(sw, StackedRolloutWeights):
            sw = pack_rollout_weights(params, cfg, e128_oh_f32, mask_128_f32)
        return _run_with_stacked(sw, cfg, res_0, tap_stages=tap_stages)

    def _run_with_stacked_sb_vh(
        sw: StackedMiniNoArRolloutWeights,
        vh_w: Any,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,
        orig_B: int,
    ) -> tuple[jax.Array, jax.Array]:
        assert (not cfg.enable_attn_res) and isinstance(sw, StackedMiniNoArRolloutWeights)
        return _mini_op.run_prestacked_sb_with_value_head(sw, vh_w, cfg, r0_sb, orig_B)

    _mega_op.pack_weights = lambda params, cfg: pack_rollout_weights(
        params, cfg, e128_oh_f32, mask_128_f32
    )  # type: ignore[attr-defined]
    _mega_op.pack_value_head_weights = _mini_op.pack_value_head_weights  # type: ignore[attr-defined]
    _mega_op.run_prestacked = _run_with_stacked  # type: ignore[attr-defined]
    _mega_op.run_prestacked_sb = _run_with_stacked_sb  # type: ignore[attr-defined]
    _mega_op.run_prestacked_sb_with_value_head = _run_with_stacked_sb_vh  # type: ignore[attr-defined]
    return _mega_op


_CACHED_ROLLOUT_OPS: dict[tuple[bytes, bool, bool | None], Any] = {}


def _get_cached_rollout_op(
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
    cached = _CACHED_ROLLOUT_OPS.get(key)
    if cached is None:
        cached = make_rollout_mega_6l_op(et, interpret=interpret, lp_scheduler=lp_scheduler)
        _CACHED_ROLLOUT_OPS[key] = cached
    return cached


def rollout_mega_6l_prestacked(
    stacked_w: StackedRolloutWeights | StackedMiniNoArRolloutWeights,
    res_0: jax.Array,
    cfg: V72ModelConfig,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    tap_stages: tuple[int, ...] = (),
) -> jax.Array | tuple[jax.Array, tuple[jax.Array, ...]]:
    """Shared pre-stacked Nx2L inference entrypoint (`[B, 39, W] -> [B, 39, W]` or `(enc, taps)`)."""
    kw = {"tap_stages": tap_stages} if tap_stages else {}
    if op is not None:
        return op.run_prestacked(stacked_w, cfg, res_0, **kw)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_rollout_op(
        et, interpret=interpret, lp_scheduler=lp_scheduler
    ).run_prestacked(stacked_w, cfg, res_0, **kw)


def rollout_mega_6l_prestacked_sb(
    stacked_w: StackedRolloutWeights | StackedMiniNoArRolloutWeights,
    r0_sb: jax.Array,
    cfg: V72ModelConfig,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    tap_stages: tuple[int, ...] = (),
) -> jax.Array | tuple[jax.Array, tuple[jax.Array, ...]]:
    """Zero-copy pre-stacked Nx2L Dual-512 rollout entrypoint (`[n_sb, 128, W]` or `(enc, taps)`)."""
    kw = {"tap_stages": tap_stages} if tap_stages else {}
    if op is not None:
        return op.run_prestacked_sb(stacked_w, cfg, r0_sb, **kw)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_rollout_op(
        et, interpret=interpret, lp_scheduler=lp_scheduler
    ).run_prestacked_sb(stacked_w, cfg, r0_sb, **kw)


__all__ = [
    "StackedRolloutWeights",
    "make_rollout_mega_6l_op",
    "pack_rollout_weights",
    "rollout_mega_6l_prestacked",
    "rollout_mega_6l_prestacked_sb",
]
