"""Dedicated `depth in (4, 6), enable_attn_res=False` Dual-512 Ping-Pong Vertical Rollout Kernels.

Physically separated from `rollout_mega_6l.py` (`D=6, enable_attn_res=True`) so legacy `14m`/`21m`
kernels remain 100% untouched while Mini / `fast*` (`enable_attn_res=False`) models get a dedicated,
zero-AttnRes vertical Pallas VMEM fast path:
- Supports `cfg.depth in (4, 6)` and any even head count `H` with `head_dim == 64` (`W = H * 64`,
  `W % 128 == 0`, `F % 128 == 0`), including `H=4` (`W=256`), `H=6` (`W=384`), and `H=8` (`W=512`).
- For `W == 256` and `F <= 1024` (`4m`, `5m_clean`, `6m`), fuses all `D` layers into a single
  `1xD` Pallas kernel (`20.1–27.6 MiB << 72 MiB` scoped VMEM) with zero intermediate HBM traffic
  and seamless cross-layer VPU || MXU ping-pong across every layer boundary; larger widths keep
  `n_stages = cfg.depth // 2` 2-layer stages.
- Plain pre-norm residual math (100% parity with XLA `model.py` when `enable_attn_res=False`):
  `h = h + attn(rmsnorm(h, g_pa))`, `h = h + ffn(rmsnorm(h, g_pf))`, and on the last stage
  `out = rmsnorm(h, final_norm.gamma)`, using single-EUP TPU v6e `vtanh` sigmoid/SiLU.
- Zero AttnRes overhead: no `q_ar` weights, no `r0/r4/r8` HBM history stack, no `xin_t`/`logits_cache`/
  `rstd_cache` VMEM scratch, and only ONE `[W, m_c]` BF16 residual tensor passed per cohort between
  adjacent multi-stage kernels.
- Dual-512 (`m_tile = 1024 = 512A + 512B`) base-pointer-disjoint VPU || MXU ping-pong for
  `n_sb >= 8`, with clean single-cohort fallback for tiny `n_sb < 8` batches.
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
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
)
from . import make_tpu_compiler_params, pl, pltpu
from .attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
    unpack_games_3_3d,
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


def _fast_sigmoid(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e hardware `vtanh` sigmoid (`<= 1e-7` err, eliminates `exp + rcp`)."""
    return jnp.float32(0.5) * jnp.tanh(jnp.float32(0.5) * x) + jnp.float32(0.5)


def _fast_silu(x: jax.Array) -> jax.Array:
    """Single-EUP-op TPU v6e hardware `vtanh` SiLU (`x * _fast_sigmoid(x)`)."""
    return x * _fast_sigmoid(x)


class StackedMiniNoArRolloutWeights(NamedTuple):
    """Pre-stacked `D in (4, 6)` zero-AttnRes BF16 weights (10 leaves; zero AttnRes buffers)."""

    w_qgkv_all: jax.Array  # [D, 4W, W] bf16
    w_o_all: jax.Array  # [D, W, W] bf16
    w_gu_all: jax.Array  # [D, 2F, W] bf16
    w_dn_all: jax.Array  # [D, W, F] bf16
    g_pa_t_all: jax.Array  # [D, W, 128] bf16
    g_q_t_all: jax.Array  # [D, W, 128] bf16
    g_k_t_all: jax.Array  # [D, W, 128] bf16
    g_pf_t_all: jax.Array  # [D, W, 128] bf16
    g_fin_t: jax.Array  # [W, 128] bf16
    b_h_T_all: jax.Array  # [D, H, 128_key, 128_query] f32


def pack_mini_rollout_weights(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    e128_oh_bf16: jax.Array | None = None,
    mask_128_f32: jax.Array | None = None,
    *,
    edge_type_39: np.ndarray | None = None,
) -> StackedMiniNoArRolloutWeights:
    """Stack all `D in (4, 6)` zero-AttnRes rollout weights once outside rollout/eval loops."""
    D = cfg.depth
    W = cfg.width
    H = cfg.heads
    assert D in (4, 6), f"Expected depth in (4, 6) for mini no-AR rollout, got depth={D}"
    assert not cfg.enable_attn_res, "pack_mini_rollout_weights requires enable_attn_res=False"
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"

    def _st128(arrs: list[jax.Array]) -> jax.Array:
        return jnp.stack(
            [jnp.broadcast_to(a.astype(jnp.bfloat16)[:, None], (W, 128)) for a in arrs], axis=0
        )

    bg_all = jnp.stack(
        [params[f"layers.{l}.b_graph"].astype(jnp.float32) for l in range(D)], axis=0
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
            bg_all.reshape(D * H, n_edges),
            e128_oh_bf16.astype(jnp.float32),
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(D, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    b_h_T_all = jnp.swapaxes(b_128, 2, 3)

    return StackedMiniNoArRolloutWeights(
        w_qgkv_all=jnp.stack(
            [params[f"layers.{l}.w_qgkv"].astype(jnp.bfloat16) for l in range(D)], axis=0
        ),
        w_o_all=jnp.stack(
            [params[f"layers.{l}.w_o"].astype(jnp.bfloat16) for l in range(D)], axis=0
        ),
        w_gu_all=jnp.stack(
            [params[f"layers.{l}.w_gate_up"].astype(jnp.bfloat16) for l in range(D)], axis=0
        ),
        w_dn_all=jnp.stack(
            [params[f"layers.{l}.w_down"].astype(jnp.bfloat16) for l in range(D)], axis=0
        ),
        g_pa_t_all=_st128([params[f"layers.{l}.gamma_pre_attn"] for l in range(D)]),
        g_q_t_all=_st128([params[f"layers.{l}.gamma_q"] for l in range(D)]),
        g_k_t_all=_st128([params[f"layers.{l}.gamma_k"] for l in range(D)]),
        g_pf_t_all=_st128([params[f"layers.{l}.gamma_pre_ffn"] for l in range(D)]),
        g_fin_t=jnp.broadcast_to(
            params["final_norm.gamma"].astype(jnp.bfloat16)[:, None], (W, 128)
        ),
        b_h_T_all=b_h_T_all,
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


class _NoArRolloutCohort(NamedTuple):
    """Compile-time handle grouping one cohort's base-pointer-disjoint VMEM buffers."""

    h_in_t: Any  # h_t on S0 (after entry transpose); stage input ref on S > 0
    h_t: Any  # VMEM [W, m_c] bf16 active residual stream
    h_out_t: Any  # Stage output [W, m_c] bf16 when not is_last, else None
    ln_t: Any  # VMEM [W, m_c] bf16
    ag_t: Any  # VMEM [W, m_c] bf16
    big_t: Any  # VMEM [big_w, m_c] bf16
    act_t: Any  # VMEM [F, m_c] bf16
    q_mat: Any  # VMEM [n_slots, 256, 256] bf16
    k_mat: Any  # VMEM [n_slots, 256, 256] bf16
    v_mat: Any  # VMEM [n_slots, 256, 256] bf16
    s_buf: Any  # VMEM [n_slots, 256, 256] f32
    pT_buf: Any  # VMEM [n_slots, 256, 256] bf16
    row_off: int  # 0 for Cohort A, m_c for Cohort B


def _transpose_entry_cohort(x_ref, dst_h_t, *, W: int, sb_c: int, row_off: int) -> None:
    """Transpose `[m_c, W]` slice of `x_ref` directly into `dst_h_t [W, m_c]`."""
    for sb in range(sb_c):
        s0 = sb * 128
        r_src = row_off + s0
        for c0 in range(0, W, 128):
            dst_h_t[c0 : c0 + 128, s0 : s0 + 128] = jnp.swapaxes(
                x_ref[r_src : r_src + 128, c0 : c0 + 128], 0, 1
            )


def _rmsnorm_fwd_cohort(
    src_t_ref,
    g_t_ref,
    g_layer: int | None,
    out_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    transpose_out: bool = False,
    row_off: int = 0,
) -> None:
    """Zero-XLU plain RMSNorm `[W, m_c] -> [W, m_c]` (or transposed `[m_tile, W]`) with 4x hoisted `gh`."""
    inv_w = 1.0 / float(W)
    rpa_list = []
    for sb in range(sb_c):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        rpa_list.append(lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps))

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
                    src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    * rpa
                    * gh0_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                h1 = (
                    src_t_ref[c0 + 64 : c0 + 128, s0 : s0 + 128].astype(jnp.float32)
                    * rpa
                    * gh1_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                out_buf[row_off + s0 : row_off + s0 + 128, c0 : c0 + 128] = jnp.swapaxes(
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
                xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                out_buf[c0 : c0 + 64, s0 : s0 + 128] = (xh * rpa_list[sb] * gh).astype(jnp.bfloat16)


def _swiglu_cohort(big_t_buf, act_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe (64, 128) Python-unrolled `vtanh` SwiGLU directly on `[2F, m_c] -> [F, m_c]`."""
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 64):
            g_v = big_t_buf[f0 : f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            silu_g = _fast_silu(g_v)
            u_v = big_t_buf[F + f0 : F + f0 + 64, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 64, s0 : s0 + 128] = (silu_g * u_v).astype(jnp.bfloat16)


def _attn_qkv_prep_all(
    c: _NoArRolloutCohort,
    gqt_r,
    gkt_r,
    l_loc: int,
    *,
    W: int,
    n_pairs: int,
    n_pairs_sb: int,
    eps: float,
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


def _attn_qkt_all(c: _NoArRolloutCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` QK^T GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_soft_all(
    c: _NoArRolloutCohort, bht_r, l_loc: int, *, n_pairs: int, n_pairs_sb: int
) -> None:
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


def _attn_pv_all(c: _NoArRolloutCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` PV GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_gate_all(c: _NoArRolloutCohort, *, W: int, n_pairs: int, n_pairs_sb: int) -> None:
    """VPU: all `n_pairs` output `vtanh` sigmoid gates `s_buf * sigmoid(G) -> ag_t`."""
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
                c.ag_t[c0 : c0 + 64, s_abs : s_abs + 128] = (o0 * _fast_sigmoid(g0)).astype(
                    jnp.bfloat16
                )
                o1 = c.s_buf[idx, sb_off + 64 : sb_off + 128, sb_off : sb_off + 128]
                g1 = c.big_t[W + c0 + 64 : W + c0 + 128, s_abs : s_abs + 128].astype(jnp.float32)
                c.ag_t[c0 + 64 : c0 + 128, s_abs : s_abs + 128] = (o1 * _fast_sigmoid(g1)).astype(
                    jnp.bfloat16
                )


def _stage_rollout_noar_pallas(
    stage_idx: int,
    stage_inputs: tuple[jax.Array, ...],
    sw: StackedMiniNoArRolloutWeights,
    *,
    depth: int,
    stage_depth: int,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one `stage_depth`-layer zero-AttnRes Rollout Pallas kernel (`1xD` fused or `2L` stage)."""
    assert depth in (4, 6) and stage_depth in (2, depth) and depth % stage_depth == 0
    n_stages = depth // stage_depth
    assert 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots = n_pairs * n_pairs_sb
    n_coh = 2 if dual else 1

    if stage_idx == 0:
        x_tiled = stage_inputs[0]
        n_tiles, _, W = x_tiled.shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)

    def _mxu_wqgkv(c: _NoArRolloutCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _NoArRolloutCohort, wo_r, l_loc: int) -> None:
        skip_src = c.h_in_t if l_loc == 0 else c.h_t
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        c.h_t[...] = (skip_src[...].astype(jnp.float32) + proj).astype(jnp.bfloat16)

    def _mxu_wgu(c: _NoArRolloutCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(c: _NoArRolloutCohort, wdn_r, l_loc: int, dst_is_stage_out: bool) -> None:
        dst = c.h_out_t if dst_is_stage_out else c.h_t
        dst[...] = (
            c.h_t[...].astype(jnp.float32)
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
            in_h_refs: tuple[Any, ...] = ()
        else:
            x_ref = None
            in_h_refs = tuple(args[pos : pos + n_coh])
            pos += n_coh

        # 2. `stage_depth`-layer weights
        wqgkv_r, wo_r, wgu_r, wdn_r = args[pos : pos + 4]
        pos += 4
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        bht_r = args[pos]
        pos += 1
        if is_last:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None

        # 3. Stage outputs
        if is_last:
            h_outs: tuple[Any, ...] = ()
            y_ref = args[pos]
            pos += 1
        else:
            h_outs = tuple(args[pos : pos + n_coh])
            pos += n_coh
            y_ref = None

        # 4. Disjoint per-cohort scratch buffers
        cohorts: list[_NoArRolloutCohort] = []
        for ci in range(n_coh):
            h_t = args[pos]
            pos += 1
            ln_t, ag_t, big_t, act_t = args[pos : pos + 4]
            pos += 4
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _NoArRolloutCohort(
                    h_in_t=h_t if stage_idx == 0 else in_h_refs[ci],
                    h_t=h_t,
                    h_out_t=None if is_last else h_outs[ci],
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

        dst_out_last = not is_last

        if not dual:
            c = cohorts[0]
            if stage_idx == 0:
                _transpose_entry_cohort(x_ref, c.h_t, W=W, sb_c=sb_c, row_off=0)
            for l_loc in range(stage_depth):
                h_src_a = c.h_in_t if l_loc == 0 else c.h_t
                _rmsnorm_fwd_cohort(h_src_a, gpa_t_r, l_loc, c.ln_t, W=W, sb_c=sb_c, eps=eps)
                _mxu_wqgkv(c, wqgkv_r, l_loc)
                _attn_qkv_prep_all(
                    c, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _attn_qkt_all(c, n_slots=n_slots)
                _attn_soft_all(c, bht_r, l_loc, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _attn_pv_all(c, n_slots=n_slots)
                _attn_gate_all(c, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
                _mxu_wo(c, wo_r, l_loc)
                _rmsnorm_fwd_cohort(c.h_t, gpf_t_r, l_loc, c.ln_t, W=W, sb_c=sb_c, eps=eps)
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                _mxu_wdn(c, wdn_r, l_loc, dst_out_last if l_loc == stage_depth - 1 else False)
            if is_last:
                _rmsnorm_fwd_cohort(
                    c.h_t,
                    gfin_t_r,
                    None,
                    y_ref,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    transpose_out=True,
                    row_off=0,
                )
            return

        # Dual-512 (512A + 512B) Base-Pointer-Disjoint VPU || MXU Ping-Pong Schedule
        ca, cb = cohorts[0], cohorts[1]

        for l_loc in range(stage_depth):
            if l_loc == 0:
                # Overlap Cohort B entry transpose + pre-attn norm behind Cohort A wqgkv
                if stage_idx == 0:
                    _transpose_entry_cohort(x_ref, ca.h_t, W=W, sb_c=sb_c, row_off=ca.row_off)
                _rmsnorm_fwd_cohort(ca.h_in_t, gpa_t_r, 0, ca.ln_t, W=W, sb_c=sb_c, eps=eps)
                _mxu_wqgkv(ca, wqgkv_r, 0)
                if stage_idx == 0:
                    _transpose_entry_cohort(x_ref, cb.h_t, W=W, sb_c=sb_c, row_off=cb.row_off)
                _rmsnorm_fwd_cohort(cb.h_in_t, gpa_t_r, 0, cb.ln_t, W=W, sb_c=sb_c, eps=eps)
                _mxu_wqgkv(cb, wqgkv_r, 0)
            else:
                # ca.ln_t was already bridged behind previous layer's MXU(B) wdn
                _mxu_wqgkv(ca, wqgkv_r, l_loc)
                _rmsnorm_fwd_cohort(cb.h_t, gpa_t_r, l_loc, cb.ln_t, W=W, sb_c=sb_c, eps=eps)
                _mxu_wqgkv(cb, wqgkv_r, l_loc)

            _attn_qkv_prep_all(
                ca, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
            )
            _attn_qkt_all(ca, n_slots=n_slots)
            _attn_qkv_prep_all(
                cb, gqt_r, gkt_r, l_loc, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb, eps=eps
            )
            _attn_qkt_all(cb, n_slots=n_slots)
            _attn_soft_all(ca, bht_r, l_loc, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
            _attn_pv_all(ca, n_slots=n_slots)
            _attn_soft_all(cb, bht_r, l_loc, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
            _attn_pv_all(cb, n_slots=n_slots)
            _attn_gate_all(ca, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
            _mxu_wo(ca, wo_r, l_loc)
            _attn_gate_all(cb, W=W, n_pairs=n_pairs, n_pairs_sb=n_pairs_sb)
            _mxu_wo(cb, wo_r, l_loc)
            _rmsnorm_fwd_cohort(ca.h_t, gpf_t_r, l_loc, ca.ln_t, W=W, sb_c=sb_c, eps=eps)
            _mxu_wgu(ca, wgu_r, l_loc)
            _rmsnorm_fwd_cohort(cb.h_t, gpf_t_r, l_loc, cb.ln_t, W=W, sb_c=sb_c, eps=eps)
            _mxu_wgu(cb, wgu_r, l_loc)
            _swiglu_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
            dst_out = dst_out_last if l_loc == stage_depth - 1 else False
            _mxu_wdn(ca, wdn_r, l_loc, dst_out)
            _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
            _mxu_wdn(cb, wdn_r, l_loc, dst_out)

            if l_loc + 1 < stage_depth:
                # Seamless Layer l -> l+1 bridge: MXU(B): wdn(l) || VPU(A): rmsnorm(l+1, pre_attn)
                _rmsnorm_fwd_cohort(ca.h_t, gpa_t_r, l_loc + 1, ca.ln_t, W=W, sb_c=sb_c, eps=eps)

        if is_last:
            # Overlap final_norm(A) behind wdn(B), then final_norm(B)
            _rmsnorm_fwd_cohort(
                ca.h_t,
                gfin_t_r,
                None,
                y_ref,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=ca.row_off,
            )
            _rmsnorm_fwd_cohort(
                cb.h_t,
                gfin_t_r,
                None,
                y_ref,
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
            pl.BlockSpec((stage_depth, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, 2 * F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, H, 128, 128), lambda i: (stage_idx, 0, 0, 0)),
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
            sw.b_h_T_all,
        ]
    )
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(sw.g_fin_t)

    if is_last:
        out_shape: Any = jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16)
        out_specs: Any = pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0))
    else:
        out_shape = tuple(
            jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16) for _ in range(n_coh)
        )
        out_specs = tuple(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)) for _ in range(n_coh))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        scratch_list.extend(
            [
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # h_t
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

    k_name = (
        f"hydra_rollout_noar_d{depth}_1x{depth}"
        if stage_depth == depth
        else f"hydra_rollout_noar_d{depth}_s{stage_idx}_2l"
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=k_name,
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


def make_rollout_mini_noar_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build dedicated `D in (4, 6), enable_attn_res=False` Dual-512 vertical rollout operator."""
    _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    def _run_with_stacked_sb(
        sw: StackedMiniNoArRolloutWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` zero-AttnRes Dual-512 rollout."""
        assert (
            cfg.depth in (4, 6)
            and cfg.rec_loops == 1
            and (not cfg.enable_attn_res)
            and cfg.enable_graph_bias
        )
        n_sb_orig, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
        assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
        eps = cfg.rms_eps
        # Fuse all D layers into one 1xD VMEM-resident kernel for W=256 (<= 31.3 MiB << 72 MiB)
        stage_depth = cfg.depth if (W == 256 and F <= 1024) else 2
        n_stages = cfg.depth // stage_depth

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

        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile
        cur_h: tuple[jax.Array, ...] = (r0_bf.reshape(n_tiles, m_tile, W),)
        y_tiled: jax.Array | None = None

        for stage_idx in range(n_stages):
            is_last = stage_idx == n_stages - 1
            out = _stage_rollout_noar_pallas(
                stage_idx,
                cur_h,
                sw,
                depth=cfg.depth,
                stage_depth=stage_depth,
                is_last=is_last,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            if is_last:
                y_tiled = out
            else:
                cur_h = out

        assert y_tiled is not None
        y_sb = y_tiled.reshape(n_sb_pad, 128, W)
        return y_sb[:n_sb_orig] if pad_sb > 0 else y_sb

    def _run_with_stacked(
        sw: StackedMiniNoArRolloutWeights, cfg: V72ModelConfig, res_0: jax.Array
    ) -> jax.Array:
        B, S, _ = res_0.shape
        assert S == 39
        align_sb = 8 if B >= 24 else (4 if B >= 12 else 2)
        x_sb, n_sb, _ = _pack_games_3_bf16(res_0, align_sb=align_sb)
        y_sb = _run_with_stacked_sb(sw, cfg, x_sb)
        return unpack_games_3_3d(y_sb, n_sb, B)

    def _mini_op(
        params: dict[str, jax.Array], cfg: V72ModelConfig, res_0: jax.Array, _edge_idx=None
    ) -> jax.Array:
        sw = params.get("_stacked_rollout_w") if isinstance(params, dict) else None
        if not isinstance(sw, StackedMiniNoArRolloutWeights):
            sw = pack_mini_rollout_weights(params, cfg, e128_oh_f32, mask_128_f32)
        return _run_with_stacked(sw, cfg, res_0)

    _mini_op.pack_weights = lambda params, cfg: pack_mini_rollout_weights(
        params, cfg, e128_oh_f32, mask_128_f32
    )  # type: ignore[attr-defined]
    _mini_op.run_prestacked = _run_with_stacked  # type: ignore[attr-defined]
    _mini_op.run_prestacked_sb = _run_with_stacked_sb  # type: ignore[attr-defined]
    return _mini_op


_CACHED_MINI_ROLLOUT_OPS: dict[tuple[bytes, bool, bool | None], Any] = {}


def _get_cached_mini_rollout_op(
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
    cached = _CACHED_MINI_ROLLOUT_OPS.get(key)
    if cached is None:
        cached = make_rollout_mini_noar_op(et, interpret=interpret, lp_scheduler=lp_scheduler)
        _CACHED_MINI_ROLLOUT_OPS[key] = cached
    return cached


def rollout_mini_noar_prestacked(
    stacked_w: StackedMiniNoArRolloutWeights,
    res_0: jax.Array,
    cfg: V72ModelConfig,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Pre-stacked `D in (4, 6), AR=OFF` rollout entrypoint (`[B, 39, W] -> [B, 39, W]`)."""
    if op is not None:
        return op.run_prestacked(stacked_w, cfg, res_0)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_mini_rollout_op(
        et, interpret=interpret, lp_scheduler=lp_scheduler
    ).run_prestacked(stacked_w, cfg, res_0)


def rollout_mini_noar_prestacked_sb(
    stacked_w: StackedMiniNoArRolloutWeights,
    r0_sb: jax.Array,
    cfg: V72ModelConfig,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Zero-copy pre-stacked `D in (4, 6), AR=OFF` rollout entrypoint (`[n_sb, 128, W] -> [n_sb, 128, W]`)."""
    if op is not None:
        return op.run_prestacked_sb(stacked_w, cfg, r0_sb)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_mini_rollout_op(
        et, interpret=interpret, lp_scheduler=lp_scheduler
    ).run_prestacked_sb(stacked_w, cfg, r0_sb)


def rollout_mini_noar(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
) -> jax.Array:
    """Drop-in `D in (4, 6), AR=OFF` rollout entrypoint accepting a flat model `params` dict."""
    if op is not None:
        return op(params, cfg, res_0, None)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_mini_rollout_op(et, interpret=interpret, lp_scheduler=lp_scheduler)(
        params, cfg, res_0, None
    )


__all__ = [
    "StackedMiniNoArRolloutWeights",
    "make_rollout_mini_noar_op",
    "pack_mini_rollout_weights",
    "rollout_mini_noar",
    "rollout_mini_noar_prestacked",
    "rollout_mini_noar_prestacked_sb",
]
