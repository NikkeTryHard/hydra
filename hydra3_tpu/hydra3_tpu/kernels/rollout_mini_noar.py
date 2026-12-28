"""Dedicated `depth in (4, 6), enable_attn_res=False` Phase-Shifted Dual-1024/Dual-512 Vertical Rollout.

Physically separated from `rollout_mega_6l.py` (`D=6, enable_attn_res=True`) so legacy `14m`/`21m`
kernels remain 100% untouched while Mini / `fast*` (`enable_attn_res=False`) models get a dedicated,
zero-AttnRes vertical Pallas VMEM fast path:
- Supports `cfg.depth in (4, 6)` and any even head count `H` with `head_dim == 64` (`W = H * 64`,
  `W % 128 == 0`, `F % 128 == 0`), including `H=4` (`W=256`), `H=6` (`W=384`), and `H=8` (`W=512`).
- For `W == 256` and `F <= 1024` (`4m`, `5m_clean`, `6m`), fuses all `D` layers into a single
  `1xD` Pallas kernel:
  - Dual-1024 (`sb_c = 8, m_c = 1024, m_tile = 2048 = 16` SBs) when `HYDRA3_FWD_DUAL1024=1`
    (default) and `n_sb >= 16` and `n_sb % 16 == 0` (e.g., `B=512 -> 176` SBs, `B=2048 -> 688` SBs,
    zero extra padding; `30.44 MiB` explicit VMEM on `5m_clean` << `92 MiB`).
  - Improved Dual-512 (`sb_c = 4, m_c = 512, m_tile = 1024 = 8` SBs) for `n_sb % 16 != 0` (e.g.,
    `B=256 -> 88` SBs, zero extra padding; `20.88 MiB` on `5m_clean`), `W >= 384` (`2L` stages),
    or `HYDRA3_FWD_DUAL1024=0`.
- Zero-spill VPU / VMEM optimizations (0% math change vs XLA `model.py`):
  - 2-half `(64, 128)` online softmax with `bht_r` hoisted once per head across all `sb_c` SBs
    (`<= 20/32` VREGs, zero spills).
  - Fused `_mxu_wo` / `_mxu_wdn` BF16 residual-add + next-RMSNorm Pass-1 (`0-ULP` bit-exact,
    eliminating Pass-1 VMEM reads across every internal sublayer).
  - `(32, 128)` sub-tiled SwiGLU & attention gate (`<= 12/32` VREGs), 1-pair per-head-pair
    attention scratch (`n_slots = n_pairs_sb`), and phase-shifted `ATTN(A) || FFN(B)` ping-pong.
"""

from __future__ import annotations

import math
import os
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


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean env var {name}={raw!r}; expected 0/1/true/false")


def _use_fwd_dual1024(fwd_dual1024: bool | None) -> bool:
    return _env_bool("HYDRA3_FWD_DUAL1024", True) if fwd_dual1024 is None else bool(fwd_dual1024)


def estimate_mini_rollout_vmem_mib(
    *,
    W: int = 256,
    F: int = 512,
    H: int = 4,
    stage_depth: int = 6,
    is_last: bool = True,
    is_s0: bool = True,
    sb_c: int = 8,
    dual: bool = True,
) -> dict[str, float]:
    """Exact byte-accurate explicit VMEM budget (MiB) for `rollout_mini_noar` kernels.

    Verified `5m_clean` (`W=256, F=512, H=4, D=6, 1x6L`, 1-pair attention scratch) budgets:
    - Dual-1024 (`sb_c=8, m_c=1024, m_tile=2048`): `30.44 MiB` (`w=11.31, scr=15.12, io2x=4.00`)
    - Dual-512  (`sb_c=4, m_c=512,  m_tile=1024`): `20.88 MiB` (`w=11.31, scr=7.56,  io2x=2.00`)
    """
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_coh = 2 if dual else 1
    n_pairs_sb = sb_c // 2
    big_w = max(2 * F, 4 * W)
    mib = float(1024 * 1024)

    w_per_l = (4 * W * W + W * W + 2 * F * W + W * F + 4 * W * 128) * 2 + H * 128 * 128 * 4
    w_bytes = stage_depth * w_per_l + (W * 128 * 2 if is_last else 0)
    # Per-cohort scratch: h_t, ln_t, ag_t, big_t, act_t (bf16), rpa_buf (2,8,m_c f32),
    # 1-pair attention scratch (n_pairs_sb slots of q/k/v/pT bf16 + s_buf f32)
    scr_per_coh = (
        (3 * W * m_c + big_w * m_c + F * m_c) * 2
        + 2 * 8 * m_c * 4
        + n_pairs_sb * 256 * 256 * (4 * 2 + 4)
    )
    scr_bytes = n_coh * scr_per_coh
    io_in = (m_tile * W * 2) if is_s0 else (n_coh * W * m_c * 2)
    io_out = (m_tile * W * 2) if is_last else (n_coh * W * m_c * 2)
    io_2x_bytes = 2 * (io_in + io_out)
    total = w_bytes + scr_bytes + io_2x_bytes
    return {
        "weights_mib": w_bytes / mib,
        "scratch_mib": scr_bytes / mib,
        "io_2x_mib": io_2x_bytes / mib,
        "total_mib": total / mib,
    }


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


def _max8(v64: jax.Array) -> jax.Array:
    """Pure-VPU balanced 3-deep pairwise 8-VREG max `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return jnp.maximum(
        jnp.maximum(jnp.maximum(v64[0:8], v64[8:16]), jnp.maximum(v64[16:24], v64[24:32])),
        jnp.maximum(jnp.maximum(v64[32:40], v64[40:48]), jnp.maximum(v64[48:56], v64[56:64])),
    )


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


class StackedMiniValueHeadWeights(NamedTuple):
    """Pre-packed TPU VMEM weights for fused ValueHead epilogue (`~0.85 MiB` at `W=256`)."""

    seeds_32: jax.Array  # [32, W] bf16 (4 blocks of 8 identical rows, block k = pma_seeds[k])
    w_in_4: jax.Array  # [4, W, W] bf16 (seed-sliced critic.w_in [W, 4*W])
    b_in_8: jax.Array  # [8, W] bf16 (broadcast critic.b_in)
    w_sb1: jax.Array  # [W, W] bf16 (critic.w_sb1)
    w_sb2: jax.Array  # [W, W] bf16 (critic.w_sb2)
    w_head_128: jax.Array  # [128, W] bf16 ([w_rank4(16); w_hlgauss(21); zeros(91)])
    b_head_8: jax.Array  # [8, 128] f32 ([b_rank4(16); b_hlgauss(21); zeros(91)])
    alpha_8: jax.Array  # [8, 128] f32 (broadcast critic.alpha_sb1[0])


def pack_mini_value_head_weights(
    params: dict[str, jax.Array], cfg: V72ModelConfig
) -> StackedMiniValueHeadWeights:
    """Pack `critic.*` ValueHead parameters into native `(8, 128)`-aligned TPU VMEM tensors."""
    W = int(cfg.width)
    seeds_4 = params["critic.pma_seeds"].astype(jnp.bfloat16)  # [4, W]
    seeds_32 = jnp.repeat(seeds_4, 8, axis=0)  # [32, W]
    w_in = params["critic.w_in"].astype(jnp.bfloat16)  # [W, 4*W]
    w_in_4 = jnp.swapaxes(w_in.reshape(W, 4, W), 0, 1)  # [4, W, W]
    b_in_8 = jnp.broadcast_to(params["critic.b_in"].astype(jnp.bfloat16)[None, :], (8, W))
    w_sb1 = params["critic.w_sb1"].astype(jnp.bfloat16)
    w_sb2 = params["critic.w_sb2"].astype(jnp.bfloat16)
    w_rk4 = params["critic.w_rank4"].astype(jnp.bfloat16)  # [16, W]
    w_hlg = params["critic.w_hlgauss"].astype(jnp.bfloat16)  # [21, W]
    n_hlg = int(w_hlg.shape[0])
    pad_h = 128 - 16 - n_hlg
    assert pad_h >= 0, f"Unexpected hlgauss bins {n_hlg} > 112"
    w_head_128 = jnp.concatenate([w_rk4, w_hlg, jnp.zeros((pad_h, W), dtype=jnp.bfloat16)], axis=0)
    b_rk4 = params["critic.b_rank4"].astype(jnp.float32)
    b_hlg = params["critic.b_hlgauss"].astype(jnp.float32)
    b_head_1 = jnp.concatenate([b_rk4, b_hlg, jnp.zeros((pad_h,), dtype=jnp.float32)], axis=0)
    b_head_8 = jnp.broadcast_to(b_head_1[None, :], (8, 128))
    alpha_8 = jnp.broadcast_to(params["critic.alpha_sb1"].astype(jnp.float32)[0:1, None], (8, 128))
    return StackedMiniValueHeadWeights(
        seeds_32=seeds_32,
        w_in_4=w_in_4,
        b_in_8=b_in_8,
        w_sb1=w_sb1,
        w_sb2=w_sb2,
        w_head_128=w_head_128,
        b_head_8=b_head_8,
        alpha_8=alpha_8,
    )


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
    rpa_buf: Any  # VMEM [2, 8, m_c] f32 (shared: fused rpa[0] / online-softmax (m0, l0))
    q_mat: Any  # VMEM [n_pairs_sb, 256, 256] bf16 (1-pair scratch)
    k_mat: Any  # VMEM [n_pairs_sb, 256, 256] bf16 (1-pair scratch)
    v_mat: Any  # VMEM [n_pairs_sb, 256, 256] bf16 (1-pair scratch)
    s_buf: Any  # VMEM [n_pairs_sb, 256, 256] f32 (1-pair scratch)
    pT_buf: Any  # VMEM [n_pairs_sb, 256, 256] bf16 (1-pair scratch)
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


def _res_add_and_rpa_cohort(
    skip_ref,
    proj_f32: jax.Array,
    dst_ref,
    rpa_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
    compute_rpa: bool,
) -> None:
    """Fused `(64, 128)` BF16 residual-add + next-RMSNorm Pass-1 (`0-ULP` bit-exact)."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_c):
        s0 = sb * 128
        if compute_rpa:
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                h_bf = (
                    skip_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s0 : s0 + 128]
                ).astype(jnp.bfloat16)
                dst_ref[c0 : c0 + 64, s0 : s0 + 128] = h_bf
                hf = h_bf.astype(jnp.float32)
                acc8 = acc8 + _sum8(hf * hf)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            rpa_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa, (8, 128))
        else:
            for c0 in range(0, W, 64):
                dst_ref[c0 : c0 + 64, s0 : s0 + 128] = (
                    skip_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s0 : s0 + 128]
                ).astype(jnp.bfloat16)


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
    rpa_buf=None,
    use_precomputed_rpa: bool = False,
) -> None:
    """Zero-XLU plain RMSNorm with hoisted `gh` and optional fused-Pass-1 `rpa_buf`."""
    inv_w = 1.0 / float(W)
    if not use_precomputed_rpa:
        assert rpa_buf is not None
        for sb in range(sb_c):
            s0 = sb * 128
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                acc8 = acc8 + _sum8(xh * xh)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            rpa_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa, (8, 128))

    assert rpa_buf is not None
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
                rpa = rpa_buf[0, 0:1, s0 : s0 + 128]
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
                rpa = rpa_buf[0, 0:1, s0 : s0 + 128]
                xh = src_t_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                out_buf[c0 : c0 + 64, s0 : s0 + 128] = (xh * rpa * gh).astype(jnp.bfloat16)


def _swiglu_cohort(big_t_buf, act_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe `(32, 128)` Python-unrolled exact SwiGLU (peak `<= 12/32` VREGs)."""
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 32):
            g_v = big_t_buf[f0 : f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            u_v = big_t_buf[F + f0 : F + f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 32, s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)


def _attn_qkv_prep_p(
    c: _NoArRolloutCohort,
    gqt_r,
    gkt_r,
    l_loc: int,
    p: int,
    *,
    W: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """VPU: 1-pair QK-RMSNorm + V-pack for head-pair `p` into `[n_pairs_sb, 256, 256]` buffers."""
    inv64 = 1.0 / 64.0
    c0 = p * 128
    for hi in (0, 1):
        r0 = hi * 64
        gq = gqt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                qh = c.big_t[c0 + r0 : c0 + r0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
                rq = lax.rsqrt(jnp.sum(_sum8(qh * qh), axis=0, keepdims=True) * inv64 + eps)
                c.q_mat[pi, sb_off + r0 : sb_off + r0 + 64, sb_off : sb_off + 128] = (
                    qh * rq * gq
                ).astype(jnp.bfloat16)
    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        gk = gkt_r[l_loc, c0 + r0 : c0 + r0 + 64, :].astype(jnp.float32)
        for pi in range(n_pairs_sb):
            s0 = pi * 256
            for sb_off in (0, 128):
                s_abs = s0 + sb_off
                kh = c.big_t[2 * W + c0 + r0 : 2 * W + c0 + r0 + 64, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                rk = lax.rsqrt(jnp.sum(_sum8(kh * kh), axis=0, keepdims=True) * inv64 + eps)
                c.k_mat[pi, sb_off + r0 : sb_off + r0 + 64, k_col : k_col + 128] = (
                    kh * rk * gk
                ).astype(jnp.bfloat16)
    for pi in range(n_pairs_sb):
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            c.v_mat[pi, sb_off : sb_off + 64, 0:128] = c.big_t[
                3 * W + c0 : 3 * W + c0 + 64, s_abs : s_abs + 128
            ]
            c.v_mat[pi, sb_off + 64 : sb_off + 128, 128:256] = c.big_t[
                3 * W + c0 + 64 : 3 * W + c0 + 128, s_abs : s_abs + 128
            ]


def _attn_qkt_p(c: _NoArRolloutCohort, *, n_pairs_sb: int) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` QK^T GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        c.s_buf[pi, :, :] = lax.dot_general(
            c.k_mat[pi, :, :],
            c.q_mat[pi, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_soft_p(c: _NoArRolloutCohort, bht_r, l_loc: int, p: int, *, n_pairs_sb: int) -> None:
    """VPU: 2-half `(64, 128)` online softmax with hoisted `b0`/`b1` (`<= 20/32` VREGs, 0 spills)."""
    scale_log2 = 0.125 * _LOG2E
    h0 = 2 * p
    h1 = h0 + 1
    for h_off, h_idx in ((0, h0), (128, h1)):
        # Pass 1: hoist b0 [0:64, :] ONCE per head across all sb_c superblocks
        b0 = bht_r[l_loc, h_idx, 0:64, :]
        for pi in range(n_pairs_sb):
            s0_base = pi * 256
            for sb_off in (0, 128):
                s_abs = s0_base + sb_off
                s0 = c.s_buf[pi, h_off : h_off + 64, sb_off : sb_off + 128] * scale_log2 + b0
                m0 = jnp.max(_max8(s0), axis=0, keepdims=True)
                s0_shift = jnp.where(m0 > -1.0e20, s0 - m0, jnp.float32(-1.0e9))
                e0 = jnp.exp2(s0_shift)
                l0 = jnp.sum(_sum8(e0), axis=0, keepdims=True)
                c.s_buf[pi, h_off : h_off + 64, sb_off : sb_off + 128] = e0
                c.rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(m0, (8, 128))
                c.rpa_buf[1, :, s_abs : s_abs + 128] = jnp.broadcast_to(l0, (8, 128))

        # Pass 2: hoist b1 [64:128, :] ONCE per head; finish online rescale & write p1 then p0
        b1 = bht_r[l_loc, h_idx, 64:128, :]
        for pi in range(n_pairs_sb):
            s0_base = pi * 256
            for sb_off in (0, 128):
                s_abs = s0_base + sb_off
                s1 = c.s_buf[pi, h_off + 64 : h_off + 128, sb_off : sb_off + 128] * scale_log2 + b1
                m1 = jnp.max(_max8(s1), axis=0, keepdims=True)
                m0 = c.rpa_buf[0, 0:1, s_abs : s_abs + 128]
                l0 = c.rpa_buf[1, 0:1, s_abs : s_abs + 128]
                m = jnp.maximum(m0, m1)
                alpha = jnp.exp2(jnp.where(m0 > -1.0e20, m0 - m, jnp.float32(-1.0e9)))
                s1_shift = jnp.where(m > -1.0e20, s1 - m, jnp.float32(-1.0e9))
                e1 = jnp.exp2(s1_shift)
                l = alpha * l0 + jnp.sum(_sum8(e1), axis=0, keepdims=True)
                l_safe = jnp.where(l > 0.0, l, jnp.float32(1.0))
                inv_l = jnp.where(l > 0.0, lax.reciprocal(l_safe), jnp.float32(0.0))
                c.pT_buf[pi, h_off + 64 : h_off + 128, sb_off : sb_off + 128] = (e1 * inv_l).astype(
                    jnp.bfloat16
                )
                e0 = c.s_buf[pi, h_off : h_off + 64, sb_off : sb_off + 128]
                c.pT_buf[pi, h_off : h_off + 64, sb_off : sb_off + 128] = (
                    e0 * (alpha * inv_l)
                ).astype(jnp.bfloat16)


def _attn_pv_p(c: _NoArRolloutCohort, *, n_pairs_sb: int) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` PV GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        c.s_buf[pi, :, :] = lax.dot_general(
            c.v_mat[pi, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _attn_gate_p(c: _NoArRolloutCohort, p: int, *, W: int, n_pairs_sb: int) -> None:
    """VPU: `(32, 128)` sub-tiled output sigmoid gate for head-pair `p` (`<= 12/32` VREGs)."""
    c0 = p * 128
    for pi in range(n_pairs_sb):
        s0 = pi * 256
        for sb_off in (0, 128):
            s_abs = s0 + sb_off
            for r0 in (0, 32, 64, 96):
                o_v = c.s_buf[pi, sb_off + r0 : sb_off + r0 + 32, sb_off : sb_off + 128]
                g_v = c.big_t[W + c0 + r0 : W + c0 + r0 + 32, s_abs : s_abs + 128].astype(
                    jnp.float32
                )
                c.ag_t[c0 + r0 : c0 + r0 + 32, s_abs : s_abs + 128] = (
                    o_v * jax.nn.sigmoid(g_v)
                ).astype(jnp.bfloat16)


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
    vh_w: StackedMiniValueHeadWeights | None = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one `stage_depth`-layer zero-AttnRes Rollout Pallas kernel (`1xD` fused or `2L` stage).

    Exact explicit VMEM (`5m_clean` `W=256, F=512, H=4, D=6, 1x6L`, 1-pair attention scratch):
    - Dual-1024 (`sb_c=8, m_c=1024, m_tile=2048`): `30.44 MiB` (`11.31` w + `15.12` scr + `4.00` io2x)
    - Dual-1024 + fused ValueHead (`vh_w != None`): `27.39 MiB` (`-3.05 MiB` net; `0` `enc_sb` HBM!)
    - Dual-512  (`sb_c=4, m_c=512,  m_tile=1024`): `20.88 MiB` (`11.31` w + `7.56`  scr + `2.00` io2x)
    """
    assert depth in (2, 4, 6) and stage_depth in (2, depth) and depth % stage_depth == 0
    n_stages = depth // stage_depth
    assert 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_coh = 2 if dual else 1
    use_vh = bool(is_last and (vh_w is not None))
    n_r_coh = n_pairs_sb * 8

    if stage_idx == 0:
        x_tiled = stage_inputs[0]
        n_tiles, _, W = x_tiled.shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)
    inv_sqrt_w_py = float(1.0 / math.sqrt(float(W)))

    def _mxu_wqgkv(c: _NoArRolloutCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _NoArRolloutCohort, wo_r, l_loc: int, *, compute_rpa: bool = True) -> None:
        skip_src = c.h_in_t if l_loc == 0 else c.h_t
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            skip_src, proj, c.h_t, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

    def _mxu_wgu(c: _NoArRolloutCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(
        c: _NoArRolloutCohort,
        wdn_r,
        l_loc: int,
        dst_is_stage_out: bool,
        *,
        compute_rpa: bool,
    ) -> None:
        dst = c.h_out_t if dst_is_stage_out else c.h_t
        proj = lax.dot_general(
            wdn_r[l_loc, :, :],
            c.act_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            c.h_t, proj, dst, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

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
        if use_vh:
            (
                vh_seeds_r,
                vh_win_r,
                vh_bin_r,
                vh_wsb1_r,
                vh_wsb2_r,
                vh_whead_r,
                vh_bhead_r,
                vh_alpha_r,
            ) = args[pos : pos + 8]
            pos += 8
        else:
            vh_seeds_r = vh_win_r = vh_bin_r = vh_wsb1_r = None
            vh_wsb2_r = vh_whead_r = vh_bhead_r = vh_alpha_r = None

        # 3. Stage outputs
        if is_last:
            h_outs: tuple[Any, ...] = ()
            y_ref = args[pos]
            pos += 1
        else:
            h_outs = tuple(args[pos : pos + n_coh])
            pos += n_coh
            y_ref = None

        # 4. Disjoint per-cohort scratch buffers (1-pair attention scratch + rpa_buf)
        cohorts: list[_NoArRolloutCohort] = []
        for ci in range(n_coh):
            h_t = args[pos]
            pos += 1
            ln_t, ag_t, big_t, act_t, rpa_buf = args[pos : pos + 5]
            pos += 5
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
                    rpa_buf=rpa_buf,
                    q_mat=q_mat,
                    k_mat=k_mat,
                    v_mat=v_mat,
                    s_buf=s_buf,
                    pT_buf=pT_buf,
                    row_off=ci * m_c,
                )
            )
        if use_vh:
            vh_p_buf, vh_h0_buf = args[pos : pos + 2]
            pos += 2
        else:
            vh_p_buf = vh_h0_buf = None
        assert pos == len(args)

        def _eval_vh_cohort(c: _NoArRolloutCohort, out_row_off: int) -> None:
            """Fused Final-RMSNorm (zero transpose) + PMA-4 + SimBaV2 + rank4/hlgauss in VMEM."""
            _rmsnorm_fwd_cohort(
                c.h_t,
                gfin_t_r,
                None,
                c.ln_t,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=False,
                rpa_buf=c.rpa_buf,
                use_precomputed_rpa=True,
            )
            z_32xm = lax.dot_general(
                vh_seeds_r[...],
                c.ln_t[...],
                (((1,), (0,)), ((), ())),
                preferred_element_type=jnp.float32,
            ) * jnp.float32(inv_sqrt_w_py)
            r8 = lax.broadcasted_iota(jnp.int32, (8, 128), 0)
            c128 = lax.broadcasted_iota(jnp.int32, (8, 128), 1)
            m_sb0 = (
                ((r8 == 0) & (c128 < 39))
                | ((r8 == 1) & (c128 >= 39) & (c128 < 78))
                | ((r8 == 2) & (c128 >= 78) & (c128 < 117))
            )
            m_sb1 = (
                ((r8 == 3) & (c128 < 39))
                | ((r8 == 4) & (c128 >= 39) & (c128 < 78))
                | ((r8 == 5) & (c128 >= 78) & (c128 < 117))
            )
            vh_h0_buf[...] = jnp.zeros((n_r_coh, W), dtype=jnp.float32)
            for k in range(4):
                z_k = z_32xm[k * 8 : (k + 1) * 8, :]
                for p in range(n_pairs_sb):
                    z0 = z_k[:, (2 * p) * 128 : (2 * p + 1) * 128]
                    z1 = z_k[:, (2 * p + 1) * 128 : (2 * p + 2) * 128]
                    zm0 = jnp.where(m_sb0, z0, jnp.float32(-1.0e9))
                    ex0 = jnp.where(
                        m_sb0, jnp.exp(zm0 - jnp.max(zm0, axis=1, keepdims=True)), jnp.float32(0.0)
                    )
                    al0 = (
                        ex0 / jnp.maximum(jnp.sum(ex0, axis=1, keepdims=True), jnp.float32(1.0e-30))
                    ).astype(jnp.bfloat16)
                    zm1 = jnp.where(m_sb1, z1, jnp.float32(-1.0e9))
                    ex1 = jnp.where(
                        m_sb1, jnp.exp(zm1 - jnp.max(zm1, axis=1, keepdims=True)), jnp.float32(0.0)
                    )
                    al1 = (
                        ex1 / jnp.maximum(jnp.sum(ex1, axis=1, keepdims=True), jnp.float32(1.0e-30))
                    ).astype(jnp.bfloat16)
                    al_2sb = jnp.concatenate([al0, al1], axis=1)
                    enc_2sb = c.ln_t[:, p * 256 : (p + 1) * 256]
                    vh_p_buf[p * 8 : (p + 1) * 8, :] = lax.dot_general(
                        al_2sb,
                        enc_2sb,
                        (((1,), (1,)), ((), ())),
                        preferred_element_type=jnp.float32,
                    ).astype(jnp.bfloat16)
                vh_h0_buf[...] = vh_h0_buf[...] + lax.dot_general(
                    vh_p_buf[...],
                    vh_win_r[k, :, :],
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
            b_in_8 = vh_bin_r[...].astype(jnp.float32)
            for r0 in range(0, n_r_coh, 8):
                vh_p_buf[r0 : r0 + 8, :] = jax.nn.silu(vh_h0_buf[r0 : r0 + 8, :] + b_in_8).astype(
                    jnp.bfloat16
                )
            z_sb1 = lax.dot_general(
                vh_p_buf[...],
                vh_wsb1_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            a_sb1 = jax.nn.relu(z_sb1).astype(jnp.bfloat16)
            vh_h0_buf[...] = lax.dot_general(
                a_sb1,
                vh_wsb2_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            eps_f = jnp.float32(eps)
            a_8 = vh_alpha_r[...]
            oma_8 = jnp.float32(1.0) - a_8
            for r0 in range(0, n_r_coh, 8):
                x_sq = jnp.zeros((8, 1), dtype=jnp.float32)
                r_sq = jnp.zeros((8, 1), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    xc = vh_p_buf[r0 : r0 + 8, c0 : c0 + 128].astype(jnp.float32)
                    rc = vh_h0_buf[r0 : r0 + 8, c0 : c0 + 128]
                    x_sq = x_sq + jnp.sum(xc * xc, axis=1, keepdims=True)
                    r_sq = r_sq + jnp.sum(rc * rc, axis=1, keepdims=True)
                x_rs = lax.rsqrt(x_sq + eps_f)
                r_rs = lax.rsqrt(r_sq + eps_f)
                ys: list[jax.Array] = []
                y_sq = jnp.zeros((8, 1), dtype=jnp.float32)
                for c0 in range(0, W, 128):
                    xc = vh_p_buf[r0 : r0 + 8, c0 : c0 + 128].astype(jnp.float32)
                    rc = vh_h0_buf[r0 : r0 + 8, c0 : c0 + 128]
                    yt = oma_8 * (xc * x_rs) + a_8 * (rc * r_rs)
                    ys.append(yt)
                    y_sq = y_sq + jnp.sum(yt * yt, axis=1, keepdims=True)
                y_rs = lax.rsqrt(y_sq + eps_f)
                for idx_c, c0 in enumerate(range(0, W, 128)):
                    vh_p_buf[r0 : r0 + 8, c0 : c0 + 128] = (ys[idx_c] * y_rs).astype(jnp.bfloat16)
            out_f = lax.dot_general(
                vh_p_buf[...],
                vh_whead_r[...],
                (((1,), (1,)), ((), ())),
                preferred_element_type=jnp.float32,
            )
            b_h8 = vh_bhead_r[...]
            for r0 in range(0, n_r_coh, 8):
                y_ref[out_row_off + r0 : out_row_off + r0 + 8, :] = out_f[r0 : r0 + 8, :] + b_h8

        @pl.when(pl.program_id(0) == 0)
        def _init():
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, n_pairs_sb)

        dst_out_last = not is_last

        if not dual:
            c = cohorts[0]
            if stage_idx == 0:
                _transpose_entry_cohort(x_ref, c.h_t, W=W, sb_c=sb_c, row_off=0)
            for l_loc in range(stage_depth):
                h_src_a = c.h_in_t if l_loc == 0 else c.h_t
                _rmsnorm_fwd_cohort(
                    h_src_a,
                    gpa_t_r,
                    l_loc,
                    c.ln_t,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    rpa_buf=c.rpa_buf,
                    use_precomputed_rpa=(l_loc > 0),
                )
                _mxu_wqgkv(c, wqgkv_r, l_loc)
                for p in range(n_pairs):
                    _attn_qkv_prep_p(c, gqt_r, gkt_r, l_loc, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
                    _attn_qkt_p(c, n_pairs_sb=n_pairs_sb)
                    _attn_soft_p(c, bht_r, l_loc, p, n_pairs_sb=n_pairs_sb)
                    _attn_pv_p(c, n_pairs_sb=n_pairs_sb)
                    _attn_gate_p(c, p, W=W, n_pairs_sb=n_pairs_sb)
                _mxu_wo(c, wo_r, l_loc, compute_rpa=True)
                _rmsnorm_fwd_cohort(
                    c.h_t,
                    gpf_t_r,
                    l_loc,
                    c.ln_t,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    rpa_buf=c.rpa_buf,
                    use_precomputed_rpa=True,
                )
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                has_next = l_loc + 1 < stage_depth
                _mxu_wdn(
                    c,
                    wdn_r,
                    l_loc,
                    dst_out_last if not has_next else False,
                    compute_rpa=(has_next or is_last),
                )
            if use_vh:
                _eval_vh_cohort(c, 0)
            elif is_last:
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
                    rpa_buf=c.rpa_buf,
                    use_precomputed_rpa=True,
                )
            return

        # Phase-Shifted (`ATTN(A) || FFN(B)`) Base-Pointer-Disjoint Ping-Pong Schedule
        ca, cb = cohorts[0], cohorts[1]

        def _phase_ffn_attn(
            c_ffn: _NoArRolloutCohort,
            c_attn: _NoArRolloutCohort,
            l_ffn: int,
            l_attn: int,
            *,
            advance_ffn_next: bool,
        ) -> None:
            dst_out = dst_out_last if (l_ffn == stage_depth - 1) else False
            _rmsnorm_fwd_cohort(
                c_ffn.h_t,
                gpf_t_r,
                l_ffn,
                c_ffn.ln_t,
                W=W,
                sb_c=sb_c,
                eps=eps,
                rpa_buf=c_ffn.rpa_buf,
                use_precomputed_rpa=True,
            )
            _mxu_wgu(c_ffn, wgu_r, l_ffn)
            _attn_qkv_prep_p(c_attn, gqt_r, gkt_r, l_attn, 0, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
            _attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)

            _swiglu_cohort(c_ffn.big_t, c_ffn.act_t, F=F, sb_c=sb_c)
            _mxu_wdn(c_ffn, wdn_r, l_ffn, dst_out, compute_rpa=(advance_ffn_next or is_last))
            _attn_soft_p(c_attn, bht_r, l_attn, 0, n_pairs_sb=n_pairs_sb)
            _attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)

            _attn_gate_p(c_attn, 0, W=W, n_pairs_sb=n_pairs_sb)
            if advance_ffn_next:
                _rmsnorm_fwd_cohort(
                    c_ffn.h_t,
                    gpa_t_r,
                    l_ffn + 1,
                    c_ffn.ln_t,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    rpa_buf=c_ffn.rpa_buf,
                    use_precomputed_rpa=True,
                )
                _mxu_wqgkv(c_ffn, wqgkv_r, l_ffn + 1)

            for p in range(1, n_pairs):
                _attn_qkv_prep_p(
                    c_attn, gqt_r, gkt_r, l_attn, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
                _attn_soft_p(c_attn, bht_r, l_attn, p, n_pairs_sb=n_pairs_sb)
                _attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)
                _attn_gate_p(c_attn, p, W=W, n_pairs_sb=n_pairs_sb)
            _mxu_wo(c_attn, wo_r, l_attn, compute_rpa=True)

        # Prologue: establish half-layer phase shift (`ca` finishes L0 ATTN; `cb` preps L0 wqgkv)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, ca.h_t, W=W, sb_c=sb_c, row_off=ca.row_off)
        _rmsnorm_fwd_cohort(
            ca.h_in_t,
            gpa_t_r,
            0,
            ca.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
            rpa_buf=ca.rpa_buf,
            use_precomputed_rpa=False,
        )
        _mxu_wqgkv(ca, wqgkv_r, 0)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, cb.h_t, W=W, sb_c=sb_c, row_off=cb.row_off)
        _rmsnorm_fwd_cohort(
            cb.h_in_t,
            gpa_t_r,
            0,
            cb.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
            rpa_buf=cb.rpa_buf,
            use_precomputed_rpa=False,
        )
        _mxu_wqgkv(cb, wqgkv_r, 0)
        for p in range(n_pairs):
            _attn_qkv_prep_p(ca, gqt_r, gkt_r, 0, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
            _attn_qkt_p(ca, n_pairs_sb=n_pairs_sb)
            _attn_soft_p(ca, bht_r, 0, p, n_pairs_sb=n_pairs_sb)
            _attn_pv_p(ca, n_pairs_sb=n_pairs_sb)
            _attn_gate_p(ca, p, W=W, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0, compute_rpa=True)

        # Steady-state phase-shifted loop across all layers in stage
        for l_loc in range(stage_depth):
            has_next = l_loc + 1 < stage_depth
            _phase_ffn_attn(ca, cb, l_loc, l_loc, advance_ffn_next=has_next)
            if has_next:
                _phase_ffn_attn(cb, ca, l_loc, l_loc + 1, advance_ffn_next=True)

        # Epilogue: `cb` final FFN || `ca` final_norm, then `cb` final_norm
        last_l = stage_depth - 1
        _rmsnorm_fwd_cohort(
            cb.h_t,
            gpf_t_r,
            last_l,
            cb.ln_t,
            W=W,
            sb_c=sb_c,
            eps=eps,
            rpa_buf=cb.rpa_buf,
            use_precomputed_rpa=True,
        )
        _mxu_wgu(cb, wgu_r, last_l)
        if use_vh:
            _eval_vh_cohort(ca, 0)
        elif is_last:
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
                rpa_buf=ca.rpa_buf,
                use_precomputed_rpa=True,
            )
        _swiglu_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, last_l, dst_out_last, compute_rpa=is_last)
        if use_vh:
            _eval_vh_cohort(cb, n_r_coh)
        elif is_last:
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
                rpa_buf=cb.rpa_buf,
                use_precomputed_rpa=True,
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
    if use_vh:
        assert vh_w is not None
        in_specs.extend(
            [
                pl.BlockSpec((32, W), lambda i: (0, 0)),
                pl.BlockSpec((4, W, W), lambda i: (0, 0, 0)),
                pl.BlockSpec((8, W), lambda i: (0, 0)),
                pl.BlockSpec((W, W), lambda i: (0, 0)),
                pl.BlockSpec((W, W), lambda i: (0, 0)),
                pl.BlockSpec((128, W), lambda i: (0, 0)),
                pl.BlockSpec((8, 128), lambda i: (0, 0)),
                pl.BlockSpec((8, 128), lambda i: (0, 0)),
            ]
        )
        call_args.extend(
            [
                vh_w.seeds_32,
                vh_w.w_in_4,
                vh_w.b_in_8,
                vh_w.w_sb1,
                vh_w.w_sb2,
                vh_w.w_head_128,
                vh_w.b_head_8,
                vh_w.alpha_8,
            ]
        )

    if use_vh:
        out_rows_vh = n_coh * n_r_coh
        out_shape: Any = jax.ShapeDtypeStruct((n_tiles, out_rows_vh, 128), jnp.float32)
        out_specs: Any = pl.BlockSpec((None, out_rows_vh, 128), lambda i: (i, 0, 0))
    elif is_last:
        out_shape = jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16)
        out_specs = pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0))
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
                pltpu.VMEM((2, 8, m_c), jnp.float32),  # rpa_buf / online-softmax aux
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # q_mat (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # k_mat (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # v_mat (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # s_buf (1-pair)
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # pT_buf (1-pair)
            ]
        )
    if use_vh:
        scratch_list.extend(
            [
                pltpu.VMEM((n_r_coh, W), jnp.bfloat16),  # vh_p_buf
                pltpu.VMEM((n_r_coh, W), jnp.float32),  # vh_h0_buf
            ]
        )

    k_suf = "_vh" if use_vh else ""
    k_name = (
        f"hydra_rollout_noar_d{depth}_1x{depth}{k_suf}"
        if stage_depth == depth
        else f"hydra_rollout_noar_d{depth}_s{stage_idx}_2l{k_suf}"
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
    fwd_dual1024: bool | None = None,
):
    """Build dedicated `D in (4, 6), enable_attn_res=False` Dual-1024/Dual-512 vertical rollout op."""
    _, mask_128_np, e128_oh_np, _ = _build_packed_128_tables(edge_type_39)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    def _run_with_stacked_sb(
        sw: StackedMiniNoArRolloutWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` zero-AttnRes vertical rollout."""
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
        # Fuse all D layers into one 1xD VMEM-resident kernel for W=256 (<= 35.7 MiB << 92 MiB)
        stage_depth = cfg.depth if (W == 256 and F <= 1024) else 2
        n_stages = cfg.depth // stage_depth

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        use_dual1024 = (
            _use_fwd_dual1024(fwd_dual1024)
            and W == 256
            and F <= 1024
            and n_sb_orig >= 16
            and (n_sb_orig % 16 == 0)
        )
        if use_dual1024:
            dual = True
            sb_c = 8
            sb_per_tile = 16
            pad_sb = 0
            n_sb_pad = n_sb_orig
        elif n_sb_orig >= 8:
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

    def _run_with_stacked_sb_vh(
        sw: StackedMiniNoArRolloutWeights,
        vh_w: StackedMiniValueHeadWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN)
        orig_B: int,
    ) -> tuple[jax.Array, jax.Array]:
        """Fused backbone + ValueHead epilogue (`0` `enc_sb` HBM write/read, `-12..15 ms/gen`)."""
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
        assert F % 128 == 0 and H % 2 == 0 and W == H * 64
        eps = cfg.rms_eps
        stage_depth = cfg.depth if (W == 256 and F <= 1024) else 2
        n_stages = cfg.depth // stage_depth

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        use_dual1024 = (
            _use_fwd_dual1024(fwd_dual1024)
            and W == 256
            and F <= 1024
            and n_sb_orig >= 16
            and (n_sb_orig % 16 == 0)
        )
        if use_dual1024:
            dual = True
            sb_c = 8
            sb_per_tile = 16
            pad_sb = 0
            n_sb_pad = n_sb_orig
        elif n_sb_orig >= 8:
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
        y_vh_tiled: jax.Array | None = None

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
                vh_w=(vh_w if is_last else None),
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            if is_last:
                y_vh_tiled = out
            else:
                cur_h = out

        assert y_vh_tiled is not None
        # Each 8-row block holds 6 real games (2 SBs x 3 games) + 2 zero pad rows.
        n_pairs_tot = n_sb_pad // 2
        y_6 = y_vh_tiled.reshape(n_pairs_tot, 8, 128)[:, 0:6, :].reshape(n_pairs_tot * 6, 128)
        y_live = y_6[:orig_B, :]
        rank4 = y_live[:, 0:16].reshape(orig_B, 4, 4)
        hlgauss = y_live[:, 16:37]
        return rank4, hlgauss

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
    _mini_op.pack_value_head_weights = pack_mini_value_head_weights  # type: ignore[attr-defined]
    _mini_op.run_prestacked = _run_with_stacked  # type: ignore[attr-defined]
    _mini_op.run_prestacked_sb = _run_with_stacked_sb  # type: ignore[attr-defined]
    _mini_op.run_prestacked_sb_with_value_head = _run_with_stacked_sb_vh  # type: ignore[attr-defined]
    return _mini_op


_CACHED_MINI_ROLLOUT_OPS: dict[tuple[bytes, bool, bool | None, bool], Any] = {}


def _get_cached_mini_rollout_op(
    edge_type_39: np.ndarray | None,
    *,
    interpret: bool,
    lp_scheduler: bool | None,
    fwd_dual1024: bool | None = None,
):
    et = (
        build_edge_type_39x39()
        if edge_type_39 is None
        else np.asarray(edge_type_39, dtype=np.int32)
    )
    use_d1024 = _use_fwd_dual1024(fwd_dual1024)
    key = (et.tobytes(), bool(interpret), lp_scheduler, use_d1024)
    cached = _CACHED_MINI_ROLLOUT_OPS.get(key)
    if cached is None:
        cached = make_rollout_mini_noar_op(
            et, interpret=interpret, lp_scheduler=lp_scheduler, fwd_dual1024=use_d1024
        )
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
    fwd_dual1024: bool | None = None,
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
        et, interpret=interpret, lp_scheduler=lp_scheduler, fwd_dual1024=fwd_dual1024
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
    fwd_dual1024: bool | None = None,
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
        et, interpret=interpret, lp_scheduler=lp_scheduler, fwd_dual1024=fwd_dual1024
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
    fwd_dual1024: bool | None = None,
) -> jax.Array:
    """Drop-in `D in (4, 6), AR=OFF` rollout entrypoint accepting a flat model `params` dict."""
    if op is not None:
        return op(params, cfg, res_0, None)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_mini_rollout_op(
        et, interpret=interpret, lp_scheduler=lp_scheduler, fwd_dual1024=fwd_dual1024
    )(params, cfg, res_0, None)


__all__ = [
    "StackedMiniNoArRolloutWeights",
    "StackedMiniValueHeadWeights",
    "estimate_mini_rollout_vmem_mib",
    "make_rollout_mini_noar_op",
    "pack_mini_rollout_weights",
    "pack_mini_value_head_weights",
    "rollout_mini_noar",
    "rollout_mini_noar_prestacked",
    "rollout_mini_noar_prestacked_sb",
]
