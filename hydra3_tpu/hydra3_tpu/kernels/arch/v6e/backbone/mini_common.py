"""TPU v6e backbone Pallas kernels: mini_common."""

from __future__ import annotations

import os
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


def _env_stage_depth(name: str, default: int, allowed: tuple[int, ...] = (2, 3, 6)) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    val = int(raw.strip())
    if val not in allowed:
        raise ValueError(f"Invalid {name}={val}; expected one of {allowed}")
    return val


def _resolve_dual512_bwd_plan(
    dual512_bwd: bool | None,
    fwd_stage_depth: int | None,
    bwd_stage_depth: int | None,
) -> tuple[bool, int, int]:
    """Resolve `(use_dual512_bwd, fwd_stage_depth, bwd_stage_depth)` from kwargs or env vars."""
    use_dual = (
        _env_bool("HYDRA3_MINI_NOAR_DUAL512_BWD", True)
        if dual512_bwd is None
        else bool(dual512_bwd)
    )
    if not use_dual:
        return False, 2, 2
    fwd_sd = (
        _env_stage_depth("HYDRA3_MINI_NOAR_FWD_STAGE_DEPTH", 6)
        if fwd_stage_depth is None
        else int(fwd_stage_depth)
    )
    bwd_sd = (
        _env_stage_depth("HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH", 3)
        if bwd_stage_depth is None
        else int(bwd_stage_depth)
    )
    if fwd_sd not in (2, 3, 6) or bwd_sd not in (2, 3, 6):
        raise ValueError(
            f"Expected fwd_stage_depth and bwd_stage_depth in (2, 3, 6), got {(fwd_sd, bwd_sd)}"
        )
    if fwd_sd != 6 and bwd_sd != fwd_sd:
        raise ValueError(
            f"When fwd_stage_depth={fwd_sd} != 6, bwd_stage_depth must equal fwd_stage_depth "
            f"(got bwd_stage_depth={bwd_sd}; use fwd_stage_depth=6 to pair freely with bwd in (2,3,6))"
        )
    return True, fwd_sd, bwd_sd


def _supports_dual512_bwd_shape(depth: int, W: int, F: int, H: int, dual: bool) -> bool:
    """Return True iff `(depth, W, F, H, dual)` uses the fused Dual-512/1024 path."""
    return bool(
        dual
        and depth == 6
        and ((W == 256 and F == 512 and H == 4) or (W == 384 and F == 1024 and H == 6))
    )


def _effective_dual512_stage_depths(
    W: int, F: int, H: int, fwd_sd_cfg: int, bwd_sd_cfg: int
) -> tuple[int, int]:
    """Resolve effective `(fwd_sd, bwd_sd)` enforcing `fast12m` (`W=384`) VMEM caps."""
    if W == 384 and F == 1024 and H == 6:
        return (2 if fwd_sd_cfg == 2 else 6), 2
    return fwd_sd_cfg, bwd_sd_cfg


def _use_fwd_dual1024(fwd_dual1024: bool | None) -> bool:
    return _env_bool("HYDRA3_FWD_DUAL1024", True) if fwd_dual1024 is None else bool(fwd_dual1024)


def estimate_mini_noar_vmem_mib(
    *,
    W: int = 256,
    F: int = 512,
    H: int = 4,
    stage_depth: int = 3,
    is_last: bool = True,
    is_s0: bool = False,
    is_bwd: bool = True,
    sb_c: int = 4,
    dual: bool = True,
    one_pair_fwd: bool = True,
    lockstep_1loop_fwd: bool | None = None,
) -> dict[str, float]:
    """Exact byte-accurate explicit VMEM budget (MiB) for Dual-1024/Dual-512 no-AR FWD or BWD.

    Counts:
    - `weights_mib`: 1x grid-invariant layer weights (+ `gfin_t` if `is_last`).
    - `dw_acc_mib`: 1x shared FP32 `dW` accumulators (BWD only).
    - `scratch_mib`: 1x base-pointer-disjoint workspace scratch across `n_coh` cohorts.
    - `io_2x_mib`: 2x Mosaic double-buffered streaming activation/gradient/LSE BlockSpecs.
    - `total_mib`: exact sum (`<= 75 MiB` safe margin inside `92 MiB` scoped VMEM on TPU v6e-1).

    Verified `5m_clean` (`W=256, F=512, H=4, D=6, n_coh=2`) & `fast12m` (`W=384, F=1024, H=6`) budgets:
    - `5m_clean 1x6L` Dual-1024 FWD (`sb_c=8, 1-pair`):                      `56.19 MiB`
    - `5m_clean 1x6L` Dual-512  FWD (`sb_c=4, 1-pair`):                      `33.75 MiB`
    - `5m_clean 2x3L` Dual-512  FWD (`sb_c=4, 1-pair`, S1 peak):             `20.94 MiB`
    - `5m_clean 2x3L` Dual-512  BWD (`stage_depth=3, S1 peak / S0`):         `43.38 / 42.19 MiB`
    - `5m_clean 1x6L` Dual-512  BWD (`stage_depth=6, is_last=True`):         `68.69 MiB`
    - `5m_clean 3x2L` Dual-512  BWD (`stage_depth=2, S2 peak`):              `34.94 MiB`
    - `fast12m  1x6L` Dual-512  FWD (`sb_c=4, lockstep all-3-pair + h_cur`): `66.72 MiB`
    """
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_coh = 2 if dual else 1
    n_pairs = H // 2
    n_pairs_sb = sb_c // 2
    n_slots_qk = n_pairs * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    big_w = max(2 * F, 4 * W)
    mib = float(1024 * 1024)

    if not is_bwd:
        # Weights: wqgkv[4W,W], wo[W,W], wgu[2F,W], wdn[W,F], 4*gamma[W,128] bf16 + bht[H,128,128] f32
        w_per_l = (4 * W * W + W * W + 2 * F * W + W * F + 4 * W * 128) * 2 + H * 128 * 128 * 4
        w_bytes = stage_depth * w_per_l + (W * 128 * 2 if is_last else 0)
        dw_bytes = 0
        # Per-cohort scratch: ln_t, ag_t, big_t, act_t, [h_cur], [rpa_buf], q/k/v/pT bf16, s_buf f32
        use_lockstep = (
            (is_s0 and is_last and W == 384 and F == 1024 and H == 6 and sb_c == 4 and dual)
            if lockstep_1loop_fwd is None
            else bool(lockstep_1loop_fwd)
        )
        if use_lockstep:
            attn_slots = n_slots_qk
            rpa_bytes = 2 * 8 * m_c * 4
            h_cur_bytes = W * m_c * 2
        else:
            attn_slots = n_pairs_sb if one_pair_fwd else n_slots_qk
            rpa_bytes = (2 * 8 * m_c * 4) if one_pair_fwd else 0
            h_cur_bytes = 0
        scr_per_coh = (
            (2 * W * m_c + big_w * m_c + F * m_c) * 2
            + h_cur_bytes
            + rpa_bytes
            + attn_slots * 256 * 256 * (4 * 2 + 4)
        )
        scr_bytes = n_coh * scr_per_coh
        # Streaming I/O (1x raw, multiplied by 2 for Mosaic double-buffering)
        io_in = (m_tile * W * 2) if is_s0 else (n_coh * W * m_c * 2)
        n_h_out = (2 * stage_depth + 1) if is_s0 else (2 * stage_depth)
        io_out = (
            n_coh * n_h_out * W * m_c * 2
            + n_coh * stage_depth * sb_c * H_pad * 128 * 4
            + (m_tile * W * 2 if is_last else 0)
        )
        io_2x_bytes = 2 * (io_in + io_out)
    else:
        # Weights: wqgkv, wqgkv_t, wo_t, wgu, wgu_t, wdn_t, 4*gamma bf16 + bht f32
        w_per_l = (8 * W * W + W * W + 4 * F * W + F * W + 4 * W * 128) * 2 + H * 128 * 128 * 4
        w_bytes = stage_depth * w_per_l + (W * 128 * 2 if is_last else 0)
        # Shared FP32 dW accumulators
        dw_per_l = (4 * W * W + W * W + 2 * F * W + W * F + 4 * W * 128 + H * 128 * 128) * 4
        dw_bytes = stage_depth * dw_per_l + (W * 128 * 4 if is_last else 0)
        # Per-cohort workspace scratch:
        # dh_t_acc(f32), rstd_buf(2,8,m_c f32), ln_t(bf16), dy_t(bf16), dln_t(f32),
        # big_a/big_b(bf16), act_t/dact_t(bf16), q/k(n_slots_qk bf16), v/do/pT(n_pairs_sb bf16),
        # s/dv(n_pairs_sb f32), r_buf(n_slots_qk,64,128 f32), D_buf(n_pairs_sb,32,128 f32)
        scr_per_coh = (
            (2 * W * m_c + 2 * 8 * m_c) * 4
            + (2 * W * m_c + 2 * big_w * m_c + 2 * F * m_c) * 2
            + n_slots_qk * (2 * 256 * 256 * 2 + 64 * 128 * 4)
            + n_pairs_sb * (3 * 256 * 256 * 2 + 2 * 256 * 256 * 4 + 32 * 128 * 4)
        )
        scr_bytes = n_coh * scr_per_coh
        # Streaming I/O (1x raw, multiplied by 2 for Mosaic double-buffering)
        n_h_in = (2 * stage_depth + 1) if is_last else (2 * stage_depth)
        io_in = (
            n_coh * n_h_in * W * m_c * 2
            + n_coh * stage_depth * sb_c * H_pad * 128 * 4
            + (m_tile * W * 2 if is_last else n_coh * W * m_c * 2)
        )
        io_out = (m_tile * W * 2) if is_s0 else (n_coh * W * m_c * 2)
        io_2x_bytes = 2 * (io_in + io_out)

    total = w_bytes + dw_bytes + scr_bytes + io_2x_bytes
    return {
        "weights_mib": w_bytes / mib,
        "dw_acc_mib": dw_bytes / mib,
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


def _fold_b_grad_f32(g_bht: jax.Array, e128_oh_f32: jax.Array) -> jax.Array:
    """Fold natural-log `dssum [D, H, 128_k, 128_q]` -> `d_b_graph [D, H, E]` f32."""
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
def _expand_b_T_f32(bg: jax.Array, e128_oh_f32: jax.Array, mask_128_f32: jax.Array) -> jax.Array:
    """Expand `bg [D, H, E]` -> `bht [D, H, 128_key, 128_query]` f32 (`* LOG2E + mask`)."""
    L, H, n_edges = bg.shape[0], bg.shape[1], int(bg.shape[-1])
    b_128 = (
        lax.dot_general(
            bg.reshape(L * H, n_edges).astype(jnp.float32),
            e128_oh_f32,
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).reshape(L, H, 128, 128)
        * jnp.float32(_LOG2E)
        + mask_128_f32[None, None, :, :]
    )
    return jnp.swapaxes(b_128, 2, 3)


def _expand_b_T_f32_fwd(bg: jax.Array, e128_oh_f32: jax.Array, mask_128_f32: jax.Array):
    return _expand_b_T_f32(bg, e128_oh_f32, mask_128_f32), (
        e128_oh_f32,
        jnp.empty((0,), dtype=bg.dtype),
    )


def _expand_b_T_f32_bwd(res, g_bht: jax.Array):
    e128_oh_f32, dt_bg = res
    g_bg = _fold_b_grad_f32(g_bht, e128_oh_f32).astype(dt_bg.dtype)
    return (g_bg, None, None)


_expand_b_T_f32.defvjp(_expand_b_T_f32_fwd, _expand_b_T_f32_bwd)


class StackedMiniNoArBackboneWeights(NamedTuple):
    """Pre-stacked + pre-laid-out `D in (4, 6)` zero-AttnRes backbone weights (14 FP32 leaves).

    Carries ZERO `qar_t_all`/`qar_mat_all` leaves so `jax.grad`, `trainer.py` accumulation, and
    `unpack_mini_backbone_train_grads` never touch `"attnres.q.*"` keys.
    """

    wqgkv_all: jax.Array  # [D, 4W, W] (Fwd + Bwd remat; grad lives in wqgkv_t_all)
    wqgkv_t_all: jax.Array  # [D, W, 4W] (Bwd dln_a_t; carries full dW_qgkv^T grad)
    wo_all: jax.Array  # [D, W, W] (Fwd; carries full dW_o grad)
    wo_t_all: jax.Array  # [D, W, W] (Bwd dog_t; zero grad)
    wgu_all: jax.Array  # [D, 2F, W] (Fwd + Bwd remat; grad lives in wgu_t_all)
    wgu_t_all: jax.Array  # [D, W, 2F] (Bwd dln_f_t; carries full dW_gu^T grad)
    wdn_all: jax.Array  # [D, W, F] (Fwd; carries full dW_dn grad)
    wdn_t_all: jax.Array  # [D, F, W] (Bwd dact_t; zero grad)
    gpa_t_all: jax.Array  # [D, W, 128]
    gqt_all: jax.Array  # [D, W, 128]
    gkt_all: jax.Array  # [D, W, 128]
    gpf_t_all: jax.Array  # [D, W, 128]
    gfin_t: jax.Array  # [W, 128]
    bht_all: jax.Array  # [D, H, 128_key, 128_query]


def _infer_noar_depth(blocks_weights: dict[str, jax.Array], cfg: V72ModelConfig | None) -> int:
    if cfg is not None:
        assert not cfg.enable_attn_res, "backbone_mini_noar requires enable_attn_res=False"
        depth = int(cfg.depth)
    else:
        assert "attnres.q.0" not in blocks_weights, (
            "backbone_mini_noar requires enable_attn_res=False (found attnres.q.0)"
        )
        depth = 0
        while f"layers.{depth}.w_qgkv" in blocks_weights:
            depth += 1
    assert depth in (4, 6), f"Expected depth in (4, 6) for mini no-AR backbone, got depth={depth}"
    return depth


def pack_mini_backbone_train_weights(
    blocks_weights: dict[str, jax.Array],
    edge_type_39: np.ndarray | None = None,
    *,
    cfg: V72ModelConfig | None = None,
) -> StackedMiniNoArBackboneWeights:
    """Stack AND pre-transpose/broadcast/expand flat `D in (4, 6)` zero-AttnRes backbone params."""
    D = _infer_noar_depth(blocks_weights, cfg)

    def _stk(prefix: str) -> jax.Array:
        return jnp.stack([blocks_weights[f"layers.{l}.{prefix}"] for l in range(D)], axis=0)

    def _b128(x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(x[..., None], (*x.shape, 128))

    wq = _stk("w_qgkv")
    wo = _stk("w_o")
    wg = _stk("w_gate_up")
    wd = _stk("w_down")
    gfin = blocks_weights["final_norm.gamma"]
    bg = _stk("b_graph")
    n_edges = int(bg.shape[-1])
    mask_128_np, e128_oh_np = _get_edge_tables_np(edge_type_39, n_edges=n_edges)
    mask_128_f32 = jnp.asarray(mask_128_np, dtype=jnp.float32)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    return StackedMiniNoArBackboneWeights(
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
        gfin_t=_b128(gfin),
        bht_all=_expand_b_T_f32(bg, e128_oh_f32, mask_128_f32),
    )


def unpack_mini_backbone_train_grads(
    dw_stacked: StackedMiniNoArBackboneWeights,
    edge_type_39: np.ndarray | None = None,
    *,
    n_edges: int = 16,
) -> dict[str, jax.Array]:
    """Unstack + transpose/reduce/fold `StackedMiniNoArBackboneWeights` grads (zero AttnRes keys)."""
    D = int(dw_stacked.wqgkv_all.shape[0])
    assert D in (4, 6), f"Expected depth in (4, 6) in dw_stacked, got depth={D}"
    _, e128_oh_np = _get_edge_tables_np(edge_type_39, n_edges=n_edges)
    e128_oh_f32 = jnp.asarray(e128_oh_np, dtype=jnp.float32)

    dbg = _fold_b_grad_f32(dw_stacked.bht_all, e128_oh_f32)

    out: dict[str, jax.Array] = {}
    for l in range(D):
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

    out["final_norm.gamma"] = jnp.sum(dw_stacked.gfin_t, axis=-1)
    return out


def _sum8(v64: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 3-deep tree sum `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return ((v64[0:8] + v64[8:16]) + (v64[16:24] + v64[24:32])) + (
        (v64[32:40] + v64[40:48]) + (v64[48:56] + v64[56:64])
    )


def _max8(v64: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 3-deep tree max `(64, 128) -> (8, 128)` with zero 3D reshapes."""
    return jnp.maximum(
        jnp.maximum(jnp.maximum(v64[0:8], v64[8:16]), jnp.maximum(v64[16:24], v64[24:32])),
        jnp.maximum(jnp.maximum(v64[32:40], v64[40:48]), jnp.maximum(v64[48:56], v64[56:64])),
    )


def _h_slot_ref_and_s0(slot_ref: Any, sb: int) -> tuple[Any, int]:
    """Resolve `(ref, s0)` for a single `[W, 512]` ref or Dual-1024 split-half `([W, 512], [W, 512])`."""
    if isinstance(slot_ref, tuple):
        return (slot_ref[0], sb * 128) if sb < 4 else (slot_ref[1], (sb - 4) * 128)
    return slot_ref, sb * 128


def _lse_ref_and_sb(lse_ref: Any, sb_idx: int) -> tuple[Any, int]:
    """Resolve `(ref, sb_local)` for a single LSE ref or Dual-1024 split-half `(lse_lo, lse_hi)`."""
    if isinstance(lse_ref, tuple):
        return (lse_ref[0], sb_idx) if sb_idx < 4 else (lse_ref[1], sb_idx - 4)
    return lse_ref, sb_idx


def _sum8_32(v32: jax.Array) -> jax.Array:
    """Pure 8-sublane VPU balanced 2-deep tree sum `(32, 128) -> (8, 128)` with zero 3D reshapes."""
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


def _transpose_entry_cohort(x_ref, dst_h0_t, *, W: int, sb_c: int, row_off: int) -> None:
    """Transpose `[m_c, W]` slice of `x_ref` directly into `dst_h0_t` (single or Dual-1024 split)."""
    for sb in range(sb_c):
        s_abs = sb * 128
        r_src = row_off + s_abs
        dst_r, s_dst = _h_slot_ref_and_s0(dst_h0_t, sb)
        for c0 in range(0, W, 128):
            dst_r[c0 : c0 + 128, s_dst : s_dst + 128] = jnp.swapaxes(
                x_ref[r_src : r_src + 128, c0 : c0 + 128], 0, 1
            )


class _NoArFwdCohort(NamedTuple):
    """Compile-time handle grouping one FWD cohort's base-pointer-disjoint VMEM buffers."""

    h_in: Any  # h0_out on S0 (after entry transpose); stage input ref on S > 0
    h_outs: tuple[Any, ...]  # stage layer outputs (single or Dual-1024 split-half tuples)
    lse_out: Any  # out [stage_depth, sb_c, H_pad, 128] f32 (or split-half tuple)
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
    rpa_buf: Any = None  # VMEM [2, 8, m_c] f32 (shared: fused rpa[0] / online-softmax (m0, l0))


class _NoArBwdCohort(NamedTuple):
    """Compile-time handle grouping one Dual-512 BWD cohort's base-pointer-disjoint VMEM buffers."""

    h_acts: tuple[Any, ...]  # (h[0]..h[2*stage_depth - 1], [h_fin if is_last]) [W, m_c] bf16
    lse_r: Any  # VMEM [stage_depth, sb_c, H_pad, 128] f32
    dh_in: Any  # VMEM [W, m_c] bf16 when not is_last, else None
    dh_out: Any  # VMEM [W, m_c] bf16 when not is_s0, else None
    row_off: int  # 0 for Cohort A, m_c for Cohort B (shared denc_r / dh0_out [m_tile, W])
    dh_t_acc: Any  # VMEM [W, m_c] f32
    rstd_buf: Any  # VMEM [2, 8, m_c] f32
    ln_t: Any  # VMEM [W, m_c] bf16
    dy_t: Any  # VMEM [W, m_c] bf16
    dln_t: Any  # VMEM [W, m_c] f32
    big_a: Any  # VMEM [big_w, m_c] bf16
    big_b: Any  # VMEM [big_w, m_c] bf16
    act_t: Any  # VMEM [F, m_c] bf16 (reused as ag_t[0:W, :] in ATTN)
    dact_t: Any  # VMEM [F, m_c] bf16 (reused as dog_t[0:W, :] in ATTN)
    q_mat: Any  # VMEM [n_slots_qk, 256, 256] bf16 (all n_pairs)
    k_mat: Any  # VMEM [n_slots_qk, 256, 256] bf16 (all n_pairs)
    v_mat: Any  # VMEM [n_pairs_sb, 256, 256] bf16 (1-slot)
    do_mat: Any  # VMEM [n_pairs_sb, 256, 256] bf16 (1-slot)
    s_buf: Any  # VMEM [n_pairs_sb, 256, 256] f32 (1-slot)
    dv_buf: Any  # VMEM [n_pairs_sb, 256, 256] f32 (1-slot)
    pT_buf: Any  # VMEM [n_pairs_sb, 256, 256] bf16 (1-slot)
    r_buf: Any  # VMEM [n_slots_qk, 64, 128] f32 (all n_pairs)
    D_buf: Any  # VMEM [n_pairs_sb, 32, 128] f32 (1-slot)
    h_blk: Any = None  # optional [2*stage_depth, W, m_c] bf16 ref for dynamic l_loc indexing


def _pack_games_3_typed(x_b39w: jax.Array, align_sb: int) -> tuple[jax.Array, int, int]:
    """Pack `[B, 39, W]` -> `[n_sb, 128, W]` with typed zero padding."""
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
    """Return `(dual, sb_c, sb_per_tile, pad_sb, n_sb_pad)` for input `(n_sb_orig, W)`."""
    if not _allow_dual_512(W):
        return False, 2, 2, 0, n_sb_orig
    if n_sb_orig >= 8:
        pad_sb = (8 - (n_sb_orig % 8)) % 8
        return True, 4, 8, pad_sb, n_sb_orig + pad_sb
    sb_c = 4 if n_sb_orig == 4 else 2
    return False, sb_c, sb_c, 0, n_sb_orig
