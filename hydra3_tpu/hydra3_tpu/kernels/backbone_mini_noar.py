"""Dedicated `depth in (4, 6), enable_attn_res=False` Vertical Pallas VMEM Training Backbone.

Physically separated from `backbone_vert_train.py` (`D=6, enable_attn_res=True`) so legacy `14m`/`21m`
kernels remain 100% untouched while Mini / `fast*` (`enable_attn_res=False`) models get a dedicated,
zero-AttnRes vertical Pallas VMEM training kernel:
- Supports `cfg.depth in (4, 6)` and any even head count `H` with `head_dim == 64`
  (`W = H * 64`, `W % 128 == 0`, `F % 128 == 0`, `F >= W`), including full 2-slot VPU || MXU
  pipelined Attention BWD for `H=4` (`n_pairs == 2`), `H=6` (`n_pairs == 3`), and `H=8`
  (`n_pairs == 4`).
- Plain pre-norm residual math (100% gradient parity with XLA `model.py` when `enable_attn_res=False`):
  `h = h + attn(rmsnorm(h, g_pa))`, `h = h + ffn(rmsnorm(h, g_pf))`, and on the last stage
  `out = rmsnorm(h, final_norm.gamma)`.
- Zero AttnRes overhead: no `qar_t_all`/`qar_mat_all` weight leaves or gradient accumulators,
  no `r0/r4/r8` history stack, no `xin_t`/`logits_cache`/`rstd_cache` scratch, and only ONE
  streaming gradient tensor (`dh`) passed between adjacent backward stages.
- For `5m_clean` (`D=6, W=256, F=512, H=4`, `n_sb >= 8`):
  - Default fast path (`HYDRA3_MINI_NOAR_DUAL512_BWD=1`, `HYDRA3_FWD_DUAL1024=1`):
    * `1x6L` Phase-Shifted (`ATTN(A) || FFN(B)`) FWD with 1-pair attention scratch, 2-half
      `(64, 128)` online softmax + hoisted `bht_r` + direct LSE write (zero `lse_list`), fused
      `_mxu_wo`/`_mxu_wdn` residual-add + next-RMSNorm Pass-1, and `(32, 128)` SwiGLU/gate:
      - Dual-1024 (`sb_c=8, m_c=1024, m_tile=2048 = 16` SBs, `56.19 MiB` explicit VMEM `<= 60 MiB`)
        when `HYDRA3_FWD_DUAL1024=1` and `n_sb >= 16` and `n_sb % 16 == 0` (`B=2048 -> 688` SBs),
        writing split-half `[n_tiles_fwd, 2, 12, W, 512]` / `[n_tiles_fwd, 2, W, 512]` /
        `[n_tiles_fwd, 2, 6, 4, H_pad, 128]` that zero-copy reshape directly into `2x3L` BWD.
      - Improved Dual-512 (`sb_c=4, m_c=512, m_tile=1024 = 8` SBs, `33.75 MiB` explicit VMEM) for
        `n_sb % 16 != 0` or `HYDRA3_FWD_DUAL1024=0`.
    * `2x3L` Dual-512 ping-pong BWD (`43.38 MiB` peak explicit VMEM on S1, `42.19 MiB` on S0):
      base-pointer-disjoint Cohort A (`512A`) || Cohort B (`512B`) VPU || MXU interleaving across
      FFN BWD, 2-pair Attention BWD, and 4/5 cross-layer bridges with zero-copy `BlockSpec` reads
      from `1x6L` FWD outputs.
  - Instant A/B overrides via env vars or kwargs (`dual512_bwd`, `fwd_stage_depth`,
    `bwd_stage_depth`, `fwd_dual1024`):
    * `HYDRA3_FWD_DUAL1024=0`: force improved Dual-512 `1x6L` FWD (`33.75 MiB`).
    * `HYDRA3_MINI_NOAR_DUAL512_BWD=0`: original `3x2L` FWD + `3x2L` Single-512 BWD baseline.
    * `HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH=6`: `1x6L` Dual-512 BWD (`68.69 MiB` explicit VMEM).
    * `HYDRA3_MINI_NOAR_BWD_STAGE_DEPTH=2`: `3x2L` Dual-512 BWD (`34.94 MiB` explicit VMEM).
    * `HYDRA3_MINI_NOAR_FWD_STAGE_DEPTH=3`: `2x3L` Dual-512 FWD (`20.94 MiB` explicit VMEM).
- All other shapes (`4m`, `4m_nogru`, `6m`, `fast12m`, and `n_sb < 8`) seamlessly use the existing
  `n_stages = depth // 2` Dual-512 FWD + zero-copy Single-512 (`grid=(n_tiles, 2)`) BWD path.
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
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
)
from . import _active_scoped_vmem_mib, make_tpu_compiler_params, pl, pltpu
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
    """Return True iff `(depth, W, F, H, dual)` uses the fused `5m_clean` Dual-512/1024 path."""
    return bool(dual and depth == 6 and W == 256 and F == 512 and H == 4)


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
) -> dict[str, float]:
    """Exact byte-accurate explicit VMEM budget (MiB) for Dual-1024/Dual-512 no-AR FWD or BWD.

    Counts:
    - `weights_mib`: 1x grid-invariant layer weights (+ `gfin_t` if `is_last`).
    - `dw_acc_mib`: 1x shared FP32 `dW` accumulators (BWD only).
    - `scratch_mib`: 1x base-pointer-disjoint workspace scratch across `n_coh` cohorts.
    - `io_2x_mib`: 2x Mosaic double-buffered streaming activation/gradient/LSE BlockSpecs.
    - `total_mib`: exact sum (`<= 75 MiB` safe margin inside `92 MiB` scoped VMEM on TPU v6e-1).

    Verified `5m_clean` (`W=256, F=512, H=4, D=6, n_coh=2`) budgets:
    - `1x6L` Dual-1024 FWD (`sb_c=8, 1-pair`):                         `56.19 MiB`
    - `1x6L` Dual-512  FWD (`sb_c=4, 1-pair`):                         `33.75 MiB`
    - `2x3L` Dual-512  FWD (`sb_c=4, 1-pair`, S1 peak):                `20.94 MiB`
    - `2x3L` Dual-512  BWD (`stage_depth=3, S1 peak / S0`):            `43.38 / 42.19 MiB`
    - `1x6L` Dual-512  BWD (`stage_depth=6, is_last=True, is_s0=True`):`68.69 MiB`
    - `3x2L` Dual-512  BWD (`stage_depth=2, S2 peak`):                 `34.94 MiB`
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
        # Per-cohort scratch: ln_t, ag_t, big_t, act_t, [rpa_buf], q/k/v/pT bf16, s_buf f32
        attn_slots = n_pairs_sb if one_pair_fwd else n_slots_qk
        rpa_bytes = (2 * 8 * m_c * 4) if one_pair_fwd else 0
        scr_per_coh = (
            (2 * W * m_c + big_w * m_c + F * m_c) * 2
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


# Pure-NT zero-loop VREG-safe intra-kernel helpers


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


# Forward Cohort Helpers (bit-exact match with rollout_mini_noar.py!)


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
        s_abs = sb * 128
        src_r, s_src = _h_slot_ref_and_s0(skip_ref, sb)
        dst_r, s_dst = _h_slot_ref_and_s0(dst_ref, sb)
        if compute_rpa:
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                h_bf = (
                    src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s_abs : s_abs + 128]
                ).astype(jnp.bfloat16)
                dst_r[c0 : c0 + 64, s_dst : s_dst + 128] = h_bf
                hf = h_bf.astype(jnp.float32)
                acc8 = acc8 + _sum8(hf * hf)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa, (8, 128))
        else:
            for c0 in range(0, W, 64):
                dst_r[c0 : c0 + 64, s_dst : s_dst + 128] = (
                    src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                    + proj_f32[c0 : c0 + 64, s_abs : s_abs + 128]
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
    """Zero-XLU plain RMSNorm with hoisted `gh`, optional fused `rpa_buf`, and Dual-1024 support."""
    inv_w = 1.0 / float(W)
    rpa_list: list[jax.Array] = []
    if not use_precomputed_rpa:
        for sb in range(sb_c):
            s_abs = sb * 128
            src_r, s_src = _h_slot_ref_and_s0(src_t_ref, sb)
            acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
            for c0 in range(0, W, 64):
                xh = src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                acc8 = acc8 + _sum8(xh * xh)
            rpa = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
            if rpa_buf is not None:
                rpa_buf[0, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa, (8, 128))
            else:
                rpa_list.append(rpa)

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
                s_abs = sb * 128
                src_r, s_src = _h_slot_ref_and_s0(src_t_ref, sb)
                rpa = rpa_buf[0, 0:1, s_abs : s_abs + 128] if rpa_buf is not None else rpa_list[sb]
                h0 = (
                    src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                    * rpa
                    * gh0_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                h1 = (
                    src_r[c0 + 64 : c0 + 128, s_src : s_src + 128].astype(jnp.float32)
                    * rpa
                    * gh1_bf.astype(jnp.float32)
                ).astype(jnp.bfloat16)
                out_buf[row_off + s_abs : row_off + s_abs + 128, c0 : c0 + 128] = jnp.swapaxes(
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
                s_abs = sb * 128
                src_r, s_src = _h_slot_ref_and_s0(src_t_ref, sb)
                rpa = rpa_buf[0, 0:1, s_abs : s_abs + 128] if rpa_buf is not None else rpa_list[sb]
                xh = src_r[c0 : c0 + 64, s_src : s_src + 128].astype(jnp.float32)
                out_buf[c0 : c0 + 64, s_abs : s_abs + 128] = (xh * rpa * gh).astype(jnp.bfloat16)


def _swiglu_fwd_cohort(big_t_buf, act_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe `(32, 128)` Python-unrolled exact SwiGLU (peak `<= 12/32` VREGs)."""
    for sb in range(sb_c):
        s0 = sb * 128
        for f0 in range(0, F, 32):
            g_v = big_t_buf[f0 : f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            u_v = big_t_buf[F + f0 : F + f0 + 32, s0 : s0 + 128].astype(jnp.float32)
            act_t_buf[f0 : f0 + 32, s0 : s0 + 128] = (jax.nn.silu(g_v) * u_v).astype(jnp.bfloat16)


def _fwd_attn_qkv_prep_p(
    c: _NoArFwdCohort,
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


def _fwd_attn_qkt_p(c: _NoArFwdCohort, *, n_pairs_sb: int) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` QK^T GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        c.s_buf[pi, :, :] = lax.dot_general(
            c.k_mat[pi, :, :],
            c.q_mat[pi, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_soft_p(
    c: _NoArFwdCohort, bht_r, l_loc: int, p: int, *, H_pad: int, n_pairs_sb: int
) -> None:
    """VPU: 2-half `(64, 128)` online softmax + hoisted `b0`/`b1` + direct LSE write (0 `lse_list`)."""
    scale_log2 = 0.125 * _LOG2E
    h_rows = jnp.arange(H_pad, dtype=jnp.int32)[:, None]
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

        # Pass 2: hoist b1 [64:128, :] ONCE per head; finish online rescale + direct LSE write
        b1 = bht_r[l_loc, h_idx, 64:128, :]
        for pi in range(n_pairs_sb):
            s0_base = pi * 256
            sb_a = 2 * pi
            for sb_off, sb_idx in ((0, sb_a), (128, sb_a + 1)):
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

                lse_val = jnp.where(l > 0.0, m + jnp.log2(l_safe), jnp.float32(-1.0e9))
                lse_ref, lse_sb = _lse_ref_and_sb(c.lse_out, sb_idx)
                if h_idx == 0:
                    lse_ref[l_loc, lse_sb, :, :] = jnp.where(h_rows == 0, lse_val, jnp.float32(0.0))
                else:
                    cur_lse = lse_ref[l_loc, lse_sb, :, :]
                    lse_ref[l_loc, lse_sb, :, :] = jnp.where(h_rows == h_idx, lse_val, cur_lse)


def _fwd_attn_pv_p(c: _NoArFwdCohort, *, n_pairs_sb: int) -> None:
    """MXU: 1-pair `[256, 256] @ [256, 256]` PV GEMMs (`n_pairs_sb` tiles)."""
    for pi in range(n_pairs_sb):
        c.s_buf[pi, :, :] = lax.dot_general(
            c.v_mat[pi, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_gate_p(c: _NoArFwdCohort, p: int, *, W: int, n_pairs_sb: int) -> None:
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


def _fwd_attn_qkv_prep_all(
    c: _NoArFwdCohort,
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


def _fwd_attn_qkt_all(c: _NoArFwdCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` QK^T GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.k_mat[idx, :, :],
            c.q_mat[idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_soft_all(
    c: _NoArFwdCohort, bht_r, l_loc: int, *, H_pad: int, n_pairs: int, n_pairs_sb: int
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


def _fwd_attn_pv_all(c: _NoArFwdCohort, *, n_slots: int) -> None:
    """MXU: all `n_slots` paired `[256, 256] @ [256, 256]` PV GEMMs."""
    for idx in range(n_slots):
        c.s_buf[idx, :, :] = lax.dot_general(
            c.v_mat[idx, :, :],
            c.pT_buf[idx, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _fwd_attn_gate_all(c: _NoArFwdCohort, *, W: int, n_pairs: int, n_pairs_sb: int) -> None:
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


# Backward Single-512 Helpers (Plain Pre-Norm Residual + 2-Slot Pipelined H in {4, 6, 8} BWD)


def _rmsnorm_recomp_tile(
    x_ref,
    g_t_ref,
    g_slot: int | None,
    ln_t_buf,
    rstd_buf,
    *,
    W: int,
    sb_c: int,
    eps: float,
) -> None:
    """Zero-XLU plain RMSNorm recomp storing `rstd` in `rstd_buf[0]` and optional BF16 `ln_t_buf`."""
    inv_w = 1.0 / float(W)
    for sb in range(sb_c):
        s0 = sb * 128
        acc8 = jnp.zeros((8, 128), dtype=jnp.float32)
        for c0 in range(0, W, 64):
            xh = x_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
            acc8 = acc8 + _sum8(xh * xh)
        rpa1 = lax.rsqrt(jnp.sum(acc8, axis=0, keepdims=True) * inv_w + eps)
        rstd_buf[0, :, s0 : s0 + 128] = jnp.broadcast_to(rpa1, (8, 128))

    if ln_t_buf is not None:
        for c0 in range(0, W, 64):
            gh = (
                g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
                if g_slot is None
                else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
            )
            for sb in range(sb_c):
                s0 = sb * 128
                rpa1 = rstd_buf[0, 0:1, s0 : s0 + 128]
                xh = x_ref[c0 : c0 + 64, s0 : s0 + 128].astype(jnp.float32)
                ln_t_buf[c0 : c0 + 64, s0 : s0 + 128] = (xh * rpa1 * gh).astype(jnp.bfloat16)


def _rmsnorm_bwd_accum_tile(
    x_ref,
    g_t_ref,
    g_slot: int | None,
    dln_t_buf,
    rstd_buf,
    dg_t_acc,
    dh_t_acc,
    *,
    W: int,
    sb_c: int,
    init_src=None,
    out_bf16=None,
    transpose_out=None,
    row_off: int = 0,
) -> None:
    """Hoisted-`gh` register-accumulated plain RMSNorm Bwd with fused residual add & optional exit."""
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
            rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
            xh = x_ref[c0 : c0 + 32, s_abs : s_abs + 128].astype(jnp.float32)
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
        rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
        dot_pa1 = jnp.sum(dot_acc8[sb], axis=0, keepdims=True) * inv_w
        rpa2_dot = (rpa1 * rpa1) * dot_pa1
        rstd_buf[1, :, s_abs : s_abs + 128] = jnp.broadcast_to(rpa2_dot, (8, 128))

    if transpose_out is not None:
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
                rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
                rpa2_dot = rstd_buf[1, 0:1, s_abs : s_abs + 128]
                halves = []
                for h_off, gh_bf in ((0, gh0_bf), (64, gh1_bf)):
                    ch = c0 + h_off
                    t = (
                        dln_t_buf[ch : ch + 64, s_abs : s_abs + 128] * gh_bf.astype(jnp.float32)
                    ) * rpa1
                    xh = x_ref[ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32)
                    dx = t - xh * rpa2_dot
                    if isinstance(init_src, str):
                        res = dx
                    elif init_src is None:
                        res = dh_t_acc[ch : ch + 64, s_abs : s_abs + 128] + dx
                    else:
                        res = init_src[ch : ch + 64, s_abs : s_abs + 128].astype(jnp.float32) + dx
                    halves.append(res.astype(jnp.bfloat16))
                transpose_out[row_off + s_abs : row_off + s_abs + 128, c0 : c0 + 128] = (
                    jnp.swapaxes(jnp.concatenate(halves, axis=0), 0, 1)
                )
        return

    for c0 in range(0, W, 64):
        gh = (
            g_t_ref[c0 : c0 + 64, :].astype(jnp.float32)
            if g_slot is None
            else g_t_ref[g_slot, c0 : c0 + 64, :].astype(jnp.float32)
        )
        for sb in range(sb_c):
            s_abs = sb * 128
            rpa1 = rstd_buf[0, 0:1, s_abs : s_abs + 128]
            rpa2_dot = rstd_buf[1, 0:1, s_abs : s_abs + 128]
            t = (dln_t_buf[c0 : c0 + 64, s_abs : s_abs + 128] * gh) * rpa1
            xh = x_ref[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32)
            dx = t - xh * rpa2_dot
            if isinstance(init_src, str):
                res = dx
            elif init_src is None:
                res = dh_t_acc[c0 : c0 + 64, s_abs : s_abs + 128] + dx
            else:
                res = init_src[c0 : c0 + 64, s_abs : s_abs + 128].astype(jnp.float32) + dx
            if out_bf16 is not None:
                out_bf16[c0 : c0 + 64, s_abs : s_abs + 128] = res.astype(jnp.bfloat16)
            else:
                dh_t_acc[c0 : c0 + 64, s_abs : s_abs + 128] = res


def _swiglu_bwd_cohort(gu_t_buf, dact_t_buf, act_t_buf, dgu_t_buf, *, F: int, sb_c: int) -> None:
    """VREG-safe (64, 128) Python-unrolled SwiGLU Bwd on `[2F, m_c]` (peak <= 24 VREGs)."""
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


def _ffn_bwd_noar_tile(
    x_ref,
    dh_t_acc,
    l_loc: int,
    gpf_t_r,
    wgu_r,
    wgu_t_r,
    wdn_t_r,
    dgpf_t_acc,
    dwgu_t_acc,
    dwdn_acc,
    rstd_buf,
    ln_t_buf,
    dy_t_buf,
    dln_t_buf,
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
    """Single-512 Pure-NT FFN Sublayer Bwd (plain pre-norm residual)."""
    if dy_src_bf16 is None:
        _copy_t_tile(dh_t_acc, dy_t_buf, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        dy_ref = dy_t_buf
    else:
        dy_ref = dy_src_bf16

    _rmsnorm_recomp_tile(x_ref, gpf_t_r, l_loc, ln_t_buf, rstd_buf, W=W, sb_c=sb_c, eps=eps)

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

    _rmsnorm_bwd_accum_tile(
        x_ref,
        gpf_t_r,
        l_loc,
        dln_t_buf,
        rstd_buf,
        dgpf_t_acc,
        dh_t_acc,
        W=W,
        sb_c=sb_c,
        init_src=dy_src_bf16,
    )


def _attn_bwd_noar_tile(
    x_ref,
    dh_t_acc,
    lse_r,  # [2, sb_c, H_pad, 128] f32
    l_loc: int,
    gpa_t_r,
    wqgkv_r,
    wqgkv_t_r,
    gqt_r,
    gkt_r,
    bht_r,
    wo_t_r,
    dgpa_t_acc,
    dwqgkv_t_acc,
    dgqt_acc,
    dgkt_acc,
    dssum_acc,
    dwo_acc,
    rstd_buf,
    ln_t_buf,
    dy_t_buf,
    dln_t_buf,
    big_a_buf,
    big_b_buf,
    act_t_buf,  # reused as ag_t [0:W, :]
    dact_t_buf,  # reused as dog_t [0:W, :]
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
    out_bf16=None,
    transpose_out=None,
) -> None:
    """Single-512 2-Slot Pipelined Attention Bwd (plain pre-norm residual, H in {4, 6, 8})."""
    n_pairs = H // 2
    inv64 = 1.0 / 64.0
    scale_log2 = 0.125 * _LOG2E

    _copy_t_tile(dh_t_acc, dy_t_buf, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)

    _rmsnorm_recomp_tile(x_ref, gpa_t_r, l_loc, ln_t_buf, rstd_buf, W=W, sb_c=sb_c, eps=eps)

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

    if n_pairs == 2:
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
    elif n_pairs == 3:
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

    _rmsnorm_bwd_accum_tile(
        x_ref,
        gpa_t_r,
        l_loc,
        dln_t_buf,
        rstd_buf,
        dgpa_t_acc,
        dh_t_acc,
        W=W,
        sb_c=sb_c,
        init_src=None,
        out_bf16=out_bf16,
        transpose_out=transpose_out,
    )


# Parameterized 2-Layer Zero-AttnRes Forward Stage (`depth in (4, 6)`)


def _stage_fwd_2l_noar_pallas(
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
    bht_all,
    gfin_t,
    *,
    depth: int,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer zero-AttnRes Training FWD Pallas kernel (Dual-512 or fallback)."""
    n_stages = depth // 2
    assert depth in (4, 6) and 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c if dual else m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots = n_pairs * n_pairs_sb
    H_pad = ((H + 7) // 8) * 8
    n_coh = 2 if dual else 1

    if stage_idx == 0:
        n_tiles, _, W = stage_inputs[0].shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
    assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
    big_w = max(2 * F, 4 * W)

    def _mxu_wqgkv(c: _NoArFwdCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _NoArFwdCohort, wo_r, l_loc: int) -> None:
        skip_src = c.h_in if l_loc == 0 else c.h_outs[1]
        dst = c.h_outs[2 * l_loc]
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        dst[...] = (skip_src[...].astype(jnp.float32) + proj).astype(jnp.bfloat16)

    def _mxu_wgu(c: _NoArFwdCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(c: _NoArFwdCohort, wdn_r, l_loc: int) -> None:
        skip_src = c.h_outs[2 * l_loc]
        dst = c.h_outs[2 * l_loc + 1]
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
            in_h_refs: tuple[Any, ...] = ()
        else:
            x_ref = None
            in_h_refs = tuple(args[pos : pos + n_coh])
            pos += n_coh

        # 2. 2-layer weights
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

        # 3. Stage outputs: (h0 if S0) + 4 layer outs + lse_out per cohort; plus enc_out if is_last
        h0_outs_per_coh: list[Any] = []
        h_outs_per_coh: list[tuple[Any, ...]] = []
        lse_per_coh: list[Any] = []
        if stage_idx == 0:
            for _ in range(n_coh):
                h0_outs_per_coh.append(args[pos])
                pos += 1
        for _ in range(n_coh):
            h_outs_per_coh.append(tuple(args[pos : pos + 4]))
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
        cohorts: list[_NoArFwdCohort] = []
        for ci in range(n_coh):
            h_in = h0_outs_per_coh[ci] if stage_idx == 0 else in_h_refs[ci]
            ln_t, ag_t, big_t, act_t = args[pos : pos + 4]
            pos += 4
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _NoArFwdCohort(
                    h_in=h_in,
                    h_outs=h_outs_per_coh[ci],
                    lse_out=lse_per_coh[ci],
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
                _transpose_entry_cohort(x_ref, c.h_in, W=W, sb_c=sb_c, row_off=0)
            for l_loc in range(2):
                h_src_a = c.h_in if l_loc == 0 else c.h_outs[1]
                _rmsnorm_fwd_cohort(h_src_a, gpa_t_r, l_loc, c.ln_t, W=W, sb_c=sb_c, eps=eps)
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
                _rmsnorm_fwd_cohort(
                    c.h_outs[2 * l_loc], gpf_t_r, l_loc, c.ln_t, W=W, sb_c=sb_c, eps=eps
                )
                _mxu_wgu(c, wgu_r, l_loc)
                _swiglu_fwd_cohort(c.big_t, c.act_t, F=F, sb_c=sb_c)
                _mxu_wdn(c, wdn_r, l_loc)
            if is_last:
                _rmsnorm_fwd_cohort(
                    c.h_outs[3],
                    gfin_t_r,
                    None,
                    enc_out,
                    W=W,
                    sb_c=sb_c,
                    eps=eps,
                    transpose_out=True,
                    row_off=0,
                )
            return

        # Dual-512 (512A + 512B) Base-Pointer-Disjoint VPU || MXU Ping-Pong Schedule
        ca, cb = cohorts[0], cohorts[1]

        # Layer 0
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, ca.h_in, W=W, sb_c=sb_c, row_off=ca.row_off)
        _rmsnorm_fwd_cohort(ca.h_in, gpa_t_r, 0, ca.ln_t, W=W, sb_c=sb_c, eps=eps)
        _mxu_wqgkv(ca, wqgkv_r, 0)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, cb.h_in, W=W, sb_c=sb_c, row_off=cb.row_off)
        _rmsnorm_fwd_cohort(cb.h_in, gpa_t_r, 0, cb.ln_t, W=W, sb_c=sb_c, eps=eps)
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
        _rmsnorm_fwd_cohort(ca.h_outs[0], gpf_t_r, 0, ca.ln_t, W=W, sb_c=sb_c, eps=eps)
        _mxu_wgu(ca, wgu_r, 0)
        _rmsnorm_fwd_cohort(cb.h_outs[0], gpf_t_r, 0, cb.ln_t, W=W, sb_c=sb_c, eps=eps)
        _mxu_wgu(cb, wgu_r, 0)
        _swiglu_fwd_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 0)
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)

        # Seamless Layer 0 -> Layer 1 bridge: MXU(B): wdn(L0) || VPU(A): rmsnorm(L1a)
        _mxu_wdn(cb, wdn_r, 0)
        _rmsnorm_fwd_cohort(ca.h_outs[1], gpa_t_r, 1, ca.ln_t, W=W, sb_c=sb_c, eps=eps)

        # Layer 1
        _mxu_wqgkv(ca, wqgkv_r, 1)
        _rmsnorm_fwd_cohort(cb.h_outs[1], gpa_t_r, 1, cb.ln_t, W=W, sb_c=sb_c, eps=eps)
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
        _rmsnorm_fwd_cohort(ca.h_outs[2], gpf_t_r, 1, ca.ln_t, W=W, sb_c=sb_c, eps=eps)
        _mxu_wgu(ca, wgu_r, 1)
        _rmsnorm_fwd_cohort(cb.h_outs[2], gpf_t_r, 1, cb.ln_t, W=W, sb_c=sb_c, eps=eps)
        _mxu_wgu(cb, wgu_r, 1)
        _swiglu_fwd_cohort(ca.big_t, ca.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(ca, wdn_r, 1)
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, 1)

        if is_last:
            _rmsnorm_fwd_cohort(
                ca.h_outs[3],
                gfin_t_r,
                None,
                enc_out,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=ca.row_off,
            )
            _rmsnorm_fwd_cohort(
                cb.h_outs[3],
                gfin_t_r,
                None,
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
            bht_all,
        ]
    )
    if is_last:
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
    if is_last:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        scratch_list.extend(
            [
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
        name=f"hydra_bvt_noar_d{depth}_s{stage_idx}_fwd",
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


# Parameterized 2-Layer Zero-AttnRes Backward Stage (`depth in (4, 6)`) at Single-512


def _stage_bwd_2l_noar_pallas(
    stage_idx: int,
    coh_act_inputs: tuple[
        tuple[jax.Array, ...], ...
    ],  # per cohort: (h0, h1, h2, h3, h4) if is_last else (h0, h1, h2, h3)
    dh_in: jax.Array | None,  # non-last stages only: upstream [n_tiles_fwd, (2,) W, m_c] bf16
    coh_lse_inputs: tuple[jax.Array, ...],  # per cohort: lse [n_tiles_fwd, 2, sb_c, H_pad, 128]
    d_enc_tiled: jax.Array | None,  # last stage only: [n_tiles_fwd, (2,) m_c, W] bf16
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
    gfin_t,
    bht_all,
    *,
    depth: int,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    dual: bool,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build one 2-layer zero-AttnRes Single-512 BWD Pallas kernel (`depth in (4, 6)`)."""
    n_stages = depth // 2
    assert depth in (4, 6) and 0 <= stage_idx < n_stages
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

    has_fin = is_last
    is_s0 = stage_idx == 0
    n_dw_outs = 10 if has_fin else 9
    n_acts = len(coh_act_inputs[0])  # 5 on last stage (h0..h4), 4 on earlier stages (h0..h3)
    assert n_acts == (5 if has_fin else 4)
    n_pref = n_acts + 1  # acts + lse

    def _bwd_kernel(*args):
        pos = 0
        # 1. Activation inputs (HBM refs when dual=True; BlockSpec VMEM refs when dual=False)
        acts_per_coh = []
        for _ in range(n_coh):
            acts_per_coh.append(tuple(args[pos : pos + n_acts]))
            pos += n_acts
        if not has_fin:
            dh_in_ref = args[pos]
            pos += 1
        else:
            dh_in_ref = None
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
        bht_r = args[pos]
        pos += 1
        if has_fin:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None

        # 3. Single streaming gradient output + HBM dW outputs
        if is_s0:
            dh0_out = args[pos]
            pos += 1
            dh_out_ref = None
        else:
            dh0_out = None
            dh_out_ref = args[pos]
            pos += 1

        dw_outs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs

        # 4. 2-layer FP32 dW accumulators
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
                dssum_acc,
            ) = dw_accs
            dgfin_t_acc = None

        # 5. Single-512 workspace scratch buffers (zero AttnRes caches!)
        dh_t_acc, rstd_buf, ln_t_buf, dy_t_buf, dln_t_buf = args[pos : pos + 5]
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
            is_first_tile = (ti == 0) & (ci == 0)
            is_last_tile = (ti == n_tiles_fwd - 1) & (ci == 1)
        else:
            ci = None
            is_first_tile = ti == 0
            is_last_tile = ti == n_tiles_fwd - 1

        def _make_pref_copies(slot: int, t_idx):
            hbm_srcs = (*acts_per_coh[slot], lse_per_coh[slot])
            vmem_dsts = (*r_rings, lse_ring)
            sem_base = slot * n_pref
            return [
                pltpu.make_async_copy(src_h.at[t_idx], dst_v.at[slot], pref_sems.at[sem_base + k_i])
                for k_i, (src_h, dst_v) in enumerate(zip(hbm_srcs, vmem_dsts))
            ]

        @pl.when(is_first_tile)
        def _init():
            dwqgkv_t_acc[...] = jnp.zeros((2, W, 4 * W), dtype=jnp.float32)
            dwo_acc[...] = jnp.zeros((2, W, W), dtype=jnp.float32)
            dwgu_t_acc[...] = jnp.zeros((2, W, 2 * F), dtype=jnp.float32)
            dwdn_acc[...] = jnp.zeros((2, W, F), dtype=jnp.float32)
            dgpa_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgqt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgkt_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            dgpf_t_acc[...] = jnp.zeros((2, W, 128), dtype=jnp.float32)
            if has_fin:
                dgfin_t_acc[...] = jnp.zeros((W, 128), dtype=jnp.float32)
            dssum_acc[...] = jnp.zeros((2, H, 128, 128), dtype=jnp.float32)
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

        h0_cur = acts_cur[0]
        h1_cur = acts_cur[1]
        h2_cur = acts_cur[2]
        h3_cur = acts_cur[3]
        h4_cur = acts_cur[4] if has_fin else None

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

            # Step 0: final_norm backward (no residual skip -> init_src="zero")
            _rmsnorm_recomp_tile(h4_cur, gfin_t_r, None, None, rstd_buf, W=W, sb_c=sb_c, eps=eps)
            _rmsnorm_bwd_accum_tile(
                h4_cur,
                gfin_t_r,
                None,
                dln_t_buf,
                rstd_buf,
                dgfin_t_acc,
                dh_t_acc,
                W=W,
                sb_c=sb_c,
                init_src="zero",
            )

        # Step 1: Upper layer (l_loc=1): FFN -> ATTN
        _ffn_bwd_noar_tile(
            h3_cur,
            dh_t_acc,
            1,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
            dy_src_bf16=None if has_fin else dh_in_ref,
        )
        _attn_bwd_noar_tile(
            h2_cur,
            dh_t_acc,
            lse_cur,
            1,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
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
        )

        # Step 2: Lower layer (l_loc=0): FFN -> ATTN (fused residual add + stage exit!)
        _ffn_bwd_noar_tile(
            h1_cur,
            dh_t_acc,
            0,
            gpf_t_r,
            wgu_r,
            wgu_t_r,
            wdn_t_r,
            dgpf_t_acc,
            dwgu_t_acc,
            dwdn_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
            big_a_buf,
            big_b_buf,
            act_t_buf,
            dact_t_buf,
            W=W,
            F=F,
            sb_c=sb_c,
            eps=eps,
        )
        _attn_bwd_noar_tile(
            h0_cur,
            dh_t_acc,
            lse_cur,
            0,
            gpa_t_r,
            wqgkv_r,
            wqgkv_t_r,
            gqt_r,
            gkt_r,
            bht_r,
            wo_t_r,
            dgpa_t_acc,
            dwqgkv_t_acc,
            dgqt_acc,
            dgkt_acc,
            dssum_acc,
            dwo_acc,
            rstd_buf,
            ln_t_buf,
            dy_t_buf,
            dln_t_buf,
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
            out_bf16=dh_out_ref,
            transpose_out=dh0_out,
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

        def idx_st(ti, ci):
            return (ti, ci, 0, 0)

        def idx_w3(ti, ci):
            return (stage_idx, 0, 0)

        def idx_w4(ti, ci):
            return (stage_idx, 0, 0, 0)

        def idx_c2(ti, ci):
            return (0, 0)

        st_shape_wm: tuple[int, ...] = (n_tiles_fwd, 2, W, m_c)
        st_shape_mw: tuple[int, ...] = (n_tiles_fwd, 2, m_c, W)
        st_blk_wm: tuple[int | None, ...] = (None, None, W, m_c)
        st_blk_mw: tuple[int | None, ...] = (None, None, m_c, W)
    else:
        grid = (n_tiles_fwd,)
        dim_sem = ("arbitrary",)

        def idx_st(ti):
            return (ti, 0, 0)

        def idx_w3(ti):
            return (stage_idx, 0, 0)

        def idx_w4(ti):
            return (stage_idx, 0, 0, 0)

        def idx_c2(ti):
            return (0, 0)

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
    if not has_fin:
        assert dh_in is not None
        in_specs.append(pl.BlockSpec(st_blk_wm, idx_st))
        call_args.append(dh_in)
    for ci_i in range(n_coh):
        if dual:
            in_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))
        else:
            in_specs.append(pl.BlockSpec((None, 2, sb_c, H_pad, 128), lambda ti: (ti, 0, 0, 0, 0)))
        call_args.append(coh_lse_inputs[ci_i])
    if has_fin:
        assert d_enc_tiled is not None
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
            bht_all,
        ]
    )
    if has_fin:
        in_specs.append(pl.BlockSpec((W, 128), idx_c2))
        call_args.append(gfin_t)

    # Single streaming gradient output + HBM dW outputs
    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        out_shapes.append(jax.ShapeDtypeStruct(st_shape_mw, jnp.bfloat16))
        out_specs.append(pl.BlockSpec(st_blk_mw, idx_st))
    else:
        out_shapes.append(jax.ShapeDtypeStruct(st_shape_wm, jnp.bfloat16))
        out_specs.append(pl.BlockSpec(st_blk_wm, idx_st))

    dw_shape_list = [
        (2, W, 4 * W),
        (2, W, W),
        (2, W, 2 * F),
        (2, W, F),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
        (2, W, 128),
    ]
    if has_fin:
        dw_shape_list.append((W, 128))
    dw_shape_list.append((2, H, 128, 128))

    for shp in dw_shape_list:
        out_shapes.append(jax.ShapeDtypeStruct(shp, jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    # Scratch shapes: 2L dW accums + single-512 workspace + (dual 2-slot prefetch ring) + DMA sems
    scratch_list: list[Any] = [pltpu.VMEM(shp, jnp.float32) for shp in dw_shape_list]
    scratch_list.extend(
        [
            pltpu.VMEM((W, m_c), jnp.float32),  # dh_t_acc
            pltpu.VMEM((2, 8, m_c), jnp.float32),  # rstd_buf (slot 0: rpa1, slot 1: rpa2_dot)
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t_buf
            pltpu.VMEM((W, m_c), jnp.bfloat16),  # dy_t_buf
            pltpu.VMEM((W, m_c), jnp.float32),  # dln_t_buf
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
            scratch_list.append(pltpu.VMEM((2, W, m_c), jnp.bfloat16))  # r_rings (2-slot)
        scratch_list.append(pltpu.VMEM((2, 2, sb_c, H_pad, 128), jnp.float32))  # lse_ring
        scratch_list.append(pltpu.SemaphoreType.DMA((2 * n_pref,)))
    scratch_list.append(pltpu.SemaphoreType.DMA((n_dw_outs,)))

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name=f"hydra_bvt_noar_d{depth}_s{stage_idx}_bwd",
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


# Unified @jax.custom_vjp wrapper (`depth in (4, 6), enable_attn_res=False`)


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


# Fused Multi-Layer Dual-512 FWD (`1x6L` / `2x3L`) + Dual-512 Ping-Pong BWD (`2x3L` / `1x6L` / `3x2L`)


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


def _bwd_dual_p_qk(
    c: _NoArBwdCohort,
    p: int,
    l_loc: int,
    gqt_r,
    gkt_r,
    *,
    W: int,
    n_pairs_sb: int,
    eps: float,
) -> None:
    """VPU: QK-RMSNorm recompute for head-pair `p` at local layer `l_loc` into cohort buffers."""
    c0 = p * 128
    inv64 = 1.0 / 64.0
    qk_base = p * n_pairs_sb
    for hi in (0, 1):
        r0 = hi * 64
        c_h = c0 + r0
        gq = gqt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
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
        gk = gkt_r[l_loc, c_h : c_h + 64, :].astype(jnp.float32)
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


def _bwd_dual_p_qkt(c: _NoArBwdCohort, p: int, *, n_pairs_sb: int) -> None:
    """MXU: QK^T recompute for head-pair `p` (`k_mat[p]^T @ q_mat[p] -> s_buf`)."""
    qk_base = p * n_pairs_sb
    for pi in range(n_pairs_sb):
        qk_idx = qk_base + pi
        c.s_buf[pi, :, :] = lax.dot_general(
            c.k_mat[qk_idx, :, :],
            c.q_mat[qk_idx, :, :],
            (((0,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_dual_p_softv(
    c: _NoArBwdCohort, p: int, l_loc: int, bht_r, *, W: int, n_pairs_sb: int
) -> None:
    """VPU: Softmax recompute from saved LSE + V-pack for head-pair `p` at local layer `l_loc`."""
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
            lse_row = c.lse_r[l_loc, sb_idx, :, :][h_idx : h_idx + 1, :]
            st = (
                c.s_buf[pi, h_off : h_off + 128, sb_off : sb_off + 128] * scale_log2
                + bht_r[l_loc, h_idx, :, :]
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


def _bwd_dual_p_pv(c: _NoArBwdCohort, *, n_pairs_sb: int) -> None:
    """MXU: PV recompute (`v_mat @ pT_buf -> s_buf`)."""
    for pi in range(n_pairs_sb):
        c.s_buf[pi, :, :] = lax.dot_general(
            c.v_mat[pi, :, :],
            c.pT_buf[pi, :, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )


def _bwd_dual_p_gate(c: _NoArBwdCohort, p: int, *, W: int, n_pairs_sb: int) -> None:
    """VPU: Gate fwd/bwd + `D` scalar + `do_mat` pack (reusing `dact_t`/`act_t`)."""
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


def _bwd_dual_p_dvdp(c: _NoArBwdCohort, *, n_pairs_sb: int) -> None:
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


def _bwd_dual_p_ds(
    c: _NoArBwdCohort, p: int, l_loc: int, dssum_acc, *, W: int, n_pairs_sb: int
) -> None:
    """VPU: Unpack `dV` into `big_b[3W..]`, compute `dS` into `pT_buf`, accum `dssum_acc[l_loc]`."""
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
            dssum_acc[l_loc, h_idx, half : half + 64, :] = (
                dssum_acc[l_loc, h_idx, half : half + 64, :] + ds_acc
            )


def _bwd_dual_p_dqdk(c: _NoArBwdCohort, p: int, *, n_pairs_sb: int) -> None:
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


def _bwd_dual_p_qknb(
    c: _NoArBwdCohort,
    p: int,
    l_loc: int,
    gqt_r,
    gkt_r,
    dgqt_acc,
    dgkt_acc,
    *,
    W: int,
    n_pairs_sb: int,
) -> None:
    """VPU: Single-pass QK-RMSNorm Bwd with 4x hoisted BF16 `gq_bf`/`gk_bf` (peak <= 30 VREGs)."""
    c0 = p * 128
    inv64 = 1.0 / 64.0
    qk_base = p * n_pairs_sb

    for hi in (0, 1):
        r0 = hi * 64
        c_h = c0 + r0
        gq_bf = gqt_r[l_loc, c_h : c_h + 64, :]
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
        dgqt_acc[l_loc, c_h : c_h + 64, :] = dgqt_acc[l_loc, c_h : c_h + 64, :] + dg_acc

    for hi, k_col in ((0, 0), (1, 128)):
        r0 = hi * 64
        c_h = c0 + r0
        gk_bf = gkt_r[l_loc, c_h : c_h + 64, :]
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
        dgkt_acc[l_loc, c_h : c_h + 64, :] = dgkt_acc[l_loc, c_h : c_h + 64, :] + dg_acc


def _stage_fwd_packed_noar_pallas(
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
    bht_all,
    gfin_t,
    *,
    depth: int,
    stage_depth: int,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Fused `stage_depth in (3, 6)` Phase-Shifted Dual-1024/Dual-512 Training FWD Pallas kernel.

    Exact VMEM accounting for `5m_clean` (`D=6, W=256, F=512, H=4, n_coh=2`, 1-pair attention):
    - `1x6L` Dual-1024 (`stage_depth=6, sb_c=8, m_c=1024, m_tile=2048`):
      `11.31` weights + `14.12` 2-coh scratch + `30.75` 2x I/O = `56.19 MiB` (`<= 60 MiB << 92 MiB`).
      Writes split-half `[n_tiles_fwd, 2, 12, W, 512]` / `[n_tiles_fwd, 2, W, 512]` /
      `[n_tiles_fwd, 2, 6, 4, H_pad, 128]` that zero-copy reshape directly into Dual-512 `2x3L` BWD!
    - `1x6L` Dual-512  (`stage_depth=6, sb_c=4, m_c=512, m_tile=1024`):
      `11.31` weights + `7.06` 2-coh scratch + `15.38` 2x I/O = `33.75 MiB` (`<< 75 MiB << 92 MiB`).
    - `2x3L` Dual-512  (`stage_depth=3, sb_c=4`): `20.94 MiB` peak (S1), `20.88 MiB` (S0).
    """
    assert depth in (2, 4, 6) and stage_depth in (2, 3, 6) and depth % stage_depth == 0
    assert sb_c in (4, 8)
    split_half = sb_c == 8
    assert (not split_half) or (stage_depth == depth and stage_idx == 0 and is_last)
    n_stages = depth // stage_depth
    assert 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    H_pad = ((H + 7) // 8) * 8
    n_coh = 2

    if stage_idx == 0:
        n_tiles, _, W = stage_inputs[0].shape
    else:
        n_tiles, W, _ = stage_inputs[0].shape
    assert H % 2 == 0 and W == H * 64
    big_w = max(2 * F, 4 * W)

    def _mxu_wqgkv(c: _NoArFwdCohort, wqgkv_r, l_loc: int) -> None:
        c.big_t[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wo(c: _NoArFwdCohort, wo_r, l_loc: int, *, compute_rpa: bool = True) -> None:
        skip_src = c.h_in if l_loc == 0 else c.h_outs[2 * l_loc - 1]
        dst = c.h_outs[2 * l_loc]
        proj = lax.dot_general(
            wo_r[l_loc, :, :],
            c.ag_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            skip_src, proj, dst, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

    def _mxu_wgu(c: _NoArFwdCohort, wgu_r, l_loc: int) -> None:
        c.big_t[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_wdn(c: _NoArFwdCohort, wdn_r, l_loc: int, *, compute_rpa: bool) -> None:
        skip_src = c.h_outs[2 * l_loc]
        dst = c.h_outs[2 * l_loc + 1]
        proj = lax.dot_general(
            wdn_r[l_loc, :, :],
            c.act_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        _res_add_and_rpa_cohort(
            skip_src, proj, dst, c.rpa_buf, W=W, sb_c=sb_c, eps=eps, compute_rpa=compute_rpa
        )

    def _kernel(*args):
        pos = 0
        if stage_idx == 0:
            x_ref = args[pos]
            pos += 1
            in_h_refs: tuple[Any, ...] = ()
        else:
            x_ref = None
            in_h_refs = tuple(args[pos : pos + n_coh])
            pos += n_coh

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

        h_blk_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if stage_idx == 0:
            h_end_per_coh: tuple[Any, ...] = tuple(args[pos : pos + n_coh])
            pos += n_coh
        else:
            h_end_per_coh = ()
        lse_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if is_last:
            enc_out = args[pos]
            pos += 1
        else:
            enc_out = None

        cohorts: list[_NoArFwdCohort] = []
        for ci in range(n_coh):
            if split_half:
                # Dual-1024 split-half layout: cohort `ci` fills `[ci, ...]` across BWD halves (a, b)
                h_a, h_b = h_blk_per_coh[0], h_blk_per_coh[1]
                hf_a, hf_b = h_end_per_coh[0], h_end_per_coh[1]
                h_slots: tuple[Any, ...] = (
                    *((h_a.at[ci, k], h_b.at[ci, k]) for k in range(2 * stage_depth)),
                    (hf_a.at[ci], hf_b.at[ci]),
                )
                lse_c: Any = (lse_per_coh[0].at[ci], lse_per_coh[1].at[ci])
            elif stage_idx == 0:
                h_slots = (
                    *(h_blk_per_coh[ci].at[k] for k in range(2 * stage_depth)),
                    h_end_per_coh[ci],
                )
                lse_c = lse_per_coh[ci]
            else:
                h_slots = (
                    in_h_refs[ci],
                    *(h_blk_per_coh[ci].at[k] for k in range(2 * stage_depth)),
                )
                lse_c = lse_per_coh[ci]

            ln_t, ag_t, big_t, act_t, rpa_buf = args[pos : pos + 5]
            pos += 5
            q_mat, k_mat, v_mat, s_buf, pT_buf = args[pos : pos + 5]
            pos += 5
            cohorts.append(
                _NoArFwdCohort(
                    h_in=h_slots[0],
                    h_outs=h_slots[1:],
                    lse_out=lse_c,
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
                    rpa_buf=rpa_buf,
                )
            )
        assert pos == len(args)

        @pl.when(pl.program_id(0) == 0)
        def _init():
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, None, n_pairs_sb)

        ca, cb = cohorts[0], cohorts[1]

        def _phase_ffn_attn(
            c_ffn: _NoArFwdCohort,
            c_attn: _NoArFwdCohort,
            l_ffn: int,
            l_attn: int,
            *,
            advance_ffn_next: bool,
        ) -> None:
            _rmsnorm_fwd_cohort(
                c_ffn.h_outs[2 * l_ffn],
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
            _fwd_attn_qkv_prep_p(
                c_attn, gqt_r, gkt_r, l_attn, 0, W=W, n_pairs_sb=n_pairs_sb, eps=eps
            )
            _fwd_attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)

            _swiglu_fwd_cohort(c_ffn.big_t, c_ffn.act_t, F=F, sb_c=sb_c)
            _mxu_wdn(c_ffn, wdn_r, l_ffn, compute_rpa=(advance_ffn_next or is_last))
            _fwd_attn_soft_p(c_attn, bht_r, l_attn, 0, H_pad=H_pad, n_pairs_sb=n_pairs_sb)
            _fwd_attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)

            _fwd_attn_gate_p(c_attn, 0, W=W, n_pairs_sb=n_pairs_sb)
            if advance_ffn_next:
                _rmsnorm_fwd_cohort(
                    c_ffn.h_outs[2 * l_ffn + 1],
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
                _fwd_attn_qkv_prep_p(
                    c_attn, gqt_r, gkt_r, l_attn, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps
                )
                _fwd_attn_qkt_p(c_attn, n_pairs_sb=n_pairs_sb)
                _fwd_attn_soft_p(c_attn, bht_r, l_attn, p, H_pad=H_pad, n_pairs_sb=n_pairs_sb)
                _fwd_attn_pv_p(c_attn, n_pairs_sb=n_pairs_sb)
                _fwd_attn_gate_p(c_attn, p, W=W, n_pairs_sb=n_pairs_sb)
            _mxu_wo(c_attn, wo_r, l_attn, compute_rpa=True)

        # Prologue: establish half-layer phase shift (`ca` finishes L0 ATTN; `cb` preps L0 wqgkv)
        if stage_idx == 0:
            _transpose_entry_cohort(x_ref, ca.h_in, W=W, sb_c=sb_c, row_off=ca.row_off)
        _rmsnorm_fwd_cohort(
            ca.h_in,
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
            _transpose_entry_cohort(x_ref, cb.h_in, W=W, sb_c=sb_c, row_off=cb.row_off)
        _rmsnorm_fwd_cohort(
            cb.h_in,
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
            _fwd_attn_qkv_prep_p(ca, gqt_r, gkt_r, 0, p, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
            _fwd_attn_qkt_p(ca, n_pairs_sb=n_pairs_sb)
            _fwd_attn_soft_p(ca, bht_r, 0, p, H_pad=H_pad, n_pairs_sb=n_pairs_sb)
            _fwd_attn_pv_p(ca, n_pairs_sb=n_pairs_sb)
            _fwd_attn_gate_p(ca, p, W=W, n_pairs_sb=n_pairs_sb)
        _mxu_wo(ca, wo_r, 0, compute_rpa=True)

        # Steady-state phase-shifted loop across all layers in stage
        for l_loc in range(stage_depth):
            has_next = l_loc + 1 < stage_depth
            _phase_ffn_attn(ca, cb, l_loc, l_loc, advance_ffn_next=has_next)
            if has_next:
                _phase_ffn_attn(cb, ca, l_loc, l_loc + 1, advance_ffn_next=True)

        # Epilogue: `cb` final FFN || `ca` final_norm, then `cb` final_norm
        last_l = stage_depth - 1
        last_h_idx = 2 * stage_depth - 1
        _rmsnorm_fwd_cohort(
            cb.h_outs[2 * last_l],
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
        if is_last:
            _rmsnorm_fwd_cohort(
                ca.h_outs[last_h_idx],
                gfin_t_r,
                None,
                enc_out,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=ca.row_off,
                rpa_buf=ca.rpa_buf,
                use_precomputed_rpa=True,
            )
        _swiglu_fwd_cohort(cb.big_t, cb.act_t, F=F, sb_c=sb_c)
        _mxu_wdn(cb, wdn_r, last_l, compute_rpa=is_last)
        if is_last:
            _rmsnorm_fwd_cohort(
                cb.h_outs[last_h_idx],
                gfin_t_r,
                None,
                enc_out,
                W=W,
                sb_c=sb_c,
                eps=eps,
                transpose_out=True,
                row_off=cb.row_off,
                rpa_buf=cb.rpa_buf,
                use_precomputed_rpa=True,
            )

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
            wqgkv_all,
            wo_all,
            wgu_all,
            wdn_all,
            gpa_t_all,
            gqt_all,
            gkt_all,
            gpf_t_all,
            bht_all,
        ]
    )
    if is_last:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if split_half:
        m_half = 512
        sb_half = 4
        for _ in range(2):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, 2, 2 * stage_depth, W, m_half), jnp.bfloat16)
            )
            out_specs.append(
                pl.BlockSpec((None, 2, 2 * stage_depth, W, m_half), lambda i: (i, 0, 0, 0, 0))
            )
        for _ in range(2):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, 2, W, m_half), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, 2, W, m_half), lambda i: (i, 0, 0, 0)))
        for _ in range(2):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, 2, stage_depth, sb_half, H_pad, 128), jnp.float32)
            )
            out_specs.append(
                pl.BlockSpec(
                    (None, 2, stage_depth, sb_half, H_pad, 128), lambda i: (i, 0, 0, 0, 0, 0)
                )
            )
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
    else:
        for _ in range(n_coh):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, 2 * stage_depth, W, m_c), jnp.bfloat16)
            )
            out_specs.append(pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, 0, 0, 0)))
        if stage_idx == 0:
            for _ in range(n_coh):
                out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
                out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
        for _ in range(n_coh):
            out_shapes.append(
                jax.ShapeDtypeStruct((n_tiles, stage_depth, sb_c, H_pad, 128), jnp.float32)
            )
            out_specs.append(
                pl.BlockSpec((None, stage_depth, sb_c, H_pad, 128), lambda i: (i, 0, 0, 0, 0))
            )
        if is_last:
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))

    scratch_list: list[Any] = []
    for _ in range(n_coh):
        scratch_list.extend(
            [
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

    k_name = (
        f"hydra_bvt_noar_d{depth}_1x{depth}_fwd"
        if stage_depth == depth
        else f"hydra_bvt_noar_d{depth}_2x3_s{stage_idx}_fwd"
    )
    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _kernel,
        name=k_name,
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


def _stage_bwd_dual512_noar_pallas(
    stage_idx: int,
    coh_act_inputs: tuple[tuple[jax.Array, ...], ...],
    dh_in_pair: tuple[jax.Array, jax.Array] | None,
    coh_lse_inputs: tuple[jax.Array, jax.Array],
    d_enc_tiled: jax.Array | None,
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
    gfin_t,
    bht_all,
    *,
    depth: int,
    stage_depth: int,
    act_layout: str,
    is_last: bool,
    H: int,
    F: int,
    eps: float,
    sb_c: int,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Dual-512 (`m_tile = 1024 = 512A + 512B`) Ping-Pong BWD Pallas kernel (`2x3L` / `1x6L` / `3x2L`).

    Base-pointer-disjoint Cohort A || Cohort B VPU || MXU interleaving across FFN BWD, 2-pair
    Attention BWD, and seamless cross-layer `l_loc -> l_loc - 1` bridges, preserving exact BF16/FP32
    math and `(ti, A)` -> `(ti, B)` `dW` summation order vs Single-512 BWD.

    Exact VMEM accounting for `5m_clean` (`D=6, W=256, F=512, H=4, sb_c=4, m_c=512, n_coh=2`):
    - `2x3L` (`stage_depth=3`, default):
      * S1 (peak): `8.69` w + `10.63` dW + `14.88` 2-coh scratch + `9.19` 2x I/O = `43.38 MiB`
      * S0:        `8.63` w + `10.50` dW + `14.88` 2-coh scratch + `8.19` 2x I/O = `42.19 MiB`
    - `1x6L` (`stage_depth=6`, opt-in):
      * S0:        `17.31` w + `21.13` dW + `14.88` 2-coh scratch + `15.38` 2x I/O = `68.69 MiB`
    - `3x2L` (`stage_depth=2`, opt-in):
      * S2 (peak): `5.81` w + `7.13` dW + `14.88` 2-coh scratch + `7.13` 2x I/O = `34.94 MiB`
    """
    assert depth == 6 and stage_depth in (2, 3, 6) and depth % stage_depth == 0
    assert act_layout in ("packed_all", "packed_stage", "unpacked")
    n_stages = depth // stage_depth
    assert 0 <= stage_idx < n_stages
    m_c = sb_c * 128
    m_tile = 2 * m_c
    n_pairs_sb = sb_c // 2
    n_pairs = H // 2
    n_slots_qk = n_pairs * n_pairs_sb
    n_coh = 2

    first_act = coh_act_inputs[0][0]
    n_tiles = first_act.shape[0]
    W = first_act.shape[-2]
    H_pad = coh_lse_inputs[0].shape[3]
    assert H % 2 == 0 and W == H * 64 and F >= W
    big_w = max(2 * F, 4 * W)

    has_fin = is_last
    is_s0 = stage_idx == 0
    n_dw_outs = 10 if has_fin else 9
    n_act_args = len(coh_act_inputs[0])

    def _load_mask_denc(c: _NoArBwdCohort, denc_r) -> None:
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

    def _run_final_norm_bwd(c: _NoArBwdCohort, denc_r, gfin_t_r, dgfin_t_acc) -> None:
        _load_mask_denc(c, denc_r)
        h_fin = c.h_acts[2 * stage_depth]
        _rmsnorm_recomp_tile(h_fin, gfin_t_r, None, None, c.rstd_buf, W=W, sb_c=sb_c, eps=eps)
        _rmsnorm_bwd_accum_tile(
            h_fin,
            gfin_t_r,
            None,
            c.dln_t,
            c.rstd_buf,
            dgfin_t_acc,
            c.dh_t_acc,
            W=W,
            sb_c=sb_c,
            init_src="zero",
        )

    def _ffn_dy_ref(c: _NoArBwdCohort, use_dh_in: bool):
        return c.dh_in if use_dh_in else c.dy_t

    def _vpu_ffn_prep(c: _NoArBwdCohort, l_loc: int, gpf_t_r, *, use_dh_in: bool) -> None:
        if not use_dh_in:
            _copy_t_tile(c.dh_t_acc, c.dy_t, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        _rmsnorm_recomp_tile(
            c.h_acts[2 * l_loc + 1], gpf_t_r, l_loc, c.ln_t, c.rstd_buf, W=W, sb_c=sb_c, eps=eps
        )

    def _mxu_ffn_fwd_dact(
        c: _NoArBwdCohort, l_loc: int, wgu_r, wdn_t_r, *, use_dh_in: bool
    ) -> None:
        dy_ref = _ffn_dy_ref(c, use_dh_in)
        c.big_a[0 : 2 * F, :] = lax.dot_general(
            wgu_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        c.dact_t[...] = lax.dot_general(
            wdn_t_r[l_loc, :, :],
            dy_ref[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_ffn_dln(c: _NoArBwdCohort, l_loc: int, wgu_t_r) -> None:
        c.dln_t[...] = lax.dot_general(
            wgu_t_r[l_loc, :, :],
            c.big_b[0 : 2 * F, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_ffn_dw(
        c: _NoArBwdCohort, l_loc: int, dwdn_acc, dwgu_t_acc, *, use_dh_in: bool
    ) -> None:
        dy_ref = _ffn_dy_ref(c, use_dh_in)
        dwdn_acc[l_loc, :, :] = dwdn_acc[l_loc, :, :] + lax.dot_general(
            dy_ref[...],
            c.act_t[...],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
        dwgu_t_acc[l_loc, :, :] = dwgu_t_acc[l_loc, :, :] + lax.dot_general(
            c.ln_t[...],
            c.big_b[0 : 2 * F, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _vpu_ffn_ln_bwd(
        c: _NoArBwdCohort, l_loc: int, gpf_t_r, dgpf_t_acc, *, use_dh_in: bool
    ) -> None:
        _rmsnorm_bwd_accum_tile(
            c.h_acts[2 * l_loc + 1],
            gpf_t_r,
            l_loc,
            c.dln_t,
            c.rstd_buf,
            dgpf_t_acc,
            c.dh_t_acc,
            W=W,
            sb_c=sb_c,
            init_src=c.dh_in if use_dh_in else None,
        )

    def _vpu_attn_prep(c: _NoArBwdCohort, l_loc: int, gpa_t_r) -> None:
        _copy_t_tile(c.dh_t_acc, c.dy_t, W=W, sb_c=sb_c, cast_dtype=jnp.bfloat16)
        _rmsnorm_recomp_tile(
            c.h_acts[2 * l_loc], gpa_t_r, l_loc, c.ln_t, c.rstd_buf, W=W, sb_c=sb_c, eps=eps
        )

    def _mxu_attn_fwd_dog(c: _NoArBwdCohort, l_loc: int, wqgkv_r, wo_t_r) -> None:
        c.big_a[0 : 4 * W, :] = lax.dot_general(
            wqgkv_r[l_loc, :, :],
            c.ln_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)
        c.dact_t[0:W, :] = lax.dot_general(
            wo_t_r[l_loc, :, :],
            c.dy_t[...],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ).astype(jnp.bfloat16)

    def _mxu_attn_dwo(c: _NoArBwdCohort, l_loc: int, dwo_acc) -> None:
        dwo_acc[l_loc, :, :] = dwo_acc[l_loc, :, :] + lax.dot_general(
            c.dy_t[...],
            c.act_t[0:W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_attn_dln(c: _NoArBwdCohort, l_loc: int, wqgkv_t_r) -> None:
        c.dln_t[...] = lax.dot_general(
            wqgkv_t_r[l_loc, :, :],
            c.big_b[0 : 4 * W, :],
            (((1,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _mxu_attn_dwqgkv(c: _NoArBwdCohort, l_loc: int, dwqgkv_t_acc) -> None:
        dwqgkv_t_acc[l_loc, :, :] = dwqgkv_t_acc[l_loc, :, :] + lax.dot_general(
            c.ln_t[...],
            c.big_b[0 : 4 * W, :],
            (((1,), (1,)), ((), ())),
            preferred_element_type=jnp.float32,
        )

    def _vpu_attn_ln_bwd(
        c: _NoArBwdCohort,
        l_loc: int,
        gpa_t_r,
        dgpa_t_acc,
        dh0_out,
        *,
        is_stage_exit: bool,
    ) -> None:
        _rmsnorm_bwd_accum_tile(
            c.h_acts[2 * l_loc],
            gpa_t_r,
            l_loc,
            c.dln_t,
            c.rstd_buf,
            dgpa_t_acc,
            c.dh_t_acc,
            W=W,
            sb_c=sb_c,
            init_src=None,
            out_bf16=c.dh_out if (is_stage_exit and not is_s0) else None,
            transpose_out=dh0_out if (is_stage_exit and is_s0) else None,
            row_off=c.row_off,
        )

    def _bwd_kernel(*args):
        pos = 0
        # 1. Per-cohort streaming activation inputs + dh_in + LSE + d_enc
        raw_acts_per_coh = []
        for _ in range(n_coh):
            raw_acts_per_coh.append(tuple(args[pos : pos + n_act_args]))
            pos += n_act_args
        if not has_fin:
            dh_in_refs: tuple[Any, ...] = tuple(args[pos : pos + n_coh])
            pos += n_coh
        else:
            dh_in_refs = (None, None)
        lse_per_coh = tuple(args[pos : pos + n_coh])
        pos += n_coh
        if has_fin:
            denc_r = args[pos]
            pos += 1
        else:
            denc_r = None

        # 2. `stage_depth`-layer weights
        wqgkv_r, wqgkv_t_r, wo_t_r, wgu_r, wgu_t_r, wdn_t_r = args[pos : pos + 6]
        pos += 6
        gpa_t_r, gqt_r, gkt_r, gpf_t_r = args[pos : pos + 4]
        pos += 4
        bht_r = args[pos]
        pos += 1
        if has_fin:
            gfin_t_r = args[pos]
            pos += 1
        else:
            gfin_t_r = None

        # 3. Streaming gradient output(s) + HBM dW outputs
        if is_s0:
            dh0_out = args[pos]
            pos += 1
            dh_out_refs: tuple[Any, ...] = (None, None)
        else:
            dh0_out = None
            dh_out_refs = tuple(args[pos : pos + n_coh])
            pos += n_coh

        dw_outs = tuple(args[pos : pos + n_dw_outs])
        pos += n_dw_outs

        # 4. Shared `stage_depth`-layer FP32 dW accumulators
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
                dssum_acc,
            ) = dw_accs
            dgfin_t_acc = None

        # 5. Base-pointer-disjoint per-cohort workspace scratch
        cohorts: list[_NoArBwdCohort] = []
        for ci in range(n_coh):
            raw_a = raw_acts_per_coh[ci]
            if act_layout == "packed_all":
                h_blk = raw_a[0]
                if has_fin:
                    h_slots = (*(h_blk.at[k] for k in range(2 * stage_depth)), raw_a[1])
                else:
                    h_slots = tuple(h_blk.at[k] for k in range(2 * stage_depth))
            elif act_layout == "packed_stage":
                if has_fin:
                    h_first, h_blk = raw_a[0], raw_a[1]
                    h_slots = (h_first, *(h_blk.at[k] for k in range(2 * stage_depth)))
                else:
                    h_blk = raw_a[0]
                    h_slots = tuple(h_blk.at[k] for k in range(2 * stage_depth))
            else:
                h_slots = raw_a

            dh_t_acc, rstd_buf, ln_t, dy_t, dln_t = args[pos : pos + 5]
            pos += 5
            big_a, big_b, act_t, dact_t = args[pos : pos + 4]
            pos += 4
            q_mat, k_mat, v_mat, do_mat, s_buf, dv_buf, pT_buf, r_buf, D_buf = args[pos : pos + 9]
            pos += 9
            cohorts.append(
                _NoArBwdCohort(
                    h_acts=h_slots,
                    lse_r=lse_per_coh[ci],
                    dh_in=dh_in_refs[ci],
                    dh_out=dh_out_refs[ci],
                    row_off=ci * m_c,
                    dh_t_acc=dh_t_acc,
                    rstd_buf=rstd_buf,
                    ln_t=ln_t,
                    dy_t=dy_t,
                    dln_t=dln_t,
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
            # Zero per-layer to keep peak VREG pressure bounded even for 1x6L BWD
            z_wq = jnp.zeros((W, 4 * W), dtype=jnp.float32)
            z_wo = jnp.zeros((W, W), dtype=jnp.float32)
            z_wg = jnp.zeros((W, 2 * F), dtype=jnp.float32)
            z_wd = jnp.zeros((W, F), dtype=jnp.float32)
            z_g = jnp.zeros((W, 128), dtype=jnp.float32)
            z_ds = jnp.zeros((H, 128, 128), dtype=jnp.float32)
            for l_i in range(stage_depth):
                dwqgkv_t_acc[l_i, :, :] = z_wq
                dwo_acc[l_i, :, :] = z_wo
                dwgu_t_acc[l_i, :, :] = z_wg
                dwdn_acc[l_i, :, :] = z_wd
                dgpa_t_acc[l_i, :, :] = z_g
                dgqt_acc[l_i, :, :] = z_g
                dgkt_acc[l_i, :, :] = z_g
                dgpf_t_acc[l_i, :, :] = z_g
                dssum_acc[l_i, :, :, :] = z_ds
            if has_fin:
                dgfin_t_acc[...] = z_g
            for c in cohorts:
                _init_paired_2sb_zeros(c.q_mat, c.k_mat, c.v_mat, c.do_mat, n_slots_qk, n_pairs_sb)

        ca, cb = cohorts[0], cohorts[1]
        l_top = stage_depth - 1
        top_use_dh_in = not has_fin

        # Stage prologue: VPU(A) -> MXU(A) || VPU(B)
        if has_fin:
            _run_final_norm_bwd(ca, denc_r, gfin_t_r, dgfin_t_acc)
        _vpu_ffn_prep(ca, l_top, gpf_t_r, use_dh_in=top_use_dh_in)
        _mxu_ffn_fwd_dact(ca, l_top, wgu_r, wdn_t_r, use_dh_in=top_use_dh_in)
        if has_fin:
            _run_final_norm_bwd(cb, denc_r, gfin_t_r, dgfin_t_acc)
        _vpu_ffn_prep(cb, l_top, gpf_t_r, use_dh_in=top_use_dh_in)

        # Seamless reverse layer loop (`l_top .. 0`) with 100% VPU || MXU ping-pong
        for l_loc in range(l_top, -1, -1):
            use_dh_in = (l_loc == l_top) and (not has_fin)
            is_stage_exit = l_loc == 0

            # Step 1: MXU(B) FFN fwd+dact || VPU(A) SwiGLU bwd
            _mxu_ffn_fwd_dact(cb, l_loc, wgu_r, wdn_t_r, use_dh_in=use_dh_in)
            _swiglu_bwd_cohort(ca.big_a, ca.dact_t, ca.act_t, ca.big_b, F=F, sb_c=sb_c)

            # Step 2: MXU(A) FFN dln + dwdn + dwgu_t || VPU(B) SwiGLU bwd
            _mxu_ffn_dln(ca, l_loc, wgu_t_r)
            _mxu_ffn_dw(ca, l_loc, dwdn_acc, dwgu_t_acc, use_dh_in=use_dh_in)
            _swiglu_bwd_cohort(cb.big_a, cb.dact_t, cb.act_t, cb.big_b, F=F, sb_c=sb_c)

            # Step 3: MXU(B) FFN dln || VPU(A) FFN RMSNorm bwd
            _mxu_ffn_dln(cb, l_loc, wgu_t_r)
            _vpu_ffn_ln_bwd(ca, l_loc, gpf_t_r, dgpf_t_acc, use_dh_in=use_dh_in)

            # Step 4: MXU(B) FFN dwdn + dwgu_t || VPU(A) ATTN prep + VPU(B) FFN RMSNorm bwd
            _mxu_ffn_dw(cb, l_loc, dwdn_acc, dwgu_t_acc, use_dh_in=use_dh_in)
            _vpu_attn_prep(ca, l_loc, gpa_t_r)
            _vpu_ffn_ln_bwd(cb, l_loc, gpf_t_r, dgpf_t_acc, use_dh_in=use_dh_in)

            # Step 5: MXU(A) ATTN wqgkv + wo_t || VPU(B) ATTN prep
            _mxu_attn_fwd_dog(ca, l_loc, wqgkv_r, wo_t_r)
            _vpu_attn_prep(cb, l_loc, gpa_t_r)

            # Step 6: MXU(B) ATTN wqgkv + wo_t || VPU(A) QK-norm all n_pairs
            _mxu_attn_fwd_dog(cb, l_loc, wqgkv_r, wo_t_r)
            for p in range(n_pairs):
                _bwd_dual_p_qk(ca, p, l_loc, gqt_r, gkt_r, W=W, n_pairs_sb=n_pairs_sb, eps=eps)

            # Step 7: Head-pair Attention ping-pong (A || B) + overlapped dwo(A) & dwo(B)
            for p in range(n_pairs):
                _bwd_dual_p_qkt(ca, p, n_pairs_sb=n_pairs_sb)
                if p > 0:
                    _bwd_dual_p_qknb(
                        cb,
                        p - 1,
                        l_loc,
                        gqt_r,
                        gkt_r,
                        dgqt_acc,
                        dgkt_acc,
                        W=W,
                        n_pairs_sb=n_pairs_sb,
                    )
                _bwd_dual_p_qk(cb, p, l_loc, gqt_r, gkt_r, W=W, n_pairs_sb=n_pairs_sb, eps=eps)
                _bwd_dual_p_qkt(cb, p, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_softv(ca, p, l_loc, bht_r, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_pv(ca, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_softv(cb, p, l_loc, bht_r, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_pv(cb, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_gate(ca, p, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dvdp(ca, n_pairs_sb=n_pairs_sb)
                if p == n_pairs - 1:
                    _mxu_attn_dwo(ca, l_loc, dwo_acc)
                _bwd_dual_p_gate(cb, p, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dvdp(cb, n_pairs_sb=n_pairs_sb)
                if p == n_pairs - 1:
                    _mxu_attn_dwo(cb, l_loc, dwo_acc)
                _bwd_dual_p_ds(ca, p, l_loc, dssum_acc, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dqdk(ca, p, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_ds(cb, p, l_loc, dssum_acc, W=W, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_dqdk(cb, p, n_pairs_sb=n_pairs_sb)
                _bwd_dual_p_qknb(
                    ca, p, l_loc, gqt_r, gkt_r, dgqt_acc, dgkt_acc, W=W, n_pairs_sb=n_pairs_sb
                )

            # Step 8: ATTN epilogue + seamless cross-layer bridge (`l_loc -> l_loc - 1`)
            _mxu_attn_dln(ca, l_loc, wqgkv_t_r)
            _bwd_dual_p_qknb(
                cb,
                n_pairs - 1,
                l_loc,
                gqt_r,
                gkt_r,
                dgqt_acc,
                dgkt_acc,
                W=W,
                n_pairs_sb=n_pairs_sb,
            )
            _mxu_attn_dwqgkv(ca, l_loc, dwqgkv_t_acc)
            _mxu_attn_dln(cb, l_loc, wqgkv_t_r)
            _vpu_attn_ln_bwd(ca, l_loc, gpa_t_r, dgpa_t_acc, dh0_out, is_stage_exit=is_stage_exit)
            _mxu_attn_dwqgkv(cb, l_loc, dwqgkv_t_acc)
            if not is_stage_exit:
                l_next = l_loc - 1
                # Overlap VPU(A) next-layer FFN prep behind MXU(B) dwqgkv, then MXU(A) behind VPU(B)
                _vpu_ffn_prep(ca, l_next, gpf_t_r, use_dh_in=False)
                _mxu_ffn_fwd_dact(ca, l_next, wgu_r, wdn_t_r, use_dh_in=False)
                _vpu_attn_ln_bwd(cb, l_loc, gpa_t_r, dgpa_t_acc, dh0_out, is_stage_exit=False)
                _vpu_ffn_prep(cb, l_next, gpf_t_r, use_dh_in=False)
            else:
                _vpu_attn_ln_bwd(cb, l_loc, gpa_t_r, dgpa_t_acc, dh0_out, is_stage_exit=True)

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
        raw_a = coh_act_inputs[ci]
        if act_layout == "packed_all":
            in_specs.append(
                pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, stage_idx, 0, 0))
            )
            call_args.append(raw_a[0])
            if has_fin:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
                call_args.append(raw_a[1])
        elif act_layout == "packed_stage":
            if has_fin:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
                call_args.append(raw_a[0])
                in_specs.append(
                    pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, 0, 0, 0))
                )
                call_args.append(raw_a[1])
            else:
                in_specs.append(
                    pl.BlockSpec((None, 2 * stage_depth, W, m_c), lambda i: (i, 0, 0, 0))
                )
                call_args.append(raw_a[0])
        else:
            for arr in raw_a:
                in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
                call_args.append(arr)

    if not has_fin:
        assert dh_in_pair is not None
        for arr in dh_in_pair:
            in_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))
            call_args.append(arr)

    lse_stage_idx = stage_idx if act_layout == "packed_all" else 0
    for ci in range(n_coh):
        in_specs.append(
            pl.BlockSpec(
                (None, stage_depth, sb_c, H_pad, 128), lambda i: (i, lse_stage_idx, 0, 0, 0)
            )
        )
        call_args.append(coh_lse_inputs[ci])

    if has_fin:
        assert d_enc_tiled is not None
        in_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
        call_args.append(d_enc_tiled)

    in_specs.extend(
        [
            pl.BlockSpec((stage_depth, 4 * W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 4 * W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, 2 * F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 2 * F), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, F, W), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, W, 128), lambda i: (stage_idx, 0, 0)),
            pl.BlockSpec((stage_depth, H, 128, 128), lambda i: (stage_idx, 0, 0, 0)),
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
            bht_all,
        ]
    )
    if has_fin:
        in_specs.append(pl.BlockSpec((W, 128), lambda i: (0, 0)))
        call_args.append(gfin_t)

    out_shapes: list[Any] = []
    out_specs: list[Any] = []
    if is_s0:
        out_shapes.append(jax.ShapeDtypeStruct((n_tiles, m_tile, W), jnp.bfloat16))
        out_specs.append(pl.BlockSpec((None, m_tile, W), lambda i: (i, 0, 0)))
    else:
        for _ in range(n_coh):
            out_shapes.append(jax.ShapeDtypeStruct((n_tiles, W, m_c), jnp.bfloat16))
            out_specs.append(pl.BlockSpec((None, W, m_c), lambda i: (i, 0, 0)))

    dw_shape_list = [
        (stage_depth, W, 4 * W),
        (stage_depth, W, W),
        (stage_depth, W, 2 * F),
        (stage_depth, W, F),
        (stage_depth, W, 128),
        (stage_depth, W, 128),
        (stage_depth, W, 128),
        (stage_depth, W, 128),
    ]
    if has_fin:
        dw_shape_list.append((W, 128))
    dw_shape_list.append((stage_depth, H, 128, 128))

    for shp in dw_shape_list:
        out_shapes.append(jax.ShapeDtypeStruct(shp, jnp.float32))
        out_specs.append(pl.BlockSpec(memory_space=pltpu.HBM))

    scratch_list: list[Any] = [pltpu.VMEM(shp, jnp.float32) for shp in dw_shape_list]
    for _ in range(n_coh):
        scratch_list.extend(
            [
                pltpu.VMEM((W, m_c), jnp.float32),  # dh_t_acc
                pltpu.VMEM((2, 8, m_c), jnp.float32),  # rstd_buf
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # ln_t
                pltpu.VMEM((W, m_c), jnp.bfloat16),  # dy_t
                pltpu.VMEM((W, m_c), jnp.float32),  # dln_t
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_a
                pltpu.VMEM((big_w, m_c), jnp.bfloat16),  # big_b
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # act_t
                pltpu.VMEM((F, m_c), jnp.bfloat16),  # dact_t
                pltpu.VMEM((n_slots_qk, 256, 256), jnp.bfloat16),  # q_mat
                pltpu.VMEM((n_slots_qk, 256, 256), jnp.bfloat16),  # k_mat
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # v_mat
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # do_mat
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # s_buf
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.float32),  # dv_buf
                pltpu.VMEM((n_pairs_sb, 256, 256), jnp.bfloat16),  # pT_buf
                pltpu.VMEM((n_slots_qk, 64, 128), jnp.float32),  # r_buf
                pltpu.VMEM((n_pairs_sb, 32, 128), jnp.float32),  # D_buf
            ]
        )
    scratch_list.append(pltpu.SemaphoreType.DMA((n_dw_outs,)))

    if stage_depth == depth:
        k_name = f"hydra_bvt_noar_d{depth}_1x{depth}_dual512_bwd"
    elif stage_depth == 3:
        k_name = f"hydra_bvt_noar_d{depth}_2x3_s{stage_idx}_dual512_bwd"
    else:
        k_name = f"hydra_bvt_noar_d{depth}_s{stage_idx}_dual512_bwd"

    interpret_arg = pltpu.InterpretParams(detect_races=True) if interpret else False
    return pl.pallas_call(
        _bwd_kernel,
        name=k_name,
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


def make_backbone_mini_noar_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    dual512_bwd: bool | None = None,
    fwd_stage_depth: int | None = None,
    bwd_stage_depth: int | None = None,
    fwd_dual1024: bool | None = None,
):
    """Build dedicated `D in (4, 6), enable_attn_res=False` vertical VMEM training operator."""
    et_arr = np.asarray(edge_type_39, dtype=np.int32)
    use_dual_bwd_cfg, fwd_sd_cfg, bwd_sd_cfg = _resolve_dual512_bwd_plan(
        dual512_bwd, fwd_stage_depth, bwd_stage_depth
    )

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
        gfin_bf,
        bht,
        depth: int,
        H: int,
        F: int,
        eps: float,
    ):
        n_sb_orig, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_tile = sb_per_tile * 128
        n_tiles = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            r0_bf = jnp.pad(r0_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0))

        use_packed_fwd = (
            use_dual_bwd_cfg
            and _supports_dual512_bwd_shape(depth, W, F, H, dual)
            and fwd_sd_cfg in (3, 6)
        )
        if use_packed_fwd:
            if fwd_sd_cfg == 6:
                use_d1024 = (
                    _use_fwd_dual1024(fwd_dual1024) and n_sb_orig >= 16 and (n_sb_orig % 16 == 0)
                )
                if use_d1024:
                    n_tiles_d1024 = n_sb_orig // 16
                    r0_tiled = r0_bf.reshape(n_tiles_d1024, 2048, W)
                    out = _stage_fwd_packed_noar_pallas(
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
                        bht,
                        gfin_bf,
                        depth=depth,
                        stage_depth=6,
                        is_last=True,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=8,
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    # Zero-copy bitcast `(n_tiles_d1024, 2, ...)` -> `(n_tiles_bwd, ...)`
                    n_tiles_bwd = n_tiles_d1024 * 2
                    H_pad = ((H + 7) // 8) * 8
                    h_all_a = out[0].reshape(n_tiles_bwd, 12, W, 512)
                    h_all_b = out[1].reshape(n_tiles_bwd, 12, W, 512)
                    h_fin_a = out[2].reshape(n_tiles_bwd, W, 512)
                    h_fin_b = out[3].reshape(n_tiles_bwd, W, 512)
                    lse_a = out[4].reshape(n_tiles_bwd, 6, 4, H_pad, 128)
                    lse_b = out[5].reshape(n_tiles_bwd, 6, 4, H_pad, 128)
                    saved_acts: Any = ((h_all_a, h_fin_a), (h_all_b, h_fin_b))
                    saved_lses: Any = ((lse_a,), (lse_b,))
                    enc_tiled = out[6]
                else:
                    r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)
                    out = _stage_fwd_packed_noar_pallas(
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
                        bht,
                        gfin_bf,
                        depth=depth,
                        stage_depth=6,
                        is_last=True,
                        H=H,
                        F=F,
                        eps=eps,
                        sb_c=sb_c,
                        interpret=interpret,
                        lp_scheduler=lp_scheduler,
                    )
                    # (h_all_a, h_all_b, h_fin_a, h_fin_b, lse_a, lse_b, enc_tiled)
                    saved_acts = ((out[0], out[2]), (out[1], out[3]))
                    saved_lses = ((out[4],), (out[5],))
                    enc_tiled = out[6]
            else:
                r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)
                out0 = _stage_fwd_packed_noar_pallas(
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
                    bht,
                    None,
                    depth=depth,
                    stage_depth=3,
                    is_last=False,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                # out0: (h_s0_a, h_s0_b, h6_a, h6_b, lse_s0_a, lse_s0_b)
                out1 = _stage_fwd_packed_noar_pallas(
                    1,
                    (out0[2], out0[3]),
                    wq,
                    wo,
                    wg,
                    wd,
                    gpa_t,
                    gq_t,
                    gk_t,
                    gpf_t,
                    bht,
                    gfin_bf,
                    depth=depth,
                    stage_depth=3,
                    is_last=True,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                # out1: (h_s1_a, h_s1_b, lse_s1_a, lse_s1_b, enc_tiled)
                saved_acts = ((out0[0], out0[2], out1[0]), (out0[1], out0[3], out1[1]))
                saved_lses = ((out0[4], out1[2]), (out0[5], out1[3]))
                enc_tiled = out1[4]

            enc_sb = enc_tiled.reshape(n_sb_pad, 128, W)
            if pad_sb > 0:
                enc_sb = enc_sb[:n_sb_orig]
            return enc_sb, saved_acts, saved_lses

        r0_tiled = r0_bf.reshape(n_tiles, m_tile, W)

        n_stages = depth // 2
        acts_per_coh: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        lses_per_coh: list[list[jax.Array]] = [[] for _ in range(n_coh)]
        cur_inputs: tuple[jax.Array, ...] = (r0_tiled,)
        enc_tiled = None

        for stage_idx in range(n_stages):
            is_last = stage_idx == n_stages - 1
            out = _stage_fwd_2l_noar_pallas(
                stage_idx,
                cur_inputs,
                wq,
                wo,
                wg,
                wd,
                gpa_t,
                gq_t,
                gk_t,
                gpf_t,
                bht,
                gfin_bf if is_last else None,
                depth=depth,
                is_last=is_last,
                H=H,
                F=F,
                eps=eps,
                sb_c=sb_c,
                dual=dual,
                interpret=interpret,
                lp_scheduler=lp_scheduler,
            )
            pos = 0
            if stage_idx == 0:
                for ci in range(n_coh):
                    acts_per_coh[ci].append(out[pos])
                    pos += 1
            for ci in range(n_coh):
                acts_per_coh[ci].extend(out[pos : pos + 4])
                pos += 4
            for ci in range(n_coh):
                lses_per_coh[ci].append(out[pos])
                pos += 1
            if is_last:
                enc_tiled = out[pos]
                pos += 1
            assert pos == len(out)
            if not is_last:
                cur_inputs = tuple(acts_per_coh[ci][-1] for ci in range(n_coh))

        assert enc_tiled is not None
        saved_acts = tuple(tuple(a) for a in acts_per_coh)
        saved_lses = tuple(tuple(lse) for lse in lses_per_coh)
        enc_sb = enc_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            enc_sb = enc_sb[:n_sb_orig]
        return enc_sb, saved_acts, saved_lses

    @partial(jax.custom_vjp, nondiff_argnums=(15, 16, 17, 18))
    def _vert_noar_op(
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN)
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
        gfin_t,
        bht_all,
        depth: int,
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
            gfin_t.astype(jnp.bfloat16),
            bht_all.astype(jnp.float32),
            depth,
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
        gfin_t,
        bht_all,
        depth,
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
        gfin_bf = gfin_t.astype(jnp.bfloat16)
        bht = bht_all.astype(jnp.float32)

        enc_sb, saved_acts, saved_lses = _run_fwd_stages(
            r0_sb, wq, wo, wg, wd, gpa_t, gq_t, gk_t, gpf_t, gfin_bf, bht, depth, H, F, eps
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
            gfin_bf,
            bht,
            dt_carriers,
        )
        return enc_sb, res

    def _bwd(depth, H, F, eps, res, d_enc_sb):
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
            gfin_bf,
            bht,
            dt_carriers,
        ) = res
        n_sb_orig, sb_len, W = d_enc_sb.shape
        assert sb_len == 128 and n_sb_orig % 2 == 0
        dual, sb_c, sb_per_tile, pad_sb, n_sb_pad = _resolve_tiling(n_sb_orig, W)
        m_c = sb_c * 128
        m_tile = sb_per_tile * 128
        n_tiles_fwd = n_sb_pad // sb_per_tile
        n_coh = 2 if dual else 1

        d_enc_bf = d_enc_sb if d_enc_sb.dtype == jnp.bfloat16 else d_enc_sb.astype(jnp.bfloat16)
        if pad_sb > 0:
            d_enc_bf = jnp.pad(
                d_enc_bf, ((0, pad_sb), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0)
            )

        dw_by_stage: dict[int, tuple[jax.Array, ...]] = {}
        dgfin_t: jax.Array | None = None
        dh0_tiled: jax.Array | None = None

        use_dual_bwd = use_dual_bwd_cfg and _supports_dual512_bwd_shape(depth, W, F, H, dual)
        if use_dual_bwd:
            bwd_sd = bwd_sd_cfg
            n_stages = depth // bwd_sd
            act_layout = (
                "packed_all"
                if fwd_sd_cfg == 6
                else ("packed_stage" if fwd_sd_cfg == 3 else "unpacked")
            )
            d_enc_tiled = d_enc_bf.reshape(n_tiles_fwd, m_tile, W)
            dh_carry_pair: tuple[jax.Array, jax.Array] | None = None

            for stg_idx in range(n_stages - 1, -1, -1):
                is_last = stg_idx == n_stages - 1
                if act_layout == "packed_all":
                    coh_acts_d: tuple[tuple[jax.Array, ...], ...] = tuple(
                        (saved_acts[ci][0], saved_acts[ci][1]) if is_last else (saved_acts[ci][0],)
                        for ci in range(2)
                    )
                    coh_lses_d: tuple[jax.Array, jax.Array] = (
                        saved_lses[0][0],
                        saved_lses[1][0],
                    )
                elif act_layout == "packed_stage":
                    coh_acts_d = tuple(
                        (saved_acts[ci][1], saved_acts[ci][2]) if is_last else (saved_acts[ci][0],)
                        for ci in range(2)
                    )
                    coh_lses_d = (saved_lses[0][stg_idx], saved_lses[1][stg_idx])
                else:
                    base_h = 4 * stg_idx
                    act_idxs = (
                        (base_h, base_h + 1, base_h + 2, base_h + 3, base_h + 4)
                        if is_last
                        else (base_h, base_h + 1, base_h + 2, base_h + 3)
                    )
                    coh_acts_d = tuple(
                        tuple(saved_acts[ci][k] for k in act_idxs) for ci in range(2)
                    )
                    coh_lses_d = (saved_lses[0][stg_idx], saved_lses[1][stg_idx])

                res_s = _stage_bwd_dual512_noar_pallas(
                    stg_idx,
                    coh_acts_d,
                    None if is_last else dh_carry_pair,
                    coh_lses_d,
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
                    gfin_bf if is_last else None,
                    bht,
                    depth=depth,
                    stage_depth=bwd_sd,
                    act_layout=act_layout,
                    is_last=is_last,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                if stg_idx == 0:
                    dh0_tiled = res_s[0]
                    dw_s = res_s[1:]
                else:
                    dh_carry_pair = (res_s[0], res_s[1])
                    dw_s = res_s[2:]
                if is_last:
                    dgfin_t = dw_s[8]
                    dw_by_stage[stg_idx] = (*dw_s[:8], dw_s[9])
                else:
                    dw_by_stage[stg_idx] = dw_s
        else:
            n_stages = depth // 2
            d_enc_tiled = (
                d_enc_bf.reshape(n_tiles_fwd, 2, m_c, W)
                if dual
                else d_enc_bf.reshape(n_tiles_fwd, m_c, W)
            )
            dh_carry: jax.Array | None = None

            for stg_idx in range(n_stages - 1, -1, -1):
                is_last = stg_idx == n_stages - 1
                base_h = 4 * stg_idx
                act_idxs = (
                    (base_h, base_h + 1, base_h + 2, base_h + 3, base_h + 4)
                    if is_last
                    else (base_h, base_h + 1, base_h + 2, base_h + 3)
                )
                coh_acts = tuple(tuple(saved_acts[ci][k] for k in act_idxs) for ci in range(n_coh))
                coh_lses = tuple(saved_lses[ci][stg_idx] for ci in range(n_coh))
                res_s = _stage_bwd_2l_noar_pallas(
                    stg_idx,
                    coh_acts,
                    None if is_last else dh_carry,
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
                    gfin_bf if is_last else None,
                    bht,
                    depth=depth,
                    is_last=is_last,
                    H=H,
                    F=F,
                    eps=eps,
                    sb_c=sb_c,
                    dual=dual,
                    interpret=interpret,
                    lp_scheduler=lp_scheduler,
                )
                if stg_idx == 0:
                    dh0_tiled = res_s[0]
                else:
                    dh_carry = res_s[0]
                dw_s = res_s[1:]
                if is_last:
                    # (dwqgkv_t, dwo, dwgu_t, dwdn, dgpa_t, dgqt, dgkt, dgpf_t, dgfin_t, dssum)
                    dgfin_t = dw_s[8]
                    dw_by_stage[stg_idx] = (*dw_s[:8], dw_s[9])
                else:
                    dw_by_stage[stg_idx] = dw_s

        assert dh0_tiled is not None and dgfin_t is not None
        dr0_sb = dh0_tiled.reshape(n_sb_pad, 128, W)
        if pad_sb > 0:
            dr0_sb = dr0_sb[:n_sb_orig]

        z_wq = jnp.zeros((depth, 4 * W, W), dtype=jnp.float32)
        z_wot = jnp.zeros((depth, W, W), dtype=jnp.float32)
        z_wg = jnp.zeros((depth, 2 * F, W), dtype=jnp.float32)
        z_wdt = jnp.zeros((depth, F, W), dtype=jnp.float32)

        def _cat_stages(idx: int) -> jax.Array:
            if n_stages == 1:
                return dw_by_stage[0][idx]
            return jnp.concatenate([dw_by_stage[s][idx] for s in range(n_stages)], axis=0)

        raw_grads = (
            dr0_sb,
            z_wq,
            _cat_stages(0),
            _cat_stages(1),
            z_wot,
            z_wg,
            _cat_stages(2),
            _cat_stages(3),
            z_wdt,
            _cat_stages(4),
            _cat_stages(5),
            _cat_stages(6),
            _cat_stages(7),
            dgfin_t,
            _cat_stages(8),
        )
        return tuple(g.astype(dt.dtype) for g, dt in zip(raw_grads, dt_carriers))

    _vert_noar_op.defvjp(_fwd, _bwd)

    def _run_prestacked_sb(
        stacked_w: StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        r0_sb: jax.Array,  # [n_sb, 128, W] bf16 (n_sb EVEN)
    ) -> jax.Array:
        """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` zero-AttnRes training backbone."""
        assert (
            cfg.depth in (4, 6)
            and cfg.rec_loops == 1
            and (not cfg.enable_attn_res)
            and cfg.enable_graph_bias
        )
        n_sb, sb_len, W = r0_sb.shape
        assert sb_len == 128 and n_sb % 2 == 0 and W % 128 == 0
        H = cfg.heads
        F = cfg.ff_dim
        assert F % 128 == 0
        assert H % 2 == 0, f"Expected even heads H for dual-head pairing, got H={H}"
        assert W == H * 64, f"Expected head_dim == 64 (W == H * 64), got W={W}, H={H}"
        assert F >= W, f"Expected ff_dim F >= W (unified act_t/ag_t), got F={F}, W={W}"
        eps = cfg.rms_eps
        return _vert_noar_op(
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
            stacked_w.gfin_t,
            stacked_w.bht_all,
            cfg.depth,
            H,
            F,
            eps,
        )

    def _run_prestacked(
        stacked_w: StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        res_0: jax.Array,  # [B, 39, W] bf16
    ) -> jax.Array:
        B, S, W = res_0.shape
        assert S == 39
        align_sb = (8 if B >= 24 else (4 if B >= 12 else 2)) if _allow_dual_512(W) else 2
        r0_sb, n_sb, _ = _pack_games_3_typed(res_0, align_sb=align_sb)
        enc_sb = _run_prestacked_sb(stacked_w, cfg, r0_sb)
        return unpack_games_3_3d(enc_sb, n_sb, B)

    def _stack_bound(
        params: dict[str, jax.Array], cfg: V72ModelConfig | None = None
    ) -> StackedMiniNoArBackboneWeights:
        return pack_mini_backbone_train_weights(params, edge_type_39=et_arr, cfg=cfg)

    def _unstack_bound(dw_stacked: StackedMiniNoArBackboneWeights) -> dict[str, jax.Array]:
        return unpack_mini_backbone_train_grads(dw_stacked, edge_type_39=et_arr)

    def _backbone_mini_fn(
        params: dict[str, jax.Array] | StackedMiniNoArBackboneWeights,
        cfg: V72ModelConfig,
        res_0: jax.Array,
    ) -> jax.Array:
        if isinstance(params, StackedMiniNoArBackboneWeights):
            return _run_prestacked(params, cfg, res_0)
        pre = params.get("_stacked_backbone_w") if isinstance(params, dict) else None
        if isinstance(pre, StackedMiniNoArBackboneWeights):
            return _run_prestacked(pre, cfg, res_0)
        return _run_prestacked(_stack_bound(params, cfg), cfg, res_0)

    _backbone_mini_fn.prestacked = _run_prestacked  # type: ignore[attr-defined]
    _backbone_mini_fn.prestacked_sb = _run_prestacked_sb  # type: ignore[attr-defined]
    _backbone_mini_fn.stack_weights = _stack_bound  # type: ignore[attr-defined]
    _backbone_mini_fn.unstack_dweights = _unstack_bound  # type: ignore[attr-defined]
    return _backbone_mini_fn


_CACHED_MINI_BVT_OPS: dict[tuple[bytes, bool, bool | None, bool, int, int, bool], Any] = {}


def _get_cached_mini_bvt_op(
    edge_type_39: np.ndarray | None,
    *,
    interpret: bool,
    lp_scheduler: bool | None,
    dual512_bwd: bool | None = None,
    fwd_stage_depth: int | None = None,
    bwd_stage_depth: int | None = None,
    fwd_dual1024: bool | None = None,
):
    et = (
        build_edge_type_39x39()
        if edge_type_39 is None
        else np.asarray(edge_type_39, dtype=np.int32)
    )
    use_dual, fwd_sd, bwd_sd = _resolve_dual512_bwd_plan(
        dual512_bwd, fwd_stage_depth, bwd_stage_depth
    )
    use_d1024 = _use_fwd_dual1024(fwd_dual1024)
    key = (et.tobytes(), bool(interpret), lp_scheduler, use_dual, fwd_sd, bwd_sd, use_d1024)
    op = _CACHED_MINI_BVT_OPS.get(key)
    if op is None:
        op = make_backbone_mini_noar_op(
            et,
            interpret=interpret,
            lp_scheduler=lp_scheduler,
            dual512_bwd=use_dual,
            fwd_stage_depth=fwd_sd,
            bwd_stage_depth=bwd_sd,
            fwd_dual1024=use_d1024,
        )
        _CACHED_MINI_BVT_OPS[key] = op
    return op


def backbone_mini_noar_prestacked(
    stacked_w: StackedMiniNoArBackboneWeights,
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    dual512_bwd: bool | None = None,
    fwd_stage_depth: int | None = None,
    bwd_stage_depth: int | None = None,
    fwd_dual1024: bool | None = None,
) -> jax.Array:
    """Pre-stacked `D in (4, 6), AR=OFF` training backbone entrypoint (`[B, 39, W] -> [B, 39, W]`)."""
    if op is not None:
        return op.prestacked(stacked_w, cfg, res_0)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_mini_bvt_op(
        et,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        dual512_bwd=dual512_bwd,
        fwd_stage_depth=fwd_stage_depth,
        bwd_stage_depth=bwd_stage_depth,
        fwd_dual1024=fwd_dual1024,
    ).prestacked(stacked_w, cfg, res_0)


def backbone_mini_noar_prestacked_sb(
    stacked_w: StackedMiniNoArBackboneWeights,
    cfg: V72ModelConfig,
    r0_sb: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    dual512_bwd: bool | None = None,
    fwd_stage_depth: int | None = None,
    bwd_stage_depth: int | None = None,
    fwd_dual1024: bool | None = None,
) -> jax.Array:
    """Zero-copy `[n_sb, 128, W] -> [n_sb, 128, W]` pre-stacked `D in (4, 6), AR=OFF` training backbone."""
    if op is not None:
        return op.prestacked_sb(stacked_w, cfg, r0_sb)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_mini_bvt_op(
        et,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        dual512_bwd=dual512_bwd,
        fwd_stage_depth=fwd_stage_depth,
        bwd_stage_depth=bwd_stage_depth,
        fwd_dual1024=fwd_dual1024,
    ).prestacked_sb(stacked_w, cfg, r0_sb)


def backbone_mini_noar(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_type_39: np.ndarray | None = None,
    *,
    op: Any = None,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
    dual512_bwd: bool | None = None,
    fwd_stage_depth: int | None = None,
    bwd_stage_depth: int | None = None,
    fwd_dual1024: bool | None = None,
) -> jax.Array:
    """Drop-in `D in (4, 6), AR=OFF` training backbone entrypoint accepting a flat `params` dict."""
    if op is not None:
        return op(params, cfg, res_0)
    et = (
        build_edge_type_39x39_directed()
        if (edge_type_39 is None and cfg.directed_graph_bias)
        else edge_type_39
    )
    return _get_cached_mini_bvt_op(
        et,
        interpret=interpret,
        lp_scheduler=lp_scheduler,
        dual512_bwd=dual512_bwd,
        fwd_stage_depth=fwd_stage_depth,
        bwd_stage_depth=bwd_stage_depth,
        fwd_dual1024=fwd_dual1024,
    )(params, cfg, res_0)


__all__ = [
    "StackedMiniNoArBackboneWeights",
    "backbone_mini_noar",
    "backbone_mini_noar_prestacked",
    "backbone_mini_noar_prestacked_sb",
    "estimate_mini_noar_vmem_mib",
    "make_backbone_mini_noar_op",
    "pack_mini_backbone_train_weights",
    "unpack_mini_backbone_train_grads",
]
