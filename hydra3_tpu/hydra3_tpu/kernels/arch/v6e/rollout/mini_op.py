"""Dedicated `depth in (4, 6), enable_attn_res=False` Phase-Shifted Dual-1024/Dual-512 Vertical Rollout.

Physically separated from `rollout_mega_6l.py` (`D=6, enable_attn_res=True`) so legacy `14m`/`21m`
kernels remain 100% untouched while Mini / `fast*` (`enable_attn_res=False`) models get a dedicated,
zero-AttnRes vertical Pallas VMEM fast path:
- Supports `cfg.depth in (4, 6)` and any even head count `H` with `head_dim == 64` (`W = H * 64`,
  `W % 128 == 0`, `F % 128 == 0`), including `H=4` (`W=256`), `H=6` (`W=384`), and `H=8` (`W=512`).
- For `W in (256, 384)` and `F <= 1024` (`4m`, `5m_clean`, `6m`, `fast12m`), fuses all `D` layers
  into a single `1xD` Pallas kernel (`_supports_1xd_rollout_shape`):
  - `W=256` (`5m_clean`): Dual-1024 (`sb_c = 8, m_c = 1024, m_tile = 2048 = 16` SBs) when
    `HYDRA3_FWD_DUAL1024=1` (default) and `n_sb >= 16` and `n_sb % 16 == 0` (`30.44 MiB` explicit
    VMEM; `28.70 MiB` + PMA-4), falling back to Dual-512 (`20.88 MiB`) when `n_sb % 16 != 0`.
  - `W=384` (`fast12m`, `H=6, F=1024, D=6`): IMEM-clean Dual-512 (`sb_c = 4, m_c = 512,
    m_tile = 1024 = 8` SBs; `grid=22` at `B=512`, `grid=86` at `B=2048`) with all-3-pair
    (`n_slots = 6`) unsplit lockstep `ATTN_A || ATTN_B` + `FFN_A || FFN_B` ping-pong wrapped in
    `lax.fori_loop` over `l_loc` (`46.84 MiB` VMEM, `45.55 MiB` + hoisted Win-3B PMA-4, `<< 92 MiB`).
  - `W >= 512` (or `F > 1024`): Dual-512 `2L` stages.
- Zero-spill VPU / VMEM optimizations (0% math change vs XLA `model.py`):
  - 2-half `(64, 128)` online softmax with `bht_r` hoisted once per head across all `sb_c` SBs
    (`<= 20/32` VREGs, zero spills).
  - Fused `_mxu_wo` / `_mxu_wdn` BF16 residual-add + next-RMSNorm Pass-1 (`0-ULP` bit-exact,
    eliminating Pass-1 VMEM reads across every internal sublayer).
  - `(32, 128)` sub-tiled SwiGLU & attention gate (`<= 12/32` VREGs), 1-pair per-head-pair
    attention scratch (`n_slots = n_pairs_sb`), and phase-shifted `ATTN(A) || FFN(B)` ping-pong.
"""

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
from hydra3_tpu.kernels.arch.v6e.rollout.mini_kernel import _stage_rollout_noar_pallas
from hydra3_tpu.kernels.arch.v6e.rollout.mini_vh_epilogue import (
    StackedMiniValueHeadWeights,
    _simbav2_mlp_from_pma_xla,
    estimate_mini_rollout_vmem_mib,
    pack_mini_value_head_weights,
)
from hydra3_tpu.kernels.attn_s39_packed import (
    _LOG2E,
    _build_packed_128_tables,
    unpack_games_3_3d,
)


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


def _supports_1xd_rollout_shape(depth: int, W: int, F: int) -> bool:
    """Return True iff `(depth, W, F)` fits a fused `1xD` Dual-1024/Dual-512 rollout kernel."""
    return depth in (4, 6) and W in (256, 384) and F <= 1024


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
        # Fuse all D layers into one 1xD VMEM-resident kernel for W in (256, 384), F <= 1024
        is_1xd = _supports_1xd_rollout_shape(cfg.depth, W, F)
        stage_depth = cfg.depth if is_1xd else 2
        n_stages = cfg.depth // stage_depth

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        use_dual1024 = (
            W == 256
            and _use_fwd_dual1024(fwd_dual1024)
            and is_1xd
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
        """Fused backbone + VMEM PMA-4 + full-batch XLA SimBaV2 (`0` `enc_sb` HBM round-trip)."""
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
        is_1xd = _supports_1xd_rollout_shape(cfg.depth, W, F)
        stage_depth = cfg.depth if is_1xd else 2
        n_stages = cfg.depth // stage_depth

        r0_bf = r0_sb if r0_sb.dtype == jnp.bfloat16 else r0_sb.astype(jnp.bfloat16)
        use_dual1024 = (
            W == 256
            and _use_fwd_dual1024(fwd_dual1024)
            and is_1xd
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
        return _simbav2_mlp_from_pma_xla(
            y_vh_tiled, vh_w, n_sb_pad=n_sb_pad, orig_B=orig_B, W=W, eps=eps
        )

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
    )
    _mini_op.pack_value_head_weights = pack_mini_value_head_weights
    _mini_op.run_prestacked = _run_with_stacked
    _mini_op.run_prestacked_sb = _run_with_stacked_sb
    _mini_op.run_prestacked_sb_with_value_head = _run_with_stacked_sb_vh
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
