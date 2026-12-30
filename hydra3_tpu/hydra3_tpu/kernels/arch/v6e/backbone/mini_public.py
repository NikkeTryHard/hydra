"""TPU v6e backbone Pallas kernels: mini_public."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np

from hydra3_tpu.config import V72ModelConfig, build_edge_type_39x39, build_edge_type_39x39_directed

from .mini_common import (
    StackedMiniNoArBackboneWeights,
    _resolve_dual512_bwd_plan,
    _use_fwd_dual1024,
)
from .mini_ops import make_backbone_mini_noar_op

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
