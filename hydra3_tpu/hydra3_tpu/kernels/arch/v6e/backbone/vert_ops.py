"""TPU v6e backbone Pallas kernels: vert_ops."""

from __future__ import annotations

import os
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.config import (
    V72ModelConfig,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.kernels.attn_s39_packed import unpack_games_3_3d

from .mini_common import StackedMiniNoArBackboneWeights
from .mini_ops import make_backbone_mini_noar_op
from .vert_common import (
    StackedBackboneStage01Weights,
    _allow_dual_512,
    _pack_games_3_typed,
    stack_backbone_weights_stage01,
    unstack_backbone_dweights_stage01,
)
from .vert_fwd_dispatch import _make_vert_run_fwd_stages
from .vert_make_bwd import _make_vert_bwd


def make_backbone_vert_train_op(
    edge_type_39: np.ndarray,
    *,
    interpret: bool = False,
    lp_scheduler: bool | None = None,
):
    """Build Wave-10 Pass-3.5+ Dual-512 Nx2L Fwd + Single-512 Nx2L Bwd vertical training backbone operator."""
    et_arr = np.asarray(edge_type_39, dtype=np.int32)
    _mini_op = make_backbone_mini_noar_op(et_arr, interpret=interpret, lp_scheduler=lp_scheduler)

    _run_fwd_stages = _make_vert_run_fwd_stages(interpret, lp_scheduler)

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

    _bwd = _make_vert_bwd(interpret, lp_scheduler)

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
