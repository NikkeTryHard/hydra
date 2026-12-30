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

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from hydra3_tpu.config import (
    V72ModelConfig,
    attnres_source_slots,
    attnres_stage_base_slots,
    build_edge_type_39x39,
    build_edge_type_39x39_directed,
    supports_vertical_vmem_backbone,
)
from hydra3_tpu.kernels.arch.v6e.rollout.mega_kernel import _stage_rollout_2l_pallas
from hydra3_tpu.kernels.arch.v6e.rollout.mega_pack import (
    StackedRolloutWeights,
    pack_rollout_weights,
)
from hydra3_tpu.kernels.arch.v6e.rollout.mini_op import (
    StackedMiniNoArRolloutWeights,
    make_rollout_mini_noar_op,
)
from hydra3_tpu.kernels.attn_s39_packed import (
    _build_packed_128_tables,
    unpack_games_3_3d,
)
from hydra3_tpu.kernels.backbone_vert_train import _final_ar_rmsnorm_wm_cohorts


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
    )
    _mega_op.pack_value_head_weights = _mini_op.pack_value_head_weights
    _mega_op.run_prestacked = _run_with_stacked
    _mega_op.run_prestacked_sb = _run_with_stacked_sb
    _mega_op.run_prestacked_sb_with_value_head = _run_with_stacked_sb_vh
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
