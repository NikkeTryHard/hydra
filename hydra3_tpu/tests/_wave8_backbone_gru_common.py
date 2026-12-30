from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import PUBLIC_WIRE_WIDTH, V72ModelConfig, build_edge_type_39x39
from hydra3_tpu.kernels.backbone_vert_train import (
    StackedBackboneStage01Weights,
    backbone_vert_train,
    backbone_vert_train_prestacked,
    make_backbone_vert_train_op,
    stack_backbone_weights_stage01,
    unstack_backbone_dweights_stage01,
)
from hydra3_tpu.kernels.event_gru_vmem import (
    event_gru_fused_vmem,
    make_event_gru_fused_vmem_op,
)
from hydra3_tpu.kernels.rollout_mega_6l import (
    make_rollout_mega_6l_op,
    rollout_mega_6l_prestacked,
)
from hydra3_tpu.model import _f32, backbone_forward, event_gru_forward
from hydra3_tpu.safetensors_io import init_model_params
from jax import export

_REPO_TPU_ROOT = str(Path(__file__).resolve().parents[1])


# Recorded Wave-7 baselines (HEAD ed4c87a2, JAX 0.11.1 TPU export, B=2048, 14m)
_WAVE7_BVT_EQNS = 101_622


_WAVE7_BVT_MLIR_BYTES = 4_031_152


_WAVE7_ROLLOUT_EQNS = 53_707


_WAVE7_ROLLOUT_MLIR_BYTES = 1_328_523


_EG_KEYS = (
    "event_gru.emb_table",
    "event_gru.dw1_w",
    "event_gru.dw1_b",
    "event_gru.dw2_w",
    "event_gru.dw2_b",
    "event_gru.gru_wx",
    "event_gru.gru_wh",
    "event_gru.gru_bx",
    "event_gru.gru_bh",
    "event_gru.w_out_proj",
)


def _rel(a: jax.Array, b: jax.Array) -> float:
    af = _f32(a)
    bf = _f32(b)
    return float(jnp.linalg.norm(af - bf) / (jnp.linalg.norm(af) + 1e-8))


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _make_rich_events(rng: np.random.Generator, B: int) -> jax.Array:
    """Generate diverse packed uint32 PublicEventV72 streams covering all kinds, akadora, chi, dora."""
    rel_seat = rng.integers(0, 4, size=(B, 72), dtype=np.uint32)
    kind = rng.integers(
        0, 11, size=(B, 72), dtype=np.uint32
    )  # includes 0 (pad), 4 (chi), 9 (dora), 10 (clamped)
    tile37 = rng.integers(
        0, 40, size=(B, 72), dtype=np.uint32
    )  # includes 34..37 (red 5s/unknown) + clamp > 37
    post_rii = rng.integers(0, 2, size=(B, 72), dtype=np.uint32)
    turn_b = rng.integers(0, 8, size=(B, 72), dtype=np.uint32)
    meld_lo = rng.integers(0, 34, size=(B, 72), dtype=np.uint32)
    ev = (
        rel_seat
        | (kind << np.uint32(2))
        | (tile37 << np.uint32(6))
        | (post_rii << np.uint32(12))
        | (turn_b << np.uint32(13))
        | (meld_lo << np.uint32(16))
    )
    return jnp.asarray(ev, dtype=jnp.uint32)


def _walk_pallas_calls(jaxpr: Any) -> list[Any]:
    """Collect every `pallas_call` equation inside a traced ClosedJaxpr / Jaxpr."""
    found: list[Any] = []

    def _walk(j: Any) -> None:
        for e in j.eqns:
            if e.primitive.name == "pallas_call":
                found.append(e)
            for v in e.params.values():
                if hasattr(v, "eqns"):
                    _walk(v)
                elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                    _walk(v.jaxpr)

    _walk(jaxpr.jaxpr if hasattr(jaxpr, "jaxpr") else jaxpr)
    return found


def _count_sub_eqns(sub: Any) -> int:
    c = len(sub.eqns)
    for se in sub.eqns:
        for v in se.params.values():
            if hasattr(v, "eqns"):
                c += _count_sub_eqns(v)
            elif hasattr(v, "jaxpr") and hasattr(v.jaxpr, "eqns"):
                c += _count_sub_eqns(v.jaxpr)
    return c


def _compute_pallas_vmem_budget(eqn: Any) -> dict[str, Any]:
    """Compute exact explicit VMEM bytes directly from a traced `pallas_call` equation.

    Rules matching Mosaic TPU pipeliner:
    - Grid-varying `in_specs` / `out_specs` (index_map depends on any grid idx): double-buffered (`2x`).
    - Constant `in_specs` / `out_specs` (index_map ignores all grid indices): single-buffered (`1x`).
    - `memory_space == pltpu.HBM`: `0` VMEM bytes.
    - `scratch_shapes`: single-buffered `VMEM` arrays (`0` bytes for `SemaphoreType`).
    """
    gm = eqn.params["grid_mapping"]
    cp = eqn.params["compiler_params"]
    name = eqn.params.get("name") or "<unnamed>"
    n_grid = len(gm.grid)
    n_in = gm.num_inputs
    n_out = gm.num_outputs
    n_scratch = gm.num_scratch_operands

    def _nbytes(aval: Any) -> int:
        if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
            return 0
        try:
            itemsize = int(np.dtype(aval.dtype).itemsize)
        except TypeError:
            return 0
        return int(np.prod(aval.shape)) * itemsize

    def _is_grid_varying(bm: Any) -> bool:
        if n_grid == 0 or bm.index_map_jaxpr is None:
            return False
        ij = bm.index_map_jaxpr.jaxpr
        grid_ids = {id(v) for v in ij.invars[:n_grid]}
        used_ids = {id(v) for v in ij.outvars}
        for e in ij.eqns:
            used_ids.update(id(v) for v in e.invars)
        return bool(grid_ids & used_ids)

    def _is_hbm(aval: Any) -> bool:
        ms = getattr(aval, "memory_space", None)
        return ms is not None and "HBM" in str(ms).upper()

    in_bytes = 0
    out_bytes = 0
    scratch_bytes = 0

    inner_invars = eqn.params["jaxpr"].invars
    # Layout of grid_mapping.block_mappings: inputs + outputs (length n_in + n_out);
    # inner_invars: [scalar_prefetch...] + inputs + outputs + scratch
    n_pref = getattr(gm, "num_index_operands", 0)
    in_avals = [v.aval for v in inner_invars[n_pref : n_pref + n_in]]
    out_avals = [v.aval for v in inner_invars[n_pref + n_in : n_pref + n_in + n_out]]
    scratch_avals = [
        v.aval for v in inner_invars[n_pref + n_in + n_out : n_pref + n_in + n_out + n_scratch]
    ]

    for idx, aval in enumerate(in_avals):
        if _is_hbm(aval):
            continue
        bm = gm.block_mappings[idx]
        mult = 2 if _is_grid_varying(bm) else 1
        in_bytes += _nbytes(aval) * mult

    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        bm = gm.block_mappings[n_in + idx]
        mult = 2 if _is_grid_varying(bm) else 1
        out_bytes += _nbytes(aval) * mult

    for aval in scratch_avals:
        if _is_hbm(aval):
            continue
        scratch_bytes += _nbytes(aval)

    total_bytes = in_bytes + out_bytes + scratch_bytes
    limit_bytes = getattr(cp, "vmem_limit_bytes", None)
    mib = 1024.0 * 1024.0
    return {
        "name": name,
        "grid": gm.grid,
        "in_mib": in_bytes / mib,
        "out_mib": out_bytes / mib,
        "scratch_mib": scratch_bytes / mib,
        "total_mib": total_bytes / mib,
        "limit_mib": (limit_bytes / mib) if limit_bytes is not None else None,
        "headroom_mib": ((limit_bytes - total_bytes) / mib) if limit_bytes is not None else None,
    }


def _backbone_from_res0_ref(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_np: np.ndarray,
) -> jax.Array:
    """Pure-JAX reference 6-layer Block-AttnRes Transformer directly from `res_0 [B, 39, W]`."""
    from hydra3_tpu.model import (
        _bf16,
        _block_attnres,
        _gemm_bf16,
        _gemm_bf16_to_f32,
        _rmsnorm_bf16,
        attnres_source_slots,
    )

    B, S, W = res_0.shape
    H = cfg.heads
    eps = cfg.rms_eps
    edge_idx = jnp.asarray(edge_np, dtype=jnp.int32)
    res_hist: list[jax.Array] = [_bf16(res_0)]

    for l in range(6):
        sub_a = 2 * l
        sub_f = 2 * l + 1
        src_a = [res_hist[s] for s in attnres_source_slots(sub_a, 6)]
        x_a = _block_attnres(src_a, params[f"attnres.q.{sub_a}"], eps)
        ln_a = _rmsnorm_bf16(x_a, params[f"layers.{l}.gamma_pre_attn"], eps)
        qgkv = _gemm_bf16(ln_a, params[f"layers.{l}.w_qgkv"])
        q = _rmsnorm_bf16(
            qgkv[:, :, 0:W].reshape(B, S, H, 64), params[f"layers.{l}.gamma_q"].reshape(H, 64), eps
        )
        g = qgkv[:, :, W : 2 * W].reshape(B, S, H, 64)
        k = _rmsnorm_bf16(
            qgkv[:, :, 2 * W : 3 * W].reshape(B, S, H, 64),
            params[f"layers.{l}.gamma_k"].reshape(H, 64),
            eps,
        )
        v = qgkv[:, :, 3 * W : 4 * W].reshape(B, S, H, 64)
        sc = (
            0.125 * jnp.einsum("brhd,bchd->bhrc", q, k, preferred_element_type=jnp.float32)
            + _f32(params[f"layers.{l}.b_graph"])[:, edge_idx][None]
        )
        p = _bf16(jax.nn.softmax(sc, axis=-1))
        o = jnp.einsum("bhrc,bchd->brhd", p, v, preferred_element_type=jnp.float32)
        ag = _bf16(o * jax.nn.sigmoid(_f32(g))).reshape(B, S, W)
        delta_a = _gemm_bf16_to_f32(ag, params[f"layers.{l}.w_o"])
        if (sub_a % 4) != 0:
            res_a = _bf16(_f32(res_hist[-1]) + delta_a)
        else:
            res_a = _bf16(delta_a)
        res_hist.append(res_a)

        src_f = [res_hist[s] for s in attnres_source_slots(sub_f, 6)]
        x_f = _block_attnres(src_f, params[f"attnres.q.{sub_f}"], eps)
        ln_f = _rmsnorm_bf16(x_f, params[f"layers.{l}.gamma_pre_ffn"], eps)
        gu = _gemm_bf16(ln_f, params[f"layers.{l}.w_gate_up"])
        F = cfg.ff_dim
        act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F:]))
        delta_f = _gemm_bf16_to_f32(act, params[f"layers.{l}.w_down"])
        res_f = _bf16(_f32(res_hist[-1]) + delta_f)
        res_hist.append(res_f)

    src_fin = [res_hist[s] for s in attnres_source_slots(12, 6)]
    x_fin = _block_attnres(src_fin, params["attnres.q.12"], eps)
    return _rmsnorm_bf16(x_fin, params["final_norm.gamma"], eps)


__all__ = [
    "PUBLIC_WIRE_WIDTH",
    "_EG_KEYS",
    "_REPO_TPU_ROOT",
    "_WAVE7_BVT_EQNS",
    "_WAVE7_BVT_MLIR_BYTES",
    "_WAVE7_ROLLOUT_EQNS",
    "_WAVE7_ROLLOUT_MLIR_BYTES",
    "Any",
    "Path",
    "StackedBackboneStage01Weights",
    "V72ModelConfig",
    "_backbone_from_res0_ref",
    "_compute_pallas_vmem_budget",
    "_count_sub_eqns",
    "_f32",
    "_make_rich_events",
    "_max_abs",
    "_rel",
    "_walk_pallas_calls",
    "backbone_forward",
    "backbone_vert_train",
    "backbone_vert_train_prestacked",
    "build_edge_type_39x39",
    "event_gru_forward",
    "event_gru_fused_vmem",
    "export",
    "init_model_params",
    "jax",
    "jnp",
    "make_backbone_vert_train_op",
    "make_event_gru_fused_vmem_op",
    "make_rollout_mega_6l_op",
    "np",
    "os",
    "re",
    "rollout_mega_6l_prestacked",
    "stack_backbone_weights_stage01",
    "sys",
    "unstack_backbone_dweights_stage01",
]
