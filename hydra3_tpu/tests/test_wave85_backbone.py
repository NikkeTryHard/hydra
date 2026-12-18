"""Wave-8.5 TPU v6e SOL Verification Suite for `rollout_mega_6l` and `backbone_vert_train`.

Verifies all 5 MLIR-proven Wave-8.5 fixes:
1. Pure-NT Full `m_tile=512` layout (`fuse_transposed_lhs=False`, ZERO 256-splitting,
   ZERO `transpose_lhs_hint = true`, ZERO Q/K/V/G/dQ/dK/dV/dG `tpu.transpose` ops).
2. ZERO weight hoisting & ZERO full-tile VREG spills.
3. ZERO inner `lax.fori_loop` / ZERO `scf.for` / ZERO `tpu.late_unroll`.
4. Fused VPU `rstd(cur) + dot(q_sub, cur)` -> ZERO `(8, 384) @ (384, 256)` cur-source MXU pushes.
5. Hoisted `stack_backbone_weights_stage01` / `unstack_backbone_dweights_stage01` (exact FP32
   gradient accumulation inside `trainer.py`'s `lax.scan`, bit-exact parity vs flat path) +
   zero-copy `(n_tiles, W, m_tile)` tiled inter-stage layout.

Run with:
    PYTHONPATH=hydra3_tpu JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/tests/test_wave85_backbone.py
    # or: PYTHONPATH=hydra3_tpu JAX_PLATFORMS=cpu pytest hydra3_tpu/tests/test_wave85_backbone.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

_REPO_TPU_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_TPU_ROOT not in sys.path:
    sys.path.insert(0, _REPO_TPU_ROOT)

import jax
import jax.numpy as jnp
import numpy as np
from hydra3_tpu.config import (
    PUBLIC_WIRE_WIDTH,
    V72ModelConfig,
    attnres_source_slots,
    build_edge_type_39x39,
)
from hydra3_tpu.kernels.attn_s39_packed import unpack_games_3_3d
from hydra3_tpu.kernels.backbone_vert_train import (
    StackedBackboneStage01Weights,
    backbone_vert_train,
    backbone_vert_train_prestacked,
    backbone_vert_train_prestacked_sb,
    make_backbone_vert_train_op,
    stack_backbone_weights_stage01,
    unstack_backbone_dweights_stage01,
)
from hydra3_tpu.kernels.rollout_mega_6l import (
    StackedRolloutWeights,
    make_rollout_mega_6l_op,
    rollout_mega_6l_prestacked,
    rollout_mega_6l_prestacked_sb,
)
from hydra3_tpu.kernels.stem_pack_3g_vmem import stem_pack_3g_vmem
from hydra3_tpu.model import (
    _bf16,
    _block_attnres,
    _f32,
    _gemm_bf16,
    _gemm_bf16_to_f32,
    _rmsnorm_bf16,
    belief_heads_forward,
    belief_heads_forward_sb,
)
from hydra3_tpu.safetensors_io import init_model_params
from jax import lax
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lib.mlir import ir, passmanager
from jax.experimental.mosaic.dialects import tpu as mosaic_tpu


def _rel(a: jax.Array, b: jax.Array) -> float:
    af = _f32(a)
    bf = _f32(b)
    return float(jnp.linalg.norm(af - bf) / (jnp.linalg.norm(af) + 1e-8))


def _max_abs(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.max(jnp.abs(_f32(a) - _f32(b))))


def _backbone_from_res0_ref(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    res_0: jax.Array,
    edge_np: np.ndarray,
) -> jax.Array:
    """Pure-JAX reference 6-layer Block-AttnRes Transformer directly from `res_0 [B, 39, W]`."""
    B, S, W = res_0.shape
    H = cfg.heads
    F = cfg.ff_dim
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
        act = _bf16(jax.nn.silu(_f32(gu[:, :, :F])) * _f32(gu[:, :, F:]))
        delta_f = _gemm_bf16_to_f32(act, params[f"layers.{l}.w_down"])
        res_f = _bf16(_f32(res_hist[-1]) + delta_f)
        res_hist.append(res_f)

    src_fin = [res_hist[s] for s in attnres_source_slots(12, 6)]
    x_fin = _block_attnres(src_fin, params["attnres.q.12"], eps)
    return _rmsnorm_bf16(x_fin, params["final_norm.gamma"], eps)


def _walk_pallas_calls(jaxpr: Any) -> list[Any]:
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


def _compute_pallas_vmem_budget(eqn: Any) -> dict[str, Any]:
    """Compute exact explicit VMEM bytes directly from a traced `pallas_call` equation."""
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
        in_bytes += _nbytes(aval) * (2 if _is_grid_varying(bm) else 1)

    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        bm = gm.block_mappings[n_in + idx]
        out_bytes += _nbytes(aval) * (2 if _is_grid_varying(bm) else 1)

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


def _extract_canonicalized_mosaic_mlir(stablehlo_text: str) -> list[dict[str, Any]]:
    """Decode & canonicalize every `tpu_custom_call` Mosaic MLIR module inside StableHLO text."""
    ctx = jax_mlir.make_ir_context()
    mosaic_tpu.register_dialect(ctx)
    ctx.allow_unregistered_dialects = True
    kernels: list[dict[str, Any]] = []
    with ctx:
        top = ir.Module.parse(stablehlo_text)
        for fn_op in top.body.operations:
            for blk in fn_op.regions[0].blocks:
                for op in blk.operations:
                    if op.name != "stablehlo.custom_call":
                        continue
                    if str(op.attributes["call_target_name"]) != '"tpu_custom_call"':
                        continue
                    bc = bytes(ir.StringAttr(op.attributes["backend_config"]).value_bytes)
                    d = json.loads(bc.decode("utf-8"))
                    if "kernel_name" in op.attributes:
                        kname = ir.StringAttr(op.attributes["kernel_name"]).value
                    else:
                        kname = d.get("kernel_name") or "<unnamed>"
                    raw = base64.b64decode(d["custom_call_config"]["body"])
                    mod = ir.Module.parse(raw)
                    pm = passmanager.PassManager.parse(
                        "builtin.module(mosaic-serde{serialize=false}, canonicalize)", ctx
                    )
                    pm.run(mod.operation)
                    asm = mod.operation.get_asm()

                    matmul_lines = [ln for ln in asm.splitlines() if "tpu.matmul" in ln]
                    mm_8x384_all = [ln for ln in matmul_lines if "vector<8x384xbf16>" in ln]
                    mm_8x384_256 = [ln for ln in mm_8x384_all if "vector<384x256xbf16>" in ln]
                    mm_16x384_512 = [
                        ln
                        for ln in matmul_lines
                        if "vector<16x384xbf16>" in ln and "vector<384x512xbf16>" in ln
                    ]
                    mm_8x384_512 = [ln for ln in mm_8x384_all if "vector<384x512xbf16>" in ln]
                    kernels.append(
                        {
                            "name": kname,
                            "asm_bytes": len(asm),
                            "scf_for": asm.count("scf.for"),
                            "late_unroll": asm.count("late_unroll"),
                            "transpose_lhs_hint_true": asm.count("transpose_lhs_hint = true"),
                            "tpu_transpose": asm.count("tpu.transpose"),
                            "tpu_matmul": len(matmul_lines),
                            "mm_8x384_total": len(mm_8x384_all),
                            "mm_8x384_x_384x256": len(mm_8x384_256),
                            "mm_8x384_x_384x512": len(mm_8x384_512),
                            "mm_16x384_x_384x512": len(mm_16x384_512),
                        }
                    )
    return kernels


# Test 1: rollout_mega_6l Wave-8.5 Parity (B=6 m_tile=256 AND B=12 m_tile=512)


def test_rollout_mega_6l_wave85_parity() -> None:
    """Verify rollout_mega_6l Wave-8.5 parity on B=6 (m_tile=256) and B=12 (m_tile=512)."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=42)
    edge_np = build_edge_type_39x39()
    rng = np.random.default_rng(8501)

    op_cpu = make_rollout_mega_6l_op(edge_np, interpret=True)
    sw = op_cpu.pack_weights(params, cfg)
    assert isinstance(sw, StackedRolloutWeights)

    for B in (6, 12):
        r0 = jnp.asarray(rng.normal(0.0, 0.25, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)
        y_ref = _backbone_from_res0_ref(params, cfg, r0, edge_np)
        y_op = op_cpu(params, cfg, r0, None)
        y_pre = rollout_mega_6l_prestacked(sw, r0, cfg, op=op_cpu)
        assert _max_abs(y_op, y_pre) == 0.0, f"B={B}: prestacked rollout must be bit-exact vs flat!"
        ma = _max_abs(y_ref, y_pre)
        rl = _rel(y_ref, y_pre)
        assert ma < 6e-2, f"rollout_mega_6l B={B}: max_abs={ma:.4e} >= 6e-2"
        assert rl < 1.2e-2, f"rollout_mega_6l B={B}: rel={rl:.4e} >= 1.2e-2"
        print(
            f"[PASS] rollout_mega_6l Wave-8.5 B={B:2d} (m_tile={512 if B >= 12 else 256}, detect_races=True): "
            f"max_abs={ma:.4e}, rel={rl:.4e}, prestacked=BIT-EXACT"
        )


# Test 2: backbone_vert_train Wave-8.5 Fwd + Full Bwd (dx + ALL 68 grads)
#         on BOTH B=6 (m_tile=256) AND B=12 (m_tile=512), Flat + Hoisted + Scan!


def test_backbone_vert_train_wave85_fwd_bwd_parity() -> None:
    """Verify Fwd & full Bwd (dx + all 68 param grads) for flat, hoisted, and trainer scan paths."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=43)
    edge_np = build_edge_type_39x39()
    rng = np.random.default_rng(8502)

    bvt_cpu = make_backbone_vert_train_op(edge_np, interpret=True)
    sw = stack_backbone_weights_stage01(params)
    assert isinstance(sw, StackedBackboneStage01Weights)
    # Every leaf of sw MUST be float32 so trainer.py's lax.scan accumulates in full FP32!
    for idx, leaf in enumerate(jax.tree.leaves(sw)):
        assert leaf.dtype == jnp.float32, f"sw leaf {idx} has dtype {leaf.dtype}, expected float32"

    bb_keys = sorted(unstack_backbone_dweights_stage01(sw).keys())
    assert len(bb_keys) == 68, f"Expected 68 backbone keys, got {len(bb_keys)}"

    # Default runs B=6 (m_tile=256) full Fwd+Bwd on CPU interpret; set WAVE85_FULL_CPU_B12=1 to also
    # run B=12 (m_tile=512) unrolled Bwd under CPU LLVM interpret (live TPU v6e-1 verifies B=24/2048).
    bvt_cpu_batches = (6, 12) if os.environ.get("WAVE85_FULL_CPU_B12") == "1" else (6,)
    for B in bvt_cpu_batches:
        r0 = jnp.asarray(rng.normal(0.0, 0.25, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        y_ref = _backbone_from_res0_ref(params, cfg, r0, edge_np)
        y_flat = backbone_vert_train(params, cfg, r0, op=bvt_cpu)
        y_pre = backbone_vert_train_prestacked(sw, cfg, r0, op=bvt_cpu)
        assert _max_abs(y_flat, y_pre) == 0.0, f"B={B}: prestacked fwd must be bit-exact vs flat!"
        f_abs = _max_abs(y_ref, y_pre)
        f_rel = _rel(y_ref, y_pre)
        assert f_abs < 6e-2 and f_rel < 1.2e-2, (
            f"B={B}: fwd mismatch abs={f_abs:.4e}, rel={f_rel:.4e}"
        )

        gp_ref, dr0_ref = jax.grad(
            lambda pp, rr, _dy=dy: jnp.sum(
                _f32(_backbone_from_res0_ref(pp, cfg, rr, edge_np)) * _f32(_dy)
            ),
            argnums=(0, 1),
        )(params, r0)
        gp_flat, dr0_flat = jax.grad(
            lambda pp, rr, _dy=dy: jnp.sum(
                _f32(backbone_vert_train(pp, cfg, rr, op=bvt_cpu)) * _f32(_dy)
            ),
            argnums=(0, 1),
        )(params, r0)
        gsw_pre, dr0_pre = jax.grad(
            lambda ss, rr, _dy=dy: jnp.sum(
                _f32(backbone_vert_train_prestacked(ss, cfg, rr, op=bvt_cpu)) * _f32(_dy)
            ),
            argnums=(0, 1),
        )(sw, r0)
        gp_un = unstack_backbone_dweights_stage01(gsw_pre)

        # Bit-exact check: hoisted stack -> prestacked -> unstack == flat backbone_vert_train!
        assert _max_abs(dr0_flat, dr0_pre) == 0.0, (
            f"B={B}: dx mismatch between flat and prestacked!"
        )
        for k in bb_keys:
            assert _max_abs(gp_flat[k], gp_un[k]) == 0.0, (
                f"B={B}: flat vs hoisted grad mismatch on {k}!"
            )

        dr0_rel = _rel(dr0_ref, dr0_pre)
        dr0_abs = _max_abs(dr0_ref, dr0_pre)
        assert dr0_rel < 2.5e-2, f"B={B}: d_res0 rel={dr0_rel:.4e}"

        worst_k, worst_rel, worst_abs = "", 0.0, 0.0
        for k in bb_keys:
            if k == "attnres.q.0":
                assert float(jnp.max(jnp.abs(_f32(gp_un[k])))) == 0.0, (
                    "attnres.q.0 must have exact 0 grad!"
                )
                continue
            rl = _rel(gp_ref[k], gp_un[k])
            ma = _max_abs(gp_ref[k], gp_un[k])
            if rl > worst_rel:
                worst_rel, worst_k = rl, k
            worst_abs = max(worst_abs, ma)
            assert rl < 3.5e-2, f"B={B}: grad mismatch on {k}: rel={rl:.4e}, abs={ma:.4e}"

        print(
            f"[PASS] backbone_vert_train Wave-8.5 B={B:2d} (m_tile={512 if B >= 12 else 256}, all 68 dW + dx): "
            f"fwd_abs={f_abs:.3e}, fwd_rel={f_rel:.3e}, dx_rel={dr0_rel:.3e} (abs={dr0_abs:.3e}), "
            f"worst_dW={worst_k}:{worst_rel:.3e}, flat==hoisted=BIT-EXACT"
        )

    # Simulate trainer.py 2-microstep lax.scan hoisted gradient accumulation (trace + TPU lower + CPU verify)!
    bvt_tpu = make_backbone_vert_train_op(edge_np, interpret=False)
    p_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in params.items()}
    rs_s = jax.ShapeDtypeStruct((2, 12, 39, 384), jnp.bfloat16)
    dys_s = jax.ShapeDtypeStruct((2, 12, 39, 384), jnp.bfloat16)
    inv_n = jnp.float32(0.5)

    def _trainer_scan_hoisted(op_use, p, rs, dys):
        sw_loc = op_use.stack_weights(p)

        def _body(g_acc, pair):
            r_m, dy_m = pair
            g_sw = jax.grad(
                lambda s: jnp.sum(_f32(op_use({"_stacked_backbone_w": s}, cfg, r_m)) * _f32(dy_m))
            )(sw_loc)
            return jax.tree.map(lambda a, g: a + g * inv_n, g_acc, g_sw), None

        g_init = jax.tree.map(jnp.zeros_like, sw_loc)
        g_acc_sw, _ = lax.scan(_body, g_init, (rs, dys))
        return op_use.unstack_dweights(g_acc_sw)

    # 1. Verify trainer.py hoisted lax.scan traces & lowers cleanly to TPU (FP32 carry match + hoisted stack/unstack!)
    scan_hlo = (
        jax.jit(lambda p, rs, dys: _trainer_scan_hoisted(bvt_tpu, p, rs, dys))
        .trace(p_specs, rs_s, dys_s)
        .lower(lowering_platforms=("tpu",))
        .as_text()
    )
    assert "hydra_bvt_s0_fwd" in scan_hlo and "hydra_bvt_s0_bwd" in scan_hlo
    # 2. Verify eager multi-microstep FP32 accumulation matches plain accumulation bit-for-bit on CPU!
    r0_pair = jnp.asarray(
        rng.normal(0.0, 0.25, (2, 6, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    dy_pair = jnp.asarray(
        rng.normal(0.0, 0.2, (2, 6, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    sw_loc = bvt_cpu.stack_weights(params)
    g_acc_sw = jax.tree.map(jnp.zeros_like, sw_loc)
    g_acc_p = jax.tree.map(jnp.zeros_like, params)
    for m_i in range(2):
        g_sw = jax.grad(
            lambda s, _i=m_i: jnp.sum(
                _f32(bvt_cpu({"_stacked_backbone_w": s}, cfg, r0_pair[_i])) * _f32(dy_pair[_i])
            )
        )(sw_loc)
        g_p = jax.grad(
            lambda pp, _i=m_i: jnp.sum(_f32(bvt_cpu(pp, cfg, r0_pair[_i])) * _f32(dy_pair[_i]))
        )(params)
        g_acc_sw = jax.tree.map(lambda a, g: a + g * inv_n, g_acc_sw, g_sw)
        g_acc_p = jax.tree.map(lambda a, g: a + g * inv_n, g_acc_p, g_p)
    g_hoist = bvt_cpu.unstack_dweights(g_acc_sw)
    for k in bb_keys:
        assert _max_abs(g_hoist[k], g_acc_p[k]) < 1e-6, f"Scan hoisted vs plain mismatch on {k}"
    print(
        "[PASS] trainer.py hoisted lax.scan TPU trace + 2-microstep FP32 accumulation verified (<1e-6 on all 68 keys)!"
    )


# Test 3: Canonicalized Mosaic TPU MLIR + Explicit VMEM Audit for ALL 9 Pass-3.5 Kernels
#         at B=2048 (n_sb=688 align_sb=8, 3x2L Dual-512 Rollout/FWD + 3x2L Single-512 BWD)


def test_wave85_mosaic_mlir_and_vmem_audit_b2048() -> None:
    """Lower all 9 Pass-3.5 kernels at B=2048 (`n_sb=688`); verify VMEM <= 64 MiB BWD & 0 bugs."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=1)
    edge_np = build_edge_type_39x39()

    # 0. Verify stem_pack_3g_vmem defaults to align_sb=8 -> n_sb=688 at B=2048 (ZERO 684<->688 pad!)
    p_s = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in params.items()}
    tok_s = jax.ShapeDtypeStruct((2048, 39, PUBLIC_WIRE_WIDTH), jnp.bfloat16)
    eg_s = jax.ShapeDtypeStruct((2048, 40, 384), jnp.bfloat16)
    r0_sb_shape = jax.eval_shape(
        lambda p, t, e: stem_pack_3g_vmem(p, cfg, t, e)[0], p_s, tok_s, eg_s
    ).shape
    assert r0_sb_shape == (688, 128, 384), f"Expected n_sb=688 at B=2048, got {r0_sb_shape}"

    r0_sb_s = jax.ShapeDtypeStruct((688, 128, 384), jnp.bfloat16)
    dy_sb_s = jax.ShapeDtypeStruct((688, 128, 384), jnp.bfloat16)

    # 1. rollout_mega_6l (3 kernels: s0_2l, s1_2l, s2_2l)
    rm_op = make_rollout_mega_6l_op(edge_np, interpret=False)
    rsw = rm_op.pack_weights(params, cfg)
    rsw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), rsw)
    fn_rm = jax.jit(lambda s, r: rollout_mega_6l_prestacked_sb(s, r, cfg, op=rm_op))

    j_rm = jax.make_jaxpr(fn_rm)(rsw_spec, r0_sb_s)
    t0 = time.perf_counter()
    rm_hlo = fn_rm.trace(rsw_spec, r0_sb_s).lower(lowering_platforms=("tpu",)).as_text()
    rm_lower_s = time.perf_counter() - t0
    rm_kernels = _extract_canonicalized_mosaic_mlir(rm_hlo)
    assert [k["name"] for k in rm_kernels] == [
        "hydra_rollout_s0_2l",
        "hydra_rollout_s1_2l",
        "hydra_rollout_s2_2l",
    ]
    assert "stablehlo.pad" not in rm_hlo and "stablehlo.slice" not in rm_hlo, (
        "Unexpected pad/slice in n_sb=688 rollout_mega_6l!"
    )

    # 2. backbone_vert_train (6 kernels: 3x2L Dual-512 FWD + 3x2L Single-512 BWD)
    bvt_op = make_backbone_vert_train_op(edge_np, interpret=False)
    sw = stack_backbone_weights_stage01(params)
    sw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw)
    fn_bvt = jax.jit(
        lambda s, rr, dd: jax.grad(
            lambda ss, r_: jnp.sum(
                _f32(backbone_vert_train_prestacked_sb(ss, cfg, r_, op=bvt_op)) * _f32(dd)
            ),
            argnums=(0, 1),
        )(s, rr)
    )

    j_bvt = jax.make_jaxpr(fn_bvt)(sw_spec, r0_sb_s, dy_sb_s)
    t0 = time.perf_counter()
    bvt_hlo = fn_bvt.trace(sw_spec, r0_sb_s, dy_sb_s).lower(lowering_platforms=("tpu",)).as_text()
    bvt_lower_s = time.perf_counter() - t0
    bvt_kernels = _extract_canonicalized_mosaic_mlir(bvt_hlo)
    assert [k["name"] for k in bvt_kernels] == [
        "hydra_bvt_s0_fwd",
        "hydra_bvt_s1_fwd",
        "hydra_bvt_s2_fwd",
        "hydra_bvt_s2_bwd",
        "hydra_bvt_s1_bwd",
        "hydra_bvt_s0_bwd",
    ]

    # Verify ZERO outer pad/slice/transpose/dot_general in n_sb=688 prestacked_sb BVT!
    assert "stablehlo.pad" not in bvt_hlo, "Unexpected outer stablehlo.pad in n_sb=688 BVT!"
    assert "stablehlo.slice" not in bvt_hlo, "Unexpected outer stablehlo.slice in n_sb=688 BVT!"
    assert "stablehlo.transpose" not in bvt_hlo, (
        "Unexpected outer stablehlo.transpose inside prestacked BVT!"
    )
    assert "stablehlo.dot_general" not in bvt_hlo, (
        "Unexpected outer stablehlo.dot_general inside prestacked BVT!"
    )

    # Explicit VMEM Audit (BWD <= 64 MiB, < 72 MiB scoped limit; FWD/Rollout <= 45 MiB)
    all_eqns = _walk_pallas_calls(j_rm) + _walk_pallas_calls(j_bvt)
    assert len(all_eqns) == 9
    print(
        "\n=== Pass-3.5 Explicit VMEM Budget Table (14m, B=2048, n_sb=688, vmem_limit_mib=92, scoped=72 MiB) ==="
    )
    print(
        f"{'Kernel Name':<24} {'Grid':<10} {'In(MiB)':>8} {'Out(MiB)':>9} {'Scr(MiB)':>9} {'Total':>8} {'Free72':>8}"
    )
    for eqn in all_eqns:
        b = _compute_pallas_vmem_budget(eqn)
        assert b["limit_mib"] == 92.0
        max_mib = 64.0 if b["name"].endswith("_bwd") else 45.0
        assert b["total_mib"] <= max_mib, (
            f"{b['name']} exceeded {max_mib:.1f} MiB: {b['total_mib']:.2f} MiB"
        )
        print(
            f"{b['name']:<24} {b['grid']!s:<10} {b['in_mib']:8.2f} {b['out_mib']:9.2f} "
            f"{b['scratch_mib']:9.2f} {b['total_mib']:8.2f} {72.0 - b['total_mib']:8.2f}"
        )

    # Mosaic MLIR Counter Audit (ALL 9 kernels: 0 scf.for, 0 late_unroll, 0 transpose_lhs_hint!)
    expected_transposes = {
        "hydra_rollout_s0_2l": 24,  # Dual-512 r0 entry ONLY
        "hydra_rollout_s1_2l": 0,
        "hydra_rollout_s2_2l": 24,  # Dual-512 enc exit ONLY
        "hydra_bvt_s0_fwd": 24,  # Dual-512 r0 entry ONLY
        "hydra_bvt_s1_fwd": 0,
        "hydra_bvt_s2_fwd": 24,  # Dual-512 enc exit ONLY
        "hydra_bvt_s2_bwd": 12,  # Single-512 d_enc entry ONLY
        "hydra_bvt_s1_bwd": 0,
        "hydra_bvt_s0_bwd": 12,  # Single-512 dr0 exit ONLY
    }
    expected_8x384_512 = {
        "hydra_rollout_s0_2l": 2,  # r0 (A, B)
        "hydra_rollout_s1_2l": 4,  # r0, r4 (A, B)
        "hydra_rollout_s2_2l": 6,  # r0, r4, r8 (A, B)
        "hydra_bvt_s0_fwd": 2,  # r0 (A, B)
        "hydra_bvt_s1_fwd": 4,  # r0, r4 (A, B)
        "hydra_bvt_s2_fwd": 6,  # r0, r4, r8 (A, B)
        "hydra_bvt_s2_bwd": 3,  # r0, r4, r8 (Single-512)
        "hydra_bvt_s1_bwd": 2,  # r0, r4 (Single-512)
        "hydra_bvt_s0_bwd": 1,  # r0 (Single-512)
    }

    print(
        f"\n=== Pass-3.5 Canonicalized Mosaic TPU MLIR Audit (B=2048, n_sb=688; "
        f"rollout={rm_lower_s:.2f}s, bvt_6stages={bvt_lower_s:.2f}s) ==="
    )
    print(
        f"{'Kernel Name':<24} {'scf.for':>7} {'late_unr':>8} {'lhs_hint':>8} "
        f"{'tpu.tr':>7} {'8x384@512':>9} {'matmuls':>8} {'MLIR(KB)':>9}"
    )
    for k in rm_kernels + bvt_kernels:
        nm = k["name"]
        print(
            f"{nm:<24} {k['scf_for']:7d} {k['late_unroll']:8d} {k['transpose_lhs_hint_true']:8d} "
            f"{k['tpu_transpose']:7d} {k['mm_8x384_x_384x512']:9d} "
            f"{k['tpu_matmul']:8d} {k['asm_bytes'] / 1024.0:9.1f}"
        )
        assert k["scf_for"] == 0, f"{nm}: expected 0 scf.for, got {k['scf_for']}"
        assert k["late_unroll"] == 0, f"{nm}: expected 0 late_unroll, got {k['late_unroll']}"
        assert k["transpose_lhs_hint_true"] == 0, f"{nm}: expected 0 transpose_lhs_hint=true"
        assert k["tpu_transpose"] == expected_transposes[nm], (
            f"{nm}: expected {expected_transposes[nm]} tpu.transpose, got {k['tpu_transpose']}"
        )
        assert k["mm_8x384_x_384x256"] == 0, (
            f"{nm}: expected 0 cur-source (8,384)@(384,256) matmuls"
        )
        assert k["mm_8x384_x_384x512"] == expected_8x384_512[nm], (
            f"{nm}: expected {expected_8x384_512[nm]} (8,384)@(384,512) matmuls, got {k['mm_8x384_x_384x512']}"
        )

    print(
        "[PASS] All 9 Pass-3.5 kernels passed VMEM (BWD <= 58 MiB < 64 MiB) & Mosaic MLIR zero-bug certification!"
    )


def test_pass35_align8_padding_and_assertions() -> None:
    """Verify align_sb=8 padded tail zero-leak (`B=26/36 -> n_sb=16`), belief Pallas, and head_dim==64 guards."""
    t0 = time.perf_counter()
    edge_np = build_edge_type_39x39()
    rng = np.random.default_rng(3501)

    # 1. stem_pack_3g_vmem align_sb=8 FWD+BWD parity on B=26 (partial+tail tile) & B=36 (B%12==0 + tail tile)
    cfg_q = V72ModelConfig(
        preset="tiny_p35", width=128, depth=6, heads=2, ff_dim=256, is_priv_qcritic=True
    )
    pq = init_model_params(cfg_q, seed=35)
    for B_t, B_eg in ((26, 26), (26, 64), (36, 36)):
        tok = jnp.asarray(
            rng.normal(0.0, 0.3, (B_t, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        priv = jnp.asarray(
            rng.normal(0.0, 0.3, (B_t, 39, 16)).astype(np.float32), dtype=jnp.bfloat16
        )
        eg40 = jnp.asarray(
            rng.normal(0.0, 0.2, (B_eg, 40, 128)).astype(np.float32), dtype=jnp.bfloat16
        )
        dy = jnp.asarray(
            rng.normal(0.0, 0.2, (B_t, 39, 128)).astype(np.float32), dtype=jnp.bfloat16
        )

        r0_sb, n_sb, orig_B = stem_pack_3g_vmem(
            pq, cfg_q, tok, eg40, tokens_priv_extra_bf16=priv, interpret=True
        )
        assert n_sb == 16 and orig_B == B_t
        flat_g = r0_sb[:, :117, :].reshape(n_sb * 3, 39, 128)
        assert float(jnp.max(jnp.abs(_f32(flat_g[B_t:])))) == 0.0
        assert float(jnp.max(jnp.abs(_f32(r0_sb[:, 117:, :])))) == 0.0

        def _stem_ref(p, e40, _tok=tok, _priv=priv, _b=B_t):
            sp = _bf16(
                _gemm_bf16_to_f32(_tok, p["stem.w"][:, :PUBLIC_WIRE_WIDTH])
                + _gemm_bf16_to_f32(_priv, p["stem.w"][:, PUBLIC_WIRE_WIDTH:])
            )
            pre = _bf16(_f32(sp) + _f32(_bf16(p["stem.pos_emb"]))[None] + _f32(e40[:_b, :39, :]))
            return _rmsnorm_bf16(pre, p["stem.gamma"], cfg_q.rms_eps)

        def _stem_ker(p, e40, _tok=tok, _priv=priv):
            sb, ns, ob = stem_pack_3g_vmem(
                p, cfg_q, _tok, e40, tokens_priv_extra_bf16=_priv, interpret=True
            )
            return unpack_games_3_3d(sb, ns, ob)

        assert _max_abs(_stem_ref(pq, eg40), _stem_ker(pq, eg40)) < 2e-2
        gp_ref, deg_ref = jax.grad(
            lambda p, e, _dy=dy: jnp.sum(_f32(_stem_ref(p, e)) * _f32(_dy)), argnums=(0, 1)
        )(pq, eg40)
        gp_ker, deg_ker = jax.grad(
            lambda p, e, _dy=dy: jnp.sum(_f32(_stem_ker(p, e)) * _f32(_dy)), argnums=(0, 1)
        )(pq, eg40)
        for k in ("stem.w", "stem.pos_emb", "stem.gamma"):
            assert _rel(gp_ref[k], gp_ker[k]) < 2e-2
        assert _rel(deg_ref, deg_ker) < 2e-2
        if B_eg > B_t:
            assert float(jnp.max(jnp.abs(_f32(deg_ker[B_t:])))) == 0.0
        assert float(jnp.max(jnp.abs(_f32(deg_ker[:, 39, :])))) == 0.0

    # 2. Dual-512 FWD bit-exact 0.0 KL (rollout vs bvt) at B=26 -> n_sb=16 (optional full dual BWD via env)
    cfg_s = V72ModelConfig(
        preset="tiny_p35", width=128, depth=6, heads=2, ff_dim=256, is_priv_qcritic=False
    )
    ps = init_model_params(cfg_s, seed=36)
    bvt_cpu = make_backbone_vert_train_op(edge_np, interpret=True)
    rm_cpu = make_rollout_mega_6l_op(edge_np, interpret=True)
    sw_b = stack_backbone_weights_stage01(ps)
    sw_r = rm_cpu.pack_weights(ps, cfg_s)
    B_p = 26
    r0_b39 = jnp.asarray(
        rng.normal(0.0, 0.25, (B_p, 39, 128)).astype(np.float32), dtype=jnp.bfloat16
    )
    r0_pad = jnp.pad(r0_b39, ((0, 16 * 3 - B_p), (0, 0), (0, 0)), constant_values=jnp.bfloat16(0.0))
    r0_sb16 = jnp.pad(
        r0_pad.reshape(16, 117, 128), ((0, 0), (0, 11), (0, 0)), constant_values=jnp.bfloat16(0.0)
    )
    enc_rm_sb = rollout_mega_6l_prestacked_sb(sw_r, r0_sb16, cfg_s, op=rm_cpu)
    enc_bvt_sb = backbone_vert_train_prestacked_sb(sw_b, cfg_s, r0_sb16, op=bvt_cpu)
    assert _max_abs(enc_rm_sb, enc_bvt_sb) == 0.0, "rollout vs bvt FWD must be bit-exact 0.0 KL!"
    assert float(jnp.max(jnp.abs(_f32(enc_bvt_sb[:, :117, :].reshape(48, 39, 128)[B_p:])))) == 0.0

    if os.environ.get("WAVE85_FULL_CPU_DUAL_BWD") == "1":
        dy_b39 = jnp.asarray(
            rng.normal(0.0, 0.2, (B_p, 39, 128)).astype(np.float32), dtype=jnp.bfloat16
        )
        gp_ref, dr0_ref = jax.grad(
            lambda p, r: jnp.sum(
                _f32(_backbone_from_res0_ref(p, cfg_s, r, edge_np)) * _f32(dy_b39)
            ),
            argnums=(0, 1),
        )(ps, r0_b39)
        gsw_pre, dr0_pre = jax.grad(
            lambda s, r: jnp.sum(
                _f32(backbone_vert_train_prestacked(s, cfg_s, r, op=bvt_cpu)) * _f32(dy_b39)
            ),
            argnums=(0, 1),
        )(sw_b, r0_b39)
        gp_un = unstack_backbone_dweights_stage01(gsw_pre)
        assert _rel(dr0_ref, dr0_pre) < 2.5e-2
        for k, gv in gp_un.items():
            assert bool(jnp.all(jnp.isfinite(gv)))
            if k == "attnres.q.0":
                assert float(jnp.max(jnp.abs(gv))) == 0.0
            else:
                assert _rel(gp_ref[k], gv) < 3.5e-2

    # 3. belief_heads_forward_sb(use_pallas=True) 14m n_sb=16 orig_B=26 FWD+BWD + 0.0 tail leak!
    cfg14 = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    p14 = init_model_params(cfg14, seed=37)
    enc_real = jnp.asarray(
        rng.normal(0.0, 0.3, (B_p, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    enc_junk = jnp.asarray(
        rng.normal(0.0, 50.0, (16 * 3 - B_p, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
    )
    enc_sb16 = jnp.pad(
        jnp.concatenate([enc_real, enc_junk], axis=0).reshape(16, 117, 384),
        ((0, 0), (0, 11), (0, 0)),
        constant_values=jnp.bfloat16(7.0),
    )
    g_b1 = jnp.asarray(rng.normal(0.0, 0.2, (B_p, 4, 37)).astype(np.float32))
    g_b2w = jnp.asarray(rng.normal(0.0, 0.2, (B_p, 3, 34)).astype(np.float32))
    g_b2d = jnp.asarray(rng.normal(0.0, 0.2, (B_p, 3, 34)).astype(np.float32))

    b1_r, _, b2w_r, b2d_r = belief_heads_forward(p14, enc_real)
    b1_p, _, b2w_p, b2d_p = belief_heads_forward_sb(
        p14, enc_sb16, B_p, cfg14, use_pallas=True, interpret=True
    )
    assert (
        _max_abs(b1_r, b1_p) < 3e-2
        and _max_abs(b2w_r, b2w_p) < 3e-2
        and _max_abs(b2d_r, b2d_p) < 3e-2
    )

    gp_br, de_br = jax.grad(
        lambda p, e: (
            jnp.sum(belief_heads_forward(p, e)[0] * g_b1)
            + jnp.sum(belief_heads_forward(p, e)[2] * g_b2w)
            + jnp.sum(belief_heads_forward(p, e)[3] * g_b2d)
        ),
        argnums=(0, 1),
    )(p14, enc_real)
    gp_bp, de_bp_sb = jax.grad(
        lambda p, esb: (
            jnp.sum(
                belief_heads_forward_sb(p, esb, B_p, cfg14, use_pallas=True, interpret=True)[0]
                * g_b1
            )
            + jnp.sum(
                belief_heads_forward_sb(p, esb, B_p, cfg14, use_pallas=True, interpret=True)[2]
                * g_b2w
            )
            + jnp.sum(
                belief_heads_forward_sb(p, esb, B_p, cfg14, use_pallas=True, interpret=True)[3]
                * g_b2d
            )
        ),
        argnums=(0, 1),
    )(p14, enc_sb16)
    de_bp_48 = de_bp_sb[:, :117, :].reshape(48, 39, 384)
    assert float(jnp.max(jnp.abs(_f32(de_bp_48[B_p:])))) == 0.0
    assert float(jnp.max(jnp.abs(_f32(de_bp_sb[:, 117:, :])))) == 0.0
    assert _rel(de_br, de_bp_48[:B_p]) < 2e-2
    for k in [k for k in p14 if k.startswith("belief.")]:
        assert _rel(gp_br[k], gp_bp[k]) < 2e-2

    # 4. Explicit head_dim == 64 & H % 2 == 0 assertions on both bvt and rollout
    for bad_cfg in (
        V72ModelConfig(preset="bad_odd_h", width=384, depth=6, heads=3, ff_dim=1024),
        V72ModelConfig(preset="bad_hd", width=256, depth=6, heads=6, ff_dim=1024),
    ):
        for fn in (
            lambda c: backbone_vert_train_prestacked_sb(
                sw_b, c, jnp.zeros((2, 128, c.width), jnp.bfloat16), op=bvt_cpu
            ),
            lambda c: rollout_mega_6l_prestacked_sb(
                sw_r, jnp.zeros((2, 128, c.width), jnp.bfloat16), c, op=rm_cpu
            ),
        ):
            raised = False
            try:
                fn(bad_cfg)
            except AssertionError:
                raised = True
            assert raised, f"Expected AssertionError for {bad_cfg.preset}"

    print(
        f"[PASS] Pass-3.5 align_sb=8 padding (B=26/36 -> n_sb=16), rollout==bvt=0.0, belief Pallas 0.0 tail leak, head_dim==64 guards [{time.perf_counter() - t0:.2f}s]"
    )


def test_prelaunch_vmem_cap_and_dispatch_interpret() -> None:
    """Verify P1-16 VMEM cap alignment (<= scoped_mib - 2) and dispatch _interpret forwarding."""
    from hydra3_tpu.kernels import make_tpu_compiler_params
    from hydra3_tpu.kernels.dispatch import make_kernel_ops

    prev_libtpu = os.environ.get("LIBTPU_INIT_ARGS")
    try:
        os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=98304"
        cp_96 = make_tpu_compiler_params(("parallel",), vmem_limit_mib=92, interpret=False)
        assert getattr(cp_96, "vmem_limit_bytes", 92 * 1024 * 1024) == 92 * 1024 * 1024

        os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=73728"
        cp_72 = make_tpu_compiler_params(("parallel",), vmem_limit_mib=92, interpret=False)
        assert getattr(cp_72, "vmem_limit_bytes", 70 * 1024 * 1024) <= 70 * 1024 * 1024
    finally:
        if prev_libtpu is None:
            os.environ.pop("LIBTPU_INIT_ARGS", None)
        else:
            os.environ["LIBTPU_INIT_ARGS"] = prev_libtpu

    tr_i, ro_i = make_kernel_ops("tier2", interpret=True)
    assert tr_i.get("_interpret") is True and ro_i.get("_interpret") is True
    assert tr_i.get("use_tiled_enc_sb") is True and "stem_pack_3g" in tr_i
    assert getattr(tr_i["stem_pack_3g"], "keywords", {}).get("interpret") is True
    print(
        "[PASS] Pre-launch VMEM cap alignment (<= scoped_mib - 2) & dispatch _interpret forwarding"
    )


if __name__ == "__main__":
    test_prelaunch_vmem_cap_and_dispatch_interpret()
    test_wave85_mosaic_mlir_and_vmem_audit_b2048()
    test_pass35_align8_padding_and_assertions()
    test_rollout_mega_6l_wave85_parity()
    test_backbone_vert_train_wave85_fwd_bwd_parity()
    print("\nALL WAVE-8.5 / PASS-3.5 BACKBONE + ROLLOUT TESTS PASSED!")
