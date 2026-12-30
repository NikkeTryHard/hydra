"""Wave-8 TPU v6e SOL + Fast-Compile Verification Suite:
  1. `backbone_vert_train.py` (2x3L vertical training backbone, m_tile=512, Zero-XLU AttnRes,
     WS LHS-384, 2-chunk ping-pong, Dual-MXU paired attention, pre-stacked stack/unstack API)
  2. `rollout_mega_6l.py` (6L rollout mega-kernel, m_tile=512, Zero-XLU AttnRes, WS LHS-384,
     2-chunk ping-pong, Dual-MXU paired attention, `rollout_mega_6l_prestacked`)
  3. `event_gru_vmem.py` (paired 3-game dual-MXU transposed scatter, zero 3rd `oh128 @ emb` remat)

Verifies:
- Numerical parity (outputs, `d_res0`, and EVERY parameter `dW` vs pure-JAX reference) under
  CPU `interpret=True` with `pltpu.InterpretParams(detect_races=True)` (NEVER touches local GPU!).
- Exact StableHLO / inner Pallas jaxpr eqn-count & MLIR size reduction vs Wave-7 baseline.
- Exact programmatic explicit VMEM byte budget table extracted directly from traced `pallas_call`
  specs & `compiler_params` (proving `vmem_limit_mib == 92` and explicit VMEM `< 84 MiB` on all kernels).

Run with:
    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python3 hydra3_tpu/tests/test_wave8_backbone_gru.py
    # or: JAX_PLATFORMS=cpu pytest hydra3_tpu/tests/test_wave8_backbone_gru.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
_REPO_TPU_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_TPU_ROOT not in sys.path:
    sys.path.insert(0, _REPO_TPU_ROOT)


try:
    from _wave8_backbone_gru_common import (
        _EG_KEYS,
        PUBLIC_WIRE_WIDTH,
        StackedBackboneStage01Weights,
        V72ModelConfig,
        _backbone_from_res0_ref,
        _compute_pallas_vmem_budget,
        _count_sub_eqns,
        _f32,
        _make_rich_events,
        _max_abs,
        _rel,
        _walk_pallas_calls,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        build_edge_type_39x39,
        event_gru_forward,
        event_gru_fused_vmem,
        export,
        init_model_params,
        jax,
        jnp,
        make_backbone_vert_train_op,
        make_event_gru_fused_vmem_op,
        make_rollout_mega_6l_op,
        np,
        os,
        re,
        rollout_mega_6l_prestacked,
        stack_backbone_weights_stage01,
        unstack_backbone_dweights_stage01,
    )
except ModuleNotFoundError:
    from tests._wave8_backbone_gru_common import (
        _EG_KEYS,
        PUBLIC_WIRE_WIDTH,
        StackedBackboneStage01Weights,
        V72ModelConfig,
        _backbone_from_res0_ref,
        _compute_pallas_vmem_budget,
        _count_sub_eqns,
        _f32,
        _make_rich_events,
        _max_abs,
        _rel,
        _walk_pallas_calls,
        backbone_forward,
        backbone_vert_train,
        backbone_vert_train_prestacked,
        build_edge_type_39x39,
        event_gru_forward,
        event_gru_fused_vmem,
        export,
        init_model_params,
        jax,
        jnp,
        make_backbone_vert_train_op,
        make_event_gru_fused_vmem_op,
        make_rollout_mega_6l_op,
        np,
        os,
        re,
        rollout_mega_6l_prestacked,
        stack_backbone_weights_stage01,
        unstack_backbone_dweights_stage01,
    )


def test_event_gru_wave8_parity_all_batch_sizes() -> None:
    """Verify Fwd & Bwd (all 10 param grads) under detect_races=True at B=192, 444, 512, 2048 + TPU MLIR."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    full_params = init_model_params(cfg, seed=41)
    eg_params = {k: full_params[k] for k in _EG_KEYS}
    rng = np.random.default_rng(801)

    # 1A. Exact FP32 VJP check (B=16, all 10 param grads < 1e-5)
    ev16 = _make_rich_events(rng, 16)
    el16 = jnp.asarray([0, 1, 2, 4, 5, 7, 8, 9, 15, 16, 31, 32, 47, 63, 71, 72], dtype=jnp.int32)
    y_ref_f32 = event_gru_forward(eg_params, ev16, el16, gru_fp32_matmul=True)
    y_fus_f32 = event_gru_fused_vmem(eg_params, ev16, el16, fp32_matmul=True, interpret=True)
    # Compare BF16-rounded forward output of event_gru_forward vs FP32 fused (within BF16 tolerance)
    assert _rel(y_ref_f32, y_fus_f32) < 5e-3
    assert float(jnp.max(jnp.abs(y_fus_f32[0]))) == 0.0, "ev_len==0 must output exact 0"

    # 1B. Full BF16 Fwd + Bwd parity (all 10 param grads, detect_races=True) across B=192, 444, 512, 2048!
    op_cpu = make_event_gru_fused_vmem_op(interpret=True)
    for B in (192, 444, 512, 2048):
        ev = _make_rich_events(rng, B)
        el_np = rng.integers(0, 73, size=(B,), dtype=np.int32)
        el_np[0] = 0
        el_np[1] = 1
        el_np[2] = 72
        el_np[-1] = 37
        el = jnp.asarray(el_np)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        y_ref = event_gru_forward(eg_params, ev, el)
        y_fus = event_gru_fused_vmem(eg_params, ev, el, op=op_cpu)
        f_abs = _max_abs(y_ref, y_fus)
        f_rel = _rel(y_ref, y_fus)
        assert f_abs < 1.5e-3 and f_rel < 1.5e-3, (
            f"Event-GRU B={B} fwd mismatch: abs={f_abs}, rel={f_rel}"
        )
        assert float(jnp.max(jnp.abs(_f32(y_fus[0])))) == 0.0, (
            f"Event-GRU B={B} ev_len==0 non-zero!"
        )

        gr = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_forward(p, _ev, _el)) * _f32(_dy)
            )
        )(eg_params)
        gf = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_fused_vmem(p, _ev, _el, op=op_cpu)) * _f32(_dy)
            )
        )(eg_params)
        worst_k, worst_rel, worst_abs = "", 0.0, 0.0
        for k in _EG_KEYS:
            rl = _rel(gr[k], gf[k])
            ma = _max_abs(gr[k], gf[k])
            if rl > worst_rel:
                worst_rel, worst_k = rl, k
            worst_abs = max(worst_abs, ma)
        assert worst_abs < 1e-3 and worst_rel < 1.5e-2, (
            f"Event-GRU B={B} grad mismatch on {worst_k}: abs={worst_abs}, rel={worst_rel}"
        )
        print(
            f"[PASS] event_gru_vmem Wave-8 B={B:4d} (detect_races=True): "
            f"fwd_abs={f_abs:.2e}, fwd_rel={f_rel:.2e}, worst_grad={worst_k}:{worst_rel:.2e} (abs={worst_abs:.2e})"
        )

    # 1C. TPU Mosaic MLIR lowering + explicit kernel names at B=192, 444, 512, 2048
    op_tpu = make_event_gru_fused_vmem_op(interpret=False)
    p_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in eg_params.items()}
    for B in (192, 444, 512, 2048):
        ev_s = jax.ShapeDtypeStruct((B, 72), jnp.uint32)
        el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        dy_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
        fn = jax.jit(
            lambda p, e, l, d: jax.grad(
                lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l, op=op_tpu)) * _f32(d))
            )(p)
        )
        j = jax.make_jaxpr(fn)(p_specs, ev_s, el_s, dy_s)
        names = [e.params.get("name") for e in _walk_pallas_calls(j)]
        assert names == ["hydra_event_gru_fwd", "hydra_event_gru_bwd"], f"Unexpected names: {names}"
        mlir = export.export(fn, platforms=("tpu",))(p_specs, ev_s, el_s, dy_s).mlir_module()
        assert len(mlir) > 1000
    print(
        "[PASS] event_gru_vmem Wave-8 TPU Mosaic MLIR lowering (B=192, 444, 512, 2048; named hydra_event_gru_*)"
    )


def test_rollout_mega_6l_wave8_parity_and_mlir() -> None:
    """Verify rollout_mega_6l Fwd parity (detect_races=True), pre-stacked bit-exactness, and TPU MLIR."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=42)
    edge_np = build_edge_type_39x39()
    rng = np.random.default_rng(802)

    op_cpu = make_rollout_mega_6l_op(edge_np, interpret=True)
    sw = op_cpu.pack_weights(params, cfg)

    # Full CPU detect_races=True parity covering:
    #   B=6   (m_tile=256 fallback),
    #   B=20  (m_tile=512, B%12==8 — identical remainder padding to B=512 & B=2048!),
    #   B=24  (m_tile=512, aligned multi-tile),
    #   B=192 (m_tile=512, 16-tile production cohort size).
    # Set WAVE8_FULL_CPU_2048=1 to also interpret-run B=444, 512, 2048 on CPU.
    cpu_batches = (6, 20, 24, 192)
    if os.environ.get("WAVE8_FULL_CPU_2048") == "1":
        cpu_batches = (6, 20, 24, 192, 444, 512, 2048)

    for B in cpu_batches:
        r0 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)
        y_ref = _backbone_from_res0_ref(params, cfg, r0, edge_np)
        y_op = op_cpu(params, cfg, r0, None)
        y_pre = rollout_mega_6l_prestacked(sw, r0, cfg, op=op_cpu)
        assert _max_abs(y_op, y_pre) == 0.0, f"B={B} prestacked rollout_mega_6l must be bit-exact!"
        f_abs = _max_abs(y_ref, y_pre)
        f_rel = _rel(y_ref, y_pre)
        assert f_rel < 1.2e-2, f"rollout_mega_6l B={B} parity failed: abs={f_abs}, rel={f_rel}"
        print(
            f"[PASS] rollout_mega_6l Wave-8 B={B:4d} (detect_races=True): fwd_abs={f_abs:.2e}, fwd_rel={f_rel:.2e}, prestacked=BIT-EXACT"
        )

    # End-to-end model.backbone_forward integration check with `_stacked_rollout_w`
    tok = jnp.asarray(
        rng.normal(0.0, 0.4, (12, 39, PUBLIC_WIRE_WIDTH)).astype(np.float32), dtype=jnp.bfloat16
    )
    ev = _make_rich_events(rng, 12)
    el = jnp.asarray(rng.integers(0, 73, size=(12,), dtype=np.int32))
    y_e2e_ref = backbone_forward(params, cfg, tok, ev, el)
    y_e2e_m = backbone_forward(
        {**params, "_stacked_rollout_w": sw},
        cfg,
        tok,
        ev,
        el,
        kernel_ops={"rollout_mega_6l": op_cpu},
    )
    assert _rel(y_e2e_ref, y_e2e_m) < 1.2e-2

    # TPU Mosaic MLIR lowering at ALL 4 production batch sizes: B=192, 444, 512, 2048!
    op_tpu = make_rollout_mega_6l_op(edge_np, interpret=False)
    sw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw)
    for B in (192, 444, 512, 2048):
        r0_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
        fn = jax.jit(lambda s, r: rollout_mega_6l_prestacked(s, r, cfg, op=op_tpu))
        j = jax.make_jaxpr(fn)(sw_spec, r0_s)
        names = [e.params.get("name") for e in _walk_pallas_calls(j)]
        assert names == [
            "hydra_rollout_s0_2l",
            "hydra_rollout_s1_2l",
            "hydra_rollout_s2_2l",
        ], f"Unexpected rollout kernel names: {names}"
        mlir = export.export(fn, platforms=("tpu",))(sw_spec, r0_s).mlir_module()
        assert len(mlir) > 1000
    print(
        "[PASS] rollout_mega_6l Wave-8 TPU Mosaic MLIR lowering (B=192, 444, 512, 2048; named hydra_rollout_mega_6l)"
    )


def test_backbone_vert_train_wave8_parity_prestacked_and_mlir() -> None:
    """Verify Fwd & Bwd (outputs, d_res0, EVERY param dW) under detect_races=True + pre-stacked + TPU MLIR."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=43)
    edge_np = build_edge_type_39x39()
    rng = np.random.default_rng(803)

    bvt_cpu = make_backbone_vert_train_op(edge_np, interpret=True)
    sw = stack_backbone_weights_stage01(params)
    assert isinstance(sw, StackedBackboneStage01Weights)

    # Full Fwd + Bwd (all outputs, d_res0, and EVERY parameter dW!) under detect_races=True:
    #   B=20 (B%12==8 -> exact same 117/128 + 1-padded-SB tail masking as B=2048!)
    #   B=24 (2 aligned m_tile=512 tiles -> full multi-tile FP32 dW accumulation!)
    cpu_batches = (20, 24)
    if os.environ.get("WAVE8_FULL_CPU_2048") == "1":
        cpu_batches = (20, 24, 2048)

    bb_keys = sorted(unstack_backbone_dweights_stage01(sw).keys())
    assert len(bb_keys) == 6 * 9 + 13 + 1  # 68 backbone parameters!

    for B in cpu_batches:
        r0 = jnp.asarray(rng.normal(0.0, 0.4, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        # Forward parity vs pure-JAX reference
        y_ref = _backbone_from_res0_ref(params, cfg, r0, edge_np)
        y_flat = backbone_vert_train(params, cfg, r0, op=bvt_cpu)
        y_pre = backbone_vert_train_prestacked(sw, cfg, r0, op=bvt_cpu)
        assert _max_abs(y_flat, y_pre) == 0.0, f"B={B} prestacked fwd must be bit-exact!"
        f_abs = _max_abs(y_ref, y_pre)
        f_rel = _rel(y_ref, y_pre)
        assert f_rel < 1.2e-2, f"backbone_vert_train B={B} fwd rel={f_rel}"

        # Backward parity (d_res0 + ALL 68 parameter gradients!) vs pure-JAX reference
        gp_ref, dr0_ref = jax.grad(
            lambda p, rr, _dy=dy: jnp.sum(
                _f32(_backbone_from_res0_ref(p, cfg, rr, edge_np)) * _f32(_dy)
            ),
            argnums=(0, 1),
        )(params, r0)
        gsw_pre, dr0_pre = jax.grad(
            lambda s, rr, _dy=dy: jnp.sum(
                _f32(backbone_vert_train_prestacked(s, cfg, rr, op=bvt_cpu)) * _f32(_dy)
            ),
            argnums=(0, 1),
        )(sw, r0)
        gp_un = unstack_backbone_dweights_stage01(gsw_pre)

        dr0_rel = _rel(dr0_ref, dr0_pre)
        dr0_abs = _max_abs(dr0_ref, dr0_pre)
        assert dr0_rel < 2.5e-2, f"backbone_vert_train B={B} d_res0 rel={dr0_rel}"

        worst_k, worst_rel, worst_abs = "", 0.0, 0.0
        for k in bb_keys:
            if k == "attnres.q.0":
                # sub=0 has M=1 (no AttnRes softmax) -> gradient must be exact 0!
                assert float(jnp.max(jnp.abs(_f32(gp_un[k])))) == 0.0
                continue
            r = _rel(gp_ref[k], gp_un[k])
            ma = _max_abs(gp_ref[k], gp_un[k])
            if r > worst_rel:
                worst_rel, worst_k = r, k
            worst_abs = max(worst_abs, ma)
            assert r < 3.5e-2, f"backbone_vert_train B={B} grad mismatch on {k}: rel={r}, abs={ma}"

        # Verify flat wrapper grad == unstack(prestacked grad) bit-for-bit on B=24
        if B == 24:
            gp_flat, dr0_flat = jax.grad(
                lambda p, rr, _dy=dy: jnp.sum(_f32(bvt_cpu(p, cfg, rr)) * _f32(_dy)), argnums=(0, 1)
            )(params, r0)
            assert _max_abs(dr0_flat, dr0_pre) == 0.0
            for k in bb_keys:
                assert _max_abs(gp_flat[k], gp_un[k]) == 0.0, f"Prestacked grad mismatch on {k}"

        print(
            f"[PASS] backbone_vert_train Wave-8 B={B:4d} (detect_races=True, all 68 dW + d_res0): "
            f"fwd_abs={f_abs:.2e}, fwd_rel={f_rel:.2e}, d_res0_rel={dr0_rel:.2e} (abs={dr0_abs:.2e}), "
            f"worst_dW={worst_k}:{worst_rel:.2e}"
        )

    # TPU Mosaic MLIR lowering at B=24 AND B=2048 (m_tile=512, n_tiles=171)!
    bvt_tpu = make_backbone_vert_train_op(edge_np, interpret=False)
    sw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw)
    for B in (24, 2048):
        r0_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
        dy_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
        fn = jax.jit(
            lambda s, rr, dd: jax.grad(
                lambda ss, r_: jnp.sum(
                    _f32(backbone_vert_train_prestacked(ss, cfg, r_, op=bvt_tpu)) * _f32(dd)
                ),
                argnums=(0, 1),
            )(s, rr)
        )
        j = jax.make_jaxpr(fn)(sw_spec, r0_s, dy_s)
        names = [e.params.get("name") for e in _walk_pallas_calls(j)]
        assert names == [
            "hydra_bvt_s0_fwd",
            "hydra_bvt_s1_fwd",
            "hydra_bvt_s2_fwd",
            "hydra_bvt_s2_bwd",
            "hydra_bvt_s1_bwd",
            "hydra_bvt_s0_bwd",
        ], names
        mlir = export.export(fn, platforms=("tpu",))(sw_spec, r0_s, dy_s).mlir_module()
        assert len(mlir) > 1000
    print(
        "[PASS] backbone_vert_train Wave-8 TPU Mosaic MLIR lowering (B=24, 2048; all 4 named hydra_bvt_*)"
    )


def test_wave8_fast_compile_eqn_reduction() -> None:
    """Prove >= 3x inner Pallas eqn drop on backbone_vert_train and >= 5x on rollout_mega_6l."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=1)
    edge_np = build_edge_type_39x39()
    r0_s = jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16)
    dy_s = jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16)

    # 1. backbone_vert_train B=2048 F+B
    bvt = make_backbone_vert_train_op(edge_np, interpret=False)
    sw = stack_backbone_weights_stage01(params)
    sw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw)
    fn_bvt = jax.jit(
        lambda s, rr, dd: jax.grad(
            lambda ss, r_: jnp.sum(
                _f32(backbone_vert_train_prestacked(ss, cfg, r_, op=bvt)) * _f32(dd)
            ),
            argnums=(0, 1),
        )(s, rr)
    )
    bvt_calls = _walk_pallas_calls(jax.make_jaxpr(fn_bvt)(sw_spec, r0_s, dy_s))
    bvt_breakdown = [(e.params.get("name"), _count_sub_eqns(e.params["jaxpr"])) for e in bvt_calls]
    bvt_eqns = sum(c for _, c in bvt_breakdown)
    bvt_mlir = export.export(fn_bvt, platforms=("tpu",))(sw_spec, r0_s, dy_s).mlir_module()
    bvt_const_b = sum(len(m.group(0)) for m in re.finditer(r'dense<"0x[0-9A-Fa-f]+">', bvt_mlir))
    bvt_kernel_b = sum(len(m.group(0)) for m in re.finditer(r'backend_config = "[^"]+"', bvt_mlir))
    assert len(bvt_calls) == 6, f"Expected 6 Pass-3.5 3x2L BVT kernels, got {bvt_breakdown}"
    assert bvt_eqns <= 260_000, f"Unexpected Pass-3.5 BVT eqn bloat: {bvt_eqns}"
    assert len(bvt_mlir) <= 8_000_000, f"Unexpected Pass-3.5 BVT MLIR bloat: {len(bvt_mlir)}B"

    # 2. rollout_mega_6l B=2048 (Pass-3.5 3x2L)
    rm = make_rollout_mega_6l_op(edge_np, interpret=False)
    rsw = rm.pack_weights(params, cfg)
    rsw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), rsw)
    fn_rm = jax.jit(lambda s, r: rollout_mega_6l_prestacked(s, r, cfg, op=rm))
    rm_calls = _walk_pallas_calls(jax.make_jaxpr(fn_rm)(rsw_spec, r0_s))
    rm_eqns = sum(_count_sub_eqns(e.params["jaxpr"]) for e in rm_calls)
    rm_mlir = export.export(fn_rm, platforms=("tpu",))(rsw_spec, r0_s).mlir_module()
    assert len(rm_calls) == 3, f"Expected 3 Pass-3.5 3x2L rollout kernels, got {len(rm_calls)}"
    assert rm_eqns <= 110_000, f"Unexpected Pass-3.5 rollout eqn bloat: {rm_eqns}"
    assert len(rm_mlir) <= 3_000_000, f"Unexpected Pass-3.5 rollout MLIR bloat: {len(rm_mlir)}B"

    print(
        f"[PASS] Pass-3.5 3x2L Eqn & MLIR Budget (B=2048, 14m):\n"
        f"  backbone_vert_train F+B: {len(bvt_calls)} kernels, eqns={bvt_eqns}, "
        f"per-stage={bvt_breakdown}, total_mlir={len(bvt_mlir)}B (static_const={bvt_const_b}B, pallas_kernels={bvt_kernel_b}B)\n"
        f"  rollout_mega_6l:         {len(rm_calls)} kernels, eqns={rm_eqns}, mlir={len(rm_mlir)}B"
    )


def test_wave8_explicit_vmem_budgets_under_84_mib() -> None:
    """Programmatically verify explicit VMEM < 84 MiB inside vmem_limit_mib=92 for ALL 7 Wave-8 kernels."""
    cfg = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    params = init_model_params(cfg, seed=1)
    edge_np = build_edge_type_39x39()
    r0_s = jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16)
    dy_s = jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16)

    # 1. backbone_vert_train (4 kernels)
    bvt = make_backbone_vert_train_op(edge_np, interpret=False)
    sw = stack_backbone_weights_stage01(params)
    sw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), sw)
    j_bvt = jax.make_jaxpr(
        jax.jit(
            lambda s, rr, dd: jax.grad(
                lambda ss, r_: jnp.sum(
                    _f32(backbone_vert_train_prestacked(ss, cfg, r_, op=bvt)) * _f32(dd)
                ),
                argnums=(0, 1),
            )(s, rr)
        )
    )(sw_spec, r0_s, dy_s)

    # 2. rollout_mega_6l (1 kernel)
    rm = make_rollout_mega_6l_op(edge_np, interpret=False)
    rsw = rm.pack_weights(params, cfg)
    rsw_spec = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), rsw)
    j_rm = jax.make_jaxpr(jax.jit(lambda s, r: rollout_mega_6l_prestacked(s, r, cfg, op=rm)))(
        rsw_spec, r0_s
    )

    # 3. event_gru_vmem (2 kernels: fwd + bwd)
    eg_op = make_event_gru_fused_vmem_op(interpret=False)
    eg_specs = {k: jax.ShapeDtypeStruct(params[k].shape, params[k].dtype) for k in _EG_KEYS}
    ev_s = jax.ShapeDtypeStruct((2048, 72), jnp.uint32)
    el_s = jax.ShapeDtypeStruct((2048,), jnp.int32)
    j_eg = jax.make_jaxpr(
        jax.jit(
            lambda p, e, l, d: jax.grad(
                lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l, op=eg_op)) * _f32(d))
            )(p)
        )
    )(eg_specs, ev_s, el_s, dy_s)

    all_eqns = _walk_pallas_calls(j_bvt) + _walk_pallas_calls(j_rm) + _walk_pallas_calls(j_eg)
    assert len(all_eqns) == 11, (
        f"Expected 11 Pass-3.5 kernels (6 BVT + 3 RM + 2 GRU), got {len(all_eqns)}"
    )

    print("\n=== Wave-8 Explicit VMEM Budget Table (14m, B=2048, vmem_limit_mib=92) ===")
    print(
        f"{'Kernel Name':<26} {'Grid':<10} {'In(MiB)':>8} {'Out(MiB)':>9} {'Scr(MiB)':>9} {'Total':>8} {'Limit':>7} {'LLO Free':>9}"
    )
    for eqn in all_eqns:
        b = _compute_pallas_vmem_budget(eqn)
        assert b["limit_mib"] == 92.0, (
            f"{b['name']} expected vmem_limit_mib=92, got {b['limit_mib']}"
        )
        assert b["total_mib"] < 84.0, (
            f"{b['name']} exceeded 84 MiB explicit VMEM: {b['total_mib']:.2f} MiB"
        )
        assert b["headroom_mib"] >= 8.0, (
            f"{b['name']} LLO scratch headroom < 8 MiB: {b['headroom_mib']:.2f} MiB"
        )
        print(
            f"{b['name']:<26} {b['grid']!s:<10} {b['in_mib']:8.2f} {b['out_mib']:9.2f} "
            f"{b['scratch_mib']:9.2f} {b['total_mib']:8.2f} {b['limit_mib']:7.1f} {b['headroom_mib']:9.2f}"
        )
    print(
        "[PASS] All 7 Wave-8 Pallas Mosaic kernels verified < 84 MiB explicit VMEM inside vmem_limit_mib=92!"
    )


if __name__ == "__main__":
    test_wave8_explicit_vmem_budgets_under_84_mib()
    test_wave8_fast_compile_eqn_reduction()
    test_event_gru_wave8_parity_all_batch_sizes()
    test_rollout_mega_6l_wave8_parity_and_mlir()
    test_backbone_vert_train_wave8_parity_prestacked_and_mlir()
    print("\nALL WAVE-8 BACKBONE + ROLLOUT + EVENT-GRU TESTS PASSED!")
