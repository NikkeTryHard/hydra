from __future__ import annotations

import re

try:
    from _wave148c_backbone_fwd_sol_common import (
        Any,
        V72ModelConfig,
        bm,
        build_edge_type_39x39,
        expected_param_specs,
        export,
        jax,
        jax_mesh,
        jnp,
        rm,
        time,
    )
except ModuleNotFoundError:
    from tests._wave148c_backbone_fwd_sol_common import (
        Any,
        V72ModelConfig,
        bm,
        build_edge_type_39x39,
        expected_param_specs,
        export,
        jax,
        jax_mesh,
        jnp,
        rm,
        time,
    )


def test_5_offline_tpu_v6e_mlir_exports() -> None:
    """Offline TPU `v6 lite` MLIR export for `rollout_6l` and `bvt_1x6_fwd` (`W=256` & `W=384`)."""
    et = build_edge_type_39x39()
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    t0 = time.perf_counter()

    def _export_ro(preset: str, n_sb: int, d1024: bool) -> str:
        cfg = V72ModelConfig.from_preset(preset)
        specs = expected_param_specs(cfg)
        p_s = {k: jax.ShapeDtypeStruct(sh, jnp.float32) for k, sh in specs.items()}
        sw = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.eval_shape(lambda p: rm.pack_mini_rollout_weights(p, cfg, edge_type_39=et), p_s),
        )
        x_s = jax.ShapeDtypeStruct((n_sb, 128, cfg.width), jnp.bfloat16)
        op = rm.make_rollout_mini_noar_op(et, interpret=False, fwd_dual1024=d1024)
        with jax.sharding.use_abstract_mesh(mesh):
            return export.export(
                jax.jit(lambda x, s: op.run_prestacked_sb(s, cfg, x)), platforms=("tpu",)
            )(x_s, sw).mlir_module()

    def _export_tr(preset: str, n_sb: int, d1024: bool) -> str:
        cfg = V72ModelConfig.from_preset(preset)
        specs = expected_param_specs(cfg)
        p_s = {k: jax.ShapeDtypeStruct(sh, jnp.float32) for k, sh in specs.items()}
        sw = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype),
            jax.eval_shape(lambda p: bm.pack_mini_backbone_train_weights(p, et, cfg=cfg), p_s),
        )
        x_s = jax.ShapeDtypeStruct((n_sb, 128, cfg.width), jnp.bfloat16)
        op = bm.make_backbone_mini_noar_op(et, interpret=False, fwd_dual1024=d1024)

        def _fn(x: jax.Array, s: Any) -> Any:
            return jax.grad(
                lambda xx, ss: jnp.mean(op.prestacked_sb(ss, cfg, xx).astype(jnp.float32)),
                argnums=(0, 1),
            )(x, s)

        with jax.sharding.use_abstract_mesh(mesh):
            return export.export(jax.jit(_fn), platforms=("tpu",))(x_s, sw).mlir_module()

    def _assert_imem_bcfg_cap(mlir: str, label: str, cap_kib: int = 850) -> None:
        # Permanent TPU v6e IMEM-safety gate (prevents >4 MiB VLIW overlay DMA thrashing).
        matches = re.findall(
            r'stablehlo\.custom_call @tpu_custom_call[^}]*backend_config = "([^"]+)"', mlir
        )
        assert matches, f"{label}: no tpu_custom_call backend_config found"
        max_kib = max(len(m) for m in matches) / 1024.0
        assert max_kib <= cap_kib, (
            f"{label}: max backend_config={max_kib:.1f} KiB exceeds IMEM cap {cap_kib} KiB"
        )

    # Rollout exports: 5m_clean uses Dual-1024 at n_sb=176/688 and Dual-512 at n_sb=88 / d1024=False;
    # fast12m (W=384) always uses IMEM-clean Dual-512 all-3-pair lockstep (<= 850 KiB bcfg).
    for preset, width in (("5m_clean", 256), ("fast12m", 384)):
        for n_sb, d1024, expect_2048 in (
            (176, True, width == 256),
            (688, True, width == 256),
            (88, True, False),
            (176, False, False),
        ):
            m = _export_ro(preset, n_sb, d1024)
            assert "stablehlo.custom_call @tpu_custom_call" in m
            assert "hydra_rollout_noar_d6_1x6" in m
            d1024_tag = f"{n_sb // 16}x2048x{width}xbf16"
            d512_tag = f"{n_sb // 8}x1024x{width}xbf16"
            assert (d1024_tag in m) == expect_2048 and (d512_tag in m) == (not expect_2048), (
                f"RO {preset} n_sb={n_sb} d1024={d1024}: expect_2048={expect_2048}"
            )
            if preset == "fast12m":
                _assert_imem_bcfg_cap(m, f"RO fast12m n_sb={n_sb} d1024={d1024}")

    # BVT exports: B=2048 (n_sb=688) W=256 Dual-1024 & Dual-512, plus W=384 fast12m 1x6L + 3x2L BWD
    m_tr_1024 = _export_tr("5m_clean", 688, True)
    assert "hydra_bvt_noar_d6_1x6_fwd" in m_tr_1024 and "43x2048x256xbf16" in m_tr_1024
    assert "hydra_bvt_noar_d6_2x3_s0_dual512_bwd" in m_tr_1024
    assert "hydra_bvt_noar_d6_2x3_s1_dual512_bwd" in m_tr_1024

    m_tr_512 = _export_tr("5m_clean", 688, False)
    assert "hydra_bvt_noar_d6_1x6_fwd" in m_tr_512 and "43x2048x256xbf16" not in m_tr_512
    assert "86x1024x256xbf16" in m_tr_512
    assert "hydra_bvt_noar_d6_2x3_s0_dual512_bwd" in m_tr_512

    m_tr_w384 = _export_tr("fast12m", 688, True)
    assert "hydra_bvt_noar_d6_1x6_fwd" in m_tr_w384
    assert "86x1024x384xbf16" in m_tr_w384 and "43x2048x384xbf16" not in m_tr_w384
    for stg in range(3):
        assert f"hydra_bvt_noar_d6_s{stg}_dual512_bwd" in m_tr_w384
    _assert_imem_bcfg_cap(m_tr_w384, "BVT fast12m FWD+BWD")

    print(
        f"[PASS] Test 5: Offline TPU v6 lite MLIR exports "
        f"(rollout n_sb=176/688/88 + bvt W=256/384, {time.perf_counter() - t0:.2f}s)",
        flush=True,
    )
