from __future__ import annotations

try:
    from _stem_pack_3g_packed_common import (
        Any,
        Counter,
        V72ModelConfig,
        contextlib,
        estimate_stem_pack_3g_packed_vmem_mib,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        re,
        sp_packed,
        stem_pack_3g_packed_vmem,
        time,
    )
except ModuleNotFoundError:
    from tests._stem_pack_3g_packed_common import (
        Any,
        Counter,
        V72ModelConfig,
        contextlib,
        estimate_stem_pack_3g_packed_vmem_mib,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        re,
        sp_packed,
        stem_pack_3g_packed_vmem,
        time,
    )


def test_3_vmem_budget_and_tpu_v6e_mlir() -> None:
    """Verify exact physical VMEM <= 6.5 MiB and offline TPU v6 lite MLIR FWD+BWD lowering."""
    # 3a. Exact physical VMEM budget audit across production widths & variants (all <= 6.5 MiB / 92 MiB).
    vmem_checks: list[tuple[str, dict[str, Any]]] = [
        ("W=256 bg=24 FWD Actor+eg", {"W": 256, "bg": 24, "has_eg": True, "is_bwd": False}),
        ("W=256 bg=24 BWD Actor+eg", {"W": 256, "bg": 24, "has_eg": True, "is_bwd": True}),
        (
            "W=256 bg=24 BWD PrivQ+ext+eg",
            {"W": 256, "bg": 24, "has_eg": True, "has_priv": True, "has_ext": True, "is_bwd": True},
        ),
        ("W=384 bg=24 FWD Actor+eg", {"W": 384, "bg": 24, "has_eg": True, "is_bwd": False}),
        (
            "W=384 bg=12 BWD PrivQ+ext+eg",
            {"W": 384, "bg": 12, "has_eg": True, "has_priv": True, "has_ext": True, "is_bwd": True},
        ),
        ("W=512 bg=24 FWD Actor+eg", {"W": 512, "bg": 24, "has_eg": True, "is_bwd": False}),
        ("W=512 bg=24 BWD Actor no_eg", {"W": 512, "bg": 24, "has_eg": False, "is_bwd": True}),
        ("W=512 bg=12 BWD Actor+eg", {"W": 512, "bg": 12, "has_eg": True, "is_bwd": True}),
        (
            "W=512 bg=12 BWD PrivQ+ext+eg",
            {"W": 512, "bg": 12, "has_eg": True, "has_priv": True, "has_ext": True, "is_bwd": True},
        ),
    ]
    for label, kw in vmem_checks:
        est = estimate_stem_pack_3g_packed_vmem_mib(**kw)
        assert est["total_physical_mib"] <= 6.5, (
            f"{label}: physical VMEM {est['total_physical_mib']:.3f} MiB > 6.5 MiB"
        )
        print(
            f"  [VMEM] {label:30s}: phys={est['total_physical_mib']:5.3f} MiB "
            f"(log={est['total_logical_mib']:5.3f}, io2x={est['io_2x_mib']:5.3f}, "
            f"st={est['static_1x_mib']:5.3f}, scr={est['scratch_1x_mib']:5.3f})"
        )

    # 3b. Direct Mosaic MLIR XLU/MXU op-count audit (Wave-147A vs Wave-145C baseline:
    #     72 u32 tpu.transpose -> 1 u32 + 7 bf16 = 8 total (9.0x fewer); 24 Dama MXU -> 6 guarded).
    dev_tpu = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev_tpu
    )
    orig_pc = sp_packed.pl.pallas_call

    def _debug_pc(*a: Any, **kw: Any) -> Any:
        kw["debug"] = True
        return orig_pc(*a, **kw)

    cfg_256 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512)
    p_256 = {
        "stem.w": jax.ShapeDtypeStruct((256, 128), jnp.float32),
        "stem.pos_emb": jax.ShapeDtypeStruct((39, 256), jnp.float32),
        "stem.gamma": jax.ShapeDtypeStruct((256,), jnp.float32),
    }
    tile_2048 = jax.ShapeDtypeStruct((2048, 384), jnp.uint32)
    meta_2048 = jax.ShapeDtypeStruct((2048, 5, 128), jnp.bfloat16)
    eg_2048 = jax.ShapeDtypeStruct((2064, 40, 256), jnp.bfloat16)

    sp_packed.pl.pallas_call = _debug_pc
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            _ = export.export(
                jax.jit(
                    lambda p, t, m, eg: stem_pack_3g_packed_vmem(
                        p, cfg_256, t, m, eg, s3_zero_suited_green=True
                    )[0]
                ),
                platforms=("tpu",),
            )(p_256, tile_2048, meta_2048, eg_2048)
    finally:
        sp_packed.pl.pallas_call = orig_pc

    raw_dbg = buf.getvalue()
    mosaic_mlir = raw_dbg[raw_dbg.find("module {") :]
    op_counts = Counter(re.findall(r"\b(?:tpu|vector|scf)\.[a-z0-9_]+\b", mosaic_mlir))
    tr_sigs = Counter(
        re.findall(r"tpu\.transpose .*?: (vector<[^>]+> -> vector<[^>]+>)", mosaic_mlir)
    )
    mm_sigs = Counter(
        re.findall(
            r"tpu\.matmul .*?: (vector<[^>]+>, vector<[^>]+>, vector<[^>]+> -> vector<[^>]+>)",
            mosaic_mlir,
        )
    )
    n_tr = op_counts["tpu.transpose"]
    n_mm = op_counts["tpu.matmul"]
    n_if = op_counts["scf.if"]
    assert n_tr == 8, f"Expected 8 tpu.transpose (1 u32 + 7 bf16) for bg=24, got {n_tr}: {tr_sigs}"
    assert tr_sigs["vector<128x128xi32> -> vector<128x128xi32>"] == 1
    assert tr_sigs["vector<128x128xbf16> -> vector<128x128xbf16>"] == 7
    assert n_mm == 7, (
        f"Expected 7 tpu.matmul (6 guarded 16x128 Dama + 1 Stem), got {n_mm}: {mm_sigs}"
    )
    assert n_if == 7, f"Expected 7 scf.if Dama guards (1 tail + 6x 4-game groups), got {n_if}"
    assert op_counts["tpu.dynamic_gather"] == 0
    assert op_counts["scf.for"] == 0
    print(
        f"  [MOSAIC-OP] W256_bg24 FWD: tpu.transpose={n_tr} (1 i32 + 7 bf16; 9.0x < 72), "
        f"tpu.matmul={n_mm} (6 guarded 16x128 Dama + 1 Stem), scf.if={n_if}, "
        f"tpu.dynamic_rotate={op_counts['tpu.dynamic_rotate']}, vector.load={op_counts['vector.load']}"
    )

    # 3c. Offline TPU v6 lite StableHLO FWD+BWD lowering across B=2048, B=512, B=16.

    export_cases = [
        ("W256_B2048_actor_s3", 256, 2048, False, False, True),
        ("W256_B512_actor", 256, 512, False, False, False),
        ("W256_B16_search_tail", 256, 16, False, False, True),
        ("W512_B2048_priv_ext", 512, 2048, True, True, True),
        ("W512_B512_actor", 512, 512, False, False, False),
    ]
    for label, W, B, is_priv, with_ext, s3_green in export_cases:
        cfg = V72ModelConfig(width=W, depth=2, heads=W // 64, ff_dim=W * 2, is_priv_qcritic=is_priv)
        k_in = 144 if is_priv else 128
        p_s: dict[str, jax.ShapeDtypeStruct] = {
            "stem.w": jax.ShapeDtypeStruct((W, k_in), jnp.float32),
            "stem.pos_emb": jax.ShapeDtypeStruct((39, W), jnp.float32),
            "stem.gamma": jax.ShapeDtypeStruct((W,), jnp.float32),
        }
        if with_ext:
            p_s["stem.w_ext"] = jax.ShapeDtypeStruct((W, 16), jnp.float32)
        tile_s = jax.ShapeDtypeStruct((B, 384), jnp.uint32)
        meta_s = jax.ShapeDtypeStruct((B, 5, 128), jnp.bfloat16)
        eg_s = jax.ShapeDtypeStruct((((B + 23) // 24) * 24, 40, W), jnp.bfloat16)
        priv_s = jax.ShapeDtypeStruct((B, 39, 16), jnp.bfloat16) if is_priv else None
        ext_s = jax.ShapeDtypeStruct((B, 39, 16), jnp.bfloat16) if with_ext else None

        def _loss_and_grad(
            p: dict[str, jax.Array],
            t: jax.Array,
            m: jax.Array,
            eg: jax.Array,
            pr: jax.Array | None,
            ex: jax.Array | None,
            *,
            _cfg: V72ModelConfig = cfg,
            _s3: bool = s3_green,
        ) -> Any:
            def _loss(pp: dict[str, jax.Array], egg: jax.Array) -> jax.Array:
                r0_sb, _, _ = stem_pack_3g_packed_vmem(
                    pp,
                    _cfg,
                    t,
                    m,
                    egg,
                    tokens_priv_extra_bf16=pr,
                    tokens_ext_bf16=ex,
                    s3_zero_suited_green=_s3,
                )
                return jnp.mean(r0_sb.astype(jnp.float32))

            return jax.value_and_grad(_loss, argnums=(0, 1))(p, eg)

        t0 = time.perf_counter()
        with jax.sharding.use_abstract_mesh(mesh):
            mlir = export.export(jax.jit(_loss_and_grad), platforms=("tpu",))(
                p_s, tile_s, meta_s, eg_s, priv_s, ext_s
            ).mlir_module()
        dt = time.perf_counter() - t0
        assert "stablehlo.custom_call @tpu_custom_call" in mlir, (
            f"{label}: missing @tpu_custom_call"
        )
        assert "hydra_stem_pack_3g_packed_fwd" in mlir, f"{label}: missing FWD custom call"
        assert "hydra_stem_pack_3g_packed_bwd" in mlir, f"{label}: missing BWD custom call"
        assert "stablehlo.scatter" not in mlir, f"{label}: unexpected stablehlo.scatter"
        assert "stablehlo.gather" not in mlir, f"{label}: unexpected stablehlo.gather"
        assert "stablehlo.dynamic_gather" not in mlir, f"{label}: unexpected dynamic_gather"
        assert "stablehlo.dynamic_slice" not in mlir, f"{label}: unexpected dynamic_slice"
        assert "tpu.dynamic_gather" not in mlir, f"{label}: unexpected tpu.dynamic_gather"
        assert "scf.for" not in mlir, f"{label}: unexpected scf.for"
        assert "transpose_lhs_hint = true" not in mlir, f"{label}: unexpected transpose_lhs_hint"
        print(
            f"  [MLIR] {label:22s}: OK ({dt:.2f}s, {len(mlir):6d} B, 0 scatter, 0 gather, FWD+BWD @tpu_custom_call)"
        )
    print("[PASS] Test 3: Physical VMEM <= 6.5 MiB & offline TPU v6 lite MLIR FWD+BWD audit")
