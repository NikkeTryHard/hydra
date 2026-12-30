"""Wave-148D (Option 2C) Verification: Single-Kernel Fused `Event-GRU + Bit-Packed Stem`.

Verifies Option 2C (`event_gru_stem_packed_vmem.py`) end-to-end:
1. `supports_event_gru_stem_packed(...)` guards (`fp32_matmul`, `B % 512`, `W % 128`, `k_pub`,
   `align_sb`, `T in {72, 96, 112}`, VMEM <= 78 MiB), hard runtime `ValueError` checks, exact
   physical VMEM audit (`<= 28 RO / 37 TRN / 55 BWD MiB`), AND offline `TPU v6 lite` Mosaic MLIR
   exports (verifying `0` `stablehlo.scatter`/`gather`/`dynamic_slice`, zero illegal `i1`, and
   single-pass BWD static `tpu.transpose <= 58`).
2. `B=512` (`n_b=1`) real Pallas `interpret=True` parity vs unfused Pallas (`event_gru_fused_vmem`
   -> `stem_pack_3g_packed_vmem`) & exact BF16 reference across: active skewed events (exact
   `_pack_scatter_meta_n` bitfields incl. `kind=9` DoraReveal & `tile37=34..37`), all-zero events,
   `no_dama` (skipped `scf.if`), `bfloat16` params, `align_sb=1`, and `W=384 + priv + ext + S3`.
3. `B=1024` (`n_b=2`) straddling `carry_r0` boundary `SB 170 = [g510, g511 | g512]`, empty tile 0
   -> active tile 1, partial `SB 341 = [g1023, 0, 0]` + tail zeros, and `retro_residual=True`
   across all 3 `t_chunks` (`1..72`).
4. `B=1536` (`n_b=3`) all 3 tile phases `bi % 3 in {0, 1, 2}` (`SB 170` & `SB 341`, exact `512`
   SBs, `0` tail zeros), including `0 -> 0 -> active` and `active -> 0 -> active` with
   `retro_event_pool=True`.

Set `WAVE148D_FULL_CPU=1` to include extended multi-shape CPU suites (`bf16` params, `align_sb=1`,
`W=384+priv+ext`, `B=1024` carry+`retro_residual`, `B=1536` all 3 phases); set
`WAVE148D_DETECT_RACES=1` for `detect_races=True` and `WAVE148D_PALLAS_REF=1` for direct unfused
Pallas stem reference (`0-ULP`).
"""

from __future__ import annotations

try:
    from _wave148d_gru_stem_fused_common import (
        _JIT_CACHE,
        SEQ_LEN,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        AbstractMesh,
        Any,
        AxisType,
        V72ModelConfig,
        _assert_clean_mosaic_mlir,
        _compute_vmem_mib,
        _detect_races_enabled,
        _f32,
        _full_cpu_enabled,
        _make_params,
        _pallas_stem_ref_enabled,
        _walk_pallas_calls,
        contextlib,
        estimate_event_gru_stem_packed_vmem_mib,
        event_gru_stem_packed_vmem,
        export,
        fused_mod,
        io,
        jax,
        jax_mesh,
        jnp,
        np,
        supports_event_gru_stem_packed,
        time,
    )
    from _wave148d_gru_stem_fused_refs import _assert_fwd_bwd_parity
except ModuleNotFoundError:
    from tests._wave148d_gru_stem_fused_common import (
        _JIT_CACHE,
        SEQ_LEN,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        AbstractMesh,
        Any,
        AxisType,
        V72ModelConfig,
        _assert_clean_mosaic_mlir,
        _compute_vmem_mib,
        _detect_races_enabled,
        _f32,
        _full_cpu_enabled,
        _make_params,
        _pallas_stem_ref_enabled,
        _walk_pallas_calls,
        contextlib,
        estimate_event_gru_stem_packed_vmem_mib,
        event_gru_stem_packed_vmem,
        export,
        fused_mod,
        io,
        jax,
        jax_mesh,
        jnp,
        np,
        supports_event_gru_stem_packed,
        time,
    )
    from tests._wave148d_gru_stem_fused_refs import _assert_fwd_bwd_parity


def test_1_guards_vmem_and_tpu_v6e_mlir() -> None:
    """Verify supports_event_gru_stem_packed guards, VMEM budgets, and TPU v6 lite Mosaic MLIR."""
    # 1a. supports_event_gru_stem_packed guard matrix
    assert supports_event_gru_stem_packed(B=512, W=256, t_total=72)
    assert supports_event_gru_stem_packed(
        B=2048, W=256, t_total=72, has_priv=True, has_ext=True, retro_residual=True
    )
    assert supports_event_gru_stem_packed(B=2048, W=384, t_total=72, has_priv=True, has_ext=True)
    assert supports_event_gru_stem_packed(B=512, W=256, k_pub=112, align_sb=1)
    assert not supports_event_gru_stem_packed(B=256, W=256)
    assert not supports_event_gru_stem_packed(B=768, W=256)
    assert not supports_event_gru_stem_packed(B=2048, W=256, fp32_matmul=True)
    assert not supports_event_gru_stem_packed(B=2048, W=256, t_total=96, fp32_matmul=True)
    assert not supports_event_gru_stem_packed(B=2048, W=256, t_total=112, fp32_matmul=True)
    assert not supports_event_gru_stem_packed(B=2048, W=256, k_pub=64)
    assert not supports_event_gru_stem_packed(B=2048, W=256, align_sb=0)
    assert not supports_event_gru_stem_packed(B=2048, W=256, align_sb=-4)
    assert not supports_event_gru_stem_packed(B=2048, W=192)
    assert (
        estimate_event_gru_stem_packed_vmem_mib(W=256, t_total=96, is_bwd=True, fp32_matmul=True)[
            "total_physical_mib"
        ]
        > 92.0
    )
    assert (
        estimate_event_gru_stem_packed_vmem_mib(W=256, t_total=112, is_bwd=True, fp32_matmul=True)[
            "total_physical_mib"
        ]
        > 92.0
    )

    # 1b. Hard runtime ValueError enforcement inside event_gru_stem_packed_vmem
    rng = np.random.default_rng(14801)
    cfg256 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512)
    p256 = _make_params(rng, 256)
    ev512 = jnp.zeros((512, 72), dtype=jnp.uint32)
    el512 = jnp.zeros((512,), dtype=jnp.int32)
    t512 = jnp.zeros((512, TOK_TILE_U32_COLS), dtype=jnp.uint32)
    m512 = jnp.zeros((512, TOK_META_ROWS, 128), dtype=jnp.bfloat16)
    for bad_label, call_fn in (
        (
            "fp32_matmul=True",
            lambda: event_gru_stem_packed_vmem(
                p256, cfg256, ev512, el512, t512, m512, fp32_matmul=True
            ),
        ),
        (
            "B=256",
            lambda: event_gru_stem_packed_vmem(
                p256, cfg256, ev512[:256], el512[:256], t512[:256], m512[:256]
            ),
        ),
        (
            "align_sb=0",
            lambda: event_gru_stem_packed_vmem(p256, cfg256, ev512, el512, t512, m512, align_sb=0),
        ),
        (
            "k_pub=64",
            lambda: event_gru_stem_packed_vmem(
                {**p256, "stem.w": jnp.zeros((256, 64), jnp.float32)},
                cfg256,
                ev512,
                el512,
                t512,
                m512,
            ),
        ),
    ):
        try:
            call_fn()
            raise AssertionError(f"Expected ValueError for {bad_label}")
        except ValueError:
            pass

    # 1c. Exact physical VMEM budget walk + offline TPU v6 lite Mosaic MLIR export
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = AbstractMesh((1,), ("x",), axis_types=(AxisType.Auto,), abstract_device=dev)
    full_cpu = _full_cpu_enabled()
    cases: list[tuple[int, int, int, bool, bool, bool, bool]] = [
        (512, 256, 72, False, False, False, True),
        (2048, 256, 72, False, False, False, full_cpu),
        (2048, 256, 72, True, False, False, False),
        (2048, 256, 72, True, True, True, True),
        (2048, 384, 72, False, False, False, False),
        (2048, 384, 72, True, False, False, full_cpu),
    ]
    for B, W, T, has_priv, has_ext, retro_res, do_mlir in cases:
        cfg = V72ModelConfig(width=W, depth=2, heads=4, ff_dim=2 * W)
        k_priv = 16 if has_priv else 0
        k_ext = 16 if has_ext else 0
        n_sb = (((B + 2) // 3 + 7) // 8) * 8

        p_s: dict[str, Any] = {
            "event_gru.emb_table": jax.ShapeDtypeStruct((66, 128), jnp.float32),
            "event_gru.dw1_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
            "event_gru.dw1_b": jax.ShapeDtypeStruct((128,), jnp.float32),
            "event_gru.dw2_w": jax.ShapeDtypeStruct((5, 128), jnp.float32),
            "event_gru.dw2_b": jax.ShapeDtypeStruct((128,), jnp.float32),
            "event_gru.gru_wx": jax.ShapeDtypeStruct((128, 384), jnp.float32),
            "event_gru.gru_wh": jax.ShapeDtypeStruct((128, 384), jnp.float32),
            "event_gru.gru_bx": jax.ShapeDtypeStruct((384,), jnp.float32),
            "event_gru.gru_bh": jax.ShapeDtypeStruct((384,), jnp.float32),
            "event_gru.w_out_proj": jax.ShapeDtypeStruct((W, 256), jnp.float32),
            "stem.w": jax.ShapeDtypeStruct((W, 128 + k_priv), jnp.float32),
            "stem.pos_emb": jax.ShapeDtypeStruct((SEQ_LEN, W), jnp.float32),
            "stem.gamma": jax.ShapeDtypeStruct((W,), jnp.float32),
        }
        if retro_res:
            p_s["event_gru.retro_alpha"] = jax.ShapeDtypeStruct((128,), jnp.float32)
            p_s["event_gru.w_censor"] = jax.ShapeDtypeStruct((W,), jnp.float32)
        if has_ext:
            p_s["stem.w_ext"] = jax.ShapeDtypeStruct((W, k_ext), jnp.float32)

        ev_s = jax.ShapeDtypeStruct((B, T), jnp.uint32)
        el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        tile_s = jax.ShapeDtypeStruct((B, TOK_TILE_U32_COLS), jnp.uint32)
        meta_s = jax.ShapeDtypeStruct((B, TOK_META_ROWS, 128), jnp.bfloat16)
        priv_s = jax.ShapeDtypeStruct((B, SEQ_LEN, k_priv), jnp.bfloat16) if has_priv else None
        ext_s = jax.ShapeDtypeStruct((B, SEQ_LEN, k_ext), jnp.bfloat16) if has_ext else None
        dr0_s = jax.ShapeDtypeStruct((n_sb, 128, W), jnp.bfloat16)

        def _ro(p, e, l, t, m, pr, ex, _cfg=cfg, _rr=retro_res):
            return event_gru_stem_packed_vmem(
                p,
                _cfg,
                e,
                l,
                t,
                m,
                tokens_priv_extra_bf16=pr,
                tokens_ext_bf16=ex,
                retro_residual=_rr,
            )[0]

        def _tr(p, e, l, t, m, pr, ex, d, _cfg=cfg, _rr=retro_res):
            def _loss(pp):
                r0 = event_gru_stem_packed_vmem(
                    pp,
                    _cfg,
                    e,
                    l,
                    t,
                    m,
                    tokens_priv_extra_bf16=pr,
                    tokens_ext_bf16=ex,
                    retro_residual=_rr,
                )[0]
                return jnp.sum(_f32(r0) * _f32(d))

            return jax.grad(_loss)(p)

        est_ro = estimate_event_gru_stem_packed_vmem_mib(
            W=W,
            t_total=T,
            emit_h_all=False,
            is_bwd=False,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            retro_residual=retro_res,
        )["total_physical_mib"]
        est_tr = estimate_event_gru_stem_packed_vmem_mib(
            W=W,
            t_total=T,
            emit_h_all=True,
            is_bwd=False,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            retro_residual=retro_res,
        )["total_physical_mib"]
        est_bwd = estimate_event_gru_stem_packed_vmem_mib(
            W=W,
            t_total=T,
            is_bwd=True,
            has_priv=has_priv,
            k_priv=k_priv,
            has_ext=has_ext,
            k_ext=k_ext,
            retro_residual=retro_res,
        )["total_physical_mib"]
        assert est_ro <= 28.0 and est_tr <= 37.0 and est_bwd <= 55.0

        ro_mib, tr_mib, bwd_mib = est_ro, est_tr, est_bwd
        if do_mlir or full_cpu:
            ro_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(
                    jax.make_jaxpr(jax.jit(_ro))(p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s)
                )
            ]
            tr_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(
                    jax.make_jaxpr(jax.jit(_tr))(
                        p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s, dr0_s
                    )
                )
            ]
            assert [v["name"] for v in ro_v] == ["hydra_event_gru_stem_packed_fwd"]
            assert [v["name"] for v in tr_v] == [
                "hydra_event_gru_stem_packed_fwd",
                "hydra_event_gru_stem_packed_bwd",
            ]
            ro_mib = ro_v[0]["physical_mib"]
            tr_mib = tr_v[0]["physical_mib"]
            bwd_mib = tr_v[1]["physical_mib"]
            assert abs(ro_mib - est_ro) < 0.05
            assert abs(tr_mib - est_tr) < 0.05
            assert abs(bwd_mib - est_bwd) < 0.05
            assert ro_mib <= 28.0 and tr_mib <= 37.0 and bwd_mib <= 55.0

        tr_note = ""
        if do_mlir:
            orig_pc = fused_mod.pl.pallas_call
            buf = io.StringIO()
            try:

                def _dbg(*a: Any, _orig: Any = orig_pc, **kw: Any) -> Any:
                    kw["debug"] = True
                    return _orig(*a, **kw)

                fused_mod.pl.pallas_call = _dbg
                with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
                    if B == 512:
                        hlo = export.export(jax.jit(_ro), platforms=("tpu",))(
                            p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s
                        ).mlir_module()
                    else:
                        hlo = export.export(jax.jit(_tr), platforms=("tpu",))(
                            p_s, ev_s, el_s, tile_s, meta_s, priv_s, ext_s, dr0_s
                        ).mlir_module()
            finally:
                fused_mod.pl.pallas_call = orig_pc

            assert "stablehlo.scatter" not in hlo
            assert "stablehlo.gather" not in hlo
            assert "stablehlo.dynamic_slice" not in hlo
            mods: dict[str, str] = {}
            for part in buf.getvalue().split("The Mosaic module for pallas_call ")[1:]:
                hdr = part.splitlines()[0].split(" at ")[0].strip()
                mlines = []
                for ln in part.splitlines()[1:]:
                    if ln.startswith("The kernel jaxpr"):
                        break
                    mlines.append(ln)
                mods[hdr] = "\n".join(mlines)
            expected_mods = (
                {"hydra_event_gru_stem_packed_fwd"}
                if B == 512
                else {"hydra_event_gru_stem_packed_fwd", "hydra_event_gru_stem_packed_bwd"}
            )
            assert set(mods) == expected_mods
            tr_counts: dict[str, int] = {}
            for mn, mt in mods.items():
                tr_counts[mn] = _assert_clean_mosaic_mlir(
                    f"B{B}_W{W}_pr{int(has_priv)}_ex{int(has_ext)}_rr{int(retro_res)}_{mn}", mt
                )
            if "hydra_event_gru_stem_packed_bwd" in tr_counts:
                bwd_tr = tr_counts["hydra_event_gru_stem_packed_bwd"]
                assert bwd_tr <= 58, f"Expected single-pass BWD tpu.transpose <= 58, got {bwd_tr}"
                tr_note = f" | bwd_tr={bwd_tr}"

        print(
            f"  [VMEM+MLIR] B={B:4d} W={W:3d} pr={int(has_priv)} ex={int(has_ext)} rr={int(retro_res)} | "
            f"fwd_ro={ro_mib:6.3f} fwd_tr={tr_mib:6.3f} "
            f"bwd={bwd_mib:6.3f} / 92.0 MiB{tr_note}"
        )
    print("[PASS] Test 1: Guards, physical VMEM budgets & offline TPU v6 lite Mosaic MLIR exports")


def test_2_b512_edge_cases_and_unfused_parity() -> None:
    """B=512: unfused Pallas 0-ULP, all-zero events, no_dama, bf16 params, align_sb=1, W=384+ext."""
    races = _detect_races_enabled()
    pallas_ref = _pallas_stem_ref_enabled()
    rng = np.random.default_rng(14802)
    lens_act = rng.integers(0, 6, size=(512,), dtype=np.int32)
    lens_act[0] = 0
    lens_act[510] = 4
    lens_act[511] = 5
    lens_zero = np.zeros((512,), dtype=np.int32)

    # 2a. Active skewed events vs unfused reference (0-ULP FWD with WAVE148D_PALLAS_REF=1)
    _assert_fwd_bwd_parity(
        "B512_std_unfused",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14820,
        detect_races=races,
        use_pallas_stem_ref=pallas_ref,
    )
    # 2b. All-zero event_lens across entire tile (reuses compiled B=512 W=256 binary!)
    _assert_fwd_bwd_parity(
        "B512_all_zero",
        B=512,
        W=256,
        T=72,
        lens=lens_zero,
        seed=14821,
        detect_races=races,
        use_pallas_stem_ref=pallas_ref,
    )
    # 2c. no_dama (skipped Dama scf.if on every group; reuses compiled B=512 W=256 binary!)
    _assert_fwd_bwd_parity(
        "B512_no_dama",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14822,
        detect_races=races,
        enable_dama=False,
        use_pallas_stem_ref=pallas_ref,
    )
    if not _full_cpu_enabled():
        return
    # 2d. bfloat16 params (verifies grad dtype preservation & parity)
    _assert_fwd_bwd_parity(
        "B512_bf16_params",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14823,
        detect_races=False,
        param_dtype=jnp.bfloat16,
        use_pallas_stem_ref=False,
    )
    # 2e. align_sb=1 (n_sb=171, 0 tail zero SBs)
    _assert_fwd_bwd_parity(
        "B512_align_sb1",
        B=512,
        W=256,
        T=72,
        lens=lens_act,
        seed=14824,
        detect_races=False,
        align_sb=1,
        use_pallas_stem_ref=False,
    )
    # 2f. W=384 + has_priv=True + has_ext=True + s3_zero_suited_green=True
    _assert_fwd_bwd_parity(
        "B512_W384_priv_ext_s3",
        B=512,
        W=384,
        T=72,
        lens=lens_act,
        seed=14825,
        detect_races=False,
        k_priv=16,
        k_ext=16,
        s3_zero_suited_green=True,
        use_pallas_stem_ref=False,
    )


def test_3_b1024_carry_boundary_and_retro_residual() -> None:
    """B=1024 (n_b=2): straddling SB 170=[g510,g511|g512], empty tile 0, partial SB 341, retro_res."""
    races = _detect_races_enabled()
    rng = np.random.default_rng(14803)
    lens_e0 = np.zeros((1024,), dtype=np.int32)
    lens_e0[512:] = rng.integers(0, 5, size=(512,), dtype=np.int32)
    lens_e0[512] = 4
    lens_e0[1023] = 3
    _assert_fwd_bwd_parity(
        "B1024_empty0_short4_carry",
        B=1024,
        W=256,
        T=72,
        lens=lens_e0,
        seed=14830,
        detect_races=races,
    )

    if not _full_cpu_enabled():
        return
    lens_full = np.concatenate(
        [
            rng.integers(0, 27, size=(512,), dtype=np.int32),
            rng.integers(0, 73, size=(512,), dtype=np.int32),
        ]
    )
    lens_full[510] = 26
    lens_full[511] = 19
    lens_full[512] = 72
    lens_full[1023] = 55
    _assert_fwd_bwd_parity(
        "B1024_full72_retro_res",
        B=1024,
        W=256,
        T=72,
        lens=lens_full,
        seed=14831,
        detect_races=False,
        retro_residual=True,
    )


def test_4_b1536_all_three_phases_and_0_0_active() -> None:
    """B=1536 (n_b=3): all 3 phases (SB 170 & SB 341, 512 SBs), 0->0->active & active->0->active."""
    rng = np.random.default_rng(14804)
    lens_00a = np.concatenate(
        [
            np.zeros((512,), dtype=np.int32),
            np.zeros((512,), dtype=np.int32),
            rng.integers(0, 5, size=(512,), dtype=np.int32),
        ]
    )
    lens_00a[1024] = 4
    lens_00a[1025] = 2
    _assert_fwd_bwd_parity(
        "B1536_0_0_active",
        B=1536,
        W=256,
        T=72,
        lens=lens_00a,
        seed=14840,
        detect_races=False,
        retro_event_pool=True,
    )

    lens_a0a = np.concatenate(
        [
            rng.integers(0, 4, size=(512,), dtype=np.int32),
            np.zeros((512,), dtype=np.int32),
            rng.integers(0, 5, size=(512,), dtype=np.int32),
        ]
    )
    lens_a0a[510] = 3
    lens_a0a[511] = 2
    lens_a0a[1024] = 4
    lens_a0a[1025] = 1
    _assert_fwd_bwd_parity(
        "B1536_active_0_active",
        B=1536,
        W=256,
        T=72,
        lens=lens_a0a,
        seed=14841,
        detect_races=False,
        retro_event_pool=True,
    )


def main() -> None:
    t0 = time.perf_counter()
    test_1_guards_vmem_and_tpu_v6e_mlir()
    test_2_b512_edge_cases_and_unfused_parity()
    _JIT_CACHE.clear()
    if _full_cpu_enabled():
        test_3_b1024_carry_boundary_and_retro_residual()
        _JIT_CACHE.clear()
        test_4_b1536_all_three_phases_and_0_0_active()
        _JIT_CACHE.clear()
    print(f"\n[ALL PASS] test_wave148d_gru_stem_fused ({time.perf_counter() - t0:.2f}s)")


if __name__ == "__main__":
    main()
