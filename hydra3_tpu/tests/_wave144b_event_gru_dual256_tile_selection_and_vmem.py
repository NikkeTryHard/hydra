from __future__ import annotations

try:
    from _wave144b_event_gru_dual256_common import (
        AbstractMesh,
        Any,
        AxisType,
        _assert_clean_mosaic_mlir,
        _choose_bt,
        _choose_fused_bt,
        _choose_tb_bt,
        _compute_vmem_mib,
        _f32,
        _walk_pallas_calls,
        contextlib,
        egv,
        event_gru_fused_vmem,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        make_event_gru_vmem_tb_op,
        os,
        pl,
    )
except ModuleNotFoundError:
    from tests._wave144b_event_gru_dual256_common import (
        AbstractMesh,
        Any,
        AxisType,
        _assert_clean_mosaic_mlir,
        _choose_bt,
        _choose_fused_bt,
        _choose_tb_bt,
        _compute_vmem_mib,
        _f32,
        _walk_pallas_calls,
        contextlib,
        egv,
        event_gru_fused_vmem,
        export,
        io,
        jax,
        jax_mesh,
        jnp,
        make_event_gru_vmem_tb_op,
        os,
        pl,
    )


def test_1_tile_selection_and_env_toggle() -> None:
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    old_sort = os.environ.get("HYDRA3_EVENT_GRU_SORT_LENS")
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        assert _choose_fused_bt(256, 256) == (256, 256)
        assert _choose_fused_bt(512, 256) == (512, 512)
        assert _choose_fused_bt(2048, 256) == (512, 2048)
        assert _choose_fused_bt(4096, 256) == (512, 4096)
        assert _choose_fused_bt(6144, 256) == (512, 6144)
        assert _choose_fused_bt(512, 384) == (512, 512)
        assert _choose_fused_bt(2048, 512, t_total=72) == (512, 2048)
        assert _choose_fused_bt(2048, 512, t_total=96) == (256, 2048)
        assert _choose_fused_bt(444, 384) == (256, 512)
        assert _choose_fused_bt(512, 256, fp32_matmul=True) == (128, 512)
        assert _choose_tb_bt(256) == (256, 256)
        assert _choose_tb_bt(512) == (512, 512)
        assert _choose_tb_bt(2048) == (512, 2048)
        for b_sz in (1, 16, 128, 256, 512, 2048, 4096):
            bt_legacy, b_pad_legacy = _choose_bt(b_sz)
            assert bt_legacy <= 256 and b_pad_legacy % bt_legacy == 0

        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        assert _choose_fused_bt(512, 256) == (256, 512)
        assert _choose_fused_bt(2048, 256) == (256, 2048)
        assert _choose_tb_bt(512) == (256, 512)

        # Verify _CACHED_FUSED_OPS cache-key isolation across 1 <-> 0 toggles WITHOUT clearing cache
        W, T, B = 256, 72, 512
        specs = {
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
        }
        ev_s = jax.ShapeDtypeStruct((B, T), jnp.uint32)
        el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        dy_s = jax.ShapeDtypeStruct((B, 39, W), jnp.bfloat16)

        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        j_on = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev_s, el_s, dy_s)
        op_on = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, True, True)]

        # Toggle DUAL256 1 -> 0 WITHOUT calling _CACHED_FUSED_OPS.clear()!
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        j_off = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev_s, el_s, dy_s)
        op_off = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, False, True)]
        assert op_on is not op_off, "HYDRA3_EVENT_GRU_DUAL256 toggle returned same cached op!"
        assert getattr(op_on, "dual256", None) is True
        assert getattr(op_off, "dual256", None) is False

        v_on = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_on)]
        v_off = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_off)]
        assert abs(v_on[1]["physical_mib"] - 49.719) < 0.05
        assert abs(v_off[1]["physical_mib"] - 55.906) < 0.05

        # Toggle SORT_LENS 1 -> 0 on B=1024 WITHOUT calling _CACHED_FUSED_OPS.clear()!
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        ev1k = jax.ShapeDtypeStruct((1024, T), jnp.uint32)
        el1k = jax.ShapeDtypeStruct((1024,), jnp.int32)
        dy1k = jax.ShapeDtypeStruct((1024, 39, W), jnp.bfloat16)
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        j_s1 = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev1k, el1k, dy1k)
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "0"
        j_s0 = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l)) * _f32(d))
                )(p)
            )
        )(specs, ev1k, el1k, dy1k)
        op_s1 = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, True, True)]
        op_s0 = egv._CACHED_FUSED_OPS[(False, False, None, False, False, False, True, False)]
        assert op_s1 is not op_s0, "HYDRA3_EVENT_GRU_SORT_LENS toggle returned same cached op!"
        assert getattr(op_s1, "sort_lens", None) is True
        assert getattr(op_s0, "sort_lens", None) is False
        v_s1 = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_s1)]
        v_s0 = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_s0)]
        assert abs(v_s1[0]["physical_mib"] - 33.117) < 0.05
        assert abs(v_s0[0]["physical_mib"] - 52.180) < 0.05

        # Verify factory-pinned op_on stays Dual-256 + sort_lens=True even if env flips to "0"!
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "0"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "0"
        j_pinned = jax.make_jaxpr(
            jax.jit(
                lambda p, e, l, d: jax.grad(
                    lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, e, l, op=op_on)) * _f32(d))
                )(p)
            )
        )(specs, ev_s, el_s, dy_s)
        v_pinned = [_compute_vmem_mib(eq) for eq in _walk_pallas_calls(j_pinned)]
        assert abs(v_pinned[0]["physical_mib"] - 52.180) < 0.05
        assert abs(v_pinned[1]["physical_mib"] - 49.719) < 0.05

        # Verify TB op also pins dual256 at factory time
        tb_on = make_event_gru_vmem_tb_op(interpret=False, dual256=True)
        tb_off = make_event_gru_vmem_tb_op(interpret=False, dual256=False)
        assert getattr(tb_on, "dual256", None) is True
        assert getattr(tb_off, "dual256", None) is False
    finally:
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old
        if old_sort is None:
            os.environ.pop("HYDRA3_EVENT_GRU_SORT_LENS", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = old_sort
    print(
        "[PASS] Test 1: Dual-256 & sort_lens tile selection, cache-key isolation (no clear) & pinned VJP"
    )


def test_2_vmem_budget_and_tpu_v6e_mosaic_lowering() -> None:
    old = os.environ.get("HYDRA3_EVENT_GRU_DUAL256")
    old_sort = os.environ.get("HYDRA3_EVENT_GRU_SORT_LENS")
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = AbstractMesh((1,), ("x",), axis_types=(AxisType.Auto,), abstract_device=dev)
    try:
        os.environ["HYDRA3_EVENT_GRU_DUAL256"] = "1"
        os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = "1"
        for B, W, T, retro_res, bwd_cap in (
            (512, 256, 72, False, 52.0),
            (2048, 256, 72, False, 52.0),
            (2048, 256, 72, True, 52.0),
            (2048, 384, 72, False, 52.0),
            (2048, 512, 72, False, 52.0),
            (2048, 512, 96, False, 78.0),
        ):
            specs: dict[str, Any] = {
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
            }
            if retro_res:
                specs["event_gru.retro_alpha"] = jax.ShapeDtypeStruct((128,), jnp.float32)
                specs["event_gru.w_censor"] = jax.ShapeDtypeStruct((W,), jnp.float32)
            ev_s = jax.ShapeDtypeStruct((B, T), jnp.uint32)
            el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
            dy_s = jax.ShapeDtypeStruct((B, 39, W), jnp.bfloat16)

            def _ro(p: Any, e: Any, l: Any, _rr: bool = retro_res) -> Any:
                return event_gru_fused_vmem(p, e, l, retro_residual=_rr)

            def _tr(p: Any, e: Any, l: Any, d: Any, _rr: bool = retro_res) -> Any:
                return jax.grad(
                    lambda pp: jnp.sum(
                        _f32(event_gru_fused_vmem(pp, e, l, retro_residual=_rr)) * _f32(d)
                    )
                )(p)

            ro_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_ro))(specs, ev_s, el_s))
            ]
            tr_v = [
                _compute_vmem_mib(eq)
                for eq in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_tr))(specs, ev_s, el_s, dy_s))
            ]
            assert len(ro_v) == 1 and ro_v[0]["name"] == "hydra_event_gru_fwd"
            assert [v["name"] for v in tr_v] == ["hydra_event_gru_fwd", "hydra_event_gru_bwd"]
            assert ro_v[0]["limit_mib"] == 92.0 and tr_v[1]["limit_mib"] == 92.0
            assert tr_v[1]["physical_mib"] <= bwd_cap, (
                f"B={B} W={W} T={T} rr={retro_res}: bwd={tr_v[1]['physical_mib']:.3f} > {bwd_cap}"
            )
            if (B, W, T, retro_res) == (2048, 256, 72, False):
                # Wave-147D indexed HBM scatter drops FWD VMEM by 19.06 MiB (43.18 -> 24.12 MiB)
                assert abs(ro_v[0]["physical_mib"] - 24.117) < 0.05
                assert abs(tr_v[0]["physical_mib"] - 33.117) < 0.05
                assert abs(tr_v[1]["physical_mib"] - 49.719) < 0.05
            if (W, T) == (512, 72):
                assert abs(tr_v[1]["physical_mib"] - 51.031) < 0.05
            if (W, T) == (512, 96):
                assert abs(ro_v[0]["physical_mib"] - 35.445) < 0.05
                assert abs(tr_v[0]["physical_mib"] - 41.445) < 0.05
                assert abs(tr_v[1]["physical_mib"] - 77.250) < 0.05

            if (B, W, T) == (2048, 256, 72):
                orig_pc = pl.pallas_call
                buf = io.StringIO()
                try:

                    def _dbg(*a: Any, _orig: Any = orig_pc, **kw: Any) -> Any:
                        kw["debug"] = True
                        return _orig(*a, **kw)

                    pl.pallas_call = _dbg
                    with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
                        hlo = export.export(jax.jit(_tr), platforms=("tpu",))(
                            specs, ev_s, el_s, dy_s
                        ).mlir_module()
                finally:
                    pl.pallas_call = orig_pc
                assert "stablehlo.scatter" not in hlo
                mods: dict[str, str] = {}
                for part in buf.getvalue().split("The Mosaic module for pallas_call ")[1:]:
                    hdr = part.splitlines()[0].split(" at ")[0].strip()
                    mlines = []
                    for ln in part.splitlines()[1:]:
                        if ln.startswith("The kernel jaxpr"):
                            break
                        mlines.append(ln)
                    mods[hdr] = "\n".join(mlines)
                assert set(mods) == {"hydra_event_gru_fwd", "hydra_event_gru_bwd"}
                for mn, mt in mods.items():
                    _assert_clean_mosaic_mlir(f"dual256_sort_rr{int(retro_res)}_{mn}", mt)

            print(
                f"  [VMEM] B={B:4d} W={W:3d} T={T:2d} rr={int(retro_res)} | "
                f"fwd_ro={ro_v[0]['physical_mib']:6.3f} fwd_tr={tr_v[0]['physical_mib']:6.3f} "
                f"bwd={tr_v[1]['physical_mib']:6.3f} / 92.0 MiB"
            )
    finally:
        if old is None:
            os.environ.pop("HYDRA3_EVENT_GRU_DUAL256", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_DUAL256"] = old
        if old_sort is None:
            os.environ.pop("HYDRA3_EVENT_GRU_SORT_LENS", None)
        else:
            os.environ["HYDRA3_EVENT_GRU_SORT_LENS"] = old_sort
    print(
        "[PASS] Test 2: Exact VMEM budgets (FWD -19.06 MiB to 24.12/33.12 MiB, BWD 49.72 <= 52 MiB) & TPU v6e Mosaic MLIR"
    )
