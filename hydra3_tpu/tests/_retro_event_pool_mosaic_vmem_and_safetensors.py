from __future__ import annotations

from ._h3_ret_common import (
    _INFORMATIVE_KINDS,
    SEQ_LEN,
    Any,
    Path,
    V72ModelConfig,
    contextlib,
    count_params,
    egv,
    event_gru_fused_vmem,
    expected_param_specs,
    forward_model,
    infer_model_cfg_from_ckpt,
    init_model_params,
    io,
    jax,
    jax_export,
    jax_mesh,
    jnp,
    load_safetensors_metadata,
    load_safetensors_params,
    make_event_gru_fused_vmem_op,
    math,
    np,
    pl,
    re,
    save_safetensors_params,
    st_safe_open,
    tempfile,
)
from ._retro_event_pool_next_info_and_parity import (
    _load_script_module,
    _make_random_events,
    _walk_pallas_calls,
)


def _compute_vmem_mib(eqn: Any) -> dict[str, Any]:
    gm = eqn.params["grid_mapping"]
    cp = eqn.params["compiler_params"]
    name = eqn.params.get("name") or "<unnamed>"
    n_grid = len(gm.grid)
    n_in = gm.num_inputs
    n_out = gm.num_outputs
    n_scratch = gm.num_scratch_operands

    def _bytes_pair(aval: Any) -> tuple[int, int]:
        if not hasattr(aval, "shape") or not hasattr(aval, "dtype"):
            return 0, 0
        try:
            bpe = int(np.dtype(aval.dtype).itemsize)
        except TypeError:
            return 0, 0
        shape = tuple(int(d) for d in aval.shape)
        logical = int(math.prod(shape)) * bpe
        if len(shape) >= 2:
            p_rows = ((shape[-2] + 7) // 8) * 8
            p_cols = ((shape[-1] + 127) // 128) * 128
            lead = int(math.prod(shape[:-2])) if len(shape) > 2 else 1
            physical = lead * p_rows * p_cols * bpe
        else:
            physical = logical
        return logical, physical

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

    n_pref = getattr(gm, "num_index_operands", 0)
    inner_invars = eqn.params["jaxpr"].invars
    in_avals = [v.aval for v in inner_invars[n_pref : n_pref + n_in]]
    out_avals = [v.aval for v in inner_invars[n_pref + n_in : n_pref + n_in + n_out]]
    scr_avals = [
        v.aval for v in inner_invars[n_pref + n_in + n_out : n_pref + n_in + n_out + n_scratch]
    ]

    log_tot = 0
    phy_tot = 0
    for idx, aval in enumerate(in_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for idx, aval in enumerate(out_avals):
        if _is_hbm(aval):
            continue
        mult = 2 if _is_grid_varying(gm.block_mappings[n_in + idx]) else 1
        lb, pb = _bytes_pair(aval)
        log_tot += lb * mult
        phy_tot += pb * mult
    for aval in scr_avals:
        if _is_hbm(aval):
            continue
        lb, pb = _bytes_pair(aval)
        log_tot += lb
        phy_tot += pb

    mib = 1024.0 * 1024.0
    limit_b = getattr(cp, "vmem_limit_bytes", None)
    return {
        "name": name,
        "logical_mib": log_tot / mib,
        "physical_mib": phy_tot / mib,
        "limit_mib": (limit_b / mib) if limit_b is not None else None,
    }


def _export_and_audit_mosaic(fn: Any, *specs: Any) -> tuple[str, dict[str, str]]:
    dev = jax_mesh.AbstractDevice(device_kind="TPU v6 lite", num_cores=1, platform="tpu")
    mesh = jax.sharding.AbstractMesh(
        (1,), ("x",), axis_types=(jax.sharding.AxisType.Auto,), abstract_device=dev
    )
    orig_pc = pl.pallas_call
    buf = io.StringIO()
    try:

        def _dbg_pc(*args: Any, **kwargs: Any) -> Any:
            kwargs["debug"] = True
            return orig_pc(*args, **kwargs)

        pl.pallas_call = _dbg_pc
        egv._CACHED_FUSED_OPS.clear()
        with contextlib.redirect_stdout(buf), jax.sharding.use_abstract_mesh(mesh):
            exp = jax_export.export(jax.jit(fn), platforms=("tpu",))(*specs)
            hlo_text = exp.mlir_module()
    finally:
        pl.pallas_call = orig_pc
        egv._CACHED_FUSED_OPS.clear()

    mods: dict[str, str] = {}
    parts = buf.getvalue().split("The Mosaic module for pallas_call ")
    for p in parts[1:]:
        hdr = p.splitlines()[0].split(" at ")[0].strip()
        mlines = []
        for ln in p.splitlines()[1:]:
            if ln.startswith("The kernel jaxpr"):
                break
            mlines.append(ln)
        mods[hdr] = "\n".join(mlines)
    return hlo_text, mods


def _assert_clean_mosaic_mlir(name: str, mlir_text: str) -> None:
    for ln in mlir_text.splitlines():
        if "tpu.matmul" in ln:
            ts = re.findall(r"vector<[^>]+>", ln)
            assert ("f32>" not in ts[0]) and ("f32>" not in ts[1]), (
                f"{name}: mixed F32xBF16 matmul: {ln.strip()}"
            )
        m_op = re.search(r"=\s*([a-z0-9_]+\.[a-z0-9_]+)\b", ln)
        if m_op is not None:
            op = m_op.group(1)
            if "i1>" in ln and any(k in op for k in ("shape_cast", "extract", "concatenate")):
                raise AssertionError(f"{name}: illegal i1 op ({op}): {ln.strip()}")
            if (
                "i1>" in ln
                and op == "vector.broadcast"
                and ("x1xi1>" not in ln and "<1x" not in ln)
            ):
                raise AssertionError(f"{name}: illegal non-2D i1 broadcast: {ln.strip()}")


def test_offline_tpu_v6e_mosaic_export_and_vmem_budget() -> None:
    """Verify exact 0 extra VMEM / 0 extra HBM & clean TPU v6 lite Mosaic MLIR (T=72, 96, 112)."""
    W, B = 512, 2048
    eg_specs = {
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
    el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
    dy_s = jax.ShapeDtypeStruct((B, SEQ_LEN, W), jnp.bfloat16)

    # Exact VMEM parity on production W=512, B=2048, T=96 (35.445 / 41.445 / 77.250 MiB)
    ev96_s = jax.ShapeDtypeStruct((B, 96), jnp.uint32)
    op_base = make_event_gru_fused_vmem_op(interpret=False, retro_event_pool=False)
    op_retro = make_event_gru_fused_vmem_op(interpret=False, retro_event_pool=True)

    def _trace_vmem(op: Any, ev_s: Any) -> dict[str, dict[str, Any]]:
        def _ro(p: Any, ev: Any, el: Any) -> Any:
            return event_gru_fused_vmem(p, ev, el, op=op)

        def _tr(p: Any, ev: Any, el: Any, dy: Any) -> Any:
            return jax.grad(
                lambda pp: jnp.sum(
                    event_gru_fused_vmem(pp, ev, el, op=op).astype(jnp.float32)
                    * dy.astype(jnp.float32)
                )
            )(p)

        out: dict[str, dict[str, Any]] = {}
        for eqn in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_ro))(eg_specs, ev_s, el_s)):
            b = _compute_vmem_mib(eqn)
            if b["name"] == "hydra_event_gru_fwd":
                out["fwd_rollout"] = b
        for eqn in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_tr))(eg_specs, ev_s, el_s, dy_s)):
            b = _compute_vmem_mib(eqn)
            if b["name"] == "hydra_event_gru_fwd":
                out["fwd_train"] = b
            elif b["name"] == "hydra_event_gru_bwd":
                out["bwd"] = b
        return out

    vmem_base = _trace_vmem(op_base, ev96_s)
    vmem_retro = _trace_vmem(op_retro, ev96_s)
    expected_96 = {"fwd_rollout": 35.445, "fwd_train": 41.445, "bwd": 77.250}
    for phase, exp_mib in expected_96.items():
        assert vmem_retro[phase]["logical_mib"] == vmem_base[phase]["logical_mib"]
        assert vmem_retro[phase]["physical_mib"] == vmem_base[phase]["physical_mib"]
        assert vmem_retro[phase]["limit_mib"] == 92.0
        assert abs(vmem_retro[phase]["physical_mib"] - exp_mib) < 0.05, (
            f"{phase}: got {vmem_retro[phase]['physical_mib']:.3f} MiB != {exp_mib:.3f} MiB"
        )
        print(
            f"  [VMEM W=512 B=2048 T=96] {phase:<12s}: "
            f"base={vmem_base[phase]['physical_mib']:.3f} MiB | "
            f"retro={vmem_retro[phase]['physical_mib']:.3f} MiB | "
            f"delta={vmem_retro[phase]['physical_mib'] - vmem_base[phase]['physical_mib']:+.3f} MiB "
            f"(limit={vmem_retro[phase]['limit_mib']:.1f} MiB)"
        )

    # Offline TPU v6 lite Mosaic MLIR export across T=72, T=96, T=112 (Rollout Fwd + Train Fwd/Bwd)
    for t_tot in (72, 96, 112):
        ev_s = jax.ShapeDtypeStruct((B, t_tot), jnp.uint32)

        def _fn_ro(p: Any, ev: Any, el: Any) -> Any:
            return event_gru_fused_vmem(p, ev, el, retro_event_pool=True)

        def _fn_tr(p: Any, ev: Any, el: Any, dy: Any) -> Any:
            return jax.grad(
                lambda pp: jnp.sum(
                    event_gru_fused_vmem(pp, ev, el, retro_event_pool=True).astype(jnp.float32)
                    * dy.astype(jnp.float32)
                )
            )(p)

        hlo_ro, mods_ro = _export_and_audit_mosaic(_fn_ro, eg_specs, ev_s, el_s)
        assert "stablehlo.scatter" not in hlo_ro
        assert set(mods_ro) == {"hydra_event_gru_fwd"}
        _assert_clean_mosaic_mlir(f"fwd_rollout_T{t_tot}", mods_ro["hydra_event_gru_fwd"])

        hlo_tr, mods_tr = _export_and_audit_mosaic(_fn_tr, eg_specs, ev_s, el_s, dy_s)
        assert "stablehlo.scatter" not in hlo_tr
        assert set(mods_tr) == {"hydra_event_gru_fwd", "hydra_event_gru_bwd"}
        for mname, mtxt in mods_tr.items():
            _assert_clean_mosaic_mlir(f"{mname}_T{t_tot}", mtxt)


def test_safetensors_metadata_cli_and_zero_regression(tmp_path: Path | None = None) -> None:
    """Verify safetensors metadata round-trip, 0 extra params, CLI wiring & retro=False bit-exactness."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_safetensors_metadata_cli_and_zero_regression(Path(td))
        return
    cfg_base = V72ModelConfig.from_preset("5m_clean", retro_event_pool=False)
    cfg_retro = V72ModelConfig.from_preset("5m_clean", retro_event_pool=True)
    assert cfg_base.retro_event_pool is False
    assert cfg_retro.retro_event_pool is True
    assert expected_param_specs(cfg_retro) == expected_param_specs(cfg_base)

    p_base = init_model_params(cfg_base, seed=99)
    p_retro = init_model_params(cfg_retro, seed=99)
    assert count_params(p_retro) == count_params(p_base)
    for k in p_base:
        np.testing.assert_array_equal(np.asarray(p_base[k]), np.asarray(p_retro[k]))

    # Safetensors round-trip: retro=True stamps "retro_event_pool": "true"; retro=False omits it!
    p_base_path = tmp_path / "actor_base.safetensors"
    p_retro_path = tmp_path / "actor_retro.safetensors"
    save_safetensors_params(p_base_path, p_base, cfg=cfg_base)
    save_safetensors_params(p_retro_path, p_retro, cfg=cfg_retro)

    meta_base = load_safetensors_metadata(p_base_path)
    meta_retro = load_safetensors_metadata(p_retro_path)
    assert "retro_event_pool" not in meta_base
    assert meta_retro.get("retro_event_pool") == "true"

    for path, expected_retro in ((p_base_path, False), (p_retro_path, True)):
        with st_safe_open(str(path), framework="numpy") as fh:
            keys = list(fh.keys())
            shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
            meta = dict(fh.metadata() or {})
        inferred = infer_model_cfg_from_ckpt(keys, shapes, metadata=meta)
        assert inferred.retro_event_pool is expected_retro
        loaded = load_safetensors_params(path, inferred, strict=True)
        assert len(loaded) == len(p_base)

    # Full forward_model smoke with retro_event_pool=True vs False (and default=False bit-exactness)
    rng = np.random.default_rng(777)
    B = 4
    tok = jnp.asarray(
        rng.normal(0.0, 0.2, (B, SEQ_LEN, cfg_base.wire_width)).astype(np.float32),
        dtype=jnp.bfloat16,
    )
    ev, el = _make_random_events(rng, B, 72, [0, 8, 24, 55])
    desc = np.full((B, 32, 16), -1, dtype=np.int8)
    for b in range(B):
        for k in range(4):
            desc[b, k, 0] = k
            desc[b, k, 1] = 1
            desc[b, k, 3] = k * 3
            desc[b, k, 7] = k * 3
    lcs = jnp.full((B,), 4, dtype=jnp.int32)

    out_default = forward_model(
        p_base,
        V72ModelConfig.from_preset("5m_clean"),
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    out_false = forward_model(
        p_base,
        cfg_base,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    out_true = forward_model(
        p_retro,
        cfg_retro,
        tok,
        events_u32=ev,
        event_lens=el,
        desc_bk=jnp.asarray(desc),
        legal_counts=lcs,
        return_dense_bk=True,
        skip_belief_heads=True,
        kernel_ops={},
    )
    assert out_default.action_logits is not None and out_false.action_logits is not None
    assert out_true.action_logits is not None
    np.testing.assert_array_equal(
        np.asarray(out_default.action_logits), np.asarray(out_false.action_logits)
    )
    assert float(jnp.max(jnp.abs(out_true.action_logits - out_false.action_logits))) > 1e-4

    # CLI & metadata wiring: train_bc_tpu_v72.py
    bc_mod = _load_script_module("hydra3_tpu/scripts/train_bc_tpu_v72.py", "_test_train_bc_mod")
    bc_args_off = bc_mod.parse_args(["--synthetic-bench"])
    bc_args_on = bc_mod.parse_args(["--synthetic-bench", "--retro-event-pool"])
    assert bc_args_off.retro_event_pool is False
    assert bc_args_on.retro_event_pool is True
    a_cfg_on, q_cfg_on = bc_mod.build_model_configs(preset="5m_clean", retro_event_pool=True)
    assert a_cfg_on.retro_event_pool is True and q_cfg_on.retro_event_pool is True
    bc_meta_off = bc_mod.build_bc_ckpt_metadata(
        cfg=cfg_base,
        bc_cfg=bc_mod.BcTrainConfig(),
        git_sha="deadbeef",
        step=1,
        total_decisions=8192,
        is_ema=False,
        ema_kind="raw",
    )
    bc_meta_on = bc_mod.build_bc_ckpt_metadata(
        cfg=a_cfg_on,
        bc_cfg=bc_mod.BcTrainConfig(),
        git_sha="deadbeef",
        step=1,
        total_decisions=8192,
        is_ema=False,
        ema_kind="raw",
    )
    assert "retro_event_pool" not in bc_meta_off
    assert bc_meta_on.get("retro_event_pool") == "true"

    # CLI, init auto-detect & resume reconciliation: train_tpu_v72.py
    rl_mod = _load_script_module("hydra3_tpu/scripts/train_tpu_v72.py", "_test_train_rl_mod")
    rl_args_off = rl_mod.parse_args(["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path)])
    rl_args_on = rl_mod.parse_args(
        ["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path), "--retro-event-pool"]
    )
    assert rl_args_off.retro_event_pool is False
    assert rl_args_on.retro_event_pool is True
    assert "retro_event_pool" in rl_args_on._explicit_arch_flags
    assert "retro_event_pool" not in rl_args_off._explicit_arch_flags

    # Auto-detect from retro checkpoint when flag omitted
    assert rl_mod.resolve_retro_event_pool(rl_args_off, init_actor_path=str(p_retro_path)) is True
    assert rl_args_off.retro_event_pool is True

    # Resume reconciliation: restores saved retro_event_pool=True when omitted, fails on explicit conflict
    rl_resume_auto = rl_mod.parse_args(["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path)])
    rl_mod._reconcile_resume_arch_flags(
        rl_resume_auto,
        {"retro_event_pool": True},
        {},
        resume_dir=tmp_path,
    )
    assert rl_resume_auto.retro_event_pool is True

    rl_resume_conflict = rl_mod.parse_args(
        ["--tables-dir", "mahcu/assets", "--out-dir", str(tmp_path), "--retro-event-pool"]
    )
    raised_conflict = False
    try:
        rl_mod._reconcile_resume_arch_flags(
            rl_resume_conflict,
            {"retro_event_pool": False},
            {},
            resume_dir=tmp_path,
        )
    except ValueError as exc:
        assert "retro_event_pool" in str(exc)
        raised_conflict = True
    assert raised_conflict, "Expected ValueError on explicit --retro-event-pool resume conflict"

    assert "retro_event_pool" not in rl_mod._cfg_meta_flags(cfg_base)
    assert rl_mod._cfg_meta_flags(cfg_retro).get("retro_event_pool") is True
    rl_meta_on = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="tier2",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=65536,
        opt_mode="pion",
        use_muon=True,
        **rl_mod._cfg_meta_flags(cfg_retro),
    )
    rl_meta_off = rl_mod._build_ckpt_metadata(
        git_sha="deadbeef",
        preset="5m_clean",
        backend="tier2",
        is_ema=True,
        ema_kind="ema",
        gen=1,
        total_decisions=65536,
        opt_mode="pion",
        use_muon=True,
        **rl_mod._cfg_meta_flags(cfg_base),
    )
    assert rl_meta_on.get("retro_event_pool") == "true"
    assert "retro_event_pool" not in rl_meta_off


def _next_info_and_censor_oracle_np(
    events_u32: np.ndarray, event_lens: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reference scalar oracle returning exact `(next_info [B, T] i32, has_next [B, T] bool)`."""
    B, T = events_u32.shape
    next_out = np.zeros((B, T), dtype=np.int32)
    has_out = np.zeros((B, T), dtype=np.bool_)
    for b in range(B):
        L = max(0, min(int(event_lens[b]), T))
        t_last = max(L - 1, 0)
        seats = np.zeros(T, dtype=np.int32)
        kinds = np.zeros(T, dtype=np.int32)
        for t in range(T):
            w = int(events_u32[b, t])
            seats[t] = w & 3
            rk = (w >> 2) & 0xF
            kinds[t] = 0 if rk > 9 else rk
        for t in range(T):
            if t >= L or kinds[t] in (0, 9):
                next_out[b, t] = t_last
                has_out[b, t] = False
                continue
            start = (t + 2) if kinds[t] == 8 else (t + 1)
            found = -1
            for tp in range(start, L):
                if seats[tp] == seats[t] and kinds[tp] in _INFORMATIVE_KINDS:
                    found = tp
                    break
            if found >= 0:
                next_out[b, t] = found
                has_out[b, t] = True
            else:
                next_out[b, t] = t_last
                has_out[b, t] = False
    return next_out, has_out
