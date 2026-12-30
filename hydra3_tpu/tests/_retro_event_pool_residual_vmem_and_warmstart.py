from __future__ import annotations

from ._h3_ret_common import (
    SEQ_LEN,
    Any,
    Path,
    V72ModelConfig,
    _rollout_to_eval_infer,
    _select_event_gru_fused_40_op,
    boot_val_infer_params_to_dict,
    eval_infer_params_to_dict,
    event_gru_fused_vmem,
    infer_model_cfg_from_ckpt,
    init_model_params,
    init_opt_state,
    jax,
    jnp,
    load_opt_state_safetensors,
    load_safetensors_metadata,
    load_safetensors_params,
    make_event_gru_fused_vmem_op,
    make_stage1_privq_broadcast_fn,
    np,
    pack_boot_val_infer_params,
    pack_eval_infer_params,
    pack_rollout_infer_params,
    param_allows_wd,
    rollout_infer_params_to_dict,
    save_opt_state_safetensors,
    save_safetensors_params,
    st_safe_open,
    tempfile,
)
from ._retro_event_pool_mosaic_vmem_and_safetensors import (
    _assert_clean_mosaic_mlir,
    _compute_vmem_mib,
    _export_and_audit_mosaic,
)
from ._retro_event_pool_next_info_and_parity import _walk_pallas_calls
from ._retro_event_pool_residual_step0_and_equivariance import _run_vmem_res_parity_for_t


def _audit_retro_res_mlir_and_vmem(B_exp: int, W_exp: int, t_list: tuple[int, ...]) -> None:
    """Offline TPU v6 lite Mosaic MLIR export & VMEM budget audit for retro_residual=True."""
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
        "event_gru.w_out_proj": jax.ShapeDtypeStruct((W_exp, 256), jnp.float32),
        "event_gru.retro_alpha": jax.ShapeDtypeStruct((128,), jnp.float32),
        "event_gru.w_censor": jax.ShapeDtypeStruct((W_exp,), jnp.float32),
    }
    el_s = jax.ShapeDtypeStruct((B_exp,), jnp.int32)
    dy_s = jax.ShapeDtypeStruct((B_exp, SEQ_LEN, W_exp), jnp.bfloat16)

    def _fn_ro(p: Any, ev_in: Any, el_in: Any) -> Any:
        return event_gru_fused_vmem(p, ev_in, el_in, retro_residual=True)

    def _fn_tr(p: Any, ev_in: Any, el_in: Any, dy_in: Any) -> Any:
        return jax.grad(
            lambda pp: jnp.sum(
                event_gru_fused_vmem(pp, ev_in, el_in, retro_residual=True).astype(jnp.float32)
                * dy_in.astype(jnp.float32)
            )
        )(p)

    for t_tot in t_list:
        ev_s = jax.ShapeDtypeStruct((B_exp, t_tot), jnp.uint32)
        hlo_ro, mods_ro = _export_and_audit_mosaic(_fn_ro, eg_specs, ev_s, el_s)
        assert "stablehlo.scatter" not in hlo_ro
        assert set(mods_ro) == {"hydra_event_gru_fwd"}
        _assert_clean_mosaic_mlir(
            f"retro_res_fwd_B{B_exp}_W{W_exp}_T{t_tot}", mods_ro["hydra_event_gru_fwd"]
        )

        hlo_tr, mods_tr = _export_and_audit_mosaic(_fn_tr, eg_specs, ev_s, el_s, dy_s)
        assert "stablehlo.scatter" not in hlo_tr
        assert set(mods_tr) == {"hydra_event_gru_fwd", "hydra_event_gru_bwd"}
        for mname, mtxt in mods_tr.items():
            _assert_clean_mosaic_mlir(f"retro_res_{mname}_B{B_exp}_W{W_exp}_T{t_tot}", mtxt)

    # VMEM budget audit on worst-case B=2048, W=512, T=96
    if B_exp == 2048 and W_exp == 512:
        ev96_s = jax.ShapeDtypeStruct((B_exp, 96), jnp.uint32)
        op_res = make_event_gru_fused_vmem_op(interpret=False, retro_residual=True)

        def _ro_vmem(p: Any, e: Any, l: Any) -> Any:
            return event_gru_fused_vmem(p, e, l, op=op_res, retro_residual=True)

        def _tr_vmem(p: Any, e: Any, l: Any, g: Any) -> Any:
            return jax.grad(
                lambda pp: jnp.sum(
                    event_gru_fused_vmem(pp, e, l, op=op_res, retro_residual=True).astype(
                        jnp.float32
                    )
                    * g.astype(jnp.float32)
                )
            )(p)

        for eqn in _walk_pallas_calls(jax.make_jaxpr(jax.jit(_ro_vmem))(eg_specs, ev96_s, el_s)):
            b = _compute_vmem_mib(eqn)
            if b["name"] == "hydra_event_gru_fwd":
                assert b["physical_mib"] < 35.50, f"Fwd VMEM too high: {b['physical_mib']:.3f} MiB"
                assert b["limit_mib"] == 92.0
        for eqn in _walk_pallas_calls(
            jax.make_jaxpr(jax.jit(_tr_vmem))(eg_specs, ev96_s, el_s, dy_s)
        ):
            b = _compute_vmem_mib(eqn)
            if b["name"] == "hydra_event_gru_bwd":
                assert b["physical_mib"] < 77.60, f"Bwd VMEM too high: {b['physical_mib']:.3f} MiB"
                assert b["limit_mib"] == 92.0


def test_retro_residual_vmem_fwd_bwd_parity_and_mlir() -> None:
    """Test 4: FP32 & BF16 Fwd + 12-grad VJP Bwd parity (interpret=True) + B=2048/B=64 TPU v6e MLIR export."""
    for t_total, do_f32, do_extra in ((72, True, True), (96, False, False)):
        stats = _run_vmem_res_parity_for_t(
            t_total, check_fp32=do_f32, check_extra_dispatch=do_extra
        )
        print(
            f"  [PASS retro_res] T={t_total}: fwd_f32={stats['fwd_err_f32']:.4e} "
            f"fwd_bf16={stats['fwd_err_bf']:.4e} max_grad_rel_bf16={stats['max_grad_rel_bf']:.4e}"
        )

    for B_exp, W_exp, t_list in ((2048, 512, (72, 96, 112)), (64, 256, (72, 96))):
        _audit_retro_res_mlir_and_vmem(B_exp, W_exp, t_list)


def test_retro_residual_safetensors_warmstart_wd_and_seams(tmp_path: Path | None = None) -> None:
    """Test 5: safetensors warm-start non-residual -> residual, optim.param_allows_wd, and infer/broadcast seams."""
    if tmp_path is None:
        with tempfile.TemporaryDirectory() as td:
            test_retro_residual_safetensors_warmstart_wd_and_seams(Path(td))
        return

    # 1. optim.param_allows_wd MUST return False for 1D retro_alpha and w_censor
    assert param_allows_wd("event_gru.retro_alpha") is False
    assert param_allows_wd("event_gru.w_censor") is False
    assert param_allows_wd("event_gru.w_out_proj") is True

    # 2. safetensors warm-start: non-residual ckpt -> retro_event_residual=True (auto zero-init)
    cfg_base = V72ModelConfig.from_preset("5m_clean", retro_event_residual=False)
    cfg_res = V72ModelConfig.from_preset("5m_clean", retro_event_residual=True)
    p_base = init_model_params(cfg_base, seed=55)
    opt_base = init_opt_state(p_base, cfg_base, use_muon=True)

    base_path = tmp_path / "actor_non_res.safetensors"
    opt_path = tmp_path / "opt_non_res.safetensors"
    save_safetensors_params(base_path, p_base, cfg=cfg_base)
    save_opt_state_safetensors(opt_path, opt_base)
    assert "retro_event_residual" not in load_safetensors_metadata(base_path)

    p_warm = load_safetensors_params(base_path, cfg_res, strict=True)
    assert "event_gru.retro_alpha" in p_warm and "event_gru.w_censor" in p_warm
    np.testing.assert_array_equal(
        np.asarray(p_warm["event_gru.retro_alpha"]), np.zeros((128,), dtype=np.float32)
    )
    np.testing.assert_array_equal(
        np.asarray(p_warm["event_gru.w_censor"]), np.zeros((cfg_res.width,), dtype=np.float32)
    )
    opt_warm = load_opt_state_safetensors(opt_path, p_warm, cfg_res, use_muon=True, strict=True)
    assert "event_gru.retro_alpha" in opt_warm.adam_m and "event_gru.w_censor" in opt_warm.adam_m
    np.testing.assert_array_equal(
        np.asarray(opt_warm.adam_m["event_gru.retro_alpha"]), np.zeros((128,), dtype=np.float32)
    )

    # Save & reload residual checkpoint: persists metadata AND infer_model_cfg_from_ckpt detects via keys OR metadata
    p_warm["event_gru.retro_alpha"] = jnp.full((128,), 0.25, dtype=jnp.float32)
    p_warm["event_gru.w_censor"] = jnp.full((cfg_res.width,), -0.15, dtype=jnp.float32)
    res_path = tmp_path / "actor_res.safetensors"
    save_safetensors_params(res_path, p_warm, cfg=cfg_res)
    meta_res = load_safetensors_metadata(res_path)
    assert meta_res.get("retro_event_residual") == "true"

    with st_safe_open(str(res_path), framework="numpy") as fh:
        keys = list(fh.keys())
        shapes = {k: tuple(int(d) for d in fh.get_slice(k).get_shape()) for k in keys}
        meta = dict(fh.metadata() or {})
    inferred_meta = infer_model_cfg_from_ckpt(keys, shapes, metadata=meta)
    inferred_keys_only = infer_model_cfg_from_ckpt(keys, shapes, metadata={})
    assert inferred_meta.retro_event_residual is True
    assert inferred_keys_only.retro_event_residual is True
    p_reloaded = load_safetensors_params(res_path, inferred_meta, strict=True)
    np.testing.assert_array_equal(
        np.asarray(p_reloaded["event_gru.retro_alpha"]),
        np.asarray(p_warm["event_gru.retro_alpha"]),
    )
    np.testing.assert_array_equal(
        np.asarray(p_reloaded["event_gru.w_censor"]),
        np.asarray(p_warm["event_gru.w_censor"]),
    )

    # 3. EvalInferParams, RolloutInferParams, BootValInferParams round-trip (base & residual)
    e_base = pack_eval_infer_params(p_base, cfg_base)
    assert e_base.event_gru is not None and len(e_base.event_gru) == 10
    assert e_base.retro_alpha is None and e_base.w_censor is None

    e_res = pack_eval_infer_params(p_warm, cfg_res)
    assert e_res.event_gru is not None and len(e_res.event_gru) == 10
    assert e_res.retro_alpha is not None and e_res.w_censor is not None
    d_eval = eval_infer_params_to_dict(e_res)
    np.testing.assert_array_equal(
        np.asarray(d_eval["event_gru.retro_alpha"]), np.asarray(p_warm["event_gru.retro_alpha"])
    )
    np.testing.assert_array_equal(
        np.asarray(d_eval["event_gru.w_censor"]), np.asarray(p_warm["event_gru.w_censor"])
    )

    r_res = pack_rollout_infer_params(p_warm, cfg_res)
    assert r_res.event_gru is not None and len(r_res.event_gru) == 10
    assert r_res.retro_alpha is not None and r_res.w_censor is not None
    d_roll = rollout_infer_params_to_dict(r_res)
    np.testing.assert_array_equal(
        np.asarray(d_roll["event_gru.w_censor"]), np.asarray(p_warm["event_gru.w_censor"])
    )
    e_from_r = _rollout_to_eval_infer(r_res)
    assert e_from_r.retro_alpha is not None and e_from_r.w_censor is not None

    q_cfg_res = V72ModelConfig.from_preset(
        "5m_clean", is_priv_qcritic=True, retro_event_residual=True
    )
    q_params = init_model_params(q_cfg_res, seed=77)
    q_params["event_gru.retro_alpha"] = jnp.full((128,), 0.2, dtype=jnp.float32)
    q_params["event_gru.w_censor"] = jnp.full((q_cfg_res.width,), 0.1, dtype=jnp.float32)
    b_res = pack_boot_val_infer_params(q_params, q_cfg_res)
    assert b_res.event_gru is not None and len(b_res.event_gru) == 10
    assert b_res.retro_alpha is not None and b_res.w_censor is not None
    d_boot = boot_val_infer_params_to_dict(b_res)
    np.testing.assert_array_equal(
        np.asarray(d_boot["event_gru.retro_alpha"]), np.asarray(q_params["event_gru.retro_alpha"])
    )

    # 4. Strict op selection + Stage-1 PrivQ broadcast seam for retro_event_residual=True
    base_op = make_event_gru_fused_vmem_op(interpret=True, retro_event_pool=False)
    sel_base = _select_event_gru_fused_40_op(
        {"event_gru_fused": base_op}, want_retro=False, want_retro_residual=False
    )
    sel_rep = _select_event_gru_fused_40_op(
        {"event_gru_fused": base_op}, want_retro=True, want_retro_residual=False
    )
    sel_res = _select_event_gru_fused_40_op(
        {"event_gru_fused": base_op}, want_retro=False, want_retro_residual=True
    )
    assert sel_base is base_op.padded_40
    assert sel_rep is base_op.retro.padded_40
    assert sel_res is base_op.retro_res.padded_40
    assert (
        _select_event_gru_fused_40_op(
            {"event_gru_fused_40": base_op.retro_res.padded_40},
            want_retro=False,
            want_retro_residual=False,
        )
        is None
    )

    q_tiny_cfg = V72ModelConfig(
        preset="test",
        width=64,
        depth=2,
        heads=1,
        ff_dim=128,
        is_priv_qcritic=True,
        enable_event_gru=True,
        enable_attn_res=False,
        retro_event_residual=True,
    )
    q_tiny_p = init_model_params(q_tiny_cfg, seed=88)
    q_tiny_p["event_gru.retro_alpha"] = jnp.full((128,), 0.3, dtype=jnp.float32)
    q_tiny_p["event_gru.w_censor"] = jnp.full((64,), -0.2, dtype=jnp.float32)
    bcast_fn = make_stage1_privq_broadcast_fn(
        q_tiny_cfg,
        num_worlds=2,
        kernel_ops={},
        u4=jnp.array([1.0, 0.6, 0.0, -1.2], dtype=jnp.float32),
    )
    q_out = bcast_fn(
        pack_eval_infer_params(q_tiny_p, q_tiny_cfg),
        jnp.zeros((2, SEQ_LEN, 128), dtype=jnp.bfloat16),
        jnp.zeros((2, 72), dtype=jnp.uint32),
        jnp.ones((2,), dtype=jnp.int32),
        jnp.zeros((2, 32, 16), dtype=jnp.int8),
        jnp.full((2,), 2, dtype=jnp.int32),
        jnp.zeros((2, 2, SEQ_LEN, 16), dtype=jnp.bfloat16),
    )
    assert q_out.shape == (2, 2, 32)
    assert bool(jnp.all(jnp.isfinite(q_out)))
