from __future__ import annotations

try:
    from _s4_v73_kernels_common import (
        SEQ_LEN,
        Any,
        _assert_clean_mosaic_mlir,
        _compute_vmem_logical_and_physical,
        _export_and_audit_mosaic,
        _f32,
        _make_tiny_cfg,
        _walk_pallas_calls,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        event_gru_fused_vmem,
        jax,
        jnp,
        make_event_gru_fused_vmem_op,
        stem_pack_3g_vmem,
    )
except ModuleNotFoundError:
    from tests._s4_v73_kernels_common import (
        SEQ_LEN,
        Any,
        _assert_clean_mosaic_mlir,
        _compute_vmem_logical_and_physical,
        _export_and_audit_mosaic,
        _f32,
        _make_tiny_cfg,
        _walk_pallas_calls,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        event_gru_fused_vmem,
        jax,
        jnp,
        make_event_gru_fused_vmem_op,
        stem_pack_3g_vmem,
    )


def test_production_vmem_budgets_and_offline_mosaic_tpu_v6e_export() -> None:
    """Verify Section 0.1 logical & physical VMEM budgets (<= 78 MiB < 92 MiB) & TPU v6e Mosaic export."""
    W, B = 512, 2048
    n_sb_ak = 684  # 2048 -> 683 SBs -> padded to multiple of 18 (n_sub=9 -> 38 tiles)
    n_sb_ch = 684  # multiple of 36 (n_sub=18 -> 19 tiles)
    cfg_a = _make_tiny_cfg(W, is_priv=False)
    cfg_q = _make_tiny_cfg(W, is_priv=True)

    # 1. EditScorer B1 (All-K SB, All-K 7g, Chosen SB) at W=512, B=2048
    sc_q_specs = {
        "scorer.w_tile_prim": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_tile_edit": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_seat": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_glob": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.w_hero_seat": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.chi_geom_emb": jax.ShapeDtypeStruct((3, W), jnp.float32),
        "scorer.w_cand_feat": jax.ShapeDtypeStruct((W, 16), jnp.float32),
        "scorer.w_mid": jax.ShapeDtypeStruct((W, W), jnp.float32),
        "scorer.b_mid": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.b": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.null_prim": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.null_seat": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.kind_emb": jax.ShapeDtypeStruct((13, W), jnp.float32),
        "scorer.scal_emb": jax.ShapeDtypeStruct((14, W), jnp.float32),
        "scorer.edit_cnt_emb": jax.ShapeDtypeStruct((4, W), jnp.float32),
        "scorer.edit_red_emb": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.w_out": jax.ShapeDtypeStruct((W,), jnp.float32),
        "scorer.b_out": jax.ShapeDtypeStruct((1,), jnp.float32),
        "scorer.w_q_rank4": jax.ShapeDtypeStruct((4, W), jnp.float32),
        "scorer.b_q_rank4": jax.ShapeDtypeStruct((4,), jnp.float32),
    }
    enc_sb_s = jax.ShapeDtypeStruct((n_sb_ak, 128, W), jnp.bfloat16)
    enc_s = jax.ShapeDtypeStruct((B, SEQ_LEN, W), jnp.bfloat16)
    dbk_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.int8)
    cf_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.bfloat16)
    lc_s = jax.ShapeDtypeStruct((B,), jnp.int32)
    ch_d_s = jax.ShapeDtypeStruct((B, 16), jnp.int8)
    ch_cf_s = jax.ShapeDtypeStruct((B, 16), jnp.bfloat16)

    def _fn_ak_sb(p: Any, es: Any, d: Any, cf: Any, lc: Any) -> Any:
        return jax.grad(
            lambda pp, e: jnp.sum(
                edit_scorer_all_k_vmem(
                    pp,
                    cfg_q,
                    desc_bk=d,
                    cand_feat_bf16=cf,
                    legal_counts=lc,
                    return_dense_bk=True,
                    emit_regret_head=True,
                    enc_sb=e,
                    orig_B=B,
                )[0]
            ),
            argnums=(0, 1),
        )(p, es)

    def _fn_ak_7g(p: Any, e: Any, d: Any, cf: Any, lc: Any) -> Any:
        return jax.grad(
            lambda pp, ee: jnp.sum(
                edit_scorer_all_k_vmem(
                    pp,
                    cfg_q,
                    ee,
                    desc_bk=d,
                    cand_feat_bf16=cf,
                    legal_counts=lc,
                    return_dense_bk=True,
                    emit_regret_head=True,
                )[0]
            ),
            argnums=(0, 1),
        )(p, e)

    def _fn_ch_sb(p: Any, es: Any, cd: Any, ccf: Any) -> Any:
        return jax.grad(
            lambda pp, e: jnp.sum(
                edit_scorer_chosen_vmem(
                    pp,
                    cfg_q,
                    chosen_desc_i8=cd,
                    chosen_cand_feat_bf16=ccf,
                    emit_regret_head=True,
                    enc_sb=e,
                    orig_B=B,
                )[0]
            ),
            argnums=(0, 1),
        )(p, es)

    # 2. Split-Stem B2 Actor (128+16) & PrivQ (128+16+16) at W=512, B=2048
    st_a_specs = {
        "stem.w": jax.ShapeDtypeStruct((W, 128), jnp.float32),
        "stem.w_ext": jax.ShapeDtypeStruct((W, 16), jnp.float32),
        "stem.pos_emb": jax.ShapeDtypeStruct((SEQ_LEN, W), jnp.float32),
        "stem.gamma": jax.ShapeDtypeStruct((W,), jnp.float32),
    }
    st_q_specs = dict(st_a_specs)
    st_q_specs["stem.w"] = jax.ShapeDtypeStruct((W, 144), jnp.float32)
    tok_s = jax.ShapeDtypeStruct((B, SEQ_LEN, 128), jnp.bfloat16)
    priv_s = jax.ShapeDtypeStruct((B, SEQ_LEN, 16), jnp.bfloat16)
    ext_s = jax.ShapeDtypeStruct((B, SEQ_LEN, 16), jnp.bfloat16)
    eg40_s = jax.ShapeDtypeStruct((B, 40, W), jnp.bfloat16)

    def _fn_stem_a(p: Any, t: Any, ex: Any, eg: Any) -> Any:
        return jax.grad(
            lambda pp, ee: jnp.sum(
                _f32(stem_pack_3g_vmem(pp, cfg_a, t, ee, tokens_ext_bf16=ex)[0])
            ),
            argnums=(0, 1),
        )(p, eg)

    def _fn_stem_q(p: Any, t: Any, pr: Any, ex: Any, eg: Any) -> Any:
        return jax.grad(
            lambda pp, ee: jnp.sum(
                _f32(
                    stem_pack_3g_vmem(
                        pp, cfg_q, t, ee, tokens_priv_extra_bf16=pr, tokens_ext_bf16=ex
                    )[0]
                )
            ),
            argnums=(0, 1),
        )(p, eg)

    # 3. Event-GRU B3 T=96 (rollout emit_h_all=False & train Fwd+Bwd) at W=512, B=2048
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
    ev96_s = jax.ShapeDtypeStruct((B, 96), jnp.uint32)
    el_s = jax.ShapeDtypeStruct((B,), jnp.int32)
    dy_eg_s = jax.ShapeDtypeStruct((B, SEQ_LEN, W), jnp.bfloat16)
    eg_op = make_event_gru_fused_vmem_op(interpret=False)

    def _fn_eg_rollout(p: Any, ev: Any, el: Any) -> Any:
        return event_gru_fused_vmem(p, ev, el, op=eg_op)

    def _fn_eg_train(p: Any, ev: Any, el: Any, dy: Any) -> Any:
        return jax.grad(
            lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, ev, el, op=eg_op)) * _f32(dy))
        )(p)

    # Programmatic VMEM audit against Section 0.1 targets!
    # Expected (logical_mib, physical_mib) ceilings within +-0.05 MiB of Section 0.1 table
    expected_vmem: dict[str, tuple[float, float]] = {
        "edit_scorer_all_k_sb_vmem_fwd": (15.723, 16.461),
        "edit_scorer_all_k_sb_vmem_bwd": (42.113, 43.289),
        "edit_scorer_all_k_vmem_bwd": (50.883, 52.195),
        "edit_scorer_chosen_sb_vmem_bwd": (37.708, 38.207),
        "hydra_stem_pack_3g_bwd_actor": (5.093, 5.633),
        "hydra_stem_pack_3g_bwd_privq": (5.184, 6.258),
        "hydra_event_gru_fwd_rollout": (35.445, 35.445),
        "hydra_event_gru_fwd_train": (41.445, 41.445),
        "hydra_event_gru_bwd": (77.250, 77.250),
    }

    j_ak_sb = jax.make_jaxpr(jax.jit(_fn_ak_sb))(sc_q_specs, enc_sb_s, dbk_s, cf_s, lc_s)
    j_ak_7g = jax.make_jaxpr(jax.jit(_fn_ak_7g))(sc_q_specs, enc_s, dbk_s, cf_s, lc_s)
    j_ch_sb = jax.make_jaxpr(jax.jit(_fn_ch_sb))(
        sc_q_specs, jax.ShapeDtypeStruct((n_sb_ch, 128, W), jnp.bfloat16), ch_d_s, ch_cf_s
    )
    j_st_a = jax.make_jaxpr(jax.jit(_fn_stem_a))(st_a_specs, tok_s, ext_s, eg40_s)
    j_st_q = jax.make_jaxpr(jax.jit(_fn_stem_q))(st_q_specs, tok_s, priv_s, ext_s, eg40_s)
    j_eg_ro = jax.make_jaxpr(jax.jit(_fn_eg_rollout))(eg_specs, ev96_s, el_s)
    j_eg_tr = jax.make_jaxpr(jax.jit(_fn_eg_train))(eg_specs, ev96_s, el_s, dy_eg_s)

    observed: dict[str, dict[str, Any]] = {}
    for eqn in (
        _walk_pallas_calls(j_ak_sb) + _walk_pallas_calls(j_ak_7g) + _walk_pallas_calls(j_ch_sb)
    ):
        b = _compute_vmem_logical_and_physical(eqn)
        observed[b["name"]] = b
    for eqn in _walk_pallas_calls(j_st_a):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_stem_pack_3g_bwd":
            observed["hydra_stem_pack_3g_bwd_actor"] = b
    for eqn in _walk_pallas_calls(j_st_q):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_stem_pack_3g_bwd":
            observed["hydra_stem_pack_3g_bwd_privq"] = b
    for eqn in _walk_pallas_calls(j_eg_ro):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_event_gru_fwd":
            observed["hydra_event_gru_fwd_rollout"] = b
    for eqn in _walk_pallas_calls(j_eg_tr):
        b = _compute_vmem_logical_and_physical(eqn)
        if b["name"] == "hydra_event_gru_fwd":
            observed["hydra_event_gru_fwd_train"] = b
        else:
            observed[b["name"]] = b

    print("\n=== Stage S4 v7.3 Production VMEM Budgets (W=512, B=2048, BF16, limit=92 MiB) ===")
    for k, (exp_log, exp_phy) in expected_vmem.items():
        b = observed[k]
        assert b["limit_mib"] == 92.0, f"{k} limit={b['limit_mib']} != 92.0"
        assert b["logical_mib"] <= 78.0 and b["physical_mib"] <= 78.0, (
            f"{k} VMEM > 78 MiB: log={b['logical_mib']:.3f} phy={b['physical_mib']:.3f}"
        )
        assert abs(b["logical_mib"] - exp_log) < 0.05, (
            f"{k} logical {b['logical_mib']:.3f} MiB != expected {exp_log:.3f} MiB"
        )
        assert abs(b["physical_mib"] - exp_phy) < 0.05, (
            f"{k} physical {b['physical_mib']:.3f} MiB != expected {exp_phy:.3f} MiB"
        )
        print(
            f"  {k:<32s} | logical={b['logical_mib']:6.3f} MiB | phys={b['physical_mib']:6.3f} MiB "
            f"| headroom={92.0 - b['physical_mib']:5.2f} MiB"
        )

    # Offline Mosaic `jax.export(..., platforms=('tpu',))` on TPU v6 lite!
    hlo_ak, mods_ak = _export_and_audit_mosaic(_fn_ak_sb, sc_q_specs, enc_sb_s, dbk_s, cf_s, lc_s)
    assert "stablehlo.scatter" not in hlo_ak
    assert set(mods_ak) == {"edit_scorer_all_k_sb_vmem_fwd", "edit_scorer_all_k_sb_vmem_bwd"}
    for mname, mtxt in mods_ak.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=False)

    hlo_ch, mods_ch = _export_and_audit_mosaic(
        _fn_ch_sb,
        sc_q_specs,
        jax.ShapeDtypeStruct((n_sb_ch, 128, W), jnp.bfloat16),
        ch_d_s,
        ch_cf_s,
    )
    assert "stablehlo.scatter" not in hlo_ch
    assert set(mods_ch) == {"edit_scorer_chosen_sb_vmem_fwd", "edit_scorer_chosen_sb_vmem_bwd"}
    for mname, mtxt in mods_ch.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=False)

    hlo_st, mods_st = _export_and_audit_mosaic(_fn_stem_q, st_q_specs, tok_s, priv_s, ext_s, eg40_s)
    assert "stablehlo.scatter" not in hlo_st
    assert set(mods_st) == {"hydra_stem_pack_3g_fwd", "hydra_stem_pack_3g_bwd"}
    for mname, mtxt in mods_st.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=False)

    hlo_eg, mods_eg = _export_and_audit_mosaic(_fn_eg_train, eg_specs, ev96_s, el_s, dy_eg_s)
    assert "stablehlo.scatter" not in hlo_eg
    assert set(mods_eg) == {"hydra_event_gru_fwd", "hydra_event_gru_bwd"}
    for mname, mtxt in mods_eg.items():
        _assert_clean_mosaic_mlir(mname, mtxt, allow_scf_for=True)

    print("[PASS] Offline TPU v6e Mosaic export & MLIR audit (0 scatter, 0 mixed matmul, 0 bad i1)")
