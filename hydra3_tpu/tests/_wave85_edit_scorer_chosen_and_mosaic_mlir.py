from __future__ import annotations

try:
    from _wave85_edit_scorer_common import (
        _bf16,
        _edit_scorer_all_k_bwd_pallas,
        _edit_scorer_all_k_fwd_pallas,
        _edit_scorer_chosen_bwd_pallas,
        _edit_scorer_chosen_fwd_pallas,
        _make_rich_edit_batch,
        _make_scorer_params,
        _max_abs,
        _rel,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_forward,
        edit_scorer_chosen_vmem,
        jax,
        jnp,
        np,
    )
    from _wave85_edit_scorer_pure_fp32_refs_and_mosaic import (
        _capture_mosaic_modules,
        _parse_mosaic_module_metrics,
        _ref_chosen_pure_fp32,
        _weighted_loss,
    )
except ModuleNotFoundError:
    from tests._wave85_edit_scorer_common import (
        _bf16,
        _edit_scorer_all_k_bwd_pallas,
        _edit_scorer_all_k_fwd_pallas,
        _edit_scorer_chosen_bwd_pallas,
        _edit_scorer_chosen_fwd_pallas,
        _make_rich_edit_batch,
        _make_scorer_params,
        _max_abs,
        _rel,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_forward,
        edit_scorer_chosen_vmem,
        jax,
        jnp,
        np,
    )
    from tests._wave85_edit_scorer_pure_fp32_refs_and_mosaic import (
        _capture_mosaic_modules,
        _parse_mosaic_module_metrics,
        _ref_chosen_pure_fp32,
        _weighted_loss,
    )

# Test 3: Chosen-Action Fwd + Bwd Parity (with Wave-8.5 `(64, 128)` + cached dsilu)


def test_chosen_vmem_wave85_parity() -> None:
    rng = np.random.default_rng(8503)
    B = 120  # > 112 -> 2 tiles + both seat halves
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.42, (B, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    lcs_one = np.full((B,), 8, dtype=np.int32)
    _, _, _, _, desc_bk = _make_rich_edit_batch(rng, B, lcs_one)
    ch_np = np.asarray(desc_bk[:, 0, :]).copy()
    for base in (0, 60, 112):
        for k in range(8):
            ch_np[base + k] = np.asarray(desc_bk[0, k, :])
    ch_desc = jnp.asarray(ch_np)

    for is_priv, emit_reg in ((False, False), (True, False), (True, True)):
        cfg, sc_p, sc_keys = _make_scorer_params(is_priv=is_priv, seed=854 if is_priv else 853)
        active_keys = list(sc_keys)
        if is_priv and (not emit_reg):
            active_keys = [k for k in active_keys if k not in ("scorer.w_out", "scorer.b_out")]

        # FP32 exact parity
        r32 = _ref_chosen_pure_fp32(sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg)
        v32 = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg, fp32_matmul=True, interpret=True
        )
        assert max(_max_abs(a, b) for a, b in zip(r32, v32) if a is not None) < 1e-5
        gr32 = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *_ref_chosen_pure_fp32(p, _cfg, e, ch_desc, emit_regret_head=_er)
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gv32 = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(
                    p, _cfg, e, ch_desc, emit_regret_head=_er, fp32_matmul=True, interpret=True
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        assert max(_rel(gr32[0][k], gv32[0][k]) for k in active_keys) < 1e-5
        assert _rel(gr32[1], gv32[1]) < 1e-5

        # BF16 parity + [B, 1, 16] shape compatibility
        rbf = edit_scorer_chosen_forward(sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg)
        vbf = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg, interpret=True
        )
        vbf_3d = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc[:, None, :], emit_regret_head=emit_reg, interpret=True
        )
        f_abs = max(_max_abs(a, b) for a, b in zip(rbf, vbf) if a is not None)
        assert (
            f_abs < 2e-5 and vbf_3d[0].shape == (B, 1) and _max_abs(vbf[0], vbf_3d[0][:, 0]) == 0.0
        )

        grbf = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *edit_scorer_chosen_forward(p, _cfg, e, ch_desc, emit_regret_head=_er)
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gvbf = jax.grad(
            lambda p, e, _cfg=cfg, _er=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(p, _cfg, e, ch_desc, emit_regret_head=_er, interpret=True)
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gp_rel = max(_rel(grbf[0][k], gvbf[0][k]) for k in active_keys)
        ge_rel = _rel(grbf[1], gvbf[1])
        assert gp_rel < 2e-2 and ge_rel < 2e-2
        print(
            f"[PASS] chosen_vmem priv={is_priv!s:5s} reg={emit_reg!s:5s} | BF16 fwd={f_abs:.2e} gp_rel={gp_rel:.2e} ge_rel={ge_rel:.2e}"
        )


def test_mosaic_tpu_v6e_wave85_mlir_audit() -> None:
    cfg_q, sc_q, _ = _make_scorer_params(is_priv=True, seed=855)
    pq_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in sc_q.items()}

    for B, expected_tiles, expected_exp in ((180, 7, 96), (2048, 37, 192)):
        enc_s = jax.ShapeDtypeStruct((B, 39, 384), jnp.bfloat16)
        dbk_s = jax.ShapeDtypeStruct((B, 32, 16), jnp.int8)
        lc_s = jax.ShapeDtypeStruct((B,), jnp.int32)
        mods, dt = _capture_mosaic_modules(
            jax.grad(
                lambda p, e, db, lc: _weighted_loss(
                    *edit_scorer_all_k_vmem(
                        p,
                        cfg_q,
                        e,
                        desc_bk=db,
                        legal_counts=lc,
                        return_dense_bk=True,
                        emit_regret_head=True,
                    )
                ),
                argnums=(0, 1),
            ),
            pq_specs,
            enc_s,
            dbk_s,
            lc_s,
        )
        assert set(mods) == {"edit_scorer_all_k_vmem_fwd", "edit_scorer_all_k_vmem_bwd"}

        mf = _parse_mosaic_module_metrics(mods["edit_scorer_all_k_vmem_fwd"])
        mb = _parse_mosaic_module_metrics(mods["edit_scorer_all_k_vmem_bwd"])

        for tag, m in (("fwd", mf), ("bwd", mb)):
            assert m["n_tiles"] == expected_tiles, (
                f"B={B} {tag} tiles={m['n_tiles']} != {expected_tiles}"
            )
            assert m["vmem_db_mib"] < 48.0, f"B={B} {tag} VMEM too high: {m['vmem_db_mib']:.2f} MiB"
            assert m["w2d_bcasts"] == 0, f"B={B} {tag} unexpected w2d_buf broadcast!"
            assert m["v256_f32_vpu"] == 0, f"B={B} {tag} unexpected (256, 128) f32 VPU op!"
            assert m["v128_f32_vpu"] == 0, f"B={B} {tag} unexpected (128, 128) f32 VPU op!"
            assert m["mixed_mm"] == 0, f"B={B} {tag} unexpected mixed F32xBF16 matmul!"
            assert m["scf_for"] == 0, f"B={B} {tag} unexpected scf.for fence!"
            assert not m["bad_i1"], f"B={B} {tag} illegal i1 op: {m['bad_i1'][:2]}"
            assert not m["bad_loads"], f"B={B} {tag} unaligned load: {m['bad_loads'][:2]}"
            assert m["exp"] == expected_exp and m["divf"] == expected_exp, (
                f"B={B} {tag} unexpected SFU exp={m['exp']} divf={m['divf']} (expected {expected_exp})"
            )

        assert mb["fused_dtiles_mm"] == 1, (
            f"B={B} bwd missing fused [N, 768] @ [768, 384] dtiles GEMM!"
        )
        print(
            f"[PASS] Mosaic v6e B={B:4d} (tiles={expected_tiles:2d}, lower={dt:.3f}s) | "
            f"Fwd: VMEM={mf['vmem_1x_mib']:.2f}/{mf['vmem_db_mib']:.2f}MiB mm={mf['mm_total']} exp={mf['exp']} scf={mf['scf_for']} | "
            f"Bwd: VMEM={mb['vmem_1x_mib']:.2f}/{mb['vmem_db_mib']:.2f}MiB mm={mb['mm_total']} exp={mb['exp']} scf={mb['scf_for']} fused_dtiles=1"
        )

    # Also prove direct `_pallas` calls with `f32` `w_head_8` emit ZERO mixed F32xBF16 tpu.matmul (All-K & Chosen)!
    mods_direct, dt_dir = _capture_mosaic_modules(
        lambda t, s, g, d, dy, wtpe, ws, wg, wm, bm, sh, wh_f32, tc, sc, gc, dc, dyc, wtp, wte, sh128: (
            _edit_scorer_all_k_fwd_pallas(
                t, s, g, d, wtpe, ws, wg, wm, bm, sh, wh_f32, n_sb=8, fp32_matmul=False
            ),
            _edit_scorer_all_k_bwd_pallas(
                t, s, g, d, dy, wtpe, ws, wg, wm, bm, sh, wh_f32, n_sb=8, fp32_matmul=False
            )[0],
            _edit_scorer_chosen_fwd_pallas(
                tc, sc, gc, dc, wtp, wte, ws, wg, wm, bm, sh128, wh_f32, fp32_matmul=False
            ),
            _edit_scorer_chosen_bwd_pallas(
                tc, sc, gc, dc, dyc, wtp, wte, ws, wg, wm, bm, sh128, wh_f32, fp32_matmul=False
            )[0],
        ),
        jax.ShapeDtypeStruct((37, 2048, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((37, 256, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((37, 64, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((37, 4, 16, 128), jnp.uint32),
        jax.ShapeDtypeStruct((37, 8, 2048), jnp.float32),
        jax.ShapeDtypeStruct((768, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),
        jax.ShapeDtypeStruct((40, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((8, 384), jnp.float32),  # Deliberate f32 w_head_8!
        jax.ShapeDtypeStruct((19, 16, 256, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((19, 2, 256, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((19, 128, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((19, 4, 128, 128), jnp.uint32),
        jax.ShapeDtypeStruct((19, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((384, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((128, 384), jnp.bfloat16),
    )
    assert len(mods_direct) == 4
    for k, mtext in mods_direct.items():
        md = _parse_mosaic_module_metrics(mtext)
        assert md["mixed_mm"] == 0, (
            f"Direct call {k} leaked mixed F32xBF16 matmul with f32 w_head_8!"
        )

    # Also verify Chosen Fwd + Bwd at B=2048 (zero mixed_mm, zero (256,128)/(128,128) SiLU, halved Bwd exp!)
    mods_ch, dt_ch = _capture_mosaic_modules(
        jax.grad(
            lambda p, e, cd: _weighted_loss(
                *edit_scorer_chosen_vmem(p, cfg_q, e, cd, emit_regret_head=True)
            ),
            argnums=(0, 1),
        ),
        pq_specs,
        jax.ShapeDtypeStruct((2048, 39, 384), jnp.bfloat16),
        jax.ShapeDtypeStruct((2048, 16), jnp.int8),
    )
    mcf = _parse_mosaic_module_metrics(mods_ch["edit_scorer_chosen_vmem_fwd"])
    mcb = _parse_mosaic_module_metrics(mods_ch["edit_scorer_chosen_vmem_bwd"])
    for tag, m in (("chosen_fwd", mcf), ("chosen_bwd", mcb)):
        assert m["mixed_mm"] == 0 and m["v256_f32_vpu"] == 0 and m["v128_f32_vpu"] == 0
        assert not m["bad_i1"] and not m["bad_loads"]
        assert m["vmem_db_mib"] < 32.0, f"{tag} VMEM too high: {m['vmem_db_mib']:.2f} MiB"
    assert mcb["exp"] == mcf["exp"] == 12, (
        f"Expected cached dsilu exp=12 in chosen_bwd, got {mcb['exp']}"
    )
    print(
        f"[PASS] Mosaic v6e Chosen B=2048 (lower={dt_ch:.3f}s) + direct f32-whead guard ({dt_dir:.3f}s) | "
        f"Chosen Fwd={mcf['vmem_db_mib']:.2f}MiB exp={mcf['exp']} | Bwd={mcb['vmem_db_mib']:.2f}MiB exp={mcb['exp']}"
    )
