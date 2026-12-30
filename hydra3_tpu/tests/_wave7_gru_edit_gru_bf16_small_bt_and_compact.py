from __future__ import annotations

from ._h3_w7_common import (
    _EG_KEYS,
    V72ModelConfig,
    _bf16,
    _choose_fused_bt,
    _f32,
    edit_scorer_all_k,
    edit_scorer_compact,
    edit_scorer_forward,
    event_gru_forward,
    event_gru_fused_vmem,
    export,
    has_sparsecore,
    init_model_params,
    is_sparsecore_available,
    jax,
    jnp,
    make_edit_scorer_ops,
    make_event_gru_fused_vmem_op,
    np,
    stem_pack_3g_vmem,
)
from ._wave7_gru_edit_k2_recurrence_and_gru_fp32 import (
    _make_edit_batch,
    _make_eg_params,
    _make_rich_events,
    _make_scorer_params,
    _max_abs,
    _ref_edit_scorer_pure_fp32,
    _rel,
)


def test_event_gru_fused_vmem_bf16_b16_b256_and_mlir() -> None:
    eg_params = _make_eg_params(seed=23)
    rng = np.random.default_rng(501)

    for B in (16, 256):
        ev = _make_rich_events(rng, B)
        if B == 16:
            el = jnp.asarray(
                [0, 12, 1, 2, 4, 5, 7, 8, 9, 15, 16, 31, 32, 47, 71, 72], dtype=jnp.int32
            )
        else:
            el_np = rng.integers(0, 73, size=(B,), dtype=np.int32)
            el_np[0] = 0
            el_np[1] = 12
            el_np[2] = 72
            el = jnp.asarray(el_np)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        y_ref = event_gru_forward(eg_params, ev, el)
        y_fus = event_gru_fused_vmem(eg_params, ev, el, interpret=True)
        f_abs = _max_abs(y_ref, y_fus)
        f_rel = _rel(y_ref, y_fus)
        assert f_abs < 1e-3 and f_rel < 1e-3, (
            f"BF16 fused B={B} fwd mismatch: abs={f_abs}, rel={f_rel}"
        )
        assert float(jnp.max(jnp.abs(_f32(y_fus[0])))) == 0.0, (
            f"B={B} ev_len==0 must output exact 0"
        )

        # Verify save_cache=True returns identical output + [72, B, 128] bf16 h_all_tb
        if B == 16:
            y_sc, cache = event_gru_fused_vmem(eg_params, ev, el, save_cache=True, interpret=True)
            assert _max_abs(y_fus, y_sc) == 0.0
            assert (
                cache["h_all_tb"].shape == (72, B, 128) and cache["h_all_tb"].dtype == jnp.bfloat16
            )
            assert float(jnp.max(jnp.abs(_f32(cache["h_all_tb"][:, 0, :])))) == 0.0

        # Verify all 10 parameter gradients + d_out on mean loss
        gr_bf = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_forward(p, _ev, _el)) * _f32(_dy)
            )
        )(eg_params)
        gr_f32 = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_forward(p, _ev, _el, gru_fp32_matmul=True)) * _f32(_dy)
            )
        )(eg_params)
        gf = jax.grad(
            lambda p, _ev=ev, _el=el, _dy=dy: jnp.mean(
                _f32(event_gru_fused_vmem(p, _ev, _el, interpret=True)) * _f32(_dy)
            )
        )(eg_params)

        worst_abs_bf = max(_max_abs(gr_bf[k], gf[k]) for k in _EG_KEYS)
        worst_rel_f32 = max(_rel(gr_f32[k], gf[k]) for k in _EG_KEYS)
        worst_rel_bf = max(_rel(gr_bf[k], gf[k]) for k in _EG_KEYS)
        assert worst_abs_bf < 1e-3, f"B={B} grad max_abs={worst_abs_bf}"
        assert worst_rel_f32 < 5e-3, f"B={B} grad rel vs fp32 ref={worst_rel_f32}"
        assert worst_rel_bf < 1.5e-2, f"B={B} grad rel vs bf16 xla ref={worst_rel_bf}"
        print(
            f"[PASS] event_gru_fused_vmem BF16 B={B} (detect_races=True: "
            f"fwd_abs={f_abs:.2e}, fwd_rel={f_rel:.2e}, grad_abs={worst_abs_bf:.2e}, "
            f"grad_rel_vs_f32={worst_rel_f32:.2e}, grad_rel_vs_bf16={worst_rel_bf:.2e})"
        )

    # Verify offline TPU Mosaic MLIR lowering (inference + training fwd/bwd at B=256, bt=256)
    op_tpu = make_event_gru_fused_vmem_op(interpret=False)
    p_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in eg_params.items()}
    ev_s = jax.ShapeDtypeStruct((256, 72), jnp.uint32)
    el_s = jax.ShapeDtypeStruct((256,), jnp.int32)
    dy_s = jax.ShapeDtypeStruct((256, 39, 384), jnp.bfloat16)
    exp_inf = export.export(
        jax.jit(lambda p, ev, el: event_gru_fused_vmem(p, ev, el, op=op_tpu)), platforms=("tpu",)
    )(p_specs, ev_s, el_s)
    exp_trn = export.export(
        jax.jit(
            lambda p, ev, el, dy: jax.grad(
                lambda pp: jnp.sum(_f32(event_gru_fused_vmem(pp, ev, el, op=op_tpu)) * _f32(dy))
            )(p)
        ),
        platforms=("tpu",),
    )(p_specs, ev_s, el_s, dy_s)
    assert len(exp_inf.mlir_module()) > 1000 and len(exp_trn.mlir_module()) > 1000
    print(
        f"[PASS] event_gru_fused_vmem TPU Mosaic MLIR lowering "
        f"(inf={len(exp_inf.mlir_module())}B, train_fwd_bwd={len(exp_trn.mlir_module())}B)"
    )


def test_event_gru_fused_vmem_small_bt_32_64() -> None:
    # 1. Exact tile-size selection and b_pad idempotency across all search/train batch sizes
    expected_tiles = (
        (16, 384, False, (32, 32)),
        (24, 384, False, (32, 32)),
        (32, 384, False, (32, 32)),
        (48, 384, False, (64, 64)),
        (64, 384, False, (64, 64)),
        (96, 384, False, (128, 128)),
        (128, 384, False, (128, 128)),
        (192, 384, False, (256, 256)),
        (256, 384, False, (256, 256)),
        (256, 512, False, (256, 256)),
        (256, 640, False, (128, 256)),
        (24, 384, True, (32, 32)),
        (48, 384, True, (64, 64)),
        (96, 384, True, (128, 128)),
        (256, 384, True, (128, 256)),
    )
    for b_sz, w_dim, fp32_m, exp_bt_pad in expected_tiles:
        got = _choose_fused_bt(b_sz, w_dim, fp32_matmul=fp32_m)
        assert got == exp_bt_pad, f"B={b_sz} W={w_dim} fp32={fp32_m}: got {got} != {exp_bt_pad}"
        assert _choose_fused_bt(got[1], w_dim, fp32_matmul=fp32_m) == got, (
            f"_choose_fused_bt not idempotent on b_pad={got[1]}"
        )

    # 2. Fast CPU interpret=True Fwd+Bwd parity on B=24 (bt=32) & B=48 (bt=64), retro=False/True
    eg_params = _make_eg_params(seed=37)
    rng = np.random.default_rng(601)

    for B, exp_bt in ((24, 32), (48, 64)):
        ev = _make_rich_events(rng, B)
        el_np = rng.integers(0, 9, size=(B,), dtype=np.int32)
        el_np[0] = 0
        el_np[1] = 8
        el_np[2] = 12 if B == 24 else 8  # B=24 exercises 2 active chunks (t_base > 0 in Bwd)
        el = jnp.asarray(el_np)
        dy = jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16)

        y_fus_std = None
        for retro in (False, True):

            def _ref_loss(p, _ev=ev, _el=el, _dy=dy, _r=retro):
                y = event_gru_forward(p, _ev, _el, gru_fp32_matmul=True, retro_event_pool=_r)
                return jnp.mean(_f32(y) * _f32(_dy)), y

            def _fus_loss(p, _ev=ev, _el=el, _dy=dy, _r=retro):
                y = event_gru_fused_vmem(p, _ev, _el, interpret=True, retro_event_pool=_r)
                return jnp.mean(_f32(y) * _f32(_dy)), y

            (_, y_ref), gr = jax.jit(jax.value_and_grad(_ref_loss, has_aux=True))(eg_params)
            (_, y_fus), gf = jax.jit(jax.value_and_grad(_fus_loss, has_aux=True))(eg_params)
            if not retro:
                y_fus_std = y_fus
            f_abs = _max_abs(y_ref, y_fus)
            f_rel = _rel(y_ref, y_fus)
            assert f_abs < 1.5e-2 and f_rel < 5e-3, (
                f"Small-bt B={B} bt={exp_bt} retro={retro} fwd: abs={f_abs}, rel={f_rel}"
            )
            assert float(jnp.max(jnp.abs(_f32(y_fus[0])))) == 0.0

            worst_rel = max(
                _rel(gr[k], gf[k]) for k in _EG_KEYS if float(jnp.linalg.norm(_f32(gr[k]))) > 1e-6
            )
            assert worst_rel < 1e-2, (
                f"Small-bt B={B} bt={exp_bt} retro={retro} grad rel={worst_rel}"
            )

        # Verify return_padded_40=True shape (bt, 40, 384) and bit-exact match with [B, 39, 384]
        y_p40 = jax.jit(
            lambda p, _ev=ev, _el=el: event_gru_fused_vmem(
                p, _ev, _el, interpret=True, return_padded_40=True, retro_event_pool=False
            )
        )(eg_params)
        assert y_p40.shape == (exp_bt, 40, 384), f"Expected ({exp_bt}, 40, 384), got {y_p40.shape}"
        assert y_fus_std is not None and _max_abs(y_p40[:B, :39, :], y_fus_std) == 0.0

    # 3. Offline TPU Mosaic MLIR lowering across B in (24, 48, 64, 96) + stem_pack_3g handoff
    cfg_14m = V72ModelConfig.from_preset("14m", is_priv_qcritic=False)
    full_params = init_model_params(cfg_14m, seed=43)
    p_specs = {k: jax.ShapeDtypeStruct(v.shape, v.dtype) for k, v in eg_params.items()}
    stem_specs = {
        k: jax.ShapeDtypeStruct(full_params[k].shape, full_params[k].dtype)
        for k in ("stem.w", "stem.pos_emb", "stem.gamma")
    }
    full_specs = {**p_specs, **stem_specs}

    for retro in (False, True):
        op_tpu = make_event_gru_fused_vmem_op(interpret=False, retro_event_pool=retro)
        for b_tpu in (24, 48):
            ev_s = jax.ShapeDtypeStruct((b_tpu, 72), jnp.uint32)
            el_s = jax.ShapeDtypeStruct((b_tpu,), jnp.int32)
            dy_s = jax.ShapeDtypeStruct((b_tpu, 39, 384), jnp.bfloat16)
            if not retro:
                exp_i = export.export(
                    jax.jit(
                        lambda p, ev, el, _op=op_tpu: event_gru_fused_vmem(
                            p, ev, el, op=_op, retro_event_pool=False
                        )
                    ),
                    platforms=("tpu",),
                )(p_specs, ev_s, el_s)
                assert len(exp_i.mlir_module()) > 1000
            exp_g = export.export(
                jax.jit(
                    lambda p, ev, el, dy, _op=op_tpu, _r=retro: jax.grad(
                        lambda pp: jnp.sum(
                            _f32(event_gru_fused_vmem(pp, ev, el, op=_op, retro_event_pool=_r))
                            * _f32(dy)
                        )
                    )(p)
                ),
                platforms=("tpu",),
            )(p_specs, ev_s, el_s, dy_s)
            assert len(exp_g.mlir_module()) > 1000

    # Verify padded_40 -> stem_pack_3g_vmem Fwd+Bwd MLIR at B=24 (bt=32), B=64 (bt=64), B=96 (bt=128)
    op_p40 = make_event_gru_fused_vmem_op(interpret=False, return_padded_40=True)
    for b_tpu in (24, 64, 96):
        tok_s = jax.ShapeDtypeStruct((b_tpu, 39, 128), jnp.bfloat16)
        ev_s = jax.ShapeDtypeStruct((b_tpu, 72), jnp.uint32)
        el_s = jax.ShapeDtypeStruct((b_tpu,), jnp.int32)
        exp_chain = export.export(
            jax.jit(
                lambda p, tok, ev, el: jax.grad(
                    lambda pp: jnp.sum(
                        _f32(
                            stem_pack_3g_vmem(
                                pp,
                                cfg_14m,
                                tok,
                                event_gru_fused_vmem(pp, ev, el, op=op_p40, return_padded_40=True),
                            )[0]
                        )
                    )
                )(p)
            ),
            platforms=("tpu",),
        )(full_specs, tok_s, ev_s, el_s)
        assert len(exp_chain.mlir_module()) > 1000

    print(
        "[PASS] event_gru_fused_vmem small-batch bt=32/64 "
        "(B=24/48 retro=F/T interpret parity + B=24/48/64/96 & stem_pack_3g TPU MLIR)"
    )


def test_edit_scorer_compact_fp32_bf16_and_overflow() -> None:
    assert has_sparsecore is False
    assert is_sparsecore_available() is False
    ops = make_edit_scorer_ops(compact_mult=16)
    assert "edit_scorer_all_k" in ops and "edit_scorer_chosen" in ops

    rng = np.random.default_rng(701)
    B = 24
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.5, (B, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)

    for is_priv, emit_reg in ((False, False), (True, True)):
        cfg, sc_params, sc_keys = _make_scorer_params(is_priv=is_priv, seed=31 if is_priv else 19)

        # Case A: Compact regime (total_legal <= 16*B, with lc=0, lc=1, non-contiguous offsets)
        lcs_c = rng.integers(0, 18, size=(B,), dtype=np.int32)
        lcs_c[0] = 0
        lcs_c[7] = 0
        lcs_c[13] = 1
        assert int(np.sum(lcs_c)) <= 16 * B
        desc_c, gid_c, offs_c, lcs_c_j = _make_edit_batch(rng, B, lcs_c, non_contiguous=True)

        # Case B: Overflow fallback regime (total_legal > 16*B -> triggers lax.cond -> M_full=32*B!)
        lcs_o = rng.integers(24, 31, size=(B,), dtype=np.int32)
        assert int(np.sum(lcs_o)) > 16 * B
        desc_o, gid_o, offs_o, lcs_o_j = _make_edit_batch(rng, B, lcs_o, non_contiguous=False)

        for tag, (desc, gid, offs, lcs) in (
            ("compact", (desc_c, gid_c, offs_c, lcs_c_j)),
            ("overflow", (desc_o, gid_o, offs_o, lcs_o_j)),
        ):
            for ret_bk in (True, False):
                # 1. Pure FP32 Fwd + Bwd (all scorer param grads + d_h_tokens): max_abs < 1e-5
                r32 = _ref_edit_scorer_pure_fp32(
                    sc_params,
                    cfg,
                    enc_f32,
                    desc,
                    offs,
                    lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                )
                c32 = edit_scorer_compact(
                    sc_params,
                    cfg,
                    enc_f32,
                    desc,
                    gid,
                    cand_offsets=offs,
                    legal_counts=lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                )
                f32_abs = max(_max_abs(a, b) for a, b in zip(r32, c32) if a is not None)
                assert f32_abs < 1e-5, f"FP32 {tag} priv={is_priv} bk={ret_bk} fwd_abs={f32_abs}"

                def _loss32(out):
                    a, q, rg = out
                    w_a = jnp.sin(jnp.arange(a.size, dtype=jnp.float32).reshape(a.shape))
                    s = jnp.mean(a * w_a)
                    if q is not None:
                        w_q = jnp.cos(jnp.arange(q.size, dtype=jnp.float32).reshape(q.shape))
                        s = s + jnp.mean(q * w_q)
                    if rg is not None:
                        s = s + 0.3 * jnp.mean(rg * w_a)
                    return s

                gr32 = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            _ref_edit_scorer_pure_fp32(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _offs,
                                _lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_f32)
                gc32 = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _gid=gid, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            edit_scorer_compact(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _gid,
                                cand_offsets=_offs,
                                legal_counts=_lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                                fp32_matmul=True,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_f32)
                gp32 = max(_max_abs(gr32[0][k], gc32[0][k]) for k in sc_keys)
                ge32 = _max_abs(gr32[1], gc32[1])
                assert gp32 < 1e-5 and ge32 < 1e-5, (
                    f"FP32 {tag} priv={is_priv} bk={ret_bk} gp={gp32}, ge={ge32}"
                )

                # 2. Production BF16 Fwd + Bwd vs model.edit_scorer_forward: max_abs < 1e-3
                rbf = edit_scorer_forward(
                    sc_params,
                    cfg,
                    enc_bf16,
                    desc,
                    gid,
                    cand_offsets=offs,
                    legal_counts=lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                )
                cbf = edit_scorer_all_k(
                    sc_params,
                    cfg,
                    enc_bf16,
                    desc,
                    gid,
                    cand_offsets=offs,
                    legal_counts=lcs,
                    return_dense_bk=ret_bk,
                    emit_regret_head=emit_reg,
                )
                fbf_abs = max(_max_abs(a, b) for a, b in zip(rbf, cbf) if a is not None)
                assert fbf_abs < 1e-5, f"BF16 {tag} priv={is_priv} bk={ret_bk} fwd_abs={fbf_abs}"

                grbf = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _gid=gid, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            edit_scorer_forward(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _gid,
                                cand_offsets=_offs,
                                legal_counts=_lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_bf16)
                gcbf = jax.grad(
                    lambda p, e, _cfg=cfg, _desc=desc, _gid=gid, _offs=offs, _lcs=lcs, _ret_bk=ret_bk, _emit_reg=emit_reg: (
                        _loss32(
                            edit_scorer_all_k(
                                p,
                                _cfg,
                                e,
                                _desc,
                                _gid,
                                cand_offsets=_offs,
                                legal_counts=_lcs,
                                return_dense_bk=_ret_bk,
                                emit_regret_head=_emit_reg,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_params, enc_bf16)
                gpbf = max(_max_abs(grbf[0][k], gcbf[0][k]) for k in sc_keys)
                gebf = _max_abs(grbf[1], gcbf[1])
                assert gpbf < 1e-3 and gebf < 1e-3, (
                    f"BF16 {tag} priv={is_priv} bk={ret_bk} gp={gpbf}, ge={gebf}"
                )

        # 3. Ragged fallback (cand_offsets=None, legal_counts=None)
        r_rag = edit_scorer_forward(
            sc_params, cfg, enc_bf16, desc_c, gid_c, emit_regret_head=emit_reg
        )
        c_rag = edit_scorer_all_k(
            sc_params, cfg, enc_bf16, desc_c, gid_c, emit_regret_head=emit_reg
        )
        rag_abs = max(_max_abs(a, b) for a, b in zip(r_rag, c_rag) if a is not None)
        assert rag_abs < 1e-5, f"Ragged fallback priv={is_priv} fwd_abs={rag_abs}"

        print(
            f"[PASS] edit_scorer_compact priv={is_priv} (compact + overflow>{16 * B} + ragged: "
            f"FP32 fwd={f32_abs:.2e} gp={gp32:.2e} ge={ge32:.2e}; "
            f"BF16 fwd={fbf_abs:.2e} gp={gpbf:.2e} ge={gebf:.2e})"
        )
