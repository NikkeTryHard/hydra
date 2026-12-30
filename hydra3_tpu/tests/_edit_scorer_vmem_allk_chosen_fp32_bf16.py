from __future__ import annotations

try:
    from _edit_scorer_vmem_common import (
        _bf16,
        _f32,
        _make_rich_edit_batch,
        _make_scorer_params,
        _max_abs,
        _ref_all_k_pure_fp32,
        _ref_chosen_pure_fp32,
        _rel,
        _weighted_loss,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_forward,
        edit_scorer_chosen_vmem,
        edit_scorer_forward,
        gather_desc_bk,
        jax,
        jnp,
        make_edit_scorer_vmem_ops,
        np,
    )
except ModuleNotFoundError:
    from tests._edit_scorer_vmem_common import (
        _bf16,
        _f32,
        _make_rich_edit_batch,
        _make_scorer_params,
        _max_abs,
        _ref_all_k_pure_fp32,
        _ref_chosen_pure_fp32,
        _rel,
        _weighted_loss,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_forward,
        edit_scorer_chosen_vmem,
        edit_scorer_forward,
        gather_desc_bk,
        jax,
        jnp,
        make_edit_scorer_vmem_ops,
        np,
    )


# Test 1: edit_scorer_all_k_vmem Exact FP32 & BF16 Fwd/Bwd + All Edge Cases


def test_edit_scorer_all_k_vmem_exact_fp32_and_bf16_edge_cases() -> None:
    ops = make_edit_scorer_vmem_ops(interpret=True)
    assert "edit_scorer_all_k" in ops and "edit_scorer_chosen" in ops

    rng = np.random.default_rng(101)
    B = 35  # non-multiple of 28 -> 2 tiles (28 + 7 + 21 padded games!)
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.45, (B, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    lcs_np = rng.integers(0, 33, size=(B,), dtype=np.int32)
    lcs_np[0] = 0  # n_cand == 0
    lcs_np[1] = 1  # n_cand == 1
    lcs_np[2] = 32  # n_cand == 32 (full slot capacity + rich edge cases!)
    lcs_np[27] = 0  # tile-0 boundary game with n_cand == 0
    lcs_np[28] = 32  # tile-1 first game with n_cand == 32
    lcs_np[34] = 1  # last valid game before padded games 35..55
    desc_j, gid_j, offs_j, lcs_j, desc_bk = _make_rich_edit_batch(
        rng, B, lcs_np, seed_edge_cases=True
    )

    # Verify gather_desc_bk matches desc_bk on every valid slot
    g_bk = gather_desc_bk(desc_j, offs_j, lcs_j)
    slot_k = jnp.arange(32, dtype=jnp.int32)[None, :]
    valid_bk = slot_k < lcs_j[:, None]
    assert bool(jnp.all(jnp.where(valid_bk[..., None], g_bk == desc_bk, True)))

    cases = [
        ("actor", False, False, False, None),
        ("privq_q4_only", True, True, False, None),
        (
            "privq_q4_regret",
            True,
            True,
            True,
            jnp.array([90.0, 50.0, -10.0, -130.0], dtype=jnp.float32) / 120.0,
        ),
        ("privq_scalar_override", True, False, False, None),
    ]
    for name, is_priv, ret_q4, emit_reg, u4 in cases:
        cfg, sc_p, sc_keys = _make_scorer_params(is_priv=is_priv, seed=21 if is_priv else 11)
        # Active keys that contribute to this branch
        active_keys = list(sc_keys)
        if is_priv and ret_q4 and (not emit_reg):
            active_keys = [k for k in active_keys if k not in ("scorer.w_out", "scorer.b_out")]
        if is_priv and (not ret_q4):
            active_keys = [
                k for k in active_keys if k not in ("scorer.w_q_rank4", "scorer.b_q_rank4")
            ]

        # 1. Exact FP32 Fwd & Bwd (< 1e-5 abs & rel!)
        r32 = _ref_all_k_pure_fp32(
            sc_p,
            cfg,
            enc_f32,
            desc_bk,
            lcs_j,
            u4=u4,
            emit_regret_head=emit_reg,
            return_q_rank4=ret_q4,
        )
        v32 = edit_scorer_all_k_vmem(
            sc_p,
            cfg,
            enc_f32,
            desc_bk=desc_bk,
            legal_counts=lcs_j,
            return_dense_bk=True,
            u4=u4,
            emit_regret_head=emit_reg,
            return_q_rank4=ret_q4,
            fp32_matmul=True,
            interpret=True,
        )
        f32_abs = max(_max_abs(a, b) for a, b in zip(r32, v32) if a is not None)
        assert f32_abs < 1e-5, f"{name} FP32 fwd max_abs={f32_abs}"
        # n_cand == 0 rows must be exact 0.0
        assert (
            float(jnp.max(jnp.abs(v32[0][0]))) == 0.0 and float(jnp.max(jnp.abs(v32[0][27]))) == 0.0
        )

        gr32 = jax.grad(
            lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg, _ret_q4=ret_q4: _weighted_loss(
                *_ref_all_k_pure_fp32(
                    p,
                    _cfg,
                    e,
                    desc_bk,
                    lcs_j,
                    u4=_u4,
                    emit_regret_head=_emit_reg,
                    return_q_rank4=_ret_q4,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gv32 = jax.grad(
            lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg, _ret_q4=ret_q4: _weighted_loss(
                *edit_scorer_all_k_vmem(
                    p,
                    _cfg,
                    e,
                    desc_bk=desc_bk,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    u4=_u4,
                    emit_regret_head=_emit_reg,
                    return_q_rank4=_ret_q4,
                    fp32_matmul=True,
                    interpret=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gp32_abs = max(_max_abs(gr32[0][k], gv32[0][k]) for k in active_keys)
        gp32_rel = max(_rel(gr32[0][k], gv32[0][k]) for k in active_keys)
        ge32_abs = _max_abs(gr32[1], gv32[1])
        ge32_rel = _rel(gr32[1], gv32[1])
        assert gp32_abs < 1e-5 and gp32_rel < 1e-5, (
            f"{name} FP32 param grad abs={gp32_abs}, rel={gp32_rel}"
        )
        assert ge32_abs < 1e-5 and ge32_rel < 1e-5, (
            f"{name} FP32 d_enc abs={ge32_abs}, rel={ge32_rel}"
        )
        assert (
            float(jnp.max(jnp.abs(gv32[1][0]))) == 0.0
            and float(jnp.max(jnp.abs(gv32[1][27]))) == 0.0
        )

        # 2. Production BF16 Fwd & Bwd vs model.edit_scorer_forward (skip scalar override since model.py uses cfg)
        if name != "privq_scalar_override":
            for ret_bk, use_direct_bk in ((True, True), (True, False), (False, True)):
                rbf = edit_scorer_forward(
                    sc_p,
                    cfg,
                    enc_bf16,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=ret_bk,
                    u4=u4,
                    emit_regret_head=emit_reg,
                )
                if use_direct_bk:
                    vbf = edit_scorer_all_k_vmem(
                        sc_p,
                        cfg,
                        enc_bf16,
                        desc_j if not ret_bk else None,
                        gid_j if not ret_bk else None,
                        desc_bk=desc_bk,
                        cand_offsets=offs_j if not ret_bk else None,
                        legal_counts=lcs_j,
                        return_dense_bk=ret_bk,
                        u4=u4,
                        emit_regret_head=emit_reg,
                        interpret=True,
                    )
                else:
                    vbf = edit_scorer_all_k_vmem(
                        sc_p,
                        cfg,
                        enc_bf16,
                        desc_j,
                        gid_j,
                        cand_offsets=offs_j,
                        legal_counts=lcs_j,
                        return_dense_bk=ret_bk,
                        u4=u4,
                        emit_regret_head=emit_reg,
                        interpret=True,
                    )
                fbf_abs = max(_max_abs(a, b) for a, b in zip(rbf, vbf) if a is not None)
                assert fbf_abs < 2e-5, (
                    f"{name} BF16 ret_bk={ret_bk} direct={use_direct_bk} fwd_abs={fbf_abs}"
                )

            # Check legal_mask alternative kwarg matches legal_counts bit-for-bit
            vbf_mask = edit_scorer_all_k_vmem(
                sc_p,
                cfg,
                enc_bf16,
                desc_bk=desc_bk,
                legal_mask=valid_bk,
                return_dense_bk=True,
                u4=u4,
                emit_regret_head=emit_reg,
                interpret=True,
            )
            vbf_lc = edit_scorer_all_k_vmem(
                sc_p,
                cfg,
                enc_bf16,
                desc_bk=desc_bk,
                legal_counts=lcs_j,
                return_dense_bk=True,
                u4=u4,
                emit_regret_head=emit_reg,
                interpret=True,
            )
            assert _max_abs(vbf_mask[0], vbf_lc[0]) == 0.0

            grbf = jax.grad(
                lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg: _weighted_loss(
                    *edit_scorer_forward(
                        p,
                        _cfg,
                        e,
                        desc_j,
                        gid_j,
                        cand_offsets=offs_j,
                        legal_counts=lcs_j,
                        return_dense_bk=True,
                        u4=_u4,
                        emit_regret_head=_emit_reg,
                    )
                ),
                argnums=(0, 1),
            )(sc_p, enc_bf16)
            gvbf = jax.grad(
                lambda p, e, _cfg=cfg, _u4=u4, _emit_reg=emit_reg: _weighted_loss(
                    *edit_scorer_all_k_vmem(
                        p,
                        _cfg,
                        e,
                        desc_bk=desc_bk,
                        legal_counts=lcs_j,
                        return_dense_bk=True,
                        u4=_u4,
                        emit_regret_head=_emit_reg,
                        interpret=True,
                    )
                ),
                argnums=(0, 1),
            )(sc_p, enc_bf16)
            gpbf_abs = max(_max_abs(grbf[0][k], gvbf[0][k]) for k in active_keys)
            gpbf_rel = max(_rel(grbf[0][k], gvbf[0][k]) for k in active_keys)
            gebf_abs = _max_abs(grbf[1], gvbf[1])
            gebf_rel = _rel(grbf[1], gvbf[1])
            assert gpbf_abs < 1e-3 and gpbf_rel < 2e-2, (
                f"{name} BF16 gp abs={gpbf_abs}, rel={gpbf_rel}"
            )
            assert gebf_abs < 1e-3 and gebf_rel < 2e-2, (
                f"{name} BF16 ge abs={gebf_abs}, rel={gebf_rel}"
            )
            print(
                f"[PASS] all_k_vmem {name:16s} | FP32 fwd={f32_abs:.2e} gp={gp32_rel:.2e} ge={ge32_rel:.2e} | "
                f"BF16 fwd={fbf_abs:.2e} gp_abs={gpbf_abs:.2e} gp_rel={gpbf_rel:.2e} ge_rel={gebf_rel:.2e}"
            )
        else:
            print(
                f"[PASS] all_k_vmem {name:16s} | FP32 fwd={f32_abs:.2e} gp={gp32_rel:.2e} ge={ge32_rel:.2e}"
            )


# Test 2: Production Batch Sizes (B = 192, 444, 512, 2048) Fwd & Bwd


def test_edit_scorer_all_k_vmem_production_batch_sizes() -> None:
    rng = np.random.default_rng(202)
    cfg, sc_p, sc_keys = _make_scorer_params(is_priv=False, seed=31)

    for B in (192, 444, 512, 2048):
        enc = jnp.asarray(
            rng.normal(0.0, 0.45, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
        )
        lcs_np = rng.integers(0, 33, size=(B,), dtype=np.int32)
        lcs_np[0] = 0
        lcs_np[1] = 1
        lcs_np[2] = 32
        lcs_np[-1] = 17
        desc_j, gid_j, offs_j, lcs_j, desc_bk = _make_rich_edit_batch(
            rng, B, lcs_np, seed_edge_cases=True
        )

        r_out = edit_scorer_forward(
            sc_p,
            cfg,
            enc,
            desc_j,
            gid_j,
            cand_offsets=offs_j,
            legal_counts=lcs_j,
            return_dense_bk=True,
        )
        v_out = edit_scorer_all_k_vmem(
            sc_p,
            cfg,
            enc,
            desc_bk=desc_bk,
            legal_counts=lcs_j,
            return_dense_bk=True,
            interpret=True,
        )
        f_abs = _max_abs(r_out[0], v_out[0])
        f_rel = _rel(r_out[0], v_out[0])
        assert f_abs < 2e-5 and f_rel < 1e-5, f"B={B} fwd mismatch: abs={f_abs}, rel={f_rel}"
        assert float(jnp.max(jnp.abs(v_out[0][0]))) == 0.0

        gr = jax.grad(
            lambda p, e, _desc=desc_j, _gid=gid_j, _offs=offs_j, _lcs=lcs_j: _weighted_loss(
                *edit_scorer_forward(
                    p,
                    cfg,
                    e,
                    _desc,
                    _gid,
                    cand_offsets=_offs,
                    legal_counts=_lcs,
                    return_dense_bk=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc)
        gv = jax.grad(
            lambda p, e, _desc_bk=desc_bk, _lcs=lcs_j: _weighted_loss(
                *edit_scorer_all_k_vmem(
                    p,
                    cfg,
                    e,
                    desc_bk=_desc_bk,
                    legal_counts=_lcs,
                    return_dense_bk=True,
                    interpret=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc)
        gp_abs = max(_max_abs(gr[0][k], gv[0][k]) for k in sc_keys)
        gp_rel = max(_rel(gr[0][k], gv[0][k]) for k in sc_keys)
        ge_abs = _max_abs(gr[1], gv[1])
        ge_rel = _rel(gr[1], gv[1])
        assert gp_abs < 1e-3 and gp_rel < 2e-2, f"B={B} gp abs={gp_abs}, rel={gp_rel}"
        assert ge_abs < 1e-3 and ge_rel < 2e-2, f"B={B} ge abs={ge_abs}, rel={ge_rel}"
        assert float(jnp.max(jnp.abs(_f32(gv[1][0])))) == 0.0
        print(
            f"[PASS] all_k_vmem B={B:4d} (detect_races=True) | "
            f"fwd_abs={f_abs:.2e} gp_abs={gp_abs:.2e} gp_rel={gp_rel:.2e} ge_abs={ge_abs:.2e} ge_rel={ge_rel:.2e}"
        )


# Test 3: edit_scorer_chosen_vmem Exact FP32, BF16, Edge Cases & Batch Sizes


def test_edit_scorer_chosen_vmem_fp32_bf16_and_batch_sizes() -> None:
    rng = np.random.default_rng(303)

    # Part A: Exact FP32 + BF16 across both Actor & PrivQ with B=120 (> 112 -> 2 tiles + both seat halves!)
    B_ex = 120
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.45, (B_ex, 39, 384)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    lcs_one = np.full((B_ex,), 8, dtype=np.int32)
    _, _, _, _, desc_bk = _make_rich_edit_batch(rng, B_ex, lcs_one, seed_edge_cases=True)
    # Mix all 8 edge-case rows across games 0..7 AND games 60..67 (second seat half h=1!) AND 112..119 (tile 1!)
    ch_np = np.asarray(desc_bk[:, 0, :]).copy()
    for base in (0, 60, 112):
        for k in range(8):
            ch_np[base + k] = np.asarray(desc_bk[0, k, :])
    ch_desc = jnp.asarray(ch_np)

    for is_priv, emit_reg in ((False, False), (True, False), (True, True)):
        cfg, sc_p, sc_keys = _make_scorer_params(is_priv=is_priv, seed=47 if is_priv else 27)
        active_keys = list(sc_keys)
        if is_priv and (not emit_reg):
            active_keys = [k for k in active_keys if k not in ("scorer.w_out", "scorer.b_out")]

        r32 = _ref_chosen_pure_fp32(sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg)
        v32 = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_f32, ch_desc, emit_regret_head=emit_reg, fp32_matmul=True, interpret=True
        )
        f32_abs = max(_max_abs(a, b) for a, b in zip(r32, v32) if a is not None)
        assert f32_abs < 1e-5, f"chosen FP32 priv={is_priv} reg={emit_reg} fwd={f32_abs}"

        gr32 = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *_ref_chosen_pure_fp32(p, _cfg, e, ch_desc, emit_regret_head=_emit_reg)
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gv32 = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(
                    p,
                    _cfg,
                    e,
                    ch_desc,
                    emit_regret_head=_emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        gp32_rel = max(_rel(gr32[0][k], gv32[0][k]) for k in active_keys)
        ge32_rel = _rel(gr32[1], gv32[1])
        assert gp32_rel < 1e-5 and ge32_rel < 1e-5, (
            f"chosen FP32 grad rel gp={gp32_rel}, ge={ge32_rel}"
        )

        rbf = edit_scorer_chosen_forward(sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg)
        vbf = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg, interpret=True
        )
        vbf_3d = edit_scorer_chosen_vmem(
            sc_p, cfg, enc_bf16, ch_desc[:, None, :], emit_regret_head=emit_reg, interpret=True
        )
        fbf_abs = max(_max_abs(a, b) for a, b in zip(rbf, vbf) if a is not None)
        assert fbf_abs < 2e-5, f"chosen BF16 priv={is_priv} reg={emit_reg} fwd={fbf_abs}"
        assert vbf_3d[0].shape == (B_ex, 1) and _max_abs(vbf[0], vbf_3d[0][:, 0]) == 0.0

        grbf = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *edit_scorer_chosen_forward(p, _cfg, e, ch_desc, emit_regret_head=_emit_reg)
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gvbf = jax.grad(
            lambda p, e, _cfg=cfg, _emit_reg=emit_reg: _weighted_loss(
                *edit_scorer_chosen_vmem(
                    p, _cfg, e, ch_desc, emit_regret_head=_emit_reg, interpret=True
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)
        gpbf_abs = max(_max_abs(grbf[0][k], gvbf[0][k]) for k in active_keys)
        gpbf_rel = max(_rel(grbf[0][k], gvbf[0][k]) for k in active_keys)
        gebf_rel = _rel(grbf[1], gvbf[1])
        assert gpbf_abs < 1e-3 and gpbf_rel < 2e-2 and gebf_rel < 2e-2
        print(
            f"[PASS] chosen_vmem priv={is_priv!s:5s} reg={emit_reg!s:5s} B={B_ex} | "
            f"FP32 fwd={f32_abs:.2e} gp={gp32_rel:.2e} ge={ge32_rel:.2e} | "
            f"BF16 fwd={fbf_abs:.2e} gp_rel={gpbf_rel:.2e} ge_rel={gebf_rel:.2e}"
        )

    # Part B: Production batch sizes B = 192, 444, 512, 2048 (PrivQCritic!)
    cfg_q, sc_pq, sc_keys_q = _make_scorer_params(is_priv=True, seed=53)
    for B in (192, 444, 512, 2048):
        enc = jnp.asarray(
            rng.normal(0.0, 0.45, (B, 39, 384)).astype(np.float32), dtype=jnp.bfloat16
        )
        lcs1 = np.ones((B,), dtype=np.int32)
        _, _, _, _, dbk = _make_rich_edit_batch(rng, B, lcs1, seed_edge_cases=False)
        ch_d = dbk[:, 0, :]

        r_c = edit_scorer_chosen_forward(sc_pq, cfg_q, enc, ch_d, emit_regret_head=True)
        v_c = edit_scorer_chosen_vmem(
            sc_pq, cfg_q, enc, ch_d, emit_regret_head=True, interpret=True
        )
        f_abs = max(_max_abs(a, b) for a, b in zip(r_c, v_c) if a is not None)
        assert f_abs < 2e-5, f"chosen B={B} fwd_abs={f_abs}"

        gr_c = jax.grad(
            lambda p, e, _ch_d=ch_d: _weighted_loss(
                *edit_scorer_chosen_forward(p, cfg_q, e, _ch_d, emit_regret_head=True)
            ),
            argnums=(0, 1),
        )(sc_pq, enc)
        gv_c = jax.grad(
            lambda p, e, _ch_d=ch_d: _weighted_loss(
                *edit_scorer_chosen_vmem(p, cfg_q, e, _ch_d, emit_regret_head=True, interpret=True)
            ),
            argnums=(0, 1),
        )(sc_pq, enc)
        gp_rel = max(_rel(gr_c[0][k], gv_c[0][k]) for k in sc_keys_q)
        ge_rel = _rel(gr_c[1], gv_c[1])
        assert gp_rel < 2e-2 and ge_rel < 2e-2, f"chosen B={B} gp_rel={gp_rel}, ge_rel={ge_rel}"
        print(
            f"[PASS] chosen_vmem B={B:4d} (detect_races=True) | fwd_abs={f_abs:.2e} gp_rel={gp_rel:.2e} ge_rel={ge_rel:.2e}"
        )
