from __future__ import annotations

try:
    from _wave85_edit_scorer_common import (
        _bf16,
        _choose_sb_per_tile_all_k,
        _f32,
        _make_rich_edit_batch,
        _make_scorer_params,
        _max_abs,
        _rel,
        edit_scorer_all_k_vmem,
        edit_scorer_forward,
        jax,
        jnp,
        np,
    )
    from _wave85_edit_scorer_pure_fp32_refs_and_mosaic import (
        _ref_all_k_pure_fp32,
        _weighted_loss,
    )
except ModuleNotFoundError:
    from tests._wave85_edit_scorer_common import (
        _bf16,
        _choose_sb_per_tile_all_k,
        _f32,
        _make_rich_edit_batch,
        _make_scorer_params,
        _max_abs,
        _rel,
        edit_scorer_all_k_vmem,
        edit_scorer_forward,
        jax,
        jnp,
        np,
    )
    from tests._wave85_edit_scorer_pure_fp32_refs_and_mosaic import (
        _ref_all_k_pure_fp32,
        _weighted_loss,
    )

# Test 1: Adaptive Tile Size Selection (`bg=28` vs `bg=56`)


def test_adaptive_tile_size_selection() -> None:
    for B_small in (3, 28, 56, 70, 180, 192, 255):
        assert _choose_sb_per_tile_all_k(B_small) == 4, f"Expected bg=28 (n_sb=4) for B={B_small}"
    for B_large in (256, 432, 444, 512, 1536, 2048):
        assert _choose_sb_per_tile_all_k(B_large) == 8, f"Expected bg=56 (n_sb=8) for B={B_large}"
    # Verify exact tile counts at key Hydra batch sizes
    assert (180 + 28 - 1) // 28 == 7
    assert (432 + 56 - 1) // 56 == 8
    assert (1536 + 56 - 1) // 56 == 28
    assert (2048 + 56 - 1) // 56 == 37
    print(
        "[PASS] Adaptive tile selection: B<256 -> bg=28 (180: 7 tiles); B>=256 -> bg=56 (2048: 37 tiles)"
    )


# Test 2: All-K Fwd + Full Bwd Parity (`B=3, 28, 56, 70`, `bg=28` & `bg=56`,
#         `use_q_rank4=True/False`, `fp32_matmul=True/False`, `desc_bk` & `desc_i8`)


def test_all_k_vmem_wave85_full_parity() -> None:
    rng = np.random.default_rng(8501)

    # Matrix of (B, sb_per_tile) exercising both bg=28 (n_sb=4) and bg=56 (n_sb=8) across exact
    # boundaries, non-multiples, multi-tile bg=56 (B=70 -> 2 tiles of 56 = 112!), and tiny B=3!
    shapes_and_sbs = [
        (3, 4),  # single partial bg=28 tile
        (3, 8),  # single partial bg=56 tile
        (28, 4),  # exact 1x bg=28 tile
        (28, 8),  # half bg=56 tile (s=0..3 active, s=4..7 padded!)
        (56, 4),  # exact 2x bg=28 tiles
        (56, 8),  # exact 1x bg=56 tile (exercises BOTH meta_buf[0:8] and meta_buf[8:16]!)
        (70, 4),  # 3x bg=28 tiles (non-multiple)
        (70, 8),  # 2x bg=56 tiles (tile 0 full 56 games + tile 1 partial 14 games + 42 padded!)
    ]
    cfg_a, sc_a, keys_a = _make_scorer_params(is_priv=False, seed=851)
    cfg_q, sc_q, keys_q = _make_scorer_params(is_priv=True, seed=852)

    for B, n_sb in shapes_and_sbs:
        enc_f32 = jnp.asarray(rng.normal(0.0, 0.42, (B, 39, 384)).astype(np.float32))
        enc_bf16 = _bf16(enc_f32)
        lcs_np = rng.integers(0, 33, size=(B,), dtype=np.int32)
        lcs_np[0] = 0
        if B >= 2:
            lcs_np[1] = 1
        if B >= 3:
            lcs_np[2] = 32
        if B >= 30:
            lcs_np[28] = 32  # exercises upper meta_buf[8:16] (s >= 4) in bg=56!
            lcs_np[29] = 0
        if B >= 57:
            lcs_np[56] = 32  # tile-1 game 0 in bg=56!
        desc_j, gid_j, offs_j, lcs_j, desc_bk = _make_rich_edit_batch(rng, B, lcs_np)

        # Case A: use_q_rank4=False (Actor), BF16 + FP32, BOTH desc_bk AND compact desc_i8 fallback!
        for fp32_mm in (False, True):
            enc_in = enc_f32 if fp32_mm else enc_bf16
            if fp32_mm:
                ref_out = _ref_all_k_pure_fp32(
                    sc_a, cfg_a, enc_in, desc_bk, lcs_j, return_q_rank4=False
                )
                gr_ref = jax.grad(
                    lambda p, e, _dbk=desc_bk, _lcs=lcs_j: _weighted_loss(
                        *_ref_all_k_pure_fp32(p, cfg_a, e, _dbk, _lcs, return_q_rank4=False)
                    ),
                    argnums=(0, 1),
                )(sc_a, enc_in)
            else:
                ref_out = edit_scorer_forward(
                    sc_a,
                    cfg_a,
                    enc_in,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                )
                gr_ref = jax.grad(
                    lambda p, e, _dj=desc_j, _gj=gid_j, _oj=offs_j, _lcs=lcs_j: _weighted_loss(
                        *edit_scorer_forward(
                            p,
                            cfg_a,
                            e,
                            _dj,
                            _gj,
                            cand_offsets=_oj,
                            legal_counts=_lcs,
                            return_dense_bk=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_a, enc_in)

            # Direct desc_bk path
            v_bk = edit_scorer_all_k_vmem(
                sc_a,
                cfg_a,
                enc_in,
                desc_bk=desc_bk,
                legal_counts=lcs_j,
                return_dense_bk=True,
                return_q_rank4=False,
                fp32_matmul=fp32_mm,
                interpret=True,
                sb_per_tile=n_sb,
            )
            # Compact desc_i8 fallback path (gather_desc_bk)
            v_i8 = edit_scorer_all_k_vmem(
                sc_a,
                cfg_a,
                enc_in,
                desc_j,
                gid_j,
                cand_offsets=offs_j,
                legal_counts=lcs_j,
                return_dense_bk=True,
                return_q_rank4=False,
                fp32_matmul=fp32_mm,
                interpret=True,
                sb_per_tile=n_sb,
            )
            assert _max_abs(v_bk[0], v_i8[0]) == 0.0, (
                f"B={B} sb={n_sb}: desc_bk != desc_i8 fallback!"
            )
            f_abs = _max_abs(ref_out[0], v_bk[0])
            tol_f = 1e-5 if fp32_mm else 2e-5
            assert f_abs < tol_f, f"Actor B={B} sb={n_sb} fp32={fp32_mm} fwd_abs={f_abs}"
            assert float(jnp.max(jnp.abs(v_bk[0][0]))) == 0.0

            gv = jax.grad(
                lambda p, e, _dbk=desc_bk, _lcs=lcs_j, _fp=fp32_mm, _sb=n_sb: _weighted_loss(
                    *edit_scorer_all_k_vmem(
                        p,
                        cfg_a,
                        e,
                        desc_bk=_dbk,
                        legal_counts=_lcs,
                        return_dense_bk=True,
                        return_q_rank4=False,
                        fp32_matmul=_fp,
                        interpret=True,
                        sb_per_tile=_sb,
                    )
                ),
                argnums=(0, 1),
            )(sc_a, enc_in)
            gp_abs = max(_max_abs(gr_ref[0][k], gv[0][k]) for k in keys_a)
            gp_rel = max(_rel(gr_ref[0][k], gv[0][k]) for k in keys_a)
            ge_abs = _max_abs(gr_ref[1], gv[1])
            ge_rel = _rel(gr_ref[1], gv[1])
            if fp32_mm:
                assert gp_abs < 1e-5 and gp_rel < 1e-5, (
                    f"Actor FP32 B={B} sb={n_sb} gp abs={gp_abs} rel={gp_rel}"
                )
                assert ge_abs < 1e-5 and ge_rel < 1e-5, (
                    f"Actor FP32 B={B} sb={n_sb} ge abs={ge_abs} rel={ge_rel}"
                )
            else:
                assert gp_abs < 1e-3 and gp_rel < 2e-2, (
                    f"Actor BF16 B={B} sb={n_sb} gp abs={gp_abs} rel={gp_rel}"
                )
                assert ge_abs < 1e-3 and ge_rel < 2e-2, (
                    f"Actor BF16 B={B} sb={n_sb} ge abs={ge_abs} rel={ge_rel}"
                )
            assert float(jnp.max(jnp.abs(_f32(gv[1][0])))) == 0.0

        # Case B: use_q_rank4=True (PrivQ + Regret head, exercises ALL 5 head rows + every scorer param!)
        for fp32_mm in (False, True):
            enc_in = enc_f32 if fp32_mm else enc_bf16
            if fp32_mm:
                ref_q = _ref_all_k_pure_fp32(
                    sc_q, cfg_q, enc_in, desc_bk, lcs_j, emit_regret_head=True, return_q_rank4=True
                )
                gr_q = jax.grad(
                    lambda p, e, _dbk=desc_bk, _lcs=lcs_j: _weighted_loss(
                        *_ref_all_k_pure_fp32(
                            p, cfg_q, e, _dbk, _lcs, emit_regret_head=True, return_q_rank4=True
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)
            else:
                ref_q = edit_scorer_forward(
                    sc_q,
                    cfg_q,
                    enc_in,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    emit_regret_head=True,
                )
                gr_q = jax.grad(
                    lambda p, e, _dj=desc_j, _gj=gid_j, _oj=offs_j, _lcs=lcs_j: _weighted_loss(
                        *edit_scorer_forward(
                            p,
                            cfg_q,
                            e,
                            _dj,
                            _gj,
                            cand_offsets=_oj,
                            legal_counts=_lcs,
                            return_dense_bk=True,
                            emit_regret_head=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)

            # Use compact desc_i8 fallback on odd B/sb combinations to cover Bwd through gather_desc_bk too!
            if (B + n_sb) % 2 == 0:
                vq = edit_scorer_all_k_vmem(
                    sc_q,
                    cfg_q,
                    enc_in,
                    desc_bk=desc_bk,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    emit_regret_head=True,
                    return_q_rank4=True,
                    fp32_matmul=fp32_mm,
                    interpret=True,
                    sb_per_tile=n_sb,
                )
                gv_q = jax.grad(
                    lambda p, e, _dbk=desc_bk, _lcs=lcs_j, _fp=fp32_mm, _sb=n_sb: _weighted_loss(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg_q,
                            e,
                            desc_bk=_dbk,
                            legal_counts=_lcs,
                            return_dense_bk=True,
                            emit_regret_head=True,
                            return_q_rank4=True,
                            fp32_matmul=_fp,
                            interpret=True,
                            sb_per_tile=_sb,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)
            else:
                vq = edit_scorer_all_k_vmem(
                    sc_q,
                    cfg_q,
                    enc_in,
                    desc_j,
                    gid_j,
                    cand_offsets=offs_j,
                    legal_counts=lcs_j,
                    return_dense_bk=True,
                    emit_regret_head=True,
                    return_q_rank4=True,
                    fp32_matmul=fp32_mm,
                    interpret=True,
                    sb_per_tile=n_sb,
                )
                gv_q = jax.grad(
                    lambda p, e, _dj=desc_j, _gj=gid_j, _oj=offs_j, _lcs=lcs_j, _fp=fp32_mm, _sb=n_sb: (
                        _weighted_loss(
                            *edit_scorer_all_k_vmem(
                                p,
                                cfg_q,
                                e,
                                _dj,
                                _gj,
                                cand_offsets=_oj,
                                legal_counts=_lcs,
                                return_dense_bk=True,
                                emit_regret_head=True,
                                return_q_rank4=True,
                                fp32_matmul=_fp,
                                interpret=True,
                                sb_per_tile=_sb,
                            )
                        )
                    ),
                    argnums=(0, 1),
                )(sc_q, enc_in)

            fq_abs = max(_max_abs(a, b) for a, b in zip(ref_q, vq) if a is not None)
            gpq_abs = max(_max_abs(gr_q[0][k], gv_q[0][k]) for k in keys_q)
            gpq_rel = max(_rel(gr_q[0][k], gv_q[0][k]) for k in keys_q)
            geq_rel = _rel(gr_q[1], gv_q[1])
            if fp32_mm:
                assert fq_abs < 1e-5 and gpq_abs < 1e-5 and gpq_rel < 1e-5 and geq_rel < 1e-5
            else:
                assert fq_abs < 2e-5 and gpq_abs < 1e-3 and gpq_rel < 2e-2 and geq_rel < 2e-2

        print(
            f"[PASS] all_k_vmem B={B:2d} bg={n_sb * 7:2d} | Actor+PrivQ+Regret | FP32 & BF16 | desc_bk & desc_i8 | "
            f"PrivQ_FP32 fwd={fq_abs:.2e} gp_rel={gpq_rel:.2e} ge_rel={geq_rel:.2e}"
        )
