from __future__ import annotations

try:
    from _s4_v73_kernels_common import (
        SEQ_LEN,
        _bf16,
        _f32,
        _make_tiny_cfg,
        _make_v73_edit_batch,
        _make_v73_scorer_params,
        _max_abs,
        _pack_enc_3g_sb,
        _rel,
        _unpack_enc_3g_sb,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        jax,
        jnp,
        lax,
        np,
    )
    from _s4_v73_kernels_refs import (
        _ref_edit_scorer_all_k_v73,
        _ref_edit_scorer_chosen_v73,
    )
except ModuleNotFoundError:
    from tests._s4_v73_kernels_common import (
        SEQ_LEN,
        _bf16,
        _f32,
        _make_tiny_cfg,
        _make_v73_edit_batch,
        _make_v73_scorer_params,
        _max_abs,
        _pack_enc_3g_sb,
        _rel,
        _unpack_enc_3g_sb,
        edit_scorer_all_k_vmem,
        edit_scorer_chosen_vmem,
        jax,
        jnp,
        lax,
        np,
    )
    from tests._s4_v73_kernels_refs import (
        _ref_edit_scorer_all_k_v73,
        _ref_edit_scorer_chosen_v73,
    )


def test_b1_edit_scorer_v73_all4_kernels_parity_and_zero_init() -> None:
    """Verify Fwd+Bwd parity under `interpret=True` (`detect_races=True`) for all 4 B1 kernels."""
    W, B = 128, 12
    rng = np.random.default_rng(7301)
    desc_bk, lcs, cf_f32 = _make_v73_edit_batch(rng, B)
    cf_bf16 = _bf16(cf_f32)
    cf_u16 = lax.bitcast_convert_type(cf_bf16, jnp.uint16)
    enc_f32 = jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, W)).astype(np.float32))
    enc_bf16 = _bf16(enc_f32)
    enc_sb_f32, _ = _pack_enc_3g_sb(enc_f32, align_sb=2)
    enc_sb_bf16, _ = _pack_enc_3g_sb(enc_bf16, align_sb=2)

    ch_idx = jnp.minimum(jnp.arange(B, dtype=jnp.int32) % 8, jnp.maximum(lcs - 1, 0))
    ch_desc = desc_bk[jnp.arange(B), ch_idx]
    ch_cf_f32 = cf_f32[jnp.arange(B), ch_idx]
    ch_cf_u16 = cf_u16[jnp.arange(B), ch_idx]

    w_l_bk = jnp.asarray(rng.normal(0.0, 1.0, (B, 32)).astype(np.float32))
    w_q4_bk = jnp.asarray(rng.normal(0.0, 1.0, (B, 32, 4)).astype(np.float32))
    w_r_bk = jnp.asarray(rng.normal(0.0, 1.0, (B, 32)).astype(np.float32))
    w_l_ch = w_l_bk[:, 0]
    w_q4_ch = w_q4_bk[:, 0, :]
    w_r_ch = w_r_bk[:, 0]

    def _loss_bk(l: jax.Array, q4: jax.Array | None, r: jax.Array | None) -> jax.Array:
        tot = jnp.sum(_f32(l) * w_l_bk)
        if q4 is not None:
            tot = tot + jnp.sum(_f32(q4) * w_q4_bk)
        if r is not None:
            tot = tot + jnp.sum(_f32(r) * w_r_bk)
        return tot

    def _loss_ch(l: jax.Array, q4: jax.Array | None, r: jax.Array | None) -> jax.Array:
        tot = jnp.sum(_f32(l) * w_l_ch)
        if q4 is not None:
            tot = tot + jnp.sum(_f32(q4) * w_q4_ch)
        if r is not None:
            tot = tot + jnp.sum(_f32(r) * w_r_ch)
        return tot

    def _run_b1_case(is_priv: bool, emit_reg: bool) -> None:
        cfg = _make_tiny_cfg(W, is_priv=is_priv)
        sc_p = _make_v73_scorer_params(W, is_priv=is_priv, seed=7310 + int(is_priv))
        active_keys = [
            k for k in sc_p if is_priv or (k not in ("scorer.w_q_rank4", "scorer.b_q_rank4"))
        ]

        # 1. FP32 exact parity (all_k_sb & all_k_7g)
        ref_ak_32 = _ref_edit_scorer_all_k_v73(
            sc_p, cfg, enc_f32, desc_bk, lcs, cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
        )
        g_ref_ak_32 = jax.grad(
            lambda p, e: _loss_bk(
                *_ref_edit_scorer_all_k_v73(
                    p, cfg, e, desc_bk, lcs, cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)

        for mode, use_sb in (("all_k_sb", True), ("all_k_7g", False)):
            if use_sb:
                out_32 = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_f32,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                    enc_sb=enc_sb_f32,
                    orig_B=B,
                )
                g_32 = jax.grad(
                    lambda p, es: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_f32,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_f32)
                d_enc_32 = _unpack_enc_3g_sb(g_32[1], B)
            else:
                out_32 = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    enc_f32,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_f32,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                )
                g_32 = jax.grad(
                    lambda p, e: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            e,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_f32,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_f32)
                d_enc_32 = g_32[1]

            f_abs = max(_max_abs(a, b) for a, b in zip(ref_ak_32, out_32) if a is not None)
            gp_rel = max(_rel(g_ref_ak_32[0][k], g_32[0][k]) for k in active_keys)
            ge_rel = _rel(g_ref_ak_32[1], d_enc_32)
            assert f_abs < 1e-4, f"{mode} FP32 fwd max_abs={f_abs}"
            assert gp_rel < 1e-4 and ge_rel < 1e-4, f"{mode} FP32 bwd gp={gp_rel} ge={ge_rel}"
            # Verify all 3 new v7.3 params receive non-zero gradients
            for nk in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat"):
                assert float(jnp.linalg.norm(g_32[0][nk])) > 1e-5, f"{mode} zero grad on {nk}"

        # 2. BF16 parity (all_k_sb & all_k_7g, passing uint16 cand_feat!)
        ref_ak_bf = _ref_edit_scorer_all_k_v73(
            sc_p, cfg, enc_bf16, desc_bk, lcs, cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
        )
        g_ref_ak_bf = jax.grad(
            lambda p, e: _loss_bk(
                *_ref_edit_scorer_all_k_v73(
                    p, cfg, e, desc_bk, lcs, cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)

        for mode, use_sb in (("all_k_sb", True), ("all_k_7g", False)):
            if use_sb:
                out_bf = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_u16,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    interpret=True,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
                g_bf = jax.grad(
                    lambda p, es: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_u16,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_bf16)
                d_enc_bf = _unpack_enc_3g_sb(g_bf[1], B)
            else:
                out_bf = edit_scorer_all_k_vmem(
                    sc_p,
                    cfg,
                    enc_bf16,
                    desc_bk=desc_bk,
                    cand_feat_bf16=cf_u16,
                    legal_counts=lcs,
                    return_dense_bk=True,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )
                g_bf = jax.grad(
                    lambda p, e: _loss_bk(
                        *edit_scorer_all_k_vmem(
                            p,
                            cfg,
                            e,
                            desc_bk=desc_bk,
                            cand_feat_bf16=cf_u16,
                            legal_counts=lcs,
                            return_dense_bk=True,
                            emit_regret_head=emit_reg,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_bf16)
                d_enc_bf = g_bf[1]

            f_rel = max(_rel(a, b) for a, b in zip(ref_ak_bf, out_bf) if a is not None)
            gp_rel = max(_rel(g_ref_ak_bf[0][k], g_bf[0][k]) for k in active_keys)
            ge_rel = _rel(g_ref_ak_bf[1], d_enc_bf)
            assert f_rel < 1.5e-2 and gp_rel < 1.5e-2 and ge_rel < 1.5e-2, (
                f"{mode} BF16 priv={is_priv} f_rel={f_rel} gp={gp_rel} ge={ge_rel}"
            )

        # 3. Chosen-Action FP32 & BF16 parity (chosen_sb & chosen_7g)
        ref_ch_32 = _ref_edit_scorer_chosen_v73(
            sc_p, cfg, enc_f32, ch_desc, ch_cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
        )
        g_ref_ch_32 = jax.grad(
            lambda p, e: _loss_ch(
                *_ref_edit_scorer_chosen_v73(
                    p, cfg, e, ch_desc, ch_cf_f32, fp32_matmul=True, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_f32)
        ref_ch_bf = _ref_edit_scorer_chosen_v73(
            sc_p, cfg, enc_bf16, ch_desc, ch_cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
        )
        g_ref_ch_bf = jax.grad(
            lambda p, e: _loss_ch(
                *_ref_edit_scorer_chosen_v73(
                    p, cfg, e, ch_desc, ch_cf_u16, fp32_matmul=False, emit_regret_head=emit_reg
                )
            ),
            argnums=(0, 1),
        )(sc_p, enc_bf16)

        for mode, use_sb in (("chosen_sb", True), ("chosen_7g", False)):
            if use_sb:
                out_c32 = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    chosen_desc_i8=ch_desc,
                    chosen_cand_feat_bf16=ch_cf_f32,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                    enc_sb=enc_sb_f32,
                    orig_B=B,
                )
                g_c32 = jax.grad(
                    lambda p, es: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            chosen_desc_i8=ch_desc,
                            chosen_cand_feat_bf16=ch_cf_f32,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_f32)
                d_enc_c32 = _unpack_enc_3g_sb(g_c32[1], B)

                out_cbf = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    chosen_desc_i8=ch_desc,
                    chosen_cand_feat_bf16=ch_cf_u16,
                    emit_regret_head=emit_reg,
                    interpret=True,
                    enc_sb=enc_sb_bf16,
                    orig_B=B,
                )
                g_cbf = jax.grad(
                    lambda p, es: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            chosen_desc_i8=ch_desc,
                            chosen_cand_feat_bf16=ch_cf_u16,
                            emit_regret_head=emit_reg,
                            interpret=True,
                            enc_sb=es,
                            orig_B=B,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_sb_bf16)
                d_enc_cbf = _unpack_enc_3g_sb(g_cbf[1], B)
            else:
                out_c32 = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    enc_f32,
                    ch_desc,
                    chosen_cand_feat_bf16=ch_cf_f32,
                    emit_regret_head=emit_reg,
                    fp32_matmul=True,
                    interpret=True,
                )
                g_c32 = jax.grad(
                    lambda p, e: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            e,
                            ch_desc,
                            chosen_cand_feat_bf16=ch_cf_f32,
                            emit_regret_head=emit_reg,
                            fp32_matmul=True,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_f32)
                d_enc_c32 = g_c32[1]

                out_cbf = edit_scorer_chosen_vmem(
                    sc_p,
                    cfg,
                    enc_bf16,
                    ch_desc,
                    chosen_cand_feat_bf16=ch_cf_u16,
                    emit_regret_head=emit_reg,
                    interpret=True,
                )
                g_cbf = jax.grad(
                    lambda p, e: _loss_ch(
                        *edit_scorer_chosen_vmem(
                            p,
                            cfg,
                            e,
                            ch_desc,
                            chosen_cand_feat_bf16=ch_cf_u16,
                            emit_regret_head=emit_reg,
                            interpret=True,
                        )
                    ),
                    argnums=(0, 1),
                )(sc_p, enc_bf16)
                d_enc_cbf = g_cbf[1]

            assert (
                max(_max_abs(a, b) for a, b in zip(ref_ch_32, out_c32) if a is not None) < 1e-4
            ), f"{mode} FP32 fwd mismatch"
            assert max(_rel(g_ref_ch_32[0][k], g_c32[0][k]) for k in active_keys) < 1e-4, (
                f"{mode} FP32 param grad mismatch"
            )
            assert _rel(g_ref_ch_32[1], d_enc_c32) < 1e-4, f"{mode} FP32 d_enc mismatch"
            assert max(_rel(a, b) for a, b in zip(ref_ch_bf, out_cbf) if a is not None) < 1.5e-2, (
                f"{mode} BF16 fwd mismatch"
            )
            assert max(_rel(g_ref_ch_bf[0][k], g_cbf[0][k]) for k in active_keys) < 1.5e-2, (
                f"{mode} BF16 param grad mismatch"
            )
            assert _rel(g_ref_ch_bf[1], d_enc_cbf) < 1.5e-2, f"{mode} BF16 d_enc mismatch"

        # 4. Gen-0 Zero-Init Exactness: wild cand_feat (std=20) with zero-init v7.3 == wire_v6 bit-exact!
        p_v7_z = _make_v73_scorer_params(
            W, is_priv=is_priv, seed=7330 + int(is_priv), zero_init_v73=True
        )
        p_v6 = {
            k: v
            for k, v in p_v7_z.items()
            if k not in ("scorer.w_hero_seat", "scorer.chi_geom_emb", "scorer.w_cand_feat")
        }
        wild_cf = _bf16(jnp.asarray(rng.normal(0.0, 20.0, (B, 32, 16)).astype(np.float32)))
        wild_ch_cf = wild_cf[jnp.arange(B), ch_idx]

        v6_ak_sb = edit_scorer_all_k_vmem(
            p_v6,
            cfg,
            desc_bk=desc_bk,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        v7_ak_sb = edit_scorer_all_k_vmem(
            p_v7_z,
            cfg,
            desc_bk=desc_bk,
            cand_feat_bf16=wild_cf,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ak_sb, v7_ak_sb) if a is not None) == 0.0

        v6_ak_7g = edit_scorer_all_k_vmem(
            p_v6,
            cfg,
            enc_bf16,
            desc_bk=desc_bk,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
        )
        v7_ak_7g = edit_scorer_all_k_vmem(
            p_v7_z,
            cfg,
            enc_bf16,
            desc_bk=desc_bk,
            cand_feat_bf16=wild_cf,
            legal_counts=lcs,
            return_dense_bk=True,
            emit_regret_head=emit_reg,
            interpret=True,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ak_7g, v7_ak_7g) if a is not None) == 0.0

        v6_ch_sb = edit_scorer_chosen_vmem(
            p_v6,
            cfg,
            chosen_desc_i8=ch_desc,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        v7_ch_sb = edit_scorer_chosen_vmem(
            p_v7_z,
            cfg,
            chosen_desc_i8=ch_desc,
            chosen_cand_feat_bf16=wild_ch_cf,
            emit_regret_head=emit_reg,
            interpret=True,
            enc_sb=enc_sb_bf16,
            orig_B=B,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ch_sb, v7_ch_sb) if a is not None) == 0.0

        v6_ch_7g = edit_scorer_chosen_vmem(
            p_v6, cfg, enc_bf16, ch_desc, emit_regret_head=emit_reg, interpret=True
        )
        v7_ch_7g = edit_scorer_chosen_vmem(
            p_v7_z,
            cfg,
            enc_bf16,
            ch_desc,
            chosen_cand_feat_bf16=wild_ch_cf,
            emit_regret_head=emit_reg,
            interpret=True,
        )
        assert max(_max_abs(a, b) for a, b in zip(v6_ch_7g, v7_ch_7g) if a is not None) == 0.0

    for is_priv, emit_reg in ((False, False), (True, True)):
        _run_b1_case(is_priv, emit_reg)

    print("[PASS] B1 EditScorer all 4 kernels (FP32/BF16 Fwd+Bwd parity + 0.0 zero-init delta)")
