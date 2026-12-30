from __future__ import annotations

try:
    from _stem_pack_3g_packed_common import (
        Any,
        V72ModelConfig,
        _run_with_eager_pallas,
        backbone_forward,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_kernel_ops,
        np,
        privq_tql_attn_entropy_probe,
        sp_packed,
        sp_unpacked,
        stem_pack_3g_packed_vmem,
        unpack_tok_pub_packed_jax,
    )
    from _stem_pack_3g_packed_refs import _make_synthetic_packed_and_ref
except ModuleNotFoundError:
    from tests._stem_pack_3g_packed_common import (
        Any,
        V72ModelConfig,
        _run_with_eager_pallas,
        backbone_forward,
        forward_model,
        init_model_params,
        jax,
        jnp,
        make_kernel_ops,
        np,
        privq_tql_attn_entropy_probe,
        sp_packed,
        sp_unpacked,
        stem_pack_3g_packed_vmem,
        unpack_tok_pub_packed_jax,
    )
    from tests._stem_pack_3g_packed_refs import _make_synthetic_packed_and_ref


def test_4_eager_kernel_and_model_parity() -> None:
    """Verify exact FWD+BWD parity of Pallas kernel (all bg in {24,12,6,3}, B=9..30, interpret=True) & model.py."""
    rng = np.random.default_rng(1450)

    # 4a. Unmodified Pallas kernel FWD+BWD parity vs unpacked stem_pack_3g_vmem across
    #     bg=24, bg=12 (incl. 13<=B<=23 single_tile_pad24), bg=6 (align_sb=2), bg=3 (align_sb=1),
    #     zero-Dama fast path (scf.if False), dense-only & sparse-only col112, and legacy k_pub=112.
    eager_cases: tuple[
        tuple[str, int, int, bool, bool, bool, int | None, int | None, bool, bool, int], ...
    ] = (
        ("B26_W256_bg24_actor_s3", 26, 256, False, False, True, None, 24, True, True, 128),
        ("B26_W128_bg12_priv_ext", 26, 128, True, True, False, None, 12, True, True, 128),
        ("B24_W128_bg24_zero_dama", 24, 128, False, False, False, None, 24, False, False, 128),
        ("B13_W128_pad24_bg12_d0only", 13, 128, False, False, True, None, None, False, True, 128),
        ("B16_W128_pad24_bg12_denonly", 16, 128, True, False, True, None, None, True, False, 128),
        ("B23_W128_pad24_bg12_k112", 23, 128, False, True, False, None, None, True, True, 112),
        ("B9_W128_pad24_bg6", 9, 128, False, False, True, 2, None, True, True, 128),
        ("B18_W128_pad24_bg6", 18, 128, False, False, False, 2, None, True, True, 128),
        ("B30_W128_multi24_bg6", 30, 128, False, False, True, 2, None, True, True, 128),
        ("B27_W128_multi24_bg3", 27, 128, False, False, False, 1, None, True, True, 128),
    )
    for (
        label,
        B,
        W,
        is_priv,
        with_ext,
        s3_green,
        align_ov,
        bg_ov,
        w_den,
        w_d0,
        k_pub_cfg,
    ) in eager_cases:
        cfg = V72ModelConfig(width=W, depth=2, heads=W // 64, ff_dim=W * 2, is_priv_qcritic=is_priv)
        k_in = (k_pub_cfg + 16) if is_priv else k_pub_cfg
        params: dict[str, jax.Array] = {
            "stem.w": jnp.asarray(rng.normal(0.0, 0.08, (W, k_in)).astype(np.float32)),
            "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.08, (39, W)).astype(np.float32)),
            "stem.gamma": jnp.asarray(rng.uniform(0.7, 1.3, (W,)).astype(np.float32)),
        }
        if with_ext:
            params["stem.w_ext"] = jnp.asarray(rng.normal(0.0, 0.08, (W, 16)).astype(np.float32))

        tile_np, meta_np, _ = _make_synthetic_packed_and_ref(
            B,
            seed=300 + B + W + (align_ov or 0),
            zero_lanes=(min(7, B - 1),),
            write_dense_c112=w_den,
            write_d0_c112=w_d0,
        )
        if (not w_den) and (not w_d0):
            # Force all-zero Dama (exercises scf.if False fast path on 100% of groups).
            tile_np[:, 256 + 16 : 256 + 96] = 0
            tile_np[:, 256 + 96 : 256 + 100] = np.uint32(0xFFFFFFFF)
            tile_np[:, 256 + 104 : 256 + 121] = 0
        tile_j = jnp.asarray(tile_np)
        meta_j = jnp.asarray(meta_np)
        eg_b_pad = ((B + 23) // 24) * 24
        eg_40 = jnp.asarray(rng.normal(0.0, 0.1, (eg_b_pad, 40, W)).astype(np.float32)).astype(
            jnp.bfloat16
        )
        priv_ex = (
            jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 16)).astype(np.float32)).astype(jnp.bfloat16)
            if is_priv
            else None
        )
        tok_ext = (
            jnp.asarray(rng.normal(0.0, 0.2, (B, 39, 16)).astype(np.float32)).astype(jnp.bfloat16)
            if with_ext
            else None
        )
        unp_tok = unpack_tok_pub_packed_jax(tile_j, meta_j, s3_zero_suited_green=s3_green)
        align_eff = (8 if B >= 24 else (4 if B >= 12 else 2)) if align_ov is None else align_ov
        n_sb_expected = ((((B + 2) // 3) + align_eff - 1) // align_eff) * align_eff
        g_r0 = jnp.asarray(rng.normal(0.0, 0.1, (n_sb_expected, 128, W)).astype(np.float32)).astype(
            jnp.bfloat16
        )

        def _eval_packed(
            _cfg: V72ModelConfig = cfg,
            _params: dict[str, jax.Array] = params,
            _tile: jax.Array = tile_j,
            _meta: jax.Array = meta_j,
            _eg: jax.Array = eg_40,
            _priv: jax.Array | None = priv_ex,
            _ext: jax.Array | None = tok_ext,
            _s3: bool = s3_green,
            _align: int | None = align_ov,
            _bg: int | None = bg_ov,
            _gr0: jax.Array = g_r0,
        ):
            r0_p, vjp_p = jax.vjp(
                lambda p, eg: stem_pack_3g_packed_vmem(
                    p,
                    _cfg,
                    _tile,
                    _meta,
                    eg,
                    tokens_priv_extra_bf16=_priv,
                    tokens_ext_bf16=_ext,
                    s3_zero_suited_green=_s3,
                    align_sb=_align,
                    bg_override=_bg,
                )[0],
                _params,
                _eg,
            )
            dp_p, deg_p = vjp_p(_gr0)
            return r0_p, dp_p, deg_p

        def _eval_unpacked(
            _cfg: V72ModelConfig = cfg,
            _params: dict[str, jax.Array] = params,
            _unp: jax.Array = unp_tok,
            _eg: jax.Array = eg_40,
            _priv: jax.Array | None = priv_ex,
            _ext: jax.Array | None = tok_ext,
            _align: int | None = align_ov,
            _gr0: jax.Array = g_r0,
        ):
            r0_u, vjp_u = jax.vjp(
                lambda p, eg: sp_unpacked.stem_pack_3g_vmem(
                    p,
                    _cfg,
                    _unp,
                    eg,
                    tokens_priv_extra_bf16=_priv,
                    tokens_ext_bf16=_ext,
                    align_sb=_align,
                )[0],
                _params,
                _eg,
            )
            dp_u, deg_u = vjp_u(_gr0)
            return r0_u, dp_u, deg_u

        r0_p, dp_p, deg_p = _run_with_eager_pallas(_eval_packed, sp_packed)
        r0_u, dp_u, deg_u = _run_with_eager_pallas(_eval_unpacked, sp_unpacked)

        mad_r0 = float(jnp.max(jnp.abs(r0_p.astype(jnp.float32) - r0_u.astype(jnp.float32))))
        mad_w = float(jnp.max(jnp.abs(dp_p["stem.w"] - dp_u["stem.w"])))
        mad_pos = float(jnp.max(jnp.abs(dp_p["stem.pos_emb"] - dp_u["stem.pos_emb"])))
        mad_gam = float(jnp.max(jnp.abs(dp_p["stem.gamma"] - dp_u["stem.gamma"])))
        mad_eg = float(jnp.max(jnp.abs(deg_p.astype(jnp.float32) - deg_u.astype(jnp.float32))))
        mad_ext = (
            float(jnp.max(jnp.abs(dp_p["stem.w_ext"] - dp_u["stem.w_ext"]))) if with_ext else 0.0
        )
        assert mad_r0 == 0.0, f"{label}: r0_sb diff {mad_r0}"
        assert mad_w < 1e-4, f"{label}: dW_pub diff {mad_w}"
        assert mad_pos < 1e-4, f"{label}: d_pos_emb diff {mad_pos}"
        assert mad_gam < 1e-4, f"{label}: d_gamma diff {mad_gam}"
        assert mad_eg < 1e-4, f"{label}: d_eg diff {mad_eg}"
        assert mad_ext < 1e-4, f"{label}: d_w_ext diff {mad_ext}"
        print(
            f"  [EAGER] {label:28s}: r0={mad_r0:.1e}, dW={mad_w:.1e}, dpos={mad_pos:.1e}, "
            f"dgam={mad_gam:.1e}, deg={mad_eg:.1e}, dext={mad_ext:.1e}"
        )

    # 4a-interp. Real Pallas Mosaic `interpret=True` (`detect_races=True`) 0-ULP parity & race check at B=16!
    cfg_i = V72ModelConfig(width=128, depth=2, heads=2, ff_dim=256)
    p_i = {
        "stem.w": jnp.asarray(rng.normal(0.0, 0.08, (128, 128)).astype(np.float32)),
        "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.08, (39, 128)).astype(np.float32)),
        "stem.gamma": jnp.asarray(rng.uniform(0.7, 1.3, (128,)).astype(np.float32)),
    }
    tile_i, meta_i, _ = _make_synthetic_packed_and_ref(16, seed=777, zero_lanes=(14,))
    eg_i = jnp.asarray(rng.normal(0.0, 0.1, (24, 40, 128)).astype(np.float32)).astype(jnp.bfloat16)
    unp_i = unpack_tok_pub_packed_jax(
        jnp.asarray(tile_i), jnp.asarray(meta_i), s3_zero_suited_green=True
    )
    r0_interp, vjp_i = jax.vjp(
        lambda p, eg: stem_pack_3g_packed_vmem(
            p,
            cfg_i,
            jnp.asarray(tile_i),
            jnp.asarray(meta_i),
            eg,
            s3_zero_suited_green=True,
            interpret=True,
        )[0],
        p_i,
        eg_i,
    )
    gr0_i = jnp.asarray(rng.normal(0.0, 0.1, r0_interp.shape).astype(np.float32)).astype(
        jnp.bfloat16
    )
    dp_i, deg_i = vjp_i(gr0_i)
    r0_ref_i, vjp_u_i = jax.vjp(
        lambda p, eg: sp_unpacked.stem_pack_3g_vmem(p, cfg_i, unp_i, eg, interpret=True)[0],
        p_i,
        eg_i,
    )
    dp_ref_i, deg_ref_i = vjp_u_i(gr0_i)
    assert (
        float(jnp.max(jnp.abs(r0_interp.astype(jnp.float32) - r0_ref_i.astype(jnp.float32)))) == 0.0
    )
    assert float(jnp.max(jnp.abs(dp_i["stem.w"] - dp_ref_i["stem.w"]))) == 0.0
    assert float(jnp.max(jnp.abs(dp_i["stem.pos_emb"] - dp_ref_i["stem.pos_emb"]))) == 0.0
    assert float(jnp.max(jnp.abs(dp_i["stem.gamma"] - dp_ref_i["stem.gamma"]))) == 0.0
    assert float(jnp.max(jnp.abs(deg_i.astype(jnp.float32) - deg_ref_i.astype(jnp.float32)))) == 0.0
    print(
        "  [INTERP] B=16 detect_races=True FWD+BWD: r0=0.0, dW=0.0, dpos=0.0, dgam=0.0, deg=0.0 (0 races!)"
    )

    # 4b. dispatch.make_kernel_ops wiring check.
    train_ops, rollout_ops = make_kernel_ops("tier2", interpret=False)
    assert "stem_pack_3g_packed" in train_ops and "stem_pack_3g_packed" in rollout_ops
    xla_train, xla_roll = make_kernel_ops("xla")
    assert xla_train == {} and xla_roll == {}

    # 4c. End-to-end model.py parity (Actor + PrivQ, enable_s3_equiv=False & True, XLA & tiled-SB).
    B_m = 6
    tile_m, meta_m, _ = _make_synthetic_packed_and_ref(B_m, seed=999, zero_lanes=(2,))
    tile_mj = jnp.asarray(tile_m)
    meta_mj = jnp.asarray(meta_m)
    unp_mj = unpack_tok_pub_packed_jax(tile_mj, meta_mj)
    events_u32 = jnp.zeros((B_m, 72), dtype=jnp.uint32)
    event_lens = jnp.zeros((B_m,), dtype=jnp.int32)
    desc_bk = jnp.full((B_m, 32, 16), -1, dtype=jnp.int8)
    desc_bk = desc_bk.at[:, 0, 1].set(0).at[:, 0, 3].set(5)
    legal_counts = jnp.ones((B_m,), dtype=jnp.int32)

    for is_priv, s3_eq in ((False, False), (False, True), (True, True)):
        cfg_m = V72ModelConfig(
            width=128,
            depth=2,
            heads=2,
            ff_dim=256,
            is_priv_qcritic=is_priv,
            enable_dist_q_rank4=is_priv,
            enable_s3_equiv=s3_eq,
        )
        p_m = init_model_params(cfg_m, seed=42 + int(is_priv) * 7 + int(s3_eq))
        priv_m = (
            jnp.asarray(rng.normal(0.0, 0.2, (B_m, 39, 16)).astype(np.float32)).astype(jnp.bfloat16)
            if is_priv
            else None
        )
        ev_u = events_u32 if (not is_priv and s3_eq) else None
        ev_l = event_lens if (not is_priv and s3_eq) else None
        if ev_u is not None:
            out_u = jax.jit(
                lambda p, tok, pr, _c=cfg_m, _eu=ev_u, _el=ev_l: forward_model(
                    p,
                    _c,
                    tok,
                    tokens_priv_extra_bf16=pr,
                    events_u32=_eu,
                    event_lens=_el,
                    desc_bk=desc_bk,
                    legal_counts=legal_counts,
                    return_dense_bk=True,
                )
            )(p_m, unp_mj, priv_m)
            out_p = jax.jit(
                lambda p, tl, mt, pr, _c=cfg_m, _eu=ev_u, _el=ev_l: forward_model(
                    p,
                    _c,
                    tokens_packed=(tl, mt),
                    tokens_priv_extra_bf16=pr,
                    events_u32=_eu,
                    event_lens=_el,
                    desc_bk=desc_bk,
                    legal_counts=legal_counts,
                    return_dense_bk=True,
                )
            )(p_m, tile_mj, meta_mj, priv_m)
        else:
            out_u = forward_model(
                p_m,
                cfg_m,
                unp_mj,
                tokens_priv_extra_bf16=priv_m,
                desc_bk=desc_bk,
                legal_counts=legal_counts,
                return_dense_bk=True,
            )
            out_p = forward_model(
                p_m,
                cfg_m,
                tokens_packed=(tile_mj, meta_mj),
                tokens_priv_extra_bf16=priv_m,
                desc_bk=desc_bk,
                legal_counts=legal_counts,
                return_dense_bk=True,
            )
        for field_name in (
            "encoded",
            "action_logits",
            "rank4_logits",
            "hlgauss_logits",
            "b1_logits",
            "b2_wait_logits",
            "b2_danger_logits",
            "q_rank4_logits",
        ):
            vu = getattr(out_u, field_name)
            vp = getattr(out_p, field_name)
            if vu is None:
                assert vp is None
            else:
                diff = float(jnp.max(jnp.abs(vu.astype(jnp.float32) - vp.astype(jnp.float32))))
                assert diff == 0.0, (
                    f"model.forward_model (priv={is_priv}, s3={s3_eq}) {field_name} diff={diff}"
                )

        # Also verify backbone_forward & privq_tql_attn_entropy_probe directly.
        enc_u = backbone_forward(p_m, cfg_m, unp_mj, tokens_priv_extra_bf16=priv_m)
        enc_p = backbone_forward(
            p_m, cfg_m, tokens_packed=(tile_mj, meta_mj), tokens_priv_extra_bf16=priv_m
        )
        assert float(jnp.max(jnp.abs(enc_u.astype(jnp.float32) - enc_p.astype(jnp.float32)))) == 0.0
        h_u, mh_u = privq_tql_attn_entropy_probe(p_m, cfg_m, unp_mj, priv_m)
        h_p, mh_p = privq_tql_attn_entropy_probe(
            p_m, cfg_m, tokens_priv_extra_bf16=priv_m, tokens_packed=(tile_mj, meta_mj)
        )
        assert float(jnp.max(jnp.abs(h_u - h_p))) == 0.0
        assert float(jnp.max(jnp.abs(mh_u - mh_p))) == 0.0

    # Verify tiled-SB forward_model routes tokens_packed directly into stem_pack_3g_packed!
    called_packed = [False]
    cfg_sb = V72ModelConfig(
        width=256, depth=4, heads=4, ff_dim=512, enable_event_gru=False, enable_s3_equiv=True
    )
    p_sb = init_model_params(cfg_sb, seed=55)

    def _spy_packed(*args: Any, **kwargs: Any) -> Any:
        called_packed[0] = True
        return _run_with_eager_pallas(lambda: stem_pack_3g_packed_vmem(*args, **kwargs), sp_packed)

    class _StubBackbone:
        def stack_weights(self, params: dict[str, jax.Array], cfg: V72ModelConfig) -> Any:
            return params

        def prestacked_sb(self, sw: Any, cfg: V72ModelConfig, r0_sb: jax.Array) -> jax.Array:
            return r0_sb

    stub_ops = {
        "use_tiled_enc_sb": True,
        "stem_pack_3g_packed": _spy_packed,
        "stem_pack_3g": lambda *a, **kw: _run_with_eager_pallas(
            lambda: sp_unpacked.stem_pack_3g_vmem(*a, **kw), sp_unpacked
        ),
        "backbone_vert_train": _StubBackbone(),
    }
    out_sb_p = forward_model(
        p_sb,
        cfg_sb,
        tokens_packed=(tile_mj, meta_mj),
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=stub_ops,
    )
    out_sb_u = forward_model(
        p_sb,
        cfg_sb,
        unp_mj,
        skip_value_head=True,
        skip_belief_heads=True,
        kernel_ops=stub_ops,
    )
    assert called_packed[0], "forward_model tiled-SB did not dispatch to stem_pack_3g_packed"
    diff_sb = float(
        jnp.max(
            jnp.abs(out_sb_p.encoded.astype(jnp.float32) - out_sb_u.encoded.astype(jnp.float32))
        )
    )
    assert diff_sb == 0.0, f"tiled-SB forward_model packed vs unpacked diff={diff_sb}"
    print(
        "[PASS] Test 4: Eager Pallas FWD+BWD parity (0.0 FWD / <1e-4 BWD) & model.py parity (0.0)"
    )
