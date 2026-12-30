from __future__ import annotations

from ._common import (
    Any,
    _assert_raises,
    _simplified_const_hoisting_enabled,
    build_bound_rollout_bucket_jits,
    build_fused_portfolio_rollout_jits,
    build_rollout_bucket_jits,
    np,
    pack_coalesced_flat_pub_u32,
    patch,
    resolve_flat_pub_layout,
    warmup_v8_tpu_buckets,
)


def _wave145e_sections4_7(
    V72ModelConfig: Any,
    _DualMext: Any,
    _PackedPoolSlices: Any,
    _make_synthetic_packed_and_unpacked_twins: Any,
    _mock_flat_pub_slices_packed: Any,
    forward_model: Any,
    init_model_params: Any,
    jax: Any,
    jnp: Any,
    pack_eval_infer_params: Any,
    unpack_tok_pub_packed_jax: Any,
) -> tuple[Any, Any, Any, Any]:
    # 4) P=1 single-model (unbound + bound const_args) exact action AND logit parity (wv=6, wv=8).
    rng = np.random.default_rng(1450145)
    b_sz = 6
    dev = jax.devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev)

    for wv, use_part_end in ((6, False), (8, False), (8, True)):
        cfg_m = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=wv)
        params = jax.device_put(init_model_params(cfg_m, seed=145 + wv), sh)
        inf_p = pack_eval_infer_params(params, cfg_m, None)
        sp_sl = None if use_part_end else _PackedPoolSlices(wv)

        jits_u, splits_u = build_rollout_bucket_jits(_DualMext(), cfg_m, {}, (b_sz,), wv)
        jits_p, splits_p = build_rollout_bucket_jits(
            _DualMext(), cfg_m, {}, (b_sz,), wv, packed_tok_pub=True, sp=sp_sl
        )
        bnd_p, splits_bp = build_bound_rollout_bucket_jits(
            _DualMext(), cfg_m, {}, inf_p, (b_sz,), wv, packed_tok_pub=True, sp=sp_sl
        )
        assert splits_bp == splits_p
        assert splits_p[b_sz][1] < splits_u[b_sz][1]

        buf_p, buf_u, tile_u32, meta_bf16, tok_ext_bf16, ev_u32, db_i8, el_i32, lc_i32 = (
            _make_synthetic_packed_and_unpacked_twins(rng, b_sz, wv, use_part_end=use_part_end)
        )
        assert buf_p.size == splits_p[b_sz][1] and buf_u.size == splits_u[b_sz][1]

        act_u = np.asarray(jits_u[b_sz](inf_p, jnp.asarray(buf_u)), dtype=np.int32)
        act_p = np.asarray(jits_p[b_sz](inf_p, jnp.asarray(buf_p)), dtype=np.int32)
        np.testing.assert_array_equal(act_p, act_u)
        if _simplified_const_hoisting_enabled():
            act_bp = np.asarray(bnd_p[b_sz](buf_p), dtype=np.int32)
            np.testing.assert_array_equal(act_bp, act_u)
            low_bp = bnd_p[b_sz].lower(buf_p)
            ca_bp = getattr(getattr(low_bp, "_lowering", None), "const_args", None)
            assert ca_bp is not None and len(ca_bp) > 0
            assert len(low_bp.as_text()) < 500_000

        # Also verify exact 0.0 (< 1e-4) action_logits parity via direct forward_model call.
        out_p = forward_model(
            params,
            cfg_m,
            None,
            tokens_packed=(jnp.asarray(tile_u32), jnp.asarray(meta_bf16)),
            tokens_ext_bf16=(jnp.asarray(tok_ext_bf16) if tok_ext_bf16 is not None else None),
            events_u32=jnp.asarray(ev_u32),
            event_lens=jnp.asarray(el_i32),
            desc_bk=None,
            desc_u32=jnp.asarray(db_i8.view(np.uint32).reshape(b_sz, 32, 4)),
            legal_counts=jnp.asarray(lc_i32),
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        out_u = forward_model(
            params,
            cfg_m,
            unpack_tok_pub_packed_jax(jnp.asarray(tile_u32), jnp.asarray(meta_bf16)),
            tokens_ext_bf16=(jnp.asarray(tok_ext_bf16) if tok_ext_bf16 is not None else None),
            events_u32=jnp.asarray(ev_u32),
            event_lens=jnp.asarray(el_i32),
            desc_bk=None,
            desc_u32=jnp.asarray(db_i8.view(np.uint32).reshape(b_sz, 32, 4)),
            legal_counts=jnp.asarray(lc_i32),
            return_dense_bk=True,
            skip_value_head=True,
            skip_belief_heads=True,
            kernel_ops={},
        )
        assert out_p.action_logits is not None and out_u.action_logits is not None
        max_diff = float(
            np.max(
                np.abs(
                    np.asarray(out_p.action_logits, dtype=np.float32)
                    - np.asarray(out_u.action_logits, dtype=np.float32)
                )
            )
        )
        assert max_diff == 0.0, f"wv={wv}: expected 0.0 logit diff, got {max_diff}"

    # 5) P=3 fused Single-JIT super-wave (const_args hoisting AND _ExplicitFusedPortfolioStep)
    #    for BOTH homogeneous v8 and heterogeneous (v8, v6, v8) portfolios!
    cfg_v8 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=8)
    cfg_v6 = V72ModelConfig(width=256, depth=2, heads=4, ff_dim=512, wire_version=6)
    sp_sl_v8 = _PackedPoolSlices(8)
    for label, p_cfgs in (
        ("homo_v8", (cfg_v8, cfg_v8, cfg_v8)),
        ("hetero_v8_v6_v8", (cfg_v8, cfg_v6, cfg_v8)),
    ):
        p_infs = tuple(
            pack_eval_infer_params(
                jax.device_put(init_model_params(c, seed=1450 + idx), sh), c, None
            )
            for idx, c in enumerate(p_cfgs)
        )
        p_ops = ({}, {}, {})
        fused_u = build_fused_portfolio_rollout_jits(
            _DualMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8, packed_tok_pub=False
        )
        fused_p = build_fused_portfolio_rollout_jits(
            _DualMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8, packed_tok_pub=True, sp=sp_sl_v8
        )
        twins_3 = [_make_synthetic_packed_and_unpacked_twins(rng, b_sz, 8) for _ in range(3)]
        flats_p3 = tuple(t[0] for t in twins_3)
        flats_u3 = tuple(t[1] for t in twins_3)
        out_fp = np.asarray(fused_p[b_sz](*flats_p3), dtype=np.int32)
        out_fu = np.asarray(fused_u[b_sz](*flats_u3), dtype=np.int32)
        assert out_fp.shape == (3, b_sz)
        np.testing.assert_array_equal(out_fp, out_fu, err_msg=f"{label}: P=3 packed != unpacked")
        if _simplified_const_hoisting_enabled():
            low_fp = fused_p[b_sz].lower(*flats_p3)
            ca_fp = getattr(getattr(low_fp, "_lowering", None), "const_args", None)
            assert ca_fp is not None and len(ca_fp) > 0
            assert len(low_fp.as_text()) < 1_000_000

        # Also verify _ExplicitFusedPortfolioStep fallback (hoisting off) keeps 0-ULP parity.
        with patch("hydra3_v8._runtime._simplified_const_hoisting_enabled", return_value=False):
            fused_p_exp = build_fused_portfolio_rollout_jits(
                _DualMext(), p_cfgs, p_ops, p_infs, (b_sz,), 8, packed_tok_pub=True, sp=sp_sl_v8
            )
            out_fp_exp = np.asarray(fused_p_exp[b_sz](*flats_p3), dtype=np.int32)
            np.testing.assert_array_equal(out_fp_exp, out_fu)

    # 6) Packed FlatPubLayout + pack_coalesced_flat_pub_u32 (tail coalescing & P=3 bucket lifting).
    lay_a = resolve_flat_pub_layout(_DualMext(), 4, 8, packed_tok_pub=True, sp=sp_sl_v8)
    lay_b = resolve_flat_pub_layout(_DualMext(), 6, 8, packed_tok_pub=True, sp=sp_sl_v8)
    lay_d = resolve_flat_pub_layout(_DualMext(), 12, 8, packed_tok_pub=True, sp=sp_sl_v8)
    lay_unp = resolve_flat_pub_layout(_DualMext(), 12, 8, packed_tok_pub=False)
    assert lay_a is not None and lay_b is not None and lay_d is not None and lay_unp is not None
    assert lay_a.is_packed and lay_b.is_packed and lay_d.is_packed and (not lay_unp.is_packed)
    assert lay_d.tot_w < lay_unp.tot_w

    t_a = _make_synthetic_packed_and_unpacked_twins(rng, 4, 8)
    t_b = _make_synthetic_packed_and_unpacked_twins(rng, 6, 8)
    coal_p = pack_coalesced_flat_pub_u32([(t_a[0], lay_a, 3), (t_b[0], lay_b, 4)], lay_d)
    assert coal_p.shape == (lay_d.tot_w,) and coal_p.dtype == np.uint32
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_tile : lay_d.s_tok_tile + 3 * 384],
        t_a[0][lay_a.s_tok_tile : lay_a.s_tok_tile + 3 * 384],
    )
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_tile + 3 * 384 : lay_d.s_tok_tile + 7 * 384],
        t_b[0][lay_b.s_tok_tile : lay_b.s_tok_tile + 4 * 384],
    )
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_meta : lay_d.s_tok_meta + 3 * 320],
        t_a[0][lay_a.s_tok_meta : lay_a.s_tok_meta + 3 * 320],
    )
    np.testing.assert_array_equal(
        coal_p[lay_d.s_tok_meta + 3 * 320 : lay_d.s_tok_meta + 7 * 320],
        t_b[0][lay_b.s_tok_meta : lay_b.s_tok_meta + 4 * 320],
    )
    assert bool(np.all(coal_p[lay_d.eff_s_lc + 7 : lay_d.eff_s_lc + 12] == 1))
    _assert_raises(
        ValueError,
        "Incompatible FlatPubLayout",
        pack_coalesced_flat_pub_u32,
        [(t_a[0], lay_a, 3)],
        lay_unp,
    )

    # 7) warmup_v8_tpu_buckets warms bound + fused JITs with exact packed total_words.
    wu_sizes_bnd: list[int] = []
    wu_sizes_fused: list[tuple[int, ...]] = []
    pk_tot_b6 = int(_mock_flat_pub_slices_packed(6, 8)["total_words"])
    warmup_v8_tpu_buckets(
        root_jit=lambda *_a: jnp.zeros((1,), dtype=jnp.float32),
        hero_fwd_p={},
        hero_buckets=(2,),
        wire_v=8,
        jits_by_cfg={},
        portfolio_cfgs=(cfg_v8, cfg_v8, cfg_v8),
        portfolio_infs=({}, {}, {}),
        rollout_buckets=(6,),
        pub_splits={6: (lay_b.s_ev, pk_tot_b6)},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        hero_width=256,
        k_prop=8,
        sh=sh,
        portfolio_bound_jits=tuple(
            {
                6: lambda arr: (
                    wu_sizes_bnd.append(int(arr.size)),
                    jnp.zeros((6,), dtype=jnp.int32),
                )[1]
            }
            for _ in range(3)
        ),
        fused_portfolio_jits={
            6: lambda *arrs: (
                wu_sizes_fused.append(tuple(int(a.size) for a in arrs)),
                jnp.zeros((3, 6), dtype=jnp.int32),
            )[1]
        },
        packed_tok_pub=True,
    )
    assert wu_sizes_bnd == [pk_tot_b6, pk_tot_b6, pk_tot_b6]
    assert wu_sizes_fused == [(pk_tot_b6, pk_tot_b6, pk_tot_b6)]
    _assert_raises(
        ValueError,
        "packed_tok_pub requires wire_v in (6, 8)",
        warmup_v8_tpu_buckets,
        root_jit=lambda *_a: jnp.zeros((1,)),
        hero_fwd_p={},
        hero_buckets=(),
        wire_v=7,
        jits_by_cfg={},
        portfolio_cfgs=(),
        portfolio_infs=(),
        rollout_buckets=(),
        pub_splits={},
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        hero_width=256,
        k_prop=8,
        sh=sh,
        packed_tok_pub=True,
    )
    return cfg_v6, cfg_v8, rng, sh
