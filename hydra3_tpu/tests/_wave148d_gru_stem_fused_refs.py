from __future__ import annotations

try:
    from _wave148d_gru_stem_fused_common import (
        _JIT_CACHE,
        SEQ_LEN,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        Any,
        V72ModelConfig,
        _bf16_ste,
        _cos_sim,
        _f32,
        _make_events,
        _make_params,
        _rel_l2,
        event_gru_forward,
        event_gru_fused_vmem,
        event_gru_stem_packed_vmem,
        jax,
        jnp,
        lax,
        np,
        pltpu,
        stem_pack_3g_packed_vmem,
        unpack_tok_pub_packed_jax,
    )
except ModuleNotFoundError:
    from tests._wave148d_gru_stem_fused_common import (
        _JIT_CACHE,
        SEQ_LEN,
        TOK_META_ROWS,
        TOK_TILE_U32_COLS,
        Any,
        V72ModelConfig,
        _bf16_ste,
        _cos_sim,
        _f32,
        _make_events,
        _make_params,
        _rel_l2,
        event_gru_forward,
        event_gru_fused_vmem,
        event_gru_stem_packed_vmem,
        jax,
        jnp,
        lax,
        np,
        pltpu,
        stem_pack_3g_packed_vmem,
        unpack_tok_pub_packed_jax,
    )


def _make_packed_tokens(
    rng: np.random.Generator,
    B: int,
    *,
    enable_dama: bool = True,
    dama_games: tuple[int, ...] = (),
    dense_games: tuple[int, ...] = (),
    k_priv: int = 0,
    k_ext: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Generate valid bit-packed `(tok_tile_u32, tok_meta_bf16)` with optional Dama/dense col112."""
    tile = np.zeros((B, TOK_TILE_U32_COLS), dtype=np.uint32)
    s0 = rng.integers(0, 1 << 31, size=(B, 128), dtype=np.uint32)
    s0[:, 0:32] = (
        rng.integers(0, 2, size=(B, 32), dtype=np.uint32)
        | (rng.integers(0, 5, size=(B, 32), dtype=np.uint32) << 1)
        | (rng.integers(0, 49, size=(B, 32), dtype=np.uint32) << 4)
        | (rng.integers(0, 8, size=(B, 32), dtype=np.uint32) << 12)
        | (rng.integers(0, 1 << 16, size=(B, 32), dtype=np.uint32) << 15)
    )
    s1 = rng.integers(0, 1 << 31, size=(B, 128), dtype=np.uint32)
    w6_clean = np.zeros((B, 32), dtype=np.uint32)
    for sh in (0, 6, 12, 18, 24):
        w6_clean |= rng.integers(0, 32, size=(B, 32), dtype=np.uint32) << sh
    s1[:, 64:96] = w6_clean
    w7_clean = (
        rng.integers(0, 32, size=(B, 32), dtype=np.uint32)
        | (rng.integers(0, 32, size=(B, 32), dtype=np.uint32) << 6)
        | (rng.integers(0, 256, size=(B, 32), dtype=np.uint32) << 12)
        | (rng.integers(0, 5, size=(B, 32), dtype=np.uint32) << 21)
        | (rng.integers(0, 65, size=(B, 32), dtype=np.uint32) << 24)
    )
    s1[:, 96:128] = w7_clean
    tile[:, 0:128] = s0
    tile[:, 128:256] = s1

    tile[:, 256:272] = rng.integers(0, 1 << 24, size=(B, 16), dtype=np.uint32)
    inv_du = rng.uniform(0.02, 0.15, size=(B,)).astype(np.float32)
    tile[:, 256 + 100] = inv_du.view(np.uint32)

    if enable_dama:
        dama_set = set(dama_games) | set(range(0, B, 7))
        dense_set = set(dense_games) | set(range(2, B, 13))
        for g in dama_set:
            if 0 <= g < B:
                ids = rng.choice(34, size=16, replace=False).astype(np.uint32)
                for j in range(4):
                    tile[g, 256 + 96 + j] = (
                        ids[4 * j]
                        | (ids[4 * j + 1] << 8)
                        | (ids[4 * j + 2] << 16)
                        | (ids[4 * j + 3] << 24)
                    )
                for p_i in range(5):
                    lo_bf = (
                        rng.uniform(0.05, 0.9, size=(16,)).astype(np.float32).view(np.uint32) >> 16
                    )
                    hi_bf = (
                        rng.uniform(0.05, 0.9, size=(16,)).astype(np.float32).view(np.uint32) >> 16
                    )
                    tile[g, 256 + 16 + 16 * p_i : 256 + 32 + 16 * p_i] = lo_bf | (hi_bf << 16)
        for g in dense_set:
            if 0 <= g < B:
                lo_bf = rng.uniform(0.05, 0.9, size=(17,)).astype(np.float32).view(np.uint32) >> 16
                hi_bf = rng.uniform(0.05, 0.9, size=(17,)).astype(np.float32).view(np.uint32) >> 16
                tile[g, 256 + 104 : 256 + 121] = lo_bf | (hi_bf << 16)

    meta = jnp.asarray(
        rng.normal(0.0, 0.3, (B, TOK_META_ROWS, 128)).astype(np.float32), dtype=jnp.bfloat16
    )
    priv = (
        jnp.asarray(
            rng.normal(0.0, 0.3, (B, SEQ_LEN, k_priv)).astype(np.float32), dtype=jnp.bfloat16
        )
        if k_priv > 0
        else None
    )
    ext = (
        jnp.asarray(
            rng.normal(0.0, 0.3, (B, SEQ_LEN, k_ext)).astype(np.float32), dtype=jnp.bfloat16
        )
        if k_ext > 0
        else None
    )
    return jnp.asarray(tile, dtype=jnp.uint32), meta, priv, ext


def _unfused_gru_jax_stem_pack_ref(
    params: dict[str, jax.Array],
    cfg: V72ModelConfig,
    events_u32: jax.Array,
    event_lens: jax.Array,
    tok_tile_u32: jax.Array,
    tok_meta_bf16: jax.Array,
    *,
    tokens_priv_extra_bf16: jax.Array | None = None,
    tokens_ext_bf16: jax.Array | None = None,
    s3_zero_suited_green: bool = False,
    align_sb: int = 8,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    use_pallas_stem: bool = False,
) -> jax.Array:
    """Unfused reference: pure-JAX Event-GRU+Stem (0.5s default) or Pallas unfused (`use_pallas_stem=True`)."""
    B = tok_tile_u32.shape[0]
    W = cfg.width
    if use_pallas_stem:
        interp_ref = pltpu.InterpretParams(detect_races=False)
        eg_40 = event_gru_fused_vmem(
            params,
            events_u32,
            event_lens,
            return_padded_40=True,
            retro_event_pool=retro_event_pool,
            retro_residual=retro_residual,
            sort_lens=False,
            interpret=interp_ref,
        )
        r0_sb, _, _ = stem_pack_3g_packed_vmem(
            params,
            cfg,
            tok_tile_u32,
            tok_meta_bf16,
            eg_40,
            tokens_priv_extra_bf16=tokens_priv_extra_bf16,
            tokens_ext_bf16=tokens_ext_bf16,
            s3_zero_suited_green=s3_zero_suited_green,
            align_sb=align_sb,
            interpret=True,
        )
        return r0_sb

    eg_39 = _bf16_ste(
        event_gru_forward(
            params,
            events_u32,
            event_lens,
            retro_event_pool=retro_event_pool,
            retro_event_residual=retro_residual,
        )
    )
    tok_pub = unpack_tok_pub_packed_jax(
        tok_tile_u32, tok_meta_bf16, s3_zero_suited_green=s3_zero_suited_green
    ).astype(jnp.float32)
    stem_w_q = _bf16_ste(params["stem.w"])
    if tokens_priv_extra_bf16 is not None:
        k_priv = tokens_priv_extra_bf16.shape[2]
        k_pub = stem_w_q.shape[1] - k_priv
        sp = lax.dot_general(
            tok_pub[:, :, :k_pub],
            stem_w_q[:, :k_pub].T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        ) + lax.dot_general(
            tokens_priv_extra_bf16.astype(jnp.float32),
            stem_w_q[:, k_pub:].T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    else:
        k_pub = stem_w_q.shape[1]
        sp = lax.dot_general(
            tok_pub[:, :, :k_pub],
            stem_w_q.T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    if tokens_ext_bf16 is not None and "stem.w_ext" in params:
        sp = sp + lax.dot_general(
            tokens_ext_bf16.astype(jnp.float32),
            _bf16_ste(params["stem.w_ext"]).T,
            (((2,), (0,)), ((), ())),
            preferred_element_type=jnp.float32,
        )
    pre_f = _bf16_ste((_bf16_ste(sp) + _bf16_ste(params["stem.pos_emb"])[None, :, :]) + eg_39)
    rstd = lax.rsqrt(
        jnp.sum(pre_f * pre_f, axis=-1, keepdims=True) * (1.0 / float(W)) + float(cfg.rms_eps)
    )
    r0 = _bf16_ste(pre_f * rstd * _bf16_ste(params["stem.gamma"])[None, None, :])

    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    pad_g = n_sb * 3 - B
    if pad_g > 0:
        r0 = jnp.pad(r0, ((0, pad_g), (0, 0), (0, 0)), constant_values=jnp.float32(0.0))
    r0_3g = r0.reshape(n_sb, 3 * SEQ_LEN, W)
    return jnp.pad(
        r0_3g, ((0, 0), (0, 128 - 3 * SEQ_LEN), (0, 0)), constant_values=jnp.float32(0.0)
    )


def _get_jitted_runners(
    *,
    W: int,
    align_sb: int,
    s3_zero_suited_green: bool,
    retro_event_pool: bool,
    retro_residual: bool,
    detect_races: bool,
    use_pallas_stem_ref: bool,
) -> tuple[Any, Any]:
    """Cache data-parameterized JIT runners so same-shape cases reuse compiled binaries + XLA cache."""
    key = (
        W,
        align_sb,
        s3_zero_suited_green,
        retro_event_pool,
        retro_residual,
        detect_races,
        use_pallas_stem_ref,
    )
    if key in _JIT_CACHE:
        return _JIT_CACHE[key]
    cfg = V72ModelConfig(width=W, depth=2, heads=4, ff_dim=2 * W)
    interp = pltpu.InterpretParams(detect_races=detect_races)

    @jax.jit
    def _run_fused(p, ev, el, tile, meta, priv, ext, d_r0):
        def _loss(pp):
            r0, _, _ = event_gru_stem_packed_vmem(
                pp,
                cfg,
                ev,
                el,
                tile,
                meta,
                tokens_priv_extra_bf16=priv,
                tokens_ext_bf16=ext,
                s3_zero_suited_green=s3_zero_suited_green,
                align_sb=align_sb,
                retro_event_pool=retro_event_pool,
                retro_residual=retro_residual,
                interpret=interp,
            )
            return jnp.sum(_f32(r0) * _f32(d_r0)), r0

        (_, r0_out), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        return r0_out, grads

    @jax.jit
    def _run_ref(p, ev, el, tile, meta, priv, ext, d_r0):
        def _loss(pp):
            r0 = _unfused_gru_jax_stem_pack_ref(
                pp,
                cfg,
                ev,
                el,
                tile,
                meta,
                tokens_priv_extra_bf16=priv,
                tokens_ext_bf16=ext,
                s3_zero_suited_green=s3_zero_suited_green,
                align_sb=align_sb,
                retro_event_pool=retro_event_pool,
                retro_residual=retro_residual,
                use_pallas_stem=use_pallas_stem_ref,
            )
            return jnp.sum(_f32(r0) * _f32(d_r0)), r0

        (_, r0_out), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        return r0_out, grads

    _JIT_CACHE[key] = (_run_fused, _run_ref)
    return _run_fused, _run_ref


def _assert_fwd_bwd_parity(
    label: str,
    *,
    B: int,
    W: int,
    T: int,
    lens: np.ndarray,
    seed: int,
    detect_races: bool,
    k_pub: int = 128,
    k_priv: int = 0,
    k_ext: int = 0,
    align_sb: int = 8,
    enable_dama: bool = True,
    param_dtype: Any = jnp.float32,
    retro_event_pool: bool = False,
    retro_residual: bool = False,
    s3_zero_suited_green: bool = False,
    use_pallas_stem_ref: bool = False,
) -> None:
    rng = np.random.default_rng(seed)
    params = _make_params(
        rng,
        W,
        k_pub=k_pub,
        k_priv=k_priv,
        k_ext=k_ext,
        retro_residual=retro_residual,
        param_dtype=param_dtype,
    )
    ev, el = _make_events(rng, B, T, lens)
    boundary_games = tuple(
        g for g in (0, 23, 24, 504, 509, 510, 511, 512, 513, 1022, 1023, 1024, 1025, B - 1) if g < B
    )
    tile_u32, meta_bf16, priv_bf16, ext_bf16 = _make_packed_tokens(
        rng,
        B,
        enable_dama=enable_dama,
        dama_games=boundary_games,
        dense_games=boundary_games[::2],
        k_priv=k_priv,
        k_ext=k_ext,
    )
    n_sb_raw = (B + 2) // 3
    n_sb = ((n_sb_raw + align_sb - 1) // align_sb) * align_sb
    d_r0 = jnp.asarray(rng.normal(0.0, 0.25, (n_sb, 128, W)).astype(np.float32), dtype=jnp.bfloat16)

    run_fused, run_ref = _get_jitted_runners(
        W=W,
        align_sb=align_sb,
        s3_zero_suited_green=s3_zero_suited_green,
        retro_event_pool=retro_event_pool,
        retro_residual=retro_residual,
        detect_races=detect_races,
        use_pallas_stem_ref=use_pallas_stem_ref,
    )
    r0_fus, g_fus = run_fused(params, ev, el, tile_u32, meta_bf16, priv_bf16, ext_bf16, d_r0)
    r0_ref, g_ref = run_ref(params, ev, el, tile_u32, meta_bf16, priv_bf16, ext_bf16, d_r0)

    r0_fus_np = np.asarray(_f32(r0_fus))
    r0_ref_np = np.asarray(_f32(r0_ref))
    assert r0_fus_np.shape == (n_sb, 128, W)
    if n_sb > n_sb_raw:
        assert float(np.max(np.abs(r0_fus_np[n_sb_raw:]))) == 0.0, f"{label}: non-zero tail SBs"
    assert float(np.max(np.abs(r0_fus_np[:, 3 * SEQ_LEN :, :]))) == 0.0
    if B % 3 == 2:
        assert float(np.max(np.abs(r0_fus_np[n_sb_raw - 1, 2 * SEQ_LEN :, :]))) == 0.0
    elif B % 3 == 1:
        assert float(np.max(np.abs(r0_fus_np[n_sb_raw - 1, SEQ_LEN:, :]))) == 0.0

    fwd_abs = float(np.max(np.abs(r0_fus_np - r0_ref_np)))
    fwd_cos = _cos_sim(r0_fus_np, r0_ref_np)
    fus_u16 = np.asarray(lax.bitcast_convert_type(r0_fus, jnp.uint16), dtype=np.int32)
    ref_u16 = np.asarray(
        lax.bitcast_convert_type(r0_ref.astype(jnp.bfloat16), jnp.uint16), dtype=np.int32
    )
    fus_ord = np.where((fus_u16 & 0x8000) != 0, 0x8000 - fus_u16, fus_u16)
    ref_ord = np.where((ref_u16 & 0x8000) != 0, 0x8000 - ref_u16, ref_u16)
    max_ulp = int(np.max(np.abs(fus_ord - ref_ord)))
    if use_pallas_stem_ref:
        assert fwd_abs == 0.0 and fwd_cos >= 0.999999 and max_ulp == 0, (
            f"{label} vs unfused Pallas FWD not 0-ULP: cos={fwd_cos:.8f}, abs={fwd_abs:.3e}, ulp={max_ulp}"
        )
    else:
        assert fwd_cos >= 0.99999 and fwd_abs <= 1.6e-2, (
            f"{label} FWD mismatch: cos={fwd_cos:.7f}, max_abs={fwd_abs:.3e}, max_ulp={max_ulp}"
        )

    worst_rel = 0.0
    worst_cos = 1.0
    worst_name = ""
    is_bf16_params = param_dtype == jnp.bfloat16
    for k in sorted(params):
        assert g_fus[k].dtype == params[k].dtype, f"{label} grad {k} dtype mismatch"
        a = np.asarray(_f32(g_fus[k]))
        b = np.asarray(_f32(g_ref[k]))
        rel = _rel_l2(a, b)
        cos = _cos_sim(a, b)
        if rel > worst_rel:
            worst_rel = rel
            worst_name = k
        worst_cos = min(worst_cos, cos)
        rel_cap = 1e-4 if use_pallas_stem_ref else (8e-3 if is_bf16_params else 5e-3)
        assert rel <= rel_cap and cos >= 0.9999, (
            f"{label} grad {k}: rel={rel:.3e}, cos={cos:.6f}, max_abs={float(np.max(np.abs(a - b))):.3e}"
        )
    ref_tag = "unfused_pallas" if use_pallas_stem_ref else "pure_jax_ref"
    print(
        f"  [PASS {label}] B={B:4d} W={W} races={detect_races} ({ref_tag}): "
        f"fwd_cos={fwd_cos:.8f} fwd_abs={fwd_abs:.2e} ulp={max_ulp} | "
        f"worst_grad={worst_name} rel={worst_rel:.2e} cos={worst_cos:.7f}"
    )
