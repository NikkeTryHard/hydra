from __future__ import annotations

try:
    from _s4_v73_kernels_common import (
        SEQ_LEN,
        Any,
        _bf16,
        _f32,
        _make_event_gru_params,
        _make_packed_events,
        _make_tiny_cfg,
        _max_abs,
        _rel,
        event_gru_fused_vmem,
        jax,
        jnp,
        lax,
        np,
        stem_pack_3g_vmem,
    )
    from _s4_v73_kernels_refs import (
        _ref_event_gru,
        _ref_stem_pack_3g_v73,
    )
except ModuleNotFoundError:
    from tests._s4_v73_kernels_common import (
        SEQ_LEN,
        Any,
        _bf16,
        _f32,
        _make_event_gru_params,
        _make_packed_events,
        _make_tiny_cfg,
        _max_abs,
        _rel,
        event_gru_fused_vmem,
        jax,
        jnp,
        lax,
        np,
        stem_pack_3g_vmem,
    )
    from tests._s4_v73_kernels_refs import (
        _ref_event_gru,
        _ref_stem_pack_3g_v73,
    )


def test_b2_split_stem_v73_actor_and_privq_parity_and_zero_init() -> None:
    """Verify Split-Stem Actor (`128+16`) & PrivQ (`128+16+16`) Fwd+Bwd parity & 0.0 zero-init delta."""
    W, B = 128, 14  # Non-multiple of 3 & 12 -> exercises partial SB + tail tiles!
    rng = np.random.default_rng(7340)
    tok_bf = _bf16(jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, 128)).astype(np.float32)))
    priv_bf = _bf16(jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, 16)).astype(np.float32)))
    ext_bf = _bf16(jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, 16)).astype(np.float32)))
    tok_u16 = lax.bitcast_convert_type(tok_bf, jnp.uint16)
    priv_u16 = lax.bitcast_convert_type(priv_bf, jnp.uint16)
    ext_u16 = lax.bitcast_convert_type(ext_bf, jnp.uint16)
    eg_40 = _bf16(jnp.asarray(rng.normal(0.0, 0.4, (24, 40, W)).astype(np.float32)))

    def _run_b2_case(is_priv: bool) -> None:
        cfg = _make_tiny_cfg(W, is_priv=is_priv)
        k_in = 144 if is_priv else 128
        params: dict[str, jax.Array] = {
            "stem.w": jnp.asarray(rng.normal(0.0, 0.08, (W, k_in)).astype(np.float32)),
            "stem.w_ext": jnp.asarray(rng.normal(0.0, 0.08, (W, 16)).astype(np.float32)),
            "stem.pos_emb": jnp.asarray(rng.normal(0.0, 0.1, (SEQ_LEN, W)).astype(np.float32)),
            "stem.gamma": jnp.asarray(rng.normal(1.0, 0.1, (W,)).astype(np.float32)),
        }
        pr_arg = priv_u16 if is_priv else None
        out_v, n_sb, orig_B = stem_pack_3g_vmem(
            params,
            cfg,
            tok_u16,
            eg_40,
            tokens_priv_extra_bf16=pr_arg,
            tokens_ext_bf16=ext_u16,
            align_sb=4,
            interpret=True,
        )
        assert orig_B == B and out_v.shape == (n_sb, 128, W)
        out_r = _ref_stem_pack_3g_v73(
            params, cfg, tok_u16, eg_40, priv_bf16=pr_arg, ext_bf16=ext_u16, align_sb=4
        )
        assert _max_abs(out_v, out_r) == 0.0, (
            f"Split-Stem priv={is_priv} fwd max_abs={_max_abs(out_v, out_r)}"
        )

        dy = _bf16(jnp.asarray(rng.normal(0.0, 0.5, out_v.shape).astype(np.float32)))
        g_v = jax.grad(
            lambda p, e: jnp.sum(
                _f32(
                    stem_pack_3g_vmem(
                        p,
                        cfg,
                        tok_u16,
                        e,
                        tokens_priv_extra_bf16=pr_arg,
                        tokens_ext_bf16=ext_u16,
                        align_sb=4,
                        interpret=True,
                    )[0]
                )
                * _f32(dy)
            ),
            argnums=(0, 1),
        )(params, eg_40)
        g_r = jax.grad(
            lambda p, e: jnp.sum(
                _f32(
                    _ref_stem_pack_3g_v73(
                        p, cfg, tok_u16, e, priv_bf16=pr_arg, ext_bf16=ext_u16, align_sb=4
                    )
                )
                * _f32(dy)
            ),
            argnums=(0, 1),
        )(params, eg_40)

        for k in ("stem.w", "stem.w_ext", "stem.pos_emb", "stem.gamma"):
            rel = _rel(g_r[0][k], g_v[0][k])
            assert rel < 1.5e-2, f"Split-Stem priv={is_priv} grad {k} rel={rel}"
            assert float(jnp.linalg.norm(g_v[0][k])) > 1e-5
        assert _rel(g_r[1][:B, :SEQ_LEN, :], g_v[1][:B, :SEQ_LEN, :]) < 1.5e-2
        assert _max_abs(g_v[1][:, 39, :], jnp.zeros_like(g_v[1][:, 39, :])) == 0.0

        # Gen-0 Zero-Init Exactness: stem.w_ext == 0 with wild ext tokens (std=20) -> 0.0 delta vs wire_v6!
        wild_ext = _bf16(jnp.asarray(rng.normal(0.0, 20.0, (B, SEQ_LEN, 16)).astype(np.float32)))
        p_z = dict(params)
        p_z["stem.w_ext"] = jnp.zeros((W, 16), dtype=jnp.float32)
        out_v6, _, _ = stem_pack_3g_vmem(
            params, cfg, tok_u16, eg_40, tokens_priv_extra_bf16=pr_arg, align_sb=4, interpret=True
        )
        out_v7_z, _, _ = stem_pack_3g_vmem(
            p_z,
            cfg,
            tok_u16,
            eg_40,
            tokens_priv_extra_bf16=pr_arg,
            tokens_ext_bf16=wild_ext,
            align_sb=4,
            interpret=True,
        )
        assert _max_abs(out_v6, out_v7_z) == 0.0, (
            f"Split-Stem priv={is_priv} zero-init delta={_max_abs(out_v6, out_v7_z)}"
        )

    for is_priv in (False, True):
        _run_b2_case(is_priv)

    print("[PASS] B2 Split-Stem Actor (128+16) & PrivQ (128+16+16) Fwd+Bwd parity + 0.0 zero-init")


def test_b3_event_gru_t96_parity_and_zero_pad_invariance() -> None:
    """Verify Event-GRU T=72 & T=96 (384-row scatter + 2-half sub-tiling) parity & 0.0 pad invariance."""
    W, B = 128, 12
    rng = np.random.default_rng(7360)
    eg_p = _make_event_gru_params(W, seed=7361)

    # Include edge lengths {0, 1, 72, 85, 96} to test empty, boundary, and T>72 trajectories!
    lens_96 = np.array([0, 1, 15, 47, 48, 49, 72, 73, 85, 95, 96, 60], dtype=np.int32)
    ev_96 = _make_packed_events(rng, B, 96, lens_96)
    lens_96_j = jnp.asarray(lens_96)
    w_out = jnp.asarray(rng.normal(0.0, 0.5, (B, SEQ_LEN, W)).astype(np.float32))

    # 1. Exact FP32 Fwd + Bwd parity at T=96 under interpret=True (detect_races=True)
    def _eg_loss(
        fn: Any, p: dict[str, jax.Array], ev: jax.Array, ln: jax.Array, fp32: bool
    ) -> tuple[jax.Array, jax.Array]:
        y = fn(p, ev, ln, fp32)
        return jnp.sum(_f32(y) * w_out), y

    (_, ref_32), g_ref_32 = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: _ref_event_gru(pp, e, l, fp32_matmul=f), p, ev_96, lens_96_j, True
        ),
        has_aux=True,
    )(eg_p)
    (_, vmem_32), g_vmem_32 = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: event_gru_fused_vmem(pp, e, l, fp32_matmul=f, interpret=True),
            p,
            ev_96,
            lens_96_j,
            True,
        ),
        has_aux=True,
    )(eg_p)
    assert _max_abs(ref_32, vmem_32) < 1e-4, (
        f"Event-GRU T=96 FP32 fwd max_abs={_max_abs(ref_32, vmem_32)}"
    )
    for k in eg_p:
        rel = _rel(g_ref_32[k], g_vmem_32[k])
        assert rel < 1e-4, f"Event-GRU T=96 FP32 grad {k} rel={rel}"
        assert float(jnp.linalg.norm(g_vmem_32[k])) > 1e-5

    # 2. Production BF16 Fwd + Bwd parity at T=96
    (_, ref_bf), g_ref_bf = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: _ref_event_gru(pp, e, l, fp32_matmul=f), p, ev_96, lens_96_j, False
        ),
        has_aux=True,
    )(eg_p)
    (_, vmem_bf), g_vmem_bf = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: event_gru_fused_vmem(pp, e, l, fp32_matmul=f, interpret=True),
            p,
            ev_96,
            lens_96_j,
            False,
        ),
        has_aux=True,
    )(eg_p)
    assert _rel(ref_bf, vmem_bf) < 1.5e-2, f"Event-GRU T=96 BF16 fwd rel={_rel(ref_bf, vmem_bf)}"
    for k in eg_p:
        rel = _rel(g_ref_bf[k], g_vmem_bf[k])
        assert rel < 1.5e-2, f"Event-GRU T=96 BF16 grad {k} rel={rel}"

    # 3. Exact 0.0 bit-identical invariance when ev_len <= 72 is zero-padded from T=72 to T=96!
    lens_72 = np.array([0, 1, 7, 24, 35, 48, 63, 71, 72, 12, 55, 72], dtype=np.int32)
    ev_72 = _make_packed_events(rng, B, 72, lens_72)
    ev_72_pad96 = jnp.pad(ev_72, ((0, 0), (0, 24)), constant_values=jnp.uint32(0))
    lens_72_j = jnp.asarray(lens_72)

    (_, out_72_ref), g_72_ref = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: _ref_event_gru(pp, e, l, fp32_matmul=f), p, ev_72, lens_72_j, False
        ),
        has_aux=True,
    )(eg_p)
    (_, out_72), g_72_vm = jax.value_and_grad(
        lambda p: _eg_loss(
            lambda pp, e, l, f: event_gru_fused_vmem(pp, e, l, fp32_matmul=f, interpret=True),
            p,
            ev_72,
            lens_72_j,
            False,
        ),
        has_aux=True,
    )(eg_p)
    assert _rel(out_72_ref, out_72) < 1.5e-2
    for k in eg_p:
        assert _rel(g_72_ref[k], g_72_vm[k]) < 1.5e-2

    out_96_from_72 = event_gru_fused_vmem(
        eg_p, ev_72_pad96, lens_72_j, fp32_matmul=False, interpret=True
    )
    assert _max_abs(out_72, out_96_from_72) == 0.0, (
        f"Event-GRU T=72 vs zero-padded T=96 delta={_max_abs(out_72, out_96_from_72)}"
    )

    print("[PASS] B3 Event-GRU T=72 & T=96 Fwd+Bwd parity + 0.0 zero-pad invariance")
