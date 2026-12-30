from __future__ import annotations

try:
    from _stem_pack_3g_packed_common import (
        S3_NUM_PERMS,
        _bf16_bits,
        _f32_to_bf16_u16,
        _f32_to_u32,
        compose_perm_id,
        invert_perm_id,
        jax,
        jnp,
        lax,
        np,
        permute_tok_pub,
        permute_tok_pub_packed,
        sanitize_tok_pub_s3,
        sanitize_tok_pub_s3_packed,
        unpack_tok_pub_packed_jax,
    )
    from _stem_pack_3g_packed_luts import (
        _REF_RECENCY_STEP_LUT,
        _REF_RECENCY_TURN_LUT,
    )
    from _stem_pack_3g_packed_refs import _make_synthetic_packed_and_ref
except ModuleNotFoundError:
    from tests._stem_pack_3g_packed_common import (
        S3_NUM_PERMS,
        _bf16_bits,
        _f32_to_bf16_u16,
        _f32_to_u32,
        compose_perm_id,
        invert_perm_id,
        jax,
        jnp,
        lax,
        np,
        permute_tok_pub,
        permute_tok_pub_packed,
        sanitize_tok_pub_s3,
        sanitize_tok_pub_s3_packed,
        unpack_tok_pub_packed_jax,
    )
    from tests._stem_pack_3g_packed_luts import (
        _REF_RECENCY_STEP_LUT,
        _REF_RECENCY_TURN_LUT,
    )
    from tests._stem_pack_3g_packed_refs import _make_synthetic_packed_and_ref


def test_1_unpack_exhaustive_domain() -> None:
    """Exhaustively verify all 128 cols, LUTs, col63, Dama modes, memset(0), and S3 Traps."""
    unpack_jit = jax.jit(unpack_tok_pub_packed_jax, static_argnames=("s3_zero_suited_green",))

    # 1a. Random batch covering all 128 columns + memset(0) lane + all 3 col112 storage modes.
    for label, wd, w0 in (
        ("both_d0_and_dense", True, True),
        ("d0_only", False, True),
        ("dense_only", True, False),
    ):
        tile, meta, ref_u16 = _make_synthetic_packed_and_ref(
            12,
            seed=100 + int(wd) * 10 + int(w0),
            zero_lanes=(3, 11),
            write_dense_c112=wd,
            write_d0_c112=w0,
        )
        got = unpack_jit(jnp.asarray(tile), jnp.asarray(meta))
        got_u16 = _bf16_bits(got)
        assert np.array_equal(got_u16, ref_u16), (
            f"unpack mismatch ({label}): diff count={int(np.sum(got_u16 != ref_u16))}"
        )
        # Always-zero tile cols {109, 110, 111, 126, 127} and memset(0) lanes.
        assert np.all(got_u16[:, :34, [109, 110, 111, 126, 127]] == 0)
        assert np.all(got_u16[[3, 11]] == 0)

    # 1b. Dense col112 with >16 active rows (all 34 rows populated).
    tile34 = np.zeros((1, 384), dtype=np.uint32)
    meta34 = jnp.zeros((1, 5, 128), dtype=jnp.bfloat16)
    expected_112 = np.array([_f32_to_bf16_u16((r + 1) / 35.0) for r in range(34)], dtype=np.uint16)
    for i in range(17):
        tile34[0, 256 + 104 + i] = np.uint32(
            int(expected_112[2 * i]) | (int(expected_112[2 * i + 1]) << 16)
        )
    got34 = _bf16_bits(unpack_jit(jnp.asarray(tile34), meta34))
    assert np.array_equal(got34[0, :34, 112], expected_112)

    # 1c. Exhaustive Turn-recency LUT (0..31) & Step-recency LUT (0..255): 0 ULP across ALL ages!
    tile_lut = np.zeros((9, 384), dtype=np.uint32)
    meta_lut = jnp.zeros((9, 5, 128), dtype=jnp.bfloat16)
    for age in range(32):
        tile_lut[0, 128 + 64 + age] = np.uint32(age + 1)  # w6 col30
    for age in range(256):
        b_i, r_i = divmod(age, 32)
        tile_lut[b_i, 128 + 96 + r_i] = np.uint32((age + 1) << 12)  # w7 col60
    got_lut = _bf16_bits(unpack_jit(jnp.asarray(tile_lut), meta_lut))
    assert np.array_equal(got_lut[0, :32, 30], np.asarray(_REF_RECENCY_TURN_LUT, dtype=np.uint16))
    got_step = got_lut[:8, :32, 60].reshape(256)
    assert np.array_equal(got_step, np.asarray(_REF_RECENCY_STEP_LUT, dtype=np.uint16))

    # 1d. Exhaustive col63 u * inv_du over diverse (u, du) including clamps & zero.
    tile_63 = np.zeros((16, 384), dtype=np.uint32)
    meta_63 = jnp.zeros((16, 5, 128), dtype=jnp.bfloat16)
    du_vals = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 37, 48, 64, 127, 255]
    ref_63 = np.zeros((16, 32), dtype=np.uint16)
    for b_i, du in enumerate(du_vals):
        tile_63[b_i, 256 + 100] = np.uint32(_f32_to_u32(float(np.float32(1.0) / np.float32(du))))
        for r in range(32):
            u = (r * 7 + b_i * 3) % 256
            tile_63[b_i, r] = np.uint32(1 | (u << 4))
            ref_63[b_i, r] = _f32_to_bf16_u16(min(1.5, float(np.float32(u) / np.float32(du))))
    got_63 = _bf16_bits(unpack_jit(jnp.asarray(tile_63), meta_63))
    assert np.array_equal(got_63[:, :32, 63], ref_63)

    # 1e. s3_zero_suited_green + sanitize_tok_pub_s3_packed == sanitize_tok_pub_s3(unpack(...)).
    tile_s3, meta_s3, _ = _make_synthetic_packed_and_ref(8, seed=77, zero_lanes=(5,))
    unp_raw = unpack_jit(jnp.asarray(tile_s3), jnp.asarray(meta_s3))
    san_ref = sanitize_tok_pub_s3(unp_raw)
    meta_san = sanitize_tok_pub_s3_packed(jnp.asarray(meta_s3))
    san_packed = unpack_jit(jnp.asarray(tile_s3), meta_san, s3_zero_suited_green=True)
    assert np.array_equal(_bf16_bits(san_packed), _bf16_bits(san_ref))
    # Verify Hatsu (row 32) col95 is preserved on valid games and zero on memset(0) lane 5.
    assert np.all(_bf16_bits(san_packed)[[0, 1, 2, 3, 4, 6, 7], 32, 95] == 0x3F80)
    assert int(_bf16_bits(san_packed)[5, 32, 95]) == 0
    assert np.all(_bf16_bits(san_packed)[:, :27, 95] == 0)
    print(
        "[PASS] Test 1: Pure-JAX unpacker exhaustive 128-col domain, LUTs (0-ULP), Dama, S3 Traps"
    )


def test_2_s3_permute_packed_parity() -> None:
    """Verify `permute_tok_pub_packed` 0-ULP parity across all 6 S_3 perms (scalar & batched)."""
    unpack_jit = jax.jit(unpack_tok_pub_packed_jax)
    perm_packed_jit = jax.jit(permute_tok_pub_packed)
    perm_unp_jit = jax.jit(permute_tok_pub, static_argnames=("preserve_green_mask",))

    tile_np, meta_np, _ = _make_synthetic_packed_and_ref(12, seed=2026, zero_lanes=(4,))
    tile_j = jnp.asarray(tile_np)
    meta_j = jnp.asarray(meta_np)
    meta_u16 = lax.bitcast_convert_type(meta_j, jnp.uint16)
    unp = unpack_jit(tile_j, meta_j)

    # Scalar perm_idx in 0..5 + uint16 meta dtype preservation + inverse law.
    for p in range(S3_NUM_PERMS):
        p_j = jnp.int32(p)
        tp, mp = perm_packed_jit(tile_j, meta_j, p_j)
        got = unpack_jit(tp, mp)
        ref = perm_unp_jit(unp, p_j, preserve_green_mask=True)
        assert np.array_equal(_bf16_bits(got), _bf16_bits(ref)), f"S3 scalar perm {p} mismatch"

        tp_u16, mp_u16 = perm_packed_jit(tile_j, meta_u16, p_j)
        assert mp_u16.dtype == jnp.uint16
        assert np.array_equal(np.asarray(tp_u16), np.asarray(tp))
        assert np.array_equal(np.asarray(mp_u16), _bf16_bits(mp))

        # Group inverse law: apply(p^{-1}, apply(p, x)) == x (0-ULP on unpacked output).
        p_inv = invert_perm_id(p_j)
        t_back, m_back = perm_packed_jit(tp, mp, p_inv)
        assert np.array_equal(_bf16_bits(unpack_jit(t_back, m_back)), _bf16_bits(unp))

    # Batched per-sample perm_idx [B] + group composition law.
    p1 = jnp.asarray([0, 1, 2, 3, 4, 5, 3, 4, 5, 1, 2, 0], dtype=jnp.int32)
    p2 = jnp.asarray([5, 3, 4, 2, 1, 0, 4, 3, 2, 5, 0, 1], dtype=jnp.int32)
    tp_b, mp_b = perm_packed_jit(tile_j, meta_j, p1)
    got_b = unpack_jit(tp_b, mp_b)
    ref_b = perm_unp_jit(unp, p1, preserve_green_mask=True)
    assert np.array_equal(_bf16_bits(got_b), _bf16_bits(ref_b)), "S3 batched perm mismatch"

    tp_comp, mp_comp = perm_packed_jit(tp_b, mp_b, p2)
    tp_dir, mp_dir = perm_packed_jit(tile_j, meta_j, compose_perm_id(p2, p1))
    assert np.array_equal(
        _bf16_bits(unpack_jit(tp_comp, mp_comp)),
        _bf16_bits(unpack_jit(tp_dir, mp_dir)),
    )
    print(
        "[PASS] Test 2: permute_tok_pub_packed 6-perm S_3 0-ULP parity (scalar, batched, inverse, compose)"
    )
