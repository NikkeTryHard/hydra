from __future__ import annotations

from ._h3_s3_common import (
    GREEN_COL_IDX,
    GREEN_FACES,
    LEGACY_V5_PUBLIC_WIRE_WIDTH,
    MELD_KIND_COLS,
    MELD_SUIT_COLS,
    PRIV_EXTRA_COLS,
    PUBLIC_WIRE_WIDTH,
    S3_ACTION_ID_LUT,
    S3_COMPOSE,
    S3_DESC_FACE_LUT,
    S3_GREEN_MASK_34,
    S3_INV_PERM_IDS,
    S3_INV_PERMS,
    S3_MELD_SUIT_IDX_LUT,
    S3_MELD_SUIT_LUT,
    S3_NUM_PERMS,
    S3_PERMS,
    S3_TILE37_GATHER,
    S3_TILE37_LUT,
    S3_TOKEN39_GATHER,
    SEQ_LEN,
    SUIT_DISC_COL_START,
    TOK_EXT_COLS_V73,
    Any,
    build_edge_type_39x39,
    compose_perm_id,
    importlib,
    invert_perm_id,
    jax,
    jnp,
    np,
    permute_b1_cd1,
    permute_b2_mask_u32,
    permute_priv_extra,
    permute_tok_ext,
    permute_tok_pub,
    unpack_b2_bits,
)


def _pack_pub_event(
    rel_seat: int,
    kind: int,
    tile37: int,
    post_riichi: int = 0,
    turn_bucket: int = 0,
    meld_lo: int = 0,
    reserved: int = 0,
) -> np.uint32:
    """Pack a `PublicEventV72` bitfield matching `token_wire_v72.hpp:60-68`."""
    word = (
        (rel_seat & 0x3)
        | ((kind & 0xF) << 2)
        | ((tile37 & 0x3F) << 6)
        | ((post_riichi & 0x1) << 12)
        | ((turn_bucket & 0x7) << 13)
        | ((meld_lo & 0x3F) << 16)
        | ((reserved & 0x3FF) << 22)
    )
    return np.uint32(word)


def _tile37_to_face_np(tile37: np.ndarray) -> np.ndarray:
    face = np.where(tile37 < 34, tile37, -1)
    face = np.where(tile37 == 34, 4, face)
    face = np.where(tile37 == 35, 13, face)
    face = np.where(tile37 == 36, 22, face)
    return face


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rb = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return np.ascontiguousarray(((u32 + rb) >> np.uint32(16)).astype(np.uint16))


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    u32 = arr_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _bit_equal(a: jax.Array | np.ndarray, b: jax.Array | np.ndarray) -> bool:
    """Exact bit-for-bit equality check across BF16, FP32, and integer arrays."""
    na = np.asarray(a)
    nb = np.asarray(b)
    if na.shape != nb.shape or na.dtype != nb.dtype:
        return False
    if na.dtype == np.dtype(jnp.bfloat16):
        return bool(
            np.array_equal(
                np.ascontiguousarray(na).view(np.uint16),
                np.ascontiguousarray(nb).view(np.uint16),
            )
        )
    if na.dtype == np.float32:
        return bool(
            np.array_equal(
                np.ascontiguousarray(na).view(np.uint32),
                np.ascontiguousarray(nb).view(np.uint32),
            )
        )
    return bool(np.array_equal(na, nb))


def _popcount_u32(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.uint32)
    v = v - ((v >> np.uint32(1)) & np.uint32(0x55555555))
    v = (v & np.uint32(0x33333333)) + ((v >> np.uint32(2)) & np.uint32(0x33333333))
    return (((v + (v >> np.uint32(4))) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> (
        np.uint32(24)
    )


def _import_mahcu_tpu_ext() -> Any:
    return importlib.import_module("_mahcu_tpu_ext")


def test_static_tables_and_group_axioms() -> None:
    """Verify table shapes/dtypes, S_3 group axioms, and 39x39 graph-edge equivariance."""
    expected_perms = np.array(
        [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]],
        dtype=np.int32,
    )
    assert S3_PERMS.shape == (6, 3) and S3_PERMS.dtype == jnp.int32
    assert S3_INV_PERMS.shape == (6, 3) and S3_INV_PERMS.dtype == jnp.int32
    assert S3_INV_PERM_IDS.shape == (6,) and S3_INV_PERM_IDS.dtype == jnp.int32
    assert S3_COMPOSE.shape == (6, 6) and S3_COMPOSE.dtype == jnp.int32
    assert S3_TOKEN39_GATHER.shape == (6, 39) and S3_TOKEN39_GATHER.dtype == jnp.int32
    assert S3_TILE37_GATHER.shape == (6, 37) and S3_TILE37_GATHER.dtype == jnp.int32
    assert S3_TILE37_LUT.shape == (6, 64) and S3_TILE37_LUT.dtype == jnp.uint32
    assert S3_DESC_FACE_LUT.shape == (6, 64) and S3_DESC_FACE_LUT.dtype == jnp.int32
    assert S3_ACTION_ID_LUT.shape == (6, 128) and S3_ACTION_ID_LUT.dtype == jnp.int32
    assert S3_MELD_SUIT_IDX_LUT.shape == (6, 4) and S3_MELD_SUIT_IDX_LUT.dtype == jnp.int32
    assert S3_MELD_SUIT_LUT.shape == (6, 4) and S3_MELD_SUIT_LUT.dtype == jnp.float32
    assert S3_GREEN_MASK_34.shape == (34,) and S3_GREEN_MASK_34.dtype == jnp.float32
    assert np.array_equal(np.asarray(S3_PERMS), expected_perms)

    # Exact inverses and group associativity over all 6^3 = 216 triples.
    for p in range(S3_NUM_PERMS):
        inv_p = int(invert_perm_id(p))
        assert int(compose_perm_id(inv_p, p)) == 0
        assert int(compose_perm_id(p, inv_p)) == 0
        for s in range(3):
            assert int(S3_INV_PERMS[p, int(S3_PERMS[p, s])]) == s
            assert int(S3_PERMS[p, int(S3_INV_PERMS[p, s])]) == s
        for p2 in range(S3_NUM_PERMS):
            for p3 in range(S3_NUM_PERMS):
                lhs = int(compose_perm_id(p3, compose_perm_id(p2, p)))
                rhs = int(compose_perm_id(compose_perm_id(p3, p2), p))
                assert lhs == rhs

    # Verify the 39x39 Graph-Bias edge matrix is strictly S_3-equivariant.
    edge39 = build_edge_type_39x39()
    for p in range(S3_NUM_PERMS):
        g = np.asarray(S3_TOKEN39_GATHER[p], dtype=np.int32)
        assert np.array_equal(edge39[np.ix_(g, g)], edge39), f"Graph edge matrix not S3-inv p={p}"


def _build_synthetic_tok_pub(rng: np.random.Generator, B: int, cols: int) -> np.ndarray:
    """Construct synthetic tok_pub [B, 39, cols] covering Trap #2, Trap #3, and col 95."""
    tok = rng.normal(0.0, 0.5, size=(B, SEQ_LEN, cols)).astype(np.float32)

    # Stamp canonical green mask on col 95 for rows 0..33 on active lanes [0..B-2].
    tok[:, :34, GREEN_COL_IDX] = 0.0
    for gf in GREEN_FACES:
        tok[:-1, gf, GREEN_COL_IDX] = 1.0

    # Trap #2: distinct per-suit discard fractions in rows 34..37, cols 45..48.
    for b in range(B - 1):
        for rel in range(4):
            raw = rng.integers(1, 9, size=(4,)).astype(np.float32)
            tok[b, 34 + rel, SUIT_DISC_COL_START : SUIT_DISC_COL_START + 4] = raw / np.sum(raw)

    # Trap #3: mix empty melds (0.0), Man (0/3), Pin (1/3), Sou (2/3), and Honor (1.0)
    # across all 4 seats (rows 34..37) and all 4 meld slots (cols {65/66, 71/72, 77/78, 83/84}).
    kind_choices = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    suit_choices = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32)
    for b in range(B - 1):
        for rel in range(4):
            row = 34 + rel
            # Guarantee every meld type appears deterministically in batch 0.
            for m in range(4):
                ck = MELD_KIND_COLS[m]
                cs = MELD_SUIT_COLS[m]
                if b == 0 and rel == 0:
                    # Empty, Man, Pin, Honor
                    kinds = (0.0, 0.25, 0.50, 1.0)
                    suits = (0.0, 0.0, 1.0 / 3.0, 1.0)
                    tok[b, row, ck] = kinds[m]
                    tok[b, row, cs] = suits[m]
                elif b == 0 and rel == 1:
                    # Sou, Empty, Honor, Man
                    kinds = (0.75, 0.0, 0.50, 0.25)
                    suits = (2.0 / 3.0, 0.0, 1.0, 0.0)
                    tok[b, row, ck] = kinds[m]
                    tok[b, row, cs] = suits[m]
                else:
                    k_idx = int(rng.integers(0, len(kind_choices)))
                    tok[b, row, ck] = kind_choices[k_idx]
                    if k_idx == 0:
                        tok[b, row, cs] = 0.0
                    else:
                        tok[b, row, cs] = suit_choices[int(rng.integers(0, len(suit_choices)))]

    # Make the final lane [B-1] an exact zero-padded lane to verify zero-pad preservation.
    tok[-1, :, :] = 0.0
    return tok


def test_synthetic_tok_pub_all_traps_and_dtypes() -> None:
    """Verify tok_pub across C in {112, 128}, BF16/U16/F32, Trap #2, Trap #3, and col 95."""
    rng = np.random.default_rng(202601)
    B = 4
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)

    for cols in (PUBLIC_WIRE_WIDTH, LEGACY_V5_PUBLIC_WIRE_WIDTH):
        tok_f32 = _build_synthetic_tok_pub(rng, B, cols)
        variants: list[tuple[str, jax.Array]] = [
            ("bf16", jnp.asarray(tok_f32, dtype=jnp.bfloat16)),
            ("u16", jnp.asarray(_f32_to_bf16_u16(tok_f32), dtype=jnp.uint16)),
            ("f32", jnp.asarray(tok_f32, dtype=jnp.float32)),
        ]
        for dt_name, tok in variants:
            for preserve_green in (True, False):
                # 1. p == 0 is bit-for-bit identical.
                out0 = permute_tok_pub(tok, 0, preserve_green_mask=preserve_green)
                assert _bit_equal(out0, tok), f"tok_pub C={cols} {dt_name} p=0 not bit-identical"

                # 2. Exact inverse across all 6 permutations + Trap #2/#3/col 95 checks.
                for p in range(S3_NUM_PERMS):
                    inv_p = int(invert_perm_id(p))
                    y = permute_tok_pub(tok, p, preserve_green_mask=preserve_green)
                    rt = permute_tok_pub(y, inv_p, preserve_green_mask=preserve_green)
                    assert _bit_equal(rt, tok), (
                        f"tok_pub C={cols} {dt_name} green={preserve_green} p={p} round-trip failed"
                    )

                    y_f = (
                        _bf16_u16_to_f32(np.asarray(y))
                        if dt_name == "u16"
                        else np.asarray(y, dtype=np.float32)
                    )
                    x_f = (
                        _bf16_u16_to_f32(np.asarray(tok))
                        if dt_name == "u16"
                        else np.asarray(tok, dtype=np.float32)
                    )

                    # Zero-padded final lane must remain strictly all zeros.
                    assert float(np.max(np.abs(y_f[-1]))) == 0.0

                    # Honors (27..33) and match row (38) remain bit-identical.
                    assert np.array_equal(y_f[:, 27:34, :], x_f[:, 27:34, :])
                    assert np.array_equal(y_f[:, 38, :], x_f[:, 38, :])

                    # Col 95 (is_green_face) behavior under both modes.
                    if preserve_green:
                        expected_g = np.asarray(S3_GREEN_MASK_34, dtype=np.float32)
                        for b in range(B - 1):
                            assert np.array_equal(y_f[b, :34, GREEN_COL_IDX], expected_g)
                    else:
                        new_sou = int(perms_np[p, 2])
                        exp_moved = np.zeros((34,), dtype=np.float32)
                        for r in (1, 2, 3, 5, 7):
                            exp_moved[new_sou * 9 + r] = 1.0
                        exp_moved[32] = 1.0
                        for b in range(B - 1):
                            assert np.array_equal(y_f[b, :34, GREEN_COL_IDX], exp_moved)

                    # Trap #2: suit_disc_cnt cols 45..47 remap per S3_PERMS[p]; col 48 fixed.
                    for old_s in range(3):
                        new_s = int(perms_np[p, old_s])
                        assert np.array_equal(
                            y_f[:, 34:38, SUIT_DISC_COL_START + new_s],
                            x_f[:, 34:38, SUIT_DISC_COL_START + old_s],
                        )
                    assert np.array_equal(
                        y_f[:, 34:38, SUIT_DISC_COL_START + 3],
                        x_f[:, 34:38, SUIT_DISC_COL_START + 3],
                    )

                    # Trap #3: meld suit cols {66, 72, 78, 84} remap ONLY on present suited melds.
                    for ck, cs in zip(MELD_KIND_COLS, MELD_SUIT_COLS):
                        for b in range(B - 1):
                            for row in range(34, 38):
                                kv = float(x_f[b, row, ck])
                                sv_in = float(x_f[b, row, cs])
                                sv_out = float(y_f[b, row, cs])
                                if kv <= 0.0:
                                    # Empty meld must never be corrupted to 1/3 or 2/3.
                                    assert sv_out == 0.0, f"Empty meld corrupted at p={p}: {sv_out}"
                                else:
                                    old_s = round(sv_in * 3.0)
                                    if old_s == 3:
                                        assert sv_out == 1.0, f"Honor meld corrupted at p={p}"
                                    else:
                                        new_s = int(perms_np[p, old_s])
                                        assert round(sv_out * 3.0) == new_s, (
                                            f"Suited meld mismatch p={p}: {old_s}->{new_s}, "
                                            f"got {sv_out}"
                                        )

                # 3. Full 36-pair group closure apply(p2, apply(p1, x)) == apply(p2 o p1, x).
                for p1 in range(S3_NUM_PERMS):
                    y1 = permute_tok_pub(tok, p1, preserve_green_mask=preserve_green)
                    for p2 in range(S3_NUM_PERMS):
                        y21 = permute_tok_pub(y1, p2, preserve_green_mask=preserve_green)
                        q = int(compose_perm_id(p2, p1))
                        yq = permute_tok_pub(tok, q, preserve_green_mask=preserve_green)
                        assert _bit_equal(y21, yq), (
                            f"tok_pub closure failed C={cols} {dt_name} green={preserve_green} "
                            f"p1={p1} p2={p2} q={q}"
                        )


def test_synthetic_tok_ext_priv_extra_b1_b2() -> None:
    """Verify tok_ext, priv_extra, b1_cd1_u8, and b2_u32 across all 6 perms & 36 closures."""
    rng = np.random.default_rng(202602)
    B = 5
    perms_np = np.asarray(S3_PERMS, dtype=np.int32)

    tok_ext_f32 = rng.normal(0.0, 1.0, size=(B, SEQ_LEN, TOK_EXT_COLS_V73)).astype(np.float32)
    priv_ex_f32 = rng.normal(0.0, 1.0, size=(B, SEQ_LEN, PRIV_EXTRA_COLS)).astype(np.float32)
    tok_ext_bf = jnp.asarray(tok_ext_f32, dtype=jnp.bfloat16)
    tok_ext_u16 = jnp.asarray(_f32_to_bf16_u16(tok_ext_f32), dtype=jnp.uint16)
    priv_ex_bf = jnp.asarray(priv_ex_f32, dtype=jnp.bfloat16)
    priv_ex_u16 = jnp.asarray(_f32_to_bf16_u16(priv_ex_f32), dtype=jnp.uint16)

    # b1_cd1_u8: realistic counts in 0..4 on black tiles 0..33 and 0..1 on red fives 34..36.
    b1_np = np.zeros((B, 4, 37), dtype=np.uint8)
    b1_np[:, :, :34] = rng.integers(0, 5, size=(B, 4, 34), dtype=np.uint8)
    b1_np[:, :, 34:37] = rng.integers(0, 2, size=(B, 4, 3), dtype=np.uint8)
    b1 = jnp.asarray(b1_np, dtype=jnp.uint8)

    # b2_u32: pack distinct 9-bit patterns in man/pin/sou, honors 27..31 in lo, and bits 32..33 +
    # sentinel upper bits in hi.
    b2_np = np.zeros((B, 3, 2), dtype=np.uint32)
    b2_np[:, :, 0] = rng.integers(0, 1 << 32, size=(B, 3), dtype=np.uint64).astype(np.uint32)
    b2_np[:, :, 1] = rng.integers(0, 4, size=(B, 3), dtype=np.uint32) | np.uint32(0xA5000000)
    # Guarantee explicit single-bit patterns for 1m (bit 0), 9p (bit 17), 5s (bit 22), East (27),
    # Haku (31), Hatsu (hi bit 0), Chun (hi bit 1).
    b2_np[0, 0, 0] = np.uint32((1 << 0) | (1 << 17) | (1 << 22) | (1 << 27) | (1 << 31))
    b2_np[0, 0, 1] = np.uint32(0x3)
    b2 = jnp.asarray(b2_np, dtype=jnp.uint32)
    b2_unpacked_ref = np.asarray(unpack_b2_bits(b2), dtype=np.float32)

    for fn, arr in (
        (permute_tok_ext, tok_ext_bf),
        (permute_tok_ext, tok_ext_u16),
        (permute_priv_extra, priv_ex_bf),
        (permute_priv_extra, priv_ex_u16),
        (permute_b1_cd1, b1),
        (permute_b2_mask_u32, b2),
    ):
        assert _bit_equal(fn(arr, 0), arr), f"{fn.__name__} p=0 identity failed"
        for p in range(S3_NUM_PERMS):
            inv_p = int(invert_perm_id(p))
            y = fn(arr, p)
            assert _bit_equal(fn(y, inv_p), arr), f"{fn.__name__} p={p} inverse failed"
        for p1 in range(S3_NUM_PERMS):
            y1 = fn(arr, p1)
            for p2 in range(S3_NUM_PERMS):
                q = int(compose_perm_id(p2, p1))
                assert _bit_equal(fn(y1, p2), fn(arr, q)), f"{fn.__name__} closure {p1},{p2}"

    # Verify exact semantic mapping for b1_cd1_u8 and b2_u32.
    for p in range(S3_NUM_PERMS):
        b1_p = np.asarray(permute_b1_cd1(b1, p))
        assert np.array_equal(b1_p[:, :, 27:34], b1_np[:, :, 27:34])
        assert np.array_equal(np.sum(b1_p, axis=-1), np.sum(b1_np, axis=-1))
        for old_s in range(3):
            new_s = int(perms_np[p, old_s])
            assert np.array_equal(b1_p[:, :, 34 + new_s], b1_np[:, :, 34 + old_s])
            assert np.array_equal(
                b1_p[:, :, new_s * 9 : (new_s + 1) * 9],
                b1_np[:, :, old_s * 9 : (old_s + 1) * 9],
            )

        b2_p = permute_b2_mask_u32(b2, p)
        b2_p_np = np.asarray(b2_p)
        # Upper bits 27..31 of lo and all 32 bits of hi must be bit-for-bit untouched.
        assert np.array_equal(
            b2_p_np[:, :, 0] & np.uint32(0xF8000000),
            b2_np[:, :, 0] & np.uint32(0xF8000000),
        )
        assert np.array_equal(b2_p_np[:, :, 1], b2_np[:, :, 1])
        # Exact popcount conservation on lo and hi.
        assert np.array_equal(_popcount_u32(b2_p_np[:, :, 0]), _popcount_u32(b2_np[:, :, 0]))
        # Exact equivariance with rl_loss.unpack_b2_bits!
        gather34 = np.asarray(S3_TOKEN39_GATHER[p, :34], dtype=np.int32)
        assert np.array_equal(np.asarray(unpack_b2_bits(b2_p)), b2_unpacked_ref[:, :, gather34])
