from __future__ import annotations

try:
    from _stem_pack_3g_packed_common import (
        _W1_BINARY_COLS,
        _W2_BINARY_COLS,
        GREEN_FACES,
        _bf16_bits,
        _f32_to_bf16_u16,
        _f32_to_u32,
        jnp,
        np,
    )
    from _stem_pack_3g_packed_luts import (
        _REF_RECENCY_STEP_LUT,
        _REF_RECENCY_TURN_LUT,
    )
except ModuleNotFoundError:
    from tests._stem_pack_3g_packed_common import (
        _W1_BINARY_COLS,
        _W2_BINARY_COLS,
        GREEN_FACES,
        _bf16_bits,
        _f32_to_bf16_u16,
        _f32_to_u32,
        jnp,
        np,
    )
    from tests._stem_pack_3g_packed_luts import (
        _REF_RECENCY_STEP_LUT,
        _REF_RECENCY_TURN_LUT,
    )


def _make_synthetic_packed_and_ref(
    B: int,
    *,
    seed: int = 145,
    zero_lanes: tuple[int, ...] = (),
    write_dense_c112: bool = True,
    write_d0_c112: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic random `TokPubPacked` `(tile_u32 [B,384], meta_bf16 [B,5,128])` + exact `ref_u16 [B,39,128]`."""
    rng = np.random.default_rng(seed)
    tile = np.zeros((B, 384), dtype=np.uint32)
    meta_f = np.zeros((B, 5, 128), dtype=np.float32)
    ref_u16 = np.zeros((B, 39, 128), dtype=np.uint16)

    suji_levels = (0.0, 0.15, 0.25, 0.5, 1.0)
    green_set = set(GREEN_FACES)
    zero_set = set(zero_lanes)

    for b in range(B):
        if b in zero_set:
            continue

        # Realistic seat rows 0..3 (34..37) + match row 4 (38) exercising Traps #2/#3.
        meta_f[b] = rng.normal(0.0, 0.3, (5, 128)).astype(np.float32)
        for s_i in range(4):
            disc = rng.uniform(0.0, 1.0, (3,)).astype(np.float32)
            meta_f[b, s_i, 45:48] = disc
            for m_i in range(4):
                c_kind = 65 + m_i * 6
                c_suit = 66 + m_i * 6
                mode = int(rng.integers(0, 5))
                if mode == 0:
                    meta_f[b, s_i, c_kind] = 0.0
                    meta_f[b, s_i, c_suit] = 0.0
                else:
                    meta_f[b, s_i, c_kind] = float(mode) * 0.25
                    suit_i = int(rng.integers(0, 4))
                    meta_f[b, s_i, c_suit] = float(suit_i) / 3.0

        du = int(rng.integers(1, 48))
        inv_du = np.float32(1.0) / np.float32(du)
        tile[b, 256 + 100] = np.uint32(_f32_to_u32(float(inv_du)))

        # Pack tile rows 0..33 word-by-word and build independent ground-truth reference.
        for r in range(34):
            seen = int(rng.integers(0, 5))
            uke = int(rng.integers(0, 80)) if rng.random() < 0.6 else 0
            c18 = int(rng.integers(0, 8))
            c16 = int(rng.integers(0, 2))
            c22 = int(rng.integers(0, 2))
            c91, c92, c93 = (int(rng.integers(0, 2)) for _ in range(3))
            c0 = int(rng.integers(0, 5))
            c7 = int(rng.integers(0, 6))
            c8 = int(rng.integers(0, 5))
            c9 = int(rng.integers(0, 3))
            c1 = int(rng.integers(0, 2))

            w0 = (
                1
                | (seen << 1)
                | (uke << 4)
                | (c18 << 12)
                | (c16 << 15)
                | (c22 << 16)
                | (c91 << 17)
                | (c92 << 18)
                | (c93 << 19)
                | (c0 << 20)
                | (c7 << 23)
                | (c8 << 26)
                | (c9 << 29)
                | (c1 << 31)
            )
            w1 = int(rng.integers(0, 1 << 32, dtype=np.uint64))

            w2_flags = int(rng.integers(0, 1 << 15))
            c19, c20, c21 = (int(rng.integers(0, 8)) for _ in range(3))
            c25 = int(rng.integers(0, 17))
            c99 = int(rng.integers(0, 5))
            w2 = w2_flags | (c19 << 15) | (c20 << 18) | (c21 << 21) | (c25 << 24) | (c99 << 29)

            c29, c35, c41 = (int(rng.integers(0, 3)) for _ in range(3))
            c46_49 = [int(rng.integers(0, 5)) for _ in range(4)]
            c64_66 = [int(rng.integers(0, 5)) for _ in range(3)]
            c103 = int(rng.integers(0, 4))
            c107 = int(rng.integers(0, 3))
            w3 = (
                c29
                | (c35 << 2)
                | (c41 << 4)
                | (c46_49[0] << 6)
                | (c46_49[1] << 9)
                | (c46_49[2] << 12)
                | (c46_49[3] << 15)
                | (c64_66[0] << 18)
                | (c64_66[1] << 21)
                | (c64_66[2] << 24)
                | (c103 << 27)
                | (c107 << 29)
            )

            c70_75 = [int(rng.integers(0, 5)) for _ in range(6)]
            c79_83 = [int(rng.integers(0, 5)) for _ in range(3)]
            c62 = int(rng.integers(0, 17))
            w4 = (
                c70_75[0]
                | (c70_75[1] << 3)
                | (c70_75[2] << 6)
                | (c70_75[3] << 9)
                | (c70_75[4] << 12)
                | (c70_75[5] << 15)
                | (c79_83[0] << 18)
                | (c79_83[1] << 21)
                | (c79_83[2] << 24)
                | (c62 << 27)
            )

            c_r18 = [int(rng.integers(0, 19)) for _ in range(6)]
            c120 = int(rng.integers(0, 4))
            w5 = (
                c_r18[0]
                | (c_r18[1] << 5)
                | (c_r18[2] << 10)
                | (c_r18[3] << 15)
                | (c_r18[4] << 20)
                | (c_r18[5] << 25)
                | (c120 << 30)
            )

            tr6 = [int(rng.integers(0, 33)) for _ in range(5)]
            w6 = tr6[0] | (tr6[1] << 6) | (tr6[2] << 12) | (tr6[3] << 18) | (tr6[4] << 24)

            tr7 = [int(rng.integers(0, 33)) for _ in range(2)]
            st60 = int(rng.integers(0, 257))
            c108 = int(rng.integers(0, 5))
            c125 = int(rng.integers(0, 65))
            w7 = tr7[0] | (tr7[1] << 6) | (st60 << 12) | (c108 << 21) | (c125 << 24)

            words = (w0, w1, w2, w3, w4, w5, w6, w7)
            if r < 32:
                for wi in range(4):
                    tile[b, wi * 32 + r] = np.uint32(words[wi])
                    tile[b, 128 + wi * 32 + r] = np.uint32(words[4 + wi])
            else:
                for wi in range(8):
                    tile[b, 256 + wi * 2 + (r - 32)] = np.uint32(words[wi])

            row_ref = ref_u16[b, r]

            def _put(col: int, val: float, _row: np.ndarray = row_ref) -> None:
                _row[col] = _f32_to_bf16_u16(val)

            _put(0, float(c0))
            _put(1, float(c1))
            _put(4, float(seen) * 0.25)
            _put(5, float(4 - seen) * 0.25)
            _put(7, min(1.25, float(c7) * 0.25))
            _put(8, float(c8) * 0.25)
            _put(9, float(c9) * 0.5)
            _put(12, 1.0 if seen == 4 else 0.0)
            _put(13, 1.0 if seen == 3 else 0.0)
            _put(16, float(c16))
            _put(18, float(np.float32(c18) / np.float32(7.0)))
            _put(22, float(c22))
            _put(24, min(1.5, float(uke) / 32.0))
            _put(63, min(1.5, float(np.float32(uke) / np.float32(du))))
            _put(91, float(c91))
            _put(92, float(c92))
            _put(93, float(c93))
            _put(94, 1.0 if (c91 | c92 | c93) else 0.0)
            _put(95, 1.0 if r in green_set else 0.0)
            if (c16 != 0 and seen < 4) or (uke != 0 and c18 == 7):
                v104 = 1.0
            elif uke != 0 and c18 == 6:
                v104 = 0.5
            else:
                v104 = 0.0
            _put(104, v104)
            _put(105, float(c22))
            _put(106, min(1.0, float(uke) / 32.0))

            for bi, col in enumerate(_W1_BINARY_COLS):
                _put(col, float((w1 >> bi) & 1))
            for bi, col in enumerate(_W2_BINARY_COLS):
                _put(col, float((w2_flags >> bi) & 1))
            _put(19, float(np.float32(c19) / np.float32(7.0)))
            _put(20, float(np.float32(c20) / np.float32(7.0)))
            _put(21, float(np.float32(c21) / np.float32(7.0)))
            _put(25, min(1.0, float(c25) / 16.0))
            _put(99, float(c99) * 0.25)

            _put(29, float(c29) * 0.5)
            _put(35, float(c35) * 0.5)
            _put(41, float(c41) * 0.5)
            for k, col in enumerate((46, 47, 48, 49)):
                _put(col, float(c46_49[k]) * 0.25)
            for k, col in enumerate((64, 65, 66)):
                _put(col, float(c64_66[k]) * 0.25)
            _put(103, float(np.float32(c103) / np.float32(3.0)))
            _put(107, float(c107) * 0.5)

            for k, col in enumerate((70, 71, 72, 73, 74, 75)):
                _put(col, float(c70_75[k]) * 0.25)
            for k, col in enumerate((79, 81, 83)):
                _put(col, float(c79_83[k]) * 0.25)
            _put(62, min(2.0, float(c62) * 0.125))

            for k, col in enumerate((67, 68, 69, 80, 82, 84)):
                _put(col, float(np.float32(1.0) - np.float32(18 - c_r18[k]) / np.float32(18.0)))
            _put(120, float(np.float32(c120) / np.float32(3.0)))

            for col, cv in zip((30, 31, 36, 37, 42, 43, 61), tr6 + tr7):
                ref_u16[b, r, col] = _REF_RECENCY_TURN_LUT[cv - 1] if cv > 0 else 0
            ref_u16[b, r, 60] = _REF_RECENCY_STEP_LUT[st60 - 1] if st60 > 0 else 0
            _put(108, suji_levels[c108])
            _put(125, min(2.0, float(c125) / 32.0))

        # Sparse-16 Stage-2B Dama (ensure rows 26, 27, 32, 33 are regularly covered!).
        n_dama = int(rng.integers(0, 15))
        cand_rows = list(rng.choice(34, size=n_dama, replace=False))
        if b == 0 and n_dama >= 4:
            cand_rows[:4] = [0, 26, 27, 33]
            cand_rows = list(dict.fromkeys(cand_rows))
        row_ids = [0xFF] * 16
        dama_col_pairs = ((112, 113), (114, 115), (116, 117), (118, 119), (121, 122))
        dense_c112 = np.zeros((34,), dtype=np.uint16)
        for s_i, r_id in enumerate(cand_rows[:16]):
            row_ids[s_i] = int(r_id)
            for p_i, (ca, cb) in enumerate(dama_col_pairs):
                va = float(rng.uniform(-1.0, 1.5)) if ca != 112 else float(rng.uniform(0.05, 1.0))
                vb = float(rng.uniform(-1.0, 1.5))
                ba = _f32_to_bf16_u16(va)
                bb = _f32_to_bf16_u16(vb)
                if ca == 112:
                    dense_c112[r_id] = ba
                    ba_d0 = ba if write_d0_c112 else 0
                    tile[b, 256 + 16 + p_i * 16 + s_i] = np.uint32(ba_d0 | (bb << 16))
                else:
                    tile[b, 256 + 16 + p_i * 16 + s_i] = np.uint32(ba | (bb << 16))
                ref_u16[b, r_id, ca] = ba
                ref_u16[b, r_id, cb] = bb
        for j in range(4):
            w_id = (
                row_ids[4 * j]
                | (row_ids[4 * j + 1] << 8)
                | (row_ids[4 * j + 2] << 16)
                | (row_ids[4 * j + 3] << 24)
            )
            tile[b, 256 + 96 + j] = np.uint32(w_id)
        if write_dense_c112:
            for i in range(17):
                tile[b, 256 + 104 + i] = np.uint32(
                    int(dense_c112[2 * i]) | (int(dense_c112[2 * i + 1]) << 16)
                )

    meta_bf16 = np.asarray(jnp.asarray(meta_f, dtype=jnp.bfloat16))
    ref_u16[:, 34:39, :] = _bf16_bits(jnp.asarray(meta_bf16))
    return tile, meta_bf16, ref_u16
