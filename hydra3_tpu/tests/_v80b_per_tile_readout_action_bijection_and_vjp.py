from __future__ import annotations

try:
    from _v80b_per_tile_readout_common import (
        _KIND_PASS,
        _KIND_RIICHI_DISCARD,
        READOUT_GLOB_SLOTS,
        READOUT_MODE_PER_TILE,
        RED5_FACES,
        SEQ_LEN,
        V72ModelConfig,
        _build_action_desc_for_state_face,
        _make_desc_row,
        _make_rich_desc_batch,
        desc_bk_to_readout_idx,
        init_model_params,
        jax,
        jnp,
        np,
        pack_games_3_3d,
        per_tile_readout_forward,
        unpack_games_3_3d,
    )
except ModuleNotFoundError:
    from tests._v80b_per_tile_readout_common import (
        _KIND_PASS,
        _KIND_RIICHI_DISCARD,
        READOUT_GLOB_SLOTS,
        READOUT_MODE_PER_TILE,
        RED5_FACES,
        SEQ_LEN,
        V72ModelConfig,
        _build_action_desc_for_state_face,
        _make_desc_row,
        _make_rich_desc_batch,
        desc_bk_to_readout_idx,
        init_model_params,
        jax,
        jnp,
        np,
        pack_games_3_3d,
        per_tile_readout_forward,
        unpack_games_3_3d,
    )


def test_exhaustive_125_action_bijection() -> None:
    """Verify 0-collision bijection across all 123 legal actions (`0..124`) for `K=16` & `K=20`."""
    legal_aids = [aid for aid in range(125) if aid not in (72, 86)]
    assert len(legal_aids) == 123
    idx_jit_16 = jax.jit(lambda x: desc_bk_to_readout_idx(x, 16))
    idx_jit_20 = jax.jit(lambda x: desc_bk_to_readout_idx(x, 20))
    idx_fn_by_k = {16: idx_jit_16, 20: idx_jit_20}

    # 1. For BOTH K=16 and K=20: every fixed face f in 0..33 yields 123 distinct valid indices
    #    across all 123 legal actions (both Ankan primary_face=-1 & Kakan, black & red-5 draw).
    for k_tile in (16, 20):
        idx_fn = idx_fn_by_k[k_tile]
        total_slots = 34 * k_tile + READOUT_GLOB_SLOTS
        glob_base = 34 * k_tile

        batch_rows: list[np.ndarray] = []
        batch_tags: list[tuple[int, bool, int]] = []
        for target_face in (0, 4, 8, 13, 22, 27, 33):
            for is_kakan in (False, True):
                for target_red in (0, 1) if target_face in RED5_FACES else (0,):
                    batch_rows.append(
                        np.stack(
                            [
                                _build_action_desc_for_state_face(
                                    aid,
                                    target_face=target_face,
                                    target_red=target_red,
                                    is_kakan=is_kakan,
                                )
                                for aid in legal_aids
                            ],
                            axis=0,
                        )
                    )
                    batch_tags.append((target_face, is_kakan, target_red))
        all_batch_idx = np.asarray(idx_fn(jnp.asarray(np.stack(batch_rows, axis=0))))
        assert all_batch_idx.shape == (len(batch_rows), 123)
        assert int(all_batch_idx.min()) >= 0 and int(all_batch_idx.max()) < total_slots
        for row_idx, (target_face, is_kakan, target_red) in zip(all_batch_idx, batch_tags):
            assert len(set(row_idx.tolist())) == 123, (
                f"Collision for K={k_tile} face={target_face} kakan={is_kakan} red={target_red}"
            )

        # 2. Verify Ankan (primary_face == -1) maps to exact face*K + 6 for ALL 34 faces 0..33.
        ankan_rows = np.stack(
            [
                _build_action_desc_for_state_face(37 + f, target_face=0, is_kakan=False)
                for f in range(34)
            ],
            axis=0,
        )
        assert bool(np.all(ankan_rows[:, 3] == -1))
        ankan_idx = np.asarray(idx_fn(jnp.asarray(ankan_rows)))
        expected_ankan = np.arange(34, dtype=np.int32) * k_tile + 6
        assert np.array_equal(ankan_idx, expected_ankan), (
            f"Ankan face mapping mismatch for K={k_tile}"
        )

        # 3. Verify Kakan vs Ankan slot behavior across all 34 faces.
        kakan_rows = np.stack(
            [
                _build_action_desc_for_state_face(37 + f, target_face=0, is_kakan=True)
                for f in range(34)
            ],
            axis=0,
        )
        kakan_idx = np.asarray(idx_fn(jnp.asarray(kakan_rows)))
        expected_kakan = np.arange(34, dtype=np.int32) * k_tile + (7 if k_tile == 20 else 6)
        assert np.array_equal(kakan_idx, expected_kakan)
        if k_tile == 20:
            assert set(ankan_idx.tolist()).isdisjoint(set(kakan_idx.tolist()))

        # 4. Verify red-5 tsumogiri (aid=71) & red-5 riichi tsumogiri (aid=124) across {4, 13, 22}.
        for f5 in RED5_FACES:
            ts_blk = _build_action_desc_for_state_face(71, target_face=f5, target_red=0)
            ts_red = _build_action_desc_for_state_face(71, target_face=f5, target_red=1)
            rt_blk = _build_action_desc_for_state_face(124, target_face=f5, target_red=0)
            rt_red = _build_action_desc_for_state_face(124, target_face=f5, target_red=1)
            pair_idx = np.asarray(
                idx_fn(jnp.asarray(np.stack([ts_blk, ts_red, rt_blk, rt_red], axis=0)))
            )
            if k_tile == 20:
                assert pair_idx.tolist() == [
                    f5 * 20 + 2,
                    f5 * 20 + 17,
                    f5 * 20 + 5,
                    f5 * 20 + 18,
                ]
            else:
                assert pair_idx.tolist() == [
                    f5 * 16 + 2,
                    f5 * 16 + 2,
                    f5 * 16 + 5,
                    f5 * 16 + 5,
                ]

        # 5. Verify all 4 global actions + safe fallback for unused/sentinel descriptors.
        glob_rows = np.stack(
            [
                _build_action_desc_for_state_face(73, target_face=0),
                _build_action_desc_for_state_face(74, target_face=0),
                _build_action_desc_for_state_face(84, target_face=0),
                _build_action_desc_for_state_face(85, target_face=0),
                np.full((16,), -1, dtype=np.int8),
                _make_desc_row(72, _KIND_RIICHI_DISCARD, primary_face=-1),
                _make_desc_row(86, _KIND_PASS, primary_face=-1),
            ],
            axis=0,
        )
        g_idx = np.asarray(idx_fn(jnp.asarray(glob_rows)))
        assert g_idx[:4].tolist() == [
            glob_base + 0,
            glob_base + 1,
            glob_base + 2,
            glob_base + 3,
        ]
        assert g_idx[4:].tolist() == [glob_base + 2, glob_base + 2, glob_base + 2]

    # 6. Full global universe uniqueness for K=20: every distinct (face, action-variant) tuple
    #    simultaneously across all 34 faces + all 4 globals has 0 collisions inside [0, 684).
    all_k20_rows: list[np.ndarray] = []
    for f in range(34):
        all_k20_rows.append(_build_action_desc_for_state_face(f, target_face=f))
        all_k20_rows.append(_build_action_desc_for_state_face(87 + f, target_face=f))
        all_k20_rows.append(
            _build_action_desc_for_state_face(37 + f, target_face=f, is_kakan=False)
        )
        all_k20_rows.append(_build_action_desc_for_state_face(37 + f, target_face=f, is_kakan=True))
        all_k20_rows.append(_build_action_desc_for_state_face(71, target_face=f, target_red=0))
        all_k20_rows.append(_build_action_desc_for_state_face(124, target_face=f, target_red=0))
        all_k20_rows.append(_build_action_desc_for_state_face(75, target_face=f))
        all_k20_rows.append(_build_action_desc_for_state_face(77, target_face=f))
        if f in RED5_FACES:
            s_i = RED5_FACES.index(f)
            all_k20_rows.append(_build_action_desc_for_state_face(34 + s_i, target_face=f))
            all_k20_rows.append(_build_action_desc_for_state_face(121 + s_i, target_face=f))
            all_k20_rows.append(_build_action_desc_for_state_face(76, target_face=f))
            all_k20_rows.append(_build_action_desc_for_state_face(71, target_face=f, target_red=1))
            all_k20_rows.append(_build_action_desc_for_state_face(124, target_face=f, target_red=1))
        if f < 27:
            all_k20_rows.extend(
                _build_action_desc_for_state_face(chi_aid, target_face=f)
                for chi_aid in range(78, 84)
            )
    all_k20_rows.extend(
        _build_action_desc_for_state_face(g_aid, target_face=0) for g_aid in (73, 74, 84, 85)
    )
    all_k20_idx = np.asarray(idx_jit_20(jnp.asarray(np.stack(all_k20_rows, axis=0))))
    assert len(set(all_k20_idx.tolist())) == len(all_k20_rows)
    assert int(all_k20_idx.min()) >= 0 and int(all_k20_idx.max()) < 34 * 20 + READOUT_GLOB_SLOTS

    # Invalid slot count fails fast.
    try:
        desc_bk_to_readout_idx(jnp.zeros((1, 16), dtype=jnp.int8), 12)
        raise AssertionError("Expected ValueError for unsupported readout_tile_slots=12")
    except ValueError:
        pass


def test_per_tile_readout_sb_vs_b39_fwd_vjp_softcap_and_mask() -> None:
    """Verify `is_sb=True` vs `is_sb=False` forward + VJP parity (`<1e-5`), softcap & mask."""
    rng = np.random.default_rng(20260801)
    for k_tile in (16, 20):
        cfg = V72ModelConfig.from_preset(
            "4m",
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        full_p = init_model_params(cfg, seed=100 + k_tile)
        ro_p = {
            "readout.w_tile": jnp.asarray(
                rng.normal(0.0, 0.25, size=full_p["readout.w_tile"].shape), dtype=jnp.float32
            ),
            "readout.b_tile": jnp.asarray(
                rng.normal(0.0, 0.15, size=full_p["readout.b_tile"].shape), dtype=jnp.float32
            ),
            "readout.w_glob": jnp.asarray(
                rng.normal(0.0, 0.25, size=full_p["readout.w_glob"].shape), dtype=jnp.float32
            ),
            "readout.b_glob": jnp.asarray(
                rng.normal(0.0, 0.15, size=full_p["readout.b_glob"].shape), dtype=jnp.float32
            ),
        }

        # Test both exact multiple of 3 (B=6) and non-multiple of 3 (B=7, pad_b=2).
        for batch_size in (6, 7):
            enc_b39 = jnp.asarray(
                rng.normal(0.0, 0.5, size=(batch_size, SEQ_LEN, cfg.width)).astype(np.float32),
                dtype=jnp.bfloat16,
            )
            enc_sb_clean, n_sb, orig_b = pack_games_3_3d(enc_b39, align_sb=1)
            assert orig_b == batch_size
            # Inject large sentinel values into unused padding rows (117..127) and padded games
            # to verify zero leakage in both forward and backward passes.
            pad_noise = jnp.asarray(
                rng.normal(5.0, 1.0, size=enc_sb_clean.shape), dtype=jnp.bfloat16
            )
            sb_mask = np.zeros((n_sb, 128, 1), dtype=bool)
            for g in range(batch_size):
                sb_i, slot_g = divmod(g, 3)
                sb_mask[sb_i, slot_g * SEQ_LEN : (slot_g + 1) * SEQ_LEN, 0] = True
            enc_sb = jnp.where(jnp.asarray(sb_mask), enc_sb_clean, pad_noise)

            desc_bk_np, lc_np = _make_rich_desc_batch(rng, batch_size)
            desc_bk = jnp.asarray(desc_bk_np)
            lcs = jnp.asarray(lc_np)
            w_loss = jnp.asarray(rng.normal(0.0, 1.0, size=(batch_size, 32)), dtype=jnp.float32)

            def _loss_b39(
                p_arg: dict[str, jax.Array],
                e_arg: jax.Array,
                _cfg: V72ModelConfig = cfg,
                _desc: jax.Array = desc_bk,
                _lc: jax.Array = lcs,
                _wl: jax.Array = w_loss,
            ) -> tuple[jax.Array, jax.Array]:
                lg = per_tile_readout_forward(p_arg, _cfg, e_arg, _desc, _lc, is_sb=False)
                return jnp.sum(lg * _wl), lg

            def _loss_sb(
                p_arg: dict[str, jax.Array],
                e_arg: jax.Array,
                _cfg: V72ModelConfig = cfg,
                _desc: jax.Array = desc_bk,
                _lc: jax.Array = lcs,
                _wl: jax.Array = w_loss,
                _orig_b: int = batch_size,
            ) -> tuple[jax.Array, jax.Array]:
                lg = per_tile_readout_forward(
                    p_arg, _cfg, e_arg, _desc, _lc, is_sb=True, orig_b=_orig_b
                )
                return jnp.sum(lg * _wl), lg

            (val_b39, lg_b39), (gp_b39, ge_b39) = jax.jit(
                jax.value_and_grad(_loss_b39, argnums=(0, 1), has_aux=True)
            )(ro_p, enc_b39)
            (val_sb, lg_sb), (gp_sb, ge_sb) = jax.jit(
                jax.value_and_grad(_loss_sb, argnums=(0, 1), has_aux=True)
            )(ro_p, enc_sb)

            fwd_diff = float(jnp.max(jnp.abs(lg_sb - lg_b39)))
            assert fwd_diff < 1.0e-5, f"K={k_tile} B={batch_size} fwd diff={fwd_diff}"
            assert abs(float(val_sb - val_b39)) < 1.0e-4

            # Illegal slots >= legal_counts must be identically 0.0.
            slot_k = np.arange(32)[None, :]
            illegal = slot_k >= lc_np[:, None]
            assert float(np.max(np.abs(np.asarray(lg_b39)[illegal]))) == 0.0
            assert float(np.max(np.abs(np.asarray(lg_sb)[illegal]))) == 0.0

            # Parameter gradient parity (< 1e-5).
            for key in ("readout.w_tile", "readout.b_tile", "readout.w_glob", "readout.b_glob"):
                g_diff = float(jnp.max(jnp.abs(gp_sb[key] - gp_b39[key])))
                assert g_diff < 1.0e-5, f"K={k_tile} B={batch_size} grad {key} diff={g_diff}"

            # Input encoding gradient parity + exact zero gradient on unused/padded rows.
            ge_sb_unpacked = unpack_games_3_3d(ge_sb, n_sb, batch_size)
            enc_g_diff = float(
                jnp.max(jnp.abs(ge_sb_unpacked.astype(jnp.float32) - ge_b39.astype(jnp.float32)))
            )
            assert enc_g_diff < 1.0e-5, f"K={k_tile} B={batch_size} d_enc diff={enc_g_diff}"
            assert float(jnp.max(jnp.abs(ge_sb_unpacked[:, 34:38, :]))) == 0.0
            assert float(jnp.max(jnp.abs(ge_sb[:, 117:128, :]))) == 0.0
            pad_only_mask = ~jnp.asarray(sb_mask)
            assert float(jnp.max(jnp.abs(jnp.where(pad_only_mask, ge_sb, 0.0)))) == 0.0

            # Verify direct cand_readout_idx and single chosen_desc_i8 parity.
            lg_eager = per_tile_readout_forward(ro_p, cfg, enc_b39, desc_bk, lcs, is_sb=False)
            idx_bk = desc_bk_to_readout_idx(desc_bk, k_tile)
            lg_direct = per_tile_readout_forward(
                ro_p, cfg, enc_b39, None, lcs, is_sb=False, cand_readout_idx=idx_bk
            )
            assert float(jnp.max(jnp.abs(lg_direct - lg_eager))) == 0.0
            assert float(jnp.max(jnp.abs(lg_direct - lg_b39))) < 1.0e-5

            ch_idx = jnp.zeros((batch_size,), dtype=jnp.int32)
            chosen_desc = desc_bk[jnp.arange(batch_size), ch_idx]
            lg_chosen = per_tile_readout_forward(ro_p, cfg, enc_b39, chosen_desc, None, is_sb=False)
            assert float(jnp.max(jnp.abs(lg_chosen - lg_b39[:, 0]))) < 1.0e-5

        # Softcap verification: amplify weights so raw logits >> 18.0.
        big_p = {
            "readout.w_tile": ro_p["readout.w_tile"] * 20.0,
            "readout.b_tile": ro_p["readout.b_tile"] * 20.0,
            "readout.w_glob": ro_p["readout.w_glob"] * 20.0,
            "readout.b_glob": ro_p["readout.b_glob"] * 20.0,
        }
        cfg_nocap = V72ModelConfig.from_preset(
            "4m",
            readout_mode=READOUT_MODE_PER_TILE,
            readout_tile_slots=k_tile,
        )
        cfg_nocap = cfg_nocap.__class__(**{**cfg_nocap.__dict__, "logit_softcap": 0.0})
        enc_small = jnp.asarray(
            rng.normal(0.0, 1.0, size=(4, SEQ_LEN, cfg.width)).astype(np.float32),
            dtype=jnp.bfloat16,
        )
        d_small_np, lc_small_np = _make_rich_desc_batch(rng, 4)
        d_small = jnp.asarray(d_small_np)
        lc_small = jnp.asarray(lc_small_np)
        raw_lg = per_tile_readout_forward(big_p, cfg_nocap, enc_small, d_small, lc_small)
        cap_lg = per_tile_readout_forward(big_p, cfg, enc_small, d_small, lc_small)
        valid_m = np.arange(32)[None, :] < lc_small_np[:, None]
        assert float(np.max(np.abs(np.asarray(raw_lg)[valid_m]))) > 25.0
        assert float(np.max(np.abs(np.asarray(cap_lg)[valid_m]))) <= float(cfg.logit_softcap) + 1e-5
        expected_cap = jnp.where(
            jnp.asarray(valid_m),
            cfg.logit_softcap * jnp.tanh(raw_lg / cfg.logit_softcap),
            0.0,
        )
        assert float(jnp.max(jnp.abs(cap_lg - expected_cap))) < 1.0e-5
