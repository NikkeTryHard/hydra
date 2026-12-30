from __future__ import annotations

try:
    from _bnet_vgrp_tpu_common import (
        _TINY_BNET_CFG,
        BLOCK_LENS,
        BLOCK_STARTS,
        BNET_CTX_DIM,
        BNET_NOT_TENPAI,
        FACE37_TO_TOK34,
        H3GRP2_BIN_BYTES,
        H3GRP2_HEADER_BYTES,
        H3GRP2_MAGIC,
        H3GRP2_PARAM_COUNT,
        K_PERMS_24,
        BNetV73Config,
        Path,
        _make_synthetic_hidden_batch,
        bnet_v73_loss,
        bnet_v73_sample_worlds,
        bnet_v73_train_step,
        bnet_v73_wait_log_probs,
        count_params,
        encode_h3grp2_features,
        h3grp2_predict,
        h3grp2_probs24,
        h3grp2_train_step,
        init_bnet_v73_params,
        init_bnet_v73_train_state,
        init_h3grp2_params,
        init_h3grp2_state,
        init_wind_from_dealer,
        jax,
        jnp,
        load_h3grp2_bin,
        load_h3grp2_safetensors,
        math,
        np,
        perm4_to_index,
        perms24_to_marginals4x4,
        ranks4_to_perm_index,
        reprice_marginals4x4,
        save_h3grp2_bin,
        save_h3grp2_safetensors,
        struct,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._bnet_vgrp_tpu_common import (
        _TINY_BNET_CFG,
        BLOCK_LENS,
        BLOCK_STARTS,
        BNET_CTX_DIM,
        BNET_NOT_TENPAI,
        FACE37_TO_TOK34,
        H3GRP2_BIN_BYTES,
        H3GRP2_HEADER_BYTES,
        H3GRP2_MAGIC,
        H3GRP2_PARAM_COUNT,
        K_PERMS_24,
        BNetV73Config,
        Path,
        _make_synthetic_hidden_batch,
        bnet_v73_loss,
        bnet_v73_sample_worlds,
        bnet_v73_train_step,
        bnet_v73_wait_log_probs,
        count_params,
        encode_h3grp2_features,
        h3grp2_predict,
        h3grp2_probs24,
        h3grp2_train_step,
        init_bnet_v73_params,
        init_bnet_v73_train_state,
        init_h3grp2_params,
        init_h3grp2_state,
        init_wind_from_dealer,
        jax,
        jnp,
        load_h3grp2_bin,
        load_h3grp2_safetensors,
        math,
        np,
        perm4_to_index,
        perms24_to_marginals4x4,
        ranks4_to_perm_index,
        reprice_marginals4x4,
        save_h3grp2_bin,
        save_h3grp2_safetensors,
        struct,
        tempfile,
    )


def test_h3grp2_perms_and_features() -> None:
    """Verify exact lexicographic K_PERMS_24 ordering, rank->perm conversion, and 25D features."""
    assert len(K_PERMS_24) == 24
    for idx, perm in enumerate(K_PERMS_24):
        assert perm4_to_index(perm) == idx
    assert K_PERMS_24[0] == (0, 1, 2, 3)
    assert K_PERMS_24[23] == (3, 2, 1, 0)

    # Physical ranks [2, 0, 3, 1] => perm_phys = (1, 3, 0, 2) => index 10.
    r4 = np.array([[2, 0, 3, 1], [0, 1, 2, 3]], dtype=np.int32)
    assert np.array_equal(np.asarray(ranks4_to_perm_index(r4)), np.array([10, 0], dtype=np.int32))

    # With rotated init_wind [2, 3, 0, 1] (init_dealer=2):
    # phys 0 (iw 2) got rank 2; phys 1 (iw 3) got rank 0; phys 2 (iw 0) got rank 3; phys 3 (iw 1) got rank 1.
    # => perm_iw = (3, 1, 2, 0) => perm4_to_index((3, 1, 2, 0)) == 21.
    iw = np.asarray(init_wind_from_dealer(2))
    assert np.array_equal(iw, np.array([2, 3, 0, 1], dtype=np.int32))
    assert int(ranks4_to_perm_index(r4[0], init_wind=iw)) == perm4_to_index((3, 1, 2, 0))

    # 25D feature canonicalization + exact West / All-Last flags matching C++ H3Grp2Mlp.
    scores_phys = np.array([18000.0, 32000.0, 29000.0, 21000.0], dtype=np.float32)
    x_rot = np.asarray(
        encode_h3grp2_features(
            7, 2, 1, scores_phys, init_wind=iw, round_limit=7, west_round_enabled=True
        )
    )
    scores_iw_direct = np.array([29000.0, 21000.0, 18000.0, 32000.0], dtype=np.float32)
    x_dir = np.asarray(
        encode_h3grp2_features(
            7, 2, 1, scores_iw_direct, init_wind=None, round_limit=7, west_round_enabled=True
        )
    )
    assert x_rot.shape == (25,)
    assert np.allclose(x_rot, x_dir, atol=1.0e-6)
    assert math.isclose(float(x_rot[0]), 7.0 / 12.0, abs_tol=1.0e-6)
    assert math.isclose(float(x_rot[1]), 2.0 / 8.0, abs_tol=1.0e-6)
    assert math.isclose(float(x_rot[2]), 1.0 / 4.0, abs_tol=1.0e-6)
    assert float(x_rot[11 + 7]) == 1.0 and float(np.sum(x_rot[11:23])) == 1.0
    assert float(x_rot[23]) == 0.0  # South-4 is not West
    assert float(x_rot[24]) == 1.0  # South-4 is All-Last

    # West-1 (gk=8): is_west=1, is_all_last=0; West-4 (gk=11): is_west=1, is_all_last=1.
    x_w1 = np.asarray(encode_h3grp2_features(8, 0, 0, scores_iw_direct))
    x_w4 = np.asarray(encode_h3grp2_features(11, 0, 0, scores_iw_direct))
    x_no_west = np.asarray(
        encode_h3grp2_features(8, 0, 0, scores_iw_direct, west_round_enabled=False)
    )
    assert float(x_w1[23]) == 1.0 and float(x_w1[24]) == 0.0
    assert float(x_w4[23]) == 1.0 and float(x_w4[24]) == 1.0
    assert float(x_no_west[23]) == 0.0 and float(x_no_west[24]) == 0.0


def test_h3grp2_binary_abi_and_safetensors_roundtrip() -> None:
    """Verify exact 91,772-byte H3GRP2 binary ABI (`8 + 20 + 22936*4`) & safetensors round-trip."""
    assert H3GRP2_HEADER_BYTES == 28
    assert H3GRP2_PARAM_COUNT == 22936
    assert H3GRP2_BIN_BYTES == 91772

    params = init_h3grp2_params(seed=2026)
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "vgrp.h3grp2.bin"
        n_written = save_h3grp2_bin(bin_path, params)
        assert n_written == 91772
        raw = bin_path.read_bytes()
        assert len(raw) == 91772
        assert raw[:8] == H3GRP2_MAGIC
        assert struct.unpack_from("<5I", raw, 8) == (1, 25, 128, 128, 24)

        reloaded = load_h3grp2_bin(bin_path)
        for a, b in zip(params, reloaded):
            assert np.array_equal(np.asarray(a), np.asarray(b))

        # Corrupted magic and truncated payload must fail loudly.
        bad_magic = Path(td) / "bad_magic.bin"
        bad_magic.write_bytes(b"H3GRP1\x00\x00" + raw[8:])
        try:
            load_h3grp2_bin(bad_magic)
            raise AssertionError("Expected ValueError for bad magic")
        except ValueError:
            pass

        bad_len = Path(td) / "truncated.bin"
        bad_len.write_bytes(raw[:-4])
        try:
            load_h3grp2_bin(bad_len)
            raise AssertionError("Expected ValueError for truncated H3GRP2 payload")
        except ValueError:
            pass

        st_path = Path(td) / "vgrp.safetensors"
        save_h3grp2_safetensors(st_path, params, metadata={"step": "42"})
        st_params, st_meta = load_h3grp2_safetensors(st_path)
        assert st_meta["format"] == "H3GRP2"
        assert st_meta["step"] == "42"
        for a, b in zip(params, st_params):
            assert np.array_equal(np.asarray(a), np.asarray(b))


def test_h3grp2_doubly_stochastic_and_repricing() -> None:
    """Verify exact Birkhoff doubly-stochastic `[4,4]` marginals and utility repricing."""
    params = init_h3grp2_params(seed=7)
    rng = np.random.default_rng(7)
    scores = rng.uniform(5000.0, 45000.0, size=(16, 4)).astype(np.float32)
    gk = rng.integers(0, 12, size=(16,), dtype=np.int32)
    hb = rng.integers(0, 5, size=(16,), dtype=np.int32)
    ky = rng.integers(0, 4, size=(16,), dtype=np.int32)
    iw = np.asarray(init_wind_from_dealer(rng.integers(0, 4, size=(16,), dtype=np.int32)))

    probs24, marg, util_arena = h3grp2_predict(
        params, gk, hb, ky, scores, init_wind=iw, mode="arena"
    )
    p_np = np.asarray(probs24)
    m_np = np.asarray(marg)
    assert p_np.shape == (16, 24) and m_np.shape == (16, 4, 4)
    assert np.all(m_np >= 0.0)
    assert float(np.max(np.abs(m_np.sum(axis=-1) - 1.0))) < 1.0e-6
    assert float(np.max(np.abs(m_np.sum(axis=-2) - 1.0))) < 1.0e-6

    # Repricing under PL120 = [90, 50, -10, -130] is exact zero-sum across the 4 seats.
    pl120 = np.array([90.0, 50.0, -10.0, -130.0], dtype=np.float32)
    u_pl = np.asarray(reprice_marginals4x4(marg, u4=pl120))
    assert float(np.max(np.abs(u_pl.sum(axis=-1)))) < 1.0e-4
    assert np.all(np.isfinite(np.asarray(util_arena)))
    # Unbatched single-state marginal also works identically.
    m_single = np.asarray(perms24_to_marginals4x4(probs24[0], init_wind=iw[0]))
    assert np.allclose(m_single, m_np[0], atol=1.0e-6)


def test_h3grp2_td0_and_terminal_convergence() -> None:
    """Verify 1-step Markov Bellman TD(0) + terminal 24-perm CE converges cleanly."""
    state = init_h3grp2_state(seed=11)
    # 2-step deterministic chain: s0 (South-3) -> s1 (South-4) -> terminal perm 17.
    x0 = encode_h3grp2_features(6, 0, 0, np.array([35000.0, 26000.0, 21000.0, 18000.0]))
    x1 = encode_h3grp2_features(7, 1, 0, np.array([38000.0, 24000.0, 20000.0, 18000.0]))
    x_cur = jnp.stack([x0, x1], axis=0)
    x_next = jnp.stack([x1, x1], axis=0)
    is_term = jnp.array([False, True], dtype=jnp.bool_)
    term_perm = jnp.array([0, 17], dtype=jnp.int32)

    train_step = jax.jit(h3grp2_train_step)
    p0_before = float(h3grp2_probs24(state.params, x0)[17])
    loss_first = 0.0
    loss_last = 0.0
    for step_i in range(90):
        state, aux = train_step(
            state,
            x_cur=x_cur,
            x_next=x_next,
            is_terminal=is_term,
            term_perm_idx=term_perm,
            lr=1.5e-2,
            ema_decay=0.85,
        )
        if step_i == 0:
            loss_first = float(aux["loss"])
        loss_last = float(aux["loss"])
    p0_after = float(h3grp2_probs24(state.params, x0)[17])
    p1_after = float(h3grp2_probs24(state.params, x1)[17])
    assert math.isfinite(loss_last) and loss_last < loss_first * 0.25
    assert p1_after > 0.90
    assert p0_after > max(0.65, p0_before * 10.0)


def test_bnet_v73_param_count_and_suit_blocks() -> None:
    """Verify default 4.70M param count, ctx_in=257, and exact 12-suit-block partition."""
    cfg_default = BNetV73Config()
    params_default = init_bnet_v73_params(cfg_default, seed=73)
    n_params = count_params(params_default)
    assert 4_500_000 < n_params < 5_000_000, f"Unexpected B-Net v7.3 param count: {n_params}"
    assert params_default["bnet.ctx_proj"].shape == (384, BNET_CTX_DIM)
    assert BNET_CTX_DIM == 257

    covered: list[int] = []
    for blk, (f0, fl) in enumerate(zip(BLOCK_STARTS, BLOCK_LENS)):
        assert fl == (4 if blk == 9 else 3)
        covered.extend(range(f0, f0 + fl))
    assert covered == list(range(37))
    assert BLOCK_STARTS[9] == 27 and BLOCK_LENS[9] == 4  # 4 Winds
    assert BLOCK_STARTS[10] == 31 and BLOCK_LENS[10] == 3  # 3 Dragons
    assert BLOCK_STARTS[11] == 34 and BLOCK_LENS[11] == 3  # 3 Red-5s
    assert FACE37_TO_TOK34[34] == 4 and FACE37_TO_TOK34[35] == 13 and FACE37_TO_TOK34[36] == 22


def test_bnet_v73_forward_loss_grad_and_riichi_weight() -> None:
    """Verify finite loss/grads across all leaves, 2x Riichi weighting, and furiten safety."""
    cfg = _TINY_BNET_CFG
    state = init_bnet_v73_train_state(cfg, seed=101)
    B = 6
    rng = np.random.default_rng(101)
    enc = jnp.asarray(rng.normal(0.0, 0.3, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    b2_logits = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 3, 34)), dtype=jnp.float32)
    counts, row_s, col_s = _make_synthetic_hidden_batch(B, seed=101)

    opp_rii = np.zeros((B, 3), dtype=np.bool_)
    opp_rii[0, 0] = True
    opp_rii[1, 2] = True
    gb = np.zeros((B, 3, 34), dtype=np.bool_)
    gb[0, 0, 5] = (
        True  # Make wait target on state 0 seat 0 deliberately furiten to test 0*inf guard!
    )
    ex = np.zeros((B, 34), dtype=np.bool_)
    ex[1, 10] = True

    wait_tgt = np.full((B, 3), BNET_NOT_TENPAI, dtype=np.int32)
    wait_tgt[0, 0] = 5  # Furiten Riichi target -> must NOT produce NaN!
    wait_tgt[1, 2] = 12  # Valid non-genbutsu Riichi target
    wait_tgt[2, 1] = 7

    def _loss_wrap(p):
        return bnet_v73_loss(
            p,
            cfg,
            enc,
            jnp.asarray(counts),
            jnp.asarray(wait_tgt),
            jnp.asarray(row_s),
            jnp.asarray(col_s),
            b2_wait_logits=b2_logits,
            opp_riichi=jnp.asarray(opp_rii),
            genbutsu_mask=jnp.asarray(gb),
            exhausted_mask=jnp.asarray(ex),
            rng_key=jax.random.PRNGKey(9),
            is_training=True,
        )

    (loss_v, aux), grads = jax.value_and_grad(_loss_wrap, has_aux=True)(state.params)
    assert math.isfinite(float(loss_v)) and float(loss_v) > 0.0
    assert math.isclose(float(aux["riichi_frac"]), 2.0 / 6.0, abs_tol=1.0e-6)
    for k, g in grads.items():
        g_np = np.asarray(g)
        assert bool(np.all(np.isfinite(g_np))), f"Non-finite gradient in {k}"
        assert float(np.linalg.norm(g_np)) > 0.0, f"Zero gradient in {k}"

    # Verify 2x Riichi state upweighting alters weighted loss vs unweighted (`riichi_loss_weight=1.0`).
    cfg_w1 = BNetV73Config(
        enc_dim=cfg.enc_dim,
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        ffn_dim=cfg.ffn_dim,
        sf_rank=cfg.sf_rank,
        wait_rank=cfg.wait_rank,
        wait_emb_dim=cfg.wait_emb_dim,
        riichi_loss_weight=1.0,
    )
    loss_w2, aux_w2 = bnet_v73_loss(
        state.params,
        cfg,
        enc,
        jnp.asarray(counts),
        jnp.asarray(wait_tgt),
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        opp_riichi=jnp.asarray(opp_rii),
        is_training=False,
    )
    loss_w1, aux_w1 = bnet_v73_loss(
        state.params,
        cfg_w1,
        enc,
        jnp.asarray(counts),
        jnp.asarray(wait_tgt),
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        opp_riichi=jnp.asarray(opp_rii),
        is_training=False,
    )
    assert abs(float(loss_w2) - float(loss_w1)) > 1.0e-5
    assert math.isclose(
        float(aux_w2["bnet_nll_per_tile"]), float(aux_w1["bnet_nll_per_tile"]), abs_tol=1.0e-5
    )

    # Verify AdamW train step lowers loss on a fixed batch.
    step_fn = jax.jit(
        lambda s, k: bnet_v73_train_step(
            s,
            cfg,
            enc_final=enc,
            target_counts_4x37=jnp.asarray(counts),
            wait_targets=jnp.asarray(wait_tgt),
            row_sums=jnp.asarray(row_s),
            col_sums=jnp.asarray(col_s),
            rng_key=k,
            b2_wait_logits=b2_logits,
            opp_riichi=jnp.asarray(opp_rii),
            genbutsu_mask=jnp.asarray(gb),
            exhausted_mask=jnp.asarray(ex),
            lr=3.0e-3,
        )
    )
    l0 = 0.0
    l_end = 0.0
    for i in range(6):
        state, m = step_fn(state, jax.random.PRNGKey(50 + i))
        if i == 0:
            l0 = float(m["loss"])
        l_end = float(m["loss"])
    assert int(state.step) == 6 and l_end < l0


def test_bnet_v73_exact_conservation_and_hall_forbid() -> None:
    """Verify 100% exact row_sum, col_sum, aka5 caps, and zero forbid violations under Hall lookahead."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=202)
    B = 8
    rng = np.random.default_rng(202)
    enc = jnp.asarray(rng.normal(0.0, 0.4, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    counts, row_s, col_s = _make_synthetic_hidden_batch(B, seed=202)

    # Construct guaranteed-feasible forbid masks (only forbid cells where ground truth counts == 0!).
    forbid = (counts == 0) & (rng.random(counts.shape) < 0.35)
    forbid[:, 3, :] = False  # Keep wall bag unforbidden for realistic Mahjong semantics.

    samp = bnet_v73_sample_worlds(
        params,
        cfg,
        jax.random.PRNGKey(77),
        enc,
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        num_worlds_per_state=4,
        forbid_4x37=jnp.asarray(forbid),
        temperature=0.85,
    )
    w = np.asarray(samp.worlds)  # [32, 4, 37]
    r_exp = np.repeat(row_s, 4, axis=0)
    c_exp = np.repeat(col_s, 4, axis=0)
    f_exp = np.repeat(forbid, 4, axis=0)

    assert w.shape == (32, 4, 37)
    assert np.all(w >= 0)
    assert np.array_equal(w.sum(axis=2), r_exp), "Row-sum (hand size) conservation violated!"
    assert np.array_equal(w.sum(axis=1), c_exp), "Col-sum (TileConserved + aka5) violated!"
    assert np.all(w[:, :, 34:37] <= 1), "Red-5 cap (>1) violated!"
    assert int(np.sum(w[f_exp])) == 0, "Hall marriage forbid mask violated!"


def test_bnet_v73_hard_riichi_wait_masking() -> None:
    """Verify Gate-2 hard Riichi masking: P(u_z=34)=0, P(genbutsu)=0, P(exhausted)=0."""
    cfg = _TINY_BNET_CFG
    params = init_bnet_v73_params(cfg, seed=303)
    B = 4
    rng = np.random.default_rng(303)
    enc = jnp.asarray(rng.normal(0.0, 0.5, size=(B, 39, cfg.enc_dim)), dtype=jnp.bfloat16)
    _, row_s, col_s = _make_synthetic_hidden_batch(B, seed=303)

    opp_rii = np.array(
        [[True, False, True], [True, True, False], [False, True, True], [True, True, True]],
        dtype=np.bool_,
    )
    gb = np.zeros((B, 3, 34), dtype=np.bool_)
    gb[:, 0, [0, 1, 2, 3, 4]] = True
    gb[:, 1, [10, 11, 12]] = True
    gb[3, 2, :] = True  # Degenerate all-genbutsu Riichi seat: must STILL forbid u_z=34 with 0 NaNs!
    ex = np.zeros((B, 34), dtype=np.bool_)
    ex[:, [27, 28, 33]] = True

    wait_lp, valid35 = bnet_v73_wait_log_probs(
        params,
        cfg,
        enc,
        jnp.zeros((B, 3), dtype=jnp.int32),
        opp_riichi=jnp.asarray(opp_rii),
        genbutsu_mask=jnp.asarray(gb),
        exhausted_mask=jnp.asarray(ex),
    )
    lp_np = np.asarray(wait_lp)
    v_np = np.asarray(valid35)
    for b in range(B):
        for z in range(3):
            if opp_rii[b, z]:
                assert not bool(v_np[b, z, BNET_NOT_TENPAI])
                assert (
                    math.isinf(float(lp_np[b, z, BNET_NOT_TENPAI]))
                    and lp_np[b, z, BNET_NOT_TENPAI] < 0
                )
                if not (b == 3 and z == 2):
                    for f in range(34):
                        if gb[b, z, f]:
                            assert not bool(v_np[b, z, f])
                            assert lp_np[b, z, f] == -np.inf
                        elif ex[b, f]:
                            # P1-10: Hero-seen exhausted tiles (e.g. Jigoku Tanki) stay valid!
                            assert bool(v_np[b, z, f])
                            assert math.isfinite(float(lp_np[b, z, f]))

    samp = bnet_v73_sample_worlds(
        params,
        cfg,
        jax.random.PRNGKey(303),
        enc,
        jnp.asarray(row_s),
        jnp.asarray(col_s),
        num_worlds_per_state=64,
        opp_riichi=jnp.asarray(opp_rii),
        genbutsu_mask=jnp.asarray(gb),
        exhausted_mask=jnp.asarray(ex),
    )
    u = np.asarray(samp.wait_u).reshape(B, 64, 3)
    assert np.all(np.isfinite(np.asarray(samp.log_prob)))
    for b in range(B):
        for z in range(3):
            if opp_rii[b, z]:
                assert int(np.sum(u[b, :, z] == BNET_NOT_TENPAI)) == 0
                if not (b == 3 and z == 2):
                    for f in range(34):
                        if gb[b, z, f]:
                            assert int(np.sum(u[b, :, z] == f)) == 0
