from __future__ import annotations

try:
    from _wave145_trainer_packed_common import (
        TOK_META_ROWS,
        WIRE_VERSION_V8,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        Any,
        Hydra3TpuTrainer,
        SingleIntervConfig,
        V72RlConfig,
        _assert_raises,
        _build_otb_phi_state_tb,
        _check_raw1_split_bounds_and_lean_slices_packed,
        _extract_cert_top_mask,
        _f32_to_bf16_u16,
        _make_synthetic_packed_batch,
        _make_tiny_model_cfgs,
        build_commitment_gate_q_beh_bk,
        create_mahcu_tpu_pool,
        detect_semantic_gates_dense_bk,
        init_model_params,
        init_table_exploration_state,
        jax,
        jnp,
        make_initial_train_state,
        np,
        sample_single_intervention_dense_bk,
        stamp_delta_u4,
    )
except ModuleNotFoundError:
    from tests._wave145_trainer_packed_common import (
        TOK_META_ROWS,
        WIRE_VERSION_V8,
        WIRE_VERSION_V72,
        WIRE_VERSION_V73,
        Any,
        Hydra3TpuTrainer,
        SingleIntervConfig,
        V72RlConfig,
        _assert_raises,
        _build_otb_phi_state_tb,
        _check_raw1_split_bounds_and_lean_slices_packed,
        _extract_cert_top_mask,
        _f32_to_bf16_u16,
        _make_synthetic_packed_batch,
        _make_tiny_model_cfgs,
        build_commitment_gate_q_beh_bk,
        create_mahcu_tpu_pool,
        detect_semantic_gates_dense_bk,
        init_model_params,
        init_table_exploration_state,
        jax,
        jnp,
        make_initial_train_state,
        np,
        sample_single_intervention_dense_bk,
        stamp_delta_u4,
    )


def test_config_and_pool_validation() -> None:
    """`packed_tok_pub=True` allows wire 6/8, rejects wire 7, guards cold paths, and passes kwarg cleanly."""
    cfg_v6 = V72RlConfig(wire_version=WIRE_VERSION_V72, packed_tok_pub=True)
    cfg_v8 = V72RlConfig(wire_version=WIRE_VERSION_V8, packed_tok_pub=True)
    assert cfg_v6.packed_tok_pub is True
    assert cfg_v8.packed_tok_pub is True

    _assert_raises(
        ValueError,
        "wire_version in",
        lambda: V72RlConfig(wire_version=WIRE_VERSION_V73, packed_tok_pub=True),
    )
    _assert_raises(
        ValueError,
        "frozen league",
        lambda: V72RlConfig(
            wire_version=WIRE_VERSION_V72, packed_tok_pub=True, frozen_league_frac=0.25
        ),
    )
    _assert_raises(
        ValueError,
        "frozen league",
        lambda: V72RlConfig(
            wire_version=WIRE_VERSION_V72,
            packed_tok_pub=True,
            league_table_mix=(0.50, 0.25, 0.15, 0.10),
        ),
    )

    actor_cfg, privq_cfg = _make_tiny_model_cfgs(wire_version=WIRE_VERSION_V72)
    # Bypass V72RlConfig.__post_init__ via object.__setattr__ to verify Hydra3TpuTrainer.__init__ guard too.
    bad_league_cfg = V72RlConfig(batch_per_cohort=4, num_cohorts=1, horizon=4, packed_tok_pub=True)
    object.__setattr__(bad_league_cfg, "frozen_league_frac", 0.25)
    _assert_raises(
        ValueError,
        "frozen league",
        lambda: Hydra3TpuTrainer(
            actor_cfg, privq_cfg, bad_league_cfg, pack_steps=2, auto_warmup_compile=False
        ),
    )
    ok_pk_cfg = V72RlConfig(batch_per_cohort=4, num_cohorts=1, horizon=4, packed_tok_pub=True)
    tr_ok_pk = Hydra3TpuTrainer(
        actor_cfg, privq_cfg, ok_pk_cfg, pack_steps=2, auto_warmup_compile=False
    )
    ap_w = init_model_params(actor_cfg, seed=1)
    qp_w = init_model_params(privq_cfg, seed=2)
    st_w = make_initial_train_state(ap_w, qp_w, actor_cfg, privq_cfg, seed=3)
    _assert_raises(
        ValueError,
        "league",
        lambda: tr_ok_pk.warmup_compile(st_w, league_opp=st_w.actor, force_on_cpu=True),
    )
    _assert_raises(
        ValueError,
        "fork_max_count",
        lambda: Hydra3TpuTrainer(
            actor_cfg,
            privq_cfg,
            V72RlConfig(
                batch_per_cohort=4,
                num_cohorts=1,
                horizon=4,
                packed_tok_pub=True,
                fork_max_count=16,
            ),
            pack_steps=2,
            auto_warmup_compile=False,
        ),
    )
    _assert_raises(
        ValueError,
        "imag_deal_m",
        lambda: Hydra3TpuTrainer(
            actor_cfg,
            privq_cfg,
            V72RlConfig(
                batch_per_cohort=4,
                num_cohorts=1,
                horizon=4,
                packed_tok_pub=True,
                aivat_in_rl=True,
                imag_deal_m=4,
            ),
            pack_steps=2,
            auto_warmup_compile=False,
        ),
    )

    captured: list[dict[str, Any]] = []

    class _FakePool:
        def __init__(
            self,
            *args: Any,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
            fork_per_seat_draw_queues: bool = True,
            enable_aivat_vr2: bool = False,
            wire_version: int = 6,
            packed_tok_pub: bool = False,
        ) -> None:
            del args
            captured.append(
                {
                    "privq_factorization_a": privq_factorization_a,
                    "crn_group": crn_group,
                    "fork_per_seat_draw_queues": fork_per_seat_draw_queues,
                    "enable_aivat_vr2": enable_aivat_vr2,
                    "wire_version": wire_version,
                    "packed_tok_pub": packed_tok_pub,
                }
            )

    create_mahcu_tpu_pool(_FakePool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=False)
    create_mahcu_tpu_pool(_FakePool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=True)
    assert captured[0]["packed_tok_pub"] is False
    assert captured[1]["packed_tok_pub"] is True

    class _LegacyPool:
        def __init__(
            self,
            *args: Any,
            privq_factorization_a: bool = False,
            crn_group: int = 1,
            wire_version: int = 6,
        ) -> None:
            del args, privq_factorization_a, crn_group, wire_version

    # Legacy pool works seamlessly when packed_tok_pub=False and raises clearly when True.
    create_mahcu_tpu_pool(_LegacyPool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=False)
    _assert_raises(
        RuntimeError,
        "packed_tok_pub",
        lambda: create_mahcu_tpu_pool(
            _LegacyPool, "/tmp/t", 64, 2, 4, 1, 0, 16, packed_tok_pub=True
        ),
    )


def test_raw1_split_bounds_and_lean_slices_packed() -> None:
    """Verify v6 and v8 packed `raw1_slices` split bounds, 7.8x BF16 shrink, and lean b1/b2 strip."""
    for wv in (WIRE_VERSION_V72, WIRE_VERSION_V8):
        _check_raw1_split_bounds_and_lean_slices_packed(wv)


def test_helper_readers_0ulp_parity() -> None:
    """0-ULP exact parity for stamp_delta_u4, OTB, CertTop, q_beh commit gate, and single_interv."""
    b = 24
    tile_np, meta_u16, tok_bf16 = _make_synthetic_packed_batch(b, seed=2026)
    tile_j = jnp.asarray(tile_np, dtype=jnp.uint32)
    meta_bf16 = jax.lax.bitcast_convert_type(jnp.asarray(meta_u16, dtype=jnp.uint16), jnp.bfloat16)

    # 1. stamp_delta_u4 (NumPy u16 in-place + JAX bf16)
    rng = np.random.default_rng(7)
    du4_f32 = rng.uniform(-0.5, 0.5, size=(b, 4)).astype(np.float32)
    du4_u16 = _f32_to_bf16_u16(du4_f32)
    tok_np_u16 = np.asarray(jax.lax.bitcast_convert_type(tok_bf16, jnp.uint16)).copy()
    meta_np_u16 = meta_u16.copy()
    stamp_delta_u4(tok_np_u16, du4_u16)
    stamp_delta_u4(meta_np_u16, du4_u16)
    assert np.array_equal(tok_np_u16[:, 38, 91:95], meta_np_u16[:, 4, 91:95])
    tok_j_stamped = stamp_delta_u4(tok_bf16, jnp.asarray(du4_f32))
    meta_j_stamped = stamp_delta_u4(meta_bf16, jnp.asarray(du4_f32))
    assert np.array_equal(
        np.asarray(jax.lax.bitcast_convert_type(tok_j_stamped[:, 38, 91:95], jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(meta_j_stamped[:, 4, 91:95], jnp.uint16)),
    )

    # Construct rich dense [B, 32, 16] action descriptors covering ALL gate categories:
    # - Win (Ron/Tsumo kind 9/10) + NonWin -> CertBottom suicide-win gate & CertTop mask
    # - Call (Chi/Pon/Daiminkan kind 4..6) + Pass (kind 0) -> Cat 1
    # - Matched Riichi (kind 3, decl=1) + Dama (kind 1/2, decl=0, same face/red/from_draw) -> Cat 0
    # - Discards under opp threat (genbutsu vs non-genbutsu best_shanten) -> Cat 2
    # - Kan (kind 7/8) + Discard -> Cat 3
    desc = np.zeros((b, 32, 16), dtype=np.int8)
    lc = np.full((b,), 8, dtype=np.int32)
    for bi in range(b):
        mode = bi % 5
        if mode == 0:
            # CertBottom / CertTop win + pass
            desc[bi, 0, 1] = 9
            desc[bi, 0, 3] = 5
            desc[bi, 1, 1] = 0
            desc[bi, 2, 1] = 1
            desc[bi, 2, 3] = 10
            lc[bi] = 3
        elif mode == 1:
            # Matched Riichi vs Dama on faces 0..3
            for k in range(4):
                f = (bi + k) % 34
                desc[bi, 2 * k, 1] = 1
                desc[bi, 2 * k, 3] = f
                desc[bi, 2 * k, 4] = 0
                desc[bi, 2 * k, 5] = 0
                desc[bi, 2 * k, 6] = 0
                desc[bi, 2 * k + 1, 1] = 3
                desc[bi, 2 * k + 1, 3] = f
                desc[bi, 2 * k + 1, 4] = 0
                desc[bi, 2 * k + 1, 5] = 0
                desc[bi, 2 * k + 1, 6] = 1
        elif mode == 2:
            # Call vs Pass
            desc[bi, 0, 1] = 0
            desc[bi, 1, 1] = 4
            desc[bi, 1, 3] = 3
            desc[bi, 2, 1] = 5
            desc[bi, 2, 3] = 12
            lc[bi] = 3
        elif mode == 3:
            # Push vs Retreat discards (all 8 legal faces span 0..33 including 32..33!)
            for k in range(8):
                f = (bi * 3 + k * 4) % 34
                desc[bi, k, 1] = 1 if (k % 2 == 0) else 2
                desc[bi, k, 3] = f
                desc[bi, k, 6] = 0
        else:
            # Kan vs Decline
            desc[bi, 0, 1] = 7
            desc[bi, 0, 3] = 32
            desc[bi, 1, 1] = 1
            desc[bi, 1, 3] = 33
            lc[bi] = 2

    desc_j = jnp.asarray(desc)
    lc_j = jnp.asarray(lc)
    logits_j = jnp.asarray(rng.normal(0.0, 1.0, size=(b, 32)).astype(np.float32))
    valid_bk = jnp.arange(32, dtype=jnp.int32)[None, :] < lc_j[:, None]
    old_lp_j = jnp.where(
        valid_bk,
        jax.nn.log_softmax(jnp.where(valid_bk, logits_j, -1.0e30), axis=-1),
        -1.0e30,
    )
    pi0_j = jnp.where(valid_bk, jnp.exp(old_lp_j), 0.0)
    hero_j = jnp.ones((b,), dtype=jnp.bool_)

    # 2. _extract_cert_top_mask (0-ULP exact!)
    ct_unp = _extract_cert_top_mask(None, desc_j, lc_j, tok_bf16)
    ct_pk = _extract_cert_top_mask(None, desc_j, lc_j, meta_bf16)
    assert np.array_equal(np.asarray(ct_unp), np.asarray(ct_pk))

    # 3. _build_otb_phi_state_tb (0-ULP exact!)
    q_priv_tb = jnp.asarray(rng.normal(0.0, 0.5, size=(2, b // 2, 32)).astype(np.float32))
    v_st_tb = jnp.asarray(rng.normal(0.0, 0.5, size=(2, b // 2)).astype(np.float32))
    phi_unp = _build_otb_phi_state_tb(
        tok_bf16.reshape(2, b // 2, 39, 128),
        desc_j.reshape(2, b // 2, 32, 16),
        lc_j.reshape(2, b // 2),
        old_lp_j.reshape(2, b // 2, 32),
        q_priv_tb,
        v_st_tb,
        jnp.ones((4,), dtype=jnp.float32),
    )
    phi_pk = _build_otb_phi_state_tb(
        meta_bf16.reshape(2, b // 2, TOK_META_ROWS, 128),
        desc_j.reshape(2, b // 2, 32, 16),
        lc_j.reshape(2, b // 2),
        old_lp_j.reshape(2, b // 2, 32),
        q_priv_tb,
        v_st_tb,
        jnp.ones((4,), dtype=jnp.float32),
    )
    assert np.array_equal(np.asarray(phi_unp), np.asarray(phi_pk))

    # 4. build_commitment_gate_q_beh_bk (0-ULP exact!)
    q_unp, p_unp = build_commitment_gate_q_beh_bk(
        old_lp_j, lc_j, desc_j, tok_bf16, 0.15, hero_mask=hero_j
    )
    q_pk, p_pk = build_commitment_gate_q_beh_bk(
        old_lp_j, lc_j, desc_j, None, 0.15, hero_mask=hero_j, tokens_packed=(tile_j, meta_bf16)
    )
    assert np.array_equal(np.asarray(q_unp), np.asarray(q_pk))
    assert np.array_equal(np.asarray(p_unp), np.asarray(p_pk))

    # 5. detect_semantic_gates_dense_bk + sample_single_intervention_dense_bk (0-ULP exact!)
    for push_late in (False, True):
        si_cfg = SingleIntervConfig(push_require_south_or_oorasu=push_late)
        g_u, c_u, e_u = detect_semantic_gates_dense_bk(
            pi0_j, valid_bk, desc_j, tok_bf16, si_cfg, logp_bk=old_lp_j
        )
        g_p, c_p, e_p = detect_semantic_gates_dense_bk(
            pi0_j,
            valid_bk,
            desc_j,
            None,
            si_cfg,
            logp_bk=old_lp_j,
            tokens_packed=(tile_j, meta_bf16),
        )
        assert np.array_equal(np.asarray(g_u), np.asarray(g_p))
        assert np.array_equal(np.asarray(c_u), np.asarray(c_p))
        assert np.array_equal(np.asarray(e_u), np.asarray(e_p))

        st0 = init_table_exploration_state(b)
        rk = jax.random.key(99 + int(push_late))
        r_u = sample_single_intervention_dense_bk(
            rk, old_lp_j, valid_bk, desc_j, tok_bf16, st0, si_cfg
        )
        r_p = sample_single_intervention_dense_bk(
            rk,
            old_lp_j,
            valid_bk,
            desc_j,
            None,
            st0,
            si_cfg,
            tokens_packed=(tile_j, meta_bf16),
        )
        assert np.array_equal(np.asarray(r_u.chosen_local), np.asarray(r_p.chosen_local))
        assert np.array_equal(np.asarray(r_u.gate_g01_u8), np.asarray(r_p.gate_g01_u8))
        assert np.array_equal(np.asarray(r_u.log_d_after), np.asarray(r_p.log_d_after))
