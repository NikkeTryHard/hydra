from __future__ import annotations

from ._h3_si_common import (
    _SINGLE_INTERV_DIR,
    CAT_CALL_PASS,
    CAT_KAN_DECLINE,
    CAT_NONE,
    CAT_PUSH_RETREAT,
    CAT_RIICHI_DAMA,
    GATE_G0,
    GATE_G1,
    GATE_OUT,
    SingleIntervConfig,
    TableExplorationState,
    ast,
    begin_rollout_segment,
    compute_segment_weights_and_rb_psi,
    detect_semantic_gates_dense_bk,
    init_table_exploration_state,
    jax,
    jnp,
    math,
    np,
    reset_completed_tables,
    sample_single_intervention_dense_bk,
    v8_si,
)


def _make_empty_batch(
    B: int, K: int = 32, C: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Allocate clean zeroed `(pi0_bk, legal_bk, desc_bk, tok_pub)` synthetic buffers."""
    pi0 = np.zeros((B, K), dtype=np.float32)
    legal = np.zeros((B, K), dtype=bool)
    desc = np.full((B, K, 16), -1, dtype=np.int8)
    tok = np.zeros((B, 39, C), dtype=np.float32)
    return pi0, legal, desc, tok


def _set_cand(
    desc: np.ndarray,
    legal: np.ndarray,
    pi0: np.ndarray,
    b: int,
    k: int,
    *,
    kind: int,
    face: int = -1,
    red: int = 0,
    from_draw: int = 0,
    decl_riichi: int = 0,
    prob: float = 0.0,
) -> None:
    desc[b, k, 0] = k
    desc[b, k, 1] = kind
    desc[b, k, 3] = face
    desc[b, k, 4] = red
    desc[b, k, 5] = from_draw
    desc[b, k, 6] = decl_riichi
    legal[b, k] = True
    pi0[b, k] = prob


def _probs_to_logp(pi0: np.ndarray, legal: np.ndarray) -> np.ndarray:
    out = np.full(pi0.shape, -1.0e30, dtype=np.float32)
    mask = legal & (pi0 > 0.0)
    out[mask] = np.log(pi0[mask]).astype(np.float32)
    return out


def test_no_hydra3_v8_import_and_config_guards() -> None:
    """Keep `hydra3_tpu/single_interv.py` 100% self-contained and validate config bounds."""
    for src_path in sorted(_SINGLE_INTERV_DIR.glob("*.py")):
        tree = ast.parse(src_path.read_text("utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("hydra3_v8"), (
                        f"Forbidden hydra3_v8 import at {src_path.name}:{node.lineno}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("hydra3_v8"), (
                    f"Forbidden hydra3_v8 from-import at {src_path.name}:{node.lineno}"
                )

    cfg = SingleIntervConfig()
    assert math.isclose(cfg.eps, 0.25, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(cfg.max_weight, 4.0 / 3.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(cfg.min_ess_frac, 0.75, rel_tol=0.0, abs_tol=1.0e-12)

    bad_kwargs_list: list[dict[str, object]] = [
        {"eps_cats": (0.0, 0.0, 0.0, 0.0)},
        {"eps_cats": (0.30, 0.30, 0.30, 0.10)},
        {"eps_cats": (-0.01, 0.10, 0.10, 0.05)},
        {"hazards": (0.0, 0.25, 0.25, 0.50)},
        {"hazards": (1.2, 0.25, 0.25, 0.50)},
        {"min_gate_mass": -0.01},
        {"min_arm_prob": 0.6},
        {"rb_kappa": -0.1},
        {"rb_c_scale": 0.0},
        {"rb_delta_z_max": 0.0},
    ]
    for kwargs in bad_kwargs_list:
        raised = False
        try:
            SingleIntervConfig(**kwargs)  # type: ignore[arg-type]
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid config {kwargs}"


def test_state_lifecycle_and_cross_gen_segment_scan() -> None:
    """Verify state init/reset/segment snapshot and cross-gen §4.4 reverse-scan invariants."""
    st = init_table_exploration_state(4)
    assert st.a_cum.shape == (4,) and st.cat_k.shape == (4, 4)
    assert bool(jnp.all(st.a_cum == 0.0))
    assert bool(jnp.all(jnp.isneginf(st.log_b_cum)))
    assert bool(jnp.all(jnp.isneginf(st.log_b_seg)))
    assert bool(jnp.all(~st.intervened)) and bool(jnp.all(~st.seg_spent_at_start))

    # Populate non-zero state across 4 tables, reset only tables 1 and 3.
    st_live = TableExplorationState(
        a_cum=jnp.array([0.10, 0.18, 0.20, 0.05], dtype=jnp.float32),
        log_b_cum=jnp.array([-2.0, -1.5, -0.5, -3.0], dtype=jnp.float32),
        a_start=jnp.array([0.04, 0.10, 0.12, 0.0], dtype=jnp.float32),
        log_b_seg=jnp.array([-2.5, -1.8, -0.9, -3.0], dtype=jnp.float32),
        cat_k=jnp.array([[2, 1, 0, 0], [3, 2, 1, 0], [1, 1, 2, 1], [0, 0, 0, 1]], dtype=jnp.int32),
        intervened=jnp.array([False, True, True, False]),
        seg_spent_at_start=jnp.array([False, False, True, False]),
    )
    st_reset = reset_completed_tables(st_live, jnp.array([False, True, False, True]))
    np.testing.assert_allclose(np.asarray(st_reset.a_cum), [0.10, 0.0, 0.20, 0.0])
    assert bool(jnp.isneginf(st_reset.log_b_cum[1])) and bool(jnp.isneginf(st_reset.log_b_cum[3]))
    assert float(st_reset.log_b_cum[0]) == -2.0 and float(st_reset.log_b_cum[2]) == -0.5
    np.testing.assert_array_equal(np.asarray(st_reset.cat_k[1]), [0, 0, 0, 0])
    np.testing.assert_array_equal(np.asarray(st_reset.cat_k[2]), [1, 1, 2, 1])
    np.testing.assert_array_equal(np.asarray(st_reset.intervened), [False, False, True, False])

    st_seg = begin_rollout_segment(st_reset)
    np.testing.assert_allclose(np.asarray(st_seg.a_start), np.asarray(st_reset.a_cum))
    np.testing.assert_array_equal(
        np.asarray(st_seg.seg_spent_at_start), np.asarray(st_reset.intervened)
    )
    assert bool(jnp.all(jnp.isneginf(st_seg.log_b_seg)))

    # Cross-gen reverse scan: table 0 spent at start then finishes at t=1 and starts fresh at t=2..3.
    # Table 1 unspent at start (a_start=0.20) with extreme L_t=1000 at t=1 so sum(psi) stays <= 1.
    a_start_1 = 0.20
    a_end_1 = 0.22
    alpha_seg_1 = 0.02 / (1.0 - a_start_1)
    log_al_1 = math.log(alpha_seg_1 * 1000.0)
    log_d_1 = math.log((1.0 - a_end_1) / (1.0 - a_start_1) + alpha_seg_1 * 1000.0)

    log_d_after = jnp.array(
        [
            [0.0, math.log(1.0)],
            [0.0, log_d_1],
            [math.log(0.98 + 0.04), log_d_1],
            [math.log(0.96 + 0.04 + 0.06), log_d_1],
        ],
        dtype=jnp.float32,
    )
    log_alpha_seg_l = jnp.array(
        [
            [-jnp.inf, -jnp.inf],
            [-jnp.inf, log_al_1],
            [math.log(0.04), -jnp.inf],
            [math.log(0.06), -jnp.inf],
        ],
        dtype=jnp.float32,
    )
    done_hanchan = jnp.array(
        [
            [False, False],
            [True, False],
            [False, False],
            [False, True],
        ],
        dtype=jnp.bool_,
    )
    spent_init = jnp.array([True, False], dtype=jnp.bool_)
    spent_tb = jnp.array(
        [[True, False], [True, False], [False, False], [False, False]], dtype=jnp.bool_
    )

    w_1d, psi_1d = compute_segment_weights_and_rb_psi(
        log_d_after, log_alpha_seg_l, done_hanchan, spent_init
    )
    w_2d, psi_2d = compute_segment_weights_and_rb_psi(
        log_d_after, log_alpha_seg_l, done_hanchan, spent_tb
    )
    np.testing.assert_allclose(np.asarray(w_1d), np.asarray(w_2d), atol=1.0e-7)
    np.testing.assert_allclose(np.asarray(psi_1d), np.asarray(psi_2d), atol=1.0e-7)

    # Pre-spent segment (t=0,1 on table 0) gets exact w=1, psi=0; fresh segment (t=2,3) gets exact w, psi.
    np.testing.assert_allclose(np.asarray(w_1d[:2, 0]), [1.0, 1.0], atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(psi_1d[:2, 0]), [0.0, 0.0], atol=1.0e-7)
    expected_d_fresh = 0.96 + 0.04 + 0.06
    np.testing.assert_allclose(np.asarray(w_1d[2:, 0]), [1.0 / expected_d_fresh] * 2, rtol=1.0e-6)
    np.testing.assert_allclose(
        np.asarray(psi_1d[2:, 0]), [0.04 / expected_d_fresh, 0.06 / expected_d_fresh], rtol=1.0e-6
    )
    # Cross-gen unspent table 1 with L_t=1000 still satisfies sum(psi) < 1.0 strictly!
    assert 0.0 < float(psi_1d[1, 1]) < 1.0
    assert float(jnp.sum(psi_1d[:, 1])) < 1.0
    assert 0.0 < float(w_1d[0, 1]) <= 4.0 / 3.0


def test_semantic_gate_detector_all_4_categories_and_edge_cases() -> None:
    """Verify all 4 disjoint semantic gates, strict matching, Win exclusion, and held-out mask."""
    # Batch of 11 distinct scenarios:
    # 0: Cat 0 Riichi vs Dama (multiple pairs -> picks max mass; ignores red-5/from_draw mismatch)
    # 1: Cat 0 rejected by require_dama_yaku=True -> falls through to Cat 2 Push vs Retreat!
    # 2: Cat 1 Call (CHI/PON/DAIMINKAN) vs Pass
    # 3: Cat 2 Push vs Retreat with multi-opp threats (opp1 riichi + opp2 2 open melds, opp3 calm)
    # 4: Cat 2 with NO opp threat -> ineligible
    # 5: Cat 3 Kan (ANKAN/KAKAN) vs Decline
    # 6: Win exclusion (RON alongside Call vs Pass) -> ineligible
    # 7: Win exclusion (TSUMO alongside Riichi vs Dama + Kan) -> ineligible
    # 8: Cat 0 low mass (< min_gate_mass) -> rejected
    # 9: Cat 1 degenerate arm (min(p, 1-p) < min_arm_prob) -> rejected
    # 10: Cat 2 East-1 vs South-1 restriction when push_require_south_or_oorasu=True
    B = 11
    pi0, legal, desc, tok = _make_empty_batch(B)

    # Row 0: Cat 0 with red-5 mismatch, from_draw mismatch, and two valid pairs (pair B has larger mass).
    # Face 4 (5m): black tedashi dama (slot 0) vs RED tedashi riichi (slot 1) -> red-5 MISMATCH
    # Face 14 (6p): black tsumogiri dama (slot 2) vs black tedashi riichi (slot 3) -> from_draw MISMATCH
    # Face 6 (7m): black tedashi dama (slot 4, p=0.08) vs black tedashi riichi (slot 5, p=0.07) -> mass 0.15
    # Face 13 (5p): RED tsumogiri dama (slot 6, p=0.08) vs RED tsumogiri riichi (slot 7, p=0.09) -> mass 0.17 (wins!)
    _set_cand(desc, legal, pi0, 0, 0, kind=1, face=4, red=0, from_draw=0, decl_riichi=0, prob=0.10)
    _set_cand(desc, legal, pi0, 0, 1, kind=3, face=4, red=1, from_draw=0, decl_riichi=1, prob=0.38)
    _set_cand(desc, legal, pi0, 0, 2, kind=2, face=14, red=0, from_draw=1, decl_riichi=0, prob=0.10)
    _set_cand(desc, legal, pi0, 0, 3, kind=3, face=14, red=0, from_draw=0, decl_riichi=1, prob=0.10)
    _set_cand(desc, legal, pi0, 0, 4, kind=1, face=6, red=0, from_draw=0, decl_riichi=0, prob=0.08)
    _set_cand(desc, legal, pi0, 0, 5, kind=3, face=6, red=0, from_draw=0, decl_riichi=1, prob=0.07)
    _set_cand(desc, legal, pi0, 0, 6, kind=2, face=13, red=1, from_draw=1, decl_riichi=0, prob=0.08)
    _set_cand(desc, legal, pi0, 0, 7, kind=3, face=13, red=1, from_draw=1, decl_riichi=1, prob=0.09)
    tok[0, [4, 6, 13, 14], 112] = 1.0

    # Row 1: Riichi/Dama pair on face 7 has NO dama yaku (col 112 = 0.0), opp1 in riichi,
    # face 1 is genbutsu to opp1 (G_0), face 7 is non-genbutsu best-shanten (G_1).
    _set_cand(desc, legal, pi0, 1, 0, kind=1, face=1, red=0, from_draw=0, decl_riichi=0, prob=0.35)
    _set_cand(desc, legal, pi0, 1, 1, kind=1, face=7, red=0, from_draw=0, decl_riichi=0, prob=0.25)
    _set_cand(desc, legal, pi0, 1, 2, kind=3, face=7, red=0, from_draw=0, decl_riichi=1, prob=0.40)
    tok[1, 35, 26] = 1.0  # opp 1 riichi
    tok[1, 1, 28] = 1.0  # face 1 genbutsu to opp 1
    tok[1, 7, 22] = 1.0  # face 7 best shanten
    tok[1, 7, 112] = 0.0  # NO dama yaku

    # Row 2: Cat 1 Call vs Pass (PASS=0, CHI=4, PON=5, DAIMINKAN=6).
    _set_cand(desc, legal, pi0, 2, 0, kind=0, face=-1, prob=0.55)
    _set_cand(desc, legal, pi0, 2, 1, kind=4, face=5, prob=0.20)
    _set_cand(desc, legal, pi0, 2, 2, kind=5, face=5, prob=0.15)
    _set_cand(desc, legal, pi0, 2, 3, kind=6, face=5, prob=0.10)

    # Row 3: Cat 2 multi-opp threats (opp 1 riichi col 26=1, opp 2 open melds col 33=0.5, opp 3 calm).
    # slot 0 (face 2): genb to opp1 & opp2 (NOT opp3) -> G_0
    # slot 1 (face 3): genb to opp1 ONLY, NOT opp2, NOT best shanten -> GATE_OUT
    # slot 2 (face 8): NOT genb to opp1/opp2, best shanten -> G_1
    # slot 3 (face 9): NOT genb, decl_riichi=1 (even with best_sh=0) -> G_1
    # slot 4 (face 2): genb to opp1 & opp2, decl_riichi=1 -> NOT in G_0 (and not non-genb) -> GATE_OUT
    _set_cand(desc, legal, pi0, 3, 0, kind=1, face=2, prob=0.30)
    _set_cand(desc, legal, pi0, 3, 1, kind=2, face=3, from_draw=1, prob=0.20)
    _set_cand(desc, legal, pi0, 3, 2, kind=1, face=8, prob=0.25)
    _set_cand(desc, legal, pi0, 3, 3, kind=3, face=9, decl_riichi=1, prob=0.15)
    _set_cand(desc, legal, pi0, 3, 4, kind=3, face=2, decl_riichi=1, prob=0.10)
    tok[3, 35, 26] = 1.0  # opp 1 riichi
    tok[3, 36, 33] = 0.5  # opp 2 has 2 open melds
    tok[3, 2, 28] = 1.0
    tok[3, 2, 34] = 1.0
    tok[3, 2, 40] = 0.0  # calm opp 3 ignored!
    tok[3, 3, 28] = 1.0
    tok[3, 3, 34] = 0.0  # unsafe to opp 2 -> NOT genbutsu to all threats!
    tok[3, 8, 22] = 1.0  # best shanten push

    # Row 4: Same discards as Row 3 but ZERO active opponent threats -> ineligible.
    _set_cand(desc, legal, pi0, 4, 0, kind=1, face=2, prob=0.50)
    _set_cand(desc, legal, pi0, 4, 1, kind=1, face=8, prob=0.50)
    tok[4, 2, 28] = 1.0
    tok[4, 8, 22] = 1.0
    tok[4, 36, 33] = 0.25  # only 1 open meld (< 0.5) -> not a threat

    # Row 5: Cat 3 Kan (ANKAN=7, KAKAN=8) vs Decline (discards).
    _set_cand(desc, legal, pi0, 5, 0, kind=1, face=10, prob=0.45)
    _set_cand(desc, legal, pi0, 5, 1, kind=2, face=11, from_draw=1, prob=0.25)
    _set_cand(desc, legal, pi0, 5, 2, kind=7, face=12, prob=0.20)
    _set_cand(desc, legal, pi0, 5, 3, kind=8, face=14, prob=0.10)

    # Row 6: Win exclusion (RON kind=9 alongside Call vs Pass).
    _set_cand(desc, legal, pi0, 6, 0, kind=0, prob=0.20)
    _set_cand(desc, legal, pi0, 6, 1, kind=5, face=5, prob=0.20)
    _set_cand(desc, legal, pi0, 6, 2, kind=9, face=5, prob=0.60)

    # Row 7: Win exclusion (TSUMO kind=10 alongside Riichi/Dama + Kan).
    _set_cand(desc, legal, pi0, 7, 0, kind=1, face=6, prob=0.15)
    _set_cand(desc, legal, pi0, 7, 1, kind=3, face=6, decl_riichi=1, prob=0.15)
    _set_cand(desc, legal, pi0, 7, 2, kind=7, face=12, prob=0.10)
    _set_cand(desc, legal, pi0, 7, 3, kind=10, face=6, prob=0.60)
    tok[7, 6, 112] = 1.0

    # Row 8: Cat 0 mass = 0.04 < min_gate_mass (0.05) -> rejected.
    _set_cand(desc, legal, pi0, 8, 0, kind=1, face=6, prob=0.02)
    _set_cand(desc, legal, pi0, 8, 1, kind=3, face=6, decl_riichi=1, prob=0.02)
    _set_cand(desc, legal, pi0, 8, 2, kind=1, face=20, prob=0.96)
    tok[8, 6, 112] = 1.0

    # Row 9: Cat 1 arm prob = 1e-5 < min_arm_prob (1e-4) -> rejected.
    _set_cand(desc, legal, pi0, 9, 0, kind=0, prob=1.0 - 1.0e-5)
    _set_cand(desc, legal, pi0, 9, 1, kind=5, face=5, prob=1.0e-5)

    # Row 10: Cat 2 in East 1 (row 38 col 0 = 1.0, col 1/2/9/10 = 0.0).
    _set_cand(desc, legal, pi0, 10, 0, kind=1, face=2, prob=0.50)
    _set_cand(desc, legal, pi0, 10, 1, kind=1, face=8, prob=0.50)
    tok[10, 35, 26] = 1.0
    tok[10, 2, 28] = 1.0
    tok[10, 8, 22] = 1.0
    tok[10, 38, 0] = 1.0

    detect_jit = jax.jit(detect_semantic_gates_dense_bk, static_argnames=("cfg",))
    sample_jit = jax.jit(sample_single_intervention_dense_bk, static_argnames=("cfg",))
    cfg = SingleIntervConfig()
    # Test both bfloat16 and uint16 raw BF16 bitcast inputs!
    tok_bf16 = jnp.asarray(tok, dtype=jnp.bfloat16)
    tok_u16 = jax.lax.bitcast_convert_type(tok_bf16, jnp.uint16)
    g01, cat_id, elig = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_bf16, cfg
    )
    g01_u16, cat_u16, elig_u16 = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_u16, cfg
    )
    np.testing.assert_array_equal(np.asarray(g01), np.asarray(g01_u16))
    np.testing.assert_array_equal(np.asarray(cat_id), np.asarray(cat_u16))
    np.testing.assert_array_equal(np.asarray(elig), np.asarray(elig_u16))

    g01_np = np.asarray(g01)
    cat_np = np.asarray(cat_id)
    elig_np = np.asarray(elig)

    # Cross-check row 0 against hydra3_v8.match_strict_riichi_dama_pairs.
    v8_m = v8_si.match_strict_riichi_dama_pairs(
        face=desc[0, :, 3].astype(np.int64),
        is_red=desc[0, :, 4] == 1,
        is_tsumogiri=desc[0, :, 5] == 1,
        is_riichi=desc[0, :, 6] == 1,
        is_discard=np.isin(desc[0, :, 1], [1, 2, 3]),
        legal_mask=legal[0],
        pi0=pi0[0].astype(np.float64),
    )
    assert bool(v8_m.eligible)
    assert int(v8_m.selected_dama_slot) == 6 and int(v8_m.selected_riichi_slot) == 7

    assert elig_np[0] and cat_np[0] == CAT_RIICHI_DAMA
    assert g01_np[0, 6] == GATE_G0 and g01_np[0, 7] == GATE_G1
    assert int(np.sum(g01_np[0] != GATE_OUT)) == 2

    # Row 1: require_dama_yaku=True skips Cat 0 and falls through to Cat 2!
    assert elig_np[1] and cat_np[1] == CAT_PUSH_RETREAT
    assert g01_np[1, 0] == GATE_G0 and g01_np[1, 1] == GATE_G1 and g01_np[1, 2] == GATE_G1

    # With require_dama_yaku=False, Row 1 picks Cat 0 (slots 1 vs 2)!
    cfg_no_yaku = SingleIntervConfig(require_dama_yaku=False)
    g01_ny, cat_ny, elig_ny = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_bf16, cfg_no_yaku
    )
    assert bool(elig_ny[1]) and int(cat_ny[1]) == CAT_RIICHI_DAMA
    assert int(g01_ny[1, 1]) == GATE_G0 and int(g01_ny[1, 2]) == GATE_G1

    # Row 2: Cat 1 Call vs Pass.
    assert elig_np[2] and cat_np[2] == CAT_CALL_PASS
    assert g01_np[2, 0] == GATE_G0
    assert list(g01_np[2, 1:4]) == [GATE_G1, GATE_G1, GATE_G1]

    # Row 3: Cat 2 multi-opp genbutsu.
    assert elig_np[3] and cat_np[3] == CAT_PUSH_RETREAT
    assert list(g01_np[3, :5]) == [GATE_G0, GATE_OUT, GATE_G1, GATE_G1, GATE_OUT]

    # Row 4: No threat -> ineligible.
    assert (not elig_np[4]) and cat_np[4] == CAT_NONE

    # Row 5: Cat 3 Kan vs Decline.
    assert elig_np[5] and cat_np[5] == CAT_KAN_DECLINE
    assert list(g01_np[5, :4]) == [GATE_G0, GATE_G0, GATE_G1, GATE_G1]

    # Rows 6, 7: Win exclusion; Rows 8, 9: mass/arm thresholds.
    for row_i in (6, 7, 8, 9):
        assert (not elig_np[row_i]) and cat_np[row_i] == CAT_NONE
        assert np.all(g01_np[row_i] == GATE_OUT)

    # Row 10: allowed by default, blocked in East-1 when push_require_south_or_oorasu=True.
    assert elig_np[10] and cat_np[10] == CAT_PUSH_RETREAT
    cfg_south = SingleIntervConfig(push_require_south_or_oorasu=True)
    _, cat_s, elig_s = detect_jit(
        jnp.asarray(pi0), jnp.asarray(legal), jnp.asarray(desc), tok_bf16, cfg_south
    )
    assert (not bool(elig_s[10])) and int(cat_s[10]) == CAT_NONE
    tok_south = tok.copy()
    tok_south[10, 38, 1] = 1.0  # South round
    _, cat_s2, elig_s2 = detect_jit(
        jnp.asarray(pi0),
        jnp.asarray(legal),
        jnp.asarray(desc),
        jnp.asarray(tok_south, dtype=jnp.bfloat16),
        cfg_south,
    )
    assert bool(elig_s2[10]) and int(cat_s2[10]) == CAT_PUSH_RETREAT

    # Held-out and inactive lane exclusion in sampler: state stays completely untouched!
    st0 = init_table_exploration_state(B)
    old_lp = jnp.asarray(_probs_to_logp(pi0, legal))
    heldout = jnp.array([True, False, True, False, False, True, False, False, False, False, False])
    active = jnp.array([True, True, True, False, True, True, True, True, True, True, True])
    cfg_hi = SingleIntervConfig(eps_cats=(0.24, 0.24, 0.24, 0.24), hazards=(1.0, 1.0, 1.0, 1.0))
    res = sample_jit(
        jax.random.PRNGKey(123),
        old_lp,
        jnp.asarray(legal),
        jnp.asarray(desc),
        tok_bf16,
        st0,
        cfg_hi,
        active_mask=active,
        heldout_mask=heldout,
    )
    for blocked_i in (0, 2, 3, 5):
        assert not bool(res.elig_mask[blocked_i])
        assert not bool(res.trigger_now[blocked_i])
        assert float(res.next_state.a_cum[blocked_i]) == 0.0
        assert bool(jnp.isneginf(res.next_state.log_b_cum[blocked_i]))
        assert int(jnp.sum(res.next_state.cat_k[blocked_i])) == 0
        assert float(res.log_d_after[blocked_i]) == 0.0
        assert bool(jnp.isneginf(res.log_alpha_seg_l[blocked_i]))
    assert bool(res.elig_mask[1]) and bool(res.elig_mask[10])
