from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_ROW,
        Any,
        Path,
        _base_turn_batch,
        _masked_log_softmax_probs,
        _merge_twin_logits,
        _pairwise_discard_twins,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        json,
        math,
        np,
        tempfile,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_ROW,
        Any,
        Path,
        _base_turn_batch,
        _masked_log_softmax_probs,
        _merge_twin_logits,
        _pairwise_discard_twins,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        json,
        math,
        np,
        tempfile,
    )


def test_r3b_twin_logaddexp_mass_conservation_and_prior_pinning() -> None:
    """Verify exact twin logaddexp mass conservation (R3 1v3_q2_s1 t=128) & Q==0 prior pinning."""
    # 1. Exact mass conservation: discard X=0.361, tsumogiri X=0.350, other=0.289 -> 0.711 / 0.289.
    p_d, p_t, p_o = 0.361, 0.350, 0.289
    lg = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, 0], lg[0, 1], lg[0, 2] = math.log(p_d), math.log(p_t), math.log(p_o)
    desc = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[0, 0, DESC_COL_KIND], desc[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 7
    desc[0, 1, DESC_COL_KIND], desc[0, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 7
    desc[0, 2, DESC_COL_KIND], desc[0, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 19
    lc = np.array([3], dtype=np.int32)
    act_ok = jnp.asarray(np.arange(MAX_ACTIONS_BK)[None, :] < lc[:, None])

    is_twin_ij, is_dup_twin = _pairwise_discard_twins(jnp.asarray(desc), act_ok, jnp.asarray(lg))
    act_canon = act_ok & (~is_dup_twin)
    lg_merged = _merge_twin_logits(jnp.asarray(lg), is_twin_ij, act_canon, is_dup_twin)
    _, pi_canon = _masked_log_softmax_probs(lg_merged, act_canon)
    pi_c = np.asarray(pi_canon[0])
    assert abs(float(pi_c[0]) - 0.711) < 1.0e-5, f"Expected pi_canon[X]=0.711, got {pi_c[0]:.6f}"
    assert float(pi_c[1]) == 0.0, f"Duplicate twin slot must be masked, got {pi_c[1]:.6f}"
    assert abs(float(pi_c[2]) - 0.289) < 1.0e-5, f"Expected non-twin=0.289, got {pi_c[2]:.6f}"

    # 2. Twin mass conservation preserves guard_min_pi (prevents 1.54x non-twin inflation bypass).
    lg_g = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_g[0, 0], lg_g[0, 1], lg_g[0, 2], lg_g[0, 3] = (
        math.log(0.45),
        math.log(0.44),
        math.log(0.06),
        math.log(0.05),
    )
    desc_g = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_g[0, 0, DESC_COL_KIND], desc_g[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 7
    desc_g[0, 1, DESC_COL_KIND], desc_g[0, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 7
    desc_g[0, 2, DESC_COL_KIND], desc_g[0, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 19
    desc_g[0, 3, DESC_COL_KIND], desc_g[0, 3, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 25
    k_w = 16
    q_g = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_g[0, :, 2] = 0.60  # huge Q on 6% non-twin (< guard_min_pi=0.08) -> must still be vetoed!
    w = jnp.full((1, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((1,), dtype=jnp.float32)
    tgt_g = compute_purified_search_target(
        jnp.asarray(lg_g),
        jnp.array([4], dtype=jnp.int32),
        jnp.asarray(q_g),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg_g),
        desc_bk=jnp.asarray(desc_g),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        guard_min_pi=0.08,
    )
    assert int(tgt_g.best_idx[0]) == 0 and not bool(tgt_g.override_mask[0]), (
        "6% non-twin must stay vetoed by guard_min_pi=0.08 instead of inflating above 0.08"
    )

    # 3. Q == 0 and c_q == 0 pin prior_best to exact 0-ply argmax even when twin sum exceeds top-1!
    p_x0, p_x1, p_y = 0.28, 0.27, 0.45  # true 0-ply argmax is slot 2 (0.45), twin sum is 0.55!
    lg_pin = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_pin[0, 0], lg_pin[0, 1], lg_pin[0, 2] = math.log(p_x0), math.log(p_x1), math.log(p_y)
    tgt_q0 = compute_purified_search_target(
        jnp.asarray(lg_pin),
        jnp.asarray(lc),
        jnp.zeros((1, k_w, MAX_ACTIONS_BK), dtype=jnp.float32),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg_pin),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.0,
        enable_safety_guard=False,
    )
    assert int(tgt_q0.best_idx[0]) == 2, (
        f"Q == 0 must pin exact 0-ply argmax (slot 2), got {int(tgt_q0.best_idx[0])}"
    )
    assert not bool(tgt_q0.override_mask[0])
    assert np.allclose(np.asarray(tgt_q0.sigma_star[0, :3]), [p_x0, p_x1, p_y], atol=1.0e-5)

    q_nonzero = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_nonzero[0, :, 0] = 0.50
    tgt_cq0 = compute_purified_search_target(
        jnp.asarray(lg_pin),
        jnp.asarray(lc),
        jnp.asarray(q_nonzero),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg_pin),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.0,
        welch_z0=0.0,
        enable_safety_guard=False,
    )
    assert int(tgt_cq0.best_idx[0]) == 2 and not bool(tgt_cq0.override_mask[0])
    assert np.allclose(np.asarray(tgt_cq0.sigma_star[0, :3]), [p_x0, p_x1, p_y], atol=1.0e-5)

    # Shortlist m=1 must also pin true 0-ply argmax (slot 2), never flip to merged twin slot 0.
    cfg_m1 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=1,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord_m1 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_m1, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    sl_m1 = coord_m1._build_shortlist_mask(
        lg_pin,
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.float32),
        lc,
        np.zeros((1, MAX_ACTIONS_BK), dtype=np.bool_),
        desc_arr=desc,
    )
    assert bool(sl_m1[0, 2]) and int(np.sum(sl_m1[0])) == 1


def test_r3b_replay_logger_11_search_fields_and_dir_split() -> None:
    """Verify ReplayLogger preserves all 11 search_meta fields & splits 1v3/3v1 budget evenly."""
    from hydra3_tpu.ext.replay_logger import ReplayLogger

    class _MockExtPool:
        batch_per_cohort = 6

        def debug_cohort_summary(self, _cohort: int) -> dict[str, np.ndarray]:
            return {
                "lane_quad": np.array([0, 1, 2, 0, 1, 2], dtype=np.int32),
                "lane_dir": np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
                "lane_seat": np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
                "hero_nn_lanes": np.arange(6, dtype=np.int32),
            }

    tok = np.zeros((6, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok[:, TOK_HERO_SEAT_ROW, 20] = 1.0  # 1st place
    tok[:, TOK_MATCH_ROW, 0] = 1.0  # East
    tok[:, TOK_MATCH_ROW, 3] = 1.0  # E1
    desc = np.zeros((6, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, 0, DESC_COL_KIND], desc[:, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc[:, 1, DESC_COL_KIND], desc[:, 1, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 9
    lc = np.full((6,), 2, dtype=np.int32)
    prep = {
        "cohort_done": False,
        "n_hero": 6,
        "hero_tok_pad128_u16": tok,
        "hero_desc_bk": desc,
        "hero_legal_counts": lc,
    }
    logits = np.full((6, MAX_ACTIONS_BK), -10.0, dtype=np.float32)
    logits[:, 0], logits[:, 1] = 1.0, 0.5
    chosen = np.array([1, 0, 0, 1, 0, 0], dtype=np.int32)
    search_meta: dict[str, np.ndarray] = {
        "logits": logits,
        "base_action": np.zeros((6,), dtype=np.int32),
        "search_action": chosen,
        "hard_turn": np.array([True, False, False, True, False, False], dtype=np.bool_),
        "stage2_used": np.array([True, False, False, True, False, False], dtype=np.bool_),
        "q_s1_base": np.array([0.12345, 0.0, 0.0, -0.25, 0.0, 0.0], dtype=np.float32),
        "q_s1_cand": np.array([0.23456, 0.0, 0.0, 0.31, 0.0, 0.0], dtype=np.float32),
        "q_s2_base": np.array([0.11111, 0.0, 0.0, -0.15, 0.0, 0.0], dtype=np.float32),
        "q_s2_cand": np.array([0.34567, 0.0, 0.0, 0.42, 0.0, 0.0], dtype=np.float32),
        "z_crn": np.array([2.71828, 0.0, 0.0, np.nan, 0.0, 0.0], dtype=np.float32),
        "gamma": np.array([0.87654, 0.0, 0.0, 0.91, 0.0, 0.0], dtype=np.float32),
        "latched_frac": np.array([0.625, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        "di_base": np.array([0.0412, 0.0, 0.0, 0.012, 0.0, 0.0], dtype=np.float32),
        "di_cand": np.array([0.0189, 0.0, 0.0, 0.005, 0.0, 0.0], dtype=np.float32),
        "is_lw": np.array([False, False, False, True, False, False], dtype=np.bool_),
        "is_sashikomi": np.array([True, False, False, False, False, False], dtype=np.bool_),
    }

    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "replays.jsonl"
        logger = ReplayLogger(out_p, max_games=4, opp_type="mortal0308", expected_1v3_games=1024)
        logger.on_cohort_prepared(0, _MockExtPool(), prep)
        logger.on_hero_actions(0, prep, chosen, search_meta=search_meta)
        logger.finalize()

        def _reject_nan(tok_s: str) -> Any:
            raise ValueError(f"Invalid non-finite JSON token: {tok_s}")

        rows = [
            json.loads(line, parse_constant=_reject_nan)
            for line in out_p.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    assert len(rows) == 4, f"Expected 4 games written, got {len(rows)}"
    dir_counts = {"1v3": 0, "3v1": 0}
    by_id = {}
    for row in rows:
        dir_counts[row["dir"]] += 1
        by_id[row["game_id"]] = row
    assert dir_counts == {"1v3": 2, "3v1": 2}, f"Expected 2/2 1v3/3v1 split, got {dir_counts}"

    # Slot 0 (1v3_q0_s0): finite override -> ALL 11 new fields present as plain float/bool!
    s0 = by_id["1v3_q0_s0"]["turns"][0]["search"]
    expected_11: dict[str, tuple[type, Any]] = {
        "q_s1_base": (float, 0.1235),
        "q_s1_cand": (float, 0.2346),
        "q_s2_base": (float, 0.1111),
        "q_s2_cand": (float, 0.3457),
        "z_crn": (float, 2.7183),
        "gamma": (float, 0.8765),
        "latched_frac": (float, 0.625),
        "di_base": (float, 0.0412),
        "di_cand": (float, 0.0189),
        "is_lw": (bool, False),
        "is_sashikomi": (bool, True),
    }
    for k_name, (exp_t, exp_v) in expected_11.items():
        assert k_name in s0, f"Missing search_meta field {k_name!r} in replay turn"
        assert type(s0[k_name]) is exp_t, f"Expected {exp_t} for {k_name}, got {type(s0[k_name])}"
        assert s0[k_name] == exp_v, f"{k_name}: got {s0[k_name]!r}, expected {exp_v!r}"

    # Slot 1 (1v3_q1_s0): non-override -> no "search" block.
    assert "search" not in by_id["1v3_q1_s0"]["turns"][0]

    # Slot 3 (3v1_q0_s1): NaN z_crn skipped cleanly while other 10 fields preserved.
    s3 = by_id["3v1_q0_s1"]["turns"][0]["search"]
    assert "z_crn" not in s3, "NaN float must be omitted for valid JSON"
    assert s3["is_lw"] is True and s3["is_sashikomi"] is False
    assert s3["q_s2_cand"] == 0.42 and s3["latched_frac"] == 1.0


def test_r3b_speed_defaults_and_e1_e3_safe_skip() -> None:
    """Verify Wave-5/Round-3B speed CLI defaults and E1-E3 safe early Stage-2 skip encoding."""
    dflt = eval_search_tpu.SearchEvalConfig()
    assert dflt.cohort_batch == 1024
    assert dflt.k1_worlds == 32 and dflt.k_worlds == 32
    assert dflt.rollout_depth == 8 and dflt.oorasu_rollout_depth == 12
    assert dflt.lw_exact_max == 0
    assert dflt.dynamic_shortlist_m is True
    assert dflt.use_split_half_guard is True
    assert abs(dflt.margin_thr - 1.15) < 1.0e-7
    assert abs(dflt.margin_delta - 0.013) < 1.0e-7
    assert abs(dflt.dedup_margin_gate - 0.65) < 1.0e-7
    assert abs(dflt.s1_disagree_z_min - 0.45) < 1.0e-7
    assert eval_search_tpu._resolve_s2_buckets(2048) == (64, 128, 256, 512, 768, 1024, 1536, 2048)

    # Rows 0..2: E1/E2/E3 safe pure discard (lw=30 > 20, wide margin 1.5 > 0.65) -> True!
    # Row 3: E4 (col 6) -> False!
    # Row 4: S1 (col 1 + col 3 + col 108) -> False!
    # Row 5: E3 with lw=20 (not > 20) -> False!
    lg, lc, desc, tok = _base_turn_batch(6)
    lg[:, 0], lg[:, 1] = 1.5, 0.0
    for r_i in range(6):
        desc[r_i, :, DESC_COL_PRIMARY_FACE] = np.arange(MAX_ACTIONS_BK, dtype=np.int8) % 34
    tok[0, TOK_MATCH_ROW, 0], tok[0, TOK_MATCH_ROW, 3] = 1.0, 1.0  # E1
    tok[1, TOK_MATCH_ROW, 0], tok[1, TOK_MATCH_ROW, 4] = 1.0, 1.0  # E2
    tok[2, TOK_MATCH_ROW, 0], tok[2, TOK_MATCH_ROW, 5] = 1.0, 1.0  # E3
    tok[3, TOK_MATCH_ROW, 0], tok[3, TOK_MATCH_ROW, 6] = 1.0, 1.0  # E4
    tok[4, TOK_MATCH_ROW, 1], tok[4, TOK_MATCH_ROW, 3] = 1.0, 1.0  # S1
    tok[4, TOK_MATCH_ROW, 108] = 1.0
    tok[5, TOK_MATCH_ROW, 0], tok[5, TOK_MATCH_ROW, 5] = 1.0, 1.0  # E3 (lw=20)
    valid = np.arange(MAX_ACTIONS_BK, dtype=np.int32)[None, :] < lc[:, None]
    f_arr = np.zeros((6,), dtype=np.bool_)
    lw_arr = np.array([30, 30, 30, 30, 30, 20], dtype=np.int32)
    skip = eval_search_tpu._compute_safe_early_s2_skip_mask_np(
        lg, lc, desc, tok, valid, f_arr, f_arr, lw_arr
    )
    expected = np.array([True, True, True, False, False, False], dtype=np.bool_)
    assert np.array_equal(skip, expected), f"E1-E3 skip got={skip} expected={expected}"
