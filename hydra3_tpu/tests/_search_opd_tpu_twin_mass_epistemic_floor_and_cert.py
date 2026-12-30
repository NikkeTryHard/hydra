from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_ANKAN,
        KIND_DISCARD,
        KIND_PASS,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_IS_HAITEI,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_COL_STILL_4TH_ENDS,
        TOK_MATCH_ROW,
        TOK_SEAT_COL_RIICHI,
        Any,
        _base_turn_batch,
        compute_purified_search_target,
        eval_search_tpu,
        extract_public_turn_flags,
        jax,
        jnp,
        math,
        np,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_ANKAN,
        KIND_DISCARD,
        KIND_PASS,
        KIND_RON,
        KIND_TSUMO,
        KIND_TSUMOGIRI,
        MAX_ACTIONS_BK,
        MAX_EVENTS,
        PRIV_EXTRA_COLS,
        PUBLIC_WIRE_WIDTH,
        SEQ_LEN,
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_COL_CERT_BOTTOM,
        TOK_MATCH_COL_IS_HAITEI,
        TOK_MATCH_COL_LIVE_WALL_LT4,
        TOK_MATCH_COL_STILL_4TH_ENDS,
        TOK_MATCH_ROW,
        TOK_SEAT_COL_RIICHI,
        Any,
        _base_turn_batch,
        compute_purified_search_target,
        eval_search_tpu,
        extract_public_turn_flags,
        jax,
        jnp,
        math,
        np,
    )


def test_s0c_twin_mass_merge_shortlist_dedup_and_sashikomi() -> None:
    """Verify RC-4 twin mass merge (Replay #01 fix), shortlist dedup, and Oorasu Sashikomi slot."""
    # Replay #01 scenario: safe 1m split 44.7% (DISCARD) + 40.9% (TSUMOGIRI) vs live 6s 14.4%.
    p_d1, p_t1, p_6s = 0.447, 0.409, 0.144
    lg = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg[0, 0] = math.log(p_d1)
    lg[0, 1] = math.log(p_t1)
    lg[0, 2] = math.log(p_6s)
    desc = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[0, 0, DESC_COL_KIND], desc[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc[0, 1, DESC_COL_KIND], desc[0, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 0
    desc[0, 2, DESC_COL_KIND], desc[0, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 23
    lc = np.array([3], dtype=np.int32)

    # Mild Q edge for 6s (+0.10) would beat unmerged 44.7% (-ln(2) handicap), but NOT merged 85.6%!
    k_w = 16
    q0 = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q0[0, :, 2] = 0.10
    w = jnp.full((1, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((1,), dtype=jnp.float32)

    tgt = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q0),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.07,
        beta_eq=0.02,
        c_q=0.45,
        welch_z0=0.0,
    )
    sig = np.asarray(tgt.sigma_star[0])
    assert int(tgt.best_idx[0]) == 0, (
        f"Merged 85.6% twin 1m must stay #1, got {int(tgt.best_idx[0])}"
    )
    assert not bool(tgt.override_mask[0])
    assert abs(float(np.sum(sig[:3])) - 1.0) < 1.0e-5
    assert float(sig[0] + sig[1]) > float(sig[2])

    # Verify exact zero-bias sigma* == pi at Q == 0 with twin merge.
    tgt_zero = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.zeros_like(jnp.asarray(q0)),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.07,
        beta_eq=0.02,
        welch_z0=0.0,
    )
    assert np.allclose(np.asarray(tgt_zero.sigma_star[0, :3]), [p_d1, p_t1, p_6s], atol=1.0e-5)

    # Shortlist deduplication + Oorasu Sashikomi slot test (hero_rank <= 3 & rud > 0.015):
    # 5 legal actions: slots 0 & 1 are twins of face 0; slot 2 face 5; slot 3 face 10 (Sashikomi);
    # slot 4 face 15. Row 0: rank 2, rud=0.010 <= 0.015 (skip); Row 1: rank 3, rud=0.22 > 0.015
    # (take slot 3); Row 2: rank 4 (4th place), rud=0.22 > 0.015 (strictly exclude!).
    cfg = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        shortlist_m=3,
        k1_worlds=8,
        k_worlds=4,
        wave_size=16,
        allow_self_eq=True,
    )
    coord = eval_search_tpu.DesignCSearchCoordinator(
        cfg, actor_forward_fn=lambda *_: {"action_logits": np.zeros((1, 32), np.float32)}
    )
    lg_sl = np.full((3, MAX_ACTIONS_BK), -10.0, dtype=np.float32)
    lg_sl[:, :5] = [2.0, 1.9, 1.0, -1.0, 0.5]
    q_sl = np.zeros((3, MAX_ACTIONS_BK), dtype=np.float32)
    desc_sl = np.zeros((3, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_sl[:, 0, DESC_COL_KIND], desc_sl[:, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc_sl[:, 1, DESC_COL_KIND], desc_sl[:, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 0
    desc_sl[:, 2, DESC_COL_KIND], desc_sl[:, 2, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 5
    desc_sl[:, 3, DESC_COL_KIND], desc_sl[:, 3, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 10
    desc_sl[:, 4, DESC_COL_KIND], desc_sl[:, 4, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 15
    rud = np.zeros((3, 34), dtype=np.float32)
    rud[0, 10] = 0.010  # below 0.015 threshold
    rud[1, 10] = 0.22  # above 0.015 threshold on 3rd place -> include!
    rud[2, 10] = 0.22  # above 0.015 threshold on 4th place -> exclude!
    sl_m = coord._build_shortlist_mask(
        lg_sl,
        q_sl,
        np.full((3,), 5, dtype=np.int32),
        np.zeros((3, MAX_ACTIONS_BK), dtype=np.bool_),
        desc_arr=desc_sl,
        ron_util_delta=rud,
        is_oorasu=np.array([True, True, True], dtype=np.bool_),
        hero_rank=np.array([2, 3, 4], dtype=np.int32),
    )
    assert bool(np.all(sl_m[:, 0])) and not bool(np.any(sl_m[:, 1])), (
        "Duplicate twin slot 1 must be deduplicated across all rows"
    )
    assert not bool(sl_m[0, 3]), "rud=0.010 <= 0.015 must NOT take a Sashikomi slot"
    assert bool(sl_m[1, 3]), "Oorasu rank-3 rud=0.22 > 0.015 must take a Sashikomi slot"
    assert not bool(sl_m[2, 3]), "Oorasu 4th-place hero_rank=4 must NOT take a Sashikomi slot"
    assert np.array_equal(np.sum(sl_m, axis=-1), np.array([3, 3, 3]))

    tok_rk = np.zeros((4, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    for r_i in range(4):
        tok_rk[r_i, TOK_HERO_SEAT_ROW, 20 + r_i] = 1.0
    assert np.array_equal(eval_search_tpu._extract_hero_rank_np(tok_rk), np.array([1, 2, 3, 4]))


def test_s0c_epistemic_floor_and_4way_safety_guard() -> None:
    """Verify RC-2 se_eff epistemic floor, 4-way safety guard, and split-half sign agreement."""
    k_w = 16
    w = jnp.full((5, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((5,), dtype=jnp.float32)
    lc = np.full((5,), 3, dtype=np.int32)
    lg = np.full((5, MAX_ACTIONS_BK), -20.0, dtype=np.float32)
    desc = np.zeros((5, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    desc[:, 0, DESC_COL_PRIMARY_FACE] = 0
    desc[:, 1, DESC_COL_PRIMARY_FACE] = 5
    desc[:, 2, DESC_COL_PRIMARY_FACE] = 10

    # Row 0: tiny mu=0.015 with 0 sampling variance -> epistemic floor sigma_epi=0.015 caps z=1.0 < 2.0 -> VETO!
    lg[0, :3] = [0.2, 0.0, -5.0]
    # Row 1: low prior candidate pi(1) ~ 0.05 < 0.12 even with huge Q -> VETO!
    lg[1, :3] = [2.9, 0.0, -5.0]
    # Row 2: Ankan candidate with pi(1) ~ 0.22 (< 0.30 Ankan floor) -> VETO!
    lg[2, :3] = [1.26, 0.0, -5.0]
    desc[2, 1, DESC_COL_KIND] = KIND_ANKAN
    # Row 3: split-half sign disagreement (even worlds: +0.50, odd worlds: -0.05) -> VETO!
    lg[3, :3] = [0.2, 0.0, -5.0]
    # Row 4: clean strong override (pi(1) ~ 0.35 >= 0.08, both halves +0.45, z >> 2.5) -> ALLOW!
    lg[4, :3] = [0.6, 0.0, -5.0]

    q0 = np.zeros((5, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q0[0, :, 1] = 0.015
    q0[1, :, 1] = 0.80
    q0[2, :, 1] = 0.60
    q0[3, 0::2, 1] = 0.50
    q0[3, 1::2, 1] = -0.05
    q0[4, :, 1] = 0.45

    tgt = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q0),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        tau_opd=0.07,
        beta_eq=0.02,
        c_q=0.45,
        welch_z0=1.50,
        sigma_epi=0.015,
        enable_safety_guard=True,
    )
    best = np.asarray(tgt.best_idx)
    ov = np.asarray(tgt.override_mask)
    assert float(tgt.z_crn[0]) < 1.5, f"Epistemic floor failed on row 0: z={float(tgt.z_crn[0])}"
    assert int(best[0]) == 0 and not bool(ov[0]), "Row 0 (z < 2.0 under sigma_epi) must veto"
    assert int(best[1]) == 0 and not bool(ov[1]), "Row 1 (pi_cand < 0.12) must veto"
    assert int(best[2]) == 0 and not bool(ov[2]), "Row 2 (Ankan pi_cand < 0.30) must veto"
    assert int(best[3]) == 0 and not bool(ov[3]), "Row 3 (split-half sign clash) must veto"
    assert int(best[4]) == 1 and bool(ov[4]), "Row 4 (clean strong override) must pass guard"


def test_s0c_k1_gt_k2_mfmc_cv_variance_reduction_and_latched_blend() -> None:
    """Verify nested CRN K1=128 > K2=32 MFMC CV reduces estimator MSE vs plain K2 average."""
    rng = np.random.default_rng(2026)
    n_trials, k1, k2 = 64, 128, 32
    true_u = np.array([0.10, 0.25, -0.05], dtype=np.float32)

    # Correlated Stage-1 PrivQ (q0) and Stage-2 rollout (u_leaf) sharing nested K2 worlds.
    z_world = rng.normal(0.0, 0.40, size=(n_trials, k1, 3)).astype(np.float32)
    q0 = np.zeros((n_trials, k1, MAX_ACTIONS_BK), dtype=np.float32)
    q0[:, :, :3] = true_u[None, None, :] + z_world
    u_leaf = np.zeros((n_trials, k2, MAX_ACTIONS_BK), dtype=np.float32)
    eps_s2 = rng.normal(0.0, 0.12, size=(n_trials, k2, 3)).astype(np.float32)
    u_leaf[:, :, :3] = true_u[None, None, :] + 0.90 * z_world[:, :k2, :] + eps_s2

    lc = jnp.full((n_trials,), 3, dtype=jnp.int32)
    lg = jnp.zeros((n_trials, MAX_ACTIONS_BK), dtype=jnp.float32)
    w1 = jnp.full((n_trials, k1), 1.0 / k1, dtype=jnp.float32)
    ones = jnp.ones((n_trials,), dtype=jnp.float32)
    sl = np.zeros((n_trials, MAX_ACTIONS_BK), dtype=np.bool_)
    sl[:, :3] = True

    tgt_mfmc = compute_purified_search_target(
        lg,
        lc,
        jnp.asarray(q0),
        w1,
        ones,
        ones,
        shortlist_mask=jnp.asarray(sl),
        u_leaf=jnp.asarray(u_leaf),
        q_1ply=jnp.asarray(q0[:, :k2, :]),
        eq_logits=lg,
        stage2_rollout_blend=1.0,
    )
    q_mfmc = np.asarray(tgt_mfmc.q_completed[:, :3])
    q_plain = np.mean(u_leaf[:, :, :3], axis=1)
    mse_mfmc = float(np.mean((q_mfmc - true_u[None, :]) ** 2))
    mse_plain = float(np.mean((q_plain - true_u[None, :]) ** 2))
    assert mse_mfmc < 0.65 * mse_plain, (
        f"Nested K1>K2 MFMC CV must cut variance strongly: mse_mfmc={mse_mfmc:.5f} vs plain={mse_plain:.5f}"
    )

    # Verify leaf_latched-aware stage2_rollout_blend: 0.50 on open leaves, 1.0 on latched leaves.
    q0_b = np.zeros((1, 4, MAX_ACTIONS_BK), dtype=np.float32)
    u_b = np.zeros((1, 4, MAX_ACTIONS_BK), dtype=np.float32)
    u_b[0, :, 0] = 1.0  # latched -> keeps 1.0
    u_b[0, :, 1] = 1.0  # open -> blended 0.50 * 0.0 + 0.50 * 1.0 = 0.50
    lat_b = np.zeros((1, 4, MAX_ACTIONS_BK), dtype=np.bool_)
    lat_b[0, :, 0] = True
    sl_b = np.zeros((1, MAX_ACTIONS_BK), dtype=np.bool_)
    sl_b[0, :2] = True
    tgt_b = compute_purified_search_target(
        jnp.zeros((1, MAX_ACTIONS_BK), dtype=jnp.float32),
        jnp.array([2], dtype=jnp.int32),
        jnp.asarray(q0_b),
        jnp.full((1, 4), 0.25, dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        jnp.ones((1,), dtype=jnp.float32),
        shortlist_mask=jnp.asarray(sl_b),
        u_leaf=jnp.asarray(u_b),
        leaf_latched=jnp.asarray(lat_b),
        eq_logits=jnp.zeros((1, MAX_ACTIONS_BK), dtype=jnp.float32),
        stage2_rollout_blend=0.50,
    )
    assert abs(float(tgt_b.q_completed[0, 0]) - 1.0) < 1.0e-5
    assert abs(float(tgt_b.q_completed[0, 1]) - 0.5) < 1.0e-5

    # Verify stratified K1->K2 defensive nesting keeps exact defensive ratio in prefix 0..K2-1.
    perm = eval_search_tpu._stratified_k1_to_k2_perm(128, 32, 20)
    assert perm is not None and perm.shape == (128,) and np.unique(perm).size == 128
    n_def_prefix = int(np.sum(perm[:32] >= 108))
    assert n_def_prefix == 5, f"Expected 5/32 defensive worlds matching 20/128, got {n_def_prefix}"


def test_s0c_ura_certified_certbottom_and_lw3_keiten_routing() -> None:
    """Verify RC-7 unified CertBottom preserves Riichi Ron and liveWall<=3 Keiten routing."""
    # Row 0: Tsumo with col 114=1 -> SUPPRESSED in both search_opd_tpu & eval_search_tpu.
    # Row 1: Riichi Ron with col 116=1, hero_riichi=1 -> MUST NOT BE SUPPRESSED (ura escape!).
    # Row 2: Non-Riichi Ron with col 116=1, hero_riichi=0, haitei=0 -> SUPPRESSED (0 ura!).
    # Row 3: Non-Riichi Houtei Ron with col 116=1, haitei=1 -> NOT suppressed (live_wall==0).
    logits, lc, desc, tok = _base_turn_batch(4)
    lc[:] = 2
    desc[0, 0, DESC_COL_KIND], desc[0, 1, DESC_COL_KIND] = KIND_TSUMO, KIND_DISCARD
    tok[0, TOK_MATCH_ROW, TOK_MATCH_COL_CERT_BOTTOM] = 1.0

    desc[1, 0, DESC_COL_KIND], desc[1, 1, DESC_COL_KIND] = KIND_RON, KIND_PASS
    tok[1, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0
    tok[1, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RIICHI] = 1.0

    desc[2, 0, DESC_COL_KIND], desc[2, 1, DESC_COL_KIND] = KIND_RON, KIND_PASS
    tok[2, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0

    desc[3, 0, DESC_COL_KIND], desc[3, 1, DESC_COL_KIND] = KIND_RON, KIND_PASS
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_STILL_4TH_ENDS] = 1.0
    tok[3, TOK_MATCH_ROW, TOK_MATCH_COL_IS_HAITEI] = 1.0

    flags_j = extract_public_turn_flags(jnp.asarray(desc), jnp.asarray(lc), jnp.asarray(tok))
    _, cb_np, _, _, _, _ = eval_search_tpu._stage0_flags_and_hard_mask_np(
        logits, lc, desc, tok, margin_thr=1.40
    )
    cb_j = np.asarray(flags_j.cert_bottom_mask)
    assert np.array_equal(cb_j, cb_np), "search_opd_tpu and eval_search_tpu CertBottom diverged!"
    assert bool(cb_np[0, 0]), "Row 0 ura-certified Tsumo must be suppressed"
    assert not bool(cb_np[1, 0]), "Row 1 Riichi Ron must NOT be suppressed on pre-ura col 116!"
    assert bool(cb_np[2, 0]), "Row 2 non-Riichi non-Haitei Ron must be suppressed"
    assert not bool(cb_np[3, 0]), "Row 3 Houtei Ron (live_wall==0) must not be blindly suppressed"

    # Verify Pluribus multi-style world assignment (50% blueprint + 25% style1 + 25% style2).
    smap2 = eval_search_tpu._build_world_style_map(32, 2)
    assert int(np.sum(smap2 == 0)) == 16
    assert int(np.sum(smap2 == 1)) == 8
    assert int(np.sum(smap2 == 2)) == 8

    # Verify liveWall == 0 analytical routing bypasses BOTH Stage-1 PrivQ and Stage-2 rollout!
    class _Lw3MockPool:
        def __init__(self) -> None:
            self.lw3_calls = 0
            self.rollout_calls = 0
            self.sample_k_seen: list[int] = []

        def sample_worlds(
            self, game_indices: np.ndarray, k_worlds: int, **_: Any
        ) -> dict[str, np.ndarray]:
            gn = int(game_indices.shape[0])
            self.sample_k_seen.append(int(k_worlds))
            return {
                "priv_extra": np.zeros((gn, k_worlds, SEQ_LEN, PRIV_EXTRA_COLS), dtype=np.float32),
                "world_valid": np.ones((gn, k_worlds), dtype=np.uint8),
                "log_lik_delta": np.zeros((gn, k_worlds), dtype=np.float32),
            }

        def eval_live_wall_le3(
            self, game_indices: np.ndarray, k_worlds: int
        ) -> dict[str, np.ndarray]:
            self.lw3_calls += 1
            gn = int(game_indices.shape[0])
            u = np.zeros((gn, k_worlds, MAX_ACTIONS_BK), dtype=np.float32)
            u[:, :, 1] = 0.50  # Keiten tenpai discard slot 1 strongly beats noten slot 0
            return {"is_active": np.ones((gn,), dtype=np.uint8), "action_util": u}

        def rollout_shortlist(
            self,
            game_indices: np.ndarray,
            shortlist_mask: np.ndarray,
            k_worlds: int,
            _: int,
            **__: Any,
        ) -> dict[str, np.ndarray]:
            del shortlist_mask
            self.rollout_calls += 1
            return {"u_leaf": np.zeros((int(game_indices.shape[0]), k_worlds, 32), np.float32)}

    cfg_lw3 = eval_search_tpu.SearchEvalConfig(
        search_mode="design_c_2stage",
        cand_ckpt="__syn__",
        privq_ckpt="__syn__",
        k1_worlds=8,
        k_worlds=4,
        wave_size=8,
        allow_self_eq=True,
    )
    pool_lw3 = _Lw3MockPool()
    s1_privq_calls = [0]

    def _counting_stage1_privq(_p: Any, tok_g: jax.Array, *_: Any) -> jax.Array:
        s1_privq_calls[0] += 1
        return jnp.zeros((tok_g.shape[0], 8, MAX_ACTIONS_BK), dtype=jnp.float32)

    coord_lw3 = eval_search_tpu.DesignCSearchCoordinator(
        cfg_lw3,
        actor_forward_fn=lambda tok_in, *_: {
            "action_logits": np.tile(
                np.array([[0.3, 0.1] + [-10.0] * 30], dtype=np.float32), (tok_in.shape[0], 1)
            )
        },
        stage1_privq_fn=_counting_stage1_privq,
        privq_params={},
        search_pool=pool_lw3,
    )
    tok_lw3 = np.zeros((1, SEQ_LEN, PUBLIC_WIRE_WIDTH), dtype=np.float32)
    tok_lw3[0, TOK_MATCH_ROW, TOK_MATCH_COL_LIVE_WALL_LT4] = 1.0
    desc_lw3 = np.zeros((1, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc_lw3[0, 0, DESC_COL_KIND], desc_lw3[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 0
    desc_lw3[0, 1, DESC_COL_KIND], desc_lw3[0, 1, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 5
    acts_lw3 = coord_lw3.select_actions(
        tok_lw3,
        np.zeros((1, MAX_EVENTS), dtype=np.uint32),
        np.zeros((1,), dtype=np.int32),
        desc_lw3,
        np.array([2], dtype=np.int32),
    )
    assert s1_privq_calls[0] == 0, (
        f"lw == 0 analytical roots must bypass Stage-1 PrivQ, got {s1_privq_calls[0]} call(s)"
    )
    assert pool_lw3.sample_k_seen == [4], (
        f"Expected K2=4 direct sampling, got {pool_lw3.sample_k_seen}"
    )
    assert pool_lw3.lw3_calls == 1 and pool_lw3.rollout_calls == 0
    assert int(acts_lw3[0]) == 1, f"Expected Keiten override to slot 1, got {int(acts_lw3[0])}"
    assert coord_lw3.telemetry.live_wall_le3_turns == 1
