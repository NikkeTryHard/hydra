from __future__ import annotations

try:
    from _rl_report5_single_interv_common import (
        ACTION_RIICHI_DISCARD_FIRST,
        ACTION_RIICHI_TSUMOGIRI,
        ACTION_SELF_KAN_FIRST,
        ACTION_TSUMO,
        ACTION_TSUMOGIRI,
        CAT_CALL_PASS,
        CAT_KAN,
        CAT_NONE,
        CAT_RIICHI_DAMA,
        TILE37_RED_5M,
        TILE37_RED_5P,
        TILE37_RED_5S,
        CategoryBudgetSpec,
        FrozenHanchanRecord,
        TableExplorationState,
        build_balanced_gate_policy,
        compute_corrected_ppo_surrogate,
        evaluate_frozen_hanchan_cohort,
        match_strict_riichi_dama_pairs,
        math,
        np,
        pytest,
        step_table_scheduler,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._rl_report5_single_interv_common import (
        ACTION_RIICHI_DISCARD_FIRST,
        ACTION_RIICHI_TSUMOGIRI,
        ACTION_SELF_KAN_FIRST,
        ACTION_TSUMO,
        ACTION_TSUMOGIRI,
        CAT_CALL_PASS,
        CAT_KAN,
        CAT_NONE,
        CAT_RIICHI_DAMA,
        TILE37_RED_5M,
        TILE37_RED_5P,
        TILE37_RED_5S,
        CategoryBudgetSpec,
        FrozenHanchanRecord,
        TableExplorationState,
        build_balanced_gate_policy,
        compute_corrected_ppo_surrogate,
        evaluate_frozen_hanchan_cohort,
        match_strict_riichi_dama_pairs,
        math,
        np,
        pytest,
        step_table_scheduler,
    )


def test_strict_riichi_dama_pair_matcher_and_frozen_cohort() -> None:
    """Test 5: Strict Riichi/dama pair matcher (red-5 & provenance) + frozen-hanchan cohort."""
    # 1. Reject red-5 vs black-5 mismatch (both share face 4 = 5m!).
    # Candidates: dama red 0m (34), riichi black 5m (87+4=91), unrelated discard 1m (0), self-kan (37).
    cands_red_mismatch = np.array(
        [TILE37_RED_5M, ACTION_RIICHI_DISCARD_FIRST + 4, 0, ACTION_SELF_KAN_FIRST],
        dtype=np.int64,
    )
    m_red_mis = match_strict_riichi_dama_pairs(cands_red_mismatch)
    assert not bool(m_red_mis.eligible)
    assert m_red_mis.pairs == ()
    assert not bool(np.any(m_red_mis.mask_g0))
    assert not bool(np.any(m_red_mis.mask_g1))

    # Reverse red mismatch: dama black 5m (4) vs riichi red 0m (87+34=121).
    cands_red_mismatch_rev = np.array(
        [4, ACTION_RIICHI_DISCARD_FIRST + TILE37_RED_5M, 12],
        dtype=np.int64,
    )
    assert not bool(match_strict_riichi_dama_pairs(cands_red_mismatch_rev).eligible)

    # 2. Reject tedashi vs tsumogiri mismatch even when drawn_tile37 has identical face AND red flag!
    cands_prov_mis_1 = np.array([4, ACTION_RIICHI_TSUMOGIRI, 10], dtype=np.int64)
    assert not bool(
        match_strict_riichi_dama_pairs(cands_prov_mis_1, drawn_tile37=np.array(4)).eligible
    )
    cands_prov_mis_2 = np.array(
        [ACTION_TSUMOGIRI, ACTION_RIICHI_DISCARD_FIRST + 4, 10], dtype=np.int64
    )
    assert not bool(
        match_strict_riichi_dama_pairs(cands_prov_mis_2, drawn_tile37=np.array(4)).eligible
    )
    cands_prov_mis_red = np.array([TILE37_RED_5P, ACTION_RIICHI_TSUMOGIRI], dtype=np.int64)
    assert not bool(
        match_strict_riichi_dama_pairs(
            cands_prov_mis_red, drawn_tile37=np.array(TILE37_RED_5P)
        ).eligible
    )

    # 3. Accept exact matches: black-5 tedashi, red-5 tedashi, and tsumogiri (each strictly singleton).
    # Also include unmatched discards (0, 27) and self-kan (37) — must NEVER leak into G0 or G1!
    cands_multi = np.array(
        [
            0,  # 0: unmatched non-tenpai discard
            4,  # 1: dama black 5m (tedashi)
            TILE37_RED_5M,  # 2: dama red 0m (tedashi)
            ACTION_TSUMOGIRI,  # 3: dama tsumogiri
            ACTION_RIICHI_DISCARD_FIRST + 4,  # 4: riichi black 5m (tedashi)
            ACTION_RIICHI_DISCARD_FIRST + TILE37_RED_5M,  # 5: riichi red 0m (tedashi)
            ACTION_RIICHI_TSUMOGIRI,  # 6: riichi tsumogiri
            ACTION_SELF_KAN_FIRST,  # 7: unmatched kan
        ],
        dtype=np.int64,
    )
    pi0_multi = np.array([0.25, 0.10, 0.18, 0.05, 0.08, 0.22, 0.07, 0.05], dtype=np.float64)
    m_ok = match_strict_riichi_dama_pairs(
        cands_multi, pi0=pi0_multi, drawn_tile37=np.array(TILE37_RED_5S)
    )
    assert bool(m_ok.eligible)
    assert m_ok.pairs == ((1, 4), (2, 5), (3, 6))
    # Highest combined mass pair is (2, 5): 0.18 + 0.22 = 0.40 > (1, 4)=0.18 > (3, 6)=0.12.
    assert int(m_ok.selected_dama_slot) == 2
    assert int(m_ok.selected_riichi_slot) == 5
    assert int(np.sum(m_ok.mask_g0)) == 1
    assert int(np.sum(m_ok.mask_g1)) == 1
    assert bool(m_ok.mask_g0[2]) and bool(m_ok.mask_g1[5])
    # Unmatched actions (0, 7) are strictly excluded from all_dama/all_riichi.
    assert not bool(m_ok.all_dama_mask[0]) and not bool(m_ok.all_dama_mask[7])

    # 4. Exclude legal Tsumo turns by default (§2.4).
    cands_tsumo = np.array([4, ACTION_RIICHI_DISCARD_FIRST + 4, ACTION_TSUMO], dtype=np.int64)
    assert not bool(match_strict_riichi_dama_pairs(cands_tsumo).eligible)
    assert bool(match_strict_riichi_dama_pairs(cands_tsumo, exclude_win_turns=False).eligible)

    # 5. Explicit descriptor mode (batched [B=2, K=4]) rejecting red/provenance mismatches.
    faces_b = np.array([[4, 4, 4, 4], [13, 13, 13, 13]], dtype=np.int64)
    red_b = np.array([[False, True, False, False], [True, True, False, False]], dtype=bool)
    tsu_b = np.array([[False, False, True, False], [False, False, False, True]], dtype=bool)
    rii_b = np.array([[False, True, True, False], [False, True, False, True]], dtype=bool)
    # Row 0: slot 0 (black tedashi dama) vs slot 1 (red tedashi riichi) & slot 2 (black tsumogiri riichi) -> NO match!
    # Row 1: slot 0 (red tedashi dama) <-> slot 1 (red tedashi riichi) -> exact match!
    m_desc = match_strict_riichi_dama_pairs(
        face=faces_b, is_red=red_b, is_tsumogiri=tsu_b, is_riichi=rii_b
    )
    np.testing.assert_array_equal(m_desc.eligible, [False, True])
    assert m_desc.pairs == ((), ((0, 1),))
    np.testing.assert_array_equal(m_desc.selected_dama_slot, [-1, 0])
    np.testing.assert_array_equal(m_desc.selected_riichi_slot, [-1, 1])

    # 6. Frozen-hanchan cohort contract validation & fixed-match-count evaluation (§4.4).
    spec = CategoryBudgetSpec()
    rec_a = FrozenHanchanRecord(
        actor_version=42,
        seat_ids=np.array([0, 1, 2, 3], dtype=np.int64),
        active_learner_mask=np.array([True, True, True, False], dtype=bool),
        cat_ids=np.array([CAT_RIICHI_DAMA, CAT_CALL_PASS, CAT_NONE, CAT_KAN], dtype=np.int64),
        alpha_seq=np.array([0.02, 0.02, 0.0, 0.00625], dtype=np.float64),
        l_seq=np.array([1.25, 0.80, 0.0, 2.0], dtype=np.float64),
        chosen_group=np.array([0, 1, -1, 1], dtype=np.int64),
        logp_pi0=np.array([-0.5, -1.2, -0.3, -1.5], dtype=np.float64),
        w_prefix_before=np.array([1.0, 0.995, 0.999, 0.999], dtype=np.float64),
        w_prefix_after=np.array([0.995, 0.999, 0.999, 0.993], dtype=np.float64),
        d_term=1.0 - (0.02 + 0.02 + 0.00625) + (0.02 * 1.25 + 0.02 * 0.80 + 0.00625 * 2.0),
        w_term=1.0 / (1.0 - (0.02 + 0.02 + 0.00625) + (0.02 * 1.25 + 0.02 * 0.80 + 0.00625 * 2.0)),
        terminal_returns_4=np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float64),
        intervened_step=-1,
    )
    summary = evaluate_frozen_hanchan_cohort([rec_a, rec_a], spec)
    assert summary.n_hanchans == 2
    assert summary.actor_version == 42
    assert summary.ess_metrics.weight_bound_satisfied
    assert summary.max_psi_sum <= 1.0 + 1.0e-12
    np.testing.assert_allclose(summary.mean_return_4, rec_a.w_term * rec_a.terminal_returns_4)

    # Reject mixed actor versions in a frozen cohort.
    rec_bad_ver = FrozenHanchanRecord(
        actor_version=43,
        seat_ids=rec_a.seat_ids,
        active_learner_mask=rec_a.active_learner_mask,
        cat_ids=rec_a.cat_ids,
        alpha_seq=rec_a.alpha_seq,
        l_seq=rec_a.l_seq,
        chosen_group=rec_a.chosen_group,
        logp_pi0=rec_a.logp_pi0,
        w_prefix_before=rec_a.w_prefix_before,
        w_prefix_after=rec_a.w_prefix_after,
        d_term=rec_a.d_term,
        w_term=rec_a.w_term,
        terminal_returns_4=rec_a.terminal_returns_4,
    )
    with pytest.raises(ValueError, match="Mixed actor versions"):
        evaluate_frozen_hanchan_cohort([rec_a, rec_bad_ver], spec)


def test_wave44b_scheduler_log_space_alpha_l_and_zero_eps_no_nan() -> None:
    """Wave-44B P0: log-space `alpha_l_t` prevents `0 * inf = NaN` and keeps tiny `alpha_t * exp(720)` finite."""
    # 1. `eps == 0.0` with `chosen_lp == -750.0` (`l_t = +inf`): exact `0.0`, zero NaN, zero warnings.
    spec_zero = CategoryBudgetSpec(eps_cats=(0.0,), h_cats=(0.25,))
    st0 = TableExplorationState.init(2, np.random.default_rng(4410), spec_zero)
    res0 = step_table_scheduler(
        st0,
        np.array([0, 0], dtype=np.int64),
        np.array([-750.0, -0.5], dtype=np.float64),
        np.array([-0.5, -750.0], dtype=np.float64),
        np.array([0, 1], dtype=np.int64),
    )
    assert bool(np.all(np.isfinite(res0.state.b_cum)))
    assert bool(np.all(np.isfinite(res0.d_t)))
    assert bool(np.all(np.isfinite(res0.w_t)))
    np.testing.assert_allclose(res0.state.b_cum, 0.0, atol=0.0)
    np.testing.assert_allclose(res0.d_t, 1.0, atol=0.0)
    np.testing.assert_allclose(res0.w_t, 1.0, atol=0.0)

    # 2. Huge `cat_k` where `alpha_t` underflows to `0.0` + `chosen_lp = -750.0`: zero NaN.
    spec_std = CategoryBudgetSpec(eps_cats=(0.08,), h_cats=(0.25,))
    st_under = TableExplorationState(
        u_draw=np.array([0.5], dtype=np.float64),
        a_cum=np.array([0.08], dtype=np.float64),
        b_cum=np.array([0.0], dtype=np.float64),
        cat_k=np.array([[5000]], dtype=np.int64),
        intervened=np.array([False], dtype=bool),
        a_start=np.array([0.0], dtype=np.float64),
        b_seg=np.array([0.0], dtype=np.float64),
        seg_spent_at_start=np.array([False], dtype=bool),
        spec=spec_std,
    )
    res_under = step_table_scheduler(
        st_under,
        np.array([0], dtype=np.int64),
        np.array([-750.0], dtype=np.float64),
        np.array([-0.5], dtype=np.float64),
        np.array([0], dtype=np.int64),
    )
    assert float(res_under.alpha_t[0]) == 0.0
    assert bool(np.isfinite(res_under.state.b_cum[0])) and float(res_under.state.b_cum[0]) == 0.0
    assert bool(np.isfinite(res_under.w_t[0]))

    # 3. Tiny positive `alpha_t` (`cat_k = 2000`, `alpha_t ~ 2.9e-252`) with `chosen_lp = -720.0`:
    # `exp(log_l_raw)` overflows to `+inf`, yet log-space `alpha_t * l_t` stays exact and finite!
    st_tiny = TableExplorationState(
        u_draw=np.array([0.99], dtype=np.float64),
        a_cum=np.array([0.08], dtype=np.float64),
        b_cum=np.array([0.0], dtype=np.float64),
        cat_k=np.array([[2000]], dtype=np.int64),
        intervened=np.array([False], dtype=bool),
        a_start=np.array([0.0], dtype=np.float64),
        b_seg=np.array([0.0], dtype=np.float64),
        seg_spent_at_start=np.array([False], dtype=bool),
        spec=spec_std,
    )
    res_tiny = step_table_scheduler(
        st_tiny,
        np.array([0], dtype=np.int64),
        np.array([-720.0], dtype=np.float64),
        np.array([-0.5], dtype=np.float64),
        np.array([0], dtype=np.int64),
    )
    alpha_val = float(res_tiny.alpha_t[0])
    assert alpha_val > 0.0
    expected_al = math.exp(math.log(alpha_val) - math.log(2.0) + 720.0)
    assert math.isfinite(expected_al) and expected_al > 0.0
    assert math.isfinite(float(res_tiny.state.b_cum[0]))
    assert abs(float(res_tiny.state.b_cum[0]) - expected_al) <= 1.0e-12 * expected_al


def test_wave44b_scheduler_a_cum_no_overshoot_and_both_group_validation() -> None:
    """Wave-44B P1+P2: `a_cum` never overshoots `spec.eps` over 1,000 steps; both `lp0/lp1` validated."""
    # 1. Single-category and multi-category budgets near `eps = 1 - 1e-15` over 1,000 steps.
    for spec in (
        CategoryBudgetSpec(eps_cats=(1.0 - 1.0e-15,), h_cats=(0.3,)),
        CategoryBudgetSpec(eps_cats=(0.3, 0.3, 0.3, 0.1 - 1.0e-15), h_cats=(0.3, 0.3, 0.3, 0.3)),
    ):
        st = TableExplorationState.init(2, np.random.default_rng(4411), spec)
        lp = np.full(2, math.log(0.4), dtype=np.float64)
        grp = np.array([-1, -1], dtype=np.int64)
        for t in range(1000):
            cid = np.full(2, t % spec.n_cats, dtype=np.int64)
            res = step_table_scheduler(st, cid, lp, lp, grp)
            st = res.state
            assert bool(np.all(st.a_cum <= spec.eps))
            assert bool(np.all(st.a_cum < 1.0))
            assert bool(np.all(np.isfinite(res.h_actual)))
            assert bool(np.all(res.d_t >= 1.0 - spec.eps))
            assert bool(np.all(res.w_t <= spec.max_weight))

    # 2. Both-group finiteness and `<= 1e-12` validation even when unselected or outside gate.
    st_v = TableExplorationState.init(1, np.random.default_rng(4412), CategoryBudgetSpec())
    cid_elig = np.array([0], dtype=np.int64)
    for bad_lp0, bad_lp1, grp_val in (
        (-np.inf, -0.5, 1),
        (-0.5, -np.inf, 0),
        (np.nan, -0.5, -1),
        (-0.5, np.inf, -1),
        (1.0e-6, -0.5, 1),
        (-0.5, 0.25, -1),
    ):
        with pytest.raises(ValueError, match="log-probabilities"):
            step_table_scheduler(
                st_v,
                cid_elig,
                np.array([bad_lp0], dtype=np.float64),
                np.array([bad_lp1], dtype=np.float64),
                np.array([grp_val], dtype=np.int64),
            )

    # Ineligible steps still safely ignore non-finite or positive dummy log-probabilities.
    res_inelig = step_table_scheduler(
        st_v,
        np.array([CAT_NONE], dtype=np.int64),
        np.array([-np.inf], dtype=np.float64),
        np.array([np.nan], dtype=np.float64),
        np.array([-1], dtype=np.int64),
    )
    assert float(res_inelig.w_t[0]) == 1.0


def test_wave44b_frozen_cohort_integer_active_learner_mask() -> None:
    """Wave-44B P0/P1: `uint8`/`int64` `active_learner_mask` coerces to bool without fancy-index bug."""
    spec = CategoryBudgetSpec()
    alpha_seq = np.array([0.02, 0.015, 0.01, 0.00625], dtype=np.float64)
    l_seq = np.array([1.4, 0.75, 2.2, 0.9], dtype=np.float64)
    d_term = 1.0 - float(np.sum(alpha_seq)) + float(np.sum(alpha_seq * l_seq))
    w_term = 1.0 / d_term

    def _make_rec(mask: np.ndarray) -> FrozenHanchanRecord:
        return FrozenHanchanRecord(
            actor_version=7,
            seat_ids=np.array([0, 1, 2, 3], dtype=np.int64),
            active_learner_mask=mask,
            cat_ids=np.array([CAT_RIICHI_DAMA, CAT_CALL_PASS, CAT_NONE, CAT_KAN], dtype=np.int64),
            alpha_seq=alpha_seq,
            l_seq=l_seq,
            chosen_group=np.array([0, 1, -1, 1], dtype=np.int64),
            logp_pi0=np.array([-0.5, -1.2, -0.3, -1.5], dtype=np.float64),
            w_prefix_before=np.ones(4, dtype=np.float64),
            w_prefix_after=np.ones(4, dtype=np.float64),
            d_term=d_term,
            w_term=w_term,
            terminal_returns_4=np.array([1.2, -0.4, 0.3, -1.1], dtype=np.float64),
        )

    ref_sum = evaluate_frozen_hanchan_cohort([_make_rec(np.array([True, True, True, False]))], spec)
    for int_dtype in (np.uint8, np.int32, np.int64):
        int_mask = np.array([1, 1, 1, 0], dtype=int_dtype)
        got = evaluate_frozen_hanchan_cohort([_make_rec(int_mask)], spec)
        np.testing.assert_allclose(got.rb_gate_adv_by_cat, ref_sum.rb_gate_adv_by_cat, atol=0.0)
        np.testing.assert_allclose(got.rb_alpha_mass_by_cat, ref_sum.rb_alpha_mass_by_cat, atol=0.0)

    with pytest.raises(ValueError, match="active_learner_mask shape"):
        evaluate_frozen_hanchan_cohort([_make_rec(np.array([True, False]))], spec)


def test_wave44b_ppo_surrogate_inf_ratio_zero_adv_and_nonfinite_weights() -> None:
    """Wave-44B P1: `ratio=+inf` with `adv==0` yields exact 0 (no NaN); non-finite weights rejected."""
    lp_th = np.array([800.0, 800.0, 800.0, 0.0], dtype=np.float64)
    lp_0 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    adv = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float64)
    w_traj = np.array([1.2, 1.1, 0.9, 1.0], dtype=np.float64)
    kl = np.array([0.05, 0.1, 0.2, 0.0], dtype=np.float64)
    w_pref = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)

    res = compute_corrected_ppo_surrogate(
        lp_th,
        lp_0,
        adv,
        w_traj,
        clip_eps=0.2,
        adv_clamp=1.0,
        kl_pi_ref=kl,
        w_prefix=w_pref,
        beta_kl=0.1,
        dual_clip=3.0,
    )
    assert math.isfinite(res.loss_total)
    assert math.isfinite(res.loss_pg)
    assert bool(np.all(np.isfinite(res.surrogate_unweighted)))
    assert bool(np.all(np.isfinite(res.per_step_pg)))
    assert float(res.surrogate_unweighted[0]) == 0.0
    assert abs(float(res.surrogate_unweighted[1]) - 1.2 * 0.5) < 1.0e-15
    assert abs(float(res.surrogate_unweighted[2]) - 3.0 * (-0.5)) < 1.0e-15

    # Reject NaN / +inf in `w_traj` or `w_prefix` on active steps.
    for bad_w in (np.nan, np.inf):
        with pytest.raises(ValueError, match="finite"):
            compute_corrected_ppo_surrogate(
                lp_0, lp_0, adv, np.array([bad_w, 1.0, 1.0, 1.0]), 0.2, 1.0, kl, w_pref, 0.1
            )
        with pytest.raises(ValueError, match="finite"):
            compute_corrected_ppo_surrogate(
                lp_0, lp_0, adv, w_traj, 0.2, 1.0, kl, np.array([1.0, bad_w, 1.0, 1.0]), 0.1
            )

    # Inactive (`active_mask=False`) padding slots may hold non-finite weights safely.
    mask = np.array([True, True, True, False], dtype=bool)
    res_masked = compute_corrected_ppo_surrogate(
        lp_0,
        lp_0,
        adv,
        np.array([1.0, 1.0, 1.0, np.nan]),
        0.2,
        1.0,
        kl,
        np.array([1.0, 1.0, 1.0, np.inf]),
        0.1,
        active_mask=mask,
    )
    assert math.isfinite(res_masked.loss_total)


def test_wave44b_strict_riichi_dama_positive_pi0_and_stable_fisher() -> None:
    """Wave-44B P1+P2: strict Riichi/dama requires positive `pi0` on both sides; exact `fisher` at 1e-20."""
    # 1. Pair (0, 1) has `(0.8, 0.0)` and pair (2, 3) has `(0.1, 0.1)`: must select `(2, 3)`.
    cands = np.array(
        [4, ACTION_RIICHI_DISCARD_FIRST + 4, 5, ACTION_RIICHI_DISCARD_FIRST + 5],
        dtype=np.int64,
    )
    pi0 = np.array([0.8, 0.0, 0.1, 0.1], dtype=np.float64)
    m = match_strict_riichi_dama_pairs(cands, pi0=pi0)
    assert bool(m.eligible)
    assert m.pairs == ((2, 3),)
    assert int(m.selected_dama_slot) == 2
    assert int(m.selected_riichi_slot) == 3
    gate_sel = build_balanced_gate_policy(pi0, m.mask_g0, m.mask_g1)
    assert abs(float(gate_sel.m) - 0.2) < 1.0e-15

    # When only zero-mass or non-finite pairs exist, turn is strictly ineligible.
    for bad_pi0 in (
        np.array([0.8, 0.0], dtype=np.float64),
        np.array([0.0, 0.8], dtype=np.float64),
        np.array([np.nan, 0.5], dtype=np.float64),
        np.array([np.inf, 0.5], dtype=np.float64),
    ):
        m_bad = match_strict_riichi_dama_pairs(cands[:2], pi0=bad_pi0)
        assert not bool(m_bad.eligible)
        assert m_bad.pairs == ()

    # 2. Extreme probability imbalance `pi0 = [1e-20, 0.5, 0.5 - 1e-20]`: exact Fisher = 1e-20, not 0.0.
    g0 = np.array([True, False, False], dtype=bool)
    g1 = np.array([False, True, False], dtype=bool)
    for pi_ext in (
        np.array([1.0e-20, 0.5, 0.5 - 1.0e-20], dtype=np.float64),
        np.array([0.5, 1.0e-20, 0.5 - 1.0e-20], dtype=np.float64),
    ):
        gate = build_balanced_gate_policy(pi_ext, g0, g1)
        assert abs(float(gate.fisher) - 1.0e-20) < 1.0e-32
        assert float(gate.H) == float(gate.fisher)

    # Even 1e-200 stays positive and exact without overflow or cancellation.
    gate_200 = build_balanced_gate_policy(np.array([1.0e-200, 0.5, 0.5], dtype=np.float64), g0, g1)
    assert abs(float(gate_200.fisher) - 1.0e-200) < 1.0e-212
