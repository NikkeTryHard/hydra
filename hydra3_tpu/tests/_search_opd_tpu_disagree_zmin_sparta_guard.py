from __future__ import annotations

try:
    from _search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        math,
        np,
        select_stage2_escalation,
    )
except ModuleNotFoundError:
    from tests._search_opd_tpu_common import (
        DESC_COL_KIND,
        DESC_COL_PRIMARY_FACE,
        KIND_DISCARD,
        MAX_ACTIONS_BK,
        compute_purified_search_target,
        eval_search_tpu,
        jnp,
        math,
        np,
        select_stage2_escalation,
    )


def test_w5a_s1_disagree_z_min_and_p2_guard_exemptions_and_cli() -> None:
    """Verify S4 s1_disagree_z_min filter, P2 guard_min_pi exemptions, and CLI knob exposure."""
    # 1. S4: s1_disagree_z_min filters noisy Stage-1 disagreements while keeping razor_close & Oorasu.
    k1 = 16
    lg = np.full((4, MAX_ACTIONS_BK), -10.0, dtype=np.float32)
    lg[0, :3] = [1.0, 0.0, -5.0]  # wide prior margin; noisy s1_disagree (z ~ 0.23 < 0.45)
    lg[1, :3] = [1.0, 0.0, -5.0]  # wide prior margin; clean s1_disagree (z ~ 7.5 >= 0.45)
    lg[2, :3] = [0.1, 0.0, -5.0]  # razor_close (s1_u gap 0.0035 < 0.013) -> keep!
    lg[3, :3] = [0.5, 0.0, -5.0]  # Oorasu with dedup_margin 0.5 < 0.65 -> keep!
    lc = np.full((4,), 3, dtype=np.int32)
    desc = np.zeros((4, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 4

    q_priv = np.zeros((4, k1, MAX_ACTIONS_BK), dtype=np.float32)
    q_priv[0, 0::2, 1] = 1.06
    q_priv[0, 1::2, 1] = -0.94  # mu=0.06, se~0.258 -> z~0.23 < 0.45
    q_priv[1, :, 1] = 0.06  # mu=0.06, se=sigma_epi=0.008 -> z=7.5 >= 0.45
    w_u = jnp.full((4, k1), 1.0 / k1, dtype=jnp.float32)
    q_bar = jnp.einsum("gk,gka->ga", w_u, jnp.asarray(q_priv))
    is_rii = jnp.zeros((4,), dtype=jnp.bool_)
    is_oo = jnp.array([False, False, False, True], dtype=jnp.bool_)

    esc_filt = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg),
            q_bar,
            jnp.asarray(lc),
            is_rii,
            is_oo,
            tau=0.035,
            margin_delta=0.013,
            desc_bk=jnp.asarray(desc),
            dedup_margin_gate=0.65,
            s1_disagree_z_min=0.45,
            q_priv_0=jnp.asarray(q_priv),
            w_norm=w_u,
            sigma_epi=0.008,
        )
    )
    assert np.array_equal(esc_filt, np.array([False, True, True, True], dtype=np.bool_)), (
        f"Expected [False, True, True, True], got {esc_filt}"
    )
    esc_explicit_z = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg),
            q_bar,
            jnp.asarray(lc),
            is_rii,
            is_oo,
            tau=0.035,
            margin_delta=0.013,
            desc_bk=jnp.asarray(desc),
            dedup_margin_gate=0.65,
            s1_disagree_z_min=0.45,
            z_s1=jnp.array([0.20, 0.80, 0.0, 0.0], dtype=jnp.float32),
        )
    )
    assert np.array_equal(esc_explicit_z, np.array([False, True, True, True], dtype=np.bool_))
    esc_legacy = np.asarray(
        select_stage2_escalation(
            jnp.asarray(lg),
            q_bar,
            jnp.asarray(lc),
            is_rii,
            is_oo,
            tau=0.035,
            margin_delta=0.013,
            desc_bk=jnp.asarray(desc),
            dedup_margin_gate=0.65,
            s1_disagree_z_min=0.0,
        )
    )
    assert np.array_equal(esc_legacy, np.array([True, True, True, True], dtype=np.bool_))

    # 2. P2: Strong deal-in drop (>= 0.04) and explicit is_sashikomi exempt from guard_min_pi
    #    when pi_cand >= 0.01 and z >= guard_z_min; sub-0.01 junk and low-z remain vetoed.
    k_w = 16
    w5 = jnp.full((5, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones5 = jnp.ones((5,), dtype=jnp.float32)
    lc5 = np.full((5,), 3, dtype=np.int32)
    desc5 = np.zeros((5, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc5[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc5[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg5 = np.full((5, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    # Row 0: normal low-prior (pi=0.03 < 0.08), no drop, no sash -> VETO
    lg5[0, :3] = [math.log(0.95), math.log(0.03), math.log(0.02)]
    # Row 1: strong deal-in drop (0.10 -> 0.02, drop=0.08 >= 0.04), pi=0.03 >= 0.01 -> ALLOW
    lg5[1, :3] = [math.log(0.95), math.log(0.03), math.log(0.02)]
    # Row 2: strong deal-in drop, sub-floor junk pi=0.005 < 0.01 -> VETO
    lg5[2, :3] = [math.log(0.975), math.log(0.005), math.log(0.02)]
    # Row 3: explicit is_sashikomi on slot 1, pi=0.025 >= 0.01 -> ALLOW
    lg5[3, :3] = [math.log(0.955), math.log(0.025), math.log(0.02)]
    # Row 4: split-half disagreeing candidate (tested with use_split_half_guard True vs False)
    lg5[4, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]

    q5 = np.zeros((5, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q5[0, :, 1] = 0.40
    q5[1, :, 1] = 0.40
    q5[2, :, 1] = 0.60
    q5[3, :, 1] = 0.45
    q5[4, 0::2, 1] = 0.50
    q5[4, 1::2, 1] = -0.05

    di5 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.float32)
    di5[0, :3] = [0.02, 0.02, 0.02]
    di5[1, :3] = [0.10, 0.02, 0.05]
    di5[2, :3] = [0.10, 0.02, 0.05]
    di5[3, :3] = [0.02, 0.02, 0.02]
    di5[4, :3] = [0.02, 0.02, 0.02]

    sash5 = np.zeros((5, MAX_ACTIONS_BK), dtype=np.bool_)
    sash5[3, 1] = True

    tgt_sh_on = compute_purified_search_target(
        jnp.asarray(lg5),
        jnp.asarray(lc5),
        jnp.asarray(q5),
        w5,
        ones5,
        ones5,
        eq_logits=jnp.asarray(lg5),
        desc_bk=jnp.asarray(desc5),
        dealin_probs_bk=jnp.asarray(di5),
        is_sashikomi=jnp.asarray(sash5),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
    )
    assert np.array_equal(np.asarray(tgt_sh_on.best_idx), np.array([0, 1, 0, 1, 0])), (
        f"Unexpected best_idx with split-half ON: {np.asarray(tgt_sh_on.best_idx)}"
    )
    assert np.array_equal(
        np.asarray(tgt_sh_on.override_mask), np.array([False, True, False, True, False])
    )

    tgt_sh_off = compute_purified_search_target(
        jnp.asarray(lg5),
        jnp.asarray(lc5),
        jnp.asarray(q5),
        w5,
        ones5,
        ones5,
        eq_logits=jnp.asarray(lg5),
        desc_bk=jnp.asarray(desc5),
        dealin_probs_bk=jnp.asarray(di5),
        is_sashikomi=jnp.asarray(sash5),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=False,
        guard_z_min=1.50,
        guard_min_pi=0.08,
    )
    assert int(tgt_sh_off.best_idx[4]) == 1 and bool(tgt_sh_off.override_mask[4]), (
        "Disabling use_split_half_guard must unlock row 4"
    )

    # Exempted Sashikomi candidate with z < guard_z_min must still be vetoed (isolating ok_z).
    lg_lz = np.full((1, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    lg_lz[0, :3] = [math.log(0.80), math.log(0.04), math.log(0.16)]
    q_lz = np.zeros((1, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    q_lz[0, :, 1] = 0.25
    tgt_low_z = compute_purified_search_target(
        jnp.asarray(lg_lz),
        jnp.asarray(lc5[3:4]),
        jnp.asarray(q_lz),
        w5[3:4],
        ones5[3:4],
        ones5[3:4],
        eq_logits=jnp.asarray(lg_lz),
        desc_bk=jnp.asarray(desc5[3:4]),
        is_sashikomi=jnp.asarray(sash5[3:4]),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.20,  # z = 0.25 / 0.20 = 1.25 < guard_z_min=1.50
        enable_safety_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
    )
    assert int(tgt_low_z.best_idx[0]) == 0 and not bool(tgt_low_z.override_mask[0])
    tgt_low_z_ok = compute_purified_search_target(
        jnp.asarray(lg_lz),
        jnp.asarray(lc5[3:4]),
        jnp.asarray(q_lz),
        w5[3:4],
        ones5[3:4],
        ones5[3:4],
        eq_logits=jnp.asarray(lg_lz),
        desc_bk=jnp.asarray(desc5[3:4]),
        is_sashikomi=jnp.asarray(sash5[3:4]),
        tau_opd=0.035,
        beta_eq=0.01,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.20,
        enable_safety_guard=True,
        guard_z_min=1.00,
        guard_min_pi=0.08,
    )
    assert int(tgt_low_z_ok.best_idx[0]) == 1 and bool(tgt_low_z_ok.override_mask[0])

    # 3. Verify all S2-S4 & P2 CLI knobs parse cleanly in eval_search_tpu.build_arg_parser().
    parsed = eval_search_tpu.build_arg_parser().parse_args(
        [
            "--cand-ckpt",
            "__syn__",
            "--privq-ckpt",
            "__syn__",
            "--opp-type",
            "mortal0308",
            "--no-dynamic-shortlist-m",
            "--no-use-split-half-guard",
            "--s1-disagree-z-min",
            "0.55",
            "--welch-z0",
            "0.60",
            "--sigma-epi-s2",
            "0.004",
            "--guard-z-min",
            "1.20",
            "--guard-min-pi",
            "0.05",
            "--guard-blueprint-veto-pi",
            "0.90",
            "--guard-blueprint-veto-z",
            "1.90",
            "--oorasu-tau",
            "0.025",
            "--margin-delta",
            "0.015",
            "--dedup-margin-gate",
            "0.70",
        ]
    )
    scfg = eval_search_tpu.SearchEvalConfig.from_namespace(parsed)
    assert scfg.dynamic_shortlist_m is False
    assert scfg.use_split_half_guard is False
    assert abs(scfg.s1_disagree_z_min - 0.55) < 1.0e-7
    assert abs(scfg.welch_z0 - 0.60) < 1.0e-7
    assert abs(scfg.sigma_epi_s2 - 0.004) < 1.0e-7
    assert abs(scfg.guard_z_min - 1.20) < 1.0e-7
    assert abs(scfg.guard_min_pi - 0.05) < 1.0e-7
    assert abs(scfg.guard_blueprint_veto_pi - 0.90) < 1.0e-7
    assert abs(scfg.guard_blueprint_veto_z - 1.90) < 1.0e-7
    assert abs(scfg.resolved_oorasu_tau() - 0.025) < 1.0e-7
    assert abs(scfg.margin_delta - 0.015) < 1.0e-7
    assert abs(scfg.dedup_margin_gate - 0.70) < 1.0e-7


def test_w6c_sparta_ev_guard_vs_welch_antifilter() -> None:
    """Verify SPARTA fixed-EV guard rescues sparse +2.7 PL120 folds while rejecting +0.5 flips."""
    k_w = 32
    g_sz = 6
    w = jnp.full((g_sz, k_w), 1.0 / k_w, dtype=jnp.float32)
    ones = jnp.ones((g_sz,), dtype=jnp.float32)
    lc = np.full((g_sz,), 3, dtype=np.int32)
    desc = np.zeros((g_sz, MAX_ACTIONS_BK, 16), dtype=np.int8)
    desc[:, :, DESC_COL_KIND] = KIND_DISCARD
    for s_i in range(3):
        desc[:, s_i, DESC_COL_PRIMARY_FACE] = s_i * 5

    lg = np.full((g_sz, MAX_ACTIONS_BK), -30.0, dtype=np.float32)
    for r_i in (0, 2, 3, 4, 5):
        lg[r_i, :3] = [math.log(0.55), math.log(0.40), math.log(0.05)]
    # Row 1: razor-close prior so Ataraxos KL picks slot 1 even for tiny +0.005 (+0.5 PL120) gain.
    lg[1, :3] = [math.log(0.51), math.log(0.489), math.log(0.001)]

    q = np.zeros((g_sz, k_w, MAX_ACTIONS_BK), dtype=np.float32)
    # Row 0: sparse Bernoulli deal-in fold (2/32 even worlds hit +0.432 -> mean +0.027 = +2.7 PL120,
    # high SE so z ~ 1.37 < 1.50 AND odd-half mean = 0.0 -> Welch-z + split-half kills it!).
    q[0, [0, 2], 1] = 0.432
    # Row 1: +0.5 PL120 coin-flip (0.005 < 0.015) -> SPARTA must reject.
    q[1, :, 1] = 0.005
    # Row 2: +1.2 PL120 non-tactical (0.012 < 0.015) -> SPARTA must reject.
    q[2, :, 1] = 0.012
    # Row 3: +1.2 PL120 tactical South-4/Opp-Riichi (0.012 >= 0.010) -> SPARTA must pass.
    q[3, :, 1] = 0.012
    # Row 4: strictly riskier discard (di 0.02 -> 0.08) with +2.0 PL120 (< 2*0.015) -> reject.
    q[4, :, 1] = 0.020
    # Row 5: strictly riskier discard (di 0.02 -> 0.08) with +3.5 PL120 (>= 2*0.015) -> pass.
    q[5, :, 1] = 0.035

    di = np.full((g_sz, MAX_ACTIONS_BK), 0.02, dtype=np.float32)
    di[0, 0], di[0, 1] = 0.06, 0.00  # safer fold on Row 0
    di[4, 0], di[4, 1] = 0.02, 0.08
    di[5, 0], di[5, 1] = 0.02, 0.08
    tact = np.array([False, False, False, True, False, False], dtype=np.bool_)

    tgt_welch = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        dealin_probs_bk=jnp.asarray(di),
        tau_opd=0.035,
        beta_eq=0.010,
        c_q=0.90,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
        sparta_ev_mode=False,
    )
    assert int(tgt_welch.best_idx[0]) == 0 and not bool(tgt_welch.override_mask[0]), (
        "Welch-z + split-half must exhibit the anti-filter failure on sparse +2.7 PL120 fold"
    )
    assert float(tgt_welch.gamma_purif[0]) < 0.85

    tgt_sparta = compute_purified_search_target(
        jnp.asarray(lg),
        jnp.asarray(lc),
        jnp.asarray(q),
        w,
        ones,
        ones,
        eq_logits=jnp.asarray(lg),
        desc_bk=jnp.asarray(desc),
        dealin_probs_bk=jnp.asarray(di),
        is_tactical_high=jnp.asarray(tact),
        tau_opd=0.020,
        beta_eq=0.0,
        c_q=1.0,
        welch_z0=0.85,
        sigma_epi=0.006,
        enable_safety_guard=True,
        use_split_half_guard=True,
        guard_z_min=1.50,
        guard_min_pi=0.08,
        sparta_ev_mode=True,
        sparta_dq_min=0.015,
        sparta_dq_min_tactical=0.010,
    )
    expected_best = np.array([1, 0, 0, 1, 0, 1], dtype=np.int32)
    expected_ov = np.array([True, False, False, True, False, True], dtype=np.bool_)
    assert np.array_equal(np.asarray(tgt_sparta.best_idx), expected_best), (
        f"SPARTA best_idx={np.asarray(tgt_sparta.best_idx)} expected={expected_best}"
    )
    assert np.array_equal(np.asarray(tgt_sparta.override_mask), expected_ov)
    assert np.allclose(np.asarray(tgt_sparta.gamma_purif), 1.0, atol=1.0e-6), (
        f"SPARTA mode must disable welch_z0 shrinkage: gamma={np.asarray(tgt_sparta.gamma_purif)}"
    )
