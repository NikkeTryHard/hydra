from __future__ import annotations

from ._common import (
    V8SearchTelemetry,
    derive_anti_gridlock_root_seed,
    math,
    np,
    select_v8_final_action_with_anti_gridlock,
    select_v8_search_action,
)
from ._helpers_wave136d import _wave136d_sections5_6


def test_wave136d_3v1_anti_gridlock_mp_pikl_margin_gate_ggse() -> None:
    """Verify Wave-136D 3v1 anti-gridlock wiring: default-off parity, MP-piKL, Margin Gate, GGSE."""
    # 1) Bit-exact default-off parity with select_v8_search_action (with and without CV).
    log_pi = np.log(np.array([0.55, 0.30, 0.15], dtype=np.float64))
    q_w = np.array(
        [
            [0.10, 0.12, 0.08, 0.10],
            [0.18, 0.22, 0.14, 0.18],
            [0.05, 0.06, 0.04, 0.05],
        ],
        dtype=np.float64,
    )
    w_w = np.array([1.0, 2.0, 1.0, 4.0], dtype=np.float64)
    cv_m = np.array([0.09, 0.17, 0.05], dtype=np.float64)
    cv_w = q_w - 0.01

    ref_plain = select_v8_search_action(log_pi, q_w, w_w, tau=0.025)
    got_plain = select_v8_final_action_with_anti_gridlock(log_pi, q_w, w_w, tau=0.025)
    assert got_plain.mode == "god_eq" and got_plain.policy is None
    assert got_plain.chosen_m == ref_plain.best_m == 1
    assert got_plain.decision.best_m == ref_plain.best_m
    np.testing.assert_array_equal(got_plain.decision.q_bar, ref_plain.q_bar)
    np.testing.assert_array_equal(got_plain.decision.scores, ref_plain.scores)
    assert got_plain.decision.crn_se == ref_plain.crn_se
    assert got_plain.decision.jensen_gap == ref_plain.jensen_gap
    assert got_plain.decision.ess_ratio == ref_plain.ess_ratio

    ref_cv = select_v8_search_action(
        log_pi, q_w, w_w, tau=0.025, ctrl_bank_mean=cv_m, ctrl_worlds=cv_w
    )
    got_cv = select_v8_final_action_with_anti_gridlock(
        log_pi, q_w, w_w, tau=0.025, ctrl_bank_mean=cv_m, ctrl_worlds=cv_w
    )
    assert got_cv.chosen_m == ref_cv.best_m
    np.testing.assert_array_equal(got_cv.decision.q_bar, ref_cv.q_bar)
    np.testing.assert_array_equal(got_cv.decision.scores, ref_cv.scores)

    td_empty = V8SearchTelemetry().to_dict()
    for hidden_k in (
        "mp_pikl_roots",
        "mp_pikl_kl_mean",
        "mp_pikl_leak_mean",
        "mp_pikl_stoch_flips",
        "margin_gate_roots",
        "margin_gate_blocks",
        "margin_gate_block_rate",
        "ggse_roots",
        "ggse_stoch_flips",
    ):
        assert hidden_k not in td_empty

    # 2) MP-Leakage piKL rejects kingmaking (+2.0 hero, +3.0 opp1) in favor of clean (+1.8, 0.0).
    lp_km = np.log(np.array([0.34, 0.33, 0.33], dtype=np.float64))
    q_km = np.array(
        [[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0], [1.8, 1.8, 1.8, 1.8]], dtype=np.float64
    )
    # 3 opponents x 3 actions x 4 worlds (constant-sum per action).
    qo_km = np.zeros((3, 3, 4), dtype=np.float64)
    qo_km[:, 1, :] = np.array([[3.0], [-2.5], [-2.5]], dtype=np.float64)
    qo_km[:, 2, :] = np.array([[0.0], [-0.9], [-0.9]], dtype=np.float64)
    w_unif4 = np.ones((4,), dtype=np.float64)

    res_noleak = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
        root_seed=None,
    )
    assert res_noleak.mode == "mp_pikl" and res_noleak.chosen_m == 1
    assert res_noleak.policy is not None and float(res_noleak.policy[1]) > 0.95

    res_leak = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_km,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
        root_seed=derive_anti_gridlock_root_seed(91000, 7, hero_seat=0, root_step=12),
    )
    assert res_leak.mode == "mp_pikl" and res_leak.chosen_m == 2
    assert res_leak.policy is not None and float(res_leak.policy[2]) > 0.999
    assert math.isclose(res_leak.chosen_leakage, 0.0, abs_tol=1.0e-12)
    assert res_leak.kl_div > 0.0
    # Defect #4 regression: deterministic kingmaker rejection (mode == 2 == chosen) is NOT a flip!
    assert res_leak.decision.best_m == 1 and res_leak.stoch_flipped is False

    # Defect #1 regression (CRITICAL): continuous Boltzmann piKL suppresses negative Qs & penalized
    # kingmakers even when max_adv <= 0 (never collapsing back to un-tilted pi_prior!).
    lp_di = np.log(np.array([0.55, 0.45], dtype=np.float64))
    q_di = np.array([[0.0, 0.0, 0.0, 0.0], [-0.8, -0.8, -0.8, -0.8]], dtype=np.float64)
    res_di = select_v8_final_action_with_anti_gridlock(
        lp_di,
        q_di,
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.0,
        root_seed=derive_anti_gridlock_root_seed(91000, 1, hero_seat=0, root_step=1),
    )
    exp_di_p1 = (0.45 * math.exp(-16.0)) / (0.55 + 0.45 * math.exp(-16.0))
    assert res_di.policy is not None
    assert math.isclose(float(res_di.policy[1]), exp_di_p1, rel_tol=1.0e-12, abs_tol=1.0e-15)
    assert float(res_di.policy[1]) < 1.0e-6 and res_di.kl_div > 0.5
    assert all(
        select_v8_final_action_with_anti_gridlock(
            lp_di,
            q_di,
            w_unif4,
            tau=0.025,
            incumbent_idx=0,
            mp_pikl_tau=0.05,
            mp_pikl_leak_weight=0.0,
            root_seed=derive_anti_gridlock_root_seed(91000, 1, hero_seat=k & 3, root_step=k),
        ).chosen_m
        == 0
        for k in range(256)
    )

    # Penalized kingmaker (q_hero=[0.0, +0.10], opp0 leak=+3.0, eta=0.25 -> q_tilde=[0.0, -0.65]).
    lp_pk = np.log(np.array([0.51, 0.49], dtype=np.float64))
    q_pk = np.array([[0.0, 0.0, 0.0, 0.0], [0.10, 0.10, 0.10, 0.10]], dtype=np.float64)
    qo_pk = np.zeros((3, 2, 4), dtype=np.float64)
    qo_pk[:, 1, :] = np.array([[3.0], [-1.55], [-1.55]], dtype=np.float64)
    res_pk = select_v8_final_action_with_anti_gridlock(
        lp_pk,
        q_pk,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_pk,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
        root_seed=None,
    )
    exp_pk_p1 = (0.49 * math.exp(-13.0)) / (0.51 + 0.49 * math.exp(-13.0))
    assert res_pk.policy is not None and res_pk.chosen_m == 0
    assert math.isclose(float(res_pk.policy[1]), exp_pk_p1, rel_tol=1.0e-12, abs_tol=1.0e-15)
    assert float(res_pk.policy[1]) < 1.0e-5 and res_pk.kl_div > 0.6

    # Zero discontinuity across q1 = -1e-12, 0.0, +1e-12; exact tie recovers pi_prior.
    pi_neg = select_v8_final_action_with_anti_gridlock(
        lp_di,
        np.array([[0.0] * 4, [-1.0e-12] * 4], dtype=np.float64),
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
    ).policy
    res_zero = select_v8_final_action_with_anti_gridlock(
        lp_di,
        np.array([[0.0] * 4, [0.0] * 4], dtype=np.float64),
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
    )
    pi_pos = select_v8_final_action_with_anti_gridlock(
        lp_di,
        np.array([[0.0] * 4, [+1.0e-12] * 4], dtype=np.float64),
        w_unif4,
        tau=0.025,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
    ).policy
    assert pi_neg is not None and res_zero.policy is not None and pi_pos is not None
    np.testing.assert_allclose(res_zero.policy, np.array([0.55, 0.45]), atol=1.0e-15)
    assert math.isclose(res_zero.kl_div, 0.0, abs_tol=1.0e-15)
    assert float(np.max(np.abs(pi_pos - res_zero.policy))) < 1.0e-10
    assert float(np.max(np.abs(pi_neg - res_zero.policy))) < 1.0e-10

    # Deterministic per-seat symmetry breaking across 3 Hydra copies (seats 0, 1, 2) on exact ties.
    lp_tie = np.log(np.array([0.5, 0.5], dtype=np.float64))
    q_tie = np.ones((2, 4), dtype=np.float64)
    seat_traces: list[tuple[int, ...]] = []
    for seat in (0, 1, 2):
        draws_a = tuple(
            select_v8_final_action_with_anti_gridlock(
                lp_tie,
                q_tie,
                w_unif4,
                tau=0.025,
                incumbent_idx=0,
                mp_pikl_tau=0.05,
                mp_pikl_leak_weight=0.0,
                root_seed=derive_anti_gridlock_root_seed(91000, 42, hero_seat=seat, root_step=step),
            ).chosen_m
            for step in range(32)
        )
        draws_b = tuple(
            select_v8_final_action_with_anti_gridlock(
                lp_tie,
                q_tie,
                w_unif4,
                tau=0.025,
                incumbent_idx=0,
                mp_pikl_tau=0.05,
                mp_pikl_leak_weight=0.0,
                root_seed=derive_anti_gridlock_root_seed(91000, 42, hero_seat=seat, root_step=step),
            ).chosen_m
            for step in range(32)
        )
        assert draws_a == draws_b  # 100% deterministic per seat!
        assert 0 in draws_a and 1 in draws_a
        seat_traces.append(draws_a)
    assert len(set(seat_traces)) == 3  # All 3 copies diverge independently!
    assert any(
        len({seat_traces[0][t], seat_traces[1][t], seat_traces[2][t]}) > 1 for t in range(32)
    )

    # 3) Margin Gate + GGSE blocks leaky challengers (M_hat > tau_m) and falls back to incumbent.
    lp_mg = np.log(np.array([0.60, 0.40], dtype=np.float64))
    q_mg = np.array([[0.0, 0.0, 0.0, 0.0], [1.5, 1.5, 1.5, 1.5]], dtype=np.float64)
    qo_mg = np.zeros((3, 2, 4), dtype=np.float64)
    qo_mg[:, 1, :] = np.array([[0.80], [-1.15], [-1.15]], dtype=np.float64)

    res_mg_blk = select_v8_final_action_with_anti_gridlock(
        lp_mg,
        q_mg,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_mg,
        incumbent_idx=0,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
        root_seed=derive_anti_gridlock_root_seed(91000, 1, 0, 5),
    )
    assert res_mg_blk.mode == "margin_gate"
    assert res_mg_blk.chosen_m == 0
    assert res_mg_blk.margin_gate_blocked is True
    assert math.isclose(res_mg_blk.chosen_leakage, 0.0, abs_tol=1.0e-12)
    # Defect #4 regression: deterministic Margin Gate block (ggse_eps=0) is NOT a stochastic flip!
    assert res_mg_blk.decision.best_m == 1 and res_mg_blk.stoch_flipped is False

    # Defect #2 regression (MAJOR): Margin Gate preserves God-Equation KL anchor (tau * log pi_0).
    lp_kl_anc = np.log(np.array([0.95, 0.05], dtype=np.float64))
    q_kl_anc = np.array([[0.0] * 4, [0.005] * 4], dtype=np.float64)
    qo_kl_anc = np.zeros((3, 2, 4), dtype=np.float64)
    res_mg_kl = select_v8_final_action_with_anti_gridlock(
        lp_kl_anc,
        q_kl_anc,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_kl_anc,
        incumbent_idx=0,
        margin_gate_tau_m=100.0,
        ggse_eps=0.0,
    )
    assert res_mg_kl.decision.best_m == 0
    assert res_mg_kl.chosen_m == 0
    assert res_mg_kl.margin_gate_blocked is False
    assert res_mg_kl.stoch_flipped is False

    # With a clean 3rd challenger alongside leaky action 1, Margin Gate picks clean action 2.
    res_mg_clean = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_km,
        incumbent_idx=0,
        margin_gate_tau_m=0.10,
        ggse_eps=0.0,
    )
    assert res_mg_clean.chosen_m == 2 and res_mg_clean.margin_gate_blocked is True
    assert res_mg_clean.stoch_flipped is False

    # Margin Gate + GGSE stochastic mix samples from pi_ggse = (1 - eps) * e_{a_cert} + eps * pi0.
    mg_ggse_draws = [
        select_v8_final_action_with_anti_gridlock(
            lp_mg,
            q_mg,
            w_unif4,
            tau=0.025,
            q_opps_worlds=qo_mg,
            incumbent_idx=0,
            margin_gate_tau_m=0.10,
            ggse_eps=0.40,
            root_seed=derive_anti_gridlock_root_seed(91000, 9, hero_seat=k & 3, root_step=k),
        )
        for k in range(200)
    ]
    exp_pi_ggse = 0.40 * np.array([0.60, 0.40], dtype=np.float64)
    exp_pi_ggse[0] += 0.60
    assert mg_ggse_draws[0].policy is not None
    np.testing.assert_allclose(mg_ggse_draws[0].policy, exp_pi_ggse, atol=1.0e-15)
    assert 0 < sum(1 for r in mg_ggse_draws if r.chosen_m == 1) < 200
    assert all(r.stoch_flipped == (r.chosen_m != 0) for r in mg_ggse_draws)

    # 4) Pure GGSE fallback (ggse_eps > 0 alone) mixes (1 - eps) * e_{a_det} + eps * pi_prior.
    pure_ggse = select_v8_final_action_with_anti_gridlock(
        lp_mg,
        q_mg,
        w_unif4,
        tau=0.025,
        ggse_eps=0.25,
        root_seed=derive_anti_gridlock_root_seed(91000, 3, 1, 4),
    )
    assert pure_ggse.mode == "ggse" and pure_ggse.decision.best_m == 1
    exp_mix = 0.25 * np.array([0.60, 0.40], dtype=np.float64)
    exp_mix[1] += 0.75
    assert pure_ggse.policy is not None
    np.testing.assert_allclose(pure_ggse.policy, exp_mix, atol=1.0e-15)

    # 4b) MP-Leakage piKL + GGSE blend mixes (1 - eps) * pi_pikl + eps * pi_prior.
    res_mp_ggse = select_v8_final_action_with_anti_gridlock(
        lp_km,
        q_km,
        w_unif4,
        tau=0.025,
        q_opps_worlds=qo_km,
        incumbent_idx=0,
        mp_pikl_tau=0.05,
        mp_pikl_leak_weight=0.25,
        ggse_eps=0.20,
        root_seed=derive_anti_gridlock_root_seed(91000, 7, hero_seat=1, root_step=12),
    )
    assert res_mp_ggse.mode == "mp_pikl" and res_mp_ggse.policy is not None
    assert res_leak.policy is not None
    exp_mp_blend = 0.80 * res_leak.policy + 0.20 * np.array([0.34, 0.33, 0.33], dtype=np.float64)
    np.testing.assert_allclose(res_mp_ggse.policy, exp_mp_blend, atol=1.0e-15)

    _wave136d_sections5_6(
        lp_km,
        lp_mg,
        q_km,
        q_mg,
        w_unif4,
    )
