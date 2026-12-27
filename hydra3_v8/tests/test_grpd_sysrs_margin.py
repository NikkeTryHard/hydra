"""Fast CPU pytest suite for Wave-130D GRPD/TRRD/vOPD, SySRs-CV, and Margin Gate."""

from __future__ import annotations

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.grpd_sysrs_margin import (  # noqa: E402
    _loo_pooled_beta,
    certify_constant_sum_margin_gate_np,
    compute_grpd_trrd_vopd_targets_np,
    compute_herfindahl_index_np,
    compute_sysrs_schedule_np,
    run_sysrs_cv_crn_bai_np,
)


def _run_naive_nonreusing_sh(payoffs: np.ndarray, n_stage1: int, n_stage2: int) -> int:
    """Naive non-reusing 32+32 halving baseline: drops 2 arms, discards Stage-1 worlds."""
    means1 = np.mean(payoffs[:n_stage1], axis=0)
    top2 = np.argsort(-means1, kind="stable")[:2]
    means2 = np.mean(payoffs[n_stage1 : n_stage1 + n_stage2, top2], axis=0)
    return int(top2[int(np.argmax(means2))])


def test_grpd_blocks_harmful_3v1_teacher_and_beats_suboptimal_teacher() -> None:
    """GRPD zero-gates 100% of 3v1 conflicts, beats student & teacher, and fixes C4/M2/m3."""
    legal = np.array([[True, True, True, True, False]] * 6, dtype=bool)
    pi_s = np.array(
        [
            [0.25, 0.25, 0.25, 0.25, math.nan],
            [0.20, 0.30, 0.30, 0.20, -math.inf],
            [0.30, 0.40, 0.30, 0.00, math.nan],
            [0.25, 0.25, 0.25, 0.25, -math.inf],
            [0.20, 0.30, 0.30, 0.20, math.nan],
            [0.25, 0.25, 0.25, 0.25, -math.inf],
        ],
        dtype=np.float64,
    )
    pi_t = np.array(
        [
            [0.70, 0.10, 0.10, 0.10, -math.inf],
            [0.65, 0.15, 0.20, 0.00, math.nan],
            [0.65, 0.15, 0.10, 0.10, -math.inf],
            [0.75, 0.10, 0.10, 0.05, math.nan],
            [0.70, 0.10, 0.10, 0.10, -math.inf],
            [0.80, 0.10, 0.10, 0.00, math.nan],
        ],
        dtype=np.float64,
    )
    adv = np.array(
        [
            [+0.90, -0.30, -0.30, -0.30, math.nan],
            [+0.80, -0.25, -0.25, -0.30, -math.inf],
            [+0.70, -0.35, -0.35, +0.10, math.nan],
            [-1.20, +0.40, +0.40, +0.40, -math.inf],
            [-1.10, +0.35, +0.35, +0.40, math.nan],
            [-1.30, +0.45, +0.45, +0.40, -math.inf],
        ],
        dtype=np.float64,
    )

    res = compute_grpd_trrd_vopd_targets_np(
        pi_s, pi_t, adv, legal, trrd_alpha=0.5, clip_log_ratio=2.0, lam=1.0, vopd_top_k=4
    )
    assert math.isclose(float(res.r_trrd[1, 3]), math.log(0.5), rel_tol=1.0e-14)
    assert math.isclose(float(res.r_trrd[5, 3]), math.log(0.5), rel_tol=1.0e-14)
    assert bool(np.all(np.isfinite(res.r_trrd))) and bool(np.all(np.isfinite(res.g_grpd)))
    assert float(np.max(np.abs(res.g_grpd))) <= 2.0 + 1.0e-15
    assert bool(np.all(res.pi_gated[:, 4] == 0.0)) and float(res.pi_gated[2, 3]) == 0.0
    np.testing.assert_allclose(np.sum(res.pi_gated, axis=1), 1.0, atol=1.0e-15)

    # 100% of 3v1 conflicts zero-gated; 1v3 absorbs teacher wins; beats student & raw teacher.
    np.testing.assert_array_equal(res.g_grpd[3:, :], 0.0)
    np.testing.assert_allclose(res.pi_gated[3:, :4], pi_s[3:, :4], atol=1.0e-15)
    assert bool(np.all(res.g_grpd[:3, 0] > 0.0)) and bool(np.all(res.pi_gated[:3, 0] > pi_s[:3, 0]))
    assert res.expected_adv_gain_gated > 0.10
    assert res.expected_adv_gain_raw_teacher < 0.0
    assert res.expected_adv_gain_gated > res.expected_adv_gain_raw_teacher
    assert math.isclose(res.conflict_zeroed_frac + res.aligned_frac, 1.0, abs_tol=1.0e-14)
    assert 0.0 < res.kl_student_to_gated <= 4.0

    # Pure 3v1, pure 1v3, net-positive mixed bank, and m3 (adv == 0 excluded from n_push).
    res_3v1 = compute_grpd_trrd_vopd_targets_np(pi_s[3:], pi_t[3:], adv[3:], legal[3:])
    assert res_3v1.conflict_zeroed_frac == 1.0 and res_3v1.kl_student_to_gated == 0.0
    res_pos_t = compute_grpd_trrd_vopd_targets_np(
        pi_s[:4], pi_t[:4], adv[:4], legal[:4], trrd_alpha=0.25
    )
    assert 0.0 < res_pos_t.expected_adv_gain_raw_teacher < res_pos_t.expected_adv_gain_gated
    adv_zero_slot = np.array([[0.0, +1.0, -1.0, -1.0]], dtype=np.float64)
    r_m3 = compute_grpd_trrd_vopd_targets_np(
        pi_s[:1, :4], pi_t[:1, :4], adv_zero_slot, trrd_alpha=0.5
    )
    assert float(r_m3.g_grpd[0, 0]) == 0.0
    assert math.isclose(r_m3.conflict_zeroed_frac + r_m3.aligned_frac, 1.0, abs_tol=1.0e-15)

    # C4 regression: 34-action Mahjong state (uniform student, spiky teacher) reduces gradient
    # variance cleanly with NO blowup, satisfies 0 <= b_top_k <= full_kl, and equals full_kl at K=34.
    n_act = 34
    ps34 = np.full((1, n_act), 1.0 / n_act, dtype=np.float64)
    pt34 = np.full((1, n_act), 0.10 / (n_act - 1), dtype=np.float64)
    pt34[0, 0] = 0.90
    adv34 = np.full((1, n_act), -0.1, dtype=np.float64)
    adv34[0, 0] = 1.0
    r34_k4 = compute_grpd_trrd_vopd_targets_np(ps34, pt34, adv34, vopd_top_k=4)
    r34_full = compute_grpd_trrd_vopd_targets_np(ps34, pt34, adv34, vopd_top_k=n_act)
    b4, b_full = float(r34_k4.vopd_kl_baseline[0]), float(r34_full.vopd_kl_baseline[0])
    r34 = r34_k4.r_trrd[0]
    exact_kl = -float(np.dot(ps34[0], r34))
    assert math.isclose(b_full, exact_kl, rel_tol=1.0e-13)
    assert 0.0 <= b4 <= exact_kl + 1.0e-14
    grad34 = np.eye(n_act) - ps34
    e_raw = np.sum(ps34[0, :, None] * r34[:, None] * grad34, axis=0)
    e_vopd = np.sum(ps34[0, :, None] * (r34[:, None] + b4) * grad34, axis=0)
    np.testing.assert_allclose(e_vopd, e_raw, atol=1.0e-14)
    var_raw = float(np.sum(ps34[0] * np.sum((r34[:, None] * grad34 - e_raw) ** 2, axis=1)))
    var_vopd = float(np.sum(ps34[0] * np.sum(((r34[:, None] + b4) * grad34 - e_vopd) ** 2, axis=1)))
    assert var_vopd < var_raw

    # C4 regression: subnormal student probabilities emit zero warnings and exact finite KL.
    r_sub1 = compute_grpd_trrd_vopd_targets_np(
        np.array([[1.0, 5.0e-324]]), np.array([[0.5, 0.5]]), np.array([[1.0, -1.0]]), vopd_top_k=1
    )
    assert math.isclose(float(r_sub1.vopd_kl_baseline[0]), -math.log(0.75), rel_tol=1.0e-13)
    r_sub2 = compute_grpd_trrd_vopd_targets_np(
        np.array([[0.5, 0.5, 1.0e-310]]),
        np.array([[0.5, 0.5, 0.0]]),
        np.array([[0.0, 0.0, -1.0]]),
        vopd_top_k=2,
    )
    assert (
        math.isfinite(float(r_sub2.vopd_kl_baseline[0]))
        and float(r_sub2.vopd_kl_baseline[0]) >= 0.0
    )

    # M2 regression: lam=1e308 never yields NaN or math.log(0.0); alternating +/-1e308 rows -> 0.0.
    r_lam = compute_grpd_trrd_vopd_targets_np(
        np.array([[0.5, 0.5]]), np.array([[0.95, 0.05]]), np.array([[1.0, -1.0]]), lam=1.0e308
    )
    np.testing.assert_allclose(r_lam.pi_gated[0], np.array([1.0, 0.0]), atol=1.0e-15)
    assert not math.isnan(r_lam.kl_student_to_gated) and r_lam.kl_student_to_gated > 0.0
    r_alt = compute_grpd_trrd_vopd_targets_np(
        np.array([[0.5, 0.5]] * 4),
        np.array([[0.8, 0.2], [0.8, 0.2], [0.2, 0.8], [0.2, 0.8]]),
        np.array(
            [
                [+1.0e308, -1.0e308],
                [+1.0e308, -1.0e308],
                [+1.0e308, -1.0e308],
                [+1.0e308, -1.0e308],
            ]
        ),
    )
    assert r_alt.expected_adv_gain_raw_teacher == pytest.approx(0.0, abs=1.0e-12)
    assert math.isfinite(r_alt.expected_adv_gain_gated)


def test_sysrs_cv_beats_nonreusing_halving_on_correlated_crn_arms() -> None:
    """Verify exact SySRs schedules, 2000-trial CRN CV win, C1/C2/C3/C5/M4/m2 contracts."""
    # Exact arXiv:2606.07726 Alg. 1 schedules + M4 exact rational M > 64 and int64 bounds.
    s192 = compute_sysrs_schedule_np(4, 192)
    np.testing.assert_array_equal(s192, np.array([30, 40, 61], dtype=np.int64))
    assert int(np.sum(s192) + s192[-1]) == 192
    s64 = compute_sysrs_schedule_np(4, 64)
    np.testing.assert_array_equal(s64, np.array([10, 14, 20], dtype=np.int64))
    assert int(np.sum(s64) + s64[-1]) == 64

    for m_arms, budget in ((2, 2), (3, 10), (4, 5), (5, 100), (80, 1000)):
        sch = compute_sysrs_schedule_np(m_arms, budget)
        assert sch.shape == (m_arms - 1,) and sch.dtype == np.int64
        assert int(sch[0]) >= 1 and bool(np.all(np.diff(sch) >= 0))
        cost = int(np.sum(sch)) + int(sch[-1])
        assert cost <= budget
        if m_arms >= 3 and budget >= m_arms + 2:
            assert cost == budget
    i64_max = int(np.iinfo(np.int64).max)
    s_big = compute_sysrs_schedule_np(4, i64_max)
    assert bool(np.all(s_big > 0)) and sum(int(x) for x in s_big) + int(s_big[-1]) == i64_max
    with pytest.raises(ValueError):
        compute_sysrs_schedule_np(4, i64_max + 1)

    # 2,000-trial MC race on hard correlated CRN Mahjong arms (rho=0.85, Delta=0.08, B=192).
    rng = np.random.default_rng(13302)
    n_trials, m_arms, w_total = 2000, 4, 64
    rho_crn, rho_cv, delta_gap = 0.85, 0.85, 0.08
    true_mu = np.array([delta_gap, 0.0, 0.0, 0.0], dtype=np.float64)
    common = rng.normal(0.0, math.sqrt(rho_crn), size=(n_trials, w_total, 1))
    idio = rng.normal(0.0, math.sqrt(1.0 - rho_crn), size=(n_trials, w_total, m_arms))
    payoffs = true_mu[None, None, :] + common + idio
    cv_noise = rng.normal(0.0, math.sqrt(1.0 - rho_crn), size=(n_trials, w_total, m_arms))
    cv_preds = rho_cv * idio + math.sqrt(1.0 - rho_cv * rho_cv) * cv_noise
    cv_means = np.zeros((m_arms,), dtype=np.float64)

    err_sh = err_sysrs = err_cv_f = err_cv_loo = 0
    for t in range(n_trials):
        y_t, c_t = payoffs[t], cv_preds[t]
        if _run_naive_nonreusing_sh(y_t, 32, 32) != 0:
            err_sh += 1
        if run_sysrs_cv_crn_bai_np(y_t, total_budget=192, enable_early_stop=False).best_arm != 0:
            err_sysrs += 1
        if (
            run_sysrs_cv_crn_bai_np(
                y_t, total_budget=192, cv_preds=c_t, cv_means=cv_means, beta_cv=rho_cv
            ).best_arm
            != 0
        ):
            err_cv_f += 1
        if (
            run_sysrs_cv_crn_bai_np(
                y_t, total_budget=192, cv_preds=c_t, cv_already_centered=True, beta_cv=None
            ).best_arm
            != 0
        ):
            err_cv_loo += 1
    assert err_sysrs < err_sh
    assert err_cv_f < 0.35 * err_sh and err_cv_loo < 0.40 * err_sh

    # C1 & C5 regressions: payoff_range=None or eb_delta=None disables EB even at Delta=100;
    # explicit payoff_range uses exact 2*R_Y and exact union bound lam_eb for M=4 and M=6.
    y_huge = np.zeros((64, 4), dtype=np.float64)
    y_huge[:, 0] = 100.0
    r_no_range = run_sysrs_cv_crn_bai_np(y_huge, total_budget=192, enable_early_stop=True)
    assert r_no_range.early_stopped is False and r_no_range.rollouts_used == 192
    r_no_delta = run_sysrs_cv_crn_bai_np(
        y_huge, total_budget=192, payoff_range=100.0, eb_delta=None, enable_early_stop=True
    )
    assert r_no_delta.early_stopped is False and r_no_delta.rollouts_used == 192

    for m_test, b_test in ((4, 192), (6, 360)):
        sch_t = compute_sysrs_schedule_np(m_test, b_test)
        n1, n_last_ck, w_need = int(sch_t[0]), int(sch_t[-2]), int(sch_t[-1])
        r_y, delta_eb = 1.0, 0.05
        lam_exact = math.log(float(2 * m_test * (m_test - 1) * max(1, m_test - 2)) / delta_eb)
        # Zero-variance paired gap: exact threshold is 7 * (2 * R_Y) * lam_exact / (3 * (n - 1)).
        thresh1 = (7.0 * (2.0 * r_y) * lam_exact) / (3.0 * (n1 - 1))
        thresh_last = (7.0 * (2.0 * r_y) * lam_exact) / (3.0 * (n_last_ck - 1))
        y_below1 = np.zeros((w_need, m_test), dtype=np.float64)
        y_below1[:, 0] = thresh1 * 0.99
        r_bel1 = run_sysrs_cv_crn_bai_np(
            y_below1, total_budget=b_test, payoff_range=r_y, eb_delta=delta_eb
        )
        assert r_bel1.final_pair_worlds > n1
        y_never = np.zeros((w_need, m_test), dtype=np.float64)
        y_never[:, 0] = thresh_last * 0.99
        r_nev = run_sysrs_cv_crn_bai_np(
            y_never, total_budget=b_test, payoff_range=r_y, eb_delta=delta_eb
        )
        assert r_nev.early_stopped is False and r_nev.final_pair_worlds == w_need
        y_above1 = np.zeros((w_need, m_test), dtype=np.float64)
        y_above1[:, 0] = thresh1 * 1.01
        r_abv = run_sysrs_cv_crn_bai_np(
            y_above1, total_budget=b_test, payoff_range=r_y, eb_delta=delta_eb
        )
        assert r_abv.early_stopped is True and r_abv.best_arm == 0 and r_abv.final_pair_worlds == n1
        assert r_abv.rollouts_used == m_test * n1

    # C2 regressions: beta_cv=None disables EB even with payoff_range+cv_range; bit-exact LOO
    # F_{-s}-measurability; small-n < 5 returns 0; clamped to [-beta_max, beta_max].
    c_zero = np.zeros((64, 4), dtype=np.float64)
    r_loo_eb = run_sysrs_cv_crn_bai_np(
        y_huge,
        total_budget=192,
        cv_preds=c_zero,
        cv_means=cv_means,
        beta_cv=None,
        payoff_range=100.0,
        cv_range=1.0,
    )
    assert r_loo_eb.early_stopped is False
    r_fix_eb = run_sysrs_cv_crn_bai_np(
        y_huge,
        total_budget=192,
        cv_preds=c_zero,
        cv_means=cv_means,
        beta_cv=0.5,
        payoff_range=100.0,
        cv_range=1.0,
    )
    # At R_diff = 2*100 + 2*0.5*1 = 201, rad(30) = 111.05 > 100 > rad(40) = 82.58 -> stops at phase 2.
    assert r_fix_eb.early_stopped is True and r_fix_eb.final_pair_worlds == 40
    assert r_fix_eb.rollouts_used == 150 and r_fix_eb.rollouts_used < 192

    y_loo = rng.normal(0.0, 1.0, size=(12, 4))
    c_loo = 0.8 * y_loo + rng.normal(0.0, 0.3, size=(12, 4))
    b_orig = _loo_pooled_beta(y_loo, c_loo, beta_max=10.0)
    y_mut, c_mut = y_loo.copy(), c_loo.copy()
    y_mut[5] = np.array([1.0e12, -1.0e12, 5.0e11, -5.0e11])
    c_mut[5] = np.array([-1.0e12, 1.0e12, 0.0, 0.0])
    b_mut = _loo_pooled_beta(y_mut, c_mut, beta_max=10.0)
    assert float(b_orig[5]) == float(b_mut[5])  # bit-for-bit identical (0 ULPs!)
    np.testing.assert_array_equal(_loo_pooled_beta(y_loo[:4], c_loo[:4]), np.zeros(4))
    assert (
        float(np.max(np.abs(_loo_pooled_beta(1.0e6 * y_loo, 1.0e-6 * c_loo, beta_max=3.5)))) <= 3.5
    )

    # C3 regressions: held-out proxy centering (c_raw[W_max:] strictly disjoint) has zero LOO bias
    # and disables EB; ambiguous W_cv == W_max without cv_means or cv_already_centered fails closed.
    with pytest.raises(ValueError):
        run_sysrs_cv_crn_bai_np(y_huge, total_budget=192, cv_preds=c_zero)
    with pytest.raises(ValueError):
        run_sysrs_cv_crn_bai_np(
            y_huge, total_budget=192, cv_preds=c_zero, cv_means=cv_means, cv_already_centered=True
        )
    # Verify zero statistical bias under held-out proxy bank + auto-LOO on null equal arms.
    n_null = 400
    diffs_null = np.zeros(n_null, dtype=np.float64)
    for t in range(n_null):
        c_big = rng.normal(2.5, 1.0, size=(128, 4))
        y_null = 0.7 * (c_big[:64] - 2.5) + rng.normal(0.0, 0.5, size=(64, 4))
        res_null = run_sysrs_cv_crn_bai_np(
            y_null, total_budget=192, cv_preds=c_big, beta_cv=None, payoff_range=10.0, cv_range=10.0
        )
        assert res_null.early_stopped is False
        diffs_null[t] = float(res_null.final_means[0] - res_null.final_means[1])
    z_bias = abs(float(np.mean(diffs_null))) / (
        float(np.std(diffs_null, ddof=1)) / math.sqrt(n_null)
    )
    assert z_bias < 3.5

    # m2 regression: exact tie across all 4 arms prefers lowest index 0 consistently.
    r_tie = run_sysrs_cv_crn_bai_np(np.zeros((24, 4)), total_budget=64)
    assert r_tie.best_arm == 0 and r_tie.elim_order == (3, 2, 1)


def test_constant_sum_margin_gate_rejects_kingmaking_and_computes_herfindahl() -> None:
    """Verify M_hat(a_0)==0, kingmaking rejection, GGSE, Herfindahl, and M1 illegal/+inf slots."""
    pi_prior = np.array([0.50, 0.30, 0.20, 0.00], dtype=np.float64)
    q_hero = np.array([0.00, 0.12, 0.05, math.nan], dtype=np.float64)
    q_opps = np.array(
        [
            [0.00, -0.26, +0.03, -math.inf],
            [0.00, +0.40, -0.04, math.nan],
            [0.00, -0.26, -0.04, -math.inf],
        ],
        dtype=np.float64,
    )

    res = certify_constant_sum_margin_gate_np(
        q_hero, q_opps, 0, pi_prior, tau_m=0.10, ggse_eps=0.02
    )
    assert float(res.m_hat[0]) == 0.0
    np.testing.assert_allclose(res.m_hat, np.array([0.0, 0.40, 0.03, 0.0]), atol=1.0e-15)
    np.testing.assert_array_equal(res.admissible_mask, np.array([True, False, True, False]))
    np.testing.assert_array_equal(res.rejected_mask, np.array([False, True, False, False]))
    assert res.raw_argmax_action == 1 and res.raw_argmax_rejected is True
    assert res.a_cert == 2 and res.incumbent_retained is False
    assert math.isclose(res.nashconv_upper_bound, 0.03, abs_tol=1.0e-15)
    expected_ggse = 0.02 * pi_prior
    expected_ggse[2] += 0.98
    np.testing.assert_allclose(res.pi_ggse, expected_ggse, atol=1.0e-15)
    assert float(res.pi_ggse[3]) == 0.0

    # tau_m = 0.0 retains incumbent; ggse_eps = 1.0 returns exact prior.
    r0 = certify_constant_sum_margin_gate_np(q_hero, q_opps, 0, pi_prior, tau_m=0.0, ggse_eps=0.0)
    assert r0.a_cert == 0 and r0.incumbent_retained is True and r0.nashconv_upper_bound == 0.0
    r1 = certify_constant_sum_margin_gate_np(q_hero, q_opps, 0, pi_prior, tau_m=0.10, ggse_eps=1.0)
    np.testing.assert_allclose(r1.pi_ggse, pi_prior, atol=1.0e-15)

    # M1 regression: +/-1e308 opponent leakage overflow on non-incumbent legal slot rejects cleanly!
    r_ovf = certify_constant_sum_margin_gate_np(
        np.array([-1.0e308, +1.0e308, +0.5e308, math.nan]),
        np.array(
            [
                [-1.0e308, +1.0e308, -1.0e308, -math.inf],
                [-1.0e308, -1.0e308, -1.0e308, math.nan],
                [-1.0e308, -1.0e308, -1.0e308, math.nan],
            ]
        ),
        0,
        np.array([0.4, 0.3, 0.3, 0.0]),
        tau_m=1.0e300,
    )
    assert math.isinf(float(r_ovf.m_hat[1])) and bool(r_ovf.rejected_mask[1])
    assert r_ovf.raw_argmax_action == 1 and r_ovf.raw_argmax_rejected is True
    assert r_ovf.a_cert == 2 and r_ovf.nashconv_upper_bound == 0.0

    # Herfindahl index bounds [1/K, 1.0] and clone-gridlock flag (> 0.5).
    r_div = certify_constant_sum_margin_gate_np(
        q_hero, q_opps, 0, pi_prior, opp_mix_weights=np.array([0.25, 0.25, 0.25, 0.25])
    )
    assert r_div.herfindahl_index == pytest.approx(0.25, abs=1.0e-15)
    assert r_div.clone_gridlock_risk is False
    r_3v1 = certify_constant_sum_margin_gate_np(
        q_hero, q_opps, 0, pi_prior, opp_mix_weights=np.array([0.75, 0.25])
    )
    assert r_3v1.herfindahl_index == pytest.approx(0.625, abs=1.0e-15)
    assert r_3v1.clone_gridlock_risk is True
    assert compute_herfindahl_index_np(np.array([3.0, 1.0])) == pytest.approx(0.625, abs=1.0e-15)
    assert compute_herfindahl_index_np(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0, abs=1.0e-15)


def test_fail_closed_validation_and_extreme_fp64_regimes() -> None:
    """AST zero-JAX/Torch check, strict fail-closed validation, M3/M5 overflow & +/-1e308 tests."""
    tree = ast.parse((_REPO_ROOT / "hydra3_v8" / "grpd_sysrs_margin.py").read_text("utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith(("jax", "torch", "scipy")) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(("jax", "torch", "scipy"))

    # Breakthrough #1 validation + M5 longdouble("1e400") & [1e308, 1e308] zero-warning checks.
    p2, a2, m2 = np.array([[0.5, 0.5]]), np.array([[1.0, -1.0]]), np.array([[True, True]])
    for bad in (np.array([[True, False]]), np.array([[0.5 + 0.0j, 0.5 + 0.0j]])):
        with pytest.raises(TypeError):
            compute_grpd_trrd_vopd_targets_np(bad, p2, a2, m2)
        with pytest.raises(TypeError):
            compute_grpd_trrd_vopd_targets_np(p2, bad, a2, m2)
        with pytest.raises(TypeError):
            compute_grpd_trrd_vopd_targets_np(p2, p2, bad, m2)
    with pytest.raises(TypeError):
        compute_grpd_trrd_vopd_targets_np(p2, p2, a2, np.array([[1, 1]], dtype=np.int64))
    with pytest.raises(TypeError):
        compute_grpd_trrd_vopd_targets_np(p2, p2, a2, m2, trrd_alpha=True)  # type: ignore[arg-type]
    for bad_p in (
        np.array([[np.nan, 0.5]]),
        np.array([[np.inf, 0.5]]),
        np.array([[0.6, 0.6]]),
        np.array([[-0.1, 1.1]]),
        np.array([[1.0e308, 1.0e308]]),
        np.array([[np.longdouble("1e400"), np.longdouble("0.0")]]),
    ):
        with pytest.raises(ValueError):
            compute_grpd_trrd_vopd_targets_np(bad_p, p2, a2, m2)
    with pytest.raises(ValueError):
        compute_grpd_trrd_vopd_targets_np(p2, p2, np.array([[np.nan, 0.0]]), m2)
    with pytest.raises(ValueError):
        compute_grpd_trrd_vopd_targets_np(p2, p2, a2, np.array([[False, False]]))

    # Breakthrough #2 validation + M3 overflow guard under -W error.
    for bad_s in ((True, 10), (4, np.bool_(True)), (4.0, 10)):
        with pytest.raises(TypeError):
            compute_sysrs_schedule_np(*bad_s)  # type: ignore[arg-type]
    for bad_v in ((1, 10), (0, 10), (4, 3)):
        with pytest.raises(ValueError):
            compute_sysrs_schedule_np(*bad_v)
    y_ok = np.zeros((24, 4), dtype=np.float64)
    with pytest.raises(TypeError):
        run_sysrs_cv_crn_bai_np(np.ones((24, 4), dtype=bool), total_budget=64)
    with pytest.raises(TypeError):
        run_sysrs_cv_crn_bai_np(y_ok.astype(np.complex128), total_budget=64)
    with pytest.raises(TypeError):
        run_sysrs_cv_crn_bai_np(y_ok, total_budget=64, eb_delta=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        run_sysrs_cv_crn_bai_np(
            y_ok,
            total_budget=64,
            cv_preds=y_ok,
            cv_already_centered=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        run_sysrs_cv_crn_bai_np(np.zeros((10, 4)), total_budget=64)
    with pytest.raises(ValueError):
        run_sysrs_cv_crn_bai_np(y_ok, total_budget=64, eb_delta=1.0)
    with pytest.raises(ValueError):
        run_sysrs_cv_crn_bai_np(y_ok, total_budget=64, beta_cv=0.5)
    # M3: CV centering / adjustment overflow fails closed with ValueError and zero RuntimeWarning.
    with pytest.raises(ValueError):
        run_sysrs_cv_crn_bai_np(
            y_ok,
            total_budget=64,
            cv_preds=np.full((24, 4), 1.0e308),
            cv_means=np.full(4, -1.0e308),
            beta_cv=1.0,
        )
    with pytest.raises(ValueError):
        run_sysrs_cv_crn_bai_np(
            np.full((24, 4), 1.0e308),
            total_budget=64,
            cv_preds=np.full((24, 4), -1.0e308),
            cv_already_centered=True,
            beta_cv=1.0,
        )

    # Breakthrough #3 validation + M5 longdouble("1e400") & [1e308, 1e308].
    qh2, qo2, pr2 = np.array([0.0, 1.0]), np.zeros((3, 2)), np.array([0.6, 0.4])
    with pytest.raises(TypeError):
        certify_constant_sum_margin_gate_np(qh2, qo2, False, pr2)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        certify_constant_sum_margin_gate_np(qh2, qo2, 0, np.array([True, False]))
    with pytest.raises(TypeError):
        certify_constant_sum_margin_gate_np(qh2.astype(np.complex128), qo2, 0, pr2)
    for bad_pr in (
        np.array([1.0, 0.0]),
        np.array([0.6, 0.6]),
        np.array([1.0e308, 1.0e308]),
        np.array([np.longdouble("1e400"), np.longdouble("0.0")]),
    ):
        with pytest.raises(ValueError):
            certify_constant_sum_margin_gate_np(qh2, qo2, 1 if bad_pr[1] == 0.0 else 0, bad_pr)
    with pytest.raises(ValueError):
        certify_constant_sum_margin_gate_np(np.array([math.nan, 1.0]), qo2, 0, pr2)
    with pytest.raises(ValueError):
        certify_constant_sum_margin_gate_np(qh2, np.zeros((2, 2)), 0, pr2)
    with pytest.raises(ValueError):
        certify_constant_sum_margin_gate_np(qh2, qo2, 0, pr2, tau_m=-1.0e-9)
    with pytest.raises(ValueError):
        compute_herfindahl_index_np(np.array([np.longdouble("1e400"), np.longdouble("0.0")]))

    # Extreme +/-1e308 valid regimes across all 3 breakthroughs (zero warnings under -W error).
    r_ext_g = compute_grpd_trrd_vopd_targets_np(
        np.array([[0.5, 0.5, -math.inf]]),
        np.array([[0.8, 0.2, math.nan]]),
        np.array([[+1.0e300, -1.0e300, math.nan]]),
        np.array([[True, True, False]]),
    )
    assert math.isfinite(r_ext_g.expected_adv_gain_gated) and r_ext_g.expected_adv_gain_gated > 0.0
    y_ext = np.full((24, 4), -1.0e308, dtype=np.float64)
    y_ext[:, 0] = +1.0e308
    y_ext[::2, 1] = -0.5e308
    c_ext = np.zeros((24, 4), dtype=np.float64)
    c_ext[::2, 1] = 0.25e308
    c_ext[1::2, 1] = -0.25e308
    r_ext_s = run_sysrs_cv_crn_bai_np(
        y_ext, total_budget=64, cv_preds=c_ext, cv_already_centered=True, beta_cv=None
    )
    assert r_ext_s.best_arm == 0 and bool(np.all(np.isfinite(r_ext_s.final_means)))
    assert math.isfinite(r_ext_s.final_paired_se)
    assert compute_herfindahl_index_np(np.array([1.0e308, 1.0e308])) == pytest.approx(0.5)
