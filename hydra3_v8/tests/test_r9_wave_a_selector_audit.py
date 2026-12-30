from __future__ import annotations

try:
    from _r9_wave_a_selector_decomp_common import (
        build_verified_action_tilt_target_np,
        decompose_3seat_saturation_np,
        decompose_phase_switch_np,
        decompose_placement_flow_f4_np,
        ep_1d_forward_moment_np,
        ep_multievent_jacobian_np,
        evaluate_four_selector_decomp_np,
        math,
        np,
        pytest,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._r9_wave_a_selector_decomp_common import (
        build_verified_action_tilt_target_np,
        decompose_3seat_saturation_np,
        decompose_phase_switch_np,
        decompose_placement_flow_f4_np,
        ep_1d_forward_moment_np,
        ep_multievent_jacobian_np,
        evaluate_four_selector_decomp_np,
        math,
        np,
        pytest,
    )


def test_audit_m1_to_m6_and_minor_regressions() -> None:
    """Regressions for Wave-135A MAJOR (M1-M6) and MINOR (m1-m2) findings under `-W error`."""
    # M1: indefinite cov rejected even when mu_i in {0, 1} or tau == 0; 1e308 cov safe.
    c_indef = np.array([[-0.5, 0.0], [0.0, 0.2]], dtype=np.float64)
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(c_indef, np.array([0.0, 0.5]), tau=2.0)
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(c_indef, np.array([0.5, 0.5]), tau=0.0)
    np.testing.assert_allclose(
        ep_multievent_jacobian_np(np.diag([1.0e308, 1.0e308]), np.array([0.5, 0.5]), tau=2.0),
        np.diag([0.25, 0.25]),
        atol=1e-14,
    )

    # M2: a1 == 0, a2 < 0 -> pairwise_interference; 1e-16-scale curves find exact p_star.
    assert decompose_3seat_saturation_np(0.0, 0.0, -1.0, -3.0).diagnosis == "pairwise_interference"
    assert decompose_3seat_saturation_np(0.0, 1e-16, 2e-16, 3e-16).p_star == 1.0
    assert math.isclose(
        decompose_3seat_saturation_np(0.0, 1e-16, 1e-16, 0.0).p_star, 0.5, abs_tol=1e-14
    )

    # M3: max-scaled pi_prior/weights, 1e200 grading SE, unsupported 1e308 slots, overflow guard.
    res_big = evaluate_four_selector_decomp_np(
        np.array([[1.0e308, 1.0e308, 0.0], [1.0e308, 1.0e308, 0.0]]),
        np.array([[0.0, 0.1, 1.0e308], [0.0, -0.1, -1.0e308]]),
        np.array([[[0.0, 0.0, 1.0e308]] * 3, [[0.0, 0.0, 1.0e308]] * 3]),
        np.array([[1.0e200, -1.0e200, 1.0e308], [-1.0e200, 1.0e200, -1.0e308]]),
        weights=np.array([1.0e308, 1.0e308]),
    )
    assert math.isfinite(res_big.se_mode_vs_greedy) and res_big.se_mode_vs_greedy > 1.0e199
    with pytest.raises(ValueError):
        evaluate_four_selector_decomp_np(
            np.array([[0.5, 0.5]]),
            np.array([[-1.0e308, 1.0e308]]),
            np.zeros((1, 3, 2)),
            np.zeros((1, 2)),
        )

    # M4: pi_full=1e308 rejected, teacher_pi_s=1e308 & ±1e308 CI safe, huge eta hits exact cap.
    with pytest.raises(ValueError):
        build_verified_action_tilt_target_np(
            np.array([1.0e308, 1.0e308]),
            np.array([0, 1]),
            np.array([0.5, 0.5]),
            np.zeros(2),
            np.zeros(2),
        )
    pi_m4 = np.array([0.4, 0.3, 0.3], dtype=np.float64)
    res_m4_sc = build_verified_action_tilt_target_np(
        pi_m4,
        np.array([0, 1]),
        np.array([1.0e308, 1.0e308]),
        np.array([-1.0e308, 0.1]),
        np.array([1.0e308, 0.2]),
    )
    assert math.isfinite(res_m4_sc.verified_lower_bound_full)
    for huge_eta in (1.0e18, 1.0e25, 1.0e308):
        res_eta = build_verified_action_tilt_target_np(
            pi_m4,
            np.array([0, 1]),
            np.array([0.05, 0.95]),
            np.array([-0.5, 0.5]),
            np.array([-0.1, 0.9]),
            eta=huge_eta,
            max_kl=0.01,
            max_tv=0.5,
        )
        assert res_eta.kl_full <= 0.01 + 1e-15 and abs(res_eta.kl_full - 0.01) < 1e-10
        assert res_eta.tv_full <= 0.5

    # M5: baseline type check, disjoint count bounds, and -120 * (f4 / ng) overflow guard.
    with pytest.raises(TypeError):
        decompose_placement_flow_f4_np(10, 2, 3, 4, 100, baseline="invalid")  # type: ignore[arg-type]
    for bad_args in (
        (101, 0, 0, 0, 100, None),
        (60, 0, 50, 0, 100, None),
        (60, 0, 20, 30, 100, None),
        (60, 0, 10, 0, 100, 50),
        (60, 0, 10, 15, 100, 30),
    ):
        with pytest.raises(ValueError):
            decompose_placement_flow_f4_np(*bad_args[:5], n_s4_23_entries=bad_args[5])
    big_f4 = decompose_placement_flow_f4_np(1.0e307, 0.0, 0.0, 0.0, 1.0e308)
    assert math.isclose(big_f4.raw_avoid4_pl120, -12.0, rel_tol=1e-14)

    # M6: mixed-bool sequences & longdouble("1e400") under -W error.
    with pytest.raises(TypeError):
        evaluate_four_selector_decomp_np(
            [[True, 0.5]],  # type: ignore[arg-type]
            np.zeros((1, 2)),
            np.zeros((1, 3, 2)),
            np.zeros((1, 2)),
        )
    with pytest.raises(TypeError):
        build_verified_action_tilt_target_np(
            pi_m4,
            [True, 0],
            np.array([0.5, 0.5]),
            np.zeros(2),
            np.zeros(2),  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        ep_1d_forward_moment_np(np.array([np.longdouble("1e400")]), np.array([0.5]))

    # m1 & m2: 10**400 scalar OverflowError -> ValueError; phase-switch & 3-seat overflow guards.
    with pytest.raises(ValueError):
        decompose_phase_switch_np(10**400, 0.0, 0.0, 0.0)
    ps_big = decompose_phase_switch_np(0.0, 1.0e308, 0.0, 1.0e308)
    assert math.isclose(ps_big.g_pre, 1.0e308, rel_tol=1e-14) and ps_big.g_late == 0.0
    with pytest.raises(ValueError):
        decompose_phase_switch_np(-1.0e308, 1.0e308, 0.0, 0.0)
    with pytest.raises(ValueError):
        decompose_3seat_saturation_np(0.0, 1.0e308, -1.0e308, 0.0)
    with pytest.raises(ValueError):
        decompose_3seat_saturation_np(0.0, 1.0, 2.0, 3.0, se2=1.0e308)


def test_audit_r1_to_r5_residual_regressions() -> None:
    """Regressions for Wave-135A residual findings R1-R5 under `python -B -W error`."""
    # R1: 3x3 rank-2 cov across multi-scale & 3-scale extreme tau vectors.
    c3 = np.array([[0.25, 0.25, 0.10], [0.25, 0.25, 0.10], [0.10, 0.10, 0.25]], dtype=np.float64)
    mu3 = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    rho, omr2 = 0.4, 1.0 - 0.16
    r1_cases = (
        (1e13, 1e13, 1.0),
        (1e15, 1e15, 1.0),
        (1e20, 1e20, 1.0),
        (1e20, 2e20, 1.0),
        (1e308, 1e308, 1.0),
        (5e307, 1e308, 1.0),
        (1e308, 1e150, 1.0),
    )
    for t0, t1, t2 in r1_cases:
        j = ep_multievent_jacobian_np(c3, mu3, np.array([t0, t1, t2], dtype=np.float64))
        tm = max(t0, t1, t2)
        a, b, c = t0 / tm, t1 / tm, t2 / tm
        ab = a + b
        det_s = (1.0 / tm) + ab + c + omr2 * ab * t2
        r01 = [a * (1.0 + omr2 * t2) / det_s, b * (1.0 + omr2 * t2) / det_s, (rho * c) / det_s]
        r2 = [(rho * a) / det_s, (rho * b) / det_s, (c + omr2 * ab * t2) / det_s]
        np.testing.assert_allclose(j, 0.25 * np.array([r01, r01, r2]), atol=1e-12)

    # R2: subnormal min_var=1e-320 / mu=5e-320 fails closed with ValueError (zero warnings).
    with pytest.raises(ValueError):
        ep_multievent_jacobian_np(
            np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([5.0e-320, 0.5]), min_var=1.0e-320
        )

    # R3: finite inputs producing infinite piKL diagnostics fail closed with ValueError.
    with pytest.raises(ValueError):
        evaluate_four_selector_decomp_np(
            np.array([[0.2, 0.4, 0.4]]),
            np.array([[0.0, -1.0e308, 1.0e308]]),
            np.zeros((1, 3, 3)),
            np.zeros((1, 3)),
            lam_pikl=1.0,
        )

    # R4: shift-invariant tie tolerance returns p_star=1.0 under 1e6 offset.
    shifted = decompose_3seat_saturation_np(1.0e6, 1.0e6 + 2e-10, 1.0e6 + 4e-10, 1.0e6 + 6e-10)
    assert shifted.p_star == 1.0

    # R5: beta == 0.0 underflow implies exact zero tilt (kl_full == 0.0, q_s == pi_s).
    pi_r5 = np.array([0.4, 0.3, 0.3], dtype=np.float64)
    res_r5 = build_verified_action_tilt_target_np(
        pi_r5,
        np.array([0, 1]),
        np.array([0.05, 0.95]),
        np.array([-0.5, 0.5]),
        np.array([-0.1, 0.9]),
        eta=1.0e308,
        max_kl=1.0e-100,
        max_tv=0.5,
    )
    assert res_r5.beta == 0.0 and res_r5.kl_full == 0.0 and res_r5.tv_full == 0.0
    np.testing.assert_array_equal(res_r5.q_full, pi_r5)


def test_audit_r6_factor_space_rotated_rank_deficient_and_near_singular() -> None:
    """R6 regressions: zero-subtraction factor-space Woodbury on rotated rank-1/2 & near-singular."""
    mu3 = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    d_var3 = mu3 * (1.0 - mu3)

    # Rotated rank-1: exact closed-form J = (v v^T diag(t)) / (1 + sum_k t_k v_k^2 / d_k).
    for vec in (np.array([0.3, 0.1, 0.4]), np.array([0.3, 0.2, 0.4])):
        c_r1 = np.outer(vec, vec)
        for tau_v in (np.array([1.0e308, 1.0e20, 1.0]), np.array([1.0e25, 1.0e18, 1.0])):
            j = ep_multievent_jacobian_np(c_r1, mu3, tau_v)
            tm = float(np.max(tau_v))
            t_s = tau_v / tm
            denom_s = (1.0 / tm) + float(np.sum(t_s * (vec * vec) / d_var3))
            j_exact = np.outer(vec, vec * t_s) / denom_s
            np.testing.assert_allclose(j, j_exact, atol=1e-12)
            assert bool(np.all(np.diag(j) >= -1e-15)) and bool(np.all(np.diag(j) <= d_var3 + 1e-15))
            # Sub-epsilon J[1, 1] is exact (no phantom ~0.25 roundoff dust).
            assert float(j[1, 1]) < 1.0e-6

    # Rotated rank-2 3x3 at [1e308, 1e150, 1e20]: exact 2-column dominance, zero phantom J[:, 2].
    rng = np.random.default_rng(135)
    a_r2 = rng.normal(0.0, 0.3, size=(3, 2))
    c_r2 = a_r2 @ a_r2.T
    j_r2 = ep_multievent_jacobian_np(c_r2, mu3, np.array([1.0e308, 1.0e150, 1.0e20]))
    assert bool(np.all(np.isfinite(j_r2)))
    assert bool(np.all(np.diag(j_r2) >= -1e-15)) and bool(np.all(np.diag(j_r2) <= d_var3 + 1e-15))
    # Coords 0 and 1 span the entire rank-2 range with 1e308, 1e150 >> 1e20 -> column 2 is ~0.
    assert float(np.max(np.abs(j_r2[:, 2]))) < 1.0e-12
    assert math.isclose(float(j_r2[0, 0]), 0.25, abs_tol=1e-12)
    assert math.isclose(float(j_r2[1, 1]), 0.25, abs_tol=1e-12)
    assert math.isclose(float(j_r2[2, 2]), 0.0, abs_tol=1e-12)

    # Near-singular rho = 1 - 1e-12 at [1e308, 1e20] and [1e308, 1e-308].
    mu2 = np.array([0.5, 0.5], dtype=np.float64)
    rho_ns = 1.0 - 1.0e-12
    c_ns = 0.25 * np.array([[1.0, rho_ns], [rho_ns, 1.0]], dtype=np.float64)
    j_ns_hi = ep_multievent_jacobian_np(c_ns, mu2, np.array([1.0e308, 1.0e20]))
    # Residual variance 1 - rho^2 ~ 2e-12 times tau2 = 1e20 is ~2e8 >> 1 -> both coords pinned!
    np.testing.assert_allclose(j_ns_hi, np.diag([0.25, 0.25]), atol=1e-7)
    j_ns_lo = ep_multievent_jacobian_np(c_ns, mu2, np.array([1.0e308, 1.0e-308]))
    np.testing.assert_allclose(j_ns_lo, [[0.25, 0.0], [0.25 * rho_ns, 0.0]], atol=1e-12)

    # 4x4 rotated rank-2 across 4 extreme scales [1e308, 1e200, 1e100, 1.0]: exact 16-digit decay.
    b4 = rng.normal(0.0, 0.3, size=(2, 2))
    a4 = np.vstack([b4, 0.7 * b4[0] - 1.3 * b4[1], -0.4 * b4[0] + 0.9 * b4[1]])
    j4 = ep_multievent_jacobian_np(a4 @ a4.T, np.full(4, 0.5), np.array([1e308, 1e200, 1e100, 1.0]))
    assert math.isclose(float(j4[0, 0]), 0.25, abs_tol=1e-12)
    assert math.isclose(float(j4[1, 1]), 0.25, abs_tol=1e-12)
    assert float(np.max(np.abs(j4[:, 2:]))) < 1.0e-99
