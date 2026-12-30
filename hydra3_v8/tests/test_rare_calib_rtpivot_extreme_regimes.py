from __future__ import annotations

try:
    from _rare_calib_rtpivot_common import (
        StratumQlloMcgradCalibrator,
        dyadic_stratum_allocation,
        dyadic_stratum_importance_weights,
        math,
        np,
        pytest,
        quad,
        shifted_power_bregman_loss,
        singular_clip_2d,
        snr_weighted_kuiper_mce,
        weighted_rt_pivot_compress,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._rare_calib_rtpivot_common import (
        StratumQlloMcgradCalibrator,
        dyadic_stratum_allocation,
        dyadic_stratum_importance_weights,
        math,
        np,
        pytest,
        quad,
        shifted_power_bregman_loss,
        singular_clip_2d,
        snr_weighted_kuiper_mce,
        weighted_rt_pivot_compress,
    )


def test_spb_c1_extreme_regimes_properness_alpha_near_1_and_5000() -> None:
    """C1 regressions: safe log for r<-0.5, alpha=5000, alpha->1+, y=p=0 short-circuit, 1e308 w."""
    for q in (0.5, 0.999):
        y_b, w_b = np.array([0.0, 1.0]), np.array([1.0 - q, q])
        opt = shifted_power_bregman_loss(y_b, [q, q], alpha=3.0, weights=w_b, eps=1.0e-4)
        for d in (-1.0e-4, -1.0e-5, 1.0e-5, 1.0e-4):
            pa = min(max(q + d, 0.0), 1.0)
            assert (
                shifted_power_bregman_loss(y_b, [pa, pa], alpha=3.0, weights=w_b, eps=1.0e-4) > opt
            )

    assert math.isfinite(shifted_power_bregman_loss([0.0], [0.5], alpha=1.5, eps=1.0e-17))
    got_5k = shifted_power_bregman_loss([0.9998], [0.9999], alpha=5000.0, eps=1.0e-4)
    ref_5k, _ = quad(lambda t: (t - 0.9998) * ((t + 1.0e-4) ** (-5000.0)), 0.9998, 0.9999)
    assert math.isclose(got_5k, ref_5k, rel_tol=1.0e-9)

    for a_near in (1.0 + 1.0e-12, 1.0 + 1.0e-15):
        got_1 = shifted_power_bregman_loss([0.0], [0.5], alpha=a_near, eps=1.0e-4)
        ref_1, _ = quad(lambda t, a=a_near: t * ((t + 1.0e-4) ** (-a)), 0.0, 0.5)
        assert math.isclose(got_1, ref_1, rel_tol=1.0e-10)

    assert shifted_power_bregman_loss([0.0], [0.0], alpha=100.0, eps=1.0e-4) == 0.0
    loss_big_w = shifted_power_bregman_loss(
        [0.0, 1.0], [0.2, 0.8], alpha=1.5, weights=[1e308, 1e308]
    )
    loss_unit = shifted_power_bregman_loss([0.0, 1.0], [0.2, 0.8], alpha=1.5, weights=[1.0, 1.0])
    assert math.isclose(loss_big_w, loss_unit, rel_tol=1.0e-14)


def test_rt_pivot_c2_m3_extreme_scales_and_tiny_weight_spike() -> None:
    """C2/M3 regressions: 1e-16*1e16 spike preservation, 1e-200/1e-18 moments, 1e308 w, 1e200 U."""
    rng = np.random.default_rng(13502)
    n = 40
    w_tiny = np.full(n, 1.0 / (n - 1), dtype=np.float64)
    w_tiny[0] = 1.0e-16
    w_tiny /= float(np.sum(w_tiny))
    m_spike = rng.standard_normal((n, 2))
    m_spike[0, 0] = 1.0e16
    res_sp = weighted_rt_pivot_compress(w_tiny, m_spike, rng.standard_normal((n, 4)), target_k=10)
    assert res_sp.n_distinct <= 10
    assert res_sp.moment_err_inf <= 1.0e-12

    m_tiny = rng.standard_normal((n, 3)) * 1.0e-200
    res_200 = weighted_rt_pivot_compress(
        np.full(n, 1.0e308), m_tiny, rng.standard_normal((n, 4)) * 1.0e200, target_k=10
    )
    assert res_200.n_distinct <= 10
    assert res_200.moment_err_inf <= 1.0e-211

    with pytest.raises(ValueError):
        weighted_rt_pivot_compress(
            np.ones(20),
            rng.standard_normal((20, 6)) * 1.0e-18,
            rng.standard_normal((20, 2)),
            target_k=5,
        )

    w_sub = np.ones(n, dtype=np.float64)
    w_sub[0] = 1.0e-315
    res_sub = weighted_rt_pivot_compress(
        w_sub, rng.standard_normal((n, 3)), rng.standard_normal((n, 4)), target_k=8
    )
    assert res_sub.n_distinct <= 8 and res_sub.moment_err_inf <= 1.0e-12


def test_rt_pivot_r1_r2_heavy_light_mixtures_and_underflow_guards() -> None:
    """R1/R2 regressions: heavy+light rank accuracy and 1e-200 / 5e-324 underflow immunity."""
    rng = np.random.default_rng(13510)

    # R1: heavy (0.5) + light (1e-14) mixture must not undercount algebraic rank (6).
    w_r1 = np.full(100, 1.0e-14, dtype=np.float64)
    w_r1[:2] = 0.5
    w_r1 /= float(np.sum(w_r1))
    m_r1 = rng.standard_normal((100, 5))
    u_r1 = np.empty((100, 0), dtype=np.float64)
    res_r1 = weighted_rt_pivot_compress(w_r1, m_r1, u_r1, target_k=10)
    assert res_r1.n_distinct <= 10
    assert res_r1.moment_err_inf < 1.0e-12
    assert abs(float(np.sum(res_r1.weights)) - 1.0) < 1.0e-13
    with pytest.raises(ValueError):
        weighted_rt_pivot_compress(w_r1, m_r1, u_r1, target_k=4)

    # R2a: locked heavy (0.2) + light (1e-200) carrying 1e200 moments (constant & varying).
    w_r2 = np.full(50, 1.0e-200, dtype=np.float64)
    w_r2[:5] = 0.2
    m_r2 = rng.standard_normal((50, 3))
    m_r2[5:, 0] = 1.0e200
    u_r2 = rng.standard_normal((50, 4))
    res_r2 = weighted_rt_pivot_compress(w_r2, m_r2, u_r2, target_k=10)
    assert res_r2.n_distinct <= 10
    assert res_r2.moment_err_inf < 1.0e-11
    m_r2_var = rng.standard_normal((50, 3))
    m_r2_var[5:, 0] = rng.uniform(0.5, 1.5, size=45) * 1.0e200
    res_r2_var = weighted_rt_pivot_compress(w_r2, m_r2_var, u_r2, target_k=10)
    assert res_r2_var.n_distinct <= 10
    assert res_r2_var.moment_err_inf < 1.0e-11

    # R2b: subnormal 5e-324 light weights alongside 0.2 heavy weights.
    w_denorm = np.full(50, np.nextafter(0.0, 1.0), dtype=np.float64)
    w_denorm[:5] = 0.2
    res_denorm = weighted_rt_pivot_compress(
        w_denorm, rng.standard_normal((50, 3)), rng.standard_normal((50, 6)), target_k=10
    )
    assert res_denorm.n_distinct <= 10
    assert abs(float(np.sum(res_denorm.weights)) - 1.0) < 1.0e-13
    assert res_denorm.moment_err_inf < 1.0e-12

    # R3: ucap=False mixing O(1) and <=1e-301 weights where alp has only one sign > 1e-300.
    m_r3 = rng.standard_normal((20, 1))
    for w_tail in (np.nextafter(0.0, 1.0), 1.0e-310):
        w_r3 = np.full(20, w_tail, dtype=np.float64)
        w_r3[:3] = 0.32
        for u_r3 in (np.empty((20, 0), dtype=np.float64), rng.standard_normal((20, 3))):
            res_r3 = weighted_rt_pivot_compress(w_r3, m_r3, u_r3, target_k=4)
            assert res_r3.n_distinct <= 4
            assert abs(float(np.sum(res_r3.weights)) - 1.0) < 1.0e-13
            assert res_r3.moment_err_inf < 1.0e-12


def test_calibrator_and_kuiper_c4_c5_m1_m2_m4_m6_regressions() -> None:
    """C4/C5/M1/M2/M4/M6/m1-m4 regressions under -W error."""
    rng = np.random.default_rng(13504)
    p_c = rng.uniform(0.01, 0.5, size=200)
    y_c = rng.binomial(1, p_c).astype(np.float64)
    cal_ref = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_c, y_c, weights=np.ones(200))
    p_ref = cal_ref.predict_proba(p_c)
    mce_ref = snr_weighted_kuiper_mce(y_c, p_c, weights=np.ones(200))
    for sc in (1.0e-200, 1.0e-16, 1.0e200, 1.0e308):
        cal_s = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(
            p_c, y_c, weights=np.full(200, sc)
        )
        np.testing.assert_allclose(cal_s.predict_proba(p_c), p_ref, rtol=1.0e-12, atol=1.0e-12)
        assert math.isclose(
            snr_weighted_kuiper_mce(y_c, p_c, weights=np.full(200, sc)), mce_ref, rel_tol=1e-13
        )

    # M1: eps < 1e-15 rejected; jeffreys_alpha=1e-18 on all-1 stratum stays finite in (0, 1).
    with pytest.raises(ValueError):
        StratumQlloMcgradCalibrator(eps=1.0e-16)
    cal_j = StratumQlloMcgradCalibrator(use_mcgrad=False, jeffreys_alpha=1.0e-18).fit(
        np.full(50, 0.5), np.ones(50)
    )
    pj = cal_j.predict_proba(np.full(50, 0.5))
    assert bool(np.all(np.isfinite(pj))) and bool(np.all((pj > 0.0) & (pj < 1.0)))

    # M2: leaf_l2=0.0 + 1e308/1.5e308 context values split cleanly without overflow/div0 warnings.
    x_big = np.where(rng.binomial(1, 0.5, size=2000) > 0, 1.0e308, 1.5e308)[:, None]
    p_m2 = rng.uniform(0.1, 0.4, size=2000)
    y_m2 = rng.binomial(1, np.where(x_big[:, 0] > 1.2e308, 0.7, 0.1)).astype(np.float64)
    cal_m2 = StratumQlloMcgradCalibrator(leaf_l2=0.0, min_sum_hessian=20.0, max_trees=3).fit(
        p_m2, y_m2, X=x_big
    )
    assert cal_m2.n_trees_fitted >= 1

    # M4: near-constant logits (sd=5e-12) return exact identity QLLO without 1e20 explosion.
    p_nc = 0.2 + rng.normal(0.0, 1.0e-12, size=100)
    y_nc = np.array([1.0] * 20 + [0.0] * 80, dtype=np.float64)
    cal_nc = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_nc, y_nc)
    assert cal_nc.stratum_params[0].a == 1.0 and cal_nc.stratum_params[0].b == 0.0

    # M6: zero-weight stratum omitted from stratum_params (uses global fallback); strict (0, 1).
    s_zw = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    w_zw = np.array([1.0] * 100 + [0.0] * 100, dtype=np.float64)
    cal_zw = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_c, y_c, strata=s_zw, weights=w_zw)
    assert 1 not in cal_zw.stratum_params
    p_ext = cal_zw.predict_proba(np.array([0.0, 1.0]), strata=np.array([1, 1]))
    assert bool(np.all((p_ext > 0.0) & (p_ext < 1.0)))

    # m1-m4: empty val_data rejected; internal val_frac=0.2 fits QLLO strictly on tr_idx only.
    with pytest.raises(ValueError):
        StratumQlloMcgradCalibrator(use_mcgrad=True).fit(p_c, y_c, val_data=([], [], None, None))
    cal_v = StratumQlloMcgradCalibrator(use_mcgrad=True, max_trees=3, val_frac=0.2, seed=7).fit(
        p_c, y_c
    )
    vi = np.random.default_rng(7).permutation(200)[:40]
    tr_m = np.ones(200, dtype=bool)
    tr_m[vi] = False
    cal_tr_only = StratumQlloMcgradCalibrator(use_mcgrad=False).fit(p_c[tr_m], y_c[tr_m])
    assert math.isclose(cal_v.stratum_params[0].a, cal_tr_only.stratum_params[0].a, rel_tol=1e-13)
    assert math.isclose(cal_v.stratum_params[0].b, cal_tr_only.stratum_params[0].b, rel_tol=1e-13)


def test_dyadic_c6_huge_budgets_and_m5_bool_longdouble_rejections() -> None:
    """C6/M5 regressions: 2**62+7 / 2**63-1 exact sums, 1e308 masses, bool & longdouble guards."""
    for b in (2**62 + 7, 2**63 - 1, 2**62):
        c = dyadic_stratum_allocation([1.0e308, 1.5e308, 1.2e308, 1.0e307], total_budget=b)
        assert sum(int(x) for x in c) == b
        assert bool(np.all(c >= 1))
    iw = dyadic_stratum_importance_weights(
        [1.0e308, 1.0e308], np.array([2**62, 2**62], dtype=np.int64)
    )
    np.testing.assert_allclose(iw, [1.0, 1.0], rtol=1.0e-14)

    with pytest.raises(TypeError):
        dyadic_stratum_allocation([0.5, 0.5], 4.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dyadic_stratum_allocation([0.5, 0.5], True)
    with pytest.raises(TypeError):
        dyadic_stratum_importance_weights([0.5, 0.5], [True, False])
    with pytest.raises(TypeError):
        singular_clip_2d([[1.0, True], [0.0, 1.0]], c_max=2.0)
    with pytest.raises(TypeError):
        singular_clip_2d(np.eye(2), c_max=True)
    with pytest.raises(TypeError):
        shifted_power_bregman_loss([0.0], [0.5], alpha=True)
    with pytest.raises(TypeError):
        snr_weighted_kuiper_mce([0.0, 1.0], [0.5, True])
    with pytest.raises(TypeError):
        StratumQlloMcgradCalibrator(max_trees=True)
    with pytest.raises(TypeError):
        StratumQlloMcgradCalibrator().fit([0.2, 0.3], [0.0, 1.0], X=[1.0, True])
    with pytest.raises(ValueError):
        singular_clip_2d(np.array([[np.longdouble("1e400"), 0.0], [0.0, 1.0]]))
