from __future__ import annotations

try:
    from _rl_report5_single_interv_common import (
        _fourth_order_fd,
        compute_gate_gradient_replacement,
        compute_rnad_gate_kl_term,
        compute_within_group_kl,
        math,
        np,
        partial_gate_policy_from_z,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._rl_report5_single_interv_common import (
        _fourth_order_fd,
        compute_gate_gradient_replacement,
        compute_rnad_gate_kl_term,
        compute_within_group_kl,
        math,
        np,
        partial_gate_policy_from_z,
    )


def test_thm87_reverse_kl_gate_derivative_singleton_and_no_double_count() -> None:
    """Test 3: Exact Thm 87 FD check on Call/Pass & Riichi/Dama + §5.4 interpolation identity."""
    # Case 1: Multi-action Call/Pass (`|G1|=4` calls, `|G0|=1` pass, `|out|=2`, so K1 != 0, K0 == 0).
    mg0_cp = np.array([True, False, False, False, False, False, False], dtype=bool)
    mg1_cp = np.array([False, True, True, True, True, False, False], dtype=bool)
    m_cp, m_ref_cp = 0.62, 0.54
    p_cp, p_ref_cp = 0.18, 0.31
    z_cp = math.log(p_cp / (1.0 - p_cp))
    z_ref_cp = math.log(p_ref_cp / (1.0 - p_ref_cp))

    c0_cp = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c1_cp = np.array([0.0, 0.45, 0.25, 0.20, 0.10, 0.0, 0.0], dtype=np.float64)
    c1_ref_cp = np.array([0.0, 0.15, 0.30, 0.25, 0.30, 0.0, 0.0], dtype=np.float64)
    out_cp = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.22, 0.16], dtype=np.float64)
    out_ref_cp = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.26, 0.20], dtype=np.float64)
    pi_ref_cp = partial_gate_policy_from_z(
        z_ref_cp, m_ref_cp, c0_cp, c1_ref_cp, out_ref_cp, mg0_cp, mg1_cp
    )

    def kl_cp(z_val: float) -> float:
        pi_z = partial_gate_policy_from_z(z_val, m_cp, c0_cp, c1_cp, out_cp, mg0_cp, mg1_cp)
        return float(np.sum(pi_z * (np.log(pi_z) - np.log(pi_ref_cp))))

    k0_cp = float(compute_within_group_kl(c0_cp[mg0_cp], c0_cp[mg0_cp]))
    k1_cp = float(compute_within_group_kl(c1_cp[mg1_cp], c1_ref_cp[mg1_cp]))
    assert k0_cp == 0.0
    assert k1_cp > 0.10

    pi_cp = partial_gate_policy_from_z(z_cp, m_cp, c0_cp, c1_cp, out_cp, mg0_cp, mg1_cp)
    k_gate_cp = float(
        compute_rnad_gate_kl_term(
            z_cp, z_ref_cp, pi_cp[mg0_cp], pi_cp[mg1_cp], pi_ref_cp[mg0_cp], pi_ref_cp[mg1_cp]
        )
    )
    # Masked full-vector form must give the identical K_gate.
    k_gate_cp_masked = float(
        compute_rnad_gate_kl_term(
            z_cp,
            z_ref_cp,
            np.where(mg0_cp, pi_cp, 0.0),
            np.where(mg1_cp, pi_cp, 0.0),
            np.where(mg0_cp, pi_ref_cp, 0.0),
            np.where(mg1_cp, pi_ref_cp, 0.0),
        )
    )
    assert abs(k_gate_cp - k_gate_cp_masked) < 1.0e-15
    assert abs(k_gate_cp - ((z_cp - z_ref_cp) + k1_cp - k0_cp)) < 1.0e-14

    h_cp = m_cp * p_cp * (1.0 - p_cp)
    fd_kl_cp = _fourth_order_fd(kl_cp, z_cp)
    assert abs(fd_kl_cp - h_cp * k_gate_cp) < 1.0e-10
    # Dropping K1 - K0 fails by exactly H * |K1 - K0|.
    assert abs((fd_kl_cp - h_cp * (z_cp - z_ref_cp)) - h_cp * k1_cp) < 1.0e-10

    # Case 2: Both G0 and G1 multi-action (K0 != 0 and K1 != 0).
    mg0_m = np.array([True, True, False, False, False], dtype=bool)
    mg1_m = np.array([False, False, True, True, False], dtype=bool)
    c0_m = np.array([0.80, 0.20, 0.0, 0.0, 0.0], dtype=np.float64)
    c0_rm = np.array([0.30, 0.70, 0.0, 0.0, 0.0], dtype=np.float64)
    c1_m = np.array([0.0, 0.0, 0.25, 0.75, 0.0], dtype=np.float64)
    c1_rm = np.array([0.0, 0.0, 0.60, 0.40, 0.0], dtype=np.float64)
    out_m = np.array([0.0, 0.0, 0.0, 0.0, 0.45], dtype=np.float64)
    out_rm = np.array([0.0, 0.0, 0.0, 0.0, 0.35], dtype=np.float64)
    m_m, m_rm = 0.55, 0.65
    z_m, z_rm = -0.8, 0.4
    p_m = 1.0 / (1.0 + math.exp(-z_m))
    pi_rm = partial_gate_policy_from_z(z_rm, m_rm, c0_rm, c1_rm, out_rm, mg0_m, mg1_m)

    def kl_m(z_val: float) -> float:
        pi_z = partial_gate_policy_from_z(z_val, m_m, c0_m, c1_m, out_m, mg0_m, mg1_m)
        return float(np.sum(pi_z * (np.log(pi_z) - np.log(pi_rm))))

    k_gate_m = float(
        compute_rnad_gate_kl_term(z_m, z_rm, c0_m[mg0_m], c1_m[mg1_m], c0_rm[mg0_m], c1_rm[mg1_m])
    )
    assert abs(_fourth_order_fd(kl_m, z_m) - m_m * p_m * (1.0 - p_m) * k_gate_m) < 1.0e-10

    # Case 3: Singleton Riichi/Dama pair (`|G0| = |G1| = 1`): exact K0 = K1 = 0.
    mg0_rd = np.array([True, False, False, False], dtype=bool)
    mg1_rd = np.array([False, True, False, False], dtype=bool)
    c0_rd = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    c1_rd = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    out_rd = np.array([0.0, 0.0, 0.40, 0.25], dtype=np.float64)
    out_rrd = np.array([0.0, 0.0, 0.35, 0.20], dtype=np.float64)
    m_rd, m_rrd = 0.35, 0.45
    z_rd, z_rrd = -3.2, -1.5
    p_rd = 1.0 / (1.0 + math.exp(-z_rd))
    pi_rd = partial_gate_policy_from_z(z_rd, m_rd, c0_rd, c1_rd, out_rd, mg0_rd, mg1_rd)
    pi_rrd = partial_gate_policy_from_z(z_rrd, m_rrd, c0_rd, c1_rd, out_rrd, mg0_rd, mg1_rd)

    assert float(compute_within_group_kl(pi_rd[mg0_rd], pi_rrd[mg0_rd])) == 0.0
    assert float(compute_within_group_kl(pi_rd[mg1_rd], pi_rrd[mg1_rd])) == 0.0
    assert float(compute_within_group_kl(float(pi_rd[0]), float(pi_rrd[0]))) == 0.0
    k_gate_rd = float(
        compute_rnad_gate_kl_term(
            z_rd, z_rrd, pi_rd[mg0_rd], pi_rd[mg1_rd], pi_rrd[mg0_rd], pi_rrd[mg1_rd]
        )
    )
    assert abs(k_gate_rd - (z_rd - z_rrd)) < 1.0e-15

    def kl_rd(z_val: float) -> float:
        pi_z = partial_gate_policy_from_z(z_val, m_rd, c0_rd, c1_rd, out_rd, mg0_rd, mg1_rd)
        return float(np.sum(pi_z * (np.log(pi_z) - np.log(pi_rrd))))

    assert (
        abs(_fourth_order_fd(kl_rd, z_rd) - m_rd * p_rd * (1.0 - p_rd) * (z_rd - z_rrd)) < 1.0e-10
    )

    # Part B: Exact §5.4 non-double-counting interpolation identity (< 1e-12) across 1,000 random points.
    rng = np.random.default_rng(8700)
    n_pts = 1000
    alpha = rng.uniform(0.0, 0.25, size=n_pts)
    m_arr = rng.uniform(0.05, 1.0, size=n_pts)
    p_arr = rng.uniform(0.005, 0.995, size=n_pts)
    d_prod = rng.normal(0.0, 1.5, size=n_pts)
    d_term = rng.normal(0.0, 1.5, size=n_pts)
    kg_arr = rng.normal(0.0, 2.0, size=n_pts)
    beta_kl = 0.07
    kappa = 0.85
    c_scale = 0.25

    h_arr = m_arr * p_arr * (1.0 - p_arr)
    g_base = h_arr * (d_prod - beta_kl * kg_arr)
    g_extra = compute_gate_gradient_replacement(
        alpha, m_arr, p_arr, d_term, d_prod, kg_arr, beta_kl, kappa=kappa, c_scale=c_scale
    )
    lhs = g_base + g_extra
    rhs = (1.0 - kappa * alpha) * h_arr * (d_prod - beta_kl * kg_arr) + (
        kappa * alpha * c_scale * (d_term - beta_kl * kg_arr)
    )
    assert float(np.max(np.abs(lhs - rhs))) < 1.0e-12

    # Equilibrium fixed-point preservation: `Delta_prod == Delta_term == beta * K_gate => g_extra == 0`.
    d_eq = beta_kl * kg_arr
    g_eq = compute_gate_gradient_replacement(
        alpha, m_arr, p_arr, d_eq, d_eq, kg_arr, beta_kl, kappa=kappa, c_scale=c_scale
    )
    assert float(np.max(np.abs(g_eq))) < 1.0e-14
