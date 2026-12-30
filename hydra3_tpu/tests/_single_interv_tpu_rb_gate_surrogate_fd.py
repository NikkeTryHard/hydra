from __future__ import annotations

from ._h3_si_common import (
    GATE_G0,
    GATE_G1,
    RBGateSurrogateOut,
    SingleIntervConfig,
    compute_rb_gate_surrogate,
    jax,
    jnp,
    math,
    np,
    v8_si,
)


def test_rb_gate_surrogate_thm87_fd_and_tr_clamp() -> None:
    """Verify Thm 87 Reverse-KL FD derivative, v8 parity, exact grads, TR clamp, and double-where."""
    # Row 0: multi-element gate (|G_0|=3, |G_1|=2, plus 1 outside action) -> nonzero K_1 - K_0.
    # Row 1: singleton gate (|G_0|=1, |G_1|=1, plus 1 outside action) -> exact K_0 = K_1 = 0.
    # Row 2: ineligible row (all GATE_OUT) with -inf logits -> exact 0 loss & 0 finite grad.
    # Row 3: inactive row (active_mask=False) with valid gate -> exact 0 loss & 0 finite grad.
    B, K = 4, 32
    rng = np.random.default_rng(99)
    old_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    ema_lp = np.full((B, K), -1.0e30, dtype=np.float32)
    g01 = np.zeros((B, K), dtype=np.uint8)

    # Row 0: G_0 = {0, 1, 2}, G_1 = {3, 4}, out = {5}
    p0_r0 = np.array([0.12, 0.08, 0.10, 0.25, 0.15, 0.30], dtype=np.float64)
    pr_r0 = np.array([0.05, 0.20, 0.15, 0.10, 0.20, 0.30], dtype=np.float64)
    old_lp[0, :6] = np.log(p0_r0)
    ema_lp[0, :6] = np.log(pr_r0)
    g01[0, 0:3] = GATE_G0
    g01[0, 3:5] = GATE_G1

    # Row 1: singleton G_0 = {0}, G_1 = {1}, out = {2}
    p0_r1 = np.array([0.35, 0.25, 0.40], dtype=np.float64)
    pr_r1 = np.array([0.15, 0.45, 0.40], dtype=np.float64)
    old_lp[1, :3] = np.log(p0_r1)
    ema_lp[1, :3] = np.log(pr_r1)
    g01[1, 0] = GATE_G0
    g01[1, 1] = GATE_G1

    # Row 2: ineligible, populate -inf to stress double-where grad protection!
    old_lp[2, :] = -np.inf
    ema_lp[2, :] = -np.inf

    # Row 3: valid gate but masked inactive.
    old_lp[3, :3] = np.log(p0_r1)
    ema_lp[3, :3] = np.log(pr_r1)
    g01[3, 0] = GATE_G0
    g01[3, 1] = GATE_G1

    # Theorem 87 exact FD check on Row 0 and Row 1: d/dz D_KL(pi_z || pi_ref) == H * K_gate!
    def _kl_at_z(
        p0_vec: np.ndarray, pr_vec: np.ndarray, idx0: list[int], idx1: list[int], z: float
    ) -> float:
        m0, m1 = float(np.sum(p0_vec[idx0])), float(np.sum(p0_vec[idx1]))
        m = m0 + m1
        q0, q1 = p0_vec[idx0] / m0, p0_vec[idx1] / m1
        pz = 1.0 / (1.0 + math.exp(-z))
        pi_z = p0_vec.copy()
        pi_z[idx0] = m * (1.0 - pz) * q0
        pi_z[idx1] = m * pz * q1
        return float(np.sum(pi_z * np.log(pi_z / pr_vec)))

    cfg = SingleIntervConfig(rb_kappa=0.8, rb_c_scale=0.25, rb_delta_z_max=0.25)
    psi_rb = jnp.array([0.35, 0.22, 0.50, 0.40], dtype=jnp.float32)
    d_term = jnp.array([1.2, -0.8, 2.0, 1.5], dtype=jnp.float32)
    d_prod = jnp.array([0.5, -0.3, 1.0, 0.7], dtype=jnp.float32)
    active = jnp.array([True, True, True, False], dtype=jnp.bool_)
    beta_kl = 0.04
    inv_scale = 1.25

    logits_0 = jnp.asarray(old_lp.copy())
    # Put -inf on unused slots in row 0, 1, 2 to verify zero-NaN gradients!
    logits_0 = logits_0.at[0, 6:].set(-jnp.inf).at[1, 3:].set(-jnp.inf).at[2, :].set(-jnp.inf)

    out = compute_rb_gate_surrogate(
        logits_0,
        jnp.asarray(old_lp),
        jnp.asarray(ema_lp),
        jnp.asarray(g01),
        psi_rb,
        d_term,
        d_prod,
        beta_kl,
        cfg,
        inv_adv_scale=inv_scale,
        active_mask=active,
    )

    # Check Theorem 87 FD derivative and hydra3_v8 parity on Row 0 and Row 1.
    eps_fd = 1.0e-5
    for row_i, p0_v, pr_v, i0, i1 in (
        (0, p0_r0, pr_r0, [0, 1, 2], [3, 4]),
        (1, p0_r1, pr_r1, [0], [1]),
    ):
        z0 = math.log(float(np.sum(p0_v[i1])) / float(np.sum(p0_v[i0])))
        zr = math.log(float(np.sum(pr_v[i1])) / float(np.sum(pr_v[i0])))
        fd_dkl = (
            _kl_at_z(p0_v, pr_v, i0, i1, z0 + eps_fd) - _kl_at_z(p0_v, pr_v, i0, i1, z0 - eps_fd)
        ) / (2.0 * eps_fd)
        hk = float(out.h_gate[row_i]) * float(out.k_gate[row_i])
        assert abs(fd_dkl - hk) < 1.0e-4, (row_i, fd_dkl, hk)

        v8_kg = float(
            v8_si.compute_rnad_gate_kl_term(z0, zr, p0_v[i0], p0_v[i1], pr_v[i0], pr_v[i1])
        )
        assert abs(float(out.k_gate[row_i]) - v8_kg) < 1.0e-5
        if row_i == 1:
            assert abs(float(out.k_gate[1]) - (z0 - zr)) < 1.0e-6  # singleton K_0 = K_1 = 0!

        m_val = float(np.sum(p0_v[i0]) + np.sum(p0_v[i1]))
        p_val = float(np.sum(p0_v[i1])) / m_val
        v8_coeff = float(
            v8_si.compute_gate_gradient_replacement(
                float(psi_rb[row_i]),
                m_val,
                p_val,
                float(d_term[row_i]) * inv_scale,
                float(d_prod[row_i]) * inv_scale,
                v8_kg,
                beta_kl,
                kappa=cfg.rb_kappa,
                c_scale=cfg.rb_c_scale,
            )
        )
        assert abs(float(out.rb_coeff[row_i]) - v8_coeff) < 1.0e-5

    # Check exact gradient at dz = 0 (epoch 0) and double-where zero-grad on rows 2, 3 and outside slots.
    @jax.jit
    def _eval_and_grad(lg: jax.Array) -> tuple[RBGateSurrogateOut, jax.Array]:
        def _loss_sum(x: jax.Array) -> jax.Array:
            return jnp.sum(
                compute_rb_gate_surrogate(
                    x,
                    jnp.asarray(old_lp),
                    jnp.asarray(ema_lp),
                    jnp.asarray(g01),
                    psi_rb,
                    d_term,
                    d_prod,
                    beta_kl,
                    cfg,
                    inv_adv_scale=inv_scale,
                    active_mask=active,
                ).loss_per_row
            )

        res_o = compute_rb_gate_surrogate(
            lg,
            jnp.asarray(old_lp),
            jnp.asarray(ema_lp),
            jnp.asarray(g01),
            psi_rb,
            d_term,
            d_prod,
            beta_kl,
            cfg,
            inv_adv_scale=inv_scale,
            active_mask=active,
        )
        return res_o, jax.grad(_loss_sum)(lg)

    _, g_logits = _eval_and_grad(logits_0)
    assert bool(jnp.all(jnp.isfinite(g_logits)))
    g_np = np.asarray(g_logits)
    # Rows 2 (ineligible) and 3 (inactive) have exact zero grad & zero loss.
    assert float(out.loss_per_row[2]) == 0.0 and float(out.loss_per_row[3]) == 0.0
    np.testing.assert_array_equal(g_np[2], 0.0)
    np.testing.assert_array_equal(g_np[3], 0.0)
    # Row 0: d(loss)/d(logits) = -rb_coeff * q_1 on G_1, +rb_coeff * q_0 on G_0, 0 outside!
    c0 = float(out.rb_coeff[0])
    q0_r0 = p0_r0[0:3] / np.sum(p0_r0[0:3])
    q1_r0 = p0_r0[3:5] / np.sum(p0_r0[3:5])
    np.testing.assert_allclose(g_np[0, 0:3], c0 * q0_r0, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_allclose(g_np[0, 3:5], -c0 * q1_r0, rtol=1.0e-5, atol=1.0e-6)
    np.testing.assert_array_equal(g_np[0, 5:], 0.0)

    # Trust-region clamp test across all 4 sign x overshoot combinations!
    # Row 0 has rb_coeff > 0 (since d_term=1.2 > 0); Row 1 has rb_coeff < 0 (d_term=-0.8 < 0).
    assert float(out.rb_coeff[0]) > 0.0 and float(out.rb_coeff[1]) < 0.0

    # Push BOTH rows beyond TR in their IMPROVING directions: row 0 dz=+0.40, row 1 dz=-0.40 -> clipped!
    lg_over = logits_0.at[0, 3:5].add(0.40).at[1, 1].add(-0.40)
    out_over, g_over_j = _eval_and_grad(lg_over)
    g_over = np.asarray(g_over_j)
    assert bool(out_over.tr_clipped[0]) and bool(out_over.tr_clipped[1])
    np.testing.assert_array_equal(g_over[0], 0.0)
    np.testing.assert_array_equal(g_over[1], 0.0)

    # Push BOTH rows beyond TR in the WORSE (pull-back) direction: row 0 dz=-0.40, row 1 dz=+0.40 -> ACTIVE!
    lg_back = logits_0.at[0, 3:5].add(-0.40).at[1, 1].add(+0.40)
    out_back, g_back_j = _eval_and_grad(lg_back)
    g_back = np.asarray(g_back_j)
    assert (not bool(out_back.tr_clipped[0])) and (not bool(out_back.tr_clipped[1]))
    assert float(np.sum(np.abs(g_back[0, 3:5]))) > 0.0
    assert float(np.abs(g_back[1, 1])) > 0.0
    # Silence unused rng warning while also checking random logits & 2D [T, B, 32] batch shape.
    lg_rand = jnp.asarray(rng.normal(0.0, 0.1, (B, K)).astype(np.float32))
    assert bool(jnp.all(jnp.isfinite(_eval_and_grad(lg_rand)[1])))
    out_2d = compute_rb_gate_surrogate(
        logits_0[None, :, :],
        jnp.asarray(old_lp)[None, :, :],
        jnp.asarray(ema_lp)[None, :, :],
        jnp.asarray(g01)[None, :, :],
        psi_rb[None, :],
        d_term[None, :],
        d_prod[None, :],
        beta_kl,
        cfg,
        inv_adv_scale=inv_scale,
        active_mask=active[None, :],
    )
    np.testing.assert_allclose(
        np.asarray(out_2d.loss_per_row[0]), np.asarray(out.loss_per_row), atol=1.0e-6
    )
