from __future__ import annotations

from ._h3_si_common import (
    _SINGLE_INTERV_DIR,
    GATE_G0,
    GATE_G1,
    GATE_OUT,
    RBGateSurrogateOut,
    SingleIntervConfig,
    TableExplorationState,
    _masked_lse_diff,
    compute_rb_gate_surrogate,
    compute_segment_weights_and_rb_psi,
    detect_semantic_gates_dense_bk,
    init_table_exploration_state,
    jax,
    jnp,
    math,
    np,
    re,
    sample_single_intervention_dense_bk,
)
from ._single_interv_tpu_guards_state_and_gate_detector import _make_empty_batch, _set_cand


def test_p0_nan_inf_sentinel_and_ftz_safety() -> None:
    """Adversarial regression suite for P0-1..P0-4 and P2-1..P2-3 (Wave-51A-Audit)."""
    # P0-1: Zero subnormal 1e-38 literals remain in single_interv package.
    src_text = "\n".join(p.read_text("utf-8") for p in sorted(_SINGLE_INTERV_DIR.glob("*.py")))
    assert "e-38" not in src_text.lower(), "Found subnormal 1e-38 literal in single_interv.py"

    # P0-2a: Direct _masked_lse_diff probes with -1e35, -inf, +inf, NaN slots.
    lse_vg = jax.jit(jax.value_and_grad(lambda x, m: jnp.sum(_masked_lse_diff(x, m)), argnums=0))
    lse_cases: list[tuple[str, list[float], list[bool], float, list[float]]] = [
        (
            "minus1e35_and_neginf_masked",
            [-1.0e35, -math.inf, 10.0, math.nan],
            [True, True, False, False],
            -1.0e35,
            [1.0, 0.0, 0.0, 0.0],
        ),
        (
            "pair_minus1e35_and_neginf",
            [-1.0e35, -1.0e35, -math.inf, math.inf],
            [True, True, True, False],
            -1.0e35,
            [0.5, 0.5, 0.0, 0.0],
        ),
        (
            "all_nonfinite_masked",
            [-math.inf, -math.inf, math.nan, math.inf],
            [True, True, True, True],
            0.0,
            [0.0, 0.0, 0.0, 0.0],
        ),
        (
            "finite_with_minus1e35_and_nan",
            [-1.0, -1.0e35, -math.inf, math.nan],
            [True, True, True, True],
            -1.0,
            [1.0, 0.0, 0.0, 0.0],
        ),
    ]
    for label, vals, mask_b, exp_val, exp_grad in lse_cases:
        val_j, grad_j = lse_vg(
            jnp.asarray([vals], dtype=jnp.float32), jnp.asarray([mask_b], dtype=jnp.bool_)
        )
        assert bool(jnp.isfinite(val_j)), f"{label}: non-finite value {val_j}"
        assert bool(jnp.all(jnp.isfinite(grad_j))), f"{label}: non-finite grad {grad_j}"
        np.testing.assert_allclose(float(val_j), exp_val, rtol=1.0e-5, atol=1.0e-6)
        np.testing.assert_allclose(np.asarray(grad_j)[0], exp_grad, rtol=1.0e-5, atol=1.0e-6)

    # Shared 2-row surrogate template: row 0 = clean parity anchor, row 1 = poisoned probe.
    B, K = 2, 32
    p0_clean = np.array([0.12, 0.08, 0.10, 0.25, 0.15, 0.30], dtype=np.float64)
    pr_clean = np.array([0.05, 0.20, 0.15, 0.10, 0.20, 0.30], dtype=np.float64)
    clean_old = np.full((B, K), -1.0e30, dtype=np.float32)
    clean_ema = np.full((B, K), -1.0e30, dtype=np.float32)
    clean_lg = np.full((B, K), -1.0e30, dtype=np.float32)
    clean_g01 = np.zeros((B, K), dtype=np.uint8)
    for r in range(B):
        clean_old[r, :6] = np.log(p0_clean)
        clean_ema[r, :6] = np.log(pr_clean)
        clean_lg[r, :6] = np.log(p0_clean) + np.array([0.02, -0.01, 0.03, 0.05, -0.02, 0.0])
        clean_g01[r, 0:3] = GATE_G0
        clean_g01[r, 3:5] = GATE_G1

    d_term = jnp.array([1.2, 0.9], dtype=jnp.float32)
    d_prod = jnp.array([0.5, 0.4], dtype=jnp.float32)

    def _make_surrogate_vg(kappa: float):
        cfg_k = SingleIntervConfig(rb_kappa=kappa, rb_c_scale=0.25, rb_delta_z_max=0.25)

        @jax.jit
        def _run(
            lg: jax.Array,
            olp: jax.Array,
            elp: jax.Array,
            g01: jax.Array,
            psi: jax.Array,
            beta: jax.Array,
            act: jax.Array,
        ) -> tuple[RBGateSurrogateOut, jax.Array]:
            def _loss(x: jax.Array) -> jax.Array:
                return compute_rb_gate_surrogate(
                    x, olp, elp, g01, psi, d_term, d_prod, beta, cfg_k, active_mask=act
                ).loss_mean

            out = compute_rb_gate_surrogate(
                lg, olp, elp, g01, psi, d_term, d_prod, beta, cfg_k, active_mask=act
            )
            return out, jax.grad(_loss)(lg)

        return _run

    runners = {1.0: _make_surrogate_vg(1.0), 0.0: _make_surrogate_vg(0.0)}
    act_both = jnp.array([True, True], dtype=jnp.bool_)
    act_r0_only = jnp.array([True, False], dtype=jnp.bool_)

    def _clean_ref(
        kappa: float, beta_v: float, psi_v: float, act: jax.Array
    ) -> tuple[RBGateSurrogateOut, jax.Array]:
        return runners[kappa](
            jnp.asarray(clean_lg),
            jnp.asarray(clean_old),
            jnp.asarray(clean_ema),
            jnp.asarray(clean_g01),
            jnp.full((B,), psi_v, dtype=jnp.float32),
            jnp.float32(beta_v),
            act,
        )

    # P0-2b: logits_bk = NaN / +inf / -inf on active_mask=False, half-gate, active G_1 (full & sub).
    for kappa in (1.0, 0.0):
        ref_both, ref_g_both = _clean_ref(kappa, 0.05, 0.5, act_both)
        ref_r0, ref_g_r0 = _clean_ref(kappa, 0.05, 0.5, act_r0_only)
        psi_half = jnp.full((B,), 0.5, dtype=jnp.float32)
        beta_05 = jnp.float32(0.05)

        for bad_val in (np.nan, np.inf, -np.inf):
            # (1) active_mask=False with non-finite logits on row 1.
            lg_inact = clean_lg.copy()
            lg_inact[1, :] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_inact),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_r0_only,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(out.loss_per_row[1]) == 0.0
            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_r0.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_r0)[0])

            # (2) Half-gate (only G_0 present, G_1 absent) with non-finite logits.
            lg_half = clean_lg.copy()
            lg_half[1, :5] = bad_val
            g01_half = clean_g01.copy()
            g01_half[1, 3:5] = GATE_OUT
            out, g = runners[kappa](
                jnp.asarray(lg_half),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(g01_half),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(out.loss_per_row[1]) == 0.0
            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

            # (3) Active full G_1 = non-finite (including rb_kappa=0.0 -> zero 0.0 * inf NaN!).
            lg_g1_all = clean_lg.copy()
            lg_g1_all[1, 3:5] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_g1_all),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(out.loss_per_row[1]) == 0.0
            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

            # (4) Active 1 sub-action of multi-slot G_1 = non-finite.
            lg_g1_sub = clean_lg.copy()
            lg_g1_sub[1, 4] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_g1_sub),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            assert float(g[1, 4]) == 0.0
            assert float(jnp.max(jnp.abs(g[1]))) < 1.0
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
            )
            np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

            # (5) Active row with non-finite logits on G_OUT slots -> exact clean parity!
            lg_gout = clean_lg.copy()
            lg_gout[1, 5:] = bad_val
            out, g = runners[kappa](
                jnp.asarray(lg_gout),
                jnp.asarray(clean_old),
                jnp.asarray(clean_ema),
                jnp.asarray(clean_g01),
                psi_half,
                beta_05,
                act_both,
            )
            assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
            np.testing.assert_array_equal(np.asarray(g)[1, 5:], 0.0)
            np.testing.assert_array_equal(
                np.asarray(out.loss_per_row), np.asarray(ref_both.loss_per_row)
            )
            np.testing.assert_array_equal(np.asarray(g), np.asarray(ref_g_both))

        # (6) Extreme finite logits causing z_th = (+3e38) - (-3e38) = +inf -> zero 0.0 * inf NaN.
        lg_ovf = clean_lg.copy()
        lg_ovf[1, 0:3] = -3.0e38
        lg_ovf[1, 3:5] = 3.0e38
        out, g = runners[kappa](
            jnp.asarray(lg_ovf),
            jnp.asarray(clean_old),
            jnp.asarray(clean_ema),
            jnp.asarray(clean_g01),
            psi_half,
            beta_05,
            act_both,
        )
        assert bool(jnp.isfinite(out.loss_mean)) and bool(jnp.all(jnp.isfinite(g)))
        assert float(out.loss_per_row[1]) == 0.0
        np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
        np.testing.assert_array_equal(
            np.asarray(out.loss_per_row)[0], np.asarray(ref_both.loss_per_row)[0]
        )
        np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g_both)[0])

    # P0-3 & P0-4a: ema_logp_bk = -inf and -1.0e30 on entire G_1 & 1 sub-action of G_1 (and G_0),
    # across full grid kl_ema_beta in {0.05, 0.0}, rb_kappa in {1.0, 0.0}, psi_rb in {0.5, 0.0}.
    for beta_v in (0.05, 0.0):
        for kappa in (1.0, 0.0):
            for psi_v in (0.5, 0.0):
                ref_out, ref_g = _clean_ref(kappa, beta_v, psi_v, act_both)
                psi_arr = jnp.full((B,), psi_v, dtype=jnp.float32)
                for bad_val in (-np.inf, -1.0e30):
                    for cols in (slice(3, 5), slice(4, 5), slice(0, 3), slice(2, 3)):
                        ema_bad = clean_ema.copy()
                        ema_bad[1, cols] = bad_val
                        out, g = runners[kappa](
                            jnp.asarray(clean_lg),
                            jnp.asarray(clean_old),
                            jnp.asarray(ema_bad),
                            jnp.asarray(clean_g01),
                            psi_arr,
                            jnp.float32(beta_v),
                            act_both,
                        )
                        assert bool(jnp.isfinite(out.loss_mean))
                        assert bool(jnp.all(jnp.isfinite(out.loss_per_row)))
                        assert bool(jnp.all(jnp.isfinite(g)))
                        assert float(out.k_gate[1]) == 0.0
                        assert float(jnp.max(jnp.abs(g[1]))) < 1.0
                        if kappa == 0.0 or psi_v == 0.0:
                            assert float(out.loss_per_row[1]) == 0.0
                            np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
                        np.testing.assert_array_equal(
                            np.asarray(out.loss_per_row)[0], np.asarray(ref_out.loss_per_row)[0]
                        )
                        np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g)[0])

    # P0-3 & P0-4b: old_logp_bk = -inf and -1.0e30 on entire G_1 (and G_0) -> finite & zero grad.
    for beta_v in (0.05, 0.0):
        for kappa in (1.0, 0.0):
            ref_out, ref_g = _clean_ref(kappa, beta_v, 0.5, act_both)
            for bad_val in (-np.inf, -1.0e30):
                for cols in (slice(3, 5), slice(0, 3)):
                    old_bad = clean_old.copy()
                    old_bad[1, cols] = bad_val
                    out, g = runners[kappa](
                        jnp.asarray(clean_lg),
                        jnp.asarray(old_bad),
                        jnp.asarray(clean_ema),
                        jnp.asarray(clean_g01),
                        jnp.full((B,), 0.5, dtype=jnp.float32),
                        jnp.float32(beta_v),
                        act_both,
                    )
                    assert bool(jnp.isfinite(out.loss_mean))
                    assert bool(jnp.all(jnp.isfinite(out.loss_per_row)))
                    assert bool(jnp.all(jnp.isfinite(g)))
                    assert float(out.loss_per_row[1]) == 0.0
                    assert float(out.rb_coeff[1]) == 0.0
                    assert float(out.k_gate[1]) == 0.0
                    np.testing.assert_array_equal(np.asarray(g)[1], 0.0)
                    np.testing.assert_array_equal(
                        np.asarray(out.loss_per_row)[0], np.asarray(ref_out.loss_per_row)[0]
                    )
                    np.testing.assert_array_equal(np.asarray(g)[0], np.asarray(ref_g)[0])

    # P2-1: FTZ consistency when log_alpha < -90 and log_l_t = +95 (or high log_l_t in_gate).
    sample_jit = jax.jit(sample_single_intervention_dense_bk, static_argnames=("cfg",))
    cfg_ftz = SingleIntervConfig(min_gate_mass=0.0, min_arm_prob=0.0)
    b_ftz = 128
    _, leg_f, desc_f, tok_f = _make_empty_batch(b_ftz)
    for b in range(b_ftz):
        _set_cand(desc_f, leg_f, np.zeros((b_ftz, 32), np.float32), b, 0, kind=1, face=5, prob=1.0)
        _set_cand(
            desc_f, leg_f, np.zeros((b_ftz, 32), np.float32), b, 1, kind=3, face=5, decl_riichi=1
        )
        _set_cand(desc_f, leg_f, np.zeros((b_ftz, 32), np.float32), b, 2, kind=1, face=10)
        tok_f[b, 5, 112] = 1.0
    # k=300 on Cat 0 (eps=0.08, h=0.25): log_alpha = log(0.02) + 300*log(0.75) = -90.22 < -90.
    a_sat = float(cfg_ftz.eps_cats[0])
    st_ftz = TableExplorationState(
        a_cum=jnp.full((b_ftz,), a_sat, dtype=jnp.float32),
        log_b_cum=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        a_start=jnp.full((b_ftz,), a_sat, dtype=jnp.float32),
        log_b_seg=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        cat_k=jnp.broadcast_to(jnp.array([[300, 0, 0, 0]], dtype=jnp.int32), (b_ftz, 4)),
        intervened=jnp.zeros((b_ftz,), dtype=jnp.bool_),
        seg_spent_at_start=jnp.zeros((b_ftz,), dtype=jnp.bool_),
    )
    # Probe A: G_0=0.0, G_1=-95.7 (log_l_t(G_1)=+95.0), G_OUT=-inf (100% in_gate!).
    lp_ftz_a = np.full((b_ftz, 32), -1.0e30, dtype=np.float32)
    lp_ftz_a[:, 0] = 0.0
    lp_ftz_a[:, 1] = -95.7
    # Probe B: G_OUT=0.0, G_0=-3.8, G_1=-3.8 -> multiple lanes sample in_gate with log_l_t~+3.1
    # so log_alpha + log_l_t ~ -87.1 > -87.3 (normal FP32 > 0 without P2-1!).
    lp_ftz_b = np.full((b_ftz, 32), -1.0e30, dtype=np.float32)
    lp_ftz_b[:, 0] = -3.8
    lp_ftz_b[:, 1] = -3.8
    lp_ftz_b[:, 2] = 0.0
    for lp_ftz, req_in_gate in ((lp_ftz_a, True), (lp_ftz_b, True)):
        res_f = sample_jit(
            jax.random.PRNGKey(2027),
            jnp.asarray(lp_ftz),
            jnp.asarray(leg_f),
            jnp.asarray(desc_f),
            jnp.asarray(tok_f, dtype=jnp.bfloat16),
            st_ftz,
            cfg_ftz,
        )
        assert bool(jnp.all(res_f.elig_mask))
        if req_in_gate:
            assert int(jnp.sum((res_f.chosen_local == 0) | (res_f.chosen_local == 1))) > 0
        assert bool(jnp.all(res_f.alpha_t == 0.0))
        assert bool(jnp.all(res_f.h_actual == 0.0))
        assert bool(jnp.all(~res_f.trigger_now))
        assert bool(jnp.all(jnp.isneginf(res_f.next_state.log_b_cum)))
        assert bool(jnp.all(jnp.isneginf(res_f.next_state.log_b_seg)))
        assert bool(jnp.all(jnp.isneginf(res_f.log_alpha_seg_l)))
        w_f, psi_f = compute_segment_weights_and_rb_psi(
            res_f.log_d_after[None, :],
            res_f.log_alpha_seg_l[None, :],
            jnp.ones((1, b_ftz), dtype=jnp.bool_),
            jnp.zeros((b_ftz,), dtype=jnp.bool_),
        )
        np.testing.assert_allclose(np.asarray(w_f), 1.0, atol=1.0e-6)
        np.testing.assert_array_equal(np.asarray(psi_f), 0.0)

    # P2-2: 32-bit u_trig has P(u == 0) == 0 -> tiny h_actual < 2^-33 never phantom-triggers.
    st_tiny = TableExplorationState(
        a_cum=jnp.full((b_ftz,), a_sat, dtype=jnp.float32),
        log_b_cum=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        a_start=jnp.zeros((b_ftz,), dtype=jnp.float32),
        log_b_seg=jnp.full((b_ftz,), -jnp.inf, dtype=jnp.float32),
        cat_k=jnp.broadcast_to(jnp.array([[72, 0, 0, 0]], dtype=jnp.int32), (b_ftz, 4)),
        intervened=jnp.zeros((b_ftz,), dtype=jnp.bool_),
        seg_spent_at_start=jnp.zeros((b_ftz,), dtype=jnp.bool_),
    )
    res_tiny = sample_jit(
        jax.random.PRNGKey(909),
        jnp.asarray(lp_ftz_a),
        jnp.asarray(leg_f),
        jnp.asarray(desc_f),
        jnp.asarray(tok_f, dtype=jnp.bfloat16),
        st_tiny,
        cfg_ftz,
    )
    assert bool(jnp.all(res_tiny.h_actual > 0.0)) and bool(jnp.all(res_tiny.h_actual < 2.0**-33))
    assert bool(jnp.all(~res_tiny.trigger_now))

    # P2-3: Gumbel-max gated on (g0 | g1) & lp_ok never picks sentinel/-inf legal sub-actions in G_1.
    _, leg_p, desc_p, tok_p = _make_empty_batch(b_ftz)
    lp_p = np.full((b_ftz, 32), -1.0e30, dtype=np.float32)
    for b in range(b_ftz):
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 0, kind=0, face=-1)
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 1, kind=4, face=5)
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 2, kind=5, face=5)
        _set_cand(desc_p, leg_p, np.zeros((b_ftz, 32), np.float32), b, 3, kind=6, face=5)
    lp_p[:, 0] = -0.6931472
    lp_p[:, 1] = -0.6931472
    lp_p[:, 2] = -1.0e30
    lp_p[:, 3] = -np.inf
    cfg_p23 = SingleIntervConfig(
        eps_cats=(0.02, 0.90, 0.02, 0.02),
        hazards=(0.5, 1.0, 0.5, 0.5),
        min_gate_mass=0.0,
        min_arm_prob=0.0,
    )
    res_p23 = sample_jit(
        jax.random.PRNGKey(555),
        jnp.asarray(lp_p),
        jnp.asarray(leg_p),
        jnp.asarray(desc_p),
        jnp.asarray(tok_p, dtype=jnp.bfloat16),
        init_table_exploration_state(b_ftz),
        cfg_p23,
    )
    assert int(jnp.sum(res_p23.trigger_now)) > 80
    ch_np = np.asarray(res_p23.chosen_local)
    assert bool(np.all((ch_np == 0) | (ch_np == 1))), f"Selected invalid lp_ok=False slot: {ch_np}"
    assert bool(jnp.all(jnp.isfinite(res_p23.chosen_pi0_logp)))
    assert bool(jnp.all(jnp.isfinite(res_p23.chosen_beh_logp)))
    assert bool(jnp.all(jnp.isfinite(res_p23.log_d_after)))
    assert bool(jnp.all(jnp.isfinite(res_p23.next_state.log_b_cum)))


def test_zero_dot_mxu_ops_in_lowered_hlo() -> None:
    """Prove 0 dot/MXU ops across ALL lowered StableHLO & XLA HLO computations."""
    B, T = 16, 8
    cfg = SingleIntervConfig(rb_kappa=0.5)
    pi0 = jnp.full((B, 32), 1.0 / 32.0, dtype=jnp.float32)
    old_lp = jnp.log(pi0)
    legal = jnp.ones((B, 32), dtype=jnp.bool_)
    desc = jnp.zeros((B, 32, 16), dtype=jnp.int8)
    tok = jnp.zeros((B, 39, 128), dtype=jnp.bfloat16)
    st = init_table_exploration_state(B)
    key = jax.random.PRNGKey(0)

    log_d = jnp.zeros((T, B), dtype=jnp.float32)
    log_al = jnp.full((T, B), -jnp.inf, dtype=jnp.float32)
    done = jnp.zeros((T, B), dtype=jnp.bool_)
    spent = jnp.zeros((B,), dtype=jnp.bool_)

    g01 = jnp.zeros((B, 32), dtype=jnp.uint8).at[:, 0].set(GATE_G0).at[:, 1].set(GATE_G1)
    psi = jnp.full((B,), 0.1, dtype=jnp.float32)
    d_term = jnp.ones((B,), dtype=jnp.float32)
    d_prod = jnp.ones((B,), dtype=jnp.float32)

    dot_re = re.compile(r"(?:stablehlo\.dot|dot_general|\bdot\()")

    computations = [
        (
            "detect_semantic_gates_dense_bk",
            jax.jit(lambda p, leg, d, tk: detect_semantic_gates_dense_bk(p, leg, d, tk, cfg)).lower(
                pi0, legal, desc, tok
            ),
        ),
        (
            "sample_single_intervention_dense_bk",
            jax.jit(
                lambda k, lp, leg, d, tk, s: sample_single_intervention_dense_bk(
                    k, lp, leg, d, tk, s, cfg
                )
            ).lower(key, old_lp, legal, desc, tok, st),
        ),
        (
            "compute_segment_weights_and_rb_psi",
            jax.jit(compute_segment_weights_and_rb_psi).lower(log_d, log_al, done, spent),
        ),
        (
            "compute_rb_gate_surrogate_value_and_grad",
            jax.jit(
                jax.value_and_grad(
                    lambda lg, olp, elp, g, ps, dt, dp: (
                        compute_rb_gate_surrogate(lg, olp, elp, g, ps, dt, dp, 0.05, cfg).loss_mean
                    )
                )
            ).lower(old_lp, old_lp, old_lp, g01, psi, d_term, d_prod),
        ),
    ]
    for name, lowered in computations:
        for dialect in ("stablehlo", "hlo"):
            ir_text = lowered.as_text(dialect)
            hits = dot_re.findall(ir_text)
            assert not hits, f"Found forbidden dot/MXU op(s) {hits} in {name} ({dialect})"
