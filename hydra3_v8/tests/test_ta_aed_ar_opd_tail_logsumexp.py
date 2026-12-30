from __future__ import annotations

try:
    from _ta_aed_ar_opd_common import (
        TaAedArOpdConfig,
        jax,
        jnp,
        np,
        pytest,
        ta_aed_ar_opd_trajectory_loss,
        tail_aware_rkl_step,
    )
except ModuleNotFoundError:
    from hydra3_v8.tests._ta_aed_ar_opd_common import (
        TaAedArOpdConfig,
        jax,
        jnp,
        np,
        pytest,
        ta_aed_ar_opd_trajectory_loss,
        tail_aware_rkl_step,
    )


def test_p1_2_exact_tail_logsumexp_lean153_nonneg_zero_grad_and_fd() -> None:
    """Wave-99A P1-2: exact tail logsumexp preserves L_TA >= 0, grad == 0 at p == q, FD & AED."""
    lm3 = jnp.ones((3,), dtype=jnp.bool_)
    sm3 = jnp.array([True, False, False], dtype=jnp.bool_)

    # Counterexample (a1): p_tail = 9e-5 < 1e-4, q_tail = 1e-5 < 1e-4 -> L_TA >= 0 (Lean #153).
    p_ce = np.array([0.99991, 4.5e-5, 4.5e-5], dtype=np.float64)
    q_ce = np.array([0.99999, 5.0e-6, 5.0e-6], dtype=np.float64)
    expected_rkl = float(
        p_ce[0] * np.log(p_ce[0] / q_ce[0])
        + (p_ce[1] + p_ce[2]) * np.log((p_ce[1] + p_ce[2]) / (q_ce[1] + q_ce[2]))
    )
    assert expected_rkl > 1.0e-4

    rkl_fp32, aux_fp32 = tail_aware_rkl_step(
        jnp.log(jnp.asarray(p_ce, dtype=jnp.float32)),
        jnp.log(jnp.asarray(q_ce, dtype=jnp.float32)),
        lm3,
        sm3,
        use_aed=False,
        use_tail_bin=True,
        tail_prob_floor=1.0e-4,
    )
    assert float(rkl_fp32) >= 0.0
    assert float(rkl_fp32) == pytest.approx(expected_rkl, rel=5.0e-3, abs=1.0e-6)
    assert float(aux_fp32["q_tail"]) == pytest.approx(1.0e-5, rel=1.0e-3)

    # Counterexample (a2): p == q at p_tail = 5e-5 < 1e-4 -> loss == 0 and grad == 0 (FP32 & FP64).
    p_eq32 = jnp.array([0.99995, 2.5e-5, 2.5e-5], dtype=jnp.float32)
    z_eq32 = jnp.log(p_eq32)
    val32, grad32 = jax.value_and_grad(
        lambda z: tail_aware_rkl_step(
            z, z_eq32, lm3, sm3, use_aed=False, use_tail_bin=True, tail_prob_floor=1.0e-4
        )[0]
    )(z_eq32)
    assert float(val32) == pytest.approx(0.0, abs=1.0e-7)
    assert float(np.max(np.abs(np.asarray(grad32)))) < 1.0e-6

    with jax.enable_x64():
        p_ce64 = jnp.asarray(p_ce, dtype=jnp.float64)
        q_ce64 = jnp.asarray(q_ce, dtype=jnp.float64)
        rkl_fp64, _ = tail_aware_rkl_step(
            jnp.log(p_ce64),
            jnp.log(q_ce64),
            lm3,
            sm3,
            use_aed=False,
            use_tail_bin=True,
            tail_prob_floor=1.0e-4,
        )
        assert float(rkl_fp64) >= 0.0
        assert float(rkl_fp64) == pytest.approx(expected_rkl, rel=1.0e-12, abs=1.0e-15)

        p_eq64 = jnp.array([0.99995, 2.5e-5, 2.5e-5], dtype=jnp.float64)
        z_eq64 = jnp.log(p_eq64)
        val64, grad64 = jax.value_and_grad(
            lambda z: tail_aware_rkl_step(
                z, z_eq64, lm3, sm3, use_aed=False, use_tail_bin=True, tail_prob_floor=1.0e-4
            )[0]
        )(z_eq64)
        assert float(val64) == pytest.approx(0.0, abs=1.0e-15)
        assert float(np.max(np.abs(np.asarray(grad64)))) < 1.0e-12

        # Exact finite-difference gradient match at p_tail = 5e-5, q_tail = 5e-4 (< 1e-5 rel err).
        p_fd = jnp.array([0.99995, 2.5e-5, 2.5e-5], dtype=jnp.float64)
        q_fd = jnp.array([0.9995, 2.5e-4, 2.5e-4], dtype=jnp.float64)
        z_fd = jnp.log(p_fd)
        log_q_fd = jnp.log(q_fd)
        for use_aed in (False, True):
            loss_fn = lambda z, _aed=use_aed: tail_aware_rkl_step(
                z, log_q_fd, lm3, sm3, use_aed=_aed, use_tail_bin=True, tail_prob_floor=1.0e-4
            )[0]
            grad_ad = np.asarray(jax.grad(loss_fn)(z_fd))
            eps = 1.0e-6
            grad_num = np.zeros(3, dtype=np.float64)
            for i in range(3):
                e = jnp.zeros(3, dtype=jnp.float64).at[i].set(eps)
                grad_num[i] = (float(loss_fn(z_fd + e)) - float(loss_fn(z_fd - e))) / (2.0 * eps)
            rel_err = np.linalg.norm(grad_ad - grad_num) / np.linalg.norm(grad_num)
            assert rel_err < 1.0e-5

        # Lean #154 AED equivalence down to p_tail = 1e-6, q_tail = 2e-6 (both moderate and high lam).
        for p_tiny, q_tiny, lm_t, sm_t in (
            (
                np.array([0.5, 0.5 - 1.0e-6, 6.0e-7, 4.0e-7], dtype=np.float64),
                np.array([0.5, 0.5 - 2.0e-6, 1.0e-6, 1.0e-6], dtype=np.float64),
                jnp.ones((4,), dtype=jnp.bool_),
                jnp.array([True, True, False, False], dtype=jnp.bool_),
            ),
            (
                np.array([1.0 - 1.0e-6, 6.0e-7, 4.0e-7], dtype=np.float64),
                np.array([1.0 - 2.0e-6, 1.0e-6, 1.0e-6], dtype=np.float64),
                lm3,
                sm3,
            ),
        ):
            aed_tiny, aux_tiny = tail_aware_rkl_step(
                jnp.log(jnp.asarray(p_tiny, dtype=jnp.float64)),
                jnp.log(jnp.asarray(q_tiny, dtype=jnp.float64)),
                lm_t,
                sm_t,
                use_aed=True,
                use_tail_bin=True,
                tail_prob_floor=1.0e-4,
            )
            sm_np = np.asarray(sm_t, dtype=bool)
            p_bins = np.concatenate([p_tiny[sm_np], [np.sum(p_tiny[~sm_np])]])
            q_bins = np.concatenate([q_tiny[sm_np], [np.sum(q_tiny[~sm_np])]])
            lam_b = float(aux_tiny["cert_lam"])
            alpha_b = lam_b / (1.0 - lam_b)
            log_q_bins = np.log(q_bins)
            m_b = float(np.max(log_q_bins))
            log_z_b = alpha_b * m_b + float(np.log(np.sum(np.exp(alpha_b * (log_q_bins - m_b)))))
            log_q_alpha = alpha_b * log_q_bins - log_z_b
            rhs_aed = (1.0 - lam_b) * float(np.sum(p_bins * (np.log(p_bins) - log_q_alpha))) - (
                1.0 - lam_b
            ) * log_z_b
            assert float(aed_tiny) == pytest.approx(rhs_aed, abs=1.0e-12)
            assert float(aux_tiny["aed_kl"]) >= 0.0
            assert float(aed_tiny) == pytest.approx(
                float(aux_tiny["aed_kl"]) - float(aux_tiny["one_minus_lam_log_z"]), abs=1.0e-12
            )


def test_p1_3_conditional_topk_search_merge_preserves_exact_tail_mass() -> None:
    """Wave-99A P1-3: conditional top-k and partial sub-distribution merge preserve tail mass."""
    pi_ref = jnp.array([0.3, 0.3, 0.2, 0.2], dtype=jnp.float32)
    ref_logits = jnp.log(pi_ref)[None, None, :]
    legal_mask = jnp.ones((1, 1, 4), dtype=jnp.bool_)
    searched_mask = jnp.array([[[True, True, False, False]]], dtype=jnp.bool_)

    # Counterexample (b): conditionally normalized q_search | S == pi_ref | S -> exact pi_ref.
    q_cond = jnp.array([[[jnp.log(0.5), jnp.log(0.5), -jnp.inf, -jnp.inf]]], dtype=jnp.float32)
    cfg_rkl = TaAedArOpdConfig(
        ar_lambda=0.65,
        ar_clip=5.0,
        use_aed=False,
        use_tail_bin=True,
        iw_gamma=0.0,
        traj_kl_clip=0.0,
    )
    (loss_c, met_c), grad_c = jax.value_and_grad(
        lambda z: ta_aed_ar_opd_trajectory_loss(
            z, ref_logits, q_cond, legal_mask, searched_mask=searched_mask, cfg=cfg_rkl
        ),
        has_aux=True,
    )(ref_logits)
    assert float(met_c["tail_mass_target"]) == pytest.approx(0.40, abs=1.0e-6)
    assert float(loss_c) == pytest.approx(0.0, abs=1.0e-6)
    np.testing.assert_allclose(np.asarray(grad_c), 0.0, atol=1.0e-6)

    # Also verify under default AED mode: tail_mass_target == 0.40 and rkl_raw == 0.0.
    cfg_aed = TaAedArOpdConfig(ar_lambda=0.65, ar_clip=5.0, use_aed=True, use_tail_bin=True)
    _, met_aed = ta_aed_ar_opd_trajectory_loss(
        ref_logits, ref_logits, q_cond, legal_mask, searched_mask=searched_mask, cfg=cfg_aed
    )
    assert float(met_aed["tail_mass_target"]) == pytest.approx(0.40, abs=1.0e-6)
    assert float(met_aed["rkl_raw"]) == pytest.approx(0.0, abs=1.0e-6)

    # Partial sub-distribution on S (q_s_mass = 0.90 < 1 - 1e-4) rescales U to residual 0.10.
    q_sub = jnp.array([[[jnp.log(0.54), jnp.log(0.36), -jnp.inf, -jnp.inf]]], dtype=jnp.float32)
    cfg_full_ar = TaAedArOpdConfig(
        ar_lambda=1.0,
        ar_clip=5.0,
        use_aed=False,
        use_tail_bin=True,
        iw_gamma=0.0,
        traj_kl_clip=0.0,
    )
    _, met_sub = ta_aed_ar_opd_trajectory_loss(
        ref_logits, ref_logits, q_sub, legal_mask, searched_mask=searched_mask, cfg=cfg_full_ar
    )
    assert float(met_sub["tail_mass_target"]) == pytest.approx(0.10, abs=1.0e-6)

    # Partial sub-distribution matching pi_ref on S (q_s_mass = 0.60) recovers pi_ref & zero loss.
    q_sub_eq = jnp.array([[[jnp.log(0.3), jnp.log(0.3), -jnp.inf, -jnp.inf]]], dtype=jnp.float32)
    loss_sub_eq, met_sub_eq = ta_aed_ar_opd_trajectory_loss(
        ref_logits, ref_logits, q_sub_eq, legal_mask, searched_mask=searched_mask, cfg=cfg_rkl
    )
    assert float(met_sub_eq["tail_mass_target"]) == pytest.approx(0.40, abs=1.0e-6)
    assert float(loss_sub_eq) == pytest.approx(0.0, abs=1.0e-6)


def test_p2_5_all_false_searched_zero_mass_teacher_and_safe_exp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave-99A P2-5: all-False searched + all--inf teacher returns 0.0; no +inf in AED exp."""
    student_logits = jnp.array([1.2, -0.5, 0.3, 0.0], dtype=jnp.float32)
    q_all_neg_inf = jnp.full((4,), -jnp.inf, dtype=jnp.float32)
    legal_mask = jnp.array([True, True, True, False], dtype=jnp.bool_)
    searched_none = jnp.zeros((4,), dtype=jnp.bool_)

    for use_aed in (False, True):
        for use_tail_bin in (True, False):
            (val, aux), grad = jax.value_and_grad(
                lambda z, _aed=use_aed, _tb=use_tail_bin: tail_aware_rkl_step(
                    z,
                    q_all_neg_inf,
                    legal_mask,
                    searched_none,
                    use_aed=_aed,
                    use_tail_bin=_tb,
                ),
                has_aux=True,
            )(student_logits)
            assert float(val) == 0.0
            assert float(aux["rkl"]) == 0.0
            assert float(aux["aed"]) == 0.0
            assert float(aux["aed_kl"]) == 0.0
            assert float(aux["cert_lam"]) == 0.0
            grad_np = np.asarray(grad)
            assert np.all(np.isfinite(grad_np))
            np.testing.assert_array_equal(grad_np, np.zeros(4, dtype=np.float32))

    # Unsearched slots must have masked `exp` arguments (<= 0.0, never positive / +inf)
    # inside `_aed_terms_on_partition`, even when `m_safe < 0` and `alpha > 0`.
    orig_exp = jnp.exp

    def _checked_exp(x: jax.Array) -> jax.Array:
        out = orig_exp(x)
        if not isinstance(out, jax.core.Tracer):
            assert bool(jnp.all(x <= 1.0e-6)), f"unmasked positive exp input: {x}"
            assert bool(jnp.all(jnp.isfinite(out))), f"non-finite exp output for input {x}"
        return out

    monkeypatch.setattr(jnp, "exp", _checked_exp)
    q_half = jnp.array([jnp.log(0.5), jnp.log(0.5), -50.0, -50.0], dtype=jnp.float32)
    sm_subset = jnp.array([True, True, False, False], dtype=jnp.bool_)
    lm_all = jnp.ones((4,), dtype=jnp.bool_)
    with jax.debug_nans(True):
        val_pk, aux_pk = tail_aware_rkl_step(
            student_logits, q_half, lm_all, sm_subset, use_aed=True, use_tail_bin=True
        )
        grad_pk = jax.grad(
            lambda z: tail_aware_rkl_step(
                z, q_half, lm_all, sm_subset, use_aed=True, use_tail_bin=True
            )[0]
        )(student_logits)
    assert np.isfinite(float(val_pk))
    assert np.isfinite(float(aux_pk["aed_kl"]))
    assert np.all(np.isfinite(np.asarray(grad_pk)))
