"""Fast CPU pytest suite for TA-AED-AR-OPD (Lean #153, #154, #155, #157 + IW-OPD/traj clip)."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.ta_aed_ar_opd import (  # noqa: E402
    TaAedArOpdConfig,
    build_ar_opd_target,
    compute_aed_certainty,
    compute_iw_opd_prefix_weights,
    compute_pivot_snr_weights,
    ta_aed_ar_opd_trajectory_loss,
    tail_aware_rkl_step,
)


def _masked_log_softmax_np(logits: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    shifted = np.where(
        mask, logits - np.max(np.where(mask, logits, -np.inf), axis=-1, keepdims=True), -np.inf
    )
    exp_s = np.where(mask, np.exp(shifted), 0.0)
    z = np.sum(exp_s, axis=-1, keepdims=True)
    probs = np.where(mask, exp_s / z, 0.0)
    log_probs = np.where(mask, shifted - np.log(z), -1.0e30)
    return log_probs, probs


def test_lean153_ta_opd_bounds_zero_iff_and_tail_leak_restoring_grad() -> None:
    """Lean #153: 0 <= L_TA <= L_full, L_TA == 0 iff p_S == q_S & p_tail == q_tail, tail-leak grad."""
    rng = np.random.default_rng(15301)
    n_batch, n_act = 64, 37
    legal_mask = np.zeros((n_batch, n_act), dtype=bool)
    searched_mask = np.zeros((n_batch, n_act), dtype=bool)
    for b in range(n_batch):
        n_leg = int(rng.integers(5, n_act + 1))
        leg_idx = rng.choice(n_act, size=n_leg, replace=False)
        legal_mask[b, leg_idx] = True
        k_search = int(rng.integers(2, n_leg))
        searched_mask[b, leg_idx[:k_search]] = True

    s_logits = rng.normal(0.0, 0.8, size=(n_batch, n_act)).astype(np.float32)
    q_logits = rng.normal(0.0, 0.8, size=(n_batch, n_act)).astype(np.float32)
    log_p_np, _ = _masked_log_softmax_np(s_logits, legal_mask)
    log_q_np, _ = _masked_log_softmax_np(q_logits, legal_mask)

    l_ta, aux_ta = tail_aware_rkl_step(
        jnp.asarray(log_p_np),
        jnp.asarray(log_q_np),
        jnp.asarray(legal_mask),
        jnp.asarray(searched_mask),
        use_aed=False,
        use_tail_bin=True,
        tail_prob_floor=1.0e-7,
    )
    l_full, _ = tail_aware_rkl_step(
        jnp.asarray(log_p_np),
        jnp.asarray(log_q_np),
        jnp.asarray(legal_mask),
        searched_mask=None,
        use_aed=False,
        use_tail_bin=True,
    )
    l_ta_np = np.asarray(l_ta)
    l_full_np = np.asarray(l_full)
    assert np.all(l_ta_np >= -1.0e-6)
    assert np.all(l_ta_np <= l_full_np + 1.0e-5)
    assert np.all(np.asarray(aux_ta["has_tail"]))

    # L_TA == 0 iff p_S == q_S and p_tail == q_tail, even when unsearched actions differ!
    q_match = np.array([0.35, 0.25, 0.20, 0.15, 0.05], dtype=np.float32)
    p_same_coarse = np.array([0.35, 0.25, 0.05, 0.05, 0.30], dtype=np.float32)
    lm5 = jnp.ones((5,), dtype=jnp.bool_)
    sm5 = jnp.array([True, True, False, False, False])
    l_ta_zero, _ = tail_aware_rkl_step(
        jnp.log(p_same_coarse),
        jnp.log(q_match),
        lm5,
        sm5,
        use_aed=False,
        use_tail_bin=True,
    )
    l_full_pos, _ = tail_aware_rkl_step(
        jnp.log(p_same_coarse),
        jnp.log(q_match),
        lm5,
        searched_mask=None,
        use_aed=False,
    )
    assert float(l_ta_zero) == pytest.approx(0.0, abs=1.0e-6)
    assert float(l_full_pos) > 0.15

    # Tail-leak test: student matches conditional ratios on S (`p_S / sum_S p == q_S / sum_S q`),
    # but leaks 50% of mass into unsearched tail (vs teacher 10% tail).
    q_target = jnp.array([0.54, 0.36, 0.04, 0.04, 0.02], dtype=jnp.float32)  # S=0.90, tail=0.10
    p_leaked = jnp.array([0.30, 0.20, 0.20, 0.20, 0.10], dtype=jnp.float32)  # S=0.50, tail=0.50
    student_logits = jnp.log(p_leaked)
    log_q = jnp.log(q_target)

    @jax.jit(static_argnames=("use_tail_bin",))
    def _vg_step(z: jax.Array, *, use_tail_bin: bool) -> tuple[jax.Array, jax.Array]:
        return jax.value_and_grad(
            lambda x: tail_aware_rkl_step(
                x, log_q, lm5, sm5, use_aed=False, use_tail_bin=use_tail_bin
            )[0]
        )(z)

    val_naive, grad_naive = _vg_step(student_logits, use_tail_bin=False)
    val_ta, grad_ta = _vg_step(student_logits, use_tail_bin=True)
    assert float(val_naive) == pytest.approx(0.0, abs=1.0e-6)
    np.testing.assert_allclose(np.asarray(grad_naive), 0.0, atol=1.0e-6)

    # TA-OPD detects the leak strongly: negative grad on S (pushes S logits UP under GD),
    # positive grad on tail (pushes leaked tail logits DOWN under GD).
    assert float(val_ta) > 0.45
    assert np.all(np.asarray(grad_ta[:2]) < -0.1)
    assert np.all(np.asarray(grad_ta[2:]) > 0.05)

    # Partial top-k log_q_target (unsearched slots = -inf, q_tail = 1 - sum_S q_S) matches full q.
    log_q_partial = jnp.where(sm5, log_q, -jnp.inf)
    val_part, aux_part = tail_aware_rkl_step(
        student_logits, log_q_partial, lm5, sm5, use_aed=False, use_tail_bin=True
    )
    assert float(val_part) == pytest.approx(float(val_ta), abs=1.0e-6)
    assert float(aux_part["q_tail"]) == pytest.approx(0.10, abs=1.0e-6)


def test_lean154_aed_certainty_tempering_exact_identity_and_zero_grad_at_optimum() -> None:
    """Lean #154: L_AED == (1 - lam) * KL(p || q_alpha) - (1 - lam) * log Z, grad == 0 at q_alpha."""
    rng = np.random.default_rng(15402)
    n_batch, n_act = 32, 16
    legal_mask = np.zeros((n_batch, n_act), dtype=bool)
    for b in range(n_batch):
        n_leg = int(rng.integers(2, n_act + 1))
        legal_mask[b, :n_leg] = True

    s_logits = rng.normal(0.0, 1.0, size=(n_batch, n_act)).astype(np.float32)
    q_logits = rng.normal(0.0, 1.2, size=(n_batch, n_act)).astype(np.float32)
    log_p_np, p_np = _masked_log_softmax_np(s_logits, legal_mask)
    log_q_np, q_np = _masked_log_softmax_np(q_logits, legal_mask)

    lam = compute_aed_certainty(jnp.asarray(q_np), jnp.asarray(legal_mask))
    lam_np = np.asarray(lam)
    assert np.all((lam_np >= 0.0) & (lam_np < 1.0))

    aed_loss, aux = tail_aware_rkl_step(
        jnp.asarray(log_p_np),
        jnp.asarray(log_q_np),
        jnp.asarray(legal_mask),
        searched_mask=None,
        use_aed=True,
    )
    np.testing.assert_allclose(np.asarray(aux["cert_lam"]), lam_np, atol=1.0e-6)

    # Independent high-precision float64 reference of Lean #154 RHS.
    rhs_ref = np.zeros(n_batch, dtype=np.float64)
    q_alpha_logits = np.full((n_batch, n_act), -1.0e30, dtype=np.float32)
    for b in range(n_batch):
        m = legal_mask[b]
        p_b = p_np[b, m].astype(np.float64)
        q_b = q_np[b, m].astype(np.float64)
        lam_b = float(lam_np[b])
        alpha_b = lam_b / (1.0 - lam_b)
        q_pow = np.power(q_b, alpha_b)
        z_b = float(np.sum(q_pow))
        q_alpha_b = q_pow / z_b
        kl_b = float(np.sum(p_b * np.log(p_b / q_alpha_b)))
        rhs_ref[b] = (1.0 - lam_b) * kl_b - (1.0 - lam_b) * np.log(z_b)
        q_alpha_logits[b, m] = np.log(q_alpha_b).astype(np.float32)

    np.testing.assert_allclose(np.asarray(aed_loss), rhs_ref, atol=1.0e-6, rtol=1.0e-6)

    # Verify gradient w.r.t. student logits vanishes identically at p == q_alpha!
    @jax.jit
    def _grad_total_aed(z: jax.Array) -> jax.Array:
        return jax.grad(
            lambda x: jnp.sum(
                tail_aware_rkl_step(
                    x, jnp.asarray(log_q_np), jnp.asarray(legal_mask), use_aed=True
                )[0]
            )
        )(z)

    grad_at_opt = _grad_total_aed(jnp.asarray(q_alpha_logits))
    assert np.all(np.isfinite(np.asarray(grad_at_opt)))
    np.testing.assert_allclose(np.asarray(grad_at_opt), 0.0, atol=1.0e-6)

    # Also verify coarsened (S, tail) partition AED identity when searched_mask is a strict subset.
    sm = legal_mask.copy()
    for b in range(n_batch):
        leg_idx = np.flatnonzero(legal_mask[b])
        if leg_idx.size >= 3:
            sm[b, leg_idx[-1]] = False
    aed_ta, aux_ta = tail_aware_rkl_step(
        jnp.asarray(log_p_np),
        jnp.asarray(log_q_np),
        jnp.asarray(legal_mask),
        jnp.asarray(sm),
        use_aed=True,
        use_tail_bin=True,
        tail_prob_floor=1.0e-7,
    )
    np.testing.assert_allclose(
        np.asarray(aed_ta),
        np.asarray(aux_ta["aed_kl"]) - np.asarray(aux_ta["one_minus_lam_log_z"]),
        atol=1.0e-6,
    )
    assert np.all(np.asarray(aux_ta["aed_kl"]) >= -1.0e-6)


def test_lean155_ar_opd_contractive_log_ratio_bound_and_lambda_zero() -> None:
    """Lean #155: |log_q_lam - log_pi_ref| <= 2 * ar_lambda * ar_clip and ar_lambda=0 -> pi_ref."""
    rng = np.random.default_rng(15503)
    n_batch, n_act = 128, 37
    legal_mask = np.zeros((n_batch, n_act), dtype=bool)
    for b in range(n_batch):
        n_leg = int(rng.integers(1, n_act + 1))
        legal_mask[b, rng.choice(n_act, size=n_leg, replace=False)] = True

    ref_logits = rng.normal(0.0, 2.0, size=(n_batch, n_act)).astype(np.float32)
    log_pi_ref_np, pi_ref_np = _masked_log_softmax_np(ref_logits, legal_mask)
    # Mix normal, extreme, and -inf search logits to stress numeric safety.
    search_logits = rng.normal(0.0, 25.0, size=(n_batch, n_act)).astype(np.float32)
    search_logits[:32] *= 1.0e4
    search_logits[32:64, ::3] = -1.0e6
    search_logits[64:96, 0] = 1.0e6
    search_logits = np.where(legal_mask, search_logits, -np.inf)

    for ar_lambda in (0.0, 0.25, 0.65, 1.0):
        for ar_clip in (0.5, 5.0):
            log_q_lam, q_lam = build_ar_opd_target(
                jnp.asarray(log_pi_ref_np),
                jnp.asarray(search_logits),
                jnp.asarray(legal_mask),
                ar_lambda=ar_lambda,
                ar_clip=ar_clip,
            )
            log_q_np = np.asarray(log_q_lam)
            q_np = np.asarray(q_lam)
            assert np.all(np.isfinite(log_q_np))
            assert np.all(np.isfinite(q_np))
            np.testing.assert_allclose(np.sum(q_np, axis=-1), 1.0, atol=1.0e-5)
            np.testing.assert_array_equal(q_np[~legal_mask], 0.0)

            diff_legal = np.abs(log_q_np - log_pi_ref_np)[legal_mask]
            bound = 2.0 * ar_lambda * ar_clip
            assert float(np.max(diff_legal)) <= bound + 1.0e-5

            # Verify KL(q_lam || pi_ref) <= 2 * ar_lambda * ar_clip as well.
            kl = np.sum(
                np.where(legal_mask & (q_np > 0.0), q_np * (log_q_np - log_pi_ref_np), 0.0),
                axis=-1,
            )
            assert np.all(kl >= -1.0e-5)
            assert np.all(kl <= bound + 1.0e-5)

            if ar_lambda == 0.0:
                np.testing.assert_allclose(q_np, pi_ref_np, atol=1.0e-6)
                np.testing.assert_allclose(
                    log_q_np[legal_mask], log_pi_ref_np[legal_mask], atol=1.0e-5
                )


def test_iw_opd_prefix_weights_ordering_and_zero_discrepancy_safety() -> None:
    """IW-OPD: earlier steps weighted strictly higher than later steps, safe on zero disc."""
    disc = jnp.array(
        [
            [0.2, 0.3, 0.5, 0.0, 9.9],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    valid = jnp.array(
        [
            [True, True, True, True, False],
            [True, True, True, False, False],
        ],
        dtype=jnp.bool_,
    )
    w = compute_iw_opd_prefix_weights(disc, valid, iw_gamma=0.6)
    w_np = np.asarray(w)
    assert np.all(np.isfinite(w_np))
    # Row 0: total=1.0, cum_before=[0.0, 0.2, 0.5, 1.0], w=[1.6, 1.48, 1.3, 1.0, 0.0].
    np.testing.assert_allclose(w_np[0], [1.6, 1.48, 1.3, 1.0, 0.0], atol=1.0e-6)
    assert w_np[0, 0] > w_np[0, 1] > w_np[0, 2] > w_np[0, 3]
    # Row 1: zero total discrepancy -> exact 1.0 on valid steps, 0.0 on padded steps.
    np.testing.assert_allclose(w_np[1], [1.0, 1.0, 1.0, 0.0, 0.0], atol=1.0e-6)


def test_pivot_floored_snr_weights_no_zero_sigma_blowup() -> None:
    """Lean #157 + PIVOT: finite at sigma=0, monotone in noise, hard and smooth gates."""
    q_best = jnp.array([0.10, 0.10, 0.10, 0.002], dtype=jnp.float32)
    q_base = jnp.array([0.00, 0.00, 0.00, 0.000], dtype=jnp.float32)
    sigma = jnp.array([0.0, 0.02, 0.20, 0.0], dtype=jnp.float32)

    w_hard = compute_pivot_snr_weights(q_best, q_base, sigma, z_min=2.5, sigma0=1.0e-3, beta=0.0)
    # SNRs: [100.0, ~4.994, ~0.500, 2.0] -> hard gate >= 2.5 gives [1, 1, 0, 0].
    np.testing.assert_array_equal(
        np.asarray(w_hard), np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    )

    w_smooth = compute_pivot_snr_weights(q_best, q_base, sigma, z_min=2.5, sigma0=1.0e-3, beta=2.0)
    ws = np.asarray(w_smooth)
    assert np.all(np.isfinite(ws))
    assert ws[0] > ws[1] > ws[3] > ws[2]
    assert ws[0] > 0.99 and ws[2] < 0.05

    # Default z_min=0.0, beta=0.0 passes every step with exact weight 1.0 (even delta_q=0, sigma=0).
    w_all = compute_pivot_snr_weights(jnp.zeros(4), jnp.zeros(4), jnp.zeros(4), z_min=0.0, beta=0.0)
    np.testing.assert_array_equal(np.asarray(w_all), np.ones(4, dtype=np.float32))


def test_edge_cases_n_legal_one_all_searched_zero_p_and_jit_grad() -> None:
    """Zero NaN in forward and jax.grad across n_legal==1, all-searched, p==0, padded steps, jit."""
    n_batch, n_steps, n_act = 4, 6, 37
    rng = np.random.default_rng(9804)
    student_logits = rng.normal(0.0, 1.0, size=(n_batch, n_steps, n_act)).astype(np.float32)
    ref_logits = rng.normal(0.0, 1.0, size=(n_batch, n_steps, n_act)).astype(np.float32)
    search_logits = rng.normal(0.0, 1.5, size=(n_batch, n_steps, n_act)).astype(np.float32)

    legal_mask = np.zeros((n_batch, n_steps, n_act), dtype=bool)
    searched_mask = np.zeros((n_batch, n_steps, n_act), dtype=bool)
    step_valid = np.ones((n_batch, n_steps), dtype=bool)

    # Row 0, step 0: n_legal == 1 (forced move -> 0 loss, 0 grad, 0 cert_lam).
    legal_mask[0, 0, 3] = True
    searched_mask[0, 0, 3] = True
    # Row 0, step 1: all legal actions searched (no tail).
    legal_mask[0, 1, :8] = True
    searched_mask[0, 1, :8] = True
    # Row 0, step 2: extreme student logit causing underflow p_a == 0 on a legal slot and p_tail == 0.
    legal_mask[0, 2, :6] = True
    searched_mask[0, 2, :3] = True
    student_logits[0, 2, 1] = -200.0
    student_logits[0, 2, 3:6] = -200.0
    # Row 0, step 5: padded invalid step with all-False legal_mask.
    step_valid[0, 5] = False
    # Remaining steps: standard top-k searched subset.
    for b in range(n_batch):
        for t in range(n_steps):
            if (b == 0 and t in (0, 1, 2, 5)) or (b == 3 and t >= 4):
                if b == 3 and t >= 4:
                    step_valid[b, t] = False
                continue
            legal_mask[b, t, :12] = True
            searched_mask[b, t, :4] = True

    search_log_probs, _ = _masked_log_softmax_np(
        search_logits, np.where(step_valid[:, :, None], legal_mask, True)
    )
    search_log_probs = np.where(legal_mask, search_log_probs, -np.inf)

    # Verify standalone n_legal == 1 step forward and grad.
    lam_1 = compute_aed_certainty(jnp.array([0.0, 1.0, 0.0]), jnp.array([False, True, False]))
    assert float(lam_1) == 0.0
    v1, g1 = jax.value_and_grad(
        lambda z: tail_aware_rkl_step(
            z,
            jnp.array([-jnp.inf, 0.0, -jnp.inf]),
            jnp.array([False, True, False]),
            jnp.array([False, True, False]),
            use_aed=True,
        )[0]
    )(jnp.array([5.0, 1.2, -3.0], dtype=jnp.float32))
    assert float(v1) == 0.0
    np.testing.assert_array_equal(np.asarray(g1), np.zeros(3, dtype=np.float32))

    # End-to-end jax.jit + jax.value_and_grad over the full trajectory batch.
    cfg = TaAedArOpdConfig(
        ar_lambda=0.65,
        ar_clip=4.0,
        use_aed=True,
        use_tail_bin=True,
        iw_gamma=0.5,
        traj_kl_clip=10.0,
        mask_catastrophic=True,
    )
    cat_mask = jnp.array([False, False, True, False], dtype=jnp.bool_)
    piv_w = jnp.ones((n_batch, n_steps), dtype=jnp.float32)

    @jax.jit
    def _jit_loss_and_grad(z: jax.Array) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        def _fn(logits: jax.Array) -> tuple[jax.Array, dict[str, jax.Array]]:
            return ta_aed_ar_opd_trajectory_loss(
                logits,
                jnp.asarray(ref_logits),
                jnp.asarray(search_log_probs),
                jnp.asarray(legal_mask),
                searched_mask=jnp.asarray(searched_mask),
                step_valid_mask=jnp.asarray(step_valid),
                catastrophic_kyoku_mask=cat_mask,
                pivot_weights=piv_w,
                cfg=cfg,
            )

        (loss, metrics), grad = jax.value_and_grad(_fn, has_aux=True)(z)
        return loss, metrics, grad

    loss, metrics, grad = _jit_loss_and_grad(jnp.asarray(student_logits))
    grad_np = np.asarray(grad)
    assert np.isfinite(float(loss))
    assert float(loss) >= 0.0
    assert np.all(np.isfinite(grad_np))
    for key in (
        "rkl_raw",
        "rkl_clipped",
        "mean_cert_lam",
        "tail_mass_student",
        "tail_mass_target",
        "active_frac",
        "ar_max_log_ratio",
    ):
        assert key in metrics
        assert np.isfinite(float(metrics[key]))

    # Catastrophic kyoku #2 MUST have exact zero gradient everywhere!
    np.testing.assert_array_equal(grad_np[2], 0.0)
    # Forced single-action step (0, 0), padded steps, and all illegal slots MUST have zero grad!
    np.testing.assert_array_equal(grad_np[0, 0], 0.0)
    np.testing.assert_array_equal(grad_np[0, 5], 0.0)
    np.testing.assert_array_equal(grad_np[3, 4:], 0.0)
    np.testing.assert_array_equal(grad_np[~legal_mask], 0.0)
    # AR-OPD bound verified in live metrics!
    assert float(metrics["ar_max_log_ratio"]) <= 2.0 * cfg.ar_lambda * cfg.ar_clip + 1.0e-5
    assert float(metrics["kyoku_active_frac"]) == pytest.approx(0.75, abs=1.0e-6)


def test_trajectory_kl_clipping_and_all_catastrophic_zero_grad() -> None:
    """Per-kyoku cumulative KL clipping caps value & zeros grad on clipped kyokus; all-cat safe."""
    n_batch, n_steps, n_act = 2, 4, 8
    legal_mask = jnp.ones((n_batch, n_steps, n_act), dtype=jnp.bool_)
    ref_logits = jnp.zeros((n_batch, n_steps, n_act), dtype=jnp.float32)

    # Kyoku 0: large student/target mismatch (cumulative RKL >> clip=0.5).
    # Kyoku 1: tiny mismatch (cumulative RKL << clip=0.5).
    student_logits = jnp.zeros((n_batch, n_steps, n_act), dtype=jnp.float32)
    student_logits = student_logits.at[0, :, 0].set(4.0)
    student_logits = student_logits.at[1, :, 0].set(0.15)
    search_logits = jnp.zeros((n_batch, n_steps, n_act), dtype=jnp.float32)
    search_logits = search_logits.at[0, :, 1].set(6.0)
    search_logits = search_logits.at[1, :, 1].set(0.15)
    search_log_probs = jax.nn.log_softmax(search_logits, axis=-1)

    @jax.jit(static_argnames=("cfg",))
    def _run_vg(
        z: jax.Array, cat: jax.Array, cfg: TaAedArOpdConfig
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        (loss, metrics), grad = jax.value_and_grad(
            lambda x: ta_aed_ar_opd_trajectory_loss(
                x,
                ref_logits,
                search_log_probs,
                legal_mask,
                catastrophic_kyoku_mask=cat,
                cfg=cfg,
            ),
            has_aux=True,
        )(z)
        return loss, metrics, grad

    no_cat = jnp.zeros((n_batch,), dtype=jnp.bool_)
    all_cat = jnp.ones((n_batch,), dtype=jnp.bool_)
    cfg_clip = TaAedArOpdConfig(
        ar_lambda=1.0,
        ar_clip=5.0,
        use_aed=False,
        use_tail_bin=False,
        iw_gamma=0.0,
        traj_kl_clip=0.5,
        mask_catastrophic=True,
    )
    loss_c, met_c, grad_c = _run_vg(student_logits, no_cat, cfg_clip)
    grad_c_np = np.asarray(grad_c)
    assert float(met_c["rkl_raw"]) > float(met_c["rkl_clipped"])
    assert float(loss_c) == pytest.approx(float(met_c["rkl_clipped"]), abs=1.0e-6)
    assert float(loss_c) <= 0.5 + 1.0e-6
    assert float(met_c["traj_clip_frac"]) == pytest.approx(0.5, abs=1.0e-6)
    # Clipped kyoku 0 has exact zero gradient; unclipped kyoku 1 retains non-zero gradient!
    np.testing.assert_allclose(grad_c_np[0], 0.0, atol=1.0e-7)
    assert float(np.linalg.norm(grad_c_np[1])) > 1.0e-3

    # Disabling clipping (`traj_kl_clip <= 0`) restores non-zero gradient on kyoku 0.
    cfg_noclip = TaAedArOpdConfig(
        ar_lambda=1.0,
        ar_clip=5.0,
        use_aed=False,
        use_tail_bin=False,
        iw_gamma=0.0,
        traj_kl_clip=0.0,
    )
    loss_nc, met_nc, grad_nc = _run_vg(student_logits, no_cat, cfg_noclip)
    assert float(loss_nc) == pytest.approx(float(met_nc["rkl_raw"]), abs=1.0e-6)
    assert float(np.linalg.norm(np.asarray(grad_nc)[0])) > 1.0e-2

    # All-catastrophic batch reuses compiled cfg_clip: exact 0.0 loss, active_frac, and grad.
    loss_all_cat, met_cat, grad_cat = _run_vg(student_logits, all_cat, cfg_clip)
    assert float(loss_all_cat) == 0.0
    assert float(met_cat["active_frac"]) == 0.0
    np.testing.assert_array_equal(np.asarray(grad_cat), 0.0)

    # Disabling mask_catastrophic keeps catastrophic kyokus active.
    cfg_keep_cat = TaAedArOpdConfig(
        ar_lambda=1.0,
        ar_clip=5.0,
        use_aed=False,
        use_tail_bin=False,
        iw_gamma=0.0,
        traj_kl_clip=0.0,
        mask_catastrophic=False,
    )
    loss_kept, met_kept, _ = _run_vg(student_logits, all_cat, cfg_keep_cat)
    assert float(loss_kept) > 0.0
    assert float(met_kept["active_frac"]) == 1.0

    # Single unbatched 2D [T, A] trajectory path matches batched [1, T, A] path (JITted).
    loss_2d, _ = jax.jit(
        lambda: ta_aed_ar_opd_trajectory_loss(
            student_logits[0], ref_logits[0], search_log_probs[0], legal_mask[0], cfg=cfg_clip
        )
    )()
    loss_1b, _ = jax.jit(
        lambda: ta_aed_ar_opd_trajectory_loss(
            student_logits[:1], ref_logits[:1], search_log_probs[:1], legal_mask[:1], cfg=cfg_clip
        )
    )()
    assert float(loss_2d) == pytest.approx(float(loss_1b), abs=1.0e-6)

    # FP64 precision check under jax.enable_x64() proves dtype preservation to < 1e-12.
    with jax.enable_x64():
        p64 = jnp.array([0.5, 0.3, 0.15, 0.05], dtype=jnp.float64)
        q64 = jnp.array([0.4, 0.35, 0.15, 0.10], dtype=jnp.float64)
        m64 = jnp.ones((4,), dtype=jnp.bool_)
        aed64, aux64 = tail_aware_rkl_step(jnp.log(p64), jnp.log(q64), m64, use_aed=True)
        assert aed64.dtype == jnp.float64
        lam64 = float(aux64["cert_lam"])
        alpha64 = lam64 / (1.0 - lam64)
        q_pow = np.power(np.asarray(q64), alpha64)
        z64 = float(np.sum(q_pow))
        q_a = q_pow / z64
        rhs64 = (1.0 - lam64) * float(np.sum(np.asarray(p64) * np.log(np.asarray(p64) / q_a))) - (
            1.0 - lam64
        ) * float(np.log(z64))
        assert float(aed64) == pytest.approx(rhs64, abs=1.0e-12)

    # Config validation rejects out-of-range hyperparameters.
    with pytest.raises(ValueError, match="ar_lambda"):
        TaAedArOpdConfig(ar_lambda=1.5)
    with pytest.raises(ValueError, match="pivot_sigma0"):
        TaAedArOpdConfig(pivot_sigma0=0.0)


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
