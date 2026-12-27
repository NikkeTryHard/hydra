"""Fast CPU verification suite for Wave-127C multiplayer piKL and SafeAdapt modules."""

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

from hydra3_v8.safe_adapt_mp_pikl import (  # noqa: E402
    STYLE_CHANNEL_NAMES,
    SafeAdaptKlLedger,
    SafeLaplace3DFilter,
    safe_adapt_kl_ledger_step_np,
    select_mp_leakage_pikl_action_np,
)


def _bernoulli_nll(probs: np.ndarray, targets: np.ndarray) -> float:
    p = np.clip(probs, 1.0e-15, 1.0 - 1.0e-15)
    return float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log1p(-p)))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    z = np.exp(-np.abs(x))
    return np.asarray(np.where(x >= 0.0, 1.0, z) / (1.0 + z), dtype=np.float64)


def test_mp_leakage_pikl_suppresses_kingmaking_and_breaks_3v1_sync() -> None:
    """Verify kingmaking suppression, 3v1 de-synchronization, KL cap, support, and tiny KL."""
    # Action a=1 gives hero +0.01 over incumbent a=0 while handing Opponent 1 a +0.50 windfall.
    pi_prior = np.array([0.55, 0.45], dtype=np.float64)
    q_hero = np.array([0.0, 0.01], dtype=np.float64)
    q_opps = np.array([[0.0, 0.50], [0.0, -0.25], [0.0, -0.26]], dtype=np.float64)

    assert int(np.argmax(q_hero)) == 1
    r_raw = select_mp_leakage_pikl_action_np(
        pi_prior, q_hero, q_opps, leakage_eta=0.0, pikl_lam=0.01
    )
    assert r_raw.override_active is True and r_raw.chosen_idx == 1 and r_raw.kl_div > 0.0
    assert float(r_raw.pi_out[1]) > float(r_raw.pi_out[0])

    r_grd = select_mp_leakage_pikl_action_np(
        pi_prior, q_hero, q_opps, leakage_eta=0.25, pikl_lam=0.01
    )
    np.testing.assert_allclose(r_grd.leakage, np.array([0.0, 0.50]), atol=1.0e-15)
    np.testing.assert_allclose(r_grd.q_tilde, np.array([0.0, -0.115]), atol=1.0e-15)
    assert r_grd.override_active is False and r_grd.chosen_idx == 0 and r_grd.kl_div == 0.0
    assert r_grd.eff_beta == 0.0 and r_grd.expected_hero_gain == 0.0
    np.testing.assert_array_equal(r_grd.pi_out, pi_prior)

    # Clean 3rd action (+0.08 hero, zero leakage) beats incumbent while kingmaking a=1 is damped.
    pi3 = np.array([0.50, 0.30, 0.20], dtype=np.float64)
    qh3 = np.array([0.0, 0.01, 0.08], dtype=np.float64)
    qo3 = np.array([[0.0, 0.50, 0.0], [0.0, -0.25, -0.04], [0.0, -0.26, -0.04]], dtype=np.float64)
    r3 = select_mp_leakage_pikl_action_np(pi3, qh3, qo3, leakage_eta=0.25, pikl_lam=0.05)
    assert r3.override_active is True and r3.chosen_idx == 2 and r3.expected_hero_gain > 0.0
    assert float(r3.pi_out[1]) < float(pi3[1]) and float(r3.pi_out[2]) > float(pi3[2])

    # Stochastic piKL breaks deterministic 3-copy synchronization on near-tie actions.
    pi_tie, q_tie = np.array([0.5, 0.5], dtype=np.float64), np.array([0.0, 0.01], dtype=np.float64)
    ref = select_mp_leakage_pikl_action_np(pi_tie, q_tie, leakage_eta=0.0, pikl_lam=0.05)
    assert 0.4 < float(ref.pi_out[0]) < 0.5 < float(ref.pi_out[1]) < 0.6
    draws = np.array(
        [
            select_mp_leakage_pikl_action_np(
                pi_tie, q_tie, leakage_eta=0.0, pikl_lam=0.05, seed=100 + k
            ).chosen_idx
            for k in range(600)
        ],
        dtype=np.int64,
    )
    se = math.sqrt(float(ref.pi_out[1]) * float(ref.pi_out[0]) / 600.0)
    assert (
        0 < int(np.sum(draws == 0)) < 600
        and abs(float(np.mean(draws == 1)) - float(ref.pi_out[1])) < 3.5 * se
    )

    # Monotone KL budget bisection strictly satisfies kl_budget_step.
    pi_b, q_b = np.array([0.5, 0.3, 0.2]), np.array([0.0, 0.4, 1.0])
    prev_kl, prev_beta = 0.0, 0.0
    for budget in (1.0e-8, 1.0e-4, 0.005, 0.02, 0.10):
        rb = select_mp_leakage_pikl_action_np(
            pi_b, q_b, leakage_eta=0.0, pikl_lam=0.05, kl_budget_step=budget
        )
        assert rb.override_active is True and 0.0 < rb.kl_div <= budget + 1.0e-15
        assert abs(rb.kl_div - budget) < 1.0e-11
        assert prev_kl <= rb.kl_div and prev_beta <= rb.eff_beta <= 1.0
        prev_kl, prev_beta = rb.kl_div, rb.eff_beta

    # Support preservation: zero-prior actions stay strictly 0 even under huge q_hero.
    pi_s, q_s = np.array([0.0, 0.6, 0.0, 0.4, 0.0]), np.array([50.0, 0.0, 50.0, 0.15, 50.0])
    rs = select_mp_leakage_pikl_action_np(pi_s, q_s, leakage_eta=0.0, pikl_lam=0.05)
    assert np.all(rs.pi_out[[0, 2, 4]] == 0.0) and math.isclose(
        float(np.sum(rs.pi_out)), 1.0, abs_tol=1.0e-15
    )
    for k in range(40):
        assert select_mp_leakage_pikl_action_np(
            pi_s, q_s, leakage_eta=0.0, pikl_lam=0.05, seed=k
        ).chosen_idx in (1, 3)

    # Margin gate suppresses sub-threshold gains and fires above threshold.
    assert (
        select_mp_leakage_pikl_action_np(
            pi_tie, np.array([0.0, 0.04]), margin_gate=0.05
        ).override_active
        is False
    )
    assert (
        select_mp_leakage_pikl_action_np(
            pi_tie, np.array([0.0, 0.06]), margin_gate=0.05
        ).override_active
        is True
    )

    # Exact non-negative Bregman KL down to tiny perturbations (1e-12 down to 1e-75).
    p_tiny, var_p = np.array([0.7, 0.3], dtype=np.float64), 0.7 * 0.3
    for eps in (1.0e-12, 1.0e-25, 1.0e-75):
        rt = select_mp_leakage_pikl_action_np(p_tiny, np.array([0.0, eps]), pikl_lam=1.0)
        assert rt.override_active is True and rt.kl_div > 0.0
        assert math.isclose(rt.kl_div, 0.5 * var_p * eps * eps, rel_tol=1.0e-10)


def test_safe_laplace_3d_adapts_within_one_hanchan_and_shrinks_under_uncertainty() -> None:
    """Verify early shrinkage (<0.6x) at 5 turns and accurate 50-turn style recovery & NLL win."""
    true_thetas = np.array([[1.2, 0.9, 1.0], [-1.2, -0.8, -0.7], [0.0, 0.0, 0.0]], dtype=np.float64)
    rng = np.random.default_rng(12702)
    flt = SafeLaplace3DFilter(prior_std=0.75)

    init_sum = flt.predict_all_seats_summary()
    assert init_sum.channels == STYLE_CHANNEL_NAMES
    np.testing.assert_array_equal(init_sum.mu, np.zeros((3, 3)))
    np.testing.assert_array_equal(init_sum.shrunk_theta, np.zeros((3, 3)))
    assert flt.predict_tilted_prob(0, 0, 0.37) == pytest.approx(0.37, abs=1.0e-15)

    for turn in range(1, 51):
        for seat in range(3):
            for ch in range(3):
                p0 = float(rng.uniform(0.18, 0.82))
                l0 = math.log(p0) - math.log1p(-p0)
                p_true = 1.0 / (1.0 + math.exp(-(l0 + float(true_thetas[seat, ch]))))
                upd = flt.update_observation(seat, ch, p0, int(rng.random() < p_true))
                exp_sh = upd.mu / math.sqrt(1.0 + (math.pi / 8.0) / upd.prec)
                assert upd.skipped is False and upd.n_obs == turn
                assert math.isclose(upd.shrunk_theta, exp_sh, rel_tol=1.0e-14, abs_tol=1.0e-15)
                assert abs(upd.shrunk_theta) <= abs(upd.mu) + 1.0e-15
        if turn == 5:
            snap5 = flt.predict_all_seats_summary()
            for seat in (0, 1):
                for ch in range(3):
                    assert abs(float(snap5.shrunk_theta[seat, ch])) < 0.6 * abs(
                        float(true_thetas[seat, ch])
                    )

    snap50 = flt.predict_all_seats_summary()
    assert np.all(snap50.n_obs == 50) and np.all(snap50.prec > init_sum.prec)
    assert np.all((snap50.shrink_factor > init_sum.shrink_factor) & (snap50.shrink_factor < 1.0))
    assert np.all(snap50.shrunk_theta[0] > 0.4) and np.all(snap50.shrunk_theta[1] < -0.3)
    for seat in (0, 1):
        est, truth = snap50.shrunk_theta[seat], true_thetas[seat]
        assert float(np.dot(est, truth) / (np.linalg.norm(est) * np.linalg.norm(truth))) > 0.95
    assert float(np.max(np.abs(snap50.shrunk_theta[2]))) < 0.45

    # Held-out Bernoulli NLL over 1,000 fresh draws per seat/channel.
    erng = np.random.default_rng(12799)
    for seat in range(3):
        b_nll, a_nll = 0.0, 0.0
        for ch in range(3):
            p0_v = erng.uniform(0.15, 0.85, size=1000)
            y_v = (
                erng.random(1000)
                < _sigmoid_np(np.log(p0_v) - np.log1p(-p0_v) + float(true_thetas[seat, ch]))
            ).astype(float)
            p_hat = np.array([flt.predict_tilted_prob(seat, ch, float(x)) for x in p0_v])
            b_nll += _bernoulli_nll(p0_v, y_v)
            a_nll += _bernoulli_nll(p_hat, y_v)
        if seat in (0, 1):
            assert (b_nll - a_nll) / 3.0 > 0.05
        else:
            assert (a_nll - b_nll) / 3.0 < 0.02

    snap50.mu[0, 0] = 999.0
    assert float(flt.mu[0, 0]) != 999.0
    flt.reset()
    np.testing.assert_array_equal(flt.mu, np.zeros((3, 3)))
    np.testing.assert_array_equal(flt.n_obs, np.zeros((3, 3), dtype=np.int64))


def test_safe_adapt_pathwise_kl_ledger_enforces_exact_pinsker_budget() -> None:
    """Verify exact 80-turn KL ledger cap, automatic freeze, and Prop. 3.2 Pinsker bound."""
    rng = np.random.default_rng(12703)
    b_total, u_span = 0.04, 2.2
    ledger = SafeAdaptKlLedger(total_kl_budget=b_total, u_span=u_span)
    assert math.isclose(
        ledger.max_pinsker_regret_bound, u_span * math.sqrt(2.0 * b_total), rel_tol=1.0e-15
    )

    frozen_seen = active_seen = 0
    for _ in range(80):
        pi_p = rng.dirichlet(np.array([1.2, 1.0, 0.9, 1.1]))
        res = ledger.allocate_and_consume(
            pi_p, np.log(pi_p) + rng.normal(0.0, 2.5, size=4), max_step_kl=0.0025
        )
        assert (
            res.total_kl_spent <= b_total + 1.0e-12
            and res.step_kl >= 0.0
            and res.budget_remaining >= 0.0
        )
        assert math.isclose(
            res.pinsker_regret_bound, u_span * math.sqrt(2.0 * res.total_kl_spent), rel_tol=1.0e-14
        )
        assert math.isclose(float(np.sum(res.pi_out)), 1.0, abs_tol=1.0e-14)
        if res.frozen:
            frozen_seen += 1
            assert res.step_kl == 0.0 and res.eff_beta == 0.0
            np.testing.assert_array_equal(res.pi_out, pi_p / float(np.sum(pi_p)))
        else:
            active_seen += 1
            assert res.step_kl <= 0.0025 + 1.0e-15
            diffs = np.abs(rng.uniform(-u_span, u_span, size=(10, 4)) @ (res.pi_out - pi_p))
            assert np.all(diffs <= u_span * math.sqrt(2.0 * res.step_kl) + 1.0e-13)
            assert np.all(diffs <= res.pinsker_regret_bound + 1.0e-13)

    assert (
        active_seen >= 15
        and frozen_seen >= 55
        and ledger.is_exhausted is True
        and ledger.n_steps == 80
    )

    # Uncapped high-tilt ledger exhausts on step 1 and automatically freezes on steps 2..80.
    led_u = SafeAdaptKlLedger(total_kl_budget=b_total, u_span=u_span)
    p0_u = np.array([0.5, 0.5], dtype=np.float64)
    for t in range(80):
        ru = led_u.allocate_and_consume(p0_u, np.array([0.0, 8.0]))
        assert ru.total_kl_spent <= b_total + 1.0e-12
        if t == 0:
            assert ru.frozen is False and math.isclose(ru.step_kl, b_total, abs_tol=1.0e-12)
        else:
            assert ru.frozen is True and ru.step_kl == 0.0 and np.array_equal(ru.pi_out, p0_u)

    # Multi-step product-trajectory Prop. 3.2 Pinsker check across 2^6 = 64 trajectories.
    t_led = SafeAdaptKlLedger(total_kl_budget=b_total, u_span=u_span)
    pb_tr, pa_tr = np.array([1.0]), np.array([1.0])
    for _ in range(6):
        p0 = rng.dirichlet(np.array([1.5, 1.5]))
        sr = t_led.allocate_and_consume(p0, np.array([-2.0, 2.5]), max_step_kl=0.008)
        pb_tr, pa_tr = np.kron(pb_tr, p0), np.kron(pa_tr, sr.pi_out)
    t_kl = float(np.sum(pa_tr * np.log(pa_tr / pb_tr)))
    assert math.isclose(t_kl, t_led.total_kl_spent, rel_tol=1.0e-12, abs_tol=1.0e-13)
    rand_u = rng.uniform(-u_span, u_span, size=(500, pb_tr.size))
    adv_u = u_span * np.where(pa_tr >= pb_tr, 1.0, -1.0)
    t_diffs = np.abs(np.vstack((rand_u, adv_u[None, :])) @ (pa_tr - pb_tr))
    assert np.all(t_diffs <= t_led.pinsker_regret_bound + 1.0e-13)
    assert np.all(t_diffs <= t_led.max_pinsker_regret_bound + 1.0e-13)

    # Stateless step parity and logits_are_delta=True equivalence.
    pe, delta = np.array([0.6, 0.4]), np.array([0.0, 1.5])
    r_abs = safe_adapt_kl_ledger_step_np(
        pe, np.log(pe) + delta, budget_remaining=0.04, max_step_kl=0.01
    )
    r_del = safe_adapt_kl_ledger_step_np(
        pe, delta, budget_remaining=0.04, max_step_kl=0.01, logits_are_delta=True
    )
    np.testing.assert_allclose(r_abs.pi_out, r_del.pi_out, rtol=1.0e-13, atol=1.0e-14)
    assert math.isclose(r_abs.step_kl, r_del.step_kl, rel_tol=1.0e-12)


def test_fail_closed_validation_and_extreme_fp64_regimes() -> None:
    """Verify strict fail-closed validation, extreme FP64 stability, and zero JAX/Torch imports."""
    tree = ast.parse(
        (_REPO_ROOT / "hydra3_v8" / "safe_adapt_mp_pikl.py").read_text(encoding="utf-8")
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith(("jax", "torch", "scipy")) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(("jax", "torch", "scipy"))

    p2, q2 = np.array([0.5, 0.5]), np.array([0.0, 1.0])
    b2, c2 = np.array([True, False], dtype=bool), np.array([0.5 + 0.0j, 0.5 + 0.0j])
    for bad_a in (b2, c2):
        with pytest.raises(TypeError):
            select_mp_leakage_pikl_action_np(bad_a, q2)
        with pytest.raises(TypeError):
            select_mp_leakage_pikl_action_np(p2, bad_a)
    for bad_v in (
        np.array([np.nan, 0.5]),
        np.array([np.inf, 0.5]),
        np.array([0.6, 0.6]),
        np.array([-0.1, 1.1]),
    ):
        with pytest.raises(ValueError):
            select_mp_leakage_pikl_action_np(bad_v, q2)
    for kw in (
        {"leakage_eta": True},
        {"pikl_lam": np.bool_(True)},
        {"incumbent_idx": False},
        {"seed": True},
    ):
        with pytest.raises(TypeError):
            select_mp_leakage_pikl_action_np(p2, q2, **kw)  # type: ignore[arg-type]
    for kw_v in (
        {"leakage_eta": -0.1},
        {"pikl_lam": 0.0},
        {"margin_gate": -1e-9},
        {"kl_budget_step": -1e-9},
        {"incumbent_idx": 2},
    ):
        with pytest.raises(ValueError):
            select_mp_leakage_pikl_action_np(p2, q2, **kw_v)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        select_mp_leakage_pikl_action_np(p2, q2, q_opps=np.zeros((2, 2)))

    with pytest.raises(TypeError):
        SafeLaplace3DFilter(prior_std=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SafeLaplace3DFilter(prior_std=0.0)
    flt = SafeLaplace3DFilter(prior_std=0.75)
    for bad_call in ((True, 0, 0.5, 1), (0, 0, np.bool_(True), 1), (0, 0, 0.5, 0.5)):
        with pytest.raises(TypeError):
            flt.update_observation(*bad_call)  # type: ignore[arg-type]
    for bad_val_call in (
        (3, 0, 0.5, 1),
        (0, -1, 0.5, 1),
        (0, 0, 1.1, 1),
        (0, 0, math.nan, 1),
        (0, 0, 0.5, 2),
    ):
        with pytest.raises(ValueError):
            flt.update_observation(*bad_val_call)
    for deg_p in (0.0, 1.0):
        sk = flt.update_observation(0, 0, deg_p, 1)
        assert (
            sk.skipped is True and sk.n_obs == 0 and flt.predict_tilted_prob(0, 0, deg_p) == deg_p
        )
    for near_p in (1.0e-15, 1.0 - 1.0e-15):
        un = flt.update_observation(1, 2, near_p, 1)
        pt = flt.predict_tilted_prob(1, 2, near_p)
        assert un.skipped is False and math.isfinite(un.shrunk_theta) and 0.0 <= pt <= 1.0

    with pytest.raises(TypeError):
        SafeAdaptKlLedger(total_kl_budget=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SafeAdaptKlLedger(total_kl_budget=-0.01)
    with pytest.raises(ValueError):
        SafeAdaptKlLedger(u_span=0.0)
    led_bad = SafeAdaptKlLedger(total_kl_budget=0.04)
    with pytest.raises(TypeError):
        led_bad.allocate_and_consume(p2, q2, logits_are_delta=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        led_bad.allocate_and_consume(p2, np.array([1.0, math.inf]))
    with pytest.raises(ValueError):
        led_bad.allocate_and_consume(p2, q2, max_step_kl=-1.0e-5)

    # Extreme FP64 regimes: +-1e300 logits/utilities, kl_budget=0.0, M=1, zero-prior legal actions.
    ext_q = np.array([-1.0e300, 1.0e300], dtype=np.float64)
    r_ef = select_mp_leakage_pikl_action_np(p2, ext_q, leakage_eta=0.0, pikl_lam=0.05)
    assert math.isfinite(r_ef.kl_div) and math.isclose(r_ef.kl_div, math.log(2.0))
    np.testing.assert_allclose(r_ef.pi_out, np.array([0.0, 1.0]), atol=1.0e-15)
    r_ec = select_mp_leakage_pikl_action_np(
        p2, ext_q, leakage_eta=0.0, pikl_lam=0.05, kl_budget_step=0.01
    )
    assert math.isfinite(r_ec.kl_div) and abs(r_ec.kl_div - 0.01) < 1.0e-12
    assert 0.0 < float(r_ec.pi_out[0]) < float(r_ec.pi_out[1]) < 1.0
    r_le = SafeAdaptKlLedger(total_kl_budget=0.02).allocate_and_consume(p2, ext_q)
    assert math.isfinite(r_le.step_kl) and abs(r_le.step_kl - 0.02) < 1.0e-12

    r_z = select_mp_leakage_pikl_action_np(p2, q2, kl_budget_step=0.0)
    assert r_z.override_active is False and r_z.kl_div == 0.0 and np.array_equal(r_z.pi_out, p2)
    rz_l = SafeAdaptKlLedger(total_kl_budget=0.0).allocate_and_consume(p2, np.array([0.0, 5.0]))
    assert rz_l.frozen is True and rz_l.step_kl == 0.0 and rz_l.pinsker_regret_bound == 0.0
    assert np.array_equal(rz_l.pi_out, p2)

    p1 = np.array([1.0], dtype=np.float64)
    r_m1 = select_mp_leakage_pikl_action_np(p1, np.array([0.42]), np.zeros((3, 1)))
    assert r_m1.chosen_idx == 0 and r_m1.kl_div == 0.0 and r_m1.override_active is False
    rl_m1 = SafeAdaptKlLedger(total_kl_budget=0.04).allocate_and_consume(p1, np.array([12.0]))
    assert rl_m1.step_kl == 0.0 and np.array_equal(rl_m1.pi_out, p1)

    p_zp = np.array([0.0, 0.25, 0.0, 0.75, 0.0], dtype=np.float64)
    rl_zp = SafeAdaptKlLedger(total_kl_budget=0.04).allocate_and_consume(
        p_zp, np.array([1.0e300, 3.0, 1.0e300, 0.0, 1.0e300])
    )
    assert np.all(rl_zp.pi_out[[0, 2, 4]] == 0.0) and rl_zp.step_kl <= 0.04 + 1.0e-12
    assert math.isclose(float(np.sum(rl_zp.pi_out)), 1.0, abs_tol=1.0e-15)


def test_hostile_audit_regressions_p0_p1_p2() -> None:
    """Regression suite covering all Wave-129B P0, P1, and P2 hostile-audit findings."""
    # P0-1: skewed priors, huge tilts, wide dynamic range kl_cap (no NaN, no overshoot, tight root).
    for p_tiny in (1.0e-12, 1.0e-50, 1.0e-200):
        p0 = np.array([1.0 - p_tiny if p_tiny > 1.0e-16 else 1.0, p_tiny], dtype=np.float64)
        p0 /= float(np.sum(p0))
        for cap in (1.0e-100, 1.0e-20, 1.0e-6, 0.04, 1.0):
            r = select_mp_leakage_pikl_action_np(
                p0, np.array([0.0, 1.0e308]), pikl_lam=1.0e-100, kl_budget_step=cap
            )
            assert math.isfinite(r.kl_div) and 0.0 <= r.kl_div <= cap
            assert abs(r.kl_div - cap) <= 1.0e-10 * cap + 1.0e-150
            assert np.all(np.isfinite(r.pi_out)) and math.isclose(float(r.pi_out.sum()), 1.0)

    # P0-2: extreme tiny/huge prior_std fail closed cleanly under -W error (zero divide warnings).
    for bad_std in (1.0e-200, 1.0e-300, 1.0e200, 1.0e308, 1.5e154):
        with pytest.raises(ValueError):
            SafeLaplace3DFilter(prior_std=bad_std)

    # P1-1: boundary roots at default prior_std=0.75, tiny prior_std<=1e-7, huge prior_std>=100.
    for ps in (1.0e-10, 1.0e-7, 0.75, 100.0, 1.0e6, 1.0e140):
        flt = SafeLaplace3DFilter(prior_std=ps, damping=1.0)
        for p_b in (1.0e-15, 0.5, 1.0 - 1.0e-15):
            for y in (0, 1):
                flt.reset()
                u = flt.update_observation(0, 0, p_b, y)
                l0 = math.log(p_b) - math.log1p(-p_b)
                x = l0 + u.mu
                p_th = (
                    1.0 / (1.0 + math.exp(-x))
                    if x >= 0.0
                    else (math.exp(x) / (1.0 + math.exp(x)) if x > -745.0 else 0.0)
                )
                pr0 = 1.0 / (ps * ps)
                fv = pr0 * u.mu - (y - p_th)
                assert abs(fv) <= max(1.0e-13, 1.0e-11 * pr0 * abs(u.mu), 1.0e-11 * abs(y - p_th))
                if ps <= 1.0e-7 and p_b == 0.5:
                    assert abs(u.mu) > 0.0

    # P1-2: reject incumbent_idx pointing to a zero-prior action.
    with pytest.raises(ValueError):
        select_mp_leakage_pikl_action_np(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), incumbent_idx=0
        )

    # P1-3: reject non-finite leakage overflow even when leakage_eta == 0.0.
    with pytest.raises(ValueError):
        select_mp_leakage_pikl_action_np(
            np.array([0.5, 0.5]),
            np.array([0.0, 1.0]),
            np.array([[-1.0e308, 1.0e308], [0.0, 0.0], [0.0, 0.0]]),
            leakage_eta=0.0,
        )

    # P1-4: override_active agrees with actual policy shift at extreme pikl_lam (and a_max == 0).
    for q1 in (1.0, 1.0e-50):
        r_ext = select_mp_leakage_pikl_action_np(
            np.array([0.6, 0.4]), np.array([0.0, q1]), pikl_lam=1.0e308
        )
        assert r_ext.override_active is False and r_ext.eff_beta == 0.0 and r_ext.kl_div == 0.0
        np.testing.assert_array_equal(r_ext.pi_out, np.array([0.6, 0.4]))

    # P1-5: SafeAdaptKlLedger Neumaier sum strictly <= total_kl_budget with zero masking drift.
    for bt in (1.0e-12, 1.0e-6, 0.001):
        led = SafeAdaptKlLedger(total_kl_budget=bt, u_span=2.2)
        p_sk = np.array([1.0 - 1.0e-8, 1.0e-8], dtype=np.float64)
        for _ in range(120):
            rs = led.allocate_and_consume(p_sk, np.array([0.0, 50.0]), max_step_kl=bt / 37.0)
            assert led.total_kl_spent <= bt and rs.total_kl_spent == led.total_kl_spent
            assert led.pinsker_regret_bound <= led.max_pinsker_regret_bound
        assert led.is_exhausted

    # P1-6: tight relative spent-vs-budget check on tiny bt (rejects 10,000x over-budget).
    with pytest.raises(ValueError):
        safe_adapt_kl_ledger_step_np(
            np.array([0.5, 0.5]),
            np.array([0.0, 1.0]),
            budget_remaining=0.0,
            total_kl_spent=1.0e-16,
            total_kl_budget=1.0e-20,
        )

    # P2-1: stateless budget_remaining never increases when rem < bt - sp.
    r_dec = safe_adapt_kl_ledger_step_np(
        np.array([0.5, 0.5]),
        np.array([0.0, 5.0]),
        budget_remaining=0.01,
        total_kl_spent=0.0,
        total_kl_budget=0.04,
        max_step_kl=0.005,
    )
    assert r_dec.budget_remaining <= 0.01 - r_dec.step_kl + 1.0e-15

    # P2-2: reject sp + rem overflow and avoid 2 * bt overflow in Pinsker bound at bt = 1e308.
    with pytest.raises(ValueError):
        safe_adapt_kl_ledger_step_np(
            np.array([0.5, 0.5]),
            np.array([0.0, 1.0]),
            budget_remaining=1.0e308,
            total_kl_spent=1.0e308,
        )
    led_big = SafeAdaptKlLedger(total_kl_budget=1.0e308, u_span=2.2)
    assert math.isfinite(led_big.max_pinsker_regret_bound)

    # P2-3: huge Python int (10**400) raises ValueError instead of OverflowError.
    with pytest.raises(ValueError):
        SafeAdaptKlLedger(total_kl_budget=10**400)  # type: ignore[arg-type]

    # P2-4: mixed bool Python lists/tuples/nested arrays rejected with TypeError.
    with pytest.raises(TypeError):
        select_mp_leakage_pikl_action_np([0.5, True], [0.0, 1.0])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        select_mp_leakage_pikl_action_np(
            [0.5, 0.5],
            [0.0, 1.0],
            [[0.0, False], [0.0, 0.0], [0.0, 0.0]],  # type: ignore[arg-type]
        )
    with pytest.raises(TypeError):
        safe_adapt_kl_ledger_step_np((0.5, True), [0.0, 1.0], budget_remaining=0.01)  # type: ignore[arg-type]
