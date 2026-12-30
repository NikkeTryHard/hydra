"""Hostile-grade CPU pytest suite for Wave-137C HEB-Flow-SafeTilt opponent adapter."""

from __future__ import annotations

import ast
import math
import sys
import time
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from hydra3_v8.legacy.heb_flow_safetilt import (  # noqa: E402
    NUM_OPPONENT_SEATS,
    NUM_STYLE_CHANNELS,
    STYLE_CHANNEL_NAMES,
    HebFlowOpponentTracker,
    _bb_ll_channel,
    _seat_kl_eval,
    compute_heb_safetilt_np,
    fit_type2_mle_concentration_np,
)


def _bernoulli_kl_ref(p: float, p0: float) -> float:
    return p * math.log(p / p0) + (1.0 - p) * math.log((1.0 - p) / (1.0 - p0))


def test_ast_pure_numpy_and_lean212_contraction_mse_reduction() -> None:
    """AST zero-JAX/Torch/SciPy check + Lean #212 exact identity & 4x MSE cut at n=40, m=40."""
    tree = ast.parse(
        (_REPO_ROOT / "hydra3_v8" / "legacy" / "heb_flow_safetilt.py").read_text("utf-8")
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith(("jax", "torch", "scipy")) for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert not node.module.startswith(("jax", "torch", "scipy"))
    assert len(STYLE_CHANNEL_NAMES) == NUM_STYLE_CHANNELS == 4 and NUM_OPPONENT_SEATS == 3

    # Exact Lean #212 identity & contraction over 2,000 simulated 8-hand hanchans at n=40, m=40.
    rng = np.random.default_rng(13701)
    n_hanchans, n_opp, m_fixed = 2000, 40, 40.0
    p0_vec = np.array([0.28, 0.22, 0.35, 0.18], dtype=np.float64)
    mse_raw_acc, mse_shrunk_acc = 0.0, 0.0
    for _ in range(n_hanchans):
        trk = HebFlowOpponentTracker(gamma=1.0)
        counts = rng.binomial(n_opp, p0_vec)
        for c in range(NUM_STYLE_CHANNELS):
            k_c = int(counts[c])
            if k_c > 0:
                trk.observe(0, c, 1, float(p0_vec[c]), weight=float(k_c))
            if n_opp - k_c > 0:
                trk.observe(0, c, 0, float(p0_vec[c]), weight=float(n_opp - k_c))
        res = compute_heb_safetilt_np(trk, m_min=m_fixed, m_max=m_fixed, kl_cap_b=0.5)
        phat = counts / float(n_opp)
        gam_exp = n_opp / (n_opp + m_fixed)
        np.testing.assert_allclose(res.gamma_shrink[0], gam_exp, atol=1.0e-15)
        expected_ps = (1.0 - gam_exp) * p0_vec + gam_exp * phat
        np.testing.assert_allclose(res.p_shrunk[0], expected_ps, atol=1.0e-15)
        assert bool(
            np.all(
                (res.p_shrunk[0] >= np.minimum(p0_vec, phat) - 1.0e-15)
                & (res.p_shrunk[0] <= np.maximum(p0_vec, phat) + 1.0e-15)
            )
        )
        assert bool(
            np.all(np.abs(res.p_shrunk[0] - p0_vec) <= gam_exp * np.abs(phat - p0_vec) + 1.0e-15)
        )
        mse_raw_acc += float(np.mean((phat - p0_vec) ** 2))
        mse_shrunk_acc += float(np.mean((res.p_shrunk[0] - p0_vec) ** 2))

    # Exact theoretical factor: (n / (n + m))^2 = (40 / 80)^2 = 1/4 -> exact 4x MSE cut!
    assert math.isclose(mse_raw_acc / mse_shrunk_acc, 4.0, rel_tol=1.0e-12)


def test_blueprint_clone_null_shrinks_to_m_max_and_respects_kl_cap() -> None:
    """Blueprint / 3v1 clone null (k ~ Binom(40, p0)): m_hat -> m_max, tiny tilt, KL <= cap."""
    rng = np.random.default_rng(13702)
    p0_vec = np.array([0.28, 0.22, 0.35, 0.18], dtype=np.float64)
    m_hats, max_tilts, seat_kls = [], [], []
    for _ in range(400):
        trk = HebFlowOpponentTracker(gamma=1.0)
        for q in range(NUM_OPPONENT_SEATS):
            for c in range(NUM_STYLE_CHANNELS):
                k_c = int(rng.binomial(40, float(p0_vec[c])))
                if k_c > 0:
                    trk.observe(q, c, 1, float(p0_vec[c]), weight=float(k_c))
                if 40 - k_c > 0:
                    trk.observe(q, c, 0, float(p0_vec[c]), weight=float(40 - k_c))
        res = compute_heb_safetilt_np(trk, kl_cap_b=0.04, m_min=4.0, m_max=80.0, logit_clip=1.5)
        assert bool(np.all(res.seat_kl <= 0.04 + 1.0e-15))
        assert bool(np.all(np.abs(res.logit_tilt) <= 1.5 + 1.0e-15))
        m_hats.append(res.m_hat)
        max_tilts.append(float(np.max(np.abs(res.logit_tilt))))
        seat_kls.append(res.seat_kl)

    m_all = np.concatenate(m_hats)
    kl_all = np.concatenate(seat_kls)
    # Under blueprint null, median m_hat concentrates at m_max=80 and mean tilt/KL stay small.
    assert float(np.median(m_all)) >= 75.0
    assert float(np.mean(m_all >= 70.0)) > 0.60
    assert float(np.mean(max_tilts)) < 0.35
    assert float(np.mean(kl_all)) < 0.012
    assert float(np.max(kl_all)) <= 0.04 + 1.0e-15

    # Exact blueprint match (k == e) hits exact m_max with identically zero tilt and zero KL.
    trk_eq = HebFlowOpponentTracker(gamma=1.0)
    for c, p0 in enumerate(p0_vec):
        trk_eq.observe(0, c, 1, float(p0), weight=40.0 * float(p0))
        trk_eq.observe(0, c, 0, float(p0), weight=40.0 * (1.0 - float(p0)))
    r_eq = compute_heb_safetilt_np(trk_eq, kl_cap_b=0.04, m_min=4.0, m_max=80.0)
    assert float(r_eq.m_hat[0]) == pytest.approx(80.0, abs=1.0e-12)
    np.testing.assert_allclose(r_eq.logit_tilt[0], 0.0, atol=1.0e-14)
    assert float(r_eq.seat_kl[0]) == 0.0 and not bool(r_eq.kl_capped_mask[0])


def test_extreme_single_hanchan_styles_adapt_rapidly_under_kl_cap_and_latency() -> None:
    """Single hanchan (40-60 opps): 48% caller & 5% nit drop m_hat -> m_min under KL <= 0.04."""
    p0_vec = np.array([0.24, 0.20, 0.32, 0.16], dtype=np.float64)
    trk = HebFlowOpponentTracker(gamma=0.98)
    # Seat 0: hyper-aggressive caller/pusher (48% call, 35% riichi, 62% push, 38% fast meld).
    # Seat 1: tight 5% nit across channels.
    # Seat 2: balanced blueprint clone.
    p_aggro = np.array([0.48, 0.35, 0.62, 0.38], dtype=np.float64)
    p_nit = np.array([0.05, 0.05, 0.06, 0.04], dtype=np.float64)
    rng = np.random.default_rng(13703)
    for _ in range(55):
        for c in range(NUM_STYLE_CHANNELS):
            p0 = float(p0_vec[c])
            trk.observe(0, c, int(rng.random() < float(p_aggro[c])), p0)
            trk.observe(1, c, int(rng.random() < float(p_nit[c])), p0)
            trk.observe(2, c, int(rng.random() < p0), p0)

    res = compute_heb_safetilt_np(trk, kl_cap_b=0.04, m_min=4.0, m_max=80.0, logit_clip=1.5)
    # Extreme seats drop m_hat toward m_min while balanced seat stays shrunk near m_max.
    assert float(res.m_hat[0]) < 15.0 and float(res.m_hat[1]) < 15.0
    assert float(res.m_hat[2]) > 45.0
    # Correct tilt signs on every channel for hyper-caller (+) and nit (-).
    assert bool(np.all(res.logit_tilt[0] > 0.05))
    assert bool(np.all(res.logit_tilt[1] < -0.05))
    # Hard BoBW / SafeAdapt per-seat KL cap and logit clip strictly respected.
    assert bool(np.all(res.seat_kl <= 0.04 + 1.0e-15))
    assert bool(np.all(np.abs(res.logit_tilt) <= 1.5 + 1.0e-15))
    assert bool(res.kl_capped_mask[0]) and bool(res.kl_capped_mask[1])
    assert math.isclose(float(res.seat_kl[0]), 0.04, rel_tol=1.0e-9)
    assert math.isclose(float(res.seat_kl[1]), 0.04, rel_tol=1.0e-9)

    # M1 regression: p_tilted satisfies exact sum_c KL(Bern(p_tilted) || Bern(p0)) == seat_kl
    # BOTH when capped (kl_cap_b=0.04) AND when uncapped!
    for q in range(NUM_OPPONENT_SEATS):
        kl_tilted_ref = sum(
            _bernoulli_kl_ref(float(res.p_tilted[q, c]), float(res.p_blueprint[q, c]))
            for c in range(NUM_STYLE_CHANNELS)
        )
        assert math.isclose(float(res.seat_kl[q]), kl_tilted_ref, rel_tol=1.0e-11, abs_tol=1.0e-13)
    res_uncap = compute_heb_safetilt_np(trk, kl_cap_b=10.0, m_min=4.0, m_max=80.0, logit_clip=10.0)
    assert not bool(np.any(res_uncap.kl_capped_mask))
    np.testing.assert_allclose(res_uncap.p_tilted, res_uncap.p_shrunk, atol=1.0e-13)
    for q in range(NUM_OPPONENT_SEATS):
        kl_ref = sum(
            _bernoulli_kl_ref(float(res_uncap.p_shrunk[q, c]), float(res_uncap.p_blueprint[q, c]))
            for c in range(NUM_STYLE_CHANNELS)
        )
        assert math.isclose(float(res_uncap.seat_kl[q]), kl_ref, rel_tol=1.0e-11, abs_tol=1.0e-13)

    # Online latency check: < 0.5 ms per call (warm average over 200 calls).
    compute_heb_safetilt_np(trk)
    t0 = time.perf_counter()
    for _ in range(200):
        compute_heb_safetilt_np(trk)
    ms_per_call = 1000.0 * (time.perf_counter() - t0) / 200.0
    assert ms_per_call < 0.5, f"Expected < 0.5 ms/call, got {ms_per_call:.4f} ms"


def test_extreme_fp64_edge_cases_and_fail_closed_validation() -> None:
    """Verify n=0, p0 in {0, 1, 1e-12}, gamma=1/0.98, 1e308/longdouble, and bool/NaN/Inf."""
    # Fresh empty tracker (n=0 everywhere).
    trk0 = HebFlowOpponentTracker(gamma=1.0)
    r0 = compute_heb_safetilt_np(trk0, kl_cap_b=0.04, m_min=4.0, m_max=80.0)
    np.testing.assert_array_equal(r0.m_hat, np.full(3, 80.0))
    np.testing.assert_array_equal(r0.gamma_shrink, np.zeros((3, 4)))
    np.testing.assert_array_equal(r0.logit_tilt, np.zeros((3, 4)))
    np.testing.assert_array_equal(r0.seat_kl, np.zeros(3))
    assert not bool(np.any(r0.kl_capped_mask))

    # Degenerate p0 in {0, 1} and extreme tiny p0 = 1e-12 / 1 - 1e-12 (zero warnings under -W error).
    trk_e = HebFlowOpponentTracker(gamma=0.98)
    trk_e.observe(0, 0, True, 0.0)
    trk_e.observe(0, 1, False, 1.0)
    trk_e.observe(0, 2, 1, 1.0e-12, weight=10.0)
    trk_e.observe(0, 3, 0, 1.0 - 1.0e-12, weight=10.0)
    re = compute_heb_safetilt_np(trk_e, kl_cap_b=0.04, m_min=4.0, m_max=80.0, logit_clip=1.5)
    assert float(re.logit_tilt[0, 0]) == 0.0 and float(re.logit_tilt[0, 1]) == 0.0
    assert float(re.logit_tilt[0, 2]) > 0.0 and float(re.logit_tilt[0, 3]) < 0.0
    assert bool(np.all(np.isfinite(re.p_shrunk))) and bool(np.all(np.isfinite(re.seat_kl)))
    assert float(re.seat_kl[0]) <= 0.04 + 1.0e-15

    # kl_cap_b = 0.0 zeroes all tilts; logit_clip = 0.0 zeroes all tilts without flagging cap.
    r_cap0 = compute_heb_safetilt_np(trk_e, kl_cap_b=0.0)
    np.testing.assert_array_equal(r_cap0.logit_tilt, np.zeros((3, 4)))
    assert bool(r_cap0.kl_capped_mask[0]) and float(r_cap0.seat_kl[0]) == 0.0
    r_clip0 = compute_heb_safetilt_np(trk_e, kl_cap_b=0.04, logit_clip=0.0)
    np.testing.assert_array_equal(r_clip0.logit_tilt, np.zeros((3, 4)))
    assert not bool(np.any(r_clip0.kl_capped_mask))

    # Defensive copy and reset invariants.
    n_snap = trk_e.n
    n_snap[0, 0] = 999.0
    assert float(trk_e.n[0, 0]) == 1.0
    trk_e.reset()
    np.testing.assert_array_equal(trk_e.n, np.zeros((3, 4)))
    np.testing.assert_array_equal(trk_e.n_obs, np.zeros((3, 4), dtype=np.int64))

    # Huge n = 1e300 and huge m_max = 1e300 asymptotic paths + C1/C2/C3/M2/m1 audit regressions!
    m_huge_eq = fit_type2_mle_concentration_np(
        np.array([1.0e300]), np.array([0.25e300]), np.array([0.25e300]), m_min=4.0, m_max=80.0
    )
    m_huge_ext = fit_type2_mle_concentration_np(
        np.array([1.0e300]), np.array([0.80e300]), np.array([0.25e300]), m_min=4.0, m_max=80.0
    )
    assert math.isclose(m_huge_eq, 80.0, rel_tol=1.0e-6)
    assert math.isclose(m_huge_ext, 4.0, rel_tol=1.0e-6)
    m_big_m = fit_type2_mle_concentration_np(
        np.array([40.0]), np.array([10.0]), np.array([10.0]), m_min=4.0, m_max=1.0e300
    )
    assert math.isclose(m_big_m, 1.0e300, rel_tol=1.0e-6)

    # C1 regressions: 1e7 continuity, n=2e7 under-dispersed -> m_max, p0=5e-324 & k=n -> m_min.
    lp25, lq25 = math.log(0.25), math.log(0.75)
    v_below = _bb_ll_channel(2.0e7 - 1.0, 2.0e7, 5.0e6, 0.25, lp25, lq25)
    v_above = _bb_ll_channel(2.0e7 + 1.0, 2.0e7, 5.0e6, 0.25, lp25, lq25)
    assert abs(v_above - v_below) < 1.0e-6
    assert math.isclose(
        fit_type2_mle_concentration_np(
            np.array([2.0e7]), np.array([5.0e6]), np.array([5.0e6]), m_min=4.0, m_max=1.0e9
        ),
        1.0e9,
        rel_tol=1.0e-6,
    )
    assert math.isclose(
        fit_type2_mle_concentration_np(
            np.array([10.0]), np.array([10.0]), np.array([5.0e-323]), m_min=0.25, m_max=80.0
        ),
        0.25,
        rel_tol=1.0e-6,
    )
    # M2 regression: subnormal a = m * p0 underflow at m=0.5 has zero +745 discontinuity!
    lp_sub, lq_sub = math.log(5.0e-324), math.log1p(-5.0e-324)
    v_m05 = _bb_ll_channel(0.5, 10.0, 10.0, 5.0e-324, lp_sub, lq_sub)
    v_m10 = _bb_ll_channel(1.0, 10.0, 10.0, 5.0e-324, lp_sub, lq_sub)
    assert v_m05 > v_m10 and abs(v_m05 - v_m10) < 2.0

    # C2 regression: exact logaddexp KL at p0=5e-324, d=744.9/745.0 & kl_cap_b=600 uncapped!
    kl_7449 = _seat_kl_eval([(5.0e-324, 1.0, lp_sub, lq_sub, 744.9)], 1.0)
    kl_7450 = _seat_kl_eval([(5.0e-324, 1.0, lp_sub, lq_sub, 745.0)], 1.0)
    assert math.isclose(kl_7449, 455.6722272755, rel_tol=1.0e-10)
    assert math.isclose(kl_7450, 473.1329450259, rel_tol=1.0e-10)
    trk_sub = HebFlowOpponentTracker(gamma=1.0)
    trk_sub.observe(0, 0, 1, 5.0e-324, weight=10.0)
    r_sub600 = compute_heb_safetilt_np(trk_sub, kl_cap_b=600.0, logit_clip=1000.0)
    assert not bool(r_sub600.kl_capped_mask[0])
    assert math.isclose(float(r_sub600.seat_kl[0]), 531.144639, rel_tol=1.0e-6)
    r_sub04 = compute_heb_safetilt_np(trk_sub, kl_cap_b=0.04, logit_clip=1000.0)
    assert bool(r_sub04.kl_capped_mask[0]) and float(r_sub04.seat_kl[0]) <= 0.04 + 1.0e-15

    # C3 regression: interior peak m_hat ~ 49,180.9 found on wide [1e-4, 1e300] bracket!
    m_c3 = fit_type2_mle_concentration_np(
        np.array([1.0e6, 1.0e6]),
        np.array([2.52e5, 2.48e5]),
        np.array([2.5e5, 2.5e5]),
        m_min=1.0e-4,
        m_max=1.0e300,
    )
    assert math.isclose(m_c3, 49180.9, rel_tol=1.0e-3)

    # m1 regression: ultra-tiny kl_cap_b=1e-26 yields accurate non-zero tilt & exact seat_kl!
    trk_tiny = HebFlowOpponentTracker(gamma=1.0)
    trk_tiny.observe(0, 0, 1, 0.3, weight=20.0)
    trk_tiny.observe(0, 0, 0, 0.3, weight=20.0)
    r_tiny = compute_heb_safetilt_np(trk_tiny, kl_cap_b=1.0e-26)
    assert bool(r_tiny.kl_capped_mask[0]) and float(r_tiny.logit_tilt[0, 0]) > 0.0
    assert math.isclose(float(r_tiny.seat_kl[0]), 1.0e-26, rel_tol=1.0e-9)

    with pytest.raises(ValueError):
        fit_type2_mle_concentration_np(np.array([0.0]), np.array([1.0e-13]), np.array([0.0]))
    trk_big = HebFlowOpponentTracker(gamma=1.0)
    trk_big.observe(0, 0, 1, 0.25, weight=1.0e300)
    r_big = compute_heb_safetilt_np(trk_big)
    assert bool(np.all(np.isfinite(r_big.p_shrunk))) and float(r_big.seat_kl[0]) <= 0.04 + 1.0e-15

    # Atomic overflow rejection in observe() leaves tracker unchanged.
    trk_ovf = HebFlowOpponentTracker(gamma=1.0)
    trk_ovf.observe(0, 0, 1, 0.5, weight=1.0e308)
    with pytest.raises(ValueError):
        trk_ovf.observe(0, 0, 1, 0.5, weight=1.0e308)
    assert float(trk_ovf.n[0, 0]) == 1.0e308 and int(trk_ovf.n_obs[0, 0]) == 1

    # Strict fail-closed validation: bool/np.bool_/complex/NaN/Inf/longdouble("1e400")/out-of-range.
    with pytest.raises(TypeError):
        HebFlowOpponentTracker(gamma=True)  # type: ignore[arg-type]
    for bad_g in (0.0, -0.1, 1.01, math.nan, math.inf):
        with pytest.raises(ValueError):
            HebFlowOpponentTracker(gamma=bad_g)
    for bad_obs_t in (
        (True, 0, 1, 0.5),
        (0, np.bool_(False), 1, 0.5),
        (0, 0, 0.5, 0.5),
        (0, 0, 1, True),
    ):
        with pytest.raises(TypeError):
            trk0.observe(*bad_obs_t)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        trk0.observe(0, 0, 1, 0.5, weight=True)  # type: ignore[arg-type]
    for bad_obs_v in (
        (3, 0, 1, 0.5),
        (0, 4, 1, 0.5),
        (0, 0, 2, 0.5),
        (0, 0, 1, 1.1),
        (0, 0, 1, math.nan),
    ):
        with pytest.raises(ValueError):
            trk0.observe(*bad_obs_v)
    with pytest.raises(ValueError):
        trk0.observe(0, 0, 1, 0.5, weight=0.0)

    a1 = np.array([10.0])
    for bad_arr in (
        np.array([True]),
        np.array([1.0 + 0.0j]),
    ):
        with pytest.raises(TypeError):
            fit_type2_mle_concentration_np(bad_arr, a1, a1)
    for bad_val in (
        np.array([math.nan]),
        np.array([math.inf]),
        np.array([-1.0]),
        np.array([np.longdouble("1e400")]),
    ):
        with pytest.raises(ValueError):
            fit_type2_mle_concentration_np(bad_val, a1, a1)
    with pytest.raises(ValueError):
        fit_type2_mle_concentration_np(np.array([10.0]), np.array([11.0]), np.array([5.0]))
    with pytest.raises(ValueError):
        fit_type2_mle_concentration_np(a1, a1, a1, m_min=10.0, m_max=5.0)
    with pytest.raises(TypeError):
        compute_heb_safetilt_np("not_a_tracker")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        compute_heb_safetilt_np(trk0, kl_cap_b=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute_heb_safetilt_np(trk0, kl_cap_b=-1.0e-9)
    with pytest.raises(ValueError):
        compute_heb_safetilt_np(trk0, logit_clip=-0.1)
