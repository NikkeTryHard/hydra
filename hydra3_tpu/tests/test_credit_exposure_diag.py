"""Fast CPU-only unit tests for Hydra3 v8 Report #8 §§1.4 & 1.6 diagnostics.

Pure FP64 NumPy test suite verifying zero JAX/GPU/TPU import, active-learner exposure
dilution arithmetic & predictable weights, exact variable-trace GAE missing-credit
identity, exact PBRS trace invariance, cluster-robust auditing, and boundary/overflow guards.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "hydra3_tpu" / "credit_exposure_diag.py"

if TYPE_CHECKING:
    from hydra3_tpu.credit_exposure_diag import (
        compute_learner_exposure_ledger,
        compute_predictable_exposure_weights,
        exact_gae_missing_credit_np,
        slice_missing_credit_gradient_audit,
        theoretical_equal_rate_exposure,
        verify_pbrs_gae_invariance_np,
    )
else:
    _spec = importlib.util.spec_from_file_location("hydra3_tpu_credit_exposure_diag", _MODULE_PATH)
    assert _spec is not None and _spec.loader is not None
    _mod = importlib.util.module_from_spec(_spec)
    sys.modules[_spec.name] = _mod
    _spec.loader.exec_module(_mod)
    compute_learner_exposure_ledger = _mod.compute_learner_exposure_ledger
    compute_predictable_exposure_weights = _mod.compute_predictable_exposure_weights
    exact_gae_missing_credit_np = _mod.exact_gae_missing_credit_np
    slice_missing_credit_gradient_audit = _mod.slice_missing_credit_gradient_audit
    theoretical_equal_rate_exposure = _mod.theoretical_equal_rate_exposure
    verify_pbrs_gae_invariance_np = _mod.verify_pbrs_gae_invariance_np


def _build_all_seat_rollout(
    table_counts: tuple[int, int, int, int],
    *,
    steps_per_seat: int = 20,
    forced_stride: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 4-seat rollout rows for `(4v0, 3v1, 2v2, 1v3)` table counts."""
    tts, masks = [], []
    for tid, (nt, nl) in enumerate(zip(table_counts, (4, 3, 2, 1))):
        if nt == 0:
            continue
        tts.append(np.full(nt * 4 * steps_per_seat, tid, dtype=np.int64))
        act = np.tile(np.repeat(np.arange(4), steps_per_seat), nt) < nl
        if forced_stride is not None:
            act &= (np.tile(np.arange(steps_per_seat), 4 * nt) % forced_stride) != 0
        masks.append(act)
    return np.concatenate(tts), np.concatenate(masks)


def _naive_explicit_rhs(
    errs: np.ndarray, lams: np.ndarray, gams: np.ndarray, dones: np.ndarray | None = None
) -> np.ndarray:
    """Independent O(T^2) reference evaluation of the Report #8 §1.6 RHS double sum."""
    n = errs.size
    out = np.zeros(n, dtype=np.float64)
    dm = np.zeros(n, dtype=np.bool_) if dones is None else dones
    for t in range(n):
        if dm[t]:
            continue
        acc = 0.0
        for j in range(t + 1, n):
            if np.any(dm[t:j]):
                break
            lp = float(np.prod(lams[t : j - 1])) if (j - 1 > t) else 1.0
            acc += float(np.prod(gams[t:j])) * lp * (1.0 - float(lams[j - 1])) * float(errs[j])
        out[t] = acc
    return out


def test_exposure_ledger_matches_report8_dilution_and_predictable_weights() -> None:
    """Reproduce Report #8 §1.4 dilution (8.6%, 13.2%) and exact predictable 25.0% solo mass."""
    src_p = Path(__file__).resolve().parents[1] / "hydra3_tpu" / "credit_exposure_diag.py"
    tree = ast.parse(src_p.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not a.name.startswith("jax") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("jax")

    # Case 1: Order 4 nominal 50 / 16.7 / 8.3 / 25 -> exact 3/35 (~8.571% ~ 8.6%) solo mass.
    p_ord4 = np.array([0.50, 1.0 / 6.0, 1.0 / 12.0, 0.25], dtype=np.float64)
    assert theoretical_equal_rate_exposure(p_ord4)[3] == pytest.approx(3.0 / 35.0, abs=1e-14)
    assert (
        round(float(theoretical_equal_rate_exposure([0.50, 0.167, 0.083, 0.25])[3]) * 100.0, 1)
        == 8.6
    )
    tt1, mask1 = _build_all_seat_rollout((60, 20, 10, 30), steps_per_seat=25, forced_stride=5)
    led1 = compute_learner_exposure_ledger(tt1, mask1, all_seat_rows=True)
    assert float(led1.row_share[3]) == pytest.approx(3.0 / 35.0, abs=1e-14)
    assert led1.solo_pg_share == pytest.approx(3.0 / 35.0, abs=1e-14)
    assert led1.theoretical_solo_share == pytest.approx(3.0 / 35.0, abs=1e-14)
    assert abs(led1.solo_pg_vs_theoretical_delta) <= 1e-14 and led1.max_pg_reg_share_gap == 0.0

    # Case 2: Proposed 50 / 0 / 15 / 35 -> exact 7/53 (~13.208% ~ 13.2%) solo mass.
    p_prop = np.array([0.50, 0.0, 0.15, 0.35], dtype=np.float64)
    tt2, mask2 = _build_all_seat_rollout((50, 0, 15, 35), steps_per_seat=20)
    led2 = compute_learner_exposure_ledger(tt2, mask2, all_seat_rows=True)
    assert float(led2.row_share[3]) == pytest.approx(7.0 / 53.0, abs=1e-14)
    assert led2.theoretical_solo_share == pytest.approx(7.0 / 53.0, abs=1e-14)
    assert round(led2.solo_pg_share * 100.0, 1) == 13.2

    # P1-2 regression: learner-only rows with forced/padding active_mask=False must NOT double-dilute.
    tt_learn = np.concatenate([np.full(2000, 0), np.full(300, 2), np.full(350, 3)])
    mask_learn = np.ones(tt_learn.size, dtype=np.bool_)
    mask_learn[::5] = False  # 20% forced/padding steps uniformly across learner-only rows
    led_learn = compute_learner_exposure_ledger(tt_learn, mask_learn)
    assert np.allclose(led_learn.ref_table_probs, p_prop, atol=1e-14)
    assert led_learn.theoretical_solo_share == pytest.approx(7.0 / 53.0, abs=1e-14)
    assert led_learn.solo_pg_share == pytest.approx(7.0 / 53.0, abs=1e-14)

    # Predictable weights achieving exact 25.0% solo PG & reg mass with unit expected row weight.
    target = np.array([0.65, 0.0, 0.10, 0.25], dtype=np.float64)
    w_type = compute_predictable_exposure_weights(p_prop, target)
    assert w_type[1] == 0.0
    assert float(np.dot(theoretical_equal_rate_exposure(p_prop), w_type)) == pytest.approx(
        1.0, abs=1e-14
    )
    row_w = w_type[tt2]
    led2_w = compute_learner_exposure_ledger(
        tt2, mask2, pg_weights=row_w, reg_weights=row_w, table_probs=p_prop, all_seat_rows=True
    )
    assert np.allclose(led2_w.pg_share, target, atol=1e-14)
    assert np.allclose(led2_w.reg_share, target, atol=1e-14)
    assert (
        led2_w.solo_pg_share == pytest.approx(0.25, abs=1e-14)
        and led2_w.max_pg_reg_share_gap <= 1e-15
    )

    # Zero future-length dependence across wildly different realized episode lengths (8 vs 140).
    rng = np.random.default_rng(1408)
    rates = np.array([1.15, 1.0, 0.95, 0.85], dtype=np.float64)
    w_pred = compute_predictable_exposure_weights(
        p_prop, [0.68, 0.0, 0.10, 0.22], decision_rates=rates
    )
    assert np.all(w_pred[np.full(8, 3, dtype=np.int64)] == w_pred[3])
    assert np.all(w_pred[np.full(140, 3, dtype=np.int64)] == w_pred[3])
    tbl_t = rng.choice(4, size=4000, p=p_prop)
    tt_var = np.repeat(tbl_t, rng.poisson(lam=40.0 * rates[tbl_t] * np.array([4, 3, 2, 1])[tbl_t]))
    led_v = compute_learner_exposure_ledger(
        tt_var,
        np.ones(tt_var.size, dtype=np.bool_),
        pg_weights=w_pred[tt_var],
        reg_weights=w_pred[tt_var],
        table_probs=p_prop,
    )
    assert (
        led_v.solo_pg_share == pytest.approx(0.22, abs=0.005)
        and led_v.max_pg_reg_share_gap <= 1e-15
    )


def test_exact_gae_missing_credit_identity_constant_and_variable_trace() -> None:
    """Verify max |LHS - RHS| <= 1e-12 across constant, variable-clock, discounted, T=1, and lam=1."""
    rng = np.random.default_rng(1601)
    n = 64
    rewards, values = rng.normal(0.0, 0.4, size=n), rng.normal(0.1, 0.8, size=n)
    rewards[-1] += 2.5

    # Constant lambda = 0.98, undiscounted gamma = 1.0.
    res_c = exact_gae_missing_credit_np(rewards, values, lambdas=0.98)
    rhs_c = _naive_explicit_rhs(res_c.critic_errors, np.full(n, 0.98), np.ones(n))
    assert (
        res_c.max_identity_err <= 1e-12
        and float(np.max(np.abs(res_c.residual_lhs - rhs_c))) <= 1e-12
    )

    # Variable Hydra3 within-round (0.98) vs inter-round (0.85) trace clock + gamma = 0.99.
    lam_var = np.full(n, 0.98, dtype=np.float64)
    lam_var[np.array([7, 15, 23, 31, 39, 47, 55])] = 0.85
    res_v = exact_gae_missing_credit_np(rewards, values, lambdas=lam_var, gammas=0.99)
    rhs_v = _naive_explicit_rhs(res_v.critic_errors, lam_var, np.full(n, 0.99))
    assert (
        res_v.max_identity_err <= 1e-12
        and float(np.max(np.abs(res_v.residual_lhs - rhs_v))) <= 1e-12
    )

    # Variable gammas[t] & lambdas[t] including hard cuts (lambda = 0.0).
    lam_mix, gam_mix = rng.uniform(0.6, 0.99, size=n), rng.uniform(0.95, 1.0, size=n)
    lam_mix[[10, 30, 50]] = 0.0
    res_m = exact_gae_missing_credit_np(rewards, values, lambdas=lam_mix, gammas=gam_mix)
    rhs_m = _naive_explicit_rhs(res_m.critic_errors, lam_mix, gam_mix)
    assert (
        res_m.max_identity_err <= 1e-12
        and float(np.max(np.abs(res_m.residual_lhs - rhs_m))) <= 1e-12
    )

    # lambda = 1.0 -> missing_credit == 0 identically; lambda = 0.0 -> pure TD(0).
    res_1 = exact_gae_missing_credit_np(rewards, values, lambdas=1.0, gammas=0.99)
    assert (
        float(np.max(np.abs(res_1.residual_lhs))) <= 1e-14
        and float(np.max(np.abs(res_1.residual_rhs))) == 0.0
    )
    res_0 = exact_gae_missing_credit_np(rewards, values, lambdas=0.0, gammas=gam_mix)
    exp_td0 = np.concatenate([gam_mix[:-1] * res_0.critic_errors[1:], [0.0]])
    assert float(np.max(np.abs(res_0.residual_lhs - exp_td0))) <= 1e-13

    # Multi-episode boundaries + common-bootstrap truncation + T=1 + consecutive episode_done=True.
    dones = np.zeros(n, dtype=np.bool_)
    dones[[19, 41]] = True
    res_b = exact_gae_missing_credit_np(
        rewards,
        values,
        lambdas=lam_var,
        gammas=gam_mix,
        episode_done=dones,
        bootstrap_value=1.35,
        allow_common_bootstrap=True,
    )
    rhs_b = _naive_explicit_rhs(res_b.critic_errors, lam_var, gam_mix, dones)
    assert res_b.used_common_bootstrap and res_b.max_identity_err <= 1e-12
    assert float(np.max(np.abs(res_b.residual_lhs - rhs_b))) <= 1e-12

    r_t1 = exact_gae_missing_credit_np([1.5], [0.4], 0.95, 0.99)
    assert r_t1.max_identity_err == 0.0 and float(r_t1.gae_advantages[0]) == pytest.approx(1.1)
    r_t1_b = exact_gae_missing_credit_np(
        [1.5],
        [0.4],
        0.95,
        0.5,
        episode_done=False,
        bootstrap_value=2.0,
        allow_common_bootstrap=True,
    )
    assert r_t1_b.max_identity_err == 0.0 and float(r_t1_b.returns[0]) == pytest.approx(2.5)
    r_consec = exact_gae_missing_credit_np(
        [1.0, 2.0, 3.0], [0.5, 0.5, 0.5], 0.95, episode_done=[True, True, True]
    )
    assert r_consec.max_identity_err == 0.0 and np.allclose(r_consec.residual_lhs, 0.0)


def test_pbrs_exact_gae_trace_invariance() -> None:
    """Verify Report #8 §1.6 exact PBRS invariance, multi-episode isolation, and tol/phi[T] guards."""
    rng = np.random.default_rng(1602)
    n = 72
    t_grid = np.linspace(0.0, 4.0 * np.pi, n, dtype=np.float64)
    rewards, values = rng.normal(0.0, 0.5, size=n), rng.normal(0.0, 1.2, size=n)
    phi_nl = 3.5 * np.sin(t_grid) + 1.8 * np.tanh(0.3 * (t_grid - 6.0)) - 0.05 * (t_grid**2)
    lam_var = np.full(n, 0.98, dtype=np.float64)
    lam_var[np.arange(8, n, 9)] = 0.85
    gam_var = rng.uniform(0.96, 1.0, size=n)

    for phi_in in (phi_nl, np.concatenate([phi_nl, [0.0]])):
        for lam_in, gam_in in (
            (0.98, None),
            (lam_var, 0.99),
            (lam_var, gam_var),
            (0.0, gam_var),
            (1.0, gam_var),
        ):
            inv = verify_pbrs_gae_invariance_np(rewards, values, phi_in, lam_in, gam_in)
            assert inv.is_invariant and inv.max_abs_td_diff <= 1e-12
            assert inv.max_abs_adv_diff <= 1e-12 and inv.max_abs_missing_credit_diff <= 1e-12

    # Completed multi-episode PBRS: zero cross-episode phi[t+1] leak across episode boundaries.
    dones_done = np.zeros(n, dtype=np.bool_)
    dones_done[[23, 47, n - 1]] = True
    phi_ep2_shift = phi_nl.copy()
    phi_ep2_shift[24:48] += 100.0
    inv_ep1 = verify_pbrs_gae_invariance_np(
        rewards, values, phi_nl, lam_var, gam_var, episode_done=dones_done
    )
    inv_ep2 = verify_pbrs_gae_invariance_np(
        rewards, values, phi_ep2_shift, lam_var, gam_var, episode_done=dones_done
    )
    assert inv_ep1.is_invariant and inv_ep2.is_invariant
    assert float(np.max(np.abs(inv_ep1.adv_pbrs[:24] - inv_ep2.adv_pbrs[:24]))) <= 1e-12

    # Common-bootstrap truncated PBRS with non-zero phi[T], plus T=1 PBRS.
    dones_trunc = np.zeros(n, dtype=np.bool_)
    dones_trunc[[23, 47]] = True
    phi_ext = np.concatenate([phi_nl, [2.75]])
    inv_b = verify_pbrs_gae_invariance_np(
        rewards,
        values,
        phi_ext,
        lam_var,
        gam_var,
        episode_done=dones_trunc,
        bootstrap_value=-0.8,
        allow_common_bootstrap=True,
    )
    assert inv_b.is_invariant and inv_b.max_abs_td_diff <= 1e-12 and inv_b.max_abs_adv_diff <= 1e-12
    assert verify_pbrs_gae_invariance_np([1.0], [0.2], [5.0], 0.95, 0.99).is_invariant

    # P1-3 & P2-7: tight tol rejects phi[T] = 5e-13 on completed episode and checks td_d <= tol.
    with pytest.raises(ValueError, match=r"phi\[T\] == 0\.0"):
        verify_pbrs_gae_invariance_np(rewards, values, phi_ext, lam_var, gam_var)
    phi_tiny_t = np.concatenate([phi_nl, [5.0e-13]])
    with pytest.raises(ValueError, match=r"phi\[T\] == 0\.0"):
        verify_pbrs_gae_invariance_np(rewards, values, phi_tiny_t, lam_var, gam_var, tol=1.0e-14)
    # tol=0.0 catches FP64 rounding on large phi (td_d > 0 -> is_invariant must be False).
    inv_zero_tol = verify_pbrs_gae_invariance_np(rewards, values, phi_nl * 1e6, 0.98, 0.99, tol=0.0)
    assert inv_zero_tol.max_abs_td_diff > 0.0 and inv_zero_tol.is_invariant is False


def test_missing_credit_gradient_audit_detects_east_solo_opposition() -> None:
    """Detect East_solo delayed-credit opposition vs unbiased South_self with cluster SEs."""
    rng = np.random.default_rng(20261227)
    d, n_eps, t_east, t_south = 8, 80, 10, 18
    t_ep = t_east + t_south
    lam_ep = np.full(t_ep, 0.90, dtype=np.float64)
    lam_ep[t_east - 1] = 0.75
    d_star = np.array([0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    d_self = np.array([0.0, 0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    sc_l, adv_l, miss_l, sl_l, cl_l = [], [], [], [], []
    ep_id = 0

    for _ in range(n_eps):
        push = float(rng.choice([-1.0, 1.0]))
        sc = rng.normal(0.0, 0.35, size=(t_ep, d))
        sc[:t_east] += 0.9 * push * d_star[None, :]
        sc[t_east:] += rng.normal(0.0, 0.3, size=(t_south, 1)) * d_star[None, :]
        r, v = np.zeros(t_ep), np.zeros(t_ep)
        r[t_east - 1], r[-1] = (
            0.60 * push + rng.normal(0.0, 0.15),
            -1.70 * push + rng.normal(0.0, 0.75),
        )
        v[:t_east], v[t_east:] = 0.10 * push, 0.90 * push + rng.normal(0.0, 0.15, size=t_south)
        res = exact_gae_missing_credit_np(r, v, lambdas=lam_ep, episode_done=True)
        assert res.max_identity_err <= 1e-12
        sc_l.append(sc)
        adv_l.append(res.gae_advantages)
        miss_l.append(res.residual_lhs)
        sl_l.append(np.concatenate([np.zeros(t_east, np.int64), np.ones(t_south, np.int64)]))
        cl_l.append(np.full(t_ep, ep_id, dtype=np.int64))
        ep_id += 1

    for _ in range(n_eps):
        acts = rng.choice([-1.0, 1.0], size=t_south)
        sc = rng.normal(0.0, 0.35, size=(t_ep, d))
        sc[t_east:] += 0.85 * acts[:, None] * d_self[None, :]
        r = np.zeros(t_ep)
        r[t_east:] = 0.45 * acts + rng.normal(0.0, 0.25, size=t_south)
        res = exact_gae_missing_credit_np(
            r, rng.normal(0.0, 0.15, size=t_ep), lambdas=lam_ep, episode_done=True
        )
        assert res.max_identity_err <= 1e-12
        sc_l.append(sc)
        adv_l.append(res.gae_advantages)
        miss_l.append(res.residual_lhs)
        sl_l.append(np.concatenate([np.full(t_east, 2, np.int64), np.full(t_south, 3, np.int64)]))
        cl_l.append(np.full(t_ep, ep_id, dtype=np.int64))
        ep_id += 1

    sc_cat, adv_cat, miss_cat = np.vstack(sc_l), np.concatenate(adv_l), np.concatenate(miss_l)
    sl_cat, cl_cat = np.concatenate(sl_l), np.concatenate(cl_l)
    audit = slice_missing_credit_gradient_audit(
        sc_cat, adv_cat, miss_cat, sl_cat, num_slices=4, cluster_ids=cl_cat
    )
    assert np.allclose(audit.g_full, audit.g_gae + audit.g_miss, atol=1e-14)
    assert (
        audit.cosine[0] < -0.5 and abs(audit.cosine_z[0]) > 3.0 and abs(audit.alignment_z[0]) > 3.0
    )
    assert audit.rel_mag[0] > 0.5
    assert audit.rel_mag[3] < 0.20 and abs(audit.alignment_z[3]) < 2.5
    assert abs(audit.signed_proj[3]) < 0.20 * float(np.linalg.norm(audit.g_gae[3]))

    ep_miss = np.array(
        [np.mean(sc_l[k][:t_east] * miss_l[k][:t_east, None], axis=0) for k in range(n_eps)]
    )
    assert np.allclose(
        audit.g_miss_se[0], np.std(ep_miss, axis=0, ddof=1) / np.sqrt(float(n_eps)), atol=1e-13
    )
    audit_iid = slice_missing_credit_gradient_audit(sc_cat, adv_cat, miss_cat, sl_cat, num_slices=4)
    assert audit.signed_proj_se[0] > 1.5 * audit_iid.signed_proj_se[0]
    assert audit.g_miss_se[0, 0] > 1.5 * audit_iid.g_miss_se[0, 0]


def test_audit_sandwich_fd_collinearity_overflow_and_fail_closed() -> None:
    """Verify unequal-cluster FD sandwich, collinear z=nan, 1e155/1e307 scaling, and fail-closed guards."""
    rng = np.random.default_rng(12304)
    # 1. Unequal cluster sizes + non-uniform weights vs central finite-difference cluster sandwich.
    cl_sizes = [3, 7, 2, 11, 5, 8, 4, 9]
    cids = np.repeat(np.arange(len(cl_sizes), dtype=np.int64), cl_sizes)
    n, d = cids.size, 4
    sc = rng.normal(0.5, 1.0, size=(n, d))
    adv, miss = rng.normal(0.6, 0.7, size=n), rng.normal(-0.4, 0.8, size=n)
    w = rng.uniform(0.2, 3.5, size=n)
    au = slice_missing_credit_gradient_audit(
        sc, adv, miss, np.zeros(n, np.int64), cluster_ids=cids, weights=w
    )

    nc = len(cl_sizes)
    dof = float(nc) / float(nc - 1)
    h = 1.0e-6

    def _eval_t(t_vec: np.ndarray) -> tuple[float, float, float]:
        wt = w * t_vec[cids]
        wt_sum = float(np.sum(wt))
        gu = np.sum((wt * adv)[:, None] * sc, axis=0) / wt_sum
        gv = np.sum((wt * miss)[:, None] * sc, axis=0) / wt_sum
        ru, rv = float(np.linalg.norm(gu)), float(np.linalg.norm(gv))
        return float(np.dot(gu, gv) / (ru * rv)), rv / ru, float(np.dot(gu, gv) / ru)

    j_fd = np.zeros((nc, 3), dtype=np.float64)
    ones = np.ones(nc, dtype=np.float64)
    for c in range(nc):
        tp, tm = ones.copy(), ones.copy()
        tp[c] += h
        tm[c] -= h
        j_fd[c] = (np.array(_eval_t(tp)) - np.array(_eval_t(tm))) / (2.0 * h)
    fd_ses = np.sqrt(dof * np.sum(j_fd * j_fd, axis=0))
    assert au.cosine_se[0] == pytest.approx(fd_ses[0], rel=1e-7, abs=1e-10)
    assert au.rel_mag_se[0] == pytest.approx(fd_ses[1], rel=1e-7, abs=1e-10)
    assert au.signed_proj_se[0] == pytest.approx(fd_ses[2], rel=1e-7, abs=1e-10)

    # 2. P1-4: Exact collinearity (miss = -2.5 * adv) -> cos_z == nan (no 1e16 dust).
    au_col = slice_missing_credit_gradient_audit(
        sc, adv, -2.5 * adv, np.zeros(n, np.int64), cluster_ids=cids, weights=w
    )
    assert au_col.cosine[0] == pytest.approx(-1.0, abs=1e-14) and np.isnan(au_col.cosine_z[0])
    # Identical per-cluster gradients with unequal cluster sizes -> both cos_z and alignment_z == nan.
    sc_const = np.tile(np.array([1.0, 2.0, -0.5, 0.25]), (n, 1))
    au_eq = slice_missing_credit_gradient_audit(
        sc_const, np.ones(n), np.full(n, -0.7), np.zeros(n, np.int64), cluster_ids=cids
    )
    assert np.isnan(au_eq.alignment_z[0]) and np.isnan(au_eq.cosine_z[0])

    # 3. P1-5: Extreme scales 1e155 / 1e307 overflow-proof (zero warnings under -W error).
    au_big = slice_missing_credit_gradient_audit(
        sc * 1.0e155, adv, miss, np.zeros(n, np.int64), cluster_ids=cids, weights=w * 1.0e306
    )
    assert au_big.cosine[0] == pytest.approx(au.cosine[0], rel=1e-12)
    assert au_big.cosine_se[0] == pytest.approx(au.cosine_se[0], rel=1e-12)
    assert au_big.rel_mag_se[0] == pytest.approx(au.rel_mag_se[0], rel=1e-12)
    assert au_big.alignment_z[0] == pytest.approx(au.alignment_z[0], rel=1e-12)
    au_307 = slice_missing_credit_gradient_audit(
        sc * 1.0e306, adv * 0.1, miss * 0.1, np.zeros(n, np.int64), cluster_ids=cids, weights=w
    )
    assert au_307.cosine[0] == pytest.approx(au.cosine[0], rel=1e-12)
    assert au_307.alignment_z[0] == pytest.approx(au.alignment_z[0], rel=1e-12)
    assert np.allclose(
        theoretical_equal_rate_exposure(
            [0.5, 0.5], learner_seats=[2e307, 1e307], decision_rates=[1e307, 1e307]
        ),
        [2.0 / 3.0, 1.0 / 3.0],
    )
    led_307 = compute_learner_exposure_ledger(
        [0, 3], [True, True], pg_weights=[1e307, 3e307], reg_weights=[1e307, 3e307]
    )
    assert led_307.solo_pg_share == pytest.approx(0.75, abs=1e-14)
    with pytest.raises(ValueError, match="overflowed"):
        compute_predictable_exposure_weights([0.5, 0.5], [0.5, 0.5], decision_rates=[1.0, 1e-315])

    # 4. P2-10 slice boundary regimes: empty slice, 1 cluster, g_gae==0, g_miss==0, d=1, int64.min cids.
    c_ext = np.array([np.iinfo(np.int64).min, -7, 42, np.iinfo(np.int64).max], dtype=np.int64)
    au_bnd = slice_missing_credit_gradient_audit(
        np.array([[1.0], [2.0], [1.0], [-1.0]]),
        np.array([1.0, 1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0, 1, 2, 2]),
        num_slices=4,
        cluster_ids=c_ext,
    )
    assert au_bnd.num_clusters[3] == 0.0 and np.isnan(au_bnd.cosine[3])
    assert au_bnd.num_clusters[0] == 1.0 and np.isnan(au_bnd.g_gae_se[0, 0])
    assert np.isnan(au_bnd.cosine[2]) and np.isnan(au_bnd.rel_mag[2])  # g_gae == 0 on slice 2
    # Also verify g_miss == 0 with zero variance vs canceling clusters (proj_se > 0, align_z == 0).
    au_gm0 = slice_missing_credit_gradient_audit(
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.array([1.0, 1.0]),
        np.array([1.0, -1.0]),
        np.zeros(2, np.int64),
    )
    assert np.isnan(au_gm0.cosine[0]) and au_gm0.rel_mag[0] == 0.0
    assert (
        au_gm0.signed_proj_se[0] == pytest.approx(1.0, abs=1e-14) and au_gm0.alignment_z[0] == 0.0
    )
    au_gm0z = slice_missing_credit_gradient_audit(
        np.array([[1.0, 0.0], [1.0, 0.0]]),
        np.array([1.0, 1.0]),
        np.array([0.0, 0.0]),
        np.zeros(2, np.int64),
    )
    assert au_gm0z.signed_proj_se[0] == 0.0 and np.isnan(au_gm0z.alignment_z[0])
    au_d1 = slice_missing_credit_gradient_audit(
        np.array([[1.0], [2.0], [1.5], [0.5]]),
        np.array([1.0, 1.2, 0.8, 1.1]),
        np.array([-0.5, -0.9, -0.4, -0.7]),
        np.zeros(4, np.int64),
        cluster_ids=c_ext,
    )
    assert np.isnan(au_d1.cosine_z[0]) and math.isfinite(float(au_d1.alignment_z[0]))

    # 5. All fail-closed validation checks (P1-1, P2-6, P2-8, P2-9, P2-10).
    r_ok, v_ok = np.array([0.1, 0.2, 0.3]), np.array([0.2, 0.1, 0.0])
    for bad_s in ([4, 3, 2, 0], [4, 3, 2, -1]):
        with pytest.raises(ValueError, match="strictly positive"):
            compute_learner_exposure_ledger([0, 1, 2, 3], [True] * 4, learner_seats=bad_s)
    with pytest.raises(ValueError, match="zero-exposure"):
        compute_predictable_exposure_weights([0.5, 0.0, 0.15, 0.35], [0.55, 0.10, 0.10, 0.25])
    with pytest.raises(ValueError, match="active_mask"):
        compute_learner_exposure_ledger([0, 3], [False, False])
    with pytest.raises(ValueError, match="must lie in"):
        compute_learner_exposure_ledger([0, 4], [True, True], num_types=4)
    with pytest.raises(ValueError, match="strictly positive"):
        compute_learner_exposure_ledger([0, 3], [True, False], pg_weights=[0.0, 1.0])
    with pytest.raises(ValueError, match="strictly positive"):
        compute_learner_exposure_ledger([0, 3], [True, True], reg_weights=[0.0, 0.0])
    with pytest.raises(ValueError, match="simplex"):
        theoretical_equal_rate_exposure([0.5, 0.5, 0.5, 0.5])
    with pytest.raises(ValueError, match="not bool"):
        slice_missing_credit_gradient_audit(
            [[True, 1.0], [2.0, 3.0]], [1.0, 1.0], [1.0, 1.0], [0, 0]
        )
    with pytest.raises(ValueError, match="not bool"):
        exact_gae_missing_credit_np(deque([True, 1.0]), [0.0, 0.0], 0.95)
    with pytest.raises(ValueError, match="2D array"):
        slice_missing_credit_gradient_audit(np.ones(3), r_ok, v_ok, [0, 0, 0])
    with pytest.raises(ValueError, match="uint64"):
        slice_missing_credit_gradient_audit(
            np.ones((2, 2)),
            [1.0, 1.0],
            [1.0, 1.0],
            [0, 0],
            cluster_ids=np.array([0, 2**63], np.uint64),
        )
    for bad_done in (False, np.array([False, True, False])):
        with pytest.raises(ValueError, match="allow_common_bootstrap=True"):
            exact_gae_missing_credit_np(r_ok, v_ok, 0.98, episode_done=bad_done)
    for comp_done in (True, np.array([False, False, True])):
        with pytest.raises(ValueError, match="completed final episode"):
            exact_gae_missing_credit_np(
                r_ok, v_ok, 0.98, episode_done=comp_done, bootstrap_value=0.5
            )
    with pytest.raises(ValueError, match="allow_common_bootstrap=True"):
        exact_gae_missing_credit_np(r_ok, v_ok, 0.98, bootstrap_value=0.5)
    with pytest.raises(ValueError, match="1D bool"):
        exact_gae_missing_credit_np(r_ok, v_ok, 0.98, episode_done=np.array([0.0, 0.0, 1.0]))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must lie in"):
        exact_gae_missing_credit_np(r_ok, v_ok, -0.1)
    with pytest.raises(ValueError, match="finite"):
        exact_gae_missing_credit_np(r_ok, v_ok, np.array([0.9, np.nan, 0.9]))
    with pytest.raises(TypeError, match="real number"):
        exact_gae_missing_credit_np(r_ok, v_ok, 0.95, bootstrap_value="0.5")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real number"):
        verify_pbrs_gae_invariance_np(r_ok, v_ok, [0.0, 0.0, 0.0], 0.95, tol=1 + 2j)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        compute_learner_exposure_ledger([0, 3], [True, True], pg_weights=[1.0, -0.1])
