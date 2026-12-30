"""Comprehensive unit and Monte Carlo tests for `hydra3_v8.rl_report4_diagnostics`.

Covers all five Deep Report #4 (Parts II-III) diagnostics and RL primitives backed by
Lean 4 Theorems 75-78 (`V8UnbiasedExplorationAndFlywheel.lean`).
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8.legacy.rl_report4_diagnostics import (  # noqa: E402
    ACTION_CHI_FIRST,
    ACTION_CHI_LAST,
    ACTION_OPEN_KAN,
    ACTION_PASS,
    ACTION_PON,
    ACTION_PON_RED,
    ACTION_RIICHI_DISCARD_FIRST,
    ACTION_RIICHI_LEGACY,
    ACTION_RIICHI_TSUMOGIRI,
    ACTION_RON,
    ACTION_SELF_KAN_FIRST,
    ACTION_TSUMO,
    ACTION_TSUMOGIRI,
    LogOddsRootProblem,
    apply_semantic_gate_logit_shift,
    compute_semantic_gate_metrics,
    compute_suffix_collision_census,
    compute_suffix_collision_census_sweep,
    compute_thm78_policy_improvement_certificate,
    decompose_gate_entropy,
    fit_log_odds_graph_regression,
    full_horizon_importance_weights,
    main,
    offpolicy_eval_and_grad,
    quantize_scores_zero_sum,
    sample_single_intervention_step,
    semantic_gate_advantage_and_grad,
    semantic_gate_log_odds_and_prob,
    simulate_selfplay_suffix_census,
    single_intervention_importance_weights,
    suffix_recombination_gradient_estimates,
    thm77_theoretical_variances,
)


def _exact_softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - float(np.max(z))
    e = np.exp(z)
    return e / float(np.sum(e))


def _exact_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64)
    pos = p > 0.0
    return float(-np.sum(p[pos] * np.log(p[pos])))


def _exact_binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-(p * math.log(p) + (1.0 - p) * math.log(1.0 - p)))


def test_semantic_gate_entropy_decomposition_and_mahcu_filtering() -> None:
    """Test 1: Exact `< 1e-12` entropy decomposition and MahCu action-ID turn filtering."""
    rng = np.random.default_rng(7601)
    k_max = 12
    # Construct 10 turns covering every MahCu turn category:
    # 0: Riichi gate (fused Riichi 87, 92, 124 + normal discards 0, 5, 71), near boundary p ~ 0.99
    # 1: Riichi gate (legacy Riichi 72 + normal discards 3, 14, 22), balanced p ~ 0.50
    # 2: Riichi gate (fused Riichi 100 + discards 1, 2 + Tsumo 73), extreme logits [-25, +25]
    # 3: Meld gate (Pass 84 + Pon 75 + PonRed 76 + ChiL 78), near boundary p_call ~ 0.01
    # 4: Meld gate (Pass 84 + OpenKan 77 + ChiRRed 83), balanced p_call ~ 0.40
    # 5: Pure discard turn (5 legal discards: 0, 4, 13, 34, 71)
    # 6: Pure discard turn (forced single tsumogiri 71 -> H = 0)
    # 7: Self-kan + discards (37, 0, 1, 71) -> NOT Riichi, NOT Meld (no Pass), NOT pure discard
    # 8: Ron + Pass only (74, 84) -> NOT Meld (no Chi/Pon/OpenKan), NOT Riichi, NOT discard
    # 9: All-Riichi legal only (87, 88) -> NOT a Riichi gate (no non-Riichi alternative)
    n = 10
    aids = np.full((n, k_max), -1, dtype=np.int32)
    legal = np.zeros((n, k_max), dtype=bool)
    logits = np.zeros((n, k_max), dtype=np.float64)

    rows_spec: list[tuple[list[int], list[float]]] = [
        # Row 0: p_riichi = sigmoid(log(99)) = 0.99
        (
            [ACTION_RIICHI_DISCARD_FIRST, 92, ACTION_RIICHI_TSUMOGIRI, 0, 5, ACTION_TSUMOGIRI],
            [math.log(33.0), math.log(33.0), math.log(33.0), 0.0, math.log(0.5), math.log(0.5)],
        ),
        # Row 1: legacy Riichi 72 vs 3 discards, p_riichi = 0.5
        (
            [ACTION_RIICHI_LEGACY, 3, 14, 22],
            [math.log(3.0), 0.0, 0.0, 0.0],
        ),
        # Row 2: extreme logits testing float64 logsumexp stability
        (
            [100, 1, 2, ACTION_TSUMO],
            [25.0, -25.0, 24.5, 23.0],
        ),
        # Row 3: Meld gate with p_call = 0.01 (near boundary < 0.05)
        (
            [ACTION_PASS, ACTION_PON, ACTION_PON_RED, ACTION_CHI_FIRST],
            [math.log(99.0), math.log(0.5), math.log(0.25), math.log(0.25)],
        ),
        # Row 4: Meld gate with p_call = 0.40 (interior)
        (
            [ACTION_PASS, ACTION_OPEN_KAN, ACTION_CHI_LAST],
            [math.log(6.0), math.log(3.0), math.log(1.0)],
        ),
        # Row 5: Pure discard (5 actions, non-forced)
        ([0, 4, 13, 34, ACTION_TSUMOGIRI], [1.2, -0.4, 0.7, -1.1, 0.3]),
        # Row 6: Pure discard (forced 1 action)
        ([ACTION_TSUMOGIRI], [2.5]),
        # Row 7: Self-kan + discards (excluded from all 3 buckets)
        ([ACTION_SELF_KAN_FIRST, 0, 1, ACTION_TSUMOGIRI], [0.2, 0.5, -0.3, 0.1]),
        # Row 8: Ron + Pass only (excluded from meld gate)
        ([ACTION_RON, ACTION_PASS], [4.0, -2.0]),
        # Row 9: Only Riichi actions legal (excluded from Riichi gate)
        ([ACTION_RIICHI_DISCARD_FIRST, ACTION_RIICHI_DISCARD_FIRST + 1], [0.5, -0.5]),
    ]

    for i, (r_aids, r_lg) in enumerate(rows_spec):
        m = len(r_aids)
        aids[i, :m] = r_aids
        legal[i, :m] = True
        logits[i, :m] = r_lg
        # Fill illegal pad slots with huge values to verify masking ignores them.
        logits[i, m:] = 1.0e6

    metrics = compute_semantic_gate_metrics(logits, legal, aids, boundary_eps=0.05)

    assert metrics.n_turns == 10
    assert metrics.n_riichi_gates == 3
    assert metrics.n_meld_gates == 2
    assert metrics.n_discard_turns == 2
    assert metrics.n_discard_nonforced_turns == 1

    # Exact decomposition error < 1e-12 on both gates.
    assert metrics.riichi_decomp_max_abs_err < 1.0e-12
    assert metrics.meld_decomp_max_abs_err < 1.0e-12
    assert (
        abs(
            metrics.riichi_total_ent_mean
            - (metrics.ent_riichi_avail + metrics.riichi_weighted_cond_ent_mean)
        )
        < 1.0e-12
    )
    assert (
        abs(
            metrics.meld_total_ent_mean
            - (metrics.ent_meld_avail + metrics.meld_weighted_cond_ent_mean)
        )
        < 1.0e-12
    )

    # Check exact analytical values for Meld gate (rows 3 and 4: p_call = 0.01 and 0.40).
    assert abs(metrics.p_call_mean - 0.5 * (0.01 + 0.40)) < 1.0e-12
    assert abs(metrics.p_call_near_boundary_frac - 0.5) < 1.0e-12
    exp_meld_ent = 0.5 * (_exact_binary_entropy(0.01) + _exact_binary_entropy(0.40))
    assert abs(metrics.ent_meld_avail - exp_meld_ent) < 1.0e-12

    # Check Riichi gate near-boundary fraction: row 0 has p = 99/101 ~ 0.9802 > 0.95 (near),
    # row 1 has p = 0.5 (not near), row 2 has exp(25) / (exp(25)+exp(24.5)+exp(23)) ~ 0.576 (not).
    p0_rii = 99.0 / 101.0
    p1_rii = 0.5
    p2_rii = math.exp(0.0) / (math.exp(0.0) + math.exp(-0.5) + math.exp(-2.0) + math.exp(-50.0))
    assert abs(metrics.p_riichi_mean - (p0_rii + p1_rii + p2_rii) / 3.0) < 1.0e-12
    assert abs(metrics.p_riichi_near_boundary_frac - (1.0 / 3.0)) < 1.0e-12

    # Check pure-discard entropies (with and without forced 1-action turn).
    exp_disc_row5 = _exact_entropy(_exact_softmax(np.array(rows_spec[5][1])))
    assert abs(metrics.ent_discard_only - 0.5 * (exp_disc_row5 + 0.0)) < 1.0e-12
    assert abs(metrics.ent_discard_nonforced - exp_disc_row5) < 1.0e-12

    metrics_nf = compute_semantic_gate_metrics(
        logits, legal, aids, boundary_eps=0.05, exclude_forced_discards=True
    )
    assert metrics_nf.n_discard_turns == 1
    assert abs(metrics_nf.ent_discard_only - exp_disc_row5) < 1.0e-12

    # Stress-test exact additivity across 256 random multi-scale rows.
    rand_logits = rng.standard_normal((256, 16)) * rng.uniform(0.1, 12.0, size=(256, 1))
    rand_legal = rng.random((256, 16)) < 0.7
    rand_legal[:, :2] = True
    rand_group = rand_legal & (rng.random((256, 16)) < 0.4)
    rand_group[:, 0] = True
    rand_group[:, 1] = False
    dec = decompose_gate_entropy(rand_logits, rand_legal, rand_group)
    assert int(np.sum(dec.gate_mask)) == 256
    assert dec.max_abs_err < 1.0e-12

    # Empty input handling.
    empty_m = compute_semantic_gate_metrics(
        np.empty((0, 4)), np.empty((0, 4), dtype=bool), np.empty((0, 4), dtype=np.int32)
    )
    assert empty_m.n_turns == 0
    assert math.isnan(empty_m.ent_riichi_avail)
    assert empty_m.to_dict()["n_turns"] == 0


def test_suffix_collision_census_and_thm77_variance_reduction() -> None:
    """Test 2: Zero-sum quantization, dealer rotation, LTV check, and Thm 77 MC variance drop."""
    # 1. Exact zero-sum Hamilton quantization across bin widths & riichi sticks.
    raw_scores = np.array(
        [
            [25000, 25000, 25000, 25000],
            [28900, 23700, 24700, 22700],  # sum = 100000 (0 sticks)
            [33400, 21100, 24300, 20200],  # sum = 99000 (1 stick)
            [41700, 18300, 22100, 15900],  # sum = 98000 (2 sticks)
        ],
        dtype=np.int64,
    )
    for b in (100, 200, 500, 1000, 2000):
        q = quantize_scores_zero_sum(raw_scores, bin_pts=b, enforce_zero_sum=True)
        expected_sum = np.rint(np.sum(raw_scores - 25000, axis=-1) / float(b)).astype(np.int64)
        np.testing.assert_array_equal(np.sum(q, axis=-1), expected_sum)
        # Every bin differs from exact scaled score by strictly less than 1 bin.
        assert float(np.max(np.abs(q - (raw_scores - 25000) / float(b)))) < 1.0
    # At bin_pts = 100, quantization is lossless for 100-pt MahCu scores.
    q100 = quantize_scores_zero_sum(raw_scores, bin_pts=100, enforce_zero_sum=True)
    np.testing.assert_array_equal(q100 * 100 + 25000, raw_scores)

    # 2. Dealer rotation canonicalization collapses cyclic dealer shifts.
    r_rot = np.array([1, 1], dtype=np.int64)
    h_rot = np.array([0, 0], dtype=np.int64)
    k_rot = np.array([0, 0], dtype=np.int64)
    # State 0 has dealer=1 with score 33000; State 1 has dealer=2 with cyclic-shifted scores.
    sc_rot = np.array(
        [
            [22000, 33000, 25000, 20000],
            [20000, 22000, 33000, 25000],
        ],
        dtype=np.int64,
    )
    dealers = np.array([1, 2], dtype=np.int64)
    c_rot = compute_suffix_collision_census(
        r_rot, h_rot, k_rot, sc_rot, bin_pts=100, rotate_to_dealer=True, dealer_seat=dealers
    )
    c_norot = compute_suffix_collision_census(
        r_rot, h_rot, k_rot, sc_rot, bin_pts=100, rotate_to_dealer=False, dealer_seat=dealers
    )
    assert c_rot.unique_keys == 1
    assert c_rot.collision_frac == 1.0
    assert c_norot.unique_keys == 2
    assert c_norot.collision_frac == 0.0

    # 3. Exact Law of Total Variance (unbiased bucket-mean estimator reduces variance).
    rng = np.random.default_rng(7702)
    n_keys = 25
    per_key = 40
    m_tot = n_keys * per_key
    key_ids = np.repeat(np.arange(n_keys, dtype=np.int64), per_key)
    scores_base = np.zeros((n_keys, 4), dtype=np.int64)
    for k_i in range(n_keys):
        delta = (k_i - 12) * 500
        scores_base[k_i] = [25000 + delta, 25000 - delta, 25000, 25000]
    scores_m = scores_base[key_ids]
    rnd_m = np.full(m_tot, 2, dtype=np.int64)
    hon_m = np.zeros(m_tot, dtype=np.int64)
    stk_m = np.zeros(m_tot, dtype=np.int64)

    # True conditional mean depends on key + large independent suffix noise.
    mu_true = np.linspace(-0.8, 0.8, n_keys)[key_ids]
    y_obs = mu_true + rng.normal(0.0, 1.2, size=m_tot)

    census = compute_suffix_collision_census(
        rnd_m,
        hon_m,
        stk_m,
        scores_m,
        bin_pts=100,
        rotate_to_dealer=False,
        terminal_utilities=y_obs,
        max_partners_cap=10,
    )
    assert census.unique_keys == n_keys
    assert census.total_states == m_tot
    assert census.collision_frac == 1.0
    assert census.pair_eligible_frac == 1.0
    assert abs(census.mean_bucket_size - float(per_key)) < 1.0e-12
    assert abs(census.effective_recombination_mult - float(per_key - 1)) < 1.0e-12
    assert abs(census.effective_recombination_mult_capped - 10.0) < 1.0e-12
    assert census.mean_y_raw is not None and census.mean_y_recombined is not None
    assert census.var_raw is not None and census.var_recombined is not None
    assert census.var_within is not None and census.var_reduction_factor is not None
    # Exact unbiasedness (identical sample mean) and exact Law of Total Variance identity.
    assert abs(census.mean_y_recombined - census.mean_y_raw) < 1.0e-12
    assert abs(census.var_raw - (census.var_recombined + census.var_within)) < 1.0e-12
    assert 0.0 < census.var_reduction_factor < 0.35

    # 4. Theorem 77 Monte Carlo verification of g_ord vs g_rec (exact closed-form variance drop).
    n_bucket = 16
    n_trials = 25000
    mu_s, sig_s = 0.25, 1.4
    mu_y, sig_y = 0.15, 1.8
    s_draws = rng.normal(mu_s, sig_s, size=(n_trials, n_bucket))
    y_draws = rng.normal(mu_y, sig_y, size=(n_trials, n_bucket))
    g_ord_mc = np.mean(s_draws * y_draws, axis=-1)
    g_rec_mc = np.mean(s_draws, axis=-1) * np.mean(y_draws, axis=-1)

    # Also spot-check helper against direct formula on a single trial.
    g_o0, g_r0 = suffix_recombination_gradient_estimates(
        np.zeros(n_bucket, dtype=np.int64), s_draws[0], y_draws[0]
    )
    assert abs(float(g_o0) - float(g_ord_mc[0])) < 1.0e-12
    assert abs(float(g_r0) - float(g_rec_mc[0])) < 1.0e-12

    theory = thm77_theoretical_variances(n_bucket, mu_s, mu_y, sig_s, sig_y)
    assert abs(theory.interaction_ratio - (1.0 / n_bucket)) < 1.0e-12
    assert abs(theory.var_ord - theory.var_rec - theory.var_diff) < 1.0e-12
    assert theory.var_diff > 0.0

    # Unbiasedness within 3.5 SE and empirical variances matching Theorem 77 closed forms.
    se_ord = float(np.std(g_ord_mc, ddof=1) / math.sqrt(n_trials))
    se_rec = float(np.std(g_rec_mc, ddof=1) / math.sqrt(n_trials))
    assert abs(float(np.mean(g_ord_mc)) - theory.mean) < 3.5 * se_ord
    assert abs(float(np.mean(g_rec_mc)) - theory.mean) < 3.5 * se_rec
    var_ord_emp = float(np.var(g_ord_mc, ddof=1))
    var_rec_emp = float(np.var(g_rec_mc, ddof=1))
    assert abs(var_ord_emp - theory.var_ord) / theory.var_ord < 0.05
    assert abs(var_rec_emp - theory.var_rec) / theory.var_rec < 0.05
    assert var_rec_emp < 0.35 * var_ord_emp

    # 5. Synthetic self-play census sweep monotonicity & CLI smoke test.
    report = simulate_selfplay_suffix_census(
        n_hanchans=160, seed=2026, max_round_idx=3, use_mahcu_ext="never"
    )
    assert report.source == "synthetic_numpy"
    assert report.n_states > 0
    widths = (100, 200, 500, 1000, 2000)
    colls = [report.census_by_bin[w].collision_frac for w in widths]
    for w_lo, w_hi in itertools.pairwise(widths):
        assert report.census_by_bin[w_lo].unique_keys >= report.census_by_bin[w_hi].unique_keys
    assert colls[-1] >= colls[0]

    # Sweep helper and provided_arrays path.
    sweep = compute_suffix_collision_census_sweep(
        rnd_m, hon_m, stk_m, scores_m, bin_widths=(100, 1000), terminal_utilities=y_obs
    )
    assert set(sweep) == {100, 1000}
    assert main(["--hanchans", "32", "--backend", "never", "--bins", "100,1000"]) == 0


def test_single_intervention_exploration_thm75_mc_and_ess() -> None:
    """Test 3: Theorem 75 hard bound `<= 1/(1-eps)`, unbiased OPE/grad, and ESS stability."""
    rng = np.random.default_rng(7503)
    n_traj = 50000
    horizon = 40
    eps = 0.25
    max_bound = 1.0 / (1.0 - eps)  # 4/3

    # Setup: binary decision per step; at critical step 0, rare optimal action a=1 has
    # pi = 0.001 (0.1%) and payoff +12.0, while common action a=0 has pi = 0.999 and payoff 0.0.
    # Exploratory distribution u puts 0.5 on action 1 and 0.5 on action 0.
    p_rare = 0.001
    u_rare = 0.5
    reward_rare = 12.0
    true_v_pi = p_rare * reward_rare  # 0.012
    # Exact score gradient d/dz E_pi[R] where pi = sigmoid(z): p_rare * (1 - p_rare) * (12 - 0).
    true_grad_pi = p_rare * (1.0 - p_rare) * reward_rare

    # Part A: Single-step mixture at chosen step tau (1D API).
    q_rare = (1.0 - eps) * p_rare + eps * u_rare
    a_single = (rng.random(n_traj) < q_rare).astype(np.int64)
    pi_a_1d = np.where(a_single == 1, p_rare, 1.0 - p_rare)
    u_a_1d = np.where(a_single == 1, u_rare, 1.0 - u_rare)
    returns_1d = np.where(a_single == 1, reward_rare, 0.0) + rng.normal(0.0, 0.1, size=n_traj)
    score_1d = a_single.astype(np.float64) - p_rare

    res_1d = single_intervention_importance_weights(pi_a_1d, u_a_1d, eps)
    assert res_1d.bound_satisfied
    assert abs(res_1d.theoretical_max_weight - (4.0 / 3.0)) < 1.0e-12
    assert res_1d.observed_max_weight <= max_bound + 1.0e-12
    assert float(np.min(res_1d.weights)) >= 0.0
    # Rare action was actually sampled thousands of times (~6,287 vs ~50 under pure on-policy!).
    assert int(np.sum(a_single == 1)) > 5000

    ope_1d = offpolicy_eval_and_grad(res_1d.weights, returns_1d, score_1d)
    assert abs(ope_1d.value_unbiased - true_v_pi) < 3.0 * ope_1d.value_se
    assert ope_1d.grad_unbiased is not None and ope_1d.grad_se is not None
    assert abs(float(ope_1d.grad_unbiased) - true_grad_pi) < 3.0 * float(ope_1d.grad_se)
    assert res_1d.ess_frac > 0.80

    # Part B: Full-horizon T=40 multi-step predictable-budget intervention (2D API) vs
    # naive every-step exploration!
    pi_step_rare = np.full((horizon,), 0.05, dtype=np.float64)
    pi_step_rare[0] = p_rare
    u_step_rare = np.full((horizon,), 0.5, dtype=np.float64)
    lam = np.full((n_traj, horizon), 1.0 / float(horizon), dtype=np.float64)
    # Give extra predictable budget to critical step 0 while keeping sum(lam) == 1.
    lam[:, 0] = 0.5
    lam[:, 1:] = 0.5 / float(horizon - 1)

    tau = sample_single_intervention_step(rng, lam, eps)
    # Under single-intervention behavior policy, only step `tau[i]` (if >= 0) draws from u;
    # all other steps draw from pi!
    u_draw = rng.random((n_traj, horizon))
    step_idx = np.arange(horizon, dtype=np.int64)[None, :]
    is_intervened = step_idx == tau[:, None]
    beh_p = np.where(is_intervened, u_step_rare[None, :], pi_step_rare[None, :])
    acts_2d = (u_draw < beh_p).astype(np.int64)
    pi_a_2d = np.where(acts_2d == 1, pi_step_rare[None, :], 1.0 - pi_step_rare[None, :])
    u_a_2d = np.where(acts_2d == 1, u_step_rare[None, :], 1.0 - u_step_rare[None, :])

    res_2d = single_intervention_importance_weights(pi_a_2d, u_a_2d, eps, lam=lam)
    assert res_2d.bound_satisfied
    assert res_2d.observed_max_weight <= max_bound + 1.0e-12
    assert abs(res_2d.mean_weight - 1.0) < 0.02

    # Unbiased OPE on multi-step return combining critical step 0 + downstream steps.
    step_rewards = np.zeros((horizon,), dtype=np.float64)
    step_rewards[0] = reward_rare
    step_rewards[1:] = 0.25
    ret_2d = acts_2d @ step_rewards
    true_v_2d = float(np.dot(pi_step_rare, step_rewards))
    ope_2d = offpolicy_eval_and_grad(res_2d.weights, ret_2d)
    assert abs(ope_2d.value_unbiased - true_v_2d) < 3.0 * ope_2d.value_se

    # Compare ESS against every-step exploration over the same T=40 horizon with eps=0.25.
    q_every = (1.0 - eps) * pi_step_rare + eps * u_step_rare
    acts_every = (rng.random((n_traj, horizon)) < q_every[None, :]).astype(np.int64)
    pi_every = np.where(acts_every == 1, pi_step_rare[None, :], 1.0 - pi_step_rare[None, :])
    u_every = np.where(acts_every == 1, u_step_rare[None, :], 1.0 - u_step_rare[None, :])
    w_every, ess_every, ess_frac_every = full_horizon_importance_weights(pi_every, u_every, eps)
    assert float(np.max(w_every)) > max_bound * 10.0
    assert res_2d.ess > 20.0 * ess_every
    assert res_2d.ess_frac > 0.90
    assert ess_frac_every < 0.05

    # Boundary check: pi = 0.0 and pi = 1e-12 never violate the bound or produce NaN/Inf.
    edge_res = single_intervention_importance_weights(
        np.array([0.0, 1.0e-12, 0.999999]),
        np.array([0.5, 0.5, 0.0]),
        eps=0.25,
    )
    assert edge_res.bound_satisfied
    assert edge_res.weights[0] == 0.0
    assert abs(edge_res.weights[2] - (4.0 / 3.0)) < 1.0e-12


def test_semantic_gate_advantage_and_fisher_natural_grad_thm76() -> None:
    """Test 4: Theorem 76 exact factorization, zero bias for arbitrary B(s), and >20x SNR gain."""
    rng = np.random.default_rng(7604)

    # 1. Exact Lean Theorem 76 logistic factorization & analytic derivative check.
    logits = np.array([[1.2, -0.5, 0.3, -1.7, 0.8]], dtype=np.float64)
    legal = np.array([[True, True, True, True, True]], dtype=bool)
    grp = np.array([[True, True, False, False, False]], dtype=bool)
    z_g, p_g, fisher = semantic_gate_log_odds_and_prob(logits, legal, grp)
    p_direct = float(np.sum(_exact_softmax(logits[0])[grp[0]]))
    assert abs(float(p_g[0]) - p_direct) < 1.0e-14
    assert abs(float(p_g[0]) - 1.0 / (1.0 + math.exp(-float(z_g[0])))) < 1.0e-14
    assert abs(float(fisher[0]) - p_direct * (1.0 - p_direct)) < 1.0e-14

    # Finite-difference check of d p_G / d delta == p_G(1 - p_G) and dJ / d delta == F * (Q_G - Q_notG).
    h_fd = 1.0e-6
    _, p_plus, _ = semantic_gate_log_odds_and_prob(
        apply_semantic_gate_logit_shift(logits, grp, +h_fd), legal, grp
    )
    _, p_minus, _ = semantic_gate_log_odds_and_prob(
        apply_semantic_gate_logit_shift(logits, grp, -h_fd), legal, grp
    )
    dp_ddelta = float((p_plus[0] - p_minus[0]) / (2.0 * h_fd))
    assert abs(dp_ddelta - float(fisher[0])) < 1.0e-9

    # 2. Monte Carlo zero-bias verification with arbitrary state-dependent baseline B(s).
    n = 60000
    s_feat = rng.standard_normal(n)
    q_pos_true = 0.6 + 0.4 * s_feat
    q_neg_true = 0.2 - 0.3 * s_feat
    true_delta_mean = float(np.mean(q_pos_true - q_neg_true))
    # Deliberately adversarial, biased, state-dependent baseline B(s).
    baseline_s = 1.7 * np.sin(s_feat) - 0.9 * s_feat + 3.2
    p_rare = 0.01

    # Balanced q = 0.5 coin intervention.
    g_bal = (rng.random(n) < 0.5).astype(np.float64)
    y_bal = np.where(g_bal == 1.0, q_pos_true, q_neg_true) + rng.normal(0.0, 0.8, size=n)
    res_bal = semantic_gate_advantage_and_grad(g_bal, y_bal, baseline_s, p_rare, propensity=0.5)
    assert abs(res_bal.mean_delta_hat - true_delta_mean) < 3.0 * res_bal.se_delta_hat
    # Exact Fisher cancellation identity: grad_natural == grad_vanilla / (p * (1 - p)) == delta_hat.
    np.testing.assert_allclose(res_bal.grad_natural, res_bal.delta_hat, atol=1.0e-12, rtol=0.0)
    np.testing.assert_allclose(
        res_bal.grad_vanilla / res_bal.fisher, res_bal.grad_natural, atol=1.0e-12, rtol=0.0
    )

    # General propensity q = 0.3 IPW generalization is also exactly unbiased.
    q_gen = 0.3
    g_gen = (rng.random(n) < q_gen).astype(np.float64)
    y_gen = np.where(g_gen == 1.0, q_pos_true, q_neg_true) + rng.normal(0.0, 0.8, size=n)
    res_gen = semantic_gate_advantage_and_grad(g_gen, y_gen, baseline_s, p_rare, propensity=q_gen)
    assert abs(res_gen.mean_delta_hat - true_delta_mean) < 3.0 * res_gen.se_delta_hat

    # 3. > 20x SNR advantage of Fisher-preconditioned balanced update at p = 0.01:
    # (a) Shared-backbone minibatch linear SNR: vanilla p(1-p) signal is crushed by shared
    #     parameter gradient noise from non-gate turns, whereas Fisher-natural signal is 101x larger.
    n_snr = 80000
    delta_true = 0.5
    sigma_y = 0.5
    g_b = (rng.random(n_snr) < 0.5).astype(np.float64)
    y_b = np.where(g_b == 1.0, delta_true, 0.0) + rng.normal(0.0, sigma_y, size=n_snr)
    b_opt = np.full(n_snr, 0.5 * delta_true)
    res_snr = semantic_gate_advantage_and_grad(g_b, y_b, b_opt, p_rare, propensity=0.5)

    shared_bg_noise = rng.normal(0.0, 1.0, size=n_snr)
    g_van_noisy = res_snr.grad_vanilla + shared_bg_noise
    g_nat_noisy = res_snr.grad_natural + shared_bg_noise
    snr_van_lin = abs(float(np.mean(g_van_noisy))) / float(np.std(g_van_noisy, ddof=1))
    snr_nat_lin = abs(float(np.mean(g_nat_noisy))) / float(np.std(g_nat_noisy, ddof=1))
    assert snr_nat_lin / snr_van_lin > 20.0

    # (b) Power SNR (E[g]^2 / Var(g)) vs on-policy REINFORCE at q = p = 0.01 (~25x theoretical gain).
    g_on = (rng.random(n_snr) < p_rare).astype(np.float64)
    y_on = np.where(g_on == 1.0, delta_true, 0.0) + rng.normal(0.0, sigma_y, size=n_snr)
    reinforce_on = (g_on - p_rare) * (y_on - 0.0)
    power_snr_on = (float(np.mean(reinforce_on)) ** 2) / float(np.var(reinforce_on, ddof=1))
    power_snr_nat = (float(np.mean(res_snr.grad_natural)) ** 2) / float(
        np.var(res_snr.grad_natural, ddof=1)
    )
    assert power_snr_nat / power_snr_on > 20.0


def test_log_odds_graph_regression_and_kl_certificate_thm78() -> None:
    """Test 5: Connected partial-shortlist recovery, noisy invariance, linear fit, and KL cert."""
    rng = np.random.default_rng(7805)

    # 1. Connected partial shortlist (5 of 10 actions) with minimal spanning tree (4 edges).
    m_actions = 10
    shortlist = np.array([1, 3, 5, 7, 9], dtype=np.int64)
    # Spanning chain/tree (only 4 edges, not all 10 pairs).
    edges = np.array([[1, 3], [3, 5], [5, 7], [3, 9]], dtype=np.int64)
    z_old = rng.standard_normal(m_actions)
    q_vals = np.array([0.0, 0.8, 0.0, -0.3, 0.0, 1.4, 0.0, 0.1, 0.0, -0.7], dtype=np.float64)
    eta = 1.5
    pi_s = _exact_softmax(z_old[shortlist] + eta * q_vals[shortlist])

    root = LogOddsRootProblem(
        z_old=z_old,
        shortlist=shortlist,
        edges=edges,
        pi_target=pi_s,
        edge_weights=np.array([1.0, 2.5, 0.7, 3.0]),
        q_values=q_vals,
        eta=eta,
    )
    res = fit_log_odds_graph_regression(root, mode="laplacian", preserve_shortlist_mass=True)

    assert res.mode == "laplacian"
    assert res.all_connected
    assert int(res.num_components_per_root[0]) == 1
    z_new = res.z_new_list[0]
    d_vec = res.d_list[0]

    # Exact recovery of target log-odds up to additive constant for ALL pairs in shortlist.
    diff_from_target = z_new[shortlist] - np.log(pi_s)
    assert float(np.max(diff_from_target) - np.min(diff_from_target)) < 1.0e-12
    # Exact recovery of d = eta * Q + C on shortlist (Theorem 78 part 1).
    shift_diff = d_vec[shortlist] - eta * q_vals[shortlist]
    assert float(np.max(shift_diff) - np.min(shift_diff)) < 1.0e-12
    # Exact softmax recovery on shortlist & zero probability leakage outside shortlist.
    np.testing.assert_allclose(_exact_softmax(z_new[shortlist]), pi_s, atol=1.0e-12)
    p_full_old = _exact_softmax(z_old)
    p_full_new = _exact_softmax(z_new)
    outside = np.array([0, 2, 4, 6, 8], dtype=np.int64)
    np.testing.assert_allclose(p_full_new[outside], p_full_old[outside], atol=1.0e-12)

    # Strict KL reduction certificate (both shortlist-conditional and full-space!).
    assert res.kl_old > 0.1
    assert res.kl_new < 1.0e-14
    assert res.delta_kl < 0.0
    assert abs(res.delta_kl_full - res.delta_kl) < 1.0e-12
    assert res.edge_loss_new < 1.0e-24

    # Exact Theorem 78 local policy-improvement certificate.
    cert = res.thm78_certificates[0]
    assert cert is not None
    assert cert.identity_abs_err < 1.0e-12
    assert cert.residual_osc < 1.0e-12
    assert cert.certified_nonnegative
    assert abs(cert.eta_value_gain - cert.sym_kl) < 1.0e-12
    assert cert.lower_bound > 0.0

    # 2. Theorem 78 part 2: noisy unbiased edge targets preserve the exact minimizer.
    n_reps = 400
    d_noisy_accum = np.zeros(m_actions, dtype=np.float64)
    true_edge_t = eta * (q_vals[edges[:, 0]] - q_vals[edges[:, 1]])
    for _ in range(n_reps):
        noisy_t = true_edge_t + rng.normal(0.0, 0.25, size=edges.shape[0])
        r_noisy = LogOddsRootProblem(
            z_old=z_old,
            shortlist=shortlist,
            edges=edges,
            edge_targets=noisy_t,
            pi_target=pi_s,
            q_values=q_vals,
            eta=eta,
        )
        res_n = fit_log_odds_graph_regression(
            r_noisy, mode="laplacian", preserve_shortlist_mass=False
        )
        d_noisy_accum += res_n.d_list[0]
    d_noisy_mean = d_noisy_accum / float(n_reps)
    d_exact_centered = eta * q_vals[shortlist] - float(np.mean(eta * q_vals[shortlist]))
    assert float(np.max(np.abs(d_noisy_mean[shortlist] - d_exact_centered))) < 0.06

    # 3. Linear feature projection (`z = z_old + Phi @ w` and `z = Phi @ w`) across multiple roots.
    d_dim = 6
    w_true = rng.standard_normal(d_dim)
    multi_roots: list[LogOddsRootProblem] = []
    for _ in range(8):
        m_r = 9
        sl_r = np.sort(rng.choice(m_r, size=5, replace=False))
        ed_r = np.column_stack([sl_r[:-1], sl_r[1:]])
        z0_r = rng.standard_normal(m_r)
        phi_r = rng.standard_normal((m_r, d_dim))
        q_r = phi_r @ w_true
        pi_r = _exact_softmax(z0_r[sl_r] + q_r[sl_r])
        multi_roots.append(
            LogOddsRootProblem(
                z_old=z0_r,
                shortlist=sl_r,
                edges=ed_r,
                pi_target=pi_r,
                features=phi_r,
                q_values=q_r,
                eta=1.0,
            )
        )

    res_lin = fit_log_odds_graph_regression(
        multi_roots, mode="linear", ridge=0.0, anchor_to_old=True
    )
    assert res_lin.weights_w is not None
    np.testing.assert_allclose(res_lin.weights_w, w_true, atol=1.0e-11)
    assert res_lin.kl_new < 1.0e-14
    assert res_lin.delta_kl < 0.0
    assert bool(np.all(res_lin.delta_kl_per_root <= 1.0e-12))

    # Ridge-regularized linear projection reduces KL strictly and satisfies Theorem 78 TV bound.
    res_ridge = fit_log_odds_graph_regression(
        multi_roots, mode="linear", ridge=0.5, anchor_to_old=True
    )
    assert res_ridge.delta_kl < 0.0
    for c_r in res_ridge.thm78_certificates:
        assert c_r is not None
        assert c_r.identity_abs_err < 1.0e-12
        assert c_r.lower_bound <= c_r.eta_value_gain + 1.0e-12

    # Direct (unanchored) `z_new = Phi @ w` exact recovery when z_target = Phi @ w.
    w_direct = rng.standard_normal(d_dim)
    direct_roots: list[LogOddsRootProblem] = []
    for _ in range(6):
        m_r = 7
        sl_r = np.array([0, 2, 4, 6], dtype=np.int64)
        ed_r = np.array([[0, 2], [2, 4], [4, 6]], dtype=np.int64)
        z0_r = rng.standard_normal(m_r)
        phi_r = rng.standard_normal((m_r, d_dim))
        pi_r = _exact_softmax((phi_r @ w_direct)[sl_r])
        direct_roots.append(
            LogOddsRootProblem(
                z_old=z0_r, shortlist=sl_r, edges=ed_r, pi_target=pi_r, features=phi_r
            )
        )
    res_dir = fit_log_odds_graph_regression(
        direct_roots, mode="linear", ridge=0.0, anchor_to_old=False
    )
    assert res_dir.weights_w is not None
    np.testing.assert_allclose(res_dir.weights_w, w_direct, atol=1.0e-11)
    assert res_dir.kl_new < 1.0e-14
    assert res_dir.delta_kl < 0.0

    # 4. Disconnected comparison graph detection + component-wise recovery.
    disc_root = LogOddsRootProblem(
        z_old=z_old,
        shortlist=shortlist,
        edges=np.array([[1, 3], [5, 7], [7, 9]], dtype=np.int64),  # {1,3} and {5,7,9}
        pi_target=pi_s,
    )
    res_disc = fit_log_odds_graph_regression(disc_root, mode="laplacian")
    assert not res_disc.all_connected
    assert int(res_disc.num_components_per_root[0]) == 2
    z_d = res_disc.z_new_list[0]
    assert abs((z_d[1] - z_d[3]) - (math.log(pi_s[0]) - math.log(pi_s[1]))) < 1.0e-12
    assert abs((z_d[5] - z_d[9]) - (math.log(pi_s[2]) - math.log(pi_s[4]))) < 1.0e-12

    # Direct certificate standalone check with nonzero residual oscillation.
    p0 = _exact_softmax(np.array([0.0, 0.5, -0.5, 1.0]))
    q_s = np.array([0.2, 0.9, -0.4, 0.1])
    p1 = _exact_softmax(np.log(p0) + 1.0 * q_s + np.array([0.05, -0.02, 0.01, -0.04]))
    c_standalone = compute_thm78_policy_improvement_certificate(p1, p0, q_s, eta=1.0)
    assert c_standalone.identity_abs_err < 1.0e-13
    assert c_standalone.lower_bound <= c_standalone.eta_value_gain + 1.0e-13
    assert c_standalone.certified_nonnegative


def test_input_validation_errors() -> None:
    """Verify clear ValueError diagnostics on malformed inputs."""
    with pytest.raises(ValueError, match="boundary_eps"):
        compute_semantic_gate_metrics(
            np.zeros((1, 2)),
            np.ones((1, 2), dtype=bool),
            np.zeros((1, 2), dtype=np.int32),
            boundary_eps=0.6,
        )
    with pytest.raises(ValueError, match="eps must lie"):
        single_intervention_importance_weights(np.array([0.5]), np.array([0.5]), eps=1.0)
    with pytest.raises(ValueError, match="Row sums"):
        single_intervention_importance_weights(
            np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]]), eps=0.2, lam=np.array([[0.6, 0.6]])
        )
    with pytest.raises(ValueError, match="propensity"):
        semantic_gate_advantage_and_grad(np.array([1.0]), np.array([1.0]), 0.0, 0.5, propensity=1.0)
    with pytest.raises(ValueError, match="outside shortlist"):
        fit_log_odds_graph_regression(
            LogOddsRootProblem(
                z_old=np.zeros(4),
                shortlist=np.array([0, 1]),
                edges=np.array([[0, 3]]),
                pi_target=np.array([0.5, 0.5]),
            )
        )


def test_regression_single_intervention_2d_eps0_and_zero_measure_rejection() -> None:
    """Regression [P0-2]: eps=0 avoids 0*inf=NaN and rejects zero-measure trajectories."""
    # 1. eps=0.0 with subnormal-scale pi=1e-309 (where u/pi overflows to +inf) must give exact 1.0.
    res_eps0 = single_intervention_importance_weights(
        np.array([[1.0e-309, 0.5], [0.25, 0.75]], dtype=np.float64),
        np.array([[1.0, 0.5], [0.5, 0.5]], dtype=np.float64),
        eps=0.0,
    )
    assert res_eps0.bound_satisfied
    assert bool(np.all(np.isfinite(res_eps0.weights)))
    np.testing.assert_array_equal(res_eps0.weights, np.ones(2, dtype=np.float64))
    np.testing.assert_array_equal(res_eps0.q_ratio, np.ones(2, dtype=np.float64))

    # 2. eps=0.0 CANNOT support ANY zero-pi step (even when u > 0 and lam > 0).
    with pytest.raises(ValueError, match="zero target and behavior mass"):
        single_intervention_importance_weights(
            np.array([[0.0, 0.5]], dtype=np.float64),
            np.array([[0.5, 0.5]], dtype=np.float64),
            eps=0.0,
        )

    # 3. eps > 0.0 CANNOT support >= 2 zero-pi steps in one single-intervention trajectory.
    with pytest.raises(ValueError, match=">= 2 zero-pi steps"):
        single_intervention_importance_weights(
            np.array([[0.0, 0.0]], dtype=np.float64),
            np.array([[0.5, 0.5]], dtype=np.float64),
            eps=0.25,
            lam=np.array([[0.5, 0.5]], dtype=np.float64),
        )

    # 4. eps > 0.0 with EXACTLY 1 active zero-pi step (u > 0, lam > 0) remains valid with w = 0.
    res_one = single_intervention_importance_weights(
        np.array([[0.0, 0.5]], dtype=np.float64),
        np.array([[0.5, 0.5]], dtype=np.float64),
        eps=0.25,
        lam=np.array([[0.5, 0.5]], dtype=np.float64),
    )
    assert res_one.bound_satisfied
    assert float(res_one.weights[0]) == 0.0
    assert math.isinf(float(res_one.q_ratio[0]))


def test_regression_log_odds_graph_regression_extreme_logit_gap_over_745() -> None:
    """Regression [P1-3]: logit gap > 745 must not crash _softmax_1d or Thm 78 certificates."""
    # 1. q_values-driven root with logit gap 800 (target still underflows in exp(-799)).
    root_q = LogOddsRootProblem(
        z_old=np.array([0.0, -800.0, -10.0], dtype=np.float64),
        shortlist=np.array([0, 1], dtype=np.int64),
        q_values=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        eta=1.0,
    )
    res_q = fit_log_odds_graph_regression(root_q, mode="laplacian")
    z_new_q = res_q.z_new_list[0]
    d_q = res_q.d_list[0]
    assert bool(np.all(np.isfinite(z_new_q)))
    assert abs((d_q[1] - d_q[0]) - 1.0) < 1.0e-12
    assert abs((z_new_q[1] - z_new_q[0]) - (-799.0)) < 1.0e-12
    assert math.isfinite(res_q.kl_old) and math.isfinite(res_q.kl_new)
    cert_q = res_q.thm78_certificates[0]
    assert cert_q is not None
    assert cert_q.identity_abs_err < 1.0e-12
    assert cert_q.residual_osc < 1.0e-12
    assert cert_q.certified_nonnegative

    # 2. q_values bridges the 800-logit gap to uniform [0.5, 0.5] on shortlist.
    root_bridge = LogOddsRootProblem(
        z_old=np.array([0.0, -800.0], dtype=np.float64),
        shortlist=np.array([0, 1], dtype=np.int64),
        q_values=np.array([0.0, 800.0], dtype=np.float64),
        eta=1.0,
    )
    res_b = fit_log_odds_graph_regression(root_bridge, mode="laplacian")
    np.testing.assert_allclose(_exact_softmax(res_b.z_new_list[0]), [0.5, 0.5], atol=1.0e-12)
    assert res_b.kl_old > 399.0 and res_b.kl_new < 1.0e-12 and res_b.delta_kl < -399.0
    cert_b = res_b.thm78_certificates[0]
    assert cert_b is not None
    assert abs(cert_b.sym_kl - 400.0) < 1.0e-10
    assert abs(cert_b.eta_value_gain - 400.0) < 1.0e-10
    assert cert_b.identity_abs_err < 1.0e-12
    assert cert_b.residual_osc < 1.0e-12
    assert cert_b.certified_nonnegative

    # 3. Explicit positive pi_target with underflowing p_old_s (no q_values) computes log-space Q.
    root_pi = LogOddsRootProblem(
        z_old=np.array([0.0, -800.0], dtype=np.float64),
        shortlist=np.array([0, 1], dtype=np.int64),
        pi_target=np.array([0.5, 0.5], dtype=np.float64),
    )
    res_pi = fit_log_odds_graph_regression(root_pi, mode="laplacian")
    np.testing.assert_allclose(_exact_softmax(res_pi.z_new_list[0]), [0.5, 0.5], atol=1.0e-12)
    cert_pi = res_pi.thm78_certificates[0]
    assert cert_pi is not None
    assert abs(cert_pi.sym_kl - 400.0) < 1.0e-10
    assert cert_pi.identity_abs_err < 1.0e-12
    assert cert_pi.residual_osc < 1.0e-12
    assert cert_pi.certified_nonnegative


def test_regression_nonfinite_inputs_rejected() -> None:
    """Regression [P2-3]: reject NaN/Inf in single_intervention_importance_weights and gate grad."""
    with pytest.raises(ValueError, match="finite"):
        single_intervention_importance_weights(np.array([math.nan]), np.array([0.5]), eps=0.2)
    with pytest.raises(ValueError, match="finite"):
        single_intervention_importance_weights(np.array([0.5]), np.array([math.inf]), eps=0.2)
    with pytest.raises(ValueError, match="finite"):
        single_intervention_importance_weights(
            np.array([[0.5, 0.5]]),
            np.array([[0.5, 0.5]]),
            eps=0.2,
            lam=np.array([[math.nan, 0.5]]),
        )
    with pytest.raises(ValueError, match="finite"):
        single_intervention_importance_weights(
            np.array([[0.5, 0.5]]),
            np.array([[0.5, 0.5]]),
            eps=0.2,
            lam=np.array([[math.inf, 0.0]]),
        )

    g = np.array([1.0, 0.0], dtype=np.float64)
    y = np.array([1.0, -1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="p_gate"):
        semantic_gate_advantage_and_grad(g, y, 0.0, math.nan)
    with pytest.raises(ValueError, match="p_gate"):
        semantic_gate_advantage_and_grad(g, y, 0.0, math.inf)
    with pytest.raises(ValueError, match="propensity"):
        semantic_gate_advantage_and_grad(g, y, 0.0, 0.5, propensity=math.nan)
    with pytest.raises(ValueError, match="propensity"):
        semantic_gate_advantage_and_grad(g, y, 0.0, 0.5, propensity=-math.inf)
