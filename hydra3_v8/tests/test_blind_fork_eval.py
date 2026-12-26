"""Pure-CPU unit tests for `hydra3_v8/blind_fork_eval.py`."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from hydra3_v8._runtime import (  # noqa: E402
    DESC_COL_KIND,
    DESC_COL_PRIMARY_FACE,
    KIND_CHI,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    decode_b2_wait_probs_jax,
    is_nwm_b2_meta,
    resolve_b2_danger_logit_bias,
    resolve_b2_logit_bias,
    sample_hard_worlds,
)
from hydra3_v8.blind_fork_eval import (  # noqa: E402
    _apply_seb_shortlist_weights,
    _ensure_tpu_vmem_96mib,
    _load_config_override,
    build_arg_parser,
    compare_shortlist_danger_sources,
    compute_compare_stratum_splits,
    decode_world_physics_masks,
    fit_infonce_safebayes_calibration,
    main,
    match_clustered_delta_stats,
    proposal_coverage_metrics,
    shortlist_danger_calibration,
    soft_entropy_balance_weights_np,
    validate_blind_fork_seed,
)


def _pack_phys_seat(
    can_win_faces: list[int],
    legal_ron_faces: list[int],
    *,
    tenpai: bool | None = None,
    furiten: bool = False,
    has_ron_yaku: bool | None = None,
    opp_riichi: bool = False,
    shanten: int = 0,
    wait_live: int = 4,
    dora_red: int = 1,
) -> np.ndarray:
    """Pack exact `compute_world_physics_one` 4x uint32 word (`mahcu_tpu_belief_search.hpp:5895`)."""
    cw = 0
    for f in can_win_faces:
        cw |= 1 << f
    lr = 0
    for f in legal_ron_faces:
        lr |= 1 << f
    is_ten = (cw != 0) if tenpai is None else tenpai
    has_y = (lr != 0) if has_ron_yaku is None else has_ron_yaku
    w0 = cw & 0xFFFFFFFF
    w1 = lr & 0xFFFFFFFF
    w2 = (
        ((cw >> 32) & 1)
        | (((cw >> 33) & 1) << 1)
        | (((lr >> 32) & 1) << 2)
        | (((lr >> 33) & 1) << 3)
        | ((1 << 4) if is_ten else 0)
        | ((1 << 5) if furiten else 0)
        | ((1 << 6) if has_y else 0)
        | ((1 << 7) if opp_riichi else 0)
        | ((min(max(shanten, 0), 8) & 0xFF) << 8)
        | ((min(max(wait_live, 0), 32) & 0xFF) << 16)
        | ((min(max(dora_red, 0), 16) & 0xFF) << 24)
    )
    return np.array([w0, w1, w2, 0], dtype=np.uint32)


def test_match_clustered_delta_stats_exact() -> None:
    """Test 1: exact analytical cluster variance with unequal sizes, zero-delta roots, and C=1."""
    # Unequal cluster sizes: c100 has 1 root, c200 has 3, c300 has 2, c400 has 4 (N = 10, C = 4).
    # Includes 0.0 on agreed roots so Delta averages over ALL roots, not just disagreed roots.
    deltas = np.array([0.05, 0.0, 0.10, -0.04, 0.0, 0.08, 0.0, 0.0, 0.03, -0.02], dtype=np.float64)
    cids = np.array(
        [100, 200, 200, 200, 300, 300, 400, 400, 400, 400],
        dtype=np.int64,
    )
    st = match_clustered_delta_stats(deltas, cids)

    n = float(deltas.size)
    exp_delta = float(np.mean(deltas))
    s_c = np.array([0.05, 0.06, 0.08, 0.01], dtype=np.float64)
    n_c = np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float64)
    c_cnt = 4.0
    exp_se = math.sqrt((c_cnt / (c_cnt - 1.0)) * float(np.sum((s_c - n_c * exp_delta) ** 2))) / n

    assert math.isclose(st["delta"], exp_delta, abs_tol=1.0e-12)
    assert math.isclose(st["se"], exp_se, abs_tol=1.0e-12)
    assert math.isclose(st["pl120_delta"], 120.0 * exp_delta, abs_tol=1.0e-10)
    assert math.isclose(st["pl120_se"], 120.0 * exp_se, abs_tol=1.0e-10)
    assert math.isclose(st["z_score"], exp_delta / exp_se, abs_tol=1.0e-12)
    assert st["n_total"] == 10.0
    assert st["n_disagree"] == 6.0
    assert math.isclose(st["disagree_rate"], 0.6, abs_tol=1.0e-12)
    assert st["n_clusters"] == 4.0

    # Equal cluster size equivalence: SE == std(cluster_means, ddof=1) / sqrt(C).
    eq_d = np.array([0.1, 0.3, -0.2, 0.0, 0.4, 0.2], dtype=np.float64)
    eq_c = np.array([11, 11, 22, 22, 33, 33], dtype=np.int64)
    eq_st = match_clustered_delta_stats(eq_d, eq_c)
    c_means = np.array([0.2, -0.1, 0.3], dtype=np.float64)
    assert math.isclose(eq_st["se"], float(np.std(c_means, ddof=1)) / math.sqrt(3.0), abs_tol=1e-12)

    # Mask + explicit disagree_mask (counts disagreed root even if its rollout delta is 0.0).
    mask = np.array([True, True, True, True, False, False, True, True, True, True])
    dm = np.array([True, True, True, True, False, True, False, False, True, True])
    st_m = match_clustered_delta_stats(deltas, cids, mask=mask, disagree_mask=dm)
    assert st_m["n_total"] == 8.0
    assert st_m["n_disagree"] == 6.0
    assert st_m["n_clusters"] == 3.0

    # Single-cluster edge case (C = 1) and empty-mask edge case (N = 0).
    st_c1 = match_clustered_delta_stats(np.array([0.1, -0.3, 0.2]), np.array([7, 7, 7]))
    assert st_c1["n_clusters"] == 1.0
    assert st_c1["se"] == 0.0
    assert st_c1["z_score"] == 0.0
    st_empty = match_clustered_delta_stats(deltas, cids, mask=np.zeros_like(deltas, dtype=bool))
    assert all(v == 0.0 for v in st_empty.values())


def test_proposal_coverage_and_shortlist_danger_calibration() -> None:
    """Test 2: exact physics bit layout, wait histogram, and per-opp/any-opp danger checks."""
    # G = 2 roots, K = 2 proposal worlds, 3 opponents. Explicitly test faces 32 & 33 in word2!
    pt = np.zeros((2, 3, 4), dtype=np.uint32)
    # Root 0:
    #   opp 0 (Riichi): true waits {0, 32} (2 waits), legal_ron {0, 32}
    #   opp 1 (Non-Riichi, furiten tenpai): true waits {5, 6, 7} (3 waits), legal_ron {} (furiten!)
    #   opp 2 (Non-Riichi, noten): shanten 2
    pt[0, 0] = _pack_phys_seat([0, 32], [0, 32], opp_riichi=True)
    pt[0, 1] = _pack_phys_seat([5, 6, 7], [], furiten=True, has_ron_yaku=True, opp_riichi=False)
    pt[0, 2] = _pack_phys_seat([], [], shanten=2, opp_riichi=False)
    # Root 1:
    #   opp 0 (Non-Riichi): true waits {33} (1 wait), legal_ron {33}
    #   opp 1 (Riichi): true waits {1, 2, 3, 4, 31} (5 waits -> 4+), legal_ron {1, 2, 3, 4, 31}
    #   opp 2 (Non-Riichi, noten)
    pt[1, 0] = _pack_phys_seat([33], [33], opp_riichi=False)
    pt[1, 1] = _pack_phys_seat([1, 2, 3, 4, 31], [1, 2, 3, 4, 31], opp_riichi=True)
    pt[1, 2] = _pack_phys_seat([], [], shanten=1, opp_riichi=False)

    # Verify decode_world_physics_masks bit-for-bit on faces 0..33 including 32 and 33.
    cw_t, lr_t, ten_t, rii_t = decode_world_physics_masks(pt)
    assert int(cw_t[0, 0]) == ((1 << 0) | (1 << 32))
    assert int(lr_t[0, 0]) == ((1 << 0) | (1 << 32))
    assert int(cw_t[0, 1]) == ((1 << 5) | (1 << 6) | (1 << 7))
    assert int(lr_t[0, 1]) == 0
    assert int(cw_t[1, 0]) == (1 << 33)
    assert int(lr_t[1, 0]) == (1 << 33)
    assert bool(ten_t[0, 0]) and bool(ten_t[0, 1]) and (not bool(ten_t[0, 2]))
    assert bool(rii_t[0, 0]) and bool(rii_t[1, 1]) and (not bool(rii_t[1, 0]))

    # Proposals [G=2, K=2, 3, 4]:
    pp = np.zeros((2, 2, 3, 4), dtype=np.uint32)
    # Root 0, k=0: opp0 waits {32} (1w), opp1 noten, opp2 noten
    pp[0, 0, 0] = _pack_phys_seat([32], [32], opp_riichi=True)
    # Root 0, k=1: opp0 waits {0, 10} (2w), opp1 waits {5, 6, 8} (3w), opp2 noten
    pp[0, 1, 0] = _pack_phys_seat([0, 10], [0], opp_riichi=True)
    pp[0, 1, 1] = _pack_phys_seat([5, 6, 8], [5, 6], opp_riichi=False)
    # Root 1, k=0: opp0 noten (misses tenpai!), opp1 waits {1, 2, 3, 4} (4w -> 4+)
    pp[1, 0, 1] = _pack_phys_seat([1, 2, 3, 4], [1, 2], opp_riichi=True)
    # Root 1, k=1: opp0 noten, opp1 waits {2, 31} (2w)
    pp[1, 1, 1] = _pack_phys_seat([2, 31], [31], opp_riichi=True)

    cov = proposal_coverage_metrics(pp, pt, rii_t)
    # True tenpai seats:
    #   Riichi: (0,0) hit ready=1, struct=2/2=1.0, legal_ron=2/2=1.0;
    #           (1,1) hit ready=1, struct=5/5=1.0, legal_ron=3/5=0.6 ({1,2,31} of {1,2,3,4,31})
    assert math.isclose(cov["riichi_ready_cov"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(cov["riichi_struct_wait_cov"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(cov["riichi_legal_ron_cov"], 0.8, abs_tol=1.0e-12)
    #   Non-Riichi: (0,1) hit ready=1, struct=2/3 ({5,6} of {5,6,7}), legal_ron skipped (furiten);
    #               (1,0) miss ready=0, struct=0/1=0.0, legal_ron=0/1=0.0
    assert math.isclose(cov["non_riichi_ready_cov"], 0.5, abs_tol=1.0e-12)
    assert math.isclose(cov["non_riichi_struct_wait_cov"], (2.0 / 3.0) / 2.0, abs_tol=1.0e-12)
    assert math.isclose(cov["non_riichi_legal_ron_cov"], 0.0, abs_tol=1.0e-12)
    #   All: ready=(1+1+1+0)/4=0.75, struct=(1+2/3+0+1)/4, legal_ron=(1+0+0.6)/3
    assert math.isclose(cov["all_ready_cov"], 0.75, abs_tol=1.0e-12)
    assert math.isclose(
        cov["all_struct_wait_cov"], (1.0 + 2.0 / 3.0 + 0.0 + 1.0) / 4.0, abs_tol=1e-12
    )
    assert math.isclose(cov["all_legal_ron_cov"], (1.0 + 0.0 + 0.6) / 3.0, abs_tol=1.0e-12)
    # Wait-cardinality histogram |W| = 1, 2, 3, 4+:
    #   True tenpai hands: |W| = {2, 3, 1, 5} -> 0.25 each!
    assert math.isclose(cov["true_wait_hist_1"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(cov["true_wait_hist_2"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(cov["true_wait_hist_3"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(cov["true_wait_hist_4p"], 0.25, abs_tol=1.0e-12)
    #   Prop tenpai hands: |W| = {1, 2, 3, 4, 2} -> 1:1/5, 2:2/5, 3:1/5, 4+:1/5!
    assert math.isclose(cov["prop_wait_hist_1"], 0.2, abs_tol=1.0e-12)
    assert math.isclose(cov["prop_wait_hist_2"], 0.4, abs_tol=1.0e-12)
    assert math.isclose(cov["prop_wait_hist_3"], 0.2, abs_tol=1.0e-12)
    assert math.isclose(cov["prop_wait_hist_4p"], 0.2, abs_tol=1.0e-12)

    # Exact shortlist_danger_calibration check.
    p_arr = np.array([[0.15, 0.85, 0.50], [0.05, 0.95, 0.20]], dtype=np.float64)
    y_arr = np.array([[0.0, 1.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    v_arr = np.array([[True, True, False], [True, True, True]], dtype=bool)
    cal = shortlist_danger_calibration(p_arr, y_arr, v_arr)
    pv, yv = p_arr[v_arr], y_arr[v_arr]
    assert cal["n_pairs"] == 5.0
    assert math.isclose(cal["brier"], float(np.mean((pv - yv) ** 2)), abs_tol=1.0e-12)
    exp_ll = float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))
    assert math.isclose(cal["log_loss"], exp_ll, abs_tol=1.0e-12)
    # Bins: 0.05->b0 (y=0, |0.05-0|=0.05), 0.15->b1 (y=0, 0.15), 0.20->b2 (y=0, 0.20),
    #       0.85->b8 (y=1, 0.15), 0.95->b9 (y=1, 0.05) -> ECE = (0.05+0.15+0.20+0.15+0.05)/5 = 0.12
    assert math.isclose(cal["ece_10bin"], 0.12, abs_tol=1.0e-12)
    assert math.isclose(cal["mean_pred"], float(np.mean(pv)), abs_tol=1.0e-12)
    assert math.isclose(cal["mean_true"], float(np.mean(yv)), abs_tol=1.0e-12)

    # Per-opponent + any-opponent `p_direct` vs `p_worlds` diagnostic safeguard check.
    desc = np.full((2, 32, 16), -1, dtype=np.int8)
    # Root 0 shortlist: slot 0 = discard face 32 (true Ron by opp 0), slot 1 = discard face 5 (safe: opp1 furiten), slot 2 = CHI (ignored!)
    desc[0, 0, DESC_COL_KIND], desc[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 32
    desc[0, 1, DESC_COL_KIND], desc[0, 1, DESC_COL_PRIMARY_FACE] = KIND_TSUMOGIRI, 5
    desc[0, 2, DESC_COL_KIND], desc[0, 2, DESC_COL_PRIMARY_FACE] = KIND_CHI, 5
    # Root 1 shortlist: slot 0 = riichi discard face 33 (true Ron by opp 0), slot 1 = discard face 31 (true Ron by opp 1)
    desc[1, 0, DESC_COL_KIND], desc[1, 0, DESC_COL_PRIMARY_FACE] = KIND_RIICHI_DISCARD, 33
    desc[1, 1, DESC_COL_KIND], desc[1, 1, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 31
    cands = [np.array([0, 1, 2], dtype=np.int32), np.array([0, 1], dtype=np.int32)]
    weights = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float64)

    # Good calibrated b2_danger beats worlds (worlds miss face 33 and assign 0.5 to furiten face 5).
    b2_good = np.full((2, 3, 34), 0.05, dtype=np.float64)
    b2_good[0, 0, 32] = 0.90
    b2_good[1, 0, 33] = 0.90
    b2_good[1, 1, 31] = 0.90
    cmp_good = compare_shortlist_danger_sources(pp, weights, pt, desc, cands, b2_good)
    assert cmp_good["worlds_any"]["n_pairs"] == 4.0
    assert cmp_good["worlds_per_opp"]["n_pairs"] == 12.0
    assert cmp_good["direct_any"]["n_pairs"] == 4.0
    assert cmp_good["direct_per_opp"]["n_pairs"] == 12.0
    assert cmp_good["direct_beats_worlds_any"] is True
    assert cmp_good["direct_beats_worlds_per_opp"] is True
    assert cmp_good["direct_minus_worlds_any_brier"] < 0.0
    assert cmp_good["direct_minus_worlds_per_opp_log_loss"] < 0.0

    # Bad inverted b2_danger loses on BOTH any-opponent and per-opponent danger.
    b2_bad = np.full((2, 3, 34), 0.05, dtype=np.float64)
    b2_bad[0, :, 5] = 0.85
    cmp_bad = compare_shortlist_danger_sources(pp, weights, pt, desc, cands, b2_bad)
    assert cmp_bad["direct_beats_worlds_any"] is False
    assert cmp_bad["direct_beats_worlds_per_opp"] is False
    assert cmp_bad["direct_minus_worlds_any_brier"] > 0.0
    assert cmp_bad["direct_minus_worlds_per_opp_brier"] > 0.0

    # Wrong-seat b2_danger (blames wrong opponent) is caught by per_opp even if any_opp looks close.
    b2_wrong_seat = np.full((2, 3, 34), 0.05, dtype=np.float64)
    b2_wrong_seat[0, 2, 32] = 0.90
    b2_wrong_seat[1, 2, 33] = 0.90
    b2_wrong_seat[1, 2, 31] = 0.90
    cmp_ws = compare_shortlist_danger_sources(pp, weights, pt, desc, cands, b2_wrong_seat)
    assert cmp_ws["direct_beats_worlds_per_opp"] is False
    assert cmp_ws["direct_minus_worlds_per_opp_brier"] > 0.0


def test_fit_infonce_safebayes_calibration_recovery_and_masking() -> None:
    """Test 3: recover (alpha*, beta*) on independent & duplicate-counting cases + dup masking."""
    rng = np.random.default_rng(20261226)
    n_rows, k_tot = 2500, 32

    def _sample_true_to_col0(
        s_raw: np.ndarray, l_raw: np.ndarray, a_t: float, b_t: float
    ) -> tuple[np.ndarray, np.ndarray]:
        z = a_t * s_raw + b_t * l_raw
        z -= np.max(z, axis=1, keepdims=True)
        p = np.exp(z)
        p /= np.sum(p, axis=1, keepdims=True)
        cdf = np.cumsum(p, axis=1)
        u = rng.random((n_rows, 1))
        pos = np.clip(np.sum(u > cdf, axis=1), 0, k_tot - 1)
        s_out, l_out = s_raw.copy(), l_raw.copy()
        rows = np.arange(n_rows)
        s_out[rows, 0], s_out[rows, pos] = s_raw[rows, pos], s_raw[rows, 0]
        l_out[rows, 0], l_out[rows, pos] = l_raw[rows, pos], l_raw[rows, 0]
        return s_out, l_out

    # Case A: Independent evidence (alpha* = 1.25, beta* = 0.45 > 0).
    s_a_raw = rng.normal(0.0, 1.0, size=(n_rows, k_tot))
    l_a_raw = rng.normal(0.0, 1.0, size=(n_rows, k_tot))
    s_a, l_a = _sample_true_to_col0(s_a_raw, l_a_raw, 1.25, 0.45)
    cal_a = fit_infonce_safebayes_calibration(s_a, l_a)
    assert abs(cal_a["alpha_star"] - 1.25) < 0.08
    assert abs(cal_a["beta_star"] - 0.45) < 0.08
    assert cal_a["grad_norm"] < 1.0e-8
    cfgs_a = cal_a["configs"]
    assert cfgs_a["optimal"]["nll"] <= cfgs_a["infonce_only"]["nll"] - 0.05
    assert cfgs_a["optimal"]["nll"] <= cfgs_a["safebayes_only"]["nll"] - 0.50
    assert cfgs_a["optimal"]["nll"] <= cfgs_a["naive_sum"]["nll"] + 1.0e-12
    assert (
        0.0
        <= cfgs_a["optimal"]["top1"]
        <= cfgs_a["optimal"]["top5"]
        <= cfgs_a["optimal"]["top16"]
        <= 1.0
    )
    assert 1.0 <= cfgs_a["optimal"]["ess"] <= float(k_tot)

    # Case B: Pure duplicate double-counting (true beta* = 0.0; log_l_sb is noisy copy of s_nce).
    s_b_raw = rng.normal(0.0, 1.0, size=(n_rows, k_tot))
    l_b_raw = 0.9 * s_b_raw + 0.6 * rng.normal(0.0, 1.0, size=(n_rows, k_tot))
    s_b, l_b = _sample_true_to_col0(s_b_raw, l_b_raw, 1.05, 0.0)
    cal_b = fit_infonce_safebayes_calibration(s_b, l_b)
    assert abs(cal_b["alpha_star"] - 1.05) < 0.10
    assert abs(cal_b["beta_star"]) < 0.08
    assert cal_b["grad_norm"] < 1.0e-8
    assert cal_b["configs"]["naive_sum"]["nll"] > cal_b["configs"]["infonce_only"]["nll"] + 0.02
    assert cal_b["configs"]["optimal"]["nll"] <= cal_b["configs"]["infonce_only"]["nll"] + 1.0e-12

    # Case C: Duplicate-negative masking via -1e30 completely ignores masked adversarial columns.
    s_base = s_a[:400, :16]
    l_base = l_a[:400, :16]
    cal_clean = fit_infonce_safebayes_calibration(s_base, l_base)
    s_aug = np.concatenate([s_base, np.full((400, 2), 999.0)], axis=1)
    l_aug = np.concatenate([l_base, np.full((400, 2), 999.0)], axis=1)
    dup = np.zeros((400, 18), dtype=bool)
    dup[:, 16:18] = True
    cal_masked = fit_infonce_safebayes_calibration(s_aug, l_aug, dup_mask=dup)
    assert cal_masked["n_masked_neg"] == 800
    assert math.isclose(cal_masked["alpha_star"], cal_clean["alpha_star"], abs_tol=1.0e-10)
    assert math.isclose(cal_masked["beta_star"], cal_clean["beta_star"], abs_tol=1.0e-10)
    for k_name in ("infonce_only", "safebayes_only", "naive_sum", "optimal"):
        for mk in ("nll", "top1", "top5", "top16", "mean_rank", "ess"):
            assert math.isclose(
                cal_masked["configs"][k_name][mk], cal_clean["configs"][k_name][mk], abs_tol=1.0e-10
            )


def test_soft_entropy_balance_weights_kkt_infeasible_and_ess_floor() -> None:
    """Test 4: Soft Entropy Balancing KKT optimality, moment reduction, infeasible target, ESS floor."""
    rng = np.random.default_rng(777)
    k_sz, d_sz = 64, 4
    phi = rng.binomial(1, 0.35, size=(k_sz, d_sz)).astype(np.float64)
    w0 = rng.dirichlet(np.full(k_sz, 2.0))
    mu_0 = w0 @ phi
    mu_target = np.clip(mu_0 + np.array([0.20, -0.15, 0.18, -0.12]), 0.05, 0.95)
    lam = np.array([15.0, 20.0, 10.0, 25.0], dtype=np.float64)

    # 4a: Feasible target with unconstrained ESS (ess_floor=0.0 -> exact KKT dual optimum).
    w_opt, info = soft_entropy_balance_weights_np(phi, mu_target, w0, lam=lam, ess_floor=0.0)
    assert math.isclose(float(np.sum(w_opt)), 1.0, abs_tol=1.0e-12)
    assert bool(np.all(w_opt >= 0.0))
    err_before = float(np.linalg.norm(mu_0 - mu_target))
    err_after = float(np.linalg.norm((w_opt @ phi) - mu_target))
    assert err_after < 0.5 * err_before
    # Independently verify KKT dual optimality: grad g(nu*) = E_w[phi] - mu + nu* / lam == 0.
    nu_star = np.asarray(info["nu_star"], dtype=np.float64)
    kkt_grad = (w_opt @ phi - mu_target) + nu_star / lam
    assert float(np.linalg.norm(kkt_grad)) < 1.0e-6
    assert info["grad_norm"] < 1.0e-6

    # 4b: Out-of-hull infeasible target (phi in {0, 1}, mu in {3.0, -2.0, 4.0, -1.5}) -> finite, no divergence!
    mu_infeas = np.array([3.0, -2.0, 4.0, -1.5], dtype=np.float64)
    w_inf, info_inf = soft_entropy_balance_weights_np(
        phi, mu_infeas, w0=None, lam=5.0, ess_floor=0.0
    )
    assert bool(np.all(np.isfinite(w_inf))) and bool(np.all(np.isfinite(info_inf["nu_star"])))
    assert math.isclose(float(np.sum(w_inf)), 1.0, abs_tol=1.0e-12)
    kkt_inf = (w_inf @ phi - mu_infeas) + np.asarray(info_inf["nu_star"]) / 5.0
    assert float(np.linalg.norm(kkt_inf)) < 1.0e-6
    assert float(np.linalg.norm(w_inf @ phi - mu_infeas)) < float(
        np.linalg.norm(np.mean(phi, axis=0) - mu_infeas)
    )

    # 4c: Strict ESS floor enforcement across tight floors (uniform & spiked w0).
    for ef in (0.25, 0.50, 0.80):
        w_ef, info_ef = soft_entropy_balance_weights_np(
            phi, mu_infeas, w0=None, lam=200.0, ess_floor=ef
        )
        ess = 1.0 / float(np.sum(w_ef * w_ef))
        assert ess >= ef * k_sz - 1.0e-9
        assert math.isclose(info_ef["ess"], ess, abs_tol=1.0e-9)
        assert math.isclose(float(np.sum(w_ef)), 1.0, abs_tol=1.0e-12)

    # Already-spiked prior w0 (ESS < ess_floor * K) still strictly satisfies ESS(w) >= ess_floor * K.
    w_spiked = np.full(k_sz, 1.0e-3, dtype=np.float64)
    w_spiked[0] = 0.95
    w_spiked /= float(np.sum(w_spiked))
    w_guard, _ = soft_entropy_balance_weights_np(
        phi, mu_target, w0=w_spiked, lam=50.0, ess_floor=0.40
    )
    assert (1.0 / float(np.sum(w_guard * w_guard))) >= 0.40 * k_sz - 1.0e-9

    # 4d: _apply_seb_shortlist_weights smoke check.
    pp = np.zeros((1, 8, 3, 4), dtype=np.uint32)
    for k in range(2):
        pp[0, k, 0] = _pack_phys_seat([4], [4], opp_riichi=True)
    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    desc[0, 0, DESC_COL_KIND], desc[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 4
    w_in = np.full((1, 8), 0.125, dtype=np.float64)
    b2_d = np.zeros((1, 3, 34), dtype=np.float64)
    b2_d[0, 0, 4] = 0.65
    w_seb = _apply_seb_shortlist_weights(
        pp, w_in, b2_d, desc, [np.array([0], dtype=np.int32)], seb_lam=20.0, seb_ef=0.25
    )
    assert float(np.sum(w_seb[0, :2])) > 0.25
    assert (1.0 / float(np.sum(w_seb[0] * w_seb[0]))) >= 0.25 * 8 - 1.0e-9


def test_cli_argparse_seed_guard_and_vmem_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test 5: CLI argparse smoke (`collect`, `compare`, `calibrate-sb`) + 81000/91000 guard."""
    ap = build_arg_parser()

    a_col = ap.parse_args(
        [
            "collect",
            "--cand-ckpt",
            "c.st",
            "--opp-type",
            "mortal0308",
            "--opp-ckpt",
            "m.pth",
            "--out",
            "b.npz",
        ]
    )
    assert a_col.cmd == "collect"
    assert a_col.seed == 95000
    assert a_col.num_roots == 2048
    assert math.isclose(a_col.inside_frac, 0.625)

    a_cmp = ap.parse_args(
        [
            "compare",
            "--bank",
            "b.npz",
            "--cand-ckpt",
            "c.st",
            "--config-a",
            '{"k_worlds": 0}',
            "--config-b",
            '{"k_worlds": 64, "seb_lam": 20.0}',
        ]
    )
    assert a_cmp.cmd == "compare"
    assert a_cmp.k_eval == 16
    assert _load_config_override(a_cmp.config_a) == {"k_worlds": 0}
    assert _load_config_override(a_cmp.config_b) == {"k_worlds": 64, "seb_lam": 20.0}
    with pytest.raises(TypeError, match="JSON object"):
        _load_config_override("[1, 2, 3]")

    a_cal = ap.parse_args(
        [
            "calibrate-sb",
            "--bank",
            "b.npz",
            "--cand-ckpt",
            "c.st",
            "--infonce-ckpt",
            "ic.st",
            "--constructive-tenpai",
        ]
    )
    assert a_cal.cmd == "calibrate-sb"
    assert a_cal.k_prop == 192
    assert a_cal.constructive_tenpai is True

    # Strict 81000 / 91000 rejection guard (both direct validator & CLI entrypoints).
    assert validate_blind_fork_seed(95000) == 95000
    for bad_seed in (81000, 91000):
        with pytest.raises(ValueError, match="forbidden"):
            validate_blind_fork_seed(bad_seed)
        with pytest.raises(ValueError, match="forbidden"):
            main(
                [
                    "collect",
                    "--cand-ckpt",
                    "c.st",
                    "--opp-ckpt",
                    "m.pth",
                    "--out",
                    "b.npz",
                    "--seed",
                    str(bad_seed),
                ]
            )
        with pytest.raises(ValueError, match="forbidden"):
            main(
                [
                    "compare",
                    "--bank",
                    "b.npz",
                    "--cand-ckpt",
                    "c.st",
                    "--eval-seed",
                    str(bad_seed),
                ]
            )
        with pytest.raises(ValueError, match="forbidden"):
            main(
                [
                    "calibrate-sb",
                    "--bank",
                    "b.npz",
                    "--cand-ckpt",
                    "c.st",
                    "--infonce-ckpt",
                    "ic.st",
                    "--seed",
                    str(bad_seed),
                ]
            )

    # 96 MiB TPU scoped VMEM env injection helper is exact and idempotent.
    monkeypatch.delenv("LIBTPU_INIT_ARGS", raising=False)
    v1 = _ensure_tpu_vmem_96mib()
    assert "--xla_tpu_scoped_vmem_limit_kib=98304" in v1
    v2 = _ensure_tpu_vmem_96mib()
    assert v2 == v1
    assert os.environ["LIBTPU_INIT_ARGS"] == v1


def test_nwm_decode_danger_bias_and_w_true_valid_denominator() -> None:
    """Test 6: Theorems #2-#7 NWM decode + Theorems #16-#18 danger bias & w_true_valid filtering."""
    import jax.numpy as jnp

    # (a) b2_danger_pos_weight="1.0" with b2_pos_weight="4.0" yields exact b2_danger_bias == 0.0.
    meta_probe = {"b2_pos_weight": "4.0", "b2_danger_pos_weight": "1.0"}
    assert math.isclose(resolve_b2_logit_bias(hero_meta=meta_probe), -math.log(4.0), abs_tol=1e-12)
    assert resolve_b2_danger_logit_bias(hero_meta=meta_probe) == 0.0
    # Fallback to b2_bias when b2_danger_pos_weight is absent (legacy checkpoint).
    meta_legacy = {"b2_pos_weight": "4.0"}
    assert math.isclose(
        resolve_b2_danger_logit_bias(hero_meta=meta_legacy), -math.log(4.0), abs_tol=1e-12
    )
    # Explicit non-unit b2_danger_pos_weight overrides wait bias.
    meta_custom = {"b2_pos_weight": "4.0", "b2_danger_pos_weight": "2.5"}
    assert math.isclose(
        resolve_b2_danger_logit_bias(hero_meta=meta_custom), -math.log(2.5), abs_tol=1e-12
    )

    # (b) b2_mode="norm_wait_mass" sets b2_logit_bias=0.0 and decodes exp(z - logaddexp(0, lse)).
    meta_nwm = {
        "b2_mode": "norm_wait_mass",
        "b2_pos_weight": "4.0",
        "b2_danger_pos_weight": "1.0",
    }
    assert is_nwm_b2_meta(meta_nwm) is True
    assert is_nwm_b2_meta(meta_legacy) is False
    assert is_nwm_b2_meta(None) is False
    assert (
        resolve_b2_logit_bias(hero_meta=meta_nwm, infonce_meta={"b2_logit_bias": "-1.386"}) == 0.0
    )
    assert resolve_b2_danger_logit_bias(hero_meta=meta_nwm) == 0.0

    z = np.full((2, 3, 34), -4.0, dtype=np.float32)
    z[0, 0, :4] = 1.5
    z[1, 2, 10] = 0.25
    p_nwm = np.asarray(decode_b2_wait_probs_jax(jnp.asarray(z), is_nwm=True), dtype=np.float64)
    p_sig = np.asarray(decode_b2_wait_probs_jax(jnp.asarray(z), is_nwm=False), dtype=np.float64)
    z64 = z.astype(np.float64)
    mx = np.max(z64, axis=-1, keepdims=True)
    lse = mx + np.log(np.sum(np.exp(z64 - mx), axis=-1, keepdims=True))
    expected_nwm = np.exp(z64 - np.logaddexp(0.0, lse))
    expected_sig = 1.0 / (1.0 + np.exp(-z64))
    np.testing.assert_allclose(p_nwm, expected_nwm, atol=1.0e-6)
    np.testing.assert_allclose(p_sig, expected_sig, atol=1.0e-6)
    # 4 high-logit waits must sum to sigmoid(lse) < 1.0 under NWM, whereas sigmoid sums > 3.2!
    assert float(np.sum(p_nwm[0, 0])) < 1.0
    assert float(np.sum(p_sig[0, 0])) > 3.2

    # Verify sample_hard_worlds forwards b2_is_nwm=True (and forces b2_logit_bias=0.0) when enabled,
    # and omits b2_is_nwm when False for mock compatibility.
    seen_kw: list[dict[str, Any]] = []

    class _SpyMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, sp: Any, sb_list: list[bytes], *args: Any, **kw: Any
        ) -> dict[str, Any]:
            del sp, args
            seen_kw.append(dict(kw))
            g, k = len(sb_list), int(kw["K"])
            return {
                "worlds_4x37": np.zeros((g, k, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, k), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, k), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

    class _DummyCfg:
        oracle_belief = False
        k_worlds = 4
        k_prop = 4
        sqmc_stage0 = False
        constructive_tenpai = False
        safebayes_eta = 0.0

    class _DummyTel:
        riichi_invalid_worlds = 0

    tok_d = np.zeros((2, 39, 128), dtype=np.uint16)
    sample_hard_worlds(
        cfg=_DummyCfg(),
        mext=_SpyMext(),
        sp=None,
        telemetry=_DummyTel(),
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"a", b"b"],
        tok_h=tok_d,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=11,
        b2_is_nwm=False,
    )
    assert "b2_is_nwm" not in seen_kw[0]
    assert math.isclose(seen_kw[0]["b2_logit_bias"], -math.log(4.0), abs_tol=1e-12)

    class _NwmActor:
        b2_is_nwm = True

        def __call__(self, *_a: Any) -> dict[str, Any]:
            return {}

    sample_hard_worlds(
        cfg=_DummyCfg(),
        mext=_SpyMext(),
        sp=None,
        telemetry=_DummyTel(),
        b2_logit_bias=-math.log(4.0),
        infonce_score_fn=None,
        infonce_params=None,
        infonce_use_physics=False,
        sharding=None,
        sb_list=[b"a", b"b"],
        tok_h=tok_d,
        b1_h=None,
        b2_h=None,
        enc_h=None,
        seed_u64=12,
        root_actor_fn=_NwmActor(),
    )
    assert seen_kw[1].get("b2_is_nwm") is True
    assert seen_kw[1]["b2_logit_bias"] == 0.0

    # (c) w_true_valid == 0 rows must be excluded from ALL compare stratum denominators & means.
    # 6 rows: rows 0..3 valid (deltas [0.10, 0.20, 0.30, 0.40]), rows 4..5 invalid (forced 0.0).
    deltas = np.array([0.10, 0.20, 0.30, 0.40, 0.0, 0.0], dtype=np.float64)
    cids = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    margins = np.array([0.5, 1.0, 2.5, 3.0, 0.5, 2.5], dtype=np.float64)
    opp_rii = np.array(
        [[1, 0, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1]],
        dtype=np.uint8,
    )
    is_thr = np.array([1, 1, 0, 0, 1, 1], dtype=np.uint8)
    w_tv = np.array([1, 1, 1, 1, 0, 0], dtype=np.uint8)
    dis_m = np.array([True, True, True, True, False, False], dtype=bool)
    splits = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, is_thr, w_tv, dis_m, margin_thr=2.0
    )
    assert splits["all"]["n_total"] == 4.0
    assert math.isclose(splits["all"]["delta"], 0.25, abs_tol=1.0e-12)
    assert splits["inside_gate"]["n_total"] == 2.0
    assert math.isclose(splits["inside_gate"]["delta"], 0.15, abs_tol=1.0e-12)
    assert splits["outside_gate"]["n_total"] == 2.0
    assert math.isclose(splits["outside_gate"]["delta"], 0.35, abs_tol=1.0e-12)
    assert splits["opp_riichi"]["n_total"] == 2.0
    assert math.isclose(splits["opp_riichi"]["delta"], 0.20, abs_tol=1.0e-12)
    assert splits["threat"]["n_total"] == 2.0
    assert math.isclose(splits["threat"]["delta"], 0.15, abs_tol=1.0e-12)


def _run_all_if_direct() -> int:
    tests: list[Any] = [
        test_match_clustered_delta_stats_exact,
        test_proposal_coverage_and_shortlist_danger_calibration,
        test_fit_infonce_safebayes_calibration_recovery_and_masking,
        test_soft_entropy_balance_weights_kkt_infeasible_and_ess_floor,
        test_nwm_decode_danger_bias_and_w_true_valid_denominator,
    ]
    for fn in tests:
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all_if_direct())
