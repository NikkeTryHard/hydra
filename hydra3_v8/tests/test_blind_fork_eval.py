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
    DESC_COL_PRIMARY_RED,
    KIND_CHI,
    KIND_DISCARD,
    KIND_RIICHI_DISCARD,
    KIND_TSUMOGIRI,
    decode_b2_wait_probs_jax,
    infonce_systematic_resample_np,
    is_nwm_b2_meta,
    resolve_b2_danger_logit_bias,
    resolve_b2_logit_bias,
    sample_hard_worlds,
)
from hydra3_v8.blind_fork_eval import (  # noqa: E402
    STRATUM_INSIDE_GATE,
    STRATUM_OUTSIDE_CALM,
    STRATUM_OUTSIDE_THREAT,
    _apply_seb_shortlist_weights,
    _compute_weighted_dealin_batch,
    _condition_worlds_on_truth_mask,
    _ensure_tpu_vmem_96mib,
    _eval_config_on_bank,
    _load_config_override,
    _make_grouped_kfold_indices,
    _resolve_cv_group_ids,
    _run_hreal_eval_pairs,
    _validate_cfg_override_keys,
    build_arg_parser,
    compare_shortlist_danger_sources,
    compute_compare_stratum_splits,
    compute_ht_stratum_weights,
    compute_stage0_settlement_and_reversal_metrics,
    decode_world_physics_masks,
    evaluate_runtime_ess_tempered_oof,
    extract_bank_ht_weights,
    extract_world_summary_physics_4d,
    fit_dep_phys_frozen_scale,
    fit_deployment_pool_residual,
    fit_infonce_safebayes_calibration,
    grade_paired_disagreements_symmetric,
    main,
    make_quad_cluster_id,
    match_clustered_delta_stats,
    plan_stratified_reservoir_batch,
    proposal_coverage_metrics,
    resolve_bank_root_ids,
    resolve_eval_rollout_portfolio,
    run_calibrate_sb,
    run_compare,
    run_diagnose_gap,
    shortlist_danger_calibration,
    shortlist_proposal_capacity_stages,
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


def test_stratified_reservoir_batch_exact_cap_and_uniform_inclusion() -> None:
    """Fix 1: pending-batch quota tracking prevents overfill and gives exact Algorithm R probs."""
    quotas = (5, 3, 2)
    strata: list[list[int]] = [[], [], []]
    seen = [0, 0, 0]
    rng = np.random.default_rng(12345)

    # Single massive batch (30 inside, 20 threat, 10 calm) must NEVER overfill past (5, 3, 2).
    batch1 = (
        [(i, STRATUM_INSIDE_GATE) for i in range(30)]
        + [(100 + i, STRATUM_OUTSIDE_THREAT) for i in range(20)]
        + [(200 + i, STRATUM_OUTSIDE_CALM) for i in range(10)]
    )
    picks1 = plan_stratified_reservoir_batch(batch1, quotas, [len(s) for s in strata], seen, rng)
    for item_id, sid, slot in picks1:
        if slot < len(strata[sid]):
            strata[sid][slot] = item_id
        else:
            assert slot == len(strata[sid])
            strata[sid].append(item_id)
    assert [len(s) for s in strata] == [5, 3, 2]
    assert sum(len(s) for s in strata) == 10
    assert seen == [30, 20, 10]
    assert len(set(strata[0])) == 5 and len(set(strata[1])) == 3 and len(set(strata[2])) == 2

    # Crossing quota mid-batch (cur_len=3, quota=5, incoming=12) + zero-quota stratum seen tracking.
    strata2: list[list[int]] = [[0, 1, 2], [], []]
    seen2 = [3, 0, 0]
    batch2 = [(10 + i, STRATUM_INSIDE_GATE) for i in range(12)] + [
        (50 + i, STRATUM_OUTSIDE_CALM) for i in range(4)
    ]
    picks2 = plan_stratified_reservoir_batch(
        batch2, (5, 0, 0), [len(s) for s in strata2], seen2, rng
    )
    for item_id, sid, slot in picks2:
        if slot < len(strata2[sid]):
            strata2[sid][slot] = item_id
        else:
            assert slot == len(strata2[sid])
            strata2[sid].append(item_id)
    assert [len(s) for s in strata2] == [5, 0, 0]
    assert seen2 == [15, 0, 4]

    # Exact uniform inclusion probability min(1, q / N) = 6 / 24 = 0.25 across multi-batch stream.
    n_trials, n_items, q_lim = 4000, 24, 6
    hit_counts = np.zeros(n_items, dtype=np.int64)
    rng_mc = np.random.default_rng(20261226)
    batch_slices = ((0, 4), (4, 15), (15, 24))
    for _ in range(n_trials):
        res: list[int] = []
        s_cnt = [0, 0, 0]
        for lo, hi in batch_slices:
            b_items = [(idx, STRATUM_INSIDE_GATE) for idx in range(lo, hi)]
            for item_id, _, slot in plan_stratified_reservoir_batch(
                b_items, (q_lim, 0, 0), [len(res), 0, 0], s_cnt, rng_mc
            ):
                if slot < len(res):
                    res[slot] = item_id
                else:
                    res.append(item_id)
        assert len(res) == q_lim
        for item_id in res:
            hit_counts[item_id] += 1
    emp_probs = hit_counts / float(n_trials)
    assert float(np.max(np.abs(emp_probs - (q_lim / n_items)))) < 0.025


def test_horvitz_thompson_stratum_weighting_unbiased_and_clustered_se() -> None:
    """Fix 2: HT reweighting recovers exact deployment mean & linearized clustered SE."""
    # Natural population: seen=[200, 100, 700] (20% inside, 10% threat, 70% calm),
    # oversampled bank: kept=[12, 6, 2] (60% inside, 30% threat, 10% calm).
    seen = np.array([200, 100, 700], dtype=np.int64)
    kept = np.array([12, 6, 2], dtype=np.int64)
    sids = np.array(
        [STRATUM_INSIDE_GATE] * 12 + [STRATUM_OUTSIDE_THREAT] * 6 + [STRATUM_OUTSIDE_CALM] * 2,
        dtype=np.int64,
    )
    margins = np.array([0.5] * 12 + [2.5] * 6 + [3.0] * 2, dtype=np.float64)
    is_thr = np.array([0] * 12 + [1] * 6 + [0] * 2, dtype=np.uint8)
    opp_rii = np.zeros((20, 3), dtype=np.uint8)
    w_tv = np.ones(20, dtype=np.uint8)
    # 5 clusters with unequal stratum mix and exact per-stratum means: in=0.20, out_t=0.50, out_c=-0.10.
    deltas = np.array(
        [0.10, 0.30, 0.15, 0.25, 0.20, 0.20, 0.05, 0.35, 0.10, 0.30, 0.18, 0.22]
        + [0.40, 0.60, 0.45, 0.55, 0.35, 0.65]
        + [-0.20, 0.00],
        dtype=np.float64,
    )
    cids = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 1, 2, 1, 2, 3, 4, 5, 3, 4, 5], dtype=np.int64)
    dis_m = deltas != 0.0

    w_ht = compute_ht_stratum_weights(sids, seen, kept)
    np.testing.assert_allclose(w_ht[:12], 200.0 / 12.0)
    np.testing.assert_allclose(w_ht[12:18], 100.0 / 6.0)
    np.testing.assert_allclose(w_ht[18:], 700.0 / 2.0)

    bm = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, is_thr, w_tv, dis_m, margin_thr=2.0
    )
    ht = compute_compare_stratum_splits(
        deltas, cids, margins, opp_rii, is_thr, w_tv, dis_m, margin_thr=2.0, weights=w_ht
    )

    # Unweighted bank_mixture is strongly biased (+0.26 all, +0.35 outside); HT is exact!
    exp_ht_all = (200.0 * 0.20 + 100.0 * 0.50 + 700.0 * (-0.10)) / 1000.0
    exp_ht_out = (100.0 * 0.50 + 700.0 * (-0.10)) / 800.0
    assert math.isclose(bm["all"]["delta"], 0.26, abs_tol=1.0e-12)
    assert math.isclose(ht["all"]["delta"], exp_ht_all, abs_tol=1.0e-12)
    assert math.isclose(bm["outside_gate"]["delta"], 0.35, abs_tol=1.0e-12)
    assert math.isclose(ht["outside_gate"]["delta"], exp_ht_out, abs_tol=1.0e-12)
    # Single-stratum inside_gate has constant weights so HT == unweighted.
    assert math.isclose(ht["inside_gate"]["delta"], bm["inside_gate"]["delta"], abs_tol=1.0e-12)
    assert math.isclose(ht["inside_gate"]["se"], bm["inside_gate"]["se"], abs_tol=1.0e-12)

    # Independent verification of Taylor-linearized weighted clustered SE.
    w_sum = float(np.sum(w_ht))
    resids = np.array(
        [float(np.sum(w_ht[cids == c] * (deltas[cids == c] - exp_ht_all))) for c in range(1, 6)],
        dtype=np.float64,
    )
    exp_se = math.sqrt((5.0 / 4.0) * float(np.sum(resids * resids))) / w_sum
    assert math.isclose(ht["all"]["se"], exp_se, abs_tol=1.0e-12)
    assert math.isclose(
        ht["all"]["paired_decision_utility_delta"], 120.0 * exp_ht_all, abs_tol=1.0e-10
    )
    assert math.isclose(ht["all"]["paired_decision_utility_se"], 120.0 * exp_se, abs_tol=1.0e-10)
    assert math.isclose(ht["all"]["pl120_delta"], 120.0 * exp_ht_all, abs_tol=1.0e-10)
    assert math.isclose(ht["all"]["pl120_se"], 120.0 * exp_se, abs_tol=1.0e-10)

    # extract_bank_ht_weights works from arrays, meta fallback, and returns (None, None) for legacy.
    bank_arr = {"stratum_id": sids, "stratum_seen_cnt": seen, "stratum_kept_cnt": kept}
    w_ex, sw_ex = extract_bank_ht_weights(bank_arr, {}, margin_thr=2.0)
    assert w_ex is not None and sw_ex is not None
    np.testing.assert_allclose(w_ex, w_ht)
    bank_meta_only = {"margin": margins, "is_threat": is_thr}
    meta_only = {"stratum_seen_cnt": seen.tolist(), "stratum_kept_cnt": kept.tolist()}
    w_ex2, _ = extract_bank_ht_weights(bank_meta_only, meta_only, margin_thr=2.0)
    assert w_ex2 is not None
    np.testing.assert_allclose(w_ex2, w_ht)
    assert extract_bank_ht_weights(bank_meta_only, {}, margin_thr=2.0) == (None, None)


def test_shared_deal_quad_cluster_id_and_se_capture() -> None:
    """Fix 3: `(opp_id, quad_id)` groups all 4 seat rotations and prevents SE underestimation."""
    # All 4 seat rotations of a quad produce one shared cluster ID; distinct opps never collide.
    q_m0_d0 = make_quad_cluster_id("mortal0308", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    q_m0_d1 = make_quad_cluster_id("mortal0308", lane_quad=7, lane_dir=1, indep_dir_seeds=True)
    q_e1_d0 = make_quad_cluster_id("epsilon760", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    q_h7_d0 = make_quad_cluster_id("hydra711", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    q_v71_d0 = make_quad_cluster_id("v71", lane_quad=7, lane_dir=0, indep_dir_seeds=True)
    assert q_m0_d0 != q_m0_d1
    assert q_m0_d0 != q_e1_d0
    assert q_h7_d0 == q_v71_d0
    assert q_h7_d0 != q_m0_d0
    # Coupled directions (indep_dir_seeds=False) share deals so dir=0 and dir=1 merge into one ID.
    assert make_quad_cluster_id(
        "mortal0308", lane_quad=7, lane_dir=0, indep_dir_seeds=False
    ) == make_quad_cluster_id("mortal0308", lane_quad=7, lane_dir=1, indep_dir_seeds=False)

    # Shared-deal correlation across 4 seat rotations: quad clustering yields exact ~2x larger SE
    # than the legacy per-rotation ID `(dir << 24) | (quad << 2) | seat`.
    n_quads = 16
    rng = np.random.default_rng(99)
    quad_effects = rng.normal(0.05, 0.25, size=n_quads)
    deltas = np.repeat(quad_effects, 4)
    quad_cids = np.array(
        [make_quad_cluster_id("mortal0308", q, 0) for q in range(n_quads) for _ in range(4)],
        dtype=np.int64,
    )
    rot_cids = np.array(
        [(q << 2) | s for q in range(n_quads) for s in range(4)],
        dtype=np.int64,
    )
    st_quad = match_clustered_delta_stats(deltas, quad_cids)
    st_rot = match_clustered_delta_stats(deltas, rot_cids)
    assert st_quad["n_clusters"] == float(n_quads)
    assert st_rot["n_clusters"] == float(4 * n_quads)
    assert math.isclose(
        st_quad["se"], float(np.std(quad_effects, ddof=1)) / math.sqrt(n_quads), abs_tol=1.0e-12
    )
    assert st_quad["se"] > 1.9 * st_rot["se"]


def test_valid_true_filtering_across_coverage_danger_and_high_value_ron() -> None:
    """Fix 5: `w_true_valid == 0` rows excluded from coverage, |W| hist, danger + mangan+ Ron."""
    # 2 valid roots + 2 invalid roots (w_true_valid=0 with zero phys_true & high fake proposals).
    pt_valid = np.zeros((2, 3, 4), dtype=np.uint32)
    pt_valid[0, 0] = _pack_phys_seat([4, 5], [4, 5], opp_riichi=True, dora_red=4)
    pt_valid[1, 1] = _pack_phys_seat([12], [12], opp_riichi=False, dora_red=3)
    pt_all = np.concatenate([pt_valid, np.zeros((2, 3, 4), dtype=np.uint32)], axis=0)

    pp_valid = np.zeros((2, 2, 3, 4), dtype=np.uint32)
    # Root 0: k=0 hits face 4 with dora_red=3 (mangan+ hit); k=1 hits face 5 with dora_red=1 (cheap!).
    pp_valid[0, 0, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=3)
    pp_valid[0, 1, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=1)
    # Root 1: k=0 hits face 12 ONLY with dora_red=1 (misses high-value mangan+ danger!).
    pp_valid[1, 0, 1] = _pack_phys_seat([12], [12], opp_riichi=False, dora_red=1)
    pp_inv = np.zeros((2, 2, 3, 4), dtype=np.uint32)
    # Invalid rows carry 4-wait proposals that would corrupt prop_wait_hist and danger Brier!
    pp_inv[:, :, 0] = _pack_phys_seat([1, 2, 3, 4], [1, 2, 3, 4], opp_riichi=True, dora_red=4)
    pp_all = np.concatenate([pp_valid, pp_inv], axis=0)

    rii_valid = np.array([[True, False, False], [False, False, False]], dtype=bool)
    rii_all = np.concatenate([rii_valid, np.ones((2, 3), dtype=bool)], axis=0)
    wtv = np.array([1, 1, 0, 0], dtype=np.uint8)

    cov_clean = proposal_coverage_metrics(pp_valid, pt_valid, rii_valid)
    cov_filt = proposal_coverage_metrics(pp_all, pt_all, rii_all, valid_true=wtv)
    assert cov_filt == cov_clean
    assert cov_filt["n_valid_roots"] == 2.0
    # High-value (dora+red >= 3) legal-Ron coverage:
    #   root 0 opp 0: 1/2 waits covered at dora+red >= 3 (face 4 yes, face 5 only dora_red=1 -> 0.5)
    #   root 1 opp 1: 0/1 waits covered at dora+red >= 3 (face 12 only dora_red=1 -> 0.0)
    assert math.isclose(cov_filt["all_legal_ron_cov"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["high_value_n_legal_ron"], 2.0, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["high_value_legal_ron_cov"], 0.25, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["high_value_legal_ron_hit"], 0.50, abs_tol=1.0e-12)
    assert math.isclose(cov_filt["any_opp_legal_ron_cov"], 1.0, abs_tol=1.0e-12)
    # Without valid_true filtering, the 4-wait invalid proposals pollute prop_wait_hist_4p!
    cov_unfilt = proposal_coverage_metrics(pp_all, pt_all, rii_all)
    assert cov_clean["prop_wait_hist_4p"] == 0.0
    assert cov_unfilt["prop_wait_hist_4p"] > 0.5

    # Danger calibration filtering: invalid zero-truth rows must NOT be treated as safe (y=0).
    desc_valid = np.full((2, 32, 16), -1, dtype=np.int8)
    desc_valid[0, 0, DESC_COL_KIND], desc_valid[0, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 4
    desc_valid[1, 0, DESC_COL_KIND], desc_valid[1, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 12
    desc_inv = np.full((2, 32, 16), -1, dtype=np.int8)
    desc_inv[:, 0, DESC_COL_KIND], desc_inv[:, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 1
    desc_all = np.concatenate([desc_valid, desc_inv], axis=0)
    cands_valid = [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)]
    cands_all = cands_valid + [np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)]
    w_valid = np.full((2, 2), 0.5, dtype=np.float64)
    w_all = np.full((4, 2), 0.5, dtype=np.float64)
    b2_valid = np.full((2, 3, 34), 0.1, dtype=np.float64)
    b2_valid[0, 0, 4], b2_valid[1, 1, 12] = 0.85, 0.80
    b2_inv = np.full((2, 3, 34), 0.95, dtype=np.float64)
    b2_all = np.concatenate([b2_valid, b2_inv], axis=0)

    d_clean = compare_shortlist_danger_sources(
        pp_valid, w_valid, pt_valid, desc_valid, cands_valid, b2_valid
    )
    d_filt = compare_shortlist_danger_sources(
        pp_all, w_all, pt_all, desc_all, cands_all, b2_all, valid_true=wtv
    )
    assert d_filt == d_clean
    assert d_filt["worlds_any"]["n_pairs"] == 2.0
    assert d_filt["worlds_any"]["mean_true"] == 1.0
    d_unfilt = compare_shortlist_danger_sources(pp_all, w_all, pt_all, desc_all, cands_all, b2_all)
    assert d_unfilt["worlds_any"]["n_pairs"] == 4.0
    assert d_unfilt["worlds_any"]["mean_true"] == 0.5

    # All-invalid edge case yields clean zeros with no NaNs.
    cov_zero = proposal_coverage_metrics(pp_valid, pt_valid, rii_valid, valid_true=np.zeros(2))
    assert all(v == 0.0 for v in cov_zero.values())
    d_zero = compare_shortlist_danger_sources(
        pp_valid, w_valid, pt_valid, desc_valid, cands_valid, b2_valid, valid_true=np.zeros(2)
    )
    assert d_zero["worlds_any"]["n_pairs"] == 0.0


def test_symmetric_eval_portfolio_and_arm_order_independence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fix 4: arm-independent `--eval-rollout-ckpts` + exact `compare(A, B) == -compare(B, A)`."""
    ap = build_arg_parser()
    parsed_def = ap.parse_args(["compare", "--bank", "b.npz", "--cand-ckpt", "champ.st"])
    assert parsed_def.eval_rollout_ckpts == ""
    assert resolve_eval_rollout_portfolio("champ.st", parsed_def.eval_rollout_ckpts) == (
        "champ.st",
    )
    parsed_exp = ap.parse_args(
        [
            "compare",
            "--bank",
            "b.npz",
            "--cand-ckpt",
            "champ.st",
            "--eval-rollout-ckpts",
            "g1.st, g2.st",
        ]
    )
    assert resolve_eval_rollout_portfolio("champ.st", parsed_exp.eval_rollout_ckpts) == (
        "g1.st",
        "g2.st",
    )

    # Canonicalized pair grading is bit-for-bit anti-symmetric even with slot-order-biased noise!
    act_a = np.array([10, 5, 8, 12, 3, 9], dtype=np.int32)
    act_b = np.array([4, 5, 19, 2, 7, 1], dtype=np.int32)
    w_tv = np.array([1, 1, 1, 1, 0, 1], dtype=np.uint8)

    def _biased_slot_rollout(dis_idx: np.ndarray, rca: list[np.ndarray]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for gi, pair in zip(dis_idx.tolist(), rca):
            # Deliberately add slot-0 vs slot-1 asymmetric term; canonical [min, max] neutralizes it!
            a0, a1 = int(pair[0]), int(pair[1])
            q0 = np.array([0.01 * a0 + 0.003 * gi, 0.02 * a0 - 0.001 * gi], dtype=np.float64)
            q1 = np.array([0.01 * a1 + 0.007 * gi, 0.02 * a1 + 0.005 * gi], dtype=np.float64)
            out.append(np.stack([q0, q1], axis=0))
        return out

    d_ab, dm_ab = grade_paired_disagreements_symmetric(act_a, act_b, w_tv, _biased_slot_rollout)
    d_ba, dm_ba = grade_paired_disagreements_symmetric(act_b, act_a, w_tv, _biased_slot_rollout)
    np.testing.assert_array_equal(dm_ab, dm_ba)
    np.testing.assert_array_equal(d_ba, -d_ab)
    assert d_ab[4] == 0.0 and not bool(dm_ab[4])

    # End-to-end run_compare symmetry test across two DIFFERENT arm portfolios!
    bank_p = tmp_path / "mini_bank.npz"
    n_roots = 6
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_roots, 8), dtype=np.uint8),
        w_true=np.zeros((n_roots, 4, 37), dtype=np.uint8),
        w_true_valid=np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8),
        phys_true=np.zeros((n_roots, 3, 4), dtype=np.uint32),
        match_cluster_id=np.array([10, 10, 20, 20, 30, 40], dtype=np.int64),
        margin=np.array([0.5, 1.0, 2.5, 3.0, 0.8, 0.4], dtype=np.float32),
        is_threat=np.array([0, 1, 1, 0, 1, 0], dtype=np.uint8),
        opp_riichi=np.zeros((n_roots, 3), dtype=np.uint8),
        stratum_id=np.array([0, 0, 1, 2, 0, 0], dtype=np.uint8),
        stratum_seen_cnt=np.array([100, 50, 350], dtype=np.int64),
        stratum_kept_cnt=np.array([4, 1, 1], dtype=np.int64),
        meta_json=np.asarray('{"margin_thr": 2.0}'),
    )
    champ = str(tmp_path / "champ.st")
    pf_a = str(tmp_path / "pf_a.st")
    pf_b = str(tmp_path / "pf_b.st")

    class _FakeMod:
        def __init__(self, pf: tuple[str, ...]) -> None:
            self.portfolio_paths = pf
            self.portfolio_cfgs = ()
            self.portfolio_infs = ()
            self.jits_by_cfg: dict[Any, Any] = {}
            self.pub_splits: dict[int, tuple[int, int]] = {}
            self.rollout_buckets = (16,)
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = None
            self.infonce_params = None
            self.infonce_use_physics = False
            self.is_cpu = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = None
            self.hero_fwd_p: dict[str, Any] = {}

    class _FakeSP:
        def load_vgrp(self, _path: str) -> None:
            return None

    eval_mods_seen: list[tuple[str, ...]] = []

    class _FakeEng:
        def __init__(self, mod: _FakeMod) -> None:
            self._mod = mod

        def _run_stage_rollouts(
            self,
            sb_c: Any,
            w_d: Any,
            wv_d: Any,
            rcp: Any,
            rca: list[np.ndarray],
            ws: int,
            we: int,
            seed: int,
            q_d: list[np.ndarray],
        ) -> None:
            del sb_c, w_d, wv_d, rcp, ws, we, seed
            eval_mods_seen.append(self._mod.portfolio_paths)
            pf_bias = 1.0 if self._mod.portfolio_paths == (champ,) else 10.0
            for j, pair in enumerate(rca):
                q_d[j][0, :] = pf_bias * (0.05 * float(pair[0]))
                q_d[j][1, :] = pf_bias * (0.05 * float(pair[1]))

        def close(self) -> None:
            return None

    import types

    import hydra3_v8.blind_fork_eval as bfe

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: object())
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(
        bfe.rt,
        "load_tpu_search_models",
        lambda **kw: _FakeMod(tuple(kw["portfolio_paths"])),
    )
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    monkeypatch.setattr(bfe, "_run_root_actor_batched", lambda *_a, **_kw: {})
    monkeypatch.setattr(bfe, "_make_engine", lambda _c, _m, _s, mod, _u, _b=0.0: _FakeEng(mod))

    def _fake_eval_cfg(
        label: str, cfg_d: dict[str, Any], *_a: Any
    ) -> tuple[np.ndarray, dict[str, Any]]:
        is_pfa = cfg_d.get("rollout_ckpts") == pf_a
        acts = np.array([1, 2, 9, 4, 7, 8] if is_pfa else [5, 2, 3, 6, 1, 0], dtype=np.int32)
        return acts, {"label": label, "n_hard": 6, "coverage": {}, "danger": {}}

    monkeypatch.setattr(bfe, "_eval_config_on_bank", _fake_eval_cfg)

    args_ab = ap.parse_args(
        [
            "compare",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config-a",
            f'{{"rollout_ckpts": "{pf_a}"}}',
            "--config-b",
            f'{{"rollout_ckpts": "{pf_b}"}}',
            "--k-eval",
            "4",
        ]
    )
    args_ba = ap.parse_args(
        [
            "compare",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config-a",
            f'{{"rollout_ckpts": "{pf_b}"}}',
            "--config-b",
            f'{{"rollout_ckpts": "{pf_a}"}}',
            "--k-eval",
            "4",
        ]
    )
    res_ab = run_compare(args_ab)
    res_ba = run_compare(args_ba)

    # Both orders graded strictly with shared champion portfolio `(champ,)`, NEVER arm A's pf_a/pf_b!
    assert eval_mods_seen == [(champ,), (champ,)]
    assert res_ab["eval_rollout_portfolio"] == [champ]
    assert res_ba["eval_rollout_portfolio"] == [champ]
    assert res_ab["metric"] == "paired_decision_utility_delta"
    assert "Performance Difference Lemma" in res_ab["metric_note"]
    assert res_ab["ht_deployment"] is not None and res_ba["ht_deployment"] is not None
    for view in ("bank_mixture", "ht_deployment"):
        for stratum in ("all", "inside_gate", "outside_gate", "threat"):
            s_ab, s_ba = res_ab[view][stratum], res_ba[view][stratum]
            assert math.isclose(
                s_ab["paired_decision_utility_delta"],
                -s_ba["paired_decision_utility_delta"],
                abs_tol=1.0e-12,
            )
            assert math.isclose(
                s_ab["paired_decision_utility_se"],
                s_ba["paired_decision_utility_se"],
                abs_tol=1.0e-12,
            )
            assert math.isclose(s_ab["z_score"], -s_ba["z_score"], abs_tol=1.0e-12)


def test_wave14_deployment_pool_residual_coercivity_and_no_wp_eq_wt_mask() -> None:
    """Wave-12B: full-vector ridge coercivity on separable data + `wp == wt` NEVER masked."""
    rng = np.random.default_rng(141212)
    n_rows, k_tot = 100, 20

    # 1) Completely linearly separable data: col 0 strictly dominates cols 1..K-1 on ALL features!
    #    Without full-vector ridge on (a, b), L_dep -> -inf and (a, b) diverge to +inf!
    s_sep = np.full((n_rows, k_tot), -2.0, dtype=np.float64)
    s_sep[:, 0] = 4.0
    l_sep = np.full((n_rows, k_tot), -1.5, dtype=np.float64)
    l_sep[:, 0] = 2.5
    pf_sep = rng.uniform(0.0, 0.2, size=(n_rows, k_tot, 4))
    pf_sep[:, 0, :] = 1.0
    vp_sep = np.ones((n_rows, k_tot - 1), dtype=np.uint8)

    res_lo = fit_deployment_pool_residual(s_sep, l_sep, pf_sep, vp_sep, k_folds=5, ridge_l2=0.5)
    res_hi = fit_deployment_pool_residual(s_sep, l_sep, pf_sep, vp_sep, k_folds=5, ridge_l2=5.0)
    assert res_lo["n_roots"] == n_rows and res_lo["k_pool"] == k_tot - 1
    assert set(res_lo["cv_arms"].keys()) == {
        "infonce_only",
        "infonce_plus_sb",
        "dep_2d",
        "dep_phys",
    }
    for arm_nm, st in res_lo["cv_arms"].items():
        for mk in ("l_dep", "nll", "top1", "top5", "top16", "mean_rank", "ess"):
            assert math.isfinite(st[mk]), f"non-finite {arm_nm}.{mk}={st[mk]}"
        assert st["ess"] >= 1.0
    # Strict coercivity: all fitted params finite and stronger ridge shrinks strictly toward (1, 0, 0).
    f2_lo, f2_hi = res_lo["full_fit"]["dep_2d"], res_hi["full_fit"]["dep_2d"]
    fp_lo, fp_hi = res_lo["full_fit"]["dep_phys"], res_hi["full_fit"]["dep_phys"]
    assert abs(f2_lo["alpha"]) < 50.0 and abs(f2_lo["beta"]) < 50.0
    assert abs(f2_hi["alpha"] - 1.0) < abs(f2_lo["alpha"] - 1.0)
    assert abs(f2_hi["beta"]) < abs(f2_lo["beta"])
    assert np.linalg.norm(fp_hi["gamma"]) < np.linalg.norm(fp_lo["gamma"])

    # 2) CRITICAL SAFEGUARD: wp == wt (col 1 identical to col 0) MUST NOT be masked out of pool C!
    s_dup = np.full((40, 10), -10.0, dtype=np.float64)
    s_dup[:, 0] = 3.0
    s_dup[:, 1] = 3.0  # Exact copy of w* inside deployment pool C!
    l_dup = np.full((40, 10), -10.0, dtype=np.float64)
    l_dup[:, 0] = 2.0
    l_dup[:, 1] = 2.0
    pf_dup = np.zeros((40, 10, 4), dtype=np.float64)
    pf_dup[:, 0, :] = 0.5
    pf_dup[:, 1, :] = 0.5
    vp_dup = np.ones((40, 9), dtype=np.uint8)
    vp_dup[:, -1] = 0  # Last pool world invalid (must be masked)
    res_dup = fit_deployment_pool_residual(s_dup, l_dup, pf_dup, vp_dup, k_folds=5, ridge_l2=0.1)
    assert res_dup["n_invalid_prop"] == 40
    # Because col 1 == col 0 is kept in C, infonce_only ties col 1 -> rank == 1.5 and L_dep >= 0!
    io = res_dup["cv_arms"]["infonce_only"]
    assert math.isclose(io["mean_rank"], 1.5, abs_tol=1.0e-12)
    assert io["l_dep"] >= -1.0e-6 and io["l_dep"] < 0.05

    # Also verify extract_world_summary_physics_4d shapes and [0, 1] bounds.
    phys = np.zeros((2, 3, 3, 4), dtype=np.uint32)
    phys[0, 0, 0] = _pack_phys_seat([4, 5], [4], wait_live=6, dora_red=4)
    pf4 = extract_world_summary_physics_4d(phys)
    assert pf4.shape == (2, 3, 4)
    assert float(np.min(pf4)) >= 0.0 and float(np.max(pf4)) <= 1.0
    assert math.isclose(float(pf4[0, 0, 0]), 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(float(pf4[0, 0, 1]), 1.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(float(pf4[0, 0, 2]), (6.0 / 12.0) / 3.0, abs_tol=1e-12)
    assert math.isclose(float(pf4[0, 0, 3]), 1.0 / 3.0, abs_tol=1e-12)


def test_wave14_shortlist_proposal_capacity_stages_ot_bound() -> None:
    """Wave-12B: 3-stage OT capacity bound `P_sel <= P_cov` and nested stage monotonicity."""
    rng = np.random.default_rng(14333)
    g_cnt, k_pre, k_post = 6, 192, 64
    pt = np.zeros((g_cnt, 3, 4), dtype=np.uint32)
    pp_pre = np.zeros((g_cnt, k_pre, 3, 4), dtype=np.uint32)
    desc = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    cands: list[np.ndarray] = []

    for g in range(g_cnt):
        # 2 shortlisted discard actions per root: face 4 and face 10.
        desc[g, 0, DESC_COL_KIND], desc[g, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 4
        desc[g, 1, DESC_COL_KIND], desc[g, 1, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 10
        cands.append(np.array([0, 1], dtype=np.int32))
        if g < 4:
            pt[g, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4 if g < 2 else 1)
        # Put legal Ron hits at specific strata so prefix_16 <= prefix_32 <= post_64 <= pre_192!
        if g == 0:
            pp_pre[g, 5, 0] = _pack_phys_seat([4], [4], dora_red=4)  # inside prefix_16
        elif g == 1:
            pp_pre[g, 20, 0] = _pack_phys_seat([4], [4], dora_red=4)  # inside prefix_32 only
        elif g == 2:
            pp_pre[g, 45, 0] = _pack_phys_seat([4], [4], dora_red=1)  # inside post_64 only
        elif g == 3:
            pp_pre[g, 150, 0] = _pack_phys_seat([4], [4], dora_red=1)  # inside pre_192 only

    pp_post = pp_pre[:, :k_post].copy()
    w_post = rng.dirichlet(np.ones(k_post), size=g_cnt)
    cap = shortlist_proposal_capacity_stages(
        pp_pre, pp_post, pt, desc, cands, weights_post=w_post, sh_prefixes=(32, 16)
    )
    assert cap["n_pairs"] == 12
    st = cap["stages"]
    assert set(st.keys()) == {"pre_resample", "post_resample", "prefix_32", "prefix_16"}
    for tag in ("legal_ron", "high_value_ron"):
        for s_nm in ("pre_resample", "post_resample", "prefix_32", "prefix_16"):
            m = st[s_nm][tag]
            assert 0.0 <= m["p_sel"] <= m["p_cov"] + 1.0e-12
            assert math.isclose(m["ot_floor"], m["p_event"] - m["p_cov"], abs_tol=1.0e-12)
            assert math.isclose(m["ot_floor_pos"], max(0.0, m["ot_floor"]), abs_tol=1.0e-12)
        assert (
            st["prefix_16"][tag]["p_cov"]
            <= st["prefix_32"][tag]["p_cov"]
            <= st["post_resample"][tag]["p_cov"]
            <= st["pre_resample"][tag]["p_cov"]
        )
    # Exact check on legal_ron prevalence & strict drops across nested budgets:
    # True events: 4/12; pre covers 4/12, post_64 covers 3/12, prefix_32 covers 2/12, prefix_16 covers 1/12!
    assert math.isclose(st["pre_resample"]["legal_ron"]["p_event"], 4.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["pre_resample"]["legal_ron"]["p_cov"], 4.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["post_resample"]["legal_ron"]["p_cov"], 3.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["prefix_32"]["legal_ron"]["p_cov"], 2.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["prefix_16"]["legal_ron"]["p_cov"], 1.0 / 12.0, abs_tol=1e-12)
    assert math.isclose(st["prefix_16"]["legal_ron"]["ot_floor"], 3.0 / 12.0, abs_tol=1e-12)


def test_wave16_lean_conformance_resample_capacity_and_seb_guard() -> None:
    """Wave-16 P0/P1: uint32 physics resampling, capacity validation/no-clone, SEB fail-fast."""
    # 1) P0: infonce_systematic_resample_np preserves arbitrary trailing shape (3, 4) & uint32 bits.
    n_roots, k_pre, k_post = 4, 96, 32
    p_pre = np.zeros((n_roots, k_pre, 3, 4), dtype=np.uint32)
    p_true = np.zeros((n_roots, 3, 4), dtype=np.uint32)
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    cands: list[np.ndarray] = []
    for g in range(n_roots):
        desc[g, 0, DESC_COL_KIND], desc[g, 0, DESC_COL_PRIMARY_FACE] = KIND_DISCARD, 19
        cands.append(np.array([0], dtype=np.int32))
        # High-bit face 19 + dora_red=5 (bits 24..31) would corrupt under uint8 truncation!
        word_hv = _pack_phys_seat([19], [19], opp_riichi=True, dora_red=5)
        p_true[g, 0] = word_hv
        p_pre[g, 0, 0] = word_hv
    wv = np.ones((n_roots, k_pre), dtype=np.uint8)
    scores = np.full((n_roots, k_pre), -20.0, dtype=np.float64)
    scores[:, 0] = 20.0  # Concentrates mass on world 0 with high-bit uint32 word_hv.
    p_post, wv_post, ess = infonce_systematic_resample_np(p_pre, wv, scores, k_post, 1.0, seed=1616)
    assert p_post.shape == (n_roots, k_post, 3, 4) and p_post.dtype == np.uint32
    assert wv_post.shape == (n_roots, k_post) and int(np.sum(wv_post)) == n_roots * k_post
    assert bool(np.all(np.isfinite(ess)))
    np.testing.assert_array_equal(p_post[:, 0, 0], p_true[:, 0])
    # End-to-end calibrate-sb capacity check on resampled uint32 physics:
    cap_cal = shortlist_proposal_capacity_stages(
        p_pre, p_post, p_true, desc, cands, sh_prefixes=(16,)
    )
    assert math.isclose(
        cap_cal["stages"]["post_resample"]["high_value_ron"]["p_cov"], 1.0, abs_tol=1.0e-12
    )
    # Also verify float32 payload preservation with arbitrary trailing shape (2,).
    f_in = np.arange(2 * 8 * 2, dtype=np.float32).reshape(2, 8, 2) + np.float32(0.25)
    f_out, _, _ = infonce_systematic_resample_np(
        f_in, np.ones((2, 8), dtype=np.uint8), np.zeros((2, 8)), 4, 1.0, seed=7
    )
    assert f_out.shape == (2, 4, 2) and f_out.dtype == np.float32

    # 2) P1: shortlist_proposal_capacity_stages omits pre_resample when phys_pre_u32 is None
    # and rejects negative / non-finite / mismatched weights_post or shapes.
    cap_none = shortlist_proposal_capacity_stages(
        None, p_post, p_true, desc, cands, sh_prefixes=(16,)
    )
    assert "pre_resample" not in cap_none["stages"]
    assert set(cap_none["stages"].keys()) == {"post_resample", "prefix_16"}

    w_neg = np.ones((n_roots, k_post), dtype=np.float64)
    w_neg[0, 3] = -1.0e-6
    with pytest.raises(ValueError, match="weights_post"):
        shortlist_proposal_capacity_stages(
            None, p_post, p_true, desc, cands, weights_post=w_neg, sh_prefixes=(16,)
        )
    w_nan = np.ones((n_roots, k_post), dtype=np.float64)
    w_nan[1, 0] = math.nan
    with pytest.raises(ValueError, match="weights_post"):
        shortlist_proposal_capacity_stages(
            None, p_post, p_true, desc, cands, weights_post=w_nan, sh_prefixes=(16,)
        )
    with pytest.raises(ValueError, match="weights_post"):
        shortlist_proposal_capacity_stages(
            None,
            p_post,
            p_true,
            desc,
            cands,
            weights_post=np.ones((n_roots, k_post + 1), dtype=np.float64),
        )
    with pytest.raises(ValueError, match="phys_pre_u32"):
        shortlist_proposal_capacity_stages(
            np.zeros((n_roots + 1, k_pre, 3, 4), dtype=np.uint32), p_post, p_true, desc, cands
        )

    # 3) P1: _eval_config_on_bank fails fast if seb_lam > 0.0 and b2_danger_probs is absent.
    import types

    from hydra3_v8.search_v8_tpu import V8SearchConfig

    class _DummyMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.zeros((g, K, 4, 37), dtype=np.uint8),
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_list), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    bank_min = {
        "tok_pub": np.zeros((1, 39, 128), dtype=np.uint16),
        "desc_bk": np.zeros((1, 32, 16), dtype=np.int8),
        "legal_counts": np.array([2], dtype=np.int32),
        "cand_actions": np.array([[0, 1] + [0] * 30], dtype=np.int32),
        "phys_true": np.zeros((1, 3, 4), dtype=np.uint32),
        "opp_riichi": np.array([False], dtype=np.bool_),
    }
    bank_min["desc_bk"][0, 0, DESC_COL_KIND] = KIND_DISCARD
    bank_min["desc_bk"][0, 0, DESC_COL_PRIMARY_FACE] = 4
    bank_min["desc_bk"][0, 1, DESC_COL_KIND] = KIND_DISCARD
    bank_min["desc_bk"][0, 1, DESC_COL_PRIMARY_FACE] = 5
    actor_no_b2d = {
        "action_logits": np.array([[0.1, 0.0] + [-10.0] * 30], dtype=np.float32),
        "b1_probs": np.full((1, 4, 37), 0.25, dtype=np.float32),
        "b2_wait_probs": np.full((1, 3, 34), 0.1, dtype=np.float32),
    }
    mod_min = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        b2_is_nwm=False,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {}},
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        is_cpu=True,
        sharding=None,
        root_jit=None,
    )
    base_cfg = V8SearchConfig(
        cand_ckpt="a.st",
        opp_ckpt="b.st",
        k_worlds=4,
        margin_thr=2.0,
        shortlist_m=2,
        min_prior=0.0,
    )
    with pytest.raises(ValueError, match="b2_danger_probs"):
        _eval_config_on_bank(
            "seb_missing_b2d",
            {"seb_lam": 1.0, "seb_ess_floor": 0.25},
            base_cfg,
            bank_min,
            [b"S0"],
            actor_no_b2d,
            mod_min,
            _DummyMext(),
            None,
            np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32),
        )


def test_wave18_blind_fork_config_plumbing() -> None:
    """Verify Blind-Fork config dict plumbs collapse_red5_dominated & stratify_defensive cleanly."""
    import types

    from hydra3_v8.search_v8_tpu import V8SearchConfig

    bank = {
        "tok_pub": np.zeros((1, 39, 128), dtype=np.uint16),
        "desc_bk": np.full((1, 32, 16), -1, dtype=np.int8),
        "legal_counts": np.array([2], dtype=np.int32),
        "cand_actions": np.array([[10, 20] + [0] * 30], dtype=np.int32),
        "phys_true": np.zeros((1, 3, 4), dtype=np.uint32),
        "opp_riichi": np.zeros((1, 3), dtype=np.uint8),
    }
    bank["desc_bk"][0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_DISCARD,
        4,
        1,
    ]
    bank["desc_bk"][0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_TSUMOGIRI,
        4,
        0,
    ]
    actor_out = {"action_logits": np.array([[2.0, 1.8] + [-9.0] * 30], dtype=np.float32)}
    mod_min = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        b2_is_nwm=False,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {}},
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        is_cpu=True,
        sharding=None,
        root_jit=None,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=0)
    u4 = np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32)

    a_off, _ = _eval_config_on_bank(
        "off",
        {"k_worlds": 0, "collapse_red5_dominated": False},
        base_cfg,
        bank,
        [b"S0"],
        actor_out,
        mod_min,
        None,
        None,
        u4,
    )
    a_on, _ = _eval_config_on_bank(
        "on",
        {"k_worlds": 0, "collapse_red5_dominated": True},
        base_cfg,
        bank,
        [b"S0"],
        actor_out,
        mod_min,
        None,
        None,
        u4,
    )
    assert a_off.tolist() == [10]
    assert a_on.tolist() == [20]


def test_wave20_blind_fork_validation_and_oracle_b2_danger_parity() -> None:
    """Verify Wave-20 unknown-key rejection, validate_v8_config fail-fast, and Oracle b2_danger parity."""
    import types
    from unittest.mock import patch

    import hydra3_v8.blind_fork_eval as bfe
    from hydra3_v8._runtime import TOK_OPP_SEAT_SLICE, TOK_SEAT_COL_RIICHI
    from hydra3_v8.search_v8_tpu import V8SearchConfig

    tok = np.zeros((1, 39, 128), dtype=np.uint16)
    # bf16 1.0 -> opponent 0 in Riichi
    tok[0, TOK_OPP_SEAT_SLICE.start, TOK_SEAT_COL_RIICHI] = np.uint16(0x3F80)
    desc = np.full((1, 32, 16), -1, dtype=np.int8)
    desc[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    desc[0, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 6]
    bank = {
        "tok_pub": tok,
        "desc_bk": desc,
        "legal_counts": np.array([3], dtype=np.int32),
        "cand_actions": np.array([[10, 20, 30] + [0] * 29], dtype=np.int32),
        "phys_true": np.zeros((1, 3, 4), dtype=np.uint32),
        "opp_riichi": np.array([[1, 0, 0]], dtype=np.uint8),
    }
    b2d = np.full((1, 3, 34), 0.5, dtype=np.float32)
    b2d[0, 0, 6] = 0.01  # Face 6 (slot 2) is lowest b2_danger outside top-2 shortlist [0, 1]
    actor_out = {
        "action_logits": np.array([[1.0, 0.9, -4.0] + [-10.0] * 29], dtype=np.float32),
        "b2_danger_probs": b2d,
    }
    mod_min = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        b2_is_nwm=False,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {}},
        pub_splits={},
        rollout_buckets=(4,),
        wave_cap=16,
        is_cpu=True,
        sharding=None,
        root_jit=None,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=4, shortlist_m=2)
    u4 = np.array([1.0, 0.0, 0.0, -1.0], dtype=np.float32)

    # 1) Unknown key typo raises ValueError immediately.
    with pytest.raises(ValueError, match="Unknown Blind-Fork config key"):
        _eval_config_on_bank(
            "typo",
            {"safebayes_etta": 0.35},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )

    # 2) Invalid V8SearchConfig combination fails fast via validate_v8_config.
    with pytest.raises(ValueError, match="mutually exclusive"):
        _eval_config_on_bank(
            "invalid_combo",
            {"adaptive_k": True, "seq_halving": True},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )

    # 3) Oracle parity: oracle_belief=True passes b2_danger_3x34=None even when actor_out has b2_danger_probs!
    seen_b2d: list[Any] = []
    orig_sel = bfe.rt.select_hard_turn_shortlists_np

    def _spy_sel(*a: Any, **kw: Any) -> tuple[list[int], list[np.ndarray], list[np.ndarray], int]:
        seen_b2d.append(kw.get("b2_danger_3x34"))
        res = orig_sel(*a, **kw)
        # Return empty hard-turn list to stop before mock rollouts while verifying shortlist injection.
        return [], res[1], res[2], res[3]

    with patch.object(bfe.rt, "select_hard_turn_shortlists_np", side_effect=_spy_sel):
        _eval_config_on_bank(
            "oracle_arm",
            {"oracle_belief": True, "inject_safe_shortlist": True, "margin_thr": 2.0},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )
        _eval_config_on_bank(
            "belief_arm",
            {"oracle_belief": False, "inject_safe_shortlist": True, "margin_thr": 2.0},
            base_cfg,
            bank,
            [b"S0"],
            actor_out,
            mod_min,
            None,
            None,
            u4,
        )
    assert seen_b2d[0] is None
    assert seen_b2d[1] is b2d


def test_wave22_fit_infonce_safebayes_drops_nonfinite_col0_rows() -> None:
    """Verify fit_infonce_safebayes_calibration drops non-finite col-0 rows instead of zeroing."""
    rng = np.random.default_rng(2201)
    n_clean, k_tot = 120, 12
    s_raw = rng.normal(0.0, 1.0, size=(n_clean, k_tot))
    l_raw = rng.normal(0.0, 1.0, size=(n_clean, k_tot))
    z = 1.2 * s_raw + 0.5 * l_raw
    z -= np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.sum(p, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_clean, 1)) > np.cumsum(p, axis=1), axis=1), 0, k_tot - 1)
    rows = np.arange(n_clean)
    s_clean, l_clean = s_raw.copy(), l_raw.copy()
    s_clean[rows, 0], s_clean[rows, pos] = s_raw[rows, pos], s_raw[rows, 0]
    l_clean[rows, 0], l_clean[rows, pos] = l_raw[rows, pos], l_raw[rows, 0]
    dup_clean = np.zeros((n_clean, k_tot), dtype=bool)
    dup_clean[:20, -1] = True

    cal_clean = fit_infonce_safebayes_calibration(s_clean, l_clean, dup_mask=dup_clean)

    # Inject 6 corrupted rows with NaN / +Inf / -Inf in col 0 of s or ll and extreme negatives.
    s_bad = np.full((6, k_tot), 10.0, dtype=np.float64)
    l_bad = np.full((6, k_tot), 10.0, dtype=np.float64)
    s_bad[0, 0], l_bad[0, 0] = np.nan, 1.0
    s_bad[1, 0], l_bad[1, 0] = np.inf, 1.0
    s_bad[2, 0], l_bad[2, 0] = -np.inf, 1.0
    s_bad[3, 0], l_bad[3, 0] = 1.0, np.nan
    s_bad[4, 0], l_bad[4, 0] = 1.0, np.inf
    s_bad[5, 0], l_bad[5, 0] = 1.0, -np.inf
    dup_bad = np.zeros((6, k_tot), dtype=bool)
    dup_bad[:, -1] = True

    s_mix = np.concatenate([s_bad[:3], s_clean, s_bad[3:]], axis=0)
    l_mix = np.concatenate([l_bad[:3], l_clean, l_bad[3:]], axis=0)
    dup_mix = np.concatenate([dup_bad[:3], dup_clean, dup_bad[3:]], axis=0)

    cal_mix = fit_infonce_safebayes_calibration(s_mix, l_mix, dup_mask=dup_mix)
    assert cal_mix["n_roots"] == cal_clean["n_roots"] == n_clean
    assert cal_mix["n_masked_neg"] == cal_clean["n_masked_neg"] == 20
    assert math.isclose(cal_mix["alpha_star"], cal_clean["alpha_star"], abs_tol=1.0e-12)
    assert math.isclose(cal_mix["beta_star"], cal_clean["beta_star"], abs_tol=1.0e-12)
    assert math.isclose(cal_mix["grad_norm"], cal_clean["grad_norm"], abs_tol=1.0e-12)
    for cfg_name in ("infonce_only", "safebayes_only", "naive_sum", "optimal"):
        for mk in ("alpha", "beta", "nll", "top1", "top5", "top16", "mean_rank", "ess", "ess_frac"):
            assert math.isclose(
                cal_mix["configs"][cfg_name][mk],
                cal_clean["configs"][cfg_name][mk],
                abs_tol=1.0e-12,
            )

    # All-corrupted-col0 edge case returns clean zero-row schema without NaN or crash.
    cal_all_bad = fit_infonce_safebayes_calibration(s_bad, l_bad, dup_mask=dup_bad)
    assert cal_all_bad == {
        "alpha_star": 0.0,
        "beta_star": 0.0,
        "grad_norm": 0.0,
        "n_roots": 0,
        "configs": {},
    }


def test_wave27a_fit_dep_phys_frozen_scale_recovery_ridge_and_guardrails() -> None:
    """Verify frozen-scale 6D fitter recovers true bias sign, shrinks under ridge, freezes (a*, b*)."""
    rng = np.random.default_rng(270127)
    n_rows, k_tot = 400, 32
    alpha_frozen, beta_frozen = 0.88, 0.61
    gamma_true = np.array([-0.8, 0.7, 0.6, -0.5, 0.9, 0.4], dtype=np.float64)

    s_raw = rng.normal(0.0, 0.8, size=(n_rows, k_tot))
    l_raw = rng.normal(0.0, 0.8, size=(n_rows, k_tot))
    phi_raw = rng.uniform(0.0, 1.0, size=(n_rows, k_tot, 6))
    logits = (
        alpha_frozen * s_raw + beta_frozen * l_raw + np.einsum("nkd,d->nk", phi_raw, gamma_true)
    )
    logits -= np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.sum(probs, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_rows, 1)) > np.cumsum(probs, axis=1), axis=1), 0, k_tot - 1)
    rows = np.arange(n_rows)
    s_in, l_in, phi_in = s_raw.copy(), l_raw.copy(), phi_raw.copy()
    s_in[rows, 0], s_in[rows, pos] = s_raw[rows, pos], s_raw[rows, 0]
    l_in[rows, 0], l_in[rows, pos] = l_raw[rows, pos], l_raw[rows, 0]
    phi_in[rows, 0], phi_in[rows, pos] = phi_raw[rows, pos], phi_raw[rows, 0]
    vp = np.ones((n_rows, k_tot - 1), dtype=np.uint8)

    res = fit_dep_phys_frozen_scale(
        s_in,
        l_in,
        phi_in,
        vp,
        alpha_star=alpha_frozen,
        beta_star=beta_frozen,
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
    )
    # Strictly preserves frozen (alpha*, beta*).
    assert res["alpha_star"] == alpha_frozen and res["beta_star"] == beta_frozen
    assert res["n_roots"] == n_rows and res["d_phi"] == 6
    assert res["accepted"] is True and res["selected_lam"] in (0.2, 0.5, 1.0, 2.0)

    # Exact sign recovery across all 6 features + OOF L_dep and NLL strictly improved.
    g_fit = np.asarray(res["gamma"], dtype=np.float64)
    assert np.all(np.sign(g_fit) == np.sign(gamma_true)), f"sign mismatch: {g_fit} vs {gamma_true}"
    assert res["selected_oof"]["l_dep"] < res["base_cv"]["l_dep"] - 0.05
    assert res["selected_oof"]["nll"] <= res["base_cv"]["nll"] + 0.01
    assert res["selected_oof"]["ess"] >= 0.85 * res["base_cv"]["ess"] - 1.0e-12

    # Strict L2 ridge norm shrinkage across lam_grid = (0.2, 0.5, 1.0, 2.0) and Newton convergence.
    norms = [float(np.linalg.norm(res["grid"][str(lv)]["gamma"])) for lv in (0.2, 0.5, 1.0, 2.0)]
    assert norms[0] > norms[1] > norms[2] > norms[3] > 0.0
    for lv in (0.2, 0.5, 1.0, 2.0):
        assert res["grid"][str(lv)]["grad_norm"] < 1.0e-8

    # Overfit-only opposing folds (train signal opposes val on every fold) -> rejected to zero!
    phi_flip = np.zeros((100, k_tot, 6), dtype=np.float64)
    for i in range(100):
        phi_flip[i, 0, :] = 1.0 if (i % 2) == 0 else 0.0
        phi_flip[i, 1:, :] = 0.0 if (i % 2) == 0 else 1.0
    s_n = np.zeros((100, k_tot), dtype=np.float64)
    l_n = np.zeros((100, k_tot), dtype=np.float64)
    res_flip = fit_dep_phys_frozen_scale(
        s_n,
        l_n,
        phi_flip,
        np.ones((100, k_tot - 1), dtype=np.uint8),
        alpha_star=0.88,
        beta_star=0.61,
        k_folds=2,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
    )
    assert res_flip["accepted"] is False
    assert res_flip["selected_lam"] is None
    assert res_flip["gamma"] == [0.0] * 6
    assert all(
        res_flip["grid"][str(lv)]["oof"]["l_dep"] > res_flip["base_cv"]["l_dep"]
        for lv in (0.2, 0.5, 1.0, 2.0)
    )

    # CRITICAL SAFEGUARD: wp == wt (col 1 identical to col 0) MUST NOT be masked out of pool C!
    s_dup = np.full((30, 10), -10.0, dtype=np.float64)
    s_dup[:, 0] = 3.0
    s_dup[:, 1] = 3.0
    l_dup = np.zeros((30, 10), dtype=np.float64)
    phi_dup = np.zeros((30, 10, 6), dtype=np.float64)
    phi_dup[:, 0, :] = 0.5
    phi_dup[:, 1, :] = 0.5
    res_dup = fit_dep_phys_frozen_scale(
        s_dup,
        l_dup,
        phi_dup,
        np.ones((30, 9), dtype=np.uint8),
        alpha_star=1.0,
        beta_star=0.0,
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
    )
    assert math.isclose(res_dup["base_cv"]["mean_rank"], 1.5, abs_tol=1.0e-12)
    assert res_dup["base_cv"]["l_dep"] >= -1.0e-6

    # Tight ESS guardrail (min_ess_ratio=1.01) blocks acceptance even with strong signal.
    res_blocked = fit_dep_phys_frozen_scale(
        s_in,
        l_in,
        phi_in,
        vp,
        alpha_star=alpha_frozen,
        beta_star=beta_frozen,
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
        min_ess_ratio=1.01,
    )
    assert res_blocked["accepted"] is False and res_blocked["gamma"] == [0.0] * 6


def test_wave27a_condition_worlds_on_truth_mask_all_three_modes() -> None:
    """Verify _condition_worlds_on_truth_mask across all 3 modes + support-hole w_true fallback."""
    # G=3 roots, K=5 proposal worlds.
    g_sz, k_sz = 3, 5
    w_prop = np.zeros((g_sz, k_sz, 4, 37), dtype=np.uint8)
    for g in range(g_sz):
        for k in range(k_sz):
            w_prop[g, k, 0, 0] = g * 10 + k + 1
    w_true = np.full((g_sz, 4, 37), 99, dtype=np.uint8)
    wv_prop = np.ones((g_sz, k_sz), dtype=np.uint8)
    base_lw = np.array(
        [
            [0.1, 0.5, -0.2, 0.8, 0.3],
            [0.4, 0.2, 0.9, -0.1, 0.0],
            [0.2, 0.3, 0.4, 0.5, 0.6],
        ],
        dtype=np.float64,
    )

    # Shortlisted discard faces: root 0 -> {4, 32}, root 1 -> {10}, root 2 -> {5}.
    cand_m = np.zeros((g_sz, 34), dtype=np.float32)
    cand_m[0, 4] = 1.0
    cand_m[0, 32] = 1.0
    cand_m[1, 10] = 1.0
    cand_m[2, 5] = 1.0

    # True physics:
    #   Root 0: opp0 Riichi (lr {32}, dora=4 Mangan+), opp1 non-Riichi tenpai (lr {4}, dora=1), opp2 noten.
    #   Root 1: opp0 non-Riichi tenpai (lr {10}, dora=4 Mangan+), opp1 noten, opp2 noten.
    #   Root 2: opp0 Riichi (lr {8}, NOT in shortlist {5}!), opp1 noten, opp2 noten.
    pt = np.zeros((g_sz, 3, 4), dtype=np.uint32)
    pt[0, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=4)
    pt[0, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=1)
    pt[1, 0] = _pack_phys_seat([10], [10], opp_riichi=False, dora_red=4)
    pt[2, 0] = _pack_phys_seat([8], [8], opp_riichi=True, dora_red=2)

    pp = np.zeros((g_sz, k_sz, 3, 4), dtype=np.uint32)
    # Root 0 proposals:
    #   k=0: matches tenpai_non_rii ONLY (opp1 tenpai, opp2 noten; opp0 lr wrong face 1)
    pp[0, 0, 0] = _pack_phys_seat([1], [1], opp_riichi=True, dora_red=4)
    pp[0, 0, 1] = _pack_phys_seat([9], [9], opp_riichi=False, dora_red=1)
    #   k=1: matches tenpai_non_rii + lr_shortlist ONLY (opp0 lr {32} dora=0 cheap != Mangan+!)
    pp[0, 1, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=0)
    pp[0, 1, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=1)
    #   k=2: matches ALL 3 modes (opp0 lr {32} dora=3 Mangan+, opp1 lr {4} dora=2 medium -> same tiers!)
    pp[0, 2, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=3)
    pp[0, 2, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=2)
    #   k=3: fails tenpai_non_rii (opp2 is falsely tenpai!)
    pp[0, 3, 0] = _pack_phys_seat([32], [32], opp_riichi=True, dora_red=4)
    pp[0, 3, 1] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=1)
    pp[0, 3, 2] = _pack_phys_seat([11], [11], opp_riichi=False, dora_red=1)
    #   k=4: matches tenpai_non_rii (even though opp0 Riichi not tenpai — Riichi ignored in mode 1!)
    pp[0, 4, 1] = _pack_phys_seat([20], [20], opp_riichi=False, dora_red=0)

    # Root 1 proposals: k=0 matches tenpai_non_rii + lr_shortlist (dora=1 != 4), ZERO worlds match value!
    pp[1, 0, 0] = _pack_phys_seat([10], [10], opp_riichi=False, dora_red=1)
    # Root 2 proposals: safe on shortlist {5}; k=0,1 match all 3 modes (k=1 has lr on non-shortlist 9!).
    pp[2, 0, 0] = _pack_phys_seat([8], [8], opp_riichi=True, dora_red=0)
    pp[2, 1, 0] = _pack_phys_seat([9], [9], opp_riichi=True, dora_red=5)
    pp[2, 2, 1] = _pack_phys_seat([5], [5], opp_riichi=False, dora_red=1)  # fails non-Riichi tenpai
    pp[2, 3, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=1)  # fails lr_shortlist!
    pp[2, 4, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=4)  # fails lr_shortlist!

    # Mode 1: tenpai_non_rii
    w1, wv1, lw1, st1 = _condition_worlds_on_truth_mask(
        w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "tenpai_non_rii"
    )
    assert wv1[0].tolist() == [1, 1, 1, 0, 1]
    assert wv1[1].tolist() == [1, 0, 0, 0, 0]
    assert wv1[2].tolist() == [1, 1, 0, 1, 1]
    assert st1["matched_root_rate"] == 1.0 and st1["fallback_true_rate"] == 0.0
    # Preserves exact base_lw on matched worlds and -inf on non-matched; zero w_true leakage!
    np.testing.assert_array_equal(lw1[0, [0, 1, 2, 4]], base_lw[0, [0, 1, 2, 4]])
    assert math.isinf(lw1[0, 3]) and lw1[0, 3] < 0.0
    np.testing.assert_array_equal(w1, w_prop)

    # Mode 2: lr_shortlist (strict subset of Mode 1)
    w2, wv2, lw2, st2 = _condition_worlds_on_truth_mask(
        w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "lr_shortlist"
    )
    assert wv2[0].tolist() == [0, 1, 1, 0, 0]
    assert wv2[1].tolist() == [1, 0, 0, 0, 0]
    assert wv2[2].tolist() == [1, 1, 0, 0, 0]
    assert bool(np.all(wv2 <= wv1))
    assert st2["fallback_true_rate"] == 0.0
    np.testing.assert_array_equal(lw2[0, [1, 2]], base_lw[0, [1, 2]])
    np.testing.assert_array_equal(w2, w_prop)

    # Mode 3: lr_shortlist_value (root 0 -> k=2 only; root 1 -> 0 match -> injects w_true at slot 0!;
    #   root 2 -> safe shortlist, so k=0,1 remain identical to Mode 2!)
    w3, wv3, lw3, st3 = _condition_worlds_on_truth_mask(
        w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "lr_shortlist_value"
    )
    assert wv3[0].tolist() == [0, 0, 1, 0, 0]
    assert wv3[1].tolist() == [1, 0, 0, 0, 0]
    np.testing.assert_array_equal(w3[1, 0], w_true[1])
    assert lw3[1, 0] == 0.0 and bool(np.all(np.isneginf(lw3[1, 1:])))
    assert wv3[2].tolist() == [1, 1, 0, 0, 0]
    assert math.isclose(st3["fallback_true_rate"], 1.0 / 3.0, abs_tol=1.0e-12)
    assert math.isclose(st3["matched_root_rate"], 2.0 / 3.0, abs_tol=1.0e-12)

    with pytest.raises(ValueError, match="Unsupported semi-oracle mode"):
        _condition_worlds_on_truth_mask(
            w_prop, wv_prop, pp, base_lw, w_true, pt, cand_m, "bad_mode"
        )


def test_wave27a_stage0_settlement_decomposition_and_report2_reversal_counterexample() -> None:
    """Verify Stage-0 MSE/bias decomposition, Report #2 §4 (4,000 vs 650 pts) 100% reversal, & CLI."""
    # Synthetic Report #2 §4 counterexample:
    # Threatened root with 2 live shortlisted discards:
    #   Tile A (face 4): LOWER binary Ron prob (0.25 vs 0.325) but HUGE expected/true loss (4,000 pts, V_GRP loss 0.40)
    #   Tile B (face 5): HIGHER binary Ron prob (0.325 vs 0.25) but TINY expected/true loss (650 pts, V_GRP loss 0.065)
    g_cnt = 2
    p_true = np.zeros((g_cnt, 34), dtype=np.float32)
    s_pts_true = np.zeros((g_cnt, 34), dtype=np.float32)
    du_true = np.zeros((g_cnt, 34), dtype=np.float32)
    p_worlds = np.zeros((g_cnt, 34), dtype=np.float32)
    s_pts_worlds = np.zeros((g_cnt, 34), dtype=np.float32)
    du_worlds = np.zeros((g_cnt, 34), dtype=np.float32)
    b2_d = np.zeros((g_cnt, 3, 34), dtype=np.float32)
    desc = np.full((g_cnt, 32, 16), -1, dtype=np.int8)
    cands: list[np.ndarray] = []

    for g in range(g_cnt):
        desc[g, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            4,
            0,
        ]
        desc[g, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
            KIND_DISCARD,
            5,
            0,
        ]
        cands.append(np.array([0, 1], dtype=np.int32))
        # Tile A (face 4): true deal-in = 4,000 pts (V_GRP -0.40), worlds p=0.25, E[S|Ron]=16,000 -> D=4,000
        p_true[g, 4], s_pts_true[g, 4], du_true[g, 4] = 1.0, 4000.0, -0.40
        p_worlds[g, 4], s_pts_worlds[g, 4], du_worlds[g, 4] = 0.25, 16000.0, -0.40
        b2_d[g, 0, 4] = 0.25
        # Tile B (face 5): true deal-in = 650 pts (V_GRP -0.065), worlds p=0.325, E[S|Ron]=2,000 -> D=650
        p_true[g, 5], s_pts_true[g, 5], du_true[g, 5] = 1.0, 650.0, -0.065
        p_worlds[g, 5], s_pts_worlds[g, 5], du_worlds[g, 5] = 0.325, 2000.0, -0.065
        b2_d[g, 0, 5] = 0.325

    res = compute_stage0_settlement_and_reversal_metrics(
        p_true_34=p_true,
        s_pts_true_34=s_pts_true,
        du_true_34=du_true,
        p_worlds_34=p_worlds,
        s_pts_worlds_34=s_pts_worlds,
        du_worlds_34=du_worlds,
        desc_bk=desc,
        cand_slots=cands,
        is_threat=np.ones(g_cnt, dtype=bool),
        b2_danger_probs=b2_d,
    )
    rv = res["reversals"]
    assert rv["n_threat_roots_ge2"] == 2
    # Binary p_worlds and b2_danger BOTH pick tile A (0.25 < 0.325) -> 100% reversal detected!
    assert math.isclose(rv["true_vgrp_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_vgrp_vs_b2_danger"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["worlds_pts_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["worlds_vgrp_vs_p_worlds"]["reversal_rate"], 1.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_p_worlds"]["mean_regret"], 3350.0, abs_tol=1.0e-6)
    assert math.isclose(rv["true_vgrp_vs_p_worlds"]["mean_regret"], 0.335, abs_tol=1.0e-6)
    # Settlement-weighted worlds_vgrp & worlds_pts pick tile B (650 < 4000) -> 0% reversal, 0 regret!
    assert math.isclose(rv["true_vgrp_vs_worlds_vgrp"]["reversal_rate"], 0.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_worlds_pts"]["reversal_rate"], 0.0, abs_tol=1.0e-12)
    assert math.isclose(rv["true_pts_vs_worlds_pts"]["mean_regret"], 0.0, abs_tol=1.0e-12)

    # Exact 3-way MSE decomposition and 2-way mean-bias identities on heterogeneous synthetic data.
    rng = np.random.default_rng(2704)
    n_g = 20
    p_t2 = rng.binomial(1, 0.25, size=(n_g, 34)).astype(np.float64)
    s_t2 = np.where(p_t2 > 0.5, rng.choice([1300.0, 3900.0, 8000.0, 12000.0], size=(n_g, 34)), 0.0)
    du_t2 = -p_t2 * (s_t2 / 10000.0)
    p_w2 = rng.uniform(0.0, 0.5, size=(n_g, 34))
    s_w2 = rng.uniform(1500.0, 9000.0, size=(n_g, 34))
    du_w2 = -p_w2 * (s_w2 / 10000.0)
    desc2 = np.full((n_g, 32, 16), -1, dtype=np.int8)
    desc2[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 1]
    desc2[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [
        KIND_DISCARD,
        10,
        0,
    ]
    cands2 = [np.array([0, 1], dtype=np.int32) for _ in range(n_g)]
    du_t_r5 = np.full((n_g, 3), -0.5, dtype=np.float64) * p_t2[:, [4, 13, 22]]
    du_w_r5 = np.full((n_g, 3), -0.4, dtype=np.float64) * p_w2[:, [4, 13, 22]]
    res2 = compute_stage0_settlement_and_reversal_metrics(
        p_true_34=p_t2,
        s_pts_true_34=s_t2,
        du_true_34=du_t2,
        p_worlds_34=p_w2,
        s_pts_worlds_34=s_w2,
        du_worlds_34=du_w2,
        desc_bk=desc2,
        cand_slots=cands2,
        is_threat=np.ones(n_g, dtype=bool),
        du_true_red5_3=du_t_r5,
        du_worlds_red5_3=du_w_r5,
    )
    for k_m in ("pts", "vgrp"):
        m = res2[k_m]
        assert math.isclose(
            m["mse_binary_ron"] + m["mse_severity"] + m["mse_wait_value_cross"],
            m["mse_total"],
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        )
        assert math.isclose(
            m["bias_from_ron_prob"] + m["bias_from_cond_sev"],
            m["mean_true"] - m["mean_pred"],
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        )
        assert math.isclose(
            m["cond_sev_bias"],
            m["cond_sev_true"] - m["cond_sev_worlds"],
            rel_tol=1.0e-10,
            abs_tol=1.0e-12,
        )

    # Verify diagnose-gap CLI argparse and forbidden seed guard (81000 / 91000).
    ap = build_arg_parser()
    a_gap = ap.parse_args(
        [
            "diagnose-gap",
            "--bank",
            "b.npz",
            "--cand-ckpt",
            "c.st",
            "--config",
            '{"k_worlds": 64, "dep_phys_gamma": [0.1, -0.1, 0.2, 0.0, 0.3, 0.1]}',
            "--run-telescopic",
        ]
    )
    assert a_gap.cmd == "diagnose-gap"
    assert a_gap.run_telescopic is True
    assert a_gap.seed == 95002
    assert _load_config_override(a_gap.config)["k_worlds"] == 64
    for bad_seed in (81000, 91000):
        with pytest.raises(ValueError, match="forbidden"):
            main(
                [
                    "diagnose-gap",
                    "--bank",
                    "b.npz",
                    "--cand-ckpt",
                    "c.st",
                    "--seed",
                    str(bad_seed),
                ]
            )


def test_wave27a_diagnose_gap_stage0_and_telescopic_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """End-to-end mocked Stage-0 + Stage-1 telescopic smoke for run_diagnose_gap."""
    import types

    import hydra3_v8.blind_fork_eval as bfe

    n_roots = 4
    bank_p = tmp_path / "gap_bank.npz"
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 4, 0]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE, DESC_COL_PRIMARY_RED]] = [KIND_DISCARD, 5, 0]
    pt = np.zeros((n_roots, 3, 4), dtype=np.uint32)
    pt[:, 0] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=4)
    w_true = np.full((n_roots, 4, 37), 7, dtype=np.uint8)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_roots, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_roots, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_roots, 72), dtype=np.uint32),
        event_lens=np.zeros((n_roots,), dtype=np.int32),
        desc_bk=desc,
        legal_counts=np.full((n_roots,), 2, dtype=np.int32),
        cand_actions=np.tile(np.array([10, 20] + [0] * 30, dtype=np.int32), (n_roots, 1)),
        w_true=w_true,
        w_true_valid=np.ones((n_roots,), dtype=np.uint8),
        phys_true=pt,
        match_cluster_id=np.array([1, 1, 2, 2], dtype=np.int64),
        margin=np.array([0.3, 0.4, 0.5, 0.6], dtype=np.float32),
        is_threat=np.ones((n_roots,), dtype=np.uint8),
        opp_riichi=np.zeros((n_roots, 3), dtype=np.uint8),
        stratum_id=np.zeros((n_roots,), dtype=np.uint8),
        stratum_seen_cnt=np.array([40, 10, 50], dtype=np.int64),
        stratum_kept_cnt=np.array([4, 0, 0], dtype=np.int64),
        meta_json=np.asarray('{"margin_thr": 2.0}'),
    )
    champ = str(tmp_path / "champ.st")

    class _MockMext:
        def extract_true_worlds_batch(self, sb_list: list[bytes]) -> dict[str, Any]:
            g = len(sb_list)
            return {
                "worlds_4x37": np.full((g, 1, 4, 37), 7, dtype=np.uint8),
                "world_valid": np.ones((g, 1), dtype=np.uint8),
            }

        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            w = np.zeros((g, K, 4, 37), dtype=np.uint8)
            w[:, 0] = 7
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            g, k = len(sb_list), int(worlds.shape[1])
            out = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for r in range(g):
                for j in range(k):
                    if int(worlds[r, j, 0, 0]) == 7:
                        out[r, j, 0] = _pack_phys_seat([4], [4], opp_riichi=False, dora_red=4)
            return out

        def inject_worlds_priv_extra_and_dealin_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            worlds: np.ndarray,
            *_a: Any,
            compute_dealin: bool = True,
            compute_ron_util: bool = True,
            encode_priv_extra: bool = True,
            **_kw: Any,
        ) -> dict[str, Any]:
            assert compute_dealin is True
            assert compute_ron_util is True
            assert encode_priv_extra is False
            g = len(sb_list)
            is_true_call = int(worlds.shape[1]) == 1
            di = np.zeros((g, 34), dtype=np.float32)
            pts = np.zeros((g, 34), dtype=np.float32)
            du = np.zeros((g, 34), dtype=np.float32)
            dur5 = np.zeros((g, 3), dtype=np.float32)
            if is_true_call:
                di[:, 4], pts[:, 4], du[:, 4] = 1.0, 4000.0, -0.40
                di[:, 5], pts[:, 5], du[:, 5] = 1.0, 650.0, -0.065
            else:
                di[:, 4], pts[:, 4], du[:, 4] = 0.25, 16000.0, -0.40
                di[:, 5], pts[:, 5], du[:, 5] = 0.325, 2000.0, -0.065
            return {
                "deal_in_prob": di,
                "expected_ron_pts": pts,
                "ron_util_delta": du,
                "ron_util_delta_red5": dur5,
            }

    class _FakeMod:
        def __init__(self) -> None:
            self.portfolio_cfgs = ("c0",)
            self.portfolio_infs = (None,)
            self.jits_by_cfg: dict[str, dict[Any, Any]] = {"c0": {}}
            self.pub_splits: dict[int, tuple[int, int]] = {}
            self.rollout_buckets = (16,)
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = None
            self.infonce_params = None
            self.infonce_use_physics = False
            self.is_cpu = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = None
            self.hero_fwd_p: dict[str, Any] = {}
            self.b2_is_nwm = False
            self.root_jit = None
            self.sb_actor_jit = None

    class _FakeSP:
        def load_vgrp(self, _p: str) -> None:
            return None

    class _FakeEng:
        def __init__(self, cfg: Any, mext: Any) -> None:
            self.cfg = cfg
            self.mext = mext

        def _sample_hard_worlds(
            self, sb_c: list[bytes], *_a: Any, **_kw: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if self.cfg.oracle_belief:
                tw = self.mext.extract_true_worlds_batch(sb_c)
                w = np.broadcast_to(tw["worlds_4x37"], (len(sb_c), self.cfg.k_worlds, 4, 37)).copy()
                wv = np.ones((len(sb_c), self.cfg.k_worlds), dtype=np.uint8)
                return w, wv, wv.astype(np.float64)
            sw = self.mext.sample_conserved_worlds_b1_b2_batch(None, sb_c, K=self.cfg.k_worlds)
            wv = sw["world_valid"]
            return sw["worlds_4x37"], wv, wv.astype(np.float64)

        def _run_stage_rollouts(
            self,
            _sb: Any,
            worlds_st: np.ndarray,
            _wv: Any,
            rcp: list[np.ndarray],
            rca: list[np.ndarray],
            ws: int,
            we: int,
            _seed: int,
            q_acc: list[np.ndarray],
        ) -> None:
            for g, (cp, ca) in enumerate(zip(rcp, rca)):
                for p_i, a_id in zip(cp.tolist(), ca.tolist()):
                    # World value 7 punishes action 10 (-0.40) vs action 20 (-0.05); world 0 favors 10.
                    is_w7 = worlds_st[g, :, 0, 0] == 7
                    if int(a_id) == 10:
                        q_acc[g][p_i, ws:we] = np.where(is_w7, -0.40, 0.20)
                    else:
                        q_acc[g][p_i, ws:we] = np.where(is_w7, -0.05, 0.00)

        def close(self) -> None:
            return None

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)

    mext_mock = _MockMext()
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: mext_mock)
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(bfe.rt, "load_tpu_search_models", lambda **_kw: _FakeMod())
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": np.tile(
                np.array([0.6, 0.5] + [-9.0] * 30, dtype=np.float32), (n_roots, 1)
            ),
            "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
            "b2_danger_probs": np.full((n_roots, 3, 34), 0.2, dtype=np.float32),
        },
    )
    monkeypatch.setattr(bfe, "_make_engine", lambda cfg, mext, *_a, **_kw: _FakeEng(cfg, mext))

    ap = build_arg_parser()
    a_gap = ap.parse_args(
        [
            "diagnose-gap",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config",
            '{"k_worlds": 4}',
            "--k-eval",
            "2",
            "--run-telescopic",
        ]
    )
    out = run_diagnose_gap(a_gap)
    assert out["stage0_all"]["reversals"]["true_vgrp_vs_p_worlds"]["reversal_rate"] == 1.0
    s1 = out["stage1_telescopic"]
    assert s1 is not None
    assert set(s1["rungs"].keys()) == {
        "M0_base",
        "M1_tenpai_non_rii",
        "M2_lr_shortlist",
        "M3_lr_shortlist_value",
        "M4_oracle",
    }
    # M0 picks action 10 (mostly world 0); M1 conditions on non-Riichi tenpai -> world 7 -> switches to 20 (+0.35 * 120 = +42.0)!
    dc = s1["ladder"]["Delta_c_tenpai_non_rii"]["bank_mixture"]["all"]
    dt = s1["ladder"]["Delta_total_base_to_oracle"]["bank_mixture"]["all"]
    assert math.isclose(dc["paired_decision_utility_delta"], 42.0, abs_tol=1.0e-9)
    assert math.isclose(dt["paired_decision_utility_delta"], 42.0, abs_tol=1.0e-9)
    assert math.isclose(s1["telescopic_sum_bank_mixture_all"], 42.0, abs_tol=1.0e-9)
    assert math.isclose(s1["telescopic_err_bank_mixture_all"], 0.0, abs_tol=1.0e-12)


def test_wave30a_immutable_root_crn_telescoping() -> None:
    """Wave-30A Fix 1: immutable `bank_root_id` copy_idx seeding & exact cross-battle telescoping."""
    import types

    from hydra3_v8.search_v8_tpu import V8SearchConfig

    def _splitmix64(x: int) -> int:
        z = ((x & 0xFFFFFFFFFFFFFFFF) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    class _SeedRecordingSP:
        """Fake `BeliefSearchPool` replicating exact C++ `copy_idx -> (wseed, cseed)` math."""

        num_slots = 1

        def __init__(self) -> None:
            self.load_calls = 0
            self.seen_seeds: dict[tuple[int, int], set[tuple[int, int, int]]] = {}
            self._slot_views: dict[int, dict[str, np.ndarray]] = {}

        def load_stage2_wave_ragged(
            self,
            slot: int,
            state_bytes_list: list[bytes],
            worlds: np.ndarray,
            pair_root_idx: np.ndarray,
            pair_cand_actions: np.ndarray,
            *,
            world_valid: np.ndarray | None = None,
            pair_max_ply: np.ndarray | None = None,
            src_kw: np.ndarray | None = None,
            copy_idx: np.ndarray | None = None,
            wave_seed: int = 1,
            payoff: np.ndarray | None = None,
            active_bucket: int = 0,
            auto_step_forced: bool = False,
        ) -> int:
            del world_valid, pair_max_ply, payoff, active_bucket, auto_step_forced
            self.load_calls += 1
            g_w, k_w = int(worlds.shape[0]), int(worlds.shape[1])
            n_pairs = len(pair_root_idx)
            total = n_pairs * k_w
            assert src_kw is not None and copy_idx is not None
            assert src_kw.shape == (g_w, k_w) and copy_idx.shape == (g_w, k_w)
            leaf_util = np.zeros((total,), dtype=np.float32)
            for p_i in range(n_pairs):
                g_loc = int(pair_root_idx[p_i])
                assert 0 <= g_loc < g_w
                row_tag = int.from_bytes(state_bytes_list[g_loc][:4], "little")
                act_id = int(pair_cand_actions[p_i])
                for k_loc in range(k_w):
                    skw = int(src_kw[g_loc, k_loc])
                    cix = int(copy_idx[g_loc, k_loc])
                    salt = ((skw & 0xFFFFFFFF) << 16) ^ (cix & 0xFFFFFFFF)
                    wseed = _splitmix64(wave_seed ^ _splitmix64(salt ^ 0x574F524C44))
                    cseed = _splitmix64(wave_seed ^ _splitmix64(salt ^ 0xC0271E5EED))
                    self.seen_seeds.setdefault((row_tag, skw), set()).add((cix, wseed, cseed))
                    # Make payoff strictly depend on (cseed, wseed, action) so ANY seed drift breaks telescoping!
                    h = _splitmix64(cseed ^ wseed ^ ((act_id + 1) * 0x9E3779B97F4A7C15))
                    u_val = ((h & 0xFFFFFF) / float(1 << 24)) - 0.5
                    leaf_util[p_i * k_w + k_loc] = np.float32(u_val)
            self._slot_views[slot] = {
                "latched": np.ones((total,), dtype=np.uint8),
                "active": np.zeros((total,), dtype=np.uint8),
                "leaf_util": leaf_util,
            }
            return 0

        def get_slot_views(self, slot: int) -> dict[str, np.ndarray]:
            return self._slot_views[slot]

    n_roots, k_eval, eval_seed = 12, 8, 99123
    sb_all = [r.to_bytes(4, "little") + b"\x00\x00\x00\x00" for r in range(n_roots)]
    bank: dict[str, np.ndarray] = {
        "state_bytes": np.frombuffer(b"".join(sb_all), dtype=np.uint8).reshape(n_roots, 8),
        "w_true": np.zeros((n_roots, 4, 37), dtype=np.uint8),
        "w_true_valid": np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.uint8),
    }
    # 3 policies whose pairwise disagreement subsets differ substantially:
    #   dis(A, B) = {0, 2, 4, 6, 8}
    #   dis(B, C) = {1, 2, 5, 6, 9, 10}
    #   dis(A, C) = {0, 1, 4, 5, 6, 8, 9, 10}  (root 2 agrees A==C; root 6 has 3 distinct actions!)
    act_a = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120], dtype=np.int32)
    act_b = np.array([11, 20, 31, 41, 51, 60, 71, 80, 91, 100, 110, 120], dtype=np.int32)
    act_c = np.array([11, 22, 30, 42, 51, 62, 72, 80, 91, 102, 112, 120], dtype=np.int32)

    mod_eval = types.SimpleNamespace(
        portfolio_cfgs=("c0",),
        portfolio_infs=(None,),
        jits_by_cfg={"c0": {16: None, 32: None}},
        pub_splits={16: (1, 2), 32: (1, 2)},
        rollout_buckets=(16, 32),
        wave_cap=32,
        sharding=None,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        is_cpu=True,
        hero_meta={},
        infonce_meta=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=k_eval)
    u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)

    # 1) Uncached pairwise compares across 3 different disagreement subsets: exact telescoping + identical seeds!
    sp_uncached = _SeedRecordingSP()
    d_ab, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_uncached, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    d_bc, _ = grade_paired_disagreements_symmetric(
        act_b,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_uncached, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    d_ac, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_uncached, mod_eval, u4, bank, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    np.testing.assert_allclose(d_ab + d_bc, d_ac, atol=1.0e-12)
    assert abs((float(np.mean(d_ab)) + float(np.mean(d_bc))) - float(np.mean(d_ac))) < 1.0e-12
    assert d_ab[3] == 0.0 and d_bc[3] == 0.0 and d_ac[3] == 0.0  # invalid w_true skipped
    # Verify multi-wave packing occurred AND every (bank_row, k) received ONE unique immutable seed!
    assert sp_uncached.load_calls >= 6
    assert sp_uncached.seen_seeds
    for (row_tag, _skw), seed_set in sp_uncached.seen_seeds.items():
        assert len(seed_set) == 1, f"Seed drift detected for root {row_tag}: {seed_set}"
        (cix, _, _) = next(iter(seed_set))
        assert cix == row_tag

    # 2) Cached pairwise compares: exact equality with uncached AND zero extra rollouts on (A vs C)!
    sp_cached = _SeedRecordingSP()
    ret_cache: dict[tuple[int, int], np.ndarray] = {}
    dc_ab, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg,
            None,
            sp_cached,
            mod_eval,
            u4,
            bank,
            sb_all,
            k_eval,
            eval_seed,
            di,
            rca,
            return_cache=ret_cache,
        ),
    )
    dc_bc, _ = grade_paired_disagreements_symmetric(
        act_b,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg,
            None,
            sp_cached,
            mod_eval,
            u4,
            bank,
            sb_all,
            k_eval,
            eval_seed,
            di,
            rca,
            return_cache=ret_cache,
        ),
    )
    calls_before_ac = sp_cached.load_calls
    dc_ac, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_c,
        bank["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg,
            None,
            sp_cached,
            mod_eval,
            u4,
            bank,
            sb_all,
            k_eval,
            eval_seed,
            di,
            rca,
            return_cache=ret_cache,
        ),
    )
    assert sp_cached.load_calls == calls_before_ac  # 100% cache hits on A vs C!
    np.testing.assert_allclose(dc_ab, d_ab, atol=1.0e-12)
    np.testing.assert_allclose(dc_bc, d_bc, atol=1.0e-12)
    np.testing.assert_allclose(dc_ac, d_ac, atol=1.0e-12)
    np.testing.assert_allclose(dc_ab + dc_bc, dc_ac, atol=1.0e-12)

    # 3) Explicit non-contiguous `root_id` column is passed directly as `copy_idx` without OOB!
    explicit_ids = np.array(
        [1000, 1007, 2042, 3001, 4099, 5123, 6666, 7000, 8192, 9001, 10005, 12345],
        dtype=np.int32,
    )
    bank_exp = {**bank, "root_id": explicit_ids}
    sp_exp = _SeedRecordingSP()
    de_ab, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_b,
        bank_exp["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_exp, mod_eval, u4, bank_exp, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    de_bc, _ = grade_paired_disagreements_symmetric(
        act_b,
        act_c,
        bank_exp["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_exp, mod_eval, u4, bank_exp, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    de_ac, _ = grade_paired_disagreements_symmetric(
        act_a,
        act_c,
        bank_exp["w_true_valid"],
        lambda di, rca: _run_hreal_eval_pairs(
            base_cfg, None, sp_exp, mod_eval, u4, bank_exp, sb_all, k_eval, eval_seed, di, rca
        ),
    )
    np.testing.assert_allclose(de_ab + de_bc, de_ac, atol=1.0e-12)
    for (row_tag, _skw), seed_set in sp_exp.seen_seeds.items():
        assert len(seed_set) == 1
        assert next(iter(seed_set))[0] == int(explicit_ids[row_tag])
    # Verify 64-bit external root_id folds deterministically into int32.
    big_ids = resolve_bank_root_ids(
        {"w_true": bank["w_true"][:2], "root_id": np.array([1 << 40, (1 << 40) + 7], np.int64)}
    )
    assert big_ids.dtype == np.int32 and big_ids[0] != big_ids[1]


def test_wave30a_grouped_kfold_zero_quad_leakage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wave-30A Fix 2: zero `quad_id` train/val leakage + runtime ESS-tempered OOF in calibrate-sb."""
    # 1) `_make_grouped_kfold_indices` with uneven quad sizes puts ZERO quad_id in both train & val.
    quad_sizes = [12, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1]
    quad_ids = np.concatenate(
        [np.full(sz, 1000 + q_i, dtype=np.int64) for q_i, sz in enumerate(quad_sizes)]
    )
    rng = np.random.default_rng(3002)
    rng.shuffle(quad_ids)
    n_rows = int(quad_ids.size)
    splits = _make_grouped_kfold_indices(n_rows, n_folds=5, group_ids=quad_ids)
    assert len(splits) == 5
    seen_val: list[int] = []
    val_sizes: list[int] = []
    for tr, va in splits:
        assert tr.size > 0 and va.size > 0
        assert tr.size + va.size == n_rows
        assert set(tr.tolist()).isdisjoint(set(va.tolist()))
        assert set(quad_ids[tr].tolist()).isdisjoint(set(quad_ids[va].tolist()))
        seen_val.extend(va.tolist())
        val_sizes.append(int(va.size))
    assert sorted(seen_val) == list(range(n_rows))
    assert max(val_sizes) - min(val_sizes) <= max(quad_sizes)
    # Deterministic across repeated invocations.
    splits_2 = _make_grouped_kfold_indices(n_rows, n_folds=5, group_ids=quad_ids)
    for (tr1, va1), (tr2, va2) in zip(splits, splits_2):
        np.testing.assert_array_equal(tr1, tr2)
        np.testing.assert_array_equal(va1, va2)
    # Edge cases: fewer unique groups than n_folds, single group, and group_ids=None fallback.
    few_g = np.array([10, 10, 20, 20, 20, 30], dtype=np.int64)
    few_sp = _make_grouped_kfold_indices(6, n_folds=5, group_ids=few_g)
    assert len(few_sp) == 3
    for tr, va in few_sp:
        assert set(few_g[tr].tolist()).isdisjoint(set(few_g[va].tolist()))
    one_sp = _make_grouped_kfold_indices(4, n_folds=5, group_ids=np.zeros(4, dtype=np.int64))
    assert len(one_sp) == 1 and one_sp[0][0].size == 4 and one_sp[0][1].size == 4
    none_sp = _make_grouped_kfold_indices(10, n_folds=5, group_ids=None)
    assert [va.tolist() for _, va in none_sp] == [[0, 5], [1, 6], [2, 7], [3, 8], [4, 9]]

    # 2) `_resolve_cv_group_ids` fallback hierarchy (`quad_id` -> `match_id` -> `row_index`).
    idx_all = np.arange(4, dtype=np.int64)
    g_q, by_q = _resolve_cv_group_ids(
        {"quad_id": np.array([7, 7, 8, 8]), "match_id": np.array([1, 2, 3, 4])}, idx_all
    )
    assert by_q == "quad_id" and g_q is not None and g_q.tolist() == [7, 7, 8, 8]
    g_m, by_m = _resolve_cv_group_ids({"match_id": np.array([11, 11, 12, 12])}, idx_all)
    assert by_m == "match_id" and g_m is not None and g_m.tolist() == [11, 11, 12, 12]
    g_r, by_r = _resolve_cv_group_ids({"margin": np.zeros(4)}, idx_all)
    assert by_r == "row_index" and g_r is None

    # 3) All 3 fitters + `evaluate_runtime_ess_tempered_oof` run cleanly with `group_ids`.
    k_tot = 65
    s_raw = rng.normal(0.0, 1.0, size=(n_rows, k_tot))
    l_raw = rng.normal(0.0, 1.8, size=(n_rows, k_tot))
    phi6 = rng.uniform(0.0, 1.0, size=(n_rows, k_tot, 6))
    z_true = 1.1 * s_raw + 0.7 * l_raw + 0.35 * phi6[:, :, 0] - 0.30 * phi6[:, :, 1]
    z_true -= np.max(z_true, axis=1, keepdims=True)
    probs = np.exp(z_true)
    probs /= np.sum(probs, axis=1, keepdims=True)
    pos = np.clip(np.sum(rng.random((n_rows, 1)) > np.cumsum(probs, axis=1), axis=1), 0, k_tot - 1)
    r_idx = np.arange(n_rows)
    s_in, l_in, phi_in = s_raw.copy(), l_raw.copy(), phi6.copy()
    s_in[r_idx, 0], s_in[r_idx, pos] = s_raw[r_idx, pos], s_raw[r_idx, 0]
    l_in[r_idx, 0], l_in[r_idx, pos] = l_raw[r_idx, pos], l_raw[r_idx, 0]
    phi_in[r_idx, 0], phi_in[r_idx, pos] = phi6[r_idx, pos], phi6[r_idx, 0]
    vp = np.ones((n_rows, k_tot - 1), dtype=np.uint8)

    cal_g = fit_infonce_safebayes_calibration(s_in, l_in, group_ids=quad_ids)
    assert cal_g["n_roots"] == n_rows
    assert cal_g["oof_cv"]["grouped"] is True
    assert cal_g["oof_cv"]["k_folds"] == 5
    assert cal_g["oof_cv"]["n_groups"] == len(quad_sizes)
    assert math.isfinite(cal_g["oof_cv"]["nll"])

    dep_g = fit_deployment_pool_residual(
        s_in, l_in, phi_in[:, :, :4], vp, k_folds=5, ridge_l2=0.1, group_ids=quad_ids
    )
    assert dep_g["grouped_cv"] is True and dep_g["n_groups"] == len(quad_sizes)
    assert dep_g["k_folds"] == 5

    dep6_g = fit_dep_phys_frozen_scale(
        s_in,
        l_in,
        phi_in,
        vp,
        alpha_star=cal_g["alpha_star"],
        beta_star=cal_g["beta_star"],
        k_folds=5,
        lam_grid=(0.2, 0.5, 1.0, 2.0),
        group_ids=quad_ids,
    )
    assert dep6_g["grouped_cv"] is True and dep6_g["n_groups"] == len(quad_sizes)
    assert dep6_g["k_folds"] == 5

    # Runtime ESS-tempered OOF scoring at (ess_floor=0.05, target_k_worlds=64) vs untempered (ess_floor=0.0).
    # Create sharp SafeBayes spikes on half the rows so ESS tempering actively reduces eta_eff!
    l_sharp = l_in.copy()
    l_sharp[: n_rows // 2, 1:] *= 4.0
    l_sharp[: n_rows // 2, 0] *= 4.0
    rt_oof = evaluate_runtime_ess_tempered_oof(
        s_in,
        l_sharp,
        vp,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.05,
        target_k_worlds=64,
    )
    rt_untemp = evaluate_runtime_ess_tempered_oof(
        s_in,
        l_sharp,
        vp,
        group_ids=quad_ids,
        k_folds=5,
        ess_floor=0.0,
        target_k_worlds=64,
    )
    for req_k in (
        "oof_nll",
        "oof_l_dep",
        "top1",
        "top5",
        "top16",
        "mean_rank",
        "ess",
        "mean_eta_eff",
    ):
        assert req_k in rt_oof and math.isfinite(rt_oof[req_k])
    assert rt_oof["grouped_cv"] is True and rt_oof["k_folds"] == 5
    assert rt_oof["ess_floor"] == 0.05 and rt_oof["target_k_worlds"] == 64
    assert rt_oof["mean_eta_eff"] < rt_untemp["mean_eta_eff"]
    assert rt_oof["ess"] > rt_untemp["ess"]
    assert rt_oof["tempered_root_frac"] > 0.0

    # 4) End-to-end mocked `run_calibrate_sb` emits `"cv_grouped_by": "quad_id"` & `"runtime_ess_tempered_oof"`.
    import types

    import hydra3_v8.blind_fork_eval as bfe

    n_b, k_p = 20, 12
    bank_p = tmp_path / "cal_bank.npz"
    desc = np.full((n_b, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    q_arr = np.repeat(np.arange(10, 15, dtype=np.int64), 4)
    np.savez(
        bank_p,
        state_bytes=np.zeros((n_b, 8), dtype=np.uint8),
        tok_pub=np.zeros((n_b, 39, 128), dtype=np.uint16),
        events_u32=np.zeros((n_b, 72), dtype=np.uint32),
        event_lens=np.zeros((n_b,), dtype=np.int32),
        desc_bk=desc,
        legal_counts=np.full((n_b,), 2, dtype=np.int32),
        snaps_bytes=np.zeros((n_b, 3, 16), dtype=np.uint8),
        snap_mask=np.ones((n_b,), dtype=np.uint8),
        w_true=np.zeros((n_b, 4, 37), dtype=np.uint8),
        w_true_valid=np.ones((n_b,), dtype=np.uint8),
        quad_id=q_arr,
    )

    class _CalMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            g = len(sb_list)
            w = np.ones((g, K, 4, 37), dtype=np.uint8)
            return {
                "worlds_4x37": w,
                "world_valid": np.ones((g, K), dtype=np.uint8),
                "log_lik_delta": np.zeros((g, K), dtype=np.float32),
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_list), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", types.ModuleType("hydra3_tpu"))
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: _CalMext())
    mod_cal = types.SimpleNamespace(
        hero_meta={},
        infonce_meta={},
        infonce_jit=object(),
        infonce_params=object(),
        infonce_use_physics=False,
        sharding=None,
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    monkeypatch.setattr(bfe, "_load_models_and_pool", lambda *_a, **_kw: (mod_cal, object()))
    monkeypatch.setattr(
        bfe,
        "_run_root_actor_batched",
        lambda *_a, **_kw: {
            "action_logits": np.tile(np.array([0.4, 0.2] + [-9.0] * 30, np.float32), (n_b, 1)),
            "b1_probs": np.full((n_b, 4, 37), 0.25, dtype=np.float32),
            "b2_wait_probs": np.full((n_b, 3, 34), 0.1, dtype=np.float32),
            "encoded": np.zeros((n_b, 39, 8), dtype=np.float32),
        },
    )
    monkeypatch.setattr(
        bfe.rt,
        "score_worlds_infonce_batched",
        lambda *_a, **_kw: rng.normal(0.0, 1.0, size=(n_b, k_p)),
    )
    monkeypatch.setattr(
        bfe.rt,
        "score_safebayes_riichi_batched",
        lambda **_kw: (
            rng.normal(0.0, 1.0, size=(n_b, k_p)),
            np.ones(n_b, dtype=np.uint8),
            np.zeros((n_b, k_p), dtype=np.float32),
            n_b,
        ),
    )
    ap = build_arg_parser()
    a_cal = ap.parse_args(
        [
            "calibrate-sb",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            "c.st",
            "--infonce-ckpt",
            "ic.st",
            "--k-prop",
            str(k_p),
        ]
    )
    cal_out = run_calibrate_sb(a_cal)
    assert cal_out["cv_grouped_by"] == "quad_id"
    assert cal_out["oof_cv"]["grouped"] is True
    assert cal_out["deployment_pool_cv"]["grouped_cv"] is True
    assert cal_out["dep_phys_6d_frozen_scale"]["grouped_cv"] is True
    rt_blk = cal_out["runtime_ess_tempered_oof"]
    assert rt_blk["ess_floor"] == 0.05 and rt_blk["target_k_worlds"] == 64
    for mk in ("oof_nll", "oof_l_dep", "top1", "top5", "top16", "mean_rank", "ess", "mean_eta_eff"):
        assert mk in rt_blk and math.isfinite(rt_blk[mk])


def test_wave30a_zero_ply_telemetry_integrity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Wave-30A Fix 3: genuine `k_worlds == 0` runs 0 worlds/hard-roots & tags compare JSON."""
    import types

    import hydra3_v8.blind_fork_eval as bfe
    from hydra3_v8.search_v8_tpu import V8SearchConfig

    n_roots = 4
    desc = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    desc[:, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc[:, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    bank = {
        "tok_pub": np.zeros((n_roots, 39, 128), dtype=np.uint16),
        "desc_bk": desc,
        "legal_counts": np.full((n_roots,), 2, dtype=np.int32),
        "cand_actions": np.tile(np.array([10, 20] + [0] * 30, dtype=np.int32), (n_roots, 1)),
        "phys_true": np.zeros((n_roots, 3, 4), dtype=np.uint32),
        "opp_riichi": np.zeros((n_roots, 3), dtype=np.uint8),
        "w_true": np.zeros((n_roots, 4, 37), dtype=np.uint8),
        "w_true_valid": np.ones((n_roots,), dtype=np.uint8),
        "state_bytes": np.zeros((n_roots, 8), dtype=np.uint8),
        "match_cluster_id": np.array([1, 1, 2, 2], dtype=np.int64),
        "margin": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        "is_threat": np.zeros((n_roots,), dtype=np.uint8),
    }
    actor_out = {
        "action_logits": np.array(
            [
                [0.9, 0.8] + [-9.0] * 30,
                [0.3, 0.4] + [-9.0] * 30,
                [1.1, 1.0] + [-9.0] * 30,
                [0.2, 0.5] + [-9.0] * 30,
            ],
            dtype=np.float32,
        )
    }

    class _ForbidTouch:
        def __getattr__(self, name: str) -> Any:
            raise AssertionError(f"Zero-ply arm must NEVER touch search backend attribute {name!r}")

    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=64, tau=0.025)
    u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)

    def _forbid_shortlist(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Zero-ply arm must NEVER run hard-turn shortlist selection")

    def _forbid_make_engine(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Zero-ply arm must NEVER construct V8SearchEngine")

    with (
        monkeypatch.context() as mp,
    ):
        mp.setattr(bfe.rt, "select_hard_turn_shortlists_np", _forbid_shortlist)
        mp.setattr(bfe, "_make_engine", _forbid_make_engine)
        acts_0, diag_0 = _eval_config_on_bank(
            "zero_ply",
            {"k_worlds": 0},
            base_cfg,
            bank,
            [b"S0", b"S1", b"S2", b"S3"],
            actor_out,
            _ForbidTouch(),
            _ForbidTouch(),
            _ForbidTouch(),
            u4,
        )
    assert acts_0.tolist() == [10, 20, 10, 20]
    assert diag_0["is_zero_ply"] is True
    assert diag_0["k_worlds"] == 0
    assert diag_0["effective_k_worlds"] == 0
    assert diag_0["effective_tau"] is None
    assert diag_0["n_hard"] == 0
    assert diag_0["hard_roots"] == 0
    assert diag_0["coverage"] == {}
    assert diag_0["danger"] == {}
    assert diag_0["capacity_stages"] == {}

    # End-to-end `run_compare` tags `effective_k_worlds`, `effective_tau`, `is_zero_ply` for A(0-ply) vs B(search).
    bank_p = tmp_path / "zp_bank.npz"
    np.savez(bank_p, **bank, meta_json=np.asarray('{"margin_thr": 2.0}'))
    champ = str(tmp_path / "champ.st")

    class _FakeMod:
        def __init__(self) -> None:
            self.portfolio_cfgs = ("c0",)
            self.portfolio_infs = (None,)
            self.jits_by_cfg: dict[str, dict[Any, Any]] = {"c0": {}}
            self.pub_splits: dict[int, tuple[int, int]] = {}
            self.rollout_buckets = (16,)
            self.wave_cap = 16
            self.sharding = None
            self.infonce_jit = None
            self.infonce_params = None
            self.infonce_use_physics = False
            self.is_cpu = True
            self.hero_meta: dict[str, str] = {}
            self.infonce_meta = None
            self.hero_fwd_p: dict[str, Any] = {}
            self.root_jit = None
            self.sb_actor_jit = None
            self.b2_is_nwm = False

    class _FakeSP:
        def load_vgrp(self, _p: str) -> None:
            return None

    class _FakeMext:
        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            return np.zeros((len(sb_list), int(worlds.shape[1]), 3, 4), dtype=np.uint32)

    class _FakeEng:
        def __init__(self, cfg: Any) -> None:
            self.cfg = cfg

        def _sample_hard_worlds(
            self, sb_c: list[bytes], *_a: Any, **_kw: Any
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            g, k = len(sb_c), int(self.cfg.k_worlds)
            return (
                np.zeros((g, k, 4, 37), dtype=np.uint8),
                np.ones((g, k), dtype=np.uint8),
                np.ones((g, k), dtype=np.float64),
            )

        def _run_stage_rollouts(
            self,
            _sb: Any,
            _w: Any,
            _wv: Any,
            rcp: list[np.ndarray],
            rca: list[np.ndarray],
            ws: int,
            we: int,
            _seed: int,
            q_acc: list[np.ndarray],
        ) -> None:
            for g, (cp, ca) in enumerate(zip(rcp, rca)):
                for p_i, a_id in zip(cp.tolist(), ca.tolist()):
                    q_acc[g][p_i, ws:we] = 0.15 if int(a_id) == 20 else 0.0

        def close(self) -> None:
            return None

    fake_pkg = types.ModuleType("hydra3_tpu")
    fake_cfg = types.ModuleType("hydra3_tpu.config")
    fake_cfg.payoff_vector = lambda _m="arena": u4  # type: ignore[attr-defined]
    fake_ext_pkg = types.ModuleType("hydra3_tpu.ext")
    fake_ext_mod = types.ModuleType("hydra3_tpu.ext.eval_ext_tpu")
    fake_ext_mod.atomic_write_json = lambda _p, _d: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hydra3_tpu", fake_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.config", fake_cfg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext", fake_ext_pkg)
    monkeypatch.setitem(sys.modules, "hydra3_tpu.ext.eval_ext_tpu", fake_ext_mod)
    monkeypatch.setattr(bfe, "_tpu_ext", lambda: _FakeMext())
    monkeypatch.setattr(bfe.rt, "resolve_vgrp_ckpt_path", lambda _p: Path("vgrp.bin"))
    monkeypatch.setattr(bfe.rt, "load_tpu_search_models", lambda **_kw: _FakeMod())
    monkeypatch.setattr(bfe.rt, "create_belief_search_pool", lambda *_a, **_kw: _FakeSP())
    monkeypatch.setattr(bfe, "_run_root_actor_batched", lambda *_a, **_kw: actor_out)
    monkeypatch.setattr(bfe, "_make_engine", lambda cfg, *_a, **_kw: _FakeEng(cfg))

    ap = build_arg_parser()
    a_cmp = ap.parse_args(
        [
            "compare",
            "--bank",
            str(bank_p),
            "--cand-ckpt",
            champ,
            "--config-a",
            '{"k_worlds": 0}',
            "--config-b",
            '{"k_worlds": 4, "tau": 0.04}',
            "--k-eval",
            "2",
        ]
    )
    summary = run_compare(a_cmp)
    assert summary["effective_k_worlds"] == {"A": 0, "B": 4}
    assert summary["effective_tau"] == {"A": None, "B": 0.04}
    assert summary["is_zero_ply"] == {"A": True, "B": False}
    assert summary["config_a"]["is_zero_ply"] is True
    assert summary["config_a"]["hard_roots"] == 0
    assert summary["config_a"]["effective_k_worlds"] == 0
    assert summary["config_a"]["effective_tau"] is None
    assert summary["config_a"]["coverage"] == {}
    assert summary["config_a"]["danger"] == {}
    assert summary["config_a"]["capacity_stages"] == {}
    assert summary["config_b"]["is_zero_ply"] is False
    assert summary["config_b"]["hard_roots"] == 4
    assert summary["config_b"]["effective_k_worlds"] == 4
    assert summary["config_b"]["effective_tau"] == 0.04


def test_wave32b_cube_compress_and_oorasu_4th_kl_guard_blind_fork() -> None:
    """Verify cube_compress & oorasu_4th_kl_guard wiring in blind_fork_eval."""
    import types

    from hydra3_v8._runtime import (
        TOK_HERO_SEAT_ROW,
        TOK_MATCH_COL_IS_OORASU,
        TOK_MATCH_ROW,
        TOK_OPP_SEAT_SLICE,
        TOK_SEAT_COL_RANK_4TH,
        TOK_SEAT_COL_RIICHI,
    )
    from hydra3_v8.search_v8_tpu import V8SearchConfig

    # 1) _validate_cfg_override_keys accepts both cube_compress and oorasu_4th_kl_guard.
    _validate_cfg_override_keys(
        {
            "cube_compress": True,
            "oorasu_4th_kl_guard": True,
            "k_worlds": 64,
            "k_prop": 192,
            "seq_halving": True,
        }
    )

    # 2) shortlist_proposal_capacity_stages uses actual compressed weights & ignores zero-weight pad.
    pt_cap = np.zeros((1, 3, 4), dtype=np.uint32)
    pt_cap[0, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
    pp_cap = np.zeros((1, 64, 3, 4), dtype=np.uint32)
    # World 0 carries weight 0.40 and hits face 4; world 30 carries weight 0.00 (pad) and hits face 5!
    pp_cap[0, 0, 0] = _pack_phys_seat([4], [4], dora_red=4)
    pp_cap[0, 30, 0] = _pack_phys_seat([5], [5], dora_red=4)
    w_cap = np.zeros((1, 64), dtype=np.float64)
    w_cap[0, 0] = 0.40
    w_cap[0, 1] = 0.10
    w_cap[0, 32] = 0.50
    desc_cap = np.full((1, 32, 16), -1, dtype=np.int8)
    desc_cap[0, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
    desc_cap[0, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
    cap_res = shortlist_proposal_capacity_stages(
        None,
        pp_cap,
        pt_cap,
        desc_cap,
        [np.array([0, 1], dtype=np.int32)],
        weights_post=w_cap,
        sh_prefixes=(32,),
    )
    # Face 5 hit ONLY on zero-weight pad slot 30 -> excluded from p_cov (1/2, NOT 2/2)!
    # Post weighted p_sel = mean([0.40, 0.0]) = 0.20 (NOT uniform (1/64 + 1/64)/2)!
    # Prefix_32 weighted p_sel = mean([0.40 / 0.50, 0.0]) = 0.40!
    assert math.isclose(
        cap_res["stages"]["post_resample"]["legal_ron"]["p_cov"], 0.5, abs_tol=1.0e-12
    )
    assert math.isclose(
        cap_res["stages"]["post_resample"]["legal_ron"]["p_sel"], 0.20, abs_tol=1.0e-12
    )
    assert math.isclose(cap_res["stages"]["prefix_32"]["legal_ron"]["p_sel"], 0.40, abs_tol=1.0e-12)

    # 3) _compute_weighted_dealin_batch uses exact compressed weights (no uniform 1/64 resampling!).
    class _WeightedDealinMext:
        def __init__(self) -> None:
            self.calls = 0

        def inject_worlds_priv_extra_and_dealin_batch(
            self,
            _sp: Any,
            sb_list: list[bytes],
            worlds: np.ndarray,
            *_a: Any,
            **_kw: Any,
        ) -> dict[str, Any]:
            self.calls += 1
            n = len(sb_list)
            assert int(worlds.shape[1]) == 1
            di = np.zeros((n, 34), dtype=np.float32)
            pts = np.zeros((n, 34), dtype=np.float32)
            du = np.zeros((n, 34), dtype=np.float32)
            dur5 = np.zeros((n, 3), dtype=np.float32)
            for i in range(n):
                tag = int(worlds[i, 0, 0, 0])
                if tag == 1:
                    di[i, 4], pts[i, 4], du[i, 4], dur5[i, 0] = 1.0, 8000.0, -0.80, -0.90
                elif tag == 2:
                    di[i, 4], pts[i, 4], du[i, 4], dur5[i, 0] = 1.0, 2000.0, -0.20, -0.30
            return {
                "deal_in_prob": di,
                "expected_ron_pts": pts,
                "ron_util_delta": du,
                "ron_util_delta_red5": dur5,
            }

    w_wd = np.zeros((1, 4, 4, 37), dtype=np.uint8)
    w_wd[0, 0, 0, 0] = 1  # 8000 pts, weight 0.60
    w_wd[0, 1, 0, 0] = 2  # 2000 pts, weight 0.20
    w_wd[0, 2, 0, 0] = 0  # safe, weight 0.20
    w_wd[0, 3, 0, 0] = 1  # zero-weight pad (must be ignored!)
    wv_wd = np.array([[1, 1, 1, 0]], dtype=np.uint8)
    wt_wd = np.array([[0.60, 0.20, 0.20, 0.0]], dtype=np.float64)
    u4 = np.array([1.0, 0.6, 0.0, -1.2], dtype=np.float32)
    wd_mext = _WeightedDealinMext()
    pw_r, spw_r, duw_r, dur5_r = _compute_weighted_dealin_batch(
        wd_mext, None, [b"R0"], w_wd, wv_wd, wt_wd, 42, u4
    )
    assert wd_mext.calls == 1
    assert math.isclose(float(pw_r[0, 4]), 0.80, abs_tol=1.0e-6)
    # Conditional E[pts | Ron] = (0.60 * 8000 + 0.20 * 2000) / 0.80 = 6500.0!
    assert math.isclose(float(spw_r[0, 4]), 6500.0, abs_tol=1.0e-3)
    assert math.isclose(float(duw_r[0, 4]), 0.60 * (-0.80) + 0.20 * (-0.20), abs_tol=1.0e-6)
    assert math.isclose(float(dur5_r[0, 0]), 0.60 * (-0.90) + 0.20 * (-0.30), abs_tol=1.0e-6)

    # 4) End-to-end _eval_config_on_bank with BOTH cube_compress=True and oorasu_4th_kl_guard=True!
    bf1 = np.uint16(0x3F80)
    n_roots, k_prop, k_w = 2, 128, 64
    tok2 = np.zeros((n_roots, 39, 128), dtype=np.uint16)
    tok2[:, TOK_OPP_SEAT_SLICE.start + 0, TOK_SEAT_COL_RIICHI] = bf1
    tok2[:, 27, 28] = bf1  # genbutsu face 27 vs opp 0
    # Root 0: Oorasu 4th must-push; Root 1: E1-S3 4th.
    tok2[0, TOK_MATCH_ROW, TOK_MATCH_COL_IS_OORASU] = bf1
    tok2[0, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1
    tok2[1, TOK_HERO_SEAT_ROW, TOK_SEAT_COL_RANK_4TH] = bf1

    desc2 = np.full((n_roots, 32, 16), -1, dtype=np.int8)
    for r in range(n_roots):
        desc2[r, 0, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 4]
        desc2[r, 1, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 5]
        desc2[r, 2, [DESC_COL_KIND, DESC_COL_PRIMARY_FACE]] = [KIND_DISCARD, 27]
    lg2 = np.full((n_roots, 32), -30.0, dtype=np.float32)
    lg2[:, 0] = 0.0
    lg2[:, 1] = -0.5
    lg2[:, 2] = -8.0  # injected genbutsu fold

    rng = np.random.default_rng(32028)
    worlds_128 = rng.integers(0, 4, size=(n_roots, k_prop, 4, 37), dtype=np.uint8)
    wv_128 = np.ones((n_roots, k_prop), dtype=np.uint8)
    ll_128 = rng.normal(0.0, 0.7, size=(n_roots, k_prop)).astype(np.float32)
    phys_128 = np.zeros((n_roots, k_prop, 3, 4), dtype=np.uint32)
    for r in range(n_roots):
        for k in range(k_prop):
            if k % 3 == 0:
                phys_128[r, k, 0] = _pack_phys_seat([4], [4], opp_riichi=True, dora_red=4)
            elif k % 5 == 0:
                phys_128[r, k, 0] = _pack_phys_seat([5], [5], opp_riichi=True, dora_red=1)

    bank2 = {
        "tok_pub": tok2,
        "desc_bk": desc2,
        "legal_counts": np.full((n_roots,), 3, dtype=np.int32),
        "cand_actions": np.tile(np.array([10, 20, 30] + [0] * 29, dtype=np.int32), (n_roots, 1)),
        "phys_true": np.zeros((n_roots, 3, 4), dtype=np.uint32),
        "opp_riichi": np.array([[1, 0, 0], [1, 0, 0]], dtype=np.uint8),
        "w_true": np.zeros((n_roots, 4, 37), dtype=np.uint8),
        "w_true_valid": np.ones((n_roots,), dtype=np.uint8),
        "state_bytes": np.zeros((n_roots, 8), dtype=np.uint8),
    }
    actor_out2 = {
        "action_logits": lg2,
        "b1_probs": np.full((n_roots, 4, 37), 0.25, dtype=np.float32),
        "b2_wait_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
        "b2_danger_probs": np.full((n_roots, 3, 34), 0.1, dtype=np.float32),
    }

    class _CubeBankMext:
        def sample_conserved_worlds_b1_b2_batch(
            self, _sp: Any, sb_list: list[bytes], *_a: Any, K: int, **_kw: Any
        ) -> dict[str, Any]:
            assert len(sb_list) == n_roots and int(K) == k_prop
            return {
                "worlds_4x37": worlds_128.copy(),
                "world_valid": wv_128.copy(),
                "log_lik_delta": ll_128.copy(),
                "raw_riichi_invalid": 0,
            }

        def compute_world_physics_batch(
            self, _sp: Any, sb_list: list[bytes], worlds: np.ndarray, *_a: Any
        ) -> np.ndarray:
            g, k = len(sb_list), int(worlds.shape[1])
            if k == k_prop:
                return phys_128.copy()
            out = np.zeros((g, k, 3, 4), dtype=np.uint32)
            for r in range(g):
                matches = np.all(
                    worlds[r][:, None, :, :] == worlds_128[r][None, :, :, :], axis=(2, 3)
                )
                idx = np.argmax(matches, axis=1)
                out[r] = phys_128[r, idx]
            return out

    class _CubeBankSP:
        num_slots = 2

        def __init__(self) -> None:
            self.slots: list[dict[str, Any]] = [{}, {}]

        def load_stage2_wave_ragged(
            self,
            sid: int,
            _sb_w: list[bytes],
            w_arr: np.ndarray,
            _pair_root_local: np.ndarray,
            pair_cand_act_id: np.ndarray,
            **_kw: Any,
        ) -> int:
            k_st = int(w_arr.shape[1])
            act_l = np.repeat(pair_cand_act_id, k_st)
            # Fold action 30 gets +0.12 over push action 10 (0.0); action 20 gets -0.10.
            lu = np.where(act_l == 30, 0.12, np.where(act_l == 20, -0.10, 0.0)).astype(np.float32)
            self.slots[sid] = {
                "active": np.zeros((act_l.size,), dtype=np.uint8),
                "latched": np.ones((act_l.size,), dtype=np.uint8),
                "leaf_util": lu,
            }
            return 0

        def get_slot_views(self, sid: int) -> dict[str, Any]:
            return self.slots[sid]

    mod2 = types.SimpleNamespace(
        portfolio_cfgs=("c0",),
        portfolio_infs=("p0",),
        jits_by_cfg={"c0": {256: lambda *_a: np.zeros((256,), dtype=np.int32)}},
        pub_splits={256: (256, 512)},
        rollout_buckets=(256,),
        wave_cap=256,
        sharding=None,
        infonce_jit=None,
        infonce_params=None,
        infonce_use_physics=False,
        is_cpu=True,
        hero_meta={},
        infonce_meta=None,
        hero_fwd_p={},
        root_jit=None,
        sb_actor_jit=None,
        b2_is_nwm=False,
    )
    base_cfg = V8SearchConfig(cand_ckpt="a.st", opp_ckpt="b.st", k_worlds=k_w, k_prop=k_prop)
    common_ov: dict[str, Any] = {
        "k_worlds": k_w,
        "k_prop": k_prop,
        "shortlist_m": 3,
        "tau": 0.025,
        "margin_thr": 2.0,
        "inject_safe_shortlist": True,
        "prior_kl_floor": -3.0,
        "seq_halving": True,
        "cube_compress": True,
    }
    import hydra3_v8.blind_fork_eval as bfe

    seen_sl_faces: list[np.ndarray | None] = []
    orig_shw = bfe.sv8.V8SearchEngine._sample_hard_worlds

    def _spy_shw(self: Any, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seen_sl_faces.append(kwargs.get("shortlist_tile_faces"))
        return orig_shw(self, *args, **kwargs)

    bfe.sv8.V8SearchEngine._sample_hard_worlds = _spy_shw  # type: ignore[method-assign]
    try:
        acts_no_guard, diag_ng = _eval_config_on_bank(
            "cube_no_guard",
            {**common_ov, "oorasu_4th_kl_guard": False},
            base_cfg,
            bank2,
            [b"R0", b"R1"],
            actor_out2,
            mod2,
            _CubeBankMext(),
            _CubeBankSP(),
            u4,
        )
        acts_guard, diag_g = _eval_config_on_bank(
            "cube_guard",
            {**common_ov, "oorasu_4th_kl_guard": True},
            base_cfg,
            bank2,
            [b"R0", b"R1"],
            actor_out2,
            mod2,
            _CubeBankMext(),
            _CubeBankSP(),
            u4,
        )
    finally:
        bfe.sv8.V8SearchEngine._sample_hard_worlds = orig_shw  # type: ignore[method-assign]
    assert len(seen_sl_faces) == 2
    for sf in seen_sl_faces:
        assert sf is not None and sf.tolist() == [[4, 5, 27], [4, 5, 27]]
    # Without guard: both clamp fold barrier to -3.0 -> fold (action 30).
    assert acts_no_guard.tolist() == [30, 30]
    # With guard: Root 0 (Oorasu 4th must-push) keeps -8.0 -> pushes (action 10); Root 1 folds (30)!
    assert acts_guard.tolist() == [10, 30]
    assert diag_ng["n_hard"] == 2 and diag_g["n_hard"] == 2
    assert diag_g["capacity_stages"]["n_pairs"] == 6
    assert diag_g["danger"]["worlds_any"]["n_pairs"] == 6.0


def _run_all_if_direct() -> int:
    tests: list[Any] = [
        test_match_clustered_delta_stats_exact,
        test_proposal_coverage_and_shortlist_danger_calibration,
        test_fit_infonce_safebayes_calibration_recovery_and_masking,
        test_soft_entropy_balance_weights_kkt_infeasible_and_ess_floor,
        test_nwm_decode_danger_bias_and_w_true_valid_denominator,
        test_stratified_reservoir_batch_exact_cap_and_uniform_inclusion,
        test_horvitz_thompson_stratum_weighting_unbiased_and_clustered_se,
        test_shared_deal_quad_cluster_id_and_se_capture,
        test_valid_true_filtering_across_coverage_danger_and_high_value_ron,
        test_wave14_deployment_pool_residual_coercivity_and_no_wp_eq_wt_mask,
        test_wave14_shortlist_proposal_capacity_stages_ot_bound,
        test_wave16_lean_conformance_resample_capacity_and_seb_guard,
        test_wave18_blind_fork_config_plumbing,
        test_wave20_blind_fork_validation_and_oracle_b2_danger_parity,
        test_wave22_fit_infonce_safebayes_drops_nonfinite_col0_rows,
        test_wave27a_fit_dep_phys_frozen_scale_recovery_ridge_and_guardrails,
        test_wave27a_condition_worlds_on_truth_mask_all_three_modes,
        test_wave27a_stage0_settlement_decomposition_and_report2_reversal_counterexample,
        test_wave30a_immutable_root_crn_telescoping,
        test_wave32b_cube_compress_and_oorasu_4th_kl_guard_blind_fork,
    ]
    for fn in tests:
        fn()
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all_if_direct())
